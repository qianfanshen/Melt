"""GPU transport and mass exchange driven by the recorded coffee surface samples."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import warp as wp
from scipy.ndimage import gaussian_filter1d

from examples.wet_gallery import scene
from heat_mpm.cuda_air import CudaAir
from heat_mpm.cuda_interface import CudaExterior
from heat_mpm.moist_air import CPV, LV, RV, T0, AirConfig, saturation_pressure

ice = 1133109
ice_vol = (0.9 / 256) ** 3
liquid_vol = (1 / 256) ** 2 * 0.018 / 5


def load(folder, i):
    return [
        torch.load(folder / key / f"{i:04}.pt", map_location="cpu", weights_only=True)
        for key in ("pos", "theta", "mat")
    ]


def run(folder, out, frames):
    wp.init()
    out.mkdir(parents=True)
    preset = scene("coffee", gallery=True)
    cfg = preset["moist_air"]
    geometry = CudaExterior(
        torch.tensor([ice_vol], device="cuda:0", dtype=torch.float64), preset["boundary_conditions"]
    )
    prev = None
    air = CudaAir(AirConfig(**cfg), 1.0, "cuda:0")
    init = air.water.sum()
    h0 = air.heat.sum()
    latent = cfg["fusion_heat"]
    dm = torch.zeros(2849510, device="cuda:0", dtype=torch.float64)
    e = c = q = 0.0
    levels = []
    with open(out / "budget.csv", "w") as f, ThreadPoolExecutor(3) as pool:
        upcoming = {i: pool.submit(load, folder, i) for i in range(min(4, frames))}
        w = csv.writer(f)
        w.writerow(
            "frame t_s total_m2 liquid_m2 evap_mg cond_mg heat_J peak_RH excess_mg enriched_excess_mg water_err_kg heat_err_J".split()
        )
        for i in range(frames):
            loc, temp, material = upcoming.pop(i).result()
            if i + 4 < frames:
                upcoming[i + 4] = pool.submit(load, folder, i + 4)
            loc = loc.cuda()
            if len(loc) > len(dm) or len(loc) < ice:
                raise ValueError("Expected the original v7 particle ordering")
            vol = torch.full((len(loc),), liquid_vol, device="cuda:0", dtype=torch.float32)
            vol[:ice] = ice_vol
            areas = geometry(loc, vol)
            ids = (areas > 0).nonzero(as_tuple=True)[0]
            x = loc[ids]
            vel = torch.zeros_like(x)
            if prev is not None:
                existing = ids < len(prev)
                vel[existing] = (x[existing] - prev[ids[existing]]) * 100
                vel[~existing] = vel.new_tensor([0, -0.63, -1.69])
            prev = loc
            # Match the FP32 precision of the archived reference area samples.
            a = areas[ids].float().double()
            vel = vel.double()
            t = temp.cuda()[ids].double()
            liquid = (material.cuda()[ids] == 6) & (t >= T0)
            m = (
                (ids < ice).double() * (800 * ice_vol - 1000 * liquid_vol)
                + 1000 * liquid_vol
                - dm[ids]
            )
            capacity = 4180.0 * m

            def limit(h):
                return torch.minimum(
                    0.99 * m,
                    (capacity * (t - T0) + m * latent - h) / (LV + CPV * (t - T0) + latent),
                )

            flux = air.exchange(
                0.01, x, vel, t, a, m, capacity, torch.where(liquid, m, -1.0), limit
            )
            dm[ids] += flux.mass
            e = e + flux.mass.clamp(min=0).sum()
            c = c + (-flux.mass).clamp(min=0).sum()
            q = q + flux.heat.sum()
            air.advance(0.01)
            temp = air.temperature
            rho = air.water / air.volume
            sat = saturation_pressure(temp.clamp(min=T0)) / (RV * temp)
            mist = (rho - sat).clamp(min=0)
            added = torch.minimum(mist, (rho - init).clamp(min=0))
            mass_err = air.water.sum() - init - e + c
            heat_err = air.heat.sum() - h0 - q
            row = [
                i,
                (i + 1) / 100,
                *torch.stack(
                    [
                        a.sum(),
                        a[liquid].sum(),
                        e * 1e6,
                        c * 1e6,
                        q,
                        (rho / sat).max(),
                        mist.sum() * air.volume * 1e6,
                        added.sum() * air.volume * 1e6,
                        mass_err,
                        heat_err,
                    ]
                ).tolist(),
            ]
            assert abs(row[-2]) < 1e-10 and abs(row[-1]) < 1.0e-6
            if i % 100 == 0 or i == 999:
                print(*row, flush=True)
            w.writerow(row)
            # Estimate fill height away from the stream using the dense band of exposed liquid.
            r = torch.linalg.vector_norm(x[:, :2] - 0.5, dim=1)
            z = x[liquid & (r < 0.293) & (x[:, 2] < 0.64) & (vel[:, 2] > -0.65), 2]
            levels.append(float(torch.quantile(z, 0.60)) if z.numel() > 50 else 0.06)
            np.savez(
                out / f"{i:04}.npz",
                mist=added.float().cpu().numpy(),
                gasT=temp.float().cpu().numpy(),
                dx=air.dx,
            )
    assert abs(float(dm.sum() - e + c)) < 1e-10
    np.save(out / "level.npy", gaussian_filter1d(levels, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Original coffee_v7 particle archive")
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.frames <= 1000:
        parser.error("Expected between one and 1000 frames")
    run(args.folder, args.out, args.frames)
