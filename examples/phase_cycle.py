"""A controlled energy pulse through melting, evaporation, condensation and refreezing."""

import argparse
import csv
from pathlib import Path

from heat_mpm import Simulation, particles


def cycle(device="cpu", steps=400):
    if steps % 2 or steps < 2:
        raise ValueError("Use an even number of steps")
    ice = dict(
        material_type="jelly",
        theta=269.0,
        specific_heat=4180.0,
        density=1000.0,
        E=20000.0,
        nu=0.25,
        bulk_modulus=20000.0,
        thermal_conductivity=0.6,
    )
    cfg = dict(
        objects=[particles([[0.05, 0.05, 0.05]], 0.0025**3, material=ice)],
        mpm_settings=dict(n_grid=12, grid_lim=0.12, gravity=[0.0, 0.0, 0.0]),
        simulation=dict(sub_frame=steps, substep_dt=0.4 / steps, substep_dyn_dt=0.0002),
        moist_air=dict(
            temperature=294.0,
            relative_humidity=0.70,
            cells=6,
            gravity=0.0,
            fusion_heat=333550.0,
            mass_transfer=0.025,
        ),
    )
    sim = Simulation(cfg, device=device, check_finite=True)
    w = sim.water
    energy = w.initial["condensed_water_kg"] * 530000.0
    for i in range(steps + 1):
        if i:
            w.add_heat((1 if i <= steps // 2 else -1) * energy * 2 / steps)
            sim.advance()
        b = w.budget()
        state = sim.solver.mpm_state
        yield dict(
            time_s=sim.solver.time,
            temperature_K=float(state.particle_theta.numpy()[0]),
            liquid_fraction=float(
                state.particle_U.numpy()[0] / sim.solver.mpm_model.latent_heat.numpy()[0]
            ),
            evaporated_ug=b["evaporated_kg"] * 1e9,
            condensed_ug=b["condensed_kg"] * 1e9,
            water_error_kg=b["water_kg"] - w.initial["water_kg"],
            heat_error_J=b["enthalpy_J"] - w.initial["enthalpy_J"] - b["supplied_J"],
            supplied_J=b["supplied_J"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = list(cycle(args.device, args.steps))
    if args.out:
        with args.out.open("x") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Peak temperature", max(row["temperature_K"] for row in rows))
    print("End", rows[-1])
    print("Peak absolute enthalpy error (J)", max(abs(row["heat_error_J"]) for row in rows))
