"""Run a forward scene from any working directory after installing HeatMPM."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / "index.json").read_text())


def scene(name):
    config = json.loads((ROOT / INDEX[name]["config"]).read_text())

    def resolve(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {
                    "path_pos",
                    "path_vol",
                    "geo_path",
                    "envmap_path",
                    "path",
                    "inflow",
                    "collector",
                } and isinstance(v, str):
                    node[k] = str(ROOT / v)
                else:
                    resolve(v)
        elif isinstance(node, list):
            for item in node:
                resolve(item)

    resolve(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=sorted(INDEX))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--frames", type=int, default=1, help="output frames to simulate, default 1"
    )
    parser.add_argument("--all-frames", action="store_true", help="run the complete schedule")
    parser.add_argument("--out", type=Path, help="save states to a fresh directory")
    parser.add_argument(
        "--full", action="store_true", help="also export F, rotation, covariance and phase tensors"
    )
    args = parser.parse_args()
    if args.name is None:
        for key, item in INDEX.items():
            print(
                f"{key:20} {item['grid']:3}³  {item['particles']:9,} particles   {item['frames']:5} frames"
            )
        return
    if args.frames < 1:
        parser.error("--frames must be positive")
    name = args.name
    cfg = scene(name)
    maximum = INDEX[name]["frames"]
    frames = maximum if args.all_frames else min(maximum, args.frames)
    if args.out:
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("Choose a new or empty output directory")
        args.out.mkdir(parents=True, exist_ok=True)
    if name == "rime":
        from rime import run

        run(cfg, args.device, frames, args.out)
        return
    import numpy as np

    from heat_mpm import Simulation, save_frame

    sim = Simulation(cfg, device=args.device)
    if name == "ice_castle":
        from tray import contact, normalize_heat

        from heat_mpm import mpm_solver_warp_heat as kernels

        sim.solver.particle_bed = contact
        # This CLI runs one scene in its own process. Restore the default after the run.
        original = kernels.grid_heat_normalization
        kernels.grid_heat_normalization = normalize_heat
    try:
        for _ in range(frames):
            if sim.finished:
                break
            sim.advance()
            if args.out:
                save_frame(sim, args.out, surface_only=not args.full)
        frame = sim.snapshot()
        if not all(
            np.isfinite(a).all() for a in (frame.positions, frame.velocities, frame.temperatures)
        ):
            raise FloatingPointError("Non-finite particle state")
        print(
            f"{name}, {sim.frame_count} frames, {len(frame.positions):,} particles, t={frame.time:.6g} s"
        )
    finally:
        if name == "ice_castle":
            kernels.grid_heat_normalization = original


if __name__ == "__main__":
    main()
