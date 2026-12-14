"""Command-line runner for forward simulations."""

import argparse
import json
import statistics
import time
from pathlib import Path

from .output import save_frame
from .scene import load_config
from .simulation import Simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", help="scene JSON")
    parser.add_argument("--path", "--output", type=Path, help="override output_path")
    parser.add_argument("--device", help="cpu or cuda:N")
    parser.add_argument("--max_frames", "--max-frames", type=int, default=-1)
    parser.add_argument("-s", "--save", action="store_true", help="save particle tensors")
    parser.add_argument(
        "--surface_output",
        "--surface-output",
        action="store_true",
        help="save only pos, theta and mat plus optional gas and wetness",
    )
    parser.add_argument(
        "--check-finite",
        action="store_true",
        help="check positions and volumes every dynamics step",
    )
    parser.add_argument("--profile", action="store_true", help="write timing statistics")
    parser.add_argument("-v", action="store_true", help="save grid diagnostics every 50 frames")
    parser.add_argument(
        "--vis", action="store_true", help="open an optional OpenGL particle viewer"
    )
    args = parser.parse_args(argv)
    if args.max_frames == 0 or args.max_frames < -1:
        parser.error("--max-frames must be positive or -1")
    cfg = load_config(args.config)
    output = args.path or Path(cfg.get("output_path", "sim_results/output"))
    save = args.save or args.surface_output
    if save or args.profile or args.vis or args.v:
        if output.exists() and any(output.iterdir()):
            parser.error(f"{output} is not empty. Supply a fresh directory with --path")
        output.mkdir(parents=True, exist_ok=True)
    sim = Simulation(cfg, device=args.device, check_finite=args.check_finite)
    limit = sim.max_frames if args.max_frames == -1 else min(sim.max_frames, args.max_frames)
    viewer = None
    if args.vis:
        from .preview import Viewer

        viewer = Viewer(cfg.get("visualization", {}), output)
    if args.v:
        from .diagnostics import diagnostics
    if args.profile:
        import warp as wp

        physics = []
        total = []
    try:
        while sim.frame_count < limit and not sim.finished:
            if viewer and viewer.closed():
                break
            if args.profile:
                wp.synchronize_device(sim.device)
                start = time.perf_counter()
            sim.advance()
            if args.profile:
                wp.synchronize_device(sim.device)
                physics.append(1000 * (time.perf_counter() - start))
            if save:
                save_frame(sim, output, surface_only=args.surface_output)
            if args.v and (sim.frame_count - 1) % 50 == 0:
                diagnostics(sim, output)
            if viewer:
                viewer.draw(sim)
            if args.profile:
                total.append(1000 * (time.perf_counter() - start))
    finally:
        if viewer:
            viewer.close()
    if args.profile and total:
        warm = min(len(total) - 1, max(1, len(total) // 10))
        avg = statistics.mean(physics[warm:])
        summary = dict(
            config=args.config,
            n_particles=sim.solver.n_particles,
            n_grid=sim.solver.n_grid,
            substep_dt=sim.dt,
            substep_dyn_dt=sim.dynamics_dt,
            frames_total=len(total),
            warmup_skipped=warm,
            frames_used_for_avg=len(total) - warm,
            mpm_ms_per_frame_mean=avg,
            mpm_ms_per_frame_median=statistics.median(physics[warm:]),
            export_ms_per_frame_mean=statistics.mean(total[warm:]) - avg,
            total_ms_per_frame_mean=statistics.mean(total[warm:]),
        )
        (output / "profile_C2.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )
    print(
        f"Completed {sim.frame_count} frames, {sim.solver.n_particles} particles, t={sim.solver.time:.6g} s"
    )
