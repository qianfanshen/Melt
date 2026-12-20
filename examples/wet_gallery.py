"""Run an experimental moist-air variant of an existing forward asset pack."""

import argparse
import json
from pathlib import Path

from heat_mpm import Simulation, save_frame
from heat_mpm.gallery import moist_air_scene

DEFAULT = Path(__file__).resolve().parent / "forward"


def scene(name, folder=DEFAULT, *, gallery=False, evaporation=None, backend=None):
    path = Path(folder).resolve()
    if name not in ("butter", "coffee"):
        raise ValueError("Unknown wet scene")
    relative = Path("gallery") / (name + ".json")
    legacy = Path("legacy") / relative.name
    if not gallery and (path / legacy).is_file():
        relative = legacy
    cfg = json.loads((path / relative).read_text())

    def resolve(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str) and v.startswith("data/"):
                    node[k] = str(path / v)
                else:
                    resolve(v)
        elif isinstance(node, list):
            for v in node:
                resolve(v)

    resolve(cfg)
    if "moist_air" in cfg:
        if evaporation is not None:
            cfg["moist_air"]["evaporation"] = evaporation
        if backend is not None:
            cfg["moist_air"]["backend"] = backend
        return cfg
    return moist_air_scene(
        name, cfg, gallery=gallery, evaporation=evaporation is not False, backend=backend or "auto"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["butter", "coffee"])
    parser.add_argument(
        "--evaporation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Surface water exchange including latent heat",
    )
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument(
        "--gallery", action="store_true", help="Apply the wall-aware butter or coffee preset"
    )
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("frames must be positive")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    sim = Simulation(
        scene(
            args.name,
            args.folder,
            gallery=args.gallery,
            evaporation=args.evaporation,
            backend=args.backend,
        ),
        device=args.device,
    )
    print(args.name, "initial", sim.water.initial, flush=True)
    for _ in range(min(args.frames, sim.max_frames)):
        sim.advance()
        if args.out:
            save_frame(sim, args.out, surface_only=True)
        if sim.frame_count % 50 == 0:
            print(sim.frame_count, sim.water.budget(), flush=True)
    print(args.name, sim.frame_count, sim.water.budget(), flush=True)
