"""Export optical density grids for the original normalized coffee cup."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULTS = json.loads(Path(__file__).with_name("coffee_mist.json").read_text())


def optical_density(
    mist,
    pitch,
    level,
    extinction=DEFAULTS["extinction"],
    *,
    spread=DEFAULTS["spread"],
    spread_gain=DEFAULTS["spread_gain"],
    horizontal_sigma=DEFAULTS["horizontal_sigma"],
    height_sigma=DEFAULTS["height_sigma"],
    spread_fraction=DEFAULTS["spread_fraction"],
):
    """Apply a cup mask and a near-surface falloff to a copy of the excess field."""
    if (
        not np.isfinite([horizontal_sigma, height_sigma]).all()
        or min(horizontal_sigma, height_sigma) <= 0
    ):
        raise ValueError("Expected positive, finite mist widths")
    if not 0 <= spread_fraction <= 1 or not np.isfinite(extinction) or extinction < 0:
        raise ValueError("Invalid spread fraction or extinction")
    if not np.isfinite(spread_gain) or spread_gain < 0:
        raise ValueError("Expected finite, nonnegative spread_gain")
    x, y, z = np.ogrid[tuple(slice(n) for n in mist.shape)]
    r = np.hypot((x + 0.5) * pitch - 0.5, (y + 0.5) * pitch - 0.5)
    z = (z + 0.5) * pitch
    above = np.maximum(z - level, 0)
    density = mist.astype(np.float32, copy=True)
    density *= 0.72 + 1.03 * np.exp(-0.5 * (above / 0.125) ** 2)
    density *= np.clip((z - level) / pitch + 0.5, 0, 1)
    density *= np.where(z < 0.66, r < 0.30, np.clip((0.44 - r) / 0.14, 0, 1))
    density *= np.clip((1 - z) / 0.34, 0, 1)
    density *= extinction
    if not spread or not density.any():
        return density

    # Distribute part of the visible plume across each horizontal slice.
    # Normalize every source against the in-cup kernel support before
    # applying the display gain. No gas or heat is added to the simulation.
    width = horizontal_sigma / pitch
    edge = np.clip((0.302 - r) / 0.038, 0, 1)
    weight = gaussian_filter(edge, (width, width, 0), mode="constant")
    core = density * (r < 0.30)
    diffuse = (
        gaussian_filter(core / np.maximum(weight, 1e-7), (width, width, 0), mode="constant") * edge
    )
    fraction = spread_fraction * np.exp(-0.5 * (above / height_sigma) ** 2)
    return (density + fraction * (spread_gain * diffuse - core)).astype(np.float32)


def export(source, out, extinction=DEFAULTS["extinction"], **options):
    levels = np.load(source / "level.npy")
    out.mkdir(parents=True)
    for i, level in enumerate(levels):
        with np.load(source / f"{i:04}.npz") as f:
            pitch = float(f["dx"])
            density = optical_density(f["mist"], pitch, level, extinction, **options)
        np.savez_compressed(
            out / f"{i:03}.npz",
            density=density,
            pitch=pitch,
            origin=np.full(3, pitch * 0.5),
            bubbles=np.empty((0, 4)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Output of coffee_replay.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--extinction", type=float, default=DEFAULTS["extinction"])
    parser.add_argument(
        "--spread",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS["spread"],
        help="Display lateral spread close to the liquid level",
    )
    parser.add_argument(
        "--spread-gain",
        type=float,
        default=DEFAULTS["spread_gain"],
        help="Optical gain on the spread component only. Use 1 for equal integrated density.",
    )
    args = parser.parse_args()
    export(args.source, args.out, args.extinction, spread=args.spread, spread_gain=args.spread_gain)
