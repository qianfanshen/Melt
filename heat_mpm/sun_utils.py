"""Sun + sky directional radiation helpers (lighting <-> heat coupling).

The same sun direction is used by the renderer (sun lamp) and by the solver
(`set_theta_of_radiation_directional`), and static scene geometry occludes both,
so cast shadows seen in the image are exactly the regions that are not heated.
"""

import os

import numpy as np


def sun_direction(elevation_deg, azimuth_deg):
    """Unit vector pointing from the scene towards the sun (Z up, azimuth from +x to +y)."""
    el, az = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
    return np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32
    )


def sun_sky_samples(elevation_deg, azimuth_deg, sky_fraction=0.15, n_sky=8):
    """K = 1 + n_sky directions: the sun (weight 1 - sky_fraction) plus a cosine-ish
    spread of sky directions sharing sky_fraction. Weights sum to 1."""
    if n_sky < 0 or not 0.0 <= sky_fraction <= 1.0:
        raise ValueError("n_sky must be nonnegative and sky_fraction in [0, 1]")
    dirs = [sun_direction(elevation_deg, azimuth_deg)]
    weights = [1.0 - sky_fraction if n_sky > 0 else 1.0]
    for i in range(n_sky):
        az = 360.0 * (i + 0.5) / n_sky
        el = 35.0 if i % 2 == 0 else 65.0
        dirs.append(sun_direction(el, az))
        weights.append(sky_fraction / n_sky)
    return np.stack(dirs).astype(np.float32), np.asarray(weights, dtype=np.float32)


def static_occupancy_from_sdf(geo_path, n_grid, shell=None, *, grid_lim=1.0):
    """Occupancy (n_grid-1)^3 of the SDF-collider scene on the simulation grid.

    The scene SDFs are thin shells around the reconstructed surface, so a cell is
    occupied when the SDF magnitude at (or right around) its centre is below
    `shell` (default: 0.6 simulation cells)."""
    sdf = np.load(os.path.join(geo_path, "sdf.npy"), mmap_mode="r")
    meta = load_sdf_metadata(geo_path)
    mw, vs = np.asarray(meta["min_world"], dtype=np.float64), float(meta["voxel_size"])
    dx = grid_lim / n_grid
    shell = 0.6 * dx if shell is None else shell
    n = n_grid - 1
    c = (np.arange(n) + 0.5) * dx
    occ = np.zeros((n, n, n), dtype=np.float32)
    nx, ny, nz = sdf.shape
    # sample cell centre plus +-1 SDF voxel along each axis (min over the stencil)
    for off in [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
        ix = np.round((c - mw[0]) / vs).astype(int) + off[0]
        iy = np.round((c - mw[1]) / vs).astype(int) + off[1]
        iz = np.round((c - mw[2]) / vs).astype(int) + off[2]
        vx, vy, vz = (ix >= 0) & (ix < nx), (iy >= 0) & (iy < ny), (iz >= 0) & (iz < nz)
        sub = np.asarray(
            sdf[np.ix_(np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1), np.clip(iz, 0, nz - 1))]
        )
        hit = (np.abs(sub) < shell) & vx[:, None, None] & vy[None, :, None] & vz[None, None, :]
        occ[hit] = 1.0
    return occ


def interp_keyframes(keys, t, name, default):
    """Piecewise-linear lookup of `name` in a list of {"time": .., name: ..} keyframes."""
    ks = [k for k in keys if name in k]
    if not ks:
        return default
    return float(np.interp(t, [k["time"] for k in ks], [k[name] for k in ks]))


def load_sdf_metadata(geo_path):
    """Use JSON metadata when available. Legacy meta.npy requires trusted scene files."""
    import json

    path = os.path.join(geo_path, "meta.json")
    if os.path.isfile(path):
        with open(path, encoding="utf8") as file:
            return json.load(file)
    return np.load(os.path.join(geo_path, "meta.npy"), allow_pickle=True).item()
