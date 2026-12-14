"""HDR envmap loader + median-cut importance sampler for the directional radiation boundary.

Convention:
- Latlong (equirectangular) HDR. Pixel (i, j) in (H, W) corresponds to
    theta (polar from +Z) = (i + 0.5) / H * pi          in [0, pi]
    phi   (azimuth from +X, ccw looking from +Z) = pi - (j + 0.5) / W * 2pi   (Cycles equirect convention)
- 3D direction (Z-up world, matching MPM grid + Blender world):
    d = (sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta))
- The world<->grid transform is isotropic scale + pure translation, so
  directions are identical in both spaces — no conversion needed.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Rec.709 luminance coefficients
LUM_COEFF = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


@dataclass
class Region:
    i0: int  # row start (inclusive)
    i1: int  # row end (exclusive)
    j0: int  # col start (inclusive)
    j1: int  # col end (exclusive)
    energy: float  # sum of weighted luminance in region


def load_envmap(path: str) -> np.ndarray:
    """Load HDR envmap (.hdr/.exr) -> (H, W, 3) float32 linear RGB."""
    import imageio.v3 as iio

    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return np.asarray(img, dtype=np.float32)


def luminance_with_solid_angle(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel luminance weighted by sin(theta) for solid-angle in latlong.

    Returns weighted_L[i, j] = L[i, j] * sin(theta_i) where
    theta_i = (i + 0.5) / H * pi.
    """
    H, W = rgb.shape[:2]
    lum = rgb @ LUM_COEFF.astype(rgb.dtype)
    theta = (np.arange(H, dtype=np.float64) + 0.5) * np.pi / H
    sin_theta = np.sin(theta)[:, None]  # (H, 1)
    return (lum * sin_theta).astype(np.float64)


def _summed_area(arr: np.ndarray) -> np.ndarray:
    """2D summed-area table; returns (H+1, W+1) so region sum is O(1)."""
    sat = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat


def region_sum(sat: np.ndarray, i0: int, i1: int, j0: int, j1: int) -> float:
    """Inclusive [i0, i1) x [j0, j1) energy from summed-area table."""
    return float(sat[i1, j1] - sat[i0, j1] - sat[i1, j0] + sat[i0, j0])


def pixel_direction_grid(H: int, W: int) -> np.ndarray:
    """(H, W, 3) Z-up direction for each lat-long pixel."""
    i = np.arange(H, dtype=np.float64)[:, None]
    j = np.arange(W, dtype=np.float64)[None, :]
    theta = (i + 0.5) / H * np.pi
    # Same lat-long convention as the renderer (Blender/Cycles equirectangular:

    # directions the rendered light comes from. (The earlier phi = 2*pi*u was the
    # mirror image of what Cycles displays.)
    phi = np.pi - (j + 0.5) / W * 2.0 * np.pi
    sin_t = np.sin(theta)
    dirs = np.empty((H, W, 3), dtype=np.float64)
    dirs[..., 0] = sin_t * np.cos(phi)
    dirs[..., 1] = sin_t * np.sin(phi)
    dirs[..., 2] = np.cos(theta) * np.ones_like(sin_t * np.cos(phi))
    return dirs


def _split_region(sat: np.ndarray, r: Region) -> Tuple[Region, Region]:
    """Split r along its longer (sin-theta-weighted) physical extent at the
    median energy line. Returns two child regions with updated energy."""
    H = sat.shape[0] - 1
    W = sat.shape[1] - 1
    # Physical extent of region:
    # height in radians: (i1 - i0) / H * pi
    # width in radians (at region center latitude): (j1 - j0) / W * 2pi * sin(theta_center)
    di = r.i1 - r.i0
    dj = r.j1 - r.j0
    theta_center = (0.5 * (r.i0 + r.i1)) / H * np.pi
    h_phys = di / H * np.pi
    w_phys = dj / W * 2.0 * np.pi * max(np.sin(theta_center), 1e-6)

    if h_phys >= w_phys:
        # split horizontally (along i)
        target = 0.5 * r.energy
        # binary search for the smallest split_i s.t. sum(rows i0..split_i) >= target
        lo, hi = r.i0 + 1, r.i1 - 1
        while lo < hi:
            mid = (lo + hi) // 2
            top = region_sum(sat, r.i0, mid, r.j0, r.j1)
            if top < target:
                lo = mid + 1
            else:
                hi = mid
        split_i = lo
        e_top = region_sum(sat, r.i0, split_i, r.j0, r.j1)
        e_bot = r.energy - e_top
        return (Region(r.i0, split_i, r.j0, r.j1, e_top), Region(split_i, r.i1, r.j0, r.j1, e_bot))
    else:
        target = 0.5 * r.energy
        lo, hi = r.j0 + 1, r.j1 - 1
        while lo < hi:
            mid = (lo + hi) // 2
            left = region_sum(sat, r.i0, r.i1, r.j0, mid)
            if left < target:
                lo = mid + 1
            else:
                hi = mid
        split_j = lo
        e_left = region_sum(sat, r.i0, r.i1, r.j0, split_j)
        e_right = r.energy - e_left
        return (
            Region(r.i0, r.i1, r.j0, split_j, e_left),
            Region(r.i0, r.i1, split_j, r.j1, e_right),
        )


def median_cut(weighted_lum: np.ndarray, K: int) -> List[Region]:
    """Median-cut into K regions. K must be >= 1; not necessarily a power of 2:
    we always split the highest-energy region until len == K."""
    H, W = weighted_lum.shape
    sat = _summed_area(weighted_lum)
    total = region_sum(sat, 0, H, 0, W)
    regions = [Region(0, H, 0, W, total)]
    while len(regions) < K:
        # pop highest-energy region
        idx = max(range(len(regions)), key=lambda k: regions[k].energy)
        r = regions.pop(idx)
        if r.i1 - r.i0 < 2 and r.j1 - r.j0 < 2:
            regions.append(r)
            break  # cannot split a 1x1 region further
        a, b = _split_region(sat, r)
        regions.append(a)
        regions.append(b)
    return regions


def region_centroid_direction(
    weighted_lum: np.ndarray, dir_grid: np.ndarray, r: Region
) -> Tuple[np.ndarray, float]:
    """Energy-weighted 3D direction centroid of region r. Handles equirectangular
    seam correctly (a region wrapping j=0/W=W has its centroid computed in 3D,
    not in (i, j) pixel coords).
    Returns (unit_dir[3], integrated_energy)."""
    sub_L = weighted_lum[r.i0 : r.i1, r.j0 : r.j1]  # (h, w)
    sub_d = dir_grid[r.i0 : r.i1, r.j0 : r.j1]  # (h, w, 3)
    e = float(sub_L.sum())
    if e <= 0.0:
        # degenerate: take geometric mid-direction
        d = sub_d.reshape(-1, 3).mean(axis=0)
    else:
        d = (sub_L[..., None] * sub_d).reshape(-1, 3).sum(axis=0) / e
    n = np.linalg.norm(d)
    if n < 1e-12:
        # symmetric region (e.g. full sphere with uniform light): fall back to bbox center
        sub_d_mean = sub_d.reshape(-1, 3).mean(axis=0)
        nm = np.linalg.norm(sub_d_mean)
        d = sub_d_mean / (nm + 1e-30) if nm > 1e-12 else np.array([1.0, 0.0, 0.0])
    else:
        d = d / n
    return d, e


def sample_envmap(
    envmap_path: str,
    K: int,
    *,
    phi_offset_deg: float = 0.0,
) -> dict:
    """Top-level: load envmap, median-cut into K samples, return dict.

    phi_offset_deg: rotates the longitude origin (default 0 -> phi=0 maps to +X).
    Use this to align Blender's envmap mapping convention if needed.

    Returns dict with:
      dirs:     (K, 3) float64 unit directions (Z-up world == grid)
      weights:  (K,)   float64 normalized to sum=1
      energy:   (K,)   float64 raw integrated luminance per region
      meta:     {envmap_path, K, phi_offset_deg, total_energy, H, W}
    """
    rgb = load_envmap(envmap_path)
    H, W = rgb.shape[:2]
    weighted = luminance_with_solid_angle(rgb)
    dir_grid = pixel_direction_grid(H, W)
    regions = median_cut(weighted, K)

    dirs = np.zeros((len(regions), 3), dtype=np.float64)
    energy = np.zeros(len(regions), dtype=np.float64)
    for k, r in enumerate(regions):
        d, e = region_centroid_direction(weighted, dir_grid, r)
        dirs[k] = d
        energy[k] = e

    if phi_offset_deg != 0.0:
        # rotate dirs around +Z by phi_offset
        rad = np.deg2rad(phi_offset_deg)
        c, s = np.cos(rad), np.sin(rad)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        dirs = dirs @ Rz.T

    total = energy.sum()
    weights = energy / total if total > 0 else np.full(len(regions), 1.0 / len(regions))

    return {
        "dirs": dirs,
        "weights": weights.astype(np.float64),
        "energy": energy,
        "meta": {
            "envmap_path": envmap_path,
            "K": int(len(regions)),
            "phi_offset_deg": float(phi_offset_deg),
            "total_energy": float(total),
            "H": int(H),
            "W": int(W),
        },
    }
