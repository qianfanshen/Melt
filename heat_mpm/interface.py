"""Exterior, wall-aware interfacial area on a particle-scale auxiliary grid."""

import numpy as np
from scipy import ndimage as nd


class ExteriorArea:
    """Freeze grid pitch at initialization to keep it independent of evaporation."""

    def __init__(self, volumes, boundary, *, bottom=0.0):
        self.bottom = bottom
        if not np.size(volumes):
            raise ValueError("No reference particle volumes")
        self.pitch = 2 * float(np.cbrt(np.median(np.asarray(volumes, dtype=float))))
        if not np.isfinite(self.pitch) or self.pitch <= 0:
            raise ValueError("Invalid reference particle volumes")
        self.bed = boundary.get("particle_bed")
        if self.bed:
            self.height = np.load(self.bed["path"])
        self.colliders = boundary.get("colliders", [])

    def walls(self, origin, shape, time):
        h = self.pitch
        x, y, z = np.ix_(*[(np.arange(n) + o + 0.5) * h for n, o in zip(shape, origin)])
        mask = np.zeros(shape, bool)
        if self.bed:
            b = self.bed
            uv = np.broadcast_arrays(
                *[(a[..., 0] - u) / b["spacing"] for a, u in zip((x, y), b["origin"])]
            )
            top = nd.map_coordinates(self.height, uv, order=1, mode="constant", cval=-np.inf)
            mask |= z <= top[..., None] + b.get("clearance", 0)
        for c in self.colliders:
            if c["type"] == "cylinder_cup":
                cx, cy, cz = c.get("center", (0.5, 0.5, 0.1))
                if c.get("use_bottom_z"):
                    cz = self.bottom + c.get("z_offset", 0.0)
                # Same polygonal cross section as the slip collider.
                n = c.get("n_sides", 24)
                a = np.pi / n
                angle = (np.arctan2(y - cy, x - cx) + a) % (2 * a) - a
                radial = np.hypot(x - cx, y - cy) * np.cos(angle)
                mask |= (z < cz) | (
                    (radial >= c.get("radius", 0.15)) & (z <= cz + c.get("height", 0.4))
                )
            elif c["type"] == "surface" and time >= c.get("start_time", 0.0):
                point = list(c.get("point_offset", c.get("point", (0.5, 0.5, 0.0))))
                if "point_offset" in c and c.get("use_bottom_z"):
                    point[2] += self.bottom
                mask |= sum((v - u) * d for v, u, d in zip((x, y, z), point, c["normal"])) < 0
            elif c["type"] == "dish":
                cx, cy, cz = c["center"]
                a, b, xx, yy, xy = c["coeffs"]
                u, v = x - cx, y - cy
                mask |= z < cz + a * u + b * v + xx * u * u + yy * v * v + xy * u * v
        return mask

    def __call__(self, positions, volumes, *, time=0.0):
        """Area in m² per active particle, including non-evaporating solids."""
        positions, volumes = np.asarray(positions), np.asarray(volumes)
        if positions.shape != (volumes.size, 3) or volumes.ndim != 1:
            raise ValueError("Expected N x 3 positions and N volumes")
        if (
            not np.isfinite(positions).all()
            or not np.isfinite(volumes).all()
            or np.any(volumes <= 0)
        ):
            raise ValueError("Expected finite positions and positive volumes")
        if not len(positions):
            return np.empty(0)
        h = self.pitch
        ijk = np.floor(positions / h).astype(np.int64)
        origin = ijk.min(0) - 3
        ijk -= origin
        shape = tuple(ijk.max(0) + 4)
        if np.prod(shape, dtype=float) > 32000000:
            raise ValueError("Exterior area grid too large for dense evaluation")
        index = np.ravel_multi_index(ijk.T, shape)
        volume = np.bincount(index, weights=volumes, minlength=int(np.prod(shape)))
        occupied = (volume > 0).reshape(shape)
        # Occupied cells take precedence at partial contact. Only face-connected
        # air reaching the padded box can receive heat, water or momentum.
        labels, count = nd.label(~(occupied | self.walls(origin, shape, time)))
        outside = np.zeros(count + 1, bool)
        for axis in range(3):
            outside[np.take(labels, [0, -1], axis=axis)] = True
        outside[0] = False
        air = outside[labels]
        # Project oriented voxel faces onto the local tangent plane. Evaluating
        # normals on faces keeps opposite sides of a single-cell sheet separate.
        field = nd.gaussian_filter(air.astype("f"), 0.9, mode="nearest")
        gradients = [g.ravel() for g in np.gradient(field)]
        area = np.zeros_like(volume)
        for axis, stride in enumerate(np.array(air.strides) // air.itemsize):
            for sign in [-1, 1]:
                face = np.flatnonzero(occupied & np.roll(air, -sign, axis))
                other = face + sign * stride
                n = [g[face] + g[other] for g in gradients]
                norm = np.sqrt(sum(d * d for d in n))
                area[face] += np.maximum(0, sign * n[axis]) / np.maximum(norm, 1.0e-12)
        # Bound a lone sub-grid droplet's contribution by its equivalent sphere.
        cells = np.flatnonzero(area)
        area[cells] = np.minimum(area[cells] * h * h, np.cbrt(36 * np.pi * volume[cells] ** 2))
        area[cells] /= volume[cells]
        return area[index] * volumes
