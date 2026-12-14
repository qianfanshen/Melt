"""First contact of parallel fog trajectories with a mesh and frozen droplets."""

import numpy as np


class RimeCollector:
    """Rasterize in a local frame whose positive z axis points downwind.

    Pass triangles shaped (faces, 3, 3). Optional per-corner UVs and a 2D
    opacity map exclude the transparent parts of leaf cards. Each depth is
    the incoming parcel centre's first point of contact along its ray.
    """

    def __init__(self, triangles, *, pitch, radius, uv_faces=None, mask=None):
        faces = np.asarray(triangles, dtype=float)
        if (
            faces.ndim != 3
            or faces.shape[1:] != (3, 3)
            or not len(faces)
            or not np.isfinite(faces).all()
        ):
            raise ValueError("Expected finite triangles shaped (faces, 3, 3)")
        if pitch <= 0 or radius <= 0:
            raise ValueError("pitch and radius must be positive")
        if uv_faces is not None or mask is not None:
            uv_faces = np.asarray(uv_faces, dtype=float)
            mask = np.asarray(mask, dtype=float)
            if uv_faces.shape != faces.shape[:2] + (2,) or mask.ndim != 2 or not mask.size:
                raise ValueError("Supply UVs for every corner and a nonempty 2D alpha mask")
        self.radius = radius
        self.pitch = pitch
        self.origin = faces[:, :, :2].min((0, 1)) - 3 * radius
        extent = faces[:, :, :2].max((0, 1)) + 3 * radius - self.origin
        dims = tuple(np.ceil(extent / pitch).astype(int) + 1)
        self.surface = np.full(dims, np.inf)
        cosine = np.zeros(dims)
        _first_surface(faces, self.surface, cosine, self.origin, pitch, uv_faces, mask)
        self.depth = self.surface - radius / np.maximum(0.30, cosine)
        self.obstacle = np.full(dims, -1, dtype=np.int32)

    def freeze(self, points, ids):
        """Update occlusion using newly frozen parcel indices and downwind positions."""
        points = np.asarray(points, dtype=float)
        ids = np.asarray(ids, dtype=int)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or ids.ndim != 1
            or (ids < 0).any()
            or (ids >= len(points)).any()
        ):
            raise ValueError("Expected (N, 3) points and valid indices")
        cells = np.rint((points[:, :2] - self.origin) / self.pitch).astype(np.int64)
        _add_ice(points, ids, cells, self.depth, self.obstacle, self.pitch, self.radius)


def _first_surface(triangles, depths, normal_cos, origin, pitch, uv_faces=None, mask=None):
    for face_id, face in enumerate(triangles):
        a, b, c = face
        ux, uy = b[:2] - a[:2]
        vx, vy = c[:2] - a[:2]
        det = ux * vy - uy * vx
        if abs(det) < 1.0e-16:
            continue
        cross = np.cross(b - a, c - a)
        cosine = abs(cross[2]) / np.sqrt(np.sum(cross**2))
        for i in range(
            max(0, int(np.floor((min(a[0], b[0], c[0]) - origin[0]) / pitch))),
            min(depths.shape[0], int(np.ceil((max(a[0], b[0], c[0]) - origin[0]) / pitch)) + 1),
        ):
            for j in range(
                max(0, int(np.floor((min(a[1], b[1], c[1]) - origin[1]) / pitch))),
                min(depths.shape[1], int(np.ceil((max(a[1], b[1], c[1]) - origin[1]) / pitch)) + 1),
            ):
                x, y = origin[0] + i * pitch - a[0], origin[1] + j * pitch - a[1]
                u = (x * vy - y * vx) / det
                v = (ux * y - uy * x) / det
                if min(u, v, 1.0 - u - v) < 0:
                    continue
                d = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                if d >= depths[i, j]:
                    continue
                if mask is not None and uv_faces is not None:
                    ta, tb, tc = uv_faces[face_id]
                    tex = ta + u * (tb - ta) + v * (tc - ta)
                    h, w = mask.shape
                    tx = tex[0] * w - 0.5
                    ty = (1 - tex[1]) * h - 0.5
                    ix = int(np.floor(tx))
                    iy = int(np.floor(ty))
                    fx = tx - ix
                    fy = ty - iy
                    top = (1 - fx) * mask[iy % h, ix % w] + fx * mask[iy % h, (ix + 1) % w]
                    bot = (1 - fx) * mask[(iy + 1) % h, ix % w] + fx * mask[
                        (iy + 1) % h, (ix + 1) % w
                    ]
                    if (1 - fy) * top + fy * bot <= 0.5:
                        continue
                depths[i, j] = d
                normal_cos[i, j] = cosine


def _add_ice(points, ids, cells, depth, obstacle, pitch, radius):
    # The incoming parcel centre first touches a frozen sphere at two radii.
    reach = int(np.ceil(2 * radius / pitch))
    for idx in ids:
        i, j = cells[idx]
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                u, v = i + di, j + dj
                distance2 = (di * di + dj * dj) * pitch * pitch
                if (
                    0 <= u < depth.shape[0]
                    and 0 <= v < depth.shape[1]
                    and distance2 < (2 * radius) ** 2
                ):
                    front = points[idx, 2] - np.sqrt((2 * radius) ** 2 - distance2)
                    if front < depth[u, v]:
                        depth[u, v] = front
                        obstacle[u, v] = idx
