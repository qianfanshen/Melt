"""Face-connected exterior area on CUDA. The virtual root zero denotes outside air."""

import math

import torch
import warp as wp

from .interface import ExteriorArea


@wp.kernel
def _seed(parent: wp.array(dtype=int), blocked: wp.array(dtype=wp.bool), nx: int, ny: int, nz: int):
    i = wp.tid()
    x = i // (ny * nz)
    y = (i // nz) % ny
    z = i % nz
    label = i + 1
    if blocked[i]:
        label = -1
    elif x == 0 or x == nx - 1 or y == 0 or y == ny - 1 or z == 0 or z == nz - 1:
        label = 0
    parent[i + 1] = label


@wp.func
def _root(parent: wp.array(dtype=int), idx: int):
    p = idx
    while parent[p] != p:
        p = parent[p]
    return p


@wp.func
def _union(parent: wp.array(dtype=int), i: int, j: int):
    if parent[j] < 0:
        return
    # Link only a current root to a smaller label. If another thread
    # already hooked that root, re-find the two representatives.
    a = _root(parent, i)
    b = _root(parent, j)
    while a != b:
        hi = wp.max(a, b)
        lo = wp.min(a, b)
        if wp.atomic_cas(parent, hi, hi, lo) == hi:
            break
        a = _root(parent, hi)
        b = _root(parent, lo)


@wp.kernel
def _connect(parent: wp.array(dtype=int), ny: int, nz: int):
    i = wp.tid()
    p = i + 1
    if parent[p] < 0:
        return
    if i >= ny * nz:
        _union(parent, p, p - ny * nz)
    if (i // nz) % ny != 0:
        _union(parent, p, p - nz)
    if i % nz != 0:
        _union(parent, p, p - 1)


@wp.kernel
def _outside(parent: wp.array(dtype=int), air: wp.array(dtype=float)):
    i = wp.tid()
    air[i] = 0.0
    if parent[i + 1] >= 0:
        if _root(parent, i + 1) == 0:
            air[i] = 1.0


@wp.kernel
def _blur(
    src: wp.array(dtype=float),
    dst: wp.array(dtype=float),
    weights: wp.array(dtype=float),
    stride: int,
    n: int,
):
    i = wp.tid()
    k = (i // stride) % n
    s = float(0.0)
    for d in range(-4, 5):
        j = i + (wp.clamp(k + d, 0, n - 1) - k) * stride
        s += weights[d + 4] * src[j]
    dst[i] = s


@wp.func
def _normal(src: wp.array(dtype=float), i: int, sx: int, sy: int):
    return wp.vec3(src[i + sx] - src[i - sx], src[i + sy] - src[i - sy], src[i + 1] - src[i - 1])


@wp.kernel
def _project(
    volume: wp.array(dtype=wp.float64),
    air: wp.array(dtype=float),
    field: wp.array(dtype=float),
    scale: wp.array(dtype=wp.float64),
    sx: int,
    sy: int,
    h2: wp.float64,
):
    i = wp.tid()
    v = volume[i]
    if v <= wp.float64(0.0):
        return
    # The material bounding box has a three-cell halo on all axes.
    n = _normal(field, i, sx, sy)
    strides = wp.vec3i(sx, sy, 1)
    area = wp.float64(0.0)
    for d in range(3):
        for side in range(2):
            sign = side * 2 - 1
            j = i + sign * strides[d]
            if air[j] > 0.0:
                g = n + _normal(field, j, sx, sy)
                area += wp.float64(wp.max(float(sign) * g[d], 0.0) / wp.max(wp.length(g), 2.0e-12))
    sphere = wp.pow(wp.float64(113.09733552923255) * v * v, wp.float64(1.0) / wp.float64(3.0))
    scale[i] = wp.min(h2 * area, sphere) / v


class CudaExterior(ExteriorArea):
    """Only the initial pitch and the per-step six bounding indices use host scalars."""

    def __init__(self, volumes, boundary, *, bottom=0.0):
        # Initialize once. Equal median convention for even and odd particle counts.
        ordered = torch.sort(volumes).values
        n = len(ordered)
        median = float(ordered[(n - 1) // 2 : n // 2 + 1].double().mean())
        super().__init__([median], boundary, bottom=bottom)
        self.device = volumes.device
        self.pitch_tensor = torch.tensor(self.pitch, device=self.device, dtype=torch.float64)
        if self.bed:
            self.height = torch.as_tensor(self.height, device=self.device, dtype=torch.float64)
        w = torch.arange(-4, 5, device=self.device, dtype=torch.float64)
        self.weights = torch.softmax(-0.5 * (w / 0.9) ** 2, dim=0).float()

    def walls(self, origin, shape, time):
        x, y, z = torch.meshgrid(
            *[
                (torch.arange(n, device=self.device, dtype=torch.float64) + o + 0.5) * self.pitch
                for n, o in zip(shape, origin)
            ],
            indexing="ij",
        )
        x, y, z = x[:, :1, :1], y[:1, :, :1], z[:1, :1, :]
        mask = torch.zeros(shape, device=self.device, dtype=torch.bool)
        if self.bed:
            b = self.bed
            u, v = [(a[..., 0] - o) / b["spacing"] for a, o in zip((x, y), b["origin"])]
            nx, ny = self.height.shape
            valid = (u >= 0) & (v >= 0) & (u <= nx - 1) & (v <= ny - 1)
            i, j = u.long().clamp(0, nx - 2), v.long().clamp(0, ny - 2)
            lo = torch.lerp(self.height[i, j], self.height[i + 1, j], u - i)
            hi = torch.lerp(self.height[i, j + 1], self.height[i + 1, j + 1], u - i)
            top = torch.lerp(lo, hi, v - j) + b.get("clearance", 0.0)
            mask |= valid[..., None] & (z <= top[..., None])
        for c in self.colliders:
            if c["type"] == "cylinder_cup":
                cx, cy, cz = c.get("center", (0.5, 0.5, 0.1))
                if c.get("use_bottom_z"):
                    cz = self.bottom + c.get("z_offset", 0.0)
                a = math.pi / c.get("n_sides", 24)
                angle = (torch.atan2(y - cy, x - cx) + a) % (2 * a) - a
                radial = torch.hypot(x - cx, y - cy) * torch.cos(angle)
                mask |= (z < cz) | (
                    (radial >= c.get("radius", 0.15)) & (z <= cz + c.get("height", 0.4))
                )
            elif c["type"] == "surface" and time >= c.get("start_time", 0.0):
                point = list(c.get("point_offset", c.get("point", (0.5, 0.5, 0.0))))
                if "point_offset" in c and c.get("use_bottom_z"):
                    point[2] += self.bottom
                mask |= sum((a - o) * d for a, o, d in zip((x, y, z), point, c["normal"])) < 0
            elif c["type"] == "dish":
                cx, cy, cz = c["center"]
                a, b, xx, yy, xy = c["coeffs"]
                u, v = x - cx, y - cy
                mask |= z < cz + a * u + b * v + xx * u * u + yy * v * v + xy * u * v
        return mask

    def __call__(self, positions, volumes, *, time=0.0, active=None):
        if not len(positions):
            return volumes.double()
        ijk = torch.floor(positions / self.pitch_tensor.to(positions.dtype)).long()
        if active is not None:
            # Inactive cells carry no material. Keep them inside the bounding box.
            if not active.all():
                if not active.any():
                    return torch.zeros_like(volumes, dtype=torch.float64)
                ijk = torch.where(active[:, None], ijk, ijk[active][:1])
            volumes = volumes * active
        low, high = torch.stack([ijk.amin(0) - 3, ijk.amax(0) + 4]).tolist()
        shape = tuple(b - a for a, b in zip(low, high))
        size = math.prod(shape)
        if min(shape) < 7 or size > 32000000:
            raise ValueError("Invalid exterior bounds or dense grid too large")
        nx, ny, nz = shape
        x, y, z = ijk.unbind(1)
        ids = ((x - low[0]) * ny + (y - low[1])) * nz + z - low[2]
        volume = torch.zeros(size, device=self.device, dtype=torch.float64)
        volume.scatter_add_(0, ids, volumes.double())
        blocked = self.walls(low, shape, time).flatten() | (volume > 0)
        parent = torch.zeros(size + 1, device=self.device, dtype=torch.int32)
        air = torch.empty(size, device=self.device, dtype=torch.float32)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))

        def launch(kernel, *args):
            wp.launch(
                kernel,
                dim=size,
                inputs=[wp.from_torch(a) if torch.is_tensor(a) else a for a in args],
                device=stream.device,
                stream=stream,
            )

        launch(_seed, parent, blocked, nx, ny, nz)
        launch(_connect, parent, ny, nz)
        launch(_outside, parent, air)
        tmp = torch.empty_like(air)
        field = torch.empty_like(air)
        launch(_blur, air, field, self.weights, ny * nz, nx)
        launch(_blur, field, tmp, self.weights, nz, ny)
        launch(_blur, tmp, field, self.weights, 1, nz)
        scale = torch.zeros_like(volume)
        launch(_project, volume, air, field, scale, ny * nz, nz, wp.float64(self.pitch**2))
        return scale[ids] * volumes
