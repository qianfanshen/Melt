"""Object silhouette from the solver's occupancy grid, for mask supervision.

Rays through every pixel centre sample the occupancy grid trilinearly at `n_samples` depths between
`near` and `far` (camera z), the samples are composited as opacities, and pixels whose accumulated
opacity reaches `alpha_threshold` are covered. This reproduces the PyTorch3D volume renderer used for
the paper (``NDCMultinomialRaysampler`` + ``EmissionAbsorptionRaymarcher`` on a ``Volumes`` grid with
voxel centres at (i + 0.5) / n) in plain PyTorch.
"""

import torch
import torch.nn.functional as F


class SilhouetteRenderer:
    """Binary silhouettes of `cell_occ` grids seen by a :class:`MaskCamera`.

    The occupancy field is the particle mass splatted with the MPM kernel, so it extends about a cell
    beyond the material. With `occ_iso` set, the field is cut at `occ_iso` times a reference interior
    level (the 0.9 quantile of the nonzero occupancy of the first grid rendered, kept afterwards) so the
    silhouette sits on the material surface. Without it, the field is normalised by its maximum.
    """

    def __init__(
        self,
        camera,
        *,
        occ_iso=None,
        n_samples=256,
        near=0.01,
        far=3.0,
        alpha_threshold=0.05,
        rows_per_chunk=16,
        device="cuda:0",
    ):
        self.camera = camera
        self.occ_iso = occ_iso
        self.alpha_threshold = alpha_threshold
        self.rows_per_chunk = rows_per_chunk
        self.device = torch.device(device)
        self.reference = None
        cam = camera
        f32 = dict(dtype=torch.float32, device=self.device)
        u = (torch.arange(cam.width, **f32) + 0.5 - (cam.cx + cam.shift_px[0])) / cam.fx
        v = (torch.arange(cam.height, **f32) + 0.5 - (cam.cy + cam.shift_px[1])) / cam.fy
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        self._dirs = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)  # (H, W, 3), unit camera z
        self._depths = torch.linspace(near, far, n_samples, **f32)
        self._R = torch.as_tensor(cam.R, **f32)
        self._t = torch.as_tensor(cam.t, **f32)

    def _density(self, occ):
        grid = occ.to(self.device, torch.float32)
        if self.occ_iso is None:
            return grid / (grid.max() + 1e-8)
        if self.reference is None:
            nz = grid[grid > 1e-6]
            # torch.quantile has an input limit: use a fixed subsample for determinism
            if nz.numel() > 1_000_000:
                g = torch.Generator(device=nz.device).manual_seed(0)
                nz = nz[torch.randperm(nz.numel(), generator=g, device=nz.device)[:1_000_000]]
            self.reference = float(torch.quantile(nz, 0.9))
        return (grid >= self.occ_iso * self.reference).float()

    @torch.no_grad()
    def __call__(self, occ):
        """`occ`: (X, Y, Z) occupancy over the unit domain. Returns a (H, W) bool mask."""
        dens = self._density(torch.as_tensor(occ))
        n = dens.shape[0]
        vol = dens.permute(2, 1, 0).contiguous()[None, None]  # (1, 1, Z, Y, X)
        half = (n - 1) / (2.0 * n)  # local [-1, 1] spans voxel centres (i + 0.5) / n
        H = self.camera.height
        out = torch.empty((H, self.camera.width), dtype=torch.bool, device=self.device)
        for r0 in range(0, H, self.rows_per_chunk):
            d = self._dirs[r0 : r0 + self.rows_per_chunk]  # (h, W, 3)
            p_cam = d[:, :, None, :] * self._depths[None, None, :, None]  # (h, W, S, 3)
            p_sim = (p_cam - self._t) @ self._R  # R^T (p - t)
            local = (p_sim - 0.5) / half
            s = F.grid_sample(
                vol, local[None], mode="bilinear", padding_mode="zeros", align_corners=True
            )[0, 0]  # (h, W, S)
            alpha = 1.0 - torch.prod(1.0 - s, dim=-1)
            out[r0 : r0 + self.rows_per_chunk] = alpha >= self.alpha_threshold
        return out


def iou(pred, gt, eps=1e-7):
    """IoU of two binary masks (torch tensors)."""
    pred, gt = pred.bool(), gt.bool()
    return float((pred & gt).sum()) / (float((pred | gt).sum()) + eps)
