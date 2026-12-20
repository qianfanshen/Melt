"""CUDA finite-volume air. Pressure uses separable orthonormal cosine matrices."""

import torch

from .moist_air import MoistAir


class CudaAir(MoistAir):
    xp = torch

    def __init__(self, cfg, length, device):
        super().__init__(cfg, length)
        self.state = torch.as_tensor(self.state, device=device)
        self.water, self.heat, self.momentum = (
            self.state[..., 0],
            self.state[..., 1],
            self.state[..., 2:],
        )
        self.eigen = torch.as_tensor(self.eigen, device=device)
        n = cfg.cells
        k = torch.arange(n, device=device, dtype=torch.float64)
        self.cosine = (2 / n) ** 0.5 * torch.cos((torch.pi / n) * k[:, None] * (k + 0.5))
        self.cosine[0] *= 2**-0.5

    def _groups(self, x):
        n = self.cfg.cells
        i, j, k = (x / self.dx).long().clamp_(0, n - 1).unbind(1)
        cell = (i * n + j) * n + k

        def group(a):
            return a.new_zeros(n**3).scatter_add_(0, cell, a)

        return cell, group

    def _poisson(self, divergence):
        def transform(field, matrix):
            for _ in range(3):
                field = (field @ matrix.T).permute(2, 0, 1)
            return field

        rhs = transform(divergence, self.cosine)
        rhs[0, 0, 0] = 0
        return transform(rhs / self.eigen, self.cosine.T)
