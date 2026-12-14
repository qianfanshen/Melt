"""Keep connected ice at its rest shape until its constituent particles melt."""

import numpy as np
import warp as wp
from scipy.ndimage import label


@wp.kernel
def limit_passive_temperature(theta: wp.array(dtype=float), low: float, high: float):
    i = wp.tid()
    theta[i] = wp.clamp(theta[i], low, high)


@wp.kernel
def apply_targets(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    F: wp.array(dtype=wp.mat33),
    C: wp.array(dtype=wp.mat33),
    target: wp.array(dtype=wp.vec3),
    speed: wp.array(dtype=wp.vec3),
    active: wp.array(dtype=int),
):
    i = wp.tid()
    if active[i] != 0:
        x[i] = target[i]
        v[i] = speed[i]
        F[i] = wp.identity(n=3, dtype=float)
        C[i] = wp.mat33(0.0)


class IceCarving:
    """Bond the initial bottom layer to the plinth and release melt to the MPM solver."""

    def __init__(self, solver, config):
        self.rest = solver.mpm_state.particle_x.numpy().copy()
        self.previous = self.rest.copy()
        spacing = config["spacing"]
        self.floor = config["floor"]
        self.temperature_bounds = config.get("passive_temperature_range")
        lattice = np.rint((self.rest - self.rest.min(0)) / spacing).astype(int)
        if len(np.unique(lattice, axis=0)) != len(self.rest):
            raise ValueError("ice requires one rest particle per lattice site")
        self.sites = tuple(lattice.T)
        self.grid = np.zeros(lattice.max(0) + 1, dtype=bool)
        self.intact = np.ones(len(self.rest), bool)
        self.bonded = self.rest[:, 2] < self.floor + 1.2 * spacing

    def update(self, solver, dt, device):
        state = solver.mpm_state
        if self.temperature_bounds:
            wp.launch(
                limit_passive_temperature,
                dim=len(self.rest),
                inputs=[state.particle_theta, *self.temperature_bounds],
                device=device,
            )
        self.intact &= solver.mpm_model.material.numpy() != 6
        predicted = state.particle_x.numpy()
        self.grid[self.sites] = self.intact
        components, count = label(self.grid)
        membership = components[self.sites]

        for component in range(1, count + 1):
            indices = np.flatnonzero(membership == component)
            if np.any(self.bonded[indices]):
                predicted[indices] = self.rest[indices]
            elif len(indices) > 1:
                reference = self.rest[indices].astype(float)
                centered = reference - reference.mean(0)
                moved = predicted[indices].astype(float)
                centroid = moved.mean(0)
                # The determinant correction excludes a reflection when fitting a rigid piece.
                left, _, right = np.linalg.svd(centered.T @ (moved - centroid))
                left[:, -1] *= np.linalg.det(left @ right)
                piece = centered @ (left @ right) + centroid
                piece[:, 2] += max(0, self.floor - piece[:, 2].min())
                predicted[indices] = piece

        velocity = (predicted - self.previous) / dt
        wp.launch(
            apply_targets,
            dim=len(predicted),
            inputs=[
                state.particle_x,
                state.particle_v,
                state.particle_F,
                state.particle_C,
                wp.array(predicted, dtype=wp.vec3, device=device),
                wp.array(velocity, dtype=wp.vec3, device=device),
                wp.array(self.intact.astype("i4"), dtype=int, device=device),
            ],
            device=device,
        )
        self.previous = predicted.copy()
