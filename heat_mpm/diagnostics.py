"""Optional grid slices and sampled particle normals."""

import matplotlib.pyplot as plt
import numpy as np


def diagnostics(sim, output):
    solver = sim.solver
    state = solver.mpm_state

    def save(fig, field):
        folder = output / field
        folder.mkdir(exist_ok=True)
        fig.savefig(folder / f"frame_{sim.frame_count - 1:04d}.png", dpi=160)
        plt.close(fig)

    for field, array in (
        ("vis_grid_air", state.cell_mask),
        ("vis_grid_theta", state.grid_theta_next),
    ):
        i = array.shape[0] // 2
        fig, ax = plt.subplots()
        fig.colorbar(ax.imshow(array.numpy()[i].T, origin="lower", cmap="inferno"), ax=ax)
        ax.set(xlabel="y", ylabel="z", title=f"x = {i}")
        save(fig, field)
    idx = np.flatnonzero(state.particle_bc.numpy())[::20]
    if len(idx):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.quiver(
            *state.particle_x.numpy()[idx].T,
            *state.particle_normal.numpy()[idx].T,
            length=0.01,
            normalize=True,
        )
        save(fig, "vis_particle_normal")
