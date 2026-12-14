"""Castle boundary kernels for fine particles approaching the edges of a glass tray."""

import warp as wp

from heat_mpm.warp_heat_utils import MPMModelStruct, MPMStateStruct


@wp.kernel
def normalize_heat(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    i, j, k = wp.tid()
    mass = state.grid_thermal_mass[i, j, k]
    if mass > 1.0e-20:
        state.grid_theta[i, j, k] = state.grid_theta_sum[i, j, k] / mass
    state.cg_KX[i, j, k] = 0.0


@wp.kernel
def limit_xy(state: MPMStateStruct, low: float, high: float):
    p = wp.tid()
    x = state.particle_x[p]
    v = state.particle_v[p]
    for axis in range(2):
        if x[axis] < low:
            x[axis] = low
            v[axis] = wp.max(v[axis], 0.0)
        if x[axis] > high:
            x[axis] = high
            v[axis] = wp.min(v[axis], 0.0)
    state.particle_x[p] = x
    state.particle_v[p] = v


def contact(solver, dt):
    wp.launch(
        limit_xy,
        dim=solver.n_particles,
        inputs=[solver.mpm_state, 0.0045, 0.4755],
        device=solver.device,
    )
