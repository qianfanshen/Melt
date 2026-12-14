"""PIC temperature transfer for sparse, intermittently occupied fog contact cells."""

import warp as wp

from .warp_heat_utils import MPMModelStruct, MPMStateStruct


@wp.func
def spline(d: float):
    x = wp.abs(d)
    return wp.max(0.0, wp.where(x < 0.5, 0.75 - x * x, 0.5 * (1.5 - x) * (1.5 - x)))


@wp.kernel
def gather_temperature(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        pos = state.particle_x[p] * model.inv_dx
        origin = wp.vec3i(wp.int(pos[0] - 0.5), wp.int(pos[1] - 0.5), wp.int(pos[2] - 0.5))
        value = float(0.0)
        total = float(0.0)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    x = origin[0] + i
                    y = origin[1] + j
                    z = origin[2] + k
                    if state.grid_thermal_mass[x, y, z] > 1.0e-10:
                        w = (
                            spline(pos[0] - float(x))
                            * spline(pos[1] - float(y))
                            * spline(pos[2] - float(z))
                        )
                        value += w * state.grid_theta_next[x, y, z]
                        total += w
        if total > 0.0:
            state.particle_theta[p] = value / total
