"""Opt-in enthalpy projection for the condensed material."""

import warp as wp

from .warp_heat_utils import MPMModelStruct, MPMStateStruct, RigidBodyStruct


@wp.kernel
def project_enthalpy(
    state: MPMStateStruct, model: MPMModelStruct, rigid: RigidBodyStruct, dt: float, unused: float
):
    p = wp.tid()
    if state.particle_selection[p] != 0:
        return
    capacity = state.particle_mass[p] * model.specific_heat[p]
    fusion = model.latent_heat[p]
    tm = model.m_theta[p]
    temperature = state.particle_theta[p]
    u = state.particle_U[p]
    # Transfer only the part of the sensible energy that fits in the buffer.
    if temperature > tm and u < fusion:
        surplus = capacity * (temperature - tm)
        room = fusion - u
        state.particle_theta[p] = tm + wp.max(0.0, surplus - room) / capacity
        u = wp.min(fusion, u + surplus)
    elif temperature < tm and u > 0.0:
        deficit = capacity * (tm - temperature)
        state.particle_theta[p] = tm - wp.max(0.0, deficit - u) / capacity
        u = wp.max(0.0, u - deficit)
    state.particle_U[p] = u
    if model.material[p] == 4:
        state.particle_wmax[p] = wp.max(state.particle_wmax[p], u / fusion)
    if u >= fusion and state.particle_phase[p] == 0:
        if model.material[p] == 4 and model.snow_melt_shrink < 1.0:
            state.particle_vol[p] *= model.snow_melt_shrink
            state.particle_density[p] /= model.snow_melt_shrink
        state.particle_phase[p] = 1
        model.material[p] = 6
        state.particle_Jp[p] = 1.0
        state.particle_F[p] = wp.identity(n=3, dtype=float)
        state.particle_F_trial[p] = state.particle_F[p]
    elif u <= 0.0 and state.particle_phase[p] == 1:
        state.particle_phase[p] = 0
        model.material[p] = 0
        state.particle_F[p] = wp.identity(n=3, dtype=float)
        state.particle_F_trial[p] = state.particle_F[p]


@wp.func
def _weight(d: float):
    a = wp.abs(d)
    if a < 0.5:
        return 0.75 - a * a
    return 0.5 * (1.5 - a) * (1.5 - a)


@wp.func
def _gather(state: MPMStateStruct, model: MPMModelStruct, p: int, pic: float):
    if state.particle_selection[p] != 0:
        return
    x = state.particle_x[p] * model.inv_dx
    i0 = wp.int(wp.floor(x[0] - 0.5))
    j0 = wp.int(wp.floor(x[1] - 0.5))
    k0 = wp.int(wp.floor(x[2] - 0.5))
    delta = float(0.0)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                i = i0 + a
                j = j0 + b
                k = k0 + c
                if (
                    i >= 0
                    and j >= 0
                    and k >= 0
                    and i < model.grid_dim_x
                    and j < model.grid_dim_y
                    and k < model.grid_dim_z
                ):
                    w = (
                        _weight(x[0] - float(i))
                        * _weight(x[1] - float(j))
                        * _weight(x[2] - float(k))
                    )
                    change = state.grid_d_theta[i, j, k]
                    if pic > 0.0 and state.grid_thermal_mass[i, j, k] > 1.0e-10:
                        change += pic * (
                            state.grid_theta[i, j, k] - change - state.particle_theta[p]
                        )
                    delta += w * change
    state.particle_theta[p] += delta


@wp.kernel
def transfer_increments(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    """Transpose of the thermal mass scatter."""
    _gather(state, model, wp.tid(), 0.0)


@wp.kernel
def transfer_blended(state: MPMStateStruct, model: MPMModelStruct, dt: float, pic: float):
    """Uniform blend independent of particle surface flags."""
    _gather(state, model, wp.tid(), pic)
