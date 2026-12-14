"""Constitutive models, transfers, heat flux and latent heat kernels."""

import warp as wp

from .warp_heat_utils import (
    Impulse_modifier,
    MPMModelStruct,
    MPMStateStruct,
    ParticleVelocityModifier,
    RigidBodyStruct,
)

# Avoid expanding the nested 3x3x3 stencils into large CUDA programs.
wp.set_module_options({"max_unroll": 2, "enable_backward": False})

# Stefan–Boltzmann constant (W·m^-2·K^-4)
SB_SIGMA = 5.670374419e-8


# compute stress from F
@wp.func
def snow_wetness(state: MPMStateStruct, model: MPMModelStruct, p: int):
    # liquid-water fraction of a partially melted snow particle (absorbed latent heat / L)
    w = float(0.0)
    if model.latent_heat[p] > 0.0:
        w = wp.clamp(state.particle_U[p] / model.latent_heat[p], 0.0, 1.0)
    return w


@wp.func
def snow_rest_height_ratio(state: MPMStateStruct, model: MPMModelStruct, p: int):
    # melt densification: as the ice matrix melts the pore space collapses, so the
    # rest configuration shortens along gravity (world z) down to rho_snow / rho_water
    return 1.0 - wp.clamp(state.particle_wmax[p], 0.0, 1.0) * (1.0 - model.snow_melt_shrink)


@wp.func
def kirchoff_stress_FCR_snow(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, J: float, mu: float, lam: float, Jp: float, xi: float
):
    # compute Kirchhoff stress for FCR model (remember tau = P F^T)
    R = U * wp.transpose(V)
    h = wp.exp(wp.min(xi * (1.0 - Jp), 4.0))  # hardening under plastic compaction (capped)
    id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    return 2.0 * h * mu * (F - R) * wp.transpose(F) + id * lam * h * J * (J - 1.0)


@wp.func
def kirchoff_stress_FCR(F: wp.mat33, U: wp.mat33, V: wp.mat33, J: float, mu: float, lam: float):
    # compute Kirchhoff stress for FCR model (remember tau = P F^T)
    R = U * wp.transpose(V)

    id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    return 2.0 * mu * (F - R) * wp.transpose(F) + id * lam * J * (J - 1.0)


@wp.func
def kirchoff_stress_FCR_fluid_viscous(
    boundary_flag: int,
    normal: wp.vec3,
    J: float,
    lam: float,
    theta: float,
    C: wp.mat33,
    color_gradient: wp.vec3,
    viscosity_coefficient: float,
):
    id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    pressure_stress = id * lam * J * (J - 1.0)

    # viscosity stress
    # compute D
    D = 0.5 * (C + wp.transpose(C))

    trD = D[0, 0] + D[1, 1] + D[2, 2]

    viscous_stress_cauchy = 2.0 * viscosity_coefficient * (D - (trD / 3.0) * id)

    viscous_stress_kirchhoff = J * viscous_stress_cauchy

    # surface tension stress (CSS)
    surface_tension_stress = wp.mat33(1.0)

    return pressure_stress + viscous_stress_kirchhoff + surface_tension_stress

    # viscosity stress


@wp.func
def kirchoff_stress_baking(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, J: float, mu: float, lam: float, theta: float
):
    R = U * wp.transpose(V)
    id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    alpha = wp.clamp(1.0 - (theta - 260.0) / 70.0, 0.1, 1.0)
    stress_base = 2.0 * mu * alpha * (F - R) * wp.transpose(F) + id * lam * J * (J - 1.0)

    suction_pressure = 0.0
    if theta > 273.0:
        suction_strength = 2000.0
        suction_factor = wp.clamp((theta - 273.0) / 50.0, 0.0, 1.0)
        suction_pressure = -5.0 * suction_strength * suction_factor

    stress_suction = id * suction_pressure * J  # convert to Kirchhoff

    return stress_base + stress_suction


@wp.func
def kirchoff_stress_StVK(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, sig: wp.vec3, mu: float, lam: float
):
    sig = wp.vec3(
        wp.max(sig[0], 0.01), wp.max(sig[1], 0.01), wp.max(sig[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    log_sig_sum = wp.log(sig[0]) + wp.log(sig[1]) + wp.log(sig[2])
    ONE = wp.vec3(1.0, 1.0, 1.0)
    tau = 2.0 * mu * epsilon + lam * log_sig_sum * ONE
    return (
        U
        * wp.mat33(tau[0], 0.0, 0.0, 0.0, tau[1], 0.0, 0.0, 0.0, tau[2])
        * wp.transpose(V)
        * wp.transpose(F)
    )


@wp.func
def kirchoff_stress_drucker_prager(
    F: wp.mat33, U: wp.mat33, V: wp.mat33, sig: wp.vec3, mu: float, lam: float
):
    log_sig_sum = wp.log(sig[0]) + wp.log(sig[1]) + wp.log(sig[2])
    center00 = 2.0 * mu * wp.log(sig[0]) * (1.0 / sig[0]) + lam * log_sig_sum * (1.0 / sig[0])
    center11 = 2.0 * mu * wp.log(sig[1]) * (1.0 / sig[1]) + lam * log_sig_sum * (1.0 / sig[1])
    center22 = 2.0 * mu * wp.log(sig[2]) * (1.0 / sig[2]) + lam * log_sig_sum * (1.0 / sig[2])
    center = wp.mat33(center00, 0.0, 0.0, 0.0, center11, 0.0, 0.0, 0.0, center22)
    return U * center * wp.transpose(V) * wp.transpose(F)


@wp.func
def von_mises_return_mapping(F_trial: wp.mat33, model: MPMModelStruct, p: int):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    temp = (epsilon[0] + epsilon[1] + epsilon[2]) / 3.0

    tau = 2.0 * model.mu[p] * epsilon + model.lam[p] * (
        epsilon[0] + epsilon[1] + epsilon[2]
    ) * wp.vec3(1.0, 1.0, 1.0)
    sum_tau = tau[0] + tau[1] + tau[2]
    cond = wp.vec3(tau[0] - sum_tau / 3.0, tau[1] - sum_tau / 3.0, tau[2] - sum_tau / 3.0)
    if wp.length(cond) > model.yield_stress[p]:
        epsilon_hat = epsilon - wp.vec3(temp, temp, temp)
        epsilon_hat_norm = wp.length(epsilon_hat) + 1e-6
        delta_gamma = epsilon_hat_norm - model.yield_stress[p] / (2.0 * model.mu[p])
        epsilon = epsilon - (delta_gamma / epsilon_hat_norm) * epsilon_hat
        sig_elastic = wp.mat33(
            wp.exp(epsilon[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        if model.hardening == 1:
            model.yield_stress[p] = (
                model.yield_stress[p] + 2.0 * model.mu[p] * model.xi * delta_gamma
            )
        return F_elastic
    else:
        return F_trial


@wp.func
def von_mises_return_mapping_with_damage(F_trial: wp.mat33, model: MPMModelStruct, p: int):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    temp = (epsilon[0] + epsilon[1] + epsilon[2]) / 3.0

    tau = 2.0 * model.mu[p] * epsilon + model.lam[p] * (
        epsilon[0] + epsilon[1] + epsilon[2]
    ) * wp.vec3(1.0, 1.0, 1.0)
    sum_tau = tau[0] + tau[1] + tau[2]
    cond = wp.vec3(tau[0] - sum_tau / 3.0, tau[1] - sum_tau / 3.0, tau[2] - sum_tau / 3.0)
    if wp.length(cond) > model.yield_stress[p]:
        if model.yield_stress[p] <= 0:
            return F_trial
        epsilon_hat = epsilon - wp.vec3(temp, temp, temp)
        epsilon_hat_norm = wp.length(epsilon_hat) + 1e-6
        delta_gamma = epsilon_hat_norm - model.yield_stress[p] / (2.0 * model.mu[p])
        epsilon = epsilon - (delta_gamma / epsilon_hat_norm) * epsilon_hat
        model.yield_stress[p] = model.yield_stress[p] - model.softening * wp.length(
            (delta_gamma / epsilon_hat_norm) * epsilon_hat
        )
        if model.yield_stress[p] <= 0:
            model.mu[p] = 0.0
            model.lam[p] = 0.0
        sig_elastic = wp.mat33(
            wp.exp(epsilon[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        if model.hardening == 1:
            model.yield_stress[p] = (
                model.yield_stress[p] + 2.0 * model.mu[p] * model.xi * delta_gamma
            )
        return F_elastic
    else:
        return F_trial


# for toothpaste
@wp.func
def viscoplasticity_return_mapping_with_StVK(
    F_trial: wp.mat33, model: MPMModelStruct, p: int, dt: float
):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_old = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig_old, V)

    sig = wp.vec3(
        wp.max(sig_old[0], 0.01), wp.max(sig_old[1], 0.01), wp.max(sig_old[2], 0.01)
    )  # add this to prevent NaN in extrem cases
    b_trial = wp.vec3(sig[0] * sig[0], sig[1] * sig[1], sig[2] * sig[2])
    epsilon = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    trace_epsilon = epsilon[0] + epsilon[1] + epsilon[2]
    epsilon_hat = epsilon - wp.vec3(trace_epsilon / 3.0, trace_epsilon / 3.0, trace_epsilon / 3.0)
    s_trial = 2.0 * model.mu[p] * epsilon_hat
    s_trial_norm = wp.length(s_trial)
    y = s_trial_norm - wp.sqrt(2.0 / 3.0) * model.yield_stress[p]
    if y > 0:
        mu_hat = model.mu[p] * (b_trial[0] + b_trial[1] + b_trial[2]) / 3.0
        s_new_norm = s_trial_norm - y / (1.0 + model.plastic_viscosity / (2.0 * mu_hat * dt))
        s_new = (s_new_norm / s_trial_norm) * s_trial
        epsilon_new = 1.0 / (2.0 * model.mu[p]) * s_new + wp.vec3(
            trace_epsilon / 3.0, trace_epsilon / 3.0, trace_epsilon / 3.0
        )
        sig_elastic = wp.mat33(
            wp.exp(epsilon_new[0]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon_new[1]),
            0.0,
            0.0,
            0.0,
            wp.exp(epsilon_new[2]),
        )
        F_elastic = U * sig_elastic * wp.transpose(V)
        return F_elastic
    else:
        return F_trial


@wp.func
def sand_return_mapping(F_trial: wp.mat33, state: MPMStateStruct, model: MPMModelStruct, p: int):
    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig, V)

    epsilon = wp.vec3(
        wp.log(wp.max(wp.abs(sig[0]), 1e-14)),
        wp.log(wp.max(wp.abs(sig[1]), 1e-14)),
        wp.log(wp.max(wp.abs(sig[2]), 1e-14)),
    )
    tr = epsilon[0] + epsilon[1] + epsilon[2]  # + state.particle_Jp[p]
    epsilon_hat = epsilon - wp.vec3(tr / 3.0, tr / 3.0, tr / 3.0)
    epsilon_hat_norm = wp.length(epsilon_hat)
    delta_gamma = (
        epsilon_hat_norm
        + (3.0 * model.lam[p] + 2.0 * model.mu[p]) / (2.0 * model.mu[p]) * tr * model.alpha
    )

    if delta_gamma <= 0:
        F_elastic = F_trial

    if delta_gamma > 0 and tr > 0:
        F_elastic = U * wp.transpose(V)

    if delta_gamma > 0 and tr <= 0:
        H = epsilon - epsilon_hat * (delta_gamma / epsilon_hat_norm)
        s_new = wp.vec3(wp.exp(H[0]), wp.exp(H[1]), wp.exp(H[2]))

        F_elastic = U * wp.diag(s_new) * wp.transpose(V)
    return F_elastic


@wp.func
def snow_return_mapping(
    F_trial: wp.mat33, state: MPMStateStruct, model: MPMModelStruct, p: int, dt: float
):

    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig = wp.vec3(0.0)
    new_sig = wp.vec3(0.0)
    # elastic deformation measured against the (melt-shortened) rest configuration
    r = snow_rest_height_ratio(state, model, p)
    G = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 / r)
    G_inv = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, r)
    wp.svd3(G * F_trial, U, sig, V)
    lo = 1.0 - model.snow_theta_c
    hi = 1.0 + model.snow_theta_s
    new_sig[0] = wp.min(wp.max(sig[0], lo), hi)
    new_sig[1] = wp.min(wp.max(sig[1], lo), hi)
    new_sig[2] = wp.min(wp.max(sig[2], lo), hi)
    state.particle_Jp[p] = state.particle_Jp[p] * (
        (sig[0] * sig[1] * sig[2]) / (new_sig[0] * new_sig[1] * new_sig[2])
    )
    state.particle_Jp[p] = wp.min(wp.max(state.particle_Jp[p], 0.6), 20.0)  # prevent NaN
    sig = wp.vec3(new_sig[0], new_sig[1], new_sig[2])

    F_elastic = G_inv * (U * wp.diag(sig) * wp.transpose(V))
    return F_elastic


@wp.func
def fluid_return_mapping(
    F_trial: wp.mat33, state: MPMStateStruct, model: MPMModelStruct, p: int, dt: float
):

    U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig = wp.vec3(0.0)
    wp.svd3(F_trial, U, sig, V)

    state.particle_Jp[p] = sig[0] * sig[1] * sig[2]

    F_elastic = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    F_elastic *= wp.pow(sig[0] * sig[1] * sig[2], 1.0 / 3.0)
    return F_elastic


@wp.kernel
def compute_mu_lam_from_E_nu(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()
    if model.material[p] != 6:
        model.mu[p] = model.E[p] / (2.0 * (1.0 + model.nu[p]))
        model.lam[p] = model.E[p] * model.nu[p] / ((1.0 + model.nu[p]) * (1.0 - 2.0 * model.nu[p]))
    model.mu[p] = model.E[p] / (2.0 * (1.0 + model.nu[p]))
    model.lam[p] = model.E[p] * model.nu[p] / ((1.0 + model.nu[p]) * (1.0 - 2.0 * model.nu[p]))


@wp.kernel
def compute_bulk(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    model.bulk[p] = model.lam[p] + 2.0 / 3.0 * model.mu[p]


@wp.kernel
def zero_particle_normal(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()
    state.particle_normal[p] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def zero_grid(state: MPMStateStruct, model: MPMModelStruct):
    grid_x, grid_y, grid_z = wp.tid()
    state.grid_m[grid_x, grid_y, grid_z] = 0.0
    state.grid_v_in[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_air[grid_x, grid_y, grid_z] = 0
    state.grid_surface[grid_x, grid_y, grid_z] = 0
    state.grid_occ[grid_x, grid_y, grid_z] = 0.0
    state.grid_fluid_w[grid_x, grid_y, grid_z] = 0.0
    state.grid_color_gradient[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_f[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
    state.grid_rigid_mass[grid_x, grid_y, grid_z] = 0.0
    state.grid_rigid_id[grid_x, grid_y, grid_z] = -1


@wp.kernel
def zero_heat_grid(state: MPMStateStruct, model: MPMModelStruct):
    grid_x, grid_y, grid_z = wp.tid()
    state.grid_theta[grid_x, grid_y, grid_z] = 0.0
    state.grid_thermal_mass[grid_x, grid_y, grid_z] = 0.0
    state.grid_theta_sum[grid_x, grid_y, grid_z] = 0.0
    state.grid_theta_next[grid_x, grid_y, grid_z] = 0.0


@wp.func
def compute_dweight(model: MPMModelStruct, w: wp.mat33, dw: wp.mat33, i: int, j: int, k: int):
    dweight = wp.vec3(
        dw[0, i] * w[1, j] * w[2, k],
        w[0, i] * dw[1, j] * w[2, k],
        w[0, i] * w[1, j] * dw[2, k],
    )
    return dweight * model.inv_dx


@wp.func
def update_cov(state: MPMStateStruct, p: int, grad_v: wp.mat33, dt: float):
    cov_n = wp.mat33(0.0)
    cov_n[0, 0] = state.particle_cov[p * 6]
    cov_n[0, 1] = state.particle_cov[p * 6 + 1]
    cov_n[0, 2] = state.particle_cov[p * 6 + 2]
    cov_n[1, 0] = state.particle_cov[p * 6 + 1]
    cov_n[1, 1] = state.particle_cov[p * 6 + 3]
    cov_n[1, 2] = state.particle_cov[p * 6 + 4]
    cov_n[2, 0] = state.particle_cov[p * 6 + 2]
    cov_n[2, 1] = state.particle_cov[p * 6 + 4]
    cov_n[2, 2] = state.particle_cov[p * 6 + 5]

    cov_np1 = cov_n + dt * (grad_v * cov_n + cov_n * wp.transpose(grad_v))

    state.particle_cov[p * 6] = cov_np1[0, 0]
    state.particle_cov[p * 6 + 1] = cov_np1[0, 1]
    state.particle_cov[p * 6 + 2] = cov_np1[0, 2]
    state.particle_cov[p * 6 + 3] = cov_np1[1, 1]
    state.particle_cov[p * 6 + 4] = cov_np1[1, 2]
    state.particle_cov[p * 6 + 5] = cov_np1[2, 2]


@wp.kernel
def set_init_JP_U_Phase(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()
    if (
        model.material[p] == 2
        or model.material[p] == 0
        or model.material[p] == 4
        or model.material[p] == 5
        or model.material[p] == 6
    ):
        state.particle_Jp[p] = 1.0
    else:
        state.particle_Jp[p] = 0.0

    if model.material[p] == 0:  # jelly
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 1:  # metal
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 2:  # sand
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
    if model.material[p] == 3:  # foam
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
    if model.material[p] == 4:  # snow
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 5:  # plasticine
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
    if model.material[p] == 6:  # liquid
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = model.latent_heat[p]
        state.particle_phase[p] = 1
        model.m_theta[p] = 270.0
        model.b_theta[p] = 373.0
    if model.material[p] == 7:  # bake
        state.particle_Jp[p] = 1.0
        state.particle_U[p] = 0.0
        state.particle_phase[p] = 0
        model.m_theta[p] = 280.0
        model.b_theta[p] = 373.0


@wp.kernel
def reset_phase(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    if model.material[p] == 0:  # jelly
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 1:  # metal
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 2:  # sand
        state.particle_phase[p] = 0
    if model.material[p] == 3:  # foam
        state.particle_phase[p] = 0
    if model.material[p] == 4:  # snow
        state.particle_phase[p] = 0
        model.m_theta[p] = 273.0
        model.b_theta[p] = 373.0
    if model.material[p] == 5:  # plasticine
        state.particle_phase[p] = 0
    if model.material[p] == 6:  # liquid
        state.particle_phase[p] = 1
        model.m_theta[p] = 270.0
        model.b_theta[p] = 373.0


@wp.kernel
def p2g_apic_with_stress(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    # input given to p2g:   particle_stress

    p = wp.tid()

    if state.particle_selection[p] == 0:
        # skip rigid particles

        nx = state.grid_m.shape[0]
        ny = state.grid_m.shape[1]
        nz = state.grid_m.shape[2]
        stress = state.particle_stress[p]
        affine = stress + state.particle_mass[p] * state.particle_C[p]
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z))
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))

        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    dpos = (wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx) * model.dx
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                        dweight = compute_dweight(model, w, dw, i, j, k)

                        v_in_add = weight * (
                            state.particle_mass[p] * state.particle_v[p] + affine * dpos
                        )
                        wp.atomic_add(state.grid_v_in, ix, iy, iz, v_in_add)
                        wp.atomic_add(state.grid_m, ix, iy, iz, weight * state.particle_mass[p])

                        rig_id = state.rigid_body_id[p]
                        if rig_id >= 0:
                            wp.atomic_add(
                                state.grid_rigid_mass, ix, iy, iz, weight * state.particle_mass[p]
                            )
                            wp.atomic_max(state.grid_rigid_id, ix, iy, iz, rig_id)

                        wp.atomic_add(state.grid_occ, ix, iy, iz, weight)
                        if model.material[p] == 6:
                            wp.atomic_add(state.grid_fluid_w, ix, iy, iz, weight)
                            wp.atomic_add(
                                state.grid_color_gradient,
                                ix,
                                iy,
                                iz,
                                dweight * state.particle_vol[p],
                            )


@wp.kernel
def nodes_to_cells_occupancy(state: MPMStateStruct):
    i, j, k = wp.tid()
    occ = float(0.0)
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                occ += state.grid_occ[i + di, j + dj, k + dk]
    state.cell_occ[i, j, k] = occ * (1.0 / 8.0)


@wp.kernel
def p2g_heat(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        nx = state.grid_thermal_mass.shape[0]
        ny = state.grid_thermal_mass.shape[1]
        nz = state.grid_thermal_mass.shape[2]
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z))
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )

        cp = model.specific_heat[p]
        mass_contrib = state.particle_mass[p] * cp  # m_p * C_p
        energy_contrib = mass_contrib * state.particle_theta[p]  # m_p * C_p * θ_p

        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                        wp.atomic_add(state.grid_thermal_mass, ix, iy, iz, weight * mass_contrib)
                        wp.atomic_add(state.grid_theta_sum, ix, iy, iz, weight * energy_contrib)


@wp.kernel
def calculate_heat_flux(
    state: MPMStateStruct,
    model: MPMModelStruct,
    dt: float,
    use_air_theta: bool = False,
    use_bottom_theta: bool = False,
    use_mesh_theta: bool = False,
):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        pos = state.particle_x[p]
        if (
            wp.isnan(pos[0])
            or wp.isnan(pos[1])
            or wp.isnan(pos[2])
            or wp.isinf(pos[0])
            or wp.isinf(pos[1])
            or wp.isinf(pos[2])
        ):
            return

        nx = state.grid_theta.shape[0]
        ny = state.grid_theta.shape[1]
        nz = state.grid_theta.shape[2]

        limit_x = float(nx) * model.dx
        limit_y = float(ny) * model.dx
        limit_z = float(nz) * model.dx

        if (
            pos[0] < -model.dx
            or pos[0] > limit_x + model.dx
            or pos[1] < -model.dx
            or pos[1] > limit_y + model.dx
            or pos[2] < -model.dx
            or pos[2] > limit_z + model.dx
        ):
            return
        nx = state.grid_theta.shape[0]
        ny = state.grid_theta.shape[1]
        nz = state.grid_theta.shape[2]
        inv_D_heat = 4.0 * model.inv_dx * model.inv_dx
        grad_T = wp.vec3(0.0, 0.0, 0.0)
        theta_p = float(0.0)
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z))
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )

        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    dpos = (wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx) * model.dx
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation

                        grad_phi = inv_D_heat * dpos * weight
                        grad_T += grad_phi * state.grid_theta[ix, iy, iz]
                        theta_p += state.grid_theta[ix, iy, iz] * weight

        state.particle_theta_gradient[p] = grad_T

        flux_p = -model.thermal_conductivity[p] * state.particle_vol[p] * grad_T

        q_conv = 0.0
        q_bottom = 0.0
        q_mesh = 0.0
        Vp = wp.max(state.particle_vol[p], 1e-10)
        A_p = 1.0 * wp.pow(Vp, 2.0 / 3.0)

        if use_air_theta and state.particle_bc[p] == 1 and base_pos_z >= model.Grid_bottom:
            G_p = model.convec_coeff * A_p
            q_conv = G_p * (model.T_air - state.particle_theta[p])

        if use_bottom_theta and base_pos_z < model.Grid_bottom:
            G_p = model.bottom_coeff * A_p
            q_bottom = G_p * (model.T_bottom - state.particle_theta[p])

        if use_mesh_theta:
            near_mesh = bool(False)
            for i in range(0, 3):
                for j in range(0, 3):
                    for k in range(0, 3):
                        ix = base_pos_x + i
                        iy = base_pos_y + j
                        iz = base_pos_z + k
                        if state.grid_mesh_bc[ix, iy, iz] == 1:
                            if model.mesh_contact_tight == 0 or (i == 1 and j == 1 and k == 1):
                                near_mesh = True
            if near_mesh:
                G_p = model.bottom_coeff * A_p
                q_mesh = G_p * (model.T_mesh - state.particle_theta[p])

        # Evaporation: liquid free-surface particles warmer than T_evap lose heat at a rate
        # proportional to the excess temperature. The removed energy is accumulated per
        # particle in particle_Ub and consumed on the host as the vapour (gas) source.
        q_evap = 0.0
        if model.evap_coeff > 0.0 and state.particle_bc[p] == 1 and model.material[p] == 6:
            excess = state.particle_theta[p] - model.T_evap
            if excess > 0.0:
                q_evap = -model.evap_coeff * A_p * excess
                state.particle_Ub[p] = state.particle_Ub[p] - q_evap * dt

        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    dpos = (wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx) * model.dx
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation

                        grad_phi = inv_D_heat * dpos * weight

                        wp.atomic_add(
                            state.cg_KX,
                            ix,
                            iy,
                            iz,
                            wp.dot(flux_p, grad_phi)
                            + (q_conv + q_bottom + q_mesh + q_evap) * weight,
                        )


@wp.kernel
def grid_heat_update(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    grid_x, grid_y, grid_z = wp.tid()
    if state.grid_thermal_mass[grid_x, grid_y, grid_z] > 1e-15:
        theta_out = state.grid_theta[grid_x, grid_y, grid_z] + dt * state.cg_KX[
            grid_x, grid_y, grid_z
        ] * (1.0 / state.grid_thermal_mass[grid_x, grid_y, grid_z])
        state.grid_theta_next[grid_x, grid_y, grid_z] = theta_out
    else:
        state.grid_theta_next[grid_x, grid_y, grid_z] = state.grid_theta[grid_x, grid_y, grid_z]


# add gravity
@wp.kernel
def grid_normalization_and_gravity(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    grid_x, grid_y, grid_z = wp.tid()
    if state.grid_m[grid_x, grid_y, grid_z] > 1e-10:
        v_out = state.grid_v_in[grid_x, grid_y, grid_z] * (
            1.0 / state.grid_m[grid_x, grid_y, grid_z]
        )
        v_out = (
            v_out
            + dt * model.gravitational_accelaration
            + dt
            * state.grid_f[grid_x, grid_y, grid_z]
            * (1.0 / state.grid_m[grid_x, grid_y, grid_z])
        )
        if (
            wp.isnan(v_out[0])
            or wp.isnan(v_out[1])
            or wp.isnan(v_out[2])
            or wp.isinf(v_out[0])
            or wp.isinf(v_out[1])
            or wp.isinf(v_out[2])
        ):
            v_out = wp.vec3(0.0)
        else:
            vmax = 100.0
            n = wp.length(v_out)
            if n > vmax:
                v_out = v_out * (vmax / n)
        state.grid_v_out[grid_x, grid_y, grid_z] = v_out


@wp.kernel
def grid_heat_normalization(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    grid_x, grid_y, grid_z = wp.tid()
    if state.grid_thermal_mass[grid_x, grid_y, grid_z] > 1e-10:
        theta_out = state.grid_theta_sum[grid_x, grid_y, grid_z] * (
            1.0 / state.grid_thermal_mass[grid_x, grid_y, grid_z]
        )
        state.grid_theta[grid_x, grid_y, grid_z] = theta_out

    state.cg_KX[grid_x, grid_y, grid_z] = 0.0


@wp.kernel
def g2p(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        if state.rigid_body_id[p] >= 0:
            return
        nx = state.grid_theta.shape[0]
        ny = state.grid_theta.shape[1]
        nz = state.grid_theta.shape[2]
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z))
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        dw = wp.mat33(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))
        new_v = wp.vec3(0.0, 0.0, 0.0)
        new_C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        new_F = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        color_grad = wp.vec3(0.0, 0.0, 0.0)
        rho_g = float(0.0)
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    dpos = wp.vec3(wp.float(i), wp.float(j), wp.float(k)) - fx
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                        grid_v = state.grid_v_out[ix, iy, iz]
                        if (
                            wp.isnan(grid_v[0])
                            or wp.isnan(grid_v[1])
                            or wp.isnan(grid_v[2])
                            or wp.isinf(grid_v[0])
                            or wp.isinf(grid_v[1])
                            or wp.isinf(grid_v[2])
                        ):
                            continue
                        new_v = new_v + grid_v * weight
                        new_C = new_C + wp.outer(weight * grid_v, dpos) * model.inv_dx * 4.0

                        dweight = compute_dweight(model, w, dw, i, j, k)
                        new_F = new_F + wp.outer(grid_v, dweight)
                        if model.material[p] == 6:
                            color_grad += state.grid_color_gradient[ix, iy, iz] * weight
                            rho_g += state.grid_m[ix, iy, iz] * weight

        state.particle_v[p] = new_v
        x_new = state.particle_x[p] + dt * new_v
        margin = model.dx * 2.0
        limit = 1.0 - margin
        state.particle_x[p] = wp.vec3(
            wp.clamp(x_new[0], margin, limit),
            wp.clamp(x_new[1], margin, limit),
            wp.clamp(x_new[2], margin, limit),
        )
        state.particle_C[p] = new_C
        state.particle_color_gradient[p] = color_grad
        I33 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        F_tmp = (I33 + new_C * dt) * state.particle_F[p]  # MLS-MPM
        if model.fluid_density_corr > 0.0 and model.material[p] == 6:
            # volume correction (see MPMModelStruct.fluid_density_corr)
            rho_g = rho_g * model.inv_dx * model.inv_dx * model.inv_dx
            rho_0 = state.particle_mass[p] / wp.max(state.particle_vol[p], 1.0e-12)
            J_t = wp.determinant(F_tmp)
            if rho_g > 1.0e-8 and J_t > 1.0e-6:
                J_rho = wp.max(rho_0 / rho_g, 0.3)
                if J_rho < J_t:
                    a_c = wp.min(model.fluid_density_corr * dt, 1.0)
                    F_tmp = F_tmp * wp.pow((J_t + a_c * (J_rho - J_t)) / J_t, 1.0 / 3.0)
        state.particle_F_trial[p] = F_tmp

        if model.update_cov_with_F:
            update_cov(state, p, new_F, dt)


@wp.kernel
def g2p_heat(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        nx = state.grid_theta.shape[0]
        ny = state.grid_theta.shape[1]
        nz = state.grid_theta.shape[2]
        grid_pos = state.particle_x[p] * model.inv_dx
        base_pos_x = wp.int(grid_pos[0] - 0.5)
        base_pos_y = wp.int(grid_pos[1] - 0.5)
        base_pos_z = wp.int(grid_pos[2] - 0.5)
        fx = grid_pos - wp.vec3(wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z))
        wa = wp.vec3(1.5) - fx
        wb = fx - wp.vec3(1.0)
        wc = fx - wp.vec3(0.5)
        w = wp.mat33(
            wp.cw_mul(wa, wa) * 0.5,
            wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
            wp.cw_mul(wc, wc) * 0.5,
        )
        new_temp = float(0.0)
        dT = float(0.0)
        total_weight = float(0.0)
        for i in range(0, 3):
            for j in range(0, 3):
                for k in range(0, 3):
                    ix = base_pos_x + i
                    iy = base_pos_y + j
                    iz = base_pos_z + k
                    if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation

                        # PIC
                        new_temp += weight * state.grid_theta_next[ix, iy, iz]
                        # FLIP
                        dT += weight * state.grid_d_theta[ix, iy, iz]
                        total_weight += weight

        state.particle_deltat[p] = 0.0
        if total_weight > 1e-15:
            r = 0.01
            if state.particle_bc[p] == 1:
                r = 0.1
            if base_pos_z < model.Grid_bottom:
                r = 0.1
            new_temp /= total_weight
            dT = dT / total_weight

            theta_pic = new_temp
            theta_flip = state.particle_theta[p] + dT

            state.particle_theta[p] = (1.0 - r) * theta_flip + r * theta_pic


@wp.kernel
def finalize_grid(state: MPMStateStruct):
    gx, gy, gz = wp.tid()
    old = state.grid_theta[gx, gy, gz]
    new = state.grid_theta_next[gx, gy, gz]
    state.grid_d_theta[gx, gy, gz] = new - old
    state.grid_theta[gx, gy, gz] = new


@wp.kernel
def update_phase_with_latent(
    state: MPMStateStruct,
    model: MPMModelStruct,
    rigid: RigidBodyStruct,
    dt: float,
    theta_melt: float,
):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        theta = state.particle_theta[p]
        if state.particle_phase[p] == 0:  # solid
            if model.material[p] == 4 and model.latent_heat[p] > 0.0:
                state.particle_wmax[p] = wp.max(
                    state.particle_wmax[p], state.particle_U[p] / model.latent_heat[p]
                )
                if theta < model.m_theta[p] and state.particle_U[p] > 0.0:
                    # wet snow cooling below freezing gives its latent heat back first (refreezing pore water)
                    cm = model.specific_heat[p] * state.particle_mass[p]
                    dU = wp.min(state.particle_U[p], (model.m_theta[p] - theta) * cm)
                    state.particle_U[p] = state.particle_U[p] - dU
                    state.particle_theta[p] = theta + dU / cm
                    theta = state.particle_theta[p]
            if theta > model.m_theta[p]:
                dT = theta - model.m_theta[p]
                state.particle_U[p] += dT * model.specific_heat[p] * state.particle_mass[p]
                state.particle_theta[p] = model.m_theta[p]
                if state.particle_U[p] >= model.latent_heat[p]:
                    state.particle_phase[p] = 1
                    if model.material[p] == 4 and model.snow_melt_shrink < 1.0:
                        # snow -> water: mass is conserved, the volume collapses to rho_snow / rho_water
                        state.particle_vol[p] = state.particle_vol[p] * model.snow_melt_shrink
                        state.particle_density[p] = (
                            state.particle_density[p] / model.snow_melt_shrink
                        )
                        state.particle_F[p] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
                    model.material[p] = 6

                    if state.rigid_body_id[p] >= 0:
                        body_id = state.rigid_body_id[p]
                        wp.atomic_add(rigid.mass, body_id, -state.particle_mass[p])
                        state.rigid_body_id[p] = -1

                    state.particle_U[p] = model.latent_heat[p]
                    state.particle_Jp[p] = 1.0

        elif state.particle_phase[p] == 1:  # liquid
            if theta < model.m_theta[p]:
                dT = -theta + model.m_theta[p]
                state.particle_U[p] -= dT * model.specific_heat[p] * state.particle_mass[p]
                state.particle_theta[p] = model.m_theta[p]
                if state.particle_U[p] <= 0:
                    state.particle_phase[p] = 0
                    model.material[p] = 0  # jelly 4 # snow

                    state.particle_U[p] = 0.0
                    state.particle_F[p] = wp.mat33(
                        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
                    )  # reset F to identity


# compute (Kirchhoff) stress = stress(returnMap(F_trial))
@wp.kernel
def compute_stress_from_F_trial(state: MPMStateStruct, model: MPMModelStruct, dt: float):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        # skip rigid particles
        if state.rigid_body_id[p] >= 0:
            state.particle_F[p] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            state.particle_stress[p] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return
        # apply return mapping
        if model.material[p] == 0:  # plasticine
            state.particle_F[p] = state.particle_F_trial[p]
        elif model.material[p] == 1:  # metal
            state.particle_F[p] = von_mises_return_mapping(state.particle_F_trial[p], model, p)
        elif model.material[p] == 2:  # sand
            state.particle_F[p] = sand_return_mapping(state.particle_F_trial[p], state, model, p)
        elif model.material[p] == 3:  # visplas, with StVk+VM, no thickening
            state.particle_F[p] = viscoplasticity_return_mapping_with_StVK(
                state.particle_F_trial[p], model, p, dt
            )
        elif model.material[p] == 5:
            state.particle_F[p] = von_mises_return_mapping_with_damage(
                state.particle_F_trial[p], model, p
            )
        elif model.material[p] == 4:  # snow
            state.particle_F[p] = snow_return_mapping(
                state.particle_F_trial[p], state, model, p, dt
            )
        elif model.material[p] == 6:
            state.particle_F[p] = fluid_return_mapping(
                state.particle_F_trial[p], state, model, p, dt
            )
        else:  # elastic
            state.particle_F[p] = state.particle_F_trial[p]

        # also compute stress here
        J = wp.determinant(state.particle_F[p])
        U = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        V = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        sig = wp.vec3(0.0)
        stress = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        wp.svd3(state.particle_F[p], U, sig, V)
        if model.material[p] == 0:
            stress = kirchoff_stress_FCR(state.particle_F[p], U, V, J, model.mu[p], model.lam[p])
        if model.material[p] == 4:
            # wet snow: weaker ice matrix, shortened rest height (see snow_return_mapping)
            wet = snow_wetness(state, model, p)
            soften = 1.0 - wet * (1.0 - model.snow_wet_soften)
            r_snow = snow_rest_height_ratio(state, model, p)
            Fe = (
                wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 / r_snow) * state.particle_F[p]
            )
            wp.svd3(Fe, U, sig, V)
            stress = kirchoff_stress_FCR_snow(
                Fe,
                U,
                V,
                wp.determinant(Fe),
                soften * model.mu[p],
                soften * model.lam[p],
                state.particle_Jp[p],
                model.snow_xi,
            )
        if model.material[p] == 5:  # Plasticine
            stress = kirchoff_stress_FCR(state.particle_F[p], U, V, J, model.mu[p], model.lam[p])
            # apply return mapping

        if model.material[p] == 1:
            stress = kirchoff_stress_StVK(state.particle_F[p], U, V, sig, model.mu[p], model.lam[p])
        if model.material[p] == 2:
            stress = kirchoff_stress_drucker_prager(
                state.particle_F[p], U, V, sig, model.mu[p], model.lam[p]
            )
        if model.material[p] == 3:
            # temporarily use stvk, subject to change
            stress = kirchoff_stress_StVK(state.particle_F[p], U, V, sig, model.mu[p], model.lam[p])

        if model.material[p] == 6:  # fluid
            soften = wp.clamp((state.particle_theta[p] - model.m_theta[p]) / 5.0, 0.1, 1.0)
            visc = model.viscos_coeff
            if model.viscos_temp_k > 0.0:
                # the melt thickens as it cools towards the melting point
                visc = visc * wp.min(
                    wp.exp(model.viscos_temp_k * (model.viscos_temp_ref - state.particle_theta[p])),
                    model.viscos_max_scale,
                )
            stress = kirchoff_stress_FCR_fluid_viscous(
                state.particle_bc[p],
                state.particle_normal[p],
                state.particle_Jp[p],
                model.lam[p],
                state.particle_theta[p],
                state.particle_C[p],
                state.particle_color_gradient[p],
                visc,
            )

        if model.material[p] == 7:  # Baking Stress
            stress = kirchoff_stress_baking(
                state.particle_F[p], U, V, J, model.mu[p], model.lam[p], state.particle_theta[p]
            )

        stress = stress * (
            -dt * 4.0 * model.inv_dx * model.inv_dx * state.particle_vol[p]
        )  # scale by volume

        state.particle_stress[p] = stress


@wp.kernel
def collect_rigid_body_forces(
    state: MPMStateStruct, model: MPMModelStruct, rigid: RigidBodyStruct, dt: float
):
    p = wp.tid()
    nx = state.grid_theta.shape[0]
    ny = state.grid_theta.shape[1]
    nz = state.grid_theta.shape[2]
    if state.particle_selection[p] != 0:
        return

    body_id = state.rigid_body_id[p]
    if body_id < 0:
        return

    grid_pos = state.particle_x[p] * model.inv_dx
    base_pos_x = wp.int(grid_pos[0] - 0.5)
    base_pos_y = wp.int(grid_pos[1] - 0.5)
    base_pos_z = wp.int(grid_pos[2] - 0.5)
    fx = grid_pos - wp.vec3(float(base_pos_x), float(base_pos_y), float(base_pos_z))

    wa = wp.vec3(1.5) - fx
    wb = fx - wp.vec3(1.0)
    wc = fx - wp.vec3(0.5)
    w = wp.mat33(
        wp.cw_mul(wa, wa) * 0.5,
        wp.vec3(0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
        wp.cw_mul(wc, wc) * 0.5,
    )

    v_grid = wp.vec3(0.0)

    for i in range(3):
        for j in range(3):
            for k in range(3):
                ix = base_pos_x + i
                iy = base_pos_y + j
                iz = base_pos_z + k
                if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                    weight = w[0, i] * w[1, j] * w[2, k]
                    v_grid = v_grid + weight * state.grid_v_out[ix, iy, iz]

    m_p = state.particle_mass[p]
    f_p = m_p * (v_grid - state.particle_v[p]) / dt

    com = rigid.position[body_id]
    r = state.particle_x[p] - com
    tau_p = wp.cross(r, f_p)

    wp.atomic_add(rigid.force, body_id, f_p)
    wp.atomic_add(rigid.torque, body_id, tau_p)


@wp.kernel
def update_rigid_bodies(rigid: RigidBodyStruct, gravity: wp.vec3, dt: float):
    b = wp.tid()  # body index

    m = rigid.mass[b]

    if m < 1e-4:
        rigid.velocity[b] = wp.vec3(0.0)
        rigid.omega[b] = wp.vec3(0.0)
        rigid.force[b] = wp.vec3(0.0)
        rigid.torque[b] = wp.vec3(0.0)
        rigid.mass[b] = 0.0
        return
    I_inv = rigid.inertia_inv[b]

    total_force = rigid.force[b] + m * gravity
    a = total_force / m

    rigid.velocity[b] = rigid.velocity[b] + a * dt
    rigid.position[b] = rigid.position[b] + rigid.velocity[b] * dt

    alpha = I_inv @ rigid.torque[b]
    rigid.omega[b] = rigid.omega[b] + alpha * dt

    # dq/dt = 0.5 * ω * q
    omega = rigid.omega[b]
    q = rigid.rotation[b]

    ox, oy, oz = omega[0], omega[1], omega[2]
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    dq_x = (oy * qz - oz * qy + qw * ox) * 0.5
    dq_y = (oz * qx - ox * qz + qw * oy) * 0.5
    dq_z = (ox * qy - oy * qx + qw * oz) * 0.5
    dq_w = (-ox * qx - oy * qy - oz * qz) * 0.5

    q_new = wp.quat(qx + dq_x * dt, qy + dq_y * dt, qz + dq_z * dt, qw + dq_w * dt)
    rigid.rotation[b] = wp.normalize(q_new)

    rigid.force[b] = wp.vec3(0.0)
    rigid.torque[b] = wp.vec3(0.0)


@wp.kernel
def update_rigid_particles(state: MPMStateStruct, model: MPMModelStruct, rigid: RigidBodyStruct):
    p = wp.tid()

    if state.particle_selection[p] != 0:
        return

    body_id = state.rigid_body_id[p]
    if body_id < 0:
        return

    com = rigid.position[body_id]
    q = rigid.rotation[body_id]
    v_com = rigid.velocity[body_id]
    omega = rigid.omega[body_id]

    x_local = state.particle_x_local[p]
    x_rotated = wp.quat_rotate(q, x_local)

    new_pos = com + x_rotated

    nx = state.grid_m.shape[0]
    ny = state.grid_m.shape[1]
    nz = state.grid_m.shape[2]

    margin = model.dx * 3.0
    limit_x = float(nx) * model.dx - margin
    limit_y = float(ny) * model.dx - margin
    limit_z = float(nz) * model.dx - margin

    state.particle_x[p] = wp.vec3(
        wp.clamp(new_pos[0], margin, limit_x),
        wp.clamp(new_pos[1], margin, limit_y),
        wp.clamp(new_pos[2], margin, limit_z),
    )

    state.particle_v[p] = v_com + wp.cross(omega, x_rotated)

    state.particle_F[p] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state.particle_C[p] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def enforce_rigid_body_velocity_on_grid(
    state: MPMStateStruct, model: MPMModelStruct, rigid: RigidBodyStruct
):
    i, j, k = wp.tid()

    m_rigid = state.grid_rigid_mass[i, j, k]

    if m_rigid > 0.0:
        body_id = state.grid_rigid_id[i, j, k]
        if body_id >= 0:
            grid_pos = wp.vec3(float(i) * model.dx, float(j) * model.dx, float(k) * model.dx)

            com = rigid.position[body_id]
            v_com = rigid.velocity[body_id]
            omega = rigid.omega[body_id]
            r = grid_pos - com
            v_rigid_at_grid = v_com + wp.cross(omega, r)

            v_current = state.grid_v_out[i, j, k]

            v_rel = v_current - v_rigid_at_grid

            dist = wp.length(r)
            if dist > 1e-6:
                normal = r / dist
            else:
                normal = wp.vec3(0.0, 0.0, 1.0)

            v_normal_val = wp.dot(v_rel, normal)

            if v_normal_val < 0.0:
                friction_coeff = 0.1
                v_tangential = state.grid_v_out[i, j, k] - v_rigid_at_grid
                state.grid_v_out[i, j, k] = v_rigid_at_grid + v_tangential * (1.0 - friction_coeff)
            else:
                pass


@wp.kernel
def compute_cov_from_F(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    F = state.particle_F_trial[p]

    init_cov = wp.mat33(0.0)
    init_cov[0, 0] = state.particle_init_cov[p * 6]
    init_cov[0, 1] = state.particle_init_cov[p * 6 + 1]
    init_cov[0, 2] = state.particle_init_cov[p * 6 + 2]
    init_cov[1, 0] = state.particle_init_cov[p * 6 + 1]
    init_cov[1, 1] = state.particle_init_cov[p * 6 + 3]
    init_cov[1, 2] = state.particle_init_cov[p * 6 + 4]
    init_cov[2, 0] = state.particle_init_cov[p * 6 + 2]
    init_cov[2, 1] = state.particle_init_cov[p * 6 + 4]
    init_cov[2, 2] = state.particle_init_cov[p * 6 + 5]

    cov = F * init_cov * wp.transpose(F)

    state.particle_cov[p * 6] = cov[0, 0]
    state.particle_cov[p * 6 + 1] = cov[0, 1]
    state.particle_cov[p * 6 + 2] = cov[0, 2]
    state.particle_cov[p * 6 + 3] = cov[1, 1]
    state.particle_cov[p * 6 + 4] = cov[1, 2]
    state.particle_cov[p * 6 + 5] = cov[2, 2]


@wp.kernel
def compute_R_from_F(state: MPMStateStruct, model: MPMModelStruct):
    p = wp.tid()

    F = state.particle_F_trial[p]

    # polar svd decomposition
    U = wp.mat33(0.0)
    V = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    wp.svd3(F, U, sig, V)

    if wp.determinant(U) < 0.0:
        U[0, 2] = -U[0, 2]
        U[1, 2] = -U[1, 2]
        U[2, 2] = -U[2, 2]

    if wp.determinant(V) < 0.0:
        V[0, 2] = -V[0, 2]
        V[1, 2] = -V[1, 2]
        V[2, 2] = -V[2, 2]

    # compute rotation matrix
    R = U * wp.transpose(V)
    state.particle_R[p] = wp.transpose(R)


@wp.kernel
def add_damping_via_grid(state: MPMStateStruct, scale: float, dt: float):
    grid_x, grid_y, grid_z = wp.tid()
    scale_factor = 1.0 - scale * dt

    if scale_factor < 0.0:
        scale_factor = 0.0

    state.grid_v_out[grid_x, grid_y, grid_z] = (
        state.grid_v_out[grid_x, grid_y, grid_z] * scale_factor
    )


@wp.kernel
def selection_add_impulse_on_particles(state: MPMStateStruct, impulse_modifier: Impulse_modifier):
    p = wp.tid()
    offset = state.particle_x[p] - impulse_modifier.point
    if (
        wp.abs(offset[0]) < impulse_modifier.size[0]
        and wp.abs(offset[1]) < impulse_modifier.size[1]
        and wp.abs(offset[2]) < impulse_modifier.size[2]
    ):
        impulse_modifier.mask[p] = 1
    else:
        impulse_modifier.mask[p] = 0


@wp.kernel
def selection_enforce_particle_velocity_translation(
    state: MPMStateStruct, velocity_modifier: ParticleVelocityModifier
):
    p = wp.tid()
    offset = state.particle_x[p] - velocity_modifier.point
    if (
        wp.abs(offset[0]) < velocity_modifier.size[0]
        and wp.abs(offset[1]) < velocity_modifier.size[1]
        and wp.abs(offset[2]) < velocity_modifier.size[2]
    ):
        velocity_modifier.mask[p] = 1
    else:
        velocity_modifier.mask[p] = 0


@wp.kernel
def selection_enforce_particle_velocity_cylinder(
    state: MPMStateStruct, velocity_modifier: ParticleVelocityModifier
):
    p = wp.tid()
    offset = state.particle_x[p] - velocity_modifier.point

    vertical_distance = wp.abs(wp.dot(offset, velocity_modifier.normal))

    horizontal_distance = wp.length(
        offset - wp.dot(offset, velocity_modifier.normal) * velocity_modifier.normal
    )
    if (
        vertical_distance < velocity_modifier.half_height_and_radius[0]
        and horizontal_distance < velocity_modifier.half_height_and_radius[1]
    ):
        velocity_modifier.mask[p] = 1
    else:
        velocity_modifier.mask[p] = 0


@wp.kernel
def bc_mesh(
    model: MPMModelStruct,
    state: MPMStateStruct,
    vol: wp.uint64,
    thickness: float,
    # out_mask: wp.array3d(dtype=int),  # 0 or 1
):
    ix, iy, iz = wp.tid()

    x = wp.vec3(
        (float(ix) + 0.5) * model.dx,
        (float(iy) + 0.5) * model.dx,
        (float(iz) + 0.5) * model.dx,
    )

    q = wp.volume_world_to_index(vol, x)

    n = wp.vec3()
    d = wp.volume_sample_grad_f(vol, q, wp.Volume.LINEAR, n)

    if wp.abs(d) < thickness:
        state.grid_mesh_bc[ix, iy, iz] = 1
    else:
        state.grid_mesh_bc[ix, iy, iz] = 0


@wp.kernel
def sanitize_F_Jp(state: MPMStateStruct):
    p = wp.tid()
    if state.particle_selection[p] != 0:
        return
    F = state.particle_F_trial[p]
    J = wp.determinant(F)
    if wp.isnan(J) or wp.abs(J) < 1e-8 or wp.abs(J) > 1e4:
        state.particle_F_trial[p] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        state.particle_F[p] = state.particle_F_trial[p]
        state.particle_Jp[p] = 1.0
    else:
        state.particle_Jp[p] = wp.clamp(state.particle_Jp[p], 1e-4, 1e4)
    state.particle_vol[p] = wp.max(state.particle_vol[p], 1e-12)


@wp.kernel
def compute_adhesion_force_grid_based(
    state: MPMStateStruct, model: MPMModelStruct, adhesion_strength: float, dt: float
):
    p = wp.tid()

    if state.particle_selection[p] != 0:
        return

    if model.material[p] != 6:
        return

    if state.particle_bc[p] != 1:
        return

    nx = state.grid_m.shape[0]
    ny = state.grid_m.shape[1]
    nz = state.grid_m.shape[2]

    pos_p = state.particle_x[p]
    grid_pos = pos_p * model.inv_dx
    base_i = wp.int(grid_pos[0] - 0.5)
    base_j = wp.int(grid_pos[1] - 0.5)
    base_k = wp.int(grid_pos[2] - 0.5)

    fluid_center_x = float(0.0)
    fluid_center_y = float(0.0)
    fluid_center_z = float(0.0)
    total_mass = float(0.0)

    has_rigid = int(0)

    for di in range(-2, 4):
        for dj in range(-2, 4):
            for dk in range(-2, 4):
                ix = base_i + di
                iy = base_j + dj
                iz = base_k + dk

                if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                    grid_node_pos = wp.vec3(float(ix), float(iy), float(iz)) * model.dx

                    if state.grid_rigid_mass[ix, iy, iz] > 1e-6:
                        has_rigid = 1

                    m = state.grid_m[ix, iy, iz] - state.grid_rigid_mass[ix, iy, iz]
                    if m > 1e-6:
                        fluid_center_x = fluid_center_x + grid_node_pos[0] * m
                        fluid_center_y = fluid_center_y + grid_node_pos[1] * m
                        fluid_center_z = fluid_center_z + grid_node_pos[2] * m
                        total_mass = total_mass + m

    if has_rigid == 0:
        return

    if total_mass > 1e-6:
        fluid_center = wp.vec3(fluid_center_x, fluid_center_y, fluid_center_z) / total_mass

        to_center = fluid_center - pos_p
        dist = wp.length(to_center)

        if dist > 1e-6:
            direction = to_center / dist

            color_grad = state.particle_color_gradient[p]
            grad_len = wp.length(color_grad)

            if grad_len > 1e-6:
                surface_normal = color_grad / grad_len

                dot_val = wp.dot(surface_normal, direction)

                if dot_val < 0.0:
                    force_mag = adhesion_strength * (-dot_val)
                    adhesion_force = direction * force_mag

                    max_dv = 0.3 * model.dx / dt
                    dv = adhesion_force * dt / state.particle_mass[p]
                    dv_len = wp.length(dv)
                    if dv_len > max_dv:
                        dv = dv * (max_dv / dv_len)

                    state.particle_v[p] = state.particle_v[p] + dv


@wp.kernel
def apply_adhesion_on_grid(
    state: MPMStateStruct, model: MPMModelStruct, adhesion_strength: float, dt: float
):
    i, j, k = wp.tid()

    m_total = state.grid_m[i, j, k]
    m_rigid = state.grid_rigid_mass[i, j, k]

    if m_total < 1e-10:
        return

    if m_rigid < 1e-10:
        return

    m_fluid = m_total - m_rigid

    if m_fluid < 1e-10:
        return

    v_mixed = state.grid_v_out[i, j, k]

    color_grad = state.grid_color_gradient[i, j, k]
    grad_len = wp.length(color_grad)

    if grad_len > 0.1:
        normal = color_grad / grad_len

        v_normal = wp.dot(v_mixed, normal)

        if v_normal > 0.0:
            damping = adhesion_strength * dt
            damping = wp.min(damping, 0.9)

            v_correction = -damping * v_normal * normal
            state.grid_v_out[i, j, k] = v_mixed + v_correction


# update rigid body info after phase change


# update rigid body info after phase change
@wp.kernel
def zero_rigid_temp_buffers(
    rigid: RigidBodyStruct,  # Change: Input is now RigidBodyStruct
):
    i = wp.tid()
    rigid.temp_moment[i] = wp.vec3(0.0)
    rigid.temp_mass[i] = 0.0


@wp.kernel
def accumulate_rigid_stats(
    state: MPMStateStruct,
    rigid: RigidBodyStruct,  # Add rigid struct input
):
    p = wp.tid()

    if state.particle_selection[p] == 0:
        bid = state.rigid_body_id[p]

        if bid >= 0:
            m = state.particle_mass[p]
            x = state.particle_x[p]
            wp.atomic_add(rigid.temp_moment, bid, x * m)
            wp.atomic_add(rigid.temp_mass, bid, m)


@wp.kernel
def apply_rigid_com_update(rigid: RigidBodyStruct):
    b = wp.tid()
    m = rigid.temp_mass[b]
    if m > 1e-6:
        rigid.mass[b] = m

        new_com = rigid.temp_moment[b] / m
        rigid.position[b] = new_com
    else:
        rigid.mass[b] = 0.0


@wp.kernel
def update_particle_local_pos(state: MPMStateStruct, rigid: RigidBodyStruct):
    p = wp.tid()
    if state.particle_selection[p] == 0:
        bid = state.rigid_body_id[p]
        if bid >= 0:
            com = rigid.position[bid]
            q = rigid.rotation[bid]
            x_world = state.particle_x[p]

            q_inv = wp.quat_inverse(q)
            rel_pos = x_world - com
            state.particle_x_local[p] = wp.quat_rotate(q_inv, rel_pos)


@wp.kernel
def constrain_rigid_body_movement(
    rigid: RigidBodyStruct,
    model: MPMModelStruct,
    lock_rotation: int,
    lock_xy: int,
    damping_factor: float,
    dt: float,
):
    b = wp.tid()

    if lock_rotation == 1:
        rigid.omega[b] = wp.vec3(0.0, 0.0, 0.0)
        rigid.torque[b] = wp.vec3(0.0, 0.0, 0.0)

    if lock_xy == 1:
        current_v = rigid.velocity[b]

        vz = current_v[2]

        damping_factor = 1.0 - damping_factor * dt
        vz *= damping_factor

        rigid.velocity[b] = wp.vec3(0.0, 0.0, vz)
        rigid.force[b] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def dissolve_small_rigid_bodies(
    state: MPMStateStruct, model: MPMModelStruct, rigid: RigidBodyStruct, threshold_mass: float
):
    p = wp.tid()

    bid = state.rigid_body_id[p]

    if bid >= 0:
        current_body_mass = rigid.mass[bid]

        if current_body_mass < threshold_mass:
            state.rigid_body_id[p] = -1

            state.particle_phase[p] = 1
            model.material[p] = 6

            state.particle_Jp[p] = 1.0
            state.particle_U[p] = model.latent_heat[p]
            state.particle_F[p] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
