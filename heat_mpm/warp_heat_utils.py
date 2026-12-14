import warp as wp


@wp.struct
class MPMModelStruct:
    grid_lim: float
    n_particles: int
    n_grid: int
    dx: float
    inv_dx: float
    grid_dim_x: int
    grid_dim_y: int
    grid_dim_z: int
    T_air: float
    convec_coeff: float
    viscos_coeff: float
    # thermal thickening of the melt: eta = viscos_coeff * min(exp(viscos_temp_k * (viscos_temp_ref - T)), viscos_max_scale)
    viscos_temp_k: float
    # liquid volume correction: where the grid density exceeds a liquid particle's rest density (over-packed
    # particles the tracked J does not see, typical at ~1 particle per cell), J is relaxed towards
    # rho0 / rho_grid at this rate per second, so the pressure pushes the particles apart. 0 = off.
    fluid_density_corr: float
    mesh_contact_tight: int  # 1: only particles whose nearest grid node lies in the collider band exchange heat with it
    viscos_temp_ref: float
    viscos_max_scale: float
    T_bottom: float
    Grid_bottom: int
    bottom_coeff: float
    T_mesh: float
    # evaporation of warm liquid at the free surface (vapour source + evaporative cooling)
    evap_coeff: float
    T_evap: float
    # snow: Stomakhin-style critical compression / stretch and hardening, plus the
    # coupling to the liquid-water fraction w = U / L of a partially melted particle:
    # the ice matrix weakens (snow_wet_soften = stiffness multiplier at w = 1) and the
    # pore space collapses (snow_melt_shrink = rho_snow / rho_water, rest height ratio at w = 1).
    snow_theta_c: float
    snow_theta_s: float
    snow_xi: float
    snow_wet_soften: float
    snow_melt_shrink: float
    # emissivity: float
    mu: wp.array(dtype=float)
    lam: wp.array(dtype=float)
    E: wp.array(dtype=float)
    nu: wp.array(dtype=float)
    bulk: wp.array(dtype=float)
    material: wp.array(dtype=int)
    latent_heat: wp.array(dtype=float)
    latent_heat_boiling: wp.array(dtype=float)
    m_theta: wp.array(dtype=float)
    b_theta: wp.array(dtype=float)

    thermal_conductivity: wp.array(dtype=float)
    specific_heat: wp.array(dtype=float)
    viscosity: wp.array(dtype=float)

    yield_stress: wp.array(dtype=float)
    friction_angle: float
    alpha: float
    gravitational_accelaration: wp.vec3
    hardening: float
    xi: float
    plastic_viscosity: float
    softening: float

    rpic_damping: float
    grid_v_damping_scale: float

    update_cov_with_F: int


@wp.struct
class MPMStateStruct:
    # particle
    particle_x: wp.array(dtype=wp.vec3)  # current position
    particle_v: wp.array(dtype=wp.vec3)  # particle velocity
    particle_F: wp.array(dtype=wp.mat33)  # particle elastic deformation gradient
    particle_normal: wp.array(dtype=wp.vec3)  # particle normal vector
    particle_init_cov: wp.array(dtype=float)  # initial covariance matrix
    particle_cov: wp.array(dtype=float)  # current covariance matrix
    particle_F_trial: wp.array(
        dtype=wp.mat33
    )  # apply return mapping on this to obtain elastic def grad
    particle_R: wp.array(dtype=wp.mat33)  # rotation matrix
    particle_stress: wp.array(dtype=wp.mat33)  # Kirchoff stress, elastic stress
    particle_C: wp.array(dtype=wp.mat33)
    particle_vol: wp.array(dtype=float)  # current volume
    particle_mass: wp.array(dtype=float)  # mass
    particle_density: wp.array(dtype=float)  # density
    particle_Jp: wp.array(dtype=float)

    particle_selection: wp.array(dtype=int)
    particle_theta: wp.array(dtype=float)
    particle_U: wp.array(dtype=float)  # currently accumulated heat
    particle_Ub: wp.array(dtype=float)  # accumulated boiling heat
    particle_wmax: wp.array(
        dtype=float
    )  # snow: largest liquid-water fraction reached (densification is irreversible)
    particle_phase: wp.array(dtype=int)
    particle_bc: wp.array(dtype=int)  # particle boundary condition
    particle_deltat: wp.array(dtype=float)

    # grid
    grid_m: wp.array(dtype=float, ndim=3)
    grid_air: wp.array(dtype=int, ndim=3)
    grid_surface: wp.array(dtype=int, ndim=3)
    cell_mask: wp.array(dtype=int, ndim=3)
    # grid_normal: wp.array(dtype=wp.vec3, ndim=3)
    grid_chi: wp.array(dtype=float, ndim=3)
    grid_v_in: wp.array(dtype=wp.vec3, ndim=3)  # grid node momentum/velocity
    grid_v_out: wp.array(dtype=wp.vec3, ndim=3)  # grid node momentum/velocity, after grid update
    grid_f: wp.array(dtype=wp.vec3, ndim=3)  # grid node force
    grid_theta: wp.array(dtype=float, ndim=3)
    grid_d_theta: wp.array(dtype=float, ndim=3)
    grid_thermal_mass: wp.array(dtype=float, ndim=3)
    grid_theta_sum: wp.array(dtype=float, ndim=3)
    grid_theta_next: wp.array(dtype=float, ndim=3)
    grid_dirichlet_mask: wp.array(dtype=int, ndim=3)  # mask for dirichlet boundary condition
    cg_KX: wp.array(dtype=float, ndim=3)
    grid_occ: wp.array(dtype=float, ndim=3)
    grid_fluid_w: wp.array(
        dtype=float, ndim=3
    )  # liquid share of grid_occ (for fluid-aware wall friction)
    cell_occ: wp.array(dtype=float, ndim=3)
    grid_color: wp.array(dtype=float, ndim=3)
    grid_color_gradient: wp.array(dtype=wp.vec3, ndim=3)
    grid_mesh_bc: wp.array(dtype=int, ndim=3)

    particle_color_gradient: wp.array(dtype=wp.vec3)
    particle_theta_gradient: wp.array(dtype=wp.vec3)

    # rigid information

    rigid_body_id: wp.array(dtype=wp.int32)

    particle_x_local: wp.array(dtype=wp.vec3)
    grid_rigid_mass: wp.array(dtype=float, ndim=3)
    grid_rigid_id: wp.array(dtype=int, ndim=3)


# rigid body structures
@wp.struct
class RigidBodyStruct:
    n_bodies: int
    mass: wp.array(dtype=float)
    inertia: wp.array(dtype=wp.mat33)
    inertia_inv: wp.array(dtype=wp.mat33)

    position: wp.array(dtype=wp.vec3)
    velocity: wp.array(dtype=wp.vec3)
    rotation: wp.array(dtype=wp.quat)
    omega: wp.array(dtype=wp.vec3)

    force: wp.array(dtype=wp.vec3)
    torque: wp.array(dtype=wp.vec3)
    temp_moment: wp.array(dtype=wp.vec3)
    temp_mass: wp.array(dtype=float)


# for various boundary conditions
@wp.struct
class Dirichlet_collider:
    point: wp.vec3
    normal: wp.vec3
    direction: wp.vec3

    start_time: float
    end_time: float

    friction: float
    surface_type: int

    velocity: wp.vec3

    threshold: float
    reset: int
    index: int

    x_unit: wp.vec3
    y_unit: wp.vec3
    radius: float
    v_scale: float
    width: float
    height: float
    length: float
    R: float

    size: wp.vec3

    horizontal_axis_1: wp.vec3
    horizontal_axis_2: wp.vec3
    half_height_and_radius: wp.vec2

    has_radius: int  # 1 if has radius, else 0
    band: float

    use_sdf: int
    volume: wp.uint64
    margin: float
    thickness: float
    friction_fluid: float  # wall friction seen by liquid (sdf collider)
    drag_fluid: float  # viscous (speed-proportional) wall drag on liquid, 1/s (sdf collider)
    film_h: float  # dish: a liquid film thinner than this (cells) is pinned to the wall; 0 = off
    film_rho: float  # dish: liquid density that turns column mass into film thickness


@wp.struct
class ThetaDirichlet:
    start_time: float
    end_time: float
    theta: float


@wp.struct
class ThetaRadiation:
    start_time: float
    end_time: float
    theta: float
    pos: wp.vec3
    eps_rad: float


@wp.struct
class ThetaRadiationDirectional:
    """K-direction envmap radiation BC. Used for M1.1 (envmap-driven radiation).
    K=1 with single dir reduces to point-source-at-infinity (existing kernel minus 1/(4πr²))."""

    start_time: float
    end_time: float
    theta: float  # T_src (effective sky/source temperature)
    eps_rad: float
    K: int
    dirs: wp.array(dtype=wp.vec3)  # (K,) world-space unit directions (Z-up)
    weights: wp.array(dtype=float)  # (K,) median-cut normalized, sum = 1
    use_static: int  # 1 -> also ray-march the static scene occupancy below
    # shortwave absorptivity (1 - albedo) per material state; 1 = legacy behaviour
    absorb_fluid: float
    absorb_snow: float  # dry snow
    absorb_snow_wet: float  # fully wet snow (albedo feedback), blended by w = U / L
    # > 0: particles are a participating medium with this extinction coefficient [1/length]
    # (Beer-Lambert), so sunlight is absorbed over a depth instead of at the surface only
    extinction: float
    # participating-medium mode: Newton exchange with the air, distributed over the sky-exposed
    # top of the snowpack with the same Beer-Lambert weight (integrates to conv_coeff per unit area)
    conv_coeff: float
    occ_static: wp.array3d(
        dtype=float
    )  # (n-1)^3 occupancy of static scene geometry (e.g. SDF collider)


@wp.struct
class ThetaNeumann:
    start_time: float
    end_time: float
    flux: float  # heat flux (W/m^2)


@wp.struct
class Impulse_modifier:
    # this needs to be changed for each different BC!
    point: wp.vec3
    normal: wp.vec3
    start_time: float
    end_time: float
    force: wp.vec3
    forceTimesDt: wp.vec3
    numsteps: int

    point: wp.vec3
    size: wp.vec3
    mask: wp.array(dtype=int)


@wp.struct
class MPMtailoredStruct:
    # this needs to be changed for each different BC!
    point: wp.vec3
    normal: wp.vec3
    start_time: float
    end_time: float
    friction: float
    surface_type: int
    velocity: wp.vec3
    threshold: float
    reset: int

    point_rotate: wp.vec3
    normal_rotate: wp.vec3
    x_unit: wp.vec3
    y_unit: wp.vec3
    radius: float
    v_scale: float
    width: float
    point_plane: wp.vec3
    normal_plane: wp.vec3
    velocity_plane: wp.vec3
    threshold_plane: float


@wp.struct
class MaterialParamsModifier:
    point: wp.vec3
    size: wp.vec3
    E: float
    nu: float
    density: float


@wp.struct
class ParticleVelocityModifier:
    point: wp.vec3
    normal: wp.vec3
    half_height_and_radius: wp.vec2
    rotation_scale: float
    translation_scale: float

    size: wp.vec3

    horizontal_axis_1: wp.vec3
    horizontal_axis_2: wp.vec3

    start_time: float

    end_time: float

    velocity: wp.vec3

    mask: wp.array(dtype=int)


@wp.kernel
def set_vec3_to_zero(target_array: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    target_array[tid] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def set_mat33_to_identity(target_array: wp.array(dtype=wp.mat33)):
    tid = wp.tid()
    target_array[tid] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.kernel
def add_identity_to_mat33(target_array: wp.array(dtype=wp.mat33)):
    tid = wp.tid()
    target_array[tid] = wp.add(
        target_array[tid], wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def subtract_identity_to_mat33(target_array: wp.array(dtype=wp.mat33)):
    tid = wp.tid()
    target_array[tid] = wp.sub(
        target_array[tid], wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def add_vec3_to_vec3(first_array: wp.array(dtype=wp.vec3), second_array: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    first_array[tid] = wp.add(first_array[tid], second_array[tid])


@wp.kernel
def set_value_to_float_array(target_array: wp.array(dtype=float), value: float):
    tid = wp.tid()
    target_array[tid] = value


@wp.kernel
def get_float_array_product(
    arrayA: wp.array(dtype=float),
    arrayB: wp.array(dtype=float),
    arrayC: wp.array(dtype=float),
):
    tid = wp.tid()
    arrayC[tid] = arrayA[tid] * arrayB[tid]


def torch2warp_quat(t, copy=False, dtype=wp.float32, dvc=None):
    if dvc is not None:
        t = t.to(dvc)
    if copy:
        t = t.clone()
    return wp.from_torch(t.contiguous(), dtype=wp.quat)


def torch2warp_float(t, copy=False, dtype=wp.float32, dvc=None):
    if dvc is not None:
        t = t.to(dvc)
    if copy:
        t = t.clone()
    return wp.from_torch(t.contiguous(), dtype=wp.float32)


def torch2warp_vec3(t, copy=False, dtype=wp.float32, dvc=None):
    if dvc is not None:
        t = t.to(dvc)
    if copy:
        t = t.clone()
    return wp.from_torch(t.contiguous(), dtype=wp.vec3)


def torch2warp_mat33(t, copy=False, dtype=wp.float32, dvc=None):
    if dvc is not None:
        t = t.to(dvc)
    if copy:
        t = t.clone()
    return wp.from_torch(t.contiguous(), dtype=wp.mat33)
