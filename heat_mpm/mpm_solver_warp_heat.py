"""Warp solver for coupled heat transfer, phase change and MPM dynamics."""

import logging
import math

import numpy as np
import torch
import warp as wp

from .mpm_heat_utils import (
    accumulate_rigid_stats,
    add_damping_via_grid,
    apply_adhesion_on_grid,
    apply_rigid_com_update,
    bc_mesh,
    calculate_heat_flux,
    collect_rigid_body_forces,
    compute_adhesion_force_grid_based,
    compute_bulk,
    compute_cov_from_F,
    compute_mu_lam_from_E_nu,
    compute_R_from_F,
    compute_stress_from_F_trial,
    constrain_rigid_body_movement,
    dissolve_small_rigid_bodies,
    enforce_rigid_body_velocity_on_grid,
    finalize_grid,
    g2p,
    g2p_heat,
    grid_heat_normalization,
    grid_heat_update,
    grid_normalization_and_gravity,
    nodes_to_cells_occupancy,
    p2g_apic_with_stress,
    p2g_heat,
    reset_phase,
    sanitize_F_Jp,
    selection_add_impulse_on_particles,
    selection_enforce_particle_velocity_cylinder,
    selection_enforce_particle_velocity_translation,
    set_init_JP_U_Phase,
    update_particle_local_pos,
    update_phase_with_latent,
    update_rigid_bodies,
    update_rigid_particles,
    zero_grid,
    zero_heat_grid,
    zero_particle_normal,
    zero_rigid_temp_buffers,
)
from .scene import MATERIAL_IDS
from .surface import (
    make_fibonacci_dirs,
    mark_caps_classify_hashgrid,
    pca_normals_surface_hashgrid,
)
from .warp_heat_utils import (
    Dirichlet_collider,
    Impulse_modifier,
    MPMModelStruct,
    MPMStateStruct,
    MPMtailoredStruct,
    ParticleVelocityModifier,
    RigidBodyStruct,
    ThetaDirichlet,
    ThetaNeumann,
    ThetaRadiation,
    ThetaRadiationDirectional,
    get_float_array_product,
    set_mat33_to_identity,
    set_vec3_to_zero,
    torch2warp_float,
    torch2warp_mat33,
    torch2warp_vec3,
)

SB_SIGMA = 5.670374419e-8  # W/(m^2·K^4)
N_THETA = 18
N_PHI = 36


class MPM_Heat_Simulator_WARP:
    """Low-level MPM state. Prefer Simulation for managing per-frame effects."""

    def __init__(self, n_grid=100, grid_lim=1.0, T_air=0.0, device="cuda:0"):

        self._pending_objects = []
        self.n_particles = 0
        self.device = device
        self.n_grid = n_grid

        self.check_finite = False
        self.mpm_model = MPMModelStruct()
        self.mpm_model.grid_lim = grid_lim
        self.mpm_model.n_grid = n_grid
        self.mpm_model.grid_dim_x = n_grid
        self.mpm_model.grid_dim_y = n_grid
        self.mpm_model.grid_dim_z = n_grid
        (
            self.mpm_model.dx,
            self.mpm_model.inv_dx,
        ) = self.mpm_model.grid_lim / n_grid, float(n_grid / self.mpm_model.grid_lim)

        self.mpm_model.T_air = T_air
        self.mpm_model.convec_coeff = 0.0
        self.mpm_model.viscos_coeff = 0.0
        self.mpm_model.mesh_contact_tight = 0
        self.mpm_model.fluid_density_corr = 0.0
        self.mpm_model.viscos_temp_k = 0.0
        self.mpm_model.viscos_temp_ref = 300.0
        self.mpm_model.viscos_max_scale = 1.0
        self.mpm_model.bottom_coeff = 0.0
        self.mpm_model.evap_coeff = 0.0
        self.mpm_model.T_evap = 0.0
        # legacy snow constants (see snow_return_mapping); overridden by config['snow']
        self.mpm_model.snow_theta_c = 0.1
        self.mpm_model.snow_theta_s = 0.05
        self.mpm_model.snow_xi = 5.0
        self.mpm_model.snow_wet_soften = 1.0
        self.mpm_model.snow_melt_shrink = 1.0
        self.T_bottom = 0.0
        self.Grid_bottom = 0
        self.T_mesh = 0.0
        # radiation defaults

        self.mpm_model.update_cov_with_F = False

        self.mpm_model.plastic_viscosity = 0.0
        self.mpm_model.softening = 0.1
        self.mpm_model.hardening = 1
        self.mpm_model.xi = 0.0
        self.mpm_model.friction_angle = 25.0
        sin_phi = wp.sin(self.mpm_model.friction_angle / 180.0 * 3.14159265)
        self.mpm_model.alpha = wp.sqrt(2.0 / 3.0) * 2.0 * sin_phi / (3.0 - sin_phi)
        self.mpm_model.gravitational_accelaration = (
            wp.vec3(0.0, 0.0, -9.8) * self.mpm_model.grid_lim
        )
        self.mpm_model.rpic_damping = 0.0
        self.mpm_model.grid_v_damping_scale = 1.1

        self.mpm_state = None
        self.time = 0.0
        self.profile_kernels = False
        self.time_profile = {}
        self.grid_postprocess = []
        self.heat_grid_postprocess_dirichlet = []
        self.heat_particle_postprocess_radiation = []
        self.heat_particle_postprocess_radiation_directional = []
        self.collider_params = []
        self.dirichlet_params = []
        self.radiation_params = []
        self.radiation_directional_params = []
        self.neumann_params = []
        self.heat_grid_postprocess_neumann = []
        self.modify_bc = []
        self.tailored_struct_for_bc = MPMtailoredStruct()
        self.pre_p2g_operations = []
        self.impulse_params = []
        self.particle_velocity_modifiers = []
        self.particle_velocity_modifier_params = []

        # rigid bodies
        self.n_rigid_bodies = 0
        self.rigid_bodies = None
        self.max_rigid_bodies = 16

        self.material_name_to_id = MATERIAL_IDS.copy()

        self.default_material = {
            "E": 0.0,
            "nu": 0.0,
            "yield_stress": 0.0,
            "density": 0.0,
            "material_type": "jelly",
            "bulk_modulus": 0.0,
            "theta": 0.0,
            "specific_heat": 0.0,
            "thermal_conductivity": 0.0,
            "latent_heat": 1000.0,
            "latent_heat_boiling": 500.0,
        }

    def add_object(self, x, vol, material_properties, v=None, cov=None):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if isinstance(vol, torch.Tensor):
            vol = vol.detach().cpu().numpy()
        if v is not None and isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        if cov is not None and isinstance(cov, torch.Tensor):
            cov = cov.detach().cpu().numpy()

        num_new_particles = x.shape[0]
        if v is None:
            v = np.zeros((num_new_particles, 3), dtype=np.float32)

        obj_data = {
            "x": x,
            "v": v,
            "vol": vol,
            "cov": cov,
            "props": material_properties,
            "num_particles": num_new_particles,
        }
        self._pending_objects.append(obj_data)

    def initialize(self):
        if not self._pending_objects:
            raise ValueError("Queue at least one object before initialize()")

        total_particles = sum(obj["num_particles"] for obj in self._pending_objects)
        self.n_particles = total_particles

        all_x = np.concatenate([obj["x"] for obj in self._pending_objects], axis=0)
        all_v = np.concatenate([obj["v"] for obj in self._pending_objects], axis=0)
        all_vol = np.concatenate([obj["vol"] for obj in self._pending_objects], axis=0)

        self._allocate_warp_memory(total_particles)

        self.mpm_state.particle_x = wp.from_numpy(all_x, dtype=wp.vec3, device=self.device)
        self.mpm_state.particle_v = wp.from_numpy(all_v, dtype=wp.vec3, device=self.device)
        self.mpm_state.particle_vol = wp.from_numpy(all_vol, dtype=float, device=self.device)

        if any(obj["cov"] is not None for obj in self._pending_objects):
            all_cov_list = []
            for obj in self._pending_objects:
                if obj["cov"] is not None:
                    all_cov_list.append(obj["cov"].reshape(-1, 6))
                else:
                    all_cov_list.append(np.zeros((obj["num_particles"], 6), dtype=np.float32))
            all_cov = np.concatenate(all_cov_list, axis=0).flatten()
            self.mpm_state.particle_init_cov = wp.from_numpy(
                all_cov, dtype=float, device=self.device
            )
            if self.mpm_model.update_cov_with_F:
                self.mpm_state.particle_cov.assign(self.mpm_state.particle_init_cov)

        E_host = np.zeros(total_particles, dtype=np.float32)
        nu_host = np.zeros(total_particles, dtype=np.float32)
        yield_stress_host = np.zeros(total_particles, dtype=np.float32)
        density_host = np.zeros(total_particles, dtype=np.float32)
        material_id_host = np.zeros(total_particles, dtype=np.int32)
        bulk_modulus_host = np.zeros(total_particles, dtype=np.float32)
        theta_host = np.zeros(total_particles, dtype=np.float32)
        thermal_conductivity_host = np.zeros(total_particles, dtype=np.float32)
        specific_heat_host = np.zeros(total_particles, dtype=np.float32)
        latent_heat_host = np.zeros(total_particles, dtype=np.float32)
        latent_heat_boiling_host = np.zeros(total_particles, dtype=np.float32)

        current_idx = 0
        for obj in self._pending_objects:
            num_obj_particles = obj["num_particles"]
            end_idx = current_idx + num_obj_particles
            props = self.default_material.copy()
            props.update(obj["props"])

            E_host[current_idx:end_idx] = props["E"]
            nu_host[current_idx:end_idx] = props["nu"]
            yield_stress_host[current_idx:end_idx] = props["yield_stress"]
            density_host[current_idx:end_idx] = props["density"]

            bulk_modulus_host[current_idx:end_idx] = props.get("bulk_modulus")
            theta_host[current_idx:end_idx] = props.get("theta")
            thermal_conductivity_host[current_idx:end_idx] = props.get("thermal_conductivity")
            specific_heat_host[current_idx:end_idx] = props.get("specific_heat")

            # NEW: Assign material ID
            material_type_str = props.get("material_type", "jelly")
            if material_type_str not in self.material_name_to_id:
                raise TypeError(f"Unknown material type: {material_type_str}")
            material_id_host[current_idx:end_idx] = self.material_name_to_id[material_type_str]
            latent_heat_host[current_idx:end_idx] = props.get("latent_heat")
            latent_heat_boiling_host[current_idx:end_idx] = props.get("latent_heat_boiling")
            current_idx = end_idx

        self.mpm_model.E.assign(E_host)

        self.mpm_model.nu.assign(nu_host)
        self.mpm_model.yield_stress.assign(yield_stress_host)
        self.mpm_state.particle_density.assign(density_host)
        self.mpm_model.material.assign(material_id_host)
        self.mpm_model.bulk.assign(bulk_modulus_host)
        self.mpm_state.particle_theta.assign(theta_host)
        self.mpm_model.thermal_conductivity.assign(thermal_conductivity_host)
        self.mpm_model.specific_heat.assign(specific_heat_host)
        self.mpm_model.latent_heat.assign(latent_heat_host)
        self.mpm_model.latent_heat_boiling.assign(latent_heat_boiling_host)

        wp.launch(
            kernel=set_init_JP_U_Phase,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.mpm_model],
            device=self.device,
        )

        wp.launch(
            kernel=set_mat33_to_identity,
            dim=self.n_particles,
            inputs=[self.mpm_state.particle_F_trial],
            device=self.device,
        )
        wp.launch(
            kernel=get_float_array_product,
            dim=self.n_particles,
            inputs=[
                self.mpm_state.particle_density,
                self.mpm_state.particle_vol,
                self.mpm_state.particle_mass,
            ],
            device=self.device,
        )

        self._pending_objects = []

    def add_particles_runtime(self, x, vol, material_properties, v=None, cov=None):
        device = self.device

        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if isinstance(vol, torch.Tensor):
            vol = vol.detach().cpu().numpy()
        if v is not None and isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        if cov is not None and isinstance(cov, torch.Tensor):
            cov = cov.detach().cpu().numpy()

        num_new = x.shape[0]
        if num_new == 0:
            return

        if v is None:
            v = np.zeros((num_new, 3), dtype=np.float32)

        old_n = self.n_particles

        old_x = self.mpm_state.particle_x.numpy()
        old_v = self.mpm_state.particle_v.numpy()
        old_vol = self.mpm_state.particle_vol.numpy()
        old_density = self.mpm_state.particle_density.numpy()

        old_F = self.mpm_state.particle_F.numpy()
        old_F_trial = self.mpm_state.particle_F_trial.numpy()
        old_C = self.mpm_state.particle_C.numpy()
        old_Jp = self.mpm_state.particle_Jp.numpy()

        old_theta = self.mpm_state.particle_theta.numpy()
        old_U = self.mpm_state.particle_U.numpy()
        old_Ub = self.mpm_state.particle_Ub.numpy()
        old_wmax = self.mpm_state.particle_wmax.numpy()

        old_normal = self.mpm_state.particle_normal.numpy()
        old_color_gradient = self.mpm_state.particle_color_gradient.numpy()
        old_theta_gradient = self.mpm_state.particle_theta_gradient.numpy()

        old_E = self.mpm_model.E.numpy()
        old_nu = self.mpm_model.nu.numpy()
        old_yield = self.mpm_model.yield_stress.numpy()
        old_mat_id = self.mpm_model.material.numpy()
        old_bulk = self.mpm_model.bulk.numpy()
        old_k = self.mpm_model.thermal_conductivity.numpy()
        old_cp = self.mpm_model.specific_heat.numpy()
        old_latent = self.mpm_model.latent_heat.numpy()
        old_boiling = self.mpm_model.latent_heat_boiling.numpy()
        old_m_theta = self.mpm_model.m_theta.numpy()
        old_b_theta = self.mpm_model.b_theta.numpy()

        old_rigid_id = self.mpm_state.rigid_body_id.numpy()
        old_selection = self.mpm_state.particle_selection.numpy()
        old_bc = self.mpm_state.particle_bc.numpy()
        old_phase = self.mpm_state.particle_phase.numpy()

        old_x_local = self.mpm_state.particle_x_local.numpy()

        rb_backup = {}
        if self.n_rigid_bodies > 0:
            rb_backup["n_bodies"] = self.rigid_bodies.n_bodies
            rb_backup["mass"] = self.rigid_bodies.mass.numpy()
            rb_backup["inertia"] = self.rigid_bodies.inertia.numpy()
            rb_backup["inertia_inv"] = self.rigid_bodies.inertia_inv.numpy()
            rb_backup["position"] = self.rigid_bodies.position.numpy()
            rb_backup["velocity"] = self.rigid_bodies.velocity.numpy()
            rb_backup["rotation"] = self.rigid_bodies.rotation.numpy()
            rb_backup["omega"] = self.rigid_bodies.omega.numpy()
            rb_backup["force"] = self.rigid_bodies.force.numpy()
            rb_backup["torque"] = self.rigid_bodies.torque.numpy()

        props = self.default_material.copy()
        props.update(material_properties)

        mat_type = props.get("material_type", "jelly")
        mat_id_val = self.material_name_to_id[mat_type]

        new_E = np.full(num_new, props["E"], dtype=np.float32)
        new_nu = np.full(num_new, props["nu"], dtype=np.float32)
        new_yield = np.full(num_new, props["yield_stress"], dtype=np.float32)
        new_rho = np.full(num_new, props["density"], dtype=np.float32)
        new_mat_id = np.full(num_new, mat_id_val, dtype=np.int32)

        new_bulk = np.full(num_new, props.get("bulk_modulus", 0.0), dtype=np.float32)

        new_theta = np.full(num_new, props.get("theta", 298.0), dtype=np.float32)
        new_k = np.full(num_new, props.get("thermal_conductivity", 0.0), dtype=np.float32)
        new_cp = np.full(num_new, props.get("specific_heat", 0.0), dtype=np.float32)
        new_latent = np.full(num_new, props.get("latent_heat", 0.0), dtype=np.float32)
        new_boiling = np.full(num_new, props.get("latent_heat_boiling", 0.0), dtype=np.float32)
        new_m_theta = np.full(num_new, props.get("m_theta", 0.0), dtype=np.float32)
        new_b_theta = np.full(num_new, props.get("b_theta", 0.0), dtype=np.float32)

        new_F = np.zeros((num_new, 3, 3), dtype=np.float32)
        new_F[:] = np.eye(3)  # Identity
        new_C = np.zeros((num_new, 3, 3), dtype=np.float32)
        new_Jp = np.ones(num_new, dtype=np.float32)
        new_rigid_id = np.full(num_new, -1, dtype=np.int32)
        new_selection = np.zeros(num_new, dtype=np.int32)
        new_bc = np.zeros(num_new, dtype=np.int32)
        new_phase = np.zeros(num_new, dtype=np.int32)
        new_x_local = np.zeros((num_new, 3), dtype=np.float32)
        # Liquid parcels enter with the same latent-energy budget as initial fluid.
        new_U = new_latent.copy() if mat_id_val == 6 else np.zeros(num_new, dtype=np.float32)
        new_Ub = np.zeros(num_new, dtype=np.float32)
        new_normal = np.zeros((num_new, 3), dtype=np.float32)
        new_color_gradient = np.zeros((num_new, 3), dtype=np.float32)
        new_theta_gradient = np.zeros((num_new, 3), dtype=np.float32)

        final_x = np.concatenate([old_x, x], axis=0)
        final_v = np.concatenate([old_v, v], axis=0)
        final_vol = np.concatenate([old_vol, vol], axis=0)

        final_density = np.concatenate([old_density, new_rho], axis=0)

        final_F = np.concatenate([old_F, new_F], axis=0)
        final_F_trial = np.concatenate([old_F_trial, new_F], axis=0)  # trial F use Identity too
        final_C = np.concatenate([old_C, new_C], axis=0)
        final_Jp = np.concatenate([old_Jp, new_Jp], axis=0)

        final_theta = np.concatenate([old_theta, new_theta], axis=0)

        final_E = np.concatenate([old_E, new_E], axis=0)
        final_nu = np.concatenate([old_nu, new_nu], axis=0)
        final_yield = np.concatenate([old_yield, new_yield], axis=0)
        final_mat_id = np.concatenate([old_mat_id, new_mat_id], axis=0)
        final_bulk = np.concatenate([old_bulk, new_bulk], axis=0)
        final_k = np.concatenate([old_k, new_k], axis=0)
        final_cp = np.concatenate([old_cp, new_cp], axis=0)
        final_latent = np.concatenate([old_latent, new_latent], axis=0)
        final_boiling = np.concatenate([old_boiling, new_boiling], axis=0)
        final_m_theta = np.concatenate([old_m_theta, new_m_theta], axis=0)
        final_b_theta = np.concatenate([old_b_theta, new_b_theta], axis=0)
        final_rigid_id = np.concatenate([old_rigid_id, new_rigid_id], axis=0)
        final_selection = np.concatenate([old_selection, new_selection], axis=0)
        final_bc = np.concatenate([old_bc, new_bc], axis=0)
        final_phase = np.concatenate([old_phase, new_phase], axis=0)
        final_x_local = np.concatenate([old_x_local, new_x_local], axis=0)
        final_U = np.concatenate([old_U, new_U], axis=0)
        final_Ub = np.concatenate([old_Ub, new_Ub], axis=0)
        final_normal = np.concatenate([old_normal, new_normal], axis=0)
        final_color_gradient = np.concatenate([old_color_gradient, new_color_gradient], axis=0)
        final_theta_gradient = np.concatenate([old_theta_gradient, new_theta_gradient], axis=0)

        self.n_particles = old_n + num_new

        self._allocate_warp_memory(self.n_particles)

        self.mpm_state.particle_x = wp.from_numpy(final_x, dtype=wp.vec3, device=device)
        self.mpm_state.particle_v = wp.from_numpy(final_v, dtype=wp.vec3, device=device)
        self.mpm_state.particle_vol = wp.from_numpy(final_vol, dtype=float, device=device)
        self.mpm_state.particle_density = wp.from_numpy(final_density, dtype=float, device=device)

        self.mpm_state.particle_F = wp.from_numpy(final_F, dtype=wp.mat33, device=device)
        self.mpm_state.particle_F_trial = wp.from_numpy(
            final_F_trial, dtype=wp.mat33, device=device
        )
        self.mpm_state.particle_C = wp.from_numpy(final_C, dtype=wp.mat33, device=device)
        self.mpm_state.particle_Jp = wp.from_numpy(final_Jp, dtype=float, device=device)
        self.mpm_state.particle_theta = wp.from_numpy(final_theta, dtype=float, device=device)

        self.mpm_model.E = wp.from_numpy(final_E, dtype=float, device=device)
        self.mpm_model.nu = wp.from_numpy(final_nu, dtype=float, device=device)
        self.mpm_model.yield_stress = wp.from_numpy(final_yield, dtype=float, device=device)
        self.mpm_model.material = wp.from_numpy(final_mat_id, dtype=int, device=device)
        self.mpm_model.bulk = wp.from_numpy(final_bulk, dtype=float, device=device)
        self.mpm_model.thermal_conductivity = wp.from_numpy(final_k, dtype=float, device=device)
        self.mpm_model.specific_heat = wp.from_numpy(final_cp, dtype=float, device=device)
        self.mpm_model.latent_heat = wp.from_numpy(final_latent, dtype=float, device=device)
        self.mpm_model.latent_heat_boiling = wp.from_numpy(
            final_boiling, dtype=float, device=device
        )
        self.mpm_model.m_theta = wp.from_numpy(final_m_theta, dtype=float, device=device)
        self.mpm_model.b_theta = wp.from_numpy(final_b_theta, dtype=float, device=device)
        self.mpm_state.rigid_body_id = wp.from_numpy(final_rigid_id, dtype=wp.int32, device=device)
        self.mpm_state.particle_selection = wp.from_numpy(final_selection, dtype=int, device=device)
        self.mpm_state.particle_bc = wp.from_numpy(final_bc, dtype=int, device=device)
        self.mpm_state.particle_phase = wp.from_numpy(final_phase, dtype=int, device=device)
        self.mpm_state.particle_x_local = wp.from_numpy(final_x_local, dtype=wp.vec3, device=device)
        self.mpm_state.particle_U = wp.from_numpy(final_U, dtype=float, device=device)
        self.mpm_state.particle_Ub = wp.from_numpy(final_Ub, dtype=float, device=device)
        self.mpm_state.particle_wmax = wp.from_numpy(
            np.concatenate([old_wmax, np.zeros(num_new, dtype=np.float32)], axis=0),
            dtype=float,
            device=device,
        )
        self.mpm_state.particle_normal = wp.from_numpy(final_normal, dtype=wp.vec3, device=device)
        self.mpm_state.particle_color_gradient = wp.from_numpy(
            final_color_gradient, dtype=wp.vec3, device=device
        )
        self.mpm_state.particle_theta_gradient = wp.from_numpy(
            final_theta_gradient, dtype=wp.vec3, device=device
        )

        if self.n_rigid_bodies > 0 and rb_backup:
            self.rigid_bodies.n_bodies = rb_backup["n_bodies"]

            self.rigid_bodies.mass = wp.from_numpy(rb_backup["mass"], dtype=float, device=device)
            self.rigid_bodies.inertia = wp.from_numpy(
                rb_backup["inertia"], dtype=wp.mat33, device=device
            )
            self.rigid_bodies.inertia_inv = wp.from_numpy(
                rb_backup["inertia_inv"], dtype=wp.mat33, device=device
            )
            self.rigid_bodies.position = wp.from_numpy(
                rb_backup["position"], dtype=wp.vec3, device=device
            )
            self.rigid_bodies.velocity = wp.from_numpy(
                rb_backup["velocity"], dtype=wp.vec3, device=device
            )
            self.rigid_bodies.rotation = wp.from_numpy(
                rb_backup["rotation"], dtype=wp.quat, device=device
            )
            self.rigid_bodies.omega = wp.from_numpy(
                rb_backup["omega"], dtype=wp.vec3, device=device
            )
            self.rigid_bodies.force = wp.from_numpy(
                rb_backup["force"], dtype=wp.vec3, device=device
            )
            self.rigid_bodies.torque = wp.from_numpy(
                rb_backup["torque"], dtype=wp.vec3, device=device
            )

        self.finalize_mu_lam_bulk(device=device)

        wp.launch(
            kernel=get_float_array_product,
            dim=self.n_particles,
            inputs=[
                self.mpm_state.particle_density,
                self.mpm_state.particle_vol,
                self.mpm_state.particle_mass,
            ],
            device=device,
        )

        wp.launch(
            kernel=reset_phase,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.mpm_model],
            device=device,
        )

    def _allocate_warp_memory(self, n_particles):
        device = self.device
        self.mpm_model.n_particles = n_particles
        self.mpm_model.E = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.nu = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.mu = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.lam = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.bulk = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.yield_stress = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.thermal_conductivity = wp.zeros(
            shape=n_particles, dtype=float, device=device
        )
        self.mpm_model.specific_heat = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.latent_heat = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.latent_heat_boiling = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.m_theta = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_model.b_theta = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state = MPMStateStruct()
        self.mpm_model.material = wp.zeros(shape=n_particles, dtype=int, device=device)
        self.mpm_state.particle_x = wp.empty(shape=n_particles, dtype=wp.vec3, device=device)
        self.mpm_state.particle_v = wp.zeros(shape=n_particles, dtype=wp.vec3, device=device)
        self.mpm_state.particle_normal = wp.zeros(shape=n_particles, dtype=wp.vec3, device=device)
        self.mpm_state.particle_theta = wp.zeros(shape=n_particles, dtype=float, device=device)
        wp.launch(
            kernel=set_vec3_to_zero,
            dim=self.n_particles,
            inputs=[self.mpm_state.particle_v],
            device=device,
        )

        self.mpm_state.particle_F = wp.zeros(shape=n_particles, dtype=wp.mat33, device=device)
        self.mpm_state.particle_R = wp.zeros(shape=n_particles, dtype=wp.mat33, device=device)
        self.mpm_state.particle_init_cov = wp.zeros(
            shape=n_particles * 6, dtype=float, device=device
        )
        self.mpm_state.particle_cov = wp.zeros(shape=n_particles * 6, dtype=float, device=device)
        self.mpm_state.particle_F_trial = wp.zeros(shape=n_particles, dtype=wp.mat33, device=device)
        wp.launch(
            kernel=set_mat33_to_identity,
            dim=self.n_particles,
            inputs=[self.mpm_state.particle_F_trial],
            device=device,
        )
        self.mpm_state.particle_stress = wp.zeros(shape=n_particles, dtype=wp.mat33, device=device)
        self.mpm_state.particle_vol = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_mass = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_density = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_C = wp.zeros(shape=n_particles, dtype=wp.mat33, device=device)
        self.mpm_state.particle_Jp = wp.ones(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_selection = wp.zeros(shape=n_particles, dtype=int, device=device)
        self.mpm_state.particle_U = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_Ub = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_wmax = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_phase = wp.zeros(shape=n_particles, dtype=int, device=device)
        self.mpm_state.particle_bc = wp.zeros(shape=n_particles, dtype=int, device=device)
        self.mpm_state.particle_deltat = wp.zeros(shape=n_particles, dtype=float, device=device)
        self.mpm_state.particle_color_gradient = wp.zeros(
            shape=n_particles, dtype=wp.vec3, device=device
        )
        self.mpm_state.particle_theta_gradient = wp.zeros(
            shape=n_particles, dtype=wp.vec3, device=device
        )

        self.mpm_state.grid_m = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_chi = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_air = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=int, device=device
        )
        self.mpm_state.grid_surface = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=int, device=device
        )

        self.mpm_state.cell_mask = wp.zeros(
            shape=(self.n_grid - 1, self.n_grid - 1, self.n_grid - 1), dtype=int, device=device
        )
        self.mpm_state.grid_v_in = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=wp.vec3, device=device
        )
        self.mpm_state.grid_v_out = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=wp.vec3, device=device
        )
        self.mpm_state.grid_thermal_mass = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_theta = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_d_theta = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_theta_next = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_theta_sum = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_dirichlet_mask = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=int, device=device
        )
        self.mpm_state.cg_KX = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_occ = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_fluid_w = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.cell_occ = wp.zeros(
            shape=(self.n_grid - 1, self.n_grid - 1, self.n_grid - 1), dtype=float, device=device
        )
        self.mpm_state.grid_color = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_color_gradient = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=wp.vec3, device=device
        )
        self.mpm_state.grid_f = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=wp.vec3, device=device
        )
        self.mpm_state.grid_mesh_bc = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=int, device=device
        )

        self.mpm_state.grid_rigid_mass = wp.zeros(
            shape=(self.n_grid, self.n_grid, self.n_grid), dtype=float, device=device
        )
        self.mpm_state.grid_rigid_id = wp.full(
            shape=(self.n_grid, self.n_grid, self.n_grid), value=-1, dtype=int, device=device
        )
        self.mpm_state.rigid_body_id = wp.full(
            shape=n_particles, value=-1, dtype=wp.int32, device=device
        )
        self.mpm_state.particle_x_local = wp.zeros(shape=n_particles, dtype=wp.vec3, device=device)

        # rigid bodies
        max_bodies = self.max_rigid_bodies
        self.rigid_bodies = RigidBodyStruct()
        self.rigid_bodies.n_bodies = 0
        self.rigid_bodies.mass = wp.zeros(max_bodies, dtype=float, device=device)
        self.rigid_bodies.inertia = wp.zeros(max_bodies, dtype=wp.mat33, device=device)
        self.rigid_bodies.inertia_inv = wp.zeros(max_bodies, dtype=wp.mat33, device=device)
        self.rigid_bodies.position = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.velocity = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.rotation = wp.zeros(max_bodies, dtype=wp.quat, device=device)
        self.rigid_bodies.omega = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.force = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.torque = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.temp_moment = wp.zeros(max_bodies, dtype=wp.vec3, device=device)
        self.rigid_bodies.temp_mass = wp.zeros(max_bodies, dtype=float, device=device)

    def load_from_sampling(self, sampling_h5, material_properties):
        """Queue particles from an HDF5 sampling file with x stored as (3, N)."""
        import h5py

        with h5py.File(sampling_h5, "r") as f:
            self.add_object(f["x"][()].T, f["particle_volume"][()].reshape(-1), material_properties)

    def load_initial_data_from_torch(
        self,
        tensor_x,
        tensor_volume,
        material_properties,
        tensor_cov=None,
        n_grid=None,
        grid_lim=None,
        device=None,
    ):
        if device is None:
            device = self.device

        self.n_grid = self.n_grid if n_grid is None else n_grid
        self.grid_lim = self.mpm_model.grid_lim if grid_lim is None else grid_lim
        self.device = device
        self.mpm_model.n_grid = self.n_grid
        self.mpm_model.grid_dim_x = self.n_grid
        self.mpm_model.grid_dim_y = self.n_grid
        self.mpm_model.grid_dim_z = self.n_grid
        self.mpm_model.grid_lim = self.grid_lim
        (self.mpm_model.dx, self.mpm_model.inv_dx) = (
            self.grid_lim / self.n_grid,
            float(self.n_grid / self.grid_lim),
        )

        self.add_object(tensor_x, tensor_volume, material_properties, cov=tensor_cov)

    def set_parameters(self, device=None, **kwargs):
        if device is None:
            device = self.device
        self.set_parameters_dict(kwargs, device)

    def set_parameters_dict(self, kwargs, device=None):
        if device is None:
            device = self.device

        if "hardening" in kwargs:
            self.mpm_model.hardening = kwargs["hardening"]
        if "xi" in kwargs:
            self.mpm_model.xi = kwargs["xi"]
        if "friction_angle" in kwargs:
            self.mpm_model.friction_angle = kwargs["friction_angle"]
            sin_phi = wp.sin(self.mpm_model.friction_angle / 180.0 * 3.14159265)
            self.mpm_model.alpha = wp.sqrt(2.0 / 3.0) * 2.0 * sin_phi / (3.0 - sin_phi)
        if "g" in kwargs:
            self.mpm_model.gravitational_accelaration = wp.vec3(
                kwargs["g"][0], kwargs["g"][1], kwargs["g"][2]
            )
        if "rpic_damping" in kwargs:
            self.mpm_model.rpic_damping = kwargs["rpic_damping"]
        if "plastic_viscosity" in kwargs:
            self.mpm_model.plastic_viscosity = kwargs["plastic_viscosity"]
        if "softening" in kwargs:
            self.mpm_model.softening = kwargs["softening"]
        if "grid_v_damping_scale" in kwargs:
            self.mpm_model.grid_v_damping_scale = kwargs["grid_v_damping_scale"]

        if any(
            k in kwargs
            for k in [
                "material",
                "E",
                "nu",
                "density",
                "yield_stress",
                "bulk_modulus",
                "additional_material_params",
            ]
        ):
            logging.getLogger(__name__).info(
                "set_parameters_dict() no longer sets material properties."
            )
            logging.getLogger(__name__).info(
                "Pass per-object properties through add_object(material_properties=...)."
            )

    def finalize_mu_lam_bulk(self, device=None):
        if device is None:
            device = self.device
        wp.launch(
            kernel=compute_mu_lam_from_E_nu,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.mpm_model],
            device=device,
        )
        wp.launch(
            kernel=compute_bulk,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.mpm_model],
            device=device,
        )

    def build_mesh_bc_from_sdf(
        self,
        vol: wp.uint64,
        thickness: float,
        # out_mask: wp.array3d(dtype=int),  # 0 or 1
        device=None,
    ):
        if device is None:
            device = self.device
        grid_size = (
            self.mpm_model.grid_dim_x,
            self.mpm_model.grid_dim_y,
            self.mpm_model.grid_dim_z,
        )
        wp.launch(
            kernel=bc_mesh,
            dim=(grid_size),
            inputs=[self.mpm_model, self.mpm_state, vol, thickness],
            device=device,
        )

    def p2g2p(self, step, dt, device=None):
        """Compatibility shortcut for a single coupled substep."""
        self.advance_by_dt_heat(dt, dt, alpha=0.4, beta=50.0, device=device)

    def reset_densities_and_update_masses(self, all_particle_densities, device=None):
        if device is None:
            device = self.device
        all_particle_densities = all_particle_densities.clone().detach()
        self.mpm_state.particle_density = torch2warp_float(all_particle_densities, dvc=device)
        wp.launch(
            kernel=get_float_array_product,
            dim=self.n_particles,
            inputs=[
                self.mpm_state.particle_density,
                self.mpm_state.particle_vol,
                self.mpm_state.particle_mass,
            ],
            device=device,
        )

    def import_particle_x_from_torch(self, tensor_x, clone=True, device=None):
        if device is None:
            device = self.device
        if tensor_x is not None:
            if clone:
                tensor_x = tensor_x.clone().detach()
            self.mpm_state.particle_x = torch2warp_vec3(tensor_x, dvc=device)

    def import_particle_theta_from_torch(self, tensor_theta, clone=True, device=None):
        if device is None:
            device = self.device
        if tensor_theta is not None:
            if clone:
                tensor_theta = tensor_theta.clone().detach()
            self.mpm_state.particle_theta = torch2warp_float(tensor_theta, dvc=device)

    def import_particle_v_from_torch(self, tensor_v, clone=True, device=None):
        if device is None:
            device = self.device
        if tensor_v is not None:
            if clone:
                tensor_v = tensor_v.clone().detach()
            self.mpm_state.particle_v = torch2warp_vec3(tensor_v, dvc=device)

    def import_particle_F_from_torch(self, tensor_F, clone=True, device=None):
        if device is None:
            device = self.device
        if tensor_F is not None:
            if clone:
                tensor_F = tensor_F.clone().detach()
            tensor_F = torch.reshape(tensor_F, (-1, 3, 3))  # arranged by rowmajor
            self.mpm_state.particle_F = torch2warp_mat33(tensor_F, dvc=device)

    def import_particle_C_from_torch(self, tensor_C, clone=True, device=None):
        if device is None:
            device = self.device
        if tensor_C is not None:
            if clone:
                tensor_C = tensor_C.clone().detach()
            tensor_C = torch.reshape(tensor_C, (-1, 3, 3))  # arranged by rowmajor
            self.mpm_state.particle_C = torch2warp_mat33(tensor_C, dvc=device)

    def export_particle_x_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_x)

    def export_particle_vol_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_vol)

    def export_particle_v_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_v)

    def export_grid_air_to_torch(self):
        return wp.to_torch(self.mpm_state.grid_air)

    def export_grid_surface_to_torch(self):
        return wp.to_torch(self.mpm_state.grid_surface)

    def export_cell_mask_to_torch(self):
        return wp.to_torch(self.mpm_state.cell_mask)

    def export_grid_face_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_v)

    def export_particle_F_to_torch(self):
        F_tensor = wp.to_torch(self.mpm_state.particle_F)
        F_tensor = F_tensor.reshape(-1, 9)
        return F_tensor

    def export_particle_R_to_torch(self, device=None):
        if device is None:
            device = self.device
        with self._timer("compute_R_from_F"):
            wp.launch(
                kernel=compute_R_from_F,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model],
                device=device,
            )

        R_tensor = wp.to_torch(self.mpm_state.particle_R)
        R_tensor = R_tensor.reshape(-1, 9)
        return R_tensor

    def export_particle_C_to_torch(self):
        C_tensor = wp.to_torch(self.mpm_state.particle_C)
        C_tensor = C_tensor.reshape(-1, 9)
        return C_tensor

    def export_particle_cov_to_torch(self, device=None):
        if device is None:
            device = self.device
        if not self.mpm_model.update_cov_with_F:
            with self._timer("compute_cov_from_F"):
                wp.launch(
                    kernel=compute_cov_from_F,
                    dim=self.n_particles,
                    inputs=[self.mpm_state, self.mpm_model],
                    device=device,
                )

        cov = wp.to_torch(self.mpm_state.particle_cov)
        return cov

    def _timer(self, name):
        return wp.ScopedTimer(
            name, active=self.profile_kernels, synchronize=True, print=False, dict=self.time_profile
        )

    def print_time_profile(self):
        logging.getLogger(__name__).info("MPM Time profile:")
        for key, value in self.time_profile.items():
            logging.getLogger(__name__).info("%s %s", key, sum(value))

    def add_surface_collider_pan(
        self,
        point,
        normal,
        surface="sticky",
        friction=0.0,
        start_time=0.0,
        end_time=0.0,
        radius=None,
        band=None,
    ):
        point = list(point)
        # Normalize normal
        normal_scale = 1.0 / wp.sqrt(float(sum(x**2 for x in normal)))
        normal = list(normal_scale * x for x in normal)

        collider_param = Dirichlet_collider()
        collider_param.start_time = start_time
        collider_param.end_time = end_time

        collider_param.point = wp.vec3(point[0], point[1], point[2])
        collider_param.normal = wp.vec3(normal[0], normal[1], normal[2])

        if surface == "sticky" and friction != 0:
            raise ValueError("friction must be 0 on sticky surfaces.")
        if surface == "sticky":
            collider_param.surface_type = 0
        elif surface == "slip":
            collider_param.surface_type = 1
        elif surface == "cut":
            collider_param.surface_type = 11
        else:
            collider_param.surface_type = 2
        collider_param.friction = friction

        if radius is None:
            collider_param.has_radius = 0
            collider_param.radius = 0.0
        else:
            collider_param.has_radius = 1
            collider_param.radius = float(radius)

        collider_param.band = 0.0 if band is None else float(band)

        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            grid_x, grid_y, grid_z = wp.tid()
            if time >= param.start_time:
                offset = wp.vec3(
                    float(grid_x) * model.dx - param.point[0],
                    float(grid_y) * model.dx - param.point[1],
                    float(grid_z) * model.dx - param.point[2],
                )
                n = wp.vec3(param.normal[0], param.normal[1], param.normal[2])
                dotproduct = wp.dot(offset, n)

                tangential = offset - dotproduct * n
                r = wp.length(tangential)
                in_disk = r >= param.radius

                in_region = in_disk

                if in_region:
                    if param.surface_type == 0:
                        state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)

                    elif param.surface_type == 11:
                        if float(grid_z) * model.dx < 0.4 or float(grid_z) * model.dx > 0.53:
                            state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
                        else:
                            v_in = state.grid_v_out[grid_x, grid_y, grid_z]
                            state.grid_v_out[grid_x, grid_y, grid_z] = (
                                wp.vec3(v_in[0], 0.0, v_in[2]) * 0.3
                            )

                    else:
                        v = state.grid_v_out[grid_x, grid_y, grid_z]
                        normal_component = wp.dot(v, n)

                        if param.surface_type == 1:
                            v = v - normal_component * n
                        else:
                            v = v - wp.min(normal_component, 0.0) * n

                        if normal_component < 0.0 and wp.length(v) > 1e-20:
                            v = wp.max(
                                0.0, wp.length(v) + normal_component * param.friction
                            ) * wp.normalize(v)

                        state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)

        self.grid_postprocess.append(collide)
        self.modify_bc.append(None)

    # Shallow dish: height field z = z0 + a*x' + b*y' + cxx*x'^2 + cyy*y'^2 + cxy*x'*y'
    # (x', y' relative to `center`). Evaluated analytically at the grid nodes, so tilts and
    # curvatures far below one cell still steer the melt. Liquid can be given its own wall
    # friction (a liquid film has no static friction).
    def add_dish_collider(
        self,
        center,
        coeffs,
        friction=0.0,
        friction_fluid=-1.0,
        start_time=0.0,
        end_time=1e9,
        film_h=0.0,
        film_rho=1000.0,
    ):
        """Measured support surface h(x, y) = z0 + a x + b y + cxx x^2 + cyy y^2 + cxy x y around
        `center`. Liquid sees `friction_fluid`; with film_h > 0 a liquid film thinner than film_h
        cells does not slide (contact-line pinning, an inverse parameter of the kitty scene)."""
        collider_param = Dirichlet_collider()
        collider_param.start_time = start_time
        collider_param.end_time = end_time
        collider_param.point = wp.vec3(center[0], center[1], center[2])
        collider_param.normal = wp.vec3(coeffs[0], coeffs[1], 0.0)  # a, b
        collider_param.direction = wp.vec3(coeffs[2], coeffs[3], coeffs[4])  # cxx, cyy, cxy
        collider_param.surface_type = 2
        collider_param.friction = friction
        collider_param.friction_fluid = friction if friction_fluid < 0.0 else friction_fluid
        collider_param.film_h = film_h
        collider_param.film_rho = film_rho
        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            gx, gy, gz = wp.tid()
            if time < param.start_time or time >= param.end_time:
                return
            x = float(gx) * model.dx - param.point[0]
            y = float(gy) * model.dx - param.point[1]
            a = param.normal[0]
            b = param.normal[1]
            cxx = param.direction[0]
            cyy = param.direction[1]
            cxy = param.direction[2]
            h = param.point[2] + a * x + b * y + cxx * x * x + cyy * y * y + cxy * x * y
            if float(gz) * model.dx > h:
                return
            n = wp.normalize(
                wp.vec3(-(a + 2.0 * cxx * x + cxy * y), -(b + 2.0 * cyy * y + cxy * x), 1.0)
            )
            v = state.grid_v_out[gx, gy, gz]
            vn = wp.dot(v, n)
            occ = state.grid_occ[gx, gy, gz]
            fl = float(0.0)
            if occ > 1.0e-8:
                fl = wp.clamp(state.grid_fluid_w[gx, gy, gz] / occ, 0.0, 1.0)
            if param.film_h > 0.0 and fl > 0.5:
                # contact-line pinning: a liquid film thinner than film_h cells does not slide
                gs = int(h * model.inv_dx)
                col = float(0.0)
                for k in range(-3, 9):
                    iz = gs + k
                    if iz >= 0 and iz < model.n_grid:
                        o = state.grid_occ[gx, gy, iz]
                        if o > 1.0e-8:
                            col += state.grid_m[gx, gy, iz] * wp.clamp(
                                state.grid_fluid_w[gx, gy, iz] / o, 0.0, 1.0
                            )
                hf = col * model.inv_dx * model.inv_dx * model.inv_dx / param.film_rho
                pin = wp.clamp((param.film_h - hf) / (0.3 * param.film_h), 0.0, 1.0)
                if pin > 0.0:
                    v = v - (v - wp.dot(v, n) * n) * pin
                    state.grid_v_out[gx, gy, gz] = v
            if vn >= 0.0:
                return
            vt = v - vn * n
            mu = param.friction + (param.friction_fluid - param.friction) * fl
            vt_len = wp.length(vt)
            if vt_len > 1.0e-12 and mu > 0.0:
                vt = vt * (wp.max(0.0, vt_len + vn * mu) / vt_len)
            state.grid_v_out[gx, gy, gz] = vt

        self.grid_postprocess.append(collide)
        self.modify_bc.append(None)

    # a surface specified by a point and the normal vector
    def add_surface_collider(
        self,
        point,
        normal,
        surface="sticky",
        friction=0.0,
        start_time=0.0,
        end_time=0.0,
    ):
        point = list(point)
        # Normalize normal
        normal_scale = 1.0 / wp.sqrt(float(sum(x**2 for x in normal)))
        normal = list(normal_scale * x for x in normal)

        collider_param = Dirichlet_collider()
        collider_param.start_time = start_time
        collider_param.end_time = end_time

        collider_param.point = wp.vec3(point[0], point[1], point[2])
        collider_param.normal = wp.vec3(normal[0], normal[1], normal[2])

        if surface == "sticky" and friction != 0:
            raise ValueError("friction must be 0 on sticky surfaces.")
        if surface == "sticky":
            collider_param.surface_type = 0
        elif surface == "slip":
            collider_param.surface_type = 1
        elif surface == "cut":
            collider_param.surface_type = 11
        else:
            collider_param.surface_type = 2
        # frictional
        collider_param.friction = friction

        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            grid_x, grid_y, grid_z = wp.tid()
            if time >= param.start_time:
                offset = wp.vec3(
                    float(grid_x) * model.dx - param.point[0],
                    float(grid_y) * model.dx - param.point[1],
                    float(grid_z) * model.dx - param.point[2],
                )
                n = wp.vec3(param.normal[0], param.normal[1], param.normal[2])
                dotproduct = wp.dot(offset, n)

                if dotproduct < 0.0:
                    if param.surface_type == 0:
                        state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
                    elif param.surface_type == 11:
                        if float(grid_z) * model.dx < 0.4 or float(grid_z) * model.dx > 0.53:
                            state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)
                        else:
                            v_in = state.grid_v_out[grid_x, grid_y, grid_z]
                            state.grid_v_out[grid_x, grid_y, grid_z] = (
                                wp.vec3(v_in[0], 0.0, v_in[2]) * 0.3
                            )
                    else:
                        v = state.grid_v_out[grid_x, grid_y, grid_z]
                        normal_component = wp.dot(v, n)
                        if param.surface_type == 1:
                            v = v - normal_component * n  # Project out all normal component
                        else:
                            v = (
                                v - wp.min(normal_component, 0.0) * n
                            )  # Project out only inward normal component
                        if normal_component < 0.0 and wp.length(v) > 1e-20:
                            v = wp.max(
                                0.0, wp.length(v) + normal_component * param.friction
                            ) * wp.normalize(v)  # apply friction here

                        state.grid_v_out[grid_x, grid_y, grid_z] = v

        self.grid_postprocess.append(collide)
        self.modify_bc.append(None)

    def add_sdf_collider(
        self,
        volume: wp.Volume,
        margin: float = 0.0,
        surface="sticky",
        friction: float = 0.0,
        thickness: float = 1e9,
        start_time: float = 0.0,
        end_time: float = 1e9,
        friction_fluid: float = -1.0,
        drag_fluid: float = 0.0,
    ):
        collider_param = Dirichlet_collider()
        collider_param.drag_fluid = drag_fluid

        collider_param.start_time = start_time
        collider_param.end_time = end_time

        collider_param.point = wp.vec3(0.0, 0.0, 0.0)
        collider_param.normal = wp.vec3(0.0, 1.0, 0.0)

        if surface == "sticky" and friction != 0.0:
            raise ValueError("friction must be 0 on sticky surfaces.")

        if surface == "sticky":
            collider_param.surface_type = 0
        elif surface == "slip":
            collider_param.surface_type = 1
        elif surface == "cut":
            collider_param.surface_type = 11
        else:
            collider_param.surface_type = 2

        collider_param.friction = friction
        # liquid has no static friction on a wall: let it slip (default: same as solids)
        collider_param.friction_fluid = friction if friction_fluid < 0.0 else friction_fluid
        collider_param.thickness = thickness

        collider_param.use_sdf = 1
        collider_param.volume = volume.id
        collider_param.margin = margin

        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            gx, gy, gz = wp.tid()

            if time < param.start_time or time > param.end_time:
                return

            m = state.grid_m[gx, gy, gz]
            if m <= 1.0e-10:
                return

            x = wp.vec3(
                (float(gx) + 0.5) * model.dx,
                (float(gy) + 0.5) * model.dx,
                (float(gz) + 0.5) * model.dx,
            )

            # SDF volume
            vol = param.volume
            q = wp.volume_world_to_index(vol, x)

            n = wp.vec3()
            d = wp.volume_sample_grad_f(vol, q, wp.Volume.LINEAR, n)

            if wp.abs(d) > param.thickness:
                return

            if d >= param.margin:
                return

            nlen = wp.length(n)
            if nlen < 1.0e-6:
                return
            n = n / nlen

            v = state.grid_v_out[gx, gy, gz]

            if param.surface_type == 0:
                state.grid_v_out[gx, gy, gz] = wp.vec3(0.0, 0.0, 0.0)
                return

            vn0 = wp.dot(v, n)
            vt = v - vn0 * n

            if param.surface_type == 1:
                vn = vn0
                if vn < 0.0:
                    vn = 0.0
                state.grid_v_out[gx, gy, gz] = vt + vn * n
                return

            if param.surface_type == 11:
                vn = vn0
                if vn < 0.0:
                    vn = 0.0
                state.grid_v_out[gx, gy, gz] = vt + vn * n
                return

            vn = vn0

            if vn < 0.0:
                normal_impulse = -vn  # >0

                vt_len = wp.length(vt)
                mu = param.friction
                occ = state.grid_occ[gx, gy, gz]
                if occ > 1.0e-8:
                    fl = wp.clamp(state.grid_fluid_w[gx, gy, gz] / occ, 0.0, 1.0)
                    mu = param.friction + (param.friction_fluid - param.friction) * fl
                if vt_len > 1.0e-6 and mu > 0.0:
                    max_friction = mu * normal_impulse
                    vt_new_len = wp.max(0.0, vt_len - max_friction)
                    vt = vt * (vt_new_len / vt_len)

                vn = 0.0

            if param.drag_fluid > 0.0:
                # thin-film drag: a water film on a wall is slowed by viscous shear, a force
                # proportional to its speed (no static friction, so it never sticks, but it
                # creeps to a terminal speed g sin(slope) / drag instead of accelerating freely)
                occ_d = state.grid_occ[gx, gy, gz]
                if occ_d > 1.0e-8:
                    fl_d = wp.clamp(state.grid_fluid_w[gx, gy, gz] / occ_d, 0.0, 1.0)
                    vt = vt / (1.0 + param.drag_fluid * fl_d * dt)

            state.grid_v_out[gx, gy, gz] = vt + vn * n

        self.grid_postprocess.append(collide)
        self.modify_bc.append(None)

    # a cubiod is a rectangular cube'
    # centered at `point`
    # dimension is x: point[0]±size[0]

    # all grid nodes lie within the cubiod will have their speed set to velocity

    # set the speed to zero to fix BC
    def set_velocity_on_cuboid(
        self,
        point,
        size,
        velocity,
        start_time=0.0,
        end_time=999.0,
        reset=0,
    ):
        point = list(point)

        collider_param = Dirichlet_collider()
        collider_param.start_time = start_time
        collider_param.end_time = end_time
        collider_param.point = wp.vec3(point[0], point[1], point[2])
        collider_param.size = size
        collider_param.velocity = wp.vec3(velocity[0], velocity[1], velocity[2])

        collider_param.reset = reset
        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            grid_x, grid_y, grid_z = wp.tid()
            if time >= param.start_time and time < param.end_time:
                offset = wp.vec3(
                    float(grid_x) * model.dx - param.point[0],
                    float(grid_y) * model.dx - param.point[1],
                    float(grid_z) * model.dx - param.point[2],
                )
                if (
                    wp.abs(offset[0]) < param.size[0]
                    and wp.abs(offset[1]) < param.size[1]
                    and wp.abs(offset[2]) < param.size[2]
                ):
                    state.grid_v_out[grid_x, grid_y, grid_z] = param.velocity
            elif param.reset == 1:
                if time < param.end_time + 15.0 * dt:
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(0.0, 0.0, 0.0)

        def modify(time, dt, param: Dirichlet_collider):
            if time >= param.start_time and time < param.end_time:
                param.point = wp.vec3(
                    param.point[0] + dt * param.velocity[0],
                    param.point[1] + dt * param.velocity[1],
                    param.point[2] + dt * param.velocity[2],
                )  # param.point + dt * param.velocity

        self.grid_postprocess.append(collide)
        self.modify_bc.append(modify)

    def set_theta_on_bottom(
        self,
        theta_value: float,
        bottom_value: int,
        bottom_coeff: float,
        start_time: float = 0.0,
        end_time: float = 0.0,
    ):
        if self.time >= start_time:
            self.mpm_model.T_bottom = theta_value
            self.mpm_model.Grid_bottom = bottom_value
            self.mpm_model.bottom_coeff = bottom_coeff

    def set_theta_on_bottom_dirichlet(
        self,
        theta_value: float,
        layer_height_idx: int,
        start_time: float = 0.0,
        end_time: float = 0.0,
    ):
        bc_param = ThetaDirichlet()
        bc_param.start_time = start_time
        bc_param.end_time = end_time
        bc_param.theta = theta_value
        bc_param.height_idx = layer_height_idx

        self.dirichlet_params.append(bc_param)

        @wp.kernel
        def apply_theta_bc_bottom(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: ThetaDirichlet,
        ):
            grid_x, grid_y, grid_z = wp.tid()

            active = 0
            if param.end_time != 0.0:
                if (time >= param.start_time) and (time < param.end_time):
                    active = 1
            else:
                if time >= param.start_time:
                    active = 1

            if active == 1:
                if grid_z < param.height:
                    state.grid_theta[grid_x, grid_y, grid_z] = param.theta
                    state.grid_theta_next[grid_x, grid_y, grid_z] = param.theta
                    state.grid_dirichlet_mask[grid_x, grid_y, grid_z] = 1

        self.heat_grid_postprocess_dirichlet.append(apply_theta_bc_bottom)

    def set_theta_of_air(self, theta_value: float, start_time: float = 0.0, end_time: float = 0.0):
        bc_param = ThetaDirichlet()
        bc_param.start_time = start_time
        bc_param.end_time = end_time
        bc_param.theta = theta_value
        self.dirichlet_params.append(bc_param)

        @wp.kernel
        def apply_theta_air(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: ThetaDirichlet,
        ):
            grid_x, grid_y, grid_z = wp.tid()

            if param.end_time != 0.0:
                if (time >= param.start_time) and (time < param.end_time):
                    if state.grid_surface[grid_x, grid_y, grid_z] == 1:
                        state.grid_theta[grid_x, grid_y, grid_z] = param.theta
                        state.grid_theta_next[grid_x, grid_y, grid_z] = param.theta
            else:
                if time >= param.start_time:
                    if state.grid_surface[grid_x, grid_y, grid_z] == 1:
                        state.grid_theta[grid_x, grid_y, grid_z] = param.theta
                        state.grid_theta_next[grid_x, grid_y, grid_z] = param.theta

        self.heat_grid_postprocess_dirichlet.append(apply_theta_air)

    def set_flux_on_bottom(self, flux_value: float, start_time: float = 0.0, end_time: float = 0.0):
        bc_param = ThetaNeumann()
        bc_param.start_time = start_time
        bc_param.end_time = end_time
        bc_param.flux = flux_value
        self.neumann_params.append(bc_param)

        @wp.kernel
        def apply_flux_bc(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: ThetaNeumann,
        ):
            grid_x, grid_y, grid_z = wp.tid()

            mass_cp = state.grid_thermal_mass[grid_x, grid_y, grid_z]

            cell_area = model.dx * model.dx

            if mass_cp > 1.0e-10:
                flux_to_apply = 0.0

                if param.end_time != 0.0:
                    if (time >= param.start_time) and (time < param.end_time):
                        if grid_z < 13:
                            flux_to_apply = param.flux
                else:
                    if time >= param.start_time:
                        if grid_z < 105:
                            flux_to_apply = param.flux * 1.0 / wp.sqrt(time)

                if flux_to_apply != 0.0:
                    heat_power = flux_to_apply * cell_area

                    heat_energy = heat_power * dt

                    temp_change = heat_energy / mass_cp

                    state.grid_theta_next[grid_x, grid_y, grid_z] += temp_change

        self.heat_grid_postprocess_neumann.append(apply_flux_bc)

    def set_theta_of_radiation(
        self,
        theta_value: float,
        pos: wp.vec3,
        eps_rad: float = 1.0,
        start_time: float = 0.0,
        end_time: float = 0.0,
    ):
        bc = ThetaRadiation()
        bc.start_time = start_time
        bc.end_time = end_time
        bc.theta = theta_value
        bc.pos = pos
        bc.eps_rad = eps_rad
        self.radiation_params.append(bc)

        @wp.kernel
        def apply_particle_radiation(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: ThetaRadiation,
            n: int,  # = self.n_grid
        ):
            p = wp.tid()

            if param.end_time != 0.0:
                if not ((time >= param.start_time) and (time < param.end_time)):
                    return
            else:
                if not (time >= param.start_time):
                    return

            if state.particle_bc[p] == 0:
                return

            x_p = state.particle_x[p]
            dvec = x_p - param.pos
            r2 = wp.dot(dvec, dvec)
            if r2 <= 1.0e-18:
                return
            r = wp.sqrt(r2)

            MAX_STEPS = 512
            steps_f = wp.min(float(MAX_STEPS), wp.max(1.0, r * model.inv_dx * 2.0))
            Xg_dst = x_p * model.inv_dx
            ci = int(wp.clamp(int(wp.floor(Xg_dst[0])), 0, n - 2))
            cj = int(wp.clamp(int(wp.floor(Xg_dst[1])), 0, n - 2))
            ck = int(wp.clamp(int(wp.floor(Xg_dst[2])), 0, n - 2))

            occluded = int(0)
            for s in range(int(steps_f)):
                t = (float(s) + 0.5) / steps_f
                xs = param.pos + dvec * t
                Xg = xs * model.inv_dx
                i = int(wp.clamp(int(wp.floor(Xg[0])), 0, n - 2))
                j = int(wp.clamp(int(wp.floor(Xg[1])), 0, n - 2))
                k = int(wp.clamp(int(wp.floor(Xg[2])), 0, n - 2))
                if not (i == ci and j == cj and k == ck):
                    if state.grid_m[i, j, k] > 5e-4:
                        occluded = 1
                        break

            if occluded == 1:
                return

            grid_pos = state.particle_x[p] * model.inv_dx
            base_pos_x = wp.int(grid_pos[0] - 0.5)
            base_pos_y = wp.int(grid_pos[1] - 0.5)
            base_pos_z = wp.int(grid_pos[2] - 0.5)
            fx = grid_pos - wp.vec3(
                wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
            )
            wa = wp.vec3(1.5) - fx
            wb = fx - wp.vec3(1.0)
            wc = fx - wp.vec3(0.5)
            w = wp.mat33(
                wp.cw_mul(wa, wa) * 0.5,
                wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
                wp.cw_mul(wc, wc) * 0.5,
            )

            s_dir = (param.pos - x_p) / r
            n_p = state.particle_normal[p]

            ln2 = n_p[0] * n_p[0] + n_p[1] * n_p[1] + n_p[2] * n_p[2]
            cos_term = wp.float32(1.0)
            if ln2 > 1.0e-16:
                cos_raw = n_p[0] * s_dir[0] + n_p[1] * s_dir[1] + n_p[2] * s_dir[2]
                cos_term = wp.max(wp.float32(0.0), wp.float32(cos_raw))

            eps_rad = param.eps_rad
            T_src = param.theta
            Ap = wp.pow(wp.max(state.particle_vol[p], 0.0), 2.0 / 3.0)
            atten = 1.0 / (4.0 * 3.141592653589793 * r2)  # 1/(4πr^2)
            q_area = (
                eps_rad
                * SB_SIGMA
                * (wp.pow(T_src, 4.0) - wp.pow(state.particle_theta[p], 4.0))
                * atten
                * cos_term
            )
            Qdot_p = q_area * Ap * dt

            for i in range(0, 3):
                for j in range(0, 3):
                    for k in range(0, 3):
                        ix = base_pos_x + i
                        iy = base_pos_y + j
                        iz = base_pos_z + k
                        weight = w[0, i] * w[1, j] * w[2, k]  # tricubic interpolation
                        if state.grid_thermal_mass[ix, iy, iz] > 1.0e-10:
                            wp.atomic_add(
                                state.grid_theta_next,
                                ix,
                                iy,
                                iz,
                                Qdot_p * weight * (1.0 / state.grid_thermal_mass[ix, iy, iz]),
                            )

        self.heat_particle_postprocess_radiation.append(apply_particle_radiation)

    def set_theta_of_radiation_directional(
        self,
        theta_value: float,
        dirs,  # (K, 3) numpy or list, world-space unit dirs
        weights,  # (K,) numpy or list, normalized
        eps_rad: float = 1.0,
        start_time: float = 0.0,
        end_time: float = 0.0,
        device: str = None,
        occ_static=None,  # optional (n-1)^3 numpy occupancy of static scene geometry
        absorb_fluid: float = 1.0,
        absorb_snow: float = 1.0,
        absorb_snow_wet: float = 1.0,
        extinction: float = 0.0,
        conv_coeff: float = 0.0,
    ):
        """Envmap (directional) radiation BC. K importance-sampled directions, each
        contributing `weight_k * cos_term_k * visible_k` to the q_net of surface particles.

            q_net = eps_rad * sigma * (T_src^4 - T_p^4) * sum_k(visible_k * weight_k * cos_term_k)

        K=1 with weights=[1.0] reduces to the existing point-source formula minus the
        1/(4*pi*r^2) attenuation (since envmap sources are at infinity)."""
        if device is None:
            device = self.device

        dirs_np = np.asarray(dirs, dtype=np.float32)
        weights_np = np.asarray(weights, dtype=np.float32)
        assert dirs_np.ndim == 2 and dirs_np.shape[1] == 3, (
            f"dirs must be (K,3); got {dirs_np.shape}"
        )
        assert weights_np.ndim == 1 and weights_np.shape[0] == dirs_np.shape[0], (
            f"weights shape {weights_np.shape} must match dirs[:,0] {dirs_np.shape[0]}"
        )

        bc = ThetaRadiationDirectional()
        bc.start_time = float(start_time)
        bc.end_time = float(end_time)
        bc.theta = float(theta_value)
        bc.eps_rad = float(eps_rad)
        bc.K = int(dirs_np.shape[0])
        bc.dirs = wp.array(dirs_np, dtype=wp.vec3, device=device)
        bc.weights = wp.array(weights_np, dtype=float, device=device)
        # Static occluders (scene geometry that is not made of particles) so that the
        # same shadows the renderer shows also gate the radiative heating.
        if occ_static is not None:
            bc.use_static = 1
            bc.occ_static = wp.array(
                np.ascontiguousarray(occ_static, dtype=np.float32), dtype=float, device=device
            )
        else:
            bc.use_static = 0
            bc.occ_static = wp.zeros(shape=(1, 1, 1), dtype=float, device=device)
        bc.absorb_fluid = float(absorb_fluid)
        bc.absorb_snow = float(absorb_snow)
        bc.absorb_snow_wet = float(absorb_snow_wet)
        bc.extinction = float(extinction)
        bc.conv_coeff = float(conv_coeff)
        self.radiation_directional_params.append(bc)

        @wp.kernel
        def apply_particle_radiation_directional(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: ThetaRadiationDirectional,
            n: int,
        ):
            p = wp.tid()

            if param.end_time != 0.0:
                if not ((time >= param.start_time) and (time < param.end_time)):
                    return
            else:
                if not (time >= param.start_time):
                    return

            if state.particle_selection[p] != 0:
                return

            volumetric = int(0)
            if param.extinction > 0.0:
                volumetric = 1
            if volumetric == 0 and state.particle_bc[p] == 0:
                return

            x_p = state.particle_x[p]
            n_p = state.particle_normal[p]
            ln2 = n_p[0] * n_p[0] + n_p[1] * n_p[1] + n_p[2] * n_p[2]

            grid_pos = x_p * model.inv_dx
            ci = int(wp.clamp(int(wp.floor(grid_pos[0])), 0, n - 2))
            cj = int(wp.clamp(int(wp.floor(grid_pos[1])), 0, n - 2))
            ck0 = int(wp.clamp(int(wp.floor(grid_pos[2])), 0, n - 2))

            base_pos_x = wp.int(grid_pos[0] - 0.5)
            base_pos_y = wp.int(grid_pos[1] - 0.5)
            base_pos_z = wp.int(grid_pos[2] - 0.5)
            fx = grid_pos - wp.vec3(
                wp.float(base_pos_x), wp.float(base_pos_y), wp.float(base_pos_z)
            )
            wa = wp.vec3(1.5) - fx
            wb = fx - wp.vec3(1.0)
            wc = fx - wp.vec3(0.5)
            w = wp.mat33(
                wp.cw_mul(wa, wa) * 0.5,
                wp.vec3(0.0, 0.0, 0.0) - wp.cw_mul(wb, wb) + wp.vec3(0.75),
                wp.cw_mul(wc, wc) * 0.5,
            )

            sum_dir_visible = float(0.0)
            grid_lim = float(n) * model.dx
            half_dx = 0.5 * model.dx
            MAX_STEPS = 512

            for k_idx in range(param.K):
                dir_k = param.dirs[k_idx]
                w_k = param.weights[k_idx]

                # cosine term — only positive dot product with normal counts
                cos_term = wp.float32(1.0)
                if ln2 > 1.0e-16:
                    cos_raw = n_p[0] * dir_k[0] + n_p[1] * dir_k[1] + n_p[2] * dir_k[2]
                    cos_term = wp.max(wp.float32(0.0), wp.float32(cos_raw))

                if volumetric == 1:
                    cos_term = wp.float32(1.0)  # volumetric absorption: no surface projection
                if cos_term <= wp.float32(0.0):
                    continue

                # visibility ray-cast: x_p + t * dir_k, march until exit grid or occluded
                occluded = int(0)
                tau = float(0.0)
                for s in range(MAX_STEPS):
                    t_dist = (wp.float32(s) + 0.5) * half_dx
                    xs = x_p + dir_k * t_dist
                    # exited grid → visible
                    if (
                        xs[0] < 0.0
                        or xs[0] >= grid_lim
                        or xs[1] < 0.0
                        or xs[1] >= grid_lim
                        or xs[2] < 0.0
                        or xs[2] >= grid_lim
                    ):
                        break
                    Xg = xs * model.inv_dx
                    i = int(wp.clamp(int(wp.floor(Xg[0])), 0, n - 2))
                    j = int(wp.clamp(int(wp.floor(Xg[1])), 0, n - 2))
                    kg = int(wp.clamp(int(wp.floor(Xg[2])), 0, n - 2))
                    # skip particle's own cell
                    if not (i == ci and j == cj and kg == ck0):
                        # Use cell_occ (cell occupancy count) as the occluder field.
                        # grid_m max is too small (mass-weighted) for this scene; cell_occ ranges
                        # 0..N_particles-per-cell so a threshold of 0.5 = "this cell has at least
                        # half a particle's worth of body mass = solid."
                        if state.cell_occ[i, j, kg] > 0.5:
                            if volumetric == 1:
                                tau += param.extinction * half_dx
                                if tau > 6.0:
                                    occluded = 1
                                    break
                            else:
                                occluded = 1
                                break
                    if param.use_static == 1:
                        # static geometry also blocks the particle's own cell neighbours,
                        # but give the ray two cells of clearance so the surface a particle
                        # rests on does not shadow it.
                        if t_dist > 2.0 * model.dx and param.occ_static[i, j, kg] > 0.5:
                            occluded = 1
                            break

                if occluded == 0:
                    sum_dir_visible += w_k * cos_term * wp.exp(-tau)

            absorb = float(1.0)
            if model.material[p] == 6:
                absorb = param.absorb_fluid
            if model.material[p] == 4:
                wet = float(0.0)
                if model.latent_heat[p] > 0.0:
                    wet = wp.clamp(state.particle_U[p] / model.latent_heat[p], 0.0, 1.0)
                absorb = param.absorb_snow + (param.absorb_snow_wet - param.absorb_snow) * wet

            T_src = param.theta
            T_p = state.particle_theta[p]
            T_src_4 = wp.pow(T_src, 4.0)
            T_p_4 = wp.pow(T_p, 4.0)
            q_area = (
                param.eps_rad * absorb * SB_SIGMA * (T_src_4 - T_p_4) * sum_dir_visible
            )  # [W/m^2]
            Ap = wp.pow(wp.max(state.particle_vol[p], 0.0), 2.0 / 3.0)  # [m^2]
            if volumetric == 1:
                Ap = param.extinction * wp.max(state.particle_vol[p], 0.0)
            Qdot_p = q_area * Ap * dt  # [W·s] (energy/step)

            if volumetric == 1 and param.conv_coeff > 0.0 and model.T_air > 0.0:
                # sky exposure: optical depth of the particles straight above
                tau_up = float(0.0)
                for s in range(48):
                    zs = x_p[2] + (wp.float32(s) + 0.5) * half_dx
                    if zs >= grid_lim:
                        break
                    kg = int(wp.clamp(int(wp.floor(zs * model.inv_dx)), 0, n - 2))
                    if kg != ck0 and state.cell_occ[ci, cj, kg] > 0.5:
                        tau_up += param.extinction * half_dx
                        if tau_up > 6.0:
                            break
                Ac = Ap
                if model.material[p] == 6 and model.snow_melt_shrink < 1.0:
                    # collapsed meltwater spreads into a film: its exposed area does not
                    # shrink with its volume, so exchange with the air uses the pre-collapse volume
                    Ac = Ap / wp.max(model.snow_melt_shrink, 0.05)
                Qdot_p += param.conv_coeff * Ac * wp.exp(-tau_up) * (model.T_air - T_p) * dt

            for i in range(0, 3):
                for j in range(0, 3):
                    for kg in range(0, 3):
                        ix = base_pos_x + i
                        iy = base_pos_y + j
                        iz = base_pos_z + kg
                        weight_apic = w[0, i] * w[1, j] * w[2, kg]
                        if state.grid_thermal_mass[ix, iy, iz] > 1.0e-10:
                            wp.atomic_add(
                                state.grid_theta_next,
                                ix,
                                iy,
                                iz,
                                Qdot_p * weight_apic * (1.0 / state.grid_thermal_mass[ix, iy, iz]),
                            )

        self.heat_particle_postprocess_radiation_directional.append(
            apply_particle_radiation_directional
        )

    def add_bounding_box(self, start_time=0.0, end_time=999.0):
        collider_param = Dirichlet_collider()
        collider_param.start_time = start_time
        collider_param.end_time = end_time

        self.collider_params.append(collider_param)

        @wp.kernel
        def collide(
            time: float,
            dt: float,
            state: MPMStateStruct,
            model: MPMModelStruct,
            param: Dirichlet_collider,
        ):
            grid_x, grid_y, grid_z = wp.tid()
            padding = 3
            if time >= param.start_time and time < param.end_time:
                if grid_x < padding and state.grid_v_out[grid_x, grid_y, grid_z][0] < 0:
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        0.0,
                        state.grid_v_out[grid_x, grid_y, grid_z][1],
                        state.grid_v_out[grid_x, grid_y, grid_z][2],
                    )
                if (
                    grid_x >= model.grid_dim_x - padding
                    and state.grid_v_out[grid_x, grid_y, grid_z][0] > 0
                ):
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        0.0,
                        state.grid_v_out[grid_x, grid_y, grid_z][1],
                        state.grid_v_out[grid_x, grid_y, grid_z][2],
                    )

                if grid_y < padding and state.grid_v_out[grid_x, grid_y, grid_z][1] < 0:
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        state.grid_v_out[grid_x, grid_y, grid_z][0],
                        0.0,
                        state.grid_v_out[grid_x, grid_y, grid_z][2],
                    )
                if (
                    grid_y >= model.grid_dim_y - padding
                    and state.grid_v_out[grid_x, grid_y, grid_z][1] > 0
                ):
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        state.grid_v_out[grid_x, grid_y, grid_z][0],
                        0.0,
                        state.grid_v_out[grid_x, grid_y, grid_z][2],
                    )

                if grid_z < padding and state.grid_v_out[grid_x, grid_y, grid_z][2] < 0:
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        state.grid_v_out[grid_x, grid_y, grid_z][0],
                        state.grid_v_out[grid_x, grid_y, grid_z][1],
                        0.0,
                    )
                if (
                    grid_z >= model.grid_dim_z - padding
                    and state.grid_v_out[grid_x, grid_y, grid_z][2] > 0
                ):
                    state.grid_v_out[grid_x, grid_y, grid_z] = wp.vec3(
                        state.grid_v_out[grid_x, grid_y, grid_z][0],
                        state.grid_v_out[grid_x, grid_y, grid_z][1],
                        0.0,
                    )

        self.grid_postprocess.append(collide)
        self.modify_bc.append(None)

    # this is applied from start_dt, ends after num_dt p2g2p's
    # particle velocity is changed before p2g at each timestep
    def add_settle_damping(self, rate, end_time, device=None):
        """Damp every particle's velocity at `rate` (1/s) until `end_time`: an elastic body released unstressed under
        gravity settles into its sag instead of ringing (the soft candle bounced on its dish for the whole run)."""
        if device is None:
            device = self.device
        prm = Impulse_modifier()
        prm.start_time = 0.0
        prm.end_time = float(end_time)
        prm.size = wp.vec3(float(rate), 0.0, 0.0)
        prm.mask = wp.zeros(1, dtype=int, device=device)

        @wp.kernel
        def apply_settle_damping(
            time: float, dt: float, state: MPMStateStruct, param: Impulse_modifier
        ):
            p = wp.tid()
            if time >= param.start_time and time < param.end_time:
                state.particle_v[p] = state.particle_v[p] * wp.max(1.0 - param.size[0] * dt, 0.0)

        self.impulse_params.append(prm)
        self.pre_p2g_operations.append(apply_settle_damping)

    def add_liquid_adhesion_cylinder(
        self,
        center,
        radius,
        band,
        accel,
        z_min=-1.0,
        z_max=2.0,
        inner=0.0,
        start_time=0.0,
        end_time=1e9,
        z_corner=-1.0,
        device=None,
    ):
        """Wetting of a vertical cylindrical wall (a candle's side), which the solver has no surface tension for:
        liquid particles (phase 1) between radius - inner and radius + band from the axis through `center`, at
        z_min < z < z_max, are pulled towards the axis at `accel`. Melt running over the rim then flows down the
        wall instead of leaving it as a free curtain; the solid wall itself keeps it out.
        With z_corner > 0 liquid above z_corner (outside the radius) is pulled towards the rim corner (radius,
        z_corner) instead, i.e. down and in: it is guided over the edge rather than held back in the pool."""
        if device is None:
            device = self.device
        prm = Impulse_modifier()
        prm.start_time = float(start_time)
        prm.end_time = float(end_time)
        prm.point = wp.vec3(float(center[0]), float(center[1]), float(z_max))
        prm.normal = wp.vec3(float(inner), float(z_corner), float(z_min))
        prm.size = wp.vec3(float(radius), float(band), float(accel))
        prm.mask = wp.zeros(1, dtype=int, device=device)

        @wp.kernel
        def apply_liquid_adhesion(
            time: float, dt: float, state: MPMStateStruct, param: Impulse_modifier
        ):
            p = wp.tid()
            if time >= param.start_time and time < param.end_time:
                if state.particle_phase[p] == 1 and state.particle_selection[p] == 0:
                    x = state.particle_x[p]
                    ex = x[0] - param.point[0]
                    ey = x[1] - param.point[1]
                    r = wp.sqrt(ex * ex + ey * ey)
                    if (
                        r > param.size[0] - param.normal[0]
                        and r < param.size[0] + param.size[1]
                        and x[2] < param.point[2]
                        and x[2] > param.normal[2]
                    ):
                        if param.normal[1] > 0.0 and x[2] > param.normal[1] and r > param.size[0]:
                            dr = param.size[0] - r  # towards the rim corner: in (dr < 0) and down
                            dz = param.normal[1] - x[2]
                            dl = wp.sqrt(dr * dr + dz * dz) + 1e-9
                            state.particle_v[p] = state.particle_v[p] + wp.vec3(
                                dr / dl * ex / r, dr / dl * ey / r, dz / dl
                            ) * (param.size[2] * dt)
                        else:
                            state.particle_v[p] = state.particle_v[p] - wp.vec3(
                                ex / r, ey / r, 0.0
                            ) * (param.size[2] * dt)

        self.impulse_params.append(prm)
        self.pre_p2g_operations.append(apply_liquid_adhesion)

    def add_impulse_on_particles(
        self, force, dt, point=[1, 1, 1], size=[1, 1, 1], num_dt=1, start_time=0.0, device=None
    ):
        if device is None:
            device = self.device
        impulse_param = Impulse_modifier()
        impulse_param.start_time = start_time
        impulse_param.end_time = start_time + dt * num_dt

        impulse_param.point = wp.vec3(point[0], point[1], point[2])
        impulse_param.size = wp.vec3(size[0], size[1], size[2])
        impulse_param.mask = wp.zeros(shape=self.n_particles, dtype=int, device=device)

        impulse_param.force = wp.vec3(
            force[0],
            force[1],
            force[2],
        )

        wp.launch(
            kernel=selection_add_impulse_on_particles,
            dim=self.n_particles,
            inputs=[self.mpm_state, impulse_param],
            device=device,
        )

        self.impulse_params.append(impulse_param)

        @wp.kernel
        def apply_force(time: float, dt: float, state: MPMStateStruct, param: Impulse_modifier):
            p = wp.tid()
            if time >= param.start_time and time < param.end_time:
                if param.mask[p] == 1:
                    impulse = wp.vec3(
                        param.force[0] / state.particle_mass[p],
                        param.force[1] / state.particle_mass[p],
                        param.force[2] / state.particle_mass[p],
                    )
                    state.particle_v[p] = state.particle_v[p] + impulse * dt

        self.pre_p2g_operations.append(apply_force)

    def enforce_particle_velocity_translation(
        self, point, size, velocity, start_time, end_time, device=None
    ):

        # first select certain particles based on position

        if device is None:
            device = self.device
        velocity_modifier_params = ParticleVelocityModifier()

        velocity_modifier_params.point = wp.vec3(point[0], point[1], point[2])
        velocity_modifier_params.size = wp.vec3(size[0], size[1], size[2])

        velocity_modifier_params.velocity = wp.vec3(velocity[0], velocity[1], velocity[2])

        velocity_modifier_params.start_time = start_time
        velocity_modifier_params.end_time = end_time

        velocity_modifier_params.mask = wp.zeros(shape=self.n_particles, dtype=int, device=device)

        wp.launch(
            kernel=selection_enforce_particle_velocity_translation,
            dim=self.n_particles,
            inputs=[self.mpm_state, velocity_modifier_params],
            device=device,
        )
        self.particle_velocity_modifier_params.append(velocity_modifier_params)

        @wp.kernel
        def modify_particle_v_before_p2g(
            time: float, state: MPMStateStruct, velocity_modifier_params: ParticleVelocityModifier
        ):
            p = wp.tid()
            if (
                time >= velocity_modifier_params.start_time
                and time < velocity_modifier_params.end_time
            ):
                if velocity_modifier_params.mask[p] == 1:
                    state.particle_v[p] = velocity_modifier_params.velocity

        self.particle_velocity_modifiers.append(modify_particle_v_before_p2g)

    # define a cylinder with center point, half_height, radius, normal
    # particles within the cylinder are rotating along the normal direction
    # may also have a translational velocity along the normal direction
    def enforce_particle_velocity_rotation(
        self,
        point,
        normal,
        half_height_and_radius,
        rotation_scale,
        translation_scale,
        start_time,
        end_time,
        device=None,
    ):

        if device is None:
            device = self.device
        normal_scale = 1.0 / wp.sqrt(float(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2))
        normal = list(normal_scale * x for x in normal)

        velocity_modifier_params = ParticleVelocityModifier()

        velocity_modifier_params.point = wp.vec3(point[0], point[1], point[2])
        velocity_modifier_params.half_height_and_radius = wp.vec2(
            half_height_and_radius[0], half_height_and_radius[1]
        )
        velocity_modifier_params.normal = wp.vec3(normal[0], normal[1], normal[2])

        horizontal_1 = wp.vec3(1.0, 1.0, 1.0)
        if wp.abs(wp.dot(velocity_modifier_params.normal, horizontal_1)) < 0.01:
            horizontal_1 = wp.vec3(0.72, 0.37, -0.67)
        horizontal_1 = (
            horizontal_1
            - wp.dot(horizontal_1, velocity_modifier_params.normal)
            * velocity_modifier_params.normal
        )
        horizontal_1 = horizontal_1 * (1.0 / wp.length(horizontal_1))
        horizontal_2 = wp.cross(horizontal_1, velocity_modifier_params.normal)

        velocity_modifier_params.horizontal_axis_1 = horizontal_1
        velocity_modifier_params.horizontal_axis_2 = horizontal_2

        velocity_modifier_params.rotation_scale = rotation_scale
        velocity_modifier_params.translation_scale = translation_scale

        velocity_modifier_params.start_time = start_time
        velocity_modifier_params.end_time = end_time

        velocity_modifier_params.mask = wp.zeros(shape=self.n_particles, dtype=int, device=device)

        wp.launch(
            kernel=selection_enforce_particle_velocity_cylinder,
            dim=self.n_particles,
            inputs=[self.mpm_state, velocity_modifier_params],
            device=device,
        )
        self.particle_velocity_modifier_params.append(velocity_modifier_params)

        @wp.kernel
        def modify_particle_v_before_p2g(
            time: float, state: MPMStateStruct, velocity_modifier_params: ParticleVelocityModifier
        ):
            p = wp.tid()
            if (
                time >= velocity_modifier_params.start_time
                and time < velocity_modifier_params.end_time
            ):
                if velocity_modifier_params.mask[p] == 1:
                    offset = state.particle_x[p] - velocity_modifier_params.point
                    horizontal_distance = wp.length(
                        offset
                        - wp.dot(offset, velocity_modifier_params.normal)
                        * velocity_modifier_params.normal
                    )
                    cosine = (
                        wp.dot(offset, velocity_modifier_params.horizontal_axis_1)
                        / horizontal_distance
                    )
                    theta = wp.acos(cosine)
                    if wp.dot(offset, velocity_modifier_params.horizontal_axis_2) > 0:
                        theta = theta
                    else:
                        theta = -theta
                    axis1_scale = (
                        -horizontal_distance
                        * wp.sin(theta)
                        * velocity_modifier_params.rotation_scale
                    )
                    axis2_scale = (
                        horizontal_distance
                        * wp.cos(theta)
                        * velocity_modifier_params.rotation_scale
                    )
                    axis_vertical_scale = translation_scale
                    state.particle_v[p] = (
                        axis1_scale * velocity_modifier_params.horizontal_axis_1
                        + axis2_scale * velocity_modifier_params.horizontal_axis_2
                        + axis_vertical_scale * velocity_modifier_params.normal
                    )

        self.particle_velocity_modifiers.append(modify_particle_v_before_p2g)

    # given normal direction, say [0,0,1]
    # gradually release grid velocities from start position to end position
    def release_particles_sequentially(
        self, normal, start_position, end_position, num_layers, start_time, end_time
    ):
        num_layers = 50
        point = [0, 0, 0]
        size = [0, 0, 0]
        axis = -1
        for i in range(3):
            if normal[i] == 0:
                point[i] = 1
                size[i] = 1
            else:
                axis = i
                point[i] = end_position

        half_length_portion = wp.abs(start_position - end_position) / num_layers
        end_time_portion = end_time / num_layers
        for i in range(num_layers):
            size[axis] = half_length_portion * (num_layers - i)
            self.enforce_particle_velocity_translation(
                point=point,
                size=size,
                velocity=[0, 0, 0],
                start_time=start_time,
                end_time=end_time_portion * (i + 1),
            )

    def export_particle_material_to_torch(self):
        return wp.to_torch(self.mpm_model.material)

    def export_particle_theta_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_theta)

    def export_particle_phase_to_torch(self):
        return wp.to_torch(self.mpm_state.particle_phase)

    def advance_by_dt_heat(self, dt_heat, dt_dynamics_max, alpha, beta, boundary=True, device=None):

        if device is None:
            device = self.device
        if not (
            dt_heat > 0
            and dt_dynamics_max > 0
            and math.isfinite(dt_heat)
            and math.isfinite(dt_dynamics_max)
        ):
            raise ValueError("Time steps must be finite and positive")
        time_advanced_dynamics = 0.0
        geometry_pending = boundary

        while time_advanced_dynamics < dt_heat:
            dt_dyn_step = min(dt_dynamics_max, dt_heat - time_advanced_dynamics)

            self.step_dynamics(dt_dyn_step, device)
            if getattr(self, "particle_bed", None) is not None:
                self.particle_bed(self, dt_dyn_step)
            if getattr(self, "tempered_wall", None) is not None:
                self.tempered_wall(self, dt_dyn_step)

            if geometry_pending:
                self.update_geometry(alpha, beta, device)
                geometry_pending = False

            if self.check_finite:
                for field in ("particle_x", "particle_vol"):
                    if not np.isfinite(getattr(self.mpm_state, field).numpy()).all():
                        raise FloatingPointError(f"Non-finite {field} at t={self.time}")

            self.step_heat_and_phase(dt_dyn_step, device)

            time_advanced_dynamics += dt_dyn_step

    def step_dynamics(self, dt_dyn, device=None):
        if device is None:
            device = self.device
        grid_size = (
            self.mpm_model.grid_dim_x,
            self.mpm_model.grid_dim_y,
            self.mpm_model.grid_dim_z,
        )
        wp.launch(
            kernel=zero_grid,
            dim=(grid_size),
            inputs=[self.mpm_state, self.mpm_model],
            device=device,
        )

        # apply pre-p2g operations on particles
        for k in range(len(self.pre_p2g_operations)):
            wp.launch(
                kernel=self.pre_p2g_operations[k],
                dim=self.n_particles,
                inputs=[self.time, dt_dyn, self.mpm_state, self.impulse_params[k]],
                device=device,
            )
        # apply dirichlet particle v modifier
        for k in range(len(self.particle_velocity_modifiers)):
            wp.launch(
                kernel=self.particle_velocity_modifiers[k],
                dim=self.n_particles,
                inputs=[self.time, self.mpm_state, self.particle_velocity_modifier_params[k]],
                device=device,
            )

        with self._timer("compute_stress_from_F_trial"):
            wp.launch(
                kernel=compute_stress_from_F_trial,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, dt_dyn],
                device=device,
            )  # F and stress are updated

        # p2g
        with self._timer("p2g"):
            wp.launch(
                kernel=p2g_apic_with_stress,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, dt_dyn],
                device=device,
            )  # apply p2g'

        # grid update
        with self._timer("grid_update"):
            wp.launch(
                kernel=grid_normalization_and_gravity,
                dim=(grid_size),
                inputs=[self.mpm_state, self.mpm_model, dt_dyn],
                device=device,
            )

        if self.mpm_model.grid_v_damping_scale < 1.0:
            wp.launch(
                kernel=add_damping_via_grid,
                dim=(grid_size),
                inputs=[self.mpm_state, self.mpm_model.grid_v_damping_scale, dt_dyn],
                device=device,
            )

        # apply BC on grid
        with self._timer("apply_BC_on_grid"):
            for k in range(len(self.grid_postprocess)):
                wp.launch(
                    kernel=self.grid_postprocess[k],
                    dim=grid_size,
                    inputs=[
                        self.time,
                        dt_dyn,
                        self.mpm_state,
                        self.mpm_model,
                        self.collider_params[k],
                    ],
                    device=device,
                )
                if self.modify_bc[k] is not None:
                    self.modify_bc[k](self.time, dt_dyn, self.collider_params[k])

        # update forces of rigid bodies

        if self.n_rigid_bodies > 0:
            with self._timer("collect_rigid_body_forces"):
                wp.launch(
                    kernel=collect_rigid_body_forces,
                    dim=self.n_particles,
                    inputs=[self.mpm_state, self.mpm_model, self.rigid_bodies, dt_dyn],
                    device=device,
                )

            with self._timer("update_rigid_bodies"):
                wp.launch(
                    kernel=update_rigid_bodies,
                    dim=self.n_rigid_bodies,
                    inputs=[self.rigid_bodies, self.mpm_model.gravitational_accelaration, dt_dyn],
                    device=device,
                )

        if self.n_rigid_bodies > 0:
            with self._timer("update_rigid_bodies"):
                wp.launch(
                    kernel=enforce_rigid_body_velocity_on_grid,
                    dim=(grid_size),
                    inputs=[self.mpm_state, self.mpm_model, self.rigid_bodies],
                    device=device,
                )

        # g2p
        with self._timer("g2p"):
            wp.launch(
                kernel=g2p,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, dt_dyn],
                device=device,
            )  # x, v, C, F_trial are updated

        # update rigid particle positions

        if self.n_rigid_bodies > 0:
            with self._timer("update_rigid_particles"):
                wp.launch(
                    kernel=update_rigid_particles,
                    dim=self.n_particles,
                    inputs=[self.mpm_state, self.mpm_model, self.rigid_bodies],
                    device=device,
                )

        wp.launch(
            kernel=sanitize_F_Jp, dim=self.n_particles, inputs=[self.mpm_state], device=device
        )

        self.time += dt_dyn

    def update_geometry(self, alpha=0.4, beta=30.0, device=None):
        if device is None:
            device = self.device
        with self._timer("node occ"):
            wp.launch(
                kernel=nodes_to_cells_occupancy,
                dim=(
                    self.mpm_model.n_grid - 1,
                    self.mpm_model.n_grid - 1,
                    self.mpm_model.n_grid - 1,
                ),
                inputs=[self.mpm_state],
                device=device,
            )

        M = 384
        nwords = (N_THETA * N_PHI + 63) // 64

        alpha = alpha
        beta = beta / 100.0
        h = 1.5 * self.mpm_model.dx
        N = self.n_particles

        with self._timer("select surface particles"):
            bits = wp.zeros(N * nwords, dtype=wp.uint64, device=device)
            dirs = make_fibonacci_dirs(M, device=device)
            grid = wp.HashGrid(
                dim_x=min(256, self.n_grid),
                dim_y=min(256, self.n_grid),
                dim_z=min(256, self.n_grid),
                device=device,
            )
            grid.build(points=self.mpm_state.particle_x, radius=h)
            wp.launch(
                kernel=mark_caps_classify_hashgrid,
                dim=N,
                inputs=[
                    grid.id,
                    self.mpm_state,
                    dirs,
                    bits,
                    int(M),
                    float(alpha),
                    float(h),
                    float(beta),
                    int(nwords),
                ],
                device=device,
            )
            wp.launch(
                kernel=zero_particle_normal,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model],
                device=device,
            )

        with self._timer("compute surface normals"):
            r_n = 3.0 * self.mpm_model.dx
            min_k = 8
            jacobi_iter = 10

            com_np = self.mpm_state.particle_x.numpy().mean(axis=0)
            com = wp.vec3f(com_np[0], com_np[1], com_np[2])

            wp.launch(
                kernel=pca_normals_surface_hashgrid,
                dim=self.n_particles,
                inputs=[grid.id, self.mpm_state, float(r_n), int(min_k), int(jacobi_iter), com],
                device=device,
            )

    def step_heat_and_phase(self, dt_heat, device=None):
        if device is None:
            device = self.device
        grid_size = (
            self.mpm_model.grid_dim_x,
            self.mpm_model.grid_dim_y,
            self.mpm_model.grid_dim_z,
        )

        wp.launch(
            kernel=zero_heat_grid,
            dim=(grid_size),
            inputs=[self.mpm_state, self.mpm_model],
            device=device,
        )

        with self._timer("p2g_heat"):
            wp.launch(
                kernel=p2g_heat,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, dt_heat],
                device=device,
            )  # apply p2g'

        with self._timer("heat_grid_normalize"):
            wp.launch(
                kernel=grid_heat_normalization,
                dim=(grid_size),
                inputs=[self.mpm_state, self.mpm_model, dt_heat],
                device=device,
            )

        with self._timer("calculate heat flux on grid"):
            wp.launch(
                kernel=calculate_heat_flux,
                dim=self.n_particles,
                inputs=[
                    self.mpm_state,
                    self.mpm_model,
                    dt_heat,
                    self.mpm_model.T_air != 0.0,
                    self.mpm_model.T_bottom != 0.0,
                    self.mpm_model.T_mesh != 0.0,
                ],
                device=device,
            )  # apply p2g'

        with self._timer("heat_grid_update"):
            wp.launch(
                kernel=grid_heat_update,
                dim=(grid_size),
                inputs=[self.mpm_state, self.mpm_model, dt_heat],
                device=device,
            )

        # apply BC on grid
        with self._timer("apply_heatBC_on_grid"):
            for k in range(len(self.heat_particle_postprocess_radiation)):
                wp.launch(
                    kernel=self.heat_particle_postprocess_radiation[k],
                    dim=self.n_particles,
                    inputs=[
                        self.time,
                        dt_heat,
                        self.mpm_state,
                        self.mpm_model,
                        self.radiation_params[k],
                        self.n_grid,
                    ],
                    device=device,
                )

            for k in range(len(self.heat_particle_postprocess_radiation_directional)):
                wp.launch(
                    kernel=self.heat_particle_postprocess_radiation_directional[k],
                    dim=self.n_particles,
                    inputs=[
                        self.time,
                        dt_heat,
                        self.mpm_state,
                        self.mpm_model,
                        self.radiation_directional_params[k],
                        self.n_grid,
                    ],
                    device=device,
                )

            for k in range(len(self.heat_grid_postprocess_neumann)):
                wp.launch(
                    kernel=self.heat_grid_postprocess_neumann[k],
                    dim=grid_size,
                    inputs=[
                        self.time,
                        dt_heat,
                        self.mpm_state,
                        self.mpm_model,
                        self.neumann_params[k],
                    ],
                    device=device,
                )

            for k in range(len(self.heat_grid_postprocess_dirichlet)):
                wp.launch(
                    kernel=self.heat_grid_postprocess_dirichlet[k],
                    dim=grid_size,
                    inputs=[
                        self.time,
                        dt_heat,
                        self.mpm_state,
                        self.mpm_model,
                        self.dirichlet_params[k],
                    ],
                    device=device,
                )

        # update dtheta
        with self._timer("update dtheta"):
            wp.launch(
                kernel=finalize_grid,
                dim=grid_size,
                inputs=[self.mpm_state],
                device=device,
            )  # x, v, C, F_trial are updated

        # g2p
        with self._timer("g2p_heat"):
            wp.launch(
                kernel=getattr(self, "thermal_g2p_kernel", g2p_heat),
                dim=self.n_particles,
                inputs=[
                    self.mpm_state,
                    self.mpm_model,
                    dt_heat,
                    *getattr(self, "thermal_g2p_args", ()),
                ],
                device=device,
            )  # x, v, C, F_trial are updated

        if getattr(self, "passive_temperature_kernel", None) is not None:
            low, high = self.passive_temperature_range
            wp.launch(
                self.passive_temperature_kernel,
                dim=self.n_particles,
                inputs=[self.mpm_state.particle_theta, low, high],
                device=device,
            )

        with self._timer("update phase"):
            wp.launch(
                kernel=getattr(self, "phase_kernel", update_phase_with_latent),
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, self.rigid_bodies, dt_heat, 273.0],
                device=device,
            )
            self.update_rigid_body_geometry_after_melt(device)
            wp.launch(
                kernel=dissolve_small_rigid_bodies,
                dim=self.n_particles,
                inputs=[self.mpm_state, self.mpm_model, self.rigid_bodies, 1e-3],
                device=device,
            )
            wp.launch(
                kernel=constrain_rigid_body_movement,
                dim=self.max_rigid_bodies,
                inputs=[
                    self.rigid_bodies,
                    self.mpm_model,
                    1,
                    1,
                    self.mpm_model.grid_v_damping_scale,
                    dt_heat,
                ],
                device=device,
            )

    def add_rigid_body(
        self,
        particle_indices: np.ndarray,
        positions: np.ndarray,
        auto_split: bool = True,
        cluster_threshold: float = None,
        min_particles: int = 100,
    ):
        if cluster_threshold is None:
            cluster_threshold = 4.0 * self.mpm_model.dx

        if auto_split:
            from sklearn.cluster import DBSCAN

            clustering = DBSCAN(eps=cluster_threshold, min_samples=min_particles).fit(positions)
            labels = clustering.labels_

            # DBSCAN labels noise as -1.
            valid_labels = labels[labels >= 0]
            if len(valid_labels) == 0:
                logging.getLogger(__name__).info("Warning: No valid clusters found!")
                return
            n_clusters = valid_labels.max() + 1

            logging.getLogger(__name__).info(
                f"Detected {n_clusters} separate rigid bodies (threshold={cluster_threshold:.4f})"
            )

            created_count = 0
            for cluster_id in range(n_clusters):
                cluster_mask = labels == cluster_id
                cluster_indices = particle_indices[cluster_mask]
                cluster_positions = positions[cluster_mask]

                if len(cluster_indices) < min_particles:
                    logging.getLogger(__name__).info(
                        f"  Skipping cluster {cluster_id}: only {len(cluster_indices)} particles"
                    )
                    continue

                self._add_single_rigid_body(cluster_indices, cluster_positions)
                created_count += 1

            logging.getLogger(__name__).info(f"Created {created_count} rigid bodies")
        else:
            self._add_single_rigid_body(particle_indices, positions)

    def _add_single_rigid_body(self, particle_indices: np.ndarray, positions: np.ndarray):
        body_id = self.n_rigid_bodies
        self.n_rigid_bodies += 1

        if body_id >= self.max_rigid_bodies:
            raise RuntimeError(
                f"Exceeded max rigid bodies ({self.max_rigid_bodies}). Increase self.max_rigid_bodies in __init__."
            )

        masses = self.mpm_state.particle_mass.numpy()[particle_indices]
        total_mass = masses.sum()
        if total_mass <= 1e-9:
            logging.getLogger(__name__).info(f"Warning: Body {body_id} has zero mass.")
            return

        com = np.sum(positions * masses[:, None], axis=0) / total_mass

        x_local = positions - com

        inertia = np.zeros((3, 3))
        for m, r in zip(masses, x_local):
            inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

        if np.abs(np.trace(inertia)) < 1e-9:
            inertia = np.eye(3) * 1e-5
        else:
            reg = 1e-6 * np.trace(inertia) * np.eye(3)
            inertia = inertia + reg

        try:
            I_inv = np.linalg.inv(inertia)
        except np.linalg.LinAlgError:
            logging.getLogger(__name__).info(
                f"Warning: Singular inertia for body {body_id}, using pseudo-inverse"
            )
            I_inv = np.linalg.pinv(inertia)

        mass_arr = self.rigid_bodies.mass.numpy()
        mass_arr[body_id] = total_mass
        self.rigid_bodies.mass = wp.from_numpy(mass_arr, device=self.device)

        inertia_arr = self.rigid_bodies.inertia.numpy()
        inertia_arr[body_id] = inertia
        self.rigid_bodies.inertia = wp.from_numpy(inertia_arr, device=self.device)

        inertia_inv_arr = self.rigid_bodies.inertia_inv.numpy()
        inertia_inv_arr[body_id] = I_inv
        self.rigid_bodies.inertia_inv = wp.from_numpy(inertia_inv_arr, device=self.device)

        pos_arr = self.rigid_bodies.position.numpy()
        pos_arr[body_id] = com
        self.rigid_bodies.position = wp.from_numpy(pos_arr, device=self.device)

        rot_arr = self.rigid_bodies.rotation.numpy()
        rot_arr[body_id] = [0, 0, 0, 1]
        self.rigid_bodies.rotation = wp.from_numpy(rot_arr, dtype=wp.quat, device=self.device)

        all_rigid_ids = self.mpm_state.rigid_body_id.numpy()
        all_x_local = self.mpm_state.particle_x_local.numpy()

        all_rigid_ids[particle_indices] = body_id
        all_x_local[particle_indices] = x_local

        self.mpm_state.rigid_body_id = wp.from_numpy(all_rigid_ids, device=self.device)
        self.mpm_state.particle_x_local = wp.from_numpy(all_x_local, device=self.device)

        logging.getLogger(__name__).info(
            f"  [Cluster] Added Body {body_id}: Particles={len(particle_indices)}, Mass={total_mass:.3f}"
        )

        # Update the struct's body count so kernels know how many bodies to process
        self.rigid_bodies.n_bodies = self.n_rigid_bodies

    def apply_adhesion_forces(self, dt, adhesion_strength=5.0, method="grid"):
        n_particles = self.mpm_state.particle_x.shape[0]
        grid_dim = (
            self.mpm_state.grid_m.shape[0],
            self.mpm_state.grid_m.shape[1],
            self.mpm_state.grid_m.shape[2],
        )

        if method == "grid" or method == "both":
            wp.launch(
                kernel=apply_adhesion_on_grid,
                dim=grid_dim,
                inputs=[self.mpm_state, self.mpm_model, adhesion_strength, dt],
                device=self.device,
            )

        if method == "particle" or method == "both":
            wp.launch(
                kernel=compute_adhesion_force_grid_based,
                dim=n_particles,
                inputs=[self.mpm_state, self.mpm_model, adhesion_strength, dt],
                device=self.device,
            )

    def update_rigid_body_geometry_after_melt(self, device):
        if self.n_rigid_bodies == 0:
            return

        wp.launch(
            kernel=zero_rigid_temp_buffers,
            dim=self.max_rigid_bodies,
            inputs=[self.rigid_bodies],
            device=device,
        )

        wp.launch(
            kernel=accumulate_rigid_stats,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.rigid_bodies],
            device=device,
        )

        wp.launch(
            kernel=apply_rigid_com_update,
            dim=self.max_rigid_bodies,
            inputs=[self.rigid_bodies],
            device=device,
        )

        wp.launch(
            kernel=update_particle_local_pos,
            dim=self.n_particles,
            inputs=[self.mpm_state, self.rigid_bodies],
            device=device,
        )
