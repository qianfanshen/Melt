"""Thermal and mechanical boundary setup, shared by the CLI and Python API."""

import math
import os

import numpy as np
import warp as wp

from .sun_utils import load_sdf_metadata


def add_cylinder_cup(
    mpm_solver, center, radius, height, n_sides=24, surface="sticky", friction=0.0
):
    cx, cy, cz = center

    mpm_solver.add_surface_collider(
        point=(cx, cy, cz),
        normal=(0, 0, 1),
        surface=surface,
        friction=friction,
    )

    for i in range(n_sides):
        angle = 2.0 * math.pi * i / n_sides

        px = cx + radius * math.cos(angle)
        py = cy + radius * math.sin(angle)
        pz = cz + height * 0.5

        nx = -math.cos(angle)
        ny = -math.sin(angle)
        nz = 0.0

        mpm_solver.add_surface_collider(
            point=(px, py, pz),
            normal=(nx, ny, nz),
            surface=surface,
            friction=friction,
        )


def configure_model(mpm_solver, mpm_settings, config):
    if "gravity" in mpm_settings:
        g = mpm_settings["gravity"]
        mpm_solver.mpm_model.gravitational_accelaration = wp.vec3(g[0], g[1], g[2])

    if "viscos_coeff" in mpm_settings:
        mpm_solver.mpm_model.viscos_coeff = mpm_settings["viscos_coeff"]
    for _k in ("viscos_temp_k", "viscos_temp_ref", "viscos_max_scale", "fluid_density_corr"):
        if _k in mpm_settings:
            setattr(mpm_solver.mpm_model, _k, float(mpm_settings[_k]))

    if "convec_coeff" in mpm_settings:
        mpm_solver.mpm_model.convec_coeff = mpm_settings["convec_coeff"]

    if "grid_damping" in mpm_settings:
        mpm_solver.mpm_model.grid_v_damping_scale = mpm_settings["grid_damping"]

    # Snow model: Stomakhin critical compression/stretch + hardening, wet-snow weakening and
    # melt densification (rho_snow / rho_water). Defaults reproduce the legacy constants.
    snow_cfg = config.get("snow", {})
    for _k, _name in (
        ("theta_c", "snow_theta_c"),
        ("theta_s", "snow_theta_s"),
        ("hardening", "snow_xi"),
        ("wet_soften", "snow_wet_soften"),
        ("melt_shrink", "snow_melt_shrink"),
    ):
        if _k in snow_cfg:
            setattr(mpm_solver.mpm_model, _name, float(snow_cfg[_k]))
    evapo_cfg = config.get("evaporation", {})
    if evapo_cfg.get("enabled", False):
        mpm_solver.mpm_model.evap_coeff = float(evapo_cfg.get("evap_coeff", 50.0))
        mpm_solver.mpm_model.T_evap = float(evapo_cfg.get("T_evap", 273.15))


def configure_heat(mpm_solver, bc_config, bottom_z):
    device = mpm_solver.device
    if "bottom_temperature" in bc_config:
        bt_config = bc_config["bottom_temperature"]
        if bt_config.get("enabled", False):
            offset_grid = bt_config.get("offset_grid", 4)
            grid_bottom_idx = int(bottom_z * mpm_solver.mpm_model.inv_dx) + offset_grid
            # Optional explicit floor height (world z). Needed when the heated/cooled
            # floor is not at the object's lowest point (e.g. tilted-plate scene).
            if "bottom_world_z" in bt_config:
                grid_bottom_idx = (
                    int(bt_config["bottom_world_z"] * mpm_solver.mpm_model.inv_dx) + offset_grid
                )

            bc_type = bt_config.get("type", "model")

            if bc_type == "dirichlet":
                mpm_solver.set_theta_on_bottom_dirichlet(
                    theta_value=bt_config["theta_value"],
                    layer_height_idx=grid_bottom_idx,
                    start_time=bt_config.get("start_time", 0.0),
                    end_time=bt_config.get("end_time", 0.0),
                )
            else:
                mpm_solver.set_theta_on_bottom(
                    theta_value=bt_config["theta_value"],
                    bottom_coeff=bt_config.get("bottom_coeff", 100.0),
                    bottom_value=grid_bottom_idx,
                    start_time=bt_config.get("start_time", 0.0),
                    end_time=bt_config.get("end_time", 0.0),
                )
    if "radiation" in bc_config:
        rad_config = bc_config["radiation"]
        if rad_config.get("enabled", False):
            pos = rad_config["pos"]
            mpm_solver.set_theta_of_radiation(
                theta_value=rad_config["theta_value"],
                pos=wp.vec3(pos[0], pos[1], pos[2]),
                eps_rad=rad_config.get("eps_rad", 150.0),
                start_time=rad_config.get("start_time", 0.0),
            )

    # Planar mirror = virtual point source at the mirror image of
    # the real source. set_theta_of_radiation appends to radiation_params, so the
    # substep loop applies each entry independently. Per-source occlusion (grid-mass
    # raymarching) automatically routes the virtual source's heat to the
    # mirror-facing flank only.
    if "radiation_extra" in bc_config:
        for src in bc_config["radiation_extra"]:
            if not src.get("enabled", True):
                continue
            pos = src["pos"]
            mpm_solver.set_theta_of_radiation(
                theta_value=src["theta_value"],
                pos=wp.vec3(pos[0], pos[1], pos[2]),
                eps_rad=src.get("eps_rad", 150.0),
                start_time=src.get("start_time", 0.0),
                end_time=src.get("end_time", 0.0),
            )
    if "settle_damping" in bc_config:
        sd = bc_config["settle_damping"]
        mpm_solver.add_settle_damping(rate=sd["rate"], end_time=sd["end_time"])
    if "adhesion_cylinder" in bc_config:
        ad = bc_config["adhesion_cylinder"]
        mpm_solver.add_liquid_adhesion_cylinder(
            center=ad["center"],
            radius=ad["radius"],
            band=ad["band"],
            accel=ad["accel"],
            z_min=ad.get("z_min", -1.0),
            z_max=ad.get("z_max", 2.0),
            inner=ad.get("inner", 0.0),
            start_time=ad.get("start_time", 0.0),
            end_time=ad.get("end_time", 1e9),
            z_corner=ad.get("z_corner", -1.0),
        )

    if "envmap_radiation" in bc_config:
        env_config = bc_config["envmap_radiation"]
        if env_config.get("enabled", False):
            from .envmap_utils import sample_envmap

            envmap_path = env_config["envmap_path"]
            K = int(env_config.get("K", 32))
            phi_offset_deg = float(env_config.get("phi_offset_deg", 0.0))

            samples = sample_envmap(envmap_path, K=K, phi_offset_deg=phi_offset_deg)
            dirs = samples["dirs"]
            weights = samples["weights"]
            mpm_solver.envmap_samples = samples
            mpm_solver.set_theta_of_radiation_directional(
                theta_value=env_config["theta_value"],
                dirs=dirs,
                weights=weights,
                eps_rad=env_config.get("eps_rad", 1.0),
                start_time=env_config.get("start_time", 0.0),
                end_time=env_config.get("end_time", 0.0),
                device=device,
            )

    # Sun + sky radiation: one dominant direction (the sun) plus a weak sky dome, with
    # the static SDF scene casting shadows. Optional keyframes animate the sun
    # (azimuth / elevation) and its strength (e.g. clouds clearing) over time.
    sun_bc = None
    sun_cfg = bc_config.get("sun_radiation", {})

    if sun_cfg.get("enabled", False):
        from .sun_utils import static_occupancy_from_sdf, sun_sky_samples

        s_dirs, s_w = sun_sky_samples(
            sun_cfg.get("elevation_deg", 35.0),
            sun_cfg.get("azimuth_deg", 0.0),
            sun_cfg.get("sky_fraction", 0.15),
            sun_cfg.get("n_sky", 8),
        )
        occ_static = None
        sdf_cfg_ = bc_config.get("sdf_collider", {})
        if sun_cfg.get("scene_shadow", True) and sdf_cfg_.get("enabled", False):
            occ_static = static_occupancy_from_sdf(
                sdf_cfg_["geo_path"], mpm_solver.n_grid, grid_lim=mpm_solver.mpm_model.grid_lim
            )
        mpm_solver.set_theta_of_radiation_directional(
            theta_value=sun_cfg["theta_value"],
            dirs=s_dirs,
            weights=s_w,
            eps_rad=sun_cfg.get("eps_rad", 1.0),
            start_time=sun_cfg.get("start_time", 0.0),
            end_time=sun_cfg.get("end_time", 0.0),
            device=device,
            occ_static=occ_static,
            absorb_fluid=sun_cfg.get("absorb_fluid", 1.0),
            absorb_snow=sun_cfg.get("absorb_snow", 1.0),
            absorb_snow_wet=sun_cfg.get("absorb_snow_wet", sun_cfg.get("absorb_snow", 1.0)),
            extinction=sun_cfg.get("extinction_cells", 0.0)
            and 1.0 / (sun_cfg["extinction_cells"] * mpm_solver.mpm_model.dx),
            conv_coeff=sun_cfg.get("conv_coeff", 0.0),
        )
        sun_bc = mpm_solver.radiation_directional_params[-1]

    return sun_bc


def configure_contact(mpm_solver, bc_config, bottom_z):
    device = mpm_solver.device
    if "sdf_collider" in bc_config:
        sdf_config = bc_config["sdf_collider"]
        if sdf_config.get("enabled", False):
            geo_path = sdf_config["geo_path"]

            sdf_grid = np.load(os.path.join(geo_path, "sdf.npy"))
            meta = load_sdf_metadata(geo_path)
            min_world = meta["min_world"]  # (3,)
            voxel_size_sdf = meta["voxel_size"]

            boundary_volume = wp.Volume.load_from_numpy(
                sdf_grid,
                min_world=tuple(min_world),
                voxel_size=voxel_size_sdf,
                bg_value=1e3,
                device=device,
            )

            thickness = sdf_config.get("thickness_scale", 3.0) * voxel_size_sdf
            friction = sdf_config.get("friction", 0.8)
            surface_type = sdf_config.get("surface_type", "fric")

            mpm_solver.boundary_volume = boundary_volume
            mpm_solver.add_sdf_collider(
                volume=boundary_volume,
                surface=surface_type,
                friction=friction,
                thickness=thickness,
                friction_fluid=sdf_config.get("friction_fluid", -1.0),
                drag_fluid=sdf_config.get("drag_fluid", 0.0),
            )
            mpm_solver.build_mesh_bc_from_sdf(vol=boundary_volume.id, thickness=thickness)
            mpm_solver.mpm_model.mesh_contact_tight = int(
                sdf_config.get("thermal_contact_tight", 0)
            )
            if sdf_config.get("enable_thermal", False):
                mpm_solver.mpm_model.T_mesh = sdf_config.get("temperature", 298.0)
    if "colliders" in bc_config:
        for collider in bc_config["colliders"]:
            if collider["type"] == "cylinder_cup":
                center = list(collider.get("center", [0.5, 0.5, 0.1]))
                if collider.get("use_bottom_z", False):
                    center[2] = bottom_z + collider.get("z_offset", 0.0)

                add_cylinder_cup(
                    mpm_solver,
                    center=tuple(center),
                    radius=collider.get("radius", 0.15),
                    height=collider.get("height", 0.4),
                    n_sides=collider.get("n_sides", 24),
                    surface=collider.get("surface_type", "sticky"),
                    friction=collider.get("friction", 0.0),
                )
                continue
            point = collider.get("point", [0.5, 0.5, 0.0])
            if "point_offset" in collider:
                offset = collider["point_offset"]
                z_val = offset[2]
                if collider.get("use_bottom_z", False):
                    z_val += bottom_z
                point = [offset[0], offset[1], z_val]

            if collider["type"] == "dish":
                # measured, possibly curved support (height polynomial around `center`)
                mpm_solver.add_dish_collider(
                    center=tuple(collider["center"]),
                    coeffs=tuple(collider["coeffs"]),
                    friction=collider.get("friction", 0.0),
                    friction_fluid=collider.get("friction_fluid", -1.0),
                    film_h=collider.get("film_h", 0.0),
                    film_rho=collider.get("film_rho", 900.0),
                )
                continue

            normal = collider["normal"]

            if collider["type"] == "surface":
                mpm_solver.add_surface_collider(
                    point=tuple(point),
                    normal=tuple(normal),
                    surface=collider["surface_type"],
                    friction=collider.get("friction", 0.0),
                    start_time=collider.get("start_time", 0.0),
                )
            elif collider["type"] == "pan":
                mpm_solver.add_surface_collider_pan(
                    point=tuple(point),
                    normal=tuple(normal),
                    surface=collider["surface_type"],
                    friction=collider.get("friction", 0.0),
                    radius=collider.get("radius", 0.23),
                )

            else:
                raise ValueError(f"Unknown collider {collider['type']!r}")
