"""Time-dependent forcing and liquid sinks."""

import numpy as np
import warp as wp

from .prescribed_motion import pan_local_acceleration, pan_yaw
from .sun_utils import interp_keyframes, sun_sky_samples


def move_pan(solver, motion, gravity, dt):
    acceleration = pan_local_acceleration(solver.time, motion)
    if motion.get("yaw_amplitude"):
        from .pan_rotation import rotate_frame

        _, omega, alpha = pan_yaw(solver.time + 0.5 * dt, motion)
        state = solver.mpm_state
        wp.launch(
            rotate_frame,
            dim=solver.n_particles,
            device=solver.device,
            inputs=[
                state.particle_x,
                state.particle_v,
                state.particle_selection,
                wp.vec3(*motion["rotation_centre"], 0.0),
                omega,
                alpha,
                dt,
            ],
        )
    solver.mpm_model.gravitational_accelaration = wp.vec3(
        gravity[0] - acceleration[0], gravity[1] - acceleration[1], gravity[2]
    )


def update_environment(solver, climate, sun, keys, settings):
    t = solver.time
    if climate:
        times = [k["time"] for k in climate]
        for name in ("T_air", "T_bottom", "T_mesh"):
            if name in climate[0]:
                setattr(
                    solver.mpm_model, name, float(np.interp(t, times, [k[name] for k in climate]))
                )
    if sun is not None and keys:
        el = interp_keyframes(keys, t, "elevation_deg", settings.get("elevation_deg", 35.0))
        az = interp_keyframes(keys, t, "azimuth_deg", settings.get("azimuth_deg", 0.0))
        dirs, _ = sun_sky_samples(
            el, az, settings.get("sky_fraction", 0.15), settings.get("n_sky", 8)
        )
        sun.dirs.assign(dirs)
        sun.eps_rad = settings.get("eps_rad", 1.0) * interp_keyframes(keys, t, "strength", 1.0)


def remove_liquid(solver, dt, rng, infiltration, evaporation):
    """Keep particle indices stable. Removed parcels receive material 9 and selection 1."""
    if not (infiltration.get("enabled") or evaporation.get("enabled")):
        return
    state = solver.mpm_state
    model = solver.mpm_model
    mat = model.material.numpy().copy()
    selection = state.particle_selection.numpy().copy()
    liquid = (mat == 6) & (selection == 0)
    gone = np.zeros(len(mat), dtype=bool)

    def slow_particles(height_test, speed, rate):
        slow = np.linalg.norm(state.particle_v.numpy(), axis=1) < speed
        return slow & height_test & (rng.random(len(mat)) < 1.0 - np.exp(-rate * dt))

    if infiltration.get("enabled"):
        gone |= slow_particles(
            state.particle_x.numpy()[:, 2] < infiltration["z_max"],
            infiltration.get("max_speed", 0.2),
            infiltration.get("rate", 5.0),
        )
    if evaporation.get("enabled"):
        need = evaporation.get("latent_ratio", 7.5) * model.latent_heat.numpy()
        gone |= (need > 0.0) & (state.particle_Ub.numpy() >= need)
        rate = evaporation.get("surface_rate", 0.0)
        if rate > 0:
            gone |= slow_particles(
                state.particle_x.numpy()[:, 2] > evaporation.get("z_min", 0.0),
                evaporation.get("max_speed", 0.15),
                rate,
            )
    gone &= liquid
    if gone.any():
        mat[gone] = 9
        selection[gone] = 1
        state.particle_selection.assign(selection)
        model.material.assign(mat)
