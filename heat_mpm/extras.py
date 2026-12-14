"""Reusable scene effects and sampling helpers for forward simulations."""

import numpy as np

from .boundaries import add_cylinder_cup
from .envmap_utils import sample_envmap
from .gas_utils import VaporSystem
from .prescribed_motion import pan_local_acceleration, pan_translation, pan_yaw
from .rime import RimeCollector
from .sample_utils import (
    generate_emitter_particles,
    sample_poisson_in_shape,
    spout_position,
)
from .sun_utils import sun_direction, sun_sky_samples

__all__ = [
    "RimeCollector",
    "sample_poisson_in_shape",
    "emit",
    "spout_position",
    "pan_translation",
    "pan_yaw",
    "pan_local_acceleration",
    "sun_direction",
    "sun_sky_samples",
    "sample_envmap",
    "VaporSystem",
    "add_cylinder_cup",
    "attach_ice",
    "attach_shell",
    "attach_bed",
    "use_sparse_heat",
]


def emit(settings, dx, *, time=0.0, period=0.01, rng=None):
    """Sample a source at a simulation time. Return positions, volumes and velocities."""
    if settings.get("type", "circle") not in {
        "circle",
        "spout",
        "pour",
        "pour_parabolic",
        "snowfall",
    }:
        raise ValueError("Unknown emitter type")
    if rng is None:
        rng = np.random.RandomState(settings.get("seed"))
    return generate_emitter_particles(dict(settings, _time=time, _period=period), dx, rng)


def attach_ice(solver, *, spacing, floor, passive_temperature_range=None):
    """Bind the base layer and project disconnected solid components after each frame."""
    from .rigid_ice import IceCarving, limit_passive_temperature

    if spacing <= 0:
        raise ValueError("Ice spacing must be positive")
    ice = IceCarving(
        solver,
        dict(spacing=spacing, floor=floor, passive_temperature_range=passive_temperature_range),
    )
    if passive_temperature_range is not None:
        solver.passive_temperature_kernel = limit_passive_temperature
        solver.passive_temperature_range = passive_temperature_range
    solver.ice_carving = ice
    return ice


def attach_shell(solver, count, *, contact_radius, slip_drag_rate=0.0):
    """Keep the first count particles fixed until each melts."""
    from .tempered_wall import shell_contact

    solver.tempered_wall = shell_contact(
        solver,
        count,
        dict(contact_radius=contact_radius, slip_drag_rate=slip_drag_rate),
        solver.device,
    )


def attach_bed(solver, *, path, origin, spacing, clearance, drag_rate=0.0, drag_depth=0.001):
    """Apply height-field contact and depth-dependent tangential drag."""
    from .particle_bed import bed_contact

    solver.particle_bed = bed_contact(
        dict(
            path=path,
            origin=origin,
            spacing=spacing,
            clearance=clearance,
            drag_rate=drag_rate,
            drag_depth=drag_depth,
        ),
        solver.device,
    )


def use_sparse_heat(solver):
    """Use normalized PIC temperature transfer in sparsely occupied fog cells."""
    from .sparse_heat import gather_temperature

    solver.thermal_g2p_kernel = gather_temperature
