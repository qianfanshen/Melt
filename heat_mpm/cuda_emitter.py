"""Grow particle buffers on the device for the deformable moist-air solver."""

import torch
import warp as wp

_STATE = """x v F normal init_cov cov F_trial R stress C vol mass density Jp selection
theta U Ub wmax phase bc deltat color_gradient theta_gradient x_local""".split()
_MODEL = """mu lam E nu bulk material latent_heat latent_heat_boiling m_theta b_theta
thermal_conductivity specific_heat yield_stress""".split()


def _reserve(s, n):
    fields = [(s.mpm_state, "particle_" + name) for name in _STATE]
    fields.append((s.mpm_state, "rigid_body_id"))
    fields.extend((s.mpm_model, name) for name in _MODEL)
    buffers = getattr(s, "_emitter_buffers", {})
    if n > getattr(s, "_emitter_capacity", 0):
        capacity = max(n, s.n_particles + s.n_particles // 4)
        buffers = {}
        for owner, name in fields:
            old = getattr(owner, name)
            width = 6 if name in ("particle_cov", "particle_init_cov") else 1
            array = wp.zeros(capacity * width, dtype=old.dtype, device=s.device)
            wp.copy(array, old, count=s.n_particles * width)
            buffers[name] = (array, width)
        s._emitter_buffers = buffers
        s._emitter_capacity = capacity
    for owner, name in fields:
        buf, width = buffers[name]
        setattr(owner, name, buf[: n * width])
    s.n_particles = n
    s.mpm_model.n_particles = n


def append_particles(s, x, v, vol, material):
    """Only upload the emitted batch. Existing grids, contacts and particle data stay live."""
    props = s.default_material | material
    code = s.material_name_to_id[props.get("material_type", "jelly")]
    start = s.n_particles
    _reserve(s, start + len(x))
    a, m = s.mpm_state, s.mpm_model

    def tail(array):
        return wp.to_torch(array)[start:]

    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(s.device))):
        for field, values in [(a.particle_x, x), (a.particle_v, v), (a.particle_vol, vol)]:
            tail(field).copy_(torch.as_tensor(values, dtype=torch.float32))
        tail(a.rigid_body_id).fill_(-1)
        tail(a.particle_Jp).fill_(1.0)
        tail(a.particle_F).diagonal(dim1=1, dim2=2).fill_(1.0)
        tail(a.particle_F_trial).copy_(tail(a.particle_F))
        for name in (
            "E",
            "nu",
            "yield_stress",
            "thermal_conductivity",
            "specific_heat",
            "latent_heat",
            "latent_heat_boiling",
        ):
            tail(getattr(m, name)).fill_(float(props.get(name, 0.0)))
        tail(m.material).fill_(code)
        tail(m.m_theta).fill_(props.get("melt_temperature", 273.15))
        tail(m.b_theta).fill_(373.0)
        tail(a.particle_density).fill_(props["density"])
        tail(a.particle_mass).copy_(tail(a.particle_vol) * props["density"])
        tail(a.particle_theta).fill_(props.get("theta", 298.0))
        if code == 6:
            tail(a.particle_phase).fill_(1)
            tail(a.particle_U).copy_(tail(m.latent_heat))
    s.finalize_mu_lam_bulk(device=s.device)
