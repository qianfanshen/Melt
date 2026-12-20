"""Bridge between the Warp condensed phase and the finite-volume moist-air solver."""

from contextlib import nullcontext
from functools import wraps

import numpy as np
import warp as wp

from .enthalpy import project_enthalpy, transfer_blended, transfer_increments
from .moist_air import CPV, LV, T0, AirConfig, MoistAir


def _on_solver_stream(method):
    """Torch reads and writes Warp buffers on the solver's current stream."""

    @wraps(method)
    def invoke(self, *args, **kw):
        with self._stream():
            return method(self, *args, **kw)

    return invoke


def _host(a):
    return a.cpu().numpy() if hasattr(a, "cpu") else a


class CoupledWater:
    def __init__(self, simulation, length):
        cfg = simulation.config
        self.solver = solver = simulation.solver
        self.config = AirConfig(**cfg["moist_air"])
        self.scale = self.config.heat_scale
        is_cuda = wp.get_device(solver.device).is_cuda
        self.cuda = self.config.backend == "cuda" or (
            self.config.backend == "auto" and is_cuda and self.config.interface == "exterior"
        )
        if self.cuda and not is_cuda:
            raise ValueError("CUDA moisture requires the MPM solver on CUDA")
        if self.cuda:
            import torch

            self.device = torch.device(str(wp.get_device(solver.device)))
            self.xp = torch
        else:
            self.xp = np
        self._initialize(simulation, length)

    def _stream(self):
        if not self.cuda:
            return nullcontext()
        return self.xp.cuda.stream(wp.stream_to_torch(wp.get_stream(self.solver.device)))

    def _view(self, field):
        return wp.to_torch(field) if self.cuda else field.numpy()

    def _get(self, field, ids):
        a = self._view(field)[ids]
        return a.double() if self.cuda else a.astype(float)

    def _put(self, field, ids, values):
        if self.cuda:
            target = wp.to_torch(field)
            target[ids] = values.to(target.dtype)
        else:
            data = field.numpy().copy()
            data[ids] = values
            field.assign(data)

    def _float(self, x):
        return x.float() if self.cuda else x.astype("f")

    @_on_solver_stream
    def _initialize(self, simulation, length):
        solver = self.solver
        if self.cuda:
            from .cuda_air import CudaAir

            self.air = CudaAir(self.config, length, self.device)
        else:
            self.air = MoistAir(self.config, length)
        solver.phase_kernel = project_enthalpy
        solver.thermal_g2p_kernel = transfer_increments
        if self.config.thermal_pic:
            solver.thermal_g2p_kernel = transfer_blended
            solver.thermal_g2p_args = (float(self.config.thermal_pic),)

        def zeros(n):
            if self.cuda:
                return self.xp.zeros(n, device=self.device, dtype=self.xp.float64)
            return np.zeros(n)

        self._area = zeros(solver.n_particles)
        # Air convection now draws heat from the finite air inventory.
        solver.mpm_model.convec_coeff = 0.0
        self._mass = zeros(0)
        self._dry = zeros(0)
        self._fusion = zeros(0)
        self._roundoff = zeros(0)
        self.evaporated = self.condensed = self.external_heat = 0.0
        self.injected_water = self.injected_heat = 0.0
        self._extend()
        self._project()
        self.initial = self.budget()
        self.interface = None
        if self.config.interface == "exterior":
            if self.cuda:
                from .cuda_interface import CudaExterior as Area
            else:
                from .interface import ExteriorArea as Area
            self.interface = Area(
                self._view(solver.mpm_state.particle_vol),
                simulation.bc,
                bottom=float(self._view(solver.mpm_state.particle_x)[:, 2].min()),
            )

    # Compatibility accessors materialize NumPy diagnostics only on explicit reads.
    @property
    @_on_solver_stream
    def mass(self):
        return _host(self._mass)

    @property
    @_on_solver_stream
    def dry(self):
        return _host(self._dry)

    @property
    @_on_solver_stream
    def area(self):
        return _host(self._area)

    @property
    @_on_solver_stream
    def fusion(self):
        return _host(self._fusion)

    @property
    @_on_solver_stream
    def roundoff(self):
        return _host(self._roundoff)

    @property
    def needs_caps(self):
        # Radiative flux still uses the original surface normals and visibility.
        s = self.solver
        return self.interface is None or bool(s.radiation_params or s.radiation_directional_params)

    def _extend(self):
        """Keep water and dry mass in FP64 through runtime particle insertion."""
        s = self.solver
        start = len(self._mass)
        if start == s.n_particles:
            return
        a = s.mpm_state
        model = s.mpm_model
        new = slice(start, None)
        m = self._get(a.particle_mass, new)
        if self.config.fusion_heat is not None:
            latent = self._float(self.config.fusion_heat * m / self.scale)
            self._put(model.latent_heat, new, latent)
            self._put(a.particle_U, new, latent * self._view(a.particle_phase)[new])
        f = self._get(model.latent_heat, new) * self.scale
        if not ((m > 0) & (f > 0)).all():
            raise ValueError("Moist air requires positive particle mass and fusion energy")
        cat = self.xp.concatenate
        if start:
            self._area = cat((self._area, self.xp.zeros_like(m)))
        self._mass = cat((self._mass, m))
        self._fusion = cat((self._fusion, f / m))
        self._dry = cat((self._dry, m * (1 - self.config.water_fraction)))
        self._roundoff = cat((self._roundoff, self.xp.zeros_like(m)))
        if start:
            self.injected_water += (m - self._dry[new]).sum()
            self.injected_heat += self._enthalpy(new).sum()

    @_on_solver_stream
    def register_injection(self):
        self._extend()
        self._project()

    def _project(self):
        s = self.solver
        wp.launch(
            project_enthalpy,
            dim=s.n_particles,
            device=s.device,
            inputs=[s.mpm_state, s.mpm_model, s.rigid_bodies, 0.0, 0.0],
        )

    def _enthalpy(self, ids):
        a, model = self.solver.mpm_state, self.solver.mpm_model
        cp = self._get(model.specific_heat, ids) * self.scale
        theta = self._get(a.particle_theta, ids)
        u = self._get(a.particle_U, ids)
        latent = self._get(model.latent_heat, ids)
        return self._mass[ids] * cp * (theta - T0) + (u - latent) * self.scale + self._roundoff[ids]

    @_on_solver_stream
    def budget(self):
        water = (self._mass - self._dry).sum()
        vapor = self.air.water.sum()
        heat = self._enthalpy(slice(None)).sum() + self.air.heat.sum()
        return dict(
            condensed_water_kg=float(water),
            vapor_kg=float(vapor),
            water_kg=float(water + vapor),
            enthalpy_J=float(heat),
            evaporated_kg=float(self.evaporated),
            condensed_kg=float(self.condensed),
            injected_kg=float(self.injected_water),
            injected_J=float(self.injected_heat),
            supplied_J=float(self.external_heat),
        )

    @_on_solver_stream
    def add_heat(self, joules):
        """Add signed energy per particle and equilibrate the fusion buffers."""
        a = self.solver.mpm_state
        if self.cuda:
            q = self.xp.as_tensor(joules, device=self.device, dtype=self.xp.float64).expand_as(
                self._mass
            )
        else:
            q = np.broadcast_to(np.asarray(joules, dtype=float), self._mass.shape)
        if not self.xp.isfinite(q).all():
            raise ValueError("Heat input must be finite")
        c = self._mass * self._view(self.solver.mpm_model.specific_heat) * self.scale
        target = self._get(a.particle_theta, slice(None)) + (q + self._roundoff) / c
        value = self._float(target)
        self._roundoff[:] = (target - value) * c
        self.external_heat += q.sum()
        self._put(a.particle_theta, slice(None), value)
        self._project()

    @_on_solver_stream
    def step(self, dt):
        self._extend()
        s = self.solver
        a = s.mpm_state
        active = self._view(a.particle_selection) == 0
        volumes = self._view(a.particle_vol)
        if self.interface is None:
            self._area[:] = volumes ** (2 / 3) * ((self._view(a.particle_bc) == 1) & active)
        elif self.cuda:
            self._area = self.interface(
                self._view(a.particle_x), volumes, time=s.time, active=active
            )
        else:
            self._area.fill(0.0)
            self._area[active] = self.interface(
                a.particle_x.numpy()[active], volumes[active], time=s.time
            )
        self._area *= self.config.area_scale
        if not self.needs_caps:
            self._put(a.particle_bc, slice(None), self._area > 0)
        ids = self._area.nonzero(as_tuple=True)[0] if self.cuda else np.flatnonzero(self._area)
        if len(ids):
            self._exchange(ids, dt, self._area[ids])
        self.air.advance(dt)

    def _exchange(self, ids, dt, area):
        a, model = self.solver.mpm_state, self.solver.mpm_model
        xp = self.xp
        m = self._mass[ids]
        cp = self._get(model.specific_heat, ids) * self.scale
        tm = self._get(model.m_theta, ids)
        t = self._get(a.particle_theta, ids)
        v = self._get(a.particle_v, ids)
        u = self._get(a.particle_U, ids)
        f = self._get(model.latent_heat, ids)
        liquid = (self._view(model.material)[ids] == 6) & (t >= float(np.float32(T0)))
        available = xp.where(liquid, (m - self._dry[ids]).clip(0, None), -1)
        capacity = m * cp
        old_h = capacity * (t - T0) + (u - f) * self.scale + self._roundoff[ids]

        def energy_limit(q):
            frozen = cp * (tm - T0) - self._fusion[ids]
            expense = LV + CPV * (t - T0) - frozen
            if ((expense <= 0) & liquid).any():
                raise ValueError("Check specific heat, heat_scale and melting temperature")
            # A finite material point must survive. The normal thermal bound is stricter.
            return xp.minimum(m * 0.99, (old_h - q - m * frozen) / xp.where(liquid, expense, 1))

        flux = self.air.exchange(
            dt, self._view(a.particle_x)[ids], v, t, area, m, capacity, available, energy_limit
        )
        self.evaporated += flux.mass.clip(0, None).sum()
        self.condensed += (-flux.mass).clip(0, None).sum()
        after = m - flux.mass
        self._mass[ids] = after
        h = old_h - flux.heat
        new_v = (m[:, None] * v - flux.momentum) / after[:, None]
        new_f = self._float(self._fusion[ids] * after / self.scale)
        new_u = self._float(u / f * new_f)
        # Supply the exchange as a sensible increment, then invoke the same latent
        # projection as the mechanical substeps. Retain sub-ulp increments between frames.
        buffer = ((new_u.double() if self.cuda else new_u.astype(float)) - new_f) * self.scale
        new_t = self._float(T0 + (h - buffer) / (after * cp))
        self._roundoff[ids] = (
            h - buffer - after * cp * ((new_t.double() if self.cuda else new_t.astype(float)) - T0)
        )

        def scatter(field, values):
            self._put(field, ids, values)

        scatter(a.particle_mass, after)
        scatter(a.particle_vol, after / self._view(a.particle_density)[ids])
        scatter(a.particle_v, new_v)
        scatter(model.latent_heat, new_f)
        scatter(a.particle_U, new_u)
        scatter(a.particle_theta, new_t)
        self._project()

    @_on_solver_stream
    def snapshot(self):
        return dict(
            exchange_area_m2=_host(self._area).copy(),
            water_kg=_host(self.air.water).copy(),
            temperature_K=_host(self.air.temperature).copy(),
            enthalpy_J=_host(self.air.heat).copy(),
            momentum=_host(self.air.momentum).copy(),
            dx_m=self.air.dx,
            dry_kg_per_cell=self.air.dry,
            mass_kg=_host(self._mass).copy(),
            dry_particle_kg=_host(self._dry).copy(),
            volume_m3=self.solver.mpm_state.particle_vol.numpy().copy(),
            latent_buffer_J=self.solver.mpm_state.particle_U.numpy().astype(float) * self.scale,
            fusion_J=_host(self._mass * self._fusion),
            roundoff_J=_host(self._roundoff).copy(),
        )
