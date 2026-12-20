"""Stateful simulation and independent CPU snapshots."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .scene import initialize_objects, load_config, positive_int


@dataclass(frozen=True)
class Frame:
    """Particle data after a full thermal frame. Array storage is independent of Warp."""

    index: int
    time: float
    positions: np.ndarray
    velocities: np.ndarray
    temperatures: np.ndarray
    phases: np.ndarray
    material_ids: np.ndarray
    gas_positions: np.ndarray | None = None
    gas_temperatures: np.ndarray | None = None

    moist_air: dict | None = None

    @property
    def active(self):
        return self.material_ids != 9


class Simulation:
    """Build one solver from a mapping or JSON path. No output is written by default."""

    def __init__(self, config, *, device=None, check_finite=False):
        self.config = load_config(config)
        from . import boundaries, extras
        from .gas_utils import setup_vapor
        from .mpm_solver_warp_heat import MPM_Heat_Simulator_WARP

        settings = self.config.get("mpm_settings", {})
        self.bc = self.config.get("boundary_conditions", {})
        self.schedule = self.config.get("simulation", {})
        self.dt = self.schedule.get("substep_dt", 2.0e-3)
        self.dynamics_dt = self.schedule.get("substep_dyn_dt", 2.0e-5)
        self.max_frames = self.schedule.get("sub_frame", 250)
        self.frame_count = 0
        self._liquid_hold = 0
        self._stopped = False
        self._rng = np.random.default_rng(0)
        self._air = self.bc.get("air_temperature", {})
        self._sun = self.bc.get("sun_radiation", {})
        climate = self.config.get("climate_schedule", {})
        self._climate_keys = sorted(climate.get("keyframes", []), key=lambda k: k["time"])
        self._sun_keys = sorted(self._sun.get("keyframes", []), key=lambda k: k["time"])
        self._motion = settings.get("prescribed_translation")
        self._emitter = self.config.get("emitter", {})
        self._emit_rng = np.random.RandomState(self._emitter.get("seed"))
        self.device = device or settings.get("device", "cuda:0")
        limit = settings.get("grid_lim", 1.0)
        self._gravity = settings.get("gravity", [0.0, 0.0, -9.8 * limit])
        self.solver = s = MPM_Heat_Simulator_WARP(
            n_grid=settings.get("n_grid", 256),
            grid_lim=limit,
            device=self.device,
            T_air=self._air["theta_value"] if self._air.get("enabled") else 0.0,
        )
        s.check_finite = check_finite
        self._offsets, bottom = initialize_objects(s, self.config["objects"], limit)
        if self.config.get("latent_over_c") is not None:
            # Known material: latent heat per unit mass given as L / c (kelvin; ice 334/2.1 = 159),
            # converted to the solver's per-particle energy threshold.
            m = s.mpm_state.particle_mass.numpy()
            c = s.mpm_model.specific_heat.numpy()
            s.mpm_model.latent_heat.assign(
                (float(self.config["latent_over_c"]) * c * m).astype(np.float32)
            )
        self._restore_melt_points()
        if "particle_bed" in self.bc:
            extras.attach_bed(s, **self.bc["particle_bed"])
        if "tempered_shell" in self.bc:
            extras.attach_shell(s, self._offsets[1], **self.bc["tempered_shell"])
        if "rigid_ice" in self.bc:
            extras.attach_ice(s, **self.bc["rigid_ice"])
        if settings.get("sparse_heat"):
            extras.use_sparse_heat(s)
        boundaries.configure_model(s, settings, self.config)
        self._sun_bc = boundaries.configure_heat(s, self.bc, bottom)
        boundaries.configure_contact(s, self.bc, bottom)
        self.vapor = setup_vapor(self.config, s)
        self.water = None
        if "moist_air" in self.config:
            from .coupling import CoupledWater

            self.water = CoupledWater(self, limit)

    def _restore_melt_points(self):
        # Runtime insertion resets the material defaults for all particle ranges.
        if "moist_air" in self.config:
            melt = self.solver.mpm_model.m_theta
            values = melt.numpy().copy()
            for i, obj in enumerate(self.config["objects"]):
                values[self._offsets[i] : self._offsets[i + 1]] = obj["material"].get(
                    "melt_temperature", 273.15
                )
            values[self._offsets[-1] :] = self._emitter.get("material", {}).get(
                "melt_temperature", 273.15
            )
            melt.assign(values)
            return
        ranges = [
            (self._offsets[i], self._offsets[i + 1], obj["material"]["melt_temperature"])
            for i, obj in enumerate(self.config["objects"])
            if "melt_temperature" in obj["material"]
        ]
        emit_melt = self._emitter.get("material", {}).get("melt_temperature")
        if not ranges and emit_melt is None:
            return
        melt = self.solver.mpm_model.m_theta
        values = melt.numpy().copy()
        for lo, hi, t in ranges:
            values[lo:hi] = t
        if emit_melt is not None:
            values[self._offsets[-1] :] = emit_melt
        melt.assign(values)

    def _emit(self):
        from .extras import emit

        spec = self._emitter
        interval = spec.get("emit_interval", 5)
        s = self.solver
        if self.frame_count % interval or not spec.get(
            "emit_start_time", 0.0
        ) <= s.time <= spec.get("emit_end_time", 10.0):
            return
        x, vol, v = emit(
            spec, s.mpm_model.dx, time=s.time, period=self.dt * interval, rng=self._emit_rng
        )
        if len(x):
            if self.water is not None and self.water.cuda:
                from .cuda_emitter import append_particles

                append_particles(s, x, v, vol, spec["material"])
            else:
                s.add_particles_runtime(x, vol, spec["material"], v=v)
                self._restore_melt_points()
            if self.water is not None:
                self.water.register_injection()

    @property
    def finished(self):
        return self._stopped or self.frame_count >= self.max_frames

    def advance(self):
        """Advance a frame in place, without exporting a CPU snapshot."""
        from .effects import move_pan, remove_liquid, update_environment

        if self.finished:
            raise StopIteration("Simulation finished")
        s = self.solver
        update_environment(s, self._climate_keys, self._sun_bc, self._sun_keys, self._sun)
        if self._motion:
            move_pan(s, self._motion, self._gravity, self.dt)
        if self._emitter.get("enabled"):
            self._emit()
        s.advance_by_dt_heat(
            self.dt,
            self.dynamics_dt,
            alpha=self.bc.get("particles_alpha", 0.4),
            beta=self.bc.get("particles_beta", 50.0),
            boundary=self.water is None or self.water.needs_caps,
            device=self.device,
        )
        if self.water is not None:
            self.water.step(self.dt)
        if hasattr(s, "ice_carving"):
            s.ice_carving.update(s, self.dt, self.device)
        if self._air.get("enabled") and self._air.get("augmpm_dirichlet"):
            # Legacy option pins surface particles after the frame.
            state = s.mpm_state
            theta = state.particle_theta.numpy().copy()
            theta[state.particle_bc.numpy() == 1] = self._air["theta_value"]
            state.particle_theta.assign(theta)
        remove_liquid(
            s,
            self.dt,
            self._rng,
            self.config.get("infiltration", {}),
            self.config.get("evaporation", {}),
        )
        if self.vapor is not None:
            if "water_mass_fraction" in self.vapor.cfg:
                self.vapor.evaporate_moisture(s, self.dt)
            self.vapor.spawn_from_solver(s)
            self.vapor.step(self.dt, s.time)
        self.frame_count += 1
        target = self.schedule.get("stop_liquid_fraction")
        if target is not None:
            fraction = np.mean(s.mpm_model.material.numpy() == 6)
            self._liquid_hold = self._liquid_hold + 1 if fraction >= target else 0
            self._stopped = self._liquid_hold >= self.schedule.get("liquid_hold_frames", 1)

    def snapshot(self) -> Frame:
        """Copy the current state. Index -1 denotes the initial state."""
        s = self.solver
        st = s.mpm_state
        return Frame(
            self.frame_count - 1,
            s.time,
            st.particle_x.numpy().copy(),
            st.particle_v.numpy().copy(),
            st.particle_theta.numpy().copy(),
            st.particle_phase.numpy().copy(),
            s.mpm_model.material.numpy().copy(),
            None if self.vapor is None else self.vapor.pos.copy(),
            None if self.vapor is None else self.vapor.theta.copy(),
            None if self.water is None else self.water.snapshot(),
        )

    def step(self) -> Frame:
        """Advance and return an independent snapshot."""
        self.advance()
        return self.snapshot()

    def frames(self, count=None) -> Iterator[Frame]:
        """Stream up to count additional frames, respecting early stopping."""
        for _ in range(self.max_frames if count is None else positive_int(count, "count")):
            if self.finished:
                return
            yield self.step()


def simulate(config, *, device=None, max_frames=None) -> Iterator[Frame]:
    """Stream an in-memory or file-based scene."""
    return Simulation(config, device=device).frames(max_frames)
