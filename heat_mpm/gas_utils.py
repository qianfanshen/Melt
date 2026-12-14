"""Vapour (gas phase) produced by evaporation of warm liquid.

Coupling with the MPM solver
----------------------------
* liquid -> gas (in the solver): free-surface liquid particles warmer than
  ``T_evap`` lose heat at ``evap_coeff * A_p * (theta - T_evap)`` (see
  ``calculate_heat_flux``). The removed energy is accumulated per particle in
  ``particle_Ub``.
* gas source (here): every frame the accumulated energy is converted into
  vapour parcels (one parcel per ``energy_per_parcel``), released at the
  emitting particle with that particle's temperature, and the accumulator is
  reset.

The vapour itself is a light Lagrangian parcel system: Boussinesq buoyancy
from its temperature excess over the ambient air, linear drag, a small
divergence-free turbulent velocity, and entrainment cooling towards ambient.
A parcel condenses out (is removed) once its excess temperature drops below
``min_excess``. Parcels do not push the liquid back (one-way in momentum,
two-way in energy through the evaporative cooling term).
"""

import os

import numpy as np
import torch


class VaporSystem:
    def __init__(self, cfg, dx, seed=0):
        self.cfg = cfg
        self.dx = dx
        self.rng = np.random.default_rng(seed)
        self.T_air = float(cfg.get("T_air", 298.0))
        self.energy_per_parcel = float(cfg["energy_per_parcel"])
        self.max_parcels = int(cfg.get("max_parcels", 400000))
        self.max_spawn_per_frame = int(cfg.get("max_spawn_per_frame", 4000))
        self.buoyancy = float(cfg.get("buoyancy", 60.0))  # accel per unit (dT / T_air), sim units
        self.drag = float(cfg.get("drag", 6.0))  # 1/s
        self.cool_rate = float(cfg.get("cool_rate", 2.0))  # 1/s entrainment cooling
        self.turbulence = float(cfg.get("turbulence", 0.15))  # velocity amplitude
        self.turb_scale = float(cfg.get("turbulence_scale", 9.0))
        self.spread = float(cfg.get("spread", 0.25))  # lateral random walk, units/sqrt(s)
        self.min_excess = float(cfg.get("min_excess", 1.5))
        self.lifetime = float(cfg.get("lifetime", 1.2))
        self.v0 = float(cfg.get("initial_speed", 0.15))
        self.max_emit_speed = float(cfg.get("max_emit_speed", 0.0))
        self.top_surface_only = bool(cfg.get("top_surface_only", True))
        self.lim = cfg.get("domain", [0.02, 0.98])
        self.pos = np.zeros((0, 3), np.float32)
        self.vel = np.zeros((0, 3), np.float32)
        self.theta = np.zeros((0,), np.float32)
        self.age = np.zeros((0,), np.float32)
        self.residual = 0.0
        self.last_energy = 0.0
        self.total_spawned = 0
        # random phases of the analytic curl-noise field
        self._ph = self.rng.uniform(0, 2 * np.pi, size=(3, 3)).astype(np.float32)

    def evaporate_moisture(self, solver, dt):
        """Operator-split surface evaporation for a liquid containing finite water."""
        state, model = solver.mpm_state, solver.mpm_model
        mass = state.particle_mass.numpy()
        volume = state.particle_vol.numpy()
        theta = state.particle_theta.numpy()
        if not hasattr(self, "dry_mass"):
            self.dry_mass = np.empty(0, dtype=mass.dtype)
        if len(mass) > len(self.dry_mass):
            fresh = mass[len(self.dry_mass) :] * (1.0 - self.cfg["water_mass_fraction"])
            self.dry_mass = np.concatenate((self.dry_mass, fresh))
        exposed = (
            (state.particle_bc.numpy() == 1)
            & (model.material.numpy() == 6)
            & (state.particle_selection.numpy() == 0)
        )
        excess = np.maximum(theta - self.cfg["T_evap"], 0.0)
        heat_capacity = model.specific_heat.numpy() * mass
        requested = dt * self.cfg["evap_coeff"] * volume ** (2.0 / 3.0) * excess * exposed
        latent = self.cfg["water_latent_heat"]
        energy = np.minimum(
            requested,
            np.minimum(excess * heat_capacity, np.maximum(0.0, mass - self.dry_mass) * latent),
        )
        removed = energy / latent
        self.liquid_volume = volume * (1.0 - removed / np.maximum(mass, 1.0e-20))
        state.particle_vol.assign(self.liquid_volume)
        state.particle_mass.assign(mass - removed)
        state.particle_theta.assign(theta - energy / np.maximum(heat_capacity, 1.0e-20))
        state.particle_Ub.assign(energy)

    def spawn_from_solver(self, mpm_solver):
        """Convert the evaporated energy accumulated on the particles into parcels."""
        ub = mpm_solver.mpm_state.particle_Ub.numpy()
        idx = np.nonzero(ub > 0.0)[0]
        if idx.size == 0:
            return 0
        if self.max_emit_speed > 0.0:
            # visible vapour is released from the settled liquid surface only; the fast
            # pouring stream still loses the heat but its vapour is not tracked
            sp = np.linalg.norm(mpm_solver.mpm_state.particle_v.numpy()[idx], axis=1)
            idx = idx[sp < self.max_emit_speed]
            if idx.size == 0:
                mpm_solver.mpm_state.particle_Ub.zero_()
                return 0
        if self.top_surface_only and idx.size > 0:
            # release only from the upward-facing free surface (not from wetted walls)
            xa = mpm_solver.mpm_state.particle_x.numpy()
            n = 128
            ci = np.clip((xa[:, 0] * n).astype(int), 0, n - 1) * n + np.clip(
                (xa[:, 1] * n).astype(int), 0, n - 1
            )
            top = np.full(n * n, -1.0, np.float32)
            np.maximum.at(top, ci[ub > 0.0], xa[ub > 0.0, 2])
            idx = idx[xa[idx, 2] > top[ci[idx]] - 2.0 * self.dx]
            if idx.size == 0:
                mpm_solver.mpm_state.particle_Ub.zero_()
                return 0
        e = ub[idx].astype(np.float64)
        self.last_energy = float(e.sum())
        total = e.sum() + self.residual
        n = int(total / self.energy_per_parcel)
        n = min(n, self.max_spawn_per_frame, self.max_parcels - len(self.pos))
        self.residual = min(total - n * self.energy_per_parcel, self.energy_per_parcel)
        # reset the accumulator on the device
        mpm_solver.mpm_state.particle_Ub.zero_()
        if n <= 0:
            return 0
        pick = self.rng.choice(idx, size=n, p=e / e.sum())
        x = mpm_solver.mpm_state.particle_x.numpy()[pick]
        th = mpm_solver.mpm_state.particle_theta.numpy()[pick]
        jit = self.rng.normal(0, 0.35 * self.dx, size=(n, 3)).astype(np.float32)
        jit[:, 2] = np.abs(jit[:, 2]) + 0.8 * self.dx  # release just above the surface
        v = np.zeros((n, 3), np.float32)
        v[:, 2] = self.v0 * self.rng.uniform(0.6, 1.4, size=n)
        self.pos = np.concatenate([self.pos, (x + jit).astype(np.float32)])
        self.vel = np.concatenate([self.vel, v])
        self.theta = np.concatenate([self.theta, th.astype(np.float32)])
        self.age = np.concatenate([self.age, np.zeros(n, np.float32)])
        self.total_spawned += n
        return n

    def _turbulent_velocity(self, x, t):
        """Analytic divergence-free field (curl of a sinusoidal vector potential)."""
        k = self.turb_scale
        p = self._ph
        w = 3.0 * t
        # curl(A) with analytic derivatives
        dAz_dy = -np.sin(k * x[:, 0] + p[2, 0] + 0.7 * w) * np.sin(k * x[:, 1] + p[2, 1])
        dAy_dz = np.cos(k * x[:, 2] + p[1, 0] + 1.3 * w) * np.cos(k * x[:, 0] + p[1, 1])
        dAx_dz = -np.sin(k * x[:, 1] + p[0, 0] + w) * np.sin(k * x[:, 2] + p[0, 1])
        dAz_dx = np.cos(k * x[:, 0] + p[2, 0] + 0.7 * w) * np.cos(k * x[:, 1] + p[2, 1])
        dAy_dx = -np.sin(k * x[:, 2] + p[1, 0] + 1.3 * w) * np.sin(k * x[:, 0] + p[1, 1])
        dAx_dy = np.cos(k * x[:, 1] + p[0, 0] + w) * np.cos(k * x[:, 2] + p[0, 1])
        return np.stack([dAz_dy - dAy_dz, dAx_dz - dAz_dx, dAy_dx - dAx_dy], 1).astype(np.float32)

    def step(self, dt, t, n_sub=4):
        if len(self.pos) == 0:
            return
        h = dt / n_sub
        for _ in range(n_sub):
            excess = self.theta - self.T_air
            acc = np.zeros_like(self.vel)
            acc[:, 2] = self.buoyancy * excess / self.T_air
            u_t = (
                self.turbulence
                * self._turbulent_velocity(self.pos, t)
                * np.clip(self.age / 0.1, 0.0, 1.0)[:, None]
            )
            # implicit drag towards the turbulent carrier velocity
            self.vel = (self.vel + h * (acc + self.drag * u_t)) / (1.0 + h * self.drag)
            self.pos += h * self.vel
            self.pos[:, :2] += (
                self.spread
                * np.sqrt(h)
                * self.rng.normal(size=(len(self.pos), 2)).astype(np.float32)
            )
            self.theta = self.T_air + excess * np.exp(-self.cool_rate * h)
            self.age += h
            t += h
        lo, hi = self.lim
        alive = (
            ((self.theta - self.T_air) > self.min_excess)
            & (self.age < self.lifetime)
            & (self.pos > lo).all(1)
            & (self.pos < hi).all(1)
        )
        if not alive.all():
            self.pos, self.vel, self.theta, self.age = (
                self.pos[alive],
                self.vel[alive],
                self.theta[alive],
                self.age[alive],
            )

    def save(self, out_dir, cnt):
        os.makedirs(out_dir, exist_ok=True)
        data = np.concatenate([self.pos, self.theta[:, None], self.age[:, None]], 1).astype(
            np.float32
        )
        if hasattr(self, "liquid_volume"):
            volume_dir = os.path.join(os.path.dirname(out_dir), "volume")
            os.makedirs(volume_dir, exist_ok=True)
            np.save(os.path.join(volume_dir, f"{cnt:04d}.npy"), self.liquid_volume)
        torch.save(torch.from_numpy(data), os.path.join(out_dir, f"{cnt:04d}.pt"))


def setup_vapor(config, mpm_solver):
    """Enable evaporation in the solver and return the parcel system (or None)."""
    cfg = dict(config.get("gas", {}))
    if not cfg.get("enabled", False):
        return None
    cfg.setdefault("T_evap", cfg.get("T_air", 298.0))
    cfg.setdefault("evap_coeff", 50.0)
    mpm_solver.mpm_model.evap_coeff = float(cfg["evap_coeff"])
    if "water_mass_fraction" in cfg:
        if not (0 < cfg["water_mass_fraction"] < 1 and cfg["water_latent_heat"] > 0):
            raise ValueError(
                "Finite moisture needs a positive latent heat and a mass fraction in (0,1)"
            )
        mpm_solver.mpm_model.evap_coeff = 0.0  # heat and mass are exchanged together
    mpm_solver.mpm_model.T_evap = float(cfg.get("T_evap", cfg.get("T_air", 298.0)))
    return VaporSystem(cfg, mpm_solver.mpm_model.dx)
