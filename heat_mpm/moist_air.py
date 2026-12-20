"""Conservative humid air and liquid-surface fluxes. SI units throughout, see MODEL.md."""

from dataclasses import dataclass, fields

import numpy as np

T0 = 273.15
RV = 461.52
LV = 2_500_900.0
CPV = 1850.0
CPA = 1005.0


def saturation_pressure(temperature):
    """IAPWS saturation pressure in Pa. Extend the triple point by 0.01 K to T0."""
    if hasattr(temperature, "is_cuda"):
        import torch as xp

        t = temperature.double()
    else:
        xp = np
        t = np.asarray(temperature, dtype=float)
    if not xp.all((t >= T0) & (t < 647.096)):
        raise ValueError("Liquid saturation requires 273.15 <= T < 647.096 K")
    x = 1 - t / 647.096
    exponent = (
        -7.85951783 * x
        + 1.84408259 * x**1.5
        - 11.7866497 * x**3
        + 22.6807411 * x**3.5
        - 15.9618719 * x**4
        + 1.80122502 * x**7.5
    )
    return 22.064e6 * xp.exp(647.096 / t * exponent)


@dataclass(frozen=True)
class AirConfig:
    cells: int = 16
    temperature: float = 293.15
    relative_humidity: float = 0.5
    dry_density: float = 1.2
    mass_transfer: float = 0.01
    heat_transfer: float = 8.0
    drag: float = 0.01
    diffusivity: float = 2.5e-5
    gravity: float = 9.81
    water_fraction: float = 1.0
    activity: float = 1.0
    area_scale: float = 1.0
    heat_scale: float = 1.0
    fusion_heat: float | None = None
    interface: str = "caps"
    thermal_pic: float = 0.0
    evaporation: bool = True
    backend: str = "auto"
    horizontal_diffusivity: float = 0.0

    def __post_init__(self):
        if not isinstance(self.cells, int) or not 2 <= self.cells <= 128:
            raise ValueError("cells must be an integer in [2,128]")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "evaporation":
                if type(value) is not bool:
                    raise ValueError("moist_air.evaporation must be boolean")
                continue
            if field.name == "backend":
                if value not in ("auto", "cpu", "cuda"):
                    raise ValueError("moist_air.backend must be auto, cpu or cuda")
                continue
            if field.name == "interface":
                if value not in ("caps", "exterior"):
                    raise ValueError("Unknown moist-air interface")
                continue
            if field.name == "fusion_heat":
                if value is None:
                    continue
                if value <= 0:
                    raise ValueError("fusion_heat must be positive in J/kg")
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field.name}")
        if self.thermal_pic > 1.0:
            raise ValueError("thermal_pic must be in [0,1]")
        if not 0 < self.water_fraction <= 1 or not 0 < self.activity <= 1:
            raise ValueError("water_fraction and activity must be in (0,1]")
        if min(self.area_scale, self.dry_density, self.heat_scale) <= 0:
            raise ValueError("area_scale, dry_density and heat_scale must be positive")
        if not 200 <= self.temperature < 373.15:
            raise ValueError("Initial gas temperature must be in [200,373.15) K")


@dataclass
class Transfer:
    """Signed gas gains per surface particle, before gas transport."""

    mass: np.ndarray
    heat: np.ndarray
    momentum: np.ndarray


def neighbors(axis):
    left = [slice(None)] * 3
    right = left.copy()
    left[axis], right[axis] = slice(None, -1), slice(1, None)
    return tuple(left), tuple(right)


class MoistAir:
    xp = np

    def __init__(self, cfg, length):
        self.cfg = cfg
        n = cfg.cells
        self.dx = length / n
        self.volume = self.dx**3
        self.dry = cfg.dry_density * self.volume
        self.state = np.zeros((n, n, n, 5), dtype=float)
        self.water = self.state[..., 0]
        self.heat = self.state[..., 1]
        self.momentum = self.state[..., 2:]
        t = cfg.temperature
        # Below freezing specify initial RH relative to ice (Murphy & Koop, 2005).
        ps = (
            saturation_pressure(t)
            if t >= T0
            else np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)
        )
        p = cfg.relative_humidity * ps
        self.water.fill(p * self.volume / (RV * cfg.temperature))
        self.initial_mixing = self.water.flat[0] / self.dry
        self.heat[:] = self.water * LV + self.capacity * (cfg.temperature - T0)
        mode = -4 * np.sin(np.arange(n) * np.pi / (2 * n)) ** 2
        self.eigen = mode[:, None, None] + mode[None, :, None] + mode[None, None, :]
        self.eigen[0, 0, 0] = 1.0

    @property
    def capacity(self):
        return self.dry * CPA + self.water * CPV

    @property
    def temperature(self):
        return T0 + (self.heat - LV * self.water) / self.capacity

    @property
    def velocity(self):
        return self.momentum / (self.dry + self.water[..., None])

    def _groups(self, x):
        ijk = np.clip((x / self.dx).astype(int), 0, self.cfg.cells - 1)
        cell = np.ravel_multi_index(ijk.T, self.water.shape)

        def group(a):
            return np.bincount(cell, weights=a, minlength=self.water.size)

        return cell, group

    def exchange(
        self, dt, x, velocity, temperature, area, mass, capacity, available_water, energy_limit
    ):
        """Group by cell. All arrays use the same surface-particle ordering.

        area is the exposed area. Only liquid sites receive nonzero available_water.
        A negative value marks a solid site, which still exchanges heat and impulse.
        energy_limit is the mass that can evaporate before the particle freezes.
        """
        cfg = self.cfg
        xp = self.xp
        cell, group = self._groups(x)

        def share(a):
            return group(a)[cell]

        mv = self.water.ravel()[cell]
        cg = self.capacity.ravel()[cell]
        tg = self.temperature.ravel()[cell]
        vg = self.velocity.reshape(-1, 3)[cell]
        mg = self.dry + mv

        # Implicit sensible/drag relaxation with the shared air cell as one node.
        def relax(rate, local, gas, difference):
            coupling = rate / (1 + rate / local)
            change = share(coupling * difference) / (gas + share(coupling))
            return coupling * (difference - change)

        q = relax(dt * cfg.heat_transfer * area, capacity, cg, temperature - tg)
        impulse = xp.column_stack(
            [relax(dt * cfg.drag * area, mass, mg, velocity[:, i] - vg[:, i]) for i in range(3)]
        )
        if cfg.evaporation and cfg.mass_transfer:
            liquid = available_water >= 0
            ts = temperature.clip(T0, None)
            surface = xp.where(liquid, ts, T0)
            target = cfg.activity * saturation_pressure(surface)
            pressure = mv * RV * tg / self.volume
            k = dt * area * cfg.mass_transfer * liquid / (RV * (ts + tg) * 0.5)
            slope = (cfg.activity * saturation_pressure(surface + 0.01) - target) / 0.01
            k /= 1 + k * slope * LV / capacity
            factor = RV * tg / self.volume
            dp = factor * share(k * (target - pressure)) / (1 + factor * share(k))
            dm = k * (target - pressure - dp)
            cap = xp.minimum(available_water, energy_limit(q)).clip(0, None)
            dm = xp.minimum(dm, cap)
            demand = share((-dm).clip(0, None))
            dm *= xp.where(dm < 0, (mv / demand.clip(1e-300, None)).clip(None, 1.0), 1.0)
        else:
            dm = xp.zeros_like(mass)
        donor = xp.where(dm >= 0, temperature, tg)
        heat = q + dm * (LV + CPV * (donor - T0))
        impulse += dm[:, None] * xp.where((dm >= 0)[:, None], velocity, vg)
        delta = xp.column_stack([group(dm), group(heat), *(group(a) for a in impulse.T)])
        self.state += delta.reshape(self.state.shape)
        if (self.water.min() < -1e-14) | (~xp.isfinite(self.state).all()):
            raise FloatingPointError("Invalid gas inventory")
        self.water[:] = self.water.clip(0, None)
        return Transfer(dm, heat, impulse)

    def project(self):
        """Discrete Neumann projection of face fluxes on a closed, uniform box."""

        u = self.velocity
        faces = []
        divergence = self.xp.zeros_like(self.water)
        for axis in range(3):
            lo, hi = neighbors(axis)
            speed = (u[lo][..., axis] + u[hi][..., axis]) * 0.5
            faces.append(speed)
            divergence[lo] += speed
            divergence[hi] -= speed
        phi = self._poisson(divergence)
        for axis, speed in enumerate(faces):
            lo, hi = neighbors(axis)
            grad = phi[hi] - phi[lo]
            speed -= grad
            u[lo][..., axis] -= 0.5 * grad
            u[hi][..., axis] -= 0.5 * grad
        self.momentum[:] = u * (self.dry + self.water[..., None])
        return faces

    def _poisson(self, divergence):
        from scipy.fft import dctn, idctn

        rhs = dctn(divergence, workers=1)
        rhs[0, 0, 0] = 0
        return idctn(rhs / self.eigen, workers=1)

    def advance(self, dt):
        """Closed-box transport. Pressure and gravity can change total momentum."""
        cfg = self.cfg
        remaining = dt
        for _ in range(10000):
            if remaining <= dt * 1e-12:
                return
            buoyancy = cfg.gravity * (
                (self.temperature - cfg.temperature) / cfg.temperature
                + 0.61 * (self.water / self.dry - self.initial_mixing)
            )
            faces = self.project()
            rate = (6 * cfg.diffusivity + 4 * cfg.horizontal_diffusivity) / self.dx**2 + 2 * float(
                sum(abs(face).max() for face in faces)
            ) / self.dx
            step = min(remaining, 0.85 / max(rate, 1e-15))
            delta = self.xp.zeros_like(self.state)
            for axis, speed in enumerate(faces):
                lo, hi = neighbors(axis)
                left, right = self.state[lo], self.state[hi]
                adv = speed.clip(0, None)[..., None] * left + speed.clip(None, 0)[..., None] * right
                diffusivity = cfg.diffusivity + (cfg.horizontal_diffusivity if axis < 2 else 0.0)
                flux = step / self.dx * (adv + diffusivity / self.dx * (left - right))
                delta[lo] -= flux
                delta[hi] += flux
            self.state += delta
            self.momentum[..., 2] += step * self.dry * buoyancy
            remaining -= step
        raise FloatingPointError("Moist air CFL budget exhausted")
