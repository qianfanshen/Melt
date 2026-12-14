"""Unknown parameters: search-space encoding and where each value goes in a scene."""

import copy
from dataclasses import dataclass

import numpy as np

# Names used in the paper's configs -> location in the scene. "objects.*" applies to every object;
# "colliders[dish]" to every collider of that type. Any other dotted path can be given as `target`.
ALIASES = {
    "theta": "objects.*.material.theta",
    "latent_heat": "objects.*.material.latent_heat",
    "thermal_conductivity": "objects.*.material.thermal_conductivity",
    "bottom_coeff": "boundary_conditions.bottom_temperature.bottom_coeff",
    "convec_coeff": "mpm_settings.convec_coeff",
    "viscos_coeff": "mpm_settings.viscos_coeff",
    "gravity_x": "mpm_settings.gravity.0",
    "gravity_y": "mpm_settings.gravity.1",
    "radiation_coeff": "boundary_conditions.radiation.eps_rad",
    "heat_src_pos_x": "boundary_conditions.radiation.pos.0",
    "heat_src_pos_y": "boundary_conditions.radiation.pos.1",
    "heat_src_pos_z": "boundary_conditions.radiation.pos.2",
    "friction_fluid": "boundary_conditions.colliders[dish].friction_fluid",
    "film_h": "boundary_conditions.colliders[dish].film_h",
}


@dataclass
class ParamSpec:
    """One unknown. `scale` is the search space: "lin", "log" (base 10) or "logit"."""

    name: str
    lo: float
    hi: float
    init: float
    scale: str = "lin"
    cma_std_scale: float = 0.25
    target: str | None = None

    @classmethod
    def from_dict(cls, d):
        return cls(
            d["name"],
            float(d["lo"]),
            float(d["hi"]),
            float(d["init"]),
            d.get("scale", "lin"),
            float(d.get("cma_std_scale", 0.25)),
            d.get("target"),
        )

    @property
    def path(self):
        if self.target:
            return self.target
        if self.name not in ALIASES:
            raise KeyError(f"Parameter {self.name!r} needs a 'target' path")
        return ALIASES[self.name]

    def _fwd(self, v):
        if self.scale == "log":
            return np.log10(v)
        if self.scale == "logit":
            v = np.clip(v, 1e-12, 1 - 1e-12)
            return np.log(v / (1 - v))
        if self.scale == "lin":
            return v
        raise ValueError(f"Unknown scale {self.scale!r}")

    def _inv(self, x):
        if self.scale == "log":
            return 10.0**x
        if self.scale == "logit":
            return 1.0 / (1.0 + np.exp(-x))
        return x


class ParamCodec:
    """Maps physical values to the CMA-ES search vector and back (clipped to the bounds)."""

    def __init__(self, specs):
        self.specs = list(specs)

    def initial(self):
        """(x0, lower bounds, upper bounds) in search space."""
        x0 = np.array([s._fwd(s.init) for s in self.specs], dtype=float)
        lo = np.array([s._fwd(s.lo) for s in self.specs], dtype=float)
        hi = np.array([s._fwd(s.hi) for s in self.specs], dtype=float)
        return x0, lo, hi

    def stds(self):
        _, lo, hi = self.initial()
        return np.array([s.cma_std_scale for s in self.specs]) * (hi - lo)

    def decode(self, x):
        return {s.name: float(np.clip(s._inv(x[i]), s.lo, s.hi)) for i, s in enumerate(self.specs)}

    def encode(self, values):
        return np.array([s._fwd(values[s.name]) for s in self.specs], dtype=float)


def _set(node, keys, value):
    key, rest = keys[0], keys[1:]
    if key == "*":
        for item in node:
            _set(item, rest, value)
        return
    if key.endswith("]"):  # colliders[dish]
        name, kind = key[:-1].split("[")
        hits = [c for c in node.get(name, []) if c.get("type") == kind]
        if not hits:
            raise KeyError(f"No {kind!r} entry in {name!r}")
        for item in hits:
            _set(item, rest, value)
        return
    if isinstance(node, list):
        if rest:
            _set(node[int(key)], rest, value)
        else:
            node[int(key)] = value
        return
    if not rest:
        node[key] = value
        return
    if key not in node:
        node[key] = [0.0, 0.0, -9.8] if key == "gravity" else {}
    _set(node[key], rest, value)


def apply_params(scene, specs, values):
    """Copy of `scene` with each parameter value written to its location."""
    out = copy.deepcopy(scene)
    for s in specs:
        if s.name in values:
            _set(out, s.path.split("."), float(values[s.name]))
    return out
