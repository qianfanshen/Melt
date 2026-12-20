"""Load JSON scenes or assemble them from arrays without staging files."""

import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import numpy as np

from .sample_utils import filter_particles_ring_z, filter_particles_ring_z_natural

MATERIAL_IDS = {
    "jelly": 0,
    "metal": 1,
    "sand": 2,
    "foam": 3,
    "snow": 4,
    "plasticine": 5,
    "fluid": 6,
    "bake": 7,
}


def particles(positions, volumes, *, material, velocities=None, temperatures=None, **options):
    """Create an object specification. Volumes and temperatures can be scalars or (N,) arrays."""
    return dict(
        options,
        type="particles",
        positions=positions,
        volumes=volumes,
        material=material,
        velocities=velocities,
        temperatures=temperatures,
    )


def positive(value, name):
    if not isinstance(value, (int, float, np.number)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def positive_int(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_config(source):
    """Read a scene. Relative input paths use the working directory, as in Run.py."""
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf8") as file:
            source = json.load(file)
    if not isinstance(source, Mapping) or not source.get("objects"):
        raise ValueError("A scene requires a nonempty objects list")
    settings = source.get("mpm_settings", {})
    if positive_int(settings.get("n_grid", 256), "n_grid") < 4:
        raise ValueError("n_grid must be at least 4")
    positive(settings.get("grid_lim", 1.0), "grid_lim")
    sim = source.get("simulation", {})
    for key in ("substep_dt", "substep_dyn_dt"):
        positive(sim.get(key, 1), key)
    for key in ("sub_frame", "liquid_hold_frames"):
        positive_int(sim.get(key, 1), key)
    if not 0 <= sim.get("stop_liquid_fraction", 1) <= 1:
        raise ValueError("stop_liquid_fraction must be in [0, 1]")
    emitter = source.get("emitter", {})
    if emitter.get("enabled"):
        positive_int(emitter.get("emit_interval", 5), "emit_interval")
        if emitter.get("type", "circle") not in {
            "circle",
            "spout",
            "pour",
            "pour_parabolic",
            "snowfall",
        }:
            raise ValueError("Unknown emitter type")
        validate_material(emitter.get("material", {}))
        if "rigid_ice" in source.get("boundary_conditions", {}):
            raise ValueError("Rigid ice requires a fixed particle lattice")
    if "moist_air" in source:
        from .moist_air import AirConfig

        air = AirConfig(**source["moist_air"])
        if settings.get("sparse_heat"):
            raise ValueError("moist_air requires the conservative temperature transfer")
        if source.get("latent_over_c") is not None:
            raise ValueError("Use moist_air.fusion_heat in J/kg instead of latent_over_c")
        for key in ("gas", "evaporation", "infiltration"):
            if source.get(key, {}).get("enabled"):
                raise ValueError(f"moist_air replaces {key}. Disable the legacy block")
        bc = source.get("boundary_conditions", {})
        if bc.get("air_temperature", {}).get("augmpm_dirichlet") or bc.get("sun_radiation", {}).get(
            "conv_coeff", 0
        ):
            raise ValueError("Disable prescribed surface air heating to avoid double counting")
        if "rigid_ice" in bc or "tempered_shell" in bc:
            raise ValueError("moist_air does not support projected solid constraints")
        sources = list(source["objects"])
        if emitter.get("enabled"):
            sources.append(emitter)
        for obj in sources:
            mat = obj["material"]
            if obj.get("is_rigid") or mat.get("material_type", "jelly") not in {
                "jelly",
                "snow",
                "fluid",
            }:
                raise ValueError("moist_air supports deformable ice, snow and liquid")
            if mat.get("melt_temperature", 273.15) < 273.15:
                raise ValueError("Surface exchange over supercooled water is unsupported")
            if air.fusion_heat is None:
                positive(mat.get("latent_heat"), "fusion energy per particle")
    gas = source.get("gas", {})
    if gas.get("enabled"):
        positive(gas.get("energy_per_parcel"), "gas.energy_per_parcel")
        if "water_mass_fraction" in gas:
            positive(gas.get("water_latent_heat"), "gas.water_latent_heat")
            if not 0 < gas["water_mass_fraction"] < 1:
                raise ValueError("gas.water_mass_fraction must be in (0,1)")
    for obj in source["objects"]:
        validate_material(obj.get("material", {}))
    return dict(source)


def validate_material(material):
    if material.get("material_type", "jelly") not in MATERIAL_IDS:
        raise ValueError(f"Unknown material_type {material['material_type']!r}")
    for key in ("density", "specific_heat"):
        positive(material.get(key), f"material.{key}")
    if not -1 < material.get("nu", 0) < 0.5:
        raise ValueError("Poisson ratio nu must be between -1 and 0.5 (exclusive)")
    for key in (
        "theta",
        "melt_temperature",
        "E",
        "thermal_conductivity",
        "latent_heat",
        "bulk_modulus",
    ):
        if key in material and not np.isfinite(material[key]):
            raise ValueError(f"material.{key} must be finite")


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _field(value, n, name):
    a = _array(value)
    if a.ndim == 0:
        a = np.full(n, a, dtype=np.float32)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain one finite value per particle")
    return a


def object_arrays(obj, limit):
    kind = obj.get("type", "particles")
    if kind == "from_file":
        x = np.load(obj["path_pos"])
        volumes = np.load(obj["path_vol"])
    elif kind == "particles":
        x = _array(obj["positions"])
        volumes = obj["volumes"]
    else:
        raise ValueError(f"Unknown object type {kind!r}")
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("positions must be a nonempty finite (N, 3) array")
    n = len(x)
    vol = _field(volumes, n, "volumes")
    if (vol <= 0).any():
        raise ValueError("Particle volumes must be positive")
    # Keep the historical ice_cubes placement for file-based scenes.
    base = obj.get(
        "base_z", 0.152 if kind == "from_file" and obj.get("name") == "ice_cubes" else None
    )
    if base is not None:
        x = x.copy()
        x[:, 2] += base - x[:, 2].min()
    keep = np.flatnonzero(((x >= 0) & (x <= limit)).all(axis=1))
    if len(keep) != n and kind != "from_file":
        raise ValueError("positions outside the simulation domain")
    filt = obj.get("filter", {})
    if filt.get("enabled"):
        filters = {
            "ring_z": filter_particles_ring_z,
            "ring_z_natural": filter_particles_ring_z_natural,
        }
        fn = filters.get(filt.get("type", "ring_z"))
        if fn is None:
            raise ValueError("Unknown particle filter")
        _, keep = fn(x[keep], keep, filt)
    if not len(keep):
        raise ValueError("No particles remain inside the domain after filtering")
    t = obj.get("temperatures")
    init = obj.get("initial_temperature", {})
    if t is None:
        t = obj["material"].get("theta", 300.0)
        if init.get("enabled"):
            if init.get("type") == "from_file":
                t = np.load(init["path"])
            else:
                t = init.get("value", t)
    t = _array(t)
    if t.shape == (n,):
        t = t[keep]
    t = _field(t, len(keep), "temperatures")
    v = obj.get("velocities")
    if v is not None:
        v = _array(v)
        if v.shape != x.shape or not np.isfinite(v).all():
            raise ValueError("velocities must match positions and be finite")
        v = v[keep]
    x = x[keep].astype(np.float32, copy=False)
    if "initial_angular_velocity" in obj:
        rotation = np.cross(obj["initial_angular_velocity"], x - x.mean(axis=0))
        v = (rotation if v is None else v + rotation).astype(np.float32)
    return x, vol[keep], v, t


def initialize_objects(solver, objects, limit):
    offsets = [0]
    temps = []
    bottom = limit
    for obj in objects:
        x, vol, v, t = object_arrays(obj, limit)
        solver.add_object(x, vol, obj["material"], v=v)
        temps.append(t)
        offsets.append(offsets[-1] + len(x))
        bottom = min(bottom, float(x[:, 2].min()))
    solver.initialize()
    solver.finalize_mu_lam_bulk()
    solver.mpm_state.particle_theta.assign(np.concatenate(temps))
    for i, obj in enumerate(objects):
        if obj.get("is_rigid"):
            ids = np.arange(offsets[i], offsets[i + 1])
            solver.add_rigid_body(ids, solver.mpm_state.particle_x.numpy()[ids])
    return offsets, bottom
