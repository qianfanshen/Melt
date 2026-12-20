"""Coupled moist-air presets for gallery inputs with resolved asset paths."""

from copy import deepcopy


def moist_air_scene(name, config, *, gallery=True, evaporation=True, backend="auto"):
    """Return a new configuration. Keep the input available for baseline comparisons."""
    if name not in ("butter", "coffee"):
        raise ValueError("No moist-air preset for " + name)
    if "moist_air" in config:
        raise ValueError("Expected a baseline forward config without moist_air")
    cfg = deepcopy(config)
    for k in ("gas", "infiltration", "evaporation"):
        cfg.pop(k, None)
    bc = cfg["boundary_conditions"]
    if "sun_radiation" in bc:
        bc["sun_radiation"]["conv_coeff"] = 0.0
    # These are effective conversions for the original normalized demonstrations.
    # Use SI examples for quantitative work.
    butter = name == "butter"
    cfg["moist_air"] = dict(
        cells=20,
        evaporation=evaporation,
        backend=backend,
        temperature={"butter": 295.0, "coffee": 298.0}[name],
        relative_humidity=0.5,
        heat_scale=2000.0 if butter else 4180.0,
        water_fraction=0.16 if butter else 1.0,
    )
    if not butter:
        # Use one specific heat of fusion for initial ice and incoming water.
        cfg["moist_air"]["fusion_heat"] = 333550.0
    if gallery:
        cfg["moist_air"].update(interface="exterior", cells=32)
        if butter:
            cfg["moist_air"].update(relative_humidity=0.65, thermal_pic=0.05)
            bc["sdf_collider"]["temperature"] = 372.0
            bc["bottom_temperature"]["theta_value"] = 368.0
            cfg["objects"][0]["material"]["latent_heat"] *= 0.93
        else:
            cfg["moist_air"]["mass_transfer"] = 0.0125
            cfg["moist_air"]["horizontal_diffusivity"] = 0.0006
    return cfg
