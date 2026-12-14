"""A heated block of 64 snow particles. No scene files or renderer required."""

import numpy as np

from heat_mpm import particles, simulate


def scene():
    xyz = np.stack(np.mgrid[:4, :4, :4], axis=-1).reshape(-1, 3).astype("f") / 32 + 0.4
    snow = dict(
        material_type="snow",
        E=3000.0,
        nu=0.2,
        density=800.0,
        theta=272.5,
        thermal_conductivity=3.0,
        specific_heat=1.0,
        latent_heat=0.02,
        melt_temperature=273.15,
    )
    return {
        "mpm_settings": {"n_grid": 16, "device": "cpu"},
        "objects": [particles(xyz, 1 / 32**3, material=snow)],
        "boundary_conditions": {
            "bottom_temperature": {
                "enabled": True,
                "theta_value": 350.0,
                "bottom_coeff": 100.0,
                "offset_grid": 2,
            }
        },
        "simulation": {"sub_frame": 8, "substep_dt": 0.001, "substep_dyn_dt": 0.0005},
    }


if __name__ == "__main__":
    for frame in simulate(scene()):
        print(
            f"{frame.time:.3f} s   {frame.temperatures.mean():.3f} K   "
            f"{(frame.phases == 1).mean():.0%} liquid"
        )
