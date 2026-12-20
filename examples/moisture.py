"""Closed box with warm water and a cold drop. Run with python examples/moisture.py."""

import argparse

import numpy as np

from heat_mpm import Simulation, particles


def scene():
    water = dict(
        material_type="fluid",
        density=1000.0,
        E=2e4,
        nu=0.25,
        bulk_modulus=2e4,
        specific_heat=4180.0,
        thermal_conductivity=0.6,
        latent_heat=333550.0 * 0.0025**3 * 1000.0,
    )
    grid = np.moveaxis(np.indices((3, 3, 3)), 0, -1).reshape(-1, 3) * 0.0025
    return dict(
        boundary_conditions=dict(particles_alpha=0.19, particles_beta=5.0),
        mpm_settings=dict(n_grid=24, grid_lim=0.12, gravity=[0.0, 0.0, 0.0]),
        objects=[
            particles(grid + origin, 0.0025**3, material=dict(water, theta=t))
            for origin, t in [(0.03, 315.0), (0.078, 278.0)]
        ],
        simulation=dict(sub_frame=40, substep_dt=0.001, substep_dyn_dt=0.0002),
        moist_air=dict(cells=8, relative_humidity=0.7, temperature=295.15, gravity=0.0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    sim = Simulation(scene(), device=args.device, check_finite=True)
    print("Initial", sim.water.initial)
    for _ in range(sim.max_frames):
        sim.advance()
    print("Final", sim.water.budget())
