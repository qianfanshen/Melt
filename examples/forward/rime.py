"""Fog transport, contact and sparse thermal transfer on a moving collector."""

import numpy as np

from heat_mpm import extras
from heat_mpm.mpm_solver_warp_heat import MPM_Heat_Simulator_WARP


def deposit(points, cells, ids, depth, pitch, radius):
    """Rasterize the upstream face of newly frozen parcels onto parallel fog rays."""
    if not len(ids):
        return
    reach = int(np.ceil(2 * radius / pitch))
    u, v = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    remaining = (2 * radius) ** 2 - (u * u + v * v) * pitch * pitch
    valid = remaining > 0.0
    offsets = np.stack([u[valid], v[valid]], axis=1)
    extent = np.sqrt(remaining[valid])
    for start in range(0, len(ids), 2048):
        batch = ids[start : start + 2048]
        ij = cells[batch, None, :] + offsets
        inside = ((ij >= 0) & (ij < depth.shape)).all(axis=-1)
        candidate = points[batch, 2, None] - extent
        np.minimum.at(depth, tuple(ij[inside].T), candidate[inside])


def run(config, device, frames, output):
    with np.load(config["collector"]) as data:
        c = dict(data)
    with np.load(config["inflow"]) as data:
        fog = dict(data)
    cells = fog["cells"]
    count = len(cells)
    basis = c["basis"]
    radius = float(c["radius"])
    pitch = float(c["pitch"])
    limit = float(c["limit"])
    volume = 4 * np.pi * radius**3 / 3
    mat = dict(
        material_type="fluid",
        bulk_modulus=2e5,
        E=1e4,
        nu=0.25,
        density=1000.0,
        theta=config["inlet_temperature"],
        specific_heat=4180.0,
        thermal_conductivity=0.60,
        latent_heat=volume * 1000.0 * 333550.0,
    )
    grid = c["grid"]
    solver = MPM_Heat_Simulator_WARP(n_grid=grid.shape[0], grid_lim=limit, device=device)
    seed = np.full((count, 3), limit * 0.5, dtype="f4")
    solver.add_object(seed, np.full(count, volume, "f4"), mat)
    solver.initialize()
    extras.use_sparse_heat(solver)
    model = solver.mpm_model
    state = solver.mpm_state
    model.m_theta.fill_(config["freezing_temperature"])
    model.T_mesh = config["surface_temperature"]
    model.bottom_coeff = config["contact_coefficient"]
    model.mesh_contact_tight = 1
    state.grid_mesh_bc.assign(grid.astype("i4"))
    points = np.column_stack((c["uv0"] + cells * pitch, np.full(count, c["inlet"])))
    depth = c["depth"].copy()
    # Pending, in flight, retained and removed parcels use stable array indices.
    status = np.zeros(count, "u1")
    held_at = np.full(count, np.nan)
    solid = np.zeros(count, bool)
    dt = config["thermal_dt"]
    stride = config["steps_per_frame"]
    for step in range((frames - 1) * stride + 1):
        t = step * dt
        amp = fog["amplitudes"][step]
        if step:
            status[(status == 0) & (fog["born"] <= t)] = 1
            flying = np.flatnonzero(status == 1)
            points[flying, 2] = c["inlet"] + fog["travel"][step] - fog["launch_distance"][flying]
            ray = tuple(cells[flying].T)
            front = depth[ray] + fog["shape"][flying] @ amp
            hits = flying[points[flying, 2] >= front]
            if hits.size:
                points[hits, 2] = depth[tuple(cells[hits].T)]
                held_at[hits] = t
                status[hits] = 2
                seed[hits] = points[hits] @ basis - c["origin"]
                state.particle_x.assign(seed)
            status[(status == 1) & (points[:, 2] > c["exit_plane"])] = 3
            status[(status == 2) & ~solid & (t - held_at > config["retention_seconds"])] = 3
            state.particle_selection.assign((status != 2).astype("i4"))
            solver.step_heat_and_phase(dt)
            frozen = model.material.numpy() != 6
            if np.any(frozen & (status != 2)):
                raise RuntimeError("A suspended droplet froze away from the collector")
            if np.any(solid & ~frozen):
                depth[:] = c["depth"]
                solid.fill(False)
            deposit(points, cells, np.flatnonzero(frozen & ~solid), depth, pitch, radius)
            solid = frozen
        if step % stride:
            continue
        theta = state.particle_theta.numpy()
        if not np.isfinite(theta).all():
            raise FloatingPointError(f"Non-finite temperature at t={t}")
        if output is not None:
            active = np.flatnonzero((status == 1) | (status == 2))
            held = status[active] == 2
            p = points[active].copy()
            rest = p[held] @ basis
            p[held, 2] += fog["shape"][active[held]] @ amp
            np.savez(
                output / f"{step // stride:03}.npz",
                id=active.astype("i4"),
                p=(p @ basis).astype("f4"),
                rest=rest.astype("f4"),
                theta=theta[active],
                solid=solid[active],
                held=held,
                radius=np.float32(radius),
            )
    print(f"Rime at {t:.2f} s, {np.count_nonzero(status == 2)} held, {solid.sum()} frozen")
