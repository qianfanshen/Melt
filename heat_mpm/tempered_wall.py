"""Contact with a sampled chocolate shell. Each support vanishes at first melt."""

import warp as wp


@wp.kernel
def hold(
    rest: wp.array(dtype=wp.vec3),
    alive: wp.array(dtype=int),
    material: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    F: wp.array(dtype=wp.mat33),
    C: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    if material[i] == 6:
        alive[i] = 0
    if alive[i] == 1:
        x[i] = rest[i]
        v[i] = wp.vec3(0.0)
        F[i] = wp.identity(n=3, dtype=float)
        C[i] = wp.mat33(0.0)


@wp.kernel
def contact(
    grid: wp.uint64,
    rest: wp.array(dtype=wp.vec3),
    alive: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    count: int,
    radius: float,
    drag: float,
):
    i = wp.tid()
    if i < count:
        if alive[i] == 1:
            return
    pos = x[i]
    best = radius
    normal = wp.vec3(0.0)
    for j in wp.hash_grid_query(grid, pos, radius):
        if alive[j] == 1:
            diff = pos - rest[j]
            distance = wp.length(diff)
            if distance > 1.0e-7 and distance < best:
                best = distance
                normal = diff / distance
    if best < radius:
        x[i] = pos + (radius - best) * normal
        vel = v[i]
        vn = wp.dot(vel, normal)
        vel = vel - wp.min(0.0, vn) * normal
        if drag > 0.0:
            vel = vel - (1.0 - wp.exp(-drag)) * (vel - wp.dot(vel, normal) * normal)
        v[i] = vel


def shell_contact(solver, count, config, device):
    rest = wp.array(solver.mpm_state.particle_x.numpy()[:count], dtype=wp.vec3, device=device)
    alive = wp.ones(count, dtype=int, device=device)
    radius = config["contact_radius"]
    grid = wp.HashGrid(64, 64, 64, device=device)
    grid.build(rest, radius * 2)

    def project(solver, dt=0.0):
        st = solver.mpm_state
        wp.launch(
            hold,
            dim=count,
            inputs=[
                rest,
                alive,
                solver.mpm_model.material,
                st.particle_x,
                st.particle_v,
                st.particle_F,
                st.particle_C,
            ],
            device=device,
        )
        wp.launch(
            contact,
            dim=solver.n_particles,
            inputs=[
                grid.id,
                rest,
                alive,
                st.particle_x,
                st.particle_v,
                count,
                radius,
                config.get("slip_drag_rate", 0.0) * dt,
            ],
            device=device,
        )

    return project
