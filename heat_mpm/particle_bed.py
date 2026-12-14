"""Non-penetration at a sampled heightfield, in the collider's translating frame."""

import numpy as np
import warp as wp


@wp.kernel
def project_to_bed(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    bed: wp.array2d(dtype=float),
    origin: wp.vec2,
    spacing: float,
    clearance: float,
    drag: float,
    depth: float,
):
    p = wp.tid()
    pos = x[p]
    gx = (pos[0] - origin[0]) / spacing
    gy = (pos[1] - origin[1]) / spacing
    i = int(wp.floor(gx))
    j = int(wp.floor(gy))
    if i < 0 or j < 0 or i + 1 >= bed.shape[0] or j + 1 >= bed.shape[1]:
        return
    u = gx - float(i)
    w = gy - float(j)
    a = bed[i, j]
    b = bed[i + 1, j]
    c = bed[i, j + 1]
    e = bed[i + 1, j + 1]
    height = wp.lerp(wp.lerp(a, b, u), wp.lerp(c, e, u), w) + clearance
    if drag > 0.0 and pos[2] < height + depth:
        n = wp.normalize(
            wp.vec3(-wp.lerp(b - a, e - c, w) / spacing, -wp.lerp(c - a, e - b, u) / spacing, 1.0)
        )
        vel = v[p]
        rel = wp.clamp((height + depth - pos[2]) / depth, 0.0, 1.0)
        v[p] = vel - (1.0 - wp.exp(-drag * rel * rel)) * (vel - wp.dot(vel, n) * n)
    if pos[2] < height:
        n = wp.normalize(
            wp.vec3(-wp.lerp(b - a, e - c, w) / spacing, -wp.lerp(c - a, e - b, u) / spacing, 1.0)
        )
        vel = v[p]
        v[p] = vel - wp.min(0.0, wp.dot(vel, n)) * n
        x[p] = wp.vec3(pos[0], pos[1], height)


def bed_contact(config, device):
    bed = wp.array(np.load(config["path"]), dtype=float, device=device)
    origin = wp.vec2(*config["origin"])

    def apply(solver, dt=0.0):
        wp.launch(
            project_to_bed,
            dim=solver.n_particles,
            inputs=[
                solver.mpm_state.particle_x,
                solver.mpm_state.particle_v,
                bed,
                origin,
                config["spacing"],
                config["clearance"],
                config.get("drag_rate", 0.0) * dt,
                config.get("drag_depth", 0.001),
            ],
            device=device,
        )

    return apply
