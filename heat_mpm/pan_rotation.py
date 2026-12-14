"""Non-inertial horizontal acceleration for particles in a rotating pan frame."""

import warp as wp


@wp.kernel
def rotate_frame(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    selected: wp.array(dtype=int),
    centre: wp.vec3,
    omega: float,
    alpha: float,
    dt: float,
):
    i = wp.tid()
    if selected[i] == 0:
        r = x[i] - centre
        vel = v[i]
        v[i] = vel + dt * wp.vec3(
            omega * omega * r[0] + alpha * r[1] + 2.0 * omega * vel[1],
            omega * omega * r[1] - alpha * r[0] - 2.0 * omega * vel[0],
            0.0,
        )
