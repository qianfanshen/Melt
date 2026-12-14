"""Fibonacci sky visibility and PCA normals for surface particles."""

import math

import warp as wp

from .warp_heat_utils import MPMStateStruct


@wp.func
def rand01_from_id(i: int) -> float:
    return wp.frac(wp.sin(float(i) * 12.9898 + 78.233) * 43758.5453)


@wp.func
def rotate_y(v: wp.vec3, ang: float) -> wp.vec3:
    c = wp.cos(ang)
    s = wp.sin(ang)

    return wp.vec3(c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


@wp.func
def bitset_set_first(bits: wp.array(dtype=wp.uint64), base: int, k: int) -> int:
    w = k >> 6
    b = k & 63
    mask = wp.uint64(1) << wp.uint64(b)
    oldv = bits[base + w]
    newv = oldv | mask
    if newv != oldv:
        bits[base + w] = newv
        return 1
    return 0


@wp.kernel
def mark_caps_classify_hashgrid(
    grid_id: wp.uint64,
    state: MPMStateStruct,
    dirs: wp.array(dtype=wp.vec3),
    bits: wp.array(dtype=wp.uint64),
    M: int,
    alpha: float,
    h: float,
    beta: float,
    nwords: int,
):
    i = wp.tid()
    if state.particle_selection[i] != 0:
        return

    base = i * nwords
    pi = state.particle_x[i]

    phi_shift = 2.0 * math.pi * rand01_from_id(i)

    cover_limit = int(wp.ceil((1.0 - float(beta)) * float(M)))
    covered = int(0)

    q = wp.hash_grid_query(grid_id, pi, h)
    index = int(0)

    while wp.hash_grid_query_next(q, index):
        j = index
        if j == i or state.particle_selection[j] != 0:
            continue

        d = state.particle_x[j] - pi
        dist = wp.length(d)
        if dist <= 1.0e-9:
            continue

        u = d / dist
        u = rotate_y(u, phi_shift)

        r_eff = alpha * h
        s = wp.min(1.0, r_eff / wp.max(dist, 1.0e-9))
        delta = wp.asin(s)
        cosd = wp.cos(delta)

        k = int(0)
        while k < M:
            if wp.dot(dirs[k], u) >= cosd:
                covered = covered + bitset_set_first(bits, base, k)
                if covered >= cover_limit:
                    state.particle_bc[i] = 0
                    return
            k = k + 1

    state.particle_bc[i] = 1


def make_fibonacci_dirs(M: int, device: str):
    dirs = wp.empty(M, dtype=wp.vec3, device=device)

    phi = (1.0 + 5.0**0.5) * 0.5
    host = []
    for k in range(M):
        z = 1.0 - 2.0 * ((k + 0.5) / float(M))
        r = max(0.0, 1.0 - z * z) ** 0.5
        ang = 2.0 * math.pi * (k / phi)
        x = r * math.cos(ang)
        y = z
        zc = r * math.sin(ang)
        host.append((x, y, zc))
    dirs.assign(host)
    return dirs


@wp.func
def jacobi_symmetric_3x3_min_eigvec(
    a00: float, a01: float, a02: float, a11: float, a12: float, a22: float, iters: int
) -> wp.vec3:
    A00 = wp.float32(a00)
    A01 = wp.float32(a01)
    A02 = wp.float32(a02)
    A11 = wp.float32(a11)
    A12 = wp.float32(a12)
    A22 = wp.float32(a22)

    v00 = wp.float32(1.0)
    v01 = wp.float32(0.0)
    v02 = wp.float32(0.0)
    v10 = wp.float32(0.0)
    v11 = wp.float32(1.0)
    v12 = wp.float32(0.0)
    v20 = wp.float32(0.0)
    v21 = wp.float32(0.0)
    v22 = wp.float32(1.0)

    t = int(0)
    while t < iters:
        if wp.abs(A01) > 1.0e-20:
            tau = (A11 - A00) * 0.5 / A01
            sgn = wp.sign(tau)
            sgn = sgn if sgn != 0.0 else wp.float32(1.0)
            tval = sgn / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            c = 1.0 / wp.sqrt(1.0 + tval * tval)
            s = tval * c
            a00p = A00 - tval * A01
            a11p = A11 + tval * A01
            a01p = 0.0
            a02p = A02 - s * (A12 + tval * A02)
            a12p = A12 + s * (A02 - tval * A12)
            A00 = a00p
            A11 = a11p
            A01 = a01p
            A02 = a02p
            A12 = a12p
            nv00 = c * v00 - s * v01
            nv01 = s * v00 + c * v01
            nv10 = c * v10 - s * v11
            nv11 = s * v10 + c * v11
            nv20 = c * v20 - s * v21
            nv21 = s * v20 + c * v21
            v00 = nv00
            v01 = nv01
            v10 = nv10
            v11 = nv11
            v20 = nv20
            v21 = nv21

        if wp.abs(A02) > 1.0e-20:
            tau = (A22 - A00) * 0.5 / A02
            sgn = wp.sign(tau)
            sgn = sgn if sgn != 0.0 else wp.float32(1.0)
            tval = sgn / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            c = 1.0 / wp.sqrt(1.0 + tval * tval)
            s = tval * c
            a00p = A00 - tval * A02
            a22p = A22 + tval * A02
            a02p = 0.0
            a01p = A01 - s * (A12 + tval * A01)
            a12p = A12 + s * (A01 - tval * A12)
            A00 = a00p
            A22 = a22p
            A02 = a02p
            A01 = a01p
            A12 = a12p
            nv00 = c * v00 - s * v02
            nv02 = s * v00 + c * v02
            nv10 = c * v10 - s * v12
            nv12 = s * v10 + c * v12
            nv20 = c * v20 - s * v22
            nv22 = s * v20 + c * v22
            v00 = nv00
            v02 = nv02
            v10 = nv10
            v12 = nv12
            v20 = nv20
            v22 = nv22

        if wp.abs(A12) > 1.0e-20:
            tau = (A22 - A11) * 0.5 / A12
            sgn = wp.sign(tau)
            sgn = sgn if sgn != 0.0 else wp.float32(1.0)
            tval = sgn / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            c = 1.0 / wp.sqrt(1.0 + tval * tval)
            s = tval * c
            a11p = A11 - tval * A12
            a22p = A22 + tval * A12
            a12p = 0.0
            a01p = A01 - s * (A02 + tval * A01)
            a02p = A02 + s * (A01 - tval * A02)
            A11 = a11p
            A22 = a22p
            A12 = a12p
            A01 = a01p
            A02 = a02p
            nv01 = c * v01 - s * v02
            nv02 = s * v01 + c * v02
            nv11 = c * v11 - s * v12
            nv12 = s * v11 + c * v12
            nv21 = c * v21 - s * v22
            nv22 = s * v21 + c * v22
            v01 = nv01
            v02 = nv02
            v11 = nv11
            v12 = nv12
            v21 = nv21
            v22 = nv22

        t = t + 1

    d0 = A00
    d1 = A11
    d2 = A22
    idx = int(0)
    mind = d0
    if d1 < mind:
        mind = d1
        idx = 1
    if d2 < mind:
        mind = d2
        idx = 2

    if idx == 0:
        return wp.normalize(wp.vec3(v00, v10, v20))
    elif idx == 1:
        return wp.normalize(wp.vec3(v01, v11, v21))
    else:
        return wp.normalize(wp.vec3(v02, v12, v22))


@wp.kernel
def pca_normals_surface_hashgrid(
    grid_id: wp.uint64,
    state: MPMStateStruct,
    r_n: float,
    min_k: int,
    jacobi_iters: int,
    com: wp.vec3,  # 6~10
):
    i = wp.tid()
    if state.particle_selection[i] != 0 or state.particle_bc[i] == 0:
        return

    xi = state.particle_x[i]

    sxx = wp.float32(0.0)
    sxy = wp.float32(0.0)
    sxz = wp.float32(0.0)
    syy = wp.float32(0.0)
    syz = wp.float32(0.0)
    szz = wp.float32(0.0)
    mx = wp.float32(0.0)
    my = wp.float32(0.0)
    mz = wp.float32(0.0)
    cnt = int(0)

    q = wp.hash_grid_query(grid_id, xi, r_n)
    jidx = int(0)
    while wp.hash_grid_query_next(q, jidx):
        j = jidx
        if j == i:
            continue
        if state.particle_selection[j] != 0:
            continue
        if state.particle_bc[j] == 0:
            continue

        pj = state.particle_x[j]
        dx = wp.float32(pj[0] - xi[0])
        dy = wp.float32(pj[1] - xi[1])
        dz = wp.float32(pj[2] - xi[2])
        d2 = dx * dx + dy * dy + dz * dz
        if d2 <= 1.0e-18 or d2 > wp.float32(r_n * r_n):
            continue

        sxx = sxx + dx * dx
        sxy = sxy + dx * dy
        sxz = sxz + dx * dz
        syy = syy + dy * dy
        syz = syz + dy * dz
        szz = szz + dz * dz
        mx = mx + dx
        my = my + dy
        mz = mz + dz
        cnt = cnt + 1

    if cnt < min_k:
        state.particle_normal[i] = wp.vec3(0.0, 0.0, 0.0)
        return

    n = jacobi_symmetric_3x3_min_eigvec(sxx, sxy, sxz, syy, syz, szz, jacobi_iters)

    invc = wp.float32(1.0) / wp.float32(cnt)
    mdx = mx * invc
    mdy = my * invc
    mdz = mz * invc
    # outward ~ -mean(d)
    if (n[0] * mdx + n[1] * mdy + n[2] * mdz) > 0.0:
        n = -n

    vx = wp.float32(xi[0] - com[0])
    vy = wp.float32(xi[1] - com[1])
    vz = wp.float32(xi[2] - com[2])
    if (n[0] * vx + n[1] * vy + n[2] * vz) < 0.0:
        n = -n

    state.particle_normal[i] = n
