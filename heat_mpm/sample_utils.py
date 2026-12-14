import math
from collections import deque

import numpy as np


def _uniform_points_in_cube(n, center, size, rng):
    center = np.asarray(center, float)
    size = np.asarray(size, float)
    lower = center - size * 0.5
    pts = rng.rand(n, 3) * size + lower
    return pts


def _uniform_points_in_sphere(n, center, radius, rng):
    center = np.asarray(center, float)
    dirs = rng.normal(size=(n, 3))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / norms
    u = rng.rand(n, 1)
    r = radius * (u ** (1.0 / 3.0))
    pts = center + dirs * r
    return pts


def _fps_exact_n(shape, n, center, size=None, radius=None, oversample=10, seed=None):
    rng = np.random.RandomState(seed)

    M = max(n * oversample, n + 1)
    if shape == "cube":
        assert size is not None
        cand = _uniform_points_in_cube(M, center, size, rng)
        V = float(size[0] * size[1] * size[2])
    elif shape == "sphere":
        assert radius is not None
        cand = _uniform_points_in_sphere(M, center, radius, rng)
        V = float((4.0 / 3.0) * math.pi * radius**3)
    else:
        raise ValueError("shape must be 'cube' or 'sphere'")

    idx0 = rng.randint(0, M)
    chosen = [cand[idx0]]
    d2 = np.sum((cand - cand[idx0]) ** 2, axis=1)

    for _ in range(1, n):
        next_idx = int(np.argmax(d2))
        p = cand[next_idx]
        chosen.append(p)
        diff = cand - p
        dist2_new = np.einsum("ij,ij->i", diff, diff)
        d2 = np.minimum(d2, dist2_new)

    pts = np.array(chosen, dtype=np.float32)

    volumes = np.full(n, V / n, dtype=np.float32)
    return pts, volumes


def _bridson_poisson_3d(
    shape, center, spacing, size=None, radius=None, k=30, max_pts=None, seed=None
):
    rng = np.random.RandomState(seed)

    if shape == "cube":
        assert size is not None
        center = np.asarray(center, float)
        size = np.asarray(size, float)
        lower = center - size * 0.5
        upper = center + size * 0.5

        def in_shape(p):
            return np.all((p >= lower) & (p <= upper))

        bbox_lower, bbox_size = lower, size
    elif shape == "sphere":
        assert radius is not None
        center = np.asarray(center, float)

        def in_shape(p):
            return np.dot(p - center, p - center) <= radius * radius

        bbox_lower = center - radius
        bbox_size = np.array([2 * radius, 2 * radius, 2 * radius], float)
        lower, upper = bbox_lower, bbox_lower + bbox_size
    else:
        raise ValueError("shape must be 'cube' or 'sphere'")

    r = float(spacing)
    cell_size = r / math.sqrt(3.0)
    gw, gh, gd = np.ceil(bbox_size / cell_size).astype(int)
    grid = -np.ones((gw, gh, gd), dtype=int)

    def cell_coords(p):
        idx = ((p - bbox_lower) / cell_size).astype(int)
        return idx

    def valid_point(p, samples):
        cx, cy, cz = cell_coords(p)
        if cx < 0 or cy < 0 or cz < 0 or cx >= gw or cy >= gh or cz >= gd:
            return False
        for i in range(max(0, cx - 2), min(gw, cx + 3)):
            for j in range(max(0, cy - 2), min(gh, cy + 3)):
                for k in range(max(0, cz - 2), min(gd, cz + 3)):
                    sidx = grid[i, j, k]
                    if sidx != -1:
                        q = samples[sidx]
                        if np.dot(p - q, p - q) < r * r:
                            return False
        return True

    def random_point_in_bbox():
        return bbox_lower + rng.rand(3) * bbox_size

    samples = []
    active = deque()

    for _ in range(1000):
        p0 = random_point_in_bbox()
        if in_shape(p0):
            samples.append(p0)
            cx, cy, cz = cell_coords(p0)
            grid[cx, cy, cz] = 0
            active.append(0)
            break
    else:
        return np.empty((0, 3), dtype=np.float32)

    while active:
        i = active[rng.randint(len(active))]
        base = samples[i]
        found = False
        for _ in range(k):
            dirv = rng.normal(size=3)
            dirv /= np.linalg.norm(dirv)
            rad = rng.uniform(r, 2 * r)
            cand = base + dirv * rad

            if not in_shape(cand):
                continue
            if not valid_point(cand, samples):
                continue

            idx = len(samples)
            samples.append(cand)
            cx, cy, cz = cell_coords(cand)
            if 0 <= cx < gw and 0 <= cy < gh and 0 <= cz < gd:
                grid[cx, cy, cz] = idx
            active.append(idx)
            found = True
            if (max_pts is not None) and (len(samples) >= max_pts):
                active.clear()
                break
        if not found:
            active.remove(i)

    return np.asarray(samples, dtype=np.float32)


def sample_poisson_in_shape(
    shape,
    n,
    center=(0.0, 0.0, 0.0),
    size=None,
    radius=None,
    method="fps",
    oversample=10,
    k=30,
    seed=None,
):
    """Sample n points and volume weights in a cube or sphere. Sizes are full lengths."""
    if n <= 0 or k <= 0 or oversample < 1:
        raise ValueError("n, k and oversample must be positive")
    if shape == "cube" and np.shape(size) == (3,) and np.all(np.asarray(size) > 0):
        volume = float(np.prod(size))
    elif shape == "sphere" and radius is not None and radius > 0:
        volume = 4.0 * math.pi * radius**3 / 3.0
    else:
        raise ValueError(
            "Supply a cube with three positive sizes or a sphere with a positive radius"
        )
    if method == "fps":
        return _fps_exact_n(shape, n, center, size, radius, oversample, seed)
    if method != "bridson":
        raise ValueError("method must be 'bridson' or 'fps'")
    # Keep the geometry fixed while varying the minimum spacing.
    spacing = (volume / n) ** (1 / 3)
    best = None
    lo, hi = 0.0, 2.0 * spacing
    for _ in range(8):
        spacing = (lo + hi) / 2.0
        pts = _bridson_poisson_3d(shape, center, spacing, size, radius, k, max_pts=n, seed=seed)
        if len(pts) >= n:
            best = pts[:n]
            lo = spacing
        else:
            hi = spacing
    if best is None:
        raise ValueError("Unable to place all particles. Increase k or use method='fps'")
    return best, np.full(n, volume / n, dtype=np.float32)


def generate_emitter_particles(emitter_cfg, dx, rng):
    emitter_type = emitter_cfg.get("type", "circle")

    if emitter_type == "spout":
        return generate_spout_particles(emitter_cfg, dx, rng)
    if emitter_type == "pour_parabolic":
        return generate_pour_particles_parabolic(emitter_cfg, dx, rng)
    elif emitter_type == "snowfall":
        return generate_snowfall_particles(emitter_cfg, dx, rng)
    elif emitter_type == "pour":
        return generate_pour_particles(emitter_cfg, dx, rng)
    else:
        return generate_circle_emitter_particles(emitter_cfg, dx, rng)


def generate_circle_emitter_particles(emitter_cfg, dx, rng):
    """Sample a disk and assign volume from its area and slice thickness."""
    n_particles = emitter_cfg.get("particles_per_step", 100)
    center = np.array(emitter_cfg.get("center", [0.5, 0.5, 0.8]))
    radius = emitter_cfg.get("radius", 0.05)

    r_rand = np.sqrt(rng.rand(n_particles)) * radius
    theta_rand = rng.rand(n_particles) * 2 * np.pi

    x = center[0] + r_rand * np.cos(theta_rand)
    y = center[1] + r_rand * np.sin(theta_rand)

    thickness = dx * 0.5
    z = center[2] + (rng.rand(n_particles) - 0.5) * thickness

    positions = np.stack([x, y, z], axis=1).astype(np.float32)

    emitter_area = np.pi * (radius**2)
    total_volume = emitter_area * thickness
    part_vol = total_volume / n_particles
    volumes = np.full(n_particles, part_vol, dtype=np.float32)

    vel_val = emitter_cfg.get("velocity", [0.0, 0.0, -1.0])
    velocities = np.tile(vel_val, (n_particles, 1)).astype(np.float32)

    return positions, volumes, velocities


def _uniform_points_in_cylinder_stream(
    n,
    spout_center,
    spout_direction,
    tangent1,
    tangent2,
    spout_width,
    stream_length,
    taper_ratio,
    rng,
):
    avg_width = spout_width * (1.0 + taper_ratio) / 2.0

    stream_volume = math.pi * avg_width**2 * stream_length
    ideal_spacing = (stream_volume / n) ** (1.0 / 3.0)

    n_layers = max(1, int(stream_length / ideal_spacing))

    n_per_layer = max(1, n // n_layers)

    pts_local = []  # (t_along, offset_1, offset_2) in local frame

    for layer_i in range(n_layers):
        t = (layer_i + 0.5 + rng.uniform(-0.4, 0.4)) / n_layers
        t = np.clip(t, 0.0, 1.0)
        w = spout_width * (1.0 - t * (1.0 - taper_ratio))

        n_rings = max(1, int(math.sqrt(n_per_layer / math.pi)))
        pts_disk = [np.array([0.0, 0.0])]
        for ring_i in range(1, n_rings + 1):
            r_ring = w * ring_i / n_rings
            circumference = 2 * math.pi * r_ring
            n_pts_ring = max(1, int(circumference / ideal_spacing))
            for j in range(n_pts_ring):
                angle = 2 * math.pi * (j + rng.uniform(-0.4, 0.4)) / n_pts_ring
                jitter_r = r_ring + rng.uniform(-0.3, 0.3) * (w / n_rings)
                jitter_r = np.clip(jitter_r, 0.0, w)
                pts_disk.append(np.array([jitter_r * math.cos(angle), jitter_r * math.sin(angle)]))

        for p2d in pts_disk:
            pts_local.append((t, p2d[0], p2d[1]))

    pts_local = np.array(pts_local, dtype=np.float32)  # (M, 3): t, off1, off2

    if len(pts_local) >= n:
        idx = rng.choice(len(pts_local), size=n, replace=False)
        pts_local = pts_local[idx]
    else:
        need = n - len(pts_local)
        t_extra = rng.rand(need).astype(np.float32)
        w_extra = (spout_width * (1.0 - t_extra * (1.0 - taper_ratio))).astype(np.float32)
        r_extra = (np.sqrt(rng.rand(need)) * w_extra).astype(np.float32)
        a_extra = (rng.rand(need) * 2 * math.pi).astype(np.float32)
        off1 = r_extra * np.cos(a_extra)
        off2 = r_extra * np.sin(a_extra)
        extra = np.stack([t_extra, off1, off2], axis=1)
        pts_local = np.concatenate([pts_local, extra], axis=0)

    return pts_local  # (n, 3): [t_along, off1, off2]


def generate_pour_particles(emitter_cfg, dx, rng):
    n_particles = emitter_cfg.get("particles_per_step", 100)

    spout_center = np.array(emitter_cfg.get("spout_center", [0.5, 0.8, 0.95]))
    spout_direction = np.array(emitter_cfg.get("spout_direction", [0.0, -0.3, -0.95]))
    spout_direction = spout_direction / np.linalg.norm(spout_direction)

    spout_width = emitter_cfg.get("spout_width", 0.08)
    stream_length = emitter_cfg.get("stream_length", 0.15)
    pour_speed = emitter_cfg.get("pour_speed", 2.0)
    taper_ratio = emitter_cfg.get("taper_ratio", 0.4)
    gravity_accel = emitter_cfg.get("gravity_accel", 9.8)
    cohesion_strength = emitter_cfg.get("cohesion_strength", 0.3)  # 0~1

    if abs(spout_direction[2]) < 0.9:
        up = np.array([0.0, 0.0, 1.0])
    else:
        up = np.array([1.0, 0.0, 0.0])

    tangent1 = np.cross(spout_direction, up)
    tangent1 = tangent1 / np.linalg.norm(tangent1)
    tangent2 = np.cross(spout_direction, tangent1)
    tangent2 = tangent2 / np.linalg.norm(tangent2)

    pts_local = _uniform_points_in_cylinder_stream(
        n_particles,
        spout_center,
        spout_direction,
        tangent1,
        tangent2,
        spout_width,
        stream_length,
        taper_ratio,
        rng,
    )  # (n, 3): [t_along, off1, off2]

    t_along = pts_local[:, 0]
    off1 = pts_local[:, 1]
    off2 = pts_local[:, 2]
    r_dist = np.sqrt(off1**2 + off2**2)
    w_at_t = spout_width * (1.0 - t_along * (1.0 - taper_ratio))
    r_normalized = np.where(w_at_t > 1e-8, r_dist / (w_at_t + 1e-8), 0.0)
    r_normalized = np.clip(r_normalized, 0.0, 1.0)

    positions = np.zeros((n_particles, 3), dtype=np.float32)
    velocities = np.zeros((n_particles, 3), dtype=np.float32)

    for i in range(n_particles):
        along_dist = t_along[i] * stream_length

        z_component = abs(spout_direction[2])
        fall_dist = along_dist * z_component
        speed_at_t = np.sqrt(pour_speed**2 + 2 * gravity_accel * fall_dist)

        lateral = off1[i] * tangent1 + off2[i] * tangent2
        along = along_dist * spout_direction
        positions[i] = spout_center + along + lateral

        main_vel = spout_direction * speed_at_t
        to_center = -(off1[i] * tangent1 + off2[i] * tangent2)
        to_center_dist = np.linalg.norm(to_center)
        if to_center_dist > 1e-6:
            to_center_dir = to_center / to_center_dist
            cohesion_vel = to_center_dir * speed_at_t * cohesion_strength * r_normalized[i] * 0.1
        else:
            cohesion_vel = np.zeros(3)

        velocities[i] = main_vel + cohesion_vel

    avg_width = spout_width * (1.0 + taper_ratio) / 2.0
    cross_section_area = math.pi * (avg_width**2)
    total_volume = cross_section_area * stream_length * 0.5
    part_vol = total_volume / n_particles
    volumes = np.full(n_particles, part_vol, dtype=np.float32)

    return positions.astype(np.float32), volumes, velocities.astype(np.float32)


def _sample_disk_jittered(n, radius, rng):
    if n <= 0 or radius <= 1e-10:
        return np.zeros((0, 2), dtype=np.float32)
    pts = [[0.0, 0.0]]
    ideal_spacing = math.sqrt(math.pi * radius**2 / max(n, 1)) * 0.9
    n_rings = max(1, int(radius / ideal_spacing))
    for ring_i in range(1, n_rings + 1):
        r_ring = radius * ring_i / n_rings
        circumference = 2 * math.pi * r_ring
        n_pts_ring = max(1, round(circumference / ideal_spacing))
        for j in range(n_pts_ring):
            angle = 2 * math.pi * (j + rng.uniform(-0.4, 0.4)) / n_pts_ring
            jitter_r = r_ring + rng.uniform(-0.3, 0.3) * ideal_spacing
            jitter_r = float(np.clip(jitter_r, 0.0, radius))
            pts.append([jitter_r * math.cos(angle), jitter_r * math.sin(angle)])
    return np.array(pts, dtype=np.float32)


def generate_pour_particles_parabolic(emitter_cfg, dx, rng):
    n_particles = emitter_cfg.get("particles_per_step", 100)
    spout_center = np.array(emitter_cfg.get("spout_center", [0.5, 0.8, 0.95]), dtype=float)
    spout_direction = np.array(emitter_cfg.get("spout_direction", [0.0, -0.3, -0.95]), dtype=float)
    spout_direction = spout_direction / np.linalg.norm(spout_direction)

    spout_width = emitter_cfg.get("spout_width", 0.08)
    stream_time = emitter_cfg.get("stream_time", emitter_cfg.get("stream_length", 0.15))
    pour_speed = emitter_cfg.get("pour_speed", 2.0)
    gravity_accel = emitter_cfg.get("gravity_accel", 9.8)
    cohesion_strength = emitter_cfg.get("cohesion_strength", 0.3)

    g_vec = np.array([0.0, 0.0, -gravity_accel])
    v0_vec = spout_direction * pour_speed

    N_steps = 500
    tau_arr = np.linspace(0.0, stream_time, N_steps)
    cl_pos = (
        spout_center[None, :]
        + v0_vec[None, :] * tau_arr[:, None]
        + 0.5 * g_vec[None, :] * tau_arr[:, None] ** 2
    )
    segs = np.linalg.norm(np.diff(cl_pos, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segs)])
    total_arc = arc[-1]

    layer_spacing = dx * 0.5
    n_layers = max(2, int(round(total_arc / layer_spacing)))
    n_per_layer = max(1, n_particles // n_layers)

    all_positions = []
    all_velocities = []

    for layer_i in range(n_layers):
        s = total_arc * (layer_i + 0.5 + rng.uniform(-0.45, 0.45)) / n_layers
        s = float(np.clip(s, 0.0, total_arc))
        tau = float(np.interp(s, arc, tau_arr))

        cl_center = spout_center + v0_vec * tau + 0.5 * g_vec * tau**2
        vel_vec = v0_vec + g_vec * tau
        speed = float(np.linalg.norm(vel_vec)) + 1e-8
        vel_dir = vel_vec / speed

        radius = spout_width * math.sqrt(pour_speed / speed)

        ref = np.array([0.0, 0.0, 1.0]) if abs(vel_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        perp1 = np.cross(vel_dir, ref)
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(vel_dir, perp1)
        perp2 /= np.linalg.norm(perp2)

        disk_pts = _sample_disk_jittered(n_per_layer, radius, rng)
        if len(disk_pts) > n_per_layer:
            idx = rng.choice(len(disk_pts), n_per_layer, replace=False)
            disk_pts = disk_pts[idx]
        elif len(disk_pts) < n_per_layer:
            need = n_per_layer - len(disk_pts)
            r_ex = np.sqrt(rng.rand(need)) * radius
            a_ex = rng.rand(need) * 2 * math.pi
            extra = np.stack([r_ex * np.cos(a_ex), r_ex * np.sin(a_ex)], axis=1).astype(np.float32)
            disk_pts = np.concatenate([disk_pts, extra], axis=0)

        for off2d in disk_pts:
            offset = float(off2d[0]) * perp1 + float(off2d[1]) * perp2
            pos = cl_center + offset

            r_norm = float(np.linalg.norm(off2d)) / (radius + 1e-8)
            main_vel = vel_vec.copy()
            to_center_dir = -offset / (np.linalg.norm(offset) + 1e-8)
            cohesion_vel = to_center_dir * speed * cohesion_strength * r_norm * 0.1

            all_positions.append(pos.astype(np.float32))
            all_velocities.append((main_vel + cohesion_vel).astype(np.float32))

    all_positions = np.array(all_positions, dtype=np.float32)
    all_velocities = np.array(all_velocities, dtype=np.float32)

    if len(all_positions) >= n_particles:
        idx = rng.choice(len(all_positions), n_particles, replace=False)
        all_positions = all_positions[idx]
        all_velocities = all_velocities[idx]
    else:
        need = n_particles - len(all_positions)
        t_extra = rng.rand(need) * stream_time
        p_extra = (
            spout_center[None, :]
            + v0_vec[None, :] * t_extra[:, None]
            + 0.5 * g_vec[None, :] * t_extra[:, None] ** 2
        )
        v_extra = v0_vec[None, :] + g_vec[None, :] * t_extra[:, None]
        all_positions = np.concatenate([all_positions, p_extra.astype(np.float32)], axis=0)
        all_velocities = np.concatenate([all_velocities, v_extra.astype(np.float32)], axis=0)

    tau_int = np.linspace(0.0, stream_time, 300)
    v_int = v0_vec[None, :] + g_vec[None, :] * tau_int[:, None]
    sp_int = np.linalg.norm(v_int, axis=1)
    r_int = spout_width * np.sqrt(pour_speed / (sp_int + 1e-8))
    total_volume = float(np.trapz(math.pi * r_int**2 * sp_int, tau_int)) * 0.5
    part_vol = max(total_volume / n_particles, dx**3)
    volumes = np.full(n_particles, part_vol, dtype=np.float32)

    return all_positions[:n_particles], volumes, all_velocities[:n_particles]


def filter_particles_ring_z(positions, volumes, filter_cfg):
    center_xy = np.array(filter_cfg.get("center_xy", [0.5, 0.5]))
    radius_min = filter_cfg.get("radius_min", 0.0)
    radius_max = filter_cfg.get("radius_max", 1.0)
    z_min = filter_cfg.get("z_min", 0.0)
    z_max = filter_cfg.get("z_max", 1.0)

    dx = positions[:, 0] - center_xy[0]
    dy = positions[:, 1] - center_xy[1]
    dist_xy = np.sqrt(dx**2 + dy**2)

    in_z_range = (positions[:, 2] >= z_min) & (positions[:, 2] <= z_max)
    in_ring = (dist_xy >= radius_min) & (dist_xy <= radius_max)

    to_remove = in_z_range & in_ring

    keep_mask = ~to_remove

    filtered_positions = positions[keep_mask]
    filtered_volumes = volumes[keep_mask]

    return filtered_positions, filtered_volumes


def filter_particles_ring_z_natural(positions, volumes, filter_cfg):
    center_xy = np.array(filter_cfg.get("center_xy", [0.5, 0.5]))
    radius_min = filter_cfg.get("radius_min", 0.0)
    radius_max = filter_cfg.get("radius_max", 1.0)
    z_min = filter_cfg.get("z_min", 0.0)
    z_max = filter_cfg.get("z_max", 1.0)

    edge_noise = filter_cfg.get("edge_noise", 0.02)
    z_noise = filter_cfg.get("z_noise", 0.01)
    noise_frequency = filter_cfg.get("noise_frequency", 6)

    dx = positions[:, 0] - center_xy[0]
    dy = positions[:, 1] - center_xy[1]
    dist_xy = np.sqrt(dx**2 + dy**2)
    angle = np.arctan2(dy, dx)

    noise_inner = (
        edge_noise * 0.6 * np.sin(angle * noise_frequency)
        + edge_noise * 0.3 * np.sin(angle * noise_frequency * 2.3 + 1.5)
        + edge_noise * 0.1 * np.sin(angle * noise_frequency * 4.7 + 3.2)
    )
    noise_outer = (
        edge_noise * 0.6 * np.sin(angle * noise_frequency * 1.1 + 0.8)
        + edge_noise * 0.3 * np.sin(angle * noise_frequency * 2.7 + 2.1)
        + edge_noise * 0.1 * np.sin(angle * noise_frequency * 5.1 + 4.5)
    )

    effective_radius_min = radius_min + noise_inner
    effective_radius_max = radius_max + noise_outer

    z_noise_val = z_noise * np.sin(angle * noise_frequency * 0.7 + 2.0)
    effective_z_min = z_min + z_noise_val
    effective_z_max = z_max - z_noise_val * 0.5

    in_z_range = (positions[:, 2] >= effective_z_min) & (positions[:, 2] <= effective_z_max)
    in_ring = (dist_xy >= effective_radius_min) & (dist_xy <= effective_radius_max)

    to_remove = in_z_range & in_ring
    keep_mask = ~to_remove

    filtered_positions = positions[keep_mask]
    filtered_volumes = volumes[keep_mask]

    return filtered_positions, filtered_volumes


def generate_snowfall_particles(emitter_cfg, dx, rng):
    """Snowfall emitter: small clumps ("flakes") of particles spawned at random
    positions inside a box above the scene, falling with a wind-jittered velocity.

    Config keys:
      area_min / area_max : [x, y] extent of the spawn region
      z_range             : [z_lo, z_hi] spawn height band
      flakes_per_step     : number of clumps per emission
      flake_particles     : [k_min, k_max] particles per clump
      flake_radius        : clump radius in units of dx (default 0.6)
      velocity            : mean velocity [vx, vy, vz]
      velocity_jitter     : std of the per-flake velocity perturbation
      particle_volume     : per-particle volume (default (dx/2)^3)
    """
    a0 = np.asarray(emitter_cfg.get("area_min", [0.05, 0.05]), dtype=np.float32)
    a1 = np.asarray(emitter_cfg.get("area_max", [0.95, 0.95]), dtype=np.float32)
    z0, z1 = emitter_cfg.get("z_range", [0.6, 0.8])
    n_flakes = int(emitter_cfg.get("flakes_per_step", 200))
    k0, k1 = emitter_cfg.get("flake_particles", [4, 10])
    rad = float(emitter_cfg.get("flake_radius", 0.6)) * dx
    vel = np.asarray(emitter_cfg.get("velocity", [0.0, 0.0, -0.5]), dtype=np.float32)
    vj = float(emitter_cfg.get("velocity_jitter", 0.05))
    pvol = float(emitter_cfg.get("particle_volume", (0.5 * dx) ** 3))

    centers = np.empty((n_flakes, 3), dtype=np.float32)
    centers[:, :2] = a0 + rng.rand(n_flakes, 2) * (a1 - a0)
    centers[:, 2] = z0 + rng.rand(n_flakes) * (z1 - z0)
    counts = rng.randint(int(k0), int(k1) + 1, size=n_flakes)
    idx = np.repeat(np.arange(n_flakes), counts)
    n = len(idx)
    # uniform points in a ball around each flake centre
    d = rng.randn(n, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    r = rad * rng.rand(n, 1) ** (1.0 / 3.0)
    positions = (centers[idx] + d * r).astype(np.float32)
    flake_vel = vel[None, :] + vj * rng.randn(n_flakes, 3).astype(np.float32)
    velocities = flake_vel[idx].astype(np.float32)
    volumes = np.full(n, pvol, dtype=np.float32)
    return positions, volumes, velocities


def spout_position(keys, t):
    times = np.asarray(keys, dtype=float)
    i = int(np.clip(np.searchsorted(times[:, 0], t) - 1, 0, len(times) - 2))
    w = np.clip((t - times[i, 0]) / (times[i + 1, 0] - times[i, 0]), 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    return times[i, 1:] * (1.0 - w) + times[i + 1, 1:] * w


def generate_spout_particles(emitter_cfg, dx, rng):
    """Continuous pouring stream: each call emits only the slab of liquid that left the
    spout since the previous call (length = speed * emit period), so the stream is built
    by the simulation itself instead of being stamped in as a pre-shaped column.

    The flow ramps up when the pour starts and thins out when it stops, and the spout
    sways slightly, like a hand-held pitcher. Run.py passes the current time and the
    emit period through ``_time`` / ``_period``.

    keys: spout_center, spout_direction, spout_radius, pour_speed, particle_spacing (cells),
          emit_start_time, emit_end_time, ramp_up, ramp_down, sway, sway_freq
    """
    t = float(emitter_cfg.get("_time", 0.0))
    period = float(emitter_cfg.get("_period", 0.01))
    c0 = np.array(emitter_cfg.get("spout_center", [0.5, 0.7, 0.9]), dtype=float)
    d = np.array(emitter_cfg.get("spout_direction", [0.0, -0.3, -0.95]), dtype=float)
    d /= np.linalg.norm(d)
    r0 = float(emitter_cfg.get("spout_radius", 0.04))
    v0 = float(emitter_cfg.get("pour_speed", 1.5))
    s = float(emitter_cfg.get("particle_spacing", 1.0)) * dx
    t0 = float(emitter_cfg.get("emit_start_time", 0.0))
    t1 = float(emitter_cfg.get("emit_end_time", 1.0))
    up = float(emitter_cfg.get("ramp_up", 0.3))
    down = float(emitter_cfg.get("ramp_down", 0.5))
    sway = float(emitter_cfg.get("sway", 0.008))
    freq = float(emitter_cfg.get("sway_freq", 0.7))

    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)

    length = v0 * period
    n_l = max(1, int(round(length / s)))
    g = np.arange(-r0, r0 + s, s)
    uu, vv = np.meshgrid(g, g, indexing="ij")
    pos, vel = [], []
    for li in range(n_l):
        # this layer left the spout (li + 0.5) / n_l of a period ago
        age = period * (li + 0.5) / n_l
        te = t - age
        flow = np.clip((te - t0) / max(up, 1e-6), 0.0, 1.0) * np.clip(
            (t1 - te) / max(down, 1e-6), 0.0, 1.0
        )
        flow = flow * flow * (3.0 - 2.0 * flow)
        if flow <= 0.0:
            continue
        r = r0 * np.sqrt(flow) * (1.0 + 0.04 * np.sin(2 * np.pi * 2.3 * te))
        if r < 0.75 * s:
            continue
        ju = uu + rng.uniform(-0.3, 0.3, uu.shape) * s
        jv = vv + rng.uniform(-0.3, 0.3, vv.shape) * s
        m = ju**2 + jv**2 <= r * r
        lip = spout_position(emitter_cfg["spout_path"], te) if "spout_path" in emitter_cfg else c0
        c = lip + sway * (
            np.sin(2 * np.pi * freq * te) * e1
            + 0.6 * np.sin(2 * np.pi * 1.7 * freq * te + 1.0) * e2
        )
        gvec = np.array([0.0, 0.0, -9.8])
        p = (
            c[None]
            + ju[m][:, None] * e1[None]
            + jv[m][:, None] * e2[None]
            + (v0 * age) * d[None]
            + 0.5 * gvec[None] * age * age
        )
        p += rng.uniform(-0.3, 0.3, (len(p), 1)) * s * d[None]
        pos.append(p)
        vel.append(np.tile(v0 * d + gvec * age, (len(p), 1)))
    if not pos:
        z = np.zeros((0, 3), np.float32)
        return z, np.zeros((0,), np.float32), z
    pos = np.concatenate(pos).astype(np.float32)
    vel = np.concatenate(vel).astype(np.float32)
    # each layer of thickness length / n_l carries pi r^2 * thickness of liquid
    vol = np.full(len(pos), s * s * (length / n_l), np.float32)
    return pos, vol, vel
