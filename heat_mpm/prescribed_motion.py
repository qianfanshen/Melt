"""Position and acceleration of a vessel with prescribed translation and yaw."""

import math


def pan_translation(t, motion):
    rx, ry = motion["radii"]
    omega = 2 * math.pi * motion["frequency"]
    tau = motion["rise_time"]
    decay = math.exp(-t / tau)
    angle = omega * (t - tau * (1 - decay))
    speed = omega * (1 - decay)
    accel = omega * decay / tau
    if "brake_time" in motion and t > motion["brake_time"]:
        # Apply a smooth deceleration to the same angular time used by rendering.
        t0 = motion["brake_time"]
        k = motion["brake_tau"]
        dt = t - t0
        v0 = omega * (1 - math.exp(-t0 / tau))
        a0 = omega * math.exp(-t0 / tau) / tau
        b = a0 + v0 / k
        e = math.exp(-dt / k)
        angle = (
            omega * (t0 - tau * (1 - math.exp(-t0 / tau)))
            + v0 * k * (1 - e)
            + b * k * (k - (dt + k) * e)
        )
        speed = (v0 + b * dt) * e
        accel = (b - (v0 + b * dt) / k) * e
    c, s = math.cos(angle), math.sin(angle)
    return (rx * (c - 1), ry * s), (
        -rx * (c * speed**2 + s * accel),
        ry * (c * accel - s * speed**2),
    )


def pan_yaw(t, motion):
    """Yaw, angular velocity and acceleration for a wrist-driven pan."""
    amplitude = motion.get("yaw_amplitude", 0.0)
    if not amplitude:
        return 0.0, 0.0, 0.0
    w = 2 * math.pi * motion["yaw_frequency"]
    tau = motion["rise_time"]
    decay = math.exp(-t / tau)
    phase = w * (t - tau * (1 - decay))
    rate = w * (1 - decay)
    drift = motion.get("yaw_drift", 0.0)
    return (
        amplitude * math.sin(phase) + drift * (t - tau * (1 - decay)),
        amplitude * math.cos(phase) * rate + drift * (1 - decay),
        amplitude * (math.cos(phase) * w * decay / tau - math.sin(phase) * rate * rate)
        + drift * decay / tau,
    )


def pan_local_acceleration(t, motion):
    _, (ax, ay) = pan_translation(t, motion)
    angle, _, _ = pan_yaw(t, motion)
    c, s = math.cos(angle), math.sin(angle)
    return (c * ax + s * ay, -s * ax + c * ay)
