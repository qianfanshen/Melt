"""Pinhole camera of the observed video, expressed in simulation coordinates."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MaskCamera:
    """OpenCV pinhole camera: x_cam = R @ x_sim + t, pixel = K @ x_cam / z (pixel centres at i + 0.5).

    `R` and `t` map simulation coordinates (the [0, grid_lim]^3 domain) to camera coordinates, so a
    scene and its masks only need this one transform. `shift_px` moves the principal point to absorb a
    residual image-space registration offset.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray
    t: np.ndarray
    shift_px: tuple = (0.0, 0.0)

    @classmethod
    def from_gaussian_splatting(
        cls, w2c, fov_x, fov_y, width, height, R_mesh, origin, scale, shift_px=(0.0, 0.0)
    ):
        """Camera of a 3DGS/COLMAP reconstruction and the transform that placed the object in the
        simulation domain: x_sim = scale * (R_mesh @ x_world - origin) + 0.5 (see the reconstruction
        preprocessing). `w2c` is the 4x4 world-to-camera matrix (column-vector convention). The
        resulting camera coordinates are the world ones times `scale`, which leaves pixels unchanged."""
        w2c = np.asarray(w2c, dtype=np.float64)
        R_mesh = np.asarray(R_mesh, dtype=np.float64)
        origin = np.asarray(origin, dtype=np.float64).reshape(3)
        R = w2c[:3, :3] @ R_mesh.T
        t = scale * (R @ origin + w2c[:3, 3]) - R @ np.full(3, 0.5)
        fx = width / (2.0 * np.tan(fov_x / 2.0))
        fy = height / (2.0 * np.tan(fov_y / 2.0))
        return cls(
            int(width), int(height), fx, fy, width / 2.0, height / 2.0, R, t, tuple(shift_px)
        )

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as file:
            d = json.load(file)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d):
        return cls(
            int(d["width"]),
            int(d["height"]),
            float(d["fx"]),
            float(d["fy"]),
            float(d["cx"]),
            float(d["cy"]),
            np.asarray(d["sim_to_camera"]["R"], dtype=np.float64),
            np.asarray(d["sim_to_camera"]["t"], dtype=np.float64),
            tuple(d.get("shift_px", (0.0, 0.0))),
        )

    def to_dict(self):
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "shift_px": list(self.shift_px),
            "sim_to_camera": {"R": np.asarray(self.R).tolist(), "t": np.asarray(self.t).tolist()},
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf8")

    def project(self, x_sim):
        """Pixel coordinates (N, 2) and depth (N,) of simulation-space points (N, 3)."""
        xc = np.asarray(x_sim, dtype=np.float64) @ np.asarray(self.R).T + self.t
        u = self.fx * xc[:, 0] / xc[:, 2] + self.cx + self.shift_px[0]
        v = self.fy * xc[:, 1] / xc[:, 2] + self.cy + self.shift_px[1]
        return np.stack([u, v], axis=1), xc[:, 2]
