import json
import os

import numpy as np
import pytest
import torch

from examples.melt import scene
from heat_mpm.inverse import (
    InverseProblem,
    MaskCamera,
    ParamCodec,
    ParamSpec,
    SilhouetteRenderer,
    apply_params,
)

DEVICE = os.getenv("HEATMPM_TEST_DEVICE", "cpu")


def top_camera(width=48, height=40, f=60.0):
    """Looks straight down at the domain centre from z = 1.5 (camera x = sim x, y = -sim y)."""
    R = np.diag([1.0, -1.0, -1.0])
    t = -R @ np.array([0.5, 0.5, 1.5])
    return MaskCamera(width, height, f, f, width / 2, height / 2, R, t)


def test_codec_and_targets():
    specs = [
        ParamSpec("theta", 250, 273, 260),
        ParamSpec("bottom_coeff", 1, 1000, 30, scale="log"),
        ParamSpec("gravity_x", -2, 2, 0.5),
        ParamSpec("film_h", 0.5, 4, 1),
        ParamSpec("k", 0, 1, 0.2, scale="logit", target="snow.wet_soften"),
    ]
    codec = ParamCodec(specs)
    x0, lo, hi = codec.initial()
    assert x0[1] == pytest.approx(np.log10(30)) and hi[1] == pytest.approx(3)
    values = codec.decode(x0)
    assert values["bottom_coeff"] == pytest.approx(30) and values["k"] == pytest.approx(0.2)
    np.testing.assert_allclose(codec.encode(values), x0)
    assert codec.decode(hi + 5)["theta"] == 273  # clipped to the box
    cfg = scene()
    cfg["boundary_conditions"]["colliders"] = [
        {"type": "dish", "center": [0.5, 0.5, 0.3], "coeffs": [0, 0, 0, 0, 0]},
        {"type": "surface", "point": [0, 0, 0.1], "normal": [0, 0, 1], "surface_type": "slip"},
    ]
    out = apply_params(cfg, specs, values)
    assert out["objects"][0]["material"]["theta"] == 260
    assert out["boundary_conditions"]["bottom_temperature"]["bottom_coeff"] == pytest.approx(30)
    assert out["mpm_settings"]["gravity"] == [0.5, 0.0, -9.8]
    assert out["boundary_conditions"]["colliders"][0]["film_h"] == 1
    assert "film_h" not in out["boundary_conditions"]["colliders"][1]
    assert out["snow"]["wet_soften"] == pytest.approx(0.2)
    assert cfg["objects"][0]["material"]["theta"] == 272.5  # input untouched


def test_camera_conversion(tmp_path):
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = q, [0.1, -0.2, 2.0]
    R_mesh, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    origin, s = np.array([0.3, -1.0, 0.7]), 0.4
    cam = MaskCamera.from_gaussian_splatting(w2c, 0.6, 0.4, 320, 200, R_mesh, origin, s)
    x_world = rng.normal(size=(5, 3))
    x_sim = s * (x_world @ R_mesh.T - origin) + 0.5
    xc = x_world @ w2c[:3, :3].T + w2c[:3, 3]
    uv, z = cam.project(x_sim)
    np.testing.assert_allclose(z, s * xc[:, 2])
    np.testing.assert_allclose(uv[:, 0], cam.fx * xc[:, 0] / xc[:, 2] + 160)
    cam.save(tmp_path / "c.json")
    again = MaskCamera.load(tmp_path / "c.json")
    np.testing.assert_allclose(again.project(x_sim)[0], uv)


def test_silhouette_of_a_box():
    n = 32
    occ = torch.zeros(n, n, n)
    occ[12:20, 12:20, 4:10] = 1.0  # x, y in [0.375, 0.625]
    cam = top_camera()
    mask = SilhouetteRenderer(cam, device="cpu")(occ)
    assert mask.shape == (cam.height, cam.width)
    ys, xs = np.nonzero(mask.numpy())
    # top face at z ~ 0.3 -> depth ~ 1.2; half width 0.125 + kernel support -> ~ 6-7 px from centre
    assert abs(xs.mean() + 0.5 - 24) < 0.6 and abs(ys.mean() + 0.5 - 20) < 0.6
    assert 5 <= (xs.max() - xs.min()) / 2 <= 8
    cut = SilhouetteRenderer(cam, occ_iso=0.5, device="cpu")
    assert cut(occ * 0.4).sum() == mask.sum()  # cut is relative to the interior level
    assert cut.reference == pytest.approx(0.4)


def test_tiny_inverse(tmp_path):
    cfg = scene()
    cfg["mpm_settings"]["device"] = DEVICE
    cam = top_camera()
    spec = [{"name": "theta", "lo": 250.0, "hi": 273.0, "init": 260.0}]
    truth = {"theta": 272.5}
    probe = InverseProblem(cfg, spec, cam, [torch.zeros(40, 48)] * 4, device=DEVICE)
    masks = [m.float().cpu() for _, m in probe.rollout(truth, 6)]
    cfg["inverse"] = {
        "camera": cam.to_dict(),
        "masks": str(tmp_path),
        "train_frames": 4,
        "test_frames": 2,
        "params": spec,
    }
    from PIL import Image

    for i, m in enumerate(masks):
        Image.fromarray((m.numpy() * 255).astype(np.uint8)).save(tmp_path / f"{i:05d}.png")
    problem = InverseProblem.from_config(cfg, device=DEVICE)
    loss, miou = problem.loss(truth)
    assert loss == 0.0 and miou == pytest.approx(1.0)
    res = problem.evaluate(truth, save_dir=tmp_path / "out")
    assert res["test_mIoU"] == pytest.approx(1.0) and len(res["train_IoU"]) == 4
    assert len(list((tmp_path / "out" / "test").glob("*.png"))) == 2


def test_fit_plumbing(tmp_path, monkeypatch):
    pytest.importorskip("cma")
    cam = top_camera()
    spec = [
        {"name": "theta", "lo": 250.0, "hi": 273.0, "init": 255.0},
        {"name": "bottom_coeff", "lo": 1.0, "hi": 1000.0, "init": 10.0, "scale": "log"},
    ]
    problem = InverseProblem(scene(), spec, cam, [torch.zeros(40, 48)], device="cpu")
    calls = []

    def fake_loss(values):
        calls.append(values)
        return (values["theta"] - 265.0) ** 2 + (np.log10(values["bottom_coeff"]) - 2) ** 2, 0.0

    monkeypatch.setattr(problem, "loss", fake_loss)
    best, loss = problem.fit(popsize=6, maxiter=25, out_dir=tmp_path, verbose=False)
    assert abs(best["theta"] - 265.0) < 1.0 and abs(best["bottom_coeff"] - 100) < 30
    n = len(calls)
    assert len((tmp_path / "cma-eval-log.jsonl").read_text().splitlines()) == n
    assert json.loads((tmp_path / "best_params.json").read_text()) == best
    problem.fit(popsize=6, maxiter=25, out_dir=tmp_path, verbose=False)
    assert len(calls) == n  # restart reuses the logged evaluations
