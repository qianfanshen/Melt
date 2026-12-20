"""Parity at identical inputs. CUDA cases are opt-in on a GPU test runner."""

import os

import numpy as np
import pytest

from examples.moisture import scene
from heat_mpm import Simulation
from heat_mpm.moist_air import AirConfig, MoistAir

DEVICE = os.getenv("HEATMPM_TEST_DEVICE", "cpu")
cuda = pytest.mark.skipif(not DEVICE.startswith("cuda"), reason="Set HEATMPM_TEST_DEVICE=cuda:0")


def test_disabled_transfer_keeps_heat_and_drag():
    air = MoistAir(AirConfig(cells=4, evaporation=False), 0.1)
    x = np.full((2, 3), 0.04)
    m = np.full(2, 0.01)
    before = air.water.copy()

    def forbidden(_):
        raise AssertionError("mass limiter must not run")

    flux = air.exchange(0.01, x, x, np.array([320.0, 280.0]), m, m, 4180 * m, m, forbidden)
    np.testing.assert_array_equal(air.water, before)
    assert not flux.mass.any()
    assert flux.heat[0] > 0 > flux.heat[1] and flux.momentum.any()


@pytest.mark.parametrize(
    "key,value", [("evaporation", 1), ("evaporation", "off"), ("backend", "unknown")]
)
def test_switch_validation(key, value):
    with pytest.raises(ValueError, match=key):
        AirConfig(**{key: value})


def test_backend_mismatch():
    cfg = scene()
    cfg["moist_air"].update(backend="cuda")
    with pytest.raises(ValueError, match="on CUDA"):
        Simulation(cfg, device="cpu")


@pytest.mark.parametrize("enabled", [True, False])
def test_coupled_toggle(enabled):
    cfg = scene()
    cfg["moist_air"].update(interface="exterior", evaporation=enabled)
    sim = Simulation(cfg, device=DEVICE)
    w = sim.water
    assert w.cuda == DEVICE.startswith("cuda")
    start = w.mass.copy()
    for _ in range(6):
        sim.advance()
    b = w.budget()
    assert (b["evaporated_kg"] > 0) == enabled
    assert (b["condensed_kg"] > 0) == enabled
    assert b["water_kg"] == pytest.approx(w.initial["water_kg"], rel=1.0e-13)
    if not enabled:
        np.testing.assert_array_equal(w.mass, start)


@cuda
@pytest.mark.parametrize("extra_diffusion", [0.0, 0.0006])
def test_cuda_pressure_exchange_and_transport(extra_diffusion):
    import torch

    from heat_mpm.cuda_air import CudaAir

    rng = np.random.default_rng(331)
    cfg = AirConfig(cells=12, horizontal_diffusivity=extra_diffusion)
    cpu, gpu = MoistAir(cfg, 0.24), CudaAir(cfg, 0.24, DEVICE)
    cpu.momentum[:] = rng.normal(size=cpu.momentum.shape) * cpu.dry * 0.5
    gpu.state.copy_(torch.from_numpy(cpu.state))
    x = rng.uniform(0.02, 0.22, size=(700, 3))
    m = np.full(len(x), 0.00001)
    inputs = (x, rng.normal(size=x.shape), rng.uniform(275.0, 344.0, len(x)), m, m, 4180 * m, m)
    ref = cpu.exchange(0.01, *inputs, lambda q: m)
    args = [torch.as_tensor(a, device=DEVICE) for a in inputs]
    actual = gpu.exchange(0.01, *args, lambda q: args[4])
    for k in ("mass", "heat", "momentum"):
        np.testing.assert_allclose(
            getattr(actual, k).cpu().numpy(), getattr(ref, k), atol=1e-13, rtol=1e-10
        )
    for _ in range(4):
        cpu.advance(0.01)
        gpu.advance(0.01)
    np.testing.assert_allclose(gpu.state.cpu().numpy(), cpu.state, atol=1e-13, rtol=1e-11)


@cuda
def test_cuda_area_matches_host_with_cavities_and_contact():
    import torch

    from heat_mpm.cuda_interface import CudaExterior
    from heat_mpm.interface import ExteriorArea

    n = 32
    x = (np.indices((n,) * 3).reshape(3, -1).T + 0.5) / n
    mask = np.max(abs(x - 0.5), axis=1) >= 0.25
    v = np.full(len(x), n**-3)
    bc = {"colliders": [dict(type="surface", point=[0, 0, 0], normal=[0, 0, 1])]}
    cpu = ExteriorArea(v, bc)
    tx, tv = [torch.as_tensor(a, device=DEVICE) for a in (x, v)]
    gpu = CudaExterior(tv, bc)
    for active in (
        mask,
        mask & ~((abs(x[:, 0] - 0.5) < 0.11) & (abs(x[:, 1] - 0.5) < 0.11) & (x[:, 2] > 0.5)),
        mask & False,
    ):
        ref = np.zeros(len(x))
        ref[active] = cpu(x[active], v[active])
        val = gpu(tx, tv, active=torch.as_tensor(active, device=DEVICE))
        np.testing.assert_allclose(val.cpu().numpy(), ref, rtol=2.0e-5, atol=1.0e-9)


@cuda
def test_device_insertion_and_snapshot():
    cfg = scene()
    cfg["moist_air"].update(interface="exterior", backend="cuda", fusion_heat=333550.0)
    cfg["emitter"] = dict(
        enabled=True,
        type="circle",
        seed=7,
        center=[0.06, 0.06, 0.065],
        particles_per_step=5,
        emit_interval=1,
        material=cfg["objects"][0]["material"],
    )
    sim = Simulation(cfg, device=DEVICE)
    grid = sim.solver.mpm_state.grid_m.ptr
    for i in range(5):
        frame = sim.step()
        assert sim.solver.mpm_state.grid_m.ptr == grid
        assert len(frame.positions) == 54 + 5 * (i + 1)
        assert sim.water.air.water.is_cuda and sim.water._mass.is_cuda
        assert np.all(frame.material_ids[-5:] == 6)
        b = sim.water.budget()
        expected = b["injected_kg"] + sim.water.initial["water_kg"]
        assert abs(b["water_kg"] - expected) <= 16 * np.spacing(expected)
    old = frame.moist_air["mass_kg"].copy()
    sim.water.add_heat(1.0e-5)
    sim.advance()
    np.testing.assert_array_equal(frame.moist_air["mass_kg"], old)
