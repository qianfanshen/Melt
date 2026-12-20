import os

import numpy as np
import pytest

from examples.moisture import scene
from heat_mpm import Simulation
from heat_mpm.interface import ExteriorArea
from heat_mpm.moist_air import AirConfig


def grid(n):
    return (np.indices((n,) * 3).reshape(3, -1).T + 0.5) / n


def test_area_convergence():
    box_errors = []
    for n in (16, 32, 64):
        p = grid(n)
        v = np.full(len(p), n**-3)
        measure = ExteriorArea(v, {})
        box_errors.append(abs(measure(p, v).sum() - 6))
        ball = np.linalg.norm(p - 0.5, axis=1) < 0.5
        assert measure(p[ball], v[ball]).sum() == pytest.approx(np.pi, rel=0.08)
    assert box_errors[0] > box_errors[1] > box_errors[2]
    assert box_errors[-1] < 0.16


def test_sealed_void_and_open_channel():
    n = 32
    p = grid(n)
    radius = np.max(np.abs(p - 0.5), axis=1)
    channel = (np.max(np.abs(p[:, :2] - 0.5), axis=1) < 0.125) & (p[:, 2] > 0.5)
    shell = radius >= 0.25
    probe = shell & (radius < 0.32) & (p[:, 2] < 0.3)

    def exposed(mask):
        v = np.full(mask.sum(), n**-3)
        area = ExteriorArea(v, {})(p[mask], v)
        return area[probe[mask]].sum()

    assert exposed(shell) == 0
    assert exposed(shell & ~channel) > 0


@pytest.mark.parametrize("kind", ["plane", "bed"])
def test_supported_thin_sheet(tmp_path, kind):
    n = 48
    p = grid(n)
    p = p[p[:, 2] < 1 / n]
    v = np.full(len(p), n**-3)
    if kind == "plane":
        bc = {"colliders": [dict(type="surface", point=[0, 0, 0], normal=[0, 0, 1])]}
    else:
        np.save(tmp_path / "bed.npy", np.zeros((3, 3), "f"))
        bc = {"particle_bed": dict(path=tmp_path / "bed.npy", origin=[-0.5, -0.5], spacing=1.0)}
    assert ExteriorArea(v, bc)(p, v).sum() == pytest.approx(1, rel=0.10)
    assert ExteriorArea(v, {})(p, v).sum() == pytest.approx(2, rel=0.10)


def test_cup_and_order_independence():
    n = 48
    p = grid(n)
    p = p[(np.hypot(p[:, 0] - 0.5, p[:, 1] - 0.5) < 0.4) & (p[:, 2] < 0.5)]
    v = np.full(len(p), n**-3)
    cup = dict(type="cylinder_cup", center=[0.5, 0.5, 0], radius=0.4, height=0.9)
    measure = ExteriorArea(v, {"colliders": [cup]})
    a = measure(p, v)
    assert a.sum() == pytest.approx(np.pi * 0.4**2, rel=0.15)
    assert not a[p[:, 2] < 0.4].any()
    np.testing.assert_allclose(a, measure(p[::-1], v[::-1])[::-1])


def test_small_drop_and_empty():
    v = np.array([1.0e-9])
    measure = ExteriorArea(v, {})
    assert measure(np.empty((0, 3)), np.empty(0)).shape == (0,)
    assert measure(np.zeros((1, 3)), v).sum() == pytest.approx(np.cbrt(36 * np.pi * 1.0e-18))


def test_moist_exchange_independent_of_caps():
    cfg = scene()
    cfg["moist_air"].update(interface="exterior", thermal_pic=0.05)
    cfg["boundary_conditions"].update(particles_beta=100, particles_alpha=0.99)
    sim = Simulation(cfg, device=os.getenv("HEATMPM_TEST_DEVICE", "cpu"))
    assert not sim.water.needs_caps

    def no_caps(*args):
        pytest.fail("legacy particle detector should not be used")

    sim.solver.update_geometry = no_caps
    state = sim.step()
    a = state.moist_air["exchange_area_m2"]
    assert a.sum() > 0
    assert sim.water.evaporated > 0
    assert sim.water.condensed > 0
    assert sim.water.budget()["water_kg"] == pytest.approx(
        sim.water.initial["water_kg"], rel=1.0e-13
    )
    assert np.array_equal(sim.solver.mpm_state.particle_bc.numpy(), a > 0)
    sim.water.area.fill(0.0)
    assert a.sum() > 0


def test_config_validation():
    with pytest.raises(ValueError, match="interface"):
        AirConfig(interface="typo")
    with pytest.raises(ValueError, match="thermal_pic"):
        AirConfig(thermal_pic=1.01)


def test_timed_plane_and_dish():
    n = 32
    p = grid(n)
    v = np.full(len(p), n**-3)
    p[:, 2] += 1.0
    bc = {
        "colliders": [
            dict(
                type="surface",
                normal=(0, 0, 1),
                point_offset=(0, 0, 0),
                use_bottom_z=True,
                start_time=0.5,
            )
        ]
    }
    measure = ExteriorArea(v, bc, bottom=1.0)
    assert measure(p, v, time=0).sum() > 5.5
    a = measure(p, v, time=0.5)
    assert a.sum() == pytest.approx(5, rel=0.06)
    dish = {"colliders": [dict(type="dish", center=[0, 0, 1], coeffs=[0] * 5)]}
    np.testing.assert_array_equal(a, ExteriorArea(v, dish)(p, v))


def test_exterior_mixed_phase_insertion():
    cfg = scene()
    cfg["moist_air"].update(interface="exterior", thermal_pic=0.05)
    cfg["emitter"] = dict(
        enabled=True,
        type="circle",
        seed=7,
        center=[0.06, 0.06, 0.065],
        particles_per_step=8,
        emit_interval=1,
        material=cfg["objects"][0]["material"],
    )
    sim = Simulation(cfg, device=os.getenv("HEATMPM_TEST_DEVICE", "cpu"))
    for frame in sim.frames(2):
        assert frame.moist_air["exchange_area_m2"].shape == frame.temperatures.shape
        b = sim.water.budget()
        assert b["injected_kg"] > 0
        np.testing.assert_allclose(
            b["water_kg"] - b["injected_kg"], sim.water.initial["water_kg"], atol=1.0e-18
        )
