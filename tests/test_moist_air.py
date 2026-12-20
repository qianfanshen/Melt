import os

import numpy as np
import pytest

from examples.moisture import scene
from heat_mpm import Simulation, load_config, save_frame
from heat_mpm.moist_air import AirConfig, MoistAir, neighbors, saturation_pressure

DEVICE = os.getenv("HEATMPM_TEST_DEVICE", "cpu")


def test_water_pressure():
    np.testing.assert_allclose(
        saturation_pressure([273.16, 293.15, 373.15]), [611.657, 2339.3, 101418], rtol=0.0002
    )
    with pytest.raises(ValueError):
        saturation_pressure(240.0)


def test_pressure_projection_and_transport():
    air = MoistAir(AirConfig(cells=6, gravity=0.0), 0.12)
    rng = np.random.default_rng(2)
    air.momentum[:] = rng.normal(size=air.momentum.shape) * air.dry
    air.water[1, 2, 3] *= 0.9
    before = air.state.sum(axis=(0, 1, 2))
    divergence = np.zeros_like(air.water)
    for axis, speed in enumerate(air.project()):
        lo, hi = neighbors(axis)
        divergence[lo] += speed
        divergence[hi] -= speed
    assert abs(divergence).max() < 1e-12
    air.advance(0.08)
    assert air.water.min() >= 0
    np.testing.assert_allclose(air.state.sum(axis=(0, 1, 2))[:2], before[:2], rtol=1e-13)


@pytest.mark.parametrize("rh,sign", [(0.0, 1), (0.6, 1), (1.0, 0), (1.2, -1)])
def test_signed_exchange_and_impulse(rh, sign):
    cfg = AirConfig(cells=3, relative_humidity=rh, gravity=0.0)
    air = MoistAir(cfg, 0.1)
    total = air.state.sum(axis=(0, 1, 2))
    n = 64
    one = np.ones(n)
    z = np.zeros((n, 3))
    # All surfaces share one cell and see the same humidity.
    flux = air.exchange(
        1.0,
        z,
        z + 0.1,
        one * cfg.temperature,
        one * 1e-3,
        one * 0.02,
        one * 80.0,
        one * 0.02,
        lambda q: one,
    )
    assert air.water.min() >= 0
    if sign:
        assert (flux.mass * sign > 0).all()
    else:
        assert np.max(abs(flux.mass)) < 1e-18
    np.testing.assert_allclose(
        air.state.sum(axis=(0, 1, 2)) - total,
        np.r_[flux.mass.sum(), flux.heat.sum(), flux.momentum.sum(axis=0)],
        atol=3e-14,
        rtol=1e-11,
    )


def test_exhaustion_and_solid_mask():
    air = MoistAir(AirConfig(cells=2, relative_humidity=0.0), 1.0)
    one = np.ones(3)
    z = np.zeros((3, 3))
    flux = air.exchange(
        1.0, z, z, one * 330, one, one, one * 4180, np.array([1e-10, -1, 0]), lambda q: one
    )
    np.testing.assert_allclose(flux.mass, [1e-10, 0, 0], atol=1e-21)


def test_closed_box_and_save(tmp_path):
    sim = Simulation(scene(), device=DEVICE, check_finite=True)
    initial = sim.water.initial
    a = sim.snapshot()
    for frame in sim.frames():
        pass
    b = sim.water.budget()
    assert b["evaporated_kg"] > 0 and b["condensed_kg"] > 0
    assert b["water_kg"] == pytest.approx(initial["water_kg"], rel=1e-13, abs=0)
    assert b["enthalpy_J"] == pytest.approx(initial["enthalpy_J"], rel=1e-6)
    assert frame.temperatures[:27].mean() < 315 and frame.temperatures[27:].mean() > 278
    assert frame.moist_air["mass_kg"][:27].sum() < a.moist_air["mass_kg"][:27].sum()
    assert frame.moist_air["mass_kg"][27:].sum() > a.moist_air["mass_kg"][27:].sum()
    assert np.all(frame.moist_air["water_kg"] >= 0)
    assert np.abs(sim.solver.mpm_state.particle_mass.numpy() - sim.water.mass).max() < 2e-12
    save_frame(sim, tmp_path)
    with np.load(tmp_path / "moist_air/0039.npz") as disk:
        np.testing.assert_array_equal(frame.moist_air["water_kg"], disk["water_kg"])


def test_partial_melt_reverse_and_overshoot():
    cfg = scene()
    cfg["moist_air"]["fusion_heat"] = 41800.0
    sim = Simulation(cfg, device=DEVICE)
    st = sim.solver.mpm_state
    tm = sim.solver.mpm_model.m_theta.numpy()
    latent = sim.solver.mpm_model.latent_heat.numpy()
    st.particle_theta.assign(tm - 4.0)
    sim.water._project()
    np.testing.assert_allclose(st.particle_U.numpy() / latent, 0.6, atol=2e-6)
    np.testing.assert_allclose(st.particle_theta.numpy(), tm)
    st.particle_theta.assign(tm - 9.0)
    sim.water._project()
    assert np.all(st.particle_phase.numpy() == 0)
    np.testing.assert_allclose(st.particle_theta.numpy(), tm - 3.0)
    st.particle_theta.assign(tm + 17.0)
    sim.water._project()
    assert np.all(st.particle_phase.numpy() == 1)
    np.testing.assert_allclose(st.particle_theta.numpy(), tm + 7.0)


def test_injection_and_finite_moisture():
    cfg = scene()
    cfg["moist_air"].update(
        water_fraction=1e-7, relative_humidity=0.0, mass_transfer=1.0, fusion_heat=333550.0
    )
    cfg["emitter"] = dict(
        seed=7,
        enabled=True,
        type="circle",
        center=[0.06, 0.06, 0.065],
        particles_per_step=8,
        emit_interval=1,
        material=cfg["objects"][0]["material"],
    )
    sim = Simulation(cfg, device=DEVICE)
    for frame in sim.frames(2):
        assert (sim.water.mass >= sim.water.dry).all()
        b = sim.water.budget()
        assert b["injected_kg"] > 0
        np.testing.assert_allclose(
            b["water_kg"] - b["injected_kg"], sim.water.initial["water_kg"], atol=1e-18
        )
    assert len(frame.positions) == 70
    assert np.any(sim.water.mass == sim.water.dry)
    np.testing.assert_allclose(frame.moist_air["fusion_J"] / sim.water.mass, 333550.0, rtol=1e-6)


@pytest.mark.parametrize("key", ["gas", "evaporation", "infiltration"])
def test_no_double_counting(key):
    cfg = scene()
    cfg[key] = dict(enabled=True)
    with pytest.raises(ValueError, match=key):
        load_config(cfg)


def test_heat_pulse_across_three_phases():
    from examples.phase_cycle import cycle

    history = list(cycle(DEVICE, steps=40))
    assert history[0]["liquid_fraction"] == history[-1]["liquid_fraction"] == 0.0
    assert history[20]["liquid_fraction"] == 1.0
    assert history[-1]["evaporated_ug"] > 0 and history[-1]["condensed_ug"] > 0
    assert max(abs(r["water_error_kg"]) for r in history) < 1e-17
    assert max(abs(r["heat_error_J"]) for r in history) < 5e-5
