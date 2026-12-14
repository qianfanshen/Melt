import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from examples.melt import scene
from heat_mpm import Simulation, extras, load_config, save_frame, simulate
from heat_mpm.cli import main
from heat_mpm.scene import object_arrays

DEVICE = os.getenv("HEATMPM_TEST_DEVICE", "cpu")


def test_light_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, heat_mpm; assert not {'warp','torch','glfw','matplotlib','scipy'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_melting_and_independent_frames(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = scene()
    cfg["output_path"] = "unused"
    sim = Simulation(cfg, device=DEVICE, check_finite=True)
    initial = sim.snapshot()
    assert initial.index == -1 and np.all(initial.phases == 0)
    first = sim.step()
    saved = first.positions.copy()
    frames = list(sim.frames())
    assert len(frames) == 7
    assert frames[-1].time == pytest.approx(0.008)
    assert np.all(frames[-1].phases == 1) and np.all(frames[-1].material_ids == 6)
    assert np.all(frames[-1].temperatures > 273.15)
    assert np.all(np.isfinite(frames[-1].positions))
    np.testing.assert_array_equal(saved, first.positions)
    assert np.all(first.phases == 0)
    np.testing.assert_array_equal(initial.positions, cfg["objects"][0]["positions"])
    assert not list(tmp_path.iterdir())
    with pytest.raises(StopIteration):
        sim.step()


def test_short_baseline():
    cfg = scene()
    cfg["objects"][0]["material"]["theta"] = 262.0
    frames = list(simulate(cfg, device=DEVICE, max_frames=3))
    # Means from the original CUDA solver on the same 16^3 grid.
    np.testing.assert_allclose(
        [f.temperatures.mean() for f in frames], [262.35165, 262.7019, 263.05074], rtol=0, atol=2e-4
    )
    np.testing.assert_allclose(
        [f.positions.mean() for f in frames], [0.44687256, 0.44686684, 0.4468579], atol=2e-7
    )
    assert all((f.phases == 0).all() for f in frames)


def test_stop_and_wetness(tmp_path):
    cfg = scene()
    cfg["snow"] = {"wet_soften": 1.0}
    cfg["simulation"].update(stop_liquid_fraction=1.0, liquid_hold_frames=2)
    sim = Simulation(cfg, device=DEVICE)
    frames = list(sim.frames())
    assert 2 < len(frames) < 8 and (frames[-2].phases == 1).all()
    save_frame(sim, tmp_path, surface_only=True)
    assert np.load(next((tmp_path / "wet").glob("*.npy"))).shape == (64,)
    assert not (tmp_path / "F").exists()


def test_emitter_and_gas(tmp_path):
    cfg = scene()
    liquid = dict(
        cfg["objects"][0]["material"], material_type="fluid", theta=330.0, melt_temperature=275.0
    )
    # Use a small occlusion radius to expose the surface of the eight-particle jet.
    cfg["boundary_conditions"]["particles_alpha"] = 0.04
    cfg["emitter"] = dict(
        seed=7,
        enabled=True,
        type="circle",
        center=[0.5, 0.5, 0.65],
        particles_per_step=8,
        emit_interval=1,
        material=liquid,
    )
    cfg["gas"] = dict(
        enabled=True,
        T_air=270.0,
        T_evap=280.0,
        evap_coeff=10.0,
        energy_per_parcel=1.0e-6,
        max_spawn_per_frame=12,
        top_surface_only=False,
    )
    sim = Simulation(cfg, device=DEVICE)
    a, b = sim.frames(2)
    assert len(a.positions) == 72 and len(b.positions) == 80
    assert (b.phases[-16:] == 1).all()
    assert "_time" not in cfg["emitter"]
    np.testing.assert_allclose(sim.solver.mpm_model.m_theta.numpy(), [273.15] * 64 + [275.0] * 16)
    assert len(b.gas_positions) > 0 and len(b.gas_positions) == len(b.gas_temperatures)
    save_frame(sim, tmp_path)
    assert (tmp_path / "gas/0001.pt").is_file()


@pytest.mark.parametrize(
    "key,value",
    [("substep_dt", 0), ("substep_dyn_dt", -1), ("sub_frame", 2.5), ("stop_liquid_fraction", 1.1)],
)
def test_invalid_schedule(key, value):
    cfg = scene()
    cfg["simulation"][key] = value
    with pytest.raises(ValueError, match=key):
        load_config(cfg)


def test_filtered_fields_and_bad_inputs():
    obj = scene()["objects"][0]
    obj["temperatures"] = np.arange(64)
    obj["velocities"] = np.broadcast_to(np.arange(64)[:, None], (64, 3))
    obj["filter"] = dict(enabled=True, z_min=0.46)
    x, vol, v, t = object_arrays(obj, 1.0)
    assert 0 < len(x) < 64 and len(x) == len(vol)
    np.testing.assert_array_equal(t, v[:, 0])
    np.testing.assert_array_equal(x, obj["positions"][t.astype(int)])
    with pytest.raises(ValueError, match="volumes"):
        object_arrays(dict(obj, volumes=-1), 1.0)
    with pytest.raises(ValueError, match="positions"):
        object_arrays(dict(obj, positions=np.zeros((64, 2))), 1.0)


def test_cli_file_scene(tmp_path):
    cfg = scene()
    obj = cfg["objects"][0]
    x = tmp_path / "x.npy"
    vol = tmp_path / "vol.npy"
    np.save(x, obj["positions"])
    np.save(vol, np.full(64, obj["volumes"], "f"))
    cfg["objects"] = [
        dict(type="from_file", material=obj["material"], path_pos=str(x), path_vol=str(vol))
    ]
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(cfg))
    out = tmp_path / "saved"
    main(
        [
            "--config",
            str(path),
            "--path",
            str(out),
            "-s",
            "--profile",
            "--max_frames",
            "1",
            "--device",
            DEVICE,
        ]
    )
    assert {p.name for p in out.iterdir()} == {
        "pos",
        "mat",
        "theta",
        "phase",
        "F",
        "rot",
        "cov",
        "profile_C2.json",
    }
    assert torch.load(out / "pos/0000.pt", weights_only=True).shape == (64, 3)
    assert torch.load(out / "phase/phase_0000.pt", weights_only=True).shape == (64,)
    assert json.loads((out / "profile_C2.json").read_text())["frames_total"] == 1
    with pytest.raises(SystemExit):
        main(["--config", str(path), "--path", str(out), "-s"])


def test_extras():
    dirs, w = extras.sun_sky_samples(45.0, 45.0)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1.0e-6)
    assert w.sum() == pytest.approx(1.0)
    motion = dict(radii=[0.01, 0.015], frequency=0.5, rise_time=0.8)
    assert extras.pan_translation(0.0, motion)[0] == (0.0, 0.0)
    x, vol, v = extras.emit(dict(type="snowfall", flakes_per_step=2, flake_particles=[4, 4]), 0.02)
    assert len(x) == 8 and len(vol) == len(v) == len(x)
    assert np.all(vol > 0)


def test_ice_and_shell_constraints():
    for key, settings in [
        ("rigid_ice", dict(spacing=1 / 32, floor=0.39, passive_temperature_range=[250.0, 320.0])),
        ("tempered_shell", dict(contact_radius=0.02)),
    ]:
        cfg = scene()
        cfg["boundary_conditions"][key] = settings
        step = Simulation(cfg, device=DEVICE).step()
        np.testing.assert_allclose(step.positions, cfg["objects"][0]["positions"], atol=1.0e-6)


def test_bed_motion_and_sparse_heat(tmp_path):
    cfg = scene()
    path = tmp_path / "bed.npy"
    np.save(path, np.full((16, 16), 0.405, "f"))
    cfg["boundary_conditions"]["particle_bed"] = dict(
        path=path, origin=[0.0, 0.0], spacing=1 / 16, clearance=0.001
    )
    cfg["mpm_settings"].update(
        sparse_heat=True,
        prescribed_translation=dict(
            radii=[0.01, 0.01],
            frequency=0.5,
            rise_time=0.4,
            yaw_amplitude=0.1,
            yaw_frequency=0.3,
            rotation_centre=[0.45, 0.45],
        ),
    )
    frame = Simulation(cfg, device=DEVICE).step()
    assert frame.positions[:, 2].min() >= 0.4059
    assert np.isfinite(frame.temperatures).all()


def test_infiltration():
    cfg = scene()
    cfg["infiltration"] = dict(enabled=True, rate=1.0e8, z_max=0.6, max_speed=10.0)
    frame = list(simulate(cfg, device=DEVICE, max_frames=5))[-1]
    assert not frame.active.any()


@pytest.mark.parametrize("method", ["fps", "bridson"])
def test_sphere_sampling(method):
    x, v = extras.sample_poisson_in_shape("sphere", 16, radius=0.15, seed=12, method=method)
    assert x.shape == (16, 3) and np.all(np.linalg.norm(x, axis=1) <= 0.15)
    assert v.sum() == pytest.approx(4 * np.pi * 0.15**3 / 3)


@pytest.mark.parametrize("kind", ["circle", "snowfall", "pour", "pour_parabolic", "spout"])
def test_reproducible_emission(kind):
    spec = {"type": kind, "particles_per_step": 12, "flakes_per_step": 2, "seed": 3}
    a = extras.emit(spec, 0.01, time=0.5)
    b = extras.emit(spec, 0.01, time=0.5)
    assert len(a[0]) > 0 and len(a[0]) == len(a[1]) == len(a[2])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_sun_and_climate():
    cfg = scene()
    cfg["boundary_conditions"].update(
        sun_radiation=dict(
            enabled=True,
            theta_value=400.0,
            n_sky=1,
            keyframes=[dict(time=0.0, strength=0.0), dict(time=0.002, strength=1.0)],
        ),
        colliders=[
            dict(type="surface", point=[0.0, 0.0, 0.3], normal=[0.0, 0.0, 1.0], surface_type="slip")
        ],
    )
    cfg["climate_schedule"] = dict(
        keyframes=[dict(time=0.0, T_bottom=300.0), dict(time=0.002, T_bottom=310.0)]
    )
    sim = Simulation(cfg, device=DEVICE)
    sim.advance()
    f = sim.step()
    assert sim.solver.mpm_model.T_bottom == pytest.approx(305.0)
    assert sim.solver.radiation_directional_params[0].eps_rad == pytest.approx(0.5)
    assert np.isfinite(f.temperatures).all()


def test_finite_moisture():
    cfg = scene()
    cfg["objects"][0]["material"].update(material_type="fluid", theta=330.0)
    cfg["boundary_conditions"]["particles_alpha"] = 0.04
    cfg["gas"] = dict(
        enabled=True,
        T_air=270.0,
        T_evap=280.0,
        energy_per_parcel=1.0e-5,
        water_mass_fraction=0.1,
        water_latent_heat=1.0e3,
        evap_coeff=10.0,
    )
    sim = Simulation(cfg, device=DEVICE)
    initial = sim.solver.mpm_state.particle_mass.numpy().copy()
    sim.advance()
    final = sim.solver.mpm_state.particle_mass.numpy()
    assert final.sum() < initial.sum()
    assert (final >= 0.9 * initial).all()


def test_rime_collector():
    tri = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]])
    collector = extras.RimeCollector(tri, pitch=0.1, radius=0.1)
    assert collector.depth[5, 5] == pytest.approx(0.9)
    collector.freeze([[0.2, 0.2, 0.9]], [0])
    assert collector.obstacle[5, 5] == 0
    assert collector.depth[5, 5] == pytest.approx(0.7)
    masked = extras.RimeCollector(
        tri, pitch=0.1, radius=0.1, uv_faces=np.zeros((1, 3, 2)), mask=np.zeros((2, 2))
    )
    assert np.isinf(masked.depth).all()
