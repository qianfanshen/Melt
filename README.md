<div align="center">

# MELT: Unifying Light, Mechanics, and Heat for Realistic Visual Simulation from and over Images

**3DV 2027**

Qianfan Shen, Chih-Hao Lin, Shenlong Wang<br>
University of Illinois Urbana-Champaign

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](assets/MELT.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2612.24867-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.24867)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://qianfanshen.github.io/Melt/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E.svg?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/qianfanshen/Melt)
[![Citation](https://img.shields.io/badge/Citation-BibTeX-green.svg)](#citation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

![MELT teaser](assets/teaser.jpg)

We present a unified framework for reconstructing and simulating thermo-mechanical-radiative phenomena from real-world images and videos, such as ice cream melting under sunlight. Prior works either rely on synthetic assets or fail to capture coupled heat transfer and phase-change dynamics. Our method addresses these challenges through two key innovations: (1) integrating thermo–mechanical–radiative interactions into the Material Point Method (MPM) for joint physical–visual simulation, and (2) reconstructing and inverting thermal and mechanical attributes (e.g., temperature, viscosity) directly from visual observations. This framework enables realistic, controllable, and physically grounded simulations of thermal processes. Experiments across synthetic and real-world data show superior visual fidelity and physical realism over existing approaches.

## About this code

This repository contains **HeatMPM**, the simulator behind MELT. It couples 3D material point dynamics with grid heat transfer, latent heat and solid–liquid phase change. It includes:

- the forward thermo-mechanical simulator and optional scene effects (radiation, sunlight, environment maps, vapour, pouring; see [EXTENSIONS.md](EXTENSIONS.md)),
- two-way moist-air coupling with evaporation, condensation, sensible heat and momentum exchange on CPU or CUDA ([MODEL.md](MODEL.md)),
- the mask-supervised inverse pipeline used for physical parameter estimation ([INVERSE.md](INVERSE.md)),
- the real-world **kitty** ice-cream capture from the paper as a ready-to-run inverse example ([examples/kitty](examples/kitty)).

It runs without the project website, scene assets, Blender or a display. 3D reconstruction, particle filling, segmentation and the production renderer are not part of this release.

## Quick start

Use a fresh Python 3.11 environment. The package pins Warp 1.9.1, the version used for the numerical checks. Select a PyTorch installation suitable for the machine before installing if you need a specific CUDA build.

```bash
python -m pip install .
python examples/melt.py
heatmpm --config examples/jet.json --device cpu --max-frames 3 -s --path output/jet
```

The first run compiles Warp kernels. The melting example has 64 particles on a 16³ grid. In eight frames it heats the snow to 273.15 K, absorbs latent heat and releases liquid. The jet example emits small batches of warm liquid and tracks vapour separately. These small fixtures use accelerated thermal parameters and demonstrate the API.

For development, use `python -m pip install -e '.[extras,preview,test]'`. The extras group provides SciPy for ice connectivity, scikit-learn for rigid clustering, ImageIO for environment maps and h5py for legacy HDF5 samples. HDR formats need a suitable ImageIO decoder. Preview adds Matplotlib and OpenGL dependencies.

### Forward examples from the paper

The 16 forward scenes (gallery, heating, lighting and material studies) need about 660 MB of inputs hosted on Hugging Face. Run from the source root with a CUDA build of PyTorch:

```bash
hf download qianfanshen/Melt --repo-type dataset --local-dir examples --include "forward/*"
python -m pip install -e '.[extras,moisture]'
python examples/forward/verify.py
python examples/forward/run.py coffee --frames 2
python examples/forward/run.py butter --frames 2
```

**Coffee** and **Butter** use two-way moist-air coupling by default (see [MODEL.md](MODEL.md)). Use `--no-evaporation` to disable water exchange and its latent heat, or `--legacy` to load the original scene settings. See [examples/forward/README.md](examples/forward/README.md) for the full scene list and output formats.

### Inverse: reproduce the kitty result

```bash
python -m pip install '.[inverse]'
cd examples/kitty
heatmpm-inverse eval kitty.json --params paper_params.json --out eval
heatmpm-inverse fit kitty.json --out fit                                # CMA-ES, 160 simulations
```

A CUDA GPU is recommended for the kitty scene (about 45 s per simulation on an A800). See [INVERSE.md](INVERSE.md) for the configuration format and the Python API.

## Python

```python
import numpy as np
from heat_mpm import Simulation, particles

xyz = np.indices((4, 4, 4)).reshape(3, -1).T / 32 + 0.4
snow = dict(
    material_type="snow",
    density=800,
    E=3000,
    nu=0.2,
    theta=272.5,
    melt_temperature=273.15,
    specific_heat=1.0,
    thermal_conductivity=3.0,
    latent_heat=0.02,
)
sim = Simulation(
    {
        "objects": [particles(xyz, 1 / 32**3, material=snow)],
        "mpm_settings": {"n_grid": 16},
        "boundary_conditions": {
            "bottom_temperature": {"enabled": True, "theta_value": 350, "offset_grid": 2}
        },
        "simulation": {"substep_dt": 0.001, "substep_dyn_dt": 0.0005, "sub_frame": 8},
    },
    device="cpu",
)
for frame in sim.frames():
    print(frame.time, frame.temperatures.mean(), (frame.phases == 1).mean())
```

- `simulate(config, device="cuda:0", max_frames=10)` streams a JSON file or mapping. Use `Simulation(config)` to keep state between calls.
- `sim.snapshot()` copies the initial state at index −1 or the current state. `sim.step()` advances one frame and returns a snapshot. `sim.frames(5)` yields up to five more. `sim.finished` includes early stopping.
- `sim.advance()` skips the CPU snapshot. Access the Warp state through `sim.solver.mpm_state`. The optional `check_finite=True` constructor argument checks positions and volumes after each dynamics step.
- Snapshots own their NumPy arrays. Positions and velocities have shape (N, 3). Temperatures, phases, material IDs and the active mask have shape (N,). Emitters can change N. Use `frame.active` to exclude removed particles. Phase 0 means solid and 1 means liquid. Vapour has its own `gas_positions` and `gas_temperatures`, which are None when disabled.
- `heat_mpm.save_frame(sim, directory, surface_only=False)` exports the latest completed frame. Use a new directory for each run. The Python API creates no result files until explicitly asked.

## Scene conventions

The public inputs are the same dictionaries used in JSON. The two files in [examples](examples) are complete, portable scenes. For a file-based object use `type="from_file"`, `path_pos` and `path_vol` pointing to (N, 3) and (N,) NumPy files. Relative paths use the process working directory. In-memory objects accept scalar or per-particle volumes and temperatures, plus optional (N, 3) velocities. An explicit `base_z` moves the lowest particle to that height. The legacy file name tag `ice_cubes` defaults to 0.152.

| Setting | Meaning |
| --- | --- |
| `mpm_settings` | Device, cubic grid resolution `n_grid`, domain length `grid_lim`, gravity and viscosity. The legacy defaults are CUDA device 0, 256³ and unit length. Memory grows cubically. |
| `simulation` | Each output step spans `substep_dt` seconds. Dynamics and heat advance together in increments of at most `substep_dyn_dt`. Use `sub_frame` for the frame limit, optionally `stop_liquid_fraction` and `liquid_hold_frames` for early termination. |
| `material` | Supply positive density and specific heat. Temperatures are kelvin. Latent heat is energy **per particle**. For a mass-specific value L use L × density × rest volume for equal-volume particles. Use consistent units for modulus, conductivity and time. |
| `material_type` | jelly 0, metal 1, sand 2, foam 3, snow 4, plasticine 5, fluid 6, bake 7. The model assigns 6 on melting and 0 on refreezing. Specify `melt_temperature` explicitly. |
| `boundary_conditions` | Bottom and air temperatures, point sources, environment maps, sun, plane, pan and measured dish colliders, SDF contact and optional projection constraints. Keep the particle stencil inside the domain. |
| `latent_over_c` | Optional top-level latent heat per unit mass as L/c in kelvin (ice: 159). Overrides the per-particle `latent_heat`. |

Choose the dynamics step for your material stiffness, grid spacing and velocity. The solver uses explicit updates. The legacy `air_temperature.augmpm_dirichlet` option pins surface particle temperatures after a frame. For SDF contact use CUDA, `sdf.npy` and `meta.json` containing `min_world` and `voxel_size`. Legacy `meta.npy` uses Python pickle and must come from a trusted source.

## Scene effects

See [the moist-air model](MODEL.md) for two-way melting, evaporation, condensation and gas transport, [the extension guide](EXTENSIONS.md) for pouring, motion, ice constraints, fog contact, vapour and lighting, and [INVERSE.md](INVERSE.md) for parameter estimation from video masks. The package excludes 3D reconstruction, asset downloaders and production renderers. The main Warp kernels are compiled for forward execution with limited loop unrolling.

## Command line and output

The installed `heatmpm`, `python -m heat_mpm` and source checkout entry `python heat_mpm/Run.py` use the same runner. Existing `--max_frames` and `--surface_output` spellings work. To protect previous runs, CLI output requires an empty or new directory. `--path` overrides the scene's `output_path`.

| Option | Output |
| --- | --- |
| `-s` | CPU PyTorch tensors in pos, theta, mat, F, rot, cov and phase. First frame is 0000.pt, with phase/phase_0000.pt for the phase field. |
| `--surface-output` | pos, theta and mat. Enabled gas, moisture and snow also produce gas, volume and wet files in either export mode. |
| `--profile` | Frame timings in profile_C2.json, including forcing and effects in the simulation time. |
| `-v` and `--vis` | Diagnostic slices every 50 frames and an interactive OpenGL 3.3 particle preview, respectively. The preview saves PNGs under render. |

## Checks

```bash
python -m pip install -e '.[test]'
python -m pytest -q
HEATMPM_TEST_DEVICE=cuda:0 python -m pytest -q
ruff check .
ruff format --check .
```

The tests include a small reference trajectory, melting, insertion, vapour, finite moisture, contact, sunlight, CLI output and isolation of snapshots. Atomic accumulation can produce small floating-point differences across runs. Full production scenes require their original input assets.

## Acknowledgments

The Warp-based MPM solver in HeatMPM is adapted from [PhysGaussian](https://github.com/XPandora/PhysGaussian) (`mpm_solver_warp`) and built on [NVIDIA Warp](https://github.com/NVIDIA/warp). We thank the authors for making their code publicly available.

## License

This codebase is released under the [Apache License 2.0](LICENSE). Third-party scene assets referenced by the forward examples retain their original licenses (see [examples/forward/CREDITS.md](examples/forward/CREDITS.md)).

## Citation

```bibtex
@inproceedings{melt2027,
  title     = {MELT: Unifying Light, Mechanics, and Heat for Realistic Visual Simulation from and over Images},
  author    = {Qianfan Shen and Chih-Hao Lin and Shenlong Wang},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027}
}
```
