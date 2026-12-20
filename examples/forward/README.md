# Forward simulation

HeatMPM 0.1.0.dev5 includes 16 forward scenes. **Coffee** and **Butter** now default to coupled moist air with evaporation. They use the CUDA air solver when MPM runs on CUDA. The other 14 scenes use their existing inputs and schedules.

## Scene configuration

The runner loads the indexed JSON directly. Each current file includes the material, contact, heating, time stepping and all moist-air parameters. The original inputs are available with `--legacy`.

| Scene | Current solver input | Original input | Extra settings |
| --- | --- | --- | --- |
| Coffee | [gallery/coffee.json](gallery/coffee.json) | [legacy/coffee.json](legacy/coffee.json) | [Mist display only](coffee_mist.json) |
| Butter | [gallery/butter.json](gallery/butter.json) | [legacy/butter.json](legacy/butter.json) | Pan motion and heating are in the current solver input. |

Use `--print-config` to inspect a run before allocating a GPU. The output uses absolute input paths for the current checkout. With `--out`, the runner also saves this JSON as `config.json`. Keep the portable gallery files and the data folder together when moving between machines.

```sh
python examples/forward/run.py coffee --print-config
python examples/forward/run.py butter --no-evaporation --print-config
```

## Quick start

The input arrays for all 16 scenes are hosted at [huggingface.co/datasets/qianfanshen/Melt](https://huggingface.co/datasets/qianfanshen/Melt) and are excluded from Git. From the release root, download them into `examples/forward/data/` and run with Python 3.11 and CUDA-enabled PyTorch:

```sh
hf download qianfanshen/Melt --repo-type dataset --local-dir examples --include "forward/*"
python -m pip install -e '.[extras,moisture]'
python examples/forward/verify.py
python examples/forward/run.py
python examples/forward/run.py coffee --device cuda:0 --frames 2 --out output/coffee
python examples/forward/run.py butter --device cuda:0 --frames 2 --out output/butter
```

The first two frames test loading and output. Evaporation starts later, after pouring or melting. Use `--all-frames` in place of `--frames 2` to run the full schedule. Omit `--out` to avoid storing a long trajectory.

## Evaporation and air transport

```sh
python examples/forward/run.py butter --frames 2 --no-evaporation
python examples/forward/run.py coffee --frames 2 --backend cpu
python examples/forward/run.py coffee --frames 2 --legacy
```

- `--no-evaporation` disables surface water exchange and its latent heat. Air still exchanges sensible heat and momentum. Melting and freezing remain active. Use `--evaporation` to select the default explicitly.
- `--backend auto` follows the MPM device for these presets. Use `--backend cpu` to keep the air solve on the host or `--backend cuda` with a CUDA MPM device.
- `--legacy` loads the original Coffee or Butter JSON without the coupled preset. This restores the original heating and vapour settings as well. Use the evaporation switch for controlled comparisons.
- Coupled exports add `moist_air/0000.npz` and subsequent frames with air temperature in K, water mass in kg per cell, cell spacing in m, exchange area and particle inventories. Frame 0000 follows the first completed step. The mechanical phase tensor describes the condensed material.

| Preset | Initial air | Relative humidity | Water mass fraction | Mass transfer | Air grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coffee | 298 K | 50% | 1.00 | 0.0125 m/s | 32³ |
| Butter | 295 K | 65% | 0.16 | 0.0100 m/s | 32³ |

Both presets use the exterior surface estimator with wall and cavity exclusion. Butter uses a 372 K pan, a 368 K bottom boundary, 5% thermal PIC and a factor of 0.93 on the input fusion energy. These values are stored directly in the Butter JSON. See [the model](../../MODEL.md) for units and physical assumptions.

For Python, run this from the source root. As of dev5, `scene("coffee")` and `scene("butter")` return the same coupled configurations as the runner. Remove the old `moist_air_scene(...)` wrapper around these calls. To load a baseline for conversion experiments use `scene(name, legacy=True)`.

```python
from examples.forward.run import scene
from heat_mpm import Simulation

cfg = scene("coffee", evaporation=True)
sim = Simulation(cfg, device="cuda:0")
sim.advance()
print(sim.water.budget())
```

## Optional Coffee mist export

The [optical settings](coffee_mist.json) control mist visibility close to the cup surface. They leave the particle and air solvers unchanged. The gallery film used archived v7 motion and temperatures with a one-way CUDA air replay. A new two-way simulation can produce different motion.

These optional commands require a separate Coffee v7 archive containing the original particle ordering and the `pos`, `theta` and `mat` tensors. Use fresh output directories. Skip this step when running the forward simulation.

```sh
python -m examples.forward.coffee_replay /path/to/coffee_v7 replay
python -m examples.forward.coffee_steam replay steam
```

Use `--no-spread` on the exporter to turn off the display filter. The visible mist estimates excess vapour over saturation. The solver does not track airborne droplets or bubbles.

## Other scenes and output

```sh
python examples/forward/run.py candle --frames 2 --out output/candle
python examples/forward/run.py rime --frames 30
```

For the three HDR cases, use ImageIO with FreeImage (`HDR-FI`) for floating-point radiance. If the plugin binary is missing, install it once with `python -c "import imageio.plugins.freeimage as fi; fi.download()"`. An 8-bit decoder changes the illumination.

- With a scene name, the runner advances one output frame by default. Choose a device with `--device cuda:0`. Several examples use a 256³ grid and Coffee starts with 1.13 million particles.
- Use `--frames N` for a short run or `--all-frames` for the configured schedule. The ice castle can finish early once it is liquid and has completed 120 extra frames.
- Without `--out`, no simulation states are written. Give a new or empty directory to save positions, temperatures and material labels as PyTorch tensors. Add `--full` for deformation gradients, rotations, covariances and phase tensors. Check disk capacity before saving long sequences.
- Rime has a separate NPZ export with particle IDs, world positions, temperatures, frozen and held flags, radius, and rest positions for held particles. Frame zero is the empty initial state. Its output format is independent of `--full`.

## Scene guide

| Group | Runner names | Inputs and source versions |
| --- | --- | --- |
| Gallery | `coffee` | Coffee v7 with initial particles. |
| Gallery | `chocolate_bar`, `candle` | Plate bar v48 with plate SDF. Fine wax with wetting and pooling. |
| Gallery | `ice_castle` | 494,078 particles at 1.9 mm spacing, glass tray contact, staged heating. |
| Gallery | `butter`, `chocolate_shell` | Crown pan with initial temperature field and bed height. Satin shell with separate filling, a moving pour source and a plate height field. |
| Gallery | `rime` | Plant breeze collector, 205,000 incoming droplets, prescribed wind and leaf motion. |
| Heating | `hot_ground`, `lamp`, `convection` | Shared Spot geometry with ground contact, a point source or convection. |
| Lighting | `envmap_000`, `envmap_060`, `envmap_150` | Shared Spot geometry and Secluded Beach 4K HDR with 32 directions at 0°, 60° and 150°. |
| Materials | `bunny_ice`, `bunny_ice_cream`, `bunny_chocolate` | Clear ice, ice cream and chocolate v3 with separate material parameters. |

## Reuse and reproducibility

`index.json` maps names to configs, initial particle counts, grid sizes and frame limits. For Rime the count covers the entire incoming stream. Paths in the JSON files are relative to this folder. The runner resolves them from any working directory. For ordinary cases, the SDK also accepts these files when working inside `examples/forward/`.

```python
from heat_mpm import Simulation

sim = Simulation("gallery/candle.json", device="cuda:0")
frame = sim.step()
print(frame.positions.shape, frame.temperatures.mean())
```

Coffee and Butter also work with `Simulation("gallery/coffee.json")` or `Simulation("gallery/butter.json")` from this directory. Use the runner for the two custom cases. The ice castle uses the contact and heat normalization kernels in `tray.py`. Rime uses prescribed droplet transport and a moving contact surface in `rime.py`. HeatMPM computes heat transfer and freezing for retained droplets. The pack includes the contact data and wind history required to run this example.

Positions are N × 3 and volumes are length N in the corresponding simulation coordinates. Collider folders contain a signed distance field and JSON grid metadata. Use `python examples/forward/verify.py` from the source root to check the input files, array shapes and particle counts. Add scene names to check a subset.

Two presets were reconstructed because their final settings were incomplete.

- `lamp` uses the legacy point source at (0.2, 0.8, 0.8), 320 K and radiation coefficient 400 on the baseline Spot scene.
- `bunny_ice_cream` uses the low latent heat preset (0.001) with estimated viscosity coefficient 5. The isolated particle previously removed during surfacing is omitted at initialization.

Emitters without a recorded seed use zero. See [asset credits](CREDITS.md) before distributing the data.
