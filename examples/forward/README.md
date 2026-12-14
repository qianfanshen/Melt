# Forward simulation inputs

This pack contains 16 solver examples with their initial particle arrays, contact geometry, heat sources and schedules. It requires the HeatMPM source package. The inputs are hosted at [huggingface.co/datasets/qianfanshen/Melt](https://huggingface.co/datasets/qianfanshen/Melt) and are excluded from Git. From the release root, run `hf download qianfanshen/Melt --repo-type dataset --local-dir examples --include "forward/*"`.

## Quick start

Run these commands from the HeatMPM release root. Verification uses NumPy and reads the files without launching CUDA.

```sh
python -m pip install '.[extras]'
python examples/forward/verify.py
python examples/forward/run.py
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

Use the runner for two custom cases. The ice castle uses the contact and heat normalization kernels in `tray.py`. Rime uses prescribed droplet transport and a moving contact surface in `rime.py`. HeatMPM computes heat transfer and freezing for retained droplets. The pack includes the contact data and wind history required to run this example.

Positions are N × 3 and volumes are length N in the corresponding simulation coordinates. Collider folders contain a signed distance field and JSON grid metadata. `SHA256SUMS` covers the index, scene configs and 32 input files. Run verification on an unmodified copy. For experiments, copy the config you want to edit.

Two presets were reconstructed because their final settings were incomplete.

- `lamp` uses the legacy point source at (0.2, 0.8, 0.8), 320 K and radiation coefficient 400 on the baseline Spot scene.
- `bunny_ice_cream` uses the low latent heat preset (0.001) with estimated viscosity coefficient 5. The isolated particle previously removed during surfacing is omitted at initialization.

Emitters without a recorded seed use zero. The three HDR sample sets match archived directions and weights within 3e-8. A complete Rime run produced 67,870 frozen droplets at 28.8 s. These checks do not establish frame-by-frame agreement for the other scenes.

Rendering meshes, textures, videos, inverse fitting data, cached trajectories and Blender project files are outside the scope of this pack. See [asset credits and outstanding checks](CREDITS.md) before distributing it.
