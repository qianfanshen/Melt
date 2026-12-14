# Inverse physics

`heat_mpm.inverse` estimates unknown scene parameters, such as the initial temperature, heat-transfer coefficients and viscosity, from object masks of a fixed-camera video. It is the pipeline used for the paper's real-scene results. Each candidate parameter set is simulated with the forward solver. The solver's occupancy grid is rendered into a silhouette from the video camera. CMA-ES then minimises the binary cross-entropy against the observed masks over the training frames. The frames after the training frames are only used to measure extrapolation.

```bash
python -m pip install '.[inverse]'          # adds cma and Pillow
cd examples/kitty
heatmpm-inverse eval kitty.json --params paper_params.json --out eval   # paper parameters
heatmpm-inverse fit kitty.json --out fit                                # full CMA-ES (8 x 20 evaluations)
```

`fit` writes `best_params.json` and `cma-eval-log.jsonl`, with one line per simulation. It then runs the train/test evaluation and writes `eval_results.json` and the rendered masks. An interrupted fit can be restarted with the same `--out`: logged evaluations are reused instead of simulated again. A CUDA device is needed for 256³ scenes; one kitty evaluation of 20 frames takes about a minute on an A800.

## Python

```python
from heat_mpm.inverse import InverseProblem

problem = InverseProblem.from_config("examples/kitty/kitty.json", device="cuda:0")
best, loss = problem.fit(popsize=8, maxiter=20, out_dir="fit")
print(problem.evaluate(best))  # train/test BCE, mIoU and per-frame IoU
scene = problem.scene_for(best)  # plain forward scene for heat_mpm.Simulation
```

`InverseProblem(scene, params, camera, train_masks, test_masks, occ_iso=...)` takes the same pieces without a file. `problem.rollout(values)` yields the rendered mask of every frame. Its `on_frame(index, simulation)` hook can export particles, for example with `heat_mpm.save_frame`.

## Configuration

An inverse configuration is a forward scene plus an `inverse` block. Relative paths in the file are resolved against its directory, including the objects' particle files.

| Key | Meaning |
| --- | --- |
| `camera` | Path to a camera JSON, or the camera itself (see below). |
| `masks`, `mask_glob` | Directory and pattern of the observed masks, sorted by name. White marks the object. Masks are resized to the camera resolution with nearest-neighbour sampling. |
| `frame_stride` | Uniform temporal subsampling of the sorted masks. |
| `train_frames`, `test_frames` | The first frames are fitted. The next ones are only evaluated. |
| `occ_iso` | Optional silhouette cut, as a fraction of the interior occupancy. |
| `params` | Unknowns: `name`, `lo`, `hi`, `init`, `scale` (`lin`, `log` or `logit`), `cma_std_scale` (initial CMA step as a fraction of the box) and an optional `target`. |
| `cma` | Defaults for `popsize`, `maxiter` and `seed` (8, 20, 42). |

Each observed frame is one `simulation.substep_dt` step of the scene. Choose `substep_dt` so the simulated clock spans the video. In the paper, one keyframe of a time-lapse (about 3 min) maps to 0.032–0.08 s of simulation time. This makes the recovered viscosity an effective value.

### Parameters

A parameter is written into the scene before each simulation. `target` is a dotted path: `objects.*` addresses every object, `colliders[dish]` every collider of that type, and integers index lists. Without a target, the paper's names are used:

| Name | Target |
| --- | --- |
| `theta` | `objects.*.material.theta` (initial temperature, K) |
| `latent_heat` | `objects.*.material.latent_heat` (per-particle energy threshold) |
| `thermal_conductivity` | `objects.*.material.thermal_conductivity` |
| `bottom_coeff` | `boundary_conditions.bottom_temperature.bottom_coeff` (contact transfer) |
| `convec_coeff` | `mpm_settings.convec_coeff` (air convection) |
| `viscos_coeff` | `mpm_settings.viscos_coeff` |
| `gravity_x`, `gravity_y` | `mpm_settings.gravity.0` / `.1` (equivalent support tilt) |
| `radiation_coeff`, `heat_src_pos_x/y/z` | `boundary_conditions.radiation.eps_rad` / `.pos.i` |
| `friction_fluid`, `film_h` | `boundary_conditions.colliders[dish].*` (melt-film wall friction, contact-line pinning) |

A top-level `latent_over_c` (kelvin) fixes the latent heat per unit mass as L/c, for example 159 K for ice. It overrides `latent_heat`. With a known L/c, the initial temperature becomes identifiable from the delay before melting starts.

### Camera

```json
{"width": 1600, "height": 896, "fx": 2952.3, "fy": 2942.1, "cx": 800, "cy": 448,
 "shift_px": [-2.0, 3.0], "sim_to_camera": {"R": [[...], [...], [...]], "t": [...]}}
```

The camera is an OpenCV pinhole: `x_cam = R x_sim + t`, with pixel centres at integer + 0.5. It maps simulation coordinates directly, so it already contains the placement of the reconstructed object in the domain. `shift_px` moves the principal point to absorb a residual registration offset. For a 3DGS/COLMAP reconstruction, `MaskCamera.from_gaussian_splatting(w2c, fov_x, fov_y, width, height, R_mesh, origin, scale)` builds it from the reconstruction camera and the transform `x_sim = scale (R_mesh x_world − origin) + 0.5` used to place the object in the domain.
