# Kitty-shaped ice cream (real capture)

This example is the real scene behind the kitty results in the paper (Tab. 2 and the kitty figures): a kitty-shaped ice cream melting on a paper plate at room temperature, filmed as a 40-frame time-lapse from a fixed camera.

| File | Content |
| --- | --- |
| `data/particles_pos.npy`, `data/particles_vol.npy` | Simulation particles (N, 3) and rest volumes (N,), filled from the Gaussian-splatting reconstruction, in the unit simulation domain. |
| `data/camera.json` | Time-lapse camera in simulation coordinates (1600 × 896). See [INVERSE.md](../../INVERSE.md#camera). |
| `data/masks/` | Object masks of the 40 time-lapse frames (Grounded-SAM-2). Every second frame is used: 15 to fit and the last 5 to test. |
| `kitty.json` | Scene and inverse setup of the paper. The plate is a measured dish collider. Air and plate are at 300 K, and L/c is fixed to the value of ice. Eight unknowns: initial temperature, plate contact and air convection coefficients, viscosity, the equivalent plate tilt (lateral gravity), melt-film wall friction and contact-line pinning thickness. |
| `paper_params.json` | The parameters reported in the paper (initial temperature 267.64 K = −5.5 °C). |

```bash
heatmpm-inverse eval kitty.json --params paper_params.json --out eval
heatmpm-inverse fit kitty.json --out fit                                # CMA-ES, 160 simulations
```

To run the fitted scene forward, for example to export particles for rendering or to change the air temperature, use `InverseProblem.scene_for(values)` with `heat_mpm.Simulation`. Values are in normalized simulation units, except temperatures (K). One observed frame is 0.08 s of simulation time.
