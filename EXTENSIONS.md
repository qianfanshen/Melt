# Scene effects

Use a scene dictionary for an entire sequence. For a running simulation, the functions in `heat_mpm.extras` accept `sim.solver` when they need the live Warp state. Keep the high-level `sim.advance()` or `sim.step()` loop so frame-level effects run in order.

## Sources and sampling

```python
from heat_mpm import extras

points, volumes = extras.sample_poisson_in_shape(
    "sphere", 128, center=(0.5, 0.5, 0.5), radius=0.1, seed=17
)
jet = dict(
    type="spout",
    spout_center=[0.5, 0.5, 0.7],
    spout_radius=0.04,
    spout_direction=[0, 0, -1],
    pour_speed=1.0,
    seed=4,
)
x, vol, v = extras.emit(jet, dx=0.01, time=0.5, period=0.01)
```

The sampler offers farthest-point sampling (`fps`) and minimum-distance sampling (`bridson`). The standalone emitter returns an array batch. To insert batches throughout a simulation, use the top-level `emitter` block with `enabled`, `material`, `emit_interval` in frames and optional start and end times in seconds. The runner retains the local random stream across emissions. Supported sources are circle, pour, pour_parabolic, spout and snowfall. See [jet.json](examples/jet.json).

## Constraints and motion

| Configuration | Runtime function and behaviour |
| --- | --- |
| `boundary_conditions.tempered_shell` | `attach_shell(solver, count, contact_radius=0.002)` holds the first count particles at rest until melting. The JSON runner uses the first object's particle count. Optional slip_drag_rate damps sliding. |
| `boundary_conditions.rigid_ice` | `attach_ice(solver, spacing=0.002, floor=0.1)` bonds the bottom layer to a support and fits disconnected solid components to rigid transforms. Use a regular lattice with one point per occupied site and a fixed particle count. Optional passive_temperature_range limits temperature. |
| `boundary_conditions.particle_bed` | `attach_bed(solver, path="height.npy", origin=[0,0], spacing=0.002, clearance=0.001)` projects contact against a sampled height field. The optional drag_rate and drag_depth affect the near-surface layer. |
| `boundary_conditions.colliders` | A cylinder_cup entry or `add_cylinder_cup(solver, center, radius, height)` approximates a cup with a base and tangent half-spaces. The sides extend above the nominal height. |
| `mpm_settings.prescribed_translation` | Set radii [rx, ry], frequency in Hz and rise_time in seconds. For yaw add yaw_amplitude in radians, yaw_frequency and rotation_centre [x, y]. `pan_translation(t, motion)` and `pan_yaw(t, motion)` expose the pose for rendering. |

The shell and ice constraints approximate support and release. They do not predict brittle fracture. Bed contact acts on particles. Thin-film reconstruction and shading are separate rendering operations.

## Heat, climate and vapour

- `boundary_conditions.radiation` sets a point source and `radiation_extra` adds further sources. Use `envmap_radiation` with envmap_path, K, theta_value and enabled for directional heating. `sample_envmap(path, K)` exposes the importance samples.
- `sun_radiation` under boundary_conditions accepts elevation_deg, azimuth_deg, theta_value, sky_fraction and time keyframes. `sun_direction` and `sun_sky_samples` use Z up. Top-level `climate_schedule.keyframes` interpolates T_air, T_bottom and T_mesh.
- Top-level `gas` converts evaporative heat loss into buoyant parcels. Configure energy_per_parcel, T_air, T_evap and evap_coeff. Add water_mass_fraction and water_latent_heat for finite moisture. Parcels cool and disperse without applying momentum to liquid. Saved gas rows contain x, y, z, temperature and age.
- Top-level `evaporation` and `infiltration` can retire liquid particles, marking them as material 9. Top-level `snow` controls wet softening and melt densification.

## Rime and sparse thermal transfer

Use `RimeCollector(triangles, pitch=..., radius=...)` for a mesh in coordinates where positive Z points downwind. Arrays hold the projected surface and first-contact depths. Optional UVs shaped (F, 3, 2) and a normalized opacity mask preserve leaf cutouts. After freezing, call `collector.freeze(points, ids)` to update the obstacle depth for incoming parcels.

Set `mpm_settings.sparse_heat` to true or call `use_sparse_heat(sim.solver)` for normalized interpolation in sparsely occupied grid cells. The collector handles geometry. A custom transport loop supplies parcel trajectories, contact positions and thermal boundary data. The gallery's plant assets and wind animation are external to this package.
