# Coupled melting, evaporation and condensation

## Scope and state

Use water in a dilute, low-Mach moist atmosphere near ambient pressure. The gas occupies a fixed Cartesian carrier grid over the MPM box. Each cell has constant dry air mass, variable water vapour mass, thermal enthalpy and mixture momentum. Solid and liquid share the original MPM particles. A gas cell can receive water from several particles and return it to a different liquid surface. This is a two-field, operator-split approximation. It resolves humidity transport, with no independent compressible steam equation or vapour pressure forces inside the liquid.

Use metres, kilograms, seconds, kelvin, joules and pascals. A single conversion factor S converts the solver's numerical heat capacities and latent buffers to SI. In SI scenes S = 1. A scene using specific heat 1 for water can use S = 4180 J/(kg K) per solver heat-capacity unit provided all thermal inputs use that same scale. Legacy demo lengths and times require calibration for quantitative prediction. Heat flux coefficients and water properties below are always in SI.

## One thermal reference

Take liquid enthalpy zero at T0 = 273.15 K. With particle mass m, effective condensed heat capacity c (equal in both phases), fusion energy F = m Lf and latent buffer U in [0,F], define

    Hc = m c (T - T0) + U - F
    B  = Hc - m c (Tm - T0) + F
    U  = clip(B, 0, F)
    T  = Tm + (B - U) / (m c)

This piecewise inverse preserves heat beyond either phase boundary. The mechanical material switches at the endpoints and retains its previous branch inside the melting interval. For mixtures, dry mass is conserved, c and Lf are effective bulk constants and water activity is a parameter. This approximation omits composition-dependent freezing and water activity.

In a cell of volume V with dry air mass ma and water vapour mass mv,

    hv(T) = Lv0 + cpv (T - T0)
    Hg    = ma cpa (Tg - T0) + mv hv(Tg)
    pv    = mv Rv Tg / V

Use Lv0 = 2,500,900 J/kg near the triple point, cpv = 1850, cpa = 1005 J/(kg K), Rv = 461.52 J/(kg K). The difference hv(T) - c (T - T0) gives the effective vaporization enthalpy. Track thermal enthalpy, excluding kinetic, elastic and gravitational energy. Viscous dissipation and drag heating are neglected.

## Exchange at the interface

Choose the particle area model in `moist_air.interface`. The compatibility setting `caps` assigns A = area_scale times particle volume to the power 2/3 whenever the existing direction sampler marks a surface particle.

The `exterior` setting computes A from a temporary grid around the active particles on every exchange step. Initial median particle volume V sets a fixed pitch h = 2 V^(1/3). Each occupied cell contains all phases present there. The grid also marks solid supports from planes, quadratic dishes, cup walls and sampled beds. A flood fill retains only face-connected air components that reach the padded boundary. Each face between a material cell and that air contributes

    dA = h² max(0, n_face · n_air)

Here n_air is the normalized gradient of the exterior indicator after Gaussian smoothing (standard deviation 0.9 cell), averaged across the face before normalization. This projection reduces the area bias of voxel stair steps. The implementation caps the cell contribution at the equivalent-sphere area for its material volume, then distributes it by particle volume. Apply area_scale to the result. The same area drives sensible heat, mass and drag. The binary caps detector still supplies radiation normals in scenes with radiation. This option replaces the moisture interface only.

The method shares numerical settings across the two demos. Its accuracy depends on particle coverage, grid orientation, wall resolution and the ability to resolve air passages. A narrow gap may close, and volume sharing in a mixed cell can assign exposure to a partially buried phase. This implementation uses dense CPU or GPU storage up to 32 million cells. For irregular mesh contacts, supply a particle bed. The general SDF and radial pan colliders do not automatically form air masks. The connectivity check controls the exchange area only. The coarse air transport grid still spans the whole box and can carry gas through unresolved barriers.

For a liquid surface at Ts, take positive mass flux into the air,

    dm/dt = A km [aw psat(Ts) - pv] / (Rv Tfilm)
    Tfilm = (Ts + Tg)/2

Here km is an effective gas-side transfer velocity, aw is water activity, and psat uses the IAPWS saturation-pressure correlation. The partial-pressure difference enforces zero flux at equilibrium. Negative flux is condensation onto existing liquid. Cap the exchange by available water, heat and local vapour. Share limited cell inventory across all requesting surfaces. Limit evaporation so the condensed state can at most reach solid at Tm. Resolve sensible heat exchange separately with a finite transfer coefficient and the same area. Do not count the legacy air bath a second time.

Transfer donor momentum and vapour enthalpy with the mass. Take Tv = Ts for evaporation, Tv = Tg for condensation. With sensible heat Q and drag impulse J positive toward gas,

    m'  = m - dm                         mv' = mv + sum(dm)
    Hc' = Hc - dm hv(Tv) - Q             Hg' = Hg + sum(dm hv(Tv) + Q)
    Pc' = Pc - dm v_donor - J            Pg' = Pg + sum(dm v_donor + J)

Recompute volume at fixed particle density and scale the fusion threshold with residual mass. Recover temperature and latent buffer from Hc'. Equal and opposite updates are essential even when an exchange is capped. Gas dynamics subsequently redistribute this inventory. Boundary forces, heaters, radiation, injection and gravity are external sources.

## Gas transport

Use a dilute Boussinesq carrier. Temperature and humidity excess drive buoyancy. Pressure projection enforces divergence-free face velocities with impermeable box walls. Transport vapour mass, enthalpy and momentum using common conservative upwind face fluxes and equal diffusivities (unit Lewis and Schmidt numbers). For fluxes along the x and y directions, add the optional `horizontal_diffusivity` to the base diffusivity for all five conserved components. Vertical transport keeps the base value. The diffusive part of the inverse time-step bound is (6D + 4Dₕ)/Δx². Opposite face contributions cancel. This is a constant effective mixing coefficient in world coordinates. It does not resolve turbulence. Subcycle for positivity. This grid is an interpenetrating coarse approximation. It does not enforce cut cells around the moving liquid, vessel or terrain. Condensation requires an existing liquid interface. Homogeneous fog formation, sublimation, nucleate boiling, high steam fractions and acoustic effects are outside the model.

## References and checks

- [IAPWS supplementary release on saturation properties, equation 1](https://iapws.org/public/documents/6dGkr/Supp-sat.pdf#page=3).
- [NIST steam tables, saturation by temperature](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=906704#page=5).
- [COMSOL Heat Transfer Module, wet surfaces and latent heat](https://doc.comsol.com/5.3a/doc/com.comsol.help.heat/HeatTransferModuleUsersGuide.pdf#page=555).

Test dry, saturated and supersaturated cases, limited surface water, shared gas cells, thermal reversibility across both fusion endpoints, transport conservation and a closed MPM box. Report exchange residuals separately from global MPM integration errors. A prescribed heat bath is an open system.

## Integration and reproducibility

The condensed transfer uses the transpose of the heat-capacity-weighted scatter to gather grid temperature increments. The default uses pure increments. The optional thermal_pic parameter blends a spatially uniform fraction of the old grid temperature into each particle before adding the heat increment. This damps small-scale thermal oscillations and adds numerical diffusion. The enthalpy projection runs every MPM substep, after new particle batches, and after interface exchange. The surface mask is computed once per simulation frame. A liquid mechanical label and an exposed surface are required for mass transfer. Mixed particles retain their previous mechanical label until an endpoint. This choice delays evaporation of initially solid material during partial melting. A cold liquid can collect condensation during refreezing. Initial humidity below 273.15 K is relative to ice using [Murphy and Koop, 2005](https://cires1.colorado.edu/~voemel/vp.html).

Interface exchange runs once per output frame with a semi-implicit pressure update at fixed air temperature and a linearized surface cooling response. Sensible heat and linear drag use a shared-cell implicit relaxation. Inventory limits follow the pressure solve. A particle retains at least 1% of its current mass per step to avoid a zero-mass numerical point. Time step refinement is needed if these limits dominate. A dry host can receive condensation. No random deletion, infiltration or decorative vapour tracers are applied.

Gas and exchange arithmetic use float64 on the selected backend. The CUDA path uses Warp and PyTorch on a shared stream. Air pressure projection uses separable cosine matrices on CUDA. Particle insertion uploads only the emitted batch. Bounds, stability checks and diagnostics can still synchronize the device. The condensed state is Warp float32 on CPU or CUDA. The solver carries a double-precision particle mass ledger and a sub-roundoff heat remainder. Reported water balance uses this ledger. Quantization, surface classification, coarse area estimates and the choice of interface coefficient all affect accuracy. The reported mass residual alone cannot measure the accuracy of an evaporation rate.

### API

Install the package in an isolated environment with `python -m pip install '.[moisture]'`. Install `.[extras]` as well for the larger scenes. From the package root run

```sh
python examples/moisture.py --device cpu
python examples/phase_cycle.py --device cuda:0 --steps 400 --out trial.csv
python -m pytest -q tests/test_moist_air.py tests/test_interface.py
```

The test suite also needs the `test` extra. To opt in, include a top-level `moist_air` dictionary. Omitting the key keeps the previous numerical path. An empty dictionary selects defaults. For water with an SI condensed heat capacity, one example is

```python
config["moist_air"] = dict(
    cells=16,
    temperature=293.15,
    relative_humidity=0.5,
    fusion_heat=333550.0,
    heat_scale=1.0,
    mass_transfer=0.01,
    heat_transfer=8.0,
    drag=0.01,
)
```

| Option | Meaning |
| --- | --- |
| backend | auto (default) uses CUDA for the exterior method with CUDA MPM and CPU otherwise. Explicit cuda requires CUDA MPM. Explicit cpu runs air and coupling on the host. |
| evaporation | Boolean, defaults to true. False disables the signed interface mass flux and associated enthalpy and momentum transfer. Sensible heat, drag, fusion and gas transport stay active. |
| interface | Particle area estimator, either caps (default) or exterior. |
| thermal_pic | Uniform thermal PIC fraction in [0,1]. Defaults to 0. |
| cells | Air cells per side of the simulation box. |
| temperature, relative_humidity, dry_density | Initial gas K, RH as a ratio, carrier density in kg/m³. |
| fusion_heat | Effective fusion energy in J/kg. Overrides per-particle values, including injected particles. Without it each material must give a positive per-particle latent_heat in solver units. |
| heat_scale, water_fraction, activity | Condensed heat unit conversion, initial water mass fraction and effective water activity. |
| mass_transfer, heat_transfer, drag | Effective coefficients in m/s, W/(m² K) and kg/(m² s). |
| horizontal_diffusivity | Extra x/y diffusivity in m²/s, zero by default. The Coffee gallery preset uses 0.0006. |
| diffusivity, gravity, area_scale | Effective diffusivity in m²/s, buoyancy acceleration in m/s² and area multiplier. |

The interface coefficients are assumptions. Calibrate them and verify surface resolution before using a predicted rate. Use the standard deformable solid, snow or fluid models. Disable legacy gas, evaporation, infiltration, imposed air temperature clamping, volumetric sky convection and solid projection helpers. The finite air inventory replaces prescribed air convection. The gas box has no weather or ventilation forcing. Existing climate keyframes can still drive the bottom and mesh temperatures.

- `sim.water.budget()` reports mass, enthalpy, cumulative transfers, injected water and enthalpy, and heat supplied via `add_heat(joules)`. Account separately for radiation, contact heating and other external sources.
- `sim.water.air` exposes gas mass, temperature, velocity, momentum and enthalpy fields as NumPy arrays on CPU or Torch tensors on CUDA. `frame.moist_air` is a CPU snapshot. `save_frame` exports `moist_air/NNNN.npz` with SI fields and particle inventories. Gas density is water_kg divided by dx_m cubed. The original mechanical phase field remains binary.
- `python examples/wet_gallery.py butter --frames 10 --folder /path/to/forward` loads an existing forward input pack. Choose butter or coffee. The default input directory is examples/forward in this checkout. With --gallery the runner reads the current Coffee or Butter JSON. Without that flag the experimental variant converts the original configuration in memory. The normalized examples assume heat scales of 2000 for butter and 4180 for water, nominal SI lengths and times, and preserve butter's original effective fusion threshold and 16% water content. The pan motion is applied to the condensed material. Gas transport uses the stationary box approximation. The hot pan may exceed the intended dilute evaporation regime.

Use `python examples/wet_gallery.py butter --gallery --frames 1725` or `python examples/wet_gallery.py coffee --gallery --frames 1000` for the full two-way presets. Add `--out` with a fresh directory for exports. The coffee run is large. `sim.water.area` contains the scaled per-particle areas used in the last exchange. The snapshot field `exchange_area_m2` contains a copy. Both start at zero.
