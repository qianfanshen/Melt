"""Export the per-field tensor layout used by existing reconstruction scripts."""

from pathlib import Path

import numpy as np


def save_frame(sim, directory, *, surface_only=False):
    """Save the current state. Frame 0000 is the first completed thermal step."""
    import torch

    if not sim.frame_count:
        raise ValueError("Advance the simulation before saving")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    solver = sim.solver
    i = sim.frame_count - 1

    def path(field, filename):
        folder = root / field
        folder.mkdir(parents=True, exist_ok=True)
        return folder / filename

    if sim.water is not None:
        np.savez(path("moist_air", f"{i:04d}.npz"), **sim.water.snapshot())
    if sim.vapor is not None:
        sim.vapor.save(str(root / "gas"), i)
    if i == 0 and hasattr(solver, "envmap_samples"):
        data = solver.envmap_samples
        np.savez(
            root / "envmap_samples.npz",
            dirs=data["dirs"].astype("f"),
            weights=data["weights"].astype("f"),
            energy=data["energy"],
            **{k: data["meta"][k] for k in ("K", "phi_offset_deg", "envmap_path")},
        )
    fields = {"pos": "x", "theta": "theta", "mat": "material"}
    if not surface_only:
        fields.update(F="F", rot="R", cov="cov", phase="phase")
    for field, name in fields.items():
        tensor = getattr(solver, f"export_particle_{name}_to_torch")()
        prefix = "phase_" if field == "phase" else ""
        torch.save(tensor.detach().cpu(), path(field, f"{prefix}{i:04d}.pt"))
    if sim.config.get("snow"):
        latent = solver.mpm_model.latent_heat.numpy()
        wet = np.clip(solver.mpm_state.particle_U.numpy() / np.maximum(latent, 1e-20), 0.0, 1.0)
        np.save(path("wet", f"{i:04d}.npy"), wet.astype(np.float16))
