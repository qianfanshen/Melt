"""Mask-supervised parameter estimation with CMA-ES (the inverse pipeline of the paper)."""

import copy
import gc
import json
import time
from pathlib import Path

import numpy as np

from .camera import MaskCamera
from .params import ParamCodec, ParamSpec, apply_params
from .silhouette import SilhouetteRenderer, iou


def load_masks(paths, camera):
    """Binary (H, W) torch masks from image files, resized (nearest) to the camera resolution."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    out = []
    for p in paths:
        a = np.asarray(Image.open(p))
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(np.float32) / (1.0 if a.dtype == bool else float(np.iinfo(a.dtype).max))
        m = torch.from_numpy(a)
        if m.shape != (camera.height, camera.width):
            m = F.interpolate(m[None, None], size=(camera.height, camera.width), mode="nearest")[
                0, 0
            ]
        out.append((m > 0.5).float())
    return out


def _resolve(base, value):
    p = Path(value)
    return str(p if p.is_absolute() else base / p)


class InverseProblem:
    """A scene with unknown parameters, observed through binary masks from one fixed camera.

    Each observed frame is one `simulation.substep_dt` step of the scene. The first
    `len(train_masks)` frames are fitted; the following `test_masks` only evaluate extrapolation.
    The loss is the binary cross-entropy between rendered and observed silhouettes, summed over the
    training frames, as in the paper.
    """

    def __init__(
        self,
        scene,
        specs,
        camera,
        train_masks,
        test_masks=(),
        *,
        occ_iso=None,
        device="cuda:0",
    ):
        self.scene = dict(scene)
        self.scene.pop("inverse", None)
        self.specs = [s if isinstance(s, ParamSpec) else ParamSpec.from_dict(s) for s in specs]
        self.codec = ParamCodec(self.specs)
        self.camera = camera
        self.train_masks = list(train_masks)
        self.test_masks = list(test_masks)
        self.device = device
        self.renderer = SilhouetteRenderer(camera, occ_iso=occ_iso, device=device)

    @classmethod
    def from_config(cls, config, *, device="cuda:0"):
        """Scene JSON with an "inverse" block (see docs/INVERSE.md). Relative paths in the file,
        including object particle files, are resolved against the file's directory."""
        base = Path.cwd()
        if not isinstance(config, dict):
            base = Path(config).resolve().parent
            with open(config, encoding="utf8") as file:
                config = json.load(file)
        scene = copy.deepcopy(config)
        for obj in scene.get("objects", []):
            for key in ("path_pos", "path_vol"):
                if key in obj:
                    obj[key] = _resolve(base, obj[key])
        inv = scene["inverse"]
        cam = inv["camera"]
        camera = (
            MaskCamera.load(_resolve(base, cam))
            if isinstance(cam, str)
            else MaskCamera.from_dict(cam)
        )
        files = sorted(Path(_resolve(base, inv["masks"])).glob(inv.get("mask_glob", "*.png")))
        files = files[:: int(inv.get("frame_stride", 1))]
        n_tr, n_te = int(inv["train_frames"]), int(inv.get("test_frames", 0))
        if len(files) < n_tr + n_te:
            raise ValueError(f"{len(files)} masks found, {n_tr + n_te} needed")
        masks = load_masks(files[: n_tr + n_te], camera)
        return cls(
            scene,
            inv["params"],
            camera,
            masks[:n_tr],
            masks[n_tr : n_tr + n_te],
            occ_iso=inv.get("occ_iso"),
            device=device,
        )

    # ------------------------------------------------------------------ simulation
    def scene_for(self, values, n_frames=None):
        """The forward scene with these parameter values (a plain dict for :class:`Simulation`)."""
        scene = apply_params(self.scene, self.specs, values)
        sim = dict(scene.get("simulation", {}))
        sim["sub_frame"] = n_frames or len(self.train_masks) + len(self.test_masks)
        sim.pop("stop_liquid_fraction", None)
        scene["simulation"] = sim
        return scene

    def rollout(self, values, n_frames=None, on_frame=None):
        """Simulate and yield (frame index, rendered mask) for each observed frame.
        `on_frame(index, simulation)` is called after each step, e.g. to export particles."""
        import torch
        import warp as wp

        from ..simulation import Simulation

        n = len(self.train_masks) + len(self.test_masks) if n_frames is None else n_frames
        sim = Simulation(self.scene_for(values, n), device=self.device)
        try:
            for i in range(n):
                sim.advance()
                if on_frame is not None:
                    on_frame(i, sim)
                occ = wp.to_torch(sim.solver.mpm_state.cell_occ)
                yield i, self.renderer(occ)
        finally:
            del sim
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _score(self, mask, gt):
        import torch.nn.functional as F

        gt = gt.to(mask.device)
        return float(F.binary_cross_entropy(mask.float(), gt)), iou(mask, gt)

    def loss(self, values):
        """(summed training BCE, mean training IoU) — the CMA-ES objective."""
        total, ious = 0.0, []
        for i, mask in self.rollout(values, len(self.train_masks)):
            b, j = self._score(mask, self.train_masks[i])
            total += b
            ious.append(j)
        return total, float(np.mean(ious))

    def evaluate(self, values, save_dir=None, on_frame=None):
        """Train and test BCE / mIoU of one parameter set; optionally saves the rendered masks."""
        from PIL import Image

        n_tr = len(self.train_masks)
        rows = []
        for i, mask in self.rollout(values, on_frame=on_frame):
            split, k = ("train", i) if i < n_tr else ("test", i - n_tr)
            gt = self.train_masks[i] if i < n_tr else self.test_masks[i - n_tr]
            b, j = self._score(mask, gt)
            rows.append((split, b, j))
            if save_dir is not None:
                d = Path(save_dir) / split
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).save(d / f"{k:04d}.png")
        res = {}
        for split in ("train", "test"):
            r = [x for x in rows if x[0] == split]
            if r:
                res[f"{split}_BCE"] = float(sum(x[1] for x in r))
                res[f"{split}_mIoU"] = float(np.mean([x[2] for x in r]))
                res[f"{split}_IoU"] = [x[2] for x in r]
        return res

    # ------------------------------------------------------------------ optimisation
    def fit(self, *, popsize=8, maxiter=20, seed=42, out_dir=None, verbose=True):
        """CMA-ES over the parameter box with the paper's settings. With `out_dir`, every evaluation
        is appended to cma-eval-log.jsonl and reused when the run is restarted."""
        import cma

        x0, lo, hi = self.codec.initial()
        stds = self.codec.stds()
        log, cache = None, {}
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            log = out / "cma-eval-log.jsonl"
            if log.exists():
                for line in log.read_text().splitlines():
                    rec = json.loads(line)
                    cache[self._key(rec)] = rec["loss"]
        names = [s.name for s in self.specs]

        def objective(x):
            values = self.codec.decode(x)
            key = self._key(values)
            if key in cache:
                return cache[key]
            loss, miou = self.loss(values)
            cache[key] = loss
            if verbose:
                print(f"loss {loss:.5f}  train mIoU {miou:.4f}  {values}", flush=True)
            if log is not None:
                rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "loss": loss, "miou": miou}
                rec.update({k: values[k] for k in names})
                with open(log, "a", encoding="utf8") as f:
                    f.write(json.dumps(rec) + "\n")
            return loss

        opts = {
            "popsize": popsize,
            "maxiter": maxiter,
            "bounds": [lo.tolist(), hi.tolist()],
            "seed": seed,
            "CMA_stds": stds.tolist(),
            "CMA_diagonal": 20,
            "tolx": 1e-4,
            "tolfun": 1e-3,
            "verb_disp": 1 if verbose else 0,
        }
        if out_dir is not None:
            opts["verb_filenameprefix"] = str(Path(out_dir) / "cma_run")
        else:
            opts["verb_log"] = 0
        es = cma.CMAEvolutionStrategy(x0.tolist(), float(np.median(stds)), opts)
        es.optimize(objective)
        best = self.codec.decode(es.result.xbest)
        if out_dir is not None:
            (Path(out_dir) / "best_params.json").write_text(json.dumps(best, indent=2))
        return best, float(es.result.fbest)

    def _key(self, values):
        return tuple(sorted((s.name, round(float(values[s.name]), 6)) for s in self.specs))
