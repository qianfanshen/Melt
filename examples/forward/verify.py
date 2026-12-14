"""Check the packaged inputs, with no simulation or CUDA dependency."""

import hashlib
import json

import numpy as np
from run import INDEX, ROOT


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    listed = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        path = ROOT / rel
        check(path.resolve().is_relative_to(ROOT), rel)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {rel}. Extract the forward archive into examples/.")
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                sha.update(chunk)
        check(sha.hexdigest() == digest, f"Checksum mismatch for {rel}")
        listed.add(rel)
    return listed


def references(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from references(value)
    elif isinstance(node, list):
        for item in node:
            yield from references(item)
    elif isinstance(node, str) and node.startswith("data/"):
        if (ROOT / node).is_dir():
            yield node + "/meta.json"
            yield node + "/sdf.npy"
        else:
            yield node


def check_scene(name, item, cfg):
    if name == "rime":
        steps = (item["frames"] - 1) * cfg["steps_per_frame"] + 1
        with np.load(ROOT / cfg["collector"]) as c, np.load(ROOT / cfg["inflow"]) as fog:
            check(c["grid"].shape == (item["grid"],) * 3, name)
            check(len(fog["travel"]) == len(fog["amplitudes"]) == steps, name)
            check(fog["cells"].shape == (item["particles"], 2), name)
            check(len(fog["born"]) == len(fog["cells"]), name)
            for axis, size in enumerate(c["depth"].shape):
                idx = fog["cells"][:, axis]
                check(idx.min() >= 0 and idx.max() < size, name)
        return

    count = 0
    check(cfg["mpm_settings"]["n_grid"] == item["grid"], name)
    check(cfg["simulation"]["sub_frame"] == item["frames"], name)
    for obj in cfg["objects"]:
        pos = np.load(ROOT / obj["path_pos"], mmap_mode="r")
        vol = np.load(ROOT / obj["path_vol"], mmap_mode="r")
        check(pos.shape == (len(pos), 3) and np.isfinite(pos).all(), obj["path_pos"])
        check(
            vol.shape == (len(pos),) and np.isfinite(vol).all() and (vol > 0).all(), obj["path_vol"]
        )
        count += len(pos)
        initial = obj.get("initial_temperature", {})
        if initial.get("type") == "from_file":
            temp = np.load(ROOT / initial["path"])
            check(temp.shape == vol.shape and np.isfinite(temp).all(), initial["path"])
    check(count == item["particles"], name)
    bc = cfg["boundary_conditions"]
    if "sdf_collider" in bc:
        folder = ROOT / bc["sdf_collider"]["geo_path"]
        meta = json.loads((folder / "meta.json").read_text())
        check(len(meta["min_world"]) == 3 and meta["voxel_size"] > 0, folder)
        check(np.load(folder / "sdf.npy", mmap_mode="r").ndim == 3, folder)


def main():
    listed = verify_files()
    used = {"index.json"}
    for name, item in INDEX.items():
        used.add(item["config"])
        cfg = json.loads((ROOT / item["config"]).read_text())
        used.update(references(cfg))
        check_scene(name, item, cfg)
    check(used == listed, f"Manifest and scene references differ by {used ^ listed}")
    print(f"Verified {len(INDEX)} scenes and {len(listed) - len(INDEX) - 1} input files.")


if __name__ == "__main__":
    main()
