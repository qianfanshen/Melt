"""Check the packaged inputs, with no simulation or CUDA dependency."""

import argparse
import json

import numpy as np
from run import INDEX, ROOT


def check(condition, message):
    if not condition:
        raise ValueError(message)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", help="Optional scene names, e.g. coffee butter")
    args = parser.parse_args()
    names = set(args.scenes or INDEX)
    if not names <= INDEX.keys():
        parser.error(f"Unknown scenes {names - INDEX.keys()}")
    used = set()
    configs = []
    for name in sorted(names):
        item = INDEX[name]
        for key in ("config", "legacy"):
            if key not in item:
                continue
            rel = item[key]
            cfg = json.loads((ROOT / rel).read_text())
            if "legacy" in item:
                current = key == "config"
                check(("moist_air" in cfg) == current and ("gas" in cfg) != current, rel)
            used.update(references(cfg))
            configs.append((name, item, cfg))
    for rel in sorted(used):
        if not (ROOT / rel).is_file():
            raise FileNotFoundError(f"Missing scene input: {ROOT / rel}")
    for config in configs:
        check_scene(*config)
    print(f"Verified {len(names)} scenes and {len(used)} input files.")


if __name__ == "__main__":
    main()
