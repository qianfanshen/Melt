"""heatmpm-inverse fit|eval CONFIG --out DIR"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="heatmpm-inverse", description=__doc__)
    ap.add_argument("command", choices=["fit", "eval"])
    ap.add_argument("config", help="scene JSON with an 'inverse' block")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--maxiter", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--params", help="eval: JSON of parameter values (default: OUT/best_params.json)"
    )
    ap.add_argument("--no-eval", action="store_true", help="fit: skip the train/test evaluation")
    args = ap.parse_args(argv)

    from .problem import InverseProblem

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.config, encoding="utf8") as f:
        cma_cfg = json.load(f)["inverse"].get("cma", {})
    problem = InverseProblem.from_config(args.config, device=args.device)
    if args.command == "fit":
        best, loss = problem.fit(
            popsize=args.popsize or cma_cfg.get("popsize", 8),
            maxiter=args.maxiter or cma_cfg.get("maxiter", 20),
            seed=args.seed if args.seed is not None else cma_cfg.get("seed", 42),
            out_dir=out,
        )
        print(f"best loss {loss:.5f}: {best}")
        if args.no_eval:
            return
        values = best
    else:
        values = json.loads(Path(args.params or out / "best_params.json").read_text())
    res = problem.evaluate(values, save_dir=out / "masks")
    (out / "eval_results.json").write_text(json.dumps(res, indent=2))
    print(
        f"train mIoU {res['train_mIoU']:.4f}"
        + (f"  test mIoU {res['test_mIoU']:.4f}" if "test_mIoU" in res else "")
    )


if __name__ == "__main__":
    main()
