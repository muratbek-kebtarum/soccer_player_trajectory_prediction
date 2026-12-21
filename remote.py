"""Run from the project directory on one allocated NVIDIA GPU."""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from soccer_trajectory.gru_data import save_json
from soccer_trajectory.gru_training import check, evaluate, train


def summarize(runs):
    results = {}
    for run in runs:
        metrics = json.loads((run / "metrics.json").read_text())
        for row in metrics["metrics"]:
            if row["match"] == "pooled" and row["seconds"] == 2:
                key = row["model_region"] + "/" + row["speed_group"]
                results.setdefault(key, []).append(row)
    summary = {}
    for key, rows in results.items():
        summary[key] = {}
        for field in ("mean_error_m", "joint_coverage", "mean_area_m2"):
            values = [row[field] for row in rows]
            summary[key][field] = {
                "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "train", "evaluate"))
    parser.add_argument("--gpu", type=int, choices=range(5), default=0)
    parser.add_argument("--config", type=Path, default=Path("experiment.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    seeds = settings.pop("seeds")
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("Choose at least two distinct seeds.")
    if any(type(n) is not int or n < 1 for key, n in settings.items() if key != "patience" or n is not None):
        parser.error("Epochs, batch size and patience must be positive integers.")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    check("cuda")
    pilot = args.stage == "pilot"
    if pilot:
        seeds = seeds[:1]
        settings["epochs"] = 1
    if args.stage == "evaluate":
        split = json.loads((args.root / "split.json").read_text())
        for seed in seeds:
            metadata = json.loads((args.root / f"seed-{seed}" / "run.json").read_text())
            expected = dict(settings, seed=seed, matches=split, max_train_windows=None)
            if any(metadata[key] != value for key, value in expected.items()):
                parser.error(f"Experiment configuration mismatch for seed {seed}")
    runs = []
    for seed in seeds:
        run = args.root / ("pilot" if pilot else f"seed-{seed}")
        runs.append(run)
        print(f"{args.stage} {run}", flush=True)
        if args.stage == "evaluate":
            if not (run / "metrics.json").exists():
                evaluate(argparse.Namespace(run=run, cache=args.cache,
                                            batch_size=settings["batch_size"], device="cuda"))
        else:
            train(argparse.Namespace(
                run=run, cache=args.cache, split=args.root / "split.json", seed=seed,
                max_train_windows=4096 if pilot else None,
                resume=(run / "last.pt").is_file(), **settings
            ))
    if args.stage == "evaluate":
        save_json(args.root / "summary.json", {"seeds": seeds, "pooled_2s": summarize(runs)})


if __name__ == "__main__":
    main()
