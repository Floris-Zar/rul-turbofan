"""Run the full experiment: every model on every C-MAPSS subset, with several seeds.

Each finished run is appended to ``results/runs.jsonl`` as soon as it ends, so the
experiment can be stopped and restarted: runs already in the file are skipped.

Example:
    python src/run_all.py                        # 4 models x 4 subsets x 3 seeds
    python src/run_all.py --subsets FD001 --seeds 0
"""

import argparse
import json
import time
from pathlib import Path

import torch

try:
    from .models import MODEL_NAMES
    from .train import parse_args as train_defaults, train
except ImportError:
    from models import MODEL_NAMES
    from train import parse_args as train_defaults, train


PROJECT_DIR = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
MODELS = ["mlp", "cnn", "lstm", "transformer"]


def run_key(subset: str, model: str, seed: int) -> str:
    return f"{subset}_{model}_s{seed}"


def finished_runs(runs_file: Path) -> set[str]:
    if not runs_file.exists():
        return set()
    with runs_file.open() as handle:
        return {json.loads(line)["run"] for line in handle if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run every model on every C-MAPSS subset")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_NAMES), default=MODELS)
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=SUBSETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--results-dir", default=str(PROJECT_DIR / "results"))
    parser.add_argument("--runs-dir", default=str(PROJECT_DIR / "checkpoints" / "runs"),
                        help="where the checkpoint of every run is written")
    parser.add_argument("--threads", type=int, default=None,
                        help="number of CPU threads used by PyTorch")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_file = results_dir / "runs.jsonl"
    done = finished_runs(runs_file)

    # Seed-major order: one complete pass over all models and subsets is available
    # before the next seed starts.
    plan = [(seed, subset, model) for seed in args.seeds
            for subset in args.subsets for model in args.models]
    todo = [item for item in plan if run_key(item[1], item[2], item[0]) not in done]
    print(f"{len(plan)} runs planned, {len(plan) - len(todo)} already done, {len(todo)} to run")

    for index, (seed, subset, model) in enumerate(todo, start=1):
        key = run_key(subset, model, seed)
        print(f"\n=== [{index}/{len(todo)}] {key} ===", flush=True)
        train_args = train_defaults([
            "--model", model, "--subset", subset, "--seed", str(seed),
            "--log-every", "10",
            "--checkpoint", str(Path(args.runs_dir) / f"{key}.pt"),
        ] + (["--cpu"] if args.cpu else []))

        start = time.time()
        metrics = train(train_args)
        duration = time.time() - start

        history = torch.load(train_args.checkpoint, map_location="cpu",
                             weights_only=False)["history"]
        record = {
            "run": key, "subset": subset, "model": model, "seed": seed,
            **{name: float(value) for name, value in metrics.items()},
            "train_seconds": round(duration, 1),
            "history": history,
        }
        with runs_file.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{key}: RMSE={metrics['RMSE']:.2f} in {duration:.0f} s", flush=True)

    print(f"\nAll runs written to {runs_file}")


if __name__ == "__main__":
    main()
