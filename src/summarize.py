"""Summarise the full experiment: tables, figures and choice of the demo models.

Reads ``results/runs.jsonl`` written by ``run_all.py`` and produces:

- ``results/all_runs.csv``     one line per run (model, subset, seed, metrics)
- ``results/summary.csv``      mean and standard deviation over the seeds
- ``results/summary.md``       the Markdown tables used in the README
- ``results/demo_models.csv``  the seed kept for the demo, per model and subset
- ``results/figures/*.png``    comparison figures
- ``checkpoints/<subset>_<model>.pt``  the demo models

The demo model of each (subset, model) pair is the seed with the lowest
**validation** RMSE, so the test set is never used to choose a model.

Example:
    python src/summarize.py
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
MODELS = ["mlp", "cnn", "lstm", "transformer"]
MODEL_LABELS = {"mlp": "MLP", "cnn": "1D-CNN", "lstm": "LSTM", "transformer": "Transformer"}
# Fixed colour per model (same in every figure).
MODEL_COLORS = {"mlp": "#257de0", "cnn": "#f47230", "lstm": "#00b894",
                "transformer": "#f2a600"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
METRICS = ["RMSE", "RMSE_capped", "MAE", "NASA"]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": "#bbbbbb", "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def load_runs(runs_file: Path) -> pd.DataFrame:
    with runs_file.open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise SystemExit(f"No run found in {runs_file}")
    runs = pd.DataFrame(records)
    # Keep the last record if a run was written twice.
    return runs.drop_duplicates("run", keep="last").reset_index(drop=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["subset", "model"])
    summary = grouped[METRICS + ["epochs_run", "train_seconds"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["seeds"] = grouped.size()
    summary = summary.reset_index()
    summary["model"] = pd.Categorical(summary["model"], MODELS, ordered=True)
    return summary.sort_values(["subset", "model"]).reset_index(drop=True)


def markdown_table(summary: pd.DataFrame, metric: str, decimals: int = 2) -> str:
    subsets = [s for s in SUBSETS if s in set(summary["subset"])]
    best = summary.loc[summary.groupby("subset")[f"{metric}_mean"].idxmin()]
    best = dict(zip(best["subset"], best["model"]))
    lines = ["| Model | " + " | ".join(subsets) + " |",
             "|---|" + "---|" * len(subsets)]
    for model in MODELS:
        cells = []
        for subset in subsets:
            row = summary[(summary["subset"] == subset) & (summary["model"] == model)]
            if row.empty:
                cells.append("–")
                continue
            mean, std = row[f"{metric}_mean"].iloc[0], row[f"{metric}_std"].iloc[0]
            text = f"{mean:.{decimals}f}"
            if not np.isnan(std):
                text += f" ± {std:.{decimals}f}"
            cells.append(f"**{text}**" if best.get(subset) == model else text)
        lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown(summary: pd.DataFrame, runs: pd.DataFrame, path: Path) -> None:
    seeds = sorted(runs["seed"].unique())
    text = [
        f"Mean ± standard deviation over {len(seeds)} seeds ({', '.join(map(str, seeds))}); "
        "lower is better, best value per subset in bold.",
        "",
        "**Test RMSE (cycles) against the true RUL given by NASA**",
        "",
        markdown_table(summary, "RMSE"),
        "",
        "**Test RMSE (cycles) against the true RUL capped at 125 cycles** (the training target)",
        "",
        markdown_table(summary, "RMSE_capped"),
        "",
        "**Test MAE (cycles)**",
        "",
        markdown_table(summary, "MAE"),
        "",
        "**NASA PHM08 score** (asymmetric, late predictions cost more)",
        "",
        markdown_table(summary, "NASA", decimals=0),
        "",
    ]
    path.write_text("\n".join(text))


def choose_demo_models(runs: pd.DataFrame, runs_dir: Path, checkpoint_dir: Path) -> pd.DataFrame:
    chosen = runs.loc[runs.groupby(["subset", "model"])["best_val_RMSE"].idxmin()]
    chosen = chosen[["subset", "model", "seed", "best_val_RMSE", "RMSE", "RMSE_capped",
                     "MAE", "NASA"]].copy()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for row in chosen.itertuples():
        source = runs_dir / f"{row.subset}_{row.model}_s{row.seed}.pt"
        if source.exists():
            shutil.copyfile(source, checkpoint_dir / f"{row.subset}_{row.model}.pt")
        else:
            print(f"Warning: {source} is missing, demo model not updated")
    chosen["model"] = pd.Categorical(chosen["model"], MODELS, ordered=True)
    return chosen.sort_values(["subset", "model"]).reset_index(drop=True)


def plot_rmse_by_subset(summary: pd.DataFrame, path: Path) -> None:
    subsets = [s for s in SUBSETS if s in set(summary["subset"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    width = 0.19
    x = np.arange(len(subsets))
    for ax, metric, title in [(axes[0], "RMSE", "Against the true RUL"),
                              (axes[1], "RMSE_capped", "Against the RUL capped at 125")]:
        for i, model in enumerate(MODELS):
            rows = summary[summary["model"] == model].set_index("subset").reindex(subsets)
            ax.bar(x + (i - 1.5) * width, rows[f"{metric}_mean"], width * 0.88,
                   yerr=rows[f"{metric}_std"].fillna(0), capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": TEXT_SECONDARY},
                   color=MODEL_COLORS[model], label=MODEL_LABELS[model])
        ax.set_xticks(x, subsets)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test RMSE (cycles)")
    axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle("Test RMSE by subset (mean ± std over seeds)", x=0.06, y=1.1,
                 ha="left", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(runs: pd.DataFrame, subset: str, path: Path) -> None:
    seed = sorted(runs["seed"].unique())[0]
    selected = runs[(runs["subset"] == subset) & (runs["seed"] == seed)]
    if selected.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for model in MODELS:
        row = selected[selected["model"] == model]
        if row.empty:
            continue
        val = row["history"].iloc[0]["val_rmse"]
        ax.plot(range(1, len(val) + 1), val, color=MODEL_COLORS[model], linewidth=2,
                label=MODEL_LABELS[model])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE (cycles, capped RUL)")
    ax.set_title(f"Learning curves on {subset} (seed {seed})", loc="left", fontsize=11)
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def load_predictions(checkpoint_dir: Path, subset: str, model: str):
    path = checkpoint_dir / f"{subset}_{model}.pt"
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "test_prediction" not in checkpoint:
        return None
    return np.asarray(checkpoint["test_true_rul"]), np.asarray(checkpoint["test_prediction"])


def plot_test_predictions(checkpoint_dir: Path, subset: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    drawn = False
    for ax, model in zip(axes.ravel(), MODELS):
        loaded = load_predictions(checkpoint_dir, subset, model)
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=11)
        if loaded is None:
            continue
        true_rul, prediction = loaded
        order = np.argsort(true_rul)
        engines = np.arange(1, len(order) + 1)
        ax.plot(engines, true_rul[order], color=TEXT, linewidth=2, label="True RUL")
        ax.scatter(engines, prediction[order], s=14, color=MODEL_COLORS["mlp"],
                   edgecolors="white", linewidths=0.5, label="Prediction")
        rmse = float(np.sqrt(np.mean((prediction - true_rul) ** 2)))
        ax.text(0.02, 0.95, f"RMSE {rmse:.1f}", transform=ax.transAxes, va="top",
                color=TEXT_SECONDARY)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    for ax in axes[1]:
        ax.set_xlabel("Test engines, sorted by true RUL")
    for ax in axes[:, 0]:
        ax.set_ylabel("RUL (cycles)")
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 0.88))
    fig.suptitle(f"Predicted vs true RUL on the {subset} test engines (demo models)",
                 x=0.06, ha="left", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_error_distribution(checkpoint_dir: Path, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 4), sharey=True)
    for ax, subset in zip(axes, SUBSETS):
        errors, colors, labels = [], [], []
        for model in MODELS:
            loaded = load_predictions(checkpoint_dir, subset, model)
            if loaded is None:
                continue
            true_rul, prediction = loaded
            errors.append(prediction - true_rul)
            colors.append(MODEL_COLORS[model])
            labels.append(MODEL_LABELS[model])
        ax.set_title(subset, loc="left", fontsize=11)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=1)
        if not errors:
            continue
        boxes = ax.boxplot(errors, patch_artist=True, widths=0.6,
                           medianprops={"color": TEXT, "linewidth": 1.5},
                           flierprops={"markersize": 3, "markeredgecolor": TEXT_SECONDARY})
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Prediction − true RUL (cycles)")
    fig.suptitle("Test errors of the demo models (above 0 = late, penalised more by the "
                 "NASA score)", x=0.06, y=1.04, ha="left", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise the results of run_all.py")
    parser.add_argument("--results-dir", default=str(PROJECT_DIR / "results"))
    parser.add_argument("--runs-dir", default=str(PROJECT_DIR / "checkpoints" / "runs"))
    parser.add_argument("--checkpoint-dir", default=str(PROJECT_DIR / "checkpoints"))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)

    runs = load_runs(results_dir / "runs.jsonl")
    runs.drop(columns=["history"]).sort_values(["subset", "model", "seed"]).to_csv(
        results_dir / "all_runs.csv", index=False, float_format="%.4f")

    summary = summarise(runs)
    summary.to_csv(results_dir / "summary.csv", index=False, float_format="%.4f")
    write_markdown(summary, runs, results_dir / "summary.md")

    demo = choose_demo_models(runs, Path(args.runs_dir), checkpoint_dir)
    demo.to_csv(results_dir / "demo_models.csv", index=False, float_format="%.4f")

    plot_rmse_by_subset(summary, figures_dir / "rmse_by_subset.png")
    plot_learning_curves(runs, "FD001", figures_dir / "learning_curves_FD001.png")
    for subset in SUBSETS:
        plot_test_predictions(checkpoint_dir, subset,
                              figures_dir / f"test_predictions_{subset}.png")
    plot_error_distribution(checkpoint_dir, figures_dir / "error_distribution.png")

    print((results_dir / "summary.md").read_text())
    print(f"{len(runs)} runs summarised; tables and figures in {results_dir}")


if __name__ == "__main__":
    main()
