"""Reproducibility study: aggregate per-run metrics into summary tables and plots.

Reads the isolated per-run outputs written by reproducibility_train.py and
reproducibility_detect.py (read-only) and produces:
  - individual_runs_metrics.csv
  - aggregate_metrics_mean_std.csv
  - F1_comparison_error_bars.png
  - precision_recall_comparison.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = BASE_DIR / "outputs" / "reproducibility"
RUNS_ROOT = OUTPUT_ROOT / "runs"

EXPERIMENTS = ["exp_a", "exp_d"]
SEEDS = [21, 42, 123]

METRIC_COLUMNS = [
    "Precision",
    "Recall",
    "F1_Score",
    "FPR",
    "TP",
    "FP",
    "TN",
    "FN",
    "Validation_Loss",
    "Threshold",
]

# Colour-blind-safe categorical pair, consistent with the project's existing plots
EXPERIMENT_COLORS = {"exp_a": "#3182ce", "exp_d": "#dd6b20"}
EXPERIMENT_LABELS = {
    "exp_a": "Experiment A\n[0, 5, 6]",
    "exp_d": "Experiment D\n[0, 6]",
}


def load_runs():
    """Load metrics for every (experiment, seed) run."""
    rows = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            run_dir = RUNS_ROOT / f"{experiment}_seed{seed}"
            metrics_path = run_dir / "metrics.csv"
            if not metrics_path.exists():
                print(f"WARNING: missing run metrics: {metrics_path}")
                continue
            rows.append(pd.read_csv(metrics_path).iloc[0].to_dict())
    if not rows:
        raise RuntimeError("No run metrics found; run the training and detection runs first.")
    return pd.DataFrame(rows)


def build_aggregate(runs_df):
    """Mean and standard deviation across seeds for every metric."""
    rows = []
    for experiment in EXPERIMENTS:
        subset = runs_df[runs_df["Experiment_Key"] == experiment]
        if subset.empty:
            continue
        row = {
            "Experiment": subset.iloc[0]["Experiment"],
            "Experiment_Key": experiment,
            "Features": subset.iloc[0]["Features"],
            "Seeds": ",".join(str(s) for s in sorted(subset["Seed"])),
            "N_Runs": len(subset),
        }
        for column in METRIC_COLUMNS:
            values = subset[column].astype(float)
            row[f"{column}_Mean"] = float(values.mean())
            row[f"{column}_Std"] = float(values.std(ddof=0))
            row[f"{column}_Min"] = float(values.min())
            row[f"{column}_Max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_f1_error_bars(runs_df, aggregate_df, out_path):
    """F1 per experiment with mean +/- standard deviation and per-seed points."""
    fig, ax = plt.subplots(figsize=(9, 6))

    positions = np.arange(len(EXPERIMENTS))
    width = 0.5

    for position, experiment in zip(positions, EXPERIMENTS):
        subset = runs_df[runs_df["Experiment_Key"] == experiment]
        if subset.empty:
            continue
        color = EXPERIMENT_COLORS[experiment]
        mean = aggregate_df.loc[
            aggregate_df["Experiment_Key"] == experiment, "F1_Score_Mean"
        ].iloc[0]
        std = aggregate_df.loc[
            aggregate_df["Experiment_Key"] == experiment, "F1_Score_Std"
        ].iloc[0]

        ax.bar(
            position,
            mean,
            width=width,
            color=color,
            alpha=0.75,
            edgecolor="white",
            linewidth=2,
            zorder=2,
        )
        ax.errorbar(
            position,
            mean,
            yerr=std,
            fmt="none",
            ecolor="#2d3748",
            elinewidth=2,
            capsize=6,
            zorder=3,
        )
        ax.scatter(
            np.full(len(subset), position, dtype=float),
            subset["F1_Score"],
            color="#1a202c",
            s=42,
            zorder=4,
            edgecolor="white",
            linewidth=1,
            label="Individual seed run" if experiment == EXPERIMENTS[0] else None,
        )
        ax.text(
            position,
            mean + std + 0.012,
            f"{mean:.4f} ± {std:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#1a202c",
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([EXPERIMENT_LABELS[e] for e in EXPERIMENTS])
    ax.set_ylabel("F1-score")
    ax.set_title("F1 Comparison Across Seeds (mean ± std, n=3 per experiment)")
    ax.set_ylim(0, max(0.75, runs_df["F1_Score"].max() + 0.12))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_precision_recall(runs_df, aggregate_df, out_path):
    """Precision vs recall in metric space, one point per seed plus the mean."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for experiment in EXPERIMENTS:
        subset = runs_df[runs_df["Experiment_Key"] == experiment]
        if subset.empty:
            continue
        color = EXPERIMENT_COLORS[experiment]
        ax.scatter(
            subset["Recall"],
            subset["Precision"],
            color=color,
            s=90,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=f"{EXPERIMENT_LABELS[experiment].replace(chr(10), ' ')} (individual seeds)",
        )
        mean = aggregate_df.loc[
            aggregate_df["Experiment_Key"] == experiment
        ].iloc[0]
        ax.scatter(
            [mean["Recall_Mean"]],
            [mean["Precision_Mean"]],
            marker="*",
            s=320,
            color=color,
            edgecolor="#1a202c",
            linewidth=1.2,
            zorder=4,
            label=f"{EXPERIMENT_LABELS[experiment].replace(chr(10), ' ')} (mean)",
        )
        ax.annotate(
            f"mean P={mean['Precision_Mean']:.3f}, R={mean['Recall_Mean']:.3f}",
            (mean["Recall_Mean"], mean["Precision_Mean"]),
            textcoords="offset points",
            xytext=(12, -18),
            fontsize=10,
            color="#1a202c",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision vs Recall Across Seeds (mean marked with star)")
    ax.set_xlim(0.30, 0.60)
    ax.set_ylim(0.60, 1.0)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    runs_df = load_runs()
    runs_df = runs_df.sort_values(["Experiment_Key", "Seed"]).reset_index(drop=True)

    individual_path = OUTPUT_ROOT / "individual_runs_metrics.csv"
    runs_df.to_csv(individual_path, index=False)

    aggregate_df = build_aggregate(runs_df)
    aggregate_path = OUTPUT_ROOT / "aggregate_metrics_mean_std.csv"
    aggregate_df.to_csv(aggregate_path, index=False)

    plot_f1_error_bars(runs_df, aggregate_df, OUTPUT_ROOT / "F1_comparison_error_bars.png")
    plot_precision_recall(runs_df, aggregate_df, OUTPUT_ROOT / "precision_recall_comparison.png")

    print("========== INDIVIDUAL RUNS ==========")
    print(runs_df[[
        "Experiment_Key", "Seed", "Epochs_Run", "Validation_Loss", "Threshold",
        "Precision", "Recall", "F1_Score", "FPR", "TP", "FP", "TN", "FN",
    ]].to_string(index=False))

    print("\n========== AGGREGATE (mean +/- std over seeds 21, 42, 123) ==========")
    summary = aggregate_df[[
        "Experiment_Key", "Seeds", "N_Runs",
        "Precision_Mean", "Precision_Std",
        "Recall_Mean", "Recall_Std",
        "F1_Score_Mean", "F1_Score_Std",
        "FPR_Mean", "FPR_Std",
        "Validation_Loss_Mean", "Validation_Loss_Std",
        "Threshold_Mean", "Threshold_Std",
    ]]
    print(summary.to_string(index=False))

    # Directional check: does the seed spread support a superiority claim?
    f1_a = aggregate_df.loc[
        aggregate_df["Experiment_Key"] == "exp_a", "F1_Score_Mean"
    ].iloc[0]
    f1_d = aggregate_df.loc[
        aggregate_df["Experiment_Key"] == "exp_d", "F1_Score_Mean"
    ].iloc[0]
    std_a = aggregate_df.loc[
        aggregate_df["Experiment_Key"] == "exp_a", "F1_Score_Std"
    ].iloc[0]
    std_d = aggregate_df.loc[
        aggregate_df["Experiment_Key"] == "exp_d", "F1_Score_Std"
    ].iloc[0]
    separation = abs(f1_d - f1_a)
    print("\n========== REPRODUCIBILITY READING ==========")
    print(f"Mean F1 difference (D - A): {f1_d - f1_a:+.4f}")
    print(f"Pooled seed spread (std_A={std_a:.4f}, std_D={std_d:.4f})")
    print(f"Absolute mean difference: {separation:.4f}")
    if separation > (std_a + std_d):
        print(
            "Reading: the mean gap between the two experiments exceeds the sum of "
            "their seed-to-seed standard deviations, so the repeated results support "
            "a directional difference."
        )
    else:
        print(
            "Reading: the mean gap between the two experiments does NOT exceed the "
            "sum of their seed-to-seed standard deviations, so the repeated results "
            "do NOT support claiming one model is superior."
        )

    print("\nIndividual runs CSV:", individual_path)
    print("Aggregate CSV:", aggregate_path)
    print("Plots saved to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
