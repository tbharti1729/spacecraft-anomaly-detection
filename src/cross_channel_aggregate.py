"""Cross-channel evaluation: aggregate per-run metrics into summary tables and plots.

Reads (read-only) the isolated per-run outputs written by cross_channel_detect.py
and produces:
  - individual_runs_metrics.csv     one row per (channel, seed)
  - aggregate_metrics_mean_std.csv  mean +/- std per channel across seeds
  - combined_comparison.csv         all channels plus the read-only S-1 Experiment D baseline
  - plots/<channel>_aggregate.png   per-channel actual/prediction/score/threshold/interval view
  - execution_log.txt               assembled from the per-run logs

The S-1 Experiment D reference is read from outputs/reproducibility/runs/exp_d_seed*/
metrics.csv and is never modified.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = BASE_DIR / "outputs" / "cross_channel"
RUNS_ROOT = OUTPUT_ROOT / "runs"
PLOT_ROOT = OUTPUT_ROOT / "plots"
DATA_ROOT = BASE_DIR / "data" / "processed" / "cross_channel"
BASELINE_ROOT = BASE_DIR / "outputs" / "reproducibility" / "runs"

CHANNELS = ["P-1", "T-2", "F-2", "E-13", "P-7"]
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
CHANNEL_COLORS = {
    "P-1": "#3182ce",
    "T-2": "#dd6b20",
    "F-2": "#2f855a",
    "E-13": "#805ad5",
    "P-7": "#c53030",
    "S-1 (Exp D)": "#4a5568",
}


def load_runs():
    """Load metrics for every (channel, seed) run that completed."""
    rows = []
    for channel in CHANNELS:
        for seed in SEEDS:
            run_dir = RUNS_ROOT / f"{channel}_seed{seed}"
            metrics_path = run_dir / "metrics.csv"
            if not metrics_path.exists():
                print(f"WARNING: missing run metrics: {metrics_path}")
                continue
            rows.append(pd.read_csv(metrics_path).iloc[0].to_dict())
    if not rows:
        raise RuntimeError("No run metrics found; run the training and detection runs first.")
    return pd.DataFrame(rows)


def load_stopped_channels():
    """Return channels that were stopped by the integrity gate, with their reasons."""
    stopped = []
    for channel in CHANNELS:
        manifest_path = DATA_ROOT / channel / "integrity_manifest.json"
        if not manifest_path.exists():
            stopped.append({
                "Channel": channel,
                "Status": "NOT_RUN",
                "Reason": "no integrity manifest found; channel was never prepared",
            })
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "OK":
            stopped.append({
                "Channel": channel,
                "Status": manifest.get("status", "STOPPED"),
                "Reason": manifest.get("reason", "unspecified"),
            })
    return stopped


def build_aggregate(runs_df):
    """Mean and standard deviation across seeds for every metric, per channel."""
    rows = []
    for channel in CHANNELS:
        subset = runs_df[runs_df["Channel"] == channel]
        if subset.empty:
            continue
        row = {
            "Channel": channel,
            "Features": subset.iloc[0]["Features"],
            "Target_Feature": subset.iloc[0]["Target_Feature"],
            "Anomaly_Class": subset.iloc[0]["Anomaly_Class"],
            "Anomaly_Intervals": subset.iloc[0]["Anomaly_Intervals"],
            "Seeds": ",".join(str(s) for s in sorted(subset["Seed"])),
            "N_Runs": len(subset),
            "Evaluated_Timesteps": int(subset.iloc[0]["Evaluated_Timesteps"]),
            "True_Anomaly_Points": int(subset.iloc[0]["True_Anomalies"]),
        }
        for column in METRIC_COLUMNS:
            values = subset[column].astype(float)
            row[f"{column}_Mean"] = float(values.mean())
            row[f"{column}_Std"] = float(values.std(ddof=0))
            row[f"{column}_Min"] = float(values.min())
            row[f"{column}_Max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def load_baseline():
    """Read-only S-1 Experiment D reference runs (same methodology, source channel)."""
    rows = []
    for seed in SEEDS:
        metrics_path = BASELINE_ROOT / f"exp_d_seed{seed}" / "metrics.csv"
        if not metrics_path.exists():
            print(f"WARNING: missing S-1 baseline metrics: {metrics_path}")
            continue
        row = pd.read_csv(metrics_path).iloc[0].to_dict()
        row["Channel"] = "S-1 (Exp D)"
        row["Source"] = "S-1 Experiment D reference (read-only)"
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["Source"] = "S-1 Experiment D reference (read-only)"
    return df


def build_baseline_aggregate(baseline_df):
    """Mean and std for the S-1 Experiment D reference across the same three seeds."""
    row = {
        "Channel": "S-1 (Exp D)",
        "Features": baseline_df.iloc[0]["Features"],
        "Target_Feature": 0,
        "Anomaly_Class": baseline_df.iloc[0].get("Anomaly_Class", "point/contextual"),
        "Anomaly_Intervals": baseline_df.iloc[0].get("Anomaly_Intervals", ""),
        "Seeds": ",".join(str(s) for s in sorted(baseline_df["Seed"])),
        "N_Runs": len(baseline_df),
        "Evaluated_Timesteps": int(baseline_df.iloc[0]["Evaluated_Timesteps"]),
        "True_Anomaly_Points": int(baseline_df.iloc[0]["True_Anomalies"]),
    }
    for column in METRIC_COLUMNS:
        values = baseline_df[column].astype(float)
        row[f"{column}_Mean"] = float(values.mean())
        row[f"{column}_Std"] = float(values.std(ddof=0))
        row[f"{column}_Min"] = float(values.min())
        row[f"{column}_Max"] = float(values.max())
    return pd.DataFrame([row])


def plot_channel_aggregate(channel, runs_df, aggregate_df, out_path):
    """Per-channel summary plot: actual, mean prediction, mean anomaly score,
    per-seed thresholds, expert-labelled anomaly intervals, and seed F1 spread."""
    subset = runs_df[runs_df["Channel"] == channel].sort_values("Seed")
    if subset.empty:
        return

    fig, axes = plt.subplots(4, 1, figsize=(15, 15))

    actuals, predictions, errors, labels, time_index = [], [], [], [], None
    thresholds = []
    for _, run in subset.iterrows():
        npz_path = RUNS_ROOT / f"{channel}_seed{int(run['Seed'])}" / "anomaly_results.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        actuals.append(data["actual"])
        predictions.append(data["predictions"])
        errors.append(data["errors"])
        labels.append(data["true_labels"])
        time_index = data["time_index"]
        thresholds.append(float(data["threshold"]))

    if time_index is None:
        plt.close(fig)
        return

    actual = np.mean(actuals, axis=0)
    prediction_mean = np.mean(predictions, axis=0)
    error_mean = np.mean(errors, axis=0)
    true_labels = labels[0]
    color = CHANNEL_COLORS.get(channel, "#3182ce")

    # 1. Actual vs mean prediction with expert intervals
    axes[0].plot(time_index, actual, label="Actual Feature 0 (Normalized)", linewidth=0.9,
                 color="#2d3748")
    axes[0].plot(time_index, prediction_mean, label="Mean prediction across seeds",
                 linewidth=0.9, color=color, alpha=0.9)
    axes[0].fill_between(time_index, actual.min(), actual.max(), where=true_labels == 1,
                         color="orange", alpha=0.25, label="NASA Expert-labelled Anomaly")
    axes[0].set_title(f"{channel}: actual Feature 0 vs mean LSTM prediction (features [0, 6])")
    axes[0].set_ylabel("Normalized Feature 0")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # 2. Mean anomaly score with each seed's frozen threshold
    axes[1].plot(time_index, error_mean, label="Mean anomaly score across seeds",
                 linewidth=0.9, color=color)
    for index, threshold in enumerate(thresholds):
        axes[1].axhline(threshold, color="red", linestyle="--", linewidth=1.0, alpha=0.8,
                        label="Frozen validation threshold" if index == 0 else None)
    axes[1].fill_between(time_index, 0, error_mean.max(), where=true_labels == 1,
                         color="orange", alpha=0.2, label="NASA Expert-labelled Anomaly")
    axes[1].set_title("Mean anomaly score (absolute residual) vs frozen per-seed thresholds")
    axes[1].set_ylabel("Anomaly Score")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    # 3. Per-seed metric spread
    agg = aggregate_df[aggregate_df["Channel"] == channel].iloc[0]
    x = np.arange(len(subset))
    width = 0.25
    axes[2].bar(x - width, subset["Precision"], width, label="Precision", color="#3182ce")
    axes[2].bar(x, subset["Recall"], width, label="Recall", color="#dd6b20")
    axes[2].bar(x + width, subset["F1_Score"], width, label="F1-score", color="#2f855a")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"seed {int(s)}" for s in subset["Seed"]])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Score")
    axes[2].set_title(
        f"Per-seed scores: F1 {agg['F1_Score_Mean']:.4f} ± {agg['F1_Score_Std']:.4f}, "
        f"P {agg['Precision_Mean']:.4f} ± {agg['Precision_Std']:.4f}, "
        f"R {agg['Recall_Mean']:.4f} ± {agg['Recall_Std']:.4f}"
    )
    axes[2].legend(loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].set_axisbelow(True)

    # 4. Anomaly score detail over the expert intervals only
    in_anomaly = true_labels == 1
    if in_anomaly.any():
        axes[3].plot(time_index[in_anomaly], error_mean[in_anomaly], linewidth=0.9,
                     color="#c53030", label="Anomaly score inside expert intervals")
        axes[3].axhline(thresholds[0], color="red", linestyle="--", linewidth=1.0,
                        label=f"Seed {int(subset.iloc[0]['Seed'])} threshold ({thresholds[0]:.3f})")
        axes[3].set_title("Anomaly score restricted to expert-labelled anomaly points")
        axes[3].set_ylabel("Anomaly Score")
        axes[3].legend(loc="upper right")
        axes[3].grid(alpha=0.3)

    for spine in ("top", "right"):
        for ax in axes:
            ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_channel_comparison(aggregate_df, baseline_agg, out_path):
    """F1 and FPR comparison across all evaluated channels (mean ± std)."""
    channels = list(aggregate_df["Channel"])
    means = list(aggregate_df["F1_Score_Mean"])
    stds = list(aggregate_df["F1_Score_Std"])
    labels = list(channels)
    colors = [CHANNEL_COLORS.get(c, "#3182ce") for c in channels]

    if baseline_agg is not None and not baseline_agg.empty:
        labels.append("S-1 (Exp D)")
        means.append(float(baseline_agg.iloc[0]["F1_Score_Mean"]))
        stds.append(float(baseline_agg.iloc[0]["F1_Score_Std"]))
        colors.append(CHANNEL_COLORS["S-1 (Exp D)"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    positions = np.arange(len(labels))
    axes[0].bar(positions, means, 0.55, color=colors, alpha=0.8, edgecolor="white",
                linewidth=2, zorder=2)
    axes[0].errorbar(positions, means, yerr=stds, fmt="none", ecolor="#2d3748",
                     elinewidth=2, capsize=6, zorder=3)
    for position, mean, std in zip(positions, means, stds):
        axes[0].text(position, mean + std + 0.015, f"{mean:.3f}±{std:.3f}",
                     ha="center", va="bottom", fontsize=9, color="#1a202c",
                     fontweight="bold")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("F1-score")
    axes[0].set_title("F1-score by channel (mean ± std over seeds 21/42/123)")
    axes[0].set_ylim(0, max(0.8, max(means) + 0.18))
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_axisbelow(True)

    axes[1].scatter(means, list(aggregate_df["FPR_Mean"]) if baseline_agg is None
                    else list(aggregate_df["FPR_Mean"]) + [float(baseline_agg.iloc[0]["FPR_Mean"])],
                    c=colors, s=110, edgecolor="white", linewidth=1.5, zorder=3)
    for position, mean, std in zip(positions, means, stds):
        axes[1].errorbar(mean, list(aggregate_df["FPR_Mean"])[position] if position < len(aggregate_df)
                         else float(baseline_agg.iloc[0]["FPR_Mean"]),
                         yerr=std if position < len(aggregate_df) else float(baseline_agg.iloc[0]["FPR_Std"]),
                         fmt="none", ecolor="#2d3748", elinewidth=1.5, capsize=5, zorder=2)
    for label, mean, color in zip(labels, means, colors):
        fpr_value = (list(aggregate_df["FPR_Mean"]) + [float(baseline_agg.iloc[0]["FPR_Mean"])]
                     if baseline_agg is not None else list(aggregate_df["FPR_Mean"]))[labels.index(label)]
        axes[1].annotate(label, (mean, fpr_value), textcoords="offset points",
                         xytext=(8, 5), fontsize=9, color="#1a202c")
    axes[1].set_xlabel("F1-score (mean)")
    axes[1].set_ylabel("False positive rate (mean)")
    axes[1].set_title("Precision-recall style summary per channel")
    axes[1].grid(alpha=0.3)
    axes[1].set_axisbelow(True)

    for ax in axes:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def assemble_execution_log(runs_df, stopped):
    """Concatenate the per-run stdout logs into a single execution log."""
    lines = [
        "=" * 100,
        "CROSS-CHANNEL MODEL EVALUATION - EXECUTION LOG",
        "=" * 100,
        "",
        "Methodology (fixed, matched to the verified Experiment D implementation):",
        "  Input features          : [0, 6]",
        "  Prediction target       : Feature 0 (next timestep)",
        "  Sequence length         : 100",
        "  Model                   : nn.LSTM(input_size=2, hidden_size=64, num_layers=1) + nn.Linear(64, 1)",
        "  Trainable parameters    : 17,473 (17,408 LSTM + 65 FC)",
        "  Chronological split     : 80% train / 20% validation",
        "  Scaler fitting          : training portion only (frozen for validation and test)",
        "  Optimiser               : Adam(lr=0.001), MSELoss, max 30 epochs, patience 6, batch 64",
        "  Anomaly threshold       : 99.5th percentile of validation residuals only, frozen before test",
        "  Random seeds            : 21, 42, 123 (separate model per channel and seed)",
        "  Temporal alignment      : predictions and labels both start at test index 100",
        "",
    ]

    for channel in CHANNELS:
        lines.append("-" * 100)
        lines.append(f"CHANNEL: {channel}")
        lines.append("-" * 100)
        manifest_path = DATA_ROOT / channel / "integrity_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            lines.append(f"  integrity status: {manifest.get('status')}")
            if manifest.get("status") != "OK":
                lines.append(f"  STOPPED REASON: {manifest.get('reason')}")
                lines.append("")
                continue
            lines.append(f"  train shape: {manifest.get('train_shape')}, test shape: {manifest.get('test_shape')}")
            lines.append(f"  expert anomaly intervals: {manifest.get('anomaly_intervals')}")
            lines.append(f"  split index: {manifest.get('split_index')}, "
                         f"train sequences: {manifest.get('train_sequences')}, "
                         f"val sequences: {manifest.get('val_sequences')}")
            lines.append(f"  scaler mean: {manifest.get('scaler_mean')}")
            lines.append(f"  scaler std: {manifest.get('scaler_std')}")

        for seed in SEEDS:
            run_dir = RUNS_ROOT / f"{channel}_seed{seed}"
            metrics_path = run_dir / "metrics.csv"
            lines.append("")
            lines.append(f"  --- seed {seed} ---")
            for log_name in ("train.log", "run.log"):
                log_path = run_dir / log_name
                if log_path.exists():
                    lines.append(f"  [{log_name}]")
                    lines.append(log_path.read_text(encoding="utf-8").rstrip())
            if not (run_dir / "train.log").exists() and not (run_dir / "run.log").exists():
                lines.append("  (no run log present)")
            if metrics_path.exists():
                lines.append("  metrics.csv:")
                lines.append(pd.read_csv(metrics_path).to_string(index=False))
        lines.append("")

    if stopped:
        lines.append("=" * 100)
        lines.append("STOPPED / NOT-RUN CHANNELS")
        lines.append("=" * 100)
        for item in stopped:
            lines.append(f"  {item['Channel']}: {item['Status']} - {item['Reason']}")
        lines.append("")

    lines.append("=" * 100)
    lines.append("SUMMARY OF COMPLETED RUNS")
    lines.append("=" * 100)
    if not runs_df.empty:
        lines.append(runs_df[[
            "Channel", "Seed", "Epochs_Run", "Validation_Loss", "Threshold",
            "Precision", "Recall", "F1_Score", "FPR", "TP", "FP", "TN", "FN",
        ]].to_string(index=False))
    lines.append("")

    return "\n".join(lines)


def write_pipeline_verification():
    """Record the S-1 pipeline-verification runs (same code path, known-answer channel).

    S-1 is not one of the requested evaluation channels; it was pushed through the
    cross-channel scripts to prove the pipeline reproduces the verified Experiment D
    numbers before the other channels were run.
    """
    rows = []
    for seed in SEEDS:
        metrics_path = RUNS_ROOT / f"S-1_seed{seed}" / "metrics.csv"
        if metrics_path.exists():
            rows.append(pd.read_csv(metrics_path).iloc[0].to_dict())
    if not rows:
        return None

    verify = pd.DataFrame(rows)
    baseline = load_baseline()
    if baseline is not None:
        baseline = baseline.set_index("Seed")
        verify["ExpD_Threshold"] = [float(baseline.loc[s, "Threshold"]) for s in verify["Seed"]]
        verify["ExpD_F1_Score"] = [float(baseline.loc[s, "F1_Score"]) for s in verify["Seed"]]
        verify["ExpD_Recall"] = [float(baseline.loc[s, "Recall"]) for s in verify["Seed"]]
        verify["ExpD_Precision"] = [float(baseline.loc[s, "Precision"]) for s in verify["Seed"]]
        verify["Threshold_Matches_ExpD"] = np.isclose(
            verify["Threshold"], verify["ExpD_Threshold"], rtol=0, atol=1e-6
        )
        verify["F1_Matches_ExpD"] = np.isclose(
            verify["F1_Score"], verify["ExpD_F1_Score"], rtol=0, atol=1e-6
        )

    path = OUTPUT_ROOT / "pipeline_verification_S-1.csv"
    verify.to_csv(path, index=False)
    return verify


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)

    runs_df = load_runs()
    runs_df = runs_df.sort_values(["Channel", "Seed"]).reset_index(drop=True)
    stopped = load_stopped_channels()

    individual_path = OUTPUT_ROOT / "individual_runs_metrics.csv"
    runs_df.to_csv(individual_path, index=False)

    aggregate_df = build_aggregate(runs_df)
    aggregate_path = OUTPUT_ROOT / "aggregate_metrics_mean_std.csv"

    baseline_df = load_baseline()
    baseline_agg = build_baseline_aggregate(baseline_df) if baseline_df is not None else None
    if baseline_agg is not None:
        aggregate_df = pd.concat([aggregate_df, baseline_agg], ignore_index=True)
    aggregate_df.to_csv(aggregate_path, index=False)

    # Combined comparison CSV: every channel plus the read-only S-1 Experiment D baseline
    combined = runs_df.copy()
    combined.insert(0, "Source", "Cross-channel evaluation")
    if baseline_df is not None:
        combined = pd.concat([combined, baseline_df], ignore_index=True)
    combined_path = OUTPUT_ROOT / "combined_comparison.csv"
    combined.to_csv(combined_path, index=False)

    # Per-channel aggregate plots
    for channel in CHANNELS:
        plot_path = PLOT_ROOT / f"{channel}_aggregate.png"
        plot_channel_aggregate(channel, runs_df, build_aggregate(runs_df), plot_path)
        if plot_path.exists():
            print("Plot saved:", plot_path)

    if not aggregate_df.empty:
        plot_channel_comparison(
            build_aggregate(runs_df), baseline_agg, PLOT_ROOT / "channel_comparison.png"
        )
        print("Plot saved:", PLOT_ROOT / "channel_comparison.png")

    # Execution log
    log_path = OUTPUT_ROOT / "execution_log.txt"
    log_path.write_text(assemble_execution_log(runs_df, stopped), encoding="utf-8")

    # Pipeline verification against the known-answer channel S-1
    verification = write_pipeline_verification()
    if verification is not None:
        print("\n========== PIPELINE VERIFICATION (S-1, known-answer channel) ==========")
        print(verification[[
            "Seed", "Threshold", "ExpD_Threshold", "Threshold_Matches_ExpD",
            "F1_Score", "ExpD_F1_Score", "F1_Matches_ExpD",
        ]].to_string(index=False))
        print("Verification CSV:", OUTPUT_ROOT / "pipeline_verification_S-1.csv")

    # Stopped-channel manifest
    if stopped:
        stopped_path = OUTPUT_ROOT / "stopped_channels.json"
        stopped_path.write_text(json.dumps(stopped, indent=2), encoding="utf-8")

    print("\n========== INDIVIDUAL RUNS ==========")
    print(runs_df[[
        "Channel", "Seed", "Epochs_Run", "Validation_Loss", "Threshold",
        "Precision", "Recall", "F1_Score", "FPR", "TP", "FP", "TN", "FN",
    ]].to_string(index=False))

    print("\n========== PER-CHANNEL AGGREGATE (mean +/- std over seeds 21, 42, 123) ==========")
    summary = aggregate_df[[
        "Channel", "Seeds", "N_Runs",
        "Precision_Mean", "Precision_Std",
        "Recall_Mean", "Recall_Std",
        "F1_Score_Mean", "F1_Score_Std",
        "FPR_Mean", "FPR_Std",
        "Validation_Loss_Mean", "Validation_Loss_Std",
        "Threshold_Mean", "Threshold_Std",
    ]]
    print(summary.to_string(index=False))

    if stopped:
        print("\n========== STOPPED / NOT-RUN CHANNELS ==========")
        for item in stopped:
            print(f"  {item['Channel']}: {item['Status']} - {item['Reason']}")

    print("\nIndividual runs CSV:", individual_path)
    print("Aggregate CSV:", aggregate_path)
    print("Combined comparison CSV:", combined_path)
    print("Execution log:", log_path)


if __name__ == "__main__":
    main()
