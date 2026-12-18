"""Cross-channel evaluation: anomaly detection and evaluation for one (channel, seed).

Replicates the verified Experiment D detection procedure: the anomaly threshold
is the 99.5th percentile of validation residuals only and is frozen before the
expert labels are consulted; the test timeline is aligned to the 100-observation
context window exactly as in Experiment D (predictions and labels both start at
test index WINDOW_SIZE).

Usage:
    python cross_channel_detect.py --channel P-1 --seed 21
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from multivariate_d_model import MultivariateDLSTMForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"
DATA_ROOT = BASE_DIR / "data" / "processed" / "cross_channel"
MODEL_ROOT = BASE_DIR / "models" / "cross_channel"
OUTPUT_ROOT = BASE_DIR / "outputs" / "cross_channel" / "runs"
PLOT_ROOT = BASE_DIR / "outputs" / "cross_channel" / "plots"

SELECTED_FEATURES = [0, 6]
WINDOW_SIZE = 100
THRESHOLD_PERCENTILE = 99.5
EVAL_BATCH_SIZE = 256
HIDDEN_SIZE = 64
NUM_LAYERS = 1
OUTPUT_SIZE = 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


def run_dir(channel, seed):
    return OUTPUT_ROOT / f"{channel}_seed{seed}"


def model_dir(channel, seed):
    return MODEL_ROOT / f"{channel}_seed{seed}"


def create_input_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, num_features)."""
    X = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
    return np.asarray(X, dtype=np.float32)


def main():
    args = parse_args()
    channel, seed = args.channel, args.seed

    r_dir = run_dir(channel, seed)
    r_dir.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========== CROSS-CHANNEL DETECT | {channel} | SEED {seed} ==========")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", seed)

    data_dir = DATA_ROOT / channel

    # Load scaler fitted on training split only
    scaler = np.load(data_dir / f"{channel}_scaler.npz")
    mean = scaler["mean"]
    std = scaler["std"]

    # Load validation data strictly for threshold calibration
    X_val = np.load(data_dir / f"{channel}_X_val.npy").astype(np.float32)
    y_val = np.load(data_dir / f"{channel}_y_val.npy").astype(np.float32)

    # Load and scale this channel's test data using the frozen training normalization
    raw_test = np.load(TEST_DIR / f"{channel}.npy").astype(np.float32)
    test_selected = raw_test[:, SELECTED_FEATURES]
    test_scaled = (test_selected - mean) / std
    X_test = create_input_sequences(test_scaled, WINDOW_SIZE)

    # Load the trained model for this (channel, seed)
    model = MultivariateDLSTMForecaster(
        input_size=len(SELECTED_FEATURES),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
    ).to(device)
    checkpoint = torch.load(
        model_dir(channel, seed) / f"cross_channel_{channel}_seed{seed}_best.pth",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint)
    model.eval()

    # 1. Calibrate threshold using validation errors only
    with torch.no_grad():
        val_preds = model(torch.tensor(X_val, dtype=torch.float32).to(device))
        val_errors = torch.abs(
            val_preds - torch.tensor(y_val, dtype=torch.float32).to(device)
        ).cpu().numpy().flatten()

    threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))
    print("\n========== THRESHOLD CALIBRATION (VALIDATION ONLY) ==========")
    print("Threshold percentile:", THRESHOLD_PERCENTILE)
    print("Frozen anomaly threshold:", f"{threshold:.6f}")
    print("Validation mean error:", f"{val_errors.mean():.6f}")
    print("Validation max error:", f"{val_errors.max():.6f}")

    # 2. Predict Feature 0 on this channel's test data
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    test_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test_tensor), EVAL_BATCH_SIZE):
            batch = X_test_tensor[i : i + EVAL_BATCH_SIZE]
            test_preds.append(model(batch).cpu().numpy())

    predictions = np.concatenate(test_preds).flatten()
    actual = test_scaled[WINDOW_SIZE:, 0]
    errors = np.abs(actual - predictions)
    predicted_labels = (errors > threshold).astype(int)

    # 3. Evaluate against this channel's own expert labels
    labels_df = pd.read_csv(LABEL_PATH)
    rows = labels_df[labels_df["chan_id"] == channel]
    if len(rows) == 0:
        reason = "no expert labels in labeled_anomalies.csv"
        print(f"DATA INTEGRITY FAILURE for {channel}: {reason}")
        (r_dir / "failure.json").write_text(
            json.dumps({"channel": channel, "seed": seed, "status": "STOPPED", "reason": reason}, indent=2),
            encoding="utf-8",
        )
        sys.exit(2)
    if len(rows) > 1:
        reason = (
            f"{len(rows)} expert-label rows for {channel}; duplicated label rows are ambiguous "
            "and no single interval set can be selected without changing the methodology"
        )
        print(f"DATA INTEGRITY FAILURE for {channel}: {reason}")
        (r_dir / "failure.json").write_text(
            json.dumps({"channel": channel, "seed": seed, "status": "STOPPED", "reason": reason}, indent=2),
            encoding="utf-8",
        )
        sys.exit(2)

    row = rows.iloc[0]
    intervals = ast.literal_eval(row["anomaly_sequences"])
    anomaly_class = row["class"]

    true_labels = np.zeros(len(test_scaled), dtype=int)
    for start, end in intervals:
        true_labels[start : end + 1] = 1
    aligned_true_labels = true_labels[WINDOW_SIZE:]

    assert len(aligned_true_labels) == len(predicted_labels)
    assert len(actual) == len(predictions) == len(aligned_true_labels)

    # 4. Verify temporal alignment after the context window
    time_axis = np.arange(WINDOW_SIZE, len(test_scaled))
    print("\n========== TEMPORAL ALIGNMENT VERIFICATION ==========")
    print("Test window start index:", WINDOW_SIZE)
    print("Test window end index:", len(test_scaled) - 1)
    print("Evaluated timesteps:", len(predicted_labels))
    print("Expected (test length - window):", len(test_scaled) - WINDOW_SIZE)
    print("Expert intervals (test timeline):", intervals)
    print("Expert anomaly points in evaluated range:", int(aligned_true_labels.sum()))
    if len(predicted_labels) != len(test_scaled) - WINDOW_SIZE:
        raise AssertionError("Temporal alignment failure: prediction count does not match "
                             "test length minus context window")

    precision = float(precision_score(aligned_true_labels, predicted_labels, zero_division=0))
    recall = float(recall_score(aligned_true_labels, predicted_labels, zero_division=0))
    f1 = float(f1_score(aligned_true_labels, predicted_labels, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(
        aligned_true_labels, predicted_labels, labels=[0, 1]
    ).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    print("\n========== DETECTION RESULTS ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"FPR:       {fpr:.4f}")
    print(f"Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

    # 5. Save run artifacts
    np.savez(
        r_dir / "anomaly_results.npz",
        actual=actual,
        predictions=predictions,
        errors=errors,
        val_errors=val_errors,
        threshold=threshold,
        predicted_labels=predicted_labels,
        true_labels=aligned_true_labels,
        time_index=time_axis,
    )

    history = np.load(r_dir / "training_history.npz")
    best_val_loss = float(history["best_val_loss"])
    epochs_run = int(history["epochs_run"])

    metrics_df = pd.DataFrame([{
        "Channel": channel,
        "Seed": seed,
        "Features": str(SELECTED_FEATURES),
        "Target_Feature": 0,
        "Window_Size": WINDOW_SIZE,
        "Anomaly_Class": anomaly_class,
        "Anomaly_Intervals": ";".join(f"[{s},{e}]" for s, e in intervals),
        "Epochs_Run": epochs_run,
        "Validation_Loss": best_val_loss,
        "Threshold": threshold,
        "Threshold_Percentile": THRESHOLD_PERCENTILE,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "FPR": fpr,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Detected_Anomalies": int(predicted_labels.sum()),
        "True_Anomalies": int(aligned_true_labels.sum()),
        "Evaluated_Timesteps": len(aligned_true_labels),
    }])
    metrics_path = r_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # 6. Visualization: actual vs predicted, anomaly score vs threshold, expert intervals
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)

    axes[0].plot(time_axis, actual, label="Actual Feature 0 (Normalized)", linewidth=0.8)
    axes[0].plot(time_axis, predictions, label="Predicted Feature 0", linewidth=0.8, alpha=0.85)
    axes[0].fill_between(
        time_axis, actual.min(), actual.max(),
        where=aligned_true_labels == 1,
        color="orange", alpha=0.25,
        label="NASA Expert-labelled Anomaly",
    )
    axes[0].set_title(
        f"{channel} - LSTM [0, 6] predicting Feature 0 (seed {seed}): "
        f"Actual vs Predicted | P={precision:.3f} R={recall:.3f} F1={f1:.3f} FPR={fpr:.4f}"
    )
    axes[0].set_ylabel("Normalized Feature 0")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(time_axis, errors, label="Anomaly Score (absolute residual)", linewidth=0.8,
                 color="#2b6cb0")
    axes[1].axhline(threshold, color="red", linestyle="--",
                     label=f"Frozen Threshold ({threshold:.3f})")
    axes[1].fill_between(
        time_axis, 0, errors.max(),
        where=aligned_true_labels == 1,
        color="orange", alpha=0.2,
        label="NASA Expert-labelled Anomaly",
    )
    axes[1].set_ylabel("Anomaly Score")
    axes[1].set_title("Anomaly score vs frozen validation-residual threshold")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    det_idx = np.where(predicted_labels == 1)[0]
    axes[2].scatter(time_axis[det_idx], actual[det_idx], color="red", s=10,
                    label="Detected Anomaly")
    axes[2].plot(time_axis, actual, color="#a0aec0", linewidth=0.6,
                 label="Actual Feature 0")
    for start, end in intervals:
        axes[2].axvspan(start, end, color="orange", alpha=0.25,
                       label="NASA Expert-labelled Anomaly" if start == intervals[0][0] else None)
    axes[2].set_xlabel("Original Test Time Index")
    axes[2].set_ylabel("Normalized Feature 0")
    axes[2].set_title("Detected anomalies vs expert-labelled intervals")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    plot_path = PLOT_ROOT / f"{channel}_seed{seed}_anomaly_detection.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print("\nRun metrics saved to:", metrics_path)
    print("Run artifacts saved to:", r_dir)
    print("Plot saved to:", plot_path)


if __name__ == "__main__":
    main()
