"""Reproducibility study: anomaly detection and evaluation for one (experiment, seed) run.

Usage:
    python reproducibility_detect.py --experiment exp_a --seed 21

Threshold is calibrated on validation residuals only (99.5th percentile) and
frozen before the NASA expert labels are touched. Evaluation uses exactly the
same test timestamps as the original experiments (verified by assertion).
"""

import argparse
import ast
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

from multivariate_model import MultivariateLSTMForecaster
from multivariate_d_model import MultivariateDLSTMForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"
DATA_ROOT = BASE_DIR / "data" / "processed" / "reproducibility"
MODEL_ROOT = BASE_DIR / "models" / "reproducibility"
OUTPUT_ROOT = BASE_DIR / "outputs" / "reproducibility" / "runs"

# Read-only references for alignment verification
UNIVARIATE_RESULTS = BASE_DIR / "outputs" / "S-1_anomaly_results.npz"
ORIGINAL_RESULTS = {
    "exp_a": BASE_DIR / "outputs" / "multivariate" / "S-1_multivariate_anomaly_results.npz",
    "exp_d": BASE_DIR / "outputs" / "multivariate_d" / "S-1_multivariate_d_anomaly_results.npz",
}

CHANNEL = "S-1"
WINDOW_SIZE = 100
THRESHOLD_PERCENTILE = 99.5
EVAL_BATCH_SIZE = 256

EXPERIMENTS = {
    "exp_a": {
        "label": "Experiment A (multivariate 3-feature)",
        "features": [0, 5, 6],
        "model_class": MultivariateLSTMForecaster,
        "checkpoint_name": "multivariate_a_lstm_s1_best.pth",
    },
    "exp_d": {
        "label": "Experiment D (multivariate 2-feature)",
        "features": [0, 6],
        "model_class": MultivariateDLSTMForecaster,
        "checkpoint_name": "multivariate_d_lstm_s1_best.pth",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


def create_input_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, num_features)."""
    X = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
    return np.asarray(X, dtype=np.float32)


def main():
    args = parse_args()
    spec = EXPERIMENTS[args.experiment]
    experiment, seed = args.experiment, args.seed

    r_dir = OUTPUT_ROOT / f"{experiment}_seed{seed}"
    r_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========== REPRODUCIBILITY DETECT | {spec['label']} | SEED {seed} ==========")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", seed)

    data_dir = DATA_ROOT / experiment

    # Load scaler fitted on training split only
    scaler = np.load(data_dir / f"{CHANNEL}_scaler.npz")
    mean = scaler["mean"]
    std = scaler["std"]

    # Load validation data strictly for threshold calibration
    X_val = np.load(data_dir / f"{CHANNEL}_X_val.npy").astype(np.float32)
    y_val = np.load(data_dir / f"{CHANNEL}_y_val.npy").astype(np.float32)

    # Load and scale S-1 test data using frozen training normalization
    raw_test = np.load(TEST_DIR / f"{CHANNEL}.npy").astype(np.float32)
    test_selected = raw_test[:, spec["features"]]
    test_scaled = (test_selected - mean) / std
    X_test = create_input_sequences(test_scaled, WINDOW_SIZE)

    # Load trained model for this (experiment, seed)
    model = spec["model_class"](
        input_size=len(spec["features"]),
        hidden_size=64,
        num_layers=1,
        output_size=1,
    ).to(device)
    checkpoint = torch.load(
        MODEL_ROOT / f"{experiment}_seed{seed}" / spec["checkpoint_name"],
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

    # 2. Predict Feature 0 on S-1 test data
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

    # 3. Evaluate against NASA expert labels (final evaluation only)
    labels_df = pd.read_csv(LABEL_PATH)
    channel_row = labels_df[labels_df["chan_id"] == CHANNEL]
    if channel_row.empty:
        raise ValueError(f"NASA expert labels not found for {CHANNEL}")

    intervals = ast.literal_eval(channel_row.iloc[0]["anomaly_sequences"])
    true_labels = np.zeros(len(test_scaled), dtype=int)
    for start, end in intervals:
        true_labels[start : end + 1] = 1
    aligned_true_labels = true_labels[WINDOW_SIZE:]

    assert len(aligned_true_labels) == len(predicted_labels)
    assert len(actual) == len(predictions) == len(aligned_true_labels)

    # 4. Verify alignment against the univariate baseline and the original run
    print("\n========== TIMESTAMP ALIGNMENT VERIFICATION ==========")
    time_axis = np.arange(WINDOW_SIZE, len(test_scaled))
    print("Test window start index:", WINDOW_SIZE)
    print("Test window end index:", len(test_scaled) - 1)
    print("Number of evaluated timesteps:", len(predicted_labels))

    for name, path in (
        ("Univariate baseline", UNIVARIATE_RESULTS),
        (f"Original {experiment} run", ORIGINAL_RESULTS[experiment]),
    ):
        if not path.exists():
            print(f"{name} -> reference results not found, skipped")
            continue
        ref = np.load(path)
        same_len = len(ref["true_labels"]) == len(aligned_true_labels)
        same_labels = bool(np.array_equal(ref["true_labels"], aligned_true_labels))
        same_actual = bool(np.allclose(ref["actual"], actual, atol=1e-6))
        print(f"{name} -> same length: {same_len}, "
              f"identical labels: {same_labels}, identical normalized Feature 0: {same_actual}")
        assert same_len and same_labels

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

    # 5. Save run artifacts (isolated per experiment/seed)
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
        "Experiment": spec["label"],
        "Experiment_Key": experiment,
        "Features": str(spec["features"]),
        "Seed": seed,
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

    # 6. Visualization: errors with frozen threshold and expert-labelled anomalies
    plt.figure(figsize=(15, 6))
    plt.plot(time_axis, errors, label="Absolute Prediction Error", linewidth=0.8)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Frozen Threshold ({threshold:.3f})")
    plt.fill_between(
        time_axis,
        0,
        errors.max(),
        where=aligned_true_labels == 1,
        alpha=0.2,
        color="orange",
        label="NASA Expert-labelled Anomaly",
    )
    det_idx = np.where(predicted_labels == 1)[0]
    plt.scatter(time_axis[det_idx], errors[det_idx], color="#2b6cb0", s=8, label="Detected Anomaly")
    plt.title(f"{spec['label']} (seed {seed}): Prediction Error vs Frozen Threshold")
    plt.xlabel("Original Test Time Index")
    plt.ylabel("Absolute Prediction Error")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(r_dir / "prediction_errors.png", dpi=150)
    plt.close()

    print("\nRun metrics saved to:", metrics_path)
    print("Run artifacts saved to:", r_dir)


if __name__ == "__main__":
    main()
