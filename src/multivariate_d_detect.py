"""Anomaly detection and evaluation for Experiment D: Multivariate LSTM (S-1, features [0, 6])."""

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from multivariate_d_model import MultivariateDLSTMForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "multivariate_d"
MODEL_DIR = BASE_DIR / "models" / "multivariate_d"
OUTPUT_DIR = BASE_DIR / "outputs" / "multivariate_d"

# Read-only references for cross-experiment alignment / comparison
UNIVARIATE_RESULTS = BASE_DIR / "outputs" / "S-1_anomaly_results.npz"
EXP_A_RESULTS = BASE_DIR / "outputs" / "multivariate" / "S-1_multivariate_anomaly_results.npz"
EXP_B_RESULTS = BASE_DIR / "outputs" / "multivariate_b" / "S-1_multivariate_b_anomaly_results.npz"
EXP_C_RESULTS = BASE_DIR / "outputs" / "multivariate_c" / "S-1_multivariate_c_anomaly_results.npz"

CHANNEL = "S-1"
SELECTED_FEATURES = [0, 6]
WINDOW_SIZE = 100
THRESHOLD_PERCENTILE = 99.5
EVAL_BATCH_SIZE = 256
SEED = 42


def create_input_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, num_features)."""
    X = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
    return np.asarray(X, dtype=np.float32)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Random seed:", SEED)

    # Load scaler fitted on training split
    scaler = np.load(PROCESSED_DIR / f"{CHANNEL}_multivariate_d_scaler.npz")
    mean = scaler["mean"]
    std = scaler["std"]

    # Load validation data strictly for threshold calibration
    X_val = np.load(PROCESSED_DIR / f"{CHANNEL}_X_val.npy").astype(np.float32)
    y_val = np.load(PROCESSED_DIR / f"{CHANNEL}_y_val.npy").astype(np.float32)

    # Load and scale S-1 test data using frozen training normalization
    raw_test = np.load(TEST_DIR / f"{CHANNEL}.npy").astype(np.float32)
    test_selected = raw_test[:, SELECTED_FEATURES]
    test_scaled = (test_selected - mean) / std
    X_test = create_input_sequences(test_scaled, WINDOW_SIZE)

    # Load trained multivariate LSTM
    model = MultivariateDLSTMForecaster(
        input_size=len(SELECTED_FEATURES),
        hidden_size=64,
        num_layers=1,
        output_size=1,
    ).to(device)
    checkpoint = torch.load(
        MODEL_DIR / "multivariate_d_lstm_s1_best.pth",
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

    # 3. Evaluate against NASA expert labels (used exclusively for final evaluation)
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

    # 4. Verify alignment with the univariate baseline and Experiments A / B / C
    print("\n========== TIMESTAMP ALIGNMENT VERIFICATION ==========")
    time_axis = np.arange(WINDOW_SIZE, len(test_scaled))
    print("Test window start index:", WINDOW_SIZE)
    print("Test window end index:", len(test_scaled) - 1)
    print("Number of evaluated timesteps:", len(predicted_labels))

    for name, path in (
        ("Univariate baseline", UNIVARIATE_RESULTS),
        ("Experiment A", EXP_A_RESULTS),
        ("Experiment B", EXP_B_RESULTS),
        ("Experiment C", EXP_C_RESULTS),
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

    print("\n========== MULTIVARIATE D ANOMALY DETECTION RESULTS ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"FPR:       {fpr:.4f}")
    print(f"Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print("\nClassification Report:")
    print(
        classification_report(
            aligned_true_labels,
            predicted_labels,
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        )
    )

    # 5. Save numerical results
    np.savez(
        OUTPUT_DIR / "S-1_multivariate_d_anomaly_results.npz",
        actual=actual,
        predictions=predictions,
        errors=errors,
        val_errors=val_errors,
        threshold=threshold,
        predicted_labels=predicted_labels,
        true_labels=aligned_true_labels,
        time_index=time_axis,
    )

    metrics_df = pd.DataFrame([{
        "Channel": CHANNEL,
        "Features": str(SELECTED_FEATURES),
        "Threshold_Percentile": THRESHOLD_PERCENTILE,
        "Anomaly_Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "FPR": fpr,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Detected_Anomalies": int(predicted_labels.sum()),
        "True_Anomalies": int(aligned_true_labels.sum()),
        "Seed": SEED,
    }])
    metrics_df.to_csv(OUTPUT_DIR / "S-1_multivariate_d_metrics.csv", index=False)

    # 6. Numerical comparison against prior experiments
    comparison_rows = []
    for name, path in (
        ("Univariate baseline (Feature 0 only)", UNIVARIATE_RESULTS),
        ("Experiment A (multivariate 3-feature)", EXP_A_RESULTS),
        ("Experiment B (multivariate 8-feature)", EXP_B_RESULTS),
        ("Experiment C (multivariate 2-feature)", EXP_C_RESULTS),
    ):
        if not path.exists():
            continue
        ref = np.load(path)
        r_tn, r_fp, r_fn, r_tp = confusion_matrix(
            ref["true_labels"], ref["predicted_labels"], labels=[0, 1]
        ).ravel()
        comparison_rows.append({
            "Experiment": name,
            "Precision": float(precision_score(ref["true_labels"], ref["predicted_labels"], zero_division=0)),
            "Recall": float(recall_score(ref["true_labels"], ref["predicted_labels"], zero_division=0)),
            "F1_Score": float(f1_score(ref["true_labels"], ref["predicted_labels"], zero_division=0)),
            "FPR": float(r_fp / (r_fp + r_tn)) if (r_fp + r_tn) > 0 else 0.0,
        })

    comparison_rows.append({
        "Experiment": "Experiment D (multivariate 2-feature)",
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "FPR": fpr,
    })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(OUTPUT_DIR / "S-1_multivariate_d_comparison.csv", index=False)
    print("\n========== CROSS-EXPERIMENT COMPARISON ==========")
    print(comparison_df.to_string(index=False))

    # 7. Visualizations
    # Plot A: Actual vs predicted telemetry
    plt.figure(figsize=(15, 5))
    plt.plot(time_axis, actual, label="Actual Feature 0 (Normalized)", linewidth=0.8)
    plt.plot(time_axis, predictions, label="Predicted Feature 0", linewidth=0.8, alpha=0.85)
    plt.fill_between(
        time_axis,
        actual.min(),
        actual.max(),
        where=aligned_true_labels == 1,
        color="red",
        alpha=0.15,
        label="NASA Expert-labelled Anomaly",
    )
    plt.title("Multivariate LSTM (Features [0, 6]): Actual vs Predicted Feature 0")
    plt.xlabel("Original Test Time Index")
    plt.ylabel("Normalized Feature 0")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "S-1_multivariate_d_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Plot B: Prediction error distribution
    plt.figure(figsize=(12, 5))
    plt.hist(val_errors, bins=60, density=True, alpha=0.6, label="Validation Errors", color="#3182ce")
    plt.hist(errors, bins=80, density=True, alpha=0.5, label="Test Errors", color="#dd6b20")
    plt.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.4f})")
    plt.title("Multivariate LSTM (Features [0, 6]): Prediction Error Distribution (Validation vs Test)")
    plt.xlabel("Absolute Prediction Error")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "S-1_multivariate_d_error_distribution.png", dpi=150)
    plt.close()

    # Plot C: NASA-labelled vs detected anomalies (telemetry + error panels)
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    axes[0].plot(time_axis, actual, label="Actual Feature 0", linewidth=0.8)
    axes[0].fill_between(
        time_axis,
        actual.min(),
        actual.max(),
        where=aligned_true_labels == 1,
        color="orange",
        alpha=0.25,
        label="NASA Expert-labelled Anomaly",
    )
    det_idx = np.where(predicted_labels == 1)[0]
    axes[0].scatter(
        time_axis[det_idx],
        actual[det_idx],
        color="red",
        s=8,
        label="Multivariate LSTM Detected Anomaly",
    )
    axes[0].set_title("NASA SMAP S-1 Multivariate LSTM (Features [0, 6]): Expert-labelled vs Detected Anomalies")
    axes[0].set_ylabel("Normalized Feature 0")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(time_axis, errors, label="Absolute Prediction Error", linewidth=0.8, color="#2b6cb0")
    axes[1].axhline(threshold, color="red", linestyle="--", label=f"Frozen Threshold ({threshold:.4f})")
    axes[1].fill_between(
        time_axis,
        0,
        errors.max(),
        where=aligned_true_labels == 1,
        color="orange",
        alpha=0.2,
        label="NASA Expert-labelled Anomaly",
    )
    axes[1].set_xlabel("Original Test Time Index")
    axes[1].set_ylabel("Absolute Prediction Error")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "S-1_multivariate_d_anomaly_detection.png", dpi=150)
    plt.close(fig)

    print("\nMultivariate D detection outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
