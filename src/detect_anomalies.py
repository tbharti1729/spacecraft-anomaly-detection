
import ast
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from model import LSTMForecaster


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "data/raw/train"
TEST_DIR = BASE_DIR / "data/raw/test"
PROCESSED_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "S-1"
WINDOW_SIZE = 100
THRESHOLD_PERCENTILE = 99.5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================
# 2. LOAD NORMALIZATION PARAMETERS
# ==========================================

scaler = np.load(
    PROCESSED_DIR / f"{CHANNEL}_scaler.npz"
)

mean = scaler["mean"]
std = scaler["std"]


# ==========================================
# 3. LOAD DATA
# ==========================================

train_data = np.load(
    TRAIN_DIR / f"{CHANNEL}.npy"
).astype(np.float32)

test_data = np.load(
    TEST_DIR / f"{CHANNEL}.npy"
).astype(np.float32)

# Initial experiment uses Feature 0
train_data = train_data[:, 0:1]
test_data = test_data[:, 0:1]

# Apply training normalization
train_scaled = (train_data - mean) / std
test_scaled = (test_data - mean) / std

print("\nTraining shape:", train_scaled.shape)
print("Testing shape:", test_scaled.shape)


# ==========================================
# 4. CREATE SEQUENCES
# ==========================================

def create_sequences(data, window_size):

    X = []

    for i in range(len(data) - window_size):

        X.append(
            data[i:i + window_size]
        )

    return np.asarray(X, dtype=np.float32)


X_test = create_sequences(
    test_scaled,
    WINDOW_SIZE
)

X_val = np.load(
    PROCESSED_DIR / f"{CHANNEL}_X_val.npy"
).astype(np.float32)

y_val = np.load(
    PROCESSED_DIR / f"{CHANNEL}_y_val.npy"
).astype(np.float32)

print("\nTest sequences:", X_test.shape)


# ==========================================
# 5. LOAD TRAINED MODEL
# ==========================================

model = LSTMForecaster(
    input_size=1,
    hidden_size=64,
    num_layers=1,
    output_size=1
).to(device)

checkpoint = torch.load(
    MODEL_DIR / "lstm_s1_best.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("\nTrained LSTM loaded successfully.")


# ==========================================
# 6. CALIBRATE THRESHOLD ON VALIDATION
# ==========================================

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
).to(device)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
).to(device)

with torch.no_grad():

    val_predictions = model(X_val_tensor)

    val_errors = torch.abs(
        val_predictions - y_val_tensor
    ).cpu().numpy().flatten()

threshold = np.percentile(
    val_errors,
    THRESHOLD_PERCENTILE
)

print("\n========== THRESHOLD CALIBRATION ==========")

print("Threshold percentile:", THRESHOLD_PERCENTILE)
print("Anomaly threshold:", round(float(threshold), 6))

print("Validation mean error:", round(float(val_errors.mean()), 6))
print("Validation maximum error:", round(float(val_errors.max()), 6))


# ==========================================
# 7. GENERATE TEST PREDICTIONS
# ==========================================

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
).to(device)

predictions = []

BATCH_SIZE = 256

with torch.no_grad():

    for i in range(0, len(X_test_tensor), BATCH_SIZE):

        batch = X_test_tensor[i:i + BATCH_SIZE]

        output = model(batch)

        predictions.append(
            output.cpu().numpy()
        )

predictions = np.concatenate(predictions).flatten()

actual = test_scaled[WINDOW_SIZE:].flatten()

# Absolute prediction error
errors = np.abs(actual - predictions)

# 0 = Normal, 1 = Anomaly
predicted_labels = (
    errors > threshold
).astype(int)

print("\nTest predictions:", len(predictions))
print("Detected anomalies:", predicted_labels.sum())


# ==========================================
# 8. LOAD NASA EXPERT LABELS
# ==========================================

labels_path = BASE_DIR / "data/raw/labeled_anomalies.csv"

labels_df = pd.read_csv(labels_path)

channel_row = labels_df[
    labels_df["chan_id"] == CHANNEL
]

if channel_row.empty:
    raise ValueError("NASA expert labels not found for S-1")

intervals = ast.literal_eval(
    channel_row.iloc[0]["anomaly_sequences"]
)

# Construct labels for the original test timeline
true_labels = np.zeros(
    len(test_scaled),
    dtype=int
)

for start, end in intervals:

    # NASA interval endpoints are treated as inclusive
    true_labels[start:end + 1] = 1

# Align expert labels with the predictions
aligned_true_labels = true_labels[WINDOW_SIZE:]

assert len(aligned_true_labels) == len(predicted_labels)

print("\nNASA anomaly intervals:", intervals)
print("Expert-labelled anomaly observations:", aligned_true_labels.sum())


# ==========================================
# 9. EVALUATION
# ==========================================

precision = precision_score(
    aligned_true_labels,
    predicted_labels,
    zero_division=0
)

recall = recall_score(
    aligned_true_labels,
    predicted_labels,
    zero_division=0
)

f1 = f1_score(
    aligned_true_labels,
    predicted_labels,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    aligned_true_labels,
    predicted_labels,
    labels=[0, 1]
).ravel()

false_positive_rate = (
    fp / (fp + tn)
) if (fp + tn) else 0

print("\n========== ANOMALY DETECTION RESULTS ==========")

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"False Positive Rate: {false_positive_rate:.4f}")

print("\nConfusion Matrix:")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nClassification Report:")
print(
    classification_report(
        aligned_true_labels,
        predicted_labels,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )
)


# ==========================================
# 10. SAVE RESULTS
# ==========================================

np.savez(
    OUTPUT_DIR / "S-1_anomaly_results.npz",
    actual=actual,
    predictions=predictions,
    errors=errors,
    threshold=threshold,
    predicted_labels=predicted_labels,
    true_labels=aligned_true_labels
)

# ==========================================
# 11. TELEMETRY ANOMALY VISUALIZATION
# ==========================================

time_axis = np.arange(
    WINDOW_SIZE,
    len(test_scaled)
)

plt.figure(figsize=(15, 6))

plt.plot(
    time_axis,
    actual,
    label="Actual Telemetry",
    linewidth=0.8
)

plt.fill_between(
    time_axis,
    actual.min(),
    actual.max(),
    where=aligned_true_labels == 1,
    alpha=0.15,
    label="NASA Expert-labelled Anomaly"
)

detected_indices = np.where(
    predicted_labels == 1
)[0]

plt.scatter(
    time_axis[detected_indices],
    actual[detected_indices],
    color="red",
    s=8,
    label="LSTM Detected Anomaly"
)

plt.title("NASA SMAP S-1: Anomaly Detection")
plt.xlabel("Original Test Time Index")
plt.ylabel("Normalized Sensor Reading")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "S-1_anomaly_detection.png",
    dpi=150
)


# ==========================================
# 12. PREDICTION ERROR VISUALIZATION
# ==========================================

plt.figure(figsize=(15, 5))

plt.plot(
    time_axis,
    errors,
    label="Prediction Error",
    linewidth=0.8
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label=f"Threshold ({threshold:.3f})"
)

plt.fill_between(
    time_axis,
    0,
    errors.max(),
    where=aligned_true_labels == 1,
    alpha=0.15,
    label="NASA Expert-labelled Anomaly"
)

plt.title("S-1 LSTM Prediction Error and Anomaly Threshold")
plt.xlabel("Original Test Time Index")
plt.ylabel("Absolute Prediction Error")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "S-1_prediction_errors.png",
    dpi=150
)

plt.show()

print("\nResults saved in outputs/")
print("ANOMALY DETECTION COMPLETED.")
