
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
    confusion_matrix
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
BATCH_SIZE = 256

PERCENTILES = [95, 97, 98, 99, 99.5, 99.7, 99.9]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("NASA SMAP THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 50)

print("Device:", device)


# ==========================================
# 2. LOAD SCALER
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

# Feature 0 only
train_data = train_data[:, 0:1]
test_data = test_data[:, 0:1]

# Apply training normalization
train_scaled = (train_data - mean) / std
test_scaled = (test_data - mean) / std

print("\nTraining shape:", train_scaled.shape)
print("Testing shape:", test_scaled.shape)


# ==========================================
# 4. LOAD VALIDATION DATA
# ==========================================

X_val = np.load(
    PROCESSED_DIR / f"{CHANNEL}_X_val.npy"
).astype(np.float32)

y_val = np.load(
    PROCESSED_DIR / f"{CHANNEL}_y_val.npy"
).astype(np.float32)

print("Validation shape:", X_val.shape)


# ==========================================
# 5. CREATE TEST SEQUENCES
# ==========================================

def create_sequences(data, window_size):

    sequences = []

    for i in range(len(data) - window_size):

        sequences.append(
            data[i:i + window_size]
        )

    return np.asarray(sequences, dtype=np.float32)


X_test = create_sequences(
    test_scaled,
    WINDOW_SIZE
)

actual = test_scaled[WINDOW_SIZE:].flatten()

print("Test sequences:", X_test.shape)


# ==========================================
# 6. LOAD TRAINED MODEL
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

print("\nTrained model loaded successfully.")


# ==========================================
# 7. BATCH PREDICTION FUNCTION
# ==========================================

def predict(model, data):

    predictions = []

    with torch.no_grad():

        for i in range(0, len(data), BATCH_SIZE):

            batch = torch.tensor(
                data[i:i + BATCH_SIZE],
                dtype=torch.float32,
                device=device
            )

            output = model(batch)

            predictions.append(
                output.cpu().numpy().flatten()
            )

    return np.concatenate(predictions)


# ==========================================
# 8. VALIDATION ERROR CALCULATION
# ==========================================

print("\nCalculating validation errors...")

val_predictions = predict(model, X_val)

val_errors = np.abs(
    y_val.flatten() - val_predictions
)

print("Validation mean error:", val_errors.mean())
print("Validation maximum error:", val_errors.max())


# ==========================================
# 9. TEST ERROR CALCULATION
# ==========================================

print("\nCalculating test errors...")

test_predictions = predict(model, X_test)

test_errors = np.abs(
    actual - test_predictions
)


# ==========================================
# 10. LOAD NASA EXPERT LABELS
# ==========================================

labels_path = BASE_DIR / "data/raw/labeled_anomalies.csv"

labels_df = pd.read_csv(labels_path)

channel_row = labels_df[
    labels_df["chan_id"] == CHANNEL
]

if channel_row.empty:
    raise ValueError("NASA labels not found.")

intervals = ast.literal_eval(
    channel_row.iloc[0]["anomaly_sequences"]
)

true_labels = np.zeros(
    len(test_scaled),
    dtype=int
)

for start, end in intervals:

    true_labels[start:end + 1] = 1

aligned_true_labels = true_labels[WINDOW_SIZE:]

assert len(aligned_true_labels) == len(test_errors)


# ==========================================
# 11. THRESHOLD SENSITIVITY ANALYSIS
# ==========================================

results = []

print("\n========== THRESHOLD ANALYSIS ==========")

for percentile in PERCENTILES:

    # Threshold calculated ONLY from validation errors
    threshold = np.percentile(
        val_errors,
        percentile
    )

    predicted_labels = (
        test_errors > threshold
    ).astype(int)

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

    fpr = fp / (fp + tn) if (fp + tn) else 0

    results.append({

        "Percentile": percentile,
        "Threshold": threshold,
        "Detected_Anomalies": int(predicted_labels.sum()),

        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "False_Positive_Rate": fpr,

        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)

    })


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

print("\nRESULTS SORTED BY F1 SCORE\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 13. SAVE CSV
# ==========================================

csv_path = OUTPUT_DIR / "threshold_analysis.csv"

results_df.to_csv(
    csv_path,
    index=False
)

print("\nCSV saved:", csv_path)


# ==========================================
# 14. VISUALIZE METRICS
# ==========================================

plot_df = results_df.sort_values(
    by="Percentile"
)

plt.figure(figsize=(11, 6))

plt.plot(
    plot_df["Percentile"],
    plot_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    plot_df["Percentile"],
    plot_df["Recall"],
    marker="s",
    label="Recall"
)

plt.plot(
    plot_df["Percentile"],
    plot_df["F1_Score"],
    marker="^",
    label="F1 Score"
)

plt.xlabel("Threshold Percentile")
plt.ylabel("Metric Score")

plt.title(
    "S-1 LSTM Threshold Sensitivity Analysis"
)

plt.xticks(PERCENTILES)

plt.ylim(0, 1.05)

plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

graph_path = OUTPUT_DIR / "threshold_analysis.png"

plt.savefig(
    graph_path,
    dpi=150
)

plt.show()


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n========== ANALYSIS COMPLETED ==========")

print("Thresholds tested:", len(PERCENTILES))
print("Validation observations:", len(val_errors))
print("Test observations:", len(test_errors))

print("\nBest retrospective F1 result:")

best = results_df.iloc[0]

print("Percentile:", best["Percentile"])
print("Threshold:", round(best["Threshold"], 6))
print("Precision:", round(best["Precision"], 4))
print("Recall:", round(best["Recall"], 4))
print("F1:", round(best["F1_Score"], 4))

print("\nIMPORTANT:")
print("The threshold is calibrated using validation errors.")
print("F1 ranking uses expert-labelled test data retrospectively.")
print("Do not use this test ranking for threshold selection.")

print("\nFiles saved in outputs/")
