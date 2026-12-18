
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from model import LSTMForecaster

# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================
# 2. LOAD VALIDATION DATA
# ==========================================

X_val = np.load(DATA_DIR / "S-1_X_val.npy")
y_val = np.load(DATA_DIR / "S-1_y_val.npy")

scaler = np.load(DATA_DIR / "S-1_scaler.npz")

mean = float(scaler["mean"][0])
std = float(scaler["std"][0])

X_val = torch.tensor(
    X_val, dtype=torch.float32
).to(device)

y_val = torch.tensor(
    y_val, dtype=torch.float32
).to(device)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = LSTMForecaster(
    input_size=1,
    hidden_size=64,
    num_layers=1,
    output_size=1
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "lstm_s1_best.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

with torch.no_grad():
    predictions = model(X_val)

# Persistence baseline:
# Predict the next reading using the last input reading.

baseline_predictions = X_val[:, -1, :]

# ==========================================
# 5. CALCULATE ERRORS
# ==========================================

mse_lstm = torch.mean(
    (predictions - y_val) ** 2
).item()

mse_baseline = torch.mean(
    (baseline_predictions - y_val) ** 2
).item()

improvement = (
    (mse_baseline - mse_lstm) / mse_baseline
) * 100 if mse_baseline > 0 else 0

print("\n========== FORECAST EVALUATION ==========")

print(f"LSTM MSE: {mse_lstm:.6f}")
print(f"Persistence MSE: {mse_baseline:.6f}")

print(f"Improvement: {improvement:.2f}%")

if mse_lstm < mse_baseline:
    print("Result: LSTM outperforms persistence baseline.")
else:
    print("Result: LSTM does not outperform persistence baseline.")

# ==========================================
# 6. CONVERT TO NUMPY
# ==========================================

actual = y_val.cpu().numpy().flatten()
predicted = predictions.cpu().numpy().flatten()
baseline = baseline_predictions.cpu().numpy().flatten()

# Convert back to original telemetry scale
actual_original = actual * std + mean
predicted_original = predicted * std + mean
baseline_original = baseline * std + mean

# Absolute forecasting errors in normalized scale
errors = np.abs(actual - predicted)

# ==========================================
# 7. SAVE PREDICTIONS
# ==========================================

np.savez(
    OUTPUT_DIR / "S-1_validation_predictions.npz",
    actual=actual,
    predicted=predicted,
    baseline=baseline,
    absolute_errors=errors
)

# ==========================================
# 8. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(14, 5))

limit = min(300, len(actual))

plt.plot(
    actual_original[:limit],
    label="Actual Telemetry",
    linewidth=1
)

plt.plot(
    predicted_original[:limit],
    label="LSTM Prediction",
    linewidth=1
)

plt.title("S-1 Validation: Actual vs Predicted")
plt.xlabel("Validation Sequence")
plt.ylabel("Sensor Reading")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "S-1_actual_vs_predicted.png",
    dpi=150
)

# ==========================================
# 9. PREDICTION ERROR DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(
    errors,
    bins=50,
    edgecolor="black"
)

plt.title("LSTM Validation Prediction Error Distribution")
plt.xlabel("Absolute Prediction Error (Normalized)")
plt.ylabel("Frequency")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "S-1_validation_error_distribution.png",
    dpi=150
)

plt.show()

print("\nPlots saved successfully.")
print("\nEvaluation completed.")
