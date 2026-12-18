
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "data/raw/train"
TEST_DIR = BASE_DIR / "data/raw/test"
LABEL_FILE = BASE_DIR / "data/raw/labeled_anomalies.csv"

CHANNEL = "S-1"

train = np.load(TRAIN_DIR / f"{CHANNEL}.npy")
test = np.load(TEST_DIR / f"{CHANNEL}.npy")

labels = pd.read_csv(LABEL_FILE)

row = labels[labels["chan_id"] == CHANNEL].iloc[0]

import ast
intervals = ast.literal_eval(row["anomaly_sequences"])

# Extract anomaly region
start, end = intervals[0]
anomaly = test[start:end + 1]

# Extract normal regions
normal = np.concatenate([
    test[:start],
    test[end + 1:]
], axis=0)

print("\n========== ANOMALY INVESTIGATION ==========")

print("Normal observations:", len(normal))
print("Anomaly observations:", len(anomaly))

results = []

for i in range(train.shape[1]):

    results.append({
        "Feature": i,
        "Train_Std": np.std(train[:, i]),
        "Normal_Mean": np.mean(normal[:, i]),
        "Anomaly_Mean": np.mean(anomaly[:, i]),
        "Normal_Std": np.std(normal[:, i]),
        "Anomaly_Std": np.std(anomaly[:, i]),
        "Normal_Nonzero_%": np.mean(normal[:, i] != 0) * 100,
        "Anomaly_Nonzero_%": np.mean(anomaly[:, i] != 0) * 100,
        "Anomaly_Min": np.min(anomaly[:, i]),
        "Anomaly_Max": np.max(anomaly[:, i])
    })

df = pd.DataFrame(results)

print("\n--- FEATURE-WISE ANOMALY COMPARISON ---")
print(df.round(4).to_string(index=False))

print("\n--- FEATURE 0 COMPARISON ---")
print(df.iloc[0].to_string())

# Save results
output = BASE_DIR / "outputs/results"
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "S-1_anomaly_feature_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
