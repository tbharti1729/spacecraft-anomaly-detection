
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data/raw/train"
TEST_DIR = BASE_DIR / "data/raw/test"
LABEL_FILE = BASE_DIR / "data/raw/labeled_anomalies.csv"
OUTPUT_DIR = BASE_DIR / "outputs/plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "S-1"

# Load data
train = np.load(TRAIN_DIR / f"{CHANNEL}.npy")
test = np.load(TEST_DIR / f"{CHANNEL}.npy")

# Load labels
labels = pd.read_csv(LABEL_FILE)
channel_label = labels[labels["chan_id"] == CHANNEL].iloc[0]

anomaly_sequences = ast.literal_eval(
    channel_label["anomaly_sequences"]
)

print("\n========== FEATURE ANALYSIS ==========")

print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# Analyze each feature
feature_stats = []

for i in range(train.shape[1]):

    x_train = train[:, i]
    x_test = test[:, i]

    feature_stats.append({
        "Feature": i,
        "Train_Mean": np.mean(x_train),
        "Train_Std": np.std(x_train),
        "Train_Min": np.min(x_train),
        "Train_Max": np.max(x_train),
        "Train_Zero_%": np.mean(x_train == 0) * 100,
        "Train_Unique": np.unique(x_train).size,
        "Test_Mean": np.mean(x_test),
        "Test_Std": np.std(x_test),
        "Test_Zero_%": np.mean(x_test == 0) * 100,
        "Test_NaN": np.isnan(x_test).sum()
    })

stats = pd.DataFrame(feature_stats)

print("\n--- FEATURE STATISTICS ---")
print(stats.round(4).to_string(index=False))

# Identify constant features using training data
constant_features = stats[
    stats["Train_Std"] == 0
]["Feature"].tolist()

print("\nConstant features:", constant_features)

# Anomaly interval
print("\nAnomaly intervals:", anomaly_sequences)

# Plot feature 0
fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(test[:, 0], linewidth=0.8, label="Feature 0")

for start, end in anomaly_sequences:
    ax.axvspan(
        start, end,
        color="red",
        alpha=0.2,
        label="Expert-labelled anomaly"
    )

ax.set_title(f"{CHANNEL} - Feature 0 Test Telemetry")
ax.set_xlabel("Time index")
ax.set_ylabel("Normalized value")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"{CHANNEL}_feature0.png", dpi=150)


# Plot percentage of zero values
fig, ax = plt.subplots(figsize=(14, 5))

ax.bar(
    stats["Feature"],
    stats["Train_Zero_%"]
)

ax.set_title(f"{CHANNEL} - Zero Value Percentage per Feature")
ax.set_xlabel("Feature index")
ax.set_ylabel("Zero values (%)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"{CHANNEL}_zero_percentage.png", dpi=150)

plt.show()

print("\nPlots saved in:", OUTPUT_DIR)
print("\n========== ANALYSIS COMPLETE ==========")
