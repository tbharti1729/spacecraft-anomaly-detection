
import numpy as np
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "raw" / "train"
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_FILE = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"

# Select first channel
channel = "S-1"

train_path = TRAIN_DIR / f"{channel}.npy"
test_path = TEST_DIR / f"{channel}.npy"

print("\n========== DATASET INSPECTION ==========")

# Load training and testing data
train_data = np.load(train_path, allow_pickle=True)
test_data = np.load(test_path, allow_pickle=True)

# Inspect training data
print("\n--- TRAINING DATA ---")
print("Shape:", train_data.shape)
print("Data type:", train_data.dtype)
print("First 5 rows:\n", train_data[:5])

# Inspect testing data
print("\n--- TESTING DATA ---")
print("Shape:", test_data.shape)
print("Data type:", test_data.dtype)
print("First 5 rows:\n", test_data[:5])

# Basic statistics
print("\n--- STATISTICS ---")
print("Training mean:", np.nanmean(train_data))
print("Training std:", np.nanstd(train_data))
print("Training min:", np.nanmin(train_data))
print("Training max:", np.nanmax(train_data))
print("Training NaN count:", np.isnan(train_data).sum())

# Inspect anomaly labels
print("\n--- ANOMALY LABELS ---")
labels = pd.read_csv(LABEL_FILE)

print("CSV columns:", labels.columns.tolist())
print("Total labelled channels:", len(labels))

channel_labels = labels[labels["chan_id"] == channel]
print("\nLabels for", channel, ":\n")
print(channel_labels.to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")
