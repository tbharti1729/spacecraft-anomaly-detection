"""Data preparation for Experiment B: Multivariate LSTM on S-1 features [0, 1, 3, 5, 6, 17, 19, 21]."""

from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "raw" / "train"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "multivariate_b"

CHANNEL = "S-1"
SELECTED_FEATURES = [0, 1, 3, 5, 6, 17, 19, 21]
TARGET_FEATURE = 0
WINDOW_SIZE = 100
TRAIN_SPLIT_RATIO = 0.8


def create_multivariate_b_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, 8) predicting Feature 0."""
    X = []
    y = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, 0:1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_data = np.load(TRAIN_DIR / f"{CHANNEL}.npy").astype(np.float32)
    print("Original S-1 training shape:", raw_data.shape)

    data = raw_data[:, SELECTED_FEATURES]
    print(f"Selected features {SELECTED_FEATURES} shape:", data.shape)

    split_index = int(len(data) * TRAIN_SPLIT_RATIO)
    train_data = data[:split_index]
    val_data = data[split_index:]

    # Fit normalization parameters on training split only
    mean = train_data.mean(axis=0)
    std = train_data.std(axis=0)
    std = np.where(std == 0, 1.0, std)

    train_scaled = (train_data - mean) / std
    val_scaled = (val_data - mean) / std

    np.savez(
        OUTPUT_DIR / f"{CHANNEL}_multivariate_b_scaler.npz",
        mean=mean,
        std=std,
        features=np.array(SELECTED_FEATURES, dtype=np.int64),
        split_index=np.array(split_index),
    )

    X_train, y_train = create_multivariate_b_sequences(train_scaled, WINDOW_SIZE)
    X_val, y_val = create_multivariate_b_sequences(val_scaled, WINDOW_SIZE)

    np.save(OUTPUT_DIR / f"{CHANNEL}_X_train.npy", X_train)
    np.save(OUTPUT_DIR / f"{CHANNEL}_y_train.npy", y_train)
    np.save(OUTPUT_DIR / f"{CHANNEL}_X_val.npy", X_val)
    np.save(OUTPUT_DIR / f"{CHANNEL}_y_val.npy", y_val)

    print("Training mean:", mean)
    print("Training std:", std)
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:", X_val.shape, "y_val:", y_val.shape)
    print("Saved multivariate_b processed data to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
