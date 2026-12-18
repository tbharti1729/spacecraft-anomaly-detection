"""Data preparation for the Experiment A vs Experiment D reproducibility study.

Preparation is deterministic (chronological split, scaler fitted on the training
portion only) and therefore independent of the random seed. The arrays produced
here are verified byte-identical to the original Experiment A and Experiment D
processed data, so the seed sweep varies only the training initialisation and
batch ordering.
"""

from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "raw" / "train"
OUTPUT_ROOT = BASE_DIR / "data" / "processed" / "reproducibility"

CHANNEL = "S-1"
WINDOW_SIZE = 100
TRAIN_SPLIT_RATIO = 0.8

EXPERIMENTS = {
    "exp_a": {
        "label": "Experiment A (multivariate 3-feature)",
        "features": [0, 5, 6],
        "original_dir": BASE_DIR / "data" / "processed" / "multivariate",
        "original_scaler": BASE_DIR / "data" / "processed" / "multivariate" / "S-1_multivariate_scaler.npz",
    },
    "exp_d": {
        "label": "Experiment D (multivariate 2-feature)",
        "features": [0, 6],
        "original_dir": BASE_DIR / "data" / "processed" / "multivariate_d",
        "original_scaler": BASE_DIR / "data" / "processed" / "multivariate_d" / "S-1_multivariate_d_scaler.npz",
    },
}


def create_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, F) predicting Feature 0."""
    X = []
    y = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, 0:1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    raw_data = np.load(TRAIN_DIR / f"{CHANNEL}.npy").astype(np.float32)
    print("Original S-1 training shape:", raw_data.shape)
    print("Chronological split ratio:", TRAIN_SPLIT_RATIO)
    print("Window size:", WINDOW_SIZE)

    for key, spec in EXPERIMENTS.items():
        features = spec["features"]
        exp_dir = OUTPUT_ROOT / key
        exp_dir.mkdir(parents=True, exist_ok=True)

        data = raw_data[:, features]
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
            exp_dir / f"{CHANNEL}_scaler.npz",
            mean=mean,
            std=std,
            features=np.array(features, dtype=np.int64),
            split_index=np.array(split_index),
        )

        X_train, y_train = create_sequences(train_scaled, WINDOW_SIZE)
        X_val, y_val = create_sequences(val_scaled, WINDOW_SIZE)

        np.save(exp_dir / f"{CHANNEL}_X_train.npy", X_train)
        np.save(exp_dir / f"{CHANNEL}_y_train.npy", y_train)
        np.save(exp_dir / f"{CHANNEL}_X_val.npy", X_val)
        np.save(exp_dir / f"{CHANNEL}_y_val.npy", y_val)

        print(f"\n--- {spec['label']} | features {features} ---")
        print("Training mean:", mean)
        print("Training std:", std)
        print("Split index:", split_index)
        print("X_train:", X_train.shape, "y_train:", y_train.shape)
        print("X_val:", X_val.shape, "y_val:", y_val.shape)

        # Control check: preprocessing must match the original experiment exactly
        original_dir = spec["original_dir"]
        original_scaler = spec["original_scaler"]
        checks = {}
        if original_scaler.exists():
            orig = np.load(original_scaler)
            checks["scaler_mean"] = bool(np.array_equal(orig["mean"], mean))
            checks["scaler_std"] = bool(np.array_equal(orig["std"], std))
        for name in ("X_train", "y_train", "X_val", "y_val"):
            orig_path = original_dir / f"{CHANNEL}_{name}.npy"
            if orig_path.exists():
                checks[name] = bool(
                    np.array_equal(np.load(orig_path), {"X_train": X_train, "y_train": y_train,
                                                        "X_val": X_val, "y_val": y_val}[name])
                )
        for check_name, passed in checks.items():
            print(f"  identical to original preprocessing [{check_name}]: {passed}")
        if checks and not all(checks.values()):
            raise AssertionError(
                f"Preprocessing mismatch against original {key} preprocessing: {checks}"
            )

    print("\nReproducibility study processed data saved to:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
