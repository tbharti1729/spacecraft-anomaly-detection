"""Cross-channel evaluation: data preparation for one channel.

Mirrors the verified Experiment D methodology (features [0, 6] predicting
Feature 0, window 100, chronological 80/20 split, scaler fitted on the
training portion only) for the channel given on the command line.

Every data-integrity precondition is checked before anything is written. If a
check fails the channel is stopped with the exact reason and a non-zero exit
code; no silent fallback and no methodology change is performed.

Usage:
    python cross_channel_prepare_data.py --channel P-1
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "raw" / "train"
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"
OUTPUT_ROOT = BASE_DIR / "data" / "processed" / "cross_channel"

SELECTED_FEATURES = [0, 6]
TARGET_FEATURE = 0
WINDOW_SIZE = 100
TRAIN_SPLIT_RATIO = 0.8
SEED = 42

# Preconditions (same thresholds used in the cross-channel feasibility audit)
MIN_TRAIN_ROWS = 1000
MIN_TRAIN_SEQUENCES = 500
MIN_EVALUABLE_ANOMALY_POINTS = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True)
    return parser.parse_args()


def create_sequences(data, window_size):
    """Create sliding windows of shape (N, window_size, 2) predicting Feature 0."""
    X = []
    y = []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, 0:1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def check_integrity(channel):
    """Return (checks, intervals, train_data, test_data). Raises ValueError on failure."""
    checks = []
    problems = []

    def require(condition, message):
        checks.append({"check": message, "passed": bool(condition)})
        if not condition:
            problems.append(message)

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"
    require(train_path.exists(), f"train file exists ({train_path.name})")
    require(test_path.exists(), f"test file exists ({test_path.name})")
    if problems:
        raise ValueError("; ".join(problems))

    train_data = np.load(train_path).astype(np.float32)
    test_data = np.load(test_path).astype(np.float32)

    require(
        train_data.shape[1] > max(SELECTED_FEATURES),
        f"channel has at least {max(SELECTED_FEATURES)+1} features (has {train_data.shape[1]})",
    )
    require(
        test_data.shape[1] == train_data.shape[1],
        f"train/test feature counts match ({train_data.shape[1]} vs {test_data.shape[1]})",
    )
    require(
        np.isfinite(train_data).all() and np.isfinite(test_data).all(),
        "no NaN/Inf values in train or test data",
    )

    # Expert labels: exactly one metadata row per channel
    labels_df = pd.read_csv(LABEL_PATH)
    rows = labels_df[labels_df["chan_id"] == channel]
    require(len(rows) >= 1, "expert labels present in labeled_anomalies.csv")
    if len(rows) == 0:
        raise ValueError("; ".join(problems))
    require(
        len(rows) == 1,
        f"exactly one expert-label row (found {len(rows)}; duplicated label rows are ambiguous)",
    )

    row = rows.iloc[0]
    intervals = ast.literal_eval(row["anomaly_sequences"])
    num_values = int(row["num_values"])

    require(
        num_values == test_data.shape[0],
        f"label num_values matches test length ({num_values} vs {test_data.shape[0]})",
    )
    require(len(intervals) >= 1, "at least one expert anomaly interval")
    require(
        all(0 <= int(s) and int(e) < test_data.shape[0] for s, e in intervals),
        "all expert anomaly intervals lie inside the test array bounds",
    )
    require(
        all(int(e) >= int(s) for s, e in intervals),
        "all expert anomaly intervals have start <= end",
    )

    evaluable = 0
    for start, end in intervals:
        overlap = min(int(end), test_data.shape[0] - 1) - max(int(start), WINDOW_SIZE) + 1
        evaluable += max(overlap, 0)
    require(
        evaluable >= MIN_EVALUABLE_ANOMALY_POINTS,
        f"at least {MIN_EVALUABLE_ANOMALY_POINTS} anomaly points evaluable after the "
        f"{WINDOW_SIZE}-step window (have {evaluable})",
    )

    train_rows = train_data.shape[0]
    train_sequences = int(train_rows * TRAIN_SPLIT_RATIO) - WINDOW_SIZE
    require(
        train_rows >= MIN_TRAIN_ROWS,
        f"at least {MIN_TRAIN_ROWS} normal training observations (have {train_rows})",
    )
    require(
        train_sequences >= MIN_TRAIN_SEQUENCES,
        f"at least {MIN_TRAIN_SEQUENCES} training sequences after the split (have {train_sequences})",
    )

    # Target and second input must both carry usable variation
    for feature in (TARGET_FEATURE, 6):
        column = train_data[:, feature]
        std = float(np.std(column))
        require(
            std > 0,
            f"Feature {feature} has non-zero training standard deviation ({std:.6f})",
        )

    if problems:
        raise ValueError("; ".join(problems))

    checks.append({
        "check": "evaluable anomaly points after context window",
        "passed": True,
        "detail": evaluable,
    })
    return checks, intervals, train_data, test_data


def main():
    args = parse_args()
    channel = args.channel
    output_dir = OUTPUT_ROOT / channel
    manifest_path = output_dir / "integrity_manifest.json"

    print(f"========== CROSS-CHANNEL PREPARE | {channel} ==========")

    try:
        checks, intervals, train_data, test_data = check_integrity(channel)
    except ValueError as exc:
        reason = str(exc)
        print(f"DATA INTEGRITY FAILURE for {channel}: {reason}")
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({
            "channel": channel,
            "status": "STOPPED",
            "reason": reason,
        }, indent=2), encoding="utf-8")
        print(f"Channel {channel} STOPPED. Reason recorded in {manifest_path}")
        sys.exit(2)

    for check in checks:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['check']}")

    np.random.seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Train shape:", train_data.shape, "Test shape:", test_data.shape)
    print("Expert anomaly intervals:", intervals)

    data = train_data[:, SELECTED_FEATURES]
    split_index = int(len(data) * TRAIN_SPLIT_RATIO)
    train_data_split = data[:split_index]
    val_data = data[split_index:]

    # Fit normalization parameters on training split only
    mean = train_data_split.mean(axis=0)
    std = train_data_split.std(axis=0)
    std = np.where(std == 0, 1.0, std)

    train_scaled = (train_data_split - mean) / std
    val_scaled = (val_data - mean) / std

    np.savez(
        output_dir / f"{channel}_scaler.npz",
        mean=mean,
        std=std,
        features=np.array(SELECTED_FEATURES, dtype=np.int64),
        split_index=np.array(split_index),
    )

    X_train, y_train = create_sequences(train_scaled, WINDOW_SIZE)
    X_val, y_val = create_sequences(val_scaled, WINDOW_SIZE)

    np.save(output_dir / f"{channel}_X_train.npy", X_train)
    np.save(output_dir / f"{channel}_y_train.npy", y_train)
    np.save(output_dir / f"{channel}_X_val.npy", X_val)
    np.save(output_dir / f"{channel}_y_val.npy", y_val)

    print("Training mean:", mean)
    print("Training std:", std)
    print("Split index:", split_index)
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:", X_val.shape, "y_val:", y_val.shape)

    manifest_path.write_text(json.dumps({
        "channel": channel,
        "status": "OK",
        "features": SELECTED_FEATURES,
        "target_feature": TARGET_FEATURE,
        "window_size": WINDOW_SIZE,
        "train_split_ratio": TRAIN_SPLIT_RATIO,
        "split_index": int(split_index),
        "train_shape": list(train_data.shape),
        "test_shape": list(test_data.shape),
        "anomaly_intervals": [[int(s), int(e)] for s, e in intervals],
        "train_sequences": int(X_train.shape[0]),
        "val_sequences": int(X_val.shape[0]),
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
        "checks": checks,
    }, indent=2), encoding="utf-8")

    print("Saved cross-channel processed data to:", output_dir)
    print("Integrity manifest:", manifest_path)


if __name__ == "__main__":
    main()
