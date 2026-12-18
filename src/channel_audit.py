"""Cross-channel feasibility audit for the NASA SMAP/MSL dataset.

Read-only audit: inspects every available train/test channel file, cross-checks
the NASA expert labels, and records the data-quality and anomaly-coverage
properties needed to decide whether the current methodology (Experiment D:
features [0, 6] predicting Feature 0) can be transferred to another channel.

No models are trained and no existing file is modified.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "raw" / "train"
TEST_DIR = BASE_DIR / "data" / "raw" / "test"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "channel_audit"

CHANNEL = "S-1"  # reference channel of the current best model

# Methodology constants inherited from the current best model (Experiment D)
WINDOW_SIZE = 100
TRAIN_SPLIT_RATIO = 0.8
TARGET_FEATURES = [0, 6]

# Audit thresholds (documented so the recommendation is reproducible)
MIN_TRAIN_LENGTH = 1000          # normal training observations available
MIN_TRAIN_SEQUENCES = 500        # training windows after the 80/20 split
MIN_ANOMALY_POINTS = 100         # expert-labelled anomaly points inside the evaluated range
MIN_ANOMALY_INTERVALS = 1
MIN_ANOMALY_RESPONSE_RATIO = 2.0 # target deviation during anomaly vs normal (sigma units)
CONTINUITY_UNIQUE_VALUES = 3     # a feature is "continuous" if it has more unique values

# Stricter screening used to rank candidates (applied on top of feasibility).
# The reference channel S-1 is the calibration point for these cut-offs.
MIN_TARGET_STD = 0.10            # S-1 Feature 0 training std = 0.451
MIN_TARGET_UNIQUE_VALUES = 30    # S-1 Feature 0 has 1089 distinct training values
MAX_NORMAL_DRIFT = 1.0           # S-1 normal-test |z| = 0.78 (train/test distribution shift)
MAX_ANOMALY_FRACTION = 0.40      # keep enough normal test data for a meaningful FPR estimate
PREFERRED_SPACECRAFT = "SMAP"    # same telemetry family as the reference channel S-1


def parse_class_list(value):
    """Parse the `class` column, whose entries are unquoted (e.g. '[point, contextual]')."""
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text.strip():
        return []
    return [item.strip().strip("'\"") for item in text.split(",") if item.strip()]


def load_labels():
    """Load expert labels, merging duplicated channel rows."""
    labels_df = pd.read_csv(LABEL_PATH)
    merged = []
    for channel, group in labels_df.groupby("chan_id", sort=False):
        intervals = []
        classes = []
        for _, row in group.iterrows():
            intervals.extend(ast.literal_eval(row["anomaly_sequences"]))
            classes.extend(parse_class_list(row["class"]))
        merged.append({
            "chan_id": channel,
            "spacecraft": group.iloc[0]["spacecraft"],
            "intervals": intervals,
            "classes": classes,
            "num_values_csv": int(group.iloc[0]["num_values"]),
            "label_rows": len(group),
        })
    return labels_df, pd.DataFrame(merged)


def feature_profile(data):
    """Data-quality profile for the feature matrix of one channel."""
    n_rows, n_features = data.shape
    finite = np.isfinite(data)
    n_nonfinite = int((~finite).sum())
    n_nan = int(np.isnan(data).sum())
    n_inf = int(np.isinf(data).sum())

    with np.errstate(invalid="ignore"):
        std = np.nanstd(np.where(finite, data, np.nan), axis=0)
        mean = np.nanmean(np.where(finite, data, np.nan), axis=0)
        vmin = np.nanmin(np.where(finite, data, np.nan), axis=0)
        vmax = np.nanmax(np.where(finite, data, np.nan), axis=0)

    n_unique = np.array([
        len(np.unique(data[finite[:, f], f])) if finite[:, f].any() else 0
        for f in range(n_features)
    ])

    constant_features = int(np.sum((std == 0) | (n_unique <= 1)))
    # Near-constant: effectively binary/discrete (few unique values) or negligible spread
    near_constant_features = int(np.sum(
        (n_unique > 1) & (n_unique < CONTINUITY_UNIQUE_VALUES)
    ))
    binary_features = int(np.sum(n_unique == 2))
    zero_variance_features = int(np.sum(std == 0))

    return {
        "n_rows": n_rows,
        "n_features": n_features,
        "n_nonfinite": n_nonfinite,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "constant_features": constant_features,
        "near_constant_features": near_constant_features,
        "binary_features": binary_features,
        "zero_variance_features": zero_variance_features,
        "n_unique_all_features": n_unique,
        "std_all": std,
        "mean_all": mean,
        "min_all": vmin,
        "max_all": vmax,
    }


def feature_detail(data, index):
    """Per-feature detail for a specific column index."""
    if index is None or index >= data.shape[1]:
        return {
            "exists": False,
            "n_unique": 0,
            "std": np.nan,
            "mean": np.nan,
            "min": np.nan,
            "max": np.nan,
            "nonzero_fraction": np.nan,
            "continuous": False,
        }
    column = data[:, index].astype(np.float64)
    finite = column[np.isfinite(column)]
    n_unique = len(np.unique(finite))
    std = float(np.std(finite)) if finite.size else np.nan
    return {
        "exists": True,
        "n_unique": n_unique,
        "std": std,
        "mean": float(np.mean(finite)) if finite.size else np.nan,
        "min": float(np.min(finite)) if finite.size else np.nan,
        "max": float(np.max(finite)) if finite.size else np.nan,
        "nonzero_fraction": float(np.mean(finite != 0)) if finite.size else np.nan,
        "continuous": bool(n_unique > CONTINUITY_UNIQUE_VALUES),
    }


def anomaly_response(train_data, test_data, intervals, feature_index=0):
    """Standardised deviation of a feature inside vs outside the anomaly intervals.

    A Feature-0 next-step forecaster can only react if the target actually
    moves during the expert-labelled anomaly. Statistics are computed from the
    raw (unnormalised) test series using training-split mean/std only.
    """
    if train_data is None or test_data is None or not intervals:
        return {
            "anom_z_mean": np.nan,
            "anom_z_max": np.nan,
            "normal_z_absmean": np.nan,
            "anom_response_ratio": np.nan,
            "f0_quantisation": np.nan,
        }

    train_col = train_data[:, feature_index].astype(np.float64)
    test_col = test_data[:, feature_index].astype(np.float64)
    mu = float(np.mean(train_col))
    sd = float(np.std(train_col))
    if not np.isfinite(sd) or sd <= 0:
        return {
            "anom_z_mean": np.nan,
            "anom_z_max": np.nan,
            "normal_z_absmean": np.nan,
            "anom_response_ratio": np.nan,
            "f0_quantisation": np.nan,
        }

    z = (test_col - mu) / sd
    anomaly_mask = np.zeros(len(test_col), dtype=bool)
    for start, end in intervals:
        lo = max(int(start), 0)
        hi = min(int(end), len(test_col) - 1)
        if hi >= lo:
            anomaly_mask[lo : hi + 1] = True

    if not anomaly_mask.any():
        return {
            "anom_z_mean": np.nan,
            "anom_z_max": np.nan,
            "normal_z_absmean": np.nan,
            "anom_response_ratio": np.nan,
            "f0_quantisation": np.nan,
        }

    normal_mask = ~anomaly_mask
    anom_z_mean = float(np.mean(z[anomaly_mask]))
    anom_z_max = float(np.max(np.abs(z[anomaly_mask])))
    normal_z_absmean = float(np.mean(np.abs(z[normal_mask])))
    ratio = anom_z_max / normal_z_absmean if normal_z_absmean > 0 else np.nan

    train_unique = len(np.unique(train_col))
    quantisation = train_unique / len(train_col)

    return {
        "anom_z_mean": anom_z_mean,
        "anom_z_max": anom_z_max,
        "normal_z_absmean": normal_z_absmean,
        "anom_response_ratio": ratio,
        "f0_quantisation": quantisation,
    }


def interval_stats(intervals, test_length, window_size):
    """Anomaly interval lengths and their coverage of the evaluated range."""
    if not intervals:
        return {
            "n_intervals": 0,
            "interval_lengths": "",
            "total_anomaly_points": 0,
            "evaluable_anomaly_points": 0,
            "intervals_fully_evaluable": 0,
            "intervals_partially_truncated": 0,
            "max_interval_length": 0,
            "min_interval_length": 0,
            "median_interval_length": 0,
            "first_anomaly_start": -1,
            "last_anomaly_end": -1,
            "fraction_of_test_evaluable": 0.0,
            "intervals_within_test_bounds": False,
        }

    lengths = [int(end) - int(start) + 1 for start, end in intervals]
    evaluable = 0
    fully = 0
    truncated = 0
    for start, end in intervals:
        overlap = min(int(end), test_length - 1) - max(int(start), window_size) + 1
        if overlap > 0:
            evaluable += overlap
            if int(start) >= window_size:
                fully += 1
            else:
                truncated += 1

    total = int(sum(lengths))
    return {
        "n_intervals": len(intervals),
        "interval_lengths": ";".join(str(x) for x in lengths),
        "total_anomaly_points": total,
        "evaluable_anomaly_points": evaluable,
        "intervals_fully_evaluable": fully,
        "intervals_partially_truncated": truncated,
        "max_interval_length": int(max(lengths)),
        "min_interval_length": int(min(lengths)),
        "median_interval_length": float(np.median(lengths)),
        "first_anomaly_start": int(min(start for start, _ in intervals)),
        "last_anomaly_end": int(max(end for _, end in intervals)),
        "fraction_of_test_evaluable": round(evaluable / test_length, 4) if test_length else 0.0,
        "intervals_within_test_bounds": all(
            0 <= int(start) and int(end) < test_length for start, end in intervals
        ) if test_length else False,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_files = sorted(p.stem for p in TRAIN_DIR.glob("*.npy"))
    test_files = sorted(p.stem for p in TEST_DIR.glob("*.npy"))
    labels_raw, labels = load_labels()

    print("========== CHANNEL INVENTORY ==========")
    print("Train channel files:", len(train_files))
    print("Test channel files:", len(test_files))
    print("Label rows in labeled_anomalies.csv:", len(labels_raw))
    print("Distinct labelled channels:", len(labels))
    print("Channels with duplicate label rows:",
          labels.loc[labels["label_rows"] > 1, "chan_id"].tolist())
    print("Train files without test counterpart:",
          sorted(set(train_files) - set(test_files)))
    print("Test files without train counterpart:",
          sorted(set(test_files) - set(train_files)))
    print("Labelled channels with no data files:",
          sorted(set(labels["chan_id"]) - set(train_files) - set(test_files)))

    labels_by_channel = {row["chan_id"]: row.to_dict() for _, row in labels.iterrows()}
    rows = []
    content_hashes = {}

    for channel in sorted(set(train_files) | set(test_files)):
        train_path = TRAIN_DIR / f"{channel}.npy"
        test_path = TEST_DIR / f"{channel}.npy"

        has_train = train_path.exists()
        has_test = test_path.exists()
        label_info = labels_by_channel.get(channel)

        record = {
            "channel": channel,
            "has_train_file": has_train,
            "has_test_file": has_test,
            "has_expert_labels": label_info is not None,
            "spacecraft": label_info["spacecraft"] if label_info else "",
            "label_rows": int(label_info["label_rows"]) if label_info else 0,
        }

        train_data = test_data = None
        if has_train:
            train_data = np.load(train_path).astype(np.float64)
            record["train_rows"] = train_data.shape[0]
            record["train_features"] = train_data.shape[1]
        else:
            record["train_rows"] = 0
            record["train_features"] = 0

        if has_test:
            test_data = np.load(test_path).astype(np.float64)
            record["test_rows"] = test_data.shape[0]
            record["test_features"] = test_data.shape[1]
            record["test_sha1"] = hashlib.sha1(
                np.load(test_path).tobytes()
            ).hexdigest()[:12]
            content_hashes.setdefault(record["test_sha1"], []).append(channel)
        else:
            record["test_rows"] = 0
            record["test_features"] = 0
            record["test_sha1"] = ""

        if train_data is not None:
            profile = feature_profile(train_data)
            record.update({
                "train_nonfinite_values": profile["n_nonfinite"],
                "train_nan_values": profile["n_nan"],
                "train_inf_values": profile["n_inf"],
                "train_constant_features": profile["constant_features"],
                "train_near_constant_features": profile["near_constant_features"],
                "train_binary_features": profile["binary_features"],
                "train_zero_variance_features": profile["zero_variance_features"],
            })
        else:
            for key in ("train_nonfinite_values", "train_nan_values", "train_inf_values",
                        "train_constant_features", "train_near_constant_features",
                        "train_binary_features", "train_zero_variance_features"):
                record[key] = None

        if test_data is not None:
            profile = feature_profile(test_data)
            record.update({
                "test_nonfinite_values": profile["n_nonfinite"],
                "test_nan_values": profile["n_nan"],
                "test_inf_values": profile["n_inf"],
                "test_constant_features": profile["constant_features"],
                "test_near_constant_features": profile["near_constant_features"],
                "test_binary_features": profile["binary_features"],
                "test_zero_variance_features": profile["zero_variance_features"],
            })
        else:
            for key in ("test_nonfinite_values", "test_nan_values", "test_inf_values",
                        "test_constant_features", "test_near_constant_features",
                        "test_binary_features", "test_zero_variance_features"):
                record[key] = None

        # Feature 0 (target) and Feature 6 (second input of the current best model)
        for label, index in (("f0", 0), ("f6", 6)):
            train_detail = feature_detail(train_data, index) if train_data is not None else {}
            test_detail = feature_detail(test_data, index) if test_data is not None else {}
            record[f"train_{label}_exists"] = train_detail.get("exists", False)
            record[f"train_{label}_n_unique"] = train_detail.get("n_unique", 0)
            record[f"train_{label}_std"] = train_detail.get("std", np.nan)
            record[f"train_{label}_nonzero_fraction"] = train_detail.get("nonzero_fraction", np.nan)
            record[f"train_{label}_continuous"] = train_detail.get("continuous", False)
            record[f"test_{label}_exists"] = test_detail.get("exists", False)
            record[f"test_{label}_n_unique"] = test_detail.get("n_unique", 0)
            record[f"test_{label}_std"] = test_detail.get("std", np.nan)
            record[f"test_{label}_continuous"] = test_detail.get("continuous", False)

        # Feature 6 is NOT assumed to mean the same thing across channels: record its
        # statistical relationship with the target Feature 0 instead.
        if train_data is not None and train_data.shape[1] > 6:
            f0 = train_data[:, 0]
            f6 = train_data[:, 6]
            finite = np.isfinite(f0) & np.isfinite(f6)
            if finite.sum() > 2 and np.std(f0[finite]) > 0 and np.std(f6[finite]) > 0:
                corr = float(np.corrcoef(f0[finite], f6[finite])[0, 1])
            else:
                corr = np.nan
            record["train_corr_f0_f6"] = corr
        else:
            record["train_corr_f0_f6"] = np.nan

        # Anomaly intervals
        if label_info is not None:
            intervals = label_info["intervals"]
            record["anomaly_classes"] = ";".join(str(c) for c in label_info["classes"])
            record["anomaly_intervals"] = ";".join(
                f"[{s},{e}]" for s, e in intervals
            )
            record["num_values_csv"] = label_info["num_values_csv"]
            if test_data is not None:
                stats = interval_stats(intervals, test_data.shape[0], WINDOW_SIZE)
                record.update(stats)
                record["csv_len_matches_test"] = (
                    label_info["num_values_csv"] == test_data.shape[0]
                )
                record.update(
                    anomaly_response(train_data, test_data, intervals, feature_index=0)
                )
            else:
                stats = interval_stats(intervals, 0, WINDOW_SIZE)
                record.update(stats)
                record["csv_len_matches_test"] = False
                record.update({
                    "anom_z_mean": np.nan, "anom_z_max": np.nan,
                    "normal_z_absmean": np.nan, "anom_response_ratio": np.nan,
                    "f0_quantisation": np.nan,
                })
        else:
            record["anomaly_classes"] = ""
            record["anomaly_intervals"] = ""
            record["num_values_csv"] = None
            stats = interval_stats([], 0, WINDOW_SIZE)
            record.update(stats)
            record["csv_len_matches_test"] = False
            record.update({
                "anom_z_mean": np.nan, "anom_z_max": np.nan,
                "normal_z_absmean": np.nan, "anom_response_ratio": np.nan,
                "f0_quantisation": np.nan,
            })

        # Feasibility verdict for the current methodology
        train_len = record["train_rows"]
        train_sequences = int(train_len * TRAIN_SPLIT_RATIO) - WINDOW_SIZE
        evaluable = record.get("evaluable_anomaly_points", 0)
        f0_ok = bool(record.get("train_f0_continuous")) and bool(record.get("test_f0_continuous"))
        f6_ok = (record.get("train_f6_exists") and bool(record.get("test_f6_exists"))
                 and np.isfinite(record.get("train_f6_std") or np.nan)
                 and (record.get("train_f6_std") or 0) > 0)
        no_invalid = (
            (record.get("train_nonfinite_values") in (0, None))
            and (record.get("test_nonfinite_values") in (0, None))
        )
        response = record.get("anom_response_ratio")
        response_ok = bool(np.isfinite(response) and response >= MIN_ANOMALY_RESPONSE_RATIO)

        reasons = []
        if not record["has_train_file"] or not record["has_test_file"]:
            reasons.append("missing train/test file")
        if not record["has_expert_labels"]:
            reasons.append("no expert labels")
        if train_len < MIN_TRAIN_LENGTH:
            reasons.append(f"only {train_len} normal training observations")
        if train_sequences < MIN_TRAIN_SEQUENCES:
            reasons.append(f"only {train_sequences} training sequences after split")
        if record.get("n_intervals", 0) < MIN_ANOMALY_INTERVALS:
            reasons.append("no anomaly intervals")
        if evaluable < MIN_ANOMALY_POINTS:
            reasons.append(f"only {evaluable} evaluable anomaly points")
        if not no_invalid:
            reasons.append("non-finite values present")
        if not f0_ok:
            reasons.append("Feature 0 lacks continuous variation")
        if not f6_ok:
            reasons.append("Feature 6 missing or constant")
        if not response_ok:
            reasons.append(
                f"Feature 0 barely deviates during anomalies (response ratio {response:.2f})"
                if np.isfinite(response) else
                "anomaly response of Feature 0 could not be measured"
            )

        record["train_sequences_after_split"] = train_sequences
        record["f0_usable"] = f0_ok
        record["f6_usable"] = f6_ok
        record["no_invalid_values"] = no_invalid
        record["anomaly_response_ok"] = response_ok
        record["feasible"] = len(reasons) == 0
        record["exclusion_reasons"] = "; ".join(reasons)
        record["duplicate_test_content_channels"] = ""
        rows.append(record)

    audit_df = pd.DataFrame(rows)

    # Flag channels whose test data are byte-identical (not independent evaluations)
    for sha, channels in content_hashes.items():
        if len(channels) > 1:
            audit_df.loc[
                audit_df["channel"].isin(channels), "duplicate_test_content_channels"
            ] = "|".join(channels)

    # Recommendation tier: stricter screening on top of raw feasibility
    def screening_notes(row):
        notes = []
        if row["train_f0_std"] is not None and not np.isfinite(row["train_f0_std"]):
            notes.append("Feature 0 has no usable spread")
        elif row["train_f0_std"] is not None and row["train_f0_std"] < MIN_TARGET_STD:
            notes.append(f"Feature 0 training std too small ({row['train_f0_std']:.4f})")
        if row["train_f0_n_unique"] < MIN_TARGET_UNIQUE_VALUES:
            notes.append(f"Feature 0 too coarsely quantised ({row['train_f0_n_unique']} values)")
        if np.isfinite(row.get("normal_z_absmean", np.nan)) and row["normal_z_absmean"] > MAX_NORMAL_DRIFT:
            notes.append(f"train/test distribution shift in normal region ({row['normal_z_absmean']:.1f} sigma)")
        if row.get("fraction_of_test_evaluable", 0) > MAX_ANOMALY_FRACTION:
            notes.append(f"anomalies cover {row['fraction_of_test_evaluable']*100:.0f}% of the test set")
        if row["duplicate_test_content_channels"]:
            notes.append(f"duplicate test content with {row['duplicate_test_content_channels']}")
        if row["spacecraft"] != PREFERRED_SPACECRAFT:
            notes.append(f"{row['spacecraft']} telemetry family (reference is {PREFERRED_SPACECRAFT})")
        return notes

    notes_list = [screening_notes(row) for _, row in audit_df.iterrows()]
    audit_df["screening_notes"] = ["; ".join(n) for n in notes_list]
    audit_df["recommended"] = [
        bool(row["feasible"]) and len(notes) == 0 for row, notes in zip(audit_df.to_dict("records"), notes_list)
    ]

    # Final shortlist: chosen for coverage diversity (anomaly count, anomaly class,
    # target resolution, second-feature correlation, anomaly length) rather than
    # simply taking the top rows by one metric.
    FINAL_SELECTION = {
        "P-1": "Multiple anomaly episodes (3 contextual) with a well-resolved target "
               "(2238 distinct Feature 0 values); exercises repeated-event detection",
        "T-2": "Long single point anomaly (1785 points, 21% of test) with the largest "
               "Feature 0 spread of the shortlist; tests sustained-anomaly detection",
        "E-13": "Three short anomalies plus the highest Feature 0/Feature 6 correlation "
                "(0.84) in the shortlist; tests whether a near-redundant second input helps",
        "F-2": "Near-continuous target (2857 distinct values) with a very large anomaly "
               "(2957 points) and the strongest anomaly response (15.4 sigma)",
        "P-7": "Fewest near-constant features (7 of 25) and a long contextual anomaly "
               "(1651 points); tests whether a richer feature set is needed",
    }
    audit_df["final_selection"] = audit_df["channel"].isin(FINAL_SELECTION)
    audit_df["selection_rationale"] = audit_df["channel"].map(FINAL_SELECTION).fillna("")

    audit_df = audit_df.sort_values("channel").reset_index(drop=True)
    audit_path = OUTPUT_DIR / "channel_audit.csv"
    audit_df.to_csv(audit_path, index=False)

    print("\n========== AUDIT SUMMARY ==========")
    print("Channels audited:", len(audit_df))
    print("With expert labels:", int(audit_df["has_expert_labels"].sum()))
    print("Feasible under current methodology:", int(audit_df["feasible"].sum()))
    print("By spacecraft:")
    print(audit_df.groupby("spacecraft")["feasible"].agg(["count", "sum"]).to_string())
    print("\nExclusion reason frequency:")
    reason_counts = {}
    for reasons in audit_df.loc[~audit_df["feasible"], "exclusion_reasons"]:
        for reason in reasons.split("; "):
            if reason:
                key = reason.split(" only ")[0]
                reason_counts[key] = reason_counts.get(key, 0) + 1
    for reason, count in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {reason}")

    print("\nFeasible channels:")
    feasible_cols = [
        "channel", "spacecraft", "train_rows", "train_features", "test_rows",
        "n_intervals", "interval_lengths", "evaluable_anomaly_points",
        "train_f0_n_unique", "train_f6_n_unique", "train_corr_f0_f6",
        "anom_z_max", "normal_z_absmean", "anom_response_ratio",
        "train_near_constant_features",
    ]
    print(audit_df.loc[audit_df["feasible"], feasible_cols].to_string(index=False))

    # Detailed exclusion table for every non-feasible channel
    print("\n========== EXCLUDED CHANNELS ==========")
    excluded = audit_df.loc[~audit_df["feasible"], [
        "channel", "spacecraft", "train_rows", "train_features", "test_rows",
        "has_expert_labels", "n_intervals", "evaluable_anomaly_points",
        "train_f0_n_unique", "train_f6_n_unique", "exclusion_reasons",
    ]].copy()
    print(excluded.to_string(index=False))

    # ---------------- Text report ----------------
    recommended = audit_df[audit_df["recommended"]].copy()
    recommended = recommended.sort_values(
        ["evaluable_anomaly_points", "anom_response_ratio"], ascending=False
    )

    report_path = OUTPUT_DIR / "channel_audit_report.txt"
    with open(report_path, "w", encoding="utf-8") as report:
        report.write("=" * 78 + "\n")
        report.write("CROSS-CHANNEL FEASIBILITY AUDIT - NASA SMAP/MSL ANOMALY DETECTION\n")
        report.write("=" * 78 + "\n\n")
        report.write("Reference model : Experiment D - features [0, 6] predicting Feature 0\n")
        report.write("Reference channel: S-1 (SMAP)\n")
        report.write("Methodology constants: window 100, chronological 80/20 split,\n")
        report.write("                     scaler fitted on training data only,\n")
        report.write("                     threshold = 99.5th percentile of validation residuals\n")
        report.write("Audit only - no models trained, no existing file modified.\n\n")

        report.write("1. INVENTORY\n")
        report.write(f"   Train channel files: {len(train_files)}\n")
        report.write(f"   Test channel files : {len(test_files)}\n")
        report.write(f"   Label rows         : {len(labels_raw)} for {len(labels)} distinct channels\n")
        report.write(f"   Duplicate label rows: {labels.loc[labels['label_rows'] > 1, 'chan_id'].tolist()}\n")
        report.write(f"   Channels audited   : {len(audit_df)}\n")
        report.write(f"   With expert labels : {int(audit_df['has_expert_labels'].sum())}\n")
        report.write(f"   Feasible           : {int(audit_df['feasible'].sum())}\n")
        report.write(f"   Recommended tier   : {int(audit_df['recommended'].sum())}\n\n")

        report.write("2. RECOMMENDED CANDIDATE CHANNELS (final shortlist)\n")
        shortlist = audit_df[audit_df["final_selection"]]
        for _, row in shortlist.iterrows():
            report.write(f"\n   - {row['channel']} ({row['spacecraft']})\n")
            report.write(f"       WHY: {row['selection_rationale']}\n")
            report.write(f"       train {row['train_rows']} x {row['train_features']} features | "
                         f"test {row['test_rows']} x {row['test_features']} features\n")
            report.write(f"       anomaly intervals: {row['anomaly_intervals']}  "
                         f"lengths: {row['interval_lengths']}  "
                         f"({row['anomaly_classes']})\n")
            report.write(f"       evaluable anomaly points: {row['evaluable_anomaly_points']} "
                         f"({row['fraction_of_test_evaluable']*100:.1f}% of test), "
                         f"fully evaluable intervals: {row['intervals_fully_evaluable']}\n")
            report.write(f"       Feature 0: {row['train_f0_n_unique']} unique train values, "
                         f"std {row['train_f0_std']:.4f}, continuous={row['f0_usable']}\n")
            report.write(f"       Feature 6: {row['train_f6_n_unique']} unique train values, "
                         f"std {row['train_f6_std']:.4f}, usable={row['f6_usable']}\n")
            report.write(f"       corr(F0,F6) train = {row['train_corr_f0_f6']:.4f} "
                         f"(feature meaning is channel-specific)\n")
            report.write(f"       anomaly response ratio: {row['anom_response_ratio']:.2f} "
                         f"(target deviation vs normal region)\n")
            report.write(f"       near-constant / binary features: "
                         f"{row['train_near_constant_features']} / {row['train_binary_features']} "
                         f"of {row['train_features']}\n")

        viable_not_selected = audit_df[
            audit_df["recommended"] & ~audit_df["final_selection"]
            & (audit_df["channel"] != "S-1")
        ]
        report.write("\n\n   Viable but not shortlisted (pass all criteria, lower diversity value):\n")
        for _, row in viable_not_selected.iterrows():
            report.write(f"     - {row['channel']}: {row['evaluable_anomaly_points']} evaluable "
                         f"points, {row['n_intervals']} interval(s), target "
                         f"{row['train_f0_n_unique']} unique values, response "
                         f"{row['anom_response_ratio']:.1f}\n")

        report.write("\n\n3. CHANNELS EXCLUDED AND WHY\n\n")
        excluded = audit_df[~audit_df["recommended"]]
        for _, row in excluded.iterrows():
            reason = row["exclusion_reasons"] if row["exclusion_reasons"] else "screening: " + row["screening_notes"]
            report.write(f"   - {row['channel']} ({row['spacecraft']}): {reason}\n")

        report.write("\n\n4. AUDIT CRITERIA USED\n")
        report.write(f"   train rows >= {MIN_TRAIN_LENGTH}; training sequences after 80/20 split "
                     f">= {MIN_TRAIN_SEQUENCES}\n")
        report.write(f"   evaluable anomaly points (after the 100-step window) >= {MIN_ANOMALY_POINTS}\n")
        report.write(f"   Feature 0 continuous (> {CONTINUITY_UNIQUE_VALUES} unique values) in train and test\n")
        report.write(f"   Feature 0 training std >= {MIN_TARGET_STD} and >= {MIN_TARGET_UNIQUE_VALUES} unique values\n")
        report.write(f"   Feature 6 present, non-constant in train and test\n")
        report.write(f"   anomaly response ratio >= {MIN_ANOMALY_RESPONSE_RATIO}\n")
        report.write(f"   train/test normal-region drift <= {MAX_NORMAL_DRIFT} sigma\n")
        report.write(f"   anomaly coverage of test set <= {MAX_ANOMALY_FRACTION*100:.0f}%\n")
        report.write(f"   spacecraft family = {PREFERRED_SPACECRAFT} (same as reference channel)\n")
        report.write("   no byte-identical duplicate test content\n")
        report.write("\n   NOTE: the reference channel S-1 is itself evaluated under the same rules.\n")
        report.write("   Feature 6 is NOT assumed to carry the same meaning across channels: its\n")
        report.write("   statistical relationship to the target (corr, uniqueness, spread) is recorded\n")
        report.write("   per channel and must be re-checked before reuse.\n")

    print("\nRecommended tier:")
    print(audit_df.loc[audit_df["recommended"], [
        "channel", "spacecraft", "train_rows", "test_rows", "n_intervals",
        "interval_lengths", "evaluable_anomaly_points", "train_f0_n_unique",
        "train_f6_n_unique", "train_corr_f0_f6", "anom_response_ratio",
    ]].to_string(index=False))

    print("\nAudit CSV saved to:", audit_path)
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
