"""Final cross-experiment comparison for NASA SMAP S-1 anomaly detection.

Reads the saved artifacts of the univariate baseline and Experiments A-D
(read-only) and writes a single comparison CSV with precision, recall, F1,
FPR, confusion-matrix counts, validation loss and frozen threshold.

Alignment is verified across all experiments before any comparison is reported:
every experiment must be evaluated on exactly the same test timestamps and
must use identical NASA expert labels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_CSV = OUTPUT_DIR / "S-1_all_experiments_comparison.csv"

EXPERIMENTS = [
    {
        "Experiment": "Univariate baseline",
        "Features": "[0]",
        "results": OUTPUT_DIR / "S-1_anomaly_results.npz",
        "history": OUTPUT_DIR / "training_history.npz",
    },
    {
        "Experiment": "Experiment A (multivariate 3-feature)",
        "Features": "[0, 5, 6]",
        "results": OUTPUT_DIR / "multivariate" / "S-1_multivariate_anomaly_results.npz",
        "history": OUTPUT_DIR / "multivariate" / "multivariate_training_history.npz",
    },
    {
        "Experiment": "Experiment B (multivariate 8-feature)",
        "Features": "[0, 1, 3, 5, 6, 17, 19, 21]",
        "results": OUTPUT_DIR / "multivariate_b" / "S-1_multivariate_b_anomaly_results.npz",
        "history": OUTPUT_DIR / "multivariate_b" / "multivariate_b_training_history.npz",
    },
    {
        "Experiment": "Experiment C (multivariate 2-feature)",
        "Features": "[0, 5]",
        "results": OUTPUT_DIR / "multivariate_c" / "S-1_multivariate_c_anomaly_results.npz",
        "history": OUTPUT_DIR / "multivariate_c" / "multivariate_c_training_history.npz",
    },
    {
        "Experiment": "Experiment D (multivariate 2-feature)",
        "Features": "[0, 6]",
        "results": OUTPUT_DIR / "multivariate_d" / "S-1_multivariate_d_anomaly_results.npz",
        "history": OUTPUT_DIR / "multivariate_d" / "multivariate_d_training_history.npz",
    },
]


def read_best_val_loss(history_path):
    """Best validation loss from a training-history npz."""
    if not history_path.exists():
        return np.nan
    history = np.load(history_path)
    if "best_val_loss" in history:
        return float(history["best_val_loss"])
    if "val_loss" in history:
        return float(np.min(history["val_loss"]))
    return np.nan


def main():
    rows = []
    reference_true_labels = None
    reference_length = None

    print("========== ALIGNMENT VERIFICATION ACROSS ALL EXPERIMENTS ==========")
    for spec in EXPERIMENTS:
        results_path = spec["results"]
        if not results_path.exists():
            print(f"{spec['Experiment']}: MISSING results -> skipped")
            continue

        results = np.load(results_path)
        true_labels = results["true_labels"]
        predicted_labels = results["predicted_labels"]

        if reference_true_labels is None:
            reference_true_labels = true_labels
            reference_length = len(true_labels)
            aligned = True
        else:
            aligned = (
                len(true_labels) == reference_length
                and bool(np.array_equal(true_labels, reference_true_labels))
            )

        print(f"{spec['Experiment']}: evaluated timesteps = {len(true_labels)}, "
              f"identical labels to reference = {aligned}")
        if not aligned:
            raise AssertionError(
                f"Alignment failure for {spec['Experiment']}: "
                "experiments must share identical test timestamps and labels"
            )

        tn, fp, fn, tp = confusion_matrix(
            true_labels, predicted_labels, labels=[0, 1]
        ).ravel()
        total_negatives = fp + tn
        fpr = float(fp / total_negatives) if total_negatives > 0 else 0.0

        rows.append({
            "Experiment": spec["Experiment"],
            "Features": spec["Features"],
            "Precision": float(
                precision_score_safe(true_labels, predicted_labels)
            ),
            "Recall": float(recall_score_safe(true_labels, predicted_labels)),
            "F1_Score": float(f1_score_safe(true_labels, predicted_labels)),
            "FPR": fpr,
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "Validation_Loss": read_best_val_loss(spec["history"]),
            "Threshold": float(results["threshold"]),
            "Evaluated_Timesteps": len(true_labels),
        })

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== FINAL COMPARISON (ALL EXPERIMENTS) ==========")
    print(comparison_df.to_string(index=False))
    print("\nComparison CSV saved to:", OUTPUT_CSV)

    best = comparison_df.loc[comparison_df["F1_Score"].idxmax()]
    print(f"\nBest F1: {best['Experiment']} (F1={best['F1_Score']:.4f}, "
          f"Precision={best['Precision']:.4f}, Recall={best['Recall']:.4f}, "
          f"FPR={best['FPR']:.4f})")


def precision_score_safe(y_true, y_pred):
    from sklearn.metrics import precision_score
    return precision_score(y_true, y_pred, zero_division=0)


def recall_score_safe(y_true, y_pred):
    from sklearn.metrics import recall_score
    return recall_score(y_true, y_pred, zero_division=0)


def f1_score_safe(y_true, y_pred):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, zero_division=0)


if __name__ == "__main__":
    main()
