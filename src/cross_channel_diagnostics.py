"""Cross-channel evaluation: post-hoc diagnostics explaining the detection results.

This script does NOT change the methodology and does NOT touch thresholds. It
only re-reads the artefacts already produced by cross_channel_detect.py and
quantifies *why* each channel behaves the way it does:

  1. Residual separability - ROC AUC of the anomaly score (threshold-free), so a
     channel whose score cannot separate anomaly from normal is visible even when
     the frozen operating point happens to land somewhere unhelpful.
  2. Threshold placement - where the frozen validation-residual threshold sits
     relative to the anomaly and normal residual distributions.
  3. Feature-0 anomaly response - standardised mean |z| inside vs outside the
     expert intervals, i.e. whether the prediction target actually moves during
     the labelled anomaly.

Outputs:
  - diagnostics_residual_separability.csv
  - diagnostics_feature_response.csv
  - diagnostics_report.txt
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = BASE_DIR / "outputs" / "cross_channel"
RUNS_ROOT = OUTPUT_ROOT / "runs"
RAW_TEST = BASE_DIR / "data" / "raw" / "test"
RAW_TRAIN = BASE_DIR / "data" / "raw" / "train"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"

CHANNELS = ["P-1", "T-2", "F-2", "E-13", "P-7"]
REFERENCE_CHANNEL = "S-1"
SEEDS = [21, 42, 123]


def separability_rows():
    rows = []
    for channel in CHANNELS + [REFERENCE_CHANNEL]:
        for seed in SEEDS:
            npz_path = RUNS_ROOT / f"{channel}_seed{seed}" / "anomaly_results.npz"
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            errors = data["errors"]
            labels = data["true_labels"]
            threshold = float(data["threshold"])
            anomaly = errors[labels == 1]
            normal = errors[labels == 0]
            rows.append({
                "Channel": channel,
                "Seed": seed,
                "Is_Reference": channel == REFERENCE_CHANNEL,
                "Frozen_Threshold": threshold,
                "Anomaly_Median_Error": float(np.median(anomaly)),
                "Normal_Median_Error": float(np.median(normal)),
                "Anomaly_P90_Error": float(np.percentile(anomaly, 90)),
                "Normal_P99_Error": float(np.percentile(normal, 99)),
                "Threshold_Over_Anomaly_P90": float(threshold / max(np.percentile(anomaly, 90), 1e-9)),
                "Median_Error_Ratio_Anom_Over_Norm": float(
                    np.median(anomaly) / max(np.median(normal), 1e-9)
                ),
                "Residual_Separability_AUC": float(roc_auc_score(labels, errors)),
            })
    return pd.DataFrame(rows)


def feature_response_rows():
    """Standardised mean |z| inside vs outside the expert intervals, per feature."""
    labels_df = pd.read_csv(LABEL_PATH)
    rows = []
    for channel in CHANNELS + [REFERENCE_CHANNEL]:
        match = labels_df[labels_df["chan_id"] == channel]
        if match.empty:
            continue
        row = match.iloc[0]
        intervals = ast.literal_eval(row["anomaly_sequences"])
        test = np.load(RAW_TEST / f"{channel}.npy").astype(np.float64)
        train = np.load(RAW_TRAIN / f"{channel}.npy").astype(np.float64)

        mask = np.zeros(test.shape[0], dtype=bool)
        for start, end in intervals:
            mask[int(start) : int(end) + 1] = True

        ratios = {}
        for feature in range(test.shape[1]):
            mu = float(train[:, feature].mean())
            sd = float(train[:, feature].std())
            if sd <= 0:
                continue
            z = (test[:, feature] - mu) / sd
            inside = float(np.abs(z[mask]).mean())
            outside = float(np.abs(z[~mask]).mean())
            ratios[feature] = inside / max(outside, 1e-9)

        f0_ratio = ratios.get(0, np.nan)
        f6_ratio = ratios.get(6, np.nan)
        best_feature = max(ratios, key=ratios.get) if ratios else -1
        rows.append({
            "Channel": channel,
            "Anomaly_Class": str(row["class"]),
            "F0_Response_Ratio": f0_ratio,
            "F6_Response_Ratio": f6_ratio,
            "Best_Responding_Feature": best_feature,
            "Best_Response_Ratio": ratios.get(best_feature, np.nan),
            "F0_Unique_Values_Inside": int(len(np.unique(test[mask, 0]))),
            "F0_Unique_Values_Outside": int(len(np.unique(test[~mask, 0]))),
            "Target_Moves_During_Anomaly": bool(f0_ratio > 1.20),
        })
    return pd.DataFrame(rows)


def build_report(sep_df, feat_df):
    lines = [
        "=" * 96,
        "CROSS-CHANNEL EVALUATION - POST-HOC DIAGNOSTICS",
        "=" * 96,
        "",
        "These diagnostics do not alter the methodology. The frozen thresholds used for",
        "every reported metric came from the 99.5th percentile of validation residuals",
        "only. The analysis below explains the observed results; no threshold was",
        "re-tuned and no test label was used to select a model or operating point.",
        "",
        "1. RESIDUAL SEPARABILITY (threshold-free ROC AUC of the anomaly score)",
        "",
    ]

    for channel in CHANNELS + [REFERENCE_CHANNEL]:
        subset = sep_df[sep_df["Channel"] == channel]
        if subset.empty:
            continue
        auc = subset["Residual_Separability_AUC"].mean()
        thr = subset["Frozen_Threshold"].mean()
        ratio = subset["Median_Error_Ratio_Anom_Over_Norm"].mean()
        tag = " (reference / known-answer channel)" if channel == REFERENCE_CHANNEL else ""
        lines.append(f"  {channel:<6} AUC={auc:.4f}   frozen_threshold={thr:7.3f}   "
                     f"median_error_anom/normal={ratio:6.3f}{tag}")

    lines += [
        "",
        "  AUC interpretation:",
        "    >= 0.75  the anomaly score separates anomaly from normal well; any weak",
        "              detection here is a threshold-placement problem, not a",
        "              signal-quality problem.",
        "    ~ 0.50   the anomaly score carries almost no information about the",
        "              labelled anomaly.",
        "    <  0.50  the score is inverted for this channel - residuals are SMALLER",
        "              inside the labelled anomaly than in normal operation.",
        "",
        "2. FEATURE-0 ANOMALY RESPONSE (standardised mean |z| inside vs outside)",
        "",
    ]

    for _, row in feat_df.iterrows():
        tag = " (reference)" if row["Channel"] == REFERENCE_CHANNEL else ""
        lines.append(
            f"  {row['Channel']:<6} F0_ratio={row['F0_Response_Ratio']:.3f}  "
            f"F6_ratio={row['F6_Response_Ratio']:.3f}  "
            f"best_feature=F{int(row['Best_Responding_Feature'])} "
            f"(ratio {row['Best_Response_Ratio']:.2f})  "
            f"target_moves={'yes' if row['Target_Moves_During_Anomaly'] else 'NO'}{tag}"
        )

    lines += [
        "",
        "  A Feature-0 next-step forecaster can only react if Feature 0 itself moves",
        "  during the labelled anomaly. Where F0_ratio is close to 1.0 the target is",
        "  behaviourally unchanged across the labelled interval, so the model is",
        "  structurally blind there regardless of threshold choice.",
        "",
        "3. READING",
        "",
    ]

    for channel in CHANNELS:
        subset = sep_df[sep_df["Channel"] == channel]
        frow = feat_df[feat_df["Channel"] == channel]
        if subset.empty or frow.empty:
            continue
        auc = subset["Residual_Separability_AUC"].mean()
        thr = subset["Frozen_Threshold"].mean()
        anom_p90 = subset["Anomaly_P90_Error"].mean()
        f0_ratio = float(frow.iloc[0]["F0_Response_Ratio"])
        best = int(frow.iloc[0]["Best_Responding_Feature"])

        if auc < 0.5:
            verdict = ("INVERTED SIGNAL - residuals are smaller inside the labelled "
                       "anomaly than outside it, so no threshold on this score can "
                       "recover the anomaly.")
        elif auc < 0.65:
            verdict = ("NO SIGNAL - the anomaly score barely separates anomaly from "
                       "normal, so the frozen threshold mostly fires on normal "
                       "variability.")
        else:
            verdict = (f"SIGNAL PRESENT BUT THRESHOLD MIS-PLACED - the score does "
                       f"separate the anomaly (AUC {auc:.3f}), but the frozen "
                       f"validation threshold ({thr:.2f}) sits far above the anomaly's "
                       f"own error scale (P90 {anom_p90:.2f}), so it almost never fires "
                       f"inside the labelled interval.")
        lines.append(f"  {channel}: {verdict}")
        if f0_ratio <= 1.20:
            if best == 0:
                lines.append(
                    f"      Additionally, Feature 0 barely moves during the labelled "
                    f"anomaly (response ratio {f0_ratio:.3f}), so the prediction target "
                    f"is behaviourally unchanged across the labelled interval."
                )
            else:
                lines.append(
                    f"      Additionally, Feature 0 barely moves during the labelled "
                    f"anomaly (response ratio {f0_ratio:.3f}); the strongest responder is "
                    f"Feature {best}, which this model's fixed [0, 6] input does not use."
                )

    lines.append("")
    return "\n".join(lines)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    sep_df = separability_rows()
    feat_df = feature_response_rows()

    sep_path = OUTPUT_ROOT / "diagnostics_residual_separability.csv"
    sep_df.to_csv(sep_path, index=False)
    feat_path = OUTPUT_ROOT / "diagnostics_feature_response.csv"
    feat_df.to_csv(feat_path, index=False)

    report = build_report(sep_df, feat_df)
    report_path = OUTPUT_ROOT / "diagnostics_report.txt"
    report_path.write_text(report, encoding="utf-8")

    print(report)
    print("Diagnostics CSVs:", sep_path, ",", feat_path)
    print("Diagnostics report:", report_path)


if __name__ == "__main__":
    main()
