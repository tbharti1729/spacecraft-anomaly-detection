"""Multivariate feature analysis for the NASA SMAP S-1 channel.

Analyzes all 25 features of the S-1 training dataset independently, computes
summary statistics, distribution metrics, and pairwise correlations, classifies
features (constant, near-constant, redundant, informative), and compares
normal vs. expert-labeled anomaly observations on the S-1 test dataset.
"""

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "train" / "S-1.npy"
TEST_PATH = BASE_DIR / "data" / "raw" / "test" / "S-1.npy"
LABEL_PATH = BASE_DIR / "data" / "raw" / "labeled_anomalies.csv"

RESULTS_DIR = BASE_DIR / "outputs" / "results"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"

CHANNEL = "S-1"
NEAR_CONSTANT_ZERO_PCT = 99.0
NEAR_CONSTANT_VAR_THRESH = 1e-4
REDUNDANCY_CORR_THRESH = 0.95
HIGH_CORR_REPORT_THRESH = 0.80


def load_s1_data():
    """Load S-1 training data, test data, and expert-labeled anomaly intervals."""
    train = np.load(TRAIN_PATH).astype(np.float64)
    test = np.load(TEST_PATH).astype(np.float64)

    labels_df = pd.read_csv(LABEL_PATH)
    channel_rows = labels_df[labels_df["chan_id"] == CHANNEL]
    if channel_rows.empty:
        anomaly_intervals = []
    else:
        anomaly_intervals = ast.literal_eval(channel_rows.iloc[0]["anomaly_sequences"])

    return train, test, anomaly_intervals


def classify_distribution(values, unique_count, std):
    """Categorize a feature's empirical distribution shape."""
    if std == 0.0 or unique_count <= 1:
        return "constant"
    if unique_count == 2:
        return "binary"
    if unique_count <= 10:
        return "discrete_multivalue"
    skew = float(stats.skew(values))
    if abs(skew) >= 1.0:
        return "continuous_highly_skewed"
    if abs(skew) >= 0.5:
        return "continuous_moderately_skewed"
    return "continuous_approx_symmetric"


def compute_training_feature_stats(train):
    """Compute per-feature statistics and distribution metrics on training data."""
    records = []
    n_features = train.shape[1]

    for idx in range(n_features):
        col = train[:, idx]
        mean_val = float(np.mean(col))
        std_val = float(np.std(col))
        var_val = float(np.var(col))
        min_val = float(np.min(col))
        max_val = float(np.max(col))
        zero_pct = float(np.mean(col == 0.0) * 100.0)
        unique_count = int(np.unique(col).size)
        nan_count = int(np.isnan(col).sum())

        q25, median_val, q75 = np.percentile(col, [25, 50, 75])
        iqr_val = float(q75 - q25)

        if std_val > 0.0:
            skew_val = float(stats.skew(col))
            kurt_val = float(stats.kurtosis(col))
        else:
            skew_val = 0.0
            kurt_val = 0.0

        dist_type = classify_distribution(col, unique_count, std_val)

        if std_val == 0.0:
            initial_status = "constant"
        elif zero_pct >= NEAR_CONSTANT_ZERO_PCT or var_val < NEAR_CONSTANT_VAR_THRESH:
            initial_status = "near_constant"
        else:
            initial_status = "informative"

        records.append({
            "Feature": idx,
            "Mean": mean_val,
            "Std": std_val,
            "Variance": var_val,
            "Min": min_val,
            "Max": max_val,
            "Zero_%": zero_pct,
            "Unique_Count": unique_count,
            "NaN_Count": nan_count,
            "Q25": float(q25),
            "Median": float(median_val),
            "Q75": float(q75),
            "IQR": iqr_val,
            "Skewness": skew_val,
            "Kurtosis": kurt_val,
            "Distribution_Type": dist_type,
            "Status": initial_status,
        })

    return pd.DataFrame(records)


def compute_correlations(train, stats_df):
    """Compute 25x25 Pearson correlation matrix and flag redundant feature pairs."""
    n_features = train.shape[1]
    corr_matrix = np.full((n_features, n_features), np.nan, dtype=np.float64)

    non_const_idx = stats_df[stats_df["Std"] > 0]["Feature"].tolist()
    if non_const_idx:
        sub_corr = np.corrcoef(train[:, non_const_idx], rowvar=False)
        for i_pos, fi in enumerate(non_const_idx):
            for j_pos, fj in enumerate(non_const_idx):
                corr_matrix[fi, fj] = float(sub_corr[i_pos, j_pos])

    corr_df = pd.DataFrame(
        corr_matrix,
        index=[f"F{i}" for i in range(n_features)],
        columns=[f"F{i}" for i in range(n_features)],
    )

    pair_records = []
    redundant_features = set()
    for i in range(len(non_const_idx)):
        for j in range(i + 1, len(non_const_idx)):
            fi = non_const_idx[i]
            fj = non_const_idx[j]
            r = corr_matrix[fi, fj]
            if np.isnan(r):
                continue
            abs_r = abs(r)
            if abs_r >= HIGH_CORR_REPORT_THRESH:
                is_redundant = abs_r >= REDUNDANCY_CORR_THRESH
                pair_records.append({
                    "Feature_A": fi,
                    "Feature_B": fj,
                    "Pearson_r": float(r),
                    "Abs_r": float(abs_r),
                    "Is_Redundant_Pair": is_redundant,
                })
                if is_redundant:
                    # Keep the higher-variance feature, flag the lower-variance partner
                    var_a = float(stats_df.loc[stats_df["Feature"] == fi, "Variance"].iloc[0])
                    var_b = float(stats_df.loc[stats_df["Feature"] == fj, "Variance"].iloc[0])
                    drop_feat = fj if var_a >= var_b else fi
                    redundant_features.add(drop_feat)

    pairs_df = pd.DataFrame(pair_records)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values("Abs_r", ascending=False).reset_index(drop=True)

    # Update status for redundant features (do not overwrite constant/near_constant)
    stats_df = stats_df.copy()
    stats_df["Redundant_Partner_Flag"] = stats_df["Feature"].isin(redundant_features)
    mask_redundant = (stats_df["Status"] == "informative") & stats_df["Redundant_Partner_Flag"]
    stats_df.loc[mask_redundant, "Status"] = "redundant"

    return stats_df, corr_df, pairs_df


def build_anomaly_mask(n_rows, anomaly_intervals):
    """Create a boolean mask for expert-labeled anomaly intervals (inclusive)."""
    mask = np.zeros(n_rows, dtype=bool)
    for start, end in anomaly_intervals:
        s = max(0, int(start))
        e = min(n_rows - 1, int(end))
        if s <= e:
            mask[s : e + 1] = True
    return mask


def compute_normal_vs_anomaly(test, anomaly_intervals, stats_df):
    """Compare feature distributions between normal and anomaly test observations."""
    mask = build_anomaly_mask(len(test), anomaly_intervals)
    anomaly_obs = test[mask]
    normal_obs = test[~mask]

    records = []
    for idx in range(test.shape[1]):
        norm_col = normal_obs[:, idx]
        anom_col = anomaly_obs[:, idx]

        norm_mean = float(np.mean(norm_col))
        anom_mean = float(np.mean(anom_col))
        norm_std = float(np.std(norm_col))
        anom_std = float(np.std(anom_col))
        norm_var = float(np.var(norm_col))
        anom_var = float(np.var(anom_col))
        norm_zero = float(np.mean(norm_col == 0.0) * 100.0)
        anom_zero = float(np.mean(anom_col == 0.0) * 100.0)

        pooled_var = ((len(norm_col) - 1) * norm_var + (len(anom_col) - 1) * anom_var) / max(
            1, len(norm_col) + len(anom_col) - 2
        )
        pooled_std = float(np.sqrt(pooled_var))
        cohens_d = (anom_mean - norm_mean) / pooled_std if pooled_std > 0.0 else 0.0

        if norm_std == 0.0 and anom_std == 0.0 and norm_mean == anom_mean:
            ks_stat, ks_pval = 0.0, 1.0
        else:
            ks_res = stats.ks_2samp(norm_col, anom_col)
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)

        train_status = stats_df.loc[stats_df["Feature"] == idx, "Status"].iloc[0]

        records.append({
            "Feature": idx,
            "Train_Status": train_status,
            "Normal_Mean": norm_mean,
            "Anomaly_Mean": anom_mean,
            "Mean_Diff": anom_mean - norm_mean,
            "Abs_Mean_Diff": abs(anom_mean - norm_mean),
            "Normal_Std": norm_std,
            "Anomaly_Std": anom_std,
            "Normal_Variance": norm_var,
            "Anomaly_Variance": anom_var,
            "Normal_Zero_%": norm_zero,
            "Anomaly_Zero_%": anom_zero,
            "Zero_%_Diff": anom_zero - norm_zero,
            "Normal_Min": float(np.min(norm_col)),
            "Normal_Max": float(np.max(norm_col)),
            "Anomaly_Min": float(np.min(anom_col)),
            "Anomaly_Max": float(np.max(anom_col)),
            "Cohens_d": float(cohens_d),
            "Abs_Cohens_d": abs(float(cohens_d)),
            "KS_Statistic": ks_stat,
            "KS_PValue": ks_pval,
        })

    return pd.DataFrame(records), len(normal_obs), len(anomaly_obs)


def plot_correlation_heatmap(corr_df, output_path):
    """Plot and save the 25x25 feature correlation heatmap."""
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = corr_df.isna()
    sns.heatmap(
        corr_df,
        mask=mask,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        linecolor="#e0e0e0",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_facecolor("#f2f2f2")
    ax.set_title(f"{CHANNEL} Training Data - 25-Feature Pearson Correlation Heatmap\n(Grey cells = constant features with zero variance)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_variance(stats_df, output_path):
    """Plot feature variance and zero-value percentage across all 25 features."""
    color_map = {
        "informative": "#2b6cb0",
        "redundant": "#dd6b20",
        "near_constant": "#d69e2e",
        "constant": "#a0aec0",
    }
    colors = [color_map.get(s, "#2b6cb0") for s in stats_df["Status"]]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # Panel 1: Variance
    axes[0].bar(stats_df["Feature"], stats_df["Variance"], color=colors, edgecolor="#2d3748", linewidth=0.5)
    axes[0].set_ylabel("Variance")
    axes[0].set_title(f"{CHANNEL} Training Data - Feature Variance and Sparsity (2818 x 25)")
    axes[0].grid(axis="y", alpha=0.3)

    # Legend for feature status
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=color_map["informative"], label="Informative"),
        Patch(facecolor=color_map["redundant"], label="Redundant (|r| >= 0.95)"),
        Patch(facecolor=color_map["near_constant"], label="Near-constant"),
        Patch(facecolor=color_map["constant"], label="Constant (var = 0)"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper right", ncol=2, frameon=True)

    # Panel 2: Zero-value percentage
    axes[1].bar(stats_df["Feature"], stats_df["Zero_%"], color=colors, edgecolor="#2d3748", linewidth=0.5)
    axes[1].axhline(NEAR_CONSTANT_ZERO_PCT, color="red", linestyle="--", linewidth=1.0, label=f"{NEAR_CONSTANT_ZERO_PCT:.0f}% threshold")
    axes[1].set_xlabel("Feature Index")
    axes[1].set_ylabel("Zero Values (%)")
    axes[1].set_xticks(stats_df["Feature"])
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_distributions(train, stats_df, output_path):
    """Plot a 5x5 grid of distributions for all 25 training features."""
    fig, axes = plt.subplots(5, 5, figsize=(18, 15))
    axes_flat = axes.flatten()

    for idx in range(train.shape[1]):
        ax = axes_flat[idx]
        col = train[:, idx]
        row = stats_df.loc[stats_df["Feature"] == idx].iloc[0]
        status = row["Status"]

        if status == "constant":
            ax.axvline(col[0], color="#718096", linewidth=2.5)
            ax.text(0.5, 0.5, f"Constant\nval={col[0]:.3g}", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        elif row["Unique_Count"] <= 10:
            vals, counts = np.unique(col, return_counts=True)
            ax.bar(vals.astype(str), counts, color="#3182ce", edgecolor="#2d3748", linewidth=0.5)
            ax.tick_params(axis="x", labelsize=7)
        else:
            ax.hist(col, bins=35, color="#3182ce", alpha=0.8, edgecolor="#1a365d", linewidth=0.3)

        ax.set_title(f"F{idx} ({status})\nstd={row['Std']:.3f}, zero={row['Zero_%']:.1f}%", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(alpha=0.25)

    fig.suptitle(f"{CHANNEL} Training Data - Feature Distributions (All 25 Features)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_anomaly_comparison(anom_df, output_path):
    """Plot feature-wise normal vs. anomaly comparison across all 25 features."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    x = anom_df["Feature"].values
    width = 0.38

    # Panel 1: Effect size (|Cohen's d|) and KS statistic
    ax1 = axes[0]
    bars1 = ax1.bar(x - width / 2, anom_df["Abs_Cohens_d"], width=width, color="#e53e3e", alpha=0.85, label="|Cohen's d| (effect size)")
    ax1_twin = ax1.twinx()
    bars2 = ax1_twin.bar(x + width / 2, anom_df["KS_Statistic"], width=width, color="#3182ce", alpha=0.75, label="KS Statistic (0-1)")

    ax1.set_ylabel("|Cohen's d|", color="#c53030")
    ax1_twin.set_ylabel("KS Statistic", color="#2b6cb0")
    ax1_twin.set_ylim(0, 1.05)
    ax1.set_title(f"{CHANNEL} Test Telemetry - Feature-Wise Normal vs. Anomaly Separation")
    ax1.grid(axis="y", alpha=0.3)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    # Panel 2: Normal vs. Anomaly Mean with Std error bars
    ax2 = axes[1]
    ax2.bar(x - width / 2, anom_df["Normal_Mean"], width=width, yerr=anom_df["Normal_Std"], capsize=2, color="#48bb78", alpha=0.85, label="Normal (Mean +/- Std)")
    ax2.bar(x + width / 2, anom_df["Anomaly_Mean"], width=width, yerr=anom_df["Anomaly_Std"], capsize=2, color="#f56565", alpha=0.85, label="Anomaly (Mean +/- Std)")
    ax2.set_xlabel("Feature Index")
    ax2.set_ylabel("Feature Value")
    ax2.set_xticks(x)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train, test, anomaly_intervals = load_s1_data()

    print("\n========== S-1 MULTIVARIATE FEATURE ANALYSIS ==========")
    print(f"Training shape: {train.shape}")
    print(f"Testing shape:  {test.shape}")
    print(f"Expert-labeled anomaly intervals: {anomaly_intervals}")

    stats_df = compute_training_feature_stats(train)
    stats_df, corr_df, pairs_df = compute_correlations(train, stats_df)

    # Save CSVs
    stats_csv = RESULTS_DIR / f"{CHANNEL}_multivariate_feature_stats.csv"
    corr_csv = RESULTS_DIR / f"{CHANNEL}_feature_correlation_matrix.csv"
    pairs_csv = RESULTS_DIR / f"{CHANNEL}_redundant_feature_pairs.csv"

    stats_df.to_csv(stats_csv, index=False)
    corr_df.to_csv(corr_csv)
    pairs_df.to_csv(pairs_csv, index=False)

    print("\n--- TRAINING FEATURE SUMMARY ---")
    display_cols = ["Feature", "Mean", "Std", "Variance", "Min", "Max", "Zero_%", "Distribution_Type", "Status"]
    print(stats_df[display_cols].round(4).to_string(index=False))

    print("\n--- FEATURE CLASSIFICATION COUNTS ---")
    print(stats_df["Status"].value_counts().to_string())

    if not pairs_df.empty:
        print("\n--- HIGHLY CORRELATED PAIRS (|r| >= 0.80) ---")
        print(pairs_df.round(4).to_string(index=False))
    else:
        print("\n--- HIGHLY CORRELATED PAIRS (|r| >= 0.80): None ---")

    # Normal vs. anomaly comparison
    if anomaly_intervals:
        anom_df, n_norm, n_anom = compute_normal_vs_anomaly(test, anomaly_intervals, stats_df)
        anom_csv = RESULTS_DIR / f"{CHANNEL}_normal_vs_anomaly_comparison.csv"
        anom_df.to_csv(anom_csv, index=False)

        print(f"\n--- NORMAL VS ANOMALY COMPARISON (Normal={n_norm}, Anomaly={n_anom}) ---")
        anom_cols = ["Feature", "Train_Status", "Normal_Mean", "Anomaly_Mean", "Normal_Std", "Anomaly_Std", "Cohens_d", "KS_Statistic", "KS_PValue"]
        print(anom_df.sort_values("Abs_Cohens_d", ascending=False)[anom_cols].round(4).to_string(index=False))
    else:
        anom_df = None
        print("\nNo expert-labeled anomaly intervals found for S-1.")

    # Generate plots
    heatmap_path = PLOTS_DIR / f"{CHANNEL}_feature_correlation_heatmap.png"
    variance_path = PLOTS_DIR / f"{CHANNEL}_feature_variance.png"
    dist_path = PLOTS_DIR / f"{CHANNEL}_feature_distributions.png"
    anom_plot_path = PLOTS_DIR / f"{CHANNEL}_anomaly_feature_comparison.png"

    plot_correlation_heatmap(corr_df, heatmap_path)
    plot_feature_variance(stats_df, variance_path)
    plot_feature_distributions(train, stats_df, dist_path)
    if anom_df is not None:
        plot_anomaly_comparison(anom_df, anom_plot_path)

    print("\n--- OUTPUTS SAVED ---")
    print("CSVs:", RESULTS_DIR)
    print("Plots:", PLOTS_DIR)
    print("========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
