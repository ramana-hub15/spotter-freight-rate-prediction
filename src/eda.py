"""Exploratory Data Analysis for the Spotter Freight Rate ML Assessment.

Reads the read-only original CSV datasets from the project root and writes
structured summary outputs and charts exclusively into outputs/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "eda_charts"


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles between coordinate pairs."""
    radius_miles = 3958.7613
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius_miles * np.arcsin(np.sqrt(a))


def run_eda() -> dict:
    """Execute full EDA and generate visualizations."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    tmpl = pd.read_csv(ROOT / "validation-predictions-template.csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    dec["date_dt"] = pd.to_datetime(dec["date"])

    train["rpm"] = train["posted_rate"] / train["distance"]
    train["hav_miles"] = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    val["hav_miles"] = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )

    # 1. Missing values & duplicates
    missing_summary = {
        "train_test": train.drop(columns=["date_dt", "rpm", "hav_miles"]).isna().sum().to_dict(),
        "validation": val.drop(columns=["date_dt", "hav_miles"]).isna().sum().to_dict(),
        "template": tmpl.isna().sum().to_dict(),
        "december_inputs": dec.drop(columns=["date_dt"]).isna().sum().to_dict(),
    }
    duplicate_summary = {
        "train_duplicate_load_id": int(train["load_id"].duplicated().sum()),
        "train_exact_dup_excl_id": int(
            train.drop(columns=["load_id", "date_dt", "rpm", "hav_miles"]).duplicated().sum()
        ),
        "val_duplicate_load_id": int(val["load_id"].duplicated().sum()),
        "val_exact_dup_excl_id": int(
            val.drop(columns=["load_id", "date_dt", "hav_miles"]).duplicated().sum()
        ),
        "template_matches_val_ids_exact_order": bool(
            (tmpl["load_id"].values == val["load_id"].values).all()
        ),
    }

    # 2. Negative & unusual values
    neg_weight_tr = train[train["weight"] < 0]
    pos_weight_tr = train[train["weight"] > 0]
    null_weight_tr = train[train["weight"].isna()]

    # Compare correlation of weight vs rpm on normal rpm range [1.0, 4.0]
    normal_tr = train[(train["rpm"] >= 1.0) & (train["rpm"] <= 4.0)].copy()
    corr_pos_wt = float(
        normal_tr[normal_tr["weight"] > 0][["weight", "rpm"]].corr().iloc[0, 1]
    )
    corr_neg_wt_raw = float(
        normal_tr[normal_tr["weight"] < 0][["weight", "rpm"]].corr().iloc[0, 1]
    )
    neg_sub = normal_tr[normal_tr["weight"] < 0].copy()
    neg_sub["abs_weight"] = neg_sub["weight"].abs()
    corr_neg_wt_abs = float(neg_sub[["abs_weight", "rpm"]].corr().iloc[0, 1])

    unusual_summary = {
        "train_weight_lt_0_count": int((train["weight"] < 0).sum()),
        "train_weight_eq_0_count": int((train["weight"] == 0).sum()),
        "val_weight_lt_0_count": int((val["weight"] < 0).sum()),
        "val_weight_eq_0_count": int((val["weight"] == 0).sum()),
        "train_neg_weight_rpm_median": float(neg_weight_tr["rpm"].median()),
        "train_pos_weight_rpm_median": float(pos_weight_tr["rpm"].median()),
        "train_null_weight_rpm_median": float(null_weight_tr["rpm"].median()),
        "corr_pos_weight_vs_rpm_normal": corr_pos_wt,
        "corr_neg_weight_raw_vs_rpm_normal": corr_neg_wt_raw,
        "corr_neg_weight_abs_vs_rpm_normal": corr_neg_wt_abs,
        "train_rpm_lt_1_count": int((train["rpm"] < 1.0).sum()),
        "train_rpm_gt_4_count": int((train["rpm"] > 4.0).sum()),
        "train_rpm_gt_5_count": int((train["rpm"] > 5.0).sum()),
        "train_distance_min": float(train["distance"].min()),
        "train_distance_max": float(train["distance"].max()),
        "val_distance_min": float(val["distance"].min()),
        "val_distance_max": float(val["distance"].max()),
        "train_dist_hav_ratio_median": float((train["distance"] / train["hav_miles"]).median()),
        "train_dist_hav_ratio_max": float((train["distance"] / train["hav_miles"]).max()),
        "val_dist_hav_ratio_max": float((val["distance"] / val["hav_miles"]).max()),
    }

    # Check if outliers cluster by equipment, month, or missing/negative weight
    low_rpm = train[train["rpm"] < 1.0]
    high_rpm = train[train["rpm"] > 4.0]
    outlier_breakdown = {
        "low_rpm_count": int(len(low_rpm)),
        "low_rpm_by_equipment": low_rpm["equipment"].value_counts().to_dict(),
        "low_rpm_neg_weight_count": int((low_rpm["weight"] < 0).sum()),
        "low_rpm_null_weight_count": int(low_rpm["weight"].isna().sum()),
        "low_rpm_null_market_count": int(low_rpm["market_index"].isna().sum()),
        "high_rpm_count": int(len(high_rpm)),
        "high_rpm_by_equipment": high_rpm["equipment"].value_counts().to_dict(),
        "high_rpm_neg_weight_count": int((high_rpm["weight"] < 0).sum()),
        "high_rpm_null_weight_count": int(high_rpm["weight"].isna().sum()),
        "high_rpm_null_market_count": int(high_rpm["market_index"].isna().sum()),
    }

    # 3. Target distribution
    target_stats = {
        "posted_rate": {
            "min": float(train["posted_rate"].min()),
            "p01": float(train["posted_rate"].quantile(0.01)),
            "p05": float(train["posted_rate"].quantile(0.05)),
            "p25": float(train["posted_rate"].quantile(0.25)),
            "median": float(train["posted_rate"].median()),
            "mean": float(train["posted_rate"].mean()),
            "p75": float(train["posted_rate"].quantile(0.75)),
            "p95": float(train["posted_rate"].quantile(0.95)),
            "p99": float(train["posted_rate"].quantile(0.99)),
            "max": float(train["posted_rate"].max()),
            "skew": float(train["posted_rate"].skew()),
            "log_skew": float(np.log(train["posted_rate"]).skew()),
        },
        "rpm": {
            "min": float(train["rpm"].min()),
            "p01": float(train["rpm"].quantile(0.01)),
            "p05": float(train["rpm"].quantile(0.05)),
            "median": float(train["rpm"].median()),
            "mean": float(train["rpm"].mean()),
            "p95": float(train["rpm"].quantile(0.95)),
            "p99": float(train["rpm"].quantile(0.99)),
            "max": float(train["rpm"].max()),
        },
        "equipment_summary": {
            eq: {
                f"{col}_{stat}": float(val_stat)
                for (col, stat), val_stat in row.items()
            }
            for eq, row in (
                train.groupby("equipment")[["posted_rate", "rpm", "distance", "weight", "quote_signal"]]
                .agg(["count", "mean", "median"])
                .iterrows()
            )
        },
    }

    # 4. Date trends & seasonality
    train["ym"] = train["date_dt"].dt.to_period("M").astype(str)
    val["ym"] = val["date_dt"].dt.to_period("M").astype(str)
    train["dow"] = train["date_dt"].dt.dayofweek
    val["dow"] = val["date_dt"].dt.dayofweek

    monthly_train = (
        train.groupby("ym")
        .agg(
            rows=("load_id", "count"),
            market_index_mean=("market_index", "mean"),
            quote_signal_mean=("quote_signal", "mean"),
            posted_rate_mean=("posted_rate", "mean"),
            posted_rate_median=("posted_rate", "median"),
            rpm_mean=("rpm", "mean"),
            rpm_median=("rpm", "median"),
        )
        .round(4)
        .to_dict("index")
    )
    monthly_val = (
        val.groupby("ym")
        .agg(
            rows=("load_id", "count"),
            market_index_mean=("market_index", "mean"),
            quote_signal_mean=("quote_signal", "mean"),
            distance_mean=("distance", "mean"),
        )
        .round(4)
        .to_dict("index")
    )
    dow_train = (
        train.groupby("dow")
        .agg(
            rows=("load_id", "count"),
            rpm_mean=("rpm", "mean"),
            rpm_median=("rpm", "median"),
            market_index_mean=("market_index", "mean"),
            quote_signal_mean=("quote_signal", "mean"),
        )
        .round(4)
        .to_dict("index")
    )

    # 5. Unseen categories & coverage
    tr_pickups = set(train["pickup"])
    tr_deliveries = set(train["delivery"])
    tr_lanes = set(zip(train["pickup"], train["delivery"]))
    unseen_pickups = sorted(set(val["pickup"]) - tr_pickups)
    unseen_deliveries = sorted(set(val["delivery"]) - tr_deliveries)
    val_unseen_pickup_rows = int((~val["pickup"].isin(tr_pickups)).sum())
    val_unseen_delivery_rows = int((~val["delivery"].isin(tr_deliveries)).sum())
    val_unseen_either_city_rows = int(
        ((~val["pickup"].isin(tr_pickups)) | (~val["delivery"].isin(tr_deliveries))).sum()
    )
    val_lanes_series = list(zip(val["pickup"], val["delivery"]))
    val_unseen_lane_rows = int(sum(lane not in tr_lanes for lane in val_lanes_series))

    unseen_summary = {
        "train_unique_pickups": int(len(tr_pickups)),
        "train_unique_deliveries": int(len(tr_deliveries)),
        "train_unique_lanes": int(len(tr_lanes)),
        "val_unique_pickups": int(val["pickup"].nunique()),
        "val_unique_deliveries": int(val["delivery"].nunique()),
        "val_unique_lanes": int(len(set(val_lanes_series))),
        "unseen_pickups": unseen_pickups,
        "unseen_deliveries": unseen_deliveries,
        "val_rows_unseen_pickup": val_unseen_pickup_rows,
        "val_rows_unseen_delivery": val_unseen_delivery_rows,
        "val_rows_unseen_either_city": val_unseen_either_city_rows,
        "val_rows_unseen_lane": val_unseen_lane_rows,
        "lexington_to_fw_train_rows": int(
            ((train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")).sum()
        ),
        "lexington_to_fw_val_rows": int(
            ((val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")).sum()
        ),
    }

    # --- Generate Charts ---
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Target & RPM distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)
    axes[0].hist(train["posted_rate"], bins=60, color="#064A56", alpha=0.85)
    axes[0].set_title("Posted Rate ($) Distribution")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")

    axes[1].hist(np.log(train["posted_rate"]), bins=60, color="#1F7A8C", alpha=0.85)
    axes[1].set_title("Log(Posted Rate) Distribution")
    axes[1].set_xlabel("log(posted_rate)")

    axes[2].hist(train["rpm"].clip(0, 6), bins=60, color="#BF4E30", alpha=0.85)
    axes[2].axvline(1.0, color="#222222", linestyle="--", linewidth=1.0, label="RPM = 1.0")
    axes[2].axvline(4.0, color="#222222", linestyle=":", linewidth=1.0, label="RPM = 4.0")
    axes[2].set_title("Rate per Mile ($/mi, clipped at 6)")
    axes[2].set_xlabel("posted_rate / distance")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_target_and_rpm_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Distance & Equipment vs Posted Rate / RPM
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    palette = {"Dry Van": "#064A56", "Reefer": "#D97706", "Flatbed": "#2563EB"}
    sample = train.sample(min(6000, len(train)), random_state=42)
    for eq, grp in sample.groupby("equipment"):
        axes[0].scatter(
            grp["distance"], grp["posted_rate"], s=8, alpha=0.35, label=eq, color=palette[eq]
        )
        axes[1].scatter(
            grp["distance"], grp["rpm"].clip(0, 8), s=8, alpha=0.35, label=eq, color=palette[eq]
        )
    axes[0].set_title("Distance vs Posted Rate by Equipment (6k sample)")
    axes[0].set_xlabel("distance (miles)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Distance vs Rate-per-Mile by Equipment (clipped at $8/mi)")
    axes[1].set_xlabel("distance (miles)")
    axes[1].set_ylabel("posted_rate / distance ($/mi)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_distance_and_equipment_vs_rate.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Weight anomalies & Data Quality overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    axes[0].hist(train["weight"].dropna(), bins=70, color="#064A56", alpha=0.85)
    axes[0].axvline(0, color="#DC2626", linestyle="--", linewidth=1.2, label="weight = 0")
    axes[0].set_title("Train Weight Distribution (lb) Showing Negative Values")
    axes[0].set_xlabel("weight (lb)")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    issues = {
        "Train null weight": int(train["weight"].isna().sum()),
        "Train weight < 0": int((train["weight"] < 0).sum()),
        "Train null market_idx": int(train["market_index"].isna().sum()),
        "Train rpm < 1.0": int((train["rpm"] < 1.0).sum()),
        "Train rpm > 4.0": int((train["rpm"] > 4.0).sum()),
        "Val null weight": int(val["weight"].isna().sum()),
        "Val weight < 0": int((val["weight"] < 0).sum()),
        "Val null market_idx": int(val["market_index"].isna().sum()),
    }
    labels = list(issues.keys())
    counts = list(issues.values())
    colors = ["#064A56"] * 5 + ["#D97706"] * 3
    axes[1].barh(labels[::-1], counts[::-1], color=colors[::-1], alpha=0.88)
    axes[1].set_title("Data Quality Issues Count (Train vs Validation)")
    axes[1].set_xlabel("Row Count")
    for idx, val_c in enumerate(counts[::-1]):
        axes[1].text(val_c + 6, idx, str(val_c), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_weight_and_data_quality.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 4: Temporal trends across Jan-Dec 2025 (train + validation)
    daily_tr = train.groupby("date_dt").agg(
        rpm_med=("rpm", "median"),
        market_mean=("market_index", "mean"),
        quote_mean=("quote_signal", "mean"),
        count=("load_id", "count"),
    )
    daily_va = val.groupby("date_dt").agg(
        market_mean=("market_index", "mean"),
        quote_mean=("quote_signal", "mean"),
        count=("load_id", "count"),
    )

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, dpi=160)
    axes[0].plot(daily_tr.index, daily_tr["rpm_med"], color="#064A56", linewidth=1.2, label="Train daily median RPM")
    axes[0].plot(daily_tr.index, daily_tr["quote_mean"], color="#2563EB", linewidth=1.0, alpha=0.7, label="Train daily mean quote_signal")
    axes[0].plot(daily_va.index, daily_va["quote_mean"], color="#D97706", linewidth=1.2, label="Val daily mean quote_signal")
    axes[0].axvline(pd.Timestamp("2025-11-01"), color="#DC2626", linestyle="--", linewidth=1.2, label="Train/Val split (2025-11-01)")
    axes[0].set_title("Daily Median RPM & Quote Signal Across 2025")
    axes[0].set_ylabel("$/mile")
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].plot(daily_tr.index, daily_tr["market_mean"], color="#064A56", linewidth=1.2, label="Train market_index")
    axes[1].plot(daily_va.index, daily_va["market_mean"], color="#D97706", linewidth=1.2, label="Val market_index")
    axes[1].axvline(pd.Timestamp("2025-11-01"), color="#DC2626", linestyle="--", linewidth=1.2)
    axes[1].set_title("Daily Mean Market Index (Regime Shift Across 2025)")
    axes[1].set_ylabel("market_index")
    axes[1].legend(fontsize=8)

    axes[2].plot(daily_tr.index, daily_tr["count"], color="#064A56", linewidth=1.1, label="Train daily load count")
    axes[2].plot(daily_va.index, daily_va["count"], color="#D97706", linewidth=1.1, label="Val daily load count")
    axes[2].axvline(pd.Timestamp("2025-11-01"), color="#DC2626", linestyle="--", linewidth=1.2)
    axes[2].set_title("Daily Load Volume Across 2025")
    axes[2].set_ylabel("Loads / day")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_temporal_trends_and_regime_shift.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 5: Day-of-week & Equipment RPM boxplots
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_medians = [train[train["dow"] == d]["rpm"].median() for d in range(7)]
    dow_means = [train[train["dow"] == d]["rpm"].mean() for d in range(7)]
    x = np.arange(7)
    axes[0].plot(x, dow_medians, marker="o", color="#064A56", label="Median RPM")
    axes[0].plot(x, dow_means, marker="s", color="#D97706", label="Mean RPM")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dow_names)
    axes[0].set_title("Day-of-Week Effect on Rate-per-Mile")
    axes[0].set_ylabel("$/mile")
    axes[0].legend(fontsize=8)

    eq_groups = [normal_tr[normal_tr["equipment"] == eq]["rpm"].values for eq in ["Dry Van", "Reefer", "Flatbed"]]
    axes[1].boxplot(eq_groups, tick_labels=["Dry Van", "Reefer", "Flatbed"], showfliers=False)
    axes[1].set_title("Rate-per-Mile by Equipment (Normal RPM 1-4)")
    axes[1].set_ylabel("$/mile")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_day_of_week_and_equipment.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 6: quote_signal vs RPM & Unseen validation breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    norm_sample = normal_tr.sample(min(5000, len(normal_tr)), random_state=42)
    axes[0].scatter(norm_sample["quote_signal"], norm_sample["rpm"], s=8, alpha=0.25, color="#064A56")
    axes[0].plot([1.0, 3.5], [1.0, 3.5], color="#DC2626", linestyle="--", linewidth=1.1, label="y = x")
    axes[0].set_title("quote_signal vs Actual RPM (Normal RPM Sample)")
    axes[0].set_xlabel("quote_signal")
    axes[0].set_ylabel("posted_rate / distance ($/mi)")
    axes[0].legend(fontsize=8)

    cov_labels = [
        "Seen lane",
        "Unseen lane\n(seen cities)",
        "Unseen pickup\nor delivery city",
    ]
    seen_lane_cnt = len(val) - val_unseen_lane_rows
    unseen_lane_seen_cities_cnt = val_unseen_lane_rows - val_unseen_either_city_rows
    cov_counts = [seen_lane_cnt, unseen_lane_seen_cities_cnt, val_unseen_either_city_rows]
    axes[1].bar(cov_labels, cov_counts, color=["#064A56", "#2563EB", "#D97706"], alpha=0.88)
    axes[1].set_title("Validation Set Coverage (12,000 Loads)")
    axes[1].set_ylabel("Number of Loads")
    for idx, c in enumerate(cov_counts):
        axes[1].text(idx, c + 120, f"{c}\n({c/len(val)*100:.1f}%)", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(cov_counts) * 1.18)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "06_quote_signal_and_unseen_coverage.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "shapes": {
            "train_test": list(train.drop(columns=["date_dt", "rpm", "hav_miles", "ym", "dow"]).shape),
            "validation": list(val.drop(columns=["date_dt", "hav_miles", "ym", "dow"]).shape),
            "template": list(tmpl.shape),
            "december_inputs": list(dec.drop(columns=["date_dt"]).shape),
        },
        "missing_values": missing_summary,
        "duplicates": duplicate_summary,
        "unusual_values": unusual_summary,
        "outlier_breakdown": outlier_breakdown,
        "target_stats": target_stats,
        "monthly_train": monthly_train,
        "monthly_val": monthly_val,
        "dow_train": dow_train,
        "unseen_categories": unseen_summary,
    }

    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print("EDA completed successfully. Summary saved to outputs/eda_summary.json")
    print("Charts generated:", sorted(p.name for p in CHART_DIR.glob("*.png")))
