"""Phase 5 final model training and prediction generation.

Trains the selected Ensemble_LGBM_CatBoost_XGB model on the complete
eligible train-test.csv dataset using the validated Phase 4 pipeline,
saves reusable artifacts under artifacts/, and generates separate prediction
outputs under outputs/. Does not modify any original assessment files.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import FreightFeaturePipeline
from src.train_experiments import NativeLGBMModel, NativeXGBModel

OUT_DIR = ROOT / "outputs"
ARTIFACT_DIR = ROOT / "artifacts"


def build_selected_models() -> Dict[str, Any]:
    """Instantiate the three diverse GBDT models from the Phase 4 ensemble."""
    return {
        "XGBoost_GBDT": NativeXGBModel(
            params={
                "objective": "reg:squarederror",
                "learning_rate": 0.03,
                "max_depth": 7,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "min_child_weight": 20,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
                "tree_method": "hist",
                "seed": 42,
                "nthread": -1,
            },
            num_boost_round=700,
        ),
        "LightGBM_GBDT": NativeLGBMModel(
            params={
                "objective": "regression",
                "learning_rate": 0.03,
                "num_leaves": 63,
                "min_child_samples": 25,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.85,
                "lambda_l1": 0.5,
                "lambda_l2": 1.0,
                "seed": 42,
                "n_jobs": -1,
                "verbosity": -1,
            },
            num_boost_round=700,
        ),
        "CatBoost_GBDT": CatBoostRegressor(
            iterations=900,
            learning_rate=0.04,
            depth=7,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
        ),
    }


def predict_ensemble_rate(
    bundle: Dict[str, Any], df: pd.DataFrame
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Predict USD load rate using the saved pipeline and equal-weight ensemble."""
    pipeline: FreightFeaturePipeline = bundle["pipeline"]
    models: Dict[str, Any] = bundle["models"]
    X = pipeline.transform(df)
    dist = pd.to_numeric(df["distance"], errors="raise").to_numpy(dtype=float)

    component_rates: Dict[str, np.ndarray] = {}
    for name, model in models.items():
        pred_rpm = np.asarray(model.predict(X), dtype=float)
        component_rates[name] = np.maximum(pred_rpm * dist, 1.0)

    blended_rate = np.mean(list(component_rates.values()), axis=0)
    return np.round(np.maximum(blended_rate, 1.0), 2), component_rates


def summarize_series(values: np.ndarray) -> Dict[str, float]:
    """Compute descriptive summary statistics for predicted rates."""
    return {
        "count": int(len(values)),
        "min": round(float(np.min(values)), 2),
        "p05": round(float(np.percentile(values, 5)), 2),
        "p25": round(float(np.percentile(values, 25)), 2),
        "median": round(float(np.median(values)), 2),
        "mean": round(float(np.mean(values)), 2),
        "p75": round(float(np.percentile(values, 75)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
        "max": round(float(np.max(values)), 2),
        "std": round(float(np.std(values)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(ROOT / "train-test.csv")
    val_df = pd.read_csv(ROOT / "validation.csv")
    tmpl_df = pd.read_csv(ROOT / "validation-predictions-template.csv")
    dec_df = pd.read_csv(ROOT / "december-chart-inputs.csv")

    if not (tmpl_df["load_id"].values == val_df["load_id"].values).all():
        raise ValueError("Template load_id ordering does not match validation.csv")

    # Fit preprocessing strictly on train-test.csv
    pipeline = FreightFeaturePipeline(
        include_quote_signal=False,
        include_market_index=True,
        include_city_target_enc=False,
    ).fit(train_df)

    X_train_all = pipeline.transform(train_df)
    y_rate_all = train_df["posted_rate"].to_numpy(dtype=float)
    rpm_all = y_rate_all / train_df["distance"].to_numpy(dtype=float)

    # Apply validated Phase 4 training-only RPM outlier filter
    eligible_mask = (rpm_all >= 1.0) & (rpm_all <= 4.0)
    X_train_fit = X_train_all.loc[eligible_mask]
    rpm_train_fit = rpm_all[eligible_mask]

    models = build_selected_models()
    fit_timings: Dict[str, float] = {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train_fit, rpm_train_fit)
        fit_timings[name] = round(time.perf_counter() - t0, 2)
        print(f"Trained {name} on {len(X_train_fit):,} eligible rows in {fit_timings[name]:.2f}s")

    training_metadata = {
        "selected_model": "Ensemble_LGBM_CatBoost_XGB",
        "target_formulation": "rpm = posted_rate / distance; predicted_rate = mean(pred_rpm) * distance",
        "train_date_range": f"{train_df['date'].min()} to {train_df['date'].max()}",
        "total_train_rows": int(len(train_df)),
        "eligible_train_rows": int(eligible_mask.sum()),
        "excluded_outlier_rows": int((~eligible_mask).sum()),
        "outlier_filter_rule": "1.0 <= (posted_rate / distance) <= 4.0 (training-only)",
        "include_quote_signal": False,
        "include_market_index": True,
        "include_city_target_enc": False,
        "feature_count": int(len(pipeline.feature_names_)),
        "feature_names": pipeline.feature_names_,
        "fit_seconds": fit_timings,
    }

    bundle = {
        "pipeline": pipeline,
        "models": models,
        "weights": {name: 1.0 / len(models) for name in models},
        "metadata": training_metadata,
    }
    bundle_path = ARTIFACT_DIR / "final_model_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"Saved final model bundle to {bundle_path}")

    # Generate validation predictions (12,000 rows, preserving template ID order)
    val_preds, val_comp = predict_ensemble_rate(bundle, val_df)
    val_out = tmpl_df[["load_id"]].copy()
    val_out["predicted_rate"] = val_preds
    val_out_path = OUT_DIR / "validation_predictions.csv"
    val_out.to_csv(val_out_path, index=False)
    print(f"Saved validation predictions to {val_out_path} ({len(val_out):,} rows)")

    # Generate December chart predictions (31 rows, preserving all 6 original columns)
    dec_preds, dec_comp = predict_ensemble_rate(bundle, dec_df)
    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = dec_preds
    dec_out_path = OUT_DIR / "december_predictions.csv"
    dec_out.to_csv(dec_out_path, index=False)
    print(f"Saved December predictions to {dec_out_path} ({len(dec_out)} rows)")

    # Record rich prediction statistics (saved into phase5_train_stats.json for verification merger)
    tr_pickups = set(train_df["pickup"])
    tr_deliveries = set(train_df["delivery"])
    unseen_city_mask = (~val_df["pickup"].isin(tr_pickups)) | (~val_df["delivery"].isin(tr_deliveries))

    val_df_eval = val_df.copy()
    val_df_eval["predicted_rate"] = val_preds
    val_df_eval["pred_rpm"] = val_preds / val_df_eval["distance"]

    eq_stats = {
        str(eq): summarize_series(grp["predicted_rate"].to_numpy())
        for eq, grp in val_df_eval.groupby("equipment")
    }
    component_val_means = {
        name: round(float(np.mean(vals)), 2) for name, vals in val_comp.items()
    }
    component_dec_means = {
        name: round(float(np.mean(vals)), 2) for name, vals in dec_comp.items()
    }

    stats_payload = {
        "training": training_metadata,
        "validation_predictions": {
            "overall": summarize_series(val_preds),
            "pred_rpm": {
                "min": round(float(val_df_eval["pred_rpm"].min()), 4),
                "median": round(float(val_df_eval["pred_rpm"].median()), 4),
                "mean": round(float(val_df_eval["pred_rpm"].mean()), 4),
                "max": round(float(val_df_eval["pred_rpm"].max()), 4),
            },
            "by_equipment": eq_stats,
            "seen_cities_rows": int((~unseen_city_mask).sum()),
            "seen_cities_mean_rate": round(float(val_preds[~unseen_city_mask].mean()), 2),
            "unseen_cities_rows": int(unseen_city_mask.sum()),
            "unseen_cities_mean_rate": round(float(val_preds[unseen_city_mask].mean()), 2),
            "component_model_mean_rates": component_val_means,
        },
        "december_predictions": {
            "overall": summarize_series(dec_preds),
            "component_model_mean_rates": component_dec_means,
            "daily_predictions": [
                {
                    "date": str(row["date"]),
                    "predicted_rate": float(row["predicted_rate"]),
                    "rpm": round(float(row["predicted_rate"] / row["distance"]), 4),
                }
                for _, row in dec_out.iterrows()
            ],
        },
    }
    with open(OUT_DIR / "phase5_summary.json", "w", encoding="utf-8") as fh:
        json.dump(stats_payload, fh, indent=2)
    print(f"Saved training & prediction summary to {OUT_DIR / 'phase5_summary.json'}")


if __name__ == "__main__":
    main()
