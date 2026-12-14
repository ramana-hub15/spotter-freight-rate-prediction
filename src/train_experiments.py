"""Phase 4 controlled validation, feature ablation, and model comparison.

Trains and evaluates models exclusively on train-test.csv using strict
chronological splits and an unseen-city stress test. Uses native LightGBM,
XGBoost, CatBoost, and SciPy/NumPy Ridge wrappers (avoiding blocked sklearn
Cython extensions under Windows Application Control).

Does NOT generate final predictions for validation.csv or december-chart-inputs.csv.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy import linalg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import FreightFeaturePipeline

OUT_DIR = ROOT / "outputs"
ARTIFACT_DIR = ROOT / "artifacts"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R^2 in USD."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


@dataclass
class RidgeModel:
    """Standardized Ridge Regression solved via SciPy linear algebra."""

    alpha: float = 10.0
    mean_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None
    intercept_: float = 0.0
    coef_: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RidgeModel":
        arr = X.to_numpy(dtype=float)
        self.mean_ = np.mean(arr, axis=0)
        scale = np.std(arr, axis=0)
        scale[scale < 1e-12] = 1.0
        self.scale_ = scale
        Z = (arr - self.mean_) / self.scale_
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        gram = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.coef_ = linalg.solve(gram, Z.T @ yc, assume_a="pos")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        arr = X.to_numpy(dtype=float)
        Z = (arr - self.mean_) / self.scale_
        return self.intercept_ + Z @ self.coef_


@dataclass
class NativeLGBMModel:
    """Wrapper around native lightgbm.train (supports GBDT, Huber/L1, and RF mode)."""

    params: Dict[str, Any]
    num_boost_round: int = 500
    booster_: Optional[lgb.Booster] = None
    feature_names_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NativeLGBMModel":
        self.feature_names_ = list(X.columns)
        dtrain = lgb.Dataset(X.to_numpy(dtype=float), label=np.asarray(y, dtype=float), feature_name=self.feature_names_)
        self.booster_ = lgb.train(self.params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(X.to_numpy(dtype=float)), dtype=float)

    def feature_importances(self) -> Dict[str, float]:
        vals = self.booster_.feature_importance(importance_type="split")
        return {name: float(val) for name, val in zip(self.feature_names_ or [], vals)}


@dataclass
class NativeXGBModel:
    """Wrapper around native xgboost.train (supports GBDT and RF mode)."""

    params: Dict[str, Any]
    num_boost_round: int = 500
    booster_: Optional[xgb.Booster] = None
    feature_names_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NativeXGBModel":
        self.feature_names_ = list(X.columns)
        dtrain = xgb.DMatrix(X.to_numpy(dtype=float), label=np.asarray(y, dtype=float), feature_names=self.feature_names_)
        self.booster_ = xgb.train(self.params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(X.to_numpy(dtype=float), feature_names=self.feature_names_)
        return np.asarray(self.booster_.predict(dtest), dtype=float)


def make_splits(df: pd.DataFrame) -> Dict[str, Any]:
    """Define chronological holdout, expanding temporal CV, and unseen-city split."""
    dates = df["date"]

    holdout = {
        "name": "holdout_sep_oct",
        "train_idx": dates <= "2025-08-31",
        "val_idx": dates >= "2025-09-01",
        "train_range": "2025-01-01 to 2025-08-31",
        "val_range": "2025-09-01 to 2025-10-31",
    }

    expanding_folds = [
        {
            "fold": "fold_1_jul",
            "train_idx": dates <= "2025-06-30",
            "val_idx": (dates >= "2025-07-01") & (dates <= "2025-07-31"),
            "train_range": "2025-01-01 to 2025-06-30",
            "val_range": "2025-07-01 to 2025-07-31",
        },
        {
            "fold": "fold_2_aug",
            "train_idx": dates <= "2025-07-31",
            "val_idx": (dates >= "2025-08-01") & (dates <= "2025-08-31"),
            "train_range": "2025-01-01 to 2025-07-31",
            "val_range": "2025-08-01 to 2025-08-31",
        },
        {
            "fold": "fold_3_sep_oct",
            "train_idx": dates <= "2025-08-31",
            "val_idx": dates >= "2025-09-01",
            "train_range": "2025-01-01 to 2025-08-31",
            "val_range": "2025-09-01 to 2025-10-31",
        },
    ]

    rng = np.random.default_rng(42)
    all_cities = sorted(df["pickup"].unique())
    held_out_cities = sorted(rng.choice(all_cities, size=8, replace=False).tolist())
    unseen_mask = df["pickup"].isin(held_out_cities) | df["delivery"].isin(held_out_cities)

    unseen_city_split = {
        "name": "unseen_city_temporal_split",
        "held_out_cities": held_out_cities,
        "train_idx": (dates <= "2025-08-31") & (~unseen_mask),
        "val_idx": dates >= "2025-09-01",
        "val_unseen_mask": unseen_mask[dates >= "2025-09-01"].to_numpy(),
    }

    return {
        "holdout": holdout,
        "expanding": expanding_folds,
        "unseen_city": unseen_city_split,
    }


def fit_predict_target_mode(
    estimator_fn: Callable[[], Any],
    X_tr: pd.DataFrame,
    df_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    df_va: pd.DataFrame,
    target_mode: str = "rpm",
    filter_train_rpm_outliers: bool = True,
) -> Tuple[np.ndarray, Any]:
    """Fit estimator under a target formulation and return USD predictions."""
    y_tr_rate = df_tr["posted_rate"].to_numpy()
    dist_tr = df_tr["distance"].to_numpy()
    dist_va = df_va["distance"].to_numpy()
    rpm_tr = y_tr_rate / dist_tr

    if filter_train_rpm_outliers:
        keep = (rpm_tr >= 1.0) & (rpm_tr <= 4.0)
        X_fit = X_tr.loc[keep]
        y_fit_rate = y_tr_rate[keep]
        rpm_fit = rpm_tr[keep]
    else:
        X_fit = X_tr
        y_fit_rate = y_tr_rate
        rpm_fit = rpm_tr

    model = estimator_fn()
    if target_mode == "rate":
        model.fit(X_fit, y_fit_rate)
        preds = np.asarray(model.predict(X_va), dtype=float)
    elif target_mode == "log_rate":
        model.fit(X_fit, np.log(y_fit_rate))
        preds = np.exp(np.asarray(model.predict(X_va), dtype=float))
    elif target_mode == "rpm":
        model.fit(X_fit, rpm_fit)
        preds = np.asarray(model.predict(X_va), dtype=float) * dist_va
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    return np.maximum(preds, 1.0), model


def make_lgb_ablation_fn(objective: str = "regression") -> Callable[[], NativeLGBMModel]:
    """Fast, consistent LightGBM builder for controlled feature ablations."""
    return lambda: NativeLGBMModel(
        params={
            "objective": objective,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 30,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "seed": 42,
            "n_jobs": -1,
            "verbosity": -1,
        },
        num_boost_round=400,
    )


def run_feature_ablations(df: pd.DataFrame, splits: Dict[str, Any]) -> Dict[str, Any]:
    """Run controlled ablations for quote_signal, market_index, city encoding, and target modes."""
    lgb_fn = make_lgb_ablation_fn("regression")
    lgb_l1_fn = make_lgb_ablation_fn("regression_l1")
    lgb_huber_fn = make_lgb_ablation_fn("huber")

    # 1. quote_signal ablation across expanding temporal folds + simulated noise on Sep-Oct
    quote_ablation: Dict[str, Any] = {"expanding_folds": {}, "simulated_noise_holdout": {}}
    for include_qs in [False, True]:
        tag = "with_quote_signal" if include_qs else "without_quote_signal"
        fold_res = {}
        for fold in splits["expanding"]:
            df_tr = df.loc[fold["train_idx"]]
            df_va = df.loc[fold["val_idx"]]
            pipe = FreightFeaturePipeline(include_quote_signal=include_qs, include_market_index=True).fit(df_tr)
            X_tr = pipe.transform(df_tr)
            X_va = pipe.transform(df_va)
            preds, _ = fit_predict_target_mode(lgb_fn, X_tr, df_tr, X_va, df_va, target_mode="rpm")
            fold_res[fold["fold"]] = compute_metrics(df_va["posted_rate"].to_numpy(), preds)
        quote_ablation["expanding_folds"][tag] = fold_res

    hold = splits["holdout"]
    df_tr_h = df.loc[hold["train_idx"]]
    df_va_h = df.loc[hold["val_idx"]].copy()
    rng = np.random.default_rng(42)
    df_va_noisy = df_va_h.copy()
    df_va_noisy["quote_signal"] = rng.normal(loc=2.05, scale=0.22, size=len(df_va_noisy))

    for label, use_qs, va_frame in [
        ("without_quote_signal", False, df_va_h),
        ("with_quote_signal_actual_sep_oct", True, df_va_h),
        ("with_quote_signal_val_noise_sim", True, df_va_noisy),
    ]:
        pipe = FreightFeaturePipeline(include_quote_signal=use_qs, include_market_index=True).fit(df_tr_h)
        preds, _ = fit_predict_target_mode(
            lgb_fn, pipe.transform(df_tr_h), df_tr_h, pipe.transform(va_frame), va_frame, target_mode="rpm"
        )
        quote_ablation["simulated_noise_holdout"][label] = compute_metrics(
            va_frame["posted_rate"].to_numpy(), preds
        )

    # 2. Target mode & outlier filtering ablation on holdout_sep_oct (evaluated on RAW validation!)
    pipe_base = FreightFeaturePipeline(include_quote_signal=False, include_market_index=True).fit(df_tr_h)
    X_tr_b = pipe_base.transform(df_tr_h)
    X_va_b = pipe_base.transform(df_va_h)
    y_va_raw = df_va_h["posted_rate"].to_numpy()
    va_rpm_raw = y_va_raw / df_va_h["distance"].to_numpy()
    norm_mask = (va_rpm_raw >= 1.0) & (va_rpm_raw <= 4.0)

    target_ablation = {}
    for t_mode in ["rate", "log_rate", "rpm"]:
        for filt in [False, True]:
            key = f"target_{t_mode}__train_filter_{filt}"
            preds, _ = fit_predict_target_mode(
                lgb_fn, X_tr_b, df_tr_h, X_va_b, df_va_h, target_mode=t_mode, filter_train_rpm_outliers=filt
            )
            target_ablation[key] = {
                "all_val_rows": compute_metrics(y_va_raw, preds),
                "normal_rpm_val_rows": compute_metrics(y_va_raw[norm_mask], preds[norm_mask]),
            }

    for loss_tag, fn in [("l1", lgb_l1_fn), ("huber", lgb_huber_fn)]:
        preds_rob, _ = fit_predict_target_mode(
            fn, X_tr_b, df_tr_h, X_va_b, df_va_h, target_mode="rpm", filter_train_rpm_outliers=False
        )
        target_ablation[f"target_rpm_{loss_tag}_loss__train_filter_False"] = {
            "all_val_rows": compute_metrics(y_va_raw, preds_rob),
            "normal_rpm_val_rows": compute_metrics(y_va_raw[norm_mask], preds_rob[norm_mask]),
        }

    # 3. December-schema compatibility & market_index ablation on holdout_sep_oct
    df_va_dec_schema = df_va_h.drop(
        columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"]
    )
    dec_ablation = {}
    preds_full, _ = fit_predict_target_mode(lgb_fn, X_tr_b, df_tr_h, X_va_b, df_va_h, target_mode="rpm")
    dec_ablation["full_schema_with_market_index"] = compute_metrics(y_va_raw, preds_full)

    X_va_dec = pipe_base.transform(df_va_dec_schema)
    preds_dec_inf, _ = fit_predict_target_mode(lgb_fn, X_tr_b, df_tr_h, X_va_dec, df_va_dec_schema, target_mode="rpm")
    dec_ablation["same_model_on_december_schema"] = compute_metrics(y_va_raw, preds_dec_inf)

    pipe_nomkt = FreightFeaturePipeline(include_quote_signal=False, include_market_index=False).fit(df_tr_h)
    preds_nomkt, _ = fit_predict_target_mode(
        lgb_fn,
        pipe_nomkt.transform(df_tr_h),
        df_tr_h,
        pipe_nomkt.transform(df_va_dec_schema),
        df_va_dec_schema,
        target_mode="rpm",
    )
    dec_ablation["model_without_market_index"] = compute_metrics(y_va_raw, preds_nomkt)

    # 4. City target encoding vs spatial-only coordinates on unseen_city_temporal_split
    uc = splits["unseen_city"]
    df_tr_uc = df.loc[uc["train_idx"]]
    df_va_uc = df.loc[uc["val_idx"]]
    y_va_uc = df_va_uc["posted_rate"].to_numpy()
    u_mask = uc["val_unseen_mask"]

    city_enc_ablation = {}
    for use_enc in [False, True]:
        tag = "spatial_plus_city_enc" if use_enc else "spatial_coords_only"
        p_uc = FreightFeaturePipeline(
            include_quote_signal=False, include_market_index=True, include_city_target_enc=use_enc
        ).fit(df_tr_uc)
        preds_uc, _ = fit_predict_target_mode(
            lgb_fn, p_uc.transform(df_tr_uc), df_tr_uc, p_uc.transform(df_va_uc), df_va_uc, target_mode="rpm"
        )
        city_enc_ablation[tag] = {
            "overall": compute_metrics(y_va_uc, preds_uc),
            "unseen_cities_only": compute_metrics(y_va_uc[u_mask], preds_uc[u_mask]),
            "seen_cities_only": compute_metrics(y_va_uc[~u_mask], preds_uc[~u_mask]),
        }

    return {
        "quote_signal_ablation": quote_ablation,
        "target_and_outlier_ablation": target_ablation,
        "december_schema_and_market_index": dec_ablation,
        "unseen_city_encoding_ablation": city_enc_ablation,
    }


def evaluate_models(df: pd.DataFrame, splits: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare baseline and candidate regression models across all validation splits."""
    candidates: List[Tuple[str, Callable[[], Any]]] = [
        ("Ridge_Regression", lambda: RidgeModel(alpha=25.0)),
        (
            "Random_Forest_LGBM",
            lambda: NativeLGBMModel(
                params={
                    "objective": "regression",
                    "boosting_type": "rf",
                    "bagging_freq": 1,
                    "bagging_fraction": 0.75,
                    "feature_fraction": 0.70,
                    "num_leaves": 127,
                    "min_child_samples": 15,
                    "seed": 42,
                    "n_jobs": -1,
                    "verbosity": -1,
                },
                num_boost_round=250,
            ),
        ),
        (
            "Random_Forest_XGB",
            lambda: NativeXGBModel(
                params={
                    "objective": "reg:squarederror",
                    "num_parallel_tree": 200,
                    "max_depth": 12,
                    "subsample": 0.75,
                    "colsample_bynode": 0.70,
                    "min_child_weight": 10,
                    "learning_rate": 1.0,
                    "tree_method": "hist",
                    "seed": 42,
                    "nthread": -1,
                },
                num_boost_round=1,
            ),
        ),
        (
            "LightGBM_GBDT",
            lambda: NativeLGBMModel(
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
        ),
        (
            "XGBoost_GBDT",
            lambda: NativeXGBModel(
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
        ),
        (
            "CatBoost_GBDT",
            lambda: CatBoostRegressor(
                iterations=900,
                learning_rate=0.04,
                depth=7,
                l2_leaf_reg=5.0,
                random_seed=42,
                verbose=0,
            ),
        ),
    ]

    comparison_rows: List[Dict[str, Any]] = []
    detailed_metrics: Dict[str, Any] = {"models": {}}

    hold = splits["holdout"]
    df_tr_h = df.loc[hold["train_idx"]]
    df_va_h = df.loc[hold["val_idx"]]
    y_va_h = df_va_h["posted_rate"].to_numpy()
    va_rpm_h = y_va_h / df_va_h["distance"].to_numpy()
    norm_mask_h = (va_rpm_h >= 1.0) & (va_rpm_h <= 4.0)

    def run_baseline(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> np.ndarray:
        rpm_tr = tr_df["posted_rate"] / tr_df["distance"]
        eq_med = rpm_tr.groupby(tr_df["equipment"]).median().to_dict()
        glob_med = float(rpm_tr.median())
        pred_rpm = va_df["equipment"].map(eq_med).fillna(glob_med).to_numpy()
        return pred_rpm * va_df["distance"].to_numpy()

    b_hold = compute_metrics(y_va_h, run_baseline(df_tr_h, df_va_h))
    b_hold_norm = compute_metrics(y_va_h[norm_mask_h], run_baseline(df_tr_h, df_va_h)[norm_mask_h])
    b_exp = [
        compute_metrics(df.loc[f["val_idx"], "posted_rate"].to_numpy(), run_baseline(df.loc[f["train_idx"]], df.loc[f["val_idx"]]))
        for f in splits["expanding"]
    ]
    uc = splits["unseen_city"]
    b_uc_preds = run_baseline(df.loc[uc["train_idx"]], df.loc[uc["val_idx"]])
    b_uc_unseen = compute_metrics(df.loc[uc["val_idx"], "posted_rate"].to_numpy()[uc["val_unseen_mask"]], b_uc_preds[uc["val_unseen_mask"]])

    comparison_rows.append(
        {
            "model": "Baseline_Equipment_Median_RPM",
            "holdout_mae": round(b_hold["mae"], 3),
            "holdout_rmse": round(b_hold["rmse"], 3),
            "holdout_r2": round(b_hold["r2"], 5),
            "holdout_normal_mae": round(b_hold_norm["mae"], 3),
            "holdout_normal_rmse": round(b_hold_norm["rmse"], 3),
            "expanding_cv_mae_mean": round(float(np.mean([m["mae"] for m in b_exp])), 3),
            "expanding_cv_rmse_mean": round(float(np.mean([m["rmse"] for m in b_exp])), 3),
            "expanding_cv_r2_mean": round(float(np.mean([m["r2"] for m in b_exp])), 5),
            "unseen_city_mae": round(b_uc_unseen["mae"], 3),
            "unseen_city_rmse": round(b_uc_unseen["rmse"], 3),
            "unseen_city_r2": round(b_uc_unseen["r2"], 5),
            "fit_seconds_holdout": 0.01,
        }
    )
    detailed_metrics["models"]["Baseline_Equipment_Median_RPM"] = {
        "holdout": b_hold,
        "holdout_normal_rpm": b_hold_norm,
        "expanding_folds": b_exp,
        "unseen_city_subset": b_uc_unseen,
    }

    holdout_preds_store: Dict[str, np.ndarray] = {}
    exp_preds_store: Dict[str, List[np.ndarray]] = {}
    uc_preds_store: Dict[str, np.ndarray] = {}
    fitted_holdout_artifacts: Dict[str, Any] = {}

    pipe_hold = FreightFeaturePipeline(include_quote_signal=False, include_market_index=True).fit(df_tr_h)
    X_tr_hold = pipe_hold.transform(df_tr_h)
    X_va_hold = pipe_hold.transform(df_va_h)

    exp_matrices = []
    for f in splits["expanding"]:
        dtr = df.loc[f["train_idx"]]
        dva = df.loc[f["val_idx"]]
        p = FreightFeaturePipeline(include_quote_signal=False, include_market_index=True).fit(dtr)
        exp_matrices.append((f["fold"], dtr, p.transform(dtr), dva, p.transform(dva)))

    dtr_uc = df.loc[uc["train_idx"]]
    dva_uc = df.loc[uc["val_idx"]]
    p_uc = FreightFeaturePipeline(include_quote_signal=False, include_market_index=True).fit(dtr_uc)
    X_tr_uc = p_uc.transform(dtr_uc)
    X_va_uc = p_uc.transform(dva_uc)

    for name, est_fn in candidates:
        t0 = time.perf_counter()
        h_preds, h_model = fit_predict_target_mode(
            est_fn, X_tr_hold, df_tr_h, X_va_hold, df_va_h, target_mode="rpm", filter_train_rpm_outliers=True
        )
        fit_secs = time.perf_counter() - t0
        holdout_preds_store[name] = h_preds
        fitted_holdout_artifacts[name] = (pipe_hold, h_model)

        h_metrics = compute_metrics(y_va_h, h_preds)
        h_norm_metrics = compute_metrics(y_va_h[norm_mask_h], h_preds[norm_mask_h])

        exp_fold_metrics = {}
        exp_preds_store[name] = []
        for fold_name, dtr, xtr, dva, xva in exp_matrices:
            f_preds, _ = fit_predict_target_mode(
                est_fn, xtr, dtr, xva, dva, target_mode="rpm", filter_train_rpm_outliers=True
            )
            exp_preds_store[name].append(f_preds)
            exp_fold_metrics[fold_name] = compute_metrics(dva["posted_rate"].to_numpy(), f_preds)

        uc_preds, _ = fit_predict_target_mode(
            est_fn, X_tr_uc, dtr_uc, X_va_uc, dva_uc, target_mode="rpm", filter_train_rpm_outliers=True
        )
        uc_preds_store[name] = uc_preds
        y_uc = dva_uc["posted_rate"].to_numpy()
        u_mask = uc["val_unseen_mask"]
        uc_overall = compute_metrics(y_uc, uc_preds)
        uc_unseen = compute_metrics(y_uc[u_mask], uc_preds[u_mask])
        uc_seen = compute_metrics(y_uc[~u_mask], uc_preds[~u_mask])

        exp_vals = list(exp_fold_metrics.values())
        comparison_rows.append(
            {
                "model": name,
                "holdout_mae": round(h_metrics["mae"], 3),
                "holdout_rmse": round(h_metrics["rmse"], 3),
                "holdout_r2": round(h_metrics["r2"], 5),
                "holdout_normal_mae": round(h_norm_metrics["mae"], 3),
                "holdout_normal_rmse": round(h_norm_metrics["rmse"], 3),
                "expanding_cv_mae_mean": round(float(np.mean([m["mae"] for m in exp_vals])), 3),
                "expanding_cv_rmse_mean": round(float(np.mean([m["rmse"] for m in exp_vals])), 3),
                "expanding_cv_r2_mean": round(float(np.mean([m["r2"] for m in exp_vals])), 5),
                "unseen_city_mae": round(uc_unseen["mae"], 3),
                "unseen_city_rmse": round(uc_unseen["rmse"], 3),
                "unseen_city_r2": round(uc_unseen["r2"], 5),
                "fit_seconds_holdout": round(fit_secs, 2),
            }
        )
        detailed_metrics["models"][name] = {
            "holdout": h_metrics,
            "holdout_normal_rpm": h_norm_metrics,
            "expanding_folds": exp_fold_metrics,
            "unseen_city_overall": uc_overall,
            "unseen_city_subset": uc_unseen,
            "seen_city_subset": uc_seen,
        }

    # Test equal-weight ensemble of the 3 diverse GBDT families
    top3 = ["LightGBM_GBDT", "CatBoost_GBDT", "XGBoost_GBDT"]
    ens_hold = np.mean([holdout_preds_store[m] for m in top3], axis=0)
    ens_h_metrics = compute_metrics(y_va_h, ens_hold)
    ens_h_norm = compute_metrics(y_va_h[norm_mask_h], ens_hold[norm_mask_h])

    ens_exp_metrics = {}
    for idx, (fold_name, _, _, dva, _) in enumerate(exp_matrices):
        ens_f = np.mean([exp_preds_store[m][idx] for m in top3], axis=0)
        ens_exp_metrics[fold_name] = compute_metrics(dva["posted_rate"].to_numpy(), ens_f)

    ens_uc = np.mean([uc_preds_store[m] for m in top3], axis=0)
    y_uc = dva_uc["posted_rate"].to_numpy()
    u_mask = uc["val_unseen_mask"]
    ens_uc_unseen = compute_metrics(y_uc[u_mask], ens_uc[u_mask])
    ens_uc_seen = compute_metrics(y_uc[~u_mask], ens_uc[~u_mask])
    ens_exp_vals = list(ens_exp_metrics.values())

    comparison_rows.append(
        {
            "model": "Ensemble_LGBM_CatBoost_XGB",
            "holdout_mae": round(ens_h_metrics["mae"], 3),
            "holdout_rmse": round(ens_h_metrics["rmse"], 3),
            "holdout_r2": round(ens_h_metrics["r2"], 5),
            "holdout_normal_mae": round(ens_h_norm["mae"], 3),
            "holdout_normal_rmse": round(ens_h_norm["rmse"], 3),
            "expanding_cv_mae_mean": round(float(np.mean([m["mae"] for m in ens_exp_vals])), 3),
            "expanding_cv_rmse_mean": round(float(np.mean([m["rmse"] for m in ens_exp_vals])), 3),
            "expanding_cv_r2_mean": round(float(np.mean([m["r2"] for m in ens_exp_vals])), 5),
            "unseen_city_mae": round(ens_uc_unseen["mae"], 3),
            "unseen_city_rmse": round(ens_uc_unseen["rmse"], 3),
            "unseen_city_r2": round(ens_uc_unseen["r2"], 5),
            "fit_seconds_holdout": np.nan,
        }
    )
    detailed_metrics["models"]["Ensemble_LGBM_CatBoost_XGB"] = {
        "holdout": ens_h_metrics,
        "holdout_normal_rpm": ens_h_norm,
        "expanding_folds": ens_exp_metrics,
        "unseen_city_subset": ens_uc_unseen,
        "seen_city_subset": ens_uc_seen,
    }

    lgb_pipe, lgb_model = fitted_holdout_artifacts["LightGBM_GBDT"]
    cb_pipe, cb_model = fitted_holdout_artifacts["CatBoost_GBDT"]
    lgb_imp = sorted(lgb_model.feature_importances().items(), key=lambda x: x[1], reverse=True)
    cb_imp = sorted(
        zip(cb_pipe.feature_names_, cb_model.get_feature_importance().tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    detailed_metrics["top_features"] = {
        "LightGBM_split_importance_top15": [{"feature": f, "importance": int(v)} for f, v in lgb_imp[:15]],
        "CatBoost_importance_top15": [{"feature": f, "importance": round(float(v), 3)} for f, v in cb_imp[:15]],
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": lgb_pipe,
            "models": {m: fitted_holdout_artifacts[m][1] for m in top3},
            "feature_names": lgb_pipe.feature_names_,
            "train_window": hold["train_range"],
            "val_window": hold["val_range"],
        },
        ARTIFACT_DIR / "phase4_holdout_experiment_bundle.joblib",
    )

    comp_df = pd.DataFrame(comparison_rows).sort_values("expanding_cv_mae_mean").reset_index(drop=True)
    return comp_df, detailed_metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "train-test.csv")
    splits = make_splits(df)

    print("Running Phase 4 feature & target ablations...")
    feature_analysis = run_feature_ablations(df, splits)
    with open(OUT_DIR / "feature_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(feature_analysis, fh, indent=2)

    print("Running Phase 4 model comparisons...")
    comp_df, detailed_metrics = evaluate_models(df, splits)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    detailed_metrics["split_metadata"] = {
        "holdout": {
            "train_range": splits["holdout"]["train_range"],
            "val_range": splits["holdout"]["val_range"],
            "train_rows": int(splits["holdout"]["train_idx"].sum()),
            "val_rows": int(splits["holdout"]["val_idx"].sum()),
        },
        "expanding_folds": [
            {
                "fold": f["fold"],
                "train_range": f["train_range"],
                "val_range": f["val_range"],
                "train_rows": int(f["train_idx"].sum()),
                "val_rows": int(f["val_idx"].sum()),
            }
            for f in splits["expanding"]
        ],
        "unseen_city_temporal_split": {
            "held_out_cities": splits["unseen_city"]["held_out_cities"],
            "train_rows": int(splits["unseen_city"]["train_idx"].sum()),
            "val_rows": int(splits["unseen_city"]["val_idx"].sum()),
            "val_unseen_city_rows": int(splits["unseen_city"]["val_unseen_mask"].sum()),
        },
    }
    with open(OUT_DIR / "validation_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(detailed_metrics, fh, indent=2)

    print("\n=== MODEL COMPARISON (sorted by expanding_cv_mae_mean) ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
