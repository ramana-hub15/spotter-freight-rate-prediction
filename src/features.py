"""Leakage-free preprocessing and feature engineering for freight rate modeling.

All stateful statistics (imputation medians, city coordinate lookup, smoothed
city encodings, and category vocabularies) are fitted exclusively on the
training split passed to `fit()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


def _haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate arrays."""
    radius_miles = 3958.7613
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _bearing_sin_cos(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sine and cosine of initial bearing from pickup to delivery."""
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = r_lon2 - r_lon1
    y = np.sin(dlon) * np.cos(r_lat2)
    x = np.cos(r_lat1) * np.sin(r_lat2) - np.sin(r_lat1) * np.cos(r_lat2) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


@dataclass
class FreightFeaturePipeline:
    """Stateful, leakage-free feature engineering pipeline."""

    include_quote_signal: bool = False
    include_market_index: bool = True
    include_city_target_enc: bool = False
    city_smoothing: float = 50.0
    reference_date: str = "2025-01-01"

    # Fitted state
    city_coords_: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    default_lat_: float = 0.0
    default_lon_: float = 0.0
    weight_medians_by_eq_: Dict[str, float] = field(default_factory=dict)
    global_weight_median_: float = 31000.0
    market_medians_by_dow_: Dict[int, float] = field(default_factory=dict)
    global_market_median_: float = 1.0
    global_quote_median_: float = 2.05
    global_rpm_mean_: float = 2.15
    pickup_rpm_enc_: Dict[str, float] = field(default_factory=dict)
    delivery_rpm_enc_: Dict[str, float] = field(default_factory=dict)
    feature_names_: List[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame, target_col: Optional[str] = "posted_rate") -> "FreightFeaturePipeline":
        """Fit all imputation values and lookups strictly on training rows."""
        work = df.copy()
        work["date_dt"] = pd.to_datetime(work["date"])
        work["dow"] = work["date_dt"].dt.dayofweek

        # City coordinate lookup from training observations (supports schemas omitting lat/lon)
        coords: Dict[str, Tuple[float, float]] = {}
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(work.columns):
            p_grp = work.groupby("pickup")[["pickup_lat", "pickup_lon"]].median()
            for city, row in p_grp.iterrows():
                coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(work.columns):
            d_grp = work.groupby("delivery")[["delivery_lat", "delivery_lon"]].median()
            for city, row in d_grp.iterrows():
                coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
        self.city_coords_ = coords

        if coords:
            lats = [v[0] for v in coords.values()]
            lons = [v[1] for v in coords.values()]
            self.default_lat_ = float(np.median(lats))
            self.default_lon_ = float(np.median(lons))

        # Weight imputation medians computed after sign-flip correction (abs)
        clean_wt = work["weight"].abs()
        self.global_weight_median_ = float(clean_wt.median())
        self.weight_medians_by_eq_ = {
            str(eq): float(grp.median())
            for eq, grp in clean_wt.groupby(work["equipment"])
            if not grp.dropna().empty
        }

        # Market index imputation medians by day of week (from training only)
        if "market_index" in work.columns and not work["market_index"].dropna().empty:
            self.global_market_median_ = float(work["market_index"].median())
            self.market_medians_by_dow_ = {
                int(dow): float(grp.median())
                for dow, grp in work["market_index"].groupby(work["dow"])
                if not grp.dropna().empty
            }

        if "quote_signal" in work.columns and not work["quote_signal"].dropna().empty:
            self.global_quote_median_ = float(work["quote_signal"].median())

        # Optional smoothed city RPM encodings (computed strictly on training target)
        if self.include_city_target_enc and target_col and target_col in work.columns:
            rpm = work[target_col] / work["distance"]
            # Clip extreme outlier targets only when estimating city encoding centers
            rpm_clipped = rpm.clip(lower=1.0, upper=4.0)
            self.global_rpm_mean_ = float(rpm_clipped.mean())

            p_stats = rpm_clipped.groupby(work["pickup"]).agg(["count", "mean"])
            self.pickup_rpm_enc_ = {
                str(city): float(
                    (row["count"] * row["mean"] + self.city_smoothing * self.global_rpm_mean_)
                    / (row["count"] + self.city_smoothing)
                )
                for city, row in p_stats.iterrows()
            }

            d_stats = rpm_clipped.groupby(work["delivery"]).agg(["count", "mean"])
            self.delivery_rpm_enc_ = {
                str(city): float(
                    (row["count"] * row["mean"] + self.city_smoothing * self.global_rpm_mean_)
                    / (row["count"] + self.city_smoothing)
                )
                for city, row in d_stats.iterrows()
            }

        # Populate feature names deterministically
        sample_X = self.transform(work.iloc[:5])
        self.feature_names_ = list(sample_X.columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform input DataFrame into model-ready numeric feature matrix."""
        work = df.copy()
        dt = pd.to_datetime(work["date"])
        ref_dt = pd.Timestamp(self.reference_date)

        # 1. Resolve coordinates (use provided lat/lon if present, else lookup by city)
        if {"pickup_lat", "pickup_lon"}.issubset(work.columns):
            p_lat = work["pickup_lat"].astype(float).to_numpy()
            p_lon = work["pickup_lon"].astype(float).to_numpy()
        else:
            p_lat = np.array(
                [self.city_coords_.get(str(c), (self.default_lat_, self.default_lon_))[0] for c in work["pickup"]],
                dtype=float,
            )
            p_lon = np.array(
                [self.city_coords_.get(str(c), (self.default_lat_, self.default_lon_))[1] for c in work["pickup"]],
                dtype=float,
            )

        if {"delivery_lat", "delivery_lon"}.issubset(work.columns):
            d_lat = work["delivery_lat"].astype(float).to_numpy()
            d_lon = work["delivery_lon"].astype(float).to_numpy()
        else:
            d_lat = np.array(
                [self.city_coords_.get(str(c), (self.default_lat_, self.default_lon_))[0] for c in work["delivery"]],
                dtype=float,
            )
            d_lon = np.array(
                [self.city_coords_.get(str(c), (self.default_lat_, self.default_lon_))[1] for c in work["delivery"]],
                dtype=float,
            )

        # 2. Clean weight: EDA showed negative weights are sign-flipped valid loads
        raw_wt = pd.to_numeric(work["weight"], errors="coerce")
        wt_is_missing = raw_wt.isna().astype(float).to_numpy()
        wt_was_negative = (raw_wt < 0).fillna(False).astype(float).to_numpy()
        wt_abs = raw_wt.abs()
        eq_fallback = work["equipment"].astype(str).map(self.weight_medians_by_eq_).fillna(self.global_weight_median_)
        wt_clean = wt_abs.fillna(eq_fallback).astype(float).to_numpy()

        # 3. Distance & spatial geometry
        dist = pd.to_numeric(work["distance"], errors="coerce").astype(float).to_numpy()
        hav = _haversine_miles(p_lat, p_lon, d_lat, d_lon)
        bearing_sin, bearing_cos = _bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
        delta_lat = d_lat - p_lat
        delta_lon = d_lon - p_lon

        # 4. Calendar & seasonality features
        dow = dt.dt.dayofweek.to_numpy()
        dom = dt.dt.day.to_numpy()
        doy = dt.dt.dayofyear.to_numpy()
        month = dt.dt.month.to_numpy()
        days_in_month = dt.dt.days_in_month.to_numpy()
        days_since_start = (dt - ref_dt).dt.days.to_numpy()

        feat: Dict[str, np.ndarray] = {
            "distance": dist,
            "log_distance": np.log1p(dist),
            "sqrt_distance": np.sqrt(np.maximum(dist, 0.0)),
            "inv_distance": 1.0 / np.maximum(dist, 1.0),
            "inv_log_distance": 1.0 / np.maximum(np.log1p(dist), 1.0),
            "weight_clean": wt_clean,
            "log_weight": np.log1p(wt_clean),
            "weight_x_distance": (wt_clean / 10000.0) * (dist / 1000.0),
            "weight_is_missing": wt_is_missing,
            "weight_was_negative": wt_was_negative,
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "delta_lat": delta_lat,
            "delta_lon": delta_lon,
            "abs_delta_lat": np.abs(delta_lat),
            "abs_delta_lon": np.abs(delta_lon),
            "midpoint_lat": 0.5 * (p_lat + d_lat),
            "midpoint_lon": 0.5 * (p_lon + d_lon),
            "haversine_miles": hav,
            "circuity_ratio": dist / np.maximum(hav, 1.0),
            "bearing_sin": bearing_sin,
            "bearing_cos": bearing_cos,
            "dow": dow.astype(float),
            "dom": dom.astype(float),
            "doy": doy.astype(float),
            "month": month.astype(float),
            "days_since_start": days_since_start.astype(float),
            "is_weekend": (dow >= 5).astype(float),
            "is_month_start": (dom <= 3).astype(float),
            "is_month_end": (dom >= days_in_month - 2).astype(float),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.0),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.0),
            "dom_sin": np.sin(2.0 * np.pi * (dom - 1) / np.maximum(days_in_month, 1)),
            "dom_cos": np.cos(2.0 * np.pi * (dom - 1) / np.maximum(days_in_month, 1)),
        }

        # 5. Equipment one-hot + key interactions
        eq_series = work["equipment"].astype(str)
        for eq in EQUIPMENT_CATEGORIES:
            col_key = f"eq_{eq.lower().replace(' ', '_')}"
            eq_mask = (eq_series == eq).astype(float).to_numpy()
            feat[col_key] = eq_mask
            feat[f"{col_key}_x_dist"] = eq_mask * dist

        # 6. Market index (training-fitted DOW median imputation when missing or absent)
        if self.include_market_index:
            if "market_index" in work.columns:
                raw_mkt = pd.to_numeric(work["market_index"], errors="coerce")
            else:
                raw_mkt = pd.Series(np.nan, index=work.index, dtype=float)
            mkt_missing = raw_mkt.isna().astype(float).to_numpy()
            dow_fallback = pd.Series(dow, index=work.index).map(self.market_medians_by_dow_).fillna(
                self.global_market_median_
            )
            mkt_clean = raw_mkt.fillna(dow_fallback).astype(float).to_numpy()
            feat["market_index_clean"] = mkt_clean
            feat["market_index_is_missing"] = mkt_missing
            feat["market_x_dist"] = mkt_clean * dist

        # 7. Optional unstable quote_signal (controlled ablation only)
        if self.include_quote_signal:
            if "quote_signal" in work.columns:
                raw_qs = pd.to_numeric(work["quote_signal"], errors="coerce")
            else:
                raw_qs = pd.Series(np.nan, index=work.index, dtype=float)
            qs_clean = raw_qs.fillna(self.global_quote_median_).astype(float).to_numpy()
            feat["quote_signal_clean"] = qs_clean
            feat["quote_x_dist"] = qs_clean * dist

        # 8. Optional smoothed city RPM encodings (strictly from training fit)
        if self.include_city_target_enc:
            p_enc = np.array(
                [self.pickup_rpm_enc_.get(str(c), self.global_rpm_mean_) for c in work["pickup"]],
                dtype=float,
            )
            d_enc = np.array(
                [self.delivery_rpm_enc_.get(str(c), self.global_rpm_mean_) for c in work["delivery"]],
                dtype=float,
            )
            p_seen = work["pickup"].astype(str).isin(self.pickup_rpm_enc_).astype(float).to_numpy()
            d_seen = work["delivery"].astype(str).isin(self.delivery_rpm_enc_).astype(float).to_numpy()
            feat["pickup_rpm_enc"] = p_enc
            feat["delivery_rpm_enc"] = d_enc
            feat["city_pair_rpm_avg"] = 0.5 * (p_enc + d_enc)
            feat["pickup_seen_in_train"] = p_seen
            feat["delivery_seen_in_train"] = d_seen

        return pd.DataFrame(feat, index=work.index)
