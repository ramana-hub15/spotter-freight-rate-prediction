"""Independent verification and December chart generation for Phase 5 outputs.

Reads outputs/validation_predictions.csv and outputs/december_predictions.csv,
verifies every schema, ID, ordering, value, and fixed-input constraint
documented in score.py (without executing or modifying the PDF-captured score.py),
generates outputs/candidate_december.png, and records verification results in
outputs/phase5_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

EXPECTED_ROWS = 12_000
EXPECTED_IDS = {f"TE-{index:06d}" for index in range(1, EXPECTED_ROWS + 1)}
DECEMBER_DATES = pd.date_range("2025-12-01", "2025-12-31", freq="D")
FIXED_PICKUP = "Lexington"
FIXED_DELIVERY = "Fort Wayne"
FIXED_DISTANCE = 360.0
FIXED_EQUIPMENT = "Dry Van"
FIXED_WEIGHT = 32_000.0


def inspect_original_score_py(path: Path) -> Dict[str, Any]:
    """Check whether score.py is plain Python or a PDF capture without executing it."""
    header = path.read_bytes()[:8]
    is_pdf = header.startswith(b"%PDF-")
    return {
        "path": str(path),
        "is_pdf_capture": bool(is_pdf),
        "header_hex": header.hex(),
        "executed_directly": False,
        "note": "Original score.py is a PDF capture (%PDF-1.4); rules implemented independently in src/verify_submission.py.",
    }


def validate_validation_predictions(
    pred_path: Path, template_path: Path, validation_path: Path
) -> Dict[str, Any]:
    """Validate 12,000 validation predictions against template and score.py rules."""
    preds = pd.read_csv(pred_path)
    tmpl = pd.read_csv(template_path)
    val = pd.read_csv(validation_path)

    assert list(preds.columns) == ["load_id", "predicted_rate"], (
        f"Unexpected columns: {list(preds.columns)}"
    )
    assert len(preds) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(preds)}"
    assert not preds["load_id"].isna().any(), "Missing load_id values found"
    assert not preds["load_id"].duplicated().any(), "Duplicate load_id values found"

    submitted_ids = set(preds["load_id"].astype(str))
    missing = EXPECTED_IDS - submitted_ids
    extra = submitted_ids - EXPECTED_IDS
    assert not missing and not extra, f"ID mismatch: missing={len(missing)}, extra={len(extra)}"

    order_matches_template = bool((preds["load_id"].values == tmpl["load_id"].values).all())
    order_matches_validation = bool((preds["load_id"].values == val["load_id"].values).all())
    assert order_matches_template, "load_id order does not match validation-predictions-template.csv"
    assert order_matches_validation, "load_id order does not match validation.csv"

    rates = pd.to_numeric(preds["predicted_rate"], errors="coerce")
    assert not rates.isna().any(), "Non-numeric or NaN predicted_rate values found"
    assert np.isfinite(rates).all(), "Non-finite predicted_rate values found"
    assert (rates > 0).all(), "Zero or negative predicted_rate values found"

    return {
        "file": str(pred_path),
        "row_count": int(len(preds)),
        "columns_exact": True,
        "missing_or_duplicate_ids": False,
        "id_set_exact_match": True,
        "id_order_matches_template": order_matches_template,
        "id_order_matches_validation": order_matches_validation,
        "all_finite_and_positive": True,
        "min_predicted_rate": round(float(rates.min()), 2),
        "max_predicted_rate": round(float(rates.max()), 2),
    }


def validate_december_predictions(dec_pred_path: Path, dec_input_path: Path) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate 31 December predictions against original inputs and score.py rules."""
    dec_pred = pd.read_csv(dec_pred_path)
    dec_orig = pd.read_csv(dec_input_path)

    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec_pred.columns) == expected_cols, f"Unexpected columns: {list(dec_pred.columns)}"
    assert len(dec_pred) == 31, f"Expected 31 rows, got {len(dec_pred)}"

    # Verify original input columns were preserved identically
    input_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    inputs_preserved = bool(dec_pred[input_cols].equals(dec_orig[input_cols]))
    assert inputs_preserved, "Original December input fields were altered"

    dates = pd.to_datetime(dec_pred["date"], errors="coerce")
    assert not dates.isna().any(), "Invalid dates found"
    assert not dates.duplicated().any(), "Duplicate dates found"
    assert set(dates) == set(DECEMBER_DATES), "Dates do not cover 2025-12-01 to 2025-12-31"

    dist = pd.to_numeric(dec_pred["distance"], errors="coerce")
    wt = pd.to_numeric(dec_pred["weight"], errors="coerce")
    rates = pd.to_numeric(dec_pred["predicted_rate"], errors="coerce")

    assert dec_pred["pickup"].eq(FIXED_PICKUP).all(), "pickup mismatch"
    assert dec_pred["delivery"].eq(FIXED_DELIVERY).all(), "delivery mismatch"
    assert np.isclose(dist, FIXED_DISTANCE).all(), "distance mismatch"
    assert dec_pred["equipment"].eq(FIXED_EQUIPMENT).all(), "equipment mismatch"
    assert np.isclose(wt, FIXED_WEIGHT).all(), "weight mismatch"
    assert not rates.isna().any() and np.isfinite(rates).all(), "Non-finite December predicted_rate"
    assert (rates > 0).all(), "Non-positive December predicted_rate"

    frame = dec_pred.copy()
    frame["date"] = dates
    frame["predicted_rate"] = rates.astype(float)
    frame = frame.sort_values("date")

    return frame, {
        "file": str(dec_pred_path),
        "row_count": int(len(dec_pred)),
        "columns_exact": True,
        "original_inputs_preserved_identically": inputs_preserved,
        "dates_cover_all_31_dec_days": True,
        "fixed_lane_constraints_valid": True,
        "all_finite_and_positive": True,
        "min_predicted_rate": round(float(rates.min()), 2),
        "max_predicted_rate": round(float(rates.max()), 2),
    }


def save_december_chart(december: pd.DataFrame, output: Path) -> None:
    """Generate candidate_december.png matching the score.py plotting specification."""
    figure, axis = plt.subplots(figsize=(10.8, 4.8), dpi=180)
    color = "#064A56"
    axis.plot(
        december["date"],
        december["predicted_rate"],
        color=color,
        linewidth=2.6,
        marker="o",
        markersize=3.2,
    )
    floor = float(december["predicted_rate"].min())
    axis.fill_between(
        december["date"],
        december["predicted_rate"],
        floor - max(10.0, floor * 0.02),
        color=color,
        alpha=0.08,
    )
    axis.set_title("Candidate: December 2025 Predicted Load Rate", loc="left", fontsize=15, fontweight="bold", pad=12)
    axis.set_ylabel("Predicted rate ($)")
    axis.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9DAFB3")
    axis.tick_params(axis="x", rotation=35)
    axis.text(
        0,
        -0.40,
        "Fixed inputs: Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | only date changes",
        transform=axis.transAxes,
        fontsize=9.5,
        color="#455A60",
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    score_info = inspect_original_score_py(ROOT / "score.py")
    val_check = validate_validation_predictions(
        OUT_DIR / "validation_predictions.csv",
        ROOT / "validation-predictions-template.csv",
        ROOT / "validation.csv",
    )
    dec_frame, dec_check = validate_december_predictions(
        OUT_DIR / "december_predictions.csv",
        ROOT / "december-chart-inputs.csv",
    )

    chart_path = OUT_DIR / "candidate_december.png"
    save_december_chart(dec_frame, chart_path)

    verification_payload = {
        "score_py_inspection": score_info,
        "validation_predictions_check": val_check,
        "december_predictions_check": dec_check,
        "chart_created": str(chart_path),
        "all_local_checks_passed": True,
        "official_spotter_metrics_note": "Official validation metrics are computed by Spotter after submission; not claimed locally.",
    }

    summary_path = OUT_DIR / "phase5_summary.json"
    if summary_path.is_file():
        with open(summary_path, "r", encoding="utf-8") as fh:
            summary = json.load(fh)
    else:
        summary = {}
    summary["verification"] = verification_payload
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Validated {val_check['row_count']:,} final predictions (ID order & schema verified).")
    print(f"Validated {dec_check['row_count']} fixed December predictions (all input fields preserved).")
    print(f"Created chart: {chart_path}")
    print("Note: Final official validation metrics are calculated by Spotter after submission.")


if __name__ == "__main__":
    main()
