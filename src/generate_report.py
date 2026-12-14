"""Generate the final technical PDF report for the Spotter ML Engineer assessment.

Reads verified metrics and charts from outputs/ and builds a clean, formatted
PDF report at reports/Spotter_Freight_Rate_ML_Report.pdf.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

PRIMARY = colors.HexColor("#064A56")
ACCENT = colors.HexColor("#1F7A8C")
LIGHT_BG = colors.HexColor("#F2F7F8")
BORDER = colors.HexColor("#C5D6D9")
TEXT_DARK = colors.HexColor("#1A2528")
TEXT_MUTED = colors.HexColor("#455A60")


def add_page_number(canvas, doc) -> None:
    """Render subtle header rule and footer page number."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(0.75 * inch, 0.45 * inch, "Spotter Machine Learning Engineer Assessment — Freight Rate Prediction")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=PRIMARY,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=TEXT_MUTED,
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "SectionH1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=PRIMARY,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=ACCENT,
            spaceBefore=7,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=TEXT_DARK,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.0,
            textColor=TEXT_DARK,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=3,
        ),
        "callout": ParagraphStyle(
            "CalloutCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.0,
            textColor=TEXT_DARK,
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            textColor=TEXT_MUTED,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "th": ParagraphStyle(
            "TableHeader",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10.0,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=TEXT_DARK,
        ),
        "td_bold": ParagraphStyle(
            "TableCellBold",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10.5,
            textColor=TEXT_DARK,
        ),
    }


def make_table(data, col_widths, st, highlight_row: int | None = None) -> Table:
    wrapped = []
    for r_idx, row in enumerate(data):
        row_style = st["th"] if r_idx == 0 else (st["td_bold"] if r_idx == highlight_row else st["td"])
        wrapped.append([Paragraph(str(cell), row_style) for cell in row])
    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_row is not None:
        cmds.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#DCEEEF")))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def make_callout(text: str, st) -> Table:
    tbl = Table([[Paragraph(text, st["callout"])]], colWidths=[7.0 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, PRIMARY),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return tbl


def scaled_image(path: Path, max_width: float = 6.9 * inch) -> Image:
    img = Image(str(path))
    ratio = img.imageHeight / float(img.imageWidth)
    img.drawWidth = max_width
    img.drawHeight = max_width * ratio
    return img


def generate_pdf() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = REPORT_DIR / "Spotter_Freight_Rate_ML_Report.pdf"

    with open(OUT_DIR / "eda_summary.json", "r", encoding="utf-8") as fh:
        eda = json.load(fh)
    with open(OUT_DIR / "feature_analysis.json", "r", encoding="utf-8") as fh:
        feat_ab = json.load(fh)
    with open(OUT_DIR / "validation_metrics.json", "r", encoding="utf-8") as fh:
        val_met = json.load(fh)
    with open(OUT_DIR / "phase5_summary.json", "r", encoding="utf-8") as fh:
        p5 = json.load(fh)
    comp_df = pd.read_csv(OUT_DIR / "model_comparison.csv")

    st = build_styles()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.68 * inch,
        title="Spotter Freight Rate Prediction ML Assessment Report",
    )

    story = []

    # Header
    story.append(Paragraph("Freight Load Rate Prediction — Technical Report", st["title"]))
    story.append(
        Paragraph(
            "Spotter Machine Learning Engineer Assessment | Chronological Validation, Feature Engineering & Final Model Report",
            st["subtitle"],
        )
    )

    # 1. Project Objective & Problem Statement
    story.append(Paragraph("1. Project Objective & Problem Statement", st["h1"]))
    story.append(
        Paragraph(
            "The objective of this project is to build a production-grade regression pipeline to predict truckload freight "
            "<b>posted_rate</b> (USD) from historical shipment attributes, generate predictions for 12,000 held-out loads in "
            "<i>validation.csv</i> (Nov–Dec 2025), and generate a 31-day daily rate series for a fixed lane in "
            "<i>december-chart-inputs.csv</i> (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb, Dec 1–31, 2025).",
            st["body"],
        )
    )
    story.append(
        make_callout(
            "<b>Metric Distinction:</b> All MAE, RMSE, and R<super>2</super> numbers reported here are measured strictly on "
            "historical chronological and unseen-city validation splits derived from <i>train-test.csv</i> (Jan–Oct 2025). "
            "Actual ground-truth targets for <i>validation.csv</i> (Nov–Dec 2025) are held by Spotter and are not available locally.",
            st,
        )
    )
    story.append(Spacer(1, 6))

    # 2. Dataset Overview & EDA Findings
    story.append(Paragraph("2. Dataset Overview & Exploratory Data Analysis (EDA)", st["h1"]))
    ds_rows = [
        ["Dataset", "Rows × Cols", "Date Window", "Key Notes"],
        ["train-test.csv", "48,000 × 14", "2025-01-01 to 2025-10-31", "64 cities, 4,014 lanes; labeled posted_rate"],
        ["validation.csv", "12,000 × 13", "2025-11-01 to 2025-12-31", "72 cities (8 unseen), 4,214 lanes; unlabeled"],
        ["december-chart-inputs.csv", "31 × 7", "2025-12-01 to 2025-12-31", "Fixed lane; omits lat/lon, market_index, quote_signal"],
    ]
    story.append(make_table(ds_rows, [1.65 * inch, 0.95 * inch, 1.55 * inch, 2.85 * inch], st))
    story.append(Spacer(1, 5))

    story.append(Paragraph("• <b>Target Structure:</b> <i>posted_rate</i> spans $57.22 to $25,533.00 (median $2,030.76, mean $2,373.98, skew 1.90). Normalizing by mileage (<i>rpm = posted_rate / distance</i>) reveals a tight core (98.6% of rows in $1.00–$4.00/mi, median $2.15/mi) with distance correlation 0.9889.", st["bullet"]))
    story.append(Paragraph("• <b>Distance & Equipment Economics:</b> Dry Van short-haul loads (&lt;150 mi) average $2.75/mi vs. $1.84/mi for &gt;2,000 mi hauls due to fixed pickup/delivery cost dilution. Median RPM follows a clear hierarchy: Dry Van ($2.05/mi) &lt; Flatbed ($2.22/mi) &lt; Reefer ($2.31/mi).", st["bullet"]))
    story.append(Paragraph("• <b>Domain & Temporal Shift:</b> Validation increases daily volume (~197 vs. ~158 loads/day) and introduces 8 unseen cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) covering 1,447 loads (12.1%) and 1,461 unseen-lane loads (12.2%).", st["bullet"]))

    story.append(Spacer(1, 4))
    story.append(
        KeepTogether(
            [
                scaled_image(OUT_DIR / "eda_charts" / "04_temporal_trends_and_regime_shift.png", max_width=6.8 * inch),
                Paragraph(
                    "Figure 1: Daily median RPM, quote_signal, market_index, and load volume across 2025. Notice market_index weekly "
                    "seasonality and summer peak, plus abrupt monthly regime flips and Nov–Dec flattening in quote_signal.",
                    st["caption"],
                ),
            ]
        )
    )

    # 3. Data-Quality Issues & Handling
    story.append(Paragraph("3. Data-Quality Issues & Mitigation", st["h1"]))
    dq_rows = [
        ["Issue Identified", "Scope (Train / Val)", "Evidence & Root Cause", "Mitigation Applied"],
        ["Negative weight", "292 / 145 rows", "abs(weight) matches positive corr (+0.159 vs +0.189)", "Take abs(weight) + weight_was_negative flag"],
        ["Missing weight", "300 / 165 rows", "Random missingness across loads", "Impute training equipment median + missing flag"],
        ["Missing market_index", "374 / 249 rows (+31 Dec)", "Omitted randomly or in Dec schema", "Impute training day-of-week median + missing flag"],
        ["Extreme target outliers", "329 < $1/mi; 340 > $4/mi", "~1.4% corrupted labels distort L2 trees", "Filter training rows to [1.0, 4.0] $/mi; eval raw"],
        ["Unstable quote_signal", "Corrupted / regime-shifted", "+0.99 corr (Jan–Mar/Jun/Sep), -0.99 (Apr/May/Jul/Oct), noise (Aug & Nov–Dec)", "Exclude quote_signal completely (validated)"],
    ]
    story.append(make_table(dq_rows, [1.30 * inch, 1.15 * inch, 2.40 * inch, 2.15 * inch], st))
    story.append(Spacer(1, 5))

    story.append(
        KeepTogether(
            [
                scaled_image(OUT_DIR / "eda_charts" / "06_quote_signal_and_unseen_coverage.png", max_width=6.8 * inch),
                Paragraph(
                    "Figure 2: Left — 'X'-shaped inversion between quote_signal and actual RPM across months. "
                    "Right — 12.1% of validation loads involve cities unseen in train-test.csv.",
                    st["caption"],
                ),
            ]
        )
    )

    # 4. Feature Engineering
    story.append(Paragraph("4. Feature Engineering & Schema Compatibility", st["h1"]))
    story.append(
        Paragraph(
            "Implemented in <i>src/features.py</i> (<i>FreightFeaturePipeline</i>, 47 features), all stateful statistics "
            "(medians, city coordinate dictionary) are fitted strictly on training data:",
            st["body"],
        )
    )
    story.append(Paragraph("• <b>Mileage & Nonlinear Decay:</b> <i>distance</i>, <i>log1p(distance)</i>, <i>sqrt(distance)</i>, <i>1/distance</i>, and <i>1/log1p(distance)</i> capture fixed-charge plus marginal-rate curvature.", st["bullet"]))
    story.append(Paragraph("• <b>Unseen-City Spatial Geometry:</b> <i>pickup_lat/lon</i>, <i>delivery_lat/lon</i>, <i>delta_lat/lon</i>, <i>abs_delta_lat/lon</i>, <i>midpoint_lat/lon</i>, <i>haversine_miles</i>, <i>circuity_ratio</i>, and directional <i>bearing_sin/cos</i> allow continuous interpolation to all 8 unseen cities.", st["bullet"]))
    story.append(Paragraph("• <b>Weight & Equipment Interactions:</b> Cleaned <i>weight_clean</i>, <i>log1p(weight_clean)</i>, <i>weight_x_distance</i>, equipment one-hot indicators, and <i>equipment × distance</i> terms.", st["bullet"]))
    story.append(Paragraph("• <b>Calendar & Market Regime:</b> <i>dow</i>, <i>dom</i>, <i>doy</i>, <i>month</i>, <i>days_since_start</i>, weekend/month-boundary flags, cyclical Fourier pairs (<i>dow/doy/dom sin/cos</i>), and <i>market_index_clean × distance</i>.", st["bullet"]))
    story.append(Paragraph("• <b>December Reduced-Schema Support:</b> Because <i>december-chart-inputs.csv</i> omits coordinates and <i>market_index</i>, the pipeline resolves Lexington/Fort Wayne coordinates via its training-fitted city lookup and imputes <i>market_index</i> via training day-of-week medians without fabricating future data.", st["bullet"]))

    # 5. Chronological Validation & Unseen-City Testing
    story.append(PageBreak())
    story.append(Paragraph("5. Chronological Validation & Unseen-City Testing Strategy", st["h1"]))
    story.append(
        Paragraph(
            "Because <i>validation.csv</i> lies strictly in the future (Nov–Dec 2025) relative to <i>train-test.csv</i> (Jan–Oct 2025), "
            "random K-fold splitting leaks market-regime patterns. We implemented three complementary temporal evaluations—always "
            "scoring in USD on raw, unfiltered validation rows:",
            st["body"],
        )
    )
    story.append(Paragraph("• <b>Primary Chronological Holdout (holdout_sep_oct):</b> Train 2025-01-01 to 2025-08-31 (38,477 rows) → Validate 2025-09-01 to 2025-10-31 (9,523 rows, matching the 2-month horizon of validation.csv).", st["bullet"]))
    story.append(Paragraph("• <b>Expanding-Window Temporal CV (3 folds):</b> Fold 1 (train ≤ Jun → Jul, 4,912 rows); Fold 2 (train ≤ Jul → Aug, 4,759 rows where quote_signal is pure noise); Fold 3 (train ≤ Aug → Sep–Oct, 9,523 rows).", st["bullet"]))
    story.append(Paragraph("• <b>Unseen-City Temporal Stress Split:</b> Excludes 8 cities (28,431 train rows ≤ Aug 31) and evaluates on Sep–Oct (2,516 unseen-city rows) to measure spatial generalization.", st["bullet"]))

    # Controlled Ablation highlights
    story.append(Paragraph("Controlled Ablation Results (LightGBM on Chronological Splits):", st["h2"]))
    ab_rows = [
        ["Ablation Experiment", "Comparison", "Key Validation Outcome"],
        [
            "quote_signal exclusion",
            "Fold 2 (Aug noise regime)",
            f"Without: MAE ${feat_ab['quote_signal_ablation']['expanding_folds']['without_quote_signal']['fold_2_aug']['mae']:.2f} vs. With: ${feat_ab['quote_signal_ablation']['expanding_folds']['with_quote_signal']['fold_2_aug']['mae']:.2f} (+111% error)",
        ],
        [
            "Target formulation",
            "Holdout (Sep–Oct raw)",
            f"RPM + train filter [1,4]: MAE ${feat_ab['target_and_outlier_ablation']['target_rpm__train_filter_True']['all_val_rows']['mae']:.2f} (norm ${feat_ab['target_and_outlier_ablation']['target_rpm__train_filter_True']['normal_rpm_val_rows']['mae']:.2f}) vs. raw rate ${feat_ab['target_and_outlier_ablation']['target_rate__train_filter_False']['all_val_rows']['mae']:.2f}",
        ],
        [
            "market_index value",
            "3-fold expanding mean",
            "With market_index: $111.95 MAE vs. without: $116.33 MAE (cyclical ablation)",
        ],
        [
            "December schema",
            "Holdout (masked cols)",
            f"Same trained model on reduced schema: MAE ${feat_ab['december_schema_and_market_index']['same_model_on_december_schema']['mae']:.2f}, R² {feat_ab['december_schema_and_market_index']['same_model_on_december_schema']['r2']:.4f}",
        ],
    ]
    story.append(make_table(ab_rows, [1.35 * inch, 1.45 * inch, 4.20 * inch], st))
    story.append(Spacer(1, 6))

    # 6. Model Comparison & Selection
    story.append(Paragraph("6. Model Comparison & Final Selection Reasoning", st["h1"]))
    comp_rows = [["Model", "Holdout MAE", "Holdout RMSE", "Norm MAE", "Exp CV MAE", "Exp CV RMSE", "Exp CV R²", "Unseen MAE"]]
    highlight_idx = None
    for idx, row in comp_df.iterrows():
        if row["model"] == "Ensemble_LGBM_CatBoost_XGB":
            highlight_idx = idx + 1
        comp_rows.append(
            [
                row["model"],
                f"${row['holdout_mae']:.2f}",
                f"${row['holdout_rmse']:.2f}",
                f"${row['holdout_normal_mae']:.2f}",
                f"${row['expanding_cv_mae_mean']:.2f}",
                f"${row['expanding_cv_rmse_mean']:.2f}",
                f"{row['expanding_cv_r2_mean']:.5f}",
                f"${row['unseen_city_mae']:.2f}",
            ]
        )
    story.append(
        make_table(
            comp_rows,
            [1.92 * inch, 0.72 * inch, 0.76 * inch, 0.70 * inch, 0.74 * inch, 0.76 * inch, 0.68 * inch, 0.72 * inch],
            st,
            highlight_row=highlight_idx,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Selection Justification:</b> No single model dominates every metric. <i>XGBoost_GBDT</i> achieved the lowest "
            "holdout MAE ($113.47) and expanding CV MAE ($111.65), while <i>Random_Forest_XGB</i> achieved the lowest "
            "unseen-city MAE ($119.81) but trailed on expanding CV MAE ($119.52). We selected <b>Ensemble_LGBM_CatBoost_XGB</b> "
            "(equal-weight blend of XGBoost_GBDT, LightGBM_GBDT, and CatBoost_GBDT) because it delivered the best expanding CV "
            "RMSE ($626.32) and R² (0.82610), virtually tied XGBoost on expanding CV MAE ($111.87), and reduces variance across "
            "depth-wise, leaf-wise, and symmetric oblivious tree families when forecasting Nov–Dec 2025.",
            st["body"],
        )
    )

    # 7. Final Model Training Details
    story.append(Paragraph("7. Final Model Training & Pipeline Details", st["h1"]))
    tr_meta = p5["training"]
    story.append(
        Paragraph(
            f"The final pipeline was fitted on all {tr_meta['total_train_rows']:,} rows of <i>train-test.csv</i> ({tr_meta['train_date_range']}) "
            f"using {tr_meta['feature_count']} engineered features (<i>quote_signal</i> excluded). Applying the validated training-only "
            f"RPM filter [1.0, 4.0] retained <b>{tr_meta['eligible_train_rows']:,} eligible loads</b> (excluding {tr_meta['excluded_outlier_rows']} "
            f"corrupted target outliers). Component models trained cleanly in "
            f"XGBoost {tr_meta['fit_seconds']['XGBoost_GBDT']}s, LightGBM {tr_meta['fit_seconds']['LightGBM_GBDT']}s, and "
            f"CatBoost {tr_meta['fit_seconds']['CatBoost_GBDT']}s, and were serialized to <i>artifacts/final_model_bundle.joblib</i>.",
            st["body"],
        )
    )

    # 8. Validation Prediction Summary
    story.append(Paragraph("8. Validation Prediction Summary (12,000 Loads)", st["h1"]))
    vp = p5["validation_predictions"]
    vp_ov = vp["overall"]
    vp_rows = [
        ["Segment", "Count", "Min", "Median", "Mean", "p95", "Max"],
        ["All Validation Loads", f"{vp_ov['count']:,}", f"${vp_ov['min']:.2f}", f"${vp_ov['median']:.2f}", f"${vp_ov['mean']:.2f}", f"${vp_ov['p95']:.2f}", f"${vp_ov['max']:.2f}"],
        ["Dry Van", f"{vp['by_equipment']['Dry Van']['count']:,}", f"${vp['by_equipment']['Dry Van']['min']:.2f}", f"${vp['by_equipment']['Dry Van']['median']:.2f}", f"${vp['by_equipment']['Dry Van']['mean']:.2f}", f"${vp['by_equipment']['Dry Van']['p95']:.2f}", f"${vp['by_equipment']['Dry Van']['max']:.2f}"],
        ["Flatbed", f"{vp['by_equipment']['Flatbed']['count']:,}", f"${vp['by_equipment']['Flatbed']['min']:.2f}", f"${vp['by_equipment']['Flatbed']['median']:.2f}", f"${vp['by_equipment']['Flatbed']['mean']:.2f}", f"${vp['by_equipment']['Flatbed']['p95']:.2f}", f"${vp['by_equipment']['Flatbed']['max']:.2f}"],
        ["Reefer", f"{vp['by_equipment']['Reefer']['count']:,}", f"${vp['by_equipment']['Reefer']['min']:.2f}", f"${vp['by_equipment']['Reefer']['median']:.2f}", f"${vp['by_equipment']['Reefer']['mean']:.2f}", f"${vp['by_equipment']['Reefer']['p95']:.2f}", f"${vp['by_equipment']['Reefer']['max']:.2f}"],
    ]
    story.append(make_table(vp_rows, [1.65 * inch, 0.75 * inch, 0.85 * inch, 0.90 * inch, 0.90 * inch, 0.95 * inch, 1.00 * inch], st))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            f"Implied validation RPM ranges from ${vp['pred_rpm']['min']:.4f}/mi to ${vp['pred_rpm']['max']:.4f}/mi "
            f"(median ${vp['pred_rpm']['median']:.4f}/mi, consistent with historical $2.1453/mi). Seen-city loads "
            f"({vp['seen_cities_rows']:,}) average ${vp['seen_cities_mean_rate']:.2f}, while unseen-city loads "
            f"({vp['unseen_cities_rows']:,}) average ${vp['unseen_cities_mean_rate']:.2f}. All 12,000 IDs, column names, "
            f"ordering, finiteness, and positivity checks passed via <i>src/verify_submission.py</i>.",
            st["body"],
        )
    )

    # 9. December Prediction Chart
    story.append(Paragraph("9. Fixed December 2025 Prediction Chart", st["h1"]))
    dp = p5["december_predictions"]["overall"]
    story.append(
        Paragraph(
            f"Across all 31 days of December 2025 (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb), predicted rates range "
            f"from <b>${dp['min']:.2f}</b> ($2.2971/mi on Sun Dec 14) to <b>${dp['max']:.2f}</b> ($2.3539/mi on Thu Dec 18), "
            f"with a median of <b>${dp['median']:.2f}</b> and mean of <b>${dp['mean']:.2f}</b> (std ${dp['std']:.2f}). "
            f"The curve captures realistic mid-week peaks and weekend softening consistent with training seasonality.",
            st["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(OUT_DIR / "candidate_december.png", max_width=6.9 * inch),
                Paragraph(
                    "Figure 3: Generated December 2025 daily rate curve produced by src/verify_submission.py following the "
                    "score.py chart specification.",
                    st["caption"],
                ),
            ]
        )
    )

    # 10. Limitations & Conclusion
    story.append(Paragraph("10. Limitations & Conclusion", st["h1"]))
    story.append(Paragraph("• <b>Extreme Target Outliers:</b> Training-only filtering of 1.4% corrupted labels improves accuracy on normal loads (holdout normal R² = 0.9963, MAE ~$58.83), but any extreme corrupted labels in Spotter's hidden test set will disproportionately inflate squared-error metrics (RMSE ~$635).", st["bullet"]))
    story.append(Paragraph("• <b>Holiday & Year-End Extrapolation:</b> Because training ends Oct 31, 2025, tree models cannot observe late-November or December holiday surges via monotonic date features and rely on cyclical calendar encodings plus market_index (or training DOW medians on the reduced December chart schema).", st["bullet"]))
    story.append(Paragraph("• <b>Conclusion:</b> Through strict chronological validation, diagnostic EDA (identifying sign-flipped weights, target outliers, and quote_signal regime collapse), unseen-city spatial engineering, and multi-architecture GBDT ensembling, the solution cuts historical validation MAE by 50.6% over the baseline and passes all submission schema and integrity checks.", st["bullet"]))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    reader = PdfReader(str(pdf_path))
    print(f"Generated {pdf_path} ({len(reader.pages)} pages)")
    return pdf_path


if __name__ == "__main__":
    generate_pdf()
