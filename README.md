# Spotter Freight Rate Prediction

End-to-end machine learning pipeline for truckload freight `posted_rate` prediction, built for the Spotter Machine Learning Engineer assessment.

## Overview

- **Objective:** Predict freight load rates (`posted_rate` in USD) for 12,000 future loads (`2025-11-01` to `2025-12-31`) and a 31-day fixed-lane December 2025 benchmark (`Lexington` to `Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb), trained on `48,000` historical loads (`2025-01-01` to `2025-10-31`).
- **Key Findings & Design Choices:**
  - **Chronological & Unseen-City Validation:** Evaluated on a 2-month future holdout (`2025-09`–`2025-10`), a 3-fold expanding temporal CV (`Jul`, `Aug`, `Sep–Oct`), and an 8-city unseen-city stress test (`12.1%` of validation loads involve cities unseen during training).
  - **Data-Quality Mitigation:** Corrected `292` sign-flipped negative weights via `abs(weight)` with indicator flags, imputed missing weights/market indices strictly from training-fold medians, and filtered training-only extreme target outliers (`rpm` outside `[1.0, 4.0]`) while keeping all validation targets unfiltered.
  - **Excluded `quote_signal`:** Controlled ablation showed `quote_signal` alternates correlation sign across months and degrades to uncorrelated noise (`~2.05 ± 0.22`) in August and Nov–Dec 2025; excluding it prevented a `+111%` MAE spike in the August noise regime (`$82.18` without vs. `$173.26` with).
  - **Selected Model:** `Ensemble_LGBM_CatBoost_XGB` (equal-weight blend of `XGBoost_GBDT`, `LightGBM_GBDT`, and `CatBoost_GBDT` predicting `rate_per_mile * distance`), achieving expanding CV `MAE = $111.87`, `RMSE = $626.32`, `R² = 0.82610` (`-50.6%` MAE vs. the equipment-RPM baseline), and holdout normal-load `R² = 0.9963`. *(Note: All reported metrics are historical CV metrics; official ground-truth evaluation is performed by Spotter after submission.)*

## Repository Structure

```text
.
├── src/
│   ├── eda.py                    # Exploratory data analysis & diagnostic charts
│   ├── features.py               # Leakage-free FreightFeaturePipeline (47 features)
│   ├── train_experiments.py      # Phase 4 ablations, chronological CV & model comparison
│   ├── train_and_predict.py      # Final ensemble training & prediction generation
│   ├── verify_submission.py      # Independent output verification & December chart
│   └── generate_report.py        # Technical PDF report builder
├── validation_predictions.csv    # 12,000 predicted load rates (load_id,predicted_rate)
├── december_predictions.csv      # 31 daily predictions for Dec 2025 fixed lane
├── candidate_december.png        # Generated December 2025 rate curve
├── Spotter_Freight_Rate_ML_Report.pdf  # Final technical report
├── final_submission_checklist.md # Pre-submission verification checklist
├── requirements.txt              # Tested Python dependencies
├── .gitignore
└── README.md
```

## Technologies Used

- **Python 3.12**
- **Data & Numerics:** `numpy`, `pandas`, `scipy`
- **Gradient Boosting:** `lightgbm`, `xgboost`, `catboost`
- **Visualization & Reporting:** `matplotlib`, `reportlab`, `pypdf`, `joblib`

## Local Setup & Data Placement

Original Spotter assessment datasets are **not** included in this repository. To reproduce training and inference locally:

1. Place the original assessment files in the project root (or a local `data/` directory, which is excluded via `.gitignore`):
   - `train-test.csv`
   - `validation.csv`
   - `validation-predictions-template.csv`
   - `december-chart-inputs.csv`
2. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Execution Commands

```bash
# 1. Exploratory data analysis & charts -> outputs/eda_charts/
python src/eda.py

# 2. Controlled ablations, chronological CV & model comparison -> outputs/
python src/train_experiments.py

# 3. Train final ensemble & generate predictions -> outputs/ & artifacts/
python src/train_and_predict.py

# 4. Verify prediction schemas, IDs, constraints & generate candidate_december.png
python src/verify_submission.py

# 5. Build technical PDF report -> reports/Spotter_Freight_Rate_ML_Report.pdf
python src/generate_report.py
```
