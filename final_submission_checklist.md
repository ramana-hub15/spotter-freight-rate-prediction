# Final Submission Checklist

Verified against all Spotter Machine Learning Engineer assessment requirements:

- [x] **Validation Predictions CSV (`submission/validation_predictions.csv`):**
  - Exact row count: `12,000`
  - Exact column names & order: `load_id,predicted_rate`
  - Exact `TE-000001`–`TE-012000` ID match & template ordering preserved (`0` missing, `0` duplicates)
  - All predictions finite and strictly positive (`$185.92` to `$6,784.52`, median `$2,034.13`)
- [x] **December Predictions CSV (`submission/december_predictions.csv`):**
  - Exact row count: `31` (`2025-12-01` to `2025-12-31`)
  - Exact column names & order: `pickup,delivery,distance,equipment,weight,date,predicted_rate`
  - All original fixed-lane input values preserved identically
  - All predictions finite and strictly positive (`$826.94` to `$847.41`, median `$839.75`)
- [x] **December Chart (`submission/candidate_december.png`):**
  - Generated following the `score.py` chart layout and visually verified
  - Embedded in Figure 3 of `Spotter_Freight_Rate_ML_Report.pdf`
- [x] **Technical Report (`submission/Spotter_Freight_Rate_ML_Report.pdf`):**
  - Opens cleanly (`5` pages via `pypdf`), contains all 10 required sections
  - Clearly distinguishes historical chronological CV metrics from Spotter's hidden official validation metrics
- [x] **Documentation & Dependencies (`submission/README.md`, `submission/requirements.txt`, `submission/.gitignore`):**
  - Complete overview, local dataset placement instructions, venv setup, and run commands
  - Verified dependencies matching tested runtime imports
  - `.gitignore` excludes `.venv/`, caches, credentials, large artifacts, and original assessment files
- [x] **Source Code (`submission/src/`):**
  - `eda.py`, `features.py`, `train_experiments.py`, `train_and_predict.py`, `verify_submission.py`, `generate_report.py` syntax-checked (`py_compile`)
- [x] **Original Assessment Files Protection:**
  - Zero original datasets, PDFs, or captured files inside `submission/` or Git staging
  - All 8 original root files verified unchanged via SHA-256 hashes
- [ ] **Manual User Actions Remaining:**
  1. Confirm GitHub visibility preference (private with recruiter access vs. public) and push local Git repository to GitHub remote.
  2. Record the 2–3 minute Loom video with camera on using `reports/loom_script.md`.
  3. Submit the GitHub URL, `validation_predictions.csv`, `Spotter_Freight_Rate_ML_Report.pdf`, and Loom link to Spotter.
