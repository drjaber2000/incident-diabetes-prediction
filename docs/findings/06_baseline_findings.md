# Step 6 — Baseline models (2026-12-05)

Script: `notebooks/06_baseline_models.py` · shared features: `notebooks/features.py` · output: `outputs/06_baseline_models_output.txt`
Tables: `outputs/tables/06_odds_and_hazard_ratios.csv`, `06_cv_results.csv` · figure: `outputs/figures/06_cox_forest_plot.png`
Saved models: `outputs/models/baseline_models.joblib` (fitted on full training set)

## Performance (5-fold CV inside training set, 148,283 people / 2,922 events)
| Model | Metric | Mean ± SD |
|---|---|---|
| Logistic | AUC (diabetes during follow-up) | 0.906 ± 0.006 |
| Cox | AUC of 3-year risk | 0.902 ± 0.006 |
| Cox | Harrell's C-index | 0.917 ± 0.010 |

Calibration-in-the-large (Cox, 3-year risk, training): predicted 1.20% vs observed Kaplan-Meier 1.17%.

## Coefficients — interpretation cautions
- FPG dominates (HR 6.6 per mmol/L), then ALT (2.3 per doubling), age (1.5 per 10 y), TG (1.4 per doubling), BMI (1.09 per kg/m²).
- **HDL HR 3.57 (>1) is a suppression/adjustment effect, not biology.** Univariable HDL is protective (HR 0.56; crude incidence 3.5% lowest vs 1.5% highest quintile). The sign flips only after adjusting for correlated TG, FPG, BMI. Persists in complete cases (HR 2.71) → not an imputation artefact.
- **AST HR 0.30 with ALT HR 2.3**: collinear liver enzymes; together they encode a low AST/ALT ratio (fatty-liver pattern), which is a known diabetes risk marker.
- **Smoking HR < 1 in Cox** is an artefact of 72% imputation with site-dependent missingness: adjusting for site (diagnostic only) gives HR 1.10; complete cases give 1.01.
- Lesson: in a prediction model, individual coefficients are not causal effects ("Table 2 fallacy"). Judge the model by discrimination and calibration, and do not present these HRs as risk-factor effects.

## Note on the time variable
Diabetes was detected at scheduled check-ups (largely final-visit FPG), so event times are visit times (interval-censored), and all China participants have ≥ 2 y follow-up. Cox and logistic therefore perform almost identically here.
