# Step 10 — External validation in Japan (2026-12-05)

Script: `notebooks/10_external_validation_japan.py` · output: `outputs/10_external_validation_output.txt`
Tables: `outputs/tables/10_*.csv` · figures: `outputs/figures/10_auc_by_cohort.png`, `10_calibration_japan.png`, `10_decision_curve_japan.png`
Models locked (fitted on China training; logistic & XGBoost with China 3-y recalibration). No refitting on Japan.

## 3-year outcome definition (same in both cohorts)
Cases = diabetes ≤ 3 y; controls = diabetes-free at 3 y; censored < 3 y without diabetes excluded from AUC only. Calibration uses Kaplan-Meier (everyone).
Japan: 15,464 people, 11,099 with known 3-y status, **101 events within 3 y**, observed 3-y risk 0.78%.

## Discrimination (3-year AUC, bootstrap 95% CI)
| Cohort | Logistic | Cox | XGBoost |
|---|---|---|---|
| China test, all (543 events) | 0.933 (0.922–0.942) | 0.934 (0.924–0.944) | 0.930 (0.920–0.940) |
| China test, FPG < 6.1 (250) | 0.891 (0.871–0.910) | 0.894 (0.873–0.913) | 0.884 (0.862–0.904) |
| **Japan, external (101)** | **0.856 (0.820–0.886)** | **0.800 (0.755–0.841)** | **0.865 (0.829–0.895)** |
XGBoost − logistic in Japan: +0.009 (−0.002 to +0.019), not significant. At the 3-y horizon in China, XGBoost's earlier advantage disappears (−0.002).
Fair benchmark for Japan is China FPG < 6.1 (~0.89): logistic/XGBoost lose ~0.02–0.03 AUC → good transportability.

## Why Cox transported worst
Its implausible coefficients (Step 6: HDL HR 3.57, AST HR 0.30, smoking HR 0.68 — artefacts of collinearity and site-dependent imputation) hurt in Japan, where HDL, AST and smoking are fully observed and smoking is common (current 22%, former 19% vs 4% former in China). Removing those terms: Cox AUC 0.800 → 0.851. Logistic barely affected (0.856 → 0.860).
**Lesson: biologically implausible coefficients are a warning sign for transportability, even when internal performance is excellent.**

## Calibration in Japan (observed 3-y KM risk 0.78%)
| Model | Mean pred | O/E | Slope | Top decile pred → obs |
|---|---|---|---|---|
| Logistic | 0.83% | 0.95 | 1.09 | 4.1% → 4.6% |
| Cox | 1.00% | 0.78 | 0.98 | 4.4% → 3.5% |
| XGBoost | 0.62% | 1.26 | 1.02 | 3.5% → 4.6% |
Logistic is well calibrated in Japan without any updating. XGBoost under-predicts by ~20%; Cox over-predicts by ~22%.

## Updating demo (Japan intercept fitted on random half A, checked on half B)
O/E in half B: logistic 1.04 → 1.21, Cox 0.86 → 1.22, XGBoost 1.38 → 1.20. With ~50 events per half, the observed risk differs between halves by chance, so the update did not reliably help. Lesson: local recalibration needs enough local events (≥ 100–200), otherwise it fits noise.

## Decision curve in Japan
Absolute 3-y risk is low (0.78%), so net benefit is small; positive for logistic/XGBoost at thresholds ≈ 1–10% (0.40 per 100 at 1%, 0.25 at 2%); Cox ≤ 0 from 5%. Useful thresholds in this lower-risk population are 1–2%, not 5%.

## Conclusion
The **recalibrated logistic regression** is the best-balanced final model: AUC 0.856 in Japan (comparable to XGBoost), best calibration without updating, simple and transparent (13 coefficients). XGBoost offers no significant discrimination gain at the 3-year horizon and is less well calibrated externally.
