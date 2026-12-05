# Step 8 — China test-set evaluation (2026-12-05)

Script: `notebooks/08_evaluate_test.py` · output: `outputs/08_evaluate_test_output.txt`
Tables: `outputs/tables/08_*.csv` · figures: `outputs/figures/08_calibration_test.png`, `08_decision_curve_test.png`
Test set: 63,550 people, 1,252 events; opened once, models not refitted.

## Discrimination (bootstrap 1,000, 95% CI)
| Subset | Logistic AUC | Cox AUC | XGBoost AUC | XGB − Logistic |
|---|---|---|---|---|
| All (FPG < 7.0) | 0.901 (0.892–0.910) | 0.897 (0.888–0.906) | 0.909 (0.901–0.917) | +0.008 (+0.004 to +0.012) |
| FPG < 6.1 (n=61,373, 686 events) | 0.847 (0.834–0.861) | 0.840 (0.826–0.854) | 0.861 (0.848–0.873) | +0.014 (+0.007 to +0.021) |
C-index ≈ 0.92 for all three (all test); ≈ 0.87 (FPG < 6.1).
CV estimates from Step 6/7 were confirmed (0.906 → 0.901; 0.916 → 0.909): little optimism.

## Calibration at 3 years (observed = Kaplan-Meier 1.20%)
| Model | Mean predicted | O/E | Slope | Top decile pred → obs |
|---|---|---|---|---|
| Logistic | 2.00% | 0.60 | 0.97 | 14.2% → 9.8% |
| Cox | 1.22% | 0.99 | 1.05 | 8.3% → 9.9% |
| XGBoost | 1.99% | 0.60 | 0.96 | 14.6% → 9.7% |

Logistic and XGBoost over-predict 3-year risk by ~40%: **horizon mismatch, not model failure**. They were trained on "diabetes at any time during follow-up" (up to 7.6 y; 1.97% of the test set, which they match exactly), not "within 3 years". Slopes ≈ 1 → ranking/spread is right; only the baseline level is off. Cox, which models time, is calibrated at 3 years.

## Decision curve (3 years)
All three models give positive net benefit vs treat-all / treat-none for thresholds ≈ 1–24%; curves almost overlap. At a 5% threshold: ~0.5–0.6 net true cases found per 100 people screened. Cox slightly ahead at low thresholds (because it is calibrated).

## 8b — Recalibration to 3 years (decision A, 2026-12-05)
Script: `notebooks/08b_recalibrate.py`. Intercept-only update on the logit scale, fitted on training-set out-of-fold predictions so mean risk = training KM 3-y risk (1.173%).
delta: logistic −0.620, XGBoost −0.627 (odds × 0.54). Stored in `outputs/models/recalibration_3y.json`.

| Test set | Mean pred | O/E | Slope | Top decile pred → obs |
|---|---|---|---|---|
| Logistic (recal) | 1.19% | 1.01 | 0.97 | 8.8% → 9.8% |
| Cox | 1.22% | 0.99 | 1.05 | 8.3% → 9.9% |
| XGBoost (recal) | 1.19% | 1.01 | 0.96 | 9.0% → 9.7% |

Net benefit at 5% threshold: 0.56 / 0.58 / 0.56 per 100. All three models now equivalent in calibration and clinical utility; XGBoost keeps a small AUC edge.
Mild residual under-prediction in the top decile (~1 percentage point) for all models.
