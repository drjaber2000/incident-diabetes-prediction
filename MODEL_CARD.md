# Model card — 3-year incident diabetes risk (recalibrated logistic regression)

*Version 1.0.0 · 2026-12-05 · Jaber Abdullah, MD · Research use only*

## Intended use
- **Purpose:** rank adults **without diabetes** by their risk of developing diabetes within **3 years**, to target prevention (confirmatory testing such as HbA1c/OGTT, structured lifestyle programmes) in **population health management**.
- **Users:** population health teams, primary-care programme managers, researchers.
- **Not for:** diagnosing diabetes; people with known diabetes, pregnancy, age < 20; individual treatment decisions without clinician review; any population where it has not been locally validated.

## Inputs (13 routine variables)
Age, sex, BMI, systolic and diastolic BP, fasting plasma glucose (must be < 7.0 mmol/L), total cholesterol, triglycerides, HDL, ALT, AST, current smoker, former smoker. Missing values must be imputed or measured; the model has no missing-value handling of its own.

## Output
Probability of incident diabetes within 3 years (0–1). Equation: `risk = 1 / (1 + exp(−(intercept_3y + Σ βᵢxᵢ)))`, coefficients in `models/logistic_3y.json`.

## Training data
211,833 adults (Rich Healthcare Group check-ups, 32 sites, 11 Chinese cities, 2010–2016); 70% training (148,283; 2,922 events). Diabetes = FPG ≥ 7.0 mmol/L at follow-up or self-report.

## Performance (3-year)
| Population | AUC (95% CI) | Calibration O/E | Slope |
|---|---|---|---|
| China held-out test (63,550) | 0.933 (0.922–0.942) | 1.01 | 0.99 |
| China test, FPG < 6.1 | 0.891 (0.871–0.910) | 0.87 | 1.04 |
| Japan external (15,464; 101 3-y events) | 0.856 (0.820–0.886) | 0.95 | 1.09 |

Top 20% of predicted risk holds 90% (China) / 75% (Japan) of 3-year cases.

## Limitations and risks
- Check-up populations in East Asia; no Middle-Eastern, African, European data. **Saudi performance unknown**: requires local validation and likely recalibration (Saudi incidence is expected to differ).
- Outcome from fasting glucose/self-report, no OGTT/HbA1c in development → some cases missed (under-ascertainment).
- 72% of smoking values imputed in development data; site-dependent missingness.
- **Family history of diabetes is not an input** (not recorded in the validation cohort). In China it was recorded for only 2% and added no discrimination (post-hoc analysis, step 12); it should be re-tested where recorded systematically.
- Coefficients are **not causal effects** (HDL coefficient ≈ null after adjustment despite protective univariable association).
- Dominated by FPG: performance falls when FPG range is narrow (AUC ~0.85–0.89 if FPG < 6.1).
- Japan validation has only 101 three-year events → wide CIs.

## Fairness checks performed
Same coding of sex/smoking across cohorts; performance reported overall and in the FPG < 6.1 subgroup. **Not yet done:** performance by sex, age band, nationality, region — required before deployment.

## Monitoring required in deployment
Monthly: input distributions (drift), proportion of missing inputs, predicted-risk distribution. Annually: observed vs predicted 3-year incidence (O/E), AUC, by subgroup. Recalibrate if O/E outside 0.8–1.2; suspend if AUC < 0.75.
