# Transparency and decision log

Every analytic decision, when it was made, what data had been seen at that point, and its risk of bias. Nothing was changed silently. AI assistance (Claude, Anthropic) was used to write code and documents under the author's direction; all numbers come from the code in this repository.

| # | Date | Decision | Data seen before deciding | Risk of bias / note |
|---|---|---|---|---|
| 1 | 2026-12-04 | Question: predict incident diabetes in non-diabetic adults from routine check-up data | None | — |
| 2 | 2026-12-04 | Data: China (Chen 2018) for development, NAGALA Japan for external validation. Chosen because both are open (CC0), longitudinal, non-diabetic at baseline | Published papers only | Check-up populations, not outpatient clinics (closest open analogue) |
| 3 | 2026-12-05 | Exclude `FPG of final visit` and `Diabetes diagnosed during followup` (outcome information → leakage) | Column names and summary statistics | Removes leakage |
| 4 | 2026-12-05 | Japan sex coded 1 = men, 0 = women (header wrong; counts match paper) | Value counts | Low |
| 5 | 2026-12-05 | Plausibility limits; implausible values set to missing (not deleted) | Distributions (all data, no models) | Low; limits documented in `04_eda.py` |
| 6 | 2026-12-05 | **FPG range mismatch** (Japan has no FPG ≥ 6.1): main model on all China + sensitivity analysis FPG < 6.1 | EDA incidence by FPG band | Decided before any model was fitted |
| 7 | 2026-12-05 | Alcohol excluded (2% vs 24% "current drinker": incompatible definitions) | EDA | Loses a possible predictor |
| 8 | 2026-12-05 | 13 shared predictors; weight excluded (redundant with BMI) | EDA | — |
| 9 | 2026-12-05 | Split 70/30 stratified, 5-fold CV inside training (author chose over 80/10/10) | Event counts only | — |
| 10 | 2026-12-05 | Iterative imputation fitted on training only; site as auxiliary; outcome not used; bounds added after first run produced HDL −1.27 | Training imputed values | Imputer change made before any model fitting |
| 11 | 2026-12-05 | 3-year horizon | Follow-up distribution | — |
| 12 | 2026-12-05 | Logistic & Cox unpenalised; XGBoost tuned on 8-setting grid by CV log-loss, no class re-weighting | Training CV only | — |
| 13 | 2026-12-05 | **Test set opened once** (Step 8); models not changed afterwards except decision 14 | Test results | — |
| 14 | 2026-12-05 | **Recalibration** of logistic/XGBoost to 3 years (author chose option A): intercept shift fitted on **training** out-of-fold predictions; test used only to check | Test calibration (O/E 0.60) | Post-test change of intercept only; ranking unchanged; fitted without test data |
| 15 | 2026-12-05 | Low-SBP SHAP artefact found after testing → **reported as limitation, model NOT changed** (monotonic constraints deferred to next version) | Test SHAP | Avoids tuning on test results |
| 16 | 2026-12-05 | Japan opened once (Step 10) with locked models; Japan intercept update shown only as a demonstration (half A / half B), not adopted | Japan results | — |
| 17 | 2026-12-05 | Recommended model = recalibrated logistic regression (equal discrimination to XGBoost in Japan, best calibration, transparent) | All results | Choice made after external validation; reported as such |
| 18 | 2026-12-05 | Release refactor: models exported to JSON (no pickle), `assert` → explicit errors, checksum-verified downloads; pre-release syntax check found and fixed one error in `08c_export_models.py` | — | — |
| 19 | 2026-12-05 | Full pipeline re-run from raw data after the refactor: every printed result in steps 02–11 identical to the previous run (only run times differ); all four `models/*.json` files byte-identical (SHA-256 in `models/SHA256SUMS`) | Previous logs | Verified reproducibility |
| 20 | 2026-12-05 | **Post-hoc** sensitivity analysis requested by the author after all results: adding family history of diabetes (China only; not recorded in Japan, which is why it was excluded from the main model). Adjusted OR 2.38 but no gain in 3-year AUC (−0.0006); released model unchanged | All results | Post-hoc, labelled as such; does not alter any reported model |
