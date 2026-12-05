# Step 2 — Data inspection findings (2026-12-05)

Script: `notebooks/02_load_inspect.py` · full output: `outputs/02_load_inspect_output.txt`
Run with `PYTHONIOENCODING=utf-8` (China column names contain Chinese full-width brackets).

## China (development) — 211,833 rows × 25 columns, sheet "RC"
- Baseline FPG max 6.99 mmol/L → baseline diabetes already excluded by the authors.
- Follow-up min 2.0 y, median 3.0 y (inclusion required ≥ 2 y).
- **Outcome = `censor of diabetes at followup` (1 = diabetes)**: 4,174 events (2.0%). Despite the word "censor", 1 means the event happened.
  - 3,404 of the events have final-visit FPG ≥ 7.0; 1,304 are self-reported (`Diabetes diagnosed during followup`, blank for everyone else). Not a predictor — outcome information.
- `FPG of final visit` = outcome-time measurement → must NOT be used as a predictor (leakage).
- `CCR(umol/L)` is serum creatinine (units µmol/L), not creatinine clearance.
- Missing: HDL 45%, LDL 44%, AST 58%, BUN 10%, creatinine 5%, cholesterol/TG 2%.
- Smoking and drinking missing 72%, and missingness depends on **site** (1–96% recorded) → missing not at random by site.
- Implausible values to review: cholesterol 0.02, HDL 0, ALT 1508, creatinine 1117.
- Coding: gender 1 = male, 2 = female; smoking/drinking 1 = current, 2 = ever, 3 = never.

## Japan / NAGALA (validation) — 15,464 rows × 31 columns
- Almost no missing data (11 HDL mg/dL only; mmol/L column complete).
- **Sex label is wrong in the header**: values are 0/1, not 1/2. 1 = men (8,430), 0 = women (7,034) — matches the paper.
- `Incident DM 0/1`: 373 events (286 men, 87 women). Follow-up in **days** (median 1,967 ≈ 5.4 y).
- `Obesity phenotype 1-8` contains codes 0–111 → derived variable, not usable; we won't need it.
- Waist < 50 cm in 3 people → implausible, review.
- Baseline FPG max 6.05 mmol/L, HbA1c max 6.4% → baseline diabetes excluded.
- Smoking coded opposite to China: 1 = never, 2 = past, 3 = current. Alcohol given as g/week and 4 categories.

## Variables shared by both cohorts (candidate model inputs for external validation)
Age, sex, BMI, weight, SBP, DBP, FPG, total cholesterol, triglycerides, HDL, ALT, AST, smoking, alcohol.

China only: LDL, BUN, creatinine, family history of diabetes, height.
Japan only: HbA1c, waist, fatty liver, GGT, exercise.
