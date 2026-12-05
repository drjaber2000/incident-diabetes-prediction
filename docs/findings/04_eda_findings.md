# Step 4 — EDA findings (2026-12-05)

Script: `notebooks/04_eda.py` · output: `outputs/04_eda_output.txt` · tables: `outputs/tables/` · figures: `outputs/figures/04_*.png`
Cleaned files: `data/processed/china_clean.csv`, `japan_clean.csv`

## Implausible values → set to missing (limits in the script, `LIMITS`)
China: 1,043 values (mostly TG < 0.1 mmol/L = 868, HDL 104). Japan: 19 values (waist < 50 cm = 3).
Extreme-but-possible values kept (e.g. ALT 1,500).

## Strongest predictors (SMD, developed vs not)
China: FPG 1.54, age 1.00, BMI 0.88, SBP 0.73, weight 0.69, TG 0.60. Male 72% of cases vs 55%.
Japan: FPG 1.21, HbA1c 1.07, fatty liver 0.99 (60% of cases vs 17%), waist 0.92, BMI 0.86, HDL −0.77.
Incidence rises steeply with FPG and BMI, with near-identical gradients in both cohorts (BMI ≥ 30: 25 per 1,000 PY in both).

## Design issues to resolve before modelling
1. **FPG range mismatch (spectrum).** Japan has nobody with FPG ≥ 6.1 mmol/L (the NAGALA study excluded impaired fasting glucose). In China this band holds 7,193 people and 1,936 events (46% of all events). Options:
   - (a) Develop on all of China, validate in Japan — expect lower AUC in Japan (narrower range), not a fair test of transportability.
   - (b) Restrict development to FPG < 6.1 in both cohorts — like-for-like, a model for the "normal / mildly raised FPG" population.
   - (c) Do both: main model on all of China; sensitivity analysis restricted to FPG < 6.1.
   - **DECIDED 2026-12-05: (c) both.** Main model on all of China (FPG < 7.0); sensitivity analysis with both cohorts restricted to FPG < 6.1.
2. **Alcohol is not harmonisable.** **DECIDED: excluded from the shared model.** "Current drinker" = 2.2% in China vs 24% in Japan: different definitions. Recommend excluding alcohol from the shared model.
3. **Site-dependent missingness in China** (smoking 4–99% missing by site; HDL 15–62%). Handle in Step 5 (multiple imputation with site as an auxiliary variable, or missing-indicator), not by dropping people.
4. Case-mix differences China vs Japan (SMD > 0.3): FPG, total cholesterol higher in Japan; TG, AST, BMI lower in Japan.
