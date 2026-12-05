# Step 9 — SHAP explainability (2026-12-05)

Script: `notebooks/09_shap.py` · output: `outputs/09_shap_output.txt` · figures: `outputs/figures/09_*.png` · tables: `outputs/tables/09_*.csv`
Explained: final XGBoost on the China test set (63,550). Additivity check passed (max error 9e-06). Waterfall base value includes the 3-year recalibration (delta −0.627).

## Global importance (mean |SHAP|, log-odds)
FPG 1.05 · Age 0.73 · BMI 0.36 · ALT 0.21 · TG 0.20 · SBP 0.10 · HDL 0.06 · TC 0.06 · Former smoker 0.06 · Current smoker 0.04 · AST 0.02 · Male 0.02 · DBP 0.01

## Shapes (dependence plots)
- **FPG**: flat below ~5.0 mmol/L, then steep near-linear rise in log-odds to 7.0 — a threshold logistic regression cannot represent.
- **BMI**: flat below ~21, rising from 22 to 35+ (Asian BMI cut-offs visible).
- **Age**: rises steadily 25–65, plateaus after ~65.
- **TG**: rises up to ~2.2 mmol/L then plateaus. **ALT**: steady rise (log scale).
- **HDL**: protective, as expected clinically (low HDL → higher risk), unlike the HR > 1 in the Cox model (Step 6 suppression).
- **Former smoker**: observed former smokers SHAP +0.16, observed never/current −0.06; imputed values +0.01 on average → behaves sensibly; the importance is driven by real former smokers, not an obvious site artefact.

## Interactions
Top: Age×FPG, Age×BMI, BMI×FPG, Age×TG, Age×ALT. BMI effect is steeper in age < 45 than ≥ 45 at BMI > 28 (SHAP ≈ +1.0 vs +0.7 at BMI 31), consistent with the age×BMI interaction reported by Chen et al. 2018.

## Implausible pattern (limitation)
**Low SBP (≤ 100 mmHg)**: 34% of these patients get SHAP > +0.2 for SBP although their observed incidence is the lowest (0.4%). A J-shaped artefact learned by the trees; mean SHAP in the group is only +0.04 and total risk stays very low, so clinical impact is negligible, but individual explanations could say "low BP increased risk". Remedy for a future version: monotonic constraints in XGBoost (FPG, age, BMI, SBP, TG, ALT increasing; HDL decreasing) — must be decided before, not after, final testing.
AST: low AST with high ALT → higher risk (AST/ALT-ratio / fatty-liver pattern).

## Individual examples
- High risk (3-y risk 35%, developed diabetes): FPG 6.82 (+3.33), age 64 (+0.67); low ALT and normal BMI pulled risk down.
- Typical (3-y risk 0.2%, no diabetes): FPG 4.34 (−1.26), BMI 19.1 (−0.55); SBP 93 gave +0.43 (the artefact above).
