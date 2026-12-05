# Clinical AI project pipeline — 3-year diabetes risk for population health management

*A complete, step-by-step account of this project, from the clinical question to a deployable product. Written for the author's review and for anyone who wants to repeat or audit the work. Jaber Abdullah, MD · 2026-12-05.*

Each step lists: **Goal → What we did → Code → Result → Figure/Table → Lesson**.

---

## Phase 0 — The problem and the value

**Clinical question.** Among adults without diabetes, who will develop diabetes within the next 3 years, using only data already collected at routine visits?

**Why it matters for population health management (PHM).** Type 2 diabetes can be delayed or prevented in high-risk people (structured lifestyle programmes cut incidence by up to ~58% in trials, and ~25–30% in real-world programmes). A PHM programme covering ~3 million people cannot offer intensive prevention to everyone. A risk model lets the programme **focus resources on the few who will develop most of the cases**.

**Success criteria defined up-front.**
- Discrimination: AUC ≥ 0.80 in an external population.
- Calibration: observed/expected (O/E) between 0.8 and 1.2.
- Usefulness: top 20% of predicted risk should contain ≥ 60% of future cases.
- Transparency: explainable to clinicians and patients.

**Reporting standard:** TRIPOD+AI (development + external validation of a prediction model).

---

## Phase 1 — Data sourcing and governance

### Step 1. Choose the data
- **Goal:** real longitudinal data on non-diabetic adults followed over repeated visits.
- **What we did:** compared open cohorts; chose two CC0 datasets on Dryad:
  - Development: **Chen et al. 2018, China** — 211,833 adults, 32 check-up sites, median follow-up 3.1 y, 4,174 incident cases.
  - External validation: **NAGALA, Japan** — 15,464 adults, median follow-up 5.4 y, 373 cases.
  - Gated "gold-standard" cohorts (Framingham, MESA, UK Biobank) require applications — noted as future options.
- **Code:** `notebooks/00_download_data.py` (fixed HTTPS URL, SHA-256 verification; Japan downloaded manually because Dryad blocks scripts).
- **Lesson:** open check-up cohorts are the closest freely available analogue to outpatient follow-up; state this limitation honestly.

### Governance in a real deployment (Saudi PHM)
Data-sharing agreement; ethics/IRB approval or exemption; Personal Data Protection Law (PDPL) compliance; de-identification; access logging; cybersecurity controls (see `SECURITY_REPORT.md`).

---

## Phase 2 — Understand and clean the data

### Step 2. Load and inspect (`02_load_inspect.py`)
- **What we did:** read both Excel files; printed columns, types, first rows, missingness, summary statistics.
- **Result:** China 211,833 × 25; Japan 15,464 × 31. Found: Chinese characters in headers (needed UTF-8), China HDL 45% / AST 58% / smoking 72% missing, implausible values (HDL 0, cholesterol 0.02), Japan sex header wrong (0/1 not 1/2), Japan smoking coded opposite to China.
- **Lesson:** ten minutes of inspection found four problems that would silently corrupt a model.

### Step 3. Define cohort and outcome (`03_define_cohort.py`)
- **What we did:** renamed columns; harmonised sex (1 = male), smoking (current/former), alcohol; outcome = `event` (diabetes) and `time_years`; **removed leakage columns** (final-visit FPG, self-reported diagnosis); eligibility checks (baseline FPG < 7.0; Japan HbA1c < 6.5).
- **Result:** no exclusions needed (authors had already applied criteria). China 211,833 / 4,174 events (6.3 per 1,000 person-years); Japan 15,464 / 373 (4.0 per 1,000 PY).
- **Lesson — data leakage:** a predictor must be available *at the moment of prediction*. Final-visit FPG would have given AUC ≈ 1.0 and a useless model.

### Step 4. Exploratory analysis (`04_eda.py`)
- **What we did:** plausibility limits (impossible values → missing); Table 1 by outcome with standardised mean differences (SMD); China-vs-Japan case-mix; incidence by FPG and BMI band; missingness by site.
- **Result:** strongest signals FPG (SMD 1.5), age (1.0), BMI (0.9). Incidence rises 1 → 4 → 17 → 91 per 1,000 PY across FPG bands. Same BMI gradient in both countries. **Japan has no one with FPG ≥ 6.1** (spectrum mismatch); alcohol definitions incompatible (2% vs 24%); smoking missingness depends on site (4–99%).
- **Figures:** `04_distributions_by_outcome_china.png`, `04_incidence_by_fpg_bmi.png`, `04_missing_by_site_china.png`. **Tables:** `table1_china.csv`, `table1_japan.csv`, `casemix_china_vs_japan.csv`.
- **Decisions:** sensitivity analysis FPG < 6.1; exclude alcohol.
- **Lesson:** with 200,000 people every p-value is < 0.001 — use effect sizes (SMD).

---

## Phase 3 — Prepare the data

### Step 5. Split and impute (`05_split_impute.py`)
- **What we did:** 13 shared predictors; **stratified 70/30 split** (train 148,283 / 2,922 events; test 63,550 / 1,252); **iterative (MICE-style) imputation fitted on training only**, log-transform for skewed labs, site as auxiliary variable, outcome *not* used, plausibility bounds.
- **Result:** first run imputed HDL = −1.27 → fixed with bounds. Imputed AST matches observed; imputed HDL correct mean but narrower spread (expected); imputed smoking = probability (0–1).
- **Figure:** `05_observed_vs_imputed.png`.
- **Why 70/30 + CV rather than 80/10/10:** larger test set (1,252 vs ~420 events) → AUC CI ±0.007 vs ±0.013 and more reliable calibration; CV uses all training data for tuning.
- **Lesson:** split first, then let anything "learn" only from training data.

---

## Phase 4 — Build the models

### Step 6. Classical baselines (`06_baseline_models.py`, `features.py`)
- **What we did:** logistic regression (odds ratios) and Cox proportional hazards (hazard ratios, 3-year risk = 1 − S(3)); clinical units (per 10 y, per doubling of TG/ALT/AST); 5-fold CV.
- **Result:** CV AUC logistic 0.906, Cox 0.902, C-index 0.917. FPG HR 6.6 per mmol/L.
- **Figure:** `06_cox_forest_plot.png`. **Table:** `06_odds_and_hazard_ratios.csv`.
- **Lesson — Table 2 fallacy:** HDL HR 3.57, AST HR 0.30, smoking HR 0.68 are adjustment/collinearity/imputation artefacts, *not* biology (univariable HDL HR 0.56). Do not present prediction-model coefficients as risk-factor effects. These artefacts later **damaged the Cox model in Japan**.

### Step 7. Machine learning — XGBoost (`07_xgboost.py`)
- **What we did:** gradient-boosted trees; grid of depth (2–6) × learning rate (0.03, 0.1); early stopping on CV log-loss; **no class re-weighting** (would destroy calibration).
- **Result:** best depth 3, learning rate 0.03, 359 trees; CV AUC 0.916 vs logistic 0.906 (better in 5/5 folds). Depth 6 overfits (train 0.948, CV falls).
- **Figure:** `07_xgb_importance.png`. **Tables:** `07_xgb_tuning.csv`, `07_xgb_vs_logistic_cv.csv`.

---

## Phase 5 — Evaluate honestly

### Step 8. Locked test set (`08_evaluate_test.py`)
- **What we did:** opened the test set once; AUC with 1,000 bootstrap CIs; calibration (O/E, slope, decile plot vs Kaplan-Meier 3-year risk); decision curve analysis; FPG < 6.1 sensitivity.
- **Result:** AUC logistic 0.901, Cox 0.897, XGBoost 0.909 (difference +0.008, CI +0.004 to +0.012). **Logistic & XGBoost over-predicted 3-year risk (O/E 0.60)** — they had learned "diabetes ever during follow-up", not "within 3 years".
- **Figures:** `08_calibration_test.png`, `08_decision_curve_test.png`.

### Step 8b. Recalibration (`08b_recalibrate.py`)
- **What we did:** intercept shift on the logit scale fitted on **training out-of-fold** predictions so mean risk = observed 3-year risk; test only used to check.
- **Result:** O/E 0.60 → 1.01; AUC unchanged; all three models equivalent in net benefit.
- **Figure:** `08b_calibration_recalibrated.png`.
- **Lesson:** an excellent AUC can still give patients wrong numbers. Always match the model's learned horizon to the clinical question.

### Step 8c. Export to safe formats (`08c_export_models.py`, `model_io.py`)
- Models saved as JSON coefficients / XGBoost native JSON (no pickle); verified to reproduce predictions to 1e-15.

### Step 9. Explainability — SHAP (`09_shap.py`)
- **What we did:** exact TreeSHAP on the test set; beeswarm, dependence, interaction, individual waterfall plots.
- **Result:** FPG > age > BMI > ALT > TG. FPG flat below ~5.0 then steep; BMI rises from ~22 (Asian cut-offs); age plateaus after 65; **HDL protective** (correct, unlike Cox); **age × BMI interaction** reproduced (BMI matters more < 45 y). Artefact: low SBP slightly raises risk → reported, not fixed after testing.
- **Figures:** `09_shap_beeswarm.png`, `09_shap_dependence.png`, `09_shap_bmi_by_age.png`, `09_shap_waterfall_high.png`, `09_shap_waterfall_typical.png`.

---

## Phase 6 — External validation

### Step 10. Japan (`10_external_validation_japan.py`)
- **What we did:** locked models applied unchanged; identical 3-year outcome definition in both countries; benchmark = China FPG < 6.1.
- **Result (3-year AUC):** logistic **0.856**, XGBoost 0.865 (difference not significant), Cox 0.800. Calibration: logistic **O/E 0.95** (no updating needed), XGBoost 1.26, Cox 0.78. Cox's implausible coefficients cost 0.05 AUC (0.851 without them).
- **Figures:** `10_auc_by_cohort.png`, `10_calibration_japan.png`, `10_decision_curve_japan.png`.
- **Lesson:** implausible coefficients predict poor transportability; local recalibration needs ≥ 100–200 local events.

### Step 11. Risk stratification for PHM (`11_risk_stratification.py`)
- **Result:** top 10% of predicted risk holds 79% (China) / 57% (Japan) of 3-year cases; top 20% holds **90% / 75%**; people in the top 20% have 12–39× the risk of the rest.
- **Figure:** `11_case_capture_curve.png`. **Table:** `11_risk_stratification.csv`.

### Step 12. Post-hoc sensitivity: family history (`12_sensitivity_family_history.py`)
- **Why:** family history of diabetes was excluded from the main model because Japan did not record it (every predictor must exist in both cohorts). The author asked afterwards how much it would add.
- **What we did:** China only; refitted the logistic model with 13 vs 14 predictors on the same training set; paired-bootstrap comparison of 3-year AUC on the test set.
- **Result:** recorded in only 2% of people; adjusted OR 2.38 (1.92–2.95), but 3-year AUC 0.933 → 0.932 (no gain). Only 14 of 543 three-year cases had it recorded, and their diagnoses came later.
- **Lesson:** a strong risk factor adds nothing if it is rarely recorded. Test it again where it is captured systematically (Phase A). Labelled post-hoc (decision 20); released model unchanged.

**Final model:** recalibrated logistic regression — equal discrimination to XGBoost externally, best calibration, fully transparent (13 coefficients).

---

## Phase 7 — From model to product (deployment plan for a 3-million PHM population)

### 7.1 Use case and workflow
1. **Monthly batch scoring** of all adults ≥ 20 without diabetes who have the 13 inputs from the last 12 months (lab + vital signs in the EHR / data warehouse).
2. **Risk tiers:** top 5% "very high", next 15% "high", rest "routine" (thresholds re-set after local calibration).
3. **Actions:** very high/high → HbA1c/OGTT confirmation, enrolment offer in a structured lifestyle programme, care-coordinator follow-up; routine → standard screening interval.
4. **Clinician view:** risk %, tier, top contributing factors (from coefficients), recommended action; clinician can override.

### 7.2 Illustrative population impact (assumptions stated; must be replaced by local data)
| Item | Assumption | Number |
|---|---|---|
| Enrolled population | given | 3,000,000 |
| Adults ≥ 20 | ~60% | 1,800,000 |
| Without known diabetes | ~80% | 1,440,000 |
| 3-year incidence | 3% (scenario; local data needed) | ~43,000 new cases |
| Targeted (top 20%) | | 288,000 people |
| Future cases inside the targeted group | 75–90% (Japan–China) | ~32,000–39,000 |
| Prevented if 50% enrol and programme cuts incidence 25% | | **~4,000–4,900 cases in 3 years** |
| Same effort offered at random | 20% of cases found | ~1,100 prevented |
→ Targeting is about **4× more efficient** than untargeted outreach for the same programme capacity.

### 7.3 Phased rollout
| Phase | Duration | Content | Go/no-go criterion |
|---|---|---|---|
| A. Local retrospective validation | 3–4 months | Score historical Saudi cohort (≥ 2–3 y follow-up), measure AUC, O/E, subgroup fairness; recalibrate intercept | AUC ≥ 0.75, O/E 0.8–1.2 after recalibration, no subgroup AUC < 0.70 |
| B. Silent pilot | 6 months | Score prospectively in 1–2 clusters, no action taken, compare with outcomes; test data pipeline, security, IT integration | Data completeness ≥ 80%, pipeline uptime ≥ 99% |
| C. Active pilot | 12 months | Risk tiers drive outreach in pilot clusters; usual care elsewhere (stepped-wedge if possible) | Uptake, HbA1c/OGTT yield, programme enrolment, user acceptance |
| D. Scale-up | from year 2 | All clusters; monitoring dashboard; annual recalibration | Ongoing monitoring thresholds |

### 7.4 Governance, regulation, security
- Clinical AI governance committee (owner, clinical lead, data protection officer, cybersecurity).
- Saudi regulatory review: SFDA requirements for software/AI as a medical device (risk classification), PDPL for personal data, national cybersecurity controls (NCA) for hosting and access.
- Security controls: see `SECURITY_REPORT.md` (data minimisation, role-based access, encryption, audit logs, model integrity checks, change control).
- Monitoring: drift, completeness, O/E and AUC by subgroup; recalibration triggers (O/E outside 0.8–1.2); suspension trigger (AUC < 0.75).

---

## Phase 8 — Dissemination
- **Paper:** TRIPOD+AI development-and-external-validation study, target *BMJ Health & Care Informatics*.
- **Code:** public GitHub repository (this one) with model card, transparency log, security report; manuscript drafts in a private archive until acceptance.
- **Leadership pack:** slide deck + 2-page policy brief.

## Figure and table index
| Item | File | Used in |
|---|---|---|
| Distributions by outcome | `outputs/figures/04_distributions_by_outcome_china.png` | Supplement |
| Incidence by FPG/BMI | `04_incidence_by_fpg_bmi.png` | Paper Fig 2, pitch |
| Missingness by site | `04_missing_by_site_china.png` | Supplement |
| Observed vs imputed | `05_observed_vs_imputed.png` | Supplement |
| Cox forest plot | `06_cox_forest_plot.png` | Supplement |
| XGBoost importance | `07_xgb_importance.png` | Supplement |
| Calibration (before) | `08_calibration_test.png` | Supplement |
| Decision curve (China) | `08_decision_curve_test.png` | Supplement |
| Calibration before/after recalibration | `08b_calibration_recalibrated.png` | Paper Fig 3 |
| SHAP beeswarm | `09_shap_beeswarm.png` | Paper Fig 5 |
| SHAP dependence | `09_shap_dependence.png` | Supplement |
| BMI × age | `09_shap_bmi_by_age.png` | Supplement |
| Waterfall (high / typical) | `09_shap_waterfall_*.png` | Supplement, pitch |
| AUC by cohort | `10_auc_by_cohort.png` | Paper Fig 4, pitch |
| Japan calibration | `10_calibration_japan.png` | Paper Fig 4 |
| Japan decision curve | `10_decision_curve_japan.png` | Supplement |
| Case-capture curve | `11_case_capture_curve.png` | Paper Fig 6, pitch |
| Table 1 China / Japan | `outputs/tables/table1_*.csv` | Paper Table 1 |
| Odds/hazard ratios | `06_odds_and_hazard_ratios.csv` | Supplement |
| Performance | `08_discrimination.csv`, `10_external_validation.csv` | Paper Table 2 |
| Risk stratification | `11_risk_stratification.csv` | Paper Table 3, pitch |
