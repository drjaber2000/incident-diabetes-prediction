# Incident Diabetes Prediction — China → Japan external validation

Predicting **new-onset diabetes within 3 years** in adults without diabetes, using routine check-up data (age, sex, BMI, blood pressure, fasting glucose, lipids, liver enzymes, smoking). Developed in **211,833 Chinese adults**, externally validated in **15,464 Japanese adults**, and framed for **population health management (PHM)** risk stratification.

> **Research use only.** Not a medical device. Not validated in Saudi Arabia or any population other than those described. Local validation, governance and regulatory review are required before any clinical use.

**Author:** Jaber Abdullah, MD, Paediatric Intensive Care · **Licence:** code MIT; data CC0 (not redistributed — downloaded from source) · **AI assistance:** analysis code and documents were developed with an AI assistant (Claude, Anthropic) under the author's direction; every number was produced by the code in this repository.

---

## Headline results (3-year horizon)

| | China test set (n = 63,550) | Japan, external (n = 15,464) |
|---|---|---|
| **Recalibrated logistic regression** (recommended) | AUC **0.933** (0.922–0.942), O/E 1.01 | AUC **0.856** (0.820–0.886), O/E **0.95** |
| Cox proportional hazards | AUC 0.934, O/E 0.99 | AUC 0.800 (0.755–0.841), O/E 0.78 |
| XGBoost (recalibrated) | AUC 0.930, O/E 1.01 | AUC 0.865 (0.829–0.895), O/E 1.26 |
| Top 20% of predicted risk contains | **90%** of 3-year cases | **75%** of 3-year cases |

Fair benchmark for Japan (which excluded fasting glucose ≥ 6.1 mmol/L): China test restricted to FPG < 6.1, AUC ≈ 0.89.

![Case capture](outputs/figures/11_case_capture_curve.png)

## Repository map

| Path | Contents |
|---|---|
| `notebooks/00_…12_*.py` | The full pipeline, one script per step, heavily commented for teaching |
| `notebooks/features.py`, `model_io.py` | Shared feature definitions; safe (JSON-only) model loading and 3-year risk prediction |
| `run_pipeline.py` | Runs every step in order and logs output |
| `models/*.json` | Released models: logistic & Cox coefficients, XGBoost (native JSON), recalibration |
| `outputs/figures`, `outputs/tables`, `outputs/logs` | All figures, summary tables and run logs |
| `docs/PIPELINE_GUIDE.md` | **Step-by-step walkthrough** of the whole project: question → data → model → validation → deployment |
| `docs/TRANSPARENCY.md` | Decision log (what was decided, when, after seeing what) |
| `docs/findings/` | Per-step findings |
| `MODEL_CARD.md` | Intended use, performance, limitations, fairness, monitoring |
| `SECURITY.md`, `docs/SECURITY_REPORT.md` | Security policy and pre-release security review |

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python notebooks/00_download_data.py                   # China downloads automatically; Japan: see message
python run_pipeline.py                                 # ~25 min; all outputs regenerated
```
Raw data are verified by SHA-256 before use. Random seed 42 throughout.

## Use the recommended model (3-year risk)

```python
import pandas as pd, sys
sys.path.insert(0, "notebooks")
from features import make_features
from model_io import predict_logistic

patient = pd.DataFrame([{"age": 52, "sex": 1, "bmi": 27.5, "sbp": 132, "dbp": 84, "fpg": 5.9,
                         "tc": 5.2, "tg": 1.9, "hdl": 1.1, "alt": 35, "ast": 24,
                         "current_smoker": 0, "former_smoker": 0}])
print(predict_logistic(make_features(patient)))   # 3-year risk (0-1)
```
Units: age y; sex 1 = male, 0 = female; BMI kg/m²; BP mmHg; FPG, TC, TG, HDL mmol/L; ALT/AST U/L.

## Data sources
- **China:** Chen Y, Zhang XP, Yuan J, et al. Association of body mass index and age with incident diabetes in Chinese adults: a population-based cohort study. *BMJ Open* 2018;8:e021768. Data: Dryad doi:10.5061/dryad.ft8750v (CC0).
- **Japan (NAGALA):** Okamura T, Hashimoto Y, Hamaguchi M, et al. Ectopic fat obesity presents the greatest risk for incident type 2 diabetes: a population-based longitudinal study. *Int J Obes* 2019;43:139–148. Data: Dryad doi:10.5061/dryad.8q0p192 (CC0).

## Citation
See `CITATION.cff`. Manuscript in preparation (TRIPOD+AI).
