"""Step 8c - Export the locked, recalibrated models to safe JSON and verify them.

  1. Read the fitted models (our own files from Steps 6-8)
  2. Write models/logistic_3y.json, cox_3y.json, xgboost_model.json, xgboost_recalibration.json
  3. Verify: JSON-based predictions == original predictions (China test; Japan stays locked)
"""
from pathlib import Path
import sys, json, shutil
import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
import xgboost as xgb
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, FEATURE_LABELS, HORIZON, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
OLD = PROJECT / "outputs" / "models"                     # working files (not released)
NEW = PROJECT / "models"                                 # released, safe formats
FIG, TAB = PROJECT / "outputs" / "figures", PROJECT / "outputs" / "tables"
NEW.mkdir(exist_ok=True)

# 1. Our own pickle file, written by 06_baseline_models.py in this same pipeline run.
#    Pickle can execute code when loaded, so it is never released or loaded from elsewhere;
#    this is the last place it is read. Released models are plain JSON.
base = joblib.load(OLD / "baseline_models.joblib")
delta = json.loads((OLD / "recalibration_3y.json").read_text())["delta"]
logit_m, cox = base["logit"], base["cox"]

# 2a. Logistic: coefficients; intercept already shifted to the 3-year horizon
params = logit_m.params
ci = logit_m.conf_int()
(NEW / "logistic_3y.json").write_text(json.dumps({
    "model": "Logistic regression, recalibrated to 3-year risk (calibration-in-the-large)",
    "features": FEATURES,
    "feature_labels": FEATURE_LABELS,
    "intercept_original": params["const"],
    "recalibration_delta": delta["Logistic"],
    "intercept_3y": params["const"] + delta["Logistic"],
    "coefficients": {f: params[f] for f in FEATURES},
    "odds_ratios": {f: float(np.exp(params[f])) for f in FEATURES},
    "odds_ratio_95ci": {f: [float(np.exp(ci.loc[f, 0])), float(np.exp(ci.loc[f, 1]))] for f in FEATURES},
    "training": {"cohort": "China (Chen et al. 2018) training split", "n": int(logit_m.nobs)},
}, indent=2), encoding="utf-8")

# 2b. Cox: coefficients, centring means, baseline survival at 3 years
means = pd.Series(cox._norm_mean, index=FEATURES)
s0_3 = float(cox.predict_survival_function(means.to_frame().T, times=[HORIZON]).iloc[0, 0])
(NEW / "cox_3y.json").write_text(json.dumps({
    "model": "Cox proportional hazards; risk_3y = 1 - S0(3)^exp((x-mean)·beta)",
    "features": FEATURES,
    "coefficients": {f: float(cox.params_[f]) for f in FEATURES},
    "hazard_ratios": {f: float(np.exp(cox.params_[f])) for f in FEATURES},
    "means": {f: float(means[f]) for f in FEATURES},
    "baseline_survival_3y": s0_3,
}, indent=2), encoding="utf-8")

# 2c. XGBoost: copy native JSON model + recalibration
shutil.copy(OLD / "xgb_final.json", NEW / "xgboost_model.json")
(NEW / "xgboost_recalibration.json").write_text(json.dumps({
    "model": "XGBoost (depth 3, eta 0.03, 359 trees); risk_3y = expit(margin + delta)",
    "features": FEATURES, "delta": delta["XGBoost"],
    "settings": json.loads((OLD / "xgb_settings.json").read_text()),
}, indent=2), encoding="utf-8")

# 3. Verify against the original objects
from model_io import predict_all
bst = xgb.Booster(); bst.load_model(OLD / "xgb_final.json")
print("Verification: max |JSON prediction - original prediction|")
for name, path in (("China test", PROC / "china_test_imputed.csv"),):
    df = pd.read_csv(path)
    X = make_features(df)
    orig = pd.DataFrame({
        "Logistic": expit(logit(logit_m.predict(sm.add_constant(X, has_constant="add")).clip(1e-6, 1 - 1e-6))
                          + delta["Logistic"]),
        "Cox": 1 - cox.predict_survival_function(X, times=[HORIZON]).T.iloc[:, 0].values,
        "XGBoost": expit(bst.predict(xgb.DMatrix(X), output_margin=True) + delta["XGBoost"]),
    })
    new = predict_all(df)
    diffs = {m: float(np.abs(new[m].values - orig[m].values).max()) for m in orig}
    print(f"  {name:<10} " + "  ".join(f"{m} {d:.1e}" for m, d in diffs.items()))
    if max(diffs.values()) > 1e-5:
        raise ValueError(f"JSON export does not reproduce the original predictions ({name})")

print("\nSaved models/logistic_3y.json, cox_3y.json, xgboost_model.json, xgboost_recalibration.json")
