"""Safe model loading and prediction (no pickle / joblib).

All released models are plain JSON (coefficients) or XGBoost's own JSON format,
so loading a model file can never execute code (unlike pickle-based formats).

3-year risk formulas
  Logistic (recalibrated): risk = expit(intercept_3y + sum(beta * x))
  Cox:                     risk = 1 - S0(3) ** exp(sum(beta * (x - mean)))
  XGBoost (recalibrated):  risk = expit(tree_margin(x) + delta)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit

from features import FEATURES, make_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _read_json(name):
    return json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))


def _check_features(spec):
    if spec["features"] != FEATURES:
        raise ValueError("Model feature list does not match features.py")


def predict_logistic(X: pd.DataFrame) -> np.ndarray:
    m = _read_json("logistic_3y.json"); _check_features(m)
    beta = np.array([m["coefficients"][f] for f in FEATURES])
    return expit(m["intercept_3y"] + X[FEATURES].values @ beta)


def predict_cox(X: pd.DataFrame) -> np.ndarray:
    m = _read_json("cox_3y.json"); _check_features(m)
    beta = np.array([m["coefficients"][f] for f in FEATURES])
    mean = np.array([m["means"][f] for f in FEATURES])
    return 1 - m["baseline_survival_3y"] ** np.exp((X[FEATURES].values - mean) @ beta)


def predict_xgboost(X: pd.DataFrame) -> np.ndarray:
    spec = _read_json("xgboost_recalibration.json"); _check_features(spec)
    bst = xgb.Booster()
    bst.load_model(MODEL_DIR / "xgboost_model.json")       # XGBoost native JSON (no code execution)
    margin = bst.predict(xgb.DMatrix(X[FEATURES]), output_margin=True)
    return expit(margin + spec["delta"])


def predict_all(df: pd.DataFrame) -> pd.DataFrame:
    """df: imputed raw predictors (age, sex, bmi, ...). Returns 3-year risks."""
    X = make_features(df)
    return pd.DataFrame({"Logistic": predict_logistic(X), "Cox": predict_cox(X),
                         "XGBoost": predict_xgboost(X)}, index=df.index)
