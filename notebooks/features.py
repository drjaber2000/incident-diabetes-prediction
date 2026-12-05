"""Shared feature definitions - imported by every modelling step, so all models
see exactly the same inputs (and Japan gets exactly the same transformation).

Units are chosen so each coefficient reads clinically:
  per 10 years of age, per 10 mmHg blood pressure,
  per DOUBLING of TG / ALT / AST (log2 scale: skewed labs act multiplicatively).
"""
import numpy as np
import pandas as pd

FEATURES = ["age_10", "sex", "bmi", "sbp_10", "dbp_10", "fpg", "tc", "tg_log2", "hdl",
            "alt_log2", "ast_log2", "current_smoker", "former_smoker"]

FEATURE_LABELS = {
    "age_10": "Age (per 10 y)", "sex": "Male sex", "bmi": "BMI (per 1 kg/m²)",
    "sbp_10": "SBP (per 10 mmHg)", "dbp_10": "DBP (per 10 mmHg)",
    "fpg": "FPG (per 1 mmol/L)", "tc": "Total cholesterol (per 1 mmol/L)",
    "tg_log2": "Triglycerides (per doubling)", "hdl": "HDL (per 1 mmol/L)",
    "alt_log2": "ALT (per doubling)", "ast_log2": "AST (per doubling)",
    "current_smoker": "Current smoker", "former_smoker": "Former smoker",
}

HORIZON = 3.0   # years: we predict the risk of diabetes within 3 years


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn imputed raw predictors into model features."""
    X = pd.DataFrame(index=df.index)
    X["age_10"] = df["age"] / 10
    X["sex"] = df["sex"]
    X["bmi"] = df["bmi"]
    X["sbp_10"] = df["sbp"] / 10
    X["dbp_10"] = df["dbp"] / 10
    X["fpg"] = df["fpg"]
    X["tc"] = df["tc"]
    X["tg_log2"] = np.log2(df["tg"])
    X["hdl"] = df["hdl"]
    X["alt_log2"] = np.log2(df["alt"])
    X["ast_log2"] = np.log2(df["ast"])
    X["current_smoker"] = df["current_smoker"]
    X["former_smoker"] = df["former_smoker"]
    return X[FEATURES]
