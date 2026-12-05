"""Step 5 - Train/test split and missing-data imputation.

  1. Choose the 13 shared predictors
  2. Split China 70/30, stratified by outcome  (FIRST - before anything learns from data)
  3. Fit an iterative (MICE-style) imputer on the TRAINING set only
  4. Apply the same fitted imputer to the China test set and to Japan
  5. Check imputed values look plausible; save everything
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib                                            # saves Python objects (our fitted imputer) to disk
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (switches the feature on)
from sklearn.impute import IterativeImputer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG = PROJECT / "outputs" / "figures"
MODELS = PROJECT / "outputs" / "models"
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42          # fixed random seed -> the same split every time we run (reproducible)

china = pd.read_csv(PROC / "china_clean.csv")
japan = pd.read_csv(PROC / "japan_clean.csv")

# ----------------------------------------------------------------------------
# 1. Predictors (available in BOTH cohorts; alcohol excluded, weight redundant with BMI)
# ----------------------------------------------------------------------------
PREDICTORS = ["age", "sex", "bmi", "sbp", "dbp", "fpg", "tc", "tg", "hdl",
              "alt", "ast", "current_smoker", "former_smoker"]
OUTCOME = ["event", "time_years"]

# ----------------------------------------------------------------------------
# 2. Stratified 70/30 split
#    stratify=event -> both parts keep the same 2.0% event rate
# ----------------------------------------------------------------------------
train, test = train_test_split(china, test_size=0.30, stratify=china["event"],
                               random_state=SEED)
print("Split:")
for name, d in (("Train", train), ("Test", test)):
    print(f"  {name}: {len(d):>7,} people  {int(d['event'].sum()):>5,} events ({d['event'].mean():.2%})")

# Missingness BEFORE imputation (for the report)
print("\n% missing before imputation (train / test / Japan):")
for v in PREDICTORS:
    print(f"  {v:<15} {train[v].isna().mean():6.1%} {test[v].isna().mean():6.1%} {japan[v].isna().mean():6.1%}")

# ----------------------------------------------------------------------------
# 3. Imputation design
#  - Skewed labs (TG, ALT, AST) are log-transformed so their relationships are
#    closer to linear (the imputer uses linear regression), then back-transformed.
#  - Site (as 0/1 dummy columns) is an AUXILIARY variable: it helps predict
#    missing values (missingness depends on site) but is NOT a model predictor.
#    Japan has no China site -> all site dummies = 0 (it has almost nothing to impute).
#  - The OUTCOME is not used: at prediction time in clinic the outcome is unknown.
# ----------------------------------------------------------------------------
LOG_VARS = ["tg", "alt", "ast"]
SITES = sorted(train["site"].unique())

def imputer_matrix(df):
    X = df[PREDICTORS].copy()
    for v in LOG_VARS:
        X[v] = np.log(X[v])
    for s in SITES:
        X[f"site_{s}"] = (df["site"] == s).astype(float) if "site" in df else 0.0
    return X

def back_transform(arr, index):
    X = pd.DataFrame(arr, columns=IMP_COLS, index=index)[PREDICTORS]
    for v in LOG_VARS:
        X[v] = np.exp(X[v])
    # smoking columns: keep within 0-1; an imputed value = estimated probability
    X[["current_smoker", "former_smoker"]] = X[["current_smoker", "former_smoker"]].clip(0, 1)
    return X

X_train_raw = imputer_matrix(train)
IMP_COLS = list(X_train_raw.columns)

# Bounds: imputed values may not go outside the plausibility limits used in Step 4.
# (First run without bounds produced HDL = -1.27: linear regression can extrapolate
#  past what is physiologically possible.)  Log variables get log-scale bounds.
BOUNDS = {"age": (18, 100), "sex": (0, 1), "bmi": (13, 70), "sbp": (70, 260), "dbp": (40, 160),
          "fpg": (2.5, 7.0), "tc": (1.5, 20), "tg": (0.1, 40), "hdl": (0.2, 4.5),
          "alt": (1, 3000), "ast": (1, 3000), "current_smoker": (0, 1), "former_smoker": (0, 1)}
lo = [np.log(BOUNDS[c][0]) if c in LOG_VARS else BOUNDS[c][0] if c in BOUNDS else 0 for c in IMP_COLS]
hi = [np.log(BOUNDS[c][1]) if c in LOG_VARS else BOUNDS[c][1] if c in BOUNDS else 1 for c in IMP_COLS]

imputer = IterativeImputer(
    max_iter=30,            # cycles of "predict each variable from the others" (10 did not converge)
    min_value=lo,           # per-column lower bounds
    max_value=hi,           # per-column upper bounds
    sample_posterior=False, # deterministic: the same input always gives the same output
    random_state=SEED,
)
imputer.fit(X_train_raw)                     # LEARNS from training data only

X_train = back_transform(imputer.transform(X_train_raw), train.index)
X_test = back_transform(imputer.transform(imputer_matrix(test)), test.index)
X_japan = back_transform(imputer.transform(imputer_matrix(japan)), japan.index)

# ----------------------------------------------------------------------------
# 4. Plausibility check: observed vs imputed values (training set)
# ----------------------------------------------------------------------------
print("\nObserved vs imputed (training set), mean [min-max]:")
for v in ["hdl", "ast", "tc", "tg", "current_smoker", "former_smoker"]:
    was_missing = train[v].isna()
    obs, imp = X_train.loc[~was_missing, v], X_train.loc[was_missing, v]
    print(f"  {v:<15} observed n={len(obs):>7,} mean {obs.mean():6.2f} [{obs.min():.2f}-{obs.max():.2f}]   "
          f"imputed n={len(imp):>7,} mean {imp.mean():6.2f} [{imp.min():.2f}-{imp.max():.2f}]")

BLUE, ORANGE, TEXT, GRID = "#257de0", "#f47230", "#191919", "#e6e6e6"
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (v, rng, lab) in zip(axes, (("hdl", (0.3, 3), "HDL, mmol/L"),
                                    ("ast", (5, 80), "AST, U/L"),
                                    ("current_smoker", (0, 1), "Current smoker (0–1)"))):
    was_missing = train[v].isna()
    ax.hist(X_train.loc[~was_missing, v], bins=40, range=rng, density=True, histtype="step",
            linewidth=2, color=BLUE, label="Observed")
    ax.hist(X_train.loc[was_missing, v], bins=40, range=rng, density=True, histtype="step",
            linewidth=2, color=ORANGE, label="Imputed")
    ax.set_title(lab, loc="left", fontsize=11, color=TEXT)
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
axes[0].legend(frameon=False)
fig.suptitle("Training set: observed vs imputed values (each curve scaled to area 1)",
             x=0.01, ha="left", fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "05_observed_vs_imputed.png", dpi=150)

# ----------------------------------------------------------------------------
# 5. Save: imputed predictors + outcome (+ raw FPG for the FPG<6.1 sensitivity analysis)
# ----------------------------------------------------------------------------
def assemble(X, df):
    out = X.copy()
    out[OUTCOME] = df[OUTCOME]
    out["id"] = df["id"]
    return out

assemble(X_train, train).to_csv(PROC / "china_train_imputed.csv", index=False)
assemble(X_test, test).to_csv(PROC / "china_test_imputed.csv", index=False)
assemble(X_japan, japan).to_csv(PROC / "japan_imputed.csv", index=False)
joblib.dump({"imputer": imputer, "predictors": PREDICTORS, "log_vars": LOG_VARS,
             "sites": SITES, "imp_cols": IMP_COLS}, MODELS / "imputer.joblib")

if X_train.isna().any().any() or X_test.isna().any().any() or X_japan.isna().any().any():
    raise ValueError("Missing values remain after imputation")
print("\nNo missing values remain. Saved train/test/Japan imputed files and outputs/models/imputer.joblib")
