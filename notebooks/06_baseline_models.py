"""Step 6 - Baseline (classical) models on the TRAINING set only.

  A. Logistic regression: P(diabetes during follow-up) -> odds ratios
  B. Cox proportional hazards: hazard of diabetes over time -> hazard ratios
     and 3-year risk = 1 - S(3 | patient)
  C. 5-fold cross-validation inside the training set: first honest performance estimate
  (The China test set and Japan stay locked until Step 8 / Step 10.)
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so we can import features.py
from features import FEATURES, FEATURE_LABELS, HORIZON, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB, MODELS = (PROJECT / "outputs" / d for d in ("figures", "tables", "models"))
SEED = 42

train = pd.read_csv(PROC / "china_train_imputed.csv")
X = make_features(train)
y = train["event"].astype(int)          # 1 = developed diabetes
t = train["time_years"]                 # follow-up time

# ============================================================================
# A. LOGISTIC REGRESSION (statsmodels: gives standard errors -> 95% CIs)
#    sm.add_constant adds the intercept column (baseline log-odds)
# ============================================================================
logit = sm.Logit(y, sm.add_constant(X)).fit(disp=False)
or_table = pd.DataFrame({
    "OR": np.exp(logit.params),                         # exp(coefficient) = odds ratio
    "CI_low": np.exp(logit.conf_int()[0]),
    "CI_high": np.exp(logit.conf_int()[1]),
    "p": logit.pvalues,
}).drop("const")

# ============================================================================
# B. COX PROPORTIONAL HAZARDS (lifelines)
#    Needs time + event columns alongside the features.
#    penalizer=0 -> ordinary (unpenalised) Cox, like the logistic model above.
# ============================================================================
cox_df = X.assign(time_years=t, event=y)
cox = CoxPHFitter(penalizer=0.0)
cox.fit(cox_df, duration_col="time_years", event_col="event")
hr_table = pd.DataFrame({
    "HR": cox.hazard_ratios_,
    "CI_low": np.exp(cox.confidence_intervals_.iloc[:, 0]),
    "CI_high": np.exp(cox.confidence_intervals_.iloc[:, 1]),
    "p": cox.summary["p"],
})

both = pd.concat({"Logistic": or_table, "Cox": hr_table}, axis=1)
both.index = [FEATURE_LABELS[f] for f in both.index]
both.round(3).to_csv(TAB / "06_odds_and_hazard_ratios.csv", encoding="utf-8-sig")
print("Odds ratios (logistic) and hazard ratios (Cox), training set, n =", f"{len(X):,}")
for name, r in both.iterrows():
    o = f"{r['Logistic', 'OR']:.2f} ({r['Logistic', 'CI_low']:.2f}-{r['Logistic', 'CI_high']:.2f})"
    h = f"{r['Cox', 'HR']:.2f} ({r['Cox', 'CI_low']:.2f}-{r['Cox', 'CI_high']:.2f})"
    p = r["Cox", "p"]
    print(f"  {name:<34} OR {o:<18} HR {h:<18} p={'<0.001' if p < .001 else f'{p:.3f}'}")

# 3-year risk for each training patient: 1 - S(3 | x)
risk3_train = 1 - cox.predict_survival_function(X, times=[HORIZON]).T.iloc[:, 0]

# Calibration-in-the-large: average predicted 3-y risk vs observed (Kaplan-Meier)
km = KaplanMeierFitter().fit(t, y)
obs3 = 1 - km.predict(HORIZON)
print(f"\n3-year risk, training set: mean predicted {risk3_train.mean():.2%}  vs  observed (Kaplan-Meier) {obs3:.2%}")

# ============================================================================
# C. 5-FOLD CROSS-VALIDATION (inside training only)
#    Each fold: fit on 4/5, score on the held-out 1/5. Average the 5 scores.
#    Logistic -> AUC (discrimination of 'diabetes during follow-up')
#    Cox      -> Harrell's C-index (discrimination allowing for time)
#                and AUC of 3-year risk for the same yes/no outcome (like-for-like)
# ============================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for k, (tr, va) in enumerate(skf.split(X, y), start=1):
    # Logistic (sklearn version; C=inf = no penalty = same model as statsmodels)
    lr = LogisticRegression(C=np.inf, max_iter=2000).fit(X.iloc[tr], y.iloc[tr])
    p_lr = lr.predict_proba(X.iloc[va])[:, 1]

    cph = CoxPHFitter().fit(cox_df.iloc[tr], duration_col="time_years", event_col="event")
    r3 = 1 - cph.predict_survival_function(X.iloc[va], times=[HORIZON]).T.iloc[:, 0].values
    # concordance_index expects "higher score = longer survival", so pass minus the risk
    c = concordance_index(t.iloc[va], -cph.predict_partial_hazard(X.iloc[va]), y.iloc[va])

    rows.append({"fold": k, "logistic_AUC": roc_auc_score(y.iloc[va], p_lr),
                 "cox_AUC_3y_risk": roc_auc_score(y.iloc[va], r3), "cox_C_index": c})
    print(f"  fold {k}: logistic AUC {rows[-1]['logistic_AUC']:.3f} | Cox AUC {rows[-1]['cox_AUC_3y_risk']:.3f} | Cox C {c:.3f}")

cv = pd.DataFrame(rows)
cv.to_csv(TAB / "06_cv_results.csv", index=False)
print("\n5-fold CV (mean ± SD):")
for col in ["logistic_AUC", "cox_AUC_3y_risk", "cox_C_index"]:
    print(f"  {col:<16} {cv[col].mean():.3f} ± {cv[col].std():.3f}")

# ============================================================================
# Forest plot of hazard ratios
# ============================================================================
BLUE, TEXT, GRID = "#257de0", "#191919", "#e6e6e6"
h = hr_table.iloc[::-1]                             # reverse so first variable is on top
fig, ax = plt.subplots(figsize=(8, 6))
ypos = np.arange(len(h))
ax.errorbar(h["HR"], ypos, xerr=[h["HR"] - h["CI_low"], h["CI_high"] - h["HR"]],
            fmt="o", color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0, markersize=6)
ax.axvline(1, color="#999999", linewidth=1, linestyle="--")
ax.set_xscale("log")                                # ratios belong on a log axis
ax.set_yticks(ypos, [FEATURE_LABELS[f] for f in h.index])
ticks = [0.25, 0.5, 1, 2, 4, 8]
ax.set_xticks(ticks, [str(v) for v in ticks])
ax.xaxis.set_minor_formatter(plt.NullFormatter())    # hide automatic minor-tick labels
ax.set_xlabel("Hazard ratio (95% CI), log scale")
ax.set_title("Cox model: adjusted hazard ratios for incident diabetes (training set)",
             loc="left", fontsize=11, color=TEXT)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color=GRID, linewidth=0.8)
for yy, (_, r) in zip(ypos, h.iterrows()):
    ax.text(ax.get_xlim()[1], yy, f"  {r.HR:.2f} ({r.CI_low:.2f}–{r.CI_high:.2f})",
            va="center", fontsize=8, color="#666666")
fig.tight_layout()
fig.savefig(FIG / "06_cox_forest_plot.png", dpi=150, bbox_inches="tight")

# Save the full-training-set models for Step 8 (test) and Step 10 (Japan)
joblib.dump({"logit": logit, "cox": cox, "features": FEATURES, "horizon": HORIZON},
            MODELS / "baseline_models.joblib")
print("\nSaved outputs/models/baseline_models.joblib, tables/06_*.csv, figures/06_cox_forest_plot.png")
