"""Step 8 - Evaluate the three models ONCE on the locked China test set.

Outcome conventions (be explicit - the models predict slightly different things):
  * Discrimination: AUC for "diabetes during follow-up" (everyone has a 0/1 label),
    plus Harrell's C-index (uses time). Bootstrap 95% CIs.
  * Calibration at the 3-year horizon: predicted risk vs OBSERVED 3-year risk estimated
    by Kaplan-Meier (handles people followed < 3 years without diabetes = censored).
    Logistic/XGBoost predict "diabetes during follow-up" (median 3.0 y) and are compared
    against the same 3-year Kaplan-Meier risk.
  * Decision curve analysis at 3 years (Kaplan-Meier version for censored data).
  * Sensitivity analysis: same models, test set restricted to baseline FPG < 6.1.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
import xgboost as xgb
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HORIZON, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB, MODELS = (PROJECT / "outputs" / d for d in ("figures", "tables", "models"))
SEED = 42
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# Load test set + the three models fitted on the training set (nothing is refitted)
# ----------------------------------------------------------------------------
test = pd.read_csv(PROC / "china_test_imputed.csv")
X = make_features(test)
y = test["event"].astype(int).values
t = test["time_years"].values

# joblib uses pickle, which can run code when loading: only ever load files YOU created.
# This one was written by our own 06_baseline_models.py, so it is safe.
base = joblib.load(MODELS / "baseline_models.joblib")
bst = xgb.Booster()
bst.load_model(MODELS / "xgb_final.json")

pred = pd.DataFrame({
    "Logistic": base["logit"].predict(sm.add_constant(X, has_constant="add")).values,
    "Cox": 1 - base["cox"].predict_survival_function(X, times=[HORIZON]).T.iloc[:, 0].values,
    "XGBoost": bst.predict(xgb.DMatrix(X)),
})
MODELS_ = list(pred.columns)
pred.assign(event=y, time_years=t, fpg=test["fpg"].values).to_csv(TAB / "08_test_predictions.csv", index=False)

def km_risk(time, event, horizon=HORIZON):
    """Observed cumulative risk by `horizon` years (1 - Kaplan-Meier survival)."""
    return 1 - KaplanMeierFitter().fit(time, event).predict(horizon)

# ============================================================================
# 1. DISCRIMINATION with bootstrap 95% CIs
#    Bootstrap: resample the test set WITH replacement, recompute the metric,
#    repeat 1,000 times; the 2.5th-97.5th percentiles give the 95% CI.
#    The same resamples are used for all models -> paired CI for the difference.
# ============================================================================
def discrimination(mask, label, n_boot=1000):
    yy, tt, pp = y[mask], t[mask], pred[mask].reset_index(drop=True)
    n = len(yy)
    point = {m: roc_auc_score(yy, pp[m]) for m in MODELS_}
    cidx = {m: concordance_index(tt, -pp[m], yy) for m in MODELS_}
    boots = {m: [] for m in MODELS_}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)                     # n random row numbers, with replacement
        for m in MODELS_:
            boots[m].append(roc_auc_score(yy[i], pp[m].values[i]))
    boots = pd.DataFrame(boots)
    rows = []
    for m in MODELS_:
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        rows.append({"subset": label, "model": m, "n": n, "events": int(yy.sum()),
                     "AUC": point[m], "AUC_low": lo, "AUC_high": hi, "C_index": cidx[m]})
    diff = boots["XGBoost"] - boots["Logistic"]
    d_point = point["XGBoost"] - point["Logistic"]
    d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
    return pd.DataFrame(rows), (d_point, d_lo, d_hi)

all_mask = np.ones(len(y), bool)
fpg_mask = test["fpg"].values < 6.1
disc_all, diff_all = discrimination(all_mask, "All test (FPG < 7.0)")
disc_fpg, diff_fpg = discrimination(fpg_mask, "Sensitivity: FPG < 6.1")
disc = pd.concat([disc_all, disc_fpg])
disc.round(4).to_csv(TAB / "08_discrimination.csv", index=False)

print("DISCRIMINATION on the locked China test set")
for label, d, (dp, dl, dh) in (("All test (FPG < 7.0)", disc_all, diff_all),
                               ("Sensitivity: FPG < 6.1", disc_fpg, diff_fpg)):
    print(f"\n  {label}: n={d.n.iloc[0]:,}, events={d.events.iloc[0]:,}")
    for _, r in d.iterrows():
        print(f"    {r.model:<9} AUC {r.AUC:.3f} ({r.AUC_low:.3f}-{r.AUC_high:.3f})   C-index {r.C_index:.3f}")
    print(f"    XGBoost - Logistic AUC difference: {dp:+.3f} ({dl:+.3f} to {dh:+.3f})")

# ============================================================================
# 2. CALIBRATION at 3 years
#    a) Calibration-in-the-large: mean predicted vs observed (KM) -> O/E ratio
#    b) Calibration slope: logistic regression of the outcome on logit(predicted risk).
#       Slope 1 = ideal; < 1 = predictions too extreme (overfitting); > 1 = too modest.
#       (fitted on 'diabetes during follow-up', the binary outcome everyone has)
#    c) Calibration plot: 10 groups (deciles) of predicted risk, KM observed in each
# ============================================================================
obs_all = km_risk(t, y)
cal_rows, deciles = [], {}
for m in MODELS_:
    p = np.clip(pred[m].values, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))                                    # logit
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=False).params[1]
    cal_rows.append({"model": m, "mean_predicted_3y": p.mean(), "observed_KM_3y": obs_all,
                     "O/E": obs_all / p.mean(), "calibration_slope": slope})
    g = pd.qcut(p, 10, labels=False, duplicates="drop")
    deciles[m] = pd.DataFrame([{"pred": p[g == k].mean(), "obs": km_risk(t[g == k], y[g == k]),
                                "n": (g == k).sum()} for k in sorted(np.unique(g))])
cal = pd.DataFrame(cal_rows)
cal.round(4).to_csv(TAB / "08_calibration.csv", index=False)
print("\nCALIBRATION (3-year horizon)")
for _, r in cal.iterrows():
    print(f"  {r.model:<9} mean predicted {r.mean_predicted_3y:.2%}  observed (KM) {r.observed_KM_3y:.2%}  "
          f"O/E {r['O/E']:.2f}  slope {r.calibration_slope:.2f}")
print("\n  Top decile (highest-risk 10%): predicted vs observed")
for m in MODELS_:
    top = deciles[m].iloc[-1]
    print(f"    {m:<9} predicted {top.pred:.1%}  observed {top.obs:.1%}")

# ============================================================================
# 3. DECISION CURVE ANALYSIS (3 years, Kaplan-Meier version)
#    Net benefit = TP/n - FP/n x  pt/(1-pt)
#    pt = threshold risk at which you would act (e.g. refer for OGTT / lifestyle programme).
#    pt/(1-pt) = how many false positives you accept per true positive found.
# ============================================================================
thresholds = np.arange(0.005, 0.301, 0.005)
def net_benefit(score, pt):
    high = score >= pt
    if high.sum() == 0:
        return 0.0
    risk_high = km_risk(t[high], y[high])
    prop = high.mean()
    return risk_high * prop - (1 - risk_high) * prop * pt / (1 - pt)

dca = pd.DataFrame({"threshold": thresholds})
for m in MODELS_:
    dca[m] = [net_benefit(pred[m].values, pt) for pt in thresholds]
dca["Treat all"] = obs_all - (1 - obs_all) * thresholds / (1 - thresholds)
dca["Treat none"] = 0.0
dca.round(5).to_csv(TAB / "08_decision_curve.csv", index=False)
print("\nDECISION CURVE (net benefit per 100 people) at selected thresholds:")
for pt in (0.02, 0.05, 0.10, 0.20):
    r = dca.iloc[(dca.threshold - pt).abs().argmin()]
    print(f"  threshold {pt:>4.0%}: " + "  ".join(f"{m} {r[m]*100:5.2f}" for m in MODELS_ + ["Treat all"]))

# ============================================================================
# 4. FIGURES
# ============================================================================
COL = {"Logistic": "#257de0", "Cox": "#f47230", "XGBoost": "#00b894"}
TEXT, GRID = "#191919", "#e6e6e6"

# Calibration plot: one panel per model (small multiples), same axes
lim = max(max(d.pred.max(), d.obs.max()) for d in deciles.values()) * 1.1
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
for ax, m in zip(axes, MODELS_):
    d = deciles[m]
    ax.plot([0, lim], [0, lim], color="#999999", linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(d.pred, d.obs, "o-", color=COL[m], linewidth=2, markersize=7, label=m)
    r = cal[cal.model == m].iloc[0]
    ax.text(0.03, 0.95, f"O/E {r['O/E']:.2f}\nslope {r.calibration_slope:.2f}", transform=ax.transAxes,
            va="top", fontsize=9, color="#666666")
    ax.set_title(m, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("Predicted 3-year risk")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Observed 3-year risk (Kaplan-Meier)")
fig.suptitle("Calibration on the China test set: deciles of predicted risk", x=0.01, ha="left",
             fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "08_calibration_test.png", dpi=150)

# Decision curve
fig, ax = plt.subplots(figsize=(8, 5))
for m in MODELS_:
    ax.plot(dca.threshold, dca[m] * 100, color=COL[m], linewidth=2, label=m)
ax.plot(dca.threshold, dca["Treat all"] * 100, color="#999999", linewidth=1.5, label="Treat all")
ax.plot(dca.threshold, dca["Treat none"] * 100, color=TEXT, linewidth=1, linestyle="--", label="Treat none")
ax.set_ylim(-0.2, obs_all * 100 * 1.15)
ax.set_xlim(0, 0.30)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Threshold 3-year risk for action")
ax.set_ylabel("Net benefit (true cases found per 100, net of harms)")
ax.set_title("Decision curve, China test set (3-year horizon)", loc="left", fontsize=11, color=TEXT)
ax.legend(frameon=False)
ax.grid(color=GRID, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "08_decision_curve_test.png", dpi=150)
print("\nSaved tables/08_*.csv, figures/08_calibration_test.png, figures/08_decision_curve_test.png")
