"""Step 8b - Recalibrate logistic and XGBoost to the 3-year horizon (model updating).

Method: "calibration-in-the-large" update (Steyerberg, Clinical Prediction Models).
  new risk = expit( logit(old risk) + delta )
  delta is chosen so that the AVERAGE new risk in the TRAINING set equals the
  observed 3-year risk in the training set (Kaplan-Meier).
  - Uses training data only (the test set is used again only to CHECK the result).
  - Uses OUT-OF-FOLD predictions: each training patient's risk comes from a model
    that did not see that patient -> avoids the in-sample optimism of the final model.
  - Shifting every patient by the same delta on the logit scale keeps the ranking
    -> AUC is unchanged; only the risk LEVEL moves.
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import brentq
from scipy.special import expit, logit
from lifelines import KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, HORIZON, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB, MODELS = (PROJECT / "outputs" / d for d in ("figures", "tables", "models"))
SEED = 42

def km_risk(time, event, horizon=HORIZON):
    return 1 - KaplanMeierFitter().fit(time, event).predict(horizon)

# ----------------------------------------------------------------------------
# 1. Out-of-fold predictions on the training set (same 5 folds as Steps 6-7)
# ----------------------------------------------------------------------------
train = pd.read_csv(PROC / "china_train_imputed.csv")
X, y, t = make_features(train), train["event"].astype(int), train["time_years"]
xgb_set = json.loads((MODELS / "xgb_settings.json").read_text())

oof = pd.DataFrame(index=X.index, columns=["Logistic", "XGBoost"], dtype=float)
for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
    lr = LogisticRegression(C=np.inf, max_iter=2000).fit(X.iloc[tr], y.iloc[tr])
    oof.iloc[va, 0] = lr.predict_proba(X.iloc[va])[:, 1]
    bst = xgb.train(xgb_set["params"], xgb.DMatrix(X.iloc[tr], label=y.iloc[tr]),
                    num_boost_round=xgb_set["n_trees"])
    oof.iloc[va, 1] = bst.predict(xgb.DMatrix(X.iloc[va]))

# ----------------------------------------------------------------------------
# 2. Find delta for each model: mean(expit(logit(p) + delta)) = observed 3-y risk
#    brentq = a root finder: searches for the delta where the gap is exactly 0
# ----------------------------------------------------------------------------
target = km_risk(t, y)
deltas = {}
print(f"Training set observed 3-year risk (Kaplan-Meier): {target:.3%}")
for m in oof.columns:
    lp = logit(oof[m].clip(1e-6, 1 - 1e-6))
    gap = lambda d: expit(lp + d).mean() - target
    deltas[m] = brentq(gap, -5, 5)
    print(f"  {m:<9} mean OOF risk {oof[m].mean():.3%} -> delta {deltas[m]:+.3f} on logit scale "
          f"(odds x {np.exp(deltas[m]):.2f}) -> new mean {expit(lp + deltas[m]).mean():.3%}")

# Save as JSON (plain text, safe to load, readable by anyone)
(MODELS / "recalibration_3y.json").write_text(json.dumps(
    {"method": "calibration-in-the-large on logit scale, training OOF vs KM 3-y",
     "horizon_years": HORIZON, "target_km_3y_train": target, "delta": deltas}, indent=2))

# ----------------------------------------------------------------------------
# 3. CHECK on the test set (no fitting here - only evaluating)
# ----------------------------------------------------------------------------
tp = pd.read_csv(TAB / "08_test_predictions.csv")
yt, tt = tp["event"].values, tp["time_years"].values
tp["Logistic (recal)"] = expit(logit(tp["Logistic"].clip(1e-6, 1 - 1e-6)) + deltas["Logistic"])
tp["XGBoost (recal)"] = expit(logit(tp["XGBoost"].clip(1e-6, 1 - 1e-6)) + deltas["XGBoost"])
tp.to_csv(TAB / "08b_test_predictions_recal.csv", index=False)

obs = km_risk(tt, yt)
SHOW = ["Logistic", "Logistic (recal)", "Cox", "XGBoost", "XGBoost (recal)"]
rows, deciles = [], {}
for m in SHOW:
    p = tp[m].clip(1e-6, 1 - 1e-6).values
    slope = sm.Logit(yt, sm.add_constant(logit(p))).fit(disp=False).params[1]
    g = pd.qcut(p, 10, labels=False, duplicates="drop")
    deciles[m] = pd.DataFrame([{"pred": p[g == k].mean(), "obs": km_risk(tt[g == k], yt[g == k])}
                               for k in sorted(np.unique(g))])
    top = deciles[m].iloc[-1]
    rows.append({"model": m, "mean_pred": p.mean(), "obs_km": obs, "O/E": obs / p.mean(),
                 "slope": slope, "top_decile_pred": top.pred, "top_decile_obs": top.obs})
cal = pd.DataFrame(rows)
cal.round(4).to_csv(TAB / "08b_calibration_recal.csv", index=False)
print(f"\nTest set calibration at 3 years (observed KM {obs:.2%}):")
for _, r in cal.iterrows():
    print(f"  {r.model:<17} mean pred {r.mean_pred:.2%}  O/E {r['O/E']:.2f}  slope {r.slope:.2f}  "
          f"top decile {r.top_decile_pred:.1%} -> observed {r.top_decile_obs:.1%}")

# Decision curve with the recalibrated models
thr = np.arange(0.005, 0.301, 0.005)
def nb(score, pt):
    hi = score >= pt
    if not hi.any():
        return 0.0
    r = km_risk(tt[hi], yt[hi])
    return r * hi.mean() - (1 - r) * hi.mean() * pt / (1 - pt)
FINAL = ["Logistic (recal)", "Cox", "XGBoost (recal)"]
dca = pd.DataFrame({"threshold": thr, **{m: [nb(tp[m].values, pt) for pt in thr] for m in FINAL}})
dca["Treat all"] = obs - (1 - obs) * thr / (1 - thr)
dca.round(5).to_csv(TAB / "08b_decision_curve_recal.csv", index=False)
print("\nNet benefit per 100 (recalibrated):")
for pt in (0.02, 0.05, 0.10, 0.20):
    r = dca.iloc[(dca.threshold - pt).abs().argmin()]
    print(f"  threshold {pt:>4.0%}: " + "  ".join(f"{m} {r[m]*100:5.2f}" for m in FINAL))

# ----------------------------------------------------------------------------
# 4. Figure: before vs after recalibration
# ----------------------------------------------------------------------------
COL = {"Logistic": "#257de0", "Cox": "#f47230", "XGBoost": "#00b894"}
TEXT, GRID = "#191919", "#e6e6e6"
lim = 0.16
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
for ax, (name, before, after) in zip(axes, (("Logistic", "Logistic", "Logistic (recal)"),
                                            ("Cox", None, "Cox"),
                                            ("XGBoost", "XGBoost", "XGBoost (recal)"))):
    ax.plot([0, lim], [0, lim], color="#999999", linestyle="--", linewidth=1, label="Perfect")
    if before:
        d = deciles[before]
        ax.plot(d.pred, d.obs, "o-", color=COL[name], alpha=0.35, linewidth=1.5, markersize=5,
                label="Before (any time during follow-up)")
    d = deciles[after]
    r = cal[cal.model == after].iloc[0]
    ax.plot(d.pred, d.obs, "o-", color=COL[name], linewidth=2, markersize=7,
            label="Recalibrated to 3 years" if before else "Cox (3-year risk)")
    ax.text(0.03, 0.95, f"O/E {r['O/E']:.2f}\nslope {r.slope:.2f}", transform=ax.transAxes,
            va="top", fontsize=9, color="#666666")
    ax.set_title(name, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("Predicted 3-year risk")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("Observed 3-year risk (Kaplan-Meier)")
fig.suptitle("China test set: calibration before and after 3-year recalibration", x=0.01, ha="left",
             fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "08b_calibration_recalibrated.png", dpi=150)
print("\nSaved models/recalibration_3y.json, tables/08b_*.csv, figures/08b_calibration_recalibrated.png")
