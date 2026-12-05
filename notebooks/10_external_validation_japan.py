"""Step 10 - External validation in Japan (NAGALA), models LOCKED (no refitting).

3-year outcome, defined the same way in Japan AND the China test set (like-for-like):
  * Discrimination - 3-year AUC: cases = diabetes within 3 y; controls = still diabetes-free
    at 3 y. People censored < 3 y without diabetes have unknown 3-y status -> excluded from
    AUC only. Also Harrell's C with follow-up truncated at 3 y (uses everyone).
  * Calibration - mean predicted 3-y risk vs Kaplan-Meier observed 3-y risk (uses everyone);
    calibration slope on the known-status subset.
  * Benchmarks: China test (all) and China test restricted to FPG < 6.1 (Japan's FPG range).
  * Decision curves in Japan.
  * Updating demo: intercept recalibration for Japan, fitted on a random half of Japan and
    checked on the other half (how you would adapt the model to a new population).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit, logit
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HORIZON
from model_io import predict_all     # locked models from models/*.json (safe: no pickle)

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB = PROJECT / "outputs" / "figures", PROJECT / "outputs" / "tables"
SEED = 42
rng = np.random.default_rng(SEED)

def km_risk(time, event, horizon=HORIZON):
    return 1 - KaplanMeierFitter().fit(time, event).predict(horizon)

MODELS_ = ["Logistic", "Cox", "XGBoost"]

def evaluate(df, preds, label, n_boot=1000):
    t, e = df["time_years"].values, df["event"].values.astype(int)
    case = (e == 1) & (t <= HORIZON)
    ctrl = t > HORIZON                       # diabetes-free at 3 y (event later or none)
    known = case | ctrl
    y3 = case[known].astype(int)
    t_tr, e_tr = np.minimum(t, HORIZON), case.astype(int)    # follow-up truncated at 3 y
    obs = km_risk(t, e)
    out, boots = [], {m: [] for m in MODELS_}
    idx_known = np.where(known)[0]
    for _ in range(n_boot):
        i = rng.choice(idx_known, len(idx_known), replace=True)
        for m in MODELS_:
            boots[m].append(roc_auc_score(case[i], preds[m].values[i]))
    for m in MODELS_:
        p = preds[m].values
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        slope = sm.Logit(y3, sm.add_constant(logit(np.clip(p[known], 1e-6, 1 - 1e-6)))).fit(disp=False).params[1]
        out.append({"cohort": label, "model": m, "n": len(df), "n_known_3y": int(known.sum()),
                    "events_3y": int(case.sum()), "AUC_3y": roc_auc_score(y3, p[known]),
                    "AUC_low": lo, "AUC_high": hi, "C_3y": concordance_index(t_tr, -p, e_tr),
                    "mean_pred": p.mean(), "obs_KM_3y": obs, "O/E": obs / p.mean(), "slope": slope})
    diff = np.array(boots["XGBoost"]) - np.array(boots["Logistic"])
    return pd.DataFrame(out), np.percentile(diff, [2.5, 50, 97.5])

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
china_test = pd.read_csv(PROC / "china_test_imputed.csv")
japan = pd.read_csv(PROC / "japan_imputed.csv")
p_china = predict_all(china_test)
p_japan = predict_all(japan)
fpg61 = china_test["fpg"] < 6.1

res, diffs = [], {}
for label, df, p in (("China test (all)", china_test, p_china),
                     ("China test (FPG < 6.1)", china_test[fpg61], p_china[fpg61]),
                     ("Japan (external)", japan, p_japan)):
    r, d = evaluate(df.reset_index(drop=True), p.reset_index(drop=True), label)
    res.append(r); diffs[label] = d
res = pd.concat(res)
res.round(4).to_csv(TAB / "10_external_validation.csv", index=False)

print("3-YEAR PERFORMANCE: locked models (logistic & XGBoost recalibrated to 3 y in China)")
for label, g in res.groupby("cohort", sort=False):
    r0 = g.iloc[0]
    print(f"\n  {label}: n={r0.n:,}, known 3-y status {r0.n_known_3y:,}, 3-y events {r0.events_3y:,}, "
          f"observed 3-y risk (KM) {r0.obs_KM_3y:.2%}")
    for _, r in g.iterrows():
        print(f"    {r.model:<9} AUC {r.AUC_3y:.3f} ({r.AUC_low:.3f}-{r.AUC_high:.3f})  C {r.C_3y:.3f}  "
              f"mean pred {r.mean_pred:.2%}  O/E {r['O/E']:.2f}  slope {r.slope:.2f}")
    lo, mid, hi = diffs[label]
    print(f"    XGBoost - Logistic AUC: {mid:+.3f} ({lo:+.3f} to {hi:+.3f})")

# ----------------------------------------------------------------------------
# Calibration deciles in Japan
# ----------------------------------------------------------------------------
tj, ej = japan["time_years"].values, japan["event"].values.astype(int)
dec = {}
for m in MODELS_:
    p = p_japan[m].values
    g = pd.qcut(p, 10, labels=False, duplicates="drop")
    dec[m] = pd.DataFrame([{"pred": p[g == k].mean(), "obs": km_risk(tj[g == k], ej[g == k])}
                           for k in sorted(np.unique(g))])
print("\nJapan, highest-risk 10%: predicted vs observed 3-y risk")
for m in MODELS_:
    print(f"    {m:<9} {dec[m].pred.iloc[-1]:.1%} -> {dec[m].obs.iloc[-1]:.1%}")

# ----------------------------------------------------------------------------
# Updating demo: Japan-specific intercept, fitted on half A, checked on half B
# ----------------------------------------------------------------------------
half = rng.random(len(japan)) < 0.5
upd = {}
print("\nJapan intercept update (fit on random half A, check on half B):")
for m in MODELS_:
    lp = logit(np.clip(p_japan[m].values, 1e-6, 1 - 1e-6))
    target = km_risk(tj[half], ej[half])
    d = brentq(lambda x: expit(lp[half] + x).mean() - target, -5, 5)
    pb = expit(lp[~half] + d)
    obs_b = km_risk(tj[~half], ej[~half])
    upd[m] = {"delta_japan": d, "O/E_before_B": obs_b / p_japan[m].values[~half].mean(),
              "O/E_after_B": obs_b / pb.mean()}
    print(f"    {m:<9} delta {d:+.3f} (odds x {np.exp(d):.2f})  half B O/E {upd[m]['O/E_before_B']:.2f} -> "
          f"{upd[m]['O/E_after_B']:.2f}")
pd.DataFrame(upd).T.round(4).to_csv(TAB / "10_japan_intercept_update.csv", encoding="utf-8-sig")

# ----------------------------------------------------------------------------
# Decision curve in Japan
# ----------------------------------------------------------------------------
thr = np.arange(0.005, 0.201, 0.005)
obs_j = km_risk(tj, ej)
def nb(score, pt):
    hi = score >= pt
    if not hi.any():
        return 0.0
    r = km_risk(tj[hi], ej[hi])
    return r * hi.mean() - (1 - r) * hi.mean() * pt / (1 - pt)
dca = pd.DataFrame({"threshold": thr, **{m: [nb(p_japan[m].values, pt) for pt in thr] for m in MODELS_}})
dca["Treat all"] = obs_j - (1 - obs_j) * thr / (1 - thr)
dca.round(5).to_csv(TAB / "10_japan_decision_curve.csv", index=False)
print("\nJapan net benefit per 100:")
for pt in (0.01, 0.02, 0.05, 0.10):
    r = dca.iloc[(dca.threshold - pt).abs().argmin()]
    print(f"    threshold {pt:>4.0%}: " + "  ".join(f"{m} {r[m]*100:5.2f}" for m in MODELS_)
          + f"  Treat all {r['Treat all']*100:5.2f}")

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
COL = {"Logistic": "#257de0", "Cox": "#f47230", "XGBoost": "#00b894"}
TEXT, GRID = "#191919", "#e6e6e6"

# (a) AUC comparison across cohorts (dot + CI), one row per cohort, models side by side
fig, ax = plt.subplots(figsize=(8, 4.2))
cohorts = list(res.cohort.unique())
for k, m in enumerate(MODELS_):
    g = res[res.model == m].set_index("cohort").loc[cohorts]
    yy = np.arange(len(cohorts))[::-1] + (k - 1) * 0.22
    ax.errorbar(g.AUC_3y, yy, xerr=[g.AUC_3y - g.AUC_low, g.AUC_high - g.AUC_3y], fmt="o",
                color=COL[m], ecolor=COL[m], elinewidth=2, capsize=0, markersize=6, label=m)
ax.set_yticks(np.arange(len(cohorts))[::-1], cohorts)
ax.set_xlabel("3-year AUC (95% CI)")
ax.set_title("Discrimination: China test vs external validation in Japan", loc="left", fontsize=11, color=TEXT)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "10_auc_by_cohort.png", dpi=150)

# (b) Japan calibration, small multiples
lim = max(max(d.pred.max(), d.obs.max()) for d in dec.values()) * 1.1
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
for ax, m in zip(axes, MODELS_):
    r = res[(res.cohort == "Japan (external)") & (res.model == m)].iloc[0]
    ax.plot([0, lim], [0, lim], color="#999999", linestyle="--", linewidth=1)
    ax.plot(dec[m].pred, dec[m].obs, "o-", color=COL[m], linewidth=2, markersize=7)
    ax.text(0.03, 0.95, f"O/E {r['O/E']:.2f}\nslope {r.slope:.2f}", transform=ax.transAxes,
            va="top", fontsize=9, color="#666666")
    ax.set_title(m, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("Predicted 3-year risk")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Observed 3-year risk (Kaplan-Meier)")
fig.suptitle("Calibration in Japan (external validation, locked models)", x=0.01, ha="left",
             fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "10_calibration_japan.png", dpi=150)

# (c) Japan decision curve
fig, ax = plt.subplots(figsize=(8, 5))
for m in MODELS_:
    ax.plot(dca.threshold, dca[m] * 100, color=COL[m], linewidth=2, label=m)
ax.plot(dca.threshold, dca["Treat all"] * 100, color="#999999", linewidth=1.5, label="Treat all")
ax.axhline(0, color=TEXT, linewidth=1, linestyle="--", label="Treat none")
ax.set_ylim(-0.1, obs_j * 100 * 1.2)
ax.set_xlim(0, 0.20)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Threshold 3-year risk for action")
ax.set_ylabel("Net benefit per 100 people")
ax.set_title("Decision curve in Japan (3-year horizon)", loc="left", fontsize=11, color=TEXT)
ax.legend(frameon=False)
ax.grid(color=GRID, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "10_decision_curve_japan.png", dpi=150)
print("\nSaved tables/10_*.csv and figures/10_*.png")
