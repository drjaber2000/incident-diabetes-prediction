"""Step 11 - Risk stratification for population health management.

Share of 3-year diabetes cases found when targeting the top 5/10/20/30% of predicted
risk (recalibrated logistic model), in the China test set and in Japan.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HORIZON
from model_io import predict_all

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB = PROJECT / "outputs" / "figures", PROJECT / "outputs" / "tables"

# Risk stratification: who to target
def km(t, e):
    return 1 - KaplanMeierFitter().fit(t, e).predict(HORIZON)

rows, curves = [], {}
for name, path in (("China test", PROC / "china_test_imputed.csv"), ("Japan", PROC / "japan_imputed.csv")):
    df = pd.read_csv(path)
    p = predict_all(df)["Logistic"].values
    t, e = df["time_years"].values, df["event"].values.astype(int)
    case = (e == 1) & (t <= HORIZON)
    order = np.argsort(-p)
    curves[name] = np.cumsum(case[order]) / case.sum()
    for f in (0.05, 0.10, 0.20, 0.30):
        hi = p >= np.quantile(p, 1 - f)
        rows.append({"cohort": name, "top_fraction": f, "risk_threshold": np.quantile(p, 1 - f),
                     "share_of_3y_cases": case[hi].sum() / case.sum(),
                     "risk_3y_in_group": km(t[hi], e[hi]), "risk_3y_rest": km(t[~hi], e[~hi]),
                     "relative_risk": km(t[hi], e[hi]) / km(t[~hi], e[~hi])})
strat = pd.DataFrame(rows)
strat.round(4).to_csv(TAB / "11_risk_stratification.csv", index=False)
print("\nRisk stratification (recalibrated logistic model):")
for _, r in strat.iterrows():
    print(f"  {r.cohort:<10} top {r.top_fraction:>4.0%}: {r.share_of_3y_cases:5.0%} of 3-y cases | "
          f"3-y risk {r.risk_3y_in_group:5.1%} vs {r.risk_3y_rest:.2%} in the rest (x{r.relative_risk:.0f})")

# Figure for leaders: % of future cases found vs % of population targeted
COL = {"China test": "#257de0", "Japan": "#f47230"}
fig, ax = plt.subplots(figsize=(7.5, 5))
for name, c in curves.items():
    x = np.arange(1, len(c) + 1) / len(c)
    ax.plot(x * 100, c * 100, color=COL[name], linewidth=2.5, label=name)
ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", linewidth=1, label="Random selection")
for f in (10, 20):
    s = strat[(strat.cohort == "China test") & (strat.top_fraction == f / 100)].share_of_3y_cases.iloc[0]
    ax.annotate(f"Top {f}% → {s:.0%} of cases", xy=(f, s * 100), xytext=(f + 12, s * 100 - 12),
                fontsize=9, color="#191919", arrowprops=dict(arrowstyle="-", color="#666666"))
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.set_xlabel("% of adults targeted (highest predicted risk first)")
ax.set_ylabel("% of new diabetes cases within 3 years found")
ax.set_title("Targeting by predicted risk finds most future cases", loc="left", fontsize=11, color="#191919")
ax.legend(frameon=False, loc="lower right")
ax.grid(color="#e6e6e6", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "11_case_capture_curve.png", dpi=150)
print("\nSaved models/*.json, tables/11_risk_stratification.csv, figures/11_case_capture_curve.png")
