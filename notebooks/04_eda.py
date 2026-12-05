"""Step 4 - Exploratory data analysis (EDA).

  1. Set physiologically implausible values to missing (documented limits)
  2. Table 1: baseline characteristics by outcome (China and Japan)
  3. Case-mix comparison: China vs Japan on the shared predictors
  4. Observed incidence by FPG and BMI category (clinically intuitive risk gradients)
  5. Figures: predictor distributions by outcome; incidence gradients
  6. Save cleaned files for the next steps
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # draw to files, not to a window
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG = PROJECT / "outputs" / "figures"
TAB = PROJECT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

china = pd.read_csv(PROC / "china_cohort.csv")
japan = pd.read_csv(PROC / "japan_cohort.csv")

# ----------------------------------------------------------------------------
# 1. Plausibility limits: values OUTSIDE [low, high] are impossible -> NaN.
#    Principle: remove only values that cannot be real (lab/entry errors).
#    Extreme-but-possible values (e.g. ALT 1,500 in acute hepatitis) are KEPT.
# ----------------------------------------------------------------------------
LIMITS = {                 # variable: (low, high)   units
    "height":     (130, 210),    # cm
    "weight":     (30, 250),     # kg
    "bmi":        (13, 70),      # kg/m2
    "waist":      (50, 200),     # cm
    "sbp":        (70, 260),     # mmHg
    "dbp":        (40, 160),     # mmHg
    "fpg":        (2.5, 7.0),    # mmol/L (upper bound: non-diabetic by design)
    "tc":         (1.5, 20),     # mmol/L
    "tg":         (0.1, 40),     # mmol/L
    "hdl":        (0.2, 4.5),    # mmol/L
    "ldl":        (0.2, 12),     # mmol/L
    "alt":        (1, 3000),     # U/L
    "ast":        (1, 3000),     # U/L
    "ggt":        (1, 3000),     # U/L
    "bun":        (0.5, 40),     # mmol/L
    "creatinine": (20, 1500),    # umol/L
}

def apply_limits(df, name):
    report = []
    for var, (lo, hi) in LIMITS.items():
        if var not in df.columns:
            continue
        bad = (df[var] < lo) | (df[var] > hi)        # True where the value is impossible
        if bad.sum():
            report.append(f"{var}: {bad.sum():,} set to missing (outside {lo}-{hi})")
        df.loc[bad, var] = np.nan
    print(f"\n{name} - implausible values:")
    print("  " + ("\n  ".join(report) if report else "none"))
    return df

china = apply_limits(china, "China")
japan = apply_limits(japan, "Japan")

# ----------------------------------------------------------------------------
# 2. Table 1 by outcome
#    Continuous: median [IQR]  (lab values are skewed -> median beats mean)
#    Binary:     n (%)
#    SMD = standardized mean difference: size of the difference in SD units.
#          With 200,000 people every p-value is "< 0.001", so SMD is more useful.
#          Rule of thumb: |SMD| > 0.1 = a meaningful imbalance.
# ----------------------------------------------------------------------------
CONTINUOUS = ["age", "bmi", "weight", "waist", "sbp", "dbp", "fpg", "hba1c", "tc", "tg",
              "hdl", "ldl", "alt", "ast", "ggt", "bun", "creatinine", "time_years"]
BINARY = ["sex", "current_smoker", "former_smoker", "current_drinker", "family_hx",
          "fatty_liver", "exercise"]
LABELS = {"age": "Age, y", "bmi": "BMI, kg/m²", "weight": "Weight, kg", "waist": "Waist, cm",
          "sbp": "SBP, mmHg", "dbp": "DBP, mmHg", "fpg": "FPG, mmol/L", "hba1c": "HbA1c, %",
          "tc": "Total cholesterol, mmol/L", "tg": "Triglycerides, mmol/L", "hdl": "HDL, mmol/L",
          "ldl": "LDL, mmol/L", "alt": "ALT, U/L", "ast": "AST, U/L", "ggt": "GGT, U/L",
          "bun": "BUN, mmol/L", "creatinine": "Creatinine, µmol/L", "time_years": "Follow-up, y",
          "sex": "Male", "current_smoker": "Current smoker", "former_smoker": "Former smoker",
          "current_drinker": "Current drinker", "family_hx": "Family history of diabetes",
          "fatty_liver": "Fatty liver (ultrasound)", "exercise": "Regular exercise"}

def smd(a, b):
    a, b = a.dropna(), b.dropna()
    pooled_sd = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else np.nan

def table1(df, name):
    no, yes = df[df["event"] == 0], df[df["event"] == 1]
    rows = []
    for v in CONTINUOUS + BINARY:
        if v not in df.columns:
            continue
        if v in CONTINUOUS:
            fmt = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]"
        else:
            fmt = lambda s: f"{int(s.sum()):,} ({s.mean():.1%})"
        rows.append({
            "Variable": LABELS[v],
            f"No diabetes (n={len(no):,})": fmt(no[v].dropna()),
            f"Developed diabetes (n={len(yes):,})": fmt(yes[v].dropna()),
            "SMD": round(smd(yes[v], no[v]), 2),
            "Missing %": round(df[v].isna().mean() * 100, 1),
        })
    t = pd.DataFrame(rows)
    t.to_csv(TAB / f"table1_{name.lower()}.csv", index=False, encoding="utf-8-sig")
    print(f"\nTable 1 - {name}")
    print(t.to_string(index=False))
    return t

table1(china, "China")
table1(japan, "Japan")

# ----------------------------------------------------------------------------
# 3. Case-mix: are the two populations similar? (matters for external validation)
# ----------------------------------------------------------------------------
shared = ["age", "bmi", "sbp", "dbp", "fpg", "tc", "tg", "hdl", "alt", "ast",
          "sex", "current_smoker", "current_drinker"]
casemix = pd.DataFrame({
    "Variable": [LABELS[v] for v in shared],
    "China": [china[v].median() if v in CONTINUOUS else china[v].mean() for v in shared],
    "Japan": [japan[v].median() if v in CONTINUOUS else japan[v].mean() for v in shared],
    "SMD (Japan - China)": [round(smd(japan[v], china[v]), 2) for v in shared],
}).round(2)
casemix.to_csv(TAB / "casemix_china_vs_japan.csv", index=False, encoding="utf-8-sig")
print("\nCase-mix (median for continuous, proportion for binary):")
print(casemix.to_string(index=False))

# ----------------------------------------------------------------------------
# 4. Observed incidence per 1,000 person-years by clinical category
#    pd.cut() puts each value into a bin: right=False means [low, high)
# ----------------------------------------------------------------------------
FPG_BINS, FPG_LAB = [0, 5.0, 5.6, 6.1, 7.0], ["<5.0", "5.0–5.5", "5.6–6.0", "6.1–6.9"]
BMI_BINS, BMI_LAB = [0, 18.5, 23, 25, 30, 100], ["<18.5", "18.5–22.9", "23–24.9", "25–29.9", "≥30"]

def incidence_by(df, var, bins, labels):
    g = df.assign(band=pd.cut(df[var], bins=bins, labels=labels, right=False))
    out = g.groupby("band", observed=False).agg(n=("event", "size"), events=("event", "sum"),
                                                py=("time_years", "sum"))
    out["per_1000_py"] = (out["events"] / out["py"] * 1000).round(1)
    return out

print("\nIncidence per 1,000 person-years by baseline FPG (mmol/L):")
inc = {}
for df in (china, japan):
    name = df["cohort"].iloc[0]
    inc[(name, "fpg")] = incidence_by(df, "fpg", FPG_BINS, FPG_LAB)
    inc[(name, "bmi")] = incidence_by(df, "bmi", BMI_BINS, BMI_LAB)
    print(f"  {name}:\n{inc[(name, 'fpg')].to_string()}")
print("\nIncidence per 1,000 person-years by BMI (kg/m², Asian cut-offs):")
for name in ("China", "Japan"):
    print(f"  {name}:\n{inc[(name, 'bmi')].to_string()}")

# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                     "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: distributions by outcome (China). density=True -> compare SHAPES,
# because 207,659 non-cases vs 4,174 cases would otherwise hide the cases.
vars_ = [("fpg", (3, 7)), ("bmi", (15, 40)), ("age", (20, 90)),
         ("tg", (0, 5)), ("sbp", (80, 200)), ("alt", (0, 100))]
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, (v, rng) in zip(axes.flat, vars_):
    for ev, col, lab in ((0, BLUE, "No diabetes"), (1, ORANGE, "Developed diabetes")):
        ax.hist(china.loc[china["event"] == ev, v].dropna(), bins=40, range=rng, density=True,
                histtype="step", linewidth=2, color=col, label=lab)
    ax.set_title(LABELS[v], loc="left", fontsize=11, color=TEXT)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
axes.flat[0].legend(frameon=False, loc="upper left")
fig.suptitle("China cohort: baseline distributions by outcome (each curve scaled to area 1)",
             x=0.01, ha="left", fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "04_distributions_by_outcome_china.png", dpi=150)

# Figure 2: observed incidence gradients, China vs Japan
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (var, title) in zip(axes, (("fpg", "Baseline FPG, mmol/L"), ("bmi", "BMI, kg/m²"))):
    c, j = inc[("China", var)], inc[("Japan", var)]
    x = np.arange(len(c))
    w = 0.38
    for off, d, col, lab in ((-w/2 - 0.01, c, BLUE, "China"), (w/2 + 0.01, j, ORANGE, "Japan")):
        bars = ax.bar(x + off, d["per_1000_py"], width=w, color=col, label=lab)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color="#666666", padding=2)
    ax.set_xticks(x, c.index)
    ax.set_xlabel(title)
    ax.set_title("Diabetes incidence per 1,000 person-years", loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "04_incidence_by_fpg_bmi.png", dpi=150)

# Figure 3: missingness by site (China) - why smoking/HDL are missing
miss_vars = ["hdl", "ldl", "ast", "bun", "creatinine", "current_smoker", "current_drinker"]
site_miss = china.groupby("site")[miss_vars].apply(lambda d: d.isna().mean() * 100)
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(site_miss.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(miss_vars)), [LABELS.get(v, v).split(",")[0] for v in miss_vars],
              rotation=30, ha="right")
ax.set_yticks(range(len(site_miss)), [f"Site {s}" for s in site_miss.index])
for i in range(site_miss.shape[0]):
    for k in range(site_miss.shape[1]):
        val = site_miss.values[i, k]
        ax.text(k, i, f"{val:.0f}", ha="center", va="center", fontsize=7,
                color="white" if val > 60 else TEXT)
fig.colorbar(im, ax=ax, label="% missing")
ax.set_title("China cohort: % missing by site", loc="left", fontsize=11, color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "04_missing_by_site_china.png", dpi=150)

# ----------------------------------------------------------------------------
# 6. Save cleaned cohorts
# ----------------------------------------------------------------------------
china.to_csv(PROC / "china_clean.csv", index=False)
japan.to_csv(PROC / "japan_clean.csv", index=False)
print("\nSaved cleaned cohorts, tables in outputs/tables, figures in outputs/figures")
