"""Step 9 - Explain the XGBoost model with SHAP (on the China TEST set).

SHAP (SHapley Additive exPlanations): for each patient,
    model output (log-odds) = average output (base value) + sum of one SHAP value per feature
A SHAP value = how much THAT feature pushed THIS patient's prediction up (+) or down (-),
in log-odds units. Positive = more risk.

  1. Global: which features matter most, and in which direction (beeswarm)
  2. Shapes: dependence plots for FPG, BMI, age, triglycerides, ALT, HDL
  3. Interactions: is BMI more important in younger people?
  4. Individual: waterfall explanations for one high-risk and one low-risk patient
  5. Artefact check: the imputed 'former smoker' feature
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB, MODELS = (PROJECT / "outputs" / d for d in ("figures", "tables", "models"))

# Short names + values in ORIGINAL clinical units for display
SHORT = {"age_10": "Age", "sex": "Male sex", "bmi": "BMI", "sbp_10": "SBP", "dbp_10": "DBP",
         "fpg": "FPG", "tc": "Total cholesterol", "tg_log2": "Triglycerides", "hdl": "HDL",
         "alt_log2": "ALT", "ast_log2": "AST", "current_smoker": "Current smoker",
         "former_smoker": "Former smoker"}
UNITS = {"Age": "y", "BMI": "kg/m²", "SBP": "mmHg", "DBP": "mmHg", "FPG": "mmol/L",
         "Total cholesterol": "mmol/L", "Triglycerides": "mmol/L", "HDL": "mmol/L",
         "ALT": "U/L", "AST": "U/L"}

def display_values(X):
    D = X.copy()
    D["age_10"] *= 10; D["sbp_10"] *= 10; D["dbp_10"] *= 10
    for c in ("tg_log2", "alt_log2", "ast_log2"):
        D[c] = 2 ** D[c]
    return D.rename(columns=SHORT)

test = pd.read_csv(PROC / "china_test_imputed.csv")
X = make_features(test)
Xd = display_values(X)

bst = xgb.Booster()
bst.load_model(MODELS / "xgb_final.json")
delta = json.loads((MODELS / "recalibration_3y.json").read_text())["delta"]["XGBoost"]

# ----------------------------------------------------------------------------
# SHAP values: TreeExplainer computes them EXACTLY for tree models (fast)
# ----------------------------------------------------------------------------
explainer = shap.TreeExplainer(bst)
sv = explainer.shap_values(X)                  # one row per patient, one column per feature
base = float(explainer.expected_value)
# Check the additivity property: base + sum(SHAP) = model log-odds
margin = bst.predict(xgb.DMatrix(X), output_margin=True)
print(f"Additivity check (max |difference|): {np.abs(base + sv.sum(1) - margin).max():.2e}")

expl = shap.Explanation(values=sv, base_values=np.full(len(X), base + delta),  # base shifted by
                        data=Xd.values, feature_names=list(Xd.columns))        # 3-y recalibration

# 1. Global importance: mean |SHAP|
imp = pd.Series(np.abs(sv).mean(0), index=Xd.columns).sort_values(ascending=False)
imp.round(4).to_csv(TAB / "09_shap_importance.csv", header=["mean_abs_shap"], encoding="utf-8-sig")
print("\nMean |SHAP| (log-odds):")
print(imp.round(3).to_string())

plt.figure()
shap.plots.beeswarm(expl, max_display=13, show=False)
plt.title("SHAP summary: each dot = one test patient", loc="left", fontsize=11)
plt.xlabel("SHAP value (impact on log-odds of diabetes; > 0 = higher risk)")
plt.tight_layout()
plt.savefig(FIG / "09_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close("all")

# 2. Dependence plots (sample 15,000 points for a readable plot)
rng = np.random.default_rng(42)
idx = rng.choice(len(X), 15000, replace=False)
DEP = [("FPG", (3, 7)), ("BMI", (15, 40)), ("Age", (20, 85)),
       ("Triglycerides", (0.2, 6)), ("ALT", (5, 120)), ("HDL", (0.5, 2.5))]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for ax, (f, rngx) in zip(axes.flat, DEP):
    j = list(Xd.columns).index(f)
    ax.scatter(Xd.iloc[idx, j], sv[idx, j], s=3, alpha=0.25, color="#257de0", linewidths=0)
    ax.axhline(0, color="#999999", linewidth=1, linestyle="--")
    ax.set_xlim(*rngx)
    ax.set_title(f"{f} ({UNITS.get(f, '')})", loc="left", fontsize=11, color="#191919")
    ax.set_ylabel("SHAP (log-odds)")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if f in ("Triglycerides", "ALT"):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())   # no overlapping minor labels
fig.suptitle("How each feature changes predicted risk (China test set; each dot = a patient)",
             x=0.01, ha="left", fontsize=12, color="#191919")
fig.tight_layout()
fig.savefig(FIG / "09_shap_dependence.png", dpi=150)
plt.close("all")

# 3. Interactions (exact SHAP interaction values on 5,000 patients)
sub = X.iloc[idx[:5000]]
inter = explainer.shap_interaction_values(sub)               # patients x features x features
mean_int = pd.DataFrame(np.abs(inter).mean(0), index=Xd.columns, columns=Xd.columns)
pairs = (mean_int.where(np.triu(np.ones(mean_int.shape, bool), k=1)).stack()
         .sort_values(ascending=False))
pairs.head(8).round(4).to_csv(TAB / "09_shap_top_interactions.csv", header=["mean_abs_interaction"],
                              encoding="utf-8-sig")
print("\nTop interactions (mean |SHAP interaction|):")
print(pairs.head(8).round(4).to_string())

# Age x BMI: BMI effect in younger vs older patients
jb, ja = list(Xd.columns).index("BMI"), list(Xd.columns).index("Age")
young = Xd["Age"].values < 45
fig, ax = plt.subplots(figsize=(7, 4.8))
for mask, col, lab in ((young, "#257de0", "Age < 45"), (~young, "#f47230", "Age ≥ 45")):
    m = mask[idx]
    ax.scatter(Xd.iloc[idx[m], jb], sv[idx[m], jb], s=3, alpha=0.3, color=col, linewidths=0, label=lab)
    # binned mean line
    b = pd.cut(Xd.iloc[idx[m], jb], np.arange(15, 41, 1.5))
    mean_line = pd.Series(sv[idx[m], jb]).groupby(b.values, observed=True).mean()
    ax.plot([iv.mid for iv in mean_line.index], mean_line.values, color=col, linewidth=2.5)
ax.axhline(0, color="#999999", linewidth=1, linestyle="--")
ax.set_xlim(15, 40)
ax.set_xlabel("BMI (kg/m²)"); ax.set_ylabel("SHAP for BMI (log-odds)")
ax.set_title("Does BMI matter more in younger people?", loc="left", fontsize=11, color="#191919")
ax.legend(frameon=False, markerscale=4)
ax.grid(color="#e6e6e6", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "09_shap_bmi_by_age.png", dpi=150)
plt.close("all")
slope = lambda m: np.polyfit(Xd["BMI"].values[m], sv[m, jb], 1)[0]
print(f"\nBMI SHAP slope per 1 kg/m²: age < 45 {slope(young):.3f}  |  age ≥ 45 {slope(~young):.3f}")

# 4. Individual explanations: one high-risk, one low-risk patient
risk3 = expit(margin + delta)
hi_i = int(np.argsort(risk3)[-200])          # a high-risk (not the most extreme) patient
lo_i = int(np.argsort(risk3)[len(risk3) // 2])   # a median-risk patient
for i, tag in ((hi_i, "high"), (lo_i, "typical")):
    plt.figure()
    shap.plots.waterfall(expl[i], max_display=10, show=False)
    plt.title(f"Patient ({tag} risk): predicted 3-year risk {risk3[i]:.1%}  "
              f"(outcome: {'diabetes' if test.event.iloc[i] else 'no diabetes'})", fontsize=10, loc="left")
    plt.savefig(FIG / f"09_shap_waterfall_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"\n{tag.title()}-risk patient: 3-y risk {risk3[i]:.1%}, outcome {int(test.event.iloc[i])}")
    contrib = pd.Series(sv[i], index=Xd.columns).sort_values(key=abs, ascending=False).head(5)
    for f, v in contrib.items():
        val = Xd.iloc[i][f]
        print(f"   {f:<18} = {val:>7.2f} {UNITS.get(f, ''):<7} SHAP {v:+.2f}")

# 5. Former-smoker artefact check: observed vs imputed smoking status
clean = pd.read_csv(PROC / "china_clean.csv", usecols=["id", "current_smoker", "former_smoker", "site"])
clean = clean.set_index("id").loc[test["id"]]
obs_status = np.select([clean["former_smoker"].values == 1, clean["current_smoker"].values == 1,
                        clean["former_smoker"].notna().values], ["observed former", "observed current",
                        "observed never"], default="imputed")
jf = list(Xd.columns).index("Former smoker")
chk = pd.DataFrame({"status": obs_status, "value": Xd["Former smoker"].values, "shap": sv[:, jf]})
summ = chk.groupby("status").agg(n=("shap", "size"), mean_value=("value", "mean"),
                                  mean_shap=("shap", "mean"), mean_abs_shap=("shap", lambda s: s.abs().mean()))
summ.round(4).to_csv(TAB / "09_former_smoker_check.csv", encoding="utf-8-sig")
print("\nFormer-smoker feature: SHAP by observed vs imputed status")
print(summ.round(3).to_string())
print("\nSaved figures/09_*.png and tables/09_*.csv")
