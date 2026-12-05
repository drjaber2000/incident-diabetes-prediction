"""Step 12 - POST-HOC sensitivity analysis: does family history of diabetes add value?

Why this step exists
  Family history was NOT used in the main model because the Japanese cohort did not
  record it, and every predictor had to exist in both cohorts for external validation.
  After all results were known, the author asked how much it would have added.
  This analysis answers that question in the Chinese data only. It is labelled
  post-hoc (decision log 20) and does NOT change the released model.

What we do
  1. Attach family history (0/1, never missing) to the imputed train/test sets by id.
  2. Refit the 13-predictor logistic model and a 14-predictor model (+ family history)
     on the SAME training set, the same way as step 06.
  3. Compare on the held-out test set: 3-year AUC with a paired bootstrap difference,
     in everyone and in the FPG < 6.1 subgroup; plus the adjusted odds ratio and a
     likelihood-ratio test on training data.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import make_features, FEATURES, HORIZON   # noqa: E402

DATA = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
SEED = 42
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- 1. data
train = pd.read_csv(DATA / "china_train_imputed.csv")
test = pd.read_csv(DATA / "china_test_imputed.csv")
fh = pd.read_csv(DATA / "china_clean.csv", usecols=["id", "family_hx"])
if fh["family_hx"].isna().any():
    raise ValueError("family_hx has missing values - this analysis assumes complete data")

train = train.merge(fh, on="id", how="left", validate="one_to_one")
test = test.merge(fh, on="id", how="left", validate="one_to_one")
if train["family_hx"].isna().any() or test["family_hx"].isna().any():
    raise ValueError("Some ids did not match china_clean.csv")

print("Family history of diabetes (China):")
for name, d in [("train", train), ("test", test)]:
    rate = d.groupby("family_hx")["event"].mean() * 100
    print(f"  {name}: prevalence {d.family_hx.mean() * 100:.1f}% | diabetes during follow-up "
          f"{rate.get(1, np.nan):.1f}% with vs {rate.get(0, np.nan):.1f}% without")

# ---------------------------------------------------------------- 2. fit both models
def design(d, with_fh):
    X = make_features(d)
    if with_fh:
        X = X.assign(family_hx=d["family_hx"].values)
    return sm.add_constant(X)

fits = {}
for label, with_fh in [("13 predictors (main)", False), ("14 predictors (+ family history)", True)]:
    fits[label] = sm.Logit(train["event"], design(train, with_fh)).fit(disp=False)

base, ext = fits["13 predictors (main)"], fits["14 predictors (+ family history)"]
or_ = np.exp(ext.params["family_hx"])
ci = np.exp(ext.conf_int().loc["family_hx"])
lr = 2 * (ext.llf - base.llf)
p_lr = stats.chi2.sf(lr, df=1)
print(f"\nAdjusted odds ratio for family history: {or_:.2f} ({ci[0]:.2f} to {ci[1]:.2f}), "
      f"p = {ext.pvalues['family_hx']:.2g}")
print(f"Likelihood-ratio test (training): chi2 = {lr:.1f}, p = {p_lr:.2g}")
print(f"Unadjusted odds ratio: "
      f"{np.exp(sm.Logit(train['event'], sm.add_constant(train[['family_hx']])).fit(disp=False).params['family_hx']):.2f}")

# ---------------------------------------------------------------- 3. compare on test (3-year AUC)
p_base = base.predict(design(test, False))
p_ext = ext.predict(design(test, True))

t, e = test["time_years"].values, test["event"].values
case = (e == 1) & (t <= HORIZON)
ctrl = t > HORIZON
known = case | ctrl                           # same 3-year definition as step 10

def compare(mask, label, n_boot=1000):
    idx = np.where(mask & known)[0]
    y = case[idx].astype(int)
    a0, a1 = roc_auc_score(y, p_base.values[idx]), roc_auc_score(y, p_ext.values[idx])
    diffs = []
    for _ in range(n_boot):                    # paired bootstrap: same people for both models
        b = rng.choice(idx, len(idx), replace=True)
        yb = case[b].astype(int)
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, p_ext.values[b]) - roc_auc_score(yb, p_base.values[b]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  {label:<22} events {y.sum():>4} | AUC 13 = {a0:.4f} | AUC 14 = {a1:.4f} | "
          f"difference {a1 - a0:+.4f} ({lo:+.4f} to {hi:+.4f})")
    return {"subset": label, "events_3y": int(y.sum()), "AUC_13": round(a0, 4), "AUC_14": round(a1, 4),
            "diff": round(a1 - a0, 4), "diff_low": round(lo, 4), "diff_high": round(hi, 4)}

print("\n3-year AUC on the China test set (paired bootstrap 95% CI):")
rows = [compare(np.ones(len(test), bool), "All test"),
        compare(test["fpg"].values < 6.1, "FPG < 6.1")]

# ---------------------------------------------------------------- 4. why so little gain? (explanatory checks)
full_13, full_14 = roc_auc_score(e, p_base), roc_auc_score(e, p_ext)
print(f"\nFull-follow-up test AUC (diabetes at any time): 13 = {full_13:.4f} | 14 = {full_14:.4f} "
      f"| difference {full_14 - full_13:+.4f}")
print(f"3-year cases with a recorded family history: {int((case & (test.family_hx.values == 1)).sum())} "
      f"of {int(case.sum())}")
for g, d in test.groupby("family_hx"):
    c = d[d.event == 1]
    print(f"  family history = {g}: {len(c)} cases, diagnosed within 3 y: {(c.time_years <= HORIZON).mean():.0%}")
by_fu = test.groupby(pd.cut(test.time_years, [0, 2, 3, 4, 10]), observed=True).family_hx.mean() * 100
print("Recorded family history by follow-up length (%):",
      ", ".join(f"{k}: {v:.1f}" for k, v in by_fu.items()))

out = pd.DataFrame(rows)
out["full_followup_AUC_13"], out["full_followup_AUC_14"] = round(full_13, 4), round(full_14, 4)
out["family_hx_OR"] = round(or_, 3)
out["OR_low"], out["OR_high"] = round(ci[0], 3), round(ci[1], 3)
out["LR_chi2"], out["LR_p"] = round(lr, 2), p_lr
out.to_csv(TABLES / "12_family_history_sensitivity.csv", index=False)
print("\nSaved tables/12_family_history_sensitivity.csv")
