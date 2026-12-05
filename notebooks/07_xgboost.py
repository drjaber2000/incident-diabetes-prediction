"""Step 7 - XGBoost (gradient-boosted trees), tuned by 5-fold CV on the training set.

  1. Same 13 features and the SAME 5 folds as Step 6 -> fair comparison with logistic
  2. Grid of settings (tree depth x learning rate); for each, xgb.cv with early stopping
  3. Pick the best setting by mean CV AUC; report log-loss too
  4. Refit on the full training set; save the model
  (China test set and Japan remain locked.)
"""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, FEATURE_LABELS, make_features

PROJECT = Path(__file__).resolve().parent.parent
PROC = PROJECT / "data" / "processed"
FIG, TAB, MODELS = (PROJECT / "outputs" / d for d in ("figures", "tables", "models"))
SEED = 42

train = pd.read_csv(PROC / "china_train_imputed.csv")
X = make_features(train)
y = train["event"].astype(int)

# The SAME folds as Step 6 (same seed, same data order) -> like-for-like comparison
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))

# DMatrix = XGBoost's own fast data container
dtrain = xgb.DMatrix(X, label=y, feature_names=FEATURES)

# ----------------------------------------------------------------------------
# Fixed settings (not tuned)
#  - objective binary:logistic -> outputs a probability, like logistic regression
#  - NO class re-weighting (scale_pos_weight): with 2% events it is tempting, but it
#    inflates every predicted risk and destroys calibration. AUC does not need it.
#  - subsample / colsample_bytree 0.8: each tree sees 80% of people and 80% of
#    features -> trees differ from each other -> less overfitting
#  - min_child_weight 5: a leaf needs enough "weight" (patients) -> no tiny leaves
# ----------------------------------------------------------------------------
BASE = {"objective": "binary:logistic", "eval_metric": ["auc", "logloss"],  # early stopping uses the LAST one
        "tree_method": "hist", "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 5, "seed": SEED}

# Tuned settings
GRID = [{"max_depth": d, "eta": lr} for d in (2, 3, 4, 6) for lr in (0.03, 0.1)]

results = []
for g in GRID:
    t0 = time.time()
    cv = xgb.cv({**BASE, **g}, dtrain, num_boost_round=3000, folds=folds,
                early_stopping_rounds=100,   # stop when validation log-loss hasn't improved for 100 trees
                verbose_eval=False)
    best = cv.iloc[-1]                     # after early stopping, the last row is the best round
    results.append({**g, "n_trees": len(cv),
                    "cv_auc": best["test-auc-mean"], "cv_auc_sd": best["test-auc-std"],
                    "cv_logloss": best["test-logloss-mean"],
                    "train_auc": best["train-auc-mean"], "seconds": round(time.time() - t0)})
    r = results[-1]
    print(f"  depth {g['max_depth']}  eta {g['eta']:<5} trees {r['n_trees']:>5}  "
          f"CV AUC {r['cv_auc']:.4f} ± {r['cv_auc_sd']:.4f}  logloss {r['cv_logloss']:.4f}  "
          f"(train AUC {r['train_auc']:.4f})  {r['seconds']}s")

res = pd.DataFrame(results).sort_values("cv_auc", ascending=False)
res.to_csv(TAB / "07_xgb_tuning.csv", index=False)
best = res.iloc[0]
print(f"\nBest: depth {int(best.max_depth)}, eta {best.eta}, {int(best.n_trees)} trees, CV AUC {best.cv_auc:.4f}")

# ----------------------------------------------------------------------------
# Like-for-like comparison with logistic regression on the same folds
# (per-fold AUC and log-loss, so we can compare fold by fold)
# ----------------------------------------------------------------------------
params = {**BASE, "max_depth": int(best.max_depth), "eta": float(best.eta)}
rows = []
for k, (tr, va) in enumerate(folds, start=1):
    bst = xgb.train(params, xgb.DMatrix(X.iloc[tr], label=y.iloc[tr]), num_boost_round=int(best.n_trees))
    p_x = bst.predict(xgb.DMatrix(X.iloc[va]))
    p_l = LogisticRegression(C=np.inf, max_iter=2000).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    rows.append({"fold": k,
                 "logistic_AUC": roc_auc_score(y.iloc[va], p_l), "xgb_AUC": roc_auc_score(y.iloc[va], p_x),
                 "logistic_logloss": log_loss(y.iloc[va], p_l), "xgb_logloss": log_loss(y.iloc[va], p_x)})
cmp_ = pd.DataFrame(rows)
cmp_["AUC_gain"] = cmp_["xgb_AUC"] - cmp_["logistic_AUC"]
cmp_.to_csv(TAB / "07_xgb_vs_logistic_cv.csv", index=False)
print("\nPer-fold comparison (same folds):")
print(cmp_.round(4).to_string(index=False))
print(f"\nMean AUC: logistic {cmp_.logistic_AUC.mean():.4f} | XGBoost {cmp_.xgb_AUC.mean():.4f} | "
      f"gain {cmp_.AUC_gain.mean():+.4f} (XGBoost better in {(cmp_.AUC_gain > 0).sum()}/5 folds)")
print(f"Mean log-loss (lower = better): logistic {cmp_.logistic_logloss.mean():.4f} | "
      f"XGBoost {cmp_.xgb_logloss.mean():.4f}")

# ----------------------------------------------------------------------------
# Final model on the FULL training set with the chosen settings
# ----------------------------------------------------------------------------
final = xgb.train(params, dtrain, num_boost_round=int(best.n_trees))
final.save_model(MODELS / "xgb_final.json")
joblib.dump({"params": params, "n_trees": int(best.n_trees), "features": FEATURES},
            MODELS / "xgb_settings.joblib")
import json   # also as plain-text JSON: safe to load and human-readable
(MODELS / "xgb_settings.json").write_text(json.dumps(
    {"params": params, "n_trees": int(best.n_trees), "features": FEATURES}, indent=2))

# Built-in importance (gain = how much each feature improved the trees' splits)
imp = pd.Series(final.get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
imp = (imp / imp.sum()).sort_values()
BLUE, TEXT, GRID_C = "#257de0", "#191919", "#e6e6e6"
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh([FEATURE_LABELS[f] for f in imp.index], imp.values, color=BLUE, height=0.6)
for yy, v in enumerate(imp.values):
    ax.text(v, yy, f" {v:.1%}", va="center", fontsize=8, color="#666666")
ax.set_xlabel("Share of total gain")
ax.set_title("XGBoost: feature importance (gain), training set", loc="left", fontsize=11, color=TEXT)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color=GRID_C, linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "07_xgb_importance.png", dpi=150)
print("\nSaved outputs/models/xgb_final.json, tables/07_*.csv, figures/07_xgb_importance.png")
