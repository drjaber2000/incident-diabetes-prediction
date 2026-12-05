# Step 12 — Post-hoc sensitivity analysis: family history of diabetes (2026-12-05)

Script: `notebooks/12_sensitivity_family_history.py` · output: `outputs/12_sensitivity_family_history_output.txt` · table: `outputs/tables/12_family_history_sensitivity.csv`

## Why
Family history was excluded from the main model because the Japanese (NAGALA) dataset does not record it, and every predictor had to be available in both cohorts for external validation. After all results were known, the author asked how much it would have added. **Post-hoc** (decision log 20); the released model is unchanged.

## Method
China only. Family history (0/1, complete) joined to the imputed training and test sets by id. Logistic model refitted with 13 vs 14 predictors on the same training set (as in step 06). Test-set 3-year AUC compared with a paired bootstrap (1,000 resamples); same 3-year case/control definition as step 10.

## Results
| | Value |
|---|---|
| Recorded prevalence | 2.0% (train), 2.1% (test) |
| Diabetes during follow-up | 3.9% with vs 1.9% without family history |
| Adjusted odds ratio (13 other predictors) | **2.38 (1.92 to 2.95)**, p < 0.001; unadjusted 2.06 |
| Likelihood-ratio test (training) | χ² 53.5, p < 0.001 |
| 3-year AUC, all test (543 events) | 0.9327 → 0.9322 (difference −0.0006, −0.0010 to −0.0001) |
| 3-year AUC, FPG < 6.1 (250 events) | 0.8913 → 0.8905 (−0.0009, −0.0016 to +0.0001) |
| Full-follow-up AUC | 0.9011 → 0.9021 (+0.0010) |

## Why a strong risk factor adds almost nothing here
1. **Rarely recorded:** 2% prevalence (published adult populations typically report much higher), so it can re-rank very few people. Only **14 of 543** three-year cases had it recorded.
2. **Later diagnosis:** only 26% of family-history cases were diagnosed within 3 years vs 44% of other cases, so the small gain over full follow-up (+0.001) disappears at the 3-year horizon.
3. **Inconsistent recording:** recorded in 1.7% of people with 2–3 y follow-up vs 2.7% with > 4 y, suggesting recording differed by period or site (under-ascertainment).

## Conclusion
Excluding family history cost essentially no discrimination **in these data**. This says more about how it was recorded than about its biological importance: it is a well-established risk factor (adjusted OR 2.4 here). In a setting where family history is recorded systematically (e.g. structured fields in a Saudi PHM record), it should be tested as an additional predictor during local validation (Phase A).
