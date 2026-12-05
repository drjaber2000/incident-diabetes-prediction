"""Step 3 - Define the cohort and outcome for both datasets.

What this script does:
  1. Renames long raw column names to short, clear names
  2. Recodes sex, smoking and alcohol the SAME way in both cohorts
  3. Defines the outcome (event) and follow-up time in years
  4. Drops leakage / outcome-information columns
  5. Applies eligibility checks and logs how many patients each removes
  6. Saves analysis-ready CSV files to data/processed/
"""
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "data" / "processed"


# ----------------------------------------------------------------------------
# Helper: remove rows that meet a condition, and record how many were removed
# ----------------------------------------------------------------------------
def exclude(df, drop_mask, reason, log):
    """drop_mask = True for rows to REMOVE. Returns the kept rows."""
    n_before = len(df)
    kept = df.loc[~drop_mask]                 # "~" means NOT: keep rows where mask is False
    log.append((reason, n_before - len(kept), len(kept)))
    return kept


def print_flow(name, n_start, log):
    print(f"\n{name}: participant flow")
    print(f"  Start (raw file)                         {n_start:>9,}")
    for reason, n_removed, n_left in log:
        print(f"  - {reason:<38} {-n_removed:>9,}  -> {n_left:,}")


# ============================================================================
# A. CHINA (development cohort)
# ============================================================================
china_raw = pd.read_excel(RAW / "china_rich_healthcare_2018.xlsx")

# 1. Rename: {old name: new name}. Keys must match the raw header exactly.
china_names = {
    "id": "id",
    "Age (y)": "age",
    "Gender(1, male; 2, female)": "sex_raw",
    "site": "site",
    "height(cm)": "height",
    "weight(kg)": "weight",
    "BMI(kg/m2)": "bmi",
    "SBP(mmHg)": "sbp",
    "DBP(mmHg)": "dbp",
    "FPG (mmol/L)": "fpg",
    "Cholesterol(mmol/L)": "tc",
    "Triglyceride(mmol/L)": "tg",
    "HDL-c(mmol/L)": "hdl",
    "LDL(mmol/L)": "ldl",
    "ALT(U/L)": "alt",
    "AST(U/L)": "ast",
    "BUN(mmol/L)": "bun",
    "CCR(umol/L)": "creatinine",              # serum creatinine, umol/L
    "FPG of final visit(mmol/L)": "fpg_final",          # LEAKAGE - dropped below
    "Diabetes diagnosed during followup（1,Yes）": "dm_selfreport",  # outcome info - dropped
    "censor of diabetes at followup(1, Yes; 0, No)": "event",
    "year of followup": "time_years",
    "smoking status(1,current smoker;2, ever smoker;3,never smoker)": "smoking_raw",
    "drinking status(1,current drinker;2, ever drinker;3,never drinker)": "drinking_raw",
    "family histroy of diabetes(1,Yes;0,No)": "family_hx",
}
# Safety check: stop with a clear error if any expected column is absent
missing_cols = set(china_names) - set(china_raw.columns)
if missing_cols:
    raise ValueError(f"China columns not found: {missing_cols}")
china = china_raw.rename(columns=china_names)

# 2. Recode to a common scheme:  sex 1 = male, 0 = female
china["sex"] = (china["sex_raw"] == 1).astype(int)

# Smoking  (China: 1 current, 2 ever, 3 never).  Keep missing as missing (NaN):
# .where(condition) keeps the value where the condition is True, NaN elsewhere
china["current_smoker"] = (china["smoking_raw"] == 1).astype(float).where(china["smoking_raw"].notna())
china["former_smoker"] = (china["smoking_raw"] == 2).astype(float).where(china["smoking_raw"].notna())
china["current_drinker"] = (china["drinking_raw"] == 1).astype(float).where(china["drinking_raw"].notna())

# 3. Outcome: event is already 0/1; follow-up already in years
china["cohort"] = "China"

# 4. Drop leakage, outcome-information and raw recoded columns
china = china.drop(columns=["fpg_final", "dm_selfreport", "sex_raw", "smoking_raw", "drinking_raw"])

# 5. Eligibility checks
china_log = []
china = exclude(china, china["fpg"] >= 7.0, "Baseline FPG >= 7.0 (diabetic)", china_log)
china = exclude(china, china["event"].isna() | china["time_years"].isna(), "Missing outcome or follow-up", china_log)
china = exclude(china, china["time_years"] <= 0, "Follow-up time <= 0", china_log)
print_flow("China", len(china_raw), china_log)


# ============================================================================
# B. JAPAN / NAGALA (external validation cohort)
# ============================================================================
japan_raw = pd.read_excel(RAW / "japan_nagala_2018.xlsx")

japan_names = {
    "Patient Number": "id",
    "Sex, 1:Men, 2:Women": "sex",            # header is wrong: data are 1 = men, 0 = women
    "Baseline Age, yrs": "age",
    "Baseline Ethanol consumption g/wk": "alcohol_g_wk",
    "Baseline Fatty liver 0/1": "fatty_liver",
    "Baseline BMI, kg/m2": "bmi",
    "Baseline Waist circumference(WC), cm": "waist",
    "Follow up duration, days": "time_days",
    "Baseline ALT, IU/L": "alt",
    "Baseline AST, IU/L": "ast",
    "Baseline Body Weight, kg": "weight",
    "Baseline Habit of exercise 0/1": "exercise",
    "Baseline GGT, IU/L": "ggt",
    "Baseline HDL-cholesterol, mmol/L": "hdl",
    "Baseline Total Cholesterol, mmol/L": "tc",
    "Baseline Triglycerides, mmol/L": "tg",
    "Baseline HbA1c, %": "hba1c",
    "Baseline Alcohol consumption, non:1, light:2, moderate:3, heavy:4": "alcohol_cat",
    "Baseline Smoking status, 1:never, 2:past, 3:current": "smoking_raw",
    "Baseline Fasting plasma glucose, mmol/L": "fpg",
    "Baseline Systolic blood pressure, mmHg": "sbp",
    "Baseline Diastolic blood pressure, mmHg": "dbp",
    "Incident DM 0/1": "event",
}
missing_cols = set(japan_names) - set(japan_raw.columns)
if missing_cols:
    raise ValueError(f"Japan columns not found: {missing_cols}")
# Keep ONLY the renamed columns (drops mg/dL duplicates, derived flags, phenotype)
japan = japan_raw[list(japan_names)].rename(columns=japan_names)

# Sex check: confirm the 0/1 coding before trusting it
if set(japan["sex"].unique()) != {0, 1}:
    raise ValueError("Unexpected sex codes in Japan file")

# Smoking (Japan: 1 never, 2 past, 3 current) -> same scheme as China
japan["current_smoker"] = (japan["smoking_raw"] == 3).astype(float)
japan["former_smoker"] = (japan["smoking_raw"] == 2).astype(float)
# Alcohol: any regular drinking (light, moderate or heavy) = current drinker
japan["current_drinker"] = (japan["alcohol_cat"] >= 2).astype(float)

# Follow-up: days -> years (365.25 accounts for leap years)
japan["time_years"] = japan["time_days"] / 365.25
japan["cohort"] = "Japan"
japan = japan.drop(columns=["smoking_raw", "time_days"])

japan_log = []
japan = exclude(japan, japan["fpg"] >= 7.0, "Baseline FPG >= 7.0 (diabetic)", japan_log)
japan = exclude(japan, japan["hba1c"] >= 6.5, "Baseline HbA1c >= 6.5% (diabetic)", japan_log)
japan = exclude(japan, japan["event"].isna() | japan["time_years"].isna(), "Missing outcome or follow-up", japan_log)
japan = exclude(japan, japan["time_years"] <= 0, "Follow-up time <= 0", japan_log)
print_flow("Japan", len(japan_raw), japan_log)


# ============================================================================
# C. Summary of the final analysis cohorts
# ============================================================================
print("\nFinal cohorts:")
for df in (china, japan):
    name = df["cohort"].iloc[0]
    n, ev = len(df), int(df["event"].sum())
    py = df["time_years"].sum()                       # total person-years of follow-up
    print(f"  {name:<6} n={n:>7,}  events={ev:>5,} ({ev/n:.1%})  "
          f"median follow-up={df['time_years'].median():.1f} y  "
          f"incidence={ev/py*1000:.1f} per 1,000 person-years  "
          f"male={df['sex'].mean():.0%}")

print("\nChina columns:", list(china.columns))
print("Japan columns:", list(japan.columns))

shared = sorted(set(china.columns) & set(japan.columns) - {"id", "event", "time_years", "cohort"})
print("\nShared predictors:", shared)

# 6. Save (index=False: don't write pandas' row numbers as an extra column)
OUT.mkdir(parents=True, exist_ok=True)
china.to_csv(OUT / "china_cohort.csv", index=False)
japan.to_csv(OUT / "japan_cohort.csv", index=False)
print(f"\nSaved: {OUT / 'china_cohort.csv'}\n       {OUT / 'japan_cohort.csv'}")
