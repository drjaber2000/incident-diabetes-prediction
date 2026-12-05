"""Step 2 - Load and inspect both raw datasets.

Goal: see what we actually have (sheets, columns, data types, units,
missing values) BEFORE making any modelling decision.
"""
from pathlib import Path          # Path = a safe way to build file paths on any OS
import pandas as pd               # pandas = the table (DataFrame) library; "pd" is the usual nickname

# --- 1. Where the data lives -------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent   # this file's folder (notebooks) -> its parent = project root
RAW = PROJECT / "data" / "raw"                      # "/" joins path pieces

FILES = {
    "China (development)": RAW / "china_rich_healthcare_2018.xlsx",
    "Japan (validation)": RAW / "japan_nagala_2018.xlsx",
}

# Show all columns when printing (default pandas hides the middle ones)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

for name, path in FILES.items():
    print("=" * 90)
    print(name, "->", path.name)
    print("=" * 90)

    # --- 2. Which sheets are inside the Excel file? --------------------------
    xls = pd.ExcelFile(path)              # opens the workbook without reading every sheet
    print("Sheets:", xls.sheet_names)

    # --- 3. Read the first sheet into a DataFrame ----------------------------
    df = pd.read_excel(xls, sheet_name=0)  # sheet 0 = the first sheet

    # --- 4. Shape: (rows, columns) -------------------------------------------
    print(f"\nShape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # --- 5. Column names and data types --------------------------------------
    # dtype tells us how pandas stored each column:
    #   int64/float64 = numbers, object = text (or mixed), datetime64 = dates
    print("\nColumns and data types:")
    print(df.dtypes.to_string())

    # --- 6. First 5 rows: what does a patient record look like? --------------
    print("\nFirst 5 rows:")
    print(df.head())

    # --- 7. Missing values per column (count and %) --------------------------
    missing = pd.DataFrame({
        "n_missing": df.isna().sum(),                    # isna() marks blanks as True; sum() counts them
        "pct_missing": (df.isna().mean() * 100).round(1) # mean of True/False = proportion missing
    })
    print("\nMissing values:")
    print(missing.to_string())

    # --- 8. Quick numeric summary: min, max, mean -> spot units & errors -----
    print("\nNumeric summary:")
    print(df.describe().T.round(2).to_string())   # .T flips it so each variable is a row
    print()
