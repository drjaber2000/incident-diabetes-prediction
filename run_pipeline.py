"""Run the whole analysis in order, stopping at the first failure.

Usage (from the project folder, with the project's Python environment):
    python run_pipeline.py
Each step's printed output is saved to outputs/logs/<step>_output.txt.
"""
from pathlib import Path
import os
import subprocess  # nosec B404 - runs only the fixed list of our own scripts below
import sys

ROOT = Path(__file__).resolve().parent
STEPS = ["00_download_data", "02_load_inspect", "03_define_cohort", "04_eda", "05_split_impute",
         "06_baseline_models", "07_xgboost", "08_evaluate_test", "08b_recalibrate",
         "08c_export_models", "09_shap", "10_external_validation_japan", "11_risk_stratification",
         "12_sensitivity_family_history"]

env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
(ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
for step in STEPS:
    print(f"=== {step} ===", flush=True)
    log = ROOT / "outputs" / "logs" / f"{step}_output.txt"
    with log.open("w", encoding="utf-8") as fh:
        # fixed script path, no shell, list arguments -> no command injection
        result = subprocess.run([sys.executable, str(ROOT / "notebooks" / f"{step}.py")],  # nosec B603
                                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT, check=False)
    if result.returncode != 0:
        sys.exit(f"Step {step} failed - see {log.relative_to(ROOT)}")
print("All steps completed.")
