# Security policy

## Scope
This repository holds research code and model coefficients for a 3-year incident-diabetes risk model. It holds **no patient data** (the datasets are public, de-identified and downloaded from their source) and **no credentials**.

## Supported versions
| Version | Supported |
|---|---|
| 1.0.x | Yes |

## Reporting a vulnerability
Please **do not open a public issue** for a security problem. Use GitHub's **"Report a vulnerability"** button (Security tab → Advisories) so the report stays private. You will get an acknowledgement within 7 days and a fix or mitigation plan within 30 days.

## Safe-use rules built into the code
- **Models are released as JSON only** (`models/*.json`). Loading them cannot run code. Never load `.pkl` / `.joblib` model files from anyone else: pickle-based files can execute code when opened.
- **Downloads are checksum-verified** (SHA-256) before use; a file that does not match is deleted.
- **Pinned dependencies** (`requirements.txt`), checked with `pip-audit`; Dependabot raises update pull requests weekly.
- **No shell execution**: the pipeline runner calls a fixed list of its own scripts with `subprocess.run([...])`, never `shell=True`.
- **Input checks**: `model_io.py` refuses feature sets that do not match the model's feature list.

The full pre-release review and deployment recommendations are in [`docs/SECURITY_REPORT.md`](docs/SECURITY_REPORT.md).
