# Pre-release security review and deployment recommendations

**Project:** Incident diabetes prediction (v1.0.0) · **Review date:** 2026-12-05 · **Reviewer:** Jaber Abdullah, MD, with AI assistance (Claude, Anthropic) · **Status:** cleared for public release of code and model coefficients; **not** cleared for clinical deployment (see Part C).

---

## Executive summary (for non-technical readers)

| Question | Answer |
|---|---|
| Does the public repository contain patient data? | **No.** Data are downloaded by the user from the original public archives; the repository holds only code, model coefficients and summary results. |
| Does it contain passwords, keys or personal details? | **No.** Automated secret scan found none; personal folder paths were removed from logs. |
| Could someone use the released files to attack a computer that loads them? | **Very unlikely.** Models are plain JSON text (cannot run code). Downloads are verified by checksum. No known vulnerable software versions. |
| Was anything wrong found? | Yes, and fixed before release: one **syntax error** in `08c_export_models.py` (pipeline would have stopped), four `assert` statements used as safety checks, and pickle-based model files. |
| Is the model safe to deploy to 3 million people today? | **Not yet.** The code is safe to publish; a live deployment needs the controls in Part C (privacy law, hospital cybersecurity standards, medical-device review, local validation). |

**Overall code risk rating: LOW.** Deployment risk depends on the platform it is installed in, and is addressed by the 25 recommendations below.

---

## Part A — What was tested

| # | Check | Tool / method | Result | Evidence |
|---|---|---|---|---|
| A1 | Static security analysis of all Python (1,531 lines) | `bandit` 1.x, all tests | **0 issues** (high/medium/low). 3 lines carry justified `# nosec` markers (A6, A7) | `docs/security/bandit_report.txt` |
| A2 | Known vulnerabilities in dependencies | `pip-audit` against `requirements.txt` (pinned) | **No known vulnerabilities** | `docs/security/pip_audit_report.txt` |
| A3 | Hard-coded secrets (API keys, tokens, passwords, cloud keys) | Pattern search (`api_key=`, `token=`, `ghp_`, `sk-`, `AKIA…`, `.env`, `.pem`) | **None found** | — |
| A4 | Personal data leakage | Search for user folder names, e-mail, personal paths in code, logs and docs | Personal Windows path found in two run logs → **sanitised** before release | — |
| A5 | Unsafe deserialisation (pickle/joblib) | Manual review | Released models converted to **JSON**; `model_io.py` loads JSON only. Two internal `joblib.load` calls remain (steps 08, 08c) reading files written **by the same local run**; these files are git-ignored and never distributed | `notebooks/model_io.py` |
| A6 | Network download integrity | Manual review | Fixed HTTPS URL; **SHA-256** verified; mismatching file deleted | `notebooks/00_download_data.py` |
| A7 | Command injection | Manual review | `subprocess.run([sys.executable, script])`: list form, no shell, fixed script list | `run_pipeline.py` |
| A8 | Malicious spreadsheet input (XML attacks) | Manual review | `defusedxml` installed → `openpyxl` parses Excel XML safely (blocks "billion laughs"/XXE) | `requirements.txt` |
| A9 | Safety checks removable at runtime | Bandit B101 | 4 `assert` statements (disabled by `python -O`) → replaced by explicit `raise ValueError` | — |
| A10 | Code correctness | `py_compile` on every script | **1 syntax error found and fixed** (`08c_export_models.py`, line 88) | — |
| A11 | Reproducibility / integrity | Full pipeline re-run from raw data | All results identical, model files byte-identical (`docs/TRANSPARENCY.md` decision 19; hashes in `models/SHA256SUMS`) | `outputs/logs/` |
| A12 | Licence and data terms | Manual | Code MIT; data CC0, not redistributed | `LICENSE` |

### Residual risks (accepted for a research release)
1. **Internal joblib files** (A5): safe because they are created and read on the same machine in the same run. If someone replaces `outputs/models/*.joblib` with a malicious file before running step 08, code could execute. *Mitigation:* never copy those files from others; v1.1 should remove them entirely (export directly to JSON in step 06/07).
2. **Japan dataset is downloaded manually** (Dryad blocks automated download). *Mitigation:* `00_download_data.py` checks its SHA-256 too.
3. **Third-party packages** can become vulnerable after release. *Mitigation:* Dependabot (configured) + re-run `pip-audit` before every release.

---

## Part B — GitHub repository hardening (do at publication)

| # | Recommendation | Why | How |
|---|---|---|---|
| B1 | **Two-factor authentication** on the GitHub account | Account takeover = attacker can change the model | Settings → Password and authentication |
| B2 | **Secret scanning + push protection** | Blocks accidental upload of keys | Repo → Settings → Code security |
| B3 | **Dependabot alerts and security updates** | Warns when a dependency gets a CVE | Same page; `dependabot.yml` already included |
| B4 | **CodeQL code scanning** (default setup) | Automated security analysis on every push | Code security → Code scanning → Default |
| B5 | **Branch protection on `main`** (no force-push, no deletion, PR review) | Prevents silent tampering with released coefficients | Settings → Rules → Rulesets |
| B6 | **Private vulnerability reporting** | Lets researchers report issues privately | Code security → Private vulnerability reporting |
| B7 | **Signed release tag** `v1.0.0` + SHA-256 of `models/*.json` in release notes | Users can verify they have the authentic model | `git tag -s`; `sha256sum models/*.json` |
| B8 | **Keep manuscript, pitch and raw data in the private archive** until acceptance | Avoids premature disclosure / prior-publication issues | Separate private repo |
| B9 | Archive the release on **Zenodo** (DOI) | Permanent, citable, tamper-evident copy | GitHub–Zenodo integration |

---

## Part C — Deployment to a 3-million-member PHM platform

Deploying a prediction model into population health management changes the threat picture: the code becomes part of a system that holds **identifiable health data on millions of people**. The model itself is small (13 coefficients); the risk lies in the data pipeline around it.

### C1. Threat model

| Threat | Example | Impact | Control |
|---|---|---|---|
| **Data breach** | Risk scores + identifiers exfiltrated | Privacy harm, regulatory penalty, loss of trust | C2.1–C2.6 |
| **Model tampering** | Coefficient file altered so high-risk people score low | Missed prevention at scale, silent harm | C2.7, C2.8 |
| **Data poisoning** | Corrupted lab feed (e.g. glucose in mg/dL instead of mmol/L) | Everyone appears high or low risk | C2.9, C3.2 |
| **Input manipulation** | Out-of-range or wrong-unit values | Nonsense risk for individuals | C2.9 |
| **Membership / attribute inference** | Inferring someone's data from outputs | Low for logistic regression trained on public data; higher after retraining on local data | C2.10 |
| **Insider misuse** | Staff querying VIP or relatives' risk scores | Privacy breach | C2.2, C2.5 |
| **Supply-chain** | Compromised Python package | Code execution on server | C2.11 |
| **Ransomware / availability** | Scoring system encrypted | Programme stops; no direct patient harm | C2.12 |
| **Automation bias / misuse** | Score used to deny care or insurance | Discrimination, ethical harm | C4 |

### C2. Technical controls (recommendations 1–12)

1. **Data minimisation** — the model needs only 13 values plus a pseudonymous ID. Do not send names, national ID, phone numbers to the scoring service; re-identify only inside the care-management system.
2. **Role-based access control** — care coordinators see their panel only; analysts see pseudonymised data; no one sees everything by default. Quarterly access review.
3. **Encryption** — TLS 1.2+ in transit; AES-256 at rest; keys in a managed key vault, not in code.
4. **Hosting in-Kingdom** on an approved government/health cloud or on-premise, in line with national data-residency rules.
5. **Audit logging** — every score generated, every record viewed, every model change; tamper-evident, retained per policy, reviewed monthly.
6. **Separate environments** — development uses de-identified or synthetic data; production data never on laptops.
7. **Model integrity** — store the SHA-256 of `logistic_3y.json` in the deployment configuration; the service refuses to start if the hash differs. Changes only through a signed, reviewed release.
8. **Model registry and versioning** — every score stored with the model version that produced it, so any result can be traced and reproduced.
9. **Input validation at the gate** — reject or flag: missing values beyond policy, units outside plausible limits (use `LIMITS` in `04_eda.py`), FPG ≥ 7.0 mmol/L (already diabetic → not eligible), age < 20, pregnancy, known diabetes. Log rejected records.
10. **Output privacy** — publish only aggregate statistics outside the care team; apply small-cell suppression (< 5 people) in dashboards. If the model is retrained on local data, assess membership-inference risk before releasing new coefficients.
11. **Software supply chain** — build from the pinned `requirements.txt` in a controlled image; vulnerability scan the image (`pip-audit`, container scanner) on every build; no internet access from the production scoring server.
12. **Resilience** — backups, documented restore test, the score is non-urgent so a batch re-run is an acceptable recovery plan.

### C3. Monitoring and model safety (recommendations 13–17)

13. **Monthly drift monitoring** of each input (mean, missing %, out-of-range %) and of the predicted-risk distribution; alert if a variable shifts > 0.2 SD or missingness doubles.
14. **Unit-change detection** — a sudden jump in glucose or lipids almost always means a lab-system change, not a population change.
15. **Annual performance audit** — observed vs predicted 3-year incidence (O/E), AUC, calibration slope, overall and by sex, age band, nationality and region.
16. **Pre-defined triggers** — recalibrate if O/E outside 0.8–1.2; suspend and review if AUC < 0.75 or any subgroup shows clear harm.
17. **Change control** — any recalibration or retraining is a new version with its own validation report, approved by the governance committee before release.

### C4. Governance, law and ethics (recommendations 18–25)

18. **Personal Data Protection Law (PDPL)** and its implementing regulations (SDAIA): health data are sensitive data — document the lawful basis, purpose limitation, retention, data-subject rights, and complete a data-protection impact assessment before go-live.
19. **National Cybersecurity Authority (NCA)** controls applicable to the operator (Essential Cybersecurity Controls; Data Cybersecurity Controls; cloud controls where relevant) — map C2 to these controls with the organisation's CISO.
20. **SFDA medical-device classification** — a tool that generates individual disease-risk scores used to direct care may be regulated as Software as a Medical Device; request a classification decision under SFDA guidance on AI/ML-based medical devices before clinical use.
21. **Ethics / IRB approval** for local validation using Saudi records; registration of the evaluation protocol.
22. **Local validation before use** — this model has never seen Saudi data. Run a silent (shadow) pilot: score retrospectively, compare with actual 3-year outcomes, recalibrate, then decide.
23. **Fairness review** — compare performance and the share of each group flagged (sex, age, nationality, region); ensure flagging leads to an offer of prevention, never to denial of services, insurance or employment.
24. **Human in the loop** — the score prioritises outreach; a clinician or care coordinator decides; patients can decline.
25. **Transparency to the public** — plain-language notice that a risk model is used, what data it uses, and how to opt out or ask questions.

---

## Part D — Release checklist

- [x] Bandit: 0 issues
- [x] pip-audit: no known vulnerabilities
- [x] No secrets, no personal paths, no patient data
- [x] Models JSON-only; checksum-verified downloads; defusedxml; no shell
- [x] Syntax check of every script; full pipeline re-run
- [ ] B1–B7 enabled on GitHub at publication
- [ ] Release tag with model SHA-256 values
- [ ] Re-run Part A before every future release

*Regulatory references should be checked against the current published versions from SDAIA, NCA and SFDA before submission to any committee; names and editions of these frameworks change over time.*
