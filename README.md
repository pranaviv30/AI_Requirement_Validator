---
title: ReqVerify
sdk: docker
app_port: 7860
---

# ReqVerify

ReqVerify helps product managers, analysts, and engineering teams review software requirements in plain language. It flags unclear wording, detects same-meaning duplicates, highlights contradictions, maps stated dependencies, and exports client-ready Word and print reports.

## Screenshots

- `[Screenshot placeholder: Review page]`
- `[Screenshot placeholder: Duplicates page]`
- `[Screenshot placeholder: Conflict review page]`
- `[Screenshot placeholder: Traceability matrix]`

## Quick Start (3 Commands)

```bash
pip install -r requirements.txt
cp .env.example .env  # set REQUIREMENTS_APP_SECRET, REQVERIFY_ADMIN_USER, REQVERIFY_ADMIN_PASSWORD
python run_production.py
```

Open `http://127.0.0.1:5000` in your browser and sign in with the credentials you set in `.env`.

## First login

The initial admin username and password come strictly from the `REQVERIFY_ADMIN_USER` and `REQVERIFY_ADMIN_PASSWORD` environment variables (there is no default password). The admin password must be at least 12 characters long and include at least one letter, one digit, and one symbol.

## Demo Guide

Load one of the included demo sets (`demo/exam_20.txt`, `demo/shopping_8.txt`, or `demo/mixed_12.txt`) into a clean project in one command:

```bash
python scripts/load_demo.py demo/exam_20.txt --project "Exam Portal Demo"
```

- `demo/exam_20.txt`: 20-requirement exam portal specification (no duplicates, no contradictions, stated dependencies).
- `demo/shopping_8.txt`: 8-requirement RDM shopping set.
- `demo/mixed_12.txt`: 12-requirement set with a `2 seconds` vs `0 seconds` contradiction and duplicates.

## Dependency Evaluation (Measured)

| Dataset | Label Status | Precision | Recall | F1 | Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| `dependency_rdm_8.csv` (`tests/data/`) | `verified-rdm` | 1.0000 | 1.0000 | 1.0000 | 26.92 |
| `dependency_test12_unverified.csv` | `seed-unverified` | 1.0000 | 1.0000 | 1.0000 | 9.25 |
| `dependency_hospital_unverified.csv` | `seed-unverified` | 0.8889 | 0.6667 | 0.7619 | 14.46 |
| `dependency_university_unverified.csv` | `seed-unverified` | 0.7692 | 0.7692 | 0.7692 | 4.55 |

## Known Limits

- **Stated dependencies only:** The dependency detector finds needs that the requirement wording explicitly states (precondition modifiers, temporal clauses, or produce/consume object pairs). It does not infer needs that are only implied by domain knowledge.
- **CPU-only local inference:** All local models run offline from `models/`; without local models downloaded (or in lite deployments without `torch` / `sentence-transformers`), semantic duplicate and NLI checks fall back to deterministic rules and mark affected checks as "Not fully checked".

## License

MIT License.
