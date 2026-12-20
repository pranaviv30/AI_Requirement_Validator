# Dependency Detection Method

## What the Rule-Based Detector Does

The active detector (`rule_needs_produces` v1.0.0) uses spaCy dependency parses and domain-independent grammar patterns stored in `dependency_patterns.json`. For each pair of requirements `(A, B)`, it checks six explicit linguistic rules:

1. **State preconditions (R1, mandatory):** Matches past-participle modifiers or condition clauses in `A` against the main action or state of `B` (for example, a requirement acting on a "registered" entity depending on a requirement that registers that entity).
2. **Temporal clauses (R2, mandatory):** Matches `"after"`, `"only after"`, `"once"`, and `"until"` clauses in `A` against `B`'s main action (`A -> B`), and `"before"` clauses in reverse (`B -> A`).
3. **Produced/consumed data (R3, data):** Links `A` to `B` when `A` consumes an object (via a consume-group verb) whose head noun matches an object actively produced by `B` (via a produce-group verb), excluding measurement units.
4. **Functional invocation (R4, functional):** Matches `"using"`, `"via"`, or `"through"` phrases in `A` against `B`'s main action or produced object.
5. **Technical component reliance (R5, technical):** Links `A` to `B` when `A` references a configurable component term provided by `B`.
6. **Optional preconditions (R6, optional):** Matches `"may"`, `"can optionally"`, or `"if available"` clauses in `A` against `B`'s main action.

## Measured Precision and Recall (Unrounded)

Measured by `scripts/evaluate_dependencies.py` using `rule_needs_produces` v1.0.0:

### Overall by Dataset

| Dataset | Label Status | Precision | Recall | F1 | Time (ms) | Failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dependency_rdm_8.csv` | `verified-rdm` | 1.0000 | 1.0000 | 1.0000 | 26.92 | 0 |
| `dependency_test12.csv` | `seed-unverified` | 1.0000 | 1.0000 | 1.0000 | 9.25 | 0 |
| `dependency_hospital.csv` | `seed-unverified` | 0.8889 | 0.6667 | 0.7619 | 14.46 | 0 |
| `dependency_university.csv` | `seed-unverified` | 0.7692 | 0.7692 | 0.7692 | 4.55 | 0 |

### Per-Type Breakdown

| Dataset | Type | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dependency_rdm_8.csv` | `data` | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 |
| `dependency_rdm_8.csv` | `functional` | 0 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 |
| `dependency_rdm_8.csv` | `mandatory` | 9 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `dependency_test12.csv` | `data` | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `dependency_test12.csv` | `mandatory` | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `dependency_hospital.csv` | `data` | 0 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `dependency_hospital.csv` | `functional` | 0 | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `dependency_hospital.csv` | `mandatory` | 5 | 0 | 7 | 1.0000 | 0.4167 | 0.5882 |
| `dependency_university.csv` | `data` | 0 | 4 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `dependency_university.csv` | `functional` | 0 | 2 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `dependency_university.csv` | `mandatory` | 6 | 1 | 7 | 0.8571 | 0.4615 | 0.6000 |

*(Note: `dependency_hospital.csv` and `dependency_university.csv` do not specify per-link `expected_types`, so expected links default to `mandatory` in the per-type table while overall precision/recall evaluate directed `(source_id, target_id)` pairs.)*

## Known Limits

- **Explicitly stated needs only:** The rule-based detector finds needs that the requirement wording states explicitly (via state modifiers, temporal/precondition clauses, or produce/consume object pairs). It does not infer implicit workflow or domain-knowledge dependencies that are left unstated in the text.
- **No external world knowledge:** Synonymy beyond shared lemmas or implicit domain sequencing is not detected without a semantic/model-based detector.

## How to Add a Model Detector Later

1. **One class:** Implement `DependencyDetector` (`name`, `version`, `required_capabilities`, `analyze(requirements, context) -> DetectorResult`) in `detectors/<your_detector>.py`.
2. **One config entry:** Add or enable an entry under `dependency_detectors:` in `config.yaml` with `enabled: true`, `class`, `version`, and `settings` (including `timeout_sec`).
3. **One evaluation run:** Run `python scripts/evaluate_dependencies.py --detectors rule_needs_produces <your_detector>` to compare precision, recall, F1, runtime, and failure count in `docs/dependency_comparison.md`.
