# Dependency Detector Comparison

| Dataset | Label Status | Detector | Status | Precision | Recall | F1 | Time (ms) | Failures |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| dependency_rdm_8.csv | verified-rdm | rule_needs_produces v1.0.0 | ok | 1.0000 | 1.0000 | 1.0000 | 26.92 | 0 |
| dependency_test12.csv | seed-unverified | rule_needs_produces v1.0.0 | ok | 1.0000 | 1.0000 | 1.0000 | 9.25 | 0 |
| dependency_hospital.csv | seed-unverified | rule_needs_produces v1.0.0 | ok | 0.8889 | 0.6667 | 0.7619 | 14.46 | 0 |
| dependency_university.csv | seed-unverified | rule_needs_produces v1.0.0 | ok | 0.7692 | 0.7692 | 0.7692 | 4.55 | 0 |

## Per-Type Breakdown

| Dataset | Detector | Type | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dependency_rdm_8.csv | rule_needs_produces | data | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 |
| dependency_rdm_8.csv | rule_needs_produces | functional | 0 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 |
| dependency_rdm_8.csv | rule_needs_produces | mandatory | 9 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| dependency_test12.csv | rule_needs_produces | data | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| dependency_test12.csv | rule_needs_produces | mandatory | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| dependency_hospital.csv | rule_needs_produces | data | 0 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |
| dependency_hospital.csv | rule_needs_produces | functional | 0 | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| dependency_hospital.csv | rule_needs_produces | mandatory | 5 | 0 | 7 | 1.0000 | 0.4167 | 0.5882 |
| dependency_university.csv | rule_needs_produces | data | 0 | 4 | 0 | 0.0000 | 0.0000 | 0.0000 |
| dependency_university.csv | rule_needs_produces | functional | 0 | 2 | 0 | 0.0000 | 0.0000 | 0.0000 |
| dependency_university.csv | rule_needs_produces | mandatory | 6 | 1 | 7 | 0.8571 | 0.4615 | 0.6000 |
