# ReqVerify Labeling Rubric

All seed rows currently carry `label_status = seed-unverified` and are **not** presented as verified ground truth. A second independent reviewer should label a separate file before computing inter-annotator agreement (Cohen's kappa).

## 1. Single-Requirement Defect Labels (`0` or `1`)
- **ambiguity**: Contains subjective or unquantified terms (*fast, quickly, user-friendly, flexible*). Example: *"The system shall load pages quickly."* (`1`)
- **missing_actor**: Lacks an explicit initiating user, role, or system component. Example: *"During maintenance, backup all log records."* (`1`)
- **missing_action**: Lacks an operational verb/predicate. Example: *"User password policy."* (`1`)
- **missing_object**: Transitive verb lacks a target object. Example: *"The system shall process."* (`1`)
- **multiple_actions**: Joins two or more independent actions in one requirement. Example: *"The system shall validate the user input and save the record to the database."* (`1`)
- **word_limit**: Exceeds 30 words. Example: *"The system shall display enrollment records and course schedules ... [>30 words]."* (`1`)
- **vague_nfr**: Non-functional requirement without a measurable threshold or metric. Example: *"The system shall load pages quickly."* (`1`)
- **incomplete_criteria**: Normative statement (`shall`/`must`/`should`) without a condition, threshold, or timing bound. Example: *"The system shall notify the administrator."* (`1`)
- **placeholder**: Contains unresolved draft markers (`TBD`, `TODO`, `???`, `pending`). Example: *"The maximum concurrent session limit is TBD."* (`1`)

## 2. Pairwise Labels (`duplicate`, `conflict`, `related`, `none`)
- **duplicate**: Both requirements express the same actor, action, target, and constraints (exact or same-meaning rewording). Example: *"The student can view attendance records."* vs *"Students are able to see attendance records."*
- **conflict**: Direct contradiction in permission, authentication, feature state, or mutually exclusive rule. Example: *"The system must allow login without a password."* vs *"The system must require a password."*
- **related**: Same topic or behavior with different limits/details requiring human check (not a duplicate or conflict). Example: *"The system shall respond within 2 seconds."* vs *"The system shall respond within 5 seconds."*
- **none**: Unrelated requirements or distinct operations on different targets. Example: *"The system shall encrypt passwords."* vs *"The system shall encrypt backup files."*

## 3. Consistency Guidelines
1. Label each defect column independently (`0` or `1`)—one sentence can have multiple defects (e.g., `ambiguity=1`, `vague_nfr=1`, `incomplete_criteria=1`).
2. Never mark compatible numeric upper bounds (`within 2 seconds` vs `within 5 seconds`) as `conflict`; mark them `related`.
3. Mark rows `verified` only after independent review by a second person.
