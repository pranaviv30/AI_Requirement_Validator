# Requirements Traceability Matrix & Coverage Architecture

## 1. Overview
The Requirements Traceability Matrix (RTM) in **ReqVerify** provides bidirectional traceability between software requirements, validation findings, derived test cases, and related artifacts. This ensures full lifecycle visibility, verifies test coverage, and prevents orphan requirements or untested features.

---

## 2. Relational Schema & Link Semantics

Trace links are managed by `traceability_service.py` and persisted in the `trace_links` table in SQLite (`reqverify.db`):

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY` | Unique trace link identifier. |
| `project_id` | `INTEGER` | Foreign key referencing the active `projects.id`. |
| `source_req_id` | `VARCHAR(50)` | Source artifact identifier (e.g. `REQ-001`). |
| `target_req_id` | `VARCHAR(50)` | Target artifact identifier (e.g. `TC-001`, `REQ-002`). |
| `link_type` | `VARCHAR(50)` | Relationship type (see below). |
| `description` | `TEXT` | Rationale or evidence explaining the association. |
| `status` | `VARCHAR(20)` | Current link state (`active`, `deprecated`, `unverified`). |
| `created_at` | `DATETIME` | UTC timestamp of link creation. |

### Allowed Link Types
1. **`tested_by`**: Connects a requirement to an automated or manual test case (e.g., `REQ-001` $\rightarrow$ `TC-001`). Established automatically when test cases are generated.
2. **`duplicate_of`**: Connects an identical or high-similarity requirement to its canonical counterpart.
3. **`conflicts_with`**: Records a detected logical or semantic contradiction between two requirements.
4. **`derived_from`**: Establishes parent-child decomposition from system-level requirements to subsystem specifications.
5. **`rewritten_from`**: Links an accepted, fine-tuned revision back to the original flagged statement.

---

## 3. Automated Coverage Metrics

The system calculates coverage metrics using `compute_traceability_metrics()`:

$$\text{Coverage Percentage} = \left( \frac{\text{Count of Tested Requirements}}{\text{Total Project Requirements}} \right) \times 100\%$$

- **Untested Requirements**: Identifies any requirement lacking an active `tested_by` trace link.
- **Orphan Link Detection**: Identifies any trace link referencing a source or target requirement that no longer exists in the project.

---

## 4. Multi-Format Export
Traceability links can be exported in two standard formats:
- **Tabular CSV**: Downloadable directly from `/traceability/export` or the Export Center.
- **Excel Spreadsheet Tab**: Formatted sheet within `/reports/xlsx` containing full relationship metadata.
