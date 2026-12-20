# Automatic Requirements Traceability Matrix

## Overview
The Requirements Traceability Matrix (RTM) in **ReqVerify** automatically creates, validates, and maintains directional relationships between requirements in the same project:

1. **`duplicate_of`**: Exact duplicates and accepted/potential semantic duplicates detected by the similarity pipeline.
2. **`conflicts_with`**: Rule-based and NLI-confirmed contradictions detected by the conflict engine.
3. **`related_limits`**: Requirements describing the same behavior with different numeric limits requiring confirmation.
4. **`derived_from`**: Optional manual derivation links.

## Validation & Integrity Rules
- Both `source_req_id` and `target_req_id` must exist in the same project.
- Self-links (`source == target`) are rejected.
- Duplicate `(project_id, source_req_id, target_req_id, link_type)` entries are prevented via a database unique constraint.
- Dangling links referencing deleted requirements are automatically removed on re-analysis or requirement deletion.
- Source metadata (`source_file`, `source_section`, `source_line`) is recorded per requirement during ingestion.
- External artifact coverage displays **"Not applicable. This project has no test or design artifacts to link to."**
