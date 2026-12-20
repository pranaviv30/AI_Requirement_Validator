# Changelog

## Recent Cleanup & Alignment
- **Removed Fine-Tune, Accept Revision, and Paraphrase Models**: Removed the "Fine-Tune & Accept Revision" / "Accept & Re-evaluate" UI and `/rewrites/accept` flow, removed the `T5` / `pegasus` paraphrase model loader and guardrails, and removed the `rewritten_from` relationship type. Rewrite suggestions now use predefined rules and placeholders only.
- **Removed Retry Message**: Replaced the `"Models are still loading"` retry error with automatic job queuing and `/health` readiness polling.
- **Removed BDD / BVA Test Case Synthesis**: Removed `testcase_generator.py`, `templates/test_cases.html`, the `TestCase` database model, and `/test-cases` routes.
- **Removed Secondary Report Exports**: Removed XLSX, CSV, and JSON report download endpoints and UI controls, retaining Interactive Quality Audit Preview (`/reports/preview` with browser Print) and Word DOCX export (`/reports/docx`).
- **Scoring Alignment (Table 3.2)**: Replaced the weighted 6-dimension formula and 69/70-point cap with per-requirement Table 3.2 penalty deductions (`max(0, 100 - sum(penalties))`) and mean batch scoring.
