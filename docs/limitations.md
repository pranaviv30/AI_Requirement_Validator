# ReqVerify System Boundaries & Known Limitations

## 1. Domain Scope
ReqVerify is designed specifically for **software requirements specifications** (IEEE 830, ISO/IEC/IEEE 29148, Agile user stories). It is not a generic prose editor or spelling checker. Its rules, lexicons, and penalty functions are calibrated to detect requirements-engineering specific defects:
- Vague non-functional criteria lacking quantitative thresholds.
- Ambiguous modals ("should", "might", "could").
- Missing actors, actions, or observable outcomes.
- Compound multi-action specifications violating atomicity.

---

## 2. Local Open-Source NLP vs Frontier LLMs

### Design Rationale
ReqVerify intentionally avoids external proprietary LLM APIs (e.g. OpenAI, Anthropic, Gemini) in favor of:
1. **Total Data Privacy**: Requirement documents remain entirely on the user's host machine with zero cloud exfiltration.
2. **Zero Operational Cost**: No recurring API bills or rate-limit throttling.
3. **Deterministic & Explainable Results**: Every issue flag links directly to an explicit rule ID, penalty weight, and textual evidence span.

### Resulting Boundaries
- **Rewrite Generation**: Suggestions follow deterministic, issue-specific replacement patterns rather than unconstrained generative rewriting. This avoids hallucinations but means suggestions may require manual fine-tuning for domain jargon.
- **Contextual Understanding**: Syntactic dependency parsing (`spaCy en_core_web_sm`) relies on standard grammatical structures. Highly colloquial, fragmented, or ungrammatical requirement text may result in missing dependency links (e.g. undetected subjects in passive sentences).

---

## 3. Semantic Similarity & Contradiction Guardrails

- **Cosine Similarity Symmetry**: Transformer embeddings place semantically related sentences close together regardless of polarity. For example, *"The user can delete files"* and *"The user cannot delete files"* produce a high cosine similarity (>0.80) despite being direct opposites.
- **Guardrail Layer**: ReqVerify mitigates this through explicit syntactic guardrails in `duplicate_detector._meaning_difference`:
  - Polar negation checks (presence of "not", "never", "cannot").
  - Numerical constraint value extraction (e.g. 30 days vs 90 days).
  - Subject and actor lemma alignment.
- When requirements differ on these dimensions, the system suppresses duplicate classification and marks them for contradiction review.

---

## 4. Document Ingestion Boundaries

1. **File Size Limit**: Enforced at 10 MB per file to prevent Denial of Service via memory exhaustion.
2. **Batch Size Ceiling**: Upper limit of 1,000 requirements per analysis to guarantee sub-minute completion on standard commodity hardware.
3. **Scanned PDF Ingestion**: Scanned documents containing only rasterized images without an underlying OCR text layer are rejected by `document_reader.py` with an actionable notification advising the user to submit an OCR-processed or native digital PDF.
