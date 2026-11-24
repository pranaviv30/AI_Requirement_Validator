# Quality Scoring Engine Specification

## Overview

ReqVerify implements a multi-dimensional, explainable requirements quality scoring model aligned with **ISO/IEC 25010** software product quality standards and **IEEE 29148** systems and software engineering requirements processes.

In traditional heuristic scoring models, penalties from every requirement are summed linearly across the entire document. Under that naive approach, any batch with more than 15–20 requirements inevitably converges to a score of zero, destroying differentiation.

ReqVerify solves this with **Per-Requirement Multi-Dimensional Scoring** aggregated into a **Mean Batch Score**.

---

## 1. Quality Dimensions and Weights

Quality is evaluated across six orthogonal dimensions defined in `scoring.yaml`:

| Dimension | Weight ($w_d$) | Description | Aligned Rules |
| :--- | :---: | :--- | :--- |
| **Clarity** | 0.20 | Free from ambiguity, subjectivity, weak modals, and placeholders. | `AMB-01`, `AMB-02`, `AMB-03`, `TBD-01` |
| **Completeness** | 0.25 | Presence of responsible actor, active verb, target object, and acceptance conditions. | `COM-01`, `COM-02`, `COM-03`, `COM-04` |
| **Testability** | 0.20 | Quantifiable verification metrics, thresholds, and observable outcomes for NFRs. | `TST-01`, `TST-02` |
| **Atomicity** | 0.10 | Single singular intent without compound conjoined actions or wordiness. | `ATO-01`, `ATO-02` |
| **Uniqueness** | 0.10 | Absence of redundant exact or semantic duplicate specifications. | `DUP-EXACT`, `DUP-SEMANTIC` |
| **Consistency** | 0.15 | Freedom from logical contradictions, conflicting permissions, or NLI contradictions. | `CNF-RULE`, `CNF-NLI` |
| **Total** | **1.00** | Full quality characteristic coverage | |

---

## 2. Mathematical Formulation

### 2.1 Per-Requirement Dimension Score
For requirement $i \in \{1, \dots, N\}$ and dimension $d$:

$$Score_d(i) = \max\left(0, 100 - \sum_{k \in \text{Issues}(i, d)} \text{Penalty}_k\right)$$

Where $\text{Issues}(i, d)$ denotes all rule violations associated with requirement $i$ mapped to dimension $d$.

### 2.2 Per-Requirement Aggregate Score
The overall quality score for requirement $i$ is the weighted sum of its dimension scores:

$$Score_{\text{req}}(i) = \sum_{d \in D} w_d \cdot Score_d(i)$$

Where $\sum_{d} w_d = 1.00$ and $Score_{\text{req}}(i) \in [0, 100]$.

### 2.3 Mean Batch Score
The final document/project quality score is the arithmetic mean across all requirements in the batch:

$$\text{Batch Score} = \frac{1}{N} \sum_{i=1}^{N} Score_{\text{req}}(i)$$

---

## 3. Letter Grade Scale

Scores map to industry-standard academic and quality assessment letter grades:

| Grade | Score Range | Interpretation | Action Required |
| :---: | :---: | :--- | :--- |
| **A** | $90.0 - 100.0$ | **Excellent** | Ready for implementation and sprint planning. |
| **B** | $80.0 - 89.9$ | **Good** | Minor clarity or modal refinement recommended. |
| **C** | $70.0 - 79.9$ | **Acceptable** | Multiple completeness or testability gaps require attention. |
| **D** | $60.0 - 69.9$ | **Marginal** | Significant ambiguities or atomic splitting required. |
| **F** | $< 60.0$ | **Unacceptable** | Missing actors, actions, or severe conflict/duplicate issues. |

---

## 4. Cross-Requirement Dimensions (Uniqueness & Consistency)

- **Uniqueness**:
  - `DUP-EXACT`: Exact lexical match after NFKC normalization $\rightarrow -40$ penalty to Uniqueness.
  - `DUP-SEMANTIC`: SentenceTransformer cosine similarity $\ge 0.85$ (calibrated) $\rightarrow -25$ penalty to Uniqueness.
- **Consistency**:
  - `CNF-RULE`: Direct rule contradiction (e.g. allow vs deny, authentication required vs optional) $\rightarrow -30$ penalty to Consistency.
  - `CNF-NLI`: DeBERTa cross-encoder contradiction confidence $\ge 0.70$ $\rightarrow -35$ penalty to Consistency.
