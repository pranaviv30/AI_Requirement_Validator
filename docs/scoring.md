# ReqVerify Quality Scoring Model

## Overview
ReqVerify evaluates every software requirement independently across six weighted quality dimensions configured in `scoring.yaml`, then averages the per-requirement scores to produce the batch score.

## Six Dimensions & Weights
| Dimension | Weight | Associated Rules |
| :--- | :---: | :--- |
| **Clarity** | 0.20 | `AMB-01` (15), `AMB-02` (5), `AMB-03` (10), `TBD-01` (20) |
| **Completeness** | 0.25 | `COM-01` (20), `COM-02` (25), `COM-03` (15), `COM-04` (10) |
| **Testability** | 0.20 | `TST-01` (20), `TST-02` (10) |
| **Atomicity** | 0.10 | `ATO-01` (20), `ATO-02` (10) |
| **Uniqueness** | 0.10 | `DUP-EXACT` (40), `DUP-SEMANTIC` (25) |
| **Consistency** | 0.15 | `CNF-RULE` (30), `CNF-NLI` (35) |

## Formula & High-Severity Cap Rule
1. **Dimension Score**:
   $$\text{DimScore}_d(i) = \max\left(0,\; 100 - \sum_{k \in \text{Issues}(i, d)} \text{Penalty}_k\right)$$
2. **Weighted Requirement Score**:
   $$\text{RawScore}(i) = \sum_{d=1}^{6} w_d \cdot \text{DimScore}_d(i)$$
3. **High-Severity Cap Rule**:
   If requirement $i$ has **any** `high`-severity issue (such as `TBD-01`, `COM-02`, `TST-01`, `DUP-EXACT`, `CNF-RULE`, or `CNF-NLI`), its overall requirement score is capped at **69.0** (strictly below 70):
   $$\text{ReqScore}(i) = \min\big(\text{RawScore}(i),\; 69.0\big)$$
4. **Batch Score**:
   $$\text{BatchScore} = \frac{1}{N} \sum_{i=1}^{N} \text{ReqScore}(i)$$

## Interpretation
- **Grades**: `A` (90–100), `B` (80–89.9), `C` (70–79.9), `D` (60–69.9), `F` (<60).
- When no issues are detected, ReqVerify reports: *"No issues detected by automated checks. Manual review is still recommended."*
