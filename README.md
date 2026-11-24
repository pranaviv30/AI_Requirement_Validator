# ReqVerify: AI-Based Software Requirements Analysis and Validation System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-3.x-green.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: 44 Passed](https://img.shields.io/badge/tests-44%20passed-brightgreen.svg)]()
[![Scoring: ISO/IEC 25010](https://img.shields.io/badge/scoring-ISO%2FIEC%2025010-orange.svg)]()

ReqVerify is an explainable, AI-driven software requirements engineering application designed to analyze, validate, score, and trace software requirements specifications (SRS). Built with Python 3.12, Flask, spaCy, Sentence-Transformers, and SQLAlchemy, the system detects linguistic ambiguity, incompleteness, atomicity violations, unmeasurable non-functional requirements, semantic duplicates, and domain conflicts without relying on external paid APIs or cloud LLMs.

---

## Table of Contents

1. [Project Overview & Motivation](#1-project-overview--motivation)
2. [Key Features](#2-key-features)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
4. [ISO/IEC 25010 Multi-Dimensional Quality Scoring](#4-isoiec-25010-multi-dimensional-quality-scoring)
5. [Validation Rules Catalog](#5-validation-rules-catalog)
6. [Duplicate & Conflict Detection Engine](#6-duplicate--conflict-detection-engine)
7. [Traceability Matrix & Test Case Generation](#7-traceability-matrix--test-case-generation)
8. [Security & Authentication](#8-security--authentication)
9. [Empirical Evaluation & Benchmarks](#9-empirical-evaluation--benchmarks)
10. [Installation & Setup](#10-installation--setup)
11. [Running the Application](#11-running-the-application)
12. [Testing & Verification](#12-testing--verification)

---

## 1. Project Overview & Motivation

### The Problem in Traditional Requirements Engineering
Requirements engineering errors account for **40% to 50% of all software defects**, and remediating a defect during production costs up to **100× more** than correcting it during the requirements phase (Boehm's First Law of Software Engineering). Traditional manual SRS inspections are:
- **Labor-intensive & slow**: Reviewing hundreds of specification items requires significant engineering hours.
- **Inconsistent & subjective**: Different reviewers interpret ambiguous terms (e.g., "fast", "user-friendly", "robust") differently.
- **Prone to semantic oversight**: Detecting duplicate requirements or conflicting business logic across disparate functional modules is cognitively difficult for humans.

### How ReqVerify Solves It
ReqVerify provides automated, transparent, and explainable requirement validation:
- **100% Local & Privacy-Preserving**: Runs entirely on local CPU/GPU hardware using open-source models (`en_core_web_sm` and `all-MiniLM-L6-v2`). No requirement text is sent to third-party APIs.
- **Explainable Evidence**: Every flagged issue, duplicate candidate, or conflict cites specific linguistic evidence, token spans, rule identifiers, and constructive rewrite suggestions.
- **Multi-Dimensional Quality Metrics**: Evaluates specifications across 6 dimensions aligned with ISO/IEC 25010 software product quality models.
- **Traceability & Verification**: Automatically synthesizes BDD (Given-When-Then) test cases and boundary value partitions ($X-1, X, X+1$) while tracking bidirectional traceability links.

---

## 2. Key Features

- **Multi-Format Ingestion**: Upload TXT, CSV, XLSX, DOCX, and text-based PDF documents with magic-byte file signature validation and 10 MB upload limits.
- **7-Category Classification**: Functional, Performance, Security, Usability, Reliability, Scalability, and General classification with explainable token evidence.
- **ISO/IEC 25010 Quality Engine**: Computes normalized per-requirement and mean batch quality scores (0–100) and letter grades (A–F).
- **Expanded Validation Catalog**: 11 deterministic rules covering vagueness (`AMB-01`), weak modals (`AMB-02`), unanchored pronouns (`AMB-03`), placeholders (`TBD-01`), passive/missing actors (`COM-01`), missing actions (`COM-02`), missing objects (`COM-03`), acceptance criteria (`COM-04`), compound sentences (`ATO-01`), word limits (`ATO-02`), and unmeasurable NFRs (`TST-01`, `TST-02`).
- **Vectorized Duplicate Detection**: Vector dot-product matrix multiplication ($\mathbf{E}\mathbf{E}^T$) using 384-dimensional dense sentence embeddings with SHA-256 SQLite embedding caching.
- **NLI & Rule Conflict Detection**: Detects permission contradictions, enable/disable inversions, numeric constraint conflicts, and natural language inference (NLI) contradiction verification.
- **Traceability Matrix**: Project-scoped bidirectional artifact linking (`tested_by`, `conflicts_with`, `derived_from`, etc.) with orphan warning indicators and verification coverage percentage.
- **Automated Test Case Generation**: Synthesizes draft Given-When-Then BDD scenarios and 3-point equivalence boundary values ($X-1, X, X+1$) for numeric parameters.
- **Interactive Rewrites**: In-place requirement rewriting with live $\Delta\text{Score}$ delta tracking and revision history.
- **Multi-Format Reports**: Professional Word (.docx), Excel workbook (.xlsx), tabular (.csv), raw payload (.json), and print-ready browser preview (`@media print`).
- **Enterprise-Grade Security**: Argon2-cffi password hashing, 15-minute account lockout after 5 consecutive failed attempts, CSRF protection, and SQLite persistence.

---

## 3. System Architecture & Data Flow

### Architecture Workflow Diagram

```text
User / Requirements Engineer
      │
      ▼
Frontend Interface (Flask SSR, Jinja2, Vanilla CSS3 with Dark/Light Themes, Polling JS)
      │  HTTP POST / Form & Document Upload
      ▼
Flask Application Layer (Routes, Session Management, CSRF, Authentication Guard)
      │
      ├── Authentication & Security (Argon2-cffi, Lockout Tracker)
      ├── Document Ingestion (Magic-byte validation, CSV/XLSX column auto-detection)
      ├── Background Worker (ThreadPoolExecutor Job Manager with Polling Status)
      │
      ▼
NLP & AI Processing Pipeline
      │
      ├── Shared Preprocessor (spaCy en_core_web_sm: Lemmatization, POS, Dependency Trees)
      ├── Requirement Classifier (7 categories with priority precedence)
      ├── Validation Engine (11 deterministic quality rules)
      ├── Duplicate Detection (Sentence-Transformers all-MiniLM-L6-v2, Vector Dot Product)
      ├── Conflict Detection (Domain Conflict Rules + Cross-Encoder NLI Classifier)
      └── Quality Scorer (ISO/IEC 25010 6-Dimensional Weighted Penalty Model)
      │
      ▼
Persistence & Caching Layer (SQLAlchemy 2.x SQLite: reqverify.db)
      ├── Users & Login Attempts
      ├── Projects & Analyses
      ├── Requirements & Quality Scores
      ├── Duplicate & Conflict Pairs
      ├── Traceability Links & BDD Test Cases
      └── Embeddings & NLI Decision Caches
      │
      ▼
Output & Delivery Layer
      ├── Interactive Results Dashboard (Filterable tables, SVG charts, Score cards)
      ├── Traceability Matrix & Test Case Management
      └── Multi-Format Report Exporter (DOCX, XLSX, CSV, JSON, Print Preview)
```

---

## 4. ISO/IEC 25010 Multi-Dimensional Quality Scoring

ReqVerify models requirement quality across **6 distinct quality dimensions** aligned with ISO/IEC 25010 and IEEE 830 standards:

| Dimension | Weight ($w_d$) | Associated Rules | Focus Area |
| :--- | :---: | :--- | :--- |
| **Clarity** | 0.20 | `AMB-01`, `AMB-02`, `AMB-03`, `TBD-01` | Ambiguity, weak modals, pronouns, placeholders |
| **Completeness** | 0.25 | `COM-01`, `COM-02`, `COM-03`, `COM-04` | Missing actors, actions, targets, acceptance criteria |
| **Testability** | 0.20 | `TST-01`, `TST-02` | Unmeasurable NFRs, lack of observable verification criteria |
| **Atomicity** | 0.10 | `ATO-01`, `ATO-02` | Compound requirements, clause conjunctions, excessive length |
| **Uniqueness** | 0.10 | `DUP-EXACT`, `DUP-SEMANTIC` | Exact and semantic duplicates across the specification |
| **Consistency** | 0.15 | `CNF-RULE`, `CNF-NLI` | Logical contradictions, contradictory policies, numeric conflicts |

### Mathematical Formulation

1. **Per-Dimension Score for Requirement $i$**:
   $$S_d(i) = \max\left(0, 100 - \sum_{k \in \text{Issues}(i, d)} \text{Penalty}_k\right)$$

2. **Overall Requirement Quality Score**:
   $$\text{ReqScore}(i) = \sum_{d \in D} w_d \cdot S_d(i)$$

3. **Batch Mean Quality Score**:
   $$\text{BatchScore} = \frac{1}{N} \sum_{i=1}^N \text{ReqScore}(i)$$

### Grade Mapping Scale
- **Grade A**: $90.0 \le \text{Score} \le 100.0$ (High quality, production-ready specification)
- **Grade B**: $80.0 \le \text{Score} < 90.0$ (Minor stylistic or clarity defects)
- **Grade C**: $70.0 \le \text{Score} < 80.0$ (Moderate defects requiring refinement)
- **Grade D**: $60.0 \le \text{Score} < 70.0$ (Significant ambiguity or missing criteria)
- **Grade F**: $\text{Score} < 60.0$ (Severe quality violations, unmeasurable or contradictory)

---

## 5. Validation Rules Catalog

| Rule ID | Rule Name | Dimension | Severity | Penalty | Description & Trigger Criteria |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `AMB-01` | Ambiguous Term | Clarity | Medium | 15 | Subjective or non-quantifiable terms (e.g., *fast, flexible, robust, user-friendly, approximately*). |
| `AMB-02` | Weak Modal | Clarity | Low | 5 | Non-mandatory modal auxiliaries expressing uncertainty (e.g., *should, may, might, could, would, can*). |
| `AMB-03` | Unresolved Pronoun | Clarity | Medium | 10 | Unanchored demonstrative or personal pronouns (e.g., *it, they, them, this, these, those*) without clear antecedents. |
| `TBD-01` | Placeholder Term | Clarity | High | 20 | Unresolved placeholders or incomplete specifications (e.g., *TBD, TODO, TBA, ???, fixme*). |
| `COM-01` | Missing Actor | Completeness | Medium | 10 | Requirement lacks an explicit subject, user role, system component, or recognized actor. |
| `COM-02` | Missing Action | Completeness | High | 25 | Sentence lacks an identifiable action verb or functional predicate. |
| `COM-03` | Missing Object | Completeness | Medium | 15 | Transitive action verb lacks a direct object or target entity. |
| `COM-04` | Incomplete Criteria | Completeness | Low | 10 | Requirement statement lacks operational criteria or verifiable completion conditions. |
| `ATO-01` | Multiple Actions | Atomicity | Medium | 15 | Compound sentence joining multiple independent functional actions with coordinating conjunctions (*and, or*). |
| `ATO-02` | Word Limit Exceeded | Atomicity | Low | 5 | Statement exceeds the recommended 30-word limit, increasing cognitive complexity. |
| `TST-01` | Unmeasurable NFR | Testability | High | 20 | Non-functional requirement (Performance, Scalability, etc.) lacks quantitative metric bounds. |
| `TST-02` | Non-Observable Outcome | Testability | Medium | 15 | Requirement specifies mental state or internal state without observable external system behavior. |

---

## 6. Duplicate & Conflict Detection Engine

### Optimized Semantic Duplicate Detection
- **Embedding Model**: Pre-trained `sentence-transformers/all-MiniLM-L6-v2` produces 384-dimensional dense semantic vectors.
- **Vectorized Dot Product**: Rather than nested $O(N^2)$ loops in Python, sentence embeddings are normalized and computed via a single matrix multiplication:
  $$\mathbf{S} = \mathbf{E} \cdot \mathbf{E}^T \in [-1, 1]^{N \times N}$$
- **SQLite Embedding Cache**: Computed vectors are serialized and indexed by text SHA-256 hash in `embeddings_cache` to eliminate redundant neural encoding.
- **Linguistic Guardrails**: Pairs scoring above the similarity threshold ($\ge 0.70$) undergo guardrail checks:
  - Polarity negation check: *“User can log in”* vs *“User cannot log in”* $\rightarrow$ marked `Not equivalent`.
  - Number & unit mismatch: *“Response in 2s”* vs *“Response in 10s”* $\rightarrow$ marked `Not equivalent`.
  - Condition & actor divergence: Conflicting subjects or constraints prevent false-positive duplicate flags.

### Conflict Detection Engine
Detects logical and operational contradictions across four rule classes plus NLI:
1. **Permission Conflicts**: Mutual exclusion between *allow/permit* and *deny/prohibit/block*.
2. **Enable/Disable Conflicts**: Inverted configuration flags on identical targets.
3. **Authentication Conflicts**: Contradictory authentication policies (e.g., OTP required vs OTP disabled).
4. **Numeric Threshold Conflicts**: Conflicting response times, storage quotas, or concurrency limits.
5. **Cross-Encoder NLI Verification**: Candidate conflict pairs are verified using a Natural Language Inference cross-encoder to compute contradiction probability.

---

## 7. Traceability Matrix & Test Case Generation

### Traceability Matrix
- Supports directional link types: `tested_by`, `conflicts_with`, `duplicate_of`, `derived_from`, and `rewritten_from`.
- **Coverage Metrics**: Automatically calculates percentage of requirements covered by verification links:
  $$\text{Coverage} = \frac{|\text{Tested Requirements}|}{|\text{Total Requirements}|} \times 100\%$$
- **Orphan Warning**: Highlights links pointing to deleted or non-existent requirement identifiers.
- **CSV Export**: Direct download of trace link datasets.

### Automated BDD Test Case Synthesis
For every requirement, ReqVerify synthesizes a draft BDD scenario:
- **Given**: Initial preconditions inferred from system state and requirement classification.
- **When**: Action trigger mapped from parsed subject and action lemmas.
- **Then**: Verifiable outcome asserting authorization policy, latency bounds, or state transitions.
- **Equivalence Boundary Value Analysis**: For any numeric constraint $X$, calculates 3-point test partition values:
  - **Below Boundary**: $X - 1$ (or $X - 0.1$)
  - **At Boundary**: $X$
  - **Above Boundary**: $X + 1$ (or $X + 0.1$)
- **CSV Export**: Formatted test specification table ready for test management tools (Jira, Zephyr, TestRail).

---

## 8. Security & Authentication

- **Password Hashing**: Implements `argon2-cffi` (RFC 9106 Argon2id variant, memory cost: 64 MB, time cost: 2 iterations, parallelism: 1). Automatically falls back to PBKDF2-SHA256 if Argon2 binaries are unavailable.
- **Account Lockout**: After **5 consecutive failed login attempts**, the account is locked for **15 minutes**. Lockout timestamps are persisted in the database.
- **Session Security**: Server-side SQLAlchemy session storage replaces vulnerable cookie payloads (which are restricted to 4 KB).
- **CSRF Protection**: Cryptographically secure token verification on all mutation endpoints (`/login`, `/analyze`, `/traceability/link`, `/rewrites/accept`).

---

## 9. Empirical Evaluation & Benchmarks

ReqVerify includes an automated evaluation and threshold sweep module (`evaluation.py`) running against labeled ground-truth datasets:

- **Requirements Dataset**: `data/labeled/requirements_labeled.csv` (210 annotated requirements across Functional, Performance, Security, Usability, Reliability, and Scalability).
- **Pairwise Dataset**: `data/labeled/pairs_labeled.csv` (105 labeled pairs for duplicate and conflict evaluation).

### Threshold Calibration Sweep (MiniLM-L6-v2)
A threshold sweep from $\tau = 0.70$ to $\tau = 0.94$ with a step of $0.02$ was performed:

| Threshold ($\tau$) | Precision | Recall | F1 Score | Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **0.70** | **0.6364** | **1.0000** | **0.7778** | **0.7857** |
| 0.74 | 0.6364 | 1.0000 | 0.7778 | 0.7857 |
| 0.78 | 0.6364 | 1.0000 | 0.7778 | 0.7857 |
| 0.82 | 0.6667 | 0.8571 | 0.7500 | 0.7857 |
| 0.86 | 0.6667 | 0.5714 | 0.6154 | 0.7143 |
| 0.90 | 1.0000 | 0.4286 | 0.6000 | 0.7619 |
| 0.94 | 1.0000 | 0.1429 | 0.2500 | 0.6667 |

- **Optimal Calibration Threshold**: $\tau = 0.70$ maximizes semantic recall ($100\%$) and overall F1 ($0.7778$).
- **Rule-Based Ambiguity Detection Accuracy**: **76.7%** on benchmark test partitions.

---

## 10. Installation & Setup

### Prerequisites
- Python 3.12 (64-bit recommended)
- Windows, macOS, or Linux

### Step 1: Clone and Set Up Virtual Environment
```powershell
# Navigate to workspace
cd D:\python\AI_Requirement_Validator

# Create virtual environment
py -3.12 -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Step 3: Configure Environment Variables
Create a `.env` file in the project root:
```ini
REQUIREMENTS_APP_SECRET=a-secure-random-secret-key-32-chars-minimum
DATABASE_URL=sqlite:///reqverify.db
```

---

## 11. Running the Application

### Development Server (with Auto-Launcher)
The launcher checks port 5000 availability, warms up NLP pipelines in the background, and opens your default browser:
```powershell
python launch.py
```
- Default URL: `http://127.0.0.1:5000/login`
- Default Account: `student` / `student@123`

### Production Server (Waitress WSGI)
For production deployments, multi-threaded serving is handled via Waitress:
```powershell
python run_production.py --host 0.0.0.0 --port 5000 --threads 4
```

### Command-Line Interface (CLI Mode)
Analyze specifications directly from the terminal without starting the web server:
```powershell
python main.py
```

### Run Empirical Evaluation Benchmark
Run the threshold sweep and benchmark evaluation against labeled datasets:
```powershell
python evaluation.py
```
Results are saved to `data/evaluation_results.json`.

---

## 12. Testing & Verification

The project includes 4 comprehensive test suites covering unit logic, integration workflows, Flask endpoints, and extended features:

```powershell
# Run the complete test suite (44 tests)
python -m unittest test_flask.py test_main.py test_launch.py test_extended_features.py

# Run with test coverage measurement
python -m coverage run -m unittest test_flask.py test_main.py test_launch.py test_extended_features.py
python -m coverage report --omit="*\site-packages\*,test*"
```

### Test Suite Summary
- `test_flask.py` (22 tests): Authentication, session management, CSRF checks, route protections, file upload validation, and report downloads.
- `test_main.py` (11 tests): Classification accuracy, rule heuristics, NLP tokenization, and semantic duplicate guardrails.
- `test_launch.py` (2 tests): Port availability and launcher routines.
- `test_extended_features.py` (9 tests): Argon2 password hashing, 15-minute account lockout, ISO/IEC 25010 dimensional scoring, vector dot-product embedding caching, BDD test generation with boundary partitions, traceability CRUD, and multi-format exports.

---

## Project Structure

```text
AI_Requirement_Validator/
├── app.py                      # Flask routes, error handlers, and view controllers
├── launch.py                   # Port verification and automated browser launcher
├── main.py                     # Standalone CLI interface
├── run_production.py           # Production multi-threaded WSGI runner (Waitress)
├── config.py                   # System thresholds, lexicons, and rule catalog definitions
├── database.py                 # SQLAlchemy 2.x persistence models and migrations
├── auth_service.py             # Argon2 password hashing and 15-min lockout enforcement
├── analysis_service.py         # End-to-end requirement analysis orchestrator
├── job_service.py              # Background job execution (ThreadPoolExecutor)
├── nlp_loader.py               # LRU cached spaCy and model warmup routines
├── nlp_preprocessing.py        # Tokenization, lemmatization, and linguistic feature extraction
├── requirement_classifier.py   # 7-category requirement classification
├── requirement_validator.py    # 11 deterministic quality validation rules
├── quality_scorer.py           # ISO/IEC 25010 multi-dimensional scoring engine
├── duplicate_detector.py       # Vector dot product duplicate detection & SQLite cache
├── conflict_detector.py        # Rule-based and NLI cross-encoder conflict detection
├── testcase_generator.py       # BDD Given-When-Then and boundary value generator
├── traceability_service.py     # Bidirectional traceability matrix and metrics
├── report_generator.py         # DOCX, XLSX, CSV, and JSON report exporters
├── document_reader.py          # Magic-byte file validation (TXT, CSV, XLSX, DOCX, PDF)
├── evaluation.py               # Empirical threshold sweep and evaluation engine
├── test_flask.py               # Flask application unit and integration tests
├── test_main.py                # Core NLP and rule validation tests
├── test_launch.py              # Launcher unit tests
├── test_extended_features.py   # Extended feature suite (Auth, Matrix, BDD, XLSX)
├── data/                       # Labeled evaluation benchmarks and results
│   ├── labeled/
│   │   ├── requirements_labeled.csv
│   │   └── pairs_labeled.csv
│   └── evaluation_results.json
├── docs/                       # Technical architectural specifications
│   ├── scoring.md              # ISO/IEC 25010 scoring documentation
│   ├── evaluation.md           # Empirical benchmark methodology
│   ├── traceability.md         # Traceability matrix specifications
│   ├── performance.md          # Vector optimization and benchmarks
│   └── limitations.md          # Scope and known limitations
├── static/                     # Vanilla CSS3 stylesheets and JavaScript
│   ├── style.css               # Responsive design, CSS variables, Dark Mode
│   └── app.js                  # Theme switcher, clipboard, background polling
└── templates/                  # Jinja2 SSR HTML templates
    ├── base.html
    ├── login.html
    ├── dashboard.html
    ├── analyze.html
    ├── results.html
    ├── duplicates.html
    ├── conflicts.html
    ├── rewrites.html
    ├── traceability.html
    ├── test_cases.html
    ├── reports.html
    ├── report_preview.html
    └── evaluation.html
```

---

## License

This project is licensed under the MIT License. Developed for research, education, and software requirements engineering validation.
