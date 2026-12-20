# ReqVerify Production UI Walkthrough

- **Server command**: `python run_production.py --port 5056 --threads 4` (Waitress WSGI)
- **Warm-up status before walkthrough**: `{'error': None, 'loaded': True, 'stage': 'Models ready'}`
- **Sample analysis job**: Completed (`analysis_id=299`, 5 requirements including auth conflict and attendance duplicate)
- **Browser console errors**: Not applicable (executed via HTTP client `urllib.request` with cookie jar and CSRF extraction; HTML/DB state verified directly).

## Page Walkthrough Results

| Page | Route | HTTP Status | Expected Content Present | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Landing | `/` | `200` | Redirected to `/login` | Unauthenticated `/` redirects to `/login` (`Sign in` present). |
| Login | `/login` | `200` | Yes (`Sign in`) | CSRF token extracted and login succeeded. |
| Register | `/register` | `200` | Yes (`Create`) | Registration form rendered cleanly. |
| Dashboard | `/dashboard` | `200` | Yes (`Dashboard` / `Recent`) | Loaded after login. |
| Analyze | `/analyze` | `200` | Yes (`Analyze`) | Async job submitted and completed (`analysis_id=299`). |
| Results | `/results` | `200` | Yes (`REQ-001`) | Classification, issues, and plain-language status rendered. |
| Duplicates | `/duplicates` | `200` | Yes (`Same meaning`) | Automatic duplicate groups rendered (`0.78` default). |
| Conflicts | `/conflicts` | `200` | Yes (`Conflict review`) | Auth conflict rendered. |
| Rewrites | `/rewrites` | `200` | Yes (`Rewrite suggestions`) | Placeholder-first rewrite cards rendered. |
| Relationships | `/relationships` | `200` | Yes (`Relationships`) | Proposed `duplicate_of` / `conflicts_with` links rendered. |
| Reports | `/reports` | `200` | Yes (`Interactive Quality Audit`) | Two report options only (Audit Preview + DOCX). |
| Report Preview | `/reports/preview` | `200` | Yes (`Quality Audit`) | Printable audit preview rendered. |
| DOCX Download | `/reports/docx` | `200` | Yes (`python-docx` opened) | Valid `.docx` binary with non-empty paragraphs. |

## Accept / Reject Database Verification

### Duplicates (`/duplicates/decision`)
- **Accept** (`first_req_id=REQ-003`, `second_req_id=REQ-004`, `decision=accepted`):
  - HTTP `200` (after redirect)
  - `TraceLink.status` in SQLite: **`confirmed`**
  - Note: `DuplicatePair` row was `None` because `REQ-003`/`REQ-004` were stored via `duplicate_groups["same_meaning"]` and synced to `TraceLink` rather than legacy `DuplicatePair`.
- **Reject** (`first_req_id=REQ-003`, `second_req_id=REQ-004`, `decision=rejected`):
  - HTTP `200` (after redirect)
  - `TraceLink.status` in SQLite: **`rejected`**

### Relationships (`/relationships/decision`)
- **Accept** (`decision=accept`):
  - HTTP `200` (after redirect)
  - `TraceLink.status` in SQLite: **`confirmed`**, `rejection_reason`: `None`
- **Reject** (`decision=reject`, `reason="Walkthrough test"`):
  - HTTP `200` (after redirect)
  - `TraceLink.status` in SQLite: **`rejected`**, `rejection_reason`: **`Walkthrough test`**
