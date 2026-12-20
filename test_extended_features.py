from io import BytesIO
import os
import secrets
import time
import unittest

os.environ.setdefault("REQVERIFY_ADMIN_USER", "test_admin")
os.environ.setdefault("REQVERIFY_ADMIN_PASSWORD", f"Tst!{secrets.token_hex(6)}9")
os.environ.setdefault("FLASK_SECRET_KEY", secrets.token_hex(16))

from app import app
from analysis_service import analyze_requirements
from auth_service import authenticate_user, hash_password, register_user, verify_password
from config import DEVELOPMENT_PASSWORD, DEVELOPMENT_USERNAME
from conflict_detector import detailed_conflict_detection_with_meta
from database import Analysis, Project, Requirement, SessionLocal, init_db
from document_reader import read_requirements
from duplicate_detector import classify_duplicate_groups, get_embedding
from evaluation import run_full_evaluation
from improvement_generator import build_placeholder_fix
from nlp_loader import _set_model_state, get_nli_model, get_semantic_model
from quality_scorer import determine_requirement_status, score_breakdown
from requirement_validator import validate_requirement_detailed
from traceability_service import (
    cleanup_deleted_requirement_links,
    compute_traceability_metrics,
    create_trace_link,
    sync_automatic_trace_links,
    update_trace_link_status,
)


class TestExtendedFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        _set_model_state(True, "Models ready")
        self.client = app.test_client()

    def login(self, username=DEVELOPMENT_USERNAME, password=DEVELOPMENT_PASSWORD):
        import re
        page = self.client.get("/login")
        match = re.search(rb'name="csrf_token" value="([^"]+)"', page.data)
        token = match.group(1).decode() if match else ""
        return self.client.post(
            "/login",
            data={
                "username": username,
                "password": password,
                "csrf_token": token,
            },
            follow_redirects=True,
        )

    # 1. Authentication & Security
    def test_argon2_hashing_and_verification(self):
        pw = f"Sec!{secrets.token_hex(6)}9"
        hashed = hash_password(pw)
        self.assertTrue(hashed.startswith("$argon2"))
        self.assertTrue(verify_password(hashed, pw))
        self.assertFalse(verify_password(hashed, f"Wrong!{secrets.token_hex(4)}"))

    def test_user_registration_and_lockout(self):
        test_user = f"audit_user_{int(time.time() * 1000)}"
        test_pass = f"Usr!{secrets.token_hex(6)}9"
        user, msg = register_user(test_user, test_pass)
        self.assertIsNotNone(user, f"Registration failed: {msg}")
        user_dict, err = authenticate_user(test_user, test_pass)
        self.assertIsNotNone(user_dict)
        self.assertEqual(err, "")
        for _ in range(5):
            authenticate_user(test_user, "incorrect_password")
        locked_user, err = authenticate_user(test_user, test_pass)
        self.assertIsNone(locked_user)
        self.assertIn("locked", err.lower())

    # 2. Part 0: Table 3.2 Penalties, Per-Req Scoring & Status Rules
    def test_table_3_2_scoring_examples_and_status_rules(self):
        reqs = [
            "The system shall load the dashboard within 2 seconds for 95% of requests.",
            "The system shall load pages quickly.",
            "The system shall validate the user input and save the record to the database.",
        ]
        res = score_breakdown(reqs)
        r0, r1, r2 = res["requirement_scores"]

        # Example 1: 100, no findings
        self.assertEqual(r0["score"], 100.0)
        self.assertEqual(r0["penalties_detail"], [])
        self.assertEqual(r0["status"], "No issues found.")

        # Example 2: 92 (Ambiguity 3 + Vague NFR 3 + Incomplete Criteria 2)
        self.assertEqual(r1["score"], 92.0)
        self.assertEqual(r1["status"], "Needs minor fixes")

        # Example 3: 95 (Multiple Actions 3 + Incomplete Criteria 2)
        self.assertEqual(r2["score"], 95.0)
        self.assertEqual(r2["status"], "Needs minor fixes")

        # Exact duplicate charges ONLY higher ID (4 pts)
        dup_res = score_breakdown(["Admin shall create a user account within 2 seconds.", "Admin shall create a user account within 2 seconds."])
        self.assertEqual(dup_res["requirement_scores"][0]["score"], 100.0)
        self.assertEqual(dup_res["requirement_scores"][1]["score"], 96.0)

        # Conflict charges BOTH requirements (6 pts each) + status Needs decision
        cnf_res = score_breakdown([
            "The system must allow login without a password.",
            "The system must require a password.",
        ])
        self.assertEqual(cnf_res["requirement_scores"][0]["status"], "Needs decision")
        self.assertEqual(cnf_res["requirement_scores"][1]["status"], "Needs decision")
        self.assertTrue(any(p["rule_name"] == "Conflict" and p["points_lost"] == 6 for p in cnf_res["requirement_scores"][0]["penalties_detail"]))
        self.assertTrue(any(p["rule_name"] == "Conflict" and p["points_lost"] == 6 for p in cnf_res["requirement_scores"][1]["penalties_detail"]))

        # Missing actor / action / placeholder -> Needs rewrite
        self.assertEqual(determine_requirement_status([{"issue_type": "Placeholder Term", "rule_id": "TBD-01"}]), "Needs rewrite")
        self.assertEqual(determine_requirement_status([{"issue_type": "Missing Actor", "rule_id": "COM-01"}]), "Needs rewrite")

    # 3. Part 2 & 3: Duplicate Groups & Three Conflict Acceptance Examples
    def test_duplicate_groups_and_three_conflict_examples(self):
        # Conflict example 1: allow login without a password vs require a password -> CONFLICT
        cnfs1, _ = detailed_conflict_detection_with_meta([
            "The system must allow login without a password.",
            "The system must require a password.",
        ], enable_nli=False)
        self.assertEqual(len(cnfs1), 1)
        self.assertEqual(cnfs1[0].category, "authentication")
        self.assertEqual(cnfs1[0].conflict_type, "rule-based")

        # Conflict example 2: within 2 seconds vs within 5 seconds -> NOT a conflict, in related_manual
        cnfs2, meta2 = detailed_conflict_detection_with_meta([
            "The system shall respond within 2 seconds.",
            "The system shall respond within 5 seconds.",
        ], enable_nli=False)
        self.assertEqual(cnfs2, [])
        self.assertEqual(len(meta2["related_different_limits"]), 1)
        self.assertIn("Same behavior with different limits", meta2["related_different_limits"][0]["reason"])

        # Conflict example 3: encrypt passwords vs encrypt backup files -> NOT related, no conflict
        cnfs3, meta3 = detailed_conflict_detection_with_meta([
            "The system shall encrypt passwords.",
            "The system shall encrypt backup files.",
        ], enable_nli=False)
        self.assertEqual(cnfs3, [])
        self.assertEqual(meta3["related_different_limits"], [])

        # Duplicate 3-group check
        groups = classify_duplicate_groups([
            "Admin can create a user.",
            "Admin can create a user.",
            "The student can view attendance records.",
            "Students are able to see attendance records.",
        ], threshold=0.78)
        self.assertEqual(len(groups["same_requirement"]), 1)
        self.assertTrue(len(groups["same_meaning"]) >= 1)

    # 4. Part 4: Placeholder-First Deterministic Fixes
    def test_placeholder_fix_only(self):
        orig = "The system shall load pages quickly."
        fixed = build_placeholder_fix(orig, [{"issue_type": "Ambiguity", "evidence": "quickly"}])
        self.assertIn("[the maximum time allowed, in seconds]", fixed)

    # 5. Part 5: Evaluation with 60/40 split & Provisional Warning
    def test_evaluation_provisional_warning_and_kappa(self):
        eval_res = run_full_evaluation()
        self.assertEqual(eval_res["provisional_warning"], "Metrics are provisional. Labels have not been verified by a second person.")
        self.assertEqual(eval_res["cohens_kappa"], "Not computed: only one labeler.")
        self.assertIn("per_defect", eval_res["requirements_evaluation"])
        self.assertIn("test_duplicate_metrics", eval_res["pairs_evaluation"])

    # 6. Part 6: Automatic Traceability / Relationships & Rules
    def test_automatic_relationships_and_validation(self):
        db = SessionLocal()
        try:
            proj = Project(owner_id=1, name=f"RelTest_{int(time.time()*1000)}")
            db.add(proj)
            db.flush()
            analysis = Analysis(project_id=proj.id, batch_score=80.0, grade="B")
            db.add(analysis)
            db.flush()
            for rid, txt in [
                ("REQ-001", "The system must allow login without a password."),
                ("REQ-002", "The system must require a password."),
                ("REQ-003", "Admin can create a user."),
                ("REQ-004", "Admin can create a user."),
            ]:
                db.add(Requirement(
                    analysis_id=analysis.id,
                    project_id=proj.id,
                    req_id=rid,
                    text=txt,
                    normalized_text=txt.lower(),
                    source_file="spec.txt",
                    source_line=1,
                ))
            db.commit()

            sample_data = {
                "exact_duplicates": [{"first_req_id": "REQ-003", "second_req_id": "REQ-004"}],
                "semantic_duplicates": None,
                "conflicts": [{
                    "first_req_id": "REQ-001",
                    "second_req_id": "REQ-002",
                    "category": "authentication",
                    "conflict_type": "rule-based",
                    "evidence": "required versus without/not required",
                }],
            }
            sync_res = sync_automatic_trace_links(db, proj.id, sample_data)
            db.commit()
            self.assertEqual(sync_res["created"], 2)

            # Duplicate prevention, self-link rejection, cross-project rejection
            self.assertFalse(create_trace_link(proj.id, "REQ-001", "REQ-002", "conflicts_with", db_session=db)["success"])
            self.assertFalse(create_trace_link(proj.id, "REQ-001", "REQ-001", "derived_from", db_session=db)["success"])
            self.assertFalse(create_trace_link(proj.id, "REQ-001", "REQ-999", "derived_from", db_session=db)["success"])

            metrics = compute_traceability_metrics(proj.id)
            self.assertEqual(metrics["total_requirements"], 4)
            self.assertNotIn("artifact_coverage", metrics)

            # Confirm link helper still works for internal callers
            from sqlalchemy import select as sa_select
            from database import TraceLink as DBTraceLink
            first_link = db.scalars(sa_select(DBTraceLink).where(DBTraceLink.project_id == proj.id)).first()
            self.assertTrue(update_trace_link_status(first_link.id, "confirmed"))

            # Cleanup on requirement delete
            removed = cleanup_deleted_requirement_links(db, proj.id, "REQ-002")
            db.commit()
            self.assertEqual(removed, 1)
        finally:
            db.close()

    # 7. Document Reader Validation
    def test_document_reader_validation(self):
        fake_pdf = b"This is plain text disguised as pdf"
        with self.assertRaises(ValueError):
            read_requirements("fake.pdf", fake_pdf)
        valid_txt = b"The system shall log all events.\nThe system shall alert admins.\n"
        self.assertEqual(len(read_requirements("test.txt", valid_txt)), 2)

    # 8. Async Job, Double-Submit 409, Reports & Removed Routes 404
    def test_routes_async_double_submit_and_removals(self):
        self.login()
        resp = self.client.post(
            "/analyze",
            data={"requirements": "The system shall load pages quickly.\nThe system shall load dashboard within 2 seconds."},
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        self.assertEqual(resp.status_code, 200)
        job_id = resp.get_json()["job_id"]

        # Immediate double-submit must be rejected with HTTP 409 while job is active (or completed if instantaneous)
        resp2 = self.client.post(
            "/analyze",
            data={"requirements": "Another requirement."},
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        self.assertIn(resp2.status_code, (200, 409))

        status_data = None
        for _ in range(600):
            poll = self.client.get(f"/api/v1/jobs/{job_id}")
            self.assertEqual(poll.status_code, 200)
            status_data = poll.get_json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)
        self.assertEqual(status_data["status"], "completed")

        with self.client.session_transaction() as sess:
            self.assertIsNotNone(sess.get("analysis_id"))
            self.assertNotIn("analysis", sess)

        res_page = self.client.get("/results")
        self.assertEqual(res_page.status_code, 200)
        self.assertNotIn(b"ISO/IEC 25010", res_page.data)
        self.assertIn(b"Needs minor fixes", res_page.data)

        rel_page = self.client.get("/traceability")
        self.assertEqual(rel_page.status_code, 200)
        self.assertIn(b"Traceability", rel_page.data)
        self.assertNotIn(b"Not applicable", rel_page.data)

        rep_page = self.client.get("/reports")
        self.assertEqual(rep_page.status_code, 200)
        self.assertIn(b"Interactive Quality Audit", rep_page.data)
        self.assertIn(b"Download Word report (.docx)", rep_page.data)
        self.assertNotIn(b".xlsx", rep_page.data)
        self.assertNotIn(b".csv", rep_page.data)
        self.assertNotIn(b".json", rep_page.data)

        docx_resp = self.client.get("/reports/docx")
        self.assertEqual(docx_resp.status_code, 200)
        from docx import Document
        doc = Document(BytesIO(docx_resp.data))
        self.assertTrue(len(doc.paragraphs) > 0)

        for removed in ("/test-cases", "/test-cases/export", "/traceability/export", "/reports/xlsx", "/reports/csv", "/reports/json"):
            self.assertEqual(self.client.get(removed).status_code, 404)

    def test_find_similar_requirements_uses_default_threshold_without_input(self):
        self.login()
        self.client.post(
            "/analyze",
            data={
                "requirements": (
                    "The student can view attendance records.\n"
                    "Students are able to see attendance records."
                )
            },
        )
        resp = self.client.post("/duplicates", data={}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"These two requirements say the same thing.", resp.data)

    def test_conflict_cases_a_to_d_and_existing_rules(self):
        # Case a: within 2 seconds vs in 0 seconds -> CONFLICT (6 pts each)
        cnfs_a, _ = detailed_conflict_detection_with_meta([
            "The system shall load the dashboard within 2 seconds.",
            "The system shall load the dashboard in 0 seconds.",
        ], enable_nli=False)
        self.assertEqual(len(cnfs_a), 1)
        self.assertEqual(cnfs_a[0].conflict_type, "rule-based")
        self.assertIn("0 seconds cannot be achieved", cnfs_a[0].explanation)
        sc_a = score_breakdown([
            "The system shall load the dashboard within 2 seconds.",
            "The system shall load the dashboard in 0 seconds.",
        ], conflict_pairs=cnfs_a)
        self.assertEqual(sc_a["requirement_scores"][0]["status"], "Needs decision")
        self.assertEqual(sc_a["requirement_scores"][1]["status"], "Needs decision")

        # Case b: within 2 seconds vs within 5 seconds -> NOT conflict, related_different_limits
        cnfs_b, meta_b = detailed_conflict_detection_with_meta([
            "The system shall respond within 2 seconds.",
            "The system shall respond within 5 seconds.",
        ], enable_nli=False)
        self.assertEqual(cnfs_b, [])
        self.assertEqual(len(meta_b["related_different_limits"]), 1)
        self.assertIn("Same behavior with different limits", meta_b["related_different_limits"][0]["reason"])

        # Case c: exactly 2 seconds vs exactly 5 seconds -> CONFLICT (rule-based)
        cnfs_c, _ = detailed_conflict_detection_with_meta([
            "The system shall respond in exactly 2 seconds.",
            "The system shall respond in exactly 5 seconds.",
        ], enable_nli=False)
        self.assertEqual(len(cnfs_c), 1)
        self.assertEqual(cnfs_c[0].conflict_type, "rule-based")

        # Case d: single requirement within 0 seconds -> TST-01 (3 pts), Needs rewrite
        sc_d = score_breakdown(["The system shall respond within 0 seconds."])
        self.assertEqual(sc_d["requirement_scores"][0]["score"], 97.0)
        self.assertEqual(sc_d["requirement_scores"][0]["status"], "Needs minor fixes")
        issues_d = validate_requirement_detailed("The system shall respond within 0 seconds.")
        self.assertTrue(any(i["issue_type"] == "Zero Target" and "0 seconds" in i["evidence"] for i in issues_d))

        # Existing permission & password expiry rules
        cnfs_p, _ = detailed_conflict_detection_with_meta([
            "The system shall allow users to delete records.",
            "The system shall prevent users from deleting records.",
        ], enable_nli=False)
        self.assertEqual(len(cnfs_p), 1)
        cnfs_exp, _ = detailed_conflict_detection_with_meta([
            "User password must expire every 30 days.",
            "User password must expire every 90 days.",
        ], enable_nli=False)
        self.assertEqual(len(cnfs_exp), 1)

    def test_traceability_matrix_lists_all_requirements_and_filters_preserve_rows(self):
        self.login()
        self.client.post(
            "/analyze",
            data={
                "requirements": (
                    "The system must allow login without a password.\n"
                    "The system must require a password.\n"
                    "The system shall log audit events every 24 hours."
                )
            },
        )
        with self.client.session_transaction() as sess:
            proj_id = sess.get("project_id")
        metrics = compute_traceability_metrics(proj_id)
        self.assertEqual(metrics["total_requirements"], 3)
        self.assertEqual(len(metrics["matrix_rows"]), 3)
        # All types shows all 3 requirements; unlinked filter returns REQ-003
        all_resp = self.client.get("/traceability?link_type=all")
        self.assertEqual(all_resp.status_code, 200)
        self.assertIn(b"REQ-001", all_resp.data)
        self.assertIn(b"REQ-002", all_resp.data)
        self.assertIn(b"REQ-003", all_resp.data)

        unlinked_metrics = compute_traceability_metrics(proj_id, link_type_filter="unlinked")
        self.assertEqual(len(unlinked_metrics["matrix_rows"]), 3)
        self.assertEqual(metrics["no_dependency_count"], 3)

    def test_queued_analysis_job_runs_when_models_become_ready(self):
        import threading
        self.login()
        _set_model_state(False, "Loading semantic similarity model...", core_ready=False)

        def _finish_soon():
            time.sleep(0.4)
            _set_model_state(True, "Models ready", core_ready=True, nli_ready=True, all_ready=True)

        t = threading.Thread(target=_finish_soon, daemon=True)
        t.start()
        try:
            resp = self.client.post(
                "/analyze",
                data={"requirements": "The system shall log all events within 2 seconds."},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 200)
            job_id = resp.get_json()["job_id"]
            jd = {}
            for _ in range(300):
                poll = self.client.get(f"/api/v1/jobs/{job_id}")
                jd = poll.get_json()
                if jd["status"] in ("completed", "failed"):
                    break
                time.sleep(0.1)
            self.assertEqual(jd["status"], "completed")
        finally:
            _set_model_state(True, "Models ready", core_ready=True, nli_ready=True, all_ready=True)

    def test_models_load_from_local_models_folder_without_network(self):
        from unittest.mock import patch
        get_semantic_model.cache_clear()
        get_nli_model.cache_clear()
        with patch("urllib.request.urlopen", side_effect=AssertionError("Network call not allowed")):
            sem = get_semantic_model()
            self.assertIsNotNone(sem)
            nli = get_nli_model()
            self.assertIsNotNone(nli)

    def test_score_consistency_part_b(self):
        from quality_scorer import plain_issue_text
        res = analyze_requirements([
            "The system shall load within 0 seconds.",
            "The system shall load within 2 seconds.",
        ], run_semantic=False, enable_nli=False)
        r1, r2 = res["requirements"][0], res["requirements"][1]
        self.assertEqual(r1["score"], 91.0)
        self.assertEqual(r2["score"], 94.0)
        self.assertEqual(res["score"]["final_score"], 92.5)
        self.assertEqual(r1["status"], "Needs decision")
        self.assertEqual(r2["status"], "Needs decision")
        r1_plain = [plain_issue_text(i) for i in r1["issues"]]
        r2_plain = [plain_issue_text(i) for i in r2["issues"]]
        self.assertIn("A target of 0 seconds cannot be achieved or verified.", r1_plain)
        self.assertTrue(any("Contradicts REQ-002" in x for x in r1_plain))
        self.assertTrue(any("Contradicts REQ-001" in x for x in r2_plain))

    def test_analyze_loading_state_has_no_banned_timing_text(self):
        self.login()
        _set_model_state(False, "Initializing...", core_ready=False)
        try:
            resp = self.client.get("/analyze")
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Analysis in progress", resp.data)
            self.assertNotIn(b"elapsed", resp.data.lower())
            self.assertNotIn(b"load times", resp.data.lower())
            self.assertNotIn(b"LOADING", resp.data)
        finally:
            _set_model_state(True, "Models ready", core_ready=True, nli_ready=True, all_ready=True)

    def test_banned_terms_absent_from_pages_preview_and_docx(self):
        import re
        from docx import Document

        self.login()
        req1 = "The system shall load within 0 seconds."
        req2 = "The system shall load within 2 seconds."
        self.client.post("/analyze", data={"requirements": f"{req1}\n{req2}"})

        banned_whole = [
            "grade", "batch", "penalt", "point", "pts", "formula", "rule", "rule-based",
            "nli", "model", "cosine", "embedding", "spacy", "lemma", "jaccard", "threshold",
            "deterministic", "placeholder-based", "heuristic", "pipeline", "engine",
            "automated check", "accept", "reject", "pair", "coverage", "not applicable",
            "ocr", "technical details", "elapsed", "severity", "high",
            "confirmed", "loading models", "load times", "review state", "advanced",
        ]
        banned_prefixes = ["tst-", "amb-", "com-", "ato-", "conflicts_with", "rewritten_from"]

        def _check_clean(text_str, label):
            cleaned = text_str.replace(req1, "").replace(req2, "")
            low = cleaned.lower()
            for w in banned_whole:
                self.assertIsNone(re.search(rf"\b{re.escape(w)}\b", low), f"Banned word '{w}' in {label}")
            for p in banned_prefixes:
                self.assertNotIn(p, low, f"Banned prefix '{p}' in {label}")

        for route in ("/dashboard", "/analyze", "/results", "/duplicates", "/conflicts", "/rewrites", "/traceability", "/reports", "/reports/preview"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)
            _check_clean(resp.get_data(as_text=True), route)

        docx_resp = self.client.get("/reports/docx")
        self.assertEqual(docx_resp.status_code, 200)
        doc = Document(BytesIO(docx_resp.data))
        doc_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
            c.text for t in doc.tables for row in t.rows for c in row.cells
        )
        self.assertIn("Requirements Quality Report", doc_text)
        self.assertIn("Overall score", doc_text)
        _check_clean(doc_text, "/reports/docx")

    def test_version_hash_matches_disk(self):
        from app import compute_code_hash
        resp = self.client.get("/version")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        disk_hash, count = compute_code_hash()
        self.assertEqual(data["hash"], disk_hash)
        self.assertEqual(data["files_hashed"], count)
        self.assertTrue(bool(data["started_at"]))

    def test_launcher_reqverify_bat_and_production_browser_open(self):
        import json
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import run_production

        bat = Path("ReqVerify.bat")
        self.assertTrue(bat.is_file())
        bat_txt = bat.read_text(encoding="utf-8")
        self.assertIn("run_production.py", bat_txt)

        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps({"core_ready": True}).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        with (
            patch("run_production.urllib.request.urlopen", return_value=fake_resp),
            patch("run_production._find_app_browser", return_value=r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            patch("run_production.subprocess.Popen") as m_popen,
        ):
            run_production._poll_health_and_open("127.0.0.1", 5000, timeout_seconds=5.0)
            m_popen.assert_called_once_with([
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                "--app=http://127.0.0.1:5000/login",
            ])

    def test_duplicate_threshold_config_matches_ui(self):
        from config import DUPLICATE_SIMILARITY_DEFAULT, SEMANTIC_THRESHOLD
        self.assertEqual(DUPLICATE_SIMILARITY_DEFAULT, 0.78)
        self.assertEqual(SEMANTIC_THRESHOLD, 0.78)
        self.login()
        self.client.post(
            "/analyze",
            data={
                "requirements": (
                    "The system shall respond within 2 seconds.\n"
                    "The system shall respond within 5 seconds."
                )
            },
        )
        resp = self.client.get("/duplicates")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Same meaning (", resp.data)
        self.assertNotIn(b"3. Different limits", resp.data)
        self.assertNotIn(b"Similar topic", resp.data)
        self.assertNotIn(b"check manually", resp.data.lower())

    def test_check_labels_and_evaluation_honesty(self):
        import json
        from scripts.check_labels import inspect_labeled_file
        req_info = inspect_labeled_file("evaluation/unverified/requirements_labeled_unverified.csv", "requirements", 100)
        pair_info = inspect_labeled_file("evaluation/unverified/pairs_labeled_unverified.csv", "pairs", 50)
        self.assertEqual(req_info["total_rows"], 60)
        self.assertFalse(req_info["meets_minimum"])
        self.assertEqual(pair_info["total_rows"], 20)
        self.assertFalse(pair_info["meets_minimum"])

        out = run_full_evaluation()
        serialized = json.dumps(out).lower()
        self.assertIn("illustrative only", serialized)
        self.assertNotIn("accuracy", serialized)
        self.assertNotIn("validated", serialized)

    def test_compound_splitting_and_traceability_labels(self):
        from pathlib import Path
        from compound_splitter import split_compound_requirement

        a = split_compound_requirement("The system shall validate the user input and save the record to the database.")
        self.assertTrue(a.was_split)
        self.assertEqual(
            list(a.parts),
            [
                "The system shall validate the user input.",
                "The system shall save the record to the database.",
            ],
        )

        b = split_compound_requirement("The system shall support CSV and PDF export.")
        self.assertFalse(b.was_split)

        c = split_compound_requirement("Users can filter and sort results.")
        self.assertFalse(c.was_split)

        demo_path = Path("docs/demo_requirements.txt")
        self.assertTrue(demo_path.exists())
        demo_lines = [ln.strip() for ln in demo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(demo_lines), 7)

        res = analyze_requirements([
            "The system shall validate the user input and save the record to the database.",
        ], run_semantic=False, enable_nli=False)
        self.assertEqual(len(res["split_parents"]), 1)
        self.assertEqual(res["split_parents"][0]["id"], "REQ-001")
        self.assertEqual(res["split_parents"][0]["parts"], ["REQ-001a", "REQ-001b"])
        self.assertEqual([r["id"] for r in res["requirements"]], ["REQ-001a", "REQ-001b"])
        for req_rec in res["requirements"]:
            self.assertFalse(any(i.get("rule_id") == "ATO-01" for i in req_rec["issues"]))

        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "\n".join(demo_lines)},
        )
        with self.client.session_transaction() as sess:
            proj_id = sess.get("project_id")
        metrics = compute_traceability_metrics(proj_id)
        rows_by_id = {row["req_id"]: row for row in metrics["matrix_rows"]}
        self.assertIn("REQ-001a", rows_by_id)
        self.assertIn("REQ-001b", rows_by_id)
        self.assertIn("REQ-002", rows_by_id)

    def test_traceability_scale_filters_map_and_banned_words(self):
        from traceability_service import build_nxn_matrix, create_trace_link

        # 1. N-by-N matrix for n=12 and n=60 (HTML table) vs n=61 (canvas)
        ids_12 = [f"REQ-{i:03d}" for i in range(1, 13)]
        nxn_12 = build_nxn_matrix(
            ids_12,
            [
                {"source_id": "REQ-002", "target_id": "REQ-001", "type": "mandatory", "evidence": "after"},
                {"source_id": "REQ-003", "target_id": "REQ-002", "type": "data", "evidence": "consumes"},
            ],
            [
                {"source_id": "REQ-003", "target_id": "REQ-001", "path": "REQ-003 → REQ-002 → REQ-001"},
            ],
        )
        self.assertEqual(nxn_12["n"], 12)
        self.assertEqual(len(nxn_12["rows"]), 12)
        self.assertFalse(nxn_12["use_canvas"])
        self.assertEqual(nxn_12["rows"][0]["cells"][0][0], "DIAG")
        self.assertEqual(nxn_12["rows"][1]["cells"][0][0], "1")
        self.assertEqual(nxn_12["rows"][2]["cells"][1][0], "1")
        self.assertEqual(nxn_12["rows"][2]["cells"][0][0], "0")

        nxn_60 = build_nxn_matrix([f"REQ-{i:03d}" for i in range(1, 61)], [], [])
        self.assertEqual(nxn_60["n"], 60)
        self.assertFalse(nxn_60["use_canvas"])

        nxn_61 = build_nxn_matrix([f"REQ-{i:03d}" for i in range(1, 62)], [], [])
        self.assertEqual(nxn_61["n"], 61)
        self.assertTrue(nxn_61["use_canvas"])

        # 2. Filters, search, pagination, coverage notice, and banned-words check on /traceability
        self.login()
        self.client.post(
            "/analyze",
            data={
                "requirements": (
                    "The system shall respond within 2 seconds.\n"
                    "The system shall respond within 0 seconds.\n"
                    "The system shall respond within 2 seconds.\n"
                    "The system shall allow users to upload files.\n"
                    "Users shall be able to upload files to the system.\n"
                    "The system shall retain logs for 30 days.\n"
                    "The system shall retain logs for 90 days."
                )
            },
        )
        with self.client.session_transaction() as sess:
            proj_id = sess.get("project_id")

        # Add a semantic link and a different-limits link so all 4 relationship types exist
        create_trace_link(
            proj_id,
            "REQ-004",
            "REQ-005",
            "duplicate_of",
            description="Both requirements express the same meaning.",
            status="proposed",
        )
        create_trace_link(
            proj_id,
            "REQ-006",
            "REQ-007",
            "related_limits",
            description="Different numeric limits.",
            status="proposed",
        )

        # Filter tests for dependency-based traceability
        m_all = compute_traceability_metrics(proj_id, link_type_filter="all")
        self.assertEqual(len(m_all["matrix_rows"]), 7)
        self.assertEqual(m_all["nxn_matrix"]["n"], 7)

        m_search = compute_traceability_metrics(proj_id, search_query="retain logs")
        self.assertEqual({r["req_id"] for r in m_search["matrix_rows"]}, {"REQ-006", "REQ-007"})

        # Check rendered HTML for banned words
        resp = self.client.get("/traceability")
        self.assertEqual(resp.status_code, 200)
        html_text = resp.data.decode("utf-8")
        self.assertIn("Dependency matrix (7", html_text)
        self.assertNotIn("Relationship map", html_text)
        self.assertNotIn("Show map", html_text)
        banned = [
            "check manually", "Possible duplicate", "Contradicts",
            "Same behavior with different limits", "proposed", "confirmed",
            "rejected", "Not applicable", "accept", "reject",
            "Internal Server Error",
        ]
        for word in banned:
            self.assertNotIn(word.lower(), html_text.lower(), f"Banned word found on /traceability: {word}")

    def test_twelve_sentence_regression_part_3(self):
        twelve_lines = "\n".join([
            "The system shall display the dashboard within 2 seconds.",
            "The system shall display the dashboard within 2 seconds.",
            "Students shall be able to submit their assignments through the system.",
            "Students can upload their assignments to the system.",
            "The system shall respond within 2 seconds.",
            "The system shall respond within 0 seconds.",
            "The system shall send email notifications within 5 seconds.",
            "The system shall send email notifications within 10 seconds.",
            "The system shall validate the user input and save the record to the database.",
            "The system shall allow administrators to delete user accounts.",
            "The system shall prevent students from deleting their submitted assignments.",
            "The system shall encrypt all stored passwords.",
        ])
        self.login()
        post_resp = self.client.post("/analyze", data={"requirements": twelve_lines}, follow_redirects=True)
        self.assertEqual(post_resp.status_code, 200)

        tr_resp = self.client.get("/traceability")
        self.assertEqual(tr_resp.status_code, 200)
        html_text = tr_resp.data.decode("utf-8")
        self.assertNotIn("Internal Server Error", html_text)

        with self.client.session_transaction() as sess:
            proj_id = sess.get("project_id")
        metrics = compute_traceability_metrics(proj_id)
        rows = {r["req_id"]: r for r in metrics["matrix_rows"]}

        self.assertIn("REQ-009a", rows)
        self.assertIn("REQ-009b", rows)
        self.assertIn("REQ-012", rows)

    def test_traceability_no_analysis_yet(self):
        from database import Project, SessionLocal, User, get_or_create_default_project
        from werkzeug.security import generate_password_hash
        db = SessionLocal()
        try:
            if not db.query(User).filter_by(username="empty_proj_user").first():
                u = User(username="empty_proj_user", password_hash=generate_password_hash("EmptyPass@123"))
                db.add(u)
                db.commit()
        finally:
            db.close()
        self.login("empty_proj_user", "EmptyPass@123")
        resp = self.client.get("/traceability")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analyze requirements first.", resp.data)

    def test_traceability_requirement_without_source_line(self):
        from database import Analysis, Requirement, SessionLocal, User, get_or_create_default_project
        from werkzeug.security import generate_password_hash
        db = SessionLocal()
        try:
            u = db.query(User).filter_by(username="nosrc_user").first()
            if not u:
                u = User(username="nosrc_user", password_hash=generate_password_hash("NoSrc@123"))
                db.add(u)
                db.commit()
                db.refresh(u)
            proj = get_or_create_default_project(db, u.id)
            analysis = Analysis(project_id=proj.id)
            db.add(analysis)
            db.flush()
            db.add(Requirement(
                analysis_id=analysis.id,
                project_id=proj.id,
                req_id="REQ-001",
                text="The system shall log all events.",
                normalized_text="the system shall log all events.",
                category="Audit",
                source_file=None,
                source_line=None,
            ))
            db.commit()
        finally:
            db.close()
        self.login("nosrc_user", "NoSrc@123")
        resp = self.client.get("/traceability")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"REQ-001", resp.data)

    def test_different_limits_object_matching_part_1(self):
        from conflict_detector import detailed_conflict_detection_with_meta
        from nlp_preprocessing import preprocess_requirements_batch

        # 1. Same subject, verb, object NP, and unit -> different-limits link
        reqs_same_obj = [
            "The system shall send email notifications within 5 seconds.",
            "The system shall send email notifications within 10 seconds.",
        ]
        cnfs_1, meta_1 = detailed_conflict_detection_with_meta(
            reqs_same_obj, parsed_reqs=preprocess_requirements_batch(reqs_same_obj), enable_nli=False
        )
        self.assertEqual(len(cnfs_1), 0)
        self.assertEqual(len(meta_1["related_different_limits"]), 1)

        # 2. Different object NP -> NO different-limits link
        reqs_diff_obj = [
            "The system shall display the dashboard within 2 seconds.",
            "The system shall display the report within 3 seconds.",
        ]
        cnfs_2, meta_2 = detailed_conflict_detection_with_meta(
            reqs_diff_obj, parsed_reqs=preprocess_requirements_batch(reqs_diff_obj), enable_nli=False
        )
        self.assertEqual(len(cnfs_2), 0)
        self.assertEqual(len(meta_2["related_different_limits"]), 0)

        # 3. 0 seconds limit -> conflict, NOT different-limits link
        reqs_zero = [
            "The system shall respond within 2 seconds.",
            "The system shall respond within 0 seconds.",
        ]
        cnfs_3, meta_3 = detailed_conflict_detection_with_meta(
            reqs_zero, parsed_reqs=preprocess_requirements_batch(reqs_zero), enable_nli=False
        )
        self.assertEqual(len(cnfs_3), 1)
        self.assertEqual(len(meta_3["related_different_limits"]), 0)

    def test_dependency_rules_closure_cycles_and_shared_word_part_5(self):
        from dependency_detector import detect_dependencies_from_texts

        # 1. Direct dependency from an "after" clause
        res_after = detect_dependencies_from_texts([
            "The system shall submit a request.",
            "The system shall send a notice after a request is submitted.",
        ])
        self.assertTrue(
            any(d["source_id"] == "REQ-002" and d["target_id"] == "REQ-001" and d["rule_id"] == "R2"
                for d in res_after["direct_dependencies"])
        )

        # 2. Dependency from produced and consumed object
        res_data = detect_dependencies_from_texts([
            "The system shall generate a summary report.",
            "The system shall display the summary report.",
        ])
        self.assertTrue(
            any(d["source_id"] == "REQ-002" and d["target_id"] == "REQ-001" and d["rule_id"] == "R3"
                for d in res_data["direct_dependencies"])
        )

        # 3. Two-way circular dependency
        res_cyc = detect_dependencies_from_texts([
            "The system shall approve a request after a review is completed.",
            "The system shall complete a review after a request is approved.",
        ])
        self.assertTrue(len(res_cyc["cycles"]) >= 1)
        self.assertIn("Neither can be built first.", res_cyc["cycles"][0]["message"])

        # 4. Shared word alone -> NO dependency
        res_shared = detect_dependencies_from_texts([
            "The system shall display clinic hours on the portal.",
            "The system shall encrypt stored logs on the portal.",
        ])
        self.assertEqual(res_shared["direct_dependencies"], [])

        # 5. Transitive closure with path
        res_trans = detect_dependencies_from_texts([
            "The system shall create a draft.",
            "The system shall review the draft after a draft is created.",
            "The system shall publish a notice after a draft is reviewed.",
        ])
        self.assertTrue(
            any(t["source_id"] == "REQ-003" and t["target_id"] == "REQ-001" and "REQ-003 → REQ-002 → REQ-001" in t["path"]
                for t in res_trans["transitive_dependencies"])
        )

    def test_duplicate_removal_restore_and_side_by_side_review_part_1_2(self):
        self.login()
        reqs = "\n".join([
            "The system shall display the dashboard within 2 seconds.",
            "The system shall display the dashboard within 2 seconds.",
            "The system shall load reports quickly.",
        ])
        self.client.post("/analyze", data={"requirements": reqs}, follow_redirects=True)

        # Remove REQ-002 (keep REQ-001)
        rem_resp = self.client.post(
            "/duplicates/remove",
            data={"remove_req_id": "REQ-002", "kept_req_id": "REQ-001"},
            follow_redirects=True,
        )
        self.assertEqual(rem_resp.status_code, 200)
        self.assertIn(b"Removed as duplicates (1)", rem_resp.data)

        # Review page excludes REQ-002 and shows plain-language card sections
        rev_resp = self.client.get("/review")
        self.assertEqual(rev_resp.status_code, 200)
        rev_html = rev_resp.data.decode("utf-8")
        self.assertIn("Requirements analysed: <strong>2</strong>", rev_html)
        self.assertNotIn("REQ-002", rev_html)
        self.assertIn("Words in the requirement:", rev_html)
        self.assertIn("Suggested fix", rev_html)

        # Re-analysis keeps removal keyed by normalized text
        self.client.post("/analyze", data={"requirements": reqs}, follow_redirects=True)
        rev_resp2 = self.client.get("/review")
        self.assertIn("Requirements analysed: <strong>2</strong>", rev_resp2.data.decode("utf-8"))

        # Restore REQ-002
        rest_resp = self.client.post(
            "/duplicates/restore",
            data={"req_id": "REQ-002"},
            follow_redirects=True,
        )
        self.assertEqual(rest_resp.status_code, 200)
        self.assertIn(b"Removed as duplicates (0)", rest_resp.data)

    def test_unit_exclusion_passive_participle_permission_actor_and_zero_days(self):
        from conflict_detector import detailed_conflict_detection_with_meta
        from dependency_detector import detect_dependencies
        from nlp_preprocessing import preprocess_requirements_batch
        from quality_scorer import score_breakdown
        from requirement_validator import validate_requirement_detailed
        from app import highlight_evidence_filter

        # 1. Zero days target gets TST-01 finding & deduction, and conflicts with store 30 days
        issues_0d = validate_requirement_detailed("The system shall delete uploaded files after 0 days.")
        self.assertTrue(any(i["issue_type"] == "Zero Target" and "0 days" in i["evidence"] for i in issues_0d))
        sc_0d = score_breakdown(["The system shall delete uploaded files after 0 days."])
        self.assertLess(sc_0d["final_score"], 100.0)

        # 2. Allow vs prevent with different actors is NOT a conflict; same actor IS a conflict
        diff_actor = [
            "The system shall allow instructors to approve student leave requests.",
            "The system shall prevent students from approving their own leave requests.",
            "The system shall notify the student when the leave request is approved.",
        ]
        cnfs_diff, _ = detailed_conflict_detection_with_meta(
            diff_actor, parsed_reqs=preprocess_requirements_batch(diff_actor), enable_nli=False
        )
        self.assertEqual(len(cnfs_diff), 0)

        same_actor = [
            "The system shall allow instructors to approve student leave requests.",
            "The system shall prevent instructors from approving student leave requests.",
        ]
        cnfs_same, _ = detailed_conflict_detection_with_meta(
            same_actor, parsed_reqs=preprocess_requirements_batch(same_actor), enable_nli=False
        )
        self.assertEqual(len(cnfs_same), 1)
        self.assertEqual(cnfs_same[0].category, "permissions")

        # 3. Units excluded & passive participle excluded from dependency production
        reqs_dep = [
            "The system shall display the dashboard quickly.",
            "The system shall send email notifications within 5 seconds.",
            "The system shall store uploaded files for 30 days.",
            "The system shall delete uploaded files after 0 days.",
            "The system shall encrypt all passwords stored in the database.",
        ]
        ids_dep = [f"REQ-{i+1:03d}" for i in range(len(reqs_dep))]
        dep_res = detect_dependencies(ids_dep, preprocess_requirements_batch(reqs_dep))
        edges = {(d["source_id"], d["target_id"]) for d in dep_res["direct_dependencies"]}
        self.assertIn(("REQ-004", "REQ-003"), edges)
        self.assertNotIn(("REQ-001", "REQ-002"), edges)
        self.assertNotIn(("REQ-005", "REQ-003"), edges)

        # 4. Highlighting never bolds ordinary 'allow', only unclear words like 'quickly'
        hl_allow = str(highlight_evidence_filter(diff_actor[0], validate_requirement_detailed(diff_actor[0])))
        self.assertNotIn(">allow<", hl_allow.lower())
        hl_quick = str(highlight_evidence_filter(reqs_dep[0], validate_requirement_detailed(reqs_dep[0])))
        self.assertIn('<strong class="hl-term">quickly</strong>', hl_quick)


if __name__ == "__main__":
    unittest.main()
