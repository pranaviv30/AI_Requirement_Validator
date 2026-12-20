import os
import re
import secrets
import unittest
from io import BytesIO
from pathlib import Path

os.environ.setdefault("REQVERIFY_ADMIN_USER", "test_admin")
os.environ.setdefault("REQVERIFY_ADMIN_PASSWORD", f"Tst!{secrets.token_hex(6)}9")
os.environ.setdefault("FLASK_SECRET_KEY", secrets.token_hex(16))

from docx import Document

from analysis_service import analyze_requirements
from app import app
from config import DEVELOPMENT_PASSWORD, DEVELOPMENT_USERNAME
from conflict_detector import detailed_conflict_detection_with_meta
from database import init_db
from dependency_detector import detect_dependencies_from_texts
from duplicate_detector import classify_duplicate_groups
from improvement_generator import build_placeholder_fix
from nlp_loader import _set_model_state
from nlp_preprocessing import preprocess_requirements_batch
from requirement_validator import validate_requirement_detailed


BANNED_TERMS = [
    "rule-based",
    "lemma",
    "cosine",
    "nli",
    "embedding",
    "pipeline",
    "engine",
    "detector",
    "amb-01",
    "tst-01",
    "com-01",
    "ato-01",
    "tbd-01",
    "not applicable",
]


class TestReleaseReadiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        _set_model_state(True, "Ready")
        self.client = app.test_client()

    def _login(self):
        from auth_service import register_user
        user = f"rel_admin_{secrets.token_hex(4)}"
        pw = f"Tst!{secrets.token_hex(6)}9"
        register_user(user, pw)
        page = self.client.get("/login")
        match = re.search(rb'name="csrf_token" value="([^"]+)"', page.data)
        token = match.group(1).decode() if match else ""
        return self.client.post(
            "/login",
            data={"username": user, "password": pw, "csrf_token": token},
            follow_redirects=True,
        )

    def test_part1a_allow_x_to_verb_three_domains(self):
        sentences = [
            "The system shall allow an administrator to create an exam.",
            "The system shall allow a doctor to schedule an appointment.",
            "The system shall allow a librarian to catalog a book.",
        ]
        for s in sentences:
            issues = validate_requirement_detailed(s)
            types = {i["issue_type"] for i in issues}
            self.assertNotIn("Missing Object", types, s)
            self.assertNotIn("Multiple Actions", types, s)

    def test_part1b_duplicates_reject_different_actions_and_objects(self):
        pairs = [
            [
                "The system shall allow an administrator to create an exam.",
                "The system shall allow an administrator to delete an exam.",
            ],
            [
                "The system shall allow a teacher to publish an exam after it is created.",
                "The system shall allow a logged-in student to take a published exam.",
            ],
        ]
        for p in pairs:
            groups = classify_duplicate_groups(p, threshold=0.5)
            self.assertEqual(groups["same_requirement"], [])
            self.assertEqual(groups["same_meaning"], [])

    def test_part1c_different_limits_require_same_actor_action_object(self):
        same_obj = [
            "The system shall send email notifications within 5 seconds.",
            "The system shall send email notifications within 10 seconds.",
        ]
        _, meta_same = detailed_conflict_detection_with_meta(
            same_obj, parsed_reqs=preprocess_requirements_batch(same_obj), enable_nli=False
        )
        self.assertEqual(len(meta_same["related_different_limits"]), 1)

        diff_obj = [
            "The system shall display the dashboard within 2 seconds.",
            "The system shall display the report within 3 seconds.",
        ]
        _, meta_diff = detailed_conflict_detection_with_meta(
            diff_obj, parsed_reqs=preprocess_requirements_batch(diff_obj), enable_nli=False
        )
        self.assertEqual(len(meta_diff["related_different_limits"]), 0)

    def test_part1d_rewrites_keep_actor_action_and_grammar(self):
        cases = [
            ("The system must be fast.", [{"issue_type": "Ambiguity", "evidence": "fast"}]),
            ("The system shall store records.", [{"issue_type": "Incomplete Acceptance Criteria"}]),
            ("The system shall delete files after 0 days.", [{"issue_type": "Zero Target", "evidence": "0 days"}]),
        ]
        for orig, issues in cases:
            fixed = build_placeholder_fix(orig, issues)
            self.assertTrue(fixed.endswith("."), fixed)
            self.assertIn("system", fixed.lower())
            self.assertIn("[", fixed)
            self.assertIn("]", fixed)

    def test_part1e_zero_targets_all_units(self):
        for unit in ("seconds", "days", "minutes"):
            s = f"The system shall process items within 0 {unit}."
            issues = validate_requirement_detailed(s)
            self.assertTrue(any(i["issue_type"] == "Zero Target" for i in issues), s)

    def test_demo_sets_correctness(self):
        exam_lines = Path("demo/exam_20.txt").read_text(encoding="utf-8").splitlines()
        res_exam = analyze_requirements(exam_lines, run_semantic=False, enable_nli=False)
        self.assertEqual(res_exam["exact_duplicates"], [])
        self.assertEqual(res_exam["conflicts"], [])
        deps = detect_dependencies_from_texts(exam_lines)
        self.assertTrue(
            any(d["source_id"] == "REQ-002" and d["target_id"] == "REQ-001" for d in deps["direct_dependencies"]),
            "Expected REQ-002 -> REQ-001 in exam_20",
        )

        mixed_lines = Path("demo/mixed_12.txt").read_text(encoding="utf-8").splitlines()
        res_mixed = analyze_requirements(mixed_lines, run_semantic=False, enable_nli=False)
        self.assertEqual(len(res_mixed["conflicts"]), 1)

        shop_lines = Path("demo/shopping_8.txt").read_text(encoding="utf-8").splitlines()
        res_shop = analyze_requirements(shop_lines, run_semantic=False, enable_nli=False)
        self.assertEqual(res_shop["exact_duplicates"], [])
        self.assertEqual(res_shop["conflicts"], [])

    @unittest.skipIf(os.environ.get("REQVERIFY_CI") == "1", "Requires local model files")
    def test_demo_exam20_semantic_duplicates_empty(self):
        exam_lines = Path("demo/exam_20.txt").read_text(encoding="utf-8").splitlines()
        groups = classify_duplicate_groups(exam_lines, threshold=0.78)
        self.assertEqual(groups["same_requirement"], [])
        self.assertEqual(groups["same_meaning"], [])

    def test_part6_sentence_generator_all_types_and_direction(self):
        from traceability_service import _plain_dependency_sentence

        cases = [
            {"source_id": "REQ-002", "target_id": "REQ-001", "type": "mandatory", "evidence_source": "registered user"},
            {"source_id": "REQ-007", "target_id": "REQ-005", "type": "data", "evidence_source": "submitted answers"},
            {"source_id": "REQ-008", "target_id": "REQ-007", "type": "functional"},
            {"source_id": "REQ-013", "target_id": "REQ-014", "type": "technical", "evidence_source": "API"},
            {"source_id": "REQ-010", "target_id": "REQ-007", "type": "optional"},
        ]
        for dep in cases:
            sent = _plain_dependency_sentence(dep)
            src, tgt = dep["source_id"], dep["target_id"]
            self.assertTrue(sent.startswith(src), sent)
            self.assertLess(sent.index(src), sent.index(tgt), sent)
            for repeated in ("(must come first)", "(uses data from it)", "(uses the result of it)", "(relies on a component of it)", "(optional)"):
                self.assertNotIn(repeated, sent)

    def test_no_false_r6_optional_from_standalone_may(self):
        from dependency_detector import detect_dependencies_from_texts

        reqs = [
            "The system shall generate a monthly summary report.",
            "Users may export the attendance list as CSV.",
        ]
        res = detect_dependencies_from_texts(reqs)
        opt_deps = [d for d in res["direct_dependencies"] if d.get("type") == "optional"]
        self.assertEqual(opt_deps, [], f"Unexpected optional deps from standalone 'may': {opt_deps}")

    def test_part4_ocr_handles_missing_tesseract_and_corrupted_file(self):
        from PIL import Image
        from document_reader import extract_text_from_scan

        buf = BytesIO()
        Image.new("RGB", (120, 40), color="white").save(buf, format="PNG")
        valid_png = buf.getvalue()
        try:
            extract_text_from_scan("scan_page.png", valid_png)
        except RuntimeError as exc:
            self.assertIn("Text reading is not set up on this computer.", str(exc))

        with self.assertRaisesRegex(ValueError, "broken_scan.png"):
            extract_text_from_scan("broken_scan.png", b"NOT_A_PNG")

    def test_pages_light_and_dark_and_docx_clean(self):
        self._login()
        exam_text = Path("demo/exam_20.txt").read_text(encoding="utf-8")
        self.client.post("/analyze", data={"requirements": exam_text})

        routes = (
            "/",
            "/dashboard",
            "/analyze",
            "/results",
            "/duplicates",
            "/conflicts",
            "/rewrites",
            "/traceability",
            "/reports",
            "/reports/preview",
            "/health",
        )
        for theme in ("light", "dark"):
            self.client.set_cookie("reqverify_theme", theme)
            for route in routes:
                resp = self.client.get(route, follow_redirects=True)
                self.assertEqual(resp.status_code, 200, f"{route} ({theme})")
                if route == "/health":
                    continue
                html = resp.get_data(as_text=True).lower()
                for term in BANNED_TERMS:
                    self.assertNotRegex(html, rf"\b{re.escape(term)}\b", f"Banned '{term}' on {route}")

        # Pagination and filter pills check: 20 requirements -> 10 on page 1, clean integer counts
        p1 = self.client.get("/results?page=1").get_data(as_text=True)
        p2 = self.client.get("/results?page=2").get_data(as_text=True)
        self.assertIn("Page 1 of 2", p1)
        self.assertIn("Evidence:", p1 + p2)
        self.assertNotIn("built-in method clear", p1)
        self.assertRegex(p1, r"All \(\d+\)")
        self.assertRegex(p1, r"Critical / Major Revisions \(\d+\)")
        self.assertRegex(p1, r"Minor Improvements \(\d+\)")
        self.assertRegex(p1, r"Compliant / Clear \(\d+\)")
        for st in ("all", "critical", "minor", "clear"):
            self.assertEqual(self.client.get(f"/results?status={st}").status_code, 200)

        docx_resp = self.client.get("/reports/docx")
        self.assertEqual(docx_resp.status_code, 200)
        doc = Document(BytesIO(docx_resp.data))
        doc_text = (
            "\n".join(p.text for p in doc.paragraphs)
            + "\n"
            + "\n".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
        ).lower()
        for term in BANNED_TERMS:
            self.assertNotRegex(doc_text, rf"\b{re.escape(term)}\b", f"Banned '{term}' in DOCX")
        self.assertNotIn("pasted text", doc_text)
        self.assertIn("i. executive summary", doc_text)
        self.assertIn("ii. requirement review table", doc_text)
        self.assertIn("iii. duplicates and contradictions", doc_text)
        self.assertIn("iv. dependencies and traceability", doc_text)

    def test_four_detection_bug_fixes(self):
        from config import DUPLICATE_SIMILARITY_DEFAULT
        from dependency_detector import detect_dependencies_from_texts
        from requirement_validator import validate_requirement_detailed

        self.assertLessEqual(DUPLICATE_SIMILARITY_DEFAULT, 0.70)

        # 1. Paraphrased login/authenticate pair caught as semantic duplicate
        if os.environ.get("REQVERIFY_CI") != "1":
            groups = classify_duplicate_groups([
                "The system shall authenticate users before granting access to the dashboard.",
                "Users must log in with valid credentials to enter the application.",
            ])
            self.assertEqual(len(groups["same_meaning"]), 1, groups)

        # 2. Word Limit (ATO-02) always recorded alongside Multiple Actions (ATO-01)
        long_multi = (
            "The system shall validate every uploaded student submission file and immediately "
            "store the complete verification record inside the primary institutional database "
            "while sending a confirmation email notification to the assigned instructor."
        )
        issues_long = validate_requirement_detailed(long_multi)
        rule_ids = {i["rule_id"] for i in issues_long}
        self.assertIn("ATO-02", rule_ids)
        self.assertIn("ATO-01", rule_ids)

        # 3. Phrasal verb "log in" not flagged as Missing Object (COM-03)
        issues_login = validate_requirement_detailed(
            "Users must log in with valid credentials to enter the application."
        )
        self.assertFalse(
            any(i["rule_id"] == "COM-03" for i in issues_login),
            f"Unexpected COM-03 on 'log in': {issues_login}",
        )

        # 4. Generic noun "report" with disjoint modifiers does not create false R3 data dep
        deps_disjoint = detect_dependencies_from_texts([
            "The system shall generate a summary report.",
            "The system shall export financial analytics reports.",
        ])
        self.assertEqual(deps_disjoint["direct_dependencies"], [])

        deps_same = detect_dependencies_from_texts([
            "The system shall generate a summary report.",
            "The system shall display the summary report.",
        ])
        self.assertTrue(
            any(d["source_id"] == "REQ-002" and d["target_id"] == "REQ-001" and d["type"] == "data" for d in deps_same["direct_dependencies"]),
            deps_same["direct_dependencies"],
        )


if __name__ == "__main__":
    unittest.main()
