import os
import re
import secrets
import unittest
from html import unescape
from io import BytesIO
from unittest.mock import patch

os.environ.setdefault("REQVERIFY_ADMIN_USER", "test_admin")
os.environ.setdefault("REQVERIFY_ADMIN_PASSWORD", f"Tst!{secrets.token_hex(6)}9")
os.environ.setdefault("FLASK_SECRET_KEY", secrets.token_hex(16))

from app import app
from config import DEVELOPMENT_PASSWORD, DEVELOPMENT_USERNAME
from nlp_loader import _set_model_state
from report_generator import report_docx


class TestFlaskApplication(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        _set_model_state(True, "Models ready")
        self.client = app.test_client()

    def _csrf(self):
        page = self.client.get("/login")
        return re.search(rb'name="csrf_token" value="([^"]+)"', page.data).group(1).decode()

    def login(self):
        return self.client.post(
            "/login",
            data={
                "username": DEVELOPMENT_USERNAME,
                "password": DEVELOPMENT_PASSWORD,
                "csrf_token": self._csrf(),
            },
            follow_redirects=True,
        )

    def test_login_and_dashboard(self):
        response = self.login()
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No analysis yet", response.data)

    def test_login_form_is_visible_even_with_stale_session(self):
        with self.client.session_transaction() as session:
            session["user"] = DEVELOPMENT_USERNAME
        response = self.client.get("/login")
        self.assertIn(b'name="username"', response.data)
        self.assertIn(b'name="password"', response.data)
        self.assertIn(b"Sign in", response.data)
        self.assertNotIn(b"Dashboard", response.data)
        self.assertNotIn(b"user-pill", response.data)

    def test_analysis_uses_backend_results(self):
        self.login()
        response = self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast.\nAdmin can create a user."},
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Needs minor fixes", response.data)
        self.assertIn(b"has no measurable meaning", response.data)
        self.assertIn(b"REQ-002", response.data)

    def test_reports_page_only_offers_word_report(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )
        response = self.client.get("/reports")
        self.assertIn(b"Download Word report", response.data)
        self.assertNotIn(b"JSON report", response.data)
        self.assertNotIn(b"CSV report", response.data)

    def test_protected_route_redirects(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])

    def test_duplicates_show_exact_matches_independently(self):
        self.login()
        self.client.post(
            "/analyze",
            data={
                "requirements": (
                    "Student can view attendance.\n"
                    "  student CAN view attendance.  \n"
                    "Student cannot view attendance."
                )
            },
        )
        response = self.client.get("/duplicates")
        self.assertIn(b"Same meaning (1)", response.data)
        self.assertIn(
            b"These two requirements say the same thing.",
            response.data,
        )
        self.assertNotIn(b"REQ-003", response.data)

    def test_duplicate_review_requires_analysis_and_distinguishes_empty_result(self):
        self.login()
        response = self.client.get("/duplicates")
        self.assertIn(b"Analyze requirements first.", response.data)

        self.client.post("/analyze", data={"requirements": "Student can view attendance."})
        response = self.client.get("/duplicates")
        self.assertIn(b"No duplicate requirements were found.", response.data)

    def test_duplicate_review_rejects_invalid_threshold(self):
        self.login()
        self.client.post("/analyze", data={"requirements": "Student can view attendance."})
        response = self.client.post(
            "/duplicates",
            data={"threshold": "1.5"},
            follow_redirects=True,
        )
        self.assertIn(b"Similarity threshold must be between 0 and 1.", response.data)

    def test_semantic_candidates_are_rendered_with_decision_and_score(self):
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
        with patch("app.add_semantic_duplicates") as add_duplicates:
            def set_match(analysis, requirements, threshold):
                analysis["semantic_duplicates"] = [{
                    "first_id": 1,
                    "second_id": 2,
                    "first_text": requirements[0],
                    "second_text": requirements[1],
                    "similarity": 0.943,
                    "decision": "Probably says the same thing as REQ-002.",
                    "reason": "Both express the same actor, action, target, and constraints.",
                }]
                analysis["duplicate_groups"] = {
                    "same_requirement": [],
                    "same_meaning": analysis["semantic_duplicates"],
                    "related_manual": [],
                }

            add_duplicates.side_effect = set_match
            response = self.client.post(
                "/duplicates",
                data={"threshold": "0.78"},
                follow_redirects=True,
            )
        self.assertIn(b"These two requirements say the same thing.", response.data)
        self.assertNotIn(b"0.943", response.data)

    def test_reanalysis_clears_previous_semantic_review(self):
        self.login()
        self.client.post("/analyze", data={"requirements": "First requirement."})
        with self.client.session_transaction() as session:
            first_aid = session.get("analysis_id")
        from database import DuplicatePair, SessionLocal
        db = SessionLocal()
        try:
            db.add(DuplicatePair(
                analysis_id=first_aid,
                first_req_id="REQ-001",
                second_req_id="REQ-002",
                first_text="First requirement.",
                second_text="Second requirement.",
                duplicate_type="semantic",
                similarity_score=0.9,
                decision="Probably says the same thing as REQ-002.",
                reason="test",
            ))
            db.commit()
        finally:
            db.close()
        self.client.post("/analyze", data={"requirements": "New requirement."})
        response = self.client.get("/duplicates")
        self.assertIn(b"No duplicate requirements were found.", response.data)
        self.assertNotIn(b"These two requirements say the same thing.", response.data)

    def test_wrong_password_uses_generic_message(self):
        response = self.client.post(
            "/login",
            data={
                "username": DEVELOPMENT_USERNAME,
                "password": "wrong-password",
                "csrf_token": self._csrf(),
            },
        )
        self.assertIn(b"Invalid username or password", response.data)
        self.assertNotIn(DEVELOPMENT_PASSWORD.encode(), response.data)

    def test_wrong_username_is_rejected(self):
        response = self.client.post(
            "/login",
            data={
                "username": "not-student",
                "password": DEVELOPMENT_PASSWORD,
                "csrf_token": self._csrf(),
            },
        )
        self.assertIn(b"Invalid username or password", response.data)
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_logout_clears_session(self):
        self.login()
        response = self.client.get("/logout", follow_redirects=True)
        self.assertIn(b"Sign in to your workspace", response.data)

    def test_login_works_after_application_restart(self):
        self.login()
        restarted_client = app.test_client()
        page = restarted_client.get("/login")
        token = re.search(
            rb'name="csrf_token" value="([^"]+)"', page.data
        ).group(1).decode()
        response = restarted_client.post(
            "/login",
            data={
                "username": DEVELOPMENT_USERNAME,
                "password": DEVELOPMENT_PASSWORD,
                "csrf_token": token,
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/dashboard", response.headers["Location"])

    def test_rewrites_route_renders_suggestion_and_not_placeholders(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        generated = [{
            "text": "The system must be [specified response time].",
            "kind": "Suggestion",
            "reason": "Selected from the detected issue.",
        }]
        with patch("app.generate_suggestions", return_value=generated) as generator:
            response = self.client.get("/rewrites")

        generator.assert_called_once()
        self.assertIn(
            generated[0]["text"],
            unescape(response.get_data(as_text=True)),
        )
        self.assertNotIn(b"Rule-based clarification", response.data)
        self.assertNotIn(b"Selected from the detected issue", response.data)
        self.assertNotIn(b"[Actor]", response.data)
        self.assertNotIn(b"[specified limit]", response.data)
        self.assertNotIn(b"[acceptance criterion]", response.data)

    def test_rewrites_route_uses_rule_template_without_loading_a_model(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        with patch(
            "nlp_loader.get_text_generator",
            create=True,
            side_effect=AssertionError("model loading must not be used"),
        ) as model_loader:
            response = self.client.get("/rewrites")

        model_loader.assert_not_called()
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"Rule-based clarification 1", response.data)
        self.assertIn(b"[the maximum time allowed, in seconds]", response.data)
        self.assertEqual(response.data.count(b"copy-button"), 1)

    def test_over_30_word_requirement_remains_flagged_in_rewrites_and_docx(self):
        text = (
            "The system shall display enrollment records and course schedules "
            "for registered students in every department during each academic "
            "term, preserving existing data, permissions, and report behavior "
            "for faculty, administrators, and students."
        )
        self.assertEqual(len(text.split()), 31)
        self.login()
        self.client.post("/analyze", data={"requirements": text})

        results_page = self.client.get("/results")
        self.assertIn(text.encode("utf-8"), results_page.data)
        self.assertIn(b"This requirement is long. Consider splitting it.", results_page.data)

        rewrite_page = self.client.get("/rewrites")
        self.assertIn(text.encode("utf-8"), rewrite_page.data)
        self.assertIn(b"This requirement is long. Consider splitting it.", rewrite_page.data)
        self.assertIn(b"30 words or fewer", rewrite_page.data)
        with self.client.session_transaction() as session:
            self.assertNotIn("analysis", session)
            analysis_id = session.get("analysis_id")
            self.assertIsNotNone(analysis_id)
        from database import SessionLocal, load_analysis_from_db
        db = SessionLocal()
        try:
            loaded = load_analysis_from_db(db, analysis_id)
        finally:
            db.close()
        record = loaded["requirements"][0]
        self.assertEqual(record["text"], text)
        self.assertIn(
            "Word Limit",
            {issue["issue_type"] for issue in record["issues"]},
        )
        self.assertIn(
            "Word Limit",
            {penalty["issue"] for penalty in loaded["score"]["penalties"]},
        )

        report = self.client.get("/reports/docx")
        from docx import Document

        document = Document(BytesIO(report.data))
        paragraphs = "\n".join(p.text for p in document.paragraphs)
        tables_txt = "\n".join(c.text for t in document.tables for row in t.rows for c in row.cells)
        combined = paragraphs + "\n" + tables_txt
        self.assertIn(text, combined)
        self.assertIn("This requirement is long. Consider splitting it.", combined)

    def test_rewrites_route_shows_generation_error_without_placeholders(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        with patch(
            "app.generate_suggestions",
            side_effect=RuntimeError("temporary suggestion failure"),
        ):
            response = self.client.get("/rewrites")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"temporary suggestion failure", response.data)
        self.assertNotIn(b"[specified limit]", response.data)

    def test_docx_download_is_real_word_document_with_required_labels(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        with patch(
            "report_generator.generate_suggestions",
            return_value=[
                {
                    "text": "The system must be [specified response time].",
                    "kind": "Suggestion",
                    "reason": "test",
                },
            ],
        ):
            response = self.client.get("/reports/docx")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.mimetype,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        self.assertTrue(
            response.headers["Content-Disposition"].endswith(
                'filename=requirements-report.docx'
            )
        )

        from docx import Document

        document = Document(BytesIO(response.data))
        paragraphs = "\n".join(paragraph.text for paragraph in document.paragraphs)
        tables_txt = "\n".join(c.text for t in document.tables for row in t.rows for c in row.cells)
        combined = paragraphs + "\n" + tables_txt
        for label in (
            "Requirements Quality Report",
            "Overall score",
            "2. Executive summary",
            "4. Summary table",
            "Suggested fix",
        ):
            self.assertIn(label, combined)
        self.assertIn(
            "The system must be [specified response time].",
            combined,
        )

    def test_docx_uses_rule_template_without_loading_a_model(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        with patch(
            "nlp_loader.get_text_generator",
            create=True,
            side_effect=AssertionError("model loading must not be used"),
        ) as model_loader:
            response = self.client.get("/reports/docx")

        model_loader.assert_not_called()
        self.assertEqual(response.status_code, 200)
        from docx import Document

        document = Document(BytesIO(response.data))
        combined = "\n".join(p.text for p in document.paragraphs) + "\n" + "\n".join(
            c.text for t in document.tables for row in t.rows for c in row.cells
        )
        self.assertIn("[the maximum time allowed, in seconds]", combined)

    def test_docx_retries_failed_rewrites_and_reuses_successful_suggestions(self):
        self.login()
        self.client.post(
            "/analyze",
            data={"requirements": "The system must be fast."},
        )

        with patch(
            "app.generate_suggestions",
            side_effect=RuntimeError("temporary model failure"),
        ):
            rewrite_page = self.client.get("/rewrites")
        self.assertEqual(rewrite_page.status_code, 200)
        self.assertNotIn(b"temporary model failure", rewrite_page.data)
        with self.client.session_transaction() as session:
            self.assertNotIn("REQ-001", session.get("rewrite_suggestions", {}))

        generated = [{
            "text": "The system shall respond within 2 seconds.",
            "kind": "Rule-based clarification",
            "reason": "test",
        }]
        with patch(
            "report_generator.generate_suggestions",
            return_value=generated,
        ) as successful_generator:
            successful_report = self.client.get("/reports/docx")
        successful_generator.assert_called_once()
        from docx import Document

        successful_document = Document(BytesIO(successful_report.data))
        successful_combined = "\n".join(
            p.text for p in successful_document.paragraphs
        ) + "\n" + "\n".join(
            c.text for t in successful_document.tables for row in t.rows for c in row.cells
        )
        self.assertIn(generated[0]["text"], successful_combined)

        with patch("report_generator.generate_suggestions", return_value=generated):
            cached_report = self.client.get("/reports/docx")
        self.assertEqual(cached_report.status_code, 200)
        cached_document = Document(BytesIO(cached_report.data))
        cached_combined = "\n".join(
            p.text for p in cached_document.paragraphs
        ) + "\n" + "\n".join(
            c.text for t in cached_document.tables for row in t.rows for c in row.cells
        )
        self.assertIn(generated[0]["text"], cached_combined)

    def test_navigation_does_not_expose_incomplete_evaluation_page(self):
        self.login()
        response = self.client.get("/dashboard")
        self.assertNotIn(b">Evaluation<", response.data)
        self.assertEqual(self.client.get("/evaluation").status_code, 404)


if __name__ == "__main__":
    unittest.main()
