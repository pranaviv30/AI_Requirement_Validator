import re
import unittest
from html import unescape
from io import BytesIO
from unittest.mock import patch

from app import app
from config import DEVELOPMENT_PASSWORD, DEVELOPMENT_USERNAME
from report_generator import report_docx


class TestFlaskApplication(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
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
        self.assertIn(b"Performance Requirement", response.data)
        self.assertIn(b"Ambiguity", response.data)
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
        self.assertIn(b"Exact duplicates", response.data)
        self.assertIn(
            b"Exact duplicate after case and surrounding-whitespace normalization",
            response.data,
        )
        self.assertNotIn(b"REQ-003", response.data)
        self.assertNotIn(b"No semantic review has been run.", response.data.split(b"Exact duplicates", 1)[0])

    def test_duplicate_review_requires_analysis_and_distinguishes_empty_result(self):
        self.login()
        response = self.client.get("/duplicates")
        self.assertIn(b"Analyze requirements first.", response.data)

        self.client.post("/analyze", data={"requirements": "Student can view attendance."})
        response = self.client.get("/duplicates")
        self.assertIn(b"No semantic review has been run.", response.data)

        with patch("app.add_semantic_duplicates") as add_duplicates:
            def set_empty(analysis, requirements, threshold):
                self.assertEqual(requirements, ["Student can view attendance."])
                self.assertEqual(threshold, 0.2)
                analysis["semantic_duplicates"] = []

            add_duplicates.side_effect = set_empty
            response = self.client.post(
                "/duplicates",
                data={"threshold": "0.2"},
                follow_redirects=True,
            )
        self.assertIn(b"No similarity candidates found.", response.data)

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
                    "similarity": 0.943,
                    "decision": (
                        "Potential semantic duplicate "
                        f"{chr(0x2014)} review required"
                    ),
                    "reason": "High MiniLM similarity with no detected meaning differences.",
                }]

            add_duplicates.side_effect = set_match
            response = self.client.post(
                "/duplicates",
                data={"threshold": "0.78"},
                follow_redirects=True,
            )
        self.assertIn(
            (
                "Potential semantic duplicate "
                f"{chr(0x2014)} review required"
            ).encode("utf-8"),
            response.data,
        )
        self.assertIn(b">0.943<", response.data)

    def test_reanalysis_clears_previous_semantic_review(self):
        self.login()
        self.client.post("/analyze", data={"requirements": "First requirement."})
        with self.client.session_transaction() as session:
            session["analysis"]["semantic_duplicates"] = [{
                "first_id": 1,
                "second_id": 2,
                "similarity": 0.9,
                "decision": (
                    "Potential semantic duplicate "
                    f"{chr(0x2014)} review required"
                ),
                "reason": "test",
            }]
        self.client.post("/analyze", data={"requirements": "New requirement."})
        response = self.client.get("/duplicates")
        self.assertIn(b"No semantic review has been run.", response.data)
        self.assertNotIn(b"Likely semantic duplicate", response.data)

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
        self.assertIn(b"[specified response time]", response.data)
        self.assertEqual(response.data.count(b"<button"), 1)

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
        self.assertIn(b"Word Limit", results_page.data)
        self.assertIn(b"31 words", results_page.data)

        rewrite_page = self.client.get("/rewrites")
        self.assertIn(text.encode("utf-8"), rewrite_page.data)
        self.assertIn(b"Word Limit (31 words)", rewrite_page.data)
        self.assertIn(b"30 words or fewer", rewrite_page.data)
        with self.client.session_transaction() as session:
            record = session["analysis"]["requirements"][0]
            self.assertEqual(record["text"], text)
            self.assertIn(
                "Word Limit",
                {issue["issue_type"] for issue in record["issues"]},
            )
            self.assertIn(
                "Word Limit",
                {penalty["issue"] for penalty in session["analysis"]["score"]["penalties"]},
            )

        report = self.client.get("/reports/docx")
        from docx import Document

        document = Document(BytesIO(report.data))
        paragraphs = "\n".join(p.text for p in document.paragraphs)
        self.assertIn(text, paragraphs)
        self.assertIn("Word Limit (low)", paragraphs)
        self.assertIn("Evidence: 31 words", paragraphs)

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

        self.assertIn(b"temporary suggestion failure", response.data)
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
        for label in (
            "Original Requirement:",
            "Issue Specification:",
            "Requirement Classification:",
            "Suggested Improvement:",
        ):
            self.assertIn(label, paragraphs)
        self.assertIn(
            "The system must be [specified response time].",
            paragraphs,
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
        paragraphs = "\n".join(p.text for p in document.paragraphs)
        self.assertIn("[specified response time]", paragraphs)
        self.assertEqual(paragraphs.count("[specified response time]"), 1)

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
        self.assertIn(b"temporary model failure", rewrite_page.data)
        with self.client.session_transaction() as session:
            self.assertNotIn("REQ-001", session.get("rewrite_suggestions", {}))

        generated = [{
            "text": "The system shall respond within 2 seconds.",
            "kind": "Rule-based clarification",
            "reason": "test",
        }]
        with patch(
            "report_generator.generate_suggestions",
            side_effect=RuntimeError("temporary report failure"),
        ) as failed_generator:
            failed_report = self.client.get("/reports/docx")
        failed_generator.assert_called_once()
        from docx import Document

        failed_document = Document(BytesIO(failed_report.data))
        failed_paragraphs = "\n".join(
            paragraph.text for paragraph in failed_document.paragraphs
        )
        self.assertIn("temporary report failure", failed_paragraphs)
        self.assertIn("No suggestion could be prepared", failed_paragraphs)

        with patch(
            "report_generator.generate_suggestions",
            return_value=generated,
        ) as successful_generator:
            successful_report = self.client.get("/reports/docx")
        successful_generator.assert_called_once()
        successful_document = Document(BytesIO(successful_report.data))
        successful_paragraphs = "\n".join(
            paragraph.text for paragraph in successful_document.paragraphs
        )
        self.assertIn(generated[0]["text"], successful_paragraphs)

        with patch("report_generator.generate_suggestions") as cached_generator:
            cached_report = self.client.get("/reports/docx")
        cached_generator.assert_not_called()
        cached_document = Document(BytesIO(cached_report.data))
        cached_paragraphs = "\n".join(
            paragraph.text for paragraph in cached_document.paragraphs
        )
        self.assertIn(generated[0]["text"], cached_paragraphs)

    def test_navigation_does_not_expose_incomplete_evaluation_page(self):
        self.login()
        response = self.client.get("/dashboard")
        self.assertNotIn(b">Evaluation<", response.data)
        self.assertEqual(self.client.get("/evaluation").status_code, 404)


if __name__ == "__main__":
    unittest.main()
