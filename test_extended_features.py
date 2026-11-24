import io
import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from app import app
from auth_service import authenticate_user, hash_password, register_user, verify_password
from config import DEVELOPMENT_PASSWORD, DEVELOPMENT_USERNAME
from database import Analysis, Project, Requirement, SessionLocal, User, init_db
from document_reader import read_requirements
from duplicate_detector import get_embedding
from quality_scorer import quality_score, score_breakdown
from requirement_validator import validate_requirement_detailed
from testcase_generator import (
    export_test_cases_csv,
    generate_test_case_for_requirement,
    get_project_test_cases,
)
from traceability_service import (
    compute_traceability_metrics,
    create_trace_link,
    delete_trace_link,
    export_traceability_csv,
)


class TestExtendedFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()

    def login(self, username=DEVELOPMENT_USERNAME, password=DEVELOPMENT_PASSWORD):
        # Fetch login page for csrf if needed
        page = self.client.get("/login")
        import re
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

    # ---------------------------------------------------------
    # 1. Authentication & Security
    # ---------------------------------------------------------
    def test_argon2_hashing_and_verification(self):
        password = "SecurePassword#2026"
        hashed = hash_password(password)
        self.assertTrue(hashed.startswith("$argon2"))
        self.assertTrue(verify_password(hashed, password))
        self.assertFalse(verify_password(hashed, "WrongPassword"))

    def test_user_registration_and_lockout(self):
        import time
        test_user = f"audit_user_{int(time.time() * 1000)}"
        test_pass = "TestPassword!123"

        # Register user
        user, msg = register_user(test_user, test_pass)
        self.assertIsNotNone(user, f"Registration failed: {msg}")

        # Verify authentication
        user_dict, err = authenticate_user(test_user, test_pass)
        self.assertIsNotNone(user_dict)
        self.assertEqual(err, "")

        # Trigger 5 failed attempts
        for _ in range(5):
            authenticate_user(test_user, "incorrect_password")

        # 6th attempt should be locked out
        locked_user, err = authenticate_user(test_user, test_pass)
        self.assertIsNone(locked_user)
        self.assertIn("locked", err.lower())

    # ---------------------------------------------------------
    # 2. ISO/IEC 25010 Multi-Dimensional Quality Scoring
    # ---------------------------------------------------------
    def test_quality_scorer_dimensions_and_grades(self):
        clean_text = "The billing service shall export monthly invoices in PDF format within 5 seconds."
        clean_res = score_breakdown([clean_text])
        self.assertEqual(clean_res["grade"], "A")
        self.assertGreaterEqual(clean_res["final_score"], 90)
        self.assertIn("dimension_scores", clean_res)
        self.assertIn("clarity", clean_res["dimension_scores"])
        self.assertIn("testability", clean_res["dimension_scores"])

        # Defective requirement with multiple penalties
        defective_text = "The system should be fast, user-friendly, flexible, robust, and process transactions quickly."
        defective_res = score_breakdown([defective_text])
        self.assertGreater(clean_res["final_score"], defective_res["final_score"])

        # Batch scoring of both
        batch_res = score_breakdown([clean_text, defective_text])
        self.assertIn("batch_score", batch_res)
        self.assertIn("dimension_scores", batch_res)
        self.assertEqual(len(batch_res["dimension_scores"]), 6)

    # ---------------------------------------------------------
    # 3. Expanded Validation Rules Catalog
    # ---------------------------------------------------------
    def test_validation_rule_catalog(self):
        test_samples = [
            # AMB-01 & AMB-02
            "The system should be fast and flexible.",
            # AMB-03 unanchored pronoun
            "It shall validate the user credentials.",
            # TBD-01 placeholder
            "The maximum response latency is TBD.",
            # COM-01 missing actor (prepositional phrase preceding imperative verb)
            "During maintenance, backup all log records.",
            # ATO-01 compound requirement
            "The system shall authenticate the user and generate a session token and dispatch a notification email.",
            # TST-01 unmeasurable NFR
            "The web portal shall be user-friendly.",
        ]

        all_codes = set()
        for text in test_samples:
            issues = validate_requirement_detailed(text)
            for issue in issues:
                code = issue.get("code") or issue.get("rule_id") or issue.get("id")
                if code:
                    all_codes.add(code)

        self.assertIn("AMB-01", all_codes)
        self.assertIn("AMB-02", all_codes)
        self.assertIn("AMB-03", all_codes)
        self.assertIn("TBD-01", all_codes)
        self.assertIn("COM-01", all_codes)
        self.assertIn("ATO-01", all_codes)
        self.assertIn("TST-01", all_codes)

    # ---------------------------------------------------------
    # 4. Duplicate Embeddings SQLite Cache
    # ---------------------------------------------------------
    def test_duplicate_embeddings_cache(self):
        text = "The user shall log in using email and password."
        emb1 = get_embedding(text)
        self.assertIsNotNone(emb1)
        self.assertEqual(len(emb1), 384)

        # Second call should fetch directly from SQLite cache
        emb2 = get_embedding(text)
        self.assertEqual(emb1.tolist(), emb2.tolist())

    # ---------------------------------------------------------
    # 5. Traceability Matrix & Test Case Generation
    # ---------------------------------------------------------
    def test_traceability_service(self):
        project_id = 999
        # Add links
        link1 = create_trace_link(project_id, "REQ-001", "REQ-002", "conflicts_with", "Requirement dependency")
        self.assertTrue(link1["success"])
        link_id = link1["link_id"]

        metrics = compute_traceability_metrics(project_id)
        self.assertGreaterEqual(metrics["total_links"], 1)

        # CSV Export
        csv_str = export_traceability_csv(project_id)
        self.assertIn("Source ID", csv_str)
        self.assertIn("REQ-001", csv_str)

        # Delete link
        del_success = delete_trace_link(link_id)
        self.assertTrue(del_success)

    def test_testcase_generation_and_export(self):
        req_text = "The authentication service shall lockout an account after 5 consecutive failed attempts."
        tc = generate_test_case_for_requirement("REQ-001", req_text, "Security")

        self.assertEqual(tc["req_id"], "REQ-001")
        self.assertEqual(tc["status"], "DRAFT")
        self.assertIn("Given", tc["given_clause"])
        self.assertIn("When", tc["when_clause"])
        self.assertIn("Then", tc["then_clause"])

        # Boundary values check for 5 attempts
        self.assertTrue(len(tc["boundary_values"]) > 0)
        bv = tc["boundary_values"][0]
        self.assertEqual(bv["target_value"], "5")
        self.assertEqual(bv["partitions"]["below_boundary"], "4 attempts")
        self.assertEqual(bv["partitions"]["at_boundary"], "5 attempts")
        self.assertEqual(bv["partitions"]["above_boundary"], "6 attempts")

    # ---------------------------------------------------------
    # 6. Document Reader Magic Bytes and Validation
    # ---------------------------------------------------------
    def test_document_reader_validation(self):
        # Fake PDF without proper magic bytes
        fake_pdf = b"This is plain text disguised as pdf"
        with self.assertRaises(ValueError) as ctx:
            read_requirements("fake.pdf", fake_pdf)
        self.assertIn("magic header", str(ctx.exception).lower())

        # Valid text file
        valid_txt = b"The system shall log all events.\nThe system shall alert admins.\n"
        res = read_requirements("test.txt", valid_txt)
        self.assertEqual(len(res), 2)

    # ---------------------------------------------------------
    # 7. Web Endpoints (Reports, Traceability, Test Cases, Rewrites)
    # ---------------------------------------------------------
    def test_extended_routes(self):
        self.login()

        # Seed session with analysis
        with self.client.session_transaction() as sess:
            sess["analysis"] = [
                {
                    "id": "REQ-001",
                    "text": "The system must be fast.",
                    "category": "Performance",
                    "issues": [{"code": "AMB-01", "issue": "Vague term fast", "dimension": "clarity", "penalty": 15}],
                    "score": {"overall_score": 85, "grade": "B"},
                }
            ]

        # 1. Preview report
        resp = self.client.get("/reports/preview")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"ReqVerify", resp.data)

        # 2. XLSX report
        resp = self.client.get("/reports/xlsx")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.headers["Content-Type"],
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        # 3. CSV report
        resp = self.client.get("/reports/csv")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["Content-Type"], "text/csv; charset=utf-8")

        # 4. JSON report
        resp = self.client.get("/reports/json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["Content-Type"], "application/json")
        data = json.loads(resp.data)
        self.assertIn("requirements", data)

        # 5. Traceability page
        resp = self.client.get("/traceability")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Traceability Matrix", resp.data)

        # 6. Test Cases page
        resp = self.client.get("/test-cases")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Automated Test Cases", resp.data)

        # 7. Accept rewrite route
        resp = self.client.post(
            "/rewrites/accept",
            data={
                "req_id": "REQ-001",
                "accepted_text": "The system shall process requests within 200 milliseconds.",
            },
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
