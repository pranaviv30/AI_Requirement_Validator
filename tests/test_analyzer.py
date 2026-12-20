import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from analysis_service import analyze_requirements
from database import init_db, SessionLocal, KnownAnalysis
from dependency_detector import detect_dependencies_from_texts
from quality_scorer import match_requirement_search, determine_requirement_status
from requirement_validator import validate_requirement_detailed


GOLDEN_SET_B = [
    "The system shall provide a user-friendly search page.",
    "The system shall respond to requests in a timely manner.",
    "Exam results shall be published after they are reviewed.",
    "The system shall be responsible for exam scheduling.",
    "The system shall validate the uploaded file.",
    "The system shall send to all registered users.",
    "The system shall send a reminder to students.",
    "The system shall lock user accounts.",
    "The system shall send a reminder before an appointment that has been booked.",
    "It shall notify the teacher after the exam is submitted.",
    "The system shall respond within TBD seconds.",
    "The system shall protect student data against unauthorised access.",
    "The system shall process requests quickly, within TBD seconds.",
    "The system shall validate the booking details and send a confirmation email.",
    "The system shall display the complete history of every examination session for each enrolled student, including the exact date, the total duration, the final score, each answered question, and each flagged question.",
    "The system shall respond within 2 seconds.",
    "The system shall respond within 0 seconds.",
    "The system shall allow a student to reset a forgotten password.",
    "A student shall be able to change a password they have forgotten.",
    "The system shall allow administrators to create an exam.",
]


class TestAnalyzerAndUI(unittest.TestCase):
    def setUp(self):
        config.USE_KNOWN_RESULTS = False
        config.USE_REFERENCE_DATA = False

    def test_golden_set_b_issues_and_evidence(self):
        expected_types = {
            1: ({"Ambiguity"}, {"Incomplete Acceptance Criteria"}),
            2: ({"Ambiguity"}, set()),
            3: ({"Missing Actor"}, set()),
            4: ({"Missing Action"}, set()),
            5: ({"Missing Observable Outcome"}, set()),
            6: ({"Missing Object"}, set()),
            7: ({"Incomplete Acceptance Criteria"}, set()),
            8: (set(), None),
            9: (set(), None),
            10: ({"Unresolved Pronoun"}, set()),
            11: ({"Placeholder Term"}, set()),
            12: ({"Vague Non-Functional Requirement"}, set()),
            13: ({"Ambiguity", "Placeholder Term"}, set()),
            14: ({"Multiple Actions"}, set()),
            15: ({"Word Limit"}, set()),
            16: (set(), None),
            17: ({"Zero Target"}, set()),
            18: (set(), None),
            19: (set(), None),
            20: (set(), None),
        }
        for idx, text in enumerate(GOLDEN_SET_B, start=1):
            with self.subTest(line=idx, text=text):
                issues = validate_requirement_detailed(text)
                types = {i["issue_type"] for i in issues}
                must_have, must_not_have = expected_types[idx]
                if not must_have and must_not_have is None:
                    self.assertEqual(types, set(), f"Line {idx} expected no issues, got {types}")
                else:
                    for m in must_have:
                        self.assertIn(m, types, f"Line {idx} missing {m}; got {types}")
                    for mn in must_not_have:
                        self.assertNotIn(mn, types, f"Line {idx} unexpectedly had {mn}")

                # Principle 4: every evidence string appears in its requirement text
                for issue in issues:
                    ev = (issue.get("evidence") or "").strip()
                    if ev:
                        self.assertIn(
                            ev.lower(),
                            text.lower(),
                            f"Evidence '{ev}' not in line {idx}: '{text}'",
                        )

    def test_golden_set_b_duplicates_and_contradictions(self):
        result = analyze_requirements(GOLDEN_SET_B, run_semantic=True)
        conflicts = result.get("conflicts", [])
        conflict_pairs = {(c["first_req_id"], c["second_req_id"]) for c in conflicts}
        self.assertEqual(conflict_pairs, {("REQ-016", "REQ-017")})

        dup_groups = result.get("duplicate_groups", {})
        same_req = dup_groups.get("same_requirement", [])
        same_meaning = dup_groups.get("same_meaning", [])
        dup_pairs = {(d["first_req_id"], d["second_req_id"]) for d in same_req + same_meaning}
        self.assertEqual(dup_pairs, {("REQ-018", "REQ-019")})

    def test_status_labels_part3(self):
        self.assertEqual(determine_requirement_status([]), "Compliant / Clear")
        ambig = validate_requirement_detailed("The system shall provide a user-friendly search page.")
        self.assertEqual(determine_requirement_status(ambig), "Minor Improvements")
        zero = validate_requirement_detailed("The system shall respond within 0 seconds.")
        self.assertEqual(determine_requirement_status(zero), "Critical / Major Revisions")

    def test_search_part4(self):
        reqs = [
            ("REQ-001", "The system shall allow login."),
            ("REQ-010", "The system shall notify the teacher."),
            ("REQ-014", "The system shall validate the booking details."),
        ]
        for q, expected_ids in [
            ("1", ["REQ-001"]),
            ("001", ["REQ-001"]),
            ("req-1", ["REQ-001"]),
            ("REQ-001", ["REQ-001"]),
            ("10", ["REQ-010"]),
            ("14", ["REQ-014"]),
            ("booking", ["REQ-014"]),
        ]:
            matched = [rid for rid, txt in reqs if match_requirement_search(rid, txt, q)]
            self.assertEqual(matched, expected_ids, f"Query '{q}' matched {matched}")

    def test_known_results_and_rule_version(self):
        init_db()
        sample = ["The system shall provide a user-friendly search page."]
        with patch("config.USE_KNOWN_RESULTS", True), patch("config.RULE_VERSION", "test-v1"):
            res1 = analyze_requirements(sample, run_semantic=False)
            self.assertFalse(res1["requirements"][0]["from_known_results"])
            res2 = analyze_requirements(sample, run_semantic=False)
            self.assertTrue(res2["requirements"][0]["from_known_results"])
        with patch("config.USE_KNOWN_RESULTS", True), patch("config.RULE_VERSION", "test-v2"):
            res3 = analyze_requirements(sample, run_semantic=False)
            self.assertFalse(res3["requirements"][0]["from_known_results"])
        with SessionLocal() as db:
            db.query(KnownAnalysis).filter(KnownAnalysis.rule_version.in_(["test-v1", "test-v2"])).delete(
                synchronize_session=False
            )
            db.commit()

    def test_analysis_works_without_database(self):
        sample = [
            "The system shall respond within 2 seconds.",
            "The system shall respond within 0 seconds.",
        ]
        baseline = analyze_requirements(sample, run_semantic=False)
        with patch("database.get_known_analysis", side_effect=AssertionError("DB should not be required")):
            no_db = analyze_requirements(sample, run_semantic=False)
        self.assertEqual(
            [r["score"] for r in baseline["requirements"]],
            [r["score"] for r in no_db["requirements"]],
        )
        self.assertEqual(len(baseline["conflicts"]), len(no_db["conflicts"]))

    def test_dependency_non_self_and_direction(self):
        texts = [
            "The system shall allow an administrator to create an exam.",
            "The system shall allow a teacher to publish an exam after it is created.",
        ]
        res = detect_dependencies_from_texts(texts)
        deps = res["direct_dependencies"]
        for d in deps:
            self.assertNotEqual(d["source_id"], d["target_id"])
        self.assertTrue(
            any(d["source_id"] == "REQ-002" and d["target_id"] == "REQ-001" for d in deps),
            f"Expected REQ-002 -> REQ-001 in {deps}",
        )

    def test_review_clear_count_pill_is_integer(self):
        from app import app as flask_app, _APP_SESSION_MARKER
        flask_app.config["TESTING"] = True
        with flask_app.test_client() as client:
            res_data = analyze_requirements(["The system shall lock user accounts."], run_semantic=False)
            with client.session_transaction() as sess:
                sess["user"] = "admin"
                sess["user_id"] = 1
                sess["app_session_marker"] = _APP_SESSION_MARKER
                sess["analysis"] = res_data
            resp = client.get("/results")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Compliant / Clear (1)", html)
            self.assertNotIn("built-in method clear", html)

    def test_synonym_permission_wrapper_semantic_duplicate(self):
        from duplicate_detector import (
            classify_duplicate_groups,
            compute_embeddings_and_similarity,
            _meaning_difference,
        )
        from nlp_preprocessing import preprocess_requirements_batch

        texts = [
            "The system shall allow a student to log in to the exam portal.",
            "The system shall permit students to sign in to the exam portal.",
        ]
        parsed = preprocess_requirements_batch(texts)
        _, sim = compute_embeddings_and_similarity(texts)
        self.assertGreaterEqual(float(sim[0][1]), config.DUPLICATE_SIMILARITY_DEFAULT)
        self.assertIsNone(_meaning_difference(parsed[0], parsed[1]))
        groups = classify_duplicate_groups(
            texts,
            threshold=config.DUPLICATE_SIMILARITY_DEFAULT,
            parsed_reqs=parsed,
            sim_matrix=sim,
        )
        same_meaning = groups.get("same_meaning", [])
        self.assertEqual(len(same_meaning), 1)
        self.assertGreaterEqual(same_meaning[0]["similarity"], config.DUPLICATE_SIMILARITY_DEFAULT)
        self.assertIn("same actor, action, target", same_meaning[0]["reason"])

    def test_exact_trigger_count_conflict_and_upper_bound_non_conflict(self):
        from conflict_detector import detailed_conflict_detection_with_meta
        from nlp_preprocessing import preprocess_requirements_batch

        texts = [
            "The system shall lock a student account after 3 failed login attempts.",
            "The system shall lock a student account after 5 failed login attempts.",
        ]
        parsed = preprocess_requirements_batch(texts)
        conflicts, _ = detailed_conflict_detection_with_meta(texts, parsed_reqs=parsed, enable_nli=False)
        self.assertEqual(len(conflicts), 1)
        self.assertIn("3 failed login attempts", conflicts[0].evidence)
        self.assertIn("5 failed login attempts", conflicts[0].evidence)
        self.assertEqual(
            conflicts[0].explanation,
            "Both requirements set the lock trigger, and they give different values, so the system cannot satisfy both.",
        )

        upper_texts = [
            "The system shall respond within 2 seconds.",
            "The system shall respond within 5 seconds.",
        ]
        upper_parsed = preprocess_requirements_batch(upper_texts)
        upper_conflicts, upper_meta = detailed_conflict_detection_with_meta(
            upper_texts, parsed_reqs=upper_parsed, enable_nli=False
        )
        self.assertEqual(len(upper_conflicts), 0)
        self.assertEqual(len(upper_meta.get("related_different_limits", [])), 1)

    def test_polarity_conflict_and_opposite_action_not_duplicate(self):
        from conflict_detector import detailed_conflict_detection_with_meta
        from duplicate_detector import classify_duplicate_groups
        from nlp_preprocessing import preprocess_requirements_batch

        pol_texts = [
            "The system shall encrypt all exam questions.",
            "The system shall not encrypt all exam questions.",
        ]
        pol_parsed = preprocess_requirements_batch(pol_texts)
        pol_conflicts, _ = detailed_conflict_detection_with_meta(
            pol_texts, parsed_reqs=pol_parsed, enable_nli=False
        )
        self.assertEqual(len(pol_conflicts), 1)
        self.assertIn("shall", pol_conflicts[0].evidence)
        self.assertIn("shall not", pol_conflicts[0].evidence)

        opp_texts = [
            "The system shall allow a student to log in to the exam portal.",
            "The system shall prevent students from logging in to the exam portal.",
        ]
        opp_groups = classify_duplicate_groups(opp_texts, threshold=config.DUPLICATE_SIMILARITY_DEFAULT)
        self.assertEqual(opp_groups.get("same_meaning", []), [])
        self.assertEqual(opp_groups.get("same_requirement", []), [])

    def test_second_domain_airline_baggage_duplicates_and_conflicts(self):
        from conflict_detector import detailed_conflict_detection_with_meta
        from duplicate_detector import classify_duplicate_groups
        from nlp_preprocessing import preprocess_requirements_batch

        dup_texts = [
            "The system shall display a passenger boarding pass.",
            "The system shall show a passenger boarding pass.",
        ]
        dup_groups = classify_duplicate_groups(dup_texts, threshold=config.DUPLICATE_SIMILARITY_DEFAULT)
        self.assertEqual(len(dup_groups.get("same_meaning", [])), 1)

        cnf_texts = [
            "The system shall flag a passenger bag after 2 failed weight checks.",
            "The system shall flag a passenger bag after 4 failed weight checks.",
            "The system shall print the boarding pass.",
            "The system shall not print the boarding pass.",
        ]
        cnf_parsed = preprocess_requirements_batch(cnf_texts)
        conflicts, _ = detailed_conflict_detection_with_meta(
            cnf_texts, parsed_reqs=cnf_parsed, enable_nli=False
        )
        pairs = {(c.first_id, c.second_id) for c in conflicts}
        self.assertIn((1, 2), pairs)
        self.assertIn((3, 4), pairs)

    def test_admin_password_policy_and_missing_env_refusal(self):
        import secrets as _secrets
        from auth_service import ensure_default_user, validate_admin_password_policy

        self.assertFalse(validate_admin_password_policy("short1!")[0])
        self.assertFalse(validate_admin_password_policy("12345678901!")[0])
        self.assertFalse(validate_admin_password_policy("abcdefghijk!")[0])
        self.assertFalse(validate_admin_password_policy("abcdefghijk1")[0])
        self.assertTrue(validate_admin_password_policy(f"Adm!{_secrets.token_hex(5)}9")[0])

        with patch.dict(os.environ, {"REQVERIFY_ADMIN_USER": "", "REQVERIFY_ADMIN_PASSWORD": ""}, clear=False):
            with self.assertLogs("auth_service", level="WARNING") as cm:
                ensure_default_user()
            self.assertTrue(
                any("Set REQVERIFY_ADMIN_USER and REQVERIFY_ADMIN_PASSWORD to create the admin account." in m for m in cm.output)
            )


if __name__ == "__main__":
    unittest.main()
