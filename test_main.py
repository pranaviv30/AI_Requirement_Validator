import unittest
from unittest.mock import patch

from conflict_detector import detailed_conflict_detection
from duplicate_detector import duplicate_detection, semantic_duplicate_detection
from evaluation import binary_metrics
from config import MAX_WORDS, PENALTY_WEIGHTS
from improvement_generator import generate_alternatives, generate_suggestions
from quality_scorer import score_breakdown
from requirement_classifier import classify_requirement, classify_category
from requirement_classifier import classify_category_details
from requirement_validator import validate_requirement_detailed
from nlp_preprocessing import normalize_requirement, preprocess_requirement


class TestRequirementsSystem(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify_requirement("Admin can create a profile."), "Functional Requirement")
        self.assertEqual(classify_category("The system responds within 2 seconds."), "Performance")
        self.assertEqual(classify_category("A beautiful dashboard"), "Usability")
        self.assertEqual(classify_category("The user is a consumer"), "General")

    def test_classification_evidence_and_precedence(self):
        functional = classify_category_details(
            "The system shall allow registered students to log in using their username and password."
        )
        self.assertEqual(functional["primary"], "Functional")
        self.assertTrue(functional["functional_evidence"])

        security = classify_category_details("The system shall encrypt stored passwords.")
        self.assertEqual(security["primary"], "Security")
        self.assertIn("encrypt", security["evidence"]["Security"])

        self.assertEqual(
            classify_category("The system shall support users."),
            "Functional",
        )

    def test_shared_preprocessing_preserves_meaning(self):
        parsed = preprocess_requirement(
            "  The system shall NOT allow  20 users within 2 seconds.  "
        )
        self.assertEqual(
            normalize_requirement(parsed.original_text),
            "The system shall NOT allow 20 users within 2 seconds.",
        )
        self.assertTrue(parsed.negations)
        self.assertIn("20", parsed.numbers)
        self.assertIn("seconds", parsed.units)
        self.assertIn("allow", parsed.lemmas)

    def test_validation_and_false_positive_control(self):
        issues = validate_requirement_detailed("The system must be fast.")
        self.assertIn("Ambiguity", {item["issue_type"] for item in issues})
        valid = validate_requirement_detailed("The system shall load in under 2 seconds.")
        self.assertNotIn("Multiple Actions", {item["issue_type"] for item in valid})

    def test_over_limit_requirement_is_preserved_and_penalized(self):
        text = (
            "The system shall display enrollment records and course schedules "
            "for registered students in every department during each academic "
            "term, preserving existing data, permissions, and report behavior "
            "for faculty, administrators, and students."
        )
        self.assertEqual(len(text.split()), MAX_WORDS + 1)

        issues = validate_requirement_detailed(text)
        word_limit = next(
            issue for issue in issues if issue["issue_type"] == "Word Limit"
        )
        self.assertEqual(word_limit["evidence"], "31 words")

        score = score_breakdown([text])
        self.assertTrue(
            any(
                p["requirement_id"] == 1
                and p["issue"] == "Word Limit"
                and p["penalty"] == PENALTY_WEIGHTS["Word Limit"]
                for p in score["penalties"]
            )
        )

        suggestions = generate_suggestions(text, issues)
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(
            suggestions[0]["text"],
            text,
        )

    def test_30_word_requirement_does_not_receive_word_limit_issue(self):
        text = "The system shall " + " ".join(
            f"item{index}" for index in range(1, 28)
        )
        self.assertEqual(len(text.split()), MAX_WORDS)
        self.assertNotIn(
            "Word Limit",
            {issue["issue_type"] for issue in validate_requirement_detailed(text)},
        )

    def test_duplicates_and_conflicts(self):
        requirements = ["Admin can create a user.", "Admin can create a user."]
        self.assertEqual(duplicate_detection(requirements), [(1, 2)])
        conflicts = detailed_conflict_detection([
            "The system must allow password reset.",
            "The system must prevent password reset.",
        ])
        self.assertEqual(conflicts[0].category, "permissions")

    def test_semantic_checks_reject_meaningful_differences(self):
        import numpy as np

        class FakeModel:
            def encode(self, texts, normalize_embeddings=True):
                return np.array([[1.0, 0.0] for _ in texts])

        requirements = [
            "The student can log in.",
            "The student cannot log in.",
            "The faculty member can log in.",
            "The student can log in within 2 seconds.",
        ]
        with patch("duplicate_detector._load_embedding_model", return_value=FakeModel()):
            matches = semantic_duplicate_detection(requirements, threshold=0.9)
        decisions = {
            (match.first_id, match.second_id): match.decision
            for match in matches
        }
        self.assertEqual(decisions[(1, 2)], "Not equivalent")
        self.assertEqual(decisions[(1, 3)], "Not equivalent")
        self.assertEqual(decisions[(1, 4)], "Not equivalent")

    def test_semantic_detection_handles_small_inputs_and_model_failures(self):
        self.assertEqual(semantic_duplicate_detection([], threshold=0.9), [])
        self.assertEqual(
            semantic_duplicate_detection(["Only one requirement"], threshold=0.9),
            [],
        )
        with self.assertRaises(ValueError):
            semantic_duplicate_detection(["a", "b"], threshold=1.1)
        with patch(
            "duplicate_detector._load_embedding_model",
            side_effect=RuntimeError("model unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                semantic_duplicate_detection(["a", "b"], threshold=0.9)

    def test_rule_based_suggestions_are_single_and_issue_specific(self):
        samples = [
            (
                "The system must be fast.",
                [{"issue_type": "Ambiguity", "evidence": "fast"}],
                "[the maximum time allowed, in seconds]",
            ),
            (
                "Can view attendance records.",
                [{"issue_type": "Missing Actor"}],
                "[the responsible user or component]",
            ),
            (
                "The student portal.",
                [{"issue_type": "Missing Action"}],
                "[the required action]",
            ),
            (
                "The student must update.",
                [{"issue_type": "Missing Object", "evidence": "update"}],
                "[the affected item or outcome]",
            ),
            (
                "The system must be fast.",
                [{"issue_type": "Vague Non-Functional Requirement"}],
                "[the maximum time allowed, in seconds]",
            ),
            (
                "The system must be secure.",
                [{"issue_type": "Vague Non-Functional Requirement"}],
                "[the required security standard or method]",
            ),
            (
                "The system shall store records.",
                [{"issue_type": "Incomplete Acceptance Criteria"}],
                "[the triggering condition or limit]",
            ),
        ]
        with patch(
            "nlp_loader.get_text_generator",
            create=True,
            side_effect=AssertionError("model loading must not be used"),
        ) as model_loader:
            for text, issues, expected in samples:
                with self.subTest(issue=issues[0]["issue_type"]):
                    suggestions = generate_suggestions(text, issues)
                    self.assertEqual(len(suggestions), 1)
                    self.assertIn(expected, suggestions[0]["text"])
                    self.assertLess(len(suggestions[0]["text"].split()), 20)
                    self.assertEqual(suggestions[0]["kind"], "Suggestion")
            model_loader.assert_not_called()

        self.assertEqual(generate_alternatives("valid requirement", []), [])
        self.assertGreaterEqual(
            score_breakdown(["The system must be fast."])["final_score"], 0
        )

    def test_metrics(self):
        result = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result["confusion_matrix"]["matrix"], [[1, 1], [1, 1]])


if __name__ == "__main__":
    unittest.main()
