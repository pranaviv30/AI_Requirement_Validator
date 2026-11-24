import unittest

from duplicate_detector import semantic_duplicate_detection


class TestSemanticModelIntegration(unittest.TestCase):
    def test_real_minilm_paraphrase_inference(self):
        try:
            matches = semantic_duplicate_detection(
                [
                    "The student can view attendance records.",
                    "Students are able to see attendance records.",
                ],
                threshold=0.78,
            )
        except RuntimeError as exc:
            self.skipTest(f"MiniLM unavailable: {exc}")
        self.assertEqual(len(matches), 1)
        self.assertEqual(
            matches[0].decision,
            (
                "Potential semantic duplicate "
                f"{chr(0x2014)} review required"
            ),
        )
        self.assertGreater(matches[0].similarity, 0.78)


if __name__ == "__main__":
    unittest.main()