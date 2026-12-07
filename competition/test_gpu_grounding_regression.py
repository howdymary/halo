"""Frozen generic references and strict scoring failures."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.gpu_grounding_regression import build_regression, fixture_sha256, score_regression, write_regression


class GenericRegressionTests(unittest.TestCase):
    def test_frozen_tasks_keep_gold_separate_and_return_fresh_values(self):
        prompts, gold = build_regression()
        self.assertEqual(len(prompts), 24)
        self.assertEqual(len(gold), 24)
        self.assertEqual(
            Counter(row["category"] for row in prompts),
            dict.fromkeys(("arithmetic", "comparison", "string", "ordering", "logic", "list"), 4),
        )
        self.assertTrue(
            all(row["native_reasoning_effort"] == "none" and row["split"] == "regression" for row in prompts)
        )
        self.assertTrue(all("answer" not in row for row in prompts))
        before = fixture_sha256()
        prompts[0]["messages"][1]["content"] = "changed"
        gold["regression-ordering-01"]["answer"].append(99)
        self.assertEqual(fixture_sha256(), before)

    def test_independent_symbolic_references(self):
        _, gold = build_regression()
        expected = {
            "regression-arithmetic-03": 42,
            "regression-comparison-04": False,
            "regression-string-01": "etarc",
            "regression-ordering-02": [5, 0, -1, -3],
            "regression-logic-04": False,
            "regression-list-04": [2, 3],
        }
        for identifier, answer in expected.items():
            self.assertEqual(gold[identifier]["answer"], answer)

    def test_all_references_score_and_numeric_booleans_do_not_alias(self):
        _, gold = build_regression()
        predictions = [
            {"presentation_id": key, "response": json.dumps({"answer": row["answer"]})} for key, row in gold.items()
        ]
        self.assertEqual(score_regression(gold, predictions)["accuracy"], 1.0)
        predictions[4]["response"] = '{"answer":0}'
        self.assertEqual(score_regression(gold, predictions)["correct"], 23)

    def test_invalid_missing_duplicate_and_truncated_all_fail(self):
        _, gold = build_regression()
        identifier = "regression-arithmetic-01"
        one = {identifier: gold[identifier]}
        invalid = (
            '```json\n{"answer":15}\n```',
            "answer: 15",
            '{"answer":15,"answer":15}',
            '{"answer":NaN}',
            '{"answer":15,"extra":0}',
            '{"answer":"15"}',
        )
        for response in invalid:
            with self.subTest(response=response):
                self.assertEqual(
                    score_regression(one, [{"presentation_id": identifier, "response": response}])["correct"], 0
                )
        valid = {"presentation_id": identifier, "response": '{"answer":15}'}
        self.assertEqual(score_regression(one, [dict(valid, truncated=True)])["correct"], 0)
        self.assertEqual(score_regression(one, [dict(valid, finish_reason="timeout")])["correct"], 0)
        self.assertEqual(score_regression(one, [valid, valid])["failure_counts"], {"duplicate": 1})
        self.assertEqual(score_regression(one, [])["failure_counts"], {"missing": 1})

    def test_export_never_places_the_key_in_prompt_records(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "regression"
            manifest = write_regression(output)
            prompts = [json.loads(line) for line in (output / "regression.prompts.jsonl").read_text().splitlines()]
            self.assertEqual(len(prompts), 24)
            self.assertTrue(
                all(
                    set(row) == {"presentation_id", "category", "split", "native_reasoning_effort", "messages"}
                    for row in prompts
                )
            )
            self.assertFalse(manifest["training_use"])
            self.assertEqual(manifest["fixture_sha256"], fixture_sha256())
            with self.assertRaises(FileExistsError):
                write_regression(output)


if __name__ == "__main__":
    unittest.main()
