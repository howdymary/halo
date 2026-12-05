"""Regression checks for split isolation and evidence extraction scoring."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition.trial.evidence_json import (
    FIELDS,
    build_examples,
    evaluate_predictions,
    parse_response,
    score_response,
)


class EvidenceJsonTests(unittest.TestCase):
    def setUp(self):
        self.example = {
            "id": "example",
            "source": "Currently running 2.4.1.\nThe last release that worked was 2.3.0.\nThe log reports RESET.",
            "target": {
                "affected_version": {"value": "2.4.1", "evidence": "Currently running 2.4.1."},
                "last_working_version": {"value": "2.3.0", "evidence": "The last release that worked was 2.3.0."},
                "platform": {"value": None, "evidence": None},
                "error_message": {"value": "RESET", "evidence": "The log reports RESET."},
            },
        }

    def test_generation_is_reproducible_and_split_families_do_not_overlap(self):
        rows = {split: build_examples(split, 50) for split in ("train", "dev", "test")}
        self.assertEqual(rows["train"], build_examples("train", 50))
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
            for key in ("id", "family_id", "template_family", "source"):
                self.assertTrue({row[key] for row in rows[left]}.isdisjoint(row[key] for row in rows[right]))
        self.assertTrue(all(row["messages"][-1]["role"] == "assistant" for row in rows["train"]))
        self.assertTrue(all(len(row["messages"]) == 2 for split in ("dev", "test") for row in rows[split]))
        for split_rows in rows.values():
            for row in split_rows:
                self.assertEqual(score_response(row, json.dumps(row["target"]))["complete_record"], 1)

    def test_gold_response_scores_every_field(self):
        score = score_response(self.example, json.dumps(self.example["target"]))
        self.assertEqual(score["complete_record"], 1)
        self.assertEqual(score["correct_fields"], len(FIELDS))
        self.assertEqual(score["supported_fields"], 3)
        self.assertEqual(score["correct_missing"], 1)

    def test_wrong_role_is_not_supported_merely_because_value_appears(self):
        response = copy.deepcopy(self.example["target"])
        response["affected_version"] = response["last_working_version"]
        score = score_response(self.example, json.dumps(response))
        self.assertEqual(score["complete_record"], 0)
        self.assertEqual(score["correct_fields"], 3)
        self.assertEqual(score["supported_fields"], 2)

    def test_correct_value_with_fabricated_or_wrong_role_evidence_fails(self):
        for evidence in ("Invented evidence 2.4.1.", "The last release that worked was 2.3.0."):
            response = copy.deepcopy(self.example["target"])
            response["affected_version"]["evidence"] = evidence
            score = score_response(self.example, json.dumps(response))
            self.assertEqual(score["correct_fields"], 4)
            self.assertEqual(score["complete_record"], 0)
            self.assertEqual(score["supported_fields"], 2)

    def test_whole_report_cannot_replace_a_supporting_line(self):
        response = copy.deepcopy(self.example["target"])
        response["affected_version"]["evidence"] = self.example["source"]
        score = score_response(self.example, json.dumps(response))
        self.assertEqual(score["complete_record"], 0)
        self.assertEqual(score["supported_fields"], 2)

    def test_schema_rejects_duplicate_keys_extra_text_and_half_nulls(self):
        valid = json.dumps(self.example["target"])
        malformed = [valid + " trailing", "```json\n" + valid + "\n```", valid[:-1] + ', "platform": null}', "NaN"]
        for patch in ({"value": None, "evidence": "quote"}, {"value": True, "evidence": "quote"}):
            response = copy.deepcopy(self.example["target"])
            response["platform"] = patch
            malformed.append(json.dumps(response))
        for response in malformed:
            with self.assertRaises(ValueError):
                parse_response(response)
            self.assertEqual(score_response(self.example, response)["complete_record"], 0)

    def test_missing_prediction_counts_as_failure(self):
        other = dict(self.example, id="other")
        result = evaluate_predictions([self.example, other], {"example": json.dumps(self.example["target"])})
        self.assertEqual(result["missing_predictions"], 1)
        self.assertEqual(result["complete_record_accuracy"], 0.5)
        self.assertEqual(result["field_accuracy"], 0.5)
        with self.assertRaises(ValueError):
            evaluate_predictions([self.example], {"unseen": "{}"})

    def test_null_everywhere_cannot_win_by_abstaining(self):
        response = {field: {"value": None, "evidence": None} for field in FIELDS}
        result = evaluate_predictions([self.example], {"example": json.dumps(response)})
        self.assertEqual(result["complete_record_accuracy"], 0)
        self.assertEqual(result["field_accuracy"], 0.25)
        self.assertEqual(result["abstention_precision"], 0.25)
        self.assertEqual(result["abstention_recall"], 1)
        self.assertIsNone(result["unsupported_field_rate"])

    def test_scoring_cli_counts_truncated_valid_json_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dev.jsonl"
            predictions = Path(directory) / "predictions.jsonl"
            dataset.write_text(json.dumps(self.example) + "\n", encoding="utf-8")
            for truncated, expected_accuracy in ((True, 0), (False, 1)):
                predictions.write_text(
                    json.dumps(
                        {
                            "id": "example",
                            "response": json.dumps(self.example["target"]),
                            "truncated": truncated,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "competition.trial.evidence_json",
                        "score",
                        "--dataset",
                        str(dataset),
                        "--predictions",
                        str(predictions),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                result = json.loads(completed.stdout)
                self.assertEqual(result["records"], 1)
                self.assertEqual(result["missing_predictions"], 0)
                self.assertEqual(result["complete_record_accuracy"], expected_accuracy)
                self.assertEqual(result["field_accuracy"], expected_accuracy)


if __name__ == "__main__":
    unittest.main()
