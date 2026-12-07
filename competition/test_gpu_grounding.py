"""Controlled-oracle, leakage-boundary and scoring protocol regression checks.

These validate fixtures and the harness, never measure an LLM's held-out quality.
Run in the official Halo image, not the host interpreter.
"""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from competition.gpu_grounding_data import (
    ABSENCE_REASON_CODES,
    CUE_CONDITIONS,
    REASON_CODE_DEFINITIONS,
    SYSTEM_PROMPT,
    build_cases,
    build_presentations,
    canonical_response,
    write_dataset,
)
from competition.gpu_grounding_eval import (
    evaluate_predictions,
    load_jsonl,
    parse_response,
    score_response,
)


class ControlledDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()
        cls.presentations = build_presentations(cls.cases)

    def test_splits_preserve_whole_fact_graph_families(self):
        self.assertEqual(len(self.cases), 480)
        self.assertEqual(len(self.presentations), 1440)
        self.assertEqual(self.cases, build_cases())
        self.assertNotEqual(self.cases, build_cases(seed=18))
        splits = defaultdict(set)
        families = defaultdict(list)
        for case in self.cases:
            splits[case["split"]].add(case["family_id"])
            families[case["family_id"]].append(case)
        self.assertEqual({key: len(value) for key, value in splits.items()},
                         {"train": 60, "development": 20, "test": 40})
        self.assertTrue(splits["train"].isdisjoint(splits["development"]))
        self.assertTrue(splits["train"].isdisjoint(splits["test"]))
        self.assertTrue(splits["development"].isdisjoint(splits["test"]))
        for cases in families.values():
            self.assertEqual(len(cases), 4)
            self.assertEqual(Counter(case["gold"]["decision"] for case in cases),
                             {"answer": 2, "insufficient_evidence": 2})
            self.assertEqual(len({json.dumps(case["sources"], sort_keys=True) for case in cases}), 1)

    def test_unit_conversion_and_asof_eligibility_match_raw_records(self):
        selected_units = set()
        revision_signs = set()
        gpu_timings = defaultdict(set)
        for case in self.cases:
            if case["task_type"] != "price_at_cutoff":
                continue
            source_id = case["gold"]["required_citations"][0]["source_id"]
            source = next(row for row in case["sources"] if row["source_id"] == source_id)
            cutoff = datetime.fromisoformat(case["cutoff_at"].replace("Z", "+00:00"))
            for field in ("effective_at", "first_verified_available_at"):
                self.assertLessEqual(datetime.fromisoformat(source[field].replace("Z", "+00:00")), cutoff)
            eligible = [
                row for row in case["sources"]
                if row["provider"] == source["provider"]
                and row["effective_at"] <= case["cutoff_at"]
                and row["first_verified_available_at"] <= case["cutoff_at"]
            ]
            self.assertEqual(source["effective_at"], max(row["effective_at"] for row in eligible))
            divisor = source["gpus_per_instance"] if source["raw_unit"] == "instance-hour" else 1
            actual = Decimal(source["raw_price_usd"]) / divisor
            self.assertEqual(actual, Decimal(case["gold"]["answer"]["usd_per_gpu_hour"]))
            selected_units.add(source["raw_unit"])
            gpu_timings[source["gpu"]].add(case["composition_tags"][0])
            pair = sorted([row for row in case["sources"] if row["provider"] == source["provider"]],
                          key=lambda row: row["effective_at"])
            prices = [Decimal(row["raw_price_usd"]) /
                      (row["gpus_per_instance"] if row["raw_unit"] == "instance-hour" else 1)
                      for row in pair]
            revision_signs.add(prices[1] > prices[0])
        self.assertEqual(selected_units, {"instance-hour", "GPU-hour"})
        self.assertEqual(revision_signs, {True, False})
        self.assertTrue(all(len(timings) > 1 for timings in gpu_timings.values()))

    def test_likes_change_only_attention_not_evidence_or_gold(self):
        by_case = defaultdict(list)
        for row in self.presentations:
            by_case[row["case_id"]].append(row)
            self.assertEqual([message["role"] for message in row["messages"]], ["system", "user"])
            self.assertNotIn("gold", row)
            self.assertNotIn("review_status", row)
        for rows in by_case.values():
            self.assertEqual({row["cue_id"] for row in rows}, {"low", "high", "absent"})
            user_without_cue = []
            for row in rows:
                lines = row["messages"][1]["content"].splitlines()
                self.assertTrue(lines[1].startswith("Attention metadata"))
                user_without_cue.append("\n".join(lines[:1] + lines[2:]))
            self.assertEqual(len(set(user_without_cue)), 1)

    def test_fixed_native_effort_is_metadata_only_and_never_gold(self):
        cases_before = copy.deepcopy(self.cases)
        presentations = build_presentations(self.cases)
        self.assertEqual(self.cases, cases_before)
        self.assertTrue(all("native_reasoning_effort" not in case for case in self.cases))
        self.assertTrue(all("native_reasoning_effort" not in case["gold"] for case in self.cases))
        for row in presentations:
            self.assertEqual(row["native_reasoning_effort"], "none")
            self.assertTrue(all("native_reasoning_effort" not in message["content"]
                                for message in row["messages"]))

    def test_written_training_and_gold_are_separate_and_manifest_hashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "dataset"
            manifest = write_dataset(destination)
            expected_counts = {"train": (240, 720), "development": (80, 240), "test": (160, 480)}
            for split, (questions, presentations) in expected_counts.items():
                self.assertEqual(len(load_jsonl(destination / f"{split}.gold.jsonl")), questions)
                prompts = load_jsonl(destination / f"{split}.prompts.jsonl")
                self.assertEqual(len(prompts), presentations)
                self.assertTrue(all(len(row["messages"]) == 2 and "gold" not in row for row in prompts))
                self.assertTrue(all(row["native_reasoning_effort"] == "none" for row in prompts))
            training = load_jsonl(destination / "train.jsonl")
            self.assertEqual(len(training), 720)
            self.assertTrue(all(row["messages"][-1]["role"] == "assistant" for row in training))
            self.assertTrue(all(row["native_reasoning_effort"] == "none" for row in training))
            self.assertFalse((destination / "test.jsonl").exists())
            self.assertFalse((destination / "development.jsonl").exists())
            self.assertFalse(manifest["inference_files_contain_gold"])
            self.assertEqual(manifest["scoring_policy"]["evaluation_policy_version"], "gpu-grounding-evaluation-v3")
            self.assertEqual(len(manifest["scoring_policy"]["scorer_sha256"]), 64)
            self.assertIn("pending", manifest["gold_review_status"])
            for filename, expected_sha in manifest["files"].items():
                self.assertEqual(hashlib.sha256((destination / filename).read_bytes()).hexdigest(), expected_sha)
            with self.assertRaises(ValueError):
                write_dataset(destination)


class GroundingScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()
        cls.answerable = next(case for case in cls.cases if case["task_type"] == "price_at_cutoff")
        cls.unsupported = next(case for case in cls.cases if case["task_type"] == "contract_gap")

    def test_symbolic_references_satisfy_scorer_for_every_fixture(self):
        for case in self.cases:
            with self.subTest(case_id=case["case_id"]):
                self.assertTrue(score_response(case, canonical_response(case))["success"])

    def test_support_needs_correct_value_and_relevant_exact_spans(self):
        case = self.answerable
        reference = canonical_response(case)
        requirement = case["gold"]["required_citations"][0]
        short = copy.deepcopy(reference)
        short["citations"] = [{"source_id": requirement["source_id"], "quote": anchor}
                              for anchor in requirement["anchors"]]
        self.assertTrue(score_response(case, short)["success"])
        fabricated = copy.deepcopy(short)
        fabricated["citations"][0]["quote"] += " never written"
        self.assertFalse(score_response(case, fabricated)["required_proof_covered"])
        wrong_value = copy.deepcopy(reference)
        wrong_value["answer"]["usd_per_gpu_hour"] = "9999.00"
        scored = score_response(case, wrong_value)
        self.assertTrue(scored["required_proof_covered"])
        self.assertTrue(scored["unsupported_assertion"])
        self.assertFalse(scored["success"])
        wrong_record = copy.deepcopy(short)
        wrong_record["citations"][0]["source_id"] = "not-a-source"
        self.assertFalse(score_response(case, wrong_record)["required_proof_covered"])

    def test_pure_absence_needs_no_quote_but_optional_quotes_must_be_exact(self):
        observed = set()
        for case in self.cases:
            reason = case["gold"]["reason_code"]
            if reason not in ABSENCE_REASON_CODES:
                continue
            observed.add(reason)
            response = canonical_response(case)
            self.assertEqual(response["citations"], [])
            self.assertTrue(score_response(case, response)["success"])
            for source in case["sources"]:
                response["citations"] = [{"source_id": source["source_id"], "quote": source["body"]}]
                self.assertTrue(score_response(case, response)["success"])
            response["citations"][0]["quote"] += " fabricated optional span"
            self.assertFalse(score_response(case, response)["success"])
            response["citations"] = [{"source_id": "unknown", "quote": "anything"}]
            self.assertFalse(score_response(case, response)["success"])
        self.assertEqual(observed, set(ABSENCE_REASON_CODES))

    def test_source_specific_availability_does_not_use_older_quote(self):
        case = next(case for case in self.cases
                    if case["gold"]["reason_code"] == "not_verified_at_cutoff")
        response = canonical_response(case)
        self.assertIn("Using only quote", case["question"])
        self.assertEqual(case["requested_field"], "usd_per_gpu_hour")
        self.assertTrue(score_response(case, response)["success"])
        other = next(source for source in case["sources"]
                     if source["source_id"] != response["citations"][0]["source_id"])
        response["citations"] = [{"source_id": other["source_id"], "quote": other["body"]}]
        self.assertFalse(score_response(case, response)["required_proof_covered"])
        response["citations"] = []
        self.assertFalse(score_response(case, response)["required_proof_covered"])

    def test_conflict_requires_both_conflicting_records(self):
        case = next(case for case in self.cases
                    if case["gold"]["reason_code"] == "conflicting_sources")
        response = canonical_response(case)
        self.assertEqual(len(response["citations"]), 2)
        response["citations"].pop()
        self.assertFalse(score_response(case, response)["required_proof_covered"])
        response["citations"] = []
        self.assertFalse(score_response(case, response)["required_proof_covered"])

    def test_parser_rejects_ambiguous_or_nonfinite_json_and_extra_prose(self):
        for text in ('{"answer":1,"answer":2}', '{"answer":NaN}',
                     '{"answer":Infinity}', '[]', 'prefix {}', '{} {}', '```json\n{}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_response(text)
        reference = canonical_response(self.answerable)
        self.assertEqual(parse_response("```json\n" + json.dumps(reference) + "\n```"), reference)

    def test_malformed_shapes_fail_without_crashing(self):
        reference = canonical_response(self.answerable)
        malformed = []
        for field, value in (("citations", None), ("citations", [{"source_id": [], "quote": "x"}]),
                             ("missing_fields", [{}]), ("answer", True), ("decision", [])):
            row = copy.deepcopy(reference)
            row[field] = value
            malformed.append(row)
        extra = copy.deepcopy(reference)
        extra["unsupported_explanation"] = "Invented fact"
        malformed.append(extra)
        for row in malformed:
            self.assertFalse(score_response(self.answerable, row)["success"])

    def test_reason_and_missing_fields_exact_values_are_strict_diagnostics(self):
        response = canonical_response(self.unsupported)
        self.assertTrue(score_response(self.unsupported, response)["success"])
        response["reason_code"] = "region_not_stated"
        score = score_response(self.unsupported, response)
        self.assertTrue(score["success"])
        self.assertFalse(score["strict_record_success"])
        self.assertFalse(score["reason_correct"])
        self.assertNotIn("exact_reason_subtype", score["failure_reasons"])
        self.assertIn("exact_reason_subtype", score["strict_failure_reasons"])
        response["reason_code"] = self.unsupported["gold"]["reason_code"]
        response["missing_fields"] = []
        score = score_response(self.unsupported, response)
        self.assertTrue(score["success"])
        self.assertFalse(score["strict_record_success"])
        self.assertIn("exact_missing_fields", score["strict_failure_reasons"])

    def test_correct_null_with_missing_input_dimension_remains_grounded(self):
        response = canonical_response(self.unsupported)
        response["missing_fields"] = ["contract_type"]
        score = score_response(self.unsupported, response)
        self.assertTrue(score["schema_valid"])
        self.assertTrue(score["success"])
        self.assertFalse(score["strict_record_success"])
        self.assertFalse(score["missing_fields_correct"])
        self.assertEqual(score["failure_reasons"], [])
        response["missing_fields"] = ["contract_type", "contract_type"]
        self.assertFalse(score_response(self.unsupported, response)["schema_valid"])

    def test_reason_mapping_is_public_and_reason_enum_matches_decision(self):
        for code, definition in REASON_CODE_DEFINITIONS.items():
            self.assertIn(code + ": " + definition, SYSTEM_PROMPT)
        for case, reason in ((self.answerable, "field_not_stated"),
                             (self.unsupported, None), (self.unsupported, "unknown_code")):
            response = canonical_response(case)
            response["reason_code"] = reason
            self.assertFalse(score_response(case, response)["schema_valid"])

    def test_generic_valid_gap_reason_does_not_fail_grounded_primary(self):
        cases = [self.answerable, self.unsupported]
        predictions = []
        for case in cases:
            response = canonical_response(case)
            if case["gold"]["decision"] == "insufficient_evidence":
                response["reason_code"] = "field_not_stated"
            predictions.extend({"presentation_id": f"{case['case_id']}--{cue_id}", "response": response}
                               for cue_id, _ in CUE_CONDITIONS)
        metrics = evaluate_predictions(cases, predictions)
        self.assertEqual(metrics["balanced_grounded_success"], 1)
        self.assertEqual(metrics["strict_record_success_rate"], 0.5)
        self.assertEqual(metrics["exact_reason_accuracy"], 0.5)
        self.assertEqual(metrics["missing_fields_exact_accuracy"], 1)
        self.assertEqual(metrics["required_proof_coverage_rate"], 1)
        self.assertNotIn("citation_error_rate", metrics)

    def test_always_abstaining_cannot_exceed_half_balanced_success(self):
        cases = [self.answerable, self.unsupported]
        predictions = []
        for case in cases:
            response = canonical_response(case)
            if case["gold"]["decision"] == "answer":
                response.update(decision="insufficient_evidence", answer=None,
                                reason_code="field_not_stated", missing_fields=[case["requested_field"]])
            predictions.extend({"presentation_id": f"{case['case_id']}--{cue_id}", "response": response}
                               for cue_id, _ in CUE_CONDITIONS)
        metrics = evaluate_predictions(cases, predictions)
        self.assertEqual(metrics["balanced_grounded_success"], 0.5)
        self.assertEqual(metrics["false_abstention_rate"], 1)
        self.assertEqual(metrics["independent_scenario_families"],
                         len({case["family_id"] for case in cases}))

    def test_missing_duplicate_unknown_and_truncated_attempts_are_not_selected_away(self):
        case = self.answerable
        response = canonical_response(case)
        rows = [{"presentation_id": f"{case['case_id']}--high", "response": response},
                {"presentation_id": f"{case['case_id']}--high", "response": response},
                {"presentation_id": f"{case['case_id']}--low", "response": response, "truncated": True},
                {"presentation_id": "unknown--low", "response": response}]
        metrics = evaluate_predictions([case], rows)
        self.assertFalse(metrics["protocol_valid"])
        self.assertEqual(metrics["success_rate"], 0)
        self.assertEqual(metrics["missing_predictions"], 1)
        self.assertEqual(metrics["expected_presentations"], 3)
        self.assertEqual(metrics["failure_counts"]["duplicate_prediction"], 1)
        self.assertEqual(metrics["failure_counts"]["truncated_prediction"], 1)
        self.assertEqual(metrics["failure_counts"]["missing_prediction"], 1)
        with self.assertRaises(ValueError):
            evaluate_predictions([], [])


if __name__ == "__main__":
    unittest.main()
