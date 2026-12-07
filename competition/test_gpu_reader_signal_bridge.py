"""Owned offline fixtures for the separate, review-pending candidate bridge."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition import gpu_reader_signal_bridge as bridge


def fixture():
    identity = {
        "provider": "OwnedCloud", "sku": "owned-h100-one", "gpu_model": "H100",
        "gpu_memory_gb": 80, "gpu_count": 1, "region": "owned-east",
        "contract": {"kind": "on_demand", "tenancy": "dedicated"},
    }
    text = "OwnedCloud advertises USD 2.50 per GPU-hour for this fictional dedicated H100 offer."
    source = {
        "source_id": "owned-source-1", "source_text": text, "content_sha256": bridge.sha_text(text),
        "identity": identity, "unit": bridge.PRICE_UNIT,
        "clocks": {
            "published_at": "2026-12-06T12:00:00Z", "first_observed_at": "2026-12-06T12:01:00Z",
            "retrieved_at": "2026-12-06T12:02:00Z", "available_at": "2026-12-06T12:03:00Z",
        },
        "rights_review": None,
    }
    source["collector_record_sha256"] = bridge.collector_record_sha256(source)
    response = {
        "decision": "answer", "answer": {bridge.PRICE_FIELD: 2.5},
        "citations": [{"source_id": "owned-source-1", "quote": "USD 2.50 per GPU-hour"}],
        "reason_code": None, "missing_fields": [],
    }
    prompt = "Owned test-only prompt; not a released inference recipe."
    prediction = {
        "presentation_id": "owned-bridge-1", "response": bridge.canonical_json(response),
        "error": None, "truncated": False, "protocol_valid": True, "finish_reason": "stop",
        "raw_text": bridge.canonical_json(response) + "<|return|>",
        "rendered_prompt_sha256": bridge.sha_text(prompt),
    }
    return {
        "schema_version": bridge.INPUT_SCHEMA, "requested_field": bridge.PRICE_FIELD,
        "target_identity": copy.deepcopy(identity), "unit": bridge.PRICE_UNIT,
        "information_cutoff": "2026-12-06T19:00:00Z", "max_source_age_seconds": 86400,
        "prediction_generated_at": "2026-12-06T19:01:00Z",
        "sources": [source], "rendered_prompt": prompt, "rendered_prompt_sha256": bridge.sha_text(prompt),
        "reader": {
            "model_id": "owned/mock-reader", "model_revision": "a" * 40,
            "model_frozen_at": "2026-12-05T00:00:00Z",
            "template_sha256": "b" * 64, "native_parser_sha256": "c" * 64,
            "adapter_weight_sha256": "d" * 64, "adapter_config_sha256": "e" * 64,
        },
        "prediction": prediction, "prediction_sha256": bridge.canonical_sha256(prediction),
    }


def change_response(value, update):
    response = json.loads(value["prediction"]["response"])
    update(response)
    value["prediction"]["response"] = bridge.canonical_json(response)
    value["prediction_sha256"] = bridge.canonical_sha256(value["prediction"])


def rehash_source(value, index=0):
    source = value["sources"][index]
    source["content_sha256"] = bridge.sha_text(source["source_text"])
    source["collector_record_sha256"] = bridge.collector_record_sha256(source)


class ReaderSignalBridgeTests(unittest.TestCase):
    def run_bridge(self, value):
        return bridge.bridge_json(bridge.canonical_json(value))

    def assert_rejected(self, value, code):
        result = self.run_bridge(value)
        self.assertEqual(result["status"], "candidate_review_pending")
        self.assertEqual(result["outcome"], "rejected")
        self.assertIsNone(result["candidate"])
        self.assertIn(code, {issue["code"] for issue in result["issues"]})
        self.assertIn("raw_input", result)
        return result

    def test_valid_literal_offsets_preserve_unknown_rights_and_no_qualification(self):
        value = fixture()
        before = copy.deepcopy(value)
        result = self.run_bridge(value)
        self.assertEqual(value, before)
        self.assertEqual(result["outcome"], "answer_candidate")
        self.assertEqual(result["status"], "candidate_review_pending")
        cite = result["literal_citations"][0]
        self.assertEqual(value["sources"][0]["source_text"][cite["start"]:cite["end"]], cite["quote"])
        self.assertEqual(result["candidate"]["model_claim"], {bridge.PRICE_FIELD: 2.5})
        self.assertIsNone(result["candidate"]["event_type"])
        self.assertIsNone(result["candidate"]["event_features"])
        self.assertEqual(result["semantic_entailment_review"], "unknown")
        self.assertIn("sources[0].rights_review", result["unknowns"])
        for forbidden in ("eligible_as_feature", "training_allowed", "semantic_review", "public_redistribution_approved"):
            self.assertNotIn(forbidden, result["candidate"])

    def test_abstention_stays_missing_and_retains_reason(self):
        value = fixture()
        change_response(value, lambda row: row.update(
            decision="insufficient_evidence", answer=None, citations=[],
            reason_code="missing_contract", missing_fields=[bridge.PRICE_FIELD],
        ))
        result = self.run_bridge(value)
        self.assertEqual(result["outcome"], "abstained")
        self.assertIsNone(result["candidate"])
        self.assertEqual(result["parsed_response"]["reason_code"], "missing_contract")

    def test_wrong_source_and_nonliteral_quotes(self):
        for field, replacement, code in (
            ("source_id", "absent", "unknown_cited_source"),
            ("quote", "USD 999 per GPU-hour", "citation_not_literal"),
        ):
            with self.subTest(field=field):
                value = fixture()
                change_response(value, lambda row, field=field, replacement=replacement: row["citations"][0].update({field: replacement}))
                self.assert_rejected(value, code)

    def test_ambiguous_and_duplicate_citations(self):
        value = fixture()
        value["sources"][0]["source_text"] += " Again USD 2.50 per GPU-hour."
        rehash_source(value)
        self.assert_rejected(value, "ambiguous_literal_span")
        value = fixture()
        change_response(value, lambda row: row["citations"].append(copy.deepcopy(row["citations"][0])))
        self.assert_rejected(value, "duplicate_citation")

    def test_duplicate_source_ids(self):
        value = fixture()
        value["sources"].append(copy.deepcopy(value["sources"][0]))
        self.assert_rejected(value, "duplicate_source_id")

    def test_hashes_bind_body_collector_prompt_and_prediction(self):
        cases = (
            (lambda row: row["sources"][0].update(source_text="changed"), "source_body_hash_mismatch_or_unknown"),
            (lambda row: row["sources"][0].update(rights_review={"caller_claim": "changed"}), "collector_record_hash_mismatch_or_unknown"),
            (lambda row: row.update(rendered_prompt="changed"), "rendered_prompt_hash_mismatch_or_unknown"),
            (lambda row: row["prediction"].update(raw_text="changed"), "prediction_hash_mismatch_or_unknown"),
        )
        for mutate, code in cases:
            with self.subTest(code=code):
                value = fixture()
                mutate(value)
                self.assert_rejected(value, code)

    def test_future_stale_regressed_and_incomplete_cited_clocks(self):
        cases = (
            ("available_at", "2026-12-06T19:02:00Z", "source_not_available_at_cutoff"),
            ("published_at", "2026-12-06T12:01:30Z", "source_clock_regression"),
            ("retrieved_at", None, "source_clock_missing_or_invalid"),
            ("published_at", "2026-12-06", "source_clock_missing_or_invalid"),
            ("published_at", "2026-12-06T12:00:00", "source_clock_missing_or_invalid"),
        )
        for field, replacement, code in cases:
            with self.subTest(field=field, replacement=replacement):
                value = fixture()
                value["sources"][0]["clocks"][field] = replacement
                rehash_source(value)
                self.assert_rejected(value, code)
        value = fixture()
        value["max_source_age_seconds"] = 60
        self.assert_rejected(value, "source_stale_under_declared_policy")

    def test_unit_and_contract_are_not_inferred_or_converted(self):
        value = fixture()
        value["sources"][0]["unit"] = "USD per instance-hour"
        rehash_source(value)
        self.assert_rejected(value, "source_unit_mismatch_or_unknown")
        value = fixture()
        value["sources"][0]["identity"]["contract"]["kind"] = "spot"
        rehash_source(value)
        self.assert_rejected(value, "source_target_contract_mismatch_or_unknown")
        value = fixture()
        value["target_identity"]["contract"] = {"kind": " unknown "}
        self.assert_rejected(value, "complete_target_identity_required")

    def test_unknown_metadata_retained_even_with_malformed_prediction(self):
        value = fixture()
        value["sources"][0].pop("clocks")
        value["sources"][0].pop("unit")
        value["sources"][0].pop("content_sha256")
        value["prediction"]["response"] = "not JSON"
        value["prediction_sha256"] = bridge.canonical_sha256(value["prediction"])
        result = self.assert_rejected(value, "invalid_response_schema_or_extra_model_assertions")
        self.assertIn("sources.owned-source-1.clocks.available_at", result["unknowns"])
        self.assertIn("sources.owned-source-1", result["unknowns"])
        self.assertIn("sources[0].unit", result["unknowns"])

    def test_valid_response_missing_source_hash_is_retained_not_a_crash(self):
        for name, code in (
            ("content_sha256", "source_body_hash_mismatch_or_unknown"),
            ("collector_record_sha256", "collector_record_hash_mismatch_or_unknown"),
        ):
            with self.subTest(name=name):
                value = fixture()
                value["sources"][0].pop(name)
                result = self.assert_rejected(value, code)
                self.assertEqual(result["literal_citations"], [])

    def test_model_cannot_assert_review_or_override_collector(self):
        value = fixture()
        change_response(value, lambda row: row.update(semantic_review={"verified": True}, eligible_as_feature=True))
        self.assert_rejected(value, "invalid_response_schema_or_extra_model_assertions")
        value = fixture()
        value["prediction"]["collector"] = {"unit": "USD per instance-hour", "verified": True}
        value["prediction_sha256"] = bridge.canonical_sha256(value["prediction"])
        result = self.run_bridge(value)
        self.assertEqual(result["candidate"]["unit"], bridge.PRICE_UNIT)
        self.assertEqual(result["semantic_entailment_review"], "unknown")

    def test_literal_presence_does_not_claim_entailment(self):
        value = fixture()
        change_response(value, lambda row: row["answer"].update({bridge.PRICE_FIELD: 999}))
        result = self.run_bridge(value)
        self.assertEqual(result["outcome"], "answer_candidate")
        self.assertEqual(result["semantic_entailment_review"], "unknown")

    def test_native_error_truncation_protocol_and_prompt_flags_fail_closed(self):
        for field, replacement, code in (
            ("error", "runtime error", "failed_or_unfinished_native_prediction"),
            ("truncated", True, "invalid_or_unknown_native_completion"),
            ("protocol_valid", False, "invalid_or_unknown_native_completion"),
            ("rendered_prompt_sha256", "f" * 64, "prediction_prompt_mismatch"),
        ):
            with self.subTest(field=field):
                value = fixture()
                value["prediction"][field] = replacement
                value["prediction_sha256"] = bridge.canonical_sha256(value["prediction"])
                self.assert_rejected(value, code)

    def test_reader_revision_artifact_and_clock_provenance(self):
        for revision in ("main", int("1" * 40)):
            with self.subTest(revision=revision):
                value = fixture()
                value["reader"]["model_revision"] = revision
                self.assert_rejected(value, "pinned_reader_identity_required")
        value = fixture()
        value["reader"]["adapter_config_sha256"] = None
        self.assert_rejected(value, "explicit_base_or_paired_adapter_hashes_required")
        value = fixture()
        value["reader"]["model_frozen_at"] = "2026-12-07T00:00:00Z"
        self.assert_rejected(value, "reader_or_prediction_clock_mismatch")
        value = fixture()
        value["prediction_generated_at"] = "2026-12-06T18:59:00Z"
        self.assert_rejected(value, "reader_or_prediction_clock_mismatch")

    def test_uncited_future_record_contaminates_declared_reader_packet(self):
        value = fixture()
        other = copy.deepcopy(value["sources"][0])
        other["source_id"] = "uncited-source"
        other["clocks"]["available_at"] = "2027-01-01T00:00:00Z"
        value["sources"].append(other)
        rehash_source(value, 1)
        result = self.assert_rejected(value, "source_not_available_at_cutoff")
        self.assertIn("uncited-source", result["raw_input"])

    def test_duplicate_fields_nonfinite_and_surrogate_json_rejected(self):
        for raw in ('{"schema_version":1,"schema_version":2}', '{"number":NaN}', '{"number":1e999}', '{"text":"\\ud800"}'):
            with self.subTest(raw=raw):
                result = bridge.bridge_json(raw)
                self.assertEqual(result["outcome"], "rejected")
                self.assertEqual(result["raw_input"], raw)
        value = fixture()
        value["prediction"]["response"] = '{"decision":"answer","decision":"insufficient_evidence"}'
        value["prediction_sha256"] = bridge.canonical_sha256(value["prediction"])
        self.assert_rejected(value, "invalid_response_schema_or_extra_model_assertions")

    def test_invalid_positive_numbers_and_schema_are_retained(self):
        for number in (False, 0, -1, "NaN", "Infinity", "1e999", [], {}):
            with self.subTest(number=number):
                value = fixture()
                change_response(value, lambda row, number=number: row["answer"].update({bridge.PRICE_FIELD: number}))
                self.assert_rejected(value, "positive_finite_requested_price_required")

    def test_size_bounds(self):
        result = bridge.bridge_json("x" * (bridge.MAX_INPUT_BYTES + 1))
        self.assertEqual(result["issues"][0]["code"], "input_size_exceeded")
        self.assertNotIn("raw_input", result)
        value = fixture()
        value["sources"][0]["source_text"] = "x" * (bridge.MAX_SOURCE_BYTES + 1)
        rehash_source(value)
        self.assert_rejected(value, "source_text_size_exceeded")

    def test_cli_retains_rejection_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "owned.json", root / "candidate.json"
            source.write_text(bridge.canonical_json(fixture()))
            command = [sys.executable, "-m", "competition.gpu_reader_signal_bridge", "--input", str(source), "--output", str(output)]
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(process.returncode, 0, process.stderr)
            original = output.read_bytes()
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(process.returncode, 2)
            self.assertEqual(output.read_bytes(), original)
            source.write_text("{invalid")
            rejected = root / "rejected.json"
            command[-1] = str(rejected)
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(process.returncode, 2)
            self.assertEqual(json.loads(rejected.read_text())["raw_input"], "{invalid")
            self.assertEqual(source.read_text(), "{invalid")


if __name__ == "__main__":
    unittest.main()
