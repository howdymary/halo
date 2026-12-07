"""Coverage tests exercise source vintages, labels and origin isolation."""

import copy
import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from competition import gpu_evidence_coverage as coverage
from competition.gpu_evidence_coverage import (
    build_coverage,
    build_origin_packets,
    canonical_digest,
    contract_id_for,
    evidence_claim_sha256,
    normalize_evidence,
    normalize_price,
    price_claim_sha256,
    validate_origin_packet,
    vintage_claim_sha256,
)


class GpuEvidenceCoverageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.now = "2026-12-07T12:00:00+00:00"
        self.identity = {
            "source_id": "provider-api", "provider": "example", "gpu_model": "H100-SXM",
            "sku_raw": "h100-sxm-80", "region": "us-east-1", "instrument_class": "on-demand",
            "pricing_tier": "standard", "gpu_count": 1, "gpu_memory_gb": 80,
            "statistic": "individual_contract_quote",
        }
        self.counter = 0

    def _body(self, content):
        self.counter += 1
        name = f"source-{self.counter}.json"
        raw = json.dumps({"body": content}).encode()
        (self.root / name).write_bytes(raw)
        return {
            "raw_file": name, "content_pointer": "/body", "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "raw_file_sha256": hashlib.sha256(raw).hexdigest(),
        }

    def _archive(self, row, captured):
        self.counter += 1
        name = f"receipt-{self.counter}.json"
        proof = json.dumps({"source_url": row["source_url"], "captured_at": captured, "body_sha256": row["content_sha256"]}).encode()
        (self.root / name).write_bytes(proof)
        row["vintage"] = {
            "basis": "verified_archive", "captured_at": captured, "content_sha256": row["content_sha256"],
            "proof_url": "https://archive.example.org/capture/" + str(self.counter),
            "proof_raw_file": name, "proof_sha256": hashlib.sha256(proof).hexdigest(),
        }
        row["vintage"]["review"] = {
            "verified": True, "method": "independent_review", "reviewed_at": self.now,
            "historical_access_verified": True, "claim_sha256": vintage_claim_sha256(row),
        }

    def _price(self, day="2026-10-01", value=2.0, *, archive=True):
        row = {
            "identity": copy.deepcopy(self.identity), "quote_at": day + "T18:00:00+00:00", "observed_at": self.now,
            "price": value, "unit": "USD/GPU-hour", "source_url": "https://prices.example.org/h100",
            **self._body(f"H100-SXM 80GB USD {value} per GPU-hour on {day}"),
            "rights": {"model_training": True, "public_redistribution": True},
        }
        if archive:
            self._archive(row, day + "T18:05:00+00:00")
        else:
            row["vintage"] = {"basis": "current_capture"}
        row["extraction_review"] = {
            "verified": True, "method": "structured_api_parser", "reviewed_at": self.now,
            "claim_sha256": price_claim_sha256(row),
        }
        return row

    def _evidence(self, *, archive=True, scope=None, family="event-1"):
        row = {
            "document_id": "evidence-" + str(self.counter), "source_url": "https://news.example.org/capacity",
            "published_at": "2026-09-30T12:00:00+00:00", "observed_at": self.now,
            "scope": scope or {"providers": ["example"], "gpu_models": ["H100-SXM"]},
            "source_kind": "news", "event_type": "capacity_announcement", "event_family_id": family,
            **self._body("Example provider announces more H100-SXM capacity."),
            "rights": {"model_training": True, "public_redistribution": True},
            "like_count": 999999, "follower_count": 1000000,
        }
        if archive:
            self._archive(row, "2026-09-30T12:05:00+00:00")
        else:
            row["vintage"] = {"basis": "current_capture"}
        text = "Example provider announces more H100-SXM capacity."
        row["supporting_quote_spans"] = [{"start": 0, "end": len(text), "text": text}]
        row["event_features"] = {"capacity_direction": "increase", "claim_status": "announcement"}
        row["semantic_review"] = {
            "verified": True, "method": "independent_review", "reviewed_at": self.now,
            "claim_sha256": evidence_claim_sha256(row),
        }
        return row

    def _origin(self, day="2026-10-01", split="train"):
        return {"origin_date": day, "cutoff_at": day + "T19:00:00+00:00", "split": split}

    def _normalize(self, prices, evidence):
        return (
            [normalize_price(row, now=self.now, raw_root=self.root) for row in prices],
            [normalize_evidence(row, now=self.now, raw_root=self.root) for row in evidence],
        )

    def test_legacy_date_only_prices_remain_descriptive_without_invented_clock(self):
        row = self._price()
        row["quote_at"] = "2026-10-01"
        row["vintage"] = {"basis": "unverified"}
        output = build_coverage([row], [], [self._origin()], as_of=self.now, audit_at=self.now, raw_root=self.root)
        self.assertEqual(output["contracts"][0]["descriptive_quote_days"], 1)
        self.assertEqual(output["summary"]["qualified_price_records"], 0)
        self.assertEqual(output["packets"], [])
        self.assertIsNone(output["normalized_prices"][0]["quote_at"])
        self.assertIn("quote_time_date_only", output["normalized_prices"][0]["quality_reasons"])

    def test_current_old_publication_and_provided_availability_are_not_historical(self):
        price, evidence = self._price(archive=False), self._evidence(archive=False)
        evidence["available_at"] = "2026-09-30T12:05:00+00:00"
        p, e = self._normalize([price], [evidence])
        self.assertEqual(e[0]["available_at"], self.now)
        self.assertEqual(p[0]["available_at"], self.now)
        output = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertEqual(output["packets"], [])
        self.assertEqual(output["summary"]["eligible_social_training_cases"], 0)
        self.assertFalse(p[0]["eligible_as_label"])

    def test_verified_archive_preserves_current_own_observation_and_allows_old_packet(self):
        p, e = self._normalize([self._price(), self._price("2026-10-08", 1.8)], [self._evidence()])
        output = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        packet = output["packets"][0]
        self.assertEqual(packet["history"][0]["observed_at"], self.now)
        self.assertEqual(packet["history"][0]["available_at"], "2026-10-01T18:05:00+00:00")
        self.assertEqual(packet["history"][0]["vintage_basis"], "verified_archive")
        self.assertEqual(packet["evidence"][0]["observed_at"], self.now)
        self.assertEqual(packet["evidence"][0]["event_type"], "capacity_announcement")
        self.assertEqual(packet["evidence"][0]["event_features"]["capacity_direction"], "increase")
        self.assertNotIn("truth", packet)
        self.assertEqual(output["forecast_cases"][2]["truth"]["price_usd_per_gpu_hour"], 1.8)
        self.assertTrue(output["forecast_cases"][2]["eligible_training"])
        validate_origin_packet(packet)

    def test_archive_last_modified_and_hash_alone_do_not_verify_public_access(self):
        row = self._price()
        row["vintage"]["review"].pop("historical_access_verified")
        normalized = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertFalse(normalized["eligible_as_feature"])
        self.assertIn("historical_public_access_not_verified", normalized["quality_reasons"])

    def test_body_and_archive_receipt_must_both_be_retained_and_match(self):
        row = self._price()
        (self.root / row["vintage"]["proof_raw_file"]).write_text("altered receipt")
        output = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertIn("archive_proof_hash_mismatch", output["quality_reasons"])
        self.assertFalse(output["eligible_as_label"])
        row = self._price()
        (self.root / row["raw_file"]).write_text('{"body":"altered source"}')
        output = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertIn("raw_file_hash_mismatch", output["quality_reasons"])

    def test_archive_attestation_cannot_be_reused_for_different_capture_date(self):
        row = self._evidence()
        row["vintage"]["captured_at"] = "2026-09-20T12:00:00+00:00"
        result = normalize_evidence(row, now=self.now, raw_root=self.root)
        self.assertFalse(result["eligible_as_feature"])
        self.assertIn("semantic_review_claim_mismatch", result["quality_reasons"])

    def test_source_claim_mutation_requires_new_review(self):
        row = self._price()
        row["price"] = 0.1
        output = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertFalse(output["eligible_as_feature"])
        self.assertIn("semantic_review_claim_mismatch", output["quality_reasons"])

    def test_event_facts_and_quote_spans_are_checked_and_bound_to_review(self):
        row = self._evidence()
        row["event_features"]["capacity_direction"] = "decrease"
        output = normalize_evidence(row, now=self.now, raw_root=self.root)
        self.assertFalse(output["eligible_as_feature"])
        self.assertIn("semantic_review_claim_mismatch", output["quality_reasons"])
        row = self._evidence()
        row["supporting_quote_spans"][0]["text"] = "A different claim."
        row["semantic_review"]["claim_sha256"] = evidence_claim_sha256(row)
        output = normalize_evidence(row, now=self.now, raw_root=self.root)
        self.assertFalse(output["eligible_as_feature"])
        self.assertIn("supporting_quote_span_invalid", output["quality_reasons"])

    def test_announced_future_effective_date_is_not_confused_with_availability(self):
        row = self._evidence()
        text = "Example provider announces more H100-SXM capacity from 2027-01-01."
        row.update(self._body(text))
        row["supporting_quote_spans"] = [{"start": 0, "end": len(text), "text": text}]
        row["effective_at"] = "2027-01-01"
        self._archive(row, "2026-09-30T12:05:00+00:00")
        row["semantic_review"]["claim_sha256"] = evidence_claim_sha256(row)
        output = normalize_evidence(row, now=self.now, raw_root=self.root)
        self.assertTrue(output["eligible_as_feature"])
        self.assertEqual(output["effective_at"], "2027-01-01")
        self.assertEqual(output["available_at"], "2026-09-30T12:05:00+00:00")

    def test_current_capture_without_publication_can_be_used_after_observation(self):
        row = self._evidence(archive=False)
        row.pop("published_at")
        normalized = normalize_evidence(row, now=self.now, raw_root=self.root)
        self.assertTrue(normalized["eligible_as_feature"])
        self.assertIsNone(normalized["published_at"])
        self.assertEqual(normalized["available_at"], self.now)

    def test_future_edits_and_engagement_do_not_enter_old_origin(self):
        price = self._price()
        news = self._evidence(archive=False)
        news["source_kind"] = "x"
        news["edit_history_tweet_ids"] = ["1", "2"]
        news["semantic_review"]["claim_sha256"] = evidence_claim_sha256(news)
        p, e = self._normalize([price], [news])
        output = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertEqual(output["packets"][0]["evidence"], [])
        exported = json.dumps(e)
        self.assertNotIn("999999", exported)
        self.assertNotIn("follower_count", exported)
        self.assertFalse(e[0]["engagement_features_exported"])

    def test_scope_matches_provider_and_gpu_and_requires_exact_price_contract(self):
        price = self._price()
        wrong = self._evidence(scope={"providers": ["different"], "gpu_models": ["H100-SXM"]})
        market = self._evidence(scope={"market_wide": True}, family="market-event")
        exact = self._evidence(scope={"contract_ids": ["other-contract"]}, family="wrong-offer")
        exact["event_type"] = "price_observation"
        exact["semantic_review"]["claim_sha256"] = evidence_claim_sha256(exact)
        p, e = self._normalize([price], [wrong, market, exact])
        output = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertEqual([row["evidence_id"] for row in output["packets"][0]["evidence"]], [market["document_id"]])

    def test_contract_hash_covers_region_contract_gpu_count_and_aggregation(self):
        for field, value in (("region", "eu-west-1"), ("instrument_class", "spot"), ("gpu_count", 8), ("statistic", "collector_day_median")):
            changed = copy.deepcopy(self.identity)
            changed[field] = value
            self.assertNotEqual(contract_id_for(changed), contract_id_for(self.identity))
        row = self._price()
        row["contract_id"] = "not-the-identity"
        result = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertIn("contract_id_identity_mismatch", result["quality_reasons"])

    def test_ambiguous_identity_is_not_exact_contract(self):
        row = self._price()
        row["identity"]["region"] = "unknown"
        output = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertIsNone(output["contract_id"])
        self.assertFalse(output["eligible_as_label"])

    def test_cpu_ram_bundle_affects_identity_without_changing_native_sku(self):
        first = copy.deepcopy(self.identity)
        second = copy.deepcopy(self.identity)
        first["resources"] = {"vcpus": 8, "ram_gb": 64}
        second["resources"] = {"vcpus": 16, "ram_gb": 128}
        self.assertEqual(first["sku_raw"], second["sku_raw"])
        self.assertNotEqual(contract_id_for(first), contract_id_for(second))

    def test_partial_contract_histories_remain_in_descriptive_coverage(self):
        row = self._price()
        row["identity"]["region"] = "unknown"
        output = build_coverage([row], [], [self._origin()], as_of=self.now, audit_at=self.now, raw_root=self.root)
        self.assertEqual(output["contracts"][0]["observations"], 1)
        self.assertFalse(output["contracts"][0]["identity_complete"])
        self.assertEqual(output["packets"], [])

    def test_first_vintage_selected_without_later_revision_substitution(self):
        origin, first, revised = self._price(), self._price("2026-10-08", 1.8), self._price("2026-10-08", 2.5)
        self._archive(revised, "2026-10-08T18:30:00+00:00")
        p, e = self._normalize([origin, revised, first], [self._evidence()])
        result = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertEqual(result["forecast_cases"][2]["truth"]["price_usd_per_gpu_hour"], 1.8)
        self.assertEqual(len(result["packets"][0]["history"]), 1)

    def test_label_remains_pending_until_target_day_ends(self):
        p, e = self._normalize([self._price(), self._price("2026-10-08", 1.8)], [self._evidence()])
        output = build_origin_packets(p, e, [self._origin()], as_of="2026-10-08T23:59:59+00:00")
        self.assertEqual(output["forecast_cases"][2]["label_status"], "future_truth_not_mature")
        self.assertIsNone(output["forecast_cases"][2]["truth"])
        output = build_origin_packets(p, e, [self._origin()], as_of="2026-10-09T00:00:00+00:00")
        self.assertEqual(output["forecast_cases"][2]["label_status"], "matured_verified_truth")

    def test_rights_are_separate_from_source_and_time_qualification(self):
        prices = [self._price(), self._price("2026-10-08", 1.8)]
        evidence = self._evidence()
        evidence["rights"] = {"model_training": False}
        p, e = self._normalize(prices, [evidence])
        self.assertTrue(e[0]["eligible_as_feature"])
        output = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertFalse(output["forecast_cases"][2]["eligible_training"])
        self.assertEqual(output["forecast_cases"][2]["training_exclusion"], "training_rights_not_approved")

    def test_duplicate_events_deduplicate_and_cross_split_families_quarantine(self):
        news = self._evidence()
        duplicate = copy.deepcopy(news)
        duplicate["document_id"] = "duplicate-news"
        duplicate["duplicate_cluster_id"] = "same-event"
        news["duplicate_cluster_id"] = "same-event"
        duplicate["semantic_review"]["claim_sha256"] = evidence_claim_sha256(duplicate)
        p, e = self._normalize([self._price(), self._price("2026-10-02")], [news, duplicate])
        one = build_origin_packets(p, e, [self._origin()], as_of=self.now)
        self.assertEqual(len(one["packets"][0]["evidence"]), 1)
        both = build_origin_packets(p, e, [self._origin(), self._origin("2026-10-02", "test")], as_of=self.now)
        self.assertEqual(both["summary"]["quarantined_cross_split_event_families"], ["event-1"])
        self.assertTrue(all(not packet["evidence"] for packet in both["packets"]))

    def test_protected_price_excluded_before_numeric_value_or_body_is_processed(self):
        result = build_coverage(
            [{"quote_at": "2026-11-08", "price": "DO NOT PROCESS", "raw_file": "missing"}],
            [], [], as_of=self.now, audit_at=self.now, raw_root=self.root,
        )
        self.assertEqual(result["summary"]["normalization_errors"], {"protected_observation_excluded": 1})
        self.assertEqual(result["normalized_prices"], [])
        self.assertNotIn("DO NOT PROCESS", json.dumps(result))

    def test_protected_future_target_not_exported_or_resolved(self):
        p, e = self._normalize([self._price("2026-11-01")], [self._evidence()])
        output = build_origin_packets(p, e, [self._origin("2026-11-01")], as_of=self.now)
        self.assertEqual(output["forecast_cases"][2]["label_status"], "protected_target_excluded")
        self.assertIsNone(output["forecast_cases"][2]["truth"])

    def test_packet_hash_and_future_timestamp_tampering_are_rejected(self):
        p, e = self._normalize([self._price()], [self._evidence()])
        packet = build_origin_packets(p, e, [self._origin()], as_of=self.now)["packets"][0]
        changed = copy.deepcopy(packet)
        changed["history"][0]["price_usd_per_gpu_hour"] = 0.1
        with self.assertRaisesRegex(ValueError, "packet_hash_mismatch"):
            validate_origin_packet(changed)
        changed = copy.deepcopy(packet)
        changed["history"][0]["available_at"] = "2026-10-02T00:00:00+00:00"
        changed["packet_sha256"] = canonical_digest({key: value for key, value in changed.items() if key != "packet_sha256"})
        with self.assertRaisesRegex(ValueError, "packet_history_after_cutoff"):
            validate_origin_packet(changed)

    def test_nested_gold_fields_cannot_be_smuggled_into_packets(self):
        p, e = self._normalize([self._price()], [self._evidence()])
        packet = build_origin_packets(p, e, [self._origin()], as_of=self.now)["packets"][0]
        packet["evidence"][0]["scope"]["reviewer_notes"] = {"future_price": 0.1}
        packet["packet_sha256"] = canonical_digest({key: value for key, value in packet.items() if key != "packet_sha256"})
        with self.assertRaisesRegex(ValueError, "packet_contains_gold_or_review_fields"):
            validate_origin_packet(packet)

    def test_binary_sources_are_checked_without_parsing_or_rewriting_them(self):
        row = self._price()
        raw = b"PAR1 retained binary source PAR1"
        (self.root / "source.parquet").write_bytes(raw)
        row.update(raw_file="source.parquet", content_pointer="", content_encoding="bytes", content_sha256=hashlib.sha256(raw).hexdigest(), raw_file_sha256=hashlib.sha256(raw).hexdigest())
        self._archive(row, "2026-10-01T18:05:00+00:00")
        row["extraction_review"]["claim_sha256"] = price_claim_sha256(row)
        self.assertTrue(normalize_price(row, now=self.now, raw_root=self.root)["eligible_as_feature"])

    def test_binary_hash_cache_avoids_rereads_and_invalidates_same_size_replacement(self):
        row = self._price()
        raw = b"PAR1 retained binary source A PAR1"
        source = (self.root / "cached-source.parquet").resolve()
        source.write_bytes(raw)
        row.update(raw_file=source.name, content_pointer="", content_encoding="bytes", content_sha256=hashlib.sha256(raw).hexdigest(), raw_file_sha256=hashlib.sha256(raw).hexdigest())
        self._archive(row, "2026-10-01T18:05:00+00:00")
        row["extraction_review"]["claim_sha256"] = price_claim_sha256(row)
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", autospec=True, side_effect=read_bytes) as reads:
            self.assertTrue(normalize_price(row, now=self.now, raw_root=self.root)["eligible_as_feature"])
            self.assertTrue(normalize_price(row, now=self.now, raw_root=self.root)["eligible_as_feature"])
            self.assertEqual(sum(Path(call.args[0]).resolve() == source for call in reads.call_args_list), 1)
        before = source.stat()
        source.write_bytes(raw.replace(b"source A", b"source B"))
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        normalized = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertFalse(normalized["eligible_as_feature"])
        self.assertIn("raw_file_hash_mismatch", normalized["quality_reasons"])

    def test_batch_source_signature_checks_scale_with_files_instead_of_rows(self):
        rows = [self._price(archive=False), self._price("2026-10-02", archive=False)]
        with patch.object(coverage, "_file_signature", wraps=coverage._file_signature) as checks:
            output = build_coverage(rows * 25, [], [], as_of=self.now, audit_at=self.now, raw_root=self.root)
        self.assertEqual(len(output["normalized_prices"]), 50)
        self.assertTrue(all(row["eligible_as_feature"] for row in output["normalized_prices"]))
        # Initial identity, post-body read, post-content read and final identity checks per source.
        self.assertLessEqual(checks.call_count, 8)
        self.assertGreaterEqual(checks.call_count, 4)

    def test_batch_aborts_if_retained_source_changes_after_a_cached_normalization(self):
        row = self._price(archive=False)
        source = self.root / row["raw_file"]
        initial = source.stat()
        calls = 0

        def normalize_then_change(*args, **kwargs):
            nonlocal calls
            result = normalize_price(*args, **kwargs)
            calls += 1
            if calls == 1:
                source.write_bytes(source.read_bytes().replace(b"USD", b"BAD"))
                os.utime(source, ns=(initial.st_atime_ns, initial.st_mtime_ns))
            return result

        with (
            patch.object(coverage, "normalize_price", side_effect=normalize_then_change),
            self.assertRaisesRegex(ValueError, "retained_inputs_changed_during_batch"),
        ):
            build_coverage([row, row], [], [], as_of=self.now, audit_at=self.now, raw_root=self.root)
        self.assertEqual(calls, 2)

    def test_missing_days_and_positive_prices_are_reported_independently(self):
        rows = [self._price("2026-10-01"), self._price("2026-10-03", 1.9)]
        rows[0]["vintage"] = {"basis": "unverified"}
        output = build_coverage(rows, [], [], as_of=self.now, audit_at=self.now, raw_root=self.root)
        self.assertEqual(output["contracts"][0]["missing_date_sample"], ["2026-10-02"])
        self.assertEqual(output["contracts"][0]["descriptive_quote_days"], 2)
        self.assertEqual(output["contracts"][0]["qualified_feature_observations"], 1)

    def test_naive_clock_nonfinite_price_and_traversal_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "timestamp_requires_timezone"):
            normalize_price(self._price(), now=datetime(2026, 12, 7), raw_root=self.root)
        for value in (0, -1, True, float("inf")):
            row = self._price()
            row["price"] = value
            if value == float("inf"):
                row.pop("extraction_review")
                with self.assertRaises(ValueError):
                    normalize_price(row, now=self.now, raw_root=self.root)
            else:
                output = normalize_price(row, now=self.now, raw_root=self.root)
                self.assertFalse(output["eligible_as_feature"])
                self.assertIn("price_not_positive_finite", output["quality_reasons"])
        row = self._price()
        row["raw_file"] = "../private.json"
        output = normalize_price(row, now=self.now, raw_root=self.root)
        self.assertIn("retained_body_unreadable", output["quality_reasons"])


if __name__ == "__main__":
    unittest.main()
