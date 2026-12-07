"""Test bounded collection, source contracts, stale snapshots and nonbackdated evidence ingestion."""

import copy
import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from competition import gpu_social_collection as collection
from competition.gpu_evidence_coverage import canonical_digest


def permission(
    offers: int = 617,
    checked: str = "2027-01-01",
    unit: str = "USD per GPU-hour",
    license_url: str = "https://creativecommons.org/licenses/by/4.0/",
    definition: str | None = None,
) -> bytes:
    definition = (
        definition
        or "A price is per GPU. Where a provider sells only whole nodes, min_gpus gives the smallest node; where no node size is published, the field is absent rather than assumed to be one."
    )
    dataset = {"@type": "Dataset", "variableMeasured": unit, "license": license_url, "dateModified": checked}
    return (
        "<html><head><script type='application/ld+json'>"
        + json.dumps(dataset)
        + "</script></head><body><p>"
        + str(offers)
        + " offers checked "
        + checked
        + "</p><p>"
        + definition
        + "</p></body></html>"
    ).encode()


def payloads() -> dict:
    return {
        "permission": permission(),
        "health": {
            "snapshot_date": "2027-01-01",
            "generated_at": "2027-01-01T17:26:00+00:00",
            "provider_freshness": {
                "provider-a": {
                    "status": "current",
                    "last_verified": "2027-01-01T17:25:00+00:00",
                    "prices_paused": False,
                }
            },
        },
        "latest": {
            "date": "2027-01-01",
            "generated_at": "2027-01-01T17:26:00+00:00",
            "offers": [
                {
                    "provider": "provider-a",
                    "gpu": "h100-sxm",
                    "vram_gb": 80,
                    "usd_hr": 2.5,
                    "kind": "on-demand",
                    "region": "us-east",
                    "min_gpus": 8,
                    "gpu_count_reported": True,
                    "instance": "H100 SXM node",
                    "vcpus": 32,
                    "ram_gib": 512,
                    "commitment": "hourly",
                    "source_url": "https://provider.example.com/prices",
                    "fetched_at": "2027-01-01T17:25:00+00:00",
                    "availability": "unavailable",
                }
            ],
        },
    }


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = datetime(2027, 1, 1, 17, 30, tzinfo=UTC)
        self.sources = payloads()
        proof = self.root / collection.STUDY_ID / "source-proofs/permission.html"
        proof.parent.mkdir(parents=True)
        proof.write_bytes(self.sources["permission"])
        self.review = {
            "verified": True,
            "unit": "USD/GPU-hour",
            "min_gpus_semantics": "minimum_reported_contract_allocation",
            "contract_sha256": canonical_digest(collection.permission_contract(self.sources["permission"])),
            "initial_permission_raw_file": "source-proofs/permission.html",
            "initial_permission_body_sha256": hashlib.sha256(self.sources["permission"]).hexdigest(),
            "reviewed_at": "2027-01-01T16:00:00+00:00",
            "model_training": True,
            "public_redistribution": True,
        }

    def fetch(self, url, **kwargs):
        name = next(name for name, expected in collection.PUBLIC_URLS.items() if url == expected)
        value = self.sources[name]
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        return {
            "url": url,
            "requested_at": self.now.isoformat(),
            "observed_at": self.now.isoformat(),
            "http_status": 200,
            "headers": {"Content-Type": "text/html" if name == "permission" else "application/json"},
            "body": raw,
        }

    def collect(self, review=None):
        with (
            patch.object(collection, "_clock", return_value=self.now),
            patch.object(collection, "fetch_public", side_effect=self.fetch),
        ):
            return collection.collect_public_snapshot(
                self.root, stop_at="2027-02-01T00:00:00+00:00", unit_review=self.review if review is None else review
            )

    def test_url_allowlist_rejects_credentials_queries_private_hosts_and_redirects(self):
        for url in (
            "http://gpurentalprices.com/api/latest.json",
            "https://127.0.0.1/api/latest.json",
            "https://gpurentalprices.com/api/latest.json?key=secret",
            "https://attacker.example.com/api/latest.json",
            "https://user:pass@gpurentalprices.com/data",
        ):
            with self.assertRaises(ValueError):
                collection.validate_public_url(url)
        with self.assertRaises(ValueError):
            collection._AllowedRedirect().redirect_request(
                None, None, 302, "redirect", {}, "https://attacker.example.com/data"
            )

    def test_http_response_byte_limit_is_checked_before_body_read(self):
        response = MagicMock()
        response.headers = {"Content-Length": "4096"}
        opener = MagicMock()
        opener.open.return_value = response
        with (
            patch.object(collection.urllib.request, "build_opener", return_value=opener),
            self.assertRaisesRegex(ValueError, "byte limit"),
        ):
            collection.fetch_public(collection.PUBLIC_URLS["latest"], max_bytes=128, timeout_seconds=1)
        response.read.assert_not_called()

    def test_collection_stops_before_network_or_filesystem_activity(self):
        with (
            patch.object(collection, "_clock", return_value=self.now),
            patch.object(collection, "fetch_public") as fetch,
        ):
            result = collection.collect_public_snapshot(self.root, stop_at=self.now.isoformat())
        self.assertEqual(result["status"], "stopped")
        fetch.assert_not_called()
        self.assertFalse((self.root / collection.STUDY_ID / "captures").exists())

    def test_fresh_index_uses_capture_clock_and_keeps_unavailable_advertised_quote(self):
        result = self.collect()
        self.assertEqual(result["eligible_price_rows"], 1)
        price = result["prices"][0]
        self.assertTrue(price["eligible_as_label"])
        self.assertEqual(price["price_usd_per_gpu_hour"], 2.5)
        self.assertEqual(price["quote_at"], self.now.isoformat())
        self.assertEqual(price["provider_checked_at"], "2027-01-01T17:25:00+00:00")
        self.assertEqual(price["availability"], "unavailable")
        self.assertEqual(price["identity"]["gpu_count"], 8)
        self.assertEqual(price["identity"]["statistic"], "index_observed_advertised_configuration_quote")
        self.assertEqual(result["raw_price_candidates"][0]["price"], 2.5)
        directory = Path(result["capture_dir"])
        for receipt in result["receipts"].values():
            self.assertEqual(
                hashlib.sha256((directory / receipt["raw_file"]).read_bytes()).hexdigest(), receipt["body_sha256"]
            )

    def test_stale_snapshot_and_provider_checks_remain_descriptive(self):
        self.sources["latest"]["date"] = "2026-12-30"
        self.sources["latest"]["offers"][0]["fetched_at"] = "2026-12-30T17:25:00+00:00"
        self.sources["health"]["snapshot_date"] = "2026-12-30"
        result = self.collect()
        self.assertEqual(result["price_rows"], 1)
        self.assertEqual(result["eligible_price_rows"], 0)
        self.assertFalse(result["prices"][0]["eligible_as_label"])
        self.assertIn("source_snapshot_not_current_utc_day", result["snapshot_quality_reasons"])
        self.assertIn("provider_check_not_same_utc_day", result["prices"][0]["collector_quality_reasons"])

    def test_missing_provider_clock_is_audited_without_losing_the_price_row(self):
        self.sources["latest"]["offers"][0]["fetched_at"] = None
        self.sources["health"]["provider_freshness"] = None
        result = self.collect()
        self.assertEqual(result["price_rows"], 1)
        self.assertEqual(result["eligible_price_rows"], 0)
        self.assertIn("provider_check_clock_invalid", result["prices"][0]["collector_quality_reasons"])

    def test_mutated_health_body_and_outside_capture_paths_are_rejected(self):
        result = self.collect()
        directory = Path(result["capture_dir"])
        health_path = directory / result["receipts"]["health"]["raw_file"]
        health_path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "receipt hash"):
            collection.normalize_current_prices(directory, result["receipts"], self.review)
        bad_receipts = copy.deepcopy(result["receipts"])
        bad_receipts["latest"]["raw_file"] = "../secret.json"
        with self.assertRaisesRegex(ValueError, "outside its capture"):
            collection.normalize_current_prices(directory, bad_receipts, self.review)

    def test_volatile_permission_date_and_offer_counts_preserve_review(self):
        self.sources["permission"] = permission(offers=9999, checked="2027-01-01")
        result = self.collect()
        self.assertEqual(result["eligible_price_rows"], 1)
        self.assertNotEqual(
            result["receipts"]["permission"]["body_sha256"], self.review["initial_permission_body_sha256"]
        )

    def test_unit_license_and_minimum_definition_changes_fail_closed(self):
        variants = [
            permission(unit="USD per node-hour"),
            permission(license_url="https://example.com/restricted"),
            permission(
                definition="A price is per GPU. min_gpus is now a recommendation instead of a reported contract quantity."
            ),
        ]
        for index, changed in enumerate(variants):
            self.sources["permission"] = changed
            self.now = self.now.replace(microsecond=index + 1)
            result = self.collect()
            self.assertEqual(result["eligible_price_rows"], 0)
            self.assertIn("unit_and_minimum_allocation_contract_review_missing", result["snapshot_quality_reasons"])

    def test_missing_region_or_reported_count_is_never_assumed(self):
        second = copy.deepcopy(self.sources["latest"]["offers"][0])
        second.pop("region")
        self.sources["latest"]["offers"].append(second)
        first = self.sources["latest"]["offers"][0]
        first["gpu_count_reported"] = False
        result = self.collect()
        self.assertEqual(result["price_rows"], 2)
        self.assertEqual(result["eligible_price_rows"], 0)
        self.assertIsNone(result["prices"][0]["identity"]["gpu_count"])
        self.assertIn("identity_incomplete", result["prices"][1]["quality_reasons"])

    def test_resource_and_commitment_variants_have_distinct_contract_ids(self):
        second = copy.deepcopy(self.sources["latest"]["offers"][0])
        second["ram_gib"] = 1024
        second["commitment"] = "one-year"
        self.sources["latest"]["offers"].append(second)
        result = self.collect()
        self.assertEqual(result["eligible_price_rows"], 2)
        self.assertNotEqual(result["prices"][0]["contract_id"], result["prices"][1]["contract_id"])

    def test_missing_or_modified_retained_permission_proof_is_rejected(self):
        proof = self.root / collection.STUDY_ID / self.review["initial_permission_raw_file"]
        proof.write_bytes(permission(unit="USD per node-hour"))
        result = self.collect()
        self.assertEqual(result["eligible_price_rows"], 0)

    def test_external_x_batch_retains_raw_response_and_never_backdates_availability(self):
        payload = {
            "retrieved_at": "2001-01-01T00:00:00+00:00",
            "data": [
                {
                    "id": "1234567890123456789",
                    "text": "GPU cloud pricing and available H100 capacity were discussed in this public post.",
                    "url": "https://x.com/provider/status/1234567890123456789",
                    "created_at": "2020-01-01T00:00:00+00:00",
                }
            ],
        }
        before = datetime.now(UTC)
        result = collection.ingest_external_batch(self.root, payload, source_kind="x")
        wrapper = json.loads(Path(result["raw_file"]).read_text())
        rows = [json.loads(line) for line in Path(result["candidate_index"]).read_text().splitlines()]
        self.assertGreaterEqual(datetime.fromisoformat(wrapper["first_observed_at"]), before)
        self.assertEqual(wrapper["reported_collector_metadata"]["retrieved_at"], payload["retrieved_at"])
        self.assertTrue(all(datetime.fromisoformat(row["available_at"]) >= before for row in rows))
        self.assertFalse(result["historical_vintage_verified"])
        self.assertEqual(result["supervised_examples"], 0)

    def test_external_ingestion_rejects_credentials_and_oversized_batches(self):
        with self.assertRaisesRegex(ValueError, "credentials"):
            collection.ingest_external_batch(
                self.root, {"request": {"headers": {"Authorization": "secret"}}}, source_kind="x"
            )
        with self.assertRaisesRegex(ValueError, "byte limit"):
            collection.ingest_external_batch(self.root, {"body": "x" * 100}, source_kind="news", max_bytes=32)

    def test_external_x_checks_actual_creation_bounds_and_preserves_quarantined_raw(self):
        posts = [{
            "id": str(1234567890123456780 + index), "authorUsername": "gpu_provider",
            "url": "https://x.com/gpu_provider/status/" + str(1234567890123456780 + index),
            "text": "H100 GPU cloud rental pricing and capacity are available in this public source.",
            "createdUtc": datetime(2027, 1, day, hour, tzinfo=UTC).timestamp(),
        } for index, (day, hour) in enumerate(((1, 12), (2, 0), (1, 20)))]
        payload = {"request": {"options": {"query": "H100 since:2027-01-01 until:2027-01-02"}},
                   "response": {"data": {"alexandria": [{"data": {"output": {"data": {"items": posts}}}}]}}}
        before = datetime.now(UTC)
        with patch.object(collection, "_clock", return_value=self.now):
            result = collection.ingest_external_batch(self.root, payload, source_kind="x")
        rows = [json.loads(line) for line in Path(result["candidate_index"]).read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(row["record_kind"] == "request_filter_quarantined" for row in rows), 2)
        self.assertEqual(result["query_interval_audit"]["record_statuses"]["within_requested_interval"], 1)
        self.assertIn("items", Path(result["raw_file"]).read_text())
        self.assertTrue(all(datetime.fromisoformat(row["available_at"]) >= before for row in rows))

    def test_invalid_x_interval_is_quarantined(self):
        payload = {"request": {"options": {"query": "H100 since:2027-02-30 until:2027-02-01"}},
                   "data": [{"id": "1234567890123456789", "text": "H100 GPU rental price and capacity context.",
                             "created_at": "2027-01-01T12:00:00+00:00"}]}
        with patch.object(collection, "_clock", return_value=self.now):
            result = collection.ingest_external_batch(self.root, payload, source_kind="x")
        rows = [json.loads(line) for line in Path(result["candidate_index"]).read_text().splitlines()]
        self.assertTrue(rows)
        self.assertTrue(all(row["record_kind"] == "request_filter_quarantined" for row in rows))

    def test_ambiguous_multiquery_batch_fails_closed(self):
        payload = {"request": {"calls": [{"options": {"query": "H100"}}, {"options": {"query": "A100"}}]},
                   "data": [{"id": "1234567890123456789", "url": "https://x.com/provider/status/1234567890123456789", "text": "H100 GPU rental pricing and capacity context.",
                             "created_at": "2027-01-01T12:00:00+00:00"}]}
        with patch.object(collection, "_clock", return_value=self.now):
            result = collection.ingest_external_batch(self.root, payload, source_kind="x")
        rows = [json.loads(line) for line in Path(result["candidate_index"]).read_text().splitlines()]
        self.assertTrue(all(row["query_bounds_status"] == "invalid_requested_interval" for row in rows))

    def test_empty_x_search_is_not_misreported_as_a_post_date_violation(self):
        payload = {"request": {"options": {"query": "H100 since:2027-01-01 until:2027-01-02"}},
                   "response": {"data": {"alexandria": [{"data": {"output": {"data": {"items": []}}}}]}}}
        result = collection.ingest_external_batch(self.root, payload, source_kind="x")
        self.assertEqual(result["query_interval_audit"]["record_statuses"], {"not_an_x_post_record": 1})


if __name__ == "__main__":
    unittest.main()
