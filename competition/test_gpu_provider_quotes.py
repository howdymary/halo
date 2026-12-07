"""Guard native quote identity, time, ambiguity, intake bounds and panel isolation."""

import copy
import gzip
import hashlib
import json
import tempfile
import unittest
import urllib.parse
from pathlib import Path

from competition import gpu_provider_quotes as quotes


def receipt(url=None):
    return {
        "url": url or quotes.azure_url(),
        "requested_at": "2026-12-07T17:30:00+00:00",
        "observed_at": "2026-12-07T17:30:01+00:00",
        "raw_file": "raw/hash.bin",
        "body_sha256": "a" * 64,
        "decoded_file": "decoded/hash.json",
        "decoded_body_sha256": "b" * 64,
    }


def azure_item(**changes):
    item = {
        "currencyCode": "USD",
        "tierMinimumUnits": 0,
        "retailPrice": 3.673,
        "unitPrice": 3.673,
        "armRegionName": "eastus",
        "effectiveStartDate": "2022-06-01T00:00:00Z",
        "meterId": "meter-a",
        "meterName": "NC24ads_A100_v4",
        "productId": "product-a",
        "skuId": "sku-a",
        "productName": "NCads A100 v4 Series Linux",
        "skuName": "Standard_NC24ads_A100_v4",
        "serviceName": "Virtual Machines",
        "unitOfMeasure": "1 Hour",
        "type": "Consumption",
        "isPrimaryMeterRegion": True,
        "armSkuName": "Standard_NC24ads_A100_v4",
        "savingsPlan": [{"retailPrice": 1.0, "unitPrice": 1.0, "term": "3 Years"}],
    }
    return {**item, **changes}


def aws_payload():
    return {
        "manifest": {
            "serviceId": "ec2",
            "currencyCode": "USD",
            "source": "ec2-ondemand-without-sec-sel",
            "hawkFilePublicationDate": "2026-12-03T19:01:39Z",
        },
        "regions": {
            quotes.AWS_LOCATION: {
                "p5 48xlarge Linux": {
                    "rateCode": "sku.term.rate",
                    "price": "55.0400000000",
                    "Location": quotes.AWS_LOCATION,
                    "Instance Type": "p5.48xlarge",
                    "Operating System": "Linux",
                    "plc:OperatingSystem": "Linux",
                    "Pre Installed S/W": "NA",
                    "License Model": "No License required",
                    "vCPU": "192",
                    "Memory": "2048 GiB",
                }
            }
        },
    }


def response(payload, url):
    return {
        "url": url,
        "requested_at": "2026-12-07T17:30:00+00:00",
        "observed_at": "2026-12-07T17:30:01+00:00",
        "http_status": 200,
        "headers": {"Content-Type": "application/json"},
        "complete": True,
        "body": json.dumps(payload).encode(),
    }


def lium_item(**changes):
    return {
        "id": "node-owned-fixture-a",
        "gpu_model": "H100 80GB HBM3",
        "gpu_count": 8,
        "available_gpu_count": 8,
        "available_now": True,
        "price_per_gpu_hour": 0.55,
        "price_per_node_hour": 4.4,
        "min_rentable_gpu_count": 4,
        "gpu_memory_gb": 80,
        "cpu_count": 192,
        "ram_gb": 2048,
        "disk_gb": 3800,
        "cpu_model": "Fictional CPU",
        "disk_type": "nvme",
        "tier": "secure",
        "country_code": "US",
        "region": "VA",
        "city": "Ashburn",
        "rent_url": "https://lium.io/browse-pods/node-owned-fixture-a",
        "last_verified_at": "2026-11-01T00:00:00Z",
        **changes,
    }


def lium_payload(nodes=None, **changes):
    nodes = [lium_item()] if nodes is None else nodes
    return {"generated_at": "2026-12-07T17:30:00Z", "count": len(nodes), "nodes": nodes, **changes}


class ProviderQuotesTests(unittest.TestCase):
    def test_exact_filter_survives_encoding_and_continuation(self):
        url = quotes.azure_url()
        quotes.validate_source_url(url)
        self.assertEqual(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["$filter"], [quotes.AZURE_FILTER])
        quotes.validate_source_url(url.replace("prices.azure.com/", "prices.azure.com:443/") + "&%24skip=1000")

    def test_unsafe_or_broadened_continuation_rejected(self):
        for url in (
            "https://evil.invalid/api/retail/prices",
            "http://prices.azure.com/api/retail/prices",
            quotes.azure_url() + "&%24filter=other",
            quotes.azure_url() + "&%24skip=2000",
            quotes.azure_url().replace("eastus", "westus"),
            quotes.azure_url() + "#fragment",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                quotes.validate_source_url(url)

    def test_native_hourly_price_is_not_divided_or_forecast_qualified(self):
        row = quotes.parse_azure({"Items": [azure_item()]}, receipt())[0]
        self.assertEqual(row["native_price"], "3.673")
        self.assertEqual(row["native_unit"], "1 Hour")
        self.assertTrue(row["native_on_demand_candidate"])
        self.assertIsNone(row["gpu_count"])
        self.assertIsNone(row["price_usd_per_gpu_hour"])
        self.assertFalse(row["eligible_as_feature"])
        self.assertFalse(row["eligible_as_label"])
        self.assertFalse(row["savings_plan_prices_used"])
        self.assertEqual(row["available_at"], receipt()["observed_at"])
        self.assertNotEqual(row["available_at"], row["effective_start_at"])

    def test_price_changes_preserve_contract_identity(self):
        a = quotes.parse_azure({"Items": [azure_item()]}, receipt())[0]
        b = quotes.parse_azure({"Items": [azure_item(retailPrice=4, unitPrice=4)]}, receipt())[0]
        self.assertEqual(a["contract_candidate_id"], b["contract_candidate_id"])
        self.assertNotEqual(a["content_sha256"], b["content_sha256"])

    def test_explicit_exclusions_block_on_demand_candidate(self):
        variants = (
            {"meterName": "NC24ads_A100_v4 Spot"},
            {"skuName": "Standard_NC24ads_A100_v4 Low Priority"},
            {"productName": "NCads A100 v4 Series Windows"},
            {"type": "DevTestConsumption"},
            {"unitOfMeasure": "1 Second"},
            {"currencyCode": "EUR"},
            {"retailPrice": 0},
            {"unitPrice": 1.0},
            {"tierMinimumUnits": 1},
            {"isPrimaryMeterRegion": False},
            {"effectiveStartDate": "2027-01-01T00:00:00Z"},
            {"effectiveEndDate": "2026-01-01T00:00:00Z"},
            {"reservationTerm": "3 Years"},
            {"meterId": None},
        )
        for changes in variants:
            with self.subTest(changes=changes):
                row = quotes.parse_azure({"Items": [azure_item(**changes)]}, receipt())[0]
                self.assertFalse(row["native_on_demand_candidate"])
                self.assertTrue(row["native_quality_reasons"])

    def test_ignored_sku_filter_is_not_accepted(self):
        with self.assertRaises(ValueError):
            quotes.parse_azure({"Items": [azure_item(armSkuName="Standard_D14")]}, receipt())

    def test_aws_compact_does_not_invent_hourly_units(self):
        row = quotes.parse_aws_compact(aws_payload(), receipt(quotes.AWS_COMPACT_URL))[0]
        self.assertEqual(row["native_price"], "55.0400000000")
        self.assertEqual(row["native_unit"], "not_reported_in_payload")
        self.assertFalse(row["native_on_demand_candidate"])
        self.assertIn("native_billing_unit_not_reported", row["native_quality_reasons"])
        self.assertIsNone(row["price_usd_per_gpu_hour"])

    def test_aws_future_or_wrong_manifest_is_rejected(self):
        for field, value in (
            ("currencyCode", "EUR"),
            ("source", "ec2-reserved"),
            ("hawkFilePublicationDate", "2027-01-01T00:00:00Z"),
        ):
            payload = aws_payload()
            payload["manifest"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                quotes.parse_aws_compact(payload, receipt(quotes.AWS_COMPACT_URL))

    def test_wire_and_decoded_hashes_bound_to_retained_bodies(self):
        raw = json.dumps({"Items": []}).encode()
        fetched = response({}, quotes.azure_url())
        fetched["body"] = gzip.compress(raw)
        fetched["headers"]["Content-Encoding"] = "gzip"
        with tempfile.TemporaryDirectory() as temp:
            retained, payload = quotes.retain_response(Path(temp), fetched)
            self.assertEqual(payload, {"Items": []})
            self.assertEqual(retained["body_sha256"], hashlib.sha256(fetched["body"]).hexdigest())
            self.assertEqual(retained["decoded_body_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual((Path(temp) / retained["raw_file"]).read_bytes(), fetched["body"])
            self.assertEqual((Path(temp) / retained["decoded_file"]).read_bytes(), raw)
            with self.assertRaises(ValueError):
                quotes._save_once(Path(temp) / retained["raw_file"], b"different")

    def test_corrupt_duplicate_or_oversized_decode_cannot_qualify(self):
        with self.assertRaises(ValueError):
            quotes._decode(b'{"Items": [], "Items": []}')
        with self.assertRaises(ValueError):
            quotes._decoded_body(gzip.compress(b"x" * 101), "gzip", max_bytes=100)
        fetched = response({}, quotes.azure_url())
        fetched["body"] = b"not-json"
        with tempfile.TemporaryDirectory() as temp:
            retained, parsed = quotes.retain_response(Path(temp), fetched)
            self.assertIsNone(parsed)
            self.assertIn("parse_error", retained)
            self.assertTrue((Path(temp) / retained["raw_file"]).exists())

    def test_two_page_bound_keeps_incomplete_rows_ineligible(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return response({"Items": [azure_item()], "NextPageLink": quotes.azure_url() + "&%24skip=1000"}, url)

        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(Path(temp), providers="azure", azure_max_pages=1, fetch=fetch)
            rows = [
                json.loads(line)
                for line in (Path(result["capture_dir"]) / "quote-candidates.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(calls), 1)
            self.assertFalse(result["azure_pages_complete"])
            self.assertEqual(result["native_on_demand_candidates"], 0)
            self.assertIn("query_pagination_incomplete", rows[0]["native_quality_reasons"])

    def test_ambiguous_duplicates_never_choose_lower_price(self):
        items = [azure_item(), azure_item(retailPrice=4.0, unitPrice=4.0)]
        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(
                Path(temp), providers="azure", fetch=lambda url: response({"Items": items, "NextPageLink": None}, url)
            )
            self.assertEqual(result["candidate_rows"], 2)
            self.assertEqual(result["native_on_demand_candidates"], 0)
            self.assertEqual(result["forecast_eligible_rows"], 0)
            self.assertFalse(result["locked_study_modified"])
            proposal = json.loads((Path(result["capture_dir"]) / "registration-proposal.json").read_bytes())
            self.assertEqual(proposal["status"], "draft_unregistered")
            self.assertFalse(proposal["existing_panel_amendment"])

    def test_cross_origin_next_page_is_not_fetched(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return response({"Items": [azure_item()], "NextPageLink": "https://evil.invalid/capture"}, url)

        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(Path(temp), providers="azure", fetch=fetch)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["native_on_demand_candidates"], 0)
            self.assertTrue(result["errors"])

    def test_one_provider_failure_preserves_other_provider_capture(self):
        def fetch(url):
            if url == quotes.AWS_COMPACT_URL:
                return response(aws_payload(), url)
            return {**response({}, url), "http_status": 503, "body": b"unavailable"}

        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(Path(temp), providers="both", fetch=fetch)
            self.assertEqual(result["provider_counts"], {"aws": 1})
            self.assertEqual(result["http_requests"], 2)
            self.assertEqual(result["forecast_eligible_rows"], 0)
            self.assertTrue(result["errors"])

    def test_retained_raw_mapping_is_not_mutated(self):
        item = azure_item()
        before = copy.deepcopy(item)
        quotes.parse_azure({"Items": [item]}, receipt())
        self.assertEqual(item, before)

    def test_v2_corrects_80gb_target_and_quarantines_legacy_alias(self):
        self.assertEqual(quotes.VERSION, "provider-direct-quotes-v2")
        self.assertIn("Standard_ND96amsr_A100_v4", quotes.AZURE_SKUS)
        self.assertNotIn("Standard_ND96asr_A100_v4", quotes.AZURE_SKUS)
        row = quotes.parse_azure({"Items": [azure_item(armSkuName="Standard_ND96asr_A100_v4")]}, receipt())[0]
        self.assertIn("undocumented_legacy_arm_sku_variant_quarantined", row["native_quality_reasons"])
        self.assertFalse(row["native_quote_candidate"])
        self.assertIsNone(row["gpu_count"])

    def test_lium_unit_and_minimum_allocation_do_not_change_price(self):
        row = quotes.parse_lium(lium_payload(), receipt(quotes.LIUM_URL))[0]
        self.assertEqual(row["native_price"], "0.55")
        self.assertEqual(row["price_usd_per_gpu_hour"], "0.55")
        self.assertEqual(row["currency"], "USD")
        self.assertEqual(row["gpu_count"], 8)
        self.assertEqual(row["minimum_rentable_gpu_count"], 4)
        self.assertFalse(row["minimum_allocation_was_used_as_divisor"])
        self.assertTrue(row["native_quote_candidate"])
        self.assertFalse(row["native_on_demand_candidate"])
        self.assertFalse(row["eligible_as_feature"])
        self.assertFalse(row["eligible_as_label"])
        self.assertIsNone(row["rights"]["model_training"])
        self.assertIsNone(row["rights"]["public_redistribution"])
        self.assertEqual(row["available_at"], receipt()["observed_at"])
        self.assertNotEqual(row["available_at"], row["source_last_node_verified_at"])
        self.assertEqual(len(row["unit_documentation"]["specification_sha256"]), 64)

    def test_lium_price_change_preserves_exact_node_contract(self):
        a = quotes.parse_lium(lium_payload(), receipt(quotes.LIUM_URL))[0]
        b = quotes.parse_lium(
            lium_payload([lium_item(price_per_gpu_hour=0.6, price_per_node_hour=4.8)]), receipt(quotes.LIUM_URL)
        )[0]
        c = quotes.parse_lium(lium_payload([lium_item(min_rentable_gpu_count=8)]), receipt(quotes.LIUM_URL))[0]
        self.assertEqual(a["contract_candidate_id"], b["contract_candidate_id"])
        self.assertNotEqual(a["content_sha256"], b["content_sha256"])
        self.assertNotEqual(a["contract_candidate_id"], c["contract_candidate_id"])

    def test_lium_unavailable_unknown_and_incomplete_rows_remain_captured(self):
        variants = (
            {"available_now": False, "available_gpu_count": 0},
            {"available_now": None},
            {"available_gpu_count": None},
            {"available_gpu_count": 2},
            {"available_gpu_count": 9},
            {"gpu_count": True},
            {"gpu_model": None},
            {"gpu_memory_gb": None},
            {"min_rentable_gpu_count": None},
            {"min_rentable_gpu_count": 16},
            {"tier": None},
            {"country_code": ""},
            {"region": None},
            {"city": None},
            {"price_per_gpu_hour": None},
            {"price_per_gpu_hour": -1},
            {"price_per_node_hour": 999},
        )
        for changes in variants:
            with self.subTest(changes=changes):
                row = quotes.parse_lium(lium_payload([lium_item(**changes)]), receipt(quotes.LIUM_URL))[0]
                self.assertEqual(row["node_id"], "node-owned-fixture-a")
                self.assertFalse(row["native_quote_candidate"])
                self.assertTrue(row["native_quality_reasons"])

    def test_lium_spot_is_a_distinct_valid_advertised_ask(self):
        row = quotes.parse_lium(lium_payload([lium_item(tier="spot")]), receipt(quotes.LIUM_URL))[0]
        self.assertTrue(row["native_quote_candidate"])
        self.assertFalse(row["native_on_demand_candidate"])
        self.assertEqual(row["identity"]["tier"], "spot")
        self.assertEqual(row["price_observation_kind"], "advertised_ask_not_executed_transaction")

    def test_lium_snapshot_clock_staleness_and_unit_conflicts_block_candidates(self):
        changes = (
            {"generated_at": "2026-12-07T17:00:00Z"},
            {"generated_at": "2026-12-07T18:00:00Z"},
            {"generated_at": None},
            {"stale": True},
            {"currency": "EUR"},
            {"unit": "USD per node-hour"},
        )
        for change in changes:
            with self.subTest(change=change):
                row = quotes.parse_lium(lium_payload(**change), receipt(quotes.LIUM_URL))[0]
                self.assertFalse(row["native_quote_candidate"])
                self.assertTrue(row["native_quality_reasons"])

    def test_lium_reference_payload_count_mismatch_or_overflow_are_rejected(self):
        for payload in ({"models": [{"reference_price_usd_per_gpu_hour": 0.55}]}, lium_payload(count=2)):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                quotes.parse_lium(payload, receipt(quotes.LIUM_URL))
        with self.assertRaises(ValueError):
            quotes.parse_lium(
                lium_payload([lium_item(), lium_item(id="other")]), receipt(quotes.LIUM_URL), max_nodes=1
            )

    def test_lium_duplicate_ids_are_quarantined_without_selection(self):
        rows = quotes.parse_lium(
            lium_payload([lium_item(), lium_item(price_per_gpu_hour=0.6, price_per_node_hour=4.8)]),
            receipt(quotes.LIUM_URL),
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all("duplicate_node_id" in row["native_quality_reasons"] for row in rows))
        self.assertTrue(all(not row["native_quote_candidate"] for row in rows))

    def test_all_has_four_request_ceiling_both_never_fetches_lium(self):
        calls = []

        def fetch(url):
            calls.append(url)
            if url == quotes.AWS_COMPACT_URL:
                return response(aws_payload(), url)
            if url == quotes.LIUM_URL:
                return response(lium_payload(), url)
            return response({"Items": [azure_item()], "NextPageLink": None}, url)

        with tempfile.TemporaryDirectory() as temp:
            both = quotes.collect_provider_quotes(Path(temp), providers="both", fetch=fetch)
            self.assertNotIn(quotes.LIUM_URL, calls)
            self.assertEqual(both["max_http_requests"], 3)
            calls.clear()
            all_sources = quotes.collect_provider_quotes(Path(temp), providers="all", fetch=fetch)
            self.assertEqual(len(calls), 3)
            self.assertEqual(all_sources["max_http_requests"], 4)
            self.assertEqual(all_sources["provider_counts"], {"azure": 1, "aws": 1, "lium": 1})
            self.assertEqual(all_sources["native_on_demand_candidates"], 1)
            self.assertEqual(all_sources["native_quote_candidates"], 2)
            self.assertEqual(all_sources["forecast_eligible_rows"], 0)
            inventory = json.loads((Path(all_sources["capture_dir"]) / "lium-source-manifest.json").read_bytes())
            self.assertEqual(inventory["captured_node_ids"], ["node-owned-fixture-a"])
            self.assertEqual(len(inventory["raw_body_sha256"]), 64)

    def test_lium_node_overflow_keeps_complete_raw_inventory_but_no_normalized_rows(self):
        payload = lium_payload([lium_item(id="node-" + str(index)) for index in range(quotes.LIUM_MAX_NODES + 1)])
        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(
                Path(temp), providers="lium", fetch=lambda url: response(payload, url)
            )
            self.assertEqual(result["candidate_rows"], 0)
            self.assertEqual(result["lium_captured_nodes"], quotes.LIUM_MAX_NODES + 1)
            self.assertEqual(result["lium_normalization_status"], "source_normalization_rejected")
            inventory = json.loads((Path(result["capture_dir"]) / "lium-source-manifest.json").read_bytes())
            self.assertEqual(len(inventory["captured_node_ids"]), quotes.LIUM_MAX_NODES + 1)
            raw = (Path(result["capture_dir"]) / inventory["raw_file"]).read_bytes()
            self.assertEqual(len(json.loads(raw)["nodes"]), quotes.LIUM_MAX_NODES + 1)

    def test_azure_continuation_cannot_switch_to_another_allowed_provider(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return response({"Items": [azure_item()], "NextPageLink": quotes.LIUM_URL}, url)

        with tempfile.TemporaryDirectory() as temp:
            result = quotes.collect_provider_quotes(Path(temp), providers="azure", fetch=fetch)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["native_quote_candidates"], 0)
            self.assertTrue(result["errors"])

    def test_decimal_rendering_cannot_expand_an_unbounded_exponent(self):
        self.assertIsNone(quotes._positive_decimal("1e999999999"))
        self.assertIsNone(quotes._positive_decimal("1e-999999999"))


if __name__ == "__main__":
    unittest.main()
