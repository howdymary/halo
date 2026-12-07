"""Owned source fixtures test private ask semantics, clocks, source hashes and immutable failures."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from competition import gpu_native_ask_monitor as monitor
from competition import modal_gpu_native_ask as worker


class NativeAskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root, self.history = self.base / "monitor", self.base / "history"
        self.history.mkdir()
        self.history_lock = self.history / "history-lock.json"
        self.history_lock.write_text(
            json.dumps(
                {
                    "created_at": "2026-12-07T11:00:00+00:00",
                    "policy": {"schema_version": "gpu-provider-history-v3"},
                    "source_hashes": {"owned_fixture.py": "a" * 64},
                }
            )
        )
        monitor.initialize(self.root, self.history, now=datetime(2026, 12, 7, 12, tzinfo=UTC))

    def fixture(self, day="2026-12-08", *, mutate=None, duplicate=False):
        directory = self.history / "days" / day / "source" / "fixture"
        directory.mkdir(parents=True)
        items = monitor.definition()[1]["identities"]
        observed = day + "T17:10:01+00:00"
        generated = day + "T17:09:30+00:00"
        nodes, azure = [], []
        for item in items:
            identity = item["identity"]
            if item["provider"] == "lium":
                nodes.append(
                    {
                        "id": item["node_id"],
                        "gpu_model": identity["gpu_model"],
                        "gpu_memory_gb": 80,
                        "gpu_count": 1,
                        "min_rentable_gpu_count": 1,
                        "tier": "secure",
                        "country_code": "US",
                        "region": identity["region"],
                        "city": identity["city"],
                        **identity["resources"],
                        "available_now": True,
                        "available_gpu_count": 1,
                        "price_per_gpu_hour": 1.0,
                    }
                )
            else:
                azure.append(
                    {
                        "meterId": identity["meter_id"],
                        "unitOfMeasure": "1 Hour",
                        "retailPrice": 2.0,
                        "unitPrice": 2.0,
                        "skuId": identity["sku_id"],
                        "productId": identity["product_id"],
                        "meterName": identity["meter_name"],
                        "skuName": identity["sku_name"],
                        "armSkuName": identity["instance"],
                        "productName": identity["product_name"],
                        "armRegionName": identity["region"],
                        "currencyCode": "USD",
                        "type": "Consumption",
                        "isPrimaryMeterRegion": True,
                        "tierMinimumUnits": 0,
                        "serviceName": "Virtual Machines",
                        "effectiveStartDate": day + "T00:00:00+00:00",
                    }
                )
        if mutate:
            mutate(nodes, azure)
        payloads = {
            "lium": {"generated_at": generated, "nodes": nodes, "count": len(nodes)},
            "azure": {"Items": azure},
        }
        receipts, rows = [], []
        for provider, payload in payloads.items():
            body = monitor.encoded(payload)
            body_hash = monitor.hashlib.sha256(body).hexdigest()
            relative = provider + ".json"
            (directory / relative).write_bytes(body)
            receipt = {
                "body_sha256": body_hash,
                "decoded_body_sha256": body_hash,
                "requested_at": day + "T17:10:00+00:00",
                "observed_at": observed,
                "complete": True,
                "http_status": 200,
            }
            receipts.append(receipt)
            provider_items = [item for item in items if item["provider"] == provider]
            for index, item in enumerate(provider_items):
                native = nodes[index] if provider == "lium" else azure[index]
                rows.append(
                    {
                        "provider": provider,
                        "identity": copy.deepcopy(item["identity"]),
                        "node_id": item["node_id"],
                        "source_version": "provider-direct-quotes-v2",
                        "native_quote_candidate": True,
                        "native_quality_reasons": [],
                        "native_on_demand_candidate": provider == "azure",
                        "observed_at": observed,
                        "available_at": observed,
                        "first_observed_at": observed,
                        "raw_body_sha256": body_hash,
                        "decoded_body_sha256": body_hash,
                        "raw_file": relative,
                        "decoded_file": relative,
                        "content_pointer": ("/nodes/" if provider == "lium" else "/Items/") + str(index),
                        "content_sha256": monitor.digest(native),
                        "native_record": native,
                        "native_price": str(
                            native["price_per_gpu_hour"] if provider == "lium" else native["retailPrice"]
                        ),
                        "source_generated_at": generated,
                        "currency": "USD",
                        "native_unit": item["native_unit"],
                        "eligible_as_label": False,
                        "eligible_as_feature": False,
                    }
                )
        if duplicate:
            rows.append(copy.deepcopy(rows[0]))
        (directory / "quote-candidates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (directory / "capture.json").write_text(
            json.dumps(
                {
                    "source_version": "provider-direct-quotes-v2",
                    "completed_at": observed,
                    "candidate_rows": len(rows),
                    "receipts": receipts,
                    "azure_pages_complete": True,
                }
            )
        )
        day_root = self.history / "days" / day
        (day_root / "reservation.json").write_text(json.dumps({"history_lock_sha256": monitor.sha(self.history_lock)}))
        (day_root / "outcome.json").write_text(json.dumps({"capture_dir": str(directory)}))
        return directory

    def issue(self, now=None, finish=None, completed=None, commit=True):
        now = now or datetime(2026, 12, 8, 19, 30, tzinfo=UTC)
        times = iter((now, finish or now, completed or finish or now))
        result = monitor.execute(self.root, self.history, "issue", get_clock=lambda: next(times))
        if commit and result["status"] == "issued":
            return monitor.record_issue_commit(self.root, result, completed or finish or now)
        return result

    def observations(self, day="2026-12-08"):
        return monitor.observations(self.history, day, monitor.load_lock(self.root, self.history))

    def test_six_node_and_meter_cohort_has_no_price_selection_or_old_eligibility(self):
        protocol, cohort = monitor.definition()
        self.assertEqual(len([r for r in cohort["identities"] if r["provider"] == "lium"]), 6)
        self.assertTrue(
            all(
                "native_price" not in row and row["current_label_eligibility"] is False for row in cohort["identities"]
            )
        )
        self.assertFalse(protocol["numerical_model_fit_allowed"])
        self.assertFalse(protocol["public_history_redistribution_allowed"])
        self.assertLess(Decimal(monitor.cost_proof(protocol)["total_upper_usd"]), Decimal("2"))

    def test_issue_native_units_and_explicit_unfit_nq_without_training(self):
        self.fixture()
        result = self.issue()
        self.assertEqual(result["issued"], 7)
        packet = monitor._verified(self.root / "packets/2026-12-08.json")
        batch = monitor._verified(self.root / "forecasts/2026-12-08.json")
        self.assertEqual(packet["rows"][-1]["native_price"], "2.0")
        self.assertEqual(packet["rows"][-1]["native_unit"], "1 Hour")
        self.assertTrue(all(row["NQ"]["trained"] is False for row in batch["forecasts"]))
        self.assertTrue(all(row["P"] == row["NQ"]["quantiles"] for row in batch["forecasts"]))
        self.assertEqual(batch["target_date"], "2026-12-15")
        self.assertEqual(self.issue()["status"], "already_reserved_no_retry")

    def test_missing_source_abstains_all_ids_without_fill_or_zero(self):
        result = self.issue()
        self.assertEqual(result["abstained"], 7)
        batch = monitor._verified(self.root / "forecasts/2026-12-08.json")
        self.assertTrue(all(row["P"] is None for row in batch["forecasts"]))

    def test_unavailable_or_unknown_availability_is_missing(self):
        self.fixture(mutate=lambda nodes, unused: nodes[0].update(available_now=None))
        rows = self.observations()["rows"]
        self.assertEqual(rows[0]["reason"], "availability_unknown_or_unavailable")
        self.assertEqual(sum(row["status"] == "observed" for row in rows), 6)

    def test_changed_native_bundle_rejected_even_if_candidate_identity_is_old(self):
        self.fixture(mutate=lambda nodes, unused: nodes[0].update(ram_gb=999))
        self.assertEqual(self.observations()["rows"][0]["reason"], "native_bundle_changed")

    def test_duplicate_id_is_not_first_or_cheapest_selection(self):
        self.fixture(duplicate=True)
        self.assertEqual(self.observations()["rows"][0]["reason"], "conflicting_duplicate_id")

    def test_body_corruption_fails_hash_proof(self):
        directory = self.fixture()
        (directory / "lium.json").write_text("{}")
        self.assertTrue(all(row["status"] == "missing" for row in self.observations()["rows"][:6]))

    def test_stale_snapshot_and_late_capture_are_not_usable(self):
        directory = self.fixture()
        candidates = directory / "quote-candidates.jsonl"
        rows = [json.loads(line) for line in candidates.read_text().splitlines()]
        rows[0]["source_generated_at"] = "2026-12-08T16:00:00+00:00"
        candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(self.observations()["rows"][0]["reason"], "stale_or_unbound_snapshot")
        capture_path = directory / "capture.json"
        capture = json.loads(capture_path.read_text())
        capture["completed_at"] = "2026-12-08T19:01:00+00:00"
        capture_path.write_text(json.dumps(capture))
        self.assertTrue(all(row["status"] == "missing" for row in self.observations()["rows"]))

    def test_deadline_crossing_keeps_packet_but_emits_no_forecast(self):
        self.fixture()
        result = self.issue(finish=datetime(2026, 12, 8, 20, tzinfo=UTC))
        self.assertEqual(result["reason"], "issuance_deadline_passed")
        self.assertTrue((self.root / "packets/2026-12-08.json").exists())
        self.assertFalse((self.root / "forecasts/2026-12-08.json").exists())

    def test_late_or_backdated_issuance_is_logged_and_never_retried(self):
        result = self.issue(now=datetime(2026, 12, 8, 20, 1, tzinfo=UTC))
        self.assertEqual(result["reason"], "outside_issuance_slot_no_backfill")
        self.assertTrue((self.root / "actions/2026-12-08/issue/outcome.json").exists())
        self.assertEqual(self.issue()["status"], "already_reserved_no_retry")

    def test_first_seven_day_truth_only_settles_dec16_and_loss_units_stay_separate(self):
        self.fixture()
        self.issue()
        self.fixture("2026-12-15")
        result = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 15, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(result["status"], "no_matured_target_due")
        result = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(result["paired_observed"], 7)
        state = monitor.status(self.root, self.history, now=datetime(2027, 2, 9, tzinfo=UTC))
        self.assertEqual([r["unit"] for r in state["groups"]], ["USD/GPU-hour", "USD/VM-meter-hour"])
        self.assertEqual([r["full_origin_identity_denominator"] for r in state["groups"]], [330, 55])

    def test_missing_target_is_final_missing_not_persistence_truth(self):
        self.fixture()
        self.issue()
        result = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(result["missing_truth"], 7)
        self.assertEqual(result["paired_observed"], 0)

    def test_source_lock_change_fails_closed_and_is_logged(self):
        self.history_lock.write_text("{}")
        result = self.issue()
        self.assertEqual(result["status"], "failed")
        self.assertIn("history lock changed", result["reason"])

    def test_future_lock_initialization_and_post_stop_calls_rejected(self):
        with self.assertRaises(ValueError):
            monitor.initialize(self.base / "second", self.history, now=datetime(2026, 12, 8, tzinfo=UTC))
        result = monitor.execute(
            self.root, self.history, "issue", get_clock=lambda: datetime(2027, 2, 10, 19, 30, tzinfo=UTC)
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["evidence_deleted"])

    def test_native_price_rejects_nonfinite_boolean_and_nonpositive_values(self):
        for value in (True, 0, -1, "NaN", "Infinity", "invalid", "1e-10000000", "1" * 257):
            with self.subTest(value=value), self.assertRaises(ValueError):
                monitor._native_number(value)

    def test_azure_control_requires_exact_unit_and_native_consumption_terms(self):
        self.fixture(mutate=lambda unused, azure: azure[0].update(type="Reservation"))
        self.assertEqual(self.observations()["rows"][-1]["reason"], "azure_native_currency_or_terms_changed")

    def test_source_path_escape_and_after_cutoff_availability_fail_closed(self):
        directory = self.fixture()
        candidates = directory / "quote-candidates.jsonl"
        rows = [json.loads(line) for line in candidates.read_text().splitlines()]
        rows[0]["available_at"] = "2026-12-08T19:01:00+00:00"
        rows[1]["decoded_file"] = "../../../../outside.json"
        candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
        observed = self.observations()["rows"]
        self.assertEqual(observed[0]["reason"], "capture_not_available_by_cutoff")
        self.assertIn("escaped", observed[1]["reason"])

    def test_storage_and_invocation_caps_stop_before_reading_sources(self):
        cap = monitor.definition()[0]["resource_policy"]["max_stored_bytes"]
        with patch.object(monitor, "stored_bytes", return_value=cap), patch.object(monitor, "observations") as reader:
            self.assertEqual(self.issue()["reason"], "storage_cap")
            reader.assert_not_called()
        for index in range(138):
            path = self.root / "actions" / str(index) / "issue" / "reservation.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}")
        with patch.object(monitor, "observations") as reader:
            self.assertEqual(self.issue()["reason"], "invocation_cap")
            reader.assert_not_called()

    def test_cache_hit_still_validates_each_source_path_and_body(self):
        directory = self.fixture()
        candidates = directory / "quote-candidates.jsonl"
        rows = [json.loads(line) for line in candidates.read_text().splitlines()]
        rows[1]["decoded_file"] = "../../../../outside.json"
        (directory / "corrupt.bin").write_bytes(b"retained corruption fixture")
        rows[2]["raw_file"] = "corrupt.bin"
        candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
        observed = self.observations()["rows"]
        self.assertEqual(observed[0]["status"], "observed")
        self.assertIn("escaped", observed[1]["reason"])
        self.assertEqual(observed[2]["reason"], "source_body_hash_mismatch")
        self.assertEqual(observed[3]["status"], "observed")

    def test_azure_raw_identity_and_effectiveness_cannot_trust_stale_candidate_flags(self):
        changes = (
            {"productId": "different-product"},
            {"meterName": "NC24ads_A100_v4 Spot"},
            {"skuName": "different-sku"},
            {"tierMinimumUnits": 1},
            {"effectiveStartDate": "2026-12-09T00:00:00+00:00"},
            {"effectiveEndDate": "2026-12-07T00:00:00+00:00"},
            {"reservationTerm": "1 Year"},
        )
        for index, change in enumerate(changes):
            day = f"2026-12-{8 + index:02d}"
            adjusted = dict(change)
            if "effectiveStartDate" in adjusted:
                adjusted["effectiveStartDate"] = day + "T23:00:00+00:00"
            with self.subTest(change=adjusted):
                self.fixture(day, mutate=lambda unused, azure, adjusted=adjusted: azure[0].update(adjusted))
                observed = self.observations(day)["rows"]
                self.assertTrue(all(row["status"] == "observed" for row in observed[:6]))
                self.assertEqual(observed[-1]["status"], "missing")

    def test_impossible_free_gpu_count_and_inconsistent_node_price_are_missing(self):
        self.fixture(mutate=lambda nodes, unused: nodes[0].update(available_gpu_count=2))
        self.assertEqual(self.observations()["rows"][0]["reason"], "availability_outside_allocation_bounds")
        self.fixture("2026-12-09", mutate=lambda nodes, unused: nodes[0].update(price_per_node_hour=99))
        self.assertEqual(
            self.observations("2026-12-09")["rows"][0]["reason"], "native_node_and_gpu_price_mismatch"
        )

    def test_backwards_issuance_clock_retains_packet_and_no_forecast_or_retry(self):
        self.fixture()
        result = self.issue(finish=datetime(2026, 12, 8, 19, 29, tzinfo=UTC))
        self.assertEqual(result["reason"], "issuance_clock_moved_backwards")
        self.assertTrue((self.root / "packets/2026-12-08.json").exists())
        self.assertFalse((self.root / "forecasts/2026-12-08.json").exists())
        self.assertEqual(self.issue()["status"], "already_reserved_no_retry")

    def test_late_forecast_write_or_observable_commit_cannot_score(self):
        self.fixture()
        result = self.issue(completed=datetime(2026, 12, 8, 20, tzinfo=UTC))
        self.assertEqual(result["reason"], "forecast_record_completion_outside_deadline")
        self.assertTrue((self.root / "forecasts/2026-12-08.json").exists())
        self.fixture("2026-12-15")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(settled["paired_observed"], 0)
        self.fixture("2026-12-09")
        result = self.issue(now=datetime(2026, 12, 9, 19, 30, tzinfo=UTC), commit=False)
        invalidated = monitor.record_issue_commit(
            self.root, result, datetime(2026, 12, 9, 20, tzinfo=UTC)
        )
        self.assertEqual(invalidated["status"], "rejected")
        self.fixture("2026-12-16")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 17, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(settled["paired_observed"], 0)

    def test_price_changes_with_same_identity_are_kept_and_scored(self):
        self.fixture()
        self.issue()

        def changed_prices(nodes, azure):
            for node in nodes:
                node["price_per_gpu_hour"] = 3.0
            azure[0].update(retailPrice=5.0, unitPrice=5.0)

        self.fixture("2026-12-15", mutate=changed_prices)
        current = self.observations("2026-12-15")["rows"]
        self.assertTrue(all(row["status"] == "observed" for row in current))
        self.assertEqual(current[0]["native_price"], "3.0")
        self.assertEqual(current[-1]["native_price"], "5.0")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(settled["paired_observed"], 7)
        rows = monitor._verified(self.root / "settlements/2026-12-15.json")["rows"]
        self.assertEqual(rows[0]["median_absolute_error"], 2.0)
        self.assertEqual(rows[-1]["median_absolute_error"], 3.0)

    def test_missing_or_failed_first_commit_has_no_eligible_forecast(self):
        self.fixture()
        result = self.issue(commit=False)
        with patch.object(worker.volume, "commit", side_effect=OSError("owned fixture commit failure")):
            with patch.object(monitor, "record_issue_commit") as receipt, self.assertRaises(OSError):
                worker._commit_issuance(monitor, result)
            receipt.assert_not_called()
        self.assertFalse((self.root / "actions/2026-12-08/issue/commit-receipt.json").exists())
        self.fixture("2026-12-15")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(settled["paired_observed"], 0)
        self.assertEqual(settled["missing_truth"], 0)

    def test_commit_clock_regression_is_ineligible_even_with_retained_forecast(self):
        self.fixture()
        result = self.issue(commit=False)
        result = monitor.record_issue_commit(self.root, result, datetime(2026, 12, 8, 19, 29, tzinfo=UTC))
        self.assertEqual(result["status"], "rejected")
        receipt = monitor._verified(self.root / "actions/2026-12-08/issue/commit-receipt.json")
        self.assertFalse(receipt["eligible_for_scoring"])
        self.fixture("2026-12-15")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        self.assertEqual(settled["paired_observed"], 0)

    def test_flushed_hash_only_events_bind_durable_issue_and_settlement_bytes(self):
        class CapturedLog(io.StringIO):
            flush_count = 0

            def flush(self):
                self.flush_count += 1
                super().flush()

        self.fixture()
        issued = self.issue()
        self.fixture("2026-12-15")
        settled = monitor.execute(
            self.root, self.history, "settle", get_clock=lambda: datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
        )
        base_keys = {
            "event", "protocol_sha256", "cohort_sha256", "monitor_lock_sha256", "history_lock_sha256",
            "function_call_id", "forecast_batch_sha256", "feature_packet_sha256", "issued_at",
        }
        for result in (issued, settled):
            with self.subTest(action=result["action"]):
                output = CapturedLog()
                with (
                    patch.object(worker, "ROOT", str(self.root)),
                    patch.object(worker, "HISTORY_ROOT", str(self.history)),
                    patch.object(worker.modal, "current_function_call_id", return_value="fc-owned-fixture"),
                    redirect_stdout(output),
                ):
                    logged = worker._emit_hash_event(monitor, result)
                self.assertEqual(output.flush_count, 1)
                event = json.loads(output.getvalue())
                expected_keys = base_keys | (
                    {"settlement_batch_sha256", "source_artifact_sha256"} if result["action"] == "settle" else set()
                )
                self.assertEqual(set(event), expected_keys)
                self.assertEqual(event["function_call_id"], "fc-owned-fixture")
                self.assertEqual(event["forecast_batch_sha256"], monitor.sha(self.root / "forecasts/2026-12-08.json"))
                self.assertEqual(event["feature_packet_sha256"], monitor.sha(self.root / "packets/2026-12-08.json"))
                receipt_path = self.root / "actions" / result["day"] / result["action"] / "hash-log-event.json"
                receipt = monitor._verified(receipt_path)
                self.assertEqual(receipt["event_payload"], event)
                self.assertEqual(logged["hash_log_event_receipt_sha256"], monitor.sha(receipt_path))
                if result["action"] == "settle":
                    self.assertEqual(
                        event["settlement_batch_sha256"], monitor.sha(self.root / "settlements/2026-12-15.json")
                    )
                    self.assertEqual(len(event["source_artifact_sha256"]), 4)


if __name__ == "__main__":
    unittest.main()
