"""Provider history reserves before HTTP and retains failed days without retries."""

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

from competition import gpu_provider_history as history
from competition import gpu_provider_quotes as quotes
from competition.test_gpu_provider_quotes import aws_payload, azure_item, lium_payload, response

INITIALIZE = datetime(2026, 12, 7, 12, tzinfo=UTC)
CAPTURE = datetime(2026, 12, 8, 17, 10, 15, tzinfo=UTC)


class ProviderHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "history"
        history.initialize(self.root, now=INITIALIZE)

    def reserve(self):
        return history.reserve_day(self.root, now=CAPTURE)

    def test_budget_and_storage_proof_fit_existing_reserve(self):
        proof = history.cost_proof()
        self.assertEqual(Decimal(proof["total_upper_bound_usd"]), Decimal("7.9434296875"))
        self.assertLess(Decimal(proof["total_upper_bound_usd"]), Decimal(8))
        self.assertIsNone(proof["invoice_cost_usd"])
        self.assertEqual(
            history.POLICY["billable_seconds_per_day_upper_bound"],
            history.POLICY["startup_timeout_seconds"]
            + history.POLICY["function_timeout_seconds"]
            + history.POLICY["scaledown_window_seconds"],
        )
        self.assertLessEqual(
            250 * history.POLICY["total_bytes_per_day"] + history.POLICY["global_control_bytes"], 10 * history.GIB
        )

    def test_initial_lock_cannot_be_created_after_the_study_starts(self):
        with self.assertRaisesRegex(ValueError, "precede the first"):
            history.initialize(self.root.parent / "late", now=history.START)
        before = (self.root / "history-lock.json").read_bytes()
        history.initialize(self.root, now=CAPTURE)
        self.assertEqual((self.root / "history-lock.json").read_bytes(), before)

    def test_no_backfill_before_start_after_stop_or_late_in_day(self):
        for when in (
            history.START - timedelta(seconds=1),
            history.STOP,
            CAPTURE.replace(hour=19),
            CAPTURE.replace(minute=38),
        ):
            with self.subTest(when=when):
                self.assertNotEqual(history.reserve_day(self.root, now=when)["status"], "reserved")
        self.assertEqual(history.reservations(self.root), [])

    def test_four_request_capture_has_a_durable_reservation_first_and_no_promotion(self):
        reserved = self.reserve()
        urls = []

        def fetch(url, **options):
            self.assertTrue((self.root / "days/2026-12-08/reservation.json").is_file())
            self.assertTrue((self.root / "days/2026-12-08/collection-started.json").is_file())
            self.assertEqual(history.status(self.root)["reserved_days"], 1)
            self.assertEqual(options, {"max_bytes": 4_000_000, "timeout_seconds": 25})
            urls.append(url)
            if url == quotes.AWS_COMPACT_URL:
                payload = aws_payload()
            elif url == quotes.LIUM_URL:
                payload = lium_payload(generated_at=CAPTURE.isoformat())
            else:
                payload = {"Items": [azure_item(meterId="meter-" + str(len(urls)))]}
                if url == quotes.azure_url():
                    payload["NextPageLink"] = quotes.azure_url() + "&%24skip=1000"
            result = response(payload, url)
            result.update(requested_at=CAPTURE.isoformat(), observed_at=(CAPTURE + timedelta(seconds=1)).isoformat())
            return result

        result = history.collect_day(
            self.root, reserved["day"], reserved["reservation_sha256"], now=CAPTURE, fetch=fetch
        )
        self.assertEqual(len(urls), 4)
        self.assertEqual(result["provider_http_attempts"], 4)
        self.assertEqual(result["forecast_eligible_rows"], 0)
        self.assertFalse(result["source_qualification_promoted"])
        rows = [
            json.loads(line)
            for line in (Path(result["capture_dir"]) / "quote-candidates.jsonl").read_text().splitlines()
        ]
        self.assertTrue(rows)
        self.assertTrue(all(not row["eligible_as_feature"] and not row["eligible_as_label"] for row in rows))
        self.assertLess(history.stored_bytes(self.root / "days/2026-12-08"), history.POLICY["total_bytes_per_day"])

    def test_http_failures_still_consume_the_day_and_cannot_retry(self):
        reserved = self.reserve()
        fetch = Mock(side_effect=OSError("owned fixture transport failure"))
        result = history.collect_day(
            self.root, reserved["day"], reserved["reservation_sha256"], now=CAPTURE, fetch=fetch
        )
        self.assertEqual(result["status"], "incomplete_quarantined")
        self.assertEqual(history.status(self.root)["reserved_days"], 1)
        self.assertEqual(self.reserve()["status"], "already_reserved")
        calls = fetch.call_count
        with self.assertRaises(FileExistsError):
            history.collect_day(self.root, reserved["day"], reserved["reservation_sha256"], now=CAPTURE, fetch=fetch)
        self.assertEqual(fetch.call_count, calls)
        self.assertTrue((self.root / "days/2026-12-08/outcome.json").exists())

    def test_source_or_spec_change_fails_closed_before_http(self):
        reserved = self.reserve()
        fetch = Mock()
        with (
            patch.object(history, "source_hashes", return_value={"changed": "a" * 64}),
            self.assertRaisesRegex(ValueError, "new history lock"),
        ):
            history.collect_day(self.root, reserved["day"], reserved["reservation_sha256"], now=CAPTURE, fetch=fetch)
        fetch.assert_not_called()

    def test_payload_quota_keeps_existing_evidence_and_never_overwrites(self):
        source = self.root / "owned-source"
        writer = history.QuotaWriter(source, 8)
        first = source / "raw.bin"
        writer(first, b"ABCD")
        writer(first, b"ABCD")
        self.assertEqual(writer.written, 4)
        with self.assertRaises(history.CaptureQuotaExceeded):
            writer(source / "oversize.bin", b"12345")
        with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
            writer(first, b"different")
        self.assertEqual(first.read_bytes(), b"ABCD")
        self.assertFalse((source / "oversize.bin").exists())

    def test_insufficient_raw_headroom_blocks_http_and_leaves_failure_receipt_room(self):
        reserved = self.reserve()
        real_writer = history.QuotaWriter
        fetch = Mock()
        with patch.object(history, "QuotaWriter", side_effect=lambda root, _maximum: real_writer(root, 8)):
            result = history.collect_day(
                self.root, reserved["day"], reserved["reservation_sha256"], now=CAPTURE, fetch=fetch
            )
        fetch.assert_not_called()
        self.assertEqual(result["provider_http_attempts"], 0)
        self.assertEqual(result["status"], "incomplete_quarantined")
        self.assertTrue((self.root / "days/2026-12-08/reservation.json").exists())
        self.assertLess((self.root / "days/2026-12-08/outcome.json").stat().st_size, history.MIB)
        self.assertEqual(history.status(self.root)["reserved_days"], 1)

    def test_whole_history_storage_and_day_caps_stop_new_reservations(self):
        with patch.object(history, "stored_bytes", return_value=history.POLICY["max_total_bytes"]):
            self.assertEqual(self.reserve()["status"], "storage_headroom_unavailable")
        with patch.object(
            history, "reservations", return_value=[{"day": "owned-old-" + str(index)} for index in range(250)]
        ):
            self.assertEqual(self.reserve()["status"], "day_cap_reached")

    def test_old_day_cannot_be_collected_even_with_its_valid_reservation(self):
        reserved = self.reserve()
        fetch = Mock()
        with self.assertRaisesRegex(ValueError, "cannot retry or backfill"):
            history.collect_day(
                self.root,
                reserved["day"],
                reserved["reservation_sha256"],
                now=CAPTURE + timedelta(days=1),
                fetch=fetch,
            )
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
