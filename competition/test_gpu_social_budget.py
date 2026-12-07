"""Tests for gross-credit reservations, durable reconciliation and concurrent limits."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from competition.gpu_evidence_coverage import canonical_digest
from competition.gpu_social_budget import (
    STUDY_ID,
    BudgetBlockedError,
    BudgetLimitError,
    budget_status,
    reserve,
    resolve_budget_config,
    settle,
)


class SocialBudgetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.now = datetime(2026, 12, 7, 4, tzinfo=UTC)
        self.clock = patch("competition.gpu_social_budget._clock", side_effect=lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def test_new_status_does_not_authorize_or_create_a_reservation(self):
        result = budget_status(self.root)
        self.assertFalse(result["initialized"])
        self.assertFalse(result["call_authorized"])
        self.assertEqual(result["total_study_committed_credits"], 175)

    def test_reservation_caps_and_daily_limit_are_atomic(self):
        first = reserve(self.root, "first", 20, 4)
        reserve(self.root, "second", 20, 4)
        self.assertTrue(first["call_authorized"])
        with self.assertRaises(BudgetLimitError):
            reserve(self.root, "third", 1, 1)
        status = budget_status(self.root)
        self.assertEqual(status["gross_accounted_credits"], 40)
        self.assertEqual(status["reservations"], 2)
        with self.assertRaises(BudgetLimitError):
            reserve(self.root, "too-many-calls", 1, 5)
        with self.assertRaises(BudgetLimitError):
            reserve(self.root, "too-many-credits", 21, 1)

    def test_duplicate_identifier_never_reauthorizes_an_external_call(self):
        reserve(self.root, "one-request", 5, 1)
        with self.assertRaisesRegex(ValueError, "already_used"):
            reserve(self.root, "one-request", 5, 1)
        self.assertFalse(budget_status(self.root, "one-request")["call_authorized"])

    def test_unresolved_holds_full_amount_until_explicit_completed_settlement(self):
        reserve(self.root, "timeout", 20, 4)
        result = settle(self.root, "timeout", 5, status="unresolved", request_ids=["request-unresolved-uuid"])
        self.assertEqual(result["gross_accounted_credits"], 20)
        self.assertEqual(result["unresolved_reserved_credits"], 20)
        self.assertEqual(result["reservation"]["status"], "unresolved")
        completed = settle(self.root, "timeout", 5, request_ids=["request-unresolved-uuid"])
        self.assertEqual(completed["gross_accounted_credits"], 5)
        self.assertEqual(completed["unresolved_reserved_credits"], 0)
        self.assertFalse(completed["call_authorized"])

    def test_refunds_do_not_reduce_gross_study_or_daily_spending(self):
        reserve(self.root, "charged", 20, 4)
        settled = settle(self.root, "charged", 20, refund_credits=20)
        self.assertEqual(settled["confirmed_gross_credits"], 20)
        self.assertEqual(settled["reported_refund_credits"], 20)
        self.assertEqual(settled["today_gross_accounted_credits"], 20)
        self.assertEqual(settled["total_study_committed_credits"], 195)
        reserve(self.root, "remaining", 20, 4)
        with self.assertRaises(BudgetLimitError):
            reserve(self.root, "refund-is-not-budget", 1, 1)

    def test_confirmed_unused_reservation_is_released_without_treating_it_as_a_refund(self):
        reserve(self.root, "small-cost", 20, 4)
        result = settle(self.root, "small-cost", 5)
        self.assertEqual(result["remaining_today_credits"], 35)
        self.assertEqual(result["reported_refund_credits"], 0)

    def test_overrun_is_retained_and_permanently_blocks_new_reservations(self):
        reserve(self.root, "overcharge", 10, 2)
        result = settle(self.root, "overcharge", 12)
        self.assertTrue(result["blocked"])
        self.assertEqual(result["gross_accounted_credits"], 12)
        self.assertEqual(result["reservation"]["status"], "overrun")
        with self.assertRaises(BudgetBlockedError):
            reserve(self.root, "later", 1, 1)

    def test_lifetime_limit_spans_utc_days_and_daily_charge_stays_on_reservation_day(self):
        reserve(self.root, "day-one", 20, 4, {"lifetime_cap": 30})
        self.now += timedelta(days=1)
        settle(self.root, "day-one", 20)
        with self.assertRaises(BudgetLimitError):
            reserve(self.root, "over-lifetime", 11, 2)
        result = reserve(self.root, "day-two", 10, 2)
        self.assertEqual(result["today_gross_accounted_credits"], 10)
        self.assertEqual(result["gross_accounted_credits"], 30)
        self.assertEqual(result["daily_gross_accounted_credits"]["2026-12-07"], 20)

    def test_configuration_and_initial_debit_cannot_be_raised_or_rewritten(self):
        reserve(self.root, "locked", 5, 1, {"lifetime_cap": 100})
        with self.assertRaisesRegex(ValueError, "immutable"):
            reserve(self.root, "raised", 5, 1, {"lifetime_cap": 200})
        with self.assertRaisesRegex(ValueError, "hard_cap"):
            resolve_budget_config({"lifetime_cap": 6000})
        with self.assertRaisesRegex(ValueError, "accounting_is_fixed"):
            resolve_budget_config({"initial_intake_conservative_debit": 0})

    def test_stop_boundary_denies_new_calls_but_allows_existing_charge_reconciliation(self):
        reserve(self.root, "before-stop", 5, 1)
        self.now = datetime(2027, 8, 12, tzinfo=UTC)
        with self.assertRaises(BudgetBlockedError):
            reserve(self.root, "at-stop", 5, 1)
        result = settle(self.root, "before-stop", 5)
        self.assertTrue(result["stopped"])
        self.assertFalse(result["call_authorized"])

    def test_settlement_retry_is_idempotent_but_changed_charge_is_refused(self):
        reserve(self.root, "settled", 5, 1)
        first = settle(self.root, "settled", 3)
        second = settle(self.root, "settled", 3)
        self.assertEqual(first["journal_head_sha256"], second["journal_head_sha256"])
        with self.assertRaisesRegex(ValueError, "different_outcome"):
            settle(self.root, "settled", 2)

    def test_hash_tampering_and_valid_prefix_sequence_gaps_fail_closed(self):
        reserve(self.root, "integrity", 5, 1)
        directory = self.root / STUDY_ID / "external-budget"
        path = directory / "record-000000000001.json"
        record = json.loads(path.read_text())
        record["payload"]["credits"] = 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "hash_chain"):
            budget_status(self.root)
        record["record_sha256"] = canonical_digest({name: value for name, value in record.items() if name != "record_sha256"})
        path.write_text(json.dumps(record))
        path.rename(directory / "record-000000000003.json")
        with self.assertRaisesRegex(ValueError, "sequence_gap"):
            budget_status(self.root)

    def test_concurrent_reservations_never_exceed_daily_cap(self):
        def attempt(index):
            try:
                return reserve(self.root, "thread-" + str(index), 1, 1)["call_authorized"]
            except BudgetLimitError:
                return False

        with ThreadPoolExecutor(max_workers=8) as executor:
            accepted = list(executor.map(attempt, range(50)))
        self.assertEqual(sum(accepted), 40)
        result = budget_status(self.root)
        self.assertEqual(result["gross_accounted_credits"], 40)
        self.assertEqual(result["journal_records"], 41)


if __name__ == "__main__":
    unittest.main()
