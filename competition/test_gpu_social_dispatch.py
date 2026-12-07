"""Preserve locked index clock routes while using an otherwise idle provider tick."""

import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from competition import gpu_provider_history as history
from competition import modal_gpu_social_study as dispatcher


class DispatchTests(unittest.TestCase):
    def test_original_index_slots_are_preserved_across_provider_calendar(self):
        for date in ((2026, 12, 7), (2026, 12, 8), (2027, 8, 13), (2027, 8, 14)):
            for hour, minute, action in ((0, 10, "settle"), (17, 30, "collect"), (19, 10, "issue")):
                self.assertEqual(
                    dispatcher.resolve_scheduled_action(datetime(*date, hour, minute, tzinfo=UTC)),
                    ("index", action),
                )

    def test_provider_tick_has_separate_worker_and_explicit_retirement_day(self):
        self.assertEqual(dispatcher.PROVIDER_WORKER, history.POLICY["app"])
        self.assertEqual(dispatcher.PROVIDER_DISPATCH_START, history.START)
        self.assertEqual(dispatcher.PROVIDER_DISPATCH_END, history.STOP + timedelta(days=1))
        self.assertEqual(history.POLICY["capture_dispatch_cron_utc"], "10 17 * * *")
        self.assertFalse(history.POLICY["worker_has_own_schedule"])
        for date in ((2026, 12, 8), (2027, 8, 12), (2027, 8, 13)):
            self.assertEqual(
                dispatcher.resolve_scheduled_action(datetime(*date, 17, 10, tzinfo=UTC)),
                ("provider_history", "capture"),
            )
        for date in ((2026, 12, 7), (2027, 8, 14)):
            self.assertIsNone(dispatcher.resolve_scheduled_action(datetime(*date, 17, 10, tzinfo=UTC)))

    def test_native_monitor_slots_are_isolated_and_calendar_bounded(self):
        protocol = json.loads(Path(__file__).with_name("gpu_native_ask_protocol.json").read_text())
        self.assertEqual(dispatcher.NATIVE_ASK_DISPATCH_START.date().isoformat(), protocol["origin_start"])
        self.assertEqual(dispatcher.NATIVE_ASK_DISPATCH_END.isoformat(), protocol["stop_utc"])
        for date in ((2026, 12, 8), (2027, 1, 31), (2027, 2, 9)):
            for hour, minute, action in ((0, 30, "settle"), (19, 30, "issue")):
                self.assertEqual(
                    dispatcher.resolve_scheduled_action(datetime(*date, hour, minute, tzinfo=UTC)),
                    ("native_ask", action),
                )
        for date in ((2026, 12, 7), (2027, 2, 10)):
            for hour, minute in ((0, 30), (19, 30)):
                self.assertIsNone(dispatcher.resolve_scheduled_action(datetime(*date, hour, minute, tzinfo=UTC)))

    def test_provider_continues_after_native_monitor_ends(self):
        self.assertEqual(
            dispatcher.resolve_scheduled_action(datetime(2027, 2, 10, 17, 10, tzinfo=UTC)),
            ("provider_history", "capture"),
        )


if __name__ == "__main__":
    unittest.main()
