"""Tests for a time-separated numerical price reference and its fallback gates."""

import copy
import math
import unittest
from datetime import UTC, date, datetime, time, timedelta

from competition.gpu_evidence_coverage import canonical_digest, contract_id_for
from competition.gpu_social_numerical import DEFAULT_CONFIG, predict_quantiles, resolve_numerical_config


class SocialNumericalTests(unittest.TestCase):
    def _packet(self, days=120, *, constant_return=False):
        start = date(2026, 1, 1)
        origin = start + timedelta(days=days - 1)
        identity = {
            "source_id": "licensed-test-source",
            "provider": "test-provider",
            "gpu_model": "H100",
            "sku_raw": "one-h100",
            "region": "test-region",
            "instrument_class": "gpu_rental",
            "pricing_tier": "on_demand",
            "gpu_count": 1,
            "gpu_memory_gb": 80,
            "statistic": "individual_advertised_offer",
        }
        rows = []
        for index in range(days):
            day = start + timedelta(days=index)
            quote = datetime.combine(day, time(17, 30), UTC).isoformat()
            available = datetime.combine(day, time(18), UTC).isoformat()
            value = math.exp(0.01 * index) if constant_return else math.exp(0.002 * index + 0.025 * math.sin(index / 3))
            rows.append(
                {
                    "observation_id": "price-" + str(index),
                    "quote_at": quote,
                    "observed_at": available,
                    "available_at": available,
                    "price_usd_per_gpu_hour": value,
                    "content_sha256": f"{index:064x}",
                    "vintage_basis": "current_capture",
                }
            )
        packet = {
            "schema_version": 1,
            "origin_date": origin.isoformat(),
            "cutoff_at": datetime.combine(origin, time(19), UTC).isoformat(),
            "contract_id": contract_id_for(identity),
            "identity": identity,
            "history": rows,
            "evidence": [],
        }
        return self._bind(packet)

    def _bind(self, packet):
        packet["packet_sha256"] = canonical_digest({key: value for key, value in packet.items() if key != "packet_sha256"})
        return packet

    def test_constant_log_return_recovers_known_multiplicative_forecast(self):
        packet = self._packet(constant_return=True)
        quantiles, metadata = predict_quantiles(packet, 7)
        expected = packet["history"][-1]["price_usd_per_gpu_hour"] * math.exp(0.07)
        self.assertTrue(all(abs(value - expected) < 1e-10 for value in quantiles))
        self.assertEqual(metadata["status"], "ok")
        self.assertEqual(metadata["calibration_pairs"], 8)

    def test_quantiles_positive_ordered_and_state_deterministic(self):
        packet = self._packet()
        first = predict_quantiles(packet, 3)
        second = predict_quantiles(copy.deepcopy(packet), 3)
        self.assertEqual(first, second)
        self.assertEqual(first[0], sorted(first[0]))
        self.assertTrue(all(math.isfinite(value) and value > 0 for value in first[0]))
        self.assertEqual(len(first[1]["model_state_sha256"]), 64)

    def test_fit_targets_mature_before_first_calibration_origin(self):
        _, metadata = predict_quantiles(self._packet(), 7)
        self.assertLess(max(metadata["fit_target_dates"]), min(metadata["calibration_anchor_dates"]))
        self.assertFalse(set(metadata["fit_anchor_dates"]) & set(metadata["calibration_anchor_dates"]))
        self.assertTrue(metadata["embargoed_pairs"] > 0)
        self.assertTrue(all(value <= metadata["fit_as_of"] for value in metadata["fit_label_matured_at"]))

    def test_changing_calibration_label_does_not_change_fit_or_scaling(self):
        packet = self._packet()
        _, original = predict_quantiles(packet, 7)
        changed = copy.deepcopy(packet)
        last_calibration_target = original["calibration_target_dates"][-1]
        for row in changed["history"]:
            if row["quote_at"][:10] == last_calibration_target:
                row["price_usd_per_gpu_hour"] *= 1.5
        _, altered = predict_quantiles(self._bind(changed), 7)
        self.assertEqual(original["fit_window_sha256"], altered["fit_window_sha256"])
        self.assertEqual(original["fit_state_sha256"], altered["fit_state_sha256"])
        self.assertNotEqual(original["calibration_window_sha256"], altered["calibration_window_sha256"])
        self.assertNotEqual(original["model_state_sha256"], altered["model_state_sha256"])

    def test_future_available_label_is_rejected(self):
        packet = self._packet()
        packet["history"][-1]["available_at"] = packet["cutoff_at"].replace("19:00", "19:01")
        with self.assertRaisesRegex(ValueError, "after_cutoff"):
            predict_quantiles(self._bind(packet), 7)

    def test_current_origin_day_quote_has_not_settled_as_a_training_label(self):
        packet = self._packet()
        _, metadata = predict_quantiles(packet, 7)
        used_targets = metadata["fit_target_dates"] + metadata["calibration_target_dates"]
        self.assertNotIn(packet["origin_date"], used_targets)
        self.assertEqual(max(used_targets), (date.fromisoformat(packet["origin_date"]) - timedelta(days=1)).isoformat())
        changed = copy.deepcopy(packet)
        changed["history"][-1]["price_usd_per_gpu_hour"] *= 2
        _, altered = predict_quantiles(self._bind(changed), 7)
        self.assertEqual(metadata["fit_window_sha256"], altered["fit_window_sha256"])
        self.assertEqual(metadata["calibration_window_sha256"], altered["calibration_window_sha256"])

    def test_retroactively_observed_prices_cannot_supply_past_feature_training(self):
        packet = self._packet()
        for row in packet["history"]:
            row["available_at"] = packet["cutoff_at"]
        quantiles, metadata = predict_quantiles(self._bind(packet), 7)
        self.assertIsNone(quantiles)
        self.assertEqual(metadata["reason"], "insufficient_matured_pairs")
        self.assertEqual(metadata["matured_pairs"], 0)

    def test_insufficient_history_is_explicit_and_never_claims_fitted_model(self):
        quantiles, metadata = predict_quantiles(self._packet(30), 7)
        self.assertIsNone(quantiles)
        self.assertEqual(metadata["reason"], "insufficient_history_days")
        self.assertIsNone(metadata["model_state_sha256"])
        self.assertEqual(metadata["fit_pairs"], 0)

    def test_old_rows_outside_window_do_not_change_state(self):
        packet = self._packet(220)
        original = predict_quantiles(packet, 7)
        packet["history"][0]["price_usd_per_gpu_hour"] *= 100
        altered = predict_quantiles(self._bind(packet), 7)
        self.assertEqual(original, altered)
        self.assertEqual(original[1]["history_days"], 180)

    def test_sparse_calendar_pairs_remain_exact_days_and_use_missingness(self):
        packet = self._packet(120)
        packet["history"] = [row for index, row in enumerate(packet["history"]) if index % 5 or index == 119]
        _, metadata = predict_quantiles(self._bind(packet), 7)
        observed_days = {row["quote_at"][:10] for row in packet["history"]}
        self.assertEqual(metadata["status"], "ok")
        self.assertIn("missing_log_return_7d", metadata["feature_names"])
        for anchor, target in zip(metadata["fit_anchor_dates"], metadata["fit_target_dates"], strict=True):
            self.assertEqual((date.fromisoformat(target) - date.fromisoformat(anchor)).days, 7)
            self.assertIn(target, observed_days)

    def test_naive_clock_invalid_horizon_and_weak_config_are_refused(self):
        packet = self._packet()
        packet["history"][0]["available_at"] = "2026-01-01T18:00:00"
        with self.assertRaises(ValueError):
            predict_quantiles(self._bind(packet), 7)
        with self.assertRaisesRegex(ValueError, "horizon"):
            predict_quantiles(self._packet(), 2)
        with self.assertRaisesRegex(ValueError, "weakens_readiness"):
            resolve_numerical_config({"min_fit_pairs": 1})
        with self.assertRaisesRegex(ValueError, "unknown_fields"):
            resolve_numerical_config({"tuned_on_test": True})

    def test_default_configuration_is_immutable_and_resolved_without_mutation(self):
        with self.assertRaises(TypeError):
            DEFAULT_CONFIG["ridge_alpha"] = 0
        settings = {"ridge_alpha": 20}
        resolved = resolve_numerical_config(settings)
        self.assertEqual(settings, {"ridge_alpha": 20})
        self.assertEqual(resolved["ridge_alpha"], 20.0)
        self.assertEqual(dict(DEFAULT_CONFIG)["ridge_alpha"], 10.0)


if __name__ == "__main__":
    unittest.main()
