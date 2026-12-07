"""Exercise prospective clocks, immutable records, missing truth and matched-arm scoring."""

import copy
import json
import math
import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from competition import gpu_social_prospective as prospective
from competition.gpu_evidence_coverage import canonical_digest, contract_id_for


def identity() -> dict:
    return {
        "source_id": "provider-json",
        "provider": "provider-a",
        "gpu_model": "H100",
        "sku_raw": "H100-SXM-80GB",
        "region": "us-east",
        "instrument_class": "on_demand",
        "pricing_tier": "on_demand",
        "gpu_count": 1,
        "gpu_memory_gb": 80,
        "statistic": "individual_contract_quote",
    }


def packet(origin: str = "2027-01-01") -> dict:
    day = date.fromisoformat(origin)
    history = []
    for index in range(30):
        quoted = (day - timedelta(days=29 - index)).isoformat()
        history.append(
            {
                "observation_id": "price-" + quoted,
                "quote_at": quoted + "T18:00:00+00:00",
                "observed_at": quoted + "T18:01:00+00:00",
                "available_at": quoted + "T18:01:00+00:00",
                "price_usd_per_gpu_hour": 1 + index / 100,
                "content_sha256": "c" * 64,
                "source_url": "https://prices.example.com/quotes",
                "vintage_basis": "current_capture",
            }
        )
    value = {
        "origin_date": origin,
        "cutoff_at": origin + "T19:00:00+00:00",
        "contract_id": contract_id_for(identity()),
        "identity": identity(),
        "history": history,
        "evidence": [
            {
                "evidence_id": "news-" + origin,
                "document_id": "news-" + origin,
                "available_at": origin + "T18:15:00+00:00",
                "observed_at": origin + "T18:15:00+00:00",
                "content_sha256": "d" * 64,
            }
        ],
    }
    value["packet_sha256"] = canonical_digest(value)
    return value


def protocol(origins: list[str] | None = None, external: bool = False, confirmatory: bool = False) -> dict:
    origins = origins or ["2027-01-01"]
    value = {
        "schema_version": 1,
        "study_id": prospective.STUDY_ID,
        "panel_id": "test-panel",
        "purpose": "confirmatory" if confirmatory else "operational_pilot",
        "contract_ids": [contract_id_for(identity())],
        "origin_dates": origins,
        "horizons_days": [1, 3, 7],
        "primary_horizon_days": 7,
        "quote_window_utc": ["17:00", "19:00"],
        "cutoff_utc": "19:00",
        "issuance_deadline_utc": "20:00",
        "min_history_days": 30,
        "history_window_days": 42,
        "arm_models": {key: value for key, value in prospective.BUILTIN_MODELS.items() if key != "NQ"},
        "model_readiness": {},
        "final_analysis_after": (date.fromisoformat(origins[-1]) + timedelta(days=8)).isoformat() + "T00:00:00+00:00",
        "min_paired_origins": len(origins),
        "block_length_origins": 1,
        "minimum_effect_usd": 0.01,
        "max_failure_rate": 0.05,
        "confidence_level": 0.95,
        "price_reference_arm": "N",
    }
    if external:
        for arm in sorted(prospective.EXTERNAL_ARMS):
            revision = "base-weights" if arm.startswith("U") else "adapter-" + arm
            value["arm_models"][arm] = revision
            value["model_readiness"][arm] = {
                "model_revision": revision,
                "reload_generation_passed": True,
                "artifact_sha256": "a" * 64,
                "locked_at": "2026-12-30T12:00:00+00:00",
            }
    if confirmatory:
        value["design_adequacy_reviewed"] = True
        value["power_assessment_sha256"] = "b" * 64
    return value


def truth_row(target: str, value: float = 2.0, minute: int = 1) -> dict:
    return {
        "contract_id": contract_id_for(identity()),
        "observation_id": "truth-" + target + "-" + str(minute),
        "quote_at": target + "T18:00:00+00:00",
        "observed_at": target + f"T18:{minute:02d}:00+00:00",
        "available_at": target + f"T18:{minute:02d}:00+00:00",
        "price_usd_per_gpu_hour": value,
        "content_sha256": "e" * 64,
        "eligible_as_label": True,
        "vintage_basis": "current_capture",
    }


def external_predictions(value: dict, frozen: dict, candidate: float = 2.0) -> dict:
    return {
        arm: {
            "model_revision": frozen["arm_models"][arm],
            "packet_sha256": value["packet_sha256"],
            "input_sha256": canonical_digest(prospective.build_model_input(value, arm)),
            "raw_output_sha256": "f" * 64,
            "generated_at": value["origin_date"] + "T19:05:00+00:00",
            "status": "ok",
            "quantiles_by_horizon": {
                str(horizon): [candidate if arm == "T1" else 1.0] * 3 for horizon in prospective.HORIZONS
            },
        }
        for arm in prospective.EXTERNAL_ARMS
    }


class ProspectiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def freeze(self, frozen: dict | None = None):
        frozen = frozen or protocol()
        with patch.object(prospective, "_clock", return_value=datetime(2026, 12, 31, 12, tzinfo=UTC)):
            locked = prospective.freeze_study(self.root, frozen)
        return locked["protocol"]

    def issue(self, value: dict | None = None, predictions: dict | None = None, hour: int = 19, minute: int = 10):
        value = value or packet()
        day = date.fromisoformat(value["origin_date"])
        with patch.object(
            prospective, "_clock", return_value=datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
        ):
            return prospective.issue_forecasts(self.root, "test-panel", value, predictions)

    def test_protocol_is_locked_before_origin_and_cannot_be_changed(self):
        frozen = self.freeze()
        path = self.root / prospective.STUDY_ID / "test-panel/protocol.json"
        original = path.read_bytes()
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 2, tzinfo=UTC)):
            self.assertEqual(prospective.freeze_study(self.root, frozen)["protocol_sha256"], canonical_digest(frozen))
            changed = copy.deepcopy(frozen)
            changed["minimum_effect_usd"] = 0.02
            with self.assertRaisesRegex(ValueError, "cannot be changed"):
                prospective.freeze_study(self.root, changed)
        self.assertEqual(path.read_bytes(), original)

    def test_late_registration_and_early_final_analysis_are_refused(self):
        with (
            patch.object(prospective, "_clock", return_value=datetime(2027, 1, 1, 19, tzinfo=UTC)),
            self.assertRaisesRegex(ValueError, "before its first"),
        ):
            prospective.freeze_study(self.root, protocol())
        frozen = protocol()
        frozen["final_analysis_after"] = "2027-01-08T23:59:59+00:00"
        with self.assertRaisesRegex(ValueError, "precedes"):
            prospective.validate_protocol(frozen)

    def test_protected_dates_and_short_origin_blocks_are_refused(self):
        frozen = protocol(["2026-11-07"])
        with self.assertRaisesRegex(ValueError, "protected"):
            prospective.validate_protocol(frozen)
        frozen = protocol(["2027-01-01", "2027-01-02"])
        with self.assertRaisesRegex(ValueError, "seven-day"):
            prospective.validate_protocol(frozen)
        frozen["block_length_origins"] = 7
        prospective.validate_protocol(frozen)

    def test_confirmatory_requires_models_and_recorded_design_review(self):
        with self.assertRaisesRegex(ValueError, "paired models"):
            prospective.validate_protocol(protocol(confirmatory=True))
        frozen = protocol(external=True, confirmatory=True)
        prospective.validate_protocol(frozen)
        frozen["model_readiness"]["T1"]["reload_generation_passed"] = False
        with self.assertRaisesRegex(ValueError, "reload/generation"):
            prospective.validate_protocol(frozen)

    def test_no_issuance_before_cutoff_after_deadline_or_on_another_date(self):
        self.freeze()
        for hour, minute in ((18, 59), (20, 1)):
            with self.assertRaisesRegex(ValueError, "Actual clock"):
                self.issue(hour=hour, minute=minute)
        with (
            patch.object(prospective, "_clock", return_value=datetime(2027, 1, 2, 0, 1, tzinfo=UTC)),
            self.assertRaisesRegex(ValueError, "backdated"),
        ):
            prospective.issue_forecasts(self.root, "test-panel", packet())

    def test_builtin_methods_execute_without_inventing_trained_arms(self):
        self.freeze()
        result = self.issue()
        self.assertEqual(len(result["forecasts"]), 9)
        self.assertEqual({row["arm"] for row in result["forecasts"]}, {"P", "PE", "N"})
        persistence = next(row for row in result["forecasts"] if row["arm"] == "P")
        self.assertEqual(persistence["quantiles"], [1.29] * 3)
        numerical = next(row for row in result["forecasts"] if row["arm"] == "N" and row["horizon_days"] == 7)
        self.assertGreater(numerical["quantiles"][1], 1.29)
        self.assertTrue(all(not row["fallback"] and row["failure"] is None for row in result["forecasts"]))

    def test_ridge_reference_stays_explicitly_unready_until_history_is_sufficient(self):
        frozen = protocol()
        frozen["arm_models"]["NQ"] = prospective.BUILTIN_MODELS["NQ"]
        frozen["history_window_days"] = 180
        self.freeze(frozen)
        result = self.issue()
        rows = [row for row in result["forecasts"] if row["arm"] == "NQ"]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["fallback"] and row["failure"] == "numerical_reference_not_ready" for row in rows))
        self.assertTrue(all(row["reference_metadata"] is not None for row in rows))

    def test_numerical_configuration_and_forecast_implementation_are_frozen(self):
        frozen = protocol()
        frozen["arm_models"]["NQ"] = prospective.BUILTIN_MODELS["NQ"]
        with self.assertRaisesRegex(ValueError, "numerical history window"):
            prospective.validate_protocol(frozen)
        frozen["history_window_days"] = 180
        frozen["numerical_config"] = {"min_history_days": 1}
        with self.assertRaisesRegex(ValueError, "weakens_readiness"):
            self.freeze(frozen)
        frozen.pop("numerical_config")
        locked = self.freeze(frozen)
        self.assertEqual(locked["numerical_config"]["min_history_days"], 56)
        self.assertEqual(locked["implementation_sha256"], prospective.implementation_hashes())
        changed = {key: "0" * 64 for key in locked["implementation_sha256"]}
        with (
            patch.object(prospective, "implementation_hashes", return_value=changed),
            self.assertRaisesRegex(ValueError, "implementation changed"),
        ):
            self.issue()

    def test_empirical_returns_exclude_unmatured_origin_day_labels(self):
        history = {date(2027, 1, 1): 1.0, date(2027, 1, 2): 2.0, date(2027, 1, 3): 100.0}
        quantiles, _ = prospective._reference(history, 1, "N")
        self.assertEqual(quantiles, [200.0] * 3)

    def test_packet_futures_gold_fields_hash_and_history_minimum_are_checked(self):
        self.freeze()
        changed = packet()
        changed["history"][-1]["available_at"] = "2027-01-01T19:01:00+00:00"
        changed["packet_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "packet_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.issue(changed)
        changed = packet()
        changed["gold"] = 2
        changed["packet_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "packet_sha256"}
        )
        with self.assertRaises(ValueError):
            self.issue(changed)
        changed = packet()
        changed["packet_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            self.issue(changed)
        changed = packet()
        changed["history"].pop(0)
        changed["packet_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "packet_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "Not enough"):
            self.issue(changed)

    def test_issued_batch_is_idempotent_and_conflicting_packet_is_refused(self):
        self.freeze()
        first = self.issue()
        retained = self.root / prospective.STUDY_ID / "test-panel" / first["packet_file"]
        self.assertEqual(json.loads(retained.read_text()), packet())
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 10, tzinfo=UTC)):
            self.assertEqual(prospective.issue_forecasts(self.root, "test-panel", packet()), first)
        changed = packet()
        changed["evidence"] = []
        changed["packet_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "packet_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "cannot be rewritten"):
            self.issue(changed)

    def test_history_window_and_late_archive_retrieval_are_not_a_prospective_origin(self):
        self.freeze()
        for field, value in (
            ("quote_at", "2027-01-01T00:00:00+00:00"),
            ("observed_at", "2027-01-01T19:10:00+00:00"),
        ):
            changed = packet()
            changed["history"][-1][field] = value
            changed["history"][-1]["vintage_basis"] = "verified_archive"
            changed["packet_sha256"] = canonical_digest(
                {key: value for key, value in changed.items() if key != "packet_sha256"}
            )
            with self.assertRaisesRegex(ValueError, "first-window"):
                self.issue(changed)
        changed = packet()
        changed["evidence"][0]["observed_at"] = "2027-01-01T19:10:00+00:00"
        changed["evidence"][0]["vintage_basis"] = "verified_archive"
        changed["packet_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "packet_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "first observed after"):
            self.issue(changed)

    def test_price_only_and_social_model_inputs_have_distinct_bound_views(self):
        value = packet()
        self.assertEqual(prospective.build_model_input(value, "U0")["evidence"], [])
        self.assertEqual(prospective.build_model_input(value, "T0")["evidence"], [])
        self.assertEqual(prospective.build_model_input(value, "U1"), prospective.build_model_input(value, "T1"))
        self.assertNotEqual(
            canonical_digest(prospective.build_model_input(value, "U0")),
            canonical_digest(prospective.build_model_input(value, "U1")),
        )

    def test_wrong_model_revision_input_hash_or_generation_clock_cannot_be_scored_as_valid(self):
        frozen = self.freeze(protocol(external=True))
        for field, replacement in (
            ("model_revision", "other-weights"),
            ("input_sha256", "0" * 64),
            ("generated_at", "2027-01-01T20:01:00+00:00"),
        ):
            predictions = external_predictions(packet(), frozen)
            predictions["T1"][field] = replacement
            with self.assertRaisesRegex(ValueError, "External prediction"):
                self.issue(predictions=predictions)

    def test_nan_unsorted_and_missing_model_predictions_receive_frozen_fallback(self):
        frozen = self.freeze(protocol(external=True))
        predictions = external_predictions(packet(), frozen)
        predictions["T1"]["quantiles_by_horizon"]["7"] = [1, math.nan, 2]
        predictions["T0"]["quantiles_by_horizon"]["7"] = [3, 1, 2]
        del predictions["U0"]
        result = self.issue(predictions=predictions)
        failed = {row["arm"]: row for row in result["forecasts"] if row["horizon_days"] == 7 and row["fallback"]}
        self.assertEqual(set(failed), {"T1", "T0", "U0"})
        self.assertEqual(failed["U0"]["failure"], "missing_prediction")
        self.assertEqual(failed["T1"]["quantiles"], failed["T0"]["quantiles"])
        json.dumps(result, allow_nan=False)

    def test_truth_requires_end_of_day_maturity_and_qualified_capture(self):
        self.freeze()
        self.issue()
        candidate = truth_row("2027-01-02")
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 2, 23, 59, 59, tzinfo=UTC)):
            result = prospective.settle_forecasts(self.root, "test-panel", [candidate])
        self.assertEqual(result["saved"], 0)
        self.assertTrue(all(row["reason"] == "target_day_not_matured" for row in result["pending"]))
        candidate["eligible_as_label"] = False
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 3, tzinfo=UTC)):
            result = prospective.settle_forecasts(self.root, "test-panel", [candidate])
        self.assertEqual(result["saved"], 0)
        self.assertEqual(result["unqualified_observations_ignored"], 1)
        self.assertEqual(result["pending"][0]["reason"], "missing_first_window_truth")

    def test_truth_uses_first_window_vintage_and_never_replaces_with_later_revision(self):
        self.freeze()
        self.issue()
        rows = [truth_row("2027-01-02", value=3, minute=5), truth_row("2027-01-02", value=2, minute=1)]
        late = truth_row("2027-01-02", value=99)
        late["observed_at"] = late["available_at"] = "2027-01-03T18:01:00+00:00"
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 3, 19, tzinfo=UTC)):
            result = prospective.settle_forecasts(self.root, "test-panel", [late, *rows])
            self.assertEqual(result["saved"], 1)
            path = next((self.root / prospective.STUDY_ID / "test-panel/truth/2027-01-01").glob("*.json"))
            original = path.read_bytes()
            self.assertEqual(json.loads(original)["price_usd_per_gpu_hour"], 2)
            prospective.settle_forecasts(self.root, "test-panel", [truth_row("2027-01-02", value=7, minute=0)])
            self.assertEqual(path.read_bytes(), original)

    def test_future_origins_are_pending_and_missed_deadlines_are_reported(self):
        self.freeze()
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 1, 18, tzinfo=UTC)):
            result = prospective.score_study(self.root, "test-panel")
        self.assertEqual(len(result["pending_origin_cases"]), 1)
        self.assertEqual(result["missing_forecast_cases"], [])
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 2, tzinfo=UTC)):
            result = prospective.score_study(self.root, "test-panel")
        self.assertEqual(len(result["missing_forecast_cases"]), 1)
        self.assertFalse(result["inference_gate_passed"])

    def test_model_failures_remain_in_primary_scoring_and_no_early_promotion(self):
        frozen = self.freeze(protocol(external=True, confirmatory=True))
        predictions = external_predictions(packet(), frozen)
        predictions["T1"]["quantiles_by_horizon"]["7"] = [1, 0, 2]
        self.issue(predictions=predictions)
        rows = [
            truth_row((date(2027, 1, 1) + timedelta(days=horizon)).isoformat()) for horizon in prospective.HORIZONS
        ]
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 9, tzinfo=UTC)):
            prospective.settle_forecasts(self.root, "test-panel", rows)
            result = prospective.score_study(self.root, "test-panel")
        metric = next(row for row in result["metrics"] if row["arm"] == "T1" and row["horizon_days"] == 7)
        self.assertEqual(metric["cases"], 1)
        self.assertEqual(metric["failure_rate"], 1)
        self.assertGreater(metric["pinball_usd_per_gpu_hour"], 0)
        self.assertFalse(result["inference_gate_passed"])
        self.assertTrue(all(row["confidence_interval_95"] is None for row in result["comparisons"]))

    def test_positive_confirmatory_result_requires_complete_fixed_panel_and_final_gate(self):
        frozen = self.freeze(protocol(["2027-01-01", "2027-01-08"], external=True, confirmatory=True))
        all_truth = []
        for origin in frozen["origin_dates"]:
            value = packet(origin)
            self.issue(value, external_predictions(value, frozen))
            all_truth.extend(
                truth_row((date.fromisoformat(origin) + timedelta(days=horizon)).isoformat())
                for horizon in prospective.HORIZONS
            )
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 15, 23, 59, tzinfo=UTC)):
            prospective.settle_forecasts(self.root, "test-panel", all_truth)
            early = prospective.score_study(self.root, "test-panel")
        self.assertFalse(early["inference_gate_passed"])
        self.assertFalse(early["social_and_posttraining_superiority_supported"])
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 16, tzinfo=UTC)):
            prospective.settle_forecasts(self.root, "test-panel", all_truth)
            result = prospective.score_study(self.root, "test-panel")
        self.assertTrue(result["inference_gate_passed"])
        self.assertTrue(result["social_and_posttraining_superiority_supported"])
        self.assertTrue(all(row["paired_complete_origins"] == 2 for row in result["comparisons"]))

    def test_tampered_prediction_or_truth_hash_is_rejected(self):
        self.freeze()
        self.issue()
        path = next((self.root / prospective.STUDY_ID / "test-panel/predictions/2027-01-01").glob("*.json"))
        value = json.loads(path.read_text())
        value["forecasts"][0]["quantiles"] = [1, 1, 1]
        path.write_text(json.dumps(value))
        with (
            patch.object(prospective, "_clock", return_value=datetime(2027, 1, 9, tzinfo=UTC)),
            self.assertRaisesRegex(ValueError, "hash differs"),
        ):
            prospective.score_study(self.root, "test-panel")

    def test_scoring_requires_retained_packet_and_bound_input_but_not_current_prediction_code(self):
        self.freeze()
        first = self.issue()
        directory = self.root / prospective.STUDY_ID / "test-panel"
        path = next((directory / "predictions/2027-01-01").glob("*.json"))
        value = json.loads(path.read_text())
        value["forecasts"][0]["input_sha256"] = "0" * 64
        value["batch_sha256"] = canonical_digest({key: item for key, item in value.items() if key != "batch_sha256"})
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "model input differs"):
            prospective.score_study(self.root, "test-panel")
        path.write_text(json.dumps(first))
        with patch.object(prospective, "implementation_hashes", return_value={"changed": "0" * 64}):
            prospective.score_study(self.root, "test-panel")
        (directory / first["packet_file"]).unlink()
        with self.assertRaises(FileNotFoundError):
            prospective.score_study(self.root, "test-panel")


if __name__ == "__main__":
    unittest.main()
