"""Test runner integration with normalized captures and immutable operational panels."""

import copy
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from competition import gpu_social_prospective as prospective
from competition import gpu_social_runner as runner
from competition.gpu_evidence_coverage import canonical_digest, contract_id_for
from competition.gpu_social_numerical import DEFAULT_CONFIG


def price(provider: str, day: str, *, value: float = 2.0, eligible: bool = True, hour: int = 18) -> dict:
    identity = {
        "source_id": "gpurentalprices-current-index-offer",
        "provider": provider,
        "gpu_model": "H100",
        "sku_raw": "H100-SXM-80GB-" + provider,
        "region": "us-east",
        "instrument_class": "on-demand",
        "pricing_tier": "on-demand",
        "gpu_count": 8,
        "gpu_memory_gb": 80,
        "statistic": "index_observed_advertised_configuration_quote",
        "resources": {"vcpus": 32, "ram_gib": 512},
        "contract_terms": {"commitment": "hourly"},
    }
    stamp = day + f"T{hour:02d}:00:00+00:00"
    return {
        "contract_id": contract_id_for(identity),
        "identity": identity,
        "observation_id": provider + "-" + day,
        "quote_date": day,
        "quote_at": stamp,
        "observed_at": stamp,
        "available_at": stamp,
        "price_usd_per_gpu_hour": value,
        "content_sha256": canonical_digest([identity, stamp, value]),
        "source_url": "https://gpurentalprices.com/api/latest.json",
        "vintage_basis": "current_capture",
        "eligible_as_feature": eligible,
        "eligible_as_label": eligible,
        "training_allowed": False,
    }


def config() -> dict:
    return {
        "schema_version": 1,
        "study_id": runner.STUDY_ID,
        "collection_stop_at": "2027-02-01T00:00:00+00:00",
        "max_http_response_bytes": 2_000_000,
        "http_timeout_seconds": 30,
        "permission_review": {},
        "news_discovery": {"enabled": False},
        "confirmatory_design": {"status": "draft_not_locked"},
        "pilot": {
            "panel_id": "test-runner-pilot",
            "purpose": "operational_pilot",
            "first_origin": "2027-01-01",
            "last_origin": "2027-01-03",
            "quote_window_utc": ["17:00", "19:00"],
            "cutoff_utc": "19:00",
            "issuance_deadline_utc": "20:00",
            "min_history_days": 1,
            "history_window_days": 180,
            "max_contracts": 2,
            "selected_pricing_tier": "on-demand",
            "target_families": ["H100"],
            "arm_models": dict(prospective.BUILTIN_MODELS),
            "price_reference_arm": "NQ",
            "final_analysis_after": "2027-01-12T00:00:00+00:00",
            "min_paired_origins": 1,
            "block_length_origins": 7,
            "minimum_effect_usd": 0.0,
            "max_failure_rate": 0.1,
            "confidence_level": 0.95,
            "cohort_rule": "Metadata-only provider round-robin before future observations",
        },
    }


def save_capture(root: Path, name: str, rows: list[dict], *, completed: bool = True):
    directory = root / runner.STUDY_ID / "captures" / name
    directory.mkdir(parents=True)
    (directory / "normalized-prices.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if completed:
        (directory / "capture.json").write_text(json.dumps({"study_id": runner.STUDY_ID, "price_rows": len(rows)}))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings = config()

    def register(self):
        clock = datetime(2026, 12, 31, 19, tzinfo=UTC)
        with (
            patch.object(runner, "_clock", return_value=clock),
            patch.object(prospective, "_clock", return_value=clock),
        ):
            return runner.register_pilot(self.root, self.settings)

    def test_loader_reads_completed_normalized_captures_and_ignores_legacy_filename(self):
        row = price("a", "2026-12-31")
        save_capture(self.root, "complete", [row])
        save_capture(self.root, "partial", [price("b", "2026-12-31")], completed=False)
        legacy = self.root / runner.STUDY_ID / "captures/legacy"
        legacy.mkdir()
        (legacy / "prices.jsonl").write_text(json.dumps(price("c", "2026-12-31")) + "\n")
        self.assertEqual(runner._capture_prices(self.root), [row])

    def test_completed_capture_count_mismatch_is_not_silently_accepted(self):
        save_capture(self.root, "complete", [price("a", "2026-12-31")])
        path = self.root / runner.STUDY_ID / "captures/complete/capture.json"
        path.write_text(json.dumps({"study_id": runner.STUDY_ID, "price_rows": 2}))
        with self.assertRaisesRegex(ValueError, "row count"):
            runner._capture_prices(self.root)

    def test_pilot_selection_is_price_independent_and_freezes_numerical_defaults(self):
        rows = [price("b", "2026-12-31", value=50, eligible=False), price("a", "2026-12-31", value=1, eligible=False)]
        save_capture(self.root, "metadata", rows)
        first = self.register()
        self.assertEqual(first["status"], "locked_operational_only")
        self.assertEqual(first["providers"], ["a", "b"])
        locked = first["lock"]["protocol"]
        self.assertEqual(locked["numerical_config"], dict(DEFAULT_CONFIG))
        self.assertFalse(locked["confirmatory_claims_permitted"])
        other = self.root / "independent-root"
        changed = copy.deepcopy(rows)
        changed[0]["price_usd_per_gpu_hour"] = 1
        changed[1]["price_usd_per_gpu_hour"] = 500
        save_capture(other, "reversed", list(reversed(changed)))
        clock = datetime(2026, 12, 31, 19, tzinfo=UTC)
        with patch.object(prospective, "_clock", return_value=clock):
            second = runner.register_pilot(other, self.settings)
        self.assertEqual(second["lock"]["protocol"]["contract_ids"], locked["contract_ids"])

    def test_issue_uses_registered_window_and_reports_missing_origin_contract(self):
        rows = [price("a", "2026-12-31", eligible=False), price("b", "2026-12-31", eligible=False)]
        save_capture(self.root, "metadata", rows)
        self.register()
        save_capture(self.root, "current", [price("a", "2027-01-01")])
        save_capture(self.root, "outside-window", [price("b", "2027-01-01", hour=8)])
        clock = datetime(2027, 1, 1, 19, 10, tzinfo=UTC)
        with (
            patch.object(runner, "_clock", return_value=clock),
            patch.object(prospective, "_clock", return_value=clock),
        ):
            result = runner.issue(self.root, self.settings)
        self.assertEqual(result["status"], "issued")
        self.assertEqual(result["issued_batches"], 1)
        missing_id = price("b", "2027-01-01")["contract_id"]
        self.assertTrue(any(row.get("contract_id") == missing_id for row in result["gaps"]))
        files = list(
            (self.root / runner.STUDY_ID / self.settings["pilot"]["panel_id"] / "predictions/2027-01-01").glob(
                "*.json"
            )
        )
        self.assertEqual(len(files), 1)
        batch = json.loads(files[0].read_text())
        self.assertTrue(all(row["fallback"] for row in batch["forecasts"] if row["arm"] == "NQ"))

    def test_runner_blocks_early_and_late_issuance_without_calling_predictors(self):
        save_capture(self.root, "metadata", [price("a", "2026-12-31", eligible=False)])
        self.register()
        for clock, expected in (
            (datetime(2027, 1, 1, 18, 59, tzinfo=UTC), "before_feature_cutoff"),
            (datetime(2027, 1, 1, 20, 1, tzinfo=UTC), "issuance_window_closed"),
        ):
            with patch.object(runner, "_clock", return_value=clock), patch.object(runner, "issue_forecasts") as issue:
                result = runner.issue(self.root, self.settings)
            self.assertEqual(result["status"], expected)
            issue.assert_not_called()

    def test_collection_can_retain_raw_candidates_before_permission_review_or_protocol(self):
        result = {
            "study_id": runner.STUDY_ID,
            "status": "captured",
            "prices": [],
            "raw_price_candidates": [],
            "errors": [],
        }
        with (
            patch.object(runner, "_clock", return_value=datetime(2027, 1, 1, tzinfo=UTC)),
            patch.object(runner, "collect_public_snapshot", return_value=result) as collect,
        ):
            collected = runner.collect(self.root, self.settings)
        self.assertIsNone(collect.call_args.kwargs["unit_review"])
        self.assertEqual(collected["permission_review_status"], "KeyError")
        self.assertEqual(collected["news_discovery"]["status"], "disabled")

    def test_settlement_uses_normalized_first_vintage_and_leaves_unmatured_truth_pending(self):
        save_capture(self.root, "metadata", [price("a", "2026-12-31", eligible=False)])
        self.register()
        save_capture(self.root, "origin", [price("a", "2027-01-01")])
        clock = datetime(2027, 1, 1, 19, 10, tzinfo=UTC)
        with (
            patch.object(runner, "_clock", return_value=clock),
            patch.object(prospective, "_clock", return_value=clock),
        ):
            runner.issue(self.root, self.settings)
        save_capture(self.root, "target", [price("a", "2027-01-02", value=3)])
        with patch.object(prospective, "_clock", return_value=datetime(2027, 1, 3, 0, 10, tzinfo=UTC)):
            result = runner.settle(self.root, self.settings)
        self.assertEqual(result["settlement"]["saved"], 1)
        self.assertTrue(result["settlement"]["pending"])
        self.assertFalse(result["report"]["inference_gate_passed"])
        self.assertTrue(all(row["horizon_days"] == 1 for row in result["report"]["metrics"]))


if __name__ == "__main__":
    unittest.main()
