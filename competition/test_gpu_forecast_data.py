"""Synthetic contract fixtures only; these prices are not GPU market observations."""

import copy
import json
import math
import unittest
from datetime import date, timedelta

from competition.gpu_forecast_data import IDENTITY_FIELDS, build_export, canonical_digest


def synthetic_task(origin):
    metadata = {
        "source_id": "afhubbard",
        "provider": "SYNTHETIC",
        "gpu_model": "A100 SYNTHETIC",
        "instrument_class": "hyperscaler_spot",
        "pricing_tier": "spot",
        "sku_raw": "SYNTHETIC-SKU",
        "region_canonical": "SYNTHETIC-REGION",
        "region": "SYNTHETIC-REGION",
        "gpu_count": 1,
        "gpu_memory_gb": 40,
        "unit": "USD per GPU-hour",
        "benchmark_contract": "SYNTHETIC fixture, not an observed price",
    }
    sid = "pack-market-v19-" + canonical_digest({key: metadata[key] for key in IDENTITY_FIELDS})[:24]
    metadata["series_id"] = sid
    day = date.fromisoformat(origin)
    context = [
        {
            "date": (day - timedelta(days=i)).isoformat(),
            "value": 2.0,
            "available_at": (day - timedelta(days=i)).isoformat() + "T12:00:00Z",
        }
        for i in range(19, -1, -1)
    ]
    return {
        "task_id": sid + "|" + origin,
        "series_id": sid,
        "metadata": metadata,
        "origin": origin,
        "anchor": 2.0,
        "context": context,
        "context_missing_days": 22,
        "market_state": {},
        "target_dates": [(day + timedelta(days=h)).isoformat() for h in (1, 3, 7)],
        "outcomes": [2.0, 2.0, 2.0],
        "returns": [0.0, 0.0, 0.0],
    }


def synthetic_prompt(task, horizon):
    return json.dumps(
        {"origin": task["origin"], "horizon": horizon, "history": task["context"], "metadata": task["metadata"]},
        sort_keys=True,
    )


class GpuForecastDataTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {
            "study_id": "market-state-v19",
            "model": {"base": "Qwen/Qwen3.5-4B", "renderer": "qwen3_5_disable_thinking"},
            "data": {
                "horizons": [1, 3, 7],
                "history_cutoff": "2026-11-06",
                "train_origins_through": "2026-10-04",
                "train_labels_through": "2026-10-11",
                "development_origins": ["2026-10-11", "2026-10-18"],
                "retrospective_origins": ["2026-10-25", "2026-10-28", "2026-10-30"],
                "context_calendar_days": 42,
                "min_context_observations": 20,
            },
        }
        self.dataset = {
            "study_id": "market-state-v19",
            "protocol_sha256": canonical_digest(self.protocol),
            "log_levels": [i / 100 for i in range(-9, 10)],
            "protected_outcomes_loaded": False,
            "groups": {
                "training": [synthetic_task("2026-10-04")],
                "development": [synthetic_task("2026-10-11")],
                "retrospective": [synthetic_task("2026-10-25")],
            },
        }

    def audit(self):
        return {
            "study_id": "market-state-v19",
            "training_ready": True,
            "dataset_sha256": canonical_digest(self.dataset),
            "protocol_sha256": canonical_digest(self.protocol),
        }

    def export(self, builder=synthetic_prompt):
        return build_export(self.dataset, self.audit(), self.protocol, builder)

    def test_choices_use_numeric_labels_and_zero_change_is_j(self):
        output = self.export()
        self.assertEqual(len(output["train"]), 3)
        self.assertEqual(output["train"][0]["messages"][-1], {"role": "assistant", "content": "choice#J"})
        self.assertIn('choice#A = "0": Future price', output["train"][0]["messages"][1]["content"])
        self.assertIn('choice#S = "18": Future price', output["train"][0]["messages"][1]["content"])
        self.assertTrue(all(len(row["messages"]) == 2 for row in output["dev"]))
        self.assertEqual(output["dev-labels"][0]["outcome_price"], 2.0)

    def test_nearest_price_label_not_log_distance_and_lower_index_wins_tie(self):
        prices = [2 * math.exp(level) for level in self.dataset["log_levels"]]
        midpoint = (prices[17] + prices[18]) / 2
        task = self.dataset["groups"]["training"][0]
        task["outcomes"][0] = midpoint - 1e-10
        output = self.export()
        self.assertEqual(output["train"][0]["messages"][-1]["content"], "choice#R")
        # Powers of two give an exactly representable 2/4-price midpoint at 3.
        self.dataset["log_levels"] = [i * math.log(2) for i in range(-9, 10)]
        task["outcomes"][1] = 3.0
        self.assertEqual(self.export()["train"][1]["messages"][-1]["content"], "choice#J")

    def test_future_and_unzoned_availability_are_refused(self):
        for timestamp in ("2026-10-05T00:00:00Z", "2026-10-04T12:00:00"):
            with self.subTest(timestamp=timestamp):
                original = self.dataset["groups"]["training"][0]["context"][-1]["available_at"]
                self.dataset["groups"]["training"][0]["context"][-1]["available_at"] = timestamp
                with self.assertRaises(ValueError):
                    self.export()
                self.dataset["groups"]["training"][0]["context"][-1]["available_at"] = original

    def test_identity_and_target_dates_cannot_be_reassigned(self):
        original = copy.deepcopy(self.dataset)
        self.dataset["groups"]["training"][0]["metadata"]["provider"] = "DIFFERENT"
        with self.assertRaisesRegex(ValueError, "identity"):
            self.export()
        self.dataset = original
        self.dataset["groups"]["training"][0]["target_dates"][0] = "2026-10-06"
        with self.assertRaisesRegex(ValueError, "Target dates"):
            self.export()

    def test_hash_mismatch_and_duplicate_phase_task_fail(self):
        audit = self.audit()
        self.dataset["groups"]["training"][0]["outcomes"][0] = 3.0
        with self.assertRaisesRegex(ValueError, "Dataset hash"):
            build_export(self.dataset, audit, self.protocol, synthetic_prompt)
        self.dataset["groups"]["development"].append(copy.deepcopy(self.dataset["groups"]["development"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate task"):
            self.export()

    def test_protected_outcomes_and_cross_phase_labels_are_refused(self):
        self.dataset["protected_outcomes_loaded"] = True
        with self.assertRaisesRegex(ValueError, "protected"):
            self.export()
        self.dataset["protected_outcomes_loaded"] = False
        self.protocol["data"]["train_labels_through"] = "2026-10-12"
        self.protocol["data"]["train_origins_through"] = "2026-10-05"
        self.dataset["protocol_sha256"] = canonical_digest(self.protocol)
        self.dataset["groups"]["training"] = [synthetic_task("2026-10-05")]
        with self.assertRaisesRegex(ValueError, "Labels cross"):
            self.export()

    def test_protected_target_date_is_refused_even_if_protocol_allows_it(self):
        self.protocol["data"]["history_cutoff"] = "2026-11-20"
        self.protocol["data"]["retrospective_origins"] = ["2026-11-01"]
        self.dataset["protocol_sha256"] = canonical_digest(self.protocol)
        self.dataset["groups"]["retrospective"] = [synthetic_task("2026-11-01")]
        with self.assertRaisesRegex(ValueError, "protected November"):
            self.export()

    def test_duplicate_context_is_refused(self):
        context = self.dataset["groups"]["retrospective"][0]["context"]
        context[0] = copy.deepcopy(context[1])
        with self.assertRaisesRegex(ValueError, "ordered context"):
            self.export()

    def test_continuation_corpus_and_evaluation_hashes_are_enforced(self):
        parent_hash = canonical_digest(self.dataset)
        protocol = copy.deepcopy(self.protocol)
        protocol["study_id"] = "ce-continuation-v21"
        protocol["parent"] = {"dataset_sha256": parent_hash}
        dataset = {
            "study_id": "ce-continuation-v21",
            "protocol_sha256": canonical_digest(protocol),
            "parent_dataset_sha256": parent_hash,
            "log_levels": self.dataset["log_levels"],
            "training": {"same": self.dataset["groups"]["training"]},
            "groups": {key: self.dataset["groups"][key] for key in ("development", "retrospective")},
        }
        audit = {
            "study_id": "ce-continuation-v21",
            "protocol_sha256": canonical_digest(protocol),
            "dataset_sha256": canonical_digest(dataset),
            "same_ready": True,
            "training_corpus_sha256": {"same": canonical_digest(dataset["training"]["same"])},
            "evaluation_unchanged": {
                key + "_sha256": canonical_digest(tasks) for key, tasks in dataset["groups"].items()
            },
        }
        result = build_export(dataset, audit, protocol, synthetic_prompt)
        self.assertEqual(len(result["train"]), 3)
        self.assertEqual(result["manifest"]["corpus"], "same")
        with self.assertRaisesRegex(ValueError, "price-only"):
            build_export(dataset, audit, protocol, synthetic_prompt, arm="market")
        audit["training_corpus_sha256"]["same"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "Training corpus hash"):
            build_export(dataset, audit, protocol, synthetic_prompt)
        audit["training_corpus_sha256"]["same"] = canonical_digest(dataset["training"]["same"])
        audit["evaluation_unchanged"]["development_sha256"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "evaluation tasks"):
            build_export(dataset, audit, protocol, synthetic_prompt)

    def test_prompt_builder_never_receives_outcomes_or_later_metadata(self):
        for tasks in self.dataset["groups"].values():
            for task in tasks:
                task["hidden_later_price"] = 123456789
                task["metadata"]["later_catalog_date"] = "2099-01-01"

        def checked_builder(task, horizon):
            self.assertNotIn("outcomes", task)
            self.assertNotIn("returns", task)
            self.assertNotIn("target_dates", task)
            self.assertNotIn("hidden_later_price", task)
            self.assertNotIn("later_catalog_date", task["metadata"])
            return synthetic_prompt(task, horizon)

        output = self.export(checked_builder)
        self.assertNotIn("123456789", json.dumps(output["dev"]))
        self.assertNotIn("2099-01-01", json.dumps(output["dev"]))


if __name__ == "__main__":
    unittest.main()
