"""CPU scoring and input-contract tests use synthetic distributions, never market observations."""

import copy
import hashlib
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from competition.evaluate_gpu_forecast import (
    ASSISTANT_PREFIX,
    CHOICES,
    build_choice_tokens,
    forecast_quantiles,
    load_evaluation,
    score_forecast,
    summarize_forecasts,
    validate_evaluation,
)
from competition.gpu_forecast_data import HORIZONS, REFERENCE_COMMIT, REFERENCE_FILES, RETAINED_DATASETS


def synthetic_evaluation():
    levels = [i * math.log(2) for i in range(-9, 10)]
    prices = [2.0 * math.exp(level) for level in levels]
    rows, labels = [], []
    for horizon in HORIZONS:
        ident = "SYNTHETIC|2026-10-11|h" + str(horizon)
        rows.append(
            {
                "id": ident,
                "task_id": "SYNTHETIC|2026-10-11",
                "origin": "2026-10-11",
                "horizon_days": horizon,
                "messages": [{"role": "system", "content": "SYNTHETIC"}, {"role": "user", "content": "SYNTHETIC"}],
                "support_prices": prices,
            }
        )
        labels.append(
            {
                "id": ident,
                "label_index": 9,
                "answer": "choice#J",
                "outcome_price": 2.0,
                "target_date": (date(2026, 10, 11) + timedelta(days=horizon)).isoformat(),
            }
        )
    manifest = {
        "model": "Qwen/Qwen3.5-4B",
        "source_study": "market-state-v19",
        "arm": "price",
        "corpus": "same",
        "dataset_sha256": RETAINED_DATASETS["market-state-v19"],
        "reference_commit": REFERENCE_COMMIT,
        "reference_file_sha256": dict(REFERENCE_FILES),
        "log_levels": levels,
        "answer_prefix": "choice#",
        "choice_ids": list(CHOICES),
        "horizons": list(HORIZONS),
        "phase_windows": {"development": 1},
    }
    return rows, labels, manifest


def save_fixture_export(root, rows, labels, manifest):
    manifest["files"] = {}
    for name, values in (("dev", rows), ("dev-labels", labels)):
        raw = "".join(json.dumps(value) + "\n" for value in values).encode()
        (root / (name + ".jsonl")).write_bytes(raw)
        manifest["files"][name] = {
            "path": name + ".jsonl",
            "rows": len(values),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    scope = tuple(manifest[key] for key in ("source_study", "arm", "corpus"))
    fixtures = {
        scope: (
            manifest["phase_windows"]["development"],
            manifest["files"]["dev"]["sha256"],
            manifest["files"]["dev-labels"]["sha256"],
        )
    }
    return path, fixtures


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if kwargs != {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}:
            raise AssertionError("Thinking-disabled generation options were lost")
        return "SYNTHETIC" + ASSISTANT_PREFIX

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Chat control tokens must not be added twice")
        return list(map(ord, text))


class ForecastEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.labels, self.manifest = synthetic_evaluation()

    def test_inverse_cdf_uses_first_crossing_without_interpolation(self):
        prices = list(map(float, range(1, 20)))
        masses = [0.1, 0.4, 0.4, 0.1] + [0.0] * 15
        self.assertEqual(forecast_quantiles(masses, prices), [1.0, 2.0, 3.0])
        self.assertEqual(forecast_quantiles([1 / 19] * 19, prices), [2.0, 10.0, 18.0])

    def test_distribution_validation_rejects_missing_mass_negative_and_unordered_support(self):
        prices = list(map(float, range(1, 20)))
        for masses in ([0.0] * 19, [-1.0] + [2 / 18] * 18, [float("nan")] + [1 / 18] * 18):
            with self.subTest(masses=masses), self.assertRaises(ValueError):
                forecast_quantiles(masses, prices)
        with self.assertRaises(ValueError):
            forecast_quantiles([1 / 19] * 19, list(reversed(prices)))

    def test_uniform_label_ce_and_excluded_vocabulary_mass_are_distinct(self):
        cell = score_forecast(self.rows[0], self.labels[0], [0.0] * 19, math.log(38), False)
        self.assertAlmostEqual(sum(cell["probabilities"]), 1.0)
        self.assertAlmostEqual(cell["label_ce"], math.log(19))
        self.assertAlmostEqual(cell["invalid_next_token_mass"], 0.5)
        self.assertTrue(cell["unconditioned_greedy_invalid"])

    def test_pinball_and_ce_remain_finite_when_label_probability_underflows(self):
        row, label = copy.deepcopy(self.rows[0]), copy.deepcopy(self.labels[0])
        row["support_prices"] = list(map(float, range(1, 20)))
        label.update(label_index=11, outcome_price=12.0)
        cell = score_forecast(row, label, [-1000.0] * 9 + [0.0] + [-1000.0] * 9, math.log(4), False)
        self.assertEqual([cell["q10"], cell["q50"], cell["q90"]], [10.0] * 3)
        self.assertAlmostEqual(cell["pinball"], 1.0)
        self.assertEqual(cell["label_ce"], 1000.0)
        self.assertEqual(cell["probabilities"][11], 0.0)
        self.assertAlmostEqual(cell["invalid_next_token_mass"], 0.75)
        json.dumps(cell, allow_nan=False)

    def test_nonfinite_logits_impossible_mass_and_misaligned_truth_fail(self):
        for logits, normalizer in (([float("nan")] * 19, 1.0), ([0.0] * 18, 4.0), ([0.0] * 19, 0.0)):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                score_forecast(self.rows[0], self.labels[0], logits, normalizer, True)
        label = {**self.labels[0], "id": "WRONG"}
        with self.assertRaises(ValueError):
            score_forecast(self.rows[0], label, [0.0] * 19, math.log(19), True)

    def test_all_horizons_and_primary_seven_day_metric_are_preserved(self):
        cells = [
            score_forecast(row, label, [0.0] * 19, math.log(19), True)
            for row, label in zip(self.rows, self.labels, strict=True)
        ]
        cells[2]["pinball"] = 7.0
        summary = summarize_forecasts(cells)
        self.assertEqual(summary["n"], 3)
        self.assertEqual(set(summary["by_horizon"]), {"1", "3", "7"})
        self.assertEqual(summary["primary_pinball"], 7.0)
        with self.assertRaisesRegex(ValueError, "all 1/3/7"):
            summarize_forecasts(cells[:2])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_forecasts(cells + cells[:1])

    def test_cohort_rejects_missing_duplicate_and_assistant_contaminated_prompts(self):
        validate_evaluation(self.rows, self.labels, self.manifest)
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaisesRegex(ValueError, "complete unique"):
                validate_evaluation(rows, self.labels, self.manifest)
        self.rows[0]["messages"].append({"role": "assistant", "content": "choice#J"})
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            validate_evaluation(self.rows, self.labels, self.manifest)

    def test_manifest_support_and_nearest_price_label_are_enforced(self):
        self.rows[0] = copy.deepcopy(self.rows[0])
        self.rows[0]["support_prices"][0] *= 0.9
        with self.assertRaisesRegex(ValueError, "frozen"):
            validate_evaluation(self.rows, self.labels, self.manifest)
        self.rows, self.labels, self.manifest = synthetic_evaluation()
        self.labels[0].update(outcome_price=3.0)
        validate_evaluation(self.rows, self.labels, self.manifest)
        self.labels[0].update(label_index=10, answer="choice#K")
        with self.assertRaisesRegex(ValueError, "lower-index"):
            validate_evaluation(self.rows, self.labels, self.manifest)

    def test_export_file_hash_is_checked_before_scoring(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fixtures = save_fixture_export(root, self.rows, self.labels, self.manifest)
            with patch("competition.evaluate_gpu_forecast.SUPPORTED_EXPORTS", fixtures):
                rows, truth, _manifest = load_evaluation(path)
                self.assertEqual(len(rows), len(truth))
                (root / "dev.jsonl").write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    load_evaluation(path)

    def test_rehashed_trimmed_cohort_and_unsupported_scope_are_refused(self):
        extra_rows, extra_labels = copy.deepcopy(self.rows), copy.deepcopy(self.labels)
        for row, label in zip(extra_rows, extra_labels, strict=True):
            row["task_id"] = row["task_id"].replace("SYNTHETIC", "SYNTHETIC2")
            row["id"] = row["id"].replace("SYNTHETIC", "SYNTHETIC2")
            label["id"] = row["id"]
        self.manifest["phase_windows"]["development"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fixtures = save_fixture_export(
                root, self.rows + extra_rows, self.labels + extra_labels, self.manifest
            )
            with patch("competition.evaluate_gpu_forecast.SUPPORTED_EXPORTS", fixtures):
                self.assertEqual(len(load_evaluation(path)[0]), 6)
                self.manifest["phase_windows"]["development"] = 1
                save_fixture_export(root, self.rows, self.labels, self.manifest)
                with self.assertRaisesRegex(ValueError, "Pinned development export window count"):
                    load_evaluation(path)
                self.manifest["phase_windows"]["development"] = 2
                save_fixture_export(root, self.rows, self.labels, self.manifest)
                with self.assertRaisesRegex(ValueError, "Pinned development export hash mismatch"):
                    load_evaluation(path)
                self.manifest["arm"] = "market"
                save_fixture_export(root, self.rows, self.labels, self.manifest)
                with self.assertRaisesRegex(ValueError, "Unsupported evaluation export scope"):
                    load_evaluation(path)

    def test_target_calendar_date_origin_and_reference_identity_cannot_drift(self):
        self.labels[0]["target_date"] = "2026-10-13"
        with self.assertRaisesRegex(ValueError, "target date"):
            validate_evaluation(self.rows, self.labels, self.manifest)
        self.rows, self.labels, self.manifest = synthetic_evaluation()
        self.rows[0]["origin"] = "20261011"
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            validate_evaluation(self.rows, self.labels, self.manifest)
        self.rows, self.labels, self.manifest = synthetic_evaluation()
        self.manifest["reference_commit"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "retained 19-choice"):
            validate_evaluation(self.rows, self.labels, self.manifest)

    def test_contextual_letters_require_exact_one_token_with_disabled_thinking(self):
        tokens, choices = build_choice_tokens(CharacterTokenizer(), self.rows[0]["messages"])
        self.assertEqual(choices, list(map(ord, CHOICES)))
        self.assertEqual(tokens[-7:], list(map(ord, "choice#")))

        class MergedTokenizer(CharacterTokenizer):
            def encode(self, text, *, add_special_tokens):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                return ids[:-2] + [999] if text.endswith("#A") else ids

        with self.assertRaisesRegex(ValueError, "one appended token"):
            build_choice_tokens(MergedTokenizer(), self.rows[0]["messages"])


if __name__ == "__main__":
    unittest.main()
