"""Hand-computable family aggregation and artifact/protocol boundary checks."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from competition.gpu_grounding_comparison import (
    CUES,
    PRIMARY_FLAGS,
    REGISTERED_SEEDS,
    compare_manifest,
    compare_reports,
    family_bootstrap_interval,
)

IDENTITY = {"dataset_sha256": "a" * 64, "protocol_sha256": "b" * 64,
            "evaluation_policy_sha256": "c" * 64}


def report(seed, role, specifications, phase="final"):
    """Create synthetic harness reports; no actual test scores or LLM runs."""
    rows = []
    families = defaultdict(lambda: {True: [], False: []})
    for family_id, case_id, answerable, outcomes in specifications:
        if len(outcomes) != 3:
            raise ValueError("Test cases need one hand-specified outcome per cue")
        families[family_id][answerable].append(sum(outcomes) / 3)
        for cue_id, success in zip(CUES, outcomes, strict=True):
            row = {key: True for key in PRIMARY_FLAGS}
            row["value_correct"] = success
            row.update(presentation_id=f"{case_id}--{cue_id}", case_id=case_id,
                       family_id=family_id, cue_id=cue_id, answerable=answerable,
                       success=success, reason_correct=True, missing_fields_correct=True, strict_record_success=success,
                       failure_reasons=[] if success else ["answer_value"])
            rows.append(row)
    scores = {
        family_id: {"balanced_grounded_success": (
            sum(classes[True]) / len(classes[True]) + sum(classes[False]) / len(classes[False])
        ) / 2}
        for family_id, classes in families.items()
    }
    return {
        "schema_version": "gpu-grounding-evaluation-v3", "protocol_valid": True,
        "run_identity": {**IDENTITY, "seed": seed, "role": role, "phase": phase},
        "expected_presentations": len(rows), "returned_predictions": len(rows),
        "missing_predictions": 0, "duplicate_presentation_ids": [], "unknown_presentation_ids": [],
        "rows": rows, "family_scores": scores,
    }


def specifications(answer=True, unsupported=True, families=("family-a", "family-b")):
    return [(family, f"{family}-supported", True, [answer] * 3) for family in families] + [
        (family, f"{family}-unsupported", False, [unsupported] * 3) for family in families
    ]


def constant_pairs(base_spec=None, sft_spec=None, seeds=REGISTERED_SEEDS, phase="final"):
    base_spec = specifications(answer=False) if base_spec is None else base_spec
    sft_spec = specifications() if sft_spec is None else sft_spec
    return [{"seed": seed, "base_report": report(seed, "base", base_spec, phase),
             "sft_report": report(seed, "sft", sft_spec, phase)} for seed in seeds]


class FamilyComparisonTests(unittest.TestCase):
    def test_three_fixed_seeds_do_not_multiply_independent_families(self):
        pairs = []
        for seed, sft_spec in zip(REGISTERED_SEEDS, (
            specifications(), specifications(answer=False), specifications(False, False),
        ), strict=True):
            pairs.append({"seed": seed, "base_report": report(seed, "base", specifications(answer=False)),
                          "sft_report": report(seed, "sft", sft_spec)})
        result = compare_reports(pairs, IDENTITY, bootstrap_draws=100)
        self.assertEqual(result["independent_scenario_families"], 2)
        self.assertEqual(result["base_questions"], 4)
        self.assertEqual(result["presentations_per_report"], 12)
        self.assertEqual(result["seed_pair_count"], 3)
        self.assertEqual(result["paired_delta"], 0)
        self.assertEqual(result["family_bootstrap_95_interval"], [0, 0])
        self.assertEqual(result["seed_delta_range"], [-0.5, 0.5])
        self.assertEqual([row["paired_delta"] for row in result["per_seed"]], [0.5, 0, -0.5])
        self.assertFalse(result["bootstrap"]["training_seeds_resampled"])
        self.assertEqual(result["families"][0]["paired_deltas_in_seed_order"], [0.5, 0, -0.5])

    def test_family_class_balance_precedes_equal_family_weight(self):
        # Family A: three supported errors plus one correct abstention -> 1/2,
        # despite its ordinary presentation accuracy being 1/4. SFT fixes all.
        base = [("a", f"a-supported-{i}", True, [False] * 3) for i in range(3)]
        base += [("a", "a-unsupported", False, [True] * 3)]
        sft = [(family, case, answerable, [True] * 3) for family, case, answerable, _ in base]
        # Family B has just two cases: base is perfect and SFT misses supported.
        # Family effects are +1/2 and -1/2; question counts must not weight them.
        base += specifications(families=("b",))
        sft += specifications(answer=False, families=("b",))
        result = compare_reports(constant_pairs(base, sft), IDENTITY, bootstrap_draws=100)
        self.assertEqual(result["base_family_balanced_grounded_success"], 0.75)
        self.assertEqual(result["sft_family_balanced_grounded_success"], 0.75)
        self.assertEqual(result["paired_delta"], 0)
        self.assertEqual([row["paired_delta_mean_over_fixed_seeds"] for row in result["families"]], [0.5, -0.5])

    def test_cues_are_averaged_before_cases_and_failed_rows_are_retained(self):
        base = specifications(families=("a",))
        sft = [("a", "a-supported", True, [False, False, True]),
               ("a", "a-unsupported", False, [True] * 3)]
        pairs = constant_pairs(base, sft, seeds=(17,))
        sft_report = pairs[0]["sft_report"]
        for row, reason in zip(sft_report["rows"][:2], ("missing_prediction", "truncated_prediction"), strict=True):
            row["schema_valid"] = False
            row["failure_reasons"] = [reason]
        sft_report["missing_predictions"] = 1
        sft_report["returned_predictions"] = 5
        result = compare_reports(pairs, IDENTITY, mode="preview", bootstrap_draws=100)
        self.assertEqual(result["presentations_per_report"], 6)
        self.assertAlmostEqual(result["sft_family_balanced_grounded_success"], 2 / 3)
        self.assertEqual(result["paired_delta_exact"], {"numerator": -1, "denominator": 3})
        self.assertEqual(result["per_seed"][0]["failed_presentations"]["sft"], 2)
        self.assertEqual(result["per_seed"][0]["missing_predictions"]["sft"], 1)

    def test_constant_family_effect_has_degenerate_reproducible_interval(self):
        self.assertEqual(family_bootstrap_interval([0.25, 0.25], draws=100, seed=42), [0.25, 0.25])
        result = compare_reports(constant_pairs(), IDENTITY, bootstrap_draws=100)
        self.assertEqual(result["paired_delta"], 0.5)
        self.assertEqual(result["family_bootstrap_95_interval"], [0.5, 0.5])
        self.assertTrue(result["criteria"]["confirmatory_positive_criteria_met"])
        self.assertIn("not a power guarantee", result["criteria"]["practical_delta_status"])

    def test_heterogeneous_interval_is_deterministic_and_uses_family_range(self):
        interval = family_bootstrap_interval([-0.25, 0.5], draws=10000, seed=42)
        self.assertEqual(interval, [-0.25, 0.5])
        self.assertEqual(interval, family_bootstrap_interval([-0.25, 0.5], draws=10000, seed=42))

    def test_threshold_uses_exact_rational_case_scores(self):
        # One corrected supported case among ten gives a balanced gain of 1/20.
        base = [("a", f"a-supported-{i}", True, [False] * 3) for i in range(10)]
        base += [("a", "a-unsupported", False, [True] * 3)]
        sft = copy.deepcopy(base)
        sft[0] = ("a", "a-supported-0", True, [True] * 3)
        result = compare_reports(constant_pairs(base, sft), IDENTITY, bootstrap_draws=100)
        self.assertEqual(result["paired_delta_exact"], {"numerator": 1, "denominator": 20})
        self.assertTrue(result["criteria"]["point_meets_practical_delta"])

    def test_preview_cannot_be_promoted_by_good_numbers(self):
        pairs = constant_pairs(seeds=(17,), phase="development")
        result = compare_reports(pairs, IDENTITY, mode="preview", bootstrap_draws=100)
        self.assertTrue(result["criteria"]["both_numeric_criteria_met"])
        self.assertFalse(result["confirmatory_summary"])
        self.assertFalse(result["criteria"]["confirmatory_positive_criteria_met"])
        with self.assertRaises(ValueError):
            compare_reports(pairs, IDENTITY, bootstrap_draws=100)
        with self.assertRaises(ValueError):
            compare_reports(constant_pairs(phase="development"), IDENTITY, bootstrap_draws=100)

    def test_exact_reason_diagnostic_does_not_change_primary_effect(self):
        pairs = constant_pairs(seeds=(17,))
        for row in pairs[0]["sft_report"]["rows"]:
            row["reason_correct"] = False
            row["strict_record_success"] = False
        result = compare_reports(pairs, IDENTITY, mode="preview", bootstrap_draws=100)
        self.assertEqual(result["paired_delta"], 0.5)
        self.assertEqual(result["per_seed"][0]["strict_record_success"]["sft"], 0)

    def test_missing_field_metadata_does_not_change_primary_effect(self):
        pairs = constant_pairs(seeds=(17,))
        for row in pairs[0]["sft_report"]["rows"]:
            row["missing_fields_correct"] = False
            row["strict_record_success"] = False
        result = compare_reports(pairs, IDENTITY, mode="preview", bootstrap_draws=100)
        self.assertEqual(result["paired_delta"], 0.5)
        self.assertEqual(result["per_seed"][0]["strict_record_success"]["sft"], 0)


class ComparisonProtocolTests(unittest.TestCase):
    def test_hash_role_seed_and_phase_mismatches_are_rejected(self):
        for field, value in (("dataset_sha256", "d" * 64), ("protocol_sha256", "e" * 64),
                             ("evaluation_policy_sha256", "f" * 64), ("role", "base"),
                             ("seed", 29), ("phase", "development")):
            pairs = constant_pairs()
            pairs[0]["sft_report"]["run_identity"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_reports(pairs, IDENTITY, bootstrap_draws=10)

    def test_missing_family_or_cue_cannot_be_intersected_away(self):
        pairs = constant_pairs()
        pairs[0]["sft_report"] = report(17, "sft", specifications(families=("family-a",)))
        with self.assertRaisesRegex(ValueError, "match exactly"):
            compare_reports(pairs, IDENTITY, bootstrap_draws=10)
        pairs = constant_pairs()
        pairs[0]["sft_report"]["rows"].pop()
        pairs[0]["sft_report"]["expected_presentations"] -= 1
        with self.assertRaisesRegex(ValueError, "all three cue"):
            compare_reports(pairs, IDENTITY, bootstrap_draws=10)

    def test_invalid_protocol_or_contradictory_flags_are_rejected(self):
        changes = (("protocol_valid", False), ("unknown_presentation_ids", ["unknown"]),
                   ("duplicate_presentation_ids", ["duplicate"]))
        for field, value in changes:
            pairs = constant_pairs()
            pairs[0]["sft_report"][field] = value
            with self.assertRaises(ValueError):
                compare_reports(pairs, IDENTITY, bootstrap_draws=10)
        pairs = constant_pairs()
        pairs[0]["sft_report"]["rows"][0]["schema_valid"] = False
        with self.assertRaisesRegex(ValueError, "contradicts"):
            compare_reports(pairs, IDENTITY, bootstrap_draws=10)
        pairs = constant_pairs()
        pairs[0]["sft_report"]["family_scores"]["family-a"]["balanced_grounded_success"] = 0
        with self.assertRaisesRegex(ValueError, "disagrees"):
            compare_reports(pairs, IDENTITY, bootstrap_draws=10)

    def test_unregistered_or_duplicate_seed_pairs_are_rejected(self):
        pairs = constant_pairs()
        pairs[1]["seed"] = 17
        with self.assertRaises(ValueError):
            compare_reports(pairs, IDENTITY)
        pairs = constant_pairs()
        pairs[1]["seed"] = 42
        with self.assertRaises(ValueError):
            compare_reports(pairs, IDENTITY)
        with self.assertRaises(ValueError):
            family_bootstrap_interval([])
        with self.assertRaises(ValueError):
            family_bootstrap_interval([0], draws=True)

    def test_manifest_pins_source_bytes_and_records_paths(self):
        pair = constant_pairs(seeds=(17,))[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            references = {}
            for role in ("base", "sft"):
                raw = json.dumps(pair[f"{role}_report"], indent=2).encode()
                (root / f"{role}.json").write_bytes(raw)
                references[f"{role}_report"] = {"path": f"{role}.json", "sha256": hashlib.sha256(raw).hexdigest()}
            manifest = {"schema_version": "gpu-grounding-comparison-pairs-v1", "mode": "preview", **IDENTITY,
                        "pairs": [{"seed": 17, **references}], "bootstrap": {"draws": 100, "seed": 42}}
            manifest_path = root / "pairs.json"
            manifest_path.write_text(json.dumps(manifest))
            result = compare_manifest(manifest_path)
            self.assertEqual(len(result["source_reports"]), 2)
            self.assertEqual(result["source_manifest"]["path"], str(manifest_path.resolve()))
            self.assertEqual(result["bootstrap"]["seed"], 42)
            self.assertEqual(len(result["analysis_source"]["sha256"]), 64)
            (root / "sft.json").write_text(json.dumps(pair["sft_report"]))
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                compare_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
