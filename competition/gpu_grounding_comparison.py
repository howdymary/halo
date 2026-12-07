"""Compare registered runs using paired scenario families, conditional on fixed seeds.

No model inference occurs here. Run in the official Halo image. Paths in the pairs
manifest are relative to that manifest. Never intersect away missing examples.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

REGISTERED_SEEDS = (17, 29, 43)
IDENTITY_HASHES = ("dataset_sha256", "protocol_sha256", "evaluation_policy_sha256")
CUES = ("low", "high", "absent")
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261207
PRIMARY_FLAGS = (
    "schema_valid", "decision_correct", "value_correct", "all_citations_exact",
    "required_proof_covered",
)


def _mean(values):
    return sum(values) / len(values)


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_json(path):
    raw = Path(path).read_bytes()

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    return (json.loads(raw, object_pairs_hook=_unique_object, parse_constant=reject_constant),
            hashlib.sha256(raw).hexdigest())


def _identity(common):
    if not isinstance(common, dict):
        raise ValueError("Pairs manifest needs common identity hashes")
    result = {}
    for key in IDENTITY_HASHES:
        value = common.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"Invalid {key}; use the exact artifact's SHA256")
        result[key] = value
    return result


def _family_scores(rows, metric="success"):
    """Average cues within case, then equally weight answerability classes per family."""
    cases = defaultdict(list)
    for row in rows:
        cases[row["case_id"]].append(row)
    families = defaultdict(lambda: {True: [], False: []})
    for case_rows in cases.values():
        first = case_rows[0]
        families[first["family_id"]][first["answerable"]].append(
            _mean([Fraction(int(row[metric])) for row in case_rows])
        )
    scores = {}
    for family_id, classes in families.items():
        if not classes[True] or not classes[False]:
            raise ValueError("Every scenario family needs both answerable and unsupported cases")
        scores[family_id] = (_mean(classes[True]) + _mean(classes[False])) / 2
    return scores


def _validate_report(report, common, seed, role):
    if not isinstance(report, dict) or report.get("schema_version") != "gpu-grounding-evaluation-v3":
        raise ValueError("Comparison requires evaluation-v3 reports")
    identity = report.get("run_identity")
    if not isinstance(identity, dict):
        raise ValueError("Report is missing run_identity")
    if any(identity.get(key) != common[key] for key in IDENTITY_HASHES):
        raise ValueError("Report hashes differ from the registered comparison protocol")
    if (identity.get("seed") != seed or isinstance(identity.get("seed"), bool)
            or not isinstance(identity.get("seed"), int) or identity.get("role") != role):
        raise ValueError("Report seed or base/SFT role differs from its registered pair")
    if identity.get("phase") not in ("development", "final"):
        raise ValueError("Report phase must be development or final")
    if report.get("protocol_valid") is not True:
        raise ValueError("Duplicate/unknown prediction protocol violations cannot support a comparison")
    if report.get("duplicate_presentation_ids") or report.get("unknown_presentation_ids"):
        raise ValueError("Report contains duplicate or unknown presentation identities")
    rows = report.get("rows")
    if not isinstance(rows, list) or not rows or report.get("expected_presentations") != len(rows):
        raise ValueError("Report must retain every expected presentation row, including failures")
    geometry = []
    by_case = defaultdict(list)
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every evaluation row must be an object")
        for key in ("presentation_id", "case_id", "family_id", "cue_id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Missing row identity: {key}")
        if row["cue_id"] not in CUES or row["presentation_id"] != f"{row['case_id']}--{row['cue_id']}":
            raise ValueError("Presentation identity must name its exact case and cue")
        if row["presentation_id"] in seen:
            raise ValueError("Report rows have duplicate presentation identities")
        seen.add(row["presentation_id"])
        for key in (*PRIMARY_FLAGS, "success", "answerable", "reason_correct", "missing_fields_correct", "strict_record_success"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"Evaluation flag must be boolean: {key}")
        if row["success"] != all(row[key] for key in PRIMARY_FLAGS):
            raise ValueError("Row success contradicts the public primary scoring policy")
        if row["strict_record_success"] != (row["success"] and row["reason_correct"] and row["missing_fields_correct"]):
            raise ValueError("Row strict record diagnostic contradicts its component flags")
        failures = row.get("failure_reasons")
        if not isinstance(failures, list) or any(not isinstance(item, str) for item in failures):
            raise ValueError("Each row must preserve its failure reasons")
        if row["success"] and failures:
            raise ValueError("Failed/truncated/missing rows must not be converted into successes")
        geometry.append((row["presentation_id"], row["case_id"], row["family_id"],
                         row["cue_id"], row["answerable"]))
        by_case[row["case_id"]].append(row)
    for case_rows in by_case.values():
        if {row["cue_id"] for row in case_rows} != set(CUES) or len(case_rows) != len(CUES):
            raise ValueError("Each case must retain all three cue variants")
        if len({(row["family_id"], row["answerable"]) for row in case_rows}) != 1:
            raise ValueError("Cue variants disagree on their case's family or answerability")
    scores = _family_scores(rows)
    reported_families = report.get("family_scores")
    if not isinstance(reported_families, dict) or set(reported_families) != set(scores):
        raise ValueError("Reported family set does not match retained evaluation rows")
    for family_id, score in scores.items():
        if not isinstance(reported_families[family_id], dict):
            raise ValueError("Reported family score must be an object")
        reported = reported_families[family_id].get("balanced_grounded_success")
        if not _finite_number(reported) or not math.isclose(score, reported, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Reported family balanced success disagrees with recomputed rows")
    return sorted(geometry), scores


def _quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    fraction = position - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def family_bootstrap_interval(values, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Percentile interval resampling families only; checkpoints/seeds stay fixed."""
    if not values or any(not _finite_number(value) for value in values):
        raise ValueError("Bootstrap needs nonempty finite family effects")
    if isinstance(draws, bool) or not isinstance(draws, int) or not 1 <= draws <= 1000000:
        raise ValueError("Bootstrap draws must be an integer from 1 to 1000000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Bootstrap seed must be an integer")
    random_state = random.Random(seed)
    n = len(values)
    samples = sorted(_mean([values[random_state.randrange(n)] for _ in range(n)])
                     for _ in range(draws))
    return [_quantile(samples, 0.025), _quantile(samples, 0.975)]


def compare_reports(pairs, common_identity, mode="confirmatory", bootstrap_draws=BOOTSTRAP_DRAWS,
                    bootstrap_seed=BOOTSTRAP_SEED, practical_delta=0.05):
    """Use paired base/SFT effects per family, averaged over registered training seeds."""
    common = _identity(common_identity)
    if mode not in ("confirmatory", "preview"):
        raise ValueError("Mode must be confirmatory or preview")
    if not _finite_number(practical_delta) or not 0 <= practical_delta <= 1:
        raise ValueError("Practical delta must be a finite probability difference")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("At least one registered base/SFT pair is required")
    seeds = [pair.get("seed") for pair in pairs if isinstance(pair, dict)]
    if (len(seeds) != len(pairs)
            or any(isinstance(seed, bool) or not isinstance(seed, int) or seed not in REGISTERED_SEEDS for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Seed pairs must be unique registered seeds 17,29,43")
    if mode == "confirmatory" and set(seeds) != set(REGISTERED_SEEDS):
        raise ValueError("Confirmatory summary requires all three pairs: 17,29,43")
    geometry = None
    phases = set()
    per_seed = []
    family_effects = defaultdict(list)
    family_base = defaultdict(list)
    family_sft = defaultdict(list)
    for pair in sorted(pairs, key=lambda row: row["seed"]):
        seed = pair["seed"]
        reports = {}
        scores = {}
        for role, key in (("base", "base_report"), ("sft", "sft_report")):
            report = pair.get(key)
            current_geometry, current_scores = _validate_report(report, common, seed, role)
            phases.add(report["run_identity"]["phase"])
            if geometry is None:
                geometry = current_geometry
            elif current_geometry != geometry:
                raise ValueError("Family/case/presentation/cue sets must match exactly; no intersection dropping")
            reports[role] = report
            scores[role] = current_scores
        differences = []
        for family_id in sorted(scores["base"]):
            delta = scores["sft"][family_id] - scores["base"][family_id]
            family_effects[family_id].append(delta)
            family_base[family_id].append(scores["base"][family_id])
            family_sft[family_id].append(scores["sft"][family_id])
            differences.append(delta)
        per_seed.append({
            "seed": seed, "base_family_balanced_grounded_success": float(_mean(list(scores["base"].values()))),
            "sft_family_balanced_grounded_success": float(_mean(list(scores["sft"].values()))),
            "paired_delta": float(_mean(differences)),
            "family_bootstrap_95_interval": family_bootstrap_interval(differences, bootstrap_draws, bootstrap_seed),
            "strict_record_success": {
                role: float(_mean(list(_family_scores(report["rows"], "strict_record_success").values())))
                for role, report in reports.items()
            },
            "missing_predictions": {role: report.get("missing_predictions", 0) for role, report in reports.items()},
            "failed_presentations": {
                role: sum(not row["success"] for row in report["rows"]) for role, report in reports.items()
            },
        })
    if len(phases) != 1 or (mode == "confirmatory" and phases != {"final"}):
        raise ValueError("All reports must share a phase; confirmatory requires final reports")
    family_ids = sorted(family_effects)
    averaged = [_mean(family_effects[family_id]) for family_id in family_ids]
    point = _mean(averaged)
    interval = family_bootstrap_interval(averaged, bootstrap_draws, bootstrap_seed)
    practical = point >= Fraction(str(practical_delta))
    improvement = interval[0] > 0
    families = [{"family_id": family_id, "base_mean_over_fixed_seeds": float(_mean(family_base[family_id])),
                 "sft_mean_over_fixed_seeds": float(_mean(family_sft[family_id])),
                 "paired_deltas_in_seed_order": [float(value) for value in family_effects[family_id]],
                 "paired_delta_mean_over_fixed_seeds": float(_mean(family_effects[family_id]))}
                for family_id in family_ids]
    return {
        "schema_version": "gpu-grounding-comparison-v1", "mode": mode,
        "confirmatory_summary": mode == "confirmatory", "phase": next(iter(phases)),
        "run_identity": common, "registered_training_seeds": list(REGISTERED_SEEDS),
        "included_seeds": sorted(seeds), "seed_pair_count": len(seeds),
        "independent_scenario_families": len(family_ids),
        "base_questions": len({row[1] for row in geometry}),
        "presentations_per_report": len(geometry),
        "matched_geometry_sha256": _digest(geometry),
        "aggregation": "Average cues within each case; average cases within answerability class; balance the two classes within family; average paired SFT-minus-base effects over fixed seeds within family; equally average families.",
        "base_family_balanced_grounded_success": _mean([row["base_mean_over_fixed_seeds"] for row in families]),
        "sft_family_balanced_grounded_success": _mean([row["sft_mean_over_fixed_seeds"] for row in families]),
        "paired_delta": float(point),
        "paired_delta_exact": {"numerator": point.numerator, "denominator": point.denominator},
        "family_bootstrap_95_interval": interval,
        "bootstrap": {"method": "paired-family percentile bootstrap with replacement",
                      "draws": bootstrap_draws, "seed": bootstrap_seed,
                      "quantile_interpolation": "linear at (draws-1)*p", "confidence_level": 0.95,
                      "resampling_unit": "scenario family", "training_seeds_resampled": False,
                      "conditioning": "Conditional on these fixed trained checkpoints and registered seeds; excludes training-seed and future-domain uncertainty."},
        "seed_delta_range": [min(row["paired_delta"] for row in per_seed),
                             max(row["paired_delta"] for row in per_seed)],
        "per_seed": per_seed, "families": families,
        "criteria": {
            "practical_delta": practical_delta,
            "practical_delta_status": "Proposed registered point-improvement threshold, not a power guarantee.",
            "point_meets_practical_delta": practical,
            "interval_supports_positive_improvement": improvement,
            "both_numeric_criteria_met": practical and improvement,
            "confirmatory_positive_criteria_met": mode == "confirmatory" and practical and improvement,
            "preview_note": "Preview summaries cannot establish a final result, regardless of numeric criteria.",
        },
        "uncertainty_limits": "Cue variants, questions in one family and training seeds do not create independent families. A degenerate interval with few families or identical effects does not establish power or external validity.",
    }


def compare_manifest(pairs_path, preview=False):
    """Load pinned report artifacts and record exact source paths and byte hashes."""
    path = Path(pairs_path).resolve()
    manifest, manifest_sha256 = _read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "gpu-grounding-comparison-pairs-v1":
        raise ValueError("Unsupported pairs manifest schema")
    mode = "preview" if preview else manifest.get("mode", "confirmatory")
    common = _identity(manifest)
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Pairs manifest needs its registered pair list")
    loaded = []
    sources = []
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("Each registered pair must be an object")
        entry = {"seed": pair.get("seed")}
        for role in ("base", "sft"):
            reference = pair.get(f"{role}_report")
            if isinstance(reference, str):
                report_path, expected_sha = reference, None
            elif isinstance(reference, dict) and isinstance(reference.get("path"), str):
                report_path, expected_sha = reference["path"], reference.get("sha256")
            else:
                raise ValueError("Report reference must be a path or {path,sha256}")
            source_path = (path.parent / report_path).resolve()
            report, actual_sha = _read_json(source_path)
            if expected_sha is not None and expected_sha != actual_sha:
                raise ValueError("Report bytes differ from the registered artifact hash")
            entry[f"{role}_report"] = report
            sources.append({"seed": entry["seed"], "role": role, "path": str(source_path),
                            "sha256": actual_sha, "expected_sha256": expected_sha})
        loaded.append(entry)
    bootstrap = manifest.get("bootstrap", {})
    if not isinstance(bootstrap, dict):
        raise ValueError("Bootstrap configuration must be an object")
    result = compare_reports(
        loaded, common, mode=mode,
        bootstrap_draws=bootstrap.get("draws", BOOTSTRAP_DRAWS),
        bootstrap_seed=bootstrap.get("seed", BOOTSTRAP_SEED),
        practical_delta=manifest.get("practical_delta", 0.05),
    )
    result["source_manifest"] = {"path": str(path), "sha256": manifest_sha256}
    result["source_reports"] = sources
    result["analysis_source"] = {"path": str(Path(__file__).resolve()),
                                 "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview", action="store_true", help="Explicitly non-final development/preview summary")
    args = parser.parse_args()
    result = compare_manifest(args.pairs, preview=args.preview)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps({key: result[key] for key in (
        "mode", "seed_pair_count", "independent_scenario_families", "paired_delta",
        "family_bootstrap_95_interval", "seed_delta_range",
    )}, indent=2) + "\n")


if __name__ == "__main__":
    main()
