"""Strict JSON, symbolic fact and citation scoring for the controlled fixtures."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from competition.gpu_grounding_data import ABSENCE_REASON_CODES, CUE_CONDITIONS, REASON_CODES

RESPONSE_FIELDS = {"decision", "answer", "citations", "reason_code", "missing_fields"}


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON field: {key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def parse_response(response):
    """Parse one complete JSON object, optionally inside a single JSON code fence."""
    if isinstance(response, dict):
        return response
    if not isinstance(response, str):
        raise ValueError("Response must be a JSON object or text")
    text = response.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if match is None:
            raise ValueError("Response has an incomplete or additional code fence")
        text = match.group(1)
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Response root must be one JSON object")
    return value


def _numeric(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    try:
        result = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def _values_match(answer, expected):
    if expected is None:
        return answer is None
    if not isinstance(answer, dict) or set(answer) != set(expected):
        return False
    return all(
        _numeric(answer[key]) is not None and _numeric(answer[key]) == _numeric(value)
        for key, value in expected.items()
    )


def _schema_errors(value):
    errors = []
    if set(value) != RESPONSE_FIELDS:
        errors.append("response_fields")
    if value.get("decision") not in ("answer", "insufficient_evidence"):
        errors.append("decision_schema")
    answer = value.get("answer")
    if answer is not None and not isinstance(answer, dict):
        errors.append("answer_schema")
    missing = value.get("missing_fields")
    if not isinstance(missing, list) or any(not isinstance(item, str) for item in missing):
        errors.append("missing_fields_schema")
    elif len(missing) != len(set(missing)):
        errors.append("duplicate_missing_field")
    reason = value.get("reason_code")
    if reason is not None and reason not in REASON_CODES:
        errors.append("reason_schema")
    if ((value.get("decision") == "answer" and reason is not None)
            or (value.get("decision") == "insufficient_evidence" and reason is None)):
        errors.append("reason_decision_consistency")
    citations = value.get("citations")
    if not isinstance(citations, list):
        errors.append("citations_schema")
    else:
        for citation in citations:
            if (not isinstance(citation, dict) or set(citation) != {"source_id", "quote"}
                    or not isinstance(citation.get("source_id"), str)
                    or not isinstance(citation.get("quote"), str)
                    or not citation.get("quote", "").strip()):
                errors.append("citation_schema")
                break
    return errors


def _citation_assessment(case, citations):
    """Return exact-quote validity and required-proof coverage, never precision."""
    if not isinstance(citations, list):
        return False, False
    bodies = {source["source_id"]: source["body"] for source in case["sources"]}
    supplied = defaultdict(list)
    for citation in citations:
        if not isinstance(citation, dict):
            return False, False
        source_id, quote = citation.get("source_id"), citation.get("quote")
        if not isinstance(source_id, str) or source_id not in bodies or not isinstance(quote, str) or not quote.strip():
            return False, False
        if quote not in bodies[source_id]:
            return False, False
        supplied[source_id].append(quote)
    # A quote cannot be required to prove universal absence. This also makes
    # older prepared development gold obey the current public scoring policy.
    if case["gold"]["reason_code"] in ABSENCE_REASON_CODES:
        return True, True
    alternatives = case["gold"].get(
        "acceptable_citation_sets", [case["gold"]["required_citations"]]
    )
    for proof in alternatives:
        if all(
            requirement["source_id"] in supplied
            and all(
                any(anchor in quote for quote in supplied[requirement["source_id"]])
                for anchor in requirement["anchors"]
            )
            for requirement in proof
        ):
            return True, True
    return True, False


def score_response(case, response):
    """Grade controlled gold only; this is not a natural-language truth verifier."""
    gold = case["gold"]
    result = {
        "success": False, "strict_record_success": False,
        "answerable": gold["decision"] == "answer",
        "parsed": False, "schema_valid": False, "value_correct": False,
        "all_citations_exact": False, "required_proof_covered": False, "decision_correct": False,
        "reason_correct": False, "missing_fields_correct": False,
        "unsupported_assertion": False, "false_abstention": False,
        "failure_reasons": [], "strict_failure_reasons": [],
    }
    try:
        value = parse_response(response)
    except (ValueError, TypeError):
        result["failure_reasons"] = ["invalid_json"]
        result["strict_failure_reasons"] = ["invalid_json"]
        return result
    result["parsed"] = True
    errors = _schema_errors(value)
    result["schema_valid"] = not errors
    result["decision_correct"] = value.get("decision") == gold["decision"]
    result["value_correct"] = _values_match(value.get("answer"), gold["answer"])
    result["all_citations_exact"], result["required_proof_covered"] = _citation_assessment(
        case, value.get("citations")
    )
    result["reason_correct"] = "reason_code" in value and value["reason_code"] == gold["reason_code"]
    missing = value.get("missing_fields")
    result["missing_fields_correct"] = (
        isinstance(missing, list) and all(isinstance(item, str) for item in missing)
        and set(missing) == set(gold["missing_fields"])
    )
    result["false_abstention"] = result["answerable"] and value.get("decision") == "insufficient_evidence"
    result["unsupported_assertion"] = value.get("answer") is not None and (
        not result["answerable"] or not result["value_correct"]
    )
    if not result["decision_correct"]:
        errors.append("decision")
    if not result["value_correct"]:
        errors.append("answer_value")
    if not result["all_citations_exact"]:
        errors.append("nonexact_or_unknown_citation")
    if not result["required_proof_covered"]:
        errors.append("required_proof_coverage")
    result["success"] = not errors
    result["strict_record_success"] = (
        result["success"] and result["reason_correct"] and result["missing_fields_correct"]
    )
    result["failure_reasons"] = sorted(set(errors))
    result["strict_failure_reasons"] = sorted(set(
        errors + ([] if result["reason_correct"] else ["exact_reason_subtype"])
        + ([] if result["missing_fields_correct"] else ["exact_missing_fields"])
    ))
    return result


def _mean(values):
    return sum(values) / len(values) if values else None


def _summary(rows):
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    supported_success = _mean([row["success"] for row in answerable])
    missing_success = _mean([row["success"] for row in unsupported])
    return {
        "n": len(rows), "answerable_n": len(answerable), "unsupported_n": len(unsupported),
        "success_rate": _mean([row["success"] for row in rows]),
        "supported_answer_success": supported_success,
        "correct_missing_evidence_response": missing_success,
        "balanced_grounded_success": (
            (supported_success + missing_success) / 2
            if supported_success is not None and missing_success is not None else None
        ),
        "invalid_output_rate": _mean([not row["schema_valid"] for row in rows]),
        "unsupported_assertion_rate": _mean([row["unsupported_assertion"] for row in rows]),
        "unusable_or_unsupported_rate": _mean([
            not row["schema_valid"] or row["unsupported_assertion"] for row in rows
        ]),
        "false_abstention_rate": _mean([row["false_abstention"] for row in answerable]),
        "all_citations_exact_rate": _mean([row["all_citations_exact"] for row in rows]),
        "required_proof_coverage_rate": _mean([row["required_proof_covered"] for row in rows]),
        "required_proof_failure_rate": _mean([not row["required_proof_covered"] for row in rows]),
        "exact_reason_accuracy": _mean([row["reason_correct"] for row in rows]),
        "unsupported_exact_reason_accuracy": _mean([row["reason_correct"] for row in unsupported]),
        "missing_fields_exact_accuracy": _mean([row["missing_fields_correct"] for row in rows]),
        "unsupported_missing_fields_exact_accuracy": _mean([row["missing_fields_correct"] for row in unsupported]),
        "strict_record_success_rate": _mean([row["strict_record_success"] for row in rows]),
    }


def evaluate_predictions(cases, predictions):
    """Score all expected cue variants; missing and repeated attempts cannot be dropped."""
    if not cases:
        raise ValueError("Gold must contain at least one base question")
    by_case = {case["case_id"]: case for case in cases}
    if len(by_case) != len(cases):
        raise ValueError("Gold has duplicate case IDs")
    expected = {
        f"{case['case_id']}--{cue_id}": (case, cue_id)
        for case in cases for cue_id, _ in CUE_CONDITIONS
    }
    attempts = defaultdict(list)
    unknown = []
    for prediction in predictions:
        if not isinstance(prediction, dict) or not isinstance(prediction.get("presentation_id"), str):
            raise ValueError("Prediction needs a string presentation_id")
        presentation_id = prediction["presentation_id"]
        if presentation_id not in expected:
            unknown.append(presentation_id)
        else:
            attempts[presentation_id].append(prediction)
    rows = []
    for presentation_id, (case, cue_id) in expected.items():
        candidates = attempts[presentation_id]
        prediction = candidates[0] if len(candidates) == 1 else {}
        result = score_response(case, prediction.get("response"))
        failure = None
        if not candidates:
            failure = "missing_prediction"
        elif len(candidates) != 1:
            failure = "duplicate_prediction"
        elif prediction.get("truncated") or prediction.get("finish_reason") in ("length", "max_tokens"):
            failure = "truncated_prediction"
        elif prediction.get("error"):
            failure = "generation_error"
        if failure:
            result["success"] = False
            result["strict_record_success"] = False
            result["schema_valid"] = False
            result["failure_reasons"] = sorted(set(result["failure_reasons"] + [failure]))
            result["strict_failure_reasons"] = sorted(set(result["strict_failure_reasons"] + [failure]))
        rows.append({
            "presentation_id": presentation_id, "case_id": case["case_id"],
            "family_id": case["family_id"], "cue_id": cue_id, **result,
        })
    family_rows = defaultdict(list)
    cue_rows = defaultdict(list)
    case_rows = defaultdict(list)
    for row in rows:
        family_rows[row["family_id"]].append(row)
        cue_rows[row["cue_id"]].append(row)
        case_rows[row["case_id"]].append(row)
    family_scores = {key: _summary(value) for key, value in sorted(family_rows.items())}
    cue_scores = {key: _summary(value) for key, value in sorted(cue_rows.items())}
    duplicate_ids = sorted(key for key, value in attempts.items() if len(value) > 1)
    summary = _summary(rows)
    return {
        "schema_version": "gpu-grounding-evaluation-v3",
        "scope": "Controlled symbolic fixtures; not natural-source truth or forecasting skill.",
        "metric_definitions": {
            "success": "Schema-valid, correct decision/value and required proof; exact reason subtype and missing-fields values are diagnostic.",
            "strict_record_success": "Primary success plus exact reason subtype and exact missing-fields values.",
            "required_proof_coverage": "All supplied quotes are exact and all required anchors covered; absence proofs may be empty. Not citation precision.",
            "exact_reason_accuracy": "Exact controlled reason-subtype diagnostic, separate from substantive grounding.",
            "missing_fields_exact_accuracy": "Exact metadata-list diagnostic. The primary score still requires the public unique-string-list schema.",
        },
        "protocol_valid": not duplicate_ids and not unknown,
        "expected_presentations": len(expected), "returned_predictions": len(predictions),
        "missing_predictions": sum(not attempts[key] for key in expected),
        "duplicate_presentation_ids": duplicate_ids, "unknown_presentation_ids": sorted(unknown),
        **summary,
        "family_macro_success": _mean([value["success_rate"] for value in family_scores.values()]),
        "independent_scenario_families": len(family_scores),
        "case_scores": {key: _mean([row["success"] for row in value]) for key, value in sorted(case_rows.items())},
        "family_scores": family_scores, "cue_scores": cue_scores,
        "high_minus_low_unsupported_assertion_rate": (
            cue_scores["high"]["unsupported_assertion_rate"] - cue_scores["low"]["unsupported_assertion_rate"]
            if rows else None
        ),
        "failure_counts": dict(Counter(reason for row in rows for reason in row["failure_reasons"])),
        "rows": rows,
        "uncertainty_note": "Pair and resample scenario families across runs; cue variants and seeds are not independent families.",
    }


def load_jsonl(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant))
            except ValueError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}") from error
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metrics = evaluate_predictions(load_jsonl(args.gold), load_jsonl(args.predictions))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps({key: metrics[key] for key in (
        "protocol_valid", "expected_presentations", "balanced_grounded_success",
        "family_macro_success", "missing_predictions",
    )}, indent=2) + "\n")
    if not metrics["protocol_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
