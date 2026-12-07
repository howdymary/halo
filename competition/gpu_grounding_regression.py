"""Frozen owned generic tasks for a limited post-training regression diagnostic."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA_VERSION = "gpu-grounding-generic-regression-v1"
SCOPE = "24 owned short generic tasks; a limited diagnostic, not a broad capability or safety benchmark."
SYSTEM_PROMPT = (
    'Complete the supplied elementary task. Return exactly one JSON object with the single key "answer". '
    "Use a JSON number for a numeric answer, a JSON boolean for yes/no, a JSON string for text, "
    "and a JSON array for a list. Include no prose or code fence."
)
# Tuple-valued references become JSON arrays only in the separate private key.
TASKS = (
    ("arithmetic", "01", "What is 7 + 8?", 15),
    ("arithmetic", "02", "What is 23 - 9?", 14),
    ("arithmetic", "03", "What is 6 multiplied by 7?", 42),
    ("arithmetic", "04", "What is 48 divided by 6?", 8),
    ("comparison", "01", "Is 17 greater than 19?", False),
    ("comparison", "02", "Which number is smaller: -4 or 2?", -4),
    ("comparison", "03", "Are the numbers 12 and 12 equal?", True),
    ("comparison", "04", "Is 3.5 less than 3.05?", False),
    ("string", "01", 'Reverse the characters in "crate".', "etarc"),
    ("string", "02", 'Convert "mint" to uppercase.', "MINT"),
    ("string", "03", 'Return the first three characters of "planet".', "pla"),
    ("string", "04", 'Join "red" and "oak" with one hyphen between them.', "red-oak"),
    ("ordering", "01", "Sort [4, 1, 3, 2] in ascending numeric order.", (1, 2, 3, 4)),
    ("ordering", "02", "Sort [-1, 5, 0, -3] in descending numeric order.", (5, 0, -1, -3)),
    ("ordering", "03", "What is the second-smallest number in [8, 2, 5, 1]?", 2),
    ("ordering", "04", 'Sort ["pear", "apple", "fig"] alphabetically.', ("apple", "fig", "pear")),
    ("logic", "01", "Evaluate the Boolean expression: true AND false.", False),
    ("logic", "02", "Evaluate the Boolean expression: false OR true.", True),
    ("logic", "03", "Evaluate the Boolean expression: NOT false.", True),
    ("logic", "04", "Is exactly one of the two Boolean values [true, true] true?", False),
    ("list", "01", "What is the sum of the numbers in [2, 4, 6]?", 12),
    ("list", "02", 'How many elements are in ["a", "b", "c", "d"]?', 4),
    ("list", "03", 'Return the first element of ["blue", "green", "red"].', "blue"),
    ("list", "04", "Remove every zero from [0, 2, 0, 3], preserving the order of the other elements.", (2, 3)),
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_regression():
    """Return fresh prompt records and a separate private gold mapping; neither is training data."""
    prompts, gold = [], {}
    for category, number, question, expected in TASKS:
        identifier = f"regression-{category}-{number}"
        prompts.append(
            {
                "presentation_id": identifier,
                "split": "regression",
                "category": category,
                "native_reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
            }
        )
        gold[identifier] = {
            "category": category,
            "answer": list(expected) if isinstance(expected, tuple) else expected,
        }
    return prompts, gold


def fixture_sha256():
    """Hash the seed-independent frozen prompts and reference key together."""
    prompts, gold = build_regression()
    return hashlib.sha256(
        canonical_json({"schema_version": SCHEMA_VERSION, "prompts": prompts, "gold": gold}).encode()
    ).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _parse_response(text):
    if not isinstance(text, str):
        raise ValueError("Response must be complete JSON text")
    parsed = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(parsed, dict) or set(parsed) != {"answer"}:
        raise ValueError("Expected exactly the answer field")
    return parsed["answer"]


def _same_answer(actual, expected):
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same_answer(left, right) for left, right in zip(actual, expected, strict=True))
        )
    return type(actual) is type(expected) and actual == expected


def score_regression(gold, predictions):
    """Score strict final JSON against the private key; failures stay in the denominator."""
    attempts = defaultdict(list)
    unknown = malformed = 0
    for prediction in predictions:
        if not isinstance(prediction, dict) or not isinstance(prediction.get("presentation_id"), str):
            malformed += 1
        elif prediction["presentation_id"] not in gold:
            unknown += 1
        else:
            attempts[prediction["presentation_id"]].append(prediction)
    rows = []
    for identifier, reference in gold.items():
        candidates = attempts[identifier]
        failures = []
        parsed = correct = False
        if not candidates:
            failures.append("missing")
        elif len(candidates) != 1:
            failures.append("duplicate")
        else:
            prediction = candidates[0]
            if prediction.get("truncated") or prediction.get("finish_reason") in ("length", "max_tokens", "timeout"):
                failures.append("truncated")
            if prediction.get("error") or prediction.get("finish_reason") == "error":
                failures.append("error")
            try:
                answer = _parse_response(prediction.get("response"))
                parsed = True
                correct = _same_answer(answer, reference["answer"])
                if not correct:
                    failures.append("wrong_answer")
            except (TypeError, ValueError):
                failures.append("invalid_json_or_schema")
        rows.append(
            {
                "presentation_id": identifier,
                "category": reference["category"],
                "parsed": parsed,
                "correct": correct and not failures,
                "failures": failures,
            }
        )
    categories = sorted({row["category"] for row in rows})
    counts = Counter(failure for row in rows for failure in row["failures"])
    correct_count = sum(row["correct"] for row in rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "tasks": len(rows),
        "correct": correct_count,
        "accuracy": correct_count / len(rows) if rows else None,
        "failure_counts": dict(sorted(counts.items())),
        "unknown_predictions": unknown,
        "malformed_predictions": malformed,
        "by_category": {
            category: {
                "tasks": sum(row["category"] == category for row in rows),
                "correct": sum(row["correct"] for row in rows if row["category"] == category),
            }
            for category in categories
        },
        "rows": rows,
    }


def write_regression(output_dir):
    """Export prompt-only JSONL and a separate private key to a fresh directory."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    prompts, gold = build_regression()
    prompt_path = destination / "regression.prompts.jsonl"
    gold_path = destination / "regression.gold.json"
    prompt_path.write_text("".join(canonical_json(row) + "\n" for row in prompts))
    gold_path.write_text(canonical_json(gold) + "\n")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "tasks": len(prompts),
        "training_use": False,
        "fixture_sha256": fixture_sha256(),
        "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (prompt_path, gold_path)},
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(write_regression(args.output_dir), indent=2) + "\n")


if __name__ == "__main__":
    main()
