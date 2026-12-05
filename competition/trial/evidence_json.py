"""Deterministic bug-report extraction data and strict scoring, without model calls."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from types import MappingProxyType

FIELDS = ("affected_version", "last_working_version", "platform", "error_message")
SPLITS = ("train", "dev", "test")
SYSTEM_PROMPT = (
    "Extract facts about the reporter's affected installation. Return only a JSON object with exactly "
    "these keys: affected_version, last_working_version, platform, error_message. Each key holds an object "
    "with exactly value and evidence. For a stated fact, value is its exact text and evidence is exactly "
    "one complete source line containing that fact, copied verbatim. If unstated, both are null. Do not infer missing "
    "facts or use facts about unrelated installations. Return no markdown or explanation."
)
TEMPLATES = MappingProxyType(
    {
        "train": (
            (
                "Currently running {v}.",
                "The last release that worked was {v}.",
                "This happens on {v}.",
                'The log reports "{v}".',
            ),
            ("Installed release: {v}", "Previously working: {v}", "Operating system: {v}", "Error message: {v}"),
        ),
        "dev": (
            (
                "My active build is {v}.",
                "I last had success with {v}.",
                "My machine uses {v}.",
                'I get the message "{v}".',
            ),
            ("Failing build = {v}", "Known-good build = {v}", "Reporter OS = {v}", "Observed error = {v}"),
        ),
        "test": (
            (
                "The broken installation is version {v}.",
                "Version {v} worked before the update.",
                "I reproduce it under {v}.",
                'The failure says "{v}".',
            ),
            (
                "Release exhibiting this bug -> {v}",
                "Release without this bug -> {v}",
                "Affected host system -> {v}",
                "Failure text -> {v}",
            ),
        ),
    }
)


def _family_split(digest: str) -> str:
    bucket = int(digest[:8], 16) % 10
    return "train" if bucket < 8 else "dev" if bucket == 8 else "test"


def build_examples(split: str, count: int, seed: int = 42) -> list[dict]:
    """Build rows with disjoint record families, version pools and rendering families across splits."""
    if split not in SPLITS or count < 1:
        raise ValueError("split must be train, dev or test, and count must be positive")
    rows = []
    index = 0
    while len(rows) < count:
        family_id = f"{seed}:{index}"
        digest = hashlib.sha256(family_id.encode()).hexdigest()
        index += 1
        if _family_split(digest) != split:
            continue
        rng = random.Random(int(digest, 16))
        major = rng.randrange(*{"train": (1, 50), "dev": (50, 70), "test": (70, 90)}[split])
        minor, patch = rng.randrange(20), rng.randrange(1, 100)
        values = (
            f"{major}.{minor}.{patch}",
            f"{major}.{minor}.{patch - 1}",
            rng.choice(("Ubuntu 24.04", "Windows 11", "macOS 15", "Debian 12")),
            f"E_{rng.choice(('RESET', 'TIMEOUT', 'WRITE', 'PERMISSION'))}_{digest[8:14].upper()}",
        )
        template_index = rng.randrange(len(TEMPLATES[split]))
        target, sentences = {}, []
        for field, value, template in zip(FIELDS, values, TEMPLATES[split][template_index], strict=True):
            present = rng.random() >= 0.3
            quote = template.format(v=value) if present else None
            target[field] = {"value": value if present else None, "evidence": quote}
            if quote is not None:
                sentences.append(quote)
        has_distractor = rng.random() < 0.5
        if has_distractor:
            sentences.append(f"An unrelated service runs release {major + 100}.0.0 on FreeBSD 14.")
        rng.shuffle(sentences)
        source = f"Bug report {digest[16:24]}: saving a document fails.\n" + "\n".join(sentences)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": source}]
        if split == "train":
            messages.append({"role": "assistant", "content": json.dumps(target, ensure_ascii=False)})
        rows.append(
            {
                "id": f"issue-{digest[:16]}",
                "family_id": family_id,
                "template_family": f"{split}-{template_index}",
                "split": split,
                "has_distractor": has_distractor,
                "source": source,
                "target": target,
                "messages": messages,
            }
        )
    return rows


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant: {value}")


def parse_response(response: str) -> dict:
    """Parse the exact schema; reject duplicate keys, extra text, invalid types and half-null fields."""
    parsed = json.loads(response, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(parsed, dict) or set(parsed) != set(FIELDS):
        raise ValueError("response must have exactly the four extraction fields")
    for field in FIELDS:
        entry = parsed[field]
        if not isinstance(entry, dict) or set(entry) != {"value", "evidence"}:
            raise ValueError(f"{field} must have exactly value and evidence")
        value, evidence = entry["value"], entry["evidence"]
        if value is None and evidence is None:
            continue
        if not isinstance(value, str) or not value or not isinstance(evidence, str) or not evidence:
            raise ValueError(f"{field} must hold two nonempty strings or two nulls")
    return parsed


def score_response(example: dict, response: str) -> dict:
    """Score raw text against gold; evidence must match the complete supporting source line."""
    target = example["target"]
    score = {
        "schema_valid": 0,
        "complete_record": 0,
        "correct_fields": 0,
        "supported_fields": 0,
        "predicted_fields": 0,
        "expected_missing": sum(target[field]["value"] is None for field in FIELDS),
        "predicted_missing": 0,
        "correct_missing": 0,
    }
    try:
        parsed = parse_response(response)
    except (ValueError, TypeError, RecursionError):
        return score
    score["schema_valid"] = 1
    for field in FIELDS:
        actual, expected = parsed[field], target[field]
        correct = actual["value"] == expected["value"]
        score["correct_fields"] += int(correct)
        if actual["value"] is None:
            score["predicted_missing"] += 1
            score["correct_missing"] += int(correct)
        else:
            score["predicted_fields"] += 1
            supported = (
                correct
                and actual["evidence"] in example["source"].splitlines()
                and actual["evidence"] == expected["evidence"]
            )
            score["supported_fields"] += int(supported)
    score["complete_record"] = int(
        score["correct_fields"] == len(FIELDS) and score["supported_fields"] == score["predicted_fields"]
    )
    return score


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate_predictions(examples: list[dict], predictions: dict[str, str]) -> dict:
    """Count missing predictions as failures and reject unexpected or duplicate dataset IDs."""
    ids = [row["id"] for row in examples]
    if not examples or len(set(ids)) != len(ids):
        raise ValueError("evaluation requires a nonempty dataset with unique IDs")
    unknown = set(predictions) - set(ids)
    if unknown:
        raise ValueError(f"predictions contain unknown IDs: {sorted(unknown)[:5]}")
    scores = [score_response(row, predictions.get(row["id"], "")) for row in examples]
    totals = {key: sum(score[key] for score in scores) for key in scores[0]}
    return {
        "records": len(examples),
        "missing_predictions": sum(row_id not in predictions for row_id in ids),
        "schema_valid_rate": totals["schema_valid"] / len(examples),
        "complete_record_accuracy": totals["complete_record"] / len(examples),
        "field_accuracy": totals["correct_fields"] / (len(examples) * len(FIELDS)),
        "evidence_validity": _rate(totals["supported_fields"], totals["predicted_fields"]),
        "unsupported_field_rate": _rate(
            totals["predicted_fields"] - totals["supported_fields"], totals["predicted_fields"]
        ),
        "abstention_precision": _rate(totals["correct_missing"], totals["predicted_missing"]),
        "abstention_recall": _rate(totals["correct_missing"], totals["expected_missing"]),
        "counts": totals,
    }


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="write reproducible train/dev/test JSONL files")
    generate.add_argument("--output-dir", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=42)
    for split, count in zip(SPLITS, (2000, 200, 500), strict=True):
        generate.add_argument(f"--{split}-count", type=int, default=count)
    score = commands.add_parser("score", help="score JSONL predictions with id and response fields")
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        paths = {split: args.output_dir / f"{split}.jsonl" for split in SPLITS}
        if any(path.exists() for path in paths.values()):
            parser.error("output files already exist; choose a fresh output directory")
        rows = {split: build_examples(split, getattr(args, f"{split}_count"), args.seed) for split in SPLITS}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split, path in paths.items():
            with path.open("x", encoding="utf-8") as stream:
                for row in rows[split]:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        result = {split: {"path": str(paths[split]), "rows": len(rows[split])} for split in SPLITS}
    else:
        predictions = {}
        for row in _read_jsonl(args.predictions):
            if row["id"] in predictions:
                raise ValueError(f"duplicate prediction ID: {row['id']}")
            truncated = row.get("truncated", False)
            if not isinstance(truncated, bool):
                raise ValueError("prediction truncated flag must be a JSON boolean")
            predictions[row["id"]] = "" if truncated else row["response"]
        result = evaluate_predictions(_read_jsonl(args.dataset), predictions)
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
