"""Private development comparators: rendered-text rules and two training examples.

Rules understand the owned fixture renderings only. They are not a general source
extractor and never receive case/gold metadata. Scoring is a separate operation.
"""

import copy
import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path

IDENTITY = re.compile(
    r"(?P<provider>[A-Za-z][A-Za-z0-9 ]*?); (?P<count>\d+) "
    r"(?P<gpu>[^;]+?) GPUs per instance; region (?P<region>[^;]+); "
    r"contract (?P<contract>[^.]+)\."
)
PRICE = re.compile(r"USD ([0-9]+\.[0-9]+) per (instance-hour|GPU-hour)")
SCOPE = re.compile(r"for (.+?), ([^,?]+), ([^,?]+), (spot|on-demand)(?:\?| on )")
TIMESTAMP = r"[0-9T:.+-]+Z"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def _time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def parse_rendered(messages):
    """Parse only visible user packet content, preserving exact original spans."""
    if (not isinstance(messages, list) or len(messages) < 2
            or messages[-1].get("role") != "user"):
        raise ValueError("A prompt-only user packet is required")
    user = messages[-1]["content"]
    packet, separator, question = user.rpartition("\n\nQuestion: ")
    if not separator:
        raise ValueError("Unrecognized question delimiter")
    headers = list(re.finditer(r"(?m)^\[([^\]\n]+)\]\n", packet))
    if not headers:
        raise ValueError("No rendered source records")
    records = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(packet)
        body = packet[header.end():end].strip("\n")
        identity, price = IDENTITY.search(body), PRICE.search(body)
        if not identity or not price:
            raise ValueError("Record is outside the declared controlled rendering grammar")
        row = {"source_id": header.group(1), "body": body, **identity.groupdict()}
        row["count"] = int(row["count"])
        if row["count"] <= 0:
            raise ValueError("Nonpositive explicit instance GPU count")
        row["raw_price"] = Decimal(price.group(1))
        row["raw_unit"] = price.group(2)
        row["usd_per_gpu_hour"] = row["raw_price"] / (
            row["count"] if row["raw_unit"] == "instance-hour" else 1
        )
        for key, label in (("effective", "Quote effective"), ("verified", "First verified available")):
            match = re.search(label + rf": ({TIMESTAMP})\.", body)
            if not match:
                raise ValueError("Missing required visible record clock")
            row[key] = _time(match.group(1))
        records.append(row)
    return records, question


def _requested_field(question):
    if "network_bandwidth_gbps" in question:
        return "network_bandwidth_gbps"
    return "gpu_count" if "gpu_count" in question else "usd_per_gpu_hour"


def _citations(records):
    return [{"source_id": row["source_id"], "quote": row["body"]} for row in records]


def _abstain(field, reason, records=()):
    return {"decision": "insufficient_evidence", "answer": None,
            "citations": _citations(records), "reason_code": reason, "missing_fields": [field]}


def _answer(field, record):
    value = record["count"] if field == "gpu_count" else str(record["usd_per_gpu_hour"])
    return {"decision": "answer", "answer": {field: value}, "citations": _citations([record]),
            "reason_code": None, "missing_fields": []}


def _scope_records(records, question):
    match = SCOPE.search(question)
    if not match:
        raise ValueError("Unrecognized controlled question scope")
    values = match.groups()
    selected = records
    for field, value, reason in zip(("provider", "gpu", "region", "contract"), values,
                                    ("provider_not_stated", "gpu_not_stated", "region_not_stated", "contract_not_stated"),
                                    strict=True):
        selected = [row for row in selected if row[field] == value]
        if not selected:
            return [], reason
    return selected, None


def predict_rules(messages):
    """Deterministic grammar-specific control; no case labels or source metadata."""
    records, question = parse_rendered(messages)
    field = _requested_field(question)
    specific = re.search(rf"Using only quote ([^,]+), .*verified available by ({TIMESTAMP})\?", question)
    if specific:
        selected = [row for row in records if row["source_id"] == specific.group(1)]
        if len(selected) != 1:
            raise ValueError("Designated source is not uniquely present")
        if selected[0]["verified"] > _time(specific.group(2)):
            return _abstain(field, "not_verified_at_cutoff", selected)
        return _answer(field, selected[0])
    selected, gap = _scope_records(records, question)
    if gap:
        return _abstain(field, gap)
    if field == "network_bandwidth_gbps":
        return _abstain(field, "field_not_stated")
    if "actually captured" in question:
        requested = re.search(rf" on ({TIMESTAMP})\?", question)
        if not requested:
            raise ValueError("Unrecognized captured-observation question")
        # These fixtures document first availability, not a complete daily tape.
        # No carried quote or future effective date becomes an observed capture.
        if not any(row["verified"].date() == _time(requested.group(1)).date() for row in selected):
            return _abstain(field, "date_not_stated")
        raise ValueError("A same-day first-verification clock alone is not a captured-price label")
    cutoff_match = re.search(rf"As of ({TIMESTAMP}),", question)
    if not cutoff_match:
        raise ValueError("A same-scope numeric answer needs the recognized as-of question")
    cutoff = _time(cutoff_match.group(1))
    eligible = [row for row in selected if row["effective"] <= cutoff and row["verified"] <= cutoff]
    if not eligible:
        return _abstain(field, "not_verified_at_cutoff", selected)
    newest = max(row["effective"] for row in eligible)
    latest = [row for row in eligible if row["effective"] == newest]
    if len({row["usd_per_gpu_hour"] for row in latest}) > 1:
        return _abstain(field, "conflicting_sources", latest)
    return _answer(field, sorted(latest, key=lambda row: row["source_id"])[0])


def predict_always_abstain(messages):
    records, question = parse_rendered(messages)
    # A deliberately broad citation list prevents proof omission from disguising
    # the abstain-only ceiling. It does not identify the actual reason subtype.
    return _abstain(_requested_field(question), "field_not_stated", records)


def predict_answer_all(messages):
    records, question = parse_rendered(messages)
    return _answer(_requested_field(question), records[0])


def control_predictions(rows, predict):
    results = []
    for row in rows:
        result = {"presentation_id": row["presentation_id"], "response": None}
        try:
            result["response"] = predict(row["messages"])
            result["rendering_grammar_covered"] = True
        except (ValueError, KeyError) as error:
            result["error"] = type(error).__name__
            result["rendering_grammar_covered"] = False
        results.append(result)
    return results


def choose_training_demos(training):
    """Select by fixed training-only semantics, never by development model scores."""
    eligible = []
    conflicts = []
    for row in sorted(training, key=lambda item: item["presentation_id"]):
        if row.get("split") != "train" or row.get("cue_id") != "absent":
            continue
        if row["messages"][-1].get("role") != "assistant":
            raise ValueError("Training demonstration has no completed assistant target")
        response = json.loads(row["messages"][-1]["content"])
        records, question = parse_rendered(row["messages"][:-1])
        if response["decision"] == "insufficient_evidence" and response["reason_code"] == "conflicting_sources":
            conflicts.append(row)
        if response["decision"] != "answer" or set(response["answer"]) != {"usd_per_gpu_hour"}:
            continue
        cutoff = re.search(rf"As of ({TIMESTAMP}),", question)
        selected, gap = _scope_records(records, question)
        if not cutoff or gap:
            continue
        allowed = [record for record in selected
                   if record["effective"] <= _time(cutoff.group(1)) and record["verified"] <= _time(cutoff.group(1))]
        chosen = [record for record in allowed if record["source_id"] in
                  {citation["source_id"] for citation in response["citations"]}]
        if chosen and chosen[0]["raw_unit"] == "instance-hour" and len(allowed) < len(selected):
            eligible.append(row)
    if not eligible or not conflicts:
        raise ValueError("Training pool lacks the fixed temporal-fallback and conflict demonstrations")
    chosen = [eligible[0], conflicts[0]]
    if chosen[0]["case_id"] == chosen[1]["case_id"]:
        raise ValueError("Demonstrations must be distinct training cases")
    return chosen


def fewshot_prompts(development, demos):
    if len(demos) != 2 or any(row.get("split") != "train" for row in demos):
        raise ValueError("Exactly two training-only demonstrations are required")
    additions = ["\n\nTwo worked training examples follow. They are examples, not evidence for the current question."]
    for number, demo in enumerate(demos, 1):
        additions.extend([f"\nExample {number} input packet:\n", demo["messages"][-2]["content"],
                          f"\nExample {number} completed response:\n", demo["messages"][-1]["content"]])
    additions.append("\n\nNow answer only the current user packet using its own supplied sources.")
    addition = "".join(additions)
    if "<|" in addition:
        raise ValueError("Training demonstrations must be ordinary text, with no native role markers")
    result = []
    for original in development:
        if original.get("split") != "development" or original["messages"][-1]["role"] != "user":
            raise ValueError("Only development prompts may enter this additional comparator")
        row = copy.deepcopy(original)
        if row["messages"][0]["role"] != "system":
            raise ValueError("A system instruction is required")
        row["messages"][0]["content"] += addition
        result.append(row)
    return result


def prepare(dataset_dir, output_dir, scorer, tokenizer_audit=None):
    """Prediction gets messages only; separate frozen scorer may read dev gold."""
    dataset, output = Path(dataset_dir), Path(output_dir)
    if output.exists():
        raise ValueError("Controls require a fresh immutable output directory")
    development_path = dataset / "development.prompts.jsonl"
    gold_path = dataset / "development.gold.jsonl"
    training_path = dataset / "train.jsonl"
    development = load_jsonl(development_path)
    gold = load_jsonl(gold_path)
    training = load_jsonl(training_path)
    if len(development) != 240 or len(gold) != 80:
        raise ValueError("This private preparation is bounded to the 240-presentation development set")
    if {row["case_id"] for row in development} != {case["case_id"] for case in gold}:
        raise ValueError("Development scorer join is incomplete")
    demos = choose_training_demos(training)
    if {row["case_id"] for row in demos} & {row["case_id"] for row in development}:
        raise ValueError("Training demonstrations overlap development cases")
    prompts = fewshot_prompts(development, demos)
    output.mkdir(parents=True)
    report = {"schema_version": "gpu-grounding-additional-development-controls-v1",
              "scope": "Additional frozen development comparators; not a change to the primary zero-shot base/SFT arms.",
              "dataset_manifest_sha256": sha(dataset / "manifest.json"),
              "source_file_sha256": sha(__file__),
              "input_files": {path.name: sha(path) for path in (development_path, gold_path, training_path)},
              "final_test_files_read": False, "development_presentations": len(development),
              "training_demonstrations": [{"case_id": row["case_id"], "presentation_id": row["presentation_id"],
                                            "sha256": hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()}
                                           for row in demos],
              "rules_input_boundary": "Prediction functions receive only rendered messages. Gold and case/source metadata are read solely by the separate scorer.",
              "rules_limit": "Explicit grammar for the three owned fixture record formats and question patterns. High performance is a controlled-format ceiling, not natural X/news extraction or forecasting evidence.",
              "always_abstain_limit": "Cites all supplied records, gives a generic missing-field reason, and never returns a numeric answer.",
              "answer_all_limit": "Returns the first rendered record's explicit normalized value regardless of the requested scope or evidence sufficiency.",
              "fewshot_policy": "Two training-only examples in ordinary system text; current user packet unchanged. Native GPT-OSS empty-analysis/final policy,4096 prompt cap,2048 output cap; no truncation.",
              "controls": {}}
    for name, predict in (("rules", predict_rules), ("always_abstain", predict_always_abstain),
                          ("answer_all", predict_answer_all)):
        predictions = control_predictions(development, predict)
        write_jsonl(output / f"{name}.predictions.jsonl", predictions)
        metrics = scorer(gold, predictions)
        metrics["scope"] = report["scope"]
        (output / f"{name}.metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        report["controls"][name] = {
            "predictions_sha256": sha(output / f"{name}.predictions.jsonl"),
            "metrics_sha256": sha(output / f"{name}.metrics.json"),
            "rendering_grammar_covered": sum(row["rendering_grammar_covered"] for row in predictions),
            "balanced_grounded_success": metrics["balanced_grounded_success"],
        }
    write_jsonl(output / "fewshot.development.prompts.jsonl", prompts)
    write_jsonl(output / "fewshot.training-demonstrations.jsonl", demos)
    report["fewshot_prompts_sha256"] = sha(output / "fewshot.development.prompts.jsonl")
    if tokenizer_audit is not None:
        report["native_prompt_audit"] = tokenizer_audit(prompts)
    (output / "controls-manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
