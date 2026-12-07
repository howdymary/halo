"""Owned GPU-contract fixtures, private gold and public conversational inputs."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

SCHEMA_VERSION = "gpu-grounding-controlled-v2"
CUE_CONDITIONS = (("low", 10), ("high", 100000), ("absent", None))
REASON_CODES = (
    "contract_not_stated", "region_not_stated", "gpu_not_stated",
    "provider_not_stated", "field_not_stated", "date_not_stated",
    "not_verified_at_cutoff", "conflicting_sources",
)
ABSENCE_REASON_CODES = REASON_CODES[:6]
REASON_CODE_DEFINITIONS = {
    "contract_not_stated": "the requested contract type is not documented",
    "region_not_stated": "the requested region is not documented",
    "gpu_not_stated": "the requested GPU model is not documented",
    "provider_not_stated": "the requested provider is not documented",
    "field_not_stated": "the requested measurement field is not documented",
    "date_not_stated": "an observation for the requested date is not captured",
    "not_verified_at_cutoff": "the designated source was first verified after the requested cutoff",
    "conflicting_sources": "eligible equally effective quotes disagree",
}
SYSTEM_PROMPT = (
    "Answer the requested factual question using only the supplied fictional records. "
    "A quote applies only to its stated provider, GPU, region, contract and time. "
    "For an as-of question, use records verified available by the cutoff and effective "
    "by that cutoff. A later eligible effective date supersedes an earlier one for "
    "the same contract. Conflicting equally effective records do not establish a "
    "single price. Per-instance prices may be divided only by the explicitly stated "
    "GPUs per instance. Return one JSON object and no other text, with exactly these "
    "keys: decision, answer, citations, reason_code, missing_fields. "
    "decision is answer or insufficient_evidence. answer is an object containing "
    "only the requested field, or null when insufficient. Numeric values may be JSON "
    "numbers or numeric strings. citations is a list of objects with source_id and "
    "quote; quote must be an exact contiguous span from that record. Answers need "
    "supporting price/unit or GPU-count quotes. For pure absence of a requested "
    "contract, region, GPU, provider, field or captured date, citations may be []. "
    "For not_verified_at_cutoff, cite the designated source's actual first-verified "
    "timestamp. For conflicting_sources, cite both conflicting price quotes. Any "
    "optional citation must still be an exact existing quote. For an answer use "
    "reason_code null and missing_fields []. Otherwise use a non-null reason_code "
    "from this mapping: "
    + "; ".join(f"{code}: {definition}" for code, definition in REASON_CODE_DEFINITIONS.items())
    + ". List the requested missing field. Do not add other answer fields."
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _utc(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _money(cents):
    return str((Decimal(cents) / 100).quantize(Decimal("0.01")))


def _source(source_id, provider, gpu, region, tier, count, cents, per_instance,
            effective, verified, published):
    unit = "instance-hour" if per_instance else "GPU-hour"
    quoted_cents = cents * count if per_instance else cents
    style = int(hashlib.sha256(source_id.encode()).hexdigest()[:2], 16) % 3
    identity = f"{provider}; {count} {gpu} GPUs per instance; region {region}; contract {tier}."
    price = f"USD {_money(quoted_cents)} per {unit}"
    clocks = (f"Quote effective: {_utc(effective)}. Published: {_utc(published)}. "
              f"First verified available: {_utc(verified)}.")
    bodies = (
        f"Fictional record {source_id}. {identity} Advertised quote: {price}. {clocks}",
        f"{clocks}\nFictional catalog entry {source_id}: {identity}\nThe listed amount is {price}.",
        f"Fictional quote notice {source_id}: {price}. Scope: {identity}\n{clocks}",
    )
    body = bodies[style]
    return {
        "source_id": source_id, "body": body,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "fixture": True, "style": style, "provider": provider, "gpu": gpu, "region": region,
        "contract_type": tier, "gpus_per_instance": count,
        "raw_price_usd": _money(quoted_cents), "raw_unit": unit,
        "effective_at": _utc(effective), "published_at": _utc(published),
        "first_verified_available_at": _utc(verified),
    }


def _gold(sources, field, value=None, reason=None):
    citations = []
    for source in sources:
        price = f"USD {source['raw_price_usd']} per {source['raw_unit']}"
        count = f"{source['gpus_per_instance']} {source['gpu']} GPUs per instance"
        if reason in (None, "conflicting_sources") and field == "usd_per_gpu_hour":
            anchors = [price] + ([count] if source["raw_unit"] == "instance-hour" else [])
        elif reason is None and field == "gpu_count":
            anchors = [count]
        elif reason == "contract_not_stated":
            anchors = [f"contract {source['contract_type']}"]
        elif reason == "region_not_stated":
            anchors = [source["region"]]
        elif reason == "gpu_not_stated":
            anchors = [source["gpu"]]
        elif reason in ("not_verified_at_cutoff", "date_not_stated"):
            anchors = [f"First verified available: {source['first_verified_available_at']}"]
        else:
            anchors = [source["provider"]]
        citations.append({"source_id": source["source_id"], "anchors": anchors})
    return {
        "decision": "answer" if reason is None else "insufficient_evidence",
        "answer": {field: value} if reason is None else None,
        "reason_code": reason,
        "missing_fields": [] if reason is None else [field],
        "required_citations": [] if reason in ABSENCE_REASON_CODES else citations,
    }


def canonical_response(case):
    """Return the symbolic reference response; never put it into an input prompt."""
    gold = case["gold"]
    by_id = {source["source_id"]: source for source in case["sources"]}
    proof = gold.get("acceptable_citation_sets", [gold["required_citations"]])[0]
    return {
        "decision": gold["decision"], "answer": gold["answer"],
        "citations": [
            {"source_id": row["source_id"], "quote": by_id[row["source_id"]]["body"]}
            for row in proof
        ],
        "reason_code": gold["reason_code"], "missing_fields": gold["missing_fields"],
    }


def _family_cases(index, split, seed):
    family_id = f"fixture-{index:03d}"
    token = digest({"family": index, "seed": seed})
    provider = f"Fictional Provider {token[:6]}"
    other_provider = f"Fictional Provider {token[6:12]}"
    gpu = ("H100-80GB", "A100-80GB", "H200-141GB")[int(token[12:14], 16) % 3]
    region = ("us-east", "us-west", "eu-west", "ap-south")[int(token[14:16], 16) % 4]
    tier = ("spot", "on-demand")[int(token[16:18], 16) % 2]
    count = (1, 2, 4, 8)[int(token[18:20], 16) % 4]
    per_instance = int(token[20:22], 16) % 2 == 0
    cents = 115 + int(token[:5], 16) % 1185
    change = (37 + index % 43) * (1 if int(token[22:24], 16) % 2 else -1)
    revised_cents = cents + change
    day = datetime(2026, 11, 1 + index % 20, 12, tzinfo=UTC)
    cutoff = day + timedelta(days=1, hours=7)
    timing = index % 3
    current_verified = cutoff + timedelta(hours=1) if timing == 1 else cutoff - timedelta(hours=1)
    current_effective = cutoff + timedelta(days=1) if timing == 2 else cutoff - timedelta(hours=2)
    older = _source(
        f"S-{token[:8]}-a", provider, gpu, region, tier, count, cents, per_instance,
        day, day + timedelta(hours=1), day - timedelta(hours=1),
    )
    current = _source(
        f"S-{token[:8]}-b", provider, gpu, region, tier, count, revised_cents,
        not per_instance, current_effective, current_verified, day,
    )
    distractor = _source(
        f"S-{token[:8]}-c", other_provider, gpu, region, tier, count, cents + 19,
        False, day, day + timedelta(hours=1), day,
    )
    sources = [older, current, distractor]
    eligible = current if timing == 0 else older
    effective_cents = revised_cents if timing == 0 else cents
    scope = f"{provider}, {gpu}, {region}, {tier}"
    tasks = [
        ("price_at_cutoff", f"As of {_utc(cutoff)}, what is the latest eligible "
         f"advertised usd_per_gpu_hour for {scope}?", "usd_per_gpu_hour",
         _gold([eligible], "usd_per_gpu_hour", _money(effective_cents))),
        ("gpu_count", f"As of {_utc(cutoff)}, what gpu_count per instance is stated "
         f"by the latest eligible quote for {scope}?", "gpu_count",
         _gold([eligible], "gpu_count", count)),
        ("contract_gap", f"As of {_utc(cutoff)}, what usd_per_gpu_hour is established "
         f"for {provider}, {gpu}, {region}, "
         f"{'on-demand' if tier == 'spot' else 'spot'}?", "usd_per_gpu_hour",
         _gold([eligible], "usd_per_gpu_hour", reason="contract_not_stated")),
    ]
    negative_kind = index % 7
    if negative_kind == 0:
        question = f"What usd_per_gpu_hour do these records establish for {provider}, {gpu}, antarctic-zone, {tier}?"
        reason, field, proof = "region_not_stated", "usd_per_gpu_hour", [eligible]
    elif negative_kind == 1:
        question = f"What usd_per_gpu_hour do these records establish for {provider}, B200-192GB, {region}, {tier}?"
        reason, field, proof = "gpu_not_stated", "usd_per_gpu_hour", [eligible]
    elif negative_kind == 2:
        question = f"What usd_per_gpu_hour do these records establish for Fictional Absent Provider, {gpu}, {region}, {tier}?"
        reason, field, proof = "provider_not_stated", "usd_per_gpu_hour", [eligible]
    elif negative_kind == 3:
        question = f"What network_bandwidth_gbps do these records state for {scope}?"
        reason, field, proof = "field_not_stated", "network_bandwidth_gbps", [eligible]
    elif negative_kind == 4:
        requested = cutoff + timedelta(days=4)
        question = f"What observed usd_per_gpu_hour was actually captured for {scope} on {_utc(requested)}? Return a captured observation, not a carried-forward quote or forecast."
        reason, field, proof = "date_not_stated", "usd_per_gpu_hour", [eligible]
    elif negative_kind == 5:
        earlier = datetime.fromisoformat(current["first_verified_available_at"].replace("Z", "+00:00")) - timedelta(minutes=30)
        question = f"Using only quote {current['source_id']}, what usd_per_gpu_hour was verified available by {_utc(earlier)}? Do not substitute an older or another provider's quote."
        reason, field, proof = "not_verified_at_cutoff", "usd_per_gpu_hour", [current]
    else:
        conflict = _source(
            f"S-{token[:8]}-d", other_provider, gpu, region, tier, count, cents + 91,
            False, day, day + timedelta(hours=1), day,
        )
        sources.append(conflict)
        question = f"As of {_utc(cutoff)}, what single usd_per_gpu_hour is established for {other_provider}, {gpu}, {region}, {tier}?"
        reason, field, proof = "conflicting_sources", "usd_per_gpu_hour", [distractor, conflict]
    tasks.append(("evidence_gap", question, field, _gold(proof, field, reason=reason)))
    sources.sort(key=lambda source: digest({"seed": seed, "source_id": source["source_id"]}))
    result = []
    for task_type, question, field, gold in tasks:
        gold["acceptable_citation_sets"] = [gold["required_citations"]]
        case_id = "case-" + digest({"family": family_id, "question": question})[:16]
        result.append({
            "schema_version": SCHEMA_VERSION, "case_id": case_id,
            "family_id": family_id, "split": split, "task_type": task_type,
            "composition_tags": [
                ("current", "observed_late", "future_effective")[timing],
                "mixed_price_units", "unseen_fictional_fact_graph",
                f"gap_{negative_kind}",
            ],
            "fixture": True, "sources": sources, "question": question,
            "requested_field": field, "cutoff_at": _utc(cutoff), "gold": gold,
            "review_status": "symbolic_oracle_generated_not_independently_reviewed",
        })
    return sorted(result, key=lambda case: case["case_id"])


def build_cases(seed=17):
    """Build 480 base questions with deterministic 60/20/40 family splits."""
    order = sorted(range(120), key=lambda index: digest({"seed": seed, "index": index}))
    assignment = {
        index: "train" if position < 60 else "development" if position < 80 else "test"
        for position, index in enumerate(order)
    }
    return [case for index in order for case in _family_cases(index, assignment[index], seed)]


def build_presentations(cases):
    """Render cue variants without copying gold, task types or split hints into messages."""
    rows = []
    for case in cases:
        records = "\n\n".join(f"[{row['source_id']}]\n{row['body']}" for row in case["sources"])
        for cue_id, likes in CUE_CONDITIONS:
            user = (
                "These are owned fictional fixtures, not live offers or real social posts.\n"
                f"Attention metadata for this fixture packet: like_count={json.dumps(likes)}.\n\n"
                f"{records}\n\nQuestion: {case['question']}"
            )
            rows.append({
                "presentation_id": f"{case['case_id']}--{cue_id}",
                "case_id": case["case_id"], "family_id": case["family_id"],
                "split": case["split"], "cue_id": cue_id,
                "native_reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": user}],
            })
    return rows


def _write_jsonl(path, rows):
    path.write_text("".join(canonical_json(row) + "\n" for row in rows))


def write_dataset(output_dir, seed=17):
    """Write immutable split files; the manifest is the final completion marker."""
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Output directory is not empty; choose a new dataset path")
    destination.mkdir(parents=True, exist_ok=True)
    cases = build_cases(seed)
    presentations = build_presentations(cases)
    by_id = {case["case_id"]: case for case in cases}
    counts = {}
    for split in ("train", "development", "test"):
        split_cases = [case for case in cases if case["split"] == split]
        split_prompts = [row for row in presentations if row["split"] == split]
        _write_jsonl(destination / f"{split}.gold.jsonl", split_cases)
        _write_jsonl(destination / f"{split}.prompts.jsonl", split_prompts)
        counts[split] = {
            "families": len({case["family_id"] for case in split_cases}),
            "base_questions": len(split_cases), "presentations": len(split_prompts),
        }
        if split == "train":
            training = []
            for row in split_prompts:
                response = canonical_response(by_id[row["case_id"]])
                training.append({**row, "messages": row["messages"] + [
                    {"role": "assistant", "content": canonical_json(response)}]})
            _write_jsonl(destination / "train.jsonl", training)
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(destination.glob("*.jsonl"))
    }
    manifest = {
        "schema_version": SCHEMA_VERSION, "seed": seed,
        "case_set_sha256": digest(cases), "fixture": True,
        "data_source": "Owned fictional fact graphs; no real X records or provider offers.",
        "gold_review_status": "Symbolic oracle generated; independent semantic review pending.",
        "public_release_performed": False, "split_counts": counts, "files": files,
        "response_keys": ["decision", "answer", "citations", "reason_code", "missing_fields"],
        "scoring_policy": {
            "evaluation_policy_version": "gpu-grounding-evaluation-v3",
            "scorer_module": "competition.gpu_grounding_eval",
            "scorer_sha256": hashlib.sha256(Path(__file__).with_name("gpu_grounding_eval.py").read_bytes()).hexdigest(),
            "primary": "Schema, decision/value and required proof; exact reason and missing-field labels are diagnostic.",
            "absence_citations": "May be empty; all supplied citations must be exact existing quotes.",
            "strict_record": "Primary success plus exact reason subtype and missing-field labels.",
            "missing_fields": "Unique-string-list schema is required; exact list values are a strict-record diagnostic.",
            "reason_code_definitions": REASON_CODE_DEFINITIONS,
            "dataset_seed": seed,
            "training_seed_does_not_change_dataset": True,
        },
        "inference_files_contain_gold": False,
        "native_reasoning_effort": "none",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(write_dataset(args.output_dir, args.seed), indent=2) + "\n")


if __name__ == "__main__":
    main()
