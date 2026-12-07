"""Offline integrity checks for review-pending reader price-claim candidates.

No model, network, qualification, forecasting or rights decision occurs here.
Hashes bind caller-supplied bytes; they do not independently prove source time,
truth, semantic entailment, permission or the identity of the caller.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

INPUT_SCHEMA = "gpu-reader-signal-input-v1"
OUTPUT_SCHEMA = "gpu-reader-signal-candidate-v1"
MAX_INPUT_BYTES = 512 * 1024
MAX_SOURCE_BYTES = 64 * 1024
MAX_SOURCES = 32
MAX_CITATIONS = 16
PRICE_FIELD = "usd_per_gpu_hour"
PRICE_UNIT = "USD per GPU-hour"
IDENTITY_FIELDS = {"provider", "sku", "gpu_model", "gpu_memory_gb", "gpu_count", "region", "contract"}
RESPONSE_FIELDS = {"decision", "answer", "citations", "reason_code", "missing_fields"}
CLOCK_FIELDS = ("published_at", "first_observed_at", "retrieved_at", "available_at")
ROOT = Path(__file__).resolve().parents[1]


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_sha256(value):
    return sha_text(canonical_json(value))


def collector_record_sha256(record):
    """Hash the entire declared collector record except this hash's own field."""
    return canonical_sha256({key: value for key, value in record.items() if key != "collector_record_sha256"})


def strict_json(text):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate_json_field:" + key)
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("nonfinite_json_number:" + value)

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    # Also rejects finite-looking exponents such as 1e999 that overflow float.
    canonical_json(value).encode("utf-8")
    return value


def _stamp(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})", value
    ):
        raise ValueError("complete_timezone_timestamp_required")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _label(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 160 and value.isprintable()


def _identity(value):
    if not isinstance(value, dict) or set(value) != IDENTITY_FIELDS:
        return False
    unknown = {"unknown", "unverified", "unspecified", "n/a", "none", "tbd"}
    if any(not _label(value[key]) or value[key].strip().casefold() in unknown for key in ("provider", "sku", "gpu_model", "region")):
        return False
    if any(type(value[key]) is not int or value[key] <= 0 for key in ("gpu_memory_gb", "gpu_count")):
        return False
    contract = value["contract"]
    return (
        isinstance(contract, dict) and bool(contract) and len(canonical_json(contract)) <= 2048
        and all(_label(key) and _label(item) and item.strip().casefold() not in unknown for key, item in contract.items())
    )


def _receipt(raw_text):
    return {
        "schema_version": OUTPUT_SCHEMA,
        "status": "candidate_review_pending",
        "outcome": "rejected",
        "raw_input_sha256": sha_text(raw_text),
        "bridge_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "issues": [],
        "unknowns": [],
        "candidate": None,
        "literal_citations": [],
        "semantic_entailment_review": "unknown",
        "provenance_limit": "Caller-supplied hashes and clocks establish integrity checks only, not independent vintage, truth or permission.",
    }


def bridge_json(raw_text):
    """Retain one bounded envelope and return only review-pending candidates/failures.

    Native predictions use generate_rows' response/error/truncated/protocol_valid/
    finish_reason/rendered_prompt_sha256 fields. The final response is not repaired
    or searched out of raw reasoning. Oversize input is hashed, never expanded.
    """
    result = _receipt(raw_text)
    if len(raw_text.encode("utf-8")) > MAX_INPUT_BYTES:
        result["issues"].append({"code": "input_size_exceeded", "path": "$"})
        result["raw_input_retention"] = "Oversize body omitted; keep the original input file privately."
        return result
    result["raw_input"] = raw_text
    try:
        envelope = strict_json(raw_text)
    except (ValueError, TypeError, RecursionError, OverflowError) as error:
        result["issues"].append({"code": "invalid_input_json", "path": "$", "detail": str(error)})
        return result
    result["input_canonical_sha256"] = canonical_sha256(envelope)
    if not isinstance(envelope, dict):
        result["issues"].append({"code": "input_object_required", "path": "$"})
        return result

    def issue(code, path, *, unknown=False):
        result["issues"].append({"code": code, "path": path})
        if unknown and path not in result["unknowns"]:
            result["unknowns"].append(path)

    if envelope.get("schema_version") != INPUT_SCHEMA:
        issue("unsupported_input_schema", "schema_version")
    if envelope.get("requested_field") != PRICE_FIELD or envelope.get("unit") != PRICE_UNIT:
        issue("unsupported_requested_field_or_unit", "requested_field/unit", unknown=True)
    target = envelope.get("target_identity")
    if not _identity(target):
        issue("complete_target_identity_required", "target_identity", unknown=True)
    age = envelope.get("max_source_age_seconds")
    if type(age) is not int or not 0 < age <= 366 * 86400:
        issue("explicit_bounded_source_age_required", "max_source_age_seconds", unknown=True)
        age = None
    try:
        cutoff = _stamp(envelope.get("information_cutoff"))
    except (ValueError, TypeError, OverflowError):
        cutoff = None
        issue("invalid_or_unknown_cutoff", "information_cutoff", unknown=True)
    reader = envelope.get("reader")
    reader = reader if isinstance(reader, dict) else {}
    revision = reader.get("model_revision")
    if not _label(reader.get("model_id")) or not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        issue("pinned_reader_identity_required", "reader.model_id/model_revision", unknown=True)
    for name in ("template_sha256", "native_parser_sha256"):
        if not _hash(reader.get(name)):
            issue("reader_provenance_hash_required", "reader." + name, unknown=True)
    try:
        frozen = _stamp(reader.get("model_frozen_at"))
        generated = _stamp(envelope.get("prediction_generated_at"))
        if cutoff is not None and (frozen > cutoff or generated < cutoff):
            issue("reader_or_prediction_clock_mismatch", "reader.model_frozen_at/prediction_generated_at")
    except (ValueError, TypeError, OverflowError):
        issue("reader_or_prediction_clock_unknown", "reader.model_frozen_at/prediction_generated_at", unknown=True)
    adapter_hashes = [reader.get(key) for key in ("adapter_weight_sha256", "adapter_config_sha256")]
    if any(key not in reader for key in ("adapter_weight_sha256", "adapter_config_sha256")) or not (
        all(item is None for item in adapter_hashes) or all(_hash(item) for item in adapter_hashes)
    ):
        issue("explicit_base_or_paired_adapter_hashes_required", "reader.adapter_hashes", unknown=True)
    prompt = envelope.get("rendered_prompt")
    prompt_hash = envelope.get("rendered_prompt_sha256")
    if not isinstance(prompt, str) or not prompt or not _hash(prompt_hash) or sha_text(prompt) != prompt_hash:
        issue("rendered_prompt_hash_mismatch_or_unknown", "rendered_prompt_sha256", unknown=True)
    prediction = envelope.get("prediction")
    prediction = prediction if isinstance(prediction, dict) else {}
    if not _hash(envelope.get("prediction_sha256")) or canonical_sha256(prediction) != envelope.get("prediction_sha256"):
        issue("prediction_hash_mismatch_or_unknown", "prediction_sha256", unknown=True)
    if prediction.get("rendered_prompt_sha256") != prompt_hash or not _hash(prompt_hash):
        issue("prediction_prompt_mismatch", "prediction.rendered_prompt_sha256")
    if not _label(prediction.get("presentation_id")):
        issue("presentation_id_required", "prediction.presentation_id", unknown=True)
    if prediction.get("protocol_valid") is not True or prediction.get("truncated") is not False:
        issue("invalid_or_unknown_native_completion", "prediction.protocol_valid/truncated", unknown=True)
    if prediction.get("error") is not None or "error" not in prediction or prediction.get("finish_reason") != "stop":
        issue("failed_or_unfinished_native_prediction", "prediction.error/finish_reason")
    sources = envelope.get("sources")
    if not isinstance(sources, list) or len(sources) > MAX_SOURCES:
        issue("bounded_source_list_required", "sources")
        sources = []
    by_id = {}
    hash_checked_sources = set()
    for index, record in enumerate(sources):
        if not isinstance(record, dict) or not _label(record.get("source_id")):
            issue("source_id_required", f"sources[{index}]", unknown=True)
            continue
        source_id = record["source_id"]
        if source_id in by_id:
            issue("duplicate_source_id", f"sources[{index}].source_id")
        by_id[source_id] = record
        hash_checked_sources.discard(source_id)
        source_path = "sources." + source_id
        text = record.get("source_text")
        body_matches = isinstance(text, str) and _hash(record.get("content_sha256")) and sha_text(text) == record.get("content_sha256")
        record_matches = _hash(record.get("collector_record_sha256")) and collector_record_sha256(record) == record.get("collector_record_sha256")
        if not body_matches:
            issue("source_body_hash_mismatch_or_unknown", source_path, unknown=True)
        if not record_matches:
            issue("collector_record_hash_mismatch_or_unknown", source_path, unknown=True)
        if body_matches and record_matches:
            hash_checked_sources.add(source_id)
        if not _identity(record.get("identity")):
            result["unknowns"].append(f"sources[{index}].identity")
        if record.get("unit") is None:
            result["unknowns"].append(f"sources[{index}].unit")
        source_clocks = record.get("clocks")
        source_clocks = source_clocks if isinstance(source_clocks, dict) else {}
        times = []
        for name in CLOCK_FIELDS:
            try:
                times.append(_stamp(source_clocks.get(name)))
            except (ValueError, TypeError, OverflowError):
                issue("source_clock_missing_or_invalid", source_path + ".clocks." + name, unknown=True)
        if len(times) == len(CLOCK_FIELDS):
            if times != sorted(times):
                issue("source_clock_regression", source_path + ".clocks")
            if cutoff is not None and max(times) > cutoff:
                issue("source_not_available_at_cutoff", source_path + ".clocks")
            if cutoff is not None and age is not None and (cutoff - times[-1]).total_seconds() > age:
                issue("source_stale_under_declared_policy", source_path + ".clocks.available_at")
        if record.get("rights_review") is None:
            result["unknowns"].append(f"sources[{index}].rights_review")
        if isinstance(record.get("source_text"), str) and len(record["source_text"].encode()) > MAX_SOURCE_BYTES:
            issue("source_text_size_exceeded", f"sources[{index}].source_text")
    result["provenance"] = {
        "reader": reader,
        "rendered_prompt_sha256": prompt_hash,
        "prediction_sha256": envelope.get("prediction_sha256"),
        "source_record_sha256": {key: record.get("collector_record_sha256") for key, record in by_id.items()},
    }
    response_text = prediction.get("response")
    try:
        response = strict_json(response_text) if isinstance(response_text, str) else None
    except (ValueError, TypeError, RecursionError, OverflowError):
        response = None
    if not isinstance(response, dict) or set(response) != RESPONSE_FIELDS:
        issue("invalid_response_schema_or_extra_model_assertions", "prediction.response")
        return result
    result["parsed_response"] = response
    citations = response["citations"]
    if not isinstance(citations, list) or len(citations) > MAX_CITATIONS:
        issue("bounded_citation_list_required", "prediction.response.citations")
        citations = []
    seen = set()
    for index, citation in enumerate(citations):
        path = f"prediction.response.citations[{index}]"
        if not isinstance(citation, dict) or set(citation) != {"source_id", "quote"}:
            issue("invalid_citation_schema", path)
            continue
        source_id, quote = citation["source_id"], citation["quote"]
        if not _label(source_id) or not isinstance(quote, str) or not quote:
            issue("invalid_citation_values", path)
            continue
        if (source_id, quote) in seen:
            issue("duplicate_citation", path)
            continue
        seen.add((source_id, quote))
        record = by_id.get(source_id)
        if record is None:
            issue("unknown_cited_source", path)
            continue
        if source_id not in hash_checked_sources:
            continue
        source_path = "sources." + source_id
        text = record.get("source_text")
        if not isinstance(text, str):
            continue
        if not _identity(record.get("identity")) or record.get("identity") != target:
            issue("source_target_contract_mismatch_or_unknown", source_path + ".identity", unknown=True)
        if record.get("unit") != PRICE_UNIT:
            issue("source_unit_mismatch_or_unknown", source_path + ".unit", unknown=True)
        start = text.find(quote)
        if start < 0:
            issue("citation_not_literal", path)
        elif text.find(quote, start + 1) >= 0:
            issue("ambiguous_literal_span", path)
        else:
            result["literal_citations"].append(
                {"source_id": source_id, "start": start, "end": start + len(quote), "quote": quote,
                 "content_sha256": record["content_sha256"], "span_basis": "Unicode code-point offsets; literal presence only"}
            )
    missing = response["missing_fields"]
    if not isinstance(missing, list) or any(not _label(item) for item in missing) or len(set(missing)) != len(missing):
        issue("invalid_missing_fields", "prediction.response.missing_fields")
    if response["decision"] == "insufficient_evidence":
        if response["answer"] is not None or not _label(response["reason_code"]):
            issue("invalid_abstention", "prediction.response")
        if not result["issues"]:
            result["outcome"] = "abstained"
    elif response["decision"] == "answer":
        answer = response["answer"]
        value = answer.get(PRICE_FIELD) if isinstance(answer, dict) else None
        numeric = None
        if isinstance(value, int | float | str) and not isinstance(value, bool):
            try:
                numeric = float(value)
            except (ValueError, OverflowError):
                numeric = None
        if not isinstance(answer, dict) or set(answer) != {PRICE_FIELD} or numeric is None or not math.isfinite(numeric) or numeric <= 0:
            issue("positive_finite_requested_price_required", "prediction.response.answer")
        if not citations or response["reason_code"] is not None or response["missing_fields"] != []:
            issue("answer_proof_or_metadata_missing", "prediction.response")
        if not result["issues"]:
            result["outcome"] = "answer_candidate"
            result["candidate"] = {
                "requested_field": PRICE_FIELD, "model_claim": answer, "unit": PRICE_UNIT,
                "target_identity": target, "information_cutoff": envelope["information_cutoff"],
                "event_type": None, "event_features": None,
                "rights_review": {key: record.get("rights_review") for key, record in by_id.items() if key in {c["source_id"] for c in result["literal_citations"]}},
            }
    else:
        issue("unsupported_reader_decision", "prediction.response.decision")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("Use a new output file outside the repository; never overwrite an existing receipt")
    with args.input.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        result = _receipt("")
        result["raw_input_sha256"] = None
        result["issues"].append({"code": "input_size_exceeded", "path": "$"})
        result["raw_input_retention"] = "Input exceeds read bound; original file remains untouched, full hash not computed."
    else:
        try:
            result = bridge_json(raw.decode("utf-8"))
        except UnicodeDecodeError:
            result = _receipt("")
            result["raw_input_sha256"] = hashlib.sha256(raw).hexdigest()
            result["issues"].append({"code": "input_not_utf8", "path": "$"})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps({"output": str(output), "status": result["status"], "outcome": result["outcome"]}) + "\n")
    return 2 if result["outcome"] == "rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
