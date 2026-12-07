"""Run the initial retained price/evidence audit inside the official Halo image.

Raw inputs and reviewed excerpts remain in the private output tree, separate from repository artifacts.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from competition.gpu_evidence_coverage import (
    build_coverage,
    canonical_digest,
    evidence_claim_sha256,
    price_claim_sha256,
    vintage_claim_sha256,
)
from competition.gpu_grounding_corpus import build_corpus
from competition.gpu_price_history import extract_hubbard_snapshot

HISTORICAL_CUTOFF = date(2026, 11, 6)
SELECTED_PROVIDERS = ("aws", "azure", "gcp", "lambda", "nebius", "runpod")


def _stamp(value) -> datetime | None:
    try:
        if type(value) in (int, float):
            return datetime.fromtimestamp(value, UTC)
        if isinstance(value, str) and value.isdigit():
            return datetime.fromtimestamp(int(value), UTC)
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else None
    except (ValueError, TypeError, OverflowError, AttributeError, OSError):
        return None


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def _progress(phase: str, status: str, **counts) -> None:
    sys.stdout.write(json.dumps({"audit_progress": phase, "status": status, "at": datetime.now(UTC).isoformat(), **counts}, sort_keys=True) + "\n")
    sys.stdout.flush()


def _copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("raw_input_directory_missing_or_output_nested_inside_input")
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("raw_input_symlink_not_allowed")
    shutil.copytree(source, destination)


def _pointer(value, pointer: str):
    if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
        raise ValueError("source_json_pointer_invalid")
    for part in pointer.split("/")[1:] if pointer else []:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _relative_file(raw_root: Path, value: str, default: str) -> str:
    name = Path(value)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("raw_reference_requires_relative_path")
    if name.parts and name.parts[0] in ("original", "new", "historical", "upstream", "legacy"):
        candidates = [name]
    else:
        candidates = [Path(default) / name]
        candidates.extend(Path(prefix) / name for prefix in ("new", "historical", "original") if prefix != default)
    for candidate in candidates:
        path = (raw_root / candidate).resolve()
        if not path.is_relative_to(raw_root.resolve()):
            raise ValueError("raw_reference_outside_root")
        if path.is_file():
            return candidate.as_posix()
    raise ValueError("retained_raw_reference_missing")


def _posts(payload: dict):
    response = payload.get("response", payload)
    prefix = "/response" if "response" in payload else ""
    if not isinstance(response, dict):
        return
    data = response.get("data", response)
    prefix += "/data" if "data" in response else ""
    if not isinstance(data, dict) or not isinstance(data.get("alexandria"), list):
        return
    for index, entry in enumerate(data["alexandria"]):
        if not isinstance(entry, dict) or not isinstance(entry.get("data"), dict):
            continue
        body = entry["data"]
        base = prefix + "/alexandria/" + str(index) + "/data"
        output = body.get("output", {})
        result = output.get("data", {}) if isinstance(output, dict) else {}
        if isinstance(result, dict) and isinstance(result.get("items"), list):
            rows, pointer = result["items"], base + "/output/data/items"
        elif isinstance(body.get("items"), list):
            rows, pointer = body["items"], base + "/items"
        elif isinstance(body.get("tweets"), list):
            rows, pointer = body["tweets"], base + "/tweets"
        else:
            continue
        for item_index, row in enumerate(rows):
            if isinstance(row, dict):
                yield pointer + "/" + str(item_index), row


def _query_audit(raw_root: Path) -> tuple[list[dict], set[tuple[str, str]], dict[tuple[str, str], datetime]]:
    calls, excluded, source_stamps = [], set(), {}
    for path in sorted(raw_root.rglob("*.json")):
        relative = path.relative_to(raw_root).as_posix()
        if relative.startswith(("upstream/", "legacy/")):
            continue
        try:
            payload = json.loads(path.read_bytes())
        except (ValueError, UnicodeError, RecursionError):
            continue
        if not isinstance(payload, dict):
            continue
        request = payload.get("request", {})
        if not isinstance(request, dict):
            continue
        options = request.get("options", {})
        query = options.get("query") if isinstance(options, dict) else None
        query = query or request.get("query")
        if not isinstance(query, str):
            continue
        since = re.findall(r"(?<![-\w])since:(\d{4}-\d{2}-\d{2})", query)
        until = re.findall(r"(?<![-\w])until:(\d{4}-\d{2}-\d{2})", query)
        if not since and not until:
            continue
        try:
            lower = max(date.fromisoformat(value) for value in since) if since else None
            upper = min(date.fromisoformat(value) for value in until) if until else None
        except ValueError:
            raise ValueError("recorded_search_query_date_invalid") from None
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError("recorded_search_query_interval_empty")
        records, statuses = [], Counter()
        for pointer, row in _posts(payload):
            stamp = _stamp(row.get("createdUtc", row.get("created_at", row.get("createdAt"))))
            if stamp is None:
                status = "source_creation_timestamp_missing_or_invalid"
            elif (lower is not None and stamp.date() < lower) or (upper is not None and stamp.date() >= upper):
                status = "source_creation_outside_requested_interval"
            else:
                status = "within_requested_interval"
            statuses[status] += 1
            if stamp is not None:
                source_stamps[(relative, pointer)] = stamp
            if status != "within_requested_interval":
                excluded.add((relative, pointer))
            records.append({
                "raw_record_pointer": pointer,
                "post_id": str(row.get("id", "")),
                "source_created_at": stamp.isoformat() if stamp is not None else None,
                "status": status,
            })
        calls.append({
            "raw_file": relative, "query": query,
            "since_inclusive": lower.isoformat() if lower is not None else None,
            "until_exclusive": upper.isoformat() if upper is not None else None,
            "returned_records": len(records), "record_statuses": dict(statuses), "records": records,
            "interval_coverage_complete": False,
            "interpretation": "A date-conforming result does not establish exhaustive retrieval or compliance with other query operators",
        })
    return calls, excluded, source_stamps


def _original_documents(path: Path) -> list[dict]:
    documents = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            row["raw_file"] = "original/" + row["raw_file"]
            documents.append(row)
    return documents


def _new_documents(raw_root: Path) -> tuple[list[dict], dict]:
    inputs = []
    for prefix in ("new", "historical"):
        for path in sorted((raw_root / prefix).rglob("*.json")):
            inputs.append((path.relative_to(raw_root).as_posix(), path.read_bytes()))
    if not inputs:
        return [], {"source_document_candidates": 0, "input_manifest_sha256": canonical_digest([])}
    output = build_corpus(inputs)
    return output["documents"], {"coverage": output["coverage"], "manifest": output["manifest"]}


def _legacy_prices(path: Path, raw_root: Path, now: datetime) -> tuple[list[dict], dict]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    history = payload.get("history", {})
    if date.fromisoformat(history.get("origin", "9999-01-01")) > HISTORICAL_CUTOFF:
        raise ValueError("legacy_compilation_crosses_protected_boundary")
    if payload.get("protected_outcomes_loaded") is not False:
        raise ValueError("legacy_protected_outcome_exclusion_not_recorded")
    destination = raw_root / "legacy/value-v5-study.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    rows, skipped = [], 0
    for series in history["series"]:
        identity = {
            "source_id": series.get("source_id"), "provider": None, "gpu_model": series.get("gpu_model"),
            "sku_raw": None, "region": None, "instrument_class": series.get("instrument_class"),
            "pricing_tier": series.get("pricing_tier"), "gpu_count": None, "gpu_memory_gb": None,
            "statistic": "collector_day_median",
        }
        for index, point in enumerate(series["points"]):
            day = date.fromisoformat(point["date"])
            if day > HISTORICAL_CUTOFF:
                skipped += 1
                continue
            rows.append({
                "observation_id": "legacy-price-" + canonical_digest([series["id"], day.isoformat()])[:24],
                "identity": identity, "quote_at": day.isoformat(), "observed_at": now.isoformat(),
                "price": point["value"], "unit": "USD/GPU-hour", "source_url": series.get("source_url"),
                "raw_file": "legacy/value-v5-study.json", "raw_file_sha256": digest,
                "content_encoding": "bytes", "content_pointer": "", "content_sha256": digest,
                "source_series_id": series["id"], "source_point_index": index,
                "reported_statistic": series.get("statistic"),
                "reported_benchmark_contract": series.get("catalog", {}).get("benchmark_contract"),
                "vintage": {"basis": "unverified", "source_vintage": history.get("source_vintage")},
                "extraction_review": {"verified": False, "reason": "Date-only collector aggregates do not establish exact-contract origin-safe observations"},
                "rights": {"declared_license": series.get("license"), "model_training": False, "public_redistribution": False},
            })
    return rows, {
        "series": len(history["series"]), "descriptive_observations": len(rows),
        "excluded_post_cutoff_records": skipped, "source_sha256": digest,
        "historical_availability_verified": False,
    }


def _upstream_prices(receipts_path: Path, archive_dir: Path, raw_root: Path, now: datetime) -> tuple[list[dict], dict]:
    receipts = json.loads(receipts_path.read_text())
    if not isinstance(receipts, list) or not 0 < len(receipts) <= 1000:
        raise ValueError("bounded_receipt_array_required")
    if len({receipt["sha256"] for receipt in receipts}) != len(receipts):
        raise ValueError("duplicate_upstream_body_receipt")
    if sum(receipt["bytes"] for receipt in receipts) > 200_000_000:
        raise ValueError("upstream_byte_budget_exceeded")
    destination = raw_root / "upstream"
    destination.mkdir()
    rows, audits = [], []
    for number, receipt in enumerate(receipts, 1):
        if date.fromisoformat(receipt["partition_date"]) > HISTORICAL_CUTOFF:
            raise ValueError("upstream_receipt_crosses_protected_boundary")
        if not isinstance(receipt["sha256"], str) or re.fullmatch(r"[a-f0-9]{64}", receipt["sha256"]) is None:
            raise ValueError("upstream_receipt_sha256_invalid")
        name = receipt["sha256"] + ".parquet"
        source = archive_dir / name
        target = destination / name
        shutil.copyfile(source, target)
        extracted, audit = extract_hubbard_snapshot(
            target, receipt, observed_at=now.isoformat(), raw_file="upstream/" + name,
            families=("A100", "H100"), providers=SELECTED_PROVIDERS,
        )
        if len(rows) + len(extracted) > 1_000_000:
            raise ValueError("initial_audit_price_record_budget_exceeded")
        rows.extend(extracted)
        audits.append(audit)
        if number % 50 == 0 or number == len(receipts):
            _progress("upstream_extraction", "running", completed_snapshots=number, total_snapshots=len(receipts), selected_price_records=len(rows))
    return rows, {
        "input_receipts_sha256": hashlib.sha256(receipts_path.read_bytes()).hexdigest(),
        "snapshots": len(audits), "selected_price_records": len(rows),
        "providers": dict(Counter(row["identity"]["provider"] for row in rows)),
        "historical_availability_verified": False, "snapshot_audits": audits,
        "duplicate_probe_policy": "Historical probe Parquets are retained for provenance but not extracted again; upstream receipt body hashes are unique",
    }


def _archive_reviews(path: Path, raw_root: Path, now: datetime, excluded: set[tuple[str, str]], source_stamps: dict) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError("archive_review_record_array_required")
    result = []
    for source in rows:
        row = json.loads(json.dumps(source, allow_nan=False))
        row["raw_file"] = _relative_file(raw_root, row["raw_file"], "new")
        raw = (raw_root / row["raw_file"]).read_bytes()
        row["raw_file_sha256"] = hashlib.sha256(raw).hexdigest()
        value = _pointer(json.loads(raw), row["content_pointer"])
        if not isinstance(value, str):
            raise ValueError("reviewed_evidence_requires_retained_text_body")
        content_hash = hashlib.sha256(value.encode()).hexdigest()
        if row.get("content_sha256") not in (None, content_hash):
            raise ValueError("annotated_source_body_changed")
        row["content_sha256"] = content_hash
        row.setdefault("observed_at", now.isoformat())
        row.setdefault("record_kind", "document_candidate")
        pointer = row.get("raw_record_pointer")
        if pointer is None and row["content_pointer"].endswith("/text"):
            pointer = row["content_pointer"].rsplit("/", 1)[0]
        key = (row["raw_file"], pointer)
        if key in source_stamps:
            row["published_at"] = source_stamps[key].isoformat()
            row["publication_timestamp_basis"] = "retained_api_record_creation_time"
        if key in excluded:
            row["record_kind"] = "request_filter_quarantined"
            row["query_bounds_status"] = "source_record_outside_requested_interval"
        vintage = row.setdefault("vintage", {"basis": "unverified"})
        vintage["content_sha256"] = content_hash
        if vintage.get("proof_raw_file"):
            vintage["proof_raw_file"] = _relative_file(raw_root, vintage["proof_raw_file"], "new")
            proof_hash = hashlib.sha256((raw_root / vintage["proof_raw_file"]).read_bytes()).hexdigest()
            if vintage.get("proof_sha256") not in (None, proof_hash):
                raise ValueError("annotated_archive_proof_changed")
            vintage["proof_sha256"] = proof_hash
        review = vintage.setdefault("review", {"verified": False})
        if not isinstance(review, dict):
            raise ValueError("archive_review_requires_object")
        review.update(method="independent_review", reviewer="Codex coding agent", human_review=False)
        review.setdefault("reviewed_at", now.isoformat())
        review["claim_sha256"] = vintage_claim_sha256(row)
        semantic = row.setdefault("semantic_review", {"verified": False})
        if not isinstance(semantic, dict):
            raise ValueError("semantic_review_requires_object")
        semantic.update(method="independent_review", reviewer="Codex coding agent", human_review=False)
        semantic.setdefault("reviewed_at", now.isoformat())
        semantic["claim_sha256"] = evidence_claim_sha256(row)
        result.append(row)
    return result


def _calendar() -> tuple[list[dict], list[dict]]:
    origins, calendar = [], []
    for offset in range(30):
        day = date(2026, 10, 1) + timedelta(days=offset)
        split = "train" if day.day <= 10 else "dev" if 18 <= day.day <= 20 else "test" if 28 <= day.day <= 30 else None
        row = {"origin_date": day.isoformat(), "cutoff_at": day.isoformat() + "T19:00:00+00:00"}
        calendar.append({**row, "split": split, "status": "eligible_split_origin" if split else "purge_gap"})
        if split:
            origins.append({**row, "split": split})
    return origins, calendar


def _archived_index_prices(raw_root: Path, now: datetime) -> tuple[list[dict], dict]:
    path = raw_root / "new/archive-gpr-body-full.json"
    proof_path = raw_root / "new/archive-gpr-history.json"
    if not path.is_file() or not proof_path.is_file():
        return [], {"status": "archive_index_not_present", "selected_price_candidates": 0}
    raw = path.read_bytes()
    payload = json.loads(raw)
    archived = _pointer(payload, "/response/data/alexandria/0/data")
    original_url = "https://gpurentalprices.com/api/latest.json"
    if archived.get("original_url") != original_url or not isinstance(archived.get("text"), str):
        raise ValueError("archived_index_source_identity_differs")
    capture = datetime.strptime(archived["actual_timestamp"], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    if capture.date() > HISTORICAL_CUTOFF:
        raise ValueError("archived_index_crosses_protected_boundary")
    body = json.loads(archived["text"])
    offers = body["offers"]
    if not isinstance(offers, list):
        raise ValueError("archived_index_offer_array_required")
    proof = proof_path.read_bytes()
    if archived["actual_timestamp"].encode() not in proof or original_url.encode() not in proof:
        raise ValueError("archived_index_capture_not_found_in_retained_history")
    content_hash = hashlib.sha256(archived["text"].encode()).hexdigest()
    rows = []
    for index, offer in enumerate(offers):
        gpu = offer.get("gpu")
        if not isinstance(gpu, str) or not gpu.upper().startswith(("A100", "H100")):
            continue
        price = offer.get("usd_hr")
        row = {
            "observation_id": "gpr-archive-price-" + canonical_digest([content_hash, index])[:24],
            "identity": {
                "source_id": "gpurentalprices_archive", "provider": offer.get("provider"),
                "gpu_model": gpu, "sku_raw": None, "region": None, "instrument_class": "advertised_gpu_ratecard",
                "pricing_tier": offer.get("kind"), "gpu_count": None, "gpu_memory_gb": offer.get("vram_gb"),
                "statistic": "archived_ratecard_candidate",
            },
            "quote_at": capture.isoformat(), "observed_at": now.isoformat(), "price": price,
            "unit": "unverified_usd_hr", "native_usd_hr": price,
            "unit_review": "Archived usd_hr field does not independently establish per-GPU normalization; current documentation cannot certify past semantics",
            "reported_min_gpus": offer.get("min_gpus"), "reported_offer_source_url": offer.get("source_url"),
            "reported_offer_fetched_at": offer.get("fetched_at"), "source_generated_at": body.get("generated_at"),
            "source_reported_date": body.get("date"), "source_url": original_url,
            "raw_file": "new/archive-gpr-body-full.json", "raw_file_sha256": hashlib.sha256(raw).hexdigest(),
            "content_pointer": "/response/data/alexandria/0/data/text", "content_sha256": content_hash,
            "source_offer_index": index,
            "vintage": {
                "basis": "verified_archive", "captured_at": capture.isoformat(), "content_sha256": content_hash,
                "proof_url": archived["archive_url"], "proof_raw_file": "new/archive-gpr-history.json",
                "proof_sha256": hashlib.sha256(proof).hexdigest(),
            },
            "rights": {"model_training": False, "public_redistribution": False, "status": "historical_source_specific_review_pending"},
        }
        row["vintage"]["review"] = {
            "verified": True, "method": "independent_review", "reviewed_at": now.isoformat(),
            "historical_access_verified": True, "human_review": False, "reviewer": "Codex archive-source audit",
            "verification_scope": "Archive capture/body identity only; price units and contract identity remain unqualified",
            "claim_sha256": vintage_claim_sha256(row),
        }
        row["extraction_review"] = {
            "verified": True, "method": "structured_api_parser", "reviewed_at": now.isoformat(),
            "claim_sha256": price_claim_sha256(row),
        }
        rows.append(row)
    return rows, {
        "status": "archived_index_candidates_retained_not_exact_contract_truth",
        "source_url": original_url, "archive_url": archived["archive_url"],
        "archive_capture_at": capture.isoformat(), "source_generated_at": body.get("generated_at"),
        "requested_archive_timestamp": archived.get("requested_timestamp"),
        "returned_exact_requested_timestamp": archived.get("exact_timestamp_match"),
        "total_offers_in_retained_body": len(offers),
        "total_providers_in_retained_body": len(body.get("providers", {})),
        "selected_price_candidates": len(rows),
        "selected_providers": dict(Counter(row["identity"]["provider"] for row in rows)),
        "content_sha256": content_hash, "historical_price_unit_verified": False,
        "complete_exact_contracts": 0, "training_rights_approved": False,
    }


def _ratecard_metadata(raw_root: Path) -> dict:
    path = raw_root / "historical/ratecard-review-candidates.json"
    if not path.is_file():
        return {"status": "not_present", "claim_records": 0, "eligible_price_observations_added": 0}
    payload = json.loads(path.read_text())
    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        raise ValueError("ratecard_review_claim_array_required")
    return {
        "status": payload.get("status"), "claim_records": len(claims),
        "source_urls": sorted({row["source_url"] for row in claims if row.get("source_url")}),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "eligible_price_observations_added": 0,
        "interpretation": "Metadata review candidates have missing offer columns; no exact-contract or training-label promotion",
    }


def _date_coverage(prices: list[dict], calendar: list[dict]) -> list[dict]:
    groups, days = {}, defaultdict(Counter)
    for row in prices:
        key = row["contract_id"] or row["descriptive_group_id"]
        groups[key] = {"contract_id": row["contract_id"], "identity": row["identity"]}
        days[(key, row["quote_date"])]["numeric_observations"] += row["price_usd_per_gpu_hour"] is not None
        days[(key, row["quote_date"])]["qualified_features"] += row["eligible_as_feature"]
        days[(key, row["quote_date"])]["qualified_labels"] += row["eligible_as_label"]
    return [
        {
            "coverage_group_id": group, **identity, **origin,
            "numeric_observations": days[(group, origin["origin_date"])]["numeric_observations"],
            "qualified_features": days[(group, origin["origin_date"])]["qualified_features"],
            "qualified_labels": days[(group, origin["origin_date"])]["qualified_labels"],
        }
        for group, identity in sorted(groups.items()) for origin in calendar
    ]


def run_audit(args) -> dict:
    if args.output_dir.exists():
        raise ValueError("audit_output_directory_must_be_new")
    now = datetime.now(UTC)
    args.output_dir.mkdir(parents=True)
    raw_root = args.output_dir / "raw"
    raw_root.mkdir()
    _progress("copy_retained_raw", "started")
    for source, prefix in ((args.raw_original, "original"), (args.raw_new, "new"), (args.raw_historical, "historical")):
        _copy_tree(source, raw_root / prefix)
    shutil.copyfile(args.original_index, raw_root / "original-documents.jsonl")
    shutil.copyfile(args.upstream_receipts, raw_root / "upstream-receipts.json")
    shutil.copyfile(args.archive_reviews, raw_root / "archive-review-input.json")
    _progress("copy_retained_raw", "completed")
    _progress("legacy_prices", "started")
    legacy, legacy_summary = _legacy_prices(args.legacy_study, raw_root, now)
    _progress("legacy_prices", "completed", price_candidates=len(legacy))
    _progress("upstream_extraction", "started")
    upstream, upstream_summary = _upstream_prices(args.upstream_receipts, args.upstream_dir, raw_root, now)
    _progress("upstream_extraction", "completed", snapshots=upstream_summary["snapshots"], price_candidates=len(upstream))
    _progress("archived_price_candidates", "started")
    archived_prices, archived_price_summary = _archived_index_prices(raw_root, now)
    ratecard_summary = _ratecard_metadata(raw_root)
    _progress("archived_price_candidates", "completed", price_candidates=len(archived_prices), metadata_claims=ratecard_summary["claim_records"])
    _progress("document_indexing", "started")
    documents = _original_documents(args.original_index)
    additional, indexing = _new_documents(raw_root)
    documents.extend(additional)
    _progress("document_indexing", "completed", document_candidates=len(documents))
    _progress("query_bounds_and_archive_reviews", "started")
    query_calls, excluded, source_stamps = _query_audit(raw_root)
    for row in documents:
        key = (row["raw_file"], row.get("raw_record_pointer"))
        if key in excluded:
            row["record_kind"] = "request_filter_quarantined"
            row["query_bounds_status"] = "source_creation_outside_requested_interval_or_missing"
    reviews = _archive_reviews(args.archive_reviews, raw_root, now, excluded, source_stamps)
    documents.extend(reviews)
    _progress("query_bounds_and_archive_reviews", "completed", bounded_calls=len(query_calls), quarantined_records=len(excluded), archive_reviews=len(reviews))
    prices = legacy + upstream + archived_prices
    origins, calendar = _calendar()
    _progress("coverage_normalization_and_join", "started", price_candidates=len(prices), evidence_candidates=len(documents), origins=len(origins))
    result = build_coverage(prices, documents, origins, as_of=now, audit_at=now, raw_root=raw_root)
    _progress("coverage_normalization_and_join", "completed", normalized_prices=len(result["normalized_prices"]), qualified_prices=result["summary"]["qualified_price_records"], qualified_evidence=result["summary"]["qualified_evidence_records"], origin_packets=len(result["packets"]))
    _progress("write_audit_outputs", "started")
    for key in ("normalized_prices", "normalized_evidence", "contracts", "packets", "forecast_cases", "gaps"):
        _save_rows(args.output_dir / (key + ".jsonl"), result[key])
    _save_rows(args.output_dir / "price-candidates.jsonl", prices)
    _save_rows(args.output_dir / "evidence-candidates.jsonl", documents)
    _save_rows(args.output_dir / "historical-calendar.jsonl", calendar)
    _save_rows(args.output_dir / "date-coverage.jsonl", _date_coverage(result["normalized_prices"], calendar))
    _save_json(args.output_dir / "query-bounds-audit.json", query_calls)
    _save_json(args.output_dir / "archive-reviews-bound.json", reviews)
    _save_json(args.output_dir / "new-document-indexing.json", indexing)
    _save_json(args.output_dir / "legacy-history-audit.json", legacy_summary)
    _save_json(args.output_dir / "upstream-price-audit.json", upstream_summary)
    _save_json(args.output_dir / "archived-index-price-audit.json", archived_price_summary)
    _save_json(args.output_dir / "ratecard-review-metadata-audit.json", ratecard_summary)
    statuses = Counter()
    for call in query_calls:
        statuses.update(call["record_statuses"])
    summary = {
        "study_id": "halo-social-forecast-v1", "status": "initial_coverage_audit_complete",
        "audit_at": now.isoformat(), "historical_price_cutoff": HISTORICAL_CUTOFF.isoformat(),
        "legacy": legacy_summary,
        "upstream": {key: value for key, value in upstream_summary.items() if key != "snapshot_audits"},
        "archived_index": archived_price_summary, "ratecard_review_metadata": ratecard_summary,
        "document_candidates": len(documents), "archive_review_records": len(reviews),
        "archive_reviews_human_reviewed": False,
        "query_interval_audit": {
            "bounded_calls": len(query_calls), "post_record_statuses": dict(statuses),
            "calls_with_violations": sum(any(status != "within_requested_interval" and count for status, count in call["record_statuses"].items()) for call in query_calls),
            "quarantined_source_records": len(excluded), "completeness_claimed": False,
        },
        "calendar": {"candidate_dates": len(calendar), "split_origins": len(origins), "purge_gap_dates": len(calendar) - len(origins)},
        "coverage": result["summary"],
        "interpretation": "Actual source-dated prices and retained evidence; verified joint cases require all source, semantic, time, label and rights gates. Zero eligible training cases is a valid audit result.",
    }
    _save_json(args.output_dir / "coverage-audit.json", summary)
    output_hashes = {
        path.relative_to(args.output_dir).as_posix(): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in args.output_dir.rglob("*") if path.is_file()
    }
    _save_json(args.output_dir / "manifest.json", {
        "schema_version": 1, "audit_at": now.isoformat(), "artifacts": output_hashes,
        "implementation_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ("competition/gpu_social_audit_run.py", "competition/gpu_evidence_coverage.py", "competition/gpu_price_history.py", "competition/gpu_grounding_corpus.py")
        },
    })
    _progress("write_audit_outputs", "completed", output_artifacts=len(output_hashes) + 1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "raw-original", "original-index", "raw-new", "raw-historical", "legacy-study", "upstream-receipts", "upstream-dir", "archive-reviews"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(run_audit(args), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
