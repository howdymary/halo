"""Retain bounded public GPU quote captures and externally retrieved X/news candidates."""

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from types import MappingProxyType

from competition.gpu_evidence_coverage import canonical_digest, normalize_price, price_claim_sha256
from competition.gpu_grounding_corpus import build_corpus

STUDY_ID = "halo-social-forecast-v1"
PUBLIC_URLS = MappingProxyType(
    {
        "permission": "https://gpurentalprices.com/data",
        "health": "https://gpurentalprices.com/api/health.json",
        "latest": "https://gpurentalprices.com/api/latest.json",
    }
)
CONTRACT_FIELDS = (
    "provider",
    "gpu",
    "vram_gb",
    "kind",
    "region",
    "min_gpus",
    "gpu_count_reported",
    "instance",
    "vcpus",
    "ram_gib",
    "ram_label",
    "disk_label",
    "commitment",
    "rate_basis",
    "source_url",
)
CREDENTIAL_KEYS = frozenset(("authorization", "api_key", "apikey", "access_token", "password", "cookie", "set-cookie"))


def _clock() -> datetime:
    return datetime.now(UTC)


def _stamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Timestamp requires a string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp requires a timezone")
    return parsed.astimezone(UTC)


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _save_once(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("An immutable source artifact cannot be changed")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def _decode(raw: bytes):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Source JSON contains duplicate keys")
            value[key] = item
        return value

    return json.loads(raw, object_pairs_hook=unique)


def validate_public_url(url: str) -> None:
    """Reject every public-fetch URL except the three fixed read-only HTTPS source endpoints."""
    if url not in PUBLIC_URLS.values():
        raise ValueError("URL is outside the fixed public GPU source allowlist")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Public source URL cannot contain credentials, query parameters or fragments")


class _AllowedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_public(url: str, *, max_bytes: int, timeout_seconds: int) -> dict:
    """Fetch an allowlisted source with bounded bytes and time, retaining only noncredential headers."""
    validate_public_url(url)
    if type(max_bytes) is not int or not 1 <= max_bytes <= 4_000_000:
        raise ValueError("Response byte limit must be between one and four million")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 120:
        raise ValueError("HTTP timeout must be between one and 120 seconds")
    requested = _clock()
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json,text/html",
            "Accept-Encoding": "identity",
            "User-Agent": "halo-social-forecast-v1/1.0",
        },
        method="GET",
    )
    opener = urllib.request.build_opener(_AllowedRedirect())
    try:
        response = opener.open(request, timeout=timeout_seconds)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            raise ValueError("Public source response exceeds the byte limit")
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError("Public source response exceeds the byte limit")
        observed = _clock()
        return {
            "url": url,
            "requested_at": requested.isoformat(),
            "observed_at": observed.isoformat(),
            "http_status": response.code,
            "headers": {
                key: response.headers.get(key)
                for key in ("Date", "Content-Type", "Content-Length", "ETag", "Last-Modified", "Age")
                if response.headers.get(key) is not None
            },
            "body": body,
        }


def _retain_response(directory: Path, response: dict) -> dict:
    body = response["body"]
    digest = hashlib.sha256(body).hexdigest()
    relative = "raw/" + digest + ".bin"
    _save_once(directory / relative, body)
    receipt = {key: value for key, value in response.items() if key != "body"}
    receipt.update({"raw_file": relative, "body_sha256": digest, "bytes": len(body)})
    _save_once(directory / "receipts" / (canonical_digest(receipt) + ".json"), _encode(receipt) + b"\n")
    return receipt


def _receipt_body(directory: Path, receipt: dict) -> bytes:
    name = Path(receipt["raw_file"])
    path = (directory / name).resolve()
    if name.is_absolute() or ".." in name.parts or not path.is_relative_to(directory.resolve()):
        raise ValueError("Retained response path is outside its capture directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["body_sha256"]:
        raise ValueError("Retained response body differs from its receipt hash")
    return raw


def _positive_integer(value):
    return value if type(value) is int and value > 0 else None


class _PermissionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraphs = []
        self.scripts = []
        self.paragraph = None
        self.script = None

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.paragraph = []
        if tag == "script" and dict(attrs).get("type") == "application/ld+json":
            self.script = []

    def handle_data(self, data):
        if self.paragraph is not None:
            self.paragraph.append(data)
        if self.script is not None:
            self.script.append(data)

    def handle_endtag(self, tag):
        if tag == "p" and self.paragraph is not None:
            self.paragraphs.append(" ".join("".join(self.paragraph).split()))
            self.paragraph = None
        if tag == "script" and self.script is not None:
            self.scripts.append("".join(self.script))
            self.script = None


def permission_contract(raw: bytes) -> dict:
    """Extract stable source unit/license/node definitions without volatile dates or offer counts."""
    parser = _PermissionParser()
    parser.feed(raw.decode("utf-8"))
    definitions = [value for value in parser.paragraphs if "min_gpus" in value and "A price is per GPU" in value]
    datasets = []
    for script in parser.scripts:
        pending = [_decode(script.encode())]
        while pending:
            value = pending.pop()
            if isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, dict):
                kind = value.get("@type", [])
                if kind == "Dataset" or isinstance(kind, list) and "Dataset" in kind:
                    datasets.append(value)
                pending.extend(item for item in value.values() if isinstance(item, (list, dict)))
    matching = [
        value
        for value in datasets
        if isinstance(value.get("variableMeasured"), str) and isinstance(value.get("license"), str)
    ]
    if len(definitions) != 1 or len(matching) != 1:
        raise ValueError("Permission page requires one unambiguous dataset and minimum GPU definition")
    return {
        "unit_definition": " ".join(matching[0]["variableMeasured"].split()),
        "license_url": matching[0]["license"],
        "minimum_gpu_definition": definitions[0],
    }


def _unit_is_reviewed(review: dict | None, permission: dict, observed: datetime, directory: Path) -> bool:
    if not isinstance(review, dict):
        return False
    try:
        study_root = directory.parents[1]
        proof_name = Path(review["initial_permission_raw_file"])
        proof_path = (study_root / proof_name).resolve()
        if proof_name.is_absolute() or ".." in proof_name.parts or not proof_path.is_relative_to(study_root.resolve()):
            return False
        initial = proof_path.read_bytes()
        original_contract = permission_contract(initial)
        current = _receipt_body(directory, permission)
        current_contract = permission_contract(current)
        return (
            review.get("verified") is True
            and review.get("unit") == "USD/GPU-hour"
            and hashlib.sha256(initial).hexdigest() == review.get("initial_permission_body_sha256")
            and hashlib.sha256(current).hexdigest() == permission["body_sha256"]
            and canonical_digest(original_contract) == review.get("contract_sha256")
            and current_contract == original_contract
            and current_contract["unit_definition"] == "USD per GPU-hour"
            and current_contract["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
            and _stamp(review["reviewed_at"]) <= observed
            and review.get("min_gpus_semantics") == "minimum_reported_contract_allocation"
        )
    except (OSError, KeyError, ValueError, TypeError, UnicodeError):
        return False


def normalize_current_prices(directory: Path, receipts: dict, unit_review: dict | None = None) -> dict:
    """Parse a retained current index, keeping stale or incomplete offers descriptive and ineligible."""
    if set(PUBLIC_URLS) - receipts.keys() or any(receipts[key]["http_status"] != 200 for key in PUBLIC_URLS):
        return {"prices": [], "raw_price_candidates": [], "errors": ["required_source_response_missing_or_failed"]}
    latest = _decode(_receipt_body(directory, receipts["latest"]))
    health = _decode(_receipt_body(directory, receipts["health"]))
    if not isinstance(latest, dict) or not isinstance(health, dict) or not isinstance(latest.get("offers"), list):
        raise ValueError("Public quote and health responses have an unsupported schema")
    observed = _stamp(receipts["latest"]["observed_at"])
    qualified_unit = _unit_is_reviewed(unit_review, receipts["permission"], observed, directory)
    snapshot_errors = []
    if latest.get("date") != observed.date().isoformat():
        snapshot_errors.append("source_snapshot_not_current_utc_day")
    if health.get("snapshot_date") != latest.get("date"):
        snapshot_errors.append("quote_health_snapshot_date_mismatch")
    try:
        if _stamp(latest["generated_at"]) > observed or _stamp(health["generated_at"]) > observed:
            snapshot_errors.append("source_generation_clock_in_future")
    except (KeyError, ValueError, TypeError):
        snapshot_errors.append("source_generation_clock_invalid")
    if not qualified_unit:
        snapshot_errors.append("unit_and_minimum_allocation_contract_review_missing")
    candidates, normalized, errors = [], [], []
    for index, offer in enumerate(latest["offers"]):
        if not isinstance(offer, dict):
            errors.append({"offer_index": index, "reasons": ["offer_not_object"]})
            continue
        reasons = list(snapshot_errors)
        freshness = health.get("provider_freshness", {})
        provider_health = (
            freshness.get(offer.get("provider"), {})
            if isinstance(freshness, dict) and isinstance(offer.get("provider"), str)
            else {}
        )
        provider_health = provider_health if isinstance(provider_health, dict) else {}
        try:
            checked = _stamp(offer["fetched_at"])
            if checked > observed or checked.date() != observed.date():
                reasons.append("provider_check_not_same_utc_day")
            verified = _stamp(provider_health["last_verified"])
            if verified > observed or verified.date() != observed.date():
                reasons.append("provider_health_verification_not_same_utc_day")
        except (KeyError, ValueError, TypeError):
            reasons.append("provider_check_clock_invalid")
        if provider_health.get("status") != "current" or provider_health.get("prices_paused") is True:
            reasons.append("provider_not_current_or_prices_paused")
        native_contract = {field: offer.get(field) for field in CONTRACT_FIELDS}
        count = _positive_integer(offer.get("min_gpus")) if offer.get("gpu_count_reported") is True else None
        if count is None:
            reasons.append("minimum_contract_gpu_count_not_reported")
        memory = _positive_integer(offer.get("vram_gb"))
        gpu = offer.get("gpu")
        family_match = re.match(
            r"^(a100|h100|h200|b200|b300|gb200|gb300|mi300x|mi325x|mi350x|mi355x)(?:-|$)",
            gpu or "",
            flags=re.IGNORECASE,
        )
        family = family_match.group(1).upper() if family_match else str(gpu or "")
        row = {
            "identity": {
                "source_id": "gpurentalprices-current-index-offer",
                "provider": offer.get("provider"),
                "gpu_model": family,
                "sku_raw": _encode(native_contract).decode(),
                "region": offer.get("region"),
                "instrument_class": offer.get("kind"),
                "pricing_tier": offer.get("kind"),
                "gpu_count": count,
                "gpu_memory_gb": memory,
                "statistic": "index_observed_advertised_configuration_quote",
                "resources": {
                    key: offer[key]
                    for key in ("vcpus", "ram_gib", "ram_label", "disk_label")
                    if offer.get(key) is not None
                }
                or {"disclosure": "Not reported by the source"},
                "contract_terms": {
                    "native_contract": native_contract,
                    "gpu_count_semantics": "minimum_reported_contract_allocation",
                },
            },
            "quote_at": observed.isoformat(),
            "observed_at": observed.isoformat(),
            "provider_checked_at": offer.get("fetched_at"),
            "source_snapshot_date": latest.get("date"),
            "source_generated_at": latest.get("generated_at"),
            "price": offer.get("usd_hr"),
            "unit": "USD/GPU-hour" if qualified_unit else "unverified",
            "source_url": PUBLIC_URLS["latest"],
            "provider_source_url": offer.get("source_url"),
            "content_sha256": canonical_digest(offer),
            "raw_file": receipts["latest"]["raw_file"],
            "raw_file_sha256": receipts["latest"]["body_sha256"],
            "content_pointer": "/offers/" + str(index),
            "vintage": {"basis": "current_capture"},
            "availability": offer.get("availability"),
            "source_freshness": provider_health,
            "collector_quality_reasons": sorted(set(reasons)),
            "rights": {
                "model_training": qualified_unit and (unit_review or {}).get("model_training") is True,
                "public_redistribution": qualified_unit and (unit_review or {}).get("public_redistribution") is True,
            },
        }
        row["extraction_review"] = {
            "verified": not reasons,
            "method": "structured_api_parser",
            "claim_sha256": price_claim_sha256(row),
            "reviewed_at": observed.isoformat(),
        }
        try:
            price = normalize_price(row, now=observed, raw_root=directory)
        except (ValueError, TypeError, OverflowError) as error:
            errors.append({"offer_index": index, "reasons": [type(error).__name__]})
            continue
        price.update(
            {
                "provider_checked_at": offer.get("fetched_at"),
                "source_snapshot_date": latest.get("date"),
                "availability": offer.get("availability"),
                "collector_quality_reasons": sorted(set(reasons)),
            }
        )
        candidates.append(row)
        normalized.append(price)
    return {
        "prices": normalized,
        "raw_price_candidates": candidates,
        "errors": errors,
        "snapshot_quality_reasons": sorted(set(snapshot_errors)),
        "unit_contract_reviewed": qualified_unit,
    }


def collect_public_snapshot(
    root: Path,
    *,
    stop_at: str,
    unit_review: dict | None = None,
    max_response_bytes: int = 2_000_000,
    timeout_seconds: int = 30,
) -> dict:
    """Retain public captures without requiring a model/cohort lock; stop at the actual configured deadline."""
    started = _clock()
    if started >= _stamp(stop_at):
        return {
            "study_id": STUDY_ID,
            "status": "stopped",
            "checked_at": started.isoformat(),
            "prices": [],
            "evidence_candidates": [],
        }
    directory = root / STUDY_ID / "captures" / ("capture-" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    receipts, errors = {}, []
    for name, url in PUBLIC_URLS.items():
        if _clock() >= _stamp(stop_at):
            errors.append({"source": name, "reason": "study_stop_reached"})
            break
        try:
            response = fetch_public(url, max_bytes=max_response_bytes, timeout_seconds=timeout_seconds)
            receipts[name] = _retain_response(directory, response)
        except (OSError, ValueError, urllib.error.URLError) as error:
            errors.append({"source": name, "reason": type(error).__name__})
    try:
        parsed = normalize_current_prices(directory, receipts, unit_review)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
        parsed = {"prices": [], "raw_price_candidates": [], "errors": [{"reason": type(error).__name__}]}
    result = {
        "study_id": STUDY_ID,
        "status": "captured" if receipts else "capture_failed",
        "capture_dir": str(directory),
        "started_at": started.isoformat(),
        "completed_at": _clock().isoformat(),
        "receipts": receipts,
        "errors": errors + parsed["errors"],
        "snapshot_quality_reasons": parsed.get("snapshot_quality_reasons", []),
        "price_rows": len(parsed["prices"]),
        "eligible_price_rows": sum(row["eligible_as_feature"] for row in parsed["prices"]),
        "evidence_candidates": [],
    }
    _save_once(
        directory / "raw-price-candidates.jsonl",
        b"".join(_encode(row) + b"\n" for row in parsed["raw_price_candidates"]),
    )
    _save_once(directory / "normalized-prices.jsonl", b"".join(_encode(row) + b"\n" for row in parsed["prices"]))
    _save_once(directory / "capture.json", _encode(result) + b"\n")
    return {**result, "prices": parsed["prices"], "raw_price_candidates": parsed["raw_price_candidates"]}


def _reject_credentials(payload) -> None:
    queue = [payload]
    while queue:
        value = queue.pop()
        if isinstance(value, dict):
            if any(str(key).casefold() in CREDENTIAL_KEYS for key in value):
                raise ValueError("External batch must omit credentials and authenticated headers")
            queue.extend(value.values())
        elif isinstance(value, list):
            queue.extend(value)


def _audit_x_intervals(payload: dict, wrapper: dict, documents: list[dict], observed: str) -> dict:
    request = payload.get("request", {})
    request = request if isinstance(request, dict) else {}
    ambiguous_query = isinstance(request.get("calls"), list) and len(request["calls"]) != 1
    if isinstance(request.get("calls"), list) and len(request["calls"]) == 1:
        request = request["calls"][0]
    options = request.get("options", {})
    query = (options.get("query") if isinstance(options, dict) else None) or request.get("query", "")
    bounds = {}
    invalid_query = ambiguous_query or not isinstance(query, str)
    query = query if isinstance(query, str) else ""
    for name in ("since", "until"):
        values = re.findall(r"(?<![-\w])" + name + r":([^\s]+)", query)
        try:
            stamps = [_stamp(value + "T00:00:00+00:00") for value in values]
            bounds[name] = (max(stamps) if name == "since" else min(stamps)) if stamps else None
        except ValueError:
            invalid_query = True
    if bounds.get("since") and bounds.get("until") and bounds["since"] >= bounds["until"]:
        invalid_query = True
    counts = {}
    for row in documents:
        if not row.get("x_status_id"):
            row["query_bounds_status"] = "not_an_x_post_record"
            counts["not_an_x_post_record"] = counts.get("not_an_x_post_record", 0) + 1
            continue
        source = wrapper
        try:
            for part in row["raw_record_pointer"].split("/")[1:]:
                part = part.replace("~1", "/").replace("~0", "~")
                source = source[int(part)] if isinstance(source, list) else source[part]
            value = source.get("createdUtc") if isinstance(source, dict) else None
            stamp = datetime.fromtimestamp(value, UTC) if type(value) in (int, float) else _stamp(row["published_at"])
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError):
            stamp = None
        reason = (
            "invalid_requested_interval" if invalid_query else
            "source_creation_timestamp_missing_or_invalid" if stamp is None else
            "source_creation_in_future" if stamp > _stamp(observed) else
            "source_creation_outside_requested_interval" if (
                (bounds.get("since") and stamp < bounds["since"])
                or (bounds.get("until") and stamp >= bounds["until"])
            ) else "within_requested_interval" if any(bounds.values()) else "unbounded_current_capture"
        )
        row["query_bounds_status"] = reason
        if stamp is not None:
            row["source_created_at"] = stamp.isoformat()
        if reason not in ("within_requested_interval", "unbounded_current_capture"):
            row["record_kind"] = "request_filter_quarantined"
            row["quality_reasons"] = sorted(set(row.get("quality_reasons", []) + [reason]))
            row["full_text_candidate_for_review"] = False
        counts[reason] = counts.get(reason, 0) + 1
    return {"query": query, "record_statuses": counts, "completeness_claimed": False}


def ingest_external_batch(root: Path, payload: dict, *, source_kind: str, max_bytes: int = 2_000_000) -> dict:
    """Retain an external API batch with actual ingestion time; reported earlier times remain unverified."""
    if source_kind not in ("x", "news") or not isinstance(payload, dict):
        raise ValueError("External batch requires an X or news response object")
    _reject_credentials(payload)
    raw_payload = _encode(payload)
    if len(raw_payload) > max_bytes:
        raise ValueError("External batch exceeds the byte limit")
    observed = _clock().isoformat()
    wrapper = {
        "retrieved_at": observed,
        "first_observed_at": observed,
        "request": {"collector": "external_api_ingestion", "source_kind": source_kind},
        "reported_collector_metadata": {
            key: payload.get(key) for key in ("retrieved_at", "first_observed_at", "request")
        },
        "response": payload.get("response", payload),
    }
    raw = _encode(wrapper) + b"\n"
    digest = hashlib.sha256(raw).hexdigest()
    directory = root / STUDY_ID / "external-batches" / digest
    name = "source-response.json"
    _save_once(directory / name, raw)
    indexed = build_corpus([(name, raw)])
    interval_audit = _audit_x_intervals(payload, wrapper, indexed["documents"], observed) if source_kind == "x" else None
    _save_once(directory / "documents.jsonl", b"".join(_encode(row) + b"\n" for row in indexed["documents"]))
    if interval_audit is not None:
        _save_once(directory / "query-bounds-audit.json", _encode(interval_audit) + b"\n")
    result = {
        "study_id": STUDY_ID,
        "source_kind": source_kind,
        "observed_at": observed,
        "raw_file": str(directory / name),
        "raw_sha256": digest,
        "candidate_index": str(directory / "documents.jsonl"),
        "coverage": indexed["coverage"],
        "supervised_examples": 0,
        "historical_vintage_verified": False,
        "query_interval_audit": interval_audit,
    }
    _save_once(directory / "ingestion.json", _encode(result) + b"\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect = subparsers.add_parser("collect")
    collect.add_argument("--stop-at", required=True)
    collect.add_argument("--unit-review", type=Path)
    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--source-kind", choices=("x", "news"), required=True)
    ingest.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        review = _decode(args.unit_review.read_bytes()) if args.unit_review else None
        result = collect_public_snapshot(args.root, stop_at=args.stop_at, unit_review=review)
        result = {key: value for key, value in result.items() if key not in ("prices", "raw_price_candidates")}
    else:
        result = ingest_external_batch(args.root, _decode(args.input.read_bytes()), source_kind=args.source_kind)
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
