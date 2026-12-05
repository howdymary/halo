"""Normalize local Firecrawl discovery records into unqualified, timestamped X-post captures.

Explicit post metadata is required; markdown and search snippets never establish publication or identity.
"""

import argparse
import hashlib
import ipaddress
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

MAX_EXCERPT_WORDS = 12
METRIC_FIELDS = frozenset(
    ("like_count", "retweet_count", "repost_count", "reply_count", "quote_count", "bookmark_count", "impression_count")
)
UNKNOWN_IDENTITIES = frozenset(("unknown", "unspecified", "global", "any", "all", "multiple", "n/a", "none", "null"))
POST_PATH = re.compile(r"/([A-Za-z0-9_]{1,15})/status/([1-9][0-9]{0,19})(?:/photo/[0-9]+)?/?\Z")
X_EPOCH = datetime(2010, 11, 4, 1, 42, 54, 657000, UTC)
INPUT_EXAMPLE = '{"records":[{"source_url":"https://x.com/author/status/POST_ID","post":{"id":"POST_ID","username":"author","created_at":"PLATFORM_ISO_TIMESTAMP","public_metrics":{"like_count":0}},"publication_provenance":{"source_url":"https://x.com/author/status/POST_ID","field":"created_at","value":"PLATFORM_ISO_TIMESTAMP","method":"platform_metadata"}}]}'


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _timestamp(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("missing_platform_created_at")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("invalid_platform_timestamp") from None
    if stamp.tzinfo is None:
        raise ValueError("timestamp_requires_timezone")
    return stamp.astimezone(UTC)


def _public_url(value) -> str:
    if not isinstance(value, str) or not value.isprintable() or any(char.isspace() for char in value):
        raise ValueError("invalid_source_url")
    parsed = urlsplit(value)
    host = parsed.hostname
    if (
        parsed.scheme != "https"
        or not host
        or "." not in host
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError("source_requires_public_https_url")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if host.endswith((".local", ".localhost", ".internal")):
            raise ValueError("source_requires_public_https_url") from None
    else:
        if not address.is_global:
            raise ValueError("source_requires_public_https_url")
    if host.lower() in ("x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"):
        host = "x.com"
    return urlunsplit(("https", host.lower(), parsed.path.rstrip("/"), "", ""))


def _records(payload: dict) -> list[dict]:
    if not isinstance(payload, dict):
        raise ValueError("input_requires_json_object")
    if "records" in payload:
        records = payload["records"]
    else:
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            raise ValueError("firecrawl_data_requires_object")
        if "web" in data:
            records = data["web"]
        else:
            record = dict(data.get("json", data))
            metadata = data.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError("scrape_metadata_requires_object")
            for field in ("post", "publication_provenance", "target_identity", "evidence_excerpt"):
                if field not in record and field in metadata:
                    record[field] = metadata[field]
            record.setdefault("source_url", metadata.get("sourceURL", metadata.get("url")))
            records = [record]
    if not isinstance(records, list) or not records or any(not isinstance(row, dict) for row in records):
        raise ValueError("input_requires_nonempty_record_list")
    result = []
    for original in records:
        row = dict(original)
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("record_metadata_requires_object")
        for field in ("post", "publication_provenance", "target_identity", "evidence_excerpt"):
            if field not in row and field in metadata:
                row[field] = metadata[field]
        row.setdefault("source_url", row.get("url", metadata.get("sourceURL", metadata.get("url"))))
        result.append(row)
    return result


def _known_contract(value) -> bool:
    if isinstance(value, str):
        return bool(value.strip()) and value.isprintable() and value.strip().casefold() not in UNKNOWN_IDENTITIES
    if isinstance(value, dict):
        return bool(value) and all(
            isinstance(key, str) and _known_contract(key) and _known_contract(item) for key, item in value.items()
        )
    if isinstance(value, list):
        return bool(value) and all(_known_contract(item) for item in value)
    return type(value) in (int, float, bool)


def _target(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    result = {}
    for field in ("provider", "sku", "region"):
        label = value.get(field)
        if (
            not isinstance(label, str)
            or not label.strip()
            or not label.isprintable()
            or len(label) > 160
            or label.strip().casefold() in UNKNOWN_IDENTITIES
        ):
            return None
        result[field] = label
    contract = value.get("contract")
    if not isinstance(contract, dict) or not _known_contract(contract):
        return None
    encoded = json.dumps(contract, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if len(encoded) > 1024:
        return None
    result["contract"] = json.loads(encoded)
    return result


def _candidate(record: dict, index: int, observed: datetime) -> dict:
    stamp = observed.isoformat()
    reasons = ["independent_source_and_extraction_review_required"]
    result = {
        "input_index": index,
        "capture_status": "unqualified_candidate",
        "selection_ready": False,
        "publication_verified": False,
        "publication_timestamp_consistent": False,
        "first_observed_at": stamp,
        "retrieved_at": stamp,
        "source_url": None,
        "published_at": None,
        "post_id": None,
        "author": None,
        "evidence_excerpt": None,
        "excerpt_sha256": None,
        "source_text_sha256": None,
        "target_identity": None,
        "engagement_snapshot": None,
        "quarantine_reasons": reasons,
    }
    try:
        url = _public_url(record.get("source_url", record.get("url")))
    except ValueError as error:
        reasons.append(str(error))
        return result
    result["source_url"] = url
    match = POST_PATH.fullmatch(urlsplit(url).path)
    if urlsplit(url).hostname != "x.com" or match is None:
        reasons.append("not_an_x_status_post")
        return result
    username, post_id = match.groups()
    result["source_url"] = f"https://x.com/{username.lower()}/status/{post_id}"
    result["post_id"] = post_id
    post = record.get("post")
    if not isinstance(post, dict):
        reasons.append("missing_explicit_platform_post_metadata")
        return result
    if (
        post.get("id") != post_id
        or not isinstance(post.get("username"), str)
        or post["username"].casefold() != username.casefold()
    ):
        reasons.append("platform_post_identity_mismatch")
    else:
        result["author"] = {"username": post["username"], "source": "supplied_platform_metadata"}
    try:
        published = _timestamp(post.get("created_at"))
        result["published_at"] = published.isoformat()
        snowflake = X_EPOCH + timedelta(milliseconds=int(post_id) >> 22)
        result["status_id_timestamp"] = snowflake.isoformat()
        if published > observed or snowflake > observed:
            raise ValueError("future_publication_timestamp")
        provenance = record.get("publication_provenance", {})
        if (
            not isinstance(provenance, dict)
            or provenance.get("field") != "created_at"
            or provenance.get("value") != post.get("created_at")
            or provenance.get("method") != "platform_metadata"
            or _public_url(provenance.get("source_url")) != url
        ):
            raise ValueError("missing_bound_platform_publication_provenance")
        result["publication_provenance"] = {
            "source_url": url,
            "field": "created_at",
            "value": published.isoformat(),
            "method": "supplied_platform_metadata",
        }
        if abs((published - snowflake).total_seconds()) >= 1:
            raise ValueError("platform_created_at_disagrees_with_status_id")
        result["publication_timestamp_consistent"] = not any("identity_mismatch" in reason for reason in reasons)
    except (ValueError, OverflowError) as error:
        reasons.append(str(error))
    metrics = post.get("public_metrics")
    if (
        isinstance(metrics, dict)
        and all(key in METRIC_FIELDS and type(value) is int and value >= 0 for key, value in metrics.items())
        and (
            "retweet_count" not in metrics
            or "repost_count" not in metrics
            or metrics["retweet_count"] == metrics["repost_count"]
        )
    ):
        result["engagement_snapshot"] = {
            "observed_at": stamp,
            "metrics": dict(metrics),
            "measurement_kind": "cumulative_platform_counters_at_capture",
            "is_forecast_label": False,
        }
    else:
        reasons.append("missing_or_invalid_engagement_snapshot")
    text, excerpt = post.get("text"), record.get("evidence_excerpt")
    if isinstance(text, str):
        try:
            result["source_text_sha256"] = _digest(text.encode())
        except UnicodeEncodeError:
            reasons.append("invalid_platform_text_unicode")
            text = None
    if isinstance(excerpt, str) and excerpt.strip():
        words = list(re.finditer(r"\S+", excerpt))
        excerpt = excerpt[: words[MAX_EXCERPT_WORDS - 1].end()] if len(words) > MAX_EXCERPT_WORDS else excerpt
        if not isinstance(text, str) or excerpt not in text:
            reasons.append("excerpt_requires_exact_platform_text_match")
        else:
            result["evidence_excerpt"] = excerpt
            result["excerpt_sha256"] = _digest(excerpt.encode())
    try:
        result["target_identity"] = _target(record.get("target_identity"))
    except (ValueError, TypeError):
        result["target_identity"] = None
    if result["target_identity"] is None:
        reasons.append("missing_exact_provider_sku_region_contract")
    return result


def normalize_capture(payload: dict) -> dict:
    """Stamp the current observation time and preserve candidates without authenticating local assertions."""
    observed = datetime.now(UTC)
    records = _records(payload)
    candidates, duplicates, seen = [], [], set()
    for index, record in enumerate(records):
        candidate = _candidate(record, index, observed)
        key = "x-status:" + candidate["post_id"] if candidate["post_id"] else candidate["source_url"]
        if key and key in seen:
            duplicates.append(index)
            continue
        if key:
            seen.add(key)
        candidates.append(candidate)
    return {
        "manifest": {
            "schema_version": 1,
            "captured_at": observed.isoformat(),
            "collector": "local_firecrawl_record_normalizer",
            "input_sha256": _digest(
                json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
            ),
            "input_records": len(records),
            "candidate_records": len(candidates),
            "duplicate_input_indices": duplicates,
            "max_excerpt_words_per_source": MAX_EXCERPT_WORDS,
            "eligible_records": 0,
            "publication_verification": "Local metadata consistency only; external platform authenticity and semantic extraction remain unverified",
            "observation_policy": "Current capture time; input first_observed_at/retrieved_at values are ignored, never backdated",
            "engagement_policy": "Observed cumulative counters are features, not future seven-day outcomes or forecast labels",
        },
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Explicit input schema: " + INPUT_EXAMPLE)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    output = normalize_capture(json.loads(raw))
    manifest_path, candidates_path = (args.output_dir / name for name in ("manifest.json", "candidates.jsonl"))
    if manifest_path.exists() or candidates_path.exists():
        raise ValueError("Output exists; choose a fresh capture directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates_raw = "".join(
        json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in output["candidates"]
    ).encode()
    output["manifest"].update({"input_file_sha256": _digest(raw), "candidates_sha256": _digest(candidates_raw)})
    with candidates_path.open("xb") as stream:
        stream.write(candidates_raw)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(output["manifest"], stream, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(json.dumps(output["manifest"], indent=2) + "\n")


if __name__ == "__main__":
    main()
