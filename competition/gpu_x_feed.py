"""Build a short-excerpt X feed with capture-time engagement and private source provenance."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlsplit

from competition.gpu_grounding_corpus import build_corpus, canonical_source_url

METRIC_PATHS = MappingProxyType(
    {
        "likes": ("likeCount", "like_count", "favorite_count", "public_metrics.like_count", "legacy.favorite_count"),
        "reposts": (
            "retweetCount",
            "retweet_count",
            "repostCount",
            "public_metrics.retweet_count",
            "legacy.retweet_count",
        ),
        "replies": ("replyCount", "reply_count", "public_metrics.reply_count", "legacy.reply_count"),
        "quotes": ("quoteCount", "quote_count", "public_metrics.quote_count", "legacy.quote_count"),
        "views": (
            "viewCount",
            "view_count",
            "views.count",
            "views",
            "public_metrics.impression_count",
            "legacy.views.count",
        ),
    }
)
INTERACTIONS = ("likes", "reposts", "replies", "quotes")
STATUS_PATH = re.compile(r"^/(?:[A-Za-z0-9_]{1,15}|i)/status/([1-9][0-9]{0,19})$")
GPU_TERMS = re.compile(
    r"\b(?:gpus?|[ahb]100|h200|b200|b300|gb200|gb300|mi300x|mi325x|mi350x|mi355x|nvidia|nebius|coreweave|runpod)\b",
    re.IGNORECASE,
)
RENTAL_TERMS = re.compile(
    r"\b(?:rentals?|rent|pricing|prices?|rates?|on-demand|reserved|spot|gpu.hour)\b|\$/h(?:ou)?r", re.IGNORECASE
)
CAPACITY_TERMS = re.compile(
    r"\b(?:capacity|supply|demand|shortages?|available|availability|outage|deployment|sold.out)\b", re.IGNORECASE
)


def _stamp(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Capture timestamps require strings")
    value = value.removesuffix(" UTC") + ("+00:00" if value.endswith(" UTC") else "")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        stamp = parsedate_to_datetime(value)
    if stamp.tzinfo is None:
        raise ValueError("Capture timestamps require a timezone")
    return stamp.astimezone(UTC)


def _pointer(value, pointer: str):
    for part in pointer.split("/")[1:] if pointer else []:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _field(record: dict, path: str):
    value = record
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _counter(value) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,20}", value):
        return int(value)
    return None


def _metrics(record: dict) -> tuple[dict, list[str]]:
    metrics, flags = {}, []
    for name, paths in METRIC_PATHS.items():
        values = [_field(record, path) for path in paths]
        known = {_counter(value) for value in values if _counter(value) is not None}
        metrics[name] = next(iter(known)) if len(known) == 1 else None
        if len(known) > 1:
            flags.append("conflicting_" + name)
        if any(value is not None and not isinstance(value, dict) and _counter(value) is None for value in values):
            flags.append("invalid_" + name)
    return metrics, flags


def _capture_stamp(payload: dict, now: datetime) -> tuple[datetime | None, list[str]]:
    stamps, flags = [], []
    for field in ("observed_at", "retrieved_at", "captured_at"):
        value = payload.get(field)
        if value is None:
            continue
        try:
            stamp = _stamp(value)
        except (ValueError, TypeError, OverflowError):
            flags.append("capture_timestamp_invalid")
            continue
        if stamp > now:
            return None, ["capture_timestamp_in_future"]
        stamps.append(stamp)
    if not stamps:
        return None, flags + ["capture_timestamp_missing"]
    if (max(stamps) - min(stamps)).total_seconds() > 300:
        return None, flags + ["capture_timestamps_conflict"]
    return max(stamps), flags


def _excerpt(text: str) -> str:
    plain = " ".join(text.split())
    short = " ".join(plain.split()[:25])
    return short[:159].rstrip() + "…" if short != plain or len(short) > 160 else short


def _post_url(value: str, post_id: str) -> str:
    normalized = canonical_source_url(value)
    parsed = urlsplit(normalized)
    match = STATUS_PATH.fullmatch(parsed.path)
    if parsed.hostname != "x.com" or match is None or match.group(1) != post_id:
        raise ValueError("Only the matching original X status URL is allowed")
    return normalized


def build_feed(inputs: list[tuple[str, bytes]], *, now: datetime | None = None) -> dict:
    """Deduplicate source post IDs, choosing a whole latest valid metric snapshot without historical backdating."""
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("Feed generation clock requires a timezone")
    now = now.astimezone(UTC)
    candidates, manifest, errors = defaultdict(list), [], []
    source_records, ignored = 0, 0
    for name, raw in sorted(inputs):
        raw_hash = hashlib.sha256(raw).hexdigest()
        manifest.append({"path": name, "sha256": raw_hash, "bytes": len(raw)})
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Source response requires an object")
        except (ValueError, UnicodeError, RecursionError):
            errors.append({"raw_file": name, "reason": "input_json_invalid"})
            continue
        captured, capture_flags = _capture_stamp(payload, now)
        indexed = build_corpus([(name, raw)])
        for document in indexed["documents"]:
            post_id = document.get("x_status_id")
            if document.get("source_host") != "x.com" or not post_id:
                continue
            source_records += 1
            if document.get("record_kind") != "document_candidate":
                ignored += 1
                continue
            try:
                url = _post_url(document["source_url"], post_id)
                record = _pointer(payload, document["raw_record_pointer"])
                text = _pointer(payload, document["content_pointer"]) if document.get("content_pointer") else ""
                if not isinstance(record, dict) or not isinstance(text, str):
                    raise ValueError("Post record or text pointer is invalid")
                native_id = record.get("id", record.get("rest_id"))
                if native_id is not None and str(native_id) != post_id:
                    raise ValueError("Native post ID and original URL disagree")
            except (ValueError, TypeError, KeyError, IndexError):
                ignored += 1
                continue
            metrics, metric_flags = _metrics(record)
            posted = _stamp(document["published_at"]) if document.get("published_at") else None
            flags = sorted(set(capture_flags + metric_flags))
            valid_capture = captured is not None
            publication_stamps = [
                _stamp(item["value"])
                for item in document.get("publication_metadata", [])
                if item.get("precision") == "timestamp"
            ]
            if any(stamp > now or captured is not None and stamp > captured for stamp in publication_stamps):
                valid_capture = False
                flags.append("publication_after_capture_or_now")
            candidates[post_id].append(
                {
                    "url": url,
                    "author": document.get("author"),
                    "posted_at": posted.isoformat() if posted else None,
                    "text": text,
                    "body_sha256": document.get("content_sha256"),
                    "metrics": metrics,
                    "captured": captured,
                    "valid_capture": valid_capture,
                    "flags": flags,
                    "lexical_tier": document["lexical_relevance"]["tier"],
                    "edit_ids": record.get("editHistoryTweetIds", record.get("edit_history_tweet_ids", [])),
                    "provenance": {
                        key: document.get(key)
                        for key in (
                            "raw_file",
                            "raw_file_sha256",
                            "raw_record_pointer",
                            "content_pointer",
                            "content_sha256",
                        )
                    },
                }
            )
    posts, provenance = [], {}
    for post_id, versions in sorted(candidates.items()):
        valid = [value for value in versions if value["valid_capture"]]
        selected = max(
            valid or versions,
            key=lambda value: (value["captured"] or datetime.min.replace(tzinfo=UTC), value["provenance"]["raw_file"]),
        )
        metrics = selected["metrics"] if valid else {key: None for key in METRIC_PATHS}
        known = [metrics[key] for key in INTERACTIONS if metrics[key] is not None]
        high = bool(
            (metrics["likes"] is not None and metrics["likes"] >= 100)
            or (metrics["reposts"] is not None and metrics["reposts"] >= 25)
            or (metrics["views"] is not None and metrics["views"] >= 10000)
        )
        gpu = bool(GPU_TERMS.search(selected["text"])) or selected["lexical_tier"] != "keyword_unmatched"
        row = {
            "post_id": post_id,
            "url": selected["url"],
            "author": selected["author"],
            "posted_at": selected["posted_at"],
            "excerpt": _excerpt(selected["text"]),
            **metrics,
            "interactions": sum(known) if known else None,
            "interactions_partial": len(known) != len(INTERACTIONS),
            "metrics_as_of": selected["captured"].isoformat() if valid else None,
            "metrics_status": "captured_snapshot" if valid else "unknown_or_quarantined",
            "high_engagement": high,
            "rental_price_relevant": gpu and bool(RENTAL_TERMS.search(selected["text"])),
            "capacity_relevant": gpu and bool(CAPACITY_TERMS.search(selected["text"])),
            "gpu_relevant": gpu,
            "lexical_tier": selected["lexical_tier"],
            "capture_count": len({value["provenance"]["raw_file_sha256"] for value in versions}),
            "body_version_count": len({value["body_sha256"] for value in versions if value["body_sha256"]}),
            "body_sha256": selected["body_sha256"],
            "provenance_id": post_id,
        }
        posts.append(row)
        provenance[post_id] = {
            "source_record_count": len(versions),
            "edit_history_status_ids": sorted(
                {
                    str(item)
                    for value in versions
                    for item in (value["edit_ids"] if isinstance(value["edit_ids"], list) else [])
                    if isinstance(item, (str, int)) and re.fullmatch(r"[1-9][0-9]{0,19}", str(item))
                }
            ),
            "observed_body_hashes": sorted({value["body_sha256"] for value in versions if value["body_sha256"]}),
            "captures": [
                {
                    **value["provenance"],
                    "captured_at": value["captured"].isoformat() if value["captured"] else None,
                    "metrics_valid": value["valid_capture"],
                    "quality_flags": value["flags"],
                }
                for value in versions
            ],
            "interpretation": "Captured text variants do not independently prove edits; engagement counters are retained-source snapshots, not historical-at-publication measurements.",
        }
    posts.sort(
        key=lambda row: (
            row["high_engagement"],
            row["interactions"] if row["interactions"] is not None else -1,
            row["views"] if row["views"] is not None else -1,
            row["posted_at"] or "",
        ),
        reverse=True,
    )
    published = [row["posted_at"] for row in posts if row["posted_at"]]
    metric_times = [row["metrics_as_of"] for row in posts if row["metrics_as_of"]]
    summary = {
        "input_files": len(manifest),
        "source_x_records": source_records,
        "distinct_posts": len(posts),
        "distinct_authors": len({row["author"] for row in posts if row["author"]}),
        "high_engagement_posts": sum(row["high_engagement"] for row in posts),
        "rental_price_relevant_posts": sum(row["rental_price_relevant"] for row in posts),
        "capacity_relevant_posts": sum(row["capacity_relevant"] for row in posts),
        "high_engagement_rental_or_capacity_posts": sum(
            row["high_engagement"] and (row["rental_price_relevant"] or row["capacity_relevant"]) for row in posts
        ),
        "all_interactions_unknown_posts": sum(row["interactions"] is None for row in posts),
        "partial_interaction_posts": sum(row["interactions_partial"] for row in posts),
        "metrics_quarantined_posts": sum(row["metrics_status"] != "captured_snapshot" for row in posts),
        "ignored_source_x_records": ignored,
        "invalid_input_files": len(errors),
        "post_time_min": min(published) if published else None,
        "post_time_max": max(published) if published else None,
        "metrics_as_of_min": min(metric_times) if metric_times else None,
        "metrics_as_of_max": max(metric_times) if metric_times else None,
        "high_engagement_rule": "Exploratory: likes >=100 OR reposts >=25 OR views >=10000; missing counters remain unknown.",
        "interpretation": "Counters as returned at capture; engagement and lexical relevance do not establish GPU price impact. No historical engagement features or causal effect is inferred.",
    }
    return {
        "feed": {"schema_version": 1, "generated_at": now.isoformat(), "posts": posts, "summary": summary},
        "summary": summary,
        "provenance": provenance,
        "manifest": {"schema_version": 1, "raw_files": manifest, "errors": errors},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or any(not directory.is_dir() for directory in args.raw_dir):
        raise ValueError("Existing raw directories and a new output directory are required")
    inputs = [
        (str(path), path.read_bytes()) for directory in args.raw_dir for path in sorted(directory.rglob("*.json"))
    ]
    if not inputs:
        raise ValueError("No retained JSON snapshots found")
    result = build_feed(inputs)
    args.output_dir.mkdir(parents=True)
    for name, value in (
        ("feed.json", result["feed"]),
        ("summary.json", result["summary"]),
        ("private-provenance.json", result["provenance"]),
        ("manifest.json", result["manifest"]),
    ):
        with (args.output_dir / name).open("x") as stream:
            json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    sys.stdout.write(json.dumps(result["summary"], sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
