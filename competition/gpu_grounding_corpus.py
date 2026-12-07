"""Index retained GPU-context responses without exporting source bodies or creating supervision.

Raw-file pointers preserve recoverability; provenance, duplicate groups and provisional splits stay auditable.
"""

import argparse
import hashlib
import ipaddress
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PUBLICATION_FIELDS = (
    "created_at",
    "createdAt",
    "createdUtc",
    "published_at",
    "publication_timestamp",
    "publishedTime",
    "published_time",
    "datePublished",
    "article:published_time",
    "og:published_time",
)
TRACKING_PARAMETERS = frozenset(("fbclid", "gclid", "msclkid", "mc_cid", "mc_eid"))
X_HOSTS = frozenset(("x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"))
STATUS_PATH = re.compile(r"/(?:[A-Za-z0-9_]{1,15}|i)/status/([1-9][0-9]{0,19})(?:/photo/[0-9]+)?/?\Z")
NEAR_DUPLICATE_THRESHOLD = 0.85
SHINGLE_WORDS = 5
MIN_NEAR_DUPLICATE_WORDS = 20
GPU_KEYWORDS = frozenset(
    (
        "gpu",
        "gpus",
        "h100",
        "h200",
        "b200",
        "b300",
        "a100",
        "gb200",
        "gb300",
        "blackwell",
        "hopper",
        "nebius",
        "coreweave",
        "runpod",
        "crusoe",
        "nvidia",
        "amd",
        "mi300x",
        "mi325x",
        "mi350",
        "mi350x",
        "mi355x",
    )
)
COMMERCIAL_KEYWORDS = frozenset(
    (
        "rent",
        "rental",
        "rentals",
        "pricing",
        "price",
        "prices",
        "capacity",
        "cloud",
        "hour",
        "hourly",
        "datacenter",
        "datacenters",
    )
)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def canonical_source_url(value: str) -> str:
    """Normalize public HTTPS URLs, removing fragments and known tracking parameters; reject private hosts."""
    if not isinstance(value, str) or not value.isprintable() or any(char.isspace() for char in value):
        raise ValueError("missing_or_invalid_source_url")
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
        if host.endswith((".local", ".internal", ".localhost")):
            raise ValueError("source_requires_public_https_url") from None
    else:
        if not address.is_global:
            raise ValueError("source_requires_public_https_url")
    host = "x.com" if host.lower() in X_HOSTS else host.lower()
    path = parsed.path.rstrip("/") or "/"
    query = (
        ""
        if host == "x.com"
        else urlencode(
            sorted(
                (key, item)
                for key, item in parse_qsl(parsed.query, keep_blank_values=True)
                if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMETERS
            )
        )
    )
    return urlunsplit(("https", host, path, query, ""))


def _timestamp(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp_missing")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("timestamp_invalid") from None
    if stamp.tzinfo is None:
        raise ValueError("timestamp_requires_timezone")
    return stamp.astimezone(UTC)


def _label(value) -> str | None:
    return value if isinstance(value, str) and value.strip() and value.isprintable() and len(value) <= 240 else None


def _pointer(parent: str, key) -> str:
    return parent + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _collector_context(entry: dict, *nodes) -> dict:
    statuses, failed = [], False
    for node in (entry, *nodes):
        if not isinstance(node, dict):
            continue
        error = node.get("error")
        failed = failed or node.get("success") is False or bool(error)
        for status in (node.get("upstreamStatus"), error.get("status") if isinstance(error, dict) else None):
            if type(status) is int and 100 <= status <= 599:
                statuses.append(status)
    failing_status = next((status for status in statuses if status >= 400), None)
    return {
        "_collector_provider": entry.get("provider"),
        "_collector_capability": entry.get("capability"),
        "_collector_failed": failed or failing_status is not None,
        "_collector_upstream_status": failing_status if failing_status is not None else next(iter(statuses), None),
    }


def _response_records(payload: dict) -> tuple[list[tuple[str, dict]], dict, dict, dict]:
    wrapper = payload if "response" in payload else {}
    response = payload.get("response", payload)
    if not isinstance(response, dict):
        return [("/response" if wrapper else "", {})], wrapper, {}, {}
    base = "/response" if wrapper else ""
    data = response.get("data", response)
    base = _pointer(base, "data") if "data" in response else base
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        records = []
        for entry_index, entry in enumerate(data["alexandria"]):
            entry_base = _pointer(_pointer(base, "alexandria"), entry_index)
            if not isinstance(entry, dict):
                records.append((entry_base, {"_invalid_record_shape": True}))
                continue
            if not isinstance(entry.get("data"), dict):
                context = _collector_context(entry)
                records.append((entry_base, {"_empty_result_set": not context["_collector_failed"], **context}))
                continue
            body, body_base = entry["data"], _pointer(entry_base, "data")
            output = body.get("output", {})
            output_data = output.get("data", {}) if isinstance(output, dict) else {}
            if isinstance(output_data, dict) and isinstance(output_data.get("items"), list):
                rows, rows_base = output_data["items"], body_base + "/output/data/items"
            elif isinstance(body.get("tweets"), list):
                rows, rows_base = body["tweets"], _pointer(body_base, "tweets")
            elif isinstance(body.get("items"), list):
                rows, rows_base = body["items"], _pointer(body_base, "items")
            else:
                rows, rows_base = [{"_empty_result_set": True}], body_base
            if not rows:
                rows, rows_base = [{"_empty_result_set": True}], body_base
            context = _collector_context(entry, body, output, output_data)
            for index, row in enumerate(rows):
                view = dict(row) if isinstance(row, dict) else {"_invalid_record_shape": True}
                view.update(context)
                records.append((_pointer(rows_base, index) if rows_base != body_base else body_base, view))
        return records or [(base, {"_empty_result_set": True})], wrapper, response, {}
    users = {}
    includes = response.get("includes", {})
    if isinstance(includes, dict):
        for user in includes.get("users", []) if isinstance(includes.get("users"), list) else []:
            if isinstance(user, dict) and isinstance(user.get("id"), str):
                users[user["id"]] = user
    if isinstance(data, list):
        records = [
            (_pointer(base, index), row if isinstance(row, dict) else {"_invalid_record_shape": True})
            for index, row in enumerate(data)
        ]
    elif isinstance(data, dict):
        container = next(
            (key for key in ("web", "tweets", "results", "records") if isinstance(data.get(key), list)), None
        )
        if container:
            records = [
                (
                    _pointer(_pointer(base, container), index),
                    row if isinstance(row, dict) else {"_invalid_record_shape": True},
                )
                for index, row in enumerate(data[container])
            ]
        else:
            records = [(base, data)]
    else:
        records = [(base, {})]
    if isinstance(includes, dict) and isinstance(includes.get("tweets"), list):
        include_base = "/response/includes/tweets" if wrapper else "/includes/tweets"
        records.extend(
            (_pointer(include_base, index), row)
            for index, row in enumerate(includes["tweets"])
            if isinstance(row, dict)
        )
    return records or [(base, {"_empty_result_set": True})], wrapper, response, users


def _publication(record: dict, metadata: dict, pointer: str, observed: datetime, reasons: list) -> dict:
    candidates, precise, days = [], set(), set()
    owners = [(pointer, record), (_pointer(pointer, "metadata"), metadata)]
    owners.extend(
        (_pointer(pointer, key), record[key]) for key in ("legacy", "post") if isinstance(record.get(key), dict)
    )
    for owner, values in owners:
        for field in PUBLICATION_FIELDS:
            value = values.get(field)
            if value is None:
                continue
            if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                try:
                    day = date.fromisoformat(value)
                    candidates.append({"pointer": _pointer(owner, field), "value": value, "precision": "day"})
                    if day > observed.date():
                        reasons.append("publication_date_in_future")
                    else:
                        days.add(day.isoformat())
                except ValueError:
                    reasons.append("publication_date_invalid")
                continue
            try:
                stamp = (
                    datetime.fromtimestamp(value, UTC)
                    if field == "createdUtc" and type(value) in (int, float) and math.isfinite(value)
                    else _timestamp(value)
                )
                candidates.append(
                    {"pointer": _pointer(owner, field), "value": stamp.isoformat(), "precision": "timestamp"}
                )
                if stamp > observed:
                    reasons.append("publication_timestamp_in_future")
                else:
                    precise.add(stamp.isoformat())
            except (ValueError, OverflowError):
                reasons.append("publication_timestamp_invalid_or_unzoned")
    if len(precise) > 1 or len(days) > 1 or (precise and days and {value[:10] for value in precise} != days):
        reasons.append("conflicting_publication_metadata")
        return {"published_at": None, "publication_date": None, "publication_metadata": candidates}
    if not candidates:
        reasons.append("publication_metadata_missing")
    return {
        "published_at": next(iter(precise), None),
        "publication_date": next(iter(days), None),
        "publication_metadata": candidates,
    }


def _source_text(record: dict, pointer: str) -> tuple[str | None, str | None, str]:
    for fields in (
        ("note_tweet", "note_tweet_results", "result", "text"),
        ("note_tweet", "text"),
        ("post", "text"),
        ("legacy", "full_text"),
    ):
        nested = record
        for field in fields:
            nested = nested.get(field) if isinstance(nested, dict) else None
        if isinstance(nested, str) and nested.strip():
            nested_pointer = pointer
            for field in fields:
                nested_pointer = _pointer(nested_pointer, field)
            return nested, nested_pointer, "full_text"
    for field in ("markdown", "full_text", "text", "content"):
        if isinstance(record.get(field), str) and record[field].strip():
            return record[field], _pointer(pointer, field), "full_text"
    if isinstance(record.get("description"), str) and record["description"].strip():
        return record["description"], _pointer(pointer, "description"), "search_snippet"
    return None, None, "metadata_only"


def _document(
    record: dict, pointer: str, wrapper: dict, response: dict, users: dict, raw_path: str, raw_hash: str, now: datetime
) -> tuple[dict, list[str]]:
    metadata = record.get("metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    annotations = wrapper.get("metadata", {})
    annotations = annotations if isinstance(annotations, dict) else {}
    supplied = {**annotations, **metadata, **record}
    reasons = ["semantic_source_review_required", "redistribution_rights_review_required"]
    if record.get("_invalid_record_shape"):
        reasons.append("invalid_record_shape")
    if record.get("_empty_result_set"):
        reasons.append("collector_empty_or_unsupported_result_set")
    request = wrapper.get("request", {})
    request = request if isinstance(request, dict) else {}
    collector = _label(wrapper.get("collector", request.get("collector"))) or "unspecified"
    user = users.get(str(record.get("author_id")), {})
    author = _label(record.get("username", record.get("authorUsername", user.get("username"))))
    identifier = record.get("id", record.get("rest_id"))
    post_id = str(identifier) if type(identifier) in (str, int) else None
    is_post = bool(post_id and post_id.isdigit() and (record.get("author_id") or author or record.get("created_at")))
    url_value = next(
        (
            value
            for value in (record.get("source_url"), record.get("url"), metadata.get("sourceURL"), metadata.get("url"))
            if isinstance(value, str) and value
        ),
        None,
    )
    if url_value is None and is_post:
        url_value = "https://x.com/" + (author or "i") + "/status/" + post_id
    try:
        url = canonical_source_url(url_value)
    except ValueError:
        url = None
        reasons.append("missing_or_nonpublic_source_url")
    host = urlsplit(url).hostname if url else None
    match = STATUS_PATH.fullmatch(urlsplit(url).path) if host == "x.com" else None
    status_id = match.group(1) if match else None
    if status_id:
        path_author = urlsplit(url).path.split("/")[1]
        if path_author != "i" and not author:
            author = path_author
        if post_id and post_id != status_id:
            reasons.append("post_id_url_mismatch")
    text, content_pointer, content_kind = _source_text(record, pointer)
    title, title_pointer = None, None
    for owner, values in ((pointer, record), (_pointer(pointer, "metadata"), metadata), ("/metadata", annotations)):
        if isinstance(values.get("title"), str):
            title, title_pointer = values["title"], _pointer(owner, "title")
            break
    title_hash = None
    if title is not None:
        try:
            title_hash = _digest(title.encode())
        except UnicodeEncodeError:
            reasons.append("invalid_title_unicode")
    words, content_hash, normalized_hash = [], None, None
    if text is not None:
        try:
            content_hash = _digest(text.encode())
            words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
            normalized_hash = _digest(" ".join(words).encode()) if words else None
        except UnicodeEncodeError:
            reasons.append("invalid_source_text_unicode")
    if content_kind != "full_text":
        reasons.append("full_source_body_missing")
    if len(words) < MIN_NEAR_DUPLICATE_WORDS:
        reasons.append("short_or_missing_source_text")
    reported_retrieval = wrapper.get("retrieved_at", record.get("retrieved_at"))
    retrieved, retrieval_basis = now.isoformat(), "normalization_clock_network_retrieval_unknown"
    if reported_retrieval is not None:
        try:
            retained = _timestamp(reported_retrieval)
            if retained > now:
                raise ValueError("future")
            retrieved, retrieval_basis = retained.isoformat(), "collector_reported_unverified"
        except (ValueError, OverflowError):
            reasons.append("collector_retrieval_timestamp_invalid_or_future")
    else:
        reasons.append("collector_retrieval_timestamp_missing")
    publication = _publication(record, metadata, pointer, now, reasons)
    if publication["published_at"] and publication["published_at"] > retrieved:
        reasons.append("publication_after_reported_retrieval")
    models = supplied.get("models", supplied.get("model", supplied.get("gpu_model")))
    models = [models] if isinstance(models, str) else models if isinstance(models, list) else []
    models = sorted({_label(value) for value in models} - {None})
    event = _label(supplied.get("event_id"))
    family = _label(supplied.get("family"))
    source_group = _label(supplied.get("source_group")) or (
        ("x-author:" + (author.casefold() if author else str(record.get("author_id", status_id))))
        if status_id
        else host.removeprefix("www.")
        if host
        else None
    )
    references = record.get("referenced_tweets", [])
    references = (
        sorted(
            {
                str(value["id"])
                for value in references
                if isinstance(value, dict) and str(value.get("id", "")).isdigit()
            }
        )
        if isinstance(references, list)
        else []
    )
    for field in ("quoted_status_id", "inReplyToId"):
        if str(record.get(field, "")).isdigit():
            references.append(str(record[field]))
    word_set = set(words)
    gpu_hits = sorted(word_set & GPU_KEYWORDS)
    commercial_hits = sorted(word_set & COMMERCIAL_KEYWORDS)
    if not gpu_hits:
        reasons.append("lexical_gpu_context_not_detected")
    document = {
        "document_id": "gpu-doc-" + _digest(_json_bytes([raw_path, raw_hash, pointer]))[:24],
        "status": "unqualified_candidate",
        "eligible_for_supervised_training": False,
        "raw_file": raw_path,
        "raw_file_sha256": raw_hash,
        "raw_record_pointer": pointer,
        "source_url": url,
        "source_host": host,
        "source_group": source_group,
        "collector": collector,
        "collector_provider": _label(record.get("_collector_provider", request.get("provider"))),
        "collector_capability": _label(record.get("_collector_capability", request.get("capability"))),
        "title_sha256": title_hash,
        "title_pointer": title_pointer,
        "author": author,
        "x_status_id": status_id,
        "referenced_status_ids": references,
        "provider": _label(supplied.get("provider")),
        "models": models,
        "event_id": event,
        "family": family,
        "metadata_semantically_verified": False,
        **publication,
        "publication_verified": False,
        "retrieved_at": retrieved,
        "retrieval_time_basis": retrieval_basis,
        "first_observed_at": now.isoformat(),
        "available_at": now.isoformat(),
        "reported_first_observed_at": _label(wrapper.get("first_observed_at", record.get("first_observed_at"))),
        "content_kind": content_kind,
        "content_pointer": content_pointer,
        "content_sha256": content_hash,
        "normalized_content_sha256": normalized_hash,
        "content_characters": len(text) if text is not None else 0,
        "content_words": len(words),
        "source_text_exported": False,
        "lexical_relevance": {
            "gpu_keywords": gpu_hits,
            "commercial_keywords": commercial_hits,
            "tier": "gpu_commercial_context"
            if gpu_hits and commercial_hits
            else "gpu_context"
            if gpu_hits
            else "keyword_unmatched",
            "semantically_verified": False,
        },
        "declared_license": _label(supplied.get("license")),
        "rights_review_required": True,
        "public_text_redistribution_approved": False,
        "quality_reasons": sorted(set(reasons)),
    }
    failed = response.get("success") is False or bool(response.get("error")) or record.get("_collector_failed", False)
    if failed:
        document["quality_reasons"].append("collector_reported_error")
    if response.get("_input_invalid"):
        document["quality_reasons"].append("input_json_invalid_or_unsupported")
    document["collector_upstream_status"] = record.get("_collector_upstream_status")
    document["record_kind"] = (
        "input_error"
        if response.get("_input_invalid")
        else "collector_error"
        if failed
        else "empty_or_unsupported_response"
        if record.get("_empty_result_set") or not (url or content_hash)
        else "document_candidate"
    )
    document["full_text_candidate_for_review"] = (
        document["record_kind"] == "document_candidate"
        and content_kind == "full_text"
        and content_hash is not None
        and len(words) >= MIN_NEAR_DUPLICATE_WORDS
    )
    return document, words


class _Components:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, first, second):
        first, second = self.root(first), self.root(second)
        self.parents[max(first, second)] = min(first, second)


def _assign_groups(documents: list[dict], words: list[list[str]], threshold: float, seed: int) -> dict:
    duplicates = _Components(len(documents))
    exact, shingles, postings = {}, [], defaultdict(list)
    edges = Counter()
    for index, (document, tokens) in enumerate(zip(documents, words, strict=True)):
        for field in ("source_url", "x_status_id", "content_sha256", "normalized_content_sha256"):
            value = document[field]
            if value:
                key = (field, value)
                if key in exact:
                    duplicates.join(index, exact[key])
                    edges[field] += 1
                else:
                    exact[key] = index
        signatures = (
            {
                hashlib.blake2b(
                    "\x1f".join(tokens[position : position + SHINGLE_WORDS]).encode(), digest_size=16
                ).digest()
                for position in range(len(tokens) - SHINGLE_WORDS + 1)
            }
            if len(tokens) >= MIN_NEAR_DUPLICATE_WORDS
            else set()
        )
        overlaps = Counter(other for signature in signatures for other in postings[signature])
        for other, overlap in overlaps.items():
            if overlap >= threshold * (len(signatures) + len(shingles[other]) - overlap):
                duplicates.join(index, other)
                edges["near_duplicate"] += 1
        shingles.append(signatures)
        for signature in signatures:
            postings[signature].append(index)
    duplicate_members = defaultdict(list)
    for index in range(len(documents)):
        duplicate_members[duplicates.root(index)].append(index)
    preferred = {
        root: max(
            indices,
            key=lambda index: (
                documents[index]["record_kind"] == "document_candidate",
                documents[index]["full_text_candidate_for_review"],
                documents[index]["content_kind"] == "full_text",
                documents[index]["content_words"],
                -index,
            ),
        )
        for root, indices in duplicate_members.items()
    }
    split_groups = _Components(len(documents))
    groups = {}
    status_indices = {
        document["x_status_id"]: index for index, document in enumerate(documents) if document["x_status_id"]
    }
    for index, document in enumerate(documents):
        representative = duplicates.root(index)
        split_groups.join(index, representative)
        document["duplicate_cluster_id"] = documents[representative]["document_id"]
        document["duplicate_of"] = (
            documents[preferred[representative]]["document_id"] if index != preferred[representative] else None
        )
        for reference in document["referenced_status_ids"]:
            if reference in status_indices:
                split_groups.join(index, status_indices[reference])
        for field in ("source_group", "event_id", "family"):
            if document[field]:
                key = (field, document[field])
                if key in groups:
                    split_groups.join(index, groups[key])
                else:
                    groups[key] = index
    members = defaultdict(list)
    for index in range(len(documents)):
        members[split_groups.root(index)].append(index)
    for indices in members.values():
        identity = sorted(documents[index]["document_id"] for index in indices)
        group = _digest(_json_bytes(identity))
        bucket = int(_digest(_json_bytes([seed, group]))[:16], 16) % 100
        split = "train" if bucket < 80 else "dev" if bucket < 90 else "test"
        for index in indices:
            documents[index].update(
                {
                    "split_group_id": group,
                    "provisional_split": split,
                    "split_status": "candidate_only_requires_event_family_review",
                }
            )
    return {
        "duplicate_edges": dict(edges),
        "duplicate_clusters": len({duplicates.root(index) for index in range(len(documents))}),
        "independent_split_groups": sum(
            any(documents[index]["record_kind"] == "document_candidate" for index in indices)
            for indices in members.values()
        ),
        "total_audit_split_groups": len(members),
    }


def build_corpus(
    inputs: list[tuple[str, bytes]],
    *,
    split_seed: int = 42,
    near_duplicate_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> dict:
    """Index raw JSON bytes; retain invalid records as candidates and group all known leakage relations."""
    if not 0 < near_duplicate_threshold <= 1 or not math.isfinite(near_duplicate_threshold):
        raise ValueError("near_duplicate_threshold_requires_finite_fraction")
    now = datetime.now(UTC)
    documents, texts, files = [], [], []
    for raw_path, raw in sorted(inputs):
        raw_hash = _digest(raw)
        files.append({"path": raw_path, "sha256": raw_hash, "bytes": len(raw)})
        try:
            payload = json.loads(raw, object_pairs_hook=_unique_object)
            if not isinstance(payload, dict):
                raise ValueError("json_object_required")
            records, wrapper, response, users = _response_records(payload)
        except (ValueError, UnicodeError, RecursionError):
            records, wrapper, response, users = [("", {})], {}, {"_input_invalid": True}, {}
        for pointer, record in records:
            document, tokens = _document(record, pointer, wrapper, response, users, raw_path, raw_hash, now)
            documents.append(document)
            texts.append(tokens)
    grouped = _assign_groups(documents, texts, near_duplicate_threshold, split_seed)
    reasons = Counter(reason for document in documents for reason in document["quality_reasons"])
    splits = Counter(
        document["provisional_split"] for document in documents if document["record_kind"] == "document_candidate"
    )
    warnings = []
    if grouped["independent_split_groups"] < 3:
        warnings.append("fewer_than_three_independent_split_groups")
    if any(not splits[split] for split in ("train", "dev", "test")):
        warnings.append("one_or_more_provisional_splits_empty")
    coverage = {
        "documents": len(documents),
        "record_kinds": dict(Counter(document["record_kind"] for document in documents)),
        "source_document_candidates": sum(document["record_kind"] == "document_candidate" for document in documents),
        **grouped,
        "split_documents": dict(splits),
        "audit_split_rows": dict(Counter(document["provisional_split"] for document in documents)),
        "split_count_basis": "independent_split_groups and split_documents include document_candidate rows only; audit groups/rows retain errors and empty responses",
        "warnings": warnings,
        "content_kinds": dict(Counter(document["content_kind"] for document in documents)),
        "full_text_candidates_for_review": sum(document["full_text_candidate_for_review"] for document in documents),
        "unique_full_text_candidate_clusters": len(
            {document["duplicate_cluster_id"] for document in documents if document["full_text_candidate_for_review"]}
        ),
        "sources": dict(Counter(document["source_host"] or "unknown" for document in documents)),
        "collectors": dict(Counter(document["collector"] for document in documents)),
        "collector_providers": dict(
            Counter(document["collector_provider"] or "unspecified" for document in documents)
        ),
        "lexical_relevance_tiers": dict(Counter(document["lexical_relevance"]["tier"] for document in documents)),
        "providers": dict(Counter(document["provider"] or "unannotated" for document in documents)),
        "models": dict(Counter(model for document in documents for model in document["models"])),
        "publication_timestamps": sum(document["published_at"] is not None for document in documents),
        "missing_event_or_family_review": sum(
            not document["event_id"] or not document["family"] for document in documents
        ),
        "quality_reasons": dict(sorted(reasons.items())),
        "supervised_examples": 0,
        "public_text_redistribution_approved": 0,
    }
    sample, sample_groups = [], set()
    for document in documents:
        group = (document["source_group"], document["collector_provider"], document["content_kind"])
        if group not in sample_groups and len(sample) < 10:
            sample_groups.add(group)
            sample.append(
                {
                    key: document[key]
                    for key in (
                        "document_id",
                        "source_url",
                        "raw_file",
                        "content_kind",
                        "provider",
                        "models",
                        "provisional_split",
                        "quality_reasons",
                    )
                }
            )
    coverage["sample_metadata"] = sample
    return {
        "documents": documents,
        "coverage": coverage,
        "x_ids": sorted({document["x_status_id"] for document in documents if document["x_status_id"]}),
        "manifest": {
            "schema_version": 1,
            "normalized_at": now.isoformat(),
            "raw_files": files,
            "input_manifest_sha256": _digest(_json_bytes(files)),
            "split_seed": split_seed,
            "near_duplicate_threshold": near_duplicate_threshold,
            "near_duplicate_algorithm": "Unicode NFKC/casefold word-5-shingle Jaccard; 128-bit BLAKE2 shingle hashes; >=20 words",
            "grouping_policy": "Transitive URL/status-ID/content/near-copy/source/event/family/reference components before provisional hash splitting; rows retained, not supervised",
            "availability_policy": "first_observed_at and available_at use current normalization time; earlier collector times remain explicitly unverified",
            "redistribution_policy": "Raw source text stays in retained files; no text redistribution approval inferred from metadata, API access or public URLs",
            "split_policy": "80/10/10 component hash assignment in this frozen corpus; not chronological or guaranteed balanced; manual event/family review required",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--near-duplicate-threshold", type=float, default=NEAR_DUPLICATE_THRESHOLD)
    parser.add_argument(
        "--export-x-ids", action="store_true", help="Also write identifiers only to x-ids.txt; never export full posts"
    )
    args = parser.parse_args()
    if not args.input_dir.is_dir() or args.output_dir.exists():
        raise ValueError("Input directory required and output directory must be new")
    files = sorted(args.input_dir.rglob("*.json"))
    if not files:
        raise ValueError("Input directory contains no JSON responses")
    output = build_corpus(
        [(str(path.relative_to(args.input_dir)), path.read_bytes()) for path in files],
        split_seed=args.split_seed,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {
        "documents.jsonl": b"".join(_json_bytes(document) + b"\n" for document in output["documents"]),
        "coverage.json": _json_bytes(output["coverage"]) + b"\n",
    }
    if args.export_x_ids:
        artifacts["x-ids.txt"] = ("\n".join(output["x_ids"]) + ("\n" if output["x_ids"] else "")).encode()
    output["manifest"]["artifacts"] = {
        name: {"sha256": _digest(raw), "bytes": len(raw)} for name, raw in artifacts.items()
    }
    for name, raw in artifacts.items():
        with (args.output_dir / name).open("xb") as stream:
            stream.write(raw)
    with (args.output_dir / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(output["manifest"], stream, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(
        json.dumps(
            {
                "documents": len(output["documents"]),
                "independent_split_groups": output["coverage"]["independent_split_groups"],
                "supervised_examples": 0,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
