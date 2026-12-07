"""Audit price/evidence vintages and build origin-safe forecasting packets.

Historical publication or effective dates never substitute for verified source availability.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

from competition.gpu_grounding_corpus import canonical_source_url

IDENTITY_FIELDS = (
    "source_id",
    "provider",
    "gpu_model",
    "sku_raw",
    "region",
    "instrument_class",
    "pricing_tier",
    "gpu_count",
    "gpu_memory_gb",
    "statistic",
)
HORIZONS = (1, 3, 7)
FORBIDDEN_PACKET_FIELDS = frozenset(
    ("gold", "gold_label", "label", "labels", "truth", "outcome", "outcomes", "expected_answer", "reviewer_notes", "semantic_review", "extraction_review", "future_price")
)
_BATCH_VERIFIER = ContextVar("gpu_evidence_retained_batch_verifier", default=None)


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _stamp(value) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("timestamp_missing")
    if parsed.tzinfo is None:
        raise ValueError("timestamp_requires_timezone")
    return parsed.astimezone(UTC)


def _optional_stamp(value) -> datetime | None:
    try:
        return _stamp(value)
    except (ValueError, OverflowError):
        return None


def _protected(day: date) -> bool:
    return date(2026, 11, 7) <= day <= date(2026, 11, 13)


def _day_and_stamp(value) -> tuple[date, datetime | None]:
    if isinstance(value, str) and len(value) == 10:
        day, stamp = date.fromisoformat(value), None
    else:
        stamp = _stamp(value)
        day = stamp.date()
    if _protected(day):
        raise ValueError("protected_observation_excluded")
    return day, stamp


def _finite_positive(value) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _identity(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("identity_missing")
    result = {field: value.get(field) for field in IDENTITY_FIELDS}
    for key, item in result.items():
        if key in ("gpu_count", "gpu_memory_gb"):
            if type(item) is not int or item <= 0:
                raise ValueError("identity_incomplete")
        elif (
            not isinstance(item, str) or not item.strip() or not item.isprintable()
            or item.casefold() in ("unknown", "unverified", "unspecified", "n/a", "none")
        ):
            raise ValueError("identity_incomplete")
    for field in ("resources", "contract_terms"):
        if field in value:
            item = value[field]
            if not isinstance(item, dict) or not item:
                raise ValueError("identity_resources_incomplete")
            encoded = json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":"))
            if len(encoded) > 2048 or any(v is None for v in item.values()):
                raise ValueError("identity_resources_incomplete")
            result[field] = json.loads(encoded)
    return result


def contract_id_for(identity: dict) -> str:
    return "gpu-contract-" + canonical_digest(_identity(identity))[:24]


def price_claim_sha256(row: dict) -> str:
    return canonical_digest(
        {
            "identity": row.get("identity"),
            "quote_at": row.get("quote_at"),
            "price": row.get("price", row.get("price_usd_per_gpu_hour")),
            "unit": row.get("unit"),
            "source_url": row.get("source_url"),
            "content_sha256": row.get("content_sha256"),
        }
    )


def evidence_claim_sha256(row: dict) -> str:
    return canonical_digest(
        {
            "document_id": row.get("document_id", row.get("evidence_id")),
            "source_url": row.get("source_url"),
            "content_sha256": row.get("content_sha256"),
            "scope": row.get("scope"),
            "source_kind": row.get("source_kind"),
            "event_type": row.get("event_type"),
            "event_features": row.get("event_features", {}),
            "effective_at": row.get("effective_at"),
            "supporting_quote_spans": row.get("supporting_quote_spans", []),
            "event_family_id": row.get("event_family_id"),
        }
    )


def vintage_claim_sha256(row: dict) -> str:
    vintage = row.get("vintage", {})
    return canonical_digest(
        {
            "source_url": row.get("source_url"),
            "content_sha256": row.get("content_sha256"),
            "captured_at": vintage.get("captured_at"),
            "proof_url": vintage.get("proof_url"),
            "proof_sha256": vintage.get("proof_sha256"),
        }
    )


def _checked_hash(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _raw_path(raw_root: Path, relative) -> Path:
    if not isinstance(relative, str):
        raise ValueError("raw_file_missing")
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("raw_file_outside_root")
    verifier = _BATCH_VERIFIER.get()
    if verifier is not None and raw_root == verifier.requested_root:
        return verifier.source(name)[0]
    path = (raw_root / name).resolve()
    if not path.is_relative_to(raw_root.resolve()):
        raise ValueError("raw_file_outside_root")
    return path


def _file_signature(path: Path) -> tuple[str, int, int, int]:
    info = path.stat()
    return str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _BatchVerifier:
    """Freeze retained input identities for one batch and reject any changed source before return."""

    def __init__(self, raw_root: Path):
        self.requested_root = raw_root
        self.resolved_root = raw_root.resolve()
        self.sources = {}

    def source(self, name: Path) -> tuple[Path, tuple[str, int, int, int]]:
        key = name.as_posix()
        if key not in self.sources:
            path = (self.resolved_root / name).resolve()
            if not path.is_relative_to(self.resolved_root):
                raise ValueError("raw_file_outside_root")
            self.sources[key] = path, _file_signature(path)
        return self.sources[key]

    def validate(self) -> None:
        try:
            if self.requested_root.resolve() != self.resolved_root:
                raise ValueError("retained_root_changed")
            for name, (path, signature) in self.sources.items():
                if (self.requested_root / name).resolve() != path or _file_signature(path) != signature:
                    raise ValueError("retained_source_changed")
        except (OSError, ValueError):
            raise ValueError("retained_inputs_changed_during_batch") from None


@contextmanager
def _verification_batch(raw_root: Path | None):
    if raw_root is None:
        yield
        return
    verifier = _BatchVerifier(raw_root)
    token = _BATCH_VERIFIER.set(verifier)
    try:
        yield
        verifier.validate()
    finally:
        _BATCH_VERIFIER.reset(token)


def _source_signature(raw_root: Path, relative) -> tuple[str, int, int, int]:
    path = _raw_path(raw_root, relative)
    verifier = _BATCH_VERIFIER.get()
    if verifier is not None and raw_root == verifier.requested_root:
        return verifier.source(Path(relative))[1]
    return _file_signature(path)


@lru_cache(maxsize=2048)
def _file_digest(signature: tuple[str, int, int, int]) -> str:
    path = Path(signature[0])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if _file_signature(path) != signature:
        raise ValueError("retained_body_changed_during_read")
    return digest


@lru_cache(maxsize=8192)
def _content_digest(signature: tuple[str, int, int, int], pointer: str) -> str:
    path = Path(signature[0])
    value = json.loads(path.read_bytes())
    for part in pointer.split("/")[1:] if pointer else []:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    content = (
        value.encode()
        if isinstance(value, str)
        else json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    )
    if _file_signature(path) != signature:
        raise ValueError("retained_body_changed_during_read")
    return hashlib.sha256(content).hexdigest()


def _body_reasons(row: dict, raw_root: Path | None) -> list[str]:
    if not _checked_hash(row.get("content_sha256")):
        return ["content_sha256_missing_or_invalid"]
    if raw_root is None:
        return ["retained_body_not_checked"]
    try:
        signature = _source_signature(raw_root, row.get("raw_file"))
        raw_digest = _file_digest(signature)
        if row.get("raw_file_sha256") and raw_digest != row["raw_file_sha256"]:
            return ["raw_file_hash_mismatch"]
        if row.get("content_encoding") == "bytes":
            if row.get("content_pointer", ""):
                return ["binary_content_pointer_must_be_empty"]
            content_digest = raw_digest
        else:
            pointer = row.get("content_pointer")
            if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
                return ["content_pointer_missing_or_invalid"]
            content_digest = _content_digest(signature, pointer)
        return [] if content_digest == row["content_sha256"] else ["source_body_hash_mismatch"]
    except (OSError, ValueError, KeyError, IndexError, TypeError, UnicodeError, RecursionError):
        return ["retained_body_unreadable"]


def _review_reasons(review, claim_hash: str, now: datetime, methods: tuple[str, ...]) -> list[str]:
    if not isinstance(review, dict) or review.get("verified") is not True:
        return ["semantic_review_missing"]
    if review.get("method") not in methods or review.get("claim_sha256") != claim_hash:
        return ["semantic_review_claim_mismatch"]
    reviewed = _optional_stamp(review.get("reviewed_at"))
    return [] if reviewed is not None and reviewed <= now else ["semantic_review_time_invalid"]


def _contains_gold_fields(value) -> bool:
    if isinstance(value, dict):
        return any(key in FORBIDDEN_PACKET_FIELDS or _contains_gold_fields(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_gold_fields(item) for item in value)
    return False


def _event_data(row: dict, raw_root: Path | None) -> tuple[dict, str | None, list[dict], list[str]]:
    reasons = []
    features = row.get("event_features", {})
    if not isinstance(features, dict) or _contains_gold_fields(features):
        features = {}
        reasons.append("event_features_invalid_or_contain_gold")
    else:
        features = json.loads(json.dumps(features, allow_nan=False))
    effective = row.get("effective_at")
    if effective is not None:
        try:
            effective = date.fromisoformat(effective).isoformat() if len(effective) == 10 else _stamp(effective).isoformat()
        except (ValueError, TypeError, OverflowError):
            effective = None
            reasons.append("effective_time_invalid")
    spans = row.get("supporting_quote_spans", [])
    if not isinstance(spans, list) or not spans:
        return features, effective, [], reasons + ["supporting_quote_missing"]
    if raw_root is None or row.get("content_encoding") == "bytes":
        return features, effective, [], reasons + ["supporting_quote_body_not_checked"]
    try:
        source = json.loads(_raw_path(raw_root, row.get("raw_file")).read_bytes())
        pointer = row.get("content_pointer")
        if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
            raise ValueError("invalid pointer")
        for part in pointer.split("/")[1:] if pointer else []:
            part = part.replace("~1", "/").replace("~0", "~")
            source = source[int(part)] if isinstance(source, list) else source[part]
        if not isinstance(source, str):
            raise ValueError("text source required")
        checked = []
        for span in spans:
            if (
                not isinstance(span, dict) or type(span.get("start")) is not int or type(span.get("end")) is not int
                or not 0 <= span["start"] < span["end"] <= len(source)
                or not isinstance(span.get("text"), str) or span["text"] != source[span["start"] : span["end"]]
            ):
                raise ValueError("source span differs")
            checked.append({"start": span["start"], "end": span["end"], "text": span["text"]})
        return features, effective, checked, reasons
    except (OSError, ValueError, KeyError, IndexError, TypeError, UnicodeError, RecursionError):
        return features, effective, [], reasons + ["supporting_quote_span_invalid"]


def _availability(row: dict, now: datetime, raw_root: Path | None) -> tuple[datetime | None, str, list[str]]:
    vintage = row.get("vintage", {})
    if not isinstance(vintage, dict):
        return None, "unverified", ["vintage_invalid"]
    basis = vintage.get("basis", "unverified")
    observed = _optional_stamp(row.get("observed_at", row.get("first_observed_at")))
    if basis == "current_capture":
        if observed is None or observed > now:
            return None, basis, ["observation_clock_missing_or_future"]
        return max(now, observed), basis, []
    if basis != "verified_archive":
        return None, str(basis), ["historical_availability_unverified"]
    reasons = _review_reasons(
        vintage.get("review"), vintage_claim_sha256(row), now, ("human", "independent_review")
    )
    captured = _optional_stamp(vintage.get("captured_at"))
    review = vintage.get("review", {})
    if not isinstance(review, dict) or review.get("historical_access_verified") is not True:
        reasons.append("historical_public_access_not_verified")
    if captured is None or captured > now:
        reasons.append("archive_capture_clock_invalid")
    if vintage.get("content_sha256") != row.get("content_sha256"):
        reasons.append("archive_content_hash_mismatch")
    try:
        canonical_source_url(vintage.get("proof_url"))
    except (ValueError, TypeError):
        reasons.append("archive_proof_url_invalid")
    if raw_root is None or not _checked_hash(vintage.get("proof_sha256")):
        reasons.append("archive_proof_not_retained")
    else:
        try:
            proof = _raw_path(raw_root, vintage.get("proof_raw_file")).read_bytes()
            if hashlib.sha256(proof).hexdigest() != vintage["proof_sha256"]:
                reasons.append("archive_proof_hash_mismatch")
        except (OSError, ValueError):
            reasons.append("archive_proof_not_retained")
    return captured if not reasons else None, basis, reasons


def normalize_price(row: dict, *, now: str | datetime, raw_root: Path | None = None) -> dict:
    """Retain descriptive prices, marking feature/label eligibility only after source and vintage checks."""
    if not isinstance(row, dict):
        raise ValueError("price_record_requires_object")
    day, quote_at = _day_and_stamp(row.get("quote_at", row.get("quote_date")))
    audit_at = _stamp(now)
    reasons = []
    try:
        identity = _identity(row.get("identity"))
        contract_id = contract_id_for(identity)
    except ValueError:
        identity, contract_id = row.get("identity", {}), None
        reasons.append("identity_incomplete")
    if row.get("contract_id") not in (None, contract_id):
        reasons.append("contract_id_identity_mismatch")
    price = _finite_positive(row.get("price", row.get("price_usd_per_gpu_hour")))
    if price is None:
        reasons.append("price_not_positive_finite")
    if row.get("unit") != "USD/GPU-hour":
        reasons.append("unit_not_usd_per_gpu_hour")
    if quote_at is None:
        reasons.append("quote_time_date_only")
    elif quote_at > audit_at:
        reasons.append("quote_clock_in_future")
    observed = _optional_stamp(row.get("observed_at"))
    if observed is None or observed > audit_at or (quote_at is not None and observed < quote_at):
        reasons.append("observation_clock_inconsistent")
    try:
        source_url = canonical_source_url(row.get("source_url"))
    except (ValueError, TypeError):
        source_url = None
        reasons.append("source_url_invalid")
    reasons.extend(_body_reasons(row, raw_root))
    reasons.extend(
        _review_reasons(
            row.get("extraction_review"),
            price_claim_sha256(row),
            audit_at,
            ("human", "independent_review", "structured_api_parser"),
        )
    )
    available, basis, availability_reasons = _availability(row, audit_at, raw_root)
    reasons.extend(availability_reasons)
    if available is not None and quote_at is not None and available < quote_at:
        reasons.append("availability_before_quote")
    identity_digest = canonical_digest(identity)
    observation_id = row.get("observation_id") or "gpu-price-" + canonical_digest(
        [identity_digest, row.get("quote_at", row.get("quote_date")), row.get("content_sha256"), price]
    )[:24]
    rights = row.get("rights", {})
    label_reasons = list(reasons)
    if available is not None and available.date() != day:
        label_reasons.append("quote_day_first_vintage_not_established")
    return {
        "schema_version": 1,
        "observation_id": observation_id,
        "contract_id": contract_id,
        "descriptive_group_id": "gpu-descriptive-" + identity_digest[:24],
        "identity": identity,
        "quote_date": day.isoformat(),
        "quote_at": quote_at.isoformat() if quote_at is not None else None,
        "observed_at": observed.isoformat() if observed is not None else None,
        "available_at": available.isoformat() if available is not None else None,
        "normalized_at": audit_at.isoformat(),
        "price_usd_per_gpu_hour": price,
        "unit": row.get("unit"),
        "source_url": source_url,
        "content_sha256": row.get("content_sha256"),
        "raw_file": row.get("raw_file"),
        "vintage_basis": basis,
        "historical_reconstruction": basis == "verified_archive",
        "eligible_as_feature": not reasons,
        "eligible_as_label": not label_reasons,
        "training_allowed": isinstance(rights, dict) and rights.get("model_training") is True,
        "public_redistribution_approved": isinstance(rights, dict) and rights.get("public_redistribution") is True,
        "quality_reasons": sorted(set(reasons)),
        "label_quality_reasons": sorted(set(label_reasons)),
    }


def normalize_evidence(row: dict, *, now: str | datetime, raw_root: Path | None = None) -> dict:
    """Qualify explicit semantic scopes and source vintages without treating corpus hints as gold metadata."""
    if not isinstance(row, dict):
        raise ValueError("evidence_record_requires_object")
    audit_at = _stamp(now)
    reasons = _body_reasons(row, raw_root)
    features, effective, spans, event_reasons = _event_data(row, raw_root)
    reasons.extend(event_reasons)
    reasons.extend(
        _review_reasons(
            row.get("semantic_review"), evidence_claim_sha256(row), audit_at, ("human", "independent_review")
        )
    )
    scope = row.get("scope")
    if not isinstance(scope, dict):
        scope = {}
        reasons.append("semantic_scope_missing")
    elif (
        not set(scope) <= {"contract_ids", "providers", "gpu_models", "market_wide"}
        or _contains_gold_fields(scope)
        or
        any(not isinstance(scope.get(key, []), list) for key in ("contract_ids", "providers", "gpu_models"))
        or any(
            not isinstance(value, str) or not value
            for key in ("contract_ids", "providers", "gpu_models")
            for value in scope.get(key, [])
        )
        or type(scope.get("market_wide", False)) is not bool
    ):
        reasons.append("semantic_scope_invalid")
    elif not (scope.get("market_wide") or any(scope.get(key) for key in ("contract_ids", "providers", "gpu_models"))):
        reasons.append("semantic_scope_empty")
    if row.get("event_type") == "price_observation" and not scope.get("contract_ids"):
        reasons.append("price_claim_requires_exact_contract_scope")
    if not isinstance(row.get("event_type"), str) or not row["event_type"].strip():
        reasons.append("event_type_missing")
    available, basis, availability_reasons = _availability(row, audit_at, raw_root)
    reasons.extend(availability_reasons)
    published = _optional_stamp(row.get("published_at"))
    if published is not None and (published > audit_at or (available is not None and published > available)):
        reasons.append("publication_clock_inconsistent")
    try:
        source_url = canonical_source_url(row.get("source_url"))
    except (ValueError, TypeError):
        source_url = None
        reasons.append("source_url_invalid")
    source_kind = row.get("source_kind") or ("x" if row.get("x_status_id") else "news")
    if source_kind not in ("x", "news"):
        reasons.append("source_kind_not_forecast_evidence")
    if row.get("record_kind", "document_candidate") != "document_candidate":
        reasons.append("collector_record_not_document")
    document_id = row.get("document_id", row.get("evidence_id")) or "gpu-evidence-" + canonical_digest(
        [source_url, row.get("content_sha256")]
    )[:24]
    rights = row.get("rights", {})
    return {
        "schema_version": 1,
        "document_id": document_id,
        "evidence_id": document_id,
        "source_url": source_url,
        "content_sha256": row.get("content_sha256"),
        "raw_file": row.get("raw_file"),
        "published_at": published.isoformat() if published is not None else None,
        "reported_publication_date": row.get("publication_date"),
        "observed_at": row.get("observed_at", row.get("first_observed_at")),
        "available_at": available.isoformat() if available is not None else None,
        "normalized_at": audit_at.isoformat(),
        "source_kind": source_kind,
        "scope": scope,
        "provider_hint": row.get("provider"),
        "gpu_model_hints": row.get("models", []),
        "event_type": row.get("event_type"),
        "event_features": features,
        "effective_at": effective,
        "supporting_quote_spans": spans,
        "event_family_id": row.get("event_family_id") or row.get("event_id") or row.get("duplicate_cluster_id") or document_id,
        "duplicate_cluster_id": row.get("duplicate_cluster_id") or document_id,
        "vintage_basis": basis,
        "historical_reconstruction": basis == "verified_archive",
        "eligible_as_feature": not reasons,
        "training_allowed": isinstance(rights, dict) and rights.get("model_training") is True,
        "public_redistribution_approved": isinstance(rights, dict) and rights.get("public_redistribution") is True,
        "engagement_features_exported": False,
        "quality_reasons": sorted(set(reasons)),
    }


def _matches_scope(evidence: dict, price: dict) -> bool:
    scope = evidence["scope"]
    if evidence["event_type"] == "price_observation":
        return price["contract_id"] in scope.get("contract_ids", [])
    if scope.get("contract_ids") and price["contract_id"] not in scope["contract_ids"]:
        return False
    if scope.get("providers") and price["identity"]["provider"] not in scope["providers"]:
        return False
    if scope.get("gpu_models") and price["identity"]["gpu_model"] not in scope["gpu_models"]:
        return False
    return bool(scope.get("market_wide") or any(scope.get(key) for key in ("contract_ids", "providers", "gpu_models")))


def validate_origin_packet(packet: dict) -> None:
    """Reject future rows, invalid prices, duplicate days, protected dates and unbound packet hashes."""
    if not isinstance(packet, dict):
        raise ValueError("packet_requires_object")
    if _contains_gold_fields(packet):
        raise ValueError("packet_contains_gold_or_review_fields")
    origin = date.fromisoformat(packet["origin_date"])
    cutoff = _stamp(packet["cutoff_at"])
    if _protected(origin) or cutoff.date() != origin:
        raise ValueError("packet_origin_invalid_or_protected")
    if packet.get("contract_id") != contract_id_for(packet["identity"]):
        raise ValueError("packet_contract_identity_mismatch")
    history = packet.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("packet_price_history_missing")
    days = set()
    for row in history:
        if any(key in row for key in FORBIDDEN_PACKET_FIELDS):
            raise ValueError("packet_contains_gold_or_review_fields")
        quote = _stamp(row["quote_at"])
        if _protected(quote.date()) or quote.date().isoformat() in days:
            raise ValueError("packet_history_day_invalid_or_duplicate")
        days.add(quote.date().isoformat())
        keys = ("quote_at", "available_at") if row.get("vintage_basis") == "verified_archive" else ("quote_at", "observed_at", "available_at")
        if any(_stamp(row[key]) > cutoff for key in keys):
            raise ValueError("packet_history_after_cutoff")
        if _finite_positive(row.get("price_usd_per_gpu_hour")) is None or not _checked_hash(row.get("content_sha256")):
            raise ValueError("packet_history_value_or_hash_invalid")
    ids = set()
    for row in packet.get("evidence", []):
        if any(key in row for key in FORBIDDEN_PACKET_FIELDS):
            raise ValueError("packet_contains_gold_or_review_fields")
        if _stamp(row["available_at"]) > cutoff or not _checked_hash(row.get("content_sha256")):
            raise ValueError("packet_evidence_after_cutoff_or_hash_invalid")
        if row["evidence_id"] in ids:
            raise ValueError("packet_duplicate_evidence")
        ids.add(row["evidence_id"])
    expected = canonical_digest({key: value for key, value in packet.items() if key != "packet_sha256"})
    if packet.get("packet_sha256") != expected:
        raise ValueError("packet_hash_mismatch")


def _origin(row: dict) -> dict:
    day, _ = _day_and_stamp(row["origin_date"])
    cutoff = _stamp(row.get("cutoff_at", datetime.combine(day, time(19), UTC)))
    if cutoff.date() != day or row.get("split", "prospective") not in ("train", "dev", "test", "prospective"):
        raise ValueError("origin_cutoff_or_split_invalid")
    return {"origin_date": day.isoformat(), "cutoff_at": cutoff.isoformat(), "split": row.get("split", "prospective")}


def _price_export(row: dict) -> dict:
    return {
        key: row[key]
        for key in (
            "observation_id", "quote_at", "observed_at", "available_at", "price_usd_per_gpu_hour",
            "content_sha256", "source_url", "vintage_basis", "training_allowed",
        )
    }


def _evidence_export(row: dict) -> dict:
    return {
        key: row[key]
        for key in (
            "evidence_id", "document_id", "source_url", "content_sha256", "available_at", "published_at", "observed_at",
            "scope", "source_kind", "vintage_basis", "event_family_id", "training_allowed",
            "event_type", "event_features", "effective_at", "supporting_quote_spans",
        )
    }


def build_origin_packets(
    prices: list[dict],
    evidence: list[dict],
    origins: list[dict],
    *,
    as_of: str | datetime,
    history_days: int = 42,
    evidence_days: int = 42,
    min_history_days: int = 1,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict:
    """Build feature-only packets and separate matured labels, quarantining repeated event families across data splits."""
    bound = _stamp(as_of)
    if not 1 <= min_history_days <= history_days or evidence_days < 1 or not horizons or any(h not in HORIZONS for h in horizons):
        raise ValueError("invalid_history_or_horizon_policy")
    origin_rows = [_origin(row) for row in origins]
    if len({row["origin_date"] for row in origin_rows}) != len(origin_rows):
        raise ValueError("duplicate_forecast_origin")
    by_contract = defaultdict(list)
    for price in prices:
        if price.get("contract_id") and price.get("price_usd_per_gpu_hour") is not None:
            by_contract[price["contract_id"]].append(price)
    plans, gaps = [], []
    for origin in origin_rows:
        cutoff = _stamp(origin["cutoff_at"])
        if cutoff > bound:
            gaps.append({**origin, "reason": "origin_after_as_of"})
            continue
        lower = cutoff.date() - timedelta(days=history_days - 1)
        for contract_id, series in sorted(by_contract.items()):
            daily = {}
            for price in sorted(series, key=lambda row: (row.get("available_at") or "", row["observation_id"])):
                if not price["eligible_as_feature"] or not lower <= date.fromisoformat(price["quote_date"]) <= cutoff.date():
                    continue
                clocks = ("quote_at", "available_at") if price["vintage_basis"] == "verified_archive" else ("quote_at", "observed_at", "available_at")
                if max(_stamp(price[key]) for key in clocks) > cutoff:
                    continue
                daily.setdefault(price["quote_date"], price)
            if len(daily) < min_history_days:
                gaps.append({**origin, "contract_id": contract_id, "reason": "qualified_price_history_insufficient", "qualified_days": len(daily)})
                continue
            history = [daily[key] for key in sorted(daily)]
            matching = []
            for item in evidence:
                if not item["eligible_as_feature"] or not _matches_scope(item, history[-1]):
                    continue
                available = _stamp(item["available_at"])
                if cutoff - timedelta(days=evidence_days) <= available <= cutoff:
                    matching.append(item)
            plans.append({"origin": origin, "contract_id": contract_id, "history": history, "evidence": matching, "series": series})
    family_splits = defaultdict(set)
    for plan in plans:
        if plan["origin"]["split"] != "prospective":
            for item in plan["evidence"]:
                family_splits[item["event_family_id"]].add(plan["origin"]["split"])
    excluded = {family for family, splits in family_splits.items() if len(splits) > 1}
    packets, cases = [], []
    for plan in plans:
        origin, contract_id, history = plan["origin"], plan["contract_id"], plan["history"]
        accepted, duplicates = [], set()
        for item in sorted(plan["evidence"], key=lambda row: (row["available_at"], row["document_id"])):
            if item["event_family_id"] in excluded and origin["split"] != "prospective":
                continue
            if item["duplicate_cluster_id"] not in duplicates:
                accepted.append(item)
                duplicates.add(item["duplicate_cluster_id"])
        packet = {
            "schema_version": 1,
            "origin_date": origin["origin_date"],
            "cutoff_at": origin["cutoff_at"],
            "split": origin["split"],
            "contract_id": contract_id,
            "identity": history[-1]["identity"],
            "history": [_price_export(row) for row in history],
            "evidence": [_evidence_export(row) for row in accepted],
        }
        packet["packet_sha256"] = canonical_digest(packet)
        validate_origin_packet(packet)
        packets.append(packet)
        if not accepted:
            gaps.append({**origin, "contract_id": contract_id, "reason": "qualified_evidence_missing"})
        for horizon in horizons:
            target = date.fromisoformat(origin["origin_date"]) + timedelta(days=horizon)
            maturity = datetime.combine(target + timedelta(days=1), time.min, UTC)
            reason, truth = None, None
            if _protected(target):
                reason = "protected_target_excluded"
            elif bound < maturity:
                reason = "future_truth_not_mature"
            else:
                candidates = [
                    row for row in plan["series"]
                    if row["quote_date"] == target.isoformat() and row["eligible_as_label"]
                    and _stamp(row["available_at"]) <= bound
                ]
                if candidates:
                    chosen = min(candidates, key=lambda row: (row["available_at"], row["observation_id"]))
                    truth = _price_export(chosen)
                else:
                    reason = "qualified_target_truth_missing"
            rights = all(row["training_allowed"] for row in history + accepted) and bool(truth and truth["training_allowed"])
            cases.append({
                "origin_date": origin["origin_date"], "cutoff_at": origin["cutoff_at"], "split": origin["split"],
                "contract_id": contract_id, "packet_sha256": packet["packet_sha256"], "horizon_days": horizon,
                "target_date": target.isoformat(), "maturity_at": maturity.isoformat(), "truth": truth,
                "label_status": reason or "matured_verified_truth", "social_evidence_present": bool(accepted),
                "eligible_training": reason is None and bool(accepted) and rights,
                "training_exclusion": reason or ("qualified_evidence_missing" if not accepted else "training_rights_not_approved" if not rights else None),
            })
    return {
        "packets": packets, "forecast_cases": cases, "gaps": gaps,
        "summary": {
            "origin_packets": len(packets), "price_only_packets": sum(not row["evidence"] for row in packets),
            "social_packets": sum(bool(row["evidence"]) for row in packets), "forecast_cases": len(cases),
            "eligible_social_training_cases": sum(row["eligible_training"] for row in cases),
            "quarantined_cross_split_event_families": sorted(excluded),
            "gap_reasons": dict(Counter(row["reason"] for row in gaps)),
            "label_statuses": dict(Counter(row["label_status"] for row in cases)),
        },
    }


def build_coverage(
    prices: list[dict], evidence: list[dict], origins: list[dict], *, as_of: str | datetime,
    audit_at: str | datetime | None = None, raw_root: Path | None = None, **packet_policy,
) -> dict:
    """Normalize candidates and report descriptive history independently of vintage-qualified overlap."""
    with _verification_batch(raw_root):
        return _build_coverage(
            prices, evidence, origins, as_of=as_of, audit_at=audit_at, raw_root=raw_root, **packet_policy
        )


def _build_coverage(
    prices: list[dict], evidence: list[dict], origins: list[dict], *, as_of: str | datetime,
    audit_at: str | datetime | None = None, raw_root: Path | None = None, **packet_policy,
) -> dict:
    now = _stamp(audit_at) if audit_at is not None else datetime.now(UTC)
    normalized_prices, normalized_evidence, errors = [], [], Counter()
    for row in prices:
        try:
            normalized_prices.append(normalize_price(row, now=now, raw_root=raw_root))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            errors[str(error)] += 1
    for row in evidence:
        try:
            normalized_evidence.append(normalize_evidence(row, now=now, raw_root=raw_root))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            errors[str(error)] += 1
    descriptive = defaultdict(list)
    for row in normalized_prices:
        if row["price_usd_per_gpu_hour"] is not None:
            descriptive[row["contract_id"] or row["descriptive_group_id"]].append(row)
    contracts = []
    for group_id, rows in sorted(descriptive.items()):
        dates = sorted({row["quote_date"] for row in rows})
        start, end = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
        missing = [
            (start + timedelta(days=offset)).isoformat()
            for offset in range((end - start).days + 1)
            if (start + timedelta(days=offset)).isoformat() not in dates
            and not _protected(start + timedelta(days=offset))
        ]
        contracts.append({
            "coverage_group_id": group_id,
            "contract_id": rows[0]["contract_id"], "descriptive_group_id": rows[0]["descriptive_group_id"],
            "identity_complete": rows[0]["contract_id"] is not None,
            "identity": rows[0]["identity"], "observations": len(rows),
            "descriptive_quote_days": len(dates), "first_quote_date": dates[0], "last_quote_date": dates[-1],
            "missing_calendar_days": len(missing), "missing_date_sample": missing[:30],
            "distinct_prices": len({row["price_usd_per_gpu_hour"] for row in rows}),
            "qualified_feature_observations": sum(row["eligible_as_feature"] for row in rows),
            "qualified_label_observations": sum(row["eligible_as_label"] for row in rows),
        })
    joined = build_origin_packets(normalized_prices, normalized_evidence, origins, as_of=as_of, **packet_policy)
    return {
        "normalized_prices": normalized_prices, "normalized_evidence": normalized_evidence, "contracts": contracts,
        **joined,
        "summary": {
            "audit_at": now.isoformat(), "as_of": _stamp(as_of).isoformat(), "input_price_records": len(prices),
            "input_evidence_records": len(evidence), "normalized_price_records": len(normalized_prices),
            "normalized_evidence_records": len(normalized_evidence), "normalization_errors": dict(errors),
            "descriptive_contracts": len(contracts), "qualified_price_records": sum(row["eligible_as_feature"] for row in normalized_prices),
            "qualified_evidence_records": sum(row["eligible_as_feature"] for row in normalized_evidence),
            "price_quality_reasons": dict(Counter(reason for row in normalized_prices for reason in row["quality_reasons"])),
            "evidence_quality_reasons": dict(Counter(reason for row in normalized_evidence for reason in row["quality_reasons"])),
            "retained_body_digest_cache": _file_digest.cache_info()._asdict(),
            "retained_content_digest_cache": _content_digest.cache_info()._asdict(),
            **joined["summary"],
            "interpretation": "Descriptive historical observations and candidate documents do not establish verified as-of forecasting evidence",
        },
    }


def _load_records(path: Path, key: str) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        values = payload.get(key) if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise ValueError("input_requires_record_array")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--origins", type=Path, required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-days", type=int, default=42)
    parser.add_argument("--min-history-days", type=int, default=1)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("output_directory_must_be_new")
    output = build_coverage(
        _load_records(args.prices, "prices"), _load_records(args.evidence, "evidence"),
        _load_records(args.origins, "origins"), as_of=args.as_of, raw_root=args.raw_root,
        history_days=args.history_days, min_history_days=args.min_history_days,
    )
    args.output_dir.mkdir(parents=True)
    for key in ("normalized_prices", "normalized_evidence", "contracts", "packets", "forecast_cases", "gaps"):
        with (args.output_dir / (key + ".jsonl")).open("x") as stream:
            for row in output[key]:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (args.output_dir / "coverage.json").write_text(json.dumps(output["summary"], indent=2, allow_nan=False) + "\n")
    print(json.dumps(output["summary"], sort_keys=True, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
