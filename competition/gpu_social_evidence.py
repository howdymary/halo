"""Qualify timestamped GPU evidence and queue sourced forecast drafts without publishing."""

import hashlib
import json
import math
import re
from datetime import UTC, date, datetime, timedelta
from types import MappingProxyType
from urllib.parse import urlsplit, urlunsplit

IDENTITY_FIELDS = ("provider", "sku", "region", "contract")
EVENT_PHASES = MappingProxyType(
    {
        "price_announcement": "announced",
        "capacity_plan": "announced",
        "hardware_announcement": "announced",
        "operational_capacity": "operational",
        "price_observation": "observed",
    }
)
PRICE_UNIT = "USD per GPU-hour"


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("missing_timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp_requires_timezone")
    try:
        return parsed.astimezone(UTC)
    except OverflowError as error:
        raise ValueError("timestamp_outside_utc_range") from error


def _label(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 160 or not value.isprintable():
        raise ValueError("invalid_identity_label")
    return value


def _identity(value: dict) -> dict:
    if not isinstance(value, dict) or any(key not in value for key in IDENTITY_FIELDS):
        raise ValueError("incomplete_target_identity")
    result = {key: _label(value[key]) for key in IDENTITY_FIELDS[:-1]}
    contract = value["contract"]
    if not isinstance(contract, dict) or not contract:
        raise ValueError("contract_requires_explicit_fields")
    encoded = json.dumps(contract, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if len(encoded) > 1024:
        raise ValueError("contract_too_large")
    result["contract"] = json.loads(encoded)
    return result


def _source_url(value: str) -> str:
    if not isinstance(value, str) or not value.isprintable() or any(char.isspace() for char in value):
        raise ValueError("invalid_source_url")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("source_requires_public_https_url")
    return urlunsplit((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), parsed.query, ""))


def _alias(record: dict, name: str, legacy: str):
    if name in record and legacy in record and record[name] != record[legacy]:
        raise ValueError(f"conflicting_{name}")
    return record.get(name, record.get(legacy))


def _positive_rate(value) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("rate_requires_positive_finite_number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("rate_requires_positive_finite_number") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError("rate_requires_positive_finite_number")
    return number


def _quoted_rate(price: float, quote: str) -> bool:
    number = format(price, ".15g")
    amount = re.escape(number) + (r"(?:\.0+)?" if "." not in number else "")
    unit = r"(?:per\s+GPU[- ]?hour|/\s*GPU\s*[/ -]?\s*(?:hr|hour))"
    return bool(re.search(r"(?:USD\s*|\$\s*)" + amount + r"\s*" + unit, quote, re.IGNORECASE))


def extraction_claim_sha256(record: dict) -> str:
    """Bind a semantic review to the exact source excerpt and extracted claim; does not verify that claim."""
    claim = {
        "event_id": _label(_alias(record, "event_id", "id")),
        "source_url": _source_url(_alias(record, "source_url", "url")),
        "content_sha256": record.get("content_sha256"),
        "evidence_span": record.get("evidence_span"),
        **_identity(record),
        "event_type": _alias(record, "event_type", "kind"),
        "announced_vs_operational": record.get("announced_vs_operational"),
        "effective_date": record.get("effective_date"),
        "price": record.get("price"),
        "unit": record.get("unit"),
    }
    raw = json.dumps(claim, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _semantic_review(record: dict, retrieved: datetime, bound: datetime) -> dict:
    review = record.get("extraction_review")
    if (
        not isinstance(review, dict)
        or review.get("verified") is not True
        or review.get("method") not in ("human", "independent_semantic_review")
    ):
        raise ValueError("semantic_extraction_review_required")
    if review.get("claim_sha256") != extraction_claim_sha256(record):
        raise ValueError("semantic_review_claim_mismatch")
    reviewed = _utc(review.get("reviewed_at"))
    if reviewed < retrieved or reviewed > bound:
        raise ValueError("semantic_review_not_available_at_forecast")
    return {
        "verified": True,
        "method": review["method"],
        "claim_sha256": review["claim_sha256"],
        "reviewed_at": reviewed.isoformat(),
    }


def _qualify(record: dict, bound: datetime, target: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("invalid_record")
    event_id = _label(_alias(record, "event_id", "id"))
    source_url = _source_url(_alias(record, "source_url", "url"))
    if record.get("publication_verified") is not True:
        raise ValueError("unverified_publication_timestamp")
    published = _utc(_alias(record, "publication_timestamp", "published_at"))
    observed, retrieved = (_utc(record.get(key)) for key in ("first_observed_at", "retrieved_at"))
    if published > observed or observed > retrieved:
        raise ValueError("inconsistent_source_chronology")
    if max(published, observed, retrieved) > bound:
        raise ValueError("evidence_not_available_at_forecast")
    text, quote = record.get("source_text"), record.get("evidence_span")
    if not isinstance(text, str) or not isinstance(quote, str) or not quote.strip() or quote not in text:
        raise ValueError("missing_exact_evidence_span")
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if record.get("content_sha256") != source_hash:
        raise ValueError("source_content_hash_mismatch")
    identity = _identity(record)
    if identity != target:
        raise ValueError("target_identity_mismatch")
    if any(identity[field].casefold() not in quote.casefold() for field in IDENTITY_FIELDS[:-1]):
        raise ValueError("evidence_span_does_not_name_target_identity")
    event_type = _alias(record, "event_type", "kind")
    if event_type not in EVENT_PHASES:
        raise ValueError("unclassified_event")
    if record.get("announced_vs_operational") != EVENT_PHASES[event_type]:
        raise ValueError("event_phase_mismatch")
    effective = record.get("effective_date")
    if effective is not None:
        effective = date.fromisoformat(effective).isoformat()
    if event_type in ("operational_capacity", "price_observation") and (
        effective is None or date.fromisoformat(effective) > bound.date()
    ):
        raise ValueError("observation_requires_effective_date_before_forecast")
    price = record.get("price")
    if event_type == "price_observation":
        price = _positive_rate(price)
        if record.get("unit") != PRICE_UNIT or not _quoted_rate(price, quote):
            raise ValueError("price_observation_requires_quoted_gpu_hour_rate")
        kind = identity["contract"].get("kind")
        if not isinstance(kind, str) or kind.casefold() not in quote.casefold():
            raise ValueError("evidence_span_does_not_name_contract_kind")
    review = (
        _semantic_review(record, retrieved, bound)
        if event_type in ("price_observation", "operational_capacity")
        else None
    )
    classification = (
        "advertised_price_observation"
        if event_type == "price_observation"
        else "reported_operational_capacity"
        if event_type == "operational_capacity"
        else "announcement_only"
    )
    return {
        "event_id": event_id,
        "source_url": source_url,
        "content_sha256": source_hash,
        "content_hash_basis": "UTF-8 source_text",
        "publication_timestamp": published.isoformat(),
        "first_observed_at": observed.isoformat(),
        "retrieved_at": retrieved.isoformat(),
        "available_at": review["reviewed_at"] if review else retrieved.isoformat(),
        **identity,
        "event_type": event_type,
        "announced_vs_operational": record["announced_vs_operational"],
        "effective_date": effective,
        "evidence_span": quote,
        "source_excerpt_is_untrusted_data": True,
        "classification": classification,
        "price": price if event_type == "price_observation" else None,
        "unit": PRICE_UNIT if event_type == "price_observation" else None,
        "is_price_observation": event_type == "price_observation",
        "extraction_review": review,
        "eligible_for_quantitative_features": event_type == "price_observation" and review is not None,
        "independently_verified_realized_capacity": False,
    }


def _component(parents: dict, key: tuple[str, str]) -> tuple[str, str]:
    parents.setdefault(key, key)
    while parents[key] != key:
        parents[key] = parents[parents[key]]
        key = parents[key]
    return key


def select_evidence(records: list[dict], forecast_at: str, target: dict) -> dict:
    """Select exact-identity source vintages available at cutoff, auditing exclusions and deduplication.

    A content hash covers the supplied UTF-8 source text. Metadata-only discovery rows remain unqualified.
    Event IDs must already identify duplicate events; this function does not infer cross-source event identity.
    """
    bound, identity = _utc(forecast_at), _identity(target)
    qualified, rejected = [], []
    for index, record in enumerate(records):
        try:
            qualified.append(_qualify(record, bound, identity))
        except (ValueError, TypeError, RecursionError) as error:
            event_id = record.get("event_id", record.get("id")) if isinstance(record, dict) else None
            rejected.append({"input_index": index, "event_id": event_id, "reason": str(error)})
    parents = {}
    for record in qualified:
        event = _component(parents, ("event", record["event_id"]))
        source = _component(parents, ("source", record["source_url"]))
        parents[event] = source
    selected, components = [], set()
    for record in sorted(
        qualified,
        key=lambda row: (row["available_at"], row["first_observed_at"], row["source_url"], row["event_id"]),
    ):
        component = _component(parents, ("event", record["event_id"]))
        if component in components:
            rejected.append({"event_id": record["event_id"], "reason": "duplicate_event_or_source"})
            continue
        components.add(component)
        selected.append(record)
    return {"forecast_at": bound.isoformat(), "target": identity, "selected": selected, "rejected": rejected}


def draft_forecast_post(forecast: dict, selection: dict) -> dict:
    """Render a queued draft from measured forecast quantiles; performs no network or publication action."""
    identity = _identity(forecast["target"])
    cutoff, issued = _utc(forecast["information_cutoff"]), _utc(forecast["issued_at"])
    origin = date.fromisoformat(forecast["origin_date"])
    if issued < cutoff or cutoff.date() != origin or forecast.get("unit") != PRICE_UNIT:
        raise ValueError("forecast_time_or_unit_mismatch")
    if selection["target"] != identity or _utc(selection["forecast_at"]) != cutoff:
        raise ValueError("evidence_selection_mismatch")
    forecast_id = _label(forecast["forecast_id"])
    lines = [
        f"GPU rental-rate forecast | issued {issued.isoformat()}",
        f"{identity['provider']} | {identity['sku']} | {identity['region']}",
        "Contract: " + json.dumps(identity["contract"], sort_keys=True, ensure_ascii=False),
        "Model quantiles q10 / q50 / q90, in USD per GPU-hour:",
    ]
    horizons = set()
    for row in sorted(forecast["rows"], key=lambda value: value["horizon_days"]):
        horizon = row["horizon_days"]
        values = [row[key] for key in ("q10", "q50", "q90")]
        if isinstance(horizon, bool) or horizon not in (1, 3, 7) or horizon in horizons:
            raise ValueError("invalid_or_duplicate_horizon")
        if row["target_date"] != (origin + timedelta(days=horizon)).isoformat():
            raise ValueError("forecast_target_date_mismatch")
        for value in values:
            _positive_rate(value)
        if values != sorted(values):
            raise ValueError("crossed_forecast_quantiles")
        horizons.add(horizon)
        lines.append(f"{horizon}-day ({row['target_date']}): " + " / ".join(format(value, ".6g") for value in values))
    if not horizons:
        raise ValueError("forecast_requires_quantiles")
    citations = []
    for record in selection["selected"]:
        if _identity(record) != identity or _utc(record["available_at"]) > cutoff:
            raise ValueError("selected_evidence_mismatch")
        if record["classification"] not in (
            "announcement_only",
            "advertised_price_observation",
            "reported_operational_capacity",
        ):
            raise ValueError("unknown_evidence_classification")
        url = _source_url(record["source_url"])
        citations.append(
            {"event_id": _label(record["event_id"]), "url": url, "content_sha256": record["content_sha256"]}
        )
        lines.append(f"Context ({record['classification']}): {url}")
    if not citations:
        lines.append("No qualified supplementary source evidence.")
    lines.extend(
        (
            f"Information cutoff: {cutoff.isoformat()}.",
            "Advertised rates; not executed transactions or guaranteed rentable capacity.",
            "Quantiles express model uncertainty; coverage is not guaranteed.",
            "Announcements do not establish delivered capacity or a causal price effect.",
        )
    )
    return {
        "status": "queued_draft",
        "publication_requested": False,
        "forecast_id": forecast_id,
        "information_cutoff": cutoff.isoformat(),
        "issued_at": issued.isoformat(),
        "text": "\n".join(lines),
        "citations": citations,
    }
