"""Run private GPU social-study collection, reference forecasts, and source intake."""

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from competition.gpu_evidence_coverage import build_origin_packets, canonical_digest, contract_id_for
from competition.gpu_social_collection import collect_public_snapshot, ingest_external_batch, permission_contract
from competition.gpu_social_numerical import DEFAULT_CONFIG, resolve_numerical_config
from competition.gpu_social_prospective import freeze_study, issue_forecasts, load_study, score_study, settle_forecasts

STUDY_ID = "halo-social-forecast-v1"
NEWS_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"


def _clock() -> datetime:
    return datetime.now(UTC)


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _save_once(path: Path, value) -> None:
    raw = _encode(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Immutable study record already differs")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _config(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if value.get("study_id") != STUDY_ID or value.get("schema_version") != 1:
        raise ValueError("Independent social-study configuration required")
    return value


def _stamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Timestamp requires a string")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timezone required")
    return stamp.astimezone(UTC)


def permission_review(root: Path, config: dict) -> dict:
    review = dict(config["permission_review"])
    study_root = root / STUDY_ID
    name = Path(review["initial_permission_raw_file"])
    path = (study_root / name).resolve()
    if name.is_absolute() or ".." in name.parts or not path.is_relative_to(study_root.resolve()):
        raise ValueError("Reviewed permission proof is outside the study namespace")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != review["initial_permission_body_sha256"]:
        raise ValueError("Reviewed permission source hash differs")
    review["contract_sha256"] = canonical_digest(permission_contract(raw))
    return review


def _capture_prices(root: Path) -> list[dict]:
    records = []
    for path in sorted((root / STUDY_ID / "captures").glob("*/normalized-prices.jsonl")):
        manifest = path.parent / "capture.json"
        if not manifest.exists():
            continue
        capture = json.loads(manifest.read_bytes())
        rows = _records(path)
        if capture.get("study_id") != STUDY_ID or capture.get("price_rows") != len(rows):
            raise ValueError("Completed capture row count or namespace differs")
        records.extend(rows)
    return records


def _external_documents(root: Path) -> list[dict]:
    records = []
    for path in sorted((root / STUDY_ID / "external-batches").glob("*/documents.jsonl")):
        records.extend(_records(path))
    return records


def capture_news(root: Path, config: dict) -> dict:
    now = _clock()
    if now >= _stamp(config["collection_stop_at"]):
        return {"status": "stopped"}
    settings = config["news_discovery"]
    if not settings.get("enabled"):
        return {"status": "disabled"}
    if (
        settings.get("endpoint") != NEWS_ENDPOINT
        or not 1 <= settings["max_records"] <= 250
        or not 1 <= settings["lookback_hours"] <= 744
    ):
        raise ValueError("News discovery requires the fixed public endpoint and bounded query limits")
    params = {
        "query": settings["query"],
        "mode": "artlist",
        "format": "json",
        "startdatetime": (now - timedelta(hours=settings["lookback_hours"])).strftime("%Y%m%d%H%M%S"),
        "enddatetime": now.strftime("%Y%m%d%H%M%S"),
        "maxrecords": settings["max_records"],
        "sort": "datedesc",
    }
    url = settings["endpoint"] + "?" + urllib.parse.urlencode(params)
    directory = root / STUDY_ID / "news-discovery" / now.strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    receipt = {"url": url, "requested_at": now.isoformat(), "historical_body_verified": False}
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "HaloGpuForecastResearch/1.0"})
        with urllib.request.urlopen(request, timeout=config["http_timeout_seconds"]) as response:
            raw = response.read(config["max_http_response_bytes"] + 1)
            if len(raw) > config["max_http_response_bytes"]:
                raise ValueError("News response exceeds byte limit")
            receipt.update(
                observed_at=_clock().isoformat(),
                http_status=response.status,
                content_sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),
            )
        (directory / "response.raw").write_bytes(raw)
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
            raise ValueError("News response schema invalid")
        (directory / "articles.json").write_bytes(_encode(payload) + b"\n")
        receipt["article_count"] = len(payload["articles"])
        receipt["status"] = "candidate_metadata_retained"
    except Exception as error:
        receipt.update(status="source_error", error_type=type(error).__name__)
        if isinstance(error, urllib.error.HTTPError):
            receipt["http_status"] = error.code
            raw = error.read(config["max_http_response_bytes"] + 1)
            if len(raw) <= config["max_http_response_bytes"]:
                (directory / "error-response.raw").write_bytes(raw)
                receipt["error_body_sha256"] = hashlib.sha256(raw).hexdigest()
    _save_once(directory / "receipt.json", receipt)
    return {"directory": str(directory), **receipt}


def collect(root: Path, config: dict) -> dict:
    if _clock() >= _stamp(config["collection_stop_at"]):
        return {"study_id": STUDY_ID, "status": "stopped"}
    try:
        review, review_status = permission_review(root, config), "retained_definition_review"
    except (OSError, ValueError, KeyError) as error:
        review, review_status = None, type(error).__name__
    result = collect_public_snapshot(
        root,
        stop_at=config["collection_stop_at"],
        unit_review=review,
        max_response_bytes=config["max_http_response_bytes"],
        timeout_seconds=config["http_timeout_seconds"],
    )
    result["news_discovery"] = capture_news(root, config)
    result["permission_review_status"] = review_status
    return {key: value for key, value in result.items() if key not in ("prices", "raw_price_candidates")}


def register_pilot(root: Path, config: dict) -> dict:
    settings = config["pilot"]
    panel_dir = root / STUDY_ID / settings["panel_id"]
    if (panel_dir / "protocol.json").exists():
        _, locked, _ = load_study(root, settings["panel_id"])
        return {"status": "already_locked", "lock": locked}
    candidates = {}
    for row in _capture_prices(root):
        identity = row.get("identity", {})
        model = str(identity.get("gpu_model", "")).lower()
        if (
            identity.get("pricing_tier", "").replace("-", "_") != settings["selected_pricing_tier"].replace("-", "_")
            or identity.get("instrument_class", "").replace("-", "_")
            != settings["selected_pricing_tier"].replace("-", "_")
            or not any(model.startswith(family.lower()) for family in settings["target_families"])
        ):
            continue
        try:
            cid = contract_id_for(identity)
        except (ValueError, TypeError):
            continue
        candidates[cid] = identity
    grouped = {}
    for cid, identity in sorted(candidates.items(), key=lambda item: _encode(item[1])):
        grouped.setdefault(identity["provider"], []).append(cid)
    selected = []
    while len(selected) < settings["max_contracts"] and any(grouped.values()):
        for provider in sorted(grouped):
            if grouped[provider] and len(selected) < settings["max_contracts"]:
                selected.append(grouped[provider].pop(0))
    if not selected:
        return {"status": "pending_complete_contract_identity", "candidate_contracts": 0}
    start, end = [date.fromisoformat(settings[key]) for key in ("first_origin", "last_origin")]
    origins = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    protocol = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        **{
            key: value
            for key, value in settings.items()
            if key
            not in (
                "first_origin",
                "last_origin",
                "max_contracts",
                "selected_pricing_tier",
                "target_families",
                "cohort_rule",
            )
        },
        "contract_ids": sorted(selected),
        "origin_dates": origins,
        "horizons_days": [1, 3, 7],
        "primary_horizon_days": 7,
        "cohort": {cid: candidates[cid] for cid in sorted(selected)},
        "cohort_selection": settings["cohort_rule"],
        "confirmatory_claims_permitted": False,
    }
    if "NQ" in protocol["arm_models"]:
        protocol["numerical_config"] = resolve_numerical_config(settings.get("numerical_config", dict(DEFAULT_CONFIG)))
    lock = freeze_study(root, protocol)
    return {
        "status": "locked_operational_only",
        "providers": sorted({candidates[cid]["provider"] for cid in selected}),
        "contracts": len(selected),
        "lock": lock,
    }


def issue(root: Path, config: dict) -> dict:
    now = _clock()
    settings = config["pilot"]
    if now >= _stamp(config["collection_stop_at"]):
        return {"status": "stopped"}
    try:
        _, _, protocol = load_study(root, settings["panel_id"])
    except FileNotFoundError:
        return {"status": "pending_protocol_lock"}
    origin = now.date().isoformat()
    if origin not in protocol["origin_dates"]:
        return {"status": "not_registered_origin", "origin_date": origin}
    cutoff = datetime.fromisoformat(origin + "T" + protocol["cutoff_utc"] + ":00+00:00")
    deadline = datetime.fromisoformat(origin + "T" + protocol["issuance_deadline_utc"] + ":00+00:00")
    if now < cutoff or now > deadline:
        return {"status": "before_feature_cutoff" if now < cutoff else "issuance_window_closed", "origin_date": origin}
    qualified = []
    for row in _capture_prices(root):
        if row.get("contract_id") not in protocol["contract_ids"] or row.get("eligible_as_feature") is not True:
            continue
        quote, observed = [_stamp(row[field]) for field in ("quote_at", "observed_at")]
        start, end = [
            datetime.fromisoformat(quote.date().isoformat() + "T" + value + ":00+00:00")
            for value in protocol["quote_window_utc"]
        ]
        if start <= quote < end and start <= observed < end:
            qualified.append(row)
    output = build_origin_packets(
        qualified,
        [],
        [{"origin_date": origin, "cutoff_at": cutoff.isoformat()}],
        as_of=now,
        history_days=protocol["history_window_days"],
        min_history_days=protocol["min_history_days"],
    )
    results = []
    for packet in output["packets"]:
        if packet["contract_id"] in protocol["contract_ids"]:
            if not any(_stamp(row["quote_at"]).date().isoformat() == origin for row in packet["history"]):
                output["gaps"].append(
                    {
                        "origin_date": origin,
                        "contract_id": packet["contract_id"],
                        "reason": "registered_contract_missing_origin_quote",
                    }
                )
                continue
            results.append(issue_forecasts(root, protocol["panel_id"], packet))
    issued_contracts = {result["contract_id"] for result in results}
    for contract_id in sorted(set(protocol["contract_ids"]) - issued_contracts):
        if not any(row.get("contract_id") == contract_id for row in output["gaps"]):
            output["gaps"].append(
                {
                    "origin_date": origin,
                    "contract_id": contract_id,
                    "reason": "registered_contract_has_no_qualified_window_history",
                }
            )
    report = {
        "status": "issued" if results else "pending_eligible_current_quotes",
        "origin_date": origin,
        "issued_batches": len(results),
        "gaps": output["gaps"],
        "checked_at": now.isoformat(),
    }
    directory = root / STUDY_ID / "runtime-reports"
    _save_once(directory / ("issue-" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json"), report)
    return report


def settle(root: Path, config: dict) -> dict:
    panel = config["pilot"]["panel_id"]
    try:
        load_study(root, panel)
    except FileNotFoundError:
        return {"status": "pending_protocol_lock"}
    settlement = settle_forecasts(root, panel, _capture_prices(root))
    report = score_study(root, panel)
    return {"settlement": settlement, "report": report}


def status(root: Path, config: dict) -> dict:
    prices = _capture_prices(root)
    captures = sorted((root / STUDY_ID / "captures").glob("*/capture.json"))
    documents = _external_documents(root)
    news = sorted((root / STUDY_ID / "news-discovery").glob("*/receipt.json"))
    return {
        "study_id": STUDY_ID,
        "checked_at": _clock().isoformat(),
        "captures": len(captures),
        "latest_capture": json.loads(captures[-1].read_bytes()) if captures else None,
        "normalized_price_records": len(prices),
        "qualified_price_records": sum(row.get("eligible_as_feature") is True for row in prices),
        "external_candidate_documents": len(documents),
        "external_distinct_x_ids": len({row["x_status_id"] for row in documents if row.get("x_status_id")}),
        "external_quarantined_records": sum(row.get("record_kind") == "request_filter_quarantined" for row in documents),
        "latest_news_discovery": json.loads(news[-1].read_bytes()) if news else None,
        "pilot_lock_exists": (root / STUDY_ID / config["pilot"]["panel_id"] / "protocol.json").exists(),
        "confirmatory_status": config["confirmatory_design"]["status"],
        "collection_stop_at": config["collection_stop_at"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("competition/gpu_social_study_config.json"))
    parser.add_argument(
        "--action", choices=("collect", "register-pilot", "issue", "settle", "status", "ingest"), required=True
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--source-kind", choices=("x", "news"), default="x")
    args = parser.parse_args()
    config = _config(args.config)
    if args.action == "collect":
        result = collect(args.root, config)
    elif args.action == "register-pilot":
        result = register_pilot(args.root, config)
    elif args.action == "issue":
        result = issue(args.root, config)
    elif args.action == "settle":
        result = settle(args.root, config)
    elif args.action == "ingest":
        if args.input is None:
            raise ValueError("Input source batch required")
        result = ingest_external_batch(args.root, json.loads(args.input.read_bytes()), source_kind=args.source_kind)
    else:
        result = status(args.root, config)
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
