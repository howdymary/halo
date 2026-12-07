"""Lock prospective GPU forecast panels and retain immutable issuance, truth and scoring records."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import MappingProxyType

from competition.gpu_evidence_coverage import canonical_digest, validate_origin_packet
from competition.gpu_social_numerical import predict_quantiles, resolve_numerical_config

STUDY_ID = "halo-social-forecast-v1"
HORIZONS = (1, 3, 7)
QUANTILES = (0.1, 0.5, 0.9)
BUILTIN_MODELS = MappingProxyType(
    {"P": "persistence-v1", "PE": "empirical-residual-v1", "N": "empirical-log-return-v1", "NQ": "ridge-residual-v1"}
)
EXTERNAL_ARMS = frozenset(("U0", "U1", "T0", "T1"))


def _clock() -> datetime:
    return datetime.now(UTC)


def _stamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Timestamp requires a string")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp requires a timezone")
    return stamp.astimezone(UTC)


def _day(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value or date(2026, 11, 7) <= day <= date(2026, 11, 13):
        raise ValueError("Date is noncanonical or belongs to the protected November outcomes")
    return day


def _at(day: date, value: str) -> datetime:
    parsed = time.fromisoformat(value)
    if (
        parsed.tzinfo is not None
        or parsed.second
        or parsed.microsecond
        or parsed.isoformat(timespec="minutes") != value
    ):
        raise ValueError("UTC schedule fields require HH:MM")
    return datetime.combine(day, parsed, UTC)


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sha(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _load(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(path.read_text(), object_pairs_hook=unique)


def _save_once(path: Path, value: dict) -> None:
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def implementation_hashes() -> dict[str, str]:
    """Return exact builtin forecast source hashes for a new immutable registration."""
    return {
        "gpu_social_prospective.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu_social_numerical.py": hashlib.sha256(
            Path(predict_quantiles.__code__.co_filename).read_bytes()
        ).hexdigest(),
    }


def validate_protocol(protocol: dict) -> None:
    """Raise when a panel lacks a complete fixed schedule, identity, references or readiness evidence."""
    if protocol.get("schema_version") != 1 or protocol.get("study_id") != STUDY_ID:
        raise ValueError("Use the independent halo-social-forecast-v1 namespace and schema 1")
    if not isinstance(protocol.get("panel_id"), str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9-]{0,63}", protocol["panel_id"]
    ):
        raise ValueError("Panel ID requires lowercase letters, digits and hyphens")
    if protocol.get("purpose") not in ("operational_pilot", "confirmatory"):
        raise ValueError("Declare operational_pilot or confirmatory purpose")
    contracts, origins = protocol.get("contract_ids"), protocol.get("origin_dates")
    if (
        not isinstance(contracts, list)
        or not contracts
        or not all(isinstance(value, str) and value for value in contracts)
        or contracts != sorted(set(contracts))
        or not isinstance(origins, list)
        or not origins
        or origins != sorted(set(origins))
    ):
        raise ValueError("Freeze unique sorted contract IDs and origin dates")
    days = [_day(value) for value in origins]
    if protocol.get("horizons_days") != list(HORIZONS) or protocol.get("primary_horizon_days", 7) != 7:
        raise ValueError("The panel requires one, three and seven-day horizons with seven-day primary")
    window = protocol.get("quote_window_utc")
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("Freeze the two UTC quote-window boundaries")
    for day in days:
        start, end = [_at(day, value) for value in window]
        cutoff, deadline = [_at(day, protocol[field]) for field in ("cutoff_utc", "issuance_deadline_utc")]
        if not start < end <= cutoff < deadline:
            raise ValueError("Quote window must precede feature cutoff and same-day issuance deadline")
    for field in ("min_history_days", "history_window_days", "min_paired_origins", "block_length_origins"):
        if type(protocol.get(field)) is not int or protocol[field] < 1:
            raise ValueError(f"{field} requires a positive integer")
    if protocol["history_window_days"] < protocol["min_history_days"]:
        raise ValueError("History window cannot be shorter than the minimum eligible history")
    if protocol["min_paired_origins"] > len(origins):
        raise ValueError("Minimum paired origins exceeds the registered panel")
    if len(days) > 1:
        spacing = min((right - left).days for left, right in zip(days, days[1:], strict=False))
        if spacing * protocol["block_length_origins"] < 7:
            raise ValueError("Bootstrap blocks must span at least the seven-day forecast horizon")
    for field in ("minimum_effect_usd", "max_failure_rate"):
        if not _finite(protocol.get(field)) or protocol[field] < 0:
            raise ValueError(f"{field} requires a nonnegative finite number")
    if protocol["max_failure_rate"] > 1 or protocol.get("confidence_level", 0.95) != 0.95:
        raise ValueError("Use a valid failure fraction and predeclared 95 percent confidence")
    last_settlement = datetime.combine(days[-1] + timedelta(days=8), time(), UTC)
    if _stamp(protocol["final_analysis_after"]) < last_settlement:
        raise ValueError("Final analysis precedes the final seven-day outcome settlement")
    models = protocol.get("arm_models")
    if (
        not isinstance(models, dict)
        or not {"P", "N"} <= models.keys()
        or not set(models) <= BUILTIN_MODELS.keys() | EXTERNAL_ARMS
        or not all(isinstance(value, str) and value for value in models.values())
        or any(models[arm] != revision for arm, revision in BUILTIN_MODELS.items() if arm in models)
    ):
        raise ValueError("Freeze supported arm revisions, including executable P and N references")
    if protocol.get("price_reference_arm", "N") not in models:
        raise ValueError("Preselected price reference must be a registered arm")
    if protocol.get("price_reference_arm", "N") not in BUILTIN_MODELS:
        raise ValueError("Select the numerical or persistence price reference before the test")
    if "NQ" in models:
        numerical = resolve_numerical_config(protocol.get("numerical_config"))
        if protocol["history_window_days"] < numerical["history_window_days"]:
            raise ValueError("Protocol history window is shorter than the frozen numerical history window")
    hashes = protocol.get("implementation_sha256")
    if hashes is not None and (
        not isinstance(hashes, dict)
        or set(hashes) != {"gpu_social_prospective.py", "gpu_social_numerical.py"}
        or not all(_sha(value) for value in hashes.values())
    ):
        raise ValueError("Freeze complete builtin forecast implementation hashes")
    if {"U0", "U1"} <= models.keys() and models["U0"] != models["U1"]:
        raise ValueError("Untuned price and social arms must use the same base revision")
    readiness = protocol.get("model_readiness", {})
    for arm in set(models) & EXTERNAL_ARMS:
        evidence = readiness.get(arm, {})
        if (
            evidence.get("model_revision") != models[arm]
            or evidence.get("reload_generation_passed") is not True
            or not _sha(evidence.get("artifact_sha256"))
            or _stamp(evidence.get("locked_at", "")) >= _at(days[0], protocol["cutoff_utc"])
        ):
            raise ValueError("External models require pinned artifacts and a successful reload/generation gate")
    if protocol["purpose"] == "confirmatory" and (
        not models.keys() >= EXTERNAL_ARMS
        or protocol.get("design_adequacy_reviewed") is not True
        or not _sha(protocol.get("power_assessment_sha256"))
    ):
        raise ValueError(
            "Confirmatory issuance needs all paired models and a recorded development adequacy assessment"
        )


def freeze_study(root: Path, protocol: dict) -> dict:
    """Write one immutable protocol before its first origin; refuse a late or changed registration."""
    protocol = dict(protocol)
    current_implementations = implementation_hashes()
    if protocol.get("implementation_sha256", current_implementations) != current_implementations:
        raise ValueError("Supplied forecast implementations differ from the runtime registration")
    protocol["implementation_sha256"] = current_implementations
    if "NQ" in protocol.get("arm_models", {}):
        protocol["numerical_config"] = resolve_numerical_config(protocol.get("numerical_config"))
    validate_protocol(protocol)
    now = _clock()
    path = root / STUDY_ID / protocol["panel_id"] / "protocol.json"
    if path.exists():
        locked = _load(path)
        if locked["protocol"] != protocol or locked["protocol_sha256"] != canonical_digest(protocol):
            raise ValueError("An existing protocol cannot be changed; register a separate panel")
        return locked
    if now >= _at(_day(protocol["origin_dates"][0]), protocol["cutoff_utc"]):
        raise ValueError("A prospective panel must be locked before its first feature cutoff")
    if any(_stamp(value["locked_at"]) > now for value in protocol.get("model_readiness", {}).values()):
        raise ValueError("Model readiness cannot claim a future lock time")
    locked = {"protocol": protocol, "protocol_sha256": canonical_digest(protocol), "locked_at": now.isoformat()}
    _save_once(path, locked)
    return locked


def load_study(root: Path, panel_id: str) -> tuple[Path, dict, dict]:
    """Return a validated protocol, verifying its content hash and pre-origin registration time."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", panel_id):
        raise ValueError("Invalid panel ID")
    directory = root / STUDY_ID / panel_id
    locked = _load(directory / "protocol.json")
    protocol = locked["protocol"]
    validate_protocol(protocol)
    if (
        protocol["panel_id"] != panel_id
        or locked["protocol_sha256"] != canonical_digest(protocol)
        or not protocol.get("implementation_sha256")
        or _stamp(locked["locked_at"]) >= _at(_day(protocol["origin_dates"][0]), protocol["cutoff_utc"])
    ):
        raise ValueError("Protocol hash, identity or registration chronology differs")
    return directory, locked, protocol


def _quantile(values: list[float], level: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * level
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _history(packet: dict, protocol: dict) -> dict[date, float]:
    validate_origin_packet(packet)
    origin = _day(packet["origin_date"])
    lower = origin - timedelta(days=protocol["history_window_days"] - 1)
    history = {}
    for observation in packet["history"]:
        quote, observed = [_stamp(observation[field]) for field in ("quote_at", "observed_at")]
        day = quote.date()
        start, end = [_at(day, value) for value in protocol["quote_window_utc"]]
        if not start <= quote < end or not start <= observed < end or observed > _stamp(packet["cutoff_at"]):
            raise ValueError("Prospective history requires an actual first-window observation before cutoff")
        if day < lower or day > origin:
            raise ValueError("Origin history extends outside the frozen history window")
        if day in history:
            raise ValueError("Origin history requires one first-vintage quote per calendar date")
        history[day] = observation["price_usd_per_gpu_hour"]
    if len(history) < protocol["min_history_days"]:
        raise ValueError("Not enough eligible first-vintage price days for issuance")
    if not history or max(history) != origin:
        raise ValueError("A compatible origin-date price is required")
    if any(_stamp(row["observed_at"]) > _stamp(packet["cutoff_at"]) for row in packet["evidence"]):
        raise ValueError("Prospective evidence was first observed after the feature cutoff")
    return history


def build_model_input(packet: dict, arm: str) -> dict:
    """Return the declared price-only or fixed-evidence input view, excluding labels and reviewer notes."""
    if arm not in BUILTIN_MODELS.keys() | EXTERNAL_ARMS:
        raise ValueError("Unsupported forecast arm")
    validate_origin_packet(packet)
    return {
        "origin_date": packet["origin_date"],
        "cutoff_at": packet["cutoff_at"],
        "contract_id": packet["contract_id"],
        "identity": packet["identity"],
        "history": packet["history"],
        "evidence": packet["evidence"] if arm in ("U1", "T1") else [],
    }


def _reference(history: dict[date, float], horizon: int, arm: str) -> tuple[list[float], str]:
    last = history[max(history)]
    if arm == "P":
        return [last, last, last], "degenerate_persistence_uncalibrated"
    returns = [
        math.log(history[day + timedelta(days=horizon)] / value)
        for day, value in history.items()
        if day + timedelta(days=horizon) in history and day + timedelta(days=horizon) < max(history)
    ]
    if not returns:
        return [last, last, last], "insufficient_calendar_pairs_uncalibrated"
    center = statistics.mean(returns) if arm == "PE" else 0.0
    quantiles = [last * math.exp(_quantile(returns, level) - center) for level in QUANTILES]
    if not all(_finite(value) and value > 0 for value in quantiles):
        raise ValueError("Historical returns overflow the numerical reference")
    return quantiles, "origin_history_empirical_not_heldout_calibrated"


def _forecast_path(directory: Path, origin: str, contract_id: str) -> Path:
    return directory / "predictions" / origin / (canonical_digest(contract_id) + ".json")


def issue_forecasts(root: Path, panel_id: str, packet: dict, external_predictions: dict | None = None) -> dict:
    """Retain one atomic origin/contract forecast batch during its actual issuance window."""
    directory, locked, protocol = load_study(root, panel_id)
    validate_origin_packet(packet)
    origin = _day(packet["origin_date"])
    if packet["origin_date"] not in protocol["origin_dates"] or packet["contract_id"] not in protocol["contract_ids"]:
        raise ValueError("Origin or contract is outside the frozen cohort")
    cutoff = _at(origin, protocol["cutoff_utc"])
    if _stamp(packet["cutoff_at"]) != cutoff:
        raise ValueError("Origin packet cutoff differs from the frozen protocol")
    path = _forecast_path(directory, packet["origin_date"], packet["contract_id"])
    if path.exists():
        existing = _load(path)
        if (
            existing["packet_sha256"] != packet["packet_sha256"]
            or existing["protocol_sha256"] != locked["protocol_sha256"]
        ):
            raise ValueError("An issued forecast cannot be rewritten with another packet or protocol")
        return existing
    now = _clock()
    if now < cutoff or now > _at(origin, protocol["issuance_deadline_utc"]):
        raise ValueError("Actual clock is outside the frozen issuance window; no backdated issuance")
    if _stamp(locked["locked_at"]) > now:
        raise ValueError("Actual clock precedes the protocol lock")
    if protocol["implementation_sha256"] != implementation_hashes():
        raise ValueError(
            "Forecast implementation changed after registration; use its pinned deployment or a new panel"
        )
    history = _history(packet, protocol)
    packet_path = directory / "packets" / packet["origin_date"] / (canonical_digest(packet["contract_id"]) + ".json")
    if packet_path.exists():
        if _load(packet_path) != packet:
            raise ValueError("The retained origin packet cannot be changed")
    else:
        _save_once(packet_path, packet)
    external_predictions = external_predictions or {}
    if not set(external_predictions) <= set(protocol["arm_models"]) & EXTERNAL_ARMS:
        raise ValueError("External predictions contain an unregistered arm")
    forecasts = []
    for arm, revision in sorted(protocol["arm_models"].items()):
        view_hash = canonical_digest(build_model_input(packet, arm))
        external = external_predictions.get(arm)
        if external is not None and (
            external.get("model_revision") != revision
            or external.get("packet_sha256") != packet["packet_sha256"]
            or external.get("input_sha256") != view_hash
            or not _sha(external.get("raw_output_sha256"))
            or not cutoff <= _stamp(external["generated_at"]) <= now
        ):
            raise ValueError("External prediction revision, input, output hash or generation time differs")
        for horizon in HORIZONS:
            failure, fallback = None, False
            reference_metadata = None
            if arm == "NQ":
                quantiles, reference_metadata = predict_quantiles(
                    packet, horizon, protocol.get("numerical_config", {})
                )
                if quantiles is None:
                    quantiles, calibration = _reference(history, horizon, "PE")
                    failure, fallback = "numerical_reference_not_ready", True
                    source = "frozen_origin_history_fallback"
                else:
                    if (
                        len(quantiles) != 3
                        or not all(_finite(value) and value > 0 for value in quantiles)
                        or quantiles != sorted(quantiles)
                    ):
                        raise ValueError("Numerical reference produced invalid quantiles")
                    calibration = "chronological_heldout_residuals_not_coverage_guaranteed"
                    source = "executed_numerical_reference"
            elif arm in BUILTIN_MODELS:
                quantiles, calibration = _reference(history, horizon, arm)
                source = "executed_numerical_reference"
            else:
                quantiles = (external or {}).get("quantiles_by_horizon", {}).get(str(horizon))
                valid = (
                    isinstance(quantiles, list)
                    and len(quantiles) == 3
                    and all(_finite(value) and value > 0 for value in quantiles)
                    and quantiles == sorted(quantiles)
                    and (external or {}).get("status") == "ok"
                )
                if not valid:
                    failure = "missing_prediction" if external is None else "invalid_or_failed_prediction"
                    quantiles, calibration = _reference(history, horizon, "PE")
                    fallback = True
                    source = "frozen_origin_history_fallback"
                else:
                    calibration = "model_declared_quantiles_not_assumed_calibrated"
                    source = "external_model_generation"
            forecasts.append(
                {
                    "arm": arm,
                    "model_revision": revision,
                    "input_sha256": view_hash,
                    "horizon_days": horizon,
                    "target_date": (origin + timedelta(days=horizon)).isoformat(),
                    "quantiles": quantiles,
                    "calibration_status": calibration,
                    "prediction_source": source,
                    "failure": failure,
                    "fallback": fallback,
                    "raw_output_sha256": external.get("raw_output_sha256") if external else None,
                    "reference_metadata": reference_metadata,
                }
            )
    result = {
        "study_id": STUDY_ID,
        "panel_id": panel_id,
        "protocol_sha256": locked["protocol_sha256"],
        "implementation_sha256": protocol["implementation_sha256"],
        "origin_date": packet["origin_date"],
        "contract_id": packet["contract_id"],
        "packet_sha256": packet["packet_sha256"],
        "packet_file": str(packet_path.relative_to(directory)),
        "cutoff_at": cutoff.isoformat(),
        "issued_at": now.isoformat(),
        "forecasts": forecasts,
    }
    result["batch_sha256"] = canonical_digest(result)
    _save_once(path, result)
    return result


def settle_forecasts(root: Path, panel_id: str, observations: list[dict]) -> dict:
    """Save first-window truth only after each target day ends; preserve revisions and missingness."""
    directory, locked, protocol = load_study(root, panel_id)
    now = _clock()
    candidates, unqualified = defaultdict(list), 0
    for row in observations:
        if row.get("eligible_as_label") is not True or row.get("vintage_basis") not in (
            "current_capture",
            "verified_archive",
        ):
            unqualified += 1
            continue
        quote, observed, available = [_stamp(row[field]) for field in ("quote_at", "observed_at", "available_at")]
        day = _day(quote.date().isoformat())
        start, end = [_at(day, value) for value in protocol["quote_window_utc"]]
        if (
            row["contract_id"] in protocol["contract_ids"]
            and start <= quote < end
            and start <= observed < end
            and available <= now
            and observed <= now
            and quote <= observed
            and _finite(row["price_usd_per_gpu_hour"])
            and row["price_usd_per_gpu_hour"] > 0
            and _sha(row["content_sha256"])
        ):
            candidates[(row["contract_id"], day)].append(row)
    saved, pending, existing = 0, [], 0
    for origin in protocol["origin_dates"]:
        for contract in protocol["contract_ids"]:
            if not _forecast_path(directory, origin, contract).exists():
                continue
            for horizon in HORIZONS:
                target = _day(origin) + timedelta(days=horizon)
                path = directory / "truth" / origin / (canonical_digest([contract, horizon]) + ".json")
                if path.exists():
                    existing += 1
                    continue
                reason = (
                    "target_day_not_matured"
                    if now < datetime.combine(target + timedelta(days=1), time(), UTC)
                    else "missing_first_window_truth"
                )
                eligible = candidates.get((contract, target), [])
                if reason == "target_day_not_matured" or not eligible:
                    pending.append(
                        {"origin_date": origin, "contract_id": contract, "horizon_days": horizon, "reason": reason}
                    )
                    continue
                selected = min(eligible, key=lambda value: (_stamp(value["observed_at"]), value["observation_id"]))
                truth = {
                    "study_id": STUDY_ID,
                    "panel_id": panel_id,
                    "protocol_sha256": locked["protocol_sha256"],
                    "origin_date": origin,
                    "contract_id": contract,
                    "horizon_days": horizon,
                    "target_date": target.isoformat(),
                    "price_usd_per_gpu_hour": selected["price_usd_per_gpu_hour"],
                    "observation_id": selected["observation_id"],
                    "content_sha256": selected["content_sha256"],
                    "observed_at": selected["observed_at"],
                    "settled_at": now.isoformat(),
                }
                truth["truth_sha256"] = canonical_digest(truth)
                _save_once(path, truth)
                saved += 1
    return {
        "saved": saved,
        "already_settled": existing,
        "unqualified_observations_ignored": unqualified,
        "pending": pending,
        "checked_at": now.isoformat(),
    }


def _verify_record(record: dict, field: str) -> None:
    if record.get(field) != canonical_digest({key: value for key, value in record.items() if key != field}):
        raise ValueError("Immutable study record hash differs")


def _loss(quantiles: list[float], truth: float) -> float:
    return statistics.mean(
        level * (truth - prediction) if truth >= prediction else (1 - level) * (prediction - truth)
        for level, prediction in zip(QUANTILES, quantiles, strict=True)
    )


def _interval(differences: list[float], block: int) -> list[float]:
    rng = random.Random(17)
    means = []
    for _ in range(2000):
        sampled = []
        while len(sampled) < len(differences):
            start = rng.randrange(len(differences))
            sampled.extend(differences[(start + step) % len(differences)] for step in range(block))
        means.append(statistics.mean(sampled[: len(differences)]))
    return [_quantile(means, 0.025), _quantile(means, 0.975)]


def score_study(root: Path, panel_id: str) -> dict:
    """Score immutable first-vintage outcomes and keep superiority disabled until every registered gate passes."""
    directory, locked, protocol = load_study(root, panel_id)
    now, records, missing, pending_origins, unsettled = _clock(), [], [], [], []
    for origin in protocol["origin_dates"]:
        for contract in protocol["contract_ids"]:
            path = _forecast_path(directory, origin, contract)
            if not path.exists():
                destination = (
                    pending_origins if now <= _at(_day(origin), protocol["issuance_deadline_utc"]) else missing
                )
                destination.append({"origin_date": origin, "contract_id": contract})
                continue
            batch = _load(path)
            _verify_record(batch, "batch_sha256")
            packet_path = directory / "packets" / origin / (canonical_digest(contract) + ".json")
            retained_packet = _load(packet_path)
            _history(retained_packet, protocol)
            if (
                batch["protocol_sha256"] != locked["protocol_sha256"]
                or batch.get("implementation_sha256") != protocol["implementation_sha256"]
                or batch.get("packet_file") != str(packet_path.relative_to(directory))
                or batch["packet_sha256"] != retained_packet["packet_sha256"]
                or batch["origin_date"] != origin
                or batch["contract_id"] != contract
                or retained_packet["origin_date"] != origin
                or retained_packet["contract_id"] != contract
                or not _at(_day(origin), protocol["cutoff_utc"])
                <= _stamp(batch["issued_at"])
                <= _at(_day(origin), protocol["issuance_deadline_utc"])
            ):
                raise ValueError("Forecast batch identity or issuance chronology differs")
            expected = {(arm, horizon) for arm in protocol["arm_models"] for horizon in HORIZONS}
            if {(row["arm"], row["horizon_days"]) for row in batch["forecasts"]} != expected or len(
                batch["forecasts"]
            ) != len(expected):
                raise ValueError("Forecast batch does not contain the complete registered arm/horizon cohort")
            for forecast in batch["forecasts"]:
                if forecast.get("input_sha256") != canonical_digest(
                    build_model_input(retained_packet, forecast["arm"])
                ):
                    raise ValueError("Forecast model input differs from its immutable origin packet")
                truth_path = (
                    directory / "truth" / origin / (canonical_digest([contract, forecast["horizon_days"]]) + ".json")
                )
                if not truth_path.exists():
                    unsettled.append([origin, contract, forecast["horizon_days"]])
                    continue
                truth = _load(truth_path)
                _verify_record(truth, "truth_sha256")
                target = _day(origin) + timedelta(days=forecast["horizon_days"])
                if (
                    truth["protocol_sha256"] != locked["protocol_sha256"]
                    or truth["contract_id"] != contract
                    or truth["origin_date"] != origin
                    or truth["horizon_days"] != forecast["horizon_days"]
                    or truth["target_date"] != target.isoformat()
                    or now < _stamp(truth["settled_at"])
                    or _stamp(truth["settled_at"]) < datetime.combine(target + timedelta(days=1), time(), UTC)
                ):
                    raise ValueError("Truth identity or settlement chronology differs")
                quantiles, value = forecast["quantiles"], truth["price_usd_per_gpu_hour"]
                if (
                    forecast["model_revision"] != protocol["arm_models"][forecast["arm"]]
                    or len(quantiles) != 3
                    or not all(_finite(item) and item > 0 for item in quantiles)
                    or quantiles != sorted(quantiles)
                    or not _finite(value)
                    or value <= 0
                ):
                    raise ValueError("Forecast values or model revision differ from the registered contract")
                records.append(
                    {
                        "origin": origin,
                        "contract": contract,
                        "arm": forecast["arm"],
                        "horizon": forecast["horizon_days"],
                        "pinball": _loss(quantiles, value),
                        "mae": abs(quantiles[1] - value),
                        "covered": quantiles[0] <= value <= quantiles[2],
                        "width": quantiles[2] - quantiles[0],
                        "failed": forecast["failure"] is not None,
                    }
                )
    groups = defaultdict(list)
    for record in records:
        groups[(record["arm"], record["horizon"])].append(record)
    metrics = [
        {
            "arm": arm,
            "horizon_days": horizon,
            "cases": len(rows),
            "origin_dates": len({row["origin"] for row in rows}),
            "pinball_usd_per_gpu_hour": statistics.mean(row["pinball"] for row in rows),
            "median_mae_usd_per_gpu_hour": statistics.mean(row["mae"] for row in rows),
            "coverage_80": statistics.mean(row["covered"] for row in rows),
            "interval_width_usd_per_gpu_hour": statistics.mean(row["width"] for row in rows),
            "failure_rate": statistics.mean(row["failed"] for row in rows),
        }
        for (arm, horizon), rows in sorted(groups.items())
    ]
    ready = (
        protocol["purpose"] == "confirmatory"
        and now >= _stamp(protocol["final_analysis_after"])
        and not missing
        and not unsettled
        and all(item["failure_rate"] <= protocol["max_failure_rate"] for item in metrics)
    )
    comparisons = []
    primary = {(row["origin"], row["contract"], row["arm"]): row["pinball"] for row in records if row["horizon"] == 7}
    for reference in ("T0", "U1", protocol.get("price_reference_arm", "N")):
        if "T1" not in protocol["arm_models"] or reference not in protocol["arm_models"]:
            continue
        by_origin = defaultdict(list)
        for origin in protocol["origin_dates"]:
            for contract in protocol["contract_ids"]:
                first, second = (origin, contract, "T1"), (origin, contract, reference)
                if first in primary and second in primary:
                    by_origin[origin].append(primary[first] - primary[second])
        paired = [
            statistics.mean(by_origin[origin])
            for origin in protocol["origin_dates"]
            if len(by_origin[origin]) == len(protocol["contract_ids"])
        ]
        complete = len(paired) >= protocol["min_paired_origins"]
        interval = _interval(paired, protocol["block_length_origins"]) if ready and complete else None
        comparisons.append(
            {
                "candidate": "T1",
                "reference": reference,
                "paired_complete_origins": len(paired),
                "mean_difference_usd_per_gpu_hour": statistics.mean(paired) if paired else None,
                "confidence_interval_95": interval,
                "superiority_supported": bool(interval and interval[1] < -protocol["minimum_effect_usd"]),
            }
        )
    return {
        "study_id": STUDY_ID,
        "panel_id": panel_id,
        "protocol_sha256": locked["protocol_sha256"],
        "checked_at": now.isoformat(),
        "purpose": protocol["purpose"],
        "metrics": metrics,
        "missing_forecast_cases": missing,
        "pending_origin_cases": pending_origins,
        "unsettled_cases": sorted({tuple(value) for value in unsettled}),
        "inference_gate_passed": ready,
        "comparisons": comparisons,
        "social_and_posttraining_superiority_supported": ready
        and len(comparisons) == 3
        and all(value["superiority_supported"] for value in comparisons),
        "interpretation": "Origin-block paired analysis; training seeds and contracts on the same date are not independent market experiments. Operational pilots never establish confirmatory superiority.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--protocol", type=Path, required=True)
    for name in ("issue", "settle", "report"):
        child = subparsers.add_parser(name)
        child.add_argument("--panel", required=True)
        if name == "issue":
            child.add_argument("--packet", type=Path, required=True)
            child.add_argument("--predictions", type=Path)
        elif name == "settle":
            child.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_study(args.root, _load(args.protocol))
    elif args.command == "issue":
        result = issue_forecasts(
            args.root, args.panel, _load(args.packet), _load(args.predictions) if args.predictions else None
        )
    elif args.command == "settle":
        rows = [json.loads(line) for line in args.observations.read_text().splitlines() if line.strip()]
        result = settle_forecasts(args.root, args.panel, rows)
    else:
        result = score_study(args.root, args.panel)
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
