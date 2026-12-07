"""Private fixed-ID advertised-ask monitoring; never qualifies old contracts or trains a model."""

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_NAMES = (
    "gpu_native_ask_monitor.py",
    "gpu_native_ask_cohort.json",
    "gpu_native_ask_protocol.json",
    "modal_gpu_native_ask.py",
)


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("UTC offset required")
    return result.astimezone(UTC)


def clock():
    return datetime.now(UTC)


def definition():
    protocol = json.loads((HERE / "gpu_native_ask_protocol.json").read_text())
    cohort = json.loads((HERE / "gpu_native_ask_cohort.json").read_text())
    if sha(HERE / "gpu_native_ask_cohort.json") != protocol["cohort_sha256"]:
        raise ValueError("Frozen metadata cohort changed")
    if (
        len(cohort["identities"]) != 7
        or len({item["monitor_key"] for item in cohort["identities"]}) != 7
        or sum(item["provider"] == "lium" for item in cohort["identities"]) != 6
        or sum(item["provider"] == "azure" for item in cohort["identities"]) != 1
    ):
        raise ValueError("Exactly six fixed Lium IDs and one Azure meter are required")
    return protocol, cohort


def cost_proof(protocol):
    policy = protocol["resource_policy"]
    rate = Decimal(policy["cpu_usd_per_core_second"]) + 2 * Decimal(policy["memory_usd_per_gib_second"])
    compute = policy["max_invocations"] * policy["aggregate_equivalent_billable_seconds_per_invocation"] * rate
    # Conservative full-cap storage for 70 days, rather than assuming gradual growth.
    storage = (
        Decimal(policy["max_stored_bytes"])
        / 1024**3
        * Decimal(70)
        / 30
        * Decimal(policy["storage_usd_per_gib_month_ceiling"])
    )
    total = compute + storage + Decimal(policy["archive_administration_usd"])
    if total > Decimal(policy["reserved_usd"]):
        raise ValueError("Native monitor exceeds its separate two-dollar reserve")
    return {
        "compute_upper_usd": str(compute),
        "storage_upper_usd": str(storage),
        "total_upper_usd": str(total),
        "reserved_usd": policy["reserved_usd"],
        "invoice_usd": None,
    }


def _write(root, relative, value, maximum):
    path = root / relative
    body = encoded(value) + b"\n"
    # Each file is bounded; seven fixed identities keep each action well below
    # its reserved512KiB, including a small self-recorded commit receipt.
    if (
        len(body) > min(maximum, 128 * 1024)
        or stored_bytes(root) + len(body) > definition()[0]["resource_policy"]["max_stored_bytes"]
    ):
        raise ValueError("Native monitor storage quota exceeded")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(body)
    return path


def stored_bytes(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) if root.exists() else 0


def _read(path, maximum=16 * 1024**2):
    if path.stat().st_size > maximum:
        raise ValueError("Bounded input file too large")
    return json.loads(path.read_bytes())


def initialize(root, history, *, now=None):
    now = now or clock()
    protocol, cohort = definition()
    if now.tzinfo is None or now >= datetime.combine(date.fromisoformat(protocol["origin_start"]), time(), UTC):
        raise ValueError("Monitor lock must precede Dec8 UTC")
    if (root / "monitor-lock.json").exists():
        load_lock(root, history)
        return {"status": "already_locked", "monitor_lock_sha256": sha(root / "monitor-lock.json")}
    history_lock = _read(history / "history-lock.json")
    if history_lock["policy"]["schema_version"] != protocol["history_schema_version"]:
        raise ValueError("Only separately locked provider-history-v3 is accepted")
    if stamp(history_lock["created_at"]) > now or stamp(history_lock["created_at"]).date() >= date(2026, 12, 8):
        raise ValueError("History source lock must already exist before Dec8")
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a fresh separate monitor root")
    root.mkdir(parents=True, exist_ok=True)
    lock = {
        "schema_version": "gpu-native-ask-lock-v1",
        "created_at": now.isoformat(),
        "protocol": protocol,
        "cohort": cohort,
        "source_sha256": {name: sha(HERE / name) for name in SOURCE_NAMES},
        "history_lock_sha256": sha(history / "history-lock.json"),
        "history_source_hashes": history_lock["source_hashes"],
        "cost_proof": cost_proof(protocol),
        "old_panel_modified": False,
    }
    _write(root, "monitor-lock.json", lock, 128 * 1024)
    return {
        "status": "locked",
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "cost_proof": lock["cost_proof"],
    }


def load_lock(root, history):
    lock = _read(root / "monitor-lock.json")
    protocol, cohort = definition()
    if lock["protocol"] != protocol or lock["cohort"] != cohort:
        raise ValueError("Native monitor definition changed after lock")
    if lock["source_sha256"] != {name: sha(HERE / name) for name in SOURCE_NAMES}:
        raise ValueError("Native monitor implementation changed after lock")
    if lock["history_lock_sha256"] != sha(history / "history-lock.json"):
        raise ValueError("Independent provider-history lock changed")
    return lock


def _within(path, parent):
    resolved = path.resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise ValueError("Source artifact escaped the dedicated history day")
    return resolved


def _native_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("Boolean cannot be a price")
    if isinstance(value, str) and len(value) > 256:
        raise ValueError("Native price text exceeds the retained source bound")
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Native price is not numeric") from error
    if (
        not number.is_finite()
        or number <= 0
        or number > Decimal("1000000000")
        or number.adjusted() < -300
    ):
        raise ValueError("Native price must be finite, positive and bounded")
    return format(number, "f")


def _validate_row(row, item, capture, directory, target, cutoff, cache):
    if row["identity"] != item["identity"] or row["source_version"] != "provider-direct-quotes-v2":
        raise ValueError("identity_or_source_version_changed")
    if row.get("native_quote_candidate") is not True or row.get("native_quality_reasons"):
        raise ValueError("source_candidate_quality_failed")
    observed = stamp(row["observed_at"])
    available = stamp(row["available_at"])
    if observed.date() != target or not time(17) <= observed.time() < time(19):
        raise ValueError("quote_outside_target_window")
    if available != observed or stamp(row["first_observed_at"]) != observed or available > cutoff:
        raise ValueError("capture_not_available_by_cutoff")
    matches = [receipt for receipt in capture["receipts"] if receipt.get("body_sha256") == row["raw_body_sha256"]]
    if len(matches) != 1:
        raise ValueError("missing_or_conflicting_source_receipt")
    receipt = matches[0]
    requested = stamp(receipt["requested_at"])
    if (
        receipt["complete"] is not True
        or receipt["http_status"] != 200
        or stamp(receipt["observed_at"]) != observed
        or requested > observed
        or receipt["decoded_body_sha256"] != row["decoded_body_sha256"]
        or stamp(capture["completed_at"]) < observed
    ):
        raise ValueError("source_receipt_failed")
    key = row["decoded_body_sha256"]
    # Cache parsing only. Every row must independently bind its declared paths
    # and bytes, including rows sharing a decoded response with an earlier row.
    raw = _within(directory / row["raw_file"], directory)
    decoded = _within(directory / row["decoded_file"], directory)
    if raw.stat().st_size > 4_000_000 or decoded.stat().st_size > 4_000_000:
        raise ValueError("source_body_overflow")
    if sha(raw) != row["raw_body_sha256"] or sha(decoded) != key:
        raise ValueError("source_body_hash_mismatch")
    if key not in cache:
        cache[key] = _read(decoded)
    payload = cache[key]
    native = payload
    for piece in row["content_pointer"].strip("/").split("/"):
        native = native[int(piece)] if isinstance(native, list) else native[piece]
    if digest(native) != row["content_sha256"] or native != row["native_record"]:
        raise ValueError("source_record_hash_mismatch")
    price = _native_number(row["native_price"])
    if row["provider"] == "lium":
        age = (observed - stamp(row["source_generated_at"])).total_seconds()
        if (
            not 0 <= age <= 900
            or payload["generated_at"] != row["source_generated_at"]
            or payload.get("stale") is True
        ):
            raise ValueError("stale_or_unbound_snapshot")
        if (
            payload.get("currency") not in (None, "USD")
            or payload.get("currencyCode") not in (None, "USD")
            or payload.get("unit") not in (None, "USD per GPU-hour", "USD/GPU-hour")
        ):
            raise ValueError("source_unit_or_currency_changed")
        if (
            payload["count"] != len(payload["nodes"])
            or sum(node.get("id") == item["node_id"] for node in payload["nodes"]) != 1
        ):
            raise ValueError("native_inventory_or_id_conflict")
        if native["available_now"] is not True or type(native["available_gpu_count"]) is not int:
            raise ValueError("availability_unknown_or_unavailable")
        if not (
            item["identity"]["minimum_rentable_gpu_count"]
            <= native["available_gpu_count"]
            <= item["identity"]["gpu_count"]
        ):
            raise ValueError("availability_outside_allocation_bounds")
        if native["id"] != item["node_id"] or _native_number(native["price_per_gpu_hour"]) != price:
            raise ValueError("native_id_or_price_mismatch")
        if (
            native.get("price_per_node_hour") is not None
            and Decimal(_native_number(native["price_per_node_hour"]))
            != Decimal(price) * item["identity"]["gpu_count"]
        ):
            raise ValueError("native_node_and_gpu_price_mismatch")
        for native_key, identity_key in (
            ("gpu_model", "gpu_model"),
            ("gpu_memory_gb", "gpu_memory_gb"),
            ("gpu_count", "gpu_count"),
            ("min_rentable_gpu_count", "minimum_rentable_gpu_count"),
            ("tier", "tier"),
            ("country_code", "country_code"),
            ("region", "region"),
            ("city", "city"),
        ):
            if native.get(native_key) != item["identity"][identity_key]:
                raise ValueError("native_identity_changed")
        if {key: native.get(key) for key in item["identity"]["resources"]} != item["identity"]["resources"]:
            raise ValueError("native_bundle_changed")
        if row["currency"] != "USD" or row["native_unit"] != "USD/GPU-hour":
            raise ValueError("native_unit_changed")
    else:
        if capture.get("azure_pages_complete") is not True or row.get("native_on_demand_candidate") is not True:
            raise ValueError("azure_source_incomplete_or_nonbase")
        if (
            native["meterId"] != item["identity"]["meter_id"]
            or native["unitOfMeasure"] != "1 Hour"
            or _native_number(native["retailPrice"]) != price
            or _native_number(native["unitPrice"]) != price
        ):
            raise ValueError("azure_native_meter_or_unit_mismatch")
        if (
            native["currencyCode"] != "USD"
            or native["type"] != "Consumption"
            or native["isPrimaryMeterRegion"] is not True
        ):
            raise ValueError("azure_native_currency_or_terms_changed")
        for native_key, identity_key in (
            ("productId", "product_id"),
            ("skuId", "sku_id"),
            ("meterName", "meter_name"),
            ("skuName", "sku_name"),
            ("armSkuName", "instance"),
            ("productName", "product_name"),
            ("armRegionName", "region"),
            ("tierMinimumUnits", "tier_minimum_units"),
        ):
            if native[native_key] != item["identity"][identity_key]:
                raise ValueError("azure_native_identity_changed")
        if (
            native.get("serviceName") != "Virtual Machines"
            or native.get("reservationTerm")
            or type(native.get("tierMinimumUnits")) not in (int, float)
        ):
            raise ValueError("azure_native_service_or_commitment_changed")
        if (
            stamp(native["effectiveStartDate"]) > observed
            or native.get("effectiveEndDate") and stamp(native["effectiveEndDate"]) < observed
        ):
            raise ValueError("azure_price_not_effective_at_observation")
    return {
        "monitor_key": item["monitor_key"],
        "group": item["group"],
        "status": "observed",
        "native_price": price,
        "native_unit": item["native_unit"],
        "currency": "USD",
        "observed_at": observed.isoformat(),
        "available_at": available.isoformat(),
        "raw_body_sha256": row["raw_body_sha256"],
        "decoded_body_sha256": key,
        "source_record_sha256": row["content_sha256"],
        "source_requested_at": requested.isoformat(),
        "source_generated_at": row.get("source_generated_at"),
        "source_last_node_verified_at": row.get("source_last_node_verified_at"),
        "capture_started_at": capture.get("started_at"),
        "capture_completed_at": capture["completed_at"],
        "contract_interpretation": item["contract_interpretation"],
    }


def observations(history, day, lock):
    """Read only one committed v3 day; source failures never become zero or filled prices."""
    target = date.fromisoformat(day)
    cutoff = datetime.combine(target, time(19), UTC)
    items = lock["cohort"]["identities"]

    def missing(reason):
        return [
            {"monitor_key": item["monitor_key"], "group": item["group"], "status": "missing", "reason": reason}
            for item in items
        ]

    try:
        day_root = history / "days" / day
        reservation = _read(day_root / "reservation.json")
        if reservation["history_lock_sha256"] != lock["history_lock_sha256"]:
            raise ValueError("day_reservation_source_lock_mismatch")
        outcome = _read(day_root / "outcome.json")
        directory = _within(Path(outcome["capture_dir"]), day_root / "source")
        capture_path = directory / "capture.json"
        capture = _read(capture_path)
        if capture["source_version"] != "provider-direct-quotes-v2" or stamp(capture["completed_at"]) > cutoff:
            raise ValueError("capture_incomplete_or_late")
        candidates = directory / "quote-candidates.jsonl"
        if candidates.stat().st_size > lock["protocol"]["resource_policy"]["max_input_file_bytes"]:
            raise ValueError("candidate_input_overflow")
        rows = [json.loads(line) for line in candidates.read_text().splitlines() if line]
        if len(rows) != capture["candidate_rows"]:
            raise ValueError("candidate_inventory_count_changed")
        result, cache = [], {}
        for item in items:
            matches = [
                row
                for row in rows
                if row.get("provider") == item["provider"]
                and (
                    row.get("node_id") == item["node_id"]
                    if item["provider"] == "lium"
                    else row.get("identity", {}).get("meter_id") == item["identity"]["meter_id"]
                )
            ]
            if len(matches) != 1:
                result.append(
                    {
                        "monitor_key": item["monitor_key"],
                        "group": item["group"],
                        "status": "missing",
                        "reason": "node_or_meter_absent" if not matches else "conflicting_duplicate_id",
                    }
                )
                continue
            try:
                result.append(_validate_row(matches[0], item, capture, directory, target, cutoff, cache))
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
                result.append(
                    {
                        "monitor_key": item["monitor_key"],
                        "group": item["group"],
                        "status": "missing",
                        "reason": str(error)[:160] if isinstance(error, ValueError) else type(error).__name__,
                    }
                )
        return {
            "rows": result,
            "capture_sha256": sha(capture_path),
            "candidates_sha256": sha(candidates),
            "outcome_sha256": sha(day_root / "outcome.json"),
            "reservation_sha256": sha(day_root / "reservation.json"),
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {
            "rows": missing(str(error)[:160] if isinstance(error, ValueError) else type(error).__name__),
            "source_failure": type(error).__name__,
        }


def _save_record(root, relative, value, maximum):
    value["record_sha256"] = digest(value)
    return _write(root, relative, value, maximum)


def _verified(path):
    value = _read(path)
    if value["record_sha256"] != digest({k: v for k, v in value.items() if k != "record_sha256"}):
        raise ValueError("Immutable monitor record changed")
    return value


def _issue(root, history, lock, now, get_clock, maximum):
    if not date(2026, 12, 8) <= now.date() <= date(2027, 1, 31) or not time(19, 30) <= now.time() < time(19, 35):
        return {"status": "rejected", "reason": "outside_issuance_slot_no_backfill"}
    packet = {
        "origin_date": now.date().isoformat(),
        "cutoff_at": datetime.combine(now.date(), time(19), UTC).isoformat(),
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "evidence_events": [],
        **observations(history, now.date().isoformat(), lock),
    }
    packet_path = _save_record(root, "packets/" + now.date().isoformat() + ".json", packet, maximum)
    issued = get_clock()
    if issued.tzinfo is None:
        raise ValueError("Issuance clock requires a UTC offset")
    issued = issued.astimezone(UTC)
    if issued < now:
        return {"status": "rejected", "reason": "issuance_clock_moved_backwards", "packet_sha256": sha(packet_path)}
    if issued.date() != now.date() or issued.time() >= time(20):
        return {"status": "rejected", "reason": "issuance_deadline_passed", "packet_sha256": sha(packet_path)}
    forecasts = []
    for row in packet["rows"]:
        value = float(row["native_price"]) if row["status"] == "observed" else None
        forecasts.append(
            {
                "monitor_key": row["monitor_key"],
                "group": row["group"],
                "status": "issued" if value is not None else "abstained",
                "failure": None if value is not None else row["reason"],
                "P": [value, value, value] if value is not None else None,
                "NQ": {
                    "executed_algorithm": "P",
                    "trained": False,
                    "fallback_reasons": ["numerical_fit_scope_not_reviewed", "fewer_than_56_history_days"],
                    "quantiles": [value, value, value] if value is not None else None,
                },
            }
        )
    batch = {
        "origin_date": now.date().isoformat(),
        "target_date": (now.date() + timedelta(days=7)).isoformat(),
        "issued_at": issued.isoformat(),
        "packet_sha256": sha(packet_path),
        "forecasts": forecasts,
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "forecast_model_trained": False,
    }
    path = _save_record(root, "forecasts/" + now.date().isoformat() + ".json", batch, maximum)
    completed = get_clock()
    if completed.tzinfo is None:
        raise ValueError("Forecast completion clock requires a UTC offset")
    completed = completed.astimezone(UTC)
    if completed < issued or completed.date() != now.date() or completed.time() >= time(20):
        return {
            "status": "rejected",
            "reason": "forecast_record_completion_outside_deadline",
            "batch_sha256": sha(path),
            "forecast_record_completed_at": completed.isoformat(),
            "eligible_for_scoring": False,
        }
    return {
        "status": "issued",
        "batch_sha256": sha(path),
        "forecast_record_completed_at": completed.isoformat(),
        "issued": sum(r["status"] == "issued" for r in forecasts),
        "abstained": sum(r["status"] == "abstained" for r in forecasts),
    }


def _settle(root, history, lock, now, maximum):
    if not time(0, 30) <= now.time() < time(0, 35):
        return {"status": "rejected", "reason": "outside_settlement_slot"}
    target = now.date() - timedelta(days=1)
    origin = target - timedelta(days=7)
    if not date(2026, 12, 8) <= origin <= date(2027, 1, 31):
        return {"status": "no_matured_target_due"}
    truth = observations(history, target.isoformat(), lock)
    forecast_path = root / "forecasts" / (origin.isoformat() + ".json")
    forecasts = {}
    forecast_exclusion = None
    forecast_issued_at = None
    if forecast_path.exists():
        issue_root = root / "actions" / origin.isoformat() / "issue"
        outcome_path, commit_path = issue_root / "outcome.json", issue_root / "commit-receipt.json"
        issue_outcome = _verified(outcome_path) if outcome_path.exists() else {}
        commit = _verified(commit_path) if commit_path.exists() else {}
        if commit.get("status") != "eligible":
            forecast_exclusion = "successful_timely_commit_not_verified"
        elif issue_outcome["status"] != "issued":
            forecast_exclusion = "issue_outcome_not_eligible"
        elif issue_outcome["batch_sha256"] != sha(forecast_path) or commit["batch_sha256"] != sha(forecast_path):
            raise ValueError("Forecast differs from its immutable issuance outcome")
        if forecast_exclusion is None:
            batch = _verified(forecast_path)
            packet_path = root / "packets" / (origin.isoformat() + ".json")
            _verified(packet_path)
            if batch["packet_sha256"] != sha(packet_path) or batch["monitor_lock_sha256"] != sha(
                root / "monitor-lock.json"
            ):
                raise ValueError("Forecast input/lock changed")
            if (
                stamp(batch["issued_at"]).date() != origin
                or not time(19, 30) <= stamp(batch["issued_at"]).time() < time(20)
                or batch["origin_date"] != origin.isoformat()
                or batch["target_date"] != target.isoformat()
            ):
                raise ValueError("Late forecast cannot be scored")
            completed = stamp(issue_outcome["forecast_record_completed_at"])
            committed = stamp(commit["observed_commit_completed_at"])
            if not stamp(batch["issued_at"]) <= completed <= committed < datetime.combine(origin, time(20), UTC):
                raise ValueError("Forecast completion was late or moved backwards")
            forecasts = {row["monitor_key"]: row for row in batch["forecasts"]}
            forecast_issued_at = batch["issued_at"]
    results = []
    for row in truth["rows"]:
        prediction = forecasts.get(row["monitor_key"], {}).get("P")
        result = {**row, "forecast_present": prediction is not None, "pinball": None, "median_absolute_error": None}
        if prediction is not None and row["status"] == "observed":
            value = float(row["native_price"])
            if len(prediction) != 3 or not all(math.isfinite(v) and v > 0 for v in prediction):
                raise ValueError("Invalid immutable persistence forecast")
            result.update(
                pinball=sum(
                    q * (value - p) if value >= p else (1 - q) * (p - value)
                    for q, p in zip((0.1, 0.5, 0.9), prediction, strict=True)
                )
                / 3,
                median_absolute_error=abs(value - prediction[1]),
            )
        results.append(result)
    settlement = {
        "origin_date": origin.isoformat(),
        "target_date": target.isoformat(),
        "settled_at": now.isoformat(),
        "label_matured_at": datetime.combine(now.date(), time(), UTC).isoformat(),
        "rows": results,
        "source_provenance": {key: value for key, value in truth.items() if key != "rows"},
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "forecast_file_sha256": sha(forecast_path) if forecast_path.exists() else None,
        "forecast_issued_at": forecast_issued_at,
        "forecast_exclusion_reason": forecast_exclusion,
        "missing_truth_is_final_for_this_first_vintage": True,
        "superiority_claim_supported": False,
    }
    path = _save_record(root, "settlements/" + target.isoformat() + ".json", settlement, maximum)
    return {
        "status": "settled",
        "settlement_sha256": sha(path),
        "paired_observed": sum(r["pinball"] is not None for r in results),
        "missing_truth": sum(r["status"] != "observed" for r in results),
    }


def execute(root, history, action, *, get_clock=clock):
    """Reserve once before reading sources; immutable failures block retries and late backfill."""
    if action not in {"issue", "settle"}:
        raise ValueError("Choose issue or settle")
    now = get_clock()
    if now.tzinfo is None:
        raise ValueError("Worker clock requires a UTC offset")
    now = now.astimezone(UTC)
    protocol = definition()[0]
    if now >= stamp(protocol["stop_utc"]):
        return {"status": "stopped", "retention": protocol["resource_policy"]["retention"], "evidence_deleted": False}
    if now.date() < date(2026, 12, 8):
        return {"status": "not_started"}
    maximum = protocol["resource_policy"]["max_bytes_per_action"]
    action_root = "actions/" + now.date().isoformat() + "/" + action
    reservation = root / action_root / "reservation.json"
    if reservation.exists():
        return {"status": "already_reserved_no_retry", "day": now.date().isoformat(), "action": action}
    count = len(list((root / "actions").glob("*/*/reservation.json")))
    if count + 2 >= protocol["resource_policy"]["max_invocations"]:
        return {"status": "stopped", "reason": "invocation_cap", "evidence_deleted": False}
    if stored_bytes(root) + maximum > protocol["resource_policy"]["max_stored_bytes"] - 1024**2:
        return {"status": "stopped", "reason": "storage_cap", "evidence_deleted": False}
    _write(
        root,
        action_root + "/reservation.json",
        {
            "reserved_at": now.isoformat(),
            "action": action,
            "compute_upper_usd": str(Decimal("600") * (Decimal("0.0000131") + 2 * Decimal("0.00000222"))),
            "retry_allowed": False,
        },
        maximum,
    )
    try:
        lock = load_lock(root, history)
        result = (
            _issue(root, history, lock, now, get_clock, maximum)
            if action == "issue"
            else _settle(root, history, lock, now, maximum)
        )
    except Exception as error:
        result = {"status": "failed", "error": type(error).__name__, "reason": str(error)[:200]}
    result.update(action=action, day=now.date().isoformat())
    _save_record(root, action_root + "/outcome.json", result, maximum)
    return result


def record_issue_commit(root, result, observed):
    """Record operational evidence of the first successful durable forecast write."""
    if result.get("status") != "issued":
        return result
    completed = observed.astimezone(UTC) if observed.tzinfo is not None else None
    origin = date.fromisoformat(result["day"])
    previous = stamp(result["forecast_record_completed_at"])
    eligible = completed is not None and previous <= completed < datetime.combine(origin, time(20), UTC)
    maximum = definition()[0]["resource_policy"]["max_bytes_per_action"]
    record = {
        "status": "eligible" if eligible else "ineligible",
        "reason": None if eligible else "observable_late_or_regressed_persistence_commit",
        "day": result["day"],
        "observed_commit_completed_at": observed.isoformat(),
        "batch_sha256": result["batch_sha256"],
        "eligible_for_scoring": eligible,
        "evidence_scope": "Worker self-recorded first successful volume.commit completion; no external clock attestation.",
    }
    path = _save_record(root, "actions/" + result["day"] + "/issue/commit-receipt.json", record, maximum)
    return {
        **result,
        "status": "issued" if eligible else "rejected",
        "reason": record["reason"],
        "eligible_for_scoring": eligible,
        "commit_receipt_sha256": sha(path),
    }


def completed_hash_event(root, history, result, function_call_id):
    """Build a hash-only payload for independently timestamped worker logs."""
    lock = load_lock(root, history)
    action, day = result["action"], result["day"]
    event = {
        "event": "native_ask_" + action + "_hashes_v1",
        "protocol_sha256": sha(HERE / "gpu_native_ask_protocol.json"),
        "cohort_sha256": sha(HERE / "gpu_native_ask_cohort.json"),
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "history_lock_sha256": lock["history_lock_sha256"],
        "function_call_id": function_call_id,
    }
    if action == "issue" and result["status"] == "issued" and result.get("eligible_for_scoring") is True:
        batch_path = root / "forecasts" / (day + ".json")
        batch = _verified(batch_path)
        packet_path = root / "packets" / (day + ".json")
        _verified(packet_path)
        receipt = _verified(root / "actions" / day / "issue/commit-receipt.json")
        if (
            receipt["status"] != "eligible"
            or receipt["batch_sha256"] != sha(batch_path)
            or result["batch_sha256"] != sha(batch_path)
            or batch["packet_sha256"] != sha(packet_path)
        ):
            raise ValueError("The completed issuance hash event is not bound to committed artifacts")
        event.update(
            forecast_batch_sha256=sha(batch_path),
            feature_packet_sha256=sha(packet_path),
            issued_at=batch["issued_at"],
        )
    elif action == "settle" and result["status"] == "settled":
        target = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        settlement_path = root / "settlements" / (target + ".json")
        settlement = _verified(settlement_path)
        if result["settlement_sha256"] != sha(settlement_path):
            raise ValueError("The completed settlement hash event changed")
        packet_path = root / "packets" / (settlement["origin_date"] + ".json")
        event.update(
            settlement_batch_sha256=sha(settlement_path),
            forecast_batch_sha256=settlement["forecast_file_sha256"],
            feature_packet_sha256=sha(packet_path) if packet_path.exists() else None,
            issued_at=settlement["forecast_issued_at"],
            source_artifact_sha256={
                key: value for key, value in settlement["source_provenance"].items() if key.endswith("_sha256")
            },
        )
    else:
        raise ValueError("Hash events require a completed settlement or eligible committed issuance")
    return event


def retain_hash_log_event(root, result, event):
    """Retain the exact successfully flushed payload; printed clocks alone prove no vintage."""
    record = {
        "event_payload": event,
        "evidence_scope": "Compare this exact payload with independently retained Modal server log timestamps. issued_at is self-recorded; this receipt alone does not establish external timing or historical source availability.",
    }
    maximum = definition()[0]["resource_policy"]["max_bytes_per_action"]
    return _save_record(
        root, "actions/" + result["day"] + "/" + result["action"] + "/hash-log-event.json", record, maximum
    )


def status(root, history, *, now=None):
    now = now or clock()
    protocol = definition()[0]
    if not (root / "monitor-lock.json").exists():
        return {"status": "not_initialized", "source_HTTP_requests": 0, "models_called": 0}
    load_lock(root, history)
    forecasts = [_verified(path) for path in sorted((root / "forecasts").glob("*.json"))]
    settlements = [_verified(path) for path in sorted((root / "settlements").glob("*.json"))]
    groups = []
    for group, identities, unit in (
        ("lium_primary", 6, "USD/GPU-hour"),
        ("azure_list_control", 1, "USD/VM-meter-hour"),
    ):
        rows = [row for settlement in settlements for row in settlement["rows"] if row["group"] == group]
        paired = [row for row in rows if row["pinball"] is not None]
        final = now >= stamp(protocol["final_analysis_after"])
        groups.append(
            {
                "group": group,
                "unit": unit,
                "fixed_identity_count": identities,
                "full_origin_identity_denominator": 55 * identities,
                "emitted": sum(
                    row["status"] == "issued" and row["group"] == group
                    for batch in forecasts
                    for row in batch["forecasts"]
                ),
                "matured_targets_recorded": len(rows),
                "paired_available_targets": len(paired),
                "missing_truth": sum(row["status"] != "observed" for row in rows),
                "mean_pinball": sum(row["pinball"] for row in paired) / len(paired) if final and paired else None,
                "NQ_fitted_forecasts": 0,
                "score_scope": "Conditional on paired observed origins and targets.",
            }
        )
    return {
        "status": "stopped" if now >= stamp(protocol["stop_utc"]) else "locked",
        "groups": groups,
        "monitor_lock_sha256": sha(root / "monitor-lock.json"),
        "action_reservations": len(list((root / "actions").glob("*/*/reservation.json"))),
        "stored_bytes": stored_bytes(root),
        "cost_proof": cost_proof(protocol),
        "retention": protocol["resource_policy"]["retention"],
        "no_automatic_deletion": True,
        "social_or_trained_forecast_superiority_supported": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--history-root", type=Path, required=True)
    parser.add_argument("--action", choices=("initialize", "issue", "settle", "status"), required=True)
    args = parser.parse_args()
    result = {"initialize": initialize, "status": status}.get(
        args.action, lambda root, history: execute(root, history, args.action)
    )(args.root, args.history_root)
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
