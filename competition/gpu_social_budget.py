"""Reserve external API credits through a locked, append-only budget journal.

Modal callers must commit the reservation before making an external request.
"""

import argparse
import fcntl
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from competition.gpu_evidence_coverage import canonical_digest

STUDY_ID = "halo-social-forecast-v1"
DEFAULT_CONFIG = MappingProxyType(
    {
        "lifetime_cap": 5825,
        "study_lifetime_cap": 6000,
        "initial_intake_conservative_debit": 175,
        "daily_cap": 40,
        "max_reservation_credits": 20,
        "max_calls_per_reservation": 4,
        "stop_at": "2027-08-12T00:00:00+00:00",
    }
)


class BudgetLimitError(ValueError):
    """A requested reservation exceeds the frozen gross-credit limit."""


class BudgetBlockedError(ValueError):
    """An overrun or expired collection window prevents new external requests."""


def _clock() -> datetime:
    return datetime.now(UTC)


def _stamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("budget_timestamp_requires_timezone")
    return stamp.astimezone(UTC)


def _integer(value, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(name + "_requires_nonnegative_integer" if not positive else name + "_requires_positive_integer")
    return value


def _reservation_id(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", value):
        raise ValueError("reservation_id_requires_safe_unique_identifier")


def resolve_budget_config(config: dict | None = None) -> dict:
    """Resolve fixed limits, allowing only stricter caps and an earlier stop date."""
    if config is None:
        config = {}
    if not isinstance(config, dict) or not set(config) <= DEFAULT_CONFIG.keys():
        raise ValueError("budget_config_contains_unknown_fields")
    resolved = {**DEFAULT_CONFIG, **config}
    for name in ("study_lifetime_cap", "initial_intake_conservative_debit"):
        if resolved[name] != DEFAULT_CONFIG[name] or type(resolved[name]) is not int:
            raise ValueError("budget_initial_study_accounting_is_fixed:" + name)
    for name in ("lifetime_cap", "daily_cap", "max_reservation_credits", "max_calls_per_reservation"):
        if _integer(resolved[name], name, positive=True) > DEFAULT_CONFIG[name]:
            raise ValueError("budget_config_exceeds_hard_cap:" + name)
    stop = _stamp(resolved["stop_at"])
    if stop > _stamp(DEFAULT_CONFIG["stop_at"]):
        raise ValueError("budget_stop_exceeds_hard_deadline")
    resolved["stop_at"] = stop.isoformat()
    return resolved


def _directory(root: Path) -> Path:
    return root / STUDY_ID / "external-budget"


@contextmanager
def _locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory / ".ledger.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("budget_record_has_duplicate_json_key")
        result[name] = value
    return result


def _read(directory: Path, now: datetime) -> list[dict]:
    records, previous, last_at = [], None, None
    for sequence, path in enumerate(sorted(directory.glob("record-*.json"))):
        if path.name != f"record-{sequence:012d}.json":
            raise ValueError("budget_journal_sequence_gap_or_invalid_filename")
        record = json.loads(path.read_text(), object_pairs_hook=_unique_object)
        expected = canonical_digest({name: value for name, value in record.items() if name != "record_sha256"})
        occurred = _stamp(record["occurred_at"])
        if (
            record.get("schema_version") != 1
            or record.get("sequence") != sequence
            or record.get("previous_sha256") != previous
            or record.get("record_sha256") != expected
            or occurred > now
            or (last_at is not None and occurred < last_at)
        ):
            raise ValueError("budget_journal_hash_chain_or_clock_invalid")
        previous, last_at = expected, occurred
        records.append(record)
    return records


def _append(directory: Path, records: list[dict], kind: str, payload: dict, now: datetime) -> dict:
    record = {
        "schema_version": 1,
        "sequence": len(records),
        "previous_sha256": records[-1]["record_sha256"] if records else None,
        "occurred_at": now.isoformat(),
        "kind": kind,
        "payload": payload,
    }
    record["record_sha256"] = canonical_digest(record)
    path = directory / f"record-{len(records):012d}.json"
    with path.open("x") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    records.append(record)
    return record


def _replay(records: list[dict]) -> tuple[dict | None, dict, bool]:
    config, reservations, blocked = None, {}, False
    for index, record in enumerate(records):
        kind, payload = record["kind"], record["payload"]
        if index == 0:
            if kind != "initialize" or payload.get("study_id") != STUDY_ID:
                raise ValueError("budget_journal_requires_initial_configuration")
            config = resolve_budget_config(payload["config"])
            if payload.get("config_sha256") != canonical_digest(config):
                raise ValueError("budget_configuration_hash_invalid")
            continue
        identifier = payload.get("reservation_id")
        _reservation_id(identifier)
        if kind == "reserve":
            if identifier in reservations:
                raise ValueError("budget_journal_contains_duplicate_reservation")
            credits = _integer(payload.get("credits"), "credits", positive=True)
            calls = _integer(payload.get("calls"), "calls", positive=True)
            if credits > config["max_reservation_credits"] or calls > config["max_calls_per_reservation"]:
                raise ValueError("budget_journal_reservation_exceeds_frozen_caps")
            if blocked or _stamp(record["occurred_at"]) >= _stamp(config["stop_at"]):
                raise ValueError("budget_journal_reservation_after_stop_or_overrun")
            charges = [
                (value["utc_day"], value["actual_credits"] if value["status"] in ("completed", "overrun") else value["credits"])
                for value in reservations.values()
            ]
            if sum(value for _, value in charges) + credits > config["lifetime_cap"] or sum(
                value for day, value in charges if day == _stamp(record["occurred_at"]).date().isoformat()
            ) + credits > config["daily_cap"]:
                raise ValueError("budget_journal_historical_reservation_exceeds_credit_caps")
            reservations[identifier] = {
                **payload,
                "created_at": record["occurred_at"],
                "utc_day": _stamp(record["occurred_at"]).date().isoformat(),
                "status": "reserved",
                "actual_credits": None,
                "refund_credits": 0,
                "request_ids": [],
                "reservation_record_sha256": record["record_sha256"],
            }
        elif kind in ("unresolved", "completed", "overrun"):
            if identifier not in reservations or reservations[identifier]["status"] in ("completed", "overrun"):
                raise ValueError("budget_journal_settlement_order_invalid")
            actual = payload.get("actual_credits")
            if actual is not None:
                _integer(actual, "actual_credits")
            if kind != "unresolved" and actual is None:
                raise ValueError("budget_journal_completed_charge_missing")
            if (kind == "overrun") != (actual is not None and actual > reservations[identifier]["credits"]):
                raise ValueError("budget_journal_overrun_classification_invalid")
            _integer(payload.get("refund_credits"), "refund_credits")
            reservations[identifier].update(payload)
            reservations[identifier]["status"] = kind
            blocked = blocked or kind == "overrun"
        else:
            raise ValueError("budget_journal_event_kind_invalid")
    return config, reservations, blocked


def _snapshot(records: list[dict], now: datetime, *, identifier: str | None = None) -> dict:
    config, reservations, blocked = _replay(records)
    config = config or resolve_budget_config()
    daily, confirmed, held, refunds = {}, 0, 0, 0
    for reservation in reservations.values():
        completed = reservation["status"] in ("completed", "overrun")
        credits = reservation["actual_credits"] if completed else reservation["credits"]
        confirmed += credits if completed else 0
        held += 0 if completed else credits
        refunds += reservation["refund_credits"]
        daily[reservation["utc_day"]] = daily.get(reservation["utc_day"], 0) + credits
    today = now.date().isoformat()
    result = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "ledger_scope": "prospective_external_calls",
        "initialized": bool(records),
        "config": config,
        "as_of_utc": now.isoformat(),
        "blocked": blocked,
        "stopped": now >= _stamp(config["stop_at"]),
        "call_authorized": False,
        "gross_accounted_credits": confirmed + held,
        "initial_intake_conservative_debit": config["initial_intake_conservative_debit"],
        "total_study_committed_credits": config["initial_intake_conservative_debit"] + confirmed + held,
        "total_study_lifetime_cap": config["study_lifetime_cap"],
        "confirmed_gross_credits": confirmed,
        "unresolved_reserved_credits": held,
        "reported_refund_credits": refunds,
        "today_gross_accounted_credits": daily.get(today, 0),
        "remaining_lifetime_credits": max(0, config["lifetime_cap"] - confirmed - held),
        "remaining_today_credits": max(0, config["daily_cap"] - daily.get(today, 0)),
        "daily_gross_accounted_credits": dict(sorted(daily.items())),
        "reservations": len(reservations),
        "open_reservations": sorted(
            key for key, value in reservations.items() if value["status"] in ("reserved", "unresolved")
        ),
        "journal_records": len(records),
        "journal_head_sha256": records[-1]["record_sha256"] if records else None,
    }
    if identifier is not None:
        if identifier not in reservations:
            raise ValueError("reservation_id_not_found")
        result["reservation"] = reservations[identifier]
    return result


def reserve(
    root: Path,
    reservation_id: str,
    credits: int,
    calls: int,
    config: dict | None = None,
    request_sha256: str | None = None,
) -> dict:
    """Atomically reserve gross credits once; only a fresh successful reservation authorizes calls."""
    _reservation_id(reservation_id)
    _integer(credits, "credits", positive=True)
    _integer(calls, "calls", positive=True)
    if request_sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", request_sha256):
        raise ValueError("request_sha256_invalid")
    directory = _directory(root)
    with _locked(directory):
        now = _clock()
        records = _read(directory, now)
        locked, reservations, _ = _replay(records)
        resolved = locked if locked is not None and config is None else resolve_budget_config(config)
        if locked is not None and resolved != locked:
            raise ValueError("budget_configuration_is_immutable")
        if reservation_id in reservations:
            raise ValueError("reservation_id_already_used_do_not_repeat_external_call")
        if credits > resolved["max_reservation_credits"] or calls > resolved["max_calls_per_reservation"]:
            raise BudgetLimitError("reservation_exceeds_credit_or_call_cap")
        state = _snapshot(records, now)
        if state["blocked"] or now >= _stamp(resolved["stop_at"]):
            raise BudgetBlockedError("budget_overrun_or_collection_stop_requires_no_new_requests")
        today = state["today_gross_accounted_credits"]
        if state["gross_accounted_credits"] + credits > resolved["lifetime_cap"]:
            raise BudgetLimitError("lifetime_gross_credit_cap_exceeded")
        if today + credits > resolved["daily_cap"]:
            raise BudgetLimitError("daily_gross_credit_cap_exceeded")
        if not records:
            _append(
                directory,
                records,
                "initialize",
                {"study_id": STUDY_ID, "config": resolved, "config_sha256": canonical_digest(resolved)},
                now,
            )
        record = _append(
            directory,
            records,
            "reserve",
            {"reservation_id": reservation_id, "credits": credits, "calls": calls, "request_sha256": request_sha256},
            now,
        )
        result = _snapshot(records, now, identifier=reservation_id)
        return {**result, "call_authorized": True, "reservation_record_sha256": record["record_sha256"]}


def settle(
    root: Path,
    reservation_id: str,
    actual_credits: int | None = None,
    *,
    status: str = "completed",
    refund_credits: int = 0,
    request_ids: list[str] | None = None,
) -> dict:
    """Record a confirmed charge or unresolved hold; an overcharge permanently blocks new reservations."""
    _reservation_id(reservation_id)
    if status not in ("unresolved", "completed"):
        raise ValueError("settlement_status_requires_unresolved_or_completed")
    if actual_credits is not None:
        _integer(actual_credits, "actual_credits")
    if status == "completed" and actual_credits is None:
        raise ValueError("completed_settlement_requires_actual_gross_credits")
    _integer(refund_credits, "refund_credits")
    request_ids = [] if request_ids is None else request_ids
    if not isinstance(request_ids, list) or len(request_ids) > 16 or any(
        not isinstance(value, str) or not value.strip() or not value.isprintable() or len(value) > 256
        for value in request_ids
    ):
        raise ValueError("request_ids_require_nonempty_strings")
    payload = {
        "reservation_id": reservation_id,
        "actual_credits": actual_credits,
        "refund_credits": refund_credits,
        "request_ids": sorted(set(request_ids)),
    }
    directory = _directory(root)
    with _locked(directory):
        now = _clock()
        records = _read(directory, now)
        _, reservations, _ = _replay(records)
        if reservation_id not in reservations:
            raise ValueError("reservation_id_not_found")
        existing = reservations[reservation_id]
        kind = "overrun" if actual_credits is not None and actual_credits > existing["credits"] else status
        if existing["status"] in ("completed", "overrun"):
            if existing["status"] != kind or any(existing[name] != value for name, value in payload.items()):
                raise ValueError("reservation_already_settled_with_different_outcome")
            return _snapshot(records, now, identifier=reservation_id)
        if existing["status"] == kind and all(existing.get(name) == value for name, value in payload.items()):
            return _snapshot(records, now, identifier=reservation_id)
        _append(directory, records, kind, payload, now)
        return _snapshot(records, now, identifier=reservation_id)


def budget_status(root: Path, reservation_id: str | None = None) -> dict:
    """Read a verified journal without authorizing any new external call."""
    directory = _directory(root)
    if not directory.exists():
        return _snapshot([], _clock(), identifier=reservation_id)
    with _locked(directory):
        now = _clock()
        return _snapshot(_read(directory, now), now, identifier=reservation_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reservation = commands.add_parser("reserve")
    reservation.add_argument("--root", type=Path, required=True)
    reservation.add_argument("--reservation-id", required=True)
    reservation.add_argument("--credits", type=int, required=True)
    reservation.add_argument("--calls", type=int, required=True)
    reservation.add_argument("--stop-at")
    reservation.add_argument("--lifetime-cap", type=int)
    reservation.add_argument("--daily-cap", type=int)
    reservation.add_argument("--request-sha256")
    settlement = commands.add_parser("settle")
    settlement.add_argument("--root", type=Path, required=True)
    settlement.add_argument("--reservation-id", required=True)
    settlement.add_argument("--actual-credits", type=int)
    settlement.add_argument("--status", choices=("unresolved", "completed"), default="completed")
    settlement.add_argument("--refund-credits", type=int, default=0)
    settlement.add_argument("--request-id", action="append", default=[])
    status_parser = commands.add_parser("status")
    status_parser.add_argument("--root", type=Path, required=True)
    status_parser.add_argument("--reservation-id")
    args = parser.parse_args()
    try:
        if args.command == "reserve":
            config = {name: getattr(args, name) for name in ("stop_at", "lifetime_cap", "daily_cap") if getattr(args, name) is not None}
            result = reserve(args.root, args.reservation_id, args.credits, args.calls, config or None, args.request_sha256)
        elif args.command == "settle":
            result = settle(
                args.root,
                args.reservation_id,
                args.actual_credits,
                status=args.status,
                refund_credits=args.refund_credits,
                request_ids=args.request_id,
            )
        else:
            result = budget_status(args.root, args.reservation_id)
    except ValueError as error:
        sys.stdout.write(json.dumps({"call_authorized": False, "error": type(error).__name__, "message": str(error)}) + "\n")
        raise SystemExit(2) from error
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    if result["blocked"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
