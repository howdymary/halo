"""Bounded prospective provider history; candidate capture never grants qualification."""

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime, time
from decimal import Decimal
from pathlib import Path

from competition import gpu_provider_quotes as quotes

MIB = 1024**2
GIB = 1024**3
START = datetime(2026, 12, 8, tzinfo=UTC)
STOP = datetime(2027, 8, 13, tzinfo=UTC)
POLICY = {
    "schema_version": "gpu-provider-history-v3",
    "app": "halo-gpu-provider-history-v3",
    "capture_dispatch_cron_utc": "10 17 * * *",
    "dispatcher": "halo-gpu-social-study.scheduled_tick",
    "worker_has_own_schedule": False,
    "start_utc": START.isoformat(),
    "stop_utc": STOP.isoformat(),
    "retirement": "The first daily 17:10 UTC tick at or after stop_utc stops this independent app without making provider HTTP requests.",
    "slot_start_utc": "17:10:00",
    "slot_seconds": 180,
    "max_days": 250,
    "max_provider_http_requests": 4,
    "max_body_bytes": 4_000_000,
    "http_storage_headroom_bytes": 12_000_000,
    "source_bytes_per_day": 39 * MIB,
    "total_bytes_per_day": 40 * MIB,
    "global_control_bytes": 8 * MIB,
    "max_total_bytes": 10 * GIB,
    "cpu_request_and_limit": 1,
    "memory_request_and_limit_mib": 2048,
    "function_timeout_seconds": 180,
    "startup_timeout_seconds": 60,
    "scaledown_window_seconds": 60,
    "subprocess_timeout_seconds": 150,
    "billable_seconds_per_day_upper_bound": 300,
    "compute_reservation_basis": "250 slots cover 248 collection days plus initialization and next-daily-tick retirement.",
    "reserved_usd": "8",
    "within_contingency_usd": "25",
    "cpu_usd_per_core_second": "0.0000131",
    "memory_usd_per_gib_second": "0.00000222",
    "storage_usd_per_gib_month_ceiling": "0.15",
    "observed_storage_usd_per_gib_month": "0.09",
    "pricing_url": "https://modal.com/pricing",
    "pricing_checked_utc": "2026-12-07",
    "administrative_reservation_usd": "0.10",
    "archive_egress_reservation_usd": "0.40",
    "invoice_cost_usd": None,
    "providers": "all",
    "azure_max_pages": 2,
    "qualification_status": "quarantined_candidates_only",
    "old_index_study_modified": False,
    "retention": "No automatic deletion. This reservation covers collection through stop_utc plus one archive export; later retention requires a separate budget.",
}
SOURCE_FILES = (
    "gpu_provider_history.py",
    "gpu_provider_quotes.py",
    "modal_gpu_provider_quotes.py",
    "new_provider_specs.json",
)


class CaptureQuotaExceeded(OSError):
    """Stop writing rather than truncate, overwrite or delete captured evidence."""


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict:
    return {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def _utc(value: datetime | None) -> datetime:
    value = value or datetime.now(UTC)
    if value.tzinfo is None:
        raise ValueError("History clocks require an explicit UTC offset")
    return value.astimezone(UTC)


def _write_once(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded(value))


def cost_proof() -> dict:
    days = POLICY["max_days"]
    rate = Decimal(POLICY["cpu_usd_per_core_second"]) + 2 * Decimal(POLICY["memory_usd_per_gib_second"])
    compute = days * POLICY["billable_seconds_per_day_upper_bound"] * rate
    storage = (
        Decimal(POLICY["total_bytes_per_day"])
        / GIB
        * days
        * (days + 1)
        / 2
        * Decimal(POLICY["storage_usd_per_gib_month_ceiling"])
        / 30
    )
    upper = (
        compute
        + storage
        + Decimal(POLICY["administrative_reservation_usd"])
        + Decimal(POLICY["archive_egress_reservation_usd"])
    )
    if (
        upper > Decimal(POLICY["reserved_usd"])
        or days * POLICY["total_bytes_per_day"] + POLICY["global_control_bytes"] > POLICY["max_total_bytes"]
    ):
        raise ValueError("History cost/storage policy exceeds its reserved envelope")
    return {
        "compute_upper_bound_usd": str(compute),
        "storage_upper_bound_usd": str(storage),
        "total_upper_bound_usd": str(upper),
        "reserved_usd": POLICY["reserved_usd"],
        "invoice_cost_usd": None,
    }


def load_lock(root: Path) -> dict:
    lock = json.loads((root / "history-lock.json").read_text())
    if lock["policy"] != POLICY or lock["source_hashes"] != source_hashes():
        raise ValueError("Provider source/spec/config changed; a new history lock is required")
    return lock


def reservations(root: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted((root / "days").glob("*/reservation.json"))]


def stored_bytes(root: Path) -> int:
    return sum(item.stat().st_size for item in root.rglob("*") if item.is_file())


def _refresh_ledger(root: Path) -> dict:
    rows = reservations(root)
    result = {
        "history_lock_sha256": sha(root / "history-lock.json"),
        "attempt_days": [row["day"] for row in rows],
        "reserved_days": len(rows),
        "day_bytes_reserved": len(rows) * POLICY["total_bytes_per_day"],
        "day_cost_upper_bounds_reserved_usd": str(
            sum((Decimal(row["day_cost_upper_bound_usd"]) for row in rows), Decimal(0))
        ),
        "provider_reserved_usd": POLICY["reserved_usd"],
        "contingency_remaining_after_reservation_usd": "17",
        "invoice_cost_usd": None,
        "no_retry_or_backfill": True,
        "qualification_status": POLICY["qualification_status"],
    }
    temporary = root / "ledger.pending"
    temporary.write_bytes(encoded(result))
    os.replace(temporary, root / "ledger.json")
    return result


def initialize(root: Path, *, now: datetime | None = None) -> dict:
    now = _utc(now)
    if (root / "history-lock.json").exists():
        load_lock(root)
        return {"status": "already_locked", "lock_sha256": sha(root / "history-lock.json")}
    if now >= START:
        raise ValueError("The history source/budget lock must precede the first study day")
    if root.exists() and any(root.iterdir()):
        raise ValueError("Initialize a fresh independent history root")
    root.mkdir(parents=True, exist_ok=True)
    lock = {
        "created_at": now.isoformat(),
        "policy": POLICY,
        "source_hashes": source_hashes(),
        "cost_proof": cost_proof(),
        "source_configuration": {
            "version": quotes.VERSION,
            "azure_query": quotes.AZURE_QUERY,
            "aws_url": quotes.AWS_COMPACT_URL,
            "lium_url": quotes.LIUM_URL,
        },
    }
    _write_once(root / "history-lock.json", lock)
    _refresh_ledger(root)
    return {"status": "locked", "lock_sha256": sha(root / "history-lock.json"), "cost_proof": lock["cost_proof"]}


def due_day(root: Path, *, now: datetime | None = None) -> dict:
    now = _utc(now)
    if not START <= now < STOP:
        return {"status": "outside_capture_window"}
    if not time(17, 10) <= now.time() < time(17, 13):
        return {"status": "outside_daily_slot_no_backfill"}
    load_lock(root)
    day = now.date().isoformat()
    rows = reservations(root)
    if any(row["day"] == day for row in rows):
        return {"status": "already_reserved", "day": day}
    if len(rows) >= POLICY["max_days"]:
        return {"status": "day_cap_reached"}
    used = stored_bytes(root)
    if used + POLICY["total_bytes_per_day"] + POLICY["global_control_bytes"] > POLICY["max_total_bytes"]:
        return {"status": "storage_headroom_unavailable"}
    return {"status": "due", "day": day, "lock_sha256": sha(root / "history-lock.json")}


def reserve_day(root: Path, *, now: datetime | None = None) -> dict:
    now = _utc(now)
    due = due_day(root, now=now)
    if due["status"] != "due":
        return due
    remaining_days = (STOP.date() - now.date()).days
    rate = Decimal(POLICY["cpu_usd_per_core_second"]) + 2 * Decimal(POLICY["memory_usd_per_gib_second"])
    debit = (
        POLICY["billable_seconds_per_day_upper_bound"] * rate
        + Decimal(POLICY["total_bytes_per_day"])
        / GIB
        * remaining_days
        * Decimal(POLICY["storage_usd_per_gib_month_ceiling"])
        / 30
    )
    reserved = sum((Decimal(row["day_cost_upper_bound_usd"]) for row in reservations(root)), Decimal(0))
    administrative = Decimal(POLICY["administrative_reservation_usd"]) + Decimal(
        POLICY["archive_egress_reservation_usd"]
    )
    if reserved + debit + administrative > Decimal(POLICY["reserved_usd"]):
        return {"status": "cost_headroom_unavailable"}
    reservation = {
        "day": due["day"],
        "reserved_at": now.isoformat(),
        "state": "reserved_before_http",
        "history_lock_sha256": due["lock_sha256"],
        "day_cost_upper_bound_usd": str(debit),
        "source_byte_cap": POLICY["source_bytes_per_day"],
        "total_day_byte_cap": POLICY["total_bytes_per_day"],
        "max_provider_http_requests": POLICY["max_provider_http_requests"],
        "retry_allowed": False,
        "forecast_eligible_rows": 0,
    }
    path = root / "days" / due["day"] / "reservation.json"
    _write_once(path, reservation)
    _refresh_ledger(root)
    return {"status": "reserved", "day": due["day"], "reservation_sha256": sha(path)}


class QuotaWriter:
    def __init__(self, root: Path, maximum: int):
        self.root, self.maximum, self.written = root.resolve(), maximum, 0

    @property
    def remaining(self):
        return self.maximum - self.written

    def __call__(self, path: Path, body: bytes) -> None:
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Capture writer escaped its dedicated day root")
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError("Retained evidence cannot be overwritten")
            return
        if len(body) > self.remaining:
            raise CaptureQuotaExceeded("capture_source_byte_quota_exhausted")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(body)
        self.written += len(body)


def collect_day(
    root: Path, day: str, reservation_sha256: str, *, now: datetime | None = None, fetch=quotes.fetch_source
) -> dict:
    now = _utc(now)
    load_lock(root)
    if not START <= now < STOP or now.date().isoformat() != day or not time(17, 10) <= now.time() < time(17, 13):
        raise ValueError("Collection cannot retry or backfill outside the current reserved slot")
    directory = root / "days" / day
    reservation = directory / "reservation.json"
    if sha(reservation) != reservation_sha256:
        raise ValueError("Day reservation changed before HTTP")
    _write_once(
        directory / "collection-started.json",
        {"started_at": now.isoformat(), "reservation_sha256": reservation_sha256},
    )
    writer = QuotaWriter(directory / "source", POLICY["source_bytes_per_day"])
    attempts = 0

    def bounded_fetch(url):
        nonlocal attempts
        if attempts >= POLICY["max_provider_http_requests"]:
            raise CaptureQuotaExceeded("provider_http_attempt_cap_reached")
        if len(url.encode()) > 8192 or writer.remaining < POLICY["http_storage_headroom_bytes"]:
            raise CaptureQuotaExceeded("raw_and_receipt_headroom_unavailable_before_http")
        attempts += 1
        return fetch(url, max_bytes=POLICY["max_body_bytes"], timeout_seconds=25)

    result = {
        "day": day,
        "status": "incomplete_quarantined",
        "provider_http_attempts": 0,
        "source_bytes_written": 0,
        "forecast_eligible_rows": 0,
        "source_qualification_promoted": False,
        "locked_index_modified": False,
    }
    try:
        summary = quotes.collect_provider_quotes(
            directory / "source", providers="all", azure_max_pages=2, fetch=bounded_fetch, save=writer
        )
        result.update(
            status="captured_quarantined" if not summary["errors"] else "incomplete_quarantined",
            capture_dir=summary["capture_dir"],
            candidate_rows=summary["candidate_rows"],
            errors=[
                {
                    "provider": item.get("provider"),
                    "reason": item.get("reason"),
                    "detail_sha256": hashlib.sha256(encoded(item)).hexdigest(),
                }
                for item in summary["errors"]
            ],
            complete_error_details_retained_in="source capture.json and raw responses",
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["error"] = type(error).__name__
        result["error_detail_sha256"] = hashlib.sha256(str(error).encode()).hexdigest()
    finally:
        result.update(provider_http_attempts=attempts, source_bytes_written=writer.written)
        _write_once(directory / "outcome.json", result)
        _refresh_ledger(root)
    return result


def status(root: Path) -> dict:
    if not (root / "history-lock.json").exists():
        return {"status": "not_initialized", "provider_reserved_usd": POLICY["reserved_usd"]}
    load_lock(root)
    return {"status": "locked", "lock_sha256": sha(root / "history-lock.json"), **_refresh_ledger(root)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--action", required=True, choices=("initialize", "status", "due", "reserve", "collect"))
    parser.add_argument("--day")
    parser.add_argument("--reservation-sha256")
    args = parser.parse_args()
    if args.action == "collect":
        result = collect_day(args.root, args.day, args.reservation_sha256)
    else:
        result = {"initialize": initialize, "status": status, "due": due_day, "reserve": reserve_day}[args.action](
            args.root
        )
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
