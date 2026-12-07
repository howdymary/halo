"""Extract source-dated GPU quote candidates from retained licensed snapshots.

S3 integrity and collector timestamps do not establish historical public availability.
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType

import pyarrow.parquet as pq

from competition.gpu_evidence_coverage import canonical_digest, price_claim_sha256

PROVIDER_ALIASES = MappingProxyType(
    {"lambdalabs": "lambda", "vastai": "vast", "oci": "oracle", "datacrunch": "verda"}
)
REQUIRED_COLUMNS = frozenset(
    ("timestamp", "provider", "instance_type", "gpu_type", "gpu_count", "gpu_memory_gb", "price_per_hour", "is_spot")
)


def _stamp(value) -> datetime:
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("timestamp_requires_timezone")
    return stamp.astimezone(UTC)


def _positive(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _label(value):
    return value if isinstance(value, str) and value.strip() and value.isprintable() else None


def _snapshot_path(root: Path, receipt: dict) -> Path:
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("receipt_sha256_invalid")
    return root / (digest + ".parquet")


def extract_hubbard_snapshot(
    path: Path,
    receipt: dict,
    *,
    observed_at: str,
    raw_file: str,
    families: tuple[str, ...] = ("A100", "H100"),
    providers: tuple[str, ...] = (),
    cutoff: str = "2026-11-06",
) -> tuple[list[dict], dict]:
    """Verify one retained Parquet and return descriptive quote candidates plus an audit."""
    observed = _stamp(observed_at)
    partition = date.fromisoformat(receipt["partition_date"])
    ceiling = date.fromisoformat(cutoff)
    if ceiling > date(2026, 11, 6) or partition > ceiling:
        raise ValueError("post_cutoff_snapshot_prohibited")
    if Path(raw_file).is_absolute() or ".." in Path(raw_file).parts:
        raise ValueError("raw_file_requires_relative_path")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt.get("sha256") or len(raw) != receipt.get("bytes"):
        raise ValueError("retained_snapshot_hash_or_size_mismatch")
    parquet = pq.ParquetFile(path)
    if not set(parquet.schema_arrow.names) >= REQUIRED_COLUMNS:
        raise ValueError("snapshot_schema_missing_required_columns")
    stamps = parquet.read(columns=["timestamp"]).column("timestamp").to_pylist()
    if any(_stamp(value).date() > ceiling or _stamp(value) > observed for value in stamps):
        raise ValueError("post_cutoff_or_future_quote_prohibited")
    source_url = receipt["url"]
    if not source_url.startswith("https://hubbard-gpu-price-data.s3.amazonaws.com/prices/dt=" + partition.isoformat() + "/"):
        raise ValueError("receipt_source_url_partition_mismatch")
    reasons = Counter()
    rows, groups = [], defaultdict(list)
    for index, source in enumerate(parquet.read().to_pylist()):
        model = _label(source.get("gpu_type"))
        native_provider = _label(source.get("provider"))
        provider = PROVIDER_ALIASES.get(native_provider, native_provider)
        if families and (model is None or not any(model.upper().startswith(family.upper()) for family in families)):
            reasons["outside_selected_gpu_families"] += 1
            continue
        if providers and provider not in providers:
            reasons["outside_selected_providers"] += 1
            continue
        if source.get("quality", "ok") != "ok":
            reasons["source_quality_not_ok"] += 1
            continue
        count, price = source.get("gpu_count"), source.get("price_per_hour")
        if type(count) is not int or count <= 0 or not _positive(price):
            reasons["invalid_price_or_gpu_count"] += 1
            continue
        if type(source.get("is_spot")) is not bool:
            reasons["instrument_not_explicit"] += 1
            continue
        memory = source.get("gpu_memory_gb")
        native_sku = _label(source.get("instance_type"))
        resources = {
            "instance_type": native_sku,
            "vcpus": source.get("vcpus") if _positive(source.get("vcpus")) else None,
            "ram_gb": source.get("ram_gb") if _positive(source.get("ram_gb")) else None,
        }
        identity = {
            "source_id": "hubbard_s3",
            "provider": provider,
            "gpu_model": model,
            "sku_raw": native_sku,
            "region": _label(source.get("region")),
            "instrument_class": "gpu_rental",
            "pricing_tier": "spot" if source["is_spot"] else "on_demand",
            "gpu_count": count,
            "gpu_memory_gb": memory if type(memory) is int and memory > 0 else None,
            "statistic": "individual_advertised_offer",
            "resources": {"vcpus": resources["vcpus"], "ram_gb": resources["ram_gb"]},
        }
        complete = all(value is not None for value in identity.values()) and all(
            _positive(value) for value in identity["resources"].values()
        )
        row = {
            "observation_id": "hubbard-price-" + canonical_digest([digest, index])[:24],
            "identity": identity,
            "quote_at": _stamp(source["timestamp"]).isoformat(),
            "observed_at": observed.isoformat(),
            "price": float(price) / count,
            "unit": "USD/GPU-hour",
            "native_price_per_instance_hour": float(price),
            "native_provider": native_provider,
            "native_sku_raw": native_sku,
            "resources": resources,
            "reported_region_canonical": source.get("region_canonical"),
            "availability_flag": source.get("available"),
            "source_url": source_url,
            "content_sha256": digest,
            "raw_file_sha256": digest,
            "raw_file": raw_file,
            "content_pointer": "",
            "content_encoding": "bytes",
            "source_row_index": index,
            "vintage": {
                "basis": "unverified",
                "captured_at": receipt.get("last_modified"),
                "content_sha256": digest,
                "proof_url": source_url,
                "review": {"verified": False, "reason": "S3 metadata verifies source object integrity, not historical public access"},
            },
            "rights": {
                "license": "CC-BY-4.0",
                "model_training": True,
                "public_redistribution": True,
                "license_evidence": "https://raw.githubusercontent.com/alex-hubbard/gpu_price_tracker/ac287bacc95f3b2ceaa97af10a50031ee0abcacf/DATA_LICENSE",
                "attribution": "Hubbard, A. (2026). GPU Price Tracker dataset; normalized price divided by GPU count; source and vintage limitations retained.",
            },
            "parser": "hubbard-parquet-v1",
        }
        row["extraction_review"] = {
            "verified": complete,
            "method": "structured_api_parser",
            "reviewed_at": observed.isoformat(),
            "claim_sha256": price_claim_sha256(row),
        }
        rows.append(row)
        groups[canonical_digest([identity, row["quote_at"]])].append(len(rows) - 1)
    for indices in groups.values():
        if len({rows[index]["price"] for index in indices}) > 1:
            for index in indices:
                rows[index]["extraction_review"]["verified"] = False
                rows[index]["identity_collision"] = "Different prices share the available contract/time identity; seller/offer identity unresolved"
    return rows, {
        "sha256": digest,
        "partition_date": partition.isoformat(),
        "raw_file": raw_file,
        "source_url": source_url,
        "source_rows": parquet.metadata.num_rows,
        "selected_rows": len(rows),
        "skipped": dict(reasons),
        "identity_collisions": sum("identity_collision" in row for row in rows),
        "source_reported_last_modified": receipt.get("last_modified"),
        "historical_public_availability_verified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=["A100", "H100"])
    parser.add_argument("--providers", nargs="*", default=[])
    parser.add_argument("--max-records", type=int, default=1000000)
    args = parser.parse_args()
    if args.output_dir.exists() or args.max_records < 1:
        raise ValueError("new_output_directory_and_positive_record_limit_required")
    receipts = json.loads(args.receipts.read_text())
    if not isinstance(receipts, list) or not 0 < len(receipts) <= 1000:
        raise ValueError("bounded_receipt_array_required")
    if sum(receipt["bytes"] for receipt in receipts) > 200_000_000:
        raise ValueError("source_byte_budget_exceeded")
    observed_at = datetime.now(UTC).isoformat()
    args.output_dir.mkdir(parents=True)
    raw_dir = args.output_dir / "raw/hubbard"
    raw_dir.mkdir(parents=True)
    audits, providers, contracts, total = [], Counter(), set(), 0
    with (args.output_dir / "prices.jsonl").open("x") as output:
        for receipt in receipts:
            source = _snapshot_path(args.archive_dir, receipt)
            raw_file = "hubbard/" + source.name
            rows, audit = extract_hubbard_snapshot(
                source,
                receipt,
                observed_at=observed_at,
                raw_file=raw_file,
                families=tuple(args.families),
                providers=tuple(args.providers),
            )
            if total + len(rows) > args.max_records:
                raise ValueError("record_budget_exceeded_partial_output_not_complete")
            shutil.copyfile(source, raw_dir / source.name)
            for row in rows:
                output.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                total += 1
                providers[row["identity"]["provider"]] += 1
                contracts.add(canonical_digest(row["identity"]))
            audits.append(audit)
    summary = {
        "schema_version": 1,
        "observed_at": observed_at,
        "input_receipts_sha256": hashlib.sha256(args.receipts.read_bytes()).hexdigest(),
        "snapshots": len(audits),
        "rows": total,
        "contract_configurations": len(contracts),
        "providers": dict(providers),
        "historical_public_availability_verified": False,
        "point_in_time_training_claim": False,
        "interpretation": "Source-dated historical quote candidates; object hashes and parser binding do not certify historical public availability",
        "snapshot_audits": audits,
    }
    (args.output_dir / "price-history-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps({key: value for key, value in summary.items() if key != "snapshot_audits"}) + "\n")


if __name__ == "__main__":
    main()
