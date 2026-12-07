"""Capture bounded provider-native GPU quote candidates outside the locked index panel.

Azure API contract:
https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices
AWS pricing field definitions (the compact calculator format is not this API):
https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/reading-service-price-list-file-for-services.html

The compact AWS calculator payload was inspected separately. It does not declare
an hourly billing unit or GPU count, so its price remains an unqualified native
candidate. Neither provider's effective date proves historical availability.
"""

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

VERSION = "provider-direct-quotes-v2"
AZURE_ENDPOINT = "https://prices.azure.com/api/retail/prices"
AZURE_SKUS = (
    "Standard_NC24ads_A100_v4",
    "Standard_NC48ads_A100_v4",
    "Standard_NC96ads_A100_v4",
    "Standard_ND96asr_v4",
    "Standard_ND96amsr_A100_v4",
    "Standard_ND96isr_H100_v5",
)
AZURE_LEGACY_SKUS = ("Standard_ND96asr_A100_v4",)
AZURE_CAPTURE_SKUS = AZURE_SKUS + AZURE_LEGACY_SKUS
AWS_SKUS = ("p4d.24xlarge", "p4de.24xlarge", "p5.48xlarge")
AWS_LOCATION = "US East (N. Virginia)"
AWS_COMPACT_URL = (
    "https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/"
    "ec2-ondemand-without-sec-sel/US%20East%20(N.%20Virginia)/Linux/index.json"
)
LIUM_URL = "https://lium.io/api/public/v1/nodes"
LIUM_MAX_NODES = 2000
LIUM_MAX_SNAPSHOT_AGE_SECONDS = 900
SPECIFICATION_PATH = Path(__file__).with_name("new_provider_specs.json")
AZURE_FILTER = (
    "serviceName eq 'Virtual Machines' and armRegionName eq 'eastus' and priceType eq 'Consumption' and ("
    + " or ".join("armSkuName eq '" + name + "'" for name in AZURE_CAPTURE_SKUS)
    + ")"
)
AZURE_QUERY = {
    "api-version": "2023-01-01-preview",
    "currencyCode": "'USD'",
    "meterRegion": "'primary'",
    "$filter": AZURE_FILTER,
}
SAFE_HEADERS = (
    "Date",
    "Content-Type",
    "Content-Length",
    "Content-Encoding",
    "ETag",
    "Last-Modified",
    "Age",
    "Cache-Control",
)


def _clock() -> datetime:
    return datetime.now(UTC)


def _stamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp requires an explicit timezone")
    return parsed.astimezone(UTC)


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _digest(value) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _save_once(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError("Immutable provider capture cannot be overwritten")
        return
    with path.open("xb") as stream:
        stream.write(body)


def _decode(body: bytes):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Provider JSON contains duplicate keys")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("Provider JSON has a nonfinite number: " + value)

    return json.loads(body, object_pairs_hook=unique, parse_constant=reject_constant)


def _positive_decimal(value) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str) and len(value) > 256:
        return None
    try:
        number = Decimal(str(value))
        return format(number, "f") if number.is_finite() and number > 0 and abs(number.adjusted()) <= 1000 else None
    except InvalidOperation:
        return None


def azure_url() -> str:
    """Return one exact-SKU query; local response validation also checks every item."""
    return AZURE_ENDPOINT + "?" + urllib.parse.urlencode(AZURE_QUERY)


def validate_source_url(url: str) -> None:
    """Permit fixed AWS/Lium sources and Azure continuation links preserving the exact query."""
    if url in (AWS_COMPACT_URL, LIUM_URL):
        return
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "prices.azure.com"
        or parsed.port not in (None, 443)
        or parsed.path != "/api/retail/prices"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError("Provider URL is outside the fixed HTTPS source contract")
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query = dict(pairs)
    if len(pairs) != len(query) or set(query) - (set(AZURE_QUERY) | {"$skip"}):
        raise ValueError("Azure continuation contains duplicate or unapproved parameters")
    if any(query.get(key) != value for key, value in AZURE_QUERY.items()):
        raise ValueError("Azure continuation changed a fixed query constraint")
    if "$skip" in query and (not query["$skip"].isdigit() or int(query["$skip"]) > 1000):
        raise ValueError("Azure continuation is outside the two-page bound")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_source(url: str, *, max_bytes: int = 4_000_000, timeout_seconds: int = 25) -> dict:
    """Retain bounded wire bytes and safe headers, including HTTP error diagnostics."""
    validate_source_url(url)
    if type(max_bytes) is not int or not 1 <= max_bytes <= 4_000_000:
        raise ValueError("Wire response limit must be between one and four million bytes")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 30:
        raise ValueError("Provider timeout must be between one and 30 seconds")
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "Accept-Encoding": "identity", "User-Agent": VERSION + "/1.0"},
        method="GET",
    )
    receipt = {"url": url, "requested_at": _clock().isoformat(), "complete": False}
    body = b""
    try:
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            response = opener.open(request, timeout=timeout_seconds)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            receipt.update(
                {
                    "http_status": response.code,
                    "headers": {
                        key: response.headers.get(key) for key in SAFE_HEADERS if response.headers.get(key) is not None
                    },
                }
            )
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                receipt["error"] = "declared_response_exceeds_byte_limit"
            else:
                body = response.read(max_bytes + 1)
                if len(body) > max_bytes:
                    body = body[:max_bytes]
                    receipt["error"] = "response_exceeds_byte_limit"
                else:
                    receipt["complete"] = True
    except (OSError, ValueError, urllib.error.URLError) as error:
        receipt["error"] = type(error).__name__
    receipt.update({"observed_at": _clock().isoformat(), "body": body})
    return receipt


def _decoded_body(body: bytes, encoding: str, *, max_bytes: int = 4_000_000) -> bytes:
    if encoding.lower() in ("", "identity"):
        decoded = body
    elif encoding.lower() == "gzip":
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
            decoded = stream.read(max_bytes + 1)
    else:
        raise ValueError("Unsupported provider content encoding")
    if len(decoded) > max_bytes:
        raise ValueError("Decoded provider response exceeds the byte limit")
    return decoded


def retain_response(directory: Path, response: dict, *, save=_save_once) -> tuple[dict, dict | None]:
    """Bind immutable wire/decoded bodies to the capture receipt before parsing."""
    receipt = {key: value for key, value in response.items() if key != "body"}
    body = response["body"]
    digest = hashlib.sha256(body).hexdigest()
    receipt.update({"body_sha256": digest, "raw_file": "raw/" + digest + ".bin", "wire_bytes": len(body)})
    save(directory / receipt["raw_file"], body)
    parsed = None
    if receipt.get("complete") and receipt.get("http_status") == 200:
        try:
            decoded = _decoded_body(body, receipt.get("headers", {}).get("Content-Encoding", ""))
            decoded_hash = hashlib.sha256(decoded).hexdigest()
            receipt.update({"decoded_body_sha256": decoded_hash, "decoded_file": "decoded/" + decoded_hash + ".json"})
            save(directory / receipt["decoded_file"], decoded)
            parsed = _decode(decoded)
            if not isinstance(parsed, dict):
                raise ValueError("Provider response must be a JSON object")
        except (ValueError, OSError, EOFError, UnicodeError, RecursionError) as error:
            receipt["parse_error"] = type(error).__name__
            parsed = None
    save(directory / "receipts" / (_digest(receipt) + ".json"), _encode(receipt) + b"\n")
    return receipt, parsed


def _candidate(provider: str, identity: dict, native_price, receipt: dict, pointer: str, raw: dict) -> dict:
    return {
        "source_version": VERSION,
        "contract_candidate_id": "provider-contract-" + _digest(identity)[:24],
        "identity": identity,
        "provider": provider,
        "observed_at": receipt["observed_at"],
        "first_observed_at": receipt["observed_at"],
        "available_at": receipt["observed_at"],
        "availability_basis": "this_current_capture_only",
        "native_price": _positive_decimal(native_price),
        "price_usd_per_gpu_hour": None,
        "gpu_count": None,
        "gpu_specification_review": "pending",
        "source_url": receipt["url"],
        "raw_file": receipt["raw_file"],
        "raw_body_sha256": receipt["body_sha256"],
        "decoded_file": receipt["decoded_file"],
        "decoded_body_sha256": receipt["decoded_body_sha256"],
        "content_pointer": pointer,
        "content_sha256": _digest(raw),
        "native_record": raw,
        "rights": {"model_training": None, "public_redistribution": None},
        "eligible_as_feature": False,
        "eligible_as_label": False,
        "registration_status": "separate_proposal_required",
        "native_quote_candidate": False,
        "qualification_gates": [
            "independent_contract_unit_and_gpu_spec_review",
            "data_rights_review",
            "future_cohort_registration",
        ],
    }


def parse_azure(payload: dict, receipt: dict) -> list[dict]:
    """Keep all returned target rows and explicit exclusions; never select the cheapest row."""
    if not isinstance(payload.get("Items"), list):
        raise ValueError("Azure response requires an Items list")
    rows = []
    for index, item in enumerate(payload["Items"]):
        if not isinstance(item, dict):
            raise ValueError("Azure item must be an object")
        sku = item.get("armSkuName")
        if sku not in AZURE_CAPTURE_SKUS:
            raise ValueError("Azure ignored the exact requested SKU filter")
        reasons = []
        if sku in AZURE_LEGACY_SKUS:
            reasons.append("undocumented_legacy_arm_sku_variant_quarantined")
        required = {
            "currencyCode": "USD",
            "armRegionName": "eastus",
            "serviceName": "Virtual Machines",
            "unitOfMeasure": "1 Hour",
            "type": "Consumption",
        }
        reasons.extend("unexpected_" + field for field, value in required.items() if item.get(field) != value)
        if item.get("isPrimaryMeterRegion") is not True:
            reasons.append("unexpected_isPrimaryMeterRegion")
        if type(item.get("tierMinimumUnits")) not in (int, float) or item["tierMinimumUnits"] != 0:
            reasons.append("tier_minimum_not_zero")
        names = " ".join(str(item.get(key, "")) for key in ("meterName", "skuName", "productName"))
        if re.search(r"spot|low\s*priority", names, flags=re.IGNORECASE):
            reasons.append("spot_or_low_priority")
        product = str(item.get("productName", ""))
        if "linux" not in product.lower() or re.search(r"windows|sql|rhel|suse", product, flags=re.IGNORECASE):
            reasons.append("plain_linux_product_not_explicit")
        if item.get("reservationTerm"):
            reasons.append("reservation_term_present")
        if not all(
            isinstance(item.get(key), str) and item[key]
            for key in ("meterId", "productId", "skuId", "meterName", "skuName")
        ):
            reasons.append("native_meter_identity_incomplete")
        try:
            effective = _stamp(item["effectiveStartDate"])
            observed = _stamp(receipt["observed_at"])
            if effective > observed:
                reasons.append("price_not_yet_effective")
            if item.get("effectiveEndDate") and _stamp(item["effectiveEndDate"]) < observed:
                reasons.append("price_already_expired")
        except (KeyError, ValueError, TypeError, AttributeError):
            reasons.append("effective_clock_invalid")
        if _positive_decimal(item.get("retailPrice")) is None:
            reasons.append("native_price_invalid")
        if _positive_decimal(item.get("retailPrice")) != _positive_decimal(item.get("unitPrice")):
            reasons.append("retail_and_unit_price_differ")
        identity = {
            "source_id": "azure-retail-prices-direct-v1",
            "provider": "azure",
            "region": item.get("armRegionName"),
            "instance": sku,
            "currency": item.get("currencyCode"),
            "native_unit": item.get("unitOfMeasure"),
            "statistic": "provider_api_advertised_vm_meter_quote",
            "price_type": item.get("type"),
            "meter_id": item.get("meterId"),
            "product_id": item.get("productId"),
            "sku_id": item.get("skuId"),
            "meter_name": item.get("meterName"),
            "sku_name": item.get("skuName"),
            "product_name": product,
            "primary_meter": item.get("isPrimaryMeterRegion"),
            "tier_minimum_units": item.get("tierMinimumUnits"),
            "tax_basis": "not_reported_in_payload",
            "commitment": "no_reservation_term_in_base_consumption_row",
        }
        row = _candidate("azure", identity, item.get("retailPrice"), receipt, "/Items/" + str(index), item)
        row.update(
            {
                "native_unit": item.get("unitOfMeasure"),
                "currency": item.get("currencyCode"),
                "effective_start_at": item.get("effectiveStartDate"),
                "effective_end_at": item.get("effectiveEndDate"),
                "native_quality_reasons": sorted(set(reasons)),
                "native_on_demand_candidate": not reasons,
                "native_quote_candidate": not reasons,
                "savings_plan_prices_used": False,
            }
        )
        rows.append(row)
    return rows


def parse_aws_compact(payload: dict, receipt: dict) -> list[dict]:
    """Inspect the compact calculator schema without inventing its absent billing unit."""
    manifest = payload.get("manifest", {})
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != expected
        for key, expected in {
            "serviceId": "ec2",
            "currencyCode": "USD",
            "source": "ec2-ondemand-without-sec-sel",
        }.items()
    ):
        raise ValueError("AWS compact manifest contract changed")
    regions = payload.get("regions")
    if not isinstance(regions, dict) or set(regions) != {AWS_LOCATION} or not isinstance(regions[AWS_LOCATION], dict):
        raise ValueError("AWS compact response requires exactly the requested region")
    published = _stamp(manifest["hawkFilePublicationDate"])
    if published > _stamp(receipt["observed_at"]):
        raise ValueError("AWS compact publication clock is in the future")
    rows = []
    for key, item in regions[AWS_LOCATION].items():
        if not isinstance(item, dict):
            raise ValueError("AWS compact item must be an object")
        if item.get("Instance Type") not in AWS_SKUS:
            continue
        reasons = ["native_billing_unit_not_reported", "tenancy_not_reported", "gpu_count_not_reported"]
        for field, expected in {
            "Location": AWS_LOCATION,
            "Operating System": "Linux",
            "plc:OperatingSystem": "Linux",
            "Pre Installed S/W": "NA",
            "License Model": "No License required",
        }.items():
            if item.get(field) != expected:
                reasons.append("unexpected_" + field.lower().replace(" ", "_"))
        if not isinstance(item.get("rateCode"), str) or not item["rateCode"]:
            reasons.append("rate_code_missing")
        if _positive_decimal(item.get("price")) is None:
            reasons.append("native_price_invalid")
        identity = {
            "source_id": "aws-calculator-metered-unit-map-direct-v1",
            "provider": "aws",
            "region": "us-east-1",
            "instance": item.get("Instance Type"),
            "currency": "USD",
            "native_unit": "not_reported_in_payload",
            "statistic": "provider_calculator_native_price_candidate",
            "source_variant": manifest["source"],
            "operating_system": item.get("Operating System"),
            "software": item.get("Pre Installed S/W"),
            "license_model": item.get("License Model"),
            "vcpus": item.get("vCPU"),
            "memory": item.get("Memory"),
            "storage": item.get("Storage"),
            "tenancy": "not_reported_in_payload",
            "tax_basis": "not_reported_in_payload",
        }

        def escape(value):
            return value.replace("~", "~0").replace("/", "~1")

        row = _candidate(
            "aws", identity, item.get("price"), receipt, "/regions/" + escape(AWS_LOCATION) + "/" + escape(key), item
        )
        row.update(
            {
                "native_unit": "not_reported_in_payload",
                "currency": "USD",
                "source_manifest": manifest,
                "source_publication_at": manifest["hawkFilePublicationDate"],
                "native_quality_reasons": sorted(set(reasons)),
                "native_on_demand_candidate": False,
            }
        )
        rows.append(row)
    return rows


def _lium_unit_contract() -> dict:
    raw = SPECIFICATION_PATH.read_bytes()
    spec = _decode(raw)
    contract = spec["lium_contract"]
    if (
        contract["endpoint"] != LIUM_URL
        or contract["currency"] != "USD"
        or contract["native_unit"] != "USD/GPU-hour"
        or contract["price_field"] != "price_per_gpu_hour"
        or contract["minimum_allocation_semantics"] != "minimum_GPU_order_not_a_divisor_of_per_GPU_price"
    ):
        raise ValueError("Reviewed Lium unit contract changed")
    sources = {row["source_id"]: row for row in spec["evidence_sources"]}
    proof = [sources[name] for name in contract["unit_sources"]]
    if not proof or any(not re.fullmatch(r"[0-9a-f]{64}", row["body_sha256"]) for row in proof):
        raise ValueError("Lium unit contract requires retained documentation hashes")
    return {
        "specification_sha256": hashlib.sha256(raw).hexdigest(),
        "documentation": [{"url": row["url"], "body_sha256": row["body_sha256"]} for row in proof],
        "review_status": "primary_documentation_checked_independent_qualification_pending",
    }


def parse_lium(payload: dict, receipt: dict, *, max_nodes: int = LIUM_MAX_NODES) -> list[dict]:
    """Retain node asks in their explicit per-GPU unit; unknown/unavailable rows cannot qualify."""
    if type(max_nodes) is not int or not 1 <= max_nodes <= LIUM_MAX_NODES:
        raise ValueError("Lium node limit is outside the reviewed bound")
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("Lium response requires a nodes list, not per-model reference prices")
    if len(nodes) > max_nodes:
        raise ValueError("Lium node limit exceeded; reject the entire source rather than truncate")
    if type(payload.get("count")) is not int or payload["count"] != len(nodes):
        raise ValueError("Lium count differs from captured rows; possible truncation or contract change")
    unit_proof = _lium_unit_contract()
    shared_reasons = []
    try:
        generated = _stamp(payload["generated_at"])
        age_seconds = (_stamp(receipt["observed_at"]) - generated).total_seconds()
        if age_seconds < 0:
            shared_reasons.append("source_snapshot_clock_in_future")
        elif age_seconds > LIUM_MAX_SNAPSHOT_AGE_SECONDS:
            shared_reasons.append("source_snapshot_too_old")
    except (KeyError, ValueError, TypeError, AttributeError):
        shared_reasons.append("source_snapshot_clock_invalid")
    if payload.get("stale") is True:
        shared_reasons.append("source_reports_stale")
    if payload.get("currency") not in (None, "USD") or payload.get("currencyCode") not in (None, "USD"):
        shared_reasons.append("source_currency_contract_mismatch")
    if payload.get("unit") not in (None, "USD per GPU-hour", "USD/GPU-hour"):
        shared_reasons.append("source_unit_contract_mismatch")
    node_ids = Counter(row.get("id") for row in nodes if isinstance(row, dict) and isinstance(row.get("id"), str))
    rows = []
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError("Lium node must be an object")
        reasons = list(shared_reasons)
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            reasons.append("node_id_missing")
        elif node_ids[node_id] != 1:
            reasons.append("duplicate_node_id")
        count, minimum, available = (
            node.get(name) for name in ("gpu_count", "min_rentable_gpu_count", "available_gpu_count")
        )
        if type(count) is not int or count < 1:
            reasons.append("gpu_count_missing_or_invalid")
        if type(minimum) is not int or minimum < 1 or type(count) is not int or minimum > count:
            reasons.append("minimum_allocation_missing_or_invalid")
        if node.get("available_now") is not True:
            reasons.append("not_currently_rentable" if node.get("available_now") is False else "availability_unknown")
        if (
            type(available) is not int
            or available < 1
            or type(count) is not int
            or available > count
            or type(minimum) is not int
            or available < minimum
        ):
            reasons.append("available_gpu_count_missing_or_below_minimum")
        if not isinstance(node.get("gpu_model"), str) or not node["gpu_model"].strip():
            reasons.append("gpu_model_missing")
        memory = _positive_decimal(node.get("gpu_memory_gb"))
        if memory is None:
            reasons.append("gpu_memory_missing_or_invalid")
        if node.get("tier") not in ("secure", "spot"):
            reasons.append("tier_missing_or_unknown")
        if not isinstance(node.get("country_code"), str) or re.fullmatch(r"[A-Z]{2}", node["country_code"]) is None:
            reasons.append("country_code_missing_or_ambiguous")
        for field in ("region", "city"):
            if not isinstance(node.get(field), str) or not node[field].strip():
                reasons.append(field + "_missing_or_ambiguous")
        price = _positive_decimal(node.get("price_per_gpu_hour"))
        if price is None:
            reasons.append("native_price_invalid")
        if node.get("price_per_node_hour") is not None:
            whole = _positive_decimal(node["price_per_node_hour"])
            if whole is None or price is None or type(count) is not int:
                reasons.append("node_price_invalid")
            elif abs(Decimal(whole) - Decimal(price) * count) > Decimal("0.000001"):
                reasons.append("node_and_per_gpu_price_mismatch")
        identity = {
            "source_id": "lium-public-nodes-direct-v2",
            "provider": "lium",
            "node_id": node_id,
            "gpu_model": node.get("gpu_model"),
            "gpu_memory_gb": node.get("gpu_memory_gb"),
            "gpu_count": count,
            "minimum_rentable_gpu_count": minimum,
            "tier": node.get("tier"),
            "country_code": node.get("country_code"),
            "region": node.get("region"),
            "city": node.get("city"),
            "currency": "USD",
            "native_unit": "USD/GPU-hour",
            "statistic": "current_available_node_advertised_ask",
            "resources": {
                field: node.get(field) for field in ("cpu_count", "ram_gb", "disk_gb", "cpu_model", "disk_type")
            },
            "tax_basis": "not_reported_in_feed",
            "commitment": "no_fixed_reservation_per_public_pricing_terms",
        }
        row = _candidate("lium", identity, node.get("price_per_gpu_hour"), receipt, "/nodes/" + str(index), node)
        row.update(
            {
                "node_id": node_id,
                "native_unit": "USD/GPU-hour",
                "currency": "USD",
                "gpu_count": count,
                "price_usd_per_gpu_hour": price,
                "minimum_rentable_gpu_count": minimum,
                "source_generated_at": payload.get("generated_at"),
                "source_last_node_verified_at": node.get("last_verified_at"),
                "unit_documentation": unit_proof,
                "native_on_demand_candidate": False,
                "native_quote_candidate": not reasons,
                "native_quality_reasons": sorted(set(reasons)),
                "minimum_allocation_was_used_as_divisor": False,
                "available_now": node.get("available_now"),
                "available_gpu_count": available,
                "price_observation_kind": "advertised_ask_not_executed_transaction",
                "public_listing_permission": "documented_live_price_availability_and_rent_link_listing_only",
            }
        )
        rows.append(row)
    return rows


def _mark_ambiguous(rows: list[dict]) -> None:
    counts = Counter(row["contract_candidate_id"] for row in rows if row["native_quote_candidate"])
    for row in rows:
        if counts[row["contract_candidate_id"]] > 1:
            row["native_quality_reasons"] = sorted(
                set(row["native_quality_reasons"] + ["ambiguous_duplicate_contract_rows"])
            )
            row["native_on_demand_candidate"] = False
            row["native_quote_candidate"] = False


def collect_provider_quotes(
    root: Path, *, providers: str = "both", azure_max_pages: int = 2, fetch=fetch_source, save=_save_once
) -> dict:
    """Capture bounded Azure/AWS/Lium candidates; both retains its Azure/AWS-only meaning."""
    if (
        providers not in ("azure", "aws", "both", "lium", "all")
        or type(azure_max_pages) is not int
        or not 1 <= azure_max_pages <= 2
    ):
        raise ValueError("Choose azure/aws/both/lium/all and one or two Azure pages")
    include_azure = providers in ("azure", "both", "all")
    include_aws = providers in ("aws", "both", "all")
    include_lium = providers in ("lium", "all")
    started = _clock()
    directory = root / VERSION / ("capture-" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir(parents=True, exist_ok=False)
    rows, receipts, errors = [], [], []
    pages_complete = not include_azure
    if include_azure:
        next_url, seen = azure_url(), set()
        azure_rows = []
        for page in range(azure_max_pages):
            try:
                validate_source_url(next_url)
                if urllib.parse.urlsplit(next_url).hostname != "prices.azure.com":
                    raise ValueError("Azure continuation changed provider")
                if next_url in seen:
                    raise ValueError("Azure continuation cycle")
                seen.add(next_url)
                receipt, payload = retain_response(directory, fetch(next_url), save=save)
                receipts.append(receipt)
                if payload is None:
                    raise ValueError("Azure response missing or invalid; inspect retained receipt")
                azure_rows.extend(parse_azure(payload, receipt))
                next_url = payload.get("NextPageLink")
                if next_url is None or next_url == "":
                    pages_complete = True
                    break
                if not isinstance(next_url, str):
                    raise ValueError("Azure continuation must be a URL string")
                if page + 1 == azure_max_pages:
                    errors.append(
                        {"provider": "azure", "reason": "pagination_limit_reached", "remaining_url": next_url}
                    )
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                errors.append({"provider": "azure", "reason": type(error).__name__, "detail": str(error)})
                break
        if not pages_complete:
            for row in azure_rows:
                row["native_quality_reasons"] = sorted(
                    set(row["native_quality_reasons"] + ["query_pagination_incomplete"])
                )
                row["native_on_demand_candidate"] = False
                row["native_quote_candidate"] = False
        rows.extend(azure_rows)
    if include_aws:
        try:
            receipt, payload = retain_response(directory, fetch(AWS_COMPACT_URL), save=save)
            receipts.append(receipt)
            if payload is None:
                raise ValueError("AWS response missing or invalid; inspect retained receipt")
            rows.extend(parse_aws_compact(payload, receipt))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append({"provider": "aws", "reason": type(error).__name__, "detail": str(error)})
    lium_inventory = None
    if include_lium:
        lium_inventory = {"status": "not_parsed", "captured_node_ids": None}
        try:
            receipt, payload = retain_response(directory, fetch(LIUM_URL), save=save)
            receipts.append(receipt)
            lium_inventory.update(
                {
                    "source_url": LIUM_URL,
                    "raw_file": receipt["raw_file"],
                    "raw_body_sha256": receipt["body_sha256"],
                    "observed_at": receipt["observed_at"],
                    "max_nodes": LIUM_MAX_NODES,
                }
            )
            if payload is None:
                raise ValueError("Lium response missing or invalid; inspect retained receipt")
            if isinstance(payload.get("nodes"), list):
                captured_ids = [
                    node["id"] if isinstance(node, dict) and isinstance(node.get("id"), str) else None
                    for node in payload["nodes"]
                ]
                lium_inventory.update(
                    {
                        "captured_node_ids": captured_ids,
                        "captured_rows": len(payload["nodes"]),
                        "source_reported_count": payload.get("count"),
                        "source_generated_at": payload.get("generated_at"),
                    }
                )
            rows.extend(parse_lium(payload, receipt))
            lium_inventory["status"] = "normalized_as_candidates_only"
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            lium_inventory["status"] = "source_normalization_rejected"
            errors.append({"provider": "lium", "reason": type(error).__name__, "detail": str(error)})
        save(directory / "lium-source-manifest.json", _encode(lium_inventory) + b"\n")
    _mark_ambiguous(rows)
    summary = {
        "schema_version": 1,
        "source_version": VERSION,
        "status": "captured" if rows else "no_candidates",
        "started_at": started.isoformat(),
        "completed_at": _clock().isoformat(),
        "capture_dir": str(directory),
        "providers": providers,
        "http_requests": len(receipts),
        "max_http_requests": (azure_max_pages if include_azure else 0) + int(include_aws) + int(include_lium),
        "azure_pages_complete": pages_complete if include_azure else None,
        "candidate_rows": len(rows),
        "provider_counts": dict(Counter(row["provider"] for row in rows)),
        "native_on_demand_candidates": sum(row["native_on_demand_candidate"] for row in rows),
        "native_quote_candidates": sum(row["native_quote_candidate"] for row in rows),
        "lium_captured_nodes": len(lium_inventory["captured_node_ids"])
        if lium_inventory and lium_inventory["captured_node_ids"] is not None
        else 0,
        "lium_normalization_status": lium_inventory["status"] if lium_inventory else "not_requested",
        "max_wire_bytes_per_response": 4_000_000,
        "max_decoded_bytes_per_response": 4_000_000,
        "forecast_eligible_rows": 0,
        "receipts": receipts,
        "errors": errors,
        "locked_study_modified": False,
    }
    save(directory / "quote-candidates.jsonl", b"".join(_encode(row) + b"\n" for row in rows))
    save(directory / "capture.json", _encode(summary) + b"\n")
    save(
        directory / "registration-proposal.json",
        _encode(
            {
                "schema_version": 1,
                "status": "draft_unregistered",
                "source_version": VERSION,
                "existing_panel_amendment": False,
                "forecast_eligible_rows": 0,
                "required_before_registration": [
                    "independent_native_unit_contract_gpu_count_vram_and_tax_review",
                    "raw_body_and_claim_review",
                    "training_and_redistribution_rights_review",
                    "repeated_fresh_exact_contract_captures",
                    "history_and_variability_readiness",
                    "future_cohort_and_forecast_protocol_lock",
                ],
                "historical_availability": "Current capture does not certify availability at effectiveStartDate or publicationDate.",
                "aws_compact_limitations": "Payload omits billing unit, GPU count and tenancy; retain native prices as candidates.",
                "azure_limitations": "VM hourly meter is not a verified per-GPU quote until independent unit/specification review.",
                "lium_limitations": "Live USD/GPU-hour asks are not executed transactions; unknown availability and missing contract fields stay quarantined. Rights and future registration remain pending.",
                "legacy_azure_alias": "Standard_ND96asr_A100_v4 is quarantined and never assigned the documented ND96amsr_A100_v4 80GB specification.",
            }
        )
        + b"\n",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--providers", choices=("azure", "aws", "both", "lium", "all"), default="both")
    parser.add_argument("--azure-max-pages", type=int, default=2)
    args = parser.parse_args()
    result = collect_provider_quotes(args.root, providers=args.providers, azure_max_pages=args.azure_max_pages)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
