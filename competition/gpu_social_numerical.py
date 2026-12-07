"""Fit a fixed price-only ridge reference with time-separated residual calibration."""

import math
from datetime import UTC, date, datetime, time, timedelta
from types import MappingProxyType

from competition.gpu_evidence_coverage import canonical_digest, validate_origin_packet

DEFAULT_CONFIG = MappingProxyType(
    {
        "ridge_alpha": 10.0,
        "history_window_days": 180,
        "min_history_days": 56,
        "min_fit_pairs": 32,
        "calibration_pairs": 8,
    }
)
FEATURE_LAGS = (1, 7, 14)
FEATURE_NAMES = (
    "log_price",
    "log_return_1d",
    "log_return_7d",
    "log_return_14d",
    "missing_log_price",
    "missing_log_return_1d",
    "missing_log_return_7d",
    "missing_log_return_14d",
)
QUANTILE_LEVELS = (0.1, 0.5, 0.9)


def _stamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("numerical_timestamp_requires_timezone")
    return stamp.astimezone(UTC)


def resolve_numerical_config(config: dict | None) -> dict:
    """Return complete fixed settings, rejecting unknown keys or weakened readiness minima."""
    if config is None:
        config = {}
    if not isinstance(config, dict) or not set(config) <= DEFAULT_CONFIG.keys():
        raise ValueError("numerical_config_contains_unknown_fields")
    resolved = {**DEFAULT_CONFIG, **config}
    alpha = resolved["ridge_alpha"]
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("numerical_ridge_alpha_requires_positive_finite_number")
    resolved["ridge_alpha"] = float(alpha)
    for name in ("history_window_days", "min_history_days", "min_fit_pairs", "calibration_pairs"):
        if type(resolved[name]) is not int or resolved[name] < DEFAULT_CONFIG[name]:
            raise ValueError("numerical_config_weakens_readiness_minimum:" + name)
    if resolved["history_window_days"] < resolved["min_history_days"]:
        raise ValueError("numerical_history_window_shorter_than_minimum")
    return resolved


def _features(history: dict[date, dict], origin: date, cutoff_time: time) -> list[float | None]:
    cutoff = datetime.combine(origin, cutoff_time, UTC)
    anchor = history[origin]
    log_price = math.log(anchor["price"])
    result = [log_price]
    for lag in FEATURE_LAGS:
        prior = history.get(origin - timedelta(days=lag))
        result.append(
            log_price - math.log(prior["price"])
            if prior is not None and prior["available_at"] <= cutoff
            else None
        )
    return result


def _fit_scaling(rows: list[list[float | None]]) -> tuple[list[float], list[float], list[float], list[list[float]]]:
    imputation = []
    for column in range(4):
        present = [row[column] for row in rows if row[column] is not None]
        imputation.append(math.fsum(present) / len(present) if present else 0.0)
    expanded = [
        [imputation[index] if value is None else value for index, value in enumerate(row)]
        + [float(value is None) for value in row]
        for row in rows
    ]
    means = [math.fsum(row[column] for row in expanded) / len(expanded) for column in range(8)]
    scales = [
        math.sqrt(math.fsum((row[column] - means[column]) ** 2 for row in expanded) / len(expanded)) or 1.0
        for column in range(8)
    ]
    design = [[1.0] + [(value - mean) / scale for value, mean, scale in zip(row, means, scales, strict=True)] for row in expanded]
    return imputation, means, scales, design


def _design(row: list[float | None], imputation: list[float], means: list[float], scales: list[float]) -> list[float]:
    expanded = [imputation[index] if value is None else value for index, value in enumerate(row)] + [
        float(value is None) for value in row
    ]
    return [1.0] + [(value - mean) / scale for value, mean, scale in zip(expanded, means, scales, strict=True)]


def _solve_ridge(design: list[list[float]], targets: list[float], alpha: float) -> list[float]:
    dimensions = len(design[0])
    matrix = [
        [
            math.fsum(row[left] * row[right] for row in design) + (alpha if left == right and left else 0.0)
            for right in range(dimensions)
        ]
        + [math.fsum(row[left] * target for row, target in zip(design, targets, strict=True))]
        for left in range(dimensions)
    ]
    for column in range(dimensions):
        pivot = max(range(column, dimensions), key=lambda row: abs(matrix[row][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        divisor = matrix[column][column]
        if not math.isfinite(divisor) or divisor == 0:
            raise ValueError("numerical_ridge_system_singular_or_nonfinite")
        matrix[column] = [value / divisor for value in matrix[column]]
        for row in range(dimensions):
            if row == column:
                continue
            factor = matrix[row][column]
            matrix[row] = [left - factor * right for left, right in zip(matrix[row], matrix[column], strict=True)]
    coefficients = [row[-1] for row in matrix]
    if not all(math.isfinite(value) for value in coefficients):
        raise ValueError("numerical_ridge_coefficients_nonfinite")
    return coefficients


def _quantile(values: list[float], level: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * level
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _dot(left: list[float], right: list[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def predict_quantiles(historypacket: dict, horizon: int, config: dict | None = None) -> tuple[list[float] | None, dict]:
    """Return positive ordered price quantiles and an auditable fitted state, or explicit data insufficiency."""
    validate_origin_packet(historypacket)
    if type(horizon) is not int or horizon not in (1, 3, 7):
        raise ValueError("numerical_horizon_requires_one_three_or_seven_days")
    resolved = resolve_numerical_config(config)
    origin, cutoff = date.fromisoformat(historypacket["origin_date"]), _stamp(historypacket["cutoff_at"])
    lower = origin - timedelta(days=resolved["history_window_days"] - 1)
    cutoff_time = cutoff.time()
    history, input_rows = {}, []
    for row in historypacket["history"]:
        quote, available = _stamp(row["quote_at"]), _stamp(row["available_at"])
        if available < quote:
            raise ValueError("numerical_availability_precedes_quote")
        if quote.date() < lower:
            continue
        price = row["price_usd_per_gpu_hour"]
        history[quote.date()] = {
            "price": price,
            "quote_at": quote,
            "available_at": available,
            "content_sha256": row["content_sha256"],
        }
        input_rows.append({name: row[name] for name in ("quote_at", "available_at", "price_usd_per_gpu_hour", "content_sha256")})
    input_rows.sort(key=lambda row: row["quote_at"])
    metadata = {
        "method": "ridge-residual-v1",
        "feature_scope": "price_only",
        "config": resolved,
        "config_sha256": canonical_digest(resolved),
        "feature_names": list(FEATURE_NAMES),
        "origin_date": origin.isoformat(),
        "cutoff_at": cutoff.isoformat(),
        "horizon_days": horizon,
        "history_days": len(history),
        "history_window_sha256": canonical_digest(input_rows),
        "fit_pairs": 0,
        "calibration_pairs": 0,
        "model_state_sha256": None,
        "status": "insufficient_data",
    }
    if origin not in history:
        return None, {**metadata, "reason": "origin_price_missing"}
    if len(history) < resolved["min_history_days"]:
        return None, {**metadata, "reason": "insufficient_history_days"}
    pairs = []
    for anchor in sorted(history):
        anchor_cutoff = datetime.combine(anchor, cutoff_time, UTC)
        target = anchor + timedelta(days=horizon)
        if history[anchor]["available_at"] > anchor_cutoff or target not in history:
            continue
        label = history[target]
        maturity = max(label["available_at"], datetime.combine(target + timedelta(days=1), time(), UTC))
        if label["quote_at"] > cutoff or maturity > cutoff:
            continue
        pairs.append(
            {
                "anchor_date": anchor.isoformat(),
                "target_date": target.isoformat(),
                "label_available_at": label["available_at"].isoformat(),
                "label_matured_at": maturity.isoformat(),
                "anchor_content_sha256": history[anchor]["content_sha256"],
                "label_content_sha256": label["content_sha256"],
                "lag_content_sha256": [
                    history[anchor - timedelta(days=lag)]["content_sha256"]
                    if anchor - timedelta(days=lag) in history
                    and history[anchor - timedelta(days=lag)]["available_at"] <= anchor_cutoff
                    else None
                    for lag in FEATURE_LAGS
                ],
                "features": _features(history, anchor, cutoff_time),
                "target_log_return": math.log(label["price"]) - math.log(history[anchor]["price"]),
            }
        )
    metadata["matured_pairs"] = len(pairs)
    if len(pairs) < resolved["min_fit_pairs"] + resolved["calibration_pairs"]:
        return None, {**metadata, "reason": "insufficient_matured_pairs"}
    calibration = pairs[-resolved["calibration_pairs"] :]
    calibration_cutoff = datetime.combine(date.fromisoformat(calibration[0]["anchor_date"]), cutoff_time, UTC)
    fit = [
        row
        for row in pairs[: -resolved["calibration_pairs"]]
        if _stamp(row["label_matured_at"]) <= calibration_cutoff
    ]
    metadata.update(
        {
            "fit_pairs": len(fit),
            "calibration_pairs": len(calibration),
            "fit_as_of": calibration_cutoff.isoformat(),
            "fit_anchor_dates": [row["anchor_date"] for row in fit],
            "fit_target_dates": [row["target_date"] for row in fit],
            "fit_label_matured_at": [row["label_matured_at"] for row in fit],
            "calibration_anchor_dates": [row["anchor_date"] for row in calibration],
            "calibration_target_dates": [row["target_date"] for row in calibration],
            "calibration_label_matured_at": [row["label_matured_at"] for row in calibration],
            "fit_window_sha256": canonical_digest(fit),
            "calibration_window_sha256": canonical_digest(calibration),
            "embargoed_pairs": len(pairs) - len(calibration) - len(fit),
        }
    )
    if len(fit) < resolved["min_fit_pairs"]:
        return None, {**metadata, "reason": "insufficient_purged_fit_pairs"}
    imputation, means, scales, design = _fit_scaling([row["features"] for row in fit])
    coefficients = _solve_ridge(design, [row["target_log_return"] for row in fit], resolved["ridge_alpha"])
    residuals = [
        row["target_log_return"] - _dot(_design(row["features"], imputation, means, scales), coefficients)
        for row in calibration
    ]
    residual_quantiles = [_quantile(residuals, level) for level in QUANTILE_LEVELS]
    state = {"imputation": imputation, "means": means, "scales": scales, "coefficients": coefficients}
    fit_state_sha256 = canonical_digest(state)
    prediction = _dot(_design(_features(history, origin, cutoff_time), imputation, means, scales), coefficients)
    try:
        quantiles = [math.exp(math.log(history[origin]["price"]) + prediction + residual) for residual in residual_quantiles]
    except OverflowError:
        return None, {**metadata, "reason": "numerical_quantile_overflow"}
    if not all(math.isfinite(value) and value > 0 for value in quantiles) or quantiles != sorted(quantiles):
        return None, {**metadata, "reason": "numerical_quantiles_invalid"}
    state.update({"residual_quantiles": residual_quantiles, "config_sha256": metadata["config_sha256"]})
    return quantiles, {
        **metadata,
        "status": "ok",
        "reason": None,
        "calibration_status": "heldout_residual_empirical_no_coverage_guarantee",
        "fitted_state": state,
        "fit_state_sha256": fit_state_sha256,
        "model_state_sha256": canonical_digest(state),
    }
