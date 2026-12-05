"""Score retained development forecasts using 19 conditional answer-token probabilities.

The forced reply prefix and Halo rendering do not reproduce Tinker training or historical metrics.
"""

import argparse
import hashlib
import json
import math
import statistics
import string
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from types import MappingProxyType

import torch
from peft import PeftConfig

from competition.gpu_forecast_data import HORIZONS, REFERENCE_COMMIT, REFERENCE_FILES, RETAINED_DATASETS
from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

CHOICES = tuple(string.ascii_uppercase[:19])
QUANTILES = (0.1, 0.5, 0.9)
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "jinja-templates/qwen3/qwen3.5-native.jinja"
SUPPORTED_EXPORTS = MappingProxyType(
    {
        ("ce-continuation-v21", "price", "same"): (
            16,
            "148adc9f9019483e4e566ee31e84fd3286377dd1ea2a0abda824f9600415ef9a",
            "a987d700ffe1b1472e94383c0c886e9937fdb110c49ff138b3edebff6880e3df",
        )
    }
)


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_evaluation(rows: list[dict], labels: list[dict], manifest: dict) -> dict:
    """Return truth by ID after checking the complete development cohort and ordered support."""
    levels = manifest["log_levels"]
    if (
        manifest["model"] != "Qwen/Qwen3.5-4B"
        or manifest["dataset_sha256"] != RETAINED_DATASETS.get(manifest["source_study"])
        or manifest["reference_commit"] != REFERENCE_COMMIT
        or manifest["reference_file_sha256"] != dict(REFERENCE_FILES)
        or manifest["answer_prefix"] != "choice#"
        or manifest["choice_ids"] != list(CHOICES)
        or manifest["horizons"] != list(HORIZONS)
        or len(levels) != len(CHOICES)
        or not all(_finite(level) for level in levels)
        or levels[9] != 0
        or any(a >= b for a, b in zip(levels, levels[1:], strict=False))
    ):
        raise ValueError("Manifest differs from the retained 19-choice forecasting contract")
    truth = {label["id"]: label for label in labels}
    row_ids = [row["id"] for row in rows]
    if (
        not rows
        or len(set(row_ids)) != len(rows)
        or len(truth) != len(labels)
        or set(row_ids) != truth.keys()
        or len(rows) != manifest["phase_windows"]["development"] * len(HORIZONS)
    ):
        raise ValueError("Development rows and truth must contain the complete unique matching cohort")
    task_horizons = {}
    for row in rows:
        prices, label = row["support_prices"], truth[row["id"]]
        messages = row["messages"]
        origin = date.fromisoformat(row["origin"])
        if (
            row["horizon_days"] not in HORIZONS
            or origin.isoformat() != row["origin"]
            or not row["task_id"].endswith("|" + row["origin"])
            or len(messages) != 2
            or [message["role"] for message in messages] != ["system", "user"]
            or not all(isinstance(message["content"], str) and message["content"] for message in messages)
            or row["id"] != row["task_id"] + "|h" + str(row["horizon_days"])
        ):
            raise ValueError("Evaluation requires prompt-only development rows with registered horizon IDs")
        if label["target_date"] != (origin + timedelta(days=row["horizon_days"])).isoformat():
            raise ValueError("Truth target date must match its origin and 1/3/7-day horizon")
        task_horizons.setdefault(row["task_id"], []).append(row["horizon_days"])
        if (
            len(prices) != len(levels)
            or not all(_finite(price) and price > 0 for price in prices)
            or any(a >= b for a, b in zip(prices, prices[1:], strict=False))
            or any(
                not math.isclose(price, prices[9] * math.exp(level), rel_tol=1e-12)
                for price, level in zip(prices, levels, strict=True)
            )
        ):
            raise ValueError("Row support differs from the manifest's frozen log-price levels")
        outcome = label["outcome_price"]
        if not _finite(outcome) or outcome <= 0:
            raise ValueError("Truth requires a positive finite advertised rental price")
        nearest = min(range(len(prices)), key=lambda i: (abs(prices[i] - outcome), i))
        if (
            type(label["label_index"]) is not int
            or label["label_index"] != nearest
            or label["answer"] != "choice#" + CHOICES[nearest]
        ):
            raise ValueError("Truth label differs from nearest-price assignment with lower-index tie breaking")
    if any(sorted(horizons) != list(HORIZONS) for horizons in task_horizons.values()):
        raise ValueError("Each development task must contain exactly its 1/3/7-day forecasts")
    return truth


def load_evaluation(manifest_path: Path) -> tuple[list[dict], dict, dict]:
    """Load the complete pinned development export; self-declared file hashes cannot change its cohort."""
    manifest = json.loads(manifest_path.read_text())
    scope = tuple(manifest.get(key) for key in ("source_study", "arm", "corpus"))
    signature = SUPPORTED_EXPORTS.get(scope)
    if signature is None:
        raise ValueError("Unsupported evaluation export scope; only pinned, reviewed cohorts can be scored")
    windows, *hashes = signature
    if manifest["phase_windows"]["development"] != windows:
        raise ValueError("Pinned development export window count differs from its manifest")
    loaded = {}
    for name, expected_hash in zip(("dev", "dev-labels"), hashes, strict=True):
        record = manifest["files"][name]
        if Path(record["path"]).name != record["path"]:
            raise ValueError("Manifest development files must be names within the export directory")
        raw = (manifest_path.parent / record["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash or record["sha256"] != expected_hash:
            raise ValueError(f"Pinned development export hash mismatch: {name}")
        loaded[name] = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(loaded[name]) != record["rows"] or record["rows"] != windows * len(HORIZONS):
            raise ValueError(f"Export row count mismatch: {name}")
    truth = validate_evaluation(loaded["dev"], loaded["dev-labels"], manifest)
    return loaded["dev"], truth, manifest


def forecast_quantiles(probabilities: list[float], prices: list[float]) -> list[float]:
    """Use v18's discrete inverse CDF: the first support price with cumulative mass >= tau."""
    if (
        len(probabilities) != len(CHOICES)
        or len(prices) != len(probabilities)
        or not all(_finite(p) and p >= 0 for p in probabilities)
        or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-8)
        or not all(_finite(price) and price > 0 for price in prices)
        or any(a >= b for a, b in zip(prices, prices[1:], strict=False))
    ):
        raise ValueError("Invalid categorical price distribution")
    result = []
    for tau in QUANTILES:
        cumulative, value = 0.0, prices[-1]
        for mass, price in zip(probabilities, prices, strict=True):
            cumulative += mass
            if cumulative >= tau:
                value = price
                break
        result.append(value)
    return result


def score_forecast(
    row: dict, label: dict, logits: list[float], vocabulary_logsumexp: float, greedy_valid: bool
) -> dict:
    """Score finite letter logits while retaining probability mass excluded by conditioning."""
    if len(logits) != len(CHOICES) or not all(_finite(value) for value in logits):
        raise ValueError("Expected 19 finite answer-letter logits")
    if not _finite(vocabulary_logsumexp) or type(greedy_valid) is not bool:
        raise ValueError("Expected a finite vocabulary normalizer and greedy-token validity")
    if (
        row["id"] != label["id"]
        or type(label["label_index"]) is not int
        or not 0 <= label["label_index"] < len(CHOICES)
        or not _finite(label["outcome_price"])
        or label["outcome_price"] <= 0
    ):
        raise ValueError("Forecast and valid truth must have the same ID")
    maximum = max(logits)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in logits))
    if normalizer > vocabulary_logsumexp + 1e-5:
        raise ValueError("Candidate mass exceeds the complete vocabulary mass")
    log_probabilities = [value - normalizer for value in logits]
    probabilities = [math.exp(value) for value in log_probabilities]
    prices, outcome = row["support_prices"], label["outcome_price"]
    quantiles = forecast_quantiles(probabilities, prices)
    losses = [max(tau * (outcome - q), (tau - 1) * (outcome - q)) for tau, q in zip(QUANTILES, quantiles, strict=True)]
    return {
        "id": row["id"],
        "task_id": row["task_id"],
        "origin": row["origin"],
        "horizon_days": row["horizon_days"],
        "target_date": label["target_date"],
        "outcome_price": outcome,
        "label_index": label["label_index"],
        "support_prices": prices,
        "probabilities": probabilities,
        "log_probabilities": log_probabilities,
        "q10": quantiles[0],
        "q50": quantiles[1],
        "q90": quantiles[2],
        "quantile_pinball": dict(zip(("q10", "q50", "q90"), losses, strict=True)),
        "pinball": statistics.mean(losses),
        "label_ce": -log_probabilities[label["label_index"]],
        "invalid_next_token_mass": 1.0 - min(1.0, math.exp(normalizer - vocabulary_logsumexp)),
        "unconditioned_greedy_invalid": not greedy_valid,
        "out_of_support": not prices[0] <= outcome <= prices[-1],
    }


def summarize_forecasts(cells: list[dict]) -> dict:
    """Aggregate every scored cell and each registered forecast horizon without dropping failures."""
    if not cells or len({cell["id"] for cell in cells}) != len(cells):
        raise ValueError("Expected nonempty unique forecast cells")

    def group(rows):
        return {
            "n": len(rows),
            "pinball": statistics.mean(row["pinball"] for row in rows),
            "label_ce": statistics.mean(row["label_ce"] for row in rows),
            "mean_invalid_next_token_mass": statistics.mean(row["invalid_next_token_mass"] for row in rows),
            "unconditioned_greedy_invalid_count": sum(row["unconditioned_greedy_invalid"] for row in rows),
            "out_of_support_count": sum(row["out_of_support"] for row in rows),
            "coverage_80": statistics.mean(row["q10"] <= row["outcome_price"] <= row["q90"] for row in rows),
            "median_mae": statistics.mean(abs(row["q50"] - row["outcome_price"]) for row in rows),
        }

    by_horizon = {}
    for horizon in HORIZONS:
        rows = [cell for cell in cells if cell["horizon_days"] == horizon]
        if not rows:
            raise ValueError("Summary requires all 1/3/7-day horizons")
        by_horizon[str(horizon)] = group(rows)
    return {**group(cells), "by_horizon": by_horizon, "primary_pinball": by_horizon["7"]["pinball"]}


def build_choice_tokens(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Refuse a tokenizer that does not represent every contextual answer letter as one distinct token."""
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not rendered.endswith(ASSISTANT_PREFIX):
        raise ValueError("Native thinking-disabled assistant prefill differs from the SFT marker")
    prefix = rendered + "choice#"
    tokens = tokenizer.encode(prefix, add_special_tokens=False)
    choices = []
    for letter in CHOICES:
        candidate = tokenizer.encode(prefix + letter, add_special_tokens=False)
        if len(candidate) != len(tokens) + 1 or candidate[:-1] != tokens:
            raise ValueError(f"Answer {letter} is not one appended token after the choice# prefix")
        choices.append(candidate[-1])
    if len(set(choices)) != len(CHOICES):
        raise ValueError("Answer letters must map to 19 distinct tokens")
    return tokens, choices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--max-context-tokens", type=int, default=6144)
    args = parser.parse_args()
    rows, truth, manifest = load_evaluation(args.manifest)
    if args.model != manifest["model"] or args.max_context_tokens < 1:
        parser.error("model must match the export; max-context-tokens must be positive")
    if args.predictions.resolve() == args.metrics.resolve() or args.predictions.exists() or args.metrics.exists():
        parser.error("outputs must be different fresh files")
    revision = args.revision
    if args.adapter:
        adapter_config = PeftConfig.from_pretrained(str(args.adapter))
        if adapter_config.base_model_name_or_path != args.model:
            parser.error("model differs from the adapter's recorded base model")
        if revision is not None and revision != adapter_config.revision:
            parser.error("revision differs from the adapter's recorded base revision")
        revision = adapter_config.revision
    processing = load_processing_class(str(args.adapter), trust_remote_code=False) if args.adapter else None
    if processing is None:
        processing = load_processing_class(args.model, revision=revision, trust_remote_code=False)
    if processing is None:
        raise RuntimeError("No tokenizer found in the adapter or base checkpoint")
    tokenizer = resolve_tokenizer(processing)
    template = TEMPLATE_PATH.read_text()
    tokenizer.chat_template = template
    tokenized = [build_choice_tokens(tokenizer, row["messages"]) for row in rows]
    if any(len(tokens) + 1 > args.max_context_tokens for tokens, _choices in tokenized):
        raise ValueError("A development forecast exceeds max-context-tokens; no rows were truncated or skipped")
    if not torch.cuda.is_available():
        raise RuntimeError("Run evaluation inside the Halo GPU image on one CUDA GPU")
    model_kwargs = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "trust_remote_code": False}
    if args.adapter is None:
        model_kwargs.update(revision=revision, text_only=True)
    model = load_model(
        str(args.adapter) if args.adapter else args.model, "causal_lm", is_peft=bool(args.adapter), **model_kwargs
    ).eval()
    torch.cuda.reset_peak_memory_stats()
    cells = []
    for path in (args.predictions, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("x", encoding="utf-8") as stream:
        for row, (tokens, choices) in zip(rows, tokenized, strict=True):
            input_ids = torch.tensor([tokens], device="cuda:0")
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode():
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                values = logits[choices].tolist()
                vocabulary_logsumexp = torch.logsumexp(logits, dim=-1).item()
                greedy_valid = logits.argmax().item() in choices
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            cell = score_forecast(row, truth[row["id"]], values, vocabulary_logsumexp, greedy_valid)
            cell.update(prompt_tokens=len(tokens), forward_seconds=elapsed)
            cells.append(cell)
            stream.write(json.dumps(cell, allow_nan=False) + "\n")
            stream.flush()
    metrics = {
        **summarize_forecasts(cells),
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "model_revision": revision or getattr(model.config, "_commit_hash", None),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "source_dataset_sha256": manifest["dataset_sha256"],
        "development_origins": sorted({row["origin"] for row in rows}),
        "enable_thinking": False,
        "conditioning": "Answer-letter probabilities given native empty-think prefill and forced choice#; normalized over A–S",
        "invalid_mass_scope": "Excluded next-token vocabulary mass after forced prefix; not unconstrained response validity",
        "historical_scope": "Reused historical development cohort, not an untouched prospective test or Tinker-equivalent run",
        "mean_forward_seconds": statistics.mean(cell["forward_seconds"] for cell in cells),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
    }
    with args.metrics.open("x", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
