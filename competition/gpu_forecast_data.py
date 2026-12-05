"""Export verified retained GPU forecasting tasks as Halo categorical-choice conversations.

The pinned reference supplies the original prompt; conversion performs no collection or model calls.
"""

import argparse
import hashlib
import importlib
import json
import math
import string
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

REFERENCE_COMMIT = "cd03a8e71a2a693ab898f67b70b46ecd0c27b89d"
HORIZONS = (1, 3, 7)
IDENTITY_FIELDS = (
    "source_id",
    "provider",
    "gpu_model",
    "instrument_class",
    "pricing_tier",
    "sku_raw",
    "region_canonical",
    "gpu_count",
    "gpu_memory_gb",
)
METADATA_FIELDS = IDENTITY_FIELDS + ("series_id", "region", "family", "benchmark_contract", "unit")
RETAINED_DATASETS = MappingProxyType(
    {
        "market-state-v19": "867aad80b4418d6963222dd7c7f6f108602ab55c4ca9ac048df119290cfb3a99",
        "ce-continuation-v21": "2921b5ee09b24e4f18d59565a5ac7057e0673cfa31c5489de4706ce6c01dc720",
    }
)
REFERENCE_FILES = MappingProxyType(
    {
        "src/compute_forecast/__init__.py": "d79ae79055873e791077ba60d4033263bf6f0e1fd329c1eb1c82a5174a1359b4",
        "src/compute_forecast/probability_v18.py": "b27a07c03a3b2e71ca2c21207edbb0593da613927f614f396d65284c4ae3b00b",
        "src/compute_forecast/market_state_v19.py": "221e7a5d51d5a600f5934edaecd2dcab7d7937b8f479f283e42dde4c3e3dcf7c",
        "configs/market-state-v19.json": "af92182e207b90d1f5937ed57f358bdf71220b52ff0debec385adc977d5f7bf0",
        "configs/ce-continuation-v21.json": "7305563b3947375310ab0fbba4261b1c07e61c3834fdac53c12819e3761668bf",
    }
)
DECISION_SOURCE = (
    "https://github.com/thinking-machines-lab/tinker-cookbook/blob/v0.6.1/"
    "tinker_cookbook/recipes/decisions/decision.py"
)


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _unique_object(pairs) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_object)


def _day(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value or date(2026, 11, 7) <= day <= date(2026, 11, 13):
        raise ValueError("Noncanonical date or protected November 7–13 observation")
    return day


def _number(value, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Expected a finite number, positive where required")
    return value


def _validate_task(task: dict, phase: str, rules: dict) -> None:
    origin = _day(task["origin"])
    if origin > _day(rules["history_cutoff"]):
        raise ValueError("Origin exceeds retained history cutoff")
    if phase == "training":
        if origin > _day(rules["train_origins_through"]):
            raise ValueError("Training origin exceeds the registered boundary")
    elif task["origin"] not in rules[phase + "_origins"]:
        raise ValueError(f"Unregistered {phase} origin")
    expected_days = [(origin + timedelta(days=h)).isoformat() for h in HORIZONS]
    if task["target_dates"] != expected_days or len(task["outcomes"]) != len(HORIZONS):
        raise ValueError("Target dates must be exactly 1/3/7 calendar days after origin")
    for target in expected_days:
        if _day(target) > _day(rules["history_cutoff"]):
            raise ValueError("Target exceeds retained history cutoff")
    if phase == "training" and expected_days[-1] > rules["train_labels_through"]:
        raise ValueError("Training label exceeds the registered boundary")
    anchor = _number(task["anchor"], positive=True)
    for outcome in task["outcomes"]:
        _number(outcome, positive=True)
    metadata = task["metadata"]
    identity = {key: metadata[key] for key in IDENTITY_FIELDS}
    expected_id = "pack-market-v19-" + canonical_digest(identity)[:24]
    if task["series_id"] != expected_id or metadata["series_id"] != expected_id:
        raise ValueError("Series ID differs from the source/provider/SKU/region/node identity")
    if task["task_id"] != expected_id + "|" + task["origin"]:
        raise ValueError("Task ID differs from its series and origin")
    if (
        metadata["source_id"] not in ("afhubbard", "gpurentalprices", "fastgpu_daily")
        or not metadata["gpu_model"].startswith(("A100", "H100"))
        or metadata["instrument_class"] not in ("hyperscaler_spot", "neocloud_rate_card")
        or metadata["pricing_tier"] not in ("spot", "on_demand")
        or metadata.get("unit") != "USD per GPU-hour"
        or not metadata["provider"]
        or not metadata["sku_raw"]
        or metadata.get("region") != metadata["region_canonical"]
    ):
        raise ValueError("Unsupported target identity, units or source")
    context = task["context"]
    days = [row["date"] for row in context]
    window = rules["context_calendar_days"]
    if (
        len(context) < rules["min_context_observations"]
        or len(context) > window
        or days != sorted(set(days))
        or not days
        or days[-1] != task["origin"]
        or task["context_missing_days"] != window - len(context)
    ):
        raise ValueError("Invalid ordered context or missing-day count")
    bound = datetime.combine(origin + timedelta(days=1), datetime.min.time(), UTC)
    for row in context:
        day = _day(row["date"])
        if not origin - timedelta(days=window - 1) <= day <= origin:
            raise ValueError("Future observation or observation outside the context window")
        _number(row["value"], positive=True)
        available = datetime.fromisoformat(row["available_at"].replace("Z", "+00:00"))
        if available.tzinfo is None or available.astimezone(UTC) >= bound:
            raise ValueError("Context availability requires an origin-safe timezone-aware timestamp")
        if available.astimezone(UTC).date() != day:
            raise ValueError("Context snapshot timestamp and observation day differ")
    if context[-1]["value"] != anchor:
        raise ValueError("Anchor differs from the observed origin price")


def _messages(decision_text: str, prices: list[float], log_levels: list[float]) -> list[dict]:
    choices = []
    for index, (price, change) in enumerate(zip(prices, log_levels, strict=True)):
        description = f"Future price {price:.10g} USD per GPU-hour; log change {change:.8g}"
        if change == 0:
            description += "; unchanged price"
        choices.append(f'choice#{string.ascii_uppercase[index]} = "{index}": {description}')
    return [
        {
            "role": "system",
            "content": "Answer the user's question by picking exactly one of the choices they supply. "
            "Reply with the id of your choice, written as `choice#?`, and nothing else.",
        },
        {
            "role": "user",
            "content": decision_text
            + "\n\nChoices (your answer must be exactly one of these):\n"
            + "\n".join(choices),
        },
    ]


def build_export(dataset: dict, audit: dict, protocol: dict, prompt_builder, *, arm="price", corpus="same") -> dict:
    """Validate retained tasks and separate training conversations, dev prompts and dev truth."""
    study = dataset["study_id"]
    if study not in RETAINED_DATASETS or audit["study_id"] != study or protocol["study_id"] != study:
        raise ValueError("Unknown or inconsistent retained study")
    if canonical_digest(dataset) != audit["dataset_sha256"]:
        raise ValueError("Dataset hash differs from its retained audit")
    if (
        canonical_digest(protocol) != dataset["protocol_sha256"]
        or dataset["protocol_sha256"] != audit["protocol_sha256"]
    ):
        raise ValueError("Protocol hash differs from the retained dataset or audit")
    if dataset.get("protected_outcomes_loaded", False) is not False:
        raise ValueError("Dataset declares protected outcomes")
    if protocol["model"]["base"] != "Qwen/Qwen3.5-4B" or protocol["model"]["renderer"] != "qwen3_5_disable_thinking":
        raise ValueError("Unexpected model or source renderer")
    if arm not in ("price", "market") or corpus not in ("same", "expanded"):
        raise ValueError("Unknown arm or training corpus")
    if study == "market-state-v19":
        if audit.get("training_ready") is not True or corpus != "same":
            raise ValueError("Original corpus is unready or expanded corpus requested for v19")
        groups = dataset["groups"]
    else:
        if arm != "price" or audit.get(corpus + "_ready") is not True:
            raise ValueError("v21 requires a ready retained corpus and its registered price-only input")
        if set(dataset["groups"]) != {"development", "retrospective"}:
            raise ValueError("Continuation evaluation groups must not contain training tasks")
        training = dataset["training"][corpus]
        if canonical_digest(training) != audit["training_corpus_sha256"][corpus]:
            raise ValueError("Training corpus hash differs from its audit")
        if dataset["parent_dataset_sha256"] != protocol["parent"]["dataset_sha256"]:
            raise ValueError("Continuation parent dataset differs from registration")
        groups = {"training": training, **dataset["groups"]}
        for phase in ("development", "retrospective"):
            if canonical_digest(groups[phase]) != audit["evaluation_unchanged"][phase + "_sha256"]:
                raise ValueError("Retained evaluation tasks changed")
    if set(groups) != {"training", "development", "retrospective"} or not all(groups.values()):
        raise ValueError("All three retained chronological phases are required")
    levels = dataset["log_levels"]
    if len(levels) != 19 or levels[9] != 0 or any(a >= b for a, b in zip(levels, levels[1:], strict=False)):
        raise ValueError("Expected 19 strictly ordered frozen log-price levels with zero at index 9")
    for level in levels:
        _number(level)
    rules = protocol["data"]
    if tuple(rules["horizons"]) != HORIZONS:
        raise ValueError("Registered horizon set changed")
    seen = set()
    for phase, tasks in groups.items():
        for task in tasks:
            if task["task_id"] in seen:
                raise ValueError("Duplicate task across or within chronological phases")
            seen.add(task["task_id"])
            _validate_task(task, phase, rules)
    for earlier, later in (("training", "development"), ("development", "retrospective")):
        if max(t["target_dates"][-1] for t in groups[earlier]) > min(t["origin"] for t in groups[later]):
            raise ValueError("Labels cross the next phase's origin boundary")
    output = {"train": [], "dev": [], "dev-labels": []}
    for phase, destination in (("training", "train"), ("development", "dev")):
        for task in groups[phase]:
            clean = {
                key: task[key]
                for key in ("task_id", "series_id", "origin", "anchor", "context_missing_days", "market_state")
            }
            clean["arm"] = arm
            clean["metadata"] = {key: task["metadata"].get(key) for key in METADATA_FIELDS}
            clean["context"] = [
                {key: row[key] for key in ("date", "value", "available_at")} for row in task["context"]
            ]
            prices = [task["anchor"] * math.exp(level) for level in levels]
            if any(not math.isfinite(price) or price <= 0 for price in prices):
                raise ValueError("Frozen support produces invalid prices")
            for position, horizon in enumerate(HORIZONS):
                text = prompt_builder(clean, horizon)
                messages = _messages(text, prices, levels)
                label = min(range(19), key=lambda i: (abs(prices[i] - task["outcomes"][position]), i))
                answer = "choice#" + string.ascii_uppercase[label]
                row_id = task["task_id"] + "|h" + str(horizon)
                row = {
                    "id": row_id,
                    "task_id": task["task_id"],
                    "series_id": task["series_id"],
                    "origin": task["origin"],
                    "horizon_days": horizon,
                    "arm": arm,
                    "messages": messages,
                    "support_prices": prices,
                    "decision_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
                if phase == "training":
                    messages.append({"role": "assistant", "content": answer})
                else:
                    output["dev-labels"].append(
                        {
                            "id": row_id,
                            "target_date": task["target_dates"][position],
                            "outcome_price": task["outcomes"][position],
                            "label_index": label,
                            "answer": answer,
                        }
                    )
                output[destination].append(row)
    output["manifest"] = {
        "model": protocol["model"]["base"],
        "source_study": study,
        "arm": arm,
        "corpus": corpus,
        "dataset_sha256": canonical_digest(dataset),
        "protocol_sha256": canonical_digest(protocol),
        "audit_sha256": canonical_digest(audit),
        "log_levels": levels,
        "answer_prefix": "choice#",
        "choice_ids": list(string.ascii_uppercase[:19]),
        "horizons": list(HORIZONS),
        "phase_windows": {phase: len(tasks) for phase, tasks in groups.items()},
        "retrospective": "Validated but not exported; previously opened dependent historical dates, not an untouched test",
        "serialization": "Pinned cookbook 0.6.1 choice messages; Halo Qwen3.5 native chat template with thinking disabled",
        "objective_difference": "Halo assistant-span SFT includes the role header, native empty-think prefill, reply and EOS; differs from original Tinker CE normalized over 19 answer tokens; no exact-loss or historical-metric equivalence claimed",
        "source_attribution": "Pacific Machines gpu-price-pack v0.1.1-handover, CC BY 4.0 compilation; component rights retained in source audit",
        "forecast_scope": "Advertised source/provider/configuration daily quote medians, USD/GPU-hour; no social inputs in this retained corpus",
    }
    return output


def _load_reference(repo: Path):
    if (repo / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        if head != REFERENCE_COMMIT:
            raise ValueError("Reference checkout must be at the pinned source commit")
    hashes = {}
    for name, expected in REFERENCE_FILES.items():
        actual = hashlib.sha256((repo / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Reference file differs from its pinned commit: {name}")
        hashes[name] = actual
    if "compute_forecast" in sys.modules:
        raise ValueError("Reference package already imported; run conversion in a fresh process")
    sys.path.insert(0, str(repo / "src"))
    module = importlib.import_module("compute_forecast.market_state_v19")
    if Path(module.__file__).resolve() != (repo / "src/compute_forecast/market_state_v19.py").resolve():
        raise ValueError("Imported prompt builder is outside the verified reference checkout")
    return module.prompt, hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--reference-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("price", "market"), default="price")
    parser.add_argument("--corpus", choices=("same", "expanded"), default="same")
    args = parser.parse_args()
    dataset, audit = _read(args.dataset), _read(args.audit)
    if canonical_digest(dataset) != RETAINED_DATASETS.get(dataset.get("study_id")):
        raise ValueError("Input does not match either approved immutable retained dataset")
    builder, source_hashes = _load_reference(args.reference_repo.resolve())
    protocol_path = args.reference_repo / "configs" / (dataset["study_id"] + ".json")
    output = build_export(dataset, audit, _read(protocol_path), builder, arm=args.arm, corpus=args.corpus)
    paths = {name: args.output_dir / (name + ".jsonl") for name in ("train", "dev", "dev-labels")}
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists() or any(path.exists() for path in paths.values()):
        raise ValueError("Output files already exist; choose a fresh directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, path in paths.items():
        raw = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in output[name]).encode()
        with path.open("xb") as stream:
            stream.write(raw)
        files[name] = {"path": path.name, "rows": len(output[name]), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {
        **output["manifest"],
        "reference_commit": REFERENCE_COMMIT,
        "reference_file_sha256": source_hashes,
        "decision_contract_source": DECISION_SOURCE,
        "input_file_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "converter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": files,
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
