"""Generate and score a full owned test split with the native base and provided adapters.

Run inside the unmodified official Halo image. This command installs nothing,
uses public downloads without a token, uploads nothing and writes outside the
checkout. A released protocol must bind the exact test and adapter artifacts.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from competition import gpu_grounding_data as data
from competition.gpu_grounding_comparison import compare_reports
from competition.gpu_grounding_eval import evaluate_predictions, load_jsonl
from competition.gpu_grounding_registered_run import retained_predictions

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
PREPARATION_WALL_SECONDS = 1200
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "competition/gpu_grounding_data.py",
    "competition/gpu_grounding_eval.py",
    "competition/gpu_grounding_native_eval.py",
    "competition/gpu_grounding_native_model.py",
    "competition/gpu_grounding_native_protocol.py",
    "competition/gpu_grounding_comparison.py",
    "competition/gpu_grounding_registered_run.py",
    "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
    "competition/gpu_evidence_reproduce.py",
    "competition/gpu_evidence_reproduce_worker.py",
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def outside_checkout(path):
    path = Path(path).expanduser().resolve()
    if path == ROOT or path.is_relative_to(ROOT):
        raise ValueError("Outputs and caches must be outside the repository")
    return path


def parse_adapters(values):
    result = []
    for value in values:
        label, separator, reference = value.partition("=")
        if not separator:
            label, reference = "17", value
        if label not in {"17", "29", "43"} or not reference:
            raise ValueError("Use17=ADAPTER,29=ADAPTER,43=ADAPTER; one unlabeled adapter means17")
        local = Path(reference).expanduser()
        if local.is_dir():
            spec = {"kind": "local", "path": str(local.resolve())}
        else:
            match = re.fullmatch(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})", reference)
            if match is None:
                raise ValueError("A remote adapter requires an explicit public owner/repo@40hexrevision")
            spec = {"kind": "public_hf", "repo_id": match.group(1), "revision": match.group(2)}
        result.append({"seed": int(label), "adapter": spec})
    seeds = [row["seed"] for row in result]
    if seeds not in ([17], [17, 29, 43]) and sorted(seeds) != [17, 29, 43]:
        raise ValueError("Provide canonical17 only, or all three distinct17/29/43 adapters")
    return sorted(result, key=lambda row: row["seed"])


def read_protocol(path, pairs):
    protocol = json.loads(Path(path).read_text())
    if (
        protocol.get("schema_version") != "gpu-evidence-public-reproduction-v1"
        or protocol.get("ready_for_public_reproduction") is not True
    ):
        raise ValueError("Use the completed public release protocol after primary freeze")
    if protocol["model"] != MODEL or protocol["model_revision"] != REVISION or protocol["dataset_seed"] != 17:
        raise ValueError("Released model or dataset revision differs from the canonical experiment")
    for name in SOURCE_FILES:
        if protocol["source_sha256"].get(name) != sha(ROOT / name):
            raise ValueError("A frozen generator, native loader, renderer or scorer changed: " + name)
    for key in ("primary_frozen_registration_sha256", "test_prompts_sha256", "test_gold_sha256"):
        if re.fullmatch(r"[0-9a-f]{64}", str(protocol.get(key))) is None:
            raise ValueError("Release protocol needs its real frozen artifact hash: " + key)
    for pair in pairs:
        for key in ("adapter_weight_sha256_by_seed", "adapter_config_sha256_by_seed"):
            expected = protocol.get(key, {}).get(str(pair["seed"]))
            if re.fullmatch(r"[0-9a-f]{64}", str(expected)) is None:
                raise ValueError("The release protocol does not bind this seed's canonical adapter artifact: " + key)
    return protocol


def export_test(destination, protocol):
    """Open final synthetic facts only after the released protocol validates."""
    cases = [case for case in data.build_cases(17) if case["split"] == "test"]
    prompts = data.build_presentations(cases)
    if len(cases) != 160 or len(prompts) != 480 or len({case["family_id"] for case in cases}) != 40:
        raise ValueError("The canonical final-test geometry changed")
    destination.mkdir()
    for name, rows in (("test.gold.jsonl", cases), ("test.prompts.jsonl", prompts)):
        (destination / name).write_text("".join(data.canonical_json(row) + "\n" for row in rows))
    if (
        sha(destination / "test.prompts.jsonl") != protocol["test_prompts_sha256"]
        or sha(destination / "test.gold.jsonl") != protocol["test_gold_sha256"]
    ):
        raise ValueError("Generated final data differs from the released canonical files")
    manifest = {
        "schema_version": "gpu-evidence-public-test-export-v1",
        "dataset_seed": 17,
        "base_questions": 160,
        "presentations": 480,
        "families": 40,
        "scope": "Owned controlled scenario generalization with shared question/source grammars, not natural news or forecasting skill.",
        "files": {path.name: sha(path) for path in destination.iterdir()},
    }
    write_json(destination / "manifest.json", manifest)
    return manifest


def reproduce(args, *, dataset_kind="main", export_dataset=None):
    pairs = parse_adapters(args.adapter)
    protocol = read_protocol(args.release_protocol, pairs)
    if dataset_kind not in {"main", "transfer"} or (dataset_kind == "main" and export_dataset is not None):
        raise ValueError("Use the canonical main exporter or the separately sealed transfer exporter")
    if dataset_kind == "transfer" and (len(pairs) != 1 or pairs[0]["seed"] != 17 or export_dataset is None):
        raise ValueError("The sealed secondary protocol reproduces canonical seed17 only")
    output = outside_checkout(args.output_dir)
    if output.exists():
        raise ValueError("Output directory already exists; never overwrite or silently resume predictions")
    cache = outside_checkout(args.cache_dir) if args.cache_dir else output / "cache"
    output.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset"
    exported = export_test(dataset, protocol) if dataset_kind == "main" else export_dataset(dataset)
    split = "test" if dataset_kind == "main" else "transfer"
    expected_rows = 480 if dataset_kind == "main" else 240
    stage_wall_seconds = 3150 if dataset_kind == "main" else 1500
    process_wall_seconds = 3300 if dataset_kind == "main" else 1560
    config = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "chat_template": str(ROOT / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"),
        "reset_sinks": False,
        "train_sinks": False,
        "attn_implementation": "eager",
    }
    config_path = output / "native-config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    source_hashes = {name: sha(ROOT / name) for name in SOURCE_FILES}
    policy = {
        "max_prompt_tokens": 4096,
        "max_generated_tokens": 2048,
        "do_sample": False,
        "gptoss_sinks": "live_frozen",
        "native_final_prefill": True,
        "all_failures_retained": True,
        "stage_wall_seconds": stage_wall_seconds,
        "artifact_preparation_wall_seconds": PREPARATION_WALL_SECONDS,
    }
    header = {
        "schema_version": "gpu-evidence-public-reproduction-run-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "release_protocol_sha256": sha(args.release_protocol),
        "source_sha256": source_hashes,
        "model": MODEL,
        "model_revision": REVISION,
        "config_sha256": sha(config_path),
        "dataset_sha256": sha(dataset / "manifest.json"),
        "policy": policy,
        "pairs": pairs,
        "dataset_kind": dataset_kind,
        "dataset_scope": exported["scope"],
        "no_uploads": True,
        "no_installation": True,
        "public_downloads_anonymous": True,
        "mode": "secondary_transfer_single_adapter_reproduction"
        if dataset_kind == "transfer"
        else "canonical_single_adapter_reproduction"
        if len(pairs) == 1
        else "three_adapter_primary_mean_reproduction",
        "seed_label_basis": "Canonical adapter arguments checked against per-seed weight and configuration hashes.",
    }
    write_json(output / "run-manifest.json", header)
    common = {
        "dataset_sha256": header["dataset_sha256"],
        "protocol_sha256": sha(output / "run-manifest.json"),
        "evaluation_policy_sha256": data.digest(policy),
    }
    environment = {
        **os.environ,
        "HF_HOME": str(cache),
        "HF_HUB_CACHE": str(cache / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(cache / "hub"),
        "TRANSFORMERS_CACHE": str(cache / "hub"),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_DISABLED": "true",
    }
    # Complete all public downloads and adapter-integrity checks before the
    # first model response, so a cold cache cannot shorten only the base run.
    for pair in pairs:
        preparation = {
            "role": "sft",
            "seed": pair["seed"],
            "adapter": pair["adapter"],
            "adapter_expected_sha256": protocol["adapter_weight_sha256_by_seed"][str(pair["seed"])],
            "adapter_config_expected_sha256": protocol["adapter_config_sha256_by_seed"][str(pair["seed"])],
            "config": str(config_path),
            "output": str(output / f"prepared-seed{pair['seed']}"),
            "cache": str(cache),
            "prepare_only": True,
        }
        preparation_path = output / f"prepare-seed{pair['seed']}-request.json"
        write_json(preparation_path, preparation)
        with (output / f"prepare-seed{pair['seed']}.log").open("x") as log:
            try:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "competition.gpu_evidence_reproduce_worker",
                        "--request",
                        str(preparation_path),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    timeout=PREPARATION_WALL_SECONDS,
                )
                returncode = process.returncode
            except subprocess.TimeoutExpired:
                returncode = 124
        if returncode:
            write_json(
                output / "completion.json",
                {
                    "status": "artifact_preparation_failed",
                    "seed": pair["seed"],
                    "returncode": returncode,
                    "preparation_wall_seconds": PREPARATION_WALL_SECONDS,
                    "model_responses_generated": 0,
                },
            )
            return 1
    reports, failures = [], []
    for pair in pairs:
        report_pair = {"seed": pair["seed"]}
        for role in ("base", "sft"):
            target = output / f"{role}-seed{pair['seed']}"
            request = {
                "role": role,
                "seed": pair["seed"],
                "adapter": pair["adapter"] if role == "sft" else None,
                "adapter_expected_sha256": protocol["adapter_weight_sha256_by_seed"][str(pair["seed"])],
                "adapter_config_expected_sha256": protocol["adapter_config_sha256_by_seed"][str(pair["seed"])],
                "config": str(config_path),
                "dataset": str(dataset),
                "output": str(target),
                "cache": str(cache),
                "common_identity": common,
                "prompt_filename": split + ".prompts.jsonl",
                "expected_split": split,
                "expected_rows": expected_rows,
                "expected_prompts_sha256": exported["files"][split + ".prompts.jsonl"],
                "stage_wall_seconds": stage_wall_seconds,
                "expected_template_sha256": protocol["source_sha256"][
                    "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
                ],
            }
            request_path = output / f"{role}-seed{pair['seed']}-request.json"
            write_json(request_path, request)
            with (output / f"{role}-seed{pair['seed']}.log").open("x") as log:
                try:
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "competition.gpu_evidence_reproduce_worker",
                            "--request",
                            str(request_path),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=environment,
                        timeout=process_wall_seconds,
                    )
                    returncode = process.returncode
                except subprocess.TimeoutExpired:
                    returncode = 124
            predictions, malformed = retained_predictions(target / "predictions.jsonl")
            if sha(dataset / (split + ".gold.jsonl")) != exported["files"][split + ".gold.jsonl"]:
                raise ValueError("Exported gold bytes changed after canonical verification")
            metrics = evaluate_predictions(load_jsonl(dataset / (split + ".gold.jsonl")), predictions)
            metrics["malformed_prediction_line_numbers"] = malformed
            metrics["run_identity"] = {**common, "seed": pair["seed"], "role": role, "phase": "final"}
            write_json(output / f"{role}-seed{pair['seed']}-metrics.json", metrics)
            report_pair[role + "_report"] = metrics
            if returncode:
                failures.append({"seed": pair["seed"], "role": role, "returncode": returncode})
        reports.append(report_pair)
    comparison = compare_reports(
        reports, common, mode="preview" if len(pairs) == 1 or dataset_kind == "transfer" else "confirmatory"
    )
    comparison["reproduction_mode"] = header["mode"]
    comparison["reproduces_three_checkpoint_aggregation"] = len(pairs) == 3
    comparison["original_headline_measurements_reused"] = False
    comparison["generation_failures"] = failures
    comparison["release_protocol_sha256"] = header["release_protocol_sha256"]
    write_json(output / "comparison.json", comparison)
    write_json(
        output / "completion.json",
        {
            "status": "failed" if failures else "completed",
            "comparison_sha256": sha(output / "comparison.json"),
            "output_dir": str(output),
            "generation_failures": failures,
        },
    )
    sys.stdout.write(
        json.dumps(
            {
                "status": "failed" if failures else "completed",
                "output_dir": str(output),
                "mode": header["mode"],
                "comparison": str(output / "comparison.json"),
            },
            indent=2,
        )
        + "\n"
    )
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-protocol", required=True, type=Path)
    parser.add_argument(
        "--adapter",
        required=True,
        action="append",
        help="[17|29|43=]LOCAL_ADAPTER or seed=public-owner/repo@40hexrevision",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    raise SystemExit(reproduce(args))


if __name__ == "__main__":
    main()
