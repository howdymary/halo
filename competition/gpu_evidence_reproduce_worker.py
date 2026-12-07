"""Prepare public artifacts, then generate fresh native responses for reproduction."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from peft import PeftConfig

from competition.gpu_grounding_eval import load_jsonl
from competition.gpu_grounding_native_eval import MAX_NEW_TOKENS, MAX_PROMPT_TOKENS, generate_rows

GIB = 1024**3
MIN_DISK_BYTES = 50 * GIB
MIN_RAM_BYTES = 64 * GIB
MIN_GPU_FREE_BYTES = 55 * GIB


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nvidia_query_device_id(torch_uuid):
    """Torch may omit the GPU prefix required by nvidia-smi's UUID selector."""
    value = str(torch_uuid)
    if re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
        return "GPU-" + value
    return value  # already-prefixed GPU-/MIG- IDs retain their exact identity


def preflight_problems(facts):
    problems = []
    if facts.get("cache_free_bytes", -1) < MIN_DISK_BYTES:
        problems.append("cache_disk_free_below50GiB")
    if facts.get("effective_available_ram_bytes", -1) < MIN_RAM_BYTES:
        problems.append("available_RAM_below64GiB")
    if facts.get("cuda_available") is not True or facts.get("cuda_device_count") != 1:
        problems.append("exactly_one_CUDA_GPU_required")
    if "H200" not in str(facts.get("cuda_device_name", "")):
        problems.append("frozen_reproduction_requires_H200")
    if facts.get("cuda_free_bytes", -1) < MIN_GPU_FREE_BYTES:
        problems.append("free_GPU_memory_below55GiB")
    if facts.get("nvidia_smi_returncode") != 0 or facts.get("nvidia_smi_gpu_rows") != 1:
        problems.append("nvidia_smi_health_query_failed")
    if facts.get("uncorrected_volatile_ecc_errors") not in (0,):
        problems.append("uncorrected_ECC_errors_or_unverified_ECC_health")
    return problems


def dataset_contract(request):
    split = request.get("expected_split", "test")
    expected_rows = 480 if split == "test" else 240 if split == "transfer" else None
    expected_wall = 3150 if split == "test" else 1500
    if (
        expected_rows is None
        or request.get("expected_rows", 480) != expected_rows
        or request.get("prompt_filename", "test.prompts.jsonl") != split + ".prompts.jsonl"
        or request.get("stage_wall_seconds", 3150) != expected_wall
    ):
        raise ValueError("The requested main/secondary geometry or native wall policy changed")
    return split, expected_rows, expected_wall


def verify_adapter_artifacts(adapter, request, config):
    """The LoRA scale and module configuration are part of the trained artifact."""
    weights = sha(adapter / "adapter_model.safetensors")
    adapter_config = sha(adapter / "adapter_config.json")
    if weights != request["adapter_expected_sha256"]:
        raise ValueError("Provided adapter weights differ from the release's canonical seed artifact")
    if adapter_config != request["adapter_config_expected_sha256"]:
        raise ValueError("Provided adapter config differs from the release's canonical seed artifact")
    saved = PeftConfig.from_pretrained(str(adapter))
    if saved.base_model_name_or_path != config["model_name_or_path"] or saved.revision != config["model_revision"]:
        raise ValueError("Provided adapter belongs to a different base model or revision")
    return weights, adapter_config


def saved_resource_preflight(cache, output):
    """Record actual capacity and GPU health before any model snapshot download."""
    physical = Path(cache).expanduser().resolve()
    facts = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "physical_cache_path": str(physical),
        "requirements": {
            "cache_free_bytes": MIN_DISK_BYTES,
            "available_RAM_bytes": MIN_RAM_BYTES,
            "free_GPU_bytes": MIN_GPU_FREE_BYTES,
            "GPU": "H200",
            "CUDA_devices": 1,
        },
        "probe_errors": [],
    }
    try:
        physical.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(physical)
        facts.update(
            cache_filesystem_device=physical.stat().st_dev, cache_total_bytes=disk.total, cache_free_bytes=disk.free
        )
    except OSError as error:
        facts["probe_errors"].append("disk:" + type(error).__name__)
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            meminfo[name] = int(value.strip().split()[0]) * 1024
        facts["host_available_ram_bytes"] = meminfo["MemAvailable"]
        effective = meminfo["MemAvailable"]
        limit_path, current_path = Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")
        if limit_path.is_file() and current_path.is_file() and limit_path.read_text().strip() != "max":
            remaining = max(0, int(limit_path.read_text()) - int(current_path.read_text()))
            facts["cgroup_remaining_ram_bytes"] = remaining
            effective = min(effective, remaining)
        facts["effective_available_ram_bytes"] = effective
    except (OSError, ValueError, KeyError) as error:
        facts["probe_errors"].append("RAM:" + type(error).__name__)
    try:
        facts["cuda_available"] = torch.cuda.is_available()
        facts["cuda_device_count"] = torch.cuda.device_count()
        if facts["cuda_available"] and facts["cuda_device_count"] == 1:
            facts["cuda_device_name"] = torch.cuda.get_device_name(0)
            facts["cuda_free_bytes"], facts["cuda_total_bytes"] = torch.cuda.mem_get_info(0)
            properties = torch.cuda.get_device_properties(0)
            if getattr(properties, "uuid", None):
                facts["cuda_device_uuid"] = str(properties.uuid)
    except RuntimeError as error:
        facts["probe_errors"].append("CUDA:" + type(error).__name__)
    query = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,temperature.gpu,ecc.errors.uncorrected.volatile.total",
        "--format=csv,noheader,nounits",
    ]
    if facts.get("cuda_device_uuid"):
        facts["nvidia_smi_query_device_id"] = nvidia_query_device_id(facts["cuda_device_uuid"])
        query.append("--id=" + facts["nvidia_smi_query_device_id"])
    try:
        result = subprocess.run(query, capture_output=True, text=True, timeout=15)
        rows = list(csv.reader(io.StringIO(result.stdout.strip()))) if result.stdout.strip() else []
        facts.update(
            nvidia_smi_returncode=result.returncode,
            nvidia_smi_gpu_rows=len(rows),
            nvidia_smi_rows=rows,
            nvidia_smi_stderr=getattr(result, "stderr", "")[:1000],
        )
        if result.returncode == 0 and len(rows) == 1 and len(rows[0]) == 5:
            facts["uncorrected_volatile_ecc_errors"] = int(rows[0][4].strip())
            facts["nvidia_smi_temperature_celsius"] = int(rows[0][3].strip())
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        facts["probe_errors"].append("nvidia-smi:" + type(error).__name__)
    facts["problems"] = preflight_problems(facts)
    facts["status"] = "failed" if facts["problems"] else "passed"
    path = output.parent / (output.name + "-preflight.json")
    path.write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    if facts["problems"]:
        raise RuntimeError("Resource preflight failed before model download; inspect " + str(path))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    config = yaml.safe_load(Path(request["config"]).read_text())
    if MAX_PROMPT_TOKENS != 4096 or MAX_NEW_TOKENS != 2048:
        raise ValueError("The frozen native token allowance changed")
    output = Path(request["output"])
    preflight = saved_resource_preflight(request["cache"], output)
    base_snapshot = Path(
        snapshot_download(
            repo_id=config["model_name_or_path"],
            revision=config["model_revision"],
            token=False,
            cache_dir=str(Path(request["cache"]) / "hub"),
            allow_patterns=["*.safetensors", "*.json", "*.jinja", "tokenizer.*"],
        )
    )
    base_weights = {path.name: sha(path) for path in sorted(base_snapshot.glob("*.safetensors"))}
    if not base_weights:
        raise ValueError("The pinned public base snapshot contains no retained safetensor weights")
    adapter = None
    adapter_weights = None
    adapter_config_hash = None
    if request["role"] == "sft":
        spec = request["adapter"]
        adapter = (
            Path(spec["path"])
            if spec["kind"] == "local"
            else Path(
                snapshot_download(
                    repo_id=spec["repo_id"],
                    revision=spec["revision"],
                    token=False,
                    cache_dir=str(Path(request["cache"]) / "hub"),
                    allow_patterns=["adapter_model.safetensors", "*.json"],
                )
            )
        )
        adapter_weights, adapter_config_hash = verify_adapter_artifacts(adapter, request, config)
    weight_record = {
        "role": request["role"],
        "seed": request["seed"],
        "model": config["model_name_or_path"],
        "base_revision": config["model_revision"],
        "base_snapshot": str(base_snapshot),
        "base_weight_sha256": base_weights,
        "adapter": str(adapter) if adapter else None,
        "adapter_weight_sha256": adapter_weights,
        "adapter_config_sha256": adapter_config_hash,
        "config_sha256": sha(request["config"]),
        "request_sha256": sha(args.request),
        "preflight_sha256": sha(preflight),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_device_count": torch.cuda.device_count(),
        "native_representation": "Frozen Halo native BF16 decode/load with live frozen sinks; raw pinned Hub weight hashes above.",
        "anonymous_public_downloads": True,
    }
    (output.parent / (output.name + "-weights-before-responses.json")).write_text(
        json.dumps(weight_record, indent=2) + "\n"
    )
    if request.get("prepare_only") is True:
        return
    split, expected_rows, expected_wall = dataset_contract(request)
    prompt_path = Path(request["dataset"]) / (split + ".prompts.jsonl")
    if sha(prompt_path) != request["expected_prompts_sha256"]:
        raise ValueError("Prompt bytes changed after canonical main or sealed-transfer verification")
    rows = load_jsonl(prompt_path)
    if len(rows) != expected_rows or any(row["split"] != split for row in rows):
        raise ValueError("Public reproduction must generate every locked presentation in its declared split")
    generate_rows(
        config,
        rows,
        output,
        adapter,
        split,
        sha(prompt_path),
        stage_wall_seconds=expected_wall,
        expected_template_sha256=request["expected_template_sha256"],
    )


if __name__ == "__main__":
    main()
