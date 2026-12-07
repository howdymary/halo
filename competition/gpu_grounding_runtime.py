"""Native Halo runtime gate; execute only inside the official GPU image.

This gate establishes runtime and artifact usability. Two updates are not an
experiment result and do not authorize a main training run.
"""

import argparse
import hashlib
import importlib.metadata
import json
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi
from transformers import AutoConfig

import halo
from competition.gpu_grounding_native_model import load_native_model, load_native_tokenizer
from competition.gpu_grounding_native_protocol import (
    INKLING_SOURCE,
    MINI_REASONING_FIELD,
    extract_final,
    mini_render_kwargs,
    require_completion_label_span,
    within_persistent_root,
)
from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.model_loading.model_preparation import (
    find_generation_config,
)


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audit(config: dict, rows: list[dict], run_dir: Path) -> dict:
    tokenizer = load_native_tokenizer(config)
    tokenizer.padding_side = "right"  # the native training loader's text-path policy
    hf_config = AutoConfig.from_pretrained(config["model_name_or_path"], revision=config["model_revision"])
    generation = find_generation_config(config["model_name_or_path"], revision=config["model_revision"])
    eos = resolve_eos_token_ids(tokenizer, hf_config, generation)
    collator_class = (
        DataCollatorForCompletionOnlyLMWithPacking if config["packing"] else DataCollatorForCompletionOnlyLM
    )
    collator = collator_class(config["assistant_message_template"], tokenizer=tokenizer, eos_token_ids=eos)
    records = []
    for row in rows:
        if row.get("split") not in (None, "train") or row["messages"][-1]["role"] != "assistant":
            raise ValueError("The training file must contain training rows ending in the assistant answer")
        if config["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini":
            if config.get("reasoning_effort_field") != MINI_REASONING_FIELD:
                raise ValueError(
                    "Mini training must pass its explicit compact reasoning column to the native template"
                )
            mini_render_kwargs(row)
        tokens = tokenize_training_row(
            row,
            tokenizer,
            eos,
            conversation_field="messages",
            reasoning_effort_field=config.get("reasoning_effort_field"),
        )
        if config.get("reasoning_effort_field") == MINI_REASONING_FIELD:
            rendered = tokenizer.decode(tokens["input_ids"], skip_special_tokens=False)
            if rendered.count("Thinking effort level: 0<|end_message|>") != 1:
                raise ValueError("Pinned native template did not render the compact0.0 policy exactly once")
        full_length = len(tokens["input_ids"])
        if full_length > config["max_length"]:
            raise ValueError(f"Full training row exceeds 4096 tokens; nothing was truncated: {row['presentation_id']}")
        if config["packing"]:
            tokens["seq_lengths"] = [full_length]
        batch = collator([tokens])
        labels = batch["labels"][0]
        active = labels.ne(-100)
        supervised = int(active.sum())
        if not 0 < supervised < full_length:
            raise ValueError(f"Missing completion-only supervision: {row['presentation_id']}")
        answer = row["messages"][-1]["content"]
        closing = set(eos)
        # Halo's completion collators intentionally supervise the declared
        # assistant marker (include_marker=True), which is owned by the answer.
        opening = tokenize_response_template(config["assistant_message_template"], tokenizer)
        if config.get("reasoning_effort_field") == MINI_REASONING_FIELD:
            closing.add(tokenizer.convert_tokens_to_ids("<|end_message|>"))
            opening.extend(tokenizer("<|content_text|>", add_special_tokens=False)["input_ids"])
        payload_start, payload_end = require_completion_label_span(
            tokens["input_ids"],
            labels.tolist(),
            tokenizer(answer, add_special_tokens=False)["input_ids"],
            closing,
            opening,
        )
        supervised_text = tokenizer.decode(labels[payload_start:payload_end].tolist(), skip_special_tokens=False)
        if json.loads(supervised_text) != json.loads(answer):
            raise ValueError(f"Loss mask does not carry the complete gold JSON: {row['presentation_id']}")
        records.append(
            {
                "presentation_id": row["presentation_id"],
                "full_row_tokens": full_length,
                "supervised_tokens": supervised,
                "first_label_index": int(active.nonzero()[0].item()),
                "supervised_assistant_header_tokens": len(opening),
                "supervised_payload_tokens": payload_end - payload_start,
            }
        )
    result = {
        "rows_checked": len(records),
        "max_full_row_tokens": max(row["full_row_tokens"] for row in records),
        "min_supervised_tokens": min(row["supervised_tokens"] for row in records),
        "full_rows_fit_without_truncation": True,
        "completion_mask_carries_complete_json": True,
        "all_prompt_tokens_excluded_from_supervision": True,
        "supervision_ownership": "Exact native assistant header, complete gold JSON and native closers; source/system/user/analysis excluded.",
        "collator_class": type(collator).__name__,
        "reasoning_effort": "none/0.0" if config.get("reasoning_effort_field") else "SFT final prefill",
        "native_compact_template_source": INKLING_SOURCE if config.get("reasoning_effort_field") else None,
        "template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "rows": records,
    }
    _write(run_dir / "mask-audit.json", result)
    return result


def _generate(config: dict, rows: list[dict], run_dir: Path, adapter: Path | None) -> None:
    tokenizer = load_native_tokenizer(config)
    model, identity = load_native_model(config, adapter)
    torch.cuda.reset_peak_memory_stats()
    results = []
    for row in rows[:2]:
        family = "mini" if config["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini" else "gptoss"
        render_kwargs = mini_render_kwargs(row) if family == "mini" else {}
        prompt = tokenizer.apply_chat_template(
            row["messages"][:-1], tokenize=False, add_generation_prompt=True, **render_kwargs
        )
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
        if encoded.input_ids.shape[1] + 512 > 4096:
            raise ValueError("Gate generation prompt plus fixed 512-token allowance exceeds the 4096 cap")
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(
                **encoded, do_sample=False, max_new_tokens=512, pad_token_id=tokenizer.pad_token_id
            )
        torch.cuda.synchronize()
        generated = output[0, encoded.input_ids.shape[1] :]
        raw_text = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        parsed_protocol = extract_final(family, raw_text)
        text = parsed_protocol["response"]
        if not raw_text.strip():
            raise RuntimeError("Reloaded model generated an empty response")
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        results.append(
            {
                "presentation_id": row["presentation_id"],
                "response": text,
                "raw_text": raw_text,
                "raw_token_ids": generated.tolist(),
                "protocol_valid": parsed_protocol["protocol_valid"],
                "protocol_error": parsed_protocol["protocol_error"],
                "json_object": isinstance(parsed, dict),
                "generated_tokens": len(generated),
                "truncated": len(generated) == 512 and generated[-1].item() != tokenizer.eos_token_id,
                "seconds": time.monotonic() - started,
            }
        )
    phase = "adapter" if adapter else "base"
    _write(
        run_dir / (phase + "-generation.json"),
        {
            "phase": phase,
            "model_revision": config["model_revision"],
            **identity,
            "fresh_process": True,
            "max_new_tokens": 512,
            "reasoning_effort": "none/0.0" if family == "mini" else "SFT empty-analysis/final prefill",
            "responses": results,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        },
    )


def _command(command: list[str], run_dir: Path, name: str) -> float:
    started = time.monotonic()
    with (run_dir / (name + ".log")).open("x") as stream:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            stream.write(line)
            stream.flush()
        if process.wait():
            raise RuntimeError(f"{name} failed with exit {process.returncode}")
    return time.monotonic() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mini", "gptoss"), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("orchestrate", "base", "train", "adapter"), default="orchestrate")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not within_persistent_root(args.run_dir, Path("/mnt/halo/gpu-grounding-runtime")) or not within_persistent_root(
        args.dataset_dir, Path("/mnt/halo")
    ):
        parser.error("Inputs and outputs must use the persistent Modal volume")
    if args.phase != "orchestrate":
        config = yaml.safe_load((run_dir / "resolved.yaml").read_text())
        if args.phase == "train":
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            sys.argv = ["scripts/training/sft.py", str(run_dir / "resolved.yaml")]
            try:
                runpy.run_path("scripts/training/sft.py", run_name="__main__")
            finally:
                _write(
                    run_dir / "training-resources.json",
                    {
                        "process_seconds_including_load_and_save": time.monotonic() - started,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                    },
                )
            return
        _generate(
            config,
            _rows(run_dir / "gate-train.jsonl"),
            run_dir,
            run_dir / "adapter/checkpoint-2" if args.phase == "adapter" else None,
        )
        return
    if not str(Path(halo.__file__).resolve()).startswith("/opt/halo-project/halo/"):
        raise RuntimeError("Imported Halo is not the participant source snapshot")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Gate requires exactly one CUDA GPU")
    properties = torch.cuda.get_device_properties(0)
    if "H200" not in properties.name or properties.total_memory < 130 * 1024**3:
        raise RuntimeError("This gate requires the documented one-H200 resource")
    disk = shutil.disk_usage(run_dir)
    if disk.free < 120 * 1024**3:
        raise RuntimeError("Persistent volume needs 120 GiB free before model download")
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    if int(memory["MemAvailable"].split()[0]) < 90 * 1024**2:
        raise RuntimeError("At least 90 GiB available host RAM is required for this gate")
    _write(
        run_dir / "runtime-environment.json",
        {
            "halo_import_path": halo.__file__,
            "halo_distribution_version": importlib.metadata.version("halo"),
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft")},
            "gpu": properties.name,
            "gpu_total_gib": properties.total_memory / 1024**3,
            "volume_free_gib": disk.free / 1024**3,
            "cuda_version": torch.version.cuda,
            "available_ram_gib": int(memory["MemAvailable"].split()[0]) / 1024**2,
            "image_tag": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "image_digest": "sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5",
        },
    )
    config = yaml.safe_load(Path(f"competition/gpu_grounding_{args.model}_gate.yaml").read_text())
    config["model_revision"] = HfApi().model_info(config["model_name_or_path"]).sha
    rows = _rows(args.dataset_dir / "train.jsonl")
    if len(rows) < 4:
        raise ValueError("At least four training conversations are required")
    audit = _audit(config, rows, run_dir)
    selected = rows[:4]
    train_path = run_dir / "gate-train.jsonl"
    train_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    config.update(dataset=str(train_path), output_dir=str(run_dir / "adapter"))
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    inputs = {"train_sha256": _sha(args.dataset_dir / "train.jsonl"), "gate_train_sha256": _sha(train_path)}
    if (args.dataset_dir / "manifest.json").exists():
        inputs["manifest_sha256"] = _sha(args.dataset_dir / "manifest.json")
    _write(run_dir / "inputs.json", inputs)
    prefix = [
        sys.executable,
        "-m",
        "competition.gpu_grounding_runtime",
        "--model",
        args.model,
        "--dataset-dir",
        str(args.dataset_dir),
        "--run-dir",
        str(run_dir),
    ]
    times = {"base_generation_seconds": _command(prefix + ["--phase", "base"], run_dir, "base")}
    times["sft_seconds"] = _command(prefix + ["--phase", "train"], run_dir, "sft")
    adapter = run_dir / "adapter/checkpoint-2"
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        if not (adapter / name).is_file():
            raise RuntimeError(f"The two-step Halo save lacks {name}")
    state = json.loads((adapter / "trainer_state.json").read_text())
    if state["global_step"] != 2:
        raise RuntimeError("Native SFT did not finish exactly two optimizer steps")
    losses = [entry["loss"] for entry in state["log_history"] if "loss" in entry]
    if len(losses) < 2 or not all(0 < loss < 100 for loss in losses):
        raise RuntimeError("The gate requires two finite, positive completion losses")
    times["fresh_reload_generation_seconds"] = _command(prefix + ["--phase", "adapter"], run_dir, "reload")
    generation = json.loads((run_dir / "adapter-generation.json").read_text())
    _write(
        run_dir / "gate-result.json",
        {
            "runtime_gate_passed": True,
            "main_training_authorized_by_this_gate": False,
            "native_load_train_save_fresh_reload_generate": True,
            "mask_audit_rows": audit["rows_checked"],
            "optimizer_steps": state["global_step"],
            "losses": losses,
            "timing": times,
            "adapter": str(adapter),
            "adapter_sha256": _sha(adapter / "adapter_model.safetensors"),
            "reload_nonempty_responses": len(generation["responses"]),
            "reload_json_responses": sum(row["json_object"] for row in generation["responses"]),
            "structured_output_gate_passed": all(
                row["json_object"] and row["protocol_valid"] and not row["truncated"]
                for row in generation["responses"]
            ),
            "ready_for_model_ranking": False,
            "readiness": "Runtime usable; inspect responses and require held-out semantic/schema checks before main runs.",
            "budget_note": "Training throughput and full Modal billing must be measured before reserving three seeds and evaluation.",
        },
    )


if __name__ == "__main__":
    main()
