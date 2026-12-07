"""Development-only native Halo generation with retained failures and budgets.

Run in the official image on one H200. This module never reads final-test or
gold files. It emits predictions; the independent scorer joins development gold.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

from competition.gpu_grounding_eval import parse_response
from competition.gpu_grounding_native_model import load_native_model, load_native_tokenizer
from competition.gpu_grounding_native_protocol import (
    INKLING_SOURCE,
    MINI_REASONING_FIELD,
    content_token_counts,
    extract_final,
    mini_render_kwargs,
    within_persistent_root,
)

COMPUTE_RATE_ESTIMATE_USD_HOUR = 7.0
MAX_PROMPT_TOKENS = 4096
MAX_NEW_TOKENS = 2048
REQUEST_SECONDS = 120
WALL_SECONDS = 3150
MARKERS = {
    "mini": (
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    ),
    "gptoss": ("<|return|>",),
}


def render_native_prompt(tokenizer, row: dict, family: str) -> str:
    """Prompt-only inputs keep every message, including the final user question."""
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
        raise ValueError("Development messages must be prompt-only and end with a user turn")
    if not all(isinstance(message.get("content"), str) for message in messages):
        raise ValueError("This evaluator accepts text-only prompt messages")
    kwargs = mini_render_kwargs(row) if family == "mini" else {}
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)


def render_development_prompt(tokenizer, row: dict, family: str) -> str:
    if row.get("split") != "development":
        raise ValueError("Only development prompts may enter this evaluator")
    return render_native_prompt(tokenizer, row, family)


def _marker_ids(tokenizer, family: str) -> dict:
    result = {}
    for marker in MARKERS[family]:
        ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
        if len(ids) != 1 or ids[0] not in tokenizer.all_special_ids:
            raise ValueError(f"The pinned tokenizer does not define native special marker {marker}")
        result[marker] = ids[0]
    return result


def generate_rows(
    config: dict,
    rows: list[dict],
    output_dir: Path,
    adapter: Path | None = None,
    scope: str = "development",
    prompts_sha256: str | None = None,
    stage_wall_seconds: int = WALL_SECONDS,
    expected_template_sha256: str | None = None,
) -> dict:
    """Shared native generation; callers must validate registered split access before reading rows."""
    if output_dir.exists():
        raise ValueError("Prediction output must be a fresh directory")
    output_dir.mkdir(parents=True)
    if not rows:
        raise ValueError("Evaluation rows must not be empty")
    family = "mini" if config["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini" else "gptoss"
    tokenizer = load_native_tokenizer(config)
    if (
        expected_template_sha256
        and hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest() != expected_template_sha256
    ):
        raise ValueError("The registered native chat-template bytes changed")
    markers = _marker_ids(tokenizer, family)
    terminal = markers["<|content_model_end_sampling|>"] if family == "mini" else markers["<|return|>"]
    stop_ids = [terminal]
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Native evaluation requires exactly one CUDA GPU")
    started = time.monotonic()
    model, identity = load_native_model(config, adapter)
    load_seconds = time.monotonic() - started
    torch.cuda.reset_peak_memory_stats()
    predictions = output_dir / "predictions.jsonl"
    meta = {
        "family": family,
        "model": config["model_name_or_path"],
        "model_revision": config["model_revision"],
        "adapter": str(adapter) if adapter else None,
        "prompts_sha256": prompts_sha256,
        "config_sha256": hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode()).hexdigest(),
        "template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "source_split": scope,
        "selected_presentation_ids": [row["presentation_id"] for row in rows],
        "decoding": {
            "do_sample": False,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_generated_tokens_including_reasoning": MAX_NEW_TOKENS,
            "stop_token_ids": stop_ids,
            "per_request_max_time_seconds": REQUEST_SECONDS,
        },
        "reasoning_policy": "native none/0.0 hint"
        if family == "mini"
        else "SFT multiturn empty-analysis/final prefill",
        "native_compact_template_source": INKLING_SOURCE if family == "mini" else None,
        "reasoning_compliance_claim": "Hint only; actual reasoning tokens remain measured and count against the cap.",
        "model_load_seconds": load_seconds,
        "native_model": identity,
        "compute_usd_per_hour_estimate": COMPUTE_RATE_ESTIMATE_USD_HOUR,
        "cost_scope": "Estimated H200+CPU+RAM compute only; verify actual Modal billing and storage separately.",
        "load_compute_cost_estimate_usd": load_seconds * COMPUTE_RATE_ESTIMATE_USD_HOUR / 3600,
    }
    (output_dir / "evaluation.json").write_text(json.dumps(meta, indent=2) + "\n")
    emitted = []
    with predictions.open("x") as stream:
        for row in rows:
            result = {
                "presentation_id": row["presentation_id"],
                "response": None,
                "error": None,
                "truncated": False,
                "finish_reason": "error",
                "raw_token_ids": [],
                "raw_text": "",
            }
            request_started = time.monotonic()
            if request_started - started > stage_wall_seconds - REQUEST_SECONDS:
                result["error"] = "development_job_wall_budget_exhausted"
            else:
                try:
                    prompt = render_native_prompt(tokenizer, row, family)
                    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                    result["prompt_tokens"] = int(encoded.input_ids.shape[1])
                    result["rendered_prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
                    if result["prompt_tokens"] > MAX_PROMPT_TOKENS:
                        raise ValueError("Prompt exceeds4096; no input was truncated")
                    torch.cuda.synchronize()
                    generation_started = time.monotonic()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model.generate(
                            **encoded,
                            do_sample=False,
                            max_new_tokens=MAX_NEW_TOKENS,
                            max_time=REQUEST_SECONDS,
                            eos_token_id=stop_ids,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    torch.cuda.synchronize()
                    seconds = time.monotonic() - generation_started
                    tokens = output[0, encoded.input_ids.shape[1] :].tolist()
                    raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    result.update(
                        raw_token_ids=tokens, raw_text=raw, generated_tokens=len(tokens), generation_seconds=seconds
                    )
                    stopped = bool(tokens) and tokens[-1] in stop_ids
                    truncated = not stopped
                    finish = "stop" if stopped else "length" if len(tokens) >= MAX_NEW_TOKENS else "timeout"
                    result.update(truncated=truncated, finish_reason=finish, **extract_final(family, raw))
                    result.update(content_token_counts(family, tokens, markers))
                    try:
                        parse_response(result["response"])
                        result["valid_json_object"] = True
                    except (ValueError, TypeError):
                        result["valid_json_object"] = False
                except (ValueError, RuntimeError) as error:
                    result["error"] = type(error).__name__ + ": " + str(error)
                    if isinstance(error, torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
            result["request_seconds"] = time.monotonic() - request_started
            result["compute_cost_estimate_usd"] = result["request_seconds"] * COMPUTE_RATE_ESTIMATE_USD_HOUR / 3600
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            emitted.append(result)
            sys.stdout.write(
                json.dumps(
                    {
                        key: result.get(key)
                        for key in (
                            "presentation_id",
                            "prompt_tokens",
                            "generated_tokens",
                            "reasoning_tokens",
                            "final_tokens",
                            "generation_seconds",
                            "finish_reason",
                            "protocol_valid",
                            "valid_json_object",
                            "error",
                        )
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
    elapsed = time.monotonic() - started
    generated_seconds = sum(row.get("generation_seconds", 0) for row in emitted)
    generated_tokens = sum(row.get("generated_tokens", 0) for row in emitted)
    measured_generation_seconds = [row["generation_seconds"] for row in emitted if "generation_seconds" in row]
    complete_screen = all(row.get("generation_seconds") is not None for row in emitted)
    summary = {
        "requested_rows": len(rows),
        "returned_rows": len(emitted),
        "valid_json_objects": sum(row.get("valid_json_object", False) for row in emitted),
        "protocol_valid_rows": sum(row.get("protocol_valid", False) for row in emitted),
        "truncated_rows": sum(row["truncated"] for row in emitted),
        "error_rows": sum(bool(row["error"]) for row in emitted),
        "generation_seconds_median": statistics.median(measured_generation_seconds)
        if measured_generation_seconds
        else None,
        "generated_tokens": generated_tokens,
        "reasoning_tokens": sum(row.get("reasoning_tokens", 0) for row in emitted),
        "final_tokens": sum(row.get("final_tokens", 0) for row in emitted),
        "generation_tokens_per_second": generated_tokens / generated_seconds if generated_seconds else None,
        "projected_240_row_compute_usd_from_screen_mean": (
            (load_seconds + 240 * sum(row["request_seconds"] for row in emitted) / len(emitted))
            * COMPUTE_RATE_ESTIMATE_USD_HOUR
            / 3600
            if complete_screen
            else None
        ),
        "projection_scope": "Screen mean extrapolation only; task/cue mix and actual bill can differ.",
        "wall_seconds_including_load": elapsed,
        "compute_cost_estimate_usd": elapsed * COMPUTE_RATE_ESTIMATE_USD_HOUR / 3600,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "scope": scope,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--limit", type=int, choices=(16, 240), default=16)
    args = parser.parse_args()
    if args.prompts.name != "development.prompts.jsonl":
        parser.error("This evaluator only opens development.prompts.jsonl")
    for path in (args.config, args.prompts, args.output_dir, *([args.adapter] if args.adapter else [])):
        if not within_persistent_root(path, Path("/mnt/halo")):
            parser.error("Every input/output path must be within the persistent volume")
    if args.output_dir.exists():
        parser.error("Output directory must be fresh; never overwrite or silently resume predictions")
    config = yaml.safe_load(args.config.read_text())
    if re.fullmatch(r"[0-9a-f]{40}", str(config.get("model_revision", ""))) is None:
        parser.error("Use a runtime-resolved YAML with an immutable model_revision")
    family = "mini" if config["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini" else "gptoss"
    if family == "gptoss" and config["model_name_or_path"] != "openai/gpt-oss-20b":
        parser.error("Only the two verified model families are supported")
    if family == "mini" and config.get("reasoning_effort_field") != MINI_REASONING_FIELD:
        parser.error(
            "Use a compact Mini run; the earlier default0.9 runtime preview is not a matched evaluation artifact"
        )
    rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    if len(rows) != 240 or len({row["presentation_id"] for row in rows}) != 240:
        parser.error("Expected the immutable 240-presentation development split")
    if any(row.get("split") != "development" for row in rows):
        parser.error("The input contains a non-development row")
    rows = rows[: args.limit]
    generate_rows(
        config,
        rows,
        args.output_dir,
        args.adapter,
        "development",
        hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
