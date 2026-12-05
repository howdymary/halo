"""Generate unmodified extraction responses on one CUDA GPU and score every selected row.

Truncated responses remain in the predictions file and count as failures in the metrics.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftConfig

from competition.trial.evidence_json import evaluate_predictions
from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Base model Hub ID or checkpoint directory")
    parser.add_argument("--adapter", type=Path, help="Optional saved Halo LoRA adapter directory")
    parser.add_argument("--revision", help="Base Hub revision; must match the adapter's recorded revision")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_records < 1 or args.max_new_tokens < 1:
        parser.error("max-records and max-new-tokens must be positive")
    if args.predictions.resolve() == args.metrics.resolve():
        parser.error("predictions and metrics must be different files")
    if args.predictions.exists() or args.metrics.exists():
        parser.error("output files already exist; choose fresh paths")
    with args.dataset.open(encoding="utf-8") as stream:
        examples = [json.loads(line) for line in stream if line.strip()][: args.max_records]
    if not examples or len({row["id"] for row in examples}) != len(examples):
        parser.error("dataset must contain records with unique IDs")
    for row in examples:
        messages = row["messages"]
        if (
            row.get("split") not in ("dev", "test")
            or not messages
            or any(message["role"] not in ("system", "user") for message in messages)
            or messages[-1] != {"role": "user", "content": row["source"]}
        ):
            parser.error("evaluation requires held-out rows whose messages contain only prompts, ending with source")

    revision = args.revision
    if args.adapter:
        adapter_config = PeftConfig.from_pretrained(str(args.adapter))
        if adapter_config.base_model_name_or_path != args.model:
            parser.error("model must match the adapter's base_model_name_or_path")
        if revision is not None and revision != adapter_config.revision:
            parser.error("revision must match the adapter's recorded revision; no override is applied")
        revision = adapter_config.revision
    if not torch.cuda.is_available():
        raise RuntimeError("evaluation requires a CUDA GPU; run inside the Halo GPU image")
    torch.manual_seed(args.seed)
    model_kwargs = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "trust_remote_code": False}
    if args.adapter is None:
        model_kwargs["revision"] = revision
    model = load_model(
        str(args.adapter) if args.adapter else args.model,
        "causal_lm",
        is_peft=args.adapter is not None,
        **model_kwargs,
    ).eval()
    processing_class = None
    if args.adapter:
        processing_class = load_processing_class(str(args.adapter), trust_remote_code=False)
    if processing_class is None:
        processing_class = load_processing_class(args.model, revision=revision, trust_remote_code=False)
    if processing_class is None:
        raise RuntimeError("no tokenizer found in the checkpoint or base model")
    tokenizer = resolve_tokenizer(processing_class)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    if not eos_ids and tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = next(iter(eos_ids), None)
    if pad_id is None:
        raise RuntimeError("tokenizer and model define neither padding nor end-of-sequence IDs")

    for path in (args.predictions, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    predictions, truncated_count = {}, 0
    with args.predictions.open("x", encoding="utf-8") as stream:
        for row in examples:
            rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            tokens = output[0, inputs["input_ids"].shape[1] :].tolist()
            stopped = bool(tokens and tokens[-1] in eos_ids)
            truncated = len(tokens) >= args.max_new_tokens and not stopped
            response = tokenizer.decode(
                tokens[:-1] if stopped else tokens,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            predictions[row["id"]] = "" if truncated else response
            truncated_count += int(truncated)
            stream.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "response": response,
                        "finish_reason": "length" if truncated else "stop",
                        "truncated": truncated,
                        "generated_token_ids": tokens,
                        "prompt_tokens": inputs["input_ids"].shape[1],
                        "completion_tokens": len(tokens),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stream.flush()
    metrics = {
        **evaluate_predictions(examples, predictions),
        "truncated_records": truncated_count,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "model_revision": revision or getattr(model.config, "_commit_hash", None),
        "seed": args.seed,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "dataset": str(args.dataset),
    }
    with args.metrics.open("x", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    sys.stdout.write(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
