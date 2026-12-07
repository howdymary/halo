"""One native Halo loading path shared by smoke, development and registered runs."""

import importlib.metadata
from pathlib import Path

import torch
from peft import PeftConfig
from transformers import AutoConfig

import halo
from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.model_preparation import apply_family_patches, apply_run_model_policies
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.model_loading.parallel.whole_model import warm_attention_kernels
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import SinksPolicy


def load_native_tokenizer(config: dict):
    processing = load_processing_class(
        config["model_name_or_path"], revision=config["model_revision"], trust_remote_code=False
    )
    if processing is None:
        raise RuntimeError("Pinned model has no usable tokenizer")
    tokenizer = resolve_tokenizer(processing)
    if config.get("chat_template"):
        tokenizer.chat_template = Path(config["chat_template"]).read_text()
    if config.get("pad_token"):
        tokenizer.pad_token = config["pad_token"]
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("A native explicit pad token is required")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_native_model(config: dict, adapter: Path | None = None):
    """Coverage-checked BF16 load, native family finalization and live GPT-OSS sinks."""
    configure_float32_matmul_precision()
    native_config = AutoConfig.from_pretrained(config["model_name_or_path"], revision=config["model_revision"])
    sinks = SinksPolicy.LIVE if "gpt-oss" in config["model_name_or_path"] else SinksPolicy.NEUTRALIZED
    backend = resolve_policy_attn_implementation(
        native_config, config.get("attn_implementation"), torch.bfloat16, sinks_policy=sinks, sinks_drawn=False
    )
    backend = apply_family_patches(native_config, backend)
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "attn_implementation": backend}
    if adapter:
        saved = PeftConfig.from_pretrained(str(adapter))
        if saved.base_model_name_or_path != config["model_name_or_path"] or saved.revision != config["model_revision"]:
            raise ValueError("Adapter's recorded base/revision differs from the pinned native run")
    else:
        kwargs.update(config=native_config, revision=config["model_revision"])
    model = load_model(
        str(adapter) if adapter else config["model_name_or_path"], "causal_lm", is_peft=bool(adapter), **kwargs
    )
    apply_run_model_policies(model, model.config, sinks_policy=sinks, attn_implementation=backend)
    warm_attention_kernels(model, dtype=torch.bfloat16)
    model.eval()
    floating = [parameter for parameter in model.parameters() if parameter.is_floating_point()]
    total = sum(parameter.numel() for parameter in floating)
    bf16 = sum(parameter.numel() for parameter in floating if parameter.dtype == torch.bfloat16)
    minimum = 18_000_000_000 if "gpt-oss" in config["model_name_or_path"] else 25_000_000_000
    if total < minimum or bf16 / total < 0.95:
        raise RuntimeError("Expected the native decoded BF16 base used by SFT")
    return model, {
        "backend": backend,
        "floating_parameters": total,
        "bf16_parameter_fraction": bf16 / total,
        "halo_import_path": halo.__file__,
        "library_versions": {
            name: importlib.metadata.version(name) for name in ("halo", "torch", "transformers", "peft")
        },
    }
