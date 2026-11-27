"""Model loading, layer targeting, freezing, and invariant verification."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase


TARGET_LINEAR_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_backbone(
    backbone: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    """Load an AutoModelForCausalLM and AutoTokenizer without resizing embeddings."""
    tokenizer = AutoTokenizer.from_pretrained(
        backbone,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        backbone,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    model.config.use_cache = False
    if device is not None and str(device) != "cpu":
        model = model.to(device)
    return model, tokenizer


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer decoder layer ModuleList (Llama / Qwen2 / Mistral)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(f"Unsupported model architecture: {type(model).__name__}")


def get_target_linears(layer: nn.Module, group_size: int = 128) -> dict[str, nn.Linear]:
    """Find the 7 target nn.Linear projections inside a decoder layer and assert group divisibility."""
    found: dict[str, nn.Linear] = {}
    for name, mod in layer.named_modules():
        leaf = name.split(".")[-1]
        if isinstance(mod, nn.Linear) and leaf in TARGET_LINEAR_NAMES:
            assert mod.in_features % group_size == 0, (
                f"Layer {name} in_features={mod.in_features} not divisible by group_size={group_size}"
            )
            found[name] = mod
    return found


def set_module_by_name(parent: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    """Replace a nested child module specified by dotted path."""
    parts = dotted_name.split(".")
    curr: Any = parent
    for part in parts[:-1]:
        curr = curr[int(part)] if part.isdigit() else getattr(curr, part)
    setattr(curr, parts[-1], new_module)


def freeze_non_target_params(model: nn.Module) -> None:
    """Freeze embed_tokens, lm_head, all norm layers, and all linear biases in BF16."""
    # Freeze embed_tokens & lm_head
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        emb = model.model.embed_tokens
        emb.to(dtype=torch.bfloat16)
        for p in emb.parameters():
            p.requires_grad_(False)

    if hasattr(model, "lm_head"):
        head = model.lm_head
        head.to(dtype=torch.bfloat16)
        for p in head.parameters():
            p.requires_grad_(False)

    # Freeze top-level norm & all decoder norms + biases
    for name, mod in model.named_modules():
        if "norm" in name.lower():
            mod.to(dtype=torch.bfloat16)
            for p in mod.parameters():
                p.requires_grad_(False)

    layers = get_decoder_layers(model)
    for layer in layers:
        for mod in layer.modules():
            if hasattr(mod, "bias") and isinstance(getattr(mod, "bias"), nn.Parameter):
                b = mod.bias
                if b is not None:
                    b.data = b.data.to(torch.bfloat16)
                    b.requires_grad_(False)


def verify_model_invariants(model: nn.Module, group_size: int = 128) -> dict[str, int]:
    """Assert weight tying, frozen BF16 invariants, and FP32 trainable parameter invariants."""
    if getattr(model.config, "tie_word_embeddings", False):
        emb_w = model.get_input_embeddings().weight
        head_w = model.get_output_embeddings().weight
        assert emb_w.data_ptr() == head_w.data_ptr(), (
            "tie_word_embeddings=True but embed_tokens.weight and lm_head.weight do not share storage"
        )

    # Check embed_tokens and lm_head frozen in BF16
    emb_w = model.get_input_embeddings().weight
    assert not emb_w.requires_grad and emb_w.dtype == torch.bfloat16, (
        f"embed_tokens must be frozen BF16, got requires_grad={emb_w.requires_grad}, dtype={emb_w.dtype}"
    )
    head_w = model.get_output_embeddings().weight
    assert not head_w.requires_grad and head_w.dtype == torch.bfloat16, (
        f"lm_head must be frozen BF16, got requires_grad={head_w.requires_grad}, dtype={head_w.dtype}"
    )

    # Check norms & biases
    for name, mod in model.named_modules():
        if "norm" in name.lower():
            for pname, p in mod.named_parameters(recurse=False):
                assert not p.requires_grad and p.dtype == torch.bfloat16, (
                    f"Norm {name}.{pname} must be frozen BF16, got requires_grad={p.requires_grad}, dtype={p.dtype}"
                )

    for layer in get_decoder_layers(model):
        for mname, mod in layer.named_modules():
            if hasattr(mod, "bias") and mod.bias is not None:
                b = mod.bias
                assert not b.requires_grad and b.dtype == torch.bfloat16, (
                    f"Bias on {mname} must be frozen BF16, got requires_grad={b.requires_grad}, dtype={b.dtype}"
                )
            if hasattr(mod, "in_features"):
                assert mod.in_features % group_size == 0

    trainable_params = 0
    frozen_params = 0
    for pname, p in model.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, (
                f"Trainable parameter {pname} must be float32, got {p.dtype}"
            )
            trainable_params += p.numel()
        else:
            frozen_params += p.numel()

    return {
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "total_params": trainable_params + frozen_params,
    }
