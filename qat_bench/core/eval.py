"""Fake-quant perplexity and CE evaluation with chunked lm_head to prevent memory spikes."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def evaluate_ce_loss(
    model: nn.Module,
    eval_tokens: torch.Tensor,
    device: torch.device | str,
    chunk_size: int = 512,
) -> float:
    """Compute exact FP32-accumulated next-token cross-entropy loss without mutating model dtypes."""
    was_training = model.training
    orig_use_cache = getattr(model.config, "use_cache", False)
    model.eval()
    model.config.use_cache = False

    dev = torch.device(device)
    lm_head = model.get_output_embeddings()
    head_dtype = lm_head.weight.dtype

    total_nll = 0.0
    total_tokens = 0

    for i in range(eval_tokens.shape[0]):
        batch = eval_tokens[i : i + 1].to(dev)
        outputs = model.model(batch, use_cache=False)
        hidden = outputs[0]
        shift_hidden = hidden[:, :-1, :]
        shift_labels = batch[:, 1:]
        seq_m1 = shift_labels.shape[1]

        for start in range(0, seq_m1, chunk_size):
            end = min(start + chunk_size, seq_m1)
            h_chunk = shift_hidden[:, start:end, :].to(head_dtype)
            logits_chunk = lm_head(h_chunk).float()
            y_chunk = shift_labels[:, start:end]
            nll = F.cross_entropy(
                logits_chunk.reshape(-1, logits_chunk.size(-1)),
                y_chunk.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += y_chunk.numel()

    model.config.use_cache = orig_use_cache
    if was_training:
        model.train()

    return total_nll / max(1, total_tokens)


@torch.no_grad()
def evaluate_ppl(
    model: nn.Module,
    eval_tokens: torch.Tensor,
    device: torch.device | str,
    chunk_size: int = 512,
) -> float:
    """Evaluate perplexity exp(mean NLL) using chunked lm_head projection."""
    mean_nll = evaluate_ce_loss(model, eval_tokens, device=device, chunk_size=chunk_size)
    if not math.isfinite(mean_nll) or mean_nll > 50.0:
        return float("inf") if not math.isfinite(mean_nll) else math.exp(min(mean_nll, 80.0))
    return math.exp(mean_nll)
