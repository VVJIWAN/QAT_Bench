"""Memory-efficient mathematically exact chunked Cross-Entropy loss over hidden states."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _ChunkedCrossEntropy(Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        h_flat = hidden.reshape(-1, orig_shape[-1])
        y_flat = labels.reshape(-1)
        n_tokens = h_flat.shape[0]
        valid_total = int((y_flat != ignore_index).sum().item())

        need_grad = ctx.needs_input_grad[0] and valid_total > 0
        grad_h = torch.zeros_like(h_flat) if ctx.needs_input_grad[0] else None
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)

        w_dtype = weight.dtype
        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                c = end - start
                h_c = h_flat[start:end].to(w_dtype)
                y_c = y_flat[start:end]

                logits = F.linear(h_c, weight, bias).float()
                log_probs = F.log_softmax(logits, dim=-1)
                total_loss = total_loss + F.nll_loss(
                    log_probs, y_c, ignore_index=ignore_index, reduction="sum"
                )

                if need_grad and grad_h is not None:
                    probs = log_probs.exp()
                    valid_mask = y_c != ignore_index
                    safe_y = y_c.clamp(min=0)
                    probs[torch.arange(c, device=probs.device), safe_y] -= valid_mask.to(probs.dtype)
                    probs.mul_((valid_mask.to(probs.dtype) / float(valid_total)).unsqueeze(-1))
                    grad_h[start:end] = (probs.to(w_dtype) @ weight).to(hidden.dtype)

        ctx.save_for_backward(grad_h)
        ctx.orig_shape = orig_shape
        if valid_total == 0:
            return torch.zeros((), device=hidden.device, dtype=torch.float32)
        return total_loss / float(valid_total)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        if grad_h is None:
            return None, None, None, None, None, None
        return grad_h.reshape(ctx.orig_shape) * grad_output.to(grad_h.dtype), None, None, None, None, None


def chunked_cross_entropy_loss(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 256,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute exact FP32 next-token CE without materializing full (B, S, V) logits."""
    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    return _ChunkedCrossEntropy.apply(hidden, labels, weight, bias, int(chunk_size), int(ignore_index))
