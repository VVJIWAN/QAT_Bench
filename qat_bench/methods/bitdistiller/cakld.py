"""BitDistiller CAKLD gamma calculation and memory-efficient FP32 log_target=True loss."""

from __future__ import annotations

from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import DataLoader

from qat_bench.core.data import TokenDataset


@torch.no_grad()
def compute_cakld_gamma(
    teacher_model: nn.Module,
    tokens: torch.Tensor,
    cakld_steps: int = 10,
    effective_batch_size: int = 16,
    micro_batch_size: int = 1,
    device: torch.device | None = None,
    teacher_offload: bool = False,
    seed: int = 42,
    chunk_size: int = 128,
) -> float:
    """Compute teacher confidence mixing factor gamma using chunked lm_head over exact cakld_steps effective batches."""
    teacher_model.eval()
    t_dev = torch.device("cpu") if teacher_offload else (device or next(teacher_model.parameters()).device)

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        TokenDataset(tokens),
        batch_size=micro_batch_size,
        shuffle=True,
        generator=gen,
        drop_last=True,
    )

    total_micro_needed = cakld_steps * effective_batch_size // max(1, micro_batch_size)
    total_micro_needed = max(1, min(total_micro_needed, len(loader)))

    lm_head = teacher_model.get_output_embeddings()
    w = lm_head.weight
    b = getattr(lm_head, "bias", None)

    max_prob_sum = 0.0
    tok_count = 0
    for step, batch in enumerate(loader):
        if step >= total_micro_needed:
            break
        inp = batch["input_ids"].to(t_dev)
        hidden = teacher_model.model(input_ids=inp, use_cache=False)[0]
        h_flat = hidden.reshape(-1, hidden.shape[-1])
        for s in range(0, h_flat.shape[0], chunk_size):
            e = min(s + chunk_size, h_flat.shape[0])
            logits = F.linear(h_flat[s:e].to(w.dtype), w, b).float()
            probs = F.softmax(logits, dim=-1)
            max_prob_sum += float(probs.amax(dim=-1).sum().item())
            tok_count += e - s

    gamma_val = max_prob_sum / max(1, tok_count)
    if dist.is_available() and dist.is_initialized():
        t_gamma = torch.tensor(gamma_val, device=t_dev, dtype=torch.float32)
        dist.all_reduce(t_gamma, op=dist.ReduceOp.SUM)
        gamma_val = float((t_gamma / dist.get_world_size()).item())
    return float(gamma_val)


def cakld_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    gamma: float | torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 CAKLD via log_target=True (saves 2 full vocab softmax tensors; sum(-1).mean())."""
    t_log_prob = F.log_softmax(teacher_logits.float(), dim=-1)
    s_log_prob = F.log_softmax(student_logits.float(), dim=-1)

    reverse_kl = F.kl_div(t_log_prob, s_log_prob, reduction="none", log_target=True).sum(-1)
    forward_kl = F.kl_div(s_log_prob, t_log_prob, reduction="none", log_target=True).sum(-1)

    kl = gamma * reverse_kl + (1.0 - gamma) * forward_kl
    if mask is not None:
        kl = kl * mask
    return kl.sum(-1).mean()


class _ChunkedCAKLD(Function):
    @staticmethod
    def forward(
        ctx,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        student_w: torch.Tensor,
        student_b: torch.Tensor | None,
        teacher_w: torch.Tensor,
        teacher_b: torch.Tensor | None,
        gamma: float,
        mask: torch.Tensor | None,
        chunk_size: int,
    ) -> torch.Tensor:
        bsz, seqlen, hdim = student_hidden.shape
        n_tokens = bsz * seqlen
        s_flat = student_hidden.reshape(n_tokens, hdim)
        t_flat = teacher_hidden.reshape(n_tokens, hdim)
        m_flat = mask.reshape(n_tokens).float() if mask is not None else None

        s_dev = student_hidden.device
        sw_dtype = student_w.dtype
        tw_dev = teacher_w.device
        tw_dtype = teacher_w.dtype

        need_grad = ctx.needs_input_grad[0]
        grad_h = torch.zeros_like(s_flat) if need_grad else None
        total_loss = torch.zeros((), device=s_dev, dtype=torch.float32)
        g_val = float(gamma)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                t_h_c = t_flat[start:end].to(device=tw_dev, dtype=tw_dtype)
                t_logits = F.linear(t_h_c, teacher_w, teacher_b).to(device=s_dev, dtype=torch.float32)

                s_h_c = s_flat[start:end].to(dtype=sw_dtype)
                s_logits = F.linear(s_h_c, student_w, student_b).float()

                t_logp = F.log_softmax(t_logits, dim=-1)
                s_logp = F.log_softmax(s_logits, dim=-1)
                p_t = t_logp.exp()
                p_s = s_logp.exp()
                diff = s_logp - t_logp

                rev_kl = (p_s * diff).sum(-1)
                fwd_kl = (p_t * (-diff)).sum(-1)
                kl = g_val * rev_kl + (1.0 - g_val) * fwd_kl

                if m_flat is not None:
                    m_c = m_flat[start:end]
                    kl = kl * m_c
                    scale_w = (m_c / float(bsz)).unsqueeze(-1)
                else:
                    scale_w = 1.0 / float(bsz)

                total_loss = total_loss + kl.sum()

                if need_grad and grad_h is not None:
                    dlogits = g_val * p_s * (diff - rev_kl.unsqueeze(-1)) + (1.0 - g_val) * (p_s - p_t)
                    dlogits = dlogits * scale_w
                    grad_h[start:end] = (dlogits.to(sw_dtype) @ student_w).to(student_hidden.dtype)

        ctx.save_for_backward(grad_h)
        ctx.orig_shape = (bsz, seqlen, hdim)
        return total_loss / float(bsz)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        if grad_h is None:
            return (None,) * 9
        gh = grad_h.reshape(ctx.orig_shape) * grad_output.to(grad_h.dtype)
        return gh, None, None, None, None, None, None, None, None


def chunked_cakld_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_lm_head: nn.Module,
    teacher_lm_head: nn.Module,
    gamma: float | torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact FP32 CAKLD loss & hidden gradients in token chunks without full (B, S, V) logits."""
    return _ChunkedCAKLD.apply(
        student_hidden,
        teacher_hidden,
        student_lm_head.weight,
        getattr(student_lm_head, "bias", None),
        teacher_lm_head.weight,
        getattr(teacher_lm_head, "bias", None),
        float(gamma),
        mask,
        int(chunk_size),
    )


def make_bitdistiller_loss_fn(
    teacher_model: nn.Module,
    gamma: float,
    device: torch.device,
    teacher_offload: bool = False,
    chunk_size: int = 128,
) -> Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor]:
    """Build BitDistiller CAKLD loss callable using chunked lm_head projection."""
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    teacher_lm_head = teacher_model.get_output_embeddings()

    def _loss_fn(student_model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        work = dict(batch)
        labels = work.pop("labels", None)
        input_ids = work["input_ids"]

        with torch.no_grad():
            t_in = input_ids.to("cpu") if teacher_offload else input_ids
            t_hidden = teacher_model.model(input_ids=t_in, use_cache=False)[0]

        s_hidden = student_model.model(input_ids=input_ids, use_cache=False)[0]
        student_lm_head = student_model.get_output_embeddings()
        mask = (labels != -100) if labels is not None else None
        return chunked_cakld_loss(
            s_hidden,
            t_hidden,
            student_lm_head,
            teacher_lm_head,
            gamma=gamma,
            mask=mask,
            chunk_size=chunk_size,
        )

    return _loss_fn
