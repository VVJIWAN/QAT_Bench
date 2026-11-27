"""Vectorized LP_p4 range estimators for LR-QAT (1D symmetric & chunked 2D asymmetric)."""

from __future__ import annotations

import torch


@torch.no_grad()
def estimate_range_lp_sym(
    weight: torch.Tensor,
    n_bits: int,
    group_size: int,
    lp_norm: float = 4.0,
    num_candidates: int = 100,
    chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 1D LP_p4 search matching lr-qat SymmetricUniformQuantizer (signed)."""
    w_g = weight.detach().float().reshape(-1, group_size)
    n_groups = w_g.shape[0]
    q_min = float(-(2 ** (n_bits - 1)))
    q_max = float(2 ** (n_bits - 1) - 1)  # W3: 3, W4: 7

    # Match lr-qat OptimizationEstimatorBase._define_search_range (range_margin=0)
    max_search_range = w_g.abs().amax(dim=1, keepdim=True)  # (G, 1)
    step_size = max_search_range / float(num_candidates)

    best_thr = max_search_range.clone()
    cands = torch.arange(1, num_candidates + 1, device=w_g.device, dtype=torch.float32)  # (C,)

    for start in range(0, n_groups, chunk_size):
        end = min(start + chunk_size, n_groups)
        wc = w_g[start:end]  # (Gc, gs)
        ss = step_size[start:end]  # (Gc, 1)

        pos_thr = ss * cands.view(1, -1)  # (Gc, C)
        delta = (pos_thr / q_max).clamp(min=1e-8)  # (Gc, C)

        # (Gc, C, gs)
        q = torch.clamp(torch.round(wc.unsqueeze(1) / delta.unsqueeze(-1)), q_min, q_max)
        y = q * delta.unsqueeze(-1)
        losses = ((wc.unsqueeze(1) - y).abs() ** lp_norm).sum(dim=-1)  # (Gc, C)

        best_idx = losses.argmin(dim=1, keepdim=True)  # (Gc, 1)
        best_thr[start:end] = pos_thr.gather(1, best_idx)

    x_max = best_thr
    x_min = -best_thr
    scale = (x_max / q_max).clamp(min=1e-8)
    return x_min, x_max, scale


@torch.no_grad()
def estimate_range_lp_asym(
    weight: torch.Tensor,
    n_bits: int,
    group_size: int,
    lp_norm: float = 4.0,
    num_candidates: int = 100,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-vectorized 2D LP_p4 search for asymmetric uint8 quantization (fixed W2/W3 skew bug)."""
    w_g = weight.detach().float().reshape(-1, group_size)
    n_groups = w_g.shape[0]
    q_max = float(2 ** n_bits - 1)
    max_int_skew = max(1, 2 ** (n_bits - 1))

    max_pos_thr = w_g.amax(dim=1, keepdim=True)  # (G, 1)
    max_neg_thr = w_g.amin(dim=1, keepdim=True)  # (G, 1)
    max_search_range = torch.maximum(max_pos_thr.abs(), max_neg_thr.abs())
    step_size = max_search_range / float(num_candidates)

    cands = torch.arange(1, num_candidates + 1, device=w_g.device, dtype=torch.float32)  # (C,)
    shifts = torch.arange(
        -max_int_skew + 1, max_int_skew, device=w_g.device, dtype=torch.float32
    )  # (S,)

    best_xmin = torch.zeros_like(max_neg_thr)
    best_xmax = torch.zeros_like(max_pos_thr)

    for start in range(0, n_groups, chunk_size):
        end = min(start + chunk_size, n_groups)
        wc = w_g[start:end]  # (Gc, gs)
        ss = step_size[start:end]  # (Gc, 1)
        mn = max_neg_thr[start:end].unsqueeze(-1)  # (Gc, 1, 1)
        mp = max_pos_thr[start:end].unsqueeze(-1)  # (Gc, 1, 1)

        half_range = ss * cands.view(1, -1)  # (Gc, C)
        temp_delta = (2.0 * half_range / q_max).unsqueeze(-1)  # (Gc, C, 1)
        skew = temp_delta * shifts.view(1, 1, -1)  # (Gc, C, S)

        neg_thr = torch.maximum(-half_range.unsqueeze(-1) + skew, mn)
        pos_thr = torch.minimum(half_range.unsqueeze(-1) + skew, mp)

        # Enforce zero inclusion matching AsymmetricUniformQuantizer._tensorize_min_max
        neg_thr = torch.minimum(neg_thr, torch.zeros_like(neg_thr))
        pos_thr = torch.maximum(pos_thr, torch.full_like(pos_thr, 1e-8))

        s = ((pos_thr - neg_thr) / q_max).clamp(min=1e-8)  # (Gc, C, S)
        z = torch.round(-neg_thr / s).clamp(0.0, q_max)  # integer zero-point

        # Evaluate across S shifts sequentially per chunk to keep memory small
        gc_len = end - start
        best_chunk_loss = torch.full((gc_len,), float("inf"), device=w_g.device, dtype=torch.float32)
        best_chunk_xmin = torch.zeros((gc_len, 1), device=w_g.device, dtype=torch.float32)
        best_chunk_xmax = torch.zeros((gc_len, 1), device=w_g.device, dtype=torch.float32)

        for s_idx in range(shifts.numel()):
            s_c = s[:, :, s_idx : s_idx + 1]  # (Gc, C, 1)
            z_c = z[:, :, s_idx : s_idx + 1]  # (Gc, C, 1)
            q = torch.clamp(torch.round(wc.unsqueeze(1) / s_c) + z_c, 0.0, q_max)
            y = (q - z_c) * s_c
            losses = ((wc.unsqueeze(1) - y).abs() ** lp_norm).sum(dim=-1)  # (Gc, C)
            min_loss, cand_idx = losses.min(dim=1)
            improved = min_loss < best_chunk_loss
            if improved.any():
                best_chunk_loss[improved] = min_loss[improved]
                picked_xmin = neg_thr[:, :, s_idx].gather(1, cand_idx.unsqueeze(1))
                picked_xmax = pos_thr[:, :, s_idx].gather(1, cand_idx.unsqueeze(1))
                best_chunk_xmin[improved] = picked_xmin[improved]
                best_chunk_xmax[improved] = picked_xmax[improved]

        best_xmin[start:end] = best_chunk_xmin
        best_xmax[start:end] = best_chunk_xmax

    scale = ((best_xmax - best_xmin) / q_max).clamp(min=1e-8)
    z_0 = torch.round(-best_xmin / scale).clamp(0.0, q_max)
    return best_xmin, best_xmax, scale, z_0
