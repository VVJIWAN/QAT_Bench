"""Unified end-to-end training loop shared across all QAT methods."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_scheduler

from qat_bench.core.data import TokenDataset
from qat_bench.core.device import empty_cache, seed_everything, sync_and_settle_mps
from qat_bench.core.monitor import PeakMemMonitor, Stopwatch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    max_steps: int,
    warmup_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build HuggingFace LR scheduler (cosine, linear, or constant)."""
    warmup_steps = int(round(max_steps * warmup_ratio))
    return get_scheduler(
        name=scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )


def run_e2e_training(
    model: nn.Module,
    train_tokens: torch.Tensor,
    param_groups: list[dict[str, Any]],
    loss_fn: Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor],
    device: torch.device,
    seed: int = 42,
    max_steps: int = 1000,
    grad_accum_steps: int = 16,
    micro_batch_size: int = 1,
    max_grad_norm: float | None = 1.0,
    betas: tuple[float, float] = (0.9, 0.999),
    scheduler_type: str = "linear",
    warmup_ratio: float = 0.0,
    eval_steps: tuple[int, ...] | list[int] = (),
    eval_callback: Callable[[int], dict[str, float]] | None = None,
    monitor: PeakMemMonitor | None = None,
    mps_empty_cache_per_step: bool = True,
    divergence_ppl_threshold: float = 10000.0,
    log_interval: int = 50,
) -> dict[str, Any]:
    """Run unified gradient-accumulated AdamW(foreach=False) QAT loop."""
    seed_everything(seed)

    # Assert every trainable parameter is FP32
    trainable = [p for g in param_groups for p in g["params"] if p.requires_grad]
    for p in trainable:
        assert p.dtype == torch.float32, f"Trainable param must be FP32, got {p.dtype}"

    optimizer = torch.optim.AdamW(param_groups, betas=betas, foreach=False)
    scheduler = build_scheduler(optimizer, scheduler_type, max_steps=max_steps, warmup_ratio=warmup_ratio)

    dataset = TokenDataset(train_tokens)
    eval_step_set = set(eval_steps)
    eval_history: dict[int, dict[str, float]] = {}
    step_times_ms: list[float] = []
    loss_history: list[float] = []
    diverged = False
    divergence_reason = ""

    stopwatch = Stopwatch().start()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    micro_in_accum = 0
    accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    step_t0 = time.perf_counter()
    epoch = 0

    while opt_step < max_steps and not diverged:
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        loader = DataLoader(
            dataset,
            batch_size=micro_batch_size,
            shuffle=True,
            generator=gen,
            drop_last=True,
        )
        for batch in loader:
            if opt_step >= max_steps or diverged:
                break

            batch_dev = {k: v.to(device) for k, v in batch.items()}
            raw_loss = loss_fn(model, batch_dev)
            accum_loss_t = accum_loss_t + raw_loss.detach().float()
            (raw_loss / grad_accum_steps).backward()
            micro_in_accum += 1

            if micro_in_accum == grad_accum_steps:
                step_loss = float((accum_loss_t / grad_accum_steps).item())
                accum_loss_t.zero_()
                if not math.isfinite(step_loss):
                    diverged = True
                    divergence_reason = f"non_finite_loss_at_step_{opt_step + 1}"
                    optimizer.zero_grad(set_to_none=True)
                    break

                if monitor is not None:
                    monitor.sample_now()

                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if mps_empty_cache_per_step:
                    empty_cache(device)

                opt_step += 1
                micro_in_accum = 0
                step_times_ms.append((time.perf_counter() - step_t0) * 1000.0)
                loss_history.append(step_loss)

                if log_interval > 0 and (opt_step % log_interval == 0 or opt_step == max_steps):
                    print(
                        f"  [step {opt_step:4d}/{max_steps}] loss={loss_history[-1]:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} step_ms={step_times_ms[-1]:.1f}",
                        flush=True,
                    )

                if opt_step in eval_step_set and eval_callback is not None:
                    stopwatch.pause()
                    if monitor is not None:
                        monitor.pause()
                    eval_res = eval_callback(opt_step)
                    eval_history[opt_step] = eval_res
                    for metric_name, metric_val in eval_res.items():
                        if "ppl" in metric_name and (
                            not math.isfinite(metric_val) or metric_val > divergence_ppl_threshold
                        ):
                            diverged = True
                            divergence_reason = f"ppl_diverged_{metric_name}={metric_val}_at_{opt_step}"
                    sync_and_settle_mps(0.5, device)
                    if monitor is not None:
                        monitor.resume()
                    stopwatch.resume()
                    model.train()

                step_t0 = time.perf_counter()

        epoch += 1

    train_elapsed_s = stopwatch.pause()
    step_ms_avg = float(np.mean(step_times_ms)) if step_times_ms else 0.0
    step_ms_std = float(np.std(step_times_ms)) if step_times_ms else 0.0

    return {
        "completed_steps": opt_step,
        "train_time_s": round(train_elapsed_s, 3),
        "step_time_ms_avg": round(step_ms_avg, 2),
        "step_time_ms_std": round(step_ms_std, 2),
        "loss_history": loss_history,
        "eval_history": eval_history,
        "diverged": diverged,
        "divergence_reason": divergence_reason,
    }
