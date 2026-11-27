"""EfficientQAT Stage 1 Block-AP reconstruction and non-mutating step=0 Min-Max evaluation."""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from qat_bench.core.device import empty_cache, sync_and_settle_mps
from qat_bench.core.model_utils import (
    get_decoder_layers,
    get_target_linears,
    set_module_by_name,
)
from qat_bench.core.monitor import PeakMemMonitor
from qat_bench.methods.efficientqat.fake_e2e_linear import FakeE2EQuantLinear
from qat_bench.methods.efficientqat.quantizer import QuantLinearS1, UniformAffineQuantizer


class _MinMaxEvalWrapper(nn.Module):
    """Non-mutating temporary Min-Max wrapper for step=0 PPL evaluation."""

    def __init__(self, org_linear: nn.Linear, wbits: int, group_size: int) -> None:
        super().__init__()
        self.org_linear = org_linear
        self.quantizer = UniformAffineQuantizer(
            n_bits=wbits,
            group_size=group_size,
            weight=org_linear.weight.detach().float(),
        )
        with torch.no_grad():
            w_q = self.quantizer(org_linear.weight.detach().float()).to(org_linear.weight.dtype)
        self.register_buffer("w_q", w_q, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.org_linear.bias.to(x.dtype) if self.org_linear.bias is not None else None
        return F.linear(x, self.w_q.to(x.dtype), b)


@torch.no_grad()
def evaluate_minmax_step0(
    model: nn.Module,
    eval_fn: Callable[[], dict[str, float]],
    wbits: int,
    group_size: int,
) -> dict[str, float]:
    """Evaluate step=0 Min-Max PPL without mutating original FP weights."""
    layers = get_decoder_layers(model)
    originals: list[tuple[nn.Module, str, nn.Linear]] = []
    for layer in layers:
        for name, lin in get_target_linears(layer, group_size=group_size).items():
            originals.append((layer, name, lin))
            wrapper = _MinMaxEvalWrapper(lin, wbits=wbits, group_size=group_size).to(lin.weight.device)
            set_module_by_name(layer, name, wrapper)
    try:
        return eval_fn()
    finally:
        for layer, name, lin in originals:
            set_module_by_name(layer, name, lin)


def _move_kwargs_to_device(kwargs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, tuple):
            out[k] = tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v)
        else:
            out[k] = v
    return out


def _slice_kwargs(kwargs: dict[str, Any], bsz: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] > bsz:
            out[k] = v[:bsz]
        elif isinstance(v, tuple):
            out[k] = tuple(
                t[:bsz] if (isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] > bsz) else t
                for t in v
            )
        else:
            out[k] = v
    return out


@torch.no_grad()
def _update_block_cache(
    layer: nn.Module,
    cache: torch.Tensor,
    layer_kwargs: dict[str, Any],
    device: torch.device,
    infer_bs: int = 32,
) -> None:
    """Propagate cached activations (N, S, H) through one decoder block in large batches."""
    dev_kwargs = _move_kwargs_to_device(layer_kwargs, device)
    n_samples = cache.shape[0]
    for start in range(0, n_samples, infer_bs):
        end = min(start + infer_bs, n_samples)
        inp = cache[start:end].to(device)
        kw = _slice_kwargs(dev_kwargs, inp.shape[0])
        out = layer(inp, **kw)[0]
        cache[start:end].copy_(out.to(cache.dtype).cpu())


def run_block_ap(
    model: nn.Module,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    wbits: int,
    group_size: int,
    s1_cfg: dict[str, Any],
    device: torch.device,
    seed: int = 42,
    monitor: PeakMemMonitor | None = None,
    max_blocks: int | None = None,
) -> dict[str, Any]:
    """Run EfficientQAT Stage 1 (Block-AP) and convert all blocks to FakeE2EQuantLinear."""
    train_size = min(int(s1_cfg.get("train_size", 2048)), train_tokens.shape[0])
    val_size = min(int(s1_cfg.get("val_size", 64)), val_tokens.shape[0])
    batch_size = min(int(s1_cfg.get("batch_size", 8)), train_size)
    infer_bs_cfg = int(s1_cfg.get("cache_infer_batch_size", 32))
    catch_bs = min(max(infer_bs_cfg, batch_size), train_size)
    infer_bs = catch_bs
    epochs = int(s1_cfg.get("epochs", 2))
    early_stop = int(s1_cfg.get("early_stop", 0))
    quant_lr = float(s1_cfg.get("quant_lr", 1e-4))
    weight_lr = float(
        s1_cfg.get("weight_lr_w2", 2e-5) if wbits == 2 else s1_cfg.get("weight_lr_w3", 1e-5)
    )
    min_lr_factor = float(s1_cfg.get("min_lr_factor", 20.0))
    weight_decay = float(s1_cfg.get("weight_decay", 0.0))

    n_train_batches = train_size // batch_size
    assert n_train_batches >= 1 and val_size >= 1, (
        f"Need at least 1 train/val batch (train_size={train_size}, val_size={val_size}, batch_size={batch_size})"
    )

    seqlen = train_tokens.shape[1]
    hidden_size = int(model.config.hidden_size)
    layers = get_decoder_layers(model)

    orig_use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = False

    # Move model off device first to keep memory clean, then move embed + rotary + layer[0]
    model.to("cpu")
    model.model.embed_tokens.to(device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device)
    layers[0].to(device)

    fp_train_inps = torch.zeros(
        (train_size, seqlen, hidden_size), dtype=torch.bfloat16, device="cpu"
    )
    fp_val_inps = torch.zeros(
        (val_size, seqlen, hidden_size), dtype=torch.bfloat16, device="cpu"
    )

    caught_kwargs: dict[str, Any] = {}

    class _Catcher(nn.Module):
        def __init__(self, module: nn.Module, target_buf: torch.Tensor) -> None:
            super().__init__()
            self.module = module
            self.target_buf = target_buf
            self.offset = 0

        def forward(self, inp: torch.Tensor, **kwargs: Any) -> Any:
            n = inp.shape[0]
            self.target_buf[self.offset : self.offset + n].copy_(inp.detach().to(torch.bfloat16).cpu())
            self.offset += n
            if not caught_kwargs:
                for k, v in kwargs.items():
                    if k == "past_key_value":
                        continue
                    if isinstance(v, torch.Tensor):
                        caught_kwargs[k] = v.detach().cpu()
                    elif isinstance(v, tuple):
                        caught_kwargs[k] = tuple(
                            t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v
                        )
                    else:
                        caught_kwargs[k] = v
            raise ValueError("Catcher early exit")

    layers[0] = _Catcher(layers[0], fp_train_inps)
    with torch.no_grad():
        for start in range(0, train_size, catch_bs):
            b = train_tokens[start : min(start + catch_bs, train_size)].to(device)
            try:
                model(b)
            except ValueError:
                pass
    layers[0] = layers[0].module

    layers[0] = _Catcher(layers[0], fp_val_inps)
    with torch.no_grad():
        for start in range(0, val_size, catch_bs):
            b = val_tokens[start : min(start + catch_bs, val_size)].to(device)
            try:
                model(b)
            except ValueError:
                pass
    layers[0] = layers[0].module

    # Move embed_tokens, rotary_emb, and layer[0] back to CPU
    layers[0].to("cpu")
    model.model.embed_tokens.to("cpu")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    empty_cache(device)

    quant_train_inps = fp_train_inps.clone()
    quant_val_inps = fp_val_inps.clone()

    total_iters = epochs * n_train_batches
    q_min_lr = quant_lr / min_lr_factor
    w_min_lr = weight_lr / min_lr_factor
    gen = torch.Generator()
    gen.manual_seed(seed)

    block_logs: list[dict[str, float]] = []

    n_run_blocks = min(len(layers), max_blocks) if max_blocks is not None else len(layers)
    for block_idx in range(n_run_blocks):
        block_t0 = time.perf_counter()
        qlayer = layers[block_idx].to(device)

        # Step 1: compute unmodified FP block targets
        _update_block_cache(qlayer, fp_train_inps, caught_kwargs, device, infer_bs=infer_bs)
        _update_block_cache(qlayer, fp_val_inps, caught_kwargs, device, infer_bs=infer_bs)

        # Step 2: replace the 7 target nn.Linear layers with QuantLinearS1 (norms & bias stay frozen BF16)
        target_linears = get_target_linears(qlayer, group_size=group_size)
        qlin_map: dict[str, QuantLinearS1] = {}
        for name, lin in target_linears.items():
            qlin = QuantLinearS1(lin, wbits=wbits, group_size=group_size).to(device)
            qlin.set_quant_state(weight_quant=True)
            set_module_by_name(qlayer, name, qlin)
            qlin_map[name] = qlin

        # Freeze everything in block except QuantLinearS1 weight & quantizer params
        for p in qlayer.parameters():
            p.requires_grad_(False)

        quant_params: list[nn.Parameter] = []
        weight_params: list[nn.Parameter] = []
        for qlin in qlin_map.values():
            qlin.weight.requires_grad_(True)
            qlin.weight_quantizer.scale.requires_grad_(True)
            qlin.weight_quantizer.zero_point.requires_grad_(True)
            weight_params.append(qlin.weight)
            quant_params.extend([qlin.weight_quantizer.scale, qlin.weight_quantizer.zero_point])

        param_groups = [
            {"params": quant_params, "lr": quant_lr, "weight_decay": weight_decay},
            {"params": weight_params, "lr": weight_lr, "weight_decay": weight_decay},
        ]
        optimizer = torch.optim.AdamW(param_groups, foreach=False)

        dev_kwargs = _move_kwargs_to_device(caught_kwargs, device)
        best_val_loss = float("inf")
        early_stop_count = 0
        last_train_loss = 0.0
        last_val_loss = 0.0
        step_idx = 0

        qlayer.train()
        for epoch in range(epochs):
            perm = torch.randperm(n_train_batches, generator=gen).tolist()
            loss_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            acc_count = 0
            recent_losses: list[float] = []

            for b_i, batch_idx in enumerate(perm):
                s = batch_idx * batch_size
                e = s + batch_size
                q_inp = quant_train_inps[s:e].to(device)
                fp_lbl = fp_train_inps[s:e].to(device)
                kw = _slice_kwargs(dev_kwargs, q_inp.shape[0])

                quant_out = qlayer(q_inp, **kw)[0]
                loss = F.mse_loss(fp_lbl.float(), quant_out.float())
                loss_acc_t = loss_acc_t + loss.detach()
                acc_count += 1

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if monitor is not None:
                    monitor.sample_now()
                optimizer.step()

                step_idx += 1
                cos_factor = 0.5 * (1.0 + math.cos(math.pi * step_idx / max(1, total_iters)))
                optimizer.param_groups[0]["lr"] = q_min_lr + (quant_lr - q_min_lr) * cos_factor
                optimizer.param_groups[1]["lr"] = w_min_lr + (weight_lr - w_min_lr) * cos_factor

                if acc_count == 32 or (b_i + 1) == len(perm):
                    mean_chunk_loss = float((loss_acc_t / acc_count).item())
                    if not math.isfinite(mean_chunk_loss):
                        raise RuntimeError(f"EfficientQAT S1 NaN/Inf loss at block={block_idx} epoch={epoch}")
                    recent_losses.append(mean_chunk_loss)
                    loss_acc_t.zero_()
                    acc_count = 0

            last_train_loss = float(sum(recent_losses[-2:]) / max(1, len(recent_losses[-2:])))

            # Validation MSE
            qlayer.eval()
            val_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            val_tok_cnt = 0
            with torch.no_grad():
                for start in range(0, val_size, infer_bs):
                    end = min(start + infer_bs, val_size)
                    q_inp = quant_val_inps[start:end].to(device)
                    fp_lbl = fp_val_inps[start:end].to(device)
                    kw = _slice_kwargs(dev_kwargs, q_inp.shape[0])
                    quant_out = qlayer(q_inp, **kw)[0]
                    val_loss_sum = val_loss_sum + F.mse_loss(fp_lbl.float(), quant_out.float(), reduction="sum")
                    val_tok_cnt += fp_lbl.numel()
            last_val_loss = float((val_loss_sum / max(1, val_tok_cnt)).item())
            qlayer.train()

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                early_stop_count = 0
            else:
                early_stop_count += 1
                if early_stop > 0 and early_stop_count >= early_stop:
                    break

        optimizer.zero_grad(set_to_none=True)
        del optimizer

        # Step 3: S1 -> S2 handoff inside block BEFORE propagating quant_inps to next block
        qlayer.eval()
        for name, qlin in qlin_map.items():
            e2e_lin = FakeE2EQuantLinear.from_quant_linear(qlin).to(device)
            set_module_by_name(qlayer, name, e2e_lin)
            del qlin

        _update_block_cache(qlayer, quant_train_inps, caught_kwargs, device, infer_bs=infer_bs)
        _update_block_cache(qlayer, quant_val_inps, caught_kwargs, device, infer_bs=infer_bs)

        layers[block_idx] = qlayer.to("cpu")
        empty_cache(device)
        gc.collect()
        block_dt = time.perf_counter() - block_t0
        block_logs.append(
            {"block": block_idx, "train_mse": last_train_loss, "val_mse": last_val_loss}
        )
        print(
            f"  [S1 block {block_idx + 1:2d}/{n_run_blocks}] train_mse={last_train_loss:.6f} "
            f"val_mse={last_val_loss:.6f} elapsed={block_dt:.1f}s",
            flush=True,
        )

    del fp_train_inps, fp_val_inps, quant_train_inps, quant_val_inps
    model.config.use_cache = orig_use_cache
    sync_and_settle_mps(0.5, device)

    return {
        "n_blocks": len(layers),
        "s1_tokens": int((n_train_batches * batch_size) * seqlen * epochs),
        "block_logs": block_logs,
    }
