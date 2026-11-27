"""BitDistiller asymmetric clipping search (micro_batch=8, rotary_emb + HF 4.46 kwargs compatible)."""

from __future__ import annotations

import functools
import gc
import math
from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from qat_bench.core.device import empty_cache
from qat_bench.core.model_utils import get_decoder_layers, get_target_linears
from qat_bench.methods.bitdistiller.quantizers import SteN2F3Quantizer, pseudo_quantize_tensor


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
def auto_2clip_layer(
    w: torch.Tensor,
    input_feat: torch.Tensor,
    n_bit: int,
    quant_type: str,
    group_size: int = 128,
    n_grid: int = 20,
    max_shrink: float = 0.5,
    n_sample_token: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Port of BitDistiller/quantization/autoclip.py auto_2clip_layer."""
    assert w.dim() == 2
    gs = group_size if group_size > 0 else w.shape[1]

    feat = input_feat.detach().float().view(-1, input_feat.shape[-1])
    feat = feat.reshape(1, feat.shape[0], -1, gs)
    stride = max(1, feat.shape[1] // n_sample_token)
    feat = feat[:, 0::stride]

    w_fp = w.detach().float().reshape(w.shape[0], 1, -1, gs)
    if w_fp.shape[0] % 256 == 0:
        oc_batch_size = 256
    elif w_fp.shape[0] % 64 == 0:
        oc_batch_size = 64
    else:
        oc_batch_size = math.gcd(w_fp.shape[0], 64)

    nf3_quantizer = SteN2F3Quantizer(q_group_size=gs).to(w.device) if quant_type == "nf3" else None
    feat = feat.to(w.device)

    best_max_all: list[torch.Tensor] = []
    best_min_all: list[torch.Tensor] = []
    n_shrink_steps = int(max_shrink * n_grid)

    for i_b in range(w_fp.shape[0] // oc_batch_size):
        w_sub = w_fp[i_b * oc_batch_size : (i_b + 1) * oc_batch_size]
        org_max = w_sub.amax(dim=-1, keepdim=True)
        org_min = w_sub.amin(dim=-1, keepdim=True)
        best_max = org_max.clone()
        best_min = org_min.clone()
        min_errs = torch.full_like(org_max, 1e9)
        org_out = (feat * w_sub).sum(dim=-1)

        for i_sp in range(n_shrink_steps):
            max_val = org_max * (1.0 - i_sp / float(n_grid))
            for i_sn in range(n_shrink_steps):
                min_val = org_min * (1.0 - i_sn / float(n_grid))
                cur_w = torch.clamp(w_sub, min_val, max_val)
                if quant_type == "int":
                    q_w = pseudo_quantize_tensor(
                        cur_w, n_bit=n_bit, zero_point=True, q_group_size=gs
                    )
                elif quant_type == "nf3":
                    assert nf3_quantizer is not None
                    q_w = nf3_quantizer(cur_w)
                else:
                    raise ValueError(f"Unsupported autoclip quant_type: {quant_type}")

                cur_out = (feat * q_w).sum(dim=-1)
                err = (cur_out - org_out).pow(2).mean(dim=1).view(min_errs.shape)
                improved = err < min_errs
                min_errs[improved] = err[improved]
                best_max[improved] = max_val[improved]
                best_min[improved] = min_val[improved]

        best_max_all.append(best_max)
        best_min_all.append(best_min)

    return torch.cat(best_max_all, dim=0).squeeze(1).cpu(), torch.cat(best_min_all, dim=0).squeeze(1).cpu()


@torch.no_grad()
def apply_clip_to_model(model: nn.Module, clip_results: dict[str, Any]) -> None:
    """Apply precomputed (name, max_val, min_val) clipping bounds to model weights on any device."""
    clip_list = clip_results["clip"] if isinstance(clip_results, dict) else clip_results
    if not clip_list:
        return
    name_to_mod = dict(model.named_modules())
    for full_name, max_val, min_val in clip_list:
        mod = name_to_mod[full_name]
        dev = mod.weight.device
        dtype = mod.weight.dtype
        mx = max_val.to(device=dev, dtype=dtype)
        mn = min_val.to(device=dev, dtype=dtype)
        org_shape = mod.weight.shape
        w = mod.weight.data.reshape(*mx.shape[:2], -1)
        w = torch.clamp(w, mn, mx)
        mod.weight.data = w.reshape(org_shape)


@torch.no_grad()
def run_autoclip(
    model: nn.Module,
    calib_tokens: torch.Tensor,
    wbits: int,
    quant_type: str,
    group_size: int = 128,
    micro_batch: int = 8,
    n_grid: int = 20,
    max_shrink: float = 0.5,
    n_sample_token: int = 512,
    exclude_patterns: tuple[str, ...] = ("q_", "k_", "query", "key", "Wqkv"),
    device: torch.device | None = None,
) -> dict[str, list[tuple[str, torch.Tensor, torch.Tensor]]]:
    """Run BitDistiller asymmetric clipping on calib_tokens in micro_batch chunks."""
    dev = device or torch.device("cpu")
    orig_use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = False
    model.eval()

    layers = get_decoder_layers(model)
    model.to("cpu")
    model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(dev)
    layers[0].to(dev)

    inps_chunks: list[torch.Tensor] = []
    layer_kwargs: dict[str, Any] = {}

    class _Catcher(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, inp: torch.Tensor, **kwargs: Any) -> Any:
            inps_chunks.append(inp.detach().cpu())
            if not layer_kwargs:
                for k, v in kwargs.items():
                    if k == "past_key_value":
                        continue
                    if isinstance(v, torch.Tensor):
                        layer_kwargs[k] = v.detach().cpu()
                    elif isinstance(v, tuple):
                        layer_kwargs[k] = tuple(
                            t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v
                        )
                    else:
                        layer_kwargs[k] = v
            raise ValueError("Catcher early exit")

    layers[0] = _Catcher(layers[0])
    n_calib = calib_tokens.shape[0]
    for start in range(0, n_calib, micro_batch):
        batch = calib_tokens[start : start + micro_batch].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0].to("cpu")
    model.model.embed_tokens.to("cpu")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    empty_cache(dev)
    gc.collect()

    inps = torch.cat(inps_chunks, dim=0)  # (N, seqlen, hidden)
    clip_list: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    dev_kwargs = _move_kwargs_to_device(layer_kwargs, dev)

    for layer_idx, layer in enumerate(layers):
        layer = layer.to(dev)
        named_linears = get_target_linears(layer, group_size=group_size)
        input_feat: dict[str, list[torch.Tensor]] = defaultdict(list)

        def _hook(_m: nn.Module, x: tuple[torch.Tensor, ...], _y: Any, lname: str) -> None:
            input_feat[lname].append(x[0].detach().cpu())

        handles = [
            lin.register_forward_hook(functools.partial(_hook, lname=lname))
            for lname, lin in named_linears.items()
        ]

        next_chunks: list[torch.Tensor] = []
        for start in range(0, inps.shape[0], micro_batch):
            chunk = inps[start : start + micro_batch].to(dev)
            kw = _slice_kwargs(dev_kwargs, chunk.shape[0])
            out = layer(chunk, **kw)[0]
            next_chunks.append(out.detach().cpu())
        inps = torch.cat(next_chunks, dim=0)

        for h in handles:
            h.remove()

        feat_cat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}
        layer_clips: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        for lname, lin in named_linears.items():
            if any(pat in lname for pat in exclude_patterns):
                continue
            max_val, min_val = auto_2clip_layer(
                lin.weight,
                feat_cat[lname],
                n_bit=wbits,
                quant_type=quant_type,
                group_size=group_size,
                n_grid=n_grid,
                max_shrink=max_shrink,
                n_sample_token=n_sample_token,
            )
            full_name = f"model.layers.{layer_idx}.{lname}"
            layer_clips.append((full_name, max_val, min_val))

        clip_list.extend(layer_clips)
        layers[layer_idx] = layer.to("cpu")
        del feat_cat, input_feat
        empty_cache(dev)
        gc.collect()

    model.config.use_cache = orig_use_cache
    return {"clip": clip_list}
