"""BitDistiller method adapter for qat_bench."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from qat_bench.core.device import empty_cache
from qat_bench.core.model_utils import freeze_non_target_params
from qat_bench.methods import register_method
from qat_bench.methods.base import QATMethod
from qat_bench.methods.bitdistiller.autoclip import apply_clip_to_model, run_autoclip
from qat_bench.methods.bitdistiller.cakld import compute_cakld_gamma, make_bitdistiller_loss_fn
from qat_bench.methods.bitdistiller.quantizers import QLinear, convert_model_to_qlinear
from qat_bench.methods.bitdistiller.teacher_gen import generate_teacher_data


def grid_to_bitdistiller_types(wbits: int, grid: str) -> tuple[str, str]:
    """Map (wbits, grid) to (autoclip_type, qlinear_type)."""
    g = grid.upper()
    if wbits == 3 and g in ("NF3", "NF3-ASYM"):
        return "nf3", "ste-n2f3"
    if wbits == 3 and g in ("INT3", "INT3-ASYM"):
        return "int", "int3-asym"
    if wbits == 2 and g in ("INT2", "INT2-ASYM"):
        return "int", "int2-asym"
    raise ValueError(f"Unsupported BitDistiller combination: wbits={wbits}, grid={grid}")


@register_method
class BitDistillerMethod(QATMethod):
    """BitDistiller (AutoClip + optional Teacher Gen + CAKLD self-distillation)."""

    name = "bitdistiller"

    def preprocess(
        self,
        teacher_model: nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        calib_tokens: torch.Tensor,
        train_tokens: torch.Tensor,
        wbits: int,
        grid: str,
        track: str,
        group_size: int,
        cfg: dict[str, Any],
        cache_dir: Path,
        device: torch.device,
        teacher_offload: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        bd_cfg = cfg["bitdistiller"]
        ac_type, _ = grid_to_bitdistiller_types(wbits, grid)
        clip_dir = cache_dir / "clip_cache"
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_path = clip_dir / f"w{wbits}_{ac_type}_g{group_size}.pt"

        t0 = time.perf_counter()
        if clip_path.exists():
            clip_results = torch.load(clip_path, map_location="cpu", weights_only=True)
            clip_from_cache = True
        else:
            ac_cfg = bd_cfg["autoclip"]
            clip_results = run_autoclip(
                model=teacher_model,
                calib_tokens=calib_tokens,
                wbits=wbits,
                quant_type=ac_type,
                group_size=group_size,
                micro_batch=int(ac_cfg.get("micro_batch", 8)),
                n_grid=int(ac_cfg.get("n_grid", 20)),
                max_shrink=float(ac_cfg.get("max_shrink", 0.5)),
                n_sample_token=int(ac_cfg.get("n_sample_token", 512)),
                exclude_patterns=tuple(ac_cfg.get("exclude_patterns", ("q_", "k_", "query", "key", "Wqkv"))),
                device=device,
            )
            torch.save(clip_results, clip_path)
            clip_from_cache = False
        autoclip_time_s = time.perf_counter() - t0

        teacher_gen_time_s = 0.0
        gen_meta: dict[str, Any] = {}
        if track == "gen":
            t1 = time.perf_counter()
            gen_path = cache_dir / "gen_4k.pt"
            gen_meta = generate_teacher_data(
                teacher_model=teacher_model,
                tokenizer=tokenizer,
                train_tokens=train_tokens,
                cache_path=gen_path,
                gen_cfg=bd_cfg["teacher_gen"],
                device=device,
            )
            teacher_gen_time_s = time.perf_counter() - t1
            train_data = gen_meta["tokens"]
            if teacher_offload:
                teacher_model.to("cpu")
                empty_cache(device)
        elif track == "raw":
            train_data = train_tokens
        else:
            raise ValueError(f"Unknown BitDistiller track '{track}'; expected 'gen' or 'raw'")

        t2 = time.perf_counter()
        if teacher_offload:
            teacher_model.to("cpu")
        else:
            teacher_model.to(device)
        gamma = compute_cakld_gamma(
            teacher_model=teacher_model,
            tokens=train_data,
            cakld_steps=int(bd_cfg["cakld"].get("cakld_steps", 10)),
            effective_batch_size=int(cfg.get("micro_batch_size", 1)) * int(cfg.get("grad_accum_steps", 16)),
            micro_batch_size=int(cfg.get("micro_batch_size", 1)),
            device=device,
            teacher_offload=teacher_offload,
            seed=seed,
        )
        gamma_time_s = time.perf_counter() - t2

        return {
            "clip_results": clip_results,
            "clip_path": str(clip_path),
            "clip_from_cache": clip_from_cache,
            "train_tokens": train_data,
            "gamma": gamma,
            "unique_4gram_ratio": gen_meta.get("unique_4gram_ratio"),
            "autoclip_time_s": round(autoclip_time_s, 3),
            "teacher_gen_time_s": round(teacher_gen_time_s, 3),
            "gamma_time_s": round(gamma_time_s, 3),
            "preprocess_time_s": round(autoclip_time_s + teacher_gen_time_s + gamma_time_s, 3),
        }

    def prepare_model(
        self,
        model: nn.Module,
        wbits: int,
        grid: str,
        group_size: int,
        clip_results: dict[str, Any] | None,
        cfg: dict[str, Any],
        device: torch.device | None = None,
    ) -> nn.Module:
        _, qlinear_type = grid_to_bitdistiller_types(wbits, grid)
        freeze_non_target_params(model)
        for p in model.parameters():
            p.requires_grad_(False)

        convert_model_to_qlinear(model, quant_type=qlinear_type, group_size=group_size)
        if clip_results is not None:
            apply_clip_to_model(model, clip_results)

        for mod in model.modules():
            if isinstance(mod, QLinear):
                mod.weight.requires_grad_(True)

        if cfg["bitdistiller"]["train"].get("block_gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        gc.collect()
        if device is not None:
            model.to(device)
        return model

    def get_param_groups(
        self,
        model: nn.Module,
        cfg: dict[str, Any],
    ) -> list[dict[str, Any]]:
        t_cfg = cfg["bitdistiller"]["train"]
        lr = float(t_cfg.get("lr", 8e-6))
        wd = float(t_cfg.get("weight_decay", 0.0))
        weights = [mod.weight for mod in model.modules() if isinstance(mod, QLinear)]
        assert len(weights) > 0
        return [{"params": weights, "lr": lr, "weight_decay": wd}]

    def build_loss_fn(
        self,
        teacher_model: nn.Module,
        gamma: float,
        device: torch.device,
        teacher_offload: bool = False,
    ) -> Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor]:
        return make_bitdistiller_loss_fn(
            teacher_model=teacher_model,
            gamma=gamma,
            device=device,
            teacher_offload=teacher_offload,
        )
