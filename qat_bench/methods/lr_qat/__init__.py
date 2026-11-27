"""LR-QAT method adapter for qat_bench."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from qat_bench.core.device import seed_everything
from qat_bench.core.losses import chunked_cross_entropy_loss
from qat_bench.core.model_utils import freeze_non_target_params
from qat_bench.methods import register_method
from qat_bench.methods.base import QATMethod
from qat_bench.methods.lr_qat.linear import LRQATLinear, apply_lr_qat


@register_method
class LRQATMethod(QATMethod):
    """Low-Rank QAT with Qb.(8-b) fixed-point Phi_0 and linear-level checkpointing."""

    name = "lr_qat"

    def preprocess(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # LR-QAT range estimation happens cleanly inside prepare_model (Data-Free)
        return {}

    def prepare_model(
        self,
        model: nn.Module,
        wbits: int,
        group_size: int,
        symmetric: bool,
        cfg: dict[str, Any],
        device: torch.device | None = None,
        seed: int = 42,
    ) -> nn.Module:
        seed_everything(seed)
        lq_cfg = cfg["lr_qat"]
        freeze_non_target_params(model)
        for p in model.parameters():
            p.requires_grad_(False)

        apply_lr_qat(
            model=model,
            wbits=wbits,
            group_size=group_size,
            symmetric=symmetric,
            r=int(lq_cfg.get("r", 32)),
            alpha=float(lq_cfg.get("alpha", 1.0)),
            num_candidates=int(lq_cfg.get("num_candidates", 100)),
            lp_norm=float(lq_cfg.get("lp_norm", 4.0)),
            use_checkpointing=bool(lq_cfg.get("linear_checkpointing", True)),
            device=device,
        )

        # Explicitly disable HF block gradient checkpointing to prevent double recomputation
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = False
        if device is not None:
            model.to(device)
        return model

    def get_param_groups(
        self,
        model: nn.Module,
        wbits: int,
        cfg: dict[str, Any],
    ) -> list[dict[str, Any]]:
        lq_cfg = cfg["lr_qat"]
        lr_ab = float(lq_cfg.get("lr_ab", 1e-3))
        scales_lr = float(lq_cfg["scales_lr_w2"] if wbits == 2 else lq_cfg["scales_lr_w3"])
        wd = float(lq_cfg.get("weight_decay", 0.0))

        lora_params: list[nn.Parameter] = []
        scale_params: list[nn.Parameter] = []
        for mod in model.modules():
            if isinstance(mod, LRQATLinear):
                lora_params.extend([mod.lora_A, mod.lora_Bt])
                scale_params.append(mod.scale)

        assert len(lora_params) > 0 and len(scale_params) > 0
        return [
            {"params": lora_params, "lr": lr_ab, "weight_decay": wd},
            {"params": scale_params, "lr": scales_lr, "weight_decay": wd},
        ]

    def build_loss_fn(self, **kwargs: Any) -> Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor]:
        def _ce_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            input_ids = batch["input_ids"]
            hidden = model.model(input_ids=input_ids, use_cache=False)[0]
            return chunked_cross_entropy_loss(
                hidden[:, :-1, :],
                input_ids[:, 1:],
                model.get_output_embeddings(),
                chunk_size=256,
            )

        return _ce_loss
