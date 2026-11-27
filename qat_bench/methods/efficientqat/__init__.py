"""EfficientQAT method adapter for qat_bench."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from qat_bench.core.losses import chunked_cross_entropy_loss
from qat_bench.core.model_utils import freeze_non_target_params, get_decoder_layers
from qat_bench.methods import register_method
from qat_bench.methods.base import QATMethod
from qat_bench.methods.efficientqat.block_ap import evaluate_minmax_step0, run_block_ap
from qat_bench.methods.efficientqat.fake_e2e_linear import FakeE2EQuantLinear


@register_method
class EfficientQATMethod(QATMethod):
    """Two-stage EfficientQAT (Stage 1 Block-AP + Stage 2 FakeE2E-QP)."""

    name = "efficientqat"

    def preprocess(
        self,
        model: nn.Module,
        train_tokens: torch.Tensor,
        val_tokens: torch.Tensor,
        wbits: int,
        group_size: int,
        cfg: dict[str, Any],
        device: torch.device,
        seed: int = 42,
        monitor: Any = None,
    ) -> dict[str, Any]:
        s1_cfg = cfg["efficientqat"]["stage1"]
        res = run_block_ap(
            model=model,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            wbits=wbits,
            group_size=group_size,
            s1_cfg=s1_cfg,
            device=device,
            seed=seed,
            monitor=monitor,
        )
        return res

    def evaluate_step0(
        self,
        model: nn.Module,
        eval_fn: Callable[[], dict[str, float]],
        wbits: int,
        group_size: int,
    ) -> dict[str, float]:
        return evaluate_minmax_step0(model, eval_fn, wbits=wbits, group_size=group_size)

    def prepare_model(
        self,
        model: nn.Module,
        cfg: dict[str, Any] | None = None,
    ) -> nn.Module:
        freeze_non_target_params(model)
        # Ensure all FakeE2EQuantLinear scales are trainable FP32 and everything else frozen
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in model.modules():
            if isinstance(mod, FakeE2EQuantLinear):
                mod.scales.data = mod.scales.data.float()
                mod.scales.requires_grad_(True)

        if cfg and cfg.get("efficientqat", {}).get("stage2", {}).get("block_gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        return model

    def get_param_groups(
        self,
        model: nn.Module,
        wbits: int,
        cfg: dict[str, Any],
    ) -> list[dict[str, Any]]:
        s2_cfg = cfg["efficientqat"]["stage2"]
        lr = float(s2_cfg["scales_lr_w2"] if wbits == 2 else s2_cfg["scales_lr_w3"])
        wd = float(s2_cfg.get("weight_decay", 0.0))
        scales = [
            mod.scales for mod in model.modules() if isinstance(mod, FakeE2EQuantLinear)
        ]
        assert len(scales) > 0, "No FakeE2EQuantLinear modules found; run Stage 1 preprocess first"
        return [{"params": scales, "lr": lr, "weight_decay": wd}]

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
