"""LRQATLinear layer supporting Sym int8 Qb.(8-b) and Asym uint8 Qb.(8-b)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.checkpoint import checkpoint

from qat_bench.core.model_utils import get_decoder_layers, get_target_linears, set_module_by_name
from qat_bench.methods.lr_qat.range_est import estimate_range_lp_asym, estimate_range_lp_sym


class _RoundStraightThrough(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


round_ste_func = _RoundStraightThrough.apply


class LRQATLinear(nn.Module):
    """Memory-efficient LR-QAT linear layer with Qb.(8-b) fixed-point Phi_0 and FP32 LoRA."""

    def __init__(
        self,
        org_module: nn.Linear,
        n_bits: int = 3,
        group_size: int = 128,
        symmetric: bool = True,
        r: int = 32,
        alpha: float = 1.0,
        num_candidates: int = 100,
        lp_norm: float = 4.0,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        self.n_bits = int(n_bits)
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.r = int(r)
        self.alpha = float(alpha)
        self.lora_scaling = self.alpha / self.r if self.r > 0 else 1.0
        self.use_checkpointing = bool(use_checkpointing)
        self.frac_scale = float(2 ** (8 - self.n_bits))

        assert 2 <= self.n_bits <= 7
        assert self.in_features % self.group_size == 0

        if org_module.bias is not None:
            self.register_buffer("bias", org_module.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None

        w_fp32 = org_module.weight.detach().float()
        with torch.no_grad():
            if self.symmetric:
                self.q_min = float(-(2 ** (self.n_bits - 1)))
                self.q_max = float(2 ** (self.n_bits - 1) - 1)
                _, _, s_0 = estimate_range_lp_sym(
                    w_fp32,
                    n_bits=self.n_bits,
                    group_size=self.group_size,
                    lp_norm=lp_norm,
                    num_candidates=num_candidates,
                )
                w_g = w_fp32.reshape(-1, self.group_size)
                phi = torch.clamp(w_g / s_0, self.q_min, self.q_max) * self.frac_scale
                phi_0 = torch.round(phi).reshape(self.out_features, self.in_features).to(torch.int8)
                self.register_buffer("phi_0", phi_0)
                self.z_0 = None
            else:
                self.q_min = 0.0
                self.q_max = float(2 ** self.n_bits - 1)
                _, _, s_0, z_0 = estimate_range_lp_asym(
                    w_fp32,
                    n_bits=self.n_bits,
                    group_size=self.group_size,
                    lp_norm=lp_norm,
                    num_candidates=num_candidates,
                )
                w_g = w_fp32.reshape(-1, self.group_size)
                phi = torch.clamp(w_g / s_0 + z_0, self.q_min, self.q_max) * self.frac_scale
                phi_0 = torch.round(phi).reshape(self.out_features, self.in_features).to(torch.uint8)
                self.register_buffer("phi_0", phi_0)
                self.register_buffer("z_0", z_0.float().contiguous())

        self.scale = nn.Parameter(s_0.float().contiguous())

        # Trainable FP32 LoRA adapters: Bt kaiming_uniform, A zero-init -> step=0 A@Bt == 0
        dev = w_fp32.device
        self.lora_Bt = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32, device=dev))
        self.lora_A = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_Bt, a=math.sqrt(5))

    def _compute_w_int(self) -> torch.Tensor:
        phi_fp = self.phi_0.float() / self.frac_scale
        if self.r > 0:
            delta_w = (self.lora_A @ self.lora_Bt) * self.lora_scaling
            z = phi_fp + delta_w
        else:
            z = phi_fp
        return torch.clamp(round_ste_func(z), self.q_min, self.q_max)

    def _quant_forward(self, x: torch.Tensor) -> torch.Tensor:
        w_int = self._compute_w_int()
        w_g = w_int.reshape(-1, self.group_size)
        s = self.scale.clamp(min=1e-8)
        if self.z_0 is not None:
            w_hat = (w_g - self.z_0) * s
        else:
            w_hat = w_g * s
        w_hat = w_hat.reshape(self.out_features, self.in_features).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_hat, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training:
            return checkpoint(
                self._quant_forward,
                x,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._quant_forward(x)

    @torch.no_grad()
    def merge_to_int(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fuse LoRA adapters seamlessly into the b-bit integer matrix + scale (+ optional z_0)."""
        w_int = self._compute_w_int()
        target_dtype = torch.int8 if self.symmetric else torch.uint8
        return (
            w_int.to(target_dtype),
            self.scale.clamp(min=1e-8).detach().clone(),
            self.z_0.detach().clone() if self.z_0 is not None else None,
        )


def apply_lr_qat(
    model: nn.Module,
    wbits: int,
    group_size: int,
    symmetric: bool,
    r: int = 32,
    alpha: float = 1.0,
    num_candidates: int = 100,
    lp_norm: float = 4.0,
    use_checkpointing: bool = True,
    device: torch.device | None = None,
) -> nn.Module:
    """Replace target decoder linears with LRQATLinear layer-by-layer (fast LP_p4 on device)."""
    layers = get_decoder_layers(model)
    for layer in layers:
        target_linears = get_target_linears(layer, group_size=group_size)
        for name, lin in target_linears.items():
            if device is not None:
                lin = lin.to(device)
            lr_lin = LRQATLinear(
                lin,
                n_bits=wbits,
                group_size=group_size,
                symmetric=symmetric,
                r=r,
                alpha=alpha,
                num_candidates=num_candidates,
                lp_norm=lp_norm,
                use_checkpointing=use_checkpointing,
            )
            if device is not None:
                lr_lin = lr_lin.to(device)
            set_module_by_name(layer, name, lr_lin)
    return model
