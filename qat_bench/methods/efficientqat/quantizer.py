"""EfficientQAT UniformAffineQuantizer and Stage 1 QuantLinearS1."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIPMIN = 1e-4


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator for rounding."""
    return (x.round() - x).detach() + x


def clamp_ste(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """Straight-Through Estimator for clamping."""
    return (x.clamp(min_val, max_val) - x).detach() + x


class UniformAffineQuantizer(nn.Module):
    """Port of EfficientQAT/quantize/quantizer.py UniformAffineQuantizer."""

    def __init__(
        self,
        n_bits: int = 3,
        group_size: int = 128,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        assert 2 <= n_bits <= 16, "bitwidth not supported"
        self.n_bits = n_bits
        self.qmin = 0
        self.qmax = (2 ** n_bits) - 1
        self.group_size = group_size if group_size != -1 else weight.shape[-1]
        self.enable = True

        if weight is not None:
            assert weight.shape[-1] % self.group_size == 0
            with torch.no_grad():
                x = weight.detach().float().reshape(-1, self.group_size)
                xmin = x.amin([-1], keepdim=True)
                xmax = x.amax([-1], keepdim=True)
                qrange = xmax - xmin
                scale = (qrange / (2 ** self.n_bits - 1)).clamp(min=1e-4, max=1e4)
                zero_point = (-(xmin / scale).clamp(min=-1e4, max=1e4)).round()
                self.scale = nn.Parameter(scale)
                self.zero_point = nn.Parameter(zero_point)

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        scale = clamp_ste(self.scale, 1e-4, 1e4)
        round_zero_point = clamp_ste(round_ste(self.zero_point), self.qmin, self.qmax)

        dim1, dim2 = x.shape
        xg = x.reshape(-1, self.group_size)
        x_int = round_ste(xg / scale)
        x_int = x_int.add(round_zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int.sub(round_zero_point).mul(scale)
        return x_dequant.reshape(dim1, dim2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_bits >= 16 or not self.enable:
            return x
        return self.fake_quant(x)


class QuantLinearS1(nn.Module):
    """Stage 1 QuantLinear with FP32 trainable weights/quantizer and BF16 frozen bias."""

    def __init__(self, org_module: nn.Linear, wbits: int, group_size: int) -> None:
        super().__init__()
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        self.weight = nn.Parameter(org_module.weight.detach().float().clone())
        if org_module.bias is not None:
            self.register_buffer("bias", org_module.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None
        self.use_weight_quant = False
        self.weight_quantizer = UniformAffineQuantizer(
            n_bits=wbits,
            group_size=group_size,
            weight=self.weight,
        )

    def set_quant_state(self, weight_quant: bool = False) -> None:
        self.use_weight_quant = weight_quant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_weight_quant:
            w = self.weight_quantizer(self.weight)
        else:
            w = self.weight
        w = w.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)
