"""Pure PyTorch Stage 2 FakeE2EQuantLinear replacing CUDA Triton int_linear_real.py."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from qat_bench.methods.efficientqat.quantizer import QuantLinearS1, clamp_ste


class FakeE2EQuantLinear(nn.Module):
    """Frozen uint8 w_int/zeros + trainable FP32 scales for Stage 2 E2E-QP."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        wbits: int,
        group_size: int,
        w_int: torch.Tensor,
        zeros: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.wbits = wbits
        self.group_size = group_size
        self.register_buffer("w_int", w_int.to(torch.uint8).contiguous())
        self.register_buffer("zeros", zeros.to(torch.uint8).contiguous())
        self.scales = nn.Parameter(scales.float().contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_quant_linear(cls, qlin: QuantLinearS1) -> "FakeE2EQuantLinear":
        """Extract clamped uint8 w_int/zeros and FP32 scales from a Stage 1 QuantLinearS1."""
        q = qlin.weight_quantizer
        qmax = (2 ** q.n_bits) - 1
        with torch.no_grad():
            scales = q.scale.detach().clamp(min=1e-4, max=1e4).float().clone()
            zeros_f = q.zero_point.detach().float().round().clamp(0, qmax)
            zeros = zeros_f.to(torch.uint8)
            w_g = qlin.weight.detach().float().reshape(-1, q.group_size)
            w_int = (torch.round(w_g / scales) + zeros_f).clamp(0, qmax)
            w_int = w_int.reshape(qlin.out_features, qlin.in_features).to(torch.uint8)
            bias = qlin.bias.detach().to(torch.bfloat16).clone() if qlin.bias is not None else None
        return cls(
            in_features=qlin.in_features,
            out_features=qlin.out_features,
            wbits=q.n_bits,
            group_size=q.group_size,
            w_int=w_int,
            zeros=zeros,
            scales=scales,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = clamp_ste(self.scales, 1e-4, 1e4)
        w_g = self.w_int.reshape(-1, self.group_size).float()
        w_hat = ((w_g - self.zeros.float()) * scale).reshape(
            self.out_features, self.in_features
        )
        w_hat = w_hat.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_hat, b)
