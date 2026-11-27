"""BitDistiller quantizers (SteInt2Asym, SteInt3Asym, patched SteN2F3) and FP32 QLinear."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from qat_bench.core.model_utils import get_decoder_layers, get_target_linears, set_module_by_name


class Round(Function):
    """Exact port of BitDistiller/quantization/quantizer.py Round (half away from zero)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.clone()


def pseudo_quantize_tensor(
    w: torch.Tensor,
    n_bit: int = 8,
    zero_point: bool = True,
    q_group_size: int = -1,
) -> torch.Tensor:
    """Simulated INT quantization used by BitDistiller autoclip."""
    org_shape = w.shape
    if q_group_size > 0:
        assert org_shape[-1] % q_group_size == 0
        w = w.reshape(-1, q_group_size)
    elif q_group_size == -1:
        w = w.reshape(-1, w.shape[-1])
    assert w.dim() == 2

    if zero_point:
        max_val = w.amax(dim=1, keepdim=True)
        min_val = w.amin(dim=1, keepdim=True)
        max_int = 2 ** n_bit - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
    else:
        max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        max_int = 2 ** (n_bit - 1) - 1
        min_int = -(2 ** (n_bit - 1))
        scales = max_val / max_int
        zeros = 0

    w_q = (torch.clamp(torch.round(w / scales) + zeros, min_int, max_int) - zeros) * scales
    return w_q.reshape(org_shape)


class _SteIntAsymBase(nn.Module):
    """Shared asymmetric integer STE quantizer for W2 and W3."""

    def __init__(self, bit: int, q_group_size: int = 128) -> None:
        super().__init__()
        self.bit = int(bit)
        self.q_group_size = int(q_group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        org_shape = x.shape
        if self.q_group_size > 0:
            assert org_shape[-1] % self.q_group_size == 0
            xg = x.reshape(-1, self.q_group_size)
        else:
            xg = x.reshape(-1, org_shape[-1])
        assert xg.dim() == 2

        max_val = xg.amax(dim=1, keepdim=True)
        min_val = xg.amin(dim=1, keepdim=True)
        max_int = 2 ** self.bit - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)

        xq = (torch.clamp(Round.apply(xg / scales) + zeros, min_int, max_int) - zeros) * scales
        return xq.reshape(org_shape)


class SteInt3AsymQuantizer(_SteIntAsymBase):
    """3-bit asymmetric integer STE quantizer."""

    def __init__(self, q_group_size: int = 128) -> None:
        super().__init__(bit=3, q_group_size=q_group_size)


class SteInt2AsymQuantizer(_SteIntAsymBase):
    """2-bit asymmetric integer STE quantizer."""

    def __init__(self, q_group_size: int = 128) -> None:
        super().__init__(bit=2, q_group_size=q_group_size)


class SteN2F3Quantizer(nn.Module):
    """NF3-Asym STE quantizer with clamp(min=1e-5) and pre-registered FP32 constant buffers."""

    def __init__(self, q_group_size: int = 128) -> None:
        super().__init__()
        self.q_group_size = int(q_group_size)
        # Register 9 NF3 thresholds & levels as float32 buffers to avoid per-step .to(dev) overhead
        for name, val in [
            ("pos_t4", 0.8114928305149078),
            ("pos_t3", 0.5024898052215576),
            ("pos_t2", 0.2826657369732857),
            ("pos_t1", 0.0916687622666359),
            ("pos_v4", 1.0),
            ("pos_v3", 0.6229856610298157),
            ("pos_v2", 0.3819939494132996),
            ("pos_v1", 0.1833375245332718),
            ("zero_v", 0.0),
            ("neg_t1", -0.1234657019376755),
            ("neg_t2", -0.39097706973552704),
            ("neg_t3", -0.7675113677978516),
            ("neg_v1", -0.2469314038753510),
            ("neg_v2", -0.5350227355957031),
            ("neg_v3", -1.0),
        ]:
            self.register_buffer(name, torch.tensor(val, dtype=torch.float32), persistent=False)

    def round_n2f3(self, q_pos: torch.Tensor, q_neg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qp = torch.where(q_pos >= self.pos_t4, self.pos_v4, q_pos)
        qp = torch.where((q_pos < self.pos_t4) & (q_pos >= self.pos_t3), self.pos_v3, qp)
        qp = torch.where((q_pos < self.pos_t3) & (q_pos >= self.pos_t2), self.pos_v2, qp)
        qp = torch.where((q_pos < self.pos_t2) & (q_pos >= self.pos_t1), self.pos_v1, qp)
        qp = torch.where(q_pos < self.pos_t1, self.zero_v, qp)

        qn = torch.where(q_neg >= self.neg_t1, self.zero_v, q_neg)
        qn = torch.where((q_neg < self.neg_t1) & (q_neg >= self.neg_t2), self.neg_v1, qn)
        qn = torch.where((q_neg < self.neg_t2) & (q_neg >= self.neg_t3), self.neg_v2, qn)
        qn = torch.where(q_neg < self.neg_t3, self.neg_v3, qn)
        return qp, qn

    def round_pass(self, q_pos: torch.Tensor, q_neg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_pos, y_neg = self.round_n2f3(q_pos, q_neg)
        return (y_pos - q_pos).detach() + q_pos, (y_neg - q_neg).detach() + q_neg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        org_shape = x.shape
        if self.q_group_size > 0:
            assert org_shape[-1] % self.q_group_size == 0
            qx = x.reshape(-1, self.q_group_size)
        else:
            qx = x.reshape(-1, org_shape[-1])
        assert qx.dim() == 2

        max_val = qx.amax(dim=1, keepdim=True)
        min_val = qx.amin(dim=1, keepdim=True)

        # Patched clamp(min=1e-5) preventing division-by-zero NaN on all-pos/all-neg/all-zero groups
        scale_pos = torch.abs(max_val).clamp(min=1e-5)
        scale_neg = torch.abs(min_val).clamp(min=1e-5)

        zeros = torch.zeros_like(qx)
        x_pos = torch.where(qx >= 0, qx, zeros)
        x_neg = torch.where(qx < 0, qx, zeros)

        q_pos = x_pos / scale_pos
        q_neg = x_neg / scale_neg
        q_pos, q_neg = self.round_pass(q_pos, q_neg)

        qx = q_pos * scale_pos + q_neg * scale_neg
        return qx.reshape(org_shape)


class QLinear(nn.Module):
    """BitDistiller linear layer with FP32 trainable weights, FP32 quantization, and BF16 frozen bias."""

    def __init__(
        self,
        org_module: nn.Linear,
        quant_type: str = "ste-n2f3",
        q_group_size: int = 128,
    ) -> None:
        super().__init__()
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        self.quant_type = quant_type
        self.weight = nn.Parameter(org_module.weight.detach().float().clone())
        if org_module.bias is not None:
            self.register_buffer("bias", org_module.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None

        if quant_type == "ste-n2f3":
            self.weight_quantizer: nn.Module = SteN2F3Quantizer(q_group_size=q_group_size)
        elif quant_type == "int3-asym":
            self.weight_quantizer = SteInt3AsymQuantizer(q_group_size=q_group_size)
        elif quant_type == "int2-asym":
            self.weight_quantizer = SteInt2AsymQuantizer(q_group_size=q_group_size)
        else:
            raise ValueError(
                f"Unsupported quant_type '{quant_type}'. Expected one of ['ste-n2f3', 'int3-asym', 'int2-asym']"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.weight_quantizer(self.weight.float()).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_q, b)


def convert_model_to_qlinear(
    model: nn.Module,
    quant_type: str,
    group_size: int = 128,
) -> nn.Module:
    """Replace ONLY the 7 target decoder linear projections with QLinear."""
    for layer in get_decoder_layers(model):
        for name, lin in get_target_linears(layer, group_size=group_size).items():
            qlin = QLinear(lin, quant_type=quant_type, q_group_size=group_size).to(lin.weight.device)
            set_module_by_name(layer, name, qlin)
    return model
