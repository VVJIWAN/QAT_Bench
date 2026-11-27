"""Base interface for QAT methods in qat_bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import torch
import torch.nn as nn


class QATMethod(ABC):
    """Abstract interface shared by EfficientQAT, LR-QAT, and BitDistiller."""

    name: str

    @abstractmethod
    def preprocess(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Run any method-specific preprocessing (autoclip, teacher gen, block-ap, etc.)."""

    @abstractmethod
    def prepare_model(self, model: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        """Convert target linear layers and freeze non-target parameters."""

    @abstractmethod
    def get_param_groups(self, model: nn.Module, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        """Return AdamW parameter groups in FP32."""

    @abstractmethod
    def build_loss_fn(self, *args: Any, **kwargs: Any) -> Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor]:
        """Return loss callable taking (model, batch_dict) -> scalar loss tensor."""
