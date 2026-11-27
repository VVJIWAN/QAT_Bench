"""Device management, seeding, MPS synchronization, and environment sanity checks."""

from __future__ import annotations

import gc
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import yaml


QAT_BENCH_ROOT = Path(__file__).resolve().parent.parent


def _sysctl_int(key: str) -> int:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
        return int(out)
    except Exception:
        return 0


def configure_cpu_threads() -> int:
    """Configure intra-op CPU threads using Super + Performance cores on 3-tier Apple Silicon (e.g. M6)."""
    cur = torch.get_num_threads()
    target = cur
    if sys.platform == "darwin":
        p0 = _sysctl_int("hw.perflevel0.physicalcpu")
        p1 = _sysctl_int("hw.perflevel1.physicalcpu")
        p2 = _sysctl_int("hw.perflevel2.physicalcpu")
        if p2 > 0:
            target = p0 + p1
        elif p0 > 0:
            target = p0
    if target > cur:
        torch.set_num_threads(target)
    return torch.get_num_threads()


def ensure_hf_home(default_path: str | None = None) -> str:
    """Ensure HF_HOME, TOKENIZERS_PARALLELISM, and CPU threads are set consistently."""
    resolved = default_path or str(Path.home() / ".cache" / "huggingface")
    os.environ.setdefault("HF_HOME", resolved)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_cpu_threads()
    return os.environ["HF_HOME"]


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_configs(method: str | None = None) -> dict[str, Any]:
    """Load common.yaml and optionally a method-specific YAML config."""
    cfg_dir = QAT_BENCH_ROOT / "configs"
    cfg = load_yaml_config(cfg_dir / "common.yaml")
    if method is not None:
        cfg[method] = load_yaml_config(cfg_dir / f"{method}.yaml")
    return cfg


def model_slug(backbone: str) -> str:
    """Convert HuggingFace model ID or path into a safe directory name."""
    return backbone.strip("/").replace("/", "__")


def get_device(preferred: str = "auto") -> torch.device:
    """Select execution device (MPS -> CUDA -> CPU for auto) and ensure CPU threads are configured."""
    configure_cpu_threads()
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, CPU PyTorch, MPS, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device | str | None = None) -> None:
    """Synchronize the active accelerator backend."""
    dev_type = device.type if isinstance(device, torch.device) else (
        str(device).split(":")[0] if device else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cache(device: torch.device | str | None = None) -> None:
    """Release cached allocator memory on MPS or CUDA."""
    dev_type = device.type if isinstance(device, torch.device) else (
        str(device).split(":")[0] if device else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync_and_settle_mps(sleep_s: float = 0.5, device: torch.device | None = None) -> None:
    """Run gc.collect, synchronize, empty_cache, and wait for OS memory reclamation."""
    gc.collect()
    synchronize(device)
    empty_cache(device)
    if sleep_s > 0:
        time.sleep(sleep_s)


def check_mps_bf16_ste_ckpt(device: torch.device | None = None) -> dict[str, Any]:
    """Run a quick sanity test for BF16 + STE + non-reentrant checkpointing + AdamW(foreach=False)."""
    dev = device or get_device()
    x = torch.randn(2, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(128, 128, device=dev, dtype=torch.float32))
    s = torch.nn.Parameter(torch.full((128, 1), 0.05, device=dev, dtype=torch.float32))
    opt = torch.optim.AdamW([w, s], lr=1e-4, foreach=False)

    def _fn(inp: torch.Tensor) -> torch.Tensor:
        scaled = w / s.clamp(min=1e-8)
        q = (scaled.round() - scaled).detach() + scaled
        w_hat = (q.clamp(-4, 3) * s.clamp(min=1e-8)).to(inp.dtype)
        return F.linear(inp, w_hat)

    out = checkpoint(_fn, x, use_reentrant=False, preserve_rng_state=False)
    loss = out.float().pow(2).mean()
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    opt.step()
    synchronize(dev)
    return {
        "device": str(dev),
        "out_dtype": str(out.dtype),
        "w_grad_dtype": str(w.grad.dtype),
        "s_grad_dtype": str(s.grad.dtype),
        "loss": float(loss.item()),
        "passed": True,
    }
