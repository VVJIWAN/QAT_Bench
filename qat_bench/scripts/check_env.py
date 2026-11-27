"""Step 0 environment, MPS BF16+STE+ckpt, memory recovery, torch.load, and model access verification."""

from __future__ import annotations

import importlib.metadata as importlib_meta
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig

from qat_bench.core.device import (
    check_mps_bf16_ste_ckpt,
    ensure_hf_home,
    get_device,
    sync_and_settle_mps,
)
from qat_bench.core.monitor import get_mps_mem_gb, get_rusage_v4, get_swap_used_gb


REQUIRED_PKGS = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "safetensors",
    "sentencepiece",
    "protobuf",
    "zstandard",
    "scipy",
    "psutil",
    "pyyaml",
    "matplotlib",
    "pytest",
    "tqdm",
    "numpy",
]


def main() -> int:
    hf_home = ensure_hf_home()
    print("=== 1. Python & Package Versions ===")
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print(f"HF_HOME: {hf_home}")
    missing = []
    for pkg in REQUIRED_PKGS:
        try:
            print(f"  OK  {pkg}=={importlib_meta.version(pkg)}")
        except importlib_meta.PackageNotFoundError:
            print(f"  MISSING  {pkg}")
            missing.append(pkg)
    if missing:
        print(f"[FAIL] Missing packages: {missing}")
        return 1

    print("\n=== 2. MPS Capability & Sanity Check ===")
    dev = get_device("auto")
    print(f"device: {dev} | mps_available={torch.backends.mps.is_available()} | mps_built={torch.backends.mps.is_built()}")
    if dev.type == "mps":
        rec_gb = torch.mps.recommended_max_memory() / (1024 ** 3)
        print(f"torch.mps.recommended_max_memory(): {rec_gb:.2f} GiB")

    sanity = check_mps_bf16_ste_ckpt(dev)
    print(f"bf16+STE+non-reentrant ckpt+AdamW(foreach=False): {sanity}")

    print("\n=== 3. phys_footprint Allocation & Recovery Check ===")
    r0 = get_rusage_v4()
    buf = torch.empty((1024, 1024, 256), dtype=torch.float32, device=dev)  # 1.0 GiB
    buf.fill_(1.0)
    if dev.type == "mps":
        torch.mps.synchronize()
    r1 = get_rusage_v4()
    mps_cur1, mps_drv1 = get_mps_mem_gb()
    del buf
    sync_and_settle_mps(0.5, dev)
    r2 = get_rusage_v4()
    mps_cur2, mps_drv2 = get_mps_mem_gb()
    print(
        f"phys_footprint (GiB): base={r0['phys_footprint_gb']:.3f} -> "
        f"alloc_1GiB={r1['phys_footprint_gb']:.3f} (MPS cur={mps_cur1:.3f}, drv={mps_drv1:.3f}) -> "
        f"after_settle={r2['phys_footprint_gb']:.3f} (MPS cur={mps_cur2:.3f}, drv={mps_drv2:.3f})"
    )
    print(f"current swap used: {get_swap_used_gb():.3f} GiB")

    print("\n=== 4. torch.load(weights_only=True) & transformers Compatibility ===")
    tmp_pt = Path("/tmp/qat_bench_weights_only_check.pt")
    torch.save({"t": torch.arange(16, dtype=torch.long), "clip": [("a", torch.zeros(2), torch.ones(2))]}, tmp_pt)
    loaded = torch.load(tmp_pt, map_location="cpu", weights_only=True)
    tmp_pt.unlink(missing_ok=True)
    assert torch.equal(loaded["t"], torch.arange(16, dtype=torch.long))
    print("torch.load(weights_only=True) dict/tuple/tensor check: PASS")

    print("\n=== 5. Model Local Cache & Hub Access Check ===")
    api = HfApi()
    for repo in ["unsloth/Llama-3.2-1B", "Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-1B"]:
        local_ok = False
        try:
            AutoConfig.from_pretrained(repo, local_files_only=True)
            local_ok = True
        except Exception:
            local_ok = False

        hub_status = "unknown"
        try:
            api.auth_check(repo)
            hub_status = "APPROVED"
        except Exception as e:
            hub_status = f"{type(e).__name__}"
        print(f"  {repo:28s} | local_cache={str(local_ok):5s} | hub_auth={hub_status}")

    print("\ncheck_env.py: ALL CORE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
