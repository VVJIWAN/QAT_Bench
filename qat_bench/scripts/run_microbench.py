"""Step 1: 50-step microbenchmark comparing checkpointing regimes and MPS empty_cache overhead."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from qat_bench.core.data import get_cache_dir, load_shard
from qat_bench.core.device import (
    QAT_BENCH_ROOT,
    ensure_hf_home,
    get_device,
    load_configs,
    model_slug,
    sync_and_settle_mps,
)
from qat_bench.core.model_utils import load_backbone
from qat_bench.core.monitor import PeakMemMonitor
from qat_bench.core.trainer import run_e2e_training
from qat_bench.methods import get_method


def _bench_one(
    backbone: str,
    train_tokens: torch.Tensor,
    cfg: dict,
    device: torch.device,
    linear_ckpt: bool,
    block_ckpt: bool,
    empty_cache_per_step: bool,
    steps: int,
) -> dict:
    model, _ = load_backbone(backbone, dtype=torch.bfloat16, device="cpu")
    cfg_run = json.loads(json.dumps(cfg))
    cfg_run["lr_qat"]["linear_checkpointing"] = linear_ckpt
    method = get_method("lr_qat")
    method.prepare_model(
        model,
        wbits=3,
        group_size=int(cfg["group_size"]),
        symmetric=True,
        cfg=cfg_run,
        device=device,
        seed=int(cfg["seed"]),
    )
    if block_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()

    param_groups = method.get_param_groups(model, wbits=3, cfg=cfg_run)
    loss_fn = method.build_loss_fn()

    monitor = PeakMemMonitor(poll_interval_s=float(cfg.get("monitor_poll_interval_s", 0.015))).start()
    tr_res = run_e2e_training(
        model=model,
        train_tokens=train_tokens,
        param_groups=param_groups,
        loss_fn=loss_fn,
        device=device,
        seed=int(cfg["seed"]),
        max_steps=steps,
        grad_accum_steps=int(cfg["grad_accum_steps"]),
        micro_batch_size=int(cfg["micro_batch_size"]),
        max_grad_norm=float(cfg_run["lr_qat"]["max_grad_norm"]),
        betas=tuple(cfg_run["lr_qat"]["betas"]),
        scheduler_type="linear",
        warmup_ratio=0.1,
        mps_empty_cache_per_step=empty_cache_per_step,
        log_interval=10,
    )
    mem_res = monitor.stop()
    del model
    sync_and_settle_mps(0.5, device)
    return {
        "linear_ckpt": linear_ckpt,
        "block_ckpt": block_ckpt,
        "empty_cache_per_step": empty_cache_per_step,
        "train_time_s": tr_res["train_time_s"],
        "step_time_ms_avg": tr_res["step_time_ms_avg"],
        "step_time_ms_std": tr_res["step_time_ms_std"],
        **mem_res,
    }


def main() -> int:
    ensure_hf_home()
    cfg = load_configs("lr_qat")

    parser = argparse.ArgumentParser(description="50-step checkpointing & empty_cache microbenchmark")
    parser.add_argument("--backbone", type=str, default=cfg["backbone"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    dev = get_device(args.device)
    cache_dir = get_cache_dir(args.backbone)
    train_tokens = load_shard(cache_dir / "train.pt")

    cases = [
        ("linear_only_empty_on", True, False, True),
        ("linear_only_empty_off", True, False, False),
        ("block_only_empty_on", False, True, True),
    ]
    results = []
    for label, l_ckpt, b_ckpt, ec in cases:
        print(f"\n=== Running microbench: {label} ({args.steps} steps) ===")
        res = _bench_one(
            backbone=args.backbone,
            train_tokens=train_tokens,
            cfg=cfg,
            device=dev,
            linear_ckpt=l_ckpt,
            block_ckpt=b_ckpt,
            empty_cache_per_step=ec,
            steps=args.steps,
        )
        res["label"] = label
        results.append(res)
        print(json.dumps(res, indent=2))

    out_path = QAT_BENCH_ROOT / "artifacts" / "results" / f"microbench_{model_slug(args.backbone)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved microbench results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
