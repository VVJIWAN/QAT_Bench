"""Unified single-experiment runner for EfficientQAT, LR-QAT, and BitDistiller."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from qat_bench.core.data import get_cache_dir, load_shard
from qat_bench.core.device import (
    QAT_BENCH_ROOT,
    ensure_hf_home,
    get_device,
    load_configs,
    model_slug,
    seed_everything,
    sync_and_settle_mps,
)
from qat_bench.core.eval import evaluate_ppl
from qat_bench.core.model_utils import load_backbone, verify_model_invariants
from qat_bench.core.monitor import PeakMemMonitor
from qat_bench.core.trainer import run_e2e_training
from qat_bench.methods import get_method


def _default_run_id(method: str, wbits: int, grid: str, track: str, seed: int) -> str:
    g_tag = grid.lower().replace("-asym", "").replace("-", "")
    t_tag = f"-{track}" if method == "bitdistiller" else ""
    s_tag = f"-s{seed}" if seed != 42 else ""
    return f"{method}-w{wbits}-{g_tag}{t_tag}{s_tag}"


def main() -> int:
    ensure_hf_home()

    parser = argparse.ArgumentParser(description="Run a single QAT experiment under unified controls")
    parser.add_argument("--method", required=True, choices=["efficientqat", "lr_qat", "bitdistiller"])
    parser.add_argument("--wbits", required=True, type=int, choices=[2, 3])
    parser.add_argument("--grid", required=True, type=str, help="INT3-Asym, INT3-Sym, NF3-Asym, INT2-Asym")
    parser.add_argument("--track", type=str, default="default", help="BitDistiller track: gen or raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--teacher-offload", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-c4-at-step", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_configs(args.method)
    backbone = args.backbone or cfg["backbone"]
    seed_everything(args.seed)
    dev = get_device(args.device)
    group_size = int(cfg["group_size"])
    seqlen = int(cfg["seqlen"])
    micro_bs = int(cfg["micro_batch_size"])
    grad_accum = int(cfg["grad_accum_steps"])
    chunk_sz = int(cfg.get("eval_chunk_size", 512))
    poll_s = float(cfg.get("monitor_poll_interval_s", 0.015))
    empty_cache_step = bool(cfg.get("mps_empty_cache_per_step", True))
    div_ppl = float(cfg.get("divergence_ppl_threshold", 10000.0))

    run_id = args.run_id or _default_run_id(args.method, args.wbits, args.grid, args.track, args.seed)
    cache_dir = get_cache_dir(backbone)
    wt_tokens = load_shard(cache_dir / "eval_wikitext2.pt")
    c4_tokens = load_shard(cache_dir / "eval_c4_val.pt")
    train_tokens = load_shard(cache_dir / "train.pt")
    val_tokens = load_shard(cache_dir / "val.pt")
    calib_tokens = load_shard(cache_dir / "calib.pt")

    method_impl = get_method(args.method)
    notes: list[str] = []
    wt_history: dict[str, float] = {}
    c4_history: dict[str, float] = {}
    preprocess_time_s = 0.0
    train_time_s = 0.0
    total_tokens = 0
    lr_desc = ""
    s1_mem_peak: float | None = None
    s2_mem_peak: float | None = None

    def _make_eval_cb(target_model):
        def _cb(step: int) -> dict[str, float]:
            wt_ppl = evaluate_ppl(target_model, wt_tokens, device=dev, chunk_size=chunk_sz)
            res: dict[str, float] = {"wt_ppl": wt_ppl}
            if args.eval_c4_at_step > 0 and step == args.eval_c4_at_step:
                res["c4_ppl"] = evaluate_ppl(target_model, c4_tokens, device=dev, chunk_size=chunk_sz)
            print(
                f"  [eval step={step:4d}] wt_ppl={wt_ppl:.4f}"
                + (f" c4_ppl={res['c4_ppl']:.4f}" if "c4_ppl" in res else ""),
                flush=True,
            )
            return res

        return _cb

    monitor = PeakMemMonitor(poll_interval_s=poll_s).start()

    if args.method == "efficientqat":
        model, _ = load_backbone(backbone, dtype=torch.bfloat16, device="cpu")
        model.to(dev)
        wt_step0 = method_impl.evaluate_step0(
            model,
            lambda: {"wt_ppl": evaluate_ppl(model, wt_tokens, device=dev, chunk_size=chunk_sz)},
            wbits=args.wbits,
            group_size=group_size,
        )["wt_ppl"]
        print(f"  [step=0] wt_ppl={wt_step0:.4f}", flush=True)
        sync_and_settle_mps(0.5, dev)
        model.to("cpu")

        s1_t0 = time.perf_counter()
        s1_res = method_impl.preprocess(
            model=model,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            wbits=args.wbits,
            group_size=group_size,
            cfg=cfg,
            device=dev,
            seed=args.seed,
            monitor=monitor,
        )
        preprocess_time_s = time.perf_counter() - s1_t0
        s1_snap = monitor.reset_stage_peaks()
        s1_mem_peak = s1_snap["peak_phys_gb"]
        notes.append(f"S1 peak_phys={s1_mem_peak:.2f} GiB; 이론 비트 패킹 시 -0.6~0.7 GiB")

        method_impl.prepare_model(model, cfg=cfg)
        model.to(dev)
        verify_model_invariants(model, group_size=group_size)

        monitor.pause()
        wt_s1 = evaluate_ppl(model, wt_tokens, device=dev, chunk_size=chunk_sz)
        wt_history["after_s1"] = round(wt_s1, 4)
        print(f"  [after_s1] wt_ppl={wt_s1:.4f} (s1_time={preprocess_time_s:.1f}s)", flush=True)
        sync_and_settle_mps(0.5, dev)
        monitor.resume()

        if args.preprocess_only:
            ckpt_dir = QAT_BENCH_ROOT / "artifacts" / "checkpoints" / f"{run_id}_s1"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_dir / "state_dict.pt")
            mem_res = monitor.stop()
            print(f"Saved S1 checkpoint to {ckpt_dir}; S1 WT PPL={wt_s1:.4f}")
            return 0

        s2_cfg = cfg["efficientqat"]["stage2"]
        s2_steps = args.max_steps or int(s2_cfg["max_steps"])
        s2_start = int(s2_cfg.get("train_start_idx", 2048))
        s2_tokens = train_tokens[s2_start:].contiguous()
        param_groups = method_impl.get_param_groups(model, wbits=args.wbits, cfg=cfg)
        loss_fn = method_impl.build_loss_fn()
        lr_desc = (
            f"S1 q=1e-4,w={cfg['efficientqat']['stage1']['weight_lr_w2' if args.wbits == 2 else 'weight_lr_w3']:.0e}; "
            f"S2 s={param_groups[0]['lr']:.0e}"
        )

        tr_res = run_e2e_training(
            model=model,
            train_tokens=s2_tokens,
            param_groups=param_groups,
            loss_fn=loss_fn,
            device=dev,
            seed=args.seed,
            max_steps=s2_steps,
            grad_accum_steps=grad_accum,
            micro_batch_size=micro_bs,
            max_grad_norm=float(s2_cfg["max_grad_norm"]),
            scheduler_type=str(s2_cfg["lr_scheduler"]),
            warmup_ratio=float(s2_cfg["warmup_ratio"]),
            eval_steps=tuple(int(x) for x in s2_cfg["eval_steps"] if int(x) <= s2_steps),
            eval_callback=_make_eval_cb(model),
            monitor=monitor,
            mps_empty_cache_per_step=empty_cache_step,
            divergence_ppl_threshold=div_ppl,
            log_interval=args.log_interval,
        )
        for st, d in tr_res["eval_history"].items():
            wt_history[str(st)] = round(d["wt_ppl"], 4)
            if "c4_ppl" in d:
                c4_history[str(st)] = round(d["c4_ppl"], 4)
        train_time_s = float(tr_res["train_time_s"])
        total_tokens = int(s1_res["s1_tokens"]) + int(tr_res["completed_steps"] * micro_bs * grad_accum * seqlen)
        mem_res = monitor.stop()
        s2_mem_peak = mem_res["peak_phys_gb"]
        mem_res["peak_phys_gb"] = round(max(s1_mem_peak or 0.0, s2_mem_peak), 4)

    elif args.method == "lr_qat":
        symmetric = "sym" in args.grid.lower() and "asym" not in args.grid.lower()
        t_prep = time.perf_counter()
        model, _ = load_backbone(backbone, dtype=torch.bfloat16, device="cpu")
        method_impl.prepare_model(
            model,
            wbits=args.wbits,
            group_size=group_size,
            symmetric=symmetric,
            cfg=cfg,
            device=dev,
            seed=args.seed,
        )
        verify_model_invariants(model, group_size=group_size)
        preprocess_time_s = time.perf_counter() - t_prep

        monitor.pause()
        wt_step0 = evaluate_ppl(model, wt_tokens, device=dev, chunk_size=chunk_sz)
        print(f"  [step=0] wt_ppl={wt_step0:.4f}", flush=True)
        sync_and_settle_mps(0.5, dev)
        monitor.resume()

        lq_cfg = cfg["lr_qat"]
        max_steps = args.max_steps or int(lq_cfg["max_steps"])
        param_groups = method_impl.get_param_groups(model, wbits=args.wbits, cfg=cfg)
        loss_fn = method_impl.build_loss_fn()
        lr_desc = f"ab={param_groups[0]['lr']:.0e},s={param_groups[1]['lr']:.0e}"

        tr_res = run_e2e_training(
            model=model,
            train_tokens=train_tokens,
            param_groups=param_groups,
            loss_fn=loss_fn,
            device=dev,
            seed=args.seed,
            max_steps=max_steps,
            grad_accum_steps=grad_accum,
            micro_batch_size=micro_bs,
            max_grad_norm=float(lq_cfg["max_grad_norm"]),
            betas=tuple(lq_cfg["betas"]),
            scheduler_type=str(lq_cfg["lr_scheduler"]),
            warmup_ratio=float(lq_cfg["warmup_ratio"]),
            eval_steps=tuple(int(x) for x in lq_cfg["eval_steps"] if int(x) <= max_steps),
            eval_callback=_make_eval_cb(model),
            monitor=monitor,
            mps_empty_cache_per_step=empty_cache_step,
            divergence_ppl_threshold=div_ppl,
            log_interval=args.log_interval,
        )
        for st, d in tr_res["eval_history"].items():
            wt_history[str(st)] = round(d["wt_ppl"], 4)
            if "c4_ppl" in d:
                c4_history[str(st)] = round(d["c4_ppl"], 4)
        train_time_s = float(tr_res["train_time_s"])
        total_tokens = int(tr_res["completed_steps"] * micro_bs * grad_accum * seqlen)
        mem_res = monitor.stop()

    elif args.method == "bitdistiller":
        if args.track not in ("gen", "raw"):
            raise ValueError("BitDistiller requires --track gen or --track raw")
        teacher_model, tokenizer = load_backbone(backbone, dtype=torch.bfloat16, device="cpu")
        prep = method_impl.preprocess(
            teacher_model=teacher_model,
            tokenizer=tokenizer,
            calib_tokens=calib_tokens,
            train_tokens=train_tokens,
            wbits=args.wbits,
            grid=args.grid,
            track=args.track,
            group_size=group_size,
            cfg=cfg,
            cache_dir=cache_dir,
            device=dev,
            teacher_offload=args.teacher_offload,
            seed=args.seed,
        )
        preprocess_time_s = float(prep["preprocess_time_s"])
        if prep.get("unique_4gram_ratio") is not None:
            notes.append(f"gen_4gram={prep['unique_4gram_ratio']:.3f}")
        notes.append(f"gamma={prep['gamma']:.4f}")
        if args.teacher_offload:
            notes.append("teacher_offload=cpu")

        if args.preprocess_only:
            mem_res = monitor.stop()
            print(json.dumps({k: v for k, v in prep.items() if k not in ("clip_results", "train_tokens")}, indent=2))
            return 0

        student_model, _ = load_backbone(backbone, dtype=torch.bfloat16, device="cpu")
        method_impl.prepare_model(
            student_model,
            wbits=args.wbits,
            grid=args.grid,
            group_size=group_size,
            clip_results=prep["clip_results"],
            cfg=cfg,
            device=dev,
        )
        verify_model_invariants(student_model, group_size=group_size)

        monitor.pause()
        wt_step0 = evaluate_ppl(student_model, wt_tokens, device=dev, chunk_size=chunk_sz)
        print(f"  [step=0] wt_ppl={wt_step0:.4f} (gamma={prep['gamma']:.4f})", flush=True)
        sync_and_settle_mps(0.5, dev)
        monitor.resume()

        t_cfg = cfg["bitdistiller"]["train"]
        max_steps = args.max_steps or int(t_cfg["max_steps"])
        param_groups = method_impl.get_param_groups(student_model, cfg=cfg)
        loss_fn = method_impl.build_loss_fn(
            teacher_model=teacher_model,
            gamma=float(prep["gamma"]),
            device=dev,
            teacher_offload=args.teacher_offload,
        )
        lr_desc = f"lr={param_groups[0]['lr']:.0e}"

        model = student_model
        tr_res = run_e2e_training(
            model=student_model,
            train_tokens=prep["train_tokens"],
            param_groups=param_groups,
            loss_fn=loss_fn,
            device=dev,
            seed=args.seed,
            max_steps=max_steps,
            grad_accum_steps=grad_accum,
            micro_batch_size=micro_bs,
            max_grad_norm=float(t_cfg["max_grad_norm"]),
            scheduler_type=str(t_cfg["lr_scheduler"]),
            warmup_ratio=0.0,
            eval_steps=tuple(int(x) for x in t_cfg["eval_steps"] if int(x) <= max_steps),
            eval_callback=_make_eval_cb(student_model),
            monitor=monitor,
            mps_empty_cache_per_step=empty_cache_step,
            divergence_ppl_threshold=div_ppl,
            log_interval=args.log_interval,
        )
        for st, d in tr_res["eval_history"].items():
            wt_history[str(st)] = round(d["wt_ppl"], 4)
            if "c4_ppl" in d:
                c4_history[str(st)] = round(d["c4_ppl"], 4)
        train_time_s = float(tr_res["train_time_s"])
        total_tokens = int(tr_res["completed_steps"] * micro_bs * grad_accum * seqlen)
        mem_res = monitor.stop()

    # Final evaluation on WikiText-2 and C4 val
    wt_final = evaluate_ppl(model, wt_tokens, device=dev, chunk_size=chunk_sz)
    c4_final = evaluate_ppl(model, c4_tokens, device=dev, chunk_size=chunk_sz)

    if args.save_checkpoint:
        ckpt_dir = QAT_BENCH_ROOT / "artifacts" / "checkpoints" / run_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "state_dict.pt")

    if tr_res["diverged"]:
        notes.append(f"발산({tr_res['divergence_reason']})")

    result_payload: dict[str, Any] = {
        "run_id": run_id,
        "backbone": backbone,
        "method": args.method,
        "wbits": args.wbits,
        "grid": args.grid,
        "track": args.track,
        "seed": args.seed,
        "lr_config": lr_desc,
        "total_tokens": total_tokens,
        "peak_phys_gb": mem_res["peak_phys_gb"],
        "lifetime_max_phys_gb": mem_res["lifetime_max_phys_gb"],
        "s1_peak_phys_gb": s1_mem_peak,
        "s2_peak_phys_gb": s2_mem_peak,
        "peak_mps_cur_gb": mem_res["peak_mps_cur_gb"],
        "peak_mps_drv_gb": mem_res["peak_mps_drv_gb"],
        "delta_swap_gb": mem_res["delta_swap_gb"],
        "preprocess_time_s": round(preprocess_time_s, 2),
        "train_time_s": round(train_time_s, 2),
        "total_time_s": round(preprocess_time_s + train_time_s, 2),
        "step_time_ms_avg": tr_res["step_time_ms_avg"],
        "step_time_ms_std": tr_res["step_time_ms_std"],
        "wt_ppl_step0": round(wt_step0, 4),
        "wt_ppl_history": wt_history,
        "c4_ppl_history": c4_history,
        "wt_ppl_final": round(wt_final, 4),
        "c4_ppl_final": round(c4_final, 4),
        "diverged": tr_res["diverged"],
        "notes": "; ".join(notes),
    }

    out_dir = QAT_BENCH_ROOT / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Completed {run_id} ===")
    print(json.dumps(result_payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
