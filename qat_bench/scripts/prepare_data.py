"""Step 0: Generate OOD training/eval shards and measure Exp-0 BF16 baseline PPL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from qat_bench.core.data import (
    get_cache_dir,
    load_shard,
    prepare_eval_shards,
    prepare_training_shards,
)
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
from qat_bench.core.model_utils import load_backbone


def main() -> int:
    ensure_hf_home()
    cfg = load_configs()

    parser = argparse.ArgumentParser(description="Prepare SlimPajama/WikiText-2/C4 shards & Exp-0 BF16 PPL")
    parser.add_argument("--backbone", type=str, default=cfg["backbone"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-eval-baseline", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    seed_everything(int(cfg["seed"]))
    dev = get_device(args.device)
    cache_dir = get_cache_dir(args.backbone)

    print(f"Preparing data shards for backbone={args.backbone} -> {cache_dir}")
    model, tokenizer = load_backbone(args.backbone, dtype=torch.bfloat16, device="cpu")

    t0 = time.perf_counter()
    train_paths = prepare_training_shards(tokenizer, cache_dir, cfg, overwrite=args.overwrite)
    eval_paths = prepare_eval_shards(tokenizer, cache_dir, cfg, overwrite=args.overwrite)
    prep_s = time.perf_counter() - t0
    print(f"Shards ready in {prep_s:.2f}s:")
    for k, p in {**train_paths, **eval_paths}.items():
        t = load_shard(p)
        print(f"  {k:12s}: {p} shape={tuple(t.shape)} dtype={t.dtype}")

    if not args.skip_eval_baseline:
        print(f"\nMeasuring Exp-0 BF16 baseline PPL on {dev}...")
        model.to(dev)
        wt_tokens = load_shard(eval_paths["wikitext2"])
        c4_tokens = load_shard(eval_paths["c4_val"])
        chunk_sz = int(cfg.get("eval_chunk_size", 512))
        wt_ppl = evaluate_ppl(model, wt_tokens, device=dev, chunk_size=chunk_sz)
        c4_ppl = evaluate_ppl(model, c4_tokens, device=dev, chunk_size=chunk_sz)
        sync_and_settle_mps(0.5, dev)

        out_dir = QAT_BENCH_ROOT / "artifacts" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"exp0_{model_slug(args.backbone)}.json"
        payload = {
            "run_id": "Exp-0",
            "backbone": args.backbone,
            "method": "bf16_baseline",
            "wbits": 16,
            "grid": "BF16",
            "track": "-",
            "seed": int(cfg["seed"]),
            "lr_config": "-",
            "total_tokens": 0,
            "peak_phys_gb": 0.0,
            "peak_mps_cur_gb": 0.0,
            "peak_mps_drv_gb": 0.0,
            "delta_swap_gb": 0.0,
            "preprocess_time_s": round(prep_s, 3),
            "train_time_s": 0.0,
            "total_time_s": round(prep_s, 3),
            "step_time_ms_avg": 0.0,
            "step_time_ms_std": 0.0,
            "wt_ppl_step0": round(wt_ppl, 4),
            "wt_ppl_history": {},
            "wt_ppl_final": round(wt_ppl, 4),
            "c4_ppl_final": round(c4_ppl, 4),
            "diverged": False,
            "notes": "Original BF16 backbone baseline",
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Exp-0 WikiText-2 PPL = {wt_ppl:.4f} | C4 val PPL = {c4_ppl:.4f} -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
