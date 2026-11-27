"""Standalone CUDA entrypoint wrapping qat_bench.scripts.run_exp without modifying existing files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

import qat_bench.core.monitor as monitor_mod
from qat_bench.core.device import QAT_BENCH_ROOT

GIB = float(1024 ** 3)
_PATCHED = False
_CUDA_RUN_PEAKS: dict[str, float] = {"alloc_gb": 0.0, "reserved_gb": 0.0}


def get_cuda_mem_gb() -> tuple[float, float]:
    """Return (current_allocated_vram_gb, current_reserved_vram_gb) on active CUDA device."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    cur = torch.cuda.memory_allocated() / GIB
    res = torch.cuda.memory_reserved() / GIB
    return cur, res


def install_cuda_monitor_patch() -> bool:
    """Idempotently patch qat_bench.core.monitor at runtime for accurate CUDA VRAM peak tracking."""
    global _PATCHED
    if _PATCHED:
        return False

    orig_start = monitor_mod.PeakMemMonitor.start
    orig_reset_stage = monitor_mod.PeakMemMonitor.reset_stage_peaks
    orig_snapshot = monitor_mod.PeakMemMonitor.snapshot

    monitor_mod.get_mps_mem_gb = get_cuda_mem_gb  # type: ignore[assignment]

    def _cuda_start(self: monitor_mod.PeakMemMonitor) -> monitor_mod.PeakMemMonitor:
        mon = orig_start(self)
        # orig_start invokes reset_stage_peaks(), which resets CUDA peak stats; zero run peaks afterward
        _CUDA_RUN_PEAKS["alloc_gb"] = 0.0
        _CUDA_RUN_PEAKS["reserved_gb"] = 0.0
        return mon

    def _cuda_reset_stage_peaks(self: monitor_mod.PeakMemMonitor) -> dict[str, float]:
        hw_alloc = 0.0
        hw_res = 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            hw_alloc = torch.cuda.max_memory_allocated() / GIB
            hw_res = torch.cuda.max_memory_reserved() / GIB
            _CUDA_RUN_PEAKS["alloc_gb"] = max(_CUDA_RUN_PEAKS["alloc_gb"], hw_alloc)
            _CUDA_RUN_PEAKS["reserved_gb"] = max(_CUDA_RUN_PEAKS["reserved_gb"], hw_res)
        prev = orig_reset_stage(self)
        prev["peak_mps_cur_gb"] = max(float(prev.get("peak_mps_cur_gb", 0.0)), hw_alloc)
        prev["peak_mps_drv_gb"] = max(float(prev.get("peak_mps_drv_gb", 0.0)), hw_res)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return prev

    def _cuda_snapshot(self: monitor_mod.PeakMemMonitor) -> dict[str, Any]:
        snap = orig_snapshot(self)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            hw_alloc = torch.cuda.max_memory_allocated() / GIB
            hw_res = torch.cuda.max_memory_reserved() / GIB
            _CUDA_RUN_PEAKS["alloc_gb"] = max(_CUDA_RUN_PEAKS["alloc_gb"], hw_alloc)
            _CUDA_RUN_PEAKS["reserved_gb"] = max(_CUDA_RUN_PEAKS["reserved_gb"], hw_res)
            snap["peak_mps_cur_gb"] = round(max(float(snap.get("peak_mps_cur_gb", 0.0)), hw_alloc), 4)
            snap["peak_mps_drv_gb"] = round(max(float(snap.get("peak_mps_drv_gb", 0.0)), hw_res), 4)
        return snap

    monitor_mod.PeakMemMonitor.start = _cuda_start  # type: ignore[method-assign]
    monitor_mod.PeakMemMonitor.reset_stage_peaks = _cuda_reset_stage_peaks  # type: ignore[method-assign]
    monitor_mod.PeakMemMonitor.snapshot = _cuda_snapshot  # type: ignore[method-assign]
    _PATCHED = True
    return True


def enrich_cuda_result_json(
    json_path: Path,
    gpu_name: str,
    peak_vram_alloc_gb: float | None = None,
    peak_vram_reserved_gb: float | None = None,
) -> dict[str, Any]:
    """Add explicit CUDA VRAM fields and GPU metadata to a completed run_exp result JSON."""
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    alloc_gb = (
        float(peak_vram_alloc_gb)
        if peak_vram_alloc_gb is not None
        else max(float(payload.get("peak_mps_cur_gb", 0.0)), float(_CUDA_RUN_PEAKS["alloc_gb"]))
    )
    res_gb = (
        float(peak_vram_reserved_gb)
        if peak_vram_reserved_gb is not None
        else max(float(payload.get("peak_mps_drv_gb", 0.0)), float(_CUDA_RUN_PEAKS["reserved_gb"]))
    )

    payload["device_backend"] = "cuda"
    payload["gpu_name"] = gpu_name
    payload["peak_host_ram_gb"] = payload.get("peak_phys_gb", 0.0)
    payload["peak_vram_alloc_gb"] = round(alloc_gb, 4)
    payload["peak_vram_reserved_gb"] = round(res_gb, 4)
    payload["peak_mps_cur_gb"] = round(alloc_gb, 4)
    payload["peak_mps_drv_gb"] = round(res_gb, 4)

    vram_note = f"CUDA({gpu_name}) VRAM alloc={alloc_gb:.2f} GiB / reserved={res_gb:.2f} GiB"
    old_notes = str(payload.get("notes", "")).strip()
    if vram_note not in old_notes:
        payload["notes"] = f"{old_notes}; {vram_note}" if old_notes else vram_note

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _resolve_run_id(argv: list[str], default_run_id_fn) -> str | None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--method", type=str, default=None)
    p.add_argument("--wbits", type=int, default=None)
    p.add_argument("--grid", type=str, default=None)
    p.add_argument("--track", type=str, default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--preprocess-only", action="store_true")
    ns, _ = p.parse_known_args(argv)
    if ns.preprocess_only:
        return None
    if ns.run_id:
        return str(ns.run_id)
    if ns.method and ns.wbits and ns.grid:
        return str(default_run_id_fn(ns.method, ns.wbits, ns.grid, ns.track, ns.seed))
    return None


def main() -> int:
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available. Check NVIDIA driver and PyTorch CUDA installation.", file=sys.stderr)
        return 1

    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    cap = f"sm_{props.major}{props.minor}"
    total_vram_gb = props.total_memory / GIB
    print(f"[CUDA] Device 0: {gpu_name} ({cap}, {total_vram_gb:.2f} GiB VRAM)", flush=True)

    if "--device" not in sys.argv:
        sys.argv.extend(["--device", "cuda"])

    install_cuda_monitor_patch()
    from qat_bench.scripts import run_exp

    rc = int(run_exp.main())
    if rc == 0:
        run_id = _resolve_run_id(sys.argv[1:], run_exp._default_run_id)
        if run_id:
            out_path = QAT_BENCH_ROOT / "artifacts" / "results" / f"{run_id}.json"
            if out_path.exists():
                enriched = enrich_cuda_result_json(out_path, gpu_name=gpu_name)
                print(
                    f"[CUDA] Enriched {out_path} -> VRAM alloc={enriched['peak_vram_alloc_gb']:.2f} GiB, "
                    f"reserved={enriched['peak_vram_reserved_gb']:.2f} GiB",
                    flush=True,
                )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
