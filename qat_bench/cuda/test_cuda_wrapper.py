"""Unit tests for the additive CUDA monitor wrapper & JSON enrichment (runs without GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import qat_bench.core.monitor as monitor_mod
from qat_bench.cuda import run_exp_cuda


def test_cuda_monitor_patch_and_json_enrichment(monkeypatch, tmp_path: Path) -> None:
    orig_patched = run_exp_cuda._PATCHED
    orig_start = monitor_mod.PeakMemMonitor.start
    orig_reset = monitor_mod.PeakMemMonitor.reset_stage_peaks
    orig_snap = monitor_mod.PeakMemMonitor.snapshot
    orig_get_mps = monitor_mod.get_mps_mem_gb

    state = {"cur": 2.0, "res": 3.0, "max_cur": 5.5, "max_res": 7.25, "resets": 0}
    gib = float(1024 ** 3)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: int(state["cur"] * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: int(state["res"] * gib))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: int(state["max_cur"] * gib))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: int(state["max_res"] * gib))

    def _reset_peaks() -> None:
        state["resets"] += 1

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _reset_peaks)
    monkeypatch.setattr(run_exp_cuda, "_PATCHED", False)

    try:
        assert run_exp_cuda.install_cuda_monitor_patch() is True
        # Idempotency: second call must be a no-op
        assert run_exp_cuda.install_cuda_monitor_patch() is False

        mon = monitor_mod.PeakMemMonitor(poll_interval_s=0.05).start()
        assert state["resets"] == 1

        s1 = mon.reset_stage_peaks()
        assert s1["peak_mps_cur_gb"] >= 5.5
        assert s1["peak_mps_drv_gb"] >= 7.25
        assert state["resets"] == 2

        state["max_cur"] = 3.2
        state["max_res"] = 4.5
        mem = mon.stop()
        assert mem["peak_mps_cur_gb"] >= 3.2
        assert mem["peak_mps_drv_gb"] >= 4.5
        # Overall run peak retains Stage 1 peak (5.5 / 7.25)
        assert run_exp_cuda._CUDA_RUN_PEAKS["alloc_gb"] >= 5.5
        assert run_exp_cuda._CUDA_RUN_PEAKS["reserved_gb"] >= 7.25

        sample_json = tmp_path / "Exp-1w3.json"
        sample_json.write_text(
            json.dumps(
                {
                    "run_id": "Exp-1w3",
                    "peak_phys_gb": 11.2,
                    "peak_mps_cur_gb": 3.2,
                    "peak_mps_drv_gb": 4.5,
                    "notes": "S1 peak_phys=11.20 GiB",
                }
            ),
            encoding="utf-8",
        )
        enriched = run_exp_cuda.enrich_cuda_result_json(sample_json, gpu_name="NVIDIA GeForce RTX 5090")
        assert enriched["device_backend"] == "cuda"
        assert enriched["gpu_name"] == "NVIDIA GeForce RTX 5090"
        assert enriched["peak_host_ram_gb"] == 11.2
        assert enriched["peak_vram_alloc_gb"] == 5.5
        assert enriched["peak_vram_reserved_gb"] == 7.25
        assert "VRAM alloc=5.50 GiB" in enriched["notes"]
    finally:
        monitor_mod.PeakMemMonitor.start = orig_start  # type: ignore[method-assign]
        monitor_mod.PeakMemMonitor.reset_stage_peaks = orig_reset  # type: ignore[method-assign]
        monitor_mod.PeakMemMonitor.snapshot = orig_snap  # type: ignore[method-assign]
        monitor_mod.get_mps_mem_gb = orig_get_mps  # type: ignore[assignment]
        run_exp_cuda._PATCHED = orig_patched
