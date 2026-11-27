"""Unified memory instrumentation (macOS proc_pid_rusage phys_footprint, MPS, swap) & stopwatch."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import threading
import time
from typing import Any

import psutil
import torch

GIB = float(1024 ** 3)
RUSAGE_INFO_V4 = 4


class RUsageInfoV4(ctypes.Structure):
    """Exact mirror of Darwin struct rusage_info_v4 from <sys/resource.h>."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib") if platform.system() == "Darwin" else None


def get_rusage_v4() -> dict[str, float]:
    """Query macOS proc_pid_rusage(V4) for phys_footprint, lifetime_max, and RSS in GiB."""
    if _LIBSYSTEM is not None:
        info = RUsageInfoV4()
        ret = _LIBSYSTEM.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V4, ctypes.byref(info))
        if ret == 0:
            return {
                "phys_footprint_gb": info.ri_phys_footprint / GIB,
                "lifetime_max_phys_gb": info.ri_lifetime_max_phys_footprint / GIB,
                "rss_gb": info.ri_resident_size / GIB,
            }
    rss = psutil.Process(os.getpid()).memory_info().rss / GIB
    return {
        "phys_footprint_gb": rss,
        "lifetime_max_phys_gb": rss,
        "rss_gb": rss,
    }


def get_swap_used_gb() -> float:
    """Return macOS swap used in GiB via sysctl -n vm.swapusage (0.0 on non-Darwin)."""
    if platform.system() != "Darwin":
        return 0.0
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "M":
            return (val * (1024 ** 2)) / GIB
        if unit == "G":
            return val
        if unit == "T":
            return val * 1024.0
    except Exception:
        return 0.0
    return 0.0


def get_mps_mem_gb() -> tuple[float, float]:
    """Return (current_allocated_memory, driver_allocated_memory) in GiB."""
    if not (torch.backends.mps.is_available() and hasattr(torch, "mps")):
        return 0.0, 0.0
    cur = torch.mps.current_allocated_memory() / GIB
    drv = torch.mps.driver_allocated_memory() / GIB
    return cur, drv


class PeakMemMonitor:
    """Background thread polling process phys_footprint and MPS memory."""

    def __init__(self, poll_interval_s: float = 0.015) -> None:
        self.poll_interval_s = poll_interval_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False
        self._thread: threading.Thread | None = None

        self._swap_start_gb = 0.0
        self.peak_phys_gb = 0.0
        self.peak_mps_cur_gb = 0.0
        self.peak_mps_drv_gb = 0.0
        self.latest_phys_gb = 0.0
        self.lifetime_max_phys_gb = 0.0
        self.samples = 0

    def _poll_once(self) -> None:
        usage = get_rusage_v4()
        mps_cur, mps_drv = get_mps_mem_gb()
        with self._lock:
            self.latest_phys_gb = usage["phys_footprint_gb"]
            self.lifetime_max_phys_gb = max(
                self.lifetime_max_phys_gb, usage["lifetime_max_phys_gb"]
            )
            if not self._paused:
                self.peak_phys_gb = max(self.peak_phys_gb, usage["phys_footprint_gb"])
                self.peak_mps_cur_gb = max(self.peak_mps_cur_gb, mps_cur)
                self.peak_mps_drv_gb = max(self.peak_mps_drv_gb, mps_drv)
                self.samples += 1

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            self._poll_once()

    def start(self) -> "PeakMemMonitor":
        self._stop_event.clear()
        self._paused = False
        self._swap_start_gb = get_swap_used_gb()
        self.reset_stage_peaks()
        self._poll_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False
        self._poll_once()

    def sample_now(self) -> None:
        """Synchronously capture current memory usage (e.g., right after backward)."""
        self._poll_once()

    def reset_stage_peaks(self) -> dict[str, float]:
        """Snapshot current stage peaks and reset active polling peaks for the next stage."""
        with self._lock:
            prev = {
                "peak_phys_gb": self.peak_phys_gb,
                "peak_mps_cur_gb": self.peak_mps_cur_gb,
                "peak_mps_drv_gb": self.peak_mps_drv_gb,
                "samples": self.samples,
            }
            self.peak_phys_gb = 0.0
            self.peak_mps_cur_gb = 0.0
            self.peak_mps_drv_gb = 0.0
            self.samples = 0
        self._poll_once()
        return prev

    def snapshot(self) -> dict[str, Any]:
        """Return current peak statistics without stopping."""
        self._poll_once()
        swap_now = get_swap_used_gb()
        with self._lock:
            return {
                "peak_phys_gb": round(self.peak_phys_gb, 4),
                "lifetime_max_phys_gb": round(self.lifetime_max_phys_gb, 4),
                "peak_mps_cur_gb": round(self.peak_mps_cur_gb, 4),
                "peak_mps_drv_gb": round(self.peak_mps_drv_gb, 4),
                "delta_swap_gb": round(max(0.0, swap_now - self._swap_start_gb), 4),
                "samples": self.samples,
            }

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.snapshot()


class Stopwatch:
    """High-resolution wall-clock stopwatch supporting pause/resume."""

    def __init__(self) -> None:
        self._accumulated = 0.0
        self._start_t: float | None = None

    def start(self) -> "Stopwatch":
        self._accumulated = 0.0
        self._start_t = time.perf_counter()
        return self

    def pause(self) -> float:
        if self._start_t is not None:
            self._accumulated += time.perf_counter() - self._start_t
            self._start_t = None
        return self._accumulated

    def resume(self) -> None:
        if self._start_t is None:
            self._start_t = time.perf_counter()

    def elapsed(self) -> float:
        if self._start_t is not None:
            return self._accumulated + (time.perf_counter() - self._start_t)
        return self._accumulated
