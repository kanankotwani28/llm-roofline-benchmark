"""Asynchronous NVML telemetry sampler.

Samples are stamped with ``time.time()`` (wall clock) so they can be aligned with the benchmark
start/end stamps in the same clock.  If NVML or a GPU is missing, ``available`` is False and the
sampler is a no-op: runs are then marked ``telemetry_missing`` instead of being assumed healthy.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

# NVML clocks-event-reason bitmask (nvml.h: nvmlClocksEventReason*)
REASON_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting",
}


def decode_reasons(mask: int) -> list[str]:
    return [name for bit, name in REASON_BITS.items() if mask & bit]


@dataclass
class Sample:
    t: float
    sm_clock_mhz: float | None
    mem_clock_mhz: float | None
    temperature_c: float | None
    power_w: float | None
    gpu_util_pct: float | None
    mem_util_pct: float | None
    pstate: int | None
    throttle_mask: int | None
    foreign_procs: int | None   # other processes with compute contexts on this GPU


class TelemetrySampler:
    def __init__(self, interval_s: float = 0.2, index: int = 0) -> None:
        self.interval_s, self.index = interval_s, index
        self.samples: list[Sample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nv = None
        self._handle = None
        self.available = False
        self.error: str | None = None
        try:
            import pynvml as nv

            nv.nvmlInit()
            self._handle = nv.nvmlDeviceGetHandleByIndex(index)
            self._nv, self.available = nv, True
        except Exception as exc:  # no driver / no gpu / no module
            self.error = repr(exc)

    def _read(self) -> Sample:
        nv, h = self._nv, self._handle

        def tryf(fn, *a):
            try:
                return fn(*a)
            except Exception:
                return None

        util = tryf(nv.nvmlDeviceGetUtilizationRates, h)
        pw = tryf(nv.nvmlDeviceGetPowerUsage, h)
        procs = tryf(nv.nvmlDeviceGetComputeRunningProcesses, h)
        reasons = tryf(getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or
                       getattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons", lambda _h: None), h)
        return Sample(time.time(), tryf(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
                      tryf(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
                      tryf(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
                      None if pw is None else pw / 1000.0, util.gpu if util else None,
                      util.memory if util else None, tryf(nv.nvmlDeviceGetPerformanceState, h), reasons,
                      None if procs is None else sum(1 for p in procs if p.pid != os.getpid()))

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._read())
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self.available and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "TelemetrySampler":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def window(self, t0: float, t1: float) -> list[Sample]:
        return [s for s in self.samples if t0 <= s.t <= t1]

    def save_jsonl(self, path: str) -> None:
        import json

        with open(path, "w") as f:
            for s in self.samples:
                f.write(json.dumps(asdict(s)) + "\n")


def summarize(samples: list[Sample]) -> dict[str, float | int | None]:
    """Window statistics stored in every result record."""
    def col(name: str) -> np.ndarray:
        return np.array([getattr(s, name) for s in samples if getattr(s, name) is not None], dtype=float)

    out: dict[str, float | int | None] = {"n_samples": len(samples)}
    for name, key in [("sm_clock_mhz", "sm_clock"), ("mem_clock_mhz", "mem_clock"),
                      ("temperature_c", "temp"), ("power_w", "power"), ("gpu_util_pct", "util")]:
        c = col(name)
        out[f"{key}_mean"] = float(c.mean()) if c.size else None
        out[f"{key}_min"] = float(c.min()) if c.size else None
        out[f"{key}_max"] = float(c.max()) if c.size else None
    masks = [s.throttle_mask for s in samples if s.throttle_mask is not None]
    out["throttle_mask_union"] = int(np.bitwise_or.reduce(masks)) if masks else None
    fp = [s.foreign_procs for s in samples if s.foreign_procs is not None]
    out["foreign_procs_max"] = max(fp) if fp else None
    return out
