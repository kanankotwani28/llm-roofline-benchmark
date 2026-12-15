"""CUDA microbenchmarks for *effective* ceilings. Require a CUDA device (raise otherwise).

All timing uses CUDA events with explicit synchronisation. Byte counts include both reads and
writes: a device-to-device copy of N bytes moves 2N bytes over the memory interface.
"""

from __future__ import annotations

import statistics
import time

from .discovery import HardwareProfile, discover


def _require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for hardware calibration; no timing is simulated on CPU")
    return torch


def measure_bandwidth(size_mib: int = 1024, iters: int = 30, warmup: int = 5) -> float:
    """Effective bytes/s of a large copy (read N + write N)."""
    torch = _require_cuda()
    n = size_mib * 2**20
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    src.fill_(1)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        dst.copy_(src)
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / 1e3)
    del src, dst
    return 2.0 * n / statistics.median(times)


def measure_compute(dtype: str = "fp16", m: int = 8192, iters: int = 20, warmup: int = 5) -> float:
    """Effective FLOP/s of a square GEMM (2*m^3 FLOPs)."""
    torch = _require_cuda()
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    a = torch.randn(m, m, device="cuda", dtype=dt)
    b = torch.randn(m, m, device="cuda", dtype=dt)
    for _ in range(warmup):
        a @ b
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        a @ b
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) / 1e3)
    del a, b
    return 2.0 * m**3 / statistics.median(times)


def measure_launch_overhead(n: int = 2000) -> float:
    """Seconds per tiny-kernel launch (CPU-side enqueue cost dominates for 1-element kernels)."""
    torch = _require_cuda()
    x = torch.zeros(1, device="cuda")
    for _ in range(100):
        x.add_(1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        x.add_(1)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def calibrate(profile: HardwareProfile | None = None, size_mib: int | None = None) -> HardwareProfile:
    """Run all microbenchmarks and store them under ``profile.measured``."""
    torch = _require_cuda()
    profile = profile or discover()
    free, total = torch.cuda.mem_get_info()
    size = size_mib or max(64, min(1024, int(free * 0.2 / 2**20)))
    profile.measured = {
        "mem_bw_bytes_per_s": measure_bandwidth(size),
        "peak_fp16_flops": measure_compute("fp16"),
        "peak_fp32_flops": measure_compute("fp32", m=4096),
        "launch_overhead_s": measure_launch_overhead(),
        "available_vram_bytes": free,
        "bandwidth_buffer_mib": size,
        "timestamp": time.time(),
    }
    return profile
