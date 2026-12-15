"""Maximum sustainable batch size search (exponential then binary), with subprocess-isolated probes.

A batch size is *sustainable* iff, in a fresh process, it (1) loads the model, (2) completes the full
workload ``consecutive`` times without OOM, (3) keeps peak reserved memory <= (1 - margin) * device
total, and (4) meets the optional TPOT latency limit.  Isolation matters: after a CUDA OOM the
allocator state of the failed process is unreliable, so every probe is a new Python process.

The search assumes sustainability is monotone in batch size (true for memory; latency limits are
monotone in practice).  The full probe history is returned so non-monotone behaviour is visible.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field


@dataclass
class ProbeResult:
    batch_size: int
    ok: bool
    reason: str = "ok"
    peak_reserved_bytes: int | None = None
    device_total_bytes: int | None = None
    tpot_ms: float | None = None


@dataclass
class SearchResult:
    max_batch: int
    first_failure: int | None
    history: list[ProbeResult] = field(default_factory=list)
    hit_limit: bool = False


def search_max_batch(probe: Callable[[int], ProbeResult], start: int = 1, limit: int = 4096) -> SearchResult:
    """Exponential doubling until failure (or ``limit``), then binary search the open interval."""
    hist: list[ProbeResult] = []

    def run(b: int) -> bool:
        r = probe(b)
        hist.append(r)
        return r.ok

    if not run(start):
        return SearchResult(0, start, hist)
    lo, hi = start, None
    b = start
    while b < limit:
        b = min(b * 2, limit)
        if run(b):
            lo = b
        else:
            hi = b
            break
    if hi is None:
        return SearchResult(lo, None, hist, hit_limit=True)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(mid):
            lo = mid
        else:
            hi = mid
    return SearchResult(lo, hi, hist)


def subprocess_probe(model: str, weight_dtype: str, kv_precision: str, input_len: int, output_len: int,
                     batch: int, consecutive: int = 2, margin: float = 0.05, max_tpot_ms: float | None = None,
                     group_size: int = 32, timeout_s: float = 1800) -> ProbeResult:
    """Run one probe in a clean child process; any crash is reported as a failed probe."""
    cmd = [sys.executable, "-m", "llm_roofline.benchmarking.capacity_search", "--model", model,
           "--weight-dtype", weight_dtype, "--kv", kv_precision, "--input-len", str(input_len),
           "--output-len", str(output_len), "--batch", str(batch), "--consecutive", str(consecutive),
           "--margin", str(margin), "--group-size", str(group_size)]
    if max_tpot_ms is not None:
        cmd += ["--max-tpot-ms", str(max_tpot_ms)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return ProbeResult(batch, False, "timeout")
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("PROBE_RESULT "):
            return ProbeResult(**json.loads(line[len("PROBE_RESULT "):]))
    return ProbeResult(batch, False, f"child_crash(rc={p.returncode}): {(p.stderr or '')[-200:]}")


def _child_main(a: argparse.Namespace) -> ProbeResult:
    import torch

    from ..backends.base import BackendOOM, GenerationRequest, ModelSpec
    from ..backends.pytorch_backend import PyTorchBackend

    be = PyTorchBackend()
    try:
        be.load_model(ModelSpec(a.model, a.weight_dtype))
        req = GenerationRequest(a.batch, a.input_len, a.output_len, a.kv, a.group_size, seed=0)
        tpots, peak = [], 0
        for _ in range(a.consecutive):
            r = be.generate(req)
            tpots.append(r.decode_time_s / (a.output_len - 1) * 1e3)
            peak = max(peak, r.peak_reserved_bytes or 0)
        total = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else None
        tpot = max(tpots)
        if total and peak > (1 - a.margin) * total:
            return ProbeResult(a.batch, False, "memory_margin", peak, total, tpot)
        if a.max_tpot_ms and tpot > a.max_tpot_ms:
            return ProbeResult(a.batch, False, "latency_limit", peak, total, tpot)
        return ProbeResult(a.batch, True, "ok", peak or None, total, tpot)
    except BackendOOM:
        return ProbeResult(a.batch, False, "oom")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight-dtype", default="fp16")
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--input-len", type=int, required=True)
    ap.add_argument("--output-len", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--consecutive", type=int, default=2)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--max-tpot-ms", type=float, default=None)
    res = _child_main(ap.parse_args())
    print("PROBE_RESULT " + json.dumps(asdict(res)))
