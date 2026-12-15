"""Hardware discovery. Theoretical specs are kept separate from measured ones.

Everything degrades gracefully: with no NVIDIA GPU, ``discover()`` returns a profile with
``cuda_available=False`` and the CPU-only parts of the project keep working.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Dense tensor-core FP16 FLOPs per SM per clock, by compute capability (vendor whitepapers; the
# GeForce 8.6/8.9 numbers assume FP16 accumulate). Unknown -> None, and callers must then use the
# *measured* ceiling.  These are only used for the "theoretical" ceiling, never silently.
TC_FP16_FLOPS_PER_SM_CLK: dict[tuple[int, int], int] = {
    (7, 0): 1024, (7, 5): 1024, (8, 0): 2048, (8, 6): 512, (8, 9): 512, (9, 0): 4096,
}


@dataclass
class HardwareProfile:
    cuda_available: bool = False
    gpu_name: str | None = None
    compute_capability: tuple[int, int] | None = None
    architecture: str | None = None
    total_vram_bytes: int | None = None
    free_vram_bytes: int | None = None
    sm_count: int | None = None
    cuda_version: str | None = None
    driver_version: str | None = None
    sm_clock_mhz: int | None = None
    max_sm_clock_mhz: int | None = None
    mem_clock_mhz: int | None = None
    max_mem_clock_mhz: int | None = None
    mem_bus_width_bits: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    gpu_util_pct: int | None = None
    mem_util_pct: int | None = None
    supported_precisions: list[str] = field(default_factory=list)
    # theoretical ceilings (estimates from specs; assumptions recorded in `theoretical_notes`)
    theoretical_peak_fp16_flops: float | None = None
    theoretical_mem_bw: float | None = None
    theoretical_notes: str = ""
    # measured ceilings, filled by hardware.calibration
    measured: dict[str, Any] = field(default_factory=dict)
    host: dict[str, str] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=list))

    @classmethod
    def load(cls, path: str | Path) -> "HardwareProfile":
        d = json.loads(Path(path).read_text())
        if d.get("compute_capability"):
            d["compute_capability"] = tuple(d["compute_capability"])
        return cls(**d)


_ARCH_NAMES = {7: "Volta/Turing", 8: "Ampere/Ada", 9: "Hopper", 10: "Blackwell", 12: "Blackwell"}


def _nvml_values(index: int = 0) -> dict[str, Any]:
    try:
        import pynvml as nv
    except ImportError:
        return {}
    out: dict[str, Any] = {}
    try:
        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByIndex(index)
        def g(key: str, fn, *a):
            try:
                v = fn(*a)
                out[key] = v.decode() if isinstance(v, bytes) else v
            except Exception:
                pass
        g("driver_version", nv.nvmlSystemGetDriverVersion)
        g("sm_clock_mhz", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM)
        g("max_sm_clock_mhz", nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM)
        g("mem_clock_mhz", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM)
        g("max_mem_clock_mhz", nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_MEM)
        g("mem_bus_width_bits", nv.nvmlDeviceGetMemoryBusWidth, h)
        g("temperature_c", nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU)
        try:
            out["power_w"] = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
            out["power_limit_w"] = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
        except Exception:
            pass
        try:
            u = nv.nvmlDeviceGetUtilizationRates(h)
            out["gpu_util_pct"], out["mem_util_pct"] = u.gpu, u.memory
        except Exception:
            pass
        g("gpu_name", nv.nvmlDeviceGetName, h)
        try:
            m = nv.nvmlDeviceGetMemoryInfo(h)
            out["total_vram_bytes"], out["free_vram_bytes"] = m.total, m.free
        except Exception:
            pass
    except Exception:
        return out
    return out


def _nvidia_smi_fallback() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total,memory.free",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        name, drv, tot, free = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"gpu_name": name, "driver_version": drv, "total_vram_bytes": int(float(tot) * 2**20),
                "free_vram_bytes": int(float(free) * 2**20)}
    except Exception:
        return {}


def discover(index: int = 0) -> HardwareProfile:
    """Probe the machine. Never raises for a missing GPU."""
    p = HardwareProfile(host={"os": platform.platform(), "python": sys.version.split()[0],
                              "machine": platform.machine()})
    values = _nvml_values(index) or _nvidia_smi_fallback()
    for k, v in values.items():
        setattr(p, k, v)
    try:
        import torch

        p.host["torch"] = torch.__version__
        if torch.cuda.is_available():
            p.cuda_available = True
            props = torch.cuda.get_device_properties(index)
            p.gpu_name = props.name
            p.compute_capability = (props.major, props.minor)
            p.architecture = _ARCH_NAMES.get(props.major, f"sm_{props.major}{props.minor}")
            p.sm_count = props.multi_processor_count
            p.total_vram_bytes = props.total_memory
            p.free_vram_bytes, _ = torch.cuda.mem_get_info(index)
            p.cuda_version = torch.version.cuda
            p.supported_precisions = ["fp32", "tf32" if props.major >= 8 else None, "fp16",
                                      "bf16" if torch.cuda.is_bf16_supported() else None]
            if (props.major, props.minor) >= (8, 9):
                p.supported_precisions.append("fp8")
            p.supported_precisions = [x for x in p.supported_precisions if x] + ["int8 (storage/emulated)"]
    except ImportError:
        pass
    _fill_theoretical(p)
    return p


def _fill_theoretical(p: HardwareProfile) -> None:
    notes = []
    per_sm = TC_FP16_FLOPS_PER_SM_CLK.get(tuple(p.compute_capability or ()))
    if per_sm and p.sm_count and p.max_sm_clock_mhz:
        p.theoretical_peak_fp16_flops = p.sm_count * per_sm * p.max_sm_clock_mhz * 1e6
        notes.append(f"peak = SMs({p.sm_count}) x {per_sm} FLOP/SM/clk x max SM clock; boost clock rarely sustained")
    if p.mem_bus_width_bits and p.max_mem_clock_mhz:
        # NVML reports the *command* clock; effective data rate multiplier depends on memory type
        # (x2 assumed here: GDDR5/6/HBM DDR signalling). GDDR6X/GDDR7 differ -> treat as estimate.
        p.theoretical_mem_bw = p.mem_bus_width_bits / 8 * p.max_mem_clock_mhz * 1e6 * 2
        notes.append("bw = bus_bytes x mem_clock x 2 (assumed DDR multiplier; may be wrong for GDDR6X/GDDR7)")
    p.theoretical_notes = "; ".join(notes)


def ceilings_from_profile(profile: HardwareProfile, source: str = "measured"):
    """Build roofline ceilings from a profile. ``source`` = 'measured' | 'theoretical'.

    Returns None when the requested numbers are not available (e.g. no calibration yet) rather than
    silently falling back to the other source.
    """
    from ..modeling.roofline import Ceilings

    if source == "measured":
        f, b = profile.measured.get("peak_fp16_flops"), profile.measured.get("mem_bw_bytes_per_s")
    elif source == "theoretical":
        f, b = profile.theoretical_peak_fp16_flops, profile.theoretical_mem_bw
    else:
        raise ValueError(source)
    return Ceilings(f, b, source) if f and b else None
