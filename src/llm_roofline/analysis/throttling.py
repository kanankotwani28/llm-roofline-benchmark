"""Telemetry-based run validity classification.

Criteria are declared in :class:`ThrottleCriteria` *before* looking at any benchmark outcome and are
saved in the experiment manifest.  Throughput is deliberately NOT an input: a slow run is only
flagged if hardware evidence (clock events, clock drop, foreign processes, ...) supports it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..hardware.telemetry import decode_reasons

# nvml clocks-event bits that indicate performance-affecting slowdown
HW_SLOWDOWN, SW_THERMAL, HW_THERMAL, HW_POWER_BRAKE, SW_POWER_CAP = 0x8, 0x20, 0x40, 0x80, 0x4


@dataclass(frozen=True)
class ThrottleCriteria:
    reference_sm_clock_mhz: float | None = None   # e.g. p95 SM clock from the calibration burst
    max_clock_drop_frac: float = 0.10             # mean SM clock < ref * (1 - frac)  -> clock drop
    invalid_reason_mask: int = HW_SLOWDOWN | SW_THERMAL | HW_THERMAL | HW_POWER_BRAKE
    power_cap_is_invalid: bool = False            # SW power cap is the normal steady state on many GPUs
    max_foreign_procs: int = 0
    min_samples: int = 3
    max_temp_c: float | None = None
    require_telemetry: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ThrottleVerdict:
    valid: bool
    reasons: list[str] = field(default_factory=list)   # empty when valid
    notes: list[str] = field(default_factory=list)     # non-excluding observations (e.g. power cap)


def classify_window(summary: dict, criteria: ThrottleCriteria) -> ThrottleVerdict:
    """Classify one run from its telemetry window summary (see ``telemetry.summarize``)."""
    n = summary.get("n_samples", 0) or 0
    if n < criteria.min_samples:
        return ThrottleVerdict(not criteria.require_telemetry,
                               ["telemetry_missing"] if criteria.require_telemetry else [],
                               ["too few telemetry samples; validity unknown"])
    reasons, notes = [], []
    mask = summary.get("throttle_mask_union")
    if mask:
        bad = mask & (criteria.invalid_reason_mask | (SW_POWER_CAP if criteria.power_cap_is_invalid else 0))
        reasons += [f"clock_event:{r}" for r in decode_reasons(bad)]
        if mask & SW_POWER_CAP and not criteria.power_cap_is_invalid:
            notes.append("sw_power_cap active (not excluded)")
    ref, mean = criteria.reference_sm_clock_mhz, summary.get("sm_clock_mean")
    if ref and mean is not None and mean < ref * (1 - criteria.max_clock_drop_frac):
        reasons.append(f"sm_clock_drop:{mean:.0f}<{ref * (1 - criteria.max_clock_drop_frac):.0f}MHz")
    fp = summary.get("foreign_procs_max")
    if fp is not None and fp > criteria.max_foreign_procs:
        reasons.append(f"foreign_gpu_processes:{fp}")
    t = summary.get("temp_max")
    if criteria.max_temp_c is not None and t is not None and t > criteria.max_temp_c:
        reasons.append(f"temperature:{t:.0f}C")
    return ThrottleVerdict(not reasons, reasons, notes)
