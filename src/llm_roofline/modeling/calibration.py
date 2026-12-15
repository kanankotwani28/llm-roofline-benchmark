"""Calibration of the interpretable roofline parameters against measurements.

Rules enforced here (see docs/roofline_theory.md):
* Fit only on a *calibration subset*; report error on a disjoint *held-out* subset.
* The fit is a 4-parameter least-squares in log-throughput space with bounds - it can only
  rescale the ceilings and add overheads; it cannot learn the workload structure.
* ``split_calibration_holdout`` is deterministic given the seed, so the split can be
  recorded in the experiment manifest *before* looking at held-out outcomes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .architecture import ModelArch
from .memory import BackendTraits
from .roofline import Ceilings, ModelParams, predict_generation


@dataclass(frozen=True)
class Observation:
    key: str
    arch: ModelArch
    batch: int
    input_len: int
    output_len: int
    kv_precision: str
    weight_dtype: str
    measured_tps: float
    traits: BackendTraits = BackendTraits()


def predict_obs(o: Observation, ceil: Ceilings, params: ModelParams | None = None) -> float:
    return predict_generation(o.arch, ceil, o.batch, o.input_len, o.output_len, o.weight_dtype,
                              o.kv_precision, o.traits, params).aggregate_tps


def split_calibration_holdout(keys: list[str], holdout_fraction: float = 0.4, seed: int = 0
                              ) -> tuple[list[str], list[str]]:
    """Deterministic shuffled split of observation keys -> (calibration, holdout)."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in (0, 1)")
    ks = sorted(keys)
    random.Random(seed).shuffle(ks)
    n_hold = max(1, round(len(ks) * holdout_fraction))
    return sorted(ks[n_hold:]), sorted(ks[:n_hold])


def fit_params(calibration: list[Observation], ceil: Ceilings, fit_overheads: bool = True) -> ModelParams:
    """Least-squares fit of (compute_eff, bw_eff, overhead_fixed_s, overhead_per_layer_s)."""
    if len(calibration) < 4:
        raise ValueError("need at least 4 calibration observations")
    meas = np.log([o.measured_tps for o in calibration])

    def unpack(x: np.ndarray) -> ModelParams:
        return ModelParams(float(x[0]), float(x[1]), float(x[2]) * 1e-3 if fit_overheads else 0.0,
                           float(x[3]) * 1e-6 if fit_overheads else 0.0)

    def resid(x: np.ndarray) -> np.ndarray:
        p = unpack(x)
        return np.log([predict_obs(o, ceil, p) for o in calibration]) - meas

    x0 = np.array([0.5, 0.7, 1.0, 20.0])  # eff, eff, ms, us/layer
    lo = np.array([0.02, 0.05, 0.0, 0.0])
    hi = np.array([1.5, 1.5, 50.0, 2000.0])
    if not fit_overheads:
        lo[2:], hi[2:] = 0.0, 1e-9
        x0[2:] = 0.0
    sol = least_squares(resid, x0, bounds=(lo, hi))
    return unpack(sol.x)
