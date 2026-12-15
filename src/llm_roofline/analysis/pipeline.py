"""Raw -> processed pipeline: aggregation, prediction validation, variability.

Raw files are never modified.  Outputs go to ``processed_dir``:
  config_table_<exp>.csv        per-config medians, bootstrap CIs, accepted/excluded counts
  config_table_<exp>_unfiltered.csv   same without telemetry filtering
  validation_<exp>.json         uncalibrated / calibration-subset / held-out error summaries
  error_table_<exp>.csv         configuration-level error table
  variability.json              naive-vs-controlled CV comparison (if both protocols were run)
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pandas as pd

from ..benchmarking.metrics import load_raw
from ..benchmarking.runner import TRAITS
from ..modeling.architecture import ModelArch
from ..modeling.calibration import Observation, fit_params, predict_obs, split_calibration_holdout
from ..modeling.memory import BackendTraits
from ..modeling.roofline import Ceilings, ModelParams
from .protocols import aggregate_configs, variability_summary, variability_table
from .validation import breakdown, error_summary, error_table


def _arch_from_dict(d: dict) -> ModelArch:
    names = {f.name for f in fields(ModelArch)}
    return ModelArch(**{k: v for k, v in d.items() if k in names})


def load_manifest(raw_dir: str | Path, experiment_id: str) -> dict:
    return json.loads((Path(raw_dir) / f"{experiment_id}.manifest.json").read_text())


def validate_predictions(agg: pd.DataFrame, manifest: dict, holdout_fraction: float = 0.4, seed: int = 0,
                         group_size: int = 32) -> tuple[dict, pd.DataFrame]:
    """Uncalibrated vs calibrated(in-sample, calibration subset) vs held-out accuracy.

    The calibration/holdout split is deterministic in ``seed`` and only the calibration subset is
    used to fit; the held-out subset is never seen by the optimiser.
    """
    c = manifest.get("ceilings")
    if not c:
        raise ValueError("manifest has no hardware ceilings; run `hardware calibrate` before the sweep")
    ceil = Ceilings(c["peak_flops"], c["mem_bw"], c["source"])
    archs = {m: _arch_from_dict(a) for m, a in manifest["architectures"].items()}
    a = agg.dropna(subset=["measured_tps"]).copy()
    obs = {}
    for r in a.itertuples():
        traits = TRAITS.get(r.backend, lambda _k: BackendTraits())(r.kv_precision)
        obs[r.config_key] = Observation(r.config_key, archs[r.model], int(r.batch_size), int(r.input_len), int(r.output_len),
                                        r.kv_precision, r.weight_precision, float(r.measured_tps), traits)
    a["predicted_uncalibrated"] = [predict_obs(obs[k], ceil) for k in a["config_key"]]
    out = {"n_points": len(a), "ceilings": c, "uncalibrated": error_summary(a["predicted_uncalibrated"], a["measured_tps"])}
    calib_keys, hold_keys = split_calibration_holdout(list(obs), holdout_fraction, seed)
    out["split"] = {"seed": seed, "calibration": calib_keys, "holdout": hold_keys}
    a["subset"] = ["holdout" if k in set(hold_keys) else "calibration" for k in a["config_key"]]
    if len(calib_keys) >= 4:
        params: ModelParams = fit_params([obs[k] for k in calib_keys], ceil)
        a["predicted_tps"] = [predict_obs(obs[k], ceil, params) for k in a["config_key"]]
        out["calibrated_params"] = params.as_dict()
        for name, mask in [("calibrated_in_sample", a["subset"] == "calibration"), ("calibrated_held_out", a["subset"] == "holdout")]:
            if mask.any():
                out[name] = error_summary(a.loc[mask, "predicted_tps"], a.loc[mask, "measured_tps"])
    else:
        a["predicted_tps"] = a["predicted_uncalibrated"]
        out["calibration_note"] = "too few points to calibrate"
    return out, error_table(a)


def analyze(raw_dir: str | Path, processed_dir: str | Path, experiment_id: str | None = None, n_boot: int = 10_000,
            holdout_fraction: float = 0.4, seed: int = 0) -> dict:
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw(raw_dir)
    if df.empty:
        raise ValueError(f"no raw results in {raw_dir}")
    summary: dict = {"experiments": {}}
    for exp, g in df.groupby("experiment_id"):
        if experiment_id and exp != experiment_id:
            continue
        agg = aggregate_configs(g, True, n_boot, seed)
        agg.to_csv(processed_dir / f"config_table_{exp}.csv", index=False)
        aggregate_configs(g, False, n_boot, seed).to_csv(processed_dir / f"config_table_{exp}_unfiltered.csv", index=False)
        info = {"runs": len(g), "status_counts": g["status"].value_counts().to_dict(),
                "excluded_runs": int((~g["valid"]).sum()), "protocol": g["protocol"].iloc[0],
                "devices": sorted(g["device"].dropna().unique().tolist())}
        mf = raw_dir / f"{exp}.manifest.json"
        if mf.exists() and agg["measured_tps"].notna().sum() >= 4 and info["devices"] == ["cuda"]:
            val, et = validate_predictions(agg, json.loads(mf.read_text()), holdout_fraction, seed)
            et.to_csv(processed_dir / f"error_table_{exp}.csv", index=False)
            for by in ["model", "batch_size", "input_len", "kv_precision", "predicted_bottleneck", "backend"]:
                breakdown(et, by).to_csv(processed_dir / f"error_by_{by}_{exp}.csv", index=False)
            (processed_dir / f"validation_{exp}.json").write_text(json.dumps(val, indent=2, default=float))
            info["validation"] = val
        elif info["devices"] != ["cuda"]:
            info["validation"] = "skipped: non-CUDA timings are never used for GPU roofline validation"
        summary["experiments"][exp] = info
    protos = set(df["protocol"].unique())
    if {"naive", "controlled"} <= protos:
        vt = variability_table(df)
        vt.to_csv(processed_dir / "variability_table.csv", index=False)
        summary["variability"] = variability_summary(vt, n_boot, seed)
        (processed_dir / "variability.json").write_text(json.dumps(summary["variability"], indent=2, default=float))
    return summary
