"""Benchmark execution: warm-up, timed runs under telemetry, prediction attachment, raw storage.

Design notes
* One backend instance is loaded per model; the schedule is partitioned by model but the order
  *within* each model's partition is preserved (interleaving is therefore among configs that share a
  loaded model - reloading weights between every run would itself perturb the GPU state).
* Warm-up (``warmup_runs`` full-length generations) happens once per config on first encounter, in
  both protocols, so both pay the same warm-up budget.
* The reference SM clock used by the throttling criteria is fixed from the first warm-up window
  (p95 of SM clock) *before* any measured run is classified.
* Protocol A ("naive") keeps every successfully executed run as valid; protocol B ("controlled")
  marks telemetry-flagged runs invalid.  The telemetry verdict (``throttled``) is stored for both so
  results can be reported with and without filtering.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..analysis.throttling import ThrottleCriteria, classify_window
from ..backends.base import BackendOOM, GenerationRequest, InferenceBackend, ModelSpec
from ..backends.capabilities import capability_matrix, is_supported
from ..config import BenchmarkConfig
from ..hardware.discovery import HardwareProfile
from ..hardware.telemetry import TelemetrySampler, summarize
from ..modeling.architecture import ModelArch, load_architecture
from ..modeling.kv_cache import kv_cache_bytes
from ..modeling.memory import BackendTraits
from ..modeling.roofline import Ceilings, ModelParams, predict_generation
from .metrics import RawStore, RunRecord, git_commit, new_run_id, now
from .scheduler import ScheduledRun, make_schedule
from .sweep import ConfigPoint, generate_design, write_manifest

log = logging.getLogger("llm_roofline.runner")


def pytorch_traits(kv_precision: str) -> BackendTraits:
    from ..modeling.kv_cache import get_precision

    q = get_precision(kv_precision).quantized
    return BackendTraits("pytorch-hf", cache_update="append", dequant="unfused" if q else "none",
                         gqa_materialized=False, activation_traffic_factor=12.0)


TRAITS = {"pytorch": pytorch_traits}


class BenchmarkRunner:
    def __init__(self, cfg: BenchmarkConfig, backend_factory: Callable[[], InferenceBackend], profile: HardwareProfile,
                 ceilings: Ceilings | None = None, params: ModelParams | None = None,
                 experiment_id: str | None = None, resume: bool = False,
                 arch_loader: Callable[[str], ModelArch] | None = None,
                 criteria: ThrottleCriteria | None = None, spec_overrides: dict | None = None) -> None:
        self.cfg, self.factory, self.profile = cfg, backend_factory, profile
        self.ceilings, self.params = ceilings, params or ModelParams()
        self.experiment_id = experiment_id or f"{cfg.experiment_name}-{cfg.protocol}-{int(now())}"
        root = Path(cfg.results_dir)
        self.store = RawStore(root / "raw" / f"{self.experiment_id}.jsonl", resume=resume)
        self.manifest_path = root / "raw" / f"{self.experiment_id}.manifest.json"
        self.telemetry_path = root / "telemetry" / f"{self.experiment_id}.jsonl"
        self.arch_loader = arch_loader or (lambda m: load_architecture(m))
        self.criteria = criteria or ThrottleCriteria()
        self.spec_overrides = spec_overrides or {}
        self.sampler = TelemetrySampler(cfg.telemetry_interval_s)
        self.matrix = capability_matrix()
        self._commit = git_commit()
        self._warmed: set[str] = set()
        self._archs: dict[str, ModelArch] = {}

    # ------------------------------------------------------------------------------------
    def plan(self) -> tuple[list[ConfigPoint], list[ScheduledRun]]:
        points = generate_design(self.cfg)
        if not self.manifest_path.exists():
            for m in dict.fromkeys(p.model for p in points):
                self._archs.setdefault(m, self.arch_loader(m))
            write_manifest(points, self.cfg, self.manifest_path,
                           {"experiment_id": self.experiment_id, "hardware": self.profile.__dict__,
                            "architectures": {m: a.to_dict() for m, a in self._archs.items()},
                            "ceilings": None if self.ceilings is None else
                            {"peak_flops": self.ceilings.peak_flops, "mem_bw": self.ceilings.mem_bw, "source": self.ceilings.source},
                            "throttle_criteria": self.criteria.to_dict(), "git_commit": self._commit,
                            "model_params": self.params.as_dict()})
        return points, make_schedule(self.cfg.protocol, points, self.cfg.repetitions, self.cfg.seed)

    def run(self, progress: Callable[[int, int], None] | None = None, max_runs: int | None = None) -> Path:
        points, schedule = self.plan()
        done = self.store.completed()
        todo = [s for s in schedule if (s.config.key, s.rep) not in done]
        if max_runs:
            todo = todo[:max_runs]
        self.sampler.start()
        try:
            for model in dict.fromkeys(s.config.model for s in todo):
                mine = [s for s in todo if s.config.model == model]
                self._run_model(model, mine, progress, len(todo))
        finally:
            self.sampler.stop()
            if self.sampler.samples:
                self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                self.sampler.save_jsonl(str(self.telemetry_path))
        return self.store.path

    # ------------------------------------------------------------------------------------
    def _run_model(self, model: str, runs: list[ScheduledRun], progress, total: int) -> None:
        backend = self.factory()
        arch = self._archs.setdefault(model, self.arch_loader(model))
        spec = ModelSpec(model, self.cfg.weight_dtype, arch.revision, **self.spec_overrides)
        try:
            backend.load_model(spec)
        except BackendOOM:
            for s in runs:
                self.store.append(self._record(s, arch, backend, status="oom", reason="model_load_oom"))
            return
        meta = backend.get_backend_metadata()
        for i, s in enumerate(runs):
            self.store.append(self._execute(s, arch, backend, meta))
            if progress:
                progress(i + 1, len(runs))
        backend.cleanup()

    def _request(self, c: ConfigPoint) -> GenerationRequest:
        return GenerationRequest(c.batch_size, c.input_len, c.output_len, c.kv_precision, self.cfg.kv_group_size, self.cfg.seed)

    def _execute(self, s: ScheduledRun, arch: ModelArch, backend: InferenceBackend, meta: dict) -> RunRecord:
        c = s.config
        ok, why = is_supported(c.backend, c.kv_precision, self.matrix)
        if not ok:
            return self._record(s, arch, backend, meta, status="unsupported", reason=why)
        req = self._request(c)
        try:
            if c.key not in self._warmed:
                w0 = now()
                for _ in range(self.cfg.warmup_runs):
                    backend.generate(req)
                self._warmed.add(c.key)
                self._set_reference_clock(w0, now())
            t0 = now()
            res = backend.generate(req)
            t1 = now()
        except BackendOOM as exc:
            return self._record(s, arch, backend, meta, status="oom", reason=str(exc)[:200])
        except Exception as exc:  # keep the sweep alive; the failure is recorded, never swallowed
            log.exception("run failed")
            return self._record(s, arch, backend, meta, status="error", reason=repr(exc)[:300])
        return self._record(s, arch, backend, meta, res=res, t0=t0, t1=t1)

    def _set_reference_clock(self, t0: float, t1: float) -> None:
        if self.criteria.reference_sm_clock_mhz or not self.sampler.available:
            return
        clocks = [x.sm_clock_mhz for x in self.sampler.window(t0, t1) if x.sm_clock_mhz]
        if len(clocks) >= 3:
            self.criteria = replace(self.criteria, reference_sm_clock_mhz=float(np.percentile(clocks, 95)))

    def _predict(self, arch: ModelArch, c: ConfigPoint):
        if self.ceilings is None:
            return None
        traits = TRAITS.get(c.backend, lambda _k: BackendTraits())(c.kv_precision)
        return predict_generation(arch, self.ceilings, c.batch_size, c.input_len, c.output_len, c.weight_dtype,
                                  c.kv_precision, traits, self.params, self.cfg.kv_group_size)

    def _record(self, s: ScheduledRun, arch: ModelArch, backend: InferenceBackend, meta: dict | None = None,
                status: str = "ok", reason: str | None = None, res=None, t0=None, t1=None) -> RunRecord:
        c, p = s.config, self.profile
        rec = RunRecord(
            experiment_id=self.experiment_id, run_id=new_run_id(), block_id=s.block_id, config_key=c.key, rep=s.rep,
            protocol=self.cfg.protocol, schedule_position=s.position, timestamp=now(), model=c.model,
            model_revision=arch.revision, backend=c.backend,
            backend_version=json.dumps({k: v for k, v in (meta or {}).items() if "version" in k or k in {"torch", "transformers", "vllm"}}),
            device=getattr(res, "device", getattr(backend, "device", "unknown")), gpu_model=p.gpu_name,
            cuda_version=p.cuda_version, driver_version=p.driver_version, batch_size=c.batch_size, input_len=c.input_len,
            output_len=c.output_len, weight_precision=c.weight_dtype, kv_precision=c.kv_precision, seed=self.cfg.seed,
            kv_bytes_estimated=kv_cache_bytes(arch, c.batch_size, c.input_len + c.output_len, c.kv_precision, self.cfg.kv_group_size),
            git_commit=self._commit, status=status, exclusion_reason=reason, valid=False)
        pred = self._predict(arch, c)
        if pred:
            rec.predicted_tps, rec.predicted_bottleneck = pred.aggregate_tps, pred.bottleneck
            rec.arithmetic_intensity, rec.est_flops_per_step, rec.est_bytes_per_step = pred.mean_ai, pred.mean_flops, pred.mean_bytes
        if res is not None:
            rec.prefill_time_s, rec.decode_time_s = res.prefill_time_s, res.decode_time_s
            rec.generated_tokens, rec.decode_tokens = res.generated_tokens, res.decode_tokens
            rec.measured_tps = res.decode_tps
            rec.per_seq_tps = res.decode_tps / c.batch_size if res.decode_tps else None
            rec.ttft_s, rec.tpot_s, rec.prefill_tps = res.ttft_s, res.tpot_s, res.prefill_tps
            rec.peak_allocated_bytes, rec.peak_reserved_bytes = res.peak_allocated_bytes, res.peak_reserved_bytes
            rec.kv_bytes_measured, rec.weight_bytes = res.kv_cache_bytes, res.weight_bytes
            rec.t_start, rec.t_end = t0, t1
            rec.extra = {"timing_source": res.timing_source, "unavailable": res.unavailable, **res.extra,
                         "step_time_p50": float(np.median(res.step_times_s)) if res.step_times_s else None}
            summ = summarize(self.sampler.window(t0, t1)) if self.sampler.available else {"n_samples": 0}
            v = classify_window(summ, self.criteria)
            rec.sm_clock_mean, rec.sm_clock_min, rec.sm_clock_max = summ.get("sm_clock_mean"), summ.get("sm_clock_min"), summ.get("sm_clock_max")
            rec.temp_mean, rec.temp_max, rec.power_mean = summ.get("temp_mean"), summ.get("temp_max"), summ.get("power_mean")
            rec.telemetry_samples, rec.throttle_mask = summ.get("n_samples"), summ.get("throttle_mask_union")
            rec.throttled = (not v.valid) if summ.get("n_samples") else None
            if self.cfg.protocol == "controlled":
                rec.valid = v.valid or not self.criteria.require_telemetry
                rec.exclusion_reason = None if rec.valid else ";".join(v.reasons)
            else:
                rec.valid = True  # naive protocol: no telemetry-based filtering
                rec.extra["telemetry_flags_not_applied"] = v.reasons
        return rec
