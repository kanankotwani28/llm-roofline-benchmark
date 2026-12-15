import json
from collections import Counter

import pytest

from llm_roofline.backends.capabilities import capability_matrix, is_supported, render_markdown
from llm_roofline.benchmarking.metrics import RawStore, RunRecord, load_raw
from llm_roofline.benchmarking.scheduler import controlled_schedule, make_schedule, naive_schedule
from llm_roofline.benchmarking.sweep import design_summary, full_factorial, primary_design, write_manifest
from llm_roofline.config import BenchmarkConfig


def test_primary_design_is_balanced_24_point():
    cfg = BenchmarkConfig()
    pts = primary_design(cfg)
    assert len(pts) == 24 and len({p.key for p in pts}) == 24
    assert {(p.batch_size, p.input_len) for p in pts} == {(b, c) for b in cfg.batch_sizes for c in cfg.input_lengths}  # grid used once
    cells = Counter((p.model, p.kv_precision) for p in pts)
    assert len(cells) == 6 and set(cells.values()) == {4}
    for cell in cells:
        sub = [p for p in pts if (p.model, p.kv_precision) == cell]
        assert {p.input_len for p in sub} == set(cfg.input_lengths)  # short and long contexts in every cell
        levels = {0 if p.batch_size <= 2 else 1 if p.batch_size <= 8 else 2 for p in sub}
        assert levels == {0, 1, 2}  # low, medium, high batch
    assert {p.model for p in pts} == set(cfg.models) and {p.kv_precision for p in pts} == {"fp16", "int8", "int4"}


def test_design_is_deterministic_and_documented():
    cfg = BenchmarkConfig()
    assert [p.key for p in primary_design(cfg)] == [p.key for p in primary_design(cfg)]
    s = design_summary(primary_design(cfg), cfg)
    assert s["n_points"] == 24 and s["n_full_factorial"] == 144 and s["n_excluded"] == 120
    assert len(full_factorial(cfg)) == 144


def test_primary_design_rejects_unbalanced_config():
    with pytest.raises(ValueError):
        primary_design(BenchmarkConfig(batch_sizes=[1, 2, 4]))


def test_manifest_is_immutable(tmp_path):
    cfg = BenchmarkConfig()
    p = write_manifest(primary_design(cfg), cfg, tmp_path / "m.json")
    doc = json.loads(p.read_text())
    assert len(doc["points"]) == 24 and doc["config"]["seed"] == cfg.seed
    with pytest.raises(FileExistsError):
        write_manifest(primary_design(cfg), cfg, p)


def test_schedules():
    pts = primary_design(BenchmarkConfig())[:6]
    n = naive_schedule(pts, 7)
    assert len(n) == 42 and [s.config.key for s in n[:7]] == [pts[0].key] * 7  # consecutive reps of one config
    c = controlled_schedule(pts, 7, seed=5)
    assert len(c) == 42
    blocks = {}
    for s in c:
        blocks.setdefault(s.block_id, []).append(s.config.key)
    assert len(blocks) == 7 and all(sorted(b) == sorted(p.key for p in pts) for b in blocks.values())  # paired blocks
    assert blocks[1] == list(reversed(blocks[0])) and blocks[3] == list(reversed(blocks[2]))  # ABBA counterbalance
    assert [s.config.key for s in c] == [s.config.key for s in controlled_schedule(pts, 7, seed=5)]
    assert [s.position for s in c] == list(range(42))
    with pytest.raises(ValueError):
        make_schedule("bogus", pts, 1)


def test_capability_matrix_and_skips():
    m = capability_matrix()
    assert set(m) == {"pytorch", "llamacpp", "vllm"} and m["pytorch"]["installed"]
    assert {"fp16", "int8", "int4"} <= set(m["pytorch"]["kv_precisions"])
    assert is_supported("pytorch", "int4", m) == (True, "ok")
    ok, why = is_supported("vllm", "int8", {"vllm": {"installed": True, "kv_precisions": ["auto", "fp8"], "version": "x"}})
    assert not ok and "FP8" in why
    ok, why = is_supported("bogus", "fp16", m)
    assert not ok
    assert "| pytorch |" in render_markdown(m)


def _rec(**kw):
    base = dict(experiment_id="e", run_id="r", block_id=0, config_key="k", rep=0, protocol="controlled", schedule_position=0,
                timestamp=1.0, model="m", model_revision=None, backend="pytorch", backend_version=None, device="cpu", gpu_model=None,
                cuda_version=None, driver_version=None, batch_size=1, input_len=8, output_len=4, weight_precision="fp16",
                kv_precision="fp16", seed=0)
    return RunRecord(**{**base, **kw})


def test_result_serialization_roundtrip_and_immutability(tmp_path):
    path = tmp_path / "raw" / "e.jsonl"
    st = RawStore(path)
    st.append(_rec(rep=0, measured_tps=12.5, extra={"a": [1, 2]}))
    st.append(_rec(rep=1, status="oom", exclusion_reason="oom"))
    rows = st.records()
    assert rows[0]["measured_tps"] == 12.5 and rows[0]["extra"] == {"a": [1, 2]} and rows[1]["status"] == "oom"
    assert st.completed() == {("k", 0), ("k", 1)}
    with pytest.raises(FileExistsError):
        RawStore(path)  # never overwrite by default
    assert len(RawStore(path, resume=True).records()) == 2
    assert len(load_raw(path.parent)) == 2
    for required in ["experiment_id", "run_id", "block_id", "timestamp", "model_revision", "backend_version", "gpu_model", "cuda_version",
                     "driver_version", "seed", "prefill_time_s", "decode_time_s", "predicted_tps", "peak_allocated_bytes",
                     "kv_bytes_estimated", "sm_clock_mean", "temp_mean", "throttled", "valid", "exclusion_reason", "status", "git_commit"]:
        assert required in rows[0]
