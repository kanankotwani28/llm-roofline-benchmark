"""CPU-compatible integration + smoke tests (tiny random-weight Qwen2, no network).  GPU tests skip without CUDA."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from llm_roofline.backends.base import GenerationRequest, ModelSpec  # noqa: E402
from llm_roofline.backends.pytorch_backend import PyTorchBackend  # noqa: E402
from llm_roofline.benchmarking.runner import BenchmarkRunner  # noqa: E402
from llm_roofline.config import BenchmarkConfig  # noqa: E402
from llm_roofline.hardware.discovery import HardwareProfile, discover  # noqa: E402
from llm_roofline.modeling.architecture import load_architecture  # noqa: E402
from llm_roofline.quantization.perplexity import evaluate_perplexity, relative_degradation_pct  # noqa: E402


@pytest.fixture
def backend(tiny_model_dir):
    b = PyTorchBackend()
    b.load_model(ModelSpec(tiny_model_dir, "fp32", device="cpu"))
    return b


def test_architecture_loaded_from_local_config(tiny_model_dir):
    a = load_architecture(tiny_model_dir)
    assert (a.num_layers, a.num_heads, a.num_kv_heads, a.head_dim) == (2, 4, 2, 16)


def test_analytical_param_count_matches_loaded_model(tiny_model_dir, backend):
    a = load_architecture(tiny_model_dir)
    assert a.param_count == sum(p.numel() for p in backend.model.parameters())  # includes qkv bias + tied embeddings


def test_generation_matches_hf_reference_and_is_deterministic(backend):
    req = GenerationRequest(2, 16, 8, "fp32", 16, seed=3)
    r1, r2 = backend.generate(req), backend.generate(req)
    assert (r1.token_ids == r2.token_ids).all()
    ref = backend.model.generate(backend._prompt(req), max_new_tokens=8, min_new_tokens=8, do_sample=False)
    assert (ref[:, 16:] == r1.token_ids).all()  # custom cache path == HF default cache path
    assert r1.decode_tokens == 2 * 7 and r1.generated_tokens == 2 * 8 and r1.timing_source == "cpu_wallclock"
    assert r1.decode_tps == pytest.approx(r1.decode_tokens / r1.decode_time_s)


def test_measured_kv_bytes_follow_precision(backend):
    sizes = {p: backend.generate(GenerationRequest(2, 16, 8, p, 16)).kv_cache_bytes for p in ("fp32", "fp16", "int8", "int4")}
    assert sizes["fp32"] == 2 * sizes["fp16"]
    assert sizes["int8"] == pytest.approx(sizes["fp16"] * (1 + 2 / 16) / 2)
    assert sizes["int4"] == pytest.approx(sizes["fp16"] * (0.5 + 2 / 16) / 2)


@torch.inference_mode()
def test_quantized_cache_is_actually_used_in_attention(backend):
    ids = backend._prompt(GenerationRequest(1, 32, 2, seed=1))
    torch.manual_seed(0)

    def logits(prec):
        cache, _ = backend.prefill(ids[:, :-1], prec, 32, 16)
        out = backend.model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
        return out.logits[0, -1]

    ref, i8, i4 = logits("fp32"), logits("int8"), logits("int4")
    assert not torch.equal(ref, i8) and not torch.equal(ref, i4)  # quantization changes outputs -> it is in the loop
    assert (ref - i8).abs().max() < (ref - i4).abs().max()  # and int4 is the lossier of the two
    assert (ref - i8).abs().max() < 0.05


def test_perplexity_runs_through_cache(backend):
    ids = torch.randint(1, 500, (600,))
    res = {p: evaluate_perplexity(backend.model, ids, p, window=64, chunk=16, group_size=16) for p in ("fp32", "int8", "int4")}
    assert res["fp32"].n_tokens == (600 // 64) * 63 and res["fp32"].ppl > 1
    # chunked cached evaluation of fp32 == single full forward (no quantization) -> cache plumbing is exact
    w = ids[:64].unsqueeze(0)
    with torch.inference_mode():
        logits = backend.model(input_ids=w).logits[0, :-1].float()
    full = torch.nn.functional.cross_entropy(logits, w[0, 1:], reduction="sum").item()
    one = evaluate_perplexity(backend.model, ids[:64], "fp32", window=64, chunk=16)
    assert one.nll_sum == pytest.approx(full, rel=1e-4)
    d8 = abs(relative_degradation_pct(res["fp32"].ppl, res["int8"].ppl))
    d4 = abs(relative_degradation_pct(res["fp32"].ppl, res["int4"].ppl))
    assert d8 <= d4 + 1e-6


def test_end_to_end_smoke_runner_cpu(tiny_model_dir, tmp_path):
    """sweep manifest -> schedule -> runs -> raw JSONL -> analysis, all on CPU (flagged device=cpu)."""
    from llm_roofline.analysis.pipeline import analyze

    cfg = BenchmarkConfig(experiment_name="smoke", mode="full_factorial", models=[tiny_model_dir], batch_sizes=[1, 2],
                          input_lengths=[8, 16], kv_precisions=["fp16", "int8"], output_len=4, warmup_runs=0, repetitions=3,
                          weight_dtype="fp32", kv_group_size=16, protocol="controlled", results_dir=str(tmp_path))
    runner = BenchmarkRunner(cfg, PyTorchBackend, discover(), ceilings=None, experiment_id="smoke1",
                             spec_overrides={"device": "cpu"})
    path = runner.run()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8 * 3 and all(r["status"] == "ok" and r["device"] == "cpu" for r in rows)
    assert all(r["predicted_tps"] is None for r in rows)  # no ceilings -> no fabricated prediction
    assert {r["block_id"] for r in rows} == {0, 1, 2} and all(r["kv_bytes_measured"] for r in rows)
    # resume: nothing left to run, raw file untouched
    again = BenchmarkRunner(cfg, PyTorchBackend, discover(), None, experiment_id="smoke1", resume=True, spec_overrides={"device": "cpu"})
    again.run()
    assert len(path.read_text().splitlines()) == 24
    with pytest.raises(FileExistsError):
        BenchmarkRunner(cfg, PyTorchBackend, discover(), None, experiment_id="smoke1")
    out = analyze(tmp_path / "raw", tmp_path / "processed", n_boot=200)
    info = out["experiments"]["smoke1"]
    assert "skipped" in info["validation"]  # CPU timings never feed roofline validation
    assert (tmp_path / "processed" / "config_table_smoke1.csv").exists()


def test_cli_dry_run_writes_manifest_and_report_marks_unmeasured(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from llm_roofline.cli import app

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bench.yaml").write_text("experiment_name: dry\nmodels: ['Qwen/Qwen2.5-0.5B','Qwen/Qwen2.5-1.5B']\n")
    # local arch loader is offline-safe only for local dirs; patch it so CI needs no network
    import llm_roofline.benchmarking.runner as R
    from llm_roofline.modeling.architecture import ModelArch

    cfg = {"hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14, "num_hidden_layers": 24,
           "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True, "model_type": "qwen2"}
    monkeypatch.setattr(R, "load_architecture", lambda m, *a, **k: ModelArch.from_config_dict(cfg, m))
    r = CliRunner().invoke(app, ["sweep", "--config", "bench.yaml", "--dry-run", "--experiment-id", "dry1"])
    assert r.exit_code == 0, r.output
    assert "24 configs, 168 scheduled runs" in r.output
    assert (tmp_path / "results" / "raw" / "dry1.manifest.json").exists()
    rep = CliRunner().invoke(app, ["report", "--output", "r.md"])
    assert rep.exit_code == 0
    text = (tmp_path / "r.md").read_text()
    assert "Not yet measured" in text and "**Supported**" not in text


def test_report_claim_statuses(tmp_path):
    from llm_roofline.analysis.report import claim_table

    assert all(c["status"] == "Not yet measured" for c in claim_table(tmp_path))
    (tmp_path / "quantization_study.json").write_text(json.dumps({
        "mode": "quick", "config": {"group_size": 32},
        "table": [{"kv_precision": "int8", "kv_reduction_pct": 46.9, "ppl_degradation_pct": 0.35},
                  {"kv_precision": "int4", "kv_reduction_pct": 71.9, "ppl_degradation_pct": 9.0}],
        "ppl_meta": {"int8": {"n_tokens": 1, "window": 1}, "int4": {"n_tokens": 1, "window": 1}}}))
    st = {c["claim"]: c["status"] for c in claim_table(tmp_path)}
    assert st["~47% KV memory reduction (INT8 vs FP16)"] == "Supported"
    assert st["~0.4% relative perplexity degradation (INT8)"] == "Supported"
    assert st["~3.1% relative perplexity degradation (INT4)"] == "Not supported"
    assert st["~1.9x sustainable batch (INT8 vs FP16)"] == "Not yet measured"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_calibration_and_telemetry():
    from llm_roofline.hardware.calibration import calibrate
    from llm_roofline.hardware.telemetry import TelemetrySampler

    prof = calibrate(discover())
    assert prof.measured["mem_bw_bytes_per_s"] > 1e10 and prof.measured["peak_fp16_flops"] > 1e12
    s = TelemetrySampler(0.05)
    if s.available:
        with s:
            torch.randn(4096, 4096, device="cuda") @ torch.randn(4096, 4096, device="cuda")
            torch.cuda.synchronize()
        assert s.samples and isinstance(HardwareProfile.load.__name__, str)
