"""Unified command line interface: ``llm-roofline <command>``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

app = typer.Typer(help="Roofline-modeled LLM inference harness.", no_args_is_help=True, add_completion=False)
hardware_app = typer.Typer(help="Hardware discovery and calibration.", no_args_is_help=True)
models_app = typer.Typer(help="Model architecture tools.", no_args_is_help=True)
quant_app = typer.Typer(help="KV-cache quantization experiments.", no_args_is_help=True)
capacity_app = typer.Typer(help="Sustainable batch-size search.", no_args_is_help=True)
app.add_typer(hardware_app, name="hardware")
app.add_typer(models_app, name="models")
app.add_typer(quant_app, name="quantization")
app.add_typer(capacity_app, name="capacity")

PROFILE = "results/hardware_profile.json"


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging")) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _fail(msg: str) -> "typer.Exit":
    typer.secho(f"error: {msg}", fg=typer.colors.RED, err=True)
    return typer.Exit(1)


@app.command()
def doctor() -> None:
    """Check environment, GPU and backend availability."""
    from .backends.capabilities import capability_matrix, render_markdown
    from .hardware.discovery import discover

    p = discover()
    typer.echo(f"python {p.host.get('python')} | torch {p.host.get('torch')} | {p.host.get('os')}")
    if p.cuda_available:
        typer.echo(f"GPU: {p.gpu_name} CC{p.compute_capability} VRAM {p.total_vram_bytes / 2**30:.1f} GiB, CUDA {p.cuda_version}, driver {p.driver_version}")
    else:
        typer.secho("No CUDA GPU detected: analytical modeling, tests, quantization correctness and perplexity still work; "
                    "GPU benchmarks must be run elsewhere (see docs/reproducibility.md).", fg=typer.colors.YELLOW)
    typer.echo(render_markdown(capability_matrix()))


@hardware_app.command("inspect")
def hw_inspect(output: Path = typer.Option(PROFILE, help="Where to save the JSON profile")) -> None:
    """Probe hardware (theoretical specs) and save a profile."""
    from .hardware.discovery import discover

    p = discover()
    p.save(output)
    typer.echo(json.dumps(p.__dict__, indent=2, default=list))
    typer.echo(f"saved {output}")


@hardware_app.command("calibrate")
def hw_calibrate(output: Path = typer.Option(PROFILE)) -> None:
    """Run bandwidth / GEMM / launch-overhead microbenchmarks (CUDA required)."""
    from .hardware.calibration import calibrate
    from .hardware.discovery import HardwareProfile, discover

    prof = HardwareProfile.load(output) if output.exists() else discover()
    try:
        prof = calibrate(prof)
    except RuntimeError as exc:
        raise _fail(str(exc))
    prof.save(output)
    typer.echo(json.dumps(prof.measured, indent=2))


@models_app.command("inspect")
def models_inspect(model: str = typer.Option(..., help="HF repo id or local config dir"),
                   revision: str = typer.Option(None), offline: bool = typer.Option(False)) -> None:
    """Show architecture parameters derived from config.json."""
    from .modeling.architecture import load_architecture

    a = load_architecture(model, revision, offline=offline)
    typer.echo(json.dumps(a.to_dict(), indent=2))


@app.command()
def predict(model: str = typer.Option(...), batch_size: int = typer.Option(1), context_length: int = typer.Option(512),
            output_length: int = typer.Option(128), kv_precision: str = typer.Option("fp16"), weight_dtype: str = typer.Option("fp16"),
            profile: Path = typer.Option(PROFILE, help="Hardware profile JSON"), ceilings: str = typer.Option("measured", help="measured | theoretical"),
            simplified: bool = typer.Option(False, help="2*N FLOPs / weight-only baseline")) -> None:
    """Analytical decode-throughput prediction (CPU only)."""
    from .hardware.discovery import HardwareProfile, ceilings_from_profile
    from .modeling.architecture import load_architecture
    from .modeling.roofline import predict_generation

    if not profile.exists():
        raise _fail(f"{profile} not found; run `llm-roofline hardware inspect` (and `hardware calibrate` on a GPU)")
    ceil = ceilings_from_profile(HardwareProfile.load(profile), ceilings)
    if ceil is None:
        raise _fail(f"profile has no {ceilings} ceilings (calibrate on a GPU, or use --ceilings theoretical)")
    from .benchmarking.runner import pytorch_traits

    arch = load_architecture(model)
    g = predict_generation(arch, ceil, batch_size, context_length, output_length, weight_dtype, kv_precision,
                           pytorch_traits(kv_precision), simplified=simplified)
    typer.echo(json.dumps({"aggregate_tps": g.aggregate_tps, "per_sequence_tps": g.per_sequence_tps, "bottleneck": g.bottleneck,
                           "mean_arithmetic_intensity": g.mean_ai, "ridge_point": ceil.ridge_point, "ceilings": ceil.source,
                           "mean_flops_per_step": g.mean_flops, "mean_bytes_per_step": g.mean_bytes}, indent=2))


def _build_runner(cfg, profile_path: Path, ceilings_src: str, resume: bool, experiment_id: str | None):
    from .backends.llamacpp_backend import LlamaCppBackend
    from .backends.pytorch_backend import PyTorchBackend
    from .backends.vllm_backend import VLLMBackend
    from .benchmarking.runner import BenchmarkRunner
    from .hardware.discovery import HardwareProfile, ceilings_from_profile, discover

    prof = HardwareProfile.load(profile_path) if profile_path.exists() else discover()
    factory = {"pytorch": PyTorchBackend, "llamacpp": LlamaCppBackend, "vllm": VLLMBackend}[cfg.backend]
    return BenchmarkRunner(cfg, factory, prof, ceilings_from_profile(prof, ceilings_src), experiment_id=experiment_id, resume=resume)


def _run(runner, label: str) -> None:
    with typer.progressbar(length=1, label=label) as bar:
        def cb(done, total):
            bar.length = total
            bar.update(1 if done else 0)
        path = runner.run(cb)
    typer.echo(f"raw results: {path}\nmanifest: {runner.manifest_path}")


@app.command()
def benchmark(model: str = typer.Option(...), backend: str = typer.Option("pytorch"), batch_size: int = typer.Option(1),
              context_length: int = typer.Option(512), output_length: int = typer.Option(128), kv_precision: str = typer.Option("fp16"),
              runs: int = typer.Option(7), warmup: int = typer.Option(2), protocol: str = typer.Option("controlled"),
              profile: Path = typer.Option(PROFILE), results_dir: str = typer.Option("results"), experiment_id: str = typer.Option(None),
              resume: bool = typer.Option(False)) -> None:
    """Benchmark one configuration."""
    from .config import BenchmarkConfig

    cfg = BenchmarkConfig(experiment_name="single", mode="full_factorial", backend=backend, models=[model], batch_sizes=[batch_size],
                          input_lengths=[context_length], kv_precisions=[kv_precision], output_len=output_length, repetitions=runs,
                          warmup_runs=warmup, protocol=protocol, results_dir=results_dir)
    _run(_build_runner(cfg, profile, "measured", resume, experiment_id), "benchmark")


@app.command()
def sweep(config: Path = typer.Option("configs/benchmark.yaml"), profile: Path = typer.Option(PROFILE),
          protocol: str = typer.Option(None, help="override naive|controlled"), experiment_id: str = typer.Option(None),
          resume: bool = typer.Option(False), dry_run: bool = typer.Option(False, help="write manifest only, run nothing"),
          allow_cpu: bool = typer.Option(False, help="run on CPU (timings recorded as device=cpu, never used for validation)")) -> None:
    """Run the 24-point primary sweep (or the configured full factorial)."""
    import torch

    from .config import BenchmarkConfig, load_yaml

    cfg = load_yaml(config, BenchmarkConfig)
    if protocol:
        cfg = cfg.model_copy(update={"protocol": protocol})
    runner = _build_runner(cfg, profile, "measured", resume, experiment_id)
    points, schedule = runner.plan()
    typer.echo(f"{len(points)} configs, {len(schedule)} scheduled runs ({cfg.protocol}); manifest: {runner.manifest_path}")
    if dry_run:
        return
    if not torch.cuda.is_available() and not allow_cpu:
        raise _fail("CUDA unavailable. GPU measurements are never simulated. Use --dry-run to only write the manifest, or --allow-cpu "
                    "for a CPU smoke run (not valid for roofline validation). See docs/reproducibility.md for Colab/Kaggle commands.")
    _run(runner, "sweep")


@quant_app.command("evaluate")
def quant_evaluate(config: Path = typer.Option("configs/quantization.yaml"), output: Path = typer.Option("results/processed/quantization_study.json"),
                   skip_capacity: bool = typer.Option(False), mode: str = typer.Option(None, help="quick | full")) -> None:
    """Perplexity through the quantized cache + KV memory + (CUDA) sustainable batch."""
    from .config import QuantizationConfig, load_yaml
    from .quantization.study import run_study

    cfg = load_yaml(config, QuantizationConfig)
    if mode:
        cfg = cfg.model_copy(update={"mode": mode})
    res = run_study(cfg, output, do_capacity=not skip_capacity)
    for r in res["table"]:
        typer.echo(f"{r['kv_precision']:>5}  ppl={r['ppl']:.4f}  degr={r['ppl_degradation_pct']:+.3f}%  kv_reduction={r['kv_reduction_pct']:.1f}%  max_batch={r.get('max_batch')}")
    if res.get("capacity_note"):
        typer.secho(res["capacity_note"], fg=typer.colors.YELLOW)
    typer.echo(f"saved {output}")


@capacity_app.command("search")
def capacity_search(model: str = typer.Option(...), kv_precision: str = typer.Option("fp16"), weight_dtype: str = typer.Option("fp16"),
                    input_len: int = typer.Option(2048), output_len: int = typer.Option(128), limit: int = typer.Option(1024),
                    max_tpot_ms: float = typer.Option(None), margin: float = typer.Option(0.05)) -> None:
    """Exponential + binary search for the max sustainable batch (CUDA; each probe is a fresh process)."""
    import torch

    from .benchmarking.capacity_search import search_max_batch, subprocess_probe

    if not torch.cuda.is_available():
        raise _fail("capacity search needs CUDA (real OOM behaviour cannot be simulated)")
    sr = search_max_batch(lambda b: subprocess_probe(model, weight_dtype, kv_precision, input_len, output_len, b, margin=margin,
                                                     max_tpot_ms=max_tpot_ms), limit=limit)
    typer.echo(json.dumps({"max_batch": sr.max_batch, "first_failure": sr.first_failure, "hit_limit": sr.hit_limit,
                           "history": [h.__dict__ for h in sr.history]}, indent=2))


@app.command()
def analyze(input: Path = typer.Option("results/raw"), output: Path = typer.Option("results/processed"),
            experiment_id: str = typer.Option(None), n_boot: int = typer.Option(10_000)) -> None:
    """Aggregate raw runs, validate predictions, compare protocols. Never modifies raw files."""
    from .analysis.pipeline import analyze as run

    s = run(input, output, experiment_id, n_boot)
    typer.echo(json.dumps(s, indent=2, default=str)[:6000])


@app.command()
def plot(input: Path = typer.Option("results/processed"), output: Path = typer.Option("results/figures"),
         raw: Path = typer.Option("results/raw"), telemetry: Path = typer.Option("results/telemetry")) -> None:
    """Generate every figure for which measured data exists (PNG + SVG)."""
    import pandas as pd

    from .visualization import quantization_plot as qp
    from .visualization import throughput_plot as tp
    from .visualization import variance_plot as vp

    made = []
    for f in sorted(input.glob("error_table_*.csv")):
        d = pd.read_csv(f)
        made += tp.predicted_vs_measured(d, output, f"pred_vs_measured_{f.stem[12:]}")
        made += tp.error_heatmap(d, output, f"error_heatmap_{f.stem[12:]}")
        made += tp.throughput_vs_batch(d, output, f"throughput_vs_batch_{f.stem[12:]}")
        made += tp.throughput_vs_context(d, output, f"throughput_vs_context_{f.stem[12:]}")
    for f in sorted(input.glob("config_table_*.csv")):
        if f.stem.endswith("_unfiltered"):
            continue
        d = pd.read_csv(f)
        if d["measured_tps"].notna().any():
            made += tp.throughput_with_ci(d, output, f"throughput_ci_{f.stem[13:]}")
    if (input / "variability_table.csv").exists():
        made += vp.variability_plot(pd.read_csv(input / "variability_table.csv"), output)
    for f in sorted(telemetry.glob("*.jsonl")):
        try:
            made += vp.telemetry_timeseries(f, output, f"telemetry_{f.stem}")
        except ValueError:
            pass
    qs = input / "quantization_study.json"
    if qs.exists():
        t = pd.DataFrame(json.loads(qs.read_text())["table"])
        made += qp.ppl_vs_memory(t, output)
        made += qp.precision_memory_bars(t.assign(source="measured allocation"), output)
        if t["max_batch"].notna().all():
            made += qp.max_batch_bars(t.assign(source=t["max_batch_source"].iloc[0]), output)
    typer.echo(f"wrote {len(made)} files to {output}" if made else "no measured data found; nothing plotted (run sweep + analyze first)")


@app.command()
def report(processed: Path = typer.Option("results/processed"), hardware: Path = typer.Option(PROFILE),
           output: Path = typer.Option("reports/report.md")) -> None:
    """Generate the research report from processed results (unmeasured claims stay 'Not yet measured')."""
    from .analysis.report import generate_report

    typer.echo(f"wrote {generate_report(processed, hardware if hardware.exists() else None, output)}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
