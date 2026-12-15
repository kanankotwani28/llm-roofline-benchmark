"""Plot smoke tests on clearly labelled SYNTHETIC fixtures (watermarked); no real results are fabricated."""

import json

import numpy as np
import pandas as pd
import pytest

from llm_roofline.analysis.tradeoffs import pareto_front
from llm_roofline.modeling.roofline import Ceilings
from llm_roofline.visualization import quantization_plot as qp
from llm_roofline.visualization import roofline_plot as rp
from llm_roofline.visualization import throughput_plot as tp
from llm_roofline.visualization import variance_plot as vp


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    rows = [dict(model=m, kv_precision=p, batch_size=b, input_len=c, measured_tps=100.0 * b / (1 + c / 4096),
                 config_key=f"{m}{p}{b}{c}", backend="pytorch")
            for m in ("a/m1", "a/m2") for p in ("fp16", "int8") for b in (1, 4, 16) for c in (512, 2048)]
    df = pd.DataFrame(rows)
    df["predicted_tps"] = df["measured_tps"] * rng.uniform(0.9, 1.1, len(df))
    df["ci_lo"], df["ci_hi"] = df["measured_tps"] * 0.95, df["measured_tps"] * 1.05
    return df


def test_all_figure_functions_write_png_and_svg(tmp_path, synthetic):
    ceil = Ceilings(100e12, 1e12, "synthetic-test")
    made = []
    made += rp.roofline_plot(ceil, [{"ai": 2, "perf": 2e12, "group": "fp16"}, {"ai": 50, "perf": 5e13, "group": "int8"}], tmp_path, synthetic=True)
    made += tp.predicted_vs_measured(synthetic, tmp_path, synthetic=True)
    made += tp.throughput_vs_batch(synthetic, tmp_path, synthetic=True)
    made += tp.throughput_vs_context(synthetic, tmp_path, synthetic=True)
    made += tp.error_heatmap(synthetic, tmp_path, synthetic=True)
    made += tp.throughput_with_ci(synthetic, tmp_path, synthetic=True)
    made += tp.backend_comparison(synthetic.assign(config_label=synthetic.config_key.str[:8]), tmp_path, synthetic=True)
    q = pd.DataFrame({"kv_precision": ["fp16", "int8", "int4"], "kv_bytes": [100e6, 53e6, 28e6], "max_batch": [10, 19, 25],
                      "ppl_degradation_pct": [0, 0.4, 3.1], "kv_reduction_pct": [0, 47, 72], "source": "synthetic"})
    made += qp.precision_memory_bars(q, tmp_path, synthetic=True)
    made += qp.max_batch_bars(q, tmp_path, synthetic=True)
    made += qp.ppl_vs_memory(q, tmp_path, synthetic=True)
    made += qp.pareto_plot(q, pareto_front(q, ["max_batch"], ["ppl_degradation_pct"]), tmp_path, synthetic=True)
    vt = pd.DataFrame({"cv_A_naive": [19, 17, 21.0], "cv_B1_interleaved": [10, 9, 11.0], "cv_B2_filtered": [4, 5, 3.0], "cv_B3_robust": [3, 4, 3.0]})
    made += vp.variability_plot(vt, tmp_path, synthetic=True)
    tel = tmp_path / "t.jsonl"
    tel.write_text("\n".join(json.dumps({"t": 100 + i, "sm_clock_mhz": 1800 - i, "temperature_c": 60 + i}) for i in range(10)))
    made += vp.telemetry_timeseries(tel, tmp_path, synthetic=True)
    assert len(made) == 26 and all(p.exists() and p.stat().st_size > 500 for p in made)
    assert {p.suffix for p in made} == {".png", ".svg"}


def test_kv_memory_curve_uses_architecture(tmp_path, qwen05):
    paths = qp.kv_memory_vs_context(qwen05, 8, out_dir=tmp_path, synthetic=False)
    assert len(paths) == 2
