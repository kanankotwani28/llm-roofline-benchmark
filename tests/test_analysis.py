import numpy as np
import pandas as pd
import pytest

from llm_roofline.analysis.protocols import aggregate_configs, variability_table
from llm_roofline.analysis.statistics import (
    bootstrap_ci,
    cv_pct,
    describe,
    iqr,
    mad,
    paired_bootstrap_ci,
    percentile_latency,
    robust_cv_pct,
)
from llm_roofline.analysis.throttling import HW_SLOWDOWN, SW_POWER_CAP, SW_THERMAL, ThrottleCriteria, classify_window
from llm_roofline.analysis.tradeoffs import capacity_improvement, marginal_gains, pareto_front, recommend_precision
from llm_roofline.analysis.validation import ape_pct, breakdown, error_summary
from llm_roofline.benchmarking.capacity_search import ProbeResult, search_max_batch
from llm_roofline.hardware.telemetry import decode_reasons


def test_cv_is_std_over_mean_not_variance():
    assert cv_pct([1, 2, 3]) == pytest.approx(50.0)  # std(ddof=1)=1, mean=2
    assert cv_pct([10, 10, 10]) == 0.0
    assert np.isnan(cv_pct([5]))


def test_dispersion_measures():
    x = [1, 2, 3, 4, 100]
    assert mad(x) == 1.0 and iqr(x) == 2.0
    assert robust_cv_pct(x) == pytest.approx(100 * 1.4826 / 3)
    d = describe(x)
    assert d["median"] == 3 and d["n"] == 5 and d["cv_pct"] > d["robust_cv_pct"]


def test_percentiles_withheld_for_small_samples():
    p = percentile_latency(list(range(7)))
    assert p["p50"] == 3 and p["p95"] is None and p["p99"] is None


def test_bootstrap_ci_properties():
    x = [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8]
    est, lo, hi = bootstrap_ci(x, np.median, n_boot=2000, seed=3)
    assert lo <= est <= hi and min(x) <= lo and hi <= max(x)
    assert bootstrap_ci(x, np.median, 2000, seed=3) == (est, lo, hi)  # seeded determinism
    assert bootstrap_ci([5.0] * 7, np.median, 500)[1:] == (5.0, 5.0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0])


def test_paired_bootstrap_ratio():
    base = [10, 11, 9, 10, 10, 12, 8]
    est, lo, hi = paired_bootstrap_ci(base, [2 * b for b in base], n_boot=1000)
    assert est == lo == hi == 2.0
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1, 2], [1, 2, 3])


def test_error_metrics():
    pred, meas = [110.0, 90.0, 100.0, 150.0], [100.0, 100.0, 100.0, 100.0]
    s = error_summary(pred, meas)
    assert s["mape"] == pytest.approx((10 + 10 + 0 + 50) / 4)
    assert s["median_ape"] == 10 and s["max_ape"] == 50
    assert s["frac_within_10"] == 0.75 and s["frac_within_13"] == 0.75 and s["frac_within_20"] == 0.75
    assert s["mae"] == pytest.approx(17.5)
    assert s["rmse"] == pytest.approx(np.sqrt((100 + 100 + 0 + 2500) / 4))
    # mean below 13% is a different claim from every point within 13%
    s2 = error_summary([100, 100, 100, 140], [100, 100, 100, 100])
    assert s2["mape"] < 13 and s2["frac_within_13"] < 1
    assert ape_pct([110], [100])[0] == pytest.approx(10)


def test_breakdown_groups():
    df = pd.DataFrame({"predicted_tps": [1, 2, 3, 4.0], "measured_tps": [1, 2, 3, 4.0], "model": list("aabb")})
    assert set(breakdown(df, "model")["model"]) == {"a", "b"}


# ---- throttling ------------------------------------------------------------------------
def test_throttle_classification():
    crit = ThrottleCriteria(reference_sm_clock_mhz=2000, max_clock_drop_frac=0.1)
    ok = {"n_samples": 10, "sm_clock_mean": 1950, "throttle_mask_union": 0, "foreign_procs_max": 0}
    assert classify_window(ok, crit).valid
    assert "sm_clock_drop" in classify_window({**ok, "sm_clock_mean": 1500}, crit).reasons[0]
    thermal = classify_window({**ok, "throttle_mask_union": SW_THERMAL}, crit)
    assert not thermal.valid and "clock_event:sw_thermal_slowdown" in thermal.reasons
    assert not classify_window({**ok, "throttle_mask_union": HW_SLOWDOWN}, crit).valid
    cap = classify_window({**ok, "throttle_mask_union": SW_POWER_CAP}, crit)
    assert cap.valid and cap.notes  # power cap is noted, not excluded, by default
    assert not classify_window({**ok, "throttle_mask_union": SW_POWER_CAP}, ThrottleCriteria(power_cap_is_invalid=True)).valid
    assert "foreign_gpu_processes:1" in classify_window({**ok, "foreign_procs_max": 1}, crit).reasons
    assert classify_window({"n_samples": 0}, crit).reasons == ["telemetry_missing"]
    assert decode_reasons(SW_THERMAL | HW_SLOWDOWN) == ["hw_slowdown", "sw_thermal_slowdown"]


def test_low_throughput_alone_is_not_throttling():
    # criteria take telemetry only; there is no throughput argument at all
    assert classify_window({"n_samples": 10, "sm_clock_mean": 2000, "throttle_mask_union": 0, "foreign_procs_max": 0},
                           ThrottleCriteria(reference_sm_clock_mhz=2000)).valid


# ---- capacity search -------------------------------------------------------------------
def make_probe(limit: int):
    return lambda b: ProbeResult(b, b <= limit, "ok" if b <= limit else "oom")


@pytest.mark.parametrize("limit", [1, 2, 7, 37, 64, 100])
def test_capacity_search_finds_threshold(limit):
    r = search_max_batch(make_probe(limit), limit=4096)
    assert r.max_batch == limit and r.first_failure == limit + 1
    assert len(r.history) <= 2 * (limit.bit_length() + 1) + 2  # logarithmic probe count


def test_capacity_search_edge_cases():
    assert search_max_batch(make_probe(0)).max_batch == 0
    r = search_max_batch(make_probe(10**9), limit=64)
    assert r.max_batch == 64 and r.hit_limit


# ---- tradeoffs -------------------------------------------------------------------------
TABLE = pd.DataFrame({"kv_precision": ["fp16", "int8", "int4"], "ppl_degradation_pct": [0.0, 0.4, 3.1],
                      "max_batch": [10, 19, 25], "decode_tps": [100.0, 95.0, 90.0], "kv_bytes": [100.0, 53.0, 28.0]})


def test_capacity_and_recommendation():
    assert capacity_improvement(10, 19) == 1.9
    assert recommend_precision(TABLE, 1.0)["choice"] == "int8"
    assert recommend_precision(TABLE, 5.0)["choice"] == "int4"
    assert recommend_precision(TABLE, 0.0)["choice"] == "fp16"
    assert recommend_precision(TABLE.iloc[1:], 0.1)["choice"] is None
    g = marginal_gains(TABLE)
    assert g.loc[1, "batch_gain_x"] == pytest.approx(25 / 19)


def test_pareto_front_removes_dominated():
    df = pd.DataFrame({"name": list("abc"), "q": [0.0, 1.0, 1.5], "b": [10, 20, 15]})
    front = pareto_front(df, maximize=["b"], minimize=["q"])
    assert list(front["name"]) == ["a", "b"]  # c is dominated by b


# ---- protocol aggregation --------------------------------------------------------------
def _runs(protocol, values, valid=None, key="k"):
    valid = valid if valid is not None else [True] * len(values)
    return pd.DataFrame({"config_key": key, "protocol": protocol, "status": "ok", "measured_tps": values, "valid": valid,
                         "exclusion_reason": [None if v else "clock_event:sw_thermal_slowdown" for v in valid],
                         "model": "m", "backend": "pytorch", "batch_size": 1, "input_len": 8, "output_len": 4,
                         "kv_precision": "fp16", "weight_precision": "fp16"})


def test_aggregate_reports_attempted_accepted_excluded():
    df = _runs("controlled", [100, 101, 99, 50, 100, 102, 98], [True, True, True, False, True, True, True])
    a = aggregate_configs(df, True, n_boot=200).iloc[0]
    assert (a.attempted, a.accepted, a.excluded) == (7, 6, 1) and "sw_thermal" in a.exclusion_reasons
    assert a.measured_tps == pytest.approx(100.0)
    assert aggregate_configs(df, False, n_boot=200).iloc[0].accepted == 7


def test_variability_table_separates_treatments():
    df = pd.concat([_runs("naive", [100, 80, 120, 90, 110, 70, 130]),
                    _runs("controlled", [100, 101, 99, 50, 100, 102, 98], [True, True, True, False, True, True, True])])
    vt = variability_table(df).iloc[0]
    assert vt.cv_A_naive > 10 and vt.cv_B2_filtered < 5 and vt.cv_B1_interleaved > vt.cv_B2_filtered
