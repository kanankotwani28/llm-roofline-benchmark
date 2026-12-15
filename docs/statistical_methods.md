# Statistical methods

Code: `src/llm_roofline/analysis/statistics.py`.

* **CV (%)** = `100 · s / mean` with `s` the sample standard deviation (ddof = 1). It is a *relative* spread, not the variance. Robust analogue: `100 · 1.4826 · MAD / median`.
* **Bootstrap CI**: nonparametric percentile bootstrap, 10 000 resamples (default), seeded, 95 %. The resampling unit is the *run* (or the paired block) — never the tokens inside a run, which share GPU state and are not independent.
* **Paired improvement**: per-block ratio `treatment_i / baseline_i`, then the median with a bootstrap CI; pairs are resampled jointly.
* **Percentiles**: P95/P99 are withheld (`None`) below 20/100 samples; 7 repetitions cannot support tail percentiles.
* **Limitations with n = 7**: the bootstrap median can only take values in the observed range and has low discreteness resolution; percentile intervals under-cover for small n. Report them as descriptive uncertainty, and prefer more blocks when a decision hinges on the interval.
* **Error metrics**: APE, MAPE, median APE, MAE, RMSE, max APE, and shares within 10/13/20 %. "Mean error < 13 %" and "every point within 13 %" are different claims; both are reported.
* **Calibration hygiene**: seeded calibration/held-out split; the held-out error is the predictive one.
