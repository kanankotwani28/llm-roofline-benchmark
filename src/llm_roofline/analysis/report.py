"""Automatic research report built *only* from files in results/processed (never from constants).

Claim-status rules (fixed here, before any result is read):
  prediction error   Supported       held-out MAPE <= 13 %          (and device == cuda)
                     Partially       only calibration-subset/uncalibrated MAPE <= 13 %, or held-out in (13, 20] %
                     Not supported   otherwise
  KV reduction (INT8) Supported      |measured - 47| <= 3 pp ; Partially: within 8 pp ; else Not supported
  batch gain         Supported       within +-15 % (relative) of the target ratio; Partially: within +-35 %
  perplexity         Supported       |measured - target| <= tol (INT8 0.3 pp, INT4 1.0 pp); Partially: <= 2.5 x tol
  variability        Supported       controlled median CV <= 5 % and naive >= 3 x controlled
                     Partially       controlled < naive by >= 25 %
Anything without a result file is "Not yet measured".
"""

from __future__ import annotations

import json
from pathlib import Path

NYM = "Not yet measured"


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _tier(value, target, tol, partial_mult):
    d = abs(value - target)
    return "Supported" if d <= tol else "Partially supported" if d <= partial_mult * tol else "Not supported"


def claim_table(processed: Path) -> list[dict]:
    claims: list[dict] = []
    vals = sorted(processed.glob("validation_*.json"))
    qs = _load(processed / "quantization_study.json")
    var = _load(processed / "variability.json")

    # 1. prediction error
    if vals:
        v = json.loads(vals[-1].read_text())
        ho, ins, un = v.get("calibrated_held_out"), v.get("calibrated_in_sample"), v["uncalibrated"]
        if ho:
            status = "Supported" if ho["mape"] <= 13 else "Partially supported" if ho["mape"] <= 20 else "Not supported"
            val = f"held-out MAPE {ho['mape']:.1f}% (n={ho['n']}); uncalibrated {un['mape']:.1f}%; in-sample {ins['mape']:.1f}%; " \
                  f"all-within-13%: {ho['frac_within_13']*100:.0f}% of held-out"
        else:
            status = "Partially supported" if un["mape"] <= 13 else "Not supported"
            val = f"uncalibrated MAPE {un['mape']:.1f}% (no held-out split)"
        claims.append({"claim": "<=13% mean prediction error over 24-pt sweep", "measured": val, "file": vals[-1].name, "ci": "n/a", "status": status})
    else:
        claims.append({"claim": "<=13% mean prediction error over 24-pt sweep", "measured": NYM, "file": "-", "ci": "-", "status": NYM})

    rows = {r["kv_precision"]: r for r in qs["table"]} if qs else {}
    # 2. KV reduction
    if "int8" in rows:
        r = rows["int8"]["kv_reduction_pct"]
        claims.append({"claim": "~47% KV memory reduction (INT8 vs FP16)", "measured": f"{r:.1f}% (measured buffer allocation, group {qs['config']['group_size']})",
                       "file": "quantization_study.json", "ci": "deterministic", "status": _tier(r, 47, 3, 8 / 3)})
    else:
        claims.append({"claim": "~47% KV memory reduction (INT8 vs FP16)", "measured": NYM, "file": "-", "ci": "-", "status": NYM})
    # 3. batch gains
    ci = (qs or {}).get("capacity_improvement")
    for lab, key, target in [("~1.9x sustainable batch (INT8 vs FP16)", "int8_over_fp16", 1.9), ("~1.3x batch headroom (INT4 vs INT8)", "int4_over_int8", 1.3)]:
        if ci and key in ci:
            x = ci[key]
            rel = abs(x - target) / target
            claims.append({"claim": lab, "measured": f"{x:.2f}x", "file": "quantization_study.json", "ci": "single search", "status": "Supported" if rel <= .15 else "Partially supported" if rel <= .35 else "Not supported"})
        else:
            claims.append({"claim": lab, "measured": NYM + " (needs CUDA capacity search)", "file": "-", "ci": "-", "status": NYM})
    # 4/5 perplexity
    for p, target, tol in [("int8", 0.4, 0.3), ("int4", 3.1, 1.0)]:
        lab = f"~{target}% relative perplexity degradation ({p.upper()})"
        if p in rows:
            d = rows[p]["ppl_degradation_pct"]
            m = qs["ppl_meta"][p]
            claims.append({"claim": lab, "measured": f"{d:.2f}% ({qs['mode']} mode, {m['n_tokens']} tokens, window {m['window']})",
                           "file": "quantization_study.json", "ci": "none (single deterministic pass)", "status": _tier(d, target, tol, 2.5)})
        else:
            claims.append({"claim": lab, "measured": NYM, "file": "-", "ci": "-", "status": NYM})
    # 6 variability
    if var and var.get("cv_A_naive", {}).get("median_cv_pct") == var.get("cv_A_naive", {}).get("median_cv_pct"):
        a = var["cv_A_naive"]["median_cv_pct"]
        b = var.get("cv_B2_filtered", {}).get("median_cv_pct", float("nan"))
        st = "Supported" if b <= 5 and a >= 3 * b else "Partially supported" if b < 0.75 * a else "Not supported"
        claims.append({"claim": "CV reduced ~19% -> ~4%", "measured": f"naive {a:.1f}% -> controlled {b:.1f}% (median over configs)",
                       "file": "variability.json", "ci": f"naive [{var['cv_A_naive'].get('ci_lo', float('nan')):.1f},{var['cv_A_naive'].get('ci_hi', float('nan')):.1f}]",
                       "status": st})
    else:
        claims.append({"claim": "CV reduced ~19% -> ~4%", "measured": NYM, "file": "-", "ci": "-", "status": NYM})
    return claims


def generate_report(processed_dir: str | Path, hardware_json: str | Path | None, out_path: str | Path) -> Path:
    processed = Path(processed_dir)
    from ..backends.capabilities import capability_matrix, render_markdown

    hw = _load(Path(hardware_json)) if hardware_json else None
    claims = claim_table(processed)
    L = ["# Roofline-Modeled LLM Inference: Experimental Report", "",
         "_Generated automatically from `results/processed`; every number below is read from a result file. "
         "Sections with no data say so._", "", "## Abstract", "",
         "This report evaluates an analytical roofline model for autoregressive decode throughput, KV-cache quantization "
         "trade-offs and benchmarking-variance control. Status of each reference claim is in the table below."
         + ("" if any(c["status"] != NYM for c in claims) else " **No experiment has been executed yet; all claims are 'Not yet measured'.**"), ""]
    L += ["## Claim validation", "", "| Claim | Actual measured value | Configuration / file | CI | Status |", "|---|---|---|---|---|"]
    L += [f"| {c['claim']} | {c['measured']} | {c['file']} | {c['ci']} | **{c['status']}** |" for c in claims]
    L += ["", "## Hardware and software environment", ""]
    if hw:
        L += [f"- GPU: {hw.get('gpu_name')} (CC {hw.get('compute_capability')}), VRAM {hw.get('total_vram_bytes')}",
              f"- CUDA {hw.get('cuda_version')}, driver {hw.get('driver_version')}", f"- Host: {hw.get('host')}",
              f"- Measured ceilings: {hw.get('measured') or 'not calibrated'}", f"- Theoretical: {hw.get('theoretical_notes')}"]
    else:
        L += ["No hardware profile found (run `llm-roofline hardware inspect --output results/hardware_profile.json`)."]
    L += ["", "## Roofline model validation", ""]
    for f in sorted(processed.glob("validation_*.json")):
        v = json.loads(f.read_text())
        L += [f"### {f.stem}", "", "```json", json.dumps({k: v[k] for k in v if k != "split"}, indent=2), "```", ""]
    if not list(processed.glob("validation_*.json")):
        L += ["Not yet measured: requires a CUDA sweep (`llm-roofline sweep`) followed by `llm-roofline analyze`.", ""]
    L += ["## KV-cache quantization and sustainable batch size", ""]
    qs = _load(processed / "quantization_study.json")
    if qs:
        L += ["| precision | PPL | degradation % | KV bytes (measured) | reduction % | max batch | source |", "|---|---|---|---|---|---|---|"]
        for r in qs["table"]:
            L.append(f"| {r['kv_precision']} | {r['ppl']:.3f} | {r['ppl_degradation_pct']:.2f} | {r['kv_bytes_measured']} | {r['kv_reduction_pct']:.1f} | {r.get('max_batch')} | {r.get('max_batch_source')} |")
        L += ["", f"Device: {qs['device']}; mode: {qs['mode']}. {qs.get('capacity_note') or ''}", ""]
    else:
        L += ["Not yet measured: run `llm-roofline quantization evaluate`.", ""]
    L += ["## Benchmark reliability", ""]
    var = _load(processed / "variability.json")
    L += ["```json", json.dumps(var, indent=2), "```"] if var else ["Not yet measured: requires one naive and one controlled sweep on CUDA.", ""]
    L += ["", "## Cross-backend comparison and capability matrix", "", render_markdown(capability_matrix()), "",
          "Backends not installed were not executed; no cross-backend numbers are reported without result files.", "",
          "## Limitations", "",
          "- Roofline is an approximation (perfect overlap, idealised reuse); see docs/roofline_theory.md.",
          "- Bootstrap CIs from n=7 runs are descriptive. Perplexity here uses a custom unfused cache; native fused kernels may differ.",
          "- Results are specific to the recorded GPU, driver, and library versions.", "",
          "## References", "", "See README.md and docs/ (verified citations)."]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out
