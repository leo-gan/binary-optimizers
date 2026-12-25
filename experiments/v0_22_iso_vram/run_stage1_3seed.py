#!/usr/bin/env python3
"""Stage 1 Orchestrator: 3-Seed 640 MiB enwik8 Confirmation & Statistical Audit (v0.22).

Reuses seed 42 from results/v0_22_iso_vram/phase1e/, runs seeds 0 & 1 for all 5 arms
(20,000 steps = 81.92M tokens), computes paired & Welch t-tests with Holm-Bonferroni
corrections and 10,000-resample bootstrap 95% CIs (pure Python, zero scipy dep).

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_stage1_3seed.py
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
P1E_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1e"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "stage1_3seed"
STATS_JSON = REPO_ROOT / "results" / "v0_22_iso_vram" / "stage1_3seed_stats.json"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "STAGE1_3SEED_RESULTS.md"
TRAIN_PY = EXP_DIR / "train.py"


def student_t_two_sided_p(t_stat: float, df: float, *, n_intervals: int = 2000) -> float:
    """Exact-precision two-sided Student-t p-value via trig-substituted Simpson quadrature."""
    if df <= 0.0:
        return 1.0
    t_abs = abs(float(t_stat))
    if not math.isfinite(t_abs):
        return 0.0
    if t_abs == 0.0:
        return 1.0
    if abs(df - 2.0) < 1e-9:
        return max(0.0, min(1.0, 1.0 - t_abs / math.sqrt(t_abs * t_abs + 2.0)))

    theta0 = math.atan(t_abs / math.sqrt(df))
    theta1 = 0.5 * math.pi
    n = n_intervals if n_intervals % 2 == 0 else n_intervals + 1
    h = (theta1 - theta0) / n
    exp_p = df - 1.0

    def _f(th: float) -> float:
        c = math.cos(th)
        if c <= 0.0:
            return 0.0 if exp_p > 0.0 else 1.0
        return math.pow(c, exp_p)

    acc = _f(theta0) + _f(theta1)
    for i in range(1, n):
        w = 4.0 if (i % 2 == 1) else 2.0
        acc += w * _f(theta0 + i * h)
    integral = (h / 3.0) * acc
    coeff = 2.0 * math.exp(
        math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi)
    )
    return max(0.0, min(1.0, coeff * integral))


def mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    mu = sum(vals) / n
    if n == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return mu, math.sqrt(var)


def paired_t_test(a: list[float], b: list[float]) -> dict[str, float]:
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired_t_test requires equal-length lists with >= 2 elements")
    diffs = [x - y for x, y in zip(a, b)]
    mu, sd = mean_std(diffs)
    df = float(len(diffs) - 1)
    if sd == 0.0:
        t_stat = 0.0 if mu == 0.0 else math.copysign(float("inf"), mu)
    else:
        t_stat = mu / (sd / math.sqrt(len(diffs)))
    return {
        "n": float(len(diffs)),
        "mean_diff": mu,
        "std_diff": sd,
        "t_stat": t_stat,
        "df": df,
        "p_val": student_t_two_sided_p(t_stat, df),
    }


def welch_t_test(a: list[float], b: list[float]) -> dict[str, float]:
    if len(a) < 2 or len(b) < 2:
        raise ValueError("welch_t_test requires >= 2 elements per group")
    ma, sa = mean_std(a)
    mb, sb = mean_std(b)
    va = (sa * sa) / len(a)
    vb = (sb * sb) / len(b)
    denom = va + vb
    if denom == 0.0:
        t_stat = 0.0 if (ma - mb) == 0.0 else math.copysign(float("inf"), ma - mb)
        df = float(len(a) + len(b) - 2)
    else:
        t_stat = (ma - mb) / math.sqrt(denom)
        df_num = denom * denom
        df_den = ((va * va) / (len(a) - 1)) + ((vb * vb) / (len(b) - 1))
        df = df_num / df_den if df_den > 0.0 else float(len(a) + len(b) - 2)
    return {
        "mean_diff": ma - mb,
        "t_stat": t_stat,
        "df": df,
        "p_val": student_t_two_sided_p(t_stat, df),
    }


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ci(
    diffs: list[float], *, n_resamples: int = 10000, seed: int = 0
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    return means[lo_idx], means[hi_idx]


def run_arm_subprocess(spec: dict[str, Any], *, env: dict[str, str]) -> dict[str, Any]:
    out_json = RESULTS_DIR / f"{spec['arm_id']}.json"
    if out_json.exists():
        print(f"[SKIP] {spec['arm_id']} (already exists: {out_json.name})", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        str(TRAIN_PY),
        "--arm-id",
        spec["arm_id"],
        "--mode",
        spec["mode"],
        "--n-layers",
        str(spec["n_layers"]),
        "--d-model",
        str(spec["d_model"]),
        "--n-heads",
        str(spec["n_heads"]),
        "--steps",
        str(spec["steps"]),
        "--batch-size",
        str(spec["batch_size"]),
        "--micro-steps",
        "1",
        "--seq-len",
        "512",
        "--vocab-size",
        "256",
        "--lr-main",
        str(spec["lr_main"]),
        "--lr-min-ratio",
        str(spec["lr_min_ratio"]),
        "--warmup-steps",
        "500",
        "--eval-every",
        "2000",
        "--eval-batch-size",
        "8",
        "--rne-switch-frac",
        "-1.0",
        "--seed",
        str(spec["seed"]),
        "--full-eval",
        "--out-json",
        str(out_json),
    ]
    if spec.get("int8_checkpoint", False):
        cmd.append("--int8-checkpoint")

    print(
        f"\n=== Running {spec['arm_id']} ({spec['mode']} {spec['n_layers']}L/d{spec['d_model']} "
        f"lr={spec['lr_main']} min_ratio={spec['lr_min_ratio']} seed={spec['seed']}) ===",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed with exit code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def arm_catalog() -> list[dict[str, Any]]:
    return [
        {
            "key": "bf16_adamw_14m",
            "label": "BF16+AdamW (14.2M)",
            "mode": "bf16_adamw",
            "n_layers": 8,
            "d_model": 384,
            "n_heads": 6,
            "lr_main": 1e-3,
            "lr_min_ratio": 0.1,
            "int8_checkpoint": False,
            "seed42_json": P1E_DIR / "P1E_20k_640m_bf16_adamw.json",
        },
        {
            "key": "ternary_ste_14m",
            "label": "Ternary STE+AdamW (14.2M)",
            "mode": "ternary_ste_adamw",
            "n_layers": 8,
            "d_model": 384,
            "n_heads": 6,
            "lr_main": 1e-3,
            "lr_min_ratio": 0.1,
            "int8_checkpoint": False,
            "seed42_json": P1E_DIR / "P1E_20k_640m_ternary_ste.json",
        },
        {
            "key": "unified_1b_eq_14m",
            "label": "Unified-1B eq-param (14.2M)",
            "mode": "unified_1b",
            "n_layers": 8,
            "d_model": 384,
            "n_heads": 6,
            "lr_main": 0.015,
            "lr_min_ratio": 0.01,
            "int8_checkpoint": True,
            "seed42_json": P1E_DIR / "P1E_20k_ref_unified_1b_lr015_small.json",
        },
        {
            "key": "bf16_adafactor_85m",
            "label": "BF16+Adafactor+SR (84.9M)",
            "mode": "bf16_adafactor",
            "n_layers": 12,
            "d_model": 768,
            "n_heads": 12,
            "lr_main": 2e-4,
            "lr_min_ratio": 0.1,
            "int8_checkpoint": True,
            "seed42_json": P1E_DIR / "P1E_20k_640m_bf16_adafactor.json",
        },
        {
            "key": "unified_1b_max_117m",
            "label": "Unified-1B max-VRAM (117.0M)",
            "mode": "unified_1b",
            "n_layers": 12,
            "d_model": 896,
            "n_heads": 14,
            "lr_main": 0.015,
            "lr_min_ratio": 0.01,
            "int8_checkpoint": True,
            "seed42_json": P1E_DIR / "P1E_20k_640m_unified_1b_lr015.json",
        },
    ]


def compute_stats_and_render(
    catalog: list[dict[str, Any]],
    by_key_seed: dict[str, dict[int, dict[str, Any]]],
) -> None:
    seeds_all = [42, 0, 1]
    stats_out: dict[str, Any] = {"seeds": seeds_all, "groups": {}, "comparisons": {}}

    lines: list[str] = [
        "# Stage 1 Results: 3-Seed `640 MiB` `enwik8` Confirmation (`v0_22_iso_vram`)",
        "",
        "All runs: `enwik8` (`V=256`, `seq_len=512`, `B=8`, `20,000` steps = `81.92M` tokens = `0.91` epochs, `warmup=500`, `grad_checkpoint=True`). Seed `42` reused from Phase 1E; seeds `0` and `1` executed in Stage 1.",
        "",
        "## 1. Per-Seed Full 5M Validation (Test) BPC",
        "",
        "| Method | Seed 42 | Seed 0 | Seed 1 | Mean ± Std (Full Val) | Mean ± Std (Full Test) | Alloc (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for entry in catalog:
        key = entry["key"]
        smap = by_key_seed.get(key, {})
        cells = []
        fvals: list[float] = []
        ftests: list[float] = []
        allocs: list[float] = []
        for s in seeds_all:
            r = smap.get(s)
            if r is None:
                cells.append("—")
            else:
                fv = float(r["full_val_bpc"])
                ft = float(r["full_test_bpc"])
                cells.append(f"{fv:.4f} ({ft:.4f})")
                fvals.append(fv)
                ftests.append(ft)
                allocs.append(float(r["memory"]["peak_alloc_mib"]))
        if fvals:
            mu_v, sd_v = mean_std(fvals)
            mu_t, sd_t = mean_std(ftests)
            v_str = f"**{mu_v:.4f} ± {sd_v:.4f}**" if len(fvals) > 1 else f"**{mu_v:.4f}**"
            t_str = f"{mu_t:.4f} ± {sd_t:.4f}" if len(ftests) > 1 else f"{mu_t:.4f}"
            al_str = f"{sum(allocs)/len(allocs):.1f}"
            stats_out["groups"][key] = {
                "n": len(fvals),
                "full_val_mean": round(mu_v, 6),
                "full_val_std": round(sd_v, 6),
                "full_test_mean": round(mu_t, 6),
                "full_test_std": round(sd_t, 6),
                "per_seed_val": {str(s): smap[s]["full_val_bpc"] for s in seeds_all if s in smap},
                "per_seed_test": {str(s): smap[s]["full_test_bpc"] for s in seeds_all if s in smap},
            }
        else:
            v_str = t_str = al_str = "—"
        lines.append(f"| {entry['label']} | {cells[0]} | {cells[1]} | {cells[2]} | {v_str} | {t_str} | {al_str} |")

    # Statistical comparisons: unified_1b_max_117m vs each baseline
    target_key = "unified_1b_max_117m"
    comp_keys = [
        ("bf16_adamw_14m", "vs. `BF16+AdamW (14.2M)`"),
        ("ternary_ste_14m", "vs. `Ternary STE (14.2M)`"),
        ("unified_1b_eq_14m", "vs. `Unified-1B eq-param (14.2M)` (pure 8.26× scale-up)"),
        ("bf16_adafactor_85m", "vs. `BF16+Adafactor+SR (84.9M)` (iso-VRAM parity)"),
    ]

    for metric_field, metric_title in (("full_val_bpc", "Full 5M Val BPC"), ("full_test_bpc", "Full 5M Test BPC")):
        paired_p_list: list[float] = []
        welch_p_list: list[float] = []
        raw_rows: list[dict[str, Any]] = []
        for bkey, label in comp_keys:
            ts = [s for s in seeds_all if s in by_key_seed.get(target_key, {}) and s in by_key_seed.get(bkey, {})]
            if len(ts) < 2:
                continue
            a = [float(by_key_seed[target_key][s][metric_field]) for s in ts]
            b = [float(by_key_seed[bkey][s][metric_field]) for s in ts]
            pt = paired_t_test(a, b)
            wt = welch_t_test(a, b)
            ci_lo, ci_hi = bootstrap_ci([x - y for x, y in zip(a, b)], n_resamples=10000, seed=42)
            paired_p_list.append(pt["p_val"])
            welch_p_list.append(wt["p_val"])
            raw_rows.append(
                {
                    "baseline": bkey,
                    "label": label,
                    "seeds": ts,
                    "paired": pt,
                    "welch": wt,
                    "boot_ci95": [ci_lo, ci_hi],
                }
            )
        if not raw_rows:
            continue
        p_holm = holm_bonferroni(paired_p_list)
        w_holm = holm_bonferroni(welch_p_list)
        for row, ph, wh in zip(raw_rows, p_holm, w_holm):
            row["paired"]["p_holm"] = ph
            row["welch"]["p_holm"] = wh

        stats_out["comparisons"][metric_field] = raw_rows
        lines.extend(
            [
                "",
                f"## 2. Statistical Inference — `Unified-1B (117.0M)` on {metric_title}",
                "",
                "| Comparison | n | Mean Diff ± Std | Paired $t$ (Holm $p$) | Welch $t$ (Holm $p$) | Bootstrap 95% CI |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in raw_rows:
            pt = row["paired"]
            wt = row["welch"]
            lo, hi = row["boot_ci95"]
            lines.append(
                f"| {row['label']} | {int(pt['n'])} | **{pt['mean_diff']:+.4f} ± {pt['std_diff']:.4f}** | "
                f"{pt['t_stat']:.3f} ({pt['p_holm']:.4g}) | {wt['t_stat']:.3f} ({wt['p_holm']:.4g}) | "
                f"`[{lo:+.4f}, {hi:+.4f}]` |"
            )

    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    catalog = arm_catalog()
    by_key_seed: dict[str, dict[int, dict[str, Any]]] = {}

    for entry in catalog:
        smap: dict[int, dict[str, Any]] = {}
        p42 = entry["seed42_json"]
        if p42.exists():
            smap[42] = json.loads(p42.read_text(encoding="utf-8"))
        by_key_seed[entry["key"]] = smap

    compute_stats_and_render(catalog, by_key_seed)

    # Run seeds 0 and 1, fastest arm to slowest arm
    for entry in catalog:
        for seed in (0, 1):
            spec = {
                "arm_id": f"S1_640m_{entry['key']}_s{seed}",
                "mode": entry["mode"],
                "n_layers": entry["n_layers"],
                "d_model": entry["d_model"],
                "n_heads": entry["n_heads"],
                "steps": 20000,
                "batch_size": 8,
                "lr_main": entry["lr_main"],
                "lr_min_ratio": entry["lr_min_ratio"],
                "int8_checkpoint": entry["int8_checkpoint"],
                "seed": seed,
            }
            res = run_arm_subprocess(spec, env=env)
            by_key_seed[entry["key"]][seed] = res
            compute_stats_and_render(catalog, by_key_seed)

    print(f"\nStage 1 complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
