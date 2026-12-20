#!/usr/bin/env python3
"""Orchestrate Tier-2 diagnostic GPU experiments and summary statistics for paper_v021."""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_21_nextgen_ternary.tier1_audit import OUT_PATH as _T1_OUT  # noqa: E402, F401
from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    load_enwik8_splits,
    pick_device,
    run_lm_arm,
    save_result_json,
)

V21_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"
V20_DIR = REPO_ROOT / "results" / "v0_20_lm_timr_v3"
TIER1_DIR = V21_DIR / "tier1"
TIER2_DIR = V21_DIR / "tier2"


def _run_or_load(arm_id: str, fn) -> dict[str, Any]:
    out_path = TIER2_DIR / f"{arm_id}.json"
    if out_path.exists():
        print(f"[skip] {arm_id} -> {out_path}", flush=True)
        return json.loads(out_path.read_text())
    res = fn()
    save_result_json(res, out_dir=TIER2_DIR)
    return res


def _student_t_two_sided_p(t_stat: float, df: float) -> float:
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    n_steps = 4000
    h = t_abs / n_steps
    coeff = math.gamma((df + 1.0) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))

    def _pdf(u: float) -> float:
        return coeff * ((1.0 + (u * u) / df) ** (-(df + 1.0) / 2.0))

    s = _pdf(0.0) + _pdf(t_abs)
    for i in range(1, n_steps):
        s += (4.0 if i % 2 == 1 else 2.0) * _pdf(i * h)
    cdf_half = (h / 3.0) * s
    return max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))


def _paired_and_welch(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    std_d = statistics.stdev(diffs)
    t_paired = mean_d / (std_d / math.sqrt(n))
    p_paired = _student_t_two_sided_p(t_paired, df=n - 1)

    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    na, nb = len(a), len(b)
    se_w = math.sqrt(va / na + vb / nb)
    t_welch = (ma - mb) / se_w
    df_w = ((va / na + vb / nb) ** 2) / (((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1))
    p_welch = _student_t_two_sided_p(t_welch, df=df_w)

    rng = np.random.default_rng(0)
    arr = np.asarray(diffs, dtype=np.float64)
    boots = rng.choice(arr, size=(10000, n), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "a_vals": [round(x, 4) for x in a],
        "b_vals": [round(x, 4) for x in b],
        "diffs": [round(d, 4) for d in diffs],
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "paired_t": round(t_paired, 3),
        "paired_p": round(p_paired, 6),
        "welch_t": round(t_welch, 3),
        "welch_df": round(df_w, 2),
        "welch_p": round(p_welch, 6),
        "boot_ci95": [round(lo, 4), round(hi, 4)],
    }


def _holm_adjust(p_items: list[tuple[str, float]]) -> dict[str, float]:
    ordered = sorted(p_items, key=lambda kv: kv[1])
    m = len(ordered)
    running_max = 0.0
    adjusted: dict[str, float] = {}
    for rank, (name, p_raw) in enumerate(ordered):
        adj = min(1.0, (m - rank) * p_raw)
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def main() -> None:
    TIER2_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = pick_device("auto")
    train_data, val_data, test_data = load_enwik8_splits()

    # 1. BF16+Adafactor+SR LR sweep on medium (seed 42, 2,500 steps, full eval)
    sweep_results: dict[str, dict[str, Any]] = {
        "4e-4": json.loads((TIER1_DIR / "T1_med_bf16_adafactor_lr4e-4_s42.json").read_text()),
        "8e-4": json.loads((TIER1_DIR / "T1_med_bf16_adafactor_lr8e-4_s42.json").read_text()),
    }
    for lr_str, lr_val in [("1e-3", 1e-3), ("2e-3", 2e-3), ("3e-3", 3e-3), ("5e-3", 5e-3)]:
        arm_id = f"T2_med_bf16_adafactor_lr{lr_str}_s42"
        sweep_results[lr_str] = _run_or_load(
            arm_id,
            lambda a=arm_id, lr=lr_val: run_lm_arm(
                arm_id=a,
                size="medium",
                mode="bf16_adafactor",
                steps=2500,
                warmup_steps=125,
                eval_every=500,
                lr_main=lr,
                residual_depth_init=True,
                full_eval=True,
                seed=42,
                device=device,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
            ),
        )

    best_lr_str = min(sweep_results, key=lambda k: sweep_results[k]["full_val_bpc"])
    best_lr_val = float(best_lr_str)
    print(f"[sweep] best BF16+Adafactor+SR lr={best_lr_str} (full_val={sweep_results[best_lr_str]['full_val_bpc']})", flush=True)

    # Multi-seed BF16+Adafactor+SR at best LR (seeds 0, 1 + existing 42 -> 3 seeds)
    bf16_af_seeds = {42: sweep_results[best_lr_str]}
    for s in (0, 1):
        arm_id = f"T2_med_bf16_adafactor_lr{best_lr_str}_s{s}"
        bf16_af_seeds[s] = _run_or_load(
            arm_id,
            lambda a=arm_id, sd=s, lr=best_lr_val: run_lm_arm(
                arm_id=a,
                size="medium",
                mode="bf16_adafactor",
                steps=2500,
                warmup_steps=125,
                eval_every=500,
                lr_main=lr,
                residual_depth_init=True,
                full_eval=True,
                seed=sd,
                device=device,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
            ),
        )

    # 2. Causal isolation controls (medium, seed 42, 2,500 steps, full eval)
    fp32_af_best = _run_or_load(
        f"T2_med_fp32_adafactor_lr{best_lr_str}_s42",
        lambda lr=best_lr_val, lrs=best_lr_str: run_lm_arm(
            arm_id=f"T2_med_fp32_adafactor_lr{lrs}_s42",
            size="medium",
            mode="fp32_adafactor",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=lr,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    int8_fp = _run_or_load(
        "T2_med_int8_fixedpoint_z15_s42",
        lambda: run_lm_arm(
            arm_id="T2_med_int8_fixedpoint_z15_s42",
            size="medium",
            mode="int8_fixedpoint_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=False,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    # 3. 3-seed paired deterministic RNE vs SR (seeds 42, 2, 3) with full_eval
    u1b_s42_full = _run_or_load(
        "T2_med_unified_triton_s42",
        lambda: run_lm_arm(
            arm_id="T2_med_unified_triton_s42",
            size="medium",
            mode="unified_adafactor_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=True,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    det_rne_runs = {
        42: json.loads((TIER1_DIR / "T1_med_unified_triton_det_rne_s42.json").read_text())
    }
    for s in (2, 3):
        arm_id = f"T2_med_unified_triton_det_rne_s{s}"
        det_rne_runs[s] = _run_or_load(
            arm_id,
            lambda a=arm_id, sd=s: run_lm_arm(
                arm_id=a,
                size="medium",
                mode="unified_adafactor_z15",
                steps=2500,
                warmup_steps=125,
                eval_every=500,
                lr_main=0.03,
                use_triton=True,
                deterministic_quant=True,
                residual_depth_init=True,
                full_eval=True,
                seed=sd,
                device=device,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
            ),
        )

    # 4. Small 10k dense Unified-1B in Triton (apples-to-apples vs Sparse 2:4 Triton)
    small_u1b_triton_10k = _run_or_load(
        "T2_small_unified_triton_10k_s42",
        lambda: run_lm_arm(
            arm_id="T2_small_unified_triton_10k_s42",
            size="small",
            mode="unified_adafactor_z15",
            steps=10000,
            warmup_steps=125,
            eval_every=1000,
            lr_main=0.03,
            use_triton=True,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    # Compile complete per-seed and statistical summary
    u1b_vals = [
        json.loads((V21_DIR / "P_med_adafactor_z15_triton_s42.json").read_text())["best_val_bpc"],
        json.loads((V21_DIR / "P_med_adafactor_z15_triton_s0.json").read_text())["best_val_bpc"],
        json.loads((V21_DIR / "P_med_adafactor_z15_triton_s1.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s2.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s3.json").read_text())["best_val_bpc"],
    ]
    adamw_vals = [
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_bf16_adamw_global_w125_lr0.0008_s42.json").read_text())["best_val_bpc"],
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_bf16_adamw_global_w125_lr0.0008_s0.json").read_text())["best_val_bpc"],
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_bf16_adamw_global_w125_lr0.0008_s1.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_bf16_adamw_s2.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_bf16_adamw_s3.json").read_text())["best_val_bpc"],
    ]
    trms_vals = [
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_ternary_rms8bit_per_layer_w125_lr0.03_s42.json").read_text())["best_val_bpc"],
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_ternary_rms8bit_per_layer_w125_lr0.03_s0.json").read_text())["best_val_bpc"],
        json.loads((V20_DIR / "p1/med_multiseed/P1_med_ternary_rms8bit_per_layer_w125_lr0.03_s1.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_ternary_rms8bit_s2.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_ternary_rms8bit_s3.json").read_text())["best_val_bpc"],
    ]

    st_u_vs_adamw = _paired_and_welch(u1b_vals, adamw_vals)
    st_u_vs_trms = _paired_and_welch(u1b_vals, trms_vals)
    af_best_vals = [bf16_af_seeds[s]["best_val_bpc"] for s in (42, 0, 1)]
    st_u_vs_af3 = _paired_and_welch(u1b_vals[:3], af_best_vals)

    holm_paired = _holm_adjust([
        ("u1b_vs_adamw", st_u_vs_adamw["paired_p"]),
        ("u1b_vs_trms", st_u_vs_trms["paired_p"]),
        ("u1b_vs_bf16_af3", st_u_vs_af3["paired_p"]),
    ])
    holm_welch = _holm_adjust([
        ("u1b_vs_adamw", st_u_vs_adamw["welch_p"]),
        ("u1b_vs_trms", st_u_vs_trms["welch_p"]),
        ("u1b_vs_bf16_af3", st_u_vs_af3["welch_p"]),
    ])

    # Paired SR vs RNE across seeds 42, 2, 3
    sr_full = [
        u1b_s42_full["full_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s2.json").read_text())["full_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s3.json").read_text())["full_val_bpc"],
    ]
    rne_full = [det_rne_runs[s]["full_val_bpc"] for s in (42, 2, 3)]
    sr_strided = [
        u1b_s42_full["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s2.json").read_text())["best_val_bpc"],
        json.loads((TIER1_DIR / "T1_med_unified_triton_s3.json").read_text())["best_val_bpc"],
    ]
    rne_strided = [det_rne_runs[s]["best_val_bpc"] for s in (42, 2, 3)]

    summary = {
        "bf16_adafactor_lr_sweep": {
            k: {
                "val_bpc": v["best_val_bpc"],
                "full_val_bpc": v["full_val_bpc"],
                "test_bpc": v["test_bpc"],
                "full_test_bpc": v["full_test_bpc"],
                "peak_alloc_mib": v["peak_alloc_mib"],
            }
            for k, v in sweep_results.items()
        },
        "best_bf16_af_lr": best_lr_str,
        "bf16_adafactor_3seed": {
            "seeds": [42, 0, 1],
            "val_per_seed": [bf16_af_seeds[s]["best_val_bpc"] for s in (42, 0, 1)],
            "full_val_per_seed": [bf16_af_seeds[s]["full_val_bpc"] for s in (42, 0, 1)],
            "test_per_seed": [bf16_af_seeds[s]["test_bpc"] for s in (42, 0, 1)],
            "full_test_per_seed": [bf16_af_seeds[s]["full_test_bpc"] for s in (42, 0, 1)],
            "val_mean": round(statistics.mean(af_best_vals), 4),
            "val_std": round(statistics.stdev(af_best_vals), 4),
            "full_val_mean": round(statistics.mean(bf16_af_seeds[s]["full_val_bpc"] for s in (42, 0, 1)), 4),
        },
        "causal_controls_s42": {
            "fp32_adafactor_best_lr": {
                "lr": best_lr_str,
                "val_bpc": fp32_af_best["best_val_bpc"],
                "full_val_bpc": fp32_af_best["full_val_bpc"],
                "test_bpc": fp32_af_best["test_bpc"],
                "full_test_bpc": fp32_af_best["full_test_bpc"],
                "peak_alloc_mib": fp32_af_best["peak_alloc_mib"],
            },
            "int8_fixedpoint_z15": {
                "lr": 0.03,
                "val_bpc": int8_fp["best_val_bpc"],
                "full_val_bpc": int8_fp["full_val_bpc"],
                "test_bpc": int8_fp["test_bpc"],
                "full_test_bpc": int8_fp["full_test_bpc"],
                "peak_alloc_mib": int8_fp["peak_alloc_mib"],
            },
        },
        "sr_vs_rne_3seed": {
            "seeds": [42, 2, 3],
            "strided": _paired_and_welch(sr_strided, rne_strided),
            "full_val": _paired_and_welch(sr_full, rne_full),
            "sr_flip_rates": [
                u1b_s42_full["final_dynamics"]["flip_rate"],
                json.loads((TIER1_DIR / "T1_med_unified_triton_s2.json").read_text())["final_dynamics"]["flip_rate"],
                json.loads((TIER1_DIR / "T1_med_unified_triton_s3.json").read_text())["final_dynamics"]["flip_rate"],
            ],
            "rne_flip_rates": [det_rne_runs[s]["final_dynamics"]["flip_rate"] for s in (42, 2, 3)],
        },
        "small_10k_triton": {
            "val_bpc": small_u1b_triton_10k["best_val_bpc"],
            "full_val_bpc": small_u1b_triton_10k["full_val_bpc"],
            "test_bpc": small_u1b_triton_10k["test_bpc"],
            "full_test_bpc": small_u1b_triton_10k["full_test_bpc"],
            "peak_alloc_mib": small_u1b_triton_10k["peak_alloc_mib"],
            "seconds": small_u1b_triton_10k["seconds"],
        },
        "multiseed_stats": {
            "u1b_vs_adamw_5s": st_u_vs_adamw,
            "u1b_vs_trms_5s": st_u_vs_trms,
            "u1b_vs_bf16_af_3s": st_u_vs_af3,
            "holm_paired_p": holm_paired,
            "holm_welch_p": holm_welch,
        },
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    (TIER2_DIR / "tier2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved tier2_summary.json", flush=True)


if __name__ == "__main__":
    main()
