#!/usr/bin/env python3
"""Orchestrate all Tier-1 verification runs for paper_v021."""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_20_lm_timr_v3.train import run_lm_arm as run_lm_arm_v20  # noqa: E402
from experiments.v0_21_nextgen_ternary.tier1_audit import (  # noqa: E402
    audit_persistent_components,
    audit_sparse24_storage_and_latency,
    audit_training_phases,
    audit_training_timings_and_nvml,
)
from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    load_enwik8_splits,
    pick_device,
    run_lm_arm,
    save_result_json,
)

V21_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"
V20_DIR = REPO_ROOT / "results" / "v0_20_lm_timr_v3"
TIER1_DIR = V21_DIR / "tier1"


def _run_or_load(arm_id: str, fn) -> dict[str, Any]:
    out_path = TIER1_DIR / f"{arm_id}.json"
    if out_path.exists():
        print(f"[skip] {arm_id} -> {out_path}", flush=True)
        return json.loads(out_path.read_text())
    res = fn()
    save_result_json(res, out_dir=TIER1_DIR)
    return res


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value via numerical integration of the t-PDF."""
    t_abs = abs(float(t_stat))
    if df == 2:
        return 1.0 - t_abs / math.sqrt(t_abs * t_abs + 2.0)
    if df == 4:
        x = t_abs / math.sqrt(t_abs * t_abs + 4.0)
        return max(0.0, 1.0 - 0.5 * x * (3.0 - x * x))
    # Simpson's rule on [0, t_abs]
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


def _paired_ci95(diffs: list[float]) -> tuple[float, float, float, float, float, float]:
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    std_d = statistics.stdev(diffs)
    t_stat = mean_d / (std_d / math.sqrt(n))
    # Deterministic bootstrap CI (10,000 resamples)
    import numpy as np

    rng = np.random.default_rng(0)
    arr = np.asarray(diffs, dtype=np.float64)
    boots = rng.choice(arr, size=(10000, n), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p_val = _student_t_two_sided_p(t_stat, df=n - 1)
    return round(mean_d, 4), round(std_d, 4), round(t_stat, 3), round(p_val, 5), round(lo, 4), round(hi, 4)


def main() -> None:
    TIER1_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device("cuda")
    train_data, val_data, test_data = load_enwik8_splits()

    t_start = time.perf_counter()

    # 1. 5-seed core medium additions (seeds 2, 3 + seed-42 full-eval refs already in v20/v21)
    u1b_s2 = _run_or_load(
        "T1_med_unified_triton_s2",
        lambda: run_lm_arm(
            arm_id="T1_med_unified_triton_s2",
            size="medium",
            mode="unified_adafactor_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=True,
            residual_depth_init=True,
            full_eval=True,
            seed=2,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    u1b_s3 = _run_or_load(
        "T1_med_unified_triton_s3",
        lambda: run_lm_arm(
            arm_id="T1_med_unified_triton_s3",
            size="medium",
            mode="unified_adafactor_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=True,
            residual_depth_init=True,
            full_eval=True,
            seed=3,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    adamw_s2 = _run_or_load(
        "T1_med_bf16_adamw_s2",
        lambda: run_lm_arm(
            arm_id="T1_med_bf16_adamw_s2",
            size="medium",
            mode="bf16_adamw",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=8e-4,
            residual_depth_init=True,
            full_eval=True,
            seed=2,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    adamw_s3 = _run_or_load(
        "T1_med_bf16_adamw_s3",
        lambda: run_lm_arm(
            arm_id="T1_med_bf16_adamw_s3",
            size="medium",
            mode="bf16_adamw",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=8e-4,
            residual_depth_init=True,
            full_eval=True,
            seed=3,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    trms_s2 = _run_or_load(
        "T1_med_ternary_rms8bit_s2",
        lambda: run_lm_arm_v20(
            arm_id="T1_med_ternary_rms8bit_s2",
            size="medium",
            mode="ternary_rms8bit",
            clip_mode="per_layer",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=0.03,
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=2,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    trms_s3 = _run_or_load(
        "T1_med_ternary_rms8bit_s3",
        lambda: run_lm_arm_v20(
            arm_id="T1_med_ternary_rms8bit_s3",
            size="medium",
            mode="ternary_rms8bit",
            clip_mode="per_layer",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=0.03,
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=3,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    # 2. Mechanistic controls on medium (seed 42, 2,500 steps, full eval)
    bf16_adaf_4e4 = _run_or_load(
        "T1_med_bf16_adafactor_lr4e-4_s42",
        lambda: run_lm_arm(
            arm_id="T1_med_bf16_adafactor_lr4e-4_s42",
            size="medium",
            mode="bf16_adafactor",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=4e-4,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    bf16_adaf_8e4 = _run_or_load(
        "T1_med_bf16_adafactor_lr8e-4_s42",
        lambda: run_lm_arm(
            arm_id="T1_med_bf16_adafactor_lr8e-4_s42",
            size="medium",
            mode="bf16_adafactor",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=8e-4,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    det_rne = _run_or_load(
        "T1_med_unified_triton_det_rne_s42",
        lambda: run_lm_arm(
            arm_id="T1_med_unified_triton_det_rne_s42",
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
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )
    freeze_alpha = _run_or_load(
        "T1_med_unified_triton_freeze_alpha_s42",
        lambda: run_lm_arm(
            arm_id="T1_med_unified_triton_freeze_alpha_s42",
            size="medium",
            mode="unified_adafactor_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=True,
            freeze_alpha=True,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    # 3. Complete width table: small & large Unified-1B Triton (without int8_checkpoint)
    small_u1b = _run_or_load(
        "T1_small_unified_triton_s42",
        lambda: run_lm_arm(
            arm_id="T1_small_unified_triton_s42",
            size="small",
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
    large_u1b = _run_or_load(
        "T1_large_unified_triton_no_int8ckpt_s42",
        lambda: run_lm_arm(
            arm_id="T1_large_unified_triton_no_int8ckpt_s42",
            size="large",
            mode="unified_adafactor_z15",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            lr_main=0.03,
            use_triton=True,
            int8_checkpoint=False,
            residual_depth_init=True,
            full_eval=True,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        ),
    )

    # 4. Aggregate 5-seed summary
    v20_ms = json.loads((V20_DIR / "p1_med_multiseed_summary.json").read_text())["runs"]
    v20_by = {(r["mode"], int(r["seed"])): r for r in v20_ms}
    u1b_runs = {
        42: json.loads((V21_DIR / "P_med_adafactor_z15_triton_s42.json").read_text()),
        0: json.loads((V21_DIR / "P_med_adafactor_z15_triton_s0.json").read_text()),
        1: json.loads((V21_DIR / "P_med_adafactor_z15_triton_s1.json").read_text()),
        2: u1b_s2,
        3: u1b_s3,
    }
    adamw_runs = {
        42: v20_by[("bf16_adamw", 42)],
        0: v20_by[("bf16_adamw", 0)],
        1: v20_by[("bf16_adamw", 1)],
        2: adamw_s2,
        3: adamw_s3,
    }
    trms_runs = {
        42: v20_by[("ternary_rms8bit", 42)],
        0: v20_by[("ternary_rms8bit", 0)],
        1: v20_by[("ternary_rms8bit", 1)],
        2: trms_s2,
        3: trms_s3,
    }

    seeds = (42, 0, 1, 2, 3)

    def _agg(runs_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
        vals = [runs_map[s]["final_val_bpc"] for s in seeds]
        tests = [runs_map[s]["test_bpc"] for s in seeds]
        allocs = [runs_map[s]["peak_alloc_mib"] for s in seeds]
        resvs = [runs_map[s]["peak_reserved_mib"] for s in seeds]
        secs = [runs_map[s]["seconds"] for s in seeds]
        return {
            "seeds": list(seeds),
            "val_bpc_per_seed": vals,
            "test_bpc_per_seed": tests,
            "val_mean": round(statistics.mean(vals), 4),
            "val_std": round(statistics.stdev(vals), 4),
            "test_mean": round(statistics.mean(tests), 4),
            "test_std": round(statistics.stdev(tests), 4),
            "peak_alloc_mean": round(statistics.mean(allocs), 1),
            "peak_resv_mean": round(statistics.mean(resvs), 1),
            "time_mean": round(statistics.mean(secs), 1),
        }

    diff_vs_adamw = [u1b_runs[s]["final_val_bpc"] - adamw_runs[s]["final_val_bpc"] for s in seeds]
    diff_vs_trms = [u1b_runs[s]["final_val_bpc"] - trms_runs[s]["final_val_bpc"] for s in seeds]

    summary = {
        "multiseed_5": {
            "unified_1b_triton": _agg(u1b_runs),
            "bf16_adamw": _agg(adamw_runs),
            "ternary_rms8bit": _agg(trms_runs),
            "paired_u1b_vs_adamw": dict(
                zip(("mean", "std", "t", "p", "ci95_lo", "ci95_hi"), _paired_ci95(diff_vs_adamw))
            ),
            "paired_u1b_vs_trms": dict(
                zip(("mean", "std", "t", "p", "ci95_lo", "ci95_hi"), _paired_ci95(diff_vs_trms))
            ),
        },
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    (TIER1_DIR / "tier1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # 5. Systems audit (skip if already generated)
    audit_path = TIER1_DIR / "systems_audit.json"
    if not audit_path.exists():
        report = {
            "persistent_components": audit_persistent_components(device),
            "training_phases": audit_training_phases(device),
            "training_timings_and_nvml": audit_training_timings_and_nvml(device),
            "sparse24_audit": audit_sparse24_storage_and_latency(device),
        }
        audit_path.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
