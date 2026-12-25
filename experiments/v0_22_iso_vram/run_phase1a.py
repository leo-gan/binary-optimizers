#!/usr/bin/env python3
"""Phase 1A Orchestrator: 1,024 MiB Iso-VRAM LR Sweeps, Core Crossover & Idea A/B Screening.

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_phase1a.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1a"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "PHASE1A_RESULTS.md"
TRAIN_PY = EXP_DIR / "train.py"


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
        str(spec.get("micro_steps", 1)),
        "--seq-len",
        str(spec.get("seq_len", 512)),
        "--vocab-size",
        str(spec.get("vocab_size", 256)),
        "--lr-main",
        str(spec["lr_main"]),
        "--warmup-steps",
        str(spec["warmup_steps"]),
        "--eval-every",
        str(spec["eval_every"]),
        "--eval-batch-size",
        "8",
        "--rne-switch-frac",
        str(spec.get("rne_switch_frac", -1.0)),
        "--seed",
        str(spec.get("seed", 42)),
        "--out-json",
        str(out_json),
    ]
    if spec.get("int8_checkpoint", False):
        cmd.append("--int8-checkpoint")
    if spec.get("full_eval", False):
        cmd.append("--full-eval")

    print(f"\n=== Running {spec['arm_id']} ({spec['mode']} {spec['n_layers']}L/d{spec['d_model']} lr={spec['lr_main']} steps={spec['steps']}) ===", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed with exit code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def interp_bpc_at_time(history: list[dict[str, Any]], target_sec: float) -> str:
    """Linearly interpolate strided val_bpc at target train_elapsed_sec."""
    pts = [
        (float(h["train_elapsed_sec"]), float(h["val_bpc"]))
        for h in history
        if "train_elapsed_sec" in h and "val_bpc" in h
    ]
    if not pts:
        return "—"
    if target_sec > pts[-1][0]:
        return f"{pts[-1][1]:.4f}*"
    if target_sec <= pts[0][0]:
        return f"{pts[0][1]:.4f}"
    for i in range(1, len(pts)):
        t0, y0 = pts[i - 1]
        t1, y1 = pts[i]
        if t0 <= target_sec <= t1:
            if t1 <= t0:
                return f"{y1:.4f}"
            alpha = (target_sec - t0) / (t1 - t0)
            return f"{(y0 + alpha * (y1 - y0)):.4f}"
    return "—"


def fmt_params(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def render_summary(
    sweep_results: dict[str, list[dict[str, Any]]],
    best_lrs: dict[str, float],
    core_results: dict[str, dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Phase 1A Results: `1,024 MiB` Iso-VRAM Crossover & Idea A/B Screening (`v0_22_iso_vram`)",
        "",
        "All runs train from scratch on `enwik8` (`V=256`, `seq_len=512`, `B_eff=8`, `grad_checkpoint=True`, `seed=42`).",
        "",
        "## 1. 500-Step Width-LR Sweeps (Selected Optima)",
        "",
        "| Method | Geometry (`L/d/H`) | Lin. Params | LR | Final Val BPC | Train Time (s) | Selected |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for method, items in sweep_results.items():
        for r in sorted(items, key=lambda x: x["lr_main"]):
            sel = "**BEST**" if r["lr_main"] == best_lrs.get(method) else ""
            lines.append(
                f"| `{method}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
                f"{fmt_params(r['memory']['n_linear_params'])} | `{r['lr_main']:.4g}` | "
                f"{r['final_val_bpc']:.4f} | {r['train_elapsed_sec']:.1f} | {sel} |"
            )

    lines.extend(
        [
            "",
            "## 2. Core `1,024 MiB` Iso-VRAM Comparison (`2,500` steps = `10.24M` tokens)",
            "",
            "| Arm ID | Mode | Geom | Lin. Params | Alloc (MiB) | Strided Val | Full 5M Val | Test BPC | Full 5M Test | Train Time (s) | Flip Rate | Sat Frac |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    core_order = [
        "P1A_ref_unified_1b_39m",
        "P1A_1g_bf16_adamw_39m",
        "P1A_1g_ternary_ste_39m",
        "P1A_1g_bf16_adafactor_223m",
        "P1A_1g_unified_1b_sr_317m",
        "P1A_1g_unified_1b_srrne_317m",
        "P1A_1g_unified_1b_detrne_317m",
        "P1A_1g_unified_1b_micro2_623m",
    ]
    for aid in core_order:
        r = core_results.get(aid)
        if r is None:
            continue
        dyn = r.get("final_dynamics", {})
        fv = f"{r['full_val_bpc']:.4f}" if r.get("full_val_bpc") is not None else "—"
        ft = f"{r['full_test_bpc']:.4f}" if r.get("full_test_bpc") is not None else "—"
        tb = f"{r['test_bpc']:.4f}" if r.get("test_bpc") is not None else "—"
        fl = f"{dyn.get('flip_rate')}" if dyn.get("flip_rate") is not None else "—"
        sf = f"{dyn.get('residual_sat_frac')}" if dyn.get("residual_sat_frac") is not None else "—"
        lines.append(
            f"| `{aid}` | `{r['mode']}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
            f"**{fmt_params(r['memory']['n_linear_params'])}** | {r['memory']['peak_alloc_mib']:.1f} | "
            f"{r['final_val_bpc']:.4f} | **{fv}** | {tb} | {ft} | "
            f"{r['train_elapsed_sec']:.1f} | {fl} | {sf} |"
        )

    # Section 3: Decomposition summary
    ref_u = core_results.get("P1A_ref_unified_1b_39m")
    adam = core_results.get("P1A_1g_bf16_adamw_39m")
    u317 = core_results.get("P1A_1g_unified_1b_sr_317m")
    u623 = core_results.get("P1A_1g_unified_1b_micro2_623m")
    lines.extend(["", "## 3. Gain Decomposition (Full 5M Val BPC)", ""])
    if adam and ref_u and adam.get("full_val_bpc") and ref_u.get("full_val_bpc"):
        d_eq = ref_u["full_val_bpc"] - adam["full_val_bpc"]
        lines.append(
            f"- **Equal-parameter (`39.8M`) algorithmic effect (`Unified-1B` vs `BF16+AdamW`):** "
            f"{ref_u['full_val_bpc']:.4f} vs {adam['full_val_bpc']:.4f} (**{d_eq:+.4f} BPC**)"
        )
    if ref_u and u317 and ref_u.get("full_val_bpc") and u317.get("full_val_bpc"):
        d_scale = u317["full_val_bpc"] - ref_u["full_val_bpc"]
        lines.append(
            f"- **Iso-VRAM scale-up (`39.8M → 317.2M`, `8.0×` params, SR):** "
            f"{u317['full_val_bpc']:.4f} vs {ref_u['full_val_bpc']:.4f} (**{d_scale:+.4f} BPC**)"
        )
    if u317 and u623 and u317.get("full_val_bpc") and u623.get("full_val_bpc"):
        d_m2 = u623["full_val_bpc"] - u317["full_val_bpc"]
        lines.append(
            f"- **Idea B scale-up (`317.2M → 622.9M`, `B_micro=2×4`):** "
            f"{u623['full_val_bpc']:.4f} vs {u317['full_val_bpc']:.4f} (**{d_m2:+.4f} BPC**)"
        )

    # Section 4: Iso-wall-clock snapshot
    lines.extend(["", "## 4. Iso-Wall-Clock Snapshot (Strided Val BPC vs. Training Time)", ""])
    targets: list[tuple[str, float]] = []
    if adam:
        targets.append(("BF16+AdamW 39.8M (2.5k)", float(adam["train_elapsed_sec"])))
    af = core_results.get("P1A_1g_bf16_adafactor_223m")
    if af:
        targets.append(("BF16+AF+SR 223.0M (2.5k)", float(af["train_elapsed_sec"])))

    if targets:
        hdr = "| Arm ID | " + " | ".join(f"At {lbl} ({t:.0f}s)" for lbl, t in targets) + " |"
        sep = "|---|" + "|".join("---:" for _ in targets) + "|"
        lines.extend([hdr, sep])
        for aid in core_order:
            r = core_results.get(aid)
            if r is None:
                continue
            vals = [interp_bpc_at_time(r["history"], t) for _, t in targets]
            lines.append(f"| `{aid}` | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("*`*` indicates the arm finished all 2,500 steps before the target time.*")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    sweep_specs: dict[str, list[dict[str, Any]]] = {
        "bf16_adamw": [
            dict(
                arm_id=f"SW_bf16_adamw_39m_lr{lr}",
                mode="bf16_adamw",
                n_layers=10,
                d_model=576,
                n_heads=9,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=False,
                full_eval=False,
            )
            for lr in (4e-4, 6e-4, 8e-4)
        ],
        "ternary_ste_adamw": [
            dict(
                arm_id=f"SW_ternary_ste_39m_lr{lr}",
                mode="ternary_ste_adamw",
                n_layers=10,
                d_model=576,
                n_heads=9,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=False,
                full_eval=False,
            )
            for lr in (4e-4, 8e-4, 1.5e-3, 3e-3)
        ],
        "bf16_adafactor": [
            dict(
                arm_id=f"SW_bf16_af_223m_lr{lr}",
                mode="bf16_adafactor",
                n_layers=14,
                d_model=1152,
                n_heads=18,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=True,
                full_eval=False,
            )
            for lr in (1e-4, 2e-4, 4e-4, 8e-4)
        ],
        "unified_1b": [
            dict(
                arm_id=f"SW_unified_1b_317m_lr{lr}",
                mode="unified_1b",
                n_layers=16,
                d_model=1280,
                n_heads=20,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=True,
                full_eval=False,
            )
            for lr in (0.015, 0.03)
        ],
    }

    sweep_results: dict[str, list[dict[str, Any]]] = {}
    best_lrs: dict[str, float] = {}
    core_results: dict[str, dict[str, Any]] = {}

    for method, specs in sweep_specs.items():
        items: list[dict[str, Any]] = []
        for s in specs:
            items.append(run_arm_subprocess(s, env=env))
        sweep_results[method] = items
        best = min(items, key=lambda r: r["final_val_bpc"])
        best_lrs[method] = float(best["lr_main"])
        print(
            f"  => Best LR for {method}: {best_lrs[method]} (500-step val_bpc={best['final_val_bpc']:.4f})",
            flush=True,
        )
        render_summary(sweep_results, best_lrs, core_results)

    core_specs_pre_m2: list[dict[str, Any]] = [
        dict(
            arm_id="P1A_ref_unified_1b_39m",
            mode="unified_1b",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=2500,
            batch_size=8,
            lr_main=0.03,
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_bf16_adamw_39m",
            mode="bf16_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["bf16_adamw"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_ternary_ste_39m",
            mode="ternary_ste_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["ternary_ste_adamw"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_bf16_adafactor_223m",
            mode="bf16_adafactor",
            n_layers=14,
            d_model=1152,
            n_heads=18,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["bf16_adafactor"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_unified_1b_sr_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["unified_1b"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_unified_1b_srrne_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["unified_1b"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            rne_switch_frac=0.6,
            full_eval=True,
        ),
        dict(
            arm_id="P1A_1g_unified_1b_detrne_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=2500,
            batch_size=8,
            lr_main=best_lrs["unified_1b"],
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            rne_switch_frac=0.0,
            full_eval=True,
        ),
    ]

    for spec in core_specs_pre_m2:
        res = run_arm_subprocess(spec, env=env)
        core_results[spec["arm_id"]] = res
        render_summary(sweep_results, best_lrs, core_results)

    # Pick Idea A winner among arms 5-7 for the 622.9M Idea B run
    idea_a_candidates = [
        ("P1A_1g_unified_1b_sr_317m", -1.0),
        ("P1A_1g_unified_1b_srrne_317m", 0.6),
        ("P1A_1g_unified_1b_detrne_317m", 0.0),
    ]
    winner_id, winner_frac = min(
        idea_a_candidates,
        key=lambda pair: core_results[pair[0]].get("full_val_bpc") or core_results[pair[0]]["final_val_bpc"],
    )
    print(f"\n  => Idea A winner: {winner_id} (rne_switch_frac={winner_frac}) -> using for 622.9M micro2 run", flush=True)

    m2_spec = dict(
        arm_id="P1A_1g_unified_1b_micro2_623m",
        mode="unified_1b",
        n_layers=22,
        d_model=1536,
        n_heads=24,
        steps=2500,
        batch_size=2,
        micro_steps=4,
        lr_main=best_lrs["unified_1b"],
        warmup_steps=125,
        eval_every=250,
        int8_checkpoint=True,
        rne_switch_frac=winner_frac,
        full_eval=True,
    )
    core_results[m2_spec["arm_id"]] = run_arm_subprocess(m2_spec, env=env)
    render_summary(sweep_results, best_lrs, core_results)

    print(f"\nPhase 1A complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
