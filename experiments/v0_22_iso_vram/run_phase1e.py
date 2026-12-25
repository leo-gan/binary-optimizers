#!/usr/bin/env python3
"""Phase 1E Orchestrator: Well-Fitted 640 MiB 20k-Step Tier + Apples-to-Apples 39.8M Control.

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_phase1e.py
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
P1C_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1c"
P1D_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1d"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1e"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "PHASE1E_RESULTS.md"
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
        "--lr-min-ratio",
        str(spec.get("lr_min_ratio", 0.1)),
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

    print(
        f"\n=== Running {spec['arm_id']} ({spec['mode']} {spec['n_layers']}L/d{spec['d_model']} "
        f"lr={spec['lr_main']} min_ratio={spec.get('lr_min_ratio', 0.1)} "
        f"steps={spec['steps']} rne={spec.get('rne_switch_frac', -1.0)}) ===",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed with exit code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def fmt_params(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def last_2k_delta(history: list[dict[str, Any]]) -> str:
    by_step = {int(h["step"]): float(h["val_bpc"]) for h in history if "step" in h and "val_bpc" in h}
    if 18000 in by_step and 20000 in by_step:
        return f"{(by_step[20000] - by_step[18000]):+.4f}"
    return "—"


def render_summary(
    sweep_results: dict[str, list[dict[str, Any]]],
    best_lrs: dict[str, float],
    results_20k: dict[str, dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Phase 1E Results: Well-Fitted `640 MiB` 20k-Step Tier & 2-Tier Scaling Law (`v0_22_iso_vram`)",
        "",
        "All runs train from scratch on `enwik8` (`V=256`, `seq_len=512`, `B_eff=8`, `20,000` steps = `81.92M` tokens = `0.91` epochs, `warmup=500`, `grad_checkpoint=True`, `seed=42`).",
        "",
        "## 1. Verified `640 MiB` Probe Ceilings (`eff = reserved + 160 <= 640 MiB`)",
        "",
        "| Method | Geometry (`L/d/H`) | Lin. Params | Alloc (MiB) | Resv (MiB) | Eff (MiB) | Tok/Param @ 20k |",
        "|---|---|---:|---:|---:|---:|---:|",
        "| `bf16_adamw` (`BF16-ckpt`) | `8/384/6` | **14.2M** | 342.8 | 396.0 | 556.0 | 5.78 |",
        "| `ternary_ste_adamw` (`BF16-ckpt`) | `8/384/6` | **14.2M** | 342.8 | 396.0 | 556.0 | 5.78 |",
        "| `bf16_adafactor` (`INT8-ckpt`) | `12/768/12` | **84.9M** | 433.1 | 470.0 | 630.0 | 0.96 |",
        "| `unified_1b` (`INT8-ckpt`) | `12/896/14` | **117.0M** | 428.0 | 470.0 | 630.0 | 0.70 |",
        "",
        "## 2. 500-Step LR Sweeps at `640 MiB` Geometries",
        "",
        "| Method | Geometry | Lin. Params | LR | Final Val BPC | Train Time (s) | Selected |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for method, items in sweep_results.items():
        for r in sorted(items, key=lambda x: x["lr_main"]):
            sel = "**BEST**" if float(r["lr_main"]) == float(best_lrs.get(method, -1.0)) else ""
            lines.append(
                f"| `{method}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
                f"{fmt_params(r['memory']['n_linear_params'])} | `{r['lr_main']:.4g}` | "
                f"{r['final_val_bpc']:.4f} | {r['train_elapsed_sec']:.1f} | {sel} |"
            )

    order_640 = [
        "P1E_20k_640m_bf16_adamw",
        "P1E_20k_640m_ternary_ste",
        "P1E_20k_ref_unified_1b_lr015_small",
        "P1E_20k_ref_unified_1b_lr015_39m",
        "P1E_20k_640m_bf16_adafactor",
        "P1E_20k_640m_unified_1b_lr015",
    ]
    lines.extend(
        [
            "",
            "## 3. Phase 1E `20,000`-Step Runs (`640 MiB` Tier + `39.8M` Phase 1D Control)",
            "",
            "| Arm ID | Mode | Geom | Lin. Params | Tok/Param | LR / Floor | Alloc (MiB) | Strided Val | Full 5M Val | Full 5M Test | ΔBPC (18k→20k) | Train Time (s) | Flip Rate | Sat Frac |",
            "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for aid in order_640:
        r = results_20k.get(aid)
        if r is None:
            continue
        dyn = r.get("final_dynamics", {})
        n_lin = int(r["memory"]["n_linear_params"])
        tpp = float(r["tokens"]) / max(1, n_lin)
        fv = f"{r['full_val_bpc']:.4f}" if r.get("full_val_bpc") is not None else "—"
        ft = f"{r['full_test_bpc']:.4f}" if r.get("full_test_bpc") is not None else "—"
        fl = f"{dyn.get('flip_rate')}" if dyn.get("flip_rate") is not None else "—"
        sf = f"{dyn.get('residual_sat_frac')}" if dyn.get("residual_sat_frac") is not None else "—"
        lines.append(
            f"| `{aid}` | `{r['mode']}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
            f"**{fmt_params(n_lin)}** | {tpp:.2f} | `{r['lr_main']:.4g}`/`{r.get('lr_min_ratio', 0.1)}` | "
            f"{r['memory']['peak_alloc_mib']:.1f} | {r['final_val_bpc']:.4f} | **{fv}** | {ft} | "
            f"{last_2k_delta(r['history'])} | {r['train_elapsed_sec']:.1f} | {fl} | {sf} |"
        )

    # Section 4: Unified 2-Tier Scaling Law Table (combining 1E + 1C + 1D)
    p1c_adam = load_json_if_exists(P1C_DIR / "P1C_20k_1g_bf16_adamw_39m.json")
    p1c_ste = load_json_if_exists(P1C_DIR / "P1C_20k_1g_ternary_ste_39m.json")
    p1c_af = load_json_if_exists(P1C_DIR / "P1C_20k_1g_bf16_adafactor_223m.json")
    p1d_u317 = load_json_if_exists(P1D_DIR / "P1D_20k_1g_unified_1b_lr015_min001_sr_317m.json")

    lines.extend(
        [
            "",
            "## 4. Unified 2-Tier Iso-VRAM Scaling Law (`640 MiB` → `1,024 MiB`, `20k` Steps, Full 5M Val)",
            "",
            "| VRAM Cap | `BF16+AdamW` | `Ternary STE` | `Unified-1B` (eq. param) | `Unified-1B` (max-VRAM, `0.015/0.01 SR`) | `BF16+Adafactor+SR` | Eq-Param Gain | Scale-Up Gain | Net vs AdamW | Net vs AF+SR |",
            "|---:|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )

    def _cell(r: dict[str, Any] | None) -> str:
        if r is None or r.get("full_val_bpc") is None:
            return "—"
        return f"{fmt_params(int(r['memory']['n_linear_params']))} → **{r['full_val_bpc']:.4f}**"

    def _diff(a: dict[str, Any] | None, b: dict[str, Any] | None) -> str:
        if a and b and a.get("full_val_bpc") is not None and b.get("full_val_bpc") is not None:
            return f"**{(a['full_val_bpc'] - b['full_val_bpc']):+.4f}**"
        return "—"

    r640_adam = results_20k.get("P1E_20k_640m_bf16_adamw")
    r640_ste = results_20k.get("P1E_20k_640m_ternary_ste")
    r640_u_eq = results_20k.get("P1E_20k_ref_unified_1b_lr015_small")
    r640_u_max = results_20k.get("P1E_20k_640m_unified_1b_lr015")
    r640_af = results_20k.get("P1E_20k_640m_bf16_adafactor")
    r1g_u_eq = results_20k.get("P1E_20k_ref_unified_1b_lr015_39m")

    lines.append(
        f"| **640 MiB** | {_cell(r640_adam)} | {_cell(r640_ste)} | {_cell(r640_u_eq)} | "
        f"{_cell(r640_u_max)} | {_cell(r640_af)} | {_diff(r640_u_eq, r640_adam)} | "
        f"{_diff(r640_u_max, r640_u_eq)} | {_diff(r640_u_max, r640_adam)} | {_diff(r640_u_max, r640_af)} |"
    )
    lines.append(
        f"| **1,024 MiB** | {_cell(p1c_adam)} | {_cell(p1c_ste)} | {_cell(r1g_u_eq)} | "
        f"{_cell(p1d_u317)} | {_cell(p1c_af)} | {_diff(r1g_u_eq, p1c_adam)} | "
        f"{_diff(p1d_u317, r1g_u_eq)} | {_diff(p1d_u317, p1c_adam)} | {_diff(p1d_u317, p1c_af)} |"
    )

    steps_grid = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
    lines.extend(["", "## 5. Strided Validation BPC Trajectory (`2k → 20k`)", ""])
    hdr = "| Arm ID | " + " | ".join(f"{s // 1000}k" for s in steps_grid) + " |"
    sep = "|---|" + "|".join("---:" for _ in steps_grid) + "|"
    lines.extend([hdr, sep])
    for aid in order_640:
        r = results_20k.get(aid)
        if r is None:
            continue
        by_step = {
            int(h["step"]): float(h["val_bpc"])
            for h in r["history"]
            if "step" in h and "val_bpc" in h
        }
        vals = [f"{by_step[s]:.4f}" if s in by_step else "—" for s in steps_grid]
        lines.append(f"| `{aid}` | " + " | ".join(vals) + " |")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    sweep_specs: dict[str, list[dict[str, Any]]] = {
        "bf16_adamw": [
            dict(
                arm_id=f"SW1E_bf16_adamw_14m_lr{lr}",
                mode="bf16_adamw",
                n_layers=8,
                d_model=384,
                n_heads=6,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=False,
                full_eval=False,
            )
            for lr in (6e-4, 1e-3, 1.5e-3)
        ],
        "ternary_ste_adamw": [
            dict(
                arm_id=f"SW1E_ternary_ste_14m_lr{lr}",
                mode="ternary_ste_adamw",
                n_layers=8,
                d_model=384,
                n_heads=6,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=False,
                full_eval=False,
            )
            for lr in (1e-3, 1.5e-3, 2.5e-3)
        ],
        "bf16_adafactor": [
            dict(
                arm_id=f"SW1E_bf16_af_85m_lr{lr}",
                mode="bf16_adafactor",
                n_layers=12,
                d_model=768,
                n_heads=12,
                steps=500,
                batch_size=8,
                lr_main=lr,
                warmup_steps=25,
                eval_every=250,
                int8_checkpoint=True,
                full_eval=False,
            )
            for lr in (2e-4, 4e-4, 6e-4)
        ],
    }

    sweep_results: dict[str, list[dict[str, Any]]] = {}
    best_lrs: dict[str, float] = {}
    results_20k: dict[str, dict[str, Any]] = {}

    for method, specs in sweep_specs.items():
        items = [run_arm_subprocess(s, env=env) for s in specs]
        sweep_results[method] = items
        best = min(items, key=lambda r: r["final_val_bpc"])
        best_lrs[method] = float(best["lr_main"])
        print(
            f"  => Best LR for {method}: {best_lrs[method]} (500-step val_bpc={best['final_val_bpc']:.4f})",
            flush=True,
        )
        render_summary(sweep_results, best_lrs, results_20k)

    specs_20k: list[dict[str, Any]] = [
        dict(
            arm_id="P1E_20k_640m_bf16_adamw",
            mode="bf16_adamw",
            n_layers=8,
            d_model=384,
            n_heads=6,
            steps=20000,
            batch_size=8,
            lr_main=best_lrs["bf16_adamw"],
            lr_min_ratio=0.1,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1E_20k_640m_ternary_ste",
            mode="ternary_ste_adamw",
            n_layers=8,
            d_model=384,
            n_heads=6,
            steps=20000,
            batch_size=8,
            lr_main=best_lrs["ternary_ste_adamw"],
            lr_min_ratio=0.1,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1E_20k_ref_unified_1b_lr015_small",
            mode="unified_1b",
            n_layers=8,
            d_model=384,
            n_heads=6,
            steps=20000,
            batch_size=8,
            lr_main=0.015,
            lr_min_ratio=0.01,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1E_20k_ref_unified_1b_lr015_39m",
            mode="unified_1b",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=20000,
            batch_size=8,
            lr_main=0.015,
            lr_min_ratio=0.01,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1E_20k_640m_bf16_adafactor",
            mode="bf16_adafactor",
            n_layers=12,
            d_model=768,
            n_heads=12,
            steps=20000,
            batch_size=8,
            lr_main=best_lrs["bf16_adafactor"],
            lr_min_ratio=0.1,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            full_eval=True,
        ),
        dict(
            arm_id="P1E_20k_640m_unified_1b_lr015",
            mode="unified_1b",
            n_layers=12,
            d_model=896,
            n_heads=14,
            steps=20000,
            batch_size=8,
            lr_main=0.015,
            lr_min_ratio=0.01,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
    ]

    for spec in specs_20k:
        res = run_arm_subprocess(spec, env=env)
        results_20k[spec["arm_id"]] = res
        render_summary(sweep_results, best_lrs, results_20k)

    print(f"\nPhase 1E complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
