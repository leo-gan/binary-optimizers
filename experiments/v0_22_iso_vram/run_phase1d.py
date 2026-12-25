#!/usr/bin/env python3
"""Phase 1D Orchestrator: Surgical 20k-Step LR + Cooldown Diagnostic on Unified-1B 317.2M.

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_phase1d.py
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
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1d"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "PHASE1D_RESULTS.md"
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


def fmt_params(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def last_2k_delta(history: list[dict[str, Any]]) -> str:
    by_step = {int(h["step"]): float(h["val_bpc"]) for h in history if "step" in h and "val_bpc" in h}
    if 18000 in by_step and 20000 in by_step:
        return f"{(by_step[20000] - by_step[18000]):+.4f}"
    return "—"


def render_summary(all_results: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Phase 1D Results: 20k-Step LR + Cooldown Diagnostic (`v0_22_iso_vram`)",
        "",
        "Comparing `P1D_20k_1g_unified_1b_lr015_min001_sr_317m` (`lr=0.015, min_ratio=0.01`, pure SR) against all Phase 1C 20k-step baselines (`enwik8`, `V=256`, `seq_len=512`, `B_eff=8`, `81.92M` tokens, `seed=42`).",
        "",
        "## 1. Side-by-Side 20k Comparison",
        "",
        "| Arm ID | Mode | Lin. Params | LR / Floor | Rounding | Alloc (MiB) | Strided Val | Full 5M Val | Full 5M Test | ΔBPC (18k→20k) | Train Time (s) | Flip Rate | Sat Frac |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        dyn = r.get("final_dynamics", {})
        min_r = r.get("lr_min_ratio", 0.1)
        rf = r.get("rne_switch_frac", -1.0)
        rnd = "SR" if rf < 0 else ("Det RNE" if rf == 0 else f"SR→RNE@{rf}")
        fv = f"{r['full_val_bpc']:.4f}" if r.get("full_val_bpc") is not None else "—"
        ft = f"{r['full_test_bpc']:.4f}" if r.get("full_test_bpc") is not None else "—"
        fl = f"{dyn.get('flip_rate')}" if dyn.get("flip_rate") is not None else "—"
        sf = f"{dyn.get('residual_sat_frac')}" if dyn.get("residual_sat_frac") is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | **{fmt_params(r['memory']['n_linear_params'])}** | "
            f"`{r['lr_main']:.4g}` / `{min_r}` | {rnd} | {r['memory']['peak_alloc_mib']:.1f} | "
            f"{r['final_val_bpc']:.4f} | **{fv}** | {ft} | {last_2k_delta(r['history'])} | "
            f"{r['train_elapsed_sec']:.1f} | {fl} | {sf} |"
        )

    by_id = {r["arm_id"]: r for r in all_results}
    p1d = by_id.get("P1D_20k_1g_unified_1b_lr015_min001_sr_317m")
    u317_c = by_id.get("P1C_20k_1g_unified_1b_srrne_317m")
    u39_c = by_id.get("P1C_20k_ref_unified_1b_srrne_39m")
    af_c = by_id.get("P1C_20k_1g_bf16_adafactor_223m")
    adam_c = by_id.get("P1C_20k_1g_bf16_adamw_39m")

    lines.extend(["", "## 2. Key Deltas vs. Phase 1C (Full 5M Val BPC)", ""])
    if p1d and u317_c and p1d.get("full_val_bpc") and u317_c.get("full_val_bpc"):
        d = p1d["full_val_bpc"] - u317_c["full_val_bpc"]
        lines.append(
            f"- **Schedule fix effect (`P1D lr=0.015/0.01 SR` vs `P1C lr=0.03/0.1 SR→RNE`, `317.2M`):** "
            f"{p1d['full_val_bpc']:.4f} vs {u317_c['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if p1d and u39_c and p1d.get("full_val_bpc") and u39_c.get("full_val_bpc"):
        d = p1d["full_val_bpc"] - u39_c["full_val_bpc"]
        lines.append(
            f"- **8× scale-up gain (`P1D 317.2M` vs `P1C 39.8M`):** "
            f"{p1d['full_val_bpc']:.4f} vs {u39_c['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if p1d and adam_c and p1d.get("full_val_bpc") and adam_c.get("full_val_bpc"):
        d = p1d["full_val_bpc"] - adam_c["full_val_bpc"]
        lines.append(
            f"- **vs. `BF16+AdamW 39.8M`:** {p1d['full_val_bpc']:.4f} vs {adam_c['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if p1d and af_c and p1d.get("full_val_bpc") and af_c.get("full_val_bpc"):
        d = p1d["full_val_bpc"] - af_c["full_val_bpc"]
        lines.append(
            f"- **vs. `BF16+Adafactor+SR 223.0M`:** {p1d['full_val_bpc']:.4f} vs {af_c['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )

    steps_grid = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
    lines.extend(["", "## 3. Strided Validation BPC Trajectory (`2k → 20k`)", ""])
    hdr = "| Arm ID | " + " | ".join(f"{s // 1000}k" for s in steps_grid) + " |"
    sep = "|---|" + "|".join("---:" for _ in steps_grid) + "|"
    lines.extend([hdr, sep])
    for r in all_results:
        by_step = {
            int(h["step"]): float(h["val_bpc"])
            for h in r["history"]
            if "step" in h and "val_bpc" in h
        }
        vals = [f"{by_step[s]:.4f}" if s in by_step else "—" for s in steps_grid]
        lines.append(f"| `{r['arm_id']}` | " + " | ".join(vals) + " |")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    baseline_names = (
        "P1C_20k_1g_bf16_adamw_39m.json",
        "P1C_20k_ref_unified_1b_srrne_39m.json",
        "P1C_20k_1g_ternary_ste_39m.json",
        "P1C_20k_1g_bf16_adafactor_223m.json",
        "P1C_20k_1g_unified_1b_srrne_317m.json",
    )
    all_results: list[dict[str, Any]] = []
    for name in baseline_names:
        p = P1C_DIR / name
        if p.exists():
            all_results.append(json.loads(p.read_text(encoding="utf-8")))

    spec = dict(
        arm_id="P1D_20k_1g_unified_1b_lr015_min001_sr_317m",
        mode="unified_1b",
        n_layers=16,
        d_model=1280,
        n_heads=20,
        steps=20000,
        batch_size=8,
        lr_main=0.015,
        lr_min_ratio=0.01,
        warmup_steps=500,
        eval_every=2000,
        int8_checkpoint=True,
        rne_switch_frac=-1.0,
        full_eval=True,
        seed=42,
    )
    p1d_res = run_arm_subprocess(spec, env=env)
    all_results.append(p1d_res)
    render_summary(all_results)

    print(f"\nPhase 1D complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
