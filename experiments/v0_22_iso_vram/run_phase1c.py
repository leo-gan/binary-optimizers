#!/usr/bin/env python3
"""Phase 1C Orchestrator: Option B — 20,000-Step 1,024 MiB Iso-VRAM Crossover (5 Arms).

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_phase1c.py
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
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1c"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "PHASE1C_RESULTS.md"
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

    print(
        f"\n=== Running {spec['arm_id']} ({spec['mode']} {spec['n_layers']}L/d{spec['d_model']} "
        f"lr={spec['lr_main']} steps={spec['steps']} rne={spec.get('rne_switch_frac', -1.0)}) ===",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed with exit code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def interp_bpc_at_time(history: list[dict[str, Any]], target_sec: float) -> str:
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


def last_2k_delta(history: list[dict[str, Any]]) -> str:
    by_step = {int(h["step"]): float(h["val_bpc"]) for h in history if "step" in h and "val_bpc" in h}
    if 18000 in by_step and 20000 in by_step:
        return f"{(by_step[20000] - by_step[18000]):+.4f}"
    return "—"


def render_summary(results_20k: dict[str, dict[str, Any]]) -> None:
    order_20k = [
        "P1C_20k_1g_bf16_adamw_39m",
        "P1C_20k_ref_unified_1b_srrne_39m",
        "P1C_20k_1g_ternary_ste_39m",
        "P1C_20k_1g_bf16_adafactor_223m",
        "P1C_20k_1g_unified_1b_srrne_317m",
    ]

    lines: list[str] = [
        "# Phase 1C Results: 20,000-Step `1,024 MiB` Iso-VRAM Crossover (`v0_22_iso_vram`)",
        "",
        "All runs train from scratch on `enwik8` (`V=256`, `seq_len=512`, `B_eff=8`, `20,000` steps = `81.92M` tokens = `0.91` epochs, `warmup=500`, `grad_checkpoint=True`, `seed=42`).",
        "",
        "## 1. Core 20k-Step `1,024 MiB` Iso-VRAM Comparison",
        "",
        "| Arm ID | Mode | Geom | Lin. Params | Tok/Param | Alloc (MiB) | Strided Val | Full 5M Val | Full 5M Test | ΔBPC (18k→20k) | Train Time (s) | Flip Rate | Sat Frac |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid in order_20k:
        r = results_20k.get(aid)
        if r is None:
            continue
        dyn = r.get("final_dynamics", {})
        n_lin = int(r["memory"]["n_linear_params"])
        tok_per_p = float(r["tokens"]) / max(1, n_lin)
        fv = f"{r['full_val_bpc']:.4f}" if r.get("full_val_bpc") is not None else "—"
        ft = f"{r['full_test_bpc']:.4f}" if r.get("full_test_bpc") is not None else "—"
        fl = f"{dyn.get('flip_rate')}" if dyn.get("flip_rate") is not None else "—"
        sf = f"{dyn.get('residual_sat_frac')}" if dyn.get("residual_sat_frac") is not None else "—"
        lines.append(
            f"| `{aid}` | `{r['mode']}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
            f"**{fmt_params(n_lin)}** | {tok_per_p:.2f} | {r['memory']['peak_alloc_mib']:.1f} | "
            f"{r['final_val_bpc']:.4f} | **{fv}** | {ft} | {last_2k_delta(r['history'])} | "
            f"{r['train_elapsed_sec']:.1f} | {fl} | {sf} |"
        )

    # Section 2: Gain decomposition
    adam = results_20k.get("P1C_20k_1g_bf16_adamw_39m")
    ste = results_20k.get("P1C_20k_1g_ternary_ste_39m")
    ref_u = results_20k.get("P1C_20k_ref_unified_1b_srrne_39m")
    af = results_20k.get("P1C_20k_1g_bf16_adafactor_223m")
    u317 = results_20k.get("P1C_20k_1g_unified_1b_srrne_317m")

    lines.extend(["", "## 2. 20k-Step Gain Decomposition (Full 5M Val BPC)", ""])
    if adam and ref_u and adam.get("full_val_bpc") and ref_u.get("full_val_bpc"):
        d = ref_u["full_val_bpc"] - adam["full_val_bpc"]
        lines.append(
            f"- **Equal-parameter (`39.8M`, 20k) (`Unified-1B` vs `BF16+AdamW`):** "
            f"{ref_u['full_val_bpc']:.4f} vs {adam['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if ref_u and u317 and ref_u.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - ref_u["full_val_bpc"]
        lines.append(
            f"- **Iso-VRAM scale-up (`39.8M → 317.2M`, `8.0×` params, 20k):** "
            f"{u317['full_val_bpc']:.4f} vs {ref_u['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if adam and u317 and adam.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - adam["full_val_bpc"]
        lines.append(
            f"- **Net Iso-VRAM win (`Unified-1B 317.2M` vs `BF16+AdamW 39.8M`, 20k):** "
            f"{u317['full_val_bpc']:.4f} vs {adam['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if ste and u317 and ste.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - ste["full_val_bpc"]
        lines.append(
            f"- **Net Iso-VRAM win (`Unified-1B 317.2M` vs `Ternary STE 39.8M`, 20k):** "
            f"{u317['full_val_bpc']:.4f} vs {ste['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if af and u317 and af.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - af["full_val_bpc"]
        lines.append(
            f"- **Net Iso-VRAM comparison (`Unified-1B 317.2M` vs `BF16+AF+SR 223.0M`, 20k):** "
            f"{u317['full_val_bpc']:.4f} vs {af['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )

    # Section 3: Trajectory table
    steps_grid = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
    lines.extend(["", "## 3. Strided Validation BPC Trajectory (`2k → 20k`)", ""])
    hdr = "| Arm ID | " + " | ".join(f"{s // 1000}k" for s in steps_grid) + " |"
    sep = "|---|" + "|".join("---:" for _ in steps_grid) + "|"
    lines.extend([hdr, sep])
    for aid in order_20k:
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

    # Section 4: Iso-wall-clock snapshot
    lines.extend(["", "## 4. Iso-Wall-Clock Snapshot at 20k Horizon", ""])
    targets: list[tuple[str, float]] = []
    if adam:
        targets.append(("BF16+AdamW 39.8M (20k)", float(adam["train_elapsed_sec"])))
    if af:
        targets.append(("BF16+AF+SR 223.0M (20k)", float(af["train_elapsed_sec"])))
    if targets:
        hdr_t = "| Arm ID | " + " | ".join(f"At {lbl} ({t:.0f}s)" for lbl, t in targets) + " |"
        sep_t = "|---|" + "|".join("---:" for _ in targets) + "|"
        lines.extend([hdr_t, sep_t])
        for aid in order_20k:
            r = results_20k.get(aid)
            if r is None:
                continue
            vals = [interp_bpc_at_time(r["history"], t) for _, t in targets]
            lines.append(f"| `{aid}` | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("*`*` indicates the arm finished all 20,000 steps before the target time.*")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    specs_20k: list[dict[str, Any]] = [
        dict(
            arm_id="P1C_20k_1g_bf16_adamw_39m",
            mode="bf16_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=20000,
            batch_size=8,
            lr_main=6e-4,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1C_20k_ref_unified_1b_srrne_39m",
            mode="unified_1b",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=20000,
            batch_size=8,
            lr_main=0.03,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            rne_switch_frac=0.75,
            full_eval=True,
        ),
        dict(
            arm_id="P1C_20k_1g_ternary_ste_39m",
            mode="ternary_ste_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=20000,
            batch_size=8,
            lr_main=1.5e-3,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1C_20k_1g_bf16_adafactor_223m",
            mode="bf16_adafactor",
            n_layers=14,
            d_model=1152,
            n_heads=18,
            steps=20000,
            batch_size=8,
            lr_main=2e-4,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            full_eval=True,
        ),
        dict(
            arm_id="P1C_20k_1g_unified_1b_srrne_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=20000,
            batch_size=8,
            lr_main=0.03,
            warmup_steps=500,
            eval_every=2000,
            int8_checkpoint=True,
            rne_switch_frac=0.75,
            full_eval=True,
        ),
    ]

    results_20k: dict[str, dict[str, Any]] = {}
    for spec in specs_20k:
        res = run_arm_subprocess(spec, env=env)
        results_20k[spec["arm_id"]] = res
        render_summary(results_20k)

    print(f"\nPhase 1C complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
