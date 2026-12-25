#!/usr/bin/env python3
"""Phase 1B Orchestrator: 317M LR Edge Check, Idea B SR Fix, and 10k-Step 1,024 MiB Crossover.

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/run_phase1b.py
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
P1A_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1a"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram" / "phase1b"
SUMMARY_MD = REPO_ROOT / "results" / "v0_22_iso_vram" / "PHASE1B_RESULTS.md"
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
        f"lr={spec['lr_main']} steps={spec['steps']} micro={spec.get('micro_steps', 1)} "
        f"rne={spec.get('rne_switch_frac', -1.0)}) ===",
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


def render_summary(
    sweep_items: list[dict[str, Any]],
    best_u1b_lr: float,
    idea_b_items: list[dict[str, Any]],
    results_10k: dict[str, dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Phase 1B Results: LR Edge Check, Idea B SR Fix & 10k-Step `1,024 MiB` Crossover (`v0_22_iso_vram`)",
        "",
        "All runs train from scratch on `enwik8` (`V=256`, `seq_len=512`, `B_eff=8`, `grad_checkpoint=True`, `seed=42`).",
        "",
        "## 1. `unified_1b` `317.2M` 500-Step LR Sweep (Combined Phase 1A + 1B)",
        "",
        "| LR | Final Val BPC | Train Time (s) | Flip Rate | Sat Frac | Selected |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in sorted(sweep_items, key=lambda x: x["lr_main"]):
        dyn = r.get("final_dynamics", {})
        sel = "**BEST**" if float(r["lr_main"]) == float(best_u1b_lr) else ""
        lines.append(
            f"| `{r['lr_main']:.4g}` | {r['final_val_bpc']:.4f} | {r['train_elapsed_sec']:.1f} | "
            f"{dyn.get('flip_rate', '—')} | {dyn.get('residual_sat_frac', '—')} | {sel} |"
        )

    lines.extend(
        [
            "",
            "## 2. Idea B (`B_micro=2×4`) Mechanistic Verification (`2,500` steps)",
            "",
            "| Arm ID | Geom | Lin. Params | LR | Rounding | Strided Val | Full 5M Val | Full 5M Test | Train Time (s) | Final Flip | Sat Frac |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in idea_b_items:
        dyn = r.get("final_dynamics", {})
        rf = r.get("rne_switch_frac", -1.0)
        rnd = "SR" if rf < 0 else ("Det RNE" if rf == 0 else f"SR→RNE@{rf}")
        fv = f"{r['full_val_bpc']:.4f}" if r.get("full_val_bpc") is not None else "—"
        ft = f"{r['full_test_bpc']:.4f}" if r.get("full_test_bpc") is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['n_layers']}/{r['d_model']}/{r['n_heads']}` | "
            f"**{fmt_params(r['memory']['n_linear_params'])}** | `{r['lr_main']:.4g}` | {rnd} | "
            f"{r['final_val_bpc']:.4f} | **{fv}** | {ft} | {r['train_elapsed_sec']:.1f} | "
            f"{dyn.get('flip_rate', '—')} | {dyn.get('residual_sat_frac', '—')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Core `10,000`-Step (`40.96M` tokens) `1,024 MiB` Iso-VRAM Crossover",
            "",
            "| Arm ID | Mode | Geom | Lin. Params | LR | Alloc (MiB) | Strided Val | Full 5M Val | Test BPC | Full 5M Test | Train Time (s) | Flip Rate | Sat Frac |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    order_10k = [
        "P1B_10k_ref_unified_1b_sr_39m",
        "P1B_10k_1g_bf16_adamw_39m",
        "P1B_10k_1g_ternary_ste_39m",
        "P1B_10k_1g_bf16_adafactor_223m",
        "P1B_10k_1g_unified_1b_sr_317m",
        "P1B_10k_1g_unified_1b_srrne_317m",
    ]
    for aid in order_10k:
        r = results_10k.get(aid)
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
            f"**{fmt_params(r['memory']['n_linear_params'])}** | `{r['lr_main']:.4g}` | "
            f"{r['memory']['peak_alloc_mib']:.1f} | {r['final_val_bpc']:.4f} | **{fv}** | {tb} | {ft} | "
            f"{r['train_elapsed_sec']:.1f} | {fl} | {sf} |"
        )

    # Gain decomposition at 10k
    ref_u = results_10k.get("P1B_10k_ref_unified_1b_sr_39m")
    adam = results_10k.get("P1B_10k_1g_bf16_adamw_39m")
    u317 = results_10k.get("P1B_10k_1g_unified_1b_sr_317m")
    u317_srrne = results_10k.get("P1B_10k_1g_unified_1b_srrne_317m")
    af = results_10k.get("P1B_10k_1g_bf16_adafactor_223m")
    lines.extend(["", "## 4. 10k-Step Gain Decomposition (Full 5M Val BPC)", ""])
    if adam and ref_u and adam.get("full_val_bpc") and ref_u.get("full_val_bpc"):
        d = ref_u["full_val_bpc"] - adam["full_val_bpc"]
        lines.append(
            f"- **Equal-parameter (`39.8M`, 10k) (`Unified-1B` vs `BF16+AdamW`):** "
            f"{ref_u['full_val_bpc']:.4f} vs {adam['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if ref_u and u317 and ref_u.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - ref_u["full_val_bpc"]
        lines.append(
            f"- **Iso-VRAM scale-up (`39.8M → 317.2M`, `8.0×` params, 10k, SR):** "
            f"{u317['full_val_bpc']:.4f} vs {ref_u['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if adam and u317 and adam.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - adam["full_val_bpc"]
        lines.append(
            f"- **Net Iso-VRAM win (`Unified-1B 317.2M SR` vs `BF16+AdamW 39.8M`, 10k):** "
            f"{u317['full_val_bpc']:.4f} vs {adam['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if af and u317 and af.get("full_val_bpc") and u317.get("full_val_bpc"):
        d = u317["full_val_bpc"] - af["full_val_bpc"]
        lines.append(
            f"- **Net Iso-VRAM win (`Unified-1B 317.2M SR` vs `BF16+AF+SR 223.0M`, 10k):** "
            f"{u317['full_val_bpc']:.4f} vs {af['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )
    if u317 and u317_srrne and u317.get("full_val_bpc") and u317_srrne.get("full_val_bpc"):
        d = u317_srrne["full_val_bpc"] - u317["full_val_bpc"]
        lines.append(
            f"- **Idea A at 10k (`SR→RNE@0.7` vs `SR`, `317.2M`):** "
            f"{u317_srrne['full_val_bpc']:.4f} vs {u317['full_val_bpc']:.4f} (**{d:+.4f} BPC**)"
        )

    lines.extend(["", "## 5. Iso-Wall-Clock Snapshot at 10k Horizon", ""])
    targets: list[tuple[str, float]] = []
    if adam:
        targets.append(("BF16+AdamW 39.8M (10k)", float(adam["train_elapsed_sec"])))
    if af:
        targets.append(("BF16+AF+SR 223.0M (10k)", float(af["train_elapsed_sec"])))
    if targets:
        hdr = "| Arm ID | " + " | ".join(f"At {lbl} ({t:.0f}s)" for lbl, t in targets) + " |"
        sep = "|---|" + "|".join("---:" for _ in targets) + "|"
        lines.extend([hdr, sep])
        for aid in order_10k:
            r = results_10k.get(aid)
            if r is None:
                continue
            vals = [interp_bpc_at_time(r["history"], t) for _, t in targets]
            lines.append(f"| `{aid}` | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("*`*` indicates the arm finished all 10,000 steps before the target time.*")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Part 1: Load existing Phase 1A unified_1b 317M sweeps + run upper-edge points (0.05, 0.06)
    sweep_items: list[dict[str, Any]] = []
    for old_name in ("SW_unified_1b_317m_lr0.015.json", "SW_unified_1b_317m_lr0.03.json"):
        loaded = load_json_if_exists(P1A_DIR / old_name)
        if loaded is not None:
            sweep_items.append(loaded)

    for lr in (0.05, 0.06):
        spec = dict(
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
            rne_switch_frac=-1.0,
            full_eval=False,
        )
        sweep_items.append(run_arm_subprocess(spec, env=env))

    eligible = [
        r
        for r in sweep_items
        if (r.get("final_dynamics", {}).get("residual_sat_frac") or 0.0) < 0.05
    ]
    if not eligible:
        eligible = sweep_items
    best_u1b_lr = float(min(eligible, key=lambda r: r["final_val_bpc"])["lr_main"])
    print(f"\n  => Selected best unified_1b 317.2M LR: {best_u1b_lr}", flush=True)

    idea_b_items: list[dict[str, Any]] = []
    for old_name in ("P1A_1g_unified_1b_sr_317m.json", "P1A_1g_unified_1b_micro2_623m.json"):
        loaded = load_json_if_exists(P1A_DIR / old_name)
        if loaded is not None:
            idea_b_items.append(loaded)

    results_10k: dict[str, dict[str, Any]] = {}
    render_summary(sweep_items, best_u1b_lr, idea_b_items, results_10k)

    # Part 2: Idea B mechanistic fix (pure SR at micro_steps=4)
    m2_sr_spec = dict(
        arm_id="P1B_1g_unified_1b_micro2_sr_623m",
        mode="unified_1b",
        n_layers=22,
        d_model=1536,
        n_heads=24,
        steps=2500,
        batch_size=2,
        micro_steps=4,
        lr_main=best_u1b_lr,
        warmup_steps=125,
        eval_every=250,
        int8_checkpoint=True,
        rne_switch_frac=-1.0,
        full_eval=True,
    )
    idea_b_items.append(run_arm_subprocess(m2_sr_spec, env=env))
    render_summary(sweep_items, best_u1b_lr, idea_b_items, results_10k)

    if abs(best_u1b_lr - 0.03) > 1e-9:
        u317_best_spec = dict(
            arm_id="P1B_1g_unified_1b_bestlr_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=2500,
            batch_size=8,
            lr_main=best_u1b_lr,
            warmup_steps=125,
            eval_every=250,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        )
        idea_b_items.append(run_arm_subprocess(u317_best_spec, env=env))
        render_summary(sweep_items, best_u1b_lr, idea_b_items, results_10k)

    # Part 3: 10,000-step (40.96M tokens) 1,024 MiB Iso-VRAM Crossover
    specs_10k: list[dict[str, Any]] = [
        dict(
            arm_id="P1B_10k_1g_bf16_adamw_39m",
            mode="bf16_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=10000,
            batch_size=8,
            lr_main=6e-4,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1B_10k_ref_unified_1b_sr_39m",
            mode="unified_1b",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=10000,
            batch_size=8,
            lr_main=0.03,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1B_10k_1g_ternary_ste_39m",
            mode="ternary_ste_adamw",
            n_layers=10,
            d_model=576,
            n_heads=9,
            steps=10000,
            batch_size=8,
            lr_main=1.5e-3,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=False,
            full_eval=True,
        ),
        dict(
            arm_id="P1B_10k_1g_bf16_adafactor_223m",
            mode="bf16_adafactor",
            n_layers=14,
            d_model=1152,
            n_heads=18,
            steps=10000,
            batch_size=8,
            lr_main=2e-4,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=True,
            full_eval=True,
        ),
        dict(
            arm_id="P1B_10k_1g_unified_1b_sr_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=10000,
            batch_size=8,
            lr_main=best_u1b_lr,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=True,
            rne_switch_frac=-1.0,
            full_eval=True,
        ),
        dict(
            arm_id="P1B_10k_1g_unified_1b_srrne_317m",
            mode="unified_1b",
            n_layers=16,
            d_model=1280,
            n_heads=20,
            steps=10000,
            batch_size=8,
            lr_main=best_u1b_lr,
            warmup_steps=250,
            eval_every=1000,
            int8_checkpoint=True,
            rne_switch_frac=0.7,
            full_eval=True,
        ),
    ]

    for spec in specs_10k:
        res = run_arm_subprocess(spec, env=env)
        results_10k[spec["arm_id"]] = res
        render_summary(sweep_items, best_u1b_lr, idea_b_items, results_10k)

    print(f"\nPhase 1B complete. Summary written to {SUMMARY_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
