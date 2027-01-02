#!/usr/bin/env python3
"""Rev2 Phase 2 Orchestrator: FineWeb-Edu V=32,000 2x2 + beta2^(1/4) Diagnostic Sprint.

Runs 7 fast 10,000-step (40.96M unique BPE tokens, non-overlapping epoch loader)
diagnostic arms at fixed 6L/d256/4H (4.8M linear / 13.0M total, B_micro=2, K=4)
to causally separate:
  1. Embedding optimizer (momentum-backed 8-bit AdamW vs. tied-AF beta1=0),
  2. K=4 fractional micro-batching beta2 collapse (0.95^4 = 0.8145 vs. beta2^(1/4)),
  3. Ternary block capacity & LR (0.015 vs. 0.03) on subword vocabularies.

Usage:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock \
        .venv/bin/python experiments/v0_22_iso_vram/run_rev2_phase2_bpe_diag.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
TRAIN_SCRIPT = EXP_DIR / "train.py"
DATA_DIR = REPO_ROOT / "data" / "fineweb_edu_32k"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram"
OUT_DIR = RESULTS_DIR / "rev2_phase2_bpe_diag"
OUT_MD = RESULTS_DIR / "REV2_PHASE2_BPE_DIAG.md"
OUT_JSON = RESULTS_DIR / "rev2_phase2_bpe_diag_summary.json"


def build_specs() -> list[dict[str, Any]]:
    return [
        {
            "arm_id": "P2_bf16_adamw",
            "mode": "bf16_adamw",
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "lr_main": 1.2e-3,
            "lr_aux": 1e-3,
            "lr_emb": None,
            "micro_beta2_scale": False,
        },
        {
            "arm_id": "P2_bf16_af_tied_b2raw",
            "mode": "bf16_adafactor",
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "lr_main": 6e-4,
            "lr_aux": 1e-3,
            "lr_emb": 0.024,
            "micro_beta2_scale": False,
        },
        {
            "arm_id": "P2_bf16_af_tied_b2fix",
            "mode": "bf16_adafactor",
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "lr_main": 6e-4,
            "lr_aux": 1e-3,
            "lr_emb": 0.024,
            "micro_beta2_scale": True,
        },
        {
            "arm_id": "P2_u1b_tied_b2raw_lr03",
            "mode": "unified_1b",
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "lr_main": 0.03,
            "lr_aux": 1e-3,
            "lr_emb": 0.024,
            "micro_beta2_scale": False,
        },
        {
            "arm_id": "P2_u1b_tied_b2fix_lr015",
            "mode": "unified_1b",
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "lr_main": 0.015,
            "lr_aux": 1e-3,
            "lr_emb": 0.024,
            "micro_beta2_scale": True,
        },
        {
            "arm_id": "P2_hybrid_u1b_emb8bit_lr015",
            "mode": "hybrid_u1b_emb8bit",
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "lr_main": 0.015,
            "lr_aux": 1e-3,
            "lr_emb": 1.2e-3,
            "micro_beta2_scale": True,
        },
        {
            "arm_id": "P2_hybrid_u1b_emb8bit_lr03",
            "mode": "hybrid_u1b_emb8bit",
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "lr_main": 0.03,
            "lr_aux": 1e-3,
            "lr_emb": 1.2e-3,
            "micro_beta2_scale": True,
        },
    ]


def run_spec(spec: dict[str, Any], *, steps: int, seed: int, force: bool) -> dict[str, Any]:
    out_json = OUT_DIR / f"{spec['arm_id']}.json"
    if out_json.exists() and not force:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        print(
            f"[SKIP] {spec['arm_id']} (full_val_ppl={data.get('full_val_ppl')}, "
            f"full_test_ppl={data.get('full_test_ppl')})",
            flush=True,
        )
        return data

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--arm-id",
        spec["arm_id"],
        "--mode",
        spec["mode"],
        "--n-layers",
        "6",
        "--d-model",
        "256",
        "--n-heads",
        "4",
        "--steps",
        str(steps),
        "--batch-size",
        "2",
        "--micro-steps",
        "4",
        "--seq-len",
        "512",
        "--vocab-size",
        "32000",
        "--lr-main",
        str(spec["lr_main"]),
        "--lr-aux",
        str(spec["lr_aux"]),
        "--lr-min-ratio",
        "0.01",
        "--warmup-steps",
        "500",
        "--eval-every",
        "2000",
        "--eval-batches",
        "64",
        "--eval-batch-size",
        "2",
        "--int8-checkpoint",
        "--data-dir",
        str(DATA_DIR),
        "--rne-switch-frac",
        "-1.0",
        "--full-eval",
        "--seed",
        str(seed),
        "--out-json",
        str(out_json),
    ]
    if spec["tied_emb"]:
        cmd.append("--tied-emb")
    if spec["tied_adafactor_emb"]:
        cmd.append("--tied-adafactor-emb")
    if spec.get("lr_emb") is not None:
        cmd.extend(["--lr-emb", str(spec["lr_emb"])])
    if spec.get("micro_beta2_scale"):
        cmd.append("--micro-beta2-scale")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(
        f"\n[RUN]  {spec['arm_id']} | mode={spec['mode']} lr={spec['lr_main']} "
        f"emb={spec.get('lr_emb')} beta2_scale={spec['micro_beta2_scale']} steps={steps}",
        flush=True,
    )
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, check=False)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed (rc={proc.returncode}, elapsed={elapsed:.1f}s)")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    print(
        f"[DONE] {spec['arm_id']} ({elapsed:.1f}s) | full_val_ppl={data.get('full_val_ppl')} "
        f"full_test_ppl={data.get('full_test_ppl')} val_bpb={data.get('full_val_bpb')} "
        f"test_bpb={data.get('full_test_bpb')}",
        flush=True,
    )
    return data


def _fmt(val: Any, nd: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:.{nd}f}"
    return str(val)


def write_outputs(results: list[dict[str, Any]], *, steps: int, seed: int) -> None:
    lines: list[str] = [
        "# Rev2 Phase 2: FineWeb-Edu `V=32,000` 2×2 + `beta2^(1/4)` Diagnostic Sprint",
        "",
        f"- **Corpus:** `data/fineweb_edu_32k/` (`TinyLlama` 32k Llama-2 BPE, non-overlapping epoch loader).",
        f"- **Common setup:** `6L/d256/4H` (`4.8M` linear / `13.0M` total), `B_micro=2, K=4` (`B_eff=8`), `seq_len=512`, `steps={steps}` (`{steps * 8 * 512 / 1e6:.2f}M` unique BPE tokens), `warmup=500`, `lr_min_ratio=0.01`, `int8_checkpoint=True`, pure `SR`, `seed={seed}`.",
        "",
        "## 1. Causal Attribution Results (Full 5M Splits)",
        "",
        "| Arm | Mode | `lr_main` | `lr_emb` | `block_beta2` | Full Val PPL | Full Test PPL | Val BPB | Test BPB | `flip` | `sat` | Alloc (MiB) | Train (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for r in results:
        aid = r["arm_id"]
        by_id[aid] = r
        dyn = r.get("final_dynamics", {})
        mem = r.get("memory", {})
        train_min = float(r.get("train_elapsed_sec", 0.0)) / 60.0
        lines.append(
            f"| `{aid}` | `{r['mode']}` | `{r['lr_main']:g}` | `{r.get('lr_emb')}` | "
            f"{_fmt(r.get('block_beta2'), 6)} | **{_fmt(r.get('full_val_ppl'), 2)}** | "
            f"**{_fmt(r.get('full_test_ppl'), 2)}** | {_fmt(r.get('full_val_bpb'))} | "
            f"{_fmt(r.get('full_test_bpb'))} | {_fmt(dyn.get('flip_rate'), 5)} | "
            f"{_fmt(dyn.get('residual_sat_frac'), 5)} | {_fmt(mem.get('peak_alloc_mib'), 1)} | {train_min:.1f} |"
        )
        summary_rows.append(
            {
                "arm_id": aid,
                "mode": r["mode"],
                "lr_main": r["lr_main"],
                "lr_aux": r["lr_aux"],
                "lr_emb": r.get("lr_emb"),
                "lr_min_ratio": r["lr_min_ratio"],
                "beta2": r.get("beta2"),
                "block_beta2": r.get("block_beta2"),
                "micro_beta2_scale": r.get("micro_beta2_scale"),
                "sampler": r.get("sampler"),
                "unique_tokens_seen": r.get("unique_tokens_seen"),
                "epochs_seen": r.get("epochs_seen"),
                "tokens": r["tokens"],
                "final_val_bpc": r.get("final_val_bpc"),
                "full_val_bpc": r.get("full_val_bpc"),
                "full_val_ppl": r.get("full_val_ppl"),
                "full_val_bpb": r.get("full_val_bpb"),
                "full_test_bpc": r.get("full_test_bpc"),
                "full_test_ppl": r.get("full_test_ppl"),
                "full_test_bpb": r.get("full_test_bpb"),
                "peak_alloc_mib": mem.get("peak_alloc_mib"),
                "peak_reserved_mib": mem.get("peak_reserved_mib"),
                "persistent_mib": mem.get("persistent_mib"),
                "train_elapsed_sec": r.get("train_elapsed_sec"),
                "wall_elapsed_sec": r.get("wall_elapsed_sec"),
                "final_dynamics": dyn,
                "history_bpt": {
                    str(h["step"]): h["val_bpc"]
                    for h in r.get("history", [])
                    if "step" in h and "val_bpc" in h
                },
            }
        )

    # 2x2 Key Deltas (Test PPL)
    def _ppl_delta(a_id: str, b_id: str) -> str:
        a = by_id.get(a_id)
        b = by_id.get(b_id)
        if not a or not b or a.get("full_test_ppl") is None or b.get("full_test_ppl") is None:
            return "—"
        return f"{a['full_test_ppl'] - b['full_test_ppl']:+.2f} PPL ({a['full_test_ppl']:.2f} vs {b['full_test_ppl']:.2f})"

    lines.extend(
        [
            "",
            "## 2. Key Causal Deltas (Full 5M Test PPL)",
            "",
            f"- **Effect of `beta2^(1/4)` on `BF16+AF+SR` (`b2fix - b2raw`):** {_ppl_delta('P2_bf16_af_tied_b2fix', 'P2_bf16_af_tied_b2raw')}",
            f"- **Effect of `beta2^(1/4) + lr 0.015` on `U1B tied-AF`:** {_ppl_delta('P2_u1b_tied_b2fix_lr015', 'P2_u1b_tied_b2raw_lr03')}",
            f"- **Effect of momentum `8-bit AdamW` emb on `U1B` (`lr=0.015`):** {_ppl_delta('P2_hybrid_u1b_emb8bit_lr015', 'P2_u1b_tied_b2fix_lr015')}",
            f"- **Hybrid `U1B (lr=0.015)` vs. `BF16+AdamW`:** {_ppl_delta('P2_hybrid_u1b_emb8bit_lr015', 'P2_bf16_adamw')}",
            f"- **Hybrid `U1B (lr=0.03)` vs. `BF16+AdamW`:** {_ppl_delta('P2_hybrid_u1b_emb8bit_lr03', 'P2_bf16_adamw')}",
            f"- **Hybrid `U1B (lr=0.03)` vs. `Hybrid U1B (lr=0.015)`:** {_ppl_delta('P2_hybrid_u1b_emb8bit_lr03', 'P2_hybrid_u1b_emb8bit_lr015')}",
            "",
            "## 3. Strided Validation BPT Trajectory (`2k → 10k`)",
            "",
        ]
    )
    step_grid = [2000, 4000, 6000, 8000, 10000]
    lines.append("| Arm | " + " | ".join(f"{s // 1000}k" for s in step_grid) + " |")
    lines.append("|---|" + "|".join("---:" for _ in step_grid) + "|")
    for r in results:
        by_step = {
            int(h["step"]): float(h["val_bpc"])
            for h in r.get("history", [])
            if "step" in h and "val_bpc" in h
        }
        vals = [f"{by_step[s]:.4f}" if s in by_step else "—" for s in step_grid]
        lines.append(f"| `{r['arm_id']}` | " + " | ".join(vals) + " |")
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "steps": steps,
                "seed": seed,
                "geometry": "6L/d256/4H",
                "vocab_size": 32000,
                "results": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rev2 Phase 2 FineWeb-Edu diagnostic sprint")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    specs = build_specs()
    results: list[dict[str, Any]] = []
    for spec in specs:
        res = run_spec(spec, steps=args.steps, seed=args.seed, force=args.force)
        results.append(res)
        write_outputs(results, steps=args.steps, seed=args.seed)
    print(f"\nPhase 2 complete.\nSaved:\n  {OUT_MD}\n  {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
