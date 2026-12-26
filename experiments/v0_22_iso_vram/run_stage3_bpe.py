#!/usr/bin/env python3
"""Stage 3B Orchestrator: 850 MiB V=32,000 FineWeb-Edu BPE validation (50,000 steps).

Invokes `experiments/v0_22_iso_vram/train.py` in a fresh subprocess per arm with
incremental auto-resume and Markdown summary generation.

Usage:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock \
        .venv/bin/python experiments/v0_22_iso_vram/run_stage3_bpe.py --phase sweep
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock \
        .venv/bin/python experiments/v0_22_iso_vram/run_stage3_bpe.py --phase main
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
STAGE3_DIR = RESULTS_DIR / "stage3_bpe"
SWEEP_DIR = STAGE3_DIR / "sweep"
MAIN_DIR = STAGE3_DIR / "main"
SWEEP_MD = RESULTS_DIR / "STAGE3_BPE_SWEEP.md"
MAIN_MD = RESULTS_DIR / "STAGE3_BPE_RESULTS.md"
MAIN_SUMMARY_JSON = RESULTS_DIR / "stage3_bpe_summary.json"

# Host NVML RSS measured in Stage 3A (STAGE3_V32K_PROBE.md)
NVML_MIB_BY_ARM: dict[str, float] = {
    "S3_bf16_adamw_5m": 834.0,
    "S3_ternary_ste_5m": 832.0,
    "S3_unified_1b_eq_5m": 678.0,
    "S3_bf16_adafactor_60m": 808.0,
    "S3_unified_1b_117m": 834.0,
}


def build_sweep_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for lr in (6e-4, 1.2e-3, 2e-3, 3e-3):
        specs.append(
            {
                "arm_id": f"sweep_bf16_adamw_{lr:g}",
                "mode": "bf16_adamw",
                "n_layers": 6,
                "d_model": 256,
                "n_heads": 4,
                "lr_main": lr,
                "lr_aux": 1e-3,
                "lr_min_ratio": 0.1,
                "tied_emb": True,
                "tied_adafactor_emb": False,
            }
        )
    for lr in (1e-3, 2e-3, 3e-3, 5e-3):
        specs.append(
            {
                "arm_id": f"sweep_ternary_ste_{lr:g}",
                "mode": "ternary_ste_adamw",
                "n_layers": 6,
                "d_model": 256,
                "n_heads": 4,
                "lr_main": lr,
                "lr_aux": 1e-3,
                "lr_min_ratio": 0.1,
                "tied_emb": True,
                "tied_adafactor_emb": False,
            }
        )
    for lr in (3e-4, 6e-4, 1.2e-3, 2.4e-3):
        specs.append(
            {
                "arm_id": f"sweep_bf16_adafactor_{lr:g}",
                "mode": "bf16_adafactor",
                "n_layers": 12,
                "d_model": 640,
                "n_heads": 10,
                "lr_main": lr,
                "lr_aux": 1e-3,
                "lr_min_ratio": 0.1,
                "tied_emb": False,
                "tied_adafactor_emb": True,
            }
        )
    for lr_main, lr_aux in ((0.015, 1e-3), (0.015, 2e-3), (0.03, 1e-3)):
        specs.append(
            {
                "arm_id": f"sweep_unified_1b_lr{lr_main:g}_aux{lr_aux:g}",
                "mode": "unified_1b",
                "n_layers": 12,
                "d_model": 896,
                "n_heads": 14,
                "lr_main": lr_main,
                "lr_aux": lr_aux,
                "lr_min_ratio": 0.01,
                "tied_emb": False,
                "tied_adafactor_emb": True,
            }
        )
    return specs


def build_main_specs(
    *,
    lr_adamw: float,
    lr_ste: float,
    lr_adafactor: float,
    lr_u1b: float,
    lr_u1b_aux: float,
    lr_emb: float | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "arm_id": "S3_bf16_adamw_5m",
            "mode": "bf16_adamw",
            "n_layers": 6,
            "d_model": 256,
            "n_heads": 4,
            "lr_main": lr_adamw,
            "lr_aux": 1e-3,
            "lr_emb": None,
            "lr_min_ratio": 0.1,
            "tied_emb": True,
            "tied_adafactor_emb": False,
        },
        {
            "arm_id": "S3_ternary_ste_5m",
            "mode": "ternary_ste_adamw",
            "n_layers": 6,
            "d_model": 256,
            "n_heads": 4,
            "lr_main": lr_ste,
            "lr_aux": 1e-3,
            "lr_emb": None,
            "lr_min_ratio": 0.1,
            "tied_emb": True,
            "tied_adafactor_emb": False,
        },
        {
            "arm_id": "S3_unified_1b_eq_5m",
            "mode": "unified_1b",
            "n_layers": 6,
            "d_model": 256,
            "n_heads": 4,
            "lr_main": lr_u1b,
            "lr_aux": lr_u1b_aux,
            "lr_emb": lr_emb,
            "lr_min_ratio": 0.01,
            "tied_emb": False,
            "tied_adafactor_emb": True,
        },
        {
            "arm_id": "S3_bf16_adafactor_60m",
            "mode": "bf16_adafactor",
            "n_layers": 12,
            "d_model": 640,
            "n_heads": 10,
            "lr_main": lr_adafactor,
            "lr_aux": 1e-3,
            "lr_emb": lr_emb,
            "lr_min_ratio": 0.1,
            "tied_emb": False,
            "tied_adafactor_emb": True,
        },
        {
            "arm_id": "S3_unified_1b_117m",
            "mode": "unified_1b",
            "n_layers": 12,
            "d_model": 896,
            "n_heads": 14,
            "lr_main": lr_u1b,
            "lr_aux": lr_u1b_aux,
            "lr_emb": lr_emb,
            "lr_min_ratio": 0.01,
            "tied_emb": False,
            "tied_adafactor_emb": True,
        },
    ]


def run_spec(
    spec: dict[str, Any],
    *,
    out_dir: Path,
    steps: int,
    warmup_steps: int,
    eval_every: int,
    eval_batches: int,
    full_eval: bool,
    seed: int,
    force: bool,
) -> dict[str, Any]:
    out_json = out_dir / f"{spec['arm_id']}.json"
    if out_json.exists() and not force:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        print(
            f"[SKIP] {spec['arm_id']} (val_bpc={data.get('final_val_bpc')}, "
            f"val_ppl={data.get('val_ppl')})",
            flush=True,
        )
        return data

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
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
        str(spec["lr_min_ratio"]),
        "--warmup-steps",
        str(warmup_steps),
        "--eval-every",
        str(eval_every),
        "--eval-batches",
        str(eval_batches),
        "--eval-batch-size",
        "2",
        "--int8-checkpoint",
        "--data-dir",
        str(DATA_DIR),
        "--rne-switch-frac",
        "-1.0",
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
    if full_eval:
        cmd.append("--full-eval")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(
        f"\n[RUN]  {spec['arm_id']} | mode={spec['mode']} {spec['n_layers']}L/d{spec['d_model']}/{spec['n_heads']}H "
        f"| lr_main={spec['lr_main']} lr_aux={spec['lr_aux']} steps={steps}",
        flush=True,
    )
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, check=False)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Arm {spec['arm_id']} failed (rc={proc.returncode}, elapsed={elapsed:.1f}s)")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    print(
        f"[DONE] {spec['arm_id']} ({elapsed:.1f}s) | val_bpc={data.get('final_val_bpc')} "
        f"val_ppl={data.get('val_ppl')} full_val_ppl={data.get('full_val_ppl')} "
        f"full_test_ppl={data.get('full_test_ppl')}",
        flush=True,
    )
    return data


def _fmt(val: Any, nd: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{nd}f}"
    return str(val)


def write_sweep_md(results: list[dict[str, Any]]) -> None:
    lines = [
        "# Stage 3B LR Sweep — `850 MiB` `V=32,000` FineWeb-Edu BPE (`300` steps)",
        "",
        "- **Settings:** `B_micro=2, K=4 (B_eff=8)`, `seq_len=512`, `warmup=30`, `eval_every=150`, `eval_batches=32`, `int8_checkpoint=True`, pure `SR`.",
        "",
        "| Method | lr_main | lr_aux | Val BPT | Val PPL | Val BPB | flip_rate | sat_frac | Alloc (MiB) | train_s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        bpt = r.get("final_val_bpc")
        bpt_ratio = r.get("bytes_per_token")
        val_bpb = (float(bpt) / float(bpt_ratio)) if (bpt is not None and bpt_ratio) else None
        dyn = r.get("final_dynamics", {})
        mem = r.get("memory", {})
        lines.append(
            f"| `{r['mode']}` | `{r['lr_main']:g}` | `{r['lr_aux']:g}` | "
            f"{_fmt(bpt)} | {_fmt(r.get('val_ppl'), 2)} | {_fmt(val_bpb)} | "
            f"{_fmt(dyn.get('flip_rate'), 5)} | {_fmt(dyn.get('residual_sat_frac'), 5)} | "
            f"{_fmt(mem.get('peak_alloc_mib'), 1)} | {_fmt(r.get('train_elapsed_sec'), 1)} |"
        )
    lines.append("")
    SWEEP_MD.write_text("\n".join(lines), encoding="utf-8")


def write_main_outputs(results: list[dict[str, Any]], lrs: dict[str, float]) -> None:
    lines = [
        "# Stage 3B Results — `850 MiB` `V=32,000` FineWeb-Edu BPE (`50,000` steps)",
        "",
        "- **Corpus:** `data/fineweb_edu_32k/` (`TinyLlama` 32k Llama-2 BPE, `220M` train / `5M` val / `5M` test tokens, zero repetition over `204.8M` train tokens).",
        "- **Protocol:** `B_micro=2, K=4 (B_eff=8)`, `seq_len=512`, `warmup=1000`, `eval_every=2500`, `eval_batches=64`, `full_eval=True`, `int8_checkpoint=True`, `seed=42`.",
        f"- **LRs:** `adamw={lrs['adamw']:g}`, `ste={lrs['ste']:g}`, `adafactor={lrs['adafactor']:g}`, `u1b={lrs['u1b']:g}` (`min_ratio=0.01`, pure SR), `u1b_aux={lrs['u1b_aux']:g}`, `lr_emb={lrs.get('emb')}`.",
        "",
        "| Arm | Geometry | Lin/Tot Params | Host NVML (MiB) | Full Val PPL | Full Test PPL | Full Val BPB | Full Test BPB | Train (h) | flip | sat |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows: list[dict[str, Any]] = []
    for r in results:
        aid = r["arm_id"]
        geom = f"{r['n_layers']}L/d{r['d_model']}/{r['n_heads']}H"
        mem = r.get("memory", {})
        dyn = r.get("final_dynamics", {})
        lin_m = int(mem.get("n_linear_params", 0)) / 1e6
        tot_m = int(mem.get("n_total_params", 0)) / 1e6
        nvml = NVML_MIB_BY_ARM.get(aid)
        train_h = float(r.get("train_elapsed_sec", 0.0)) / 3600.0
        lines.append(
            f"| `{aid}` | `{geom}` | {lin_m:.1f}M / {tot_m:.1f}M | {_fmt(nvml, 1)} | "
            f"{_fmt(r.get('full_val_ppl'), 2)} | {_fmt(r.get('full_test_ppl'), 2)} | "
            f"{_fmt(r.get('full_val_bpb'))} | {_fmt(r.get('full_test_bpb'))} | "
            f"{train_h:.2f} | {_fmt(dyn.get('flip_rate'), 5)} | {_fmt(dyn.get('residual_sat_frac'), 5)} |"
        )
        summary_rows.append(
            {
                "arm_id": aid,
                "mode": r["mode"],
                "geometry": geom,
                "n_linear_params": mem.get("n_linear_params"),
                "n_total_params": mem.get("n_total_params"),
                "host_nvml_mib": nvml,
                "peak_alloc_mib": mem.get("peak_alloc_mib"),
                "peak_reserved_mib": mem.get("peak_reserved_mib"),
                "lr_main": r["lr_main"],
                "lr_aux": r["lr_aux"],
                "lr_emb": r.get("lr_emb"),
                "lr_min_ratio": r["lr_min_ratio"],
                "tokens": r["tokens"],
                "final_val_bpc": r.get("final_val_bpc"),
                "val_ppl": r.get("val_ppl"),
                "full_val_bpc": r.get("full_val_bpc"),
                "full_val_ppl": r.get("full_val_ppl"),
                "full_val_bpb": r.get("full_val_bpb"),
                "full_test_bpc": r.get("full_test_bpc"),
                "full_test_ppl": r.get("full_test_ppl"),
                "full_test_bpb": r.get("full_test_bpb"),
                "train_elapsed_sec": r.get("train_elapsed_sec"),
                "wall_elapsed_sec": r.get("wall_elapsed_sec"),
                "final_dynamics": dyn,
            }
        )
    lines.append("")
    MAIN_MD.write_text("\n".join(lines), encoding="utf-8")
    MAIN_SUMMARY_JSON.write_text(
        json.dumps({"lrs": lrs, "results": summary_rows}, indent=2), encoding="utf-8"
    )


def autoselect_lr(mode: str, field: str = "lr_main") -> float | None:
    best_val: float | None = None
    best_lr: float | None = None
    if not SWEEP_DIR.exists():
        return None
    for path in sorted(SWEEP_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("mode") != mode:
            continue
        if mode == "unified_1b" and field == "lr_aux" and abs(float(data.get("lr_main", 0.0)) - 0.015) > 1e-6:
            continue
        score = data.get("final_val_bpc")
        if score is None:
            continue
        if best_val is None or float(score) < best_val:
            best_val = float(score)
            best_lr = float(data[field])
    return best_lr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3B FineWeb-Edu 32k BPE orchestrator")
    p.add_argument("--phase", choices=("sweep", "main"), default="sweep")
    p.add_argument("--force", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr-adamw", type=float, default=None)
    p.add_argument("--lr-ste", type=float, default=None)
    p.add_argument("--lr-adafactor", type=float, default=None)
    p.add_argument("--lr-u1b", type=float, default=0.015)
    p.add_argument("--lr-u1b-aux", type=float, default=None)
    p.add_argument("--lr-emb", type=float, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.phase == "sweep":
        specs = build_sweep_specs()
        results: list[dict[str, Any]] = []
        for spec in specs:
            res = run_spec(
                spec,
                out_dir=SWEEP_DIR,
                steps=300,
                warmup_steps=30,
                eval_every=150,
                eval_batches=32,
                full_eval=False,
                seed=args.seed,
                force=args.force,
            )
            results.append(res)
            write_sweep_md(results)
        print(f"\nSaved sweep summary: {SWEEP_MD}", flush=True)
        return 0

    lrs = {
        "adamw": args.lr_adamw if args.lr_adamw is not None else (autoselect_lr("bf16_adamw") or 1.2e-3),
        "ste": args.lr_ste if args.lr_ste is not None else (autoselect_lr("ternary_ste_adamw") or 2e-3),
        "adafactor": args.lr_adafactor if args.lr_adafactor is not None else (autoselect_lr("bf16_adafactor") or 6e-4),
        "u1b": float(args.lr_u1b),
        "u1b_aux": args.lr_u1b_aux if args.lr_u1b_aux is not None else (autoselect_lr("unified_1b", "lr_aux") or 1e-3),
        "emb": args.lr_emb,
    }
    print(f"Stage 3B main LRs: {json.dumps(lrs)}", flush=True)
    specs = build_main_specs(
        lr_adamw=lrs["adamw"],
        lr_ste=lrs["ste"],
        lr_adafactor=lrs["adafactor"],
        lr_u1b=lrs["u1b"],
        lr_u1b_aux=lrs["u1b_aux"],
        lr_emb=lrs["emb"],
    )
    results = []
    for spec in specs:
        res = run_spec(
            spec,
            out_dir=MAIN_DIR,
            steps=50000,
            warmup_steps=1000,
            eval_every=2500,
            eval_batches=64,
            full_eval=True,
            seed=args.seed,
            force=args.force,
        )
        results.append(res)
        write_main_outputs(results, lrs)
    print(f"\nSaved:\n  {MAIN_MD}\n  {MAIN_SUMMARY_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
