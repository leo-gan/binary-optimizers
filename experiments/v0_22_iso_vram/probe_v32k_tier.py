#!/usr/bin/env python3
"""Probe exact host NVML RSS & step speed for compact V=32,000 geometries.

Invokes `probe_vram.py --worker` in a fresh subprocess per (mode, geometry)
using B_micro=2, K=4 (B_eff=8), seq_len=512, int8_checkpoint=True. Stops
probing a mode once host `nvml_proc_mib > --max-nvml-mib` (default 1100 MiB).

Usage (run outside PID-namespaced sandbox for exact host PID lookup):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock \
        .venv/bin/python experiments/v0_22_iso_vram/probe_v32k_tier.py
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
PROBE_SCRIPT = EXP_DIR / "probe_vram.py"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram"
OUT_JSON = RESULTS_DIR / "stage3_v32k_probe.json"
OUT_MD = RESULTS_DIR / "STAGE3_V32K_PROBE.md"

CANDIDATES: list[tuple[int, int, int]] = [
    (6, 256, 4),     # ~4.7M lin
    (6, 320, 5),     # ~7.4M lin
    (6, 384, 6),     # ~10.6M lin
    (8, 384, 6),     # ~14.2M lin
    (8, 448, 7),     # ~19.3M lin
    (10, 512, 8),    # ~31.5M lin
    (12, 576, 9),    # ~47.8M lin
    (12, 640, 10),   # ~59.5M lin
    (12, 768, 12),   # ~84.9M lin
    (12, 896, 14),   # ~116.1M lin
    (14, 896, 14),   # ~135.5M lin
    (14, 1024, 16),  # ~177.1M lin
    (16, 1024, 16),  # ~202.4M lin
]

MODES: list[dict[str, Any]] = [
    {"mode": "bf16_adamw", "tied_emb": True, "tied_adafactor_emb": False, "micro_beta2_scale": False},
    {"mode": "ternary_ste_adamw", "tied_emb": True, "tied_adafactor_emb": False, "micro_beta2_scale": False},
    {"mode": "bf16_adam8bit", "tied_emb": True, "tied_adafactor_emb": False, "micro_beta2_scale": False},
    {"mode": "bf16_adafactor", "tied_emb": False, "tied_adafactor_emb": True, "micro_beta2_scale": True},
    {"mode": "unified_1b", "tied_emb": False, "tied_adafactor_emb": True, "micro_beta2_scale": True},
    {"mode": "hybrid_u1b_emb8bit", "tied_emb": True, "tied_adafactor_emb": False, "micro_beta2_scale": True},
]


def render_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Stage 3A `V=32,000` Compact Host NVML RSS Probe (`v0_22_iso_vram`)",
        "",
        f"- **PyTorch / alloc conf:** `{meta.get('torch', 'unknown')}` / `{meta.get('alloc_conf', '')}`",
        "- **Settings:** `vocab_size=32000`, `seq_len=512`, `batch_size=2`, `micro_steps=4` (`B_eff=8`), `grad_checkpoint=True`, `int8_checkpoint=True`.",
        "- **Tie scheme:** `tied_emb=True` for `bf16_adamw` / `ternary_ste_adamw`; `tied_adafactor_emb=True` for `bf16_adafactor` / `unified_1b`.",
        "",
        "| Mode | Geometry | Lin. Params | Total Params | Pers (MiB) | Alloc (MiB) | Resv (MiB) | NVML RSS (MiB) | ms/step | Est. 50k (h) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        geom = f"{r['n_layers']}L/d{r['d_model']}/{r['n_heads']}H"
        if r.get("status") != "ok":
            lines.append(
                f"| `{r['mode']}` | `{geom}` | — | — | — | — | — | **{r.get('status')}** | — | — |"
            )
            continue
        lin_m = int(r["n_linear_params"]) / 1e6
        tot_m = int(r["n_total_params"]) / 1e6
        pers = float(r.get("persistent_mib", 0.0))
        alloc = float(r["peak_alloc_mib"])
        resv = float(r["peak_reserved_mib"])
        nvml = r.get("nvml_proc_mib")
        nvml_s = f"{float(nvml):.1f}" if nvml is not None else "n/a"
        ms = float(r["step_ms_median"])
        est_50k_h = (ms * 50_000.0) / 3_600_000.0
        lines.append(
            f"| `{r['mode']}` | `{geom}` | {lin_m:.1f}M | {tot_m:.1f}M | {pers:.1f} | "
            f"{alloc:.1f} | {resv:.1f} | {nvml_s} | {ms:.1f} | {est_50k_h:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_one(
    spec: dict[str, Any],
    n_layers: int,
    d_model: int,
    n_heads: int,
    timeout_s: int,
    env: dict[str, str],
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(PROBE_SCRIPT),
        "--worker",
        "--mode",
        spec["mode"],
        "--n-layers",
        str(n_layers),
        "--d-model",
        str(d_model),
        "--n-heads",
        str(n_heads),
        "--batch-size",
        "2",
        "--micro-steps",
        "4",
        "--seq-len",
        "512",
        "--vocab-size",
        "32000",
        "--int8-checkpoint",
    ]
    if spec["tied_emb"]:
        cmd.append("--tied-emb")
    if spec["tied_adafactor_emb"]:
        cmd.append("--tied-adafactor-emb")
    if spec.get("micro_beta2_scale"):
        cmd.append("--micro-beta2-scale")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {
            **spec,
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "status": "timeout",
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    elapsed_s = round(time.monotonic() - t0, 2)
    payload: dict[str, Any] | None = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if payload is None:
        return {
            **spec,
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "status": "error",
            "reason": (proc.stderr.strip() or proc.stdout.strip())[-300:],
            "elapsed_s": elapsed_s,
        }
    return {**spec, **payload, "elapsed_s": elapsed_s}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3A compact V=32k host NVML probe")
    p.add_argument("--max-nvml-mib", type=float, default=1100.0)
    p.add_argument("--timeout-s", type=int, default=180)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    meta: dict[str, Any] = {
        "alloc_conf": env["PYTORCH_CUDA_ALLOC_CONF"],
        "max_nvml_mib": args.max_nvml_mib,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
    except ImportError:
        pass

    results: list[dict[str, Any]] = []
    for spec in MODES:
        print(f"\n=== Mode: {spec['mode']} ===", flush=True)
        for n_layers, d_model, n_heads in CANDIDATES:
            res = run_one(spec, n_layers, d_model, n_heads, timeout_s=args.timeout_s, env=env)
            results.append(res)
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
            OUT_MD.write_text(render_markdown(results, meta), encoding="utf-8")
            if res.get("status") != "ok":
                print(f"  {n_layers}L/d{d_model}/{n_heads}H -> {res.get('status')}: {res.get('reason', '')}", flush=True)
                break
            nvml = res.get("nvml_proc_mib")
            print(
                f"  {n_layers:2d}L/d{d_model:4d}/{n_heads:2d}H ({res['n_linear_params']/1e6:5.1f}M lin, "
                f"{res['n_total_params']/1e6:5.1f}M tot) | alloc={res['peak_alloc_mib']:6.1f} "
                f"resv={res['peak_reserved_mib']:6.1f} nvml={nvml} ms={res['step_ms_median']:6.1f}",
                flush=True,
            )
            if nvml is not None and float(nvml) > args.max_nvml_mib:
                print(f"  -> exceeded max_nvml_mib={args.max_nvml_mib}, stopping mode.", flush=True)
                break

    print(f"\nSaved:\n  {OUT_JSON}\n  {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
