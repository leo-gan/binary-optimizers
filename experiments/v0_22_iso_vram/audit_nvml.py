#!/usr/bin/env python3
"""Stage 2 Real Host NVML RSS Audit for v0.22 headline paper geometries.

Invokes `probe_vram.py --worker` in a fresh subprocess per geometry to measure
exact host `nvml_proc_mib` alongside `peak_alloc_mib` and `peak_reserved_mib`.

Usage (run outside PID-namespaced sandbox for exact host PID lookup):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock \
        .venv/bin/python experiments/v0_22_iso_vram/audit_nvml.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
PROBE_SCRIPT = EXP_DIR / "probe_vram.py"
RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram"
OUT_JSON = RESULTS_DIR / "stage2_nvml_audit.json"
OUT_MD = RESULTS_DIR / "STAGE2_NVML_AUDIT.md"

GEOMETRIES: list[dict[str, Any]] = [
    # 1. 640 MiB tier (V=256, B=8, K=1)
    {
        "name": "640_bf16_adamw_14m",
        "cap_mib": 640,
        "vocab_size": 256,
        "mode": "bf16_adamw",
        "n_layers": 8,
        "d_model": 384,
        "n_heads": 6,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "640_ternary_ste_14m",
        "cap_mib": 640,
        "vocab_size": 256,
        "mode": "ternary_ste_adamw",
        "n_layers": 8,
        "d_model": 384,
        "n_heads": 6,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "640_unified_1b_eq_14m",
        "cap_mib": 640,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 8,
        "d_model": 384,
        "n_heads": 6,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "640_bf16_adafactor_85m",
        "cap_mib": 640,
        "vocab_size": 256,
        "mode": "bf16_adafactor",
        "n_layers": 12,
        "d_model": 768,
        "n_heads": 12,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "640_unified_1b_117m",
        "cap_mib": 640,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 12,
        "d_model": 896,
        "n_heads": 14,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    # 2. 1,024 MiB tier (V=256)
    {
        "name": "1024_bf16_adamw_40m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "bf16_adamw",
        "n_layers": 10,
        "d_model": 576,
        "n_heads": 9,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "1024_ternary_ste_40m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "ternary_ste_adamw",
        "n_layers": 10,
        "d_model": 576,
        "n_heads": 9,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "1024_unified_1b_eq_40m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 10,
        "d_model": 576,
        "n_heads": 9,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "1024_bf16_adafactor_223m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "bf16_adafactor",
        "n_layers": 14,
        "d_model": 1152,
        "n_heads": 18,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "1024_unified_1b_317m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 16,
        "d_model": 1280,
        "n_heads": 20,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "1024_unified_1b_micro2_623m",
        "cap_mib": 1024,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 22,
        "d_model": 1536,
        "n_heads": 24,
        "batch_size": 2,
        "micro_steps": 4,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    # 3. 7,300 MiB tier (V=256)
    {
        "name": "7300_bf16_adamw_357m",
        "cap_mib": 7300,
        "vocab_size": 256,
        "mode": "bf16_adamw",
        "n_layers": 18,
        "d_model": 1280,
        "n_heads": 20,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "7300_ternary_ste_357m",
        "cap_mib": 7300,
        "vocab_size": 256,
        "mode": "ternary_ste_adamw",
        "n_layers": 18,
        "d_model": 1280,
        "n_heads": 20,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": False,
        "tied_adafactor_emb": False,
    },
    {
        "name": "7300_bf16_adafactor_3b",
        "cap_mib": 7300,
        "vocab_size": 256,
        "mode": "bf16_adafactor",
        "n_layers": 32,
        "d_model": 2816,
        "n_heads": 22,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "7300_unified_1b_5b",
        "cap_mib": 7300,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 40,
        "d_model": 3328,
        "n_heads": 26,
        "batch_size": 8,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "7300_unified_1b_micro2_6b",
        "cap_mib": 7300,
        "vocab_size": 256,
        "mode": "unified_1b",
        "n_layers": 42,
        "d_model": 3456,
        "n_heads": 27,
        "batch_size": 2,
        "micro_steps": 4,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    # 4. 7,300 MiB tier (V=32,000, Idea F)
    {
        "name": "7300_v32k_bf16_adamw_255m",
        "cap_mib": 7300,
        "vocab_size": 32000,
        "mode": "bf16_adamw",
        "n_layers": 16,
        "d_model": 1152,
        "n_heads": 18,
        "batch_size": 2,
        "micro_steps": 1,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": False,
    },
    {
        "name": "7300_v32k_bf16_adafactor_3b",
        "cap_mib": 7300,
        "vocab_size": 32000,
        "mode": "bf16_adafactor",
        "n_layers": 32,
        "d_model": 2816,
        "n_heads": 22,
        "batch_size": 2,
        "micro_steps": 4,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": True,
    },
    {
        "name": "7300_v32k_unified_1b_6b",
        "cap_mib": 7300,
        "vocab_size": 32000,
        "mode": "unified_1b",
        "n_layers": 42,
        "d_model": 3456,
        "n_heads": 27,
        "batch_size": 2,
        "micro_steps": 4,
        "seq_len": 512,
        "int8_checkpoint": True,
        "tied_adafactor_emb": True,
    },
]


def fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    return f"{n / 1e6:.1f}M"


def render_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 Real Host NVML RSS Audit (`v0_22_iso_vram`)",
        "",
        f"- **PyTorch / alloc conf:** `{meta.get('torch', 'unknown')}` / `{meta.get('alloc_conf', '')}`",
        "- **Protocol:** Fresh subprocess per geometry via `probe_vram.py --worker`, 1 warmup + 3 CUDA-event timed macro-steps, `grad_checkpoint=True`, `seq_len=512`.",
        "",
        "| Cap (MiB) | Name | Geometry | Lin. Params | Pers (MiB) | Alloc (MiB) | Resv (MiB) | NVML RSS (MiB) | NVML - Resv | Fits Cap? | ms/step |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    deltas: list[float] = []
    for row in results:
        cap = row["cap_mib"]
        name = row["name"]
        geom = f"{row['n_layers']}L/d{row['d_model']}/{row['n_heads']}H"
        if row.get("status") != "ok":
            reason = row.get("reason", row.get("status", "error"))
            lines.append(
                f"| {cap} | `{name}` | `{geom}` | — | — | — | — | — | — | **NO ({row.get('status')})** | — |"
            )
            continue
        lin_p = fmt_params(int(row["n_linear_params"]))
        pers = float(row.get("persistent_mib", 0.0))
        alloc = float(row["peak_alloc_mib"])
        resv = float(row["peak_reserved_mib"])
        nvml = row.get("nvml_proc_mib")
        ms = float(row["step_ms_median"])
        if nvml is not None:
            nvml_f = float(nvml)
            delta = nvml_f - resv
            deltas.append(delta)
            nvml_s = f"{nvml_f:.1f}"
            delta_s = f"{delta:+.1f}"
            fits_s = "YES" if nvml_f <= cap else f"**NO ({nvml_f - cap:+.1f})**"
        else:
            nvml_s = "n/a"
            delta_s = "n/a"
            fits_s = "n/a"
        lines.append(
            f"| {cap} | `{name}` | `{geom}` | {lin_p} | {pers:.1f} | {alloc:.1f} | {resv:.1f} | {nvml_s} | {delta_s} | {fits_s} | {ms:.1f} |"
        )

    lines.append("")
    lines.append("## Summary: CUDA Context Overhead (`NVML RSS - Peak Reserved`)")
    lines.append("")
    if deltas:
        lines.append(f"- **Measured geometries:** `{len(deltas)} / {len(results)}`")
        lines.append(f"- **Min:** `{min(deltas):+.1f} MiB`")
        lines.append(f"- **Median:** `{statistics.median(deltas):+.1f} MiB`")
        lines.append(f"- **Max:** `{max(deltas):+.1f} MiB`")
    else:
        lines.append("- No non-null `nvml_proc_mib` measurements recorded.")
    lines.append("")
    return "\n".join(lines)


def load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in data.get("results", []):
        if isinstance(row, dict) and "name" in row:
            out[row["name"]] = row
    return out


def save_outputs(results_by_name: dict[str, dict[str, Any]], meta: dict[str, Any]) -> None:
    ordered: list[dict[str, Any]] = []
    for spec in GEOMETRIES:
        if spec["name"] in results_by_name:
            ordered.append(results_by_name[spec["name"]])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"meta": meta, "results": ordered}, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(ordered, meta), encoding="utf-8")


def run_one(spec: dict[str, Any], timeout_s: int, env: dict[str, str]) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(PROBE_SCRIPT),
        "--worker",
        "--mode",
        spec["mode"],
        "--n-layers",
        str(spec["n_layers"]),
        "--d-model",
        str(spec["d_model"]),
        "--n-heads",
        str(spec["n_heads"]),
        "--batch-size",
        str(spec["batch_size"]),
        "--micro-steps",
        str(spec["micro_steps"]),
        "--seq-len",
        str(spec["seq_len"]),
        "--vocab-size",
        str(spec["vocab_size"]),
    ]
    if spec["int8_checkpoint"]:
        cmd.append("--int8-checkpoint")
    if spec.get("tied_emb"):
        cmd.append("--tied-emb")
    if spec["tied_adafactor_emb"]:
        cmd.append("--tied-adafactor-emb")
    if spec.get("micro_beta2_scale"):
        cmd.append("--micro-beta2-scale")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {**spec, "status": "timeout", "elapsed_s": round(time.monotonic() - t0, 2)}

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
            "status": "error",
            "returncode": proc.returncode,
            "reason": (proc.stderr.strip() or proc.stdout.strip())[-300:],
            "elapsed_s": elapsed_s,
        }
    return {**spec, **payload, "elapsed_s": elapsed_s}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Real Host NVML RSS Audit (v0.22)")
    p.add_argument("--no-resume", action="store_true", help="Re-run all geometries from scratch")
    p.add_argument("--timeout-s", type=int, default=240, help="Per-geometry subprocess timeout (s)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    meta: dict[str, Any] = {
        "alloc_conf": env["PYTORCH_CUDA_ALLOC_CONF"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
    except ImportError:
        pass

    results_by_name = {} if args.no_resume else load_existing(OUT_JSON)

    total = len(GEOMETRIES)
    for idx, spec in enumerate(GEOMETRIES, start=1):
        name = spec["name"]
        existing = results_by_name.get(name)
        if existing is not None and existing.get("status") == "ok" and existing.get("nvml_proc_mib") is not None:
            print(
                f"[{idx:2d}/{total}] SKIP {name} (cached nvml={existing['nvml_proc_mib']:.1f} MiB)",
                flush=True,
            )
            continue

        print(
            f"[{idx:2d}/{total}] RUN  {name} ({spec['n_layers']}L/d{spec['d_model']}/{spec['n_heads']}H, "
            f"V={spec['vocab_size']}, mode={spec['mode']})...",
            flush=True,
        )
        res = run_one(spec, timeout_s=args.timeout_s, env=env)
        results_by_name[name] = res
        save_outputs(results_by_name, meta)

        if res.get("status") == "ok":
            print(
                f"        -> ok: alloc={res['peak_alloc_mib']:.1f} resv={res['peak_reserved_mib']:.1f} "
                f"nvml={res.get('nvml_proc_mib')} ms={res['step_ms_median']:.1f} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"        -> {res.get('status')}: {res.get('reason', '')} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    save_outputs(results_by_name, meta)
    print(f"\nSaved:\n  {OUT_JSON}\n  {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
