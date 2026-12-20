#!/usr/bin/env python3
"""v0.21 Sprint 2 Benchmark: Triton Fused Kernel & INT8 Checkpointing vs BF16+AdamW."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_21_nextgen_ternary.model import measure_lm_memory  # noqa: E402
from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    build_model_and_aux_opt,
    collect_cuda_memory_stats,
    pick_device,
    set_seed,
    train_step,
)

RESULTS_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"

CONFIGS: list[dict[str, Any]] = [
    {
        "label": "bf16_adamw",
        "mode": "bf16_adamw",
        "use_triton": False,
        "int8_checkpoint": False,
        "lr_main": 4e-4,
    },
    {
        "label": "adafactor_z15_pytorch",
        "mode": "unified_adafactor_z15",
        "use_triton": False,
        "int8_checkpoint": False,
        "lr_main": 0.03,
    },
    {
        "label": "adafactor_z15_triton",
        "mode": "unified_adafactor_z15",
        "use_triton": True,
        "int8_checkpoint": False,
        "lr_main": 0.03,
    },
    {
        "label": "adafactor_z15_triton_int8ckpt",
        "mode": "unified_adafactor_z15",
        "use_triton": True,
        "int8_checkpoint": True,
        "lr_main": 0.03,
    },
]


def bench_one(
    *,
    label: str,
    mode: str,
    use_triton: bool,
    int8_checkpoint: bool,
    lr_main: float,
    batch_size: int,
    seq_len: int = 512,
    size: str = "medium",
    warmup: int = 5,
    iters: int = 20,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(42)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = aux_opt = None
    try:
        model, aux_opt = build_model_and_aux_opt(
            size=size,
            mode=mode,
            seq_len=seq_len,
            lr_main=lr_main,
            lr_aux=1e-3,
            grad_checkpoint=True,
            int8_checkpoint=int8_checkpoint,
            use_triton=use_triton,
            residual_depth_init=True,
            seed=42,
            device=device,
        )
        model.train()
        x = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)

        for _ in range(warmup):
            train_step(
                model, aux_opt, x, y, lr_main_cur=lr_main, lr_aux_cur=1e-3, device=device
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            train_step(
                model, aux_opt, x, y, lr_main_cur=lr_main, lr_aux_cur=1e-3, device=device
            )
        cuda_mem = collect_cuda_memory_stats(device)
        dt = time.perf_counter() - t0

        mem = measure_lm_memory(model, aux_opt)
        ms_per_step = round((dt / iters) * 1000.0, 2)
        tokens_per_sec = round((iters * batch_size * seq_len) / max(1e-6, dt), 1)
        return {
            "status": "OK",
            "label": label,
            "mode": mode,
            "use_triton": use_triton,
            "int8_checkpoint": int8_checkpoint,
            "size": size,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "persistent_mib": mem["persistent_mib"],
            "bytes_per_linear_param": mem["bytes_per_linear_param"],
            "layer_buffer_bytes_per_param": mem["layer_buffer_bytes_per_param"],
            "peak_alloc_mib": cuda_mem["peak_alloc_mib"],
            "peak_reserved_mib": cuda_mem["peak_reserved_mib"],
            "ms_per_step": ms_per_step,
            "tokens_per_sec": tokens_per_sec,
        }
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "OOM",
            "label": label,
            "mode": mode,
            "use_triton": use_triton,
            "int8_checkpoint": int8_checkpoint,
            "size": size,
            "batch_size": batch_size,
            "seq_len": seq_len,
        }
    finally:
        del model, aux_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def render_sprint2_md(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# v0.21 Sprint 2 Benchmark — `medium` (32.1M, `T=512`, `B ∈ {4, 8, 16, 32}`)",
        "",
        "| Batch | Config | Status | Pers (MiB) | Peak Alloc (MiB) | Peak Resv (MiB) | ms/step | tok/s | vs BF16+AdamW |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(
                f"| {r['batch_size']} | `{r['label']}` | OOM | — | — | — | — | — | — |"
            )
            continue
        ratio = r.get("ratio_vs_bf16_adamw")
        ratio_str = f"{ratio:.3f}×" if ratio is not None else "—"
        lines.append(
            f"| {r['batch_size']} | `{r['label']}` | OK | {r['persistent_mib']:.2f} "
            f"| **{r['peak_alloc_mib']:.2f}** | {r['peak_reserved_mib']:.2f} "
            f"| **{r['ms_per_step']:.2f}** | {r['tokens_per_sec']:.1f} | {ratio_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    device = pick_device("cuda")
    batch_sizes = [4, 8, 16, 32]
    rows: list[dict[str, Any]] = []
    bf16_ms_by_b: dict[int, float] = {}

    for bsz in batch_sizes:
        for cfg in CONFIGS:
            row = bench_one(batch_size=bsz, device=device, **cfg)
            if row["status"] == "OK" and cfg["label"] == "bf16_adamw":
                bf16_ms_by_b[bsz] = row["ms_per_step"]
            rows.append(row)
            print(json.dumps(row), flush=True)

    for row in rows:
        if row["status"] == "OK" and row["batch_size"] in bf16_ms_by_b:
            row["ratio_vs_bf16_adamw"] = round(
                row["ms_per_step"] / bf16_ms_by_b[row["batch_size"]], 3
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "sprint2_bench.json").write_text(json.dumps(rows, indent=2) + "\n")
    (RESULTS_DIR / "SPRINT2_RESULTS.md").write_text(render_sprint2_md(rows))


if __name__ == "__main__":
    main()
