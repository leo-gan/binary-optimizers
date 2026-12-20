#!/usr/bin/env python3
"""v0.21 Sprint 3 Inference Latency Benchmark: Ampere 2:4 Sparse Ternary vs Dense BF16."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_21_nextgen_ternary.layers import Sparse24TernaryEDLinear  # noqa: E402
from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    SIZE_PRESETS,
    GPTConfig,
    TIMRGPT,
)
from experiments.v0_21_nextgen_ternary.train import pick_device  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"


class Sparse24InferLinear(nn.Module):
    """Inference-only Ampere 2:4 semi-structured linear layer with pre-folded alpha."""

    def __init__(self, src: Sparse24TernaryEDLinear):
        super().__init__()
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.w_sparse = src.export_semi_structured_bf16()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        orig_shape = x_bf16.shape
        out = F.linear(x_bf16.reshape(-1, self.in_features), self.w_sparse)
        return out.reshape(*orig_shape[:-1], self.out_features)


def cuda_bench_ms(fn, *, warmup: int = 20, iters: int = 100) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def bench_gemm_shapes(device: torch.device) -> list[dict[str, Any]]:
    shapes = [
        ("medium", "attn_qkv_o", 512, 512),
        ("medium", "mlp_up_gate", 512, 1408),
        ("medium", "mlp_down", 1408, 512),
        ("large", "attn_qkv_o", 768, 768),
        ("large", "mlp_up_gate", 768, 2048),
        ("large", "mlp_down", 2048, 768),
    ]
    rows: list[dict[str, Any]] = []
    for size, role, in_f, out_f in shapes:
        layer = Sparse24TernaryEDLinear(in_f, out_f, z_max=1.5, seed=0).to(device)
        layer.use_triton = True
        w_dense_bf16 = (layer.unpack_bf16() * layer.alpha.abs().to(dtype=torch.bfloat16)).contiguous()
        w_sparse = layer.export_semi_structured_bf16()
        for bsz in (1, 8):
            m_tokens = bsz * 512
            x = torch.randn(m_tokens, in_f, device=device, dtype=torch.bfloat16)
            dense_ms = cuda_bench_ms(lambda: F.linear(x, w_dense_bf16))
            sparse_ms = cuda_bench_ms(lambda: F.linear(x, w_sparse))
            rows.append(
                {
                    "size": size,
                    "role": role,
                    "in_features": in_f,
                    "out_features": out_f,
                    "batch_size": bsz,
                    "m_tokens": m_tokens,
                    "dense_bf16_ms": round(dense_ms, 4),
                    "sparse24_ms": round(sparse_ms, 4),
                    "ratio_vs_bf16": round(sparse_ms / max(1e-9, dense_ms), 3),
                    "speedup_vs_bf16": round(dense_ms / max(1e-9, sparse_ms), 3),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        del layer, w_dense_bf16, w_sparse
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def _convert_model_to_sparse24_infer(model: TIMRGPT) -> TIMRGPT:
    for blk in model.blocks:
        for attr in ("wq", "wk", "wv", "wo"):
            setattr(blk.attn, attr, Sparse24InferLinear(getattr(blk.attn, attr)))
        for attr in ("w_gate", "w_up", "w_down"):
            setattr(blk.mlp, attr, Sparse24InferLinear(getattr(blk.mlp, attr)))
    return model


def bench_e2e_models(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for size in ("medium", "large"):
        preset = SIZE_PRESETS[size]
        for bsz in (1, 8):
            idx = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)

            # 1. Dense BF16 baseline
            cfg_bf16 = GPTConfig(
                seq_len=512,
                n_layers=preset["n_layers"],
                d_model=preset["d_model"],
                n_heads=preset["n_heads"],
                mode="bf16_adamw",
                grad_checkpoint=False,
                seed=0,
            )
            m_bf16 = TIMRGPT(cfg_bf16).to(device=device, dtype=torch.bfloat16).eval()
            bf16_ms = cuda_bench_ms(lambda: m_bf16(idx), warmup=10, iters=50)
            del m_bf16
            gc.collect()
            torch.cuda.empty_cache()

            # 2. Ampere 2:4 Sparse Ternary
            cfg_sp = GPTConfig(
                seq_len=512,
                n_layers=preset["n_layers"],
                d_model=preset["d_model"],
                n_heads=preset["n_heads"],
                mode="sparse24_adafactor_z15",
                grad_checkpoint=False,
                use_triton=True,
                seed=0,
            )
            m_sp = TIMRGPT(cfg_sp).to(device=device).eval()
            m_sp.tok_emb.to(dtype=torch.bfloat16)
            m_sp.norm_f.to(dtype=torch.bfloat16)
            m_sp.lm_head.to(dtype=torch.bfloat16)
            for blk in m_sp.blocks:
                blk.norm1.to(dtype=torch.bfloat16)
                blk.norm2.to(dtype=torch.bfloat16)
            _convert_model_to_sparse24_infer(m_sp)
            sp_ms = cuda_bench_ms(lambda: m_sp(idx), warmup=10, iters=50)
            del m_sp
            gc.collect()
            torch.cuda.empty_cache()

            # 3. Dense 1-byte Unified Ternary (unpacking on the fly via Triton)
            cfg_dt = GPTConfig(
                seq_len=512,
                n_layers=preset["n_layers"],
                d_model=preset["d_model"],
                n_heads=preset["n_heads"],
                mode="unified_adafactor_z15",
                grad_checkpoint=False,
                use_triton=True,
                seed=0,
            )
            m_dt = TIMRGPT(cfg_dt).to(device=device).eval()
            m_dt.tok_emb.to(dtype=torch.bfloat16)
            m_dt.norm_f.to(dtype=torch.bfloat16)
            m_dt.lm_head.to(dtype=torch.bfloat16)
            for blk in m_dt.blocks:
                blk.norm1.to(dtype=torch.bfloat16)
                blk.norm2.to(dtype=torch.bfloat16)
            dt_ms = cuda_bench_ms(lambda: m_dt(idx), warmup=10, iters=50)
            del m_dt
            gc.collect()
            torch.cuda.empty_cache()

            row = {
                "size": size,
                "batch_size": bsz,
                "seq_len": 512,
                "bf16_ms": round(bf16_ms, 3),
                "sparse24_ms": round(sp_ms, 3),
                "dense_ternary_triton_ms": round(dt_ms, 3),
                "sparse24_vs_bf16": round(sp_ms / max(1e-9, bf16_ms), 3),
                "dense_ternary_vs_bf16": round(dt_ms / max(1e-9, bf16_ms), 3),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def render_sprint3_md(
    gemm_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> str:
    lines = ["# v0.21 Sprint 3 Results — 2:4 Structured-Sparse Ternary (`1.333 bpw`)", ""]

    acc_ids = [
        "S1_med_adafactor_z15_lr0.03",
        "S3_med_sparse24_z15_lr0.03",
        "S1_small_adafactor_z15_lr0.03",
        "S3_small_sparse24_z15_lr0.03",
    ]
    acc_rows = []
    for aid in acc_ids:
        p = out_dir / f"{aid}.json"
        if p.exists():
            acc_rows.append(json.loads(p.read_text()))

    if acc_rows:
        lines.extend(
            [
                "## 1. Training Accuracy Trade-off (2:4 Sparse vs. Dense Ternary on `enwik8`)",
                "",
                "| Arm ID | Size | Mode | Steps | LayerBuf B/p | Final Val BPC | Test BPC | Zero Frac | Time (s) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in acc_rows:
            dyn = r.get("final_dynamics") or {}
            lines.append(
                f"| `{r['arm_id']}` | `{r['size']}` | `{r['mode']}` | {r['steps']} "
                f"| {r['memory']['layer_buffer_bytes_per_param']:.4f} "
                f"| **{r['final_val_bpc']:.4f}** | {r['test_bpc']:.4f} "
                f"| {dyn.get('zero_frac', '—')} | {r['seconds']:.1f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. End-to-End Forward Inference Latency (`T=512`, `B ∈ {1, 8}`, RTX A2000)",
            "",
            "| Size | Batch | Dense BF16 (ms) | Sparse 2:4 (ms) | Dense Ternary Triton (ms) | Sparse 2:4 vs BF16 | Dense Ternary vs BF16 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in e2e_rows:
        lines.append(
            f"| `{r['size']}` | {r['batch_size']} | {r['bf16_ms']:.3f} | **{r['sparse24_ms']:.3f}** "
            f"| {r['dense_ternary_triton_ms']:.3f} | **{r['sparse24_vs_bf16']:.3f}×** "
            f"| {r['dense_ternary_vs_bf16']:.3f}× |"
        )
    lines.append("")

    lines.extend(
        [
            "## 3. Isolated Linear GEMM Latency (`M = B × 512`)",
            "",
            "| Size | Role | Shape `(in → out)` | Batch | Dense BF16 (ms) | Sparse 2:4 (ms) | Ratio vs BF16 |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in gemm_rows:
        lines.append(
            f"| `{r['size']}` | `{r['role']}` | `{r['in_features']} → {r['out_features']}` | {r['batch_size']} "
            f"| {r['dense_bf16_ms']:.4f} | **{r['sparse24_ms']:.4f}** | **{r['ratio_vs_bf16']:.3f}×** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    device = pick_device("cuda")
    gemm_rows = bench_gemm_shapes(device)
    e2e_rows = bench_e2e_models(device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"gemm": gemm_rows, "e2e": e2e_rows}
    (RESULTS_DIR / "sprint3_infer.json").write_text(json.dumps(payload, indent=2) + "\n")
    (RESULTS_DIR / "SPRINT3_RESULTS.md").write_text(render_sprint3_md(gemm_rows, e2e_rows))


if __name__ == "__main__":
    main()
