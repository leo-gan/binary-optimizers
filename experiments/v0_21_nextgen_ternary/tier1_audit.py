#!/usr/bin/env python3
"""Tier-1 Systems & Memory Audit for v0.21 Next-Gen Ternary."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_21_nextgen_ternary.bench_sprint3_infer import (  # noqa: E402
    _convert_model_to_sparse24_infer,
    cuda_bench_ms,
)
from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    SIZE_PRESETS,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)
from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    build_model_and_aux_opt,
    collect_cuda_memory_stats,
    pick_device,
    query_nvidia_smi_proc_mib,
    set_seed,
    train_step,
)

OUT_PATH = REPO_ROOT / "results" / "v0_21_nextgen_ternary" / "tier1" / "systems_audit.json"


def _median_iqr(vals: list[float]) -> tuple[float, float]:
    med = float(statistics.median(vals))
    if len(vals) < 4:
        return round(med, 3), 0.0
    qs = statistics.quantiles(vals, n=4)
    return round(med, 3), round(qs[2] - qs[0], 3)


def _probe_single_process_nvml(
    *, mode: str, size: str, batch_size: int, use_triton: bool, int8_ckpt: bool
) -> float | None:
    """Measure isolated process-level GPU memory via nvidia-smi in a fresh subprocess."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--nvml-worker",
        "--mode",
        mode,
        "--size",
        size,
        "--batch-size",
        str(batch_size),
    ]
    if use_triton:
        cmd.append("--use-triton")
    if int8_ckpt:
        cmd.append("--int8-checkpoint")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return data["nvml_proc_mib"]


def _run_nvml_worker(args: argparse.Namespace) -> None:
    before_pids: set[int] = set()
    try:
        out0 = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        for line in out0.stdout.splitlines():
            if line.strip().isdigit():
                before_pids.add(int(line.strip()))
    except (OSError, subprocess.SubprocessError):
        pass

    device = torch.device("cuda")
    set_seed(42)
    lr = 4e-4 if args.mode.startswith("bf16") else 0.03
    model, aux_opt = build_model_and_aux_opt(
        size=args.size,
        mode=args.mode,
        seq_len=512,
        lr_main=lr,
        lr_aux=1e-3,
        grad_checkpoint=True,
        int8_checkpoint=args.int8_checkpoint,
        use_triton=args.use_triton,
        residual_depth_init=True,
        seed=42,
        device=device,
    )
    model.train()
    x = torch.randint(0, 256, (args.batch_size, 512), device=device, dtype=torch.long)
    y = torch.randint(0, 256, (args.batch_size, 512), device=device, dtype=torch.long)
    for _ in range(5):
        train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
    torch.cuda.synchronize(device)
    nvml_mib = query_nvidia_smi_proc_mib()
    if nvml_mib is None:
        try:
            out1 = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            for line in out1.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) not in before_pids:
                    nvml_mib = round(float(parts[1]), 2)
                    break
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    stats = collect_cuda_memory_stats(device)
    stats["nvml_proc_mib"] = nvml_mib
    print(json.dumps(stats))


def audit_persistent_components(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for size in ("small", "medium", "large"):
        for mode in ("bf16_adamw", "bf16_adafactor", "unified_adafactor_z15"):
            lr = 4e-4 if mode.startswith("bf16") else 0.03
            model, aux_opt = build_model_and_aux_opt(
                size=size,
                mode=mode,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                grad_checkpoint=True,
                use_triton=False,
                residual_depth_init=True,
                seed=42,
                device=device,
            )
            x = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
            y = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
            train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
            mem = measure_lm_memory(model, aux_opt)

            opt_state = aux_opt.state
            z_or_w_bytes = 0
            factor_bytes = 0
            step_bytes = 0
            alpha_bytes = 0
            alpha_opt_bytes = 0
            linear_adamw_bytes = 0
            nonlinear_bytes = 0

            block_mods = set(model.block_linears())
            for mod in block_mods:
                if isinstance(mod, nn.Linear):
                    z_or_w_bytes += mod.weight.numel() * mod.weight.element_size()
                    st = opt_state.get(mod.weight, {})
                    linear_adamw_bytes += sum(
                        v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor)
                    )
                else:
                    for name, b in mod.named_buffers():
                        nb = b.numel() * b.element_size()
                        if name in ("z_q", "w_bf16"):
                            z_or_w_bytes += nb
                        elif name in ("r_fp32", "c_fp32"):
                            factor_bytes += nb
                        elif name == "step_count":
                            step_bytes += nb
                    for p in mod.parameters():
                        alpha_bytes += p.numel() * p.element_size()
                        st = opt_state.get(p, {})
                        alpha_opt_bytes += sum(
                            v.numel() * v.element_size()
                            for v in st.values()
                            if isinstance(v, torch.Tensor)
                        )

            nonlin_param_bytes = 0
            nonlin_opt_bytes = 0
            block_param_ids = {id(p) for m in block_mods for p in m.parameters()}
            for p in model.parameters():
                if id(p) not in block_param_ids:
                    nonlin_param_bytes += p.numel() * p.element_size()
                    st = opt_state.get(p, {})
                    nonlin_opt_bytes += sum(
                        v.numel() * v.element_size()
                        for v in st.values()
                        if isinstance(v, torch.Tensor)
                    )
            nonlinear_bytes = nonlin_param_bytes + nonlin_opt_bytes
            n_lin = mem["n_linear_params"]

            # Analytic 32k BPE projection (keeping block params fixed; untied tok_emb + lm_head at 12 B/p)
            d_model = SIZE_PRESETS[size]["d_model"]
            vocab32k_params = 2 * 32000 * d_model
            vocab256_params = 2 * 256 * d_model
            delta_nonlin_bytes = (vocab32k_params - vocab256_params) * 12
            proj_32k_total_mib = (mem["persistent_bytes"] + delta_nonlin_bytes) / (1024 * 1024)
            proj_32k_infer_bytes = (
                (int(round(n_lin * 0.20)) if mode == "unified_adafactor_z15" else n_lin * 2)
                + (nonlin_param_bytes - vocab256_params * 4 + vocab32k_params * 2)
            )

            rows.append(
                {
                    "size": size,
                    "mode": mode,
                    **mem,
                    "z_or_w_bp": round(z_or_w_bytes / n_lin, 4),
                    "factors_bp": round((factor_bytes + step_bytes) / n_lin, 4),
                    "alpha_bp": round(alpha_bytes / n_lin, 4),
                    "alpha_opt_bp": round(alpha_opt_bytes / n_lin, 4),
                    "linear_adamw_opt_bp": round(linear_adamw_bytes / n_lin, 4),
                    "nonlinear_mib": round(nonlinear_bytes / (1024 * 1024), 3),
                    "proj_32k_train_mib": round(proj_32k_total_mib, 2),
                    "proj_32k_infer_mib": round(proj_32k_infer_bytes / (1024 * 1024), 2),
                    "proj_32k_full_timr": round(
                        (mem["persistent_bytes"] + delta_nonlin_bytes) / proj_32k_infer_bytes, 2
                    ),
                }
            )
            del model, aux_opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def audit_training_phases(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        ("bf16_adamw", "bf16_adamw", False, False, 4e-4),
        ("bf16_adafactor", "bf16_adafactor", False, False, 4e-4),
        ("unified_1b_triton", "unified_adafactor_z15", True, False, 0.03),
        ("unified_1b_triton_int8ckpt", "unified_adafactor_z15", True, True, 0.03),
    ]
    for bsz in (8, 32):
        for label, mode, use_tri, int8_ckpt, lr in configs:
            set_seed(42)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            model, aux_opt = build_model_and_aux_opt(
                size="medium",
                mode=mode,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                grad_checkpoint=True,
                int8_checkpoint=int8_ckpt,
                use_triton=use_tri,
                residual_depth_init=True,
                seed=42,
                device=device,
            )
            x = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
            y = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
            # Warmup 1 step so AdamW aux states exist cleanly
            train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            pre_fwd = torch.cuda.memory_allocated(device) / 1048576.0
            aux_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xb = model.tok_emb(x)
                for blk in model.blocks:
                    if model.cfg.int8_checkpoint:
                        from experiments.v0_21_nextgen_ternary.model import (
                            _pack_int8_checkpoint,
                            _unpack_int8_checkpoint,
                        )
                        from torch.utils.checkpoint import checkpoint

                        with torch.autograd.graph.saved_tensors_hooks(
                            _pack_int8_checkpoint, _unpack_int8_checkpoint
                        ):
                            xb = checkpoint(blk, xb, model.rope_cos, model.rope_sin, use_reentrant=False)
                    else:
                        from torch.utils.checkpoint import checkpoint

                        xb = checkpoint(blk, xb, model.rope_cos, model.rope_sin, use_reentrant=False)
                post_ckpt = torch.cuda.memory_allocated(device) / 1048576.0
                logits = model.lm_head(model.norm_f(xb))
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1)
                )
            post_logits = torch.cuda.memory_allocated(device) / 1048576.0
            del xb, logits
            loss.backward()
            del loss
            post_bwd = torch.cuda.memory_allocated(device) / 1048576.0
            peak_bwd = torch.cuda.max_memory_allocated(device) / 1048576.0
            if mode == "bf16_adamw":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            aux_opt.step()
            model.clamp_alphas_(1e-4)
            torch.cuda.synchronize(device)
            peak_total = torch.cuda.max_memory_allocated(device) / 1048576.0
            peak_resv = torch.cuda.max_memory_reserved(device) / 1048576.0

            rows.append(
                {
                    "batch_size": bsz,
                    "label": label,
                    "pre_fwd_mib": round(pre_fwd, 2),
                    "ckpt_saved_delta_mib": round(post_ckpt - pre_fwd, 2),
                    "logits_ce_delta_mib": round(post_logits - post_ckpt, 2),
                    "retained_grads_delta_mib": round(post_bwd - pre_fwd, 2),
                    "peak_bwd_mib": round(peak_bwd, 2),
                    "peak_alloc_mib": round(peak_total, 2),
                    "peak_reserved_mib": round(peak_resv, 2),
                }
            )
            del model, aux_opt, x, y
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def audit_training_timings_and_nvml(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        ("bf16_adamw", "bf16_adamw", False, False, 4e-4),
        ("bf16_adafactor", "bf16_adafactor", False, False, 4e-4),
        ("unified_1b_triton", "unified_adafactor_z15", True, False, 0.03),
        ("unified_1b_triton_int8ckpt", "unified_adafactor_z15", True, True, 0.03),
    ]
    for bsz in (4, 8, 16, 32):
        adamw_med = None
        for label, mode, use_tri, int8_ckpt, lr in configs:
            nvml_mib = _probe_single_process_nvml(
                mode=mode, size="medium", batch_size=bsz, use_triton=use_tri, int8_ckpt=int8_ckpt
            )
            set_seed(42)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            model, aux_opt = build_model_and_aux_opt(
                size="medium",
                mode=mode,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                grad_checkpoint=True,
                int8_checkpoint=int8_ckpt,
                use_triton=use_tri,
                residual_depth_init=True,
                seed=42,
                device=device,
            )
            model.train()
            x = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
            y = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
            for _ in range(5):
                train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            trial_ms: list[float] = []
            for _ in range(5):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(10):
                    train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
                torch.cuda.synchronize(device)
                trial_ms.append(((time.perf_counter() - t0) / 10.0) * 1000.0)

            stats = collect_cuda_memory_stats(device)
            med_ms, iqr_ms = _median_iqr(trial_ms)
            if label == "bf16_adamw":
                adamw_med = med_ms
            rows.append(
                {
                    "batch_size": bsz,
                    "label": label,
                    "ms_per_step_median": med_ms,
                    "ms_per_step_iqr": iqr_ms,
                    "ratio_vs_adamw": round(med_ms / max(1e-6, adamw_med), 3) if adamw_med else 1.0,
                    "peak_alloc_mib": stats["peak_alloc_mib"],
                    "peak_reserved_mib": stats["peak_reserved_mib"],
                    "nvml_proc_mib": nvml_mib,
                }
            )
            del model, aux_opt, x, y
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def audit_sparse24_storage_and_latency(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for size in ("medium", "large"):
        preset = SIZE_PRESETS[size]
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

        n_lin = sum(m.num_connections() for m in m_sp.block_linears())
        disk_1333_bytes = sum(m.export_packed_sparse24().numel() * 2 for m in m_sp.block_linears())
        alpha_bytes = sum(m.alpha.numel() * m.alpha.element_size() for m in m_sp.block_linears())

        t0 = time.perf_counter()
        _convert_model_to_sparse24_infer(m_sp)
        torch.cuda.synchronize(device)
        convert_ms = (time.perf_counter() - t0) * 1000.0
        runtime_sparse_bytes = 0
        for blk in m_sp.blocks:
            for attr in ("wq", "wk", "wv", "wo"):
                runtime_sparse_bytes += getattr(blk.attn, attr).w_sparse.packed.nbytes
            for attr in ("w_gate", "w_up", "w_down"):
                runtime_sparse_bytes += getattr(blk.mlp, attr).w_sparse.packed.nbytes

        # Measure latency median/IQR across 5 trials (50 iters each) for B in (1, 8)
        lat: dict[int, dict[str, Any]] = {}
        for bsz in (1, 8):
            idx = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
            sp_trials = [cuda_bench_ms(lambda: m_sp(idx), warmup=5, iters=50) for _ in range(5)]
            sp_med, sp_iqr = _median_iqr(sp_trials)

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
            bf_trials = [cuda_bench_ms(lambda: m_bf16(idx), warmup=5, iters=50) for _ in range(5)]
            bf_med, bf_iqr = _median_iqr(bf_trials)
            del m_bf16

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
            dt_trials = [cuda_bench_ms(lambda: m_dt(idx), warmup=5, iters=50) for _ in range(5)]
            dt_med, dt_iqr = _median_iqr(dt_trials)
            del m_dt

            lat[bsz] = {
                "bf16_med_ms": bf_med,
                "bf16_iqr_ms": bf_iqr,
                "sparse24_med_ms": sp_med,
                "sparse24_iqr_ms": sp_iqr,
                "dense_ternary_med_ms": dt_med,
                "dense_ternary_iqr_ms": dt_iqr,
                "sparse24_vs_bf16": round(sp_med / max(1e-6, bf_med), 3),
                "dense_ternary_vs_bf16": round(dt_med / max(1e-6, bf_med), 3),
            }

        rows.append(
            {
                "size": size,
                "n_linear_params": int(n_lin),
                "disk_sparse_weights_mib": round(disk_1333_bytes / 1048576.0, 3),
                "disk_sparse_with_alpha_mib": round((disk_1333_bytes + alpha_bytes) / 1048576.0, 3),
                "disk_bp": round(disk_1333_bytes / n_lin, 4),
                "runtime_bf16_sparse_mib": round(runtime_sparse_bytes / 1048576.0, 3),
                "runtime_bf16_sparse_bp": round(runtime_sparse_bytes / n_lin, 4),
                "dense_bf16_mib": round((n_lin * 2) / 1048576.0, 3),
                "convert_ms": round(convert_ms, 2),
                "latency": lat,
            }
        )
        del m_sp
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Tier-1 Systems & Memory Audit")
    p.add_argument("--nvml-worker", action="store_true")
    p.add_argument("--mode", type=str, default="unified_adafactor_z15")
    p.add_argument("--size", type=str, default="medium")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--use-triton", action="store_true")
    p.add_argument("--int8-checkpoint", action="store_true")
    args = p.parse_args()

    if args.nvml_worker:
        _run_nvml_worker(args)
        return

    device = pick_device("cuda")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "persistent_components": audit_persistent_components(device),
        "training_phases": audit_training_phases(device),
        "training_timings_and_nvml": audit_training_timings_and_nvml(device),
        "sparse24_audit": audit_sparse24_storage_and_latency(device),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Tier-1 audit to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
