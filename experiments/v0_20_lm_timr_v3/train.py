#!/usr/bin/env python3
"""v0.20 Transformer LM TIMR Paper v3: Tuned Baselines, Mechanistic Controls, 10k Horizon, & Systems Audit."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_20_lm_timr_v3.model import (  # noqa: E402
    SIZE_PRESETS,
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    audit_model_memory_components,
    measure_lm_memory,
)

DATA_PATH = REPO_ROOT / "data" / "enwik8"
RESULTS_DIR = REPO_ROOT / "results" / "v0_20_lm_timr_v3"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def query_nvidia_smi_proc_mib() -> float | None:
    """Query process-level GPU memory (MiB) via nvidia-smi for the current PID."""
    pid = os.getpid()
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return round(float(parts[1]), 2)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def collect_cuda_memory_stats(device: torch.device) -> dict[str, float | None]:
    if device.type != "cuda":
        return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0, "nvml_proc_mib": None}
    torch.cuda.synchronize(device)
    return {
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / 1048576.0, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 1048576.0, 2),
        "nvml_proc_mib": query_nvidia_smi_proc_mib(),
    }


def load_enwik8_splits(
    path: Path = DATA_PATH,
) -> tuple[np.memmap, np.memmap, np.memmap]:
    if not path.exists():
        raise FileNotFoundError(f"enwik8 file not found at {path}")
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    if mm.size != 100_000_000:
        raise ValueError(f"Expected 100,000,000 bytes in enwik8, got {mm.size}")
    return mm[:90_000_000], mm[90_000_000:95_000_000], mm[95_000_000:]


def sample_batch(
    data: np.ndarray | np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = starts[:, None] + np.arange(seq_len + 1)[None, :]
    chunk = torch.from_numpy(np.asarray(data[offsets], dtype=np.int64))
    x = chunk[:, :-1].to(device=device, non_blocking=True)
    y = chunk[:, 1:].to(device=device, non_blocking=True)
    return x, y


def fixed_eval_batch(
    data: np.ndarray | np.memmap, batch_size: int, seq_len: int, device: torch.device
) -> torch.Tensor:
    starts = np.arange(batch_size, dtype=np.int64) * seq_len
    offsets = starts[:, None] + np.arange(seq_len)[None, :]
    chunk = torch.from_numpy(np.asarray(data[offsets], dtype=np.int64))
    return chunk.to(device=device, non_blocking=True)


@torch.no_grad()
def evaluate_bpc(
    model: TIMRGPT,
    val_data: np.ndarray | np.memmap,
    *,
    batch_size: int = 8,
    seq_len: int = 512,
    n_batches: int = 64,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    max_start = len(val_data) - seq_len - 1
    total_seqs = n_batches * batch_size
    stride = max(1, max_start // total_seqs)
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    for b in range(n_batches):
        starts = np.array(
            [((b * batch_size + i) * stride) % max_start for i in range(batch_size)],
            dtype=np.int64,
        )
        offsets = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = torch.from_numpy(np.asarray(val_data[offsets], dtype=np.int64))
        x = chunk[:, :-1].to(device=device, non_blocking=True)
        y = chunk[:, 1:].to(device=device, non_blocking=True)
        with autocast_ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        total_loss += float(loss.item())

    if was_training:
        model.train()
    return (total_loss / n_batches) / math.log(2.0)


def cosine_lr_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return step / max(1, warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model_and_aux_opt(
    *,
    size: str = "medium",
    mode: str,
    seq_len: int = 512,
    lr_main: float,
    lr_aux: float = 1e-3,
    v_quant: str = "linear",
    beta1: float = 0.9,
    beta2: float = 0.95,
    clip_mode: str | None = None,
    weight_decay: float = 0.01,
    seed: int = 0,
    grad_checkpoint: bool = True,
    residual_depth_init: bool = False,
    n_layers: int | None = None,
    d_model: int | None = None,
    n_heads: int | None = None,
    device: torch.device,
) -> tuple[TIMRGPT, torch.optim.Optimizer]:
    preset = SIZE_PRESETS[size] if None in (n_layers, d_model, n_heads) else {}
    resolved_clip = clip_mode if clip_mode is not None else ("global" if mode == "bf16_adamw" else "per_layer")
    cfg = GPTConfig(
        seq_len=seq_len,
        n_layers=int(n_layers) if n_layers is not None else preset["n_layers"],
        d_model=int(d_model) if d_model is not None else preset["d_model"],
        n_heads=int(n_heads) if n_heads is not None else preset["n_heads"],
        mode=mode,
        v_quant=v_quant,
        beta1=beta1,
        beta2=beta2,
        clip_mode=resolved_clip,
        weight_decay=weight_decay,
        grad_checkpoint=grad_checkpoint,
        residual_depth_init=residual_depth_init,
        seed=seed,
    )
    model = TIMRGPT(cfg).to(device)
    if mode == "bf16_adamw":
        decay_params = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_params = [p for p in model.parameters() if p.ndim < 2]
        aux_opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(weight_decay)},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=lr_main,
            betas=(beta1, beta2),
        )
    else:
        aux_opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr_aux,
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        model.set_layer_lr(lr_main)
    return model, aux_opt


def _apply_clip_and_step(
    model: TIMRGPT,
    aux_opt: torch.optim.Optimizer,
    *,
    collect_grad_norm: bool,
) -> tuple[float, float | None]:
    """Execute gradient clipping (per_layer or global), pending layer steps, and aux_opt.step()."""
    clip_mode = model.cfg.clip_mode
    aux_grad_sq = 0.0
    global_pre_clip_norm: float | None = None

    if model.cfg.mode == "bf16_adamw":
        if clip_mode == "global":
            total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            aux_grad_sq = total_norm * total_norm
            global_pre_clip_norm = total_norm
        else:
            sq_sum = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    gn = float(torch.linalg.vector_norm(p.grad).item())
                    sq_sum += gn * gn
                    if gn > 1.0:
                        p.grad.mul_(1.0 / (gn + 1e-6))
            aux_grad_sq = sq_sum
            global_pre_clip_norm = math.sqrt(sq_sum)
    else:
        if clip_mode == "global":
            aux_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    gn = float(torch.linalg.vector_norm(p.grad).item())
                    aux_sq += gn * gn
            layer_sq = 0.0
            for layer in model.fused_layers():
                if layer._pending_grad is not None:
                    gn = float(torch.linalg.vector_norm(layer._pending_grad).item())
                    layer_sq += gn * gn
            total_norm = math.sqrt(aux_sq + layer_sq)
            if total_norm > 1.0:
                scale = 1.0 / (total_norm + 1e-6)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale)
                for layer in model.fused_layers():
                    if layer._pending_grad is not None:
                        layer._pending_grad.mul_(scale)
            model.step_pending_layers()
            aux_grad_sq = aux_sq + layer_sq
            global_pre_clip_norm = total_norm
        elif collect_grad_norm:
            aux_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    gn = float(torch.linalg.vector_norm(p.grad).item())
                    aux_sq += gn * gn
            aux_grad_sq = aux_sq

    aux_opt.step()
    model.clamp_alphas_(1e-4)
    return aux_grad_sq, global_pre_clip_norm


def train_step(
    model: TIMRGPT,
    aux_opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    lr_main_cur: float,
    lr_aux_cur: float,
    device: torch.device,
    return_step_metrics: bool = False,
) -> float | tuple[float, dict[str, float | None]]:
    aux_opt.zero_grad(set_to_none=True)
    if model.cfg.mode == "bf16_adamw":
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_main_cur
    else:
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_aux_cur
        model.set_layer_lr(lr_main_cur)
        use_global = model.cfg.clip_mode == "global"
        model.set_fused_update(not use_global)
        model.set_per_layer_clip(not use_global)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with autocast_ctx:
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
    loss.backward()

    aux_grad_sq, global_norm = _apply_clip_and_step(
        model, aux_opt, collect_grad_norm=return_step_metrics
    )
    loss_val = float(loss.item())
    if not return_step_metrics:
        return loss_val

    metrics = model.collect_step_metrics(aux_grad_sq=aux_grad_sq)
    if global_norm is not None:
        metrics["grad_norm"] = round(global_norm, 5)
    return loss_val, metrics


def run_lm_arm(
    *,
    arm_id: str,
    size: str = "medium",
    mode: str,
    steps: int,
    batch_size: int = 8,
    seq_len: int = 512,
    lr_main: float,
    lr_aux: float = 1e-3,
    v_quant: str = "linear",
    beta1: float = 0.9,
    beta2: float = 0.95,
    clip_mode: str | None = None,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    eval_every: int = 500,
    eval_batches: int = 64,
    step_log_every: int = 1,
    grad_checkpoint: bool = True,
    residual_depth_init: bool = True,
    n_layers: int | None = None,
    d_model: int | None = None,
    n_heads: int | None = None,
    seed: int = 42,
    device: torch.device,
    train_data: np.ndarray | np.memmap,
    val_data: np.ndarray | np.memmap,
    test_data: np.ndarray | np.memmap | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model, aux_opt = build_model_and_aux_opt(
        size=size,
        mode=mode,
        seq_len=seq_len,
        lr_main=lr_main,
        lr_aux=lr_aux,
        v_quant=v_quant,
        beta1=beta1,
        beta2=beta2,
        clip_mode=clip_mode,
        weight_decay=weight_decay,
        seed=seed,
        grad_checkpoint=grad_checkpoint,
        residual_depth_init=residual_depth_init,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    var_batch = fixed_eval_batch(val_data, batch_size=batch_size, seq_len=seq_len, device=device)
    init_residual_vars = model.measure_residual_variances(var_batch)
    del var_batch

    init_bpc = evaluate_bpc(
        model, val_data, batch_size=batch_size, seq_len=seq_len, n_batches=eval_batches, device=device
    )
    history: list[dict[str, Any]] = [
        {"step": 0, "tokens": 0, "elapsed_sec": 0.0, "val_bpc": round(init_bpc, 4)}
    ]
    step_trace: dict[str, list[Any]] = {
        "step": [],
        "train_loss": [],
        "grad_norm": [],
        "flip_rate": [],
        "update_rms": [],
    }
    best_bpc = init_bpc
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        is_eval = (step % eval_every == 0) or (step == steps)
        is_log = (step_log_every > 0 and (step % step_log_every == 0)) or is_eval
        factor = cosine_lr_factor(step, steps, warmup_steps)
        x, y = sample_batch(train_data, batch_size, seq_len, rng, device)
        if is_log:
            model.set_record_step_stats(True)
        out = train_step(
            model,
            aux_opt,
            x,
            y,
            lr_main_cur=lr_main * factor,
            lr_aux_cur=lr_aux * factor,
            device=device,
            return_step_metrics=is_log,
        )
        if is_log:
            model.set_record_step_stats(False)
            loss_val, metrics = out  # type: ignore[misc]
            step_trace["step"].append(step)
            step_trace["train_loss"].append(round(loss_val, 5))
            step_trace["grad_norm"].append(metrics["grad_norm"])
            step_trace["flip_rate"].append(metrics["flip_rate"])
            step_trace["update_rms"].append(metrics["update_rms"])
        else:
            loss_val = float(out)  # type: ignore[arg-type]

        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss at step {step} for {arm_id}")
        if is_eval:
            val_bpc = evaluate_bpc(
                model,
                val_data,
                batch_size=batch_size,
                seq_len=seq_len,
                n_batches=eval_batches,
                device=device,
            )
            best_bpc = min(best_bpc, val_bpc)
            elapsed = round(time.perf_counter() - t0, 2)
            dyn = model.collect_dynamics()
            dyn["grad_norm"] = metrics["grad_norm"]
            history.append(
                {
                    "step": step,
                    "tokens": step * batch_size * seq_len,
                    "elapsed_sec": elapsed,
                    "train_loss": round(loss_val, 4),
                    "val_bpc": round(val_bpc, 4),
                    "dynamics": dyn,
                }
            )
            print(
                f"[{arm_id}] step {step:04d}/{steps} "
                f"loss={loss_val:.3f} val_bpc={val_bpc:.4f} "
                f"gn={dyn['grad_norm']} v0={dyn['sqrt_v_zero_frac']} flip={dyn['flip_rate']} "
                f"sat={dyn['residual_sat_frac']} ({elapsed:.1f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    cuda_mem = collect_cuda_memory_stats(device)
    test_bpc = (
        round(
            evaluate_bpc(
                model,
                test_data,
                batch_size=batch_size,
                seq_len=seq_len,
                n_batches=eval_batches,
                device=device,
            ),
            4,
        )
        if test_data is not None
        else None
    )
    mem_audit = audit_model_memory_components(model, aux_opt)
    mem = measure_lm_memory(model, aux_opt)
    final_dynamics = model.collect_dynamics()
    if step_trace["grad_norm"]:
        final_dynamics["grad_norm"] = step_trace["grad_norm"][-1]
    tokens_total = steps * batch_size * seq_len
    result = {
        "arm_id": arm_id,
        "size": size,
        "mode": mode,
        "v_quant": v_quant,
        "beta1": beta1,
        "beta2": beta2,
        "clip_mode": model.cfg.clip_mode,
        "weight_decay": weight_decay,
        "residual_depth_init": residual_depth_init,
        "grad_checkpoint": grad_checkpoint,
        "seed": seed,
        "lr_main": lr_main,
        "lr_aux": lr_aux,
        "steps": steps,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens": tokens_total,
        "init_val_bpc": round(init_bpc, 4),
        "final_val_bpc": history[-1]["val_bpc"],
        "best_val_bpc": round(best_bpc, 4),
        "test_bpc": test_bpc,
        "init_residual_vars": init_residual_vars,
        "final_dynamics": final_dynamics,
        "peak_alloc_mib": cuda_mem["peak_alloc_mib"],
        "peak_reserved_mib": cuda_mem["peak_reserved_mib"],
        "nvml_proc_mib": cuda_mem["nvml_proc_mib"],
        "seconds": round(dt, 2),
        "tokens_per_sec": round(tokens_total / max(1e-6, dt), 1),
        "memory": mem,
        "memory_audit": mem_audit,
        "history": history,
        "step_trace": step_trace,
    }
    del model, aux_opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def probe_memory_and_speed(
    *,
    size: str = "medium",
    mode: str,
    batch_size: int = 8,
    seq_len: int = 512,
    grad_checkpoint: bool = True,
    residual_depth_init: bool = True,
    v_quant: str = "linear",
    clip_mode: str | None = None,
    n_layers: int | None = None,
    d_model: int | None = None,
    n_heads: int | None = None,
    warmup: int = 3,
    iters: int = 10,
    device: torch.device,
) -> dict[str, Any]:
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
            lr_main=1e-3 if "adam" in mode or "rms" in mode else 0.02,
            lr_aux=1e-3,
            v_quant=v_quant,
            clip_mode=clip_mode,
            seed=0,
            grad_checkpoint=grad_checkpoint,
            residual_depth_init=residual_depth_init,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            device=device,
        )
        model.train()
        x = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)

        for _ in range(warmup):
            train_step(model, aux_opt, x, y, lr_main_cur=1e-3, lr_aux_cur=1e-3, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            train_step(model, aux_opt, x, y, lr_main_cur=1e-3, lr_aux_cur=1e-3, device=device)
        cuda_mem = collect_cuda_memory_stats(device)
        dt = time.perf_counter() - t0

        mem = measure_lm_memory(model, aux_opt)
        return {
            "status": "OK",
            "size": size,
            "mode": mode,
            "clip_mode": model.cfg.clip_mode,
            "grad_checkpoint": grad_checkpoint,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "n_layers": model.cfg.n_layers,
            "d_model": model.cfg.d_model,
            "n_linear_params": mem["n_linear_params"],
            "n_total_params": mem["n_total_params"],
            "persistent_mib": mem["persistent_mib"],
            "bytes_per_linear_param": mem["bytes_per_linear_param"],
            "full_model_bytes_per_linear_param": mem["full_model_bytes_per_linear_param"],
            "full_model_bytes_per_total_param": mem["full_model_bytes_per_total_param"],
            "peak_alloc_mib": cuda_mem["peak_alloc_mib"],
            "peak_reserved_mib": cuda_mem["peak_reserved_mib"],
            "nvml_proc_mib": cuda_mem["nvml_proc_mib"],
            "ms_per_step": round((dt / iters) * 1000.0, 2),
            "tokens_per_sec": round((iters * batch_size * seq_len) / max(1e-6, dt), 1),
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "OOM", "size": size, "mode": mode, "batch_size": batch_size}
    finally:
        del model, aux_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _cuda_alloc_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return round(torch.cuda.memory_allocated(device) / 1048576.0, 2)


def _cuda_max_alloc_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return round(torch.cuda.max_memory_allocated(device) / 1048576.0, 2)


def _cuda_reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def profile_peak_vram_phases(
    *,
    size: str = "medium",
    mode: str,
    grad_checkpoint: bool = True,
    batch_size: int = 8,
    seq_len: int = 512,
    clip_mode: str | None = None,
    device: torch.device,
) -> dict[str, Any]:
    """Profile Peak PyTorch Allocated memory phase-by-phase across one training step."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = aux_opt = None
    try:
        lr = 1e-3 if "adam" in mode or "rms" in mode else 0.02
        model, aux_opt = build_model_and_aux_opt(
            size=size,
            mode=mode,
            seq_len=seq_len,
            lr_main=lr,
            lr_aux=1e-3,
            clip_mode=clip_mode,
            seed=0,
            grad_checkpoint=grad_checkpoint,
            residual_depth_init=True,
            device=device,
        )
        model.train()
        x = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)

        # Warmup step so Adam/aux_opt states and LUT caches are materialized
        train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)

        aux_opt.zero_grad(set_to_none=True)
        if model.cfg.mode == "bf16_adamw":
            for pg in aux_opt.param_groups:
                pg["lr"] = lr
        else:
            for pg in aux_opt.param_groups:
                pg["lr"] = 1e-3
            model.set_layer_lr(lr)
            use_global = model.cfg.clip_mode == "global"
            model.set_fused_update(not use_global)
            model.set_per_layer_clip(not use_global)

        audit = audit_model_memory_components(model, aux_opt)
        persistent_mib = _cuda_alloc_mib(device)

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )

        # Phase 1: Forward through transformer blocks
        _cuda_reset_peak(device)
        with autocast_ctx:
            x_h = model.tok_emb(x)
            for blk in model.blocks:
                if model.training and model.cfg.grad_checkpoint:
                    x_h = checkpoint(blk, x_h, model.rope_cos, model.rope_sin, use_reentrant=False)
                else:
                    x_h = blk(x_h, model.rope_cos, model.rope_sin)
        after_blocks_alloc_mib = _cuda_alloc_mib(device)
        blocks_forward_peak_mib = _cuda_max_alloc_mib(device)

        # Phase 2: Logits + FP32 Cross-Entropy
        _cuda_reset_peak(device)
        with autocast_ctx:
            x_h = model.norm_f(x_h)
            logits = model.lm_head(x_h)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        del x_h
        after_logits_loss_alloc_mib = _cuda_alloc_mib(device)
        forward_peak_alloc_mib = _cuda_max_alloc_mib(device)

        # Phase 3: Backward + fused layer update workspace tracking
        max_before_update = [0.0]
        max_during_update = [0.0]
        patched: list[tuple[Any, str, Callable[..., Any]]] = []

        for layer in model.fused_layers():
            attr = "apply_ed_grad_" if hasattr(layer, "apply_ed_grad_") else "apply_dense_grad_"
            orig_fn = getattr(layer, attr)
            patched.append((layer, attr, orig_fn))

            def _make_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                def _wrapped(g: torch.Tensor) -> Any:
                    max_before_update[0] = max(max_before_update[0], _cuda_max_alloc_mib(device))
                    _cuda_reset_peak(device)
                    out = fn(g)
                    max_during_update[0] = max(max_during_update[0], _cuda_max_alloc_mib(device))
                    _cuda_reset_peak(device)
                    return out

                return _wrapped

            setattr(layer, attr, _make_wrapper(orig_fn))

        _cuda_reset_peak(device)
        try:
            loss.backward()
        finally:
            for layer, attr, orig_fn in patched:
                setattr(layer, attr, orig_fn)

        tail_bwd_peak = _cuda_max_alloc_mib(device)
        if patched and model.cfg.clip_mode != "global":
            max_before_update_mib = max(max_before_update[0], tail_bwd_peak)
            max_during_update_mib = max_during_update[0]
        else:
            max_before_update_mib = tail_bwd_peak
            max_during_update_mib = tail_bwd_peak

        del logits, loss
        after_backward_alloc_mib = _cuda_alloc_mib(device)

        # Phase 4: Clip + aux_opt.step() (+ pending layer steps if global clip)
        _cuda_reset_peak(device)
        _apply_clip_and_step(model, aux_opt, collect_grad_norm=False)
        after_step_peak_alloc_mib = _cuda_max_alloc_mib(device)

        cuda_mem = collect_cuda_memory_stats(device)
        overall_peak_alloc_mib = round(
            max(
                blocks_forward_peak_mib,
                forward_peak_alloc_mib,
                max_before_update_mib,
                max_during_update_mib,
                after_step_peak_alloc_mib,
            ),
            2,
        )

        return {
            "status": "OK",
            "size": size,
            "mode": mode,
            "clip_mode": model.cfg.clip_mode,
            "grad_checkpoint": grad_checkpoint,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "persistent_audit_mib": audit["persistent_mib"],
            "persistent_mib": persistent_mib,
            "after_blocks_alloc_mib": after_blocks_alloc_mib,
            "blocks_forward_peak_mib": blocks_forward_peak_mib,
            "after_logits_loss_alloc_mib": after_logits_loss_alloc_mib,
            "forward_peak_alloc_mib": forward_peak_alloc_mib,
            "max_alloc_before_layer_update_mib": round(max_before_update_mib, 2),
            "max_alloc_during_layer_update_mib": round(max_during_update_mib, 2),
            "after_backward_alloc_mib": after_backward_alloc_mib,
            "after_step_peak_alloc_mib": after_step_peak_alloc_mib,
            "overall_peak_alloc_mib": overall_peak_alloc_mib,
            "overall_peak_reserved_mib": cuda_mem["peak_reserved_mib"],
            "nvml_proc_mib": cuda_mem["nvml_proc_mib"],
            "checkpoint_saved_mib": round(max(0.0, after_blocks_alloc_mib - persistent_mib), 2),
            "logits_ce_mib": round(max(0.0, forward_peak_alloc_mib - after_blocks_alloc_mib), 2),
            "backward_recompute_delta_mib": round(
                max(0.0, max_before_update_mib - after_blocks_alloc_mib), 2
            ),
            "transient_update_workspace_mib": round(
                max(0.0, max_during_update_mib - max_before_update_mib), 2
            ),
            "retained_grad_mib": round(max(0.0, after_backward_alloc_mib - persistent_mib), 2),
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "OOM", "size": size, "mode": mode, "grad_checkpoint": grad_checkpoint}
    finally:
        del model, aux_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Compute exact two-sided Student-t p-value without scipy."""
    if df <= 0 or not math.isfinite(t_abs):
        return 1.0 if df <= 0 else 0.0
    if df == 2:
        return max(0.0, min(1.0, 1.0 - t_abs / math.sqrt(t_abs * t_abs + 2.0)))
    if df == 1:
        return max(0.0, min(1.0, 1.0 - (2.0 / math.pi) * math.atan(t_abs)))
    # Composite Simpson integration of t PDF from 0 to t_abs
    n = 1000
    h = t_abs / n
    coeff = math.exp(
        math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)
    ) / math.sqrt(df * math.pi)

    def pdf(u: float) -> float:
        return coeff * ((1.0 + (u * u) / df) ** (-0.5 * (df + 1)))

    total = pdf(0.0) + pdf(t_abs)
    for i in range(1, n):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    cdf_half = (h / 3.0) * total
    return max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))


def paired_stats(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    """Compute paired mean/std, exact paired t-test p-value, and 10k-resample 95% bootstrap CI."""
    if len(vals_a) != len(vals_b) or not vals_a:
        return {"n": 0, "mean": 0.0, "std": 0.0, "t_stat": 0.0, "p_value": 1.0, "ci95": [0.0, 0.0]}
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diffs)
    mean = float(diffs.mean())
    std = float(diffs.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0.0:
        t_stat = mean / (std / math.sqrt(n))
        p_val = _student_t_two_sided_p(abs(t_stat), n - 1)
    else:
        t_stat = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
        p_val = 1.0 if mean == 0.0 else 0.0
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(10000, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "t_stat": round(t_stat, 3) if math.isfinite(t_stat) else None,
        "p_value": round(p_val, 5),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
    }


def _run_or_reuse_arm(
    *,
    arm_id: str,
    out_dir: Path,
    reuse: bool,
    train_data: np.ndarray | np.memmap,
    val_data: np.ndarray | np.memmap,
    test_data: np.ndarray | np.memmap | None = None,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{arm_id}.json"
    if reuse and path.exists():
        res = json.loads(path.read_text())
        print(
            f"[REUSED {arm_id}] val_bpc={res['best_val_bpc']:.4f} alloc={res['peak_alloc_mib']} MiB",
            flush=True,
        )
        return res
    res = run_lm_arm(
        arm_id=arm_id,
        device=device,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        **kwargs,
    )
    path.write_text(json.dumps(res, indent=2) + "\n")
    return res


def _write_json_and_md(json_path: Path, payload: dict[str, Any], md_path: Path, md_text: str) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md_path.write_text(md_text + "\n")
    print(f"\nSaved {json_path} and {md_path}", flush=True)


# ---------------------------------------------------------------------------
# Phase P1: Tuned Dense Baselines
# ---------------------------------------------------------------------------

def run_p1_med_sweep(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p1" / "med_sweep"

    sweep_lrs = [4e-4, 6e-4, 8e-4, 1.2e-3]
    runs: list[dict[str, Any]] = []
    common = dict(
        size="medium",
        steps=2500,
        batch_size=8,
        seq_len=512,
        lr_aux=1e-3,
        v_quant="linear",
        weight_decay=0.01,
        grad_checkpoint=True,
        residual_depth_init=True,
        eval_every=500,
    )

    print("=== Phase P1.1: Medium 2,500-Step Dense LR Sweep (seed=42, warmup=125) ===", flush=True)
    for mode, c_mode in [("bf16_adamw", "global"), ("bf16_adam8bit", "per_layer")]:
        for lr in sweep_lrs:
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P1_med_{mode}_{c_mode}_w125_lr{lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    mode=mode,
                    clip_mode=c_mode,
                    warmup_steps=125,
                    lr_main=lr,
                    seed=42,
                    **common,
                )
            )

    best_adamw = min(
        (r for r in runs if r["mode"] == "bf16_adamw" and r["clip_mode"] == "global"),
        key=lambda r: r["best_val_bpc"],
    )
    best_adam8 = min(
        (r for r in runs if r["mode"] == "bf16_adam8bit" and r["clip_mode"] == "per_layer"),
        key=lambda r: r["best_val_bpc"],
    )

    print(
        f"\n=== Phase P1.1b: Warmup & Clip-Mode Checks "
        f"(best adamw lr={best_adamw['lr_main']:g}, best adam8bit lr={best_adam8['lr_main']:g}) ===",
        flush=True,
    )
    for mode, c_mode, best_lr in [
        ("bf16_adamw", "global", best_adamw["lr_main"]),
        ("bf16_adam8bit", "per_layer", best_adam8["lr_main"]),
    ]:
        for wu in (50, 150):
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P1_med_{mode}_{c_mode}_w{wu}_lr{best_lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    mode=mode,
                    clip_mode=c_mode,
                    warmup_steps=wu,
                    lr_main=best_lr,
                    seed=42,
                    **common,
                )
            )

    # Clip-mode symmetry checks + seed-0 spike investigation on bf16_adam8bit at 4e-4
    extra_specs = [
        ("bf16_adam8bit", "global", best_adam8["lr_main"], 42),
        ("bf16_adam8bit", "global", 4e-4, 0),
        ("bf16_adam8bit", "per_layer", 4e-4, 0),
        ("bf16_adamw", "per_layer", best_adamw["lr_main"], 42),
    ]
    for mode, c_mode, lr, s in extra_specs:
        runs.append(
            _run_or_reuse_arm(
                arm_id=f"P1_med_{mode}_{c_mode}_w125_lr{lr:g}_s{s}",
                out_dir=arm_dir,
                reuse=reuse,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                device=device,
                mode=mode,
                clip_mode=c_mode,
                warmup_steps=125,
                lr_main=lr,
                seed=s,
                **common,
            )
        )

    lines = [
        "# v0.20 Phase P1: Medium (32.1M) 2,500-Step Dense Baselines Sweep",
        "",
        "| Arm ID | Mode | Clip | Warmup | Seed | LR | Best Val BPC | Test BPC | Alloc (MiB) | Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | `{r['clip_mode']}` | {r['warmup_steps']} | {r['seed']} | "
            f"{r['lr_main']:g} | **{r['best_val_bpc']:.4f}** | {r['test_bpc']:.4f} | {r['peak_alloc_mib']:.1f} | {r['seconds']:.1f} |"
        )
    summary = {
        "experiment": "v0_20_p1_med_sweep",
        "best_bf16_adamw_lr": best_adamw["lr_main"],
        "best_bf16_adamw_bpc": best_adamw["best_val_bpc"],
        "best_bf16_adam8bit_lr": best_adam8["lr_main"],
        "best_bf16_adam8bit_bpc": best_adam8["best_val_bpc"],
        "runs": runs,
    }
    _write_json_and_md(
        RESULTS_DIR / "p1_med_sweep_summary.json",
        summary,
        RESULTS_DIR / "P1_MED_SWEEP.md",
        "\n".join(lines),
    )
    return summary


def run_p1_large_sweep(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p1" / "large_sweep"
    lrs = [4e-4, 6e-4, 8e-4, 1e-3]
    runs: list[dict[str, Any]] = []

    print("=== Phase P1.2: Large (84.9M) 2,500-Step Dense LR Sweep (seed=42) ===", flush=True)
    for mode, c_mode in [("bf16_adamw", "global"), ("bf16_adam8bit", "per_layer")]:
        for lr in lrs:
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P1_large_{mode}_{c_mode}_lr{lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    size="large",
                    mode=mode,
                    clip_mode=c_mode,
                    steps=2500,
                    warmup_steps=125,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=42,
                )
            )

    best_adamw = min((r for r in runs if r["mode"] == "bf16_adamw"), key=lambda r: r["best_val_bpc"])
    best_adam8 = min((r for r in runs if r["mode"] == "bf16_adam8bit"), key=lambda r: r["best_val_bpc"])
    lines = [
        "# v0.20 Phase P1: Large (84.9M) 2,500-Step Dense LR Sweep (seed=42)",
        "",
        "| Arm ID | Mode | LR | Best Val BPC | Test BPC | Alloc (MiB) | Resv (MiB) | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | {r['lr_main']:g} | **{r['best_val_bpc']:.4f}** | "
            f"{r['test_bpc']:.4f} | {r['peak_alloc_mib']:.1f} | {r['peak_reserved_mib']:.1f} | {r['seconds']:.1f} |"
        )
    summary = {
        "experiment": "v0_20_p1_large_sweep",
        "best_large_bf16_adamw_lr": best_adamw["lr_main"],
        "best_large_bf16_adamw_bpc": best_adamw["best_val_bpc"],
        "best_large_bf16_adam8bit_lr": best_adam8["lr_main"],
        "best_large_bf16_adam8bit_bpc": best_adam8["best_val_bpc"],
        "runs": runs,
    }
    _write_json_and_md(
        RESULTS_DIR / "p1_large_sweep_summary.json",
        summary,
        RESULTS_DIR / "P1_LARGE_SWEEP.md",
        "\n".join(lines),
    )
    return summary


def run_p1_med_multiseed(
    device: torch.device,
    *,
    adamw_lr_override: float | None = None,
    adam8_lr_override: float | None = None,
    reuse: bool = True,
) -> dict[str, Any]:
    sweep_path = RESULTS_DIR / "p1_med_sweep_summary.json"
    if not sweep_path.exists() and (adamw_lr_override is None or adam8_lr_override is None):
        raise FileNotFoundError(f"Run --p1-med-sweep first; missing {sweep_path}")
    sweep = json.loads(sweep_path.read_text()) if sweep_path.exists() else {}
    adamw_lr = float(adamw_lr_override) if adamw_lr_override is not None else float(sweep["best_bf16_adamw_lr"])
    adam8_lr = float(adam8_lr_override) if adam8_lr_override is not None else float(sweep["best_bf16_adam8bit_lr"])

    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p1" / "med_multiseed"
    sweep_dir = RESULTS_DIR / "p1" / "med_sweep"
    seeds = [42, 0, 1]
    arms = [
        ("bf16_adamw", "global", adamw_lr),
        ("bf16_adam8bit", "per_layer", adam8_lr),
        ("ternary_rms8bit", "per_layer", 0.03),
    ]

    print(
        f"=== Phase P1.3: Medium 3-Seed Tuned Comparison (adamw={adamw_lr:g}, adam8={adam8_lr:g}, trms=0.03) ===",
        flush=True,
    )
    runs: list[dict[str, Any]] = []
    for mode, c_mode, lr in arms:
        for s in seeds:
            arm_id = f"P1_med_{mode}_{c_mode}_w125_lr{lr:g}_s{s}"
            sweep_cached = sweep_dir / f"{arm_id}.json"
            target_cached = arm_dir / f"{arm_id}.json"
            if reuse and not target_cached.exists() and sweep_cached.exists():
                arm_dir.mkdir(parents=True, exist_ok=True)
                target_cached.write_text(sweep_cached.read_text())
            runs.append(
                _run_or_reuse_arm(
                    arm_id=arm_id,
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    size="medium",
                    mode=mode,
                    clip_mode=c_mode,
                    steps=2500,
                    warmup_steps=125,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=s,
                )
            )

    by_ms = {(r["mode"], int(r["seed"])): r for r in runs}
    agg: list[dict[str, Any]] = []
    for mode, c_mode, lr in arms:
        m_runs = [by_ms[(mode, s)] for s in seeds]
        vm, vs = _mean_std([r["best_val_bpc"] for r in m_runs])
        tm, ts = _mean_std([r["test_bpc"] for r in m_runs])
        am, _ = _mean_std([r["peak_alloc_mib"] for r in m_runs])
        rm, _ = _mean_std([r["peak_reserved_mib"] for r in m_runs])
        sm, _ = _mean_std([r["seconds"] for r in m_runs])
        p_vs_adam8 = paired_stats(
            [by_ms[(mode, s)]["best_val_bpc"] for s in seeds],
            [by_ms[("bf16_adam8bit", s)]["best_val_bpc"] for s in seeds],
        )
        p_vs_adamw = paired_stats(
            [by_ms[(mode, s)]["best_val_bpc"] for s in seeds],
            [by_ms[("bf16_adamw", s)]["best_val_bpc"] for s in seeds],
        )
        agg.append(
            {
                "mode": mode,
                "clip_mode": c_mode,
                "lr_main": lr,
                "persistent_mib": m_runs[0]["memory"]["persistent_mib"],
                "bytes_per_linear_param": m_runs[0]["memory"]["bytes_per_linear_param"],
                "val_bpc_mean": round(vm, 4),
                "val_bpc_std": round(vs, 4),
                "test_bpc_mean": round(tm, 4),
                "test_bpc_std": round(ts, 4),
                "peak_alloc_mean": round(am, 1),
                "peak_reserved_mean": round(rm, 1),
                "seconds_mean": round(sm, 1),
                "paired_vs_bf16_adam8bit": p_vs_adam8,
                "paired_vs_bf16_adamw": p_vs_adamw,
                "per_seed_val_bpc": {str(s): by_ms[(mode, s)]["best_val_bpc"] for s in seeds},
                "per_seed_test_bpc": {str(s): by_ms[(mode, s)]["test_bpc"] for s in seeds},
            }
        )

    lines = [
        "# v0.20 Phase P1: Medium 3-Seed Comparison vs. Tuned 2,500-Step Dense Baselines",
        "",
        "| Mode | LR | Pers (MiB) | Alloc (MiB) | Val BPC (mean ± std) | Test BPC (mean ± std) | Δ vs Tuned BF16+8b (p, 95% CI) | Δ vs Tuned AdamW (p, 95% CI) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for a in agg:
        d8 = "—" if a["mode"] == "bf16_adam8bit" else (
            f"{a['paired_vs_bf16_adam8bit']['mean']:+.4f} (p={a['paired_vs_bf16_adam8bit']['p_value']:.4f}, "
            f"{a['paired_vs_bf16_adam8bit']['ci95']})"
        )
        dw = "—" if a["mode"] == "bf16_adamw" else (
            f"{a['paired_vs_bf16_adamw']['mean']:+.4f} (p={a['paired_vs_bf16_adamw']['p_value']:.4f}, "
            f"{a['paired_vs_bf16_adamw']['ci95']})"
        )
        lines.append(
            f"| `{a['mode']}` | {a['lr_main']:g} | {a['persistent_mib']:.1f} | {a['peak_alloc_mean']:.1f} | "
            f"**{a['val_bpc_mean']:.4f} ± {a['val_bpc_std']:.4f}** | {a['test_bpc_mean']:.4f} ± {a['test_bpc_std']:.4f} | "
            f"{d8} | {dw} |"
        )
    summary = {"experiment": "v0_20_p1_med_multiseed", "seeds": seeds, "aggregated": agg, "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p1_med_multiseed_summary.json",
        summary,
        RESULTS_DIR / "P1_MED_MULTISEED.md",
        "\n".join(lines),
    )
    return summary


def run_p1_w640_multiseed(
    device: torch.device, *, adam8_lr: float = 6e-4, reuse: bool = True
) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p1" / "w640_multiseed"
    seeds = [42, 0, 1]
    arms = [("bf16_adam8bit", adam8_lr), ("ternary_rms8bit", 0.03)]
    runs: list[dict[str, Any]] = []
    print(f"=== Phase P1.4: w640 (59.5M) 3-Seed Comparison (adam8={adam8_lr:g}, trms=0.03) ===", flush=True)
    for mode, lr in arms:
        for s in seeds:
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P1_w640_{mode}_lr{lr:g}_s{s}",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    size="w640",
                    mode=mode,
                    clip_mode="per_layer",
                    steps=2500,
                    warmup_steps=125,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=s,
                )
            )
    by_ms = {(r["mode"], int(r["seed"])): r for r in runs}
    paired = paired_stats(
        [by_ms[("ternary_rms8bit", s)]["best_val_bpc"] for s in seeds],
        [by_ms[("bf16_adam8bit", s)]["best_val_bpc"] for s in seeds],
    )
    lines = ["# v0.20 Phase P1: w640 (59.5M) 3-Seed Comparison", "", f"Paired `ternary_rms8bit` vs `bf16_adam8bit`: {paired}", ""]
    for mode, lr in arms:
        vm, vs = _mean_std([by_ms[(mode, s)]["best_val_bpc"] for s in seeds])
        tm, ts = _mean_std([by_ms[(mode, s)]["test_bpc"] for s in seeds])
        lines.append(f"- `{mode}` (lr={lr:g}): val={vm:.4f} ± {vs:.4f}, test={tm:.4f} ± {ts:.4f}")
    summary = {"experiment": "v0_20_p1_w640_multiseed", "seeds": seeds, "paired": paired, "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p1_w640_multiseed_summary.json",
        summary,
        RESULTS_DIR / "P1_W640_MULTISEED.md",
        "\n".join(lines),
    )
    return summary


# ---------------------------------------------------------------------------
# Phase P2: Mechanistic Controls
# ---------------------------------------------------------------------------

def run_p2_controls(
    device: torch.device, *, multiseed_controls: bool = False, reuse: bool = True
) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p2" / "controls"
    bracket_runs: list[dict[str, Any]] = []

    print("=== Phase P2.1a: 1,000-Step LR Bracket for bf16_rms8bit & ternary_ste_rms8bit ===", flush=True)
    for mode in ("bf16_rms8bit", "ternary_ste_rms8bit"):
        for lr in (2e-4, 4e-4, 8e-4):
            bracket_runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P2_1k_{mode}_lr{lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    device=device,
                    size="medium",
                    mode=mode,
                    clip_mode="per_layer",
                    steps=1000,
                    warmup_steps=50,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=42,
                )
            )

    best_bf16_rms = min((r for r in bracket_runs if r["mode"] == "bf16_rms8bit"), key=lambda r: r["best_val_bpc"])
    best_ste_rms = min((r for r in bracket_runs if r["mode"] == "ternary_ste_rms8bit"), key=lambda r: r["best_val_bpc"])

    print(
        f"\n=== Phase P2.1b: 2,500-Step Mechanistic Controls "
        f"(bf16_rms8bit lr={best_bf16_rms['lr_main']:g}, ste_rms8bit lr={best_ste_rms['lr_main']:g}, scalar_rms8bit lr=0.03) ===",
        flush=True,
    )
    control_specs = [
        ("bf16_rms8bit", best_bf16_rms["lr_main"], [42, 0, 1] if multiseed_controls else [42]),
        ("ternary_ste_rms8bit", best_ste_rms["lr_main"], [42]),
        ("scalar_rms8bit", 0.03, [42, 0, 1] if multiseed_controls else [42]),
    ]
    full_runs: list[dict[str, Any]] = []
    for mode, lr, seeds in control_specs:
        for s in seeds:
            full_runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P2_2500_{mode}_lr{lr:g}_s{s}",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    size="medium",
                    mode=mode,
                    clip_mode="per_layer",
                    steps=2500,
                    warmup_steps=125,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=s,
                )
            )

    lines = [
        "# v0.20 Phase P2: Mechanistic Controls (`bf16_rms8bit`, `ternary_ste_rms8bit`, `scalar_rms8bit`)",
        "",
        "## 2,500-Step Control Runs",
        "",
        "| Arm ID | Mode | LR | Seed | Pers (MiB) | Alloc (MiB) | Best Val BPC | Test BPC | Flip Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in full_runs:
        fl = r["final_dynamics"].get("flip_rate")
        fl_str = f"{fl:.5f}" if fl is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | {r['lr_main']:g} | {r['seed']} | "
            f"{r['memory']['persistent_mib']:.1f} | {r['peak_alloc_mib']:.1f} | "
            f"**{r['best_val_bpc']:.4f}** | {r['test_bpc']:.4f} | {fl_str} |"
        )
    summary = {
        "experiment": "v0_20_p2_controls",
        "best_bf16_rms8bit_lr": best_bf16_rms["lr_main"],
        "best_ste_rms8bit_lr": best_ste_rms["lr_main"],
        "bracket_runs": bracket_runs,
        "full_runs": full_runs,
    }
    _write_json_and_md(
        RESULTS_DIR / "p2_controls_summary.json",
        summary,
        RESULTS_DIR / "P2_CONTROLS.md",
        "\n".join(lines),
    )
    return summary


def run_p2_beta1_sweep(
    device: torch.device, *, matched_lr_override: float | None = None, reuse: bool = True
) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p2" / "beta1_sweep"
    beta1_runs: list[dict[str, Any]] = []

    print("=== Phase P2.2a: beta1 Sweep on ternary_adam8bit (2,500 steps, lr=0.03, seed=42) ===", flush=True)
    for b1 in (0.0, 0.5, 0.9, 0.99):
        beta1_runs.append(
            _run_or_reuse_arm(
                arm_id=f"P2_ta_beta1_{b1:g}_lr0.03_s42",
                out_dir=arm_dir,
                reuse=reuse,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                device=device,
                size="medium",
                mode="ternary_adam8bit",
                clip_mode="per_layer",
                beta1=b1,
                steps=2500,
                warmup_steps=125,
                eval_every=500,
                batch_size=8,
                seq_len=512,
                lr_main=0.03,
                lr_aux=1e-3,
                v_quant="linear",
                weight_decay=0.01,
                grad_checkpoint=True,
                residual_depth_init=True,
                seed=42,
            )
        )

    probe_runs: list[dict[str, Any]] = []
    target_flip = 0.0022
    if matched_lr_override is None:
        print("\n=== Phase P2.2b: 200-Step Flip-Rate-Matched LR Probe (target ~0.0022) ===", flush=True)
        for lr in (0.06, 0.09, 0.12, 0.15):
            try:
                res = _run_or_reuse_arm(
                    arm_id=f"P2_probe200_ta_lr{lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    device=device,
                    size="medium",
                    mode="ternary_adam8bit",
                    clip_mode="per_layer",
                    beta1=0.9,
                    steps=200,
                    warmup_steps=20,
                    eval_every=200,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=42,
                )
                probe_runs.append(res)
            except RuntimeError as exc:
                print(f"[PROBE DIVERGED lr={lr:g}] {exc}", flush=True)
                probe_runs.append({"arm_id": f"P2_probe200_ta_lr{lr:g}_s42", "lr_main": lr, "status": "DIVERGED", "error": str(exc)})

        valid_probes = [
            r for r in probe_runs
            if r.get("status", "OK") == "OK" and r.get("final_dynamics", {}).get("flip_rate") is not None
        ]
        if not valid_probes:
            raise RuntimeError("All flip-rate-matched LR probes diverged!")
        best_probe = min(
            valid_probes,
            key=lambda r: abs(float(r["final_dynamics"]["flip_rate"]) - target_flip),
        )
        matched_lr = float(best_probe["lr_main"])
    else:
        matched_lr = float(matched_lr_override)

    print(f"\n=== Phase P2.2c: Full 2,500-Step Flip-Rate-Matched ternary_adam8bit (lr={matched_lr:g}) ===", flush=True)
    matched_run = _run_or_reuse_arm(
        arm_id=f"P2_ta_matched_lr{matched_lr:g}_s42",
        out_dir=arm_dir,
        reuse=reuse,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        device=device,
        size="medium",
        mode="ternary_adam8bit",
        clip_mode="per_layer",
        beta1=0.9,
        steps=2500,
        warmup_steps=125,
        eval_every=500,
        batch_size=8,
        seq_len=512,
        lr_main=matched_lr,
        lr_aux=1e-3,
        v_quant="linear",
        weight_decay=0.01,
        grad_checkpoint=True,
        residual_depth_init=True,
        seed=42,
    )

    lines = [
        "# v0.20 Phase P2: `beta1` Sweep & Flip-Rate-Matched `ternary_adam8bit` Control",
        "",
        "| Arm ID | `beta1` | LR | Best Val BPC | Test BPC | Flip Rate | Update RMS | Sat Frac |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in beta1_runs + [matched_run]:
        dyn = r["final_dynamics"]
        lines.append(
            f"| `{r['arm_id']}` | {r['beta1']:g} | {r['lr_main']:g} | **{r['best_val_bpc']:.4f}** | "
            f"{r['test_bpc']:.4f} | {dyn['flip_rate']:.5f} | {dyn['update_rms']:.5f} | {dyn['residual_sat_frac']:.5f} |"
        )
    summary = {
        "experiment": "v0_20_p2_beta1_sweep",
        "matched_lr": matched_lr,
        "beta1_runs": beta1_runs,
        "probe_runs": probe_runs,
        "matched_run": matched_run,
    }
    _write_json_and_md(
        RESULTS_DIR / "p2_beta1_summary.json",
        summary,
        RESULTS_DIR / "P2_BETA1.md",
        "\n".join(lines),
    )
    return summary


def run_p2_sensitivity(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, _ = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p2" / "sensitivity"
    runs: list[dict[str, Any]] = []

    print("=== Phase P2.3: ternary_rms8bit Sensitivity Grid (1,000 steps, beta2 x lr) ===", flush=True)
    for b2 in (0.90, 0.95, 0.99):
        for lr in (0.015, 0.03, 0.045):
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P2_trms_b2_{b2:g}_lr{lr:g}_s42",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    device=device,
                    size="medium",
                    mode="ternary_rms8bit",
                    clip_mode="per_layer",
                    beta2=b2,
                    steps=1000,
                    warmup_steps=50,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=42,
                )
            )
    lines = [
        "# v0.20 Phase P2: `ternary_rms8bit` 3x3 Sensitivity Grid (1,000 Steps, `medium`)",
        "",
        "| `beta2` | LR | Step-500 BPC | Step-1000 BPC | Flip Rate | Sat Frac |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        s500 = next(h["val_bpc"] for h in r["history"] if h["step"] == 500)
        dyn = r["final_dynamics"]
        lines.append(
            f"| {r['beta2']:g} | {r['lr_main']:g} | {s500:.4f} | **{r['final_val_bpc']:.4f}** | "
            f"{dyn['flip_rate']:.5f} | {dyn['residual_sat_frac']:.5f} |"
        )
    summary = {"experiment": "v0_20_p2_sensitivity", "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p2_sensitivity_summary.json",
        summary,
        RESULTS_DIR / "P2_SENSITIVITY.md",
        "\n".join(lines),
    )
    return summary


def run_p2_fixes(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, _ = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p2" / "fixes"
    runs: list[dict[str, Any]] = []

    print("=== Phase P2.4: Fixed TernaryECO Sweep + Matched BF16+8bit Adam (log sqrt(v), lr=4e-4) ===", flush=True)
    for lr in (0.005, 0.01, 0.02, 0.1, 0.2, 0.4):
        runs.append(
            _run_or_reuse_arm(
                arm_id=f"P2_eco_fixed_lr{lr:g}_s42",
                out_dir=arm_dir,
                reuse=reuse,
                train_data=train_data,
                val_data=val_data,
                device=device,
                size="medium",
                mode="ternary_eco_158bit",
                clip_mode="per_layer",
                steps=1000,
                warmup_steps=50,
                eval_every=500,
                batch_size=8,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                v_quant="linear",
                weight_decay=0.01,
                grad_checkpoint=True,
                residual_depth_init=True,
                seed=42,
            )
        )
    runs.append(
        _run_or_reuse_arm(
            arm_id="P2_bf16_adam8bit_log_lr4e-4_s42",
            out_dir=arm_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            device=device,
            size="medium",
            mode="bf16_adam8bit",
            clip_mode="per_layer",
            steps=1000,
            warmup_steps=50,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=4e-4,
            lr_aux=1e-3,
            v_quant="log",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
    )
    lines = [
        "# v0.20 Phase P2: Fixed `TernaryECO` & Matched `BF16+8bit Adam (log sqrt(v))` (1,000 Steps)",
        "",
        "| Arm ID | Mode | `v_quant` | LR | Step-500 BPC | Step-1000 BPC | Flip Rate |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        s500 = next(h["val_bpc"] for h in r["history"] if h["step"] == 500)
        fl = r["final_dynamics"].get("flip_rate")
        fl_str = f"{fl:.5f}" if fl is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | `{r['v_quant']}` | {r['lr_main']:g} | {s500:.4f} | **{r['final_val_bpc']:.4f}** | {fl_str} |"
        )
    summary = {"experiment": "v0_20_p2_fixes", "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p2_fixes_summary.json",
        summary,
        RESULTS_DIR / "P2_FIXES.md",
        "\n".join(lines),
    )
    return summary


# ---------------------------------------------------------------------------
# Phase P3: 10,000-Step Horizon
# ---------------------------------------------------------------------------

def _p3_specs() -> list[tuple[str, str, str, float, str]]:
    return [
        ("bf16_adamw_lin", "bf16_adamw", "global", 1e-3, "linear"),
        ("ternary_adam8bit_lin", "ternary_adam8bit", "per_layer", 0.03, "linear"),
        ("ternary_rms8bit_lin", "ternary_rms8bit", "per_layer", 0.03, "linear"),
        ("ternary_rms8bit_log", "ternary_rms8bit", "per_layer", 0.03, "log"),
    ]


def run_p3_10k_log(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p3" / "small_10k"
    runs: list[dict[str, Any]] = []

    print("=== Phase P3.1: Small (14.2M) 10,000-Step Horizon + log sqrt(v) (seed=42) ===", flush=True)
    for tag, mode, c_mode, lr, vq in _p3_specs():
        runs.append(
            _run_or_reuse_arm(
                arm_id=f"P3_small_{tag}_10k_s42",
                out_dir=arm_dir,
                reuse=reuse,
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                device=device,
                size="small",
                mode=mode,
                clip_mode=c_mode,
                v_quant=vq,
                steps=10000,
                warmup_steps=250,
                eval_every=1000,
                batch_size=8,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                weight_decay=0.01,
                grad_checkpoint=True,
                residual_depth_init=True,
                seed=42,
            )
        )
    lines = [
        "# v0.20 Phase P3: Small (14.2M) 10,000-Step Horizon (`seed=42`)",
        "",
        "| Arm ID | Mode | `v_quant` | LR | 2k BPC | 5k BPC | 10k Val BPC | Test BPC | `sqrt(v)==0` | Flip Rate | Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        by_step = {h["step"]: h["val_bpc"] for h in r["history"]}
        dyn = r["final_dynamics"]
        v0 = f"{dyn['sqrt_v_zero_frac']:.5f}" if dyn.get("sqrt_v_zero_frac") is not None else "—"
        fl = f"{dyn['flip_rate']:.5f}" if dyn.get("flip_rate") is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | `{r['v_quant']}` | {r['lr_main']:g} | "
            f"{by_step.get(2000, float('nan')):.4f} | {by_step.get(5000, float('nan')):.4f} | "
            f"**{r['final_val_bpc']:.4f}** | {r['test_bpc']:.4f} | {v0} | {fl} | {r['seconds']:.1f} |"
        )
    summary = {"experiment": "v0_20_p3_10k_log", "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p3_10k_log_summary.json",
        summary,
        RESULTS_DIR / "P3_10K_LOG.md",
        "\n".join(lines),
    )
    return summary


def run_p3_10k_multiseed(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p3" / "small_10k"
    seeds = [42, 0, 1]
    runs: list[dict[str, Any]] = []

    print("=== Phase P3.2: Small (14.2M) 10,000-Step 3-Seed Horizon ===", flush=True)
    for tag, mode, c_mode, lr, vq in _p3_specs():
        for s in seeds:
            runs.append(
                _run_or_reuse_arm(
                    arm_id=f"P3_small_{tag}_10k_s{s}",
                    out_dir=arm_dir,
                    reuse=reuse,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                    device=device,
                    size="small",
                    mode=mode,
                    clip_mode=c_mode,
                    v_quant=vq,
                    steps=10000,
                    warmup_steps=250,
                    eval_every=1000,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr,
                    lr_aux=1e-3,
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=s,
                )
            )
    by_ts = {(f"{r['mode']}_{r['v_quant']}", int(r["seed"])): r for r in runs}
    agg: list[dict[str, Any]] = []
    for tag, mode, _, lr, vq in _p3_specs():
        key = f"{mode}_{vq}"
        m_runs = [by_ts[(key, s)] for s in seeds]
        vm, vs = _mean_std([r["final_val_bpc"] for r in m_runs])
        tm, ts = _mean_std([r["test_bpc"] for r in m_runs])
        agg.append(
            {
                "tag": tag,
                "mode": mode,
                "v_quant": vq,
                "lr_main": lr,
                "final_val_bpc_mean": round(vm, 4),
                "final_val_bpc_std": round(vs, 4),
                "test_bpc_mean": round(tm, 4),
                "test_bpc_std": round(ts, 4),
                "per_seed_val_bpc": {str(s): by_ts[(key, s)]["final_val_bpc"] for s in seeds},
                "per_seed_test_bpc": {str(s): by_ts[(key, s)]["test_bpc"] for s in seeds},
            }
        )
    lines = [
        "# v0.20 Phase P3: Small 10,000-Step 3-Seed Summary",
        "",
        "| Tag | Val BPC (mean ± std) | Test BPC (mean ± std) |",
        "|---|---:|---:|",
    ]
    for a in agg:
        lines.append(f"| `{a['tag']}` | **{a['final_val_bpc_mean']:.4f} ± {a['final_val_bpc_std']:.4f}** | {a['test_bpc_mean']:.4f} ± {a['test_bpc_std']:.4f} |")
    summary = {"experiment": "v0_20_p3_10k_multiseed", "seeds": seeds, "aggregated": agg, "runs": runs}
    _write_json_and_md(
        RESULTS_DIR / "p3_10k_multiseed_summary.json",
        summary,
        RESULTS_DIR / "P3_10K_MULTISEED.md",
        "\n".join(lines),
    )
    return summary


# ---------------------------------------------------------------------------
# Phase P4: Systems & Capacity Audit
# ---------------------------------------------------------------------------

def run_p4_memory_audit(device: torch.device) -> dict[str, Any]:
    widths = ("small", "medium", "w640", "large")
    modes = (
        "bf16_adamw",
        "bf16_adamw_fused",
        "bf16_adam8bit",
        "bf16_rms8bit",
        "ternary_ste_adam8bit",
        "ternary_ste_rms8bit",
        "ternary_adam8bit",
        "ternary_rms8bit",
        "scalar_adam8bit",
        "scalar_rms8bit",
        "ternary_ed_158bit",
        "ternary_eco_158bit",
    )
    rows: list[dict[str, Any]] = []
    print("=== Phase P4.1: Exact tensor.nbytes Component Audit (4 widths x 12 modes) ===", flush=True)
    for size in widths:
        for mode in modes:
            model, aux_opt = build_model_and_aux_opt(
                size=size,
                mode=mode,
                seq_len=512,
                lr_main=1e-3 if "adam" in mode or "rms" in mode else 0.02,
                lr_aux=1e-3,
                grad_checkpoint=True,
                residual_depth_init=True,
                seed=0,
                device=device,
            )
            x = torch.randint(0, 256, (2, 32), device=device, dtype=torch.long)
            y = torch.randint(0, 256, (2, 32), device=device, dtype=torch.long)
            train_step(model, aux_opt, x, y, lr_main_cur=1e-3, lr_aux_cur=1e-3, device=device)
            audit = audit_model_memory_components(model, aux_opt)
            rows.append({"size": size, "mode": mode, **audit})
            del model, aux_opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    lines = [
        "# v0.20 Phase P4: Exact `tensor.nbytes` Component Audit",
        "",
        "| Size | Mode | Lin Params | Total Params | Lin Pers (MiB) | Non-Lin (MiB) | Full Pers (MiB) | B/p (Lin) | B/p (Full/Lin) | B/p (Full/Tot) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['size']}` | `{r['mode']}` | {r['n_linear_params']/1e6:.2f}M | {r['n_total_params']/1e6:.2f}M | "
            f"{r['linear_persistent_mib']:.2f} | {r['non_linear_persistent_mib']:.2f} | **{r['persistent_mib']:.2f}** | "
            f"{r['bytes_per_linear_param']:.4f} | {r['full_model_bytes_per_linear_param']:.4f} | {r['full_model_bytes_per_total_param']:.4f} |"
        )
    summary = {"experiment": "v0_20_p4_memory_audit", "rows": rows}
    _write_json_and_md(
        RESULTS_DIR / "p4_memory_audit.json",
        summary,
        RESULTS_DIR / "P4_MEMORY_AUDIT.md",
        "\n".join(lines),
    )
    return summary


def run_p4_vram_phases(device: torch.device) -> dict[str, Any]:
    configs = [
        ("bf16_adamw", False),
        ("bf16_adamw", True),
        ("bf16_adamw_fused", True),
        ("bf16_adam8bit", True),
        ("bf16_rms8bit", True),
        ("ternary_ste_adam8bit", True),
        ("ternary_ste_rms8bit", True),
        ("ternary_adam8bit", True),
        ("ternary_rms8bit", True),
        ("ternary_ed_158bit", True),
    ]
    print("=== Phase P4.2: Peak PyTorch Allocated Phase Breakdown (medium, B=8, T=512) ===", flush=True)
    rows = [
        profile_peak_vram_phases(size="medium", mode=m, grad_checkpoint=ckpt, device=device)
        for m, ckpt in configs
    ]
    lines = [
        "# v0.20 Phase P4: Peak PyTorch Allocated Phase Breakdown (`medium`, `B=8, T=512`)",
        "",
        "| Mode | Ckpt | Pers (MiB) | Ckpt Saved | Logits+CE | Bwd Recomp | Transient Upd | Retained Grad | Peak Alloc | Peak Resv | NVML |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(f"| `{r['mode']}` | {r['grad_checkpoint']} | OOM | — | — | — | — | — | OOM | — | — |")
            continue
        lines.append(
            f"| `{r['mode']}` | {r['grad_checkpoint']} | {r['persistent_mib']:.1f} | {r['checkpoint_saved_mib']:.1f} | "
            f"{r['logits_ce_mib']:.1f} | {r['backward_recompute_delta_mib']:.1f} | {r['transient_update_workspace_mib']:.1f} | "
            f"{r['retained_grad_mib']:.1f} | **{r['overall_peak_alloc_mib']:.1f}** | {r['overall_peak_reserved_mib']:.1f} | {r['nvml_proc_mib']} |"
        )
    summary = {"experiment": "v0_20_p4_vram_phases", "rows": rows}
    _write_json_and_md(
        RESULTS_DIR / "p4_vram_phases.json",
        summary,
        RESULTS_DIR / "P4_VRAM_PHASES.md",
        "\n".join(lines),
    )
    return summary


@torch.no_grad()
def run_inference_benchmark(device: torch.device) -> list[dict[str, Any]]:
    """Forward-only inference VRAM & latency benchmark: BF16 vs 5-trit packed ternary."""
    rows: list[dict[str, Any]] = []
    for size in ("medium", "large"):
        preset = SIZE_PRESETS[size]
        for mode in ("bf16_adamw", "ternary_ed_158bit"):
            for batch_size in (1, 8):
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                cfg = GPTConfig(
                    seq_len=512,
                    n_layers=preset["n_layers"],
                    d_model=preset["d_model"],
                    n_heads=preset["n_heads"],
                    mode=mode,
                    grad_checkpoint=False,
                    residual_depth_init=True,
                    seed=42,
                )
                model = TIMRGPT(cfg).to(device)
                model.eval()
                if mode == "bf16_adamw":
                    model.to(dtype=torch.bfloat16)
                    weight_bytes = sum(m.weight.nbytes for m in model.block_linears())
                else:
                    for layer in model.fused_layers():
                        if hasattr(layer, "residual"):
                            del layer.residual
                    weight_bytes = sum(
                        layer.packed_weights.nbytes + layer.alpha.nbytes
                        for layer in model.fused_layers()
                    )
                x = torch.randint(0, 256, (batch_size, 512), device=device, dtype=torch.long)
                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda"
                    else nullcontext()
                )
                for _ in range(3):
                    with autocast_ctx:
                        _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                iters = 15
                for _ in range(iters):
                    with autocast_ctx:
                        _ = model(x)
                mem = collect_cuda_memory_stats(device)
                dt = time.perf_counter() - t0
                rows.append(
                    {
                        "size": size,
                        "mode": mode,
                        "batch_size": batch_size,
                        "linear_weight_mib": round(weight_bytes / 1048576.0, 2),
                        "peak_alloc_mib": mem["peak_alloc_mib"],
                        "peak_reserved_mib": mem["peak_reserved_mib"],
                        "ms_per_forward": round((dt / iters) * 1000.0, 2),
                    }
                )
                del model
    return rows


def run_p4_ceilings(device: torch.device) -> dict[str, Any]:
    probe_modes = (
        "bf16_adamw",
        "bf16_adam8bit",
        "bf16_rms8bit",
        "ternary_rms8bit",
        "ternary_adam8bit",
        "ternary_ed_158bit",
    )
    width_grid = [
        ("w256", 8, 256, 4),
        ("small_384", 8, 384, 6),
        ("med_512", 10, 512, 8),
        ("w640", 12, 640, 10),
        ("large_768", 12, 768, 12),
        ("w896", 12, 896, 14),
        ("xl_1024", 12, 1024, 16),
        ("w1280", 12, 1280, 16),
    ]
    print("=== Phase P4.3: 8-Width Ceilings + Batch Sweep + Inference Benchmark ===", flush=True)
    width_rows = [
        {
            "tag": tag,
            **probe_memory_and_speed(
                size="medium",
                mode=m,
                n_layers=nl,
                d_model=dm,
                n_heads=nh,
                warmup=1,
                iters=3,
                device=device,
            ),
        }
        for tag, nl, dm, nh in width_grid
        for m in probe_modes
    ]
    batch_rows = [
        probe_memory_and_speed(size="medium", mode=m, batch_size=b, device=device)
        for b in (4, 8, 16, 32)
        for m in probe_modes
    ]
    infer_rows = run_inference_benchmark(device)

    lines = [
        "# v0.20 Phase P4: 8-Width Ceiling Table (`6.4M - 237.9M`, `B=8, T=512`)",
        "",
        "| Tag | Mode | Lin Params | Pers (MiB) | Peak Alloc (MiB) | Peak Resv (MiB) | ms/step |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in width_rows:
        if r["status"] != "OK":
            lines.append(f"| `{r['tag']}` | `{r['mode']}` | — | OOM | OOM | — | — |")
        else:
            lines.append(
                f"| `{r['tag']}` | `{r['mode']}` | {r['n_linear_params']/1e6:.1f}M | {r['persistent_mib']:.1f} | "
                f"**{r['peak_alloc_mib']:.1f}** | {r['peak_reserved_mib']:.1f} | {r['ms_per_step']:.1f} |"
            )
    summary = {
        "experiment": "v0_20_p4_ceilings",
        "width_probe": width_rows,
        "batch_sweep_medium": batch_rows,
        "inference": infer_rows,
    }
    _write_json_and_md(
        RESULTS_DIR / "p4_ceilings.json",
        summary,
        RESULTS_DIR / "P4_CEILINGS.md",
        "\n".join(lines),
    )
    return summary


def run_p4_xl_probe(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, test_data = load_enwik8_splits()
    arm_dir = RESULTS_DIR / "p4"
    print("=== Phase P4.4: XL (151.8M) 2,500-Step ternary_rms8bit Quality Probe ===", flush=True)
    try:
        res = _run_or_reuse_arm(
            arm_id="P4_xl_ternary_rms8bit_lr0.03_s42",
            out_dir=arm_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
            size="xl",
            mode="ternary_rms8bit",
            clip_mode="per_layer",
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=0.03,
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
        payload = {"status": "OK", "result": res}
    except torch.cuda.OutOfMemoryError as exc:
        payload = {"status": "OOM", "error": str(exc)}
    (RESULTS_DIR / "p4_xl_probe.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def run_probe_memory(device: torch.device, *, size: str = "medium") -> None:
    print(f"=== v0.20 Memory & Speed Probe ({size}, B=8, T=512, all {len(VALID_MODES)} modes) ===", flush=True)
    rows = [probe_memory_and_speed(size=size, mode=mode, device=device) for mode in VALID_MODES]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "memory_probe.json"
    out.write_text(
        json.dumps(
            {
                "experiment": "v0_20_memory_probe",
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved memory probe to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.20 Transformer LM TIMR Paper v3")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--probe-memory", action="store_true")
    parser.add_argument("--p1-med-sweep", action="store_true")
    parser.add_argument("--p1-large-sweep", action="store_true")
    parser.add_argument("--p1-med-multiseed", action="store_true")
    parser.add_argument("--p1-w640-multiseed", action="store_true")
    parser.add_argument("--p2-controls", action="store_true")
    parser.add_argument("--controls-multiseed", action="store_true")
    parser.add_argument("--p2-beta1-sweep", action="store_true")
    parser.add_argument("--p2-sensitivity", action="store_true")
    parser.add_argument("--p2-fixes", action="store_true")
    parser.add_argument("--p3-10k-log", action="store_true")
    parser.add_argument("--p3-10k-multiseed", action="store_true")
    parser.add_argument("--p4-memory-audit", action="store_true")
    parser.add_argument("--p4-vram-phases", action="store_true")
    parser.add_argument("--p4-ceilings", action="store_true")
    parser.add_argument("--p4-xl-probe", action="store_true")
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--adamw-lr", type=float, default=None)
    parser.add_argument("--adam8-lr", type=float, default=None)
    parser.add_argument("--matched-lr", type=float, default=None)
    parser.add_argument("--size", default="medium", choices=list(SIZE_PRESETS.keys()))
    args = parser.parse_args()

    device = pick_device(args.device)
    reuse = not args.no_reuse
    dispatch: list[tuple[bool, Callable[[], Any]]] = [
        (args.probe_memory, lambda: run_probe_memory(device, size=args.size)),
        (args.p1_med_sweep, lambda: run_p1_med_sweep(device, reuse=reuse)),
        (args.p1_large_sweep, lambda: run_p1_large_sweep(device, reuse=reuse)),
        (
            args.p1_med_multiseed,
            lambda: run_p1_med_multiseed(
                device, adamw_lr_override=args.adamw_lr, adam8_lr_override=args.adam8_lr, reuse=reuse
            ),
        ),
        (
            args.p1_w640_multiseed,
            lambda: run_p1_w640_multiseed(
                device, adam8_lr=args.adam8_lr if args.adam8_lr is not None else 6e-4, reuse=reuse
            ),
        ),
        (
            args.p2_controls,
            lambda: run_p2_controls(device, multiseed_controls=args.controls_multiseed, reuse=reuse),
        ),
        (
            args.p2_beta1_sweep,
            lambda: run_p2_beta1_sweep(device, matched_lr_override=args.matched_lr, reuse=reuse),
        ),
        (args.p2_sensitivity, lambda: run_p2_sensitivity(device, reuse=reuse)),
        (args.p2_fixes, lambda: run_p2_fixes(device, reuse=reuse)),
        (args.p3_10k_log, lambda: run_p3_10k_log(device, reuse=reuse)),
        (args.p3_10k_multiseed, lambda: run_p3_10k_multiseed(device, reuse=reuse)),
        (args.p4_memory_audit, lambda: run_p4_memory_audit(device)),
        (args.p4_vram_phases, lambda: run_p4_vram_phases(device)),
        (args.p4_ceilings, lambda: run_p4_ceilings(device)),
        (args.p4_xl_probe, lambda: run_p4_xl_probe(device, reuse=reuse)),
    ]
    ran = False
    for flag, fn in dispatch:
        if flag:
            fn()
            ran = True
    if not ran:
        parser.print_help()


if __name__ == "__main__":
    main()
