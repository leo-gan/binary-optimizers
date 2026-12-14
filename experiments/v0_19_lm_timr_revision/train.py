#!/usr/bin/env python3
"""v0.19 Transformer LM TIMR Revision: Controlled Diagnostics, 5-Trit Packing, & Probes."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_19_lm_timr_revision.model import (  # noqa: E402
    SIZE_PRESETS,
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)

DATA_PATH = REPO_ROOT / "data" / "enwik8"
RESULTS_DIR = REPO_ROOT / "results" / "v0_19_lm_timr_revision"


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
    cfg = GPTConfig(
        seq_len=seq_len,
        n_layers=int(n_layers) if n_layers is not None else preset["n_layers"],
        d_model=int(d_model) if d_model is not None else preset["d_model"],
        n_heads=int(n_heads) if n_heads is not None else preset["n_heads"],
        mode=mode,
        v_quant=v_quant,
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
            betas=(0.9, 0.95),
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


def train_step(
    model: TIMRGPT,
    aux_opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    lr_main_cur: float,
    lr_aux_cur: float,
    device: torch.device,
) -> float:
    aux_opt.zero_grad(set_to_none=True)
    if model.cfg.mode == "bf16_adamw":
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_main_cur
    else:
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_aux_cur
        model.set_layer_lr(lr_main_cur)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with autocast_ctx:
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
    loss.backward()

    if model.cfg.mode == "bf16_adamw":
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    aux_opt.step()
    model.clamp_alphas_(1e-4)
    return float(loss.item())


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
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    eval_every: int = 500,
    eval_batches: int = 64,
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
    best_bpc = init_bpc
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        is_eval = (step % eval_every == 0) or (step == steps)
        factor = cosine_lr_factor(step, steps, warmup_steps)
        x, y = sample_batch(train_data, batch_size, seq_len, rng, device)
        if is_eval:
            model.set_record_step_stats(True)
        loss_val = train_step(
            model,
            aux_opt,
            x,
            y,
            lr_main_cur=lr_main * factor,
            lr_aux_cur=lr_aux * factor,
            device=device,
        )
        if is_eval:
            model.set_record_step_stats(False)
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
                f"v0={dyn['sqrt_v_zero_frac']} flip={dyn['flip_rate']} "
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
    mem = measure_lm_memory(model, aux_opt)
    final_dynamics = model.collect_dynamics()
    tokens_total = steps * batch_size * seq_len
    result = {
        "arm_id": arm_id,
        "size": size,
        "mode": mode,
        "v_quant": v_quant,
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
        "history": history,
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
            lr_main=1e-3 if "adam" in mode else 0.02,
            lr_aux=1e-3,
            v_quant=v_quant,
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
            "grad_checkpoint": grad_checkpoint,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "n_layers": model.cfg.n_layers,
            "d_model": model.cfg.d_model,
            "n_linear_params": mem["n_linear_params"],
            "n_total_params": mem["n_total_params"],
            "persistent_mib": mem["persistent_mib"],
            "bytes_per_linear_param": mem["bytes_per_linear_param"],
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


def run_probe_memory(device: torch.device, *, size: str = "medium") -> None:
    print(f"=== v0.19 Memory & Speed Probe ({size}, B=8, T=512, all {len(VALID_MODES)} modes) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for mode in VALID_MODES:
        row = probe_memory_and_speed(size=size, mode=mode, device=device)
        rows.append(row)
        if row["status"] == "OK":
            print(
                f"  {mode:20s} | pers={row['persistent_mib']:6.1f} MiB ({row['bytes_per_linear_param']:5.2f} B/p) | "
                f"alloc={row['peak_alloc_mib']:6.1f} MiB | resv={row['peak_reserved_mib']:6.1f} MiB | "
                f"nvml={str(row['nvml_proc_mib']):>6s} MiB | {row['ms_per_step']:6.1f} ms/step",
                flush=True,
            )
        else:
            print(f"  {mode:20s} | OOM", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "memory_probe.json"
    out.write_text(
        json.dumps(
            {
                "experiment": "v0_19_memory_probe",
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved memory probe to {out}", flush=True)


def _run_or_reuse_stage1_arm(
    *,
    arm_id: str,
    stage_dir: Path,
    reuse: bool,
    train_data: np.ndarray | np.memmap,
    val_data: np.ndarray | np.memmap,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, Any]:
    path = stage_dir / f"{arm_id}.json"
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
        **kwargs,
    )
    path.write_text(json.dumps(res, indent=2) + "\n")
    return res


def run_stage1_block_a(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    train_data, val_data, _ = load_enwik8_splits()
    stage_dir = RESULTS_DIR / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        {"arm_id": "A_bf16_adamw_lr2e-4", "mode": "bf16_adamw", "lr_main": 2e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adamw_lr4e-4", "mode": "bf16_adamw", "lr_main": 4e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adamw_lr8e-4", "mode": "bf16_adamw", "lr_main": 8e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adamw_lr1.5e-3", "mode": "bf16_adamw", "lr_main": 1.5e-3, "v_quant": "linear"},
        {"arm_id": "A_bf16_adam8bit_lin_lr2e-4", "mode": "bf16_adam8bit", "lr_main": 2e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adam8bit_lin_lr4e-4", "mode": "bf16_adam8bit", "lr_main": 4e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adam8bit_lin_lr8e-4", "mode": "bf16_adam8bit", "lr_main": 8e-4, "v_quant": "linear"},
        {"arm_id": "A_bf16_adam8bit_lin_lr1.5e-3", "mode": "bf16_adam8bit", "lr_main": 1.5e-3, "v_quant": "linear"},
        {"arm_id": "A_bf16_adam8bit_log_lr8e-4", "mode": "bf16_adam8bit", "lr_main": 8e-4, "v_quant": "log"},
        {"arm_id": "A_ternary_adam8bit_lin_lr0.015", "mode": "ternary_adam8bit", "lr_main": 0.015, "v_quant": "linear"},
        {"arm_id": "A_ternary_adam8bit_lin_lr0.03", "mode": "ternary_adam8bit", "lr_main": 0.03, "v_quant": "linear"},
        {"arm_id": "A_ternary_adam8bit_lin_lr0.05", "mode": "ternary_adam8bit", "lr_main": 0.05, "v_quant": "linear"},
        {"arm_id": "A_ternary_adam8bit_log_lr0.03", "mode": "ternary_adam8bit", "lr_main": 0.03, "v_quant": "log"},
        {"arm_id": "A_ternary_ed_depth_lr0.02", "mode": "ternary_ed_158bit", "lr_main": 0.02, "v_quant": "linear"},
    ]

    print("=== Stage 1 Block A (14 runs, medium 32.1M, 1000 steps, unified cosine schedule) ===", flush=True)
    runs: list[dict[str, Any]] = []
    for spec in specs:
        res = _run_or_reuse_stage1_arm(
            arm_id=spec["arm_id"],
            stage_dir=stage_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            device=device,
            size="medium",
            mode=spec["mode"],
            steps=1000,
            warmup_steps=50,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=spec["lr_main"],
            lr_aux=1e-3,
            v_quant=spec["v_quant"],
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
        runs.append(res)

    best_adamw = min((r for r in runs if r["mode"] == "bf16_adamw"), key=lambda r: r["best_val_bpc"])
    best_bf16_8b = min((r for r in runs if r["mode"] == "bf16_adam8bit"), key=lambda r: r["best_val_bpc"])
    best_ta = min((r for r in runs if r["mode"] == "ternary_adam8bit"), key=lambda r: r["best_val_bpc"])

    summary = {
        "experiment": "v0_19_stage1_block_a",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "best_picks": {
            "bf16_adamw_lr": best_adamw["lr_main"],
            "bf16_adamw_bpc": best_adamw["best_val_bpc"],
            "bf16_adam8bit_lr": best_bf16_8b["lr_main"],
            "bf16_adam8bit_v_quant": best_bf16_8b["v_quant"],
            "bf16_adam8bit_bpc": best_bf16_8b["best_val_bpc"],
            "ternary_adam8bit_lr": best_ta["lr_main"],
            "ternary_adam8bit_v_quant": best_ta["v_quant"],
            "ternary_adam8bit_bpc": best_ta["best_val_bpc"],
        },
        "runs": runs,
    }
    out = RESULTS_DIR / "stage1_block_a_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved Block A summary to {out}", flush=True)
    print("Block A winners:", json.dumps(summary["best_picks"], indent=2), flush=True)
    return summary


def render_stage1_results_md(block_a_runs: list[dict[str, Any]], block_b_runs: list[dict[str, Any]], best_picks: dict[str, Any]) -> str:
    all_runs = block_a_runs + block_b_runs
    lines = [
        "# v0.19 Stage 1 (Gate 1) Results — `medium` 32.1M, 1,000 Steps (`enwik8`)",
        "",
        "Unified schedule across all arms: `steps=1000`, `warmup=50`, `B=8`, `T=512` (`4.10M` tokens), `seed=42`, `weight_decay=0.01`.",
        "",
        "| Arm ID | Mode | Depth Init | `v_quant` | LR | Pers (MiB) | B/p | Alloc (MiB) | Resv (MiB) | Step-500 BPC | Step-1000 BPC | `sqrt(v)==0` | Flip Rate | Sat Frac | Time (s) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_runs:
        s500 = next((h["val_bpc"] for h in r["history"] if h["step"] == 500), None)
        s1000 = r["final_val_bpc"]
        dyn = r.get("final_dynamics") or {}
        v0 = f"{dyn['sqrt_v_zero_frac']:.4f}" if dyn.get("sqrt_v_zero_frac") is not None else "—"
        fl = f"{dyn['flip_rate']:.4f}" if dyn.get("flip_rate") is not None else "—"
        st = f"{dyn['residual_sat_frac']:.4f}" if dyn.get("residual_sat_frac") is not None else "—"
        m = r["memory"]
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | {str(r['residual_depth_init'])} | `{r['v_quant']}` | {r['lr_main']:g} | "
            f"{m['persistent_mib']:.1f} | {m['bytes_per_linear_param']:.2f} | {r['peak_alloc_mib']:.1f} | {r['peak_reserved_mib']:.1f} | "
            f"{s500:.4f} | **{s1000:.4f}** | {v0} | {fl} | {st} | {r['seconds']:.1f} |"
        )
    lines.extend(["", "## Block A Best Picks", "", "```json", json.dumps(best_picks, indent=2), "```"])
    return "\n".join(lines)


def run_stage1_block_b(
    device: torch.device,
    *,
    ta_lr_override: float | None = None,
    v_quant_override: str | None = None,
    reuse: bool = True,
) -> dict[str, Any]:
    block_a_path = RESULTS_DIR / "stage1_block_a_summary.json"
    if not block_a_path.exists():
        raise FileNotFoundError(f"Run --stage1-block-a first; missing {block_a_path}")
    block_a = json.loads(block_a_path.read_text())
    picks = block_a["best_picks"]

    ta_lr = float(ta_lr_override) if ta_lr_override is not None else float(picks["ternary_adam8bit_lr"])
    v_quant = str(v_quant_override) if v_quant_override is not None else str(picks["ternary_adam8bit_v_quant"])

    train_data, val_data, _ = load_enwik8_splits()
    stage_dir = RESULTS_DIR / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        # Clean 2x2 depth init ablation (4th cell reused from Block A: A_ternary_ed_depth_lr0.02)
        {"arm_id": "B_ternary_ed_nodepth_lr0.02", "mode": "ternary_ed_158bit", "lr_main": 0.02, "depth": False, "v_quant": "linear"},
        {"arm_id": "B_ternary_ed_nodepth_lr0.03", "mode": "ternary_ed_158bit", "lr_main": 0.03, "depth": False, "v_quant": "linear"},
        {"arm_id": "B_ternary_ed_depth_lr0.03", "mode": "ternary_ed_158bit", "lr_main": 0.03, "depth": True, "v_quant": "linear"},
        # Moment isolation at Block A winning LR & v_quant
        {"arm_id": f"B_ternary_mom8bit_lr{ta_lr:g}", "mode": "ternary_mom8bit", "lr_main": ta_lr, "depth": True, "v_quant": "linear"},
        {"arm_id": f"B_ternary_rms8bit_{v_quant}_lr{ta_lr:g}", "mode": "ternary_rms8bit", "lr_main": ta_lr, "depth": True, "v_quant": v_quant},
        {"arm_id": f"B_ternary_adam_fp32_lr{ta_lr:g}", "mode": "ternary_adam_fp32", "lr_main": ta_lr, "depth": True, "v_quant": "linear"},
        # ECO 3-LR sweep
        {"arm_id": "B_ternary_eco_lr0.005", "mode": "ternary_eco_158bit", "lr_main": 0.005, "depth": True, "v_quant": "linear"},
        {"arm_id": "B_ternary_eco_lr0.01", "mode": "ternary_eco_158bit", "lr_main": 0.01, "depth": True, "v_quant": "linear"},
        {"arm_id": "B_ternary_eco_lr0.02", "mode": "ternary_eco_158bit", "lr_main": 0.02, "depth": True, "v_quant": "linear"},
        # Lion-ED 3-LR sweep
        {"arm_id": "B_ternary_lion_lr0.003", "mode": "ternary_lion_ed", "lr_main": 0.003, "depth": True, "v_quant": "linear"},
        {"arm_id": "B_ternary_lion_lr0.006", "mode": "ternary_lion_ed", "lr_main": 0.006, "depth": True, "v_quant": "linear"},
        {"arm_id": "B_ternary_lion_lr0.01", "mode": "ternary_lion_ed", "lr_main": 0.01, "depth": True, "v_quant": "linear"},
    ]

    print(
        f"=== Stage 1 Block B (12 runs, ta_lr={ta_lr:g}, v_quant={v_quant}, unified 1000-step cosine) ===",
        flush=True,
    )
    runs: list[dict[str, Any]] = []
    for spec in specs:
        res = _run_or_reuse_stage1_arm(
            arm_id=spec["arm_id"],
            stage_dir=stage_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            device=device,
            size="medium",
            mode=spec["mode"],
            steps=1000,
            warmup_steps=50,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=spec["lr_main"],
            lr_aux=1e-3,
            v_quant=spec["v_quant"],
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=spec["depth"],
            seed=42,
        )
        runs.append(res)

    summary = {
        "experiment": "v0_19_stage1",
        "best_picks": picks,
        "block_b_ta_lr": ta_lr,
        "block_b_v_quant": v_quant,
        "block_a_runs": block_a["runs"],
        "block_b_runs": runs,
    }
    out = RESULTS_DIR / "stage1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_stage1_results_md(block_a["runs"], runs, picks)
    (EXP_DIR / "STAGE1_RESULTS.md").write_text(md + "\n")
    print(f"\nSaved combined Stage 1 summary to {out} and {EXP_DIR / 'STAGE1_RESULTS.md'}", flush=True)
    return summary


@torch.no_grad()
def run_inference_benchmark(device: torch.device) -> list[dict[str, Any]]:
    """Forward-only inference VRAM & latency benchmark: BF16 vs 5-trit packed ternary."""
    rows: list[dict[str, Any]] = []
    for size in ("medium", "large"):
        for mode in ("bf16_adamw", "ternary_ed_158bit"):
            for batch_size in (1, 8):
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                preset = SIZE_PRESETS[size] if None in (n_layers, d_model, n_heads) else {}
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
                    weight_bytes = sum(m.weight.numel() * m.weight.element_size() for m in model.block_linears())
                else:
                    # Drop training residual buffers to reflect inference-only footprint
                    for layer in model.fused_layers():
                        if hasattr(layer, "residual"):
                            del layer.residual
                    weight_bytes = sum(
                        layer.packed_weights.numel() * layer.packed_weights.element_size()
                        + layer.alpha.numel() * layer.alpha.element_size()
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


def run_stage2_probes(device: torch.device) -> None:
    """10-step systems probes: factorial Peak VRAM, batch sweep, VRAM ceilings, inference."""
    factorial_configs = [
        ("bf16_adamw", False),
        ("bf16_adamw", True),
        ("bf16_adamw_fused", True),
        ("bf16_adam8bit", True),
        ("ternary_ste_adam8bit", True),
        ("ternary_ed_158bit", True),
        ("ternary_rms8bit", True),
        ("ternary_adam8bit", True),
    ]
    factorial_rows = [
        probe_memory_and_speed(size="medium", mode=m, grad_checkpoint=ckpt, device=device)
        for m, ckpt in factorial_configs
    ]
    probe_modes = (
        "bf16_adamw",
        "bf16_adam8bit",
        "ternary_rms8bit",
        "ternary_adam8bit",
        "ternary_ed_158bit",
    )
    batch_rows = [
        probe_memory_and_speed(size="medium", mode=m, batch_size=b, device=device)
        for b in (4, 8, 16, 32)
        for m in probe_modes
    ]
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
    infer_rows = run_inference_benchmark(device)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "stage2_probes.json"
    out.write_text(
        json.dumps(
            {
                "experiment": "v0_19_stage2_probes",
                "factorial_medium": factorial_rows,
                "batch_sweep_medium": batch_rows,
                "width_probe": width_rows,
                "inference": infer_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved Stage 2 probes to {out}", flush=True)


def run_stage2_pre_c(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    """Run 1,000-step medium LR brackets for ternary_rms8bit and ternary_ste_adam8bit."""
    train_data, val_data, _ = load_enwik8_splits()
    stage_dir = RESULTS_DIR / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)

    trms_mid_path = stage_dir / "B_ternary_rms8bit_linear_lr0.03.json"
    if not trms_mid_path.exists():
        raise FileNotFoundError(f"Expected Stage 1 Block B run at {trms_mid_path}")
    trms_mid = json.loads(trms_mid_path.read_text())

    specs: list[dict[str, Any]] = [
        {"arm_id": "PreC_ternary_rms8bit_lr0.015", "mode": "ternary_rms8bit", "lr_main": 0.015},
        {"arm_id": "PreC_ternary_rms8bit_lr0.05", "mode": "ternary_rms8bit", "lr_main": 0.05},
        {"arm_id": "PreC_ternary_ste_adam8bit_lr4e-4", "mode": "ternary_ste_adam8bit", "lr_main": 4e-4},
        {"arm_id": "PreC_ternary_ste_adam8bit_lr8e-4", "mode": "ternary_ste_adam8bit", "lr_main": 8e-4},
        {"arm_id": "PreC_ternary_ste_adam8bit_lr1.5e-3", "mode": "ternary_ste_adam8bit", "lr_main": 1.5e-3},
    ]

    print("=== Stage 2 Pre-C LR Bracket (5 new runs + 1 reused, medium 32.1M, 1000 steps) ===", flush=True)
    runs: list[dict[str, Any]] = [trms_mid]
    for spec in specs:
        res = _run_or_reuse_stage1_arm(
            arm_id=spec["arm_id"],
            stage_dir=stage_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            device=device,
            size="medium",
            mode=spec["mode"],
            steps=1000,
            warmup_steps=50,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=spec["lr_main"],
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
        runs.append(res)

    best_trms = min((r for r in runs if r["mode"] == "ternary_rms8bit"), key=lambda r: r["best_val_bpc"])
    best_ste = min((r for r in runs if r["mode"] == "ternary_ste_adam8bit"), key=lambda r: r["best_val_bpc"])
    summary = {
        "experiment": "v0_19_stage2_pre_c",
        "best_trms_lr": best_trms["lr_main"],
        "best_trms_bpc": best_trms["best_val_bpc"],
        "best_ste_lr": best_ste["lr_main"],
        "best_ste_bpc": best_ste["best_val_bpc"],
        "runs": runs,
    }
    out = RESULTS_DIR / "stage2_pre_c_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved Pre-C summary to {out}", flush=True)
    print(
        f"Pre-C winners: ternary_rms8bit lr={best_trms['lr_main']} ({best_trms['best_val_bpc']:.4f}), "
        f"ternary_ste_adam8bit lr={best_ste['lr_main']} ({best_ste['best_val_bpc']:.4f})",
        flush=True,
    )
    return summary


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def aggregate_block_c_runs(runs: list[dict[str, Any]], mode_order: list[str], seeds: list[int]) -> list[dict[str, Any]]:
    by_mode_seed = {(r["mode"], int(r["seed"])): r for r in runs}
    agg: list[dict[str, Any]] = []
    for mode in mode_order:
        m_runs = [by_mode_seed[(mode, s)] for s in seeds if (mode, s) in by_mode_seed]
        if not m_runs:
            continue
        val_m, val_s = _mean_std([r["best_val_bpc"] for r in m_runs])
        tst_m, tst_s = _mean_std([r["test_bpc"] for r in m_runs if r.get("test_bpc") is not None])
        alloc_m, alloc_s = _mean_std([r["peak_alloc_mib"] for r in m_runs])
        resv_m, resv_s = _mean_std([r["peak_reserved_mib"] for r in m_runs])
        sec_m, sec_s = _mean_std([r["seconds"] for r in m_runs])
        ref = m_runs[0]

        paired_vs_bf16_8b = [
            by_mode_seed[(mode, s)]["best_val_bpc"] - by_mode_seed[("bf16_adam8bit", s)]["best_val_bpc"]
            for s in seeds
            if (mode, s) in by_mode_seed and ("bf16_adam8bit", s) in by_mode_seed
        ]
        paired_vs_adamw = [
            by_mode_seed[(mode, s)]["best_val_bpc"] - by_mode_seed[("bf16_adamw", s)]["best_val_bpc"]
            for s in seeds
            if (mode, s) in by_mode_seed and ("bf16_adamw", s) in by_mode_seed
        ]
        d8_m, d8_s = _mean_std(paired_vs_bf16_8b) if paired_vs_bf16_8b else (0.0, 0.0)
        dw_m, dw_s = _mean_std(paired_vs_adamw) if paired_vs_adamw else (0.0, 0.0)
        agg.append(
            {
                "mode": mode,
                "lr_main": ref["lr_main"],
                "n_seeds": len(m_runs),
                "persistent_mib": ref["memory"]["persistent_mib"],
                "bytes_per_linear_param": ref["memory"]["bytes_per_linear_param"],
                "val_bpc_mean": round(val_m, 4),
                "val_bpc_std": round(val_s, 4),
                "test_bpc_mean": round(tst_m, 4),
                "test_bpc_std": round(tst_s, 4),
                "peak_alloc_mean": round(alloc_m, 1),
                "peak_alloc_std": round(alloc_s, 1),
                "peak_reserved_mean": round(resv_m, 1),
                "peak_reserved_std": round(resv_s, 1),
                "seconds_mean": round(sec_m, 1),
                "seconds_std": round(sec_s, 1),
                "delta_vs_bf16_adam8bit_mean": round(d8_m, 4),
                "delta_vs_bf16_adam8bit_std": round(d8_s, 4),
                "delta_vs_bf16_adamw_mean": round(dw_m, 4),
                "delta_vs_bf16_adamw_std": round(dw_s, 4),
                "per_seed_val_bpc": {str(r["seed"]): r["best_val_bpc"] for r in m_runs},
                "per_seed_test_bpc": {str(r["seed"]): r["test_bpc"] for r in m_runs},
            }
        )
    return agg


def render_block_c_results_md(summary: dict[str, Any]) -> str:
    agg = summary["aggregated"]
    lines = [
        "# v0.19 Block C Results — 3-Seed `medium` 32.1M Core Table (2,500 Steps, `enwik8`)",
        "",
        f"Seeds: `{summary['seeds']}`, `steps={summary['steps']}`, `warmup={summary['warmup_steps']}`, "
        f"`B={summary['batch_size']}`, `T={summary['seq_len']}` (`10.24M` tokens/run), `weight_decay=0.01`, `residual_depth_init=True`.",
        "",
        "| Mode | LR | Pers (MiB) | B/p | Alloc (MiB) | Resv (MiB) | Val BPC (mean ± std) | Test BPC (mean ± std) | Paired Δ vs BF16+8b | Paired Δ vs AdamW | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in agg:
        d8 = "—" if a["mode"] == "bf16_adam8bit" else f"{a['delta_vs_bf16_adam8bit_mean']:+.4f} ± {a['delta_vs_bf16_adam8bit_std']:.4f}"
        dw = "—" if a["mode"] == "bf16_adamw" else f"{a['delta_vs_bf16_adamw_mean']:+.4f} ± {a['delta_vs_bf16_adamw_std']:.4f}"
        lines.append(
            f"| `{a['mode']}` | {a['lr_main']:g} | {a['persistent_mib']:.1f} | {a['bytes_per_linear_param']:.2f} | "
            f"{a['peak_alloc_mean']:.1f} | {a['peak_reserved_mean']:.1f} | "
            f"**{a['val_bpc_mean']:.4f} ± {a['val_bpc_std']:.4f}** | {a['test_bpc_mean']:.4f} ± {a['test_bpc_std']:.4f} | "
            f"{d8} | {dw} | {a['seconds_mean']:.1f} |"
        )
    lines.extend(["", "## Per-Seed Validation BPC", ""])
    for a in agg:
        seeds_str = ", ".join(f"s{k}={v:.4f}" for k, v in a["per_seed_val_bpc"].items())
        lines.append(f"- `{a['mode']}`: {seeds_str}")
    return "\n".join(lines)


def run_stage2_block_c(
    device: torch.device,
    *,
    trms_lr_override: float | None = None,
    ste_lr_override: float | None = None,
    reuse: bool = True,
) -> dict[str, Any]:
    pre_c_path = RESULTS_DIR / "stage2_pre_c_summary.json"
    if not pre_c_path.exists() and (trms_lr_override is None or ste_lr_override is None):
        raise FileNotFoundError(f"Run --stage2-pre-c first; missing {pre_c_path}")
    pre_c = json.loads(pre_c_path.read_text()) if pre_c_path.exists() else {}
    best_trms_lr = float(trms_lr_override) if trms_lr_override is not None else float(pre_c["best_trms_lr"])
    best_ste_lr = float(ste_lr_override) if ste_lr_override is not None else float(pre_c["best_ste_lr"])

    train_data, val_data, test_data = load_enwik8_splits()
    block_c_dir = RESULTS_DIR / "stage2" / "block_c"
    block_c_dir.mkdir(parents=True, exist_ok=True)

    arms: list[tuple[str, float]] = [
        ("bf16_adamw", 4e-4),
        ("bf16_adam8bit", 4e-4),
        ("ternary_ste_adam8bit", best_ste_lr),
        ("ternary_adam8bit", 0.03),
        ("ternary_rms8bit", best_trms_lr),
        ("scalar_adam8bit", 0.03),
    ]
    seeds = [42, 0, 1]
    print(
        f"=== Stage 2 Block C1 (6 modes x 3 seeds = 18 runs, medium 32.1M, 2500 steps; "
        f"trms_lr={best_trms_lr:g}, ste_lr={best_ste_lr:g}) ===",
        flush=True,
    )
    runs: list[dict[str, Any]] = []
    for mode, lr_main in arms:
        for seed in seeds:
            arm_id = f"{mode}_s{seed}"
            path = block_c_dir / f"{arm_id}.json"
            if reuse and path.exists():
                res = json.loads(path.read_text())
                print(
                    f"[REUSED {arm_id}] val={res['best_val_bpc']:.4f} test={res['test_bpc']:.4f}",
                    flush=True,
                )
            else:
                res = run_lm_arm(
                    arm_id=arm_id,
                    size="medium",
                    mode=mode,
                    steps=2500,
                    warmup_steps=125,
                    eval_every=500,
                    batch_size=8,
                    seq_len=512,
                    lr_main=lr_main,
                    lr_aux=1e-3,
                    v_quant="linear",
                    weight_decay=0.01,
                    grad_checkpoint=True,
                    residual_depth_init=True,
                    seed=seed,
                    device=device,
                    train_data=train_data,
                    val_data=val_data,
                    test_data=test_data,
                )
                path.write_text(json.dumps(res, indent=2) + "\n")
            runs.append(res)

    mode_order = [m for m, _ in arms]
    agg = aggregate_block_c_runs(runs, mode_order, seeds)
    summary = {
        "experiment": "v0_19_stage2_block_c",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "size": "medium",
        "steps": 2500,
        "warmup_steps": 125,
        "batch_size": 8,
        "seq_len": 512,
        "seeds": seeds,
        "lrs": dict(arms),
        "aggregated": agg,
        "runs": runs,
    }
    out = RESULTS_DIR / "block_c_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_block_c_results_md(summary)
    (EXP_DIR / "BLOCK_C_RESULTS.md").write_text(md + "\n")
    print(f"\nSaved Block C summary to {out} and {EXP_DIR / 'BLOCK_C_RESULTS.md'}", flush=True)
    return summary


def render_block_d1_results_md(runs: list[dict[str, Any]]) -> str:
    lines = [
        "# v0.19 Block D1 Results — Longer Token Horizon (`small` 14.2M, 10,000 Steps = 40.96M Tokens, ~2.9 tok/param)",
        "",
        "Config: `small` (`L=8, d=384, h=6`), `steps=10000`, `warmup=250`, `B=8, T=512`, `seed=42`, `weight_decay=0.01`, `residual_depth_init=True`.",
        "",
        "| Arm ID | Mode | LR | Pers (MiB) | Alloc (MiB) | 2.5k BPC | 5k BPC | 7k BPC | 10k Val BPC | Test BPC | `sqrt(v)==0` | Flip Rate | Sat Frac | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        by_step = {h["step"]: h["val_bpc"] for h in r["history"]}
        dyn = r.get("final_dynamics") or {}
        v0 = f"{dyn['sqrt_v_zero_frac']:.4f}" if dyn.get("sqrt_v_zero_frac") is not None else "—"
        fl = f"{dyn['flip_rate']:.4f}" if dyn.get("flip_rate") is not None else "—"
        st = f"{dyn['residual_sat_frac']:.4f}" if dyn.get("residual_sat_frac") is not None else "—"
        b25 = by_step.get(2000, float("nan"))
        b50 = by_step.get(5000, float("nan"))
        b70 = by_step.get(7000, float("nan"))
        tbpc = f"{r['test_bpc']:.4f}" if r.get("test_bpc") is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['mode']}` | {r['lr_main']:g} | {r['memory']['persistent_mib']:.1f} | "
            f"{r['peak_alloc_mib']:.1f} | {b25:.4f} | {b50:.4f} | {b70:.4f} | **{r['final_val_bpc']:.4f}** | "
            f"{tbpc} | {v0} | {fl} | {st} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines)


def run_stage2_block_d1(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    """Run 10,000-step long-horizon sweep on small (14.2M, ~2.89 tok/param)."""
    train_data, val_data, test_data = load_enwik8_splits()
    d1_dir = RESULTS_DIR / "stage2" / "block_d1"
    d1_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        {"arm_id": "D1_small_bf16_adamw_10k", "mode": "bf16_adamw", "lr_main": 1e-3},
        {"arm_id": "D1_small_bf16_adam8bit_10k", "mode": "bf16_adam8bit", "lr_main": 1e-3},
        {"arm_id": "D1_small_ternary_adam8bit_10k", "mode": "ternary_adam8bit", "lr_main": 0.03},
        {"arm_id": "D1_small_ternary_rms8bit_10k", "mode": "ternary_rms8bit", "lr_main": 0.03},
    ]
    print("=== Stage 2 Block D1 (4 runs, small 14.2M, 10000 steps = 40.96M tokens) ===", flush=True)
    runs: list[dict[str, Any]] = []
    for spec in specs:
        res = _run_or_reuse_stage1_arm(
            arm_id=spec["arm_id"],
            stage_dir=d1_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
            size="small",
            mode=spec["mode"],
            steps=10000,
            warmup_steps=250,
            eval_every=1000,
            batch_size=8,
            seq_len=512,
            lr_main=spec["lr_main"],
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
        runs.append(res)

    summary = {
        "experiment": "v0_19_stage2_block_d1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "size": "small",
        "steps": 10000,
        "tokens_per_arm": 10000 * 8 * 512,
        "runs": runs,
    }
    out = RESULTS_DIR / "block_d1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_block_d1_results_md(runs)
    (EXP_DIR / "BLOCK_D1_RESULTS.md").write_text(md + "\n")
    print(f"\nSaved Block D1 summary to {out} and {EXP_DIR / 'BLOCK_D1_RESULTS.md'}", flush=True)
    return summary


def render_block_d2_results_md(runs: list[dict[str, Any]]) -> str:
    lines = [
        "# v0.19 Block D2 Results — 4-Width Peak-VRAM Pareto Scaling (`2,500` Steps, `enwik8`, seed `42`)",
        "",
        "Config: `steps=2500`, `warmup=125`, `B=8, T=512` (`10.24M` tokens), `seed=42`, `weight_decay=0.01`, `residual_depth_init=True`.",
        "",
        "| Arm ID | Size | Lin Params | Mode | LR | Pers (MiB) | Alloc (MiB) | Resv (MiB) | Val BPC | Test BPC | Time (s) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        m = r["memory"]
        tbpc = f"{r['test_bpc']:.4f}" if r.get("test_bpc") is not None else "—"
        lines.append(
            f"| `{r['arm_id']}` | `{r['size']}` | {m['n_linear_params']/1e6:.1f}M | `{r['mode']}` | {r['lr_main']:g} | "
            f"{m['persistent_mib']:.1f} | **{r['peak_alloc_mib']:.1f}** | {r['peak_reserved_mib']:.1f} | "
            f"**{r['best_val_bpc']:.4f}** | {tbpc} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines)


def run_stage2_block_d2(device: torch.device, *, reuse: bool = True) -> dict[str, Any]:
    """Run 4-width Peak-VRAM Pareto sweep + medium lr=8e-4 baseline check (2,500 steps, seed 42)."""
    train_data, val_data, test_data = load_enwik8_splits()
    d2_dir = RESULTS_DIR / "stage2" / "block_d2"
    d2_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        {"arm_id": "D2_small_bf16_adamw", "size": "small", "nl": 8, "dm": 384, "nh": 6, "mode": "bf16_adamw", "lr": 1e-3},
        {"arm_id": "D2_small_bf16_adam8bit", "size": "small", "nl": 8, "dm": 384, "nh": 6, "mode": "bf16_adam8bit", "lr": 1e-3},
        {"arm_id": "D2_small_ternary_rms8bit", "size": "small", "nl": 8, "dm": 384, "nh": 6, "mode": "ternary_rms8bit", "lr": 0.03},
        {"arm_id": "D2_med_bf16_adamw_lr8e-4", "size": "medium", "nl": 10, "dm": 512, "nh": 8, "mode": "bf16_adamw", "lr": 8e-4},
        {"arm_id": "D2_med_bf16_adam8bit_lr8e-4", "size": "medium", "nl": 10, "dm": 512, "nh": 8, "mode": "bf16_adam8bit", "lr": 8e-4},
        {"arm_id": "D2_w640_bf16_adam8bit", "size": "w640", "nl": 12, "dm": 640, "nh": 10, "mode": "bf16_adam8bit", "lr": 6e-4},
        {"arm_id": "D2_w640_ternary_rms8bit", "size": "w640", "nl": 12, "dm": 640, "nh": 10, "mode": "ternary_rms8bit", "lr": 0.03},
        {"arm_id": "D2_large_bf16_adamw", "size": "large", "nl": 12, "dm": 768, "nh": 12, "mode": "bf16_adamw", "lr": 6e-4},
        {"arm_id": "D2_large_bf16_adam8bit", "size": "large", "nl": 12, "dm": 768, "nh": 12, "mode": "bf16_adam8bit", "lr": 6e-4},
        {"arm_id": "D2_large_ternary_rms8bit", "size": "large", "nl": 12, "dm": 768, "nh": 12, "mode": "ternary_rms8bit", "lr": 0.03},
    ]

    print("=== Stage 2 Block D2 (10 runs, 4-width Peak-VRAM Pareto + med lr=8e-4 check, 2500 steps) ===", flush=True)
    runs: list[dict[str, Any]] = []
    for spec in specs:
        res = _run_or_reuse_stage1_arm(
            arm_id=spec["arm_id"],
            stage_dir=d2_dir,
            reuse=reuse,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
            size=spec["size"],
            n_layers=spec["nl"],
            d_model=spec["dm"],
            n_heads=spec["nh"],
            mode=spec["mode"],
            steps=2500,
            warmup_steps=125,
            eval_every=500,
            batch_size=8,
            seq_len=512,
            lr_main=spec["lr"],
            lr_aux=1e-3,
            v_quant="linear",
            weight_decay=0.01,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=42,
        )
        runs.append(res)

    # Pull matching seed-42 medium runs from Block C for a complete 4-width table
    med_c_refs: list[dict[str, Any]] = []
    block_c_dir = RESULTS_DIR / "stage2" / "block_c"
    for m in ("bf16_adamw", "bf16_adam8bit", "ternary_rms8bit"):
        p = block_c_dir / f"{m}_s42.json"
        if p.exists():
            med_c_refs.append(json.loads(p.read_text()))

    combined_runs = runs + med_c_refs
    combined_runs.sort(key=lambda r: (r["memory"]["n_linear_params"], r["peak_alloc_mib"]))
    summary = {
        "experiment": "v0_19_stage2_block_d2",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": 2500,
        "runs": combined_runs,
    }
    out = RESULTS_DIR / "block_d2_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_block_d2_results_md(combined_runs)
    (EXP_DIR / "BLOCK_D2_RESULTS.md").write_text(md + "\n")
    print(f"\nSaved Block D2 summary to {out} and {EXP_DIR / 'BLOCK_D2_RESULTS.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.19 Transformer LM TIMR Revision")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--probe-memory", action="store_true")
    parser.add_argument("--stage1-block-a", action="store_true")
    parser.add_argument("--stage1-block-b", action="store_true")
    parser.add_argument("--stage2-probes", action="store_true")
    parser.add_argument("--stage2-pre-c", action="store_true")
    parser.add_argument("--stage2-block-c", action="store_true")
    parser.add_argument("--stage2-block-d1", action="store_true")
    parser.add_argument("--stage2-block-d2", action="store_true")
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--ta-lr", type=float, default=None)
    parser.add_argument("--trms-lr", type=float, default=None)
    parser.add_argument("--ste-lr", type=float, default=None)
    parser.add_argument("--v-quant", default=None, choices=["linear", "log"])
    parser.add_argument("--size", default="medium", choices=list(SIZE_PRESETS.keys()))
    args = parser.parse_args()

    device = pick_device(args.device)
    reuse = not args.no_reuse
    if args.probe_memory:
        run_probe_memory(device, size=args.size)
        return
    if args.stage1_block_a:
        run_stage1_block_a(device, reuse=reuse)
        return
    if args.stage1_block_b:
        run_stage1_block_b(
            device, ta_lr_override=args.ta_lr, v_quant_override=args.v_quant, reuse=reuse
        )
        return
    if args.stage2_probes:
        run_stage2_probes(device)
        return
    if args.stage2_pre_c:
        run_stage2_pre_c(device, reuse=reuse)
        return
    if args.stage2_block_c:
        run_stage2_block_c(
            device,
            trms_lr_override=args.trms_lr,
            ste_lr_override=args.ste_lr,
            reuse=reuse,
        )
        return
    if args.stage2_block_d1:
        run_stage2_block_d1(device, reuse=reuse)
        return
    if args.stage2_block_d2:
        run_stage2_block_d2(device, reuse=reuse)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
