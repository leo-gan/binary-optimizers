#!/usr/bin/env python3
"""v0.21 Next-Gen Ternary Training & Sprint 1 Benchmark Runner."""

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

from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    SIZE_PRESETS,
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)

DATA_PATH = REPO_ROOT / "data" / "enwik8"
RESULTS_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"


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


@torch.no_grad()
def evaluate_full_split_bpc(
    model: TIMRGPT,
    data: np.ndarray | np.memmap,
    *,
    seq_len: int = 512,
    batch_size: int = 32,
    device: torch.device,
) -> tuple[float, int]:
    """Evaluate exact non-overlapping sequences across the entire split."""
    was_training = model.training
    model.eval()
    n_seqs = (len(data) - 1) // seq_len
    total_loss = 0.0
    total_tokens = 0
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    for start_idx in range(0, n_seqs, batch_size):
        end_idx = min(n_seqs, start_idx + batch_size)
        starts = np.arange(start_idx, end_idx, dtype=np.int64) * seq_len
        offsets = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = torch.from_numpy(np.asarray(data[offsets], dtype=np.int64))
        x = chunk[:, :-1].to(device=device, non_blocking=True)
        y = chunk[:, 1:].to(device=device, non_blocking=True)
        with autocast_ctx:
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum"
            )
        total_loss += float(loss.item())
        total_tokens += int(y.numel())

    if was_training:
        model.train()
    return (total_loss / max(1, total_tokens)) / math.log(2.0), total_tokens


def cosine_progress(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return 0.0
    denom = max(1, total_steps - warmup_steps)
    return min(1.0, max(0.0, (step - warmup_steps) / denom))


def cosine_lr_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return step / max(1, warmup_steps)
    progress = cosine_progress(step, total_steps, warmup_steps)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model_and_aux_opt(
    *,
    size: str = "medium",
    mode: str,
    seq_len: int = 512,
    lr_main: float,
    lr_aux: float = 1e-3,
    d_clip: float | None = 1.0,
    res_blend: float = 0.2,
    ns_steps: int = 5,
    weight_decay: float = 0.01,
    seed: int = 0,
    grad_checkpoint: bool = True,
    int8_checkpoint: bool = False,
    use_triton: bool = False,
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
        d_clip=d_clip,
        res_blend=res_blend,
        ns_steps=ns_steps,
        weight_decay=weight_decay,
        grad_checkpoint=grad_checkpoint,
        int8_checkpoint=int8_checkpoint,
        use_triton=use_triton,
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
    autoflip_enabled: bool = False,
    autoflip_target_cur: float = 1e-3,
    hysteresis_delta_cur: float = 0.0,
    sign_gate_gamma_cur: float = 1.0,
    device: torch.device,
) -> float:
    aux_opt.zero_grad(set_to_none=True)
    if model.cfg.mode == "bf16_adamw":
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_main_cur
    else:
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_aux_cur
        if autoflip_enabled:
            model.set_autoflip_target(True, target=autoflip_target_cur)
        else:
            model.set_layer_lr(lr_main_cur)
        model.set_hysteresis_delta(hysteresis_delta_cur)
        model.set_sign_gate_gamma(sign_gate_gamma_cur)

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
    d_clip: float | None = 1.0,
    res_blend: float = 0.2,
    ns_steps: int = 5,
    hysteresis_max: float = 0.0,
    sign_gate_min: float = 1.0,
    autoflip: bool = False,
    autoflip_fmax: float = 2.5e-3,
    autoflip_fmin: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    eval_every: int = 500,
    eval_batches: int = 64,
    grad_checkpoint: bool = True,
    int8_checkpoint: bool = False,
    use_triton: bool = False,
    deterministic_quant: bool = False,
    freeze_alpha: bool = False,
    full_eval: bool = False,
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
        d_clip=d_clip,
        res_blend=res_blend,
        ns_steps=ns_steps,
        weight_decay=weight_decay,
        seed=seed,
        grad_checkpoint=grad_checkpoint,
        int8_checkpoint=int8_checkpoint,
        use_triton=use_triton,
        residual_depth_init=residual_depth_init,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        device=device,
    )
    if deterministic_quant:
        model.set_deterministic_quant(True)
    if freeze_alpha:
        model.freeze_alphas_()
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
        prog = cosine_progress(step, steps, warmup_steps)
        ramp = 0.5 * (1.0 - math.cos(math.pi * prog))
        hyst_cur = float(hysteresis_max) * ramp
        gate_cur = 1.0 - (1.0 - float(sign_gate_min)) * ramp
        af_target = float(autoflip_fmin) + (float(autoflip_fmax) - float(autoflip_fmin)) * 0.5 * (
            1.0 + math.cos(math.pi * prog)
        )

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
            autoflip_enabled=autoflip,
            autoflip_target_cur=af_target,
            hysteresis_delta_cur=hyst_cur,
            sign_gate_gamma_cur=gate_cur,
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
                f"flip={dyn['flip_rate']} sat={dyn['residual_sat_frac']} "
                f"lr={dyn['mean_layer_lr']} ({elapsed:.1f}s)",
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
    full_val_bpc: float | None = None
    full_val_tokens: int | None = None
    full_test_bpc: float | None = None
    full_test_tokens: int | None = None
    if full_eval:
        v_full, v_toks = evaluate_full_split_bpc(model, val_data, seq_len=seq_len, device=device)
        full_val_bpc = round(v_full, 4)
        full_val_tokens = int(v_toks)
        if test_data is not None:
            t_full, t_toks = evaluate_full_split_bpc(model, test_data, seq_len=seq_len, device=device)
            full_test_bpc = round(t_full, 4)
            full_test_tokens = int(t_toks)
    tokens_total = steps * batch_size * seq_len
    result = {
        "arm_id": arm_id,
        "size": size,
        "mode": mode,
        "use_triton": use_triton,
        "int8_checkpoint": int8_checkpoint,
        "deterministic_quant": deterministic_quant,
        "freeze_alpha": freeze_alpha,
        "d_clip": d_clip,
        "res_blend": res_blend,
        "ns_steps": ns_steps,
        "hysteresis_max": hysteresis_max,
        "sign_gate_min": sign_gate_min,
        "autoflip": autoflip,
        "autoflip_fmax": autoflip_fmax,
        "autoflip_fmin": autoflip_fmin,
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
        "eval_batches": eval_batches,
        "eval_tokens": eval_batches * batch_size * seq_len,
        "tokens": tokens_total,
        "init_val_bpc": round(init_bpc, 4),
        "final_val_bpc": history[-1]["val_bpc"],
        "best_val_bpc": round(best_bpc, 4),
        "test_bpc": test_bpc,
        "full_val_bpc": full_val_bpc,
        "full_val_tokens": full_val_tokens,
        "full_test_bpc": full_test_bpc,
        "full_test_tokens": full_test_tokens,
        "init_residual_vars": init_residual_vars,
        "final_dynamics": final_dynamics,
        "peak_alloc_mib": cuda_mem["peak_alloc_mib"],
        "peak_reserved_mib": cuda_mem["peak_reserved_mib"],
        "nvml_proc_mib": cuda_mem["nvml_proc_mib"],
        "seconds": round(dt, 2),
        "tokens_per_sec": round(tokens_total / max(1e-6, dt), 1),
        "ms_per_step": round((dt / max(1, steps)) * 1000.0, 2),
        "memory": mem,
        "history": history,
    }
    del model, aux_opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


SPRINT1_MEDIUM_ARMS: list[dict[str, Any]] = [
    {
        "arm_id": "S1_med_adafactor_z15_lr0.03",
        "size": "medium",
        "mode": "unified_adafactor_z15",
        "lr_main": 0.03,
        "steps": 2500,
        "warmup_steps": 125,
        "eval_every": 500,
    },
    {
        "arm_id": "S1_med_adafactor_z20_lr0.03",
        "size": "medium",
        "mode": "unified_adafactor_z20",
        "lr_main": 0.03,
        "steps": 2500,
        "warmup_steps": 125,
        "eval_every": 500,
    },
    {
        "arm_id": "S1_med_ortho_z15_lr0.02",
        "size": "medium",
        "mode": "ternary_ortho_ed_z15",
        "lr_main": 0.02,
        "steps": 2500,
        "warmup_steps": 125,
        "eval_every": 500,
    },
    {
        "arm_id": "S1_med_res_ortho_z15_lr0.02",
        "size": "medium",
        "mode": "ternary_res_ortho_ed_z15",
        "lr_main": 0.02,
        "steps": 2500,
        "warmup_steps": 125,
        "eval_every": 500,
    },
]

SPRINT1_SMALL_ARMS: list[dict[str, Any]] = [
    {
        "arm_id": "S1_small_adafactor_z15_lr0.03",
        "size": "small",
        "mode": "unified_adafactor_z15",
        "lr_main": 0.03,
        "steps": 10000,
        "warmup_steps": 250,
        "eval_every": 1000,
    },
    {
        "arm_id": "S1_small_adafactor_z15_hyst015_lr0.03",
        "size": "small",
        "mode": "unified_adafactor_z15",
        "lr_main": 0.03,
        "hysteresis_max": 0.15,
        "steps": 10000,
        "warmup_steps": 250,
        "eval_every": 1000,
    },
    {
        "arm_id": "S1_small_ortho_z15_lr0.02",
        "size": "small",
        "mode": "ternary_ortho_ed_z15",
        "lr_main": 0.02,
        "steps": 10000,
        "warmup_steps": 250,
        "eval_every": 1000,
    },
]


def save_result_json(result: dict[str, Any], out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['arm_id']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def render_sprint1_summary_md(results: list[dict[str, Any]]) -> str:
    lines = [
        "# v0.21 Sprint 1 Results — Unified 1-Byte Ternary (`enwik8`)",
        "",
        "| Arm ID | Size | Mode | LR | LayerBuf B/p | Linear B/p | Pers (MiB) | Alloc (MiB) | Final Val BPC | Best Val BPC | Test BPC | Flip Rate | Sat Frac | Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        mem = r["memory"]
        dyn = r.get("final_dynamics") or {}
        lines.append(
            f"| `{r['arm_id']}` | `{r['size']}` | `{r['mode']}` | {r['lr_main']} "
            f"| {mem['layer_buffer_bytes_per_param']:.4f} | {mem['bytes_per_linear_param']:.4f} "
            f"| {mem['persistent_mib']:.2f} | {r['peak_alloc_mib']:.2f} "
            f"| **{r['final_val_bpc']:.4f}** | {r['best_val_bpc']:.4f} "
            f"| {r['test_bpc'] if r['test_bpc'] is not None else '—'} "
            f"| {dyn.get('flip_rate', '—')} | {dyn.get('residual_sat_frac', '—')} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def update_summary_md(out_dir: Path = RESULTS_DIR) -> None:
    results = []
    for p in sorted(out_dir.glob("S1_*.json")):
        data = json.loads(p.read_text())
        if isinstance(data, dict) and "memory" in data:
            results.append(data)
    if results:
        (out_dir / "SPRINT1_RESULTS.md").write_text(render_sprint1_summary_md(results))


def run_suite(
    arms: list[dict[str, Any]],
    *,
    device: torch.device,
    out_dir: Path = RESULTS_DIR,
    force: bool = False,
) -> list[dict[str, Any]]:
    train_data, val_data, test_data = load_enwik8_splits()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for arm in arms:
        arm_id = arm["arm_id"]
        json_path = out_dir / f"{arm_id}.json"
        if json_path.exists() and not force:
            print(f"[skip] {arm_id} already exists at {json_path}", flush=True)
            results.append(json.loads(json_path.read_text()))
            continue
        res = run_lm_arm(
            **arm,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        )
        save_result_json(res, out_dir=out_dir)
        results.append(res)
        update_summary_md(out_dir=out_dir)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v0.21 Next-Gen Ternary Trainer")
    p.add_argument("--suite", choices=("sprint1_medium", "sprint1_small"), default=None)
    p.add_argument("--mode", choices=VALID_MODES, default="unified_adafactor_z15")
    p.add_argument("--size", choices=tuple(SIZE_PRESETS.keys()), default="medium")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--warmup-steps", type=int, default=125)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr-main", type=float, default=0.03)
    p.add_argument("--lr-aux", type=float, default=1e-3)
    p.add_argument("--d-clip", type=float, default=1.0)
    p.add_argument("--res-blend", type=float, default=0.2)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--hysteresis-max", type=float, default=0.0)
    p.add_argument("--sign-gate-min", type=float, default=1.0)
    p.add_argument("--autoflip", action="store_true")
    p.add_argument("--autoflip-fmax", type=float, default=2.5e-3)
    p.add_argument("--autoflip-fmin", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arm-id", type=str, default=None)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--int8-checkpoint", action="store_true")
    p.add_argument("--use-triton", action="store_true")
    p.add_argument("--deterministic-quant", action="store_true")
    p.add_argument("--freeze-alpha", action="store_true")
    p.add_argument("--full-eval", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--no-residual-depth-init", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device)
    if args.suite == "sprint1_medium":
        run_suite(SPRINT1_MEDIUM_ARMS, device=device, force=args.force)
        return
    if args.suite == "sprint1_small":
        run_suite(SPRINT1_SMALL_ARMS, device=device, force=args.force)
        return

    arm_id = args.arm_id or f"{args.size}_{args.mode}_lr{args.lr_main}_s{args.seed}"
    train_data, val_data, test_data = load_enwik8_splits()
    res = run_lm_arm(
        arm_id=arm_id,
        size=args.size,
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr_main=args.lr_main,
        lr_aux=args.lr_aux,
        d_clip=args.d_clip if args.d_clip > 0 else None,
        res_blend=args.res_blend,
        ns_steps=args.ns_steps,
        hysteresis_max=args.hysteresis_max,
        sign_gate_min=args.sign_gate_min,
        autoflip=args.autoflip,
        autoflip_fmax=args.autoflip_fmax,
        autoflip_fmin=args.autoflip_fmin,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        grad_checkpoint=not args.no_grad_checkpoint,
        int8_checkpoint=args.int8_checkpoint,
        use_triton=args.use_triton,
        deterministic_quant=args.deterministic_quant,
        freeze_alpha=args.freeze_alpha,
        full_eval=args.full_eval,
        residual_depth_init=not args.no_residual_depth_init,
        seed=args.seed,
        device=device,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
    )
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR
    path = save_result_json(res, out_dir=out_dir)
    if out_dir == RESULTS_DIR:
        update_summary_md(out_dir=out_dir)
    print(json.dumps({"saved": str(path), "final_val_bpc": res["final_val_bpc"], "memory": res["memory"]}, indent=2))


if __name__ == "__main__":
    main()
