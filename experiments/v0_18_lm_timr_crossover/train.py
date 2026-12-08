#!/usr/bin/env python3
"""v0.18 Transformer LM TIMR Crossover & Calibration on enwik8."""

from __future__ import annotations

import argparse
import gc
import json
import math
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

from experiments.v0_18_lm_timr_crossover.model import (  # noqa: E402
    SIZE_PRESETS,
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)

DATA_PATH = REPO_ROOT / "data" / "enwik8"
RESULTS_DIR = REPO_ROOT / "results" / "v0_18_lm_timr_crossover"
CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_18_lm_timr_crossover"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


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
    size: str,
    mode: str,
    seq_len: int = 512,
    lr_main: float,
    lr_aux: float,
    seed: int = 0,
    grad_checkpoint: bool = True,
    residual_depth_init: bool = False,
    device: torch.device,
) -> tuple[TIMRGPT, torch.optim.Optimizer]:
    preset = SIZE_PRESETS[size]
    cfg = GPTConfig(
        seq_len=seq_len,
        n_layers=preset["n_layers"],
        d_model=preset["d_model"],
        n_heads=preset["n_heads"],
        mode=mode,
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
                {"params": decay_params, "weight_decay": 0.1},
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
    if model.cfg.mode in (
        "scalar_ed_1bit",
        "ternary_ed_158bit",
        "ternary_eco_158bit",
        "ternary_lion_ed",
        "ternary_adam8bit",
    ):
        model.clamp_alphas_(1e-4)
    return float(loss.item())


def run_lm_arm(
    *,
    size: str,
    mode: str,
    steps: int,
    batch_size: int = 8,
    seq_len: int = 512,
    lr_main: float,
    lr_aux: float = 1e-3,
    warmup_steps: int = 30,
    eval_every: int = 150,
    eval_batches: int = 64,
    residual_depth_init: bool = False,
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
        seed=seed,
        grad_checkpoint=True,
        residual_depth_init=residual_depth_init,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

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
        factor = cosine_lr_factor(step, steps, warmup_steps)
        x, y = sample_batch(train_data, batch_size, seq_len, rng, device)
        loss_val = train_step(
            model,
            aux_opt,
            x,
            y,
            lr_main_cur=lr_main * factor,
            lr_aux_cur=lr_aux * factor,
            device=device,
        )
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss at step {step} for {size}/{mode} lr={lr_main}")
        if step % eval_every == 0 or step == steps:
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
            history.append(
                {
                    "step": step,
                    "tokens": step * batch_size * seq_len,
                    "elapsed_sec": elapsed,
                    "train_loss": round(loss_val, 4),
                    "val_bpc": round(val_bpc, 4),
                }
            )
            print(
                f"[{size} | {mode} lr={lr_main}] step {step:04d}/{steps} "
                f"train_loss={loss_val:.3f} val_bpc={val_bpc:.4f} best={best_bpc:.4f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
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
    sp = model.mean_sparsity()
    sparsity = round(sp, 4) if sp is not None else None
    tokens_total = steps * batch_size * seq_len
    train_tflops_est = round(8.0 * mem["n_linear_params"] * tokens_total / 1e12, 3)
    result = {
        "size": size,
        "mode": mode,
        "lr_main": lr_main,
        "lr_aux": lr_aux,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens": tokens_total,
        "init_val_bpc": round(init_bpc, 4),
        "final_val_bpc": history[-1]["val_bpc"],
        "best_val_bpc": round(best_bpc, 4),
        "test_bpc": test_bpc,
        "sparsity": sparsity,
        "peak_vram_mb": peak_vram,
        "seconds": round(dt, 2),
        "tokens_per_sec": round(tokens_total / max(1e-6, dt), 1),
        "train_tflops_est": train_tflops_est,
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
    size: str,
    mode: str,
    batch_size: int = 8,
    seq_len: int = 512,
    warmup: int = 5,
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
            lr_main=1e-3 if "adam" in mode else 0.05,
            lr_aux=1e-3,
            seed=0,
            grad_checkpoint=True,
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
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        mem = measure_lm_memory(model, aux_opt)
        peak_vram = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            if device.type == "cuda"
            else 0.0
        )
        ms_per_step = (dt / iters) * 1000.0
        tok_per_s = (iters * batch_size * seq_len) / max(1e-6, dt)
        return {
            "status": "OK",
            "size": size,
            "mode": mode,
            "n_linear_params": mem["n_linear_params"],
            "n_total_params": mem["n_total_params"],
            "persistent_mb": mem["persistent_mb"],
            "bytes_per_linear_param": mem["bytes_per_linear_param"],
            "peak_vram_mb": peak_vram,
            "ms_per_step": round(ms_per_step, 2),
            "tokens_per_sec": round(tok_per_s, 1),
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "OOM", "size": size, "mode": mode}
    finally:
        del model, aux_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_calibration(device: torch.device, *, batch_size: int = 8, seq_len: int = 512) -> None:
    train_data, val_data, _ = load_enwik8_splits()
    print("=== Phase 1: Memory & Speed Matrix (B=8, T=512) ===", flush=True)
    matrix: list[dict[str, Any]] = []
    for size in ("small", "medium", "large", "xl"):
        for mode in VALID_MODES:
            row = probe_memory_and_speed(
                size=size, mode=mode, batch_size=batch_size, seq_len=seq_len, device=device
            )
            matrix.append(row)
            if row["status"] == "OK":
                print(
                    f"  {size:6s} | {mode:17s} | lin={row['n_linear_params']/1e6:5.1f}M | "
                    f"pers={row['persistent_mb']:6.1f} MB ({row['bytes_per_linear_param']:5.2f} B/p) | "
                    f"peak_vram={row['peak_vram_mb']:6.1f} MB | {row['ms_per_step']:6.1f} ms/step "
                    f"({row['tokens_per_sec']:7.0f} tok/s)",
                    flush=True,
                )
            else:
                print(f"  {size:6s} | {mode:17s} | OOM", flush=True)

    print("\n=== Phase 2: 300-Step LR Sanity Check on Small (14.2M linear) ===", flush=True)
    lr_grid = [
        ("bf16_adamw", 1e-3),
        ("bf16_adam8bit", 1e-3),
        ("scalar_ed_1bit", 0.05),
        ("scalar_ed_1bit", 0.08),
        ("ternary_ed_158bit", 0.03),
        ("ternary_ed_158bit", 0.05),
    ]
    sanity_runs: list[dict[str, Any]] = []
    for mode, lr_main in lr_grid:
        res = run_lm_arm(
            size="small",
            mode=mode,
            steps=300,
            batch_size=batch_size,
            seq_len=seq_len,
            lr_main=lr_main,
            lr_aux=1e-3,
            warmup_steps=30,
            eval_every=150,
            eval_batches=32,
            seed=42,
            device=device,
            train_data=train_data,
            val_data=val_data,
        )
        sanity_runs.append(res)

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "matrix": matrix,
        "sanity_300": sanity_runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "calibration.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved calibration report to {out}", flush=True)


def render_sweep_results_md(summary: dict[str, Any]) -> str:
    rows = summary["runs"]
    tokens_m = summary["tokens_per_arm"] / 1e6
    lines = [
        "# v0.18 Results — Transformer LM Peak-VRAM TIMR Crossover (`enwik8`)",
        "",
        f"**Dataset:** `enwik8` (90M/5M/5M train/val/test, `B={summary['batch_size']}`, `T={summary['seq_len']}`, `{summary['steps']}` steps = `{tokens_m:.2f}M` tokens/arm, seed `{summary['seed']}`)  ",
        f"**Device:** `{summary['device']}` (`{summary['gpu_name']}`)  ",
        "**Raw JSON:** `results/v0_18_lm_timr_crossover/sweep_summary.json`",
        "",
        "| Size | Mode | Lin Params | Persistent MB | B/p | Peak VRAM (MB) | Val BPC | Test BPC | Sparsity | Time (s) | Est. TFLOPs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m = r["memory"]
        sp = f"{r['sparsity']:.1%}" if r.get("sparsity") is not None else "—"
        tbpc = f"{r['test_bpc']:.4f}" if r.get("test_bpc") is not None else "—"
        lines.append(
            f"| `{r['size']}` | `{r['mode']}` | {m['n_linear_params']/1e6:.1f}M | "
            f"{m['persistent_mb']:.1f} | {m['bytes_per_linear_param']:.2f} | "
            f"**{r['peak_vram_mb']:.1f}** | **{r['best_val_bpc']:.4f}** | {tbpc} | {sp} | "
            f"{r['seconds']:.1f} | {r['train_tflops_est']:.2f} |"
        )

    by_key = {(r["size"], r["mode"]): r for r in rows}
    lines.extend(["", "## Iso-Peak-VRAM Crossover Pairings", ""])

    def _pair_line(
        idx: int,
        budget: str,
        target_key: tuple[str, str],
        cmp_keys: list[tuple[str, str]],
    ) -> str | None:
        t = by_key.get(target_key)
        cmps = [by_key[k] for k in cmp_keys if k in by_key]
        if t is None or not cmps:
            return None
        parts = []
        for c in cmps:
            dbpc = t["best_val_bpc"] - c["best_val_bpc"]
            vram_ratio = c["peak_vram_mb"] / max(1e-6, t["peak_vram_mb"])
            pers_ratio = c["memory"]["persistent_mb"] / max(1e-6, t["memory"]["persistent_mb"])
            param_ratio = t["memory"]["n_linear_params"] / max(1e-6, c["memory"]["n_linear_params"])
            verdict = "BEATS" if dbpc < 0 else "trails"
            parts.append(
                f"vs `{c['size']} {c['mode']}` ({c['best_val_bpc']:.4f} BPC @ {c['peak_vram_mb']:.1f} MB peak / "
                f"{c['memory']['persistent_mb']:.1f} MB pers): **{verdict} by {dbpc:+.4f} BPC** "
                f"with {param_ratio:.2f}× params, {vram_ratio:.2f}× Peak VRAM ratio, {pers_ratio:.1f}× less persistent RAM"
            )
        return (
            f"{idx}. **{budget} (`{t['size']} {t['mode']}`: {t['best_val_bpc']:.4f} BPC @ "
            f"{t['peak_vram_mb']:.1f} MB Peak VRAM, {t['memory']['persistent_mb']:.1f} MB pers):**\n   - "
            + "\n   - ".join(parts)
        )

    pairings = [
        _pair_line(
            1,
            "~300–385 MB Peak VRAM",
            ("medium", "ternary_ed_158bit"),
            [("small", "bf16_adamw"), ("small", "bf16_adam8bit")],
        ),
        _pair_line(
            2,
            "~650–675 MB Peak VRAM",
            ("large", "ternary_ed_158bit"),
            [("medium", "bf16_adamw"), ("large", "scalar_ed_1bit")],
        ),
        _pair_line(
            3,
            "~465–675 MB Peak VRAM (Ternary + 8-bit Adam)",
            ("medium", "ternary_adam8bit"),
            [("medium", "bf16_adam8bit"), ("medium", "bf16_adamw")],
        ),
        _pair_line(
            4,
            "~820–885 MB Peak VRAM (Ternary + 8-bit Adam)",
            ("large", "ternary_adam8bit"),
            [("large", "bf16_adam8bit"), ("medium", "bf16_adamw")],
        ),
        _pair_line(
            5,
            "~1250–1665 MB Peak VRAM (XL Ternary vs Large BF16+AdamW)",
            ("xl", "ternary_adam8bit"),
            [("large", "bf16_adamw"), ("large", "bf16_adam8bit")],
        ),
        _pair_line(
            6,
            "~885–950 MB Peak VRAM",
            ("xl", "ternary_ed_158bit"),
            [("large", "bf16_adam8bit"), ("large", "bf16_adamw")],
        ),
    ]
    for p in pairings:
        if p:
            lines.append(p)
    lines.append(
        "\n*(Note: `Est. TFLOPs = 8 * N_linear * tokens / 1e12` for activation-checkpointed training.)*"
    )
    return "\n".join(lines)


def rebuild_sweep_summary(*, steps: int = 2500, seed: int = 42) -> None:
    """Combine all saved sweep/*.json arms in canonical order and regenerate RESULTS.md."""
    sweep_dir = RESULTS_DIR / "sweep"
    size_order = {k: i for i, k in enumerate(SIZE_PRESETS.keys())}
    mode_order = {m: i for i, m in enumerate(VALID_MODES)}
    paths = sorted(sweep_dir.glob(f"*_st{steps}_s{seed}.json"))
    runs = [json.loads(p.read_text()) for p in paths]
    runs.sort(
        key=lambda r: (
            size_order.get(r["size"], 99),
            mode_order.get(r["mode"], 99),
        )
    )
    if not runs:
        raise RuntimeError(f"No sweep JSON files found in {sweep_dir}")
    ref = runs[0]
    summary = {
        "experiment": "v0_18_lm_timr_crossover",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "steps": steps,
        "batch_size": ref["batch_size"],
        "seq_len": ref["seq_len"],
        "tokens_per_arm": steps * ref["batch_size"] * ref["seq_len"],
        "residual_depth_init": True,
        "seed": seed,
        "runs": runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "sweep_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_sweep_results_md(summary)
    (EXP_DIR / "RESULTS.md").write_text(md + "\n")
    print("\n" + md, flush=True)


def run_sweep(
    device: torch.device,
    *,
    steps: int = 2500,
    batch_size: int = 8,
    seq_len: int = 512,
    lr_ternary: float = 0.02,
    lr_scalar: float = 0.03,
    lr_aux: float = 1e-3,
    warmup_steps: int = 125,
    eval_every: int = 500,
    eval_batches: int = 64,
    seed: int = 42,
    reuse: bool = True,
) -> None:
    train_data, val_data, test_data = load_enwik8_splits()
    arms: list[tuple[str, str, float]] = [
        ("small", "bf16_adamw", 1e-3),
        ("small", "bf16_adam8bit", 1e-3),
        ("small", "ternary_ed_158bit", lr_ternary),
        ("medium", "bf16_adamw", 8e-4),
        ("medium", "bf16_adam8bit", 8e-4),
        ("medium", "ternary_ed_158bit", lr_ternary),
        ("large", "bf16_adamw", 6e-4),
        ("large", "bf16_adam8bit", 6e-4),
        ("large", "scalar_ed_1bit", lr_scalar),
        ("large", "ternary_ed_158bit", lr_ternary),
        ("xl", "ternary_ed_158bit", lr_ternary),
    ]
    sweep_dir = RESULTS_DIR / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for size, mode, lr_main in arms:
        arm_path = sweep_dir / f"{size}_{mode}_st{steps}_s{seed}.json"
        if reuse and arm_path.exists():
            res = json.loads(arm_path.read_text())
            print(
                f"[{size} | {mode}] REUSED {arm_path.name} -> val_bpc={res['best_val_bpc']:.4f} "
                f"peak_vram={res['peak_vram_mb']:.1f} MB",
                flush=True,
            )
            runs.append(res)
            continue

        res = run_lm_arm(
            size=size,
            mode=mode,
            steps=steps,
            batch_size=batch_size,
            seq_len=seq_len,
            lr_main=lr_main,
            lr_aux=lr_aux,
            warmup_steps=warmup_steps,
            eval_every=eval_every,
            eval_batches=eval_batches,
            residual_depth_init=True,
            seed=seed,
            device=device,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        )
        arm_path.write_text(json.dumps(res, indent=2) + "\n")
        runs.append(res)

    summary = {
        "experiment": "v0_18_lm_timr_crossover",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_arm": steps * batch_size * seq_len,
        "residual_depth_init": True,
        "lr_ternary": lr_ternary,
        "lr_scalar": lr_scalar,
        "lr_aux": lr_aux,
        "warmup_steps": warmup_steps,
        "seed": seed,
        "runs": runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "sweep_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_sweep_results_md(summary)
    (EXP_DIR / "RESULTS.md").write_text(md + "\n")
    print("\n" + md, flush=True)


def run_diagnose(device: torch.device, *, batch_size: int = 8, seq_len: int = 512) -> None:
    train_data, val_data, _ = load_enwik8_splits()
    candidates = [
        ("ternary_ed_158bit", 0.02),
        ("ternary_eco_158bit", 0.02),
        ("ternary_lion_ed", 0.01),
        ("ternary_lion_ed", 0.02),
    ]
    print("=== Diagnostic Phase 1: Medium (32.1M, 1000 steps, residual_depth_init=True) ===", flush=True)
    medium_runs: list[dict[str, Any]] = []
    for mode, lr_main in candidates:
        try:
            res = run_lm_arm(
                size="medium",
                mode=mode,
                steps=1000,
                batch_size=batch_size,
                seq_len=seq_len,
                lr_main=lr_main,
                lr_aux=1e-3,
                warmup_steps=50,
                eval_every=500,
                eval_batches=64,
                residual_depth_init=True,
                seed=42,
                device=device,
                train_data=train_data,
                val_data=val_data,
            )
            res["status"] = "OK"
            medium_runs.append(res)
        except RuntimeError as exc:
            print(f"[medium | {mode} lr={lr_main}] FAILED: {exc}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            medium_runs.append({"status": "FAIL", "size": "medium", "mode": mode, "lr_main": lr_main, "error": str(exc)})

    ok_runs = [r for r in medium_runs if r.get("status") == "OK"]
    large_run: dict[str, Any] | None = None
    if ok_runs:
        winner = min(ok_runs, key=lambda r: r["final_val_bpc"])
        print(
            f"\n=== Diagnostic Phase 2: Winner Large (84.9M, 500 steps): "
            f"{winner['mode']} lr={winner['lr_main']} ===",
            flush=True,
        )
        try:
            large_run = run_lm_arm(
                size="large",
                mode=winner["mode"],
                steps=500,
                batch_size=batch_size,
                seq_len=seq_len,
                lr_main=winner["lr_main"],
                lr_aux=1e-3,
                warmup_steps=50,
                eval_every=500,
                eval_batches=64,
                residual_depth_init=True,
                seed=42,
                device=device,
                train_data=train_data,
                val_data=val_data,
            )
            large_run["status"] = "OK"
        except RuntimeError as exc:
            print(f"[large | {winner['mode']} lr={winner['lr_main']}] FAILED: {exc}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            large_run = {
                "status": "FAIL",
                "size": "large",
                "mode": winner["mode"],
                "lr_main": winner["lr_main"],
                "error": str(exc),
            }

    payload = {
        "experiment": "v0_18_diagnostic",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "medium_1000": medium_runs,
        "winner_large_500": large_run,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "diagnostic.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved diagnostic report to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.18 Transformer LM TIMR Crossover")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--rebuild-summary", action="store_true")
    parser.add_argument("--sweep-steps", type=int, default=2500)
    parser.add_argument("--lr-ternary", type=float, default=0.02)
    parser.add_argument("--lr-scalar", type=float, default=0.03)
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--residual-depth-init", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--size", default="small", choices=list(SIZE_PRESETS.keys()))
    parser.add_argument("--mode", default="ternary_ed_158bit", choices=list(VALID_MODES))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr-main", type=float, default=0.05)
    parser.add_argument("--lr-aux", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.rebuild_summary:
        rebuild_sweep_summary(steps=args.sweep_steps, seed=args.seed)
        return

    device = pick_device(args.device)
    if args.calibrate:
        run_calibration(device, batch_size=args.batch_size, seq_len=args.seq_len)
        return
    if args.diagnose:
        run_diagnose(device, batch_size=args.batch_size, seq_len=args.seq_len)
        return
    if args.sweep:
        run_sweep(
            device,
            steps=args.sweep_steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_ternary=args.lr_ternary,
            lr_scalar=args.lr_scalar,
            lr_aux=args.lr_aux,
            warmup_steps=max(1, args.sweep_steps // 20),
            eval_every=max(1, args.sweep_steps // 5),
            seed=args.seed,
            reuse=not args.no_reuse,
        )
        return

    train_data, val_data, test_data = load_enwik8_splits()
    res = run_lm_arm(
        size=args.size,
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr_main=args.lr_main,
        lr_aux=args.lr_aux,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        residual_depth_init=args.residual_depth_init,
        seed=args.seed,
        device=device,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
    )
    out = Path(args.out) if args.out else (RESULTS_DIR / f"{args.size}_{args.mode}_s{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
