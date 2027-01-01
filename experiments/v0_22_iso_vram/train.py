#!/usr/bin/env python3
"""Training and evaluation runner for v0.22 Iso-VRAM Ternary vs. 16-Bit scaling study."""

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

from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    collect_cuda_memory_stats,
    cosine_lr_factor,
    evaluate_bpc,
    evaluate_full_split_bpc,
    load_enwik8_splits,
    sample_batch,
    set_seed,
)
from experiments.v0_22_iso_vram.model import (  # noqa: E402
    VALID_MODES,
    IsoVRAMGPT,
    IsoVRAMGPTConfig,
    build_iso_vram_model,
    measure_iso_vram_memory,
)


def load_bpe_memmap_splits(
    data_dir: Path,
) -> tuple[np.memmap, np.memmap, np.memmap, dict[str, Any]]:
    """Load disjoint uint16 BPE memmap splits and metadata from data_dir."""
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"BPE metadata not found at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train_mm = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_mm = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    test_mm = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
    return train_mm, val_mm, test_mm, meta


class NonOverlappingBatchSampler:
    """Deterministic seed-shuffled, non-overlapping sequence-chunk epoch sampler."""

    def __init__(
        self,
        data: np.ndarray | np.memmap,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.n_chunks = (len(data) - 1) // self.seq_len
        if self.n_chunks < 1:
            raise ValueError(
                f"Data length {len(data)} is too short for seq_len={self.seq_len}"
            )
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self.n_chunks).astype(np.int64)
        self._pos = 0
        self.chunks_served = 0
        self.epochs_completed = 0

    def next_indices(self) -> np.ndarray:
        out = np.empty(self.batch_size, dtype=np.int64)
        filled = 0
        while filled < self.batch_size:
            rem = self.n_chunks - self._pos
            if rem <= 0:
                self.epochs_completed += 1
                self._order = self.rng.permutation(self.n_chunks).astype(np.int64)
                self._pos = 0
                rem = self.n_chunks
            take = min(rem, self.batch_size - filled)
            out[filled : filled + take] = self._order[self._pos : self._pos + take]
            self._pos += take
            filled += take
        self.chunks_served += self.batch_size
        return out

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.next_indices() * self.seq_len
        offsets = starts[:, None] + np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunk = torch.from_numpy(np.asarray(self.data[offsets], dtype=np.int64))
        x = chunk[:, :-1].to(device=device, non_blocking=True)
        y = chunk[:, 1:].to(device=device, non_blocking=True)
        return x, y

    @property
    def unique_tokens_seen(self) -> int:
        return min(self.chunks_served, self.n_chunks) * self.seq_len

    @property
    def epochs_seen(self) -> float:
        return self.chunks_served / float(max(1, self.n_chunks))


def train_macro_step(
    model: IsoVRAMGPT,
    aux_opt: torch.optim.Optimizer,
    x_full: torch.Tensor,
    y_full: torch.Tensor,
    *,
    micro_steps: int,
    lr_main_cur: float,
    lr_aux_cur: float,
    lr_emb_cur: float | None = None,
    device: torch.device,
) -> float:
    """Execute one macro-step over x_full/y_full with optional fractional micro-batching (Idea B)."""
    aux_opt.zero_grad(set_to_none=True)
    is_full_opt_mode = model.cfg.mode in ("bf16_adamw", "ternary_ste_adamw", "bf16_adam8bit")
    is_hybrid_mode = model.cfg.mode == "hybrid_u1b_emb8bit"
    if is_full_opt_mode:
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_main_cur
    elif is_hybrid_mode:
        for pg in aux_opt.param_groups:
            if pg.get("role") == "emb":
                pg["lr"] = lr_emb_cur if lr_emb_cur is not None else lr_aux_cur
            else:
                pg["lr"] = lr_aux_cur
        model.set_layer_lr(lr_main_cur / float(micro_steps))
    else:
        for pg in aux_opt.param_groups:
            pg["lr"] = lr_aux_cur
        emb_lr_eff = (
            lr_emb_cur
            if lr_emb_cur is not None
            else (lr_aux_cur if model.cfg.mode == "unified_1b" else lr_main_cur)
        )
        model.set_layer_lr(lr_main_cur / float(micro_steps), emb_lr=emb_lr_eff / float(micro_steps))

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    total_batch = x_full.shape[0]
    micro_batch = total_batch // micro_steps
    if micro_batch * micro_steps != total_batch:
        raise ValueError(f"total_batch={total_batch} not divisible by micro_steps={micro_steps}")

    loss_sum = 0.0
    for k in range(micro_steps):
        s = k * micro_batch
        e = s + micro_batch
        xk = x_full[s:e]
        yk = y_full[s:e]
        with autocast_ctx:
            logits = model(xk)
            loss = (
                F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), yk.reshape(-1))
                / float(micro_steps)
            )
        loss.backward()
        loss_sum += float(loss.item())
        del logits, loss

    if is_full_opt_mode or is_hybrid_mode:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    aux_opt.step()
    model.clamp_alphas_(1e-4)
    return loss_sum


def run_iso_vram_arm(
    *,
    arm_id: str,
    mode: str,
    n_layers: int,
    d_model: int,
    n_heads: int,
    steps: int,
    batch_size: int = 8,
    micro_steps: int = 1,
    seq_len: int = 512,
    vocab_size: int = 256,
    lr_main: float,
    lr_aux: float = 1e-3,
    lr_emb: float | None = None,
    lr_min_ratio: float = 0.1,
    beta2: float = 0.95,
    micro_beta2_scale: bool = False,
    non_overlapping: bool = True,
    d_clip: float | None = 1.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 125,
    eval_every: int = 250,
    eval_batches: int = 64,
    eval_batch_size: int = 8,
    grad_checkpoint: bool = True,
    int8_checkpoint: bool = False,
    use_triton: bool = True,
    residual_depth_init: bool = True,
    tied_emb: bool = False,
    tied_adafactor_emb: bool = False,
    bytes_per_token: float | None = None,
    test_bytes_per_token: float | None = None,
    rne_switch_frac: float = -1.0,
    full_eval: bool = False,
    seed: int = 42,
    device: torch.device,
    train_data: np.ndarray | np.memmap,
    val_data: np.ndarray | np.memmap,
    test_data: np.ndarray | np.memmap | None = None,
) -> dict[str, Any]:
    """Train one arm cleanly with exact token-sequence parity across micro_steps and Idea A schedule."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    b_eff = batch_size * micro_steps
    block_beta2 = (
        float(beta2) ** (1.0 / float(micro_steps))
        if (micro_beta2_scale and micro_steps > 1)
        else float(beta2)
    )
    cfg = IsoVRAMGPTConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        mode=mode,
        block_beta2=block_beta2,
        d_clip=d_clip,
        weight_decay=weight_decay,
        grad_checkpoint=grad_checkpoint,
        int8_checkpoint=int8_checkpoint,
        use_triton=use_triton,
        residual_depth_init=residual_depth_init,
        tied_emb=tied_emb,
        tied_adafactor_emb=tied_adafactor_emb,
        seed=seed,
    )
    model, aux_opt = build_iso_vram_model(
        cfg, lr_main=lr_main, lr_aux=lr_aux, lr_emb=lr_emb, device=device
    )
    sampler: NonOverlappingBatchSampler | None = (
        NonOverlappingBatchSampler(train_data, b_eff, seq_len, seed=seed)
        if non_overlapping
        else None
    )

    rne_switch_step: int | None
    if rne_switch_frac < 0.0:
        rne_switch_step = None
        model.set_deterministic_quant(False)
    elif rne_switch_frac == 0.0:
        rne_switch_step = 1
        model.set_deterministic_quant(True)
    else:
        rne_switch_step = int(steps * rne_switch_frac) + 1
        model.set_deterministic_quant(False)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    init_bpc = evaluate_bpc(
        model,
        val_data,
        batch_size=eval_batch_size,
        seq_len=seq_len,
        n_batches=eval_batches,
        device=device,
    )
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "tokens": 0,
            "train_elapsed_sec": 0.0,
            "wall_elapsed_sec": 0.0,
            "val_bpc": round(init_bpc, 4),
        }
    ]
    best_bpc = init_bpc
    train_elapsed_sec = 0.0
    wall_t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if rne_switch_step is not None and step == rne_switch_step:
            model.set_deterministic_quant(True)

        is_eval = (step % eval_every == 0) or (step == steps)
        factor = cosine_lr_factor(step, steps, warmup_steps, min_ratio=lr_min_ratio)
        if sampler is not None:
            x_full, y_full = sampler.next_batch(device)
        else:
            x_full, y_full = sample_batch(train_data, b_eff, seq_len, rng, device)

        if is_eval:
            model.set_record_step_stats(True)

        t_step0 = time.perf_counter()
        loss_val = train_macro_step(
            model,
            aux_opt,
            x_full,
            y_full,
            micro_steps=micro_steps,
            lr_main_cur=lr_main * factor,
            lr_aux_cur=lr_aux * factor,
            lr_emb_cur=(lr_emb * factor if lr_emb is not None else None),
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_elapsed_sec += time.perf_counter() - t_step0

        if is_eval:
            model.set_record_step_stats(False)

        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss ({loss_val}) at step {step} for {arm_id}")

        if is_eval:
            val_bpc = evaluate_bpc(
                model,
                val_data,
                batch_size=eval_batch_size,
                seq_len=seq_len,
                n_batches=eval_batches,
                device=device,
            )
            best_bpc = min(best_bpc, val_bpc)
            wall_elapsed = time.perf_counter() - wall_t0
            dyn = model.collect_dynamics()
            history.append(
                {
                    "step": step,
                    "tokens": step * b_eff * seq_len,
                    "train_elapsed_sec": round(train_elapsed_sec, 2),
                    "wall_elapsed_sec": round(wall_elapsed, 2),
                    "train_loss": round(loss_val, 4),
                    "val_bpc": round(val_bpc, 4),
                    "dynamics": dyn,
                }
            )
            print(
                f"[{arm_id}] step {step:5d}/{steps} | loss={loss_val:.4f} | "
                f"val_bpc={val_bpc:.4f} | train_s={train_elapsed_sec:.1f}s | "
                f"flip={dyn['flip_rate']} | sat={dyn['residual_sat_frac']}",
                flush=True,
            )

    cuda_stats = collect_cuda_memory_stats(device)
    mem_info = measure_iso_vram_memory(model, aux_opt)

    final_val_bpc = history[-1]["val_bpc"]
    test_bpc: float | None = None
    full_val_bpc: float | None = None
    full_val_tokens: int | None = None
    full_test_bpc: float | None = None
    full_test_tokens: int | None = None

    if test_data is not None:
        test_bpc = round(
            evaluate_bpc(
                model,
                test_data,
                batch_size=eval_batch_size,
                seq_len=seq_len,
                n_batches=eval_batches,
                device=device,
            ),
            4,
        )

    if full_eval:
        fv, fvt = evaluate_full_split_bpc(
            model, val_data, seq_len=seq_len, batch_size=eval_batch_size, device=device
        )
        full_val_bpc = round(fv, 4)
        full_val_tokens = fvt
        if test_data is not None:
            ft, ftt = evaluate_full_split_bpc(
                model, test_data, seq_len=seq_len, batch_size=eval_batch_size, device=device
            )
            full_test_bpc = round(ft, 4)
            full_test_tokens = ftt

    result: dict[str, Any] = {
        "arm_id": arm_id,
        "mode": mode,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "ffn_dim": cfg.resolved_ffn_dim(),
        "steps": steps,
        "batch_size": batch_size,
        "micro_steps": micro_steps,
        "effective_batch_size": b_eff,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "tokens": steps * b_eff * seq_len,
        "sampler": "non_overlapping_epoch" if non_overlapping else "random_with_replacement",
        "unique_tokens_seen": sampler.unique_tokens_seen if sampler is not None else None,
        "epochs_seen": round(sampler.epochs_seen, 4) if sampler is not None else None,
        "lr_main": lr_main,
        "lr_aux": lr_aux,
        "lr_emb": lr_emb,
        "lr_min_ratio": lr_min_ratio,
        "beta2": float(beta2),
        "block_beta2": round(block_beta2, 6),
        "micro_beta2_scale": bool(micro_beta2_scale),
        "d_clip": d_clip,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "grad_checkpoint": grad_checkpoint,
        "int8_checkpoint": int8_checkpoint,
        "use_triton": use_triton,
        "residual_depth_init": residual_depth_init,
        "tied_emb": tied_emb,
        "tied_adafactor_emb": tied_adafactor_emb,
        "rne_switch_frac": rne_switch_frac,
        "rne_switch_step": rne_switch_step,
        "seed": seed,
        "final_val_bpc": final_val_bpc,
        "best_val_bpc": round(best_bpc, 4),
        "test_bpc": test_bpc,
        "full_val_bpc": full_val_bpc,
        "full_val_tokens": full_val_tokens,
        "full_test_bpc": full_test_bpc,
        "full_test_tokens": full_test_tokens,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "wall_elapsed_sec": round(time.perf_counter() - wall_t0, 2),
        "final_dynamics": history[-1].get("dynamics", {}),
        "memory": {**mem_info, **cuda_stats},
        "history": history,
    }
    if bytes_per_token is not None or vocab_size > 256:
        result["val_ppl"] = round(2.0 ** final_val_bpc, 4)
        result["best_val_ppl"] = round(2.0 ** best_bpc, 4)
        if full_val_bpc is not None:
            result["full_val_ppl"] = round(2.0 ** full_val_bpc, 4)
        if full_test_bpc is not None:
            result["full_test_ppl"] = round(2.0 ** full_test_bpc, 4)
        if bytes_per_token is not None:
            val_bpt = float(bytes_per_token)
            test_bpt = float(test_bytes_per_token) if test_bytes_per_token is not None else val_bpt
            result["bytes_per_token"] = round(val_bpt, 6)
            if test_bytes_per_token is not None:
                result["val_bytes_per_token"] = round(val_bpt, 6)
                result["test_bytes_per_token"] = round(test_bpt, 6)
            if full_val_bpc is not None:
                result["full_val_bpb"] = round(full_val_bpc / val_bpt, 4)
            if full_test_bpc is not None:
                result["full_test_bpb"] = round(full_test_bpc / test_bpt, 4)

    del model, aux_opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-arm v0.22 Iso-VRAM trainer")
    p.add_argument("--arm-id", type=str, required=True)
    p.add_argument("--mode", type=str, choices=VALID_MODES, required=True)
    p.add_argument("--n-layers", type=int, required=True)
    p.add_argument("--d-model", type=int, required=True)
    p.add_argument("--n-heads", type=int, required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-steps", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--lr-main", type=float, required=True)
    p.add_argument("--lr-aux", type=float, default=1e-3)
    p.add_argument("--lr-emb", type=float, default=None)
    p.add_argument("--lr-min-ratio", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--micro-beta2-scale", action="store_true")
    p.add_argument("--legacy-random-sampling", action="store_true")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=125)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--int8-checkpoint", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--tied-emb", action="store_true")
    p.add_argument("--tied-adafactor-emb", action="store_true")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--rne-switch-frac", type=float, default=-1.0)
    p.add_argument("--full-eval", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    bytes_per_token: float | None = None
    test_bytes_per_token: float | None = None
    if args.data_dir is not None:
        train_data, val_data, test_data, meta = load_bpe_memmap_splits(args.data_dir)
        splits = meta.get("splits", {})
        if "val" in splits and "bytes_per_token" in splits["val"]:
            bytes_per_token = float(splits["val"]["bytes_per_token"])
        if "test" in splits and "bytes_per_token" in splits["test"]:
            test_bytes_per_token = float(splits["test"]["bytes_per_token"])
    else:
        train_data, val_data, test_data = load_enwik8_splits()
    res = run_iso_vram_arm(
        arm_id=args.arm_id,
        mode=args.mode,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_steps=args.micro_steps,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        lr_main=args.lr_main,
        lr_aux=args.lr_aux,
        lr_emb=args.lr_emb,
        lr_min_ratio=args.lr_min_ratio,
        beta2=args.beta2,
        micro_beta2_scale=bool(args.micro_beta2_scale),
        non_overlapping=not bool(args.legacy_random_sampling),
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        grad_checkpoint=not args.no_grad_checkpoint,
        int8_checkpoint=bool(args.int8_checkpoint),
        use_triton=not args.no_triton,
        tied_emb=bool(args.tied_emb),
        tied_adafactor_emb=bool(args.tied_adafactor_emb),
        bytes_per_token=bytes_per_token,
        test_bytes_per_token=test_bytes_per_token,
        rne_switch_frac=args.rne_switch_frac,
        full_eval=bool(args.full_eval),
        seed=args.seed,
        device=device,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved result JSON: {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
