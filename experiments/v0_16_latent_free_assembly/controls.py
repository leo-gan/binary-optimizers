#!/usr/bin/env python3
"""Rigorous controls for v0.16 (Path B, Stage 3A follow-up).

Tests four critical questions:
  1. FP32 ceiling: SmallBitConvNet(binary=False) + Adam (24.91 MB persistent)
     on the exact same 40-epoch CIFAR-10 recipe — does our 11.22 MB latent-free
     Motif-ED (82.43%) beat full precision?
  2. Scalar 1-bit Error Diffusion (no motifs, 1.125 B/conn, 1.00 bpw): exact
     same RMS-normalized Error Diffusion as Motif-ED, isolating what motifs
     uniquely buy vs. scalar Error Diffusion alone (at both iso-shape and wide).
  3. int4 rescue: hysteresis + SR->RTN late-stage cooling on 0.57 B/conn int4.
  4. Multi-seed confirmation (seeds {42, 0, 1}) on headline arms.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
for p in (REPO_ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from latent_free import (  # noqa: E402
    LatentFreeAssemblyConvNet,
    MotifEDOptimizer,
    StochasticQuantBuffer,
    _sign_pm1,
    measure_persistent_training_bytes,
)
from experiments.v0_16_latent_free_assembly.train import (  # noqa: E402
    evaluate,
    make_cifar_loaders,
    pick_device,
    set_seed,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_16_controls"
V16_CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_16_latent_free_assembly"
V15_CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_15_assembly_layer"
RESULTS_DIR = REPO_ROOT / "results" / "v0_16_latent_free_assembly"


def pack_pm1_bits(w_pm1: torch.Tensor) -> torch.Tensor:
    """Pack ±1 tensor into uint8 (8 weights per byte = 0.125 B/conn)."""
    flat = (w_pm1.reshape(-1) > 0).to(dtype=torch.uint8)
    pad = (8 - (flat.numel() % 8)) % 8
    if pad:
        flat = F.pad(flat, (0, pad), value=0)
    groups = flat.reshape(-1, 8)
    shifts = torch.arange(8, device=flat.device, dtype=torch.uint8)
    return (groups << shifts).sum(dim=1).to(dtype=torch.uint8)


def unpack_pm1_bits(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 bit-array back to float32 {-1.0, +1.0} of given shape."""
    numel = math.prod(shape)
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(1) >> shifts) & 1).reshape(-1)[:numel]
    return (bits.to(dtype=torch.float32) * 2.0) - 1.0 if numel else torch.empty(shape, device=packed.device)


class _ScalarEDBase(nn.Module):
    """Unconstrained 1-bit weight layer trained with scalar Error Diffusion (no motifs)."""

    w_shape: tuple[int, ...]
    packed_bits: torch.Tensor
    residual: StochasticQuantBuffer
    alpha: nn.Parameter

    def _init_scalar_state(
        self,
        *,
        w_shape: tuple[int, ...],
        alpha_shape: tuple[int, ...],
        init_alpha: float,
        residual_bits: int,
        e_max: float,
        seed: int,
    ) -> None:
        self.w_shape = tuple(int(d) for d in w_shape)
        self.alpha = nn.Parameter(torch.full(alpha_shape, float(init_alpha), dtype=torch.float32))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        init_w = (torch.randint(0, 2, self.w_shape, generator=gen, dtype=torch.float32) * 2.0) - 1.0
        self.register_buffer("packed_bits", pack_pm1_bits(init_w))
        self.residual = StochasticQuantBuffer(self.w_shape, bits=residual_bits, e_max=e_max)
        self._w_leaf: torch.Tensor | None = None
        self._last_flip_frac: float = 0.0

    def reconstruct_unit(self) -> torch.Tensor:
        return unpack_pm1_bits(self.packed_bits, self.w_shape).reshape(self.w_shape)

    def num_connections(self) -> int:
        return math.prod(self.w_shape)


class ScalarEDConv2d(_ScalarEDBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        self.stride = int(stride)
        self.padding = int(padding)
        fan_in = in_channels * kernel_size * kernel_size
        init_alpha = math.sqrt(2.0 / fan_in) * math.sqrt(2.0 / math.pi)
        self._init_scalar_state(
            w_shape=(out_channels, in_channels, kernel_size, kernel_size),
            alpha_shape=(out_channels, 1, 1, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit()
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        return F.conv2d(x, w_leaf * self.alpha.abs(), bias=None, stride=self.stride, padding=self.padding)


class ScalarEDLinear(_ScalarEDBase):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        init_alpha = math.sqrt(2.0 / in_features) * math.sqrt(2.0 / math.pi)
        self._init_scalar_state(
            w_shape=(out_features, in_features),
            alpha_shape=(out_features, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit()
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        return F.linear(x, w_leaf * self.alpha.abs(), bias=None)


class ScalarEDConvNet(nn.Module):
    """Unconstrained 1-bit twin of LatentFreeAssemblyConvNet (no motif library)."""

    def __init__(
        self,
        *,
        c1: int = 64,
        c2: int = 128,
        fc_hidden: int = 256,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        self.conv1 = ScalarEDConv2d(3, c1, 3, padding=1, residual_bits=residual_bits, e_max=e_max, seed=seed + 1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = ScalarEDConv2d(c1, c2, 3, padding=1, residual_bits=residual_bits, e_max=e_max, seed=seed + 2)
        self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = ScalarEDLinear(c2 * 8 * 8, fc_hidden, residual_bits=residual_bits, e_max=e_max, seed=seed + 3)
        self.bn3 = nn.BatchNorm1d(fc_hidden)
        self.fc2 = ScalarEDLinear(fc_hidden, 10, residual_bits=residual_bits, e_max=e_max, seed=seed + 4)

    def ed_layers(self) -> list[tuple[str, _ScalarEDBase]]:
        return [("conv1", self.conv1), ("conv2", self.conv2), ("fc1", self.fc1), ("fc2", self.fc2)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x)), inplace=False), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x)), inplace=False), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn3(self.fc1(x)), inplace=False)
        return self.fc2(x)


class ScalarEDOptimizer:
    """Identical RMS-normalized Error Diffusion as Motif-ED, but scalar ±1 (no motifs)."""

    def __init__(self, model: ScalarEDConvNet, *, lr_ed: float = 0.08, lr_aux: float = 2e-3):
        self.model = model
        self.lr_ed = float(lr_ed)
        self.aux_opt = torch.optim.Adam(model.parameters(), lr=lr_aux)

    def zero_grad(self) -> None:
        self.aux_opt.zero_grad(set_to_none=True)
        for _, layer in self.model.ed_layers():
            layer._w_leaf = None

    def set_lr_scale(self, factor: float, *, base_lr_ed: float, base_lr_aux: float) -> None:
        self.lr_ed = base_lr_ed * factor
        self.aux_opt.param_groups[0]["lr"] = base_lr_aux * factor

    @torch.no_grad()
    def step(self, *, deterministic_quant: bool = False) -> float:
        total_flips = 0
        total_w = 0
        for _, layer in self.model.ed_layers():
            leaf = layer._w_leaf
            if leaf is None or leaf.grad is None:
                continue
            g = leaf.grad
            reduce_dims = tuple(range(1, g.ndim))
            rms = g.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt().clamp_min(1e-8)
            g_hat = g / rms

            w_old = layer.reconstruct_unit()
            e_old = layer.residual.dequantize()
            u = w_old + e_old - self.lr_ed * g_hat
            w_new = _sign_pm1(u)
            e_new = u - w_new

            flips = int((w_new != w_old).sum().item())
            layer.packed_bits.copy_(pack_pm1_bits(w_new))
            layer.residual.quantize_write_(e_new, deterministic=deterministic_quant)
            layer._last_flip_frac = flips / max(1, layer.num_connections())
            layer._w_leaf = None

            total_flips += flips
            total_w += layer.num_connections()

        self.aux_opt.step()
        for _, layer in self.model.ed_layers():
            layer.alpha.data.clamp_min_(1e-4)
        return total_flips / max(1, total_w)


def measure_scalar_ed_bytes(model: ScalarEDConvNet, opt: ScalarEDOptimizer) -> dict[str, Any]:
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    opt_bytes = sum(
        v.numel() * v.element_size()
        for st in opt.aux_opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    total_bytes = param_bytes + buffer_bytes + opt_bytes
    n_conn = sum(layer.num_connections() for _, layer in model.ed_layers())
    return {
        "n_connections": int(n_conn),
        "persistent_bytes": int(total_bytes),
        "persistent_mb": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_conn": round(total_bytes / max(1, n_conn), 4),
    }


def run_standard_conv(
    *,
    tag: str,
    binary: bool,
    epochs: int,
    lr: float,
    seed: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reuse: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = SmallBitConvNet(binary=binary, scale=binary).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Check both controls dir and v0_15 dir for bit_1bpw
    ckpt = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"
    alt_ckpt = V15_CKPT_DIR / f"bit_1bpw_e{epochs}_s{seed}.pt" if binary else None
    found = ckpt if ckpt.exists() else (alt_ckpt if (alt_ckpt and alt_ckpt.exists()) else None)

    if reuse and found is not None:
        payload = torch.load(found, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        best_acc = evaluate(model, test_loader, device)
        probe_m = copy.deepcopy(model).to(device)
        probe_opt = torch.optim.Adam(probe_m.parameters(), lr=lr)
        x, y = next(iter(train_loader))
        probe_opt.zero_grad(set_to_none=True)
        F.cross_entropy(probe_m(x.to(device)), y.to(device)).backward()
        probe_opt.step()
        mem = measure_persistent_training_bytes(probe_m, [probe_opt])
        print(f"[{tag} s={seed}] REUSED {found.name} -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
        return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": 0.0}

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ls, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            ls += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        acc = evaluate(model, test_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep in (1, epochs) or ep % max(1, epochs // 4) == 0:
            print(f"[{tag} s={seed}] ep {ep:02d}/{epochs} loss={ls/n:.3f} test={acc:.4f} best={best_acc:.4f}", flush=True)
    dt = time.perf_counter() - t0
    mem = measure_persistent_training_bytes(model, [opt])
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_acc": best_acc}, ckpt)
    print(f"[{tag} s={seed}] DONE {dt:.1f}s -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
    return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": round(dt, 2)}


def run_scalar_ed(
    *,
    tag: str,
    c1: int,
    c2: int,
    fc_hidden: int,
    residual_bits: int,
    e_max: float,
    lr_ed: float,
    epochs: int,
    seed: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reuse: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = ScalarEDConvNet(
        c1=c1, c2=c2, fc_hidden=fc_hidden, residual_bits=residual_bits, e_max=e_max, seed=seed
    ).to(device)
    opt = ScalarEDOptimizer(model, lr_ed=lr_ed, lr_aux=2e-3)
    ckpt = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"

    if reuse and ckpt.exists():
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        best_acc = evaluate(model, test_loader, device)
        probe_m = copy.deepcopy(model).to(device)
        probe_opt = ScalarEDOptimizer(probe_m, lr_ed=lr_ed, lr_aux=2e-3)
        x, y = next(iter(train_loader))
        probe_opt.zero_grad()
        F.cross_entropy(probe_m(x.to(device)), y.to(device)).backward()
        probe_opt.step()
        mem = measure_scalar_ed_bytes(probe_m, probe_opt)
        print(f"[{tag} s={seed}] REUSED {ckpt.name} -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
        return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": 0.0}

    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        factor = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs)))
        opt.set_lr_scale(factor, base_lr_ed=lr_ed, base_lr_aux=2e-3)
        model.train()
        ls, n, fl, steps = 0.0, 0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            fl += opt.step()
            ls += loss.item() * y.size(0)
            n += y.size(0)
            steps += 1
        acc = evaluate(model, test_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep in (1, epochs) or ep % max(1, epochs // 4) == 0:
            print(
                f"[{tag} s={seed}] ep {ep:02d}/{epochs} loss={ls/n:.3f} test={acc:.4f} "
                f"best={best_acc:.4f} flip={fl/steps:.4f}",
                flush=True,
            )
    dt = time.perf_counter() - t0
    mem = measure_scalar_ed_bytes(model, opt)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_acc": best_acc}, ckpt)
    print(f"[{tag} s={seed}] DONE {dt:.1f}s -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
    return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": round(dt, 2)}


def run_motif_ed(
    *,
    tag: str,
    c1: int,
    c2: int,
    fc_hidden: int,
    k: int,
    residual_bits: int,
    e_max: float,
    lr_ed: float,
    swap_threshold: float,
    cool_frac: float,
    epochs: int,
    seed: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reuse: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = LatentFreeAssemblyConvNet(
        c1=c1, c2=c2, fc_hidden=fc_hidden, k_conv=k, k_fc1=k, k_fc2=k,
        residual_bits=residual_bits, e_max=e_max, seed=seed,
    ).to(device)
    opt = MotifEDOptimizer(model, lr_ed=lr_ed, lr_aux=2e-3, lr_motif=1e-3, swap_threshold=swap_threshold)

    ckpt = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"
    alt_ckpt = V16_CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"
    found = ckpt if ckpt.exists() else (alt_ckpt if alt_ckpt.exists() else None)
    if reuse and found is not None:
        payload = torch.load(found, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        best_acc = evaluate(model, test_loader, device)
        probe_m = copy.deepcopy(model).to(device)
        probe_opt = MotifEDOptimizer(probe_m, lr_ed=lr_ed, lr_aux=2e-3, lr_motif=1e-3)
        x, y = next(iter(train_loader))
        probe_opt.zero_grad()
        F.cross_entropy(probe_m(x.to(device)), y.to(device)).backward()
        probe_opt.step()
        mem = measure_persistent_training_bytes(probe_m, [probe_opt.aux_opt])
        print(f"[{tag} s={seed}] REUSED {found.name} -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
        return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": 0.0}

    freeze_ep = max(2, int(round(epochs * 0.25)) + 1)
    cool_ep = int(round(epochs * (1.0 - cool_frac))) + 1 if cool_frac > 0 else epochs + 1
    motifs_frozen = False
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if not motifs_frozen and ep >= freeze_ep:
            model.freeze_motifs_()
            motifs_frozen = True
        factor = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs)))
        opt.set_lr_scale(factor, base_lr_ed=lr_ed, base_lr_aux=2e-3, base_lr_motif=1e-3)
        det_q = ep >= cool_ep
        model.train()
        ls, n, sw, steps = 0.0, 0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            sw += opt.step(deterministic_quant=det_q)
            ls += loss.item() * y.size(0)
            n += y.size(0)
            steps += 1
        if not motifs_frozen and ep < epochs:
            model.reseed_dead_motifs_()
        acc = evaluate(model, test_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep in (1, epochs) or ep % max(1, epochs // 4) == 0:
            print(
                f"[{tag} s={seed}] ep {ep:02d}/{epochs} loss={ls/n:.3f} test={acc:.4f} "
                f"best={best_acc:.4f} swap={sw/steps:.4f} det={int(det_q)}",
                flush=True,
            )
    dt = time.perf_counter() - t0
    mem = measure_persistent_training_bytes(model, [opt.aux_opt])
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_acc": best_acc}, ckpt)
    print(f"[{tag} s={seed}] DONE {dt:.1f}s -> best_acc={best_acc:.4f} ({mem['persistent_mb']:.2f} MB)", flush=True)
    return {"tag": tag, "seed": seed, "best_test_acc": round(best_acc, 4), "memory": mem, "seconds": round(dt, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.16 rigorous controls & multi-seed validation")
    parser.add_argument("--phase", default="controls", choices=["controls", "multiseed", "all"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.device)
    train_loader, test_loader = make_cifar_loaders()
    reuse = not args.retrain
    results: dict[str, Any] = {"phase": args.phase, "epochs": args.epochs, "controls_s42": [], "multiseed": {}}

    if args.phase in ("controls", "all"):
        print("\n=== Phase A: Seed-42 Rigorous Controls ===", flush=True)
        # 1. FP32 ceiling (SmallBitConvNet(binary=False))
        results["controls_s42"].append(
            run_standard_conv(
                tag="fp32_adam", binary=False, epochs=args.epochs, lr=1e-3, seed=42,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            )
        )
        # 2. 1-bit STE + Adam baseline (reused)
        results["controls_s42"].append(
            run_standard_conv(
                tag="bit_1bpw", binary=True, epochs=args.epochs, lr=2e-3, seed=42,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            )
        )
        # 3. Unconstrained 1-bit Scalar Error Diffusion (int8, NO motifs) — iso-shape & iso-width
        results["controls_s42"].append(
            run_scalar_ed(
                tag="scalar_ed_iso_shape_int8", c1=64, c2=128, fc_hidden=256,
                residual_bits=8, e_max=2.0, lr_ed=0.08, epochs=args.epochs, seed=42,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            )
        )
        results["controls_s42"].append(
            run_scalar_ed(
                tag="scalar_ed_wide_int8", c1=104, c2=200, fc_hidden=408,
                residual_bits=8, e_max=2.0, lr_ed=0.08, epochs=args.epochs, seed=42,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            )
        )
        # 4. Motif-ED int8 reused references
        results["controls_s42"].append(
            run_motif_ed(
                tag="lf_iso_bits_K32_int8", c1=104, c2=200, fc_hidden=408, k=32,
                residual_bits=8, e_max=2.0, lr_ed=0.08, swap_threshold=0.0, cool_frac=0.0,
                epochs=args.epochs, seed=42, train_loader=train_loader, test_loader=test_loader,
                device=device, reuse=reuse,
            )
        )
        results["controls_s42"].append(
            run_motif_ed(
                tag="lf_timr_wide_K32_int8", c1=144, c2=288, fc_hidden=576, k=32,
                residual_bits=8, e_max=2.0, lr_ed=0.08, swap_threshold=0.0, cool_frac=0.0,
                epochs=args.epochs, seed=42, train_loader=train_loader, test_loader=test_loader,
                device=device, reuse=reuse,
            )
        )
        # 5. int4 rescue: hysteresis (0.4) + SR->RTN late cooling (last 25% of epochs)
        results["controls_s42"].append(
            run_motif_ed(
                tag="lf_iso_bits_K32_int4_cool", c1=104, c2=200, fc_hidden=408, k=32,
                residual_bits=4, e_max=1.4, lr_ed=0.08, swap_threshold=0.4, cool_frac=0.25,
                epochs=args.epochs, seed=42, train_loader=train_loader, test_loader=test_loader,
                device=device, reuse=reuse,
            )
        )

    if args.phase in ("multiseed", "all"):
        print("\n=== Phase B: 3-Seed Confirmation (seeds 42, 0, 1) ===", flush=True)
        seeds = (42, 0, 1)
        arms = {
            "fp32_adam": lambda s: run_standard_conv(
                tag="fp32_adam", binary=False, epochs=args.epochs, lr=1e-3, seed=s,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            ),
            "bit_1bpw": lambda s: run_standard_conv(
                tag="bit_1bpw", binary=True, epochs=args.epochs, lr=2e-3, seed=s,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            ),
            "scalar_ed_wide_int8": lambda s: run_scalar_ed(
                tag="scalar_ed_wide_int8", c1=104, c2=200, fc_hidden=408,
                residual_bits=8, e_max=2.0, lr_ed=0.08, epochs=args.epochs, seed=s,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            ),
            "lf_iso_bits_K32_int8": lambda s: run_motif_ed(
                tag="lf_iso_bits_K32_int8", c1=104, c2=200, fc_hidden=408, k=32,
                residual_bits=8, e_max=2.0, lr_ed=0.08, swap_threshold=0.0, cool_frac=0.0,
                epochs=args.epochs, seed=s, train_loader=train_loader, test_loader=test_loader,
                device=device, reuse=reuse,
            ),
        }
        for name, fn in arms.items():
            per_seed = [fn(s) for s in seeds]
            accs = [r["best_test_acc"] for r in per_seed]
            results["multiseed"][name] = {
                "seeds": per_seed,
                "mean": round(statistics.mean(accs), 4),
                "std": round(statistics.pstdev(accs), 4),
            }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"controls_{args.phase}.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out}", flush=True)
    if results["controls_s42"]:
        print("\n| Arm (seed 42) | Connections | Persistent MB | B/conn | Best acc |")
        print("|---|---:|---:|---:|---:|")
        for r in results["controls_s42"]:
            m = r["memory"]
            print(
                f"| `{r['tag']}` | {m['n_connections']:,} | {m['persistent_mb']:.2f} | "
                f"{m['bytes_per_conn']:.3f} | **{r['best_test_acc']:.4f}** |"
            )
    if results["multiseed"]:
        print("\n| Arm (3 seeds: 42, 0, 1) | Per-seed acc | Mean ± std |")
        print("|---|---|---:|")
        for name, d in results["multiseed"].items():
            s_str = ", ".join(f"{r['best_test_acc']:.4f}" for r in d["seeds"])
            print(f"| `{name}` | {s_str} | **{d['mean']:.4f} ± {d['std']:.4f}** |")


if __name__ == "__main__":
    main()
