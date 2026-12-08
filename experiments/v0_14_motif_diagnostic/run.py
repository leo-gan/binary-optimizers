#!/usr/bin/env python3
"""Stage 1 (Path B): Permutation-invariant motif-reuse diagnostic on trained 1-bit BNNs.

Trains (or reloads) 1-bit STE baselines on MNIST and CIFAR-10, measures exact
block entropy and Hamming k-means reconstruction error vs matched random ±1
nulls, and tests zero-shot motif snapping vs noise-matched random bit flips.
"""

from __future__ import annotations

import argparse
import copy
import json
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from binary_optimizers.models.bit_layers import BitConv2d, BitLinear  # noqa: E402
from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from motifs import (  # noqa: E402
    BlockMode,
    apply_random_bit_flips,
    binarize_pm1,
    exact_motif_stats,
    extract_blocks,
    fit_binary_codebook,
    random_pm1_like,
    reconstruct_from_blocks,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_14_motif_diagnostic"
RESULTS_DIR = REPO_ROOT / "results" / "v0_14_motif_diagnostic"
DATA_DIR = REPO_ROOT / "data"


class BitMLP(nn.Module):
    """1-bit STE MNIST MLP with per-channel scaling (BitLinear + BN)."""

    def __init__(self, hidden_dim: int = 256, scale: bool = True):
        super().__init__()
        self.fc1 = BitLinear(28 * 28, hidden_dim, bias=False, scale=scale)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = BitLinear(hidden_dim, 10, bias=False, scale=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=False)
        return self.fc2(x)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def make_mnist_loaders(batch_train: int = 128, batch_test: int = 512) -> tuple[DataLoader, DataLoader]:
    import torchvision.datasets as datasets
    import torchvision.transforms as T

    tf = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=tf)
    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_train, shuffle=True, num_workers=2, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_test, shuffle=False, num_workers=2, pin_memory=pin),
    )


def make_cifar_loaders(batch_train: int = 128, batch_test: int = 512) -> tuple[DataLoader, DataLoader]:
    import torchvision.datasets as datasets
    import torchvision.transforms as T

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    tf_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_ds = datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=tf_train)
    test_ds = datasets.CIFAR10(str(DATA_DIR), train=False, download=True, transform=tf_test)
    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_train, shuffle=True, num_workers=2, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_test, shuffle=False, num_workers=2, pin_memory=pin),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.size(0))
    return correct / max(1, total)


def train_or_load(
    *,
    tag: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    seed: int,
    retrain: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"

    model = model.to(device)
    if ckpt_path.exists() and not retrain:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        acc = evaluate(model, test_loader, device)
        print(f"[{tag}] loaded checkpoint {ckpt_path.name} (test_acc={acc:.4f})", flush=True)
        return model, {"test_acc": acc, "epochs": epochs, "seconds": 0.0, "loaded": True}

    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        acc = evaluate(model, test_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            print(f"[{tag}] ep {ep:02d}/{epochs} test_acc={acc:.4f} best={best_acc:.4f}", flush=True)
    dt = time.perf_counter() - t0

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "best_acc": best_acc, "epochs": epochs}, ckpt_path)
    print(f"[{tag}] trained in {dt:.1f}s -> best_acc={best_acc:.4f}", flush=True)
    return model, {"test_acc": best_acc, "epochs": epochs, "seconds": round(dt, 2), "loaded": False}


def get_layer_weight_and_alpha(module: nn.Module) -> tuple[nn.Parameter, torch.Tensor]:
    """Return underlying weight Parameter and per-channel absmean scale alpha."""
    if isinstance(module, BitConv2d):
        w = module.conv.weight
        alpha = w.detach().abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        return w, alpha
    if isinstance(module, BitLinear):
        w = module.fc.weight
        alpha = w.detach().abs().mean(dim=(1,), keepdim=True).clamp_min(1e-8)
        return w, alpha
    raise TypeError(f"unsupported binary layer: {type(module)!r}")


def analyze_layer_blocks(
    *,
    name: str,
    w_pm1: torch.Tensor,
    mode: BlockMode,
    block_size: int = 8,
    image_hw: tuple[int, int] | None = None,
    patch_hw: tuple[int, int] = (4, 4),
    ks: tuple[int, ...] = (4, 8, 16, 32, 64, 128),
    seed: int = 0,
) -> dict[str, Any]:
    """Run exact motif stats and Hamming k-means vs random ±1 null."""
    blocks, _ = extract_blocks(
        w_pm1, mode=mode, block_size=block_size, image_hw=image_hw, patch_hw=patch_hw
    )
    w_rand = random_pm1_like(w_pm1, seed=seed + 1000)
    rand_blocks, _ = extract_blocks(
        w_rand, mode=mode, block_size=block_size, image_hw=image_hw, patch_hw=patch_hw
    )

    n_blocks, b = blocks.shape
    exact_signed = exact_motif_stats(blocks, sign_invariant=True) if b <= 16 else None
    exact_signed_rand = exact_motif_stats(rand_blocks, sign_invariant=True) if b <= 16 else None

    sweep = []
    for k in ks:
        if k > n_blocks:
            continue
        cb_t_si = fit_binary_codebook(blocks, k, sign_invariant=True, seed=seed)
        cb_r_si = fit_binary_codebook(rand_blocks, k, sign_invariant=True, seed=seed)
        cb_t_us = fit_binary_codebook(blocks, k, sign_invariant=False, seed=seed)
        cb_r_us = fit_binary_codebook(rand_blocks, k, sign_invariant=False, seed=seed)
        sweep.append(
            {
                "K": int(k),
                "sign_inv": {
                    "trained_err": round(cb_t_si.hamming_error, 5),
                    "random_err": round(cb_r_si.hamming_error, 5),
                    "delta_err": round(cb_r_si.hamming_error - cb_t_si.hamming_error, 5),
                    "eff_bpw": round(cb_t_si.effective_bpw, 4),
                    "total_bpw": round(cb_t_si.total_bpw, 4),
                    "active": cb_t_si.active_motifs,
                    "usage_ent": round(cb_t_si.usage_entropy_norm, 4),
                },
                "unsigned": {
                    "trained_err": round(cb_t_us.hamming_error, 5),
                    "random_err": round(cb_r_us.hamming_error, 5),
                    "delta_err": round(cb_r_us.hamming_error - cb_t_us.hamming_error, 5),
                    "eff_bpw": round(cb_t_us.effective_bpw, 4),
                    "total_bpw": round(cb_t_us.total_bpw, 4),
                    "active": cb_t_us.active_motifs,
                    "usage_ent": round(cb_t_us.usage_entropy_norm, 4),
                },
            }
        )

    return {
        "layer": name,
        "mode": mode,
        "tensor_shape": list(w_pm1.shape),
        "n_blocks": int(n_blocks),
        "block_size": int(b),
        "exact_sign_inv": exact_signed,
        "exact_sign_inv_random": exact_signed_rand,
        "codebook_sweep": sweep,
    }


@torch.no_grad()
def evaluate_snapping_single_layer(
    *,
    model: nn.Module,
    layer_name: str,
    layer_mod: nn.Module,
    mode: BlockMode,
    block_size: int,
    image_hw: tuple[int, int] | None,
    patch_hw: tuple[int, int],
    ks: tuple[int, ...],
    test_loader: DataLoader,
    device: torch.device,
    seed: int = 0,
    noise_trials: int = 3,
) -> list[dict[str, Any]]:
    """Zero-shot snap one layer to K motifs and compare vs noise-matched bit flips."""
    param, alpha = get_layer_weight_and_alpha(layer_mod)
    orig = param.data.clone()
    w_pm1 = binarize_pm1(orig)
    blocks, meta = extract_blocks(
        w_pm1, mode=mode, block_size=block_size, image_hw=image_hw, patch_hw=patch_hw
    )
    n_blocks = blocks.shape[0]
    rows = []
    for k in ks:
        if k > n_blocks:
            continue
        cb = fit_binary_codebook(blocks, k, sign_invariant=True, seed=seed)
        w_hat = reconstruct_from_blocks(cb.reconstruct(), meta)
        param.data.copy_(w_hat * alpha)
        snap_acc = evaluate(model, test_loader, device)

        # Noise-matched random flips at exact same Hamming error
        noise_accs = []
        for t in range(noise_trials):
            w_noisy = apply_random_bit_flips(w_pm1, cb.hamming_error, seed=seed + 500 + t)
            param.data.copy_(w_noisy * alpha)
            noise_accs.append(evaluate(model, test_loader, device))
        mean_noise = sum(noise_accs) / len(noise_accs)

        rows.append(
            {
                "layer": layer_name,
                "mode": mode,
                "block_size": int(blocks.shape[1]),
                "K": int(k),
                "eff_bpw": round(cb.effective_bpw, 4),
                "total_bpw": round(cb.total_bpw, 4),
                "hamming_err": round(cb.hamming_error, 5),
                "snap_acc": round(snap_acc, 4),
                "noise_matched_acc": round(mean_noise, 4),
                "snap_minus_noise_pp": round((snap_acc - mean_noise) * 100.0, 2),
            }
        )
    param.data.copy_(orig)
    return rows


@torch.no_grad()
def evaluate_snapping_all_layers(
    *,
    model: nn.Module,
    layer_specs: list[dict[str, Any]],
    ks: tuple[int, ...],
    test_loader: DataLoader,
    device: torch.device,
    seed: int = 0,
    noise_trials: int = 3,
) -> list[dict[str, Any]]:
    """Zero-shot snap ALL binary layers simultaneously at K motifs each."""
    saved: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, dict]] = []
    for spec in layer_specs:
        param, alpha = get_layer_weight_and_alpha(spec["module"])
        orig = param.data.clone()
        w_pm1 = binarize_pm1(orig)
        blocks, meta = extract_blocks(
            w_pm1,
            mode=spec["mode"],
            block_size=spec.get("block_size", 8),
            image_hw=spec.get("image_hw"),
            patch_hw=spec.get("patch_hw", (4, 4)),
        )
        saved.append((param, alpha, orig, w_pm1, {"blocks": blocks, "meta": meta, "name": spec["name"]}))

    rows = []
    for k in ks:
        total_weights = 0
        total_bits = 0.0
        total_err_bits = 0.0
        layer_errs = []

        for param, alpha, _, w_pm1, info in saved:
            blocks = info["blocks"]
            k_eff = min(k, blocks.shape[0])
            cb = fit_binary_codebook(blocks, k_eff, sign_invariant=True, seed=seed)
            w_hat = reconstruct_from_blocks(cb.reconstruct(), info["meta"])
            param.data.copy_(w_hat * alpha)

            n_w = int(blocks.numel())
            total_weights += n_w
            total_bits += cb.total_bpw * n_w
            total_err_bits += cb.hamming_error * n_w
            layer_errs.append(cb.hamming_error)

        snap_acc = evaluate(model, test_loader, device)

        # Noise-matched all-layer random bit flips
        noise_accs = []
        for t in range(noise_trials):
            for idx_l, (param, alpha, _, w_pm1, _) in enumerate(saved):
                w_noisy = apply_random_bit_flips(
                    w_pm1, layer_errs[idx_l], seed=seed + 900 + t * 31 + idx_l
                )
                param.data.copy_(w_noisy * alpha)
            noise_accs.append(evaluate(model, test_loader, device))
        mean_noise = sum(noise_accs) / len(noise_accs)

        rows.append(
            {
                "K": int(k),
                "weighted_total_bpw": round(total_bits / max(1, total_weights), 4),
                "weighted_hamming_err": round(total_err_bits / max(1, total_weights), 5),
                "snap_acc": round(snap_acc, 4),
                "noise_matched_acc": round(mean_noise, 4),
                "snap_minus_noise_pp": round((snap_acc - mean_noise) * 100.0, 2),
            }
        )

    for param, _, orig, _, _ in saved:
        param.data.copy_(orig)
    return rows


def render_results_md(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# v0.14 Results — Motif-Reuse Diagnostic (Path B, Stage 1)",
        "",
        f"**Device:** `{summary['device']}` (`{summary['gpu_name']}`)  ",
        f"**Seed:** `{summary['seed']}`  ",
        "**Raw JSON:** `results/v0_14_motif_diagnostic/summary.json`",
        "",
    ]

    for arm_key, arm in summary["arms"].items():
        base_acc = arm["train"]["test_acc"]
        lines.append(f"## {arm_key} (baseline 1-bit test acc = **{base_acc:.4f}**)")
        lines.append("")
        lines.append("### 1. Structural motif statistics vs random ±1 null (sign-invariant)")
        lines.append("")
        lines.append(
            "| Layer (mode, B) | N blocks | Norm H (trained) | Norm H (rand) | "
            "K=16 err (tr / rd / Δ) | K=32 err (tr / rd / Δ) | K=16 bpw |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for la in arm["layer_analysis"]:
            label = f"`{la['layer']}` ({la['mode']}, B={la['block_size']})"
            eh = la["exact_sign_inv"]["norm_entropy"] if la["exact_sign_inv"] else float("nan")
            ehr = (
                la["exact_sign_inv_random"]["norm_entropy"]
                if la["exact_sign_inv_random"]
                else float("nan")
            )
            by_k = {r["K"]: r["sign_inv"] for r in la["codebook_sweep"]}
            k16 = by_k.get(16)
            k32 = by_k.get(32)
            s16 = (
                f"{k16['trained_err']:.3f} / {k16['random_err']:.3f} / **{k16['delta_err']:+.3f}**"
                if k16
                else "—"
            )
            s32 = (
                f"{k32['trained_err']:.3f} / {k32['random_err']:.3f} / **{k32['delta_err']:+.3f}**"
                if k32
                else "—"
            )
            bpw16 = f"{k16['total_bpw']:.3f}" if k16 else "—"
            lines.append(
                f"| {label} | {la['n_blocks']:,} | {eh:.4f} | {ehr:.4f} | {s16} | {s32} | {bpw16} |"
            )

        lines.append("")
        lines.append("### 2. Zero-shot motif snapping (all layers simultaneously) vs noise-matched bit flips")
        lines.append("")
        lines.append("| K | Weighted bpw | Weighted Hamming err | Snapped acc | Retained % | Noise-matched acc | Snap − Noise (pp) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in arm["all_layer_snap"]:
            ret = 100.0 * r["snap_acc"] / max(1e-9, base_acc)
            lines.append(
                f"| {r['K']} | {r['weighted_total_bpw']:.3f} | {r['weighted_hamming_err']:.4f} | "
                f"**{r['snap_acc']:.4f}** | {ret:.1f}% | {r['noise_matched_acc']:.4f} | "
                f"{r['snap_minus_noise_pp']:+.2f} |"
            )

        lines.append("")
        lines.append("### 3. Per-layer zero-shot snapping highlights (K=16 and K=32)")
        lines.append("")
        lines.append("| Layer (mode, B) | K | Total bpw | Hamming err | Snapped acc | Noise-matched acc | Snap − Noise (pp) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in arm["single_layer_snap"]:
            if r["K"] not in (16, 32):
                continue
            lines.append(
                f"| `{r['layer']}` ({r['mode']}, B={r['block_size']}) | {r['K']} | "
                f"{r['total_bpw']:.3f} | {r['hamming_err']:.4f} | {r['snap_acc']:.4f} | "
                f"{r['noise_matched_acc']:.4f} | {r['snap_minus_noise_pp']:+.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.14 Motif-Reuse Diagnostic")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--arms", default="both", choices=["both", "mnist", "cifar"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mnist-epochs", type=int, default=15)
    parser.add_argument("--cifar-epochs", type=int, default=40)
    parser.add_argument("--quick", action="store_true", help="Fast 2-epoch smoke run")
    parser.add_argument("--retrain", action="store_true", help="Ignore cached checkpoints")
    args = parser.parse_args()

    device = pick_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Running v0.14 motif diagnostic on device={device} ({gpu_name})", flush=True)

    mnist_ep = 2 if args.quick else args.mnist_epochs
    cifar_ep = 2 if args.quick else args.cifar_epochs
    ks_all = (16, 32) if args.quick else (8, 16, 32, 64)
    ks_single = (16, 32) if args.quick else (4, 8, 16, 32, 64, 128)
    noise_trials = 1 if args.quick else 3

    summary: dict[str, Any] = {
        "experiment": "v0_14_motif_diagnostic",
        "device": str(device),
        "gpu_name": gpu_name,
        "seed": args.seed,
        "quick": bool(args.quick),
        "arms": {},
    }

    # --- Arm 1: MNIST 1-bit MLP ---
    if args.arms in ("both", "mnist"):
        m_train, m_test = make_mnist_loaders()
        mnist_model, m_info = train_or_load(
            tag="mnist_bit_mlp",
            model=BitMLP(hidden_dim=256, scale=True),
            train_loader=m_train,
            test_loader=m_test,
            device=device,
            epochs=mnist_ep,
            lr=3e-3,
            seed=args.seed,
            retrain=args.retrain,
        )
        m_layers = [
            {"name": "fc1_row8", "module": mnist_model.fc1, "mode": "row_chunks", "block_size": 8},
            {"name": "fc1_row16", "module": mnist_model.fc1, "mode": "row_chunks", "block_size": 16},
            {
                "name": "fc1_patch4x4",
                "module": mnist_model.fc1,
                "mode": "patch2d",
                "image_hw": (28, 28),
                "patch_hw": (4, 4),
            },
            {"name": "fc2_row8", "module": mnist_model.fc2, "mode": "row_chunks", "block_size": 8},
            {"name": "fc2_row16", "module": mnist_model.fc2, "mode": "row_chunks", "block_size": 16},
        ]
        m_analysis = []
        m_single_snap = []
        for spec in m_layers:
            p, _ = get_layer_weight_and_alpha(spec["module"])
            w_pm1 = binarize_pm1(p.data)
            m_analysis.append(
                analyze_layer_blocks(
                    name=spec["name"],
                    w_pm1=w_pm1,
                    mode=spec["mode"],
                    block_size=spec.get("block_size", 8),
                    image_hw=spec.get("image_hw"),
                    patch_hw=spec.get("patch_hw", (4, 4)),
                    ks=ks_single,
                    seed=args.seed,
                )
            )
            m_single_snap.extend(
                evaluate_snapping_single_layer(
                    model=mnist_model,
                    layer_name=spec["name"],
                    layer_mod=spec["module"],
                    mode=spec["mode"],
                    block_size=spec.get("block_size", 8),
                    image_hw=spec.get("image_hw"),
                    patch_hw=spec.get("patch_hw", (4, 4)),
                    ks=ks_single,
                    test_loader=m_test,
                    device=device,
                    seed=args.seed,
                    noise_trials=noise_trials,
                )
            )
        m_all_snap = evaluate_snapping_all_layers(
            model=mnist_model,
            layer_specs=[
                {
                    "name": "fc1",
                    "module": mnist_model.fc1,
                    "mode": "patch2d",
                    "image_hw": (28, 28),
                    "patch_hw": (4, 4),
                },
                {"name": "fc2", "module": mnist_model.fc2, "mode": "row_chunks", "block_size": 16},
            ],
            ks=ks_all,
            test_loader=m_test,
            device=device,
            seed=args.seed,
            noise_trials=noise_trials,
        )
        summary["arms"]["mnist_mlp"] = {
            "train": m_info,
            "layer_analysis": m_analysis,
            "single_layer_snap": m_single_snap,
            "all_layer_snap": m_all_snap,
        }
        print("[mnist_mlp] diagnostic complete", flush=True)

    # --- Arm 2: CIFAR-10 1-bit SmallBitConvNet ---
    if args.arms in ("both", "cifar"):
        c_train, c_test = make_cifar_loaders()
        cifar_model, c_info = train_or_load(
            tag="cifar_bit_conv",
            model=SmallBitConvNet(binary=True, scale=True),
            train_loader=c_train,
            test_loader=c_test,
            device=device,
            epochs=cifar_ep,
            lr=2e-3,
            seed=args.seed,
            retrain=args.retrain,
        )
        c_layers = [
            {"name": "conv1", "module": cifar_model.conv1, "mode": "conv_kernel"},
            {"name": "conv2", "module": cifar_model.conv2, "mode": "conv_kernel"},
            {"name": "fc1_row8", "module": cifar_model.fc1, "mode": "row_chunks", "block_size": 8},
            {"name": "fc1_row16", "module": cifar_model.fc1, "mode": "row_chunks", "block_size": 16},
            {"name": "fc2_row8", "module": cifar_model.fc2, "mode": "row_chunks", "block_size": 8},
        ]
        c_analysis = []
        c_single_snap = []
        for spec in c_layers:
            p, _ = get_layer_weight_and_alpha(spec["module"])
            w_pm1 = binarize_pm1(p.data)
            c_analysis.append(
                analyze_layer_blocks(
                    name=spec["name"],
                    w_pm1=w_pm1,
                    mode=spec["mode"],
                    block_size=spec.get("block_size", 8),
                    image_hw=None,
                    patch_hw=(4, 4),
                    ks=ks_single,
                    seed=args.seed,
                )
            )
            c_single_snap.extend(
                evaluate_snapping_single_layer(
                    model=cifar_model,
                    layer_name=spec["name"],
                    layer_mod=spec["module"],
                    mode=spec["mode"],
                    block_size=spec.get("block_size", 8),
                    image_hw=None,
                    patch_hw=(4, 4),
                    ks=ks_single,
                    test_loader=c_test,
                    device=device,
                    seed=args.seed,
                    noise_trials=noise_trials,
                )
            )
        c_all_snap = evaluate_snapping_all_layers(
            model=cifar_model,
            layer_specs=[
                {"name": "conv1", "module": cifar_model.conv1, "mode": "conv_kernel"},
                {"name": "conv2", "module": cifar_model.conv2, "mode": "conv_kernel"},
                {"name": "fc1", "module": cifar_model.fc1, "mode": "row_chunks", "block_size": 16},
                {"name": "fc2", "module": cifar_model.fc2, "mode": "row_chunks", "block_size": 8},
            ],
            ks=ks_all,
            test_loader=c_test,
            device=device,
            seed=args.seed,
            noise_trials=noise_trials,
        )
        summary["arms"]["cifar_conv"] = {
            "train": c_info,
            "layer_analysis": c_analysis,
            "single_layer_snap": c_single_snap,
            "all_layer_snap": c_all_snap,
        }
        print("[cifar_conv] diagnostic complete", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_name = "summary.json" if args.arms == "both" else f"summary_{args.arms}.json"
    out_json = RESULTS_DIR / out_name
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_results_md(summary)
    if not args.quick and args.arms == "both":
        (EXP_DIR / "RESULTS.md").write_text(md + "\n")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
