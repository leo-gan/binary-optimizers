#!/usr/bin/env python3
"""Stage 2 (Path B): From-scratch Assembly-by-Construction ConvNet on CIFAR-10.

Benchmarks SmallAssemblyConvNet (strict sub-1-bit binary motif libraries) against
unconstrained 1-bit SmallBitConvNet on both:
  1. Iso-shape (K in {8, 16, 32} at ~0.26-0.39 bpw vs 1.00 bpw)
  2. Iso-total-bits (wider assembly models with ~2.4x-2.9x more connections in
     <= the exact same total stored bits including libraries, scales, and BN).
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

from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from layers import (  # noqa: E402
    SmallAssemblyConvNet,
    model_bit_breakdown,
    solve_iso_bit_widths,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_15_assembly_layer"
RESULTS_DIR = REPO_ROOT / "results" / "v0_15_assembly_layer"
DATA_DIR = REPO_ROOT / "data"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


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
        DataLoader(
            train_ds,
            batch_size=batch_train,
            shuffle=True,
            num_workers=4,
            pin_memory=pin,
            persistent_workers=True,
        ),
        DataLoader(
            test_ds,
            batch_size=batch_test,
            shuffle=False,
            num_workers=2,
            pin_memory=pin,
            persistent_workers=True,
        ),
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


def train_cell(
    *,
    tag: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    motif_lr: float,
    motif_freeze_ep: int,
    seed: int,
    save_ckpt: bool = True,
    reuse_ckpt: bool = False,
) -> dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    is_assembly = isinstance(model, SmallAssemblyConvNet)

    ckpt_path = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"
    if reuse_ckpt and ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        best_check = evaluate(model, test_loader, device)
        motif_stats = {}
        if is_assembly:
            model.assert_assembly_invariants()
            motif_stats = {name: layer.motif_stats() for name, layer in model.assembly_layers()}
        bits = model_bit_breakdown(model)
        print(
            f"[{tag}] REUSED {ckpt_path.name} | best_acc={best_check:.4f} | "
            f"weights={bits['n_weights']:,} | total_bits={bits['total_bits']:,}",
            flush=True,
        )
        return {
            "tag": tag,
            "best_test_acc": round(best_check, 4),
            "final_test_acc": round(best_check, 4),
            "final_train_loss": float(payload.get("final_train_loss", 0.0)),
            "seconds": float(payload.get("seconds", 0.0)),
            "peak_vram_mb": float(payload.get("peak_vram_mb", 0.0)),
            "total_reseeded": 0,
            "bits": bits,
            "motif_stats": motif_stats,
        }

    if is_assembly:
        motif_params = [layer.motif_logits for _, layer in model.assembly_layers()]
        motif_ids = {id(p) for p in motif_params}
        other_params = [p for p in model.parameters() if id(p) not in motif_ids]
        opt = torch.optim.Adam(
            [
                {"params": other_params, "lr": lr},
                {"params": motif_params, "lr": motif_lr},
            ]
        )
    else:
        motif_params = []
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_acc = 0.0
    final_acc = 0.0
    final_train_loss = 0.0
    best_state = copy.deepcopy(model.state_dict())
    total_reseeded = 0
    motifs_frozen = False

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if is_assembly and not motifs_frozen and motif_freeze_ep > 0 and ep >= motif_freeze_ep:
            for p in motif_params:
                p.requires_grad_(False)
            motifs_frozen = True
            print(f"[{tag}] ep {ep:02d}/{epochs}: froze motif library D (Phase 2: network assembly)", flush=True)

        model.train()
        loss_sum = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            if is_assembly and not motifs_frozen and motif_lr > 0:
                model.post_step_()
            loss_sum += float(loss.item()) * int(y.size(0))
            n_seen += int(y.size(0))

        sched.step()
        if is_assembly and not motifs_frozen and ep < epochs:
            reseeded = model.reseed_dead_motifs_()
            total_reseeded += sum(reseeded.values())

        final_train_loss = loss_sum / max(1, n_seen)
        final_acc = evaluate(model, test_loader, device)
        if final_acc >= best_acc:
            best_acc = final_acc
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            print(
                f"[{tag}] ep {ep:02d}/{epochs} train_loss={final_train_loss:.3f} "
                f"test_acc={final_acc:.4f} best={best_acc:.4f}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    model.load_state_dict(best_state)
    # Run one eval pass on best_state so motif_stats reflect best checkpoint
    best_check = evaluate(model, test_loader, device)
    motif_stats = {}
    if is_assembly:
        model.assert_assembly_invariants()
        motif_stats = {name: layer.motif_stats() for name, layer in model.assembly_layers()}

    if save_ckpt:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "best_acc": best_check,
                "final_train_loss": final_train_loss,
                "seconds": round(dt, 2),
                "peak_vram_mb": peak_vram_mb,
                "epochs": epochs,
                "seed": seed,
            },
            ckpt_path,
        )

    bits = model_bit_breakdown(model)
    print(
        f"[{tag}] DONE in {dt:.1f}s | best_acc={best_check:.4f} | "
        f"weights={bits['n_weights']:,} | weight_bpw={bits['weight_bpw']:.3f} | "
        f"total_bits={bits['total_bits']:,} | peak_vram={peak_vram_mb:.1f} MB",
        flush=True,
    )
    return {
        "tag": tag,
        "best_test_acc": round(best_check, 4),
        "final_test_acc": round(final_acc, 4),
        "final_train_loss": round(final_train_loss, 4),
        "seconds": round(dt, 2),
        "peak_vram_mb": peak_vram_mb,
        "total_reseeded": total_reseeded,
        "bits": bits,
        "motif_stats": motif_stats,
    }


def render_results_md(summary: dict[str, Any]) -> str:
    rows = summary["runs"]
    base = next(r for r in rows if r["tag"] == "bit_1bpw")
    base_acc = base["best_test_acc"]
    base_bits = base["bits"]["total_bits"]

    lines = [
        "# v0.15 Results — Assembly-by-Construction From Scratch (Path B, Stage 2)",
        "",
        f"**Dataset:** CIFAR-10 (`SmallBitConvNet` vs `SmallAssemblyConvNet`, {summary['epochs']} epochs, seed {summary['seed']})  ",
        f"**Device:** `{summary['device']}` (`{summary['gpu_name']}`)  ",
        "**Raw JSON:** `results/v0_15_assembly_layer/summary.json`",
        "",
        "## 1. Main Scoreboard (Iso-Shape & Iso-Total-Bits)",
        "",
        "| Arm | Regime | Channels (`c1,c2,fc`) | Connections | Weight bpw | Total bits (vs 1-bit) | Best test acc | Δ vs 1-bit (pp) | Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b = r["bits"]
        bit_ratio = b["total_bits"] / max(1, base_bits)
        delta_pp = (r["best_test_acc"] - base_acc) * 100.0
        delta_str = "—" if r["tag"] == "bit_1bpw" else f"**{delta_pp:+.2f}**"
        lines.append(
            f"| `{r['tag']}` | {r['regime']} | `{r['shape']}` | {b['n_weights']:,} | "
            f"{b['weight_bpw']:.3f} | {b['total_bits']:,} ({bit_ratio:.2f}×) | "
            f"**{r['best_test_acc']:.4f}** | {delta_str} | {r['seconds']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Motif Library Utilization (Active / K and Normalized Usage Entropy)",
            "",
            "| Arm | `conv1` (B=9) | `conv2` (B=9) | `fc1` (B=16) | `fc2` (B=8) | Reseeded |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for r in rows:
        ms = r["motif_stats"]
        if not ms:
            continue
        cells = []
        for lname in ("conv1", "conv2", "fc1", "fc2"):
            s = ms[lname]
            cells.append(f"{s['active']}/{s['K']} (H={s['usage_ent']:.2f})")
        lines.append(f"| `{r['tag']}` | " + " | ".join(cells) + f" | {r['total_reseeded']} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.15 Assembly-by-Construction CIFAR-10 benchmark")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--motif-lr", type=float, default=1e-3)
    parser.add_argument("--motif-freeze-frac", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="2-epoch smoke run")
    parser.add_argument("--retrain-baseline", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    epochs = 2 if args.quick else args.epochs
    motif_freeze_ep = max(2, int(round(epochs * args.motif_freeze_frac)) + 1) if args.motif_freeze_frac > 0 else 0
    print(
        f"Running v0.15 on device={device} ({gpu_name}), epochs={epochs}, "
        f"motif_lr={args.motif_lr}, freeze_ep={motif_freeze_ep}, seed={args.seed}",
        flush=True,
    )

    train_loader, test_loader = make_cifar_loaders()

    # Exact baseline bit budget
    base_proto = SmallBitConvNet(binary=True, scale=True)
    base_total_bits = model_bit_breakdown(base_proto)["total_bits"]

    c_iso16 = solve_iso_bit_widths(base_total_bits, k_conv=16, k_fc1=16, k_fc2=16)
    c_iso32 = solve_iso_bit_widths(base_total_bits, k_conv=32, k_fc1=32, k_fc2=32)

    cells: list[tuple[str, str, str, nn.Module]] = [
        ("bit_1bpw", "baseline (1-bit)", "64,128,256", SmallBitConvNet(binary=True, scale=True)),
        (
            "asm_iso_shape_K8",
            "iso-shape (K=8)",
            "64,128,256",
            SmallAssemblyConvNet(k_conv=8, k_fc1=8, k_fc2=8, seed=args.seed),
        ),
        (
            "asm_iso_shape_K16",
            "iso-shape (K=16)",
            "64,128,256",
            SmallAssemblyConvNet(k_conv=16, k_fc1=16, k_fc2=16, seed=args.seed),
        ),
        (
            "asm_iso_shape_K32",
            "iso-shape (K=32)",
            "64,128,256",
            SmallAssemblyConvNet(k_conv=32, k_fc1=32, k_fc2=32, seed=args.seed),
        ),
        (
            "asm_iso_bits_K16",
            "iso-total-bits (K=16)",
            ",".join(map(str, c_iso16)),
            SmallAssemblyConvNet(
                c1=c_iso16[0], c2=c_iso16[1], fc_hidden=c_iso16[2],
                k_conv=16, k_fc1=16, k_fc2=16, seed=args.seed,
            ),
        ),
        (
            "asm_iso_bits_K32",
            "iso-total-bits (K=32)",
            ",".join(map(str, c_iso32)),
            SmallAssemblyConvNet(
                c1=c_iso32[0], c2=c_iso32[1], fc_hidden=c_iso32[2],
                k_conv=32, k_fc1=32, k_fc2=32, seed=args.seed,
            ),
        ),
    ]
    if args.quick:
        cells = [cells[0], cells[2], cells[4]]

    runs = []
    for tag, regime, shape_str, model in cells:
        res = train_cell(
            tag=tag,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            lr=args.lr,
            motif_lr=args.motif_lr,
            motif_freeze_ep=motif_freeze_ep,
            seed=args.seed,
            save_ckpt=not args.quick,
            reuse_ckpt=(tag == "bit_1bpw" and not args.retrain_baseline and not args.quick),
        )
        res["regime"] = regime
        res["shape"] = shape_str
        runs.append(res)

    summary = {
        "experiment": "v0_15_assembly_layer",
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": epochs,
        "lr": args.lr,
        "motif_lr": args.motif_lr,
        "motif_freeze_ep": motif_freeze_ep,
        "seed": args.seed,
        "quick": bool(args.quick),
        "runs": runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / ("summary_quick.json" if args.quick else "summary.json")
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_results_md(summary)
    if not args.quick:
        (EXP_DIR / "RESULTS.md").write_text(md + "\n")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
