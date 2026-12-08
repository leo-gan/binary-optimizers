#!/usr/bin/env python3
"""v0.17 TIMR Crossover: Can wider 1-bit / 1.58-bit Error Diffusion beat FP32 in <55% RAM?"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
for p in (REPO_ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.v0_16_latent_free_assembly.controls import (  # noqa: E402
    run_scalar_ed,
    run_standard_conv,
)
from experiments.v0_16_latent_free_assembly.train import (  # noqa: E402
    evaluate,
    make_cifar_loaders,
    pick_device,
    set_seed,
)
from ternary_ed import (  # noqa: E402
    TernaryEDConvNet,
    TernaryEDOptimizer,
    measure_ternary_ed_bytes,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_17_timr_crossover"
RESULTS_DIR = REPO_ROOT / "results" / "v0_17_timr_crossover"


def run_ternary_ed(
    *,
    tag: str,
    c1: int,
    c2: int,
    fc_hidden: int,
    lr_ed: float,
    e_max: float,
    epochs: int,
    seed: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reuse: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = TernaryEDConvNet(
        c1=c1, c2=c2, fc_hidden=fc_hidden, residual_bits=8, e_max=e_max, seed=seed
    ).to(device)
    model.assert_ternary_invariants()
    opt = TernaryEDOptimizer(model, lr_ed=lr_ed, lr_aux=2e-3)
    ckpt = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"

    if reuse and ckpt.exists():
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        model.assert_ternary_invariants()
        best_acc = evaluate(model, test_loader, device)
        sparsity = model.mean_sparsity()
        probe_m = copy.deepcopy(model).to(device)
        probe_opt = TernaryEDOptimizer(probe_m, lr_ed=lr_ed, lr_aux=2e-3)
        x, y = next(iter(train_loader))
        probe_opt.zero_grad()
        F.cross_entropy(probe_m(x.to(device)), y.to(device)).backward()
        probe_opt.step()
        mem = measure_ternary_ed_bytes(probe_m, probe_opt)
        print(
            f"[{tag} s={seed}] REUSED {ckpt.name} -> best_acc={best_acc:.4f} "
            f"({mem['persistent_mb']:.2f} MB, zero={sparsity:.2%})",
            flush=True,
        )
        return {
            "tag": tag,
            "shape": f"{c1},{c2},{fc_hidden}",
            "infer_bpw": 1.585,
            "seed": seed,
            "best_test_acc": round(best_acc, 4),
            "sparsity": round(sparsity, 4),
            "memory": mem,
            "seconds": 0.0,
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        factor = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs)))
        opt.set_lr_scale(factor, base_lr_ed=lr_ed, base_lr_aux=2e-3)
        model.train()
        ls, n, ch, steps = 0.0, 0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            ch += opt.step()
            ls += loss.item() * y.size(0)
            n += y.size(0)
            steps += 1
        acc = evaluate(model, test_loader, device)
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep in (1, epochs) or ep % max(1, epochs // 4) == 0:
            sp = model.mean_sparsity()
            print(
                f"[{tag} s={seed}] ep {ep:02d}/{epochs} loss={ls/n:.3f} test={acc:.4f} "
                f"best={best_acc:.4f} chg={ch/steps:.4f} zero={sp:.2%}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    mem = measure_ternary_ed_bytes(model, opt)
    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
    model.load_state_dict(best_state)
    model.assert_ternary_invariants()
    best_check = evaluate(model, test_loader, device)
    sparsity = model.mean_sparsity()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_acc": best_check, "sparsity": sparsity}, ckpt)
    print(
        f"[{tag} s={seed}] DONE {dt:.1f}s -> best_acc={best_check:.4f} "
        f"({mem['persistent_mb']:.2f} MB, {mem['bytes_per_conn']:.3f} B/c, "
        f"zero={sparsity:.2%}, peak_vram={peak_vram:.1f} MB)",
        flush=True,
    )
    return {
        "tag": tag,
        "shape": f"{c1},{c2},{fc_hidden}",
        "infer_bpw": 1.585,
        "seed": seed,
        "best_test_acc": round(best_check, 4),
        "sparsity": round(sparsity, 4),
        "peak_vram_mb": peak_vram,
        "memory": mem,
        "seconds": round(dt, 2),
    }


def render_results_md(summary: dict[str, Any]) -> str:
    rows = summary["runs"]
    fp32 = next(r for r in rows if r["tag"] == "fp32_adam")
    fp32_acc = fp32["best_test_acc"]
    fp32_mb = fp32["memory"]["persistent_mb"]

    lines = [
        "# v0.17 Results — TIMR Crossover vs. Full-Precision FP32",
        "",
        f"**Dataset:** CIFAR-10 ({summary['epochs']} epochs, seed {summary['seed']})  ",
        f"**Device:** `{summary['device']}` (`{summary['gpu_name']}`)  ",
        "**Raw JSON:** `results/v0_17_timr_crossover/summary.json`",
        "",
        "| Arm | Shape | Connections | Infer bpw | Persistent MB (vs FP32) | B/conn | Sparsity | Best acc | Δ vs FP32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m = r["memory"]
        ratio = fp32_mb / max(1e-6, m["persistent_mb"])
        ram_str = f"{m['persistent_mb']:.2f} ({'1.0×' if r['tag'] == 'fp32_adam' else f'{ratio:.1f}× less'})"
        delta = (r["best_test_acc"] - fp32_acc) * 100.0
        d_str = "—" if r["tag"] == "fp32_adam" else f"**{delta:+.2f} pp**"
        sp = f"{r['sparsity']:.1%}" if r.get("sparsity") is not None else "—"
        lines.append(
            f"| `{r['tag']}` | `{r['shape']}` | {m['n_connections']:,} | {r['infer_bpw']:.2f} | "
            f"{ram_str} | {m['bytes_per_conn']:.3f} | {sp} | **{r['best_test_acc']:.4f}** | {d_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.17 TIMR Crossover vs FP32")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr-1bit", type=float, default=0.08)
    parser.add_argument("--lr-ternary", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    epochs = 2 if args.quick else args.epochs
    reuse = not args.retrain and not args.quick
    train_loader, test_loader = make_cifar_loaders()

    runs: list[dict[str, Any]] = []

    # Reused references from v0_15/v0_16
    r_fp = run_standard_conv(
        tag="fp32_adam", binary=False, epochs=epochs, lr=1e-3, seed=args.seed,
        train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
    )
    r_fp.update({"shape": "64,128,256", "infer_bpw": 32.0, "sparsity": None})
    runs.append(r_fp)

    r_bit = run_standard_conv(
        tag="bit_1bpw", binary=True, epochs=epochs, lr=2e-3, seed=args.seed,
        train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
    )
    r_bit.update({"shape": "64,128,256", "infer_bpw": 1.0, "sparsity": None})
    runs.append(r_bit)

    r_s5 = run_scalar_ed(
        tag="scalar_ed_wide_int8", c1=104, c2=200, fc_hidden=408,
        residual_bits=8, e_max=2.0, lr_ed=args.lr_1bit, epochs=epochs, seed=args.seed,
        train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
    )
    r_s5.update({"tag": "scalar_ed_1bit_5M", "shape": "104,200,408", "infer_bpw": 1.0, "sparsity": None})
    runs.append(r_s5)

    # New arm 1: 1.58-bit ternary at 5.42M connections (~6.5 MB persistent)
    runs.append(
        run_ternary_ed(
            tag="ternary_ed_5M", c1=104, c2=200, fc_hidden=408,
            lr_ed=args.lr_ternary, e_max=1.0, epochs=epochs, seed=args.seed,
            train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
        )
    )

    if not args.quick:
        # New arm 2: 1-bit ScalarED at 11.0M connections (~11.8 MB < half of FP32!)
        r_s11 = run_scalar_ed(
            tag="scalar_ed_1bit_11M", c1=144, c2=288, fc_hidden=576,
            residual_bits=8, e_max=2.0, lr_ed=args.lr_1bit, epochs=epochs, seed=args.seed,
            train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
        )
        r_s11.update({"shape": "144,288,576", "infer_bpw": 1.0, "sparsity": None})
        runs.append(r_s11)

        # New arm 3: 1.58-bit TernaryED at 11.0M connections (~13.1 MB < 55% of FP32!)
        runs.append(
            run_ternary_ed(
                tag="ternary_ed_11M", c1=144, c2=288, fc_hidden=576,
                lr_ed=args.lr_ternary, e_max=1.0, epochs=epochs, seed=args.seed,
                train_loader=train_loader, test_loader=test_loader, device=device, reuse=reuse,
            )
        )

    summary = {
        "experiment": "v0_17_timr_crossover",
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": epochs,
        "lr_1bit": args.lr_1bit,
        "lr_ternary": args.lr_ternary,
        "seed": args.seed,
        "quick": bool(args.quick),
        "runs": runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / ("summary_quick.json" if args.quick else "summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    md = render_results_md(summary)
    if not args.quick:
        (EXP_DIR / "RESULTS.md").write_text(md + "\n")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
