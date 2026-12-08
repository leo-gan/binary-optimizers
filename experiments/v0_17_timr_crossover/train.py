#!/usr/bin/env python3
"""v0.17 TIMR Crossover: Can wider 1-bit / 1.58-bit Error Diffusion beat FP32 in <55% RAM?"""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from experiments.v0_16_latent_free_assembly.controls import (  # noqa: E402
    run_scalar_ed,
    run_standard_conv,
)
from experiments.v0_16_latent_free_assembly.latent_free import (  # noqa: E402
    measure_persistent_training_bytes,
)
from experiments.v0_16_latent_free_assembly.train import (  # noqa: E402
    evaluate,
    make_cifar_loaders,
    pick_device,
    set_seed,
)
from experiments.v0_17_timr_crossover.ternary_ed import (  # noqa: E402
    TernaryEDConvNet,
    TernaryEDOptimizer,
    measure_ternary_ed_bytes,
)

CKPT_DIR = REPO_ROOT / "checkpoints" / "v0_17_timr_crossover"
RESULTS_DIR = REPO_ROOT / "results" / "v0_17_timr_crossover"


def run_fp32_sgd_m(
    *,
    tag: str,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    seed: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reuse: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = SmallBitConvNet(binary=False, scale=False).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    ckpt = CKPT_DIR / f"{tag}_e{epochs}_s{seed}.pt"

    if reuse and ckpt.exists():
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        best_acc = evaluate(model, test_loader, device)
        probe_m = copy.deepcopy(model).to(device)
        probe_opt = torch.optim.SGD(
            probe_m.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
        x, y = next(iter(train_loader))
        probe_opt.zero_grad(set_to_none=True)
        F.cross_entropy(probe_m(x.to(device)), y.to(device)).backward()
        probe_opt.step()
        mem = measure_persistent_training_bytes(probe_m, [probe_opt])
        print(
            f"[{tag} s={seed}] REUSED {ckpt.name} -> best_acc={best_acc:.4f} "
            f"({mem['persistent_mb']:.2f} MB)",
            flush=True,
        )
        return {
            "tag": tag,
            "shape": "64,128,256",
            "infer_bpw": 32.0,
            "sparsity": None,
            "seed": seed,
            "best_test_acc": round(best_acc, 4),
            "peak_vram_mb": payload.get("peak_vram_mb"),
            "memory": mem,
            "seconds": 0.0,
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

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
            print(
                f"[{tag} s={seed}] ep {ep:02d}/{epochs} loss={ls/n:.3f} test={acc:.4f} best={best_acc:.4f}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    mem = measure_persistent_training_bytes(model, [opt])
    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
    model.load_state_dict(best_state)
    best_check = evaluate(model, test_loader, device)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_acc": best_check, "peak_vram_mb": peak_vram}, ckpt)
    print(
        f"[{tag} s={seed}] DONE {dt:.1f}s -> best_acc={best_check:.4f} "
        f"({mem['persistent_mb']:.2f} MB, {mem['bytes_per_conn']:.3f} B/c, "
        f"peak_vram={peak_vram:.1f} MB)",
        flush=True,
    )
    return {
        "tag": tag,
        "shape": "64,128,256",
        "infer_bpw": 32.0,
        "sparsity": None,
        "seed": seed,
        "best_test_acc": round(best_check, 4),
        "peak_vram_mb": peak_vram,
        "memory": mem,
        "seconds": round(dt, 2),
    }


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
            "peak_vram_mb": payload.get("peak_vram_mb"),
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
    torch.save(
        {"state_dict": best_state, "best_acc": best_check, "sparsity": sparsity, "peak_vram_mb": peak_vram},
        ckpt,
    )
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


def run_all_arms_for_seed(
    seed: int,
    *,
    epochs: int,
    lr_1bit: float,
    lr_ternary: float,
    lr_sgd: float,
    wd_sgd: float,
    quick: bool,
    reuse: bool,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []

    r_fp = run_standard_conv(
        tag="fp32_adam",
        binary=False,
        epochs=epochs,
        lr=1e-3,
        seed=seed,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        reuse=reuse,
    )
    r_fp.update({"shape": "64,128,256", "infer_bpw": 32.0, "sparsity": None})
    runs.append(r_fp)

    runs.append(
        run_fp32_sgd_m(
            tag="fp32_sgd_m",
            epochs=epochs,
            lr=lr_sgd,
            momentum=0.9,
            weight_decay=wd_sgd,
            seed=seed,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            reuse=reuse,
        )
    )

    r_bit = run_standard_conv(
        tag="bit_1bpw",
        binary=True,
        epochs=epochs,
        lr=2e-3,
        seed=seed,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        reuse=reuse,
    )
    r_bit.update({"shape": "64,128,256", "infer_bpw": 1.0, "sparsity": None})
    runs.append(r_bit)

    r_s5 = run_scalar_ed(
        tag="scalar_ed_wide_int8",
        c1=104,
        c2=200,
        fc_hidden=408,
        residual_bits=8,
        e_max=2.0,
        lr_ed=lr_1bit,
        epochs=epochs,
        seed=seed,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        reuse=reuse,
    )
    r_s5.update(
        {"tag": "scalar_ed_1bit_5M", "shape": "104,200,408", "infer_bpw": 1.0, "sparsity": None}
    )
    runs.append(r_s5)

    runs.append(
        run_ternary_ed(
            tag="ternary_ed_5M",
            c1=104,
            c2=200,
            fc_hidden=408,
            lr_ed=lr_ternary,
            e_max=1.0,
            epochs=epochs,
            seed=seed,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            reuse=reuse,
        )
    )

    if not quick:
        r_s11 = run_scalar_ed(
            tag="scalar_ed_1bit_11M",
            c1=144,
            c2=288,
            fc_hidden=576,
            residual_bits=8,
            e_max=2.0,
            lr_ed=lr_1bit,
            epochs=epochs,
            seed=seed,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            reuse=reuse,
        )
        r_s11.update({"shape": "144,288,576", "infer_bpw": 1.0, "sparsity": None})
        runs.append(r_s11)

        runs.append(
            run_ternary_ed(
                tag="ternary_ed_11M",
                c1=144,
                c2=288,
                fc_hidden=576,
                lr_ed=lr_ternary,
                e_max=1.0,
                epochs=epochs,
                seed=seed,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                reuse=reuse,
            )
        )

    return runs


def aggregate_multiseed(per_seed_runs: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Aggregate ordered arm metrics across multiple seeds."""
    if not per_seed_runs:
        return []
    seeds = list(per_seed_runs.keys())
    arm_tags = [r["tag"] for r in per_seed_runs[seeds[0]]]
    aggregated: list[dict[str, Any]] = []
    for tag in arm_tags:
        rows = [next(r for r in per_seed_runs[s] if r["tag"] == tag) for s in seeds]
        accs = [float(r["best_test_acc"]) for r in rows]
        sparsities = [float(r["sparsity"]) for r in rows if r.get("sparsity") is not None]
        vrams = [float(r["peak_vram_mb"]) for r in rows if r.get("peak_vram_mb")]
        secs = [float(r["seconds"]) for r in rows if r.get("seconds")]
        ref = rows[0]
        aggregated.append(
            {
                "tag": tag,
                "shape": ref["shape"],
                "infer_bpw": ref["infer_bpw"],
                "memory": ref["memory"],
                "seeds": seeds,
                "accs": accs,
                "mean_acc": round(statistics.mean(accs), 4),
                "std_acc": round(statistics.pstdev(accs), 4),
                "mean_sparsity": round(statistics.mean(sparsities), 4) if sparsities else None,
                "mean_peak_vram_mb": round(statistics.mean(vrams), 2) if vrams else None,
                "mean_seconds": round(statistics.mean(secs), 2) if secs else None,
            }
        )
    return aggregated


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


def render_multiseed_results_md(summary: dict[str, Any]) -> str:
    agg = summary["aggregated"]
    fp_adam = next(r for r in agg if r["tag"] == "fp32_adam")
    fp_sgd = next(r for r in agg if r["tag"] == "fp32_sgd_m")
    adam_acc = fp_adam["mean_acc"]
    adam_mb = fp_adam["memory"]["persistent_mb"]
    sgd_acc = fp_sgd["mean_acc"]
    sgd_mb = fp_sgd["memory"]["persistent_mb"]
    seeds_str = ", ".join(str(s) for s in summary["seeds"])

    lines = [
        "# v0.17 Results — 3-Seed TIMR Crossover vs. Full-Precision FP32",
        "",
        f"**Dataset:** CIFAR-10 ({summary['epochs']} epochs, seeds `{seeds_str}`)  ",
        f"**Device:** `{summary['device']}` (`{summary['gpu_name']}`)  ",
        "**Raw JSON:** `results/v0_17_timr_crossover/multiseed_summary.json`",
        "",
        "| Arm | Shape | Connections | Infer bpw | Persistent MB (vs Adam) | B/conn | Mean ± std | Δ vs Adam | Δ vs SGD-M | Peak VRAM (MB) | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in agg:
        m = r["memory"]
        ratio = adam_mb / max(1e-6, m["persistent_mb"])
        ram_str = (
            f"{m['persistent_mb']:.2f} ({'1.0×' if r['tag'] == 'fp32_adam' else f'{ratio:.1f}× less'})"
        )
        d_adam = (r["mean_acc"] - adam_acc) * 100.0
        d_sgd = (r["mean_acc"] - sgd_acc) * 100.0
        da_str = "—" if r["tag"] == "fp32_adam" else f"**{d_adam:+.2f} pp**"
        ds_str = "—" if r["tag"] == "fp32_sgd_m" else f"**{d_sgd:+.2f} pp**"
        acc_str = f"**{r['mean_acc']:.4f} ± {r['std_acc']:.4f}**"
        vram_str = f"{r['mean_peak_vram_mb']:.1f}" if r.get("mean_peak_vram_mb") else "—"
        sec_str = f"{r['mean_seconds']:.1f}" if r.get("mean_seconds") else "—"
        lines.append(
            f"| `{r['tag']}` | `{r['shape']}` | {m['n_connections']:,} | {r['infer_bpw']:.2f} | "
            f"{ram_str} | {m['bytes_per_conn']:.3f} | {acc_str} | {da_str} | {ds_str} | {vram_str} | {sec_str} |"
        )

    lines.extend(["", "## Per-Seed Breakdown", ""])
    lines.append(f"| Arm | Per-seed acc (`{seeds_str}`) | Mean sparsity |")
    lines.append("|---|---|---:|")
    for r in agg:
        s_accs = ", ".join(f"{a:.4f}" for a in r["accs"])
        sp = f"{r['mean_sparsity']:.1%}" if r.get("mean_sparsity") is not None else "—"
        lines.append(f"| `{r['tag']}` | {s_accs} | {sp} |")

    by_tag = {r["tag"]: r for r in agg}
    t11 = by_tag.get("ternary_ed_11M")
    t5 = by_tag.get("ternary_ed_5M")
    s11 = by_tag.get("scalar_ed_1bit_11M")
    s5 = by_tag.get("scalar_ed_1bit_5M")

    lines.extend(["", "## Crossover Verdict", ""])
    if t11 is not None:
        t11_mb = t11["memory"]["persistent_mb"]
        beats_adam = t11["mean_acc"] >= adam_acc and t11_mb <= 0.55 * adam_mb
        beats_sgd = t11["mean_acc"] >= sgd_acc
        lines.append(
            f"1. **vs. `fp32_adam` ({adam_acc:.4f} @ {adam_mb:.2f} MB):** "
            f"`ternary_ed_11M` reaches **{t11['mean_acc']:.4f} ± {t11['std_acc']:.4f}** "
            f"@ **{t11_mb:.2f} MB** ({adam_mb / t11_mb:.1f}× less persistent RAM, "
            f"**{(t11['mean_acc'] - adam_acc) * 100:+.2f} pp**) → "
            f"**{'PASS' if beats_adam else 'FAIL'}**."
        )
        lines.append(
            f"2. **vs. `fp32_sgd_m` ({sgd_acc:.4f} @ {sgd_mb:.2f} MB):** "
            f"`ternary_ed_11M` uses {sgd_mb / t11_mb:.2f}× less persistent RAM "
            f"and differs by **{(t11['mean_acc'] - sgd_acc) * 100:+.2f} pp** "
            f"({'beats' if beats_sgd else 'trails'} SGD+momentum)."
        )
    if t5 is not None and s5 is not None:
        lines.append(
            f"3. **Ternary vs. 1-bit `ScalarED` at matched width:** "
            f"`ternary_ed_5M` vs `scalar_ed_1bit_5M` = **{(t5['mean_acc'] - s5['mean_acc']) * 100:+.2f} pp** "
            f"({t5['mean_acc']:.4f} vs {s5['mean_acc']:.4f})"
            + (
                f"; at 11M: **{(t11['mean_acc'] - s11['mean_acc']) * 100:+.2f} pp** "
                f"({t11['mean_acc']:.4f} vs {s11['mean_acc']:.4f})."
                if (t11 is not None and s11 is not None)
                else "."
            )
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.17 TIMR Crossover vs FP32")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr-1bit", type=float, default=0.08)
    parser.add_argument("--lr-ternary", type=float, default=0.05)
    parser.add_argument("--lr-sgd", type=float, default=0.05)
    parser.add_argument("--wd-sgd", type=float, default=5e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    epochs = 2 if args.quick else args.epochs
    reuse = not args.retrain and not args.quick
    train_loader, test_loader = make_cifar_loaders()

    per_seed_runs: dict[int, list[dict[str, Any]]] = {}
    for seed in args.seeds:
        per_seed_runs[seed] = run_all_arms_for_seed(
            seed,
            epochs=epochs,
            lr_1bit=args.lr_1bit,
            lr_ternary=args.lr_ternary,
            lr_sgd=args.lr_sgd,
            wd_sgd=args.wd_sgd,
            quick=bool(args.quick),
            reuse=reuse,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if len(args.seeds) == 1:
        only_seed = args.seeds[0]
        summary = {
            "experiment": "v0_17_timr_crossover",
            "device": str(device),
            "gpu_name": gpu_name,
            "epochs": epochs,
            "lr_1bit": args.lr_1bit,
            "lr_ternary": args.lr_ternary,
            "lr_sgd": args.lr_sgd,
            "wd_sgd": args.wd_sgd,
            "seed": only_seed,
            "quick": bool(args.quick),
            "runs": per_seed_runs[only_seed],
        }
        out = RESULTS_DIR / ("summary_quick.json" if args.quick else "summary.json")
        out.write_text(json.dumps(summary, indent=2) + "\n")
        md = render_results_md(summary)
        if not args.quick:
            (EXP_DIR / "RESULTS.md").write_text(md + "\n")
        print("\n" + md, flush=True)
    else:
        aggregated = aggregate_multiseed(per_seed_runs)
        summary = {
            "experiment": "v0_17_timr_crossover_multiseed",
            "device": str(device),
            "gpu_name": gpu_name,
            "epochs": epochs,
            "lr_1bit": args.lr_1bit,
            "lr_ternary": args.lr_ternary,
            "lr_sgd": args.lr_sgd,
            "wd_sgd": args.wd_sgd,
            "seeds": list(args.seeds),
            "quick": bool(args.quick),
            "per_seed_runs": {str(s): rows for s, rows in per_seed_runs.items()},
            "aggregated": aggregated,
        }
        out = RESULTS_DIR / ("multiseed_quick.json" if args.quick else "multiseed_summary.json")
        out.write_text(json.dumps(summary, indent=2) + "\n")
        md = render_multiseed_results_md(summary)
        if not args.quick:
            (EXP_DIR / "RESULTS.md").write_text(md + "\n")
        print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
