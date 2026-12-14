#!/usr/bin/env python3
"""Generate publication-quality vector PDF and 300-DPI PNG figures from v0.16/v0.17/v0.19/v0.20 JSONs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "bf16_adamw": "#333333",
    "fp32_adam": "#333333",
    "fp32_sgd_m": "#0072B2",
    "bf16_adam8bit": "#0072B2",
    "bf16_rms8bit": "#56B4E9",
    "bit_1bpw": "#7F7F7F",
    "motif_ed": "#CC79A7",
    "scalar_ed": "#E69F00",
    "ternary_ed": "#009E73",
    "ternary_adam8bit": "#E69F00",
    "ternary_rms8bit": "#D55E00",
    "ternary_rms8bit_log": "#A63603",
    "ternary_lion": "#CC79A7",
    "ternary_adam_fp32": "#56B4E9",
}


def load_json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{pdf,png}}")


def make_fig1_cifar() -> None:
    v17 = load_json("results/v0_17_timr_crossover/multiseed_summary.json")["aggregated"]
    v16 = load_json("results/v0_16_latent_free_assembly/controls_multiseed.json")["multiseed"]
    audit = load_json("results/v0_20_lm_timr_v3/p4_memory_audit.json")["rows"]

    by_v17 = {r["tag"]: r for r in v17}
    by_med = {r["mode"]: r for r in audit if r["size"] == "medium"}
    motif_arm = v16["lf_iso_bits_K32_int8"]
    motif_mib = motif_arm["seeds"][0]["memory"]["persistent_mb"]
    motif_bpc = motif_arm["seeds"][0]["memory"]["bytes_per_conn"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel (a): CIFAR-10 accuracy vs persistent state (MiB)
    points = [
        ("FP32+Adam (2.2M)", by_v17["fp32_adam"], COLORS["fp32_adam"], "s", (-62, 8)),
        ("FP32+SGD-M (2.2M)", by_v17["fp32_sgd_m"], COLORS["fp32_sgd_m"], "s", (7, 4)),
        ("1-bit STE+Adam (2.2M)", by_v17["bit_1bpw"], COLORS["bit_1bpw"], "^", (-112, 5)),
        ("ScalarED 1b (5.4M)", by_v17["scalar_ed_1bit_5M"], COLORS["scalar_ed"], "o", (7, -9)),
        ("ScalarED 1b (11M)", by_v17["scalar_ed_1bit_11M"], COLORS["scalar_ed"], "o", (-42, -17)),
        ("TernaryED 2b-pack (5.4M)", by_v17["ternary_ed_5M"], COLORS["ternary_ed"], "D", (7, 6)),
        ("TernaryED 2b-pack (11M)", by_v17["ternary_ed_11M"], COLORS["ternary_ed"], "D", (-128, 5)),
    ]
    s_xs = [by_v17["scalar_ed_1bit_5M"]["memory"]["persistent_mb"], by_v17["scalar_ed_1bit_11M"]["memory"]["persistent_mb"]]
    s_ys = [by_v17["scalar_ed_1bit_5M"]["mean_acc"] * 100, by_v17["scalar_ed_1bit_11M"]["mean_acc"] * 100]
    t_xs = [by_v17["ternary_ed_5M"]["memory"]["persistent_mb"], by_v17["ternary_ed_11M"]["memory"]["persistent_mb"]]
    t_ys = [by_v17["ternary_ed_5M"]["mean_acc"] * 100, by_v17["ternary_ed_11M"]["mean_acc"] * 100]
    ax1.plot(s_xs, s_ys, color=COLORS["scalar_ed"], lw=1.4, ls="--", alpha=0.8)
    ax1.plot(t_xs, t_ys, color=COLORS["ternary_ed"], lw=1.8, alpha=0.9)

    for label, row, col, marker, offset in points:
        x = row["memory"]["persistent_mb"]
        y = row["mean_acc"] * 100.0
        err = row["std_acc"] * 100.0
        ax1.errorbar(x, y, yerr=err, fmt=marker, color=col, markersize=6.8, capsize=3, elinewidth=1.2, zorder=4)
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            color=col,
            fontweight="bold" if "TernaryED" in label else "normal",
        )

    mx, my, merr = motif_mib, motif_arm["mean"] * 100.0, motif_arm["std"] * 100.0
    ax1.errorbar(mx, my, yerr=merr, fmt="v", color=COLORS["motif_ed"], markersize=6.8, capsize=3, elinewidth=1.2, zorder=4)
    ax1.annotate("Motif-ED 0.39b (5.4M)", xy=(mx, my), xytext=(7, -4), textcoords="offset points", fontsize=7.5, color=COLORS["motif_ed"])

    adam_y = by_v17["fp32_adam"]["mean_acc"] * 100.0
    ax1.axhline(adam_y, color=COLORS["fp32_adam"], ls=":", lw=1.0, alpha=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(4.0, 33.0)
    ax1.set_ylim(79.0, 88.6)
    ax1.set_xticks([5, 10, 15, 25])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Persistent Training State (MiB, log scale)")
    ax1.set_ylabel("CIFAR-10 Test Accuracy (%, 3-seed mean ± std)")
    ax1.set_title("(a) CIFAR-10 Persistent-State Crossover (40 epochs)")

    # Panel (b): Exact linear-layer persistent bytes per parameter from v0.20 audit
    rows_b = [
        ("Motif-ED (0.39b)", 0.068, 1.000, max(0.0, motif_bpc - 1.068)),
        ("TernaryED (5-trit, 1.60b)", 0.200, 1.000, max(0.0, by_med["ternary_ed_158bit"]["bytes_per_linear_param"] - 1.200)),
        ("ScalarRMS8bit (1.00b)", 0.125, 1.000, max(0.0, by_med["scalar_rms8bit"]["bytes_per_linear_param"] - 1.125)),
        ("TernaryRMS8bit (1.60b)", 0.200, 1.000, max(0.0, by_med["ternary_rms8bit"]["bytes_per_linear_param"] - 1.200)),
        ("BF16+8bit RMS", 2.000, 0.000, by_med["bf16_rms8bit"]["bytes_per_linear_param"] - 2.000),
        ("TernaryAdam8bit (1.60b)", 0.200, 1.000, max(0.0, by_med["ternary_adam8bit"]["bytes_per_linear_param"] - 1.200)),
        ("BF16+8bit Adam", 2.000, 0.000, by_med["bf16_adam8bit"]["bytes_per_linear_param"] - 2.000),
        ("FP32+SGD-M", 4.000, 0.000, by_v17["fp32_sgd_m"]["memory"]["bytes_per_conn"] - 4.000),
        ("BF16+AdamW", 4.000, 0.000, by_med["bf16_adamw"]["bytes_per_linear_param"] - 4.000),
    ]
    labels_b = [r[0] for r in rows_b]
    w_bytes = np.array([r[1] for r in rows_b])
    r_bytes = np.array([r[2] for r in rows_b])
    o_bytes = np.array([r[3] for r in rows_b])
    y_pos = np.arange(len(rows_b))

    ax2.barh(y_pos, w_bytes, color="#0072B2", label="Inference Weights")
    ax2.barh(y_pos, r_bytes, left=w_bytes, color="#009E73", label="int8 ED Residuals")
    ax2.barh(y_pos, o_bytes, left=w_bytes + r_bytes, color="#E69F00", label="Optimizer / Aux State")
    for idx, tot in enumerate(w_bytes + r_bytes + o_bytes):
        ax2.text(tot + 0.18, idx, f"{tot:.2f} B/p", va="center", fontsize=7.4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=7.8)
    ax2.set_xlim(0, 14.5)
    ax2.set_xlabel("Linear-Layer Persistent State (Bytes/linear-param)")
    ax2.set_title("(b) Exact Linear-Layer Memory Accounting")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_cifar_timr")


def _build_scaling_series() -> list[tuple]:
    d2_runs = load_json("results/v0_19_lm_timr_revision/block_d2_summary.json")["runs"]
    by_d2 = {r["arm_id"]: r for r in d2_runs}
    med_agg = {a["mode"]: a for a in load_json("results/v0_20_lm_timr_v3/p1_med_multiseed_summary.json")["aggregated"]}
    lg_runs = {r["arm_id"]: r for r in load_json("results/v0_20_lm_timr_v3/p1_large_sweep_summary.json")["runs"]}
    xl_res = load_json("results/v0_20_lm_timr_v3/p4_xl_probe.json")["result"]

    def from_med(mode: str) -> dict:
        a = med_agg[mode]
        return {
            "pers": a["persistent_mib"],
            "peak": a["peak_alloc_mean"],
            "bpc": a["val_bpc_mean"],
            "std": a["val_bpc_std"],
            "sec": a["seconds_mean"],
        }

    def from_run(r: dict) -> dict:
        return {
            "pers": r["memory"]["persistent_mib"],
            "peak": r["peak_alloc_mib"],
            "bpc": r["best_val_bpc"],
            "std": 0.0,
            "sec": r["seconds"],
        }

    return [
        (
            "BF16 + AdamW (12.0 B/p)",
            COLORS["bf16_adamw"],
            "s",
            "-",
            [
                ("S", from_run(by_d2["D2_small_bf16_adamw"]), (5, 4), (5, 4), (5, 4)),
                ("M (3s)", from_med("bf16_adamw"), (5, 4), (5, 4), (5, 4)),
                ("L (4e-4)", from_run(lg_runs["P1_large_bf16_adamw_global_lr0.0004_s42"]), (-16, 6), (-22, 6), (5, 4)),
            ],
        ),
        (
            "BF16 + 8-bit Adam (4.03 B/p)",
            COLORS["bf16_adam8bit"],
            "^",
            "--",
            [
                ("S", from_run(by_d2["D2_small_bf16_adam8bit"]), (5, 5), (-13, 5), (5, 4)),
                ("M (3s)", from_med("bf16_adam8bit"), (5, 4), (6, 4), (7, 4)),
                ("W640", from_run(by_d2["D2_w640_bf16_adam8bit"]), (6, 4), (6, 4), (5, 4)),
                ("L (4e-4)", from_run(lg_runs["P1_large_bf16_adam8bit_per_layer_lr0.0004_s42"]), (6, 4), (6, 4), (5, 4)),
            ],
        ),
        (
            "TernaryRMS8bit 1.60b (2.24 B/p)",
            COLORS["ternary_rms8bit"],
            "D",
            "-",
            [
                ("S", from_run(by_d2["D2_small_ternary_rms8bit"]), (-11, -13), (-11, -13), (-12, -13)),
                ("M (3s)", from_med("ternary_rms8bit"), (-14, -15), (-38, -6), (-16, -15)),
                ("W640", from_run(by_d2["D2_w640_ternary_rms8bit"]), (-26, -14), (6, 8), (-26, -14)),
                ("L", from_run(by_d2["D2_large_ternary_rms8bit"]), (-10, 6), (5, 7), (-12, -14)),
                ("XL (152M)", from_run(xl_res), (-20, -15), (-22, -15), (-24, -14)),
            ],
        ),
    ]


def make_fig2_lm_pareto() -> None:
    series = _build_scaling_series()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    for panel_idx, (ax, x_key, xlabel, title) in enumerate(
        [
            (ax1, "pers", "Full-Model Persistent State (MiB, log scale)", "(a) 5-Width enwik8 BPC vs. Persistent State"),
            (ax2, "peak", "Peak PyTorch Allocated Memory (MiB, log scale)", "(b) 5-Width enwik8 BPC vs. Peak PyTorch Allocated"),
        ]
    ):
        for label, col, marker, ls, pts in series:
            xs = [pt[x_key] for _, pt, _, _, _ in pts]
            ys = [pt["bpc"] for _, pt, _, _, _ in pts]
            ax.plot(xs, ys, marker=marker, linestyle=ls, color=col, lw=1.9, markersize=6.3, label=label, zorder=3)
            for tag, pt, off_a, off_b, _ in pts:
                x, y, err = pt[x_key], pt["bpc"], pt["std"]
                if err > 0.0:
                    ax.errorbar(x, y, yerr=err, fmt="none", ecolor=col, capsize=3, elinewidth=1.2, zorder=4)
                dx, dy = off_a if panel_idx == 0 else off_b
                ax.annotate(tag, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color=col, fontweight="bold")

        ax.set_xscale("log")
        ax.set_ylim(1.64, 2.00)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Validation BPC (↓ better)")
        ax.set_title(title)

        if panel_idx == 0:
            ax.set_xlim(24, 1350)
            ax.set_xticks([30, 60, 125, 250, 500, 1000])
        else:
            ax.set_xlim(230, 2100)
            ax.set_xticks([280, 425, 650, 1000, 1650])
            w640_pt = series[2][4][2][1]
            ax.annotate(
                "w640 (59.5M) beats tuned Large BF16+AdamW\n(−0.067 BPC in 2.75× less Peak Allocated)",
                xy=(w640_pt["peak"], w640_pt["bpc"]),
                xytext=(245, 1.662),
                fontsize=7.2,
                color=COLORS["ternary_rms8bit"],
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=COLORS["ternary_rms8bit"], lw=0.7, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color=COLORS["ternary_rms8bit"], lw=1.0),
            )
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=2.0)
    save_fig(fig, "fig2_lm_peak_vram_pareto")


def make_fig3_diagnostic_and_curves() -> None:
    s1 = load_json("results/v0_19_lm_timr_revision/stage1_summary.json")
    p2_fix = {r["arm_id"]: r for r in load_json("results/v0_20_lm_timr_v3/p2_fixes_summary.json")["runs"]}
    p2_sens = {r["arm_id"]: r for r in load_json("results/v0_20_lm_timr_v3/p2_sensitivity_summary.json")["runs"]}
    p3_runs = {r["arm_id"]: r for r in load_json("results/v0_20_lm_timr_v3/p3_10k_log_summary.json")["runs"]}

    by_s1 = {r["arm_id"]: r for r in s1["block_a_runs"] + s1["block_b_runs"]}
    bw_ref = by_s1["A_bf16_adamw_lr4e-4"]["final_val_bpc"]
    b8_ref = by_s1["A_bf16_adam8bit_lin_lr4e-4"]["final_val_bpc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel (a): Unified 1,000-step Medium optimizer & moment-isolation ablation
    bars = [
        ("Mom8bit\n2.24 B/p", by_s1["B_ternary_mom8bit_lr0.03"]["final_val_bpc"], "#999999"),
        ("ECO (0.2)\n1.24 B/p", p2_fix["P2_eco_fixed_lr0.2_s42"]["final_val_bpc"], "#7F7F7F"),
        ("ED\n1.22 B/p", by_s1["A_ternary_ed_depth_lr0.02"]["final_val_bpc"], COLORS["ternary_ed"]),
        ("LionED\n2.24 B/p", by_s1["B_ternary_lion_lr0.006"]["final_val_bpc"], COLORS["ternary_lion"]),
        ("Adam8bit\n3.25 B/p", by_s1["A_ternary_adam8bit_lin_lr0.03"]["final_val_bpc"], COLORS["ternary_adam8bit"]),
        ("AdamFP32\n9.22 B/p", by_s1["B_ternary_adam_fp32_lr0.03"]["final_val_bpc"], COLORS["ternary_adam_fp32"]),
        ("RMS8bit\n2.24 B/p", p2_sens["P2_trms_b2_0.95_lr0.03_s42"]["final_val_bpc"], COLORS["ternary_rms8bit"]),
    ]
    xs = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax1.bar(xs, vals, color=cols, width=0.62, zorder=3)
    ax1.axhline(bw_ref, color=COLORS["bf16_adamw"], ls="--", lw=1.2, label=f"BF16+AdamW @ 4e-4 ({bw_ref:.4f})", zorder=4)
    ax1.axhline(b8_ref, color=COLORS["bf16_adam8bit"], ls=":", lw=1.3, label=f"BF16+8bit Adam @ 4e-4 ({b8_ref:.4f})", zorder=4)
    for idx, val in enumerate(vals):
        if val < 2.25:
            ax1.text(idx, val - 0.08, f"{val:.3f}", ha="center", va="center", fontsize=7.3, fontweight="bold", color="white")
        else:
            ax1.text(idx, val + 0.03, f"{val:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([b[0] for b in bars], fontsize=7.4)
    ax1.set_ylim(1.90, 3.28)
    ax1.set_ylabel("Step-1000 Validation BPC (↓ better)")
    ax1.set_title("(a) Controlled Medium (32.1M) Moment Isolation (1k steps)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): v0.20 10,000-step horizon curves (including log sqrt(v) diagnostic)
    curve_specs = [
        ("P3_small_bf16_adamw_lin_10k_s42", "BF16 + AdamW (12.0 B/p)", COLORS["bf16_adamw"], "-", "s"),
        ("P3_small_ternary_adam8bit_lin_10k_s42", "TernaryAdam8bit lin (3.25 B/p)", COLORS["ternary_adam8bit"], "-.", "o"),
        ("P3_small_ternary_rms8bit_log_10k_s42", "TernaryRMS8bit log √v (2.24 B/p)", COLORS["ternary_rms8bit_log"], "--", "^"),
        ("P3_small_ternary_rms8bit_lin_10k_s42", "TernaryRMS8bit lin (2.24 B/p)", COLORS["ternary_rms8bit"], "-", "D"),
    ]
    for arm_id, label, col, ls, mk in curve_specs:
        r = p3_runs[arm_id]
        hist = [h for h in r["history"] if h["step"] >= 1000]
        ax2.plot(
            [h["step"] for h in hist],
            [h["val_bpc"] for h in hist],
            marker=mk,
            markersize=4.0,
            lw=1.7,
            ls=ls,
            color=col,
            label=f"{label} ({r['final_val_bpc']:.4f})",
        )
    ax2.set_xlabel("Training Step (4,096 tokens/step; 10k = 2.89 tok/param)")
    ax2.set_ylabel("Validation BPC (↓ better)")
    ax2.set_title("(b) Small (14.2M) 10,000-Step Long-Horizon Curves")
    ax2.set_xticks([1000, 2500, 5000, 7500, 10000])
    ax2.set_ylim(1.50, 2.38)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_lm_diagnostic_ablation")


def make_fig4_compute_pareto() -> None:
    series = _build_scaling_series()
    ceilings = load_json("results/v0_20_lm_timr_v3/p4_ceilings.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel (a): 5-width wall-clock Pareto
    for label, col, marker, ls, pts in series:
        xs = [pt["sec"] for _, pt, _, _, _ in pts]
        ys = [pt["bpc"] for _, pt, _, _, _ in pts]
        ax1.plot(xs, ys, marker=marker, ls=ls, color=col, lw=1.8, markersize=6.2, label=label)
        for tag, pt, _, _, (dx, dy) in pts:
            ax1.annotate(tag, xy=(pt["sec"], pt["bpc"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color=col, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(250, 3600)
    ax1.set_xticks([300, 500, 800, 1300, 2100, 3100])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Wall-Clock Time for 10.24M Tokens (seconds, log scale)")
    ax1.set_ylabel("Validation BPC (↓ better)")
    ax1.set_title("(a) 5-Width BPC vs. Pure-PyTorch Runtime")
    ax1.set_ylim(1.65, 2.00)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Batch-size sensitivity of Peak PyTorch Allocated memory on medium (32.1M)
    batch_rows = ceilings["batch_sweep_medium"]
    b_specs = [
        ("bf16_adamw", "BF16 + AdamW", COLORS["bf16_adamw"], "s", "-"),
        ("bf16_adam8bit", "BF16 + 8-bit Adam", COLORS["bf16_adam8bit"], "^", "--"),
        ("bf16_rms8bit", "BF16 + 8-bit RMS", COLORS["bf16_rms8bit"], "p", "-."),
        ("ternary_rms8bit", "TernaryRMS8bit", COLORS["ternary_rms8bit"], "D", "-"),
        ("ternary_ed_158bit", "TernaryED", COLORS["ternary_ed"], "v", ":"),
    ]
    for mode, label, col, mk, ls in b_specs:
        pts = sorted((r for r in batch_rows if r["mode"] == mode), key=lambda r: r["batch_size"])
        ax2.plot(
            [r["batch_size"] for r in pts],
            [r["peak_alloc_mib"] for r in pts],
            marker=mk,
            ls=ls,
            color=col,
            lw=1.8,
            markersize=6.0,
            label=label,
        )
    ax2.set_xticks([4, 8, 16, 32])
    ax2.set_xlabel("Micro-Batch Size B (sequence length T = 512)")
    ax2.set_ylabel("Peak PyTorch Allocated Memory (MiB)")
    ax2.set_title("(b) Medium (32.1M) Peak Allocated vs. Batch Size")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_lm_compute_pareto")


def make_fig5_mechanistic_traces() -> None:
    beta1_sum = load_json("results/v0_20_lm_timr_v3/p2_beta1_summary.json")
    med_ms = load_json("results/v0_20_lm_timr_v3/p1_med_multiseed_summary.json")["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel (a): beta1 sweep (validation BPC & update RMS) + flip-rate-matched lr=0.06
    b_runs = beta1_sum["beta1_runs"]
    b1s = [r["beta1"] for r in b_runs]
    bpcs = [r["best_val_bpc"] for r in b_runs]
    urms = [r["final_dynamics"]["update_rms"] for r in b_runs]
    xs = np.arange(len(b1s))

    ax1.plot(xs, bpcs, marker="D", color=COLORS["ternary_rms8bit"], lw=2.0, markersize=6.8, label="Val BPC (lr=0.03)")
    for i, val in enumerate(bpcs):
        off = (-28, 3) if i == 3 else (0, 7)
        ax1.annotate(f"{val:.4f}", xy=(i, val), xytext=off, textcoords="offset points", ha="center", fontsize=7.6, color=COLORS["ternary_rms8bit"], fontweight="bold")

    m_run = beta1_sum["matched_run"]
    ax1.scatter([2], [m_run["best_val_bpc"]], marker="X", s=80, color="#333333", zorder=5, label=f"Flip-matched lr=0.06 ({m_run['best_val_bpc']:.4f})")
    ax1.annotate("lr=0.06 (β1=0.9)\n2.0053", xy=(2, m_run["best_val_bpc"]), xytext=(1.35, 2.04), fontsize=7.3, color="#333333", arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xs, urms, marker="o", ls="--", color=COLORS["bf16_adam8bit"], lw=1.6, markersize=5.5, label="Measured Update RMS")
    theo = [math.sqrt((1.0 - b) / (1.0 + b)) for b in b1s]
    ax1_r.plot(xs, theo, ls=":", color="#009E73", lw=1.5, label="Theory √((1−β1)/(1+β1))")
    ax1_r.set_ylabel("Update RMS (step 2500)", color=COLORS["bf16_adam8bit"])
    ax1_r.set_ylim(0.0, 1.15)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"β1={b:g}" for b in b1s])
    ax1.set_ylim(1.66, 2.42)
    ax1.set_ylabel("Validation BPC (↓ better)")
    ax1.set_title("(a) Double-Integration Damping: β1 Sweep & Matched-LR")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=6.9, frameon=True)

    # Panel (b): Per-step training loss trajectories (moving average + spike envelope) on medium s42
    by_mode_s42 = {r["mode"]: r for r in med_ms if r["seed"] == 42}
    trace_specs = [
        ("bf16_adamw", "BF16 + AdamW (8e-4)", COLORS["bf16_adamw"], "--"),
        ("bf16_adam8bit", "BF16 + 8-bit Adam (4e-4)", COLORS["bf16_adam8bit"], "-."),
        ("ternary_rms8bit", "TernaryRMS8bit (0.03)", COLORS["ternary_rms8bit"], "-"),
    ]
    win = 50
    kernel = np.ones(win) / win
    for mode, label, col, ls in trace_specs:
        tr = by_mode_s42[mode]["step_trace"]
        steps = np.asarray(tr["step"], dtype=np.float64)
        losses = np.asarray(tr["train_loss"], dtype=np.float64)
        smooth = np.convolve(losses, kernel, mode="valid")
        ax2.plot(steps[win - 1 :], smooth, color=col, ls=ls, lw=1.7, label=label)
        ax2.plot(steps, losses, color=col, lw=0.4, alpha=0.18)

    ax2.set_xlabel("Training Step (medium 32.1M, seed 42)")
    ax2.set_ylabel("Per-Step Cross-Entropy Loss (50-step MA + raw)")
    ax2.set_title("(b) Per-Step Training Loss Stability")
    ax2.set_xlim(0, 2500)
    ax2.set_ylim(1.0, 2.6)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig5_mechanistic_traces")


def main() -> None:
    make_fig1_cifar()
    make_fig2_lm_pareto()
    make_fig3_diagnostic_and_curves()
    make_fig4_compute_pareto()
    make_fig5_mechanistic_traces()


if __name__ == "__main__":
    main()
