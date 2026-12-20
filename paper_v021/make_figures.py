#!/usr/bin/env python3
"""Generate clean publication-quality vector PDF and 300-DPI PNG figures for paper_v021."""

from __future__ import annotations

import json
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
        "legend.fontsize": 7.4,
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
    "bf16_adam8bit": "#0072B2",
    "bf16_adafactor": "#6A51A3",
    "ternary_rms8bit": "#D55E00",
    "triton": "#009E73",
    "triton_int8": "#005A8D",
    "det_rne": "#1B9E77",
    "z20": "#56B4E9",
    "ortho": "#CC79A7",
    "sparse24": "#A63603",
    "hyst": "#7F7F7F",
    "autoflip": "#8C564B",
    "gate": "#BCBD22",
}


def load_json(rel: str):
    return json.loads((REPO_ROOT / rel).read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{pdf,png}}")


def make_fig1_vram_speed_pareto() -> None:
    audit = load_json("results/v0_21_nextgen_ternary/tier1/systems_audit.json")
    t2_audit = load_json("results/v0_21_nextgen_ternary/tier2/tier2_audit.json")
    rows = audit["training_timings_and_nvml"]
    t2_rows = t2_audit["timings"]["interleaved_steps"]
    batches = [4, 8, 16, 32]
    series_meta = [
        ("bf16_adamw", "BF16+AdamW (12.00 B/p)", COLORS["bf16_adamw"], "s", "--"),
        ("bf16_adafactor", "BF16+Adafactor+SR (2.01 B/p)", COLORS["bf16_adafactor"], "^", "-."),
        ("unified_1b_triton", "Unified-1B Triton (1.03 B/p)", COLORS["triton"], "o", "-"),
        ("unified_1b_triton_int8ckpt", "Unified-1B Triton + INT8 Ckpt", COLORS["triton_int8"], "D", "-"),
    ]
    by_key = {(r["label"], r["batch_size"]): r for r in rows}
    t2_by_key = {(r["label"], r["batch_size"]): r for r in t2_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    for label, name, col, marker, ls in series_meta:
        ys_mem = [by_key[(label, b)]["peak_alloc_mib"] for b in batches]
        ys_ratio = [t2_by_key[(label, b)]["speed_ratio_vs_adamw"] for b in batches]
        ax1.plot(batches, ys_mem, color=col, marker=marker, ls=ls, lw=1.8, ms=6.0, label=name)
        ax2.plot(batches, ys_ratio, color=col, marker=marker, ls=ls, lw=1.8, ms=6.0, label=name)

    bf32 = by_key[("bf16_adamw", 32)]["peak_alloc_mib"]
    i8_32 = by_key[("unified_1b_triton_int8ckpt", 32)]["peak_alloc_mib"]
    nv_bf32 = by_key[("bf16_adamw", 32)]["nvml_proc_mib"]
    nv_i8_32 = by_key[("unified_1b_triton_int8ckpt", 32)]["nvml_proc_mib"]
    ax1.annotate(
        f"B=32: {i8_32:.1f} vs {bf32:.1f} MiB Alloc\n(NVML: {nv_i8_32:.0f} vs {nv_bf32:.0f} MiB, -45.3%)",
        xy=(32, i8_32),
        xytext=(13.5, 290),
        fontsize=7.4,
        fontweight="bold",
        color=COLORS["triton_int8"],
        arrowprops=dict(arrowstyle="->", color=COLORS["triton_int8"], lw=1.0),
    )

    ax1.set_xticks(batches)
    ax1.set_xlabel("Micro-batch size $B$ ($T=512$, medium 32.1M)")
    ax1.set_ylabel("Peak PyTorch Allocated Memory (MiB)")
    ax1.set_title("(a) Peak Allocated VRAM Across Batch Sizes")
    ax1.set_ylim(0, 1420)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax2.axhline(1.20, color="#666666", ls="--", lw=1.0, alpha=0.8)
    ax2.text(20.0, 1.208, "1.20x reference", fontsize=7.5, color="#555555")
    ax2.axhline(1.00, color=COLORS["bf16_adamw"], ls=":", lw=1.0, alpha=0.7)
    ax2.set_xticks(batches)
    ax2.set_xlabel("Micro-batch size $B$ ($T=512$, medium 32.1M)")
    ax2.set_ylabel("Interleaved Median Step Ratio vs. BF16+AdamW")
    ax2.set_title("(b) Interleaved 5-Round Step Ratio vs. BF16+AdamW")
    ax2.set_ylim(0.95, 1.33)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_vram_speed_pareto")


def make_fig2_training_dynamics() -> None:
    t1_sum = load_json("results/v0_21_nextgen_ternary/tier1/tier1_summary.json")["multiseed_5"]
    t2_sum = load_json("results/v0_21_nextgen_ternary/tier2/tier2_summary.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): medium 2.5k curves (5-seed Unified-1B + causal isolation controls)
    med_seeds = [
        load_json("results/v0_21_nextgen_ternary/P_med_adafactor_z15_triton_s42.json"),
        load_json("results/v0_21_nextgen_ternary/P_med_adafactor_z15_triton_s0.json"),
        load_json("results/v0_21_nextgen_ternary/P_med_adafactor_z15_triton_s1.json"),
        load_json("results/v0_21_nextgen_ternary/tier1/T1_med_unified_triton_s2.json"),
        load_json("results/v0_21_nextgen_ternary/tier1/T1_med_unified_triton_s3.json"),
    ]
    steps_m = [h["step"] for h in med_seeds[0]["history"] if h["step"] > 0]
    bpc_mat = np.array([[h["val_bpc"] for h in r["history"] if h["step"] > 0] for r in med_seeds])
    mean_m = bpc_mat.mean(axis=0)
    std_m = bpc_mat.std(axis=0, ddof=1)
    ax1.plot(
        steps_m,
        mean_m,
        color=COLORS["triton"],
        lw=2.1,
        marker="o",
        ms=4.8,
        label=f"Unified-1B Triton (5-seed, {t1_sum['unified_1b_triton']['val_mean']:.4f})",
    )
    ax1.fill_between(steps_m, mean_m - std_m, mean_m + std_m, color=COLORS["triton"], alpha=0.18)

    other_med = [
        (
            "results/v0_21_nextgen_ternary/P_med_adafactor_z15_triton_int8ckpt_s42.json",
            "Unified-1B + INT8 Ckpt (s42, 1.7410)",
            COLORS["triton_int8"],
            "D",
            "-.",
        ),
        (
            "results/v0_21_nextgen_ternary/tier2/T2_med_fp32_adafactor_lr4e-4_s42.json",
            f"FP32+Adafactor (4.01 B/p, s42, {t2_sum['causal_controls_s42']['fp32_adafactor_best_lr']['val_bpc']:.4f})",
            COLORS["bf16_adam8bit"],
            "s",
            "-",
        ),
        (
            "results/v0_21_nextgen_ternary/tier2/T2_med_int8_fixedpoint_z15_s42.json",
            f"Int8-FixedPoint (1.03 B/p, s42, {t2_sum['causal_controls_s42']['int8_fixedpoint_z15']['val_bpc']:.4f})",
            COLORS["ortho"],
            "v",
            ":",
        ),
        (
            "results/v0_21_nextgen_ternary/tier1/T1_med_bf16_adafactor_lr4e-4_s42.json",
            f"BF16+Adafactor+SR (3-seed mean {t2_sum['bf16_adafactor_3seed']['val_mean']:.4f})",
            COLORS["bf16_adafactor"],
            "^",
            "--",
        ),
        (
            "results/v0_21_nextgen_ternary/S3_med_sparse24_z15_lr0.03.json",
            "Sparse 2:4 ED (1.333 bpw, s42, 1.9800)",
            COLORS["sparse24"],
            "P",
            "--",
        ),
    ]
    for rel, lbl, col, mk, ls in other_med:
        d = load_json(rel)
        xs = [h["step"] for h in d["history"] if h["step"] > 0]
        ys = [h["val_bpc"] for h in d["history"] if h["step"] > 0]
        ax1.plot(xs, ys, color=col, lw=1.6, ls=ls, marker=mk, ms=4.5, label=lbl)

    adamw_5m = t1_sum["bf16_adamw"]["val_mean"]
    trms_5m = t1_sum["ternary_rms8bit"]["val_mean"]
    ax1.axhline(adamw_5m, color=COLORS["bf16_adamw"], ls=":", lw=1.2)
    ax1.text(530, adamw_5m + 0.015, f"BF16+AdamW (5-seed, {adamw_5m:.4f})", fontsize=7.2, color=COLORS["bf16_adamw"])
    ax1.axhline(trms_5m, color=COLORS["ternary_rms8bit"], ls=":", lw=1.2)
    ax1.text(530, trms_5m - 0.048, f"Ternary+RMS8 (5-seed, {trms_5m:.4f})", fontsize=7.2, color=COLORS["ternary_rms8bit"])

    ax1.set_xlabel("Training Step ($B=8, T=512$)")
    ax1.set_ylabel("Validation BPC")
    ax1.set_title("(a) Medium (32.1M) 2.5k Trajectories & Causal Controls")
    ax1.set_ylim(1.66, 2.82)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (b): small 10k curves (Triton dense vs Triton Sparse 2:4 + negative heuristics)
    small_arms = [
        ("tier2/T2_small_unified_triton_10k_s42", "Unified-1B Triton z=1.5 (1.5616)", COLORS["triton"], "o", "-"),
        (
            "S1_small_adafactor_z15_hyst015_lr0.03",
            "Hysteresis delta=0.15 (freezes at 5k)",
            COLORS["hyst"],
            "s",
            "--",
        ),
        ("S1_small_adafactor_z15_autoflip", "AutoFlip [5e-5, 2.5e-3] (1.8532)", COLORS["autoflip"], "^", "-."),
        ("S1_small_adafactor_z15_gate03_lr0.03", "Sign-Gate gamma=0.3 (best 2.0346)", COLORS["gate"], "v", ":"),
        ("S3_small_sparse24_z15_lr0.03", "Sparse 2:4 ED Triton (1.6977)", COLORS["sparse24"], "P", "--"),
    ]
    for aid, lbl, col, mk, ls in small_arms:
        d = load_json(f"results/v0_21_nextgen_ternary/{aid}.json")
        xs = [h["step"] for h in d["history"] if h["step"] > 0]
        ys = [h["val_bpc"] for h in d["history"] if h["step"] > 0]
        ax2.plot(xs, ys, color=col, lw=1.7, ls=ls, marker=mk, ms=4.2, label=lbl)

    p3 = load_json("results/v0_20_lm_timr_v3/p3_10k_log_summary.json")["runs"]
    p3_by = {r["arm_id"]: r for r in p3}
    bf_10k = p3_by["P3_small_bf16_adamw_lin_10k_s42"]["final_val_bpc"]
    ax2.axhline(bf_10k, color=COLORS["bf16_adamw"], ls=":", lw=1.2)
    ax2.text(5600, bf_10k - 0.055, f"BF16+AdamW 10k ({bf_10k:.4f})", fontsize=7.3, color=COLORS["bf16_adamw"])

    ax2.annotate(
        "Step 4k lead: 1.6797\n(flip=0 from step 5k)",
        xy=(4000, 1.6797),
        xytext=(1500, 1.56),
        fontsize=7.3,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
    )

    ax2.set_xlabel("Training Step ($B=8, T=512$, 40.96M tokens)")
    ax2.set_ylabel("Validation BPC")
    ax2.set_title("(b) Small (14.2M) 10k Horizon & Stabilizer Diagnostics")
    ax2.set_ylim(1.48, 3.05)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_training_dynamics")


def make_fig3_width_scaling() -> None:
    d2 = load_json("results/v0_19_lm_timr_revision/block_d2_summary.json")["runs"]
    d2_by = {r["arm_id"]: r for r in d2}
    lg = load_json("results/v0_20_lm_timr_v3/p1_large_sweep_summary.json")["runs"]
    lg_by = {r["arm_id"]: r for r in lg}
    p1 = load_json("results/v0_20_lm_timr_v3/p1_med_multiseed_summary.json")["aggregated"]
    p1_by = {r["mode"]: r for r in p1}
    t1_sum = load_json("results/v0_21_nextgen_ternary/tier1/tier1_summary.json")["multiseed_5"]

    sm_tr = load_json("results/v0_21_nextgen_ternary/tier1/T1_small_unified_triton_s42.json")
    lg_tr = load_json("results/v0_21_nextgen_ternary/tier1/T1_large_unified_triton_no_int8ckpt_s42.json")
    med_i8 = load_json("results/v0_21_nextgen_ternary/P_med_adafactor_z15_triton_int8ckpt_s42.json")
    lg_i8 = load_json("results/v0_21_nextgen_ternary/P_large_adafactor_z15_triton_int8ckpt_s42.json")

    fig, ax = plt.subplots(figsize=(7.8, 4.6))

    bf_pts = [
        (d2_by["D2_small_bf16_adamw"]["peak_alloc_mib"], d2_by["D2_small_bf16_adamw"]["final_val_bpc"], "small 14.2M"),
        (t1_sum["bf16_adamw"]["peak_alloc_mean"], t1_sum["bf16_adamw"]["val_mean"], "medium 32.1M (5s)"),
        (
            lg_by["P1_large_bf16_adamw_global_lr0.0004_s42"]["peak_alloc_mib"],
            lg_by["P1_large_bf16_adamw_global_lr0.0004_s42"]["final_val_bpc"],
            "large 84.9M",
        ),
    ]
    ax.plot(
        [p[0] for p in bf_pts],
        [p[1] for p in bf_pts],
        color=COLORS["bf16_adamw"],
        marker="s",
        ls="--",
        lw=1.6,
        ms=6.0,
        label="BF16+AdamW (12.00 B/p)",
    )
    for x, y, lbl in bf_pts:
        ax.annotate(f"AdamW\n({lbl})", xy=(x, y), xytext=(-14, 9), textcoords="offset points", fontsize=7.0, color=COLORS["bf16_adamw"])

    a8_pts = [
        (d2_by["D2_small_bf16_adam8bit"]["peak_alloc_mib"], d2_by["D2_small_bf16_adam8bit"]["final_val_bpc"]),
        (p1_by["bf16_adam8bit"]["peak_alloc_mean"], p1_by["bf16_adam8bit"]["val_bpc_mean"]),
        (
            lg_by["P1_large_bf16_adam8bit_per_layer_lr0.0004_s42"]["peak_alloc_mib"],
            lg_by["P1_large_bf16_adam8bit_per_layer_lr0.0004_s42"]["final_val_bpc"],
        ),
    ]
    ax.plot(
        [p[0] for p in a8_pts],
        [p[1] for p in a8_pts],
        color=COLORS["bf16_adam8bit"],
        marker="^",
        ls="-.",
        lw=1.6,
        ms=6.0,
        label="BF16+8bit Adam (4.03 B/p)",
    )

    rms_pts = [
        (d2_by["D2_small_ternary_rms8bit"]["peak_alloc_mib"], d2_by["D2_small_ternary_rms8bit"]["final_val_bpc"]),
        (t1_sum["ternary_rms8bit"]["peak_alloc_mean"], t1_sum["ternary_rms8bit"]["val_mean"]),
        (d2_by["D2_w640_ternary_rms8bit"]["peak_alloc_mib"], d2_by["D2_w640_ternary_rms8bit"]["final_val_bpc"]),
        (d2_by["D2_large_ternary_rms8bit"]["peak_alloc_mib"], d2_by["D2_large_ternary_rms8bit"]["final_val_bpc"]),
    ]
    ax.plot(
        [p[0] for p in rms_pts],
        [p[1] for p in rms_pts],
        color=COLORS["ternary_rms8bit"],
        marker="o",
        ls=":",
        lw=1.7,
        ms=5.8,
        label="TernaryRMS8bit (2.24 B/p)",
    )

    # Complete 3-width Unified-1B Triton (BF16 boundary ckpt)
    u1b_pts = [
        (sm_tr["peak_alloc_mib"], sm_tr["final_val_bpc"], "small 14.2M"),
        (t1_sum["unified_1b_triton"]["peak_alloc_mean"], t1_sum["unified_1b_triton"]["val_mean"], "medium 32.1M (5s)"),
        (lg_tr["peak_alloc_mib"], lg_tr["final_val_bpc"], "large 84.9M"),
    ]
    ax.plot(
        [p[0] for p in u1b_pts],
        [p[1] for p in u1b_pts],
        color=COLORS["triton"],
        marker="*",
        ls="-",
        lw=2.1,
        ms=8.5,
        label="Unified-1B Triton (1.02-1.04 B/p)",
    )
    ax.annotate(
        f"Unified-1B small\n({sm_tr['peak_alloc_mib']:.1f} MiB, {sm_tr['final_val_bpc']:.4f})",
        xy=u1b_pts[0][:2],
        xytext=(6, 10),
        textcoords="offset points",
        fontsize=7.2,
        color=COLORS["triton"],
    )
    ax.annotate(
        f"Unified-1B large\n({lg_tr['peak_alloc_mib']:.1f} MiB, {lg_tr['final_val_bpc']:.4f})",
        xy=u1b_pts[2][:2],
        xytext=(44, -14),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color=COLORS["triton"],
        arrowprops=dict(arrowstyle="->", color=COLORS["triton"], lw=0.9),
    )

    # Unified-1B Triton + INT8 boundary ckpt
    i8_pts = [
        (med_i8["peak_alloc_mib"], med_i8["final_val_bpc"]),
        (lg_i8["peak_alloc_mib"], lg_i8["final_val_bpc"]),
    ]
    ax.plot(
        [p[0] for p in i8_pts],
        [p[1] for p in i8_pts],
        color=COLORS["triton_int8"],
        marker="D",
        ls="-",
        lw=2.0,
        ms=6.5,
        label="Unified-1B Triton + INT8 Ckpt",
    )
    ax.annotate(
        f"medium + INT8\n({med_i8['peak_alloc_mib']:.1f} MiB, {med_i8['final_val_bpc']:.4f})",
        xy=i8_pts[0],
        xytext=(-18, -32),
        textcoords="offset points",
        fontsize=7.2,
        color=COLORS["triton_int8"],
    )
    ax.annotate(
        f"large + INT8 ({lg_i8['peak_alloc_mib']:.1f} MiB, {lg_i8['final_val_bpc']:.4f})\n4.67x less VRAM than AdamW",
        xy=i8_pts[1],
        xytext=(-84, -34),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color=COLORS["triton_int8"],
        arrowprops=dict(arrowstyle="->", color=COLORS["triton_int8"], lw=0.9),
    )

    ax.set_xscale("log")
    ax.set_xticks([200, 300, 450, 700, 1100, 1600])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Peak PyTorch Allocated Memory (MiB, log scale)")
    ax.set_ylabel("Validation BPC at 2,500 Steps (10.24M tokens)")
    ax.set_title("Width Scaling Pareto: Peak Allocated VRAM vs. Validation BPC (14.2M to 84.9M)")
    ax.set_ylim(1.62, 2.02)
    ax.set_xlim(165, 1950)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig3_width_scaling")


def make_fig4_sparse24_inference() -> None:
    audit = load_json("results/v0_21_nextgen_ternary/tier1/systems_audit.json")
    sp_rows = audit["sparse24_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): 5-trial repeated B=8 end-to-end forward latency (median + IQR)
    sizes = [r["size"] for r in sp_rows]
    x = np.arange(len(sizes))
    w = 0.25

    bf16_5t = [r["latency"]["8"]["bf16_med_ms"] for r in sp_rows]
    sp24_5t = [r["latency"]["8"]["sparse24_med_ms"] for r in sp_rows]
    sp24_iqr = [r["latency"]["8"]["sparse24_iqr_ms"] for r in sp_rows]
    dtern_5t = [r["latency"]["8"]["dense_ternary_med_ms"] for r in sp_rows]

    b_bf = ax1.bar(x - w, bf16_5t, width=w, color=COLORS["bf16_adamw"], alpha=0.88, label="Dense BF16 (5-trial med)")
    b_sp = ax1.bar(
        x,
        sp24_5t,
        yerr=sp24_iqr,
        capsize=4,
        width=w,
        color=COLORS["sparse24"],
        label="2:4 Semi-Structured (5-trial med +/- IQR)",
    )
    b_dt = ax1.bar(x + w, dtern_5t, width=w, color=COLORS["triton"], label="Dense 1-Byte Triton (5-trial med)")

    for idx, bars in enumerate((b_bf, b_sp, b_dt)):
        for j, bar in enumerate(bars):
            h = bar.get_height()
            extra = sp24_iqr[j] if idx == 1 else 0.0
            ax1.text(bar.get_x() + bar.get_width() / 2, h + extra + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s} ({'32.1M' if s == 'medium' else '84.9M'})" for s in sizes])
    ax1.set_ylabel("End-to-End Forward Latency (ms, $B=8, T=512$)")
    ax1.set_title("(a) 5-Trial Forward Inference Latency ($B=8$, RTX A2000)")
    ax1.set_ylim(0, 178)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (b): Linear weight footprint across the 3 deployment representations
    disk_mb = [r["disk_sparse_weights_mib"] for r in sp_rows]
    rt_mb = [r["runtime_bf16_sparse_mib"] for r in sp_rows]
    dense_mb = [r["dense_bf16_mib"] for r in sp_rows]

    b1 = ax2.bar(x - w, disk_mb, width=w, color=COLORS["triton_int8"], label="Disk 2:4 Base-33 Weights (1.333 bpw; +alpha: 5.3 / 13.9)")
    b2 = ax2.bar(x, rt_mb, width=w, color=COLORS["sparse24"], label="Runtime BF16 Semi-Structured (1.125 B/p)")
    b3 = ax2.bar(x + w, dense_mb, width=w, color=COLORS["bf16_adamw"], alpha=0.85, label="Dense BF16 Linear Weights (2.000 B/p)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s} ({'32.1M' if s == 'medium' else '84.9M'})" for s in sizes])
    ax2.set_ylabel("Linear Weight Memory (MiB)")
    ax2.set_title("(b) Checkpoint Storage vs. Runtime Execution Footprint")
    ax2.set_ylim(0, 190)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_sparse24_inference")


def main() -> None:
    make_fig1_vram_speed_pareto()
    make_fig2_training_dynamics()
    make_fig3_width_scaling()
    make_fig4_sparse24_inference()


if __name__ == "__main__":
    main()
