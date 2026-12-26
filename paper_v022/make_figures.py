#!/usr/bin/env python3
"""Generate publication-quality vector PDF and 300-DPI PNG figures for paper_v022."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"
RES_DIR = REPO_ROOT / "results" / "v0_22_iso_vram"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.3,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

# Okabe-Ito colorblind-safe palette
C = {
    "adamw": "#2B2B2B",
    "ste": "#D55E00",
    "u1b_eq": "#E69F00",
    "bf16_af": "#6A51A3",
    "u1b": "#009E73",
    "u1b_micro": "#005A8D",
    "u1b_old": "#CC79A7",
    "gray": "#7F7F7F",
}


def load_json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{pdf,png}}")


def make_fig1_vram_capacity_frontier() -> None:
    probe = load_json("results/v0_22_iso_vram/phase0_vram_probe.json")
    bf = probe["best_fits"]
    caps = [512, 1024, 2048, 4096, 7300]

    series = [
        ("bf16_adamw", "BF16+AdamW (12.0 B/p)", C["adamw"], "s", "--"),
        ("ternary_ste_adamw", "Ternary STE+AdamW (12.0 B/p)", C["ste"], "x", ":"),
        ("bf16_adafactor", "BF16+Adafactor+SR (2.0 B/p)", C["bf16_af"], "^", "-."),
        ("unified_1b", "Unified-1B (1.01 B/p, B=8)", C["u1b"], "o", "-"),
        ("unified_1b_micro2", "Unified-1B (B_micro=2x4)", C["u1b_micro"], "D", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.22, 1.0]})

    for key, label, col, marker, ls in series:
        xs, ys = [], []
        for cap in caps:
            row = bf[key].get(str(cap))
            if row is not None:
                xs.append(cap)
                ys.append(row["n_linear_params"] / 1e6)
        ax1.plot(xs, ys, color=col, marker=marker, ls=ls, lw=1.9, ms=6.0, label=label)

    p_aw = bf["bf16_adamw"]["7300"]["n_linear_params"] / 1e6
    p_u1 = bf["unified_1b"]["7300"]["n_linear_params"] / 1e6
    p_um = bf["unified_1b_micro2"]["7300"]["n_linear_params"] / 1e6
    ax1.annotate(
        f"6.02B ({p_um / p_aw:.1f}x)",
        xy=(7300, p_um),
        xytext=(4150, 8600),
        fontsize=7.6,
        fontweight="bold",
        color=C["u1b_micro"],
        arrowprops=dict(arrowstyle="->", color=C["u1b_micro"], lw=0.9),
    )
    ax1.annotate(
        f"5.32B ({p_u1 / p_aw:.1f}x)",
        xy=(7300, p_u1),
        xytext=(3300, 4400),
        fontsize=7.3,
        color=C["u1b"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=C["u1b"], lw=0.8),
    )
    ax1.annotate(
        "357M\n(AdamW = STE)",
        xy=(7300, p_aw),
        xytext=(4850, 125),
        fontsize=7.2,
        color=C["adamw"],
        arrowprops=dict(arrowstyle="->", color=C["adamw"], lw=0.8),
    )

    ax1.set_yscale("log")
    ax1.set_xscale("log")
    ax1.set_xticks(caps)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xticklabels(["512", "1024", "2048", "4096", "7300"])
    ax1.set_yticks([30, 100, 300, 1000, 3000, 6000])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_yticklabels(["30M", "100M", "300M", "1B", "3B", "6B"])
    ax1.set_ylim(25, 13500)
    ax1.set_xlim(460, 8600)
    ax1.set_xlabel("GPU Training Memory Cap (MiB, verified NVML <= cap)")
    ax1.set_ylabel("Max-Fitting Linear Parameters (log scale)")
    ax1.set_title("(a) Byte-Level (V=256) Training Capacity Frontier")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): V=32,000 capacity comparison at 850 MiB and 7,300 MiB
    s3_probe = load_json("results/v0_22_iso_vram/stage3_v32k_probe.json")["results"]
    def best_under(mode: str, cap: float) -> float:
        vals = [
            r["n_linear_params"] / 1e6
            for r in s3_probe
            if r["mode"] == mode and r.get("status") == "ok" and float(r["nvml_proc_mib"]) <= cap
        ]
        return max(vals)

    aw_850 = best_under("bf16_adamw", 850.0)
    af_850 = best_under("bf16_adafactor", 850.0)
    u1_850 = best_under("unified_1b", 850.0)

    aw_7300 = bf["v32k_bf16_adamw"]["7300"]["n_linear_params"] / 1e6
    af_7300 = bf["v32k_bf16_adafactor_tied"]["7300"]["n_linear_params"] / 1e6
    u1_7300 = bf["v32k_unified_1b_tied"]["7300"]["n_linear_params"] / 1e6

    groups = ["850 MiB Tier\n(tied embeddings)", "7,300 MiB Tier\n(full 8 GiB GPU)"]
    x = np.arange(len(groups))
    w = 0.25

    bars_aw = [aw_850, aw_7300]
    bars_af = [af_850, af_7300]
    bars_u1 = [u1_850, u1_7300]

    b1 = ax2.bar(x - w, bars_aw, width=w, color=C["adamw"], label="BF16+AdamW")
    b2 = ax2.bar(x, bars_af, width=w, color=C["bf16_af"], label="BF16+AF+SR (tied-AF)")
    b3 = ax2.bar(x + w, bars_u1, width=w, color=C["u1b"], label="Unified-1B (tied-AF)")

    for bars, fmt_fn in (
        (b1, lambda v: f"{v:.1f}M"),
        (b2, lambda v: f"{v/1000:.2f}B" if v >= 1000 else f"{v:.1f}M"),
        (b3, lambda v: f"{v/1000:.2f}B" if v >= 1000 else f"{v:.1f}M"),
    ):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.14,
                fmt_fn(val),
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax2.text(0 + w, u1_850 * 1.80, f"{u1_850/aw_850:.1f}x", ha="center", fontsize=7.6, fontweight="bold", color=C["u1b"])
    ax2.text(1 + w, u1_7300 * 1.80, f"{u1_7300/aw_7300:.1f}x", ha="center", fontsize=7.6, fontweight="bold", color=C["u1b"])

    ax2.set_yscale("log")
    ax2.set_ylim(2, 22000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_yticks([5, 20, 100, 500, 2000, 6000])
    ax2.set_yticklabels(["5M", "20M", "100M", "500M", "2B", "6B"])
    ax2.set_ylabel("Max-Fitting Linear Parameters (log scale)")
    ax2.set_title("(b) Subword Vocabulary (V=32,000) Capacity")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_vram_capacity_frontier")


def make_fig2_iso_vram_scaling_enwik8() -> None:
    s1 = load_json("results/v0_22_iso_vram/stage1_3seed_stats.json")
    s2 = {r["name"]: r for r in load_json("results/v0_22_iso_vram/stage2_nvml_audit.json")["results"]}

    order = [
        ("ternary_ste_14m", "Ternary STE\n14.2M", C["ste"]),
        ("unified_1b_eq_14m", "Unified-1B\neq. 14.2M", C["u1b_eq"]),
        ("bf16_adamw_14m", "BF16+AdamW\n14.2M", C["adamw"]),
        ("bf16_adafactor_85m", "BF16+AF+SR\n84.9M", C["bf16_af"]),
        ("unified_1b_max_117m", "Unified-1B\n117.0M", C["u1b"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45), gridspec_kw={"width_ratios": [1.15, 1.05]})

    x = np.arange(len(order))
    w = 0.36
    val_m = [s1["groups"][k]["full_val_mean"] for k, _, _ in order]
    val_s = [s1["groups"][k]["full_val_std"] for k, _, _ in order]
    tst_m = [s1["groups"][k]["full_test_mean"] for k, _, _ in order]
    tst_s = [s1["groups"][k]["full_test_std"] for k, _, _ in order]
    cols = [c for _, _, c in order]

    bv = ax1.bar(x - w / 2, val_m, width=w, yerr=val_s, capsize=3, color=cols, alpha=0.92, edgecolor="white", label="Full 5M Val BPC")
    bt = ax1.bar(x + w / 2, tst_m, width=w, yerr=tst_s, capsize=3, color=cols, alpha=0.52, edgecolor=cols, hatch="//", label="Full 5M Test BPC")

    for i in range(len(order)):
        ax1.text(x[i] - w / 2, val_m[i] + val_s[i] + 0.005, f"{val_m[i]:.3f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
        ax1.text(x[i] + w / 2, tst_m[i] + tst_s[i] + 0.005, f"{tst_m[i]:.3f}", ha="center", va="bottom", fontsize=6.7, rotation=90)

    # Clean scale-up bracket between eq-param 14.2M (idx=1) and max-VRAM 117.0M (idx=4)
    ax1.annotate(
        "",
        xy=(4 - w / 2, 1.330),
        xytext=(1 - w / 2, 1.330),
        arrowprops=dict(arrowstyle="<->", color=C["u1b"], lw=1.25),
        zorder=5,
    )
    ax1.text(
        2.5 - w / 2, 1.312,
        "8.26x scale-up: -0.1295 val BPC (p=0.00042)",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=C["u1b"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C["u1b"], lw=0.6, alpha=0.95),
        zorder=6,
    )
    ax1.text(
        1.15, 1.630,
        "Net vs. AdamW 14.2M:\n-0.0904 val BPC (p=0.00314)",
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["adamw"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F4F4", edgecolor="#BBBBBB", lw=0.7),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.6)
    ax1.set_ylim(1.295, 1.665)
    ax1.set_ylabel("Bits per Character (BPC, lower is better)")
    ax1.set_title("(a) 640 MiB 3-Seed Confirmation (20k steps, enwik8)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): 3-Axis Pareto Frontier (Test BPC vs Host NVML RSS, annotated with deployed linear MB)
    p1c_aw = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_bf16_adamw_39m.json")
    p1c_ste = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_ternary_ste_39m.json")
    p1c_af = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_bf16_adafactor_223m.json")
    p1d_u1 = load_json("results/v0_22_iso_vram/phase1d/P1D_20k_1g_unified_1b_lr015_min001_sr_317m.json")
    p1e_u1_39 = load_json("results/v0_22_iso_vram/phase1e/P1E_20k_ref_unified_1b_lr015_39m.json")

    def dep_mib(n_lin: int, ternary: bool) -> float:
        return (n_lin * (0.2 if ternary else 2.0)) / (1024.0 * 1024.0)

    pts = [
        # (nvml_mib, test_bpc, n_lin, is_ternary, color, marker, label_text, dx, dy)
        (s2["640_bf16_adamw_14m"]["nvml_proc_mib"], s1["groups"]["bf16_adamw_14m"]["full_test_mean"], 14155776, False, C["adamw"], "s", "AdamW 14M\n(27 MiB)", -5, 0.011),
        (s2["640_ternary_ste_14m"]["nvml_proc_mib"], s1["groups"]["ternary_ste_14m"]["full_test_mean"], 14155776, True, C["ste"], "X", "STE 14M\n(2.7 MiB)", 18, -0.002),
        (s2["640_unified_1b_eq_14m"]["nvml_proc_mib"], s1["groups"]["unified_1b_eq_14m"]["full_test_mean"], 14155776, True, C["u1b_eq"], "o", "U1B 14M\n(2.7 MiB)", 16, 0.004),
        (s2["640_bf16_adafactor_85m"]["nvml_proc_mib"], s1["groups"]["bf16_adafactor_85m"]["full_test_mean"], 84934656, False, C["bf16_af"], "^", "AF+SR 85M\n(162 MiB)", -98, 0.018),
        (s2["640_unified_1b_117m"]["nvml_proc_mib"], s1["groups"]["unified_1b_max_117m"]["full_test_mean"], 116981760, True, C["u1b"], "o", "U1B 117M\n(22 MiB, 7.3x sm)", -42, -0.025),
        (s2["1024_bf16_adamw_40m"]["nvml_proc_mib"], p1c_aw["full_test_bpc"], 39813120, False, C["adamw"], "s", "AdamW 40M\n(76 MiB)", -140, 0.008),
        (s2["1024_ternary_ste_40m"]["nvml_proc_mib"], p1c_ste["full_test_bpc"], 39813120, True, C["ste"], "X", "STE 40M\n(7.6 MiB)", -135, 0.006),
        (s2["1024_unified_1b_eq_40m"]["nvml_proc_mib"], p1e_u1_39["full_test_bpc"], 39813120, True, C["u1b_eq"], "o", "U1B 40M\n(7.6 MiB)", 20, -0.004),
        (s2["1024_bf16_adafactor_223m"]["nvml_proc_mib"], p1c_af["full_test_bpc"], 222953472, False, C["bf16_af"], "^", "AF+SR 223M\n(425 MiB)", -152, -0.015),
        (s2["1024_unified_1b_317m"]["nvml_proc_mib"], p1d_u1["full_test_bpc"], 317194240, True, C["u1b"], "o", "U1B 317M\n(61 MiB, 7.0x sm)", -152, 0.012),
    ]

    for nv, tb, n_lin, is_t, col, mk, txt, dx, dy in pts:
        size = 38.0 + 0.55 * dep_mib(n_lin, is_t)
        ax2.scatter(nv, tb, s=size, color=col, marker=mk, alpha=0.88, edgecolor="white", linewidth=0.9, zorder=4)
        ax2.text(nv + dx, tb + dy, txt, fontsize=6.5, color=col, fontweight="bold" if is_t and n_lin > 100e6 else "normal",
                 va="center", ha="left")

    ax2.axvline(640, color="#888888", ls="--", lw=0.9, alpha=0.65)
    ax2.axvline(1024, color="#888888", ls="--", lw=0.9, alpha=0.65)
    ax2.text(640, 1.546, "640 MiB cap", fontsize=6.7, color="#666666", ha="right", rotation=90, va="top")
    ax2.text(1024, 1.546, "1,024 MiB cap", fontsize=6.7, color="#666666", ha="right", rotation=90, va="top")

    ax2.set_xlim(240, 1075)
    ax2.set_ylim(1.33, 1.555)
    ax2.set_xlabel("Verified Host NVML Process RSS (MiB)")
    ax2.set_ylabel("Full 5M Test BPC (lower is better)")
    ax2.set_title("(b) 3-Axis Pareto: VRAM x Quality x Deployed Size")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_iso_vram_scaling_enwik8")


def make_fig3_schedule_and_microbatch() -> None:
    p1c_aw = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_bf16_adamw_39m.json")
    p1c_ste = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_ternary_ste_39m.json")
    p1c_af = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_bf16_adafactor_223m.json")
    p1c_u1 = load_json("results/v0_22_iso_vram/phase1c/P1C_20k_1g_unified_1b_srrne_317m.json")
    p1d_u1 = load_json("results/v0_22_iso_vram/phase1d/P1D_20k_1g_unified_1b_lr015_min001_sr_317m.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    def traj(d: dict) -> tuple[list[float], list[float]]:
        hs = [h for h in d["history"] if h["step"] >= 2000]
        return [h["step"] / 1000.0 for h in hs], [h["val_bpc"] for h in hs]

    for d, lbl, col, ls, mk in (
        (p1c_ste, "Ternary STE 39.8M (full 1.500)", C["ste"], ":", "x"),
        (p1c_aw, "BF16+AdamW 39.8M (full 1.439)", C["adamw"], "--", "s"),
        (p1c_u1, "U1B 317M lr=0.03/0.1 SR->RNE (1.416)", C["u1b_old"], "-.", "v"),
        (p1d_u1, "U1B 317M lr=0.015/0.01 SR (1.405)", C["u1b"], "-", "o"),
        (p1c_af, "BF16+AF+SR 223M (full 1.373)", C["bf16_af"], "-.", "^"),
    ):
        xs, ys = traj(d)
        ax1.plot(xs, ys, color=col, ls=ls, marker=mk, lw=1.8, ms=4.2, label=lbl)

    # Annotate mid-schedule flip-noise recovery at step 6k
    y_old_6 = next(h["val_bpc"] for h in p1c_u1["history"] if h["step"] == 6000)
    y_new_6 = next(h["val_bpc"] for h in p1d_u1["history"] if h["step"] == 6000)
    ax1.annotate(
        f"-{y_old_6 - y_new_6:.3f} BPC\n(step 6k)",
        xy=(6.0, y_new_6),
        xytext=(7.6, 1.86),
        fontsize=7.3,
        fontweight="bold",
        color=C["u1b"],
        arrowprops=dict(arrowstyle="->", color=C["u1b"], lw=0.9),
    )

    ax1.set_xlabel("Training Step (thousands, 1,024 MiB tier)")
    ax1.set_ylabel("Strided Validation BPC")
    ax1.set_ylim(1.33, 2.15)
    ax1.set_xlim(1.5, 20.5)
    ax1.set_title("(a) Long-Horizon LR & Cooldown Schedule (20k steps)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): Idea B Det RNE freeze vs Pure SR recovery (622.9M, B_micro=2x4, 2.5k steps)
    mb_rne = load_json("results/v0_22_iso_vram/phase1a/P1A_1g_unified_1b_micro2_623m.json")
    mb_sr = load_json("results/v0_22_iso_vram/phase1b/P1B_1g_unified_1b_micro2_sr_623m.json")

    xs_r = [h["step"] for h in mb_rne["history"] if h["step"] >= 250]
    ys_r = [h["val_bpc"] for h in mb_rne["history"] if h["step"] >= 250]
    fl_r = [h["dynamics"]["flip_rate"] * 1e3 for h in mb_rne["history"] if h["step"] >= 250]

    xs_s = [h["step"] for h in mb_sr["history"] if h["step"] >= 250]
    ys_s = [h["val_bpc"] for h in mb_sr["history"] if h["step"] >= 250]
    fl_s = [h["dynamics"]["flip_rate"] * 1e3 for h in mb_sr["history"] if h["step"] >= 250]

    l1, = ax2.plot(xs_r, ys_r, color=C["ste"], ls="--", marker="s", lw=1.8, ms=4.5,
                   label=f"Det RNE (full val {mb_rne['full_val_bpc']:.4f})")
    l2, = ax2.plot(xs_s, ys_s, color=C["u1b"], ls="-", marker="o", lw=1.8, ms=4.5,
                   label=f"Pure SR (full val {mb_sr['full_val_bpc']:.4f})")
    ax2.set_xlabel("Training Step (622.9M, B_micro=2x4)")
    ax2.set_ylabel("Strided Validation BPC", color=C["adamw"])
    ax2.set_ylim(1.62, 3.20)
    ax2.set_title("(b) Fractional Micro-Batching: RNE Freeze vs. SR")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l3, = ax2r.plot(xs_r, fl_r, color=C["ste"], ls=":", alpha=0.65, lw=1.3, label="Det RNE flip rate (x1e-3)")
    l4, = ax2r.plot(xs_s, fl_s, color=C["u1b_micro"], ls="-.", alpha=0.75, lw=1.4, label="Pure SR flip rate (x1e-3)")
    ax2r.set_ylabel("Ternary Flip Rate (x 10^-3)", color=C["u1b_micro"])
    ax2r.tick_params(axis="y", labelcolor=C["u1b_micro"])
    ax2r.set_ylim(-0.08, 2.25)

    ax2.annotate(
        f"-{mb_rne['full_val_bpc'] - mb_sr['full_val_bpc']:.4f} BPC\n(Det RNE frozen at 0)",
        xy=(2500, ys_s[-1]),
        xytext=(1520, 2.53),
        fontsize=7.2,
        fontweight="bold",
        color=C["u1b"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C["u1b"], lw=0.6, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C["u1b"], lw=0.9),
    )

    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_schedule_and_microbatch")


def make_fig4_fineweb_32k_bpe() -> None:
    arms = [
        ("S3_unified_1b_eq_5m", "U1B eq. 4.8M (test 116.95)", C["u1b_eq"], ":", "v"),
        ("S3_unified_1b_117m", "U1B 117.0M (test 69.66)", C["u1b"], "-", "o"),
        ("S3_ternary_ste_5m", "STE 4.8M (test 66.39)", C["ste"], "--", "x"),
        ("S3_bf16_adafactor_60m", "BF16+AF+SR 59.5M (test 59.09)", C["bf16_af"], "-.", "^"),
        ("S3_bf16_adamw_5m", "BF16+AdamW 4.8M (test 54.18)", C["adamw"], "-", "s"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35))

    for aid, lbl, col, ls, mk in arms:
        d = load_json(f"results/v0_22_iso_vram/stage3_bpe/main/{aid}.json")
        hs = [h for h in d["history"] if h["step"] >= 2500]
        xs = [h["step"] / 1000.0 for h in hs]
        ys = [2.0 ** h["val_bpc"] for h in hs]
        ax1.plot(xs, ys, color=col, ls=ls, marker=mk, lw=1.75, ms=3.8, markevery=2, label=lbl)

    ax1.set_yscale("log")
    ax1.set_yticks([50, 70, 100, 150, 220])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylim(48, 280)
    ax1.set_xlim(1.5, 51.5)
    ax1.set_xlabel("Training Step (thousands, 204.8M BPE tok total)")
    ax1.set_ylabel("Validation Perplexity (log scale)")
    ax1.set_title("(a) FineWeb-Edu V=32k (850 MiB NVML, 50k steps)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): Decoupled lr_emb U-curve (1,000 steps, 6L/d256, K=4)
    af_pts = [
        (0.0012, "diag_bf16af_5m_lr0012_1k"),
        (0.008, "diag_bf16af_5m_emb008_1k"),
        (0.016, "diag_bf16af_5m_emb016_1k"),
        (0.032, "diag_bf16af_5m_emb032_1k"),
        (0.064, "diag_bf16af_5m_emb064_1k"),
    ]
    u1_pts = [
        (0.001, "diag_u1b_5m_lr03_aux001_1k"),
        (0.008, "diag_u1b_5m_emb008_1k"),
        (0.016, "diag_u1b_5m_emb016_1k"),
        (0.032, "diag_u1b_5m_emb032_1k"),
        (0.064, "diag_u1b_5m_emb064_1k"),
    ]
    aw_ref = load_json("results/v0_22_iso_vram/stage3_bpe/diag/diag_adamw_5m_1k.json")["final_val_bpc"]

    af_x = [p[0] for p in af_pts]
    af_y = [load_json(f"results/v0_22_iso_vram/stage3_bpe/diag/{p[1]}.json")["final_val_bpc"] for p in af_pts]
    u1_x = [p[0] for p in u1_pts]
    u1_y = [load_json(f"results/v0_22_iso_vram/stage3_bpe/diag/{p[1]}.json")["final_val_bpc"] for p in u1_pts]

    ax2.plot(af_x, af_y, color=C["bf16_af"], marker="^", lw=1.9, ms=6.2, label="BF16+AF+SR 4.8M (decoupled lr_emb)")
    ax2.plot(u1_x, u1_y, color=C["u1b"], marker="o", lw=1.9, ms=6.2, label="Unified-1B 4.8M (decoupled lr_emb)")
    ax2.axhline(aw_ref, color=C["adamw"], ls="--", lw=1.3, label=f"BF16+AdamW 4.8M ref ({aw_ref:.2f})")
    ax2.axvline(0.024, color=C["gray"], ls=":", lw=1.2, label="Selected 50k lr_emb = 0.024")

    ax2.set_xscale("log")
    ax2.set_xticks([0.001, 0.002, 0.008, 0.016, 0.032, 0.064])
    ax2.set_xticklabels(["1e-3", "2e-3", "8e-3", "1.6e-2", "3.2e-2", "6.4e-2"])
    ax2.set_ylim(7.55, 9.10)
    ax2.set_xlabel("Tied BF16+Adafactor Embedding LR (log scale)")
    ax2.set_ylabel("Validation Bits per Token (BPT, 1k steps)")
    ax2.set_title("(b) Decoupled Tied-Embedding LR U-Curve (K=4)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_fineweb_32k_bpe")


def main() -> None:
    make_fig1_vram_capacity_frontier()
    make_fig2_iso_vram_scaling_enwik8()
    make_fig3_schedule_and_microbatch()
    make_fig4_fineweb_32k_bpe()


if __name__ == "__main__":
    main()
