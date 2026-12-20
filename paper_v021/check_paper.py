#!/usr/bin/env python3
"""Verify paper_v021/main.tex consistency against references, figures, and Tier-1/Tier-2 JSON artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
RESULTS_DIR = REPO_ROOT / "results" / "v0_21_nextgen_ternary"
TIER1_DIR = RESULTS_DIR / "tier1"
TIER2_DIR = RESULTS_DIR / "tier2"


def main() -> int:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    errors: list[str] = []

    # 1. Pure ASCII, zero stray backticks, zero markdown bold
    for idx, line in enumerate(tex.splitlines(), 1):
        code_part = line.split("%", 1)[0]
        if any(ord(ch) >= 128 for ch in code_part):
            errors.append(f"Non-ASCII character at line {idx}: {line!r}")
        if "`" in code_part:
            errors.append(f"Stray backtick at line {idx}: {line!r}")
        if "**" in code_part:
            errors.append(f"Markdown bold '**' at line {idx}: {line!r}")

    # 2. Forbidden internal version / sprint / arm jargon
    forbidden = [r"\bv0\.19\b", r"\bv0\.20\b", r"\bv0\.21\b", r"\bSprint\b", r"\bTrack-3\b", r"\bT1_", r"\bT2_"]
    for pat in forbidden:
        m = re.search(pat, tex)
        if m:
            errors.append(f"Internal jargon matched {pat!r}: {m.group(0)!r}")

    # 3. BibTeX keys: all cited exist AND all bib entries are cited
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())

    missing_bib = cited_keys - bib_keys
    if missing_bib:
        errors.append(f"Cited keys missing from references.bib: {sorted(missing_bib)}")
    unused_bib = bib_keys - cited_keys
    if unused_bib:
        errors.append(f"Unused keys in references.bib: {sorted(unused_bib)}")

    # 4. Cross-references and labels
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Undefined \\ref targets: {sorted(missing_refs)}")

    # 5. All figures exist as both PDF and PNG and are included in main.tex
    expected_figs = [
        "figures/fig1_vram_speed_pareto",
        "figures/fig2_training_dynamics",
        "figures/fig3_width_scaling",
        "figures/fig4_sparse24_inference",
    ]
    for fig in expected_figs:
        if f"{fig}.pdf" not in tex:
            errors.append(f"Figure not included in main.tex: {fig}.pdf")
        for ext in (".pdf", ".png"):
            if not (PAPER_DIR / f"{fig}{ext}").exists():
                errors.append(f"Missing figure file: {fig}{ext}")

    # 6. Numeric verification against Tier-1 and Tier-2 authoritative JSON artifacts
    t1_sum = json.loads((TIER1_DIR / "tier1_summary.json").read_text())["multiseed_5"]
    t2_sum = json.loads((TIER2_DIR / "tier2_summary.json").read_text())
    t2_audit = json.loads((TIER2_DIR / "tier2_audit.json").read_text())
    sa = json.loads((TIER1_DIR / "systems_audit.json").read_text())

    def load_j(path: Path) -> dict:
        return json.loads(path.read_text())

    required_substrings = [
        # 5-seed means/stds & Tier-2 Holm/Welch statistics
        f"{t1_sum['unified_1b_triton']['val_mean']:.4f}",
        f"{t1_sum['unified_1b_triton']['val_std']:.4f}",
        f"{t1_sum['unified_1b_triton']['test_mean']:.4f}",
        f"{t1_sum['unified_1b_triton']['test_std']:.4f}",
        f"{t1_sum['bf16_adamw']['val_mean']:.4f}",
        f"{t1_sum['bf16_adamw']['val_std']:.4f}",
        f"{t1_sum['ternary_rms8bit']['val_mean']:.4f}",
        f"{t1_sum['ternary_rms8bit']['val_std']:.4f}",
        f"{t2_sum['bf16_adafactor_3seed']['val_mean']:.4f}",
        f"{t2_sum['bf16_adafactor_3seed']['val_std']:.4f}",
        f"{t2_sum['bf16_adafactor_3seed']['full_val_mean']:.4f}",
        f"{t2_sum['causal_controls_s42']['fp32_adafactor_best_lr']['val_bpc']:.4f}",
        f"{t2_sum['causal_controls_s42']['fp32_adafactor_best_lr']['full_val_bpc']:.4f}",
        f"{t2_sum['causal_controls_s42']['int8_fixedpoint_z15']['val_bpc']:.4f}",
        f"{t2_sum['causal_controls_s42']['int8_fixedpoint_z15']['full_val_bpc']:.4f}",
        f"{t2_sum['small_10k_triton']['val_bpc']:.4f}",
        f"{t2_sum['small_10k_triton']['full_val_bpc']:.4f}",
        f"{t2_sum['multiseed_stats']['u1b_vs_bf16_af_3s']['mean_diff']:.4f}",
        f"{t2_sum['sr_vs_rne_3seed']['full_val']['mean_diff']:.4f}",
        f"{t2_sum['multiseed_stats']['holm_paired_p']['u1b_vs_adamw']:.6f}",
        f"{t2_sum['multiseed_stats']['holm_paired_p']['u1b_vs_trms']:.6f}",
        f"{t2_sum['multiseed_stats']['holm_paired_p']['u1b_vs_bf16_af3']:.6f}",
        # Interleaved timing ratios from tier2_audit.json
        f"{[r for r in t2_audit['timings']['interleaved_steps'] if r['batch_size'] == 4 and r['label'] == 'unified_1b_triton'][0]['speed_ratio_vs_adamw']:.3f}",
        f"{[r for r in t2_audit['timings']['interleaved_steps'] if r['batch_size'] == 16 and r['label'] == 'unified_1b_triton'][0]['speed_ratio_vs_adamw']:.3f}",
        f"{[r for r in t2_audit['timings']['interleaved_steps'] if r['batch_size'] == 32 and r['label'] == 'unified_1b_triton_int8ckpt'][0]['speed_ratio_vs_adamw']:.3f}",
        # Accounting & single-run artifacts
        "1.0324",
        "1.0435",
        "1.0217",
        "2.0123",
        "2.2357",
        "4.0123",
        "406.74",
        "443.59",
        "938",
        "402",
        "1716",
        "956",
        f"{load_j(TIER1_DIR / 'T1_med_unified_triton_det_rne_s42.json')['best_val_bpc']:.4f}",
        f"{load_j(TIER2_DIR / 'T2_med_unified_triton_det_rne_s2.json')['best_val_bpc']:.4f}",
        f"{load_j(TIER2_DIR / 'T2_med_unified_triton_det_rne_s3.json')['best_val_bpc']:.4f}",
        f"{load_j(TIER1_DIR / 'T1_small_unified_triton_s42.json')['best_val_bpc']:.4f}",
        f"{load_j(TIER1_DIR / 'T1_large_unified_triton_no_int8ckpt_s42.json')['best_val_bpc']:.4f}",
        f"{load_j(RESULTS_DIR / 'P_large_adafactor_z15_triton_int8ckpt_s42.json')['best_val_bpc']:.4f}",
        f"{load_j(RESULTS_DIR / 'S3_small_sparse24_z15_lr0.03.json')['best_val_bpc']:.4f}",
        f"{load_j(RESULTS_DIR / 'S3_med_sparse24_z15_lr0.03.json')['best_val_bpc']:.4f}",
        f"{sa['sparse24_audit'][0]['disk_sparse_weights_mib']:.3f}",
    ]

    for s in required_substrings:
        if s not in tex:
            errors.append(f"Expected verified number missing from main.tex: {s!r}")

    if errors:
        print("FAILED check_paper.py:")
        for e in errors:
            print("  -", e)
        return 1

    print(
        f"PASSED check_paper.py: pure ASCII, {len(bib_keys)} BibTeX keys all cited, "
        f"{len(labels)} labels resolved, 4 figures present, and all Tier-1/Tier-2 JSON numbers verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
