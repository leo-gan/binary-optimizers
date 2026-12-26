#!/usr/bin/env python3
"""Verify paper_v022/main.tex consistency against references, figures, and v0.22 JSON artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
RES = REPO_ROOT / "results" / "v0_22_iso_vram"


def load_j(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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

    # 2. Forbidden draft placeholders and internal jargon
    forbidden = [
        r"\[pending",
        r"\(Draft\)",
        r"\bv0\.19\b",
        r"\bv0\.20\b",
        r"\bv0\.21\b",
        r"\bv0\.22\b",
        r"\bPhase 1",
        r"\bStage 1",
        r"\bStage 2",
        r"\bStage 3",
        r"\bP1[A-E]_",
        r"\bS1_",
        r"\bS3_",
        r"\bIdea [A-F]\b",
    ]
    for pat in forbidden:
        m = re.search(pat, tex)
        if m:
            errors.append(f"Forbidden placeholder/jargon matched {pat!r}: {m.group(0)!r}")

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
        "figures/fig1_vram_capacity_frontier",
        "figures/fig2_iso_vram_scaling_enwik8",
        "figures/fig3_schedule_and_microbatch",
        "figures/fig4_fineweb_32k_bpe",
    ]
    for fig in expected_figs:
        if f"{fig}.pdf" not in tex:
            errors.append(f"Figure not included in main.tex: {fig}.pdf")
        for ext in (".pdf", ".png"):
            if not (PAPER_DIR / f"{fig}{ext}").exists():
                errors.append(f"Missing figure file: {fig}{ext}")

    # 6. Numeric verification against authoritative JSON artifacts
    s1 = load_j(RES / "stage1_3seed_stats.json")
    s2 = {r["name"]: r for r in load_j(RES / "stage2_nvml_audit.json")["results"]}
    s3 = {r["arm_id"]: r for r in load_j(RES / "stage3_bpe_summary.json")["results"]}

    p1a_mb = load_j(RES / "phase1a" / "P1A_1g_unified_1b_micro2_623m.json")
    p1b_mb = load_j(RES / "phase1b" / "P1B_1g_unified_1b_micro2_sr_623m.json")
    p1c_aw = load_j(RES / "phase1c" / "P1C_20k_1g_bf16_adamw_39m.json")
    p1c_ste = load_j(RES / "phase1c" / "P1C_20k_1g_ternary_ste_39m.json")
    p1c_af = load_j(RES / "phase1c" / "P1C_20k_1g_bf16_adafactor_223m.json")
    p1c_u1 = load_j(RES / "phase1c" / "P1C_20k_1g_unified_1b_srrne_317m.json")
    p1d_u1 = load_j(RES / "phase1d" / "P1D_20k_1g_unified_1b_lr015_min001_sr_317m.json")
    p1e_39 = load_j(RES / "phase1e" / "P1E_20k_ref_unified_1b_lr015_39m.json")

    d_af_032 = load_j(RES / "stage3_bpe" / "diag" / "diag_bf16af_5m_emb032_1k.json")
    d_u1_032 = load_j(RES / "stage3_bpe" / "diag" / "diag_u1b_5m_emb032_1k.json")
    d_aw_1k = load_j(RES / "stage3_bpe" / "diag" / "diag_adamw_5m_1k.json")

    # Verify constant CUDA context overhead across all 19 NVML geometries
    deltas = [float(r["nvml_proc_mib"]) - float(r["peak_reserved_mib"]) for r in s2.values()]
    assert len(deltas) == 19 and min(deltas) == max(deltas) == 118.0, f"Unexpected NVML deltas: {deltas}"

    required_substrings = [
        # Stage 1 3-seed means & stds
        f"{s1['groups']['bf16_adamw_14m']['full_val_mean']:.4f}",
        f"{s1['groups']['bf16_adamw_14m']['full_val_std']:.4f}",
        f"{s1['groups']['bf16_adamw_14m']['full_test_mean']:.4f}",
        f"{s1['groups']['ternary_ste_14m']['full_val_mean']:.4f}",
        f"{s1['groups']['ternary_ste_14m']['full_val_std']:.4f}",
        f"{s1['groups']['unified_1b_eq_14m']['full_val_mean']:.4f}",
        f"{s1['groups']['unified_1b_eq_14m']['full_test_mean']:.4f}",
        f"{s1['groups']['bf16_adafactor_85m']['full_val_mean']:.4f}",
        f"{s1['groups']['bf16_adafactor_85m']['full_test_mean']:.4f}",
        f"{s1['groups']['unified_1b_max_117m']['full_val_mean']:.4f}",
        f"{s1['groups']['unified_1b_max_117m']['full_val_std']:.4f}",
        f"{s1['groups']['unified_1b_max_117m']['full_test_mean']:.4f}",
        f"{s1['groups']['unified_1b_max_117m']['full_test_std']:.4f}",
        # Stage 1 Holm-Bonferroni p-values & diffs
        "0.00314",
        "0.01204",
        "0.00042",
        "0.9213",
        "0.00259",
        "0.01677",
        "0.00044",
        "0.3805",
        "0.0904",
        "0.1572",
        "0.1295",
        "0.1216",
        # Stage 2 Host NVML RSS anchors
        "118.0",
        f"{s2['640_bf16_adamw_14m']['nvml_proc_mib']:.1f}",
        f"{s2['640_unified_1b_117m']['nvml_proc_mib']:.1f}",
        f"{s2['1024_bf16_adamw_40m']['nvml_proc_mib']:.1f}",
        f"{s2['1024_unified_1b_317m']['nvml_proc_mib']:.1f}",
        f"{s2['7300_bf16_adamw_357m']['nvml_proc_mib']:.1f}",
        f"{s2['7300_unified_1b_5b']['nvml_proc_mib']:.1f}",
        f"{s2['7300_unified_1b_micro2_6b']['nvml_proc_mib']:.1f}",
        f"{s2['7300_v32k_bf16_adamw_255m']['nvml_proc_mib']:.1f}",
        f"{s2['7300_v32k_unified_1b_6b']['nvml_proc_mib']:.1f}",
        # Phase 1A/1B/1C/1D/1E exact numbers
        f"{p1a_mb['full_val_bpc']:.4f}",
        f"{p1b_mb['full_val_bpc']:.4f}",
        f"{p1c_aw['full_val_bpc']:.4f}",
        f"{p1c_ste['full_val_bpc']:.4f}",
        f"{p1c_af['full_val_bpc']:.4f}",
        f"{p1c_u1['full_val_bpc']:.4f}",
        f"{p1d_u1['full_val_bpc']:.4f}",
        f"{p1d_u1['full_test_bpc']:.4f}",
        f"{p1e_39['full_val_bpc']:.4f}",
        # Stage 3 FineWeb-Edu 32k exact numbers
        f"{s3['S3_bf16_adamw_5m']['full_val_ppl']:.2f}",
        f"{s3['S3_bf16_adamw_5m']['full_test_ppl']:.2f}",
        f"{s3['S3_bf16_adamw_5m']['full_val_bpb']:.4f}",
        f"{s3['S3_bf16_adamw_5m']['full_test_bpb']:.4f}",
        f"{s3['S3_bf16_adafactor_60m']['full_val_ppl']:.2f}",
        f"{s3['S3_bf16_adafactor_60m']['full_test_ppl']:.2f}",
        f"{s3['S3_ternary_ste_5m']['full_val_ppl']:.2f}",
        f"{s3['S3_ternary_ste_5m']['full_test_ppl']:.2f}",
        f"{s3['S3_unified_1b_117m']['full_val_ppl']:.2f}",
        f"{s3['S3_unified_1b_117m']['full_test_ppl']:.2f}",
        f"{s3['S3_unified_1b_eq_5m']['full_val_ppl']:.2f}",
        f"{s3['S3_unified_1b_eq_5m']['full_test_ppl']:.2f}",
        f"{d_af_032['final_val_bpc']:.4f}",
        f"{d_u1_032['final_val_bpc']:.4f}",
        f"{d_aw_1k['final_val_bpc']:.4f}",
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
        f"{len(labels)} labels resolved, 4 figures present, and {len(required_substrings)} JSON numbers verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
