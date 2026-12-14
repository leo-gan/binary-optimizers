#!/usr/bin/env python3
"""Automated verification for paper/main.tex, references.bib, 5 figures, and v0.16-v0.20 JSON consistency."""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"


def strip_tex_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        clean = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(clean)
    return "\n".join(lines)


def check_braces_and_envs(tex: str) -> None:
    stripped = strip_tex_comments(tex)
    no_esc = stripped.replace(r"\{", "").replace(r"\}", "")
    depth = 0
    for idx, ch in enumerate(no_esc):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"Unmatched closing brace near char {idx}")
    if depth != 0:
        raise AssertionError(f"Unclosed braces remaining: depth={depth}")

    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", stripped):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                raise AssertionError(f"Mismatched \\end{{{env}}} (stack={stack})")
            stack.pop()
    if stack:
        raise AssertionError(f"Unclosed LaTeX environments: {stack}")


def check_bib_and_citations(tex: str, bib: str) -> None:
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    if len(keys) != len(set(keys)):
        dups = [k for k in keys if keys.count(k) > 1]
        raise AssertionError(f"Duplicate BibTeX keys: {set(dups)}")
    key_set = set(keys)

    stripped = strip_tex_comments(tex)
    cited: set[str] = set()
    for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", stripped):
        for k in m.group(1).split(","):
            cited.add(k.strip())
    missing = cited - key_set
    if missing:
        raise AssertionError(f"Cited keys missing from references.bib: {sorted(missing)}")


def check_labels_and_refs(tex: str) -> None:
    stripped = strip_tex_comments(tex)
    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped))
    refs: set[str] = set()
    for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", stripped):
        refs.add(m.group(1).strip())
    missing = refs - labels
    if missing:
        raise AssertionError(f"Referenced labels not defined: {sorted(missing)}")


def check_figures(tex: str) -> None:
    stripped = strip_tex_comments(tex)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", stripped)
    if len(figs) < 5:
        raise AssertionError(f"Expected >= 5 figures in main.tex, found {figs}")
    for rel in figs:
        pdf_path = PAPER_DIR / rel
        if not pdf_path.exists():
            raise AssertionError(f"Missing figure file: {pdf_path}")
        png_path = pdf_path.with_suffix(".png")
        if not png_path.exists():
            raise AssertionError(f"Missing PNG companion: {png_path}")


def _assert_tokens(tex: str, tokens: list[str], context: str) -> None:
    for tok in tokens:
        if tok not in tex:
            raise AssertionError(f"Missing {context} token {tok!r} in main.tex")


def check_json_numbers(tex: str) -> None:
    v17 = json.loads((REPO_ROOT / "results/v0_17_timr_crossover/multiseed_summary.json").read_text())
    v16 = json.loads((REPO_ROOT / "results/v0_16_latent_free_assembly/controls_multiseed.json").read_text())
    s1 = json.loads((REPO_ROOT / "results/v0_19_lm_timr_revision/stage1_summary.json").read_text())
    bc_v19 = json.loads((REPO_ROOT / "results/v0_19_lm_timr_revision/block_c_summary.json").read_text())
    d2_v19 = json.loads((REPO_ROOT / "results/v0_19_lm_timr_revision/block_d2_summary.json").read_text())

    p1_ms = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p1_med_multiseed_summary.json").read_text())
    p1_lg = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p1_large_sweep_summary.json").read_text())
    p2_ctrl = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p2_controls_summary.json").read_text())
    p2_b1 = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p2_beta1_summary.json").read_text())
    p2_sens = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p2_sensitivity_summary.json").read_text())
    p2_fix = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p2_fixes_summary.json").read_text())
    p3 = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p3_10k_log_summary.json").read_text())
    p4_audit = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p4_memory_audit.json").read_text())
    p4_phases = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p4_vram_phases.json").read_text())
    p4_ceil = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p4_ceilings.json").read_text())
    p4_xl = json.loads((REPO_ROOT / "results/v0_20_lm_timr_v3/p4_xl_probe.json").read_text())["result"]

    # Vision v0.16 / v0.17
    for row in v17["aggregated"]:
        _assert_tokens(tex, [f"{row['mean_acc'] * 100:.2f}"], f"v0.17 {row['tag']}")
    _assert_tokens(tex, [f"{v16['multiseed']['lf_iso_bits_K32_int8']['mean'] * 100:.2f}"], "v0.16 Motif-ED")

    # Stage 1 selected v0.19 + v0.20 fixes/sensitivity
    s1_by_id = {r["arm_id"]: r for r in s1["block_a_runs"] + s1["block_b_runs"]}
    for arm_id in (
        "A_bf16_adamw_lr4e-4",
        "A_bf16_adam8bit_lin_lr4e-4",
        "A_ternary_adam8bit_lin_lr0.03",
        "A_ternary_adam8bit_log_lr0.03",
        "A_ternary_ed_depth_lr0.02",
        "B_ternary_ed_nodepth_lr0.02",
        "B_ternary_ed_nodepth_lr0.03",
        "B_ternary_ed_depth_lr0.03",
        "B_ternary_lion_lr0.006",
        "B_ternary_mom8bit_lr0.03",
        "B_ternary_adam_fp32_lr0.03",
    ):
        _assert_tokens(tex, [f"{s1_by_id[arm_id]['final_val_bpc']:.4f}"], f"v0.19 Stage1 {arm_id}")

    p2_fix_by_id = {r["arm_id"]: r for r in p2_fix["runs"]}
    for arm_id in ("P2_eco_fixed_lr0.02_s42", "P2_eco_fixed_lr0.2_s42", "P2_bf16_adam8bit_log_lr4e-4_s42"):
        _assert_tokens(tex, [f"{p2_fix_by_id[arm_id]['final_val_bpc']:.4f}"], f"v0.20 P2 fixes {arm_id}")

    p2_sens_by_id = {r["arm_id"]: r for r in p2_sens["runs"]}
    for arm_id in ("P2_trms_b2_0.9_lr0.03_s42", "P2_trms_b2_0.95_lr0.03_s42", "P2_trms_b2_0.99_lr0.03_s42"):
        _assert_tokens(tex, [f"{p2_sens_by_id[arm_id]['final_val_bpc']:.4f}"], f"v0.20 P2 sens {arm_id}")

    # P1 3-seed tuned core + v0.19 3-seed controls
    for row in p1_ms["aggregated"]:
        _assert_tokens(
            tex,
            [f"{row['val_bpc_mean']:.4f}", f"{row['test_bpc_mean']:.4f}", f"{row['peak_alloc_mean']:.1f}"],
            f"v0.20 P1 multiseed {row['mode']}",
        )
    for row in bc_v19["aggregated"]:
        if row["mode"] in ("ternary_ste_adam8bit", "scalar_adam8bit", "ternary_adam8bit"):
            _assert_tokens(
                tex,
                [f"{row['val_bpc_mean']:.4f}", f"{row['test_bpc_mean']:.4f}"],
                f"v0.19 Block C {row['mode']}",
            )

    # P2 mechanistic controls & beta1 sweep
    for row in p2_ctrl["full_runs"]:
        _assert_tokens(
            tex,
            [f"{row['best_val_bpc']:.4f}", f"{row['test_bpc']:.4f}"],
            f"v0.20 P2 control {row['arm_id']}",
        )
    for row in p2_b1["beta1_runs"] + [p2_b1["matched_run"]]:
        _assert_tokens(
            tex,
            [f"{row['best_val_bpc']:.4f}", f"{row['test_bpc']:.4f}"],
            f"v0.20 P2 beta1 {row['arm_id']}",
        )

    # 5-width scaling (v0.19 small/w640/large-trms + v0.20 large dense + v0.20 xl)
    d2_by_id = {r["arm_id"]: r for r in d2_v19["runs"]}
    for arm_id in (
        "D2_small_ternary_rms8bit",
        "D2_small_bf16_adam8bit",
        "D2_small_bf16_adamw",
        "D2_w640_ternary_rms8bit",
        "D2_w640_bf16_adam8bit",
        "D2_large_ternary_rms8bit",
    ):
        r = d2_by_id[arm_id]
        _assert_tokens(tex, [f"{r['best_val_bpc']:.4f}", f"{r['peak_alloc_mib']:.1f}"], f"v0.19 D2 {arm_id}")

    lg_by_id = {r["arm_id"]: r for r in p1_lg["runs"]}
    for arm_id in ("P1_large_bf16_adamw_global_lr0.0004_s42", "P1_large_bf16_adam8bit_per_layer_lr0.0004_s42"):
        r = lg_by_id[arm_id]
        _assert_tokens(tex, [f"{r['best_val_bpc']:.4f}", f"{r['peak_alloc_mib']:.1f}"], f"v0.20 P1 large {arm_id}")

    _assert_tokens(
        tex,
        [f"{p4_xl['best_val_bpc']:.4f}", f"{p4_xl['test_bpc']:.4f}", f"{p4_xl['peak_alloc_mib']:.1f}"],
        "v0.20 P4 XL probe",
    )

    # P3 10k-step horizon
    for row in p3["runs"]:
        _assert_tokens(
            tex,
            [f"{row['final_val_bpc']:.4f}", f"{row['test_bpc']:.4f}"],
            f"v0.20 P3 10k {row['arm_id']}",
        )

    # P4 memory audit, VRAM phases, and inference
    audit_med = {r["mode"]: r for r in p4_audit["rows"] if r["size"] == "medium"}
    for mode in ("bf16_adamw", "bf16_adam8bit", "bf16_rms8bit", "ternary_adam8bit", "ternary_rms8bit", "scalar_rms8bit"):
        _assert_tokens(tex, [f"{audit_med[mode]['persistent_mib']:.2f}"], f"v0.20 P4 audit medium {mode}")

    for row in p4_phases["rows"]:
        _assert_tokens(tex, [f"{row['overall_peak_alloc_mib']:.1f}"], f"v0.20 P4 phases {row['mode']}")

    for row in p4_ceil["inference"]:
        _assert_tokens(
            tex,
            [f"{row['linear_weight_mib']:.2f}", f"{row['peak_alloc_mib']:.2f}"],
            f"v0.20 P4 inference {row['size']} {row['mode']} B={row['batch_size']}",
        )


def check_latex_hygiene(tex: str) -> None:
    stripped = strip_tex_comments(tex)
    if "`" in stripped:
        raise AssertionError("Stray backtick found in main.tex; use \\texttt{...} instead")
    non_ascii = sorted({(ch, hex(ord(ch))) for ch in tex if ord(ch) > 127})
    if non_ascii:
        raise AssertionError(f"Non-ASCII characters found in main.tex: {non_ascii}")


def main() -> None:
    tex = TEX_PATH.read_text()
    bib = BIB_PATH.read_text()
    check_braces_and_envs(tex)
    check_latex_hygiene(tex)
    check_bib_and_citations(tex, bib)
    check_labels_and_refs(tex)
    check_figures(tex)
    check_json_numbers(tex)
    print(
        "paper/check_paper.py: ALL CHECKS PASSED "
        "(braces, envs, ASCII/backticks, bib, labels, 5 figures, v0.16-v0.20 JSON numbers)."
    )


if __name__ == "__main__":
    main()
