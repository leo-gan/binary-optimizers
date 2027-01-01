# Execution Plan: Paper 3 Revision 2 (`v0_22_iso_vram` / `paper_v022`)

> **Goal:** Produce a focused, bulletproof, revision-ready Paper 3 (`paper_v022/main.tex`, ~9–10 page main body + compact 2–3 page Appendix) that resolves every verified review finding and code-audit bug, adds self-contained `8-bit AdamW` and Hybrid `8-bit AdamW`-embedding baselines, replaces the broken 2-point scaling claim with a clean 4-point iso-VRAM curve + iso-wall-clock control, and turns the FineWeb-Edu `V=32,000` failure into a diagnosed and solved subword recipe.

---

## 1. Mandatory Constraints, Isolation, and GPU Discipline

- **DOI / Title Lock (CRITICAL):** Paper 3 is already published with Zenodo DOI `10.5281/zenodo.25675455`. **Do NOT change the paper title:**
  > *Iso-VRAM Ternary Scaling: Breaking the QAT Memory Wall with 1-Byte Unified Pretraining*
  Instead, clarify **"1-byte linear training state"** (not whole-model memory) and disambiguate **`Unified-1B` ("Unified 1-Byte", abbreviated `U1B` in tables/figures)** in the opening sentences of the Abstract and Introduction so readers never read `1B` as 1 billion parameters.
- **Self-Contained `8-bit AdamW` (NO `bitsandbytes`):** Implement a self-contained `BlockwiseAdamW8bit(torch.optim.Optimizer)` (~6.03 B/p persistent: FP32 master weights + blockwise 8-bit `m` and `sqrt(v)` moments at `block_size=256`), adapting the tested quantization math from `experiments/v0_20_lm_timr_v3/layers.py` (`_Adam8bitMomentsMixin`) and stepping per parameter without `foreach` temporaries. Reuse this exact optimizer for:
  1. the **`BF16 + 8-bit AdamW`** baseline (Table 1 capacity frontier and Table 2 640 MiB 3-seed quality), and
  2. the **Hybrid `8-bit AdamW` Tied Embedding + `U1B` Trunk** mode at `V=32,000` (accumulating exact gradients across all `K=4` micro-batches and stepping once per macro-step with `beta1=0.9, beta2=0.95`).
- **Scope:** Full Pass 2 plan (Phases 0–5, ~55–65 RTX A2000 GPU-hours).
- **Owned directories / files:**
  - `experiments/v0_22_iso_vram/`
  - `results/v0_22_iso_vram/`
  - `paper_v022/main.tex`, `paper_v022/make_figures.py`, `paper_v022/check_paper.py`, `paper_v022/references.bib`
- **Do NOT touch:** `experiments/v0_20_lm_timr_v3/`, `experiments/v0_21_nextgen_ternary/`, `paper/`, or `paper_v021/`.
- **Single-GPU serialization (8 GiB RTX A2000 Laptop GPU):**
  - Check `nvidia-smi` before every CUDA job.
  - Wrap all GPU commands with:
    ```bash
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/rtx_a2000.lock <command>
    ```
  - Run NVML capacity audits outside PID-namespaced sandboxes so `nvidia-smi --query-compute-apps=pid,used_gpu_memory` returns exact host RSS (never rely on a fallback offset).

---

## 2. Verified Issues & Code-Audit Triage

### A. Verified Review Findings to Fix
1. **False "zero repetition" claim:** `sample_batch` (`experiments/v0_21_nextgen_ternary/train.py:92-104`) draws random window starts *with replacement* (`rng.integers`). On FineWeb-Edu (204.8M drawn from 220M tokens), unique coverage is `~60.6%` (~133M unique, **~35% repeats**); on `enwik8` (81.92M from 90M), unique coverage is `~59.8%`.
2. **Unoptimized `AdamW` baseline (`~20 B/p` vs. `16 B/p`):** `experiments/v0_22_iso_vram/model.py:345-347` creates `torch.optim.AdamW` without `fused=True` or `foreach=False`. CUDA defaults to `foreach=True`, allocating `~sizeof(params)` (`+4 B/p`) of temporary buffers during `step()`, artificially shrinking `AdamW`/`STE` ceilings (at 7,300 MiB, `Alloc - Pers = 2,744 MiB ≈ 2 × 1,361 MiB`).
3. **Asymmetric 640 MiB LR sweeps and cooldown floors:** At 640 MiB (`run_phase1e.py`), `Ternary STE` (`1e-3, 1.5e-3, 2.5e-3`) and `BF16+AF+SR` (`2e-4, 4e-4, 6e-4`) both hit their lower grid edges; `U1B` was not swept at 640 MiB and used floor `0.01` while all baselines used floor `0.1`.
4. **Overstated seed-sweep wording:** Abstract and Sec. 5.1 claim `U1B` "edges test BPC on all three seeds" vs. `BF16+AF+SR`, but seed 42 is an exact 4-decimal tie (`1.3750` vs. `1.3750`) and `BF16+AF+SR` wins seed-42 val (`1.3934` vs. `1.3988`).
5. **Step-time ratio arithmetic typo (Sec. 9):** Text states `4.5×` while quoting `534.2 vs. 107.6 ms/step` (**`4.96×`**). Report `ms/step` ratios and full-run wall-clock ratios (`11314s / 2530s = 4.47×`) separately and accurately.
6. **Statistical overreach:** `p = 0.92` at `n = 3` is failure to reject, not proof of parity (95% t-CI is roughly `±0.014 BPC`). Drop meaningless `n = 3` bootstrap CIs (only 10 distinct resampled means) and drop the `5.9085 -> 5.9089` (0.0004 BPT) noise-plateau claim.
7. **`V=32,000` comparison asymmetry & missing total-param / total-deployment context:** Table 1 (`7300*`) compares **untied** `BF16+AdamW` (254.8M, `B=2, K=1`) against **tied-AF** `U1B` (6.02B, `B=2, K=4`). Report **both linear and total parameter counts** and **both linear and total deployed model sizes** (at `V=32k`, a `BF16` tied embedding is `54.7 MiB`, 2.5× larger than the `22.3 MiB` 117M ternary trunk).

### B. Four Hidden Code/Data Bombshells Found During Audit
1. **`K=4` fractional micro-batching collapses `beta2` from `0.95` to `0.8145`:** `train.py` and `triton_bf16_adafactor.py` update Adafactor `4×` per macro-step with unchanged `beta2 = 0.95`, giving effective macro-step decay `0.95^4 = 0.8145` (~5-macro-step window!). On `V=32k` with `B_micro=2`, rare embedding rows decay rapidly toward `eps1 = 1e-30`, amplifying row-wise preconditioning noise. Meanwhile `S3_unified_1b_eq_5m` (`d=256, lr=0.03`) ran at `flip_rate = 0.00377` at step 10k and stalled at `116.95 PPL`.
2. **Phase 0 fallback left 126 MiB (20%) of the 640 MiB cap unused for `BF16+AdamW`:** Phase 0 had `nvml_proc_mib = None` and used `reserved + 160 <= 640` instead of real NVML (`reserved + 118 <= 640`). Combined with `foreach=True` and `int8_checkpoint=False`, `BF16+AdamW` stopped at 14.2M (`514 MiB` NVML) while `U1B` and `BF16+AF+SR` used `588 MiB` (`+74 MiB` more VRAM).
3. **Table 4 (`1,024 MiB`) used the worse `39.8M` `U1B` row, hiding width-LR scaling:** `PHASE1C` `U1B 39.8M` (`lr=0.03/0.1, SR→RNE`) scored **`1.4224`** full val (beating `BF16+AdamW 39.8M`'s `1.4391`), yet Table 4 reported `PHASE1E`'s `lr=0.015/0.01` run (**`1.4472`**). This masked inverse width-LR scaling (`39.8M` liked `0.03`, `117M` liked `0.015`, `317M` likely needs `~0.008–0.010`).
4. **BibTeX verification:** Manually verify `bonin2026error` (`arXiv:2610.34566`) and `nikdan2026eco` (`ICML 2026, PMLR vol. 306, pp. 93212–93231`) in `paper_v022/references.bib`.

### C. Explicitly Rejected False Positives & Bloat
- **PDF text-extraction false positives (`review_g.md`):** Missing `\eta` in Sec. 3.3, missing slash in Table 4 (`1.3934/1.3750`), and missing CI brackets in Table 3 are all clean in `paper_v022/main.pdf`.
- **Rejected scope bloat:** `Ternary+AF+SR` (invented extra baseline), 5–10 seeds, second GPU, extra byte datasets (`text8` / WikiText-103 char), 0.5–2B token FineWeb sweeps, 3-seed 50k FineWeb runs, and full packed-inference latency benchmarking.

---

## 3. Reframed Scientific Thesis (Title Unchanged)

1. **Honest 3-tier capacity decomposition:** Explicitly separate the real training-memory stack at verified host NVML RSS:
   - `BF16+AdamW (fused)` / `Ternary STE+AdamW (fused)` (~12 B/p persistent, ~16 B/p peak)
   - `BF16+8-bit AdamW` (`BlockwiseAdamW8bit`, ~6.03 B/p persistent)
   - `BF16+Adafactor+SR` (~2.01 B/p persistent — captures the dominant capacity jump)
   - `Unified-1B` (`U1B`, ~1.01 B/p linear state — adds ~1.4–2× capacity on top of `BF16+AF+SR` and ~5–15× over `fused` AdamW/STE depending on vocab/batching)
2. **Clear dual value proposition (VRAM–Time–Deployment Pareto):**
   - **As a QAT method:** Inside fixed VRAM, `U1B` decisively outperforms `Ternary STE+AdamW`, `BF16+AdamW (fused)`, and `BF16+8-bit AdamW` (verify empirically against the larger fused/8-bit ceilings).
   - **Against master-weight-free 16-bit (`BF16+AF+SR`):** `U1B`'s extra capacity offsets its ternary tax to reach iso-VRAM parity with **~7× smaller packed linear weights**, explicitly framed as trading wall-clock training time for VRAM and deployment footprint.
3. **Constructive subword (`V=32,000`) story:** Dissect the `116.95 PPL` collapse cleanly via a 2×2 + `beta2^(1/4)` diagnostic, and evaluate the **Hybrid `8-bit AdamW` Tied Embedding + `U1B` Trunk** recipe as the practical subword solution.

---

## 4. Phased Execution Roadmap (Phases 0–5)

| Phase | Concrete Tasks | Verification / Done Gate | Est. RTX A2000 Time |
| :--- | :--- | :--- | :---: |
| **P0. Code & Harness (`experiments/v0_22_iso_vram/`)** | 1. Replace `sample_batch` with deterministic, seed-shuffled, **non-overlapping** sequence-chunk epoch loader (`train.py`).<br>2. Pass `fused=True` to `torch.optim.AdamW` on CUDA (`model.py`).<br>3. Implement self-contained `BlockwiseAdamW8bit(torch.optim.Optimizer)` (~6.03 B/p, `block_size=256`, no `bitsandbytes`, no `foreach` temps) adapting `_Adam8bitMomentsMixin` from `v0_20_lm_timr_v3/layers.py`.<br>4. Add `bf16_adam8bit` and **`hybrid_u1b_emb8bit`** (tied embedding accumulated across `K` micro-batches, stepped once per macro-step via `BlockwiseAdamW8bit` at `beta1=0.9, beta2=0.95` + `U1B` linear trunk).<br>5. Add `--micro-beta2-scale` (`beta2_micro = beta2 ** (1.0 / micro_steps)` so `beta2_micro**K == 0.95`).<br>6. Enable `int8_checkpoint=True` fairly across **all** arms and `tied_emb=True` fairly across **all** `V=32k` arms.<br>7. Update `probe_vram.py` / `audit_nvml.py` to binary-search strictly on real host `nvml_proc_mib <= cap` (no `+160 MiB` fallback), log **first-failing rung**, and export exact component memory breakdown (linear persistent, embedding persistent, activations/temps, CUDA context). | Unit tests pass: zero duplicate token windows within 1 epoch; `fused=True` cuts `AdamW` peak alloc by `~sizeof(params)`; `BlockwiseAdamW8bit` matches `~6.03 B/p` with finite updates; `beta2_micro**K == 0.95`; `hybrid_u1b_emb8bit` steps embedding once per macro-step. | ~15 min (CPU + quick CUDA tests) |
| **P1. Capacity Frontier Re-Audit** | Fresh-subprocess real host NVML audit across `640, 1024, 2048, 4096, 7300 MiB` (`V=256`) and `850, 7300 MiB` (`V=32,000`, **all tied**) for: `BF16+AdamW (fused)`, `Ternary STE+AdamW (fused)`, `BF16+8-bit AdamW`, `BF16+Adafactor+SR`, `U1B` (`B=8` and `2×4`), and `Hybrid U1B (8-bit AdamW emb)` (at `V=32k`). | JSON + MD audit tables with linear & total params, persistent MiB, alloc, reserved, host NVML RSS, **first-failing rung**, `ms/step`, and 3-tier capacity multipliers. | ~30 min |
| **P2. FineWeb-Edu `V=32k` Diagnostic Sprint *(GATE — Run First)*** | 5 fast **10,000-step** runs (~41M unique tokens) at `6L/d256` (4.8M linear, `B_micro=2×4`, non-repeating loader):<br>1. `BF16 blocks + AdamW emb` (control)<br>2. `BF16 blocks + tied-AF emb`<br>3. `U1B blocks + AdamW emb` (isolates ternary blocks with momentum emb)<br>4. `U1B blocks + tied-AF emb` (non-repeating baseline)<br>5. `U1B blocks + tied-AF emb + beta2^(1/4)` (check `lr_main ∈ {0.015, 0.03}` to isolate `K=4` `beta2` collapse & flip chattering). | Causal attribution table splitting embedding momentum vs. `K=4` `beta2` collapse vs. ternary block penalty; winning recipe locked for Phase 4. | ~3 h |
| **P3. Bulletproof 640 MiB `enwik8` Core Study** | 1. **Symmetric 1,000-step LR sweeps** (~1.5 h) with uniform `lr_min_ratio=0.01` across all 6 arms at their real-NVML 640 MiB ceilings; extend any edge-hitting grid until every arm has a verified interior minimum.<br>2. **3-seed 20k-step confirmation** (81.92M unique bytes, zero repetition, ~28–30 h): `BF16+AdamW (fused)`, `Ternary STE+AdamW (fused)`, `BF16+8-bit AdamW`, `BF16+Adafactor+SR`, `U1B eq` (matched to `BF16+AdamW`), and `U1B max`.<br>3. **4-point iso-VRAM scaling curve** (~3.5 h): seed-42 20k `U1B` runs at `~40M` (matching `8-bit AdamW`) and `~85M` (matching `BF16+AF+SR`) for direct equal-parameter decomposition.<br>4. **Iso-wall-clock control** (~3 h): run max-VRAM `BF16+AdamW (fused)` (seed 42) for the exact same wall-clock hours as `U1B max` (multi-epoch on `enwik8`).<br>5. **Statistical upgrade:** replace `n=3` bootstrap CIs with exact paired Student-$t$ 95% CIs, Holm–Bonferroni $p$-values (unadjusted + adjusted), and **TOST equivalence testing** (`δ = 0.01 BPC`) for `U1B max` vs. `BF16+AF+SR`. | All 6 arms have verified interior optima; 3-seed JSON + stats table with TOST and Student-$t$ CIs; 4-point `U1B` scaling curve complete; iso-wall-clock `AdamW` trajectory recorded. | ~34–38 h |
| **P4. Clean 850 MiB FineWeb-Edu `V=32k` (50k Steps)** | Non-repeating 204.8M unique BPE tokens, `fused=True` AdamW, `beta2^(1/4)`, symmetric interior-optimum sweeps, seed 42, 5 arms:<br>1. `BF16+AdamW (fused)` (max-VRAM, tied)<br>2. `Ternary STE+AdamW (fused)` (same geometry, tied)<br>3. `BF16+Adafactor+SR` (max-VRAM, `tied-AF` + `beta2^(1/4)`)<br>4. `U1B` max-VRAM (`tied-AF` + `beta2^(1/4)`)<br>5. **`Hybrid U1B (8-bit AdamW emb + U1B trunk)`** (max-VRAM inside 850 MiB). | Full 5M val/test PPL & BPB, linear & total params, linear & total deployed sizes (`BF16` emb included!), and wall-clock hours. | ~18–22 h |
| **P5. Focused Manuscript Rewrite (`paper_v022/main.tex`)** | Restructure into **6 crisp sections (~9–10 pages) + compact 2–3 page Appendix** (details in Section 5). Fix all factual/arithmetic typos and verify `bonin2026error` and `nikdan2026eco` BibTeX entries. | `python paper_v022/check_paper.py` passes; `pdflatex` + `bibtex` builds clean PDF with exact published title, zero broken refs, and zero overfull boxes. | 0 h (CPU) |

**Total estimated RTX A2000 GPU time:** ~55–65 hours (~2.5 days background execution, gated so Phase 2 finishes in ~3 hours before committing to Phases 3–4).

---

## 5. Manuscript Architecture (Anti-Bloat Target)

- **Title (LOCKED — DOI `10.5281/zenodo.25675455`):**
  *Iso-VRAM Ternary Scaling: Breaking the QAT Memory Wall with 1-Byte Unified Pretraining*
- **Abstract (~35% shorter):** Open by defining **`Unified-1B` (`U1B`: 1-byte linear training state)**. Lead with 3–4 cleanly rounded headline findings: (1) 3-tier capacity decomposition on 8 GiB NVML RSS, (2) 640 MiB 3-seed `enwik8` result vs. `fused AdamW`, `8-bit AdamW`, `Ternary STE`, and `BF16+AF+SR` (TOST equivalence + ~7× smaller packed linear weights + wall-clock cost), and (3) FineWeb-Edu `V=32k` root-cause + Hybrid `8-bit AdamW` embedding result.
- **Main Body (6 Sections, 9–10 pages):**
  1. **Introduction** — 3-tier framing, explicit `1B = 1-byte linear state` disambiguation, upfront VRAM–Time–Deployment tradeoff.
  2. **Method (Self-Contained)** — Compact 10-line `U1B` update box; 3-pass Triton `BF16+AF+SR`; `BlockwiseAdamW8bit`; zero-byte $K$-step micro-batching (RNE freeze bound + $\beta_2^{1/K}$ rule); Hybrid `8-bit AdamW` tied embedding.
  3. **Verified 8 GiB Capacity Frontier** — Table 1 + Fig. 1 (`fused AdamW`, `8-bit AdamW`, `BF16+AF+SR`, `U1B`, fair tied `V=32k`, linear & total params, 1-sentence `+118 MiB` CUDA/driver context note).
  4. **Iso-VRAM Scaling on `enwik8` (640 MiB)** — Tables 2–3 + Fig. 2: (a) 3-seed 6-arm confirmation with Student-$t$ CIs & TOST, (b) 4-point `U1B` scaling curve with equal-param bridges to `AdamW`, `8-bit AdamW`, and `AF+SR`, and (c) **BPC vs. Wall-Clock Hours** including extended-time `AdamW` control + deployed weight callout.
  5. **Subword `V=32,000` Diagnosis & Hybrid Fix (FineWeb-Edu)** — Fig. 3: (a) 2×2 + $\beta_2^{1/4}$ diagnostic bars at 4.8M, (b) 50k trajectories including Hybrid `8-bit AdamW` emb + `U1B` trunk; Table 4 with **both linear and total deployed sizes**.
  6. **Related Work, Limitations & Conclusion** — Concise positioning vs. 8-bit Adam, GaLore, AdaLomo, and FSDP/offload; exact `ms/step` vs. wall-clock ratios; verified citations.
- **Compact Appendix (2–3 pages):**
  - Full `U1B` + Triton kernel pseudocode;
  - Complete LR sweep tables (confirming interior optima at uniform `lr_min_ratio=0.01`);
  - RNE dead-zone micro-batching proof + `1,024 MiB` width-LR / data-budget boundary diagnostic;
  - Per-seed raw tables (`enwik8` 640 MiB);
  - Exact `tensor.nbytes` component breakdown and first-failing-rung audit table.
