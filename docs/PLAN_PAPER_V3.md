# Execution Plan: Paper v3 (`v0_20_lm_timr_v3`)

> **Goal:** Produce a submission-ready Paper v3 by closing every legitimate methodological, mechanistic, systems-accounting, and reproducibility gap identified across `docs/temp/paper_v2/critique.{at,cg,ds}.md`, without turning v3 into an unfocused R&D kitchen sink.

---

## 1. Scope, Workspace Isolation, and GPU Discipline

- **Owned directories / files:**
  - `experiments/v0_20_lm_timr_v3/` (cleanly derived from `experiments/v0_19_lm_timr_revision/`)
  - `results/v0_20_lm_timr_v3/`
  - `paper/main.tex`, `paper/make_figures.py`, `paper/check_paper.py`, `paper/references.bib`
- **Do NOT touch:** `experiments/v0_21_nextgen_ternary/` or `results/v0_21_nextgen_ternary/` (owned by the parallel Next-Gen R&D conversation).
- **Single-GPU serialization (8 GiB RTX A2000):**
  - Never run CUDA training or memory probes while another GPU process is active. Peak PyTorch Allocated/Reserved and wall-clock numbers are invalidated by contention.
  - Before any GPU job, check `nvidia-smi` and wrap execution with a lockfile:
    ```bash
    flock /tmp/rtx_a2000.lock <command>
    ```

---

## 2. Verified Critique Triage (What Matters vs. Noise)

### A. Load-Bearing Issues to Fix (Verified Against `paper/main.tex`)
1. **Horizon-transfer & LR tuning confound (highest acceptance risk):**
   - Table 2 (`paper/main.tex`) tunes dense LRs at **1,000 steps** (picking `4e-4`), then carries `4e-4` into **2,500-step** Table 3—even though Table 4 shows `BF16+AdamW` improves from `1.9065` (`4e-4`) to `1.8486` (`8e-4`, `-0.0579 BPC`) at 2,500 steps.
   - `BF16+8bit Adam` on `medium` has high seed spread (`1.8229 / 1.8520 / 1.8924`) and was run at `4e-4` (`medium`), `6e-4` (`w640`/`large`), and `1e-3` (`small`) without a 2,500-step sweep.
   - `large` `BF16+AdamW` regressed from v1 (`1.7287` at `8e-4`) to v2 (`1.7775` at `6e-4`), flattering the `w640` vs. `large` `2.76×` VRAM headline.
   - Table 4 and Fig. 2 report `medium` seed 42 (`1.7366`, best of `{1.7366, 1.7610, 1.7628}`) rather than the 3-seed mean (`1.7535 ± 0.0146`).
2. **Missing mechanistic controls for the "double-integration / second-moment-only" claim:**
   - Need `bf16_rms8bit`, `scalar_rms8bit` (note: 1-bit + `sqrt(v)` only!), and `ternary_ste_rms8bit` to separate *Error Diffusion* from *dropping $\beta_1$*.
   - Need a $\beta_1 \in \{0.0, 0.5, 0.9, 0.99\}$ sweep on `ternary_adam8bit` and a **flip-rate-matched** `ternary_adam8bit` control (to separate "over-damping" from effective step-size scaling).
   - Need a compact sensitivity grid for `ternary_rms8bit` ($\beta_2 \in \{0.90, 0.95, 0.99\} \times \mathrm{lr} \in \{0.015, 0.03, 0.045\}$).
3. **The 10,000-step reversal (`small`, 14.2M, 2.89 tok/param):**
   - At 10k steps, `TernaryAdam8bit` (`1.5488`) ties `BF16+AdamW` (`1.5489`), while `TernaryRMS8bit` (`1.5599`) trails both and shows `3.52%` `sqrt(v)_q = 0` entries (`0.02% -> 3.52%`).
   - Must test `v_quant="log"` at 10k steps, run 3 seeds for core 10k arms if budget permits, and qualify abstract/conclusion claims ("strictly outperforms" -> horizon- and scale-qualified).
4. **Memory accounting & systems honesty:**
   - Reconcile nominal `2.24 B/p` (linear-only: `0.20 + 1.00 + 1.0156 = 2.2156 B/p` + $\alpha$) against Table 4 implied full-model values (`32.6 MiB / 14.2M = 2.41 B/p`, `71.6 MiB / 32.1M = 2.34 B/p`, `130.5 / 59.5M = 2.30 B/p`, `185.3 / 84.9M = 2.29 B/p`) via an exact `tensor.nbytes` component table.
   - Fix the Table 5 attribution in `paper/main.tex` (Section 6) where `bf16_adamw_fused` (`695.5 MiB`) exceeds `bf16_adamw` (`675.4 MiB`) by `+20.1 MiB`, making the stated `208.7 MiB` reduction (`675.4 -> 466.7`) skip the fused row.
   - Break down where the `~353 MiB` non-persistent Peak Allocated memory (`424.9 - 71.6 MiB`) goes (checkpoints, live block activations, logits/CE, transient backward buffers).
   - Rename `Peak VRAM` -> `Peak PyTorch Allocated/Reserved` (unless reporting NVML/`nvidia-smi`), highlight the honest `−9%` Peak Allocated / `−8%` Peak Reserved savings vs. `BF16+8bit Adam` and the `B=32` crossover (`1296.0 vs 1283.0 MiB`) in the abstract/text, and either report quality for `151.8M`/`237.9M` or drop the unsupported capacity-payoff implication.
5. **Equations, tables, and references hygiene:**
   - Align Eq. (3) (`clip(U_t - W_{t+1}, -1, 1)`) and Algorithm 1 line 14 (no `clip` in `layers.py:L385` since `StochasticInt8Buffer.quantize_write_` clamps scaled values to `[-127, 127]`); document tie-breaking at `±0.5` (`torch.round` round-to-even) and weight decay semantics (`weight_decay=0.01` on BF16/STE weights vs. none on ternary unit weights).
   - Fix the uncontrolled `log √v` row in Table 2 (`BF16+8bit Adam` at `8e-4` vs. linear at `4e-4`).
   - Explain the unit test count change (`80` in v1 -> `20` in v0.19) and double-check `bonin2026error` (`arXiv:2610.34566`) and `nikdan2026eco` (`arXiv:2601.22101`) in `paper/references.bib`.

### B. Reviewer False Positives to Ignore (Confirmed Absent in `paper/main.tex`)
- `critique.ds.md` reviewed a broken/truncated PDF extraction: Table 1/2 HTML artifacts (`< tr>`), missing parentheses in Alg. 1 line 12, missing 4-width table, missing baseline reserved memory, and missing inference benchmarks are **all already correct/present in `paper/main.tex`**.
- `critique.cg.md` asks for Test BPC `mean ± std` in Table 3; `paper/main.tex` Table 3 already reports `mean ± std` for Test BPC (only the abstract omitted the `± std`).

---

## 3. Three Verified Code-Level Root Causes in `experiments/v0_19_lm_timr_revision/`

1. **`TernaryECOLinear` clamp bug (`layers.py:L600`):**
   - `m_new = (...).clamp(-5.0, 5.0)` bounds `|m_prime| <= 5.0`. At `lr <= 0.02`, `|lr * m_prime| <= 0.10 < 0.5`, so `_snap_ternary(w_old - lr * m_prime)` can **never** change `w_old` (`0.0000` flip rate across all tested LRs). Fix the clamp/scaling before citing ECO results.
2. **Gradient-clipping asymmetry (`train.py:L255-L256` vs. `layers.py:L257-L262`):**
   - `bf16_adamw` clips **globally** via `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, whereas `bf16_adam8bit` and all fused ternary layers clip **per layer** (`||G||_2 <= 1.0`). Make clipping mode explicit/configurable (`--clip-mode {per_layer, global}`) and verify whether per-layer clipping caused `bf16_adam8bit`'s seed-0 variance (`1.8924`).
3. **`BF16AdamWFusedLinear` `+20.1 MiB` Peak Allocated (`layers.py:L1159-L1169`):**
   - Eliminating global `weight.grad` drops Peak *Reserved* by `70 MiB` (`814 -> 744 MiB`), but in-place `apply_dense_grad_` allocates transient FP32 `m_hat`, `v_hat_sqrt`, and `g_clipped` while checkpointed-block backward activations are still live (unlike deferred `optimizer.step()`, which runs after activations are freed), adding `+20.1 MiB` Peak *Allocated*. Document this explicitly in Table 5 / Section 6.

---

## 4. Theoretical Reframing for Paper v3

1. **Precision on $E_t$:** Replace *"$E_t$ already acts as a first-moment accumulator"* with:
   > "$E_t$ acts as a **1st-order $\Sigma\Delta$ (integrate-and-fire) quantization-error accumulator** that preserves sub-threshold update drift between discrete transitions with implicit reset upon flipping."
2. **SNR Step-Size Explanation (Explains both 2.5k wins and 10k reversal):**
   - For $G_t = \mu + \xi_t$ in the noise-dominated regime ($\sigma \gg |\mu|$), Adam's first moment reduces update RMS to $\approx \sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$, whereas RMSprop ($\beta_1=0$) maintains $\mathrm{RMS}(D_t) \approx 1.0$ ($\sim 4.3\times$ larger effective step size at matched $\eta$).
   - Early in training (1k–2.5k steps), larger effective steps drive rapid discrete flips (`0.0022` vs. `0.0004`); late in training (10k steps, $\mu \to 0$), unsmoothed $O(1)$ noise hammers $E_t$ across the $\pm 0.5$ quantization walls, causing threshold chattering while `TernaryAdam8bit` denoises $\xi_t$.
3. **Preempting the $Z_t = W_t + E_t$ Equivalence Critique:**
   - Explicitly note that when $U_t \in [-1, 1]$, $W_{t+1} + E_{t+1} \approx Z_t - \eta_t D_t$ in expectation—meaning split $(W_t, E_t)$ behaves similarly to a ~9.6-bit stochastically rounded fixed-point latent weight with unit-threshold STE, but crucially keeps the forward weight **physically packed at 1.60 bpw** (`0.20 B/p`) and avoids BitNet AbsMean dynamic rescaling.
4. **Citations:** Explicitly cite **RMSprop** (Tieleman & Hinton, 2012) alongside 8-bit Adam and Adafactor.

---

## 5. Prioritized Execution Checklist (Phases P0–P5)

| Phase | Concrete Tasks | Verification / Done Gate | Est. RTX A2000 Time |
| :--- | :--- | :--- | :--- |
| **P0. Code & Harness (`v0_20_lm_timr_v3`)** | 1. Copy `v0_19_lm_timr_revision` -> `v0_20_lm_timr_v3`.<br>2. Add `bf16_rms8bit`, `scalar_rms8bit`, `ternary_ste_rms8bit`, plus configurable `--beta1` on `ternary_adam8bit`.<br>3. Fix `TernaryECOLinear` clamp; add `--clip-mode {per_layer, global}`.<br>4. Add per-step loss/grad-norm/flip-rate/update-RMS logging, exact `tensor.nbytes` full-model audit, and Peak VRAM phase breakdown (persistent vs. checkpoint vs. activation vs. logits vs. transient workspace). | Unit tests pass with exact deterministic fused vs. eager bit-parity for all new layers; fixed `TernaryECOLinear` produces flip rate `> 0` on a toy step. | 0 min (CPU) |
| **P1. Tuned Dense Baselines** | 1. Sweep `bf16_adamw` and `bf16_adam8bit` **at 2,500 steps** on `medium` (seed 42): `lr ∈ {4e-4, 6e-4, 8e-4, 1.2e-3}`, plus check `warmup ∈ {50, 150}` and `--clip-mode`.<br>2. Sweep `large` `bf16_adamw` and `bf16_adam8bit` at 2,500 steps (`lr ∈ {4e-4, 6e-4, 8e-4, 1e-3}`) to resolve v1->v2 regression (`1.7287 -> 1.7775`).<br>3. Run **3 seeds (`42, 0, 1`)** for the best 2,500-step LR of `bf16_adamw` and `bf16_adam8bit` on `medium`.<br>4. Optionally run 3 seeds for `w640` (`ternary_rms8bit` vs. tuned `bf16_adam8bit`). | Full LR sweep table in JSON; 3-seed mean ± std + paired t-test / bootstrap CI for `ternary_rms8bit` vs. *best* 2,500-step dense baselines; `large` regression explained. | ~3.5–4.5 hr |
| **P2. Mechanistic Controls** | 1. Run `medium` 2,500-step controls (seed 42; 3 seeds for `bf16_rms8bit` & `scalar_rms8bit` if decisive): `bf16_rms8bit`, `scalar_rms8bit`, `ternary_ste_rms8bit`.<br>2. Run $\beta_1 \in \{0.0, 0.5, 0.9, 0.99\}$ on `ternary_adam8bit` (`lr=0.03`) + **flip-rate-matched** `ternary_adam8bit` (`lr` tuned to match `~0.0022` flip rate).<br>3. Run `ternary_rms8bit` sensitivity grid at 1k steps: $\beta_2 \in \{0.90, 0.95, 0.99\} \times \mathrm{lr} \in \{0.015, 0.03, 0.045\}$.<br>4. Re-run fixed `TernaryECO` (1k steps, 3-LR sweep) and `BF16+8bit Adam (log √v)` at matched `lr=4e-4`. | Causal 2×2 matrix (`{ED, STE, BF16} × {Adam8bit, RMS8bit}`), $\beta_1$ curve, flip-rate-matched result, and corrected ECO/log-$\sqrt{v}$ rows saved in JSON. | ~3.5–4.5 hr |
| **P3. 10,000-Step Horizon** | 1. Run `small` (14.2M, 10k steps) `ternary_rms8bit` with **`v_quant="log"`** (tests if fixing `3.52%` `√v_q=0` underflow closes the gap).<br>2. Optionally run **3 seeds (`42, 0, 1`)** for 10k `bf16_adamw`, `ternary_adam8bit`, and `ternary_rms8bit` (`linear` + `log`). | 10k-step comparison has `log √v` diagnostic + multi-seed error bars; honest claim reflects exact ranking. | ~2–3 hr |
| **P4. Systems & Capacity Audit** | 1. Run exact `tensor.nbytes` persistent audit across all 4 widths (`small`, `medium`, `w640`, `large`) separating linear-only vs. full-model bytes.<br>2. Run Peak Allocated phase breakdown on `medium`.<br>3. Export full 8-width fixed-VRAM ceiling table (`6.4M–237.9M`) with explicit ceiling definitions + 1 short quality probe at `xl` (`151.8M`, 2,500 steps, seed 42) or document capacity saturation honestly. | Complete JSON audit tables; Table 5 `bf16_adamw_fused` contradiction resolved; all 8 ceiling widths documented. | ~45 min |
| **P5. Paper & Figures Revision** | 1. Update `paper/main.tex`: Title/Abstract qualification (`2.24 B/p` linear vs. full-model; `Peak PyTorch Allocated/Reserved`; horizon-qualified headline; `−9%` vs. 8-bit Adam; `B=32` caveat; `1.14×` slowdown), Section 3 ($\Sigma\Delta$ + SNR + $Z_t=W_t+E_t$ + Eq. 3/Alg. 1 `clip` + rounding/WD spec + RMSprop cite), Section 5–6 (new tables/controls, `medium` 3-seed mean in Table 4/Fig. 2, loss-spike curves, unit-test explanation, BibTeX verification).<br>2. Update `paper/make_figures.py` and `paper/check_paper.py`. | `python paper/check_paper.py` passes; `pdflatex` + `bibtex` compiles clean PDF with zero broken refs/overfull boxes. | 0 min (CPU) |
