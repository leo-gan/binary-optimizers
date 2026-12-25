# Implementation Plan: Iso-VRAM Ternary vs. 16-Bit Scaling Law (`v0_22_iso_vram`)

> **Grand Thesis:**
> 1. **Low-bit parity:** 1.58-bit ternary LLMs (BitNet b1.58) can match 16-bit LLMs at the same parameter count.
> 2. **Scaling laws still hold:** More parameters yield better language-modeling loss.
> 3. **The QAT memory bottleneck:** Standard 1.58-bit QAT/STE retains FP32 master weights and AdamW states (`12 B/p` persistent, `16 B/p` peak with live `.grad`), so it *cannot* fit a larger model than a 16-bit baseline inside the same GPU.
> 4. **The `Unified-1B` breakthrough:** Packing ternary weights and error-diffusion residuals into a single `int8` buffer with rank-1 factored `Adafactor` drops linear training state to `~1.01–1.03 B/p`, unlocking substantially larger ternary models in the same GPU VRAM—targeting strictly better validation BPC than the largest 16-bit and BitNet-STE models fitting in that GPU.

---

## 1. Workspace Isolation & GPU Discipline

- **Owned directories:**
  - `experiments/v0_22_iso_vram/`
  - `results/v0_22_iso_vram/`
- **Do NOT modify:** `experiments/v0_21_nextgen_ternary/`, `paper/`, or `paper_v021/`.
- **Single-GPU serialization (8 GiB RTX A2000 Laptop GPU):**
  - Check `nvidia-smi` before every CUDA run to confirm the GPU is idle.
  - Guard all GPU jobs with:
    ```bash
    flock /tmp/rtx_a2000.lock <command>
    ```
  - Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for max-VRAM probing and hero runs.

---

## 2. Four Comparison Methods (Fair Iso-VRAM Framing)

| Method | Persistent Linear State | Peak Linear State (with live `.grad`) | Role in Thesis |
| :--- | :---: | :---: | :--- |
| **`BF16 + AdamW`** | `12.00 B/p` | `16.00 B/p` | Standard 16-bit mixed-precision training baseline |
| **`Ternary STE + AdamW`** (BitNet b1.58 AbsMean) | `12.00 B/p` | `16.00 B/p` | Proves standard 1.58-bit QAT hits the exact same VRAM wall as BF16 |
| **`BF16 + Adafactor + SR`** (Triton) | `~2.01 B/p` | `~2.01 B/p` (fused) | Strongest master-weight-free 16-bit control |
| **`Unified-1B + Triton`** (`z_max=1.5`) | `~1.01–1.03 B/p` | `~1.01–1.03 B/p` (fused) | Breaks past all three; unlocks `~2×` vs. `BF16+AF+SR` and `~12–15×` vs. AdamW/STE |

All arms use Pre-Norm GPT (`RMSNorm`, `RoPE`, `SwiGLU`, SDPA), `grad_checkpoint=True`, and `residual_depth_init=True`. `INT8` boundary checkpoint compression (`int8_checkpoint=True`) is applied fairly across methods when probing max-VRAM ceilings.

---

## 3. Selected Zero-Byte / System Ideas (from *Quantized Model Training Research*)

### Included (directly serve the grand thesis)
- **Idea A — Deterministic RNE & Scheduled `SR → RNE` (`0 B/p`, faster Triton):** Removes Philox RNG overhead and suppresses late-horizon threshold chattering (`4.2×` fewer flips in `v0.21`) so larger ternary models keep their lead at 10k+ steps.
- **Idea B — Zero-Memory Fractional Micro-Batching in $Z_q$ (`0 B/p`, shrinks activation VRAM):** Shrinks micro-batch size (e.g., `B_micro=2, K=4` to match `B_eff=8`) by applying `K` fractional `lr/K` updates directly into `z_q`, freeing activation memory so even more parameters fit in 8 GiB.
- **Idea F — Weight-Tied `BF16 + Adafactor + SR` Embeddings (`V=32k` BPE validation):** Eliminates the untied `FP32+AdamW` embedding memory wall so realistic LLM vocabularies can be evaluated fairly in Phase 3.
- **Idea E (conditional guard only) — QuEST Saturation Gradient Masking:** Trigger only if wide Phase 1 models exhibit `>2%` boundary saturation (`|z_q| == 127`).

### Explicitly Excluded from Core Study (prevent scope creep / documented dead ends)
- 2-bit / 4-level models, companded non-uniform `int8` LUTs, HESTIA soft-to-hard annealing, and late-stage momentum ramps (`β1`-ramp).
- Previously falsified dead ends: `TernaryECO` shared momentum/error buffer, `int4` residuals, Muon/Newton–Schulz orthogonalization, hard hysteresis / auto-flip / sign-gating, and native `2:4` `cuSPARSELt` sparsity on Ampere consumer GPUs.

---

## 4. Four-Phase Research Roadmap & Verification Gates

### Phase 0 — Empirical GPU-Memory & Speed Map (`probe_vram.py`)
- **What:** Fresh-subprocess worker binary-searches `make_geometry_ladder()` (`14M` → `6.8B` linear params) across NVML VRAM caps `M ∈ {512, 1024, 2048, 4096, 7300} MiB` for:
  1. `bf16_adamw` (`B=8`, `int8_ckpt=False`)
  2. `bf16_adamw_int8ckpt` (`B=8`, `int8_ckpt=True`, at `2048/4096/7300 MiB`)
  3. `ternary_ste_adamw` (`B=8`, `int8_ckpt=False`)
  4. `bf16_adafactor` (`B=8`, `int8_ckpt=True`, Triton)
  5. `unified_1b` (`B=8`, `int8_ckpt=True`, Triton)
  6. `unified_1b_micro2` (`B_micro=2, K=4`, `int8_ckpt=True`, Triton — **Idea B**)
  7. **`V=32k` LLM vocabulary check** (`B_micro=2, K=4`, `M ∈ {2048, 7300} MiB`, `tied_adafactor_emb=True` for `unified_1b` & `bf16_adafactor` vs. `bf16_adamw` — **Idea F**).
- **Outputs:** `results/v0_22_iso_vram/phase0_vram_probe.json` and `results/v0_22_iso_vram/PHASE0_VRAM_MAP.md`.
- **Gate:** Verified exact max fitting `n_linear_params`, `nvml_proc_mib`, `peak_alloc_mib`, `step_ms_median`, and projected hours for `2.5k` and `10k` steps.

### Phase 1 — Memory-Constrained Scaling Law & Long-Horizon Crossover (`0.5 / 1.0 / 2.0 GiB`)
- **What:**
  - Tune width-scaled learning rates for all 4 methods at the `0.5`, `1.0`, and `2.0 GiB` max-fitting models from Phase 0.
  - Run `2.5k` steps across all 4 methods and `10k` steps at `0.5` & `1.0 GiB` (multi-seed on the primary crossover point).
  - Run clean controlled ablations at `1.0 GiB` for **Idea A** (`Det RNE` vs. `SR → RNE` vs. `SR`) and **Idea B** (`B_micro=2, K=4` vs. true `B=8` both iso-param and iso-VRAM).
- **Gate:** Iso-VRAM `Unified-1B` beats max-VRAM `BF16+AdamW`, `Ternary STE+AdamW`, and `BF16+Adafactor+SR` on full 5M-token non-overlapping val/test BPC at both `2.5k` and `10k` steps.

### Phase 2 — Full 8 GiB GPU-Max-Memory Hero Runs (`enwik8`)
- **Models:**
  - **Baseline 1 (`paper_v021` best):** `large` (`84.9M`) `Unified-1B+Triton` (`1.6801` BPC, `451 MiB`)
  - **Baseline 2a (pure scale-up):** GPU-max-memory `Unified-1B+Triton` (exact `v0.21` recipe)
  - **Baseline 2b (upgraded):** GPU-max-memory `Unified-1B+` (winning Idea A/B recipe from Phase 1)
  - **Iso-Wall-Clock Intermediate:** An intermediate ternary size exceeding `BF16+AdamW`'s 8 GiB ceiling, chosen to test winning on *both* fixed VRAM and fixed wall-clock hours
  - **16-Bit / QAT Competitors:** GPU-max-memory `BF16+AdamW`, `Ternary STE+AdamW`, and `BF16+Adafactor+SR`
- **Gate:** Log intermediate checkpoints and evaluate on full 5M-token val/test splits; report both **Val BPC vs. Tokens (iso-token)** and **Val BPC vs. Wall-Clock Hours (iso-time)**.

### Phase 3 — Realistic LLM Vocabulary Check (`V=32k` BPE, Idea F)
- **What:** Validate the iso-VRAM parameter advantage and loss win on a `32k` BPE dataset (e.g., WikiText-103 or FineWeb-Edu slice) using `TiedBF16AdafactorEmbedding`.
- **Gate:** Confirm that the ternary training-memory advantage holds beyond byte-level `enwik8`.
