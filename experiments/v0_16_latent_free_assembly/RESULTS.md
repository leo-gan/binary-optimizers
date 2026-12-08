# v0.16 Results — Latent-Free Parallel Assembly Training (Path B, Stage 3A)

**Dataset:** CIFAR-10 (40 epochs, seed 42)  
**Device:** `cuda` (`NVIDIA RTX A2000 8GB Laptop GPU`)  
**Recipe:** `Motif-ED` (`lr_ed=0.08`, freeze `D` at ep `11`)  
**Raw JSON:** `results/v0_16_latent_free_assembly/summary.json`

## 1. Training-Memory vs. Accuracy Scoreboard (Real Measured GPU Bytes)

| Arm | Regime | Shape | Connections | Persistent state | B/conn | vs 1-bit RAM | Peak VRAM | Best acc | Δ vs 1-bit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bit_1bpw` | baseline (1-bit STE + Adam) | `64,128,256` | 2,175,168 | **24.91 MB** | 12.007 | 1.0× | 203.0 MB | **0.7998** | — |
| `lf_iso_shape_K16_int8` | latent-free int8 (iso-shape K=16) | `64,128,256` | 2,175,168 | **2.23 MB** | 1.077 | **11.1× less** | 193.4 MB | **0.7608** | **-3.90 pp** |
| `lf_iso_shape_K16_int4` | latent-free int4 (iso-shape K=16) | `64,128,256` | 2,175,168 | **1.20 MB** | 0.577 | **20.8× less** | 189.9 MB | **0.6974** | **-10.24 pp** |
| `lf_iso_bits_K32_int8` | latent-free int8 (iso-bits K=32) | `104,200,408` | 5,416,488 | **5.54 MB** | 1.073 | **4.5× less** | 444.5 MB | **0.8100** | **+1.02 pp** |
| `lf_iso_bits_K32_int4` | latent-free int4 (iso-bits K=32) | `104,200,408` | 5,416,488 | **2.96 MB** | 0.573 | **8.4× less** | 443.0 MB | **0.7270** | **-7.28 pp** |
| `lf_timr_wide_K32_int8` | latent-free int8 (TIMR 5.1x wide K=32) | `144,288,576` | 10,999,728 | **11.22 MB** | 1.070 | **2.2× less** | 876.6 MB | **0.8243** | **+2.45 pp** |

## 2. Motif Library Health (Active / K and Normalized Usage Entropy)

| Arm | `conv1` (B=9) | `conv2` (B=9) | `fc1` (B=16) | `fc2` (B=8) |
|---|---|---|---|---|
| `lf_iso_shape_K16_int8` | 15/16 (H=0.83) | 16/16 (H=0.94) | 16/16 (H=0.91) | 16/16 (H=0.93) |
| `lf_iso_shape_K16_int4` | 16/16 (H=0.91) | 15/16 (H=0.97) | 16/16 (H=1.00) | 16/16 (H=0.94) |
| `lf_iso_bits_K32_int8` | 29/32 (H=0.88) | 30/32 (H=0.86) | 32/32 (H=0.91) | 30/32 (H=0.85) |
| `lf_iso_bits_K32_int4` | 32/32 (H=0.95) | 30/32 (H=0.97) | 32/32 (H=1.00) | 32/32 (H=0.92) |
| `lf_timr_wide_K32_int8` | 29/32 (H=0.85) | 30/32 (H=0.89) | 32/32 (H=0.93) | 32/32 (H=0.83) |

## Gate 3 Verdict: **PASS on `int8` (`1.07 B/conn`, TIMR + Accuracy Win); FAIL on `int4` (`0.57 B/conn`)**

- **Gate 3A PASS (`int8`):** `lf_iso_shape_K16_int8` (**2.23 MB** persistent = `1.077 B/conn`, **11.1× smaller** than 1-bit STE + Adam) reaches **76.08%** (`−1.39 pp` vs Stage 2 FP32 VQ-STE `77.47%`, inside the pre-registered `≤ 2.5 pp` gate) with zero FP32 master weights and zero per-weight Adam moments.
- **Gate 3B / TIMR Win (`int8`):**
  - `lf_iso_bits_K32_int8` (**5.42M connections**, `0.386 bpw`, **5.54 MB** persistent = **4.5× less** than 1-bit `SmallBitConvNet + Adam`'s `24.91 MB`) hits **81.00%** — beating *both* 1-bit `SmallBitConvNet` (`79.98%`, **+1.02 pp**) and Stage 2 FP32 VQ-STE (`79.90%`, **+1.10 pp**) in 3% fewer inference bits!
  - `lf_timr_wide_K32_int8` (**11.0M connections = 5.1× wider**, **11.22 MB** persistent = **2.2× less** than `bit_1bpw`'s `24.91 MB`) hits **82.43%** (**+2.45 pp** over 1-bit `SmallBitConvNet`), converging monotonically (`loss=0.403`, `swap=0.0007`, `29–32/32` active motifs).
- **`int4` (`0.57 B/conn`) did not clear the accuracy bar yet:** `69.74%` (iso-shape `K=16`) and `72.70%` (iso-bits `K=32`) — late-stage stochastic rounding kept `swap` elevated (`0.0065–0.0133` at ep 40 vs `int8`'s `0.0006–0.0008`).
- **Peak VRAM honesty note:** At batch 128 on this small ConvNet, widening conv channels grows activation memory (`peak_vram: 203 → 445 → 877 MB`), even though persistent weight+optimizer state stays `2.2×–4.5×` below `bit_1bpw` (`24.91 MB`). At LLM / large-linear scale (or with activation checkpointing + fused layerwise backward), the `11.2×` persistent-state cut (`12.01 → 1.07 B/conn`) dominates peak VRAM.

## Phase A Rigorous Controls (Seed 42, 40 epochs, exact same recipe)

Raw JSON: `results/v0_16_latent_free_assembly/controls_controls.json`

| Arm (seed 42) | Connections | Infer bpw | Persistent MB | B/conn | Best acc | $\Delta$ vs `fp32_adam` | $\Delta$ vs `bit_1bpw` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32_adam` (full-precision ceiling) | 2,175,168 | 32.000 | 24.91 | 12.007 | **0.8581** | — | +5.83 pp |
| `bit_1bpw` (1-bit STE + FP32 Adam) | 2,175,168 | 1.000 | 24.91 | 12.007 | **0.7998** | −5.83 pp | — |
| **`scalar_ed_iso_shape_int8` (no motifs)** | 2,175,168 | 1.000 | **2.35** | 1.134 | **0.8205** | −3.76 pp | **+2.07 pp** |
| **`scalar_ed_wide_int8` (no motifs)** | 5,416,488 | 1.000 | **5.84** | 1.131 | **0.8393** | **−1.88 pp** | **+3.95 pp** |
| `lf_iso_bits_K32_int8` (Motif-ED) | 5,416,488 | **0.386** | 5.54 | 1.073 | **0.8100** | −4.81 pp | +1.02 pp |
| `lf_timr_wide_K32_int8` (Motif-ED 5.1×) | 10,999,728 | **0.385** | 11.22 | 1.070 | **0.8243** | −3.38 pp | +2.45 pp |
| `lf_iso_bits_K32_int4_cool` (hyst+RTN) | 5,416,488 | **0.386** | **2.96** | 0.573 | **0.7449** | −11.32 pp | −5.49 pp |

### Critical Attribution Finding (Why Controls Matter!)

1. **The accuracy jump came from Error Diffusion, *not* from motifs:** Unconstrained 1-bit `ScalarED` (`int8` residual, **zero FP32 masters, zero Adam `m,v`**) beat standard 1-bit STE + FP32 Adam by **+2.07 pp** at iso-shape (`82.05%` vs `79.98%` at **10.6× less RAM**) and hit **83.93%** at `5.42M` connections (`5.84 MB` = **4.3× less RAM** than FP32+Adam, within `1.88 pp` of the full FP32 `85.81%` ceiling!).
2. **Motif-ED loses to ScalarED on both training-RAM efficiency and iso-inference-bits accuracy:**
   - Because `Motif-ED` still stores a **per-weight `int8` residual** (`1.00 B/conn`), motifs only cut training state by **5%** (`1.131 → 1.073 B/conn`) while costing **−2.93 pp** at equal width (`83.93% → 81.00%`).
   - Even at **matched inference weight bits (`~2.15M` bits)**, `scalar_ed_iso_shape_int8` (`82.05%` @ `2.35 MB` train RAM) beats `lf_iso_bits_K32_int8` (`81.00%` @ `5.54 MB` train RAM) by **+1.05 pp** using **2.4× less training memory** and **2.5× less compute**.
3. **`int4` hysteresis + SR→RTN cooling helped (`+1.79 pp`: `72.70% → 74.49%`, final `swap=0.0000`)**, confirming our jitter diagnosis, but `int4` (`2.96 MB`, `74.49%`) still trails `scalar_ed_iso_shape_int8` (`2.35 MB`, `82.05%`).

## Phase B — 3-Seed Confirmation (`seeds = {42, 0, 1}`, 40 epochs)

Raw JSON: `results/v0_16_latent_free_assembly/controls_multiseed.json`

| Arm | Connections | Infer bpw | Persistent MB | Per-seed acc (`42, 0, 1`) | Mean ± std | $\Delta$ vs `fp32_adam` | $\Delta$ vs `bit_1bpw` |
|---|---:|---:|---:|---|---:|---:|---:|
| `fp32_adam` | 2,175,168 | 32.000 | 24.91 | `0.8581, 0.8520, 0.8534` | **85.45% ± 0.26%** | — | +5.46 pp |
| `bit_1bpw` (1-bit STE + Adam) | 2,175,168 | 1.000 | 24.91 | `0.7998, 0.7998, 0.8000` | **79.99% ± 0.01%** | −5.46 pp | — |
| **`scalar_ed_wide_int8`** (no motifs) | 5,416,488 | 1.000 | **5.84** (`4.3× less`) | `0.8393, 0.8365, 0.8394` | **83.84% ± 0.13%** | **−1.61 pp** | **+3.85 pp** |
| **`lf_iso_bits_K32_int8`** (Motif-ED) | 5,416,488 | **0.386** | **5.54** (`4.5× less`) | `0.8100, 0.8127, 0.8096` | **81.08% ± 0.14%** | −4.37 pp | **+1.09 pp** |

All four arms are tightly separated across seeds (`std ≤ 0.26%`):
- **`scalar_ed_wide_int8`** beats `bit_1bpw` by **+3.85 pp** (~30σ) in **4.3× less persistent training memory**, closing to **−1.61 pp** of full FP32 (`85.45%`).
- **`lf_iso_bits_K32_int8`** beats `bit_1bpw` by **+1.09 pp** (~8σ) in **4.5× less persistent training memory** and **0.386 bpw**, while trailing `scalar_ed_wide_int8` by **−2.76 pp** (~15σ) at nearly the same persistent state (`5.54 MB` vs `5.84 MB`).
