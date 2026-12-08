# Experiment v0.16 — Latent-Free Parallel Assembly Optimizer (Path B, Stage 3A)

**Path:** `experiments/v0_16_latent_free_assembly/`  
**Core module:** `experiments/v0_16_latent_free_assembly/latent_free.py`  
**Runner:** `experiments/v0_16_latent_free_assembly/train.py`  
**Results:** `results/v0_16_latent_free_assembly/summary.json` (+ `RESULTS.md`)

## Question

Stage 2 (`v0_15_assembly_layer`) proved that sub-1-bit Assembly-by-Construction
layers (`0.32–0.39 bpw`) match unconstrained 1-bit `SmallBitConvNet` at
iso-total-bits (`79.90%` vs `79.98%`), but Stage 2 still kept FP32 latent
weights + FP32 Adam (`12 B/conn` persistent state, `16 B/conn` with grad).

Stage 3A removes the FP32 latent weight matrix and FP32 Adam moments completely
to connect Path B directly back to the **TIMR / training-memory** hypothesis:

> Can we train `SmallAssemblyConvNet` **latent-free** — storing only packed
> discrete motif assignments (`1 byte/block`) plus a **low-bit stochastically
> rounded Error-Diffusion residual buffer** (`int8` = `1 B/conn`, `int4` =
> `0.5 B/conn`, `int2` = `0.25 B/conn`) — and match Stage 2 / 1-bit baseline
> accuracy at **4×–20× lower persistent training memory**?

## Algorithm: Motif-Space Error Diffusion (`Motif-ED`)

Generalizes **Error Diffusion** (Bonin, Oct 2026) and **ECO** (Nikdan et al.,
Jan 2026) from scalar weights to discrete binary motifs $D \in \{\pm 1\}^{K \times B}$:

- **Persistent state per layer (no FP32 `weight`, no per-weight Adam `m, v`):**
  1. `packed_code` (`uint8 [N_b]`): 7-bit motif index $c_i$ + 1-bit sign $s_i$
     (`0.0625 B/conn` for $B=16$, `0.111 B/conn` for $B=9$).
  2. `residual` (quantized buffer $e_i \in [-e_{\max}, e_{\max}]^B$): stored as
     real packed `int8` (`1.0 B/conn`), packed `int4` (`0.5 B/conn`), or packed
     `int2` (`0.25 B/conn`) using unbiased **stochastic rounding** on symmetric
     zero-centered grids.
  3. Tiny 1-D / library parameters: per-channel positive scale $\alpha$
     (`out` floats), BatchNorm, and shared library `motif_logits` (`K × B`
     floats — `< 2 KB` for a 2.1M-weight layer, frozen in Phase 2).

- **Parallel update step (1 forward + 1 backward, all blocks simultaneously):**
  1. Reconstruct unit binary blocks $w_i = s_i D_{c_i}$; forward uses
     $W_{\text{eff}} = \alpha \cdot w_i$.
  2. Normalize block gradient per output channel RMS:
     $\hat{g}_i = g_i / (\mathrm{RMS}_{\text{ch}}(g) + \varepsilon)$ (replaces
     Adam's `v` buffer with 0 persistent per-weight bytes).
  3. Candidate in registers: $u_i = w_i + e_i - \eta \, \hat{g}_i$.
  4. Parallel motif match (one GEMM `u @ D.T`):
     $(c_i^{\text{new}}, s_i^{\text{new}}) = \arg\max_{k, s} \langle u_i, s D_k \rangle$,
     $w_i^{\text{new}} = s_i^{\text{new}} D_{c_i^{\text{new}}}$.
  5. Exact vector error diffusion + unbiased stochastic quantization:
     $e_i^{\text{new}} = \mathrm{SR}_b\bigl(\mathrm{clip}(u_i - w_i^{\text{new}}, -e_{\max}, e_{\max})\bigr)$.
  6. In Phase 1 (first 25% of epochs), update tiny `motif_logits` using exact
     `grad_D = signed_assign.T @ g`; freeze `D` in Phase 2.

## Honest Memory Accounting

We report **real `tensor.nbytes`** of all persistent tensors (model parameters +
buffers + optimizer state) on GPU, **not** paper estimates, alongside peak GPU
VRAM (`torch.cuda.max_memory_allocated()`):

| Regime | Persistent B/conn (approx) | 2.18M model | 5.42M model |
|---|---:|---:|---:|
| 1-bit STE + Adam (`bit_1bpw`) | `12.0 B` (`W + m + v`) | `26.1 MB` | `65.0 MB` |
| `Motif-ED` (`int8` residual) | `~1.06 B` | `~2.4 MB` | `~5.8 MB` |
| `Motif-ED` (`int4` packed residual) | `~0.56 B` | `~1.3 MB` | `~3.1 MB` |
| `Motif-ED` (`int2` packed residual) | `~0.31 B` | `~0.7 MB` | `~1.7 MB` |

## Pre-registered Gate 3 Criteria

- **Gate 3A (Latent-free fidelity):** At iso-shape (`K=16`), latent-free
  `Motif-ED (int8)` and `Motif-ED (int4)` stay within **≤ 2.5 pp** of Stage 2
  FP32 VQ-STE (`77.47%`) with zero FP32 master weights on binary layers.
- **Gate 3B (TIMR / memory win):** Wider latent-free `Motif-ED (int4)`
  (`104, 200, 408`, 5.42M connections, **~3.1 MB** persistent state — **>8×
  smaller** than 1-bit `SmallBitConvNet + Adam`'s 26.1 MB!) stays within
  **≤ 1.5 pp** of (or beats!) `bit_1bpw` (`79.98%`).

## Reproduce

```bash
pytest experiments/v0_16_latent_free_assembly/test_v0_16_latent_free_assembly.py -q
.venv/bin/python experiments/v0_16_latent_free_assembly/train.py --quick
.venv/bin/python experiments/v0_16_latent_free_assembly/train.py
```
