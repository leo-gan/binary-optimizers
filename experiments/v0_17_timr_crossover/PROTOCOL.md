# Experiment v0.17 — TIMR Crossover vs. Full-Precision FP32 (`ScalarED` 1-bit & 1.58-bit Ternary)

**Path:** `experiments/v0_17_timr_crossover/`  
**Core module:** `experiments/v0_17_timr_crossover/ternary_ed.py`  
**Runner:** `experiments/v0_17_timr_crossover/train.py`  
**Results:** `results/v0_17_timr_crossover/multiseed_summary.json` (and `summary.json`) + `RESULTS.md`

## Question

In `v0_16`, unconstrained 1-bit `scalar_ed_wide_int8` (`5.42M` connections,
`5.84 MB` persistent state — **4.3× less** than `fp32_adam`'s `24.91 MB`) reached
**83.84% ± 0.13%**, within **1.61 pp** of the full-precision FP32 ceiling
(**85.45% ± 0.26%**, `85.81%` on seed 42).

Now we test the **TIMR crossover hypothesis** directly:

> Under **strictly less than half** of `fp32_adam`'s persistent training memory
> (`< 13.5 MB` vs. `24.91 MB`), can a **5.1× wider** (`11.0M`-connection)
> latent-free **1-bit** or **1.58-bit ternary** Error-Diffusion ConvNet
> **match or beat full-precision `fp32_adam` (`85.81%`)**?

## Ternary Error Diffusion (`TernaryED`)

- **Weight storage (real GPU packing):** 2 bits/trit (`{-1, 0, +1}` encoded as
  `{0, 1, 2}`, packed 4 trits per `uint8` byte = `0.25 B/conn`).
- **Residual storage:** `int8` symmetric `[-127, 127]` on `[-e_max, e_max]`
  with unbiased stochastic rounding (`1.00 B/conn`, `e_max = 1.0`, since ternary
  boundary distance is `0.5` — half of binary's `1.0`).
- **Total persistent training state:** **`~1.25 B/conn`** (~9.6× smaller than
  FP32 + Adam's `12.01 B/conn`, zero FP32 master weights, zero per-weight Adam
  moments).
- **Update rule:**
  1. Per-output-channel RMS gradient normalization: $\hat{g} = g / (\mathrm{RMS}_{\text{ch}}(g) + \varepsilon)$.
  2. Candidate: $u = w + e - \eta \, \hat{g}$.
  3. Ternary snap: $w_{\text{new}} = \mathrm{round}(\mathrm{clip}(u, -1, 1)) \in \{-1, 0, +1\}$.
  4. Exact error diffusion: $e_{\text{new}} = \mathrm{SR}_{\text{int8}}(\mathrm{clip}(u - w_{\text{new}}, -e_{\max}, e_{\max}))$.

## Arms (CIFAR-10, 40 epochs, 3-seed confirmation: seeds `42, 0, 1`)

| Arm | Shape | Connections | Persistent MB (vs FP32 Adam) | Source |
|---|---|---:|---:|---|
| `fp32_adam` | `64,128,256` | 2,175,168 | `24.91 MB` (`1.00×`) | Reused `v0_16` (`85.45% ± 0.26%`) |
| `fp32_sgd_m` | `64,128,256` | 2,175,168 | `16.61 MB` (`0.67×`) | New (`SGD lr=0.05, mom=0.9, wd=5e-4`) |
| `bit_1bpw` | `64,128,256` | 2,175,168 | `24.91 MB` (`1.00×`) | Reused `v0_15`/`v0_16` (`79.99% ± 0.01%`) |
| `scalar_ed_1bit_5M` | `104,200,408` | 5,416,488 | `5.84 MB` (`0.23×`) | Reused `v0_16` (`83.84% ± 0.13%`) |
| `ternary_ed_5M` | `104,200,408` | 5,416,488 | `~6.5 MB` (`0.26×`) | New (iso-width vs 1-bit) |
| `scalar_ed_1bit_11M` | `144,288,576` | 10,999,728 | `~11.8 MB` (`0.47×`) | New (TIMR crossover 1-bit) |
| `ternary_ed_11M` | `144,288,576` | 10,999,728 | `~13.1 MB` (`0.53×`) | New (TIMR crossover 1.58-bit) |

## Pre-registered Crossover Gate

- **TIMR Crossover PASS:** `scalar_ed_1bit_11M` or `ternary_ed_11M` matches or
  beats `fp32_adam` (**≥ 85.45%** 3-seed mean / **≥ 85.81%** seed-42) using
  **≤ 55% of `fp32_adam`'s persistent training state** (`< 13.5 MB` vs `24.91 MB`),
  and approaches or beats `fp32_sgd_m` (`16.61 MB`).
- **Ternary Advantage Check:** `ternary_ed_5M` beats `scalar_ed_1bit_5M` (`83.84%`).

## Reproduce

```bash
pytest experiments/v0_17_timr_crossover/test_v0_17_timr_crossover.py -q
.venv/bin/python experiments/v0_17_timr_crossover/train.py --seeds 42 0 1
```
