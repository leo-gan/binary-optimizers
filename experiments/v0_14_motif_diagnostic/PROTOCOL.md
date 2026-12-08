# Experiment v0.14 — Motif-Reuse Diagnostic (Path B, Stage 1)

**Path:** `experiments/v0_14_motif_diagnostic/`  
**Runner:** `experiments/v0_14_motif_diagnostic/run.py`  
**Results:** `results/v0_14_motif_diagnostic/summary.json` (+ `RESULTS.md`)

## Question

Before designing an Assembly-by-Construction binary network or discrete assembly
optimizer, test the foundational premise:

> Do *accurate*, trained 1-bit binary neural networks naturally exhibit
> **reusable local binary motifs** (lower permutation-invariant block entropy
> and Hamming codebook error than random $\pm 1$ matrices of the exact same
> shape), and how much task accuracy survives **zero-shot snapping** of weights
> onto a small binary motif library $D \in \{\pm 1\}^{K \times B}$?

## Why not `zlib` (lesson from `v0_13`)

`v0_13` measured `zlib` on flat packed bitstrings, which is blind to hidden-unit
permutations and insensitive to local structure. Here we measure **exact
permutation-invariant local motif statistics** directly on weight blocks:

- **Conv layers:** natural $3 \times 3$ spatial kernels ($B = 9$ bits; e.g.
  `SmallBitConvNet.conv2` has $128 \times 64 = 8{,}192$ kernels out of only
  $2^9 = 512$ possible patterns, or $256$ up to sign flip).
- **Linear layers:** non-overlapping $B$-bit input slices ($B \in \{8, 16\}$)
  plus 2-D $4 \times 4$ image patches ($B = 16$) for MNIST `fc1`.

## Benchmarks

| Arm | Model | Dataset | Recipe |
|-----|-------|---------|--------|
| `mnist_mlp` | 1-bit STE MLP (`784→256→10`, `BitLinear(scale=True)` + BN) | MNIST | Adam `lr=3e-3`, CosineLR, 15 epochs |
| `cifar_conv` | `SmallBitConvNet` (`3→64→128` `BitConv2d` + `8192→256→10` `BitLinear`, `scale=True`) | CIFAR-10 | Adam `lr=2e-3`, CosineLR, aug (`RandomCrop+Flip`), 40 epochs |

Every layer is compared against:
1. **Random $\pm 1$ null control** with identical `(num_blocks, B, K)` to remove
   the finite-codebook sphere-covering baseline.
2. **Noise-matched random bit-flip control** at the exact same Hamming error
   rate $\epsilon(K)$ as motif snapping, to test whether the motif codebook
   preserves semantically important bits better than uniform bit noise.

## Metrics

- **Normalized block entropy** $H / \log_2(\min(N_b, 2^B)) \in [0, 1]$ (for $B \le 12$, both unsigned and sign-canonicalized `m ≡ -m`).
- **Top-$K$ exact coverage:** fraction of blocks exactly matching the $K$ most frequent motifs.
- **Hamming $k$-means error** $\epsilon_{\text{trained}}(K)$ vs $\epsilon_{\text{random}}(K)$, and null gap $\Delta\epsilon(K) = \epsilon_{\text{random}}(K) - \epsilon_{\text{trained}}(K)$ (unsigned and sign-invariant $w \approx s_i d_{c_i}$).
- **Effective bits per weight (bpw):** $(\log_2 K)/B$ (unsigned) or $(1 + \log_2 K)/B$ (sign-invariant), plus library amortized cost $K/N_b$.
- **Zero-shot snapped test accuracy** (per-layer and all-layers) vs baseline and vs noise-matched random bit flips.

## Pre-registered Pass / Fail Gate (Gate 1)

- **Strong PASS:** Trained weights beat random $\pm 1$ null by
  $\Delta\epsilon(K) \ge 0.03$ (≥3 pp lower Hamming error) at $K \in \{16, 32\}$
  *and* zero-shot snapping retains **$\ge 90\%$ of baseline accuracy** at
  $< 0.75$ bpw while beating noise-matched random bit flips.
- **Structural PASS:** Spatial conv kernels ($B=9$) pass strongly while flat
  linear slices sit near the random null (shows where motifs naturally arise and
  that dense layers require explicit *assembly-by-construction* in Stage 2).
- **FAIL:** Trained weights match random $\pm 1$ matrices across all layers
  ($\Delta\epsilon < 0.015$) and snapping gives no edge over random bit noise —
  meaning standard STE does not naturally induce motifs (Stage 2 would have to
  create them constructively).

## Reproduce

```bash
# unit tests (no datasets required)
pytest experiments/v0_14_motif_diagnostic/test_v0_14_motif_diagnostic.py -q

# fast smoke run
python experiments/v0_14_motif_diagnostic/run.py --quick

# full diagnostic (uses CUDA automatically when available)
python experiments/v0_14_motif_diagnostic/run.py
```
