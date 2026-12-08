# Experiment v0.15 — Assembly-by-Construction Layers From Scratch (Path B, Stage 2)

**Path:** `experiments/v0_15_assembly_layer/`  
**Layers:** `experiments/v0_15_assembly_layer/layers.py`  
**Runner:** `experiments/v0_15_assembly_layer/train.py`  
**Results:** `results/v0_15_assembly_layer/summary.json` (+ `RESULTS.md`)

## Question

Stage 1 (`v0_14_motif_diagnostic`) proved that trained 1-bit BNNs naturally form
reusable binary motifs in spatially structured layers, but post-hoc snapping at
small $K$ broke frozen BatchNorm statistics and left unstructured layers (`fc2`)
near random.

Stage 2 isolates **representation viability** before removing latent weights in
Stage 3:

1. **Iso-shape (sub-1-bit compression from scratch):** When `SmallAssemblyConvNet`
   is constrained *by construction* to assemble every block strictly from a small
   learned binary motif library $D \in \{\pm 1\}^{K \times B}$, how close does it
   get at **`0.26–0.39 bpw`** ($K \in \{8, 16, 32\}$) to an unconstrained 1-bit
   `SmallBitConvNet` (`1.00 bpw`) on CIFAR-10?
2. **Iso-total-bits (the scaling bet):** When we spend the saved weight bits on
   a **wider** `SmallAssemblyConvNet` (~2.4×–2.9× more connections) whose
   **total** stored bits (indices + signs + libraries + FP16 scales/BN) are
   $\le$ the 1-bit baseline's total bits, does it **match or beat** the 1-bit
   baseline?

## Layer Design (`AssemblyConv2d` / `AssemblyLinear`)

- Shared binary motif library per layer: $D = \mathrm{sign}(D_{\text{real}}) \in \{\pm 1\}^{K \times B}$.
  - Conv $3\times 3$: $B = 9$.
  - Linear `fc1`: $B = 16$ (aligned to two 8-pixel spatial rows of `conv2` feature maps).
  - Linear `fc2`: $B = 8$.
- Forward weight for block $i$: $\hat{w}_i = s_i \cdot D_{c_i} \in \{\pm 1\}^B$,
  where $(c_i, s_i) = \arg\max_k |\langle w_i, D_k \rangle|$, scaled by
  per-channel absmean $\alpha$ (identical to `BitConv2d`/`BitLinear`).
- Straight-through gradient trick:
  `w_eff = w_q + (W_real - W_real.detach())` — forward is **100% exact
  assembled motifs**, while backward sends exact STE gradients to **both**
  `W_real` (switching assignments) and `D_real` (evolving motifs).
- Two-phase Assembly schedule (avoiding late motif-flip shockwaves on shared
  blocks and `BatchNorm` running stats):
  - **Phase 1 (first 25% of epochs, e.g. ep 1–10):** motif library $D$ adapts
    slowly (`motif_lr = 1e-3`) with dead-motif reseeding.
  - **Phase 2 (remaining 75% of epochs, ep 11–40):** freeze $D$ so block
    assignments $C$, per-channel scales $\alpha$, and `BatchNorm` converge
    smoothly on the discovered vocabulary.

## Bit Accounting (Honest)

For a layer with $N_b$ blocks of length $B$ and library size $K$ (sign-invariant):

- **Index + sign bits:** $N_b \cdot (\lceil \log_2 K \rceil + 1)$
- **Library bits:** $K \cdot B$
- **Remainder bits** (if `in_features % B != 0`): exact `1` bit each
- **Overhead bits (counted explicitly in `total_bits`):** per-channel scales
  $\alpha$ + BatchNorm (`weight`, `bias`, `running_mean`, `running_var`) at 16
  bits each.

Iso-bit models pick the largest channel multiplier `w_mult` whose **`total_bits`**
(including library, scales, and BN) is $\le$ the 1-bit baseline's `total_bits`.

## Pre-registered Gate 2 Criteria

- **Iso-shape PASS:** At `< 0.50 bpw` ($K \in \{16, 32\}$), from-scratch
  `SmallAssemblyConvNet` stays within **≤ 3.0 pp** of unconstrained 1-bit
  `SmallBitConvNet` (and dramatically beats `v0_14` zero-shot snapping's
  `22.8% / 46.0%`).
- **Iso-bit PASS (strong):** Wider `SmallAssemblyConvNet` at `total_bits <=`
  1-bit baseline **matches or beats** 1-bit `SmallBitConvNet` test accuracy.
- **Codebook health:** Active motif utilization $\ge 75\%$ across major layers
  (`conv2`, `fc1`).

## Reproduce

```bash
# unit tests (no datasets required)
pytest experiments/v0_15_assembly_layer/test_v0_15_assembly_layer.py -q

# fast 2-epoch smoke
.venv/bin/python experiments/v0_15_assembly_layer/train.py --quick

# full 40-epoch CIFAR-10 Gate 2 suite on GPU
.venv/bin/python experiments/v0_15_assembly_layer/train.py
```
