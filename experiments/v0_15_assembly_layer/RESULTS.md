# v0.15 Results — Assembly-by-Construction From Scratch (Path B, Stage 2)

**Dataset:** CIFAR-10 (`SmallBitConvNet` vs `SmallAssemblyConvNet`, 40 epochs, seed 42)  
**Device:** `cuda` (`NVIDIA RTX A2000 8GB Laptop GPU`)  
**Raw JSON:** `results/v0_15_assembly_layer/summary.json`

## 1. Main Scoreboard (Iso-Shape & Iso-Total-Bits)

| Arm | Regime | Channels (`c1,c2,fc`) | Connections | Weight bpw | Total bits (vs 1-bit) | Best test acc | Δ vs 1-bit (pp) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bit_1bpw` | baseline (1-bit) | `64,128,256` | 2,175,168 | 1.000 | 2,211,168 (1.00×) | **0.7998** | — | 0.0 |
| `asm_iso_shape_K8` | iso-shape (K=8) | `64,128,256` | 2,175,168 | 0.257 | 595,440 (0.27×) | **0.7348** | **-6.50** | 245.2 |
| `asm_iso_shape_K16` | iso-shape (K=16) | `64,128,256` | 2,175,168 | 0.322 | 735,552 (0.33×) | **0.7747** | **-2.51** | 253.4 |
| `asm_iso_shape_K32` | iso-shape (K=32) | `64,128,256` | 2,175,168 | 0.386 | 876,000 (0.40×) | **0.7605** | **-3.93** | 270.5 |
| `asm_iso_bits_K16` | iso-total-bits (K=16) | `112,224,448` | 6,655,824 | 0.321 | 2,200,512 (1.00×) | **0.7761** | **-2.37** | 538.2 |
| `asm_iso_bits_K32` | iso-total-bits (K=32) | `104,200,408` | 5,416,488 | 0.386 | 2,146,596 (0.97×) | **0.7990** | **-0.08** | 516.1 |

## 2. Motif Library Utilization (Active / K and Normalized Usage Entropy)

| Arm | `conv1` (B=9) | `conv2` (B=9) | `fc1` (B=16) | `fc2` (B=8) | Reseeded |
|---|---|---|---|---|---:|
| `asm_iso_shape_K8` | 8/8 (H=0.90) | 8/8 (H=0.96) | 8/8 (H=0.88) | 8/8 (H=1.00) | 2 |
| `asm_iso_shape_K16` | 15/16 (H=0.89) | 16/16 (H=0.91) | 16/16 (H=0.87) | 16/16 (H=0.99) | 0 |
| `asm_iso_shape_K32` | 28/32 (H=0.82) | 32/32 (H=0.93) | 32/32 (H=0.88) | 32/32 (H=0.99) | 7 |
| `asm_iso_bits_K16` | 16/16 (H=0.78) | 16/16 (H=0.85) | 16/16 (H=0.93) | 16/16 (H=0.99) | 6 |
| `asm_iso_bits_K32` | 32/32 (H=0.86) | 32/32 (H=0.92) | 32/32 (H=0.85) | 32/32 (H=0.99) | 7 |

## Gate 2 Verdict: **PASS**

- **Iso-shape PASS (pre-registered ≤ 3.0 pp at < 0.50 bpw):** `asm_iso_shape_K16` (**0.322 bpw**, 0.33× total bits) reaches **77.47%** (`−2.51 pp` vs 1-bit `79.98%`), a **+54.7 pp** jump over `v0_14` post-hoc snapping (`22.81%`). Even `K=8` (**0.257 bpw**, 0.27× total bits) reaches **73.48%**.
- **Iso-total-bits PASS (match 1-bit in ≤ total bits):** `asm_iso_bits_K32` (**5.42M connections** at **0.386 bpw**, **0.97×** total bits including libraries, scales, and BN) reaches **79.90%** (`−0.08 pp` vs `79.98%` 1-bit baseline) and is still improving at epoch 40 (`ep 30: 0.7791 → ep 40: 0.7990`).
- **Codebook health PASS (≥ 75% active):** **100% active motifs (`32/32`)** across all four layers in `asm_iso_bits_K32` (`H = 0.85–0.99`) and `98%` (`15–16/16`) in `asm_iso_shape_K16`.
- **Key dynamics finding:** **Two-phase Assembly** (slow motif discovery in epochs 1–10 at `motif_lr=1e-3`, then freezing `D` in epochs 11–40) eliminates late motif-flip shockwaves on shared blocks and `BatchNorm` running stats while beating fixed random codebooks.
