# v0.17 Results — 3-Seed TIMR Crossover vs. Full-Precision FP32

**Dataset:** CIFAR-10 (40 epochs, seeds `42, 0, 1`)  
**Device:** `cuda` (`NVIDIA RTX A2000 8GB Laptop GPU`)  
**Raw JSON:** `results/v0_17_timr_crossover/multiseed_summary.json`

| Arm | Shape | Connections | Infer bpw | Persistent MB (vs Adam) | B/conn | Mean ± std | Δ vs Adam | Δ vs SGD-M | Peak VRAM (MB) | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32_adam` | `64,128,256` | 2,175,168 | 32.00 | 24.91 (1.0×) | 12.007 | **0.8545 ± 0.0026** | — | **-1.85 pp** | — | — |
| `fp32_sgd_m` | `64,128,256` | 2,175,168 | 32.00 | 16.61 (1.5× less) | 8.005 | **0.8730 ± 0.0036** | **+1.85 pp** | — | 312.4 | 225.7 |
| `bit_1bpw` | `64,128,256` | 2,175,168 | 1.00 | 24.91 (1.0× less) | 12.007 | **0.7999 ± 0.0001** | **-5.46 pp** | **-7.31 pp** | — | — |
| `scalar_ed_1bit_5M` | `104,200,408` | 5,416,488 | 1.00 | 5.84 (4.3× less) | 1.131 | **0.8384 ± 0.0013** | **-1.61 pp** | **-3.46 pp** | — | — |
| `ternary_ed_5M` | `104,200,408` | 5,416,488 | 1.58 | 6.49 (3.8× less) | 1.256 | **0.8584 ± 0.0020** | **+0.39 pp** | **-1.46 pp** | 494.4 | 580.9 |
| `scalar_ed_1bit_11M` | `144,288,576` | 10,999,728 | 1.00 | 11.84 (2.1× less) | 1.129 | **0.8510 ± 0.0025** | **-0.35 pp** | **-2.20 pp** | — | 955.1 |
| `ternary_ed_11M` | `144,288,576` | 10,999,728 | 1.58 | 13.15 (1.9× less) | 1.254 | **0.8697 ± 0.0016** | **+1.52 pp** | **-0.33 pp** | 711.2 | 949.5 |

## Per-Seed Breakdown

| Arm | Per-seed acc (`42, 0, 1`) | Mean sparsity |
|---|---|---:|
| `fp32_adam` | 0.8581, 0.8520, 0.8534 | — |
| `fp32_sgd_m` | 0.8746, 0.8764, 0.8681 | — |
| `bit_1bpw` | 0.7998, 0.7998, 0.8000 | — |
| `scalar_ed_1bit_5M` | 0.8393, 0.8365, 0.8394 | — |
| `ternary_ed_5M` | 0.8598, 0.8598, 0.8555 | 23.0% |
| `scalar_ed_1bit_11M` | 0.8487, 0.8545, 0.8498 | — |
| `ternary_ed_11M` | 0.8685, 0.8720, 0.8685 | 23.0% |

## Crossover Verdict

1. **vs. `fp32_adam` (0.8545 @ 24.91 MB):** `ternary_ed_11M` reaches **0.8697 ± 0.0016** @ **13.15 MB** (1.9× less persistent RAM, **+1.52 pp**) → **PASS**.
2. **vs. `fp32_sgd_m` (0.8730 @ 16.61 MB):** `ternary_ed_11M` uses 1.26× less persistent RAM and differs by **-0.33 pp** (trails SGD+momentum).
3. **Ternary vs. 1-bit `ScalarED` at matched width:** `ternary_ed_5M` vs `scalar_ed_1bit_5M` = **+2.00 pp** (0.8584 vs 0.8384); at 11M: **+1.87 pp** (0.8697 vs 0.8510).
4. **Interpretation & Tradeoffs:**
   - Even at `5.42M` connections (`6.49 MB` persistent, **3.8× less** than `fp32_adam` and **2.6× less** than `fp32_sgd_m`), `ternary_ed_5M` (`0.8584 ± 0.0020`) edges out `fp32_adam` (`0.8545 ± 0.0026`).
   - Adding a fair memory-lean vision baseline (`fp32_sgd_m`, `16.61 MB`, `8.005 B/c`) raises the FP32 bar on CIFAR-10 ConvNet from `85.45%` to **`87.30% ± 0.36%`**. At `13.15 MB` (`1.26×` less persistent state), `ternary_ed_11M` (`86.97% ± 0.16%`) closes to within **−0.33 pp** (within 1σ of `fp32_sgd_m`).
   - **Wall-clock & Peak VRAM caveat:** Because `TernaryEDConvNet` unpacks trits to FP32 and runs wider convs without activation checkpointing or fused layerwise updates, `ternary_ed_11M` uses higher peak GPU VRAM (`711.2 MB` vs `312.4 MB` for `fp32_sgd_m`) and `~4.2×` longer wall-clock (`949.5 s` vs `225.7 s`). Addressing peak GPU VRAM directly is the goal of `v0_18` (Transformer LM).
