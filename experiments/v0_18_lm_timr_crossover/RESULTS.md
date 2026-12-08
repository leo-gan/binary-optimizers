# v0.18 Results — Transformer LM Peak-VRAM TIMR Crossover (`enwik8`)

**Dataset:** `enwik8` (90M/5M/5M train/val/test, `B=8`, `T=512`, `2500` steps = `10.24M` tokens/arm, seed `42`)  
**Device:** `cuda` (`NVIDIA RTX A2000 8GB Laptop GPU`)  
**Raw JSON:** `results/v0_18_lm_timr_crossover/sweep_summary.json`

| Size | Mode | Lin Params | Persistent MB | B/p | Peak VRAM (MB) | Val BPC | Test BPC | Sparsity | Time (s) | Est. TFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small` | `bf16_adamw` | 14.2M | 164.3 | 12.00 | **348.3** | **1.9374** | 1.9189 | — | 294.6 | 1159.64 |
| `small` | `bf16_adam8bit` | 14.2M | 56.7 | 4.03 | **304.2** | **1.9309** | 1.9092 | — | 458.8 | 1159.64 |
| `small` | `ternary_ed_158bit` | 14.2M | 19.6 | 1.28 | **268.3** | **1.9817** | 1.9549 | 31.5% | 471.1 | 1159.64 |
| `small` | `ternary_adam8bit` | 14.2M | 47.0 | 3.31 | **307.2** | **1.9302** | 1.9104 | 29.9% | 542.9 | 1159.64 |
| `medium` | `bf16_adamw` | 32.1M | 370.6 | 12.00 | **676.3** | **1.7997** | 1.7879 | — | 535.4 | 2630.67 |
| `medium` | `bf16_adam8bit` | 32.1M | 126.6 | 4.03 | **471.7** | **1.8892** | 1.8712 | — | 826.8 | 2630.67 |
| `medium` | `ternary_ed_158bit` | 32.1M | 42.0 | 1.27 | **383.8** | **1.8793** | 1.8612 | 31.6% | 859.0 | 2630.67 |
| `medium` | `ternary_adam8bit` | 32.1M | 104.2 | 3.30 | **465.8** | **1.7728** | 1.7636 | 30.6% | 992.1 | 2630.67 |
| `large` | `bf16_adamw` | 84.9M | 976.7 | 12.00 | **1663.1** | **1.7287** | 1.7147 | — | 1098.7 | 6957.85 |
| `large` | `bf16_adam8bit` | 84.9M | 331.3 | 4.03 | **884.5** | **1.7422** | 1.7307 | — | 1708.5 | 6957.85 |
| `large` | `scalar_ed_1bit` | 84.9M | 96.9 | 1.14 | **641.2** | **1.8503** | 1.8336 | — | 1958.7 | 6957.85 |
| `large` | `ternary_ed_158bit` | 84.9M | 107.1 | 1.26 | **651.4** | **1.8786** | 1.8583 | 31.8% | 1754.6 | 6957.85 |
| `large` | `ternary_adam8bit` | 84.9M | 271.6 | 3.29 | **861.0** | **1.7447** | 1.7339 | 30.9% | 2099.1 | 6957.85 |

## Iso-Peak-VRAM Crossover Pairings

1. **~300–385 MB Peak VRAM (`medium ternary_ed_158bit`: 1.8793 BPC @ 383.8 MB Peak VRAM, 42.0 MB pers):**
   - vs `small bf16_adamw` (1.9374 BPC @ 348.3 MB peak / 164.3 MB pers): **BEATS by -0.0581 BPC** with 2.27× params, 0.91× Peak VRAM ratio, 3.9× less persistent RAM
   - vs `small bf16_adam8bit` (1.9309 BPC @ 304.2 MB peak / 56.7 MB pers): **BEATS by -0.0516 BPC** with 2.27× params, 0.79× Peak VRAM ratio, 1.4× less persistent RAM
2. **~650–675 MB Peak VRAM (`large ternary_ed_158bit`: 1.8786 BPC @ 651.4 MB Peak VRAM, 107.1 MB pers):**
   - vs `medium bf16_adamw` (1.7997 BPC @ 676.3 MB peak / 370.6 MB pers): **trails by +0.0789 BPC** with 2.64× params, 1.04× Peak VRAM ratio, 3.5× less persistent RAM
   - vs `large scalar_ed_1bit` (1.8503 BPC @ 641.2 MB peak / 96.9 MB pers): **trails by +0.0283 BPC** with 1.00× params, 0.98× Peak VRAM ratio, 0.9× less persistent RAM
3. **~465–675 MB Peak VRAM (Ternary + 8-bit Adam) (`medium ternary_adam8bit`: 1.7728 BPC @ 465.8 MB Peak VRAM, 104.2 MB pers):**
   - vs `medium bf16_adam8bit` (1.8892 BPC @ 471.7 MB peak / 126.6 MB pers): **BEATS by -0.1164 BPC** with 1.00× params, 1.01× Peak VRAM ratio, 1.2× less persistent RAM
   - vs `medium bf16_adamw` (1.7997 BPC @ 676.3 MB peak / 370.6 MB pers): **BEATS by -0.0269 BPC** with 1.00× params, 1.45× Peak VRAM ratio, 3.6× less persistent RAM
4. **~820–885 MB Peak VRAM (Ternary + 8-bit Adam) (`large ternary_adam8bit`: 1.7447 BPC @ 861.0 MB Peak VRAM, 271.6 MB pers):**
   - vs `large bf16_adam8bit` (1.7422 BPC @ 884.5 MB peak / 331.3 MB pers): **trails by +0.0025 BPC** with 1.00× params, 1.03× Peak VRAM ratio, 1.2× less persistent RAM
   - vs `medium bf16_adamw` (1.7997 BPC @ 676.3 MB peak / 370.6 MB pers): **BEATS by -0.0550 BPC** with 2.64× params, 0.79× Peak VRAM ratio, 1.4× less persistent RAM

*(Note: `Est. TFLOPs = 8 * N_linear * tokens / 1e12` for activation-checkpointed training.)*

## Diagnostic Ablation (1,000 Steps on `medium` 32.1M) & Key Takeaways

Before finalizing the 13-arm sweep, we ran controlled 1,000-step (`4.10M` token) ablations on `medium` (`results/v0_18_lm_timr_crossover/diagnostic.json` + gated `ternary_adam8bit` check):

| Arm (`medium`, 32.1M, 1,000 steps) | B/p | Peak VRAM (MB) | Step-500 Val BPC | Step-1000 Val BPC |
|---|---:|---:|---:|---:|
| `ternary_ed_158bit` (`lr=0.03`, no depth init, from pre-fix sweep) | 1.27 | 384.3 | 2.7803 | 2.3628 |
| `ternary_ed_158bit` (`lr=0.02`, `residual_depth_init=True`) | 1.27 | 383.6 | 2.6131 | **2.2200** |
| `ternary_eco_158bit` (`lr=0.02`, `residual_depth_init=True`) | 1.29 | 389.6 | 3.1629 | 2.9080 |
| `ternary_lion_ed` (`lr=0.01`, `residual_depth_init=True`) | 2.29 | 422.9 | 2.7914 | 2.3932 |
| `ternary_lion_ed` (`lr=0.02`, `residual_depth_init=True`) | 2.29 | 422.9 | 3.3328 | 2.8252 |
| `ternary_adam8bit` (`lr=0.015`, `residual_depth_init=True`) | 3.30 | ~465.8 | 2.5715 | 2.2131 |
| `ternary_adam8bit` (`lr=0.03`, `residual_depth_init=True`) | 3.30 | **465.8** | **2.5314** | **2.1826** |
| `bf16_adamw` (`lr=8e-4`, reference at step 1,000 of 2,500-step sweep) | 12.00 | 676.3 | 2.5511 | 2.2352 |

### Key Conclusions
1. **Depth-scaled residual initialization (`1 / sqrt(2 * n_layers)` on `wo` and `w_down`) is essential** for discrete Error-Diffusion Transformers (`2.3628 -> 2.2200` at step 1,000 on `medium`, and `2.0187 -> 1.8503` at step 2,500 on `large scalar_ed_1bit`).
2. **Momentum-free `TernaryED` (`1.27 B/p`) wins in ultra-tight VRAM (`~350–470 MB`), then hits a ~1.88 BPC wall:** `medium ternary_ed_158bit` (`1.8793 BPC @ 383.8 MB` peak) beats `small bf16_adamw` (`1.9374 BPC @ 348.3 MB` peak, `3.9×` more persistent RAM) and `medium bf16_adam8bit` (`1.8892 BPC @ 471.7 MB` peak), yet `large ternary_ed_158bit` plateaus at `1.8786 BPC` (`xl` stalled at `2.3368` by step 1,000).
3. **8-bit second-moment Adam preconditioning (`TernaryAdam8bit`, `3.30 B/p`) breaks the ceiling across all three scales:**
   - At `small` (`14.2M`): `1.9302 BPC` beats `bf16_adamw` (`1.9374`) and `bf16_adam8bit` (`1.9309`).
   - At `medium` (`32.1M`): **`1.7728 BPC`** beats iso-shape `bf16_adamw` (`1.7997`, **-0.0269 BPC**) in **3.6× less persistent RAM** (`104.2 vs 370.6 MB`) and **210 MB lower Peak VRAM** (`465.8 vs 676.3 MB`), and beats `bf16_adam8bit` (`1.8892`) by **-0.1164 BPC**.
   - At `large` (`84.9M`): **`1.7447 BPC`** matches `bf16_adam8bit` (`1.7422 @ 884.5 MB` peak) in lower Peak VRAM (`861.0 MB`) and `1.22×` less persistent RAM, and comes within `+0.0160 BPC` of `bf16_adamw` (`1.7287`) at **1.93× lower Peak VRAM** (`861.0 vs 1663.1 MB`) and **3.6× less persistent RAM** — while keeping exact **1.58-bit ternary inference weights (~30–31% sparsity)**.
4. **Honest wall-clock tradeoff:** Because unpacking 2-bit trits + blockwise 8-bit Adam updates run in pure PyTorch without custom fused CUDA kernels, `ternary_adam8bit` takes `~1.84–1.91×` longer wall-clock than `bf16_adamw` (`542.9–2099.1 s` vs `294.6–1098.7 s`) and `~1.18–1.23×` longer than `bf16_adam8bit`.
