# Rev2 Phase 2: FineWeb-Edu `V=32,000` 2×2 + `beta2^(1/4)` Diagnostic Sprint

- **Corpus:** `data/fineweb_edu_32k/` (`TinyLlama` 32k Llama-2 BPE, non-overlapping epoch loader).
- **Common setup:** `6L/d256/4H` (`4.8M` linear / `13.0M` total), `B_micro=2, K=4` (`B_eff=8`), `seq_len=512`, `steps=10000` (`40.96M` unique BPE tokens), `warmup=500`, `lr_min_ratio=0.01`, `int8_checkpoint=True`, pure `SR`, `seed=42`.

## 1. Causal Attribution Results (Full 5M Splits)

| Arm | Mode | `lr_main` | `lr_emb` | `block_beta2` | Full Val PPL | Full Test PPL | Val BPB | Test BPB | `flip` | `sat` | Alloc (MiB) | Train (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_bf16_adamw` | `bf16_adamw` | `0.0012` | `None` | 0.950000 | **70.19** | **71.03** | 1.5392 | 1.5330 | — | — | 672.2 | 20.9 |
| `P2_bf16_af_tied_b2raw` | `bf16_adafactor` | `0.0006` | `0.024` | 0.950000 | **109.76** | **110.55** | 1.7010 | 1.6920 | — | 0.00000 | 482.6 | 23.3 |
| `P2_bf16_af_tied_b2fix` | `bf16_adafactor` | `0.0006` | `0.024` | 0.987259 | **66.80** | **67.83** | 1.5212 | 1.5164 | — | 0.00000 | 482.6 | 23.5 |
| `P2_u1b_tied_b2raw_lr03` | `unified_1b` | `0.03` | `0.024` | 0.950000 | **124.02** | **125.17** | 1.7453 | 1.7367 | 0.00004 | 0.01071 | 478.3 | 34.0 |
| `P2_u1b_tied_b2fix_lr015` | `unified_1b` | `0.015` | `0.024` | 0.987259 | **90.86** | **91.84** | 1.6326 | 1.6254 | 0.00002 | 0.00980 | 478.3 | 33.1 |
| `P2_hybrid_u1b_emb8bit_lr015` | `hybrid_u1b_emb8bit` | `0.015` | `0.0012` | 0.987259 | **100.32** | **101.22** | 1.6685 | 1.6604 | 0.00002 | 0.00982 | 557.0 | 35.6 |
| `P2_hybrid_u1b_emb8bit_lr03` | `hybrid_u1b_emb8bit` | `0.03` | `0.0012` | 0.987259 | **84.17** | **85.20** | 1.6049 | 1.5984 | 0.00005 | 0.01045 | 557.0 | 36.4 |

## 2. Key Causal Deltas (Full 5M Test PPL)

- **Effect of `beta2^(1/4)` on `BF16+AF+SR` (`b2fix - b2raw`):** -42.72 PPL (67.83 vs 110.55)
- **Effect of `beta2^(1/4) + lr 0.015` on `U1B tied-AF`:** -33.33 PPL (91.84 vs 125.17)
- **Effect of momentum `8-bit AdamW` emb on `U1B` (`lr=0.015`):** +9.38 PPL (101.22 vs 91.84)
- **Hybrid `U1B (lr=0.015)` vs. `BF16+AdamW`:** +30.19 PPL (101.22 vs 71.03)
- **Hybrid `U1B (lr=0.03)` vs. `BF16+AdamW`:** +14.17 PPL (85.20 vs 71.03)
- **Hybrid `U1B (lr=0.03)` vs. `Hybrid U1B (lr=0.015)`:** -16.02 PPL (85.20 vs 101.22)

## 3. Strided Validation BPT Trajectory (`2k → 10k`)

| Arm | 2k | 4k | 6k | 8k | 10k |
|---|---:|---:|---:|---:|---:|
| `P2_bf16_adamw` | 7.2551 | 6.7694 | 6.4294 | 6.2322 | 6.1688 |
| `P2_bf16_af_tied_b2raw` | 7.6243 | 7.2821 | 7.0219 | 6.8648 | 6.8064 |
| `P2_bf16_af_tied_b2fix` | 7.0830 | 6.6066 | 6.3252 | 6.1589 | 6.1099 |
| `P2_u1b_tied_b2raw_lr03` | 7.7387 | 7.3618 | 7.1825 | 7.0325 | 6.9803 |
| `P2_u1b_tied_b2fix_lr015` | 7.3776 | 6.9905 | 6.7147 | 6.5672 | 6.5361 |
| `P2_hybrid_u1b_emb8bit_lr015` | 7.5393 | 7.1200 | 6.8855 | 6.7230 | 6.6765 |
| `P2_hybrid_u1b_emb8bit_lr03` | 7.4175 | 6.8855 | 6.6197 | 6.4771 | 6.4315 |
