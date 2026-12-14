# v0.19 Stage 1 (Gate 1) Results — `medium` 32.1M, 1,000 Steps (`enwik8`)

Unified schedule across all arms: `steps=1000`, `warmup=50`, `B=8`, `T=512` (`4.10M` tokens), `seed=42`, `weight_decay=0.01`.

| Arm ID | Mode | Depth Init | `v_quant` | LR | Pers (MiB) | B/p | Alloc (MiB) | Resv (MiB) | Step-500 BPC | Step-1000 BPC | `sqrt(v)==0` | Flip Rate | Sat Frac | Time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_bf16_adamw_lr2e-4` | `bf16_adamw` | True | `linear` | 0.0002 | 370.6 | 12.00 | 671.1 | 800.0 | 2.5025 | **2.1943** | — | — | — | 208.4 |
| `A_bf16_adamw_lr4e-4` | `bf16_adamw` | True | `linear` | 0.0004 | 370.6 | 12.00 | 671.1 | 800.0 | 2.4741 | **2.1763** | — | — | — | 210.0 |
| `A_bf16_adamw_lr8e-4` | `bf16_adamw` | True | `linear` | 0.0008 | 370.6 | 12.00 | 670.3 | 836.0 | 2.4795 | **2.1836** | — | — | — | 210.6 |
| `A_bf16_adamw_lr1.5e-3` | `bf16_adamw` | True | `linear` | 0.0015 | 370.6 | 12.00 | 670.3 | 836.0 | 2.6088 | **2.2754** | — | — | — | 211.2 |
| `A_bf16_adam8bit_lin_lr2e-4` | `bf16_adam8bit` | True | `linear` | 0.0002 | 126.6 | 4.03 | 469.6 | 536.0 | 2.5298 | **2.1974** | 0.0000 | — | — | 327.9 |
| `A_bf16_adam8bit_lin_lr4e-4` | `bf16_adam8bit` | True | `linear` | 0.0004 | 126.6 | 4.03 | 469.6 | 536.0 | 2.4827 | **2.1817** | 0.0000 | — | — | 329.7 |
| `A_bf16_adam8bit_lin_lr8e-4` | `bf16_adam8bit` | True | `linear` | 0.0008 | 126.6 | 4.03 | 469.6 | 536.0 | 2.5140 | **2.1940** | 0.0000 | — | — | 330.0 |
| `A_bf16_adam8bit_lin_lr1.5e-3` | `bf16_adam8bit` | True | `linear` | 0.0015 | 126.6 | 4.03 | 469.6 | 536.0 | 2.6537 | **2.3128** | 0.0004 | — | — | 330.0 |
| `A_bf16_adam8bit_log_lr8e-4` | `bf16_adam8bit` | True | `log` | 0.0008 | 126.6 | 4.03 | 475.1 | 538.0 | 2.5084 | **2.1932** | 0.0000 | — | — | 353.5 |
| `A_ternary_adam8bit_lin_lr0.015` | `ternary_adam8bit` | True | `linear` | 0.015 | 102.7 | 3.25 | 450.0 | 504.0 | 2.5645 | **2.2062** | 0.0000 | 0.0001 | 0.0003 | 394.1 |
| `A_ternary_adam8bit_lin_lr0.03` | `ternary_adam8bit` | True | `linear` | 0.03 | 102.7 | 3.25 | 450.0 | 504.0 | 2.5380 | **2.1916** | 0.0002 | 0.0004 | 0.0034 | 394.1 |
| `A_ternary_adam8bit_lin_lr0.05` | `ternary_adam8bit` | True | `linear` | 0.05 | 102.7 | 3.25 | 450.0 | 504.0 | 2.6721 | **2.3066** | 0.0016 | 0.0005 | 0.0082 | 394.3 |
| `A_ternary_adam8bit_log_lr0.03` | `ternary_adam8bit` | True | `log` | 0.03 | 102.7 | 3.25 | 450.1 | 504.0 | 2.5381 | **2.1915** | 0.0000 | 0.0003 | 0.0034 | 417.8 |
| `A_ternary_ed_depth_lr0.02` | `ternary_ed_158bit` | True | `linear` | 0.02 | 40.5 | 1.22 | 382.3 | 440.0 | 2.6015 | **2.2135** | — | 0.0011 | 0.0008 | 342.0 |
| `B_ternary_ed_nodepth_lr0.02` | `ternary_ed_158bit` | False | `linear` | 0.02 | 40.5 | 1.22 | 382.1 | 442.0 | 2.5848 | **2.2166** | — | 0.0011 | 0.0008 | 339.8 |
| `B_ternary_ed_nodepth_lr0.03` | `ternary_ed_158bit` | False | `linear` | 0.03 | 40.5 | 1.22 | 382.1 | 442.0 | 2.7132 | **2.3036** | — | 0.0018 | 0.0023 | 340.4 |
| `B_ternary_ed_depth_lr0.03` | `ternary_ed_158bit` | True | `linear` | 0.03 | 40.5 | 1.22 | 382.1 | 442.0 | 2.6877 | **2.2703** | — | 0.0017 | 0.0022 | 340.2 |
| `B_ternary_mom8bit_lr0.03` | `ternary_mom8bit` | True | `linear` | 0.03 | 71.6 | 2.24 | 421.4 | 476.0 | 3.7562 | **3.0985** | — | 0.0007 | 0.0219 | 364.9 |
| `B_ternary_rms8bit_linear_lr0.03` | `ternary_rms8bit` | True | `linear` | 0.03 | 71.6 | 2.24 | 424.9 | 476.0 | 2.4744 | **2.1227** | 0.0002 | 0.0022 | 0.0015 | 371.4 |
| `B_ternary_adam_fp32_lr0.03` | `ternary_adam_fp32` | True | `linear` | 0.03 | 285.5 | 9.22 | 639.2 | 694.0 | 2.5270 | **2.1807** | — | 0.0004 | 0.0034 | 357.5 |
| `B_ternary_eco_lr0.005` | `ternary_eco_158bit` | True | `linear` | 0.005 | 41.0 | 1.24 | 388.1 | 444.0 | 3.1539 | **2.9066** | — | 0.0000 | — | 352.4 |
| `B_ternary_eco_lr0.01` | `ternary_eco_158bit` | True | `linear` | 0.01 | 41.0 | 1.24 | 388.1 | 444.0 | 3.1553 | **2.9082** | — | 0.0000 | — | 352.8 |
| `B_ternary_eco_lr0.02` | `ternary_eco_158bit` | True | `linear` | 0.02 | 41.0 | 1.24 | 388.1 | 444.0 | 3.1565 | **2.9067** | — | 0.0000 | — | 354.9 |
| `B_ternary_lion_lr0.003` | `ternary_lion_ed` | True | `linear` | 0.003 | 71.6 | 2.24 | 421.4 | 476.0 | 2.6458 | **2.2328** | — | 0.0002 | 0.0003 | 369.9 |
| `B_ternary_lion_lr0.006` | `ternary_lion_ed` | True | `linear` | 0.006 | 71.6 | 2.24 | 421.4 | 476.0 | 2.5636 | **2.1934** | — | 0.0004 | 0.0054 | 369.9 |
| `B_ternary_lion_lr0.01` | `ternary_lion_ed` | True | `linear` | 0.01 | 71.6 | 2.24 | 421.4 | 476.0 | 2.7885 | **2.3826** | — | 0.0006 | 0.0139 | 370.1 |

## Block A Best Picks

```json
{
  "bf16_adamw_lr": 0.0004,
  "bf16_adamw_bpc": 2.1763,
  "bf16_adam8bit_lr": 0.0004,
  "bf16_adam8bit_v_quant": "linear",
  "bf16_adam8bit_bpc": 2.1817,
  "ternary_adam8bit_lr": 0.03,
  "ternary_adam8bit_v_quant": "log",
  "ternary_adam8bit_bpc": 2.1915
}
```
