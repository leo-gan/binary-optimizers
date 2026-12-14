# v0.19 Block D2 Results — 4-Width Peak-VRAM Pareto Scaling (`2,500` Steps, `enwik8`, seed `42`)

Config: `steps=2500`, `warmup=125`, `B=8, T=512` (`10.24M` tokens), `seed=42`, `weight_decay=0.01`, `residual_depth_init=True`.

| Arm ID | Size | Lin Params | Mode | LR | Pers (MiB) | Alloc (MiB) | Resv (MiB) | Val BPC | Test BPC | Time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `D2_small_ternary_rms8bit` | `small` | 14.2M | `ternary_rms8bit` | 0.03 | 32.6 | **286.5** | 314.0 | **1.9343** | 1.9154 | 515.9 |
| `D2_small_bf16_adam8bit` | `small` | 14.2M | `bf16_adam8bit` | 0.001 | 56.7 | **303.1** | 318.0 | **1.9581** | 1.9384 | 454.7 |
| `D2_small_bf16_adamw` | `small` | 14.2M | `bf16_adamw` | 0.001 | 164.3 | **349.3** | 424.0 | **1.9447** | 1.9228 | 292.0 |
| `ternary_rms8bit_s42` | `medium` | 32.1M | `ternary_rms8bit` | 0.03 | 71.6 | **424.9** | 494.0 | **1.7366** | 1.7214 | 944.4 |
| `D2_med_bf16_adam8bit_lr8e-4` | `medium` | 32.1M | `bf16_adam8bit` | 0.0008 | 126.6 | **469.6** | 536.0 | **1.9372** | 1.9167 | 823.8 |
| `bf16_adam8bit_s42` | `medium` | 32.1M | `bf16_adam8bit` | 0.0004 | 126.6 | **469.6** | 536.0 | **1.8520** | 1.8429 | 825.3 |
| `D2_med_bf16_adamw_lr8e-4` | `medium` | 32.1M | `bf16_adamw` | 0.0008 | 370.6 | **670.3** | 836.0 | **1.8486** | 1.8392 | 529.1 |
| `bf16_adamw_s42` | `medium` | 32.1M | `bf16_adamw` | 0.0004 | 370.6 | **671.1** | 800.0 | **1.9142** | 1.8889 | 530.0 |
| `D2_w640_ternary_rms8bit` | `w640` | 59.5M | `ternary_rms8bit` | 0.03 | 130.5 | **603.1** | 670.0 | **1.7049** | 1.6808 | 1497.2 |
| `D2_w640_bf16_adam8bit` | `w640` | 59.5M | `bf16_adam8bit` | 0.0006 | 232.6 | **686.7** | 750.0 | **1.8047** | 1.7982 | 1322.4 |
| `D2_large_ternary_rms8bit` | `large` | 84.9M | `ternary_rms8bit` | 0.03 | 185.3 | **754.8** | 828.0 | **1.7030** | 1.6928 | 1943.4 |
| `D2_large_bf16_adam8bit` | `large` | 84.9M | `bf16_adam8bit` | 0.0006 | 331.3 | **880.5** | 958.0 | **1.7622** | 1.7441 | 1706.8 |
| `D2_large_bf16_adamw` | `large` | 84.9M | `bf16_adamw` | 0.0006 | 976.7 | **1663.6** | 1834.0 | **1.7775** | 1.7628 | 1084.6 |
