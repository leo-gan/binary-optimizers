# v0.19 Block D1 Results — Longer Token Horizon (`small` 14.2M, 10,000 Steps = 40.96M Tokens, ~2.9 tok/param)

Config: `small` (`L=8, d=384, h=6`), `steps=10000`, `warmup=250`, `B=8, T=512`, `seed=42`, `weight_decay=0.01`, `residual_depth_init=True`.

| Arm ID | Mode | LR | Pers (MiB) | Alloc (MiB) | 2.5k BPC | 5k BPC | 7k BPC | 10k Val BPC | Test BPC | `sqrt(v)==0` | Flip Rate | Sat Frac | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1_small_bf16_adamw_10k` | `bf16_adamw` | 0.001 | 164.3 | 349.3 | 1.9965 | 1.6943 | 1.6090 | **1.5489** | 1.5356 | — | — | — | 1151.4 |
| `D1_small_bf16_adam8bit_10k` | `bf16_adam8bit` | 0.001 | 56.7 | 303.1 | 2.0006 | 1.7104 | 1.6232 | **1.5634** | 1.5512 | 0.0000 | — | — | 1800.3 |
| `D1_small_ternary_adam8bit_10k` | `ternary_adam8bit` | 0.03 | 46.3 | 297.2 | 1.9385 | 1.6912 | 1.6129 | **1.5488** | 1.5345 | 0.0311 | 0.0003 | 0.0113 | 2134.1 |
| `D1_small_ternary_rms8bit_10k` | `ternary_rms8bit` | 0.03 | 32.6 | 286.5 | 1.9381 | 1.7005 | 1.6204 | **1.5599** | 1.5440 | 0.0352 | 0.0016 | 0.0056 | 2039.5 |
