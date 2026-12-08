# Experiment v0.18 — Transformer LM True Peak-VRAM TIMR Crossover (`enwik8`)

**Path:** `experiments/v0_18_lm_timr_crossover/`  
**Modules:** `layers.py`, `model.py`, `train.py`  
**Tests:** `test_v0_18_lm_timr_crossover.py`

## Motivation

In `v0.17` (CIFAR-10 ConvNet), 1.58-bit `TernaryED` cut persistent state **1.9×–3.8×**
below `FP32 + Adam`, beating it by `+1.52 pp`, while wider convolutional activations
increased Peak GPU VRAM (`711 MB` vs `312 MB`). On Decoder-Only Transformers with
block-level activation checkpointing (`use_reentrant=False`) and fused
layerwise-backward updates, persistent parameter + optimizer state dominates **Peak
GPU VRAM (`torch.cuda.max_memory_allocated()`)**.

## Setup

- **Dataset:** `enwik8` (90M train / 5M validation / 5M test, byte-level `V = 256`,
  `< 1 MB` embedding/head overhead).
- **Metric:** Validation **bits per character** (`BPC = CE_loss / ln(2)`).
- **Model:** Pre-Norm BF16 GPT (`RMSNorm`, RoPE, SwiGLU, causal SDPA, block
  checkpointing, `T = 512`, `B = 8`).
- **Optimizer Families Tested:**
  1. `bf16_adamw` (`~12 B/param` persistent + global `4 B/param` grads)
  2. `bf16_adam8bit` (`~4.03 B/param`: BF16 SR weights + blockwise 8-bit `m, sqrt(v)`, fused layerwise backward)
  3. `scalar_ed_1bit` (`~1.14 B/param`: Bonin-style 1-bit packed signs + `int8` SR residual, fused layerwise backward)
  4. `ternary_ed_158bit` (`~1.27 B/param`: 2-bit packed trits + `int8` SR residual + per-row RMS, fused layerwise backward)
  5. `ternary_eco_158bit` (`~1.29 B/param`, diagnostic) & `ternary_lion_ed` (`~2.29 B/param`, diagnostic)
  6. `ternary_adam8bit` (`~3.30 B/param`: 2-bit packed trits + `int8` SR residual + blockwise 8-bit `m, sqrt(v)`, fused layerwise backward)

## Finalized 13-Arm Sweep & Reproduce

All discrete/ternary arms use `residual_depth_init=True` (`alpha_scale = 1 / sqrt(2 * n_layers)` on `wo` and `w_down`), `B = 8`, `T = 512`, `steps = 2500` (`10.24M` tokens), `warmup = 125`, `seed = 42`:
- `small` (14.2M): `bf16_adamw`, `bf16_adam8bit`, `ternary_ed_158bit` (`lr=0.02`), `ternary_adam8bit` (`lr=0.03`)
- `medium` (32.1M): `bf16_adamw`, `bf16_adam8bit`, `ternary_ed_158bit` (`lr=0.02`), `ternary_adam8bit` (`lr=0.03`)
- `large` (84.9M): `bf16_adamw`, `bf16_adam8bit`, `scalar_ed_1bit` (`lr=0.03`), `ternary_ed_158bit` (`lr=0.02`), `ternary_adam8bit` (`lr=0.03`)

```bash
pytest -q experiments/v0_18_lm_timr_crossover/
.venv/bin/python experiments/v0_18_lm_timr_crossover/train.py --calibrate
.venv/bin/python experiments/v0_18_lm_timr_crossover/train.py --diagnose
.venv/bin/python experiments/v0_18_lm_timr_crossover/train.py --sweep --sweep-steps 2500 --lr-ternary 0.02 --lr-scalar 0.03
.venv/bin/python experiments/v0_18_lm_timr_crossover/train.py --size large --mode ternary_adam8bit --steps 2500 --warmup-steps 125 --eval-every 500 --lr-main 0.03 --residual-depth-init
```
