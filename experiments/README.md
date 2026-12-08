# Experiments

Research runs for **fully binary / ternary training**: discrete **networks** and
discrete **optimizers** (latent-free). See the project [README](../README.md),
[docs/PLAN.md](../docs/PLAN.md), and the Swarm explainer
[docs/SWARM_OPTIMIZER.md](../docs/SWARM_OPTIMIZER.md).

## Ladder

| Path | Role |
|------|------|
| `v0_1` | Unary ±1 Swarm (existence) |
| `v0_2` | Place-value binary bits |
| `v0_3` | Carry-safe integer register (default scaffold) |
| `v0_4` | Balanced ternary place-value |
| `v0_5_width_register` / `v0_5_width_unary` | WP1 width atlas |
| `v0_6_encoding` | WP2 encoding atlas (MNIST) |
| `v0_7_cifar_encoding` | WP3 sparse CIFAR fixed vs exp/mant |
| `v0_8_unary_link` … `v0_12_unary_cifar` | Unary link Swarm ladder |
| `v0_13_pathway` | Pathway optimizer + PathwayNorm; isolation **FAIL** (motif ≉ LN) |
| `v0_14_motif_diagnostic` | Path B Stage 1: permutation-invariant motif reuse & zero-shot snapping (**STRUCTURAL PASS**) |
| `v0_15_assembly_layer` | Path B Stage 2: from-scratch Assembly-by-Construction (**PASS**: 0.386 bpw iso-bits = 79.90% vs 79.98% 1-bit) |
| `v0_16_latent_free_assembly` | Path B Stage 3A: latent-free Motif-ED & Scalar-ED controls (`83.84%` Scalar-ED @ `5.8 MB` vs `85.45%` FP32 @ `24.9 MB`) |
| `v0_17_timr_crossover` | TIMR crossover vs. FP32 (**PASS**: 1.58-bit `TernaryED` `85.98%` @ `6.5 MB` & `86.85%` @ `13.2 MB` vs FP32 `85.81%` @ `24.9 MB`) |
| `ste_vs_swarm` | Optional STE comparison (not the main goal) |

Each package has `PROTOCOL.md`, `train.py`, and usually tests. Shared helpers:
`_width_atlas_common.py`. Notes: `v0_5_NOTES.md`, `v0_6_NOTES.md`, `v0_7_NOTES.md`.

## Protocol

Default train budget is **pure wall-clock** (`docs/TRAIN_BUDGET.md`). Re-runs under
a new protocol get new experiment IDs (`docs/EXPERIMENT_VERSIONS.md`).
