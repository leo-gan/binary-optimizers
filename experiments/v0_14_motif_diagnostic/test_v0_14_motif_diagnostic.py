"""Unit tests for v0.14 motif-reuse diagnostic (no datasets required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from motifs import (  # noqa: E402
    apply_random_bit_flips,
    binarize_pm1,
    exact_motif_stats,
    extract_blocks,
    fit_binary_codebook,
    random_pm1_like,
    reconstruct_from_blocks,
)


def test_block_extract_and_reconstruct_roundtrip():
    # Conv 3x3
    w_conv = random_pm1_like(torch.empty(16, 8, 3, 3), seed=1)
    b, meta = extract_blocks(w_conv, mode="conv_kernel")
    assert b.shape == (16 * 8, 9)
    assert torch.equal(reconstruct_from_blocks(b, meta), w_conv)

    # Row chunks with remainder tail (e.g. 28*28=784 not divisible by 10)
    w_lin = random_pm1_like(torch.empty(12, 35), seed=2)
    b, meta = extract_blocks(w_lin, mode="row_chunks", block_size=8)
    assert b.shape == (12 * 4, 8)
    assert torch.equal(reconstruct_from_blocks(b, meta), w_lin)

    # 2-D patches on 28x28
    w_img = random_pm1_like(torch.empty(10, 28 * 28), seed=3)
    b, meta = extract_blocks(w_img, mode="patch2d", image_hw=(28, 28), patch_hw=(4, 4))
    assert b.shape == (10 * 49, 16)
    assert torch.equal(reconstruct_from_blocks(b, meta), w_img)


def test_codebook_recovers_exact_synthetic_motifs():
    # Build 2000 blocks from 8 distinct ±1 motifs (with random sign flips)
    gen = torch.Generator().manual_seed(7)
    true_motifs = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, -1, -1, -1, -1, -1, -1],
            [1, -1, 1, -1, 1, -1, 1, -1, 1],
            [1, 1, -1, 1, 1, -1, 1, 1, -1],
            [1, -1, -1, 1, -1, -1, 1, -1, -1],
            [1, 1, 1, 1, -1, -1, -1, -1, 1],
            [1, -1, 1, 1, -1, 1, -1, 1, -1],
            [1, 1, -1, -1, 1, 1, -1, -1, 1],
        ],
        dtype=torch.float32,
    )
    idx = torch.randint(0, 8, (2000,), generator=gen)
    signs = (torch.randint(0, 2, (2000,), generator=gen, dtype=torch.float32) * 2.0) - 1.0
    blocks = true_motifs[idx] * signs.unsqueeze(1)

    cb = fit_binary_codebook(blocks, k=8, sign_invariant=True, seed=0)
    assert cb.hamming_error == 0.0
    assert torch.equal(cb.reconstruct(), blocks)
    assert cb.active_motifs == 8

    # Exact entropy should be far lower than uniform over 256 sign-invariant patterns
    stats = exact_motif_stats(blocks, sign_invariant=True)
    assert stats["n_unique"] == 8
    assert stats["norm_entropy"] < 0.45
    assert stats["top_k_coverage"]["8"] == 1.0


def test_permutation_invariance():
    # Permuting rows (hidden neurons) must leave exact entropy and codebook error invariant
    blocks = random_pm1_like(torch.empty(512, 9), seed=11)
    # Bias half the blocks to repeat 4 motifs
    blocks[:256] = blocks[:4].repeat(64, 1)
    perm = torch.randperm(512, generator=torch.Generator().manual_seed(99))
    s1 = exact_motif_stats(blocks, sign_invariant=True)
    s2 = exact_motif_stats(blocks[perm], sign_invariant=True)
    assert s1["n_unique"] == s2["n_unique"]
    assert abs(s1["norm_entropy"] - s2["norm_entropy"]) < 1e-12


def test_random_null_beats_zero_and_flips_match_rate():
    w = random_pm1_like(torch.empty(1000, 9), seed=21)
    cb = fit_binary_codebook(w, k=16, sign_invariant=True, seed=0)
    assert 0.10 < cb.hamming_error < 0.45

    flipped = apply_random_bit_flips(w, 0.2, seed=5)
    empirical_rate = float((flipped != w).float().mean().item())
    assert abs(empirical_rate - 0.2) < 0.02

    # binarize_pm1 maps 0 -> +1
    assert torch.equal(binarize_pm1(torch.tensor([-2.0, 0.0, 3.0])), torch.tensor([-1.0, 1.0, 1.0]))
