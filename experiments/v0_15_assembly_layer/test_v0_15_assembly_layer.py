"""Unit tests for v0.15 Assembly-by-Construction layers (no datasets required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from layers import (  # noqa: E402
    AssemblyConv2d,
    AssemblyLinear,
    SmallAssemblyConvNet,
    model_bit_breakdown,
    solve_iso_bit_widths,
)


def test_assembly_forward_invariants_and_dual_gradients():
    torch.manual_seed(0)
    model = SmallAssemblyConvNet(c1=8, c2=16, fc_hidden=32, k_conv=8, k_fc1=8, k_fc2=4)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)

    # Strict forward invariant: every block is exact ±alpha * D[c_i]
    model.assert_assembly_invariants()

    # Gradients must flow to BOTH weight proxies AND motif_logits in every layer
    loss = out.pow(2).mean()
    loss.backward()
    for name, layer in model.assembly_layers():
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0, name
        assert layer.motif_logits.grad is not None and layer.motif_logits.grad.abs().sum() > 0, name


def test_dead_motif_reseeding():
    layer = AssemblyLinear(32, 8, block_size=8, num_motifs=8, seed=1)
    # Collapse all motifs to the exact same pattern so 7 motifs become dead
    with torch.no_grad():
        layer.motif_logits.fill_(0.5)
    x = torch.randn(2, 32)
    _ = layer(x)
    stats_before = layer.motif_stats()
    assert stats_before["active"] == 1
    reseeded = layer.reseed_dead_motifs_()
    assert reseeded == 7
    _ = layer(x)
    stats_after = layer.motif_stats()
    assert stats_after["active"] > 1


def test_bit_accounting_and_iso_bit_solver():
    base = SmallBitConvNet(binary=True, scale=True)
    base_bits = model_bit_breakdown(base)
    assert base_bits["weight_bpw"] == 1.0

    # Iso-shape K=16 should be ~0.32 bpw
    asm16 = SmallAssemblyConvNet(k_conv=16, k_fc1=16, k_fc2=16)
    b16 = model_bit_breakdown(asm16)
    assert 0.28 < b16["weight_bpw"] < 0.36
    assert b16["total_bits"] < base_bits["total_bits"] * 0.4

    # Iso-total-bits width solver must stay <= baseline total_bits while packing >2x connections
    c1, c2, fc_h = solve_iso_bit_widths(base_bits["total_bits"], k_conv=16, k_fc1=16, k_fc2=16)
    wider = SmallAssemblyConvNet(c1=c1, c2=c2, fc_hidden=fc_h, k_conv=16, k_fc1=16, k_fc2=16)
    bw = model_bit_breakdown(wider)
    assert bw["total_bits"] <= base_bits["total_bits"]
    assert bw["n_weights"] > 2.2 * base_bits["n_weights"]


def test_conv_and_linear_remainder_path():
    # in_features=20 with block_size=8 leaves a 4-element remainder tail
    lin = AssemblyLinear(20, 6, block_size=8, num_motifs=4)
    y = lin(torch.randn(3, 20))
    assert y.shape == (3, 6)
    bc = lin.bit_counts()
    # 6 * 2 blocks * 3 bits + 6 * 4 remainder bits = 36 + 24 = 60 index bits
    assert bc["index_bits"] == 60
    assert bc["library_bits"] == 32

    conv = AssemblyConv2d(3, 4, kernel_size=3, padding=1, num_motifs=4)
    yc = conv(torch.randn(2, 3, 8, 8))
    assert yc.shape == (2, 4, 8, 8)
