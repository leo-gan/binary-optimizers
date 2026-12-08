"""Unit tests for v0.17 TernaryED (no datasets required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
for p in (REPO_ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ternary_ed import (  # noqa: E402
    TernaryEDConvNet,
    TernaryEDOptimizer,
    measure_ternary_ed_bytes,
    pack_trits,
    snap_ternary,
    unpack_trits,
)


def test_pack_unpack_trits_roundtrip():
    torch.manual_seed(0)
    w = torch.randint(-1, 2, (13, 19), dtype=torch.int8).to(dtype=torch.float32)
    packed = pack_trits(w)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (13 * 19 + 3) // 4
    assert torch.equal(unpack_trits(packed, w.shape), w)


def test_snap_ternary_thresholds():
    u = torch.tensor([-2.0, -0.51, -0.49, 0.0, 0.49, 0.51, 2.0])
    expected = torch.tensor([-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert torch.equal(snap_ternary(u), expected)


def test_ternary_ed_persistent_bytes_and_learning():
    m_big = TernaryEDConvNet(c1=64, c2=128, fc_hidden=256)
    m_big.assert_ternary_invariants()
    opt_big = TernaryEDOptimizer(m_big, lr_ed=0.05)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    opt_big.zero_grad()
    F.cross_entropy(m_big(x), y).backward()
    opt_big.step()
    mem = measure_ternary_ed_bytes(m_big, opt_big)
    assert mem["n_connections"] == 2_175_168
    # 0.25 B/conn (2-bit packed trits) + 1.00 B/conn (int8 residual) ~ 1.26 B/conn
    assert 1.20 < mem["bytes_per_conn"] < 1.32, mem

    # Synthetic loss reduction
    torch.manual_seed(5)
    m = TernaryEDConvNet(c1=8, c2=16, fc_hidden=32, seed=5)
    opt = TernaryEDOptimizer(m, lr_ed=0.06, lr_aux=5e-3)
    xs = torch.randn(16, 3, 32, 32)
    ys = torch.randint(0, 10, (16,))
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = F.cross_entropy(m(xs), ys)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
    m.assert_ternary_invariants()
    assert losses[-1] < losses[0] * 0.6, f"loss failed to drop: {losses[0]} -> {losses[-1]}"
