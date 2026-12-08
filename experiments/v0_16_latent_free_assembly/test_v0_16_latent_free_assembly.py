"""Unit tests for v0.16 Latent-Free Parallel Assembly Optimizer (no datasets)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from latent_free import (  # noqa: E402
    LatentFreeAssemblyConvNet,
    MotifEDOptimizer,
    StochasticQuantBuffer,
    measure_persistent_training_bytes,
    pack_idx_sign,
    unpack_idx_sign,
)


def test_pack_unpack_idx_sign_roundtrip():
    idx = torch.arange(64, dtype=torch.int64)
    signs = torch.where((idx % 2) == 0, torch.ones(64), -torch.ones(64))
    packed = pack_idx_sign(idx, signs)
    assert packed.dtype == torch.uint8
    assert packed.numel() == 64
    idx2, signs2 = unpack_idx_sign(packed)
    assert torch.equal(idx, idx2)
    assert torch.equal(signs, signs2)


def test_stochastic_quant_buffer_nbytes_and_unbiasedness():
    torch.manual_seed(0)
    shape = (1000, 16)
    n_elem = 16000
    expected_bytes = {32: n_elem * 4, 8: n_elem, 4: n_elem // 2, 2: n_elem // 4, 0: 0}
    for bits, exp_b in expected_bytes.items():
        buf = StochasticQuantBuffer(shape, bits=bits, e_max=2.0)
        assert buf.nbytes == exp_b

    # Check unbiased expectation of stochastic rounding for int4 and int2
    for bits in (8, 4, 2):
        buf = StochasticQuantBuffer((2000, 16), bits=bits, e_max=2.0)
        target = torch.full((2000, 16), 0.37)
        acc = torch.zeros_like(target)
        trials = 40
        for _ in range(trials):
            buf.quantize_write_(target)
            acc += buf.dequantize()
        mean_val = float((acc / trials).mean().item())
        assert abs(mean_val - 0.37) < 0.04, f"bits={bits}: mean={mean_val}"


def test_latent_free_has_no_full_fp_master_and_low_bytes_per_conn():
    model = LatentFreeAssemblyConvNet(
        c1=64, c2=128, fc_hidden=256, k_conv=32, k_fc1=32, k_fc2=32, residual_bits=4
    )
    model.assert_latent_free_invariants()
    opt = MotifEDOptimizer(model, lr_ed=0.05)

    # Trigger 1 step so Adam allocates state on tiny aux params
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()

    mem = measure_persistent_training_bytes(model, [opt.aux_opt])
    # 2.175M connections at int4 residual (~0.5 B) + packed code (~0.065 B) -> < 0.65 B/conn!
    assert mem["n_connections"] == 2_175_168
    assert mem["bytes_per_conn"] < 0.65, mem
    assert mem["persistent_mb"] < 1.5, mem


def test_motif_ed_learns_synthetic_batch_across_precisions():
    for bits in (32, 8, 4, 2):
        torch.manual_seed(7)
        model = LatentFreeAssemblyConvNet(
            c1=8, c2=16, fc_hidden=32, k_conv=8, k_fc1=8, k_fc2=4, residual_bits=bits, seed=7
        )
        opt = MotifEDOptimizer(model, lr_ed=0.08, lr_aux=5e-3, lr_motif=2e-3)
        x = torch.randn(16, 3, 32, 32)
        y = torch.randint(0, 10, (16,))

        losses = []
        for _ in range(12):
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()

        model.assert_latent_free_invariants()
        assert losses[-1] < losses[0] * 0.7, f"bits={bits}: loss did not drop ({losses[0]} -> {losses[-1]})"


def test_scalar_ed_bit_packing_memory_and_learning():
    from controls import (
        ScalarEDConvNet,
        ScalarEDOptimizer,
        measure_scalar_ed_bytes,
        pack_pm1_bits,
        unpack_pm1_bits,
    )

    torch.manual_seed(3)
    w = (torch.randint(0, 2, (17, 13), dtype=torch.float32) * 2.0) - 1.0
    packed = pack_pm1_bits(w)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (17 * 13 + 7) // 8
    assert torch.equal(unpack_pm1_bits(packed, w.shape).reshape(w.shape), w)

    # Full-sized ScalarEDConvNet must be ~1.125 B/conn (1 bit weight + int8 residual)
    m_big = ScalarEDConvNet(c1=64, c2=128, fc_hidden=256, residual_bits=8)
    opt_big = ScalarEDOptimizer(m_big, lr_ed=0.08)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    opt_big.zero_grad()
    F.cross_entropy(m_big(x), y).backward()
    opt_big.step()
    mem = measure_scalar_ed_bytes(m_big, opt_big)
    assert mem["n_connections"] == 2_175_168
    assert 1.10 < mem["bytes_per_conn"] < 1.20, mem

    # Deterministic RTN write mode must be exact (zero randomness)
    buf = StochasticQuantBuffer((100, 8), bits=4, e_max=1.4)
    t = torch.full((100, 8), 0.21)
    buf.quantize_write_(t, deterministic=True)
    out = buf.dequantize()
    assert torch.allclose(out, torch.full_like(out, 0.2), atol=1e-5)
