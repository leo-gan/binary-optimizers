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

from binary_optimizers.models.cifar import SmallBitConvNet  # noqa: E402
from experiments.v0_16_latent_free_assembly.latent_free import (  # noqa: E402
    measure_persistent_training_bytes,
)
from experiments.v0_17_timr_crossover.ternary_ed import (  # noqa: E402
    TernaryEDConvNet,
    TernaryEDOptimizer,
    measure_ternary_ed_bytes,
    pack_trits,
    snap_ternary,
    unpack_trits,
)
from experiments.v0_17_timr_crossover.train import (  # noqa: E402
    aggregate_multiseed,
    render_multiseed_results_md,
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


def test_fp32_sgd_m_persistent_bytes():
    m = SmallBitConvNet(binary=False, scale=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(m(x), y).backward()
    opt.step()
    mem = measure_persistent_training_bytes(m, [opt])
    assert mem["n_connections"] == 2_175_168
    assert 7.9 < mem["bytes_per_conn"] < 8.2, mem


def test_aggregate_and_render_multiseed_md():
    def row(tag: str, acc: float, mb: float, bpc: float, shape: str = "64,128,256") -> dict:
        return {
            "tag": tag,
            "shape": shape,
            "infer_bpw": 1.585 if "ternary" in tag else 32.0,
            "sparsity": 0.23 if "ternary" in tag else None,
            "best_test_acc": acc,
            "peak_vram_mb": 200.0,
            "seconds": 100.0,
            "memory": {
                "n_connections": 2_175_168,
                "persistent_mb": mb,
                "bytes_per_conn": bpc,
            },
        }

    per_seed = {
        42: [
            row("fp32_adam", 0.8581, 24.91, 12.007),
            row("fp32_sgd_m", 0.8500, 16.61, 8.005),
            row("ternary_ed_11M", 0.8685, 13.15, 1.254, "144,288,576"),
        ],
        0: [
            row("fp32_adam", 0.8520, 24.91, 12.007),
            row("fp32_sgd_m", 0.8480, 16.61, 8.005),
            row("ternary_ed_11M", 0.8665, 13.15, 1.254, "144,288,576"),
        ],
    }
    agg = aggregate_multiseed(per_seed)
    md = render_multiseed_results_md(
        {
            "epochs": 40,
            "seeds": [42, 0],
            "device": "cuda",
            "gpu_name": "RTX A2000",
            "aggregated": agg,
        }
    )
    assert "±" in md
    for name in ("fp32_adam", "fp32_sgd_m", "ternary_ed_11M"):
        assert name in md
