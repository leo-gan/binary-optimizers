"""Unit tests for v0.18 Transformer LM TIMR crossover (CPU, no enwik8 needed)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_18_lm_timr_crossover.layers import (  # noqa: E402
    bf16_stochastic_round,
    pack_bits,
    pack_trits,
    unpack_bits_bf16,
    unpack_trits_bf16,
)
from experiments.v0_18_lm_timr_crossover.model import (  # noqa: E402
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)
from experiments.v0_18_lm_timr_crossover.train import (  # noqa: E402
    build_model_and_aux_opt,
    render_sweep_results_md,
    train_step,
)


def test_lut_pack_unpack_roundtrip():
    torch.manual_seed(0)
    w_trit = torch.randint(-1, 2, (13, 19), dtype=torch.int8).to(dtype=torch.float32)
    pt = pack_trits(w_trit)
    assert pt.dtype == torch.uint8
    assert pt.numel() == (13 * 19 + 3) // 4
    assert torch.equal(unpack_trits_bf16(pt, w_trit.shape), w_trit.to(dtype=torch.bfloat16))

    w_bit = (torch.randint(0, 2, (11, 21), dtype=torch.float32) * 2.0) - 1.0
    pb = pack_bits(w_bit)
    assert pb.dtype == torch.uint8
    assert pb.numel() == (11 * 21 + 7) // 8
    assert torch.equal(unpack_bits_bf16(pb, w_bit.shape), w_bit.to(dtype=torch.bfloat16))


def test_bf16_stochastic_round_unbiased():
    torch.manual_seed(7)
    targets = torch.tensor([0.123456, -0.314159, 1.00234, -1.99712, 0.0], dtype=torch.float32)
    draws = torch.stack(
        [bf16_stochastic_round(targets).to(dtype=torch.float32) for _ in range(2500)], dim=0
    )
    mean_est = draws.mean(dim=0)
    assert torch.allclose(mean_est, targets, atol=2.5e-4, rtol=0.0), (mean_est - targets)


@pytest.mark.parametrize("mode", ["ternary_ed_158bit", "scalar_ed_1bit"])
def test_checkpointed_fused_backward_matches_eager(mode: str):
    cfg_ckpt = GPTConfig(
        vocab_size=32, seq_len=16, n_layers=2, d_model=32, n_heads=2, mode=mode, grad_checkpoint=True, seed=11
    )
    cfg_eager = GPTConfig(
        vocab_size=32, seq_len=16, n_layers=2, d_model=32, n_heads=2, mode=mode, grad_checkpoint=False, seed=11
    )
    m_ckpt = TIMRGPT(cfg_ckpt)
    m_eager = TIMRGPT(cfg_eager)
    m_eager.load_state_dict(copy.deepcopy(m_ckpt.state_dict()))

    m_ckpt.set_fused_update(True)
    m_ckpt.set_deterministic_quant(True)
    m_ckpt.set_layer_lr(0.05)

    m_eager.set_fused_update(False)
    m_eager.set_deterministic_quant(True)
    m_eager.set_layer_lr(0.05)

    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))

    m_ckpt.train()
    m_eager.train()

    loss_c = F.cross_entropy(m_ckpt(x).reshape(-1, 32), y.reshape(-1))
    loss_c.backward()

    loss_e = F.cross_entropy(m_eager(x).reshape(-1, 32), y.reshape(-1))
    loss_e.backward()
    m_eager.step_pending_layers()

    assert math.isclose(float(loss_c.item()), float(loss_e.item()), rel_tol=1e-6, abs_tol=1e-6)
    for lc, le in zip(m_ckpt.fused_layers(), m_eager.fused_layers()):
        assert lc._backward_calls == 1
        assert le._backward_calls == 1
        assert torch.equal(lc.packed_weights, le.packed_weights)
        assert torch.equal(lc.residual.q, le.residual.q)
        assert torch.allclose(lc.alpha.grad, le.alpha.grad, atol=1e-6)


def test_persistent_bytes_per_linear_param():
    bounds = {
        "scalar_ed_1bit": (1.10, 1.35),
        "ternary_ed_158bit": (1.22, 1.50),
        "ternary_eco_158bit": (1.22, 1.50),
        "ternary_lion_ed": (2.20, 2.50),
        "ternary_adam8bit": (3.20, 3.55),
        "bf16_adam8bit": (3.95, 4.40),
        "bf16_adamw": (11.8, 12.6),
    }
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for mode, (lo, hi) in bounds.items():
        cfg = GPTConfig(
            vocab_size=256, seq_len=16, n_layers=4, d_model=256, n_heads=4, mode=mode, grad_checkpoint=True, seed=0
        )
        model = TIMRGPT(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_step(
            model, opt, x, y, lr_main_cur=1e-3 if "adam" in mode else 0.03, lr_aux_cur=1e-3, device=torch.device("cpu")
        )
        mem = measure_lm_memory(model, opt)
        bpl = mem["bytes_per_linear_param"]
        assert lo < bpl < hi, f"{mode}: {bpl} not in ({lo}, {hi}) | {mem}"


def test_all_modes_reduce_synthetic_loss():
    torch.manual_seed(3)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
    lrs = {
        "bf16_adamw": 5e-3,
        "bf16_adam8bit": 5e-3,
        "scalar_ed_1bit": 0.08,
        "ternary_ed_158bit": 0.05,
        "ternary_eco_158bit": 0.04,
        "ternary_lion_ed": 0.03,
        "ternary_adam8bit": 0.03,
    }
    for mode, lr in lrs.items():
        cfg = GPTConfig(
            vocab_size=32,
            seq_len=32,
            n_layers=2,
            d_model=64,
            n_heads=2,
            mode=mode,
            grad_checkpoint=True,
            residual_depth_init=True,
            seed=3,
        )
        model = TIMRGPT(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=lr if mode == "bf16_adamw" else 5e-3)
        losses = []
        for _ in range(15):
            losses.append(
                train_step(
                    model,
                    opt,
                    x,
                    y,
                    lr_main_cur=lr,
                    lr_aux_cur=5e-3,
                    device=torch.device("cpu"),
                )
            )
        assert all(math.isfinite(v) for v in losses), f"{mode}: non-finite loss {losses}"
        assert losses[-1] < losses[0] * 0.7, f"{mode}: loss failed to drop {losses[0]} -> {losses[-1]}"


def test_build_model_and_aux_opt_smoke():
    model, opt = build_model_and_aux_opt(
        size="small", mode="ternary_ed_158bit", seq_len=32, lr_main=0.05, lr_aux=1e-3, device=torch.device("cpu")
    )
    assert len(model.fused_layers()) == 8 * 7
    assert sum(p.numel() for p in opt.param_groups[0]["params"]) > 0


def test_mean_sparsity_ternary_and_none_for_other_modes():
    for mode in ("bf16_adamw", "bf16_adam8bit", "scalar_ed_1bit"):
        m = TIMRGPT(
            GPTConfig(vocab_size=32, seq_len=16, n_layers=1, d_model=32, n_heads=2, mode=mode, seed=0)
        )
        assert m.mean_sparsity() is None

    mt = TIMRGPT(
        GPTConfig(
            vocab_size=32, seq_len=16, n_layers=1, d_model=32, n_heads=2, mode="ternary_ed_158bit", seed=0
        )
    )
    sp = mt.mean_sparsity()
    assert sp is not None and 0.25 < sp < 0.42, sp


def test_render_sweep_results_md():
    def row(size: str, mode: str, n_lin: int, pers: float, bpp: float, peak: float, bpc: float) -> dict:
        return {
            "size": size,
            "mode": mode,
            "best_val_bpc": bpc,
            "test_bpc": bpc + 0.01,
            "sparsity": 0.24 if mode == "ternary_ed_158bit" else None,
            "peak_vram_mb": peak,
            "seconds": 100.0,
            "train_tflops_est": 1.23,
            "memory": {
                "n_linear_params": n_lin,
                "persistent_mb": pers,
                "bytes_per_linear_param": bpp,
            },
        }

    md = render_sweep_results_md(
        {
            "device": "cuda",
            "gpu_name": "RTX A2000",
            "batch_size": 8,
            "seq_len": 512,
            "steps": 2500,
            "tokens_per_arm": 10_240_000,
            "seed": 42,
            "runs": [
                row("small", "bf16_adamw", 14_155_776, 164.3, 12.0, 348.8, 1.85),
                row("small", "bf16_adam8bit", 14_155_776, 56.7, 4.03, 304.2, 1.88),
                row("medium", "bf16_adamw", 32_112_640, 370.6, 12.0, 675.4, 1.72),
                row("medium", "ternary_ed_158bit", 32_112_640, 42.0, 1.27, 383.3, 1.75),
                row("large", "bf16_adamw", 84_934_656, 976.7, 12.0, 1660.2, 1.62),
                row("large", "bf16_adam8bit", 84_934_656, 331.3, 4.03, 884.5, 1.64),
                row("large", "scalar_ed_1bit", 84_934_656, 96.9, 1.14, 641.4, 1.70),
                row("large", "ternary_ed_158bit", 84_934_656, 107.1, 1.26, 651.5, 1.63),
                row("xl", "ternary_ed_158bit", 151_781_376, 188.7, 1.26, 949.1, 1.56),
            ],
        }
    )
    assert "Iso-Peak-VRAM Crossover Pairings" in md
    assert "large ternary_ed_158bit" in md
    assert "xl ternary_ed_158bit" in md
