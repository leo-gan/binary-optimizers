"""Unit tests for v0.19 Transformer LM TIMR revision (CPU, no enwik8 needed)."""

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

from experiments.v0_19_lm_timr_revision.layers import (  # noqa: E402
    _dequant_v_sqrt_blocks,
    _quant_v_sqrt_blocks_,
    get_trit5_lut_bf16,
    pack_bits,
    pack_trits5,
    unpack_bits_bf16,
    unpack_trits5_bf16,
)
from experiments.v0_19_lm_timr_revision.model import (  # noqa: E402
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)
from experiments.v0_19_lm_timr_revision.train import (  # noqa: E402
    aggregate_block_c_runs,
    render_block_c_results_md,
    render_block_d1_results_md,
    render_block_d2_results_md,
    train_step,
)


@pytest.mark.parametrize("shape", [(1, 1), (7, 5), (13, 19), (64, 64)])
def test_trit5_pack_unpack_roundtrip(shape: tuple[int, int]):
    torch.manual_seed(0)
    w_trit = torch.randint(-1, 2, shape, dtype=torch.int8).to(dtype=torch.float32)
    pt = pack_trits5(w_trit)
    assert pt.dtype == torch.uint8
    numel = shape[0] * shape[1]
    assert pt.numel() == (numel + 4) // 5
    assert torch.equal(unpack_trits5_bf16(pt, shape), w_trit.to(dtype=torch.bfloat16))

    lut = get_trit5_lut_bf16(torch.device("cpu"))
    assert lut.shape == (256, 5)
    assert torch.all(lut[243:] == 0)

    w_bit = (torch.randint(0, 2, (11, 21), dtype=torch.float32) * 2.0) - 1.0
    pb = pack_bits(w_bit)
    assert pb.dtype == torch.uint8
    assert pb.numel() == (11 * 21 + 7) // 8
    assert torch.equal(unpack_bits_bf16(pb, w_bit.shape), w_bit.to(dtype=torch.bfloat16))


def test_v_quant_log_preserves_small_values():
    block_size = 256
    w_shape = (1, block_size)
    x = torch.full((block_size,), 0.01, dtype=torch.float32)
    x[0] = 1.0
    x[1] = 1e-4

    q_lin = torch.zeros(w_shape, dtype=torch.uint8)
    sc_lin = torch.zeros((1,), dtype=torch.float32)
    _quant_v_sqrt_blocks_(
        x, q_lin, sc_lin, w_shape, padded_numel=block_size, n_blocks=1, block_size=block_size, v_quant="linear"
    )
    dec_lin = _dequant_v_sqrt_blocks(
        q_lin, sc_lin, numel=block_size, padded_numel=block_size, n_blocks=1, block_size=block_size, v_quant="linear"
    )
    assert float(dec_lin[1].item()) == 0.0

    q_log = torch.zeros(w_shape, dtype=torch.uint8)
    sc_log = torch.zeros((1,), dtype=torch.float32)
    _quant_v_sqrt_blocks_(
        x, q_log, sc_log, w_shape, padded_numel=block_size, n_blocks=1, block_size=block_size, v_quant="log"
    )
    dec_log = _dequant_v_sqrt_blocks(
        q_log, sc_log, numel=block_size, padded_numel=block_size, n_blocks=1, block_size=block_size, v_quant="log"
    )
    assert int((q_log == 0).sum().item()) == 0
    rel_err = abs(float(dec_log[1].item()) - 1e-4) / 1e-4
    assert rel_err < 0.10, f"log decode rel_err={rel_err:.4f}"


@pytest.mark.parametrize(
    "mode",
    [
        "ternary_ed_158bit",
        "scalar_ed_1bit",
        "ternary_adam8bit",
        "scalar_adam8bit",
        "ternary_ste_adam8bit",
        "bf16_adam8bit",
        "bf16_adamw_fused",
        "ternary_mom8bit",
        "ternary_rms8bit",
        "ternary_adam_fp32",
    ],
)
def test_checkpointed_fused_backward_matches_eager(mode: str):
    cfg_ckpt = GPTConfig(
        vocab_size=32,
        seq_len=16,
        n_layers=2,
        d_model=32,
        n_heads=2,
        mode=mode,
        grad_checkpoint=True,
        residual_depth_init=True,
        seed=11,
    )
    cfg_eager = GPTConfig(
        vocab_size=32,
        seq_len=16,
        n_layers=2,
        d_model=32,
        n_heads=2,
        mode=mode,
        grad_checkpoint=False,
        residual_depth_init=True,
        seed=11,
    )
    m_ckpt = TIMRGPT(cfg_ckpt)
    m_eager = TIMRGPT(cfg_eager)
    m_eager.load_state_dict(copy.deepcopy(m_ckpt.state_dict()))

    lr = 1e-3 if mode in ("bf16_adam8bit", "bf16_adamw_fused", "ternary_ste_adam8bit") else 0.03
    m_ckpt.set_fused_update(True)
    m_ckpt.set_deterministic_quant(True)
    m_ckpt.set_layer_lr(lr)

    m_eager.set_fused_update(False)
    m_eager.set_deterministic_quant(True)
    m_eager.set_layer_lr(lr)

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
        for (nc, bc), (ne, be) in zip(lc.named_buffers(), le.named_buffers()):
            assert nc == ne
            assert torch.equal(bc, be), f"{mode} buffer mismatch on {nc}"
        for (nc, pc), (ne, pe) in zip(lc.named_parameters(), le.named_parameters()):
            assert nc == ne
            if pc.grad is not None or pe.grad is not None:
                assert torch.allclose(pc.grad, pe.grad, atol=1e-6)


def test_persistent_bytes_per_linear_param():
    bounds = {
        "scalar_ed_1bit": (1.10, 1.25),
        "ternary_ed_158bit": (1.18, 1.30),
        "ternary_eco_158bit": (1.20, 1.32),
        "ternary_lion_ed": (2.20, 2.35),
        "ternary_mom8bit": (2.20, 2.35),
        "ternary_rms8bit": (2.20, 2.35),
        "scalar_adam8bit": (3.12, 3.28),
        "ternary_adam8bit": (3.20, 3.35),
        "bf16_adam8bit": (4.00, 4.15),
        "ternary_ste_adam8bit": (4.00, 4.15),
        "ternary_adam_fp32": (9.15, 9.35),
        "bf16_adamw_fused": (11.8, 12.2),
        "bf16_adamw": (11.8, 12.6),
    }
    assert set(bounds.keys()) == set(VALID_MODES)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for mode, (lo, hi) in bounds.items():
        cfg = GPTConfig(
            vocab_size=256, seq_len=16, n_layers=4, d_model=256, n_heads=4, mode=mode, grad_checkpoint=True, seed=0
        )
        model = TIMRGPT(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        lr = 1e-3 if mode in ("bf16_adamw", "bf16_adamw_fused", "bf16_adam8bit", "ternary_ste_adam8bit") else 0.03
        train_step(model, opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=torch.device("cpu"))
        mem = measure_lm_memory(model, opt)
        bpl = mem["bytes_per_linear_param"]
        assert lo < bpl < hi, f"{mode}: {bpl} not in ({lo}, {hi}) | {mem}"


def test_all_modes_reduce_synthetic_loss():
    torch.manual_seed(3)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
    runs = [
        ("bf16_adamw", "linear", 5e-3),
        ("bf16_adamw_fused", "linear", 5e-3),
        ("bf16_adam8bit", "linear", 5e-3),
        ("bf16_adam8bit", "log", 5e-3),
        ("ternary_ste_adam8bit", "linear", 5e-3),
        ("scalar_ed_1bit", "linear", 0.08),
        ("scalar_adam8bit", "linear", 0.03),
        ("ternary_ed_158bit", "linear", 0.05),
        ("ternary_eco_158bit", "linear", 0.03),
        ("ternary_lion_ed", "linear", 0.02),
        ("ternary_mom8bit", "linear", 0.03),
        ("ternary_rms8bit", "linear", 0.03),
        ("ternary_adam8bit", "linear", 0.03),
        ("ternary_adam8bit", "log", 0.03),
        ("ternary_adam_fp32", "linear", 0.03),
    ]
    for mode, v_quant, lr in runs:
        cfg = GPTConfig(
            vocab_size=32,
            seq_len=32,
            n_layers=2,
            d_model=64,
            n_heads=2,
            mode=mode,
            v_quant=v_quant,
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
        assert all(math.isfinite(v) for v in losses), f"{mode}/{v_quant}: non-finite loss {losses}"
        assert losses[-1] < losses[0] * 0.75, f"{mode}/{v_quant}: {losses[0]} -> {losses[-1]}"


def test_dynamics_and_residual_variance_telemetry():
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))

    for mode in ("bf16_adamw", "ternary_ed_158bit"):
        m_no = TIMRGPT(
            GPTConfig(vocab_size=32, seq_len=16, n_layers=6, d_model=64, n_heads=2, mode=mode, residual_depth_init=False, seed=0)
        )
        m_yes = TIMRGPT(
            GPTConfig(vocab_size=32, seq_len=16, n_layers=6, d_model=64, n_heads=2, mode=mode, residual_depth_init=True, seed=0)
        )
        v_no = m_no.measure_residual_variances(x)
        v_yes = m_yes.measure_residual_variances(x)
        assert len(v_no) == 7 and len(v_yes) == 7
        assert v_yes[-1] < v_no[-1], f"{mode}: depth init did not reduce final residual var ({v_yes[-1]} vs {v_no[-1]})"

    m = TIMRGPT(
        GPTConfig(vocab_size=32, seq_len=16, n_layers=2, d_model=64, n_heads=2, mode="ternary_adam8bit", residual_depth_init=True, seed=0)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m.set_record_step_stats(True)
    train_step(m, opt, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=torch.device("cpu"))
    m.set_record_step_stats(False)
    dyn = m.collect_dynamics()
    assert dyn["zero_frac"] is not None and 0.0 <= dyn["zero_frac"] <= 1.0
    assert dyn["flip_rate"] is not None and 0.0 <= dyn["flip_rate"] <= 1.0
    assert dyn["residual_sat_frac"] is not None and 0.0 <= dyn["residual_sat_frac"] <= 1.0
    assert dyn["sqrt_v_zero_frac"] is not None and 0.0 <= dyn["sqrt_v_zero_frac"] <= 1.0


def test_render_block_c_results_md():
    seeds = [42, 0, 1]
    modes = [("bf16_adamw", 4e-4, 370.6, 12.0, 671.0), ("bf16_adam8bit", 4e-4, 126.6, 4.03, 469.0), ("ternary_rms8bit", 0.03, 71.6, 2.24, 424.0)]
    runs = []
    for mode, lr, pers, bpp, alloc in modes:
        for i, s in enumerate(seeds):
            runs.append(
                {
                    "mode": mode,
                    "seed": s,
                    "lr_main": lr,
                    "best_val_bpc": 1.80 + 0.01 * i - (0.03 if mode == "ternary_rms8bit" else 0.0),
                    "test_bpc": 1.79 + 0.01 * i,
                    "peak_alloc_mib": alloc,
                    "peak_reserved_mib": alloc + 40.0,
                    "seconds": 500.0,
                    "memory": {"persistent_mib": pers, "bytes_per_linear_param": bpp},
                }
            )
    agg = aggregate_block_c_runs(runs, [m[0] for m in modes], seeds)
    assert len(agg) == 3
    assert agg[2]["delta_vs_bf16_adam8bit_mean"] == pytest.approx(-0.03, abs=1e-4)
    md = render_block_c_results_md(
        {
            "seeds": seeds,
            "steps": 2500,
            "warmup_steps": 125,
            "batch_size": 8,
            "seq_len": 512,
            "aggregated": agg,
        }
    )
    assert "ternary_rms8bit" in md
    assert "Paired" in md


def test_render_block_d_results_md():
    d1_runs = [
        {
            "arm_id": "D1_small_ternary_rms8bit_10k",
            "mode": "ternary_rms8bit",
            "lr_main": 0.03,
            "final_val_bpc": 1.62,
            "test_bpc": 1.61,
            "peak_alloc_mib": 286.5,
            "seconds": 2100.0,
            "memory": {"persistent_mib": 32.6},
            "final_dynamics": {"sqrt_v_zero_frac": 0.01, "flip_rate": 0.001, "residual_sat_frac": 0.002},
            "history": [{"step": 2000, "val_bpc": 1.90}, {"step": 5000, "val_bpc": 1.72}, {"step": 7000, "val_bpc": 1.66}],
        }
    ]
    md1 = render_block_d1_results_md(d1_runs)
    assert "D1_small_ternary_rms8bit_10k" in md1
    assert "1.6200" in md1

    d2_runs = [
        {
            "arm_id": "D2_w640_ternary_rms8bit",
            "size": "w640",
            "mode": "ternary_rms8bit",
            "lr_main": 0.03,
            "best_val_bpc": 1.70,
            "test_bpc": 1.69,
            "peak_alloc_mib": 603.1,
            "peak_reserved_mib": 670.0,
            "seconds": 1500.0,
            "memory": {"n_linear_params": 59_500_000, "persistent_mib": 130.5},
        }
    ]
    md2 = render_block_d2_results_md(d2_runs)
    assert "D2_w640_ternary_rms8bit" in md2
    assert "59.5M" in md2
