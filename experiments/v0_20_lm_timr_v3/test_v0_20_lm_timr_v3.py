"""Unit tests for v0.20 Transformer LM TIMR Paper v3 (CPU, no enwik8 needed)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_20_lm_timr_v3.layers import (  # noqa: E402
    _dequant_v_sqrt_blocks,
    _quant_v_sqrt_blocks_,
    get_trit5_lut_bf16,
    pack_bits,
    pack_trits5,
    unpack_bits_bf16,
    unpack_trits5_bf16,
)
from experiments.v0_20_lm_timr_v3.model import (  # noqa: E402
    VALID_MODES,
    GPTConfig,
    TIMRGPT,
    audit_model_memory_components,
    measure_lm_memory,
)
from experiments.v0_20_lm_timr_v3.train import (  # noqa: E402
    paired_stats,
    profile_peak_vram_phases,
    run_lm_arm,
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
    [m for m in VALID_MODES if m != "bf16_adamw"],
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

    lr = (
        1e-3
        if mode
        in (
            "bf16_adam8bit",
            "bf16_rms8bit",
            "bf16_adamw_fused",
            "ternary_ste_adam8bit",
            "ternary_ste_rms8bit",
        )
        else 0.03
    )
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
        "scalar_rms8bit": (2.10, 2.24),
        "ternary_lion_ed": (2.20, 2.35),
        "ternary_mom8bit": (2.20, 2.35),
        "ternary_rms8bit": (2.20, 2.35),
        "bf16_rms8bit": (2.98, 3.12),
        "ternary_ste_rms8bit": (2.98, 3.12),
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
        lr = (
            1e-3
            if mode
            in (
                "bf16_adamw",
                "bf16_adamw_fused",
                "bf16_adam8bit",
                "bf16_rms8bit",
                "ternary_ste_adam8bit",
                "ternary_ste_rms8bit",
            )
            else 0.03
        )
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
        ("bf16_adamw", "linear", 0.9, 5e-3),
        ("bf16_adamw_fused", "linear", 0.9, 5e-3),
        ("bf16_adam8bit", "linear", 0.9, 5e-3),
        ("bf16_adam8bit", "log", 0.9, 5e-3),
        ("bf16_rms8bit", "linear", 0.9, 5e-3),
        ("ternary_ste_adam8bit", "linear", 0.9, 5e-3),
        ("ternary_ste_rms8bit", "linear", 0.9, 5e-3),
        ("scalar_ed_1bit", "linear", 0.9, 0.08),
        ("scalar_adam8bit", "linear", 0.9, 0.03),
        ("scalar_rms8bit", "linear", 0.9, 0.03),
        ("ternary_ed_158bit", "linear", 0.9, 0.05),
        ("ternary_eco_158bit", "linear", 0.9, 0.03),
        ("ternary_lion_ed", "linear", 0.9, 0.02),
        ("ternary_mom8bit", "linear", 0.9, 0.03),
        ("ternary_rms8bit", "linear", 0.9, 0.03),
        ("ternary_rms8bit", "log", 0.9, 0.03),
        ("ternary_adam8bit", "linear", 0.9, 0.03),
        ("ternary_adam8bit", "linear", 0.5, 0.03),
        ("ternary_adam8bit", "linear", 0.0, 0.03),
        ("ternary_adam8bit", "log", 0.9, 0.03),
        ("ternary_adam_fp32", "linear", 0.9, 0.03),
    ]
    for mode, v_quant, beta1, lr in runs:
        cfg = GPTConfig(
            vocab_size=32,
            seq_len=32,
            n_layers=2,
            d_model=64,
            n_heads=2,
            mode=mode,
            v_quant=v_quant,
            beta1=beta1,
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


def test_ternary_eco_flips_on_toy_steps():
    torch.manual_seed(7)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
    cfg = GPTConfig(
        vocab_size=32,
        seq_len=32,
        n_layers=1,
        d_model=32,
        n_heads=2,
        mode="ternary_eco_158bit",
        grad_checkpoint=True,
        residual_depth_init=True,
        seed=7,
    )
    model = TIMRGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.set_record_step_stats(True)
    flips: list[float] = []
    losses: list[float] = []
    for _ in range(120):
        loss, metrics = train_step(
            model,
            opt,
            x,
            y,
            lr_main_cur=0.02,
            lr_aux_cur=5e-3,
            device=torch.device("cpu"),
            return_step_metrics=True,
        )
        losses.append(loss)
        assert metrics["flip_rate"] is not None
        flips.append(float(metrics["flip_rate"]))
    assert max(flips) > 0.0, f"Fixed TernaryECOLinear still produced zero flips: {flips[-10:]}"
    assert losses[-1] < losses[0] * 0.75, f"ECO loss did not decrease: {losses[0]} -> {losses[-1]}"


def test_ternary_adam8bit_beta1_zero_matches_rms8bit():
    torch.manual_seed(5)
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))

    m_rms = TIMRGPT(
        GPTConfig(
            vocab_size=32, seq_len=16, n_layers=2, d_model=32, n_heads=2,
            mode="ternary_rms8bit", grad_checkpoint=True, residual_depth_init=True, seed=5,
        )
    )
    m_adam0 = TIMRGPT(
        GPTConfig(
            vocab_size=32, seq_len=16, n_layers=2, d_model=32, n_heads=2,
            mode="ternary_adam8bit", beta1=0.0, grad_checkpoint=True, residual_depth_init=True, seed=5,
        )
    )
    m_rms.set_deterministic_quant(True)
    m_adam0.set_deterministic_quant(True)
    opt_rms = torch.optim.AdamW(m_rms.parameters(), lr=1e-3)
    opt_adam0 = torch.optim.AdamW(m_adam0.parameters(), lr=1e-3)

    for _ in range(5):
        l_rms = train_step(m_rms, opt_rms, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=torch.device("cpu"))
        l_a0 = train_step(m_adam0, opt_adam0, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=torch.device("cpu"))
        assert math.isclose(l_rms, l_a0, rel_tol=1e-6, abs_tol=1e-6)

    for lr_rms, lr_a0 in zip(m_rms.fused_layers(), m_adam0.fused_layers()):
        assert torch.equal(lr_rms.packed_weights, lr_a0.packed_weights)
        assert torch.equal(lr_rms.residual.q, lr_a0.residual.q)
        assert torch.equal(lr_rms.v_sqrt_q, lr_a0.v_sqrt_q)


@pytest.mark.parametrize("mode", ["bf16_adamw", "bf16_adam8bit", "ternary_rms8bit"])
@pytest.mark.parametrize("clip_mode", ["per_layer", "global"])
def test_clip_mode_per_layer_and_global(mode: str, clip_mode: str):
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    cfg = GPTConfig(
        vocab_size=32,
        seq_len=16,
        n_layers=2,
        d_model=32,
        n_heads=2,
        mode=mode,
        clip_mode=clip_mode,
        grad_checkpoint=True,
        residual_depth_init=True,
        seed=2,
    )
    model = TIMRGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.set_record_step_stats(True)
    loss, metrics = train_step(
        model,
        opt,
        x,
        y,
        lr_main_cur=1e-3 if mode != "ternary_rms8bit" else 0.03,
        lr_aux_cur=1e-3,
        device=torch.device("cpu"),
        return_step_metrics=True,
    )
    assert math.isfinite(loss)
    assert metrics["grad_norm"] is not None and metrics["grad_norm"] > 0.0
    for layer in model.fused_layers():
        assert layer._pending_grad is None
        assert layer.per_layer_clip == (clip_mode == "per_layer")
        assert layer.fused_update == (clip_mode == "per_layer")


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
        assert v_yes[-1] < v_no[-1]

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
    assert dyn["grad_norm"] is not None and dyn["grad_norm"] > 0.0
    assert dyn["update_rms"] is not None and dyn["update_rms"] > 0.0


def test_per_step_telemetry_and_memory_audit():
    rng = np.random.default_rng(0)
    synth = rng.integers(0, 256, size=4096, dtype=np.uint8)
    res = run_lm_arm(
        arm_id="test_trace",
        size="small",
        mode="ternary_rms8bit",
        steps=4,
        batch_size=2,
        seq_len=32,
        lr_main=0.03,
        warmup_steps=1,
        eval_every=2,
        eval_batches=2,
        step_log_every=1,
        n_layers=2,
        d_model=64,
        n_heads=2,
        seed=0,
        device=torch.device("cpu"),
        train_data=synth,
        val_data=synth,
        test_data=synth,
    )
    trace = res["step_trace"]
    assert trace["step"] == [1, 2, 3, 4]
    assert len(trace["train_loss"]) == 4
    assert all(v is not None and v > 0.0 for v in trace["grad_norm"])
    assert all(v is not None and 0.0 <= v <= 1.0 for v in trace["flip_rate"])
    assert all(v is not None and v > 0.0 for v in trace["update_rms"])

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for mode in (
        "bf16_adamw",
        "bf16_adam8bit",
        "bf16_rms8bit",
        "ternary_rms8bit",
        "scalar_rms8bit",
        "ternary_ste_rms8bit",
    ):
        model = TIMRGPT(
            GPTConfig(vocab_size=256, seq_len=16, n_layers=2, d_model=64, n_heads=2, mode=mode, seed=0)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_step(model, opt, x, y, lr_main_cur=1e-3, lr_aux_cur=1e-3, device=torch.device("cpu"))
        audit = audit_model_memory_components(model, opt)
        assert audit["linear_persistent_bytes"] + audit["non_linear_persistent_bytes"] == audit["persistent_bytes"]
        assert audit["tok_emb_bytes"] > 0 and audit["lm_head_bytes"] > 0 and audit["norms_bytes"] > 0


def test_vram_phase_profiler_cpu_smoke():
    for mode in ("bf16_adamw", "bf16_adamw_fused", "ternary_rms8bit"):
        out = profile_peak_vram_phases(
            size="small",
            mode=mode,
            grad_checkpoint=True,
            batch_size=2,
            seq_len=16,
            device=torch.device("cpu"),
        )
        assert out["status"] == "OK"
        assert out["persistent_audit_mib"] > 0.0


def test_paired_stats_exact():
    st = paired_stats([1.7366, 1.7610, 1.7628], [1.8520, 1.8924, 1.8229])
    assert st["n"] == 3
    assert st["mean"] == pytest.approx(-0.1023, abs=1e-4)
    assert 0.0 < st["p_value"] < 0.05
    assert st["ci95"][0] < st["mean"] < st["ci95"][1]
