"""CPU unit tests for v0.21 Next-Gen ~1.0 B/p ternary layers, stabilizers, and model."""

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

from experiments.v0_21_nextgen_ternary.layers import (  # noqa: E402
    BF16AdafactorLinear,
    TernaryOrthoEDLinear,
    TernaryResOrthoEDLinear,
    UnifiedInt8AdafactorLinear,
    newton_schulz_ortho,
    stochastic_round_bf16,
    unpack_trits5_bf16,
)
from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    TERNARY_MODES,
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)
from experiments.v0_21_nextgen_ternary.train import train_step  # noqa: E402


@pytest.mark.parametrize("z_max", [1.5, 2.0])
@pytest.mark.parametrize("shape", [(1, 1), (7, 5), (13, 19), (64, 64)])
def test_pack_trits5_export_parity(z_max: float, shape: tuple[int, int]):
    out_f, in_f = shape
    layer = UnifiedInt8AdafactorLinear(in_f, out_f, z_max=z_max, seed=7)
    # Also perturb z_q across all bins to test full range, not just init values
    torch.manual_seed(13)
    with torch.no_grad():
        layer.z_q.copy_(torch.randint(-127, 128, shape, dtype=torch.int8))
    w_bf16 = layer.unpack_bf16()
    packed = layer.export_packed_trits5()
    assert packed.dtype == torch.uint8
    assert packed.numel() == (out_f * in_f + 4) // 5
    unpacked = unpack_trits5_bf16(packed, shape)
    assert torch.equal(unpacked, w_bf16)


@pytest.mark.parametrize("z_max", [1.5, 2.0])
def test_stochastic_vs_deterministic_rounding(z_max: float):
    layer_det_1 = TernaryOrthoEDLinear(64, 64, z_max=z_max, seed=1)
    layer_det_2 = TernaryOrthoEDLinear(64, 64, z_max=z_max, seed=1)
    layer_det_1.deterministic_quant = True
    layer_det_2.deterministic_quant = True
    layer_det_1.current_lr = 0.005
    layer_det_2.current_lr = 0.005

    # Sub-LSB perturbation (~0.25 * delta_z)
    d = torch.full((64, 64), (0.25 * layer_det_1.delta_z) / 0.005, dtype=torch.float32)
    z0 = layer_det_1.z_q.clone()
    layer_det_1._commit_unified_direction_(d)
    layer_det_2._commit_unified_direction_(d)
    assert torch.equal(layer_det_1.z_q, layer_det_2.z_q)
    # Deterministic rounding snaps < 0.5 LSB perturbation back to z0
    assert torch.equal(layer_det_1.z_q, z0)

    # Stochastic rounding should move ~25% of entries by -1 LSB on average
    torch.manual_seed(42)
    layer_sr = TernaryOrthoEDLinear(128, 128, z_max=z_max, seed=1)
    layer_sr.deterministic_quant = False
    layer_sr.current_lr = 0.005
    z_sr_0 = layer_sr.z_q.clone()
    d_sr = torch.full((128, 128), (0.25 * layer_sr.delta_z) / 0.005, dtype=torch.float32)
    layer_sr._commit_unified_direction_(d_sr)
    mean_shift = float((layer_sr.z_q.float() - z_sr_0.float()).mean().item())
    assert -0.30 < mean_shift < -0.20, f"expected ~ -0.25 shift, got {mean_shift:.4f}"


def test_adafactor_zero_underflow_on_extreme_dynamic_range():
    layer = UnifiedInt8AdafactorLinear(256, 64, z_max=1.5, seed=0)
    g = torch.full((64, 256), 1e-4, dtype=torch.float32)
    g[0, 0] = 1.0
    layer.apply_ed_grad_(g)

    assert torch.all(layer.r_fp32 > 0.0)
    assert torch.all(layer.c_fp32 > 0.0)
    r_mean = layer.r_fp32.mean()
    v_hat = (layer.r_fp32.unsqueeze(1) * layer.c_fp32.unsqueeze(0)) / r_mean
    assert torch.all(v_hat > 0.0)
    assert torch.isfinite(v_hat).all()


@pytest.mark.parametrize("shape", [(64, 32), (32, 64)])
def test_newton_schulz_ortho_singular_values_and_rms(shape: tuple[int, int]):
    torch.manual_seed(5)
    g = torch.randn(shape, dtype=torch.float32)
    d = newton_schulz_ortho(g, ns_steps=5)
    assert d.shape == shape
    assert d.dtype == torch.float32

    rms = float(d.pow(2).mean().sqrt().item())
    assert 0.80 < rms < 1.20, f"expected RMS ~ 1.0, got {rms:.4f}"

    m, n = shape
    x_unscaled = d / math.sqrt(max(m, n))
    svals = torch.linalg.svdvals(x_unscaled)
    # Quintic NS iterates converge singular values to ~[0.7, 1.2] around 1.0
    assert float(svals.min().item()) > 0.65
    assert float(svals.max().item()) < 1.25


def test_hysteresis_schmitt_trigger():
    layer_no_hyst = UnifiedInt8AdafactorLinear(32, 32, z_max=1.5, seed=0)
    layer_hyst = UnifiedInt8AdafactorLinear(32, 32, z_max=1.5, seed=0)
    # Zero buffers equal -> 0 extra bytes for hysteresis
    assert set(k for k, _ in layer_hyst.named_buffers()) == set(
        k for k, _ in layer_no_hyst.named_buffers()
    )

    with torch.no_grad():
        layer_no_hyst.z_q.zero_()
        layer_hyst.z_q.zero_()

    layer_no_hyst.deterministic_quant = True
    layer_hyst.deterministic_quant = True
    layer_no_hyst.current_lr = 1.0
    layer_hyst.current_lr = 1.0
    layer_hyst.hysteresis_delta = 0.20  # requires |u - 0| > 0.70 to flip

    # Step of -0.60 crosses tau (~0.50) but NOT 0.5 + 0.20 = 0.70
    d_small = torch.full((32, 32), 0.60, dtype=torch.float32)
    layer_no_hyst._commit_unified_direction_(d_small)
    layer_hyst._commit_unified_direction_(d_small)
    assert torch.all(layer_no_hyst.unpack_int8() == -1)
    assert torch.all(layer_hyst.unpack_int8() == 0)

    # Step of -0.80 from 0 exceeds 0.70 -> should flip even with hysteresis
    with torch.no_grad():
        layer_hyst.z_q.zero_()
    d_large = torch.full((32, 32), 0.80, dtype=torch.float32)
    layer_hyst._commit_unified_direction_(d_large)
    assert torch.all(layer_hyst.unpack_int8() == -1)


def test_sign_agreement_damping():
    layer_full = UnifiedInt8AdafactorLinear(16, 16, z_max=1.5, seed=0)
    layer_gated = UnifiedInt8AdafactorLinear(16, 16, z_max=1.5, seed=0)
    # Start at W=0, positive residual E = +0.20 (approx 17 * delta_z)
    z_pos = int(round(0.20 / layer_full.delta_z))
    with torch.no_grad():
        layer_full.z_q.fill_(z_pos)
        layer_gated.z_q.fill_(z_pos)

    layer_full.deterministic_quant = True
    layer_gated.deterministic_quant = True
    layer_full.current_lr = 0.10
    layer_gated.current_lr = 0.10
    layer_gated.sign_gate_gamma = 0.30
    layer_gated.sign_gate_eps = 0.05

    # Opposing step: E > 0, step = -0.10 * d < 0 (when d > 0) -> damped by 0.30
    d_opp = torch.ones((16, 16), dtype=torch.float32)
    layer_full._commit_unified_direction_(d_opp)
    layer_gated._commit_unified_direction_(d_opp)
    z_full_opp = float(layer_full.z_q[0, 0].item()) * layer_full.delta_z
    z_gated_opp = float(layer_gated.z_q[0, 0].item()) * layer_gated.delta_z
    assert z_gated_opp > z_full_opp  # less movement against residual

    # Aligned step: E > 0, step = -0.10 * d > 0 (when d < 0) -> full strength
    with torch.no_grad():
        layer_full.z_q.fill_(z_pos)
        layer_gated.z_q.fill_(z_pos)
    d_align = -torch.ones((16, 16), dtype=torch.float32)
    layer_full._commit_unified_direction_(d_align)
    layer_gated._commit_unified_direction_(d_align)
    assert torch.equal(layer_full.z_q, layer_gated.z_q)


def test_autoflip_adjusts_lr_and_respects_bounds():
    layer = UnifiedInt8AdafactorLinear(32, 32, z_max=1.5, seed=0)
    layer.deterministic_quant = True
    layer.autoflip_enabled = True
    layer.autoflip_kappa = 0.2
    layer.autoflip_lr_min = 1e-3
    layer.autoflip_lr_max = 0.2

    # 0 flips when target=1e-2 -> LR should increase
    layer.current_lr = 0.02
    layer.autoflip_target = 1e-2
    layer._commit_unified_direction_(torch.zeros((32, 32), dtype=torch.float32))
    assert layer.current_lr > 0.02
    assert layer.current_lr <= 0.2

    # Huge flips (flip_rate ~ 1.0) when target=1e-4 -> LR should decrease
    with torch.no_grad():
        layer.z_q.zero_()
    layer.current_lr = 0.1
    layer.autoflip_target = 1e-4
    layer._commit_unified_direction_(torch.ones((32, 32), dtype=torch.float32) * 10.0)
    assert layer.current_lr < 0.1
    assert layer.current_lr >= 1e-3

    # Clamped at lr_max and lr_min
    layer.current_lr = 0.199
    layer.autoflip_target = 1.0
    layer._commit_unified_direction_(torch.zeros((32, 32), dtype=torch.float32))
    assert layer.current_lr <= 0.2 + 1e-12

    layer.current_lr = 1.01e-3
    layer.autoflip_target = 1e-6
    with torch.no_grad():
        layer.z_q.zero_()
    layer._commit_unified_direction_(torch.ones((32, 32), dtype=torch.float32) * 100.0)
    assert layer.current_lr >= 1e-3 - 1e-12


@pytest.mark.parametrize("mode", TERNARY_MODES)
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

    m_ckpt.set_fused_update(True)
    m_ckpt.set_deterministic_quant(True)
    m_ckpt.set_layer_lr(0.03)

    m_eager.set_fused_update(False)
    m_eager.set_deterministic_quant(True)
    m_eager.set_layer_lr(0.03)

    torch.manual_seed(0)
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


@pytest.mark.parametrize("mode", TERNARY_MODES)
def test_persistent_memory_budget_medium(mode: str):
    cfg = GPTConfig(
        vocab_size=256,
        seq_len=16,
        n_layers=10,
        d_model=512,
        n_heads=8,
        mode=mode,
        grad_checkpoint=True,
        seed=0,
    )
    model = TIMRGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    train_step(model, opt, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=torch.device("cpu"))
    mem = measure_lm_memory(model, opt)
    assert mem["layer_buffer_bytes_per_param"] <= 1.02, f"{mode}: {mem}"
    assert mem["bytes_per_linear_param"] <= 1.04, f"{mode}: {mem}"


@pytest.mark.parametrize(
    "mode,lr,hyst,gate,autoflip",
    [
        ("bf16_adamw", 5e-3, 0.0, 1.0, False),
        ("unified_adafactor_z15", 0.03, 0.0, 1.0, False),
        ("unified_adafactor_z20", 0.03, 0.0, 1.0, False),
        ("ternary_ortho_ed_z15", 0.02, 0.0, 1.0, False),
        ("ternary_ortho_ed_z20", 0.02, 0.0, 1.0, False),
        ("ternary_res_ortho_ed_z15", 0.02, 0.0, 1.0, False),
        ("ternary_res_ortho_ed_z20", 0.02, 0.0, 1.0, False),
        ("unified_adafactor_z15", 0.03, 0.15, 1.0, False),
        ("unified_adafactor_z15", 0.03, 0.0, 0.3, False),
        ("unified_adafactor_z15", 0.03, 0.0, 1.0, True),
    ],
)
def test_synthetic_loss_reduction(
    mode: str, lr: float, hyst: float, gate: float, autoflip: bool
):
    torch.manual_seed(3)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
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
    if mode != "bf16_adamw":
        model.set_layer_lr(lr)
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
                autoflip_enabled=autoflip,
                autoflip_target_cur=2e-3,
                hysteresis_delta_cur=hyst,
                sign_gate_gamma_cur=gate,
                device=torch.device("cpu"),
            )
        )
    assert losses[-1] < losses[0] - 0.3, f"{mode} (hyst={hyst}, gate={gate}, af={autoflip}): {losses[0]:.3f} -> {losses[-1]:.3f}"


@pytest.mark.parametrize("val", [0.123456, -0.371234, 0.0, 1.00390625])
def test_stochastic_round_bf16_unbiased(val: float):
    torch.manual_seed(0)
    x = torch.full((40000,), val, dtype=torch.float32)
    sr = stochastic_round_bf16(x)
    assert sr.dtype == torch.bfloat16
    mean_err = abs(float(sr.float().mean().item()) - val)
    tol = 1e-4 if val != 0.0 else 0.0
    assert mean_err <= tol, f"BF16 SR bias for {val}: err={mean_err}"


def test_bf16_adafactor_budget_and_loss():
    cfg_med = GPTConfig(
        vocab_size=256, seq_len=16, n_layers=10, d_model=512, n_heads=8,
        mode="bf16_adafactor", grad_checkpoint=True, seed=0,
    )
    m_med = TIMRGPT(cfg_med)
    opt_med = torch.optim.AdamW(m_med.parameters(), lr=1e-3)
    mem = measure_lm_memory(m_med, opt_med)
    assert 2.00 < mem["bytes_per_linear_param"] < 2.02, mem

    torch.manual_seed(3)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
    cfg = GPTConfig(
        vocab_size=32, seq_len=32, n_layers=2, d_model=64, n_heads=2,
        mode="bf16_adafactor", grad_checkpoint=True, residual_depth_init=True, seed=3,
    )
    model = TIMRGPT(cfg)
    assert any(isinstance(l, BF16AdafactorLinear) for l in model.fused_layers())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = [
        train_step(model, opt, x, y, lr_main_cur=2e-3, lr_aux_cur=5e-3, device=torch.device("cpu"))
        for _ in range(15)
    ]
    assert losses[-1] < losses[0] - 0.3, f"bf16_adafactor: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_freeze_alpha_keeps_alpha_constant():
    cfg = GPTConfig(
        vocab_size=32, seq_len=16, n_layers=2, d_model=64, n_heads=2,
        mode="unified_adafactor_z15", grad_checkpoint=True, seed=3,
    )
    model = TIMRGPT(cfg)
    model.freeze_alphas_()
    init_alphas = [l.alpha.detach().clone() for l in model.fused_layers()]
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    for _ in range(5):
        train_step(model, opt, x, y, lr_main_cur=0.03, lr_aux_cur=5e-3, device=torch.device("cpu"))
    for a0, layer in zip(init_alphas, model.fused_layers()):
        assert not layer.alpha.requires_grad
        assert layer.alpha.grad is None
        assert torch.equal(layer.alpha, a0)


def test_fp32_adafactor_and_int8_fixedpoint_modes():
    from experiments.v0_21_nextgen_ternary.layers import (
        FP32AdafactorLinear,
        Int8FixedPointAdafactorLinear,
    )

    cfg_fp32 = GPTConfig(
        vocab_size=256, seq_len=16, n_layers=10, d_model=512, n_heads=8,
        mode="fp32_adafactor", grad_checkpoint=True, seed=0,
    )
    m_fp32 = TIMRGPT(cfg_fp32)
    mem_fp32 = measure_lm_memory(m_fp32, torch.optim.AdamW(m_fp32.parameters(), lr=1e-3))
    assert 4.00 < mem_fp32["bytes_per_linear_param"] < 4.02, mem_fp32
    assert any(isinstance(l, FP32AdafactorLinear) for l in m_fp32.fused_layers())

    cfg_i8 = GPTConfig(
        vocab_size=256, seq_len=16, n_layers=10, d_model=512, n_heads=8,
        mode="int8_fixedpoint_z15", grad_checkpoint=True, use_triton=True, seed=0,
    )
    m_i8 = TIMRGPT(cfg_i8)
    opt_i8 = torch.optim.AdamW(m_i8.parameters(), lr=1e-3)
    mem_i8_pre = measure_lm_memory(m_i8, opt_i8)
    assert 1.018 < mem_i8_pre["bytes_per_linear_param"] < 1.020, mem_i8_pre
    train_step(
        m_i8, opt_i8,
        torch.randint(0, 256, (1, 8)), torch.randint(0, 256, (1, 8)),
        lr_main_cur=0.03, lr_aux_cur=1e-3, device=torch.device("cpu"),
    )
    mem_i8 = measure_lm_memory(m_i8, opt_i8)
    assert 1.032 < mem_i8["bytes_per_linear_param"] < 1.033, mem_i8
    assert any(isinstance(l, Int8FixedPointAdafactorLinear) for l in m_i8.fused_layers())
    assert all(not l.use_triton for l in m_i8.fused_layers())

    torch.manual_seed(7)
    seq = torch.arange(33) % 32
    x = seq[:-1].unsqueeze(0).repeat(4, 1)
    y = seq[1:].unsqueeze(0).repeat(4, 1)
    for mode_name, lr_val in [("fp32_adafactor", 2e-3), ("int8_fixedpoint_z15", 0.03)]:
        cfg = GPTConfig(
            vocab_size=32, seq_len=32, n_layers=2, d_model=64, n_heads=2,
            mode=mode_name, grad_checkpoint=True, residual_depth_init=True, seed=3,
        )
        mod = TIMRGPT(cfg)
        opt = torch.optim.AdamW(mod.parameters(), lr=5e-3)
        losses = [
            train_step(mod, opt, x, y, lr_main_cur=lr_val, lr_aux_cur=5e-3, device=torch.device("cpu"))
            for _ in range(15)
        ]
        assert losses[-1] < losses[0] - 0.3, f"{mode_name}: {losses[0]:.3f} -> {losses[-1]:.3f}"
        if mode_name == "int8_fixedpoint_z15":
            w_u = mod.fused_layers()[0].unpack_bf16()
            unique_vals = torch.unique(w_u)
            assert len(unique_vals) > 3, f"Expected non-ternary fixed-point values, got {unique_vals}"
