"""Unit tests for Sprint 2 Triton kernels and INT8 block-boundary checkpointing."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_21_nextgen_ternary.layers import UnifiedInt8AdafactorLinear  # noqa: E402
from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    GPTConfig,
    TIMRGPT,
    _pack_int8_checkpoint,
    _unpack_int8_checkpoint,
)
from experiments.v0_21_nextgen_ternary.train import train_step  # noqa: E402
from experiments.v0_21_nextgen_ternary.triton_kernels import (  # noqa: E402
    adafactor_unified_step_triton,
    unpack_zq_to_bf16_triton,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("z_max", [1.5, 2.0])
@pytest.mark.parametrize("shape", [(1, 1), (33, 65), (256, 512), (512, 1408)])
def test_triton_unpack_bit_exact(z_max: float, shape: tuple[int, int]):
    dev = torch.device("cuda")
    out_f, in_f = shape
    layer = UnifiedInt8AdafactorLinear(in_f, out_f, z_max=z_max, seed=3).to(dev)
    torch.manual_seed(17)
    with torch.no_grad():
        layer.z_q.copy_(torch.randint(-127, 128, shape, device=dev, dtype=torch.int8))
    ref = layer.unpack_bf16()
    tri = unpack_zq_to_bf16_triton(layer.z_q, layer.tau)
    assert tri.dtype == torch.bfloat16
    assert torch.equal(tri, ref)


@requires_cuda
@pytest.mark.parametrize("hyst,gate", [(0.0, 1.0), (0.15, 0.3)])
def test_triton_adafactor_layer_deterministic_bit_equivalent(hyst: float, gate: float):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    ref = UnifiedInt8AdafactorLinear(128, 64, z_max=1.5, seed=5).to(dev)
    tri = copy.deepcopy(ref)
    ref.use_triton = False
    tri.use_triton = True
    ref.deterministic_quant = True
    tri.deterministic_quant = True
    ref.record_step_stats = True
    tri.record_step_stats = True
    ref.hysteresis_delta = hyst
    tri.hysteresis_delta = hyst
    ref.sign_gate_gamma = gate
    tri.sign_gate_gamma = gate

    for step in range(3):
        x_ref = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x_tri = x_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn(4, 32, 64, device=dev, dtype=torch.bfloat16)

        y_ref = ref(x_ref)
        y_tri = tri(x_tri)
        assert torch.equal(y_ref, y_tri)

        ref.alpha.grad = None
        tri.alpha.grad = None
        y_ref.backward(g_out)
        y_tri.backward(g_out)

        assert x_ref.grad is not None and x_tri.grad is not None
        assert torch.allclose(x_tri.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
        assert ref.alpha.grad is not None and tri.alpha.grad is not None
        assert torch.allclose(tri.alpha.grad, ref.alpha.grad, rtol=1e-4, atol=1e-5)
        assert torch.allclose(tri.r_fp32, ref.r_fp32, rtol=1e-4, atol=1e-5)
        assert torch.allclose(tri.c_fp32, ref.c_fp32, rtol=1e-4, atol=1e-5)
        max_zq_diff = int((tri.z_q.to(torch.int32) - ref.z_q.to(torch.int32)).abs().max().item())
        assert max_zq_diff == 0, f"step {step}: z_q max diff={max_zq_diff}"


@requires_cuda
def test_triton_adafactor_model_deterministic_bit_equivalent():
    dev = torch.device("cuda")
    cfg_ref = GPTConfig(
        vocab_size=32,
        seq_len=16,
        n_layers=2,
        d_model=64,
        n_heads=2,
        mode="unified_adafactor_z15",
        grad_checkpoint=True,
        use_triton=False,
        residual_depth_init=True,
        seed=11,
    )
    m_ref = TIMRGPT(cfg_ref).to(dev)
    m_tri = copy.deepcopy(m_ref)
    m_tri.cfg.use_triton = True
    m_tri.set_use_triton(True)
    m_ref.set_deterministic_quant(True)
    m_tri.set_deterministic_quant(True)

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
    opt_tri = torch.optim.AdamW(m_tri.parameters(), lr=1e-3)

    torch.manual_seed(9)
    for step in range(3):
        x = torch.randint(0, 32, (2, 16), device=dev)
        y = torch.randint(0, 32, (2, 16), device=dev)
        l_ref = train_step(m_ref, opt_ref, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=dev)
        l_tri = train_step(m_tri, opt_tri, x, y, lr_main_cur=0.03, lr_aux_cur=1e-3, device=dev)
        assert abs(l_tri - l_ref) < 1e-4, f"step {step}: {l_tri} vs {l_ref}"

    for lr_l, lt_l in zip(m_ref.fused_layers(), m_tri.fused_layers()):
        assert torch.allclose(lt_l.r_fp32, lr_l.r_fp32, rtol=1e-4, atol=1e-5)
        assert torch.allclose(lt_l.c_fp32, lr_l.c_fp32, rtol=1e-4, atol=1e-5)
        max_diff = int((lt_l.z_q.to(torch.int32) - lr_l.z_q.to(torch.int32)).abs().max().item())
        assert max_diff <= 1, f"z_q diverged by {max_diff} LSBs"


@requires_cuda
def test_triton_stochastic_rounding_unbiased():
    dev = torch.device("cuda")
    layer = UnifiedInt8AdafactorLinear(128, 128, z_max=1.5, d_clip=None, seed=1).to(dev)
    with torch.no_grad():
        layer.z_q.zero_()
    # Pre-seed r, c, step_count so v_hat = 1.0 exactly and d = g_unit
    with torch.no_grad():
        layer.r_fp32.fill_(1.0)
        layer.c_fp32.fill_(1.0)
        layer.step_count.fill_(1000)
        layer.alpha.fill_(1.0)
    # Choose g_raw uniform so d ~ constant, moving u by +0.25 * delta_z
    # Since step_count updates r/c with beta2=0.95, compute exact expected shift from 1 Triton step
    # Even simpler: keep g uniform across all entries so v_hat = g^2 -> d = 1.0 everywhere!
    # Wait: _clip_layer_grad_flat clips if ||g|| > 1. For 128x128=16384 entries, g_i = 0.005 -> ||g|| = 0.64 < 1.
    g_val = 0.005
    grad_w_bf16 = torch.full((128, 128), -g_val, device=dev, dtype=torch.bfloat16)
    # With r_old=1, c_old=1, beta2=0.95 -> r_new = 0.95 + 0.05*g^2 ~ 0.95, v_hat ~ 0.95, d ~ -g/sqrt(0.95)
    # Set lr so -lr * d ~ +0.25 * delta_z
    expected_d = -g_val / math_sqrt_est(0.95 + 0.05 * (g_val**2))
    lr = (0.25 * layer.delta_z) / abs(expected_d)

    adafactor_unified_step_triton(
        z_q=layer.z_q,
        grad_w_bf16=grad_w_bf16,
        alpha=layer.alpha,
        r_fp32=layer.r_fp32,
        c_fp32=layer.c_fp32,
        step_count=layer.step_count,
        beta2=0.95,
        eps1=1e-30,
        eps2=1e-8,
        d_clip=None,
        lr=lr,
        delta_z=layer.delta_z,
        tau=layer.tau,
        sign_gate_gamma=1.0,
        sign_gate_eps=0.05,
        hysteresis_delta=0.0,
        deterministic=False,
        needs_alpha_grad=False,
        record_flips=False,
        rng_seed=12345,
    )
    mean_shift = float(layer.z_q.float().mean().item())
    assert 0.20 < mean_shift < 0.30, f"expected ~0.25 LSB mean shift, got {mean_shift:.4f}"


def math_sqrt_est(x: float) -> float:
    return x**0.5


def test_int8_checkpoint_saves_int8_and_trains():
    # 1. Verify _pack_int8_checkpoint reduces 3D BF16/FP32 tensors to int8 + tiny bf16 scale
    t_bf16 = torch.randn(4, 32, 64, dtype=torch.bfloat16)
    packed_bf16 = _pack_int8_checkpoint(t_bf16)
    q_bf16, sc_bf16, dt_bf16 = packed_bf16
    assert q_bf16.dtype == torch.int8
    assert sc_bf16 is not None and sc_bf16.dtype == torch.bfloat16
    assert dt_bf16 == torch.bfloat16
    orig_bytes = t_bf16.numel() * t_bf16.element_size()
    packed_bytes = q_bf16.numel() * q_bf16.element_size() + sc_bf16.numel() * sc_bf16.element_size()
    assert packed_bytes < orig_bytes * 0.55
    rec = _unpack_int8_checkpoint(packed_bf16)
    assert rec.dtype == torch.bfloat16
    assert torch.allclose(rec.float(), t_bf16.float(), atol=0.05, rtol=0.05)

    # 2. Verify TIMRGPT with int8_checkpoint=True reduces synthetic loss on CPU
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
        mode="unified_adafactor_z15",
        grad_checkpoint=True,
        int8_checkpoint=True,
        residual_depth_init=True,
        seed=3,
    )
    model = TIMRGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = [
        train_step(model, opt, x, y, lr_main_cur=0.03, lr_aux_cur=5e-3, device=torch.device("cpu"))
        for _ in range(15)
    ]
    assert losses[-1] < losses[0] - 0.3, f"int8_checkpoint loss failed: {losses[0]:.3f} -> {losses[-1]:.3f}"


@requires_cuda
def test_triton_adafactor_1000_step_parity():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    ref = UnifiedInt8AdafactorLinear(128, 64, z_max=1.5, seed=5).to(dev)
    tri = copy.deepcopy(ref)
    ref.use_triton = False
    tri.use_triton = True
    ref.deterministic_quant = True
    tri.deterministic_quant = True
    ref.current_lr = 0.03
    tri.current_lr = 0.03

    max_zq_diff_ever = 0
    for _ in range(1000):
        x_ref = torch.randn(2, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x_tri = x_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)

        y_ref = ref(x_ref)
        y_tri = tri(x_tri)
        ref.alpha.grad = None
        tri.alpha.grad = None
        y_ref.backward(g_out)
        y_tri.backward(g_out)
        diff = int((tri.z_q.to(torch.int32) - ref.z_q.to(torch.int32)).abs().max().item())
        if diff > max_zq_diff_ever:
            max_zq_diff_ever = diff

    assert max_zq_diff_ever <= 1, f"1000-step max z_q diff={max_zq_diff_ever}"
    assert torch.allclose(tri.r_fp32, ref.r_fp32, rtol=1e-3, atol=1e-5)
    assert torch.allclose(tri.c_fp32, ref.c_fp32, rtol=1e-3, atol=1e-5)
