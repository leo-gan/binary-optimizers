"""Unit tests for Sprint 3: 2:4 structured-sparse ternary packing, Triton unpack, and semi-structured export."""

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

from experiments.v0_21_nextgen_ternary.layers import (  # noqa: E402
    Sparse24TernaryEDLinear,
    pack_sparse24_ternary,
    project_sparse24_int8,
    unpack_sparse24_ternary_bf16,
)
from experiments.v0_21_nextgen_ternary.model import (  # noqa: E402
    GPTConfig,
    TIMRGPT,
    measure_lm_memory,
)
from experiments.v0_21_nextgen_ternary.train import train_step  # noqa: E402
from experiments.v0_21_nextgen_ternary.triton_kernels import (  # noqa: E402
    unpack_zq_sparse24_to_bf16_triton,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("shape", [(4, 4), (13, 20), (64, 64), (512, 1408)])
def test_sparse24_pack_unpack_roundtrip(shape: tuple[int, int]):
    torch.manual_seed(0)
    z_q = torch.randint(-127, 128, shape, dtype=torch.int8)
    w_24 = project_sparse24_int8(z_q, tau=42).to(dtype=torch.bfloat16)
    packed = pack_sparse24_ternary(w_24)
    assert packed.dtype == torch.uint16
    numel = shape[0] * shape[1]
    n_groups = numel // 4
    expected_u16 = (n_groups + 2) // 3
    assert packed.numel() == expected_u16
    if numel >= 64 * 64:
        bytes_per_param = (packed.numel() * 2) / numel
        assert bytes_per_param <= 0.168, f"expected <= 0.167 B/p, got {bytes_per_param:.4f}"
    unpacked = unpack_sparse24_ternary_bf16(packed, shape)
    assert unpacked.dtype == torch.bfloat16
    assert torch.equal(unpacked, w_24)

    # Invalid 3-of-4 non-zeros must raise ValueError
    bad = torch.tensor([[1.0, -1.0, 1.0, 0.0]], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="2:4 sparsity"):
        pack_sparse24_ternary(bad)


@pytest.mark.parametrize("z_max", [1.5, 2.0])
def test_sparse24_projection_enforces_2_of_4(z_max: float):
    torch.manual_seed(7)
    tau = int((0.5 / (z_max / 127.0)) // 1)
    z_q = torch.randint(-127, 128, (32, 64), dtype=torch.int8)
    w = project_sparse24_int8(z_q, tau=tau)
    assert w.dtype == torch.int8
    assert torch.all((w == -1) | (w == 0) | (w == 1))
    nnz_per_group = (w.reshape(-1, 4) != 0).sum(dim=1)
    assert torch.all(nnz_per_group <= 2)


@requires_cuda
@pytest.mark.parametrize("z_max", [1.5, 2.0])
def test_triton_sparse24_unpack_bit_exact(z_max: float):
    dev = torch.device("cuda")
    layer = Sparse24TernaryEDLinear(512, 256, z_max=z_max, seed=3).to(dev)
    # Random + tie-heavy z_q to exercise tie-breaking deterministically
    torch.manual_seed(21)
    z_rand = torch.randint(-127, 128, (256, 512), device=dev, dtype=torch.int8)
    z_ties = torch.tensor([85, -85, 85, -85], device=dev, dtype=torch.int8).repeat(256, 128)
    for z in (z_rand, z_ties):
        with torch.no_grad():
            layer.z_q.copy_(z)
        ref = project_sparse24_int8(layer.z_q, layer.tau).to(dtype=torch.bfloat16)
        tri = unpack_zq_sparse24_to_bf16_triton(layer.z_q, layer.tau)
        assert tri.dtype == torch.bfloat16
        assert torch.equal(tri, ref)


@requires_cuda
def test_sparse24_triton_deterministic_bit_equivalent():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    ref = Sparse24TernaryEDLinear(128, 64, z_max=1.5, seed=5).to(dev)
    tri = copy.deepcopy(ref)
    ref.use_triton = False
    tri.use_triton = True
    ref.deterministic_quant = True
    tri.deterministic_quant = True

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
def test_sparse24_semi_structured_export_parity():
    dev = torch.device("cuda")
    torch.manual_seed(4)
    layer = Sparse24TernaryEDLinear(512, 256, z_max=1.5, seed=2).to(dev)
    layer.use_triton = True
    w_sparse = layer.export_semi_structured_bf16()
    x = torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_dense = layer(x)
        y_sparse = F.linear(x.reshape(-1, 512), w_sparse).reshape(2, 64, 256)
    assert torch.allclose(y_sparse, y_dense, rtol=1e-2, atol=1e-2)


def test_sparse24_synthetic_loss_reduction_and_memory():
    # Memory check on medium
    cfg_med = GPTConfig(
        vocab_size=256,
        seq_len=16,
        n_layers=10,
        d_model=512,
        n_heads=8,
        mode="sparse24_adafactor_z15",
        grad_checkpoint=True,
        seed=0,
    )
    m_med = TIMRGPT(cfg_med)
    opt_med = torch.optim.AdamW(m_med.parameters(), lr=1e-3)
    mem = measure_lm_memory(m_med, opt_med)
    assert mem["layer_buffer_bytes_per_param"] <= 1.02, f"memory exceeded: {mem}"

    # Synthetic loss reduction on small toy model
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
        mode="sparse24_adafactor_z15",
        grad_checkpoint=True,
        residual_depth_init=True,
        seed=3,
    )
    model = TIMRGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = [
        train_step(model, opt, x, y, lr_main_cur=0.03, lr_aux_cur=5e-3, device=torch.device("cpu"))
        for _ in range(15)
    ]
    assert losses[-1] < losses[0] - 0.3, f"sparse24 loss failed: {losses[0]:.3f} -> {losses[-1]:.3f}"
