"""Fused Triton kernels for BF16AdafactorTritonLinear and TiedBF16AdafactorEmbedding (v0.22)."""

from __future__ import annotations

import os
import sysconfig

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
if not os.path.exists(os.path.join(sysconfig.get_path("include") or "", "Python.h")):
    _fallback_inc = "/home/leo/.cache/rattler/cache/pkgs/python-3.12.16-h5f976f7_0_cpython/include/python3.12"
    if os.path.exists(os.path.join(_fallback_inc, "Python.h")):
        os.environ.setdefault("C_INCLUDE_PATH", _fallback_inc)

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_af_stats_kernel(
    gw_ptr,
    row_sq_ptr,
    col_sq_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    offs = offs_m[:, None] * N + offs_n[None, :]

    g = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g_sq = g * g
    tl.atomic_add(row_sq_ptr + offs_m, tl.sum(g_sq, axis=1), mask=mask_m)
    tl.atomic_add(col_sq_ptr + offs_n, tl.sum(g_sq, axis=0), mask=mask_n)


@triton.jit
def _bf16_af_d_rms_kernel(
    gw_ptr,
    r_ptr,
    c_ptr,
    inv_r_mean_bc2_ptr,
    g_clip_scale_ptr,
    d_row_sq_ptr,
    M,
    N,
    eps2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    offs = offs_m[:, None] * N + offs_n[None, :]

    inv_r_mean_bc2 = tl.load(inv_r_mean_bc2_ptr)
    g_clip_scale = tl.load(g_clip_scale_ptr)

    g = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32) * g_clip_scale
    r_val = tl.load(r_ptr + offs_m, mask=mask_m, other=0.0)
    c_val = tl.load(c_ptr + offs_n, mask=mask_n, other=0.0)

    v_hat = tl.maximum(r_val[:, None] * c_val[None, :] * inv_r_mean_bc2, 0.0)
    d = g / (tl.sqrt(v_hat) + eps2)
    tl.atomic_add(d_row_sq_ptr + offs_m, tl.sum(d * d, axis=1), mask=mask_m)


@triton.jit
def _bf16_af_update_kernel(
    w_ptr,
    gw_ptr,
    r_ptr,
    c_ptr,
    inv_r_mean_bc2_ptr,
    g_clip_scale_ptr,
    d_clip_scale_ptr,
    M,
    N,
    lr: float,
    weight_decay: float,
    eps2: tl.constexpr,
    rng_seed: int,
    DETERMINISTIC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    offs = offs_m[:, None] * N + offs_n[None, :]

    inv_r_mean_bc2 = tl.load(inv_r_mean_bc2_ptr)
    g_clip_scale = tl.load(g_clip_scale_ptr)
    d_clip_scale = tl.load(d_clip_scale_ptr)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32) * g_clip_scale
    r_val = tl.load(r_ptr + offs_m, mask=mask_m, other=0.0)
    c_val = tl.load(c_ptr + offs_n, mask=mask_n, other=0.0)

    v_hat = tl.maximum(r_val[:, None] * c_val[None, :] * inv_r_mean_bc2, 0.0)
    d = (g / (tl.sqrt(v_hat) + eps2)) * d_clip_scale

    w_new = w * (1.0 - lr * weight_decay) - lr * d

    if DETERMINISTIC:
        out = w_new.to(tl.bfloat16)
    else:
        bits = w_new.to(tl.uint32, bitcast=True)
        r16 = (tl.rand(rng_seed, offs) * 65536.0).to(tl.uint32) & 0xFFFF
        is_finite = (bits & 0x7F800000) != 0x7F800000
        rounded_bits = tl.where(is_finite, (bits + r16) & 0xFFFF0000, bits)
        out = rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    tl.store(w_ptr + offs, out, mask=mask)


def apply_bf16_adafactor_triton_(
    w_bf16: torch.Tensor,
    gw_bf16: torch.Tensor,
    r_fp32: torch.Tensor,
    c_fp32: torch.Tensor,
    step_count: torch.Tensor,
    *,
    lr: float,
    beta2: float = 0.95,
    eps1: float = 1e-30,
    eps2: float = 1e-8,
    d_clip: float | None = 1.0,
    weight_decay: float = 0.01,
    deterministic: bool = False,
    rng_seed: int = 0,
) -> None:
    """In-place 3-pass tiled BF16 Adafactor update matching BF16AdafactorLinear algebraically."""
    M, N = w_bf16.shape
    dev = w_bf16.device
    gw = gw_bf16.contiguous()

    row_sq_sum = torch.zeros(M, device=dev, dtype=torch.float32)
    col_sq_sum = torch.zeros(N, device=dev, dtype=torch.float32)

    block_m, block_n = 64, 64
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))

    _bf16_af_stats_kernel[grid](
        gw,
        row_sq_sum,
        col_sq_sum,
        M,
        N,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )

    g_norm = row_sq_sum.sum().sqrt()
    g_clip_scale = torch.where(g_norm > 1.0, 1.0 / (g_norm + 1e-6), 1.0)
    g_clip_sq = g_clip_scale * g_clip_scale

    step_count.add_(1)
    row_mean = row_sq_sum * (g_clip_sq / float(N)) + eps1
    col_mean = col_sq_sum * (g_clip_sq / float(M)) + eps1
    r_fp32.mul_(beta2).add_(row_mean, alpha=1.0 - beta2)
    c_fp32.mul_(beta2).add_(col_mean, alpha=1.0 - beta2)

    bc2 = 1.0 - torch.pow(float(beta2), step_count.to(dtype=torch.float32))
    r_mean = r_fp32.mean().clamp_min(1e-30)
    inv_r_mean_bc2 = 1.0 / (r_mean * bc2)

    if d_clip is not None:
        d_row_sq = torch.zeros(M, device=dev, dtype=torch.float32)
        _bf16_af_d_rms_kernel[grid](
            gw,
            r_fp32,
            c_fp32,
            inv_r_mean_bc2,
            g_clip_scale,
            d_row_sq,
            M,
            N,
            eps2=float(eps2),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        rms_d = (d_row_sq.sum() / float(M * N)).sqrt()
        d_clip_scale = torch.where(rms_d > float(d_clip), float(d_clip) / rms_d, 1.0)
    else:
        d_clip_scale = torch.ones((), device=dev, dtype=torch.float32)

    _bf16_af_update_kernel[grid](
        w_bf16,
        gw,
        r_fp32,
        c_fp32,
        inv_r_mean_bc2,
        g_clip_scale,
        d_clip_scale,
        M,
        N,
        lr=float(lr),
        weight_decay=float(weight_decay),
        eps2=float(eps2),
        rng_seed=int(rng_seed),
        DETERMINISTIC=bool(deterministic),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )
