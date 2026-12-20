"""Fused Triton kernels for UnifiedInt8AdafactorLinear (v0.21 Sprint 2)."""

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
from triton.language.extra.cuda import libdevice


@triton.jit
def _unpack_zq_to_bf16_kernel(
    z_ptr,
    out_ptr,
    numel,
    tau: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int32)
    w = tl.where(z > tau, 1.0, tl.where(z < -tau, -1.0, 0.0)).to(tl.bfloat16)
    tl.store(out_ptr + offs, w, mask=mask)


def unpack_zq_to_bf16_triton(z_q: torch.Tensor, tau: int) -> torch.Tensor:
    """Unpack int8 z_q buffer directly to bfloat16 {-1.0, 0.0, +1.0} in one HBM pass."""
    z_contig = z_q.contiguous()
    out = torch.empty(z_contig.shape, device=z_contig.device, dtype=torch.bfloat16)
    numel = z_contig.numel()
    block = 1024
    grid = (triton.cdiv(numel, block),)
    _unpack_zq_to_bf16_kernel[grid](z_contig, out, numel, tau=int(tau), BLOCK=block)
    return out


@triton.jit
def _unpack_zq_sparse24_to_bf16_kernel(
    z_ptr,
    out_ptr,
    n_groups,
    tau: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_g = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    mask = offs_g < n_groups
    base = offs_g * 4

    z0 = tl.load(z_ptr + base + 0, mask=mask, other=0).to(tl.int32)
    z1 = tl.load(z_ptr + base + 1, mask=mask, other=0).to(tl.int32)
    z2 = tl.load(z_ptr + base + 2, mask=mask, other=0).to(tl.int32)
    z3 = tl.load(z_ptr + base + 3, mask=mask, other=0).to(tl.int32)

    a0 = tl.abs(z0)
    a1 = tl.abs(z1)
    a2 = tl.abs(z2)
    a3 = tl.abs(z3)

    # Exact top-2 rank matching torch.topk (earlier index wins ties)
    r0 = (a1 > a0).to(tl.int32) + (a2 > a0).to(tl.int32) + (a3 > a0).to(tl.int32)
    r1 = (a0 >= a1).to(tl.int32) + (a2 > a1).to(tl.int32) + (a3 > a1).to(tl.int32)
    r2 = (a0 >= a2).to(tl.int32) + (a1 >= a2).to(tl.int32) + (a3 > a2).to(tl.int32)
    r3 = (a0 >= a3).to(tl.int32) + (a1 >= a3).to(tl.int32) + (a2 >= a3).to(tl.int32)

    w0 = tl.where((r0 < 2) & (z0 > tau), 1.0, tl.where((r0 < 2) & (z0 < -tau), -1.0, 0.0)).to(
        tl.bfloat16
    )
    w1 = tl.where((r1 < 2) & (z1 > tau), 1.0, tl.where((r1 < 2) & (z1 < -tau), -1.0, 0.0)).to(
        tl.bfloat16
    )
    w2 = tl.where((r2 < 2) & (z2 > tau), 1.0, tl.where((r2 < 2) & (z2 < -tau), -1.0, 0.0)).to(
        tl.bfloat16
    )
    w3 = tl.where((r3 < 2) & (z3 > tau), 1.0, tl.where((r3 < 2) & (z3 < -tau), -1.0, 0.0)).to(
        tl.bfloat16
    )

    tl.store(out_ptr + base + 0, w0, mask=mask)
    tl.store(out_ptr + base + 1, w1, mask=mask)
    tl.store(out_ptr + base + 2, w2, mask=mask)
    tl.store(out_ptr + base + 3, w3, mask=mask)


def unpack_zq_sparse24_to_bf16_triton(z_q: torch.Tensor, tau: int) -> torch.Tensor:
    """Project 4-groups of int8 z_q onto top-2-of-4 ternary {-1, 0, +1} bfloat16 in Triton."""
    if z_q.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim must be divisible by 4, got {z_q.shape}")
    z_contig = z_q.contiguous()
    out = torch.empty(z_contig.shape, device=z_contig.device, dtype=torch.bfloat16)
    n_groups = z_contig.numel() // 4
    block_g = 256
    grid = (triton.cdiv(n_groups, block_g),)
    _unpack_zq_sparse24_to_bf16_kernel[grid](z_contig, out, n_groups, tau=int(tau), BLOCK_G=block_g)
    return out


@triton.jit
def _adafactor_stats_kernel(
    gw_ptr,
    zq_ptr,
    a_abs_ptr,
    a_sgn_ptr,
    row_sq_ptr,
    col_sq_ptr,
    ga_ptr,
    M,
    N,
    tau: tl.constexpr,
    NEED_GRAD_ALPHA: tl.constexpr,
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

    g_raw = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a_abs = tl.load(a_abs_ptr + offs_m, mask=mask_m, other=0.0)
    g_unit = g_raw * a_abs[:, None]
    g_sq = g_unit * g_unit

    r_sum = tl.sum(g_sq, axis=1)
    c_sum = tl.sum(g_sq, axis=0)
    tl.atomic_add(row_sq_ptr + offs_m, r_sum, mask=mask_m)
    tl.atomic_add(col_sq_ptr + offs_n, c_sum, mask=mask_n)

    if NEED_GRAD_ALPHA:
        z = tl.load(zq_ptr + offs, mask=mask, other=0).to(tl.int32)
        w = tl.where(z > tau, 1.0, tl.where(z < -tau, -1.0, 0.0))
        a_sgn = tl.load(a_sgn_ptr + offs_m, mask=mask_m, other=1.0)
        ga_tile = tl.sum(g_raw * w, axis=1) * a_sgn
        tl.atomic_add(ga_ptr + offs_m, ga_tile, mask=mask_m)


@triton.jit
def _adafactor_d_rms_kernel(
    gw_ptr,
    a_abs_ptr,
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

    g_raw = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a_abs = tl.load(a_abs_ptr + offs_m, mask=mask_m, other=0.0)
    r_val = tl.load(r_ptr + offs_m, mask=mask_m, other=0.0)
    c_val = tl.load(c_ptr + offs_n, mask=mask_n, other=0.0)

    g_unit = g_raw * (a_abs[:, None] * g_clip_scale)
    v_hat = tl.maximum(r_val[:, None] * c_val[None, :] * inv_r_mean_bc2, 0.0)
    d = g_unit / (tl.sqrt(v_hat) + eps2)
    d_row_sq = tl.sum(d * d, axis=1)
    tl.atomic_add(d_row_sq_ptr + offs_m, d_row_sq, mask=mask_m)


@triton.jit
def _adafactor_unified_update_kernel(
    zq_ptr,
    gw_ptr,
    a_abs_ptr,
    r_ptr,
    c_ptr,
    inv_r_mean_bc2_ptr,
    g_clip_scale_ptr,
    d_clip_scale_ptr,
    flip_count_ptr,
    M,
    N,
    lr: float,
    delta_z: tl.constexpr,
    inv_delta_z: tl.constexpr,
    tau: tl.constexpr,
    eps2: tl.constexpr,
    sign_gate_gamma: float,
    sign_gate_eps: tl.constexpr,
    hysteresis_delta: float,
    rng_seed: int,
    USE_SIGN_GATE: tl.constexpr,
    USE_HYSTERESIS: tl.constexpr,
    DETERMINISTIC: tl.constexpr,
    RECORD_FLIPS: tl.constexpr,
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

    z_old_i32 = tl.load(zq_ptr + offs, mask=mask, other=0).to(tl.int32)
    g_raw = tl.load(gw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a_abs = tl.load(a_abs_ptr + offs_m, mask=mask_m, other=0.0)
    r_val = tl.load(r_ptr + offs_m, mask=mask_m, other=0.0)
    c_val = tl.load(c_ptr + offs_n, mask=mask_n, other=0.0)

    g_unit = g_raw * (a_abs[:, None] * g_clip_scale)
    v_hat = tl.maximum(r_val[:, None] * c_val[None, :] * inv_r_mean_bc2, 0.0)
    d = (g_unit / (tl.sqrt(v_hat) + eps2)) * d_clip_scale

    z_old = z_old_i32.to(tl.float32) * delta_z
    step = -lr * d

    if USE_SIGN_GATE or USE_HYSTERESIS or RECORD_FLIPS:
        w_old = tl.where(z_old_i32 > tau, 1, tl.where(z_old_i32 < -tau, -1, 0))
    else:
        w_old = z_old_i32

    if USE_SIGN_GATE:
        e_old = z_old - w_old.to(tl.float32)
        opposing = (e_old * step < 0.0) & (tl.abs(e_old) >= sign_gate_eps)
        step = tl.where(opposing, step * sign_gate_gamma, step)

    u = z_old + step
    scaled = tl.maximum(-127.0, tl.minimum(127.0, u * inv_delta_z))

    if DETERMINISTIC:
        q_float = libdevice.rint(scaled)
    else:
        lo = tl.floor(scaled)
        prob = scaled - lo
        rand_val = tl.rand(rng_seed, offs)
        q_float = lo + tl.where(rand_val < prob, 1.0, 0.0)

    z_q_new = tl.maximum(-127, tl.minimum(127, q_float.to(tl.int32)))

    if USE_HYSTERESIS:
        w_cand = tl.where(z_q_new > tau, 1, tl.where(z_q_new < -tau, -1, 0))
        diff = tl.abs(u - w_old.to(tl.float32))
        block_mask = (w_cand != w_old) & (diff <= (0.5 + hysteresis_delta))
        lo_bin = tl.where(w_old == 1, tau + 1, tl.where(w_old == 0, -tau, -127))
        hi_bin = tl.where(w_old == -1, -(tau + 1), tl.where(w_old == 0, tau, 127))
        z_clamped = tl.maximum(lo_bin, tl.minimum(hi_bin, z_q_new))
        z_q_new = tl.where(block_mask, z_clamped, z_q_new)

    if RECORD_FLIPS:
        w_new = tl.where(z_q_new > tau, 1, tl.where(z_q_new < -tau, -1, 0))
        flips = tl.sum(tl.where((w_new != w_old) & mask, 1, 0))
        tl.atomic_add(flip_count_ptr, flips)

    tl.store(zq_ptr + offs, z_q_new.to(tl.int8), mask=mask)


def adafactor_unified_step_triton(
    *,
    z_q: torch.Tensor,
    grad_w_bf16: torch.Tensor,
    alpha: torch.Tensor,
    r_fp32: torch.Tensor,
    c_fp32: torch.Tensor,
    step_count: torch.Tensor,
    beta2: float,
    eps1: float,
    eps2: float,
    d_clip: float | None,
    lr: float,
    delta_z: float,
    tau: int,
    sign_gate_gamma: float,
    sign_gate_eps: float,
    hysteresis_delta: float,
    deterministic: bool,
    needs_alpha_grad: bool,
    record_flips: bool,
    rng_seed: int,
) -> tuple[torch.Tensor | None, float | None]:
    """Run fused Adafactor factor update and unified int8 z_q step in Triton (zero syncs unless recording flips)."""
    M, N = z_q.shape
    dev = z_q.device
    gw = grad_w_bf16.contiguous()
    alpha_flat = alpha.detach().reshape(-1)
    alpha_abs = alpha_flat.abs().to(dtype=torch.float32)
    alpha_sgn = torch.where(alpha_flat >= 0.0, 1.0, -1.0).to(dtype=torch.float32)

    row_sq_sum = torch.zeros(M, device=dev, dtype=torch.float32)
    col_sq_sum = torch.zeros(N, device=dev, dtype=torch.float32)
    grad_alpha = torch.zeros((M, 1), device=dev, dtype=torch.float32) if needs_alpha_grad else alpha_abs

    block_m, block_n = 64, 64
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))

    _adafactor_stats_kernel[grid](
        gw,
        z_q,
        alpha_abs,
        alpha_sgn,
        row_sq_sum,
        col_sq_sum,
        grad_alpha.reshape(-1) if needs_alpha_grad else grad_alpha,
        M,
        N,
        tau=int(tau),
        NEED_GRAD_ALPHA=bool(needs_alpha_grad),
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
        _adafactor_d_rms_kernel[grid](
            gw,
            alpha_abs,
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

    flip_count = (
        torch.zeros((), device=dev, dtype=torch.int32)
        if record_flips
        else torch.empty((), device=dev, dtype=torch.int32)
    )

    _adafactor_unified_update_kernel[grid](
        z_q,
        gw,
        alpha_abs,
        r_fp32,
        c_fp32,
        inv_r_mean_bc2,
        g_clip_scale,
        d_clip_scale,
        flip_count,
        M,
        N,
        lr=float(lr),
        delta_z=float(delta_z),
        inv_delta_z=1.0 / float(delta_z),
        tau=int(tau),
        eps2=float(eps2),
        sign_gate_gamma=float(sign_gate_gamma),
        sign_gate_eps=float(sign_gate_eps),
        hysteresis_delta=float(hysteresis_delta),
        rng_seed=int(rng_seed),
        USE_SIGN_GATE=bool(sign_gate_gamma < 1.0),
        USE_HYSTERESIS=bool(hysteresis_delta > 0.0),
        DETERMINISTIC=bool(deterministic),
        RECORD_FLIPS=bool(record_flips),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )

    out_ga = grad_alpha.to(dtype=alpha.dtype) if needs_alpha_grad else None
    out_flip = float(flip_count.item()) / float(M * N) if record_flips else None
    return out_ga, out_flip
