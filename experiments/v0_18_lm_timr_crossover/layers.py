"""Fused layerwise-backward linear layers for v0.18 Transformer TIMR crossover.

Implements three memory-tracked linear layer families designed for block-level
activation checkpointing (`use_reentrant=False`) and zero global weight-gradient
accumulation:
  - `TernaryEDLinear` (~1.25 B/p): 2-bit packed trits (4/byte, BF16 LUT) + int8 SR residual
  - `ScalarEDLinear`  (~1.13 B/p): 1-bit packed signs (8/byte, BF16 LUT) + int8 SR residual
  - `BF16Adam8bitLinear` (~4.03 B/p): BF16 SR weights + blockwise 8-bit AdamW moments

All large state tensors are registered as buffers and updated immediately inside
custom `autograd.Function.backward` when `fused_update=True`, freeing `grad_w`
before moving to the preceding layer.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRIT_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_BIT_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def get_trit_lut_bf16(device: torch.device) -> torch.Tensor:
    """Return cached (256, 4) bfloat16 LUT decoding uint8 packed trits."""
    lut = _TRIT_LUT_CACHE.get(device)
    if lut is None:
        b = torch.arange(256, device=device, dtype=torch.int32).unsqueeze(1)
        shifts = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.int32)
        lut = (((b >> shifts) & 0x03) - 1).to(dtype=torch.bfloat16)
        _TRIT_LUT_CACHE[device] = lut
    return lut


def get_bit_lut_bf16(device: torch.device) -> torch.Tensor:
    """Return cached (256, 8) bfloat16 LUT decoding uint8 packed ±1 bits."""
    lut = _BIT_LUT_CACHE.get(device)
    if lut is None:
        b = torch.arange(256, device=device, dtype=torch.int32).unsqueeze(1)
        shifts = torch.arange(8, device=device, dtype=torch.int32)
        lut = ((((b >> shifts) & 1) * 2) - 1).to(dtype=torch.bfloat16)
        _BIT_LUT_CACHE[device] = lut
    return lut


def pack_trits(w_trit: torch.Tensor) -> torch.Tensor:
    """Pack {-1, 0, +1} tensor into uint8 (4 trits per byte = 0.25 B/conn)."""
    u = (w_trit.reshape(-1).clamp(-1.0, 1.0).round() + 1.0).to(dtype=torch.uint8)
    pad = (4 - (u.numel() % 4)) % 4
    if pad:
        u = F.pad(u, (0, pad), value=1)  # pad with 0-trit (code 1)
    quads = u.reshape(-1, 4)
    return quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)


def unpack_trits_bf16(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 byte-array to bfloat16 {-1.0, 0.0, +1.0} via cached LUT."""
    numel = math.prod(shape)
    lut = get_trit_lut_bf16(packed.device)
    return lut[packed.long()].reshape(-1)[:numel].reshape(shape)


def pack_bits(w_pm1: torch.Tensor) -> torch.Tensor:
    """Pack ±1 tensor into uint8 (8 weights per byte = 0.125 B/conn)."""
    flat = (w_pm1.reshape(-1) > 0).to(dtype=torch.uint8)
    pad = (8 - (flat.numel() % 8)) % 8
    if pad:
        flat = F.pad(flat, (0, pad), value=0)
    groups = flat.reshape(-1, 8)
    shifts = torch.arange(8, device=flat.device, dtype=torch.uint8)
    return (groups << shifts).sum(dim=1).to(dtype=torch.uint8)


def unpack_bits_bf16(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 byte-array to bfloat16 {-1.0, +1.0} via cached LUT."""
    numel = math.prod(shape)
    lut = get_bit_lut_bf16(packed.device)
    return lut[packed.long()].reshape(-1)[:numel].reshape(shape)


def bf16_stochastic_round(x_fp32: torch.Tensor) -> torch.Tensor:
    """Unbiased IEEE-754 float32 -> bfloat16 stochastic rounding (no master copy)."""
    x = x_fp32.contiguous()
    bits = x.view(torch.int32)
    dither = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
    rounded_bits = torch.bitwise_and(bits + dither, -65536)
    return rounded_bits.view(torch.float32).to(dtype=torch.bfloat16)


class StochasticInt8Buffer(nn.Module):
    """Symmetric int8 [-127, 127] buffer with unbiased stochastic rounding (1.0 B/param)."""

    q: torch.Tensor

    def __init__(self, shape: tuple[int, ...], *, e_max: float):
        super().__init__()
        self.shape = tuple(int(d) for d in shape)
        self.e_max = float(e_max)
        self.scale = float(e_max) / 127.0
        self.register_buffer("q", torch.zeros(self.shape, dtype=torch.int8))

    def dequantize_fp32(self) -> torch.Tensor:
        return self.q.to(dtype=torch.float32) * self.scale

    @torch.no_grad()
    def quantize_write_(self, x: torch.Tensor, *, deterministic: bool = False) -> None:
        scaled = (x.detach().to(dtype=torch.float32) / self.scale).clamp(-127.0, 127.0)
        if deterministic:
            q_float = scaled.round()
        else:
            lo = torch.floor(scaled)
            prob = scaled - lo
            q_float = lo + (torch.rand_like(prob) < prob).to(dtype=torch.float32)
        self.q.copy_(q_float.clamp(-127.0, 127.0).to(dtype=torch.int8))


class _EDLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, alpha: torch.Tensor, layer: _EDLinearBase
    ) -> torch.Tensor:
        w_bf16 = layer.unpack_bf16()
        alpha_bf16 = alpha.abs().to(dtype=torch.bfloat16)
        ctx.save_for_backward(x, alpha)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        y = F.linear(x_bf16, w_bf16, bias=None)
        y = y * alpha_bf16.view(*([1] * (y.ndim - 1)), -1)
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, alpha = ctx.saved_tensors
        layer: _EDLinearBase = ctx.layer
        layer._backward_calls += 1

        out_features, in_features = layer.w_shape
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)
        w_bf16 = layer.unpack_bf16()
        alpha_abs = alpha.abs()

        grad_x = None
        if ctx.needs_input_grad[0]:
            g_scaled = g_out * alpha_abs.to(dtype=g_out.dtype).view(
                *([1] * (g_out.ndim - 1)), -1
            )
            gx_bf16 = torch.matmul(g_scaled.reshape(-1, out_features), w_bf16).reshape(x.shape)
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        grad_w_raw = torch.matmul(
            g_out.reshape(-1, out_features).t(),
            x_bf16.reshape(-1, in_features),
        ).to(dtype=torch.float32)

        grad_alpha = None
        if ctx.needs_input_grad[1]:
            alpha_sign = torch.where(alpha >= 0.0, 1.0, -1.0).to(dtype=torch.float32)
            ga = (grad_w_raw * w_bf16.to(dtype=torch.float32)).sum(dim=1, keepdim=True) * alpha_sign
            grad_alpha = ga.to(dtype=alpha.dtype)

        grad_w_unit = grad_w_raw * alpha_abs.to(dtype=torch.float32)
        del grad_w_raw, w_bf16
        if layer.fused_update:
            layer.apply_ed_grad_(grad_w_unit)
        else:
            layer._pending_grad = grad_w_unit
        return grad_x, grad_alpha, None


def _to_blocks(
    flat: torch.Tensor, *, padded_numel: int, n_blocks: int, block_size: int
) -> torch.Tensor:
    pad = padded_numel - flat.numel()
    if pad:
        flat = F.pad(flat, (0, pad))
    return flat.reshape(n_blocks, block_size)


def _dequant_int8_blocks(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    numel: int,
    padded_numel: int,
    n_blocks: int,
    block_size: int,
) -> torch.Tensor:
    blocks = _to_blocks(
        q.reshape(-1).to(dtype=torch.float32),
        padded_numel=padded_numel,
        n_blocks=n_blocks,
        block_size=block_size,
    )
    return (blocks * scale.unsqueeze(1)).reshape(-1)[:numel]


@torch.no_grad()
def _quant_int8_blocks_(
    flat: torch.Tensor,
    q_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    w_shape: tuple[int, int],
    *,
    padded_numel: int,
    n_blocks: int,
    block_size: int,
    stochastic: bool = True,
    signed: bool = True,
) -> None:
    numel = flat.numel()
    blocks = _to_blocks(flat, padded_numel=padded_numel, n_blocks=n_blocks, block_size=block_size)
    if signed:
        q_lo, q_hi, q_dtype = -127.0, 127.0, torch.int8
        vmax = blocks.abs().amax(dim=1).clamp_min(1e-12)
        sc = vmax / 127.0
    else:
        q_lo, q_hi, q_dtype = 0.0, 255.0, torch.uint8
        vmax = blocks.amax(dim=1).clamp_min(1e-12)
        sc = vmax / 255.0
    scale_buf.copy_(sc)
    scaled = (blocks / sc.unsqueeze(1)).clamp(q_lo, q_hi)
    if stochastic:
        lo = torch.floor(scaled)
        prob = scaled - lo
        q_float = lo + (torch.rand_like(prob) < prob).to(dtype=torch.float32)
    else:
        q_float = scaled.round()
    q_buf.copy_(
        q_float.clamp(q_lo, q_hi).reshape(-1)[:numel].reshape(w_shape).to(dtype=q_dtype)
    )


class _EDLinearBase(nn.Module):
    """Base linear layer for latent-free discrete weights with fused backward update."""

    w_shape: tuple[int, int]
    packed_weights: torch.Tensor
    alpha: nn.Parameter
    _pack_fn: Callable[[torch.Tensor], torch.Tensor]
    _unpack_fn: Callable[[torch.Tensor, tuple[int, ...]], torch.Tensor]
    _snap_fn: Callable[[torch.Tensor], torch.Tensor]

    def _init_ed_state(
        self,
        *,
        in_features: int,
        out_features: int,
        init_unit_w: torch.Tensor,
        init_alpha: float,
        e_max: float,
        allocate_residual: bool = True,
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.w_shape = (self.out_features, self.in_features)
        self.alpha = nn.Parameter(
            torch.full((self.out_features, 1), float(init_alpha), dtype=torch.float32)
        )
        self.register_buffer("packed_weights", type(self)._pack_fn(init_unit_w))
        if allocate_residual:
            self.residual = StochasticInt8Buffer(self.w_shape, e_max=e_max)
        self.current_lr: float = 0.05
        self.fused_update: bool = True
        self.deterministic_quant: bool = False
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def unpack_bf16(self) -> torch.Tensor:
        return type(self)._unpack_fn(self.packed_weights, self.w_shape)

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _EDLinearFn.apply(x, self.alpha, self)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        rms = g.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        g_hat = g / rms
        w_old = self.unpack_bf16().to(dtype=torch.float32)
        e_old = self.residual.dequantize_fp32()
        u = w_old + e_old - self.current_lr * g_hat
        w_new = type(self)._snap_fn(u)
        e_new = u - w_new
        self.packed_weights.copy_(type(self)._pack_fn(w_new))
        self.residual.quantize_write_(e_new, deterministic=self.deterministic_quant)

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_ed_grad_(self._pending_grad)
            self._pending_grad = None


def _snap_ternary(u: torch.Tensor) -> torch.Tensor:
    return u.clamp(-1.0, 1.0).round()


def _snap_binary(u: torch.Tensor) -> torch.Tensor:
    return torch.where(u >= 0.0, 1.0, -1.0)


class TernaryEDLinear(_EDLinearBase):
    """1.58-bit ternary linear layer: 2-bit packed trits + int8 SR residual (~1.25 B/p)."""

    _pack_fn = staticmethod(pack_trits)
    _unpack_fn = staticmethod(unpack_trits_bf16)
    _snap_fn = staticmethod(_snap_ternary)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_w = torch.randint(
            -1, 2, (out_features, in_features), generator=gen, dtype=torch.int8
        ).to(dtype=torch.float32)
        init_alpha = math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=init_w,
            init_alpha=init_alpha,
            e_max=e_max,
        )


class ScalarEDLinear(_EDLinearBase):
    """1-bit binary linear layer: 1-bit packed signs + int8 SR residual (~1.13 B/p)."""

    _pack_fn = staticmethod(pack_bits)
    _unpack_fn = staticmethod(unpack_bits_bf16)
    _snap_fn = staticmethod(_snap_binary)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        e_max: float = 2.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_w = (torch.randint(0, 2, (out_features, in_features), generator=gen, dtype=torch.float32) * 2.0) - 1.0
        init_alpha = math.sqrt(2.0 / in_features) * math.sqrt(2.0 / math.pi) * float(alpha_scale)
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=init_w,
            init_alpha=init_alpha,
            e_max=e_max,
        )


class TernaryECOLinear(_EDLinearBase):
    """1.58-bit ternary ECO: single int8 buffer holding momentum + error feedback (~1.27 B/p)."""

    _pack_fn = staticmethod(pack_trits)
    _unpack_fn = staticmethod(unpack_trits_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    m_q: torch.Tensor
    m_scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta: float = 0.9,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_w = torch.randint(
            -1, 2, (out_features, in_features), generator=gen, dtype=torch.int8
        ).to(dtype=torch.float32)
        init_alpha = math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=init_w,
            init_alpha=init_alpha,
            e_max=1.0,
            allocate_residual=False,
        )
        self.block_size = int(block_size)
        self.beta = float(beta)
        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size
        self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
        self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        rms = g.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        g_hat = (g / rms).reshape(-1)
        numel = g_hat.numel()
        m_old = _dequant_int8_blocks(
            self.m_q,
            self.m_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        m_prime = self.beta * m_old + (1.0 - self.beta) * g_hat
        w_old = self.unpack_bf16().to(dtype=torch.float32).reshape(-1)
        u = w_old - self.current_lr * m_prime
        w_new = _snap_ternary(u)
        e_new = u.clamp(-1.5, 1.5) - w_new
        eff_lr = max(self.current_lr, 1e-3)
        m_new = (m_prime - ((1.0 - self.beta) / (eff_lr * self.beta)) * e_new).clamp(-5.0, 5.0)
        self.packed_weights.copy_(pack_trits(w_new.reshape(self.w_shape)))
        _quant_int8_blocks_(
            m_new,
            self.m_q,
            self.m_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            stochastic=not self.deterministic_quant,
        )


class TernaryLionEDLinear(_EDLinearBase):
    """1.58-bit ternary + int8 SR residual + blockwise int8 Lion momentum (~2.27 B/p)."""

    _pack_fn = staticmethod(pack_trits)
    _unpack_fn = staticmethod(unpack_trits_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    m_q: torch.Tensor
    m_scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta1: float = 0.9,
        beta2: float = 0.95,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_w = torch.randint(
            -1, 2, (out_features, in_features), generator=gen, dtype=torch.int8
        ).to(dtype=torch.float32)
        init_alpha = math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=init_w,
            init_alpha=init_alpha,
            e_max=e_max,
        )
        self.block_size = int(block_size)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size
        self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
        self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        g_flat = g.reshape(-1)
        numel = g_flat.numel()
        m_old = _dequant_int8_blocks(
            self.m_q,
            self.m_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        c = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
        d = torch.where(c >= 0.0, 1.0, -1.0).reshape(self.w_shape)
        m_new = self.beta2 * m_old + (1.0 - self.beta2) * g_flat
        _quant_int8_blocks_(
            m_new,
            self.m_q,
            self.m_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            stochastic=not self.deterministic_quant,
        )

        w_old = self.unpack_bf16().to(dtype=torch.float32)
        e_old = self.residual.dequantize_fp32()
        u = w_old + e_old - self.current_lr * d
        w_new = _snap_ternary(u)
        e_new = u - w_new
        self.packed_weights.copy_(pack_trits(w_new))
        self.residual.quantize_write_(e_new, deterministic=self.deterministic_quant)


class TernaryAdam8bitLinear(_EDLinearBase):
    """1.58-bit ternary + int8 SR residual + blockwise 8-bit Adam moments (~3.28 B/p)."""

    _pack_fn = staticmethod(pack_trits)
    _unpack_fn = staticmethod(unpack_trits_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    m_q: torch.Tensor
    m_scale: torch.Tensor
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_w = torch.randint(
            -1, 2, (out_features, in_features), generator=gen, dtype=torch.int8
        ).to(dtype=torch.float32)
        init_alpha = math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=init_w,
            init_alpha=init_alpha,
            e_max=e_max,
        )
        self.block_size = int(block_size)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size
        self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
        self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("v_sqrt_q", torch.zeros(self.w_shape, dtype=torch.uint8))
        self.register_buffer("v_sqrt_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())

        g_flat = g.reshape(-1)
        g_norm = g_flat.norm()
        if float(g_norm.item()) > 1.0:
            g_flat = g_flat * (1.0 / (g_norm + 1e-6))

        numel = g_flat.numel()
        m_old = _dequant_int8_blocks(
            self.m_q,
            self.m_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        v_sqrt_old = _dequant_int8_blocks(
            self.v_sqrt_q,
            self.v_sqrt_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        v_old = v_sqrt_old * v_sqrt_old

        m_new = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
        v_new = self.beta2 * v_old + (1.0 - self.beta2) * (g_flat * g_flat)

        bc1 = 1.0 - (self.beta1**t)
        bc2 = 1.0 - (self.beta2**t)
        m_hat = m_new / bc1
        v_hat_sqrt = (v_new / bc2).clamp_min(0.0).sqrt()
        d = (m_hat / (v_hat_sqrt + self.eps)).reshape(self.w_shape)

        _quant_int8_blocks_(
            m_new,
            self.m_q,
            self.m_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            stochastic=False,
            signed=True,
        )
        _quant_int8_blocks_(
            v_new.clamp_min(0.0).sqrt(),
            self.v_sqrt_q,
            self.v_sqrt_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            stochastic=False,
            signed=False,
        )

        w_old = self.unpack_bf16().to(dtype=torch.float32)
        e_old = self.residual.dequantize_fp32()
        u = w_old + e_old - self.current_lr * d
        w_new = _snap_ternary(u)
        e_new = u - w_new
        self.packed_weights.copy_(pack_trits(w_new))
        self.residual.quantize_write_(e_new, deterministic=self.deterministic_quant)


class _BF16Adam8bitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, layer: BF16Adam8bitLinear) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        y = F.linear(x_bf16, layer.weight_bf16, bias=None)
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        layer: BF16Adam8bitLinear = ctx.layer
        layer._backward_calls += 1

        out_features, in_features = layer.w_shape
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)

        grad_x = None
        if ctx.needs_input_grad[0]:
            gx_bf16 = torch.matmul(g_out.reshape(-1, out_features), layer.weight_bf16).reshape(x.shape)
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        grad_w = torch.matmul(
            g_out.reshape(-1, out_features).t(),
            x_bf16.reshape(-1, in_features),
        ).to(dtype=torch.float32)

        if layer.fused_update:
            layer.apply_adam8bit_grad_(grad_w)
        else:
            layer._pending_grad = grad_w
        return grad_x, None


class BF16Adam8bitLinear(nn.Module):
    """BF16 stochastically-rounded weights + blockwise 8-bit AdamW moments (~4.03 B/p)."""

    weight_bf16: torch.Tensor
    m_q: torch.Tensor
    m_scale: torch.Tensor
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        init_std: float | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.w_shape = (self.out_features, self.in_features)
        self.block_size = int(block_size)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size

        std = float(init_std) if init_std is not None else 0.02
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = torch.randn(self.w_shape, generator=gen, dtype=torch.float32) * std
        self.register_buffer("weight_bf16", w_init.to(dtype=torch.bfloat16))
        self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
        self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("v_sqrt_q", torch.zeros(self.w_shape, dtype=torch.uint8))
        self.register_buffer("v_sqrt_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

        self.current_lr: float = 1e-3
        self.fused_update: bool = True
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BF16Adam8bitFn.apply(x, self)

    def _to_blocks(self, flat: torch.Tensor) -> torch.Tensor:
        pad = self.padded_numel - flat.numel()
        if pad:
            flat = F.pad(flat, (0, pad))
        return flat.reshape(self.n_blocks, self.block_size)

    @torch.no_grad()
    def apply_adam8bit_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())

        g_flat = g.reshape(-1)
        g_norm = g_flat.norm()
        if float(g_norm.item()) > 1.0:
            g_flat = g_flat * (1.0 / (g_norm + 1e-6))

        numel = g_flat.numel()
        m_blocks = self._to_blocks(self.m_q.reshape(-1).to(dtype=torch.float32))
        m_old = (m_blocks * self.m_scale.unsqueeze(1)).reshape(-1)[:numel]

        vs_blocks = self._to_blocks(self.v_sqrt_q.reshape(-1).to(dtype=torch.float32))
        v_sqrt_old = (vs_blocks * self.v_sqrt_scale.unsqueeze(1)).reshape(-1)[:numel]
        v_old = v_sqrt_old * v_sqrt_old

        m_new = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
        v_new = self.beta2 * v_old + (1.0 - self.beta2) * (g_flat * g_flat)

        bc1 = 1.0 - (self.beta1**t)
        bc2 = 1.0 - (self.beta2**t)
        m_hat = m_new / bc1
        v_hat_sqrt = (v_new / bc2).clamp_min(0.0).sqrt()

        w_fp32 = self.weight_bf16.reshape(-1).to(dtype=torch.float32)
        if self.weight_decay > 0.0:
            w_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        w_fp32.addcdiv_(m_hat, v_hat_sqrt.add_(self.eps), value=-self.current_lr)
        self.weight_bf16.copy_(bf16_stochastic_round(w_fp32).reshape(self.w_shape))

        # Re-quantize moments blockwise (int8 symmetric for m, uint8 for sqrt(v))
        mb = self._to_blocks(m_new)
        m_absmax = mb.abs().amax(dim=1).clamp_min(1e-12)
        m_sc = m_absmax / 127.0
        self.m_scale.copy_(m_sc)
        self.m_q.copy_(
            (mb / m_sc.unsqueeze(1)).round().clamp(-127.0, 127.0).reshape(-1)[:numel].reshape(self.w_shape).to(
                dtype=torch.int8
            )
        )

        vs_new = v_new.clamp_min(0.0).sqrt()
        vsb = self._to_blocks(vs_new)
        vs_max = vsb.amax(dim=1).clamp_min(1e-12)
        vs_sc = vs_max / 255.0
        self.v_sqrt_scale.copy_(vs_sc)
        self.v_sqrt_q.copy_(
            (vsb / vs_sc.unsqueeze(1)).round().clamp(0.0, 255.0).reshape(-1)[:numel].reshape(self.w_shape).to(
                dtype=torch.uint8
            )
        )

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_adam8bit_grad_(self._pending_grad)
            self._pending_grad = None


FusedLinear = (
    TernaryEDLinear
    | ScalarEDLinear
    | TernaryECOLinear
    | TernaryLionEDLinear
    | TernaryAdam8bitLinear
    | BF16Adam8bitLinear
)
