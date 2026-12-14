"""Fused layerwise-backward linear layers for v0.20 TIMR Paper v3.

Key v0.20 additions over v0.19:
  - Shared `_RMS8bitMomentsMixin` + new controls: `BF16RMS8bitLinear`, `TernarySTERMS8bitLinear`,
    `ScalarRMS8bitLinear` (closing the {ED, STE, BF16} x {Adam8bit, RMS8bit} causal 2x2 matrix)
  - Configurable `per_layer_clip` toggle across all fused layers (supporting `--clip-mode {per_layer, global}`)
  - Configurable `beta1` on `TernaryAdam8bitLinear` (and `beta2` on RMS/Adam8bit layers)
  - Fixed `TernaryECOLinear` LR-scaled momentum clamp (`m_max = 2.0 / eff_lr`) so `|lr * m|` can reach `0.5`
  - Zero-overhead on-demand per-step telemetry (`last_grad_norm`, `last_flip_rate`, `last_update_rms`)
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRIT5_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_BIT_LUT_CACHE: dict[torch.device, torch.Tensor] = {}

_LOG_V_DECADES = 6.0


def get_trit5_lut_bf16(device: torch.device) -> torch.Tensor:
    """Return cached (256, 5) bfloat16 LUT decoding base-3 5-trit uint8 bytes."""
    lut = _TRIT5_LUT_CACHE.get(device)
    if lut is None:
        b = torch.arange(256, device=device, dtype=torch.int32).unsqueeze(1)
        powers = torch.tensor([1, 3, 9, 27, 81], device=device, dtype=torch.int32)
        trits = ((b // powers) % 3) - 1
        trits[243:] = 0
        lut = trits.to(dtype=torch.bfloat16)
        _TRIT5_LUT_CACHE[device] = lut
    return lut


def get_bit_lut_bf16(device: torch.device) -> torch.Tensor:
    """Return cached (256, 8) bfloat16 LUT decoding uint8 packed +-1 bits."""
    lut = _BIT_LUT_CACHE.get(device)
    if lut is None:
        b = torch.arange(256, device=device, dtype=torch.int32).unsqueeze(1)
        shifts = torch.arange(8, device=device, dtype=torch.int32)
        lut = ((((b >> shifts) & 1) * 2) - 1).to(dtype=torch.bfloat16)
        _BIT_LUT_CACHE[device] = lut
    return lut


def pack_trits5(w_trit: torch.Tensor) -> torch.Tensor:
    """Pack {-1, 0, +1} tensor into uint8 via base-3 (5 trits per byte = 0.20 B/param)."""
    u = (w_trit.reshape(-1).clamp(-1.0, 1.0).round() + 1.0).to(dtype=torch.uint8)
    pad = (5 - (u.numel() % 5)) % 5
    if pad:
        u = F.pad(u, (0, pad), value=1)
    q = u.reshape(-1, 5)
    return (q[:, 0] + q[:, 1] * 3 + q[:, 2] * 9 + q[:, 3] * 27 + q[:, 4] * 81).to(dtype=torch.uint8)


def unpack_trits5_bf16(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack base-3 5-trit uint8 byte-array to bfloat16 {-1.0, 0.0, +1.0} via cached LUT."""
    numel = math.prod(shape)
    lut = get_trit5_lut_bf16(packed.device)
    return lut[packed.long()].reshape(-1)[:numel].reshape(shape)


def pack_bits(w_pm1: torch.Tensor) -> torch.Tensor:
    """Pack +-1 tensor into uint8 (8 weights per byte = 0.125 B/param)."""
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


def bf16_stochastic_round(x_fp32: torch.Tensor, *, deterministic: bool = False) -> torch.Tensor:
    """Unbiased IEEE-754 float32 -> bfloat16 stochastic rounding (or deterministic cast)."""
    if deterministic:
        return x_fp32.to(dtype=torch.bfloat16)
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

    def saturation_fraction(self) -> float:
        return float((self.q.abs() == 127).to(dtype=torch.float32).mean().item())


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


def _dequant_v_sqrt_blocks(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    numel: int,
    padded_numel: int,
    n_blocks: int,
    block_size: int,
    v_quant: str = "linear",
) -> torch.Tensor:
    if v_quant == "linear":
        return _dequant_int8_blocks(
            q, scale, numel=numel, padded_numel=padded_numel, n_blocks=n_blocks, block_size=block_size
        )
    if v_quant != "log":
        raise ValueError(f"Unknown v_quant {v_quant!r}; expected 'linear' or 'log'")
    blocks = _to_blocks(
        q.reshape(-1).to(dtype=torch.float32),
        padded_numel=padded_numel,
        n_blocks=n_blocks,
        block_size=block_size,
    )
    exponents = -_LOG_V_DECADES * (1.0 - (blocks - 1.0) / 254.0)
    vals = scale.unsqueeze(1) * torch.pow(10.0, exponents)
    decoded = torch.where(blocks > 0.0, vals, torch.zeros_like(vals))
    return decoded.reshape(-1)[:numel]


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


@torch.no_grad()
def _quant_v_sqrt_blocks_(
    flat: torch.Tensor,
    q_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    w_shape: tuple[int, int],
    *,
    padded_numel: int,
    n_blocks: int,
    block_size: int,
    v_quant: str = "linear",
) -> None:
    if v_quant == "linear":
        _quant_int8_blocks_(
            flat,
            q_buf,
            scale_buf,
            w_shape,
            padded_numel=padded_numel,
            n_blocks=n_blocks,
            block_size=block_size,
            stochastic=False,
            signed=False,
        )
        return
    if v_quant != "log":
        raise ValueError(f"Unknown v_quant {v_quant!r}; expected 'linear' or 'log'")
    numel = flat.numel()
    blocks = _to_blocks(flat, padded_numel=padded_numel, n_blocks=n_blocks, block_size=block_size)
    vmax = blocks.amax(dim=1).clamp_min(1e-12)
    scale_buf.copy_(vmax)
    ratio = blocks / vmax.unsqueeze(1)
    min_ratio = 10.0 ** (-_LOG_V_DECADES)
    u = (torch.log10(ratio.clamp_min(min_ratio)) + _LOG_V_DECADES) / _LOG_V_DECADES
    q_pos = (1.0 + 254.0 * u).round().clamp(1.0, 255.0)
    q_float = torch.where(ratio > 0.0, q_pos, torch.zeros_like(ratio))
    q_buf.copy_(q_float.reshape(-1)[:numel].reshape(w_shape).to(dtype=torch.uint8))


def _maybe_clip_layer_grad_flat(g: torch.Tensor, per_layer_clip: bool) -> tuple[torch.Tensor, float]:
    """Flatten gradient and optionally clip L2 norm <= 1.0, returning (g_flat, pre_clip_norm)."""
    g_flat = g.reshape(-1)
    g_norm = float(torch.linalg.vector_norm(g_flat).item())
    if per_layer_clip and g_norm > 1.0:
        g_flat = g_flat * (1.0 / (g_norm + 1e-6))
    return g_flat, g_norm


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
        self.per_layer_clip: bool = True
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self.last_grad_norm: float | None = None
        self.last_update_rms: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def _init_block_buffers(self, *, block_size: int, allocate_m: bool, allocate_v: bool) -> None:
        self.block_size = int(block_size)
        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size
        if allocate_m:
            self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
            self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        if allocate_v:
            self.register_buffer("v_sqrt_q", torch.zeros(self.w_shape, dtype=torch.uint8))
            self.register_buffer("v_sqrt_scale", torch.zeros(self.n_blocks, dtype=torch.float32))

    def unpack_bf16(self) -> torch.Tensor:
        return type(self)._unpack_fn(self.packed_weights, self.w_shape)

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _EDLinearFn.apply(x, self.alpha, self)

    @torch.no_grad()
    def _commit_ed_direction_(self, d: torch.Tensor) -> None:
        w_old = self.unpack_bf16().to(dtype=torch.float32)
        e_old = self.residual.dequantize_fp32()
        u = w_old + e_old - self.current_lr * d
        w_new = type(self)._snap_fn(u)
        if self.record_step_stats:
            self.last_flip_rate = float((w_new != w_old).sum().item()) / w_new.numel()
            self.last_update_rms = float(torch.linalg.vector_norm(d).item()) / math.sqrt(d.numel())
        e_new = u - w_new
        self.packed_weights.copy_(type(self)._pack_fn(w_new))
        self.residual.quantize_write_(e_new, deterministic=self.deterministic_quant)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        if self.record_step_stats:
            self.last_grad_norm = float(torch.linalg.vector_norm(g).item())
        rms = g.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        self._commit_ed_direction_(g / rms)

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_ed_grad_(self._pending_grad)
            self._pending_grad = None


def _snap_ternary(u: torch.Tensor) -> torch.Tensor:
    return u.clamp(-1.0, 1.0).round()


def _snap_binary(u: torch.Tensor) -> torch.Tensor:
    return torch.where(u >= 0.0, 1.0, -1.0)


def _init_ternary_unit_w(shape: tuple[int, int], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=gen, dtype=torch.int8).to(dtype=torch.float32)


def _ternary_alpha_init(in_features: int, alpha_scale: float) -> float:
    return math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)


class _Adam8bitMomentsMixin:
    """Shared blockwise 8-bit Adam (m_q/m_scale, v_sqrt_q/v_sqrt_scale) direction computation."""

    w_shape: tuple[int, int]
    block_size: int
    n_blocks: int
    padded_numel: int
    beta1: float
    beta2: float
    eps: float
    v_quant: str
    per_layer_clip: bool
    last_grad_norm: float | None
    m_q: torch.Tensor
    m_scale: torch.Tensor
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def _adam8bit_step_direction(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update 8-bit (m, sqrt(v)) buffers and return (m_hat, v_hat_sqrt) flat fp32 tensors."""
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_flat, g_norm = _maybe_clip_layer_grad_flat(g, self.per_layer_clip)
        self.last_grad_norm = g_norm
        numel = g_flat.numel()

        m_old = _dequant_int8_blocks(
            self.m_q,
            self.m_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        v_sqrt_old = _dequant_v_sqrt_blocks(
            self.v_sqrt_q,
            self.v_sqrt_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            v_quant=self.v_quant,
        )
        v_old = v_sqrt_old * v_sqrt_old

        m_new = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
        v_new = self.beta2 * v_old + (1.0 - self.beta2) * (g_flat * g_flat)

        bc1 = 1.0 - (self.beta1**t)
        bc2 = 1.0 - (self.beta2**t)
        m_hat = m_new / bc1
        v_hat_sqrt = (v_new / bc2).clamp_min(0.0).sqrt()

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
        _quant_v_sqrt_blocks_(
            v_new.clamp_min(0.0).sqrt(),
            self.v_sqrt_q,
            self.v_sqrt_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            v_quant=self.v_quant,
        )
        return m_hat, v_hat_sqrt


class _RMS8bitMomentsMixin:
    """Shared blockwise 8-bit RMSprop (v_sqrt_q/v_sqrt_scale) direction computation."""

    w_shape: tuple[int, int]
    block_size: int
    n_blocks: int
    padded_numel: int
    beta2: float
    eps: float
    v_quant: str
    per_layer_clip: bool
    last_grad_norm: float | None
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def _rms8bit_step_direction(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update 8-bit sqrt(v) buffer and return (g_flat, v_hat_sqrt) flat fp32 tensors."""
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_flat, g_norm = _maybe_clip_layer_grad_flat(g, self.per_layer_clip)
        self.last_grad_norm = g_norm
        numel = g_flat.numel()

        v_sqrt_old = _dequant_v_sqrt_blocks(
            self.v_sqrt_q,
            self.v_sqrt_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            v_quant=self.v_quant,
        )
        v_old = v_sqrt_old * v_sqrt_old
        v_new = self.beta2 * v_old + (1.0 - self.beta2) * (g_flat * g_flat)
        v_hat_sqrt = (v_new / (1.0 - (self.beta2**t))).clamp_min(0.0).sqrt()

        _quant_v_sqrt_blocks_(
            v_new.clamp_min(0.0).sqrt(),
            self.v_sqrt_q,
            self.v_sqrt_scale,
            self.w_shape,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
            v_quant=self.v_quant,
        )
        return g_flat, v_hat_sqrt


class TernaryEDLinear(_EDLinearBase):
    """1.58-bit ternary linear layer: 5-trit/byte packed trits (0.20 B/p) + int8 SR residual (~1.21 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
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
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )


class ScalarEDLinear(_EDLinearBase):
    """1-bit binary linear layer: 1-bit packed signs (0.125 B/p) + int8 SR residual (~1.13 B/p)."""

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
    """1.58-bit ternary ECO: 5-trit/byte + single int8 blockwise momentum/error buffer (~1.23 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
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
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=1.0,
            allocate_residual=False,
        )
        self.beta = float(beta)
        self._init_block_buffers(block_size=block_size, allocate_m=True, allocate_v=False)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        if self.record_step_stats:
            self.last_grad_norm = float(torch.linalg.vector_norm(g).item())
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
        if self.record_step_stats:
            self.last_flip_rate = float((w_new != w_old).sum().item()) / w_new.numel()
            self.last_update_rms = float(torch.linalg.vector_norm(m_prime).item()) / math.sqrt(m_prime.numel())
        e_new = u.clamp(-1.5, 1.5) - w_new
        eff_lr = max(self.current_lr, 1e-4)
        # Scale clamp bound inversely with lr so |lr * m| can always exceed the 0.5 flip threshold.
        m_max = 2.0 / eff_lr
        m_new = (m_prime - ((1.0 - self.beta) / (eff_lr * self.beta)) * e_new).clamp(-m_max, m_max)
        self.packed_weights.copy_(pack_trits5(w_new.reshape(self.w_shape)))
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
    """1.58-bit ternary + int8 SR residual + blockwise int8 Lion momentum (~2.23 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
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
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self._init_block_buffers(block_size=block_size, allocate_m=True, allocate_v=False)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        g_flat = g.reshape(-1)
        if self.record_step_stats:
            self.last_grad_norm = float(torch.linalg.vector_norm(g_flat).item())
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
        self._commit_ed_direction_(d)


class TernaryMom8bitLinear(_EDLinearBase):
    """1.58-bit ternary + int8 SR residual + blockwise int8 1st-moment momentum (~2.23 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    m_q: torch.Tensor
    m_scale: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta1: float = 0.9,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )
        self.beta1 = float(beta1)
        self._init_block_buffers(block_size=block_size, allocate_m=True, allocate_v=False)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_flat, g_norm = _maybe_clip_layer_grad_flat(g, self.per_layer_clip)
        self.last_grad_norm = g_norm
        numel = g_flat.numel()
        m_old = _dequant_int8_blocks(
            self.m_q,
            self.m_scale,
            numel=numel,
            padded_numel=self.padded_numel,
            n_blocks=self.n_blocks,
            block_size=self.block_size,
        )
        m_new = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
        m_hat = m_new / (1.0 - (self.beta1**t))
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
        rms = m_hat.pow(2).mean().sqrt().clamp_min(1e-8)
        d = (m_hat / rms).reshape(self.w_shape)
        self._commit_ed_direction_(d)


class TernaryRMS8bitLinear(_RMS8bitMomentsMixin, _EDLinearBase):
    """1.58-bit ternary + int8 SR residual + blockwise uint8 sqrt(v) only (~2.23 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta2: float = 0.95,
        eps: float = 1e-8,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        v_quant: str = "linear",
        seed: int = 0,
    ):
        super().__init__()
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.v_quant = str(v_quant)
        self._init_block_buffers(block_size=block_size, allocate_m=False, allocate_v=True)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        g_flat, v_hat_sqrt = self._rms8bit_step_direction(g)
        d = (g_flat / (v_hat_sqrt + self.eps)).reshape(self.w_shape)
        self._commit_ed_direction_(d)


class ScalarRMS8bitLinear(_RMS8bitMomentsMixin, _EDLinearBase):
    """1-bit binary (8 signs/B) + int8 SR residual + blockwise uint8 sqrt(v) only (~2.15 B/p)."""

    _pack_fn = staticmethod(pack_bits)
    _unpack_fn = staticmethod(unpack_bits_bf16)
    _snap_fn = staticmethod(_snap_binary)
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta2: float = 0.95,
        eps: float = 1e-8,
        e_max: float = 2.0,
        alpha_scale: float = 1.0,
        v_quant: str = "linear",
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
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.v_quant = str(v_quant)
        self._init_block_buffers(block_size=block_size, allocate_m=False, allocate_v=True)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        g_flat, v_hat_sqrt = self._rms8bit_step_direction(g)
        d = (g_flat / (v_hat_sqrt + self.eps)).reshape(self.w_shape)
        self._commit_ed_direction_(d)


class TernaryAdam8bitLinear(_Adam8bitMomentsMixin, _EDLinearBase):
    """1.58-bit ternary (5 trits/B) + int8 SR residual + blockwise 8-bit Adam moments (~3.25 B/p)."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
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
        v_quant: str = "linear",
        seed: int = 0,
    ):
        super().__init__()
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.v_quant = str(v_quant)
        self._init_block_buffers(block_size=block_size, allocate_m=True, allocate_v=True)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        m_hat, v_hat_sqrt = self._adam8bit_step_direction(g)
        d = (m_hat / (v_hat_sqrt + self.eps)).reshape(self.w_shape)
        self._commit_ed_direction_(d)


class TernaryAdamFP32Linear(_EDLinearBase):
    """1.58-bit ternary + int8 SR residual + FP32 Adam moments (~9.21 B/p) for moment-quant isolation."""

    _pack_fn = staticmethod(pack_trits5)
    _unpack_fn = staticmethod(unpack_trits5_bf16)
    _snap_fn = staticmethod(_snap_ternary)
    m_fp32: torch.Tensor
    v_fp32: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        e_max: float = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self._init_ed_state(
            in_features=in_features,
            out_features=out_features,
            init_unit_w=_init_ternary_unit_w((out_features, in_features), seed),
            init_alpha=_ternary_alpha_init(in_features, alpha_scale),
            e_max=e_max,
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.register_buffer("m_fp32", torch.zeros(self.w_shape, dtype=torch.float32))
        self.register_buffer("v_fp32", torch.zeros(self.w_shape, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_flat, g_norm = _maybe_clip_layer_grad_flat(g, self.per_layer_clip)
        self.last_grad_norm = g_norm
        g_clipped = g_flat.reshape(self.w_shape)
        self.m_fp32.mul_(self.beta1).add_(g_clipped, alpha=1.0 - self.beta1)
        self.v_fp32.mul_(self.beta2).addcmul_(g_clipped, g_clipped, value=1.0 - self.beta2)
        m_hat = self.m_fp32 / (1.0 - (self.beta1**t))
        v_hat_sqrt = (self.v_fp32 / (1.0 - (self.beta2**t))).clamp_min(0.0).sqrt()
        d = m_hat / (v_hat_sqrt + self.eps)
        self._commit_ed_direction_(d)


class ScalarAdam8bitLinear(_Adam8bitMomentsMixin, _EDLinearBase):
    """1-bit binary (8 signs/B) + int8 SR residual + blockwise 8-bit Adam moments (~3.17 B/p)."""

    _pack_fn = staticmethod(pack_bits)
    _unpack_fn = staticmethod(unpack_bits_bf16)
    _snap_fn = staticmethod(_snap_binary)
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
        e_max: float = 2.0,
        alpha_scale: float = 1.0,
        v_quant: str = "linear",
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
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.v_quant = str(v_quant)
        self._init_block_buffers(block_size=block_size, allocate_m=True, allocate_v=True)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        m_hat, v_hat_sqrt = self._adam8bit_step_direction(g)
        d = (m_hat / (v_hat_sqrt + self.eps)).reshape(self.w_shape)
        self._commit_ed_direction_(d)


class _DenseFusedFn(torch.autograd.Function):
    """Shared autograd Function for dense/STE layerwise-backward updates."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, layer: nn.Module) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        w_bf16 = layer.forward_weight_bf16()
        y = F.linear(x_bf16, w_bf16, bias=None)
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        layer = ctx.layer
        layer._backward_calls += 1

        out_features, in_features = layer.w_shape
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)
        w_bf16 = layer.forward_weight_bf16()

        grad_x = None
        if ctx.needs_input_grad[0]:
            gx_bf16 = torch.matmul(g_out.reshape(-1, out_features), w_bf16).reshape(x.shape)
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        grad_w = torch.matmul(
            g_out.reshape(-1, out_features).t(),
            x_bf16.reshape(-1, in_features),
        ).to(dtype=torch.float32)
        del w_bf16

        if layer.fused_update:
            layer.apply_dense_grad_(grad_w)
        else:
            layer._pending_grad = grad_w
        return grad_x, None


class _DenseFusedBase(nn.Module):
    """Shared initialization and dense-update commit helper for BF16 latent fused layers."""

    weight_bf16: torch.Tensor
    v_sqrt_q: torch.Tensor
    v_sqrt_scale: torch.Tensor
    step_count: torch.Tensor

    def _init_dense_common(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int,
        beta2: float,
        eps: float,
        weight_decay: float,
        init_std: float | None,
        v_quant: str,
        seed: int,
        allocate_m: bool,
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.w_shape = (self.out_features, self.in_features)
        self.block_size = int(block_size)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.v_quant = str(v_quant)

        numel = self.out_features * self.in_features
        self.n_blocks = (numel + self.block_size - 1) // self.block_size
        self.padded_numel = self.n_blocks * self.block_size

        std = float(init_std) if init_std is not None else 0.02
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = torch.randn(self.w_shape, generator=gen, dtype=torch.float32) * std
        self.register_buffer("weight_bf16", w_init.to(dtype=torch.bfloat16))
        if allocate_m:
            self.register_buffer("m_q", torch.zeros(self.w_shape, dtype=torch.int8))
            self.register_buffer("m_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("v_sqrt_q", torch.zeros(self.w_shape, dtype=torch.uint8))
        self.register_buffer("v_sqrt_scale", torch.zeros(self.n_blocks, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

        self.current_lr: float = 1e-3
        self.fused_update: bool = True
        self.per_layer_clip: bool = True
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self.last_grad_norm: float | None = None
        self.last_update_rms: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward_weight_bf16(self) -> torch.Tensor:
        return self.weight_bf16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _DenseFusedFn.apply(x, self)

    def _commit_dense_direction_(self, numer: torch.Tensor, v_hat_sqrt: torch.Tensor) -> None:
        denom = v_hat_sqrt.add_(self.eps)
        if self.record_step_stats:
            self.last_update_rms = float(torch.linalg.vector_norm(numer / denom).item()) / math.sqrt(
                numer.numel()
            )
        track_ste_flips = self.record_step_stats and hasattr(self, "_quantize_ternary_ste")
        w_q_old = self._quantize_ternary_ste()[0] if track_ste_flips else None
        w_fp32 = self.weight_bf16.reshape(-1).to(dtype=torch.float32)
        if self.weight_decay > 0.0:
            w_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        w_fp32.addcdiv_(numer, denom, value=-self.current_lr)
        self.weight_bf16.copy_(
            bf16_stochastic_round(w_fp32, deterministic=self.deterministic_quant).reshape(self.w_shape)
        )
        if w_q_old is not None:
            w_q_new = self._quantize_ternary_ste()[0]
            self.last_flip_rate = float((w_q_new != w_q_old).sum().item()) / w_q_new.numel()

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_dense_grad_(self._pending_grad)
            self._pending_grad = None


class _BF16Adam8bitBase(_Adam8bitMomentsMixin, _DenseFusedBase):
    """Shared base for BF16 latent + blockwise 8-bit AdamW (plain BF16 or ternary AbsMean STE)."""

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
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        init_std: float | None = None,
        v_quant: str = "linear",
        seed: int = 0,
    ):
        super().__init__()
        self.beta1 = float(beta1)
        self._init_dense_common(
            in_features,
            out_features,
            block_size=block_size,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
            allocate_m=True,
        )

    @torch.no_grad()
    def apply_dense_grad_(self, g: torch.Tensor) -> None:
        m_hat, v_hat_sqrt = self._adam8bit_step_direction(g)
        self._commit_dense_direction_(m_hat, v_hat_sqrt)


class _BF16RMS8bitBase(_RMS8bitMomentsMixin, _DenseFusedBase):
    """Shared base for BF16 latent + blockwise 8-bit RMSprop (plain BF16 or ternary AbsMean STE)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 256,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        init_std: float | None = None,
        v_quant: str = "linear",
        seed: int = 0,
    ):
        super().__init__()
        self._init_dense_common(
            in_features,
            out_features,
            block_size=block_size,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
            allocate_m=False,
        )

    @torch.no_grad()
    def apply_dense_grad_(self, g: torch.Tensor) -> None:
        g_flat, v_hat_sqrt = self._rms8bit_step_direction(g)
        self._commit_dense_direction_(g_flat, v_hat_sqrt)


class _TernarySTEMixin:
    """BitNet b1.58 AbsMean ternary STE forward quantization."""

    weight_bf16: torch.Tensor

    def _quantize_ternary_ste(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_fp32 = self.weight_bf16.to(dtype=torch.float32)
        alpha = w_fp32.abs().mean(dim=1, keepdim=True).clamp_min(1e-5)
        w_q = (w_fp32 / alpha).clamp(-1.0, 1.0).round()
        return w_q, alpha

    def forward_weight_bf16(self) -> torch.Tensor:
        w_q, alpha = self._quantize_ternary_ste()
        return (w_q * alpha).to(dtype=torch.bfloat16)

    @torch.no_grad()
    def sparsity_counts(self) -> tuple[int, int]:
        w_q, _ = self._quantize_ternary_ste()
        return int((w_q == 0).sum().item()), int(w_q.numel())


class BF16Adam8bitLinear(_BF16Adam8bitBase):
    """BF16 stochastically-rounded weights + blockwise 8-bit AdamW moments (~4.03 B/p)."""


class BF16RMS8bitLinear(_BF16RMS8bitBase):
    """BF16 stochastically-rounded weights + blockwise 8-bit RMSprop sqrt(v) only (~3.02 B/p)."""


class TernarySTEAdam8bitLinear(_TernarySTEMixin, _BF16Adam8bitBase):
    """BitNet b1.58 AbsMean ternary STE with BF16 latents + blockwise 8-bit AdamW (~4.03 B/p)."""


class TernarySTERMS8bitLinear(_TernarySTEMixin, _BF16RMS8bitBase):
    """BitNet b1.58 AbsMean ternary STE with BF16 latents + blockwise 8-bit RMSprop (~3.02 B/p)."""


class BF16AdamWFusedLinear(nn.Module):
    """FP32 master weight + FP32 AdamW moments updated in-place during backward (12.00 B/p)."""

    weight_fp32: torch.Tensor
    m_fp32: torch.Tensor
    v_fp32: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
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
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        std = float(init_std) if init_std is not None else 0.02
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = torch.randn(self.w_shape, generator=gen, dtype=torch.float32) * std
        self.register_buffer("weight_fp32", w_init)
        self.register_buffer("m_fp32", torch.zeros(self.w_shape, dtype=torch.float32))
        self.register_buffer("v_fp32", torch.zeros(self.w_shape, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

        self.current_lr: float = 1e-3
        self.fused_update: bool = True
        self.per_layer_clip: bool = True
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self.last_grad_norm: float | None = None
        self.last_update_rms: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward_weight_bf16(self) -> torch.Tensor:
        return self.weight_fp32.to(dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _DenseFusedFn.apply(x, self)

    @torch.no_grad()
    def apply_dense_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_flat, g_norm = _maybe_clip_layer_grad_flat(g, self.per_layer_clip)
        self.last_grad_norm = g_norm
        g_clipped = g_flat.reshape(self.w_shape)
        self.m_fp32.mul_(self.beta1).add_(g_clipped, alpha=1.0 - self.beta1)
        self.v_fp32.mul_(self.beta2).addcmul_(g_clipped, g_clipped, value=1.0 - self.beta2)
        m_hat = self.m_fp32 / (1.0 - (self.beta1**t))
        v_hat_sqrt = (self.v_fp32 / (1.0 - (self.beta2**t))).clamp_min(0.0).sqrt()
        denom = v_hat_sqrt.add_(self.eps)
        if self.record_step_stats:
            self.last_update_rms = float(torch.linalg.vector_norm(m_hat / denom).item()) / math.sqrt(
                m_hat.numel()
            )
        if self.weight_decay > 0.0:
            self.weight_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        self.weight_fp32.addcdiv_(m_hat, denom, value=-self.current_lr)

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_dense_grad_(self._pending_grad)
            self._pending_grad = None


FusedLinear = (
    TernaryEDLinear
    | ScalarEDLinear
    | TernaryECOLinear
    | TernaryLionEDLinear
    | TernaryMom8bitLinear
    | TernaryRMS8bitLinear
    | ScalarRMS8bitLinear
    | TernaryAdam8bitLinear
    | TernaryAdamFP32Linear
    | ScalarAdam8bitLinear
    | BF16Adam8bitLinear
    | BF16RMS8bitLinear
    | TernarySTEAdam8bitLinear
    | TernarySTERMS8bitLinear
    | BF16AdamWFusedLinear
)
