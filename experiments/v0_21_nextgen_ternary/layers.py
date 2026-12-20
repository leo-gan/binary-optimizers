"""Unified 1-byte ternary layers, Adafactor, Muon-ED, and Track 3 stabilizers for v0.21."""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRIT5_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_SPARSE24_ENCODE_CACHE: dict[torch.device, torch.Tensor] = {}
_SPARSE24_DECODE_CACHE: dict[torch.device, torch.Tensor] = {}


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


def _get_sparse24_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (81,) encode int32 LUT and (33, 4) decode bfloat16 LUT for 2:4 ternary tuples."""
    enc = _SPARSE24_ENCODE_CACHE.get(device)
    dec = _SPARSE24_DECODE_CACHE.get(device)
    if enc is None or dec is None:
        enc_list = [-1] * 81
        dec_rows: list[list[float]] = []
        state = 0
        for t3 in (-1, 0, 1):
            for t2 in (-1, 0, 1):
                for t1 in (-1, 0, 1):
                    for t0 in (-1, 0, 1):
                        if (t0 != 0) + (t1 != 0) + (t2 != 0) + (t3 != 0) <= 2:
                            idx = (t0 + 1) + 3 * (t1 + 1) + 9 * (t2 + 1) + 27 * (t3 + 1)
                            enc_list[idx] = state
                            dec_rows.append([float(t0), float(t1), float(t2), float(t3)])
                            state += 1
        assert state == 33
        enc = torch.tensor(enc_list, device=device, dtype=torch.int32)
        dec = torch.tensor(dec_rows, device=device, dtype=torch.bfloat16)
        _SPARSE24_ENCODE_CACHE[device] = enc
        _SPARSE24_DECODE_CACHE[device] = dec
    return enc, dec


def pack_sparse24_ternary(w_trit: torch.Tensor) -> torch.Tensor:
    """Pack 2:4 ternary {-1, 0, +1} tensor into uint16 (3 4-tuples per uint16 = 1.333 bpw)."""
    if w_trit.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim must be divisible by 4, got {w_trit.shape}")
    groups = w_trit.reshape(-1, 4).clamp(-1.0, 1.0).round().to(dtype=torch.int32)
    if bool(((groups != 0).sum(dim=1) > 2).any().item()):
        raise ValueError("Input tensor violates 2:4 sparsity (found >2 non-zeros in a 4-tuple)")
    enc, _ = _get_sparse24_luts(groups.device)
    u = groups + 1
    base3 = u[:, 0] + 3 * u[:, 1] + 9 * u[:, 2] + 27 * u[:, 3]
    states = enc[base3]
    pad = (3 - (states.numel() % 3)) % 3
    if pad:
        zero_state = int(enc[1 + 3 + 9 + 27].item())
        states = F.pad(states, (0, pad), value=zero_state)
    triples = states.reshape(-1, 3)
    return (triples[:, 0] + 33 * triples[:, 1] + 1089 * triples[:, 2]).to(dtype=torch.uint16)


def unpack_sparse24_ternary_bf16(packed_u16: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack 1.333 bpw uint16 2:4 ternary array back to bfloat16 {-1.0, 0.0, +1.0}."""
    if shape[-1] % 4 != 0:
        raise ValueError(f"Last dim must be divisible by 4, got {shape}")
    numel = math.prod(shape)
    _, dec = _get_sparse24_luts(packed_u16.device)
    v = packed_u16.reshape(-1).to(dtype=torch.int32)
    s0 = v % 33
    s1 = (v // 33) % 33
    s2 = v // 1089
    states = torch.stack((s0, s1, s2), dim=1).reshape(-1)
    return dec[states.long()].reshape(-1)[:numel].reshape(shape)


def project_sparse24_int8(z_q: torch.Tensor, tau: int) -> torch.Tensor:
    """Project (M, N) int8 z_q onto top-2-of-4 ternary {-1, 0, +1} int8 along N."""
    out_f, in_f = z_q.shape
    if in_f % 4 != 0:
        raise ValueError(f"in_features must be divisible by 4, got {in_f}")
    z_g = z_q.reshape(out_f, in_f // 4, 4)
    w_cand = (z_g > tau).to(dtype=torch.int8) - (z_g < -tau).to(dtype=torch.int8)
    abs_g = z_g.to(dtype=torch.int16).abs()
    _, top2_idx = torch.topk(abs_g, k=2, dim=-1, largest=True, sorted=True)
    keep = torch.zeros_like(w_cand, dtype=torch.bool)
    keep.scatter_(-1, top2_idx, True)
    return torch.where(keep, w_cand, torch.zeros_like(w_cand)).reshape(out_f, in_f)


def _clip_layer_grad_flat(g: torch.Tensor) -> torch.Tensor:
    g_flat = g.reshape(-1)
    g_norm = g_flat.norm()
    if float(g_norm.item()) > 1.0:
        g_flat = g_flat * (1.0 / (g_norm + 1e-6))
    return g_flat


def _init_ternary_unit_w(shape: tuple[int, int], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=gen, dtype=torch.int8).to(dtype=torch.float32)


def _ternary_alpha_init(in_features: int, alpha_scale: float) -> float:
    return math.sqrt(3.0 / in_features) * 0.8 * float(alpha_scale)


def newton_schulz_ortho(g: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization in BF16, rescaled for unit elementwise RMS."""
    m, n = g.shape
    g_fp32 = g.to(dtype=torch.float32)
    norm = g_fp32.norm().clamp_min(1e-7)
    x = (g_fp32 / norm).to(dtype=torch.bfloat16)

    transposed = m > n
    if transposed:
        x = x.t()

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.t()

    return x.to(dtype=torch.float32) * math.sqrt(max(m, n))


class _UnifiedEDLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, alpha: torch.Tensor, layer: _UnifiedInt8TernaryBase
    ) -> torch.Tensor:
        w_bf16 = layer.unpack_bf16()
        alpha_bf16 = alpha.abs().to(dtype=torch.bfloat16)
        ctx.save_for_backward(x, alpha)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        y = F.linear(x_bf16, w_bf16, bias=None)
        y = y * alpha_bf16.view(*([1] * (y.ndim - 1)), -1)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return y
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, alpha = ctx.saved_tensors
        layer: _UnifiedInt8TernaryBase = ctx.layer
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
            del g_scaled
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        if (
            layer.use_triton
            and isinstance(layer, UnifiedInt8AdafactorLinear)
            and x.is_cuda
            and layer.fused_update
        ):
            grad_w_bf16 = torch.matmul(
                g_out.reshape(-1, out_features).t(),
                x_bf16.reshape(-1, in_features),
            )
            grad_alpha = None
            is_sparse24 = isinstance(layer, Sparse24TernaryEDLinear)
            if is_sparse24 and ctx.needs_input_grad[1]:
                alpha_sign = torch.where(alpha >= 0.0, 1.0, -1.0).to(dtype=torch.float32)
                ga = (grad_w_bf16.to(dtype=torch.float32) * w_bf16.to(dtype=torch.float32)).sum(
                    dim=1, keepdim=True
                ) * alpha_sign
                grad_alpha = ga.to(dtype=alpha.dtype)
            del w_bf16
            triton_ga = layer.apply_triton_bf16_grad_(
                grad_w_bf16,
                alpha,
                needs_alpha_grad=bool(ctx.needs_input_grad[1] and not is_sparse24),
            )
            if not is_sparse24:
                grad_alpha = triton_ga
            del grad_w_bf16
            return grad_x, grad_alpha, None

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


class _UnifiedInt8TernaryBase(nn.Module):
    """Unified 1-byte (W_t + E_t) ternary layer with Track 3 stabilizers."""

    z_q: torch.Tensor
    alpha: nn.Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        z_max: float = 1.5,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.w_shape = (self.out_features, self.in_features)
        self.z_max = float(z_max)
        self.delta_z = self.z_max / 127.0
        self.tau = int(math.floor(0.5 / self.delta_z))

        init_unit_w = _init_ternary_unit_w(self.w_shape, seed)
        init_alpha = _ternary_alpha_init(self.in_features, alpha_scale)
        self.alpha = nn.Parameter(
            torch.full((self.out_features, 1), float(init_alpha), dtype=torch.float32)
        )
        z_init = (init_unit_w / self.delta_z).round().clamp(-127.0, 127.0).to(dtype=torch.int8)
        self.register_buffer("z_q", z_init)

        self.current_lr: float = 0.03
        self.fused_update: bool = True
        self.use_triton: bool = False
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

        # Track 3 stabilizers (disabled by default)
        self.hysteresis_delta: float = 0.0
        self.sign_gate_gamma: float = 1.0
        self.sign_gate_eps: float = 0.05
        self.autoflip_enabled: bool = False
        self.autoflip_target: float = 1e-3
        self.autoflip_kappa: float = 0.05
        self.autoflip_eps: float = 1e-6
        self.autoflip_lr_min: float = 1e-4
        self.autoflip_lr_max: float = 0.5

    def unpack_int8(self) -> torch.Tensor:
        return (self.z_q > self.tau).to(dtype=torch.int8) - (self.z_q < -self.tau).to(
            dtype=torch.int8
        )

    def unpack_bf16(self) -> torch.Tensor:
        if self.use_triton and self.z_q.is_cuda:
            from experiments.v0_21_nextgen_ternary.triton_kernels import unpack_zq_to_bf16_triton

            return unpack_zq_to_bf16_triton(self.z_q, self.tau)
        return self.unpack_int8().to(dtype=torch.bfloat16)

    def _update_autoflip_lr(self, flip_rate: float) -> None:
        ratio = (self.autoflip_target + self.autoflip_eps) / (flip_rate + self.autoflip_eps)
        delta_log = max(-0.5, min(0.5, math.log(ratio)))
        log_lr = math.log(max(self.current_lr, 1e-12)) + self.autoflip_kappa * delta_log
        log_lr = max(
            math.log(self.autoflip_lr_min), min(math.log(self.autoflip_lr_max), log_lr)
        )
        self.current_lr = math.exp(log_lr)

    def export_packed_trits5(self) -> torch.Tensor:
        return pack_trits5(self.unpack_bf16())

    def saturation_fraction(self) -> float:
        return float((self.z_q.abs() == 127).to(dtype=torch.float32).mean().item())

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _UnifiedEDLinearFn.apply(x, self.alpha, self)

    @torch.no_grad()
    def _commit_unified_direction_(self, d: torch.Tensor) -> None:
        z_old = self.z_q.to(dtype=torch.float32) * self.delta_z
        need_w_old = (
            self.record_step_stats
            or self.autoflip_enabled
            or self.hysteresis_delta > 0.0
            or self.sign_gate_gamma < 1.0
        )
        w_old_i8 = self.unpack_int8() if need_w_old else None

        step = -self.current_lr * d
        if self.sign_gate_gamma < 1.0:
            assert w_old_i8 is not None
            e_old = z_old - w_old_i8.to(dtype=torch.float32)
            opposing = (e_old * step < 0.0) & (e_old.abs() >= self.sign_gate_eps)
            step = torch.where(opposing, step * self.sign_gate_gamma, step)

        u = z_old + step
        scaled = (u / self.delta_z).clamp(-127.0, 127.0)
        if self.deterministic_quant:
            q_float = scaled.round()
        else:
            lo = torch.floor(scaled)
            prob = scaled - lo
            q_float = lo + (torch.rand_like(prob) < prob).to(dtype=torch.float32)
        z_q_new = q_float.clamp(-127.0, 127.0).to(dtype=torch.int8)

        if self.hysteresis_delta > 0.0:
            assert w_old_i8 is not None
            w_cand = (z_q_new > self.tau).to(dtype=torch.int8) - (z_q_new < -self.tau).to(
                dtype=torch.int8
            )
            block_mask = (w_cand != w_old_i8) & (
                (u - w_old_i8.to(dtype=torch.float32)).abs() <= (0.5 + self.hysteresis_delta)
            )
            if bool(block_mask.any().item()):
                lo_bin = torch.where(
                    w_old_i8 == 1,
                    self.tau + 1,
                    torch.where(w_old_i8 == 0, -self.tau, -127),
                ).to(dtype=torch.int8)
                hi_bin = torch.where(
                    w_old_i8 == -1,
                    -(self.tau + 1),
                    torch.where(w_old_i8 == 0, self.tau, 127),
                ).to(dtype=torch.int8)
                z_q_clamped = z_q_new.clamp(min=lo_bin, max=hi_bin)
                z_q_new = torch.where(block_mask, z_q_clamped, z_q_new)

        if self.record_step_stats or self.autoflip_enabled:
            assert w_old_i8 is not None
            w_new_i8 = (z_q_new > self.tau).to(dtype=torch.int8) - (z_q_new < -self.tau).to(
                dtype=torch.int8
            )
            flip_rate = float((w_new_i8 != w_old_i8).to(dtype=torch.float32).mean().item())
            self.last_flip_rate = flip_rate
            if self.autoflip_enabled:
                self._update_autoflip_lr(flip_rate)

        self.z_q.copy_(z_q_new)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        raise NotImplementedError

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_ed_grad_(self._pending_grad)
            self._pending_grad = None


class UnifiedInt8AdafactorLinear(_UnifiedInt8TernaryBase):
    """Unified int8 (W_t + E_t) + Adafactor row/col factored second moment (~1.01 B/p)."""

    r_fp32: torch.Tensor
    c_fp32: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        z_max: float = 1.5,
        beta2: float = 0.95,
        eps1: float = 1e-30,
        eps2: float = 1e-8,
        d_clip: float | None = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(
            in_features, out_features, z_max=z_max, alpha_scale=alpha_scale, seed=seed
        )
        self.beta2 = float(beta2)
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.d_clip = float(d_clip) if d_clip is not None else None
        self.register_buffer("r_fp32", torch.zeros(self.out_features, dtype=torch.float32))
        self.register_buffer("c_fp32", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_clipped = _clip_layer_grad_flat(g).reshape(self.w_shape)
        g_sq = g_clipped * g_clipped + self.eps1

        self.r_fp32.mul_(self.beta2).add_(g_sq.mean(dim=1), alpha=1.0 - self.beta2)
        self.c_fp32.mul_(self.beta2).add_(g_sq.mean(dim=0), alpha=1.0 - self.beta2)

        bc2 = 1.0 - (self.beta2**t)
        r_mean = self.r_fp32.mean().clamp_min(1e-30)
        v_hat = (self.r_fp32.unsqueeze(1) * self.c_fp32.unsqueeze(0)) / (r_mean * bc2)
        d = g_clipped / (v_hat.clamp_min(0.0).sqrt() + self.eps2)
        if self.d_clip is not None:
            rms = d.pow(2).mean().sqrt()
            if float(rms.item()) > self.d_clip:
                d = d * (self.d_clip / rms)
        self._commit_unified_direction_(d)

    @torch.no_grad()
    def apply_triton_bf16_grad_(
        self,
        grad_w_bf16: torch.Tensor,
        alpha: torch.Tensor,
        *,
        needs_alpha_grad: bool,
    ) -> torch.Tensor | None:
        from experiments.v0_21_nextgen_ternary.triton_kernels import adafactor_unified_step_triton

        record_flips = bool(self.record_step_stats or self.autoflip_enabled)
        rng_seed = random.getrandbits(31)
        grad_alpha, flip_rate = adafactor_unified_step_triton(
            z_q=self.z_q,
            grad_w_bf16=grad_w_bf16,
            alpha=alpha,
            r_fp32=self.r_fp32,
            c_fp32=self.c_fp32,
            step_count=self.step_count,
            beta2=self.beta2,
            eps1=self.eps1,
            eps2=self.eps2,
            d_clip=self.d_clip,
            lr=self.current_lr,
            delta_z=self.delta_z,
            tau=self.tau,
            sign_gate_gamma=self.sign_gate_gamma,
            sign_gate_eps=self.sign_gate_eps,
            hysteresis_delta=self.hysteresis_delta,
            deterministic=self.deterministic_quant,
            needs_alpha_grad=needs_alpha_grad,
            record_flips=record_flips,
            rng_seed=rng_seed,
        )
        if record_flips and flip_rate is not None:
            self.last_flip_rate = flip_rate
            if self.autoflip_enabled:
                self._update_autoflip_lr(flip_rate)
        return grad_alpha


class TernaryOrthoEDLinear(_UnifiedInt8TernaryBase):
    """Unified int8 (W_t + E_t) + Newton-Schulz orthogonalized gradient (1.00 B/p, 0 moments)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        z_max: float = 1.5,
        ns_steps: int = 5,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(
            in_features, out_features, z_max=z_max, alpha_scale=alpha_scale, seed=seed
        )
        self.ns_steps = int(ns_steps)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        d = newton_schulz_ortho(g, ns_steps=self.ns_steps)
        self._commit_unified_direction_(d)


class TernaryResOrthoEDLinear(_UnifiedInt8TernaryBase):
    """Unified int8 (W_t + E_t) + residual-blended Newton-Schulz ED (1.00 B/p, 0 moments)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        z_max: float = 1.5,
        ns_steps: int = 5,
        res_blend: float = 0.2,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(
            in_features, out_features, z_max=z_max, alpha_scale=alpha_scale, seed=seed
        )
        self.ns_steps = int(ns_steps)
        self.res_blend = float(res_blend)

    @torch.no_grad()
    def apply_ed_grad_(self, g: torch.Tensor) -> None:
        e_old = self.z_q.to(dtype=torch.float32) * self.delta_z - self.unpack_int8().to(
            dtype=torch.float32
        )
        e_norm = e_old.norm()
        if float(e_norm.item()) > 0.0 and self.res_blend != 0.0:
            g_fp32 = g.to(dtype=torch.float32)
            g_norm = g_fp32.norm().clamp_min(1e-7)
            g_blend = (g_fp32 / g_norm) - self.res_blend * (e_old / e_norm.clamp_min(1e-7))
        else:
            g_blend = g
        d = newton_schulz_ortho(g_blend, ns_steps=self.ns_steps)
        self._commit_unified_direction_(d)


class Sparse24TernaryEDLinear(UnifiedInt8AdafactorLinear):
    """2:4 structured-sparse ternary layer with 1.333 bpw export & dynamic 2:4 error diffusion."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        z_max: float = 1.5,
        beta2: float = 0.95,
        eps1: float = 1e-30,
        eps2: float = 1e-8,
        d_clip: float | None = 1.0,
        alpha_scale: float = 1.0,
        seed: int = 0,
    ):
        if int(in_features) % 4 != 0:
            raise ValueError(f"Sparse24TernaryEDLinear requires in_features % 4 == 0, got {in_features}")
        super().__init__(
            in_features,
            out_features,
            z_max=z_max,
            beta2=beta2,
            eps1=eps1,
            eps2=eps2,
            d_clip=d_clip,
            alpha_scale=alpha_scale,
            seed=seed,
        )

    def unpack_int8(self) -> torch.Tensor:
        return project_sparse24_int8(self.z_q, self.tau)

    def unpack_bf16(self) -> torch.Tensor:
        if self.use_triton and self.z_q.is_cuda:
            from experiments.v0_21_nextgen_ternary.triton_kernels import (
                unpack_zq_sparse24_to_bf16_triton,
            )

            return unpack_zq_sparse24_to_bf16_triton(self.z_q, self.tau)
        return self.unpack_int8().to(dtype=torch.bfloat16)

    def export_packed_sparse24(self) -> torch.Tensor:
        return pack_sparse24_ternary(self.unpack_bf16())

    @torch.no_grad()
    def export_semi_structured_bf16(self) -> torch.Tensor:
        w_eff = (self.unpack_bf16() * self.alpha.abs().to(dtype=torch.bfloat16)).contiguous()
        return torch.sparse.to_sparse_semi_structured(w_eff)


def stochastic_round_bf16(x_fp32: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic rounding from float32 to bfloat16."""
    bits = x_fp32.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rand_u16 = torch.randint(0, 65536, x_fp32.shape, device=x_fp32.device, dtype=torch.int64)
    rounded = ((bits + rand_u16) & 0xFFFF0000).to(torch.int32).view(torch.float32)
    return rounded.to(dtype=torch.bfloat16)


class _BF16AdafactorLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, layer: BF16AdafactorLinear) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        w_bf16 = layer._weight_as_bf16()
        y = F.linear(x_bf16, w_bf16, bias=None)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return y
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        layer: BF16AdafactorLinear = ctx.layer
        layer._backward_calls += 1

        out_features, in_features = layer.w_shape
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)

        grad_x = None
        if ctx.needs_input_grad[0]:
            w_bf16 = layer._weight_as_bf16()
            gx_bf16 = torch.matmul(g_out.reshape(-1, out_features), w_bf16).reshape(x.shape)
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        grad_w_fp32 = torch.matmul(
            g_out.reshape(-1, out_features).t(),
            x_bf16.reshape(-1, in_features),
        ).to(dtype=torch.float32)
        if layer.fused_update:
            layer.apply_bf16_grad_(grad_w_fp32)
        else:
            layer._pending_grad = grad_w_fp32
        return grad_x, None


class BF16AdafactorLinear(nn.Module):
    """Dense BF16 linear layer with FP32 Adafactor factors and unbiased SR to BF16 (~2.01 B/p)."""

    w_bf16: torch.Tensor
    r_fp32: torch.Tensor
    c_fp32: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        init_std: float = 0.02,
        beta2: float = 0.95,
        eps1: float = 1e-30,
        eps2: float = 1e-8,
        d_clip: float | None = 1.0,
        weight_decay: float = 0.01,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.w_shape = (self.out_features, self.in_features)
        self.beta2 = float(beta2)
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.d_clip = float(d_clip) if d_clip is not None else None
        self.weight_decay = float(weight_decay)

        self.w_fp32_or_init_dtype = torch.bfloat16
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = (torch.randn(self.w_shape, generator=gen) * float(init_std)).to(dtype=torch.bfloat16)
        self.register_buffer("w_bf16", w_init)
        self.register_buffer("r_fp32", torch.zeros(self.out_features, dtype=torch.float32))
        self.register_buffer("c_fp32", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

        self.current_lr: float = 4e-4
        self.fused_update: bool = True
        self.use_triton: bool = False
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def saturation_fraction(self) -> float:
        return 0.0

    def _weight_as_bf16(self) -> torch.Tensor:
        return self.w_bf16

    def _weight_as_fp32(self) -> torch.Tensor:
        return self.w_bf16.to(dtype=torch.float32)

    def _store_updated_weight(self, w_fp32: torch.Tensor) -> None:
        if self.deterministic_quant:
            self.w_bf16.copy_(w_fp32.to(dtype=torch.bfloat16))
        else:
            self.w_bf16.copy_(stochastic_round_bf16(w_fp32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BF16AdafactorLinearFn.apply(x, self)

    @torch.no_grad()
    def apply_bf16_grad_(self, g: torch.Tensor) -> None:
        self.step_count.add_(1)
        t = int(self.step_count.item())
        g_clipped = _clip_layer_grad_flat(g).reshape(self.w_shape)
        g_sq = g_clipped * g_clipped + self.eps1

        self.r_fp32.mul_(self.beta2).add_(g_sq.mean(dim=1), alpha=1.0 - self.beta2)
        self.c_fp32.mul_(self.beta2).add_(g_sq.mean(dim=0), alpha=1.0 - self.beta2)

        bc2 = 1.0 - (self.beta2**t)
        r_mean = self.r_fp32.mean().clamp_min(1e-30)
        v_hat = (self.r_fp32.unsqueeze(1) * self.c_fp32.unsqueeze(0)) / (r_mean * bc2)
        d = g_clipped / (v_hat.clamp_min(0.0).sqrt() + self.eps2)
        if self.d_clip is not None:
            rms = d.pow(2).mean().sqrt()
            if float(rms.item()) > self.d_clip:
                d = d * (self.d_clip / rms)

        w_fp32 = self._weight_as_fp32().clone()
        if self.weight_decay > 0.0:
            w_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        w_fp32.add_(d, alpha=-self.current_lr)
        self._store_updated_weight(w_fp32)

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_bf16_grad_(self._pending_grad)
            self._pending_grad = None


class FP32AdafactorLinear(BF16AdafactorLinear):
    """Dense FP32-master linear layer with FP32 Adafactor factors (~4.01 B/p; BF16 matmuls)."""

    w_fp32: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        init_std: float = 0.02,
        beta2: float = 0.95,
        eps1: float = 1e-30,
        eps2: float = 1e-8,
        d_clip: float | None = 1.0,
        weight_decay: float = 0.01,
        seed: int = 0,
    ):
        super().__init__(
            in_features,
            out_features,
            init_std=init_std,
            beta2=beta2,
            eps1=eps1,
            eps2=eps2,
            d_clip=d_clip,
            weight_decay=weight_decay,
            seed=seed,
        )
        del self._buffers["w_bf16"]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = (torch.randn(self.w_shape, generator=gen) * float(init_std)).to(
            dtype=torch.float32
        )
        self.register_buffer("w_fp32", w_init)

    def _weight_as_bf16(self) -> torch.Tensor:
        return self.w_fp32.to(dtype=torch.bfloat16)

    def _weight_as_fp32(self) -> torch.Tensor:
        return self.w_fp32

    def _store_updated_weight(self, w_fp32: torch.Tensor) -> None:
        self.w_fp32.copy_(w_fp32)


class Int8FixedPointAdafactorLinear(UnifiedInt8AdafactorLinear):
    """Int8 fixed-point weight (w = z_q * delta_z, no ternarization) + Adafactor + SR (~1.03 B/p)."""

    @property
    def use_triton(self) -> bool:
        return False

    @use_triton.setter
    def use_triton(self, value: bool) -> None:
        pass

    def unpack_bf16(self) -> torch.Tensor:
        return (self.z_q.to(dtype=torch.float32) * self.delta_z).to(dtype=torch.bfloat16)


FusedLinear = (
    BF16AdafactorLinear,
    UnifiedInt8AdafactorLinear,
    Sparse24TernaryEDLinear,
    TernaryOrthoEDLinear,
    TernaryResOrthoEDLinear,
)
