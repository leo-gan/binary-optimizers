"""Layers for v0.22 Iso-VRAM scaling study."""

from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.v0_21_nextgen_ternary.layers import (
    FusedLinear,
    UnifiedInt8AdafactorLinear,
    _clip_layer_grad_flat,
)
from experiments.v0_22_iso_vram.optim_8bit import BlockwiseAdamW8bit

__all__ = [
    "FusedLinear",
    "UnifiedInt8AdafactorLinear",
    "BF16AdafactorTritonLinear",
    "TernarySTEAdamWLinear",
    "TiedBF16AdafactorEmbedding",
    "BlockwiseAdamW8bit",
    "stochastic_round_bf16_i32",
]


def stochastic_round_bf16_i32(x_fp32: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic rounding from FP32 to BF16 using int32 temporaries (no int64)."""
    bits = x_fp32.contiguous().view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_fp32.shape, device=x_fp32.device, dtype=torch.int32)
    is_finite = torch.bitwise_and(bits, 0x7F800000) != 0x7F800000
    rounded_bits = torch.where(is_finite, torch.bitwise_and(bits + rand_u16, -65536), bits)
    return rounded_bits.view(torch.float32).to(dtype=torch.bfloat16)


class _BF16AdafactorTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, layer: BF16AdafactorTritonLinear) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.layer = layer
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        y = F.linear(x_bf16, layer.w_bf16, bias=None)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return y
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        layer: BF16AdafactorTritonLinear = ctx.layer
        layer._backward_calls += 1

        out_features, in_features = layer.w_shape
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)

        grad_x = None
        if ctx.needs_input_grad[0]:
            gx_bf16 = torch.matmul(g_out.reshape(-1, out_features), layer.w_bf16).reshape(x.shape)
            grad_x = gx_bf16 if x.dtype == torch.bfloat16 else gx_bf16.to(dtype=x.dtype)

        if layer.use_triton and x.is_cuda and layer.fused_update:
            from experiments.v0_22_iso_vram.triton_bf16_adafactor import (
                apply_bf16_adafactor_triton_,
            )

            grad_w_bf16 = torch.matmul(
                g_out.reshape(-1, out_features).t(),
                x_bf16.reshape(-1, in_features),
            )
            seed = random.getrandbits(31)
            apply_bf16_adafactor_triton_(
                layer.w_bf16,
                grad_w_bf16,
                layer.r_fp32,
                layer.c_fp32,
                layer.step_count,
                lr=layer.current_lr,
                beta2=layer.beta2,
                eps1=layer.eps1,
                eps2=layer.eps2,
                d_clip=layer.d_clip,
                weight_decay=layer.weight_decay,
                deterministic=layer.deterministic_quant,
                rng_seed=seed,
            )
            del grad_w_bf16
            return grad_x, None

        grad_w_fp32 = torch.matmul(
            g_out.reshape(-1, out_features).t(),
            x_bf16.reshape(-1, in_features),
        ).to(dtype=torch.float32)
        if layer.fused_update:
            layer.apply_bf16_grad_(grad_w_fp32)
        else:
            layer._pending_grad = grad_w_fp32
        return grad_x, None


class BF16AdafactorTritonLinear(nn.Module):
    """Dense BF16 linear layer with FP32 Adafactor factors and tiled Triton SR/RNE (~2.01 B/p)."""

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
        use_triton: bool = True,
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

        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = (torch.randn(self.w_shape, generator=gen) * float(init_std)).to(
            dtype=torch.bfloat16
        )
        self.register_buffer("w_bf16", w_init)
        self.register_buffer("r_fp32", torch.zeros(self.out_features, dtype=torch.float32))
        self.register_buffer("c_fp32", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))

        self.current_lr: float = 4e-4
        self.fused_update: bool = True
        self.use_triton: bool = bool(use_triton)
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self._pending_grad: torch.Tensor | None = None
        self._backward_calls: int = 0

    def num_connections(self) -> int:
        return self.out_features * self.in_features

    def saturation_fraction(self) -> float:
        return 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BF16AdafactorTritonFn.apply(x, self)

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

        w_fp32 = self.w_bf16.to(dtype=torch.float32)
        if self.weight_decay > 0.0:
            w_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        w_fp32.add_(d, alpha=-self.current_lr)
        if self.deterministic_quant:
            self.w_bf16.copy_(w_fp32.to(dtype=torch.bfloat16))
        else:
            self.w_bf16.copy_(stochastic_round_bf16_i32(w_fp32))

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_grad is not None:
            self.apply_bf16_grad_(self._pending_grad)
            self._pending_grad = None


class TernarySTEAdamWLinear(nn.Module):
    """BitNet b1.58 AbsMean ternary STE linear layer with FP32 master weights (12 B/p + 4 B/p .grad)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        init_std: float = 0.02,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = torch.randn((self.out_features, self.in_features), generator=gen, dtype=torch.float32) * float(
            init_std
        )
        self.weight = nn.Parameter(w_init)

    def _quantize_ternary(self) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.weight.abs().mean(dim=1, keepdim=True).clamp_min(1e-5)
        w_q = (self.weight / alpha).clamp(-1.0, 1.0).round()
        return w_q, alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, alpha = self._quantize_ternary()
        w_ste = self.weight + (w_q * alpha - self.weight).detach()
        w_cast = w_ste if w_ste.dtype == x.dtype else w_ste.to(dtype=x.dtype)
        return F.linear(x, w_cast, bias=None)

    @torch.no_grad()
    def sparsity_counts(self) -> tuple[int, int]:
        w_q, _ = self._quantize_ternary()
        return int((w_q == 0).sum().item()), int(w_q.numel())


class _TiedEmbLookupFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, idx: torch.Tensor, layer: TiedBF16AdafactorEmbedding, _anchor: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.layer = layer
        return F.embedding(idx, layer.w_bf16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        layer: TiedBF16AdafactorEmbedding = ctx.layer
        g_flat = grad_out.reshape(-1, layer.d_model).to(dtype=torch.bfloat16)
        idx_flat = idx.reshape(-1)

        if layer._pending_emb_grad is None:
            grad_w = torch.zeros_like(layer.w_bf16)
        else:
            grad_w = layer._pending_emb_grad
            layer._pending_emb_grad = None

        grad_w.index_add_(0, idx_flat, g_flat)
        if layer.fused_update:
            layer._apply_grad_(grad_w)
            del grad_w
        else:
            layer._pending_grad = grad_w
        return None, None, None


class _TiedEmbProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, h: torch.Tensor, layer: TiedBF16AdafactorEmbedding, _anchor: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(h)
        ctx.layer = layer
        h_bf16 = h if h.dtype == torch.bfloat16 else h.to(dtype=torch.bfloat16)
        y = F.linear(h_bf16, layer.w_bf16, bias=None)
        if h.is_cuda and torch.is_autocast_enabled("cuda"):
            return y
        return y if h.dtype == torch.bfloat16 else y.to(dtype=h.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (h,) = ctx.saved_tensors
        layer: TiedBF16AdafactorEmbedding = ctx.layer
        h_bf16 = h if h.dtype == torch.bfloat16 else h.to(dtype=torch.bfloat16)
        g_out = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(dtype=torch.bfloat16)

        grad_h = None
        if ctx.needs_input_grad[0]:
            gh_bf16 = torch.matmul(g_out.reshape(-1, layer.vocab_size), layer.w_bf16).reshape(h.shape)
            grad_h = gh_bf16 if h.dtype == torch.bfloat16 else gh_bf16.to(dtype=h.dtype)

        grad_w = torch.matmul(
            g_out.reshape(-1, layer.vocab_size).t(),
            h_bf16.reshape(-1, layer.d_model),
        )
        if layer._pending_emb_grad is None:
            layer._pending_emb_grad = grad_w
        else:
            layer._pending_emb_grad.add_(grad_w)
            del grad_w
        return grad_h, None, None


class TiedBF16AdafactorEmbedding(nn.Module):
    """Weight-tied input embedding + LM head stored in BF16 with FP32 Adafactor (~2.01 B/p total)."""

    w_bf16: torch.Tensor
    r_fp32: torch.Tensor
    c_fp32: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        init_std: float = 0.02,
        beta2: float = 0.95,
        eps1: float = 1e-30,
        eps2: float = 1e-8,
        d_clip: float | None = 1.0,
        weight_decay: float = 0.0,
        use_triton: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.w_shape = (self.vocab_size, self.d_model)
        self.beta2 = float(beta2)
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.d_clip = float(d_clip) if d_clip is not None else None
        self.weight_decay = float(weight_decay)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_init = (torch.randn(self.w_shape, generator=gen) * float(init_std)).to(
            dtype=torch.bfloat16
        )
        self.register_buffer("w_bf16", w_init)
        self.register_buffer("r_fp32", torch.zeros(self.vocab_size, dtype=torch.float32))
        self.register_buffer("c_fp32", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))
        # Scalar anchor ensures autograd tracks backward through lookup even with integer indices.
        self._grad_anchor = nn.Parameter(torch.zeros((), dtype=torch.float32), requires_grad=True)

        self.current_lr: float = 4e-4
        self.fused_update: bool = True
        self.use_triton: bool = bool(use_triton)
        self.deterministic_quant: bool = False
        self.record_step_stats: bool = False
        self.last_flip_rate: float | None = None
        self._pending_emb_grad: torch.Tensor | None = None
        self._pending_grad: torch.Tensor | None = None

    def num_connections(self) -> int:
        return self.vocab_size * self.d_model

    def saturation_fraction(self) -> float:
        return 0.0

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        return _TiedEmbLookupFn.apply(idx, self, self._grad_anchor)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return _TiedEmbProjectFn.apply(h, self, self._grad_anchor)

    @torch.no_grad()
    def _apply_grad_(self, grad_w_bf16: torch.Tensor) -> None:
        if self.use_triton and self.w_bf16.is_cuda:
            from experiments.v0_22_iso_vram.triton_bf16_adafactor import (
                apply_bf16_adafactor_triton_,
            )

            apply_bf16_adafactor_triton_(
                self.w_bf16,
                grad_w_bf16,
                self.r_fp32,
                self.c_fp32,
                self.step_count,
                lr=self.current_lr,
                beta2=self.beta2,
                eps1=self.eps1,
                eps2=self.eps2,
                d_clip=self.d_clip,
                weight_decay=self.weight_decay,
                deterministic=self.deterministic_quant,
                rng_seed=random.getrandbits(31),
            )
            return

        g = grad_w_bf16.to(dtype=torch.float32)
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

        w_fp32 = self.w_bf16.to(dtype=torch.float32)
        if self.weight_decay > 0.0:
            w_fp32.mul_(1.0 - self.current_lr * self.weight_decay)
        w_fp32.add_(d, alpha=-self.current_lr)
        if self.deterministic_quant:
            self.w_bf16.copy_(w_fp32.to(dtype=torch.bfloat16))
        else:
            self.w_bf16.copy_(stochastic_round_bf16_i32(w_fp32))

    @torch.no_grad()
    def step_pending_(self) -> None:
        if self._pending_emb_grad is not None:
            g = self._pending_emb_grad
            self._pending_emb_grad = None
            if self._pending_grad is not None:
                self._pending_grad.add_(g)
            else:
                self._pending_grad = g
        if self._pending_grad is not None:
            g = self._pending_grad
            self._pending_grad = None
            self._apply_grad_(g)
