"""Pre-Norm BF16 GPT model (RMSNorm, RoPE, SwiGLU, SDPA) for v0.18 TIMR crossover."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from experiments.v0_18_lm_timr_crossover.layers import (
    BF16Adam8bitLinear,
    FusedLinear,
    ScalarEDLinear,
    TernaryAdam8bitLinear,
    TernaryECOLinear,
    TernaryEDLinear,
    TernaryLionEDLinear,
)

VALID_MODES = (
    "bf16_adamw",
    "bf16_adam8bit",
    "scalar_ed_1bit",
    "ternary_ed_158bit",
    "ternary_eco_158bit",
    "ternary_lion_ed",
    "ternary_adam8bit",
)

SIZE_PRESETS: dict[str, dict[str, int]] = {
    "small": {"n_layers": 8, "d_model": 384, "n_heads": 6},
    "medium": {"n_layers": 10, "d_model": 512, "n_heads": 8},
    "large": {"n_layers": 12, "d_model": 768, "n_heads": 12},
    "xl": {"n_layers": 12, "d_model": 1024, "n_heads": 16},
}


@dataclass
class GPTConfig:
    vocab_size: int = 256
    seq_len: int = 512
    n_layers: int = 8
    d_model: int = 384
    n_heads: int = 6
    ffn_dim: int | None = None
    mode: str = "ternary_ed_158bit"
    grad_checkpoint: bool = True
    residual_depth_init: bool = False
    seed: int = 0

    def resolved_ffn_dim(self) -> int:
        if self.ffn_dim is not None:
            return int(self.ffn_dim)
        return ((int(8 * self.d_model / 3) + 63) // 64) * 64


def make_block_linear(
    in_features: int,
    out_features: int,
    *,
    mode: str,
    alpha_scale: float = 1.0,
    seed: int,
) -> nn.Module:
    if mode == "bf16_adamw":
        lin = nn.Linear(in_features, out_features, bias=False)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * 0.02)
        return lin
    if mode == "bf16_adam8bit":
        return BF16Adam8bitLinear(in_features, out_features, seed=seed)
    if mode == "scalar_ed_1bit":
        return ScalarEDLinear(
            in_features, out_features, e_max=2.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_ed_158bit":
        return TernaryEDLinear(
            in_features, out_features, e_max=1.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_eco_158bit":
        return TernaryECOLinear(in_features, out_features, alpha_scale=alpha_scale, seed=seed)
    if mode == "ternary_lion_ed":
        return TernaryLionEDLinear(
            in_features, out_features, e_max=1.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_adam8bit":
        return TernaryAdam8bitLinear(
            in_features, out_features, e_max=1.0, alpha_scale=alpha_scale, seed=seed
        )
    raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.to(dtype=torch.float32)
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def precompute_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[: x.shape[2]].to(dtype=x.dtype).view(1, 1, x.shape[2], half)
    s = sin[: x.shape[2]].to(dtype=x.dtype).view(1, 1, x.shape[2], half)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, *, seed_base: int):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} must divide n_heads={cfg.n_heads}")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        out_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers) if cfg.residual_depth_init else 1.0
        self.wq = make_block_linear(cfg.d_model, cfg.d_model, mode=cfg.mode, seed=seed_base + 1)
        self.wk = make_block_linear(cfg.d_model, cfg.d_model, mode=cfg.mode, seed=seed_base + 2)
        self.wv = make_block_linear(cfg.d_model, cfg.d_model, mode=cfg.mode, seed=seed_base + 3)
        self.wo = make_block_linear(
            cfg.d_model, cfg.d_model, mode=cfg.mode, alpha_scale=out_scale, seed=seed_base + 4
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.wo(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: GPTConfig, *, seed_base: int):
        super().__init__()
        ffn = cfg.resolved_ffn_dim()
        out_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers) if cfg.residual_depth_init else 1.0
        self.w_gate = make_block_linear(cfg.d_model, ffn, mode=cfg.mode, seed=seed_base + 5)
        self.w_up = make_block_linear(cfg.d_model, ffn, mode=cfg.mode, seed=seed_base + 6)
        self.w_down = make_block_linear(
            ffn, cfg.d_model, mode=cfg.mode, alpha_scale=out_scale, seed=seed_base + 7
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig, *, block_idx: int):
        super().__init__()
        seed_base = cfg.seed + (block_idx + 1) * 16
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg, seed_base=seed_base)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg, seed_base=seed_base)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class TIMRGPT(nn.Module):
    """Pre-Norm Transformer LM supporting standard BF16+AdamW and fused layerwise modes."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {cfg.mode!r}")
        self.cfg = cfg
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn(self.tok_emb.weight.shape, generator=gen) * 0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, block_idx=i) for i in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(self.lm_head.weight.shape, generator=gen) * 0.02)

        cos, sin = precompute_rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def fused_layers(self) -> list[FusedLinear]:
        return [
            m
            for m in self.modules()
            if isinstance(
                m,
                (
                    TernaryECOLinear,
                    TernaryEDLinear,
                    ScalarEDLinear,
                    TernaryLionEDLinear,
                    TernaryAdam8bitLinear,
                    BF16Adam8bitLinear,
                ),
            )
        ]

    def block_linears(self) -> list[nn.Module]:
        layers: list[nn.Module] = []
        for blk in self.blocks:
            layers.extend(
                [
                    blk.attn.wq,
                    blk.attn.wk,
                    blk.attn.wv,
                    blk.attn.wo,
                    blk.mlp.w_gate,
                    blk.mlp.w_up,
                    blk.mlp.w_down,
                ]
            )
        return layers

    def set_layer_lr(self, lr: float) -> None:
        for layer in self.fused_layers():
            layer.current_lr = float(lr)

    def set_fused_update(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.fused_update = bool(enabled)

    def set_deterministic_quant(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            if hasattr(layer, "deterministic_quant"):
                layer.deterministic_quant = bool(enabled)

    def step_pending_layers(self) -> None:
        for layer in self.fused_layers():
            layer.step_pending_()

    @torch.no_grad()
    def clamp_alphas_(self, min_val: float = 1e-4) -> None:
        for layer in self.fused_layers():
            if hasattr(layer, "alpha"):
                layer.alpha.data.clamp_min_(min_val)

    @torch.no_grad()
    def mean_sparsity(self) -> float | None:
        """Fraction of zero trits across block layers for ternary modes, else None."""
        if self.cfg.mode not in (
            "ternary_ed_158bit",
            "ternary_eco_158bit",
            "ternary_lion_ed",
            "ternary_adam8bit",
        ):
            return None
        zeros = 0
        total = 0
        for layer in self.fused_layers():
            w = layer.unpack_bf16()
            zeros += int((w == 0).sum().item())
            total += int(w.numel())
        return zeros / max(1, total)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            if self.training and self.cfg.grad_checkpoint:
                x = checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        return self.lm_head(x)


def measure_lm_memory(model: TIMRGPT, aux_opt: torch.optim.Optimizer) -> dict[str, Any]:
    """Measure exact live persistent bytes for both transformer linear blocks and whole model."""
    opt_state = aux_opt.state
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(
        b.numel() * b.element_size()
        for name, b in model.named_buffers()
        if name not in ("rope_cos", "rope_sin")
    )
    opt_bytes = sum(
        v.numel() * v.element_size()
        for st in opt_state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    total_bytes = param_bytes + buffer_bytes + opt_bytes

    linear_modules = model.block_linears()
    n_linear_params = 0
    linear_bytes = 0
    for mod in linear_modules:
        if isinstance(mod, nn.Linear):
            n_linear_params += mod.weight.numel()
            linear_bytes += mod.weight.numel() * mod.weight.element_size()
            st = opt_state.get(mod.weight, {})
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    linear_bytes += v.numel() * v.element_size()
        else:
            n_linear_params += mod.num_connections()
            for p in mod.parameters():
                linear_bytes += p.numel() * p.element_size()
                st = opt_state.get(p, {})
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        linear_bytes += v.numel() * v.element_size()
            for b in mod.buffers():
                linear_bytes += b.numel() * b.element_size()

    if model.cfg.mode == "bf16_adamw":
        n_total_params = sum(p.numel() for p in model.parameters())
    else:
        n_total_params = n_linear_params + sum(p.numel() for p in model.parameters())

    return {
        "n_linear_params": int(n_linear_params),
        "n_total_params": int(n_total_params),
        "linear_persistent_bytes": int(linear_bytes),
        "persistent_bytes": int(total_bytes),
        "persistent_mb": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_linear_param": round(linear_bytes / max(1, n_linear_params), 4),
        "total_bytes_per_param": round(total_bytes / max(1, n_total_params), 4),
    }
