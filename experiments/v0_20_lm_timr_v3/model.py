"""Pre-Norm BF16 GPT model (RMSNorm, RoPE, SwiGLU, SDPA) for v0.20 TIMR Paper v3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from experiments.v0_20_lm_timr_v3.layers import (
    BF16Adam8bitLinear,
    BF16AdamWFusedLinear,
    BF16RMS8bitLinear,
    FusedLinear,
    ScalarAdam8bitLinear,
    ScalarEDLinear,
    ScalarRMS8bitLinear,
    TernaryAdam8bitLinear,
    TernaryAdamFP32Linear,
    TernaryECOLinear,
    TernaryEDLinear,
    TernaryLionEDLinear,
    TernaryMom8bitLinear,
    TernaryRMS8bitLinear,
    TernarySTEAdam8bitLinear,
    TernarySTERMS8bitLinear,
)

VALID_MODES = (
    "bf16_adamw",
    "bf16_adamw_fused",
    "bf16_adam8bit",
    "bf16_rms8bit",
    "ternary_ste_adam8bit",
    "ternary_ste_rms8bit",
    "scalar_ed_1bit",
    "scalar_adam8bit",
    "scalar_rms8bit",
    "ternary_ed_158bit",
    "ternary_eco_158bit",
    "ternary_lion_ed",
    "ternary_mom8bit",
    "ternary_rms8bit",
    "ternary_adam8bit",
    "ternary_adam_fp32",
)

TERNARY_MODES = (
    "ternary_ste_adam8bit",
    "ternary_ste_rms8bit",
    "ternary_ed_158bit",
    "ternary_eco_158bit",
    "ternary_lion_ed",
    "ternary_mom8bit",
    "ternary_rms8bit",
    "ternary_adam8bit",
    "ternary_adam_fp32",
)

SIZE_PRESETS: dict[str, dict[str, int]] = {
    "small": {"n_layers": 8, "d_model": 384, "n_heads": 6},
    "medium": {"n_layers": 10, "d_model": 512, "n_heads": 8},
    "w640": {"n_layers": 12, "d_model": 640, "n_heads": 10},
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
    v_quant: str = "linear"
    beta1: float = 0.9
    beta2: float = 0.95
    clip_mode: str = "per_layer"
    weight_decay: float = 0.01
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
    v_quant: str = "linear",
    beta1: float = 0.9,
    beta2: float = 0.95,
    weight_decay: float = 0.01,
    seed: int,
) -> nn.Module:
    init_std = 0.02 * float(alpha_scale)
    if mode == "bf16_adamw":
        lin = nn.Linear(in_features, out_features, bias=False)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * init_std)
        return lin
    if mode == "bf16_adamw_fused":
        return BF16AdamWFusedLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            init_std=init_std,
            seed=seed,
        )
    if mode == "bf16_adam8bit":
        return BF16Adam8bitLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "bf16_rms8bit":
        return BF16RMS8bitLinear(
            in_features,
            out_features,
            beta2=beta2,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "ternary_ste_adam8bit":
        return TernarySTEAdam8bitLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "ternary_ste_rms8bit":
        return TernarySTERMS8bitLinear(
            in_features,
            out_features,
            beta2=beta2,
            weight_decay=weight_decay,
            init_std=init_std,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "scalar_ed_1bit":
        return ScalarEDLinear(
            in_features, out_features, e_max=2.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "scalar_adam8bit":
        return ScalarAdam8bitLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            e_max=2.0,
            alpha_scale=alpha_scale,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "scalar_rms8bit":
        return ScalarRMS8bitLinear(
            in_features,
            out_features,
            beta2=beta2,
            e_max=2.0,
            alpha_scale=alpha_scale,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "ternary_ed_158bit":
        return TernaryEDLinear(
            in_features, out_features, e_max=1.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_eco_158bit":
        return TernaryECOLinear(
            in_features, out_features, beta=beta1, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_lion_ed":
        return TernaryLionEDLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            e_max=1.0,
            alpha_scale=alpha_scale,
            seed=seed,
        )
    if mode == "ternary_mom8bit":
        return TernaryMom8bitLinear(
            in_features, out_features, beta1=beta1, e_max=1.0, alpha_scale=alpha_scale, seed=seed
        )
    if mode == "ternary_rms8bit":
        return TernaryRMS8bitLinear(
            in_features,
            out_features,
            beta2=beta2,
            e_max=1.0,
            alpha_scale=alpha_scale,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "ternary_adam8bit":
        return TernaryAdam8bitLinear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            e_max=1.0,
            alpha_scale=alpha_scale,
            v_quant=v_quant,
            seed=seed,
        )
    if mode == "ternary_adam_fp32":
        return TernaryAdamFP32Linear(
            in_features,
            out_features,
            beta1=beta1,
            beta2=beta2,
            e_max=1.0,
            alpha_scale=alpha_scale,
            seed=seed,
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
        kw = dict(
            mode=cfg.mode,
            v_quant=cfg.v_quant,
            beta1=cfg.beta1,
            beta2=cfg.beta2,
            weight_decay=cfg.weight_decay,
        )
        self.wq = make_block_linear(cfg.d_model, cfg.d_model, seed=seed_base + 1, **kw)
        self.wk = make_block_linear(cfg.d_model, cfg.d_model, seed=seed_base + 2, **kw)
        self.wv = make_block_linear(cfg.d_model, cfg.d_model, seed=seed_base + 3, **kw)
        self.wo = make_block_linear(
            cfg.d_model, cfg.d_model, alpha_scale=out_scale, seed=seed_base + 4, **kw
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
        kw = dict(
            mode=cfg.mode,
            v_quant=cfg.v_quant,
            beta1=cfg.beta1,
            beta2=cfg.beta2,
            weight_decay=cfg.weight_decay,
        )
        self.w_gate = make_block_linear(cfg.d_model, ffn, seed=seed_base + 5, **kw)
        self.w_up = make_block_linear(cfg.d_model, ffn, seed=seed_base + 6, **kw)
        self.w_down = make_block_linear(
            ffn, cfg.d_model, alpha_scale=out_scale, seed=seed_base + 7, **kw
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
        if cfg.clip_mode not in ("per_layer", "global"):
            raise ValueError(f"Unknown clip_mode {cfg.clip_mode!r}; expected 'per_layer' or 'global'")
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
        self.set_per_layer_clip(cfg.clip_mode == "per_layer")

    def fused_layers(self) -> list[Any]:
        return [m for m in self.modules() if isinstance(m, FusedLinear)]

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

    def set_per_layer_clip(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.per_layer_clip = bool(enabled)

    def set_deterministic_quant(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.deterministic_quant = bool(enabled)

    def set_record_step_stats(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.record_step_stats = bool(enabled)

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
        if self.cfg.mode not in TERNARY_MODES:
            return None
        zeros = 0
        total = 0
        for layer in self.fused_layers():
            if isinstance(layer, (TernarySTEAdam8bitLinear, TernarySTERMS8bitLinear)):
                z, t = layer.sparsity_counts()
                zeros += z
                total += t
            else:
                w = layer.unpack_bf16()
                zeros += int((w == 0).sum().item())
                total += int(w.numel())
        return zeros / max(1, total)

    @torch.no_grad()
    def collect_step_metrics(self, aux_grad_sq: float = 0.0) -> dict[str, float | None]:
        """Collect lightweight per-step {grad_norm, flip_rate, update_rms} across layers."""
        flip_rates: list[float] = []
        update_rms_vals: list[float] = []
        grad_sq = float(aux_grad_sq)
        has_grad = aux_grad_sq > 0.0
        for layer in self.fused_layers():
            if getattr(layer, "last_grad_norm", None) is not None:
                grad_sq += float(layer.last_grad_norm) ** 2
                has_grad = True
            if getattr(layer, "last_flip_rate", None) is not None:
                flip_rates.append(float(layer.last_flip_rate))
            if getattr(layer, "last_update_rms", None) is not None:
                update_rms_vals.append(float(layer.last_update_rms))

        return {
            "grad_norm": round(math.sqrt(grad_sq), 5) if has_grad else None,
            "flip_rate": round(sum(flip_rates) / len(flip_rates), 5) if flip_rates else None,
            "update_rms": (
                round(sum(update_rms_vals) / len(update_rms_vals), 5) if update_rms_vals else None
            ),
        }

    @torch.no_grad()
    def collect_dynamics(self, aux_grad_sq: float = 0.0) -> dict[str, float | None]:
        """Collect sparsity, flip rate, residual saturation, sqrt(v)==0, grad norm, and update RMS."""
        zero_frac = self.mean_sparsity()
        step_metrics = self.collect_step_metrics(aux_grad_sq=aux_grad_sq)
        sat_fracs: list[float] = []
        v_zeros = 0
        v_total = 0
        for layer in self.fused_layers():
            if hasattr(layer, "residual"):
                sat_fracs.append(layer.residual.saturation_fraction())
            if hasattr(layer, "v_sqrt_q"):
                v_zeros += int((layer.v_sqrt_q == 0).sum().item())
                v_total += int(layer.v_sqrt_q.numel())

        return {
            "zero_frac": round(zero_frac, 4) if zero_frac is not None else None,
            "flip_rate": step_metrics["flip_rate"],
            "residual_sat_frac": round(sum(sat_fracs) / len(sat_fracs), 5) if sat_fracs else None,
            "sqrt_v_zero_frac": round(v_zeros / v_total, 5) if v_total > 0 else None,
            "grad_norm": step_metrics["grad_norm"],
            "update_rms": step_metrics["update_rms"],
        }

    @torch.no_grad()
    def measure_residual_variances(self, idx: torch.Tensor) -> list[float]:
        """Measure residual-stream variance after embedding and each Transformer block."""
        was_training = self.training
        self.eval()
        x = self.tok_emb(idx)
        variances = [round(float(x.float().var().item()), 6)]
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
            variances.append(round(float(x.float().var().item()), 6))
        if was_training:
            self.train()
        return variances

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            if self.training and self.cfg.grad_checkpoint:
                x = checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        return self.lm_head(x)


def _opt_bytes_for_param(param: torch.nn.Parameter, opt_state: dict[Any, Any]) -> int:
    st = opt_state.get(param, {})
    return sum(v.nbytes for v in st.values() if isinstance(v, torch.Tensor))


def audit_model_memory_components(
    model: TIMRGPT, aux_opt: torch.optim.Optimizer
) -> dict[str, Any]:
    """Exact `tensor.nbytes` persistent audit reconciling linear-only vs full-model bytes."""
    opt_state = aux_opt.state
    param_bytes = sum(p.nbytes for p in model.parameters())
    persistent_buffer_bytes = sum(
        b.nbytes for name, b in model.named_buffers() if name not in ("rope_cos", "rope_sin")
    )
    non_persistent_rope_bytes = sum(
        b.nbytes for name, b in model.named_buffers() if name in ("rope_cos", "rope_sin")
    )
    opt_bytes = sum(
        v.nbytes
        for st in opt_state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    total_persistent_bytes = param_bytes + persistent_buffer_bytes + opt_bytes

    linear_weights_bytes = 0
    linear_alpha_bytes = 0
    linear_residual_bytes = 0
    linear_m_bytes = 0
    linear_v_bytes = 0
    linear_step_count_bytes = 0
    n_linear_params = 0

    seen_param_ids: set[int] = set()
    seen_buffer_ids: set[int] = set()

    for mod in model.block_linears():
        if isinstance(mod, nn.Linear):
            n_linear_params += mod.weight.numel()
            linear_weights_bytes += mod.weight.nbytes
            seen_param_ids.add(id(mod.weight))
            st = opt_state.get(mod.weight, {})
            for k, v in st.items():
                if not isinstance(v, torch.Tensor):
                    continue
                if k == "exp_avg":
                    linear_m_bytes += v.nbytes
                elif k == "exp_avg_sq":
                    linear_v_bytes += v.nbytes
                elif k == "step":
                    linear_step_count_bytes += v.nbytes
                else:
                    linear_weights_bytes += v.nbytes
        else:
            n_linear_params += mod.num_connections()
            for pname, p in mod.named_parameters():
                seen_param_ids.add(id(p))
                p_total = p.nbytes + _opt_bytes_for_param(p, opt_state)
                if pname == "alpha":
                    linear_alpha_bytes += p_total
                else:
                    linear_weights_bytes += p_total
            for bname, b in mod.named_buffers():
                seen_buffer_ids.add(id(b))
                if bname in ("packed_weights", "weight_bf16", "weight_fp32"):
                    linear_weights_bytes += b.nbytes
                elif bname == "residual.q":
                    linear_residual_bytes += b.nbytes
                elif bname in ("m_q", "m_scale", "m_fp32"):
                    linear_m_bytes += b.nbytes
                elif bname in ("v_sqrt_q", "v_sqrt_scale", "v_fp32"):
                    linear_v_bytes += b.nbytes
                elif bname == "step_count":
                    linear_step_count_bytes += b.nbytes
                else:
                    raise AssertionError(f"Unclassified linear buffer {bname!r} on {type(mod).__name__}")

    linear_persistent_bytes = (
        linear_weights_bytes
        + linear_alpha_bytes
        + linear_residual_bytes
        + linear_m_bytes
        + linear_v_bytes
        + linear_step_count_bytes
    )

    tok_emb_bytes = 0
    for p in model.tok_emb.parameters():
        seen_param_ids.add(id(p))
        tok_emb_bytes += p.nbytes + _opt_bytes_for_param(p, opt_state)

    lm_head_bytes = 0
    for p in model.lm_head.parameters():
        seen_param_ids.add(id(p))
        lm_head_bytes += p.nbytes + _opt_bytes_for_param(p, opt_state)

    norms_bytes = 0
    for norm_mod in [model.norm_f] + [b.norm1 for b in model.blocks] + [b.norm2 for b in model.blocks]:
        for p in norm_mod.parameters():
            seen_param_ids.add(id(p))
            norms_bytes += p.nbytes + _opt_bytes_for_param(p, opt_state)

    other_buffers_bytes = 0
    for pname, p in model.named_parameters():
        if id(p) not in seen_param_ids:
            other_buffers_bytes += p.nbytes + _opt_bytes_for_param(p, opt_state)
    for bname, b in model.named_buffers():
        if bname in ("rope_cos", "rope_sin"):
            continue
        if id(b) not in seen_buffer_ids:
            other_buffers_bytes += b.nbytes

    non_linear_persistent_bytes = tok_emb_bytes + lm_head_bytes + norms_bytes + other_buffers_bytes
    if linear_persistent_bytes + non_linear_persistent_bytes != total_persistent_bytes:
        raise AssertionError(
            f"Memory audit mismatch: {linear_persistent_bytes} + {non_linear_persistent_bytes} != {total_persistent_bytes}"
        )

    n_non_linear_params = sum(
        p.numel()
        for mod in (
            [model.tok_emb, model.lm_head, model.norm_f]
            + [b.norm1 for b in model.blocks]
            + [b.norm2 for b in model.blocks]
        )
        for p in mod.parameters()
    )
    if model.cfg.mode == "bf16_adamw":
        n_total_params = sum(p.numel() for p in model.parameters())
    else:
        n_total_params = n_linear_params + sum(p.numel() for p in model.parameters())

    mib = 1024.0 * 1024.0
    return {
        "n_linear_params": int(n_linear_params),
        "n_non_linear_params": int(n_non_linear_params),
        "n_total_params": int(n_total_params),
        "linear_weights_bytes": int(linear_weights_bytes),
        "linear_alpha_bytes": int(linear_alpha_bytes),
        "linear_residual_bytes": int(linear_residual_bytes),
        "linear_m_bytes": int(linear_m_bytes),
        "linear_v_bytes": int(linear_v_bytes),
        "linear_step_count_bytes": int(linear_step_count_bytes),
        "linear_persistent_bytes": int(linear_persistent_bytes),
        "tok_emb_bytes": int(tok_emb_bytes),
        "lm_head_bytes": int(lm_head_bytes),
        "norms_bytes": int(norms_bytes),
        "other_buffers_bytes": int(other_buffers_bytes),
        "non_linear_persistent_bytes": int(non_linear_persistent_bytes),
        "non_persistent_rope_bytes": int(non_persistent_rope_bytes),
        "persistent_bytes": int(total_persistent_bytes),
        "linear_persistent_mib": round(linear_persistent_bytes / mib, 3),
        "non_linear_persistent_mib": round(non_linear_persistent_bytes / mib, 3),
        "persistent_mib": round(total_persistent_bytes / mib, 3),
        "bytes_per_linear_param": round(linear_persistent_bytes / max(1, n_linear_params), 4),
        "full_model_bytes_per_linear_param": round(total_persistent_bytes / max(1, n_linear_params), 4),
        "full_model_bytes_per_total_param": round(total_persistent_bytes / max(1, n_total_params), 4),
        "total_bytes_per_param": round(total_persistent_bytes / max(1, n_total_params), 4),
    }


def measure_lm_memory(model: TIMRGPT, aux_opt: torch.optim.Optimizer) -> dict[str, Any]:
    """Measure exact live persistent bytes for transformer linear blocks and whole model (in MiB)."""
    audit = audit_model_memory_components(model, aux_opt)
    return {
        "n_linear_params": audit["n_linear_params"],
        "n_total_params": audit["n_total_params"],
        "linear_persistent_bytes": audit["linear_persistent_bytes"],
        "persistent_bytes": audit["persistent_bytes"],
        "persistent_mib": audit["persistent_mib"],
        "bytes_per_linear_param": audit["bytes_per_linear_param"],
        "full_model_bytes_per_linear_param": audit["full_model_bytes_per_linear_param"],
        "full_model_bytes_per_total_param": audit["full_model_bytes_per_total_param"],
        "total_bytes_per_param": audit["total_bytes_per_param"],
    }
