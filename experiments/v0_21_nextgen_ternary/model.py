"""Pre-Norm BF16 GPT model (RMSNorm, RoPE, SwiGLU, SDPA) for v0.21 Next-Gen Ternary."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from experiments.v0_21_nextgen_ternary.layers import (
    BF16AdafactorLinear,
    FP32AdafactorLinear,
    FusedLinear,
    Int8FixedPointAdafactorLinear,
    Sparse24TernaryEDLinear,
    TernaryOrthoEDLinear,
    TernaryResOrthoEDLinear,
    UnifiedInt8AdafactorLinear,
)

VALID_MODES = (
    "bf16_adamw",
    "bf16_adafactor",
    "fp32_adafactor",
    "int8_fixedpoint_z15",
    "unified_adafactor_z15",
    "unified_adafactor_z20",
    "sparse24_adafactor_z15",
    "sparse24_adafactor_z20",
    "ternary_ortho_ed_z15",
    "ternary_ortho_ed_z20",
    "ternary_res_ortho_ed_z15",
    "ternary_res_ortho_ed_z20",
)

TERNARY_MODES = (
    "unified_adafactor_z15",
    "unified_adafactor_z20",
    "sparse24_adafactor_z15",
    "sparse24_adafactor_z20",
    "ternary_ortho_ed_z15",
    "ternary_ortho_ed_z20",
    "ternary_res_ortho_ed_z15",
    "ternary_res_ortho_ed_z20",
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
    mode: str = "unified_adafactor_z15"
    d_clip: float | None = 1.0
    res_blend: float = 0.2
    ns_steps: int = 5
    weight_decay: float = 0.01
    grad_checkpoint: bool = True
    int8_checkpoint: bool = False
    use_triton: bool = False
    residual_depth_init: bool = False
    seed: int = 0

    def resolved_ffn_dim(self) -> int:
        if self.ffn_dim is not None:
            return int(self.ffn_dim)
        return ((int(8 * self.d_model / 3) + 63) // 64) * 64


def _pack_int8_checkpoint(
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.dtype | None]:
    if t.ndim == 3 and t.dtype in (torch.bfloat16, torch.float16, torch.float32) and t.shape[-1] >= 16:
        orig_dtype = t.dtype
        calc_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype
        t_calc = t if t.dtype == calc_dtype else t.to(dtype=calc_dtype)
        scale = (t_calc.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0).to(
            dtype=torch.bfloat16
        )
        q = (t_calc / scale.to(dtype=calc_dtype)).round().clamp(-127.0, 127.0).to(dtype=torch.int8)
        return (q, scale, orig_dtype)
    return (t, None, None)


def _unpack_int8_checkpoint(
    packed: tuple[torch.Tensor, torch.Tensor | None, torch.dtype | None],
) -> torch.Tensor:
    q, scale, orig_dtype = packed
    if scale is None or orig_dtype is None:
        return q
    return (q.to(dtype=scale.dtype) * scale).to(dtype=orig_dtype)


def make_block_linear(
    in_features: int,
    out_features: int,
    *,
    mode: str,
    alpha_scale: float = 1.0,
    d_clip: float | None = 1.0,
    res_blend: float = 0.2,
    ns_steps: int = 5,
    use_triton: bool = False,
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
    if mode == "bf16_adafactor":
        return BF16AdafactorLinear(
            in_features,
            out_features,
            init_std=init_std,
            d_clip=d_clip,
            weight_decay=weight_decay,
            seed=seed,
        )
    if mode == "fp32_adafactor":
        return FP32AdafactorLinear(
            in_features,
            out_features,
            init_std=init_std,
            d_clip=d_clip,
            weight_decay=weight_decay,
            seed=seed,
        )
    if mode == "int8_fixedpoint_z15":
        return Int8FixedPointAdafactorLinear(
            in_features,
            out_features,
            z_max=1.5,
            d_clip=d_clip,
            alpha_scale=alpha_scale,
            seed=seed,
        )
    if mode in ("unified_adafactor_z15", "unified_adafactor_z20"):
        z_max = 1.5 if mode.endswith("z15") else 2.0
        lin = UnifiedInt8AdafactorLinear(
            in_features,
            out_features,
            z_max=z_max,
            d_clip=d_clip,
            alpha_scale=alpha_scale,
            seed=seed,
        )
        lin.use_triton = bool(use_triton)
        return lin
    if mode in ("sparse24_adafactor_z15", "sparse24_adafactor_z20"):
        z_max = 1.5 if mode.endswith("z15") else 2.0
        lin = Sparse24TernaryEDLinear(
            in_features,
            out_features,
            z_max=z_max,
            d_clip=d_clip,
            alpha_scale=alpha_scale,
            seed=seed,
        )
        lin.use_triton = bool(use_triton)
        return lin
    if mode in ("ternary_ortho_ed_z15", "ternary_ortho_ed_z20"):
        z_max = 1.5 if mode.endswith("z15") else 2.0
        lin = TernaryOrthoEDLinear(
            in_features,
            out_features,
            z_max=z_max,
            ns_steps=ns_steps,
            alpha_scale=alpha_scale,
            seed=seed,
        )
        lin.use_triton = bool(use_triton)
        return lin
    if mode in ("ternary_res_ortho_ed_z15", "ternary_res_ortho_ed_z20"):
        z_max = 1.5 if mode.endswith("z15") else 2.0
        lin = TernaryResOrthoEDLinear(
            in_features,
            out_features,
            z_max=z_max,
            ns_steps=ns_steps,
            res_blend=res_blend,
            alpha_scale=alpha_scale,
            seed=seed,
        )
        lin.use_triton = bool(use_triton)
        return lin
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
        kw: dict[str, Any] = dict(
            mode=cfg.mode,
            d_clip=cfg.d_clip,
            res_blend=cfg.res_blend,
            ns_steps=cfg.ns_steps,
            use_triton=cfg.use_triton,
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
        kw: dict[str, Any] = dict(
            mode=cfg.mode,
            d_clip=cfg.d_clip,
            res_blend=cfg.res_blend,
            ns_steps=cfg.ns_steps,
            use_triton=cfg.use_triton,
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
    """Pre-Norm Transformer LM supporting BF16+AdamW and v0.21 unified 1-byte ternary modes."""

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

    def set_use_triton(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.use_triton = bool(enabled)

    def set_deterministic_quant(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.deterministic_quant = bool(enabled)

    def set_record_step_stats(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.record_step_stats = bool(enabled)

    def set_hysteresis_delta(self, delta: float) -> None:
        for layer in self.fused_layers():
            layer.hysteresis_delta = float(delta)

    def set_sign_gate_gamma(self, gamma: float) -> None:
        for layer in self.fused_layers():
            layer.sign_gate_gamma = float(gamma)

    def set_autoflip_target(
        self,
        enabled: bool,
        target: float = 1e-3,
        *,
        kappa: float = 0.05,
        lr_min: float = 1e-4,
        lr_max: float = 0.5,
    ) -> None:
        for layer in self.fused_layers():
            layer.autoflip_enabled = bool(enabled)
            layer.autoflip_target = float(target)
            layer.autoflip_kappa = float(kappa)
            layer.autoflip_lr_min = float(lr_min)
            layer.autoflip_lr_max = float(lr_max)

    def step_pending_layers(self) -> None:
        for layer in self.fused_layers():
            layer.step_pending_()

    @torch.no_grad()
    def clamp_alphas_(self, min_val: float = 1e-4) -> None:
        for layer in self.fused_layers():
            if hasattr(layer, "alpha"):
                layer.alpha.data.clamp_min_(min_val)

    def freeze_alphas_(self) -> None:
        for layer in self.fused_layers():
            if hasattr(layer, "alpha"):
                layer.alpha.requires_grad_(False)

    @torch.no_grad()
    def mean_sparsity(self) -> float | None:
        """Fraction of zero trits across block layers for ternary modes, else None."""
        if self.cfg.mode not in TERNARY_MODES:
            return None
        zeros = 0
        total = 0
        for layer in self.fused_layers():
            w = layer.unpack_int8()
            zeros += int((w == 0).sum().item())
            total += int(w.numel())
        return zeros / max(1, total)

    @torch.no_grad()
    def collect_dynamics(self) -> dict[str, float | None]:
        """Collect sparsity, flip rate, residual saturation, and mean layer LR."""
        zero_frac = self.mean_sparsity()
        flip_rates: list[float] = []
        sat_fracs: list[float] = []
        layer_lrs: list[float] = []
        for layer in self.fused_layers():
            if getattr(layer, "last_flip_rate", None) is not None:
                flip_rates.append(float(layer.last_flip_rate))
            sat_fracs.append(layer.saturation_fraction())
            layer_lrs.append(float(layer.current_lr))

        return {
            "zero_frac": round(zero_frac, 4) if zero_frac is not None else None,
            "flip_rate": round(sum(flip_rates) / len(flip_rates), 5) if flip_rates else None,
            "residual_sat_frac": round(sum(sat_fracs) / len(sat_fracs), 5) if sat_fracs else None,
            "mean_layer_lr": round(sum(layer_lrs) / len(layer_lrs), 6) if layer_lrs else None,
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
                if self.cfg.int8_checkpoint:
                    with torch.autograd.graph.saved_tensors_hooks(
                        _pack_int8_checkpoint, _unpack_int8_checkpoint
                    ):
                        x = checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
                else:
                    x = checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        return self.lm_head(x)


def measure_lm_memory(model: TIMRGPT, aux_opt: torch.optim.Optimizer) -> dict[str, Any]:
    """Measure exact live persistent bytes for transformer linear blocks and whole model (in MiB)."""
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
    layer_buffer_bytes = 0
    for mod in linear_modules:
        if isinstance(mod, nn.Linear):
            n_linear_params += mod.weight.numel()
            b_w = mod.weight.numel() * mod.weight.element_size()
            linear_bytes += b_w
            layer_buffer_bytes += b_w
            st = opt_state.get(mod.weight, {})
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    linear_bytes += v.numel() * v.element_size()
        else:
            n_linear_params += mod.num_connections()
            for p in mod.parameters():
                b_p = p.numel() * p.element_size()
                linear_bytes += b_p
                layer_buffer_bytes += b_p
                st = opt_state.get(p, {})
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        linear_bytes += v.numel() * v.element_size()
            for b in mod.buffers():
                b_b = b.numel() * b.element_size()
                linear_bytes += b_b
                layer_buffer_bytes += b_b

    if model.cfg.mode == "bf16_adamw":
        n_total_params = sum(p.numel() for p in model.parameters())
    else:
        n_total_params = n_linear_params + sum(p.numel() for p in model.parameters())

    return {
        "n_linear_params": int(n_linear_params),
        "n_total_params": int(n_total_params),
        "layer_buffer_bytes": int(layer_buffer_bytes),
        "linear_persistent_bytes": int(linear_bytes),
        "persistent_bytes": int(total_bytes),
        "persistent_mib": round(total_bytes / (1024 * 1024), 3),
        "layer_buffer_bytes_per_param": round(layer_buffer_bytes / max(1, n_linear_params), 4),
        "bytes_per_linear_param": round(linear_bytes / max(1, n_linear_params), 4),
        "total_bytes_per_param": round(total_bytes / max(1, n_total_params), 4),
    }
