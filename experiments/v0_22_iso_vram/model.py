"""Pre-Norm BF16 GPT model and monotonic geometry ladder for v0.22 Iso-VRAM study."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from experiments.v0_21_nextgen_ternary.model import (
    RMSNorm,
    _pack_int8_checkpoint,
    _unpack_int8_checkpoint,
    apply_rope,
    precompute_rope_cache,
)
from experiments.v0_22_iso_vram.layers import (
    BF16AdafactorTritonLinear,
    FusedLinear,
    TernarySTEAdamWLinear,
    TiedBF16AdafactorEmbedding,
    UnifiedInt8AdafactorLinear,
)

VALID_MODES = (
    "bf16_adamw",
    "ternary_ste_adamw",
    "bf16_adafactor",
    "unified_1b",
)


def resolve_ffn_dim(d_model: int, ffn_dim: int | None = None) -> int:
    if ffn_dim is not None:
        return int(ffn_dim)
    return ((int(8 * d_model / 3) + 63) // 64) * 64


def count_linear_params(n_layers: int, d_model: int, ffn_dim: int | None = None) -> int:
    ffn = resolve_ffn_dim(d_model, ffn_dim)
    return int(n_layers) * (4 * int(d_model) * int(d_model) + 3 * int(d_model) * ffn)


@dataclass
class IsoVRAMGPTConfig:
    vocab_size: int = 256
    seq_len: int = 512
    n_layers: int = 10
    d_model: int = 512
    n_heads: int = 8
    ffn_dim: int | None = None
    mode: str = "unified_1b"
    d_clip: float | None = 1.0
    weight_decay: float = 0.01
    grad_checkpoint: bool = True
    int8_checkpoint: bool = False
    use_triton: bool = True
    residual_depth_init: bool = True
    tied_emb: bool = False
    tied_adafactor_emb: bool = False
    seed: int = 0

    def resolved_ffn_dim(self) -> int:
        return resolve_ffn_dim(self.d_model, self.ffn_dim)


def make_block_linear(
    in_features: int,
    out_features: int,
    *,
    mode: str,
    alpha_scale: float = 1.0,
    d_clip: float | None = 1.0,
    use_triton: bool = True,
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
    if mode == "ternary_ste_adamw":
        return TernarySTEAdamWLinear(in_features, out_features, init_std=init_std, seed=seed)
    if mode == "bf16_adafactor":
        return BF16AdafactorTritonLinear(
            in_features,
            out_features,
            init_std=init_std,
            d_clip=d_clip,
            weight_decay=weight_decay,
            use_triton=use_triton,
            seed=seed,
        )
    if mode == "unified_1b":
        lin = UnifiedInt8AdafactorLinear(
            in_features,
            out_features,
            z_max=1.5,
            d_clip=d_clip,
            alpha_scale=alpha_scale,
            seed=seed,
        )
        lin.use_triton = bool(use_triton)
        return lin
    raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")


class _IsoAttention(nn.Module):
    def __init__(self, cfg: IsoVRAMGPTConfig, *, seed_base: int):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} must divide n_heads={cfg.n_heads}")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        out_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers) if cfg.residual_depth_init else 1.0
        kw: dict[str, Any] = dict(
            mode=cfg.mode,
            d_clip=cfg.d_clip,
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


class _IsoSwiGLU(nn.Module):
    def __init__(self, cfg: IsoVRAMGPTConfig, *, seed_base: int):
        super().__init__()
        ffn = cfg.resolved_ffn_dim()
        out_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers) if cfg.residual_depth_init else 1.0
        kw: dict[str, Any] = dict(
            mode=cfg.mode,
            d_clip=cfg.d_clip,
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


class _IsoBlock(nn.Module):
    def __init__(self, cfg: IsoVRAMGPTConfig, *, block_idx: int):
        super().__init__()
        seed_base = cfg.seed + (block_idx + 1) * 16
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = _IsoAttention(cfg, seed_base=seed_base)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = _IsoSwiGLU(cfg, seed_base=seed_base)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class IsoVRAMGPT(nn.Module):
    """Pre-Norm Transformer LM for fair iso-VRAM scaling comparison."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, cfg: IsoVRAMGPTConfig):
        super().__init__()
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {cfg.mode!r}; expected one of {VALID_MODES}")
        self.cfg = cfg

        if cfg.tied_adafactor_emb:
            self.tied_emb: TiedBF16AdafactorEmbedding | None = TiedBF16AdafactorEmbedding(
                cfg.vocab_size,
                cfg.d_model,
                d_clip=cfg.d_clip,
                use_triton=cfg.use_triton,
                seed=cfg.seed,
            )
            self.tok_emb = None
            self.lm_head = None
        else:
            self.tied_emb = None
            gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            with torch.no_grad():
                self.tok_emb.weight.copy_(
                    torch.randn(self.tok_emb.weight.shape, generator=gen) * 0.02
                )
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tied_emb:
                self.lm_head.weight = self.tok_emb.weight
            else:
                with torch.no_grad():
                    self.lm_head.weight.copy_(
                        torch.randn(self.lm_head.weight.shape, generator=gen) * 0.02
                    )

        self.blocks = nn.ModuleList(
            [_IsoBlock(cfg, block_idx=i) for i in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)

        cos, sin = precompute_rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def fused_layers(self) -> list[Any]:
        return [
            m
            for m in self.modules()
            if isinstance(
                m,
                (
                    FusedLinear,
                    UnifiedInt8AdafactorLinear,
                    BF16AdafactorTritonLinear,
                    TiedBF16AdafactorEmbedding,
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

    def set_layer_lr(self, lr: float, emb_lr: float | None = None) -> None:
        for layer in self.fused_layers():
            if isinstance(layer, TiedBF16AdafactorEmbedding) and emb_lr is not None:
                layer.current_lr = float(emb_lr)
            else:
                layer.current_lr = float(lr)

    def set_deterministic_quant(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.deterministic_quant = bool(enabled)

    def set_fused_update(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.fused_update = bool(enabled)

    def step_pending_layers(self) -> None:
        for layer in self.fused_layers():
            layer.step_pending_()

    def set_record_step_stats(self, enabled: bool) -> None:
        for layer in self.fused_layers():
            layer.record_step_stats = bool(enabled)

    @torch.no_grad()
    def clamp_alphas_(self, min_val: float = 1e-4) -> None:
        for layer in self.fused_layers():
            if hasattr(layer, "alpha"):
                layer.alpha.data.clamp_min_(min_val)

    @torch.no_grad()
    def mean_sparsity(self) -> float | None:
        """Fraction of zero trits across block layers for ternary modes, else None."""
        if self.cfg.mode == "unified_1b":
            zeros = 0
            total = 0
            for layer in self.fused_layers():
                if not isinstance(layer, UnifiedInt8AdafactorLinear):
                    continue
                w = layer.unpack_int8()
                zeros += int((w == 0).sum().item())
                total += int(w.numel())
            return zeros / max(1, total)
        if self.cfg.mode == "ternary_ste_adamw":
            zeros = 0
            total = 0
            for mod in self.block_linears():
                if isinstance(mod, TernarySTEAdamWLinear):
                    z, t = mod.sparsity_counts()
                    zeros += z
                    total += t
            return zeros / max(1, total)
        return None

    @torch.no_grad()
    def collect_dynamics(self) -> dict[str, float | None]:
        """Collect sparsity, flip rate, residual saturation, and mean layer LR."""
        zero_frac = self.mean_sparsity()
        flip_rates: list[float] = []
        sat_fracs: list[float] = []
        layer_lrs: list[float] = []
        for layer in self.fused_layers():
            if isinstance(layer, TiedBF16AdafactorEmbedding):
                continue
            if getattr(layer, "last_flip_rate", None) is not None:
                flip_rates.append(float(layer.last_flip_rate))
            sat_fracs.append(float(layer.saturation_fraction()))
            layer_lrs.append(float(layer.current_lr))

        return {
            "zero_frac": round(zero_frac, 4) if zero_frac is not None else None,
            "flip_rate": round(sum(flip_rates) / len(flip_rates), 5) if flip_rates else None,
            "residual_sat_frac": round(sum(sat_fracs) / len(sat_fracs), 5) if sat_fracs else None,
            "mean_layer_lr": round(sum(layer_lrs) / len(layer_lrs), 6) if layer_lrs else None,
        }

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if self.tied_emb is not None:
            x = self.tied_emb.embed(idx)
        else:
            assert self.tok_emb is not None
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
        if self.tied_emb is not None:
            return self.tied_emb.project(x)
        assert self.lm_head is not None
        return self.lm_head(x)


def build_iso_vram_model(
    cfg: IsoVRAMGPTConfig,
    *,
    lr_main: float,
    lr_aux: float = 1e-3,
    device: torch.device,
) -> tuple[IsoVRAMGPT, torch.optim.Optimizer]:
    model = IsoVRAMGPT(cfg).to(device)
    if cfg.mode in ("bf16_adamw", "ternary_ste_adamw"):
        decay_params = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_params = [p for p in model.parameters() if p.ndim < 2]
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": float(cfg.weight_decay)})
        if nodecay_params:
            groups.append({"params": nodecay_params, "weight_decay": 0.0})
        aux_opt: torch.optim.Optimizer = torch.optim.AdamW(
            groups, lr=float(lr_main), betas=(0.9, 0.95)
        )
    else:
        aux_opt = torch.optim.AdamW(
            model.parameters(), lr=float(lr_aux), betas=(0.9, 0.95), weight_decay=0.0
        )
        emb_lr = lr_aux if cfg.mode == "unified_1b" else lr_main
        model.set_layer_lr(lr_main, emb_lr=emb_lr)
    return model, aux_opt


def measure_iso_vram_memory(model: IsoVRAMGPT, aux_opt: torch.optim.Optimizer) -> dict[str, Any]:
    """Measure exact live persistent bytes for transformer linear blocks and whole model."""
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

    n_linear_params = 0
    linear_bytes = 0
    for mod in model.block_linears():
        if isinstance(mod, (nn.Linear, TernarySTEAdamWLinear)):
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

    if model.cfg.mode in ("bf16_adamw", "ternary_ste_adamw"):
        non_block_params = sum(p.numel() for p in model.parameters()) - n_linear_params
        if model.tied_emb is not None:
            non_block_params += model.tied_emb.num_connections()
    else:
        non_block_params = sum(p.numel() for p in model.parameters())
        if model.tied_emb is not None:
            non_block_params += model.tied_emb.num_connections()
    n_total_params = n_linear_params + non_block_params

    return {
        "n_linear_params": int(n_linear_params),
        "n_total_params": int(n_total_params),
        "linear_persistent_bytes": int(linear_bytes),
        "persistent_bytes": int(total_bytes),
        "persistent_mib": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_linear_param": round(linear_bytes / max(1, n_linear_params), 4),
        "total_bytes_per_param": round(total_bytes / max(1, n_total_params), 4),
    }


def make_geometry_ladder() -> list[dict[str, int]]:
    """Monotonic ladder of Pre-Norm GPT architectures from ~14M to ~6.8B linear params."""
    specs: list[tuple[int, int, int]] = [
        (8, 384, 6),      # ~14.2M (v0.21 small)
        (8, 448, 7),      # ~19.3M
        (10, 448, 7),     # ~24.2M
        (10, 512, 8),     # ~32.1M (v0.21 medium)
        (10, 576, 9),     # ~40.1M
        (12, 576, 9),     # ~48.2M
        (12, 640, 10),    # ~59.5M (v0.20 w640)
        (12, 704, 11),    # ~72.1M
        (12, 768, 12),    # ~84.9M (v0.21 large)
        (12, 832, 13),    # ~99.8M
        (12, 896, 14),    # ~116.1M
        (12, 960, 15),    # ~132.7M
        (12, 1024, 16),   # ~151.8M (v0.20 xl)
        (14, 1024, 16),   # ~177.1M
        (14, 1152, 18),   # ~224.2M
        (16, 1152, 18),   # ~256.2M
        (16, 1280, 20),   # ~315.4M
        (18, 1280, 20),   # ~354.8M
        (18, 1408, 22),   # ~429.9M
        (20, 1408, 22),   # ~477.7M
        (20, 1536, 24),   # ~566.2M
        (22, 1536, 24),   # ~622.9M
        (20, 1792, 28),   # ~770.7M
        (22, 1792, 28),   # ~847.8M
        (24, 1792, 28),   # ~924.8M
        (24, 2048, 16),   # ~1.21B
        (26, 2048, 16),   # ~1.31B
        (26, 2176, 17),   # ~1.48B
        (26, 2304, 18),   # ~1.66B
        (28, 2304, 18),   # ~1.78B
        (28, 2432, 19),   # ~1.99B
        (28, 2560, 20),   # ~2.20B
        (30, 2560, 20),   # ~2.36B
        (32, 2560, 20),   # ~2.52B
        (30, 2816, 22),   # ~2.85B
        (32, 2816, 22),   # ~3.04B
        (32, 3072, 24),   # ~3.62B
        (34, 3072, 24),   # ~3.85B
        (36, 3072, 24),   # ~4.08B
        (36, 3200, 25),   # ~4.42B
        (38, 3200, 25),   # ~4.67B
        (38, 3328, 26),   # ~5.05B
        (40, 3328, 26),   # ~5.31B
        (40, 3456, 27),   # ~5.73B
        (42, 3456, 27),   # ~6.02B
        (44, 3584, 28),   # ~6.78B
    ]
    ladder: list[dict[str, int]] = []
    for n_layers, d_model, n_heads in specs:
        ffn_dim = resolve_ffn_dim(d_model)
        n_lin = count_linear_params(n_layers, d_model, ffn_dim)
        ladder.append(
            {
                "n_layers": n_layers,
                "d_model": d_model,
                "n_heads": n_heads,
                "ffn_dim": ffn_dim,
                "n_linear_params": n_lin,
            }
        )
    ladder.sort(key=lambda r: r["n_linear_params"])
    return ladder
