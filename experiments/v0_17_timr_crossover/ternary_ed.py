"""Latent-free 1.58-bit Ternary Error Diffusion layers and optimizer (v0.17).

Stores exact {-1, 0, +1} weights packed 4 trits per uint8 byte (0.25 B/conn)
plus a symmetric int8 stochastically rounded residual buffer (1.00 B/conn).
Total persistent training state: ~1.25 B/conn (zero FP32 master weights, zero
per-weight Adam moments).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_16_latent_free_assembly.latent_free import StochasticQuantBuffer  # noqa: E402


def pack_trits(w_trit: torch.Tensor) -> torch.Tensor:
    """Pack {-1, 0, +1} tensor into uint8 (4 trits per byte = 0.25 B/conn)."""
    u = (w_trit.reshape(-1).clamp(-1.0, 1.0).round() + 1.0).to(dtype=torch.uint8)
    pad = (4 - (u.numel() % 4)) % 4
    if pad:
        u = F.pad(u, (0, pad), value=1)  # pad with 0-trit (code 1)
    quads = u.reshape(-1, 4)
    return quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)


def unpack_trits(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 byte-array back to float32 {-1.0, 0.0, +1.0} of given shape."""
    numel = math.prod(shape)
    v0 = (packed & 0x03).to(dtype=torch.float32) - 1.0
    v1 = ((packed >> 2) & 0x03).to(dtype=torch.float32) - 1.0
    v2 = ((packed >> 4) & 0x03).to(dtype=torch.float32) - 1.0
    v3 = ((packed >> 6) & 0x03).to(dtype=torch.float32) - 1.0
    flat = torch.stack((v0, v1, v2, v3), dim=1).reshape(-1)[:numel]
    return flat.reshape(shape)


def snap_ternary(u: torch.Tensor) -> torch.Tensor:
    """Exact ternary rounding: u >= 0.5 -> +1, |u| < 0.5 -> 0, u <= -0.5 -> -1."""
    return u.clamp(-1.0, 1.0).round()


class _TernaryEDBase(nn.Module):
    w_shape: tuple[int, ...]
    packed_trits: torch.Tensor
    residual: StochasticQuantBuffer
    alpha: nn.Parameter

    def _init_ternary_state(
        self,
        *,
        w_shape: tuple[int, ...],
        alpha_shape: tuple[int, ...],
        init_alpha: float,
        residual_bits: int,
        e_max: float,
        seed: int,
    ) -> None:
        self.w_shape = tuple(int(d) for d in w_shape)
        self.alpha = nn.Parameter(torch.full(alpha_shape, float(init_alpha), dtype=torch.float32))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        init_w = torch.randint(-1, 2, self.w_shape, generator=gen, dtype=torch.int8).to(dtype=torch.float32)
        self.register_buffer("packed_trits", pack_trits(init_w))
        self.residual = StochasticQuantBuffer(self.w_shape, bits=residual_bits, e_max=e_max)
        self._w_leaf: torch.Tensor | None = None
        self._last_change_frac: float = 0.0

    def reconstruct_unit(self) -> torch.Tensor:
        return unpack_trits(self.packed_trits, self.w_shape)

    def num_connections(self) -> int:
        return math.prod(self.w_shape)

    @torch.no_grad()
    def sparsity(self) -> float:
        w = self.reconstruct_unit()
        return float((w == 0.0).float().mean().item())


class TernaryEDConv2d(_TernaryEDBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        residual_bits: int = 8,
        e_max: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self.stride = int(stride)
        self.padding = int(padding)
        fan_in = in_channels * kernel_size * kernel_size
        # Var(uniform {-1,0,+1}) = 2/3 -> alpha = sqrt(3/fan_in) * 0.8 matches Kaiming scale
        init_alpha = math.sqrt(3.0 / fan_in) * 0.8
        self._init_ternary_state(
            w_shape=(out_channels, in_channels, kernel_size, kernel_size),
            alpha_shape=(out_channels, 1, 1, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit()
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        return F.conv2d(x, w_leaf * self.alpha.abs(), bias=None, stride=self.stride, padding=self.padding)


class TernaryEDLinear(_TernaryEDBase):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        residual_bits: int = 8,
        e_max: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        init_alpha = math.sqrt(3.0 / in_features) * 0.8
        self._init_ternary_state(
            w_shape=(out_features, in_features),
            alpha_shape=(out_features, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit()
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        return F.linear(x, w_leaf * self.alpha.abs(), bias=None)


class TernaryEDConvNet(nn.Module):
    """Latent-free 1.58-bit ternary twin of SmallBitConvNet."""

    def __init__(
        self,
        *,
        c1: int = 64,
        c2: int = 128,
        fc_hidden: int = 256,
        residual_bits: int = 8,
        e_max: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self.conv1 = TernaryEDConv2d(3, c1, 3, padding=1, residual_bits=residual_bits, e_max=e_max, seed=seed + 1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = TernaryEDConv2d(c1, c2, 3, padding=1, residual_bits=residual_bits, e_max=e_max, seed=seed + 2)
        self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = TernaryEDLinear(c2 * 8 * 8, fc_hidden, residual_bits=residual_bits, e_max=e_max, seed=seed + 3)
        self.bn3 = nn.BatchNorm1d(fc_hidden)
        self.fc2 = TernaryEDLinear(fc_hidden, 10, residual_bits=residual_bits, e_max=e_max, seed=seed + 4)

    def ed_layers(self) -> list[tuple[str, _TernaryEDBase]]:
        return [("conv1", self.conv1), ("conv2", self.conv2), ("fc1", self.fc1), ("fc2", self.fc2)]

    @torch.no_grad()
    def assert_ternary_invariants(self) -> None:
        for name, layer in self.ed_layers():
            for pname, p in layer.named_parameters():
                assert p.numel() < layer.num_connections(), f"{name}.{pname} too large"
            w = layer.reconstruct_unit()
            assert torch.all((w == -1.0) | (w == 0.0) | (w == 1.0)), f"{name}: non-ternary weight"

    @torch.no_grad()
    def mean_sparsity(self) -> float:
        zeros = 0
        total = 0
        for _, layer in self.ed_layers():
            w = layer.reconstruct_unit()
            zeros += int((w == 0.0).sum().item())
            total += int(w.numel())
        return zeros / max(1, total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x)), inplace=False), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x)), inplace=False), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn3(self.fc1(x)), inplace=False)
        return self.fc2(x)


class TernaryEDOptimizer:
    """RMS-normalized Error Diffusion for {-1, 0, +1} ternary weights."""

    def __init__(self, model: TernaryEDConvNet, *, lr_ed: float = 0.05, lr_aux: float = 2e-3):
        self.model = model
        self.lr_ed = float(lr_ed)
        self.aux_opt = torch.optim.Adam(model.parameters(), lr=lr_aux)

    def zero_grad(self) -> None:
        self.aux_opt.zero_grad(set_to_none=True)
        for _, layer in self.model.ed_layers():
            layer._w_leaf = None

    def set_lr_scale(self, factor: float, *, base_lr_ed: float, base_lr_aux: float) -> None:
        self.lr_ed = base_lr_ed * factor
        self.aux_opt.param_groups[0]["lr"] = base_lr_aux * factor

    @torch.no_grad()
    def step(self, *, deterministic_quant: bool = False) -> float:
        total_changes = 0
        total_w = 0
        for _, layer in self.model.ed_layers():
            leaf = layer._w_leaf
            if leaf is None or leaf.grad is None:
                continue
            g = leaf.grad
            reduce_dims = tuple(range(1, g.ndim))
            rms = g.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt().clamp_min(1e-8)
            g_hat = g / rms

            w_old = layer.reconstruct_unit()
            e_old = layer.residual.dequantize()
            u = w_old + e_old - self.lr_ed * g_hat
            w_new = snap_ternary(u)
            e_new = u - w_new

            changes = int((w_new != w_old).sum().item())
            layer.packed_trits.copy_(pack_trits(w_new))
            layer.residual.quantize_write_(e_new, deterministic=deterministic_quant)
            layer._last_change_frac = changes / max(1, layer.num_connections())
            layer._w_leaf = None

            total_changes += changes
            total_w += layer.num_connections()

        self.aux_opt.step()
        for _, layer in self.model.ed_layers():
            layer.alpha.data.clamp_min_(1e-4)
        return total_changes / max(1, total_w)


def measure_ternary_ed_bytes(model: TernaryEDConvNet, opt: TernaryEDOptimizer) -> dict[str, Any]:
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    opt_bytes = sum(
        v.numel() * v.element_size()
        for st in opt.aux_opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    total_bytes = param_bytes + buffer_bytes + opt_bytes
    n_conn = sum(layer.num_connections() for _, layer in model.ed_layers())
    return {
        "n_connections": int(n_conn),
        "persistent_bytes": int(total_bytes),
        "persistent_mb": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_conn": round(total_bytes / max(1, n_conn), 4),
    }
