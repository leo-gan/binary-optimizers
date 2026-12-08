"""Latent-free Assembly-by-Construction layers and Motif-ED optimizer (Stage 3A).

No FP32 master weight tensor and no per-weight Adam moments exist anywhere in
binary layers. Persistent GPU state per layer is strictly:
  - ``packed_code``: uint8 [N_blocks] (7-bit motif index + 1-bit sign)
  - ``residual``: packed int8 / int4 / int2 (or fp32 control) stochastically
    rounded error-diffusion buffer
  - tiny 1-D per-channel ``alpha`` and tiny ``motif_logits`` [K, B]
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sign_pm1(x: torch.Tensor) -> torch.Tensor:
    s = x.sign()
    return torch.where(s == 0, torch.ones_like(s), s)


def _init_diverse_motifs(k: int, b: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    pool_n = max(k * 16, 256)
    pool = (torch.randint(0, 2, (pool_n, b), generator=gen, dtype=torch.float32) * 2.0) - 1.0
    pool = torch.where(pool[:, :1] < 0, -pool, pool)

    motifs = torch.empty((k, b), dtype=torch.float32)
    motifs[0] = pool[0]
    best_sim = (pool @ motifs[0]).abs()
    for i in range(1, k):
        worst = int(torch.argmin(best_sim).item())
        motifs[i] = pool[worst]
        best_sim = torch.maximum(best_sim, (pool @ motifs[i]).abs())
    return motifs * 0.5


def pack_idx_sign(idx: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Pack index in [0, 127] and sign in {-1, +1} into a single uint8 per block."""
    if idx.numel() > 0 and int(idx.max().item()) >= 128:
        raise ValueError("pack_idx_sign supports K <= 128")
    sign_bit = (signs > 0).to(dtype=torch.uint8) << 7
    return (idx.to(dtype=torch.uint8) & 0x7F) | sign_bit


def unpack_idx_sign(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack uint8 [N] into (idx int64 [N], signs float32 {-1, +1} [N])."""
    idx = (packed & 0x7F).to(dtype=torch.int64)
    signs = torch.where(
        (packed & 0x80) != 0,
        torch.ones(packed.shape, device=packed.device, dtype=torch.float32),
        -torch.ones(packed.shape, device=packed.device, dtype=torch.float32),
    )
    return idx, signs


class StochasticQuantBuffer(nn.Module):
    """Real bit-packed low-bit residual buffer with unbiased stochastic rounding.

    Supported ``bits``:
      - ``32``: float32 (exact unquantized control)
      - ``8``: int8 symmetric [-127, 127] (1.0 B/elem)
      - ``4``: packed uint8, 2 symmetric nibbles in [-7, 7] per byte (0.5 B/elem)
      - ``2``: packed uint8, 4 symmetric trits in [-1, 0, +1] per byte (0.25 B/elem)
      - ``0``: zero-state buffer (always returns zeros, 0 B/elem)
    """

    def __init__(self, shape: tuple[int, ...], *, bits: int = 8, e_max: float = 2.0):
        super().__init__()
        if bits not in (0, 2, 4, 8, 32):
            raise ValueError(f"unsupported residual bits={bits}; expected one of 0, 2, 4, 8, 32")
        self.orig_shape = tuple(int(d) for d in shape)
        self.numel_orig = math.prod(self.orig_shape)
        self.bits = int(bits)
        self.e_max = float(e_max)

        if self.bits == 0:
            self.register_buffer("data", torch.empty(0, dtype=torch.uint8))
        elif self.bits == 32:
            self.register_buffer("data", torch.zeros(self.orig_shape, dtype=torch.float32))
        elif self.bits == 8:
            self.register_buffer("data", torch.zeros(self.orig_shape, dtype=torch.int8))
        elif self.bits == 4:
            n_bytes = (self.numel_orig + 1) // 2
            # Encode signed q in [-7, 7] as u = q + 7 in [0, 14]; 0 -> 7 (0x77 per byte)
            self.register_buffer("data", torch.full((n_bytes,), 0x77, dtype=torch.uint8))
        elif self.bits == 2:
            n_bytes = (self.numel_orig + 3) // 4
            # Encode signed q in [-1, 1] as u = q + 1 in [0, 2]; 0 -> 1 (0b01010101 = 0x55)
            self.register_buffer("data", torch.full((n_bytes,), 0x55, dtype=torch.uint8))

    @property
    def nbytes(self) -> int:
        return int(self.data.numel() * self.data.element_size())

    def dequantize(self) -> torch.Tensor:
        if self.bits == 0:
            return torch.zeros(self.orig_shape, device=self.data.device, dtype=torch.float32)
        if self.bits == 32:
            return self.data.clone()
        if self.bits == 8:
            return self.data.to(dtype=torch.float32) * (self.e_max / 127.0)
        if self.bits == 4:
            lo = (self.data & 0x0F).to(dtype=torch.float32) - 7.0
            hi = ((self.data >> 4) & 0x0F).to(dtype=torch.float32) - 7.0
            flat = torch.stack((lo, hi), dim=1).reshape(-1)[: self.numel_orig]
            return flat.reshape(self.orig_shape) * (self.e_max / 7.0)
        if self.bits == 2:
            v0 = (self.data & 0x03).to(dtype=torch.float32) - 1.0
            v1 = ((self.data >> 2) & 0x03).to(dtype=torch.float32) - 1.0
            v2 = ((self.data >> 4) & 0x03).to(dtype=torch.float32) - 1.0
            v3 = ((self.data >> 6) & 0x03).to(dtype=torch.float32) - 1.0
            flat = torch.stack((v0, v1, v2, v3), dim=1).reshape(-1)[: self.numel_orig]
            return flat.reshape(self.orig_shape) * self.e_max
        raise AssertionError("unreachable")

    @torch.no_grad()
    def quantize_write_(self, x: torch.Tensor, *, deterministic: bool = False) -> None:
        if self.bits == 0:
            return
        xc = x.clamp(-self.e_max, self.e_max)
        if self.bits == 32:
            self.data.copy_(xc)
            return

        if self.bits == 8:
            qmax = 127
        elif self.bits == 4:
            qmax = 7
        elif self.bits == 2:
            qmax = 1
        else:
            raise AssertionError("unreachable")

        scaled = xc * (float(qmax) / self.e_max)
        if deterministic:
            q = torch.round(scaled).clamp(-qmax, qmax)
        else:
            lo = torch.floor(scaled)
            frac = scaled - lo
            q = (lo + (torch.rand_like(frac) < frac).to(dtype=torch.float32)).clamp(-qmax, qmax)

        if self.bits == 8:
            self.data.copy_(q.to(dtype=torch.int8))
            return

        flat = q.reshape(-1)
        if self.bits == 4:
            u = (flat + 7.0).to(dtype=torch.uint8)
            pad = (2 - (u.numel() % 2)) % 2
            if pad:
                u = F.pad(u, (0, pad), value=7)
            pairs = u.reshape(-1, 2)
            self.data.copy_(pairs[:, 0] | (pairs[:, 1] << 4))
            return

        if self.bits == 2:
            u = (flat + 1.0).to(dtype=torch.uint8)
            pad = (4 - (u.numel() % 4)) % 4
            if pad:
                u = F.pad(u, (0, pad), value=1)
            quads = u.reshape(-1, 4)
            self.data.copy_(
                quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
            )
            return


class _LatentFreeAssemblyBase(nn.Module):
    """Base class for latent-free discrete motif layers."""

    num_motifs: int
    block_size: int
    n_blocks: int
    out_features_dim: int
    motif_logits: nn.Parameter
    alpha: nn.Parameter
    packed_code: torch.Tensor
    residual: StochasticQuantBuffer

    def _init_latent_free_state(
        self,
        *,
        n_blocks: int,
        block_size: int,
        num_motifs: int,
        alpha_shape: tuple[int, ...],
        init_alpha: float,
        residual_bits: int,
        e_max: float,
        seed: int,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.num_motifs = int(num_motifs)

        self.motif_logits = nn.Parameter(_init_diverse_motifs(self.num_motifs, self.block_size, seed=seed))
        self.alpha = nn.Parameter(torch.full(alpha_shape, float(init_alpha), dtype=torch.float32))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 101)
        init_idx = torch.randint(0, self.num_motifs, (self.n_blocks,), generator=gen, dtype=torch.int64)
        init_signs = (torch.randint(0, 2, (self.n_blocks,), generator=gen, dtype=torch.float32) * 2.0) - 1.0
        self.register_buffer("packed_code", pack_idx_sign(init_idx, init_signs))
        self.residual = StochasticQuantBuffer((self.n_blocks, self.block_size), bits=residual_bits, e_max=e_max)

        # Transient autograd leaf created per forward, freed immediately after step()
        self._w_leaf: torch.Tensor | None = None
        self._last_swap_frac: float = 0.0

    def binary_motif_library(self) -> torch.Tensor:
        with torch.no_grad():
            return _sign_pm1(self.motif_logits.data)

    def reconstruct_unit_blocks(self) -> torch.Tensor:
        d_bin = self.binary_motif_library()
        idx, signs = unpack_idx_sign(self.packed_code)
        return d_bin[idx] * signs.unsqueeze(1)

    @torch.no_grad()
    def motif_stats(self) -> dict[str, Any]:
        idx, _ = unpack_idx_sign(self.packed_code)
        counts = torch.bincount(idx, minlength=self.num_motifs)
        active = int((counts > 0).sum().item())
        probs = counts[counts > 0].to(dtype=torch.float64) / float(self.n_blocks)
        ent = float(-(probs * torch.log2(probs.clamp_min(1e-30))).sum().item())
        ent_norm = ent / math.log2(self.num_motifs) if self.num_motifs > 1 else 0.0
        return {
            "K": self.num_motifs,
            "B": self.block_size,
            "n_blocks": self.n_blocks,
            "active": active,
            "active_frac": round(active / max(1, self.num_motifs), 4),
            "usage_ent": round(ent_norm, 4),
            "swap_frac": round(self._last_swap_frac, 5),
        }

    @torch.no_grad()
    def reseed_dead_motifs_(self) -> int:
        idx, _ = unpack_idx_sign(self.packed_code)
        counts = torch.bincount(idx, minlength=self.num_motifs)
        dead = (counts == 0).nonzero(as_tuple=False).view(-1)
        if dead.numel() == 0:
            return 0
        # Reseed dead motifs from highest-residual blocks (where library lacks coverage)
        e = self.residual.dequantize()
        w_u = self.reconstruct_unit_blocks()
        cand = _sign_pm1(w_u + e)
        err = e.abs().sum(dim=1)
        _, worst = torch.sort(err, descending=True)
        for j, d_i in enumerate(dead.tolist()):
            m = cand[worst[j % self.n_blocks]]
            if m[0] < 0:
                m = -m
            self.motif_logits.data[d_i].copy_(m * 0.5)
        return int(dead.numel())

    def persistent_nbytes(self) -> dict[str, int]:
        code_b = int(self.packed_code.numel() * self.packed_code.element_size())
        res_b = self.residual.nbytes
        lib_b = int(self.motif_logits.numel() * self.motif_logits.element_size())
        alpha_b = int(self.alpha.numel() * self.alpha.element_size())
        return {
            "code_bytes": code_b,
            "residual_bytes": res_b,
            "library_bytes": lib_b,
            "alpha_bytes": alpha_b,
            "total_bytes": code_b + res_b + lib_b + alpha_b,
        }

    def weight_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    def num_connections(self) -> int:
        return self.n_blocks * self.block_size


class LatentFreeAssemblyConv2d(_LatentFreeAssemblyBase):
    """Latent-free 3x3 binary motif convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        num_motifs: int = 16,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        fan_in = self.in_channels * self.kernel_size * self.kernel_size
        # Match Kaiming normal mean(|W|) = sqrt(2 / (pi * fan_in)) * sqrt(2)
        init_alpha = math.sqrt(2.0 / fan_in) * math.sqrt(2.0 / math.pi)
        self._init_latent_free_state(
            n_blocks=self.out_channels * self.in_channels,
            block_size=self.kernel_size * self.kernel_size,
            num_motifs=num_motifs,
            alpha_shape=(self.out_channels, 1, 1, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def weight_shape(self) -> tuple[int, ...]:
        return (self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit_blocks().reshape(self.weight_shape())
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        w_eff = w_leaf * self.alpha.abs()
        return F.conv2d(x, w_eff, bias=None, stride=self.stride, padding=self.padding)


class LatentFreeAssemblyLinear(_LatentFreeAssemblyBase):
    """Latent-free binary motif linear layer (in_features divisible by block_size)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 16,
        num_motifs: int = 16,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features % block_size != 0:
            raise ValueError(f"in_features={in_features} must be divisible by block_size={block_size}")
        self.n_chunks = self.in_features // block_size
        init_alpha = math.sqrt(2.0 / self.in_features) * math.sqrt(2.0 / math.pi)
        self._init_latent_free_state(
            n_blocks=self.out_features * self.n_chunks,
            block_size=block_size,
            num_motifs=num_motifs,
            alpha_shape=(self.out_features, 1),
            init_alpha=init_alpha,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed,
        )

    def weight_shape(self) -> tuple[int, ...]:
        return (self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.reconstruct_unit_blocks().reshape(self.weight_shape())
        if torch.is_grad_enabled():
            w_leaf = w_unit.detach().requires_grad_(True)
            self._w_leaf = w_leaf
        else:
            w_leaf = w_unit
            self._w_leaf = None
        w_eff = w_leaf * self.alpha.abs()
        return F.linear(x, w_eff, bias=None)


class LatentFreeAssemblyConvNet(nn.Module):
    """Latent-free twin of SmallAssemblyConvNet (no FP32 weight masters)."""

    def __init__(
        self,
        *,
        c1: int = 64,
        c2: int = 128,
        fc_hidden: int = 256,
        k_conv: int = 16,
        k_fc1: int = 16,
        k_fc2: int = 16,
        fc1_block: int = 16,
        fc2_block: int = 8,
        residual_bits: int = 8,
        e_max: float = 2.0,
        seed: int = 0,
    ):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.fc_hidden = int(fc_hidden)
        self.residual_bits = int(residual_bits)
        self.conv1 = LatentFreeAssemblyConv2d(
            3, c1, 3, padding=1, num_motifs=k_conv, residual_bits=residual_bits, e_max=e_max, seed=seed + 1
        )
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = LatentFreeAssemblyConv2d(
            c1, c2, 3, padding=1, num_motifs=k_conv, residual_bits=residual_bits, e_max=e_max, seed=seed + 2
        )
        self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = LatentFreeAssemblyLinear(
            c2 * 8 * 8,
            fc_hidden,
            block_size=fc1_block,
            num_motifs=k_fc1,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed + 3,
        )
        self.bn3 = nn.BatchNorm1d(fc_hidden)
        self.fc2 = LatentFreeAssemblyLinear(
            fc_hidden,
            10,
            block_size=fc2_block,
            num_motifs=k_fc2,
            residual_bits=residual_bits,
            e_max=e_max,
            seed=seed + 4,
        )

    def assembly_layers(self) -> list[tuple[str, _LatentFreeAssemblyBase]]:
        return [
            ("conv1", self.conv1),
            ("conv2", self.conv2),
            ("fc1", self.fc1),
            ("fc2", self.fc2),
        ]

    @torch.no_grad()
    def freeze_motifs_(self) -> None:
        for _, layer in self.assembly_layers():
            layer.motif_logits.requires_grad_(False)

    @torch.no_grad()
    def reseed_dead_motifs_(self) -> dict[str, int]:
        return {name: layer.reseed_dead_motifs_() for name, layer in self.assembly_layers()}

    @torch.no_grad()
    def assert_latent_free_invariants(self) -> None:
        for name, layer in self.assembly_layers():
            # No parameter tensor should have full weight count
            for pname, p in layer.named_parameters():
                assert p.numel() < layer.num_connections(), (
                    f"{name}.{pname} has {p.numel()} floats >= {layer.num_connections()} connections"
                )
            d_bin = layer.binary_motif_library()
            assert torch.all((d_bin == 1.0) | (d_bin == -1.0)), f"{name}: motifs not ±1"
            w_u = layer.reconstruct_unit_blocks()
            assert torch.all((w_u == 1.0) | (w_u == -1.0)), f"{name}: reconstructed blocks not ±1"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=False)
        x = F.max_pool2d(x, 2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=False)
        x = F.max_pool2d(x, 2)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.bn3(x)
        x = F.relu(x, inplace=False)
        return self.fc2(x)


class MotifEDOptimizer:
    """Parallel Motif-Space Error-Diffusion optimizer (latent-free).

    Updates:
      1. Discrete ``packed_code`` + low-bit ``residual`` buffer via exact
         vector error diffusion in parallel (one ``u @ D.T`` GEMM per layer).
      2. Tiny 1-D scales ``alpha``, BatchNorm, and (Phase 1 only) ``motif_logits``
         via standard Adam (< 15 KB total state).
    """

    def __init__(
        self,
        model: LatentFreeAssemblyConvNet,
        *,
        lr_ed: float = 0.05,
        lr_aux: float = 2e-3,
        lr_motif: float = 1e-3,
        swap_threshold: float = 0.0,
        residual_decay: float = 0.0,
    ):
        self.model = model
        self.lr_ed = float(lr_ed)
        self.swap_threshold = float(swap_threshold)
        self.residual_decay = float(residual_decay)

        motif_params = [layer.motif_logits for _, layer in model.assembly_layers()]
        motif_ids = {id(p) for p in motif_params}
        aux_params = [p for p in model.parameters() if id(p) not in motif_ids]
        self.aux_opt = torch.optim.Adam(
            [
                {"params": aux_params, "lr": lr_aux},
                {"params": motif_params, "lr": lr_motif},
            ]
        )

    def zero_grad(self) -> None:
        self.aux_opt.zero_grad(set_to_none=True)
        for _, layer in self.model.assembly_layers():
            layer._w_leaf = None

    def set_lr_scale(self, factor: float, *, base_lr_ed: float, base_lr_aux: float, base_lr_motif: float) -> None:
        self.lr_ed = base_lr_ed * factor
        self.aux_opt.param_groups[0]["lr"] = base_lr_aux * factor
        self.aux_opt.param_groups[1]["lr"] = base_lr_motif * factor

    @torch.no_grad()
    def step(self, *, deterministic_quant: bool = False) -> float:
        total_swaps = 0
        total_blocks = 0

        for _, layer in self.model.assembly_layers():
            leaf = layer._w_leaf
            if leaf is None or leaf.grad is None:
                continue

            g_full = leaf.grad
            # Per-output-channel RMS normalization (replaces Adam v with 0 persistent per-weight bytes)
            reduce_dims = tuple(range(1, g_full.ndim))
            rms = g_full.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt().clamp_min(1e-8)
            g_hat = (g_full / rms).reshape(layer.n_blocks, layer.block_size)

            # Exact gradient for tiny shared motif library D during Phase 1 (before freeze)
            if layer.motif_logits.requires_grad:
                idx_old, signs_old = unpack_idx_sign(layer.packed_code)
                g_raw_blocks = g_full.reshape(layer.n_blocks, layer.block_size)
                signed_assign = (
                    F.one_hot(idx_old, num_classes=layer.num_motifs).to(dtype=g_raw_blocks.dtype)
                    * signs_old.unsqueeze(1)
                )
                layer.motif_logits.grad = signed_assign.t() @ g_raw_blocks

            # Parallel Motif-ED step
            d_bin = layer.binary_motif_library()  # [K, B]
            w_old = layer.reconstruct_unit_blocks()  # [N_b, B]
            e_old = layer.residual.dequantize()  # [N_b, B]
            if self.residual_decay > 0.0:
                e_old = e_old * (1.0 - self.residual_decay)

            u = w_old + e_old - self.lr_ed * g_hat  # [N_b, B]

            sims = u @ d_bin.t()  # [N_b, K]
            abs_sims = sims.abs()
            max_sim, idx_new = abs_sims.max(dim=1)
            raw_new = sims.gather(1, idx_new.unsqueeze(1)).squeeze(1)
            signs_new = torch.where(raw_new >= 0, torch.ones_like(raw_new), -torch.ones_like(raw_new))

            packed_new = pack_idx_sign(idx_new, signs_new)
            if self.swap_threshold > 0.0:
                cur_sim = (u * w_old).sum(dim=1)
                keep_new = (max_sim - cur_sim) > self.swap_threshold
                packed_new = torch.where(keep_new, packed_new, layer.packed_code)
                idx_new, signs_new = unpack_idx_sign(packed_new)

            w_new = d_bin[idx_new] * signs_new.unsqueeze(1)
            e_new = u - w_new

            swaps = int((packed_new != layer.packed_code).sum().item())
            layer.packed_code.copy_(packed_new)
            layer.residual.quantize_write_(e_new, deterministic=deterministic_quant)
            layer._last_swap_frac = swaps / max(1, layer.n_blocks)
            layer._w_leaf = None

            total_swaps += swaps
            total_blocks += layer.n_blocks

        # Step tiny aux params (alpha, BN, and Phase-1 motif_logits)
        self.aux_opt.step()
        for _, layer in self.model.assembly_layers():
            layer.alpha.data.clamp_min_(1e-4)
            if layer.motif_logits.requires_grad:
                layer.motif_logits.data.clamp_(-1.0, 1.0)

        return total_swaps / max(1, total_blocks)


def measure_persistent_training_bytes(
    model: nn.Module,
    optimizers: Iterable[torch.optim.Optimizer],
) -> dict[str, Any]:
    """Measure exact live persistent bytes of all parameters, buffers, and optimizer states."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    opt_bytes = 0
    for opt in optimizers:
        for st in opt.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    opt_bytes += v.numel() * v.element_size()

    total_bytes = param_bytes + buffer_bytes + opt_bytes
    if isinstance(model, LatentFreeAssemblyConvNet):
        n_conn = sum(layer.num_connections() for _, layer in model.assembly_layers())
    else:
        n_conn = sum(p.numel() for p in model.parameters() if p.ndim >= 2)

    return {
        "n_connections": int(n_conn),
        "param_bytes": int(param_bytes),
        "buffer_bytes": int(buffer_bytes),
        "opt_state_bytes": int(opt_bytes),
        "persistent_bytes": int(total_bytes),
        "persistent_mb": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_conn": round(total_bytes / max(1, n_conn), 4),
    }
