"""Assembly-by-Construction binary layers (Stage 2, representation proof).

Every forward weight block is strictly reconstructed as ``s_i * D[c_i]`` where
``D in {-1, +1}^{K x B}`` is a small learned binary motif library per layer,
scaled by per-channel absmean ``alpha``.

In Stage 2, latent ``weight`` tensors drive block assignments via VQ-STE so we
can cleanly test *representation capacity* of sub-1-bit motif assemblies before
eliminating latent weights in Stage 3.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from binary_optimizers.models.bit_layers import BitConv2d, BitLinear


def ste_sign_pm1(x: torch.Tensor) -> torch.Tensor:
    """Exact {-1, +1} forward (0 -> +1) with identity straight-through gradient."""
    s = x.sign()
    s = torch.where(s == 0, torch.ones_like(s), s)
    return x + (s - x).detach()


def _init_diverse_motifs(k: int, b: int, *, seed: int = 0) -> torch.Tensor:
    """Initialize K maximally spread ±0.5 motif logits via farthest-first sampling."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    pool_n = max(k * 16, 256)
    pool = (torch.randint(0, 2, (pool_n, b), generator=gen, dtype=torch.float32) * 2.0) - 1.0
    neg0 = pool[:, :1] < 0
    pool = torch.where(neg0, -pool, pool)

    motifs = torch.empty((k, b), dtype=torch.float32)
    motifs[0] = pool[0]
    best_sim = (pool @ motifs[0]).abs()
    for i in range(1, k):
        worst = int(torch.argmin(best_sim).item())
        motifs[i] = pool[worst]
        best_sim = torch.maximum(best_sim, (pool @ motifs[i]).abs())
    return motifs * 0.5


def _quantize_blocks_to_motifs(
    w_blocks: torch.Tensor,
    motif_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each block in ``[N, B]`` to nearest signed binary motif in ``D``.

    Returns:
      - ``w_q_blocks``: ``[N, B]`` exact ``±1`` with grad flowing to ``motif_logits``
      - ``idx``: ``[N]`` int64 motif indices in ``[0, K-1]``
      - ``signs``: ``[N]`` float32 in ``{-1, +1}``
      - ``abs_max``: ``[N]`` float32 best alignment ``|<w_i, D_{c_i}>|``
    """
    d_bin = ste_sign_pm1(motif_logits)  # [K, B], exact ±1
    k = d_bin.shape[0]
    with torch.no_grad():
        sims = w_blocks.detach() @ d_bin.detach().t()  # [N, K]
        abs_sims = sims.abs()
        abs_max, idx = abs_sims.max(dim=1)
        raw = sims.gather(1, idx.unsqueeze(1)).squeeze(1)
        signs = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))
        # Signed one-hot matrix avoids atomic contention in index_add_ backward (~5.5x faster on GPU)
        signed_assign = F.one_hot(idx, num_classes=k).to(dtype=d_bin.dtype) * signs.unsqueeze(1)
    w_q_blocks = signed_assign @ d_bin
    return w_q_blocks, idx, signs, abs_max


class _AssemblyBase(nn.Module):
    """Shared motif library management, usage stats, and bit-budget accounting."""

    motif_logits: nn.Parameter
    weight: nn.Parameter
    num_motifs: int
    block_size: int
    scale: bool

    def _init_assembly_state(self, num_motifs: int, block_size: int, scale: bool, seed: int) -> None:
        self.num_motifs = int(num_motifs)
        self.block_size = int(block_size)
        self.scale = bool(scale)
        self.motif_logits = nn.Parameter(_init_diverse_motifs(self.num_motifs, self.block_size, seed=seed))
        self._last_idx: torch.Tensor | None = None
        self._last_abs_max: torch.Tensor | None = None
        self._last_blocks: torch.Tensor | None = None

    @torch.no_grad()
    def clamp_motifs_(self, bound: float = 1.0) -> None:
        """Keep motif logits bounded so library bits remain responsive to updates."""
        self.motif_logits.data.clamp_(-bound, bound)

    @torch.no_grad()
    def reseed_dead_motifs_(self) -> int:
        """Replace any unused motif from highest-error blocks seen in the last forward."""
        if self._last_idx is None or self._last_blocks is None or self._last_abs_max is None:
            return 0
        counts = torch.bincount(self._last_idx, minlength=self.num_motifs)
        dead = (counts == 0).nonzero(as_tuple=False).view(-1)
        if dead.numel() == 0:
            return 0
        # Highest error = smallest normalized alignment |<w, d>| / ||w||_1
        w_l1 = self._last_blocks.abs().sum(dim=1).clamp_min(1e-6)
        norm_align = self._last_abs_max / w_l1
        _, worst = torch.sort(norm_align)
        n_b = self._last_blocks.shape[0]
        for j, d_i in enumerate(dead.tolist()):
            blk = self._last_blocks[worst[j % n_b]]
            s = blk.sign()
            s = torch.where(s == 0, torch.ones_like(s), s)
            if s[0] < 0:
                s = -s
            self.motif_logits.data[d_i].copy_(s * 0.5)
        return int(dead.numel())

    @torch.no_grad()
    def motif_stats(self) -> dict[str, Any]:
        if self._last_idx is None:
            return {"K": self.num_motifs, "B": self.block_size, "active": 0, "usage_ent": 0.0}
        counts = torch.bincount(self._last_idx, minlength=self.num_motifs)
        active = int((counts > 0).sum().item())
        probs = counts[counts > 0].to(dtype=torch.float64) / float(self._last_idx.numel())
        ent = float(-(probs * torch.log2(probs.clamp_min(1e-30))).sum().item())
        ent_norm = ent / math.log2(self.num_motifs) if self.num_motifs > 1 else 0.0
        return {
            "K": self.num_motifs,
            "B": self.block_size,
            "n_blocks": int(self._last_idx.numel()),
            "active": active,
            "active_frac": round(active / max(1, self.num_motifs), 4),
            "usage_ent": round(ent_norm, 4),
        }

    def binary_motif_library(self) -> torch.Tensor:
        with torch.no_grad():
            s = self.motif_logits.sign()
            return torch.where(s == 0, torch.ones_like(s), s)

    def bit_counts(self) -> dict[str, int]:
        """Exact stored bit breakdown for this layer (inference representation)."""
        n_weights = int(self.weight.numel())
        n_blocks, remainder = self._block_count_and_remainder()
        bits_per_block = math.ceil(math.log2(max(1, self.num_motifs))) + 1  # index + sign
        index_bits = n_blocks * bits_per_block + remainder
        library_bits = self.num_motifs * self.block_size
        scale_bits = int(self.weight.shape[0]) * 16 if self.scale else 0
        return {
            "n_weights": n_weights,
            "index_bits": index_bits,
            "library_bits": library_bits,
            "weight_bits": index_bits + library_bits,
            "scale_bits": scale_bits,
        }

    def _block_count_and_remainder(self) -> tuple[int, int]:
        raise NotImplementedError


class AssemblyConv2d(_AssemblyBase):
    """2-D convolution whose kh*kw binary kernels are assembled from K shared motifs."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        num_motifs: int = 16,
        scale: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, self.kernel_size, self.kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self._init_assembly_state(num_motifs, self.kernel_size * self.kernel_size, scale, seed)

    def _block_count_and_remainder(self) -> tuple[int, int]:
        return self.out_channels * self.in_channels, 0

    def assembled_weight(self) -> torch.Tensor:
        """Return exact assembled binary weight (scaled by alpha) with STE grads."""
        o, i, kh, kw = self.weight.shape
        blocks = self.weight.reshape(o * i, kh * kw)
        w_q_blocks, idx, _, abs_max = _quantize_blocks_to_motifs(blocks, self.motif_logits)
        self._last_idx = idx.detach()
        self._last_abs_max = abs_max.detach()
        self._last_blocks = blocks.detach()

        w_q = w_q_blocks.reshape(o, i, kh, kw)
        if self.scale:
            alpha = self.weight.abs().mean(dim=(1, 2, 3), keepdim=True)
            w_q = w_q * alpha
        return w_q + (self.weight - self.weight.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.assembled_weight()
        return F.conv2d(x, w_eff, bias=None, stride=self.stride, padding=self.padding)


class AssemblyLinear(_AssemblyBase):
    """Linear layer whose input-sliced blocks of length B are assembled from K motifs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        block_size: int = 16,
        num_motifs: int = 16,
        scale: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if block_size < 1 or block_size > in_features:
            raise ValueError(f"invalid block_size={block_size} for in_features={in_features}")
        self.n_chunks = in_features // block_size
        self.used_in = self.n_chunks * block_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        self._init_assembly_state(num_motifs, block_size, scale, seed)

    def _block_count_and_remainder(self) -> tuple[int, int]:
        n_blocks = self.out_features * self.n_chunks
        rem = self.out_features * (self.in_features - self.used_in)
        return n_blocks, rem

    def assembled_weight(self) -> torch.Tensor:
        o, i = self.weight.shape
        head = self.weight[:, : self.used_in].reshape(o * self.n_chunks, self.block_size)
        w_q_blocks, idx, _, abs_max = _quantize_blocks_to_motifs(head, self.motif_logits)
        self._last_idx = idx.detach()
        self._last_abs_max = abs_max.detach()
        self._last_blocks = head.detach()

        w_q_head = w_q_blocks.reshape(o, self.used_in)
        if self.used_in < i:
            w_q_tail = ste_sign_pm1(self.weight[:, self.used_in :])
            w_q = torch.cat([w_q_head, w_q_tail], dim=1)
        else:
            w_q = w_q_head
        if self.scale:
            alpha = self.weight.abs().mean(dim=(1,), keepdim=True)
            w_q = w_q * alpha
        return w_q + (self.weight - self.weight.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.assembled_weight()
        return F.linear(x, w_eff, bias=None)


class SmallAssemblyConvNet(nn.Module):
    """Assembly-by-Construction twin of SmallBitConvNet (configurable width & K)."""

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
        scale: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.fc_hidden = int(fc_hidden)
        self.conv1 = AssemblyConv2d(3, c1, 3, padding=1, num_motifs=k_conv, scale=scale, seed=seed + 1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = AssemblyConv2d(c1, c2, 3, padding=1, num_motifs=k_conv, scale=scale, seed=seed + 2)
        self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = AssemblyLinear(
            c2 * 8 * 8, fc_hidden, block_size=fc1_block, num_motifs=k_fc1, scale=scale, seed=seed + 3
        )
        self.bn3 = nn.BatchNorm1d(fc_hidden)
        self.fc2 = AssemblyLinear(
            fc_hidden, 10, block_size=fc2_block, num_motifs=k_fc2, scale=scale, seed=seed + 4
        )

    def assembly_layers(self) -> list[tuple[str, _AssemblyBase]]:
        return [
            ("conv1", self.conv1),
            ("conv2", self.conv2),
            ("fc1", self.fc1),
            ("fc2", self.fc2),
        ]

    @torch.no_grad()
    def post_step_(self) -> None:
        for _, layer in self.assembly_layers():
            layer.clamp_motifs_(1.0)

    @torch.no_grad()
    def reseed_dead_motifs_(self) -> dict[str, int]:
        return {name: layer.reseed_dead_motifs_() for name, layer in self.assembly_layers()}

    @torch.no_grad()
    def assert_assembly_invariants(self) -> None:
        """Verify every forward weight block equals ±alpha * D[c_i] for exact ±1 motifs."""
        for name, layer in self.assembly_layers():
            d_bin = layer.binary_motif_library()
            assert torch.all((d_bin == 1.0) | (d_bin == -1.0)), f"{name}: motifs not ±1"
            w_eff = layer.assembled_weight()
            if isinstance(layer, AssemblyConv2d):
                alpha = layer.weight.abs().mean(dim=(1, 2, 3), keepdim=True) if layer.scale else 1.0
                w_norm = (w_eff / alpha.clamp_min(1e-8)) if layer.scale else w_eff
                blocks = w_norm.reshape(-1, layer.block_size)
            else:
                alpha = layer.weight.abs().mean(dim=(1,), keepdim=True) if layer.scale else 1.0
                w_norm = (w_eff / alpha.clamp_min(1e-8)) if layer.scale else w_eff
                blocks = w_norm[:, : layer.used_in].reshape(-1, layer.block_size)
            # Every reconstructed block must exactly match ±some row of d_bin
            sims = (blocks @ d_bin.t()).abs()
            max_sim = sims.max(dim=1).values
            assert torch.allclose(
                max_sim, torch.full_like(max_sim, float(layer.block_size)), atol=1e-4
            ), f"{name}: forward blocks deviate from motif library"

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


def model_bit_breakdown(model: nn.Module) -> dict[str, Any]:
    """Honest stored bit breakdown for SmallBitConvNet or SmallAssemblyConvNet."""
    n_weights = 0
    index_bits = 0
    library_bits = 0
    scale_bits = 0
    bn_bits = 0

    for mod in model.modules():
        if isinstance(mod, _AssemblyBase):
            bc = mod.bit_counts()
            n_weights += bc["n_weights"]
            index_bits += bc["index_bits"]
            library_bits += bc["library_bits"]
            scale_bits += bc["scale_bits"]
        elif isinstance(mod, BitConv2d):
            nw = int(mod.conv.weight.numel())
            n_weights += nw
            index_bits += nw  # 1 bit per weight
            if mod.scale:
                scale_bits += int(mod.conv.weight.shape[0]) * 16
        elif isinstance(mod, BitLinear):
            nw = int(mod.fc.weight.numel())
            n_weights += nw
            index_bits += nw  # 1 bit per weight
            if mod.scale:
                scale_bits += int(mod.fc.weight.shape[0]) * 16
        elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            # weight + bias + running_mean + running_var at FP16 (4 * C * 16 bits)
            bn_bits += int(mod.num_features) * 4 * 16

    weight_bits = index_bits + library_bits
    total_bits = weight_bits + scale_bits + bn_bits
    return {
        "n_weights": n_weights,
        "index_bits": index_bits,
        "library_bits": library_bits,
        "weight_bits": weight_bits,
        "scale_bits": scale_bits,
        "bn_bits": bn_bits,
        "total_bits": total_bits,
        "weight_bpw": round(weight_bits / max(1, n_weights), 4),
        "total_bpw": round(total_bits / max(1, n_weights), 4),
    }


def solve_iso_bit_widths(
    target_total_bits: int,
    *,
    k_conv: int,
    k_fc1: int,
    k_fc2: int,
    fc1_block: int = 16,
    fc2_block: int = 8,
) -> tuple[int, int, int]:
    """Find largest (c1, c2, fc_hidden) proportional to (64, 128, 256) with total_bits <= target."""
    best = (64, 128, 256)
    for mult_x100 in range(100, 300, 2):
        m = mult_x100 / 100.0
        c1 = max(8, int(round(64 * m / 8.0)) * 8)
        c2 = max(16, int(round(128 * m / 8.0)) * 8)
        fc_h = max(16, int(round(256 * m / fc2_block)) * fc2_block)
        cand = SmallAssemblyConvNet(
            c1=c1,
            c2=c2,
            fc_hidden=fc_h,
            k_conv=k_conv,
            k_fc1=k_fc1,
            k_fc2=k_fc2,
            fc1_block=fc1_block,
            fc2_block=fc2_block,
        )
        if model_bit_breakdown(cand)["total_bits"] <= target_total_bits:
            best = (c1, c2, fc_h)
        else:
            break
    return best
