"""Permutation-invariant binary motif extraction, entropy, and Hamming k-means.

All operations run on pure PyTorch tensors (CPU or CUDA) on binary ±1 weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import torch

BlockMode = Literal["conv_kernel", "row_chunks", "patch2d"]


def binarize_pm1(w: torch.Tensor) -> torch.Tensor:
    """Sign projection into exact {-1.0, +1.0} (zeros become +1.0)."""
    s = w.detach().sign()
    return torch.where(s == 0, torch.ones_like(s), s).to(dtype=torch.float32)


def extract_blocks(
    w_pm1: torch.Tensor,
    *,
    mode: BlockMode,
    block_size: int = 8,
    image_hw: Optional[tuple[int, int]] = None,
    patch_hw: tuple[int, int] = (4, 4),
) -> tuple[torch.Tensor, dict]:
    """Partition a binary ±1 weight tensor into ``[N_blocks, B]`` blocks.

    Returns ``(blocks, meta)`` so :func:`reconstruct_from_blocks` is an exact
    inverse (preserving any unblocked remainder elements).
    """
    if mode == "conv_kernel":
        if w_pm1.ndim != 4:
            raise ValueError(f"conv_kernel expects 4-D tensor, got {tuple(w_pm1.shape)}")
        o, i, kh, kw = w_pm1.shape
        blocks = w_pm1.reshape(o * i, kh * kw).contiguous()
        return blocks, {"mode": mode, "shape": tuple(w_pm1.shape)}

    if mode == "row_chunks":
        if w_pm1.ndim != 2:
            raise ValueError(f"row_chunks expects 2-D tensor, got {tuple(w_pm1.shape)}")
        o, i = w_pm1.shape
        if block_size < 1 or block_size > i:
            raise ValueError(f"invalid block_size={block_size} for in_features={i}")
        n_chunks = i // block_size
        used = n_chunks * block_size
        head = w_pm1[:, :used].reshape(o * n_chunks, block_size).contiguous()
        tail = w_pm1[:, used:].clone() if used < i else None
        return head, {
            "mode": mode,
            "shape": (o, i),
            "block_size": block_size,
            "n_chunks": n_chunks,
            "tail": tail,
        }

    if mode == "patch2d":
        if w_pm1.ndim != 2 or image_hw is None:
            raise ValueError("patch2d expects 2-D tensor and image_hw=(H, W)")
        o, i = w_pm1.shape
        h, w = image_hw
        ph, pw = patch_hw
        if h * w != i or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"image_hw={image_hw} and patch_hw={patch_hw} incompatible with in_features={i}"
            )
        gh, gw = h // ph, w // pw
        grid = w_pm1.reshape(o, gh, ph, gw, pw).permute(0, 1, 3, 2, 4).contiguous()
        blocks = grid.reshape(o * gh * gw, ph * pw)
        return blocks, {
            "mode": mode,
            "shape": (o, i),
            "image_hw": (h, w),
            "patch_hw": (ph, pw),
        }

    raise ValueError(f"unknown block mode: {mode!r}")


def reconstruct_from_blocks(blocks: torch.Tensor, meta: dict) -> torch.Tensor:
    """Invert :func:`extract_blocks` back to the original tensor shape."""
    mode = meta["mode"]
    if mode == "conv_kernel":
        return blocks.reshape(*meta["shape"])
    if mode == "row_chunks":
        o, _ = meta["shape"]
        n_chunks = meta["n_chunks"]
        b = meta["block_size"]
        head = blocks.reshape(o, n_chunks * b)
        tail = meta["tail"]
        if tail is not None:
            return torch.cat([head, tail.to(device=head.device, dtype=head.dtype)], dim=1)
        return head
    if mode == "patch2d":
        o, i = meta["shape"]
        h, w = meta["image_hw"]
        ph, pw = meta["patch_hw"]
        gh, gw = h // ph, w // pw
        grid = blocks.reshape(o, gh, gw, ph, pw).permute(0, 1, 3, 2, 4).contiguous()
        return grid.reshape(o, i)
    raise ValueError(f"unknown block mode: {mode!r}")


def exact_motif_stats(
    blocks: torch.Tensor,
    *,
    sign_invariant: bool = True,
    top_ks: tuple[int, ...] = (8, 16, 32, 64),
) -> dict:
    """Exact discrete motif counts, normalized entropy, and top-K coverage.

    Supported for block lengths ``B <= 20`` (packs each ±1 block into an int64 code).
    When ``sign_invariant=True``, blocks are canonicalized so column 0 is ``+1``
    (merging each motif ``m`` with ``-m``).
    """
    n_blocks, b = blocks.shape
    if b > 20:
        raise ValueError(f"exact_motif_stats requires B <= 20, got {b}")

    x = blocks.detach()
    if sign_invariant:
        flip = x[:, :1] < 0
        x = torch.where(flip, -x, x)
        # First bit is always +1; pack remaining B-1 bits
        bits = (x[:, 1:] > 0).to(dtype=torch.int64)
        max_patterns = 1 << (b - 1)
    else:
        bits = (x > 0).to(dtype=torch.int64)
        max_patterns = 1 << b

    if bits.shape[1] == 0:
        codes = torch.zeros(n_blocks, dtype=torch.int64, device=x.device)
    else:
        powers = (1 << torch.arange(bits.shape[1], device=x.device, dtype=torch.int64))
        codes = (bits * powers).sum(dim=1)

    _, counts = torch.unique(codes, return_counts=True)
    counts_sorted, _ = torch.sort(counts, descending=True)

    probs = counts_sorted.to(dtype=torch.float64) / float(n_blocks)
    entropy_bits = float(-(probs * torch.log2(probs.clamp_min(1e-30))).sum().item())
    max_possible_unique = min(n_blocks, max_patterns)
    max_entropy = math.log2(max_possible_unique) if max_possible_unique > 1 else 1.0

    cov = {}
    cumsum = torch.cumsum(counts_sorted, dim=0)
    for k in top_ks:
        idx = min(k, counts_sorted.numel()) - 1
        cov[str(k)] = float(cumsum[idx].item()) / float(n_blocks) if idx >= 0 else 0.0

    return {
        "n_blocks": int(n_blocks),
        "block_size": int(b),
        "sign_invariant": bool(sign_invariant),
        "max_patterns": int(max_patterns),
        "n_unique": int(counts.numel()),
        "unique_ratio": float(counts.numel()) / float(max_possible_unique),
        "entropy_bits": entropy_bits,
        "norm_entropy": entropy_bits / max_entropy,
        "top_k_coverage": cov,
    }


@dataclass
class CodebookResult:
    motifs: torch.Tensor  # [K, B] in {-1, +1}
    indices: torch.Tensor  # [N] in [0, K-1]
    signs: torch.Tensor  # [N] in {-1, +1} (all +1 if unsigned)
    hamming_error: float  # fraction of bits mismatched in [0, 0.5]
    effective_bpw: float  # bits/weight including index (+ sign if sign_invariant)
    total_bpw: float  # effective_bpw + amortized library K*B / (N*B)
    active_motifs: int
    usage_entropy_norm: float

    def reconstruct(self) -> torch.Tensor:
        out = self.motifs[self.indices]
        return out * self.signs.unsqueeze(1)


@torch.no_grad()
def fit_binary_codebook(
    blocks: torch.Tensor,
    k: int,
    *,
    sign_invariant: bool = True,
    iters: int = 25,
    seed: int = 0,
    max_fit_blocks: int = 65536,
) -> CodebookResult:
    """Binary Hamming k-means (unsigned or sign-invariant ±m) on ±1 blocks.

    Maximizes sum of (abs) inner products <x_i, d_{c_i}>, which is exact
    Hamming distance minimization for ±1 vectors.
    """
    x = binarize_pm1(blocks)
    n_blocks, b = x.shape
    device = x.device
    k_eff = min(int(k), n_blocks)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Subsample for fitting only if huge, then assign ALL blocks at the end.
    if n_blocks > max_fit_blocks:
        sub_idx = torch.randperm(n_blocks, generator=gen)[:max_fit_blocks].to(device)
        x_fit = x[sub_idx]
    else:
        x_fit = x
    n_fit = x_fit.shape[0]

    # Farthest-first (k-means++ style) deterministic initialization in Hamming space
    first = int(torch.randint(0, n_fit, (1,), generator=gen).item())
    motifs = torch.empty((k_eff, b), device=device, dtype=torch.float32)
    motifs[0] = x_fit[first]
    if sign_invariant and motifs[0, 0] < 0:
        motifs[0] = -motifs[0]

    best_sim = (x_fit @ motifs[0]).abs() if sign_invariant else (x_fit @ motifs[0])
    for m in range(1, k_eff):
        # Pick block with minimum similarity (maximum Hamming distance) to existing motifs
        worst = int(torch.argmin(best_sim).item())
        cand = x_fit[worst]
        if sign_invariant and cand[0] < 0:
            cand = -cand
        motifs[m] = cand
        sim_m = (x_fit @ cand).abs() if sign_invariant else (x_fit @ cand)
        best_sim = torch.maximum(best_sim, sim_m)

    # Lloyd iterations in binary Hamming space
    prev_idx: Optional[torch.Tensor] = None
    for _ in range(iters):
        sims = x_fit @ motifs.t()  # [n_fit, k_eff]
        if sign_invariant:
            abs_sims = sims.abs()
            max_sim, idx = abs_sims.max(dim=1)
            raw = sims.gather(1, idx.unsqueeze(1)).squeeze(1)
            signs = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))
        else:
            max_sim, idx = sims.max(dim=1)
            signs = torch.ones(n_fit, device=device, dtype=torch.float32)

        if prev_idx is not None and torch.equal(idx, prev_idx):
            break
        prev_idx = idx

        # Accumulate sign-aligned sums per motif via scatter_add
        aligned = x_fit * signs.unsqueeze(1)
        sums = torch.zeros((k_eff, b), device=device, dtype=torch.float32)
        sums.index_add_(0, idx, aligned)
        counts = torch.bincount(idx, minlength=k_eff)

        # Re-seed any dead motifs from highest-error blocks
        dead = (counts == 0).nonzero(as_tuple=False).view(-1)
        new_motifs = torch.where(sums >= 0, torch.ones_like(sums), -torch.ones_like(sums))
        if dead.numel() > 0:
            _, worst_order = torch.sort(max_sim)
            for j, d_i in enumerate(dead.tolist()):
                pick = x_fit[worst_order[j % n_fit]]
                new_motifs[d_i] = pick
        if sign_invariant:
            neg0 = new_motifs[:, :1] < 0
            new_motifs = torch.where(neg0, -new_motifs, new_motifs)
        motifs = new_motifs

    # Final assignment on ALL blocks (chunked if very large to keep memory small)
    chunk = 65536
    idx_list = []
    sign_list = []
    mismatch_bits = 0.0
    for start in range(0, n_blocks, chunk):
        xc = x[start : start + chunk]
        sims = xc @ motifs.t()
        if sign_invariant:
            abs_sims = sims.abs()
            max_s, ic = abs_sims.max(dim=1)
            raw = sims.gather(1, ic.unsqueeze(1)).squeeze(1)
            sc = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))
        else:
            max_s, ic = sims.max(dim=1)
            sc = torch.ones(xc.shape[0], device=device, dtype=torch.float32)
        # For ±1 vectors of length B: hamming_dist = (B - dot) / 2
        mismatch_bits += float(((b - max_s) * 0.5).sum().item())
        idx_list.append(ic)
        sign_list.append(sc)

    indices = torch.cat(idx_list, dim=0)
    signs = torch.cat(sign_list, dim=0)
    hamming_err = mismatch_bits / float(n_blocks * b)

    counts_all = torch.bincount(indices, minlength=k_eff)
    active = int((counts_all > 0).sum().item())
    probs = counts_all[counts_all > 0].to(dtype=torch.float64) / float(n_blocks)
    u_ent = float(-(probs * torch.log2(probs.clamp_min(1e-30))).sum().item())
    u_norm = u_ent / math.log2(k_eff) if k_eff > 1 else 0.0

    bits_per_block = math.log2(max(1, k)) + (1.0 if sign_invariant else 0.0)
    effective_bpw = bits_per_block / float(b)
    total_bpw = effective_bpw + (float(k_eff * b) / float(n_blocks * b))

    return CodebookResult(
        motifs=motifs,
        indices=indices,
        signs=signs,
        hamming_error=hamming_err,
        effective_bpw=effective_bpw,
        total_bpw=total_bpw,
        active_motifs=active,
        usage_entropy_norm=u_norm,
    )


def random_pm1_like(w: torch.Tensor, *, seed: int = 1234) -> torch.Tensor:
    """IID Rademacher {-1, +1} null tensor with identical shape and device."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    bits = torch.randint(0, 2, w.shape, generator=gen, dtype=torch.int8)
    return (bits.to(device=w.device, dtype=torch.float32) * 2.0) - 1.0


def apply_random_bit_flips(
    w_pm1: torch.Tensor,
    flip_rate: float,
    *,
    seed: int = 999,
) -> torch.Tensor:
    """Flip an exact-expectation fraction ``flip_rate`` of ±1 entries uniformly."""
    if flip_rate <= 0.0:
        return w_pm1.clone()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    mask = torch.rand(w_pm1.shape, generator=gen, dtype=torch.float32).to(w_pm1.device) < flip_rate
    return torch.where(mask, -w_pm1, w_pm1)
