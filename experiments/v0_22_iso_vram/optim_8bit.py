"""Self-contained blockwise 8-bit AdamW optimizer (no bitsandbytes dependency).

Persistent state for 2D/matrix parameters (with numel >= block_size):
  - FP32 master weight: 4.00 B/p
  - Signed int8 first moment m_q + fp32 block scale: 1.00 + 4/block_size B/p
  - Unsigned uint8 sqrt(second moment) v_sqrt_q + fp32 block scale: 1.00 + 4/block_size B/p
At block_size=256 this totals 6.03125 B/p (vs. 12.00 B/p for FP32 AdamW),
stepped per-parameter in bounded chunks so FP32 temporaries stay <= ~16 MiB
and no multi-tensor `foreach` buffers are allocated.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


class BlockwiseAdamW8bit(Optimizer):
    """Memory-efficient AdamW with FP32 weights and blockwise 8-bit (m, sqrt(v)) states."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = 256,
        chunk_blocks: int = 4096,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if chunk_blocks <= 0:
            raise ValueError(f"chunk_blocks must be positive, got {chunk_blocks}")

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            block_size=int(block_size),
            chunk_blocks=int(chunk_blocks),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            wd: float = group["weight_decay"]
            block_size: int = group["block_size"]
            chunk_blocks: int = group["chunk_blocks"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if grad.is_sparse:
                    raise RuntimeError("BlockwiseAdamW8bit does not support sparse gradients")

                state = self.state[p]
                use_8bit = p.ndim >= 2 and p.numel() >= block_size

                if len(state) == 0:
                    state["step"] = 0
                    if use_8bit:
                        numel = p.numel()
                        n_blocks = (numel + block_size - 1) // block_size
                        state["m_q"] = torch.zeros(numel, dtype=torch.int8, device=p.device)
                        state["m_scale"] = torch.ones(n_blocks, dtype=torch.float32, device=p.device)
                        state["v_sqrt_q"] = torch.zeros(numel, dtype=torch.uint8, device=p.device)
                        state["v_sqrt_scale"] = torch.ones(
                            n_blocks, dtype=torch.float32, device=p.device
                        )
                    else:
                        state["exp_avg"] = torch.zeros(
                            p.shape, dtype=torch.float32, device=p.device
                        )
                        state["exp_avg_sq"] = torch.zeros(
                            p.shape, dtype=torch.float32, device=p.device
                        )

                state["step"] += 1
                step: int = state["step"]
                step_size = lr / (1.0 - beta1**step)
                inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - beta2**step)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if not use_8bit:
                    g_fp32 = grad.to(dtype=torch.float32)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().mul_(inv_bc2_sqrt).add_(eps)
                    if p.dtype == torch.float32:
                        p.addcdiv_(exp_avg, denom, value=-step_size)
                    else:
                        p.copy_(p.to(dtype=torch.float32).addcdiv_(exp_avg, denom, value=-step_size).to(p.dtype))
                    continue

                numel = p.numel()
                n_blocks = (numel + block_size - 1) // block_size
                m_q_all: torch.Tensor = state["m_q"]
                m_sc_all: torch.Tensor = state["m_scale"]
                v_q_all: torch.Tensor = state["v_sqrt_q"]
                v_sc_all: torch.Tensor = state["v_sqrt_scale"]

                p_flat = p.reshape(-1)
                g_flat = grad.reshape(-1)
                p_is_fp32 = p.dtype == torch.float32

                for b0 in range(0, n_blocks, chunk_blocks):
                    b1 = min(n_blocks, b0 + chunk_blocks)
                    nb = b1 - b0
                    s = b0 * block_size
                    e = min(numel, b1 * block_size)
                    valid = e - s
                    full_len = nb * block_size

                    g_slice = g_flat[s:e].to(dtype=torch.float32)
                    m_q_slice = m_q_all[s:e]
                    v_q_slice = v_q_all[s:e]
                    m_sc_slice = m_sc_all[b0:b1]
                    v_sc_slice = v_sc_all[b0:b1]

                    if valid == full_len:
                        g_blk = g_slice.view(nb, block_size)
                        m_blk = m_q_slice.view(nb, block_size).to(dtype=torch.float32).mul_(
                            m_sc_slice.unsqueeze(1)
                        )
                        v_sqrt_blk = v_q_slice.view(nb, block_size).to(dtype=torch.float32).mul_(
                            v_sc_slice.unsqueeze(1)
                        )
                    else:
                        pad = full_len - valid
                        g_blk = torch.nn.functional.pad(g_slice, (0, pad)).view(nb, block_size)
                        m_blk = (
                            torch.nn.functional.pad(m_q_slice.to(dtype=torch.float32), (0, pad))
                            .view(nb, block_size)
                            .mul_(m_sc_slice.unsqueeze(1))
                        )
                        v_sqrt_blk = (
                            torch.nn.functional.pad(v_q_slice.to(dtype=torch.float32), (0, pad))
                            .view(nb, block_size)
                            .mul_(v_sc_slice.unsqueeze(1))
                        )

                    m_blk.mul_(beta1).add_(g_blk, alpha=1.0 - beta1)
                    v_blk = v_sqrt_blk.square_().mul_(beta2).addcmul_(g_blk, g_blk, value=1.0 - beta2)
                    v_sqrt_new = v_blk.clamp_min_(0.0).sqrt_()
                    denom = v_sqrt_new.mul(inv_bc2_sqrt).add_(eps)

                    if valid == full_len and p_is_fp32:
                        p_flat[s:e].view(nb, block_size).addcdiv_(m_blk, denom, value=-step_size)
                    else:
                        p_slice = p_flat[s:e].to(dtype=torch.float32)
                        upd = (m_blk / denom).reshape(-1)[:valid]
                        p_slice.add_(upd, alpha=-step_size)
                        p_flat[s:e].copy_(p_slice if p_is_fp32 else p_slice.to(dtype=p.dtype))

                    m_sc_new = m_blk.abs().amax(dim=1).clamp_min_(1e-12) / 127.0
                    m_sc_slice.copy_(m_sc_new)
                    m_q_new = (m_blk / m_sc_new.unsqueeze(1)).round_().clamp_(-127.0, 127.0).to(
                        dtype=torch.int8
                    )
                    m_q_slice.copy_(m_q_new.reshape(-1)[:valid])

                    v_sc_new = v_sqrt_new.amax(dim=1).clamp_min_(1e-12) / 255.0
                    v_sc_slice.copy_(v_sc_new)
                    v_q_new = (
                        (v_sqrt_new / v_sc_new.unsqueeze(1)).round_().clamp_(0.0, 255.0).to(
                            dtype=torch.uint8
                        )
                    )
                    v_q_slice.copy_(v_q_new.reshape(-1)[:valid])

        return loss
