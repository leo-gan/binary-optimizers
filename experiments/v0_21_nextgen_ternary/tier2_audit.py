#!/usr/bin/env python3
"""Tier-2 Systems, Parity & Persistent Accounting Audit for paper_v021."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_20_lm_timr_v3.train import build_model_and_aux_opt as build_v20_model  # noqa: E402
from experiments.v0_21_nextgen_ternary.layers import UnifiedInt8AdafactorLinear  # noqa: E402
from experiments.v0_21_nextgen_ternary.model import SIZE_PRESETS, measure_lm_memory  # noqa: E402
from experiments.v0_21_nextgen_ternary.train import (  # noqa: E402
    build_model_and_aux_opt,
    pick_device,
    set_seed,
    train_step,
)

OUT_PATH = REPO_ROOT / "results" / "v0_21_nextgen_ternary" / "tier2" / "tier2_audit.json"


def _median_iqr(vals: list[float]) -> tuple[float, float]:
    med = float(statistics.median(vals))
    if len(vals) < 4:
        return round(med, 3), 0.0
    qs = statistics.quantiles(vals, n=4)
    return round(med, 3), round(qs[2] - qs[0], 3)


def _measure_component_breakdown(size: str, mode: str, device: torch.device) -> dict[str, Any]:
    if mode == "ternary_rms8bit":
        model, aux_opt = build_v20_model(
            size=size,
            mode="ternary_rms8bit",
            seq_len=512,
            lr_main=0.03,
            lr_aux=1e-3,
            grad_checkpoint=True,
            seed=42,
            device=device,
        )
        x = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
        aux_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, 256).float(), y.reshape(-1))
        loss.backward()
        aux_opt.step()
        opt_state = aux_opt.state
        block_mods = list(model.block_linears())
        n_lin = sum(m.num_connections() for m in block_mods)
        z_or_w_bytes = 0
        factor_bytes = 0
        alpha_bytes = 0
        alpha_opt_bytes = 0
        for m in block_mods:
            for name, b in m.named_buffers():
                nb = b.numel() * b.element_size()
                if name in ("w_q", "err_q"):
                    z_or_w_bytes += nb
                elif "scale" in name or "rms" in name or name == "step_count":
                    factor_bytes += nb
            for p in m.parameters():
                alpha_bytes += p.numel() * p.element_size()
                st = opt_state.get(p, {})
                alpha_opt_bytes += sum(v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor))
        block_param_ids = {id(p) for m in block_mods for p in m.parameters()}
        nonlin_param_bytes = 0
        nonlin_opt_bytes = 0
        for p in model.parameters():
            if id(p) not in block_param_ids:
                nonlin_param_bytes += p.numel() * p.element_size()
                st = opt_state.get(p, {})
                nonlin_opt_bytes += sum(v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor))
        linear_bytes = z_or_w_bytes + factor_bytes + alpha_bytes + alpha_opt_bytes
        nonlin_bytes = nonlin_param_bytes + nonlin_opt_bytes
        total_bytes = linear_bytes + nonlin_bytes
        n_total = n_lin + sum(p.numel() for p in model.parameters())
        mem = {
            "n_linear_params": int(n_lin),
            "n_total_params": int(n_total),
            "linear_persistent_bytes": int(linear_bytes),
            "persistent_bytes": int(total_bytes),
            "persistent_mib": round(total_bytes / 1048576.0, 3),
            "bytes_per_linear_param": round(linear_bytes / n_lin, 4),
            "total_bytes_per_param": round(total_bytes / n_total, 4),
            "z_or_w_bp": round(z_or_w_bytes / n_lin, 4),
            "factors_bp": round(factor_bytes / n_lin, 4),
            "alpha_bp": round(alpha_bytes / n_lin, 4),
            "alpha_opt_bp": round(alpha_opt_bytes / n_lin, 4),
            "linear_adamw_opt_bp": 0.0,
            "nonlinear_mib": round(nonlin_bytes / 1048576.0, 3),
            "nonlin_param_bytes": int(nonlin_param_bytes),
        }
    else:
        lr = 4e-4 if mode in ("bf16_adamw", "bf16_adafactor", "fp32_adafactor") else 0.03
        model, aux_opt = build_model_and_aux_opt(
            size=size,
            mode=mode,
            seq_len=512,
            lr_main=lr,
            lr_aux=1e-3,
            grad_checkpoint=True,
            use_triton=False,
            residual_depth_init=True,
            seed=42,
            device=device,
        )
        x = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (2, 16), device=device, dtype=torch.long)
        train_step(model, aux_opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
        base_mem = measure_lm_memory(model, aux_opt)
        opt_state = aux_opt.state
        block_mods = list(model.block_linears())
        n_lin = base_mem["n_linear_params"]
        z_or_w_bytes = 0
        factor_bytes = 0
        step_bytes = 0
        alpha_bytes = 0
        alpha_opt_bytes = 0
        linear_adamw_bytes = 0
        for mod in block_mods:
            if isinstance(mod, nn.Linear):
                z_or_w_bytes += mod.weight.numel() * mod.weight.element_size()
                st = opt_state.get(mod.weight, {})
                linear_adamw_bytes += sum(
                    v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor)
                )
            else:
                for name, b in mod.named_buffers():
                    nb = b.numel() * b.element_size()
                    if name in ("z_q", "w_bf16", "w_fp32"):
                        z_or_w_bytes += nb
                    elif name in ("r_fp32", "c_fp32"):
                        factor_bytes += nb
                    elif name == "step_count":
                        step_bytes += nb
                for p in mod.parameters():
                    alpha_bytes += p.numel() * p.element_size()
                    st = opt_state.get(p, {})
                    alpha_opt_bytes += sum(
                        v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor)
                    )
        block_param_ids = {id(p) for m in block_mods for p in m.parameters()}
        nonlin_param_bytes = 0
        nonlin_opt_bytes = 0
        for p in model.parameters():
            if id(p) not in block_param_ids:
                nonlin_param_bytes += p.numel() * p.element_size()
                st = opt_state.get(p, {})
                nonlin_opt_bytes += sum(
                    v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor)
                )
        nonlin_bytes = nonlin_param_bytes + nonlin_opt_bytes
        mem = {
            **base_mem,
            "z_or_w_bp": round(z_or_w_bytes / n_lin, 4),
            "factors_bp": round((factor_bytes + step_bytes) / n_lin, 4),
            "alpha_bp": round(alpha_bytes / n_lin, 4),
            "alpha_opt_bp": round(alpha_opt_bytes / n_lin, 4),
            "linear_adamw_opt_bp": round(linear_adamw_bytes / n_lin, 4),
            "nonlinear_mib": round(nonlin_bytes / 1048576.0, 3),
            "nonlin_param_bytes": int(nonlin_param_bytes),
        }

    d_model = SIZE_PRESETS[size]["d_model"]
    vocab32k_params = 2 * 32000 * d_model
    vocab256_params = 2 * 256 * d_model
    delta_nonlin_train = (vocab32k_params - vocab256_params) * 12
    proj_32k_train = mem["persistent_bytes"] + delta_nonlin_train

    nonlin_infer_32k = mem["nonlin_param_bytes"] - vocab256_params * 4 + vocab32k_params * 2
    n_lin = mem["n_linear_params"]
    is_ternary = mode in ("unified_adafactor_z15", "ternary_rms8bit")
    infer_packed_lin = int(round(n_lin * 0.20)) if is_ternary else (n_lin if mode == "int8_fixedpoint_z15" else n_lin * 2)
    infer_bf16_lin = n_lin * 2

    infer_32k_packed = infer_packed_lin + nonlin_infer_32k
    infer_32k_bf16 = infer_bf16_lin + nonlin_infer_32k
    infer_v256_packed = infer_packed_lin + (mem["nonlin_param_bytes"] - vocab256_params * 2)
    infer_v256_bf16 = infer_bf16_lin + (mem["nonlin_param_bytes"] - vocab256_params * 2)

    mem.update(
        {
            "size": size,
            "mode": mode,
            "v256_infer_bf16_mib": round(infer_v256_bf16 / 1048576.0, 2),
            "v256_infer_packed_mib": round(infer_v256_packed / 1048576.0, 2),
            "v256_timr_vs_bf16": round(mem["persistent_bytes"] / infer_v256_bf16, 2),
            "v256_timr_vs_packed": round(mem["persistent_bytes"] / infer_v256_packed, 2),
            "proj_32k_train_mib": round(proj_32k_train / 1048576.0, 2),
            "proj_32k_infer_bf16_mib": round(infer_32k_bf16 / 1048576.0, 2),
            "proj_32k_infer_packed_mib": round(infer_32k_packed / 1048576.0, 2),
            "proj_32k_timr_vs_bf16": round(proj_32k_train / infer_32k_bf16, 2),
            "proj_32k_timr_vs_packed": round(proj_32k_train / infer_32k_packed, 2),
        }
    )
    del model, aux_opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return mem


def audit_persistent_dual_denom(device: torch.device) -> list[dict[str, Any]]:
    modes = (
        "bf16_adamw",
        "bf16_adafactor",
        "fp32_adafactor",
        "ternary_rms8bit",
        "int8_fixedpoint_z15",
        "unified_adafactor_z15",
    )
    rows = []
    for size in ("small", "medium", "large"):
        for mode in modes:
            rows.append(_measure_component_breakdown(size, mode, device))
    return rows


def audit_interleaved_timings(device: torch.device) -> dict[str, Any]:
    """Round-robin interleaved step timing on medium across B in {4,8,16,32}."""
    configs = [
        ("bf16_adamw", "bf16_adamw", False, False, 4e-4),
        ("bf16_adafactor", "bf16_adafactor", False, False, 2e-3),
        ("unified_1b_triton", "unified_adafactor_z15", True, False, 0.03),
        ("unified_1b_triton_int8ckpt", "unified_adafactor_z15", True, True, 0.03),
    ]
    rows: list[dict[str, Any]] = []
    for bsz in (4, 8, 16, 32):
        set_seed(42)
        torch.cuda.empty_cache()
        models = {}
        x = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
        for label, mode, use_tri, int8_ckpt, lr in configs:
            m, opt = build_model_and_aux_opt(
                size="medium",
                mode=mode,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                grad_checkpoint=True,
                int8_checkpoint=int8_ckpt,
                use_triton=use_tri,
                residual_depth_init=True,
                seed=42,
                device=device,
            )
            models[label] = (m, opt, lr)
            for _ in range(3):
                train_step(m, opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
        torch.cuda.synchronize(device)

        per_step: dict[str, list[float]] = {cfg[0]: [] for cfg in configs}
        per_block: dict[str, list[float]] = {cfg[0]: [] for cfg in configs}
        n_cfg = len(configs)
        for rnd in range(5):
            rotated = configs[rnd % n_cfg :] + configs[: rnd % n_cfg]
            for label, _, _, _, lr in rotated:
                m, opt, lr = models[label]
                block_vals: list[float] = []
                for _ in range(3):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    train_step(m, opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
                    ev1.record()
                    torch.cuda.synchronize(device)
                    dt = float(ev0.elapsed_time(ev1))
                    per_step[label].append(dt)
                    block_vals.append(dt)
                per_block[label].append(float(statistics.median(block_vals)))

        adamw_med, _ = _median_iqr(per_step["bf16_adamw"])
        for label, _, _, _, _ in configs:
            med, iqr = _median_iqr(per_step[label])
            bmed, biqr = _median_iqr(per_block[label])
            rows.append(
                {
                    "batch_size": bsz,
                    "label": label,
                    "step_med_ms": med,
                    "step_iqr_ms": iqr,
                    "round_med_ms": bmed,
                    "round_iqr_ms": biqr,
                    "speed_ratio_vs_adamw": round(med / adamw_med, 3),
                    "tokens_per_sec": round((bsz * 512) / (med / 1000.0), 1),
                    "samples": [round(v, 3) for v in per_step[label]],
                }
            )
        del models, x, y
        gc.collect()
        torch.cuda.empty_cache()

    # Phase breakdown at B=8 and B=16
    phase_rows: list[dict[str, Any]] = []
    for bsz in (8, 16):
        set_seed(42)
        x = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
        y = torch.randint(0, 256, (bsz, 512), device=device, dtype=torch.long)
        for label, mode, use_tri, int8_ckpt, lr in configs:
            m, opt = build_model_and_aux_opt(
                size="medium",
                mode=mode,
                seq_len=512,
                lr_main=lr,
                lr_aux=1e-3,
                grad_checkpoint=True,
                int8_checkpoint=int8_ckpt,
                use_triton=use_tri,
                residual_depth_init=True,
                seed=42,
                device=device,
            )
            for _ in range(3):
                train_step(m, opt, x, y, lr_main_cur=lr, lr_aux_cur=1e-3, device=device)
            fwds, bwds, opts = [], [], []
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                e0.record()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = m(x)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
                e1.record()
                loss.backward()
                e2.record()
                if mode == "bf16_adamw":
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                m.clamp_alphas_(1e-4)
                e3.record()
                torch.cuda.synchronize(device)
                fwds.append(float(e0.elapsed_time(e1)))
                bwds.append(float(e1.elapsed_time(e2)))
                opts.append(float(e2.elapsed_time(e3)))
            f_m, _ = _median_iqr(fwds)
            b_m, _ = _median_iqr(bwds)
            o_m, _ = _median_iqr(opts)
            phase_rows.append(
                {
                    "batch_size": bsz,
                    "label": label,
                    "fwd_ms": f_m,
                    "bwd_plus_hook_ms": b_m,
                    "aux_opt_ms": o_m,
                    "sum_ms": round(f_m + b_m + o_m, 3),
                }
            )
            del m, opt
            gc.collect()
            torch.cuda.empty_cache()
        del x, y
    return {"interleaved_steps": rows, "phase_breakdown": phase_rows}


def audit_triton_parity_1000(device: torch.device) -> dict[str, Any]:
    """Detailed 1,000-step Triton-vs-PyTorch numerical divergence audit."""
    out: dict[str, Any] = {}
    for deterministic in (True, False):
        in_f, out_f, steps = 512, 512, 1000
        ref = UnifiedInt8AdafactorLinear(in_f, out_f, z_max=1.5, d_clip=1.0, seed=5).to(device)
        tri = UnifiedInt8AdafactorLinear(in_f, out_f, z_max=1.5, d_clip=1.0, seed=5).to(device)
        ref.use_triton = False
        tri.use_triton = True
        ref.deterministic_quant = deterministic
        tri.deterministic_quant = deterministic
        gen = torch.Generator(device="cpu").manual_seed(2026)

        max_zq_diff = 0
        first_div_step: int | None = None
        first_diff_r_step: int | None = None
        max_ga_diff = 0.0
        for step in range(1, steps + 1):
            progress = float(step - 1) / float(steps)
            lr_cur = 0.03 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
            ref.current_lr = lr_cur
            tri.current_lr = lr_cur

            x_bf16 = torch.randn((32, in_f), generator=gen, dtype=torch.bfloat16).to(device) * 0.25
            g_out_bf16 = torch.randn((32, out_f), generator=gen, dtype=torch.bfloat16).to(device) * 0.25
            gw_bf16 = torch.matmul(g_out_bf16.t(), x_bf16)

            a_abs = ref.alpha.detach().abs().to(dtype=torch.float32)
            a_sgn = torch.where(ref.alpha.detach() >= 0.0, 1.0, -1.0).to(dtype=torch.float32)
            w_ref = ref.unpack_bf16().to(dtype=torch.float32)
            ga_ref = (gw_bf16.to(dtype=torch.float32) * w_ref).sum(dim=1, keepdim=True) * a_sgn
            g_unit = gw_bf16.to(dtype=torch.float32) * a_abs

            if deterministic:
                ref.apply_ed_grad_(g_unit)
                ga_tri = tri.apply_triton_bf16_grad_(gw_bf16, tri.alpha, needs_alpha_grad=True)
            else:
                seed_step = 7777 + step
                torch.manual_seed(seed_step)
                torch.cuda.manual_seed_all(seed_step)
                random.seed(seed_step)
                ref.apply_ed_grad_(g_unit)
                random.seed(seed_step)
                ga_tri = tri.apply_triton_bf16_grad_(gw_bf16, tri.alpha, needs_alpha_grad=True)

            max_ga_diff = max(max_ga_diff, float((ga_ref - ga_tri).abs().max().item()))
            dz = int((ref.z_q.to(torch.int32) - tri.z_q.to(torch.int32)).abs().max().item())
            max_zq_diff = max(max_zq_diff, dz)
            if dz > 0 and first_div_step is None:
                first_div_step = step
            if first_diff_r_step is None and float((ref.r_fp32 - tri.r_fp32).abs().max().item()) > 1e-6:
                first_diff_r_step = step

        zq_diff_tensor = (ref.z_q.to(torch.int32) - tri.z_q.to(torch.int32)).abs()
        w_ref_final = ref.unpack_int8()
        w_tri_final = tri.unpack_int8()
        label = "deterministic" if deterministic else "stochastic_independent_rng"
        out[label] = {
            "shape": [out_f, in_f],
            "steps": steps,
            "max_abs_zq_diff_ever": int(max_zq_diff),
            "final_max_abs_zq_diff": int(zq_diff_tensor.max().item()),
            "final_frac_diff_zq": round(float((zq_diff_tensor > 0).float().mean().item()), 6),
            "final_frac_diff_zq_gt1": round(float((zq_diff_tensor > 1).float().mean().item()), 6),
            "final_frac_diff_w": round(float((w_ref_final != w_tri_final).float().mean().item()), 6),
            "first_div_step_zq": first_div_step,
            "first_div_step_r_gt1e6": first_diff_r_step,
            "max_abs_r_diff": float((ref.r_fp32 - tri.r_fp32).abs().max().item()),
            "max_abs_c_diff": float((ref.c_fp32 - tri.c_fp32).abs().max().item()),
            "max_abs_ga_diff": round(max_ga_diff, 6),
            "ref_sat_frac": round(ref.saturation_fraction(), 5),
            "tri_sat_frac": round(tri.saturation_fraction(), 5),
        }
        del ref, tri
        gc.collect()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT_PATH)
    args = p.parse_args()

    device = pick_device("auto")
    results = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "pytorch_version": torch.__version__,
        "persistent_accounting_dual_denom": audit_persistent_dual_denom(device),
        "timings": audit_interleaved_timings(device),
        "triton_parity_1000": audit_triton_parity_1000(device),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved Tier-2 audit to {args.out}")


if __name__ == "__main__":
    main()
