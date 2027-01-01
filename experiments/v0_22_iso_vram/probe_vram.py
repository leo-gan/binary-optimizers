#!/usr/bin/env python3
"""Phase 0 Empirical GPU-Memory & Step-Speed Prober for v0.22 Iso-VRAM scaling study.

Usage:
    flock /tmp/rtx_a2000.lock .venv/bin/python experiments/v0_22_iso_vram/probe_vram.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v0_22_iso_vram.model import (  # noqa: E402
    IsoVRAMGPTConfig,
    build_iso_vram_model,
    make_geometry_ladder,
    measure_iso_vram_memory,
)

RESULTS_DIR = REPO_ROOT / "results" / "v0_22_iso_vram"
OUT_JSON = RESULTS_DIR / "rev2_phase1_vram_probe.json"
OUT_MD = RESULTS_DIR / "REV2_PHASE1_VRAM_MAP.md"


def query_nvidia_smi_proc_mib() -> float | None:
    """Query process-level GPU memory (MiB) via nvidia-smi for the current PID."""
    pid = os.getpid()
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return float(parts[1])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def get_host_mem_available_mib() -> float:
    """Read Linux MemAvailable in MiB."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 16384.0


def estimate_cpu_init_mib(mode: str, n_linear_params: int, vocab_size: int, d_model: int) -> float:
    """Conservative upper bound on CPU RAM required during sequential layer init before .to(cuda)."""
    if mode in ("bf16_adamw", "ternary_ste_adamw", "bf16_adam8bit"):
        w_bytes = n_linear_params * 4.0
    elif mode == "bf16_adafactor":
        w_bytes = n_linear_params * 2.0
    else:
        w_bytes = n_linear_params * 1.05
    emb_bytes = vocab_size * d_model * 8.0
    # Add 1024 MiB headroom for Python/PyTorch/CUDA host allocations and one FP32 layer temp.
    return (w_bytes + emb_bytes) / (1024.0 * 1024.0) + 1024.0


def run_worker(args: argparse.Namespace) -> int:
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats(device)

    lr_main = 0.03 if args.mode in ("unified_1b", "hybrid_u1b_emb8bit") else 4e-4
    block_beta2 = (
        0.95 ** (1.0 / float(args.micro_steps))
        if (args.micro_beta2_scale and args.micro_steps > 1)
        else 0.95
    )
    try:
        cfg = IsoVRAMGPTConfig(
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            mode=args.mode,
            block_beta2=block_beta2,
            grad_checkpoint=True,
            int8_checkpoint=bool(args.int8_checkpoint),
            use_triton=True,
            residual_depth_init=True,
            tied_emb=bool(args.tied_emb),
            tied_adafactor_emb=bool(args.tied_adafactor_emb),
            seed=42,
        )
        model, aux_opt = build_iso_vram_model(cfg, lr_main=lr_main, lr_aux=1e-3, device=device)
        model.train()

        x = torch.randint(0, args.vocab_size, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, args.vocab_size, (args.batch_size, args.seq_len), device=device)

        def do_macro_step() -> None:
            aux_opt.zero_grad(set_to_none=True)
            k_micro = args.micro_steps
            if args.mode in ("unified_1b", "bf16_adafactor", "hybrid_u1b_emb8bit"):
                model.set_layer_lr(lr_main / k_micro)
            for _ in range(k_micro):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = (
                        F.cross_entropy(logits.reshape(-1, args.vocab_size).float(), y.reshape(-1))
                        / k_micro
                    )
                loss.backward()
                del logits, loss
            if args.mode in ("bf16_adamw", "ternary_ste_adamw", "bf16_adam8bit", "hybrid_u1b_emb8bit"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            aux_opt.step()

        # Step 0: warmup, JIT Triton kernels, and trigger lazy AdamW state allocation.
        do_macro_step()
        torch.cuda.synchronize(device)

        step_times_ms: list[float] = []
        for _ in range(3):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            do_macro_step()
            end_ev.record()
            torch.cuda.synchronize(device)
            step_times_ms.append(float(start_ev.elapsed_time(end_ev)))

        step_times_ms.sort()
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
        nvml_proc_mib = query_nvidia_smi_proc_mib()
        mem_info = measure_iso_vram_memory(model, aux_opt)
        non_pers_alloc_mib = peak_alloc_mib - mem_info["persistent_mib"]
        cuda_ctx_mib = (nvml_proc_mib - peak_reserved_mib) if nvml_proc_mib is not None else None

        payload: dict[str, Any] = {
            "status": "ok",
            "mode": args.mode,
            "n_layers": args.n_layers,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "batch_size": args.batch_size,
            "micro_steps": args.micro_steps,
            "seq_len": args.seq_len,
            "vocab_size": args.vocab_size,
            "block_beta2": round(block_beta2, 6),
            "micro_beta2_scale": bool(args.micro_beta2_scale),
            "int8_checkpoint": bool(args.int8_checkpoint),
            "tied_emb": bool(args.tied_emb),
            "tied_adafactor_emb": bool(args.tied_adafactor_emb),
            "peak_alloc_mib": round(peak_alloc_mib, 2),
            "peak_reserved_mib": round(peak_reserved_mib, 2),
            "nvml_proc_mib": round(nvml_proc_mib, 2) if nvml_proc_mib is not None else None,
            "non_persistent_alloc_mib": round(non_pers_alloc_mib, 2),
            "cuda_context_mib": round(cuda_ctx_mib, 2) if cuda_ctx_mib is not None else None,
            "step_ms_median": round(step_times_ms[1], 2),
            "step_ms_all": [round(t, 2) for t in step_times_ms],
            **mem_info,
        }
        print(json.dumps(payload), flush=True)
        return 0
    except torch.cuda.OutOfMemoryError as exc:
        print(json.dumps({"status": "oom", "reason": str(exc).splitlines()[0][:200]}), flush=True)
        return 0
    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower() or "cublas" in msg.lower() and "alloc" in msg.lower():
            print(json.dumps({"status": "oom", "reason": msg.splitlines()[0][:200]}), flush=True)
            return 0
        print(json.dumps({"status": "error", "reason": msg.splitlines()[0][:300]}), flush=True)
        return 1


def define_arms() -> list[dict[str, Any]]:
    return [
        # Byte-level enwik8 (V=256), ALL with INT8-ckpt fairly and fused AdamW / 8-bit AdamW
        {
            "name": "bf16_adamw",
            "label": "BF16 + AdamW fused (B=8, INT8-ckpt)",
            "mode": "bf16_adamw",
            "batch_size": 8,
            "micro_steps": 1,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        {
            "name": "ternary_ste_adamw",
            "label": "Ternary STE + AdamW fused (B=8, INT8-ckpt)",
            "mode": "ternary_ste_adamw",
            "batch_size": 8,
            "micro_steps": 1,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        {
            "name": "bf16_adam8bit",
            "label": "BF16 + 8-bit AdamW (B=8, INT8-ckpt)",
            "mode": "bf16_adam8bit",
            "batch_size": 8,
            "micro_steps": 1,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        {
            "name": "bf16_adafactor",
            "label": "BF16 + Adafactor + SR (B=8, INT8-ckpt)",
            "mode": "bf16_adafactor",
            "batch_size": 8,
            "micro_steps": 1,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        {
            "name": "unified_1b",
            "label": "Unified-1B + Triton (B=8, INT8-ckpt)",
            "mode": "unified_1b",
            "batch_size": 8,
            "micro_steps": 1,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        {
            "name": "unified_1b_micro2",
            "label": "Unified-1B + Triton (B_micro=2x4, beta2^(1/4), INT8-ckpt)",
            "mode": "unified_1b",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 256,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": True,
            "caps_mib": [640, 1024, 2048, 4096, 7300],
        },
        # Realistic LLM vocabulary check (V=32,000, ALL tied and B_micro=2x4 fairly)
        {
            "name": "v32k_bf16_adamw_tied",
            "label": "V=32k BF16 + AdamW fused (B_micro=2x4, tied, INT8-ckpt)",
            "mode": "bf16_adamw",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [850, 7300],
        },
        {
            "name": "v32k_ternary_ste_tied",
            "label": "V=32k Ternary STE + AdamW fused (B_micro=2x4, tied, INT8-ckpt)",
            "mode": "ternary_ste_adamw",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [850, 7300],
        },
        {
            "name": "v32k_bf16_adam8bit_tied",
            "label": "V=32k BF16 + 8-bit AdamW (B_micro=2x4, tied, INT8-ckpt)",
            "mode": "bf16_adam8bit",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": False,
            "caps_mib": [850, 7300],
        },
        {
            "name": "v32k_bf16_adafactor_tied",
            "label": "V=32k BF16 + AF + SR (B_micro=2x4, tied-AF, beta2^(1/4))",
            "mode": "bf16_adafactor",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "micro_beta2_scale": True,
            "caps_mib": [850, 7300],
        },
        {
            "name": "v32k_unified_1b_tied",
            "label": "V=32k Unified-1B (B_micro=2x4, tied-AF, beta2^(1/4))",
            "mode": "unified_1b",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": False,
            "tied_adafactor_emb": True,
            "micro_beta2_scale": True,
            "caps_mib": [850, 7300],
        },
        {
            "name": "v32k_hybrid_u1b_emb8bit",
            "label": "V=32k Hybrid U1B + 8-bit AdamW emb (B_micro=2x4, tied, beta2^(1/4))",
            "mode": "hybrid_u1b_emb8bit",
            "batch_size": 2,
            "micro_steps": 4,
            "seq_len": 512,
            "vocab_size": 32000,
            "int8_checkpoint": True,
            "tied_emb": True,
            "tied_adafactor_emb": False,
            "micro_beta2_scale": True,
            "caps_mib": [850, 7300],
        },
    ]


def effective_mem_mib(res: dict[str, Any], *, require_nvml: bool = False) -> tuple[float, bool]:
    """Return (measured_mib, used_nvml_flag)."""
    if res.get("nvml_proc_mib") is not None:
        return float(res["nvml_proc_mib"]), True
    if require_nvml:
        raise RuntimeError(
            "Host NVML RSS unavailable (nvml_proc_mib is None) with --require-nvml enabled. "
            "Run outside PID-namespaced sandbox so nvidia-smi can read process RSS."
        )
    return float(res["peak_reserved_mib"]) + 160.0, False


def render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase 0 Empirical GPU-Memory & Speed Map (`v0_22_iso_vram`)",
        "",
        f"- **GPU:** {data['gpu']}",
        f"- **PyTorch / Triton:** `{data['torch']}` / `{data['triton']}`",
        f"- **Allocator:** `PYTORCH_CUDA_ALLOC_CONF={data['alloc_conf']}`",
        f"- **Strict host NVML:** `{data.get('require_nvml', False)}`",
        f"- **Probe protocol:** Fresh subprocess per `(arm, rung)`, 1 warmup + 3 CUDA-event timed macro-steps, `grad_checkpoint=True`, `seq_len=512`.",
        "",
    ]

    def fmt_params(n: int) -> str:
        if n >= 1_000_000_000:
            return f"{n / 1e9:.2f}B"
        return f"{n / 1e6:.1f}M"

    def add_table(title: str, arm_names: list[str], caps: list[int]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Cap (MiB) | Method | Geom (`L/d/H`) | Lin / Tot | Lin / Emb / Non-P (MiB) | Alloc (MiB) | Resv (MiB) | NVML (MiB) | First Fail | ms/step |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|---:|")
        for cap in caps:
            for name in arm_names:
                fit = data["best_fits"].get(name, {}).get(str(cap))
                fail = data.get("first_failing", {}).get(name, {}).get(str(cap))
                if fit is None:
                    fail_s = f"{fail['n_layers']}/{fail['d_model']} ({fail.get('nvml_proc_mib') or fail.get('status')})" if fail else "—"
                    lines.append(f"| {cap} | `{name}` | *no fit* | — | — | — | — | — | {fail_s} | — |")
                    continue
                geom = f"{fit['n_layers']}/{fit['d_model']}/{fit['n_heads']}"
                nvml_str = f"{fit['nvml_proc_mib']:.0f}" if fit.get("nvml_proc_mib") is not None else "n/a*"
                lin_mib = fit.get("linear_persistent_mib", 0.0)
                emb_mib = fit.get("embedding_persistent_mib", 0.0)
                non_p = fit.get("non_persistent_alloc_mib", fit["peak_alloc_mib"] - fit["persistent_mib"])
                if fail is None:
                    fail_s = "top"
                elif fail.get("status") == "ok":
                    fm = fail.get("nvml_proc_mib")
                    fail_s = f"{fail['n_layers']}/{fail['d_model']} ({fm:.0f}M)" if fm is not None else f"{fail['n_layers']}/{fail['d_model']}"
                else:
                    fail_s = f"{fail['n_layers']}/{fail['d_model']} ({fail.get('status')})"
                lines.append(
                    f"| {cap} | `{name}` | `{geom}` | **{fmt_params(fit['n_linear_params'])}** / {fmt_params(fit['n_total_params'])} | "
                    f"{lin_mib:.1f} / {emb_mib:.1f} / {non_p:.1f} | "
                    f"{fit['peak_alloc_mib']:.1f} | {fit['peak_reserved_mib']:.1f} | {nvml_str} | "
                    f"{fail_s} | {fit['step_ms_median']:.1f} |"
                )
        lines.append("")

    add_table(
        "1. Byte-Level `enwik8` (`V=256`) Max-Fitting Training Capacity",
        [
            "bf16_adamw",
            "ternary_ste_adamw",
            "bf16_adam8bit",
            "bf16_adafactor",
            "unified_1b",
            "unified_1b_micro2",
        ],
        [640, 1024, 2048, 4096, 7300],
    )
    add_table(
        "2. Subword LLM Vocabulary (`V=32,000`, all tied, `B_micro=2x4`)",
        [
            "v32k_bf16_adamw_tied",
            "v32k_ternary_ste_tied",
            "v32k_bf16_adam8bit_tied",
            "v32k_bf16_adafactor_tied",
            "v32k_unified_1b_tied",
            "v32k_hybrid_u1b_emb8bit",
        ],
        [850, 7300],
    )
    # 3-Tier Capacity Multiplier Summary
    def _mult(a: dict[str, Any] | None, b: dict[str, Any] | None, key: str) -> str:
        if not a or not b or not b.get(key):
            return "—"
        return f"{float(a[key]) / float(b[key]):.2f}×"

    def add_mult_table(title: str, base_arm: str, arm_names: list[str], caps: list[int]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Cap (MiB) | Method | Lin Params | vs. `AdamW` (lin) | vs. `AF+SR` (lin) | Tot Params | vs. `AdamW` (tot) | vs. `AF+SR` (tot) |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        af_key = "bf16_adafactor" if base_arm == "bf16_adamw" else "v32k_bf16_adafactor_tied"
        for cap in caps:
            base_fit = data["best_fits"].get(base_arm, {}).get(str(cap))
            af_fit = data["best_fits"].get(af_key, {}).get(str(cap))
            for name in arm_names:
                fit = data["best_fits"].get(name, {}).get(str(cap))
                if fit is None:
                    lines.append(f"| {cap} | `{name}` | *no fit* | — | — | — | — | — |")
                    continue
                lines.append(
                    f"| {cap} | `{name}` | {fmt_params(fit['n_linear_params'])} | "
                    f"{_mult(fit, base_fit, 'n_linear_params')} | {_mult(fit, af_fit, 'n_linear_params')} | "
                    f"{fmt_params(fit['n_total_params'])} | "
                    f"{_mult(fit, base_fit, 'n_total_params')} | {_mult(fit, af_fit, 'n_total_params')} |"
                )
        lines.append("")

    add_mult_table(
        "3. 3-Tier Capacity Multiplier Summary (`V=256`)",
        "bf16_adamw",
        ["bf16_adamw", "ternary_ste_adamw", "bf16_adam8bit", "bf16_adafactor", "unified_1b", "unified_1b_micro2"],
        [640, 1024, 7300],
    )
    add_mult_table(
        "4. 3-Tier Capacity Multiplier Summary (`V=32,000`, all tied, `B_micro=2x4`)",
        "v32k_bf16_adamw_tied",
        [
            "v32k_bf16_adamw_tied",
            "v32k_ternary_ste_tied",
            "v32k_bf16_adam8bit_tied",
            "v32k_bf16_adafactor_tied",
            "v32k_unified_1b_tied",
            "v32k_hybrid_u1b_emb8bit",
        ],
        [850, 7300],
    )

    # CUDA context overhead summary across all successful probes
    ctx_deltas = [
        float(v["nvml_proc_mib"]) - float(v["peak_reserved_mib"])
        for v in data.get("cache", {}).values()
        if isinstance(v, dict)
        and v.get("status") == "ok"
        and v.get("nvml_proc_mib") is not None
        and v.get("peak_reserved_mib") is not None
    ]
    if ctx_deltas:
        import statistics

        lines.append("## 5. CUDA Context Overhead (`NVML RSS - Peak Reserved`)")
        lines.append("")
        lines.append(f"- **Measured probes:** `{len(ctx_deltas)}`")
        lines.append(f"- **Min:** `{min(ctx_deltas):+.1f} MiB`")
        lines.append(f"- **Median:** `{statistics.median(ctx_deltas):+.1f} MiB`")
        lines.append(f"- **Max:** `{max(ctx_deltas):+.1f} MiB`")
        lines.append("")

    lines.append(
        "*`n/a*` indicates NVML PID lookup returned empty and `--require-nvml` was not set.*"
    )
    lines.append("")
    return "\n".join(lines)


def run_controller(args: argparse.Namespace) -> int:
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    ladder = make_geometry_ladder()
    arms = define_arms()

    if args.only_arms:
        wanted = {x.strip() for x in args.only_arms.split(",") if x.strip()}
        arms = [a for a in arms if a["name"] in wanted]

    cache: dict[str, dict[str, Any]] = {}
    if out_json.exists() and not args.no_cache:
        try:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            cache = old.get("cache", {})
        except (OSError, json.JSONDecodeError):
            cache = {}

    alloc_conf = "expandable_segments:True"
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf

    def probe_rung(arm: dict[str, Any], idx: int) -> dict[str, Any]:
        row = ladder[idx]
        key = f"{arm['name']}::{row['n_layers']}L_d{row['d_model']}_h{row['n_heads']}"
        if key in cache and cache[key].get("status") in ("ok", "oom", "host_ram_skip"):
            return {**row, **cache[key]}
        avail_mib = get_host_mem_available_mib()
        need_mib = estimate_cpu_init_mib(
            arm["mode"], row["n_linear_params"], arm["vocab_size"], row["d_model"]
        )
        if need_mib > avail_mib - 1024.0:
            res: dict[str, Any] = {
                "status": "host_ram_skip",
                "reason": f"need ~{need_mib:.0f} MiB host RAM, avail {avail_mib:.0f} MiB",
                **row,
            }
            cache[key] = res
            return res

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--mode",
            arm["mode"],
            "--n-layers",
            str(row["n_layers"]),
            "--d-model",
            str(row["d_model"]),
            "--n-heads",
            str(row["n_heads"]),
            "--batch-size",
            str(arm["batch_size"]),
            "--micro-steps",
            str(arm["micro_steps"]),
            "--seq-len",
            str(arm["seq_len"]),
            "--vocab-size",
            str(arm["vocab_size"]),
        ]
        if arm["int8_checkpoint"]:
            cmd.append("--int8-checkpoint")
        if arm.get("tied_emb"):
            cmd.append("--tied-emb")
        if arm["tied_adafactor_emb"]:
            cmd.append("--tied-adafactor-emb")
        if arm.get("micro_beta2_scale"):
            cmd.append("--micro-beta2-scale")

        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout_s,
                check=False,
            )
            wall_s = time.time() - t0
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            if not lines:
                res = {
                    "status": "error",
                    "reason": (proc.stderr or proc.stdout)[-400:].strip(),
                    "returncode": proc.returncode,
                    **row,
                }
            else:
                res = {**row, **json.loads(lines[-1])}
                res["probe_wall_s"] = round(wall_s, 1)
        except subprocess.TimeoutExpired:
            res = {"status": "timeout", "reason": f"exceeded {args.timeout_s}s", **row}

        print(
            f"  [{arm['name']}] idx={idx:02d} {row['n_layers']}L/d{row['d_model']} "
            f"({row['n_linear_params']/1e6:7.1f}M) -> {res['status']}"
            + (
                f" nvml={res.get('nvml_proc_mib')} alloc={res.get('peak_alloc_mib')} "
                f"ms={res.get('step_ms_median')}"
                if res["status"] == "ok"
                else f" ({res.get('reason', '')[:80]})"
            ),
            flush=True,
        )
        cache[key] = res
        return res

    import triton

    best_fits: dict[str, dict[str, Any]] = {}
    first_failing: dict[str, dict[str, Any]] = {}
    if out_json.exists() and not args.no_cache and args.only_arms:
        try:
            old_data = json.loads(out_json.read_text(encoding="utf-8"))
            best_fits = old_data.get("best_fits", {})
            first_failing = old_data.get("first_failing", {})
        except (OSError, json.JSONDecodeError):
            best_fits = {}
            first_failing = {}

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"

    def save_snapshot() -> None:
        payload: dict[str, Any] = {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "triton": triton.__version__,
            "alloc_conf": alloc_conf,
            "require_nvml": bool(args.require_nvml),
            "arms": arms,
            "best_fits": best_fits,
            "first_failing": first_failing,
            "cache": cache,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out_md.write_text(render_markdown(payload), encoding="utf-8")

    for arm in arms:
        name = arm["name"]
        print(f"\n=== Probing arm: {arm['label']} ===", flush=True)
        best_fits[name] = {}
        first_failing[name] = {}
        # Binary search each cap in ascending order, carrying upper/lower bounds from previous cap.
        prev_best = 0
        for cap in sorted(arm["caps_mib"]):
            lo = prev_best
            hi = len(ladder) - 1
            best_res: dict[str, Any] | None = None

            # Quick check lower bound first
            r_lo = probe_rung(arm, lo)
            if r_lo["status"] == "ok":
                m_lo, _ = effective_mem_mib(r_lo, require_nvml=args.require_nvml)
                if m_lo <= cap:
                    best_res = r_lo
                    lo_search = lo + 1
                else:
                    best_fits[name][str(cap)] = None
                    first_failing[name][str(cap)] = r_lo
                    save_snapshot()
                    continue
            else:
                best_fits[name][str(cap)] = None
                first_failing[name][str(cap)] = r_lo
                save_snapshot()
                continue

            best_idx = lo
            hi_search = hi
            while lo_search <= hi_search:
                mid = (lo_search + hi_search) // 2
                res = probe_rung(arm, mid)
                if res["status"] == "ok":
                    m_mid, _ = effective_mem_mib(res, require_nvml=args.require_nvml)
                    if m_mid <= cap:
                        best_res = res
                        best_idx = mid
                        lo_search = mid + 1
                    else:
                        hi_search = mid - 1
                elif res["status"] in ("oom", "host_ram_skip", "timeout"):
                    hi_search = mid - 1
                else:
                    print(f"    WARNING: error at idx={mid}, treating as non-fit", flush=True)
                    hi_search = mid - 1

            best_fits[name][str(cap)] = best_res
            fail_res = probe_rung(arm, best_idx + 1) if (best_idx + 1 < len(ladder)) else None
            first_failing[name][str(cap)] = fail_res
            prev_best = best_idx
            if best_res is not None:
                print(
                    f"  => CAP {cap} MiB BEST: {best_res['n_layers']}L/d{best_res['d_model']} "
                    f"({best_res['n_linear_params']/1e6:.1f}M) nvml={best_res.get('nvml_proc_mib')} "
                    f"alloc={best_res['peak_alloc_mib']} ms={best_res['step_ms_median']}",
                    flush=True,
                )
            save_snapshot()

    save_snapshot()
    print(f"\nSaved:\n  {out_json}\n  {out_md}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 0 VRAM & Speed Prober (v0.22)")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--mode", type=str, default="unified_1b")
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-steps", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--int8-checkpoint", action="store_true")
    p.add_argument("--tied-emb", action="store_true")
    p.add_argument("--tied-adafactor-emb", action="store_true")
    p.add_argument("--micro-beta2-scale", action="store_true")
    p.add_argument("--require-nvml", action="store_true")
    p.add_argument("--out-json", type=Path, default=OUT_JSON)
    p.add_argument("--out-md", type=Path, default=OUT_MD)
    p.add_argument("--timeout-s", type=int, default=240)
    p.add_argument("--only-arms", type=str, default="")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    raise SystemExit(run_worker(ns) if ns.worker else run_controller(ns))
