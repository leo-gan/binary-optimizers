"""Unit and CUDA Triton parity tests for v0.22 Iso-VRAM modules."""

from __future__ import annotations

import pytest
import torch

from experiments.v0_21_nextgen_ternary.layers import BF16AdafactorLinear
from experiments.v0_22_iso_vram.layers import (
    BF16AdafactorTritonLinear,
    TernarySTEAdamWLinear,
    TiedBF16AdafactorEmbedding,
    stochastic_round_bf16_i32,
)
from experiments.v0_22_iso_vram.model import (
    IsoVRAMGPTConfig,
    build_iso_vram_model,
    make_geometry_ladder,
    measure_iso_vram_memory,
)


def test_ternary_ste_adamw_linear() -> None:
    torch.manual_seed(0)
    layer = TernarySTEAdamWLinear(64, 32, init_std=0.02, seed=7)
    w_q, alpha = layer._quantize_ternary()
    uniq = set(w_q.unique().tolist())
    assert uniq.issubset({-1.0, 0.0, 1.0})
    assert (alpha > 0).all()

    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, betas=(0.9, 0.95))
    x = torch.randn(2, 16, 64)
    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    opt.step()

    w_bytes = layer.weight.numel() * layer.weight.element_size()
    opt_bytes = sum(
        v.numel() * v.element_size()
        for st in opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    assert (w_bytes + opt_bytes) / layer.weight.numel() == pytest.approx(12.0, abs=0.01)


def test_bf16_adafactor_cpu_and_parity() -> None:
    torch.manual_seed(42)
    ref = BF16AdafactorLinear(64, 32, init_std=0.02, d_clip=1.0, weight_decay=0.01, seed=11)
    dut = BF16AdafactorTritonLinear(
        64, 32, init_std=0.02, d_clip=1.0, weight_decay=0.01, use_triton=False, seed=11
    )
    ref.deterministic_quant = True
    dut.deterministic_quant = True
    ref.current_lr = 4e-4
    dut.current_lr = 4e-4

    assert torch.equal(ref.w_bf16, dut.w_bf16)
    for _ in range(5):
        x = torch.randn(2, 16, 64, requires_grad=True)
        loss_ref = ref(x).pow(2).mean()
        loss_ref.backward()
        loss_dut = dut(x).pow(2).mean()
        loss_dut.backward()
        assert torch.allclose(ref.r_fp32, dut.r_fp32, atol=1e-6, rtol=1e-5)
        assert torch.allclose(ref.c_fp32, dut.c_fp32, atol=1e-6, rtol=1e-5)
        assert torch.allclose(ref.w_bf16.float(), dut.w_bf16.float(), atol=1e-4, rtol=1e-4)

    # Check persistent byte ratio (~2.01 B/p)
    lin_bytes = sum(b.numel() * b.element_size() for b in dut.buffers())
    bpp = lin_bytes / dut.num_connections()
    assert 2.0 <= bpp <= 2.25  # tiny matrix has slightly larger factor overhead

    # Check stochastic rounding unbiasedness (int32 implementation)
    target = torch.full((200_000,), 1.00123, dtype=torch.float32)
    sr = stochastic_round_bf16_i32(target).float()
    assert abs(sr.mean().item() - 1.00123) < 5e-4
    neg_target = torch.full((200_000,), -0.37123, dtype=torch.float32)
    sr_neg = stochastic_round_bf16_i32(neg_target).float()
    assert abs(sr_neg.mean().item() - (-0.37123)) < 5e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bf16_adafactor_triton_cuda_parity() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    ref = BF16AdafactorLinear(128, 128, init_std=0.02, d_clip=1.0, weight_decay=0.01, seed=5).to(dev)
    dut = BF16AdafactorTritonLinear(
        128, 128, init_std=0.02, d_clip=1.0, weight_decay=0.01, use_triton=True, seed=5
    ).to(dev)
    ref.deterministic_quant = True
    dut.deterministic_quant = True
    ref.current_lr = 1e-3
    dut.current_lr = 1e-3

    for _ in range(20):
        x = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16)
        g = torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.05
        ref.apply_bf16_grad_(g.float())
        from experiments.v0_22_iso_vram.triton_bf16_adafactor import apply_bf16_adafactor_triton_

        apply_bf16_adafactor_triton_(
            dut.w_bf16,
            g,
            dut.r_fp32,
            dut.c_fp32,
            dut.step_count,
            lr=dut.current_lr,
            beta2=dut.beta2,
            eps1=dut.eps1,
            eps2=dut.eps2,
            d_clip=dut.d_clip,
            weight_decay=dut.weight_decay,
            deterministic=True,
            rng_seed=123,
        )
        del x

    assert (ref.r_fp32 - dut.r_fp32).abs().max().item() < 1e-6
    assert (ref.c_fp32 - dut.c_fp32).abs().max().item() < 1e-6
    w_diff = (ref.w_bf16.float() - dut.w_bf16.float()).abs()
    assert w_diff.max().item() < 1e-3
    assert (ref.w_bf16 == dut.w_bf16).float().mean().item() > 0.99

    # SR unbiasedness check on Triton kernel
    from experiments.v0_22_iso_vram.triton_bf16_adafactor import _bf16_af_update_kernel
    import triton

    M, N = 512, 512
    w = torch.full((M, N), 1.0, device=dev, dtype=torch.bfloat16)
    gw = torch.full((M, N), 1.0, device=dev, dtype=torch.bfloat16)
    r = torch.ones(M, device=dev, dtype=torch.float32)
    c = torch.ones(N, device=dev, dtype=torch.float32)
    inv_r = torch.ones((), device=dev, dtype=torch.float32)
    gc = torch.ones((), device=dev, dtype=torch.float32)
    dc = torch.ones((), device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    _bf16_af_update_kernel[grid](
        w,
        gw,
        r,
        c,
        inv_r,
        gc,
        dc,
        M,
        N,
        lr=0.00123,
        weight_decay=0.0,
        eps2=1e-8,
        rng_seed=777,
        DETERMINISTIC=False,
        BLOCK_M=64,
        BLOCK_N=64,
    )
    assert abs(w.float().mean().item() - (1.0 - 0.00123)) < 5e-4


def test_tied_adafactor_embedding() -> None:
    torch.manual_seed(3)
    emb = TiedBF16AdafactorEmbedding(1024, 64, use_triton=False, seed=9)
    emb.current_lr = 1e-3
    w_before = emb.w_bf16.clone()

    idx = torch.randint(0, 1024, (2, 16))
    h = emb.embed(idx)
    assert h.shape == (2, 16, 64)
    logits = emb.project(h)
    assert logits.shape == (2, 16, 1024)
    loss = logits.float().pow(2).mean()
    loss.backward()

    assert emb._pending_emb_grad is None
    assert emb.step_count.item() == 1
    assert not torch.equal(w_before, emb.w_bf16)

    # Check persistent bytes at V=32000, d=1024 (analytic buffer sizes)
    big_bytes = (32000 * 1024 * 2) + (32000 + 1024) * 4 + 8
    assert big_bytes / (32000 * 1024) < 2.05


def test_fractional_microbatch_unified1b() -> None:
    torch.manual_seed(1)
    cfg = IsoVRAMGPTConfig(
        vocab_size=64,
        seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        mode="unified_1b",
        use_triton=False,
        grad_checkpoint=True,
        seed=4,
    )
    model, aux_opt = build_iso_vram_model(cfg, lr_main=0.03, lr_aux=1e-3, device=torch.device("cpu"))
    z_before = model.blocks[0].attn.wq.z_q.clone()

    k_micro = 4
    aux_opt.zero_grad(set_to_none=True)
    model.set_layer_lr(0.03 / k_micro)
    for _ in range(k_micro):
        x = torch.randint(0, 64, (2, 32))
        y = torch.randint(0, 64, (2, 32))
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)) / k_micro
        loss.backward()
    aux_opt.step()

    assert not torch.equal(z_before, model.blocks[0].attn.wq.z_q)
    for mod in model.block_linears():
        assert not hasattr(mod, "weight") or mod.weight.grad is None
    mem = measure_iso_vram_memory(model, aux_opt)
    assert mem["bytes_per_linear_param"] < 1.30  # tiny d=64 has higher row/col overhead


def test_geometry_ladder_invariants() -> None:
    ladder = make_geometry_ladder()
    assert len(ladder) >= 30
    assert ladder[0]["n_linear_params"] < 20_000_000
    assert ladder[-1]["n_linear_params"] > 6_000_000_000
    prev = 0
    for row in ladder:
        assert row["n_linear_params"] > prev
        prev = row["n_linear_params"]
        assert row["d_model"] % row["n_heads"] == 0
        assert row["ffn_dim"] % 64 == 0


def test_train_arm_all_modes_smoke() -> None:
    import numpy as np

    from experiments.v0_22_iso_vram.train import run_iso_vram_arm

    rng = np.random.default_rng(123)
    train_data = rng.integers(0, 256, size=8192, dtype=np.uint8)
    val_data = rng.integers(0, 256, size=2048, dtype=np.uint8)
    test_data = rng.integers(0, 256, size=2048, dtype=np.uint8)

    for mode, lr in (
        ("bf16_adamw", 8e-4),
        ("ternary_ste_adamw", 8e-4),
        ("bf16_adafactor", 4e-4),
        ("unified_1b", 0.03),
    ):
        res = run_iso_vram_arm(
            arm_id=f"smoke_{mode}",
            mode=mode,
            n_layers=2,
            d_model=64,
            n_heads=4,
            steps=4,
            batch_size=2,
            micro_steps=1,
            seq_len=32,
            lr_main=lr,
            warmup_steps=1,
            eval_every=2,
            eval_batches=2,
            eval_batch_size=2,
            use_triton=False,
            full_eval=False,
            seed=42,
            device=torch.device("cpu"),
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        )
        assert res["final_val_bpc"] > 0 and res["test_bpc"] is not None
        assert len(res["history"]) == 3  # step 0, 2, 4
        assert res["history"][-1]["train_elapsed_sec"] >= 0.0
        assert res["memory"]["n_linear_params"] > 0
        if mode in ("unified_1b", "ternary_ste_adamw"):
            assert res["final_dynamics"]["zero_frac"] is not None


def test_train_arm_idea_a_and_idea_b_smoke() -> None:
    import numpy as np

    from experiments.v0_21_nextgen_ternary.train import sample_batch
    from experiments.v0_22_iso_vram.train import run_iso_vram_arm

    rng_data = np.random.default_rng(7)
    train_data = rng_data.integers(0, 256, size=8192, dtype=np.uint8)
    val_data = rng_data.integers(0, 256, size=2048, dtype=np.uint8)

    # Verify exact token-sequence parity between B=4 (K=1) and B_micro=2 (K=2)
    r1 = np.random.default_rng(42)
    x1, y1 = sample_batch(train_data, 4, 32, r1, torch.device("cpu"))
    r2 = np.random.default_rng(42)
    x2, y2 = sample_batch(train_data, 2 * 2, 32, r2, torch.device("cpu"))
    assert torch.equal(x1, x2) and torch.equal(y1, y2)

    res = run_iso_vram_arm(
        arm_id="smoke_idea_ab",
        mode="unified_1b",
        n_layers=2,
        d_model=64,
        n_heads=4,
        steps=6,
        batch_size=2,
        micro_steps=2,
        seq_len=32,
        lr_main=0.03,
        warmup_steps=1,
        eval_every=3,
        eval_batches=2,
        eval_batch_size=2,
        use_triton=False,
        rne_switch_frac=0.5,
        seed=42,
        device=torch.device("cpu"),
        train_data=train_data,
        val_data=val_data,
    )
    assert res["rne_switch_step"] == 4
    assert res["tokens"] == 6 * 4 * 32
    assert res["effective_batch_size"] == 4
    assert res["final_val_bpc"] > 0


def test_stage1_stats_helpers() -> None:
    from experiments.v0_22_iso_vram.run_stage1_3seed import (
        bootstrap_ci,
        holm_bonferroni,
        paired_t_test,
        student_t_two_sided_p,
        welch_t_test,
    )

    # Exact Student-t critical value for df=2, two-sided alpha=0.05 is 4.3026527
    assert student_t_two_sided_p(4.3026527, 2.0) == pytest.approx(0.05, abs=1e-4)
    # df=5, two-sided alpha=0.05 critical value is 2.5705818 (tests Simpson quadrature path)
    assert student_t_two_sided_p(2.5705818, 5.0) == pytest.approx(0.05, abs=1e-4)
    # df=10, two-sided alpha=0.01 critical value is 3.1692727
    assert student_t_two_sided_p(3.1692727, 10.0) == pytest.approx(0.01, abs=1e-4)

    adj = holm_bonferroni([0.04, 0.01, 0.025])
    assert adj[1] == pytest.approx(0.03, abs=1e-6)
    assert adj[2] == pytest.approx(0.05, abs=1e-6)
    assert adj[0] == pytest.approx(0.05, abs=1e-6)

    pt = paired_t_test([1.40, 1.41, 1.39], [1.48, 1.49, 1.48])
    assert pt["mean_diff"] < -0.07
    assert pt["p_val"] < 0.005

    wt = welch_t_test([1.40, 1.41, 1.39], [1.48, 1.49, 1.48])
    assert wt["mean_diff"] < -0.07
    assert wt["p_val"] < 0.005

    lo, hi = bootstrap_ci([-0.08, -0.085, -0.09], n_resamples=2000, seed=0)
    assert lo <= -0.085 <= hi


def test_tied_adafactor_emb_and_bpe_training() -> None:
    import numpy as np

    from experiments.v0_22_iso_vram.layers import TiedBF16AdafactorEmbedding
    from experiments.v0_22_iso_vram.train import run_iso_vram_arm

    rng = np.random.default_rng(99)
    train_data = rng.integers(0, 128, size=4096, dtype=np.uint16)
    val_data = rng.integers(0, 128, size=1024, dtype=np.uint16)
    test_data = rng.integers(0, 128, size=1024, dtype=np.uint16)

    # 1. unified_1b + tied_adafactor_emb: separated emb_lr vs lr_main, dynamics & sparsity safe
    cfg = IsoVRAMGPTConfig(
        vocab_size=128,
        seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        mode="unified_1b",
        use_triton=False,
        tied_adafactor_emb=True,
        seed=3,
    )
    model, _ = build_iso_vram_model(cfg, lr_main=0.015, lr_aux=1e-3, device=torch.device("cpu"))
    assert isinstance(model.tied_emb, TiedBF16AdafactorEmbedding)
    assert model.tied_emb.current_lr == pytest.approx(1e-3)
    assert model.blocks[0].attn.wq.current_lr == pytest.approx(0.015)
    assert model.mean_sparsity() is not None
    dyn = model.collect_dynamics()
    assert dyn["mean_layer_lr"] == pytest.approx(0.015)

    res_u = run_iso_vram_arm(
        arm_id="smoke_tied_af_u1b",
        mode="unified_1b",
        n_layers=2,
        d_model=64,
        n_heads=4,
        steps=2,
        batch_size=2,
        micro_steps=2,
        seq_len=32,
        vocab_size=128,
        lr_main=0.015,
        lr_aux=1e-3,
        warmup_steps=1,
        eval_every=1,
        eval_batches=2,
        eval_batch_size=2,
        use_triton=False,
        tied_adafactor_emb=True,
        bytes_per_token=4.0,
        full_eval=True,
        seed=3,
        device=torch.device("cpu"),
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
    )
    assert res_u["val_ppl"] == pytest.approx(2.0 ** res_u["final_val_bpc"], rel=1e-3)
    assert res_u["full_val_ppl"] == pytest.approx(2.0 ** res_u["full_val_bpc"], rel=1e-3)
    assert res_u["full_val_bpb"] == pytest.approx(res_u["full_val_bpc"] / 4.0, abs=1e-3)
    assert res_u["full_test_bpb"] == pytest.approx(res_u["full_test_bpc"] / 4.0, abs=1e-3)

    # 2. bf16_adamw + tied_emb: weight tying deduplicated in memory measurement
    cfg_t = IsoVRAMGPTConfig(
        vocab_size=128,
        seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        mode="bf16_adamw",
        tied_emb=True,
        seed=5,
    )
    model_t, opt_t = build_iso_vram_model(cfg_t, lr_main=6e-4, device=torch.device("cpu"))
    assert model_t.lm_head is not None and model_t.tok_emb is not None
    assert model_t.lm_head.weight is model_t.tok_emb.weight
    cfg_u = IsoVRAMGPTConfig(
        vocab_size=128,
        seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        mode="bf16_adamw",
        tied_emb=False,
        seed=5,
    )
    model_u, opt_u = build_iso_vram_model(cfg_u, lr_main=6e-4, device=torch.device("cpu"))
    mem_t = measure_iso_vram_memory(model_t, opt_t)
    mem_u = measure_iso_vram_memory(model_u, opt_u)
    assert mem_u["n_total_params"] - mem_t["n_total_params"] == 128 * 64

    res_a = run_iso_vram_arm(
        arm_id="smoke_tied_adamw",
        mode="bf16_adamw",
        n_layers=2,
        d_model=64,
        n_heads=4,
        steps=2,
        batch_size=2,
        micro_steps=1,
        seq_len=32,
        vocab_size=128,
        lr_main=6e-4,
        warmup_steps=1,
        eval_every=2,
        eval_batches=2,
        eval_batch_size=2,
        tied_emb=True,
        bytes_per_token=4.0,
        full_eval=False,
        seed=5,
        device=torch.device("cpu"),
        train_data=train_data,
        val_data=val_data,
    )
    assert res_a["val_ppl"] > 0 and res_a["bytes_per_token"] == pytest.approx(4.0)



