# R&D Roadmap: Next-Gen `~1.0 B/p` & Hardware-Fast Ternary Training (`v0_21_nextgen_ternary`)

> **Goal:** Break past the `2.24 B/p` (`TIMR = 11.2×`) and pure-PyTorch speed ceilings of `TernaryRMS8bit`—targeting **`~1.01 B/p` persistent linear state (`TIMR < 6.0×`, beating BF16+AdamW's `6×`)**, **eliminating the 10k-step reversal**, **winning Peak VRAM through `B=32`**, and achieving **faster-than-BF16 inference** on an 8 GiB RTX A2000.

---

## 1. Scope, Workspace Isolation, and GPU Discipline

- **Owned directories:**
  - `experiments/v0_21_nextgen_ternary/`
  - `results/v0_21_nextgen_ternary/`
- **Do NOT touch:** `paper/`, `experiments/v0_19_lm_timr_revision/`, or `experiments/v0_20_lm_timr_v3/` (owned by the parallel Paper v3 conversation).
- **Single-GPU serialization (8 GiB RTX A2000):**
  - Develop code and run CPU unit tests while Conversation A owns the GPU.
  - Before any CUDA run, verify `nvidia-smi` is idle and guard commands with:
    ```bash
    flock /tmp/rtx_a2000.lock <command>
    ```

---

## 2. North-Star Targets (vs. `v0.19` `TernaryRMS8bit` & `BF16+AdamW`)

| Metric | `v0.19` `TernaryRMS8bit` | `v0.21` Target |
| :--- | :--- | :--- |
| Persistent linear state (B/p) | `2.24 B/p` | **`<= 1.05 B/p`** |
| Training-to-Inference Memory Ratio (TIMR) | `11.2×` (`2.24 / 0.20`) | **`<= 5.25×`** (strictly `< 6×` of BF16+AdamW) |
| `enwik8` `medium` 2.5k Val BPC | `1.7535` (3-seed) | `<= 1.75 BPC` |
| `enwik8` `small` 10k Val BPC | `1.5599` (trailed `AdamW` `1.5489`) | **`<= 1.548 BPC`** (match/beat `AdamW`) |
| Peak Allocated crossover batch size | Loses at `B=32` (`1296 > 1283 MiB`) | **Wins at `B=32`** |
| Training wall-clock vs. `BF16+AdamW` | `1.78×` slower | **`<= 1.20×`** |
| Inference latency vs. `BF16` (`B=1, 8`) | `1.60–1.94×` slower | **`< 1.0×` (faster than BF16)** |

---

## 3. Four Technical Blueprints

### Track 1: Unified 1-Byte Ternary + Adafactor Factored $\sqrt{v}$ (`~1.01 B/p`, TIMR `5.05×`)
**Problem:** `TernaryRMS8bit` spends `0.20 B/p` on 5-trit weights, `1.00 B/p` on `int8` residuals, and `1.0156 B/p` on 8-bit $\sqrt{v}$—and suffers `3.52%` `√v_q = 0` quantization underflow at 10k steps.

1. **Unified 1-Byte $(W_t, E_t)$ Buffer (`z_q`, `1.00 B/p` total):**
   - Store $Z_t = W_t + E_t$ directly in a single `int8` buffer `z_q ∈ [-127, 127]` with fixed scale $\Delta_z = z_{\max}/127$.
   - Notice **$3 \times 85 = 255 \le 256$**: with $z_{\max} = 1.5$, each unit interval has 85 discrete residual levels ($\Delta_z \approx 0.0118$). Also benchmark $z_{\max} = 2.0$ ($\Delta_z \approx 0.0157$, matching v0.19's `e_max = 1.0` headroom).
   - **Forward pass (zero LUT, zero base-3 div):** Compute ternary weights on the fly in registers:
     $$W_t = \mathbb{I}(z_q > \tau) - \mathbb{I}(z_q < -\tau), \qquad \tau = \lfloor 0.5 / \Delta_z \rfloor.$$
   - **Export / Checkpoint:** Pack `W_t` with `pack_trits5` (`0.20 B/p`) and discard `z_q`.
2. **Adafactor Row/Column Factored Second Moment (`~0.009 B/p`):**
   - For $W \in \mathbb{R}^{m \times n}$, store only FP32 row/column factors $r_t \in \mathbb{R}^m, c_t \in \mathbb{R}^n$ (Adafactor already sets $\beta_1 = 0$!):
     $$r_t = \beta_2 r_{t-1} + (1-\beta_2)\,\mathrm{mean}_{\mathrm{col}}(G_t^2 + \varepsilon_1), \qquad c_t = \beta_2 c_{t-1} + (1-\beta_2)\,\mathrm{mean}_{\mathrm{row}}(G_t^2 + \varepsilon_1),$$
     $$\hat{V}_{i,j} = \frac{r_{t,i}\, c_{t,j}}{\mathrm{mean}(r_t)}, \qquad D_t = \frac{G_t}{\sqrt{\hat{V}_t / (1-\beta_2^t)} + \varepsilon_2},$$
     optionally with Adafactor update-RMS clipping $D_t \leftarrow D_t / \max(1, \mathrm{RMS}(D_t)/d_{\text{clip}})$.
   - **Memory budget (`medium` 32.1M):** `z_q` (`1.00 B/p`) + `r, c` (`~0.009 B/p`, `~0.28 MiB` total vs. `31.1 MiB` for 8-bit $\sqrt{v}$) + per-row $\alpha$ (`~0.003 B/p`) = **`~1.012 B/p`** (**`TIMR = 1.012 / 0.20 = 5.06×`**) and **zero `√v_q = 0` underflow**.

### Track 2: Matrix-Orthogonalized Error Diffusion (`TernaryMuon-ED`, `1.00–1.22 B/p`, Zero Moments)
**Problem:** Elementwise $\sqrt{v}$ only preconditions diagonally and misses inter-feature curvature.

- **Algorithm (inside `_EDLinearFn.backward`, BF16 Tensor-Core native):**
  1. Normalize gradient $X_0 = G_t / (\|G_t\|_F + 10^{-7})$ in `bfloat16` (transpose if $m > n$ so Gram matrix $A_k = X_k X_k^\top$ is $\min(m,n) \times \min(m,n)$).
  2. Run 5 quintic Newton-Schulz steps ($a=3.4445, b=-4.7750, c=2.0315$):
     $$A_k = X_k X_k^\top, \qquad X_{k+1} = a X_k + (b A_k + c A_k^2) X_k.$$
  3. Rescale for unit elementwise RMS: $D_t = \sqrt{\max(m, n)}\, X_5$ (or $\sqrt{mn / \min(m, n)}\, X_5$).
  4. Diffuse $D_t$ into `z_q` (`1.00 B/p`) or 5-trit $(W_t, E_t)$ (`1.22 B/p`).
- **Two variants to benchmark:**
  - `TernaryOrthoED`: pure single-step $G_t$ into Newton-Schulz (**0.00 B/p optimizer state**).
  - `TernaryResOrthoED`: feed residual-blended $\tilde{G}_t = G_t - \lambda E_t$ (note: $-E_t$ points in the accumulated descent direction; compute residual $E_t = Z_t - W_t$ on the fly from `z_q`).

### Track 3: Zero-Byte Late-Training Noise Suppression & `AutoFlip`
**Problem:** At 10k steps ($\mu \to 0$, $\sigma > 0$), momentum-free updates chatter across the $\pm 0.5$ ternary thresholds, while `TernaryAdam8bit` pays `+1.01 B/p` for $m_t$ and slows early training.

1. **Hysteretic Schmitt-Trigger Quantizer (0 extra bytes):**
   Require $|U_t - W_t| > 0.5 + \delta_t$ to flip $W_t$, annealing $\delta_t: 0 \to \delta_{\max} \in \{0.15, 0.25\}$ over the cosine schedule. (`e_max = 1.0 > 0.5 + 0.25` preserves exact error without clipping.)
2. **Residual Sign-Agreement Damping (0 extra bytes):**
   Use $\mathrm{sign}(E_t)$ to gate incoming updates $-\eta_t D_t$: apply full step when $E_t \cdot (-\eta_t D_t) \ge 0$ (or $|E_t| < 0.05$), and damp opposing steps by $\gamma_t \in [0.3, 1.0]$ annealed downward late in training.
3. **Flip-Resetting Momentum (for `TernaryAdam8bit` control):**
   Reset $m_t \leftarrow 0$ wherever $W_{t+1} \neq W_t$ (eliminating post-flip overshoot while preserving late-stage denoising).
4. **Closed-Loop Flip-Rate Controller (`AutoFlip`, 1 scalar/layer):**
   Track empirical flip rate $f_{\ell, t} = \frac{1}{|W_\ell|}\|W_{\ell, t+1} - W_{\ell, t}\|_0$ against a cosine target schedule $f^*(t) \in [f_{\max}, f_{\min}]$ (e.g., `2.5e-3 -> 5e-5`):
   $$\log \eta_{\ell, t+1} = \mathrm{clip}\!\left(\log \eta_{\ell, t} + \kappa \cdot \mathrm{clip}\!\left(\log\frac{f^*(t)+\epsilon}{f_{\ell, t}+\epsilon}, -0.5, 0.5\right), \log\eta_{\min}, \log\eta_{\max}\right).$$
   Eliminates per-width LR sweeps (`14M -> 238M`) and enables exact flip-rate-matched comparisons.

### Track 4: Hardware-Fast Systems & 2:4 Sparse Inference
1. **Row-Tile Fused Triton Kernel + Row-Chunked Backward:**
   - Chunk `grad_w_raw` and the ED/Adafactor update across `M_tile = 256–512` output rows so full-matrix FP32 `G, D, U` (~`32 B/p` transient peak!) never co-exist in HBM.
   - Single Triton kernel fuses `load (z_q, g_tile, r_row, c_col) -> compute D -> SR update z_q -> store z_q` in one HBM pass, targeting `<= 1.20×` `BF16+AdamW` wall-clock.
2. **INT8 Block-Boundary Activation Checkpoints + 4-bit Log-$\sqrt{v}$ Fallback:**
   - Quantize saved block-boundary activation checkpoints (`x`) to dynamic per-token `int8` (`2×` checkpoint savings) to keep Peak Allocated below `BF16+AdamW` at `B=32`.
   - If per-weight $\sqrt{v}$ is ever needed over Adafactor, a 4-bit log table (15 bins over 6 decades + 0 per 256-block = `0.515 B/p`) halves $\sqrt{v}$ memory while preventing `√v_q = 0` underflow.
3. **2:4 Structured-Sparse Ternary ED (`1.333 bpw` + Ampere Tensor Core Speedup):**
   - Project each 4-weight group along `in_features` onto the nearest 2:4 ternary pattern (keep top-2 $|U_g|$ snapped to $\{-1, 0, +1\}$, zero the other 2, diffuse all 4 errors into $E_t$).
   - Lossless packing: $1 + \binom{4}{1}\cdot 2 + \binom{4}{2}\cdot 4 = 33$ states per 4-tuple; $33^3 = 35{,}937 \le 65{,}536$ packs 12 weights into one `uint16` (**`1.333 bpw = 0.167 B/p`**).
   - Export to `torch.sparse.to_sparse_semi_structured` and benchmark `B=1, 8` inference latency on RTX A2000 against dense BF16.

---

## 4. Staged Execution Plan (Sprints 1–3)

| Sprint | Deliverables & Experiments | Go / No-Go Gate | Est. GPU Time |
| :--- | :--- | :--- | :--- |
| **Sprint 1: Core Algorithms (Pure PyTorch)** | 1. Implement `UnifiedInt8AdafactorLinear` (`z_max ∈ {1.5, 2.0}`), `TernaryOrthoEDLinear`, `TernaryResOrthoEDLinear`, plus Hysteresis / Sign-Gating / `AutoFlip` hooks.<br>2. Unit tests: `pack_trits5` export parity, stochastic vs. deterministic rounding, zero-underflow Adafactor.<br>3. Benchmark on `medium` (2.5k steps, seed 42) and `small` (10k steps, seed 42) vs. `v0.19` `TernaryRMS8bit` and `BF16+AdamW`. | `<= 1.02 B/p` linear persistent state; achieves `<= 1.75 BPC` on `medium` 2.5k OR `<= 1.548 BPC` on `small` 10k. | ~2–3 hr |
| **Sprint 2: Triton Kernel & VRAM Wall** | 1. Write fused Triton update kernel + row-chunked `grad_w_raw` backward.<br>2. Add INT8 block-boundary checkpointing option.<br>3. Benchmark `medium` step time (`ms/step`, `tok/s`) and Peak Allocated sweep `B ∈ {4, 8, 16, 32}` vs. `BF16+AdamW`. | Bit-equivalent (deterministic mode) to PyTorch reference; training wall-clock `<= 1.25×` `BF16+AdamW`; wins Peak Allocated at `B=32`. | ~2 hr |
| **Sprint 3: 2:4 Sparse Ternary Inference** | 1. Implement `Sparse24TernaryEDLinear` (`1.333 bpw` 3-tuple-in-`uint16` packing + dynamic 2:4 error diffusion).<br>2. Train `medium` (2.5k) and `small` (10k) to measure accuracy cost vs. dense 5-trit ternary.<br>3. Benchmark `to_sparse_semi_structured` forward latency (`B=1, 8`, `T=512`) on `medium` and `large` vs. BF16. | Verify `1.333 bpw` packing round-trip; measure exact BPC trade-off and whether Ampere 2:4 sparse kernels beat BF16 latency. | ~2 hr |
