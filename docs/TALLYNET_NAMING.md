# TallyNet — naming rationale

**Status:** direction decision (architecture naming)  
**Date:** 2026-08-07  
**Scope:** **network / weight representation only** — not optimizers, not training loops.

This document records **why** the project is moving toward the name **TallyNet** (and related terms: tally-coded weights, `TallyLinear`), and how that name relates to earlier language (Swarm, popcount, committee, ballot).

Related design docs (older vocabulary):

- [UNARY_SWARM_TERMINOLOGY.md](UNARY_SWARM_TERMINOLOGY.md) — frozen Unary Swarm terms (weight / swarm / link / XOR path)
- [UNARY_SWARM_EXPERIMENT_PLAN.md](UNARY_SWARM_EXPERIMENT_PLAN.md) — experiment ladder `v0_8`…`v0_12`
- [SWARM_OPTIMIZER.md](SWARM_OPTIMIZER.md) — broader Swarm / latent-free optimizer story

TallyNet **renames and frames the architecture**. It does not by itself cancel older experiment IDs or optimizer research; it gives a clear name for the **unary multi-bit weight representation**.

---

## 1. Decision

| Item | Choice |
|------|--------|
| **Brand / family name** | **TallyNet** |
| **Weight representation** | **Tally-coded multi-bit weights** |
| **Layer type (conceptual / future API)** | **`TallyLinear`** |
| **Width hyperparameter** | **Tally width** \(S\) (number of equal bits per matrix entry) |
| **What we are naming** | How each matrix entry is **stored and decoded** into a scalar for the matmul |
| **What we are not naming here** | SGD/Adam, XOR writeback, STE, Swarm *optimizer*, BitNet training recipes |

**One-sentence architecture claim:**

> Each matrix entry stores a fixed bag of \(S\) equal \(\pm 1\) bits; the **tally** (how many are \(+1\), or equivalently the sum) is mapped by an encoder to the scalar used in the linear map.

\[
w_{ij}
=
\mathrm{enc}\bigl(\mathrm{tally}(a_{ij,1},\ldots,a_{ij,S})\bigr),
\qquad
\mathrm{tally}
=
\#\{k : a_{ij,k}=+1\}
\quad\text{(or } s=\sum_k a_{ij,k}\text{)}
\]

---

## 2. What TallyNet *is* (architecture)

### 2.1 Core objects

| Term | Meaning |
|------|---------|
| **Bit** | One stored unit \(\in \{\pm 1\}\) (or \(0/1\) if packed) on a matrix entry |
| **Tally width** \(S\) | Number of bits **per matrix entry** (not network width in neurons) |
| **Tally** | Count of \(+1\)s (equivalent information to sum of \(\pm 1\) bits) |
| **Tally encoder** | \(w = \mathrm{enc}(\mathrm{tally})\): e.g. fixed \(s/S\), majority \(\mathrm{sign}(s)\), \(\tanh\), … |
| **Tally weight** | Scalar \(w\) actually used in the matmul for that entry |
| **Tally-coded linear** | Linear map whose weights are tally-coded |

### 2.2 Intended forward sketch

```text
matrix entry (i, j)
  └── S equal bits  a₁…a_S ∈ {±1}
        └── tally  (popcount of +1  /  sum)
              └── enc(tally) → w_ij
                    └── used in y = x W
```

Implications (locked for the architecture story):

- Bits on one entry have **equal place value** (unary), not \(2^i\) roles.
- Only the **count** matters for \(w\): patterns with the same tally share the same weight.
- At most \(S+1\) distinct tallies (hence at most that many distinct \(w\) for a monotone encoder).
- This is a **weight parameterization**, not an ensemble of full networks.

### 2.3 Explicitly out of this name

| Out of TallyNet-the-architecture | Why |
|----------------------------------|-----|
| Place-value / carry-safe **register** weights (v0.2–v0.4 lineage) | Different coding family |
| Classical **committee machines** (ensemble of nets) | Wrong scale (models vs bits) |
| **BitNet** as a product lineage | Different quant + STE + latent-\(W\) recipe |
| **QAT** as the name | Training regime, not representation |
| Discrete **optimizer** brands (BOP-style flips, SwarmOptimizer) | Separate research axis |

Training (STE, Adam on \(w\), XOR writeback into bits, etc.) may still be used in experiments; they are **not** part of the architecture name.

---

## 3. Why “Tally” / “TallyNet”

### 3.1 Positive reasons

| Reason | Detail |
|--------|--------|
| **Matches the math** | The defining operation is a **count** of equal bits → a scalar. “Tally” is exactly that. |
| **Encodes unary structure** | Tally marks are equal units; that matches “no place-value roles inside the bit bag.” |
| **Supports multi-level and majority** | Majority = who wins the tally; \(s/S\) = vote share / soft tally. One word covers both encoders. |
| **Low literature collision** | No established deep-learning architecture family called TallyNet (unlike committee machines, BitNet, PSO “swarm”). |
| **Avoids hardware misread** | “Popcount” in industry usually means **XNOR–popcount matmul**, not “weight = f(count of private bits).” Tally keeps popcount as an *implementation synonym*, not the brand. |
| **Works in code** | `TallyLinear`, `tally_width=S`, `tally_encoder=` are readable API names. |
| **Brandable but serious** | Short product-style name without sounding like a game or a PSO variant. |
| **Separates architecture from optimizer** | “TallyNet” answers *how weights are represented*, not *how they are stepped*. |

### 3.2 What we gain by renaming from “Swarm”

Earlier project language used **Swarm** / **BitSwarm** for a population of bits per weight. Problems:

| Issue | Effect |
|-------|--------|
| **PSO / particle swarm** | First association for many ML readers |
| **“Swarm optimizer”** | Pulls attention to discrete optimizers, not the NN parameterization |
| **Ambiguous width** | “Swarm size” vs register width \(n\) already needed careful docs |
| **Not standard** | “Bitswarm” is not used in BNN literature for this idea |

**Tally** keeps the *same unary multi-bit object* with a name that points at the **decode** (count → \(w\)), which is the architectural content.

---

## 4. Why not the other candidates

### 4.1 Rejected or demoted names

| Candidate | Verdict | Main problem |
|-----------|---------|--------------|
| **Bitswarm / BitSwarm** | Demote to legacy code names | Not used in lit; PSO collision; optimizer-colored |
| **Popcount BitNet** | Reject as brand | Impersonates BitNet; “popcount” read as XNOR GEMM |
| **Popcount QAT** | Reject as brand | QAT is a training method, not an architecture |
| **Popcount-coded weight** (alone) | OK as *prose synonym*, not title | Ambiguous without “per-entry bit bag” |
| **Committee network / CommitteeNet** | Reject as brand | **Committee machine** = ensemble of full models |
| **Committee of bits** | Keep as *intuition only* | Fine in talks; formal name stays tally |
| **Ballot / BallotNet** | Demote | Informal; CUDA `__ballot__`; political tone |
| **Unary only** (no tally) | Incomplete as brand | Correct class, less vivid; “unary net” is vague |
| **Thermometer coding** | Related, not default brand | Often **ordered** prefix codes (`111000`); our bits are an **unordered multiset** (same tally ⇒ same \(w\)) |

### 4.2 “Popcount” — how to use it after TallyNet

**Popcount** remains correct *technically* (Hamming weight / population count of set bits).

| Do | Don’t |
|----|--------|
| Say: “the tally is the popcount of the bit bag” | Brand the model “PopcountNet” / “Popcount BitNet” |
| Use popcount in hardware notes (bit-packed sum) | Imply the novelty is inventing XNOR–popcount inference |

### 4.3 Closest honest relatives (for papers)

When positioning TallyNet, prefer these *concepts* over forced name-sharing:

| Relative | Relationship |
|----------|----------------|
| **Unary / multi-bit binary weights** | Same broad family; tally coding is the unary special case (equal bits → count) |
| **ABC-Net–style multi-binary bases** | Multi-bit binary idea; usually weighted bases + different training, not pure tally |
| **BitNet / BNNs** | Low-bit linear maps; different default storage (often latent FP master + quant view) |
| **Thermometer / unary codes** | Digital-design cousins; note unordered tally vs ordered thermometer |

---

## 5. Recommended terminology freeze (TallyNet)

### 5.1 Preferred terms

| Prefer | Avoid (in new TallyNet text) |
|--------|------------------------------|
| TallyNet | Swarm net (as brand) |
| Tally-coded weight | Effective weight / \(w_{\mathrm{eff}}\) (unless mapping legacy) |
| Tally width \(S\) | Swarm size (unless mapping legacy) |
| Tally / tally count | Bare “popcount” as the only name |
| Tally encoder | Unnamed “decode” |
| Bit (on an entry) | Agent (unless mapping legacy) |
| Matrix entry / weight entry | Connection (ambiguous) |
| Place-value / register coding | Calling registers “tally” |

### 5.2 Map from Unary Swarm terminology

Use when reading `v0_8`…`v0_12` or [UNARY_SWARM_TERMINOLOGY.md](UNARY_SWARM_TERMINOLOGY.md):

| Unary Swarm term | TallyNet term |
|------------------|---------------|
| Weight (one ±1 in the swarm) | **Bit** |
| Swarm (of \(S\) weights on a link) | **Bit bag** / **tally bits** of width \(S\) |
| Swarm size \(S\) | **Tally width** \(S\) |
| Link | Matrix entry (or keep **link** if useful) |
| Link value \(w_{\mathrm{link}}\) | **Tally weight** \(w\) |
| Encoder (sum/popcount → scalar) | **Tally encoder** |
| Sum / popcount | **Tally** (define equivalence once) |
| Agent (legacy v0.1) | **Bit** |

Optimizer terms (Adam on link, decoder, XOR writeback) stay in experiment PROTOCOLs; they are **not** required to explain the TallyNet *architecture* name.

### 5.3 Map from early BitSwarm code

| Code / note | TallyNet reading |
|-------------|------------------|
| `BitSwarmLinear` | Prototype of tally-coded linear (majority / sum path) |
| `swarm_size` | Tally width \(S\) |
| Population tensor `[out, in, S]` | Tally bit buffer |

Renaming modules is a later engineering step; this doc only fixes **language and direction**.

---

## 6. Suggested public phrasing

### Elevator (architecture only)

> **TallyNet** uses **tally-coded weights**: each parameter is a small bag of equal bits whose **tally** is encoded into a multi-level scalar for the matmul—unary multi-bit storage without place-value digits.

### Slightly longer

> Standard linear layers store one real (or one quantized) number per matrix entry. TallyNet stores **\(S\) equal binary bits** per entry and defines the entry’s value as a function of their **tally** (count of \(+1\)). Capacity is the number of distinct counts (\(S+1\)), not binary place values. This is a **weight representation** choice; training rules are specified separately.

### What not to claim under the TallyNet name alone

- “We invented popcount hardware.”  
- “This is a new BitNet.”  
- “This is a committee machine / ensemble.”  
- “This is a particle-swarm optimizer.”  
- “Fully discrete optimizer” (unless a separate claim with evidence).

---

## 7. Implementation naming (when code catches up)

| Artifact | Suggested name |
|----------|----------------|
| Package / docs brand | TallyNet |
| Layer class | `TallyLinear` |
| Width argument | `tally_width: int` |
| Encoder argument | `encoder: Literal["fixed", "majority", ...]` |
| Buffer | `bits` with shape `(out_features, in_features, tally_width)` |
| Docs | this file + future `TALLYNET.md` architecture spec if needed |

Experiment folders (`experiments/v0_8_unary_link`, …) may keep historical paths; new writeups should say **tally-coded / TallyNet** and map to old “unary link swarm” language.

---

## 8. Relationship to the grand project goal

The repository grand goal remains **fully binary / ternary training** (discrete state, ideally discrete updates)—see root [README.md](../README.md) and [PLAN.md](PLAN.md).

**TallyNet** is a **representation brand** for one concrete architecture family that serves that goal on the **network** side:

| Piece | TallyNet’s role |
|-------|-----------------|
| **NN** | Discrete multi-bit unary storage per entry; scalar via tally encoder |
| **Optimizer** | Orthogonal naming; may be Adam/SGD+writeback, flip rules, or future discrete steppers |

Naming the architecture TallyNet **does not abandon** discrete training research; it stops forcing the word “optimizer” or “swarm” into the weight-representation story.

---

## 9. Standalone repository

Architecture work continues in a **separate repo** so TallyNet is not buried under the optimizer / register ladder:

- Local sibling (default): [`../tallynet`](../../tallynet) — package `tallynet`, `TallyLinear`, docs, MNIST demo  
- This file remains the naming rationale **inside** `binary-optimizers`; the TallyNet repo carries its own copy under `docs/TALLYNET_NAMING.md`.

Historical unary-link code here (`experiments/v0_8_unary_link`, …) is the research lineage; new architecture-facing development should prefer the TallyNet tree.

---

## 10. Changelog

| Date | Change |
|------|--------|
| 2026-08-07 | Initial naming rationale; adopt **TallyNet** / tally-coded weights as architecture direction |
| 2026-08-07 | Standalone `tallynet` repository seeded from this project |
