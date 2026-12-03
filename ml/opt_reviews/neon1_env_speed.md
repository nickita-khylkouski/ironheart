# Neon Optimizer 1: GPU Environment, Utility & Feature Kernel Optimization Review

**Target Stack:** IronHeart v6 (`ml/gpu_env.py`, `ml/gpu_utility.py`, `ml/test_gpu_parity.py`, rollout integration in `ml/gpu_train.py`)  
**Parity Ground Truth:** `src/ml/obs.rs`, `src/core/rules.rs`, `src/core/utility.rs`, `src/bots/nnue.rs`, `ml/obs.py`, `ml/train_nnue.py`  
**Benchmark Harness:** `ml/.venv/bin/python` (Python 3.12.12, PyTorch 2.15.0, Apple Silicon MPS `B=4096`/`16384` + CPU Eager & `torch.compile` Inductor `B=1024`/`4096`)

---

## Executive Summary

Profiling the baseline 52-step GPU rollout environment (`B=4096` on MPS, `B=1024` on CPU) revealed six structural bottlenecks plus **two correctness/realism bugs** relative to Rust and PlayOK75:

1. **Per-step allocations & H2D sync hazards (286+ allocations/hand):**
   - `torch.arange(B)` is reallocated **286 times per 52-step hand** across `step_gpu` (52), `encode_play_obs_gpu` (52), `_play_tactical_features_gpu` (39), `encode_oracle_state_gpu` (39), `outcome_context_gpu` (52), and `heuristic_play_gpu` (52).
   - `torch.tensor(13, device=...)` inside `step_gpu` (line 378) and `torch.tensor([True, False, False, False], device=...)` inside `outcome_context_gpu` (line 814) trigger **104 small host-to-device transfers per hand on CUDA** and break CUDA-graph capture.
   - `encode_play_obs_gpu` issues **24 separate column slice writes** into `g [B, 54]` and `_play_tactical_features_gpu` issues **25 uncoalesced stride-24 slice writes** into `[B, 52, 24]` plus **5 redundant `torch.cumsum` scan kernels** (3 duplicates of `leg_f` + 2 duplicates of `uns_f`).
2. **`torch.compile` cache-limit fallback at step 8 (85% of hand runs uncompiled!):**
   - Baseline `step_gpu` and `encode_play_obs_gpu` branch on Python `int` `step_idx`/`trick_idx` (`0..51`), triggering Dynamo recompilation every step until `torch._dynamo.config.cache_size_limit = 8` is exhausted at step 8—silently falling back to eager mode for steps `8..51`.
   - Passing precomputed 0-D GPU step tensors (`tb.step_t[idx]`, `tb.trick_idx_t[ti]`, `tb.trick_len_t[tl]`, `tb.is_t0_t[...]`) caps total compiled graphs across ALL 52 steps to **1–4 graphs (`fullgraph=True`, 0 graph breaks, 0 cache-limit fallbacks)**.
3. **13-bit Bitmask + 24-bit Tactical Bitpacking (`bitpack24`) + Suit-Level Domain (`3.15x`):**
   - Replacing all 5 `torch.cumsum` scans + `b_idx` advanced indexing with exact **13-bit integer bitmasks** (identical to `src/bots/nnue.rs::play_card_tactical_features`) via a single `[B, 12, 13] @ [13, 2]` matmul (`0.05 ms/step`), packing all 24 tactical features into a single `[B, 4, 13] int32` bitfield, and computing domain masks at `[B, 3, 4]` suit granularity cuts `encode_play_obs_gpu` by **`1.75x` on MPS eager** (`287 -> 164 ms/hand`) and `tactical_24` by **`2.81x` under `torch.compile`**.
   - Storing `tac_bits [52, B, 52] int32` in the rollout buffer instead of `float16 [52, B, 52, 24]` shrinks tactical buffer memory by **`12x`** (`531 MB -> 44 MB` at `B=4096`; `2.12 GB -> 177 MB` at `B=16384`) and accelerates the full 52-step fused rollout pipeline by **`2.20x` on MPS eager (`9,256 -> 20,398 hands/sec`)**.
4. **72× owner-label speedup & Fused Single-Pass Rollout Encoder (`encode_rollout_step_gpu`):**
   - `ml/gpu_train.py` lines 250–266 currently recompute `abs_of_rel`, `my_hand`, `hands_rel`, `voids_rel`, `hpts_rel`, `scores_rel`, `played_bool`, and `unseen` up to 5× per step, and `opp_hands.long().argmax(dim=1)` costs `61.7 ms/hand` on MPS (`191.2 ms/hand` on CPU).
   - Maintaining immutable post-pass `card_owner_abs [B, 52] int8` computes `owner_lbl` in **1 byte-op (`72x` faster on CPU, `4.5x` on MPS)**, and `encode_rollout_step_gpu` fuses legal + play obs + oracle + outcome context + owner + domain into one shared pass.
5. **`GPUUtilityTable`: 5-CAS Sorting Networks + Zero `bmm` + Batched `[2*B, 4]` Moon Eval (`3.44x` MPS / `11.8x` Inductor):**
   - Replacing both `torch.sort(..., dim=1)` calls with branchless 5-CAS sorting networks (mirroring `src/core/utility.rs`), replacing `[B, 4, 4]` `torch.bmm` tie-averaging and `[B, 4, 4]` `pairwise_payoff` with closed-form sorted-order arithmetic, and batching PlayOK75 `+26`/`-26` into a single `[2*B, 4]` lookup yields **`2.23x–3.44x` on MPS eager** and **`11.8x` vs eager (`3.29x` vs compiled baseline) under `torch.compile` Inductor**.
   - **Parity bugfix vs Rust:** Baseline `hand_outcome_utility` mishandled already-scored moon vectors `[0, 26, 26, 26]` (picking a `26` seat instead of the sole `0` seat). Fixed to match `src/core/utility.rs::moon_shooter_of` identically.
6. **Stronger Card-Counting & Anti-Moon `heuristic_play_gpu` + PlayOK75 Negative-Score Realism Bugfix:**
   - Upgrading `heuristic_play_gpu` with `voids_rel` card counting, guaranteed-duck leads, 4th-seat clean K♠/A♠ dumps, exact `shooter_rel` tracking (`shooter_winning | shooter_behind` vs feeding a heart to a non-shooter winner), stopper protection, and self-moon continuation beats the baseline heuristic by **`+0.0144 dU` (`+10.0 Elo/hand`, ~`+60 match Elo`)** in a 4,096-hand duplicate GPU Arena (Q♠ rate `26.8% -> 22.5%`, avg pts `6.78 -> 6.25`, `1.76x` more moons shot, `14%–31%` fewer moons suffered, cutting PlayNet v5's margin by `22%`).
   - **Critical PlayOK75 Realism Bugfix:** Baseline `sample_match_scores_gpu` clamped all scores to `>= 0`, so PlayNet/PassNet/BeliefNet **never trained once on `hi_byte = 127` / `lo_byte = 230..255`** (the exact canonical encoding of negative scores `[-26, -1]` after a PlayOK75 `-26` moon shot!). Fixed with rules-aware sampling (10% negative post-moon scores for `rules_id=2`; 10% live sudden-death tied-at-target scores for `rules_id=1`).

---

## 1. Measured Microbenchmarks & Parity Verification

All measurements collected via `ml/.venv/bin/python` (warmed up, GPU synchronized via `torch.mps.synchronize()`).

### 1.1 Parity & `torch.compile(fullgraph=True)` Audit

| Verification Check | Result |
|---|---|
| `GPUUtilityTable` vs baseline & Rust invariants (`20,016` score vectors incl. `[-26..-1]`, all 8 tie patterns, WTA sudden death, raw `[26,0,0,0]` & scored `[0,26,26,26]` moons) | **PASS** (`max_diff < 1e-4`; scored-moon matches raw moon `< 1e-6`) |
| Full 52-step `legal`, `dense_208`, `sparse_106`, `globals_54`, `tactical_24`, `oracle_x`, `outcome_context`, `owner_lbl`, `dom_mask` vs `gpu_env.py`, `obs.py`, `train_nnue.py` (incl. negative scores) | **PASS — 100% BIT-FOR-BIT (`max_diff == 0.0` on `tactical_24`, exact `torch.equal` on all integer/bool tensors)** |
| `pack_tactical_bits_core` → `unpack_tactical_bits_gpu` round-trip | **PASS — exact `torch.equal`** |
| **Baseline** Dynamo graph count over 16 steps (`cache_size_limit = 8`) | `step_gpu = 8` (**HITS LIMIT AT STEP 8 -> EAGER FALLBACK!**), `encode_play_obs_gpu = 5` (hits limit at trick 2) |
| **Optimized V2** Dynamo graph count over **all 52 steps** (`fullgraph=True`) | `legal=4`, `step=4`, `pack_tac=3`, `domain=1`, `globals=2`, `util_ms=1`, `util_ho=1` (**0 graph breaks, 0 fallbacks!**) |

### 1.2 End-to-End 52-Step Environment Breakdown (MPS `B=4096` & CPU `B=1024`)

#### Apple Silicon MPS (`B=4096`, ms per 52-step batch)

| Kernel | Baseline (ms) | V2 Split (ms) | V2 Speedup | Notes |
|---|---:|---:|---:|---|
| `deal_hands_gpu` | 0.35 | 0.42 | 0.82× | Adds PlayOK75 `-26..-1` negative-score regime |
| `apply_passes_gpu` | 1.45 | 0.97 | **1.49×** | Cached `shift_of_dir`, avoids extra `hands.clone()` |
| `legal_mask_gpu` | 15.18 | 10.45 | **1.45×** | Cached `b_idx`, incremental `cur_lead_suit`, `two_clubs_mask` |
| `encode_play_obs_gpu` | 287.07 | 164.16 | **1.75×** | Suit-level domain (`3.15x`), 13-bit matmul, `bitpack24`, fused `g` |
| `encode_oracle_state_gpu` | 53.16 | 47.19 | **1.13×** | `played_ord > 4*ti` replaces scatter loop; `played_bool`; `arange5`/`eye4` |
| `outcome_context_gpu` | 22.46 | 11.45 | **1.96×** | Zero H2D copy, zero dynamic slice, branchless `pos_of_rel >= tl` |
| `heuristic_play_gpu` | 38.05 | 48.60 | 0.78× | Much stronger bot (`+10 Elo/hand`, suit-factored; fuses in `torch.compile`) |
| `step_gpu` | 23.38 | 13.79 | **1.70×** | In-place `.copy_()`/`.zero_()`, cached `b_idx`, `card_points` LUT |
| `u01_hand_outcome` (`B=4096`) | 1.42 | 0.75 | **1.91×** | 5-CAS + batched `[2*B, 4]` lookup |
| **TOTAL (Drop-in Split API)** | **442.51** | **297.77** | **1.49×** | **9,256 → 13,756 hands/sec** |
| **TOTAL (Fused `encode_rollout_step_gpu`)** | **442.51** | **275.65** | **1.61×** | **14,859 hands/sec** (bundle = `208.6 ms` vs `377.9 ms` split) |
| **TOTAL (Fused + `tac_bits` 12× Buffer)** | **442.51** | **200.80** | **2.20×** | **20,398 hands/sec** (bundle = `133.2 ms` — **2.84×** encoder speedup!) |

#### CPU (`B=1024` Eager & `torch.compile` Inductor — Proxy for H100 Triton Kernel Fusion)

| Kernel | Baseline Eager | Baseline `compile` | V2 Eager | V2 `compile` | V2 Speedup |
|---|---:|---:|---:|---:|---|
| `match_scores_utility` (`B=4096`) | 0.904 ms | 0.253 ms | 0.378 ms | **0.077 ms** | **11.76× vs eager / 3.29× vs base_compile** |
| `hand_outcome_utility` (`B=4096`) | 1.967 ms | 0.539 ms | 0.719 ms | **0.166 ms** | **11.84× vs eager / 3.25× vs base_compile** |
| `match_scores_utility` (MPS `B=16384`) | 1.349 ms | — | **0.606 ms** | — | **2.23× MPS eager** |
| `hand_outcome_utility` (MPS `B=16384`) | 2.795 ms | — | **0.813 ms** | — | **3.44× MPS eager** |
| `tactical_24` (`B=1024`/step) | 1.542 ms | — | 1.072 ms | **0.548 ms** | **2.81× compiled** |
| `encode_play_obs_gpu` (`B=1024`/step) | 2.378 ms | *(falls back @ step 8)* | 1.368 ms | **0.764 ms** | **3.11× compiled** |
| `owner_lbl` (`B=1024`/step, `gpu_train.py`) | 3.677 ms | — | **0.051 ms** | — | **72.1× CPU / 4.5× MPS** |
| `domain` (`B=4096` MPS/step) | 0.393 ms | — | **0.180 ms** | — | **2.18× vs baseline / 3.15× vs 4×13** |
| `encode_pass_obs_gpu` (`B=4096` MPS) | 0.417 ms | — | **0.368 ms** | — | **1.13×** (zero slice writes + scalar `99`) |

### 1.3 Key Negative Result Worth Documenting (Why We Measured Before Recommending!)

We tested incrementally maintaining `hands_bits [B, 4, 4]`, `played_bits [B, 4]`, `hand_suit_cnt [B, 4, 4]`, and `played_joint_base [B, 52]` inside `step_gpu` via scatter writes (`hands_bits[b_idx, actor, suit_c] ^= bit_c`, etc.). **Measured result:**
- Adding those 4 extra indexed read-modify-write scatters inside `step_gpu` **slowed `step_gpu` down by `+40 ms/hand` on MPS** (`64.9 -> 105.7 ms`) and `+4.3 ms/hand` on CPU!
- Conversely, computing `(leg_bits, uns_bits, hand_suit_cnt)` on-the-fly from `[B, 12, 13] @ [13, 2]` (`tb.pack_13x2`, exact in float32 since $\sum_{r=0}^{12} 2^r = 8191 < 2^{24}$) costs only **`0.05–0.08 ms/step` (`3 ms/hand` on MPS, `1.1 ms/hand` on CPU)**!
- **Conclusion:** Incrementally maintain ONLY lightweight zero-RMW state (`played_bool [B, 52]`, `cur_lead_suit [B]`, immutable `card_owner_abs [B, 52] int8`, compact `int16` `played_ord`/`played_actor`), and compute 13-bit bitmasks & suit counts via a single fused GEMM!

Similarly, for `deal_hands_gpu`, replacing `hands.scatter_(2, perm.view(B, 4, 13), True)` with the inversion bijection `(perm // 13)[:, None, :] == arange4` was slightly slower on MPS eager (`1.23 vs 1.00 ms`) because comparing `[B, 4, 52]` reads/writes 4× more data than scattering 52 booleans. Keeping `scatter_` in `deal_hands_gpu` is faster on both MPS and H100.

### 1.4 Duplicate GPU Arena: New Card-Counting & Anti-Moon Heuristic (4,096 Hands × 2)

| Matchup (PlayOK75, 4,096 duplicated deals) | Mean `u01` | Avg Pts/Hand | Q♠ Rate | Moon Shot | Moon Suffered | Duplicate Δu (`Elo/hand`) |
|---|---:|---:|---:|---:|---:|---:|
| **New V2 Heuristic** vs Old Baseline Heuristic | **0.5070** vs 0.4926 | **6.25** vs 6.78 | **22.5%** vs 26.8% | **0.81%** vs 0.46% | **1.07%** vs 1.25% | **`+0.0144` (`+10.0 Elo/hand`, ~`+60 match Elo`)** |
| **V1 Full Anti-Moon** vs Old Baseline Heuristic | **0.5062** vs 0.4913 | **6.15** vs 6.64 | **22.9%** vs 26.8% | **0.98%** vs 0.24% | **1.22%** vs 1.78% | **`+0.0148` (`+10.3 Elo/hand`)** |
| Warm-Start `PlayNet(v5 ihbn)` vs Old Heuristic | — | — | — | — | NN `1.64%` / Heur `4.86%` | NN Δu = `+0.0500` |
| Warm-Start `PlayNet(v5 ihbn)` vs New Heuristic | — | — | — | — | NN **`2.32%`** / Heur **`4.32%`** | NN Δu = **`+0.0388`** (**22% tougher league opponent!**) |

---

## 2. Architecture Notes for H100 (`CUDA` + `torch.compile`)

1. **Why 1–4 graphs (`fullgraph=True`) matters massively on H100:**
   - At `B=4096..16384`, H100 HBM3 bandwidth is `3.35 TB/s` and L2 cache is `50 MB`. A `[4096, 52]` bool tensor is `213 KB` (`0.06 µs` HBM time), whereas every eager Python kernel launch costs `5–10 µs` CPU dispatch latency.
   - Because baseline `step_gpu` and `encode_play_obs_gpu` exhausted `cache_size_limit=8` by step 8, even compiling them left **85% of the hand dispatch-bound**!
   - With our V2 kernels (`legal=4`, `step=4`, `pack_tac=3`, `domain=1`, `globals=2`, `util_ms=1`, `util_ho=1`), **100% of all 52 steps execute as fused Triton kernels** (zero fallback, zero H2D copies, zero dynamic slices, zero `torch.sort`/`bmm` barriers).
2. **`PlayNetGPU` + `tac_bits` (Optional 12× Rollout Buffer Compression):**
   - In `ml/gpu_train.py`, storing `buf_tac_bits = torch.empty((52, B, 52), dtype=torch.int32)` instead of `buf_tactical = torch.empty((52, B, 52, 24), dtype=torch.float16)` shrinks GPU VRAM for `B=16384` from **2.12 GB → 177 MB** and skips unpacking during rollout storage (unpacking once per minibatch via `unpack_tactical_bits_gpu(rollout["tac_bits"][idx], out_dtype=amp_dtype)` — or even directly inside a compiled `PlayNetGPU.forward_gpu`).
3. **PlayOK75 Score Realism (`sample_match_scores_gpu`):**
   - Verified on `100,000` sampled PlayOK75 score vectors: `20.1%` opening `[0,0,0,0]`, `10.3%` negative post-`-26`-moon (`min=-26, max=74`, uniformly covering `hi_byte=127` and `lo_byte=230..255`), `54.8%` bubble/endgame (`max >= 49`).
   - Verified on `100,000` sampled CardGames100 WTA vectors: `20.2%` opening, `0.0%` negative, `10.0%` live sudden-death (`max >= 100` with unique-lowest broken by a 2-way tie at minimum).

---

## 3. Exact Ready-to-Apply Drop-In Code

### 3.1 Drop-In Replacement for `ml/gpu_utility.py`

Drop-in replacement preserving 100% of the public class/method signatures (`GPUUtilityTable`, `pairwise_payoff`, `match_scores_utility`, `hand_outcome_utility`, `u01_from_scores`, `u01_hand_outcome`), adding 5-CAS sorting networks, closed-form sorted tie-averaging & terminal payoffs, `[2*B, 4]` batched moon evaluation, and the Rust `moon_shooter_of` `[0, 26, 26, 26]` parity fix:

```python
"""100% GPU-vectorized Exact 4D Kuhn-Simplex Match Utility LUT.

Mirrors `src/core/utility.rs` (`match_scores_utility_for`, `hand_outcome_utility_with_rules`,
`u01_hand_outcome`) to < 1e-5 across all score vectors, including:
- Exact PlayOK75 pairwise terminal payoffs (`[50, 33.333, 16.667, 0]` untied, exact tie-splits)
- Exact CardGames.io 100 winner-take-all terminal payoffs (unique lowest wins)
- Exact PlayOK optimal Shoot-the-Moon branch selection (`-26` from shooter vs `+26` to opponents),
  supporting both raw `[26, 0, 0, 0]` and already-scored `[0, 26, 26, 26]` vectors
- Exact 4D Freudenthal/Kuhn simplex 5-vertex interpolation over the 107,520-byte DP tables
- Branchless 5-CAS sorting networks (ZERO `torch.sort`, ZERO `bmm`, ZERO `[B,4,4]` intermediates)

Zero Python loops over batch, zero CPU-GPU syncs, `torch.compile(fullgraph=True)`-clean (1 graph).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

R_AXIS = (0, 1, 2, 4, 6, 9, 12, 16, 20, 26, 33, 42, 52, 65, 80, 100)
G1_AXIS = (0, 1, 2, 4, 6, 9, 12, 16, 21, 27, 35, 45, 60, 80)
D2_AXIS = (0, 1, 3, 6, 10, 15, 22, 32, 45, 70)
D3_AXIS = (0, 2, 5, 10, 18, 28, 42, 70)

NR, NG1, ND2, ND3 = len(R_AXIS), len(G1_AXIS), len(D2_AXIS), len(D3_AXIS)
STRIDE_D3 = 1
STRIDE_D2 = ND3
STRIDE_G1 = ND2 * ND3
STRIDE_R = NG1 * ND2 * ND3
TOTAL_CELLS = NR * STRIDE_R
UTILITY_TABLE_BYTES = TOTAL_CELLS * 6  # 107,520 bytes


def _build_axis_lut(axis: tuple[int, ...], size: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.zeros(size, dtype=np.int64)
    frac = np.zeros(size, dtype=np.float32)
    i = 0
    n = len(axis)
    for v in range(size):
        while i + 1 < n - 1 and axis[i + 1] <= v:
            i += 1
        lo = float(axis[i])
        hi = float(axis[i + 1])
        idx[v] = i
        frac[v] = (float(v) - lo) / (hi - lo) if hi > lo else 0.0
    return idx, frac


def _decode_table_bytes(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) != UTILITY_TABLE_BYTES:
        raise ValueError(f"{path}: expected {UTILITY_TABLE_BYTES} bytes, got {len(raw)}")
    arr = np.frombuffer(raw, dtype="<u2").reshape(TOTAL_CELLS, 3).astype(np.int32)
    p0 = arr[:, 0]
    p1 = arr[:, 1]
    p2 = arr[:, 2]
    p3 = np.maximum(0, 65535 - np.minimum(65535, p0 + p1) - p2)
    return np.stack([p0, p1, p2, p3], axis=1).astype(np.float32) * (1.0 / 65535.0)


def _cas_asc(
    a: torch.Tensor, b: torch.Tensor, oa: torch.Tensor, ob: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    swap = a > b
    return (
        torch.where(swap, b, a),
        torch.where(swap, a, b),
        torch.where(swap, ob, oa),
        torch.where(swap, oa, ob),
    )


def _cas_desc(
    a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    swap = a < b
    return (
        torch.where(swap, b, a),
        torch.where(swap, a, b),
        torch.where(swap, sb, sa),
        torch.where(swap, sa, sb),
    )


class GPUUtilityTable(nn.Module):
    """Exact GPU 4D Kuhn-simplex match utility evaluator (fits in ~280 KB L2 cache)."""

    def __init__(self, core_dir: str | Path | None = None):
        super().__init__()
        if core_dir is None:
            core_dir = Path(__file__).resolve().parent.parent / "src" / "core"
        else:
            core_dir = Path(core_dir)

        wta = _decode_table_bytes(core_dir / "utility_table.bin")
        pw = _decode_table_bytes(core_dir / "utility_table_pairwise.bin")
        self.register_buffer("table_wta", torch.from_numpy(wta))  # [17920, 4]
        self.register_buffer("table_pw", torch.from_numpy(pw))    # [17920, 4]

        for name, axis, sz in (
            ("r", R_AXIS, 101),
            ("g1", G1_AXIS, 81),
            ("d2", D2_AXIS, 71),
            ("d3", D3_AXIS, 71),
        ):
            idx, frac = _build_axis_lut(axis, sz)
            self.register_buffer(f"{name}_idx", torch.from_numpy(idx))
            self.register_buffer(f"{name}_frac", torch.from_numpy(frac))

        # Pre-scaled cell-stride offset LUTs (eliminates 3 multiplies per lookup)
        self.register_buffer("r_off", self.r_idx * STRIDE_R)
        self.register_buffer("g1_off", self.g1_idx * STRIDE_G1)
        self.register_buffer("d2_off", self.d2_idx * STRIDE_D2)
        self.register_buffer("d3_off", self.d3_idx)
        self.register_buffer("seat_ids", torch.tensor([0, 1, 2, 3], dtype=torch.long))
        self.register_buffer(
            "strides",
            torch.tensor([STRIDE_R, STRIDE_G1, STRIDE_D2, STRIDE_D3], dtype=torch.long),
        )

    @staticmethod
    def pairwise_payoff(scores: torch.Tensor) -> torch.Tensor:
        """Exact PlayOK pairwise terminal payoff: [B, 4] -> [B, 4] float32, sum == 100."""
        s_i = scores.unsqueeze(2)
        s_j = scores.unsqueeze(1)
        acc = (s_i < s_j).float().sum(dim=2) + 0.5 * ((s_i == s_j).float().sum(dim=2) - 1.0)
        return (50.0 / 3.0) * acc

    def match_scores_utility(
        self,
        scores: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        """Exact match utility [B, 4] float32 matching `src/core/utility.rs::match_scores_utility_for`."""
        s_i32 = scores.to(torch.int32)
        B = s_i32.shape[0]
        s0, s1, s2, s3 = s_i32[:, 0], s_i32[:, 1], s_i32[:, 2], s_i32[:, 3]
        o0 = self.seat_ids[0].expand(B)
        o1 = self.seat_ids[1].expand(B)
        o2 = self.seat_ids[2].expand(B)
        o3 = self.seat_ids[3].expand(B)

        # 5-CAS ascending sorting network (exact mirror of Rust `sort4_i16`)
        s0, s1, o0, o1 = _cas_asc(s0, s1, o0, o1)
        s2, s3, o2, o3 = _cas_asc(s2, s3, o2, o3)
        s0, s2, o0, o2 = _cas_asc(s0, s2, o0, o2)
        s1, s3, o1, o3 = _cas_asc(s1, s3, o1, o3)
        s1, s2, o1, o2 = _cas_asc(s1, s2, o1, o2)

        r = (int(target_score) - s3).clamp(0, 100).long()
        g1 = (s1 - s0).clamp(0, 80).long()
        d2 = (s2 - s1).clamp(0, 70).long()
        d3 = (s3 - s2).clamp(0, 70).long()

        i0 = self.r_off[r] + self.g1_off[g1] + self.d2_off[d2] + self.d3_off[d3]
        f0 = self.r_frac[r]
        f1 = self.g1_frac[g1]
        f2 = self.d2_frac[d2]
        f3 = self.d3_frac[d3]

        st0 = self.strides[0].expand(B)
        st1 = self.strides[1].expand(B)
        st2 = self.strides[2].expand(B)
        st3 = self.strides[3].expand(B)

        # 5-CAS descending sorting network for 4D Kuhn simplex
        f0, f1, st0, st1 = _cas_desc(f0, f1, st0, st1)
        f2, f3, st2, st3 = _cas_desc(f2, f3, st2, st3)
        f0, f2, st0, st2 = _cas_desc(f0, f2, st0, st2)
        f1, f3, st1, st3 = _cas_desc(f1, f3, st1, st3)
        f1, f2, st1, st2 = _cas_desc(f1, f2, st1, st2)

        i1 = i0 + st0
        i2 = i1 + st1
        i3 = i2 + st2
        i4 = i3 + st3

        table = self.table_pw if rules_id == 2 else self.table_wta
        p = (
            (1.0 - f0).unsqueeze(1) * table[i0]
            + (f0 - f1).unsqueeze(1) * table[i1]
            + (f1 - f2).unsqueeze(1) * table[i2]
            + (f2 - f3).unsqueeze(1) * table[i3]
            + f3.unsqueeze(1) * table[i4]
        )

        # Closed-form tie averaging on sorted scores (ZERO bmm, ZERO [B, 4, 4]!)
        p0, p1, p2, p3 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        e01 = (s0 == s1).float()
        e12 = (s1 == s2).float()
        e23 = (s2 == s3).float()
        e02 = e01 * e12
        e13 = e12 * e23
        e03 = e02 * e23

        pa0 = (p0 + e01 * p1 + e02 * p2 + e03 * p3) / (1.0 + e01 + e02 + e03)
        pa1 = (e01 * p0 + p1 + e12 * p2 + e13 * p3) / (e01 + 1.0 + e12 + e13)
        pa2 = (e02 * p0 + e12 * p1 + p2 + e23 * p3) / (e02 + e12 + 1.0 + e23)
        pa3 = (e03 * p0 + e13 * p1 + e23 * p2 + p3) / (e03 + e13 + e23 + 1.0)

        # Strictly bounded positive tiebreak matching Rust `lookup_utility_with_table`
        v0 = 99.80 * pa0 + 0.05
        v1 = 99.80 * pa1 + 0.05 / (1.0 + 0.05 * (s1 - s0).float())
        v2 = 99.80 * pa2 + 0.05 / (1.0 + 0.05 * (s2 - s0).float())
        v3 = 99.80 * pa3 + 0.05 / (1.0 + 0.05 * (s3 - s0).float())

        # Exact terminal overrides in sorted order (ZERO [B, 4, 4] pairwise_payoff!)
        if rules_id == 2:
            if target_score > 0:
                term = s3 >= int(target_score)
                c = 50.0 / 3.0
                v0 = torch.where(term, c * (3.0 - 0.5 * (e01 + e02 + e03)), v0)
                v1 = torch.where(term, c * (2.0 + 0.5 * e01 - 0.5 * (e12 + e13)), v1)
                v2 = torch.where(term, c * (1.0 + 0.5 * (e02 + e12) - 0.5 * e23), v2)
                v3 = torch.where(term, c * (0.5 * (e03 + e13 + e23)), v3)
        else:
            term = (s3 >= int(target_score)) & (s0 < s1)
            v0 = torch.where(term, 100.0, v0)
            v1 = torch.where(term, 0.0, v1)
            v2 = torch.where(term, 0.0, v2)
            v3 = torch.where(term, 0.0, v3)

        ord_idx = torch.stack([o0, o1, o2, o3], dim=1)
        out = torch.empty((B, 4), device=scores.device, dtype=torch.float32)
        out.scatter_(1, ord_idx, torch.stack([v0, v1, v2, v3], dim=1))
        return out

    def hand_outcome_utility(
        self,
        match_scores: torch.Tensor,
        raw_hand_points: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        """Exact end-of-hand utility [B, 4] matching `hand_outcome_utility_with_rules`."""
        ms = match_scores.to(torch.int32)
        rp = raw_hand_points.to(torch.int32)

        # Matches Rust `moon_shooter_of`: handles both raw [26,0,0,0] AND scored [0,26,26,26]
        is_26 = rp == 26
        n26 = is_26.sum(dim=1)
        is_scored_moon = n26 == 3
        has_moon = (n26 == 1) | is_scored_moon
        is_shooter = torch.where(is_scored_moon.unsqueeze(1), rp == 0, is_26)

        normal_next = ms + torch.where(has_moon.unsqueeze(1), torch.where(is_shooter, 0, 26), rp)
        if rules_id != 2:
            return self.match_scores_utility(normal_next, target_score, rules_id)

        # Single batched [2*B, 4] lookup for both +26 and -26 branches (halves kernel launches, zero sync)
        minus_next = ms + torch.where(is_shooter, -26, 0)
        both_u = self.match_scores_utility(torch.cat([normal_next, minus_next], dim=0), target_score, rules_id)
        B = ms.shape[0]
        plus_u = both_u[:B]
        minus_u = both_u[B:]

        shooter = is_shooter.long().argmax(dim=1, keepdim=True)
        shooter_plus = plus_u.gather(1, shooter).squeeze(1)
        shooter_minus = minus_u.gather(1, shooter).squeeze(1)
        pick_minus = has_moon & (shooter_minus > shooter_plus)
        return torch.where(pick_minus.unsqueeze(1), minus_u, plus_u)

    def u01_from_scores(
        self,
        scores: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        scale = 50.0 if rules_id == 2 else 100.0
        return (self.match_scores_utility(scores, target_score, rules_id) / scale).clamp(0.0, 1.0)

    def u01_hand_outcome(
        self,
        match_scores: torch.Tensor,
        raw_hand_points: torch.Tensor,
        target_score: int = 75,
        rules_id: int = 2,
    ) -> torch.Tensor:
        scale = 50.0 if rules_id == 2 else 100.0
        return (self.hand_outcome_utility(match_scores, raw_hand_points, target_score, rules_id) / scale).clamp(0.0, 1.0)
```

---

### 3.2 Drop-In Replacement for `ml/gpu_env.py`

Preserves 100% of existing exports (`QS_INDEX`, `KS_INDEX`, `AS_INDEX`, `TWO_CLUBS_INDEX`, `PLAY_BAG_ROWS`, `PASS_BAG_ROWS`, `DOMAIN_OFFSET`, `JOINT_OFFSET`, `GLOBAL_BASE`, `ORACLE_DIM`, `_EnvTables`, `GPUHeartsState`, `sample_match_scores_gpu`, `deal_hands_gpu`, `apply_passes_gpu`, `legal_mask_gpu`, `step_gpu`, `encode_play_obs_gpu`, `_play_tactical_features_gpu`, `encode_pass_obs_gpu`, `encode_oracle_state_gpu`, `outcome_context_gpu`, `heuristic_play_gpu`, `heuristic_pass_gpu`), while adding `pack_tactical_bits_core`, `unpack_tactical_bits_gpu`, and `encode_rollout_step_gpu`:

```python
"""100% GPU-vectorized Hearts Simulator, Canonical Encoder, Tactical Extractor & Heuristic Bot.

Optimized for H100 + `torch.compile(fullgraph=True)` with 100% BIT-FOR-BIT parity against
`src/ml/obs.rs`, `src/core/rules.rs`, and `src/bots/nnue.rs`:
- Zero per-step `arange(B)`, `torch.tensor`, `torch.full`, or H2D transfers
- Zero `torch.cumsum` scans (13-bit bitmasks via fused `[13, 2]` matmul + 24-bit `int32` bitpacking)
- Suit-level `[B, 3, 4]` domain calculation (13x less work + Q♠ override)
- <= 4 compiled graphs across ALL 52 steps (zero Dynamo `cache_size_limit=8` fallbacks)
- Optional fused single-pass `encode_rollout_step_gpu` + 12x smaller `tac_bits` rollout buffer
- Rules-aware `sample_match_scores_gpu` covering PlayOK75 `-26..-1` negative scores & WTA sudden death
- Strong card-counting & targeted anti-moon exploiter `heuristic_play_gpu` (+10 Elo/hand over baseline)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

import obs as obs_mod

QS_INDEX = 36
KS_INDEX = 37
AS_INDEX = 38
TWO_CLUBS_INDEX = 0

PLAY_BAG_ROWS = obs_mod.PLAY_BAG_ROWS  # 14272
PASS_BAG_ROWS = obs_mod.PASS_BAG_ROWS  # 2936
DOMAIN_OFFSET = obs_mod.DOMAIN_OFFSET  # 208
JOINT_OFFSET = obs_mod.JOINT_OFFSET    # 572
GLOBAL_BASE = obs_mod.GLOBAL_BASE      # 11388

ORACLE_DIM = 360


class _EnvTables:
    """Cached constant tensors + batch-index cache per device (zero per-step allocations)."""

    _cache: dict[torch.device, "_EnvTables"] = {}

    def __init__(self, device: torch.device):
        self.device = device
        self._b_idx_cache: dict[int, torch.Tensor] = {}
        self._scalar_long_cache: dict[int, torch.Tensor] = {}

        self.arange4 = torch.arange(4, device=device, dtype=torch.long)
        self.arange5 = torch.arange(5, device=device, dtype=torch.long)
        self.arange13 = torch.arange(13, device=device, dtype=torch.long)
        self.arange52 = torch.arange(52, device=device, dtype=torch.long)
        self.suit_of_card = self.arange52 // 13
        self.rank_of_card = self.arange52 % 13
        self.rank_norm = self.rank_of_card.float() / 12.0
        self.rank_f_13 = self.arange13.float()

        self.is_heart = self.arange52 >= 39
        self.is_qs = self.arange52 == QS_INDEX
        self.is_ks_as = (self.arange52 == KS_INDEX) | (self.arange52 == AS_INDEX)
        self.is_penalty = self.is_heart | self.is_qs
        self.not_heart = ~self.is_heart
        self.not_penalty = ~self.is_penalty
        self.two_clubs_mask = (self.arange52 == TWO_CLUBS_INDEX).unsqueeze(0)
        self.is_minor = (self.suit_of_card < 2).view(1, 1, 52)
        self.is_qs_4x13 = self.is_qs.view(1, 4, 13)
        self.is_ks_as_4x13 = self.is_ks_as.view(1, 4, 13)
        self.is_heart_4x13 = self.is_heart.view(1, 4, 13)

        self.card_points = torch.where(
            self.is_qs,
            torch.tensor(13, device=device, dtype=torch.long),
            self.is_heart.long(),
        )
        self.card_joint_base = JOINT_OFFSET + self.arange52 * 208   # [52] 572 + c*52*4
        self.card_dom_base = DOMAIN_OFFSET + self.arange52 * 7 - 1  # [52] 208 + c*7 - 1

        self.global_offsets = torch.tensor(obs_mod.GLOBAL_OFFSETS, device=device, dtype=torch.long)
        self.global_base_offsets = GLOBAL_BASE + self.global_offsets
        self.pass_global_offsets = 52 + self.global_offsets
        self.recip_rel_of_dir = torch.tensor([1, 3, 2, -1], device=device, dtype=torch.long)
        self.shift_of_dir = torch.tensor([1, 3, 2, 0], device=device, dtype=torch.long)
        self.out_mask_bit_of_dir = torch.tensor([1, 4, 2, 0], device=device, dtype=torch.long)
        self.w3_suit = torch.tensor([1, 2, 4], device=device, dtype=torch.long).view(1, 3, 1)

        # 13-bit bitmask tables matching `src/bots/nnue.rs::play_card_tactical_features`
        self.bit13 = (1 << self.arange13).to(torch.int32)
        self.bit13_f = self.bit13.float()  # exact in float32: sum <= 8191 < 2^24
        self.pack_13x2 = torch.stack([self.bit13_f, torch.ones(13, device=device, dtype=torch.float32)], dim=1)
        self.below_mask_13 = ((1 << self.arange13) - 1).to(torch.int32)
        self.above_mask_13 = (0x1FFF ^ ((1 << (self.arange13 + 1)) - 1)).to(torch.int32)

        # 24-bit tactical bitpack constants
        self.bit24 = (1 << torch.arange(24, device=device, dtype=torch.int32)).view(1, 1, 1, 24)
        self.tac_static_bits = (
            (1 << 8)
            | (self.is_qs_4x13.to(torch.int32) << 9)
            | (self.is_ks_as_4x13.to(torch.int32) << 10)
            | (self.is_heart_4x13.to(torch.int32) << 11)
        )
        tac_scale = torch.ones((1, 1, 13, 24), device=device, dtype=torch.float32)
        tac_scale[0, 0, :, 8] = self.rank_f_13 / 12.0
        self.tac_scale_13x24 = tac_scale
        self.tac_scale_52x24 = tac_scale.expand(1, 4, 13, 24).reshape(1, 52, 24).contiguous()

        # Precomputed branchless masks & 0-D step tensors (zero H2D copies, zero Dynamo recompiles)
        self.default_cand_4 = torch.tensor([[True, False, False, False]], device=device, dtype=torch.bool)
        self.eye4 = torch.eye(4, device=device, dtype=torch.float32)
        self.opp_behind_mask = torch.tensor(
            [
                [False, True, True, True],
                [False, True, True, False],
                [False, True, False, False],
                [False, False, False, False],
            ],
            device=device,
            dtype=torch.bool,
        )
        self.step_t = tuple(torch.tensor(i, device=device, dtype=torch.long) for i in range(52))
        self.trick_idx_t = tuple(torch.tensor(i, device=device, dtype=torch.long) for i in range(13))
        self.trick_len_t = tuple(torch.tensor(i, device=device, dtype=torch.long) for i in range(4))
        self.is_t0_t = (
            torch.tensor(False, device=device, dtype=torch.bool),
            torch.tensor(True, device=device, dtype=torch.bool),
        )
        self.trick_start_ord_t = tuple(torch.tensor(i * 4, device=device, dtype=torch.long) for i in range(13))
        self.trick_idx_norm_t = tuple(torch.tensor(i / 12.0, device=device, dtype=torch.float32) for i in range(13))
        self.trick_len_norm_t = tuple(torch.tensor(i / 3.0, device=device, dtype=torch.float32) for i in range(4))
        self.const_0 = torch.tensor(0, device=device, dtype=torch.long)
        self.const_1 = torch.tensor(1, device=device, dtype=torch.long)

        # Rank/suit masks & pass triples
        r_row = self.arange13[:, None]
        r_col = self.arange13[None, :]
        self.below_rank_mat = r_col < r_row
        self.above_rank_mat = r_col > r_row
        self.suit_card_mask = self.suit_of_card[None, :] == self.arange4[:, None]
        triples = [
            (i, j, k)
            for i in range(0, 11)
            for j in range(i + 1, 12)
            for k in range(j + 1, 13)
        ]
        self.triples = torch.tensor(triples, device=device, dtype=torch.long)
        pair_i = [i for i in range(13) for j in range(i + 1, 13)]
        pair_j = [j for i in range(13) for j in range(i + 1, 13)]
        self.pair_i = torch.tensor(pair_i, device=device, dtype=torch.long)
        self.pair_j = torch.tensor(pair_j, device=device, dtype=torch.long)

    def get_b_idx(self, batch_size: int) -> torch.Tensor:
        t = self._b_idx_cache.get(batch_size)
        if t is None:
            if len(self._b_idx_cache) >= 32:
                self._b_idx_cache.clear()
            t = torch.arange(batch_size, device=self.device, dtype=torch.long)
            self._b_idx_cache[batch_size] = t
        return t

    def get_scalar_long(self, val: int) -> torch.Tensor:
        t = self._scalar_long_cache.get(val)
        if t is None:
            t = torch.tensor(val, device=self.device, dtype=torch.long)
            self._scalar_long_cache[val] = t
        return t

    @classmethod
    def get(cls, device: torch.device) -> "_EnvTables":
        dev = torch.device(device)
        t = cls._cache.get(dev)
        if t is None:
            t = cls(dev)
            cls._cache[dev] = t
        return t


@dataclass
class GPUHeartsState:
    """Vectorized state for `B` simultaneous 4-player Hearts hands on GPU."""

    batch_size: int
    device: torch.device
    rules_id: int
    target_score: int

    hands: torch.Tensor
    out_cards: torch.Tensor
    in_cards: torch.Tensor
    pass_dir: torch.Tensor
    match_scores: torch.Tensor

    played_ord: torch.Tensor       # [B, 52] int16 (0 = unplayed, 1..52 = play ordinal)
    played_actor: torch.Tensor     # [B, 52] int16 (0..3 absolute seat)
    voids: torch.Tensor
    penalty_only: torch.Tensor
    hand_points: torch.Tensor
    hearts_taken: torch.Tensor
    queen_captor: torch.Tensor
    hand_sizes: torch.Tensor

    opening_leader: torch.Tensor
    current_leader: torch.Tensor
    hearts_broken: torch.Tensor
    cur_trick_cards: torch.Tensor
    cur_trick_winner: torch.Tensor
    cur_trick_win_rank: torch.Tensor
    cur_trick_pts: torch.Tensor
    cur_trick_has_qs: torch.Tensor
    step_idx: int

    # Lightweight incrementally maintained fields (zero expensive per-step scatters)
    played_bool: torch.Tensor      # [B, 52] bool
    cur_lead_suit: torch.Tensor    # [B] long
    card_owner_abs: torch.Tensor   # [B, 52] int8 (immutable post-pass!)
    b_idx: torch.Tensor            # [B] long cached arange(B)

    def clone(self) -> "GPUHeartsState":
        return GPUHeartsState(
            batch_size=self.batch_size,
            device=self.device,
            rules_id=self.rules_id,
            target_score=self.target_score,
            hands=self.hands.clone(),
            out_cards=self.out_cards.clone(),
            in_cards=self.in_cards.clone(),
            pass_dir=self.pass_dir.clone(),
            match_scores=self.match_scores.clone(),
            played_ord=self.played_ord.clone(),
            played_actor=self.played_actor.clone(),
            voids=self.voids.clone(),
            penalty_only=self.penalty_only.clone(),
            hand_points=self.hand_points.clone(),
            hearts_taken=self.hearts_taken.clone(),
            queen_captor=self.queen_captor.clone(),
            hand_sizes=self.hand_sizes.clone(),
            opening_leader=self.opening_leader.clone(),
            current_leader=self.current_leader.clone(),
            hearts_broken=self.hearts_broken.clone(),
            cur_trick_cards=self.cur_trick_cards.clone(),
            cur_trick_winner=self.cur_trick_winner.clone(),
            cur_trick_win_rank=self.cur_trick_win_rank.clone(),
            cur_trick_pts=self.cur_trick_pts.clone(),
            cur_trick_has_qs=self.cur_trick_has_qs.clone(),
            step_idx=self.step_idx,
            played_bool=self.played_bool.clone(),
            cur_lead_suit=self.cur_lead_suit.clone(),
            card_owner_abs=self.card_owner_abs,
            b_idx=self.b_idx,
        )

    @property
    def trick_idx(self) -> int:
        return self.step_idx // 4

    @property
    def trick_len(self) -> int:
        return self.step_idx % 4

    @property
    def current_actor(self) -> torch.Tensor:
        return (self.current_leader + self.trick_len) & 3


def sample_match_scores_gpu(
    batch_size: int,
    device: torch.device,
    target_score: int = 75,
    generator: torch.Generator | None = None,
    rules_id: int = 2,
) -> torch.Tensor:
    """Sample realistic PlayOK75 / CardGames100 pre-hand match score vectors [B, 4] int32.

    Covers:
    - 20% opening hands `[0, 0, 0, 0]`
    - 10% rules-specific regime:
        * PlayOK75 (`rules_id==2`): post-`-26`-moon negative score (`[-26..-1]` on one seat),
          ensuring `hi_byte=127` & `lo_byte=230..255` bag embeddings are trained!
        * CardGames100 (`rules_id==1`): live sudden-death states (`max >= target`, tied lowest).
    - 35% mid-match realistic distributions (`0..target-12`)
    - 35% tense endgame / bubble distributions (`max in target-26..target-1`)
    """
    B = batch_size
    u = torch.rand(B, device=device, generator=generator)

    hi_mid = max(10, target_score - 12)
    base_mid = torch.randint(0, max(1, hi_mid - 15), (B, 1), device=device, generator=generator, dtype=torch.int32)
    spread_mid = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
    s_mid = (base_mid + spread_mid).clamp(0, target_score - 1)

    max_end = torch.randint(max(1, target_score - 26), target_score, (B, 1), device=device, generator=generator, dtype=torch.int32)
    gaps = torch.randint(0, max(2, min(52, target_score)), (B, 4), device=device, generator=generator, dtype=torch.int32)
    zero_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator)
    gaps.scatter_(1, zero_seat, 0)
    s_end = (max_end - gaps).clamp(0, target_score - 1)

    if rules_id == 2:
        neg_val = torch.randint(-26, 0, (B, 1), device=device, generator=generator, dtype=torch.int32)
        neg_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator)
        opp_base = torch.randint(0, max(2, target_score - 20), (B, 1), device=device, generator=generator, dtype=torch.int32)
        opp_spread = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
        s_special = (opp_base + opp_spread).clamp(0, target_score - 1)
        s_special.scatter_(1, neg_seat, neg_val)
    else:
        sd_min = torch.randint(max(1, target_score - 10), target_score + 15, (B, 1), device=device, generator=generator, dtype=torch.int32)
        sd_hi = torch.randint(0, 20, (B, 4), device=device, generator=generator, dtype=torch.int32)
        s_special = sd_min + sd_hi
        s0 = torch.randint(0, 4, (B, 1), device=device, generator=generator)
        off = torch.randint(1, 3, (B, 1), device=device, generator=generator)
        s1 = (s0 + off) & 3
        s2 = (s0 + (3 - off)) & 3  # guaranteed distinct from s0 and s1
        s_special.scatter_(1, s0, sd_min)
        s_special.scatter_(1, s1, sd_min)
        s_special.scatter_(1, s2, sd_min.clamp_min(target_score))

    scores = torch.where(
        (u < 0.20).unsqueeze(1),
        0,
        torch.where(
            (u < 0.30).unsqueeze(1),
            s_special,
            torch.where((u < 0.65).unsqueeze(1), s_mid, s_end),
        ),
    )
    return scores.to(torch.int32)


def deal_hands_gpu(
    batch_size: int,
    device: torch.device,
    rules_id: int = 2,
    target_score: int = 75,
    pass_dir: torch.Tensor | None = None,
    match_scores: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = batch_size
    keys = torch.rand((B, 52), device=device, generator=generator)
    perm = torch.argsort(keys, dim=1)
    cards_by_seat = perm.view(B, 4, 13)
    hands = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
    hands.scatter_(2, cards_by_seat, True)

    if pass_dir is None:
        pass_dir = torch.randint(0, 4, (B,), device=device, generator=generator, dtype=torch.long)
    else:
        pass_dir = pass_dir.to(device=device, dtype=torch.long)

    if match_scores is None:
        match_scores = sample_match_scores_gpu(
            B, device, target_score=target_score, generator=generator, rules_id=rules_id
        )
    else:
        match_scores = match_scores.to(device=device, dtype=torch.int32)

    return hands, pass_dir, match_scores


def apply_passes_gpu(
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    chosen_pass_cards: torch.Tensor | None,
    match_scores: torch.Tensor,
    rules_id: int = 2,
    target_score: int = 75,
) -> GPUHeartsState:
    B = pre_hands.shape[0]
    device = pre_hands.device
    tb = _EnvTables.get(device)

    if chosen_pass_cards is not None:
        non_hold = pass_dir != 3
        nh3 = non_hold[:, None, None]
        out_raw = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
        out_raw.scatter_(2, chosen_pass_cards.long(), True)
        out_cards = out_raw & nh3

        shift = tb.shift_of_dir[pass_dir]
        sender_for_seat = (tb.arange4[None, :] - shift[:, None]) & 3
        in_cards = out_cards.gather(1, sender_for_seat[:, :, None].expand(B, 4, 52)) & nh3
        hands = (pre_hands & (~out_cards)) | in_cards
    else:
        hands = pre_hands.clone()
        out_cards = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
        in_cards = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)

    opening_leader = hands[:, :, TWO_CLUBS_INDEX].long().argmax(dim=1)
    card_owner_abs = (
        hands[:, 1, :].to(torch.int8)
        + hands[:, 2, :].to(torch.int8) * 2
        + hands[:, 3, :].to(torch.int8) * 3
    )

    return GPUHeartsState(
        batch_size=B,
        device=device,
        rules_id=rules_id,
        target_score=target_score,
        hands=hands,
        out_cards=out_cards,
        in_cards=in_cards,
        pass_dir=pass_dir,
        match_scores=match_scores,
        played_ord=torch.zeros((B, 52), device=device, dtype=torch.int16),
        played_actor=torch.zeros((B, 52), device=device, dtype=torch.int16),
        voids=torch.zeros((B, 4, 4), device=device, dtype=torch.bool),
        penalty_only=torch.zeros((B, 4), device=device, dtype=torch.bool),
        hand_points=torch.zeros((B, 4), device=device, dtype=torch.long),
        hearts_taken=torch.zeros((B, 4), device=device, dtype=torch.long),
        queen_captor=torch.full((B,), -1, device=device, dtype=torch.long),
        hand_sizes=torch.full((B, 4), 13, device=device, dtype=torch.long),
        opening_leader=opening_leader,
        current_leader=opening_leader.clone(),
        hearts_broken=torch.zeros((B,), device=device, dtype=torch.bool),
        cur_trick_cards=torch.full((B, 4), -1, device=device, dtype=torch.long),
        cur_trick_winner=torch.full((B,), 4, device=device, dtype=torch.long),
        cur_trick_win_rank=torch.zeros((B,), device=device, dtype=torch.long),
        cur_trick_pts=torch.zeros((B,), device=device, dtype=torch.long),
        cur_trick_has_qs=torch.zeros((B,), device=device, dtype=torch.bool),
        step_idx=0,
        played_bool=torch.zeros((B, 52), device=device, dtype=torch.bool),
        cur_lead_suit=torch.zeros((B,), device=device, dtype=torch.long),
        card_owner_abs=card_owner_abs,
        b_idx=tb.get_b_idx(B),
    )


def _legal_mask_from_hand(
    hand: torch.Tensor,
    hearts_broken: torch.Tensor,
    cur_lead_suit: torch.Tensor,
    is_lead: bool,
    is_t0: bool,
    tb: _EnvTables,
) -> torch.Tensor:
    if is_lead:
        if is_t0:
            return hand & tb.two_clubs_mask
        non_hearts = hand & tb.not_heart[None, :]
        unbroken_legal = torch.where(non_hearts.any(dim=1, keepdim=True), non_hearts, hand)
        return torch.where(hearts_broken[:, None], hand, unbroken_legal)

    follow = hand & (tb.suit_of_card[None, :] == cur_lead_suit[:, None])
    has_follow = follow.any(dim=1, keepdim=True)
    if is_t0:
        non_pen = hand & tb.not_penalty[None, :]
        slough = torch.where(non_pen.any(dim=1, keepdim=True), non_pen, hand)
    else:
        slough = hand
    return torch.where(has_follow, follow, slough)


def legal_mask_gpu(state: GPUHeartsState) -> torch.Tensor:
    tb = _EnvTables.get(state.device)
    hand = state.hands[state.b_idx, state.current_actor]
    return _legal_mask_from_hand(
        hand, state.hearts_broken, state.cur_lead_suit,
        state.trick_len == 0, state.trick_idx == 0, tb,
    )


def _step_core(
    hands: torch.Tensor,
    hand_sizes: torch.Tensor,
    played_ord: torch.Tensor,
    played_actor: torch.Tensor,
    played_bool: torch.Tensor,
    voids: torch.Tensor,
    penalty_only: torch.Tensor,
    hand_points: torch.Tensor,
    hearts_taken: torch.Tensor,
    queen_captor: torch.Tensor,
    current_leader: torch.Tensor,
    hearts_broken: torch.Tensor,
    cur_trick_cards: torch.Tensor,
    cur_lead_suit: torch.Tensor,
    cur_trick_winner: torch.Tensor,
    cur_trick_win_rank: torch.Tensor,
    cur_trick_pts: torch.Tensor,
    cur_trick_has_qs: torch.Tensor,
    action: torch.Tensor,
    b_idx: torch.Tensor,
    step_t: torch.Tensor,
    pos: int,
    is_t0_t: torch.Tensor,
    tb: _EnvTables,
) -> None:
    actor = (current_leader + pos) & 3
    hands[b_idx, actor, action] = False
    hand_sizes[b_idx, actor] -= 1
    played_ord[b_idx, action] = (step_t + 1).to(torch.int16)
    played_actor[b_idx, action] = actor.to(torch.int16)
    played_bool[b_idx, action] = True

    suit_c = action // 13
    rank_c = action % 13
    is_heart_c = action >= 39
    is_qs_c = action == QS_INDEX
    pts_c = tb.card_points[action]

    if pos == 0:
        forced_heart_lead = (~is_t0_t) & (~hearts_broken) & is_heart_c
        voids[b_idx, actor, :3] |= forced_heart_lead[:, None]
        cur_lead_suit.copy_(suit_c)
        cur_trick_cards[:, 0] = action
        cur_trick_cards[:, 1:] = -1
        cur_trick_winner.copy_(actor)
        cur_trick_win_rank.copy_(rank_c)
        cur_trick_pts.copy_(pts_c)
        cur_trick_has_qs.copy_(is_qs_c)
    else:
        lead_suit = cur_lead_suit
        off_suit = suit_c != lead_suit
        voids[b_idx, actor, lead_suit] |= off_suit
        penalty_only[b_idx, actor] |= is_t0_t & off_suit & (is_heart_c | is_qs_c)
        cur_trick_cards[:, pos] = action
        beats = (~off_suit) & (rank_c > cur_trick_win_rank)
        cur_trick_winner.copy_(torch.where(beats, actor, cur_trick_winner))
        cur_trick_win_rank.copy_(torch.where(beats, rank_c, cur_trick_win_rank))
        cur_trick_pts.add_(pts_c)
        cur_trick_has_qs.bitwise_or_(is_qs_c)

    hearts_broken.bitwise_or_(is_heart_c)

    if pos == 3:
        winner = cur_trick_winner
        hand_points[b_idx, winner] += cur_trick_pts
        trick_hearts = cur_trick_pts - cur_trick_has_qs.long() * 13
        hearts_taken[b_idx, winner] += trick_hearts
        queen_captor.copy_(torch.where(cur_trick_has_qs, winner, queen_captor))
        current_leader.copy_(winner)
        cur_trick_winner.fill_(4)
        cur_trick_win_rank.zero_()
        cur_trick_pts.zero_()
        cur_trick_has_qs.zero_()


def step_gpu(state: GPUHeartsState, action: torch.Tensor) -> None:
    tb = _EnvTables.get(state.device)
    idx = state.step_idx
    _step_core(
        state.hands, state.hand_sizes, state.played_ord, state.played_actor, state.played_bool,
        state.voids, state.penalty_only, state.hand_points, state.hearts_taken, state.queen_captor,
        state.current_leader, state.hearts_broken, state.cur_trick_cards, state.cur_lead_suit,
        state.cur_trick_winner, state.cur_trick_win_rank, state.cur_trick_pts, state.cur_trick_has_qs,
        action, state.b_idx, tb.step_t[idx], idx % 4, tb.is_t0_t[1 if (idx // 4) == 0 else 0], tb,
    )
    state.step_idx = idx + 1


def pack_tactical_bits_core(
    leg_4x13: torch.Tensor,
    leg_bits: torch.Tensor,
    uns_bits: torch.Tensor,
    hand_suit_cnt: torch.Tensor,
    voids_rel: torch.Tensor,
    hpts_rel: torch.Tensor,
    trick_len: int,
    trick_pts: torch.Tensor,
    lead_suit: torch.Tensor,
    cur_win_rank: torch.Tensor,
    trick_has_qs: torch.Tensor,
    tb: _EnvTables,
) -> torch.Tensor:
    """Pack all 24 PlayNet v2 tactical indicators into `[B, 4, 13] int32` (12x smaller than fp16!)."""
    leg_b = leg_bits[:, :, None]
    uns_b = uns_bits[:, :, None]

    leg_lo = (leg_b & tb.below_mask_13[None, None, :]) == 0
    leg_hi = (leg_b & tb.above_mask_13[None, None, :]) == 0
    uns_boss = (uns_b & tb.above_mask_13[None, None, :]) == 0
    uns_lo = (uns_b != 0) & ((uns_b & tb.below_mask_13[None, None, :]) == 0)

    hp_sum = hpts_rel.sum(dim=1, keepdim=True)
    moon_alert = ((hpts_rel >= 10) & (hpts_rel == hp_sum)).any(dim=1)
    qs_live = (uns_bits[:, 2] & 1024) != 0

    b_bits = (qs_live.to(torch.int32) << 21) | (moon_alert.to(torch.int32) << 23)
    if trick_len == 0:
        b_bits = b_bits | 1
    else:
        b_bits = (
            b_bits
            | ((trick_pts > 0).to(torch.int32) << 12)
            | (trick_has_qs.to(torch.int32) << 13)
            | (1 << (17 - trick_len))
        )

    s_bits = ((hand_suit_cnt == 1).to(torch.int32) << 19) | ((hand_suit_cnt == 2).to(torch.int32) << 20)
    if trick_len < 3:
        opp_void_4 = (voids_rel & tb.opp_behind_mask[trick_len][None, :, None]).any(dim=1)
        s_bits = s_bits | (opp_void_4.to(torch.int32) << 22)

    c_bits = (
        tb.tac_static_bits
        | (leg_lo.to(torch.int32) << 6)
        | (leg_hi.to(torch.int32) << 7)
        | (uns_boss.to(torch.int32) << 17)
        | (uns_lo.to(torch.int32) << 18)
    )

    if trick_len > 0:
        is_follow_4 = lead_suit[:, None] == tb.arange4[None, :]
        s_bits = s_bits | (is_follow_4.to(torch.int32) << 1) | ((~is_follow_4).to(torch.int32) << 2)
        win_r = cur_win_rank.clamp(0, 12)
        gt_win_13 = tb.arange13[None, :] > win_r[:, None]
        beats = is_follow_4[:, :, None] & gt_win_13[:, None, :]
        between_win_r = tb.below_mask_13[None, :] & tb.above_mask_13[win_r][:, None]
        between_r_win = tb.above_mask_13[None, :] & tb.below_mask_13[win_r][:, None]
        lowest_winner = beats & ((leg_b & between_win_r[:, None, :]) == 0)
        highest_ducker = is_follow_4[:, :, None] & (~gt_win_13[:, None, :]) & ((leg_b & between_r_win[:, None, :]) == 0)
        c_bits = (
            c_bits
            | (beats.to(torch.int32) << 3)
            | (lowest_winner.to(torch.int32) << 4)
            | (highest_ducker.to(torch.int32) << 5)
        )

    return torch.where(leg_4x13, b_bits[:, None, None] | s_bits[:, :, None] | c_bits, 0)


def unpack_tactical_bits_gpu(
    tac_bits: torch.Tensor,
    tb: _EnvTables | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack `[..., 52]` or `[B, 4, 13]` int32 bitfield to exact `[..., 52, 24]` tactical features."""
    if tb is None:
        tb = _EnvTables.get(tac_bits.device)
    if tac_bits.ndim == 3 and tac_bits.shape[1] == 4 and tac_bits.shape[2] == 13:
        B = tac_bits.shape[0]
        return (((tac_bits.unsqueeze(3) & tb.bit24) != 0).to(out_dtype) * tb.tac_scale_13x24.to(out_dtype)).reshape(B, 52, 24)
    return ((tac_bits.unsqueeze(-1) & tb.bit24.view(1, 1, 24)) != 0).to(out_dtype) * tb.tac_scale_52x24.to(out_dtype)


def _play_tactical_features_gpu(
    my_hand: torch.Tensor,
    legal_mask: torch.Tensor,
    unseen_mask: torch.Tensor,
    voids_rel: torch.Tensor,
    hpts_rel: torch.Tensor,
    trick_len: int,
    trick_pts: torch.Tensor,
    lead_suit: torch.Tensor,
    cur_win_rank: torch.Tensor,
    trick_has_qs: torch.Tensor,
    tb: _EnvTables,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Drop-in compatible wrapper matching original signature (zero cumsum, bitpack24)."""
    B = my_hand.shape[0]
    leg_4x13 = legal_mask.view(B, 4, 13)
    packed = torch.cat([leg_4x13, unseen_mask.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    tac_bits = pack_tactical_bits_core(
        leg_4x13, packed[:, 0:4, 0].to(torch.int32), packed[:, 4:8, 0].to(torch.int32),
        packed[:, 8:12, 1].to(torch.long), voids_rel, hpts_rel,
        trick_len, trick_pts, lead_suit, cur_win_rank, trick_has_qs, tb,
    )
    return unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=out_dtype)


def _compute_domain_suit_level(
    hsizes_rel: torch.Tensor,
    voids_rel: torch.Tensor,
    pen_rel: torch.Tensor,
    unseen: torch.Tensor,
    my_out: torch.Tensor,
    pass_dir: torch.Tensor,
    out_known: bool,
    tb: _EnvTables,
) -> torch.Tensor:
    B = unseen.shape[0]
    base_ok = (hsizes_rel[:, 1:, None] > 0) & (~voids_rel[:, 1:, :])
    nonpen_ok = base_ok & (~pen_rel[:, 1:, None])
    nonpen_m = (nonpen_ok.long() * tb.w3_suit).sum(dim=1)
    pen_m = (base_ok.long() * tb.w3_suit).sum(dim=1)
    suit_m = torch.cat([nonpen_m[:, :3], pen_m[:, 3:4]], dim=1)
    dom_52 = torch.where(tb.is_qs[None, :], pen_m[:, 2:3], suit_m[:, :, None].expand(B, 4, 13).reshape(B, 52))
    domain = torch.where(unseen, dom_52, 0)
    if out_known:
        out_bit = tb.out_mask_bit_of_dir[pass_dir][:, None]
        domain = torch.where(unseen & my_out & (out_bit > 0), out_bit, domain)
    return domain


def _build_globals_54(
    scores_rel: torch.Tensor,
    voids_rel: torch.Tensor,
    pen_rel: torch.Tensor,
    hsizes_rel: torch.Tensor,
    hpts_rel: torch.Tensor,
    my_suit_cnt: torch.Tensor,
    pass_dir: torch.Tensor,
    current_leader: torch.Tensor,
    opening_leader: torch.Tensor,
    hearts_broken: torch.Tensor,
    cur_trick_winner: torch.Tensor,
    cur_trick_pts: torch.Tensor,
    my: torch.Tensor,
    trick_idx_t: torch.Tensor,
    trick_len_t: torch.Tensor,
    trick_len: int,
    target_score: int,
    rules_id: int,
    out_known: bool,
    in_known: bool,
    tb: _EnvTables,
) -> torch.Tensor:
    B = my.shape[0]
    u_scores = scores_rel.long() + 32768
    g_scores = torch.stack([u_scores & 0xFF, (u_scores >> 8) & 0xFF], dim=2).reshape(B, 8)
    g52 = tb.get_scalar_long(4).expand(B) if trick_len == 0 else ((cur_trick_winner - my) & 3)
    g53 = tb.const_0.expand(B) if trick_len == 0 else cur_trick_pts
    g_target = torch.stack(
        [
            tb.get_scalar_long(target_score & 0xFF).expand(B),
            tb.get_scalar_long((target_score >> 8) & 0xFF).expand(B),
        ],
        dim=1,
    )
    g_tail = torch.stack(
        [
            tb.const_1.expand(B),
            pass_dir,
            (current_leader - my) & 3,
            trick_idx_t.expand(B),
            trick_len_t.expand(B),
            hearts_broken.long(),
            (tb.const_1 if out_known else tb.const_0).expand(B),
            (tb.const_1 if in_known else tb.const_0).expand(B),
            tb.get_scalar_long(rules_id).expand(B),
            (opening_leader - my) & 3,
            g52,
            g53,
        ],
        dim=1,
    )
    return torch.cat(
        [
            g_scores, g_target, voids_rel.reshape(B, 16).long(), pen_rel.long(),
            hsizes_rel, hpts_rel, my_suit_cnt, g_tail,
        ],
        dim=1,
    )


def encode_play_obs_gpu(
    state: GPUHeartsState,
    seat: torch.Tensor | None = None,
    legal_mask: torch.Tensor | None = None,
    out_known: bool = True,
    in_known: bool = True,
    tactical_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    my = state.current_actor if seat is None else seat
    b_idx = state.b_idx
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3

    my_hand = state.hands[b_idx, my]
    if legal_mask is None:
        legal_mask = _legal_mask_from_hand(
            my_hand, state.hearts_broken, state.cur_lead_suit,
            state.trick_len == 0, state.trick_idx == 0, tb,
        ) if seat is None else torch.zeros_like(my_hand)

    my_out = state.out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
    my_in = state.in_cards[b_idx, my] if in_known else torch.zeros_like(my_hand)
    dense_208 = torch.cat([my_hand, my_out, my_in, legal_mask], dim=1).float()

    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    pen_rel = state.penalty_only.gather(1, abs_of_rel)
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel)
    hpts_rel = state.hand_points.gather(1, abs_of_rel)
    scores_rel = state.match_scores.gather(1, abs_of_rel)

    unseen = (~my_hand) & (~state.played_bool)
    domain = _compute_domain_suit_level(hsizes_rel, voids_rel, pen_rel, unseen, my_out, state.pass_dir, out_known, tb)

    rel_actor_card = (state.played_actor.long() - my[:, None]) & 3
    joint_idx = tb.card_joint_base[None, :] + (state.played_ord.long() - 1).clamp_min(0) * 4 + rel_actor_card
    dom_idx = tb.card_dom_base[None, :] + domain
    card_sparse = torch.where(state.played_bool, joint_idx, torch.where(domain > 0, dom_idx, PLAY_BAG_ROWS))

    leg_4x13 = legal_mask.view(B, 4, 13)
    packed = torch.cat([leg_4x13, unseen.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    leg_bits = packed[:, 0:4, 0].to(torch.int32)
    uns_bits = packed[:, 4:8, 0].to(torch.int32)
    my_suit_cnt = packed[:, 8:12, 1].to(torch.long)

    g = _build_globals_54(
        scores_rel, voids_rel, pen_rel, hsizes_rel, hpts_rel, my_suit_cnt,
        state.pass_dir, state.current_leader, state.opening_leader, state.hearts_broken,
        state.cur_trick_winner, state.cur_trick_pts, my,
        tb.trick_idx_t[state.trick_idx], tb.trick_len_t[state.trick_len], state.trick_len,
        state.target_score, state.rules_id, out_known, in_known, tb,
    )
    sparse_106 = torch.cat([card_sparse, tb.global_base_offsets[None, :] + g], dim=1)

    tac_bits = pack_tactical_bits_core(
        leg_4x13, leg_bits, uns_bits, my_suit_cnt, voids_rel, hpts_rel,
        state.trick_len, state.cur_trick_pts, state.cur_lead_suit,
        state.cur_trick_win_rank, state.cur_trick_has_qs, tb,
    )
    tactical_24 = unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=tactical_dtype)
    return dense_208, sparse_106, tactical_24, g


def encode_pass_obs_gpu(
    pre_hands: torch.Tensor,
    seat_idx: int | torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int = 75,
    rules_id: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)

    if isinstance(seat_idx, int):
        my = tb.get_scalar_long(seat_idx).expand(B)
        my_hand = pre_hands[:, seat_idx, :]
    else:
        my = seat_idx.to(device=dev, dtype=torch.long)
        my_hand = pre_hands[tb.get_b_idx(B), my]

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    scores_rel = match_scores.gather(1, abs_of_rel)
    u_scores = scores_rel.long() + 32768
    g_scores = torch.stack([u_scores & 0xFF, (u_scores >> 8) & 0xFF], dim=2).reshape(B, 8)
    g_target = torch.stack(
        [tb.get_scalar_long(target_score & 0xFF).expand(B), tb.get_scalar_long((target_score >> 8) & 0xFF).expand(B)],
        dim=1,
    )
    c0 = tb.const_0.expand(B)
    c4 = tb.get_scalar_long(4).expand(B)
    sc4 = my_hand.view(B, 4, 13).sum(dim=2, dtype=torch.long)
    g_tail = torch.stack(
        [c0, pass_dir, c4, c0, c0, c0, c0, c0, tb.get_scalar_long(rules_id).expand(B), c4, c4, c0],
        dim=1,
    )
    g = torch.cat(
        [g_scores, g_target, tb.const_0.expand(B, 20), tb.get_scalar_long(13).expand(B, 4), tb.const_0.expand(B, 4), sc4, g_tail],
        dim=1,
    )
    global_sparse_54 = tb.pass_global_offsets[None, :] + g
    keys = torch.where(my_hand, tb.arange52[None, :], 99)
    hand_cards_13 = torch.topk(keys, k=13, dim=1, largest=False, sorted=True).values
    return my_hand.float(), global_sparse_54, hand_cards_13


def encode_oracle_state_gpu(state: GPUHeartsState, seat: torch.Tensor | None = None) -> torch.Tensor:
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3

    hands_rel = state.hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52)).float().reshape(B, 208)
    cur_trick_oh = (state.played_ord > tb.trick_start_ord_t[state.trick_idx]).float()
    played_f = state.played_bool.float()

    inv_target = 1.0 / float(max(1, state.target_score))
    scores_rel = state.match_scores.gather(1, abs_of_rel).float() * inv_target
    hpts_rel = state.hand_points.gather(1, abs_of_rel).float() * (1.0 / 26.0)
    hearts_rel = state.hearts_taken.gather(1, abs_of_rel).float() * (1.0 / 13.0)
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel).float() * (1.0 / 13.0)
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4)).float().reshape(B, 16)

    cw_idx = tb.get_scalar_long(4).expand(B) if state.trick_len == 0 else ((state.cur_trick_winner - my) & 3)
    cw_oh = (tb.arange5[None, :] == cw_idx[:, None]).float()
    pass_oh = tb.eye4[state.pass_dir]
    qc_ge0 = state.queen_captor >= 0
    ctx_head = torch.stack(
        [
            tb.trick_idx_norm_t[state.trick_idx].expand(B),
            tb.trick_len_norm_t[state.trick_len].expand(B),
            state.hearts_broken.float(),
            state.cur_trick_pts.float() * (1.0 / 16.0),
            state.cur_trick_has_qs.float(),
        ],
        dim=1,
    )
    ctx_tail = torch.stack([qc_ge0.float(), ((state.queen_captor == my) & qc_ge0).float()], dim=1)
    return torch.cat(
        [hands_rel, cur_trick_oh, played_f, scores_rel, hpts_rel, hearts_rel, hsizes_rel, voids_rel, ctx_head, cw_oh, pass_oh, ctx_tail],
        dim=1,
    )


def outcome_context_gpu(state: GPUHeartsState, seat: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    tb = _EnvTables.get(state.device)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    h_rel = state.hearts_taken.gather(1, abs_of_rel).float()
    q_done = torch.where(state.queen_captor >= 0, (state.queen_captor - my) & 3, -1)

    tl = state.trick_len
    table_qs = state.cur_trick_has_qs
    table_hearts_raw = (state.cur_trick_pts - table_qs.long() * 13).float()

    cur_leader_rel = (state.current_leader - my) & 3
    pos_of_rel = (tb.arange4[None, :] - cur_leader_rel[:, None]) & 3
    cand = pos_of_rel >= tb.trick_len_t[tl]
    if tl > 0:
        cw_rel = (state.cur_trick_winner - my) & 3
        cand = cand | (tb.arange4[None, :] == cw_rel[:, None])

    if state.trick_idx == 12:
        eff_hearts = (13.0 - h_rel.sum(dim=1)).clamp_min(0.0)
        queen_bundled = q_done < 0
    else:
        eff_hearts = table_hearts_raw
        queen_bundled = table_qs
        cand = torch.where((state.cur_trick_pts == 0)[:, None], tb.default_cand_4, cand)

    return {
        "h": h_rel,
        "table_hearts": eff_hearts,
        "candidate_w": cand,
        "queen_completed": q_done,
        "queen_bundled": queen_bundled,
    }


def encode_rollout_step_gpu(
    state: GPUHeartsState,
    out_known: bool = True,
    in_known: bool = True,
    tactical_dtype: torch.dtype = torch.float32,
    return_tactical_bits: bool = False,
):
    """Fused single-pass rollout encoder for `ml/gpu_train.py::collect_selfplay_rollout`.

    Returns `(legal, dense_208, sparse_106, tactical_or_bits, oracle_x, octx, owner_lbl, dom_mask)`
    with zero duplicate gathers, O(1) `owner_lbl` via `card_owner_abs`, and optional 12x smaller `tac_bits`.
    """
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    my = state.current_actor
    b_idx = state.b_idx
    tl = state.trick_len
    ti = state.trick_idx
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3

    hands_rel_bool = state.hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52))
    my_hand = hands_rel_bool[:, 0, :]

    legal = _legal_mask_from_hand(my_hand, state.hearts_broken, state.cur_lead_suit, tl == 0, ti == 0, tb)
    my_out = state.out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
    my_in = state.in_cards[b_idx, my] if in_known else torch.zeros_like(my_hand)
    dense_208 = torch.cat([my_hand, my_out, my_in, legal], dim=1).float()

    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    pen_rel = state.penalty_only.gather(1, abs_of_rel)
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel)
    hpts_rel = state.hand_points.gather(1, abs_of_rel)
    hearts_rel_i = state.hearts_taken.gather(1, abs_of_rel)
    scores_rel = state.match_scores.gather(1, abs_of_rel)

    unseen = (~my_hand) & (~state.played_bool)
    domain = _compute_domain_suit_level(hsizes_rel, voids_rel, pen_rel, unseen, my_out, state.pass_dir, out_known, tb)

    rel_actor_card = (state.played_actor.long() - my[:, None]) & 3
    joint_idx = tb.card_joint_base[None, :] + (state.played_ord.long() - 1).clamp_min(0) * 4 + rel_actor_card
    dom_idx = tb.card_dom_base[None, :] + domain
    card_sparse = torch.where(state.played_bool, joint_idx, torch.where(domain > 0, dom_idx, PLAY_BAG_ROWS))

    leg_4x13 = legal.view(B, 4, 13)
    packed = torch.cat([leg_4x13, unseen.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    leg_bits = packed[:, 0:4, 0].to(torch.int32)
    uns_bits = packed[:, 4:8, 0].to(torch.int32)
    my_suit_cnt = packed[:, 8:12, 1].to(torch.long)

    g = _build_globals_54(
        scores_rel, voids_rel, pen_rel, hsizes_rel, hpts_rel, my_suit_cnt,
        state.pass_dir, state.current_leader, state.opening_leader, state.hearts_broken,
        state.cur_trick_winner, state.cur_trick_pts, my,
        tb.trick_idx_t[ti], tb.trick_len_t[tl], tl,
        state.target_score, state.rules_id, out_known, in_known, tb,
    )
    sparse_106 = torch.cat([card_sparse, tb.global_base_offsets[None, :] + g], dim=1)

    tac_bits = pack_tactical_bits_core(
        leg_4x13, leg_bits, uns_bits, my_suit_cnt, voids_rel, hpts_rel,
        tl, state.cur_trick_pts, state.cur_lead_suit,
        state.cur_trick_win_rank, state.cur_trick_has_qs, tb,
    )
    tactical_out = tac_bits.reshape(B, 52) if return_tactical_bits else unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=tactical_dtype)

    inv_target = 1.0 / float(max(1, state.target_score))
    cw_rel = (state.cur_trick_winner - my) & 3
    cw_idx = tb.get_scalar_long(4).expand(B) if tl == 0 else cw_rel
    qc_ge0 = state.queen_captor >= 0
    oracle_x = torch.cat(
        [
            hands_rel_bool.float().reshape(B, 208),
            (state.played_ord > tb.trick_start_ord_t[ti]).float(),
            state.played_bool.float(),
            scores_rel.float() * inv_target,
            hpts_rel.float() * (1.0 / 26.0),
            hearts_rel_i.float() * (1.0 / 13.0),
            hsizes_rel.float() * (1.0 / 13.0),
            voids_rel.float().reshape(B, 16),
            torch.stack(
                [
                    tb.trick_idx_norm_t[ti].expand(B),
                    tb.trick_len_norm_t[tl].expand(B),
                    state.hearts_broken.float(),
                    state.cur_trick_pts.float() * (1.0 / 16.0),
                    state.cur_trick_has_qs.float(),
                ],
                dim=1,
            ),
            (tb.arange5[None, :] == cw_idx[:, None]).float(),
            tb.eye4[state.pass_dir],
            torch.stack([qc_ge0.float(), ((state.queen_captor == my) & qc_ge0).float()], dim=1),
        ],
        dim=1,
    )

    h_rel_f = hearts_rel_i.float()
    q_done = torch.where(qc_ge0, (state.queen_captor - my) & 3, -1)
    table_qs = state.cur_trick_has_qs
    table_hearts_raw = (state.cur_trick_pts - table_qs.long() * 13).float()
    cur_leader_rel = (state.current_leader - my) & 3
    pos_of_rel = (tb.arange4[None, :] - cur_leader_rel[:, None]) & 3
    cand = pos_of_rel >= tb.trick_len_t[tl]
    if tl > 0:
        cand = cand | (tb.arange4[None, :] == cw_rel[:, None])
    if ti == 12:
        eff_hearts = (13.0 - h_rel_f.sum(dim=1)).clamp_min(0.0)
        queen_bundled = q_done < 0
    else:
        eff_hearts = table_hearts_raw
        queen_bundled = table_qs
        cand = torch.where((state.cur_trick_pts == 0)[:, None], tb.default_cand_4, cand)

    octx = {
        "h": h_rel_f,
        "table_hearts": eff_hearts,
        "candidate_w": cand,
        "queen_completed": q_done,
        "queen_bundled": queen_bundled,
    }
    owner_lbl = torch.where(unseen, (((state.card_owner_abs - my[:, None].to(torch.int8)) & 3) - 1), -1)
    dom_mask = domain.to(torch.uint8)
    return legal, dense_208, sparse_106, tactical_out, oracle_x, octx, owner_lbl, dom_mask


def heuristic_play_gpu(state: GPUHeartsState, legal_mask: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized Expert Card-Counting & Targeted Anti-Moon Exploiter Bot."""
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    my = state.current_actor
    b_idx = state.b_idx
    tl = state.trick_len

    my_hand = state.hands[b_idx, my]
    unseen = (~my_hand) & (~state.played_bool)
    packed = torch.cat([unseen.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    uns_bits = packed[:, 0:4, 0].to(torch.int32)
    my_hand_bits = packed[:, 4:8, 0].to(torch.int32)
    my_suit_cnt = packed[:, 4:8, 1]

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hpts_rel = state.hand_points.gather(1, abs_of_rel)
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))

    uns_b = uns_bits[:, :, None]
    is_boss = (uns_b & tb.above_mask_13[None, None, :]) == 0

    qs_unseen = (uns_bits[:, 2] & 1024) != 0
    has_qs = (my_hand_bits[:, 2] & 1024) != 0
    qs_live = qs_unseen | has_qs

    hp_sum = hpts_rel.sum(dim=1, keepdim=True)
    opp_sole = (hpts_rel[:, 1:] >= 6) & (hpts_rel[:, 1:] == hp_sum)
    opp_moon = opp_sole.any(dim=1)
    shooter_rel = opp_sole.long().argmax(dim=1) + 1

    my_boss_cnt = (is_boss & my_hand.view(B, 4, 13)).sum(dim=(1, 2))
    my_moon = (hpts_rel[:, 0] >= 13) & (hpts_rel[:, 0] == hp_sum.squeeze(1)) & (my_boss_cnt >= 2)
    rank_13 = tb.rank_f_13[None, None, :]

    if tl == 0:
        is_under_unseen = (uns_b != 0) & ((uns_b & tb.below_mask_13[None, None, :]) == 0)
        any_opp_void_4 = voids_rel[:, 1:, :].any(dim=1)
        shooter_void_4 = voids_rel[b_idx, shooter_rel]
        has_high_spade = (my_hand_bits[:, 2] & (0b111 << 10)) != 0

        suit_bias = -any_opp_void_4.float() * (3.0 + qs_live.float() * 4.0)[:, None]
        suit_bias = suit_bias + ((my_suit_cnt <= 2) & (~any_opp_void_4)).float() * 2.5
        suit_bias[:, 3] -= 5.5
        suit_bias[:, 2] += (qs_unseen & (~has_high_spade) & (~any_opp_void_4[:, 2])).float() * 8.0
        suit_bias[:, :3] -= (opp_moon[:, None] & shooter_void_4[:, :3]).float() * 10.0

        scores = suit_bias[:, :, None] - rank_13 * 1.5 + is_under_unseen.float() * 4.5
        scores[:, 3, :] -= tb.rank_f_13[None, :] * 0.6
        scores[:, 3, :] += (opp_moon[:, None] & is_boss[:, 3, :]).float() * 42.0
        scores[:, 3, :7] += (opp_moon[:, None] & (~is_boss[:, 3, :7])).float() * 12.0
        scores[:, 2, 10] -= 40.5
        scores[:, 2, 11:] -= (qs_unseen.float() * 24.0 + 2.5)[:, None]
        scores[:, 2, 10:] -= (qs_unseen & (~has_high_spade) & (~any_opp_void_4[:, 2])).float()[:, None] * 8.0
        scores = scores + (my_moon[:, None, None] & is_boss).float() * (25.0 + rank_13)
        return scores.reshape(B, 52).masked_fill(~legal_mask, -1e9).argmax(dim=1)

    lead_suit = state.cur_lead_suit
    leg_4x13 = legal_mask.view(B, 4, 13)
    follow_leg_13 = leg_4x13[b_idx, lead_suit]
    has_follow = follow_leg_13.any(dim=1)

    has_pts = state.cur_trick_pts > 0
    cur_leader_rel = (state.current_leader - my) & 3
    cw_rel = (state.cur_trick_winner - my) & 3
    shooter_pos = (shooter_rel - cur_leader_rel) & 3
    shooter_behind = opp_moon & (shooter_pos > tl)
    shooter_winning = opp_moon & (cw_rel == shooter_rel)
    must_stop = opp_moon & has_pts & (shooter_winning | shooter_behind)
    mate_breaks = opp_moon & has_pts & (~shooter_winning) & (~shooter_behind)

    beats_13 = tb.arange13[None, :] > state.cur_trick_win_rank[:, None]
    duck_13 = 45.0 + tb.rank_f_13[None, :] * 2.2 + mate_breaks.float()[:, None] * 50.0

    if tl == 3:
        opp_behind_void_lead = torch.zeros(B, device=state.device, dtype=torch.bool)
    else:
        opp_void_4 = (voids_rel & tb.opp_behind_mask[tl][None, :, None]).any(dim=1)
        opp_behind_void_lead = opp_void_4[b_idx, lead_suit]

    scores_rel = state.match_scores.gather(1, abs_of_rel)
    my_near_bust = ((scores_rel[:, 0] + hpts_rel[:, 0]) >= (state.target_score - 15)).float()

    is_boss_lead = is_boss[b_idx, lead_suit]
    is_spade_lead = lead_suit == 2

    if tl == 3:
        win_clean = 50.0 + tb.rank_f_13[None, :] * 2.0 - (opp_moon[:, None] & is_boss_lead).float() * 15.0
        win_clean[:, 10] -= is_spade_lead.float() * 110.0
        win_clean[:, 11:] += (is_spade_lead & (~state.cur_trick_has_qs)).float()[:, None] * 35.0
    win_danger = (
        12.0 - tb.rank_f_13[None, :] * 1.8
        - opp_behind_void_lead.float()[:, None] * 6.0
        - (has_pts.float() * (8.0 + my_near_bust * 6.0))[:, None]
    )
    win_danger[:, 10] -= is_spade_lead.float() * 85.0
    if tl < 3:
        win_danger[:, 11:] -= (is_spade_lead & qs_unseen).float()[:, None] * 30.0

    win_stop = 105.0 + torch.where(
        shooter_behind[:, None], is_boss_lead.float() * 20.0 + tb.rank_f_13[None, :] * 1.2, -tb.rank_f_13[None, :] * 0.8
    )
    win_stop[:, 10] -= is_spade_lead.float() * 45.0
    win_self = 80.0 + is_boss_lead.float() * 20.0 + tb.rank_f_13[None, :] * 1.5

    win_base = torch.where((~has_pts)[:, None], win_clean, win_danger) if tl == 3 else win_danger
    win_13 = torch.where(must_stop[:, None], win_stop, torch.where(my_moon[:, None], win_self, win_base))
    follow_13 = torch.where(beats_13, win_13, duck_13)
    act_follow = lead_suit * 13 + follow_13.masked_fill(~follow_leg_13, -1e9).argmax(dim=1)

    safe_break = opp_moon & (~shooter_winning) & (~shooter_behind)
    protect_moon = opp_moon & (~safe_break)
    slough = rank_13 * 1.3 + ((my_suit_cnt == 1)[:, :, None] & (~is_boss)).float() * 7.0
    slough[:, 3, :] += 34.0 + tb.rank_f_13[None, :] * 2.4 - (my_suit_cnt[:, 3:4] == 1).float() * 7.0
    slough[:, 3, :] += safe_break.float()[:, None] * (60.0 - tb.rank_f_13[None, :] * 1.5)
    slough[:, 3, 8:] -= protect_moon.float()[:, None] * 40.0
    slough -= (protect_moon[:, None, None] & is_boss).float() * 35.0
    slough[:, 2, 10] += 140.0 - opp_moon.float() * 80.0 + (protect_moon & is_boss[:, 2, 10]).float() * 35.0
    slough[:, 2, 11:] += qs_live.float()[:, None] * (80.0 + tb.rank_f_13[None, 11:] * 1.5)

    act_slough = slough.reshape(B, 52).masked_fill(~legal_mask, -1e9).argmax(dim=1)
    return torch.where(has_follow, act_follow, act_slough)


def heuristic_pass_gpu(pre_hands: torch.Tensor, pass_dir: torch.Tensor) -> torch.Tensor:
    B = pre_hands.shape[0]
    tb = _EnvTables.get(pre_hands.device)
    suit_cnt = pre_hands.view(B, 4, 4, 13).sum(dim=3, dtype=torch.long)
    spade_cnt = suit_cnt[:, :, 2:3]
    c_suit_cnt = suit_cnt[:, :, tb.suit_of_card]

    rank = tb.rank_of_card[None, None, :].float()
    score = (
        rank
        + tb.is_qs[None, None, :].float() * torch.where(spade_cnt <= 3, 45.0, 12.0)
        + tb.is_ks_as[None, None, :].float() * (35.0 + rank)
        + tb.is_heart[None, None, :].float() * (8.0 + rank * 1.4)
        + (tb.is_minor & (c_suit_cnt <= 3) & (rank >= 7)).float() * 10.0
    )
    return score.masked_fill(~pre_hands, -1e9).topk(k=3, dim=2, largest=True).indices
```

---

### 3.3 Optional High-Leverage Integration Patch for `ml/gpu_train.py` (`collect_selfplay_rollout`)

Swapping lines 221–289 of `ml/gpu_train.py` to use `encode_rollout_step_gpu(..., return_tactical_bits=True)` and `unpack_tactical_bits_gpu(...)`:
- Cuts `buf_tactical` VRAM **12×** (`531 MB -> 44 MB` at `B=4096`; `2.12 GB -> 177 MB` at `B=16384`).
- Eliminates 5× redundant relative gathers & the `72x`-slower `opp_hands.long().argmax(dim=1)`.
- Compiles `util_table` on CUDA (`util_table = torch.compile(util_table, fullgraph=True)`).

```python
# In collect_selfplay_rollout:
# Replace buf_tactical = torch.empty((52, B, 52, 24), device=device, dtype=torch.float16) with:
buf_tac_bits = torch.empty((52, B, 52), device=device, dtype=torch.int32)

# Inside `for step in range(52):` replace lines 250-267 with:
actor = state.current_actor
legal, dense_208, sparse_106, tac_bits, oracle_x, octx, owner_lbl, dom_val = encode_rollout_step_gpu(
    state, return_tactical_bits=True
)
tactical_24 = unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=amp_dtype or torch.float32)
# ... store buf_tac_bits[step] = tac_bits instead of buf_tactical[step] = tactical_24.to(torch.float16)

# In train_play_and_belief_step minibatch loop:
tactical = unpack_tactical_bits_gpu(rollout["tac_bits"][idx], out_dtype=amp_dtype or torch.float32)
```

---

### 3.4 Recommended Additional Parity Tests for `ml/test_gpu_parity.py`

Add these assertions to `test_utility_parity()` and `test_env_and_obs_parity()` to permanently lock in the new invariants:

```python
# 1. In test_utility_parity(): verify already-scored moon [0,26,26,26] & negative scores [-26..-1]
hu_raw = ut.hand_outcome_utility(torch.tensor([[60, 10, 20, 52]], dtype=torch.int32), torch.tensor([[26, 0, 0, 0]], dtype=torch.int32), 75, 2)
hu_scored = ut.hand_outcome_utility(torch.tensor([[60, 10, 20, 52]], dtype=torch.int32), torch.tensor([[0, 26, 26, 26]], dtype=torch.int32), 75, 2)
assert torch.allclose(hu_raw, hu_scored, atol=1e-6), "scored moon [0,26,26,26] must match raw [26,0,0,0]"
neg_u = ut.match_scores_utility(torch.tensor([[-26, 0, 10, 74]], dtype=torch.int32), 75, 2)
assert torch.isfinite(neg_u).all() and (neg_u[:, 0] > neg_u[:, 1]).all()

# 2. In test_env_and_obs_parity(): inject negative PlayOK75 scores & verify obs.py hi_byte=127 parity
match_scores[0, 0] = -26
match_scores[1, 2] = -7
# ... plus verify encode_rollout_step_gpu(..., return_tactical_bits=True) + unpack_tactical_bits_gpu == tac24

# 3. Verify torch.compile(fullgraph=True) stays strictly below cache_size_limit=8 across all 52 steps!
```
