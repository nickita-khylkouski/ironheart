"""IronHeart V4 Pass Architecture: Suit-Equivariant `PassSetTransformerV4` Teacher + Distillable INT8 `PassNetV4Student`.

Implements Recommendation #4 from `ml/opt_reviews/v12_sota_architecture_research.md`:
1. **`PassSetTransformerV4` (Teacher):**
   - Exact **16-token Hopper-aligned sequence**: `13` dealt hand cards + `3` global context tokens
     (`[PASS_DIR]`, `[MATCH_SCORE]`, `[HAND_GLOBAL]`) -> power-of-two `S = 16`, `head_dim = 64`,
     **100% unmasked `F.scaled_dot_product_attention`** for full FlashAttention / cuDNN SDPA on H100/B200.
   - **Exact Structural `C <-> D` Suit Equivariance** (default `strict_cd_equivariant=True`):
     - No positional embeddings on the 13 card tokens (exact permutation equivariance over hand order).
     - 3-class semantic suit role (`Minor={C,D}`, `Spades`, `Hearts`) + per-card within-suit rank-order
       features + an explicit `SuitPoolMix` residual layer inside each block that distinguishes
       same-minor (`C-C` / `D-D`) from cross-minor (`C-D`) holdings with **zero `attn_mask`**.
     - Swapping `Clubs <-> Diamonds` maps every triple score `t -> pi(t)` bit-consistently (`< 1e-5` FP32).
   - **Exact 286-Triple DeepSets + Pairwise-Bilinear + Kept-Profile Head:**
     - Scores all `C(13, 3) = 286` lexicographic triples matching `src/bots/nnue.rs::pass_triples()` and
       `ml/gpu_env.py::_EnvTables.triples` via unary sum + symmetric low-rank bilinear pair synergy +
       permutation-invariant 3-way DeepSets (`sum + max + 24-dim C<->D-invariant kept_profile`) MLP.
2. **`PassNetV4Student` (Distillable INT8 `.ihbn`-Friendly Student):**
   - Uses ONLY IronHeart's zero-alloc Rust NEON/AVX2/WASM `.ihbn` primitives (`OP_EMBED_BAG`,
     `OP_AFFINE`, `CReLU`) with exact Factorized Integer-TF32 QAT (`self.qat = True`).
   - Supports both:
     - **Drop-in 5-descriptor `.ihbn` mode** (`with_triple_res=False`, exports directly via `ihbn.write_ihbn`
       with `MODEL_KIND_PASS` and warm-starts function-preservingly from `PassNetGPU`), and
     - **V4 8-descriptor 3-way Synergy Residual mode** (`with_triple_res=True`, default): adds a zero-init
       3-way `kept_24` CReLU residual (`ctx_d -> 32`, `24 -> 32`, `32 -> 1`, `< 0.015 ms` on CPU NEON)
       plus a training-only `CAB` trunk-alignment bridge projector (discarded on export).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

import ihbn as ihbn_mod
from gpu_env import PASS_BAG_ROWS, QS_INDEX, _EnvTables, encode_pass_obs_gpu
from gpu_models import (
    PAIR_MATRIX_ROWS,
    PassNetGPU,
    _build_triple_pair_idx,
    _pass_interaction_features_gpu,
    crelu,
    qat_embed_bag_crelu,
    qat_linear,
)

# Exact constants matching `src/bots/nnue.rs` & `ml/gpu_env.py`
NUM_PASS_TRIPLES = 286
NUM_PASS_PAIRS = 78
NUM_KEPT_PROFILE_FEATS = 24
NUM_POST_PASS_DELTA_FEATS = 24
NUM_CARD_CONT_FEATS = 12
NUM_SCORE_CTX_FEATS = 20
NUM_SCORE_CTX_FEATS_LEGACY = 16
NUM_HAND_GLOBAL_FEATS = 12

# Proposed V4 `.ihbn` arch_id for 8-descriptor `PassNetV4Student` (5 core + 3-way triple residual).
ARCH_ID_PASS_V4 = 0x0001_0013


# ---------------------------------------------------------------------------
# Exact Lexicographic Triple & C<->D Permutation Utilities
# ---------------------------------------------------------------------------


def build_pass_triples_table() -> np.ndarray:
    """Exact `[286, 3]` lexicographic triple table matching `src/bots/nnue.rs::pass_triples()`."""
    return np.asarray(
        [(i, j, k) for i in range(0, 11) for j in range(i + 1, 12) for k in range(j + 1, 13)],
        dtype=np.int64,
    )


def build_triple_index_lut() -> np.ndarray:
    """Exact `[13, 13, 13]` symmetric lookup mapping any distinct `(i, j, k)` to `0..285` (`-1` invalid)."""
    lut = np.full((13, 13, 13), -1, dtype=np.int64)
    triples = build_pass_triples_table()
    for t, (i, j, k) in enumerate(triples):
        for a, b, c in (
            (i, j, k),
            (i, k, j),
            (j, i, k),
            (j, k, i),
            (k, i, j),
            (k, j, i),
        ):
            lut[a, b, c] = t
    return lut


_TRIPLE_INDEX_LUT_NP = build_triple_index_lut()


def canonical_triple_index_of_cards(
    hand_cards_13: torch.Tensor,
    pass_cards_3: torch.Tensor,
) -> torch.Tensor:
    """Map `[B, 3]` global card IDs to their exact lexicographic triple index in `[0, 286)`.

    `hand_cards_13`: `[B, 13]` ascending card IDs.
    `pass_cards_3`: `[B, 3]` distinct card IDs present in `hand_cards_13` (in any order).
    """
    dev = hand_cards_13.device
    # Match each of the 3 passed cards against the 13 hand positions
    eq = hand_cards_13.unsqueeze(1) == pass_cards_3.unsqueeze(2)  # [B, 3, 13]
    if not bool(eq.any(dim=2).all()):
        raise ValueError("All 3 pass cards must belong to hand_cards_13")
    pos = eq.long().argmax(dim=2)  # [B, 3]
    lut = torch.from_numpy(_TRIPLE_INDEX_LUT_NP).to(device=dev)
    idx = lut[pos[:, 0], pos[:, 1], pos[:, 2]]
    if bool((idx < 0).any()):
        raise ValueError("Pass cards must be 3 distinct cards")
    return idx


def swap_cd_hand_and_triple_perm(
    hand_cards_13: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Clubs <-> Diamonds (`0..12 <-> 13..25`) to `[B, 13]` sorted hands and return exact permutations.

    Returns:
      - `swapped_hand_13`: `[B, 13]` sorted ascending card IDs after `C <-> D` swap.
      - `card_perm`: `[B, 13]` where `swapped_hand_13[b, new_p] == cd_map[hand_cards_13[b, card_perm[b, new_p]]]`.
      - `triple_perm`: `[B, 286]` where triple `t` of the original hand maps to triple `triple_perm[b, t]`
        of `swapped_hand_13[b]`, so equivariant scores satisfy:
        `scores_swapped.gather(1, triple_perm) == scores_orig`.
    """
    dev = hand_cards_13.device
    tb = _EnvTables.get(dev)
    B = hand_cards_13.shape[0]
    mapped = tb.cd_card_perm[hand_cards_13]  # [B, 13] unsorted swapped card IDs
    swapped_hand_13, sort_order = torch.sort(mapped, dim=1)  # [B, 13]
    # Inverse permutation: old position `p` moves to new position `inv_pos[b, p]`
    inv_pos = torch.empty_like(sort_order)
    inv_pos.scatter_(1, sort_order, torch.arange(13, device=dev, dtype=torch.long).unsqueeze(0).expand(B, 13))

    old_tri = tb.triples  # [286, 3]
    new_i = inv_pos[:, old_tri[:, 0]]  # [B, 286]
    new_j = inv_pos[:, old_tri[:, 1]]  # [B, 286]
    new_k = inv_pos[:, old_tri[:, 2]]  # [B, 286]
    lut = torch.from_numpy(_TRIPLE_INDEX_LUT_NP).to(device=dev)
    triple_perm = lut[new_i, new_j, new_k]  # [B, 286]
    return swapped_hand_13, sort_order, triple_perm


# ---------------------------------------------------------------------------
# Configuration & IO Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PassV4TeacherConfig:
    """Hyperparameters for `PassSetTransformerV4` / `PassV5` (64-aligned for H100/B200 Tensor Cores)."""

    d_model: int = 256
    n_heads: int = 4  # head_dim = 64 (optimal for FA3 / cuDNN SDPA)
    d_ff: int = 768   # SwiGLU hidden width (3 * d_model, 64-aligned)
    n_layers: int = 3
    triple_dim: int = 128
    pair_rank: int = 32
    dropout: float = 0.0
    qk_norm: bool = True
    strict_cd_equivariant: bool = True  # Preserves structural C<->D equivariance on all non-2♣/2♦ cards
    include_is_2c: bool = True          # PassV5 fix: expose 2♣ Trick-0 lead flag even with strict_cd_equivariant=True
    use_abs_gap_score_ctx: bool = True  # PassV5 fix: replace redundant rel_gap==-rel_s with abs_gap + bust_danger
    use_post_pass_deltas: bool = True   # PassV5: add exact 286-triple post-pass structural delta features Δ(i,j,k)
    with_util_head: bool = True
    with_moon_heads: bool = True        # PassV5: auxiliary per-triple own_moon & conc_moon BCE heads

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.d_model // self.n_heads != 64:
            raise ValueError(
                f"head_dim={self.d_model // self.n_heads} must be 64 for H100/B200 FA3/cuDNN SDPA parity"
            )
        if self.d_model % 64 != 0 or self.d_ff % 64 != 0 or self.triple_dim % 64 != 0:
            raise ValueError("d_model, d_ff, and triple_dim must be 64-aligned")


@dataclass(frozen=True)
class PassV4StudentConfig:
    """Hyperparameters for `PassNetV4Student` (100% `.ihbn` INT8 `OP_EMBED_BAG` + `OP_AFFINE` + `CReLU`)."""

    bag_d: int = 128
    ctx_d: int = 192
    triple_res_dim: int = 32
    with_triple_res: bool = True
    bridge_teacher_dim: int = 256  # Training-only CAB trunk alignment dimension (0 = disabled)

    def __post_init__(self) -> None:
        if self.bag_d % 64 != 0 or self.ctx_d % 64 != 0:
            raise ValueError("bag_d and ctx_d must be 64-aligned for NEON/AVX2 cache lines & Tensor Cores")
        if self.with_triple_res and self.triple_res_dim % 16 != 0:
            raise ValueError("triple_res_dim must be 16-aligned")


@dataclass
class PassTeacherInputs:
    """Structured lossless inputs for `PassSetTransformerV4`."""

    hand_cards_13: torch.Tensor  # [B, 13] long, sorted ascending 0..51
    pass_dir: torch.Tensor       # [B] long in {0:L, 1:R, 2:A, 3:H}
    scores_rel: torch.Tensor     # [B, 4] float/int match scores rotated to actor seat 0
    target_score: torch.Tensor   # [B] float target score (e.g. 75 or 100)
    rules_id: torch.Tensor       # [B] long in {1, 2, 3}
    allow_moon_minus_26: torch.Tensor  # [B] float in {0, 1}
    qs_breaks_hearts: torch.Tensor     # [B] float in {0, 1}


@dataclass
class PassModelOutput:
    """Unified output for `PassSetTransformerV4` / `PassV5` and `PassNetV4Student`."""

    scores: torch.Tensor               # [B, 286] raw ranking logits
    centered_scores: torch.Tensor      # [B, 286] deal-centered logits (scores - mean)
    util_pred: torch.Tensor | None     # [B, 286] optional auxiliary expected utility residual
    ctx_emb: torch.Tensor | None       # [B, D] global hand/context representation
    card_emb: torch.Tensor | None      # [B, 13, D] contextualized hand card embeddings (Teacher)
    own_moon_logit: torch.Tensor | None = None   # [B, 286] optional P(actor shoots moon) logit
    conc_moon_logit: torch.Tensor | None = None  # [B, 286] optional P(opponent shoots moon) logit


# ---------------------------------------------------------------------------
# Exact 24-Dim C<->D-Invariant Kept/Passed Triple Profile
# ---------------------------------------------------------------------------


def compute_kept_profile_24(hand_cards_13: torch.Tensor) -> torch.Tensor:
    """Compute exact `[B, 286, 24]` strictly `C <-> D`-invariant structural features in `[0, 1]`.

    Every element lies strictly in `[0, 1]`, enabling lossless INT8 activation quantization
    (`round_ties_even(127 * x)` in `[0..127]`) for both `PassSetTransformerV4` and `PassNetV4Student`.

    Feature layout (24 dims):
      0..3:   kept suit lengths (symmetrized minors `min(C,D)/10`, `max(C,D)/10`, `S/10`, `H/10`)
      4..7:   newly created voids (`n_minor_voids/2`, `any_minor_void`, `spade_void`, `heart_void`)
      8..10:  newly created singletons (`n_minor_sing/2`, `spade_sing`, `heart_sing`)
      11..14: Q♠ structure (`kept_has_qs`, `passed_has_qs`, `kept_spades_below_qs/10`, `passed_spades_below_qs/3`)
      15..18: K♠/A♠ structure (`kept_has_ks`, `kept_has_as`, `passed_has_ks`, `passed_has_as`)
      19..20: Heart danger (`passed_hearts_cnt/3`, `passed_high_hearts_cnt/3` for Q♥/K♥/A♥)
      21..23: Suit coherence (`all_same_suit`, `any_same_suit_pair`, `passed_same_minor_pair`)
    """
    dev = hand_cards_13.device
    tb = _EnvTables.get(dev)
    suit = hand_cards_13 // 13  # [B, 13]

    # Hand suit counts [B, 4]
    suit_oh = F.one_hot(suit, num_classes=4).to(torch.int32)  # [B, 13, 4]
    count_h = suit_oh.sum(dim=1)                              # [B, 4]
    count_t = suit_oh[:, tb.triples].sum(dim=2)               # [B, 286, 4]
    count_k = count_h[:, None, :] - count_t                   # [B, 286, 4]

    # Symmetrized minor-suit kept lengths
    kc, kd, ks, kh = count_k[:, :, 0], count_k[:, :, 1], count_k[:, :, 2], count_k[:, :, 3]
    hc = count_h[:, None, 0]
    hd = count_h[:, None, 1]
    hs = count_h[:, None, 2]
    hh = count_h[:, None, 3]

    kept_minor_min = torch.minimum(kc, kd).float() * 0.1
    kept_minor_max = torch.maximum(kc, kd).float() * 0.1
    kept_spades = ks.float() * 0.1
    kept_hearts = kh.float() * 0.1

    void_c = (hc > 0) & (kc == 0)
    void_d = (hd > 0) & (kd == 0)
    n_minor_void = (void_c.float() + void_d.float()) * 0.5
    any_minor_void = (void_c | void_d).float()
    void_s = ((hs > 0) & (ks == 0)).float()
    void_h = ((hh > 0) & (kh == 0)).float()

    sing_c = (hc >= 2) & (kc == 1)
    sing_d = (hd >= 2) & (kd == 1)
    n_minor_sing = (sing_c.float() + sing_d.float()) * 0.5
    sing_s = ((hs >= 2) & (ks == 1)).float()
    sing_h = ((hh >= 2) & (kh == 1)).float()

    # Card-level key indicators
    t_cards = hand_cards_13[:, tb.triples]  # [B, 286, 3]
    t_suits = suit[:, tb.triples]           # [B, 286, 3]

    h_has_qs = (hand_cards_13 == QS_INDEX).any(dim=1, keepdim=True)  # [B, 1]
    h_has_ks = (hand_cards_13 == 37).any(dim=1, keepdim=True)
    h_has_as = (hand_cards_13 == 38).any(dim=1, keepdim=True)

    p_has_qs = (t_cards == QS_INDEX).any(dim=2)
    p_has_ks = (t_cards == 37).any(dim=2)
    p_has_as = (t_cards == 38).any(dim=2)

    k_has_qs = (h_has_qs & (~p_has_qs)).float()
    k_has_ks = (h_has_ks & (~p_has_ks)).float()
    k_has_as = (h_has_as & (~p_has_as)).float()

    is_sp_below = (hand_cards_13 >= 26) & (hand_cards_13 < QS_INDEX)  # [B, 13]
    h_sp_below = is_sp_below.sum(dim=1, keepdim=True)                 # [B, 1]
    p_sp_below = is_sp_below[:, tb.triples].sum(dim=2)                # [B, 286]
    k_sp_below = (h_sp_below - p_sp_below).float() * 0.1

    p_hearts = (t_suits == 3).sum(dim=2).float() / 3.0
    p_hi_hearts = (t_cards >= 49).sum(dim=2).float() / 3.0

    s0, s1, s2 = t_suits[:, :, 0], t_suits[:, :, 1], t_suits[:, :, 2]
    all_same = ((s0 == s1) & (s1 == s2)).float()
    any_pair = ((s0 == s1) | (s1 == s2) | (s0 == s2)).float()
    same_minor_pair = ((count_t[:, :, 0] >= 2) | (count_t[:, :, 1] >= 2)).float()

    return torch.stack(
        [
            kept_minor_min,
            kept_minor_max,
            kept_spades,
            kept_hearts,
            n_minor_void,
            any_minor_void,
            void_s,
            void_h,
            n_minor_sing,
            sing_s,
            sing_h,
            k_has_qs,
            p_has_qs.float(),
            k_sp_below,
            p_sp_below.float() / 3.0,
            k_has_ks,
            k_has_as,
            p_has_ks.float(),
            p_has_as.float(),
            p_hearts,
            p_hi_hearts,
            all_same,
            any_pair,
            same_minor_pair,
        ],
        dim=-1,
    )


def compute_post_pass_delta_features(
    hand_cards_13: torch.Tensor,
    *,
    include_is_2c: bool = True,
) -> torch.Tensor:
    """Compute exact `[B, 286, 24]` post-pass structural delta features `Δ(i, j, k)` across all 286 triples.

    Vectorized without materializing `[B, 286, 10]` kept-hand tensors. Preserves exact `C <-> D`
    equivariance on all non-2♣/2♦ holdings; when `include_is_2c=False`, dims 4..6 are zeroed for
    strict 52-card `C <-> D` equivariance.

    Feature layout (`NUM_POST_PASS_DELTA_FEATS = 24`):
      0..3:   Voids & short-suit creation:
                0: n_voids_created / 3.0
                1: minor_void_created (C or D newly void)
                2: non_spade_void_created (C, D, or H newly void — Q♠ shedding)
                3: min_kept_nonvoid_len / 10.0
      4..6:   2♣ Trick-0 lead-control deltas (gated by `include_is_2c`):
                4: kept_2c
                5: passed_2c
                6: kept_2c_singleton_club (keeping 2♣ as only club -> immediate Trick-1 club void)
      7..12:  Q♠ & A♠/K♠ remaining spade-guard deltas:
                7: passed_qs
                8: kept_qs_unprotected (kept Q♠ with < 3 kept spades below Q♠)
                9: kept_as_unprotected (kept A♠ without Q♠ and < 2 kept spades below Q♠)
               10: kept_ks_unprotected (kept K♠ without Q♠ and < 2 kept spades below Q♠)
               11: spade_guard_deficit = clamp((needed_guards - kept_spades_below_qs) / 3.0, 0, 1)
               12: delta_spade_guards = (kept_spades_below_qs - hand_spades_below_qs) / 3.0  (in [-1, 0])
      13..17: High-heart exposure deltas:
               13: kept_hi_hearts_cnt / 3.0  ({Q♥, K♥, A♥})
               14: kept_low_hearts_cnt / 5.0 ({2♥..6♥}, clamped to [0, 1])
               15: kept_hi_heart_exposure = clamp((1.5 * kept_hi_hearts - kept_low_hearts) / 4.5, 0, 1)
               16: delta_hi_hearts = (kept_hi_hearts_cnt - hand_hi_hearts_cnt) / 3.0  (in [-1, 0])
               17: kept_hearts_all_high (kept_hearts > 0 and zero kept 2♥..8♥)
      18..23: Moon-shot viability & control deltas:
               18: kept_honors_cnt / 10.0     ({Q, K, A} across all suits)
               19: kept_top_controls_cnt / 8.0 ({K, A} across all suits)
               20: kept_max_suit_len / 10.0
               21: kept_heart_honor_ctrl      ({J♥, Q♥, K♥, A♥} / 4.0)
               22: kept_spade_boss_ctrl       ({Q♠, K♠, A♠} / 3.0)
               23: moon_viability_score       (smooth composite control indicator in [0, 1])
    """
    dev = hand_cards_13.device
    tb = _EnvTables.get(dev)
    suit = hand_cards_13 // 13  # [B, 13]
    rank = hand_cards_13 % 13   # [B, 13]

    suit_oh = F.one_hot(suit, num_classes=4).to(torch.int32)  # [B, 13, 4]
    count_h = suit_oh.sum(dim=1)                              # [B, 4]
    count_t = suit_oh[:, tb.triples].sum(dim=2)               # [B, 286, 4]
    count_k = count_h[:, None, :] - count_t                   # [B, 286, 4]

    kc, kd, ks, kh = count_k[:, :, 0], count_k[:, :, 1], count_k[:, :, 2], count_k[:, :, 3]
    hc, hd, hs, hh = count_h[:, None, 0], count_h[:, None, 1], count_h[:, None, 2], count_h[:, None, 3]

    # 1) Voids & short-suit creation
    void_c = (hc > 0) & (kc == 0)
    void_d = (hd > 0) & (kd == 0)
    void_s = (hs > 0) & (ks == 0)
    void_h = (hh > 0) & (kh == 0)
    n_voids_created = (void_c.float() + void_d.float() + void_s.float() + void_h.float()) / 3.0
    minor_void_created = (void_c | void_d).float()
    non_spade_void_created = (void_c | void_d | void_h).float()
    count_k_pos = torch.where(count_k > 0, count_k, torch.full_like(count_k, 13))
    min_kept_nonvoid_len = count_k_pos.amin(dim=2).clamp(0, 10).float() * 0.1

    t_cards = hand_cards_13[:, tb.triples]  # [B, 286, 3]

    # 2) 2♣ lead-control deltas
    if include_is_2c:
        h_has_2c = (hand_cards_13 == 0).any(dim=1, keepdim=True)  # [B, 1]
        p_has_2c = (t_cards == 0).any(dim=2)                      # [B, 286]
        kept_2c_b = h_has_2c & (~p_has_2c)
        kept_2c = kept_2c_b.float()
        passed_2c = p_has_2c.float()
        kept_2c_sing = (kept_2c_b & (kc == 1)).float()
    else:
        z_tri = torch.zeros_like(n_voids_created)
        kept_2c = z_tri
        passed_2c = z_tri
        kept_2c_sing = z_tri

    # 3) Q♠ & A♠/K♠ remaining spade-guard deltas
    h_has_qs = (hand_cards_13 == QS_INDEX).any(dim=1, keepdim=True)
    h_has_ks = (hand_cards_13 == 37).any(dim=1, keepdim=True)
    h_has_as = (hand_cards_13 == 38).any(dim=1, keepdim=True)
    p_has_qs = (t_cards == QS_INDEX).any(dim=2)
    p_has_ks = (t_cards == 37).any(dim=2)
    p_has_as = (t_cards == 38).any(dim=2)
    k_has_qs = h_has_qs & (~p_has_qs)
    k_has_ks = h_has_ks & (~p_has_ks)
    k_has_as = h_has_as & (~p_has_as)

    is_sp_below = ((hand_cards_13 >= 26) & (hand_cards_13 < QS_INDEX)).to(torch.int32)
    h_sp_below = is_sp_below.sum(dim=1, keepdim=True)           # [B, 1]
    p_sp_below = is_sp_below[:, tb.triples].sum(dim=2)          # [B, 286]
    k_sp_below = h_sp_below - p_sp_below                        # [B, 286]

    passed_qs = p_has_qs.float()
    kept_qs_unprot = (k_has_qs & (k_sp_below < 3)).float()
    kept_as_unprot = (k_has_as & (~k_has_qs) & (k_sp_below < 2)).float()
    kept_ks_unprot = (k_has_ks & (~k_has_qs) & (k_sp_below < 2)).float()

    needed_guards = (
        k_has_qs.float() * 3.0
        + (k_has_as & (~k_has_qs)).float() * 2.0
        + (k_has_ks & (~k_has_qs)).float() * 2.0
    ).clamp(0.0, 4.0)
    spade_guard_deficit = ((needed_guards - k_sp_below.float()) / 3.0).clamp(0.0, 1.0)
    delta_spade_guards = (-p_sp_below.float()) / 3.0

    # 4) High-heart exposure deltas
    is_hi_heart = (hand_cards_13 >= 49).to(torch.int32)                                 # Q♥, K♥, A♥
    is_low_heart = ((hand_cards_13 >= 39) & (hand_cards_13 <= 43)).to(torch.int32)      # 2♥..6♥
    is_low_mid_heart = ((hand_cards_13 >= 39) & (hand_cards_13 <= 45)).to(torch.int32)  # 2♥..8♥

    h_hi_h = is_hi_heart.sum(dim=1, keepdim=True)
    p_hi_h = is_hi_heart[:, tb.triples].sum(dim=2)
    k_hi_h = (h_hi_h - p_hi_h).float()

    k_low_h = (is_low_heart.sum(dim=1, keepdim=True) - is_low_heart[:, tb.triples].sum(dim=2)).float()
    k_low_mid_h = is_low_mid_heart.sum(dim=1, keepdim=True) - is_low_mid_heart[:, tb.triples].sum(dim=2)

    kept_hi_hearts_norm = k_hi_h / 3.0
    kept_low_hearts_norm = (k_low_h / 5.0).clamp(0.0, 1.0)
    kept_hi_heart_exposure = ((1.5 * k_hi_h - k_low_h) / 4.5).clamp(0.0, 1.0)
    delta_hi_hearts = (-p_hi_h.float()) / 3.0
    kept_hearts_all_high = ((kh > 0) & (k_low_mid_h == 0)).float()

    # 5) Moon-shot viability & control deltas
    is_honor = (rank >= 10).to(torch.int32)           # Q, K, A
    is_top_ctrl = (rank >= 11).to(torch.int32)        # K, A
    is_heart_honor = (hand_cards_13 >= 48).to(torch.int32)  # J♥, Q♥, K♥, A♥

    k_honors = (is_honor.sum(dim=1, keepdim=True) - is_honor[:, tb.triples].sum(dim=2)).float()
    k_top_ctrl = (is_top_ctrl.sum(dim=1, keepdim=True) - is_top_ctrl[:, tb.triples].sum(dim=2)).float()
    k_heart_honors = (is_heart_honor.sum(dim=1, keepdim=True) - is_heart_honor[:, tb.triples].sum(dim=2)).float()
    k_max_suit = count_k.amax(dim=2).float()

    kept_honors_norm = (k_honors / 10.0).clamp(0.0, 1.0)
    kept_top_ctrl_norm = (k_top_ctrl / 8.0).clamp(0.0, 1.0)
    kept_max_suit_norm = (k_max_suit / 10.0).clamp(0.0, 1.0)
    kept_heart_honor_ctrl = k_heart_honors / 4.0
    kept_spade_boss_ctrl = (k_has_as.float() + k_has_ks.float() + k_has_qs.float()) / 3.0
    moon_viability = (
        (k_top_ctrl / 5.0).clamp(0.0, 1.0) * 0.40
        + kept_heart_honor_ctrl * 0.30
        + kept_spade_boss_ctrl * 0.15
        + (k_max_suit >= 5.0).float() * 0.15
    ).clamp(0.0, 1.0)

    return torch.stack(
        [
            n_voids_created,
            minor_void_created,
            non_spade_void_created,
            min_kept_nonvoid_len,
            kept_2c,
            passed_2c,
            kept_2c_sing,
            passed_qs,
            kept_qs_unprot,
            kept_as_unprot,
            kept_ks_unprot,
            spade_guard_deficit,
            delta_spade_guards,
            kept_hi_hearts_norm,
            kept_low_hearts_norm,
            kept_hi_heart_exposure,
            delta_hi_hearts,
            kept_hearts_all_high,
            kept_honors_norm,
            kept_top_ctrl_norm,
            kept_max_suit_norm,
            kept_heart_honor_ctrl,
            kept_spade_boss_ctrl,
            moon_viability,
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# Feature Extraction Bridge (`pre_hands` -> Teacher & Student Inputs)
# ---------------------------------------------------------------------------


def extract_pass_v4_inputs(
    pre_hands: torch.Tensor,
    seat_idx: int | torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    *,
    target_score: int | torch.Tensor = 75,
    rules_id: int = 3,
    pairwise_qs_breaks: bool = False,
) -> tuple[PassTeacherInputs, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract lossless `PassTeacherInputs` AND Student `(hand_52, global_sparse_54, hand_cards_13)`.

    Zero CPU-GPU syncs; aligns 100% with `gpu_env.py::encode_pass_obs_gpu`.
    """
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)

    hand_52, global_sparse_54, hand_cards_13 = encode_pass_obs_gpu(
        pre_hands,
        seat_idx,
        pass_dir,
        match_scores,
        target_score=target_score,
        rules_id=rules_id,
    )

    if isinstance(seat_idx, int):
        my = tb.get_scalar_long(seat_idx).expand(B)
    else:
        my = seat_idx.to(device=dev, dtype=torch.long)

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    scores_rel = match_scores.gather(1, abs_of_rel).float()

    if isinstance(target_score, torch.Tensor):
        tgt = target_score.to(device=dev, dtype=torch.float32).reshape(B)
    else:
        tgt = torch.full((B,), float(target_score), device=dev, dtype=torch.float32)

    rid_int = int(rules_id)
    rid_t = torch.full((B,), rid_int, device=dev, dtype=torch.long)
    allow_m26 = torch.full((B,), 0.0 if rid_int == 1 else 1.0, device=dev, dtype=torch.float32)
    qs_breaks = torch.full(
        (B,),
        1.0 if (rid_int == 3 or (rid_int == 2 and pairwise_qs_breaks)) else 0.0,
        device=dev,
        dtype=torch.float32,
    )

    teacher_inp = PassTeacherInputs(
        hand_cards_13=hand_cards_13,
        pass_dir=pass_dir.to(device=dev, dtype=torch.long),
        scores_rel=scores_rel,
        target_score=tgt,
        rules_id=rid_t,
        allow_moon_minus_26=allow_m26,
        qs_breaks_hearts=qs_breaks,
    )
    return teacher_inp, hand_52, global_sparse_54, hand_cards_13


# ---------------------------------------------------------------------------
# Transformer Primitives (Unmasked SDPA `head_dim=64` + SwiGLU + SuitPoolMix)
# ---------------------------------------------------------------------------


class _FastRMSNorm(nn.Module):
    """BF16-autocast-friendly RMSNorm matching `arch_v4_transformer.py`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = (int(dim),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class _SwiGLU(nn.Module):
    """Pre-norm SwiGLU FFN with `1 / sqrt(2 * n_layers)` residual projection scaling."""

    def __init__(self, d_model: int, d_ff: int, n_layers: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = float(dropout)
        with torch.no_grad():
            self.w_down.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_layers)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return self.w_down(h)


class _UnmaskedSelfAttentionSDPA(nn.Module):
    """Unmasked Multi-Head Self-Attention (`S=16, head_dim=64`) for peak H100/B200 FlashAttention MFU."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, qk_norm: bool = True, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _FastRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = _FastRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        with torch.no_grad():
            self.out_proj.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_layers)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q, k, v = self.qkv_proj(x).view(B, S, 3, H, Dh).unbind(dim=2)
        q = self.q_norm(q.transpose(1, 2))
        k = self.k_norm(k.transpose(1, 2))
        v = v.transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        # Strictly attn_mask=None -> unlocks FlashAttention / cuDNN SDPA kernels on H100/B200!
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class _EquivariantSuitPoolMix(nn.Module):
    """Suit-grouped mean+max message passing that distinguishes same-minor (`C-C`/`D-D`) vs cross-minor (`C-D`)
    holdings with exact `C <-> D` equivariance and zero SDPA attention masking.
    """

    def __init__(self, d_model: int, n_layers: int):
        super().__init__()
        self.norm = _FastRMSNorm(d_model)
        self.suit_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.suit_role_emb = nn.Embedding(3, d_model)  # 0=Minor(C/D), 1=Spades, 2=Hearts
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("_suit_to_role", torch.tensor([0, 0, 1, 2], dtype=torch.long), persistent=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_layers)))

    def forward(self, card_x: torch.Tensor, card_suit: torch.Tensor) -> torch.Tensor:
        """`card_x`: `[B, 13, D]`, `card_suit`: `[B, 13]` in `{0, 1, 2, 3}`."""
        B, _, D = card_x.shape
        h = self.norm(card_x)
        m_bool = F.one_hot(card_suit, num_classes=4).bool()  # [B, 13, 4]
        m_f = m_bool.to(h.dtype)                             # [B, 13, 4]
        cnt = m_f.sum(dim=1)                                 # [B, 4]
        has_suit = cnt > 0.5                                 # [B, 4]

        # Suit mean: [B, 4, 13] @ [B, 13, D] -> [B, 4, D]
        s_mean = torch.bmm(m_f.transpose(1, 2), h) / cnt.clamp_min(1.0).unsqueeze(-1)
        # Suit max over cards in each suit (masked to -inf on non-members, zeroed on void suits)
        h_exp = h.unsqueeze(1).expand(B, 4, 13, D)
        m_exp = m_bool.transpose(1, 2).unsqueeze(-1)  # [B, 4, 13, 1]
        neg_big = torch.finfo(h.dtype).min if h.dtype.is_floating_point else -1e9
        s_max = h_exp.masked_fill(~m_exp, neg_big).amax(dim=2)
        s_max = torch.where(has_suit.unsqueeze(-1), s_max, torch.zeros_like(s_max))

        role_e = self.suit_role_emb(self._suit_to_role).to(h.dtype).unsqueeze(0)  # [1, 4, D]
        s_ctx = F.silu(self.suit_proj(torch.cat([s_mean, s_max], dim=-1)) + role_e)
        s_ctx = self.out_proj(s_ctx) * has_suit.to(h.dtype).unsqueeze(-1)

        # Broadcast each suit's context back to its member cards
        gathered = s_ctx.gather(1, card_suit.unsqueeze(-1).expand(B, 13, D))
        return card_x + gathered


class _PassTransformerBlock(nn.Module):
    """Pre-RMSNorm Unmasked Self-Attention (`S=16`) + Equivariant SuitPoolMix (cards) + SwiGLU."""

    def __init__(self, cfg: PassV4TeacherConfig):
        super().__init__()
        self.norm1 = _FastRMSNorm(cfg.d_model)
        self.attn = _UnmaskedSelfAttentionSDPA(
            cfg.d_model, cfg.n_heads, n_layers=cfg.n_layers, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.suit_mix = _EquivariantSuitPoolMix(cfg.d_model, n_layers=cfg.n_layers)
        self.norm2 = _FastRMSNorm(cfg.d_model)
        self.ffn = _SwiGLU(cfg.d_model, cfg.d_ff, n_layers=cfg.n_layers, dropout=cfg.dropout)

    def forward(self, seq_16: torch.Tensor, card_suit: torch.Tensor) -> torch.Tensor:
        seq_16 = seq_16 + self.attn(self.norm1(seq_16))
        cards = self.suit_mix(seq_16[:, :13, :], card_suit)
        seq_16 = torch.cat([cards, seq_16[:, 13:, :]], dim=1)
        seq_16 = seq_16 + self.ffn(self.norm2(seq_16))
        return seq_16


# ---------------------------------------------------------------------------
# Teacher: PassSetTransformerV4
# ---------------------------------------------------------------------------


class PassSetTransformerV4(nn.Module):
    """16-Token Suit-Equivariant Set-Transformer Teacher for 3-Card Hearts Passing.

    Sequence layout (`S = 16`, power-of-two aligned for H100/B200 Tensor Cores):
      - Tokens `0..12`: The 13 dealt hand cards (NO positional embeddings -> exact order invariance
        and exact structural `C <-> D` equivariance).
      - Token `13`: `[PASS_DIR]` (pass direction `L/R/A/H` + rules/moon flags).
      - Token `14`: `[MATCH_SCORE]` (normalized relative match scores, target gaps, leader danger).
      - Token `15`: `[HAND_GLOBAL]` (exact `C <-> D`-invariant global hand shape & danger summary).

    Scoring head over all `286` lexicographic triples:
      `score(i, j, k) = u_i + u_j + u_k + P[i,j] + P[i,k] + P[j,k] + DeepSetsMLP(sum, max, ctx, kept_24)`
    """

    def __init__(self, cfg: PassV4TeacherConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else PassV4TeacherConfig()
        D = self.cfg.d_model

        # Map suit 0..3 -> semantic role {0: Minor(C/D), 1: Spades, 2: Hearts}
        self.register_buffer("_suit_to_role", torch.tensor([0, 0, 1, 2], dtype=torch.long), persistent=False)

        # Card token embeddings (exact C<->D equivariant by construction)
        self.rank_emb = nn.Embedding(13, D)
        self.suit_role_emb = nn.Embedding(3, D)   # 0=Minor, 1=Spades, 2=Hearts
        self.suit_len_emb = nn.Embedding(14, D)   # 0..13 cards in this card's suit
        self.rank_above_emb = nn.Embedding(13, D) # 0..12 cards in hand outranking this card in same suit
        self.rank_below_emb = nn.Embedding(13, D) # 0..12 cards in hand below this card in same suit
        self.card_cont_proj = nn.Linear(NUM_CARD_CONT_FEATS, D)

        # 3 Global context token encoders (all strictly C<->D invariant)
        self.pass_dir_emb = nn.Embedding(4, D)  # 0=L, 1=R, 2=A, 3=H
        self.rules_emb = nn.Embedding(4, D)     # 0..3 rules_id
        self.dir_flag_proj = nn.Linear(2, D)    # [allow_moon_minus_26, qs_breaks_hearts]

        score_ctx_dim = NUM_SCORE_CTX_FEATS if self.cfg.use_abs_gap_score_ctx else NUM_SCORE_CTX_FEATS_LEGACY
        self.score_token_enc = nn.Sequential(
            nn.Linear(score_ctx_dim, D),
            _FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.hand_global_enc = nn.Sequential(
            nn.Linear(NUM_HAND_GLOBAL_FEATS, D),
            _FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        # Pre-RMSNorm Transformer blocks over S=16 unmasked sequence
        self.blocks = nn.ModuleList([_PassTransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)])
        self.norm_out = _FastRMSNorm(D)

        # Global context pooling from the 3 context tokens + hand mean
        self.ctx_pool = nn.Sequential(
            nn.Linear(4 * D, D),
            _FastRMSNorm(D),
            nn.SiLU(),
        )

        # Exact 286-Triple Scoring Head:
        # 1) Unary per-card contribution u_i + u_j + u_k
        self.unary_head = nn.Linear(D, 1)
        # 2) Symmetric low-rank bilinear pairwise synergy P[i,j] + P[i,k] + P[j,k]
        self.pair_proj = nn.Linear(D, self.cfg.pair_rank, bias=False)
        self.pair_scale = 1.0 / math.sqrt(float(self.cfg.pair_rank))
        # 3) DeepSets 3-way synergy MLP over pre-projected sum + max + global ctx + kept_profile_24 + post_pass_deltas
        Dt = self.cfg.triple_dim
        self.tri_sum_proj = nn.Linear(D, Dt, bias=False)
        self.tri_max_proj = nn.Linear(D, Dt, bias=False)
        self.tri_ctx_proj = nn.Linear(D, Dt, bias=False)
        self.tri_kept_proj = nn.Linear(NUM_KEPT_PROFILE_FEATS, Dt, bias=True)
        self.tri_delta_proj = (
            nn.Linear(NUM_POST_PASS_DELTA_FEATS, Dt, bias=False)
            if self.cfg.use_post_pass_deltas
            else None
        )
        self.tri_norm = _FastRMSNorm(Dt)
        self.tri_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(Dt, Dt),
            _FastRMSNorm(Dt),
            nn.SiLU(),
        )
        self.tri_score_out = nn.Linear(Dt, 1)
        self.tri_util_out = nn.Linear(Dt, 1) if self.cfg.with_util_head else None
        if self.tri_util_out is not None:
            with torch.no_grad():
                self.tri_util_out.weight.mul_(0.1)
                self.tri_util_out.bias.zero_()
        self.tri_own_moon_out = nn.Linear(Dt, 1) if self.cfg.with_moon_heads else None
        self.tri_conc_moon_out = nn.Linear(Dt, 1) if self.cfg.with_moon_heads else None
        for moon_head in (self.tri_own_moon_out, self.tri_conc_moon_out):
            if moon_head is not None:
                with torch.no_grad():
                    moon_head.weight.mul_(0.1)
                    moon_head.bias.fill_(-3.5)

    def _expose_is_2c(self) -> bool:
        return bool(self.cfg.include_is_2c) or (not bool(self.cfg.strict_cd_equivariant))

    def _build_card_tokens(self, hand_cards_13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `[B, 13, D]` card tokens (`C <-> D`-equivariant on all non-2♣/2♦ cards) + `[B, 13]` suits."""
        suit = hand_cards_13 // 13  # [B, 13] in 0..3
        rank = hand_cards_13 % 13   # [B, 13] in 0..12
        role = self._suit_to_role[suit]  # [B, 13] in {0, 1, 2}

        same_suit = suit[:, :, None] == suit[:, None, :]  # [B, 13, 13]
        suit_len = same_suit.sum(dim=2).clamp(0, 13)      # [B, 13]
        n_above = (same_suit & (rank[:, None, :] > rank[:, :, None])).sum(dim=2).clamp(0, 12)
        n_below = (same_suit & (rank[:, None, :] < rank[:, :, None])).sum(dim=2).clamp(0, 12)

        max_rank = rank[:, None, :].masked_fill(~same_suit, -1).amax(dim=2).clamp(0, 12)
        min_rank = rank[:, None, :].masked_fill(~same_suit, 13).amin(dim=2).clamp(0, 12)

        is_2c = (
            (hand_cards_13 == 0).float()
            if self._expose_is_2c()
            else torch.zeros_like(rank, dtype=torch.float32)
        )
        cont = torch.stack(
            [
                rank.float() / 12.0,
                suit_len.float() / 13.0,
                n_above.float() / 12.0,
                n_below.float() / 12.0,
                max_rank.float() / 12.0,
                min_rank.float() / 12.0,
                (hand_cards_13 == QS_INDEX).float(),
                (hand_cards_13 == 37).float(),
                (hand_cards_13 == 38).float(),
                (suit == 3).float(),
                (hand_cards_13 >= 49).float(),
                is_2c,
            ],
            dim=-1,
        )  # [B, 13, 12]

        tok = (
            self.rank_emb(rank)
            + self.suit_role_emb(role)
            + self.suit_len_emb(suit_len)
            + self.rank_above_emb(n_above)
            + self.rank_below_emb(n_below)
            + self.card_cont_proj(cont.to(self.rank_emb.weight.dtype))
        )
        return tok, suit

    def _build_score_context_feats(self, inp: PassTeacherInputs) -> torch.Tensor:
        """Build match-score context features (`[B, 20]` for PassV5, `[B, 16]` for legacy v4)."""
        s = inp.scores_rel.float()
        tgt = inp.target_score.float().unsqueeze(1).clamp_min(1.0)
        s_norm = s / tgt
        rel_s = (s - s.mean(dim=1, keepdim=True)) / 25.0
        opp_max_frac = s[:, 1:].amax(dim=1, keepdim=True) / tgt
        my_min_gap = (s[:, 0:1] - s.amin(dim=1, keepdim=True)) / 25.0
        is_leader = (s[:, 0:1] <= s.amin(dim=1, keepdim=True) + 1e-6).float()

        if self.cfg.use_abs_gap_score_ctx:
            # PassV5 fix: replace redundant rel_gap (== -rel_s!) with exact absolute distance-to-bust
            # `abs_gap` AND explicit per-seat single-hand bust-danger flags.
            abs_gap = ((tgt - s) / 25.0).clamp(-1.0, 4.0) / 4.0  # [B, 4]
            bust_danger = ((tgt - s) <= 26.0).float()             # [B, 4]
            return torch.cat(
                [
                    s_norm,                  # 4
                    torch.tanh(rel_s),       # 4
                    abs_gap,                 # 4 (non-redundant distance to target_score)
                    bust_danger,             # 4 (1-hand bust danger per relative seat)
                    tgt / 100.0,             # 1
                    opp_max_frac,            # 1
                    torch.tanh(my_min_gap),  # 1
                    is_leader,               # 1 (total = 20)
                ],
                dim=-1,
            )

        gap = (tgt - s) / 25.0
        rel_gap = gap - gap.mean(dim=1, keepdim=True)
        return torch.cat(
            [
                s_norm,                  # 4
                torch.tanh(rel_s),       # 4
                torch.tanh(rel_gap),     # 4 (legacy v4)
                tgt / 100.0,             # 1
                opp_max_frac,            # 1
                torch.tanh(my_min_gap),  # 1
                is_leader,               # 1 (total = 16)
            ],
            dim=-1,
        )

    def _build_global_tokens(self, inp: PassTeacherInputs) -> torch.Tensor:
        """Build `[B, 3, D]` strictly `C <-> D`-invariant global context tokens."""
        dtype = self.rank_emb.weight.dtype
        # Token 13: [PASS_DIR] + rules flags
        dir_flags = torch.stack([inp.allow_moon_minus_26, inp.qs_breaks_hearts], dim=-1).to(dtype)
        tok_dir = (
            self.pass_dir_emb(inp.pass_dir.clamp(0, 3))
            + self.rules_emb(inp.rules_id.clamp(0, 3))
            + self.dir_flag_proj(dir_flags)
        )

        # Token 14: [MATCH_SCORE] (20 PassV5 continuous features with non-redundant abs_gap + bust_danger)
        score_feats = self._build_score_context_feats(inp).to(dtype)
        tok_score = self.score_token_enc(score_feats)

        # Token 15: [HAND_GLOBAL] (12 strictly C<->D-invariant hand features)
        hc = inp.hand_cards_13
        suit = hc // 13
        rank = hc % 13
        sc = F.one_hot(suit, num_classes=4).sum(dim=1).float()  # [B, 4]
        min_minor = torch.minimum(sc[:, 0], sc[:, 1]) / 13.0
        max_minor = torch.maximum(sc[:, 0], sc[:, 1]) / 13.0
        has_qs = (hc == QS_INDEX).any(dim=1).float()
        has_ks = (hc == 37).any(dim=1).float()
        has_as = (hc == 38).any(dim=1).float()
        sp_below = ((hc >= 26) & (hc < QS_INDEX)).sum(dim=1).float() / 10.0
        hi_hearts = (hc >= 49).sum(dim=1).float() / 3.0
        hi_cards = (rank >= 9).sum(dim=1).float() / 13.0  # J/Q/K/A count
        n_voids = (sc == 0).sum(dim=1).float() / 4.0
        n_sing = (sc == 1).sum(dim=1).float() / 4.0
        hand_glob = torch.stack(
            [
                min_minor,
                max_minor,
                sc[:, 2] / 13.0,
                sc[:, 3] / 13.0,
                has_qs,
                has_ks,
                has_as,
                sp_below,
                hi_hearts,
                hi_cards,
                n_voids,
                n_sing,
            ],
            dim=-1,
        ).to(dtype)
        tok_hand = self.hand_global_enc(hand_glob)

        return torch.stack([tok_dir, tok_score, tok_hand], dim=1)  # [B, 3, D]

    def forward(
        self,
        inp: PassTeacherInputs,
        *,
        kept_profile_24: torch.Tensor | None = None,
        post_pass_deltas: torch.Tensor | None = None,
        return_dict: bool = False,
    ) -> PassModelOutput | dict[str, torch.Tensor | None]:
        dev = inp.hand_cards_13.device
        tb = _EnvTables.get(dev)

        card_tok, card_suit = self._build_card_tokens(inp.hand_cards_13)  # [B, 13, D]
        glob_tok = self._build_global_tokens(inp)                         # [B, 3, D]
        seq = torch.cat([card_tok, glob_tok], dim=1)                      # [B, 16, D]

        for blk in self.blocks:
            seq = blk(seq, card_suit)
        seq = self.norm_out(seq)

        h_cards = seq[:, :13, :]  # [B, 13, D]
        h_dir = seq[:, 13, :]
        h_score = seq[:, 14, :]
        h_hand = seq[:, 15, :]
        h_mean = h_cards.mean(dim=1)
        ctx = self.ctx_pool(torch.cat([h_dir, h_score, h_hand, h_mean], dim=-1))  # [B, D]

        tri = tb.triples  # [286, 3]

        # 1) Unary score: u_i + u_j + u_k
        u = self.unary_head(h_cards).squeeze(-1)  # [B, 13]
        unary_tri = u[:, tri].sum(dim=2)          # [B, 286]

        # 2) Symmetric low-rank bilinear pair synergy: P[i,j] + P[i,k] + P[j,k]
        v = self.pair_proj(h_cards)  # [B, 13, R]
        pair_mat = torch.bmm(v, v.transpose(1, 2)) * self.pair_scale  # [B, 13, 13]
        ti, tj, tk = tri[:, 0], tri[:, 1], tri[:, 2]
        pair_tri = pair_mat[:, ti, tj] + pair_mat[:, ti, tk] + pair_mat[:, tj, tk]  # [B, 286]

        # 3) DeepSets 3-way synergy MLP (project before 286-gather for 66x fewer FLOPs!)
        z_sum_card = self.tri_sum_proj(h_cards)  # [B, 13, Dt]
        z_max_card = self.tri_max_proj(h_cards)  # [B, 13, Dt]
        s_sum = z_sum_card[:, tri].sum(dim=2)    # [B, 286, Dt]
        s_max = z_max_card[:, tri].amax(dim=2)   # [B, 286, Dt]

        kp = compute_kept_profile_24(inp.hand_cards_13) if kept_profile_24 is None else kept_profile_24
        tri_in = s_sum + s_max + self.tri_ctx_proj(ctx).unsqueeze(1) + self.tri_kept_proj(kp.to(h_cards.dtype))
        if self.tri_delta_proj is not None:
            deltas = (
                compute_post_pass_delta_features(inp.hand_cards_13, include_is_2c=self._expose_is_2c())
                if post_pass_deltas is None
                else post_pass_deltas
            )
            tri_in = tri_in + self.tri_delta_proj(deltas.to(h_cards.dtype))
        tri_h = self.tri_mlp(self.tri_norm(tri_in))
        res_tri = self.tri_score_out(tri_h).squeeze(-1)  # [B, 286]

        scores = unary_tri + pair_tri + res_tri
        centered = scores - scores.mean(dim=1, keepdim=True)
        util_pred = self.tri_util_out(tri_h).squeeze(-1) if self.tri_util_out is not None else None
        own_moon_logit = self.tri_own_moon_out(tri_h).squeeze(-1) if self.tri_own_moon_out is not None else None
        conc_moon_logit = self.tri_conc_moon_out(tri_h).squeeze(-1) if self.tri_conc_moon_out is not None else None

        out = PassModelOutput(
            scores=scores,
            centered_scores=centered,
            util_pred=util_pred,
            ctx_emb=ctx,
            card_emb=h_cards,
            own_moon_logit=own_moon_logit,
            conc_moon_logit=conc_moon_logit,
        )
        return out.__dict__ if return_dict else out


# ---------------------------------------------------------------------------
# Student: PassNetV4Student (100% `.ihbn` INT8 Compatible, Zero-Alloc Rust Path)
# ---------------------------------------------------------------------------


class PassNetV4Student(nn.Module):
    """Compact, Distillable INT8 `.ihbn` Pass Ranker Student.

    Uses ONLY `OP_EMBED_BAG` + `OP_AFFINE` + `CReLU` so inference executes in `< 0.05 ms`
    on Rust NEON/AVX2/WASM with zero heap allocations:
      - Desc 0 (`OP_EMBED_BAG`): `bag [2936, bag_d]` + CReLU
      - Desc 1 (`OP_AFFINE`): `context [ctx_d, bag_d]` + CReLU
      - Desc 2 (`OP_AFFINE`): `single [52, ctx_d]`
      - Desc 3 (`OP_AFFINE`): `interaction [16, ctx_d]` (matches `nnue.rs::interaction_features`)
      - Desc 4 (`OP_AFFINE`): `pair [3978, ctx_d]` (78-row gather in Rust, matches `nnue.rs::pair_scores_gathered`)
      - Optional V4 3-way Synergy Residual (`with_triple_res=True`):
        - Desc 5 (`OP_AFFINE`): `triple_ctx [triple_res_dim, ctx_d]`
        - Desc 6 (`OP_AFFINE`): `triple_kept [triple_res_dim, 24]` (inputs strictly in `[0, 1]`)
        - Desc 7 (`OP_AFFINE`): `triple_out [1, triple_res_dim]` (zero-init for bit-exact warm-start!)
      - Training-only `CAB` Bridge (`bridge_proj: ctx_d -> bridge_teacher_dim`, discarded on `.ihbn` export).
    """

    def __init__(self, cfg: PassV4StudentConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else PassV4StudentConfig()
        self.qat = False

        self.bag = nn.Embedding(PASS_BAG_ROWS, self.cfg.bag_d)
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bag_bias = nn.Parameter(torch.zeros(self.cfg.bag_d))
        self.context = nn.Linear(self.cfg.bag_d, self.cfg.ctx_d)
        self.single = nn.Linear(self.cfg.ctx_d, 52)
        self.interaction = nn.Linear(self.cfg.ctx_d, 16)
        self.pair = nn.Linear(self.cfg.ctx_d, PAIR_MATRIX_ROWS)

        if self.cfg.with_triple_res:
            R = self.cfg.triple_res_dim
            self.triple_ctx = nn.Linear(self.cfg.ctx_d, R)
            self.triple_kept = nn.Linear(NUM_KEPT_PROFILE_FEATS, R, bias=False)
            self.triple_out = nn.Linear(R, 1)
            with torch.no_grad():
                self.triple_out.weight.zero_()
                self.triple_out.bias.zero_()
        else:
            self.triple_ctx = None
            self.triple_kept = None
            self.triple_out = None

        self.bridge_proj = (
            nn.Linear(self.cfg.ctx_d, self.cfg.bridge_teacher_dim)
            if self.cfg.bridge_teacher_dim > 0
            else None
        )
        self.register_buffer("_triple_pair_idx", torch.from_numpy(_build_triple_pair_idx()), persistent=False)

    def _lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        return qat_linear(x, lin.weight, lin.bias) if self.qat else F.linear(x, lin.weight, lin.bias)

    def _lin_nobias(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        if self.qat:
            zero_b = torch.zeros(lin.out_features, device=x.device, dtype=torch.float32)
            return qat_linear(x, lin.weight, zero_b)
        return F.linear(x, lin.weight, None)

    def trunk(self, hand_52: torch.Tensor, global_sparse_54: torch.Tensor) -> torch.Tensor:
        """INT8-QAT-compatible trunk returning `[B, ctx_d]` CReLU activations in `[0, 1]`."""
        if self.qat:
            h = qat_embed_bag_crelu(hand_52, global_sparse_54, self.bag.weight, self.bag_bias, n_bin=52)
            return crelu(qat_linear(h, self.context.weight, self.context.bias))
        w_bag = self.bag.weight
        h_hand = torch.mm(hand_52.to(w_bag.dtype), w_bag[:52])
        h_glob = F.embedding_bag(global_sparse_54, w_bag, mode="sum")
        h = crelu(h_hand + h_glob + self.bag_bias.to(h_glob.dtype))
        return crelu(F.linear(h, self.context.weight, self.context.bias))

    def forward(
        self,
        hand_52: torch.Tensor,
        global_sparse_54: torch.Tensor,
        hand_cards_13: torch.Tensor,
        pass_dir: torch.Tensor,
        *,
        kept_profile_24: torch.Tensor | None = None,
        return_output: bool = False,
    ) -> torch.Tensor | PassModelOutput:
        """Compute `[B, 286]` pass scores (returns tensor by default for drop-in `choose_passes_net` parity)."""
        tb = _EnvTables.get(hand_52.device)
        z = self.trunk(hand_52, global_sparse_54)  # [B, ctx_d] in [0, 1]
        a = self._lin(z, self.single)              # [B, 52]
        g = self._lin(z, self.interaction)         # [B, 16]

        dir_safe = pass_dir.clamp(0, 2)
        ci = hand_cards_13[:, tb.pair_i]           # [B, 78]
        cj = hand_cards_13[:, tb.pair_j]           # [B, 78]
        pair_rows = dir_safe.unsqueeze(1) * 1326 + (cj * (cj - 1) // 2 + ci)
        pair_scores = self._lin(z, self.pair).gather(1, pair_rows)  # [B, 78]

        a_hand = a.gather(1, hand_cards_13)        # [B, 13]
        s = a_hand[:, tb.triples].sum(dim=2) + pair_scores[:, self._triple_pair_idx].sum(dim=2)
        feats = _pass_interaction_features_gpu(hand_cards_13, tb, out_dtype=g.dtype)
        scores = s + (feats * g.unsqueeze(1)).sum(dim=2)

        if self.triple_ctx is not None and self.triple_kept is not None and self.triple_out is not None:
            kp = compute_kept_profile_24(hand_cards_13) if kept_profile_24 is None else kept_profile_24
            g_ctx = self._lin(z, self.triple_ctx).unsqueeze(1)         # [B, 1, R]
            g_kp = self._lin_nobias(kp.to(z.dtype), self.triple_kept)  # [B, 286, R]
            h_tri = crelu(g_ctx + g_kp)                                # [B, 286, R] in [0, 1]
            res = self._lin(h_tri, self.triple_out).squeeze(-1)        # [B, 286]
            scores = scores + res

        if not return_output:
            return scores
        ctx_bridge = self.bridge_proj(z) if self.bridge_proj is not None else z
        return PassModelOutput(
            scores=scores,
            centered_scores=scores - scores.mean(dim=1, keepdim=True),
            util_pred=None,
            ctx_emb=ctx_bridge,
            card_emb=None,
        )

    @torch.no_grad()
    def warm_start_from_v3(self, v3_pass: PassNetGPU) -> None:
        """Function-preserving block-zero warm-start from `PassNetGPU` (`64 -> 128` -> `bag_d -> ctx_d`)."""
        b0, c0 = v3_pass.bag_d, v3_pass.ctx_d
        if b0 > self.cfg.bag_d or c0 > self.cfg.ctx_d:
            raise ValueError(f"Cannot shrink ({b0}->{c0}) into ({self.cfg.bag_d}->{self.cfg.ctx_d})")

        self.bag.weight[:, :b0].copy_(v3_pass.bag.weight)
        if self.cfg.bag_d > b0:
            nn.init.normal_(self.bag.weight[:, b0:], std=0.03)
        self.bag_bias[:b0].copy_(v3_pass.bag_bias)
        if self.cfg.bag_d > b0:
            self.bag_bias[b0:].fill_(0.5)

        self.context.weight[:c0, :b0].copy_(v3_pass.context.weight)
        self.context.weight[:c0, b0:].zero_()
        if self.cfg.ctx_d > c0:
            nn.init.normal_(self.context.weight[c0:, :], std=1.0 / math.sqrt(self.cfg.bag_d))
        self.context.bias[:c0].copy_(v3_pass.context.bias)
        if self.cfg.ctx_d > c0:
            self.context.bias[c0:].fill_(0.5)

        for dst, src in (
            (self.single, v3_pass.single),
            (self.interaction, v3_pass.interaction),
            (self.pair, v3_pass.pair),
        ):
            dst.weight[:, :c0].copy_(src.weight)
            dst.weight[:, c0:].zero_()
            dst.bias.copy_(src.bias)

        if self.triple_out is not None:
            self.triple_out.weight.zero_()
            self.triple_out.bias.zero_()

    def build_ihbn_descriptors(self) -> list[dict]:
        """Quantize all deployable layers into INT8 `.ihbn` descriptors (5 compat or 8 V4)."""
        def _q_emb(w: torch.Tensor, b: torch.Tensor) -> dict:
            q, s = ihbn_mod.quantize_weights(w.detach().cpu().float().numpy(), per="col")
            return {
                "op": ihbn_mod.OP_EMBED_BAG,
                "rows": int(q.shape[0]),
                "cols": int(q.shape[1]),
                "q": q,
                "scales": s,
                "biases": b.detach().cpu().float().numpy(),
            }

        def _q_aff(lin: nn.Linear) -> dict:
            w_np = lin.weight.detach().cpu().float().numpy()
            b_np = (
                lin.bias.detach().cpu().float().numpy()
                if lin.bias is not None
                else np.zeros(lin.out_features, dtype=np.float32)
            )
            q, s = ihbn_mod.quantize_weights(w_np, per="row")
            return {
                "op": ihbn_mod.OP_AFFINE,
                "rows": int(q.shape[0]),
                "cols": int(q.shape[1]),
                "q": q,
                "scales": s,
                "biases": b_np,
            }

        descs = [
            _q_emb(self.bag.weight, self.bag_bias),
            _q_aff(self.context),
            _q_aff(self.single),
            _q_aff(self.interaction),
            _q_aff(self.pair),
        ]
        if self.triple_ctx is not None and self.triple_kept is not None and self.triple_out is not None:
            descs.extend([_q_aff(self.triple_ctx), _q_aff(self.triple_kept), _q_aff(self.triple_out)])
        return descs

    def ihbn_size_bytes(self) -> int:
        """Exact byte size of the 16-byte-aligned INT8 `.ihbn` payload."""
        descs = self.build_ihbn_descriptors()
        cursor = ihbn_mod.HEADER_LEN + len(descs) * ihbn_mod.DESCRIPTOR_LEN
        for d in descs:
            for blob_len in (d["q"].nbytes, d["scales"].nbytes, d["biases"].nbytes):
                cursor = (cursor + 15) & ~15
                cursor += blob_len
        return cursor

    def export_ihbn_compat(self, rules_id: int = 3) -> bytes:
        """Export standard 5-descriptor `.ihbn` bytes (validates directly against `ihbn.read_ihbn`)."""
        if self.cfg.with_triple_res:
            raise ValueError("export_ihbn_compat requires with_triple_res=False (5-descriptor ABI)")
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_PASS, rules_id, self.build_ihbn_descriptors())

    def export_ihbn_v4(self, rules_id: int = 3) -> bytes:
        """Export 8-descriptor (or 5-descriptor wide) `ARCH_ID_PASS_V4 (0x0001_0013)` `.ihbn` bytes
        matching `src/ml/ihbn.rs` & `src/bots/nnue.rs::PassRankerNet::from_ihbn_bytes` byte-for-byte.
        """
        return write_ihbn_pass_v4(rules_id, self.build_ihbn_descriptors(), arch_id=ARCH_ID_PASS_V4)


def write_ihbn_pass_v4(
    rules_id: int,
    descriptors: list[dict],
    arch_id: int = ARCH_ID_PASS_V4,
) -> bytes:
    """Serialize 5- or 8-descriptor `MODEL_KIND_PASS` (`ARCH_ID_PASS_V4 = 0x0001_0013`) `.ihbn` bytes.

    Exact byte-for-byte mirror of `src/ml/ihbn.rs::write_ihbn_bytes` and `ml/ihbn.py::write_ihbn`
    with support for `ARCH_ID_PASS_V4` (`desc_count in {5, 8}`).
    """
    import binascii
    import struct

    n = len(descriptors)
    arch_id = int(arch_id)
    if arch_id == ARCH_ID_PASS_V4:
        if n not in (5, 8):
            raise ValueError(f"ARCH_ID_PASS_V4 requires 5 or 8 descriptors, got {n}")
    elif arch_id == 0x0001_0003:
        if n != 5:
            raise ValueError(f"ARCH_ID_PASS_V3 requires 5 descriptors, got {n}")
    else:
        raise ValueError(f"Unsupported pass arch_id: {arch_id:#x}")

    cursor = ihbn_mod.HEADER_LEN + n * ihbn_mod.DESCRIPTOR_LEN
    payloads: list[tuple[int, bytes]] = []
    infos: list[tuple[int, int, dict[str, int], int]] = []
    for i, d in enumerate(descriptors):
        q = np.ascontiguousarray(d["q"], dtype=np.int8)
        scales = np.ascontiguousarray(d["scales"], dtype=np.float32).ravel()
        biases = np.ascontiguousarray(d["biases"], dtype=np.float32).ravel()
        rows, cols = q.shape
        vec = cols if d["op"] == ihbn_mod.OP_EMBED_BAG else rows
        if scales.shape != (vec,) or biases.shape != (vec,):
            raise ValueError(f"descriptor {i}: scale/bias length must be {vec}")
        if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
            raise ValueError(f"descriptor {i}: scales must be positive finite")
        if not np.all(np.isfinite(biases)):
            raise ValueError(f"descriptor {i}: biases must be finite")
        offs: dict[str, int] = {}
        for kind, blob in (("q", q.tobytes()), ("scale", scales.tobytes()), ("bias", biases.tobytes())):
            cursor = (cursor + 15) & ~15
            offs[kind] = cursor
            payloads.append((cursor, blob))
            cursor += len(blob)
        infos.append((rows, cols, offs, len(q.tobytes())))

    total = cursor
    buf = bytearray(total)
    buf[0:4] = b"IHBN"
    struct.pack_into("<H", buf, 4, ihbn_mod.IHBN_VERSION)
    buf[6] = ihbn_mod.MODEL_KIND_PASS
    buf[7] = ihbn_mod.IHBN_QUANT
    struct.pack_into("<I", buf, 8, ihbn_mod.OBS_SCHEMA)
    struct.pack_into("<I", buf, 12, int(rules_id))
    struct.pack_into("<I", buf, 16, arch_id)
    struct.pack_into("<I", buf, 20, n)
    struct.pack_into("<I", buf, 24, total)
    for i, d in enumerate(descriptors):
        rows, cols, offs, q_len = infos[i]
        o = ihbn_mod.HEADER_LEN + i * ihbn_mod.DESCRIPTOR_LEN
        struct.pack_into("<H", buf, o, i)
        buf[o + 2] = int(d["op"])
        buf[o + 3] = 0
        struct.pack_into("<I", buf, o + 4, rows)
        struct.pack_into("<I", buf, o + 8, cols)
        struct.pack_into("<I", buf, o + 12, offs["q"])
        struct.pack_into("<I", buf, o + 16, offs["scale"])
        struct.pack_into("<I", buf, o + 20, offs["bias"])
        struct.pack_into("<I", buf, o + 24, q_len)
        struct.pack_into("<I", buf, o + 28, 0)
    for off, blob in payloads:
        buf[off : off + len(blob)] = blob
    crc = binascii.crc32(bytes(buf[ihbn_mod.HEADER_LEN :])) & 0xFFFFFFFF
    struct.pack_into("<I", buf, 28, crc)
    return bytes(buf)


def read_ihbn_pass_v4(data: bytes) -> dict:
    """Parse and strictly validate a v3 (5-desc) or v4 (`ARCH_ID_PASS_V4`, 5- or 8-desc) pass `.ihbn`."""
    import binascii
    import struct

    if len(data) < ihbn_mod.HEADER_LEN:
        raise ValueError("short header")
    if data[0:4] != b"IHBN":
        raise ValueError("bad magic")
    (version,) = struct.unpack_from("<H", data, 4)
    if version != ihbn_mod.IHBN_VERSION:
        raise ValueError(f"unsupported version {version}")
    model_kind, quant = data[6], data[7]
    if model_kind != ihbn_mod.MODEL_KIND_PASS or quant != ihbn_mod.IHBN_QUANT:
        raise ValueError(f"expected MODEL_KIND_PASS/INT8, got kind={model_kind} quant={quant}")
    schema, rules_id, arch_id, count, file_len, crc = struct.unpack_from("<6I", data, 8)
    if schema != ihbn_mod.OBS_SCHEMA:
        raise ValueError(f"schema mismatch {schema:#x}")
    arch_ok = (arch_id == 0x0001_0003 and count == 5) or (arch_id == ARCH_ID_PASS_V4 and count in (5, 8))
    if not arch_ok:
        raise ValueError(f"pass arch mismatch: arch={arch_id:#x} count={count}")
    if file_len != len(data):
        raise ValueError(f"file_len {file_len} != actual {len(data)}")
    if (binascii.crc32(data[ihbn_mod.HEADER_LEN :]) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC32 mismatch")
    header_end = ihbn_mod.HEADER_LEN + count * ihbn_mod.DESCRIPTOR_LEN
    if header_end > len(data):
        raise ValueError("descriptor table overrun")

    descriptors = []
    intervals = [(0, header_end)]
    for i in range(count):
        o = ihbn_mod.HEADER_LEN + i * ihbn_mod.DESCRIPTOR_LEN
        (did,) = struct.unpack_from("<H", data, o)
        op, res = data[o + 2], data[o + 3]
        rows, cols, qo, so, bo, qlen, res2 = struct.unpack_from("<7I", data, o + 4)
        if did != i or res != 0 or res2 != 0:
            raise ValueError("descriptor id/reserved mismatch")
        if op not in (ihbn_mod.OP_EMBED_BAG, ihbn_mod.OP_AFFINE):
            raise ValueError(f"invalid op {op}")
        if qlen != rows * cols:
            raise ValueError("qlen mismatch")
        vec = cols if op == ihbn_mod.OP_EMBED_BAG else rows
        for off, ln in ((qo, qlen), (so, vec * 4), (bo, vec * 4)):
            if off % 16 != 0 or off + ln > len(data):
                raise ValueError("payload alignment/bounds error")
            intervals.append((off, off + ln))
        q = np.frombuffer(data, dtype=np.int8, count=qlen, offset=qo).reshape(rows, cols).copy()
        scales = np.frombuffer(data, dtype=np.float32, count=vec, offset=so).copy()
        biases = np.frombuffer(data, dtype=np.float32, count=vec, offset=bo).copy()
        if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
            raise ValueError(f"descriptor {i}: invalid scales")
        if not np.all(np.isfinite(biases)):
            raise ValueError(f"descriptor {i}: invalid biases")
        descriptors.append(
            {"id": did, "op": op, "rows": rows, "cols": cols, "q": q, "scales": scales, "biases": biases}
        )
    intervals.sort()
    for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
        if s2 < e1:
            raise ValueError("overlapping payloads")
    cursor = header_end
    for s, e in intervals[1:]:
        if s > cursor and any(data[cursor:s]):
            raise ValueError("non-zero padding")
        cursor = max(cursor, e)
    if cursor < len(data) and any(data[cursor:]):
        raise ValueError("non-zero trailing padding")
    return {
        "model_kind": model_kind,
        "rules_id": rules_id,
        "schema": schema,
        "arch_id": arch_id,
        "descriptors": descriptors,
    }


def frozen_pass_v4_ihbn(raw: bytes, device: torch.device) -> PassNetV4Student:
    """Build an immutable GPU/CPU exact-INT8 `PassNetV4Student` directly from `.ihbn` bytes
    (supports both 5-descriptor compat and 8-descriptor `ARCH_ID_PASS_V4 = 0x0001_0013`).
    """
    parsed = read_ihbn_pass_v4(raw)
    ds = parsed["descriptors"]
    bag_d = int(ds[0]["cols"])
    ctx_d = int(ds[1]["rows"])
    with_triple_res = len(ds) == 8
    triple_res_dim = int(ds[5]["rows"]) if with_triple_res else 32

    cfg = PassV4StudentConfig(
        bag_d=bag_d,
        ctx_d=ctx_d,
        triple_res_dim=triple_res_dim,
        with_triple_res=with_triple_res,
        bridge_teacher_dim=0,
    )
    net = PassNetV4Student(cfg)
    layers: list[nn.Module] = [net.bag, net.context, net.single, net.interaction, net.pair]
    if with_triple_res:
        assert net.triple_ctx is not None and net.triple_kept is not None and net.triple_out is not None
        layers.extend([net.triple_ctx, net.triple_kept, net.triple_out])

    with torch.no_grad():
        # Dequantize into float weights + biases (exact fallback if qat were disabled)
        d0 = ds[0]
        net.bag.weight.copy_(torch.from_numpy(d0["q"].astype(np.float32) * d0["scales"][None, :]))
        net.bag_bias.copy_(torch.from_numpy(d0["biases"].copy()))
        for mod, d in zip(layers[1:], ds[1:], strict=True):
            assert isinstance(mod, nn.Linear)
            mod.weight.copy_(torch.from_numpy(d["q"].astype(np.float32) * d["scales"][:, None]))
            if mod.bias is not None:
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))

    net.ihbn_rules_id = int(parsed["rules_id"])
    net.eval().requires_grad_(False).to(device)
    net.qat = True
    for layer, d in zip(layers, ds, strict=True):
        layer.weight.ihbn_q = torch.tensor(d["q"], device=device, dtype=torch.float32)
        layer.weight.ihbn_scale = torch.tensor(d["scales"], device=device, dtype=torch.float32)
    return net


# ---------------------------------------------------------------------------
# Distillation & Counterfactual DMC Loss + Smoke Helper
# ---------------------------------------------------------------------------


@dataclass
class PassDistillLossWeights:
    """Loss weighting for `PassSetTransformerV4 -> PassNetV4Student` distillation."""

    w_kl_full: float = 1.0
    w_kl_topk: float = 0.5
    w_l1_centered: float = 0.25
    w_bridge: float = 0.1
    temp: float = 1.5
    topk: int = 16
    topk_temp: float = 1.0
    l1_beta: float = 1.0


class PassDistillationLossV4(nn.Module):
    """Joint full-286 KL + top-K ranking KL + centered Smooth-L1 + CAB trunk bridge loss."""

    def __init__(self, weights: PassDistillLossWeights | None = None):
        super().__init__()
        self.w = weights if weights is not None else PassDistillLossWeights()

    def forward(
        self,
        student_out: PassModelOutput,
        teacher_out: PassModelOutput,
    ) -> dict[str, torch.Tensor]:
        t_c = teacher_out.centered_scores.detach().float()
        s_c = student_out.centered_scores.float()
        tau = float(self.w.temp)

        # 1) Full-286 temperature-scaled KL
        log_p_t = F.log_softmax(t_c / tau, dim=-1)
        log_p_s = F.log_softmax(s_c / tau, dim=-1)
        kl_full = (log_p_t.exp() * (log_p_t - log_p_s)).sum(dim=-1).mean() * (tau * tau)

        # 2) Top-K listwise KL focused on highest-ranked teacher candidates
        k = min(int(self.w.topk), t_c.shape[1])
        tau_k = float(self.w.topk_temp)
        top_idx = torch.topk(t_c, k=k, dim=1).indices
        t_top = t_c.gather(1, top_idx)
        s_top = s_c.gather(1, top_idx)
        log_pt_k = F.log_softmax(t_top / tau_k, dim=-1)
        log_ps_k = F.log_softmax(s_top / tau_k, dim=-1)
        kl_topk = (log_pt_k.exp() * (log_pt_k - log_ps_k)).sum(dim=-1).mean() * (tau_k * tau_k)

        # 3) Centered Smooth-L1 (matches `gpu_train.py::train_pass_dmc_step`)
        l1_c = F.smooth_l1_loss(s_c, t_c, beta=float(self.w.l1_beta))

        # 4) Optional CAB representation bridge alignment
        bridge = s_c.new_zeros(())
        if (
            self.w.w_bridge > 0.0
            and student_out.ctx_emb is not None
            and teacher_out.ctx_emb is not None
            and student_out.ctx_emb.shape == teacher_out.ctx_emb.shape
        ):
            s_n = F.normalize(student_out.ctx_emb.float(), dim=-1)
            t_n = F.normalize(teacher_out.ctx_emb.detach().float(), dim=-1)
            bridge = (1.0 - (s_n * t_n).sum(dim=-1)).mean()

        total = (
            self.w.w_kl_full * kl_full
            + self.w.w_kl_topk * kl_topk
            + self.w.w_l1_centered * l1_c
            + self.w.w_bridge * bridge
        )
        return {
            "total": total,
            "kl_full": kl_full,
            "kl_topk": kl_topk,
            "l1_centered": l1_c,
            "bridge": bridge,
        }


def pass_dmc_ranking_loss(
    scores_286: torch.Tensor,
    cand_tri: torch.Tensor,
    target_effect: torch.Tensor,
    *,
    pass_temp: float = 0.075,
    pass_kl_coef: float = 0.25,
    util_pred_286: torch.Tensor | None = None,
    util_coef: float = 1.0,
) -> torch.Tensor:
    """Exact mirror of `gpu_train.py::train_pass_dmc_step` counterfactual ranking loss (+ optional util MSE)."""
    cand_logits = scores_286.float().gather(1, cand_tri)
    pred = cand_logits - cand_logits.mean(dim=1, keepdim=True)
    diff = target_effect.float() / max(1e-4, float(pass_temp))
    loss = F.smooth_l1_loss(pred, diff)
    loss = loss + float(pass_kl_coef) * F.kl_div(pred.log_softmax(dim=1), diff.softmax(dim=1), reduction="batchmean")
    if util_pred_286 is not None and util_coef > 0.0:
        u_cand = util_pred_286.float().gather(1, cand_tri)
        u_pred_c = u_cand - u_cand.mean(dim=1, keepdim=True)
        loss = loss + float(util_coef) * F.smooth_l1_loss(u_pred_c, target_effect.float())
    return loss


def plackett_luce_topk_kl(
    pred_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    topk: int = 4,
    deal_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Listwise Plackett-Luce top-k ranking KL divergence over candidate triples `[B, K]`.

    At each rank position `r = 0..topk-1`, takes the sequential choice distribution over the
    remaining candidates after removing the top `r` target-ranked items, and accumulates the
    KL(p_target^(r) || p_pred^(r)). Emphasizes ordering the top candidate triples accurately.
    """
    B, K = pred_logits.shape
    m = min(int(topk), max(1, K - 1))
    order = torch.argsort(target_logits.detach(), dim=1, descending=True)  # [B, K]
    t_ord = target_logits.detach().gather(1, order)
    p_ord = pred_logits.gather(1, order)
    w_row = (
        deal_weights.float().view(B)
        if deal_weights is not None
        else None
    )
    w_denom = w_row.sum().clamp_min(1e-6) if w_row is not None else None
    kl_sum = pred_logits.new_zeros(())
    for r in range(m):
        t_sub = t_ord[:, r:]
        p_sub = p_ord[:, r:]
        log_pt = F.log_softmax(t_sub, dim=1)
        log_pp = F.log_softmax(p_sub, dim=1)
        kl_row = (log_pt.exp() * (log_pt - log_pp)).sum(dim=1)
        kl_r = (kl_row * w_row).sum() / w_denom if (w_row is not None and w_denom is not None) else kl_row.mean()
        kl_sum = kl_sum + kl_r
    return kl_sum / float(m)


def pass_v5_training_loss(
    out: PassModelOutput,
    cand_tri: torch.Tensor,
    delta_u_star: torch.Tensor,
    *,
    own_moon_target: torch.Tensor | None = None,
    conc_moon_target: torch.Tensor | None = None,
    pass_temp: float = 0.06,
    w_smooth_l1: float = 1.0,
    w_pl_topk: float = 0.5,
    pl_topk: int = 4,
    w_util: float = 1.0,
    w_own_moon: float = 0.15,
    w_conc_moon: float = 0.15,
    moon_loss_weight: float = 1.0,
    moon_event_thresh: float = 0.08,
) -> dict[str, torch.Tensor]:
    """PassV5 multi-task counterfactual loss:
      1) Centered Smooth-L1 on variance-reduced `ΔU* / pass_temp`
      2) Plackett-Luce top-k ranking KL over the `K` candidates
      3) Centered Smooth-L1 on auxiliary `util_pred` vs `ΔU*`
      4) Auxiliary `own_moon` & `conc_moon` BCE losses
      5) Optional deal-level `moon_loss_weight` upweighting on deals where passing affects
         own-moon or conceded-moon probabilities (`>= moon_event_thresh`), preventing rare
         26-point moon hands from being drowned out by routine low-point deals.
    """
    cand_scores = out.scores.float().gather(1, cand_tri)
    pred_c = cand_scores - cand_scores.mean(dim=1, keepdim=True)
    du_c = delta_u_star.float() - delta_u_star.float().mean(dim=1, keepdim=True)
    scaled_target = du_c / max(1e-4, float(pass_temp))

    deal_w: torch.Tensor | None = None
    if float(moon_loss_weight) > 1.0 and (own_moon_target is not None or conc_moon_target is not None):
        B = cand_scores.shape[0]
        is_moon_deal = torch.zeros((B,), device=cand_scores.device, dtype=torch.bool)
        if own_moon_target is not None:
            is_moon_deal = is_moon_deal | (own_moon_target.float().max(dim=1).values >= float(moon_event_thresh))
        if conc_moon_target is not None:
            is_moon_deal = is_moon_deal | (conc_moon_target.float().max(dim=1).values >= float(moon_event_thresh))
        deal_w = torch.where(is_moon_deal, float(moon_loss_weight), 1.0)

    if deal_w is not None:
        w_denom = deal_w.sum().clamp_min(1e-6)
        l1_row = F.smooth_l1_loss(pred_c, scaled_target, reduction="none").mean(dim=1)
        loss_l1 = (l1_row * deal_w).sum() / w_denom
    else:
        loss_l1 = F.smooth_l1_loss(pred_c, scaled_target)
    loss_pl = plackett_luce_topk_kl(pred_c, scaled_target, topk=pl_topk, deal_weights=deal_w)

    loss_util = pred_c.new_zeros(())
    if out.util_pred is not None and w_util > 0.0:
        u_cand = out.util_pred.float().gather(1, cand_tri)
        u_pred_c = u_cand - u_cand.mean(dim=1, keepdim=True)
        if deal_w is not None:
            u_row = F.smooth_l1_loss(u_pred_c, du_c, reduction="none").mean(dim=1)
            loss_util = (u_row * deal_w).sum() / deal_w.sum().clamp_min(1e-6)
        else:
            loss_util = F.smooth_l1_loss(u_pred_c, du_c)

    loss_own_moon = pred_c.new_zeros(())
    if out.own_moon_logit is not None and own_moon_target is not None and w_own_moon > 0.0:
        own_l = out.own_moon_logit.float().gather(1, cand_tri)
        loss_own_moon = F.binary_cross_entropy_with_logits(own_l, own_moon_target.float().clamp(0.0, 1.0))

    loss_conc_moon = pred_c.new_zeros(())
    if out.conc_moon_logit is not None and conc_moon_target is not None and w_conc_moon > 0.0:
        conc_l = out.conc_moon_logit.float().gather(1, cand_tri)
        loss_conc_moon = F.binary_cross_entropy_with_logits(conc_l, conc_moon_target.float().clamp(0.0, 1.0))

    total = (
        float(w_smooth_l1) * loss_l1
        + float(w_pl_topk) * loss_pl
        + float(w_util) * loss_util
        + float(w_own_moon) * loss_own_moon
        + float(w_conc_moon) * loss_conc_moon
    )
    return {
        "total": total,
        "smooth_l1": loss_l1,
        "pl_topk_kl": loss_pl,
        "util_l1": loss_util,
        "own_moon_bce": loss_own_moon,
        "conc_moon_bce": loss_conc_moon,
    }


def pass_v4_smoke_loss(
    teacher: PassSetTransformerV4,
    student: PassNetV4Student,
    teacher_inp: PassTeacherInputs,
    hand_52: torch.Tensor,
    global_sparse_54: torch.Tensor,
    *,
    cand_tri: torch.Tensor | None = None,
    target_effect: torch.Tensor | None = None,
    distill_loss_fn: PassDistillationLossV4 | None = None,
) -> dict[str, torch.Tensor]:
    """End-to-end smoke loss exercising Teacher DMC + Moon BCE + Teacher->Student distillation in one call."""
    kp = compute_kept_profile_24(teacher_inp.hand_cards_13)
    t_out = teacher(teacher_inp, kept_profile_24=kp)
    s_out = student(
        hand_52,
        global_sparse_54,
        teacher_inp.hand_cards_13,
        teacher_inp.pass_dir,
        kept_profile_24=kp,
        return_output=True,
    )

    B = hand_52.shape[0]
    dev = hand_52.device
    if cand_tri is None:
        cand_tri = torch.arange(16, device=dev, dtype=torch.long).unsqueeze(0).expand(B, 16)
    if target_effect is None:
        # Synthetic centered counterfactual utility targets (prefers voiding & shedding high cards)
        raw_e = kp.gather(1, cand_tri.unsqueeze(-1).expand(B, cand_tri.shape[1], NUM_KEPT_PROFILE_FEATS))[:, :, 5]
        target_effect = (raw_e - raw_e.mean(dim=1, keepdim=True)) * 0.08

    t_dmc = pass_dmc_ranking_loss(
        t_out.scores,
        cand_tri,
        target_effect,
        util_pred_286=t_out.util_pred,
    )
    if t_out.own_moon_logit is not None:
        own_t = torch.full((B, cand_tri.shape[1]), 0.02, device=dev, dtype=torch.float32)
        t_dmc = t_dmc + 0.1 * F.binary_cross_entropy_with_logits(t_out.own_moon_logit.float().gather(1, cand_tri), own_t)
    if t_out.conc_moon_logit is not None:
        conc_t = torch.full((B, cand_tri.shape[1]), 0.04, device=dev, dtype=torch.float32)
        t_dmc = t_dmc + 0.1 * F.binary_cross_entropy_with_logits(t_out.conc_moon_logit.float().gather(1, cand_tri), conc_t)

    d_fn = distill_loss_fn if distill_loss_fn is not None else PassDistillationLossV4()
    s_losses = d_fn(s_out, t_out)
    total = t_dmc + s_losses["total"]
    return {
        "total": total,
        "teacher_dmc": t_dmc,
        "student_total": s_losses["total"],
        "student_kl_full": s_losses["kl_full"],
        "student_kl_topk": s_losses["kl_topk"],
        "student_l1": s_losses["l1_centered"],
        "student_bridge": s_losses["bridge"],
    }


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())
