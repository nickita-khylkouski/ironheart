"""IronHeart PassV5 Trainer: V4C Trick-0 Value + CRN Control-Variate DMC -> PassNetV4Student (.ihbn).

Single-GPU (`1xH100` / `1xB200`) training script with a fast CPU `--smoke` mode:
  1. Uses upgraded `PassSetTransformerV4` (`PassV5`: `include_is_2c=True`, non-redundant `abs_gap`
     + `bust_danger` score context, exact 286-triple post-pass structural delta features `Δ(i,j,k)`,
     and auxiliary `own_moon` / `conc_moon` BCE heads).
  2. Generates counterfactual pass targets over a `{75: 60%, 100: 34%, 150: 6%}` target-score mixture
     using `W = 32` `Q♠`-stratified Common Random Numbers (CRN) opponent worlds and `K = 24`
     candidates per hand (`12` current PassV5 + `6` tactical anchors + `6` random) against a
     mixed `EmpiricalHumanPassModel` + self-play opponent pool.
  3. Combines calibrated `V4C` Trick-0 expected utility (`value_head_expected_u01_4seat_gpu`) with
     CRN MC playout residuals via a variance-reduced Control-Variate estimator `ΔU*`.
  4. Optimizes centered Smooth-L1 on `ΔU*` + Plackett-Luce top-k ranking KL + auxiliary
     `own_moon` & `conc_moon` BCE losses.
  5. Distills `PassV5` Teacher into INT8 `PassNetV4Student` (`ARCH_ID_PASS_V4 = 0x0001_0013`,
     8 descriptors), exports `.ihbn` compatible with Rust `load_pass_model`, and prints automated
     validation & `PassDir=Left/Right/Across` `Q♠` / unprotected-`A♠/K♠` passing diagnostics.

Usage:
  # Fast CPU end-to-end smoke test (~2-4s):
  python ml/train_pass_v5.py --smoke --out-dir /tmp/pass_v5_smoke

  # Single-GPU H100/B200 production run:
  python ml/train_pass_v5.py \\
      --v4c-ckpt checkpoints/teacher_v4c.pt \\
      --human-bundle ml/data/human_play_v4_bundle.pt \\
      --out-dir checkpoints/pass_v5 \\
      --out-ihbn models/pass_v5.ihbn
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

from arch_v4_transformer import extract_v4_teacher_inputs_from_state
from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig
from export_v4_ihbn import (
    load_v4_teacher_checkpoint,
    value_head_expected_u01_4seat_gpu,
)
from gpu_env import (
    QS_INDEX,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    step_gpu,
)
from gpu_search import GPUUtilityTable, outcome_context_gpu
from human_meta import EmpiricalHumanPassModel
from pass_v4_transformer import (
    ARCH_ID_PASS_V4,
    PassDistillationLossV4,
    PassDistillLossWeights,
    PassNetV4Student,
    PassSetTransformerV4,
    PassTeacherInputs,
    PassV4StudentConfig,
    PassV4TeacherConfig,
    compute_kept_profile_24,
    compute_post_pass_delta_features,
    count_parameters,
    extract_pass_v4_inputs,
    frozen_pass_v4_ihbn,
    pass_v5_training_loss,
    read_ihbn_pass_v4,
    swap_cd_hand_and_triple_perm,
)

# Exact target-score mixture requested for PassV5 training & validation
TARGET_SCORE_CHOICES: tuple[int, ...] = (75, 100, 150)
TARGET_SCORE_PROBS: tuple[float, ...] = (0.60, 0.34, 0.06)

PASS_DIR_NAMES: tuple[str, ...] = ("Left", "Right", "Across")


@dataclass
class PassV5TrainConfig:
    """Configuration for PassV5 Teacher training + PassNetV4Student distillation."""

    # Model dimensions
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 768
    n_layers: int = 3
    triple_dim: int = 128
    pair_rank: int = 32
    dropout: float = 0.05

    # Student dimensions (8-descriptor ARCH_ID_PASS_V4 compatible with Rust load_pass_model)
    student_bag_d: int = 128
    student_ctx_d: int = 192
    student_triple_res_dim: int = 32

    # CRN MC-Passer Control-Variate parameters
    n_worlds: int = 32          # W = 32 Q♠-stratified CRN opponent worlds
    n_mc_worlds: int = 4        # Subset of CRN worlds played out to hand end for control variate
    k_model: int = 12           # Top-12 current PassV5 candidates
    k_tactical: int = 6         # 6 tactical anchor candidates
    k_random: int = 6           # 6 uniform random candidates (total K = 24)
    human_opp_frac: float = 0.5 # 50% EmpiricalHumanPassModel + 50% self-play opponent passes
    cv_beta: float = 1.0        # Control-variate coefficient (auto-clamped to [0, 1])
    v4c_chunk_size: int = 2048  # Chunk size for V4C Trick-0 value forward

    # Optimization
    steps: int = 400
    deals_per_step: int = 32
    lr: float = 4e-4
    lr_min: float = 2e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.992
    pass_temp: float = 0.06
    pl_topk: int = 4
    w_smooth_l1: float = 1.0
    w_pl_topk: float = 0.5
    w_util: float = 1.0
    w_own_moon: float = 0.15
    w_conc_moon: float = 0.15
    explore_eps: float = 0.15   # Initial Gumbel exploration on top-k candidate selection
    cd_aug_prob: float = 0.5    # Selective C<->D augmentation on hands without 2♣/2♦

    # Distillation into PassNetV4Student
    distill_steps: int = 1500
    distill_batch_size: int = 512
    distill_lr: float = 1.2e-3
    distill_lr_min: float = 5e-5
    distill_qat_start_frac: float = 0.70

    # Validation & diagnostics
    val_deals: int = 96
    val_worlds: int = 16
    diag_deals_per_dir: int = 256
    rules_id: int = 3
    seed: int = 2026


# ---------------------------------------------------------------------------
# Target-Score Mixture & Realistic Match-Score Sampling
# ---------------------------------------------------------------------------


def sample_target_score_choice(generator: torch.Generator | None = None) -> int:
    """Sample a match target score from `{75: 60%, 100: 34%, 150: 6%}`."""
    u = float(torch.rand((), device=(generator.device if generator is not None else None), generator=generator).item())
    acc = 0.0
    for tgt, prob in zip(TARGET_SCORE_CHOICES, TARGET_SCORE_PROBS, strict=True):
        acc += prob
        if u < acc:
            return tgt
    return TARGET_SCORE_CHOICES[-1]


@torch.no_grad()
def sample_realistic_match_scores(
    batch_size: int,
    target_score: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample realistic `[B, 4]` int match scores covering fresh, mid-game, and bust-danger regimes."""
    B = int(batch_size)
    tgt = int(target_score)
    u_reg = torch.rand((B,), device=device, generator=generator)

    # Base mid-game uniform scores in [0, 0.72 * tgt]
    hi_mid = max(1, int(round(0.72 * tgt)))
    scores = torch.randint(0, hi_mid + 1, (B, 4), device=device, generator=generator, dtype=torch.long)

    # 25% fresh-game [0, 0, 0, 0]
    fresh = u_reg < 0.25
    scores = torch.where(fresh[:, None], torch.zeros_like(scores), scores)

    # 30% endgame / bust-danger: at least one seat in [max(0, tgt - 26), tgt - 1]
    endgame = u_reg >= 0.70
    if bool(endgame.any()):
        lo_end = max(0, tgt - 26)
        hi_end = max(lo_end + 1, tgt)
        end_scores = torch.randint(
            max(0, tgt - 45), hi_end, (B, 4), device=device, generator=generator, dtype=torch.long
        )
        hot_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator, dtype=torch.long)
        hot_val = torch.randint(lo_end, hi_end, (B, 1), device=device, generator=generator, dtype=torch.long)
        end_scores.scatter_(1, hot_seat, hot_val)
        scores = torch.where(endgame[:, None], end_scores, scores)

    return scores


# ---------------------------------------------------------------------------
# Q♠-Stratified Common Random Numbers (CRN) World Sampler
# ---------------------------------------------------------------------------


@torch.no_grad()
def sample_qs_stratified_crn_worlds(
    my_hands: torch.Tensor,
    n_worlds: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Construct `[B, W, 4, 52]` bool deals keeping seat 0's hand fixed and stratifying `Q♠` across seats 1..3.

    For every deal where seat 0 does NOT hold `Q♠`, opponent worlds `w = 0..W-1` deterministically place
    `Q♠` in seat `1 + (w % 3)` (exact 1/3 stratification) and uniformly partition the remaining 38 cards
    into `(12, 13, 13)`. When seat 0 holds `Q♠`, all 39 remaining cards are uniformly partitioned into
    `(13, 13, 13)`.
    """
    dev = my_hands.device
    B = int(my_hands.shape[0])
    W = int(n_worlds)
    out = torch.zeros((B, W, 4, 52), device=dev, dtype=torch.bool)
    out[:, :, 0, :] = my_hands[:, None, :]

    my_has_qs = my_hands[:, QS_INDEX]  # [B] bool
    all_cards = torch.arange(52, device=dev, dtype=torch.long)

    for b in range(B):
        rem_mask = ~my_hands[b]
        if bool(my_has_qs[b].item()):
            rem_cards = all_cards[rem_mask]  # [39]
            keys = torch.rand((W, 39), device=dev, generator=generator)
            perm = torch.argsort(keys, dim=1)
            cards_w = rem_cards[perm]  # [W, 39]
            out[b, :, 1, :].scatter_(1, cards_w[:, 0:13], True)
            out[b, :, 2, :].scatter_(1, cards_w[:, 13:26], True)
            out[b, :, 3, :].scatter_(1, cards_w[:, 26:39], True)
        else:
            rem_no_qs = rem_mask.clone()
            rem_no_qs[QS_INDEX] = False
            rem_cards = all_cards[rem_no_qs]  # [38]
            keys = torch.rand((W, 38), device=dev, generator=generator)
            perm = torch.argsort(keys, dim=1)
            cards_w = rem_cards[perm]  # [W, 38]

            # Place Q♠ cyclically across opponent seats 1, 2, 3
            for w in range(W):
                qs_seat = 1 + (w % 3)
                out[b, w, qs_seat, QS_INDEX] = True
                cursor = 0
                for s in (1, 2, 3):
                    need = 12 if s == qs_seat else 13
                    out[b, w, s, cards_w[w, cursor : cursor + need]] = True
                    cursor += need

    return out


# ---------------------------------------------------------------------------
# 24-Candidate Proposal Selector (12 Model + 6 Tactical Anchors + 6 Random)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_tactical_anchor_triples(
    hand_cards_13: torch.Tensor,
    pass_dir: torch.Tensor,
) -> torch.Tensor:
    """Compute 6 diverse strategic anchor triple indices `[B, 6]` per hand.

    Anchors:
      0: Minor-suit void creator (max minor void + high-card shedding)
      1: Q♠ + high-spade shedder
      2: Unprotected A♠/K♠ + spade-guard optimizer
      3: High-heart (`A♥/K♥/Q♥`) shedder
      4: Moon-shot keeper (maximizes kept moon viability by dumping lowest junk)
      5: `2♣` / low-guard preserver (sheds high cards while protecting `2♣` and low spade guards)
    """
    del pass_dir
    dev = hand_cards_13.device
    tb = _EnvTables.get(dev)
    deltas = compute_post_pass_delta_features(hand_cards_13, include_is_2c=True)  # [B, 286, 24]

    t_cards = hand_cards_13[:, tb.triples]  # [B, 286, 3]
    t_ranks = (t_cards % 13).float().mean(dim=2) / 12.0  # [B, 286]
    t_suits = t_cards // 13
    t_is_ks_as = ((t_cards == 37) | (t_cards == 38)).float().sum(dim=2)

    # Anchor 0: minor void creation + shedding high ranks
    s0 = 2.0 * deltas[:, :, 1] + 0.8 * deltas[:, :, 0] + 0.5 * t_ranks - 0.8 * deltas[:, :, 8]
    # Anchor 1: pass Q♠ (or highest spades/cards)
    s1 = 4.0 * deltas[:, :, 7] + 0.6 * t_is_ks_as + 0.8 * t_ranks - 1.0 * deltas[:, :, 11]
    # Anchor 2: minimize spade guard deficit & shed unprotected A♠/K♠
    s2 = (
        -2.5 * deltas[:, :, 11]
        - 2.0 * deltas[:, :, 9]
        - 2.0 * deltas[:, :, 10]
        + 1.5 * t_is_ks_as
        + 0.4 * t_ranks
    )
    # Anchor 3: shed high hearts & reduce high-heart exposure
    s3 = -3.0 * deltas[:, :, 16] - 1.5 * deltas[:, :, 15] + 0.5 * (t_suits == 3).float().sum(dim=2) * 0.2 + 0.4 * t_ranks
    # Anchor 4: moon-shot keeper (maximize moon_viability_score, dump low cards)
    s4 = 3.0 * deltas[:, :, 23] + 1.0 * deltas[:, :, 19] - 0.8 * t_ranks
    # Anchor 5: keep 2♣ & low spade guards, dump mid/high cards + create non-spade void
    s5 = (
        1.5 * deltas[:, :, 4]
        - 1.5 * deltas[:, :, 5]
        + 1.2 * deltas[:, :, 12]
        + 1.0 * deltas[:, :, 2]
        + 0.6 * t_ranks
    )

    # Slight deterministic tie-breaker by triple index so distinct anchors differ on symmetric hands
    tie = torch.arange(286, device=dev, dtype=torch.float32).unsqueeze(0) * 1e-6
    anchors = torch.stack(
        [
            (s0 + tie).argmax(dim=1),
            (s1 + 2.0 * tie).argmax(dim=1),
            (s2 + 3.0 * tie).argmax(dim=1),
            (s3 + 4.0 * tie).argmax(dim=1),
            (s4 + 5.0 * tie).argmax(dim=1),
            (s5 + 6.0 * tie).argmax(dim=1),
        ],
        dim=1,
    )
    return anchors  # [B, 6]


@torch.no_grad()
def select_pass_v5_candidates(
    hand_cards_13: torch.Tensor,
    model_scores_286: torch.Tensor,
    pass_dir: torch.Tensor,
    *,
    k_model: int = 12,
    k_tactical: int = 6,
    k_random: int = 6,
    explore_eps: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select `K = k_model + k_tactical + k_random` strictly distinct candidate triples `[B, K]`."""
    dev = hand_cards_13.device
    B = int(hand_cards_13.shape[0])
    K = int(k_model + k_tactical + k_random)
    assert K <= 286

    # Top-k_model from PassV5 (always keeping argmax #0 unperturbed + optional Gumbel exploration on 1..k_model-1)
    scores = model_scores_286.float()
    top1 = scores.argmax(dim=1, keepdim=True)  # [B, 1]
    if explore_eps > 0.0:
        u = torch.rand(scores.shape, device=dev, generator=generator).clamp(1e-6, 1.0 - 1e-6)
        noisy = scores + (-torch.log(-torch.log(u))) * float(explore_eps)
    else:
        noisy = scores
    model_cands = torch.topk(noisy, k=min(286, max(k_model + 2, 1)), dim=1).indices
    tactical_cands = compute_tactical_anchor_triples(hand_cards_13, pass_dir)[:, :k_tactical]

    # Deduplicate cleanly per deal and backfill with uniform random distinct triples
    out = torch.empty((B, K), device=dev, dtype=torch.long)
    rand_keys = torch.rand((B, 286), device=dev, generator=generator)
    rand_order = torch.argsort(rand_keys, dim=1)

    for b in range(B):
        chosen: list[int] = []
        seen: set[int] = set()

        # 1) Guaranteed greedy top-1 + up to k_model model candidates
        for idx in [int(top1[b, 0].item())] + model_cands[b].tolist():
            if len(chosen) >= k_model:
                break
            if idx not in seen:
                seen.add(idx)
                chosen.append(idx)

        # 2) Up to k_tactical tactical anchors
        t_added = 0
        for idx in tactical_cands[b].tolist():
            if t_added >= k_tactical or len(chosen) >= K:
                break
            if idx not in seen:
                seen.add(idx)
                chosen.append(idx)
                t_added += 1

        # 3) Backfill remaining slots (at least k_random) with uniform random triples
        for idx in rand_order[b].tolist():
            if len(chosen) >= K:
                break
            if idx not in seen:
                seen.add(idx)
                chosen.append(idx)

        out[b] = torch.tensor(chosen, device=dev, dtype=torch.long)

    return out


# ---------------------------------------------------------------------------
# Mixed Opponent Pass Sampler (Empirical Human + Self-Play PassV5 / Heuristic)
# ---------------------------------------------------------------------------


def load_empirical_human_pass_model(
    bundle_path: str | Path | None,
    device: torch.device,
) -> EmpiricalHumanPassModel | None:
    """Load calibrated `EmpiricalHumanPassModel` from `human_play_v4_bundle.pt` if available."""
    if not bundle_path:
        return None
    p = Path(bundle_path)
    if not p.exists():
        return None
    raw = torch.load(p, map_location="cpu", weights_only=False)
    pm = raw.get("pass_model")
    if not isinstance(pm, dict) or "card_logits" not in pm:
        return None
    return EmpiricalHumanPassModel.from_dict(pm, device=device)


@torch.no_grad()
def sample_mixed_opponent_passes(
    worlds: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int,
    *,
    rules_id: int,
    pass_model: PassSetTransformerV4 | None,
    human_pass_model: EmpiricalHumanPassModel | None,
    human_opp_frac: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `[B, W, 4, 3]` pass card IDs for all 4 seats (seats 1..3 used as CRN opponent passes).

    Splits worlds into `human_opp_frac` empirical human passes (`EmpiricalHumanPassModel` with
    light temperature jitter, falling back to `heuristic_pass_gpu`) and `1 - human_opp_frac`
    self-play passes (`pass_model` with small Gumbel temperature, falling back to `heuristic_pass_gpu`).
    """
    dev = worlds.device
    B, W = int(worlds.shape[0]), int(worlds.shape[1])
    N = B * W
    flat_hands = worlds.reshape(N, 4, 52)
    flat_dir = pass_dir[:, None].expand(B, W).reshape(N)
    flat_scores = match_scores[:, None, :].expand(B, W, 4).reshape(N, 4)

    # 1) Human-meta pass proposals
    if human_pass_model is not None:
        human_passes = human_pass_model.sample(flat_hands, flat_dir, generator=generator)  # [N, 4, 3]
    else:
        human_passes = heuristic_pass_gpu(flat_hands, flat_dir)

    # 2) Self-play pass proposals (seats 1, 2, 3)
    if pass_model is not None and human_opp_frac < 1.0:
        self_passes = human_passes.clone()
        tb = _EnvTables.get(dev)
        was_training = pass_model.training
        pass_model.eval()
        for seat in (1, 2, 3):
            t_inp, _, _, hc13 = extract_pass_v4_inputs(
                flat_hands,
                seat,
                flat_dir,
                flat_scores,
                target_score=target_score,
                rules_id=rules_id,
            )
            scores_286 = pass_model(t_inp).scores.float()
            # Mild Boltzmann exploration (T=0.35) for realistic self-play diversity
            u = torch.rand(scores_286.shape, device=dev, generator=generator).clamp(1e-6, 1.0 - 1e-6)
            tri_idx = (scores_286 / 0.35 + (-torch.log(-torch.log(u)))).argmax(dim=1)  # [N]
            tri_pos = tb.triples[tri_idx]  # [N, 3]
            self_passes[:, seat, :] = hc13.gather(1, tri_pos)
        if was_training:
            pass_model.train()
    else:
        self_passes = heuristic_pass_gpu(flat_hands, flat_dir)

    use_human = (torch.rand((B, W), device=dev, generator=generator) < float(human_opp_frac)).reshape(N)
    mixed = torch.where(use_human[:, None, None], human_passes, self_passes)
    return mixed.reshape(B, W, 4, 3)


# ---------------------------------------------------------------------------
# Calibrated V4C Trick-0 Value + CRN Control-Variate Target Generator
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v4c_trick0_values(
    v4c_teacher: nn.Module,
    state: Any,
    util_table: GPUUtilityTable,
    *,
    target_score: int,
    rules_id: int,
    chunk_size: int = 2048,
    amp_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Trick-0 expected U01 `[N]`, own-moon prob `[N]`, and conceded-moon prob `[N]` for seat 0."""
    dev = state.hands.device
    N = int(state.batch_size)
    seat0 = torch.zeros((N,), device=dev, dtype=torch.long)
    legal_dummy = state.hands[:, 0, :].bool()

    u01_out = torch.empty((N,), device=dev, dtype=torch.float32)
    own_moon_out = torch.empty((N,), device=dev, dtype=torch.float32)
    conc_moon_out = torch.empty((N,), device=dev, dtype=torch.float32)

    octx_all = outcome_context_gpu(state, seat=seat0)
    scores_all = state.match_scores.float()
    v4c_v13 = bool(getattr(getattr(v4c_teacher, "cfg", None), "v13_mode", False))
    t_inp_all, _ = extract_v4_teacher_inputs_from_state(
        state,
        seat=seat0,
        legal_mask=legal_dummy,
        out_known=True,
        in_known=True,
        v13_mode=v4c_v13,
    )

    from dataclasses import fields as dc_fields

    use_amp = amp_dtype is not None and dev.type == "cuda"
    inp_cls = type(t_inp_all)
    inp_fields = [f.name for f in dc_fields(t_inp_all)]
    for s in range(0, N, max(1, int(chunk_size))):
        e = min(N, s + max(1, int(chunk_size)))
        sub_kwargs: dict[str, Any] = {}
        for fn in inp_fields:
            val = getattr(t_inp_all, fn)
            sub_kwargs[fn] = val[s:e] if isinstance(val, torch.Tensor) and val.shape[0] == N else val
        sub_kwargs["base_u"] = None
        sub_inp = inp_cls(**sub_kwargs)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            v4_out = v4c_teacher(sub_inp)

        vl = v4_out.value_logits.float()
        sub_octx = {k: v[s:e] for k, v in octx_all.items()}
        u01_4 = value_head_expected_u01_4seat_gpu(
            vl,
            sub_octx,
            scores_all[s:e],
            util_table,
            n_samples=4,
            target_score=target_score,
            rules_id=rules_id,
        )
        u01 = u01_4[:, 0]

        # If V4C uses base_u residual utility head, inject detached base_u into score_ctx[:, :4] and base_u!
        v4c_cfg = getattr(v4c_teacher, "cfg", None)
        uses_base_u_res = bool(
            getattr(v4c_teacher, "use_base_u_residual", False)
            or (
                v4c_cfg is not None
                and (
                    getattr(v4c_cfg, "use_base_u_residual", False)
                    or (int(getattr(v4c_cfg, "util_res_flags", 0)) & 1)
                )
            )
        )
        if uses_base_u_res:
            sub_inp.score_ctx = sub_inp.score_ctx.clone()
            sub_inp.score_ctx[:, :4] = u01_4.detach().to(sub_inp.score_ctx.dtype)
            sub_inp.base_u = u01_4.detach()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                v4_out2 = v4c_teacher(sub_inp)
            if v4_out2.utility_pred is not None:
                u01 = v4_out2.utility_pred.float()[:, 0].clamp(0.0, 1.0)

        p_cls = F.softmax(vl[:, :5], dim=-1)
        u01_out[s:e] = u01
        own_moon_out[s:e] = p_cls[:, 1]
        conc_moon_out[s:e] = p_cls[:, 2:5].sum(dim=-1)

    return u01_out, own_moon_out, conc_moon_out


@torch.no_grad()
def rollout_hand_to_end_u01(
    state: Any,
    util_table: GPUUtilityTable,
    *,
    play_model: nn.Module | None = None,
    target_score: int = 75,
    rules_id: int = 3,
    amp_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Play out a batch of Trick-0 `GPUHeartsState` hands to completion and return `(u01_seat0, own_moon, conc_moon)`."""
    dev = state.hands.device
    B = int(state.batch_size)
    tb = _EnvTables.get(dev)
    use_amp = amp_dtype is not None and dev.type == "cuda"
    pm_v13 = bool(getattr(getattr(play_model, "cfg", None), "v13_mode", False)) if play_model is not None else False

    for _ in range(52):
        actor = state.current_actor
        legal = legal_mask_gpu(state)
        if play_model is None:
            cards = heuristic_play_gpu(state, legal)
        else:
            t_inp, _ = extract_v4_teacher_inputs_from_state(
                state, seat=actor, legal_mask=legal, out_known=True, in_known=True, v13_mode=pm_v13
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = play_model(t_inp)
            logits = out.policy_logits.float().masked_fill(~legal, -1e9)
            cards = logits.argmax(dim=1)
        step_gpu(state, cards)

    u01_all = util_table.u01_hand_outcome(
        state.match_scores,
        state.hand_points,
        target_score=target_score,
        rules_id=rules_id,
    )  # [B, 4]
    own_moon = (state.hand_points[:, 0] == 26).float()
    conc_moon = (state.hand_points[:, 1:] == 26).any(dim=1).float()
    del tb
    return u01_all[:, 0], own_moon, conc_moon


@torch.no_grad()
def compute_crn_control_variate_targets(
    my_hands: torch.Tensor,
    hand_cards_13: torch.Tensor,
    cand_tri: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    *,
    target_score: int,
    rules_id: int,
    v4c_teacher: nn.Module,
    util_table: GPUUtilityTable,
    opp_pass_model: PassSetTransformerV4 | None,
    human_pass_model: EmpiricalHumanPassModel | None,
    play_rollout_model: nn.Module | None = None,
    n_worlds: int = 32,
    n_mc_worlds: int = 4,
    human_opp_frac: float = 0.5,
    cv_beta: float = 1.0,
    v4c_chunk_size: int = 2048,
    amp_dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Compute CRN Control-Variate targets `ΔU* [B, K]`, `own_moon [B, K]`, `conc_moon [B, K]`.

    Uses `W = n_worlds` `Q♠`-stratified CRN opponent worlds evaluated by calibrated `V4C` Trick-0 Value
    `V_0(b, w, k)`, corrected by exact full-hand MC rollouts `U_mc(b, w, k)` on the first `W_mc` worlds:
      `U*(b, k) = mean_w V_0(b, w, k) + beta_cv * mean_{w < W_mc} (U_mc(b, w, k) - V_0(b, w, k))`
      `ΔU*(b, k) = U*(b, k) - mean_k U*(b, k)`
    """
    dev = my_hands.device
    tb = _EnvTables.get(dev)
    B, K = int(cand_tri.shape[0]), int(cand_tri.shape[1])
    W = max(1, int(n_worlds))
    W_mc = max(0, min(W, int(n_mc_worlds)))

    # 1) Q♠-stratified CRN worlds [B, W, 4, 52] and shared opponent passes [B, W, 4, 3]
    worlds = sample_qs_stratified_crn_worlds(my_hands, W, generator=generator)
    opp_passes = sample_mixed_opponent_passes(
        worlds,
        pass_dir,
        match_scores,
        target_score,
        rules_id=rules_id,
        pass_model=opp_pass_model,
        human_pass_model=human_pass_model,
        human_opp_frac=human_opp_frac,
        generator=generator,
    )  # [B, W, 4, 3]

    # Seat-0 candidate pass cards: [B, K, 3]
    tri_pos = tb.triples[cand_tri]  # [B, K, 3]
    my_cand_cards = hand_cards_13.unsqueeze(1).expand(B, K, 13).gather(2, tri_pos)  # [B, K, 3]

    # Expand across (B, W, K) -> N = B * W * K
    N = B * W * K
    exp_hands = worlds[:, :, None, :, :].expand(B, W, K, 4, 52).reshape(N, 4, 52)
    exp_passes = opp_passes[:, :, None, :, :].expand(B, W, K, 4, 3).reshape(N, 4, 3).clone()
    exp_passes[:, 0, :] = my_cand_cards[:, None, :, :].expand(B, W, K, 3).reshape(N, 3)
    exp_dir = pass_dir[:, None, None].expand(B, W, K).reshape(N)
    exp_scores = match_scores[:, None, None, :].expand(B, W, K, 4).reshape(N, 4)

    t0_state = apply_passes_gpu(
        exp_hands,
        exp_dir,
        exp_passes,
        exp_scores,
        rules_id=rules_id,
        target_score=target_score,
    )

    v0_u01_flat, v0_own_flat, v0_conc_flat = evaluate_v4c_trick0_values(
        v4c_teacher,
        t0_state,
        util_table,
        target_score=target_score,
        rules_id=rules_id,
        chunk_size=v4c_chunk_size,
        amp_dtype=amp_dtype,
    )
    v0_u01 = v0_u01_flat.reshape(B, W, K)
    v0_own = v0_own_flat.reshape(B, W, K)
    v0_conc = v0_conc_flat.reshape(B, W, K)

    u_star = v0_u01.mean(dim=1)          # [B, K]
    own_moon_t = v0_own.mean(dim=1)      # [B, K]
    conc_moon_t = v0_conc.mean(dim=1)    # [B, K]

    if W_mc > 0 and float(cv_beta) > 0.0:
        N_mc = B * W_mc * K
        mc_hands = worlds[:, :W_mc, None, :, :].expand(B, W_mc, K, 4, 52).reshape(N_mc, 4, 52)
        mc_passes = opp_passes[:, :W_mc, None, :, :].expand(B, W_mc, K, 4, 3).reshape(N_mc, 4, 3).clone()
        mc_passes[:, 0, :] = my_cand_cards[:, None, :, :].expand(B, W_mc, K, 3).reshape(N_mc, 3)
        mc_dir = pass_dir[:, None, None].expand(B, W_mc, K).reshape(N_mc)
        mc_scores = match_scores[:, None, None, :].expand(B, W_mc, K, 4).reshape(N_mc, 4)

        mc_state = apply_passes_gpu(
            mc_hands,
            mc_dir,
            mc_passes,
            mc_scores,
            rules_id=rules_id,
            target_score=target_score,
        )
        u_mc_flat, own_mc_flat, conc_mc_flat = rollout_hand_to_end_u01(
            mc_state,
            util_table,
            play_model=play_rollout_model,
            target_score=target_score,
            rules_id=rules_id,
            amp_dtype=amp_dtype,
        )
        u_mc = u_mc_flat.reshape(B, W_mc, K)
        own_mc = own_mc_flat.reshape(B, W_mc, K)
        conc_mc = conc_mc_flat.reshape(B, W_mc, K)

        beta = max(0.0, min(1.0, float(cv_beta)))
        cv_resid = (u_mc - v0_u01[:, :W_mc, :]).mean(dim=1)  # [B, K]
        u_star = u_star + beta * cv_resid
        own_moon_t = (own_moon_t + 0.5 * beta * (own_mc - v0_own[:, :W_mc, :]).mean(dim=1)).clamp(0.0, 1.0)
        conc_moon_t = (conc_moon_t + 0.5 * beta * (conc_mc - v0_conc[:, :W_mc, :]).mean(dim=1)).clamp(0.0, 1.0)

    delta_u_star = u_star - u_star.mean(dim=1, keepdim=True)
    return {
        "u_star": u_star,
        "delta_u_star": delta_u_star,
        "own_moon": own_moon_t,
        "conc_moon": conc_moon_t,
        "v0_u01_mean": v0_u01.mean(dim=1),
    }


# ---------------------------------------------------------------------------
# Diagnostics: Per-Direction Q♠, Unprotected A♠/K♠, 2♣ & Minor-Void Rates
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_pass_direction_diagnostics(
    model: nn.Module,
    *,
    is_student: bool = False,
    deals_per_dir: int = 256,
    target_score: int = 75,
    rules_id: int = 3,
    device: torch.device = torch.device("cpu"),
    seed: int = 9991,
) -> dict[str, dict[str, float]]:
    """Measure per-direction (`Left`, `Right`, `Across`) Q♠, unprotected A♠/K♠, 2♣, and voiding behavior."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    tb = _EnvTables.get(device)
    report: dict[str, dict[str, float]] = {}

    for d_idx, d_name in enumerate(PASS_DIR_NAMES):
        pre_hands, _, _ = deal_hands_gpu(
            deals_per_dir, device, rules_id=rules_id, target_score=target_score, generator=gen
        )
        pdir = torch.full((deals_per_dir,), d_idx, device=device, dtype=torch.long)
        mscores = sample_realistic_match_scores(deals_per_dir, target_score, device, generator=gen)
        t_inp, h52, g54, hc13 = extract_pass_v4_inputs(
            pre_hands, 0, pdir, mscores, target_score=target_score, rules_id=rules_id
        )

        if is_student:
            scores = model(h52, g54, hc13, pdir)
        else:
            scores = model(t_inp).scores

        chosen_tri = scores.argmax(dim=1)  # [B]
        chosen_cards = hc13.gather(1, tb.triples[chosen_tri])  # [B, 3]

        # Pre-pass hand flags
        has_qs = (hc13 == QS_INDEX).any(dim=1)
        has_ks = (hc13 == 37).any(dim=1)
        has_as = (hc13 == 38).any(dim=1)
        has_2c = (hc13 == 0).any(dim=1)
        sp_below = ((hc13 >= 26) & (hc13 < QS_INDEX)).sum(dim=1)

        qs_unprot_hand = has_qs & (sp_below < 3)
        as_unprot_hand = has_as & (~has_qs) & (sp_below < 2)
        ks_unprot_hand = has_ks & (~has_qs) & (sp_below < 2)

        passed_qs = (chosen_cards == QS_INDEX).any(dim=1)
        passed_as = (chosen_cards == 38).any(dim=1)
        passed_ks = (chosen_cards == 37).any(dim=1)
        passed_2c = (chosen_cards == 0).any(dim=1)

        deltas = compute_post_pass_delta_features(hc13, include_is_2c=True)
        chosen_deltas = deltas[torch.arange(deals_per_dir, device=device), chosen_tri]
        minor_void = chosen_deltas[:, 1]

        def _rate(num_mask: torch.Tensor, den_mask: torch.Tensor) -> float:
            den = int(den_mask.sum().item())
            return float((num_mask & den_mask).sum().item()) / float(den) if den > 0 else 0.0

        report[d_name] = {
            "n_deals": float(deals_per_dir),
            "qs_pass_rate": _rate(passed_qs, has_qs),
            "qs_unprot_pass_rate": _rate(passed_qs, qs_unprot_hand),
            "as_unprot_pass_rate": _rate(passed_as, as_unprot_hand),
            "ks_unprot_pass_rate": _rate(passed_ks, ks_unprot_hand),
            "2c_pass_rate": _rate(passed_2c, has_2c),
            "minor_void_rate": float(minor_void.mean().item()),
        }

    if was_training:
        model.train()
    return report


@torch.no_grad()
def evaluate_pass_v5_validation(
    teacher: PassSetTransformerV4,
    *,
    student: PassNetV4Student | None,
    v4c_teacher: nn.Module,
    util_table: GPUUtilityTable,
    human_pass_model: EmpiricalHumanPassModel | None,
    cfg: PassV5TrainConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate Teacher (and optional INT8 Student) on fixed CRN validation deals across {75, 100, 150}."""
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 7777)
    was_t = teacher.training
    teacher.eval()
    if student is not None:
        was_s = student.training
        student.eval()
    else:
        was_s = False

    n_total = max(6, int(cfg.val_deals))
    # Partition across {75, 100, 150} respecting ~60/34/6 mixture (with >=1 deal per bucket)
    n_150 = max(1, int(round(n_total * 0.06)))
    n_100 = max(1, int(round(n_total * 0.34)))
    n_75 = max(1, n_total - n_100 - n_150)

    t_regrets: list[float] = []
    t_top1_hits: list[float] = []
    s_regrets: list[float] = []
    s_agree_t: list[float] = []
    s_kl_t: list[float] = []

    for tgt, n_sub in ((75, n_75), (100, n_100), (150, n_150)):
        pre_hands, _, _ = deal_hands_gpu(n_sub, device, rules_id=cfg.rules_id, target_score=tgt, generator=gen)
        pdir = torch.arange(n_sub, device=device, dtype=torch.long) % 3
        mscores = sample_realistic_match_scores(n_sub, tgt, device, generator=gen)
        t_inp, h52, g54, hc13 = extract_pass_v4_inputs(
            pre_hands, 0, pdir, mscores, target_score=tgt, rules_id=cfg.rules_id
        )
        t_scores = teacher(t_inp).scores.float()
        cands = select_pass_v5_candidates(
            hc13,
            t_scores,
            pdir,
            k_model=cfg.k_model,
            k_tactical=cfg.k_tactical,
            k_random=cfg.k_random,
            explore_eps=0.0,
            generator=gen,
        )
        tgt_dict = compute_crn_control_variate_targets(
            pre_hands[:, 0, :],
            hc13,
            cands,
            pdir,
            mscores,
            target_score=tgt,
            rules_id=cfg.rules_id,
            v4c_teacher=v4c_teacher,
            util_table=util_table,
            opp_pass_model=teacher,
            human_pass_model=human_pass_model,
            play_rollout_model=None,
            n_worlds=cfg.val_worlds,
            n_mc_worlds=min(cfg.n_mc_worlds, cfg.val_worlds),
            human_opp_frac=cfg.human_opp_frac,
            cv_beta=cfg.cv_beta,
            v4c_chunk_size=cfg.v4c_chunk_size,
            amp_dtype=amp_dtype,
            generator=gen,
        )
        du = tgt_dict["delta_u_star"]  # [n_sub, K]
        best_u, best_idx = du.max(dim=1)

        t_cand_s = t_scores.gather(1, cands)
        t_pick = t_cand_s.argmax(dim=1)
        t_pick_u = du.gather(1, t_pick.unsqueeze(1)).squeeze(1)
        t_regrets.extend((best_u - t_pick_u).tolist())
        t_top1_hits.extend((t_pick == best_idx).float().tolist())

        if student is not None:
            s_scores = student(h52, g54, hc13, pdir).float()
            s_cand_s = s_scores.gather(1, cands)
            s_pick = s_cand_s.argmax(dim=1)
            s_pick_u = du.gather(1, s_pick.unsqueeze(1)).squeeze(1)
            s_regrets.extend((best_u - s_pick_u).tolist())
            s_agree_t.extend((s_scores.argmax(dim=1) == t_scores.argmax(dim=1)).float().tolist())
            t_c = t_scores - t_scores.mean(dim=1, keepdim=True)
            s_c = s_scores - s_scores.mean(dim=1, keepdim=True)
            log_pt = F.log_softmax(t_c, dim=1)
            log_ps = F.log_softmax(s_c, dim=1)
            kl = (log_pt.exp() * (log_pt - log_ps)).sum(dim=1)
            s_kl_t.extend(kl.tolist())

    res: dict[str, Any] = {
        "teacher_regret_pp": float(sum(t_regrets) / max(1, len(t_regrets))) * 100.0,
        "teacher_top1_vs_oracle": float(sum(t_top1_hits) / max(1, len(t_top1_hits))),
        "teacher_dir_diag": run_pass_direction_diagnostics(
            teacher,
            is_student=False,
            deals_per_dir=cfg.diag_deals_per_dir,
            target_score=75,
            rules_id=cfg.rules_id,
            device=device,
            seed=cfg.seed + 8888,
        ),
    }
    if student is not None:
        res["student_regret_pp"] = float(sum(s_regrets) / max(1, len(s_regrets))) * 100.0
        res["student_top1_vs_teacher"] = float(sum(s_agree_t) / max(1, len(s_agree_t)))
        res["student_kl_vs_teacher"] = float(sum(s_kl_t) / max(1, len(s_kl_t)))
        res["student_dir_diag"] = run_pass_direction_diagnostics(
            student,
            is_student=True,
            deals_per_dir=cfg.diag_deals_per_dir,
            target_score=75,
            rules_id=cfg.rules_id,
            device=device,
            seed=cfg.seed + 8888,
        )

    if was_t:
        teacher.train()
    if student is not None and was_s:
        student.train()
    return res


# ---------------------------------------------------------------------------
# Distillation: PassV5 Teacher -> PassNetV4Student (.ihbn)
# ---------------------------------------------------------------------------


def distill_pass_v5_to_student(
    teacher: PassSetTransformerV4,
    cfg: PassV5TrainConfig,
    *,
    device: torch.device,
    out_ihbn: Path | None = None,
    warm_start_ihbn: str | Path | None = None,
    amp_dtype: torch.dtype | None = None,
) -> tuple[PassNetV4Student, dict[str, Any]]:
    """Distill trained `PassV5` Teacher into INT8 8-descriptor `PassNetV4Student` (`ARCH_ID_PASS_V4`)."""
    teacher.eval().requires_grad_(False)
    s_cfg = PassV4StudentConfig(
        bag_d=cfg.student_bag_d,
        ctx_d=cfg.student_ctx_d,
        triple_res_dim=cfg.student_triple_res_dim,
        with_triple_res=True,
        bridge_teacher_dim=teacher.cfg.d_model,
    )
    student = PassNetV4Student(s_cfg).to(device)

    if warm_start_ihbn and Path(warm_start_ihbn).exists():
        try:
            raw_ws = Path(warm_start_ihbn).read_bytes()
            ws_net = frozen_pass_v4_ihbn(raw_ws, device)
            if ws_net.cfg.bag_d == s_cfg.bag_d and ws_net.cfg.ctx_d == s_cfg.ctx_d:
                with torch.no_grad():
                    student.bag.weight.copy_(ws_net.bag.weight)
                    student.bag_bias.copy_(ws_net.bag_bias)
                    student.context.load_state_dict(ws_net.context.state_dict())
                    student.single.load_state_dict(ws_net.single.state_dict())
                    student.interaction.load_state_dict(ws_net.interaction.state_dict())
                    student.pair.load_state_dict(ws_net.pair.state_dict())
                    if ws_net.triple_ctx is not None and student.triple_ctx is not None:
                        if ws_net.cfg.triple_res_dim == s_cfg.triple_res_dim:
                            student.triple_ctx.load_state_dict(ws_net.triple_ctx.state_dict())
                            student.triple_kept.load_state_dict(ws_net.triple_kept.state_dict())
                            student.triple_out.load_state_dict(ws_net.triple_out.state_dict())
        except Exception:
            pass

    distill_loss_fn = PassDistillationLossV4(
        PassDistillLossWeights(
            w_kl_full=1.0,
            w_kl_topk=0.6,
            w_l1_centered=0.3,
            w_bridge=0.1,
            temp=1.25,
            topk=16,
            topk_temp=0.85,
        )
    )
    opt = torch.optim.AdamW(student.parameters(), lr=cfg.distill_lr, weight_decay=1e-4)
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 4242)
    qat_start_step = int(round(cfg.distill_steps * cfg.distill_qat_start_frac))
    use_amp = amp_dtype is not None and device.type == "cuda"

    last_loss = 0.0
    for step in range(1, cfg.distill_steps + 1):
        # Cosine LR schedule with 5% warmup
        warmup = max(1, int(0.05 * cfg.distill_steps))
        if step <= warmup:
            lr = cfg.distill_lr * (float(step) / float(warmup))
        else:
            prog = float(step - warmup) / float(max(1, cfg.distill_steps - warmup))
            lr = cfg.distill_lr_min + 0.5 * (cfg.distill_lr - cfg.distill_lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        student.qat = step > qat_start_step
        tgt = sample_target_score_choice(gen)
        pre_hands, _, _ = deal_hands_gpu(
            cfg.distill_batch_size, device, rules_id=cfg.rules_id, target_score=tgt, generator=gen
        )
        pdir = torch.randint(0, 3, (cfg.distill_batch_size,), device=device, generator=gen, dtype=torch.long)
        mscores = sample_realistic_match_scores(cfg.distill_batch_size, tgt, device, generator=gen)
        t_inp, h52, g54, hc13 = extract_pass_v4_inputs(
            pre_hands, 0, pdir, mscores, target_score=tgt, rules_id=cfg.rules_id
        )
        kp = compute_kept_profile_24(hc13)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                t_out = teacher(t_inp, kept_profile_24=kp)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and not student.qat):
            s_out = student(h52, g54, hc13, pdir, kept_profile_24=kp, return_output=True)
            losses = distill_loss_fn(s_out, t_out)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        last_loss = float(losses["total"].item())

    student.eval()
    student.qat = True
    raw_ihbn = student.export_ihbn_v4(rules_id=cfg.rules_id)
    parsed = read_ihbn_pass_v4(raw_ihbn)
    assert parsed["arch_id"] == ARCH_ID_PASS_V4
    assert len(parsed["descriptors"]) == 8

    # Verify exact INT8 parity between Python QAT student and deserialized frozen `.ihbn`
    frozen_s = frozen_pass_v4_ihbn(raw_ihbn, device)
    with torch.no_grad():
        chk_hands, _, _ = deal_hands_gpu(8, device, rules_id=cfg.rules_id, target_score=75, generator=gen)
        chk_dir = torch.arange(8, device=device, dtype=torch.long) % 3
        chk_scores = sample_realistic_match_scores(8, 75, device, generator=gen)
        _, h52_c, g54_c, hc13_c = extract_pass_v4_inputs(
            chk_hands, 0, chk_dir, chk_scores, target_score=75, rules_id=cfg.rules_id
        )
        s_qat = student(h52_c, g54_c, hc13_c, chk_dir)
        s_ihbn = frozen_s(h52_c, g54_c, hc13_c, chk_dir)
        int8_max_diff = float((s_qat - s_ihbn).abs().max().item())

    if out_ihbn is not None:
        out_ihbn.parent.mkdir(parents=True, exist_ok=True)
        out_ihbn.write_bytes(raw_ihbn)

    info = {
        "final_distill_loss": last_loss,
        "student_params": count_parameters(student),
        "ihbn_bytes": len(raw_ihbn),
        "arch_id": hex(parsed["arch_id"]),
        "n_descriptors": len(parsed["descriptors"]),
        "int8_parity_max_diff": int8_max_diff,
        "out_ihbn": str(out_ihbn) if out_ihbn is not None else None,
    }
    return frozen_s, info


# ---------------------------------------------------------------------------
# Main PassV5 Training Pipeline
# ---------------------------------------------------------------------------


def _build_v4c_evaluator(
    v4c_ckpt: str | Path | None,
    device: torch.device,
    *,
    smoke: bool = False,
) -> nn.Module:
    if v4c_ckpt and Path(v4c_ckpt).exists():
        teacher, _ = load_v4_teacher_checkpoint(v4c_ckpt, device)
        teacher.eval().requires_grad_(False)
        return teacher
    if not smoke:
        raise FileNotFoundError(
            f"V4C teacher checkpoint not found: {v4c_ckpt!r}. Pass --v4c-ckpt <path> or --smoke for CPU test."
        )
    # Lightweight synthetic V4C evaluator for fast CPU --smoke verification
    tiny_cfg = V4CConfig(
        d_model=64,
        n_heads=1,
        d_ff=128,
        n_stem_blocks=1,
        n_axial_layers=1,
        n_hist_layers=1,
        n_card_layers=1,
        utility_hidden=64,
        utility_mode="simplex",
    )
    tiny = SuitEquivariantAxialHybrid(tiny_cfg).to(device).eval().requires_grad_(False)
    return tiny


def train_pass_v5(
    cfg: PassV5TrainConfig,
    *,
    v4c_ckpt: str | Path | None = None,
    human_bundle_path: str | Path | None = "ml/data/human_play_v4_bundle.pt",
    warm_start_ihbn: str | Path | None = None,
    out_dir: str | Path = "checkpoints/pass_v5",
    out_ihbn: str | Path | None = None,
    smoke: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run full PassV5 training -> validation -> PassNetV4Student distillation -> `.ihbn` export."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() and not smoke else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ihbn_path = Path(out_ihbn) if out_ihbn is not None else (out_path / "pass_v5.ihbn")

    util_table = GPUUtilityTable().to(device)
    v4c_teacher = _build_v4c_evaluator(v4c_ckpt, device, smoke=smoke)
    human_pass_model = load_empirical_human_pass_model(human_bundle_path, device)

    t_cfg = PassV4TeacherConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        triple_dim=cfg.triple_dim,
        pair_rank=cfg.pair_rank,
        dropout=cfg.dropout,
        strict_cd_equivariant=True,
        include_is_2c=True,
        use_abs_gap_score_ctx=True,
        use_post_pass_deltas=True,
        with_util_head=True,
        with_moon_heads=True,
    )
    teacher = PassSetTransformerV4(t_cfg).to(device)
    ema_teacher = copy.deepcopy(teacher).eval().requires_grad_(False)
    opt = torch.optim.AdamW(teacher.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = amp_dtype is not None and device.type == "cuda"

    history: list[dict[str, float]] = []
    for step in range(1, cfg.steps + 1):
        # Cosine LR with 5% warmup
        warmup = max(1, int(0.05 * cfg.steps))
        if step <= warmup:
            lr = cfg.lr * (float(step) / float(warmup))
        else:
            prog = float(step - warmup) / float(max(1, cfg.steps - warmup))
            lr = cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        tgt = sample_target_score_choice(gen)
        pre_hands, _, _ = deal_hands_gpu(
            cfg.deals_per_step, device, rules_id=cfg.rules_id, target_score=tgt, generator=gen
        )
        pdir = torch.randint(0, 3, (cfg.deals_per_step,), device=device, generator=gen, dtype=torch.long)
        mscores = sample_realistic_match_scores(cfg.deals_per_step, tgt, device, generator=gen)
        t_inp, _, _, hc13 = extract_pass_v4_inputs(
            pre_hands, 0, pdir, mscores, target_score=tgt, rules_id=cfg.rules_id
        )

        # Candidate selection using EMA teacher + decaying exploration
        eps = cfg.explore_eps * max(0.0, 1.0 - float(step - 1) / float(max(1, cfg.steps)))
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                prop_scores = ema_teacher(t_inp).scores
            cands = select_pass_v5_candidates(
                hc13,
                prop_scores,
                pdir,
                k_model=cfg.k_model,
                k_tactical=cfg.k_tactical,
                k_random=cfg.k_random,
                explore_eps=eps,
                generator=gen,
            )

        # CRN Control-Variate targets (V4C Trick-0 Value + MC residual)
        targets = compute_crn_control_variate_targets(
            pre_hands[:, 0, :],
            hc13,
            cands,
            pdir,
            mscores,
            target_score=tgt,
            rules_id=cfg.rules_id,
            v4c_teacher=v4c_teacher,
            util_table=util_table,
            opp_pass_model=ema_teacher,
            human_pass_model=human_pass_model,
            play_rollout_model=None,
            n_worlds=cfg.n_worlds,
            n_mc_worlds=cfg.n_mc_worlds,
            human_opp_frac=cfg.human_opp_frac,
            cv_beta=cfg.cv_beta,
            v4c_chunk_size=cfg.v4c_chunk_size,
            amp_dtype=amp_dtype,
            generator=gen,
        )

        # Selective C<->D augmentation ONLY on hands that hold neither 2♣ (0) nor 2♦ (13)
        if cfg.cd_aug_prob > 0.0:
            has_2c_or_2d = ((hc13 == 0) | (hc13 == 13)).any(dim=1)
            do_flip = (~has_2c_or_2d) & (torch.rand((cfg.deals_per_step,), device=device, generator=gen) < cfg.cd_aug_prob)
            if bool(do_flip.any()):
                swp_hc13, _, tri_perm = swap_cd_hand_and_triple_perm(hc13)
                hc13_aug = torch.where(do_flip[:, None], swp_hc13, hc13)
                cands_aug = torch.where(do_flip[:, None], tri_perm.gather(1, cands), cands)
                t_inp = PassTeacherInputs(
                    hand_cards_13=hc13_aug,
                    pass_dir=t_inp.pass_dir,
                    scores_rel=t_inp.scores_rel,
                    target_score=t_inp.target_score,
                    rules_id=t_inp.rules_id,
                    allow_moon_minus_26=t_inp.allow_moon_minus_26,
                    qs_breaks_hearts=t_inp.qs_breaks_hearts,
                )
                cands = cands_aug

        teacher.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = teacher(t_inp)
            losses = pass_v5_training_loss(
                out,
                cands,
                targets["delta_u_star"],
                own_moon_target=targets["own_moon"],
                conc_moon_target=targets["conc_moon"],
                pass_temp=cfg.pass_temp,
                w_smooth_l1=cfg.w_smooth_l1,
                w_pl_topk=cfg.w_pl_topk,
                pl_topk=cfg.pl_topk,
                w_util=cfg.w_util,
                w_own_moon=cfg.w_own_moon,
                w_conc_moon=cfg.w_conc_moon,
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), cfg.grad_clip)
        opt.step()

        # EMA update
        with torch.no_grad():
            d_ema = min(cfg.ema_decay, 1.0 - 1.0 / float(step + 5))
            for p_e, p_m in zip(ema_teacher.parameters(), teacher.parameters(), strict=True):
                p_e.lerp_(p_m, 1.0 - d_ema)

        rec = {
            "step": float(step),
            "target_score": float(tgt),
            "total": float(losses["total"].item()),
            "smooth_l1": float(losses["smooth_l1"].item()),
            "pl_topk_kl": float(losses["pl_topk_kl"].item()),
            "util_l1": float(losses["util_l1"].item()),
            "own_moon_bce": float(losses["own_moon_bce"].item()),
            "conc_moon_bce": float(losses["conc_moon_bce"].item()),
        }
        history.append(rec)

    # Save PassV5 Teacher checkpoint
    teacher_ckpt = out_path / "pass_v5_teacher.pt"
    torch.save(
        {
            "teacher_cfg": asdict(t_cfg),
            "train_cfg": asdict(cfg),
            "model_state_dict": ema_teacher.state_dict(),
            "raw_state_dict": teacher.state_dict(),
            "history": history,
        },
        teacher_ckpt,
    )

    # Distill PassV5 Teacher -> INT8 8-descriptor PassNetV4Student (.ihbn)
    frozen_student, distill_info = distill_pass_v5_to_student(
        ema_teacher,
        cfg,
        device=device,
        out_ihbn=ihbn_path,
        warm_start_ihbn=warm_start_ihbn,
        amp_dtype=amp_dtype,
    )

    # Automated validation + Left/Right/Across Q♠ & unprotected A♠/K♠ diagnostics
    val_report = evaluate_pass_v5_validation(
        ema_teacher,
        student=frozen_student,
        v4c_teacher=v4c_teacher,
        util_table=util_table,
        human_pass_model=human_pass_model,
        cfg=cfg,
        device=device,
        amp_dtype=amp_dtype,
    )

    summary = {
        "smoke": bool(smoke),
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "teacher_params": count_parameters(ema_teacher),
        "teacher_ckpt": str(teacher_ckpt),
        "human_pass_model_loaded": human_pass_model is not None,
        "initial_loss": history[0]["total"] if history else 0.0,
        "final_loss": history[-1]["total"] if history else 0.0,
        "distill": distill_info,
        "validation": val_report,
    }
    (out_path / "pass_v5_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_smoke_config(seed: int = 2026) -> PassV5TrainConfig:
    """Fast CPU configuration verifying every PassV5 codepath end-to-end in a few seconds."""
    return PassV5TrainConfig(
        d_model=128,
        n_heads=2,
        d_ff=256,
        n_layers=2,
        triple_dim=64,
        pair_rank=16,
        dropout=0.0,
        student_bag_d=64,
        student_ctx_d=128,
        student_triple_res_dim=32,
        n_worlds=4,
        n_mc_worlds=2,
        k_model=4,
        k_tactical=2,
        k_random=2,
        v4c_chunk_size=128,
        steps=3,
        deals_per_step=4,
        distill_steps=4,
        distill_batch_size=8,
        val_deals=6,
        val_worlds=3,
        diag_deals_per_dir=32,
        seed=seed,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IronHeart PassV5 Trainer + PassNetV4Student (.ihbn) Distiller")
    p.add_argument("--smoke", action="store_true", help="Run fast CPU end-to-end smoke test")
    p.add_argument("--v4c-ckpt", type=str, default="", help="Path to calibrated V4C teacher .pt checkpoint")
    p.add_argument(
        "--human-bundle",
        type=str,
        default="ml/data/human_play_v4_bundle.pt",
        help="Path to human_play_v4_bundle.pt containing calibrated EmpiricalHumanPassModel",
    )
    p.add_argument("--warm-start-ihbn", type=str, default="", help="Optional existing pass.ihbn for student warm-start")
    p.add_argument("--out-dir", type=str, default="checkpoints/pass_v5", help="Output directory for checkpoints/reports")
    p.add_argument("--out-ihbn", type=str, default="", help="Output path for distilled PassNetV4Student .ihbn")
    p.add_argument("--steps", type=int, default=0, help="Override training steps")
    p.add_argument("--distill-steps", type=int, default=0, help="Override student distillation steps")
    p.add_argument("--n-worlds", type=int, default=0, help="Override W CRN opponent worlds")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = build_smoke_config(seed=args.seed) if args.smoke else PassV5TrainConfig(seed=args.seed)
    if args.steps > 0:
        cfg.steps = int(args.steps)
    if args.distill_steps > 0:
        cfg.distill_steps = int(args.distill_steps)
    if args.n_worlds > 0:
        cfg.n_worlds = int(args.n_worlds)

    summary = train_pass_v5(
        cfg,
        v4c_ckpt=args.v4c_ckpt or None,
        human_bundle_path=args.human_bundle or None,
        warm_start_ihbn=args.warm_start_ihbn or None,
        out_dir=args.out_dir,
        out_ihbn=args.out_ihbn or None,
        smoke=bool(args.smoke),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
