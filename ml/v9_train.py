#!/usr/bin/env python3
"""IronHeart v9 Isolated-Head H100 Trainer (`v9-pass`, `v9-play-value`, `v9-belief`).

Implements the v9 transfer blueprint from `ml/opt_reviews/v9_transfer_diagnosis.md`:
- One head per H100 experiment, warm-started from the frozen production models
  (`models/play.ihbn` v6, `models/belief.ihbn` v7, `models/pass.ihbn` v5).
- Zero joint-training policy drift or pass-shrinkage collapse.
- Exact Rust-matched objectives:
  1. `v9-pass`:
     - Frozen `v6` play + mixed `v5`/Gen8/PlayOK-human opponents.
     - 32-candidate deduplicated pool (v5 top-10 + learner top-10 + heuristic + diverse).
     - 48 Q♠-stratified common worlds per deal (unseen Q♠ balanced 16/16/16 across seats 1/2/3).
     - NO shrinkage; reliability-weighted top-5/top-10 pairwise ranking + listwise CE
       + 286-way `KL(v5 || student)` anchor.
     - Held-out validation tracking top-1 EV AND top-5 hybrid-pool max EV vs frozen v5.
  2. `v9-play-value`:
     - Warm-starts from shipped v6 and FREEZES `bag`, `bag_bias`, `l1`, `l2`, `policy`,
       and `policy_tactical` completely -> 0.000000 policy drift guaranteed on export.
     - Trains ONLY the 149-logit value head (QAT from step 1) on millions of fresh H100
       hands with Rust-matched rollout mix (40% v6, 30% v6/Gen8 mixed, 30% PlayOK human
       moon-shooters) and partial pass-knowledge masking (`out_known=in_known=False` on
       simulated non-focal actors).
     - Optimizes leaf-weighted `ValueLossGPU` (NLL + 0.35 event Brier) PLUS exact
       differentiable 4-seat shared-first U01 MSE on empty-table tricks 7-10 leaves.
     - Held-out validation on frozen v6, mixed v6/Gen8 eligible leaves, and human-meta leaves.
  3. `v9-belief`:
     - Warm-starts from shipped v7, freezes play (v6) & pass (v5).
     - Collects trajectories from 50% v6 + 25% Gen8 mixed + 25% PlayOK human-meta passes/play.
     - Oversamples early/mid ambiguous-Q♠ plies (4..28) alongside late gate plies (32..43).
     - Optimizes Sinkhorn capacity-calibrated NLL + Q♠ Brier + exact DP `exact_ply_nll`
       + `kl_v7_coef * KL(P_v7 || P_student)` anchor to prevent live-human overconfidence.
     - Held-out exact DP validation on BOTH bot-mixed and human-meta ambiguous-Q♠ cohorts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod
import obs as obs_mod
from gpu_belief_dp import (
    QS_INDEX,
    _allowed_from_dom,
    _as_52_3,
    _free_and_caps,
    exact_dp_belief_loss_gpu,
    exact_ply_nll,
    sinkhorn_belief_loss_gpu,
    sinkhorn_marginals,
)
from gpu_env import (
    _EnvTables,
    _step_core,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    encode_rollout_step_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    human_meta_pass_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_models import (
    HEART_P_NP,
    BeliefNetGPU,
    PassNetGPU,
    PlayNetGPU,
    ValueLossGPU,
    cached_play_qat,
    frozen_ihbn,
)
from gpu_train import (
    _atomic_torch_save,
    _atomic_write_bytes,
    _make_adamw,
    _select_device,
    _unwrap_mod,
    choose_passes_net,
    fixed_value_brier,
    fixed_value_positions,
    initialize_rules_row,
)
from gpu_utility import GPUUtilityTable

_LOG_ZERO = -1e9


@dataclass
class V9Config:
    recipe: str = "v9-pass"  # "v9-pass" | "v9-play-value" | "v9-belief"
    rules_id: int = 3
    target_score: int = 75
    mixed_targets: bool = True
    iters: int = 1000
    max_wall_minutes: float = 40.0
    seed: int = 42
    warm_start_dir: str = str(Path(__file__).resolve().parent.parent / "models")
    out_dir: str = "ml/checkpoints/v9"
    bf16: bool = True
    compile_models: bool = True
    qat: bool = True
    eval_every: int = 25
    ckpt_every: int = 25
    # --- v9-pass ---
    pass_deals: int = 8
    pass_candidates: int = 32
    pass_worlds: int = 48  # must be multiple of 3 for Q♠ stratification
    lr_pass: float = 3e-5
    pass_temp: float = 0.05
    pass_kl_v5_coef: float = 0.15
    pass_list_coef: float = 0.25
    pass_val_deals: int = 128
    # --- v9-play-value ---
    value_batch_games: int = 4096
    value_minibatch_size: int = 32768
    lr_value: float = 3e-4
    value_event_coef: float = 0.35
    value_u01_coef: float = 4.0
    value_u01_draws: int = 8
    value_leaf_weight: float = 3.0
    value_high_score_weight: float = 2.0
    value_partial_pass_frac: float = 0.50
    value_val_games: int = 2048
    # --- v9-belief ---
    belief_batch_games: int = 2048
    belief_minibatch_size: int = 8192
    lr_belief: float = 2e-5
    belief_kl_v7_coef: float = 0.15
    belief_qs_weight: float = 2.0
    belief_brier_weight: float = 0.25
    belief_exact_rows: int = 64
    belief_val_rows: int = 256


# ---------------------------------------------------------------------------
# Differentiable Exact 4-Seat Empty-Table U01 Expectation (Rust Leaf Match)
# ---------------------------------------------------------------------------

def expected_u01_empty_table_gpu(
    val_logits: torch.Tensor,
    h_rel: torch.Tensor,
    q_done_rel: torch.Tensor,
    scores_rel: torch.Tensor,
    util_table: GPUUtilityTable,
    target_score: int | torch.Tensor = 75,
    rules_id: int = 3,
    n_draws: int = 8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Rao-Blackwellized differentiable 4-seat expected U01 for empty-table states.

    Matches `src/bots/nnue.rs` & `value_head_expected_u01_gpu` on empty-table leaves
    (`table_hearts == 0`, `queen_bundled == False`, `cand_w == all True`).
    Returns `[N, 4]` float32 expected U01 for relative seats `(0=actor, 1, 2, 3)` with
    exact smooth gradients flowing into ALL 149 logits of `val_logits`.
    """
    dev = val_logits.device
    N = int(val_logits.shape[0])
    if N == 0:
        return torch.zeros((0, 4), device=dev, dtype=torch.float32)

    ar4 = torch.arange(4, device=dev, dtype=torch.long)
    eye4 = torch.eye(4, device=dev, dtype=torch.bool)
    heart_p = torch.as_tensor(HEART_P_NP, device=dev, dtype=torch.float32)  # [9, 4]

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        vl = val_logits.float()
        cls_logits = vl[:, :5]
        comp = vl[:, 5:].reshape(N, 4, 4, 9)  # [N, w, q, k]

        h = h_rel.float()
        h_sum = h.sum(dim=1)
        resid = (13.0 - h_sum).clamp(0.0, 13.0)  # [N]

        done = q_done_rel >= 0
        q_ok = torch.where(
            done[:, None],
            F.one_hot(q_done_rel.long().clamp(0, 3), 4).bool(),
            torch.ones((N, 4), device=dev, dtype=torch.bool),
        )  # [N, 4]

        conc = (h_sum[:, None] == h)  # [N, 4]
        moon_ok = q_ok & conc  # [N, 4]
        normal_qk_ok = q_ok[:, :, None] & (~conc[:, :, None] | (resid[:, None, None] > 0))  # [N, 4, 1] -> [N, 4, 9]
        normal_qk_ok = normal_qk_ok.expand(N, 4, 9)
        normal_ok = normal_qk_ok.any(dim=2).any(dim=1)  # [N]

        class_ok = torch.cat([normal_ok[:, None], moon_ok], dim=1)  # [N, 5]
        class_ok = torch.where(class_ok.any(dim=1, keepdim=True), class_ok, torch.ones_like(class_ok))
        p_cls = torch.softmax(cls_logits.masked_fill(~class_ok, _LOG_ZERO), dim=1)  # [N, 5]

        # On empty-table states (`cur_trick_pts == 0`), `default_cand_4 = [True, False, False, False]`,
        # so Rust and ValueLossGPU use ONLY `w == 0` (the first 36 `(q, k)` logits)!
        normal_36_ok = normal_qk_ok.reshape(N, 36)
        normal_36_safe = normal_36_ok.clone()
        normal_36_safe[:, 0] = normal_36_ok[:, 0] | (~normal_ok)
        p_qk = torch.softmax(comp[:, 0, :, :].reshape(N, 36).masked_fill(~normal_36_safe, _LOG_ZERO), dim=1).reshape(N, 4, 9)

        # Exact detached cell utilities E[U | moon_m] and E[U | q, k] for all 4 relative seats
        with torch.no_grad():
            ms = scores_rel.to(torch.int32)
            # 1. Exact moon utilities [N, 4(shooter), 4(seat)]
            ms_4 = ms[:, None, :].expand(N, 4, 4).reshape(N * 4, 4)
            hp_moon = (eye4.float() * 26.0)[None, :, :].expand(N, 4, 4).reshape(N * 4, 4)
            t_4 = target_score.repeat_interleave(4) if isinstance(target_score, torch.Tensor) else target_score
            u_moon = util_table.u01_hand_outcome(ms_4, hp_moon, target_score=t_4, rules_id=rules_id).reshape(N, 4, 4)

            # 2. Expected normal utilities [N, 4(q), 9(k), 4(seat)] using S draws per (q, k)
            S = max(1, int(n_draws))
            # Draw residual hearts for each (n, q, k, s): shape [N, 4, 9, S, 13]
            # Vectorize over M = N * 36 cells -> [M, S, 13]
            M = N * 36
            q_grid = ar4[None, :, None].expand(N, 4, 9).reshape(M)
            k_grid = torch.arange(9, device=dev, dtype=torch.long)[None, None, :].expand(N, 4, 9).reshape(M)
            p_k = heart_p[k_grid]  # [M, 4]
            n_draw = resid[:, None, None].expand(N, 4, 9).reshape(M, 1).expand(M, S)  # [M, S]
            cond = (conc[:, :, None] & (resid[:, None, None] > 0)).expand(N, 4, 9).reshape(M, 1).expand(M, S)

            u_rand = torch.rand((M, S, 13, 4), device=dev, dtype=torch.float32, generator=generator).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u_rand))
            draws = p_k.clamp_min(1e-12).log()[:, None, None, :] + gumbel  # [M, S, 13, 4]
            seat_pick = draws.argmax(dim=-1)  # [M, S, 13]

            # Exact conditional non-Q first draw when concentrated & resid > 0
            draw_idx = torch.arange(13, device=dev, dtype=torch.long)[None, None, :]
            pq = p_k.gather(1, q_grid[:, None]).expand(M, S)  # [M, S]
            u_first = torch.rand((M, S), device=dev, dtype=torch.float32, generator=generator)
            first = (torch.log1p(-u_first * (1.0 - pq.pow(n_draw))) / pq.log()).floor().clamp_min(0)
            first = torch.minimum(first, (n_draw - 1.0).clamp_min(0.0))
            q_exp = q_grid[:, None, None]  # [M, 1, 1]
            non_q = draws.masked_fill(ar4[None, None, None, :] == q_exp[:, :, :, None], -torch.inf).argmax(dim=-1)
            seat_pick = torch.where(cond[:, :, None] & (draw_idx < first[:, :, None]), q_exp, seat_pick)
            seat_pick = torch.where(cond[:, :, None] & (draw_idx == first[:, :, None]), non_q, seat_pick)

            draw_mask = (draw_idx < n_draw[:, :, None]).float()
            d_hearts = torch.zeros((M, S, 4), device=dev, dtype=torch.float32)
            d_hearts.scatter_add_(2, seat_pick, draw_mask)

            h_m = h[:, None, None, :].expand(N, 4, 9, 4).reshape(M, 1, 4)
            q_pts = (F.one_hot(q_grid, 4).float() * 13.0)[:, None, :]  # [M, 1, 4]
            pts_ms = (h_m + d_hearts + q_pts).reshape(M * S, 4)
            ms_ms = ms[:, None, None, None, :].expand(N, 4, 9, S, 4).reshape(M * S, 4)
            t_ms = target_score.repeat_interleave(36 * S) if isinstance(target_score, torch.Tensor) else target_score
            u_qk = util_table.u01_hand_outcome(ms_ms, pts_ms, target_score=t_ms, rules_id=rules_id)
            u_qk = u_qk.reshape(N, 4, 9, S, 4).mean(dim=3)  # [N, 4, 9, 4]

        u_moon_part = (p_cls[:, 1:, None] * u_moon).sum(dim=1)  # [N, 4]
        u_norm_part = p_cls[:, 0:1] * (p_qk[:, :, :, None] * u_qk).sum(dim=(1, 2))  # [N, 4]
        return (u_moon_part + u_norm_part).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Q♠-Stratified Hidden-Card Redealing for PassNet v9
# ---------------------------------------------------------------------------

def deal_stratified_pass_worlds(
    pre_hands: torch.Tensor,
    n_worlds: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Given `pre_hands [P, 4, 52]`, return `[P * W, 4, 52]` with seat 0 fixed and
    hidden cards redealt across seats 1..3, stratifying unseen Q♠ evenly across the
    three opponents (`W` should be a multiple of 3).
    """
    P = int(pre_hands.shape[0])
    W = int(n_worlds)
    dev = pre_hands.device
    seat0 = pre_hands[:, 0, :]  # [P, 52] bool
    has_qs0 = seat0[:, QS_INDEX]  # [P] bool

    # Random sort keys over all 52 cards; seat 0's 13 cards get key +10 (pushed to end).
    keys = torch.rand((P, W, 52), device=dev, dtype=torch.float32, generator=generator)
    keys = keys.masked_fill(seat0[:, None, :], 10.0)

    # For deals where seat 0 does NOT hold Q♠, force Q♠ into seat (1 + w % 3) by
    # assigning key -1.0 (goes to index 0 of the 39 hidden cards), then rotating the
    # 3 opponent blocks so block (w % 3) receives slot 0 (Q♠) + 12 random cards!
    qs_key = torch.where(has_qs0[:, None], keys[:, :, QS_INDEX], torch.full((P, W), -1.0, device=dev))
    keys[:, :, QS_INDEX] = qs_key

    order39 = keys.argsort(dim=2)[:, :, :39]  # [P, W, 39], slot 0 is Q♠ iff ~has_qs0
    # Split into 3 hands of 13 cards: block 0 has Q♠ when ~has_qs0.
    blocks = order39.reshape(P, W, 3, 13)
    # Rotate opponent index by (w % 3) so Q♠ lands equally in opp 0, 1, 2 (seats 1, 2, 3)!
    w_rot = (torch.arange(W, device=dev, dtype=torch.long) % 3)  # [W]
    src_idx = (torch.arange(3, device=dev, dtype=torch.long)[None, :] - w_rot[:, None]) % 3  # [W, 3]
    src_idx = src_idx[None, :, :, None].expand(P, W, 3, 13)
    opp_cards = blocks.gather(2, src_idx).reshape(P * W, 3, 13)

    out = pre_hands.repeat_interleave(W, dim=0).clone()
    out[:, 1:, :].zero_().scatter_(2, opp_cards, True)
    return out


def _select_dedup_candidates(
    v5_scores: torch.Tensor,
    cand_scores: torch.Tensor,
    heur_tri_idx: torch.Tensor,
    human_tri_idx: torch.Tensor,
    k_total: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build deduplicated `[P, K]` candidate triple indices combining:
    - Top-10 from frozen v5
    - Top-10 from current learner
    - Heuristic top-1 + human-meta top-1
    - Uniform random fills up to `k_total`
    """
    P = int(v5_scores.shape[0])
    dev = v5_scores.device
    K = min(int(k_total), 286)

    # Priority order: v5 top-10, learner top-10, heuristic, human, random fills.
    # Vectorized dedup via priority scores over all 286 triples!
    prio = torch.rand((P, 286), device=dev, dtype=torch.float32, generator=generator)

    # Mark heuristic & human top-1 (+2.0)
    prio.scatter_(1, heur_tri_idx[:, None], 2.5)
    prio.scatter_(1, human_tri_idx[:, None], 2.6)

    # Mark learner top-10 (+4.0 .. +4.9)
    k_lrn = min(10, K // 3)
    lrn_top = torch.topk(cand_scores, k=k_lrn, dim=1).indices
    lrn_w = torch.linspace(4.9, 4.0, k_lrn, device=dev)[None, :].expand(P, k_lrn)
    prio.scatter_(1, lrn_top, torch.maximum(prio.gather(1, lrn_top), lrn_w))

    # Mark v5 top-10 (+6.0 .. +6.9)
    k_v5 = min(10, K // 3)
    v5_top = torch.topk(v5_scores, k=k_v5, dim=1).indices
    v5_w = torch.linspace(6.9, 6.0, k_v5, device=dev)[None, :].expand(P, k_v5)
    prio.scatter_(1, v5_top, torch.maximum(prio.gather(1, v5_top), v5_w))

    return torch.topk(prio, k=K, dim=1).indices  # guaranteed K distinct indices in [0, 286)


def _cards_to_triple_idx(hand_13: torch.Tensor, pass_cards_3: torch.Tensor, tb: _EnvTables) -> torch.Tensor:
    """Map `[P, 3]` chosen card IDs to their triple index in `0..285`."""
    # Match each of the 3 cards against sorted hand_13 [P, 13] -> positions [P, 3]
    pos = (hand_13[:, :, None] == pass_cards_3[:, None, :]).long().argmax(dim=1)  # [P, 3]
    pos_sorted = torch.sort(pos, dim=1).values
    # Match against tb.triples [286, 3]
    match = (tb.triples[None, :, :] == pos_sorted[:, None, :]).all(dim=2)  # [P, 286]
    return match.long().argmax(dim=1)


@torch.no_grad()
def eval_pass_pool_gpu(
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    hc13: torch.Tensor,
    cand_tri: torch.Tensor,
    v6_play: nn.Module,
    v5_pass: nn.Module,
    util_table: GPUUtilityTable,
    n_worlds: int,
    target_score: int,
    rules_id: int,
    amp_dtype=None,
    step_core=_step_core,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Roll out `[P, K]` seat-0 pass candidates across `W` Q♠-stratified common worlds.

    Opponent mix across worlds (matching PlayOK + Rust MC passing):
      - `w % 5 in (0, 1, 2)` (60%): opponents pass v5, play frozen v6 greedy
      - `w % 5 == 3`         (20%): opponents pass Gen8 heuristic, play Gen8 heuristic
      - `w % 5 == 4`         (20%): opponents pass human-meta, play human-meta heuristic
    Seat 0 ALWAYS plays frozen v6 greedy (exact Rust PIMC hero policy).
    Returns `world_u [P, W, K]` seat-0 shared-first U01 in [0, 1].
    """
    P, K = int(cand_tri.shape[0]), int(cand_tri.shape[1])
    W = int(n_worlds)
    dev = pre_hands.device
    tb = _EnvTables.get(dev)
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )
    v6_rid = getattr(_unwrap_mod(v6_play), "ihbn_rules_id", None)
    v5_rid = getattr(_unwrap_mod(v5_pass), "ihbn_rules_id", rules_id)

    world_hands = deal_stratified_pass_worlds(pre_hands, W, generator=generator)  # [P*W, 4, 52]
    world_dir = pass_dir.repeat_interleave(W)
    world_scores = match_scores.repeat_interleave(W, dim=0)

    # Opponent passes for seats 1..3
    opp_passes = choose_passes_net(
        v5_pass, world_hands, world_dir, world_scores, target_score, v5_rid,
        explore_eps=0.0, amp_dtype=amp_dtype, seats=(1, 2, 3),
    )
    w_mod = (torch.arange(W, device=dev) % 5).repeat(P)  # [P*W]
    is_gen8 = w_mod == 3
    is_human = w_mod == 4
    if is_gen8.any():
        idx_g = is_gen8.nonzero(as_tuple=True)[0]
        gp = heuristic_pass_gpu(world_hands[idx_g], world_dir[idx_g])
        opp_passes[idx_g, 1:] = gp[:, 1:]
    if is_human.any():
        idx_h = is_human.nonzero(as_tuple=True)[0]
        hp = human_meta_pass_gpu(world_hands[idx_h])
        opp_passes[idx_h, 1:] = hp[:, 1:]

    PK = P * W * K
    exp_hands = world_hands.repeat_interleave(K, dim=0)
    exp_dir = world_dir.repeat_interleave(K, dim=0)
    exp_scores = world_scores.repeat_interleave(K, dim=0)
    exp_passes = opp_passes.repeat_interleave(K, dim=0)

    cand_flat = cand_tri.repeat_interleave(W, dim=0).reshape(PK)
    hc13_exp = hc13.repeat_interleave(W * K, dim=0)
    exp_passes[:, 0, :] = hc13_exp.gather(1, tb.triples[cand_flat])

    state = apply_passes_gpu(
        exp_hands, exp_dir, exp_passes, exp_scores,
        rules_id=rules_id, target_score=target_score,
    )
    is_gen8_pk = is_gen8.repeat_interleave(K)
    is_human_pk = is_human.repeat_interleave(K)
    tac_dtype = amp_dtype if amp_dtype is not None else torch.float32

    for step in range(52):
        legal = legal_mask_gpu(state)
        if step == 0 or step >= 48:
            act = legal.long().argmax(dim=1)
        else:
            d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal, tactical_dtype=tac_dtype)
            s_nat = sparse_for_rules_id(s106, v6_rid, rules_id)
            with ac_ctx:
                pol, _ = v6_play(d208, s_nat, tac24, policy_only=True)
            act = pol.float().masked_fill(~legal, _LOG_ZERO).argmax(dim=1)
            opp_turn = state.current_actor != 0
            if is_gen8_pk.any():
                act_g = heuristic_play_gpu(state, legal, human_meta=False)
                act = torch.where(is_gen8_pk & opp_turn, act_g, act)
            if is_human_pk.any():
                act_h = heuristic_play_gpu(state, legal, human_meta=True)
                act = torch.where(is_human_pk & opp_turn, act_h, act)
        step_gpu(state, act, core=step_core)

    u_end = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
    )
    return u_end[:, 0].view(P, W, K)


# ---------------------------------------------------------------------------
# Recipe 1: Isolated PassNet v9 Trainer
# ---------------------------------------------------------------------------

def run_v9_pass(
    cfg: V9Config,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
    background_commits: bool = False,
) -> dict:
    assert cfg.pass_worlds % 3 == 0, "pass_worlds must be a multiple of 3 for Q♠ stratification"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and cfg.bf16) else None
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    wdir = Path(cfg.warm_start_dir)
    v6_raw = (wdir / "play.ihbn").read_bytes()
    v5_raw = (wdir / "pass.ihbn").read_bytes()
    v6_play = frozen_ihbn(v6_raw, device)
    v5_pass = frozen_ihbn(v5_raw, device)

    pass_net = PassNetGPU().to(device)
    pass_net.load_from_ihbn(v5_raw)
    pass_rid = ihbn_mod.read_ihbn(v5_raw)["rules_id"]
    initialize_rules_row(pass_net.bag.weight, 52, pass_rid, cfg.rules_id)
    pass_net.qat = cfg.qat

    util_table = GPUUtilityTable().to(device)
    tb = _EnvTables.get(device)

    v6_exec: nn.Module = v6_play
    step_core = _step_core
    if cfg.compile_models and device.type == "cuda":
        step_core = torch.compile(_step_core, fullgraph=True, dynamic=False)
        v6_exec = torch.compile(v6_play)

    opt = _make_adamw(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=1e-4, device=device)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.iters), eta_min=cfg.lr_pass * 0.1)

    # Fixed held-out validation deals (disjoint seed!)
    val_gen = torch.Generator(device=device).manual_seed(cfg.seed + 777001)
    val_dir = torch.randint(0, 3, (cfg.pass_val_deals,), device=device, dtype=torch.long, generator=val_gen)
    val_hands, val_dir, val_scores = deal_hands_gpu(
        cfg.pass_val_deals, device, rules_id=cfg.rules_id, target_score=cfg.target_score,
        pass_dir=val_dir, generator=val_gen,
    )
    val_h52, val_g54, val_hc13 = encode_pass_obs_gpu(
        val_hands, 0, val_dir, val_scores, target_score=cfg.target_score, rules_id=cfg.rules_id
    )
    val_g54_v5 = val_g54.clone()
    if pass_rid == 2 and cfg.rules_id == 3:
        val_g54_v5[:, 50] = 52 + obs_mod.GLOBAL_OFFSETS[50] + 2
    with torch.no_grad():
        val_v5_logits = v5_pass(val_h52, val_g54_v5, val_hc13, val_dir).float()
        val_v5_top5 = torch.topk(val_v5_logits, k=5, dim=1).indices  # [V, 5]

    @torch.no_grad()
    def eval_pass_heldout() -> dict[str, float]:
        pass_net.eval()
        raw = pass_net.export_ihbn(cfg.rules_id)
        cand_frozen = frozen_ihbn(raw, device)
        cand_logits = cand_frozen(val_h52, val_g54, val_hc13, val_dir).float()
        cand_top5 = torch.topk(cand_logits, k=5, dim=1).indices  # [V, 5]
        # Union pool: v5 top-5 + cand top-5 = 10 slots per deal (dedup not needed; indexing handles cleanly)
        union_10 = torch.cat([val_v5_top5, cand_top5], dim=1)  # [V, 10]
        # Chunk across validation deals to stay light on VRAM
        chunk = 16
        u_chunks = []
        for s0 in range(0, cfg.pass_val_deals, chunk):
            s1 = min(cfg.pass_val_deals, s0 + chunk)
            eg = torch.Generator(device=device).manual_seed(cfg.seed + 888000 + s0)
            u_w = eval_pass_pool_gpu(
                val_hands[s0:s1], val_dir[s0:s1], val_scores[s0:s1], val_hc13[s0:s1],
                union_10[s0:s1], v6_exec, v5_pass, util_table,
                n_worlds=cfg.pass_worlds, target_score=cfg.target_score, rules_id=cfg.rules_id,
                amp_dtype=amp_dtype, step_core=_step_core, generator=eg,
            )  # [c, W, 10]
            u_chunks.append(u_w.mean(dim=1))  # [c, 10]
        u_all = torch.cat(u_chunks, dim=0)  # [V, 10]
        u_v5_top1 = u_all[:, 0]
        u_cand_top1 = u_all[:, 5]
        u_v5_top5_max = u_all[:, :5].amax(dim=1)
        u_cand_top5_max = u_all[:, 5:10].amax(dim=1)
        # Also measure gap preservation vs v5
        cand_gap10 = (cand_logits.amax(dim=1) - torch.topk(cand_logits, 10, dim=1).values[:, -1]).mean()
        v5_gap10 = (val_v5_logits.amax(dim=1) - torch.topk(val_v5_logits, 10, dim=1).values[:, -1]).mean()
        overlap5 = (val_v5_top5[:, :, None] == cand_top5[:, None, :]).any(dim=2).float().mean()
        d1 = u_cand_top1 - u_v5_top1
        d5 = u_cand_top5_max - u_v5_top5_max
        n_v = float(cfg.pass_val_deals)
        pass_net.train()
        return {
            "val_top1_du": float(d1.mean().item()),
            "val_top1_se": float(d1.std().item() / math.sqrt(n_v)),
            "val_top5_max_du": float(d5.mean().item()),
            "val_top5_max_se": float(d5.std().item() / math.sqrt(n_v)),
            "val_v5_top5_u": float(u_v5_top5_max.mean().item()),
            "val_cand_top5_u": float(u_cand_top5_max.mean().item()),
            "val_gap10": float(cand_gap10.item()),
            "val_v5_gap10": float(v5_gap10.item()),
            "val_top5_overlap": float(overlap5.item()),
        }

    t0 = time.time()
    best_score = -1e9
    best_iter = -1
    promoted_path = out_dir / "pass_best.ihbn"
    worker = ThreadPoolExecutor(max_workers=1) if (commit_fn and background_commits) else None
    pending = None

    def _commit(tag: str):
        if commit_fn is not None:
            commit_fn()

    stop_flag = {"stop": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__("stop", True))
    except ValueError:
        pass

    print(
        f"[v9-pass] device={device} P={cfg.pass_deals} K={cfg.pass_candidates} W={cfg.pass_worlds} "
        f"lr={cfg.lr_pass} kl_v5={cfg.pass_kl_v5_coef} qat={cfg.qat} iters={cfg.iters}",
        flush=True,
    )

    last_it = 0
    for it in range(1, cfg.iters + 1):
        elapsed_min = (time.time() - t0) / 60.0
        if cfg.max_wall_minutes > 0 and elapsed_min >= cfg.max_wall_minutes:
            break
        if stop_flag["stop"]:
            break

        target = cfg.target_score
        if cfg.mixed_targets:
            target = int(np.random.default_rng([cfg.seed, it]).choice([75, 100, 150], p=[0.80, 0.15, 0.05]))

        t_it = time.time()
        P = cfg.pass_deals
        pdir = torch.randint(0, 3, (P,), device=device, dtype=torch.long)
        pre_hands, pdir, mscores = deal_hands_gpu(P, device, rules_id=cfg.rules_id, target_score=target, pass_dir=pdir)
        h52, g54, hc13 = encode_pass_obs_gpu(pre_hands, 0, pdir, mscores, target_score=target, rules_id=cfg.rules_id)
        g54_v5 = g54.clone()
        if pass_rid == 2 and cfg.rules_id == 3:
            g54_v5[:, 50] = 52 + obs_mod.GLOBAL_OFFSETS[50] + 2

        with torch.no_grad():
            v5_all = v5_pass(h52, g54_v5, hc13, pdir).float()  # [P, 286]
            cand_all_ng = pass_net(h52, g54, hc13, pdir).float()  # [P, 286]
            heur_p = heuristic_pass_gpu(pre_hands, pdir)[:, 0, :]
            hum_p = human_meta_pass_gpu(pre_hands)[:, 0, :]
            heur_idx = _cards_to_triple_idx(hc13, heur_p, tb)
            hum_idx = _cards_to_triple_idx(hc13, hum_p, tb)
            cand_tri = _select_dedup_candidates(v5_all, cand_all_ng, heur_idx, hum_idx, cfg.pass_candidates)

            world_u = eval_pass_pool_gpu(
                pre_hands, pdir, mscores, hc13, cand_tri,
                v6_exec, v5_pass, util_table,
                n_worlds=cfg.pass_worlds, target_score=target, rules_id=cfg.rules_id,
                amp_dtype=amp_dtype, step_core=step_core,
            )  # [P, W, K]

        # Compute reliability-weighted pairwise + listwise + 286-way v5 KL loss
        opt.zero_grad(set_to_none=True)
        all_logits = pass_net(h52, g54, hc13, pdir).float()  # [P, 286]
        cand_logits = all_logits.gather(1, cand_tri)  # [P, K]

        centered = world_u - world_u.mean(dim=2, keepdim=True)
        effect = centered.mean(dim=1)  # [P, K]

        # Pairwise paired differences across W common worlds: [P, W, K, K]
        W = float(cfg.pass_worlds)
        d_w = world_u[:, :, :, None] - world_u[:, :, None, :]
        mu_ij = d_w.mean(dim=1)  # [P, K, K]
        se_ij = d_w.std(dim=1, unbiased=True) / math.sqrt(max(1.0, W))
        z_ij = mu_ij / se_ij.clamp_min(1e-4)

        # Emphasize top-5 and top-10 boundary crossings!
        ranks = effect.argsort(dim=1, descending=True).argsort(dim=1)  # [P, K], 0 = best
        in_top5 = ranks < 5
        in_top10 = ranks < 10
        boundary_w = 1.0 + (in_top5[:, :, None] ^ in_top5[:, None, :]).float() * 1.5 \
                     + (in_top10[:, :, None] ^ in_top10[:, None, :]).float() * 0.75

        pos_mask = (mu_ij > 0.0).float()
        rel_w = torch.sigmoid((z_ij - 1.0) * 1.5) * (mu_ij / 0.025).clamp(0.0, 2.5) * boundary_w * pos_mask
        logit_diff = cand_logits[:, :, None] - cand_logits[:, None, :]
        rank_loss = (rel_w * F.softplus(-logit_diff)).sum() / rel_w.sum().clamp_min(1.0)

        list_loss = F.kl_div(
            cand_logits.log_softmax(dim=1),
            (effect / cfg.pass_temp).softmax(dim=1),
            reduction="batchmean",
        )
        kl_v5 = F.kl_div(
            all_logits.log_softmax(dim=1),
            v5_all.softmax(dim=1),
            reduction="batchmean",
        )
        loss = rank_loss + cfg.pass_list_coef * list_loss + cfg.pass_kl_v5_coef * kl_v5
        loss.backward()
        nn.utils.clip_grad_norm_(pass_net.parameters(), 1.0)
        opt.step()
        sched.step()
        last_it = it

        rec = {
            "iter": it,
            "wall_sec": round(time.time() - t0, 2),
            "dt": round(time.time() - t_it, 3),
            "target": target,
            "lr": round(opt.param_groups[0]["lr"], 7),
            "loss": round(float(loss.item()), 5),
            "rank_loss": round(float(rank_loss.item()), 5),
            "list_loss": round(float(list_loss.item()), 5),
            "kl_v5": round(float(kl_v5.item()), 5),
            "raw_u_range": round(float((effect.amax(1) - effect.amin(1)).mean().item()), 5),
        }

        if it == 1 or it % cfg.eval_every == 0 or it == cfg.iters:
            val = eval_pass_heldout()
            rec.update({k: round(v, 5) for k, v in val.items()})
            # Combined promotion score: prioritize top-5 hybrid max EV (what Rust consumes!) + top-1 EV
            score = 0.7 * val["val_top5_max_du"] + 0.3 * val["val_top1_du"]
            if val["val_top5_max_du"] > 0 and score > best_score:
                best_score = score
                best_iter = it
                raw = pass_net.export_ihbn(cfg.rules_id)
                ihbn_mod.read_ihbn(raw)
                _atomic_write_bytes(promoted_path, raw)
                rec["promoted"] = True
            print(
                f"[v9-pass iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s "
                f"loss={rec['loss']:.4f} (rank={rec['rank_loss']:.4f} list={rec['list_loss']:.4f} kl={rec['kl_v5']:.4f}) | "
                f"val top5_dU={val['val_top5_max_du']:+.5f}±{val['val_top5_max_se']:.5f} "
                f"top1_dU={val['val_top1_du']:+.5f}±{val['val_top1_se']:.5f} "
                f"gap10={val['val_gap10']:.3f}/{val['val_v5_gap10']:.3f} ov5={val['val_top5_overlap']:.3f}"
                + (" [BEST]" if rec.get("promoted") else ""),
                flush=True,
            )
        elif it % 10 == 0:
            print(
                f"[v9-pass iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s "
                f"loss={rec['loss']:.4f} rank={rec['rank_loss']:.4f} kl={rec['kl_v5']:.4f} uRng={rec['raw_u_range']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if it % cfg.ckpt_every == 0 or it == 1:
            if pending is not None:
                pending.result()
                pending = None
            raw = pass_net.export_ihbn(cfg.rules_id)
            ihbn_mod.read_ihbn(raw)
            _atomic_write_bytes(out_dir / "pass_latest.ihbn", raw)
            if worker is not None:
                pending = worker.submit(copy_context().run, _commit, f"iter_{it}")
            else:
                _commit(f"iter_{it}")

    if pending is not None:
        pending.result()
    if worker is not None:
        worker.shutdown(wait=True)
    raw = pass_net.export_ihbn(cfg.rules_id)
    ihbn_mod.read_ihbn(raw)
    _atomic_write_bytes(out_dir / "pass_latest.ihbn", raw)
    summary = {
        "recipe": "v9-pass",
        "config": asdict(cfg),
        "last_iter": last_it,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_iter": best_iter,
        "best_score": round(best_score, 6) if best_iter > 0 else None,
        "has_best": promoted_path.is_file(),
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    _commit("final")
    return summary


# ---------------------------------------------------------------------------
# Recipe 2: Isolated Frozen-Trunk PlayNet Value Head v9
# ---------------------------------------------------------------------------

def _collect_value_rollout(
    v6_play: nn.Module,
    v5_pass: nn.Module,
    util_table: GPUUtilityTable,
    B: int,
    target_score: int,
    rules_id: int,
    partial_pass_frac: float,
    device: torch.device,
    amp_dtype=None,
    step_core=_step_core,
) -> dict[str, torch.Tensor]:
    """Collect `B` fresh hands with Rust-matched rollout cohorts:
      - 40% frozen v6 self-play (20% with light temp=0.35 for counterfactual siblings)
      - 30% v6 + Gen8 heuristic mixed seats (`(deal + seat) & 1`)
      - 30% v6 vs PlayOK human-meta passes + human-meta play (moon shooters!)
    With partial pass-knowledge masking (`out_known=False, in_known=False`) on
    `partial_pass_frac` of non-Hold games at every ply (keeping Hold hands
    `pass_dir == 3` at `out_known=True, in_known=True`) to match Rust
    `rollout_observation`.
    """
    tb = _EnvTables.get(device)
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )
    v6_rid = getattr(_unwrap_mod(v6_play), "ihbn_rules_id", None)
    v5_rid = getattr(_unwrap_mod(v5_pass), "ihbn_rules_id", rules_id)

    pre_hands, pdir, mscores = deal_hands_gpu(B, device, rules_id=rules_id, target_score=target_score)
    passes = choose_passes_net(
        v5_pass, pre_hands, pdir, mscores, target_score, v5_rid, explore_eps=0.05, amp_dtype=amp_dtype
    )

    n_self = int(B * 0.40)
    n_mix = int(B * 0.30)
    mix_sl = slice(n_self, n_self + n_mix)
    hum_sl = slice(n_self + n_mix, B)

    # Gen8 passes on mix cohort opponents (seats 1..3), human-meta passes on human cohort
    if n_mix > 0:
        gp = heuristic_pass_gpu(pre_hands[mix_sl], pdir[mix_sl])
        passes[mix_sl, 1:] = gp[:, 1:]
    if B - (n_self + n_mix) > 0:
        hp = human_meta_pass_gpu(pre_hands[hum_sl])
        passes[hum_sl, 1:] = hp[:, 1:]

    state = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)
    b_idx = tb.get_b_idx(B)
    # 20% of self-play games use temp=0.35 exploration for sibling branches
    n_expl = n_self // 2
    tac_dtype = amp_dtype if amp_dtype is not None else torch.float32
    hold_idx = (pdir == 3).nonzero(as_tuple=True)[0]
    nh_idx = (pdir != 3).nonzero(as_tuple=True)[0]
    n_nh = int(nh_idx.numel())
    frac = max(0.0, min(1.0, float(partial_pass_frac)))

    buf_dense = torch.empty((52, B, 208), device=device, dtype=torch.uint8)
    buf_sparse = torch.empty((52, B, 106), device=device, dtype=torch.int16)
    buf_actor = torch.empty((52, B), device=device, dtype=torch.long)
    buf_ctx_h = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
    buf_ctx_th = torch.empty((52, B), device=device, dtype=torch.uint8)
    buf_ctx_cw = torch.empty((52, B, 4), device=device, dtype=torch.bool)
    buf_ctx_qc = torch.empty((52, B), device=device, dtype=torch.int8)
    buf_ctx_qb = torch.empty((52, B), device=device, dtype=torch.bool)
    buf_scores_rel = torch.empty((52, B, 4), device=device, dtype=torch.int16)

    mix_view = state.batch_view(mix_sl) if n_mix > 0 else None
    hum_view = state.batch_view(hum_sl) if (B - (n_self + n_mix)) > 0 else None

    for step in range(52):
        actor = state.current_actor
        legal = legal_mask_gpu(state)
        if n_nh > 0 and frac > 0.0:
            exact_f = n_nh * frac
            n_mask = int(exact_f)
            rem = exact_f - n_mask
            if rem > 0.0 and torch.rand((), device=device).item() < rem:
                n_mask += 1
        else:
            n_mask = 0

        if n_mask == 0:
            d208, s106, tac24, _ = encode_play_obs_gpu(
                state, legal_mask=legal,
                out_known=True, in_known=True,
                tactical_dtype=tac_dtype,
            )
        elif n_mask == B:
            d208, s106, tac24, _ = encode_play_obs_gpu(
                state, legal_mask=legal,
                out_known=False, in_known=False,
                tactical_dtype=tac_dtype,
            )
        else:
            perm_nh = nh_idx[torch.randperm(n_nh, device=device)]
            idx_mask = perm_nh[:n_mask]
            idx_keep = torch.cat([perm_nh[n_mask:], hold_idx])
            d_m, s_m, t_m, _ = encode_play_obs_gpu(
                state.batch_view(idx_mask), legal_mask=legal[idx_mask],
                out_known=False, in_known=False,
                tactical_dtype=tac_dtype,
            )
            d_k, s_k, t_k, _ = encode_play_obs_gpu(
                state.batch_view(idx_keep), legal_mask=legal[idx_keep],
                out_known=True, in_known=True,
                tactical_dtype=tac_dtype,
            )
            d208 = torch.empty((B, 208), device=device, dtype=d_k.dtype)
            s106 = torch.empty((B, 106), device=device, dtype=s_k.dtype)
            tac24 = torch.empty((B, 52, 24), device=device, dtype=t_k.dtype)
            d208[idx_mask] = d_m
            d208[idx_keep] = d_k
            s106[idx_mask] = s_m
            s106[idx_keep] = s_k
            tac24[idx_mask] = t_m
            tac24[idx_keep] = t_k
        octx = outcome_context_gpu(state)
        abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
        scores_rel = state.match_scores.gather(1, abs_of_rel)

        if step == 0 or step >= 48:
            act = legal.long().argmax(dim=1)
        else:
            s_nat = sparse_for_rules_id(s106, v6_rid, rules_id)
            with ac_ctx:
                pol, _ = v6_play(d208, s_nat, tac24, policy_only=True)
            pol_f = pol.float().masked_fill(~legal, _LOG_ZERO)
            act = pol_f.argmax(dim=1)
            if n_expl > 0:
                u = torch.rand((n_expl, 52), device=device).clamp_(1e-6, 1.0 - 1e-6)
                g = -torch.log(-torch.log(u))
                act[:n_expl] = (pol_f[:n_expl] / 0.35 + g).masked_fill(~legal[:n_expl], _LOG_ZERO).argmax(dim=1)
            if mix_view is not None:
                mix_view.step_idx = step
                act_g = heuristic_play_gpu(mix_view, legal[mix_sl], human_meta=False)
                # Rust seat mix: alternate neural & Gen8 by (deal + seat) & 1 for non-seat-0
                use_g = (mix_view.current_actor != 0) & (((b_idx[mix_sl] + mix_view.current_actor) & 1) == 1)
                act[mix_sl] = torch.where(use_g, act_g, act[mix_sl])
            if hum_view is not None:
                hum_view.step_idx = step
                act_h = heuristic_play_gpu(hum_view, legal[hum_sl], human_meta=True)
                act[hum_sl] = torch.where(hum_view.current_actor != 0, act_h, act[hum_sl])

        buf_dense[step] = d208.to(torch.uint8)
        buf_sparse[step] = s106.to(torch.int16)
        buf_actor[step] = actor
        buf_ctx_h[step] = octx["h"].to(torch.uint8)
        buf_ctx_th[step] = octx["table_hearts"].to(torch.uint8)
        buf_ctx_cw[step] = octx["candidate_w"]
        buf_ctx_qc[step] = octx["queen_completed"].to(torch.int8)
        buf_ctx_qb[step] = octx["queen_bundled"]
        buf_scores_rel[step] = scores_rel.to(torch.int16)

        step_gpu(state, act, core=step_core)

    u_end = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
    )  # [B, 4]
    abs_all = (buf_actor.unsqueeze(2) + tb.arange4.view(1, 1, 4)) & 3  # [52, B, 4]
    u_rel = u_end.unsqueeze(0).expand(52, B, 4).gather(2, abs_all)
    hearts_rel = state.hearts_taken.to(torch.uint8).unsqueeze(0).expand(52, B, 4).gather(2, abs_all)
    queen_rel = (state.queen_captor.clamp(0, 3).unsqueeze(0) - buf_actor) & 3
    moon_rate = (state.hand_points == 26).any(dim=1).float().mean().item()

    return {
        "dense": buf_dense,
        "sparse": buf_sparse,
        "ctx_h": buf_ctx_h,
        "ctx_th": buf_ctx_th,
        "ctx_cw": buf_ctx_cw,
        "ctx_qc": buf_ctx_qc,
        "ctx_qb": buf_ctx_qb,
        "scores_rel": buf_scores_rel,
        "u_rel": u_rel,
        "hearts_rel": hearts_rel,
        "queen_rel": queen_rel,
        "moon_rate": moon_rate,
    }


def run_v9_play_value(
    cfg: V9Config,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
    background_commits: bool = False,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and cfg.bf16) else None
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    wdir = Path(cfg.warm_start_dir)
    v6_raw = (wdir / "play.ihbn").read_bytes()
    v5_raw = (wdir / "pass.ihbn").read_bytes()
    v6_play = frozen_ihbn(v6_raw, device)
    v5_pass = frozen_ihbn(v5_raw, device)

    # Load v6 into PlayNetGPU and FREEZE EVERYTHING EXCEPT `play_net.value`!
    play_net = PlayNetGPU(arch="v3", with_aux=False).to(device)
    play_net.load_from_ihbn(v6_raw)
    v6_rid = ihbn_mod.read_ihbn(v6_raw)["rules_id"]
    initialize_rules_row(play_net.bag.weight, obs_mod.GLOBAL_BASE, v6_rid, cfg.rules_id)
    play_net.qat = cfg.qat
    for name, p in play_net.named_parameters():
        p.requires_grad_(name.startswith("value."))

    util_table = GPUUtilityTable().to(device)
    value_loss_fn = ValueLossGPU().to(device)

    v6_exec: nn.Module = v6_play
    step_core = _step_core
    if cfg.compile_models and device.type == "cuda":
        step_core = torch.compile(_step_core, fullgraph=True, dynamic=False)
        v6_exec = torch.compile(v6_play)

    opt = _make_adamw(play_net.value.parameters(), lr=cfg.lr_value, weight_decay=1e-4, device=device)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.iters), eta_min=cfg.lr_value * 0.05)

    # Prebuild fixed held-out validation positions (frozen v6 greedy + mixed/human empty-table leaves!)
    val_seed = cfg.seed + 290003
    v6_anchor = {"play": v6_play, "pass": v5_pass}
    val_pos_v6 = fixed_value_positions(v6_anchor, util_table, cfg.value_val_games, cfg.target_score, device, val_seed)
    base_v6_brier = fixed_value_brier(v6_play, val_pos_v6, util_table, cfg.target_score, val_seed + 1)

    # Also build fixed mixed/human trick 8-10 eligible leaf validation cohort!
    with torch.no_grad():
        torch.manual_seed(val_seed + 101)
        val_ro = _collect_value_rollout(
            v6_play, v5_pass, util_table, B=min(1024, cfg.value_val_games),
            target_score=cfg.target_score, rules_id=cfg.rules_id,
            partial_pass_frac=cfg.value_partial_pass_frac, device=device, amp_dtype=amp_dtype,
        )
        # Extract empty-table eligible leaves: plies 32, 36, 40 (tricks 8, 9, 10)
        leaf_plies = (32, 36, 40)
        val_leaf_d = torch.cat([val_ro["dense"][p] for p in leaf_plies], dim=0).float()
        val_leaf_s = torch.cat([val_ro["sparse"][p] for p in leaf_plies], dim=0).long()
        val_leaf_h = torch.cat([val_ro["ctx_h"][p] for p in leaf_plies], dim=0)
        val_leaf_qc = torch.cat([val_ro["ctx_qc"][p] for p in leaf_plies], dim=0)
        val_leaf_ms = torch.cat([val_ro["scores_rel"][p] for p in leaf_plies], dim=0)
        val_leaf_u = torch.cat([val_ro["u_rel"][p] for p in leaf_plies], dim=0)
        del val_ro

        # Baseline v6 leaf MSE (all 4 seats, exact Rao-Blackwellized U01)
        v6_leaf_s = sparse_for_rules_id(val_leaf_s, v6_rid, cfg.rules_id)
        v6_leaf_logits = v6_play.value_gpu(val_leaf_d, v6_leaf_s)
        g_leaf = torch.Generator(device=device).manual_seed(val_seed + 202)
        v6_leaf_u = expected_u01_empty_table_gpu(
            v6_leaf_logits, val_leaf_h, val_leaf_qc, val_leaf_ms, util_table,
            target_score=cfg.target_score, rules_id=cfg.rules_id, n_draws=16, generator=g_leaf,
        )
        base_leaf_mse = float(F.mse_loss(v6_leaf_u, val_leaf_u).item())
        base_leaf_focal_mse = float(F.mse_loss(v6_leaf_u[:, 0], val_leaf_u[:, 0]).item())

    # Verify policy identity against shipped v6
    @torch.no_grad()
    def eval_value_heldout() -> tuple[dict[str, float], bytes]:
        raw = play_net.export_ihbn(cfg.rules_id)
        ihbn_mod.read_ihbn(raw)
        cand = frozen_ihbn(raw, device)
        v6_b = fixed_value_brier(cand, val_pos_v6, util_table, cfg.target_score, val_seed + 1)
        cand_leaf_logits = cand.value_gpu(val_leaf_d, val_leaf_s)
        g_l = torch.Generator(device=device).manual_seed(val_seed + 202)
        cand_leaf_u = expected_u01_empty_table_gpu(
            cand_leaf_logits, val_leaf_h, val_leaf_qc, val_leaf_ms, util_table,
            target_score=cfg.target_score, rules_id=cfg.rules_id, n_draws=16, generator=g_l,
        )
        leaf_mse = float(F.mse_loss(cand_leaf_u, val_leaf_u).item())
        leaf_focal = float(F.mse_loss(cand_leaf_u[:, 0], val_leaf_u[:, 0]).item())
        # Check exact policy identity on first validation slice
        d0, s0, t0, *_ = val_pos_v6[0]
        p_cand, _ = cand(d0, s0, t0, policy_only=True)
        p_v6, _ = v6_play(d0, sparse_for_rules_id(s0, v6_rid, cfg.rules_id), t0, policy_only=True)
        pol_max_diff = float((p_cand - p_v6).abs().max().item())
        return {
            "val_v6_brier": v6_b,
            "val_v6_delta": v6_b - base_v6_brier,
            "val_leaf_mse": leaf_mse,
            "val_leaf_delta": leaf_mse - base_leaf_mse,
            "val_leaf_focal_mse": leaf_focal,
            "val_leaf_focal_delta": leaf_focal - base_leaf_focal_mse,
            "policy_max_diff": pol_max_diff,
        }, raw

    t0 = time.time()
    best_combined = base_leaf_mse + 0.5 * base_v6_brier
    best_iter = -1
    promoted_path = out_dir / "play_best.ihbn"
    worker = ThreadPoolExecutor(max_workers=1) if (commit_fn and background_commits) else None
    pending = None

    def _commit(tag: str):
        if commit_fn is not None:
            commit_fn()

    stop_flag = {"stop": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__("stop", True))
    except ValueError:
        pass

    print(
        f"[v9-play-value] device={device} B={cfg.value_batch_games} mb={cfg.value_minibatch_size} "
        f"lr={cfg.lr_value} base_v6_brier={base_v6_brier:.5f} base_leaf_mse={base_leaf_mse:.5f}",
        flush=True,
    )

    last_it = 0
    leaf_ply_mask_52 = torch.zeros(52, device=device, dtype=torch.bool)
    for lp in (32, 36, 40):
        leaf_ply_mask_52[lp] = True
    empty_u01_plies = (28, 32, 36, 40)

    for it in range(1, cfg.iters + 1):
        elapsed_min = (time.time() - t0) / 60.0
        if cfg.max_wall_minutes > 0 and elapsed_min >= cfg.max_wall_minutes:
            break
        if stop_flag["stop"]:
            break

        target = cfg.target_score
        if cfg.mixed_targets:
            target = int(np.random.default_rng([cfg.seed, it]).choice([75, 100, 150], p=[0.80, 0.15, 0.05]))

        t_it = time.time()
        with torch.no_grad():
            ro = _collect_value_rollout(
                v6_exec, v5_pass, util_table, B=cfg.value_batch_games,
                target_score=target, rules_id=cfg.rules_id,
                partial_pass_frac=cfg.value_partial_pass_frac,
                device=device, amp_dtype=amp_dtype, step_core=step_core,
            )

        B = cfg.value_batch_games
        N = 52 * B
        # Precompute frozen trunk embeddings z [52*B, 128] ONCE (huge speedup — trunk is frozen!)
        dense_flat = ro["dense"].reshape(N, 208)
        sparse_flat = ro["sparse"].reshape(N, 106)
        ctx_h_flat = ro["ctx_h"].reshape(N, 4)
        ctx_th_flat = ro["ctx_th"].reshape(N)
        ctx_cw_flat = ro["ctx_cw"].reshape(N, 4)
        ctx_qc_flat = ro["ctx_qc"].reshape(N)
        ctx_qb_flat = ro["ctx_qb"].reshape(N)
        hearts_flat = ro["hearts_rel"].reshape(N, 4)
        queen_flat = ro["queen_rel"].reshape(N)
        scores_flat = ro["scores_rel"].reshape(N, 4)
        u_flat = ro["u_rel"].reshape(N, 4)

        # Sample weights: 3x on Rust leaf plies (32/36/40), 2x on high-score/close boards
        ply_w = torch.where(leaf_ply_mask_52, cfg.value_leaf_weight, 1.0)[:, None].expand(52, B).reshape(N)
        s_sorted = scores_flat.float().sort(dim=1).values
        high_or_close = (s_sorted[:, -1] >= target - 30) | ((s_sorted[:, 1] - s_sorted[:, 0]) <= 12)
        w_all = ply_w * torch.where(high_or_close, cfg.value_high_score_weight, 1.0)

        with torch.no_grad():
            z_all = torch.empty((N, play_net.h2_dim), device=device, dtype=torch.float32)
            mb_enc = 32768
            for s0 in range(0, N, mb_enc):
                s1 = min(N, s0 + mb_enc)
                z_all[s0:s1] = play_net.trunk_gpu(dense_flat[s0:s1].float(), sparse_flat[s0:s1].long())

        # Precompute indices of empty-table leaf plies (28, 32, 36, 40) for exact U01 MSE!
        leaf_indices = torch.cat([torch.arange(p * B, (p + 1) * B, device=device) for p in empty_u01_plies])

        perm = torch.randperm(N, device=device)
        mb = min(cfg.value_minibatch_size, N)
        acc_nll = acc_brier = acc_u01 = 0.0
        n_steps = 0

        for s0 in range(0, N, mb):
            idx = perm[s0 : s0 + mb]
            opt.zero_grad(set_to_none=True)
            val_logits = play_net._lin(z_all[idx], play_net.value)
            nll, ev_brier = value_loss_fn(
                val_logits,
                h=ctx_h_flat[idx].float(),
                table_hearts=ctx_th_flat[idx].float(),
                candidate_w=ctx_cw_flat[idx],
                queen_completed=ctx_qc_flat[idx].long(),
                queen_bundled=ctx_qb_flat[idx],
                target_hearts=hearts_flat[idx].float(),
                target_queen=queen_flat[idx],
                return_event_brier=True,
            )
            w = w_all[idx]
            w_sum = w.sum().clamp_min(1.0)
            loss_nll = (w * nll).sum() / w_sum
            loss_ev = (w * ev_brier).sum() / w_sum

            # Exact differentiable 4-seat U01 MSE on 1024 sampled empty-table leaves per step
            l_pick = leaf_indices[torch.randint(len(leaf_indices), (min(1024, len(leaf_indices)),), device=device)]
            l_logits = play_net._lin(z_all[l_pick], play_net.value)
            u_pred = expected_u01_empty_table_gpu(
                l_logits, ctx_h_flat[l_pick], ctx_qc_flat[l_pick], scores_flat[l_pick],
                util_table, target_score=target, rules_id=cfg.rules_id, n_draws=cfg.value_u01_draws,
            )
            loss_u01 = F.mse_loss(u_pred, u_flat[l_pick])

            loss = loss_nll + cfg.value_event_coef * loss_ev + cfg.value_u01_coef * loss_u01
            loss.backward()
            nn.utils.clip_grad_norm_(play_net.value.parameters(), 1.0)
            opt.step()

            acc_nll += float(loss_nll.item())
            acc_brier += float(loss_ev.item())
            acc_u01 += float(loss_u01.item())
            n_steps += 1

        sched.step()
        last_it = it
        del ro, z_all

        rec = {
            "iter": it,
            "wall_sec": round(time.time() - t0, 2),
            "dt": round(time.time() - t_it, 3),
            "target": target,
            "lr": round(opt.param_groups[0]["lr"], 7),
            "nll": round(acc_nll / max(1, n_steps), 5),
            "ev_brier": round(acc_brier / max(1, n_steps), 5),
            "u01_mse": round(acc_u01 / max(1, n_steps), 5),
        }

        if it == 1 or it % cfg.eval_every == 0 or it == cfg.iters:
            val, raw = eval_value_heldout()
            rec.update({k: round(v, 6) for k, v in val.items()})
            comb = val["val_leaf_mse"] + 0.5 * val["val_v6_brier"]
            if comb < best_combined and val["policy_max_diff"] < 1e-5:
                best_combined = comb
                best_iter = it
                _atomic_write_bytes(promoted_path, raw)
                rec["promoted"] = True
            print(
                f"[v9-play-value iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s "
                f"nll={rec['nll']:.4f} u01={rec['u01_mse']:.5f} | "
                f"val v6B={val['val_v6_brier']:.5f} ({val['val_v6_delta']:+.5f}) "
                f"leafMSE={val['val_leaf_mse']:.5f} ({val['val_leaf_delta']:+.5f}) "
                f"focal={val['val_leaf_focal_mse']:.5f} polDiff={val['policy_max_diff']:.1e}"
                + (" [BEST]" if rec.get("promoted") else ""),
                flush=True,
            )
        elif it % 10 == 0:
            print(
                f"[v9-play-value iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s "
                f"nll={rec['nll']:.4f} evB={rec['ev_brier']:.4f} u01={rec['u01_mse']:.5f}",
                flush=True,
            )

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if it % cfg.ckpt_every == 0 or it == 1:
            if pending is not None:
                pending.result()
                pending = None
            raw = play_net.export_ihbn(cfg.rules_id)
            ihbn_mod.read_ihbn(raw)
            _atomic_write_bytes(out_dir / "play_latest.ihbn", raw)
            if worker is not None:
                pending = worker.submit(copy_context().run, _commit, f"iter_{it}")
            else:
                _commit(f"iter_{it}")

    if pending is not None:
        pending.result()
    if worker is not None:
        worker.shutdown(wait=True)
    raw = play_net.export_ihbn(cfg.rules_id)
    ihbn_mod.read_ihbn(raw)
    _atomic_write_bytes(out_dir / "play_latest.ihbn", raw)
    summary = {
        "recipe": "v9-play-value",
        "config": asdict(cfg),
        "last_iter": last_it,
        "elapsed_sec": round(time.time() - t0, 2),
        "base_v6_brier": round(base_v6_brier, 6),
        "base_leaf_mse": round(base_leaf_mse, 6),
        "best_iter": best_iter,
        "has_best": promoted_path.is_file(),
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    _commit("final")
    return summary


# ---------------------------------------------------------------------------
# Recipe 3: Isolated BeliefNet v9 Trainer (KL-Anchored to v7 + Early Q♠ Focus)
# ---------------------------------------------------------------------------

def _collect_belief_rollout(
    v6_play: nn.Module,
    v5_pass: nn.Module,
    B: int,
    target_score: int,
    rules_id: int,
    cohort: str,  # "mixed" | "bot" | "human"
    device: torch.device,
    amp_dtype=None,
    step_core=_step_core,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Collect belief training/validation rows across bot/mixed/human-meta cohorts."""
    tb = _EnvTables.get(device)
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )
    v6_rid = getattr(_unwrap_mod(v6_play), "ihbn_rules_id", None)
    v5_rid = getattr(_unwrap_mod(v5_pass), "ihbn_rules_id", rules_id)

    pre_hands, pdir, mscores = deal_hands_gpu(
        B, device, rules_id=rules_id, target_score=target_score, generator=generator
    )
    passes = choose_passes_net(
        v5_pass, pre_hands, pdir, mscores, target_score, v5_rid, explore_eps=0.0, amp_dtype=amp_dtype
    )

    if cohort == "human":
        hp = human_meta_pass_gpu(pre_hands)
        passes[:, 1:] = hp[:, 1:]
        n_bot, n_gen8 = 0, 0
    elif cohort == "bot":
        n_bot, n_gen8 = B, 0
    else:  # "mixed": 50% v6, 25% Gen8, 25% human-meta
        n_bot = B // 2
        n_gen8 = B // 4
        gp = heuristic_pass_gpu(pre_hands[n_bot : n_bot + n_gen8], pdir[n_bot : n_bot + n_gen8])
        passes[n_bot : n_bot + n_gen8, 1:] = gp[:, 1:]
        hp = human_meta_pass_gpu(pre_hands[n_bot + n_gen8 :])
        passes[n_bot + n_gen8 :, 1:] = hp[:, 1:]

    state = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)
    gen8_sl = slice(n_bot, n_bot + n_gen8)
    hum_sl = slice(n_bot + n_gen8, B)
    gen8_view = state.batch_view(gen8_sl) if n_gen8 > 0 else None
    hum_view = state.batch_view(hum_sl) if (B - (n_bot + n_gen8)) > 0 else None
    tac_dtype = amp_dtype if amp_dtype is not None else torch.float32

    buf_dense = torch.empty((52, B, 208), device=device, dtype=torch.uint8)
    buf_sparse = torch.empty((52, B, 106), device=device, dtype=torch.int16)
    buf_owner = torch.empty((52, B, 52), device=device, dtype=torch.int8)
    buf_dom = torch.empty((52, B, 52), device=device, dtype=torch.uint8)
    buf_seat0 = torch.empty((52, B), device=device, dtype=torch.bool)

    for step in range(52):
        legal, d208, s106, tac24, _, _, owner_lbl, dom_val = encode_rollout_step_gpu(
            state, tactical_dtype=tac_dtype, return_tactical_bits=False, unpack_tactical=(step > 0 and step < 48),
        )
        if step == 0 or step >= 48:
            act = legal.long().argmax(dim=1)
        else:
            s_nat = sparse_for_rules_id(s106, v6_rid, rules_id)
            with ac_ctx:
                pol, _ = v6_play(d208, s_nat, tac24, policy_only=True)
            act = pol.float().masked_fill(~legal, _LOG_ZERO).argmax(dim=1)
            if gen8_view is not None:
                gen8_view.step_idx = step
                act_g = heuristic_play_gpu(gen8_view, legal[gen8_sl], human_meta=False)
                act[gen8_sl] = torch.where(gen8_view.current_actor != 0, act_g, act[gen8_sl])
            if hum_view is not None:
                hum_view.step_idx = step
                act_h = heuristic_play_gpu(hum_view, legal[hum_sl], human_meta=True)
                act[hum_sl] = torch.where(hum_view.current_actor != 0, act_h, act[hum_sl])

        buf_dense[step] = d208.to(torch.uint8)
        buf_sparse[step] = s106.to(torch.int16)
        buf_owner[step] = owner_lbl
        buf_dom[step] = dom_val
        buf_seat0[step] = (state.current_actor == 0)
        step_gpu(state, act, core=step_core)

    return {
        "dense": buf_dense,
        "sparse": buf_sparse,
        "owner": buf_owner,
        "dom_mask": buf_dom,
        "is_seat0": buf_seat0,
    }


def _belief_kl_to_anchor(
    student_logits_156: torch.Tensor,
    anchor_logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
) -> torch.Tensor:
    """Constrained Sinkhorn marginal KL(P_v7 || P_student) over free cards."""
    s_log = _as_52_3(student_logits_156)
    a_log = _as_52_3(anchor_logits_156).detach()
    allowed = _allowed_from_dom(dom_mask).to(s_log.device)
    owner_d = owner.to(s_log.device).long()
    free, caps = _free_and_caps(owner_d, allowed, None, None)
    allowed_free = allowed & free[:, :, None]
    with torch.no_grad():
        p_anc, _ = sinkhorn_marginals(a_log, allowed_free, caps, num_iters=6, newton_steps=4)
    p_stu, _ = sinkhorn_marginals(s_log, allowed_free, caps, num_iters=6, newton_steps=4)
    kl_cell = torch.where(
        allowed_free & (p_anc > 1e-8),
        p_anc * (p_anc.clamp_min(1e-8).log() - p_stu.clamp_min(1e-8).log()),
        torch.zeros_like(p_anc),
    )
    return kl_cell.sum() / free.float().sum().clamp_min(1.0)


def run_v9_belief(
    cfg: V9Config,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
    background_commits: bool = False,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and cfg.bf16) else None
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    wdir = Path(cfg.warm_start_dir)
    v6_raw = (wdir / "play.ihbn").read_bytes()
    v5_raw = (wdir / "pass.ihbn").read_bytes()
    v7_bel_raw = (wdir / "belief.ihbn").read_bytes()

    v6_play = frozen_ihbn(v6_raw, device)
    v5_pass = frozen_ihbn(v5_raw, device)
    v7_bel = frozen_ihbn(v7_bel_raw, device)

    belief_net = BeliefNetGPU().to(device)
    belief_net.load_from_ihbn(v7_bel_raw)
    bel_rid = ihbn_mod.read_ihbn(v7_bel_raw)["rules_id"]
    initialize_rules_row(belief_net.emb.weight, obs_mod.GLOBAL_BASE, bel_rid, cfg.rules_id)
    belief_net.qat = cfg.qat

    v6_exec: nn.Module = v6_play
    step_core = _step_core
    if cfg.compile_models and device.type == "cuda":
        step_core = torch.compile(_step_core, fullgraph=True, dynamic=False)
        v6_exec = torch.compile(v6_play)

    opt = _make_adamw(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=1e-4, device=device)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.iters), eta_min=cfg.lr_belief * 0.1)

    # Build two fixed held-out exact-DP validation cohorts (bot/mixed AND human-meta, ambiguous Q♠!)
    @torch.no_grad()
    def _build_val_cohort(cohort: str, seed_off: int):
        g = torch.Generator(device=device).manual_seed(cfg.seed + seed_off)
        ro = _collect_belief_rollout(
            v6_play, v5_pass, B=128, target_score=cfg.target_score, rules_id=cfg.rules_id,
            cohort=cohort, device=device, amp_dtype=amp_dtype, generator=g,
        )
        # Focus on seat-0 decisions at early/mid/late plies (4..40) where Q♠ is unseen & ambiguous
        plies = slice(4, 41)
        d = ro["dense"][plies].reshape(-1, 208)
        s = ro["sparse"][plies].reshape(-1, 106)
        o = ro["owner"][plies].reshape(-1, 52)
        dm = ro["dom_mask"][plies].reshape(-1, 52)
        s0 = ro["is_seat0"][plies].reshape(-1)
        qs_dom = dm[:, QS_INDEX].long()
        qs_amb = (o[:, QS_INDEX] >= 0) & (((qs_dom & 1) + ((qs_dom >> 1) & 1) + ((qs_dom >> 2) & 1)) >= 2) & s0
        idx = qs_amb.nonzero(as_tuple=True)[0]
        k = min(cfg.belief_val_rows, len(idx))
        pick = idx[torch.linspace(0, max(0, len(idx) - 1), steps=k, device=device).long()]
        return d[pick].float(), s[pick].long(), o[pick], dm[pick]

    val_bot = _build_val_cohort("bot", 555001)
    val_hum = _build_val_cohort("human", 555002)

    @torch.no_grad()
    def _score_bel(net, cohort_data):
        d, s, o, dm = cohort_data
        s_nat = sparse_for_rules_id(s, getattr(_unwrap_mod(net), "ihbn_rules_id", None), cfg.rules_id)
        logits = net(d, s_nat).float()
        _, info = exact_dp_belief_loss_gpu(logits, o, dm)
        return float(info["per_card_nll"]), float(info["qs_brier"])

    base_bot_nll, base_bot_qsb = _score_bel(v7_bel, val_bot)
    base_hum_nll, base_hum_qsb = _score_bel(v7_bel, val_hum)

    t0 = time.time()
    best_metric = 0.5 * (base_bot_qsb + base_hum_qsb) + 0.25 * (base_bot_nll + base_hum_nll)
    best_iter = -1
    promoted_path = out_dir / "belief_best.ihbn"
    worker = ThreadPoolExecutor(max_workers=1) if (commit_fn and background_commits) else None
    pending = None

    def _commit(tag: str):
        if commit_fn is not None:
            commit_fn()

    stop_flag = {"stop": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__("stop", True))
    except ValueError:
        pass

    print(
        f"[v9-belief] device={device} B={cfg.belief_batch_games} lr={cfg.lr_belief} kl_v7={cfg.belief_kl_v7_coef} | "
        f"base bot(nll={base_bot_nll:.4f}, qsB={base_bot_qsb:.4f}) hum(nll={base_hum_nll:.4f}, qsB={base_hum_qsb:.4f})",
        flush=True,
    )

    last_it = 0
    for it in range(1, cfg.iters + 1):
        elapsed_min = (time.time() - t0) / 60.0
        if cfg.max_wall_minutes > 0 and elapsed_min >= cfg.max_wall_minutes:
            break
        if stop_flag["stop"]:
            break

        t_it = time.time()
        with torch.no_grad():
            ro = _collect_belief_rollout(
                v6_exec, v5_pass, B=cfg.belief_batch_games, target_score=cfg.target_score,
                rules_id=cfg.rules_id, cohort="mixed", device=device, amp_dtype=amp_dtype, step_core=step_core,
            )

        # Oversample early/mid ambiguous-Q♠ plies (4..28) alongside late plies (29..43)
        B = cfg.belief_batch_games
        early_d = ro["dense"][4:29].reshape(-1, 208)
        early_s = ro["sparse"][4:29].reshape(-1, 106)
        early_o = ro["owner"][4:29].reshape(-1, 52)
        early_dm = ro["dom_mask"][4:29].reshape(-1, 52)
        early_s0 = ro["is_seat0"][4:29].reshape(-1)

        late_d = ro["dense"][29:44].reshape(-1, 208)
        late_s = ro["sparse"][29:44].reshape(-1, 106)
        late_o = ro["owner"][29:44].reshape(-1, 52)
        late_dm = ro["dom_mask"][29:44].reshape(-1, 52)
        late_s0 = ro["is_seat0"][29:44].reshape(-1)

        # Restrict to seat-0 views (matching hero's belief inference in Rust)
        e_idx = early_s0.nonzero(as_tuple=True)[0]
        l_idx = late_s0.nonzero(as_tuple=True)[0]
        mb_e = min(int(cfg.belief_minibatch_size * 0.65), len(e_idx))
        mb_l = min(int(cfg.belief_minibatch_size * 0.35), len(l_idx))

        acc_sink = acc_kl = acc_exact = 0.0
        n_steps = 4
        for _ in range(n_steps):
            ep = e_idx[torch.randint(len(e_idx), (mb_e,), device=device)]
            lp = l_idx[torch.randint(len(l_idx), (mb_l,), device=device)]
            d = torch.cat([early_d[ep], late_d[lp]], dim=0).float()
            s = torch.cat([early_s[ep], late_s[lp]], dim=0).long()
            o = torch.cat([early_o[ep], late_o[lp]], dim=0)
            dm = torch.cat([early_dm[ep], late_dm[lp]], dim=0)

            opt.zero_grad(set_to_none=True)
            logits = belief_net(d, s)
            sink_loss, _ = sinkhorn_belief_loss_gpu(
                logits, o, dm, num_iters=8, newton_steps=5,
                qs_weight=cfg.belief_qs_weight, brier_weight=cfg.belief_brier_weight, diagnostics=False,
            )
            with torch.no_grad():
                v7_logits = v7_bel(d, sparse_for_rules_id(s, bel_rid, cfg.rules_id))
            kl_loss = _belief_kl_to_anchor(logits, v7_logits, o, dm)
            loss = sink_loss + cfg.belief_kl_v7_coef * kl_loss
            loss.backward()
            nn.utils.clip_grad_norm_(belief_net.parameters(), 1.0)
            opt.step()
            acc_sink += float(sink_loss.item())
            acc_kl += float(kl_loss.item())

        # Exact DP joint NLL step across one early/mid ply and one late ply
        rng = np.random.default_rng([cfg.seed, it, 909])
        opt.zero_grad(set_to_none=True)
        terms = []
        for ply in (int(rng.integers(6, 28)), int(rng.integers(29, 43))):
            s0_mask = ro["is_seat0"][ply]
            pool = s0_mask.nonzero(as_tuple=True)[0]
            if len(pool) > 0:
                pick = pool[torch.randint(len(pool), (min(cfg.belief_exact_rows, len(pool)),), device=device)]
                el = belief_net(ro["dense"][ply, pick].float(), ro["sparse"][ply, pick].long())
                terms.append(exact_ply_nll(el, ro["owner"][ply, pick], ro["dom_mask"][ply, pick], ply))
        if terms:
            ex_loss = torch.cat(terms).mean()
            ex_loss.backward()
            nn.utils.clip_grad_norm_(belief_net.parameters(), 1.0)
            opt.step()
            acc_exact = float(ex_loss.item())

        sched.step()
        last_it = it
        del ro

        rec = {
            "iter": it,
            "wall_sec": round(time.time() - t0, 2),
            "dt": round(time.time() - t_it, 3),
            "lr": round(opt.param_groups[0]["lr"], 7),
            "sink": round(acc_sink / n_steps, 5),
            "kl_v7": round(acc_kl / n_steps, 5),
            "exact_nll": round(acc_exact, 5),
        }

        if it == 1 or it % cfg.eval_every == 0 or it == cfg.iters:
            raw = belief_net.export_ihbn(cfg.rules_id)
            ihbn_mod.read_ihbn(raw)
            cand = frozen_ihbn(raw, device)
            bot_nll, bot_qsb = _score_bel(cand, val_bot)
            hum_nll, hum_qsb = _score_bel(cand, val_hum)
            rec.update(
                val_bot_nll=round(bot_nll, 5), val_bot_qsb=round(bot_qsb, 5),
                val_hum_nll=round(hum_nll, 5), val_hum_qsb=round(hum_qsb, 5),
            )
            metric = 0.5 * (bot_qsb + hum_qsb) + 0.25 * (bot_nll + hum_nll)
            # Require non-worse human Q♠ Brier (+0.005 tolerance) AND strict combined gain!
            if metric < best_metric and hum_qsb <= base_hum_qsb + 0.005:
                best_metric = metric
                best_iter = it
                _atomic_write_bytes(promoted_path, raw)
                rec["promoted"] = True
            print(
                f"[v9-belief iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s sink={rec['sink']:.4f} kl={rec['kl_v7']:.4f} ex={rec['exact_nll']:.4f} | "
                f"bot(nll={bot_nll:.4f}, qsB={bot_qsb:.4f}) hum(nll={hum_nll:.4f}, qsB={hum_qsb:.4f})"
                + (" [BEST]" if rec.get("promoted") else ""),
                flush=True,
            )
        elif it % 10 == 0:
            print(
                f"[v9-belief iter {it:4d}/{cfg.iters}] dt={rec['dt']:.2f}s sink={rec['sink']:.4f} kl={rec['kl_v7']:.4f} ex={rec['exact_nll']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if it % cfg.ckpt_every == 0 or it == 1:
            if pending is not None:
                pending.result()
                pending = None
            raw = belief_net.export_ihbn(cfg.rules_id)
            ihbn_mod.read_ihbn(raw)
            _atomic_write_bytes(out_dir / "belief_latest.ihbn", raw)
            if worker is not None:
                pending = worker.submit(copy_context().run, _commit, f"iter_{it}")
            else:
                _commit(f"iter_{it}")

    if pending is not None:
        pending.result()
    if worker is not None:
        worker.shutdown(wait=True)
    raw = belief_net.export_ihbn(cfg.rules_id)
    ihbn_mod.read_ihbn(raw)
    _atomic_write_bytes(out_dir / "belief_latest.ihbn", raw)
    summary = {
        "recipe": "v9-belief",
        "config": asdict(cfg),
        "last_iter": last_it,
        "elapsed_sec": round(time.time() - t0, 2),
        "base_bot": {"nll": round(base_bot_nll, 5), "qs_brier": round(base_bot_qsb, 5)},
        "base_hum": {"nll": round(base_hum_nll, 5), "qs_brier": round(base_hum_qsb, 5)},
        "best_iter": best_iter,
        "has_best": promoted_path.is_file(),
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    _commit("final")
    return summary


def run_v9(
    cfg: V9Config,
    device_str: str = "auto",
    commit_fn: Callable[[], None] | None = None,
    background_commits: bool = False,
) -> dict:
    device = _select_device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cfg.recipe == "v9-pass":
        return run_v9_pass(cfg, device, commit_fn=commit_fn, background_commits=background_commits)
    if cfg.recipe == "v9-play-value":
        return run_v9_play_value(cfg, device, commit_fn=commit_fn, background_commits=background_commits)
    if cfg.recipe == "v9-belief":
        return run_v9_belief(cfg, device, commit_fn=commit_fn, background_commits=background_commits)
    raise ValueError(f"Unsupported v9 recipe: {cfg.recipe!r}")
