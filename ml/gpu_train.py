#!/usr/bin/env python3
"""IronHeart v6: Unified 100% GPU-Native Self-Play + R-NaD + PerfectDou PID + Pass DMC Trainer.

Combines six research-backed game-AI breakthroughs on a single GPU (local MPS/CPU smoke test
or single Modal H100):
1. PerfectDou Perfect Information Distillation (PID): Asymmetric Oracle Critic seeing all 4 hands
   produces ultra-low-variance GAE advantages for the imperfect-info deployable PlayNet actor.
2. DeepNash Regularized Nash Dynamics (R-NaD) + League Pool: Moving EMA reference policy KL
   reward regularization + historical/heuristic opponent league prevents cyclic moon drift.
3. Suphx Global Reward Prediction via Exact 4D Kuhn-Simplex PlayOK75 Utility LUT on GPU.
4. Distributional 149-dim Factored Outcome Value NLL (Rebstock & Buro 2024 + IronHeart v5).
5. KataGo Training-Only Auxiliary Targets (hidden card ownership, Q♠ captor, moon, points) +
   live in-distribution BeliefNet training directly from the GPU self-play stream.
6. DouZero GPU-Batched Counterfactual Pass DMC: evaluates K candidate pass triples per deal
   by rolling out the current neural PlayNet on GPU!

Exports verified INT8 QAT `.ihbn` models (`play.ihbn`, `pass.ihbn`, `belief.ihbn`) directly
loadable by Rust native NEON & WASM SIMD128 engines.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod  # noqa: E402
from gpu_env import (  # noqa: E402
    QS_INDEX,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_oracle_state_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    step_gpu,
)
from gpu_models import (  # noqa: E402
    BeliefNetGPU,
    OracleCriticGPU,
    PassNetGPU,
    PlayNetGPU,
    ValueLossGPU,
)
from gpu_utility import GPUUtilityTable  # noqa: E402


@dataclass
class TrainConfig:
    arch: str = "v2"             # "v2" (144->128->96) or "v3" (256->256->160)
    rules_id: int = 2            # 2 = PlayOk75Pairwise, 1 = CardGamesIo100
    target_score: int = 75
    iters: int = 400
    batch_games: int = 4096      # concurrent 52-card hands per rollout
    minibatch_size: int = 16384  # transitions per PPO/value/aux minibatch
    ppo_epochs: int = 2
    lr_play: float = 3e-4
    lr_oracle: float = 1e-3
    lr_belief: float = 5e-4
    lr_pass: float = 5e-4
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    gae_lambda: float = 0.95
    rnad_eta: float = 0.03       # R-NaD KL reward regularization coefficient
    rnad_ema_tau: float = 0.01   # reference policy EMA speed
    entropy_coef: float = 0.015
    value_coef: float = 0.25
    aux_coef: float = 0.15
    explore_temp: float = 1.05
    league_self_frac: float = 0.65
    league_hist_frac: float = 0.20
    # remaining (0.15) is GPU anti-moon heuristic exploiter
    pass_every: int = 5
    pass_deals: int = 256
    pass_candidates: int = 16
    pass_temp: float = 0.025
    eval_every: int = 25
    eval_games: int = 1024
    qat_frac: float = 0.10       # final 10% of iters enable QAT fake-quant
    compile_models: bool = True
    bf16: bool = True
    warm_start_dir: str = ""
    out_dir: str = "ml/checkpoints/v6_gpu"
    seed: int = 42
    max_wall_minutes: float = 0.0  # 0 = unlimited


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _amp_dtype(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.bfloat16
    return None


def _ema_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.lerp_(sp, tau)


def _sample_categorical_logits(logits: torch.Tensor, legal_mask: torch.Tensor, temp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample legal action + return `(action [B], log_prob [B])` in float32."""
    scaled = logits.float() / max(1e-4, float(temp))
    masked = scaled.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(masked, dim=1)
    probs = log_probs.exp()
    # Guard numerical underflow on single-legal-move rows
    probs = probs.clamp_min(0.0)
    action = torch.multinomial(probs, num_samples=1).squeeze(1)
    act_logp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
    return action, act_logp


@torch.no_grad()
def choose_passes_net(
    pass_net: PassNetGPU,
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int,
    rules_id: int,
    explore_eps: float = 0.10,
    amp_dtype=None,
) -> torch.Tensor:
    """Select 3-card passes [B, 4, 3] for all 4 seats using `PassNetGPU`."""
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)
    chosen = torch.empty((B, 4, 3), device=dev, dtype=torch.long)

    ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else torch.no_grad()
    for seat in range(4):
        hand_52, glob_54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pass_dir, match_scores, target_score=target_score, rules_id=rules_id
        )
        with ctx:
            scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir).float()  # [B, 286]
        if explore_eps > 0.0:
            # Gumbel noise on explore_eps fraction of deals for pass diversity
            gumbel = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-6, 1.0 - 1e-6)))
            noisy = scores + gumbel * 0.04
            use_noisy = (torch.rand(B, device=dev) < explore_eps).unsqueeze(1)
            scores = torch.where(use_noisy, noisy, scores)
        best_tri = scores.argmax(dim=1)  # [B] in 0..285
        tri_pos = tb.triples[best_tri]   # [B, 3] positions in 0..12
        chosen[:, seat, :] = hc13.gather(1, tri_pos)
    return chosen


@torch.no_grad()
def collect_selfplay_rollout(
    play_net: PlayNetGPU,
    reg_net: PlayNetGPU,
    hist_net: PlayNetGPU,
    oracle_net: OracleCriticGPU,
    pass_net: PassNetGPU,
    util_table: GPUUtilityTable,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
) -> dict[str, torch.Tensor]:
    """Run `cfg.batch_games` full 52-card Hearts hands on GPU and compute R-NaD + PID GAE targets."""
    B = cfg.batch_games
    tb = _EnvTables.get(device)

    pre_hands, pass_dir, match_scores = deal_hands_gpu(
        B, device, rules_id=cfg.rules_id, target_score=cfg.target_score
    )
    chosen_passes = choose_passes_net(
        pass_net, pre_hands, pass_dir, match_scores, cfg.target_score, cfg.rules_id,
        explore_eps=0.15, amp_dtype=amp_dtype,
    )
    state = apply_passes_gpu(
        pre_hands, pass_dir, chosen_passes, match_scores,
        rules_id=cfg.rules_id, target_score=cfg.target_score,
    )

    # League assignment per game:
    # 0 = all 4 seats learner (self-play)
    # 1 = 1 learner seat vs 3 historical EMA seats
    # 2 = 1 learner seat vs 3 GPU heuristic seats
    u_league = torch.rand(B, device=device)
    game_mode = torch.where(
        u_league < cfg.league_self_frac,
        torch.zeros(B, device=device, dtype=torch.long),
        torch.where(
            u_league < cfg.league_self_frac + cfg.league_hist_frac,
            torch.ones(B, device=device, dtype=torch.long),
            torch.full((B,), 2, device=device, dtype=torch.long),
        ),
    )
    learner_seat = torch.randint(0, 4, (B,), device=device, dtype=torch.long)

    # Compact GPU trajectory buffers [52, B, ...]
    buf_dense = torch.empty((52, B, 208), device=device, dtype=torch.uint8)
    buf_sparse = torch.empty((52, B, 106), device=device, dtype=torch.int16)
    buf_tactical = torch.empty((52, B, 52, 24), device=device, dtype=torch.float16)
    buf_legal = torch.empty((52, B, 52), device=device, dtype=torch.bool)
    buf_oracle_x = torch.empty((52, B, 360), device=device, dtype=torch.float16)
    buf_action = torch.empty((52, B), device=device, dtype=torch.long)
    buf_actor = torch.empty((52, B), device=device, dtype=torch.long)
    buf_is_learner = torch.empty((52, B), device=device, dtype=torch.bool)
    buf_logp_old = torch.empty((52, B), device=device, dtype=torch.float32)
    buf_logp_reg = torch.empty((52, B), device=device, dtype=torch.float32)
    buf_v_oracle = torch.empty((52, B), device=device, dtype=torch.float32)

    # Outcome context buffers for 149-dim value NLL
    buf_ctx_h = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
    buf_ctx_th = torch.empty((52, B), device=device, dtype=torch.uint8)
    buf_ctx_cw = torch.empty((52, B, 4), device=device, dtype=torch.bool)
    buf_ctx_qc = torch.empty((52, B), device=device, dtype=torch.int8)
    buf_ctx_qb = torch.empty((52, B), device=device, dtype=torch.bool)

    # True unseen owner labels for KataGo aux_ownership & BeliefNet (0..2 = rel opp 1..3, -1 = not unseen)
    buf_owner = torch.empty((52, B, 52), device=device, dtype=torch.int8)
    buf_dom_mask = torch.empty((52, B, 52), device=device, dtype=torch.uint8)

    b_idx = torch.arange(B, device=device, dtype=torch.long)
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )

    for step in range(52):
        actor = state.current_actor
        legal = legal_mask_gpu(state)
        dense_208, sparse_106, tactical_24, _ = encode_play_obs_gpu(state, legal_mask=legal)
        oracle_x = encode_oracle_state_gpu(state)
        octx = outcome_context_gpu(state)

        # True hidden card owner relative to `actor` (0->rel1, 1->rel2, 2->rel3, -1->not unseen)
        abs_opp = (actor[:, None] + tb.arange4[None, 1:]) & 3  # [B, 3]
        opp_hands = state.hands.gather(1, abs_opp[:, :, None].expand(B, 3, 52))  # [B, 3, 52]
        is_unseen = opp_hands.any(dim=1)  # [B, 52]
        true_opp = opp_hands.long().argmax(dim=1)  # [B, 52] in 0..2
        owner_lbl = torch.where(is_unseen, true_opp, torch.full_like(true_opp, -1)).to(torch.int8)

        # Domain mask bitfield (1..7) extracted directly from sparse_106[:, :52]
        cs = sparse_106[:, :52]
        is_dom = (cs >= 208) & (cs < 572)
        dom_val = torch.where(is_dom, ((cs - 208) % 7) + 1, torch.zeros_like(cs)).to(torch.uint8)

        with ac_ctx:
            pol_cur, _ = play_net.forward_gpu(dense_208, sparse_106, tactical_24)
            pol_reg, _ = reg_net.forward_gpu(dense_208, sparse_106, tactical_24)
            pol_hist, _ = hist_net.forward_gpu(dense_208, sparse_106, tactical_24)
            v_all4 = oracle_net(oracle_x).float()  # [B, 4], index 0 is acting seat

        act_cur, logp_cur = _sample_categorical_logits(pol_cur, legal, temp=cfg.explore_temp)
        act_hist, _ = _sample_categorical_logits(pol_hist, legal, temp=1.0)
        act_heur = heuristic_play_gpu(state, legal)

        # Reference policy log-prob of the learner's chosen action (exact R-NaD ratio)
        log_pi_reg_all = F.log_softmax(pol_reg.float().masked_fill(~legal, -1e9), dim=1)
        logp_reg = log_pi_reg_all.gather(1, act_cur.unsqueeze(1)).squeeze(1)

        is_learner = (game_mode == 0) | (actor == learner_seat)
        use_hist = (~is_learner) & (game_mode == 1)
        action = torch.where(is_learner, act_cur, torch.where(use_hist, act_hist, act_heur))

        buf_dense[step] = dense_208.to(torch.uint8)
        buf_sparse[step] = sparse_106.to(torch.int16)
        buf_tactical[step] = tactical_24.to(torch.float16)
        buf_legal[step] = legal
        buf_oracle_x[step] = oracle_x.to(torch.float16)
        buf_action[step] = action
        buf_actor[step] = actor
        buf_is_learner[step] = is_learner
        buf_logp_old[step] = logp_cur
        buf_logp_reg[step] = logp_reg
        buf_v_oracle[step] = v_all4[:, 0]

        buf_ctx_h[step] = octx["h"].to(torch.uint8)
        buf_ctx_th[step] = octx["table_hearts"].to(torch.uint8)
        buf_ctx_cw[step] = octx["candidate_w"]
        buf_ctx_qc[step] = octx["queen_completed"].to(torch.int8)
        buf_ctx_qb[step] = octx["queen_bundled"]
        buf_owner[step] = owner_lbl
        buf_dom_mask[step] = dom_val

        step_gpu(state, action)

    # Exact terminal PlayOK75 / CardGames100 utilities [B, 4]
    u_end = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=cfg.target_score, rules_id=cfg.rules_id
    )  # [B, 4] float32 in [0, 1]

    # Exact per-seat 13-trick GAE with R-NaD reward regularization & PerfectDou Oracle Critic!
    # Re-index [52, B] into [13, 4, B] per trick and per absolute seat (each seat acts once/trick).
    buf_adv = torch.zeros((52, B), device=device, dtype=torch.float32)
    buf_ret = torch.zeros((52, B), device=device, dtype=torch.float32)
    buf_u_rel = torch.empty((52, B, 4), device=device, dtype=torch.float32)
    buf_hearts_rel = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
    buf_pts_rel = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
    buf_queen_rel = torch.empty((52, B), device=device, dtype=torch.long)

    # Gather step index (0..51) for each (trick k=0..12, abs seat s=0..3)
    # Within trick k, the 4 steps are [4k, 4k+1, 4k+2, 4k+3], each with a unique actor in 0..3.
    step_of_seat = torch.empty((13, 4, B), device=device, dtype=torch.long)
    for k in range(13):
        t0 = 4 * k
        actors_k = buf_actor[t0 : t0 + 4]  # [4, B]
        for pos in range(4):
            s = actors_k[pos]  # [B]
            step_of_seat[k, s, b_idx] = t0 + pos

    # Run 13-step backward GAE vectorized over (4, B) simultaneously!
    gae = torch.zeros((4, B), device=device, dtype=torch.float32)
    next_v = u_end.t().contiguous()  # [4, B] exact terminal utility!
    for k in range(12, -1, -1):
        st_k = step_of_seat[k]  # [4, B]
        # Gather scalar values from [52, B] using st_k [4, B]
        b_grid = b_idx[None, :].expand(4, B)
        v_k = buf_v_oracle[st_k, b_grid]
        kl_k = buf_logp_old[st_k, b_grid] - buf_logp_reg[st_k, b_grid]
        r_k = -cfg.rnad_eta * kl_k
        if k == 12:
            # Terminal utility is delivered on the final trick (next_v already holds u_end, v_next=0)
            delta = (u_end.t() + r_k) - v_k
        else:
            delta = r_k + next_v - v_k
        gae = delta + cfg.gae_lambda * gae
        ret_k = gae + v_k
        buf_adv[st_k, b_grid] = gae
        buf_ret[st_k, b_grid] = ret_k
        next_v = v_k

    # Relative-seat terminal labels for ValueHead (149-dim), OracleCritic (4-seat), & KataGo aux heads
    final_hearts = state.hearts_taken  # [B, 4]
    final_pts = state.hand_points      # [B, 4]
    final_queen = state.queen_captor.clamp(0, 3)  # [B]
    for step in range(52):
        actor = buf_actor[step]
        abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
        buf_u_rel[step] = u_end.gather(1, abs_of_rel)
        buf_hearts_rel[step] = final_hearts.gather(1, abs_of_rel).to(torch.uint8)
        buf_pts_rel[step] = final_pts.gather(1, abs_of_rel).to(torch.uint8)
        buf_queen_rel[step] = (final_queen - actor) & 3

    # Diagnostics
    moon_rate = (final_pts == 26).any(dim=1).float().mean().item()
    learner_u = (u_end.mean(dim=1)).mean().item()

    return {
        "dense": buf_dense.reshape(-1, 208),
        "sparse": buf_sparse.reshape(-1, 106),
        "tactical": buf_tactical.reshape(-1, 52, 24),
        "legal": buf_legal.reshape(-1, 52),
        "oracle_x": buf_oracle_x.reshape(-1, 360),
        "action": buf_action.reshape(-1),
        "is_learner": buf_is_learner.reshape(-1),
        "logp_old": buf_logp_old.reshape(-1),
        "adv": buf_adv.reshape(-1),
        "u_rel": buf_u_rel.reshape(-1, 4),
        "ctx_h": buf_ctx_h.reshape(-1, 4),
        "ctx_th": buf_ctx_th.reshape(-1),
        "ctx_cw": buf_ctx_cw.reshape(-1, 4),
        "ctx_qc": buf_ctx_qc.reshape(-1),
        "ctx_qb": buf_ctx_qb.reshape(-1),
        "hearts_rel": buf_hearts_rel.reshape(-1, 4),
        "pts_rel": buf_pts_rel.reshape(-1, 4),
        "queen_rel": buf_queen_rel.reshape(-1),
        "owner": buf_owner.reshape(-1, 52),
        "dom_mask": buf_dom_mask.reshape(-1, 52),
        "moon_rate": moon_rate,
        "mean_u": learner_u,
    }


def belief_constrained_loss_gpu(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
) -> torch.Tensor:
    """Domain-constrained per-card belief NLL with 3x Q♠ importance weight.

    Masks forbidden opponent seats (voids, penalty-only, zero capacity) identically to
    the belief DP edge mask, supervising every unseen free card (domain popcount >= 2).
    """
    logits = logits_156.float().view(-1, 52, 3)  # [N, 52, 3]
    # Free cards: owner in {0, 1, 2} AND at least 2 legal opponent seats (dom_mask not in {0,1,2,4})
    dom = dom_mask.long()
    allowed = torch.stack([(dom & 1) != 0, (dom & 2) != 0, (dom & 4) != 0], dim=2)  # [N, 52, 3]
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    masked_logits = logits.masked_fill(~allowed, -1e9)
    log_p = F.log_softmax(masked_logits, dim=2)
    own_safe = owner.long().clamp(0, 2)
    nll = -log_p.gather(2, own_safe.unsqueeze(2)).squeeze(2)  # [N, 52]
    # 3x extra calibration weight on Q♠ (card 36), critical for PIMC sampling!
    w = torch.ones((1, 52), device=logits.device, dtype=torch.float32)
    w[0, QS_INDEX] = 3.0
    w_free = free.float() * w
    return (nll * w_free).sum() / w_free.sum().clamp_min(1.0)


def train_play_and_belief_step(
    play_net: PlayNetGPU,
    oracle_net: OracleCriticGPU,
    belief_net: BeliefNetGPU,
    value_loss_fn: ValueLossGPU,
    opt_play: torch.optim.Optimizer,
    opt_oracle: torch.optim.Optimizer,
    opt_belief: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
) -> dict[str, float]:
    """Run PPO-RNaD + Factored Value + KataGo Aux + Oracle Critic + BeliefNet updates on GPU."""
    N = rollout["action"].shape[0]
    mb = min(cfg.minibatch_size, N)

    # Normalize advantages across learner transitions only
    is_lrn_all = rollout["is_learner"]
    adv_all = rollout["adv"]
    lrn_adv = adv_all[is_lrn_all]
    adv_mean = lrn_adv.mean()
    adv_std = lrn_adv.std().clamp_min(1e-5)
    adv_norm = (adv_all - adv_mean) / adv_std

    stats = {"pol": 0.0, "val": 0.0, "aux": 0.0, "ent": 0.0, "orc": 0.0, "bel": 0.0, "steps": 0}
    ac_ctx_fn = (
        (lambda: torch.amp.autocast(device_type=device.type, dtype=amp_dtype))
        if amp_dtype is not None
        else (lambda: torch.enable_grad())
    )

    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, mb):
            idx = perm[start : start + mb]
            dense = rollout["dense"][idx].float()
            sparse = rollout["sparse"][idx].long()
            tactical = rollout["tactical"][idx].float()
            legal = rollout["legal"][idx]
            oracle_x = rollout["oracle_x"][idx].float()
            action = rollout["action"][idx]
            is_lrn = is_lrn_all[idx].float()
            logp_old = rollout["logp_old"][idx]
            adv = adv_norm[idx]
            u_rel = rollout["u_rel"][idx]
            hearts_rel = rollout["hearts_rel"][idx].float()
            pts_rel = rollout["pts_rel"][idx].float()
            queen_rel = rollout["queen_rel"][idx]
            owner = rollout["owner"][idx]
            dom_mask = rollout["dom_mask"][idx]

            # ---- 1. PlayNet (PPO-RNaD + 149-dim Value NLL + KataGo Aux) ----
            opt_play.zero_grad(set_to_none=True)
            with ac_ctx_fn():
                pol_logits, val_logits, aux = play_net.forward_gpu(dense, sparse, tactical, return_aux=True)

            pol_f = pol_logits.float().masked_fill(~legal, -1e9)
            log_probs = F.log_softmax(pol_f, dim=1)
            probs = log_probs.exp()
            logp_new = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)

            ratio = torch.exp((logp_new - logp_old).clamp(-10.0, 10.0))
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
            lrn_denom = is_lrn.sum().clamp_min(1.0)
            pol_loss = -(torch.minimum(surr1, surr2) * is_lrn).sum() / lrn_denom

            # Entropy over multi-option legal states only
            multi_legal = (legal.sum(dim=1) > 1).float() * is_lrn
            ent_per = -(probs * log_probs.clamp_min(-100.0)).sum(dim=1)
            entropy = (ent_per * multi_legal).sum() / multi_legal.sum().clamp_min(1.0)

            # Exact 149-dim factored outcome distribution NLL
            val_loss = value_loss_fn(
                val_logits,
                h=rollout["ctx_h"][idx].float(),
                table_hearts=rollout["ctx_th"][idx].float(),
                candidate_w=rollout["ctx_cw"][idx],
                queen_completed=rollout["ctx_qc"][idx].long(),
                queen_bundled=rollout["ctx_qb"][idx],
                target_hearts=hearts_rel,
                target_queen=queen_rel,
            ).mean()

            # KataGo training-only auxiliary losses
            aux_own_loss = belief_constrained_loss_gpu(aux["ownership"].reshape(-1, 156), owner, dom_mask)
            aux_pts_loss = F.smooth_l1_loss(aux["points"].float(), pts_rel / 26.0)
            aux_qs_loss = F.cross_entropy(aux["qs"].float(), queen_rel)
            is_moon = (pts_rel == 26.0).any(dim=1)
            moon_cls = torch.where(is_moon, pts_rel.argmax(dim=1) + 1, torch.zeros_like(queen_rel))
            aux_moon_loss = F.cross_entropy(aux["moon"].float(), moon_cls)
            aux_loss = aux_own_loss + aux_pts_loss + 0.5 * aux_qs_loss + 0.5 * aux_moon_loss

            total_play_loss = pol_loss - cfg.entropy_coef * entropy + cfg.value_coef * val_loss + cfg.aux_coef * aux_loss
            total_play_loss.backward()
            nn.utils.clip_grad_norm_(play_net.parameters(), 1.0)
            opt_play.step()

            # ---- 2. PerfectDou Oracle Critic (4-seat exact utility supervision) ----
            opt_oracle.zero_grad(set_to_none=True)
            with ac_ctx_fn():
                v_pred = oracle_net(oracle_x)
            orc_loss = F.smooth_l1_loss(v_pred.float(), u_rel)
            orc_loss.backward()
            nn.utils.clip_grad_norm_(oracle_net.parameters(), 1.0)
            opt_oracle.step()

            # ---- 3. Live In-Distribution BeliefNet (train on epoch 0 only to match 1x pass) ----
            bel_loss_val = 0.0
            if _epoch == 0:
                opt_belief.zero_grad(set_to_none=True)
                with ac_ctx_fn():
                    bel_logits = belief_net.forward_gpu(dense, sparse)
                bel_loss = belief_constrained_loss_gpu(bel_logits, owner, dom_mask)
                bel_loss.backward()
                nn.utils.clip_grad_norm_(belief_net.parameters(), 1.0)
                opt_belief.step()
                bel_loss_val = bel_loss.item()

            stats["pol"] += pol_loss.item()
            stats["val"] += val_loss.item()
            stats["aux"] += aux_loss.item()
            stats["ent"] += entropy.item()
            stats["orc"] += orc_loss.item()
            stats["bel"] += bel_loss_val
            stats["steps"] += 1

    n_st = max(1, stats["steps"])
    return {k: v / n_st for k, v in stats.items() if k != "steps"}


def train_pass_dmc_step(
    pass_net: PassNetGPU,
    play_net: PlayNetGPU,
    util_table: GPUUtilityTable,
    opt_pass: torch.optim.Optimizer,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
) -> float:
    """DouZero-style GPU-Batched Counterfactual Pass DMC update!

    For `P = cfg.pass_deals` non-Hold deals:
    1. Generate `K = cfg.pass_candidates` distinct candidate pass triples for seat 0
       (top-K/2 from current PassNet + Gumbel/random exploration triples).
    2. Roll out ALL `P * K` deals in parallel on GPU with current `PlayNet`!
    3. Supervise `PassNet` on the exact realized PlayOK75 utilities via Softmax KL + MSE.
    """
    P = cfg.pass_deals
    K = cfg.pass_candidates
    tb = _EnvTables.get(device)

    pass_dir = torch.randint(0, 3, (P,), device=device, dtype=torch.long)  # non-Hold only
    pre_hands, pass_dir, match_scores = deal_hands_gpu(
        P, device, rules_id=cfg.rules_id, target_score=cfg.target_score, pass_dir=pass_dir
    )

    # Encode seat 0 pre-pass obs
    hand_52, glob_54, hc13 = encode_pass_obs_gpu(
        pre_hands, 0, pass_dir, match_scores, target_score=cfg.target_score, rules_id=cfg.rules_id
    )
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )

    with torch.no_grad():
        with ac_ctx:
            pred_scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir).float()  # [P, 286]

        # Select K candidate triples per deal: top K//2 + random K - K//2 (deduplicated via score perturbation)
        k_top = K // 2
        top_idx = torch.topk(pred_scores, k=k_top, dim=1).indices  # [P, k_top]
        # Sample remaining candidates uniformly from the other triples
        rand_scores = torch.rand((P, 286), device=device)
        rand_scores.scatter_(1, top_idx, -1.0)
        rand_idx = torch.topk(rand_scores, k=K - k_top, dim=1).indices  # [P, K-k_top]
        cand_tri = torch.cat([top_idx, rand_idx], dim=1)  # [P, K]

        # Opponents (seats 1,2,3) pick their pass once per deal using PassNet
        opp_passes = choose_passes_net(
            pass_net, pre_hands, pass_dir, match_scores, cfg.target_score, cfg.rules_id,
            explore_eps=0.05, amp_dtype=amp_dtype,
        )  # [P, 4, 3]

        # Expand deals P -> P * K
        PK = P * K
        exp_hands = pre_hands.repeat_interleave(K, dim=0)         # [PK, 4, 52]
        exp_dir = pass_dir.repeat_interleave(K, dim=0)            # [PK]
        exp_scores = match_scores.repeat_interleave(K, dim=0)     # [PK, 4]
        exp_passes = opp_passes.repeat_interleave(K, dim=0)       # [PK, 4, 3]

        # Substitute seat 0's candidate triple [P, K] -> [PK, 3] card ids
        cand_flat = cand_tri.reshape(PK)
        hc13_exp = hc13.repeat_interleave(K, dim=0)               # [PK, 13]
        seat0_cards = hc13_exp.gather(1, tb.triples[cand_flat])   # [PK, 3]
        exp_passes[:, 0, :] = seat0_cards

        # Full GPU rollout of all PK hands using current PlayNet!
        state = apply_passes_gpu(
            exp_hands, exp_dir, exp_passes, exp_scores,
            rules_id=cfg.rules_id, target_score=cfg.target_score,
        )
        for _step in range(52):
            legal = legal_mask_gpu(state)
            d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal)
            with ac_ctx:
                pol, _ = play_net.forward_gpu(d208, s106, tac24)
            # Low-temperature strong playouts for low-variance pass evaluation
            act, _ = _sample_categorical_logits(pol, legal, temp=0.35)
            step_gpu(state, act)

        u_end = util_table.u01_hand_outcome(
            state.match_scores, state.hand_points, target_score=cfg.target_score, rules_id=cfg.rules_id
        )
        cand_u = u_end[:, 0].view(P, K)  # [P, K] realized PlayOK75 utility for each candidate triple!

    # Differentiable PassNet update on the K evaluated candidates per deal
    opt_pass.zero_grad(set_to_none=True)
    ctx_train = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.enable_grad()
    )
    with ctx_train:
        all_scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir)  # [P, 286]
    cand_logits = all_scores.float().gather(1, cand_tri)  # [P, K]

    # Softmax KL ranking loss (temperature = cfg.pass_temp = 0.025) + utility regression
    target_probs = F.softmax(cand_u / cfg.pass_temp, dim=1)
    log_pred = F.log_softmax(cand_logits / cfg.pass_temp, dim=1)
    kl_loss = -(target_probs * log_pred).sum(dim=1).mean()
    # Center-aligned Huber regression keeps PassNet score scale calibrated to u01!
    reg_loss = F.smooth_l1_loss(cand_logits - cand_logits.mean(dim=1, keepdim=True), cand_u - cand_u.mean(dim=1, keepdim=True))
    loss = kl_loss + 2.0 * reg_loss
    loss.backward()
    nn.utils.clip_grad_norm_(pass_net.parameters(), 1.0)
    opt_pass.step()
    return float(loss.item())


@torch.no_grad()
def evaluate_gpu_arena(
    cand_play: PlayNetGPU,
    cand_pass: PassNetGPU,
    opp_play: PlayNetGPU | None,
    opp_pass: PassNetGPU | None,
    util_table: GPUUtilityTable,
    n_games: int,
    target_score: int,
    rules_id: int,
    device: torch.device,
    amp_dtype=None,
    seed: int = 12345,
) -> dict[str, float]:
    """Duplicate GPU Arena: seat-0 candidate vs seats 1..3 opponent (and swapped!).

    If `opp_play is None`, evaluates against `heuristic_play_gpu` + `heuristic_pass_gpu`.
    Returns exact duplicate utility delta (`cand_u - opp_u`), approx Elo diff, Q♠ rate, moon rates.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    pre_hands, pass_dir, match_scores = deal_hands_gpu(
        n_games, device, rules_id=rules_id, target_score=target_score, generator=gen
    )
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )

    def run_half(cand_is_seat0: bool):
        p_cand = choose_passes_net(
            cand_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
        )
        if opp_pass is not None:
            p_opp = choose_passes_net(
                opp_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
            )
        else:
            p_opp = heuristic_pass_gpu(pre_hands, pass_dir)

        passes = p_opp.clone() if cand_is_seat0 else p_cand.clone()
        passes[:, 0, :] = p_cand[:, 0, :] if cand_is_seat0 else p_opp[:, 0, :]

        state = apply_passes_gpu(
            pre_hands, pass_dir, passes, match_scores, rules_id=rules_id, target_score=target_score
        )
        for _ in range(52):
            actor = state.current_actor
            legal = legal_mask_gpu(state)
            d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal)
            with ac_ctx:
                pol_c, _ = cand_play.forward_gpu(d208, s106, tac24)
            act_c = pol_c.float().masked_fill(~legal, -1e9).argmax(dim=1)
            if opp_play is not None:
                with ac_ctx:
                    pol_o, _ = opp_play.forward_gpu(d208, s106, tac24)
                act_o = pol_o.float().masked_fill(~legal, -1e9).argmax(dim=1)
            else:
                act_o = heuristic_play_gpu(state, legal)
            use_c = (actor == 0) if cand_is_seat0 else (actor != 0)
            step_gpu(state, torch.where(use_c, act_c, act_o))

        u = util_table.u01_hand_outcome(state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id)
        qs_seat0 = (state.queen_captor == 0).float().mean().item()
        moon_shot0 = (state.hand_points[:, 0] == 26).float().mean().item()
        moon_suffer0 = (state.hand_points[:, 1:] == 26).any(dim=1).float().mean().item()
        return u[:, 0].mean().item(), qs_seat0, moon_shot0, moon_suffer0

    u_c0, qs_c, mshot_c, msuf_c = run_half(True)
    u_o0, qs_o, mshot_o, msuf_o = run_half(False)
    # Duplicate net utility advantage in u01 (0.50 = equal!)
    delta_u = u_c0 - u_o0
    # Convert PlayOK pairwise win-share advantage to Elo scale (rough calibration: 1 hand ~ 1/6 match)
    p_win = min(0.99, max(0.01, 0.5 + delta_u))
    elo_hand = 400.0 * math.log10(p_win / (1.0 - p_win))
    return {
        "u_cand": u_c0,
        "u_opp": u_o0,
        "delta_u": delta_u,
        "elo_hand": elo_hand,
        "qs_rate": qs_c,
        "opp_qs_rate": qs_o,
        "moon_shot": mshot_c,
        "moon_suffered": msuf_c,
    }


def export_all_ihbn(
    play_net: PlayNetGPU,
    pass_net: PassNetGPU,
    belief_net: BeliefNetGPU,
    out_dir: Path,
    rules_id: int,
    tag: str = "",
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = f"_{tag}" if tag else ""
    paths = {}
    for name, net in (("play", play_net), ("pass", pass_net), ("belief", belief_net)):
        raw = net.export_ihbn(rules_id=rules_id)
        # Round-trip integrity verification on export
        ihbn_mod.read_ihbn(raw)
        p = out_dir / f"{name}{suf}.ihbn"
        p.write_bytes(raw)
        paths[name] = str(p)
    return paths


def run_training(cfg: TrainConfig, device_str: str = "auto") -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _select_device(device_str)
    amp_dtype = _amp_dtype(device, cfg.bf16)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[gpu_train] device={device} amp={amp_dtype} arch={cfg.arch} "
        f"B={cfg.batch_games} iters={cfg.iters} rules={cfg.rules_id} target={cfg.target_score}",
        flush=True,
    )

    util_table = GPUUtilityTable().to(device)
    value_loss_fn = ValueLossGPU().to(device)

    play_net = PlayNetGPU(arch=cfg.arch, with_aux=True).to(device)
    oracle_net = OracleCriticGPU().to(device)
    pass_net = PassNetGPU().to(device)
    belief_net = BeliefNetGPU().to(device)

    # Optional warm-start from existing `.ihbn` models (huge speedup on v2!)
    if cfg.warm_start_dir:
        wdir = Path(cfg.warm_start_dir)
        if (wdir / "play.ihbn").exists() and cfg.arch == "v2":
            play_net.load_from_ihbn(wdir / "play.ihbn")
            print(f"[gpu_train] warm-started PlayNet from {wdir / 'play.ihbn'}", flush=True)
        if (wdir / "pass.ihbn").exists():
            pass_net.load_from_ihbn(wdir / "pass.ihbn")
            print(f"[gpu_train] warm-started PassNet from {wdir / 'pass.ihbn'}", flush=True)
        if (wdir / "belief.ihbn").exists():
            belief_net.load_from_ihbn(wdir / "belief.ihbn")
            print(f"[gpu_train] warm-started BeliefNet from {wdir / 'belief.ihbn'}", flush=True)

    # Frozen baseline copy for duplicate GPU arena tracking + R-NaD reference + historical opponent
    base_play = copy.deepcopy(play_net).eval()
    base_pass = copy.deepcopy(pass_net).eval()
    reg_net = copy.deepcopy(play_net).eval()
    hist_net = copy.deepcopy(play_net).eval()
    for m in (base_play, base_pass, reg_net, hist_net):
        for p in m.parameters():
            p.requires_grad_(False)

    # Optional torch.compile on CUDA (big speedup on H100!)
    play_exec = play_net
    oracle_exec = oracle_net
    belief_exec = belief_net
    if cfg.compile_models and device.type == "cuda":
        print("[gpu_train] compiling models with torch.compile...", flush=True)
        play_exec = torch.compile(play_net)
        oracle_exec = torch.compile(oracle_net)
        belief_exec = torch.compile(belief_net)

    opt_play = torch.optim.AdamW(play_net.parameters(), lr=cfg.lr_play, weight_decay=cfg.weight_decay)
    opt_oracle = torch.optim.AdamW(oracle_net.parameters(), lr=cfg.lr_oracle, weight_decay=cfg.weight_decay)
    opt_belief = torch.optim.AdamW(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=cfg.weight_decay)
    opt_pass = torch.optim.AdamW(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=cfg.weight_decay)

    sched_play = torch.optim.lr_scheduler.CosineAnnealingLR(opt_play, T_max=max(1, cfg.iters), eta_min=cfg.lr_play * 0.1)

    qat_start = max(1, int(cfg.iters * (1.0 - cfg.qat_frac)))
    t_start = time.time()
    best_delta_u = -1e9
    history = []

    for it in range(1, cfg.iters + 1):
        t_it = time.time()
        if it == qat_start and not play_net.qat:
            play_net.qat = True
            pass_net.qat = True
            belief_net.qat = True
            print(f"[gpu_train] iter {it}: enabling INT8 QAT fake-quantization!", flush=True)

        # 1. Self-play rollout on GPU
        rollout = collect_selfplay_rollout(
            play_exec, reg_net, hist_net, oracle_exec, pass_net, util_table, cfg, device, amp_dtype=amp_dtype
        )

        # 2. PPO-RNaD + 149-dim Value + KataGo Aux + Oracle Critic + BeliefNet updates
        losses = train_play_and_belief_step(
            play_exec, oracle_exec, belief_exec, value_loss_fn,
            opt_play, opt_oracle, opt_belief, rollout, cfg, device, amp_dtype=amp_dtype,
        )
        sched_play.step()

        # 3. Smooth R-NaD reference policy EMA + periodic historical league refresh
        _ema_update(reg_net, play_net, cfg.rnad_ema_tau)
        if it % 20 == 0:
            hist_net.load_state_dict(play_net.state_dict())

        # 4. Joint GPU-Batched Pass DMC update
        pass_loss = None
        if cfg.pass_every > 0 and (it % cfg.pass_every == 0):
            pass_loss = train_pass_dmc_step(
                pass_net, play_exec, util_table, opt_pass, cfg, device, amp_dtype=amp_dtype
            )

        dt = time.time() - t_it
        hands_per_sec = cfg.batch_games / max(1e-6, dt)
        rec = {
            "iter": it,
            "dt": round(dt, 3),
            "hands_per_sec": round(hands_per_sec, 1),
            "moon_rate": round(rollout["moon_rate"], 4),
            **{k: round(v, 5) for k, v in losses.items()},
        }
        if pass_loss is not None:
            rec["pass_loss"] = round(pass_loss, 5)

        # 5. Periodic Duplicate GPU Arena Evaluation & Checkpointing
        if it == 1 or it % cfg.eval_every == 0 or it == cfg.iters:
            ev_base = evaluate_gpu_arena(
                play_net, pass_net, base_play, base_pass, util_table,
                n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                device=device, amp_dtype=amp_dtype, seed=10000 + it,
            )
            ev_heur = evaluate_gpu_arena(
                play_net, pass_net, None, None, util_table,
                n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                device=device, amp_dtype=amp_dtype, seed=20000 + it,
            )
            rec["vs_base"] = ev_base
            rec["vs_heur"] = ev_heur
            print(
                f"[iter {it:4d}/{cfg.iters}] {hands_per_sec:7.0f} h/s | "
                f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} "
                f"| vsBase dU={ev_base['delta_u']:+.4f} (Qs={ev_base['qs_rate']:.3f} mSuf={ev_base['moon_suffered']:.4f}) "
                f"| vsHeur dU={ev_heur['delta_u']:+.4f}",
                flush=True,
            )
            if ev_base["delta_u"] > best_delta_u:
                best_delta_u = ev_base["delta_u"]
                export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="best")
            export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="latest")
        elif it % 5 == 0:
            pstr = f" pass={pass_loss:.4f}" if pass_loss is not None else ""
            print(
                f"[iter {it:4d}/{cfg.iters}] {hands_per_sec:7.0f} h/s | "
                f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} ent={losses['ent']:.3f}{pstr}",
                flush=True,
            )

        history.append(rec)
        if cfg.max_wall_minutes > 0 and (time.time() - t_start) >= cfg.max_wall_minutes * 60.0:
            print(f"[gpu_train] wall-clock budget ({cfg.max_wall_minutes:.1f}m) reached at iter {it}; stopping cleanly.", flush=True)
            break

    final_paths = export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id)
    summary = {
        "config": asdict(cfg),
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 2),
        "best_delta_u_vs_base": round(best_delta_u, 5),
        "exported": final_paths,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[gpu_train] DONE in {summary['elapsed_sec']}s -> {final_paths}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="IronHeart v6 GPU-native self-play & RL trainer")
    ap.add_argument("--arch", choices=("v2", "v3"), default="v2")
    ap.add_argument("--rules-id", type=int, default=2)
    ap.add_argument("--target-score", type=int, default=75)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--batch-games", type=int, default=4096)
    ap.add_argument("--minibatch-size", type=int, default=16384)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr-play", type=float, default=3e-4)
    ap.add_argument("--lr-oracle", type=float, default=1e-3)
    ap.add_argument("--lr-belief", type=float, default=5e-4)
    ap.add_argument("--lr-pass", type=float, default=5e-4)
    ap.add_argument("--rnad-eta", type=float, default=0.03)
    ap.add_argument("--pass-every", type=int, default=5)
    ap.add_argument("--pass-deals", type=int, default=256)
    ap.add_argument("--pass-candidates", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=1024)
    ap.add_argument("--warm-start", default="")
    ap.add_argument("--out", default="ml/checkpoints/v6_gpu")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = TrainConfig(
        arch=args.arch,
        rules_id=args.rules_id,
        target_score=args.target_score,
        iters=args.iters,
        batch_games=args.batch_games,
        minibatch_size=args.minibatch_size,
        ppo_epochs=args.ppo_epochs,
        lr_play=args.lr_play,
        lr_oracle=args.lr_oracle,
        lr_belief=args.lr_belief,
        lr_pass=args.lr_pass,
        rnad_eta=args.rnad_eta,
        pass_every=args.pass_every,
        pass_deals=args.pass_deals,
        pass_candidates=args.pass_candidates,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        warm_start_dir=args.warm_start,
        out_dir=args.out,
        compile_models=not args.no_compile,
        bf16=not args.no_bf16,
        max_wall_minutes=args.max_wall_minutes,
        seed=args.seed,
    )
    run_training(cfg, device_str=args.device)


if __name__ == "__main__":
    main()
