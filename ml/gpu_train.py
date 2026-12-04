#!/usr/bin/env python3
"""IronHeart v7 GPU trainer for PlayOK WTA.
The learner combines anchored PPO, a privileged four-seat critic, public-belief
search distillation, constrained ownership training and counterfactual pass ranking.
Model promotion uses paired full matches on exported integer checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs as obs_mod
import ihbn as ihbn_mod  # noqa: E402
from gpu_belief_dp import exact_dp_belief_loss_gpu, exact_ply_nll, sinkhorn_belief_loss_gpu  # noqa: E402
from gpu_env import (  # noqa: E402
    ORACLE_DIM,
    QS_INDEX,
    _EnvTables,
    _encode_rollout_step_core,
    _heuristic_play_core,
    _step_core,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    encode_rollout_step_gpu,
    heuristic_pass_gpu,
    human_meta_pass_gpu,
    outcome_context_gpu,
    oracle_pass_features,
    heuristic_play_gpu,
    legal_mask_gpu,
    precompute_oracle_hand_baselines,
    sparse_for_rules_id,
    step_gpu,
    swap_cd_obs_gpu,
    unpack_tactical_bits_gpu,
)
from gpu_models import (  # noqa: E402
    cached_play_qat,
    frozen_ihbn,
    BeliefNetGPU,
    OracleCriticGPU,
    PassNetGPU,
    PlayNetGPU,
    ValueLossGPU,
)
from gpu_search import (  # noqa: E402
    GumbelSearchConfig,
    playout_cap_subset_search_gpu,
    policy_distill_kl,
    value_head_expected_u01_gpu,
)
from gpu_match_arena import duplicate_winners, paired_result
from gpu_utility import GPUUtilityTable  # noqa: E402


@dataclass
class TrainConfig:
    arch: str = "v3"                  # "v2" (144->128->96) or "v3" (256->192->128, 64-aligned)
    rules_id: int = 3                 # PlayOk75Wta, including Q-spades break and optional -26
    mixed_targets: bool = True
    v5_anchor_path: str = ""
    v6_anchor_path: str = ""
    v7_anchor_path: str = ""
    league_champ_frac: float = 0.
    league_human_frac: float = 0.
    value_event_coef: float = 0.
    pass_shrinkage: bool = False
    belief_gate_rows: int = 0
    gate_every: int = 100
    gate_games: int = 512
    value_gate_margin: float = 0.0002  # Absolute MSE units on settled [0,1] hand utility.
    target_score: int = 75
    iters: int = 600
    batch_games: int = 8192           # concurrent 52-card hands per rollout
    minibatch_size: int = 32768       # transitions per PPO/value/aux minibatch
    ppo_epochs: int = 2
    lr_play: float = 5e-5
    lr_oracle: float = 1e-3
    lr_belief: float = 1e-4
    lr_pass: float = 1e-4
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    gae_lambda: float = 0.95
    anchor_kl_target: float = 0.08  # nats per non-forced learner decision
    rnad_eta: float = 0.03            # differentiable KL to frozen starting policy
    entropy_coef: float = 0.015
    value_coef: float = 0.08
    aux_coef: float = 0.04
    explore_temp: float = 1.05        # unified across rollout, PPO logp_new, & frozen anchor!
    oracle_warmup_iters: int = 5      # warmup Oracle/Value/Belief before PPO updates on warm-start
    league_self_frac: float = 0.65
    league_hist_frac: float = 0.20    # remaining (0.15) is ShootMoon/StopMoon heuristic exploiter
    hist_pool_size: int = 4
    hist_snapshot_every: int = 15
    # --- Capacity-constrained Sinkhorn belief ---
    use_sinkhorn_belief: bool = True
    exact_belief_every: int = 8
    belief_eval_rows: int = 256       # exact DP validation rows per eval_every (0 = off)
    # --- Gumbel MuZero + KataGo Playout Cap Randomization (ExIt) ---
    search_every: int = 4             # run PCR search every N-th rollout (0 = off)
    p_search: float = 0.12            # expected fraction of eligible positions searched
    search_m: int = 8                 # Gumbel-Top-K candidates
    search_worlds: int = 2            # rollouts per candidate
    search_horizon: int = 4           # cards from root before Oracle bootstrap (<=0: to end)
    search_value_samples: int = 4
    search_determinize: str = "belief"  # "true" | "belief"
    search_coef: float = 0.35         # ExIt KL distillation weight
    search_sharpen: float = 0.12       # target sharpness multiplier (prevents over-peaked early targets)
    # --- DouZero Pass DMC ---
    pass_every: int = 5
    pass_deals: int = 512
    pass_candidates: int = 16
    pass_worlds: int = 4
    pass_temp: float = 0.075
    pass_kl_coef: float = 0.25        # listwise KL weight alongside centered robust regression
    # --- Eval, QAT, Checkpointing & Runtime ---
    eval_every: int = 25
    eval_games: int = 2048
    fixed_eval_seed: bool = True      # CRN-paired validation deals across iters
    qat_frac: float = 0.10            # final 10% of iters OR wall budget enable exact QAT
    compile_models: bool = True
    rollout_compile_mode: str = "reduce-overhead"  # "reduce-overhead" (CUDA graphs) | "default" | "none"
    cd_symmetry_aug: bool = True      # zero-cost Clubs<->Diamonds augmentation for trick_idx >= 1
    bf16: bool = True
    warm_start_dir: str = str(Path(__file__).resolve().parent.parent / "models")
    widen_mode: str = "block_zero"    # "block_zero" | "net2wider" for v2 -> v3 warm-start
    out_dir: str = "ml/checkpoints/v7_gpu"
    ckpt_every: int = 25
    ckpt_minutes: float = 8.0
    resume: str = "auto"              # "auto" | "never" | "<path/to/checkpoint.pt>"
    profile_only: bool = False        # 1 warmup + 3 CUDA-synced timed iters & exit
    seed: int = 42
    max_wall_minutes: float = 0.0     # 0 = unlimited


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


def _unwrap_mod(m: nn.Module) -> nn.Module:
    return m._orig_mod if hasattr(m, "_orig_mod") else m


@contextmanager
def _static_cached_play_qat(*models):
    """CUDAGraph-safe static-buffer drop-in for `cached_play_qat`.

    Allocates persistent `(w._ihbn_q_buf, w._ihbn_scale_buf)` once per weight tensor and
    updates them in-place via `.copy_()` on entry so `torch.compile(mode="reduce-overhead")`
    CUDA Graphs see constant tensor addresses across iterations instead of thrashing/re-recording
    every iteration, while still removing `ihbn_q`/`ihbn_scale` on exit for live STE training.
    """
    attached: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for wrapped in models:
                net = _unwrap_mod(wrapped)
                if not isinstance(net, PlayNetGPU) or not net.qat:
                    continue
                for layer in (net.bag, net.l1, net.l2, net.policy, net.policy_tactical, net.value):
                    w = layer.weight
                    if hasattr(w, "ihbn_q"):
                        continue  # Frozen export or already covered by an outer scope.
                    maximum = w.float().abs().amax(dim=0 if layer is net.bag else 1, keepdim=True)
                    scale = torch.where(maximum > 1e-30, maximum / 127, torch.ones_like(maximum))
                    q = (w.float() / scale).round().clamp_(-127, 127)
                    sc = scale.flatten()
                    q_buf = getattr(w, "_ihbn_q_buf", None)
                    sc_buf = getattr(w, "_ihbn_scale_buf", None)
                    if (
                        q_buf is None
                        or sc_buf is None
                        or q_buf.shape != q.shape
                        or q_buf.device != q.device
                        or q_buf.dtype != q.dtype
                    ):
                        q_buf = q.clone()
                        sc_buf = sc.clone()
                        w._ihbn_q_buf = q_buf
                        w._ihbn_scale_buf = sc_buf
                    else:
                        q_buf.copy_(q)
                        sc_buf.copy_(sc)
                    w.ihbn_q = q_buf
                    w.ihbn_scale = sc_buf
                    attached.append(w)
            yield
    finally:
        for w in attached:
            del w.ihbn_q, w.ihbn_scale


def _timestamp(device):
    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event
    return time.perf_counter()


def _seconds(start, end):
    if isinstance(start, torch.cuda.Event):
        return start.elapsed_time(end) / 1000.0
    return end - start


def _masked_log_softmax(logits: torch.Tensor, legal_mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    inv_t = 1.0 / max(1e-4, float(temp))
    scaled = logits.float() * inv_t
    return F.log_softmax(scaled.masked_fill(~legal_mask, -1e9), dim=1)


def _sample_categorical_gumbel(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temp: float = 1.0,
    exp_noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Log-domain Gumbel-max categorical sampler (zero `torch.multinomial` sync!).

    Returns `(action [B], act_logp [B], log_probs [B, 52])` in float32.
    When `exp_noise` (`Exp(1)`) is supplied, uses Common Random Numbers across coupled copies!
    """
    log_probs = _masked_log_softmax(logits, legal_mask, temp=temp)
    if exp_noise is None:
        u = torch.rand_like(log_probs).clamp_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
    else:
        g = -torch.log(exp_noise.clamp_min(1e-6))
    action = (log_probs + g).masked_fill(~legal_mask, -1e9).argmax(dim=1)
    act_logp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
    return action, act_logp, log_probs


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _make_adamw(params, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    kwargs = {"lr": lr, "weight_decay": weight_decay}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(params, **kwargs)


@torch.no_grad()
def choose_passes_net(
    pass_net: nn.Module,
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int,
    rules_id: int,
    explore_eps: float = 0.10,
    amp_dtype=None,
    seats: tuple[int, ...] = (0, 1, 2, 3),
) -> torch.Tensor:
    """Select 3-card passes `[B, 4, 3]` for requested `seats` using `PassNetGPU` (compiled-safe)."""
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)
    chosen = torch.zeros((B, 4, 3), device=dev, dtype=torch.long)

    ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else torch.no_grad()
    for seat in seats:
        hand_52, glob_54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pass_dir, match_scores, target_score=target_score, rules_id=rules_id
        )
        with ctx:
            scores = pass_net(hand_52, glob_54, hc13, pass_dir).float()  # [B, 286]
        if explore_eps > 0.0:
            gumbel = -torch.log(-torch.log(torch.rand_like(scores).clamp_(1e-6, 1.0 - 1e-6)))
            noisy = scores + gumbel * 0.04
            use_noisy = (torch.rand(B, device=dev) < explore_eps).unsqueeze(1)
            scores = torch.where(use_noisy, noisy, scores)
        best_tri = scores.argmax(dim=1)
        tri_pos = tb.triples[best_tri]
        chosen[:, seat, :] = hc13.gather(1, tri_pos)
    return chosen


def _try_compile(fn, *, fullgraph: bool = True, dynamic: bool = False, mode: str | None = None, name: str = ""):
    """Compile `fn` with TorchInductor, safely falling back from reduce-overhead -> default -> eager."""
    if mode == "none":
        return fn
    attempts: list[str | None] = [mode] if mode not in (None, "default") else []
    attempts.append(None)
    for m in attempts:
        try:
            kw: dict = {"fullgraph": fullgraph, "dynamic": dynamic}
            if m is not None:
                kw["mode"] = m
            return torch.compile(fn, **kw)
        except Exception as exc:
            tag = f" ({name})" if name else ""
            print(f"[gpu_train] torch.compile{tag} mode={m} failed ({exc}); falling back...", flush=True)
    return fn


def _learner_policy(net, dense, sparse, tactical):
    return net(dense, sparse, tactical, policy_only=True)[0]


def _rollout_policy(net, dense, sparse, tactical):
    """Static-shape rollout policy forward (isolated code object for CUDA Graph capture)."""
    return net(dense, sparse, tactical, policy_only=True)[0]


def _reg_policy(net, dense, sparse, tactical):
    return net(dense, sparse, tactical, policy_only=True)[0]


def _reg_policy_remap(net, dense, sparse, tactical, tok_t):
    s = sparse.clone()
    s[:, 102] = tok_t
    return net(dense, s, tactical, policy_only=True)[0]


def _hist_policy(net, dense, sparse, tactical):
    return net(dense, sparse, tactical, policy_only=True)[0]


def _play_update(net, dense, sparse, tactical, freeze_trunk):
    return net(dense, sparse, tactical, return_aux=True, freeze_trunk=freeze_trunk)


def _sample_and_anchor_core(
    pol_cur: torch.Tensor,
    pol_reg: torch.Tensor | None,
    legal: torch.Tensor,
    is_learner: torch.Tensor,
    t_explore: float,
    use_reg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    act_cur, logp_cur, _ = _sample_categorical_gumbel(pol_cur, legal, temp=t_explore)
    anc_h = (
        _masked_log_softmax(pol_reg, legal, temp=t_explore).masked_fill(~legal, 0.0).half()
        if (use_reg and pol_reg is not None)
        else None
    )
    is_lrn_dec = is_learner & (legal.sum(dim=1) > 1)
    return act_cur, logp_cur, anc_h, is_lrn_dec


def _sample_hist_core(
    pol_h: torch.Tensor,
    legal_h: torch.Tensor,
    is_lrn_h: torch.Tensor,
    act_cur_h: torch.Tensor,
) -> torch.Tensor:
    act_h, _, _ = _sample_categorical_gumbel(pol_h, legal_h, temp=1.0)
    return torch.where(is_lrn_h, act_cur_h, act_h)


def _champ_select_core(
    pol_reg_c: torch.Tensor,
    legal_c: torch.Tensor,
    is_lrn_c: torch.Tensor,
    act_cur_c: torch.Tensor,
) -> torch.Tensor:
    champ_act = pol_reg_c.masked_fill(~legal_c, -torch.inf).argmax(dim=1)
    return torch.where(is_lrn_c, act_cur_c, champ_act)


def _u01_live_core(
    util_table: GPUUtilityTable,
    match_scores: torch.Tensor,
    hand_points: torch.Tensor,
    target_score: int | torch.Tensor,
    rules_id: int,
) -> torch.Tensor:
    return util_table.u01_from_scores(
        match_scores.to(torch.int32) + hand_points.to(torch.int32),
        target_score,
        rules_id,
    )


def _finalize_rollout_gae_core(
    buf_v_oracle: torch.Tensor,
    buf_actor: torch.Tensor,
    u_end: torch.Tensor,
    hearts_taken: torch.Tensor,
    hand_points: torch.Tensor,
    queen_captor: torch.Tensor,
    b_idx: torch.Tensor,
    arange4: torch.Tensor,
    gae_lambda: float,
):
    B = b_idx.shape[0]
    device = b_idx.device
    fut_ret_abs = u_end.unsqueeze(0).expand(52, -1, -1)

    actors_13x4 = buf_actor.view(13, 4, B)
    step_vals = torch.arange(52, device=device, dtype=torch.long).view(13, 4, 1).expand(13, 4, B)
    step_of_seat = torch.empty((13, 4, B), device=device, dtype=torch.long)
    step_of_seat.scatter_(1, actors_13x4, step_vals)

    buf_adv = torch.zeros((52, B), device=device, dtype=torch.float32)
    b_grid = b_idx[None, :].expand(4, B)
    gae = torch.zeros((4, B), device=device, dtype=torch.float32)
    next_v = u_end.t().contiguous()
    for k in range(12, -1, -1):
        st_k = step_of_seat[k]
        v_k = buf_v_oracle[st_k, b_grid]
        delta = next_v - v_k
        gae = delta + gae_lambda * gae
        buf_adv[st_k, b_grid] = gae
        next_v = v_k

    abs_of_rel_all = (buf_actor.unsqueeze(2) + arange4.view(1, 1, 4)) & 3
    buf_oracle_target = fut_ret_abs.gather(2, abs_of_rel_all)
    final_hearts = hearts_taken.to(torch.uint8).unsqueeze(0).expand(52, B, 4)
    final_pts = hand_points.to(torch.uint8).unsqueeze(0).expand(52, B, 4)
    buf_hearts_rel = final_hearts.gather(2, abs_of_rel_all)
    buf_pts_rel = final_pts.gather(2, abs_of_rel_all)
    final_queen = queen_captor.clamp(0, 3)
    buf_queen_rel = (final_queen.unsqueeze(0) - buf_actor) & 3

    moon_rate = (hand_points == 26).any(dim=1).float().mean()
    learner_u = u_end.mean()
    return buf_adv, buf_oracle_target, buf_hearts_rel, buf_pts_rel, buf_queen_rel, moon_rate, learner_u


_CG_MARK_STEP_BEGIN = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)


@torch.no_grad()
def collect_selfplay_rollout(
    play_exec: nn.Module,
    reg_exec: nn.Module,
    hist_exec: nn.Module,
    oracle_exec: nn.Module,
    pass_exec: nn.Module,
    util_table: GPUUtilityTable,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
    run_search: bool = False,
    play_eager: PlayNetGPU | None = None,
    oracle_eager: OracleCriticGPU | None = None,
    belief_eager: BeliefNetGPU | None = None,
    step_core=_step_core,
    policy_forward=_learner_policy,
    champ_pass=None,
    device_metrics=False,
    encode_core=_encode_rollout_step_core,
    heur_core=_heuristic_play_core,
    reg_forward=_reg_policy,
    reg_remap_forward=_reg_policy_remap,
    hist_forward=_hist_policy,
    sample_anchor_core=_sample_and_anchor_core,
    sample_hist_core=_sample_hist_core,
    champ_select_core=_champ_select_core,
    u01_live_core=_u01_live_core,
    finalize_gae_core=_finalize_rollout_gae_core,
    use_cudagraphs: bool = False,
) -> dict[str, torch.Tensor]:
    """Run `cfg.batch_games` full 52-card Hearts hands on GPU with:
    - Stratified contiguous league cohorts (only runs hist/heuristic on their slices!)
    - Single-pass compiled `encode_rollout_step_gpu` + 12x smaller `tac_bits` buffer
    - Trick-cached `u_live_abs` (12 DP lookups per hand instead of 52)
    - Optional CUDA-Graph-friendly static-shape rollout cores (zero CPU-GPU syncs)
    - Frozen legal policy distributions for the differentiable KL in PPO
    - Batched 528-dim PerfectDou Oracle Critic inference + exact four-seat WTA return targets
    - Optional KataGo Playout Cap Randomization + Gumbel MuZero ExIt search targets
    """
    B = cfg.batch_games
    tb = _EnvTables.get(device)
    b_idx = tb.get_b_idx(B)

    pre_hands, pass_dir, match_scores = deal_hands_gpu(
        B, device, rules_id=cfg.rules_id, target_score=cfg.target_score
    )
    chosen_passes = choose_passes_net(
        pass_exec, pre_hands, pass_dir, match_scores, cfg.target_score, cfg.rules_id,
        explore_eps=0.15, amp_dtype=amp_dtype,
    )
    n_self = round(B * cfg.league_self_frac)
    hist_start = n_self
    hist_end = min(B, n_self + round(B * cfg.league_hist_frac))
    n_hist = hist_end - hist_start
    hist_slice = slice(hist_start, hist_end)
    champ_end = min(B, hist_end + round(B * cfg.league_champ_frac))
    champ_slice = slice(hist_end, champ_end)
    human_start = max(champ_end, B - round(B * cfg.league_human_frac))
    human_slice = slice(human_start, B)
    learner_seat = torch.randint(0, 4, (B,), device=device)
    is_self_game = b_idx < n_self
    if champ_end > hist_end and champ_pass is not None:
        passes = choose_passes_net(champ_pass, pre_hands[champ_slice], pass_dir[champ_slice],
                                   match_scores[champ_slice], cfg.target_score,
                                   getattr(champ_pass, "ihbn_rules_id", cfg.rules_id), explore_eps=0)
        hero = learner_seat[champ_slice, None] == tb.arange4
        chosen_passes[champ_slice] = torch.where(hero[:, :, None], chosen_passes[champ_slice], passes)
    if human_start < B:
        hero = learner_seat[human_slice, None] == tb.arange4
        chosen_passes[human_slice] = torch.where(hero[:, :, None], chosen_passes[human_slice],
                                                  human_meta_pass_gpu(pre_hands[human_slice]))
    state = apply_passes_gpu(
        pre_hands, pass_dir, chosen_passes, match_scores,
        rules_id=cfg.rules_id, target_score=cfg.target_score,
    )
    # Precompute hand-invariant Oracle DP baselines ONCE per hand (52x faster than per-step!)
    pass_features = oracle_pass_features(state)
    precomputed_u = precompute_oracle_hand_baselines(
        state.match_scores, util_table, target_score=cfg.target_score, rules_id=cfg.rules_id
    )
    # hand_points only changes at trick boundaries -> update u_live_buf 12x per hand instead of 52x!
    u_live_buf = precomputed_u[0].clone()

    # Compact GPU trajectory buffers [52, B, ...] (tac_bits is 12x smaller than fp16 tactical!)
    oracle_buf_dtype = amp_dtype if amp_dtype is not None else torch.float16
    sparse_dtype = torch.int32 if device.type == "cuda" else torch.long
    tactical_dtype = amp_dtype if amp_dtype is not None else torch.float32

    buf_dense = torch.empty((52, B, 208), device=device, dtype=torch.uint8)
    buf_sparse = torch.empty((52, B, 106), device=device, dtype=torch.int16)
    buf_tac_bits = torch.empty((52, B, 52), device=device, dtype=torch.int32)
    buf_oracle_x = torch.empty((52, B, ORACLE_DIM), device=device, dtype=oracle_buf_dtype)
    buf_action = torch.empty((52, B), device=device, dtype=torch.long)
    buf_actor = torch.empty((52, B), device=device, dtype=torch.long)
    buf_is_learner = torch.empty((52, B), device=device, dtype=torch.bool)
    buf_logp_old = torch.empty((52, B), device=device, dtype=torch.float32)
    # Anchor distribution is fixed throughout PPO epochs. Store it once at collection.
    anchor_logp = torch.empty((52, B, 52), device=device, dtype=torch.float16) if cfg.rnad_eta else None

    # Outcome context buffers for 149-dim value NLL
    buf_ctx_h = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
    buf_ctx_th = torch.empty((52, B), device=device, dtype=torch.uint8)
    buf_ctx_cw = torch.empty((52, B, 4), device=device, dtype=torch.bool)
    buf_ctx_qc = torch.empty((52, B), device=device, dtype=torch.int8)
    buf_ctx_qb = torch.empty((52, B), device=device, dtype=torch.bool)

    # True unseen owner labels & domain mask for KataGo aux & Sinkhorn BeliefNet
    buf_owner = torch.empty((52, B, 52), device=device, dtype=torch.int8)
    buf_dom_mask = torch.empty((52, B, 52), device=device, dtype=torch.uint8)

    # Search-distilled (ExIt) targets (allocated ONLY when run_search=True!)
    buf_pi_search = torch.zeros((52, B, 52), device=device, dtype=torch.float16) if run_search else None
    buf_has_search = torch.zeros((52, B), device=device, dtype=torch.bool) if run_search else None
    search_cfg = (
        GumbelSearchConfig(
            m=cfg.search_m,
            worlds=cfg.search_worlds,
            horizon=cfg.search_horizon,
            value_samples=cfg.search_value_samples,
            determinize=cfg.search_determinize,
            improved_sharpen=cfg.search_sharpen,
            root_value=False,
            target_score=cfg.target_score,
            rules_id=cfg.rules_id,
        )
        if run_search
        else None
    )

    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )
    use_reg = cfg.rnad_eta > 0.0
    need_reg_pol = use_reg or (champ_end > hist_end)
    t_explore = max(1e-4, float(cfg.explore_temp))

    opponent_views = []
    for start, stop, human in ((champ_end, human_start, False), (human_start, B, True)):
        if stop > start:
            sl = slice(start, stop)
            opponent_views.append((sl, state.batch_view(sl), human))

    reg_rid = getattr(_unwrap_mod(reg_exec), "ihbn_rules_id", None)
    reg_remap_tok: torch.Tensor | None = None
    if reg_rid is not None and int(reg_rid) != int(state.rules_id):
        rid_i = int(reg_rid)
        reg_remap_tok = (tb.global_base_offsets[50] + (0 if rid_i == 3 else rid_i)).to(sparse_dtype)

    mark_cg = _CG_MARK_STEP_BEGIN if (use_cudagraphs and _CG_MARK_STEP_BEGIN is not None) else None
    target_u01 = state.target_score if state.rules_id == 2 else tb.get_target_tensors(state.target_score)[2]

    for step in range(52):
        if mark_cg is not None:
            mark_cg()
        if step > 0 and (step & 3) == 0:
            u_live_buf.copy_(
                u01_live_core(util_table, state.match_scores, state.hand_points, target_u01, state.rules_id)
            )
        actor = state.current_actor
        forced = step == 0 or step >= 48
        is_learner = is_self_game | (actor == learner_seat)
        legal, dense_208, sparse_106, tactical_24, tac_bits, oracle_x, octx, owner_lbl, dom_val = encode_rollout_step_gpu(
            state,
            tactical_dtype=tactical_dtype,
            return_tactical_bits=True,
            unpack_tactical=not forced,
            util_table=util_table,
            precomputed_u=precomputed_u,
            pass_features=pass_features,
            u_live_abs=u_live_buf,
            oracle_dtype=oracle_buf_dtype,
            sparse_dtype=sparse_dtype,
            core=encode_core,
        )

        if forced:
            # A singleton softmax has log probability zero. Consume the original
            # Gumbel draws so later stochastic decisions and permutations replay.
            torch.rand((B, 52), dtype=torch.float32, device=device)
            if n_hist:
                torch.rand((n_hist, 52), dtype=torch.float32, device=device)
            buf_action[step].copy_(legal.long().argmax(1))
            buf_logp_old[step].zero_()
            buf_is_learner[step].zero_()
            if use_reg:
                anchor_logp[step].zero_()
        else:
            with ac_ctx:
                pol_cur = policy_forward(play_exec, dense_208, sparse_106, tactical_24)
                if need_reg_pol:
                    if reg_remap_tok is not None:
                        pol_reg = reg_remap_forward(reg_exec, dense_208, sparse_106, tactical_24, reg_remap_tok)
                    else:
                        pol_reg = reg_forward(reg_exec, dense_208, sparse_106, tactical_24)
                else:
                    pol_reg = None

            act_cur, logp_cur, anc_h, is_lrn_dec = sample_anchor_core(
                pol_cur, pol_reg, legal, is_learner, t_explore, use_reg
            )
            buf_action[step].copy_(act_cur)
            buf_logp_old[step].copy_(logp_cur)
            buf_is_learner[step].copy_(is_lrn_dec)
            if use_reg and anc_h is not None:
                anchor_logp[step].copy_(anc_h)

            # Run hist_exec ONLY on its contiguous league slice
            if n_hist > 0:
                with ac_ctx:
                    pol_h = hist_forward(
                        hist_exec, dense_208[hist_slice], sparse_106[hist_slice], tactical_24[hist_slice]
                    )
                act_h_m = sample_hist_core(pol_h, legal[hist_slice], is_learner[hist_slice], act_cur[hist_slice])
                buf_action[step, hist_slice].copy_(act_h_m)

            if champ_end > hist_end:
                act_c_m = champ_select_core(
                    pol_reg[champ_slice], legal[champ_slice], is_learner[champ_slice], act_cur[champ_slice]
                )
                buf_action[step, champ_slice].copy_(act_c_m)

            for sl, view, human in opponent_views:
                view.step_idx = step
                other = heuristic_play_gpu(view, legal[sl], human_meta=human, core=heur_core)
                buf_action[step, sl].copy_(torch.where(is_learner[sl], act_cur[sl], other))

        # Optional KataGo Playout Cap Randomization + Gumbel MuZero root search (uses eager nets!)
        if run_search and not forced:
            pcr = playout_cap_subset_search_gpu(
                state,
                play_eager if play_eager is not None else _unwrap_mod(play_exec),
                util_table,
                search_cfg,
                p_search=cfg.p_search,
                eligible=is_learner,
                belief_net=belief_eager,
                prior=(legal, pol_cur, None),
                oracle_net=oracle_eager if oracle_eager is not None else _unwrap_mod(oracle_exec),
                amp_dtype=amp_dtype, collect_stats=False,
            )
            if pcr.search is not None:
                buf_pi_search[step].index_copy_(0, pcr.idx, pcr.search.pi_improved.half())
            buf_has_search[step] = pcr.selected

        buf_dense[step] = dense_208
        buf_sparse[step] = sparse_106
        buf_tac_bits[step] = tac_bits
        buf_oracle_x[step] = oracle_x
        buf_actor[step] = actor

        buf_ctx_h[step] = octx["h"]
        buf_ctx_th[step] = octx["table_hearts"]
        buf_ctx_cw[step] = octx["candidate_w"]
        buf_ctx_qc[step] = octx["queen_completed"]
        buf_ctx_qb[step] = octx["queen_bundled"]
        buf_owner[step] = owner_lbl
        buf_dom_mask[step] = dom_val

        step_gpu(state, buf_action[step], core=step_core)

    # Batched frozen Oracle Critic inference in large static chunks (4 chunks for B<=16384, 13 for B>16384)
    buf_v_oracle = torch.empty((52, B), device=device, dtype=torch.float32)
    c_step = 13 if B <= 16384 else 4
    for c0 in range(0, 52, c_step):
        x_chunk = buf_oracle_x[c0 : c0 + c_step].reshape(-1, ORACLE_DIM)
        with ac_ctx:
            v_chunk = oracle_exec(x_chunk if amp_dtype is not None else x_chunk.float()).float()
        buf_v_oracle[c0 : c0 + c_step] = v_chunk[:, 0].view(c_step, B)

    # Exact terminal PlayOK75 / CardGames100 utilities [B, 4]
    u_end = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=cfg.target_score, rules_id=cfg.rules_id
    )  # [B, 4] float32 in [0, 1]

    buf_adv, buf_oracle_target, buf_hearts_rel, buf_pts_rel, buf_queen_rel, moon_rate, learner_u = finalize_gae_core(
        buf_v_oracle,
        buf_actor,
        u_end,
        state.hearts_taken,
        state.hand_points,
        state.queen_captor,
        b_idx,
        tb.arange4,
        float(cfg.gae_lambda),
    )

    if not device_metrics:
        moon_rate, learner_u = torch.stack((moon_rate, learner_u)).tolist()

    out = {
        "dense": buf_dense.reshape(-1, 208),
        "sparse": buf_sparse.reshape(-1, 106),
        "tac_bits": buf_tac_bits.reshape(-1, 52),
        "oracle_x": buf_oracle_x.reshape(-1, ORACLE_DIM),
        "action": buf_action.reshape(-1),
        "is_learner": buf_is_learner.reshape(-1),
        "logp_old": buf_logp_old.reshape(-1),
        "adv": buf_adv.reshape(-1),
        "oracle_target": buf_oracle_target.reshape(-1, 4),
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
    if anchor_logp is not None:
        out["anchor_logp"] = anchor_logp.reshape(-1, 52)
    if run_search:
        out["pi_search"] = buf_pi_search.reshape(-1, 52)
        out["has_search"] = buf_has_search.reshape(-1)
    return out


def belief_constrained_loss_gpu(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
) -> torch.Tensor:
    """Fast domain-constrained per-card belief CE with 3x Q♠ weight (used for PlayNet aux head)."""
    logits = logits_156.float().view(-1, 52, 3)
    dom = dom_mask.long()
    allowed = torch.stack([(dom & 1) != 0, (dom & 2) != 0, (dom & 4) != 0], dim=2)
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    masked_logits = logits.masked_fill(~allowed, -1e9)
    log_p = F.log_softmax(masked_logits, dim=2)
    own_safe = owner.long().clamp(0, 2)
    nll = -log_p.gather(2, own_safe.unsqueeze(2)).squeeze(2)
    w = torch.ones((1, 52), device=logits.device, dtype=torch.float32)
    w[0, QS_INDEX] = 3.0
    w_free = free.float() * w
    return (nll * w_free).sum() / w_free.sum().clamp_min(1.0)


def _prepare_mb_core(
    dense_u8: torch.Tensor,
    sparse_i16: torch.Tensor,
    tac_bits: torch.Tensor,
    oracle_x: torch.Tensor,
    action: torch.Tensor,
    anchor_logp_mb: torch.Tensor | None,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    sparse_dtype: torch.dtype,
    tac_dtype: torch.dtype,
    oracle_in_dtype: torch.dtype,
    cd_aug: bool,
    tb: _EnvTables,
):
    """Fused minibatch cast + unpack + optional zero-cost C<->D suit-isomorphism augmentation (trick_idx >= 1)."""
    applied_swap: torch.Tensor | None = None
    if cd_aug:
        swap_mask = torch.rand((dense_u8.shape[0],), device=dense_u8.device) < 0.5
        applied_swap = swap_mask & (sparse_i16[:, 97] > tb.trick_idx_sparse_base)
        (
            dense_u8,
            sparse_i16,
            tac_bits,
            oracle_x,
            action,
            anchor_logp_mb,
            _,
            owner,
            dom_mask,
        ) = swap_cd_obs_gpu(
            dense_u8,
            sparse_i16,
            tac_bits,
            oracle_x=oracle_x,
            action=action,
            anchor_logp=anchor_logp_mb,
            pi_search=None,
            owner=owner,
            dom_mask=dom_mask,
            mask=applied_swap,
            enforce_post_trick0=False,
            tb=tb,
        )
    dense = dense_u8.float()
    sparse = sparse_i16.to(sparse_dtype)
    tactical = unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=tac_dtype)
    legal = dense_u8[:, 156:208] != 0
    oracle_x_out = oracle_x if oracle_x.dtype == oracle_in_dtype else oracle_x.to(oracle_in_dtype)
    return dense, sparse, tactical, legal, oracle_x_out, action, anchor_logp_mb, owner, dom_mask, applied_swap


def _exit_kl_core(
    pi_search_mb: torch.Tensor,
    pol_logits: torch.Tensor,
    legal: torch.Tensor,
    has_search_mb: torch.Tensor,
    is_lrn: torch.Tensor,
    applied_swap: torch.Tensor | None,
    tb: _EnvTables,
) -> torch.Tensor:
    """Standalone ExIt distillation KL core (keeps _prepare_mb_core & _play_loss_core invariant across search iters)."""
    if applied_swap is not None:
        pi_search_mb = torch.where(applied_swap[:, None], pi_search_mb[:, tb.cd_card_perm], pi_search_mb)
    has_s = has_search_mb.float() * is_lrn
    kl_per = policy_distill_kl(pi_search_mb.float(), pol_logits.float(), legal)
    return (kl_per * has_s).sum() / has_s.sum().clamp_min(1.0)


def _play_loss_core(
    pol_logits: torch.Tensor,
    val_logits: torch.Tensor,
    aux_own: torch.Tensor,
    aux_pts: torch.Tensor,
    aux_qs: torch.Tensor,
    aux_moon: torch.Tensor,
    legal: torch.Tensor,
    action: torch.Tensor,
    is_lrn: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    ctx_h: torch.Tensor,
    ctx_th: torch.Tensor,
    ctx_cw: torch.Tensor,
    ctx_qc: torch.Tensor,
    ctx_qb: torch.Tensor,
    hearts_rel: torch.Tensor,
    pts_rel: torch.Tensor,
    queen_rel: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    anchor_logp_mb: torch.Tensor | None,
    value_loss_fn: ValueLossGPU,
    t_explore: float,
    clip_eps: float,
    rnad_eta: float,
    anchor_kl_target: float,
    entropy_coef: float,
    value_coef: float,
    value_event_coef: float,
    aux_coef: float,
    policy_active: bool,
):
    """Fused PlayNet PPO + Anchor KL + ValueLossGPU + KataGo Aux loss (invariant across search/non-search iters)."""
    log_probs = _masked_log_softmax(pol_logits, legal, temp=t_explore)
    probs = log_probs.exp().masked_fill(~legal, 0.0)
    logp_new = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)

    ratio = torch.exp((logp_new - logp_old).clamp(-10.0, 10.0))
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    lrn_denom = is_lrn.sum().clamp_min(1.0)
    pol_loss = -(torch.minimum(surr1, surr2) * is_lrn).sum() / lrn_denom

    multi_legal = (legal.sum(dim=1) > 1).float() * is_lrn
    ent_per = -(probs * log_probs.clamp_min(-100.0)).sum(dim=1)
    entropy = (ent_per * multi_legal).sum() / multi_legal.sum().clamp_min(1.0)

    use_ev = value_event_coef > 0.0
    value_result = value_loss_fn(
        val_logits,
        h=ctx_h.float(),
        table_hearts=ctx_th.float(),
        candidate_w=ctx_cw,
        queen_completed=ctx_qc.long(),
        queen_bundled=ctx_qb,
        target_hearts=hearts_rel,
        target_queen=queen_rel,
        return_event_brier=use_ev,
    )
    if use_ev:
        nll, event_brier = value_result
        val_loss = nll.mean() + value_event_coef * event_brier.mean()
        ev_mean = event_brier.detach().mean()
    else:
        nll = value_result
        val_loss = nll.mean()
        ev_mean = nll.new_zeros(())

    aux_own_loss = belief_constrained_loss_gpu(aux_own.reshape(-1, 156), owner, dom_mask)
    aux_pts_loss = F.smooth_l1_loss(aux_pts.float(), pts_rel * (1.0 / 26.0))
    aux_qs_loss = F.cross_entropy(aux_qs.float(), queen_rel)
    is_moon = (pts_rel == 26.0).any(dim=1)
    moon_nll_s = (nll.detach() * is_moon).sum()
    normal_nll_s = (nll.detach() * (~is_moon)).sum()
    moon_cnt = is_moon.sum().float()
    moon_cls = torch.where(is_moon, pts_rel.argmax(dim=1) + 1, torch.zeros_like(queen_rel))
    aux_moon_loss = F.cross_entropy(aux_moon.float(), moon_cls)
    aux_loss = aux_own_loss + aux_pts_loss + 0.5 * aux_qs_loss + 0.5 * aux_moon_loss

    if policy_active and rnad_eta > 0.0 and anchor_logp_mb is not None:
        anchor = _masked_log_softmax(anchor_logp_mb, legal)
        kl = ((probs * (log_probs - anchor)).sum(dim=1) * is_lrn).sum() / lrn_denom
    else:
        kl = pol_logits.new_zeros(())

    if policy_active:
        total_play_loss = (
            pol_loss + rnad_eta * kl + F.relu(kl - anchor_kl_target).square()
            - entropy_coef * entropy
            + value_coef * val_loss
            + aux_coef * aux_loss
        )
    else:
        total_play_loss = value_coef * val_loss + aux_coef * aux_loss

    return (
        total_play_loss,
        pol_loss.detach(),
        nll.detach().mean(),
        aux_loss.detach(),
        entropy.detach(),
        kl.detach(),
        ev_mean,
        moon_nll_s,
        normal_nll_s,
        moon_cnt,
    )


def _sinkhorn_init_core(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
):
    logits = logits_156.float().view(-1, 52, 3)
    d = dom_mask.long()
    allowed = torch.stack([(d & 1) != 0, (d & 2) != 0, (d & 4) != 0], dim=2)
    owner_d = owner.long()
    free = (owner_d >= 0) & (allowed.sum(dim=2) >= 2)
    own_pos = owner_d.clamp_min(0)
    c0 = ((own_pos == 0) & free).sum(dim=1)
    c1 = ((own_pos == 1) & free).sum(dim=1)
    c2 = ((own_pos == 2) & free).sum(dim=1)
    c = torch.stack([c0, c1, c2], dim=1).float()

    allowed_free = allowed & free[:, :, None]
    allowed_eff = allowed_free & (c[:, None, :] > 0.0)
    free_rows = allowed_eff.any(dim=2)
    active = free_rows.any(dim=1)
    n_free = free_rows.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    lam = torch.where(c > 0.0, torch.log((c / n_free).clamp_min(1e-12)), -20.0)
    row_weights = free_rows[:, :, None].float()
    live = (c > 0.0).float()
    live_count = live.sum(dim=1, keepdim=True).clamp_min(1.0)
    return logits, allowed_eff, row_weights, c, active, live, live_count, free, owner_d, lam


def _sinkhorn_step2_core(
    logits: torch.Tensor,
    lam: torch.Tensor,
    allowed_eff: torch.Tensor,
    row_weights: torch.Tensor,
    c: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Two fused multiplicative Sinkhorn dual updates (exact mirror of gpu_belief_dp.sinkhorn_marginals)."""
    for _ in range(2):
        adj = torch.where(allowed_eff, logits + lam[:, None, :], -1e9)
        log_p = adj - torch.logsumexp(adj, dim=2, keepdim=True)
        p = torch.exp(log_p) * row_weights
        col = p.sum(dim=1)
        step = torch.log((c / col.clamp_min(1e-12)).clamp_min(1e-12))
        step = torch.where(c > 0.0, step, 0.0).clamp(-10.0, 10.0)
        lam = (lam + torch.where(active[:, None], step, 0.0)).clamp(-20.0, 20.0)
    return lam


def _newton_step_core(
    logits: torch.Tensor,
    lam: torch.Tensor,
    allowed_eff: torch.Tensor,
    row_weights: torch.Tensor,
    c: torch.Tensor,
    active: torch.Tensor,
    live: torch.Tensor,
    live_count: torch.Tensor,
) -> torch.Tensor:
    """One fused 3x3 symmetric Newton dual update (zero einsum/diag_embed; exact mirror of sinkhorn_marginals)."""
    adj = torch.where(allowed_eff, logits + lam[:, None, :], -1e9)
    p = torch.softmax(adj, dim=2) * row_weights
    p0, p1, p2 = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    c0, c1, c2 = p0.sum(dim=1), p1.sum(dim=1), p2.sum(dim=1)
    g0, g1, g2 = c0 - c[:, 0], c1 - c[:, 1], c2 - c[:, 2]
    gmax = torch.maximum(torch.maximum(g0.abs(), g1.abs()), g2.abs()).clamp_min(1.0)
    damp = 1e-6 + 1e-2 * gmax
    # Symmetric 3x3 covariance Hessian H = diag(col) - P^T P + damp * I
    a = c0 - (p0 * p0).sum(dim=1) + damp
    bb = -(p0 * p1).sum(dim=1)
    cc = -(p0 * p2).sum(dim=1)
    e = c1 - (p1 * p1).sum(dim=1) + damp
    f = -(p1 * p2).sum(dim=1)
    i = c2 - (p2 * p2).sum(dim=1) + damp
    # Explicit symmetric 3x3 adjugate solve H * step = -g
    A11 = e * i - f * f
    A12 = cc * f - bb * i
    A13 = bb * f - cc * e
    A22 = a * i - cc * cc
    A23 = cc * bb - a * f
    A33 = a * e - bb * bb
    det = (a * A11 + bb * A12 + cc * A13).clamp_min(1e-18)
    s0 = -(A11 * g0 + A12 * g1 + A13 * g2) / det
    s1 = -(A12 * g0 + A22 * g1 + A23 * g2) / det
    s2 = -(A13 * g0 + A23 * g1 + A33 * g2) / det
    step = torch.stack([s0, s1, s2], dim=1)
    step = (step - (step * live).sum(dim=1, keepdim=True) / live_count) * live
    step = step.clamp(-5.0, 5.0)
    return (lam + torch.where(active[:, None], step, 0.0)).clamp(-20.0, 20.0)


def _sinkhorn_loss_tail_core(
    logits: torch.Tensor,
    lam: torch.Tensor,
    allowed_eff: torch.Tensor,
    row_weights: torch.Tensor,
    free: torch.Tensor,
    owner_d: torch.Tensor,
) -> torch.Tensor:
    adj = torch.where(allowed_eff, logits + lam[:, None, :], -1e9)
    log_p_raw = adj - torch.logsumexp(adj, dim=2, keepdim=True)
    p = torch.where(allowed_eff, torch.exp(log_p_raw) * row_weights, 0.0)
    own_safe = owner_d.clamp(0, 2)
    log_p = torch.log(p.clamp_min(1e-12))
    nll_cell = -log_p.gather(2, own_safe.unsqueeze(2)).squeeze(2)
    w = torch.ones((1, 52), device=logits.device, dtype=torch.float32)
    w[0, QS_INDEX] = 1.5
    w_free = free.float() * w
    nll = (nll_cell * w_free).sum() / w_free.sum().clamp_min(1.0)
    qs_free = free[:, QS_INDEX]
    p_qs = p[:, QS_INDEX]
    truth_prob = p_qs.gather(1, own_safe[:, QS_INDEX, None]).squeeze(1)
    brier = 1.0 + p_qs.square().sum(dim=1) - 2.0 * truth_prob
    qs_brier = (brier * qs_free).sum() / qs_free.sum().clamp_min(1)
    return nll + 0.15 * qs_brier


class _SinkhornBeliefLossRunner:
    """Fast per-step compiled Sinkhorn+Newton belief loss (exact parity, ~2s compile instead of >5m)."""

    def __init__(self, compile_fn=None):
        wrap = (lambda fn, name: fn) if compile_fn is None else compile_fn
        self.init_core = wrap(_sinkhorn_init_core, "sinkhorn_init")
        self.sink_step2 = wrap(_sinkhorn_step2_core, "sinkhorn_step2")
        self.newton_step = wrap(_newton_step_core, "sinkhorn_newton")
        self.tail_core = wrap(_sinkhorn_loss_tail_core, "sinkhorn_tail")

    def __call__(self, bel_logits: torch.Tensor, owner: torch.Tensor, dom_mask: torch.Tensor) -> torch.Tensor:
        logits, allowed_eff, row_weights, c, active, live, live_count, free, owner_d, lam = self.init_core(
            bel_logits, owner, dom_mask
        )
        for _ in range(4):  # 4 * 2 = 8 Sinkhorn steps
            lam = self.sink_step2(logits, lam, allowed_eff, row_weights, c, active)
        for _ in range(5):  # 5 Newton steps
            lam = self.newton_step(logits, lam, allowed_eff, row_weights, c, active, live, live_count)
        return self.tail_core(logits, lam, allowed_eff, row_weights, free, owner_d)


def _sinkhorn_belief_loss_core(
    bel_logits: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
) -> torch.Tensor:
    loss, _ = sinkhorn_belief_loss_gpu(
        bel_logits, owner, dom_mask,
        num_iters=8, newton_steps=5, qs_weight=1.5, brier_weight=0.15, diagnostics=False,
    )
    return loss


_OOM_ERRORS = (getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError), torch.cuda.OutOfMemoryError)


def train_play_and_belief_step(
    play_exec: nn.Module,
    oracle_exec: nn.Module,
    belief_exec: nn.Module,
    value_loss_fn: ValueLossGPU,
    opt_play: torch.optim.Optimizer,
    opt_oracle: torch.optim.Optimizer,
    opt_belief: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
    policy_active: bool = True,
    update_forward=_play_update,
    device_metrics=False,
    prepare_mb_core=_prepare_mb_core,
    play_loss_core=_play_loss_core,
    exit_kl_core=_exit_kl_core,
    belief_loss_core=None,
) -> dict[str, float]:
    """Run anchored PPO + ExIt + Value NLL + KataGo Aux + Oracle Critic + Sinkhorn Belief.

    Supports compiled fused loss/prep cores, zero-cost C<->D suit-isomorphism augmentation
    (strictly post-trick-0), and OOM-safe automatic microbatch gradient accumulation.
    """
    N = rollout["action"].shape[0]
    mb = min(cfg.minibatch_size, N)
    micro_mb = mb
    tb = _EnvTables.get(device)
    t_explore = max(1e-4, float(cfg.explore_temp))

    # Static-shape weighted advantage normalization across learner transitions (zero CUDA sync!)
    is_lrn_all = rollout["is_learner"]
    lrn_f = is_lrn_all.float()
    adv_all = rollout["adv"]
    lrn_cnt = lrn_f.sum().clamp_min(1.0)
    adv_mean = (adv_all * lrn_f).sum() / lrn_cnt
    adv_var = (((adv_all - adv_mean) ** 2) * lrn_f).sum() / lrn_cnt
    adv_norm = (adv_all - adv_mean) / adv_var.clamp_min(1e-10).sqrt()

    anchor_logp_buf = rollout.get("anchor_logp")
    has_search_buf = rollout.get("has_search")
    pi_search_buf = rollout.get("pi_search")
    sparse_dtype = torch.int32 if device.type == "cuda" else torch.long
    tac_dtype = amp_dtype if amp_dtype is not None else torch.float32
    oracle_in_dtype = amp_dtype if amp_dtype is not None else torch.float32
    cd_aug = bool(cfg.cd_symmetry_aug)

    if belief_loss_core is None:
        belief_loss_core = _sinkhorn_belief_loss_core if cfg.use_sinkhorn_belief else belief_constrained_loss_gpu

    # Accumulate all scalar metrics on device -> ONE sync at the end!
    acc_pol = torch.zeros((), device=device, dtype=torch.float32)
    acc_val = torch.zeros((), device=device, dtype=torch.float32)
    moon_nll_sum = torch.zeros((), device=device)
    moon_count = torch.zeros((), device=device)
    normal_nll_sum = torch.zeros((), device=device)
    acc_events = torch.zeros((), device=device)
    acc_aux = torch.zeros((), device=device, dtype=torch.float32)
    acc_ent = torch.zeros((), device=device, dtype=torch.float32)
    acc_orc = torch.zeros((), device=device, dtype=torch.float32)
    acc_bel = torch.zeros((), device=device, dtype=torch.float32)
    acc_exit = torch.zeros((), device=device, dtype=torch.float32)
    acc_kl = torch.zeros((), device=device)
    n_steps = 0
    n_bel_steps = 0

    ac_ctx_fn = (
        (lambda: torch.amp.autocast(device_type=device.type, dtype=amp_dtype))
        if amp_dtype is not None
        else (lambda: torch.enable_grad())
    )
    use_ev = bool(cfg.value_event_coef)

    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(N, device=device)
        do_bel = (_epoch == 0) and (cfg.lr_belief > 0)
        for start in range(0, N, mb):
            idx = perm[start : start + mb]
            M = int(idx.shape[0])

            while True:
                opt_play.zero_grad(set_to_none=True)
                opt_oracle.zero_grad(set_to_none=True)
                if do_bel:
                    opt_belief.zero_grad(set_to_none=True)

                mb_pol = torch.zeros((), device=device, dtype=torch.float32)
                mb_val = torch.zeros((), device=device, dtype=torch.float32)
                mb_aux = torch.zeros((), device=device, dtype=torch.float32)
                mb_ent = torch.zeros((), device=device, dtype=torch.float32)
                mb_orc = torch.zeros((), device=device, dtype=torch.float32)
                mb_bel = torch.zeros((), device=device, dtype=torch.float32)
                mb_exit = torch.zeros((), device=device, dtype=torch.float32)
                mb_kl = torch.zeros((), device=device, dtype=torch.float32)
                mb_ev = torch.zeros((), device=device, dtype=torch.float32)
                mb_moon_nll = torch.zeros((), device=device, dtype=torch.float32)
                mb_norm_nll = torch.zeros((), device=device, dtype=torch.float32)
                mb_moon_cnt = torch.zeros((), device=device, dtype=torch.float32)

                try:
                    for s0 in range(0, M, micro_mb):
                        sub_idx = idx[s0 : s0 + micro_mb]
                        sub_m = int(sub_idx.shape[0])
                        w = sub_m / M

                        (
                            dense, sparse, tactical, legal, oracle_x,
                            action, anc_mb, owner, dom_mask, applied_swap,
                        ) = prepare_mb_core(
                            rollout["dense"][sub_idx],
                            rollout["sparse"][sub_idx],
                            rollout["tac_bits"][sub_idx],
                            rollout["oracle_x"][sub_idx],
                            rollout["action"][sub_idx],
                            anchor_logp_buf[sub_idx] if anchor_logp_buf is not None else None,
                            rollout["owner"][sub_idx],
                            rollout["dom_mask"][sub_idx],
                            sparse_dtype,
                            tac_dtype,
                            oracle_in_dtype,
                            cd_aug,
                            tb,
                        )

                        is_lrn = is_lrn_all[sub_idx].float()
                        logp_old = rollout["logp_old"][sub_idx]
                        adv = adv_norm[sub_idx]
                        oracle_target = rollout["oracle_target"][sub_idx]
                        hearts_rel = rollout["hearts_rel"][sub_idx].float()
                        pts_rel = rollout["pts_rel"][sub_idx].float()
                        queen_rel = rollout["queen_rel"][sub_idx]

                        # ---- 1. PlayNet (Anchored PPO + ExIt + 149-dim Value NLL + KataGo Aux) ----
                        with ac_ctx_fn():
                            pol_logits, val_logits, aux = update_forward(
                                play_exec, dense, sparse, tactical, not policy_active
                            )
                        (
                            total_play_loss, pol_l, val_l, aux_l, ent_l,
                            kl_l, ev_l, moon_s, norm_s, moon_c,
                        ) = play_loss_core(
                            pol_logits, val_logits,
                            aux["ownership"], aux["points"], aux["qs"], aux["moon"],
                            legal, action, is_lrn, logp_old, adv,
                            rollout["ctx_h"][sub_idx], rollout["ctx_th"][sub_idx],
                            rollout["ctx_cw"][sub_idx], rollout["ctx_qc"][sub_idx],
                            rollout["ctx_qb"][sub_idx],
                            hearts_rel, pts_rel, queen_rel, owner, dom_mask,
                            anc_mb,
                            value_loss_fn,
                            t_explore, float(cfg.clip_eps), float(cfg.rnad_eta),
                            float(cfg.anchor_kl_target), float(cfg.entropy_coef),
                            float(cfg.value_coef), float(cfg.value_event_coef),
                            float(cfg.aux_coef),
                            policy_active,
                        )
                        if policy_active and has_search_buf is not None and pi_search_buf is not None:
                            exit_kl = exit_kl_core(
                                pi_search_buf[sub_idx], pol_logits, legal,
                                has_search_buf[sub_idx], is_lrn, applied_swap, tb,
                            )
                            total_play_loss = total_play_loss + float(cfg.search_coef) * exit_kl
                            exit_l = exit_kl.detach()
                        else:
                            exit_l = pol_logits.new_zeros(())
                        (total_play_loss if sub_m == M else total_play_loss * w).backward()
                        del pol_logits, val_logits, aux, total_play_loss, tactical, legal, applied_swap

                        # ---- 2. PerfectDou Oracle Critic (four-seat terminal utility MSE) ----
                        with ac_ctx_fn():
                            v_pred = oracle_exec(oracle_x)
                        orc_loss = F.mse_loss(v_pred.float(), oracle_target)
                        (orc_loss if sub_m == M else orc_loss * w).backward()
                        orc_l = orc_loss.detach()
                        del v_pred, orc_loss, oracle_x

                        # ---- 3. Live Capacity-Constrained Sinkhorn BeliefNet (epoch 0 only) ----
                        if do_bel:
                            with ac_ctx_fn():
                                bel_logits = belief_exec(dense, sparse)
                            bel_loss = belief_loss_core(bel_logits, owner, dom_mask)
                            (bel_loss if sub_m == M else bel_loss * w).backward()
                            bel_l = bel_loss.detach()
                            del bel_logits, bel_loss
                            mb_bel = mb_bel + (bel_l if sub_m == M else bel_l * w)

                        del dense, sparse, owner, dom_mask

                        if sub_m == M:
                            mb_pol, mb_val, mb_aux, mb_ent = pol_l, val_l, aux_l, ent_l
                            mb_exit, mb_kl, mb_ev, mb_orc = exit_l, kl_l, ev_l, orc_l
                            mb_moon_nll, mb_norm_nll, mb_moon_cnt = moon_s, norm_s, moon_c
                        else:
                            mb_pol = mb_pol + pol_l * w
                            mb_val = mb_val + val_l * w
                            mb_aux = mb_aux + aux_l * w
                            mb_ent = mb_ent + ent_l * w
                            mb_exit = mb_exit + exit_l * w
                            mb_kl = mb_kl + kl_l * w
                            mb_ev = mb_ev + ev_l * w
                            mb_orc = mb_orc + orc_l * w
                            mb_moon_nll = mb_moon_nll + moon_s
                            mb_norm_nll = mb_norm_nll + norm_s
                            mb_moon_cnt = mb_moon_cnt + moon_c

                    break
                except _OOM_ERRORS:
                    opt_play.zero_grad(set_to_none=True)
                    opt_oracle.zero_grad(set_to_none=True)
                    if do_bel:
                        opt_belief.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if micro_mb <= 1024:
                        raise
                    next_micro = max(1024, micro_mb // 2)
                    print(
                        f"[gpu_train] OOM at micro_mb={micro_mb}; retrying logical mb={M} "
                        f"with micro_mb={next_micro} (gradient accumulation)",
                        flush=True,
                    )
                    micro_mb = next_micro

            nn.utils.clip_grad_norm_(play_exec.parameters(), 1.0)
            opt_play.step()
            nn.utils.clip_grad_norm_(oracle_exec.parameters(), 1.0)
            opt_oracle.step()
            if do_bel:
                nn.utils.clip_grad_norm_(belief_exec.parameters(), 1.0)
                opt_belief.step()
                acc_bel += mb_bel
                n_bel_steps += 1

            acc_kl += mb_kl
            acc_pol += mb_pol
            acc_val += mb_val
            acc_aux += mb_aux
            acc_ent += mb_ent
            acc_orc += mb_orc
            acc_exit += mb_exit
            if use_ev:
                acc_events += mb_ev
                moon_nll_sum += mb_moon_nll
                normal_nll_sum += mb_norm_nll
                moon_count += mb_moon_cnt
            n_steps += 1

    opt_play.zero_grad(set_to_none=True)
    opt_oracle.zero_grad(set_to_none=True)
    opt_belief.zero_grad(set_to_none=True)

    n_st = max(1, n_steps)
    n_bel = max(1, n_bel_steps)
    vec = torch.stack(
        [
            acc_pol / n_st,
            acc_val / n_st,
            acc_aux / n_st,
            acc_ent / n_st,
            acc_orc / n_st,
            acc_bel / n_bel,
            acc_exit / n_st,
            acc_kl / n_st,
            acc_events / n_st,
            moon_nll_sum / moon_count.clamp_min(1),
            normal_nll_sum / (N * cfg.ppo_epochs - moon_count).clamp_min(1),
        ]
    )
    if not device_metrics:
        vec = vec.tolist()
    return {
        "pol": vec[0],
        "val": vec[1],
        "aux": vec[2],
        "ent": vec[3],
        "orc": vec[4],
        "bel": vec[5],
        "exit": vec[6],
        "anchor_kl": vec[7],
        **({"val_event_brier": vec[8], "val_nll_moon": vec[9], "val_nll_normal": vec[10]}
           if cfg.value_event_coef else {}),
    }


def train_pass_dmc_step(
    pass_exec: nn.Module,
    play_exec: nn.Module,
    util_table: GPUUtilityTable,
    opt_pass: torch.optim.Optimizer,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype=None,
    policy_forward=_learner_policy,
    diagnostics: dict | None = None,
    device_metrics=False,
    step_core=_step_core,
) -> float:
    """DouZero-style GPU-Batched Counterfactual Pass DMC with Common Random Numbers (CRN).

    - Evaluates K candidate pass triples per deal for seat 0 (opponents evaluated on seats 1..3 only)
    - Shares exponential sampling noise across all K candidates per deal/ply for CRN variance reduction
    - Skips neural forward on globally forced plies (step 0: 2♣, steps 48..51: 1 card left)
    - Fits relative pass ranks to utility differences averaged over independent hidden deals
    """
    P = cfg.pass_deals
    K = cfg.pass_candidates
    tb = _EnvTables.get(device)

    pass_dir = torch.randint(0, 3, (P,), device=device, dtype=torch.long)  # non-Hold only
    pre_hands, pass_dir, match_scores = deal_hands_gpu(
        P, device, rules_id=cfg.rules_id, target_score=cfg.target_score, pass_dir=pass_dir
    )

    hand_52, glob_54, hc13 = encode_pass_obs_gpu(
        pre_hands, 0, pass_dir, match_scores, target_score=cfg.target_score, rules_id=cfg.rules_id
    )
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.no_grad()
    )

    with _static_cached_play_qat(play_exec):
        with ac_ctx:
            pred_scores = pass_exec(hand_52, glob_54, hc13, pass_dir).float()  # [P, 286]

        k_top = K // 2
        top_idx = torch.topk(pred_scores, k=k_top, dim=1).indices
        rand_scores = torch.rand((P, 286), device=device)
        rand_scores.scatter_(1, top_idx, -1.0)
        rand_idx = torch.topk(rand_scores, k=K - k_top, dim=1).indices
        cand_tri = torch.cat([top_idx, rand_idx], dim=1)  # [P, K]

        # Hold seat zero's observable hand and scores fixed. Redeal the 39 hidden
        # cards independently per world. All K actions share each world and noise.
        W = cfg.pass_worlds
        keys = torch.rand((P, W, 52), device=device).masked_fill(pre_hands[:, None, 0], 2)
        hidden = keys.argsort(dim=2)[:, :, :39].reshape(P * W, 3, 13)
        pre_hands = pre_hands.repeat_interleave(W, dim=0)
        pre_hands[:, 1:].zero_().scatter_(2, hidden, True)
        world_dir = pass_dir.repeat_interleave(W)
        world_scores = match_scores.repeat_interleave(W, dim=0)
        # Opponents (seats 1, 2, 3 ONLY — skips redundant seat-0 forward!)
        opp_passes = choose_passes_net(
            pass_exec, pre_hands, world_dir, world_scores, cfg.target_score, cfg.rules_id,
            explore_eps=0.05, amp_dtype=amp_dtype, seats=(1, 2, 3),
        )

        # Reserve entire deals for human opponents so all K actions see identical opposition.
        human_world_start = (P - round(P * cfg.league_human_frac)) * W
        if human_world_start < P * W:
            human_passes = human_meta_pass_gpu(pre_hands[human_world_start:])
            opp_passes[human_world_start:, 1:] = human_passes[:, 1:]

        PK = P * W * K
        exp_hands = pre_hands.repeat_interleave(K, dim=0)
        exp_dir = world_dir.repeat_interleave(K, dim=0)
        exp_scores = world_scores.repeat_interleave(K, dim=0)
        exp_passes = opp_passes.repeat_interleave(K, dim=0)

        cand_flat = cand_tri.repeat_interleave(W, dim=0).reshape(PK)
        hc13_exp = hc13.repeat_interleave(W * K, dim=0)
        seat0_cards = hc13_exp.gather(1, tb.triples[cand_flat])
        exp_passes[:, 0, :] = seat0_cards

        state = apply_passes_gpu(
            exp_hands, exp_dir, exp_passes, exp_scores,
            rules_id=cfg.rules_id, target_score=cfg.target_score,
        )
        # The H100 preset has P*W*K == B. Reuse the rollout's four warmed
        # phase graphs only at its existing shape.
        pass_core = step_core if PK == cfg.batch_games else _step_core
        human_sl = slice(human_world_start * K, PK)
        human_view = state.batch_view(human_sl) if human_world_start < P * W else None
        for step in range(52):
            legal = legal_mask_gpu(state)
            if step == 0 or step >= 48:
                # Globally forced single-card plies: 2♣ lead & final trick (saves 5/52 forwards!)
                act = legal.long().argmax(dim=1)
            else:
                d208, s106, tac24, _ = encode_play_obs_gpu(
                    state, legal_mask=legal, tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32
                )
                with ac_ctx:
                    pol = policy_forward(play_exec, d208, s106, tac24)
                # Shared CRN Exp(1) noise across all K candidates of each deal!
                noise = torch.empty((P * W, 1, 52), dtype=torch.float32, device=device).exponential_()
                gumbel = -torch.log(noise.clamp_min_(1e-6))
                logp = _masked_log_softmax(pol, legal, temp=0.35)
                scores = (logp.view(P * W, K, 52) + gumbel).view(PK, 52)
                act = scores.masked_fill(~legal, -1e9).argmax(dim=1)
                if human_view is not None:
                    human_view.step_idx = step
                    human_action = heuristic_play_gpu(human_view, legal[human_sl], human_meta=True)
                    act[human_sl] = torch.where(human_view.current_actor == 0, act[human_sl], human_action)
            step_gpu(state, act, core=pass_core)

        u_end = util_table.u01_hand_outcome(
            state.match_scores, state.hand_points, target_score=cfg.target_score, rules_id=cfg.rules_id
        )
        world_u = u_end[:, 0].view(P, W, K)
        paired = world_u - world_u.mean(dim=2, keepdim=True)
        effect = paired.mean(dim=1)
        if cfg.pass_shrinkage and W > 1:
            noise = paired.var(dim=1).mean(1, keepdim=True) / W
            power = effect.square().mean(1, keepdim=True)
            shrink = (1 - noise / power.clamp_min(1e-12)).clamp(0, 1)
            if diagnostics is not None:
                dispersion = (effect.amax(1) - effect.amin(1)).mean()
                scale, spread = shrink.mean(), dispersion
                if not device_metrics:
                    scale, spread = torch.stack((scale, spread)).tolist()
                diagnostics.update(pass_shrink_mean=scale, pass_raw_u_range=spread)
            effect *= shrink

    opt_pass.zero_grad(set_to_none=True)
    ctx_train = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.enable_grad()
    )
    with ctx_train:
        # One gradient call per DMC update. Keep the compiled PassNet inference-only.
        all_scores = _unwrap_mod(pass_exec)(hand_52, glob_54, hc13, pass_dir)
    cand_logits = all_scores.float().gather(1, cand_tri)

    # V5 starts from ranking logits. A deal-wide utility offset cannot change
    # the pass, and dividing the pretrained logits by the target temperature
    # magnifies gradients by 1/T. Fit utility differences in native logit units.
    temp = cfg.pass_temp
    diff = effect / temp
    pred = cand_logits - cand_logits.mean(1, keepdim=True)
    loss = F.smooth_l1_loss(pred, diff)
    loss += cfg.pass_kl_coef * F.kl_div(pred.log_softmax(1), diff.softmax(1), reduction="batchmean")
    loss.backward()
    nn.utils.clip_grad_norm_(pass_exec.parameters(), 1.0)
    opt_pass.step()
    return loss.detach() if device_metrics else float(loss.item())


@torch.no_grad()
def initialize_rules_row(weight, base, source_rules, target_rules):
    if source_rules == 2 and target_rules == 3:
        row = base + obs_mod.GLOBAL_OFFSETS[50]
        weight[row].copy_(weight[row + 2])


@torch.no_grad()
def fixed_value_positions(anchor, utility, games, target, device, seed):
    """One position per independent hand. Only the frozen production opponents act."""
    gen = torch.Generator(device=device).manual_seed(seed)
    hands, dirs, scores = deal_hands_gpu(games, device, rules_id=3, target_score=target, generator=gen)
    passes = choose_passes_net(anchor["pass"], hands, dirs, scores, target,
                               anchor["pass"].ihbn_rules_id, explore_eps=0)
    state = apply_passes_gpu(hands, dirs, passes, scores, rules_id=3, target_score=target)
    positions = []
    plies = (8, 24, 32, 40)  # Half the observations lie in the Rust value-leaf window.
    for ply in range(52):
        legal = legal_mask_gpu(state)
        if ply == 0 or ply >= 48:
            action = legal.long().argmax(1)
        else:
            dense, sparse, tactical, _ = encode_play_obs_gpu(state, legal_mask=legal)
            if ply in plies and plies.index(ply) < games:
                rows = slice(plies.index(ply), None, len(plies))
                view = state.batch_view(rows)
                positions.append((dense[rows], sparse[rows], tactical[rows], outcome_context_gpu(view),
                                  view.match_scores, view.current_actor.clone(), rows))
            native = sparse_for_rules_id(sparse, anchor["play"].ihbn_rules_id, 3)
            logits = anchor["play"](dense, native, tactical, policy_only=True)[0]
            action = logits.masked_fill(~legal, -torch.inf).argmax(1)
        step_gpu(state, action)
    settled = utility.u01_hand_outcome(scores, state.hand_points, target, 3)
    return [(d, s, t, ctx, ms, seat, settled[rows].gather(1, seat[:, None]).flatten())
            for d, s, t, ctx, ms, seat, rows in positions]


@torch.no_grad()
def fixed_value_brier(net, positions, utility, target, seed):
    generator = torch.Generator(device=positions[0][0].device).manual_seed(seed)
    errors = []
    for dense, sparse, tac, ctx, scores, seat, truth in positions:
        native = sparse_for_rules_id(sparse, net.ihbn_rules_id, 3)
        value = net.value_gpu(dense, native)
        estimate = value_head_expected_u01_gpu(value, ctx, scores, utility, viewer=seat,
            n_samples=256, target_score=target, rules_id=3, generator=generator)
        errors.append((estimate - truth).square())
    return torch.cat(errors).mean().item()


@torch.no_grad()
def export_drift(learner, exported, positions):
    """Compare original trainable weights in FP32 against the actual IHBN payload."""
    master = copy.deepcopy(learner).eval()
    master.qat = False
    precision = torch.get_float32_matmul_precision()
    policy_errors, value_errors, flips = [], [], []
    try:
        torch.set_float32_matmul_precision("highest")
        for dense, sparse, tac, *_ in positions:
            fp, fv = master(dense, sparse, tac)
            ip, iv = exported(dense, sparse, tac)
            legal = dense[:, 156:208].bool()
            policy_errors.append((fp - ip).abs()[legal])
            value_errors.append((fv - iv).abs().flatten())
            actions_differ = fp.masked_fill(~legal, -torch.inf).argmax(1) != ip.masked_fill(~legal, -torch.inf).argmax(1)
            flips.append(actions_differ[legal.sum(1) > 1])
    finally:
        torch.set_float32_matmul_precision(precision)
    choices = torch.cat(flips)
    return dict(legal_policy_mae=torch.cat(policy_errors).mean().item(),
                value_logit_mae=torch.cat(value_errors).mean().item(),
                argmax_flips=int(choices.sum()), nonforced=choices.numel())


def value_gate_result(candidate, control, margin):
    return dict(candidate_brier=candidate if math.isfinite(candidate) else None,
                control_brier=control if math.isfinite(control) else None, margin=margin,
                passed=math.isfinite(candidate) and math.isfinite(control) and candidate <= control + margin)


@torch.no_grad()
def evaluate_gpu_arena(
    cand_play: nn.Module,
    cand_pass: nn.Module,
    opp_play: nn.Module | None,
    opp_pass: nn.Module | None,
    util_table: GPUUtilityTable,
    n_games: int,
    target_score: int,
    rules_id: int,
    device: torch.device,
    amp_dtype=None,
    seed: int = 12345,
    calibration_net: PlayNetGPU | None = None,
) -> dict[str, float]:
    """Single-hand training diagnostic: seat-0 candidate vs seats 1..3 opponent (and swapped!).

    Hoists pass computations across both halves, skips forced plies (0, 48..51), uses
    `policy_only=True`, and returns paired standard error `se_delta_u`.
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

    # Hoist passes ONCE across both duplicate halves (halves pass eval compute!)
    cand_pass_rid = getattr(_unwrap_mod(cand_pass), "ihbn_rules_id", rules_id)
    p_cand = choose_passes_net(
        cand_pass, pre_hands, pass_dir, match_scores, target_score, cand_pass_rid, explore_eps=0.0, amp_dtype=amp_dtype
    )
    if opp_pass is not None:
        opp_pass_rid = getattr(_unwrap_mod(opp_pass), "ihbn_rules_id", rules_id)
        p_opp = choose_passes_net(
            opp_pass, pre_hands, pass_dir, match_scores, target_score, opp_pass_rid, explore_eps=0.0, amp_dtype=amp_dtype
        )
    else:
        p_opp = heuristic_pass_gpu(pre_hands, pass_dir)

    tac_dtype = amp_dtype if amp_dtype is not None else torch.float32
    opp_play_rid = getattr(_unwrap_mod(opp_play), "ihbn_rules_id", None) if opp_play is not None else None

    calibration = {}
    def run_half(cand_is_seat0: bool):
        passes = p_opp.clone() if cand_is_seat0 else p_cand.clone()
        passes[:, 0, :] = p_cand[:, 0, :] if cand_is_seat0 else p_opp[:, 0, :]

        state = apply_passes_gpu(
            pre_hands, pass_dir, passes, match_scores, rules_id=rules_id, target_score=target_score
        )
        predictions = []
        viewers = []
        for step in range(52):
            legal = legal_mask_gpu(state)
            if step == 0 or step >= 48:
                act = legal.long().argmax(dim=1)
            else:
                actor = state.current_actor
                d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal, tactical_dtype=tac_dtype)
                with ac_ctx:
                    cand_sparse = sparse_for_rules_id(s106, getattr(_unwrap_mod(cand_play), "ihbn_rules_id", None), rules_id)
                    pol_c, _ = cand_play(d208, cand_sparse, tac24, policy_only=True)
                if calibration_net is not None and cand_is_seat0 and step in (5, 21, 37):
                    # One held-out position per deal, split over early/mid/late play.
                    sl = slice((step - 5) // 16, None, 3)
                    if sl.start < n_games:
                        view = state.batch_view(sl)
                        cal_sparse = sparse_for_rules_id(s106[sl], calibration_net.ihbn_rules_id, rules_id)
                        value = calibration_net(d208[sl], cal_sparse, tac24[sl])[1]
                        predictions.append(value_head_expected_u01_gpu(
                            value, outcome_context_gpu(view), view.match_scores, util_table,
                            viewer=view.current_actor, n_samples=64, target_score=target_score,
                            rules_id=rules_id, generator=gen))
                        viewers.append((sl, view.current_actor.clone()))
                act_c = pol_c.float().masked_fill(~legal, -1e9).argmax(dim=1)
                if opp_play is not None:
                    s106_o = sparse_for_rules_id(s106, opp_play_rid, rules_id)
                    with ac_ctx:
                        pol_o, _ = opp_play(d208, s106_o, tac24, policy_only=True)
                    act_o = pol_o.float().masked_fill(~legal, -1e9).argmax(dim=1)
                else:
                    act_o = heuristic_play_gpu(state, legal, exploiter_mode=True)
                use_c = (actor == 0) if cand_is_seat0 else (actor != 0)
                act = torch.where(use_c, act_c, act_o)
            step_gpu(state, act)

        u = util_table.u01_hand_outcome(state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id)
        if predictions:
            truth = torch.cat([u[sl].gather(1, seat[:, None]).flatten() for sl, seat in viewers])
            error = torch.cat(predictions) - truth
            after = util_table.next_match_scores(state.match_scores, state.hand_points, target_score, rules_id)
            unique_low = (after == after.amin(1, keepdim=True)).sum(1) == 1
            ended = after.amax(1) >= target_score
            if rules_id == 1:
                ended &= unique_low
            terminal = torch.cat([ended[sl] for sl, _ in viewers])
            calibration["val_terminal_n"] = int(terminal.sum())
            if calibration["val_terminal_n"]:
                calibration["val_terminal_brier"] = error[terminal].square().mean().item()
            calibration.update(val_u01_brier=error.square().mean().item(),
                               val_mae=error.abs().mean().item(), val_eval_n=truth.numel())
        qs_seat0 = (state.queen_captor == 0).float().mean()
        moon_shot0 = moon_suffer0 = None
        if cand_is_seat0:
            moon_shot0 = (state.hand_points[:, 0] == 26).float().mean()
            moon_suffer0 = (state.hand_points[:, 1:] == 26).any(dim=1).float().mean()
        return u[:, 0], qs_seat0, moon_shot0, moon_suffer0

    with _static_cached_play_qat(cand_play, opp_play):
        u_c0_vec, qs_c, mshot_c, msuf_c = run_half(True)
        u_o0_vec, qs_o, _, _ = run_half(False)
    diff_vec = u_c0_vec - u_o0_vec
    cand_u, opp_u, delta_u, sd, qs_c, qs_o, mshot_c, msuf_c = torch.stack((
        u_c0_vec.mean(), u_o0_vec.mean(), diff_vec.mean(), diff_vec.std(unbiased=n_games > 1),
        qs_c, qs_o, mshot_c, msuf_c,
    )).tolist()
    se_delta_u = sd / math.sqrt(max(1, n_games))
    p_win = min(0.99, max(0.01, 0.5 + delta_u))
    elo_hand = 400.0 * math.log10(p_win / (1.0 - p_win))
    return {
        **calibration,
        "u_cand": cand_u,
        "u_opp": opp_u,
        "delta_u": delta_u,
        "se_delta_u": se_delta_u,
        "elo_hand": elo_hand,
        "qs_rate": qs_c,
        "opp_qs_rate": qs_o,
        "moon_shot": mshot_c,
        "moon_suffered": msuf_c,
    }


def _belief_gate_indices(rollout, batch_games):
    # Flatten [trick, ply within trick, deal] in the trajectory's storage order.
    learner = rollout["is_learner"].view(13, 4 * batch_games)
    trick, offset = learner[[8, 10]].nonzero(as_tuple=True)
    return (8 + 2 * trick) * 4 * batch_games + offset


@torch.no_grad()
def evaluate_belief_exact_dp(
    belief_net: BeliefNetGPU,
    rollout: dict[str, torch.Tensor],
    n_rows: int = 256,
    device: torch.device | None = None,
    eligible_rows: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate BeliefNet against the exact Rust-matching capacity-constrained Gibbs DP."""
    N = rollout["owner"].shape[0] if eligible_rows is None else len(eligible_rows)
    k = min(n_rows, N)
    if k <= 0:
        return {}
    idx = torch.linspace(0, N - 1, steps=k, device=rollout["owner"].device).long()
    if eligible_rows is not None:
        idx = eligible_rows[idx]
    dense = rollout["dense"][idx].float()
    sparse = rollout["sparse"][idx].long()
    owner = rollout["owner"][idx]
    dom_mask = rollout["dom_mask"][idx]
    bel_logits = _unwrap_mod(belief_net).forward_gpu(dense, sparse).float()
    _, info = exact_dp_belief_loss_gpu(bel_logits, owner, dom_mask)
    return {
        "bel_dp_nll": float(info["per_card_nll"]),
        "bel_qs_brier": float(info["qs_brier"]),
        "bel_qs_n": int(info["qs_n"]),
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
    for name, net in (
        ("play", _unwrap_mod(play_net)),
        ("pass", _unwrap_mod(pass_net)),
        ("belief", _unwrap_mod(belief_net)),
    ):
        raw = net.export_ihbn(rules_id=rules_id)
        ihbn_mod.read_ihbn(raw)  # round-trip CRC & schema integrity check
        p = out_dir / f"{name}{suf}.ihbn"
        _atomic_write_bytes(p, raw)
        paths[name] = str(p)
    return paths


def save_training_checkpoint(
    path: Path,
    *,
    it: int,
    best_delta_u: float,
    elapsed_sec: float,
    anchor_hashes: dict[str, str],
    cfg: TrainConfig,
    play_net: PlayNetGPU,
    oracle_net: OracleCriticGPU,
    pass_net: PassNetGPU,
    belief_net: BeliefNetGPU,
    reg_net: PlayNetGPU,
    hist_net: PlayNetGPU,
    hist_pool: list[dict[str, torch.Tensor]],
    opt_play: torch.optim.Optimizer,
    opt_oracle: torch.optim.Optimizer,
    opt_belief: torch.optim.Optimizer,
    opt_pass: torch.optim.Optimizer,
    sched_play: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> None:
    payload = {
        "format_version": 4 if cfg.rules_id == 3 else 3,
        "anchor_hashes": anchor_hashes,
        "champions": {head: file.read_bytes() for head in ("play", "pass", "belief")
                      if (file := path.parent / f"{head}_best.ihbn").is_file()},
        "iter": it,
        "best_delta_u": float(best_delta_u),
        "elapsed_sec": float(elapsed_sec),
        "qat_enabled": bool(_unwrap_mod(play_net).qat),
        "arch": cfg.arch,
        "play_dims": (play_net.bag_d, play_net.h1_dim, play_net.h2_dim),
        "oracle_dim": ORACLE_DIM,
        "rules_id": cfg.rules_id,
        "config": asdict(cfg),
        "models": {
            "play": _unwrap_mod(play_net).state_dict(),
            "oracle": _unwrap_mod(oracle_net).state_dict(),
            "pass": _unwrap_mod(pass_net).state_dict(),
            "belief": _unwrap_mod(belief_net).state_dict(),
            "reg": _unwrap_mod(reg_net).state_dict(),
            "hist": _unwrap_mod(hist_net).state_dict(),
        },
        "hist_pool": [{k: v.cpu() for k, v in snap.items()} for snap in hist_pool],
        "optimizers": {
            "play": opt_play.state_dict(),
            "oracle": opt_oracle.state_dict(),
            "belief": opt_belief.state_dict(),
            "pass": opt_pass.state_dict(),
        },
        "sched_play": sched_play.state_dict(),
        "rng": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "numpy": np.random.get_state(),
        },
    }
    _atomic_torch_save(payload, path)


def _enable_qat_all(nets: tuple[nn.Module, ...]) -> None:
    for m in nets:
        _unwrap_mod(m).qat = True


def historical_v5_bytes():
    return subprocess.check_output(["git", "show", "713050afc4ad806d1177add36783202b5571a9b2:models/play.ihbn"], cwd=Path(__file__).resolve().parent.parent)


def run_training(
    cfg: TrainConfig,
    device_str: str = "auto",
    commit_fn: Callable[[], None] | None = None,
    background_commits: bool = False,
) -> dict:
    if cfg.gate_every and cfg.rules_id == 3 and (
        cfg.eval_games < 1 or not math.isfinite(cfg.value_gate_margin) or cfg.value_gate_margin < 0
    ):
        raise ValueError("the play promotion gate needs positive eval_games and a finite nonnegative margin")
    fractions = (cfg.league_self_frac, cfg.league_hist_frac, cfg.league_champ_frac, cfg.league_human_frac)
    if min(fractions) < 0 or sum(fractions) > 1 + 1e-9:
        raise ValueError("league fractions must be nonnegative and sum to at most one")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _select_device(device_str)
    amp_dtype = _amp_dtype(device, cfg.bf16)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / ("profile_metrics.jsonl" if cfg.profile_only else "metrics.jsonl")
    latest_ckpt_path = out_dir / "checkpoint_latest.pt"
    baseline_path = out_dir / "baseline.pt"

    def _commit(reason: str = "") -> None:
        if commit_fn is not None:
            t_c = time.time()
            commit_fn()
            if reason:
                print(f"[gpu_train] volume committed ({reason}) in {time.time() - t_c:.2f}s", flush=True)

    stop_state = {"requested": False, "signal": None}
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, _frame):
        stop_state["requested"] = True
        stop_state["signal"] = signum
        print(f"[gpu_train] received signal {signum}; will checkpoint & exit after current iter!", flush=True)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        pass

    print(
        f"[gpu_train] device={device} amp={amp_dtype} arch={cfg.arch} "
        f"B={cfg.batch_games} mb={cfg.minibatch_size} iters={cfg.iters} "
        f"oracle_dim={ORACLE_DIM} sinkhorn={cfg.use_sinkhorn_belief} "
        f"search_every={cfg.search_every} p_search={cfg.p_search} "
        f"rules={cfg.rules_id} target={cfg.target_score} profile_only={cfg.profile_only}",
        flush=True,
    )

    util_table = GPUUtilityTable().to(device)
    value_loss_fn = ValueLossGPU().to(device)

    play_net = PlayNetGPU(arch=cfg.arch, with_aux=True).to(device)
    oracle_net = OracleCriticGPU(in_dim=ORACLE_DIM).to(device)
    pass_net = PassNetGPU().to(device)
    belief_net = BeliefNetGPU().to(device)

    warm_started_play = False
    play_rid = pass_rid = None
    v6_raw = Path(cfg.v6_anchor_path).read_bytes() if cfg.v6_anchor_path else None
    if cfg.gate_every and cfg.rules_id == 3:
        wdir = Path(cfg.warm_start_dir)
        for fname in ("play.ihbn", "pass.ihbn", "belief.ihbn"):
            if not (wdir / fname).is_file():
                raise ValueError(f"v7 promotion requires frozen anchor {wdir / fname}")
        if v6_raw is None:
            v6_raw = (wdir / "play.ihbn").read_bytes()
    if cfg.warm_start_dir:
        wdir = Path(cfg.warm_start_dir)
        if v6_raw is None and (wdir / "play.ihbn").exists():
            ok, reason = play_net.can_load_ihbn(wdir / "play.ihbn", allow_wider=True)
            if ok:
                play_net.load_from_ihbn(wdir / "play.ihbn", allow_wider=True, widen_mode=cfg.widen_mode)
                play_rid = ihbn_mod.read_ihbn((wdir / "play.ihbn").read_bytes())["rules_id"]
                warm_started_play = True
                print(
                    f"[gpu_train] warm-started PlayNet ({cfg.arch}: {play_net.bag_d}->{play_net.h1_dim}->{play_net.h2_dim}) "
                    f"from {wdir / 'play.ihbn'} [{reason}, mode={cfg.widen_mode}]",
                    flush=True,
                )
            else:
                print(f"[gpu_train] PlayNet ({cfg.arch}) starting from scratch ({reason})", flush=True)
        if (wdir / "pass.ihbn").exists():
            pass_raw = (wdir / "pass.ihbn").read_bytes()
            pass_net.load_from_ihbn(pass_raw)
            pass_rid = ihbn_mod.read_ihbn(pass_raw)["rules_id"]
            initialize_rules_row(pass_net.bag.weight, 52, pass_rid, cfg.rules_id)
            print(f"[gpu_train] warm-started PassNet from {wdir / 'pass.ihbn'}", flush=True)
        if (wdir / "belief.ihbn").exists():
            belief_raw = (wdir / "belief.ihbn").read_bytes()
            belief_net.load_from_ihbn(belief_raw)
            initialize_rules_row(belief_net.emb.weight, obs_mod.GLOBAL_BASE,
                                 ihbn_mod.read_ihbn(belief_raw)["rules_id"], cfg.rules_id)
            print(f"[gpu_train] warm-started BeliefNet from {wdir / 'belief.ihbn'}", flush=True)

    v7_raw = Path(cfg.v7_anchor_path).read_bytes() if cfg.v7_anchor_path else None
    if v7_raw is not None:
        header = ihbn_mod.read_ihbn(v7_raw)
        if (header["rules_id"], header["model_kind"], header["arch_id"]) != (
            3, ihbn_mod.MODEL_KIND_PLAY, ihbn_mod.ARCH_ID_PLAY_V3
        ) or cfg.arch != "v3" or cfg.rules_id != 3:
            raise ValueError("v7 gate opponent must be a WTA rules-3 PlayNet v3")
    if v6_raw is not None:
        print(f"[gpu_train] starting PlayNet from {hashlib.sha256(v6_raw).hexdigest()[:12]}", flush=True)
        play_net.load_from_ihbn(v6_raw, widen_mode=cfg.widen_mode)
        play_rid = ihbn_mod.read_ihbn(v6_raw)["rules_id"]
        warm_started_play = True
    initialize_rules_row(play_net.bag.weight, obs_mod.GLOBAL_BASE, play_rid, cfg.rules_id)
    base_play = copy.deepcopy(play_net).eval()
    base_pass = copy.deepcopy(pass_net).eval()
    reg_net = copy.deepcopy(play_net).eval()
    hist_net = copy.deepcopy(play_net).eval()
    base_play.ihbn_rules_id = reg_net.ihbn_rules_id = play_rid
    if pass_rid is not None:
        base_pass.ihbn_rules_id = pass_rid
    for m in (base_play, base_pass, reg_net, hist_net):
        for p in m.parameters():
            p.requires_grad_(False)

    # Rotate the bounded snapshot pool on-device. Only checkpointing needs a CPU copy.
    hist_pool: list[dict[str, torch.Tensor]] = [
        {k: v.detach().clone() for k, v in play_net.state_dict().items()}
    ]

    opt_play = _make_adamw(play_net.parameters(), lr=cfg.lr_play, weight_decay=cfg.weight_decay, device=device)
    opt_oracle = _make_adamw(oracle_net.parameters(), lr=cfg.lr_oracle, weight_decay=cfg.weight_decay, device=device)
    opt_belief = _make_adamw(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=cfg.weight_decay, device=device)
    opt_pass = _make_adamw(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=cfg.weight_decay, device=device)
    sched_play = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_play, T_max=max(1, cfg.iters), eta_min=cfg.lr_play * 0.1
    )

    v5_raw = None
    anchor_hashes = {"v7": hashlib.sha256(v7_raw).hexdigest()} if v7_raw is not None else {}
    if cfg.rules_id == 3 and cfg.gate_every:
        v5_raw = Path(cfg.v5_anchor_path).read_bytes() if cfg.v5_anchor_path else historical_v5_bytes()
        anchor_bytes = {"v6": v6_raw, "v5": v5_raw}
        if v7_raw is not None:
            anchor_bytes = {"v7": v7_raw, **anchor_bytes}
        shipped = (wdir / "play.ihbn").read_bytes()
        if shipped not in anchor_bytes.values():
            anchor_bytes["shipped"] = shipped
        fixed_parts = {head: (wdir / f"{head}.ihbn").read_bytes() for head in ("pass", "belief")}
        anchor_hashes = {k: hashlib.sha256(v).hexdigest() for k, v in (anchor_bytes | fixed_parts).items()}
        shared_table = Path(__file__).resolve().parent.parent / "src/core/utility_table_shared_first.bin"
        anchor_hashes["shared_first_lut"] = hashlib.sha256(shared_table.read_bytes()).hexdigest()

    # Automatic checkpoint resume BEFORE torch.compile()
    start_iter = 1
    best_delta_u = -1e9
    prior_elapsed_sec = 0.0
    resume_path: Path | None = None
    if not cfg.profile_only and cfg.resume != "never":
        if cfg.resume == "auto" and latest_ckpt_path.exists():
            resume_path = latest_ckpt_path
        elif cfg.resume not in ("auto", "never", ""):
            resume_path = Path(cfg.resume)

    if resume_path is not None:
        print(f"[gpu_train] resuming from {resume_path}...", flush=True)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("format_version") != (4 if cfg.rules_id == 3 else 3) or ckpt["config"]["rules_id"] != cfg.rules_id:
            raise ValueError("checkpoint training version or scoring rules mismatch")
        if ckpt.get("anchor_hashes") != anchor_hashes:
            raise ValueError("checkpoint frozen anchors differ from this run")
        for key in ("seed", "target_score", "mixed_targets", "gate_every", "gate_games"):
            if ckpt["config"][key] != getattr(cfg, key):
                raise ValueError(f"checkpoint {key} differs from this run")
        if cfg.rules_id == 3 and any(ckpt["config"][key] != getattr(cfg, key) for key in ("eval_games", "value_gate_margin")):
            raise ValueError("checkpoint fixed value gate differs from this run")
        if ckpt.get("arch") != cfg.arch:
            raise ValueError(f"checkpoint arch {ckpt.get('arch')} != requested {cfg.arch}")
        play_net.load_state_dict(ckpt["models"]["play"])
        oracle_net.load_state_dict(ckpt["models"]["oracle"])
        pass_net.load_state_dict(ckpt["models"]["pass"])
        belief_net.load_state_dict(ckpt["models"]["belief"])
        reg_net.load_state_dict(ckpt["models"]["reg"])
        hist_net.load_state_dict(ckpt["models"]["hist"])
        if ckpt.get("hist_pool"):
            hist_pool = ckpt["hist_pool"]  # map_location already selected the training device
        opt_play.load_state_dict(ckpt["optimizers"]["play"])
        opt_oracle.load_state_dict(ckpt["optimizers"]["oracle"])
        opt_belief.load_state_dict(ckpt["optimizers"]["belief"])
        opt_pass.load_state_dict(ckpt["optimizers"]["pass"])
        sched_play.load_state_dict(ckpt["sched_play"])
        if baseline_path.exists():
            base_ckpt = torch.load(baseline_path, map_location=device, weights_only=False)
            base_play.load_state_dict(base_ckpt["base_play"])
            base_pass.load_state_dict(base_ckpt["base_pass"])
        if ckpt.get("qat_enabled"):
            _enable_qat_all((play_net, reg_net, hist_net, pass_net, belief_net))
        rng_state = ckpt.get("rng", {})
        start_iter = int(ckpt["iter"]) + 1
        best_delta_u = float(ckpt.get("best_delta_u", -1e9))
        prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        # The atomic checkpoint owns both the champion set and completed log prefix.
        # A crash may have persisted a newer log record or model file first.
        for head in ("play", "pass", "belief"):
            path = out_dir / f"{head}_best.ihbn"
            raw = ckpt["champions"].get(head)
            if raw is not None:
                _atomic_write_bytes(path, raw)
            elif path.exists():
                path.unlink()
        if metrics_path.exists():
            lines = []
            for line in metrics_path.read_bytes().splitlines():
                try:
                    if json.loads(line)["iter"] >= start_iter:
                        break
                except (json.JSONDecodeError, UnicodeDecodeError):
                    break
                lines.append(line + b"\n")
            _atomic_write_bytes(metrics_path, b"".join(lines))
        print(
            f"[gpu_train] resumed at iter {start_iter}/{cfg.iters} "
            f"(best_delta_u={best_delta_u:+.4f}, qat={play_net.qat}, prior={prior_elapsed_sec:.1f}s)",
            flush=True,
        )
    elif not cfg.profile_only:
        if metrics_path.exists() or any(out_dir.glob("*_best.ihbn")):
            raise ValueError("existing run artifacts require a matching checkpoint or a fresh output directory")
        _atomic_torch_save(
            {"base_play": base_play.state_dict(), "base_pass": base_pass.state_dict(), "arch": cfg.arch},
            baseline_path,
        )
        save_training_checkpoint(
            latest_ckpt_path, it=0, best_delta_u=best_delta_u, elapsed_sec=0.0,
            anchor_hashes=anchor_hashes, cfg=cfg, play_net=play_net, oracle_net=oracle_net,
            pass_net=pass_net, belief_net=belief_net, reg_net=reg_net, hist_net=hist_net,
            hist_pool=hist_pool, opt_play=opt_play, opt_oracle=opt_oracle,
            opt_belief=opt_belief, opt_pass=opt_pass, sched_play=sched_play, device=device,
        )
        _commit("baseline")

    # Compile AFTER resume & QAT state restoration (all deployable nets expose `forward = forward_gpu`!)
    play_exec: nn.Module = play_net
    reg_exec: nn.Module = reg_net
    hist_exec: nn.Module = hist_net
    oracle_exec: nn.Module = oracle_net
    belief_exec: nn.Module = belief_net
    pass_exec: nn.Module = pass_net
    frozen_history = [base_play.state_dict()] if v7_raw is None else []
    if v5_raw is not None:
        fixed_nets = {head: frozen_ihbn(raw, device) for head, raw in fixed_parts.items()}
        anchors = {name: {**fixed_nets, "play": frozen_ihbn(raw, device)} for name, raw in anchor_bytes.items()}
        reg_exec = anchors["v6"]["play"]
        if v7_raw is None:
            hist_net.load_from_ihbn(v5_raw)
            initialize_rules_row(hist_net.bag.weight, obs_mod.GLOBAL_BASE,
                                 ihbn_mod.read_ihbn(v5_raw)["rules_id"], cfg.rules_id)
            frozen_history.append({k: v.detach().clone() for k, v in hist_net.state_dict().items()})
        else:
            base_play, base_pass = reg_exec, fixed_nets["pass"]
    value_positions = None
    reference_brier = None
    incumbent_play_raw = incumbent_brier = None
    step_core = _step_core
    encode_core = _encode_rollout_step_core
    heur_core = _heuristic_play_core
    policy_forward = _learner_policy
    rollout_policy_forward = _learner_policy
    reg_forward = _reg_policy
    reg_remap_forward = _reg_policy_remap
    hist_forward = _hist_policy
    sample_anchor_core = _sample_and_anchor_core
    sample_hist_core = _sample_hist_core
    champ_select_core = _champ_select_core
    u01_live_core = _u01_live_core
    finalize_gae_core = _finalize_rollout_gae_core
    update_forward = _play_update
    prepare_mb_core = _prepare_mb_core
    play_loss_core = _play_loss_core
    belief_loss_core = _sinkhorn_belief_loss_core if cfg.use_sinkhorn_belief else belief_constrained_loss_gpu
    use_cudagraphs = False
    if cfg.compile_models and device.type == "cuda":
        ro_mode = cfg.rollout_compile_mode
        use_cudagraphs = ro_mode == "reduce-overhead"
        print(
            f"[gpu_train] compiling models & kernels with torch.compile "
            f"(rollout_mode={ro_mode}, cd_aug={cfg.cd_symmetry_aug})...",
            flush=True,
        )
        # Step core mutates state in-place -> standard Inductor fusion (no CUDA graphs on mutated inputs)
        step_core = _try_compile(_step_core, fullgraph=True, dynamic=False, mode=None, name="step_core")
        # Dynamo budgets variants per Python code object. Keep Pass DMC inference,
        # static rollout inference, and training autograd on independent entry points.
        policy_forward = torch.compile(_learner_policy, dynamic=True, fullgraph=True)
        update_forward = torch.compile(_play_update, dynamic=False, fullgraph=True)
        if ro_mode != "none":
            encode_core = _try_compile(
                _encode_rollout_step_core, fullgraph=True, dynamic=False, mode=ro_mode, name="encode_core"
            )
            heur_core = _try_compile(
                _heuristic_play_core, fullgraph=True, dynamic=False, mode=ro_mode, name="heur_core"
            )
            rollout_policy_forward = _try_compile(
                _rollout_policy, fullgraph=True, dynamic=False, mode=ro_mode, name="rollout_policy"
            )
            reg_forward = _try_compile(_reg_policy, fullgraph=True, dynamic=False, mode=ro_mode, name="reg_policy")
            reg_remap_forward = _try_compile(
                _reg_policy_remap, fullgraph=True, dynamic=False, mode=ro_mode, name="reg_policy_remap"
            )
            hist_forward = _try_compile(_hist_policy, fullgraph=True, dynamic=False, mode=ro_mode, name="hist_policy")
            sample_anchor_core = _try_compile(
                _sample_and_anchor_core, fullgraph=True, dynamic=False, mode=ro_mode, name="sample_anchor"
            )
            sample_hist_core = _try_compile(
                _sample_hist_core, fullgraph=True, dynamic=False, mode=ro_mode, name="sample_hist"
            )
            champ_select_core = _try_compile(
                _champ_select_core, fullgraph=True, dynamic=False, mode=ro_mode, name="champ_select"
            )
            u01_live_core = _try_compile(_u01_live_core, fullgraph=True, dynamic=False, mode=ro_mode, name="u01_live")
            finalize_gae_core = _try_compile(
                _finalize_rollout_gae_core, fullgraph=True, dynamic=False, mode=None, name="finalize_gae"
            )
        else:
            rollout_policy_forward = policy_forward
            reg_exec = torch.compile(reg_exec)
            hist_exec = torch.compile(hist_net)
        prepare_mb_core = _try_compile(_prepare_mb_core, fullgraph=True, dynamic=False, mode=None, name="prepare_mb")
        play_loss_core = _try_compile(_play_loss_core, fullgraph=True, dynamic=False, mode=None, name="play_loss")
        if cfg.use_sinkhorn_belief:
            belief_loss_core = _SinkhornBeliefLossRunner(
                compile_fn=lambda fn, name: _try_compile(fn, fullgraph=True, dynamic=False, mode=None, name=name)
            )
        else:
            belief_loss_core = _try_compile(
                belief_constrained_loss_gpu, fullgraph=True, dynamic=False, mode=None, name="belief_loss"
            )
        oracle_exec = torch.compile(oracle_net)
        belief_exec = torch.compile(belief_net)
        pass_exec = torch.compile(pass_net, dynamic=True)

    total_iters = 4 if cfg.profile_only else cfg.iters
    qat_start = max(1, math.ceil(cfg.iters * (1.0 - cfg.qat_frac)))
    warmup_iters = cfg.oracle_warmup_iters if (warm_started_play and not cfg.profile_only) else 0
    if resume_path is not None:
        if rng_state.get("torch_cpu") is not None:
            torch.set_rng_state(rng_state["torch_cpu"].cpu())
        if device.type == "cuda" and rng_state.get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["torch_cuda"]])
        if rng_state.get("numpy") is not None:
            np.random.set_state(rng_state["numpy"])
    t_start = time.time()
    last_ckpt_time = t_start
    history = []
    last_completed_iter = start_iter - 1
    loaded_history = None

    # Only the remote commit runs on the worker. Checkpoint serialization,
    # atomic replaces, and GPU/RNG snapshots stay on the training thread.
    worker = ThreadPoolExecutor(max_workers=1) if commit_fn and background_commits else None
    pending_commit = None

    def finish_commit():
        nonlocal pending_commit
        if pending_commit is not None:
            completed = pending_commit
            pending_commit = None
            completed.result()

    try:
        for it in range(start_iter, total_iters + 1):
            if pending_commit is not None and pending_commit.done():
                finish_commit()
            is_warmup = cfg.profile_only and it == 1
            elapsed_min = (prior_elapsed_sec + time.time() - t_start) / 60.0
            if cfg.max_wall_minutes and elapsed_min >= cfg.max_wall_minutes:
                break
            if cfg.max_wall_minutes:
                wall_lr = cfg.lr_play * (.1 + .45 * (1 + math.cos(math.pi * elapsed_min / cfg.max_wall_minutes)))
                for group in opt_play.param_groups:
                    group["lr"] = min(group["lr"], wall_lr)
            qat_wall_due = (
                cfg.max_wall_minutes > 0
                and cfg.qat_frac > 0
                and elapsed_min >= cfg.max_wall_minutes * (1.0 - cfg.qat_frac)
            )
            if (not cfg.profile_only or cfg.qat_frac == 1) and cfg.qat_frac > 0 and (it >= qat_start or qat_wall_due) and not play_net.qat:
                _enable_qat_all((play_net, reg_net, hist_net, pass_net, belief_net))
                print(
                    f"[gpu_train] iter {it} ({elapsed_min:.1f}m): enabling Factorized Integer-TF32 QAT across all nets!",
                    flush=True,
                )

            # Rotate historical opponent from multi-generation snapshot pool
            opponents = frozen_history if it % 3 and v7_raw is None else hist_pool
            if opponents:
                snap = opponents[(it - 1) % len(opponents)]
                if snap is not loaded_history:
                    hist_net.load_state_dict(snap)
                    loaded_history = snap
                hist_net.qat = play_net.qat

            policy_active = (it > warmup_iters) or cfg.profile_only
            do_search = (
                cfg.search_every > 0
                and cfg.p_search > 0.0
                and policy_active
                and (it % cfg.search_every == 0)
            )

            t_it = time.time()
            ro_start = _timestamp(device)

            target = cfg.target_score
            if cfg.rules_id == 3 and cfg.mixed_targets:
                target = int(np.random.default_rng([cfg.seed, it]).choice([75, 100, 150], p=[.64, .29, .07]))
            batch_cfg = replace(cfg, target_score=target)
            with _static_cached_play_qat(play_exec, reg_exec, hist_exec):
                rollout = collect_selfplay_rollout(
                    play_exec, reg_exec, hist_exec, oracle_exec, pass_exec,
                    util_table, batch_cfg, device, amp_dtype=amp_dtype,
                    device_metrics=True, champ_pass=fixed_nets["pass"] if v5_raw is not None else base_pass,
                    policy_forward=rollout_policy_forward, step_core=step_core, belief_eager=belief_net,
                    run_search=do_search, play_eager=play_net, oracle_eager=oracle_net,
                    encode_core=encode_core, heur_core=heur_core,
                    reg_forward=reg_forward, reg_remap_forward=reg_remap_forward, hist_forward=hist_forward,
                    sample_anchor_core=sample_anchor_core, sample_hist_core=sample_hist_core,
                    champ_select_core=champ_select_core, u01_live_core=u01_live_core,
                    finalize_gae_core=finalize_gae_core, use_cudagraphs=use_cudagraphs,
                )
            ro_end = _timestamp(device)

            # Exact DP belief eval on small subset before deleting rollout
            run_eval = (
                (cfg.profile_only and it == total_iters)
                or (not cfg.profile_only and (it == 1 or it % cfg.eval_every == 0 or it == total_iters))
            )
            bel_dp_stats = (
                evaluate_belief_exact_dp(belief_net, rollout, n_rows=cfg.belief_eval_rows, device=device)
                if (run_eval and cfg.belief_eval_rows > 0)
                else {}
            )

            if cfg.belief_gate_rows and run_eval:
                gate_stats = evaluate_belief_exact_dp(
                    belief_net, rollout, cfg.belief_eval_rows,
                    eligible_rows=_belief_gate_indices(rollout, cfg.batch_games))
                bel_dp_stats.update({key.replace("bel_", "bel_gate_"): value for key, value in gate_stats.items()})

            tr_start = _timestamp(device)
            losses = train_play_and_belief_step(
                play_exec, oracle_exec, belief_exec, value_loss_fn,
                opt_play, opt_oracle, opt_belief, rollout, cfg, device,
                amp_dtype=amp_dtype, policy_active=policy_active, update_forward=update_forward, device_metrics=True,
                prepare_mb_core=prepare_mb_core, play_loss_core=play_loss_core, belief_loss_core=belief_loss_core,
            )
            if cfg.exact_belief_every > 0 and cfg.lr_belief > 0 and it % cfg.exact_belief_every == 0:
                opt_belief.zero_grad(set_to_none=True)
                if cfg.belief_gate_rows:
                    rng = np.random.default_rng([cfg.seed, it, 781])
                    gates = (32, 33, 34, 35, 40, 41, 42, 43)
                    terms = []
                    for ply, count, decision_only in (
                        (int(rng.integers(52)), 32, False),
                        (int(rng.choice(gates)), cfg.belief_gate_rows, True),
                    ):
                        deals = torch.arange(cfg.batch_games, device=device)
                        pool = ply * cfg.batch_games + deals
                        if decision_only:
                            pool = pool[rollout["is_learner"][pool]]
                        if len(pool):
                            rows = pool[torch.randint(len(pool), (count,), device=device)]
                            logits = belief_net(rollout["dense"][rows].float(), rollout["sparse"][rows].long())
                            terms.append(exact_ply_nll(logits, rollout["owner"][rows], rollout["dom_mask"][rows], ply))
                    loss = torch.cat(terms).mean()
                    loss.backward()
                    losses["bel_exact_train_nll"] = loss.detach()
                else:
                    rows = torch.randint(rollout["owner"].shape[0], (32,), device=device)
                    logits = belief_net(rollout["dense"][rows].float(), rollout["sparse"][rows].long()).view(-1, 52, 3)
                    owner = rollout["owner"][rows].long()
                    with torch.no_grad():
                        _, info = exact_dp_belief_loss_gpu(logits.detach(), owner, rollout["dom_mask"][rows])
                        marg = info["marginals"]
                        free = marg.sum(2) > 0
                        truth = F.one_hot(owner.clamp_min(0), 3)
                        grad = (marg - truth) * free[:, :, None] / free.sum().clamp_min(1)
                    logits.backward(grad)
                    losses["bel_exact_train_nll"] = info["per_card_nll"]
                nn.utils.clip_grad_norm_(belief_net.parameters(), 1.)
                opt_belief.step()
            if policy_active:
                sched_play.step()
            if do_search:
                losses["search_rows"] = rollout["has_search"].sum()
                losses["search_eligible_rows"] = rollout["is_learner"].view(52, -1)[1:48].sum()
            moon_rate = rollout["moon_rate"]
            del rollout
            tr_end = _timestamp(device)

            if policy_active:
                if cfg.hist_snapshot_every > 0 and it % cfg.hist_snapshot_every == 0:
                    hist_pool.append({k: v.detach().clone() for k, v in play_net.state_dict().items()})
                    if len(hist_pool) > max(1, cfg.hist_pool_size):
                        hist_pool.pop(0)

            pass_loss = None
            t_pass = 0.0
            run_pass = (cfg.pass_every > 0 and it % cfg.pass_every == 0) or (cfg.profile_only and it >= 2)
            if run_pass:
                ps_start = _timestamp(device)
                pass_loss = train_pass_dmc_step(
                    pass_exec, play_exec, util_table, opt_pass, batch_cfg, device, amp_dtype=amp_dtype,
                    policy_forward=policy_forward, diagnostics=losses, device_metrics=True, step_core=step_core,
                )
                ps_end = _timestamp(device)

            t_eval = 0.0
            ev_base = ev_heur = None
            if run_eval:
                t_e0 = time.time()
                s_base = 10000 if cfg.fixed_eval_seed else (10000 + it)
                s_heur = 20000 if cfg.fixed_eval_seed else (20000 + it)
                ev_base = evaluate_gpu_arena(
                    play_exec, pass_exec, base_play, base_pass, util_table,
                    n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                    device=device, amp_dtype=amp_dtype, seed=s_base,
                    calibration_net=frozen_ihbn(play_net.export_ihbn(cfg.rules_id), device),
                )
                ev_heur = evaluate_gpu_arena(
                    play_exec, pass_exec, None, None, util_table,
                    n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                    device=device, amp_dtype=amp_dtype, seed=s_heur,
                )
                t_eval = time.time() - t_e0

            # One transfer fences all recorded phase events and collects the
            # metrics needed by JSONL. Independent optimizer work can queue ahead.
            losses["moon_rate"] = moon_rate
            if run_pass:
                losses["pass_loss"] = pass_loss
            tensor_keys = [k for k, v in losses.items() if torch.is_tensor(v)]
            # Use one FP32 transfer for normal batches. Preserve integer precision
            # for search counts if even their upper bound exceeds the FP32 range.
            if do_search and cfg.batch_games * 47 > 2**24:
                for k in ("search_rows", "search_eligible_rows"):
                    losses[k] = int(losses[k])
                    tensor_keys.remove(k)
            values = torch.stack([losses[k] for k in tensor_keys]).tolist()
            losses.update(zip(tensor_keys, values))
            if do_search:
                for k in ("search_rows", "search_eligible_rows"):
                    losses[k] = int(losses[k])
            moon_rate = losses.pop("moon_rate")
            pass_loss = losses.pop("pass_loss", None)
            t_rollout = _seconds(ro_start, ro_end)
            t_train = _seconds(tr_start, tr_end)
            if run_pass:
                t_pass = _seconds(ps_start, ps_end)

            dt = time.time() - t_it
            hands_per_sec = cfg.batch_games / max(1e-6, dt - t_eval)
            vram_alloc_gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            vram_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            total_elapsed = prior_elapsed_sec + (time.time() - t_start)

            rec = {
                "iter": it,
                "warmup": is_warmup,
                "policy_active": policy_active,
                "target_score": target,
                "searched": do_search,
                "wall_sec": round(total_elapsed, 2),
                "dt": round(dt, 3),
                "t_rollout": round(t_rollout, 3),
                "t_train": round(t_train, 3),
                "t_pass": round(t_pass, 3),
                "t_eval": round(t_eval, 3),
                "hands_per_sec": round(hands_per_sec, 1),
                "lr_play": round(opt_play.param_groups[0]["lr"], 7),
                "qat": bool(play_net.qat),
                "moon_rate": round(moon_rate, 5),
                "vram_alloc_gb": round(vram_alloc_gb, 2),
                "vram_peak_gb": round(vram_peak_gb, 2),
                **{k: round(v, 5) for k, v in losses.items()},
                **{k: round(v, 5) if isinstance(v, float) else v for k, v in bel_dp_stats.items()},
            }
            if pass_loss is not None:
                rec["pass_loss"] = round(pass_loss, 5)
            if ev_base is not None:
                for key in list(ev_base):
                    if key.startswith("val_"):
                        rec[key] = ev_base.pop(key)
                rec["vs_base"] = ev_base
                rec["vs_heur"] = ev_heur

            promoted = False
            if v5_raw is not None and not cfg.profile_only and it % cfg.gate_every == 0:
                active_heads = tuple(
                    h for h, on in (
                        ("play", cfg.lr_play > 0),
                        ("pass", cfg.pass_every > 0 and cfg.lr_pass > 0),
                        ("belief", cfg.lr_belief > 0),
                    ) if on
                ) or ("play", "pass", "belief")
                head = active_heads[(it // cfg.gate_every - 1) % len(active_heads)]
                net = {"play": play_net, "pass": pass_net, "belief": belief_net}[head]
                candidate_raw = net.export_ihbn(cfg.rules_id)
                candidate = frozen_ihbn(candidate_raw, device)
                best_path = out_dir / f"{head}_best.ihbn"
                best_raw = best_path.read_bytes() if best_path.exists() else None
                incumbent = frozen_ihbn(best_raw, device) if best_raw is not None else None
                evidence = {}
                value_checks = {}
                if head == "play":
                    value_seed = cfg.seed + 290003
                    if value_positions is None:
                        value_positions = fixed_value_positions(anchors["v6"], util_table, cfg.eval_games,
                                                                cfg.target_score, device, value_seed)
                        reference_brier = fixed_value_brier(anchors["v6"]["play"], value_positions,
                                                            util_table, cfg.target_score, value_seed + 1)
                    def brier(net):
                        return fixed_value_brier(net, value_positions, util_table, cfg.target_score, value_seed + 1)
                    evidence["export_drift"] = export_drift(play_net, candidate, value_positions)
                    measured = brier(candidate)
                    value_checks["v6"] = value_gate_result(measured, reference_brier, cfg.value_gate_margin)
                    if incumbent is not None:
                        if best_raw != incumbent_play_raw:
                            incumbent_brier = brier(incumbent)
                            incumbent_play_raw = best_raw
                        value_checks["incumbent"] = value_gate_result(measured, incumbent_brier, cfg.value_gate_margin)
                    evidence["fixed_value"] = dict(seed=value_seed, deals=cfg.eval_games, checks=value_checks)
                for name, anchor in anchors.items():
                    if not all(check["passed"] for check in value_checks.values()):
                        break
                    wins = duplicate_winners(head, candidate, anchor, incumbent, util_table,
                        choose_passes_net, games=cfg.gate_games, seed=cfg.seed + 100000 + it,
                        device=device, primary=cfg.target_score, mixed=cfg.mixed_targets)
                    controls = {"anchor": paired_result(wins[1], wins[0])}
                    if incumbent is not None:
                        controls["incumbent"] = paired_result(wins[1], wins[2])
                    evidence[name] = controls
                    if not all(result["passed"] for result in controls.values()):
                        break
                else:
                    finish_commit()
                    _atomic_write_bytes(best_path, candidate_raw)
                    promoted = True
                    if head == "play":
                        incumbent_play_raw, incumbent_brier = candidate_raw, measured
                rec["match_gate"] = {"head": head, "promoted": promoted, "evidence": evidence,
                                     "seed": cfg.seed + 100000 + it}
                print(f"[gate] {rec['match_gate']}", flush=True)
                total_elapsed = prior_elapsed_sec + time.time() - t_start
                rec["wall_sec"] = round(total_elapsed, 2)
                rec["t_gate"] = round(time.time() - t_it - dt, 3)
                rec["dt"] = round(time.time() - t_it, 3)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, allow_nan=False) + "\n")
                mf.flush()

            last_completed_iter = it
            history.append(rec)

            if ev_base is not None:
                dp_s = (
                    f" dpNLL={bel_dp_stats['bel_dp_nll']:.3f} QsB={bel_dp_stats['bel_qs_brier']:.3f}"
                    if bel_dp_stats
                    else ""
                )
                print(
                    f"[iter {it:4d}/{total_iters}] {hands_per_sec:7.0f} h/s "
                    f"(ro={t_rollout:.2f}s tr={t_train:.2f}s ps={t_pass:.2f}s ev={t_eval:.2f}s VRAM={vram_peak_gb:.1f}GB) | "
                    f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                    f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} exit={losses['exit']:.4f}{dp_s} "
                    f"| vsBase dU={ev_base['delta_u']:+.4f}±{ev_base['se_delta_u']:.4f} "
                    f"(Qs={ev_base['qs_rate']:.3f} mSuf={ev_base['moon_suffered']:.4f}) "
                    f"| vsHeur dU={ev_heur['delta_u']:+.4f}±{ev_heur['se_delta_u']:.4f}",
                    flush=True,
                )
            elif cfg.profile_only or it % 5 == 0 or not policy_active:
                pstr = f" pass={pass_loss:.4f}" if pass_loss is not None else ""
                tag = " [WARMUP]" if is_warmup else (" [ORC_WARM]" if not policy_active else (" [EXIT]" if do_search else ""))
                print(
                    f"[iter {it:4d}/{total_iters}]{tag} {hands_per_sec:7.0f} h/s "
                    f"(ro={t_rollout:.2f}s tr={t_train:.2f}s ps={t_pass:.2f}s VRAM={vram_peak_gb:.1f}GB) | "
                    f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                    f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} ent={losses['ent']:.3f} "
                    f"exit={losses['exit']:.4f}{pstr}",
                    flush=True,
                )

            if not cfg.profile_only:
                if ev_base is not None:
                    best_delta_u = max(best_delta_u, ev_base["delta_u"])

                wall_due = cfg.ckpt_minutes > 0 and (time.time() - last_ckpt_time) >= cfg.ckpt_minutes * 60.0
                iter_due = (cfg.ckpt_every > 0 and it % cfg.ckpt_every == 0) or it == 1
                # Final/SIGTERM state is saved and committed once below.
                final_due = it == total_iters or stop_state["requested"] or (
                    cfg.max_wall_minutes > 0 and total_elapsed >= cfg.max_wall_minutes * 60
                )
                if (promoted or iter_due or wall_due) and not final_due:
                    finish_commit()
                    export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="latest")
                    save_training_checkpoint(
                        latest_ckpt_path,
                        it=it, best_delta_u=best_delta_u, elapsed_sec=total_elapsed, anchor_hashes=anchor_hashes, cfg=cfg,
                        play_net=play_net, oracle_net=oracle_net, pass_net=pass_net,
                        belief_net=belief_net, reg_net=reg_net, hist_net=hist_net, hist_pool=hist_pool,
                        opt_play=opt_play, opt_oracle=opt_oracle, opt_belief=opt_belief,
                        opt_pass=opt_pass, sched_play=sched_play, device=device,
                    )
                    last_ckpt_time = time.time()
                    if worker is not None and not promoted:
                        pending_commit = worker.submit(copy_context().run, _commit, f"iter_{it}")
                    else:
                        _commit(f"iter_{it}")

            if stop_state["requested"]:
                print(f"[gpu_train] clean stop after SIGTERM at iter {it}.", flush=True)
                break
            if not cfg.profile_only and cfg.max_wall_minutes > 0 and total_elapsed >= cfg.max_wall_minutes * 60.0:
                print(f"[gpu_train] wall-clock budget ({cfg.max_wall_minutes:.1f}m) reached at iter {it}; stopping cleanly.", flush=True)
                break

        if cfg.profile_only:
            timed = [r for r in history if not r["warmup"]]
            non_search = [r for r in timed if not r["searched"]]
            avg_ro = float(np.mean([r["t_rollout"] for r in timed]))
            avg_ro_ns = float(np.mean([r["t_rollout"] for r in non_search])) if non_search else avg_ro
            avg_tr = float(np.mean([r["t_train"] for r in timed]))
            avg_ps = float(np.mean([r["t_pass"] for r in timed]))
            eval_s = history[-1]["t_eval"]
            est_iter_s = avg_ro + avg_tr + (avg_ps / max(1, cfg.pass_every)) + (eval_s / max(1, cfg.eval_every))
            proj_600_min = (est_iter_s * 600.0) / 60.0
            est_hps = cfg.batch_games / max(1e-6, avg_ro + avg_tr)
            ns_hps = cfg.batch_games / max(1e-6, avg_ro_ns + avg_tr)
            prof_paths = export_all_ihbn(play_net, pass_net, belief_net, out_dir / "profile_export", cfg.rules_id)
            summary = {
                "mode": "profile_only",
                "device": str(device),
                "arch": cfg.arch,
                "play_dims": [play_net.bag_d, play_net.h1_dim, play_net.h2_dim],
                "batch_games": cfg.batch_games,
                "minibatch_size": cfg.minibatch_size,
                "cd_symmetry_aug": cfg.cd_symmetry_aug,
                "rollout_compile_mode": cfg.rollout_compile_mode,
                "warmup_sec": history[0]["dt"] if history else 0.0,
                "avg_rollout_sec": round(avg_ro, 3),
                "non_search_rollout_sec": round(avg_ro_ns, 3),
                "avg_train_sec": round(avg_tr, 3),
                "avg_pass_dmc_sec": round(avg_ps, 3),
                "eval_sec": round(eval_s, 3),
                "est_hands_per_sec": round(est_hps, 1),
                "est_transitions_per_sec": round(est_hps * 52.0, 1),
                "non_search_hands_per_sec": round(ns_hps, 1),
                "non_search_transitions_per_sec": round(ns_hps * 52.0, 1),
                "est_600_iters_minutes": round(proj_600_min, 1),
                "est_600_iters_h100_usd": round((proj_600_min / 60.0) * 3.95, 2),
                "vram_peak_gb": max(r["vram_peak_gb"] for r in history),
                "elapsed_sec": round(time.time() - t_start, 2),
                "exported": prof_paths,
            }
            _atomic_write_bytes(out_dir / "profile_summary.json", json.dumps(summary, indent=2).encode())
            print(f"[profile_only] SUMMARY: {json.dumps(summary, indent=2)}", flush=True)
            return summary

        finish_commit()
        final_paths = export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="latest")
        total_elapsed = prior_elapsed_sec + (time.time() - t_start)
        save_training_checkpoint(
            latest_ckpt_path,
            it=last_completed_iter, best_delta_u=best_delta_u, elapsed_sec=total_elapsed, anchor_hashes=anchor_hashes, cfg=cfg,
            play_net=play_net, oracle_net=oracle_net, pass_net=pass_net,
            belief_net=belief_net, reg_net=reg_net, hist_net=hist_net, hist_pool=hist_pool,
            opt_play=opt_play, opt_oracle=opt_oracle, opt_belief=opt_belief,
            opt_pass=opt_pass, sched_play=sched_play, device=device,
        )
        summary = {
            "config": asdict(cfg),
            "anchor_sha256": anchor_hashes,
            "device": str(device),
            "play_dims": [play_net.bag_d, play_net.h1_dim, play_net.h2_dim],
            "qat_ran": bool(play_net.qat),
            "last_iter": last_completed_iter,
            "elapsed_sec": round(total_elapsed, 2),
            "best_delta_u_vs_base": round(best_delta_u, 5),
            "exported": final_paths,
            "promoted": {p.stem.removesuffix("_best"): str(p) for p in sorted(out_dir.glob("*_best.ihbn"))},
            "history_len": len(history),
        }
        _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
        print(f"[gpu_train] DONE (iter {last_completed_iter}) in {summary['elapsed_sec']}s -> {final_paths}", flush=True)
        return summary
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass
        try:
            finish_commit()
        finally:
            if worker is not None:
                worker.shutdown(wait=True)
            _commit("final")


def main():
    p = argparse.ArgumentParser(description="IronHeart v7 GPU-native RL/Self-Play Trainer")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--arch", default="v3", choices=["v2", "v3"])
    p.add_argument("--rules-id", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--fixed-target", action="store_true")
    p.add_argument("--v5-anchor-path", default="")
    p.add_argument("--v6-anchor-path", default="")
    p.add_argument("--gate-every", type=int, default=100)
    p.add_argument("--gate-games", type=int, default=512)
    p.add_argument("--target-score", type=int, default=75)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--batch-games", type=int, default=8192)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--lr-play", type=float, default=5e-5)
    p.add_argument("--lr-oracle", type=float, default=1e-3)
    p.add_argument("--lr-belief", type=float, default=1e-4)
    p.add_argument("--lr-pass", type=float, default=1e-4)
    p.add_argument("--rnad-eta", type=float, default=0.03)
    p.add_argument("--oracle-warmup-iters", type=int, default=5)
    p.add_argument("--search-every", type=int, default=4)
    p.add_argument("--p-search", type=float, default=0.12)
    p.add_argument("--search-worlds", type=int, default=2)
    p.add_argument("--search-horizon", type=int, default=4)
    p.add_argument("--search-coef", type=float, default=0.35)
    p.add_argument("--no-sinkhorn-belief", action="store_true")
    p.add_argument("--exact-belief-every", type=int, default=8)
    p.add_argument("--belief-eval-rows", type=int, default=256)
    p.add_argument("--pass-every", type=int, default=5)
    p.add_argument("--pass-deals", type=int, default=512)
    p.add_argument("--pass-candidates", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-games", type=int, default=2048)
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--warm-start-dir", default=TrainConfig.warm_start_dir)
    p.add_argument("--widen-mode", default="block_zero", choices=["block_zero", "net2wider"])
    p.add_argument("--out-dir", default="ml/checkpoints/v7_gpu")
    p.add_argument("--resume", default="auto")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--rollout-compile-mode", default="reduce-overhead", choices=["reduce-overhead", "default", "none"])
    p.add_argument("--no-cd-aug", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = TrainConfig(
        arch=args.arch, mixed_targets=not args.fixed_target,
        gate_every=args.gate_every, gate_games=args.gate_games,
        v5_anchor_path=args.v5_anchor_path, v6_anchor_path=args.v6_anchor_path,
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
        oracle_warmup_iters=args.oracle_warmup_iters,
        search_every=args.search_every,
        p_search=args.p_search,
        search_worlds=args.search_worlds,
        search_horizon=args.search_horizon,
        search_coef=args.search_coef,
        use_sinkhorn_belief=not args.no_sinkhorn_belief,
        belief_eval_rows=args.belief_eval_rows,
        exact_belief_every=args.exact_belief_every,
        pass_every=args.pass_every,
        pass_deals=args.pass_deals,
        pass_candidates=args.pass_candidates,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        ckpt_every=args.ckpt_every,
        warm_start_dir=args.warm_start_dir,
        widen_mode=args.widen_mode,
        out_dir=args.out_dir,
        resume=args.resume,
        profile_only=args.profile_only,
        compile_models=not args.no_compile,
        rollout_compile_mode=args.rollout_compile_mode,
        cd_symmetry_aug=not args.no_cd_aug,
        bf16=not args.no_bf16,
        max_wall_minutes=args.max_wall_minutes,
        seed=args.seed,
    )
    run_training(cfg, device_str=args.device)


if __name__ == "__main__":
    main()
