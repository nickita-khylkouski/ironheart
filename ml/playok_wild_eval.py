#!/usr/bin/env python3
"""PlayOK "In-The-Wild" Human Benchmark for IronHeart BeliefNet, PlayNet, & Pass Patterns.

Reconstructs exact ground-truth 4-player hands from live PlayOK Chrome-extension JSONL
logs (`live_hands.jsonl`) by verifying all 13 completed tricks, legal PlayOK rules
(`qs_breaks_hearts=True`), and pass consistency. Because all 13 tricks are observed,
every hidden opponent card at tricks 0..11 is known with 100% exactness!

Computes:
  1. BeliefNet on real PlayOK human hidden hands (exact seat-0 live POV, exact
     capacity-constrained Gibbs DP + Sinkhorn marginals):
     - Exact hidden-hand NLL per free card
     - Exact Q♠ Brier score & Q♠ Top-1 accuracy / NLL
     - Breakdown by trick phase (early/mid/late), pass vs hold, rating tier
     - Paired hand-level delta & SE between models (e.g. v8 vs v10)
  2. PlayNet on real PlayOK human plays & real hand outcomes:
     - Real-human opponent play Top-1 / Top-2 / Policy NLL / Perplexity (non-forced)
     - Seat-0 (`gm-ultra`) policy agreement (Top-1 / NLL)
     - Value calibration on exact PlayOK hand outcomes: 149-dim Outcome NLL,
       Event Brier (Q♠-captor Brier + Moon-class Brier), Expected Points MAE/RMSE/Bias,
       stratified across all tricks and empty-table tricks 7..10 Rust search leaves
  3. Real-Human Pass Pattern Stats (`received` passes):
     - Empirical PlayOK human pass rates (Q♠, A♠/K♠, high/mid/low ♥, 2♣, high minors,
       3-same-suit dumps, mean rank/points, left/right/across breakdown)
     - Side-by-side comparison vs shipped `PassNet` (`models/pass.ihbn`),
       synthetic `gpu_env.human_meta_pass_gpu`, and live `gm-ultra` (`passed_out`)

Usage:
    ml/.venv/bin/python ml/playok_wild_eval.py --input /tmp/live_hands_all.jsonl
    ml/.venv/bin/python ml/playok_wild_eval.py --input /tmp/live_hands_all.jsonl \\
        --v8-dir models_v8 --v10-dir models --json-out /tmp/wild_eval.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ihbn as ihbn_mod
from gpu_belief_dp import (
    QS_INDEX,
    exact_dp_belief_loss_gpu,
    sinkhorn_belief_loss_gpu,
)
from gpu_env import (
    GPUHeartsState,
    TWO_CLUBS_INDEX,
    _EnvTables,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    human_meta_pass_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_models import HEART_P_NP, ValueLossGPU, frozen_ihbn

SUIT_TO_INT = {"C": 0, "D": 1, "S": 2, "H": 3}
INT_TO_SUIT = ("C", "D", "S", "H")
RANK_TO_INT = {
    "2": 0, "3": 1, "4": 2, "5": 3, "6": 4, "7": 5, "8": 6,
    "9": 7, "T": 8, "J": 9, "Q": 10, "K": 11, "A": 12,
}
INT_TO_RANK = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
PASS_DIR_TO_INT = {"left": 0, "right": 1, "across": 2, "hold": 3}
INT_TO_PASS_DIR = ("left", "right", "across", "hold")
RECIP_REL_OF_DIR = {0: 1, 1: 3, 2: 2, 3: None}


def parse_card(code: Any) -> int | None:
    if not isinstance(code, str) or len(code) != 2:
        return None
    r = RANK_TO_INT.get(code[0])
    s = SUIT_TO_INT.get(code[1])
    if r is None or s is None:
        return None
    return s * 13 + r


def card_str(card: int) -> str:
    return f"{INT_TO_RANK[card % 13]}{INT_TO_SUIT[card // 13]}"


@dataclass
class CleanPlayOKHand:
    """Validated, exact 4-player reconstructed PlayOK hand."""

    hand_uid: str
    raw_id: str
    objective: str
    rules_id: int
    target_score: int
    pass_dir: int  # 0=left, 1=right, 2=across, 3=hold
    start_match_scores: tuple[int, int, int, int]
    post_pass_hands: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    initial_hand_s0: tuple[int, ...] | None
    passed_out_s0: tuple[int, ...]  # 3 cards (non-hold) or () (hold)
    received_s0: tuple[int, ...]    # 3 cards (non-hold) or () (hold)
    play_cards: tuple[int, ...]     # length 52, in exact chronological play order
    play_actors: tuple[int, ...]    # length 52, absolute seat (0..3) at each ply
    opening_leader: int             # absolute seat holding 2C
    final_hearts: tuple[int, int, int, int]  # hearts taken by seats 0..3
    final_queen_captor: int         # seat 0..3 that took Q♠
    final_raw_points: tuple[int, int, int, int]
    opp_ratings: tuple[int | None, int | None, int | None]  # seats 1, 2, 3
    mean_opp_rating: float | None


@dataclass
class HumanPassSample:
    """Single logged real PlayOK human pass received by seat 0."""

    pass_dir: int  # 0=left, 1=right, 2=across
    received: tuple[int, int, int]
    passed_out: tuple[int, int, int] | None
    initial_hand_s0: tuple[int, ...] | None
    start_match_scores: tuple[int, int, int, int]
    target_score: int
    sender_rating: int | None
    from_complete: bool


def _validate_and_reconstruct_hand(rec: dict[str, Any], audit: Counter) -> CleanPlayOKHand | None:
    tricks = rec.get("completed_tricks")
    if not isinstance(tricks, list) or len(tricks) != 13:
        audit["incomplete_tricks"] += 1
        return None

    pdir_str = rec.get("pass_dir")
    if pdir_str not in PASS_DIR_TO_INT:
        audit["bad_pass_dir"] += 1
        return None
    pass_dir = PASS_DIR_TO_INT[pdir_str]

    scores = rec.get("start_match_scores")
    if not (isinstance(scores, list) and len(scores) == 4 and all(isinstance(x, int) for x in scores)):
        audit["bad_scores"] += 1
        return None
    target_score = rec.get("target_score")
    if not isinstance(target_score, int) or target_score <= 0:
        target_score = 75

    # Reconstruct all 52 plays and all 4 post-pass hands
    play_cards: list[int] = []
    play_actors: list[int] = []
    seat_sets = [set(), set(), set(), set()]
    prev_winner: int | None = None
    opening_leader: int | None = None
    final_hearts = [0, 0, 0, 0]
    final_queen_captor = -1
    final_raw_points = [0, 0, 0, 0]

    for ti, trick in enumerate(tricks):
        if not isinstance(trick, dict):
            audit["bad_trick_format"] += 1
            return None
        leader = trick.get("leader")
        raw_cards = trick.get("cards")
        if leader not in (0, 1, 2, 3) or not isinstance(raw_cards, list) or len(raw_cards) != 4:
            audit["bad_trick_shape"] += 1
            return None
        cards = [parse_card(c) for c in raw_cards]
        if any(c is None for c in cards):
            audit["bad_card_str"] += 1
            return None
        cards_i = [int(c) for c in cards]
        if ti == 0:
            if cards_i[0] != TWO_CLUBS_INDEX:
                audit["t0_not_2c"] += 1
                return None
            opening_leader = int(leader)
        elif leader != prev_winner:
            audit["leader_mismatch"] += 1
            return None

        lead_suit = cards_i[0] // 13
        best_pos = 0
        best_rank = cards_i[0] % 13
        t_hearts = 0
        t_has_qs = False
        for pos, c in enumerate(cards_i):
            actor = (leader + pos) & 3
            seat_sets[actor].add(c)
            play_cards.append(c)
            play_actors.append(actor)
            if c >= 39:
                t_hearts += 1
            elif c == QS_INDEX:
                t_has_qs = True
            if (c // 13) == lead_suit and (c % 13) > best_rank:
                best_rank = c % 13
                best_pos = pos
        winner = (leader + best_pos) & 3
        final_hearts[winner] += t_hearts
        final_raw_points[winner] += t_hearts + (13 if t_has_qs else 0)
        if t_has_qs:
            final_queen_captor = winner
        prev_winner = winner

    if len(set(play_cards)) != 52 or any(len(s) != 13 for s in seat_sets) or final_queen_captor < 0:
        audit["incomplete_deck"] += 1
        return None

    # Validate post_pass_hand against reconstructed seat 0 hand
    raw_pph = rec.get("post_pass_hand") or []
    if len(raw_pph) == 13:
        pph = [parse_card(c) for c in raw_pph]
        if any(c is None for c in pph) or set(pph) != seat_sets[0]:
            audit["pph_mismatch"] += 1
            return None

    # Validate pass consistency
    if pass_dir == 3:
        passed_out_s0: tuple[int, ...] = ()
        received_s0: tuple[int, ...] = ()
    else:
        raw_po = rec.get("passed_out") or []
        raw_rec = rec.get("received") or []
        po = [parse_card(c) for c in raw_po]
        rc = [parse_card(c) for c in raw_rec]
        if len(po) != 3 or len(rc) != 3 or any(c is None for c in po) or any(c is None for c in rc):
            audit["missing_pass_cards"] += 1
            return None
        recip = RECIP_REL_OF_DIR[pass_dir]
        assert recip is not None
        po_i = tuple(sorted(int(c) for c in po))
        rc_i = tuple(sorted(int(c) for c in rc))
        if len(set(po_i)) != 3 or len(set(rc_i)) != 3:
            audit["dup_pass_cards"] += 1
            return None
        if not set(po_i).issubset(seat_sets[recip]) or not set(rc_i).issubset(seat_sets[0]):
            audit["pass_seat_mismatch"] += 1
            return None
        passed_out_s0 = po_i
        received_s0 = rc_i

    # Validate PlayOK legal move rules across all 52 plays (qs_breaks_hearts=True on PlayOK)
    rem_hands = [set(s) for s in seat_sets]
    hearts_broken = False
    for ply, (c, actor) in enumerate(zip(play_cards, play_actors)):
        ti = ply // 4
        pos = ply % 4
        h = rem_hands[actor]
        if pos == 0:
            if ti == 0:
                legal = {TWO_CLUBS_INDEX}
            elif hearts_broken:
                legal = h
            else:
                non_hearts = {x for x in h if x // 13 != 3}
                legal = h if (not non_hearts or non_hearts == {QS_INDEX}) else non_hearts
        else:
            lead_suit = play_cards[ti * 4] // 13
            follow = {x for x in h if x // 13 == lead_suit}
            if follow:
                legal = follow
            elif ti == 0:
                non_pen = {x for x in h if x < 39 and x != QS_INDEX}
                legal = non_pen if non_pen else h
            else:
                legal = h
        if c not in legal:
            audit["illegal_play"] += 1
            return None
        h.remove(c)
        if c >= 39 or c == QS_INDEX:
            hearts_broken = True

    # Optional initial_hand for seat 0
    init_s0: tuple[int, ...] | None = None
    raw_init = rec.get("initial_hand") or []
    if len(raw_init) == 13:
        pi = [parse_card(c) for c in raw_init]
        if all(c is not None for c in pi) and len(set(pi)) == 13:
            init_set = set(int(c) for c in pi)
            if pass_dir == 3:
                if init_set == seat_sets[0]:
                    init_s0 = tuple(sorted(init_set))
            else:
                if (init_set - set(passed_out_s0)) | set(received_s0) == seat_sets[0]:
                    init_s0 = tuple(sorted(init_set))

    # Extract opponent ratings (seats 1, 2, 3)
    opp_r: list[int | None] = [None, None, None]
    for o in rec.get("opponents") or []:
        if isinstance(o, dict) and o.get("seat") in (1, 2, 3):
            rv = o.get("rating")
            if isinstance(rv, int):
                opp_r[int(o["seat"]) - 1] = rv
    valid_r = [r for r in opp_r if r is not None]
    mean_r = (sum(valid_r) / len(valid_r)) if valid_r else None

    obj = str(rec.get("objective") or "playok_pairwise")
    rules_id = 3 if obj == "winner_take_all" else 2
    sig = hashlib.sha1(bytes(play_cards)).hexdigest()[:16]

    return CleanPlayOKHand(
        hand_uid=sig,
        raw_id=str(rec.get("id") or sig),
        objective=obj,
        rules_id=rules_id,
        target_score=int(target_score),
        pass_dir=pass_dir,
        start_match_scores=(int(scores[0]), int(scores[1]), int(scores[2]), int(scores[3])),
        post_pass_hands=(
            tuple(sorted(seat_sets[0])),
            tuple(sorted(seat_sets[1])),
            tuple(sorted(seat_sets[2])),
            tuple(sorted(seat_sets[3])),
        ),
        initial_hand_s0=init_s0,
        passed_out_s0=passed_out_s0,
        received_s0=received_s0,
        play_cards=tuple(play_cards),
        play_actors=tuple(play_actors),
        opening_leader=int(opening_leader),
        final_hearts=(final_hearts[0], final_hearts[1], final_hearts[2], final_hearts[3]),
        final_queen_captor=final_queen_captor,
        final_raw_points=(
            final_raw_points[0], final_raw_points[1], final_raw_points[2], final_raw_points[3],
        ),
        opp_ratings=(opp_r[0], opp_r[1], opp_r[2]),
        mean_opp_rating=mean_r,
    )


def load_clean_playok_hands(
    jsonl_path: str | Path,
) -> tuple[list[CleanPlayOKHand], list[HumanPassSample], Counter]:
    """Load and validate all clean complete hands + all real human received passes."""
    audit: Counter = Counter()
    hands: list[CleanPlayOKHand] = []
    pass_samples: list[HumanPassSample] = []
    seen_hand_sigs: set[str] = set()
    seen_pass_sigs: set[tuple] = set()

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            audit["total_lines"] += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                audit["bad_json"] += 1
                continue
            if not isinstance(rec, dict):
                audit["bad_json"] += 1
                continue

            # Extract human pass sample (works even on partial hands where pass completed!)
            pdir_str = rec.get("pass_dir")
            if pdir_str in ("left", "right", "across"):
                raw_rc = rec.get("received") or []
                rc = [parse_card(c) for c in raw_rc]
                if len(rc) == 3 and all(c is not None for c in rc) and len(set(rc)) == 3:
                    pdir_i = PASS_DIR_TO_INT[pdir_str]
                    rc_t = tuple(sorted(int(c) for c in rc))
                    raw_po = rec.get("passed_out") or []
                    po = [parse_card(c) for c in raw_po]
                    po_t = (
                        tuple(sorted(int(c) for c in po))
                        if len(po) == 3 and all(c is not None for c in po) and len(set(po)) == 3
                        else None
                    )
                    raw_ih = rec.get("initial_hand") or []
                    ih = [parse_card(c) for c in raw_ih]
                    ih_t = (
                        tuple(sorted(int(c) for c in ih))
                        if len(ih) == 13 and all(c is not None for c in ih) and len(set(ih)) == 13
                        else None
                    )
                    # Sender of seat 0's received cards: left->3, right->1, across->2
                    sender_seat = {0: 3, 1: 1, 2: 2}[pdir_i]
                    sender_rating = None
                    for o in rec.get("opponents") or []:
                        if isinstance(o, dict) and o.get("seat") == sender_seat and isinstance(o.get("rating"), int):
                            sender_rating = int(o["rating"])
                    scores = rec.get("start_match_scores")
                    scores_t = (
                        (int(scores[0]), int(scores[1]), int(scores[2]), int(scores[3]))
                        if isinstance(scores, list) and len(scores) == 4 and all(isinstance(x, int) for x in scores)
                        else (0, 0, 0, 0)
                    )
                    ts_key = (rec.get("ts_start"), pdir_i, rc_t, po_t)
                    if ts_key not in seen_pass_sigs:
                        seen_pass_sigs.add(ts_key)
                        pass_samples.append(
                            HumanPassSample(
                                pass_dir=pdir_i,
                                received=(rc_t[0], rc_t[1], rc_t[2]),
                                passed_out=(po_t[0], po_t[1], po_t[2]) if po_t else None,
                                initial_hand_s0=ih_t,
                                start_match_scores=scores_t,
                                target_score=int(rec.get("target_score") or 75),
                                sender_rating=sender_rating,
                                from_complete=len(rec.get("completed_tricks") or []) == 13,
                            )
                        )

            hand = _validate_and_reconstruct_hand(rec, audit)
            if hand is None:
                continue
            if hand.hand_uid in seen_hand_sigs:
                audit["dup_hand_skipped"] += 1
                continue
            seen_hand_sigs.add(hand.hand_uid)
            hands.append(hand)
            audit["clean_complete"] += 1

    return hands, pass_samples, audit


def build_playok_batch_state(
    hands: list[CleanPlayOKHand],
    device: torch.device,
    rules_id: int = 3,
) -> tuple[GPUHeartsState, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a vectorized GPUHeartsState for all N clean PlayOK hands.

    Returns:
      state: GPUHeartsState initialized at ply 0 with exact post-pass hands,
             seat-0 out_cards/in_cards, match_scores, per-hand target_score,
             and `qs_breaks_hearts=True` (PlayOK live rule).
      play_cards: [N, 52] long exact chronological cards played.
      final_hearts: [N, 4] long final hearts taken by seats 0..3.
      final_queen: [N] long final Q♠ captor (seat 0..3).
    """
    N = len(hands)
    tb = _EnvTables.get(device)

    hands_b = torch.zeros((N, 4, 52), dtype=torch.bool)
    out_b = torch.zeros((N, 4, 52), dtype=torch.bool)
    in_b = torch.zeros((N, 4, 52), dtype=torch.bool)
    pass_dir = torch.zeros((N,), dtype=torch.long)
    match_scores = torch.zeros((N, 4), dtype=torch.long)
    target_scores = torch.zeros((N,), dtype=torch.long)
    opening_leader = torch.zeros((N,), dtype=torch.long)
    play_cards = torch.zeros((N, 52), dtype=torch.long)
    final_hearts = torch.zeros((N, 4), dtype=torch.long)
    final_queen = torch.zeros((N,), dtype=torch.long)

    for b, h in enumerate(hands):
        pass_dir[b] = h.pass_dir
        match_scores[b] = torch.tensor(h.start_match_scores, dtype=torch.long)
        target_scores[b] = h.target_score
        opening_leader[b] = h.opening_leader
        for seat in range(4):
            hands_b[b, seat, list(h.post_pass_hands[seat])] = True
        if h.passed_out_s0:
            out_b[b, 0, list(h.passed_out_s0)] = True
        if h.received_s0:
            in_b[b, 0, list(h.received_s0)] = True
        play_cards[b] = torch.tensor(h.play_cards, dtype=torch.long)
        final_hearts[b] = torch.tensor(h.final_hearts, dtype=torch.long)
        final_queen[b] = h.final_queen_captor

    hands_b = hands_b.to(device)
    out_b = out_b.to(device)
    in_b = in_b.to(device)
    pass_dir = pass_dir.to(device)
    match_scores = match_scores.to(device)
    target_scores = target_scores.to(device)
    opening_leader = opening_leader.to(device)
    play_cards = play_cards.to(device)
    final_hearts = final_hearts.to(device)
    final_queen = final_queen.to(device)

    card_owner_abs = (
        hands_b[:, 1, :].to(torch.int8)
        + hands_b[:, 2, :].to(torch.int8) * 2
        + hands_b[:, 3, :].to(torch.int8) * 3
    )

    state = GPUHeartsState(
        batch_size=N,
        device=device,
        rules_id=rules_id,
        qs_breaks_hearts=True,
        target_score=target_scores,  # type: ignore[arg-type]
        hands=hands_b,
        out_cards=out_b,
        in_cards=in_b,
        pass_dir=pass_dir,
        match_scores=match_scores,
        played_ord=torch.zeros((N, 52), device=device, dtype=torch.int16),
        played_actor=torch.zeros((N, 52), device=device, dtype=torch.int16),
        voids=torch.zeros((N, 4, 4), device=device, dtype=torch.bool),
        penalty_only=torch.zeros((N, 4), device=device, dtype=torch.bool),
        hand_points=torch.zeros((N, 4), device=device, dtype=torch.long),
        hearts_taken=torch.zeros((N, 4), device=device, dtype=torch.long),
        queen_captor=torch.full((N,), -1, device=device, dtype=torch.long),
        hand_sizes=torch.full((N, 4), 13, device=device, dtype=torch.long),
        opening_leader=opening_leader,
        current_leader=opening_leader.clone(),
        hearts_broken=torch.zeros((N,), device=device, dtype=torch.bool),
        cur_trick_cards=torch.full((N, 4), -1, device=device, dtype=torch.long),
        cur_trick_winner=torch.full((N,), 4, device=device, dtype=torch.long),
        cur_trick_win_rank=torch.zeros((N,), device=device, dtype=torch.long),
        cur_trick_pts=torch.zeros((N,), device=device, dtype=torch.long),
        cur_trick_has_qs=torch.zeros((N,), device=device, dtype=torch.bool),
        step_idx=0,
        played_bool=torch.zeros((N, 52), device=device, dtype=torch.bool),
        cur_lead_suit=torch.zeros((N,), device=device, dtype=torch.long),
        card_owner_abs=card_owner_abs,
        b_idx=tb.get_b_idx(N),
    )
    return state, play_cards, final_hearts, final_queen


def replay_playok_trajectories(
    hands: list[CleanPlayOKHand],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Replay all N clean hands in lockstep and collect exact belief/play/value tensors.

    Returns two cleanly separated datasets:
      - `s0_*`: Exact seat-0 live POV at every seat-0 turn in tricks 0..11 (N * 12 rows),
                with `out_known=True, in_known=True` and exact ground-truth opponent owners
                + exact final hand outcomes (`target_hearts`, `target_queen`).
      - `opp_*`: Real PlayOK human plays from seats 1, 2, 3 across tricks 0..11 (N * 36 rows),
                 with exact `out_known=True, in_known=True` on hold hands and
                 `out_known=False, in_known=False` on non-hold hands (zero private-pass leakage!).
    """
    N = len(hands)
    state, play_cards, final_hearts, final_queen = build_playok_batch_state(hands, device, rules_id=3)
    tb = _EnvTables.get(device)
    hold_mask = state.pass_dir == 3
    mean_ratings = torch.tensor(
        [(-1.0 if h.mean_opp_rating is None else float(h.mean_opp_rating)) for h in hands],
        device=device,
        dtype=torch.float32,
    )
    hand_is_wta = torch.tensor(
        [h.objective == "winner_take_all" for h in hands],
        device=device,
        dtype=torch.bool,
    )

    # Buffers for seat-0 turns (tricks 0..11)
    s0_dense_l, s0_sparse_l, s0_tac_l, s0_legal_l = [], [], [], []
    s0_action_l, s0_owner_l, s0_dom_l = [], [], []
    s0_hand_idx_l, s0_ply_l, s0_trick_l, s0_tlen_l, s0_pdir_l, s0_rating_l, s0_wta_l = [], [], [], [], [], [], []
    s0_octx_h, s0_octx_th, s0_octx_cw, s0_octx_qc, s0_octx_qb = [], [], [], [], []
    s0_tgt_h, s0_tgt_q, s0_tgt_pts0 = [], [], []

    # Buffers for opponent (real human) turns (tricks 0..11)
    opp_dense_l, opp_sparse_l, opp_tac_l, opp_legal_l = [], [], [], []
    opp_action_l, opp_hand_idx_l, opp_ply_l, opp_trick_l, opp_tlen_l = [], [], [], [], []
    opp_pdir_l, opp_is_lead_l, opp_is_slough_l = [], [], []

    for ply in range(48):  # tricks 0..11 (trick 12 is 1-card forced for everyone)
        ti = ply // 4
        tl = ply % 4
        actor = state.current_actor
        act = play_cards[:, ply]
        legal = legal_mask_gpu(state)

        # Sanity invariant: actual played card must be legal!
        if not legal[state.b_idx, act].all():
            bad = (~legal[state.b_idx, act]).nonzero(as_tuple=False).ravel()[:5].tolist()
            raise RuntimeError(f"PlayOK replay legality invariant failed at ply={ply}, hands={bad}")

        # Encode BOTH out_known=True (exact for seat-0 & hold hands) and out_known=False (non-hold opps)
        d_known, s_known, tac_known, _ = encode_play_obs_gpu(
            state, seat=None, legal_mask=legal, out_known=True, in_known=True,
        )
        d_unk, s_unk, tac_unk, _ = encode_play_obs_gpu(
            state, seat=None, legal_mask=legal, out_known=False, in_known=False,
        )

        # --- Seat 0 (our live bot POV: exact pass knowledge + exact hidden opponent hands!) ---
        m0 = actor == 0
        if m0.any():
            idx0 = m0.nonzero(as_tuple=False).ravel()
            my_hand0 = state.hands[idx0, 0]
            unseen0 = (~my_hand0) & (~state.played_bool[idx0])
            # Exact ground-truth relative opponent owner in {0,1,2} (seats 1,2,3 -> 0,1,2)
            own0 = torch.where(unseen0, state.card_owner_abs[idx0].long() - 1, -1).to(torch.int8)
            # Extract domain bitmask directly from s_known[:, :52] or recompute cleanly:
            # In encode_play_obs_gpu: dom_idx = card_dom_base + domain where card_dom_base = 208 + c*7 - 1
            c_sp = s_known[idx0, :52]
            is_dom = (c_sp >= 208) & (c_sp < 572)
            dom0 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)

            # Exact outcome context from seat 0's POV
            octx = outcome_context_gpu(state, seat=None)
            s0_dense_l.append(d_known[idx0])
            s0_sparse_l.append(s_known[idx0])
            s0_tac_l.append(tac_known[idx0])
            s0_legal_l.append(legal[idx0])
            s0_action_l.append(act[idx0])
            s0_owner_l.append(own0)
            s0_dom_l.append(dom0)
            s0_hand_idx_l.append(idx0)
            s0_ply_l.append(torch.full((idx0.numel(),), ply, device=device, dtype=torch.long))
            s0_trick_l.append(torch.full((idx0.numel(),), ti, device=device, dtype=torch.long))
            s0_tlen_l.append(torch.full((idx0.numel(),), tl, device=device, dtype=torch.long))
            s0_pdir_l.append(state.pass_dir[idx0])
            s0_rating_l.append(mean_ratings[idx0])
            s0_wta_l.append(hand_is_wta[idx0])

            s0_octx_h.append(octx["h"][idx0])
            s0_octx_th.append(octx["table_hearts"][idx0])
            s0_octx_cw.append(octx["candidate_w"][idx0])
            s0_octx_qc.append(octx["queen_completed"][idx0])
            s0_octx_qb.append(octx["queen_bundled"][idx0])
            # Seat 0 relative == absolute seats 0,1,2,3!
            s0_tgt_h.append(final_hearts[idx0])
            s0_tgt_q.append(final_queen[idx0])
            tgt_pts = final_hearts[idx0, 0] + (final_queen[idx0] == 0).long() * 13
            s0_tgt_pts0.append(tgt_pts)

        # --- Real PlayOK Humans (seats 1, 2, 3) ---
        m_opp = actor != 0
        if m_opp.any():
            idx_o = m_opp.nonzero(as_tuple=False).ravel()
            is_hold = hold_mask[idx_o]
            d_o = torch.where(is_hold[:, None], d_known[idx_o], d_unk[idx_o])
            s_o = torch.where(is_hold[:, None], s_known[idx_o], s_unk[idx_o])
            tac_o = torch.where(is_hold[:, None, None], tac_known[idx_o], tac_unk[idx_o])
            is_lead = torch.full((idx_o.numel(),), tl == 0, device=device, dtype=torch.bool)
            if tl == 0:
                is_slough = torch.zeros((idx_o.numel(),), device=device, dtype=torch.bool)
            else:
                lead_suit = state.cur_lead_suit[idx_o]
                is_slough = (act[idx_o] // 13) != lead_suit

            opp_dense_l.append(d_o)
            opp_sparse_l.append(s_o)
            opp_tac_l.append(tac_o)
            opp_legal_l.append(legal[idx_o])
            opp_action_l.append(act[idx_o])
            opp_hand_idx_l.append(idx_o)
            opp_ply_l.append(torch.full((idx_o.numel(),), ply, device=device, dtype=torch.long))
            opp_trick_l.append(torch.full((idx_o.numel(),), ti, device=device, dtype=torch.long))
            opp_tlen_l.append(torch.full((idx_o.numel(),), tl, device=device, dtype=torch.long))
            opp_pdir_l.append(state.pass_dir[idx_o])
            opp_is_lead_l.append(is_lead)
            opp_is_slough_l.append(is_slough)

        step_gpu(state, act)

    return {
        "n_hands": torch.tensor(N, dtype=torch.long),
        # Seat-0 live POV
        "s0_dense": torch.cat(s0_dense_l, dim=0),
        "s0_sparse": torch.cat(s0_sparse_l, dim=0),
        "s0_tac": torch.cat(s0_tac_l, dim=0),
        "s0_legal": torch.cat(s0_legal_l, dim=0),
        "s0_action": torch.cat(s0_action_l, dim=0),
        "s0_owner": torch.cat(s0_owner_l, dim=0),
        "s0_dom": torch.cat(s0_dom_l, dim=0),
        "s0_hand_idx": torch.cat(s0_hand_idx_l, dim=0),
        "s0_ply": torch.cat(s0_ply_l, dim=0),
        "s0_trick": torch.cat(s0_trick_l, dim=0),
        "s0_tlen": torch.cat(s0_tlen_l, dim=0),
        "s0_pdir": torch.cat(s0_pdir_l, dim=0),
        "s0_rating": torch.cat(s0_rating_l, dim=0),
        "s0_is_wta": torch.cat(s0_wta_l, dim=0),
        "s0_octx_h": torch.cat(s0_octx_h, dim=0),
        "s0_octx_th": torch.cat(s0_octx_th, dim=0),
        "s0_octx_cw": torch.cat(s0_octx_cw, dim=0),
        "s0_octx_qc": torch.cat(s0_octx_qc, dim=0),
        "s0_octx_qb": torch.cat(s0_octx_qb, dim=0),
        "s0_tgt_h": torch.cat(s0_tgt_h, dim=0),
        "s0_tgt_q": torch.cat(s0_tgt_q, dim=0),
        "s0_tgt_pts0": torch.cat(s0_tgt_pts0, dim=0),
        # Real human opponents (seats 1, 2, 3)
        "opp_dense": torch.cat(opp_dense_l, dim=0),
        "opp_sparse": torch.cat(opp_sparse_l, dim=0),
        "opp_tac": torch.cat(opp_tac_l, dim=0),
        "opp_legal": torch.cat(opp_legal_l, dim=0),
        "opp_action": torch.cat(opp_action_l, dim=0),
        "opp_hand_idx": torch.cat(opp_hand_idx_l, dim=0),
        "opp_ply": torch.cat(opp_ply_l, dim=0),
        "opp_trick": torch.cat(opp_trick_l, dim=0),
        "opp_tlen": torch.cat(opp_tlen_l, dim=0),
        "opp_pdir": torch.cat(opp_pdir_l, dim=0),
        "opp_is_lead": torch.cat(opp_is_lead_l, dim=0),
        "opp_is_slough": torch.cat(opp_is_slough_l, dim=0),
    }


# ---------------------------------------------------------------------------
# 1. BeliefNet Evaluation on Real PlayOK Human Hidden Hands
# ---------------------------------------------------------------------------

def _paired_hand_delta(
    vals_a: np.ndarray, vals_b: np.ndarray, hand_idx: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float, int]:
    """Compute paired hand-clustered mean delta (b - a) and SE across unique hands."""
    uniq = np.unique(hand_idx)
    if len(uniq) == 0:
        return 0.0, 0.0, 0
    if weights is None:
        weights = np.ones_like(vals_a, dtype=np.float64)
    # Hand-level weighted averages
    h_da = []
    for h in uniq:
        m = hand_idx == h
        w = weights[m].sum()
        if w > 0:
            h_da.append(float(((vals_b[m] - vals_a[m]) * weights[m]).sum() / w))
    arr = np.asarray(h_da, dtype=np.float64)
    if len(arr) <= 1:
        return float(arr.mean()) if len(arr) else 0.0, 0.0, len(arr)
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(len(arr))), len(arr)


@torch.no_grad()
def evaluate_belief_model(
    model_path: str | Path,
    traj: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a BeliefNet `.ihbn` on real PlayOK human hidden hands."""
    raw = Path(model_path).read_bytes()
    net = frozen_ihbn(raw, device)
    model_rid = getattr(net, "ihbn_rules_id", 3)

    dense = traj["s0_dense"]
    sparse = sparse_for_rules_id(traj["s0_sparse"], model_rid, 3)
    owner = traj["s0_owner"]
    dom = traj["s0_dom"]
    trick = traj["s0_trick"]
    pdir = traj["s0_pdir"]
    rating = traj["s0_rating"]
    hand_idx = traj["s0_hand_idx"]

    logits = net(dense, sparse)  # [M, 156]

    # 1. Exact capacity-constrained Gibbs DP (exact match to Rust neural_belief.rs!)
    _, dp_info = exact_dp_belief_loss_gpu(logits, owner, dom)
    dp_marg = dp_info["marginals"]  # [M, 52, 3]
    dp_logz = dp_info["logz"]       # [M]

    # Recompute exact per-row joint NLL and n_free cleanly
    allowed = torch.stack([(dom.long() & 1) != 0, (dom.long() & 2) != 0, (dom.long() & 4) != 0], dim=2)
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    n_free = free.sum(dim=1).float()
    own_safe = owner.long().clamp(0, 2)
    logits_3 = logits.float().view(-1, 52, 3)
    truth_sum = (logits_3.gather(2, own_safe.unsqueeze(2)).squeeze(2) * free.float()).sum(dim=1)
    row_joint_nll = dp_logz - truth_sum  # [M]

    # Per-card marginal NLL under exact DP marginals
    dp_p_true = dp_marg.gather(2, own_safe.unsqueeze(2)).squeeze(2).clamp_min(1e-12)
    dp_marg_nll_card = (-torch.log(dp_p_true) * free.float()).sum(dim=1)

    # 2. Sinkhorn capacity-calibrated marginals (v9-belief training objective)
    _, sk_info = sinkhorn_belief_loss_gpu(logits, owner, dom, diagnostics=True)
    sk_marg = sk_info["marginals"]
    sk_p_true = sk_marg.gather(2, own_safe.unsqueeze(2)).squeeze(2).clamp_min(1e-12)
    sk_nll_card = (-torch.log(sk_p_true) * free.float()).sum(dim=1)

    # 3. Exact Q♠ metrics (where Q♠ is unseen & ambiguous across >=2 opponents)
    qs_free = free[:, QS_INDEX]
    p_qs_dp = dp_marg[:, QS_INDEX, :]  # [M, 3]
    p_qs_sk = sk_marg[:, QS_INDEX, :]
    own_qs = own_safe[:, QS_INDEX]
    y_qs = F.one_hot(own_qs, 3).float()
    row_qs_brier_dp = (p_qs_dp - y_qs).square().sum(dim=1)
    row_qs_brier_sk = (p_qs_sk - y_qs).square().sum(dim=1)
    row_qs_nll_dp = -torch.log(p_qs_dp.gather(1, own_qs.unsqueeze(1)).squeeze(1).clamp_min(1e-12))
    row_qs_top1_dp = (p_qs_dp.argmax(dim=1) == own_qs).float()

    def _slice_stats(mask: torch.Tensor) -> dict[str, float]:
        m = mask.bool()
        tot_free = float(n_free[m].sum().item())
        qm = m & qs_free
        qn = int(qm.sum().item())
        return {
            "n_states": int(m.sum().item()),
            "n_free_cards": int(tot_free),
            "exact_nll_per_card": float(row_joint_nll[m].sum().item() / max(1.0, tot_free)),
            "exact_marg_nll": float(dp_marg_nll_card[m].sum().item() / max(1.0, tot_free)),
            "sinkhorn_nll": float(sk_nll_card[m].sum().item() / max(1.0, tot_free)),
            "qs_n": qn,
            "qs_brier_dp": float(row_qs_brier_dp[qm].mean().item()) if qn else float("nan"),
            "qs_brier_sinkhorn": float(row_qs_brier_sk[qm].mean().item()) if qn else float("nan"),
            "qs_nll_dp": float(row_qs_nll_dp[qm].mean().item()) if qn else float("nan"),
            "qs_top1_dp": float(row_qs_top1_dp[qm].mean().item()) if qn else float("nan"),
        }

    all_m = torch.ones_like(qs_free)
    slices = {
        "overall": _slice_stats(all_m),
        "early_t0_3": _slice_stats(trick <= 3),
        "mid_t4_7": _slice_stats((trick >= 4) & (trick <= 7)),
        "late_t8_11": _slice_stats(trick >= 8),
        "pass_hands": _slice_stats(pdir != 3),
        "hold_hands": _slice_stats(pdir == 3),
        "opp_lt_1200": _slice_stats((rating >= 0) & (rating < 1200)),
        "opp_ge_1200": _slice_stats(rating >= 1200),
    }

    return {
        "path": str(model_path),
        "rules_id": int(model_rid),
        "slices": slices,
        # Raw per-row arrays for paired hand-level significance tests
        "_row_joint_nll": row_joint_nll.cpu().numpy(),
        "_row_n_free": n_free.cpu().numpy(),
        "_row_qs_brier": row_qs_brier_dp.cpu().numpy(),
        "_row_qs_free": qs_free.cpu().numpy().astype(np.float64),
        "_hand_idx": hand_idx.cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# 2. PlayNet Evaluation on Real PlayOK Human Plays & Hand Outcomes
# ---------------------------------------------------------------------------

def _expected_points_from_value_logits(
    vl: torch.Tensor,
    h_rel: torch.Tensor,
    table_hearts: torch.Tensor,
    candidate_w: torch.Tensor,
    queen_completed: torch.Tensor,
    queen_bundled: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Marginalize exact 149-dim value logits -> (exp_pts_seat0 [M], p_moon_cls [M,5], p_q [M,4])."""
    vl = vl.float()
    B = vl.shape[0]
    dev = vl.device
    eye4 = torch.eye(4, device=dev, dtype=torch.bool)
    eye4_f = torch.eye(4, device=dev, dtype=torch.float32)
    heart_p = torch.as_tensor(HEART_P_NP, device=dev, dtype=torch.float32)  # [9, 4]

    cls_logits = vl[:, :5]
    comp = vl[:, 5:].reshape(B, 4, 4, 9)  # [B, w, q, k]
    h_f = h_rel.float()
    th_tab = table_hearts.float()
    b = h_f[:, None, :] + eye4_f[None, :, :] * th_tab[:, None, None]  # [B, 4, 4]
    b_sum = h_f.sum(dim=1) + th_tab
    R = (13.0 - b_sum).clamp(0.0, 13.0)  # [B]

    done = queen_completed >= 0
    q_done_safe = queen_completed.long().clamp(0, 3)
    q_allowed = (~done[:, None, None]) | eye4[q_done_safe][:, None, :]
    q_allowed = torch.where(queen_bundled[:, None, None], eye4[None], q_allowed)
    allowed_wq = candidate_w[:, :, None] & q_allowed  # [B, 4, 4]

    conc = (b_sum[:, None, None] - b) == 0.0  # [B, 4, 4]
    # 1 - p_q^R > 0 for non-moon
    p_q_k = heart_p.T[None, None, :, :]  # [1, 1, 4, 9]
    one_minus = (1.0 - p_q_k.pow(R[:, None, None, None])).clamp(0.0, 1.0)
    m_gt = (~conc[:, :, :, None]) | (one_minus > 1e-12)
    comp_allowed = allowed_wq[:, :, :, None] & m_gt
    comp_allowed_flat = comp_allowed.reshape(B, 144)
    any_comp = comp_allowed_flat.any(dim=1)

    moon_elig = (allowed_wq & conc).any(dim=1)
    class_allowed = torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)
    class_allowed_safe = class_allowed.clone()
    class_allowed_safe[:, 0] = class_allowed[:, 0] | (~class_allowed.any(dim=1))
    p_cls = F.softmax(cls_logits.masked_fill(~class_allowed_safe, -1e9), dim=1)  # [B, 5]

    comp_allowed_safe = comp_allowed_flat.clone()
    comp_allowed_safe[:, 0] = comp_allowed_flat[:, 0] | (~any_comp)
    p_comp = F.softmax(comp.reshape(B, 144).masked_fill(~comp_allowed_safe, -1e9), dim=1).view(B, 4, 4, 9)

    p_q_normal = p_comp.sum(dim=(1, 3))  # [B, 4]
    p_q = p_cls[:, 1:] + p_cls[:, :1] * p_q_normal

    # Expected seat-0 raw hearts & points under normal branch:
    # For cell (w, q, k), base seat-0 hearts = b[:, w, 0], expected remaining hearts = R * heart_p[k, 0]
    # (ignoring tiny moon-exclusion truncation adjustment for seat-0 mean, exact for >99% mass)
    exp_h0_cell = b[:, :, 0:1, None] + R[:, None, None, None] * heart_p[None, None, None, :, 0]  # [B,4,1,9]
    is_q0 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).view(1, 1, 4, 1)
    exp_pts0_cell = exp_h0_cell + 13.0 * is_q0  # [B, 4, 4, 9]
    exp_pts0_normal = (p_comp * exp_pts0_cell).sum(dim=(1, 2, 3))  # [B]
    # Under moon branch: raw points taken by seat 0 is 26 if seat 0 shoots, 0 otherwise
    exp_pts0 = p_cls[:, 0] * exp_pts0_normal + p_cls[:, 1] * 26.0
    return exp_pts0, p_cls, p_q


@torch.no_grad()
def evaluate_play_model(
    model_path: str | Path,
    traj: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a PlayNet `.ihbn` on real PlayOK human plays + real PlayOK outcomes."""
    raw = Path(model_path).read_bytes()
    net = frozen_ihbn(raw, device)
    model_rid = getattr(net, "ihbn_rules_id", 3)
    vloss = ValueLossGPU().to(device)

    # --- A. Real-Human Opponent Policy (seats 1, 2, 3) ---
    opp_sp = sparse_for_rules_id(traj["opp_sparse"], model_rid, 3)
    opp_pol, _ = net(traj["opp_dense"], opp_sp, traj["opp_tac"], policy_only=True)
    opp_legal = traj["opp_legal"]
    opp_act = traj["opp_action"]
    opp_masked = opp_pol.float().masked_fill(~opp_legal, -1e9)
    opp_logp = F.log_softmax(opp_masked, dim=1)
    opp_probs = opp_logp.exp()
    opp_nll = -opp_logp.gather(1, opp_act.unsqueeze(1)).squeeze(1)
    opp_p_act = opp_probs.gather(1, opp_act.unsqueeze(1)).squeeze(1)
    opp_top1 = (opp_masked.argmax(dim=1) == opp_act).float()
    top2_idx = opp_masked.topk(2, dim=1).indices
    opp_top2 = (top2_idx == opp_act.unsqueeze(1)).any(dim=1).float()
    opp_ent = -(opp_probs * torch.log(opp_probs.clamp_min(1e-12))).sum(dim=1)
    legal_cnt = opp_legal.sum(dim=1)
    non_forced = legal_cnt >= 2

    # Grid-search temperature calibration on non-forced human plays (separates sharpness from direction)
    nf_masked = opp_masked[non_forced]
    nf_act = opp_act[non_forced]
    best_temp, best_cal_nll = 1.0, float("inf")
    for temp in (0.7, 0.85, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        cnll = float(-F.log_softmax(nf_masked / temp, dim=1).gather(1, nf_act.unsqueeze(1)).mean().item())
        if cnll < best_cal_nll:
            best_cal_nll, best_temp = cnll, temp

    def _pol_stats(mask: torch.Tensor) -> dict[str, float]:
        m = mask.bool()
        n = int(m.sum().item())
        if n == 0:
            return {"n": 0}
        nll_m = float(opp_nll[m].mean().item())
        return {
            "n": n,
            "avg_legal": float(legal_cnt[m].float().mean().item()),
            "top1": float(opp_top1[m].mean().item()),
            "top2": float(opp_top2[m].mean().item()),
            "nll": nll_m,
            "perplexity": float(math.exp(min(nll_m, 20.0))),
            "mean_prob": float(opp_p_act[m].mean().item()),
            "entropy": float(opp_ent[m].mean().item()),
        }

    opp_trick = traj["opp_trick"]
    opp_pdir = traj["opp_pdir"]
    opp_lead = traj["opp_is_lead"]
    opp_slough = traj["opp_is_slough"]
    opp_policy = {
        "non_forced_all": {**_pol_stats(non_forced), "cal_temp": best_temp, "cal_nll": best_cal_nll},
        "all_plays": _pol_stats(torch.ones_like(non_forced)),
        "nf_early_t0_3": _pol_stats(non_forced & (opp_trick <= 3)),
        "nf_mid_t4_7": _pol_stats(non_forced & (opp_trick >= 4) & (opp_trick <= 7)),
        "nf_late_t8_11": _pol_stats(non_forced & (opp_trick >= 8)),
        "nf_lead": _pol_stats(non_forced & opp_lead),
        "nf_follow": _pol_stats(non_forced & (~opp_lead) & (~opp_slough)),
        "nf_slough": _pol_stats(non_forced & opp_slough),
        "nf_hold_exact": _pol_stats(non_forced & (opp_pdir == 3)),
        "nf_pass_partial": _pol_stats(non_forced & (opp_pdir != 3)),
    }

    # --- B. Seat-0 (gm-ultra) Policy Agreement + Real-PlayOK Value Calibration ---
    s0_sp = sparse_for_rules_id(traj["s0_sparse"], model_rid, 3)
    s0_pol, s0_val = net(traj["s0_dense"], s0_sp, traj["s0_tac"], policy_only=False)
    s0_legal = traj["s0_legal"]
    s0_act = traj["s0_action"]
    s0_nf = s0_legal.sum(dim=1) >= 2
    s0_masked = s0_pol.float().masked_fill(~s0_legal, -1e9)
    s0_logp = F.log_softmax(s0_masked, dim=1)
    s0_nll = -s0_logp.gather(1, s0_act.unsqueeze(1)).squeeze(1)
    s0_top1 = (s0_masked.argmax(dim=1) == s0_act).float()

    s0_policy = {
        "non_forced_n": int(s0_nf.sum().item()),
        "top1_vs_gmultra": float(s0_top1[s0_nf].mean().item()),
        "nll_vs_gmultra": float(s0_nll[s0_nf].mean().item()),
    }

    # Exact ValueLossGPU on real PlayOK outcomes
    val_nll, val_ev_brier = vloss(
        s0_val,
        traj["s0_octx_h"],
        traj["s0_octx_th"],
        traj["s0_octx_cw"],
        traj["s0_octx_qc"],
        traj["s0_octx_qb"],
        traj["s0_tgt_h"],
        traj["s0_tgt_q"],
        return_event_brier=True,
    )
    exp_pts0, p_cls, p_q = _expected_points_from_value_logits(
        s0_val,
        traj["s0_octx_h"],
        traj["s0_octx_th"],
        traj["s0_octx_cw"],
        traj["s0_octx_qc"],
        traj["s0_octx_qb"],
    )
    tq = traj["s0_tgt_q"].long()
    th = traj["s0_tgt_h"].float()
    is_moon = th.gather(1, tq.unsqueeze(1)).squeeze(1) >= 12.5
    moon_cls = torch.where(is_moon, tq + 1, 0)
    err_moon = (p_cls - F.one_hot(moon_cls, 5).float()).square().sum(dim=1)
    err_q = (p_q - F.one_hot(tq, 4).float()).square().sum(dim=1)
    actual_pts0 = traj["s0_tgt_pts0"].float()
    pts_err = exp_pts0 - actual_pts0

    s0_trick = traj["s0_trick"]
    s0_tlen = traj["s0_tlen"]
    s0_is_wta = traj["s0_is_wta"]
    empty_leaf_7_10 = (s0_tlen == 0) & (s0_trick >= 7) & (s0_trick <= 10)

    def _val_stats(mask: torch.Tensor) -> dict[str, float]:
        m = mask.bool()
        n = int(m.sum().item())
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "outcome_nll": float(val_nll[m].mean().item()),
            "event_brier": float(val_ev_brier[m].mean().item()),
            "qs_captor_brier": float(err_q[m].mean().item()),
            "moon_brier": float(err_moon[m].mean().item()),
            "pts_mae": float(pts_err[m].abs().mean().item()),
            "pts_rmse": float(pts_err[m].square().mean().sqrt().item()),
            "pts_bias": float(pts_err[m].mean().item()),
        }

    value_cal = {
        "all_t0_11": _val_stats(torch.ones_like(s0_nf)),
        "early_t0_3": _val_stats(s0_trick <= 3),
        "mid_t4_7": _val_stats((s0_trick >= 4) & (s0_trick <= 7)),
        "late_t8_11": _val_stats(s0_trick >= 8),
        "empty_leaf_t7_10": _val_stats(empty_leaf_7_10),
        "pairwise_hands": _val_stats(~s0_is_wta),
        "wta_hands": _val_stats(s0_is_wta),
    }

    return {
        "path": str(model_path),
        "rules_id": int(model_rid),
        "opp_policy": opp_policy,
        "s0_policy": s0_policy,
        "value_cal": value_cal,
        # Raw arrays for paired significance tests
        "_opp_top1": opp_top1[non_forced].cpu().numpy(),
        "_opp_nll": opp_nll[non_forced].cpu().numpy(),
        "_opp_hand_idx": traj["opp_hand_idx"][non_forced].cpu().numpy(),
        "_val_nll": val_nll.cpu().numpy(),
        "_val_ev_brier": val_ev_brier.cpu().numpy(),
        "_val_hand_idx": traj["s0_hand_idx"].cpu().numpy(),
        "_leaf_nll": val_nll[empty_leaf_7_10].cpu().numpy(),
        "_leaf_ev_brier": val_ev_brier[empty_leaf_7_10].cpu().numpy(),
        "_leaf_hand_idx": traj["s0_hand_idx"][empty_leaf_7_10].cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# 3. Real-Human Pass Pattern Statistics vs PassNet & human_meta_pass_gpu
# ---------------------------------------------------------------------------

def summarize_pass_triples(triples: np.ndarray) -> dict[str, float]:
    """Compute interpretable pass-tendency rates from `[M, 3]` card indices (0..51)."""
    M = int(triples.shape[0])
    if M == 0:
        return {"n": 0}
    suits = triples // 13
    ranks = triples % 13
    has_qs = (triples == QS_INDEX).any(axis=1)
    has_as = (triples == 38).any(axis=1)
    has_ks = (triples == 37).any(axis=1)
    has_ak_sp = has_as | has_ks
    has_2c = (triples == TWO_CLUBS_INDEX).any(axis=1)
    is_heart = suits == 3
    high_h = (is_heart & (ranks >= 10)).sum(axis=1)   # Q/K/A ♥
    mid_h = (is_heart & (ranks >= 5) & (ranks <= 9)).sum(axis=1)  # 7..J ♥
    low_h = (is_heart & (ranks <= 4)).sum(axis=1)     # 2..6 ♥
    minor = suits <= 1
    high_minor = (minor & (ranks >= 10)).sum(axis=1)  # Q/K/A C/D
    aces = (ranks == 12).sum(axis=1)
    low_non_h = ((~is_heart) & (ranks <= 4)).sum(axis=1)
    same_suit_3 = (suits[:, 0] == suits[:, 1]) & (suits[:, 1] == suits[:, 2])
    pts = ((triples == QS_INDEX).astype(np.int32) * 13 + is_heart.astype(np.int32)).sum(axis=1)

    flat_suits = suits.ravel()
    return {
        "n": M,
        "qs_pass_rate": float(has_qs.mean()),           # P(Q♠ in passed 3) [dealt=0.25 -> conditional ~ 4x]
        "as_pass_rate": float(has_as.mean()),
        "ks_pass_rate": float(has_ks.mean()),
        "ak_spades_rate": float(has_ak_sp.mean()),
        "ah_pass_rate": float((triples == 51).any(axis=1).mean()),
        "kh_pass_rate": float((triples == 50).any(axis=1).mean()),
        "qh_pass_rate": float((triples == 49).any(axis=1).mean()),
        "2c_pass_rate": float(has_2c.mean()),
        "avg_high_hearts": float(high_h.mean()),
        "avg_mid_hearts": float(mid_h.mean()),
        "avg_low_hearts": float(low_h.mean()),
        "avg_total_hearts": float(is_heart.sum(axis=1).mean()),
        "avg_high_minors": float(high_minor.mean()),
        "avg_aces": float(aces.mean()),
        "avg_low_non_hearts": float(low_non_h.mean()),
        "same_suit_3_rate": float(same_suit_3.mean()),
        "mean_rank_2_14": float((ranks + 2).mean()),
        "mean_penalty_pts": float(pts.mean()),
        "share_clubs": float((flat_suits == 0).mean()),
        "share_diamonds": float((flat_suits == 1).mean()),
        "share_spades": float((flat_suits == 2).mean()),
        "share_hearts": float((flat_suits == 3).mean()),
    }


@torch.no_grad()
def evaluate_pass_patterns(
    pass_samples: list[HumanPassSample],
    pass_model_path: str | Path | None,
    device: torch.device,
    sim_deals: int = 2500,
) -> dict[str, Any]:
    """Compare real PlayOK human received passes vs PassNet, human_meta_pass_gpu, and gm-ultra."""
    human_triples = np.array([s.received for s in pass_samples], dtype=np.int64)
    human_dirs = np.array([s.pass_dir for s in pass_samples], dtype=np.int64)

    out: dict[str, Any] = {
        "real_human_all": summarize_pass_triples(human_triples),
        "real_human_by_dir": {
            INT_TO_PASS_DIR[d]: summarize_pass_triples(human_triples[human_dirs == d])
            for d in (0, 1, 2)
        },
    }

    # Live gm-ultra passed_out on the same hands
    bot_po = [s.passed_out for s in pass_samples if s.passed_out is not None]
    if bot_po:
        out["live_gmultra_passed"] = summarize_pass_triples(np.array(bot_po, dtype=np.int64))

    # Simulate synthetic human_meta_pass_gpu & shipped PassNet on identical random non-hold deals
    gen = torch.Generator(device=device).manual_seed(2026)
    pre_hands, pdir, mscores = deal_hands_gpu(sim_deals, device, rules_id=3, target_score=75, generator=gen)
    # Force balanced left/right/across (0, 1, 2)
    pdir = torch.arange(sim_deals, device=device, dtype=torch.long) % 3
    tb = _EnvTables.get(device)

    hm_pass = human_meta_pass_gpu(pre_hands).reshape(-1, 3).cpu().numpy()
    out["synthetic_human_meta_gpu"] = summarize_pass_triples(hm_pass)

    if pass_model_path is not None and Path(pass_model_path).is_file():
        pnet = frozen_ihbn(Path(pass_model_path).read_bytes(), device)
        p_rid = getattr(pnet, "ihbn_rules_id", 2)
        pnet_triples = []
        for seat in range(4):
            h52, g54, hc13 = encode_pass_obs_gpu(pre_hands, seat, pdir, mscores, target_score=75, rules_id=p_rid)
            scores_286 = pnet(h52, g54, hc13, pdir)
            best_t = scores_286.argmax(dim=1)
            chosen_idx = tb.triples[best_t]  # [B, 3]
            chosen_cards = hc13.gather(1, chosen_idx)
            pnet_triples.append(chosen_cards.cpu().numpy())
        out["shipped_passnet"] = summarize_pass_triples(np.concatenate(pnet_triples, axis=0))

        # Check shipped PassNet agreement with live gm-ultra on logged initial_hands!
        ih_samples = [s for s in pass_samples if s.initial_hand_s0 is not None and s.passed_out is not None]
        if ih_samples:
            M = len(ih_samples)
            ih_b = torch.zeros((M, 4, 52), device=device, dtype=torch.bool)
            ih_dir = torch.tensor([s.pass_dir for s in ih_samples], device=device, dtype=torch.long)
            ih_sc = torch.tensor([s.start_match_scores for s in ih_samples], device=device, dtype=torch.long)
            ih_tgt = torch.tensor([s.target_score for s in ih_samples], device=device, dtype=torch.long)
            for i, s in enumerate(ih_samples):
                ih_b[i, 0, list(s.initial_hand_s0)] = True  # type: ignore[arg-type]
            h52, g54, hc13 = encode_pass_obs_gpu(ih_b, 0, ih_dir, ih_sc, target_score=ih_tgt, rules_id=p_rid)  # type: ignore[arg-type]
            scores_286 = pnet(h52, g54, hc13, ih_dir)
            pred_cards = hc13.gather(1, tb.triples[scores_286.argmax(dim=1)]).cpu().numpy()
            exact_match = 0
            card_overlap = []
            for i, s in enumerate(ih_samples):
                ov = len(set(pred_cards[i].tolist()) & set(s.passed_out))  # type: ignore[arg-type]
                card_overlap.append(ov)
                if ov == 3:
                    exact_match += 1
            out["passnet_vs_gmultra_live"] = {
                "n": M,
                "exact_3of3_match": exact_match / M,
                "mean_card_overlap_of_3": float(np.mean(card_overlap)),
            }

    # Quantify reality gap between real humans and synthetic human_meta_pass_gpu
    gap_keys = [
        "qs_pass_rate", "as_pass_rate", "ks_pass_rate", "ah_pass_rate",
        "kh_pass_rate", "qh_pass_rate", "2c_pass_rate", "same_suit_3_rate",
        "avg_high_hearts", "avg_mid_hearts", "avg_low_hearts", "avg_high_minors",
    ]
    rh = out["real_human_all"]
    sh = out["synthetic_human_meta_gpu"]
    gaps = {k: round(rh[k] - sh[k], 4) for k in gap_keys}
    out["reality_gap_real_minus_synth"] = gaps
    out["reality_gap_l1"] = float(sum(abs(v) for v in gaps.values()) / len(gaps))
    return out


# ---------------------------------------------------------------------------
# Pretty Printing & CLI
# ---------------------------------------------------------------------------

def _fmt_delta(delta: float, se: float, lower_is_better: bool = True) -> str:
    good = (delta < 0) if lower_is_better else (delta > 0)
    z = abs(delta) / se if se > 1e-12 else 0.0
    sig = "***" if z >= 3.29 else ("**" if z >= 2.58 else ("*" if z >= 1.96 else ""))
    tag = "BETTER" if good else "WORSE"
    return f"{delta:+.4f} +/- {se:.4f} ({tag}{sig})"


def print_report(
    audit: Counter,
    hands: list[CleanPlayOKHand],
    bel_results: dict[str, dict[str, Any]],
    play_results: dict[str, dict[str, Any]],
    pass_report: dict[str, Any],
    v8_key: str | None = None,
    v10_key: str | None = None,
) -> None:
    print("=" * 84)
    print("PLAYOK IN-THE-WILD HUMAN BENCHMARK (EXACT 4-PLAYER RECONSTRUCTION)")
    print("=" * 84)
    ratings = [r for h in hands for r in h.opp_ratings if r is not None]
    obj_cnt = Counter(h.objective for h in hands)
    tgt_cnt = Counter(h.target_score for h in hands)
    dir_cnt = Counter(INT_TO_PASS_DIR[h.pass_dir] for h in hands)
    print(
        f"Logs: {audit['total_lines']} total | {audit['clean_complete']} clean complete 13-trick hands "
        f"(skipped: {audit['incomplete_tricks']} incomplete, {audit['illegal_play']} illegal, "
        f"{audit['pass_seat_mismatch']} pass-mismatch)"
    )
    print(
        f"Dataset: {len(hands) * 12:,} seat-0 belief/value states | {len(hands) * 36:,} real-human plays (t0..11) | "
        f"{pass_report['real_human_all']['n']} real-human received passes"
    )
    print(
        f"Mix: objectives={dict(obj_cnt)} | targets={dict(tgt_cnt)} | pass_dirs={dict(dir_cnt)}"
    )
    if ratings:
        med = sorted(ratings)[len(ratings) // 2]
        print(
            f"PlayOK Opponent Ratings (n={len(ratings)}): min={min(ratings)}, med={med}, "
            f"mean={sum(ratings)/len(ratings):.1f}, max={max(ratings)}"
        )

    # --- BeliefNet ---
    if bel_results:
        print("\n" + "-" * 84)
        print("1. BELIEFNET ON REAL PLAYOK HUMAN HIDDEN HANDS (EXACT GIBBS DP + SINKHORN)")
        print("-" * 84)
        hdr = f"{'Model / Slice':<26} {'DP NLL/c':>9} {'Sk NLL/c':>9} {'Q♠ Brier':>9} {'Q♠ NLL':>8} {'Q♠ Top1':>8} {'Q♠ N':>6}"
        print(hdr)
        print("-" * len(hdr))
        for name, res in bel_results.items():
            ov = res["slices"]["overall"]
            print(
                f"{name + ' [OVERALL]':<26} {ov['exact_nll_per_card']:9.4f} {ov['sinkhorn_nll']:9.4f} "
                f"{ov['qs_brier_dp']:9.4f} {ov['qs_nll_dp']:8.4f} {ov['qs_top1_dp']*100:7.2f}% {ov['qs_n']:6d}"
            )
            for sl_name in ("early_t0_3", "mid_t4_7", "late_t8_11", "pass_hands", "hold_hands", "opp_lt_1200", "opp_ge_1200"):
                s = res["slices"][sl_name]
                print(
                    f"  └─ {sl_name:<21} {s['exact_nll_per_card']:9.4f} {s['sinkhorn_nll']:9.4f} "
                    f"{s['qs_brier_dp']:9.4f} {s['qs_nll_dp']:8.4f} {s['qs_top1_dp']*100:7.2f}% {s['qs_n']:6d}"
                )
        if v8_key in bel_results and v10_key in bel_results:
            a, b = bel_results[v8_key], bel_results[v10_key]
            d_nll, se_nll, nh = _paired_hand_delta(
                a["_row_joint_nll"] / np.maximum(a["_row_n_free"], 1.0),
                b["_row_joint_nll"] / np.maximum(b["_row_n_free"], 1.0),
                a["_hand_idx"],
                weights=a["_row_n_free"],
            )
            d_qs, se_qs, nh_q = _paired_hand_delta(
                a["_row_qs_brier"], b["_row_qs_brier"], a["_hand_idx"], weights=a["_row_qs_free"],
            )
            print(f"\nPaired Hand-Level Delta ({v10_key} - {v8_key}):")
            print(f"  Exact Hidden-Hand NLL/card ({nh} hands):   {_fmt_delta(d_nll, se_nll, lower_is_better=True)}")
            print(f"  Exact Real-Human Q♠ Brier ({nh_q} hands): {_fmt_delta(d_qs, se_qs, lower_is_better=True)}")

    # --- PlayNet ---
    if play_results:
        print("\n" + "-" * 84)
        print("2A. PLAYNET ON REAL PLAYOK HUMAN OPPONENT PLAYS (NON-FORCED LEGAL>=2)")
        print("-" * 84)
        hdr = f"{'Model / Slice':<26} {'Top-1':>8} {'Top-2':>8} {'Pol NLL':>9} {'PPL':>7} {'MeanP':>8} {'AvgLeg':>7} {'N':>7}"
        print(hdr)
        print("-" * len(hdr))
        for name, res in play_results.items():
            op = res["opp_policy"]["non_forced_all"]
            print(
                f"{name + ' [HUMAN NF]':<26} {op['top1']*100:7.2f}% {op['top2']*100:7.2f}% "
                f"{op['nll']:9.4f} {op['perplexity']:7.3f} {op['mean_prob']*100:7.2f}% {op['avg_legal']:7.2f} {op['n']:7d}"
            )
            for sl in ("nf_early_t0_3", "nf_mid_t4_7", "nf_late_t8_11", "nf_lead", "nf_follow", "nf_slough", "nf_hold_exact"):
                s = res["opp_policy"][sl]
                print(
                    f"  └─ {sl:<21} {s['top1']*100:7.2f}% {s['top2']*100:7.2f}% "
                    f"{s['nll']:9.4f} {s['perplexity']:7.3f} {s['mean_prob']*100:7.2f}% {s['avg_legal']:7.2f} {s['n']:7d}"
                )
            s0p = res["s0_policy"]
            print(
                f"  └─ {'cal_temp / entropy':<21} T={op['cal_temp']:<4.2f} H={op['entropy']:5.3f} "
                f"calNLL={op['cal_nll']:6.4f}"
            )
            print(
                f"  └─ {'seat0_vs_gmultra':<21} {s0p['top1_vs_gmultra']*100:7.2f}% {'-':>8} "
                f"{s0p['nll_vs_gmultra']:9.4f} {'-':>7} {'-':>8} {'-':>7} {s0p['non_forced_n']:7d}"
            )

        print("\n" + "-" * 84)
        print("2B. PLAYNET VALUE CALIBRATION ON EXACT PLAYOK HAND OUTCOMES (SEAT-0 POV)")
        print("-" * 84)
        hdr = f"{'Model / Slice':<26} {'Val NLL':>8} {'EvBrier':>8} {'Q♠Brier':>8} {'MnBrier':>8} {'PtsMAE':>7} {'PtsBias':>8} {'N':>6}"
        print(hdr)
        print("-" * len(hdr))
        for name, res in play_results.items():
            vc = res["value_cal"]
            for sl, label in (
                ("all_t0_11", f"{name} [ALL t0..11]"),
                ("early_t0_3", "  └─ early_t0_3"),
                ("mid_t4_7", "  └─ mid_t4_7"),
                ("late_t8_11", "  └─ late_t8_11"),
                ("empty_leaf_t7_10", "  └─ empty_leaf_t7_10"),
                ("pairwise_hands", "  └─ pairwise_hands"),
                ("wta_hands", "  └─ wta_hands"),
            ):
                s = vc[sl]
                print(
                    f"{label:<26} {s['outcome_nll']:8.4f} {s['event_brier']:8.4f} "
                    f"{s['qs_captor_brier']:8.4f} {s['moon_brier']:8.4f} "
                    f"{s['pts_mae']:7.3f} {s['pts_bias']:+8.3f} {s['n']:6d}"
                )
        if v8_key in play_results and v10_key in play_results:
            a, b = play_results[v8_key], play_results[v10_key]
            dt1, set1, nh_p = _paired_hand_delta(a["_opp_top1"], b["_opp_top1"], a["_opp_hand_idx"])
            dpn, sepn, _ = _paired_hand_delta(a["_opp_nll"], b["_opp_nll"], a["_opp_hand_idx"])
            dvn, sevn, nh_v = _paired_hand_delta(a["_val_nll"], b["_val_nll"], a["_val_hand_idx"])
            dvb, sevb, _ = _paired_hand_delta(a["_val_ev_brier"], b["_val_ev_brier"], a["_val_hand_idx"])
            dln, seln, nh_l = _paired_hand_delta(a["_leaf_nll"], b["_leaf_nll"], a["_leaf_hand_idx"])
            dlb, selb, _ = _paired_hand_delta(a["_leaf_ev_brier"], b["_leaf_ev_brier"], a["_leaf_hand_idx"])
            print(f"\nPaired Hand-Level Delta ({v10_key} - {v8_key}):")
            print(f"  Human Opponent Top-1 ({nh_p} hands):       {_fmt_delta(dt1, set1, lower_is_better=False)}")
            print(f"  Human Opponent Policy NLL ({nh_p} hands):  {_fmt_delta(dpn, sepn, lower_is_better=True)}")
            print(f"  Value Outcome NLL t0..11 ({nh_v} hands):   {_fmt_delta(dvn, sevn, lower_is_better=True)}")
            print(f"  Value Event Brier t0..11 ({nh_v} hands):   {_fmt_delta(dvb, sevb, lower_is_better=True)}")
            print(f"  Empty-Leaf t7..10 NLL ({nh_l} hands):      {_fmt_delta(dln, seln, lower_is_better=True)}")
            print(f"  Empty-Leaf t7..10 EvBrier ({nh_l} hands):  {_fmt_delta(dlb, selb, lower_is_better=True)}")

    # --- Pass Patterns ---
    print("\n" + "-" * 84)
    print("3. REAL PLAYOK HUMAN PASS PATTERNS VS PASSNET & SYNTHETIC HUMAN-META")
    print("-" * 84)
    cols = [
        ("Real PlayOK", pass_report["real_human_all"]),
        ("Synth HMeta", pass_report["synthetic_human_meta_gpu"]),
    ]
    if "shipped_passnet" in pass_report:
        cols.append(("PassNet v5", pass_report["shipped_passnet"]))
    if "live_gmultra_passed" in pass_report:
        cols.append(("Live gm-u", pass_report["live_gmultra_passed"]))
    hdr = f"{'Metric':<22}" + "".join(f"{c[0]:>14}" for c in cols)
    print(hdr)
    print("-" * len(hdr))
    rows_spec = [
        ("n_passes", "n", "{:14d}"),
        ("Q♠ passed (%)", "qs_pass_rate", "{:13.1f}%"),
        ("A♠ passed (%)", "as_pass_rate", "{:13.1f}%"),
        ("K♠ passed (%)", "ks_pass_rate", "{:13.1f}%"),
        ("A♠ or K♠ (%)", "ak_spades_rate", "{:13.1f}%"),
        ("A♥ passed (%)", "ah_pass_rate", "{:13.1f}%"),
        ("K♥ passed (%)", "kh_pass_rate", "{:13.1f}%"),
        ("Q♥ passed (%)", "qh_pass_rate", "{:13.1f}%"),
        ("2♣ passed (%)", "2c_pass_rate", "{:13.1f}%"),
        ("Avg High ♥ (QKA)", "avg_high_hearts", "{:14.3f}"),
        ("Avg Mid ♥ (7-J)", "avg_mid_hearts", "{:14.3f}"),
        ("Avg Low ♥ (2-6)", "avg_low_hearts", "{:14.3f}"),
        ("Avg High C/D (QKA)", "avg_high_minors", "{:14.3f}"),
        ("Avg Low non-♥ (2-6)", "avg_low_non_hearts", "{:14.3f}"),
        ("3-Same-Suit (%)", "same_suit_3_rate", "{:13.1f}%"),
        ("Mean Rank (2..14)", "mean_rank_2_14", "{:14.2f}"),
        ("Mean Penalty Pts", "mean_penalty_pts", "{:14.2f}"),
        ("Suit Share C/D/S/H", "_suits", None),
    ]
    for label, key, fmt in rows_spec:
        parts = [f"{label:<22}"]
        for _, d in cols:
            if key == "_suits":
                parts.append(
                    f"{d['share_clubs']*100:3.0f}/{d['share_diamonds']*100:2.0f}/"
                    f"{d['share_spades']*100:2.0f}/{d['share_hearts']*100:2.0f}"
                )
                parts[-1] = f"{parts[-1]:>14}"
            elif fmt and "%" in fmt:
                parts.append(fmt.format(d[key] * 100.0))
            elif fmt:
                parts.append(fmt.format(d[key]))
        print("".join(parts))

    print("\nReal PlayOK Human Passes by Direction (left / right / across):")
    for dname in ("left", "right", "across"):
        s = pass_report["real_human_by_dir"][dname]
        print(
            f"  {dname:<7} (n={s['n']:3d}): Q♠={s['qs_pass_rate']*100:4.1f}% | A♠/K♠={s['ak_spades_rate']*100:4.1f}% | "
            f"Hi♥={s['avg_high_hearts']:.2f} | Mid♥={s['avg_mid_hearts']:.2f} | Lo♥={s['avg_low_hearts']:.2f} | "
            f"HiC/D={s['avg_high_minors']:.2f} | 2♣={s['2c_pass_rate']*100:4.1f}% | Pts={s['mean_penalty_pts']:.2f}"
        )
    if "passnet_vs_gmultra_live" in pass_report:
        pg = pass_report["passnet_vs_gmultra_live"]
        print(
            f"Shipped PassNet vs Live gm-ultra (n={pg['n']}): "
            f"exact 3/3={pg['exact_3of3_match']*100:.1f}%, mean overlap={pg['mean_card_overlap_of_3']:.2f}/3"
        )
    print(f"Reality Gap L1 (Real PlayOK vs synthetic human_meta_pass_gpu): {pass_report['reality_gap_l1']:.4f}")


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(x) for x in obj]
    return obj


def _parse_labeled_paths(items: list[str] | None) -> list[tuple[str, Path]]:
    out = []
    for item in items or []:
        if "=" in item:
            lbl, p = item.split("=", 1)
            out.append((lbl.strip(), Path(p.strip())))
        else:
            p = Path(item.strip())
            out.append((p.stem, p))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PlayOK In-The-Wild Human Benchmark")
    ap.add_argument("--input", default="/tmp/live_hands_all.jsonl", help="Path to PlayOK live_hands JSONL")
    ap.add_argument("--v8-dir", default=str(REPO_ROOT / "models_v8"), help="Directory containing v8 *_latest.ihbn")
    ap.add_argument("--v10-dir", default=str(REPO_ROOT / "models"), help="Directory containing promoted *.ihbn")
    ap.add_argument("--belief", action="append", help="Extra labeled belief model: name=path.ihbn")
    ap.add_argument("--play", action="append", help="Extra labeled play model: name=path.ihbn")
    ap.add_argument("--pass-model", default=str(REPO_ROOT / "models" / "pass.ihbn"), help="PassNet .ihbn for comparison")
    ap.add_argument("--device", default="cpu", help="Torch device (cpu/cuda/mps)")
    ap.add_argument("--sim-deals", type=int, default=2500, help="Deals for synthetic pass comparison")
    ap.add_argument("--split", choices=("all", "val"), default="all", help="Evaluate all hands or strictly held-out 20% val split")
    ap.add_argument("--split-seed", type=int, default=42, help="Deterministic hand split seed (matches human_meta.py)")
    ap.add_argument("--split-val-frac", type=float, default=0.20, help="Val fraction (matches human_meta.py)")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    t0 = time.time()
    device = torch.device(args.device)
    hands, pass_samples, audit = load_clean_playok_hands(args.input)
    if args.split == "val":
        def _is_val(uid: str) -> bool:
            h = hashlib.sha256(f"{args.split_seed}:{uid}".encode("utf-8")).digest()
            return (int.from_bytes(h[:8], "little") / float(1 << 64)) < args.split_val_frac
        val_uids = {h.hand_uid for h in hands if _is_val(h.hand_uid)}
        hands = [h for h in hands if h.hand_uid in val_uids]
        pass_samples = [p for p in pass_samples if getattr(p, "hand_uid", None) in val_uids] or pass_samples
    if not hands:
        print(f"ERROR: No clean complete hands found in {args.input} (audit={dict(audit)})", file=sys.stderr)
        return 1

    traj = replay_playok_trajectories(hands, device)

    v8_dir = Path(args.v8_dir)
    v10_dir = Path(args.v10_dir)
    belief_specs: list[tuple[str, Path]] = []
    play_specs: list[tuple[str, Path]] = []

    if args.belief:
        belief_specs.extend(_parse_labeled_paths(args.belief))
    else:
        for lbl, p in (("v8", v8_dir / "belief_latest.ihbn"), ("v10", v10_dir / "belief.ihbn")):
            if p.is_file():
                belief_specs.append((lbl, p))

    if args.play:
        play_specs.extend(_parse_labeled_paths(args.play))
    else:
        for lbl, p in (("v8", v8_dir / "play_latest.ihbn"), ("v10", v10_dir / "play.ihbn")):
            if p.is_file():
                play_specs.append((lbl, p))

    bel_results = {lbl: evaluate_belief_model(p, traj, device) for lbl, p in belief_specs}
    play_results = {lbl: evaluate_play_model(p, traj, device) for lbl, p in play_specs}
    pass_report = evaluate_pass_patterns(pass_samples, args.pass_model, device, sim_deals=args.sim_deals)

    if "v8" in bel_results and "v10" in bel_results:
        v8_k, v10_k = "v8", "v10"
    elif len(belief_specs) >= 2:
        v8_k, v10_k = belief_specs[0][0], belief_specs[-1][0]
    elif len(play_specs) >= 2:
        v8_k, v10_k = play_specs[0][0], play_specs[-1][0]
    else:
        v8_k, v10_k = None, None
    print_report(audit, hands, bel_results, play_results, pass_report, v8_key=v8_k, v10_key=v10_k)
    print(f"\nElapsed: {time.time() - t0:.2f}s")

    if args.json_out:
        payload = {
            "input": str(args.input),
            "split": args.split,
            "audit": dict(audit),
            "n_clean_hands": len(hands),
            "belief": _strip_private(bel_results),
            "play": _strip_private(play_results),
            "pass_patterns": _strip_private(pass_report),
            "elapsed_sec": round(time.time() - t0, 3),
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
