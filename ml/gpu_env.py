"""100% GPU-vectorized Hearts Simulator, Canonical Encoder, Tactical Extractor & Heuristic Bot.

Runs `B = 1024..65536` concurrent 4-player Hearts hands entirely in GPU tensors with:
- Zero Python loops over batch `B`
- Zero `torch.nonzero` or `.item()` CPU-GPU syncs during stepping or observation encoding
- Fixed-shape `(dense_208, sparse_106)` observation encoding mathematically identical to
  `src/ml/obs.rs::sparse_indices_play` and `ml/obs.py::sparse_indices_play`
- Exact PlayNet v2 24-dim tactical features (`[B, 52, 24]`) matching `src/bots/nnue.rs`
- Exact Perfect-Information Oracle state (`[B, ORACLE_DIM]`) for PerfectDou PID training
- GPU-vectorized Fast Heuristic + Anti-Moon Exploiter Bot for league diversity & GPU Arena
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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

ORACLE_DIM = 360  # Perfect-information critic feature dimension


class _EnvTables:
    """Cached constant tensors per device (avoids recreating small tables every step)."""

    _cache: dict[torch.device, "_EnvTables"] = {}

    def __init__(self, device: torch.device):
        self.device = device
        self.arange4 = torch.arange(4, device=device, dtype=torch.long)
        self.arange13 = torch.arange(13, device=device, dtype=torch.long)
        self.arange52 = torch.arange(52, device=device, dtype=torch.long)
        self.suit_of_card = self.arange52 // 13          # [52] 0..3
        self.rank_of_card = self.arange52 % 13           # [52] 0..12
        self.rank_norm = self.rank_of_card.float() / 12.0
        self.is_heart = self.arange52 >= 39              # [52] bool
        self.is_qs = self.arange52 == QS_INDEX           # [52] bool
        self.is_ks_as = (self.arange52 == KS_INDEX) | (self.arange52 == AS_INDEX)
        self.is_penalty = self.is_heart | self.is_qs     # [52] bool
        self.card_points = torch.where(
            self.is_qs,
            torch.tensor(13, device=device, dtype=torch.long),
            self.is_heart.long(),
        )  # [52]
        self.global_offsets = torch.tensor(obs_mod.GLOBAL_OFFSETS, device=device, dtype=torch.long)  # [54]
        self.global_base_offsets = GLOBAL_BASE + self.global_offsets  # [54]
        self.pass_global_offsets = 52 + self.global_offsets           # [54]
        self.recip_rel_of_dir = torch.tensor([1, 3, 2, -1], device=device, dtype=torch.long)
        # Precomputed rank masks [13, 13] for fast GPU tactical features (below/above rank)
        r_row = self.arange13[:, None]
        r_col = self.arange13[None, :]
        self.below_rank_mat = r_col < r_row   # [13, 13] True where col < row
        self.above_rank_mat = r_col > r_row   # [13, 13] True where col > row
        # Card-level suit masks [4, 52]
        self.suit_card_mask = self.suit_of_card[None, :] == self.arange4[:, None]
        # 286 pass triples [286, 3]
        triples = [
            (i, j, k)
            for i in range(0, 11)
            for j in range(i + 1, 12)
            for k in range(j + 1, 13)
        ]
        self.triples = torch.tensor(triples, device=device, dtype=torch.long)  # [286, 3]
        pair_i = [i for i in range(13) for j in range(i + 1, 13)]
        pair_j = [j for i in range(13) for j in range(i + 1, 13)]
        self.pair_i = torch.tensor(pair_i, device=device, dtype=torch.long)
        self.pair_j = torch.tensor(pair_j, device=device, dtype=torch.long)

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

    # Core cards & pass tracking (absolute seats 0..3)
    hands: torch.Tensor          # [B, 4, 52] bool
    out_cards: torch.Tensor      # [B, 4, 52] bool (cards seat s passed out)
    in_cards: torch.Tensor       # [B, 4, 52] bool (cards seat s received)
    pass_dir: torch.Tensor       # [B] long in {0:Left, 1:Right, 2:Across, 3:Hold}
    match_scores: torch.Tensor   # [B, 4] int32 pre-hand match scores

    # Public play history (absolute seats)
    played_ord: torch.Tensor     # [B, 52] long (0 = unplayed, 1..52 = play ordinal)
    played_actor: torch.Tensor   # [B, 52] long (0..3 absolute seat, valid when played_ord > 0)
    voids: torch.Tensor          # [B, 4, 4] bool [b, abs_seat, suit]
    penalty_only: torch.Tensor   # [B, 4] bool [b, abs_seat]
    hand_points: torch.Tensor    # [B, 4] long [b, abs_seat]
    hearts_taken: torch.Tensor   # [B, 4] long [b, abs_seat]
    queen_captor: torch.Tensor   # [B] long (-1 if uncaptured, else abs_seat 0..3)
    hand_sizes: torch.Tensor     # [B, 4] long

    # Trick & turn tracking
    opening_leader: torch.Tensor  # [B] long abs_seat of 2♣ holder
    current_leader: torch.Tensor  # [B] long abs_seat leading current trick
    hearts_broken: torch.Tensor   # [B] bool
    cur_trick_cards: torch.Tensor # [B, 4] long (-1 when not yet played in trick)
    cur_trick_winner: torch.Tensor # [B] long (abs_seat currently winning, or 4 if trick_len==0)
    cur_trick_win_rank: torch.Tensor # [B] long (rank 0..12 of current winning card)
    cur_trick_pts: torch.Tensor   # [B] long
    cur_trick_has_qs: torch.Tensor # [B] bool
    step_idx: int                 # 0..52 (shared across batch since every hand has 52 plays!)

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
        )

    @property
    def trick_idx(self) -> int:
        return self.step_idx // 4

    @property
    def trick_len(self) -> int:
        return self.step_idx % 4

    @property
    def current_actor(self) -> torch.Tensor:
        """Absolute seat [B] to act right now."""
        return (self.current_leader + self.trick_len) & 3


def sample_match_scores_gpu(
    batch_size: int,
    device: torch.device,
    target_score: int = 75,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample realistic PlayOK75 / CardGames100 pre-hand match score vectors [B, 4] int32.

    Covers:
    - 25% opening hands [0, 0, 0, 0]
    - 35% mid-match realistic distributions (0..target-15)
    - 40% tense endgame / bubble distributions (at least one player within 1..25 of target)
    """
    B = batch_size
    u = torch.rand(B, device=device, generator=generator)

    # Opening: all 0
    s_open = torch.zeros((B, 4), device=device, dtype=torch.int32)

    # Mid-match: base 0..target-20 + spread 0..26
    hi_mid = max(10, target_score - 12)
    base_mid = torch.randint(0, max(1, hi_mid - 15), (B, 1), device=device, generator=generator, dtype=torch.int32)
    spread_mid = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
    s_mid = (base_mid + spread_mid).clamp(0, target_score - 1)

    # Endgame: one seat near bust (target - 26 .. target - 1), others spread below
    max_end = torch.randint(max(1, target_score - 26), target_score, (B, 1), device=device, generator=generator, dtype=torch.int32)
    gaps = torch.randint(0, max(2, min(48, target_score)), (B, 4), device=device, generator=generator, dtype=torch.int32)
    # Force one random seat to have gap 0
    zero_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator)
    gaps.scatter_(1, zero_seat, 0)
    s_end = (max_end - gaps).clamp(0, target_score - 1)

    scores = torch.where((u < 0.25).unsqueeze(1), s_open, torch.where((u < 0.60).unsqueeze(1), s_mid, s_end))
    return scores


def deal_hands_gpu(
    batch_size: int,
    device: torch.device,
    rules_id: int = 2,
    target_score: int = 75,
    pass_dir: torch.Tensor | None = None,
    match_scores: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deal `B` uniformly random 52-card Hearts deals on GPU.

    Returns:
        hands_bool: [B, 4, 52] bool (pre-pass hands, 13 cards each)
        pass_dir: [B] long in {0, 1, 2, 3}
        match_scores: [B, 4] int32
    """
    B = batch_size
    keys = torch.rand((B, 52), device=device, generator=generator)
    perm = torch.argsort(keys, dim=1)  # [B, 52]
    # Assign perm[:, 0:13] -> seat 0, 13:26 -> seat 1, 26:39 -> seat 2, 39:52 -> seat 3
    cards_by_seat = perm.view(B, 4, 13)
    hands = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
    hands.scatter_(2, cards_by_seat, True)

    if pass_dir is None:
        pass_dir = torch.randint(0, 4, (B,), device=device, generator=generator, dtype=torch.long)
    else:
        pass_dir = pass_dir.to(device=device, dtype=torch.long)

    if match_scores is None:
        match_scores = sample_match_scores_gpu(B, device, target_score=target_score, generator=generator)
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
    """Apply simultaneous 3-card passes (respecting Hold hands) and initialize play state.

    pre_hands: [B, 4, 52] bool
    pass_dir: [B] long in {0:Left(+1), 1:Right(+3), 2:Across(+2), 3:Hold}
    chosen_pass_cards: [B, 4, 3] long card ids in 0..51 (ignored where pass_dir == 3).
                       If None, skips passing (treats all hands as Hold/post-pass).
    """
    B = pre_hands.shape[0]
    device = pre_hands.device
    tb = _EnvTables.get(device)

    hands = pre_hands.clone()
    out_cards = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
    in_cards = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)

    if chosen_pass_cards is not None:
        non_hold = pass_dir != 3  # [B]
        nh3 = non_hold[:, None, None]  # [B, 1, 1]
        out_raw = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
        out_raw.scatter_(2, chosen_pass_cards.long(), True)
        out_cards = out_raw & nh3

        # Recipient for seat s is (s + shift) & 3; sender for seat r is (r - shift) & 3
        # dir 0 (Left): shift=1, dir 1 (Right): shift=3, dir 2 (Across): shift=2, dir 3 (Hold): shift=0
        shift_lut = torch.tensor([1, 3, 2, 0], device=device, dtype=torch.long)
        shift = shift_lut[pass_dir]  # [B]
        sender_for_seat = (tb.arange4[None, :] - shift[:, None]) & 3  # [B, 4]
        in_raw = out_cards.gather(1, sender_for_seat[:, :, None].expand(B, 4, 52))
        in_cards = in_raw & nh3

        hands = (hands & (~out_cards)) | in_cards

    # Opening leader is whoever holds 2♣ (card 0)
    opening_leader = hands[:, :, TWO_CLUBS_INDEX].long().argmax(dim=1)  # [B]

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
        played_ord=torch.zeros((B, 52), device=device, dtype=torch.long),
        played_actor=torch.zeros((B, 52), device=device, dtype=torch.long),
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
    )


def legal_mask_gpu(state: GPUHeartsState) -> torch.Tensor:
    """Exact legal-move boolean mask [B, 52] for `state.current_actor`. Mirrors `rules.rs`."""
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    actor = state.current_actor  # [B]
    hand = state.hands.gather(1, actor[:, None, None].expand(B, 1, 52)).squeeze(1)  # [B, 52]

    trick_idx = state.trick_idx
    trick_len = state.trick_len

    if trick_len == 0:
        if trick_idx == 0:
            legal = torch.zeros_like(hand)
            legal[:, TWO_CLUBS_INDEX] = hand[:, TWO_CLUBS_INDEX]
            return legal
        non_hearts = hand & (~tb.is_heart[None, :])
        has_non_hearts = non_hearts.any(dim=1, keepdim=True)
        unbroken_legal = torch.where(has_non_hearts, non_hearts, hand)
        return torch.where(state.hearts_broken[:, None], hand, unbroken_legal)

    # Following a lead suit
    lead_suit = state.cur_trick_cards[:, 0] // 13  # [B]
    follow = hand & (tb.suit_of_card[None, :] == lead_suit[:, None])
    has_follow = follow.any(dim=1, keepdim=True)
    if trick_idx == 0:
        non_pen = hand & (~tb.is_penalty[None, :])
        has_non_pen = non_pen.any(dim=1, keepdim=True)
        slough = torch.where(has_non_pen, non_pen, hand)
    else:
        slough = hand
    return torch.where(has_follow, follow, slough)


def step_gpu(state: GPUHeartsState, action: torch.Tensor) -> None:
    """Advance `state` in-place by one card play `action [B]` (int64 in 0..51).

    Zero CPU-GPU syncs; exact parity with `src/core/rules.rs` and `src/ml/obs.rs`.
    """
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    idx = state.step_idx
    trick_idx = idx // 4
    pos = idx % 4
    actor = state.current_actor  # [B]
    b_idx = torch.arange(B, device=state.device, dtype=torch.long)

    # Remove played card from actor's hand & decrement hand_size
    state.hands[b_idx, actor, action] = False
    state.hand_sizes[b_idx, actor] -= 1

    # Record public play ordinal (1..52) and absolute actor
    state.played_ord[b_idx, action] = idx + 1
    state.played_actor[b_idx, action] = actor

    suit_c = action // 13
    rank_c = action % 13
    is_heart_c = action >= 39
    is_qs_c = action == QS_INDEX
    is_pen_c = is_heart_c | is_qs_c
    pts_c = torch.where(is_qs_c, torch.tensor(13, device=state.device), is_heart_c.long())

    if pos == 0:
        # Leading a new trick
        if trick_idx >= 1:
            # Leading hearts when unbroken proves void in clubs, diamonds, spades
            forced_heart_lead = (~state.hearts_broken) & is_heart_c  # [B]
            for s in (0, 1, 2):
                state.voids[b_idx, actor, s] |= forced_heart_lead
        state.cur_trick_cards[:, 0] = action
        state.cur_trick_cards[:, 1:] = -1
        state.cur_trick_winner = actor.clone()
        state.cur_trick_win_rank = rank_c
        state.cur_trick_pts = pts_c
        state.cur_trick_has_qs = is_qs_c
    else:
        lead_suit = state.cur_trick_cards[:, 0] // 13
        off_suit = suit_c != lead_suit
        state.voids[b_idx, actor, lead_suit] |= off_suit
        if trick_idx == 0:
            state.penalty_only[b_idx, actor] |= off_suit & is_pen_c

        state.cur_trick_cards[:, pos] = action
        beats = (~off_suit) & (rank_c > state.cur_trick_win_rank)
        state.cur_trick_winner = torch.where(beats, actor, state.cur_trick_winner)
        state.cur_trick_win_rank = torch.where(beats, rank_c, state.cur_trick_win_rank)
        state.cur_trick_pts = state.cur_trick_pts + pts_c
        state.cur_trick_has_qs = state.cur_trick_has_qs | is_qs_c

    # Hearts broken update (Q♠ does NOT break hearts)
    state.hearts_broken |= is_heart_c

    # Resolve completed trick on pos == 3
    if pos == 3:
        winner = state.cur_trick_winner
        state.hand_points[b_idx, winner] += state.cur_trick_pts
        trick_hearts = (state.cur_trick_cards >= 39).long().sum(dim=1)
        state.hearts_taken[b_idx, winner] += trick_hearts
        state.queen_captor = torch.where(state.cur_trick_has_qs, winner, state.queen_captor)
        state.current_leader = winner
        # Reset partial-trick indicators for next trick
        state.cur_trick_winner = torch.full((B,), 4, device=state.device, dtype=torch.long)
        state.cur_trick_win_rank = torch.zeros((B,), device=state.device, dtype=torch.long)
        state.cur_trick_pts = torch.zeros((B,), device=state.device, dtype=torch.long)
        state.cur_trick_has_qs = torch.zeros((B,), device=state.device, dtype=torch.bool)

    state.step_idx = idx + 1


def encode_play_obs_gpu(
    state: GPUHeartsState,
    seat: torch.Tensor | None = None,
    legal_mask: torch.Tensor | None = None,
    out_known: bool = True,
    in_known: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact PlayNet/BeliefNet GPU observation tensors (ZERO CPU-GPU syncs!).

    Returns:
        dense_208: [B, 208] float32 (binary planes 0:hand, 1:out, 2:in, 5:legal)
        sparse_106: [B, 106] long (52 domain/played slots w/ PAD=14272 + 54 global slots)
        tactical_24: [B, 52, 24] float32 (exact PlayNet v2 tactical features)
        globals_54: [B, 54] long (canonical globals for auxiliary/context use)
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor if seat is None else seat  # [B]
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3  # [B, 4]
    b_idx = torch.arange(B, device=dev, dtype=torch.long)

    my_hand = state.hands[b_idx, my]  # [B, 52] bool
    if legal_mask is None:
        legal_mask = legal_mask_gpu(state) if seat is None else torch.zeros_like(my_hand)

    my_out = state.out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
    my_in = state.in_cards[b_idx, my] if in_known else torch.zeros_like(my_hand)

    dense_208 = torch.cat([my_hand, my_out, my_in, legal_mask], dim=1).float()  # [B, 208]

    # Relative seat views of per-seat state
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))          # [B, 4, 4]
    pen_rel = state.penalty_only.gather(1, abs_of_rel)                                 # [B, 4]
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel)                                # [B, 4]
    hpts_rel = state.hand_points.gather(1, abs_of_rel)                                 # [B, 4]
    scores_rel = state.match_scores.gather(1, abs_of_rel)                              # [B, 4]

    # Domain mask [B, 52] for unseen cards (exact mirror of obs.rs / obs.py)
    played_bool = state.played_ord > 0  # [B, 52]
    unseen = (~my_hand) & (~played_bool)

    domain = torch.zeros((B, 52), device=dev, dtype=torch.long)
    for r in (1, 2, 3):
        suit_void = voids_rel[:, r, :][:, tb.suit_of_card]  # [B, 52]
        elig = unseen & (hsizes_rel[:, r : r + 1] > 0) & (~suit_void) & (~(pen_rel[:, r : r + 1] & (~tb.is_penalty[None, :])))
        domain = domain + elig.long() * (1 << (r - 1))

    # Override domain for known outgoing passed cards -> singleton recipient mask
    if out_known:
        out_recip = tb.recip_rel_of_dir[state.pass_dir]  # [B] in {1, 3, 2, -1}
        has_recip = out_recip >= 0
        out_mask_bit = torch.where(has_recip, 1 << (out_recip.clamp_min(1) - 1), torch.zeros_like(out_recip))
        is_out_unseen = unseen & my_out & has_recip[:, None]
        domain = torch.where(is_out_unseen, out_mask_bit[:, None], domain)

    # Disjoint 52-card sparse slots: played -> JOINT, unseen -> DOMAIN, hand -> PAD(14272)
    rel_actor_card = (state.played_actor - my[:, None]) & 3  # [B, 52]
    joint_idx = JOINT_OFFSET + ((tb.arange52[None, :] * 52 + (state.played_ord - 1).clamp_min(0)) * 4 + rel_actor_card)
    dom_idx = DOMAIN_OFFSET + tb.arange52[None, :] * 7 + (domain - 1).clamp_min(0)
    pad_val = torch.full((B, 52), PLAY_BAG_ROWS, device=dev, dtype=torch.long)
    card_sparse = torch.where(played_bool, joint_idx, torch.where(domain > 0, dom_idx, pad_val))

    # Build canonical globals [B, 54] (exact mirror of src/ml/obs.rs)
    g = torch.zeros((B, 54), device=dev, dtype=torch.long)
    u_scores = scores_rel.long() + 32768
    g[:, 0] = u_scores[:, 0] & 0xFF
    g[:, 1] = (u_scores[:, 0] >> 8) & 0xFF
    g[:, 2] = u_scores[:, 1] & 0xFF
    g[:, 3] = (u_scores[:, 1] >> 8) & 0xFF
    g[:, 4] = u_scores[:, 2] & 0xFF
    g[:, 5] = (u_scores[:, 2] >> 8) & 0xFF
    g[:, 6] = u_scores[:, 3] & 0xFF
    g[:, 7] = (u_scores[:, 3] >> 8) & 0xFF
    g[:, 8] = state.target_score & 0xFF
    g[:, 9] = (state.target_score >> 8) & 0xFF
    g[:, 10:26] = voids_rel.reshape(B, 16).long()
    g[:, 26:30] = pen_rel.long()
    g[:, 30:34] = hsizes_rel
    g[:, 34:38] = hpts_rel
    g[:, 38:42] = my_hand.view(B, 4, 13).long().sum(dim=2)
    g[:, 42] = 1  # phase = play
    g[:, 43] = state.pass_dir
    g[:, 44] = (state.current_leader - my) & 3
    g[:, 45] = state.trick_idx
    g[:, 46] = state.trick_len
    g[:, 47] = state.hearts_broken.long()
    g[:, 48] = 1 if out_known else 0
    g[:, 49] = 1 if in_known else 0
    g[:, 50] = state.rules_id
    g[:, 51] = (state.opening_leader - my) & 3
    if state.trick_len == 0:
        g[:, 52] = 4
        g[:, 53] = 0
    else:
        g[:, 52] = (state.cur_trick_winner - my) & 3
        g[:, 53] = state.cur_trick_pts

    global_sparse = tb.global_base_offsets[None, :] + g  # [B, 54]
    sparse_106 = torch.cat([card_sparse, global_sparse], dim=1)  # [B, 106]

    # Exact PlayNet v2 24-dim per-card tactical features [B, 52, 24]
    tactical_24 = _play_tactical_features_gpu(
        my_hand=my_hand,
        legal_mask=legal_mask,
        unseen_mask=unseen,
        voids_rel=voids_rel,
        hpts_rel=hpts_rel,
        trick_len=state.trick_len,
        trick_pts=state.cur_trick_pts,
        lead_suit=(state.cur_trick_cards[:, 0] // 13) if state.trick_len > 0 else torch.full((B,), -1, device=dev, dtype=torch.long),
        cur_win_rank=state.cur_trick_win_rank if state.trick_len > 0 else torch.zeros((B,), device=dev, dtype=torch.long),
        trick_has_qs=state.cur_trick_has_qs if state.trick_len > 0 else torch.zeros((B,), device=dev, dtype=torch.bool),
        tb=tb,
    )
    return dense_208, sparse_106, tactical_24, g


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
) -> torch.Tensor:
    """Pure GPU tensor computation of exact 24-dim PlayNet v2 tactical features [B, 52, 24].

    Matches `src/bots/nnue.rs::play_card_tactical_features` and
    `ml/train_nnue.py::play_tactical_features_from_obs_np` to exact float32 precision.
    """
    B = my_hand.shape[0]
    dev = my_hand.device

    hand_4x13 = my_hand.view(B, 4, 13)
    leg_4x13 = legal_mask.view(B, 4, 13)
    uns_4x13 = unseen_mask.view(B, 4, 13)
    hand_suit_cnt = hand_4x13.long().sum(dim=2)  # [B, 4]
    h_cnt_52 = hand_suit_cnt[:, tb.suit_of_card]  # [B, 52]

    # Cumulative legal/unseen checks within each suit via cumsum (zero bitmask ops!)
    leg_f = leg_4x13.int()
    uns_f = uns_4x13.int()
    leg_below_cnt = torch.cumsum(leg_f, dim=2) - leg_f               # cards strictly below rank r
    leg_tot = leg_f.sum(dim=2, keepdim=True)
    leg_above_cnt = leg_tot - torch.cumsum(leg_f, dim=2)             # cards strictly above rank r

    uns_below_cnt = torch.cumsum(uns_f, dim=2) - uns_f
    uns_tot = uns_f.sum(dim=2, keepdim=True)
    uns_above_cnt = uns_tot - torch.cumsum(uns_f, dim=2)

    is_leading_b = trick_len == 0
    if is_leading_b:
        is_leading = torch.ones((B, 52), device=dev, dtype=torch.bool)
        is_follow = torch.zeros((B, 52), device=dev, dtype=torch.bool)
        is_slough = torch.zeros((B, 52), device=dev, dtype=torch.bool)
        beats = torch.zeros((B, 52), device=dev, dtype=torch.bool)
        lowest_winner = torch.zeros((B, 52), device=dev, dtype=torch.bool)
        highest_ducker = torch.zeros((B, 52), device=dev, dtype=torch.bool)
    else:
        is_leading = torch.zeros((B, 52), device=dev, dtype=torch.bool)
        is_follow = lead_suit[:, None] == tb.suit_of_card[None, :]
        is_slough = ~is_follow
        beats = is_follow & (tb.rank_of_card[None, :] > cur_win_rank[:, None])

        # Between cur_win_rank and rank r (strictly) for lowest_winner:
        # card is lowest winner iff beats and (leg_below_cnt(r) - leg_leq_cnt(cur_win_rank) == 0)
        leg_leq_4x13 = torch.cumsum(leg_f, dim=2)  # [B, 4, 13]
        win_r = cur_win_rank.clamp(0, 12)
        b_idx = torch.arange(B, device=dev, dtype=torch.long)
        # Count of legal cards in each suit with rank <= cur_win_rank: [B, 4, 1]
        leg_leq_win = leg_leq_4x13[b_idx, :, win_r].unsqueeze(2)  # [B, 4, 1]
        has_leg_between_win_and_r = (leg_below_cnt - leg_leq_win).reshape(B, 52) > 0
        lowest_winner = beats & (~has_leg_between_win_and_r)

        # Highest ducker: is_follow & (~beats) & no legal card strictly between r and cur_win_rank
        # Count of legal cards strictly below cur_win_rank:
        leg_lt_win = leg_below_cnt[b_idx, :, win_r].unsqueeze(2)  # [B, 4, 1]
        has_leg_between_r_and_win = (leg_lt_win - leg_leq_4x13).reshape(B, 52) > 0
        highest_ducker = is_follow & (~beats) & (~has_leg_between_r_and_win)

    # Opponents yet to act behind me void in suit s
    if trick_len < 3:
        opp_void_4 = torch.zeros((B, 4), device=dev, dtype=torch.bool)
        for rel in range(1, 4 - trick_len):
            opp_void_4 |= voids_rel[:, rel, :]
        opp_void = opp_void_4[:, tb.suit_of_card]
    else:
        opp_void = torch.zeros((B, 52), device=dev, dtype=torch.bool)

    hp_sum = hpts_rel.sum(dim=1, keepdim=True)
    moon_alert = ((hpts_rel >= 10) & (hpts_rel == hp_sum)).any(dim=1)[:, None].expand(B, 52)

    qs_live_elsewhere = unseen_mask[:, QS_INDEX : QS_INDEX + 1].expand(B, 52)
    tp_pos = (trick_pts > 0)[:, None].expand(B, 52)
    thq = trick_has_qs[:, None].expand(B, 52)

    out = torch.empty((B, 52, 24), device=dev, dtype=torch.float32)
    out[:, :, 0] = is_leading
    out[:, :, 1] = is_follow
    out[:, :, 2] = is_slough
    out[:, :, 3] = beats
    out[:, :, 4] = lowest_winner
    out[:, :, 5] = highest_ducker
    out[:, :, 6] = leg_below_cnt.reshape(B, 52) == 0
    out[:, :, 7] = leg_above_cnt.reshape(B, 52) == 0
    out[:, :, 8] = tb.rank_norm[None, :]
    out[:, :, 9] = tb.is_qs[None, :]
    out[:, :, 10] = tb.is_ks_as[None, :]
    out[:, :, 11] = tb.is_heart[None, :]
    out[:, :, 12] = tp_pos
    out[:, :, 13] = thq
    out[:, :, 14] = 1.0 if trick_len == 3 else 0.0
    out[:, :, 15] = 1.0 if trick_len == 2 else 0.0
    out[:, :, 16] = 1.0 if trick_len == 1 else 0.0
    out[:, :, 17] = uns_above_cnt.reshape(B, 52) == 0
    out[:, :, 18] = (uns_tot.expand(B, 4, 13).reshape(B, 52) > 0) & (uns_below_cnt.reshape(B, 52) == 0)
    out[:, :, 19] = h_cnt_52 == 1
    out[:, :, 20] = h_cnt_52 == 2
    out[:, :, 21] = qs_live_elsewhere
    out[:, :, 22] = opp_void
    out[:, :, 23] = moon_alert
    out.mul_(legal_mask.unsqueeze(2))
    return out


def encode_pass_obs_gpu(
    pre_hands: torch.Tensor,
    seat_idx: int | torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int = 75,
    rules_id: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build PassNet GPU inputs for one seat across batch `B`.

    Returns:
        hand_52: [B, 52] float32 (binary hand plane)
        global_sparse_54: [B, 54] long (indices in 52..2935)
        hand_cards_13: [B, 13] long (sorted ascending card ids in 0..51)
    """
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)

    if isinstance(seat_idx, int):
        my = torch.full((B,), seat_idx, device=dev, dtype=torch.long)
        my_hand = pre_hands[:, seat_idx, :]  # [B, 52]
    else:
        my = seat_idx.to(device=dev, dtype=torch.long)
        b_idx = torch.arange(B, device=dev, dtype=torch.long)
        my_hand = pre_hands[b_idx, my]

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    scores_rel = match_scores.gather(1, abs_of_rel)

    g = torch.zeros((B, 54), device=dev, dtype=torch.long)
    u_scores = scores_rel.long() + 32768
    for r in range(4):
        g[:, r * 2] = u_scores[:, r] & 0xFF
        g[:, r * 2 + 1] = (u_scores[:, r] >> 8) & 0xFF
    g[:, 8] = target_score & 0xFF
    g[:, 9] = (target_score >> 8) & 0xFF
    g[:, 30:34] = 13
    g[:, 38:42] = my_hand.view(B, 4, 13).long().sum(dim=2)
    g[:, 42] = 0  # phase = pass
    g[:, 43] = pass_dir
    g[:, 44] = 4
    g[:, 50] = rules_id
    g[:, 51] = 4
    g[:, 52] = 4

    global_sparse_54 = tb.pass_global_offsets[None, :] + g

    # Sorted ascending 13 card indices without torch.nonzero (100% fixed-shape!)
    # Assign key = card_id if in hand else 99, then topk(13, largest=False)
    keys = torch.where(my_hand, tb.arange52[None, :], torch.full((1, 52), 99, device=dev, dtype=torch.long))
    hand_cards_13 = torch.topk(keys, k=13, dim=1, largest=False, sorted=True).values  # [B, 13]
    return my_hand.float(), global_sparse_54, hand_cards_13


def encode_oracle_state_gpu(state: GPUHeartsState, seat: torch.Tensor | None = None) -> torch.Tensor:
    """Build Perfect-Information Oracle feature vector `[B, ORACLE_DIM]` (360 floats)
    relative to `seat` (default: `state.current_actor`) for PerfectDou PID Critic.

    Sees ALL 4 exact hands, current trick cards, played cards, voids, hand points,
    match scores, and pass metadata. NEVER used at inference time!
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3  # [B, 4]

    # 4 hands in relative seat order: [B, 4, 52] -> [B, 208]
    hands_rel = state.hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52)).float().reshape(B, 208)

    # Current trick cards one-hot [B, 52] + played cards mask [B, 52]
    played_f = (state.played_ord > 0).float()  # [B, 52]
    cur_trick_oh = torch.zeros((B, 52), device=dev, dtype=torch.float32)
    if state.trick_len > 0:
        b_idx = torch.arange(B, device=dev, dtype=torch.long)
        for p in range(state.trick_len):
            cur_trick_oh[b_idx, state.cur_trick_cards[:, p]] = 1.0

    # Relative scores, hand points, hearts taken, hand sizes, voids, queen captor
    scores_rel = state.match_scores.gather(1, abs_of_rel).float() / float(max(1, state.target_score))  # [B, 4]
    hpts_rel = state.hand_points.gather(1, abs_of_rel).float() / 26.0                                  # [B, 4]
    hearts_rel = state.hearts_taken.gather(1, abs_of_rel).float() / 13.0                               # [B, 4]
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel).float() / 13.0                                 # [B, 4]
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4)).float().reshape(B, 16)   # [B, 16]

    # Scalar context (16 floats): trick_idx, trick_len, hearts_broken, cur_trick_pts,
    # cur_trick_has_qs, cur_winner_onehot(5), pass_dir_onehot(4), queen_captured(2)
    ctx = torch.zeros((B, 16), device=dev, dtype=torch.float32)
    ctx[:, 0] = state.trick_idx / 12.0
    ctx[:, 1] = state.trick_len / 3.0
    ctx[:, 2] = state.hearts_broken.float()
    ctx[:, 3] = state.cur_trick_pts.float() / 16.0
    ctx[:, 4] = state.cur_trick_has_qs.float()
    if state.trick_len > 0:
        cw_rel = (state.cur_trick_winner - my) & 3
        ctx.scatter_(1, 5 + cw_rel[:, None], 1.0)
    else:
        ctx[:, 9] = 1.0
    ctx.scatter_(1, 10 + state.pass_dir[:, None], 1.0)
    ctx[:, 14] = (state.queen_captor >= 0).float()
    ctx[:, 15] = ((state.queen_captor == my) & (state.queen_captor >= 0)).float()

    # Total = 208 + 52 + 52 + 4 + 4 + 4 + 4 + 16 + 16 = 360
    return torch.cat(
        [hands_rel, cur_trick_oh, played_f, scores_rel, hpts_rel, hearts_rel, hsizes_rel, voids_rel, ctx],
        dim=1,
    )


def outcome_context_gpu(state: GPUHeartsState, seat: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Exact GPU equivalent of `train_nnue.py::outcome_context` for 149-dim value NLL loss."""
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3

    h_rel = state.hearts_taken.gather(1, abs_of_rel).float()  # [B, 4]
    q_done = torch.where(
        state.queen_captor >= 0,
        (state.queen_captor - my) & 3,
        torch.full((B,), -1, device=dev, dtype=torch.long),
    )

    tl = state.trick_len
    ti = state.trick_idx
    is_final = ti == 12

    if tl > 0:
        tcards = state.cur_trick_cards[:, :tl]
        table_hearts_raw = (tcards >= 39).long().sum(dim=1)
        table_qs = (tcards == QS_INDEX).any(dim=1)
    else:
        table_hearts_raw = torch.zeros((B,), device=dev, dtype=torch.long)
        table_qs = torch.zeros((B,), device=dev, dtype=torch.bool)

    cur_leader_rel = (state.current_leader - my) & 3
    cand = torch.zeros((B, 4), device=dev, dtype=torch.bool)
    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    if tl > 0:
        cw_rel = (state.cur_trick_winner - my) & 3
        cand[b_idx, cw_rel] = True
    for p in range(tl, 4):
        cand[b_idx, (cur_leader_rel + p) & 3] = True

    if is_final:
        eff_hearts = (13.0 - h_rel.sum(dim=1)).clamp_min(0.0)
        queen_bundled = q_done < 0
        if tl == 0:
            cand.fill_(True)
    else:
        no_table_pen = (table_hearts_raw == 0) & (~table_qs)
        eff_hearts = torch.where(no_table_pen, torch.zeros_like(table_hearts_raw), table_hearts_raw).float()
        queen_bundled = torch.where(no_table_pen, torch.zeros_like(table_qs), table_qs)
        # When no table penalty, collapse candidate_w to [True, False, False, False]
        default_cand = torch.tensor([True, False, False, False], device=dev).unsqueeze(0).expand(B, 4)
        cand = torch.where(no_table_pen[:, None], default_cand, cand)

    return {
        "h": h_rel,
        "table_hearts": eff_hearts,
        "candidate_w": cand,
        "queen_completed": q_done,
        "queen_bundled": queen_bundled,
    }


def heuristic_play_gpu(state: GPUHeartsState, legal_mask: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized strong Hearts + Anti-Moon heuristic bot for league diversity & eval.

    Implements core expert Hearts heuristics (zero loops over batch):
    - Sloughing: dump Q♠ > A♠/K♠ > highest Heart > highest rank card (protects boss stoppers on moon alert!)
    - Following suit: duck with highest card below current winner; if forced to win (or 4th seat on clean trick),
      dump highest non-Q♠ card when safe or lowest winner when trick has points.
    - Leading: flush spades safely when Q♠ is unseen & we lack K♠/A♠; lead low cards in safe suits;
      on moon alert, lead low heart / safe stopper-preserving suit.
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor
    b_idx = torch.arange(B, device=dev, dtype=torch.long)

    my_hand = state.hands[b_idx, my]
    played_bool = state.played_ord > 0
    unseen = (~my_hand) & (~played_bool)

    rank = tb.rank_of_card[None, :].float()          # [1, 52] 0..12
    is_qs = tb.is_qs[None, :]
    is_ks_as = tb.is_ks_as[None, :]
    is_heart = tb.is_heart[None, :]
    is_spade_low = (tb.suit_of_card == 2) & (tb.rank_of_card < 10)

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hpts_rel = state.hand_points.gather(1, abs_of_rel)
    hp_sum = hpts_rel.sum(dim=1, keepdim=True)
    opp_moon = ((hpts_rel[:, 1:] >= 8) & (hpts_rel[:, 1:] == hp_sum)).any(dim=1)[:, None]  # [B, 1]

    # Boss card indicator (no higher unseen card in suit)
    uns_4x13 = unseen.view(B, 4, 13).int()
    uns_above = (uns_4x13.sum(dim=2, keepdim=True) - torch.cumsum(uns_4x13, dim=2)).reshape(B, 52)
    is_boss = uns_above == 0

    if state.trick_len == 0:
        # Leading
        qs_unseen = unseen[:, QS_INDEX : QS_INDEX + 1]
        has_high_spade = my_hand[:, 36:39].any(dim=1, keepdim=True)
        # Prefer leading low cards; bonus for flushing spades safely when Q♠ unseen & no Q/K/A♠
        scores = -rank * 1.5
        scores = scores + torch.where(qs_unseen & (~has_high_spade) & is_spade_low[None, :], 6.0, 0.0)
        # Avoid leading Q♠/K♠/A♠
        scores = scores - torch.where(is_qs, 30.0, 0.0) - torch.where(is_ks_as & qs_unseen, 18.0, 0.0)
        # Avoid leading high hearts
        scores = scores - torch.where(is_heart, 2.0 + rank * 0.5, 0.0)
        # On opp moon alert, prefer leading low hearts to force shooter / break moon
        scores = scores + torch.where(opp_moon & is_heart & (rank <= 6), 8.0, 0.0)
    else:
        lead_suit = state.cur_trick_cards[:, 0] // 13  # [B]
        is_follow = lead_suit[:, None] == tb.suit_of_card[None, :]
        has_follow = (legal_mask & is_follow).any(dim=1, keepdim=True)
        beats = is_follow & (tb.rank_of_card[None, :] > state.cur_trick_win_rank[:, None])
        has_pts = (state.cur_trick_pts > 0)[:, None]
        is_last = state.trick_len == 3

        # --- Following suit ---
        # Duckers: prefer highest card below winner (save low duckers!)
        duck_score = 40.0 + rank * 2.0
        # Winners: if 4th seat and clean trick (0 pts) and not Q♠ -> dump highest card!
        # Otherwise (trick has pts or not 4th seat) -> play lowest winner (unless opp moon!)
        win_clean_last = 25.0 + rank * 1.5 - torch.where(is_qs, 80.0, 0.0)
        win_danger = 10.0 - rank * 1.5 - torch.where(is_qs, 60.0, 0.0)
        # On opp moon + trick has pts -> WANT to win to break moon!
        win_stop_moon = 85.0 + torch.where(is_boss, 15.0, 0.0) - rank * 0.5 - torch.where(is_qs, 40.0, 0.0)

        win_score = torch.where(
            opp_moon & has_pts,
            win_stop_moon,
            torch.where(is_last & (~has_pts), win_clean_last, win_danger),
        )
        follow_score = torch.where(beats, win_score, duck_score)

        # --- Sloughing (off-suit) ---
        # Dump Q♠ first, then A♠/K♠ if Q♠ live, then high hearts, then high cards
        # Protect boss stoppers on opp moon alert!
        qs_live = unseen[:, QS_INDEX : QS_INDEX + 1] | my_hand[:, QS_INDEX : QS_INDEX + 1]
        slough_score = (
            torch.where(is_qs, 120.0, 0.0)
            + torch.where(is_ks_as & qs_live, 70.0 + rank, 0.0)
            + torch.where(is_heart, 30.0 + rank * 2.0, 0.0)
            + rank * 1.2
            - torch.where(opp_moon & is_boss & (~is_qs) & (~is_heart), 25.0, 0.0)
        )
        scores = torch.where(has_follow, follow_score, slough_score)

    scores = scores.masked_fill(~legal_mask, -1e9)
    return scores.argmax(dim=1)


def heuristic_pass_gpu(pre_hands: torch.Tensor, pass_dir: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized heuristic 3-card passer [B, 4, 3] long."""
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)

    # Card danger score: Q♠ (if <4 spades), A♠/K♠, high hearts, high cards in short suits
    suit_cnt = pre_hands.view(B, 4, 4, 13).long().sum(dim=3)  # [B, 4, 4]
    spade_cnt = suit_cnt[:, :, 2:3]  # [B, 4, 1]
    c_suit_cnt = suit_cnt[:, :, tb.suit_of_card]  # [B, 4, 52]

    rank = tb.rank_of_card[None, None, :].float()
    score = rank * 1.0
    score = score + torch.where(tb.is_qs[None, None, :], torch.where(spade_cnt <= 3, 45.0, 12.0), 0.0)
    score = score + torch.where(tb.is_ks_as[None, None, :], 35.0 + rank, 0.0)
    score = score + torch.where(tb.is_heart[None, None, :], 8.0 + rank * 1.4, 0.0)
    # Voiding bonus for short non-spade/non-heart suits (length <= 3)
    is_minor = (tb.suit_of_card < 2)[None, None, :]
    score = score + torch.where(is_minor & (c_suit_cnt <= 3) & (rank >= 7), 10.0, 0.0)

    # Mask out cards not in hand
    score = score.masked_fill(~pre_hands, -1e9)
    return torch.topk(score, k=3, dim=2, largest=True).indices  # [B, 4, 3]
