"""100% GPU-vectorized Hearts Simulator, Canonical Encoder, Tactical Extractor & Expert League Bots.

Optimized for H100 + `torch.compile(fullgraph=True)` with 100% BIT-FOR-BIT parity against
`src/ml/obs.rs`, `src/core/rules.rs`, and `src/bots/nnue.rs`:
- Zero per-step `arange(B)`, `torch.tensor`, `torch.full`, or H2D transfers
- Zero `torch.cumsum` scans on play-obs/tactical path (13-bit bitmasks via fused `[13, 2]` matmul
  + 24-bit `int32` tactical bitpacking -> 12x smaller rollout buffer!)
- Suit-level `[B, 3, 4]` domain calculation (13x less work + Q♠ override)
- <= 4 compiled graphs across ALL 52 steps (zero Dynamo `cache_size_limit=8` fallbacks)
- Lossless 528-dim PerfectDou Oracle Critic state (fixes lead-suit/trick-order ambiguity, injects
  exact PlayOK75 DP baselines `u_live`/`u_pre`/`moon_self_u`, suit masters/losers, key card
  locations, and all 4 seats' pass tells)
- 6-regime PlayOK75 / CardGames100 score sampler (covers negative `-26..-1` post-moon scores,
  razor-thin `[68, 69, 71, 74]` tie-break scrambles, extreme asymmetric leads, and WTA sudden death)
- Expert card-counting, anti-moon defender & ShootMoon exploiter `heuristic_play_gpu` +
  set-aware 286-triple `heuristic_pass_gpu`
"""
from __future__ import annotations

from dataclasses import dataclass, fields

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

ORACLE_DIM = 528  # Lossless Perfect-Information Oracle state (zero live inference cost)


class _EnvTables:
    """Cached constant tensors + batch-index cache per device (zero per-step allocations)."""

    _cache: dict[torch.device, "_EnvTables"] = {}

    def __init__(self, device: torch.device):
        self.device = device
        self._b_idx_cache: dict[int, torch.Tensor] = {}
        self._scalar_long_cache: dict[int, torch.Tensor] = {
            v: torch.tensor(v, device=device, dtype=torch.long) for v in range(256)
        }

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
        self.card_points_f = self.card_points.float()
        self.is_low_rank_f = (self.rank_of_card <= 7).float()
        self.key_ids = torch.tensor([36, 37, 38, 49, 50, 51], device=device, dtype=torch.long)
        self.moon_hp_eye = torch.eye(4, device=device, dtype=torch.int32) * 26  # [4, 4]

        self.card_joint_base = JOINT_OFFSET + self.arange52 * 208   # [52] 572 + c*52*4
        self.card_dom_base = DOMAIN_OFFSET + self.arange52 * 7 - 1  # [52] 208 + c*7 - 1

        self.global_offsets = torch.tensor(obs_mod.GLOBAL_OFFSETS, device=device, dtype=torch.long)
        self.global_base_offsets = GLOBAL_BASE + self.global_offsets
        self.wta_global_offsets = self.global_base_offsets.clone()
        self.wta_global_offsets[50] -= 3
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
        self.eye5 = torch.eye(5, device=device, dtype=torch.float32)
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
        self.step_t = tuple(torch.tensor(min(i, 51), device=device, dtype=torch.long) for i in range(53))
        self.trick_idx_t = tuple(torch.tensor(min(i, 12), device=device, dtype=torch.long) for i in range(14))
        self.trick_len_t = tuple(torch.tensor(i, device=device, dtype=torch.long) for i in range(4))
        self.is_t0_t = (
            torch.tensor(False, device=device, dtype=torch.bool),
            torch.tensor(True, device=device, dtype=torch.bool),
        )
        self.is_t12_t = (
            torch.tensor(False, device=device, dtype=torch.bool),
            torch.tensor(True, device=device, dtype=torch.bool),
        )
        self.is_t4_t = (
            torch.tensor(False, device=device, dtype=torch.bool),
            torch.tensor(True, device=device, dtype=torch.bool),
        )
        self.is_last_t = (
            torch.tensor(False, device=device, dtype=torch.bool),
            torch.tensor(True, device=device, dtype=torch.bool),
        )
        self.pos_bit_t = tuple(
            torch.tensor(0 if i == 0 else (1 << (17 - i)), device=device, dtype=torch.int32) for i in range(4)
        )
        self.trick_start_ord_t = tuple(torch.tensor(min(i, 12) * 4, device=device, dtype=torch.long) for i in range(14))
        self.trick_idx_norm_t = tuple(torch.tensor(min(i, 12) / 12.0, device=device, dtype=torch.float32) for i in range(14))
        self.trick_len_norm_t = tuple(torch.tensor(i / 3.0, device=device, dtype=torch.float32) for i in range(4))
        self.const_0 = torch.tensor(0, device=device, dtype=torch.long)
        self.const_1 = torch.tensor(1, device=device, dtype=torch.long)
        self.const_4 = torch.tensor(4, device=device, dtype=torch.long)
        self._target_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {
            v: (
                torch.tensor([v & 255], device=device, dtype=torch.long),
                torch.tensor([(v >> 8) & 255], device=device, dtype=torch.long),
                torch.tensor([v], device=device, dtype=torch.int32),
                torch.tensor([float(v)], device=device, dtype=torch.float32),
                torch.tensor([1.0 / float(v)], device=device, dtype=torch.float32),
            )
            for v in (75, 100, 150)
        }
        self._active_target_bufs = tuple(t.clone() for t in self._target_cache[75])
        self._active_target_box = [75]

        # Clubs<->Diamonds (C<->D) suit-isomorphism permutations & PlayBag token LUT (valid strictly for trick_idx >= 1)
        cd_card = list(range(13, 26)) + list(range(0, 13)) + list(range(26, 52))
        self.cd_card_perm = torch.tensor(cd_card, device=device, dtype=torch.long)
        self.cd_suit_perm = torch.tensor([1, 0, 2, 3], device=device, dtype=torch.long)
        self.cd_dense_perm = torch.cat(
            [
                self.cd_card_perm,
                52 + self.cd_card_perm,
                104 + self.cd_card_perm,
                156 + self.cd_card_perm,
            ],
            dim=0,
        )
        cd_sparse_cols = list(cd_card) + list(range(52, 106))
        for r in range(4):
            c0 = 52 + 10 + r * 4
            cd_sparse_cols[c0], cd_sparse_cols[c0 + 1] = cd_sparse_cols[c0 + 1], cd_sparse_cols[c0]
        cd_sparse_cols[52 + 38], cd_sparse_cols[52 + 39] = cd_sparse_cols[52 + 39], cd_sparse_cols[52 + 38]
        self.cd_sparse_col_perm = torch.tensor(cd_sparse_cols, device=device, dtype=torch.long)

        cd_bag = list(range(PLAY_BAG_ROWS + 1))
        for base in (0, 52, 104, 156):
            for r in range(13):
                cd_bag[base + r], cd_bag[base + 13 + r] = base + 13 + r, base + r
        for r in range(13):
            for d in range(7):
                a = DOMAIN_OFFSET + r * 7 + d
                b = DOMAIN_OFFSET + (13 + r) * 7 + d
                cd_bag[a], cd_bag[b] = b, a
        for r in range(13):
            for k in range(208):
                a = JOINT_OFFSET + r * 208 + k
                b = JOINT_OFFSET + (13 + r) * 208 + k
                cd_bag[a], cd_bag[b] = b, a
        for r in range(4):
            b0 = GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[10 + r * 4]
            b1 = GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[10 + r * 4 + 1]
            for v in range(2):
                cd_bag[b0 + v], cd_bag[b1 + v] = b1 + v, b0 + v
        sc0 = GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[38]
        sc1 = GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[39]
        for v in range(14):
            cd_bag[sc0 + v], cd_bag[sc1 + v] = sc1 + v, sc0 + v
        self.cd_bag_lut_i16 = torch.tensor(cd_bag, device=device, dtype=torch.int16)
        self.cd_bag_lut_i32 = torch.tensor(cd_bag, device=device, dtype=torch.int32)
        self.cd_bag_lut_long = torch.tensor(cd_bag, device=device, dtype=torch.long)
        self.trick_idx_sparse_base = int(GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[45])

        # Exact 528-dim OracleCritic C<->D feature permutation
        cd_orc = list(range(ORACLE_DIM))
        for off in (0, 52, 104, 156, 208, 260, 312):
            for c in range(52):
                cd_orc[off + c] = off + cd_card[c]
        for off in (380, 412, 428, 444):
            for s in range(4):
                cd_orc[off + s * 4], cd_orc[off + s * 4 + 1] = off + s * 4 + 1, off + s * 4
        cd_orc[516], cd_orc[517] = 517, 516  # ls_oh: suit 0 (Clubs) <-> suit 1 (Diamonds)
        self.cd_oracle_perm = torch.tensor(cd_orc, device=device, dtype=torch.long)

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

    def get_target_tensors(self, target_score: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return fixed-address shape-[1] (lo_byte, hi_byte, target_i32, target_f, inv_target_f) buffers."""
        if isinstance(target_score, torch.Tensor):
            t_l = target_score.to(device=self.device, dtype=torch.long)
            t_f = t_l.float().unsqueeze(1)
            return t_l & 255, (t_l >> 8) & 255, t_l.to(torch.int32), t_f, 1.0 / t_f
        val = int(target_score)
        if val != self._active_target_box[0]:
            entry = self._target_cache.get(val)
            if entry is None:
                entry = (
                    torch.tensor([val & 255], device=self.device, dtype=torch.long),
                    torch.tensor([(val >> 8) & 255], device=self.device, dtype=torch.long),
                    torch.tensor([val], device=self.device, dtype=torch.int32),
                    torch.tensor([float(val)], device=self.device, dtype=torch.float32),
                    torch.tensor([1.0 / float(val)], device=self.device, dtype=torch.float32),
                )
                self._target_cache[val] = entry
            for dst, src in zip(self._active_target_bufs, entry):
                dst.copy_(src)
            self._active_target_box[0] = val
        return self._active_target_bufs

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
    target_score: int | torch.Tensor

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

    # Lightweight incrementally maintained fields (optional defaults for external constructors)
    played_bool: torch.Tensor | None = None      # [B, 52] bool
    cur_lead_suit: torch.Tensor | None = None    # [B] long
    card_owner_abs: torch.Tensor | None = None   # [B, 52] int8 (immutable post-pass!)
    b_idx: torch.Tensor | None = None            # [B] long cached arange(B)
    qs_breaks_hearts: bool = False

    def __post_init__(self) -> None:
        tb = _EnvTables.get(self.device)
        if self.played_bool is None:
            self.played_bool = self.played_ord > 0
        if self.cur_lead_suit is None:
            self.cur_lead_suit = (self.cur_trick_cards[:, 0].clamp_min(0) // 13).to(torch.long)
        if self.card_owner_abs is None:
            self.card_owner_abs = (
                self.hands[:, 1, :].to(torch.int8)
                + self.hands[:, 2, :].to(torch.int8) * 2
                + self.hands[:, 3, :].to(torch.int8) * 3
            )
        if self.b_idx is None:
            self.b_idx = tb.get_b_idx(self.batch_size)

    def batch_view(self, rows: slice) -> "GPUHeartsState":
        """Zero-copy read-only view for evaluating an opponent on a contiguous league cohort."""
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in list(data.items()):
            if isinstance(v, torch.Tensor) and k != "b_idx":
                data[k] = v[rows]
        new_b = int(data["hands"].shape[0])
        data["batch_size"] = new_b
        data["b_idx"] = _EnvTables.get(self.device).get_b_idx(new_b)
        return GPUHeartsState(**data)

    def clone(self) -> "GPUHeartsState":
        return GPUHeartsState(
            batch_size=self.batch_size,
            device=self.device,
            rules_id=self.rules_id,
            qs_breaks_hearts=self.qs_breaks_hearts,
            target_score=self.target_score.clone() if isinstance(self.target_score, torch.Tensor) else self.target_score,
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


def sample_mixed_target_scores_gpu(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    probs: tuple[float, float, float] = (0.60, 0.34, 0.06),
) -> torch.Tensor:
    """Sample per-game target_score in {75, 100, 150} (default 60% / 34% / 6%)."""
    p75, p100, _p150 = probs
    u = torch.rand(batch_size, device=device, generator=generator)
    return torch.where(
        u < p75,
        torch.full((batch_size,), 75, device=device, dtype=torch.long),
        torch.where(
            u < (p75 + p100),
            torch.full((batch_size,), 100, device=device, dtype=torch.long),
            torch.full((batch_size,), 150, device=device, dtype=torch.long),
        ),
    )


def sample_match_scores_gpu(
    batch_size: int,
    device: torch.device,
    target_score: int | torch.Tensor = 75,
    generator: torch.Generator | None = None,
    rules_id: int = 2,
) -> torch.Tensor:
    """Sample diverse PlayOK75 / CardGames100 / 150-pt pre-hand match score vectors [B, 4] int32.

    Covers 6 strategic regimes:
    - 18% opening hands `[0, 0, 0, 0]`
    - 25% mid-match realistic spread (`0..target-12`)
    - 25% standard endgame / bubble (at least one seat within `target-26..target-1`)
    - 14% razor-thin PlayOK75 tie-break / 1..9-pt scrambles (e.g. `[68, 69, 71, 74]`, exact ties)
    - 10% extreme asymmetric leader/deficit states (`[69, 10, 18, 24]` or `[4, 54, 63, 72]`)
    -  8% rules-specific critical regime:
        * PlayOK75 (`rules_id in (2, 3)`): negative post-`-26`-moon scores `[-26..-1]` (trains `hi_byte=127`!)
        * CardGames100 (`rules_id == 1`): live sudden-death tied-lowest states (`max >= target`)
    """
    B = batch_size
    u = torch.rand(B, device=device, generator=generator)
    zero_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator)
    solo_mask = torch.zeros((B, 4), device=device, dtype=torch.bool).scatter_(1, zero_seat, True)

    if isinstance(target_score, torch.Tensor):
        T_col = target_score.to(device=device, dtype=torch.int32).view(B, 1).clamp_min(27)
        t_max = T_col - 1

        # 1. Mid-match
        hi_mid = (T_col - 12).clamp_min(10)
        base_mid = (torch.rand((B, 1), device=device, generator=generator) * (hi_mid - 15).clamp_min(1).float()).to(torch.int32)
        spread_mid = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
        s_mid = (base_mid + spread_mid).clamp_min(0).minimum(t_max)

        # 2. Standard endgame (at least one seat in target-26..target-1)
        end_lo = (T_col - 26).clamp_min(1)
        max_end = (end_lo + (torch.rand((B, 1), device=device, generator=generator) * (T_col - end_lo).clamp_min(1).float()).to(torch.int32)).minimum(t_max)
        gap_span = T_col.clamp(2, 48).float()
        gaps = (torch.rand((B, 4), device=device, generator=generator) * gap_span).to(torch.int32)
        gaps.scatter_(1, zero_seat, 0)
        s_end = (max_end - gaps).clamp_min(0).minimum(t_max)

        # 3. Tight bubble / tie-break races
        bub_lo = (T_col - 14).clamp_min(1)
        bubble_hi = (bub_lo + (torch.rand((B, 1), device=device, generator=generator) * (T_col - bub_lo).clamp_min(1).float()).to(torch.int32)).minimum(t_max)
        tight_gaps = torch.randint(0, 10, (B, 4), device=device, generator=generator, dtype=torch.int32)
        tight_gaps.scatter_(1, zero_seat, 0)
        tie_seat = (zero_seat + torch.randint(1, 4, (B, 1), device=device, generator=generator)) & 3
        force_tie = torch.rand((B, 1), device=device, generator=generator) < 0.35
        tight_gaps = torch.where(force_tie, tight_gaps.scatter(1, tie_seat, 0), tight_gaps)
        s_tight = (bubble_hi - tight_gaps).clamp_min(0).minimum(t_max)

        # 4. Extreme asymmetric
        runaway_low = (torch.rand((B, 4), device=device, generator=generator) * (T_col // 4).clamp_min(2).float()).to(torch.int32)
        nb_lo = (T_col - 18).clamp_min(1)
        near_bust = (nb_lo + (torch.rand((B, 4), device=device, generator=generator) * (T_col - nb_lo).clamp_min(1).float()).to(torch.int32)).minimum(t_max)
        is_one_bust = (torch.rand(B, device=device, generator=generator) < 0.5).unsqueeze(1)
        s_asym = torch.where(
            is_one_bust,
            torch.where(solo_mask, near_bust, runaway_low),
            torch.where(solo_mask, runaway_low, near_bust),
        )

        # 5. Rules-specific regime
        if rules_id in (2, 3):
            neg_val = -torch.randint(1, 27, (B, 4), device=device, generator=generator, dtype=torch.int32)
            other_val = (torch.rand((B, 4), device=device, generator=generator) * (T_col - 5).clamp_min(2).float()).to(torch.int32)
            s_special = torch.where(solo_mask, neg_val, other_val)
        else:
            sd_lo = (T_col - 10).clamp_min(1)
            sd_min = sd_lo + (torch.rand((B, 1), device=device, generator=generator) * 25.0).to(torch.int32)
            sd_hi = torch.randint(0, 20, (B, 4), device=device, generator=generator, dtype=torch.int32)
            s_special = sd_min + sd_hi
            s0 = zero_seat
            off = torch.randint(1, 3, (B, 1), device=device, generator=generator)
            s1 = (s0 + off) & 3
            s2 = (s0 + (3 - off)) & 3
            s_special.scatter_(1, s0, sd_min)
            s_special.scatter_(1, s1, sd_min)
            s_special.scatter_(1, s2, torch.maximum(sd_min, T_col))
    else:
        T = int(target_score)

        # 1. Mid-match
        hi_mid = max(10, T - 12)
        base_mid = torch.randint(0, max(1, hi_mid - 15), (B, 1), device=device, generator=generator, dtype=torch.int32)
        spread_mid = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
        s_mid = (base_mid + spread_mid).clamp(0, T - 1)

        # 2. Standard endgame (at least one seat in target-26..target-1)
        max_end = torch.randint(max(1, T - 26), T, (B, 1), device=device, generator=generator, dtype=torch.int32)
        gaps = torch.randint(0, max(2, min(48, T)), (B, 4), device=device, generator=generator, dtype=torch.int32)
        gaps.scatter_(1, zero_seat, 0)
        s_end = (max_end - gaps).clamp(0, T - 1)

        # 3. Tight bubble / tie-break races (all 4 seats within 0..9 pts, 35% forced exact tie)
        bubble_hi = torch.randint(max(1, T - 14), T, (B, 1), device=device, generator=generator, dtype=torch.int32)
        tight_gaps = torch.randint(0, 10, (B, 4), device=device, generator=generator, dtype=torch.int32)
        tight_gaps.scatter_(1, zero_seat, 0)
        tie_seat = (zero_seat + torch.randint(1, 4, (B, 1), device=device, generator=generator)) & 3
        force_tie = torch.rand((B, 1), device=device, generator=generator) < 0.35
        tight_gaps = torch.where(force_tie, tight_gaps.scatter(1, tie_seat, 0), tight_gaps)
        s_tight = (bubble_hi - tight_gaps).clamp(0, T - 1)

        # 4. Extreme asymmetric (either 1 near-bust + 3 low, OR 1 runaway low + 3 near-bust)
        runaway_low = torch.randint(0, max(2, T // 4), (B, 4), device=device, generator=generator, dtype=torch.int32)
        near_bust = torch.randint(max(1, T - 18), T, (B, 4), device=device, generator=generator, dtype=torch.int32)
        is_one_bust = (torch.rand(B, device=device, generator=generator) < 0.5).unsqueeze(1)
        s_asym = torch.where(
            is_one_bust,
            torch.where(solo_mask, near_bust, runaway_low),
            torch.where(solo_mask, runaway_low, near_bust),
        )

        # 5. Rules-specific regime (PlayOK75 -26 moon negative scores vs WTA sudden death)
        if rules_id in (2, 3):
            neg_val = -torch.randint(1, 27, (B, 4), device=device, generator=generator, dtype=torch.int32)
            other_val = torch.randint(0, max(2, T - 5), (B, 4), device=device, generator=generator, dtype=torch.int32)
            s_special = torch.where(solo_mask, neg_val, other_val)
        else:
            sd_min = torch.randint(max(1, T - 10), T + 15, (B, 1), device=device, generator=generator, dtype=torch.int32)
            sd_hi = torch.randint(0, 20, (B, 4), device=device, generator=generator, dtype=torch.int32)
            s_special = sd_min + sd_hi
            s0 = zero_seat
            off = torch.randint(1, 3, (B, 1), device=device, generator=generator)
            s1 = (s0 + off) & 3
            s2 = (s0 + (3 - off)) & 3
            s_special.scatter_(1, s0, sd_min)
            s_special.scatter_(1, s1, sd_min)
            s_special.scatter_(1, s2, sd_min.clamp_min(T))

    scores = torch.where(
        (u < 0.18).unsqueeze(1),
        0,
        torch.where(
            (u < 0.43).unsqueeze(1),
            s_mid,
            torch.where(
                (u < 0.68).unsqueeze(1),
                s_end,
                torch.where(
                    (u < 0.82).unsqueeze(1),
                    s_tight,
                    torch.where((u < 0.92).unsqueeze(1), s_asym, s_special),
                ),
            ),
        ),
    )
    return scores.to(torch.int32)


def deal_hands_gpu(
    batch_size: int,
    device: torch.device,
    rules_id: int = 2,
    target_score: int | torch.Tensor = 75,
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
    target_score: int | torch.Tensor = 75,
    qs_breaks_hearts: bool | None = None,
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
        qs_breaks_hearts=rules_id == 3 if qs_breaks_hearts is None else qs_breaks_hearts,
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
    qs_breaks_hearts: bool = False,
) -> torch.Tensor:
    if is_lead:
        if is_t0:
            return hand & tb.two_clubs_mask
        non_hearts = hand & tb.not_heart[None, :]
        unbroken_legal = torch.where((hand & tb.not_penalty if qs_breaks_hearts else non_hearts).any(dim=1, keepdim=True), non_hearts, hand)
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
    b_idx = getattr(state, "b_idx", None)
    if b_idx is None:
        b_idx = tb.get_b_idx(state.batch_size)
    hand = state.hands[b_idx, state.current_actor]
    lead_suit = getattr(state, "cur_lead_suit", None)
    if lead_suit is None:
        lead_suit = state.cur_trick_cards[:, 0].clamp_min(0) // 13
    return _legal_mask_from_hand(
        hand, state.hearts_broken, lead_suit,
        state.trick_len == 0, state.trick_idx == 0, tb, state.qs_breaks_hearts,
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
    qs_breaks_hearts: bool,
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
        voids[b_idx, actor, :2 if qs_breaks_hearts else 3] |= forced_heart_lead[:, None]
        if qs_breaks_hearts:
            penalty_only[b_idx, actor] |= forced_heart_lead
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

    hearts_broken.bitwise_or_(is_heart_c | is_qs_c if qs_breaks_hearts else is_heart_c)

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


def step_gpu(state: GPUHeartsState, action: torch.Tensor, core=_step_core) -> None:
    tb = _EnvTables.get(state.device)
    idx = state.step_idx
    core(
        state.hands, state.hand_sizes, state.played_ord, state.played_actor, state.played_bool,
        state.voids, state.penalty_only, state.hand_points, state.hearts_taken, state.queen_captor,
        state.current_leader, state.hearts_broken, state.cur_trick_cards, state.cur_lead_suit,
        state.cur_trick_winner, state.cur_trick_win_rank, state.cur_trick_pts, state.cur_trick_has_qs,
        action, state.b_idx, tb.step_t[idx], idx % 4, tb.is_t0_t[1 if (idx // 4) == 0 else 0], tb, state.qs_breaks_hearts,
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
    out_known: bool | torch.Tensor,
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
    if isinstance(out_known, torch.Tensor) or out_known:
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
    target_score: int | torch.Tensor,
    rules_id: int,
    out_known: bool | torch.Tensor,
    in_known: bool | torch.Tensor,
    tb: _EnvTables,
) -> torch.Tensor:
    B = my.shape[0]
    u_scores = scores_rel.long() + 32768
    g_scores = torch.stack([u_scores & 0xFF, (u_scores >> 8) & 0xFF], dim=2).reshape(B, 8)
    g52 = tb.get_scalar_long(4).expand(B) if trick_len == 0 else ((cur_trick_winner - my) & 3)
    g53 = tb.const_0.expand(B) if trick_len == 0 else cur_trick_pts
    g_target = _target_bytes(target_score, B, tb)
    g_out_k = (
        out_known.to(device=my.device, dtype=torch.long).view(B)
        if isinstance(out_known, torch.Tensor)
        else (tb.const_1 if out_known else tb.const_0).expand(B)
    )
    g_in_k = (
        in_known.to(device=my.device, dtype=torch.long).view(B)
        if isinstance(in_known, torch.Tensor)
        else (tb.const_1 if in_known else tb.const_0).expand(B)
    )
    g_tail = torch.stack(
        [
            tb.const_1.expand(B),
            pass_dir,
            (current_leader - my) & 3,
            trick_idx_t.expand(B),
            trick_len_t.expand(B),
            hearts_broken.long(),
            g_out_k,
            g_in_k,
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
    out_known: bool | torch.Tensor = True,
    in_known: bool | torch.Tensor = True,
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
            state.trick_len == 0, state.trick_idx == 0, tb, state.qs_breaks_hearts,
        ) if seat is None else torch.zeros_like(my_hand)

    if isinstance(out_known, torch.Tensor):
        my_out = state.out_cards[b_idx, my] & out_known.to(device=state.device, dtype=torch.bool).view(B, 1)
    else:
        my_out = state.out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
    if isinstance(in_known, torch.Tensor):
        my_in = state.in_cards[b_idx, my] & in_known.to(device=state.device, dtype=torch.bool).view(B, 1)
    else:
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
    sparse_106 = torch.cat([card_sparse, (tb.wta_global_offsets if state.rules_id == 3 else tb.global_base_offsets) + g], dim=1)

    tac_bits = pack_tactical_bits_core(
        leg_4x13, leg_bits, uns_bits, my_suit_cnt, voids_rel, hpts_rel,
        state.trick_len, state.cur_trick_pts, state.cur_lead_suit,
        state.cur_trick_win_rank, state.cur_trick_has_qs, tb,
    )
    tactical_24 = unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=tactical_dtype)
    return dense_208, sparse_106, tactical_24, g


def sparse_for_rules_id(
    sparse_106: torch.Tensor, model_rules_id: int | None, state_rules_id: int
) -> torch.Tensor:
    """Remap the global rules_id token (col 52+50=102) to match a checkpoint's native header."""
    if model_rules_id is None or int(model_rules_id) == int(state_rules_id):
        return sparse_106
    tb = _EnvTables.get(sparse_106.device)
    rid = int(model_rules_id)
    tok = tb.global_base_offsets[50] + (0 if rid == 3 else rid)
    out = sparse_106.clone()
    out[:, 102] = tok
    return out


def _target_bytes(target, batch_size, tables):
    if isinstance(target, torch.Tensor):
        return torch.stack([target & 255, (target >> 8) & 255], dim=1)
    return torch.stack([tables.get_scalar_long(target & 255).expand(batch_size),
                        tables.get_scalar_long(target >> 8).expand(batch_size)], dim=1)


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
    g_target = _target_bytes(target_score, B, tb)
    c0 = tb.const_0.expand(B)
    c4 = tb.get_scalar_long(4).expand(B)
    sc4 = my_hand.view(B, 4, 13).sum(dim=2, dtype=torch.long)
    g_tail = torch.stack(
        [c0, pass_dir, c4, c0, c0, c0, c0, c0, tb.get_scalar_long(0 if rules_id == 3 else rules_id).expand(B), c4, c4, c0],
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


def precompute_oracle_hand_baselines(
    match_scores: torch.Tensor,
    util_table,
    target_score: int = 75,
    rules_id: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute hand-invariant DP baselines `(u_pre_abs [B,4], moon_self_u_abs [B,4])` once per hand.

    Batches all 4 moon hypotheses into a single `[4*B, 4]` utility lookup (52x faster than per-step).
    """
    B = match_scores.shape[0]
    dev = match_scores.device
    tb = _EnvTables.get(dev)
    ms_i32 = match_scores.to(torch.int32)
    u_pre_abs = util_table.u01_from_scores(ms_i32, target_score, rules_id)  # [B, 4]
    ms_4 = ms_i32.repeat(4, 1)                                              # [4*B, 4]
    hp_4 = tb.moon_hp_eye.repeat_interleave(B, dim=0)                       # [4*B, 4]
    moon_targets = target_score.repeat(4) if isinstance(target_score, torch.Tensor) else target_score
    u_moon_all = util_table.u01_hand_outcome(ms_4, hp_4, moon_targets, rules_id).view(4, B, 4)
    moon_self_u_abs = torch.stack(
        [u_moon_all[0, :, 0], u_moon_all[1, :, 1], u_moon_all[2, :, 2], u_moon_all[3, :, 3]],
        dim=1,
    )  # [B, 4]
    return u_pre_abs, moon_self_u_abs


def oracle_pass_features(state: GPUHeartsState) -> torch.Tensor:
    """Four pass features by absolute seat, fixed from deal to settlement."""
    tb = _EnvTables.get(state.device)
    out, received = state.out_cards.float(), state.in_cards.float()
    return torch.stack((
        (out * tb.card_points_f).sum(2) / 16,
        ((out * tb.is_low_rank_f).sum(2) == 3).float(),
        (received * tb.card_points_f).sum(2) / 16,
        received[:, :, QS_INDEX],
    ), dim=1)


def _build_oracle_x_528(
    state: GPUHeartsState,
    my: torch.Tensor,
    abs_of_rel: torch.Tensor,
    hands_4: torch.Tensor,
    scores_rel_i32: torch.Tensor,
    hpts_rel_i32: torch.Tensor,
    hearts_rel_i: torch.Tensor,
    hsizes_rel: torch.Tensor,
    voids_rel: torch.Tensor,
    tb: _EnvTables,
    util_table=None,
    precomputed_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    pass_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Core lossless 528-dim Perfect-Information Oracle encoder (shared by standalone & fused rollout)."""
    B = state.batch_size
    dev = state.device
    tl = state.trick_len
    ti = state.trick_idx
    b_idx = state.b_idx

    # 1. All 4 hands in relative seat order [B, 208]
    hands_rel = hands_4.float().reshape(B, 208)

    # 2. Trick state WITH explicit play order: lead_card_oh (52) + cur_trick_oh (52) + played (52) -> 156
    played_f = state.played_bool.float()
    cur_trick_oh = (state.played_ord > tb.trick_start_ord_t[ti]).float()
    if tl > 0:
        lead_card_oh = (tb.arange52[None, :] == state.cur_trick_cards[:, 0:1]).float()
    else:
        lead_card_oh = torch.zeros((B, 52), device=dev, dtype=torch.float32)

    # 3. Exact 4-seat vectors -> 32
    target = state.target_score[:, None].float() if isinstance(state.target_score, torch.Tensor) else float(state.target_score)
    inv_target = 1.0 / target
    scores_rel = scores_rel_i32.float() * inv_target
    hpts_rel = hpts_rel_i32.float() * (1.0 / 26.0)
    hearts_rel = hearts_rel_i.float() * (1.0 / 13.0)
    hsizes_rel_f = hsizes_rel.float() * (1.0 / 13.0)
    voids_rel_f = voids_rel.float().reshape(B, 16)

    # 4. Exact PlayOK75 / WTA GPUUtilityTable DP baselines -> 16
    if util_table is not None:
        u_live = util_table.u01_from_scores(scores_rel_i32 + hpts_rel_i32, state.target_score, state.rules_id)
        if precomputed_u is not None:
            u_pre_abs, moon_self_u_abs = precomputed_u
        else:
            u_pre_abs, moon_self_u_abs = precompute_oracle_hand_baselines(
                state.match_scores, util_table, state.target_score, state.rules_id
            )
        u_pre = u_pre_abs.gather(1, abs_of_rel)
        moon_self_u = moon_self_u_abs.gather(1, abs_of_rel)
    else:
        u_live = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        u_pre = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        moon_self_u = torch.zeros((B, 4), device=dev, dtype=torch.float32)
    margin_to_target = (target - (scores_rel_i32 + hpts_rel_i32).float()) * (1.0 / 26.0)

    # 5. Per-seat Suit Lengths [16], Contiguous Top Masters [16], Unavoidable Non-Masters [16] -> 48
    hands_4x4x13 = hands_4.view(B, 4, 4, 13).int()
    suit_lens_i = hands_4x4x13.sum(dim=3)
    suit_lens = suit_lens_i.float() * (1.0 / 13.0)
    alive_desc = torch.flip((~state.played_bool).view(B, 4, 13).int(), dims=[2])
    hands_desc = torch.flip(hands_4x4x13, dims=[3])
    alive_prefix = torch.cumsum(alive_desc, dim=2, dtype=torch.int32)
    held_prefix = torch.cumsum(hands_desc, dim=3, dtype=torch.int32)
    is_master = (hands_desc == 1) & (held_prefix == alive_prefix[:, None, :, :])
    masters_i = is_master.int().sum(dim=3)
    masters_cnt = masters_i.float() * (1.0 / 13.0)
    losers_cnt = (suit_lens_i - masters_i).float() * (1.0 / 13.0)

    # 6. Key Card Ownership (Q♠, K♠, A♠, Q♥, K♥, A♥ across 5 states: rel 0..3 or played) -> 30
    key_held = hands_4[:, :, tb.key_ids].float()          # [B, 4, 6]
    key_played = played_f[:, tb.key_ids].unsqueeze(1)     # [B, 1, 6]
    key_owner_30 = torch.cat([key_held, key_played], dim=1).transpose(1, 2).reshape(B, 30)

    # 7. Put the absolute-seat pass features in the acting viewer's order.
    if pass_features is None:
        pass_features = oracle_pass_features(state)
    pass_relative = pass_features.gather(2, abs_of_rel[:, None, :].expand(-1, 4, -1)).reshape(B, 16)

    # 8. Scalar Context (22 floats)
    cw_idx = tb.get_scalar_long(4).expand(B) if tl == 0 else ((state.cur_trick_winner - my) & 3)
    ls_idx = tb.get_scalar_long(4).expand(B) if tl == 0 else state.cur_lead_suit
    cw_oh = tb.eye5[cw_idx]                               # [B, 5]
    ls_oh = tb.eye5[ls_idx]                               # [B, 5]
    win_rank_norm = torch.zeros((B, 1), device=dev, dtype=torch.float32) if tl == 0 else (state.cur_trick_win_rank.float() * (1.0 / 12.0)).unsqueeze(1)
    pass_oh = tb.eye4[state.pass_dir]                     # [B, 4]
    qc_ge0 = state.queen_captor >= 0
    ctx_head = torch.stack(
        [
            tb.trick_idx_norm_t[ti].expand(B),
            tb.trick_len_norm_t[tl].expand(B),
            state.hearts_broken.float(),
            state.cur_trick_pts.float() * (1.0 / 16.0),
            state.cur_trick_has_qs.float(),
        ],
        dim=1,
    )                                                     # [B, 5]
    ctx_tail = torch.stack([qc_ge0.float(), ((state.queen_captor == my) & qc_ge0).float()], dim=1)  # [B, 2]

    return torch.cat(
        [
            hands_rel,                   # 208
            lead_card_oh,                # 52
            cur_trick_oh,                # 52
            played_f,                    # 52
            scores_rel,                  # 4
            hpts_rel,                    # 4
            hearts_rel,                  # 4
            hsizes_rel_f,                # 4
            voids_rel_f,                 # 16
            u_live,                      # 4
            u_pre,                       # 4
            moon_self_u,                 # 4
            margin_to_target,            # 4
            suit_lens.reshape(B, 16),    # 16
            masters_cnt.reshape(B, 16),  # 16
            losers_cnt.reshape(B, 16),   # 16
            key_owner_30,                # 30
            pass_relative,               # 16
            ctx_head,                    # 5
            cw_oh,                       # 5
            ls_oh,                       # 5
            win_rank_norm,               # 1
            pass_oh,                     # 4
            ctx_tail,                    # 2
        ],
        dim=1,
    )  # [B, 528]


def encode_oracle_state_gpu(
    state: GPUHeartsState,
    seat: torch.Tensor | None = None,
    util_table=None,
    precomputed_u: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Build lossless 528-dim Perfect-Information Oracle state relative to `seat`."""
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hands_4 = state.hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52))
    scores_rel_i32 = state.match_scores.gather(1, abs_of_rel).to(torch.int32)
    hpts_rel_i32 = state.hand_points.gather(1, abs_of_rel).to(torch.int32)
    hearts_rel_i = state.hearts_taken.gather(1, abs_of_rel)
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel)
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    return _build_oracle_x_528(
        state, my, abs_of_rel, hands_4, scores_rel_i32, hpts_rel_i32,
        hearts_rel_i, hsizes_rel, voids_rel, tb,
        util_table=util_table, precomputed_u=precomputed_u,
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


def _encode_rollout_step_core(
    hands: torch.Tensor,
    out_cards: torch.Tensor,
    in_cards: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    played_ord: torch.Tensor,
    played_actor: torch.Tensor,
    played_bool: torch.Tensor,
    voids: torch.Tensor,
    penalty_only: torch.Tensor,
    hand_points: torch.Tensor,
    hearts_taken: torch.Tensor,
    queen_captor: torch.Tensor,
    hand_sizes: torch.Tensor,
    opening_leader: torch.Tensor,
    current_leader: torch.Tensor,
    hearts_broken: torch.Tensor,
    cur_trick_cards: torch.Tensor,
    cur_lead_suit: torch.Tensor,
    cur_trick_winner: torch.Tensor,
    cur_trick_win_rank: torch.Tensor,
    cur_trick_pts: torch.Tensor,
    cur_trick_has_qs: torch.Tensor,
    card_owner_abs: torch.Tensor,
    b_idx: torch.Tensor,
    u_live_abs: torch.Tensor,
    u_pre_abs: torch.Tensor,
    moon_self_u_abs: torch.Tensor,
    pass_features: torch.Tensor,
    trick_idx_t: torch.Tensor,
    trick_len_t: torch.Tensor,
    trick_start_ord_t: torch.Tensor,
    trick_idx_norm_t: torch.Tensor,
    trick_len_norm_t: torch.Tensor,
    is_t0_t: torch.Tensor,
    is_t12_t: torch.Tensor,
    pos_bit_t: torch.Tensor,
    opp_behind_mask_t: torch.Tensor,
    target_lo_t: torch.Tensor,
    target_hi_t: torch.Tensor,
    target_f_t: torch.Tensor,
    inv_target_t: torch.Tensor,
    is_lead: bool,
    unpack_tactical: bool,
    rules_id: int,
    qs_breaks_hearts: bool,
    out_known: bool | torch.Tensor,
    in_known: bool | torch.Tensor,
    tactical_dtype: torch.dtype,
    oracle_dtype: torch.dtype,
    sparse_dtype: torch.dtype,
    tb: _EnvTables,
):
    """Pure-tensor rollout encoder compiled cleanly into <=4 static CUDA/Inductor graphs across all 52 plies."""
    B = hands.shape[0]
    my = (current_leader + trick_len_t) & 3
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3

    hands_rel_bool = hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52))
    my_hand = hands_rel_bool[:, 0, :]

    if is_lead:
        non_hearts = my_hand & tb.not_heart[None, :]
        unbroken_legal = torch.where(
            (my_hand & tb.not_penalty if qs_breaks_hearts else non_hearts).any(dim=1, keepdim=True),
            non_hearts,
            my_hand,
        )
        normal_lead = torch.where(hearts_broken[:, None], my_hand, unbroken_legal)
        legal = torch.where(is_t0_t, my_hand & tb.two_clubs_mask, normal_lead)
    else:
        follow = my_hand & (tb.suit_of_card[None, :] == cur_lead_suit[:, None])
        has_follow = follow.any(dim=1, keepdim=True)
        non_pen = my_hand & tb.not_penalty[None, :]
        slough_t0 = torch.where(non_pen.any(dim=1, keepdim=True), non_pen, my_hand)
        slough = torch.where(is_t0_t, slough_t0, my_hand)
        legal = torch.where(has_follow, follow, slough)

    if isinstance(out_known, torch.Tensor):
        ok_b = out_known.to(device=hands.device, dtype=torch.bool).view(B, 1)
        my_out = out_cards[b_idx, my] & ok_b
        ok_g = ok_b.squeeze(1).long()
    else:
        my_out = out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
        ok_g = (tb.const_1 if out_known else tb.const_0).expand(B)
    if isinstance(in_known, torch.Tensor):
        ik_b = in_known.to(device=hands.device, dtype=torch.bool).view(B, 1)
        my_in = in_cards[b_idx, my] & ik_b
        ik_g = ik_b.squeeze(1).long()
    else:
        my_in = in_cards[b_idx, my] if in_known else torch.zeros_like(my_hand)
        ik_g = (tb.const_1 if in_known else tb.const_0).expand(B)
    dense_208 = torch.cat([my_hand, my_out, my_in, legal], dim=1).float()

    voids_rel = voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    pen_rel = penalty_only.gather(1, abs_of_rel)
    hsizes_rel = hand_sizes.gather(1, abs_of_rel)
    hpts_rel = hand_points.gather(1, abs_of_rel)
    hearts_rel_i = hearts_taken.gather(1, abs_of_rel)
    scores_rel = match_scores.gather(1, abs_of_rel)

    unseen = (~my_hand) & (~played_bool)
    domain = _compute_domain_suit_level(hsizes_rel, voids_rel, pen_rel, unseen, my_out, pass_dir, out_known, tb)

    rel_actor_card = (played_actor.long() - my[:, None]) & 3
    joint_idx = tb.card_joint_base[None, :] + (played_ord.long() - 1).clamp_min(0) * 4 + rel_actor_card
    dom_idx = tb.card_dom_base[None, :] + domain
    card_sparse = torch.where(played_bool, joint_idx, torch.where(domain > 0, dom_idx, PLAY_BAG_ROWS))

    leg_4x13 = legal.view(B, 4, 13)
    packed = torch.cat([leg_4x13, unseen.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    leg_bits = packed[:, 0:4, 0].to(torch.int32)
    uns_bits = packed[:, 4:8, 0].to(torch.int32)
    my_suit_cnt = packed[:, 8:12, 1].to(torch.long)

    # Globals [B, 54] (target passed via 0-D or [B] tensors -> zero recompiles on mixed targets 75/100/150!)
    u_scores = scores_rel.long() + 32768
    g_scores = torch.stack([u_scores & 0xFF, (u_scores >> 8) & 0xFF], dim=2).reshape(B, 8)
    g52 = tb.const_4.expand(B) if is_lead else ((cur_trick_winner - my) & 3)
    g53 = tb.const_0.expand(B) if is_lead else cur_trick_pts
    g_target = torch.stack([target_lo_t.expand(B), target_hi_t.expand(B)], dim=1)
    g_tail = torch.stack(
        [
            tb.const_1.expand(B),
            pass_dir,
            (current_leader - my) & 3,
            trick_idx_t.expand(B),
            trick_len_t.expand(B),
            hearts_broken.long(),
            ok_g,
            ik_g,
            tb.get_scalar_long(rules_id).expand(B),
            (opening_leader - my) & 3,
            g52,
            g53,
        ],
        dim=1,
    )
    g = torch.cat(
        [
            g_scores, g_target, voids_rel.reshape(B, 16).long(), pen_rel.long(),
            hsizes_rel, hpts_rel, my_suit_cnt, g_tail,
        ],
        dim=1,
    )
    sparse_106 = torch.cat(
        [card_sparse, (tb.wta_global_offsets if rules_id == 3 else tb.global_base_offsets) + g], dim=1
    )
    if sparse_dtype != torch.long:
        sparse_106 = sparse_106.to(sparse_dtype)

    # 24-bit tactical features (branchless over trick_len 1..3 via pos_bit_t + opp_behind_mask_t)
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
    if is_lead:
        b_bits = b_bits | 1
    else:
        b_bits = (
            b_bits
            | ((cur_trick_pts > 0).to(torch.int32) << 12)
            | (cur_trick_has_qs.to(torch.int32) << 13)
            | pos_bit_t
        )

    opp_void_4 = (voids_rel & opp_behind_mask_t[None, :, None]).any(dim=1)
    s_bits = (
        ((my_suit_cnt == 1).to(torch.int32) << 19)
        | ((my_suit_cnt == 2).to(torch.int32) << 20)
        | (opp_void_4.to(torch.int32) << 22)
    )
    c_bits = (
        tb.tac_static_bits
        | (leg_lo.to(torch.int32) << 6)
        | (leg_hi.to(torch.int32) << 7)
        | (uns_boss.to(torch.int32) << 17)
        | (uns_lo.to(torch.int32) << 18)
    )
    if not is_lead:
        is_follow_4 = cur_lead_suit[:, None] == tb.arange4[None, :]
        s_bits = s_bits | (is_follow_4.to(torch.int32) << 1) | ((~is_follow_4).to(torch.int32) << 2)
        win_r = cur_trick_win_rank.clamp(0, 12)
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
    tac_bits_4x13 = torch.where(leg_4x13, b_bits[:, None, None] | s_bits[:, :, None] | c_bits, 0)
    tac_bits_52 = tac_bits_4x13.reshape(B, 52)
    tactical_24 = unpack_tactical_bits_gpu(tac_bits_4x13, tb=tb, out_dtype=tactical_dtype) if unpack_tactical else None

    # Lossless 528-dim Perfect-Information Oracle state (reuses trick-invariant u_live_abs!)
    hands_rel = hands_rel_bool.float().reshape(B, 208)
    played_f = played_bool.float()
    cur_trick_oh = (played_ord > trick_start_ord_t).float()
    if is_lead:
        lead_card_oh = torch.zeros((B, 52), device=hands.device, dtype=torch.float32)
    else:
        lead_card_oh = (tb.arange52[None, :] == cur_trick_cards[:, 0:1]).float()

    scores_rel_i32 = scores_rel.to(torch.int32)
    hpts_rel_i32 = hpts_rel.to(torch.int32)
    scores_rel_f = scores_rel_i32.float() * inv_target_t
    hpts_rel_f = hpts_rel_i32.float() * (1.0 / 26.0)
    h_rel_f = hearts_rel_i.float()
    hearts_rel_f = h_rel_f * (1.0 / 13.0)
    hsizes_rel_f = hsizes_rel.float() * (1.0 / 13.0)
    voids_rel_f = voids_rel.float().reshape(B, 16)

    u_live = u_live_abs.gather(1, abs_of_rel)
    u_pre = u_pre_abs.gather(1, abs_of_rel)
    moon_self_u = moon_self_u_abs.gather(1, abs_of_rel)
    margin_to_target = (target_f_t - (scores_rel_i32 + hpts_rel_i32).float()) * (1.0 / 26.0)

    hands_4x4x13 = hands_rel_bool.view(B, 4, 4, 13).int()
    suit_lens_i = hands_4x4x13.sum(dim=3)
    suit_lens = suit_lens_i.float() * (1.0 / 13.0)
    alive_desc = torch.flip((~played_bool).view(B, 4, 13).int(), dims=[2])
    hands_desc = torch.flip(hands_4x4x13, dims=[3])
    alive_prefix = torch.cumsum(alive_desc, dim=2, dtype=torch.int32)
    held_prefix = torch.cumsum(hands_desc, dim=3, dtype=torch.int32)
    is_master = (hands_desc == 1) & (held_prefix == alive_prefix[:, None, :, :])
    masters_i = is_master.int().sum(dim=3)
    masters_cnt = masters_i.float() * (1.0 / 13.0)
    losers_cnt = (suit_lens_i - masters_i).float() * (1.0 / 13.0)

    key_held = hands_rel_bool[:, :, tb.key_ids].float()
    key_played = played_f[:, tb.key_ids].unsqueeze(1)
    key_owner_30 = torch.cat([key_held, key_played], dim=1).transpose(1, 2).reshape(B, 30)
    pass_relative = pass_features.gather(2, abs_of_rel[:, None, :].expand(-1, 4, -1)).reshape(B, 16)

    cw_rel = (cur_trick_winner - my) & 3
    cw_idx = tb.const_4.expand(B) if is_lead else cw_rel
    ls_idx = tb.const_4.expand(B) if is_lead else cur_lead_suit
    cw_oh = tb.eye5[cw_idx]
    ls_oh = tb.eye5[ls_idx]
    win_rank_norm = (
        torch.zeros((B, 1), device=hands.device, dtype=torch.float32)
        if is_lead
        else (cur_trick_win_rank.float() * (1.0 / 12.0)).unsqueeze(1)
    )
    pass_oh = tb.eye4[pass_dir]
    qc_ge0 = queen_captor >= 0
    ctx_head = torch.stack(
        [
            trick_idx_norm_t.expand(B),
            trick_len_norm_t.expand(B),
            hearts_broken.float(),
            cur_trick_pts.float() * (1.0 / 16.0),
            cur_trick_has_qs.float(),
        ],
        dim=1,
    )
    ctx_tail = torch.stack([qc_ge0.float(), ((queen_captor == my) & qc_ge0).float()], dim=1)
    oracle_x = torch.cat(
        [
            hands_rel, lead_card_oh, cur_trick_oh, played_f,
            scores_rel_f, hpts_rel_f, hearts_rel_f, hsizes_rel_f, voids_rel_f,
            u_live, u_pre, moon_self_u, margin_to_target,
            suit_lens.reshape(B, 16), masters_cnt.reshape(B, 16), losers_cnt.reshape(B, 16),
            key_owner_30, pass_relative, ctx_head, cw_oh, ls_oh, win_rank_norm, pass_oh, ctx_tail,
        ],
        dim=1,
    )
    if oracle_dtype != torch.float32:
        oracle_x = oracle_x.to(oracle_dtype)

    # Outcome context (branchless on trick 12 via is_t12_t)
    q_done = torch.where(qc_ge0, (queen_captor - my) & 3, -1)
    table_qs = cur_trick_has_qs
    table_hearts_raw = (cur_trick_pts - table_qs.long() * 13).float()
    cur_leader_rel = (current_leader - my) & 3
    pos_of_rel = (tb.arange4[None, :] - cur_leader_rel[:, None]) & 3
    cand = pos_of_rel >= trick_len_t
    if not is_lead:
        cand = cand | (tb.arange4[None, :] == cw_rel[:, None])
    eff_hearts = torch.where(is_t12_t, (13.0 - h_rel_f.sum(dim=1)).clamp_min(0.0), table_hearts_raw)
    queen_bundled = torch.where(is_t12_t, q_done < 0, table_qs)
    cand_non12 = torch.where((cur_trick_pts == 0)[:, None], tb.default_cand_4, cand)
    cand = torch.where(is_t12_t, cand, cand_non12)

    owner_lbl = torch.where(unseen, (((card_owner_abs - my[:, None].to(torch.int8)) & 3) - 1), -1)
    dom_mask = domain.to(torch.uint8)
    return (
        legal, dense_208, sparse_106, tactical_24, tac_bits_52, oracle_x,
        h_rel_f, eff_hearts, cand, q_done, queen_bundled, owner_lbl, dom_mask,
    )


def encode_rollout_step_gpu(
    state: GPUHeartsState,
    out_known: bool | torch.Tensor = True,
    in_known: bool | torch.Tensor = True,
    tactical_dtype: torch.dtype = torch.float32,
    return_tactical_bits: bool = False,
    util_table=None,
    precomputed_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    unpack_tactical: bool = True,
    pass_features: torch.Tensor | None = None,
    u_live_abs: torch.Tensor | None = None,
    oracle_dtype: torch.dtype = torch.float32,
    sparse_dtype: torch.dtype = torch.long,
    core=_encode_rollout_step_core,
):
    """Fused single-pass rollout encoder for `ml/gpu_train.py::collect_selfplay_rollout`.

    Returns `(legal, dense_208, sparse_106, tactical_24, tac_bits, oracle_x, octx, owner_lbl, dom_mask)`
    with zero duplicate gathers, O(1) `owner_lbl` via `card_owner_abs`, and 12x smaller `tac_bits`.
    Supports compiled `core` (`<=4` static Inductor graphs across all 52 plies and mixed targets).
    """
    B = state.batch_size
    tb = _EnvTables.get(state.device)
    tl = state.trick_len
    ti = state.trick_idx

    if pass_features is None:
        pass_features = oracle_pass_features(state)

    if util_table is not None:
        if precomputed_u is not None:
            u_pre_abs, moon_self_u_abs = precomputed_u
        else:
            u_pre_abs, moon_self_u_abs = precompute_oracle_hand_baselines(
                state.match_scores, util_table, state.target_score, state.rules_id
            )
        if u_live_abs is None:
            if ti == 0:
                u_live_abs = u_pre_abs
            else:
                u_live_abs = util_table.u01_from_scores(
                    state.match_scores.to(torch.int32) + state.hand_points.to(torch.int32),
                    state.target_score,
                    state.rules_id,
                )
    else:
        z4 = torch.zeros((B, 4), device=state.device, dtype=torch.float32)
        u_live_abs = z4 if u_live_abs is None else u_live_abs
        u_pre_abs = z4
        moon_self_u_abs = z4

    target_lo_t, target_hi_t, _, target_f_t, inv_target_t = tb.get_target_tensors(state.target_score)

    (
        legal, dense_208, sparse_106, tactical_24, tac_bits_52, oracle_x,
        h_rel_f, eff_hearts, cand, q_done, queen_bundled, owner_lbl, dom_mask,
    ) = core(
        state.hands, state.out_cards, state.in_cards, state.pass_dir, state.match_scores,
        state.played_ord, state.played_actor, state.played_bool, state.voids, state.penalty_only,
        state.hand_points, state.hearts_taken, state.queen_captor, state.hand_sizes,
        state.opening_leader, state.current_leader, state.hearts_broken,
        state.cur_trick_cards, state.cur_lead_suit, state.cur_trick_winner,
        state.cur_trick_win_rank, state.cur_trick_pts, state.cur_trick_has_qs,
        state.card_owner_abs, state.b_idx,
        u_live_abs, u_pre_abs, moon_self_u_abs, pass_features,
        tb.trick_idx_t[ti], tb.trick_len_t[tl], tb.trick_start_ord_t[ti],
        tb.trick_idx_norm_t[ti], tb.trick_len_norm_t[tl],
        tb.is_t0_t[1 if ti == 0 else 0], tb.is_t12_t[1 if ti == 12 else 0],
        tb.pos_bit_t[tl], tb.opp_behind_mask[tl],
        target_lo_t, target_hi_t, target_f_t, inv_target_t,
        tl == 0, unpack_tactical, state.rules_id, state.qs_breaks_hearts,
        out_known, in_known, tactical_dtype, oracle_dtype, sparse_dtype, tb,
    )
    octx = {
        "h": h_rel_f,
        "table_hearts": eff_hearts,
        "candidate_w": cand,
        "queen_completed": q_done,
        "queen_bundled": queen_bundled,
    }
    if return_tactical_bits:
        return legal, dense_208, sparse_106, tactical_24, tac_bits_52, oracle_x, octx, owner_lbl, dom_mask
    return legal, dense_208, sparse_106, tactical_24, oracle_x, octx, owner_lbl, dom_mask


def human_meta_pass_gpu(hands: torch.Tensor) -> torch.Tensor:
    """A PlayOK stress opponent. Score only each passer's private rack."""
    tb = _EnvTables.get(hands.device)
    rank = tb.rank_of_card.float()
    score = rank + 2.5 * tb.is_heart.float()
    score = score + 2 * ((rank < 7) & tb.is_heart)
    score = score + 2 * ((rank >= 7) & (rank <= 9) & tb.is_heart)
    score = score + 3 * ((tb.suit_of_card == 2) & (rank >= 10))
    score = score + 4 * (tb.is_heart & (rank == 11)) - 2 * (tb.is_heart & (rank == 10))
    score = score - 9 * (tb.is_heart & (rank == 12))
    # Variation in marginal choices, shared across counterfactual candidates.
    noise = torch.rand(hands.shape, device=hands.device) * 15
    return (score + noise).masked_fill(~hands, -torch.inf).topk(3, dim=-1).indices


def _heuristic_play_core(
    hands: torch.Tensor,
    in_cards: torch.Tensor,
    played_bool: torch.Tensor,
    hand_points: torch.Tensor,
    voids: torch.Tensor,
    match_scores: torch.Tensor,
    current_leader: torch.Tensor,
    cur_lead_suit: torch.Tensor,
    cur_trick_winner: torch.Tensor,
    cur_trick_win_rank: torch.Tensor,
    cur_trick_pts: torch.Tensor,
    cur_trick_has_qs: torch.Tensor,
    b_idx: torch.Tensor,
    legal_mask: torch.Tensor,
    trick_len_t: torch.Tensor,
    is_t0_t: torch.Tensor,
    is_t4_t: torch.Tensor,
    is_last_t: torch.Tensor,
    opp_behind_mask_t: torch.Tensor,
    target_i_t: torch.Tensor,
    is_lead: bool,
    exploiter_mode: bool,
    human_meta: bool,
    tb: _EnvTables,
) -> torch.Tensor:
    """Pure-tensor compiled core for `heuristic_play_gpu` (<=2 Inductor graphs per opponent mode)."""
    B = hands.shape[0]
    my = (current_leader + trick_len_t) & 3

    my_hand = hands[b_idx, my]
    unseen = (~my_hand) & (~played_bool)
    packed = torch.cat([unseen.view(B, 4, 13), my_hand.view(B, 4, 13)], dim=1).float() @ tb.pack_13x2
    uns_bits = packed[:, 0:4, 0].to(torch.int32)
    my_hand_bits = packed[:, 4:8, 0].to(torch.int32)
    my_suit_cnt = packed[:, 4:8, 1]

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hpts_rel = hand_points.gather(1, abs_of_rel)
    voids_rel = voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))

    uns_b = uns_bits[:, :, None]
    is_boss = (uns_b & tb.above_mask_13[None, None, :]) == 0

    qs_unseen = (uns_bits[:, 2] & 1024) != 0
    has_qs = (my_hand_bits[:, 2] & 1024) != 0
    qs_live = qs_unseen | has_qs

    hp_sum = hpts_rel.sum(dim=1, keepdim=True)
    opp_sole = (hpts_rel[:, 1:] >= 6) & (hpts_rel[:, 1:] == hp_sum)
    opp_moon = opp_sole.any(dim=1)
    shooter_rel = opp_sole.long().argmax(dim=1) + 1

    my_4x13 = my_hand.view(B, 4, 13)
    my_boss_cnt = (is_boss & my_4x13).sum(dim=(1, 2))
    my_viable = (hpts_rel[:, 1:].sum(dim=1) == 0) & (hp_sum.squeeze(1) < 26)
    my_top_h = my_4x13[:, 3, 10:13].sum(dim=1)
    my_non_boss_cnt = ((~is_boss) & my_4x13).sum(dim=(1, 2))
    locked_moon = (hpts_rel[:, 0] >= 13) & (my_boss_cnt >= 2)
    struct_moon = (
        exploiter_mode
        & (my_top_h >= 2)
        & (my_suit_cnt[:, 3] >= 5)
        & (my_boss_cnt >= 4)
        & (my_non_boss_cnt <= 4)
    )
    if human_meta:
        received_queen = in_cards[b_idx, my, QS_INDEX]
        struct_moon = struct_moon | (
            (my_boss_cnt >= 2) & (my_top_h >= 1) & (
                received_queen | ((my_top_h >= 2) & (my_suit_cnt[:, 3] >= 4))
            )
        )
    my_moon = my_viable & (locked_moon | struct_moon)
    rank_13 = tb.rank_f_13[None, None, :]

    if is_lead:
        is_under_unseen = (uns_b != 0) & ((uns_b & tb.below_mask_13[None, None, :]) == 0)
        any_opp_void_4 = voids_rel[:, 1:, :].any(dim=1)
        shooter_void_4 = voids_rel[b_idx, shooter_rel]
        has_high_spade = (my_hand_bits[:, 2] & (0b111 << 10)) != 0

        suit_bias = -any_opp_void_4.float() * (3.0 + qs_live.float() * 4.0)[:, None]
        suit_bias = suit_bias + ((my_suit_cnt <= 2) & (~any_opp_void_4)).float() * 2.5
        suit_bias[:, 3] -= 5.5
        suit_bias[:, 2] += (qs_unseen & (~has_high_spade) & (~any_opp_void_4[:, 2])).float() * 8.0
        suit_bias[:, :3] -= (opp_moon[:, None] & shooter_void_4[:, :3]).float() * 14.0

        scores = suit_bias[:, :, None] - rank_13 * 1.5 + is_under_unseen.float() * 4.5
        scores[:, 3, :] -= tb.rank_f_13[None, :] * 0.6
        scores[:, 3, :] += (opp_moon[:, None] & is_boss[:, 3, :]).float() * 42.0
        scores[:, 3, :7] += (opp_moon[:, None] & (~is_boss[:, 3, :7])).float() * 12.0
        scores[:, 2, 10] -= 40.5
        scores[:, 2, 11:] -= (qs_unseen.float() * 24.0 + 2.5)[:, None]
        scores[:, 2, 10:] -= (qs_unseen & (~has_high_spade) & (~any_opp_void_4[:, 2])).float()[:, None] * 8.0

        moon_lead = (
            is_boss.float() * (34.0 + rank_13 * 0.5)
            - (is_boss & tb.is_heart_4x13).float() * 4.0
            + (~is_boss).float() * (4.0 - rank_13 * 0.5)
        )
        moon_lead[:, 2, 10] -= (~is_boss[:, 2, 10]).float() * 22.0
        moon_lead[:, :3, :6] += torch.where(is_t4_t, (~is_boss[:, :3, :6]).float() * 14.0, 0.0)
        scores = torch.where(my_moon[:, None, None], moon_lead, scores)
        return scores.reshape(B, 52).masked_fill(~legal_mask, -1e9).argmax(dim=1)

    lead_suit = cur_lead_suit
    leg_4x13 = legal_mask.view(B, 4, 13)
    follow_leg_13 = leg_4x13[b_idx, lead_suit]
    has_follow = follow_leg_13.any(dim=1)

    has_pts = cur_trick_pts > 0
    cur_leader_rel = (current_leader - my) & 3
    cw_rel = (cur_trick_winner - my) & 3
    shooter_pos = (shooter_rel - cur_leader_rel) & 3
    shooter_behind = opp_moon & (shooter_pos > trick_len_t)
    shooter_winning = opp_moon & (cw_rel == shooter_rel)
    must_stop = opp_moon & has_pts & (shooter_winning | shooter_behind)
    mate_breaks = opp_moon & has_pts & (~shooter_winning) & (~shooter_behind)

    beats_13 = tb.arange13[None, :] > cur_trick_win_rank[:, None]
    duck_13 = 45.0 + tb.rank_f_13[None, :] * 2.2 + mate_breaks.float()[:, None] * 50.0
    duck_moon = torch.where(has_pts[:, None], -90.0 + tb.rank_f_13[None, :] * 0.5, 20.0 + tb.rank_f_13[None, :] * 0.5)

    opp_void_4 = (voids_rel & opp_behind_mask_t[None, :, None]).any(dim=1)
    opp_behind_void_lead = opp_void_4[b_idx, lead_suit]

    scores_rel = match_scores.gather(1, abs_of_rel)
    my_near_bust = ((scores_rel[:, 0] + hpts_rel[:, 0]) >= (target_i_t - 15)).float()

    is_boss_lead = is_boss[b_idx, lead_suit]
    is_spade_lead = lead_suit == 2

    win_t0 = (34.0 + tb.rank_f_13[None, :] * 1.8).expand(B, 13)
    win_danger = (
        12.0 - tb.rank_f_13[None, :] * 1.8
        - opp_behind_void_lead.float()[:, None] * 6.0
        - (has_pts.float() * (8.0 + my_near_bust * 6.0))[:, None]
    )
    win_danger[:, 10] -= is_spade_lead.float() * 85.0
    win_danger_nonlast = win_danger.clone()
    win_danger_nonlast[:, 11:] -= (is_spade_lead & qs_unseen).float()[:, None] * 30.0
    win_clean = 50.0 + tb.rank_f_13[None, :] * 2.0 - (opp_moon[:, None] & is_boss_lead).float() * 15.0
    win_clean[:, 10] -= is_spade_lead.float() * 110.0
    win_clean[:, 11:] += (is_spade_lead & (~cur_trick_has_qs)).float()[:, None] * 35.0
    win_last = torch.where((~has_pts)[:, None], win_clean, win_danger)
    win_nont0 = torch.where(is_last_t, win_last, win_danger_nonlast)
    win_base = torch.where(is_t0_t, win_t0, win_nont0)

    win_stop = 105.0 + torch.where(
        shooter_behind[:, None], is_boss_lead.float() * 20.0 + tb.rank_f_13[None, :] * 1.2, -tb.rank_f_13[None, :] * 0.8
    )
    win_stop[:, 10] -= is_spade_lead.float() * 45.0
    win_self = torch.where(has_pts[:, None], 95.0, 52.0) + is_boss_lead.float() * 14.0 + tb.rank_f_13[None, :] * 1.0

    win_13 = torch.where(must_stop[:, None], win_stop, torch.where(my_moon[:, None], win_self, win_base))
    duck_use = torch.where(my_moon[:, None], duck_moon, duck_13)
    follow_13 = torch.where(beats_13, win_13, duck_use)
    act_follow = lead_suit * 13 + follow_13.masked_fill(~follow_leg_13, -1e9).argmax(dim=1)

    safe_break = opp_moon & (~shooter_winning) & (~shooter_behind)
    protect_moon = opp_moon & (~safe_break)
    slough = rank_13 * 1.3 + ((my_suit_cnt == 1)[:, :, None] & (~is_boss)).float() * 9.0
    slough[:, 3, :] += 26.0 + tb.rank_f_13[None, :] * 2.4 - (my_suit_cnt[:, 3:4] == 1).float() * 7.0
    slough[:, 3, :] += safe_break.float()[:, None] * (75.0 + tb.rank_f_13[None, :] * 1.2)
    slough[:, 3, :] -= protect_moon.float()[:, None] * (95.0 + tb.rank_f_13[None, :] * 1.5)
    slough -= (protect_moon[:, None, None] & is_boss).float() * 40.0
    slough[:, 2, 10] += 135.0 + safe_break.float() * 10.0 - protect_moon.float() * 250.0
    slough[:, 2, 11:] += qs_live.float()[:, None] * (78.0 + tb.rank_f_13[None, 11:] * 1.5)

    slough_moon = (
        (12.0 - rank_13) * 1.2
        - is_boss.float() * 30.0
        + ((my_suit_cnt == 1)[:, :, None] & (~is_boss)).float() * 25.0
    )
    slough_moon[:, 3, :] -= 120.0
    slough_moon[:, 2, 10] -= 120.0
    slough = torch.where(my_moon[:, None, None], slough_moon, slough)

    act_slough = slough.reshape(B, 52).masked_fill(~legal_mask, -1e9).argmax(dim=1)
    return torch.where(has_follow, act_follow, act_slough)


def heuristic_play_gpu(
    state: GPUHeartsState,
    legal_mask: torch.Tensor,
    exploiter_mode: bool = True,
    human_meta: bool = False,
    core=_heuristic_play_core,
) -> torch.Tensor:
    """Fast GPU-vectorized Expert Card-Counting, Anti-Moon Defender & ShootMoon Exploiter Bot.

    Combines Neon 1's bitmask-vectorized card-counting/anti-moon defender (+60 match Elo over
    baseline) with Hydrogen's structural ShootMoon exploiter, Trick-0 high-club shedding, and
    hold-Q♠/hold-hearts anti-moon sloughing so the R-NaD league trains against both committed
    moon shooters and ruthless moon stoppers.
    """
    tb = _EnvTables.get(state.device)
    tl = state.trick_len
    ti = state.trick_idx
    _, _, target_i_t, _, _ = tb.get_target_tensors(state.target_score)
    return core(
        state.hands, state.in_cards, state.played_bool, state.hand_points, state.voids,
        state.match_scores, state.current_leader, state.cur_lead_suit, state.cur_trick_winner,
        state.cur_trick_win_rank, state.cur_trick_pts, state.cur_trick_has_qs,
        state.b_idx, legal_mask,
        tb.trick_len_t[tl], tb.is_t0_t[1 if ti == 0 else 0], tb.is_t4_t[1 if ti <= 4 else 0],
        tb.is_last_t[1 if tl == 3 else 0], tb.opp_behind_mask[tl], target_i_t,
        tl == 0, exploiter_mode, human_meta, tb,
    )


def heuristic_pass_gpu(pre_hands: torch.Tensor, pass_dir: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized set-aware 3-card passer [B, 4, 3] long over all 286 hand triples.

    Evaluates:
    - Concave Q♠ guard curve & Pass-Left vs Pass-Right asymmetry
    - Guarded A♠/K♠ relief (never dumps A♠ from 5+ spade holdings)
    - True set-level void/singleton bonuses in ♣/♦/♠ & anti-moon-kit penalty
    - Moon-shot pass archetype when holding >=2 of {Q♥, K♥, A♥} & 5+ hearts
    """
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)
    N = B * 4

    flat_hands = pre_hands.view(N, 52)
    keys = torch.where(flat_hands, tb.arange52[None, :], 99)
    hand_13 = torch.topk(keys, k=13, dim=1, largest=False, sorted=True).values  # [N, 13]

    cand_cards = hand_13[:, tb.triples]  # [N, 286, 3]
    pass_mask = torch.zeros((N, 286, 52), device=dev, dtype=torch.bool)
    pass_mask.scatter_(2, cand_cards, True)
    kept_mask = flat_hands.unsqueeze(1) & (~pass_mask)

    kept_4x13 = kept_mask.view(N, 286, 4, 13).int()
    pass_4x13 = pass_mask.view(N, 286, 4, 13).int()
    kept_slen = kept_4x13.sum(dim=3)  # [N, 286, 4]

    kept_s = kept_4x13[:, :, 2, :]
    low_spades = kept_s[:, :, :10].sum(dim=2)
    has_qs = kept_s[:, :, 10] > 0
    has_ks = kept_s[:, :, 11] > 0
    has_as = kept_s[:, :, 12] > 0
    pass_qs = pass_4x13[:, :, 2, 10] > 0
    pass_ks = pass_4x13[:, :, 2, 11] > 0
    pass_as = pass_4x13[:, :, 2, 12] > 0

    pdir_rep = pass_dir[:, None].expand(B, 4).reshape(N, 1)
    is_left = pdir_rep == 0
    is_right = pdir_rep == 1

    qs_keep_val = torch.where(
        low_spades >= 4, 2.0, torch.where(low_spades == 3, -5.0, torch.where(low_spades == 2, -16.0, -24.0))
    )
    qs_keep_val = qs_keep_val + torch.where(is_left & (low_spades >= 3), 3.0, 0.0)
    score = torch.where(has_qs, qs_keep_val, 0.0)
    score = score + torch.where(pass_qs & is_left, -4.0, torch.where(pass_qs & is_right, 2.5, 0.0))

    ak_pen_as = (-10.0 + low_spades.float() * 3.2).clamp(-10.0, 0.5)
    ak_pen_ks = (-8.0 + low_spades.float() * 2.8).clamp(-10.0, 0.5)
    score = score + torch.where((~has_qs) & has_as, ak_pen_as, 0.0)
    score = score + torch.where((~has_qs) & has_ks, ak_pen_ks, 0.0)
    score = score - torch.where(is_left & pass_qs & (has_as | has_ks), 4.0, 0.0)

    score = score + torch.where(kept_slen[:, :, 0] == 0, 5.5, torch.where(kept_slen[:, :, 0] == 1, 1.5, 0.0))
    score = score + torch.where(kept_slen[:, :, 1] == 0, 7.0, torch.where(kept_slen[:, :, 1] == 1, 2.5, 0.0))
    score = score + torch.where(kept_slen[:, :, 2] == 0, 7.5, 0.0)

    ranks_f = tb.rank_of_card.float().view(1, 1, 52)
    is_h_52 = tb.is_heart.view(1, 1, 52)
    kept_c_short = kept_slen[:, :, tb.suit_of_card] <= 3
    card_pen = (
        torch.where(is_h_52 & (ranks_f >= 6), (ranks_f - 5.0) * 1.4, 0.0)
        + torch.where(tb.is_minor & (ranks_f >= 8), (ranks_f - 7.0) * torch.where(kept_c_short, 1.5, 0.8), 0.0)
    )
    score = score - (kept_mask.float() * card_pen).sum(dim=2)

    pass_top_h = pass_4x13[:, :, 3, 10:13].sum(dim=2)
    pass_hi_h = pass_4x13[:, :, 3, 8:13].sum(dim=2)
    score = score - torch.where(pass_qs & (pass_top_h >= 1), 6.0 * pass_top_h.float(), 0.0)
    score = score - torch.where(pass_hi_h >= 3, 5.5, 0.0)

    kept_h = kept_4x13[:, :, 3, :]
    top3_h = kept_h[:, :, 10:13].sum(dim=2)
    spade_ctrl = (kept_s[:, :, 10:13].sum(dim=2) > 0) | (kept_slen[:, :, 2] <= 2)
    low_pass_pts = ((pass_mask.float() * (12.0 - ranks_f)) * (~is_h_52).float()).sum(dim=2)
    moon_viable = (top3_h >= 2) & (kept_slen[:, :, 3] >= 5) & spade_ctrl
    moon_score = (
        top3_h.float() * 4.0
        + (kept_slen[:, :, 3] - 4).clamp_min(0).float() * 2.5
        + (kept_4x13[:, :, :3, 11:13].sum(dim=(2, 3))).float() * 2.0
        + low_pass_pts * 0.8
        - (pass_4x13[:, :, 3, 9:13].sum(dim=2)).float() * 14.0
        - (pass_qs | pass_as | pass_ks).float() * 10.0
    )
    final_score = torch.where(moon_viable & (moon_score > 16.0), torch.maximum(score, moon_score - 12.0), score)

    best_t_idx = final_score.argmax(dim=1)
    best_cards = cand_cards[tb.get_b_idx(N), best_t_idx]
    return best_cards.view(B, 4, 3)


def swap_cd_state_gpu(state: GPUHeartsState, *, allow_trick0: bool = False) -> GPUHeartsState:
    """Return an exact Clubs<->Diamonds (C<->D) suit-swapped copy of `state`.

    Mathematically exact for Hearts strictly after trick 0 (`trick_idx >= 1`), once `2♣`
    has already been played on ply 0. Both `qs_breaks_hearts` (rules_id=3, where forced
    heart leads mark both ♣ and ♦ void) and `opening_leader` (relative seat index) are
    100% invariant under `C<->D` for all tricks 1..12.
    """
    if state.trick_idx == 0 and not allow_trick0:
        raise ValueError("C<->D suit isomorphism is only valid after trick 0 (trick_idx >= 1) because 2♣ leads trick 0")
    tb = _EnvTables.get(state.device)
    cp = tb.cd_card_perm
    sp = tb.cd_suit_perm
    ctc = state.cur_trick_cards
    ctc_sw = torch.where(ctc >= 0, cp[ctc.clamp_min(0)], ctc)
    return GPUHeartsState(
        batch_size=state.batch_size,
        device=state.device,
        rules_id=state.rules_id,
        qs_breaks_hearts=state.qs_breaks_hearts,
        target_score=state.target_score,
        hands=state.hands[:, :, cp].contiguous(),
        out_cards=state.out_cards[:, :, cp].contiguous(),
        in_cards=state.in_cards[:, :, cp].contiguous(),
        pass_dir=state.pass_dir.clone(),
        match_scores=state.match_scores.clone(),
        played_ord=state.played_ord[:, cp].contiguous(),
        played_actor=state.played_actor[:, cp].contiguous(),
        voids=state.voids[:, :, sp].contiguous(),
        penalty_only=state.penalty_only.clone(),
        hand_points=state.hand_points.clone(),
        hearts_taken=state.hearts_taken.clone(),
        queen_captor=state.queen_captor.clone(),
        hand_sizes=state.hand_sizes.clone(),
        opening_leader=state.opening_leader.clone(),
        current_leader=state.current_leader.clone(),
        hearts_broken=state.hearts_broken.clone(),
        cur_trick_cards=ctc_sw,
        cur_trick_winner=state.cur_trick_winner.clone(),
        cur_trick_win_rank=state.cur_trick_win_rank.clone(),
        cur_trick_pts=state.cur_trick_pts.clone(),
        cur_trick_has_qs=state.cur_trick_has_qs.clone(),
        step_idx=state.step_idx,
        played_bool=state.played_bool[:, cp].contiguous(),
        cur_lead_suit=sp[state.cur_lead_suit],
        card_owner_abs=state.card_owner_abs[:, cp].contiguous(),
        b_idx=state.b_idx,
    )


def swap_cd_obs_gpu(
    dense: torch.Tensor,
    sparse: torch.Tensor,
    tac_bits: torch.Tensor,
    oracle_x: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
    anchor_logp: torch.Tensor | None = None,
    pi_search: torch.Tensor | None = None,
    owner: torch.Tensor | None = None,
    dom_mask: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    enforce_post_trick0: bool = True,
    canonical_sparse_order: bool = True,
    tb: _EnvTables | None = None,
):
    """Zero-cost GPU Clubs<->Diamonds (C<->D) suit-isomorphism augmentation for batched transitions.

    Permutes `(dense_208, sparse_106, tac_bits_52, oracle_x_528, action, anchor_logp, pi_search,
    owner, dom_mask)` in-place-equivalent functional style (static shapes, zero sync,
    `torch.compile(fullgraph=True)`-safe).

    When `enforce_post_trick0=True` (default), automatically masks out trick-0 rows
    (`sparse[:, 97] <= trick_idx_sparse_base`, i.e. `trick_idx == 0`) so the `2♣` opening-lead
    asymmetry is never violated. All scalar/seat targets (`logp_old`, `adv`, `oracle_target`,
    `ctx_*`, `hearts_rel`, `pts_rel`, `queen_rel`) are mathematically invariant under `C<->D`.
    """
    if tb is None:
        tb = _EnvTables.get(dense.device)

    if enforce_post_trick0:
        eligible = sparse[:, 97] > tb.trick_idx_sparse_base
        m = eligible if mask is None else (mask & eligible)
    else:
        m = mask

    if sparse.dtype == torch.int16:
        lut = tb.cd_bag_lut_i16
    elif sparse.dtype == torch.int32:
        lut = tb.cd_bag_lut_i32
    else:
        lut = tb.cd_bag_lut_long

    s_src = sparse[:, tb.cd_sparse_col_perm] if canonical_sparse_order else sparse
    s_sw = lut[s_src.long()]
    d_sw = dense[:, tb.cd_dense_perm]
    tb_sw = tac_bits[:, tb.cd_card_perm]

    if m is None:
        return (
            d_sw,
            s_sw,
            tb_sw,
            oracle_x[:, tb.cd_oracle_perm] if oracle_x is not None else None,
            tb.cd_card_perm[action] if action is not None else None,
            anchor_logp[:, tb.cd_card_perm] if anchor_logp is not None else None,
            pi_search[:, tb.cd_card_perm] if pi_search is not None else None,
            owner[:, tb.cd_card_perm] if owner is not None else None,
            dom_mask[:, tb.cd_card_perm] if dom_mask is not None else None,
        )

    m2 = m.unsqueeze(1)
    return (
        torch.where(m2, d_sw, dense),
        torch.where(m2, s_sw, sparse),
        torch.where(m2, tb_sw, tac_bits),
        torch.where(m2, oracle_x[:, tb.cd_oracle_perm], oracle_x) if oracle_x is not None else None,
        torch.where(m, tb.cd_card_perm[action], action) if action is not None else None,
        torch.where(m2, anchor_logp[:, tb.cd_card_perm], anchor_logp) if anchor_logp is not None else None,
        torch.where(m2, pi_search[:, tb.cd_card_perm], pi_search) if pi_search is not None else None,
        torch.where(m2, owner[:, tb.cd_card_perm], owner) if owner is not None else None,
        torch.where(m2, dom_mask[:, tb.cd_card_perm], dom_mask) if dom_mask is not None else None,
    )

