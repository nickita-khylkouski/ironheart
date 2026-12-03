"""Exact Python mirror of the Rust canonical observation encoder (§1.1, §4.1).

Mirrors `src/ml/obs.rs` field-for-field: 128-byte record decoder, `CanonicalObs`
418-field encoder, sparse bag index offsets, and `RulesId`. No utility table
is reimplemented here (u01 lives in Rust `src/ml/obs.rs` against Wave 1).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as _np

OBS_SCHEMA = 0x0005_0001
FULL_DECK_BITS = (1 << 52) - 1
QS_INDEX = 36
TWO_CLUBS_INDEX = 0


class RulesId(IntEnum):
    CardGamesIo100 = 1
    PlayOk75Pairwise = 2
    PlayOk75Wta = 3

    @property
    def target_score(self) -> int:
        return 100 if self is RulesId.CardGamesIo100 else 75

    @property
    def objective(self) -> str:
        return "playok_pairwise" if self is RulesId.PlayOk75Pairwise else "winner_take_all"

    @property
    def allow_moon_minus_26(self) -> bool:
        return self is not RulesId.CardGamesIo100

    @classmethod
    def from_u32(cls, v: int):
        try:
            return cls(v)
        except ValueError:
            return None


def queen_rule(rules_id, pairwise_qs_breaks=False):
    rules = RulesId(rules_id)
    return rules == RulesId.PlayOk75Wta or (rules == RulesId.PlayOk75Pairwise and pairwise_qs_breaks)


def rel_seat(my: int, absolute: int) -> int:
    return (absolute - my) & 3


def abs_seat(my: int, rel: int) -> int:
    return (my + rel) & 3


def _suit(card: int) -> int:
    return card // 13


def _rank(card: int) -> int:
    return card % 13


def _points(card: int) -> int:
    if card >= 39:
        return 1
    if card == QS_INDEX:
        return 13
    return 0


def _is_penalty(card: int) -> bool:
    return card >= 39 or card == QS_INDEX


# ---- sparse bag layout (identical constants to Rust) ----
BIN_PLANE_OFFSETS = [0, 52, 104, 156]
DOMAIN_OFFSET = 208
JOINT_OFFSET = 572
GLOBAL_BASE = 11388
GLOBAL_TABLE_SIZES = (
    [256] * 10 + [2] * 16 + [2] * 4 + [14] * 4 + [27] * 4 + [14] * 4
    + [2, 4, 5, 13, 4, 2, 2, 2, 3, 5, 5, 17]
)
GLOBAL_OFFSETS = []
_acc = 0
for _s in GLOBAL_TABLE_SIZES:
    GLOBAL_OFFSETS.append(_acc)
    _acc += _s
GLOBAL_TABLE_ROWS = _acc
PLAY_BAG_ROWS = 14272
BELIEF_BAG_ROWS = PLAY_BAG_ROWS
BAG_ROWS = PLAY_BAG_ROWS
PASS_BAG_ROWS = 2936
assert len(GLOBAL_TABLE_SIZES) == 54 and GLOBAL_TABLE_ROWS == 2884


@dataclass
class CanonicalObs:
    cards: list = field(default_factory=lambda: [[0] * 7 for _ in range(52)])
    globals: list = field(default_factory=lambda: [0] * 54)

    def flat(self):
        out = []
        for row in self.cards:
            out.extend(row)
        out.extend(self.globals)
        return out

    def to_dict(self):
        return {"cards": [list(r) for r in self.cards], "globals": list(self.globals)}

    @classmethod
    def from_dict(cls, d):
        return cls(cards=[list(r) for r in d["cards"]], globals=list(d["globals"]))


def _legal_mask(hand_bits: int, trick_idx: int, trick_cards, hearts_broken: bool, phase_play: bool, playok=False) -> int:
    """Legal cards for me given lead suit / trick context, intersected with hand.
    Mirrors Rust `legal_mask` + `legal_moves` (rules.rs)."""
    if not phase_play or hand_bits == 0:
        return 0
    hand = [c for c in range(52) if (hand_bits >> c) & 1]
    trick_len = 0
    while trick_len < len(trick_cards) and trick_cards[trick_len] is not None:
        trick_len += 1
    lead_suit = None if trick_len == 0 else _suit(trick_cards[0])
    if lead_suit is None:
        if trick_idx == 0:
            legal = {TWO_CLUBS_INDEX}
        elif hearts_broken:
            legal = set(hand)
        else:
            non_hearts = {c for c in hand if _suit(c) != 3}
            legal = set(hand) if not non_hearts or (playok and non_hearts == {QS_INDEX}) else non_hearts
    else:
        follow = {c for c in hand if _suit(c) == lead_suit}
        if follow:
            legal = follow
        elif trick_idx == 0:
            non_pts = {c for c in hand if not _is_penalty(c)}
            legal = non_pts if non_pts else set(hand)
        else:
            legal = set(hand)
    mask = 0
    for c in legal:
        if (hand_bits >> c) & 1:
            mask |= 1 << c
    return mask


def _replay_played(played_cards, opening_rel, qs_breaks_hearts=False):
    """Replay public plays in relative seats, mirroring Rust from_record_128.
    Returns (voids, penalty, hand_points, hearts_broken, actors, current_leader,
    trick_idx, trick_len, play_counts, cur_trick_cards, cur_trick_len)."""
    voids = [0] * 4
    penalty = [False] * 4
    hand_points = [0] * 4
    hearts = False
    actors = []
    play_counts = [0] * 4
    current_leader = opening_rel
    cur_trick = [None] * 4
    prev_winner = None
    for idx, c in enumerate(played_cards):
        trick_idx = idx // 4
        pos = idx % 4
        if pos == 0:
            leader = opening_rel if trick_idx == 0 else prev_winner
            current_leader = leader
        else:
            leader = current_leader
        actor = (leader + pos) & 3
        actors.append(actor)
        play_counts[actor] += 1
        if pos > 0:
            lead_suit = _suit(cur_trick[0])
            if _suit(c) != lead_suit:
                voids[actor] |= 1 << lead_suit
                if trick_idx == 0 and _is_penalty(c):
                    penalty[actor] = True
        elif trick_idx >= 1 and not hearts and _suit(c) == 3:
            voids[actor] |= 3 if qs_breaks_hearts else 7
            if qs_breaks_hearts:
                penalty[actor] = True
        if _suit(c) == 3 or (qs_breaks_hearts and c == 36):
            hearts = True
        cur_trick[pos] = c
        if pos == 3:
            lead_suit = _suit(cur_trick[0])
            best = 0
            pts = 0
            for i in range(4):
                pts += _points(cur_trick[i])
                if _suit(cur_trick[i]) == lead_suit and _rank(cur_trick[i]) > _rank(cur_trick[best]):
                    best = i
            winner = (leader + best) & 3
            hand_points[winner] += pts
            prev_winner = winner
            current_leader = winner
    l = len(played_cards)
    trick_idx = l // 4
    trick_len = l % 4
    cur_cards = [played_cards[l - trick_len + i] if i < trick_len else None for i in range(4)]
    return (voids, penalty, hand_points, hearts, actors, current_leader,
            trick_idx, trick_len, play_counts, cur_cards)


def record_to_canonical(fields: dict, rules: RulesId, pairwise_qs_breaks=False) -> CanonicalObs:
    """Build a CanonicalObs from a decoded §4.1 record dict (see parse_record_128).
    Mirrors Rust `from_record_128_impl`, including hard-flag validation."""
    phase = fields["phase"]
    pass_dir_byte = fields["pass_dir"]
    out_known = bool(fields["out_known"])
    in_known = bool(fields["in_known"])
    scores_rel = fields["scores_rel"]
    target = fields["target"]
    opening_rel = fields["opening_leader_rel"]  # None / 255 if unavailable
    hand_bits = fields["hand_bits"]
    out_bits = fields["out_bits"]
    in_bits = fields["in_bits"]
    played_cards = list(fields["played_cards"])
    voids_stored = list(fields["voids_rel"])
    penalty_packed = fields["penalty_packed"]
    l = len(played_cards)
    if phase == 0:
        if opening_rel is not None:
            raise ValueError("opening leader must be unavailable before pass")
        if l != 0:
            raise ValueError("pre-pass record must have L=0")
        if out_known or in_known:
            raise ValueError("pre-pass pass-known flags must be clear")
    if out_bits & ~FULL_DECK_BITS or in_bits & ~FULL_DECK_BITS or hand_bits & ~FULL_DECK_BITS:
        raise ValueError("bitboard bits above 52")
    if len(set(played_cards)) != l or any(c >= 52 for c in played_cards):
        raise ValueError("duplicate/out-of-range played card")
    played_bits = 0
    for c in played_cards:
        played_bits |= 1 << c
    if hand_bits & played_bits:
        raise ValueError("hand overlaps played")
    if not out_known and out_bits:
        raise ValueError("out set without flag")
    if not in_known and in_bits:
        raise ValueError("in set without flag")
    if out_known:
        expect = 0 if pass_dir_byte == 3 else 3
        if bin(out_bits).count("1") != expect:
            raise ValueError("known outgoing count")
    if in_known:
        expect = 0 if pass_dir_byte == 3 else 3
        if bin(in_bits).count("1") != expect:
            raise ValueError("known incoming count")
    if phase == 1:
        voids, penalty, hand_points, hearts, actors, current_leader, trick_idx, trick_len, play_counts, cur_cards = _replay_played(played_cards, opening_rel, queen_rule(rules, pairwise_qs_breaks))
        if list(voids) != list(voids_stored):
            raise ValueError(f"void mismatch {voids_stored} vs {voids}")
        penalty_stored = [bool((penalty_packed >> r) & 1) for r in range(4)]
        if penalty_stored != list(penalty):
            raise ValueError("penalty-only mismatch")
    else:
        voids, penalty, hand_points, hearts = [0] * 4, [False] * 4, [0] * 4, False
        actors = []
        current_leader = 0
        trick_idx = trick_len = 0
        play_counts = [0] * 4
        cur_cards = [None] * 4
    hand_sizes = [13 - play_counts[r] for r in range(4)]
    if phase == 1:
        if bin(hand_bits).count("1") != hand_sizes[0]:
            raise ValueError("hand popcount != derived size")
    elif bin(hand_bits).count("1") != 13:
        raise ValueError("pre-pass hand must have 13 cards")
    # pass-recipient checks
    recip_rel = {0: 1, 1: 3, 2: 2}.get(pass_dir_byte)
    if phase == 1 and out_known and out_bits:
        for idx, c in enumerate(played_cards):
            if (out_bits >> c) & 1 and actors[idx] != recip_rel:
                raise ValueError("outgoing card played by non-recipient")
        if out_bits & hand_bits:
            raise ValueError("outgoing card in hand")
    if phase == 1 and in_known and in_bits:
        for idx, c in enumerate(played_cards):
            if (in_bits >> c) & 1 and actors[idx] != 0:
                raise ValueError("incoming card played by non-me")
    ordinal_of = [0] * 52
    actor_rel_of = [0] * 52
    for idx, c in enumerate(played_cards):
        ordinal_of[c] = idx + 1
        actor_rel_of[c] = actors[idx]
    legal = _legal_mask(hand_bits, trick_idx, cur_cards, hearts, phase == 1, queen_rule(rules, pairwise_qs_breaks))
    obs = CanonicalObs()
    for card in range(52):
        obs.cards[card][0] = 1 if (hand_bits >> card) & 1 else 0
        obs.cards[card][1] = 1 if (out_known and (out_bits >> card) & 1) else 0
        obs.cards[card][2] = 1 if (in_known and (in_bits >> card) & 1) else 0
        ordv = ordinal_of[card]
        obs.cards[card][3] = ordv
        obs.cards[card][4] = actor_rel_of[card] + 1 if ordv else 0
        obs.cards[card][5] = 1 if (phase == 1 and (legal >> card) & 1) else 0
    out_recip = recip_rel if (phase == 1 and out_known and out_bits) else None
    for card in range(52):
        if phase == 0 or obs.cards[card][0] or obs.cards[card][3]:
            continue
        if out_recip is not None and (out_bits >> card) & 1:
            obs.cards[card][6] = 1 << (out_recip - 1)
            continue
        mask = 0
        for r in (1, 2, 3):
            if hand_sizes[r] == 0:
                continue
            if (voids[r] >> _suit(card)) & 1:
                continue
            if penalty[r] and not _is_penalty(card):
                continue
            mask |= 1 << (r - 1)
        obs.cards[card][6] = mask
    g = [0] * 54
    for r in range(4):
        u = scores_rel[r] + 32768
        g[r * 2] = u & 0xFF
        g[r * 2 + 1] = (u >> 8) & 0xFF
    g[8] = target & 0xFF
    g[9] = (target >> 8) & 0xFF
    for r in range(4):
        for suit in range(4):
            g[10 + r * 4 + suit] = (voids[r] >> suit) & 1
        g[26 + r] = 1 if penalty[r] else 0
        g[30 + r] = hand_sizes[r]
        g[34 + r] = hand_points[r]
    for suit in range(4):
        g[38 + suit] = bin(hand_bits & (0x1FFF << (suit * 13))).count("1")
    g[42] = phase
    g[43] = pass_dir_byte
    if phase == 0:
        g[44] = 4
        g[51] = 4
        g[52] = 4
    else:
        g[44] = current_leader
        g[45] = trick_idx
        g[46] = trick_len
        g[47] = 1 if hearts else 0
        g[48] = 1 if out_known else 0
        g[49] = 1 if in_known else 0
        g[51] = opening_rel
        if trick_len == 0:
            g[52] = 4
            g[53] = 0
        else:
            lead_suit = _suit(cur_cards[0])
            best = 0
            pts = 0
            for i in range(trick_len):
                pts += _points(cur_cards[i])
                if _suit(cur_cards[i]) == lead_suit and _rank(cur_cards[i]) > _rank(cur_cards[best]):
                    best = i
            g[52] = (current_leader + best) & 3
            g[53] = pts
    g[50] = int(rules)
    obs.globals = g
    return obs


def parse_record_128(rec: bytes) -> dict:
    """Decode a §4.1 128-byte record into a fields dict for record_to_canonical."""
    if len(rec) != 128:
        raise ValueError("record must be 128 bytes")
    if any(rec[33:39]) or any(rec[116:128]):
        raise ValueError("reserved bytes must be zero")
    family_id = struct.unpack_from("<Q", rec, 0)[0]
    hand_index = struct.unpack_from("<I", rec, 8)[0]
    phase, pov, pass_dir, flags = rec[12], rec[13], rec[14], rec[15]
    scores_rel = list(struct.unpack_from("<4h", rec, 16))
    target = struct.unpack_from("<H", rec, 24)[0]
    opening = rec[26]
    l = rec[27]
    voids_rel = list(rec[28:32])
    penalty_packed = rec[32]
    hand_bits = struct.unpack_from("<Q", rec, 40)[0]
    out_bits = struct.unpack_from("<Q", rec, 48)[0]
    in_bits = struct.unpack_from("<Q", rec, 56)[0]
    played = list(rec[64:64 + l])
    for b in rec[64 + l:116]:
        if b != 255:
            raise ValueError("played padding must be 255")
    return {
        "family_id": family_id,
        "hand_index": hand_index,
        "phase": phase,
        "pov_seat_abs": pov,
        "pass_dir": pass_dir,
        "rotation": (flags >> 2) & 3,
        "out_known": bool(flags & 1),
        "in_known": bool(flags & 2),
        "scores_rel": scores_rel,
        "target": target,
        "opening_leader_rel": None if opening == 255 else opening,
        "voids_rel": voids_rel,
        "penalty_packed": penalty_packed,
        "hand_bits": hand_bits,
        "out_bits": out_bits,
        "in_bits": in_bits,
        "played_cards": played,
    }


def from_record_128(rec: bytes, rules: RulesId, pairwise_qs_breaks=False) -> CanonicalObs:
    return record_to_canonical(parse_record_128(rec), rules, pairwise_qs_breaks)


def encode_record_128(obs: CanonicalObs, family_id: int, hand_index: int,
                      pov_seat_abs: int, rotation: int) -> bytes:
    """Inverse of from_record_128 (mirrors Rust encode_record_128)."""
    g = obs.globals
    phase, pass_dir = g[42], g[43]
    out_known, in_known = bool(g[48]), bool(g[49])
    played = []
    hand_bits = out_bits = in_bits = 0
    for card in range(52):
        if obs.cards[card][0]:
            hand_bits |= 1 << card
        if obs.cards[card][1]:
            out_bits |= 1 << card
        if obs.cards[card][2]:
            in_bits |= 1 << card
        if obs.cards[card][3]:
            played.append((obs.cards[card][3], card))
    played.sort()
    l = len(played)
    for i, (o, _) in enumerate(played):
        if o != i + 1:
            raise ValueError("ordinals not contiguous")
    rec = bytearray(128)
    struct.pack_into("<Q", rec, 0, family_id)
    struct.pack_into("<I", rec, 8, hand_index)
    rec[12] = phase
    rec[13] = pov_seat_abs
    rec[14] = pass_dir
    rec[15] = (1 if out_known else 0) | ((1 if in_known else 0) << 1) | (rotation << 2)
    for r in range(4):
        u = (g[r * 2] | (g[r * 2 + 1] << 8)) - 32768
        struct.pack_into("<h", rec, 16 + r * 2, u)
    rec[24] = g[8]
    rec[25] = g[9]
    rec[26] = 255 if (phase == 0 or g[51] == 4) else g[51]
    rec[27] = l
    for r in range(4):
        mask = 0
        for suit in range(4):
            if g[10 + r * 4 + suit]:
                mask |= 1 << suit
        rec[28 + r] = mask
        if g[26 + r]:
            rec[32] |= 1 << r
    struct.pack_into("<Q", rec, 40, hand_bits)
    struct.pack_into("<Q", rec, 48, out_bits)
    struct.pack_into("<Q", rec, 56, in_bits)
    for i in range(52):
        rec[64 + i] = played[i][1] if i < l else 255
    return bytes(rec)


def from_pass_hand(seat, hand_cards, pass_dir, match_scores, target_score, rules) -> CanonicalObs:
    """Pre-pass observation mirror (see Rust from_pass_hand)."""
    my = seat & 3
    hand_bits = 0
    for c in hand_cards:
        hand_bits |= 1 << c
    obs = CanonicalObs()
    for card in range(52):
        obs.cards[card][0] = 1 if (hand_bits >> card) & 1 else 0
    g = [0] * 54
    for r in range(4):
        u = match_scores[abs_seat(my, r)] + 32768
        g[r * 2] = u & 0xFF
        g[r * 2 + 1] = (u >> 8) & 0xFF
    g[8] = target_score & 0xFF
    g[9] = (target_score >> 8) & 0xFF
    for r in range(4):
        g[30 + r] = 13
    for suit in range(4):
        g[38 + suit] = bin(hand_bits & (0x1FFF << (suit * 13))).count("1")
    g[42] = 0
    g[43] = pass_dir
    g[44] = 4
    g[50] = int(rules)
    g[51] = 4
    g[52] = 4
    obs.globals = g
    return obs


def sparse_indices_play(obs: CanonicalObs):
    out = []
    for pi, plane in enumerate([0, 1, 2, 5]):
        for card in range(52):
            if obs.cards[card][plane]:
                out.append(BIN_PLANE_OFFSETS[pi] + card)
    for card in range(52):
        mask = obs.cards[card][6]
        if mask:
            out.append(DOMAIN_OFFSET + card * 7 + (mask - 1))
    joint = []
    for card in range(52):
        ordv = obs.cards[card][3]
        if ordv:
            joint.append(JOINT_OFFSET + (card * 52 + (ordv - 1)) * 4 + (obs.cards[card][4] - 1))
    out.extend(sorted(joint))
    for gi in range(54):
        out.append(GLOBAL_BASE + GLOBAL_OFFSETS[gi] + (0 if gi == 50 and obs.globals[gi] == 3 else obs.globals[gi]))
    return out


def sparse_indices_belief(obs: CanonicalObs):
    return sparse_indices_play(obs)


def sparse_indices_pass(obs: CanonicalObs):
    out = [c for c in range(52) if obs.cards[c][0]]
    for gi in range(54):
        out.append(52 + GLOBAL_OFFSETS[gi] + (0 if gi == 50 and obs.globals[gi] == 3 else obs.globals[gi]))
    return out


# ---------------------------------------------------------------------------
# Fast vectorized batch helpers (additive; existing APIs above are unchanged).
# These let the trainers decode / bag millions of records in numpy chunks
# instead of materialising one CanonicalObs / dict per record.
# ---------------------------------------------------------------------------

_CARD_POINTS = _np.array(
    [13 if c == QS_INDEX else (1 if c >= 39 else 0) for c in range(52)], dtype=_np.int64)
_PENALTY_CARD = _np.array([c >= 39 or c == QS_INDEX for c in range(52)])
_SUIT = _np.arange(52) // 13
_RANK = _np.arange(52) % 13
_RECIP = _np.array([1, 3, 2, -1], dtype=_np.int64)  # pass_dir -> recipient rel (3: none)


def _u64(rec, lo):
    return rec[:, lo:lo + 8].copy().view(_np.dtype('<u8')).ravel()


def decode_batch(records, rules_id, pairwise_qs_breaks=False):
    """Vectorized decode of a chunk of >=128-byte IHDS observation records.

    ``records``: uint8 ndarray [B, stride>=128] (label suffix ignored).
    Returns a dict of compact numpy arrays (cards/globals as uint8, the rest
    as small int arrays). Field-for-field identical to
    ``record_to_canonical(parse_record_128(...), rules)`` for valid records;
    see test_parity parity checks in the trainers' sanity scripts.
    """
    np = _np
    playok = queen_rule(rules_id, pairwise_qs_breaks)
    rec = np.asarray(records, dtype=np.uint8)
    if rec.ndim != 2 or rec.shape[1] < 128:
        raise ValueError('decode_batch expects [B, >=128] uint8 records')
    B = rec.shape[0]
    family = _u64(rec, 0).astype(np.int64)
    phase = rec[:, 12].astype(np.int64)
    pass_dir = rec[:, 14].astype(np.int64)
    flags = rec[:, 15].astype(np.int64)
    out_known = (flags & 1) != 0
    in_known = (flags & 2) != 0
    scores = rec[:, 16:24].copy().view(np.dtype('<i2')).reshape(B, 4).astype(np.int64)
    target = rec[:, 24:26].copy().view(np.dtype('<u2')).ravel().astype(np.int64)
    opening_raw = rec[:, 26].astype(np.int64)
    opening = np.where(opening_raw == 255, -1, opening_raw).astype(np.int64)
    L = rec[:, 27].astype(np.int64)
    voids_stored = rec[:, 28:32].astype(np.int64)
    penalty_packed = rec[:, 32].astype(np.int64)
    hand_bits = _u64(rec, 40)
    out_bits = _u64(rec, 48)
    in_bits = _u64(rec, 56)
    played = rec[:, 64:116].astype(np.int64)  # 255 padded
    arange52 = np.arange(52)
    arangeB = np.arange(B)

    def bits_of(u64arr):
        return ((u64arr[:, None] >> arange52[None, :].astype(np.uint64)) & 1).astype(np.uint8)

    hand_b = bits_of(hand_bits)
    out_b = bits_of(out_bits)
    in_b = bits_of(in_bits)
    # ---- replay (vectorized over the batch, step-by-step over 52 plays) ----
    voids = np.zeros((B, 4), dtype=np.int64)
    penalty = np.zeros((B, 4), dtype=bool)
    hand_points = np.zeros((B, 4), dtype=np.int64)
    h_hearts = np.zeros((B, 4), dtype=np.int64)
    queen_captor = np.full(B, -1, dtype=np.int64)
    play_counts = np.zeros((B, 4), dtype=np.int64)
    hearts = np.zeros(B, dtype=bool)
    ordinal = np.zeros((B, 52), dtype=np.uint8)
    actor_of = np.full((B, 52), -1, dtype=np.int64)
    cur_trick = np.full((B, 4), -1, dtype=np.int64)
    prev_winner = np.zeros(B, dtype=np.int64)
    current_leader = np.where(opening >= 0, opening, 0).astype(np.int64)
    max_l = int(L.max()) if B else 0
    for idx in range(min(52, max_l)):
        pos = idx % 4
        trick_idx = idx // 4
        active = idx < L
        if not active.any():
            break
        c = played[:, idx]
        rows = arangeB[active]
        c_act = c[active]
        if pos == 0:
            leader = opening if trick_idx == 0 else prev_winner
            leader = np.where(active, leader, current_leader) if trick_idx != 0 else np.where(active, opening, current_leader)
            current_leader = np.where(active, leader, current_leader)
        else:
            leader = current_leader
        actor = (leader + pos) & 3
        actor_act = actor[active]
        ordinal[rows, c_act] = idx + 1
        actor_of[rows, c_act] = actor_act
        play_counts += np.bincount(rows * 4 + actor_act, minlength=B * 4).reshape(B, 4)
        cur_trick[rows, pos] = c_act
        suit_c = c_act // 13
        hearts_before = hearts[rows].copy()
        if pos > 0:
            lead_suit = cur_trick[rows, 0] // 13
            off = suit_c != lead_suit
            if off.any():
                orows, oactor, osuit = rows[off], actor_act[off], lead_suit[off]
                for r in range(4):
                    m = oactor == r
                    if m.any():
                        voids[orows[m], r] |= (1 << osuit[m])
                        if trick_idx == 0:
                            pen = _PENALTY_CARD[c_act[off][m]]
                            sel = orows[m][pen]
                            penalty[sel, r] = True
        elif trick_idx >= 1:
            m = (~hearts_before) & (suit_c == 3)
            if m.any():
                mrows, mactor = rows[m], actor_act[m]
                for r in range(4):
                    sel = mrows[mactor == r]
                    voids[sel, r] |= 3 if playok else 7
                    if playok:
                        penalty[sel, r] = True
        # hearts update (full batch, active only)
        hearts = np.where(active & ((played[:, idx] >= 39) | (playok & (played[:, idx] == 36))), True, hearts)
        if pos == 3:
            lead_suit_all = cur_trick[:, 0] // 13
            lead_mask = (_SUIT[None, :] == lead_suit_all[:, None]) if False else ((cur_trick // 13) == lead_suit_all[:, None])
            rank_masked = np.where(lead_mask, cur_trick % 13, -1)
            best_pos = rank_masked.argmax(axis=1)
            winner = (current_leader + best_pos) & 3
            pts = _CARD_POINTS[cur_trick].sum(axis=1)
            hcnt = (cur_trick >= 39).sum(axis=1)
            wrows = arangeB[active]
            winn = winner[active]
            hand_points += np.bincount(wrows * 4 + winn, weights=pts[active].astype(np.float64), minlength=B * 4).reshape(B, 4).astype(np.int64)
            h_hearts += np.bincount(wrows * 4 + winn, weights=hcnt[active].astype(np.float64), minlength=B * 4).reshape(B, 4).astype(np.int64)
            has_q = (cur_trick == QS_INDEX).any(axis=1)
            qrows = arangeB[active & has_q]
            queen_captor[qrows] = winner[active & has_q]
            prev_winner = np.where(active, winner, prev_winner)
            current_leader = np.where(active, winner, current_leader)
    if not np.array_equal(voids, voids_stored):
        raise ValueError("void mismatch between replay and record")
    if not np.array_equal(penalty_packed, (penalty * (1 << np.arange(4))).sum(axis=1)):
        raise ValueError("penalty-only mismatch between replay and record")
    trick_idx_arr = (L // 4).astype(np.int64)
    trick_len_arr = (L % 4).astype(np.int64)
    hand_sizes = (13 - play_counts).astype(np.int64)
    played_present = ordinal > 0
    # ---- legal mask ----
    hand_bool = hand_b > 0
    lead_card = np.where(trick_len_arr > 0, cur_trick[:, 0], -1)
    lead_suit = np.where(trick_len_arr > 0, lead_card // 13, -1)
    legal = np.zeros((B, 52), dtype=bool)
    if B:
        lead_none = trick_len_arr == 0
        follow = hand_bool & (_SUIT[None, :] == np.where(lead_suit >= 0, lead_suit, 0)[:, None])
        has_follow = follow.any(axis=1)
        nonhearts = hand_bool & (_SUIT[None, :] != 3)
        has_nonhearts = (nonhearts & ((arange52 != 36) | (not playok))).any(axis=1)
        nonpen = hand_bool & (~_PENALTY_CARD[None, :])
        has_nonpen = nonpen.any(axis=1)
        card0 = (arange52[None, :] == 0)
        sel = lead_none & (trick_idx_arr == 0)
        legal[sel] = (hand_bool & card0)[sel]
        sel = lead_none & (trick_idx_arr > 0) & hearts
        legal[sel] = hand_bool[sel]
        sel = lead_none & (trick_idx_arr > 0) & (~hearts)
        legal[sel] = np.where(has_nonhearts[sel][:, None], nonhearts[sel], hand_bool[sel])
        sel = (~lead_none) & has_follow
        legal[sel] = follow[sel]
        sel = (~lead_none) & (~has_follow) & (trick_idx_arr == 0)
        legal[sel] = np.where(has_nonpen[sel][:, None], nonpen[sel], hand_bool[sel])
        sel = (~lead_none) & (~has_follow) & (trick_idx_arr > 0)
        legal[sel] = hand_bool[sel]
        legal = legal & (phase[:, None] == 1) & (hand_bits[:, None] != 0)
    legal_u8 = legal.astype(np.uint8)
    # ---- domain masks ----
    unseen = (~hand_bool) & (~played_present) & (phase[:, None] == 1)
    out_recip = np.where((phase == 1) & out_known & (out_bits != 0), _RECIP[pass_dir], -1)
    is_out = unseen & (out_recip[:, None] >= 0) & (out_b > 0)
    domain = np.zeros((B, 52), dtype=np.int64)
    for r in (1, 2, 3):
        elig = (unseen & (hand_sizes[:, r] > 0)[:, None]
                & (((voids[:, r][:, None] >> _SUIT[None, :]) & 1) == 0)
                & ~(penalty[:, r][:, None] & (~_PENALTY_CARD[None, :])))
        domain += elig.astype(np.int64) * (1 << (r - 1))
    _rm1 = np.where(out_recip[:, None] >= 0, out_recip[:, None] - 1, 0)
    out_mask = np.where(out_recip[:, None] >= 0, (1 << _rm1), 0)
    domain = np.where(is_out, out_mask, np.where(unseen, domain, 0)).astype(np.uint8)
    cards = np.stack([hand_b,
                      (out_b & out_known[:, None].astype(np.uint8)).astype(np.uint8),
                      (in_b & in_known[:, None].astype(np.uint8)).astype(np.uint8),
                      ordinal,
                      np.where(played_present, actor_of + 1, 0).astype(np.uint8),
                      legal_u8, domain], axis=2)
    # ---- globals ----
    g = np.zeros((B, 54), dtype=np.uint8)
    u = (scores + 32768).astype(np.int64)
    for r in range(4):
        g[:, r * 2] = (u[:, r] & 0xFF).astype(np.uint8)
        g[:, r * 2 + 1] = ((u[:, r] >> 8) & 0xFF).astype(np.uint8)
    g[:, 8] = (target & 0xFF).astype(np.uint8)
    g[:, 9] = ((target >> 8) & 0xFF).astype(np.uint8)
    for r in range(4):
        for s in range(4):
            g[:, 10 + r * 4 + s] = ((voids[:, r] >> s) & 1).astype(np.uint8)
        g[:, 26 + r] = penalty[:, r].astype(np.uint8)
        g[:, 30 + r] = hand_sizes[:, r].astype(np.uint8)
        g[:, 34 + r] = hand_points[:, r].astype(np.uint8)
    g[:, 38:42] = hand_b.reshape(B, 4, 13).sum(axis=2).astype(np.uint8)
    g[:, 42] = phase.astype(np.uint8)
    g[:, 43] = pass_dir.astype(np.uint8)
    g[:, 50] = int(rules_id)
    # phase 0 defaults
    p0 = phase == 0
    g[p0, 44] = 4; g[p0, 51] = 4; g[p0, 52] = 4
    # partial-trick winner / points (phase 1)
    cur_winner = np.full(B, 4, dtype=np.int64)
    cur_pts = np.zeros(B, dtype=np.int64)
    if B:
        tl = trick_len_arr
        mask_pos = arange52[:4][None, :] < tl[:, None]
        safe_trick = np.where(mask_pos, cur_trick, 0)
        lead_suit_p = np.where(tl > 0, cur_trick[:, 0] // 13, 0)
        lead_mask_p = mask_pos & ((safe_trick // 13) == lead_suit_p[:, None])
        rank_p = np.where(lead_mask_p, safe_trick % 13, -1)
        best_p = rank_p.argmax(axis=1)
        cur_winner = np.where(tl > 0, (current_leader + best_p) & 3, 4)
        cur_pts = np.where(mask_pos, _CARD_POINTS[safe_trick], 0).sum(axis=1)
    p1 = phase == 1
    g[p1, 44] = current_leader[p1].astype(np.uint8)
    g[p1, 45] = trick_idx_arr[p1].astype(np.uint8)
    g[p1, 46] = trick_len_arr[p1].astype(np.uint8)
    g[p1, 47] = hearts[p1].astype(np.uint8)
    g[p1, 48] = out_known[p1].astype(np.uint8)
    g[p1, 49] = in_known[p1].astype(np.uint8)
    g[p1, 51] = opening[p1].astype(np.uint8)
    nz = p1 & (trick_len_arr > 0)
    g[nz, 52] = cur_winner[nz].astype(np.uint8)
    g[nz, 53] = cur_pts[nz].astype(np.uint8)
    z = p1 & (trick_len_arr == 0)
    g[z, 52] = 4; g[z, 53] = 0
    return {
        'cards': cards, 'globals': g, 'family': family, 'phase': phase,
        'pass_dir': pass_dir, 'out_known': out_known, 'in_known': in_known,
        'hand_bits': hand_bits, 'out_bits': out_bits, 'in_bits': in_bits,
        'played': played, 'L': L, 'opening': opening,
        'hand_sizes': hand_sizes, 'trick_idx': trick_idx_arr, 'trick_len': trick_len_arr,
        'current_leader': current_leader, 'hearts': hearts, 'h_hearts': h_hearts,
        'queen_captor': queen_captor, 'hand_points': hand_points,
        'voids': voids, 'penalty': penalty, 'play_counts': play_counts,
        'cur_trick': cur_trick, 'cur_winner': cur_winner, 'cur_pts': cur_pts,
        'legal': legal_u8,
    }


def sparse_csr(cards, globals_, kind='play'):
    """Vectorized CSR sparse bag rows for a batch.

    cards [B,52,7] uint8, globals_ [B,54] uint8 -> (indices uint16 [total],
    offsets int64 [B+1]). Order per example matches sparse_indices_play /
    sparse_indices_pass exactly. kind: 'play' or 'pass'.
    """
    np = _np
    cards = np.asarray(cards); globals_ = np.asarray(globals_)
    B = cards.shape[0]
    embedded = globals_.astype(np.int64)
    embedded[embedded[:, 50] == 3, 50] = 0
    sections = []  # (counts [B], values [n], ex [n])
    if kind == 'play':
        for pi, plane in enumerate((0, 1, 2, 5)):
            m = cards[:, :, plane] > 0
            bb, cc = np.nonzero(m)
            sections.append((m.sum(axis=1).astype(np.int64),
                             (BIN_PLANE_OFFSETS[pi] + cc).astype(np.int64), bb.astype(np.int64)))
        m = cards[:, :, 6] > 0
        bb, cc = np.nonzero(m)
        vals = DOMAIN_OFFSET + cc * 7 + (cards[bb, cc, 6].astype(np.int64) - 1)
        sections.append((m.sum(axis=1).astype(np.int64), vals.astype(np.int64), bb.astype(np.int64)))
        m = cards[:, :, 3] > 0
        bb, cc = np.nonzero(m)
        vals = JOINT_OFFSET + ((cc * 52 + (cards[bb, cc, 3].astype(np.int64) - 1)) * 4 + (cards[bb, cc, 4].astype(np.int64) - 1))
        sections.append((m.sum(axis=1).astype(np.int64), vals.astype(np.int64), bb.astype(np.int64)))
        grow = np.array(GLOBAL_OFFSETS, dtype=np.int64)[None, :] + embedded
        sections.append((np.full(B, 54, dtype=np.int64),
                         (GLOBAL_BASE + grow).ravel(), np.repeat(np.arange(B, dtype=np.int64), 54)))
    else:
        m = cards[:, :, 0] > 0
        bb, cc = np.nonzero(m)
        sections.append((m.sum(axis=1).astype(np.int64), cc.astype(np.int64), bb.astype(np.int64)))
        grow = np.array(GLOBAL_OFFSETS, dtype=np.int64)[None, :] + embedded
        sections.append((np.full(B, 54, dtype=np.int64),
                         (52 + grow).ravel(), np.repeat(np.arange(B, dtype=np.int64), 54)))
    counts = np.stack([s[0] for s in sections], axis=1) if sections else np.zeros((B, 0), dtype=np.int64)
    offsets = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(counts.sum(axis=1), out=offsets[1:])
    total = int(offsets[-1]) if B else 0
    flat = np.zeros(total, dtype=np.int64)
    running = np.zeros(B, dtype=np.int64)
    for si, (cnt, vals, ex) in enumerate(sections):
        if vals.size:
            start_in = np.cumsum(cnt) - cnt
            within = np.arange(vals.size, dtype=np.int64) - start_in[ex]
            pos = offsets[:-1][ex] + running[ex] + within
            flat[pos] = vals
        running = running + cnt
    return flat.astype(np.uint16), offsets


def gather_csr(flat, offsets, idx):
    """Gather CSR rows for record indices idx -> (flat_sub, offsets_sub int64
    [len(idx)+1]). Fully vectorized (no per-record Python loop)."""
    np = _np
    idx = np.asarray(idx, dtype=np.int64)
    starts = offsets[idx]
    lens = offsets[idx + 1] - offsets[idx]
    total = int(lens.sum()) if idx.size else 0
    if total == 0:
        return flat[:0], np.zeros(idx.size + 1, dtype=np.int64)
    src = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens) + np.repeat(starts, lens)
    offs = np.zeros(idx.size + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    return flat[src], offs
