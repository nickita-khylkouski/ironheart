"""Exact Python mirror of the Rust canonical observation encoder (§1.1, §4.1).

Mirrors `src/ml/obs.rs` field-for-field: 128-byte record decoder, `CanonicalObs`
418-field encoder, sparse bag index offsets, and `RulesId`. No utility table
is reimplemented here (u01 lives in Rust `src/ml/obs.rs` against Wave 1).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum

OBS_SCHEMA = 0x0005_0001
FULL_DECK_BITS = (1 << 52) - 1
QS_INDEX = 36
TWO_CLUBS_INDEX = 0


class RulesId(IntEnum):
    CardGamesIo100 = 1
    PlayOk75Pairwise = 2

    @property
    def target_score(self) -> int:
        return 100 if self is RulesId.CardGamesIo100 else 75

    @property
    def objective(self) -> str:
        return "winner_take_all" if self is RulesId.CardGamesIo100 else "playok_pairwise"

    @property
    def allow_moon_minus_26(self) -> bool:
        return self is RulesId.PlayOk75Pairwise

    @classmethod
    def from_u32(cls, v: int):
        try:
            return cls(v)
        except ValueError:
            return None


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


def _legal_mask(hand_bits: int, trick_idx: int, trick_cards, hearts_broken: bool, phase_play: bool) -> int:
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
            legal = non_hearts if non_hearts else set(hand)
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


def _replay_played(played_cards, opening_rel):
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
            voids[actor] |= (1 << 0) | (1 << 1) | (1 << 2)
        if _suit(c) == 3:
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


def record_to_canonical(fields: dict, rules: RulesId) -> CanonicalObs:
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
        voids, penalty, hand_points, hearts, actors, current_leader, trick_idx, trick_len, play_counts, cur_cards = _replay_played(played_cards, opening_rel)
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
    legal = _legal_mask(hand_bits, trick_idx, cur_cards, hearts, phase == 1)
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


def from_record_128(rec: bytes, rules: RulesId) -> CanonicalObs:
    return record_to_canonical(parse_record_128(rec), rules)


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
        out.append(GLOBAL_BASE + GLOBAL_OFFSETS[gi] + obs.globals[gi])
    return out


def sparse_indices_belief(obs: CanonicalObs):
    return sparse_indices_play(obs)


def sparse_indices_pass(obs: CanonicalObs):
    out = [c for c in range(52) if obs.cards[c][0]]
    for gi in range(54):
        out.append(52 + GLOBAL_OFFSETS[gi] + obs.globals[gi])
    return out
