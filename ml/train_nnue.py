#!/usr/bin/env python3
"""Wave 2B trainer: play policy + factored value NNUE and 286-pass ranker.

Implements V5 spec §2, §3, §1.1 (canonical observation), §1.4 (.ihbn INT8
export + integer reference), §4.2 (teacher targets, loss, optimizer, splits)
and §6 (parity / smoke test) standalone — it does not import `ml/obs.py`.

Run with the project venv (PyTorch 2.15 + MPS):
    /.../ironheart/ml/.venv/bin/python ml/train_nnue.py --kind play \
        --data <ihds dirs...> --out <dir>
    /.../ironheart/ml/.venv/bin/python ml/train_nnue.py --kind pass ...
    /.../ironheart/ml/.venv/bin/python ml/train_nnue.py --smoke-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def crelu(x):
    return x.clamp(0.0, 1.0)

# ---------------------------------------------------------------------------
# §0/§1.1/§1.4 constants (must match src/bots/nnue.rs exactly)
# ---------------------------------------------------------------------------
OBS_SCHEMA = 0x0005_0001
IHBN_VERSION = 1
KIND_PLAY = 2
KIND_PASS = 3
RULES_WINNER_TAKE_ALL = 0
RULES_PLAYOK75 = 1
PLAY_BAG_D = 144
PASS_BAG_D = 64
PLAY_BAG_ROWS = 14270
PASS_BAG_ROWS = 2934
NUM_TRIPLES = 286
TEMPERATURE = 0.025


def global_table_rows(g: int) -> int:
    if g <= 9:
        return 256
    if g <= 25:
        return 2
    if g <= 29:
        return 2
    if g <= 33:
        return 14
    if g <= 37:
        return 27
    if g <= 41:
        return 14
    return {42: 2, 43: 4, 44: 5, 45: 13, 46: 4, 47: 2, 48: 2, 49: 2, 50: 1,
            51: 5, 52: 5, 53: 17}[g]


GLOBAL_OFFSETS = np.zeros(54, dtype=np.int64)
for _g in range(54):
    GLOBAL_OFFSETS[_g] = (GLOBAL_OFFSETS[_g - 1] + global_table_rows(_g - 1)) if _g else 0

HEART_P = np.array(
    [[0.25] * 4]
    + [[0.70 if j == s else 0.10 for j in range(4)] for s in range(4)]
    + [[0.04 if j == s else 0.32 for j in range(4)] for s in range(4)],
    dtype=np.float64,
)  # [9,4] uniform, heavy 0..3, light 0..3


def pass_triples() -> list[tuple[int, int, int]]:
    out = []
    for i in range(0, 11):
        for j in range(i + 1, 12):
            for k in range(j + 1, 13):
                out.append((i, j, k))
    assert len(out) == 286
    return out


TRIPLES = pass_triples()
TRIPLE_IDX = np.array(TRIPLES, dtype=np.int64)  # [286,3]


def log_factorial_table() -> np.ndarray:
    t = np.zeros(14)
    for n in range(1, 14):
        t[n] = t[n - 1] + math.log(n)
    return t


LOGFACT = log_factorial_table()


# ---------------------------------------------------------------------------
# IHDS shards (§4.1)
# ---------------------------------------------------------------------------
IHDS_HDR = struct.Struct("<4sHBBIIIIQQ16sII")
assert IHDS_HDR.size == 64
KIND_TO_STRIDE = {1: 152, 2: 136, 3: 352, 4: 1280}  # belief,value,play,pass
STRIDE_TO_KIND = {v: k for k, v in KIND_TO_STRIDE.items()}


@dataclass
class Example:
    cards: np.ndarray          # [52,7] uint8
    globals: np.ndarray        # [54] uint8
    family: int = 0
    # play
    legal_mask: int = 0
    play_target: np.ndarray | None = None   # mean U01 [52]
    # value
    hearts: np.ndarray | None = None        # [4] uint8 relative
    queen: int = -1
    ctx: dict | None = None                 # outcome context (value rows)
    # pass
    pass_target: np.ndarray | None = None   # mean U01 [286]
    pass_dir: int = 0


def _trick_winner(leader: int, cards: list[int]) -> int:
    lead_suit = cards[0] // 13
    best, best_rank = leader, cards[0] % 13
    for i, c in enumerate(cards[1:], 1):
        if c // 13 == lead_suit and c % 13 > best_rank:
            best, best_rank = (leader + i) & 3, c % 13
    return best


def _legal_moves(hand_bits: int, lead_suit: int | None, trick_idx: int,
                 hearts_broken: bool) -> int:
    """Replica of rules::legal_moves (CardGames.io)."""
    cards = [c for c in range(52) if hand_bits >> c & 1]
    if lead_suit is None:
        if trick_idx == 0:
            return 1 << 0  # 2C
        if hearts_broken:
            return hand_bits
        non_hearts = hand_bits & ~sum(1 << c for c in range(39, 52))
        return non_hearts if non_hearts else hand_bits
    follow = hand_bits & sum(1 << c for c in range(lead_suit * 13, lead_suit * 13 + 13))
    if follow:
        return follow
    if trick_idx == 0:
        non_pts = hand_bits & ~sum(1 << c for c in range(39, 52)) & ~(1 << 36)
        return non_pts if non_pts else hand_bits
    return hand_bits


def _replay(played: list[int], opening_leader: int):
    """Actors (rel), winners, hearts-by-seat, points-by-seat, queen captor."""
    actors: list[int] = []
    winners: list[int] = []
    h = np.zeros(4, dtype=np.int64)
    pts = np.zeros(4, dtype=np.int64)
    queen_captor = -1
    leader = opening_leader
    for t in range(0, len(played), 4):
        trick = played[t:t + 4]
        if len(trick) < 4:
            actors += [(leader + i) & 3 for i in range(len(trick))]
            break
        actors += [(leader + i) & 3 for i in range(4)]
        w = _trick_winner(leader, trick)
        winners.append(w)
        for c in trick:
            if c >= 39:
                h[w] += 1
                pts[w] += 1
            if c == 36:
                pts[w] += 13
                queen_captor = w
        leader = w
    return actors, winners, h, pts, queen_captor, leader


def decode_record(rec: bytes, kind: int, stride: int) -> Example:
    family = struct.unpack_from("<Q", rec, 0)[0]
    phase, seat, pass_dir, flags = rec[12], rec[13], rec[14], rec[15]
    scores = list(struct.unpack_from("<4h", rec, 16))
    target = struct.unpack_from("<H", rec, 24)[0]
    opening = rec[26]
    L = rec[27]
    voids = list(rec[28:32])
    pen_flags = rec[32]
    hand_bits = struct.unpack_from("<Q", rec, 40)[0]
    out_bits = struct.unpack_from("<Q", rec, 48)[0]
    in_bits = struct.unpack_from("<Q", rec, 56)[0]
    played = [b for b in rec[64:116] if b != 255]

    cards = np.zeros((52, 7), dtype=np.uint8)
    for c in range(52):
        if hand_bits >> c & 1:
            cards[c, 0] = 1
        if out_bits >> c & 1:
            cards[c, 1] = 1
        if in_bits >> c & 1:
            cards[c, 2] = 1

    actors, winners, h_hearts, pts, queen_captor, next_leader = (
        _replay(played, opening) if opening != 255 else ([], [], np.zeros(4, dtype=np.int64),
                                                          np.zeros(4, dtype=np.int64), -1, 0))
    for pos, c in enumerate(played):
        cards[c, 3] = pos + 1
        cards[c, 4] = actors[pos] + 1

    trick_idx = (L // 4) if phase == 1 else 0
    trick_len = (L % 4) if phase == 1 else 0
    completed = (L // 4) * 4
    hearts_broken = any(c >= 39 for c in played[:completed]) if phase == 1 else False
    # current trick leader (rel)
    if phase == 0 or opening == 255:
        cur_leader = 4
    elif trick_len == 0:
        cur_leader = next_leader if L > 0 else opening
    else:
        cur_leader = actors[completed]
    # current winner / table points
    cur_winner, table_pts = 4, 0
    if trick_len:
        cur_winner = _trick_winner(cur_leader, played[completed:])
        table_pts = sum(1 if c >= 39 else 13 if c == 36 else 0 for c in played[completed:])

    legal_mask = 0
    if kind == 3:  # play shard: legal mask is a label
        legal_mask = struct.unpack_from("<Q", rec, 128)[0]
    elif phase == 1:
        cur_actor = (cur_leader + trick_len) & 3 if cur_leader < 4 else -1
        if cur_actor == 0:
            lead_suit = (played[completed] // 13) if trick_len else None
            legal_mask = _legal_moves(hand_bits, lead_suit, trick_idx, hearts_broken)
    for c in range(52):
        if legal_mask >> c & 1:
            cards[c, 5] = 1

    # domain masks (col 6)
    if phase == 1:
        recipient = {0: 1, 1: 3, 2: 2}.get(pass_dir, 0)
        for c in range(52):
            if cards[c, 0] or cards[c, 3]:
                continue
            if (out_bits >> c & 1) and recipient:
                cards[c, 6] = 1 << (recipient - 1)
            else:
                cards[c, 6] = 0b111

    hand_sizes = [13] * 4
    if phase == 1:
        for a in actors:
            hand_sizes[a] -= 1
    suit_counts = [0] * 4
    for c in range(52):
        if hand_bits >> c & 1:
            suit_counts[c // 13] += 1

    g = np.zeros(54, dtype=np.uint8)
    for r in range(4):
        u = (int(scores[r]) + 32768) & 0xFFFF
        g[2 * r], g[2 * r + 1] = u & 0xFF, (u >> 8) & 0xFF
    g[8], g[9] = target & 0xFF, (target >> 8) & 0xFF
    o = 10
    for r in range(4):
        for s in range(4):
            g[o] = 1 if (voids[r] >> s) & 1 else 0
            o += 1
    for r in range(4):
        g[26 + r] = 1 if (pen_flags >> r) & 1 else 0
    for r in range(4):
        g[30 + r] = hand_sizes[r]
        g[34 + r] = int(pts[r])
        g[38 + r] = suit_counts[r]
    g[42] = phase
    g[43] = pass_dir
    g[44] = cur_leader if phase == 1 else 4
    g[45] = trick_idx
    g[46] = trick_len
    g[47] = 1 if hearts_broken else 0
    g[48] = 1 if (flags & 1) else 0
    g[49] = 1 if (flags & 2) else 0
    g[50] = 0
    g[51] = opening if phase == 1 and opening != 255 else 4
    g[52] = cur_winner
    g[53] = table_pts

    ex = Example(cards=cards, globals=g, family=family, legal_mask=legal_mask,
                 pass_dir=pass_dir)
    if kind == 3:  # play
        ex.play_target = np.frombuffer(rec[140:140 + 208], dtype="<f4").astype(np.float64)
    elif kind == 2:  # value
        ex.hearts = np.frombuffer(rec[128:132], dtype=np.uint8).astype(np.int64)
        ex.queen = rec[132]
        ex.ctx = outcome_context(played, actors, h_hearts, queen_captor, trick_len,
                                 cur_leader, cur_winner, trick_idx, phase)
    elif kind == 4:  # pass
        ex.pass_target = np.frombuffer(rec[132:132 + 1144], dtype="<f4").astype(np.float64)
    return ex


def outcome_context(played, actors, h_hearts, queen_captor, trick_len, cur_leader,
                    cur_winner, trick_idx, phase) -> dict:
    """§2.2 context, relative seats (mirrors Rust from_obs/from_view)."""
    completed = (len(played) // 4) * 4
    table_cards = played[completed:] if phase == 1 else []
    table_hearts = sum(1 for c in table_cards if c >= 39)
    table_qs = any(c == 36 for c in table_cards)
    is_final = trick_idx == 12 and phase == 1
    h = [int(x) for x in h_hearts]
    uncaptured = 13 - sum(h)
    if is_final:
        eff_hearts, queen_bundled = uncaptured, queen_captor < 0
        if trick_len == 0:
            cand = [True] * 4
        else:
            cand = [False] * 4
            if cur_winner < 4:
                cand[cur_winner] = True
            for i in range(4 - trick_len):
                cand[(cur_leader + trick_len + i) & 3] = True
    elif table_hearts == 0 and not table_qs:
        eff_hearts, queen_bundled, cand = 0, False, [True, False, False, False]
    else:
        eff_hearts, queen_bundled = table_hearts, table_qs
        cand = [False] * 4
        if cur_winner < 4:
            cand[cur_winner] = True
        for i in range(4 - trick_len):
            cand[(cur_leader + trick_len + i) & 3] = True
    return dict(h=h, queen_completed=int(queen_captor), table_hearts=int(eff_hearts),
                queen_bundled=bool(queen_bundled), candidate_w=cand,
                is_final=bool(is_final))


def read_shards(paths: list[str]) -> list[Example]:
    out: list[Example] = []
    for path in paths:
        files = sorted(Path(path).glob("*.bin")) if Path(path).is_dir() else [Path(path)]
        for fp in files:
            data = fp.read_bytes()
            if len(data) < 64:
                raise ValueError(f"{fp}: truncated IHDS header")
            magic, ver, kind, endian, schema, rules, stride, gen, nrec, _seed, _dig, crc, _res = \
                IHDS_HDR.unpack_from(data, 0)
            if magic != b"IHDS" or ver != 1 or endian != 1:
                raise ValueError(f"{fp}: bad IHDS header")
            if stride not in STRIDE_TO_KIND:
                raise ValueError(f"{fp}: unknown stride {stride}")
            if STRIDE_TO_KIND[stride] != kind:
                raise ValueError(f"{fp}: kind/stride mismatch")
            if len(data) != 64 + nrec * stride:
                raise ValueError(f"{fp}: length mismatch")
            if zlib.crc32(data[64:]) & 0xFFFFFFFF != crc:
                raise ValueError(f"{fp}: payload CRC mismatch")
            for i in range(nrec):
                out.append(decode_record(data[64 + i * stride: 64 + (i + 1) * stride], kind, stride))
    return out


def split_family(family: int) -> str:
    r = family % 20
    return "train" if r < 18 else "val" if r == 18 else "test"


# ---------------------------------------------------------------------------
# Bag row construction (torch, mirrors Rust play_bag_rows / pass_bag_rows)
# ---------------------------------------------------------------------------

def bag_rows_torch(cards: torch.Tensor, globals_: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """cards [B,52,7] long, globals_ [B,54] long -> (row_idx flat, batch flat)."""
    B = cards.shape[0]
    rows, batch = [], []
    dev = cards.device
    arange52 = torch.arange(52, device=dev)
    if kind == "play":
        for plane in (0, 1, 2, 5):
            m = cards[:, :, plane] > 0
            bb, cc = torch.nonzero(m, as_tuple=True)
            rows.append(plane * 52 + cc)
            batch.append(bb)
        m = cards[:, :, 6] > 0
        bb, cc = torch.nonzero(m, as_tuple=True)
        rows.append(208 + cc * 7 + (cards[bb, cc, 6] - 1))
        batch.append(bb)
        m = cards[:, :, 3] > 0
        bb, cc = torch.nonzero(m, as_tuple=True)
        rows.append(572 + ((cc * 52 + (cards[bb, cc, 3] - 1)) * 4 + (cards[bb, cc, 4] - 1)))
        batch.append(bb)
        grows = torch.from_numpy(GLOBAL_OFFSETS).to(dev)[None, :] + globals_
        rows.append((572 + 52 * 52 * 4 + grows).reshape(-1))
        batch.append(torch.arange(B, device=dev).repeat_interleave(54))
    else:
        m = cards[:, :, 0] > 0
        bb, cc = torch.nonzero(m, as_tuple=True)
        rows.append(cc)
        batch.append(bb)
        grows = torch.from_numpy(GLOBAL_OFFSETS).to(dev)[None, :] + globals_
        rows.append((52 + grows).reshape(-1))
        batch.append(torch.arange(B, device=dev).repeat_interleave(54))
    return torch.cat(rows), torch.cat(batch)


def bag_rows_numpy(cards: np.ndarray, globals_: np.ndarray, kind: str) -> list[int]:
    rows: list[int] = []
    if kind == "play":
        for plane in (0, 1, 2, 5):
            rows += [plane * 52 + c for c in range(52) if cards[c, plane]]
        rows += [208 + c * 7 + int(cards[c, 6]) - 1 for c in range(52) if cards[c, 6]]
        rows += [572 + ((c * 52 + int(cards[c, 3]) - 1) * 4 + int(cards[c, 4]) - 1)
                 for c in range(52) if cards[c, 3]]
        base = 572 + 52 * 52 * 4
    else:
        rows += [c for c in range(52) if cards[c, 0]]
        base = 52
    rows += [base + int(GLOBAL_OFFSETS[g]) + int(globals_[g]) for g in range(54)]
    return rows


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fake_quant_weight(w: torch.Tensor, per_row: bool) -> torch.Tensor:
    """Per-channel fake quant with straight-through gradient (QAT)."""
    if per_row:
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    else:
        scale = w.abs().amax(dim=0, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127)
    what = q * scale
    return w + (what - w).detach()


def fake_quant_activation(x: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(127.0 * x), 0, 127) / 127.0
    return x + (q - x).detach()


class PlayNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bag = nn.Embedding(PLAY_BAG_ROWS, PLAY_BAG_D)
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bag_bias = nn.Parameter(torch.zeros(PLAY_BAG_D))
        self.l1 = nn.Linear(PLAY_BAG_D, 128)
        self.l2 = nn.Linear(128, 96)
        self.policy = nn.Linear(96, 52)
        self.value = nn.Linear(96, 149)
        self.qat = False

    def _w(self, lin: nn.Linear) -> torch.Tensor:
        return fake_quant_weight(lin.weight, True) if self.qat else lin.weight

    def trunk(self, cards, globals_):
        rows, batch = bag_rows_torch(cards, globals_, "play")
        h = torch.zeros(cards.shape[0], PLAY_BAG_D, device=cards.device, dtype=self.bag.weight.dtype)
        h.index_add_(0, batch, self.bag(rows))
        h = h + self.bag_bias
        h = crelu(h)
        if self.qat:
            h = fake_quant_activation(h)
        h = F.linear(h, self._w(self.l1), self.l1.bias)
        h = crelu(h)
        if self.qat:
            h = fake_quant_activation(h)
        h = F.linear(h, self._w(self.l2), self.l2.bias)
        return crelu(h)

    def forward(self, cards, globals_):
        z = self.trunk(cards, globals_)
        return self.policy(z), self.value(z)



class PassNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bag = nn.Embedding(PASS_BAG_ROWS, PASS_BAG_D)
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bag_bias = nn.Parameter(torch.zeros(PASS_BAG_D))
        self.context = nn.Linear(PASS_BAG_D, 128)
        self.single = nn.Linear(128, 52)
        self.interaction = nn.Linear(128, 16)
        self.pair = nn.Linear(128, 3 * 1326)
        self.qat = False
        self.register_buffer("triples", torch.tensor(TRIPLES, dtype=torch.long))

    def _w(self, lin: nn.Linear) -> torch.Tensor:
        return fake_quant_weight(lin.weight, True) if self.qat else lin.weight

    def trunk(self, cards, globals_):
        rows, batch = bag_rows_torch(cards, globals_, "pass")
        h = torch.zeros(cards.shape[0], PASS_BAG_D, device=cards.device, dtype=self.bag.weight.dtype)
        h.index_add_(0, batch, self.bag(rows))
        h = crelu(h + self.bag_bias)
        if self.qat:
            h = fake_quant_activation(h)
        return crelu(F.linear(h, self._w(self.context), self.context.bias))

def pair_row_tensor(hand_cards: torch.Tensor, dir_: torch.Tensor) -> torch.Tensor:
    """[B,78] pair-matrix rows for hand-position pairs (i<j), §3 ordering."""
    B = hand_cards.shape[0]
    rows = []
    for i in range(13):
        for j in range(i + 1, 13):
            ci, cj = hand_cards[:, i], hand_cards[:, j]
            pid = cj * (cj - 1) // 2 + ci
            rows.append(dir_ * 1326 + pid)
    return torch.stack(rows, dim=1)


def interaction_features_torch(hand_cards: torch.Tensor, triples: torch.Tensor) -> torch.Tensor:
    """[B,13] hand cards -> [B,286,16] binary features (§3)."""
    B = hand_cards.shape[0]
    dev = hand_cards.device
    suit = hand_cards // 13
    tri = triples.to(dev)  # [286,3]
    # suit counts H [B,4], T [B,286,4]
    count_h = torch.zeros(B, 4, device=dev)
    count_h.scatter_add_(1, suit, torch.ones_like(suit, dtype=count_h.dtype))
    t_cards = hand_cards[:, tri]  # [B,286,3]
    t_suit = t_cards // 13
    count_t = torch.zeros(B, 286, 4, device=dev)
    count_t.scatter_add_(2, t_suit, torch.ones_like(t_suit, dtype=count_t.dtype))
    count_k = count_h[:, None, :] - count_t
    f = torch.zeros(B, 286, 16, device=dev)
    f[:, :, 0:4] = ((count_h[:, None, :] > 0) & (count_k == 0)).float()
    f[:, :, 4:8] = ((count_h[:, None, :] >= 2) & (count_k == 1)).float()
    qs_t = (t_cards == 36).any(dim=2)  # [B,286]
    qs_k = (hand_cards == 36).any(dim=1)[:, None] & ~qs_t
    sp_below = ((t_cards >= 26) & (t_cards < 36)).sum(dim=2)  # in T
    sp_below_h = ((hand_cards >= 26) & (hand_cards < 36)).sum(dim=1)[:, None]
    sp_below_k = sp_below_h - sp_below
    f[:, :, 8] = (qs_k & (sp_below_k == 0)).float()
    f[:, :, 9] = (qs_k & (sp_below_k == 1)).float()
    f[:, :, 10] = (qs_t & (((t_cards == 37) | (t_cards == 38)).any(dim=2))).float()
    f[:, :, 11] = (qs_t & (sp_below > 0)).float()
    f[:, :, 12] = (((t_cards == 37).any(dim=2)) & ((t_cards == 38).any(dim=2))).float()
    f[:, :, 13] = ((t_suit == 3).sum(dim=2) >= 2).float()
    big = ((t_cards == 49) | (t_cards == 50) | (t_cards == 51)).sum(dim=2)
    f[:, :, 14] = (big >= 2).float()
    f[:, :, 15] = ((t_suit == t_suit[:, :, 0:1]).all(dim=2)).float()
    return f


def pass_scores_full(a, g, pair_scores, hand_cards, triples):
    """Correct triple scoring incorporating interaction features."""
    B = a.shape[0]
    dev = a.device
    pair_of = torch.zeros(B, 13, 13, device=dev, dtype=a.dtype)
    idx = 0
    for i in range(13):
        for j in range(i + 1, 13):
            pair_of[:, i, j] = pair_scores[:, idx]
            pair_of[:, j, i] = pair_scores[:, idx]
            idx += 1
    tri = triples.to(dev)
    i, j, k = tri[:, 0], tri[:, 1], tri[:, 2]
    s = (a.gather(1, hand_cards[:, i]) + a.gather(1, hand_cards[:, j])
         + a.gather(1, hand_cards[:, k])
         + pair_of[:, i, j] + pair_of[:, i, k] + pair_of[:, j, k])
    feats = interaction_features_torch(hand_cards, triples)
    s = s + torch.einsum("bg,btd->bt", g, feats)
    return s


# Patch PassNet.forward to use the correct scorer.
def _pass_forward(self, cards, globals_):
    B = cards.shape[0]
    z = self.trunk(cards, globals_)
    a = F.linear(z, self._w(self.single), self.single.bias)
    g = F.linear(z, self._w(self.interaction), self.interaction.bias)
    nz = torch.nonzero(cards[:, :, 0] > 0, as_tuple=False)
    hand_cards = nz[:, 1].reshape(B, 13)
    dir_ = globals_[:, 43].long()
    pair_rows = pair_row_tensor(hand_cards, dir_)
    w = self._w(self.pair)
    pair_scores = torch.einsum("bd,bpd->bp", z, w[pair_rows]) + self.pair.bias[pair_rows]
    return pass_scores_full(a, g, pair_scores, hand_cards, self.triples)


PassNet.forward = _pass_forward


# ---------------------------------------------------------------------------
# Value NLL (§2.2)
# ---------------------------------------------------------------------------

def value_nll(value_logits: torch.Tensor, batch: dict) -> torch.Tensor:
    """Per-example outcome NLL. batch keys are torch tensors (see make_batch)."""
    B = value_logits.shape[0]
    dev = value_logits.device
    class_logits = value_logits[:, :5]
    comp = value_logits[:, 5:].reshape(B, 4, 4, 9)  # w,q,k
    h = batch["h"]  # [B,4]
    table_hearts = batch["table_hearts"]  # [B]
    cand = batch["candidate_w"]  # [B,4] bool
    queen_done = batch["queen_completed"]  # [B] -1 or seat
    queen_bundled = batch["queen_bundled"]  # [B] bool
    hearts = batch["hearts"]  # [B,4]
    queen = batch["queen"]  # [B]

    # b_w [B,w,seat]: bundling tabled hearts to candidate winner w
    b = h[:, None, :].expand(B, 4, 4).clone()
    idx = torch.arange(4, device=dev)
    b[:, idx, idx] += table_hearts[:, None]
    R = 13 - b.sum(dim=2)  # [B,w] (same for all w)
    done = queen_done >= 0
    # allowed (w,q): candidate w, plus queen restrictions
    q_allowed = torch.ones(B, 4, 4, dtype=torch.bool, device=dev)
    if done.any():
        eq = torch.zeros(B, 4, dtype=torch.bool, device=dev)
        eq[done, queen_done[done]] = True
        q_allowed = torch.where(done[:, None, None], eq[:, None, :].expand(B, 4, 4), q_allowed)
    if queen_bundled.any():
        eye = torch.eye(4, dtype=torch.bool, device=dev)
        q_allowed = torch.where(queen_bundled[:, None, None].expand(B, 4, 4),
                                eye[None].expand(B, 4, 4), q_allowed)
    allowed_wq = cand[:, :, None].expand(B, 4, 4) & q_allowed

    # M[b,q,k]: 1 - p_k[q]^R if b concentrated on q else 1
    logp = torch.tensor(np.log(HEART_P), dtype=torch.float32, device=dev)  # [9,4]
    p = torch.tensor(HEART_P, dtype=torch.float32, device=dev)
    # b_conc [B,w,q]: all b_s==0 for s!=q
    conc = torch.ones(B, 4, 4, dtype=torch.bool, device=dev)
    for s in range(4):
        for q in range(4):
            if s != q:
                conc[:, :, q] &= b[:, :, s] == 0
    Rexp = R[:, :, None]  # [B,w,1]
    moon_prob = p.T[None, None, :, :] ** Rexp[:, :, None, :]  # [B,w,q,k] p_k[q]^R
    M = torch.where(conc[:, :, :, None], 1.0 - moon_prob, torch.ones_like(moon_prob))
    comp_allowed = allowed_wq[:, :, :, None] & (M > 1e-12)  # [B,w,q,k]
    comp_allowed_flat = comp_allowed.reshape(B, 144)
    any_comp = comp_allowed_flat.any(dim=1)
    # moon eligibility
    moon_elig = torch.zeros(B, 4, dtype=torch.bool, device=dev)
    for s in range(4):
        # exists w: cand[w] and allowed q==s and b_w concentrated on s
        moon_elig[:, s] = (cand & allowed_wq[:, :, s] & conc[:, :, s]).any(dim=1)
    class_allowed = torch.zeros(B, 5, dtype=torch.bool, device=dev)
    class_allowed[:, 0] = any_comp
    class_allowed[:, 1:] = moon_elig
    log_class_probs = torch.log_softmax(
        class_logits.masked_fill(~class_allowed, float("-inf")), dim=1)
    log_comp_norm = torch.logsumexp(
        comp.masked_fill(~comp_allowed, float("-inf")).reshape(B, 144), dim=1)

    # logPMF for residual d = hearts - b_w, per (w,k)
    d = hearts[:, None, None, :] - b[:, :, None, :]  # [B,w,1,4]
    lf = torch.tensor(LOGFACT, dtype=torch.float32, device=dev)
    valid = (d >= 0).all(dim=3) & (d.sum(dim=3) == R[:, :, None])
    dclamped = d.clamp_min(0)
    logpmf = (lf[R.long()[:, :, None, None]] - lf[dclamped.long()].sum(dim=3, keepdim=True)
        + torch.einsum("bwqd,kd->bwqk", dclamped.float(), logp))
    logpmf = logpmf.reshape(B, 4, 1, 9).expand(B, 4, 4, 9)
    logpmf = torch.where(valid.reshape(B, 4, 1, 1).expand(B, 4, 4, 9), logpmf,
                         torch.tensor(float("-inf"), device=dev))
    logM = torch.log(M.clamp_min(1e-30))
    # select q = queen*
    comp_q = comp.gather(2, queen[:, None, None, None].expand(B, 4, 1, 9)).squeeze(2)  # [B,w,k]
    allowed_q = comp_allowed.gather(2, queen[:, None, None, None].expand(B, 4, 1, 9)).squeeze(2)
    logpmf_q = logpmf.gather(2, queen[:, None, None, None].expand(B, 4, 1, 9)).squeeze(2)
    logM_q = logM.gather(2, queen[:, None, None, None].expand(B, 4, 1, 9)).squeeze(2)
    terms = comp_q - log_comp_norm[:, None, None] + logpmf_q - logM_q
    terms = terms.masked_fill(~allowed_q, float("-inf"))
    log_normal_component = torch.logsumexp(terms.reshape(B, 36), dim=1)
    logp_normal = log_class_probs[:, 0] + log_normal_component

    # moon label?
    raw = hearts.clone()
    raw.scatter_add_(1, queen[:, None], torch.tensor([13.0], device=dev).expand(B, 1))
    is_moon = (raw == 26).any(dim=1) & (raw == 0).sum(dim=1) == 3
    moon_seat = raw.argmax(dim=1)
    logp_moon = log_class_probs.gather(1, (1 + moon_seat)[:, None]).squeeze(1)
    logp = torch.where(is_moon, logp_moon, logp_normal)
    # deterministic shortcut: R==0 and queen known/bundled and single (w,q) -> prob 1
    det = (R[:, 0] == 0) & ((queen_done >= 0) | queen_bundled)
    # count allowed (w,q)
    n_wq = allowed_wq.reshape(B, 16).sum(dim=1)
    det = det & (n_wq == 1)
    logp = torch.where(det, torch.zeros_like(logp), logp)
    return -logp


def make_batch(examples: list[Example], device) -> dict:
    cards = torch.tensor(np.stack([e.cards for e in examples]), dtype=torch.long, device=device)
    globals_ = torch.tensor(np.stack([e.globals for e in examples]), dtype=torch.long, device=device)
    legal = torch.tensor([e.legal_mask for e in examples], dtype=torch.long, device=device)
    batch = dict(cards=cards, globals=globals_, legal=legal)
    if examples and examples[0].play_target is not None:
        batch["play_target"] = torch.tensor(np.stack([e.play_target for e in examples]),
                                            dtype=torch.float32, device=device)
    if examples and examples[0].hearts is not None:
        ctxs = [e.ctx for e in examples]
        batch["h"] = torch.tensor([c["h"] for c in ctxs], dtype=torch.float32, device=device)
        batch["table_hearts"] = torch.tensor([c["table_hearts"] for c in ctxs],
                                             dtype=torch.float32, device=device)
        batch["candidate_w"] = torch.tensor([c["candidate_w"] for c in ctxs], device=device)
        batch["queen_completed"] = torch.tensor([c["queen_completed"] for c in ctxs],
                                                dtype=torch.long, device=device)
        batch["queen_bundled"] = torch.tensor([c["queen_bundled"] for c in ctxs], device=device)
        batch["hearts"] = torch.tensor(np.stack([e.hearts for e in examples]),
                                       dtype=torch.float32, device=device)
        batch["queen"] = torch.tensor([e.queen for e in examples], dtype=torch.long, device=device)
    if examples and examples[0].pass_target is not None:
        batch["pass_target"] = torch.tensor(np.stack([e.pass_target for e in examples]),
                                            dtype=torch.float32, device=device)
    return batch


def policy_ce(policy_logits: torch.Tensor, batch: dict) -> torch.Tensor:
    legal = batch["legal"]  # [B] u64 mask
    B = legal.shape[0]
    device = legal.device
    allowed = ((legal[:, None] >> torch.arange(52, device=device)[None, :]) & 1).bool()
    target = batch["play_target"]  # mean U01 [B,52]
    logits = policy_logits.masked_fill(~allowed, float("-inf"))
    logp = torch.log_softmax(logits, dim=1)
    t = torch.softmax((target / TEMPERATURE).masked_fill(~allowed, float("-inf")), dim=1)
    ce = -(torch.where(allowed, t * logp, torch.zeros_like(logp))).sum(dim=1)
    forced = allowed.sum(dim=1) <= 1
    if forced.all():
        return torch.zeros((), device=device)
    return ce[~forced].mean()


def pass_ce(scores: torch.Tensor, batch: dict) -> torch.Tensor:
    target = batch["pass_target"]
    logp = torch.log_softmax(scores, dim=1)
    t = torch.softmax(target / TEMPERATURE, dim=1)
    return -(t * logp).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# .ihbn export (§1.4) + integer reference
# ---------------------------------------------------------------------------

def quantize_weight(w: np.ndarray, per_row: bool):
    """Return (q int8, scale per channel) with round-ties-even."""
    if per_row:
        scale = (np.abs(w).max(axis=1) / 127.0).astype(np.float64)
        scale[scale == 0] = 1.0
        q = np.round(w / scale[:, None]).clip(-127, 127).astype(np.int8)
        # np.round is ties-to-even
    else:
        scale = (np.abs(w).max(axis=0) / 127.0).astype(np.float64)
        scale[scale == 0] = 1.0
        q = np.round(w / scale[None, :]).clip(-127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def build_ihbn(kind: int, rules_id: int, layers: list[dict]) -> bytes:
    """layers: list of dicts {op, rows, cols, q, scale, bias} in execution order."""
    ndesc = len(layers)
    header_len = 32
    desc_len = ndesc * 32
    offset = header_len + desc_len
    payloads: list[tuple[int, bytes]] = []  # (offset, bytes) placeholder build
    descs = []
    blob = bytearray(header_len + desc_len)
    for i, lay in enumerate(layers):
        q_bytes = lay["q"].astype(np.int8).tobytes()
        scale_bytes = lay["scale"].astype("<f4").tobytes()
        bias_bytes = lay["bias"].astype("<f4").tobytes()
        offs = []
        for chunk in (q_bytes, scale_bytes, bias_bytes):
            offset = (offset + 15) & ~15
            offs.append(offset)
            blob.extend(b"\x00" * (offset - len(blob)))
            blob.extend(chunk)
            offset += len(chunk)
        descs.append((i, lay["op"], lay["rows"], lay["cols"], offs[0], offs[1], offs[2],
                      len(q_bytes)))
    # descriptors
    for i, (did, op, rows, cols, qo, so, bo, qlen) in enumerate(descs):
        o = 32 + i * 32
        struct.pack_into("<HBBIIIIIII", blob, o, did, op, 0, rows, cols, qo, so, bo, qlen, 0)
    struct.pack_into("<4sHBBIIIII", blob, 0, b"IHBN", IHBN_VERSION, kind, 1,
                     OBS_SCHEMA, rules_id, 0x0001_0000 + kind, ndesc, len(blob))
    crc = zlib.crc32(bytes(blob[32:])) & 0xFFFFFFFF
    struct.pack_into("<I", blob, 28, crc)
    return bytes(blob)


def parse_ihbn(data: bytes) -> dict:
    if data[:4] != b"IHBN":
        raise ValueError("bad magic")
    ver, kind, quant = struct.unpack_from("<HBB", data, 4)
    schema, rules, arch, ndesc, flen, crc = struct.unpack_from("<IIIIII", data, 8)
    if flen != len(data) or (zlib.crc32(data[32:]) & 0xFFFFFFFF) != crc:
        raise ValueError("ihbn length/crc mismatch")
    layers = []
    for i in range(ndesc):
        did, op, res, rows, cols, qo, so, bo, qlen, res2 = struct.unpack_from("<HBBIIIIIII", data, 32 + i * 32)
        n = cols if op == 1 else rows
        q = np.frombuffer(data[qo:qo + qlen], dtype=np.int8).reshape(rows, cols).copy()
        scale = np.frombuffer(data[so:so + 4 * n], dtype="<f4").copy()
        bias = np.frombuffer(data[bo:bo + 4 * n], dtype="<f4").copy()
        layers.append(dict(op=op, rows=rows, cols=cols, q=q, scale=scale, bias=bias))
    return dict(kind=kind, rules=rules, arch=arch, layers=layers)


def _int_bag(layer, rows_idx: list[int]):
    acc = layer["q"][rows_idx].astype(np.int64).sum(axis=0)
    out = layer["bias"].astype(np.float64) + layer["scale"].astype(np.float64) * acc
    return np.clip(out, 0, 1)


def _int_affine(layer, x: np.ndarray):
    qx = np.clip(np.round(127.0 * x), -127, 127).astype(np.int64)  # ties-to-even
    dot = layer["q"].astype(np.int64) @ qx
    return layer["bias"].astype(np.float64) + dot.astype(np.float64) * layer["scale"].astype(np.float64) / 127.0


def play_logits_int(parsed: dict, cards: np.ndarray, globals_: np.ndarray):
    L = parsed["layers"]
    h = _int_bag(L[0], bag_rows_numpy(cards, globals_, "play"))
    h = np.clip(_int_affine(L[1], h), 0, 1)
    h = np.clip(_int_affine(L[2], h), 0, 1)
    return _int_affine(L[3], h), _int_affine(L[4], h)


def pass_scores_int(parsed: dict, cards: np.ndarray, globals_: np.ndarray):
    L = parsed["layers"]
    h = _int_bag(L[0], bag_rows_numpy(cards, globals_, "pass"))
    z = np.clip(_int_affine(L[1], h), 0, 1)
    a = _int_affine(L[2], z)
    g = _int_affine(L[3], z)
    hand = [c for c in range(52) if cards[c, 0]]
    assert len(hand) == 13
    dir_ = int(globals_[43])
    pair_of = {}
    for ii in range(13):
        for jj in range(ii + 1, 13):
            ci, cj = hand[ii], hand[jj]
            row = dir_ * 1326 + cj * (cj - 1) // 2 + ci
            pair_of[(ii, jj)] = _int_affine_row(L[4], row, z)
    # interaction features (numpy mirror of §3)
    scores = []
    for (i, j, k) in TRIPLES:
        tpos = [i, j, k]
        tset = {hand[p] for p in tpos}
        kset = [c for c in hand if c not in tset]
        f = interaction_features_np(hand, tpos)
        s = a[hand[i]] + a[hand[j]] + a[hand[k]] \
            + pair_of[(i, j)] + pair_of[(i, k)] + pair_of[(j, k)] + float(g @ f)
        scores.append(s)
    return np.array(scores)


def _int_affine_row(layer, row: int, x: np.ndarray) -> float:
    qx = np.clip(np.round(127.0 * x), -127, 127).astype(np.int64)
    dot = int(layer["q"][row].astype(np.int64) @ qx)
    return float(layer["bias"][row] + dot * float(layer["scale"][row]) / 127.0)


def interaction_features_np(hand: list[int], tpos: list[int]) -> np.ndarray:
    in_t = set(tpos)
    t_cards = [hand[p] for p in tpos]
    k_cards = [hand[p] for p in range(13) if p not in in_t]
    f = np.zeros(16)
    for s in range(4):
        ch = sum(1 for c in hand if c // 13 == s)
        ck = sum(1 for c in k_cards if c // 13 == s)
        f[s] = 1.0 if (ch > 0 and ck == 0) else 0.0
        f[4 + s] = 1.0 if (ch >= 2 and ck == 1) else 0.0
    sp_k = sum(1 for c in k_cards if 26 <= c < 36)
    sp_t = sum(1 for c in t_cards if 26 <= c < 36)
    f[8] = 1.0 if (36 in k_cards and sp_k == 0) else 0.0
    f[9] = 1.0 if (36 in k_cards and sp_k == 1) else 0.0
    f[10] = 1.0 if (36 in t_cards and (37 in t_cards or 38 in t_cards)) else 0.0
    f[11] = 1.0 if (36 in t_cards and sp_t > 0) else 0.0
    f[12] = 1.0 if (37 in t_cards and 38 in t_cards) else 0.0
    f[13] = 1.0 if sum(1 for c in t_cards if c >= 39) >= 2 else 0.0
    f[14] = 1.0 if sum(1 for c in t_cards if c in (49, 50, 51)) >= 2 else 0.0
    f[15] = 1.0 if len({c // 13 for c in t_cards}) == 1 else 0.0
    return f


def export_play(model: PlayNet, rules_id: int) -> bytes:
    def bag_layer(w, bias):
        q, s = quantize_weight(w.detach().cpu().numpy(), per_row=False)
        return dict(op=1, rows=q.shape[0], cols=q.shape[1], q=q, scale=s, bias=bias.detach().cpu().numpy().astype("<f4"))
    def aff(lin):
        q, s = quantize_weight(lin.weight.detach().cpu().numpy(), per_row=True)
        return dict(op=2, rows=q.shape[0], cols=q.shape[1], q=q, scale=s, bias=lin.bias.detach().cpu().numpy().astype("<f4"))
    return build_ihbn(KIND_PLAY, rules_id, [
        bag_layer(model.bag.weight, model.bag_bias), aff(model.l1), aff(model.l2),
        aff(model.policy), aff(model.value)])


def export_pass(model: PassNet, rules_id: int) -> bytes:
    def bag_layer(w, bias):
        q, s = quantize_weight(w.detach().cpu().numpy(), per_row=False)
        return dict(op=1, rows=q.shape[0], cols=q.shape[1], q=q, scale=s, bias=bias.detach().cpu().numpy().astype("<f4"))
    def aff(lin):
        q, s = quantize_weight(lin.weight.detach().cpu().numpy(), per_row=True)
        return dict(op=2, rows=q.shape[0], cols=q.shape[1], q=q, scale=s, bias=lin.bias.detach().cpu().numpy().astype("<f4"))
    return build_ihbn(KIND_PASS, rules_id, [
        bag_layer(model.bag.weight, model.bag_bias), aff(model.context), aff(model.single),
        aff(model.interaction), aff(model.pair)])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def chunks(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def train_one(kind: str, train_ex, val_ex, args) -> tuple[nn.Module, bytes]:
    device = get_device()
    print(f"[train_nnue] kind={kind} device={device} train={len(train_ex)} val={len(val_ex)}")
    model = PlayNet().to(device) if kind == "play" else PassNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # steps: play uses equally sized policy+value minibatches -> one step per
    # paired (policy, value) batch of size bs.
    if kind == "play":
        policy_ex = [e for e in train_ex if e.play_target is not None]
        value_ex = [e for e in train_ex if e.hearts is not None]
        if not policy_ex or not value_ex:
            raise SystemExit("--kind play requires BOTH play (352B) and value (136B) IHDS shards in --data")
        steps_per_epoch = max(1, math.ceil(len(policy_ex) / args.batch))
    else:
        steps_per_epoch = max(1, math.ceil(len(train_ex) / args.batch))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(1, int(0.02 * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + math.cos(math.pi * t))

    step = 0
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.qat = epoch == args.epochs - 1  # final-epoch QAT fake quantization
        model.train()
        if kind == "play":
            rng.shuffle(policy_ex)
            rng.shuffle(value_ex)
            vi = 0
            for pb in chunks(policy_ex, args.batch):
                vb = [value_ex[(vi + i) % len(value_ex)] for i in range(len(pb))]
                vi += len(pb)
                pbatch, vbatch = make_batch(pb, device), make_batch(vb, device)
                plog, vlog = model(pbatch["cards"], pbatch["globals"])
                loss = policy_ce(plog, pbatch) + value_nll(vlog, vbatch).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for g_ in opt.param_groups:
                    g_["lr"] = lr_at(step)
                opt.step()
                step += 1
                if step % 20 == 0 or step == 1:
                    print(f"  epoch {epoch} step {step}/{total_steps} loss={loss.item():.4f} "
                          f"qat={model.qat} lr={lr_at(step):.2e}")
        else:
            rng.shuffle(train_ex)
            for batch_ex in chunks(train_ex, args.batch):
                batch = make_batch(batch_ex, device)
                scores = model(batch["cards"], batch["globals"])
                loss = pass_ce(scores, batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for g_ in opt.param_groups:
                    g_["lr"] = lr_at(step)
                opt.step()
                step += 1
                if step % 20 == 0 or step == 1:
                    print(f"  epoch {epoch} step {step}/{total_steps} loss={loss.item():.4f} "
                          f"qat={model.qat} lr={lr_at(step):.2e}")
    metrics = evaluate(kind, model, val_ex, device)
    print(f"[train_nnue] validation metrics ({kind}): {metrics}")
    model.eval()
    blob = export_play(model, args.rules_id) if kind == "play" else export_pass(model, args.rules_id)
    print(f"[train_nnue] exported {kind} .ihbn: {len(blob)} bytes")
    return model, blob


@torch.no_grad()
def evaluate(kind: str, model: nn.Module, val_ex, device) -> dict:
    if not val_ex:
        return {}
    model.eval()
    if kind == "play":
        pex = [e for e in val_ex if e.play_target is not None]
        vex = [e for e in val_ex if e.hearts is not None]
        regrets, nlls = [], []
        if pex:
            for pb in chunks(pex, 256):
                b = make_batch(pb, device)
                plog, _ = model(b["cards"], b["globals"])
                legal = b["legal"]
                allowed = ((legal[:, None] >> torch.arange(52, device=device)[None, :]) & 1).bool()
                probs = torch.softmax(plog.masked_fill(~allowed, float("-inf")), dim=1)
                t = b["play_target"]
                expected = (probs * t).sum(dim=1)
                best = t.masked_fill(~allowed, float("-inf")).amax(dim=1)
                regrets.extend((best - expected).cpu().tolist())
        if vex:
            for vb in chunks(vex, 256):
                b = make_batch(vb, device)
                _, vlog = model(b["cards"], b["globals"])
                nlls.extend(value_nll(vlog, b).cpu().tolist())
        return dict(outcome_nll=float(np.mean(nlls)) if nlls else None,
                    policy_teacher_regret=float(np.mean(regrets)) if regrets else None)
    regrets, top8 = [], []
    for pb in chunks(val_ex, 256):
        b = make_batch(pb, device)
        scores = model(b["cards"], b["globals"])
        t = b["pass_target"]
        top1 = scores.argmax(dim=1)
        teacher_best = t.argmax(dim=1)
        chosen_t = t.gather(1, top1[:, None]).squeeze(1)
        best_t = t.gather(1, teacher_best[:, None]).squeeze(1)
        regrets.extend((best_t - chosen_t).cpu().tolist())
        top8_idx = scores.topk(8, dim=1).indices
        hit = (top8_idx == teacher_best[:, None]).any(dim=1)
        top8.extend(hit.cpu().tolist())
    return dict(top1_teacher_regret=float(np.mean(regrets)),
                top8_recall=float(np.mean(top8)))


# ---------------------------------------------------------------------------
# Synthetic data + smoke test (§6)
# ---------------------------------------------------------------------------

def write_ihds(path: Path, kind: int, records: list[bytes], rules_id: int = RULES_PLAYOK75,
               generation: int = 0, seed: int = 1):
    stride = KIND_TO_STRIDE[kind]
    payload = b"".join(records)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = IHDS_HDR.pack(b"IHDS", 1, kind, 1, OBS_SCHEMA, rules_id, stride, generation,
                        len(records), seed, b"\x00" * 16, crc, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + payload)


def make_record(rng: np.random.Generator, family: int, phase: int, seat: int, pass_dir: int,
                scores, target: int, opening: int, hand_bits: int, out_bits: int, in_bits: int,
                played: list[int], voids, pen_flags: int, flags: int) -> bytes:
    rec = bytearray(128)
    struct.pack_into("<Q", rec, 0, family)
    struct.pack_into("<I", rec, 8, 0)
    rec[12], rec[13], rec[14], rec[15] = phase, seat, pass_dir, flags
    struct.pack_into("<4h", rec, 16, *scores)
    struct.pack_into("<H", rec, 24, target)
    rec[26] = opening
    rec[27] = len(played)
    rec[28:32] = bytes(voids)
    rec[32] = pen_flags
    struct.pack_into("<Q", rec, 40, hand_bits)
    struct.pack_into("<Q", rec, 48, out_bits)
    struct.pack_into("<Q", rec, 56, in_bits)
    for i in range(52):
        rec[64 + i] = played[i] if i < len(played) else 255
    return bytes(rec)


def synthetic_shards(outdir: Path, n: int = 48, seed: int = 7) -> dict[str, list[str]]:
    """Generate tiny valid play/value/pass shards from random deals."""
    rng = np.random.default_rng(seed)
    play_recs, value_recs, pass_recs = [], [], []
    for fam in range(n):
        deck = rng.permutation(52)
        hands = [deck[i * 13:(i + 1) * 13] for i in range(4)]
        # simulate a partial hand: actors cycle from 2C holder
        leader = int(np.where(hands[0] == 0)[0][0]) if 0 in hands[0] else 0
        # find 2C holder properly
        for s in range(4):
            if 0 in hands[s]:
                leader = s
        cur = [list(map(int, h)) for h in hands]
        played: list[int] = []
        actor = leader
        L = int(rng.integers(0, 30))
        for _ in range(L):
            if not cur[actor]:
                break
            c = cur[actor][int(rng.integers(0, len(cur[actor])))]
            cur[actor].remove(c)
            played.append(int(c))
            actor = (actor + 1) & 3
        hand_bits = sum(1 << c for c in cur[0])
        scores = [int(x) for x in rng.integers(-20, 60, size=4)]
        common = dict(family=fam, phase=1, seat=0, pass_dir=0,
                      scores=scores, target=75, opening=leader, hand_bits=hand_bits,
                      out_bits=0, in_bits=0, played=played, voids=[0, 0, 0, 0],
                      pen_flags=0, flags=3)
        # play record: legal mask = random nonempty subset of current hand
        legal_cards = [c for c in cur[0]]
        if not legal_cards:
            legal_cards = [0]
        k = int(rng.integers(1, min(4, len(legal_cards)) + 1))
        legal_mask = sum(1 << c for c in rng.choice(legal_cards, size=k, replace=False))
        mean_u = rng.random(52) * 0.9 + 0.01
        mean_u = np.where([(legal_mask >> c) & 1 for c in range(52)], mean_u, 0.0)
        suf = struct.pack("<QHH", legal_mask, 1, 0) + mean_u.astype("<f4").tobytes() + b"\x00" * 4
        play_recs.append(make_record(rng, **common) + suf)
        # value record: label consistent with the public context (captured
        # queen / committed hearts), residual hearts a random composition.
        vrec0 = make_record(rng, **common)
        vctx_ex = decode_record(vrec0 + b"\x00" * 8, 2, 136)
        ctx = vctx_ex.ctx
        cand = [w for w in range(4) if ctx["candidate_w"][w]]
        w = int(rng.choice(cand))
        bvec = list(ctx["h"])
        bvec[w] += ctx["table_hearts"]
        R = 13 - sum(bvec)
        cuts = sorted(rng.integers(0, R + 1, size=3)) if R > 0 else [0, 0, 0]
        dvec = [cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], R - cuts[2]] if R > 0 else [0, 0, 0, 0]
        hearts = [bvec[i] + dvec[i] for i in range(4)]
        if ctx["queen_completed"] >= 0:
            qlabel = ctx["queen_completed"]
        elif ctx["queen_bundled"]:
            qlabel = w
        else:
            qlabel = int(rng.integers(0, 4))
        vsuf = bytes(hearts) + bytes([qlabel]) + b"\x00" * 3
        value_recs.append(vrec0 + vsuf)
        # pass record: fresh random hand
        pdeck = rng.permutation(52)[:13]
        pbits = sum(1 << int(c) for c in pdeck)
        pcommon = dict(family=fam, phase=0, seat=0, pass_dir=0, scores=scores, target=75,
                       opening=255, hand_bits=pbits, out_bits=0, in_bits=0, played=[],
                       voids=[0, 0, 0, 0], pen_flags=0, flags=0)
        pmean = rng.random(286) * 0.9 + 0.01
        psuf = struct.pack("<HH", 1, 0) + pmean.astype("<f4").tobytes() + b"\x00" * 4
        pass_recs.append(make_record(rng, **pcommon) + psuf)
    shards = {}
    for name, kind, recs in [("play", 3, play_recs), ("value", 2, value_recs), ("pass", 4, pass_recs)]:
        p = outdir / f"{name}.bin"
        write_ihds(p, kind, recs)
        shards[name] = [str(p)]
    return shards


def run_smoke(args) -> int:
    work = Path(args.smoke_out or tempfile.mkdtemp(prefix="nnue_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"[smoke] workdir={work} device={get_device()}")
    shards = synthetic_shards(work / "data", n=48)
    play_ex = read_shards(shards["play"]) + read_shards(shards["value"])
    pass_ex = read_shards(shards["pass"])
    print(f"[smoke] decoded play/value={len(play_ex)} pass={len(pass_ex)} examples")

    class A:  # training args
        lr, wd, batch, epochs, seed, rules_id = 1e-3, 1e-4, 16, 1, 7, RULES_PLAYOK75
    play_model, play_blob = train_one("play", play_ex, play_ex, A)
    pass_model, pass_blob = train_one("pass", pass_ex, pass_ex, A)
    (work / "play.ihbn").write_bytes(play_blob)
    (work / "pass.ihbn").write_bytes(pass_blob)

    # parity fixture via the Python integer reference
    play_parsed, pass_parsed = parse_ihbn(play_blob), parse_ihbn(pass_blob)
    pex = play_ex[0]
    pl, vl = play_logits_int(play_parsed, pex.cards, pex.globals)
    xex = pass_ex[0]
    ps = pass_scores_int(pass_parsed, xex.cards, xex.globals)
    fixture = {
        "play_obs": {"cards": pex.cards.tolist(), "globals": pex.globals.tolist()},
        "pass_obs": {"cards": xex.cards.tolist(), "globals": xex.globals.tolist()},
        "play_policy_logits": [float(x) for x in pl],
        "play_value_logits": [float(x) for x in vl],
        "pass_scores": [float(x) for x in ps],
    }
    fix_path = work / "parity_fixture.json"
    fix_path.write_text(json.dumps(fixture))
    print(f"[smoke] wrote {work/'play.ihbn'} {work/'pass.ihbn'} {fix_path}")

    # Rust parity test
    env = dict(os.environ)
    env["NNUE_PLAY_IHBN"] = str(work / "play.ihbn")
    env["NNUE_PASS_IHBN"] = str(work / "pass.ihbn")
    env["NNUE_PARITY_FIXTURE"] = str(fix_path)
    cmd = ["cargo", "test", "--release", "--lib", "python_rust_ihbn_parity",
           "--", "--ignored", "--exact", "bots::nnue::tests::python_rust_ihbn_parity"]
    print(f"[smoke] running: {' '.join(cmd)} (cwd={args.cwd})")
    r = subprocess.run(cmd, cwd=args.cwd, env=env, capture_output=True, text=True)
    print(r.stdout[-3000:])
    print(r.stderr[-3000:])
    if r.returncode != 0:
        print("[smoke] FAILED: Rust parity test failed")
        return 1
    print("[smoke] OK: MPS training + .ihbn export + Python/Rust parity (<=2e-4)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["play", "pass"])
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rules-id", type=int, default=RULES_PLAYOK75)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--smoke-out", default=None)
    ap.add_argument("--cwd", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    if args.smoke_test:
        return run_smoke(args)
    if not args.kind or not args.data:
        ap.error("--kind and --data are required (or use --smoke-test)")
    examples = read_shards(args.data)
    train = [e for e in examples if split_family(e.family) == "train"]
    val = [e for e in examples if split_family(e.family) == "val"]
    if not train:
        train, val = examples, examples
    model, blob = train_one(args.kind, train, val, args)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.kind}.ihbn").write_bytes(blob)
        torch.save(model.state_dict(), out / f"{args.kind}.pt")
        print(f"[train_nnue] wrote {out}/{args.kind}.ihbn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
