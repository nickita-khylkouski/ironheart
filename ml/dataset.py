"""Wave 2 IHDS shard reader & validator (spec §4.1).

Reads any directory of IHDS .bin shards via numpy.memmap, verifies header
magic/schema/rules/stride/file size/IEEE CRC-32, replays every 128-byte
observation record to cross-check public voids, hand sizes, trick-0
penalty flags and legal masks, and exposes deterministic family-hash
90/5/5 train/val/test splits.

Usage:
    python -m ml.dataset <shard-dir>          # validate all shards
    python ml/dataset.py <shard-dir>
"""

from __future__ import annotations

import argparse
import binascii
import hashlib
import struct
from pathlib import Path

import numpy as np

MAGIC = b"IHDS"
HEADER_LEN = 64
OBS_LEN = 128
SCHEMA = 0x00050001
KIND_STRIDES = {1: 152, 2: 136, 3: 352, 4: 1280}
KIND_NAMES = {1: "belief", 2: "value", 3: "play", 4: "pass"}
RULES_IDS = {1: "cardgames100", 2: "playok75", 3: "playok75_wta"}

# Card helpers mirroring src/core/card.rs: id = 13*suit + rank, suits C,D,S,H.
def card_suit(c: int) -> int:
    return c // 13


def card_rank(c: int) -> int:
    return c % 13


def is_penalty(c: int) -> bool:
    return c >= 39 or c == 36


def resolve_trick(leader: int, cards) -> tuple[int, int]:
    lead = card_suit(cards[0])
    best_off, best_rank, pts = 0, card_rank(cards[0]), 0
    for i, c in enumerate(cards):
        pts += 1 if c >= 39 else (13 if c == 36 else 0)
        if card_suit(c) == lead and card_rank(c) > best_rank:
            best_rank = card_rank(c)
            best_off = i
    return (leader + best_off) % 4, pts


def legal_mask(own_hand_bits: int, played_cards, trick_idx: int, hearts_broken: bool, playok=False) -> int:
    """Mirror src/core/rules.rs::legal_moves for the focal player."""
    hand = [c for c in range(52) if (own_hand_bits >> c) & 1]
    if not played_cards:
        trick_len = 0
    else:
        trick_len = len(played_cards) % 4
    if trick_len == 0:
        if trick_idx == 0:
            return (1 << 0) if 0 in hand else 0  # must lead 2C
        if hearts_broken:
            legal = hand
        else:
            non_hearts = [c for c in hand if c < 39]
            legal = non_hearts if any(c != 36 or not playok for c in non_hearts) else hand
    else:
        lead = card_suit(played_cards[-(trick_len)])
        follow = [c for c in hand if card_suit(c) == lead]
        if follow:
            legal = follow
        elif trick_idx == 0:
            non_pts = [c for c in hand if not is_penalty(c)]
            legal = non_pts if non_pts else hand
        else:
            legal = hand
    mask = 0
    for c in legal:
        mask |= 1 << c
    return mask


class ShardError(ValueError):
    pass


def parse_header(raw: bytes) -> dict:
    if len(raw) < HEADER_LEN:
        raise ShardError("shard shorter than 64-byte header")
    magic = raw[0:4]
    version, kind, endian = struct.unpack_from("<H B", raw, 4)[0], raw[6], raw[7]
    schema, rules_id, stride, generation = struct.unpack_from("<IIII", raw, 8)
    records, run_seed = struct.unpack_from("<QQ", raw, 24)
    digest = raw[40:56]
    crc, reserved = struct.unpack_from("<II", raw, 56)
    hdr = dict(
        magic=magic, version=version, kind=kind, endian=endian, schema=schema,
        rules_id=rules_id, stride=stride, generation=generation,
        records=records, run_seed=run_seed, teacher_digest=digest,
        payload_crc32=crc, reserved=reserved,
    )
    if magic != MAGIC:
        raise ShardError(f"bad magic {magic!r}")
    if version != 1:
        raise ShardError(f"bad version {version}")
    if endian != 1:
        raise ShardError(f"bad endian {endian}")
    if schema != SCHEMA:
        raise ShardError(f"bad schema {schema:#x}")
    if kind not in KIND_STRIDES:
        raise ShardError(f"bad kind {kind}")
    if stride != KIND_STRIDES[kind]:
        raise ShardError(f"stride {stride} != expected {KIND_STRIDES[kind]} for kind {kind}")
    if rules_id not in RULES_IDS:
        raise ShardError(f"bad rules_id {rules_id}")
    if reserved != 0:
        raise ShardError("reserved header field must be 0")
    return hdr


def load_shard(path):
    """Return (header dict, memmap uint8 array reshaped (-1, stride))."""
    path = Path(path)
    raw_len = path.stat().st_size
    if raw_len < HEADER_LEN:
        raise ShardError(f"{path}: too small")
    with open(path, "rb") as f:
        hdr = parse_header(f.read(HEADER_LEN))
    expected = HEADER_LEN + hdr["records"] * hdr["stride"]
    if raw_len != expected:
        raise ShardError(f"{path}: file size {raw_len} != 64+records*stride={expected}")
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=HEADER_LEN)
    payload = np.asarray(mm)
    crc = binascii.crc32(payload.tobytes()) & 0xFFFFFFFF
    if crc != hdr["payload_crc32"]:
        raise ShardError(f"{path}: CRC mismatch stored={hdr['payload_crc32']:#x} actual={crc:#x}")
    records = payload.reshape(-1, hdr["stride"]) if hdr["records"] else payload.reshape(0, hdr["stride"])
    return hdr, records


def replay_record(rec: np.ndarray, hdr: dict, pairwise_qs_breaks=False) -> None:
    """Cross-check one 128-byte observation by public replay."""
    if len(rec) < OBS_LEN:
        raise ShardError("record shorter than observation")
    playok = hdr["rules_id"] == 3 or (hdr["rules_id"] == 2 and pairwise_qs_breaks)
    obs = rec[:OBS_LEN]
    family, hand_idx = struct.unpack_from("<QI", obs, 0)
    phase, pov, pass_dir, flags = obs[12], obs[13], obs[14], obs[15]
    if phase not in (0, 1):
        raise ShardError(f"bad phase {phase}")
    if pov > 3 or pass_dir > 3:
        raise ShardError("bad pov/pass_dir")
    scores = struct.unpack_from("<hhhh", obs, 16)
    target, opening_rel, L = struct.unpack_from("<HBB", obs, 24)
    if target == 0:
        raise ShardError("target must be non-zero")
    void_rel = list(obs[28:32])
    penalty_rel = obs[32]
    if obs[33:40].tobytes() != b"\x00" * 7:
        raise ShardError("bytes 33..40 must be zero")
    if obs[116:128].tobytes() != b"\x00" * 12:
        raise ShardError("bytes 116..128 must be zero")
    own_hand, out_set, in_set = struct.unpack_from("<QQQ", obs, 40)
    played_raw = list(obs[64:116])
    played = [c for c in played_raw if c != 255]
    pad = played_raw[len(played):]
    if any(c != 255 for c in pad):
        raise ShardError("play history must be 255-padded contiguously")
    if len(played) != L:
        raise ShardError(f"L={L} != played count {len(played)}")
    if len(set(played)) != len(played) or any(c >= 52 for c in played):
        raise ShardError("played cards must be unique card ids")
    # Hand size: own hand popcount vs own played count.
    own_played = 0
    # Replay to get actors + derived public state.
    void = [0, 0, 0, 0]
    penalty = [False] * 4
    hearts_broken = False
    trick_idx = 0
    derived_trick_idx = 0
    derived_hearts = False
    if phase == 0:
        if L != 0 or opening_rel != 255:
            raise ShardError("pass rows: L must be 0 and opening leader 255")
        if any(void_rel) or penalty_rel != 0:
            raise ShardError("pass rows: voids/penalty flags must be zero")
        if bin(own_hand).count("1") != 13:
            raise ShardError("pass rows: own hand must have 13 cards")
        if (flags & 0b11) != 0:
            raise ShardError("pass rows: both pass-availability flags must be 0")
    else:
        if opening_rel > 3:
            raise ShardError("play rows: opening leader must be a relative seat")
        # Actors: clockwise from opening leader; winners lead next tricks.
        leader_rel = opening_rel
        i = 0
        trick: list[int] = []
        trick_leader_rel = leader_rel
        while i < len(played):
            actor_rel = (trick_leader_rel + len(trick)) % 4
            c = played[i]
            if actor_rel == 0:
                own_played += 1
            if trick:
                lead = card_suit(trick[0])
                if card_suit(c) != lead:
                    void[actor_rel] |= 1 << lead
                    if trick_idx == 0 and is_penalty(c):
                        penalty[actor_rel] = True
            elif trick_idx >= 1 and not hearts_broken and c >= 39:
                void[actor_rel] |= 3 if playok else 7
                if playok:
                    penalty[actor_rel] = True
            if c >= 39 or (playok and c == 36):
                hearts_broken = True
            trick.append(c)
            i += 1
            if len(trick) == 4:
                winner_rel, _pts = resolve_trick(trick_leader_rel, trick)
                trick = []
                trick_leader_rel = winner_rel
                trick_idx += 1
        if void != void_rel:
            raise ShardError(f"void mismatch derived={void} stored={void_rel}")
        pen = sum((1 << r) for r in range(4) if penalty[r])
        if pen != penalty_rel:
            raise ShardError(f"penalty-flag mismatch derived={pen} stored={penalty_rel}")
        derived_trick_idx = trick_idx
        derived_hearts = hearts_broken
        # Remaining hand size for focal: 13 - own played count.
        if bin(own_hand).count("1") != 13 - own_played:
            raise ShardError("own hand size inconsistent with own played count")
        # Opponent hand sizes are implied: every seat started at 13 post-pass.
        # (No stored opponent sizes exist; this is the cross-checkable part.)
    # Label suffix structural checks.
    kind = hdr["kind"]
    suffix = rec[OBS_LEN:]
    if kind == 1:
        if len(suffix) != 24:
            raise ShardError("belief suffix must be u64[3]")
    elif kind == 2:
        if len(suffix) != 8 or suffix[5:8].tobytes() != b"\x00" * 3:
            raise ShardError("value suffix layout bad")
        if sum(suffix[0:4]) > 13:
            raise ShardError("value: hearts sum > 13")
    elif kind == 3:
        if len(suffix) != 224:
            raise ShardError("play suffix length bad")
        mask = struct.unpack_from("<Q", suffix, 0)[0]
        expected_mask = legal_mask(own_hand, played, derived_trick_idx, derived_hearts, playok)
        if mask != expected_mask:
            raise ShardError(f"play: legal mask mismatch stored={mask:#x} derived={expected_mask:#x}")
        n_worlds = struct.unpack_from("<H", suffix, 8)[0]
        if n_worlds == 0:
            raise ShardError("play: equal world count must be > 0")
        utils = np.frombuffer(suffix[12:12 + 52 * 4], dtype="<f4")
        for c in range(52):
            if not (mask >> c) & 1 and utils[c] != 0.0:
                raise ShardError("play: illegal utility entries must be 0.0")
            if not np.isfinite(utils[c]) or not (0.0 <= utils[c] <= 1.0):
                raise ShardError("play: utilities must be U01 in [0,1]")
    elif kind == 4:
        if len(suffix) != 1152:
            raise ShardError("pass suffix length bad")
        n_worlds = struct.unpack_from("<H", suffix, 0)[0]
        if n_worlds == 0:
            raise ShardError("pass: equal world count must be > 0")
        utils = np.frombuffer(suffix[4:4 + 286 * 4], dtype="<f4")
        if not np.all(np.isfinite(utils)) or np.any(utils < 0) or np.any(utils > 1):
            raise ShardError("pass: utilities must be U01 in [0,1]")


def validate_directory(directory, pairwise_qs_breaks=False) -> dict:
    """Validate every .bin shard in *directory*; return summary stats."""
    directory = Path(directory)
    shards = sorted(directory.glob("*.bin"))
    if not shards:
        raise ShardError(f"no .bin shards in {directory}")
    total = 0
    by_kind: dict[str, int] = {}
    for p in shards:
        hdr, records = load_shard(p)
        for rec in records:
            replay_record(np.asarray(rec), hdr, pairwise_qs_breaks)
        total += hdr["records"]
        by_kind[KIND_NAMES[hdr["kind"]]] = by_kind.get(KIND_NAMES[hdr["kind"]], 0) + hdr["records"]
    return {"shards": len(shards), "records": total, "by_kind": by_kind}


def family_split(family_id: int, master_seed: int = 0) -> str:
    """Deterministic family-hash 90/5/5 split (no family crosses splits)."""
    h = hashlib.sha256(f"{master_seed}:{family_id}".encode()).digest()
    v = int.from_bytes(h[:8], "little") % 10000
    if v < 9000:
        return "train"
    if v < 9500:
        return "val"
    return "test"


def split_indices(family_ids, master_seed: int = 0) -> dict:
    out = {"train": [], "val": [], "test": []}
    for i, fam in enumerate(family_ids):
        out[family_split(int(fam), master_seed)].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def load_all(directory):
    """Load all shards; return list of (header, records memmap)."""
    directory = Path(directory)
    return [load_shard(p) for p in sorted(directory.glob("*.bin"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate IHDS shards")
    parser.add_argument("directory")
    parser.add_argument("--pairwise-qs-breaks", action="store_true",
                        help="Replay newer rules-2 records with PlayOK queen rules")
    args = parser.parse_args()
    summary = validate_directory(args.directory, args.pairwise_qs_breaks)
    print(f"OK shards={summary['shards']} records={summary['records']} by_kind={summary['by_kind']}")
