#!/usr/bin/env python3
"""IronHeart Human Data Pipeline — Merge, Deduplicate, Leakage-Guard & Export.

Combines real PlayOK human Hearts hands from:
  - Live bot logs (`ml/data/live_hands.jsonl`, `/tmp/live_hands_all.jsonl`, `logs/*/live_hands.jsonl`)
  - Passive spectator logs (`ml/data/playok_spectated_hands.jsonl`)
  - Any additional PlayOK JSONL logs passed via `--input`

Guarantees:
  1. Exact 13-trick, 52-card PlayOK Hearts legality verification (`qs_breaks_hearts=True`,
     standard Hearts only — excludes Jack-of-Diamonds `-10` tables).
  2. Canonical rotation-invariant deduplication by `hand_uid = sha1(bytes(play_cards))[:16]`
     (byte-for-byte identical to `ml/playok_wild_eval.py`). If a hand appears in both live
     bot logs and spectator logs, keeps the richer live-bot record (which includes seat-0
     pass clues) and avoids double-counting.
  3. STRICT ZERO LEAKAGE against the locked 114-hand PlayOK validation split
     (`ml/playok_wild_eval.py --split val --split-seed 42 --split-val-frac 0.20`):
       - Persists & loads the exact locked validation UIDs (`ml/data/locked_playok_val_uids.json`).
       - Excludes every locked val UID AND every future hash-val UID (`sha256("42:" + uid) < 0.20`)
         from all training shards (`human_hands_train.jsonl` and `.pt` train split).
       - Verifies `set(train_uids) & locked_val_uids == set()` via hard assertions.
  4. Exports:
       - `ml/data/locked_playok_val_uids.json`: permanent manifest of locked val UIDs
       - `ml/data/human_hands_train.jsonl`: clean zero-leakage merged training hands JSONL
       - `ml/data/human_play_v4_bundle.pt`: `HumanMetaBundle`-compatible `.pt` shard for
         `HumanPlayNet` (`ml/human_meta.py`) and `V4` (`ml/arch_v4_transformer.py`)
       - `ml/data/human_data_stats.json`: complete dataset & Elo distribution report

Usage:
    ml/.venv/bin/python ml/human_data_pipeline.py
    ml/.venv/bin/python ml/human_data_pipeline.py \
        --input ml/data/live_hands.jsonl \
        --input ml/data/playok_spectated_hands.jsonl \
        --input /tmp/live_hands_all.jsonl \
        --out-bundle ml/data/human_play_v4_bundle.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from gpu_belief_dp import QS_INDEX
from gpu_env import (
    TWO_CLUBS_INDEX,
    _EnvTables,
    encode_play_obs_gpu,
    legal_mask_gpu,
    pack_tactical_bits_core,
    step_gpu,
)
from human_meta import fit_empirical_human_pass_model
from playok_wild_eval import (
    CleanPlayOKHand,
    HumanPassSample,
    INT_TO_PASS_DIR,
    PASS_DIR_TO_INT,
    RECIP_REL_OF_DIR,
    build_playok_batch_state,
    card_str,
    load_clean_playok_hands,
    parse_card,
)


DEFAULT_VAL_SEED = 42
DEFAULT_VAL_FRAC = 0.20
DEFAULT_BOT_USERNAMES = frozenset({"nickitak"})


def is_hash_val_uid(hand_uid: str, val_frac: float = DEFAULT_VAL_FRAC, seed: int = DEFAULT_VAL_SEED) -> bool:
    """Exact deterministic split predicate matching `ml/playok_wild_eval.py --split val`."""
    h = hashlib.sha256(f"{seed}:{hand_uid}".encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "little") / float(1 << 64)) < val_frac


@dataclass
class UnifiedHumanHand:
    """Normalized, strictly validated 13-trick PlayOK hand from live-bot OR passive spectator."""

    clean: CleanPlayOKHand
    source_kind: str  # "live_bot" | "spectator"
    source_file: str
    is_rated: bool
    room_name: str
    time_control_min: int | None
    seat_usernames: tuple[str, str, str, str]
    seat_ratings: tuple[int | None, int | None, int | None, int | None]
    seat_is_guest: tuple[bool, bool, bool, bool]
    seat_is_human: tuple[bool, bool, bool, bool]
    has_exact_s0_pass: bool
    raw_record: dict[str, Any]


def _validate_and_normalize_record(
    rec: dict[str, Any],
    source_file: str,
    bot_usernames: frozenset[str],
    audit: Counter,
) -> UnifiedHumanHand | None:
    if not isinstance(rec, dict):
        audit["bad_json"] += 1
        return None

    # Exclude Jack-of-Diamonds (-10) variant hands strictly
    if bool(rec.get("jack_minus_10")):
        audit["jack_minus_10_skipped"] += 1
        return None
    desc = str(rec.get("table_desc") or "")
    if desc and (", J" in desc or desc.strip() == "J"):
        audit["jack_minus_10_skipped"] += 1
        return None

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

    is_spectator = (
        rec.get("schema") == "playok_spectated_v1"
        or rec.get("source") == "playok_spectator"
        or ("players" in rec and "opponents" not in rec)
    )
    source_kind = "spectator" if is_spectator else "live_bot"

    # Reconstruct all 52 plays & 4 post-pass hands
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

    # Validate exact PlayOK Hearts legality across all 52 plays (qs_breaks_hearts=True)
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

    # Validate pass info (mandatory for live_bot non-hold; absent for spectator)
    passed_out_s0: tuple[int, ...] = ()
    received_s0: tuple[int, ...] = ()
    init_s0: tuple[int, ...] | None = None
    has_exact_s0_pass = pass_dir == 3

    if not is_spectator:
        raw_pph = rec.get("post_pass_hand") or []
        if len(raw_pph) == 13:
            pph = [parse_card(c) for c in raw_pph]
            if any(c is None for c in pph) or set(pph) != seat_sets[0]:
                audit["pph_mismatch"] += 1
                return None

        if pass_dir != 3:
            raw_po = rec.get("passed_out") or []
            raw_rc = rec.get("received") or []
            po = [parse_card(c) for c in raw_po]
            rc = [parse_card(c) for c in raw_rc]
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
            has_exact_s0_pass = True

        raw_init = rec.get("initial_hand") or []
        if len(raw_init) == 13:
            pi = [parse_card(c) for c in raw_init]
            if all(c is not None for c in pi) and len(set(pi)) == 13:
                init_set = {int(c) for c in pi}
                if pass_dir == 3 and init_set == seat_sets[0]:
                    init_s0 = tuple(sorted(init_set))
                elif pass_dir != 3 and (init_set - set(passed_out_s0)) | set(received_s0) == seat_sets[0]:
                    init_s0 = tuple(sorted(init_set))
    else:
        # Cross-check optional logged post_pass_hands on spectator records
        raw_pphs = rec.get("post_pass_hands")
        if isinstance(raw_pphs, list) and len(raw_pphs) == 4:
            for s in range(4):
                pph = [parse_card(c) for c in raw_pphs[s]]
                if len(pph) != 13 or any(c is None for c in pph) or set(pph) != seat_sets[s]:
                    audit["pph_mismatch"] += 1
                    return None

    # Extract per-seat usernames, ratings, guest flags, and human flags
    usernames = ["", "", "", ""]
    ratings: list[int | None] = [None, None, None, None]
    is_guest = [False, False, False, False]
    is_human = [True, True, True, True]

    if is_spectator:
        for p in rec.get("players") or []:
            if not isinstance(p, dict):
                continue
            s = p.get("seat")
            if s not in (0, 1, 2, 3):
                continue
            uname = str(p.get("username") or "").strip()
            usernames[s] = uname
            rv = p.get("rating")
            if isinstance(rv, int) and 500 <= rv <= 3500:
                ratings[s] = rv
            is_guest[s] = bool(p.get("is_guest", False))
            if uname.lower() in bot_usernames:
                is_human[s] = False
        is_rated = bool(rec.get("is_rated", "(x)" not in desc))
    else:
        my_u = str(rec.get("my_username") or "nickitak").strip()
        usernames[0] = my_u
        my_r = rec.get("my_rating")
        if isinstance(my_r, int) and 500 <= my_r <= 3500:
            ratings[0] = my_r
        is_guest[0] = False
        is_human[0] = False  # Seat 0 in live_hands.jsonl is IronHeart bot!
        for o in rec.get("opponents") or []:
            if not isinstance(o, dict):
                continue
            s = o.get("seat")
            if s not in (1, 2, 3):
                continue
            uname = str(o.get("username") or "").strip()
            usernames[s] = uname
            rv = o.get("rating")
            if isinstance(rv, int) and 500 <= rv <= 3500:
                ratings[s] = rv
            is_guest[s] = bool(o.get("is_guest", False))
            if uname.lower() in bot_usernames:
                is_human[s] = False
        is_rated = "(x)" not in desc

    opp_r = (ratings[1], ratings[2], ratings[3])
    valid_r = [r for r in ratings if r is not None]
    mean_r = (sum(valid_r) / len(valid_r)) if valid_r else None

    obj = str(rec.get("objective") or "winner_take_all")
    rules_id = 3 if obj == "winner_take_all" else 2
    sig = hashlib.sha1(bytes(play_cards)).hexdigest()[:16]

    clean = CleanPlayOKHand(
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
        opp_ratings=opp_r,
        mean_opp_rating=mean_r,
    )

    tc = rec.get("time_control_min")
    return UnifiedHumanHand(
        clean=clean,
        source_kind=source_kind,
        source_file=source_file,
        is_rated=is_rated,
        room_name=str(rec.get("room_name") or ""),
        time_control_min=int(tc) if isinstance(tc, int) else None,
        seat_usernames=(usernames[0], usernames[1], usernames[2], usernames[3]),
        seat_ratings=(ratings[0], ratings[1], ratings[2], ratings[3]),
        seat_is_guest=(is_guest[0], is_guest[1], is_guest[2], is_guest[3]),
        seat_is_human=(is_human[0], is_human[1], is_human[2], is_human[3]),
        has_exact_s0_pass=has_exact_s0_pass,
        raw_record=rec,
    )


def load_or_build_locked_val_uids(
    val_source_path: Path | None,
    manifest_path: Path,
    seed: int = DEFAULT_VAL_SEED,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> set[str]:
    """Load permanent locked validation UIDs, or compute & persist them from `val_source_path`."""
    locked: set[str] = set()
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        locked.update(str(u) for u in (data.get("val_uids") or data.get("locked_val_uids") or []))

    if val_source_path and val_source_path.is_file():
        hands, _, _ = load_clean_playok_hands(val_source_path)
        computed = {h.hand_uid for h in hands if is_hash_val_uid(h.hand_uid, val_frac=val_frac, seed=seed)}
        if computed:
            locked.update(computed)
            prev_n = len(data.get("val_uids") or data.get("locked_val_uids") or []) if manifest_path.is_file() else 0
            if not manifest_path.is_file() or len(locked) > prev_n:
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest = {
                    "description": "Locked PlayOK In-The-Wild validation hand UIDs (strictly excluded from all training shards)",
                    "source": str(val_source_path),
                    "split_seed": seed,
                    "split_val_frac": val_frac,
                    "n_val_uids": len(locked),
                    "val_uids": sorted(locked),
                }
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return locked


def _extract_pass_sample_if_nonval(
    rec: dict[str, Any],
    hand_uid: str | None,
    locked_val_uids: set[str],
    exclude_hash_val: bool,
    seed: int,
    val_frac: float,
    seen_pass_sigs: set[tuple],
) -> HumanPassSample | None:
    if hand_uid is not None:
        if hand_uid in locked_val_uids:
            return None
        if exclude_hash_val and is_hash_val_uid(hand_uid, val_frac=val_frac, seed=seed):
            return None
    pdir_str = rec.get("pass_dir")
    if pdir_str not in ("left", "right", "across"):
        return None
    raw_rc = rec.get("received") or []
    rc = [parse_card(c) for c in raw_rc]
    if len(rc) != 3 or any(c is None for c in rc) or len(set(rc)) != 3:
        return None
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
    if ts_key in seen_pass_sigs:
        return None
    seen_pass_sigs.add(ts_key)
    return HumanPassSample(
        pass_dir=pdir_i,
        received=(rc_t[0], rc_t[1], rc_t[2]),
        passed_out=(po_t[0], po_t[1], po_t[2]) if po_t else None,
        initial_hand_s0=ih_t,
        start_match_scores=scores_t,
        target_score=int(rec.get("target_score") or 75),
        sender_rating=sender_rating,
        from_complete=len(rec.get("completed_tricks") or []) == 13,
    )


def merge_human_logs(
    input_paths: list[Path],
    locked_val_uids: set[str],
    bot_usernames: frozenset[str] = DEFAULT_BOT_USERNAMES,
    exclude_hash_val: bool = True,
    seed: int = DEFAULT_VAL_SEED,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> tuple[list[UnifiedHumanHand], list[HumanPassSample], dict[str, Any]]:
    """Read, validate, deduplicate, and audit all PlayOK human logs."""
    by_uid: dict[str, UnifiedHumanHand] = {}
    pass_samples_train: list[HumanPassSample] = []
    seen_pass_sigs: set[tuple] = set()
    audit: Counter = Counter()
    per_file_stats: dict[str, dict[str, int]] = {}

    for p in input_paths:
        if not p.is_file():
            continue
        f_audit: Counter = Counter()
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                audit["total_lines"] += 1
                f_audit["total_lines"] += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    audit["bad_json"] += 1
                    f_audit["bad_json"] += 1
                    continue

                uh = _validate_and_normalize_record(rec, str(p), bot_usernames, f_audit)
                if uh is None:
                    continue

                uid = uh.clean.hand_uid
                # Collect non-val human received passes (only from live_bot records)
                if uh.source_kind == "live_bot":
                    ps = _extract_pass_sample_if_nonval(
                        rec, uid, locked_val_uids, exclude_hash_val, seed, val_frac, seen_pass_sigs
                    )
                    if ps is not None:
                        pass_samples_train.append(ps)

                if uid in by_uid:
                    prev = by_uid[uid]
                    # Prefer live_bot over spectator if same exact hand was both played & spectated
                    if prev.source_kind == "spectator" and uh.source_kind == "live_bot":
                        by_uid[uid] = uh
                        audit["dup_upgraded_to_live_bot"] += 1
                    else:
                        audit["dup_hand_skipped"] += 1
                        f_audit["dup_hand_skipped"] += 1
                else:
                    by_uid[uid] = uh
                    f_audit["unique_added"] += 1

        for k, v in f_audit.items():
            if k not in ("total_lines", "dup_hand_skipped", "unique_added"):
                audit[k] += v
        per_file_stats[str(p)] = dict(f_audit)

    all_hands = list(by_uid.values())
    audit["total_unique_clean"] = len(all_hands)
    return all_hands, pass_samples_train, {"audit": dict(audit), "per_file": per_file_stats}


def compute_dataset_stats(
    all_hands: list[UnifiedHumanHand],
    locked_val_uids: set[str],
    exclude_hash_val: bool = True,
    seed: int = DEFAULT_VAL_SEED,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> dict[str, Any]:
    """Compute rich summary statistics: source mix, unique players, Elo distribution, split counts."""
    src_counts = Counter(h.source_kind for h in all_hands)
    pass_dir_counts = Counter(INT_TO_PASS_DIR[h.clean.pass_dir] for h in all_hands)
    target_counts = Counter(h.clean.target_score for h in all_hands)
    rated_hand_counts = Counter("rated" if h.is_rated else "unrated" for h in all_hands)

    n_locked_val = 0
    n_hash_val_extra = 0
    n_train = 0
    human_ratings: list[int] = []
    human_ratings_train: list[int] = []
    unique_human_players: set[str] = set()
    unique_rated_players: set[str] = set()
    unique_guest_players: set[str] = set()
    seat_type_counts: Counter = Counter()
    human_play_turns_train = 0
    human_play_turns_val = 0
    train_uids: set[str] = set()

    # Spectated GM table summary
    n_spec_hands = 0
    n_spec_ge1700_any = 0
    n_spec_ge1700_avg = 0
    n_spec_ge1850_any = 0
    n_spec_ge1850_avg = 0
    n_spec_ge1950_any = 0
    n_spec_ge1400_any = 0
    spec_players: set[str] = set()
    spec_ratings: list[int] = []

    for h in all_hands:
        uid = h.clean.hand_uid
        is_locked = uid in locked_val_uids
        is_val = is_locked or (exclude_hash_val and is_hash_val_uid(uid, val_frac=val_frac, seed=seed))
        if is_locked:
            n_locked_val += 1
        elif is_val:
            n_hash_val_extra += 1
        else:
            n_train += 1
            train_uids.add(uid)

        n_human_seats = sum(1 for x in h.seat_is_human if x)
        if is_val:
            human_play_turns_val += n_human_seats * 12
        else:
            human_play_turns_train += n_human_seats * 12

        if h.source_kind == "spectator":
            n_spec_hands += 1
            hand_r = [r for s, r in enumerate(h.seat_ratings) if h.seat_is_human[s] and r is not None]
            for s in range(4):
                if h.seat_is_human[s] and h.seat_usernames[s]:
                    spec_players.add(h.seat_usernames[s])
            if hand_r:
                spec_ratings.extend(hand_r)
                avg_r = sum(hand_r) / len(hand_r)
                max_r = max(hand_r)
                if max_r >= 1700:
                    n_spec_ge1700_any += 1
                if avg_r >= 1700.0:
                    n_spec_ge1700_avg += 1
                if max_r >= 1850:
                    n_spec_ge1850_any += 1
                if avg_r >= 1850.0:
                    n_spec_ge1850_avg += 1
                if max_r >= 1950:
                    n_spec_ge1950_any += 1
                if max_r >= 1400:
                    n_spec_ge1400_any += 1

        for s in range(4):
            if not h.seat_is_human[s]:
                seat_type_counts["bot_seat"] += 1
                continue
            uname = h.seat_usernames[s]
            r = h.seat_ratings[s]
            g = h.seat_is_guest[s]
            if uname:
                unique_human_players.add(uname)
            if g:
                seat_type_counts["guest_human_seat"] += 1
                if uname:
                    unique_guest_players.add(uname)
            elif r is not None:
                seat_type_counts["rated_human_seat"] += 1
                human_ratings.append(r)
                if not is_val:
                    human_ratings_train.append(r)
                if uname:
                    unique_rated_players.add(uname)
            else:
                seat_type_counts["unrated_or_unknown_human_seat"] += 1

    val_overlap = len(train_uids & locked_val_uids)
    elo_stats: dict[str, Any] = {
        "n_rated_seats": len(human_ratings),
        "n_rated_seats_train": len(human_ratings_train),
        "n_gm_seats_ge1700": 0,
        "n_gm_seats_ge1700_train": 0,
        "n_gm_seats_ge1850": 0,
        "n_gm_seats_ge1850_train": 0,
        "n_gm_seats_ge1950": 0,
        "n_gm_seats_ge1950_train": 0,
    }
    if human_ratings:
        arr = np.asarray(human_ratings, dtype=np.float64)
        arr_tr = np.asarray(human_ratings_train, dtype=np.float64) if human_ratings_train else np.empty((0,), dtype=np.float64)
        elo_stats.update(
            {
                "n_gm_seats_ge1700": int((arr >= 1700).sum()),
                "n_gm_seats_ge1700_train": int((arr_tr >= 1700).sum()),
                "n_gm_seats_ge1850": int((arr >= 1850).sum()),
                "n_gm_seats_ge1850_train": int((arr_tr >= 1850).sum()),
                "n_gm_seats_ge1950": int((arr >= 1950).sum()),
                "n_gm_seats_ge1950_train": int((arr_tr >= 1950).sum()),
                "min": int(arr.min()),
                "p10": round(float(np.percentile(arr, 10)), 1),
                "p25": round(float(np.percentile(arr, 25)), 1),
                "median": round(float(np.percentile(arr, 50)), 1),
                "mean": round(float(arr.mean()), 1),
                "p75": round(float(np.percentile(arr, 75)), 1),
                "p90": round(float(np.percentile(arr, 90)), 1),
                "max": int(arr.max()),
                "buckets": {
                    "<1100": int((arr < 1100).sum()),
                    "1100-1249": int(((arr >= 1100) & (arr < 1250)).sum()),
                    "1250-1399": int(((arr >= 1250) & (arr < 1400)).sum()),
                    "1400-1549": int(((arr >= 1400) & (arr < 1550)).sum()),
                    "1550-1699": int(((arr >= 1550) & (arr < 1700)).sum()),
                    "1550+": int((arr >= 1550).sum()),
                    "1700+": int((arr >= 1700).sum()),
                    "1850+": int((arr >= 1850).sum()),
                    "1950+": int((arr >= 1950).sum()),
                },
            }
        )

    spectated_summary: dict[str, Any] = {
        "n_spectated_hands": n_spec_hands,
        "n_spectated_ge1700_any_seat": n_spec_ge1700_any,
        "n_spectated_ge1700_table_avg": n_spec_ge1700_avg,
        "n_spectated_ge1850_any_seat": n_spec_ge1850_any,
        "n_spectated_ge1850_table_avg": n_spec_ge1850_avg,
        "n_spectated_ge1950_any_seat": n_spec_ge1950_any,
        "n_spectated_ge1400_any_seat": n_spec_ge1400_any,
        "n_unique_spectated_players": len(spec_players),
        "mean_spectated_seat_elo": round(sum(spec_ratings) / len(spec_ratings), 1) if spec_ratings else None,
        "max_spectated_seat_elo": max(spec_ratings) if spec_ratings else None,
    }

    return {
        "n_total_unique_clean_hands": len(all_hands),
        "n_train_hands": n_train,
        "n_locked_val_hands": n_locked_val,
        "n_extra_hash_val_hands": n_hash_val_extra,
        "n_total_val_hands": n_locked_val + n_hash_val_extra,
        "train_val_overlap": val_overlap,
        "by_source": dict(src_counts),
        "by_rated": dict(rated_hand_counts),
        "by_pass_dir": dict(pass_dir_counts),
        "by_target_score": {str(k): v for k, v in sorted(target_counts.items())},
        "unique_human_players": len(unique_human_players),
        "unique_rated_human_players": len(unique_rated_players),
        "unique_guest_human_players": len(unique_guest_players),
        "seat_breakdown": dict(seat_type_counts),
        "human_play_turns_t0_11_train": human_play_turns_train,
        "human_play_turns_t0_11_val": human_play_turns_val,
        "elo_distribution": elo_stats,
        "spectated_summary": spectated_summary,
    }


def export_training_shards(
    all_hands: list[UnifiedHumanHand],
    pass_samples_train: list[HumanPassSample],
    locked_val_uids: set[str],
    out_train_jsonl: Path,
    out_bundle_pt: Path,
    exclude_hash_val: bool = True,
    seed: int = DEFAULT_VAL_SEED,
    val_frac: float = DEFAULT_VAL_FRAC,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Export zero-leakage merged training JSONL and `HumanMetaBundle` + V4 `.pt` shard."""
    t0 = time.time()
    if not all_hands:
        raise RuntimeError("No valid PlayOK hands available to export")

    N = len(all_hands)
    is_locked_arr = [h.clean.hand_uid in locked_val_uids for h in all_hands]
    is_val_arr = [
        is_locked or (exclude_hash_val and is_hash_val_uid(h.clean.hand_uid, val_frac=val_frac, seed=seed))
        for h, is_locked in zip(all_hands, is_locked_arr)
    ]

    # STRICT ZERO-LEAKAGE ASSERTION
    train_uids = {h.clean.hand_uid for h, iv in zip(all_hands, is_val_arr) if not iv}
    overlap = train_uids & locked_val_uids
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} locked val UIDs in train!"

    # 1. Write clean zero-leakage merged training JSONL
    out_train_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_jsonl_written = 0
    with open(out_train_jsonl, "w", encoding="utf-8") as fh:
        for h, iv in zip(all_hands, is_val_arr):
            if iv:
                continue
            out_rec = {
                "schema": "ironheart_human_v1",
                "hand_uid": h.clean.hand_uid,
                "source_kind": h.source_kind,
                "is_rated": h.is_rated,
                "room_name": h.room_name,
                "time_control_min": h.time_control_min,
                "target_score": h.clean.target_score,
                "objective": h.clean.objective,
                "pass_dir": INT_TO_PASS_DIR[h.clean.pass_dir],
                "start_match_scores": list(h.clean.start_match_scores),
                "players": [
                    {
                        "seat": s,
                        "username": h.seat_usernames[s],
                        "rating": h.seat_ratings[s],
                        "is_guest": h.seat_is_guest[s],
                        "is_human": h.seat_is_human[s],
                    }
                    for s in range(4)
                ],
                "post_pass_hands": [[card_str(c) for c in h.clean.post_pass_hands[s]] for s in range(4)],
                "passed_out_s0": [card_str(c) for c in h.clean.passed_out_s0],
                "received_s0": [card_str(c) for c in h.clean.received_s0],
                "completed_tricks": [
                    {
                        "leader": int(h.clean.play_actors[ti * 4]),
                        "cards": [card_str(h.clean.play_cards[ti * 4 + pos]) for pos in range(4)],
                    }
                    for ti in range(13)
                ],
                "final_hearts": list(h.clean.final_hearts),
                "final_queen_captor": int(h.clean.final_queen_captor),
                "final_raw_points": list(h.clean.final_raw_points),
            }
            fh.write(json.dumps(out_rec) + "\n")
            n_jsonl_written += 1

    # 2. Vectorized replay -> compact `.pt` bundle compatible with HumanMetaBundle + V4
    clean_hands = [h.clean for h in all_hands]
    state, play_cards, final_hearts, final_queen = build_playok_batch_state(clean_hands, device, rules_id=3)
    tb = _EnvTables.get(device)
    hold_mask = state.pass_dir == 3

    hand_is_val = torch.tensor(is_val_arr, device=device, dtype=torch.bool)
    hand_is_locked_val = torch.tensor(is_locked_arr, device=device, dtype=torch.bool)
    hand_is_spectated = torch.tensor([h.source_kind == "spectator" for h in all_hands], device=device, dtype=torch.bool)
    hand_has_exact_s0_pass = torch.tensor([h.has_exact_s0_pass for h in all_hands], device=device, dtype=torch.bool)

    seat_is_human = torch.tensor([list(h.seat_is_human) for h in all_hands], device=device, dtype=torch.bool)
    seat_ratings = torch.tensor(
        [[-1 if r is None else int(r) for r in h.seat_ratings] for h in all_hands],
        device=device,
        dtype=torch.int16,
    )

    p_dense, p_sparse, p_tacbits, p_legal, p_act = [], [], [], [], []
    p_trick, p_pdir, p_hidx, p_rating, p_nf, p_val, p_lval, p_spec = [], [], [], [], [], [], [], []

    b_dense, b_sparse, b_owner, b_dom, b_caps = [], [], [], [], []
    b_ply, b_s0turn, b_oknown, b_qsfree, b_hidx, b_val, b_lval, b_spec = [], [], [], [], [], [], [], []

    for ply in range(48):  # tricks 0..11
        ti = ply // 4
        tl = ply % 4
        actor = state.current_actor
        act = play_cards[:, ply]
        legal = legal_mask_gpu(state)
        if not legal[state.b_idx, act].all():
            raise RuntimeError(f"Legality invariant failed during export at ply={ply}")

        d_k, s_k, _, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        d_u, s_u, _, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=False, in_known=False)

        abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
        my_hand = state.hands[state.b_idx, actor]
        unseen = (~my_hand) & (~state.played_bool)
        leg_4x13 = legal.view(N, 4, 13)
        packed = torch.cat([leg_4x13, unseen.view(N, 4, 13), my_hand.view(N, 4, 13)], dim=1).float() @ tb.pack_13x2
        leg_bits = packed[:, 0:4, 0].to(torch.int32)
        uns_bits = packed[:, 4:8, 0].to(torch.int32)
        my_suit_cnt = packed[:, 8:12, 1].to(torch.long)
        voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(N, 4, 4))
        hpts_rel = state.hand_points.gather(1, abs_of_rel)
        tac_bits = pack_tactical_bits_core(
            leg_4x13, leg_bits, uns_bits, my_suit_cnt, voids_rel, hpts_rel,
            tl, state.cur_trick_pts, state.cur_lead_suit,
            state.cur_trick_win_rank, state.cur_trick_has_qs, tb,
        ).reshape(N, 52)

        # Exact pass knowledge ONLY when: hold hand OR (live_bot seat 0 with verified pass cards)
        exact_pk = hold_mask | ((actor == 0) & hand_has_exact_s0_pass)
        d_cur = torch.where(exact_pk[:, None], d_k, d_u)
        s_cur = torch.where(exact_pk[:, None], s_k, s_u)

        # --- Belief rows (all 4 seats have exact ground-truth hidden hands!) ---
        owner_rel = torch.where(
            unseen,
            (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1),
            -1,
        ).to(torch.int8)
        c_sp = s_cur[:, :52]
        is_dom = (c_sp >= 208) & (c_sp < 572)
        dom_cur = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
        allowed = torch.stack([(dom_cur.long() & 1) != 0, (dom_cur.long() & 2) != 0, (dom_cur.long() & 4) != 0], dim=2)
        free = (owner_rel >= 0) & (allowed.sum(dim=2) >= 2)
        own_s = owner_rel.long().clamp(0, 2)
        caps = torch.stack([((own_s == j) & free).sum(dim=1) for j in range(3)], dim=1).to(torch.uint8)

        b_dense.append(d_cur.to(torch.uint8).cpu())
        b_sparse.append(s_cur.to(torch.int16).cpu())
        b_owner.append(owner_rel.cpu())
        b_dom.append(dom_cur.cpu())
        b_caps.append(caps.cpu())
        b_ply.append(torch.full((N,), ply, dtype=torch.uint8))
        b_s0turn.append(((actor == 0) & (~hand_is_spectated)).cpu())
        b_oknown.append(exact_pk.cpu())
        b_qsfree.append(free[:, QS_INDEX].cpu())
        b_hidx.append(torch.arange(N, dtype=torch.int32))
        b_val.append(hand_is_val.cpu())
        b_lval.append(hand_is_locked_val.cpu())
        b_spec.append(hand_is_spectated.cpu())

        # --- Real Human Play rows (seats 1..3 for live_bot, ALL human seats 0..3 for spectator!) ---
        m_human = seat_is_human[state.b_idx, actor]
        if m_human.any():
            idx = m_human.nonzero(as_tuple=False).ravel()
            p_dense.append(d_cur[idx].to(torch.uint8).cpu())
            p_sparse.append(s_cur[idx].to(torch.int16).cpu())
            p_tacbits.append(tac_bits[idx].cpu())
            p_legal.append(legal[idx].cpu())
            p_act.append(act[idx].to(torch.uint8).cpu())
            p_trick.append(torch.full((idx.numel(),), ti, dtype=torch.uint8))
            p_pdir.append(state.pass_dir[idx].to(torch.uint8).cpu())
            p_hidx.append(idx.to(torch.int32).cpu())
            p_rating.append(seat_ratings[idx, actor[idx]].cpu())
            p_nf.append((legal[idx].sum(dim=1) >= 2).cpu())
            p_val.append(hand_is_val[idx].cpu())
            p_lval.append(hand_is_locked_val[idx].cpu())
            p_spec.append(hand_is_spectated[idx].cpu())

        step_gpu(state, act)

    # Fit EmpiricalHumanPassModel strictly on non-val real-human passes
    pass_model_dict: dict[str, Any] = {}
    pass_fit_info: dict[str, Any] = {"n_real_passes": len(pass_samples_train)}
    if pass_samples_train:
        pass_model, pass_fit_info = fit_empirical_human_pass_model(pass_samples_train, device=device)
        pass_model_dict = pass_model.to_dict()

    play_pack = {
        "dense_208": torch.cat(p_dense, dim=0),
        "sparse_106": torch.cat(p_sparse, dim=0),
        "tac_bits_52": torch.cat(p_tacbits, dim=0),
        "legal_mask": torch.cat(p_legal, dim=0),
        "action": torch.cat(p_act, dim=0),
        "trick_idx": torch.cat(p_trick, dim=0),
        "pass_dir": torch.cat(p_pdir, dim=0),
        "hand_idx": torch.cat(p_hidx, dim=0),
        "opp_rating": torch.cat(p_rating, dim=0),
        "non_forced": torch.cat(p_nf, dim=0),
        "is_val": torch.cat(p_val, dim=0),
        "is_locked_val": torch.cat(p_lval, dim=0),
        "is_spectated": torch.cat(p_spec, dim=0),
    }
    belief_pack = {
        "dense_208": torch.cat(b_dense, dim=0),
        "sparse_106": torch.cat(b_sparse, dim=0),
        "owner": torch.cat(b_owner, dim=0),
        "dom_mask": torch.cat(b_dom, dim=0),
        "caps": torch.cat(b_caps, dim=0),
        "ply": torch.cat(b_ply, dim=0),
        "is_seat0_turn": torch.cat(b_s0turn, dim=0),
        "out_known": torch.cat(b_oknown, dim=0),
        "qs_free": torch.cat(b_qsfree, dim=0),
        "hand_idx": torch.cat(b_hidx, dim=0),
        "is_val": torch.cat(b_val, dim=0),
        "is_locked_val": torch.cat(b_lval, dim=0),
        "is_spectated": torch.cat(b_spec, dim=0),
    }
    outcomes_pack = {
        "hand_uids": [h.clean.hand_uid for h in all_hands],
        "final_hearts": final_hearts.to(torch.uint8).cpu(),
        "final_queen": final_queen.to(torch.int8).cpu(),
        "start_scores": torch.tensor([list(h.clean.start_match_scores) for h in all_hands], dtype=torch.int16),
        "target_score": torch.tensor([h.clean.target_score for h in all_hands], dtype=torch.int16),
        "is_val": hand_is_val.cpu(),
        "is_locked_val": hand_is_locked_val.cpu(),
        "is_spectated": hand_is_spectated.cpu(),
    }

    # Final double-check: zero locked val rows in train split!
    assert not (play_pack["is_locked_val"] & (~play_pack["is_val"])).any(), "Locked val leaked into play train!"
    assert not (belief_pack["is_locked_val"] & (~belief_pack["is_val"])).any(), "Locked val leaked into belief train!"

    meta = {
        "schema": "ironheart_human_bundle_v2",
        "rules_id": 3,
        "qs_breaks_hearts": True,
        "val_frac": val_frac,
        "seed": seed,
        "exclude_hash_val": exclude_hash_val,
        "n_locked_val_uids": len(locked_val_uids),
        "n_clean_hands": N,
        "n_train_hands": int((~hand_is_val).sum().item()),
        "n_val_hands": int(hand_is_val.sum().item()),
        "n_locked_val_hands_present": int(hand_is_locked_val.sum().item()),
        "n_spectated_hands": int(hand_is_spectated.sum().item()),
        "n_play_rows": int(play_pack["action"].numel()),
        "n_play_nf_train": int((play_pack["non_forced"] & (~play_pack["is_val"])).sum().item()),
        "n_play_nf_val": int((play_pack["non_forced"] & play_pack["is_val"]).sum().item()),
        "n_play_nf_locked_val": int((play_pack["non_forced"] & play_pack["is_locked_val"]).sum().item()),
        "n_belief_rows": int(belief_pack["ply"].numel()),
        "n_belief_train": int((~belief_pack["is_val"]).sum().item()),
        "n_belief_s0_locked_val": int((belief_pack["is_seat0_turn"] & belief_pack["is_locked_val"]).sum().item()),
        "n_belief_qs_free": int(belief_pack["qs_free"].sum().item()),
        "n_real_passes_train": len(pass_samples_train),
        "pass_fit_l1_gap": pass_fit_info.get("calibrated_l1_gap"),
        "train_jsonl_path": str(out_train_jsonl),
        "train_jsonl_hands": n_jsonl_written,
        "export_sec": round(time.time() - t0, 3),
    }

    bundle = {
        "meta": meta,
        "play": play_pack,
        "belief": belief_pack,
        "outcomes": outcomes_pack,
        "pass_model": pass_model_dict,
        "pass_fit_info": pass_fit_info,
    }
    out_bundle_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_bundle_pt)
    return meta


def discover_default_inputs() -> list[Path]:
    candidates = [
        REPO_ROOT / "ml" / "data" / "live_hands.jsonl",
        REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl",
        Path("/tmp/live_hands_all.jsonl"),
        REPO_ROOT / "logs" / "live_v7" / "live_hands.jsonl",
        REPO_ROOT / "logs" / "live_v7" / "earlier_today" / "live_hands.jsonl",
        REPO_ROOT / "logs" / "live" / "live_hands.jsonl",
        REPO_ROOT / "logs" / "live_overnight" / "live_hands.jsonl",
    ]
    return [p for p in candidates if p.is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IronHeart Human Data Pipeline (Merge, Dedupe, Zero-Leakage Export)")
    ap.add_argument("--input", action="append", default=None, help="Input JSONL file(s); defaults to auto-discovering all live + spectated logs")
    ap.add_argument("--val-source", default="/tmp/live_hands_all.jsonl", help="Reference JSONL defining the locked 114-hand PlayOK val split")
    ap.add_argument("--val-manifest", default=str(REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"), help="Permanent locked val UIDs JSON manifest")
    ap.add_argument("--out-train-jsonl", default=str(REPO_ROOT / "ml" / "data" / "human_hands_train.jsonl"), help="Output zero-leakage merged training JSONL")
    ap.add_argument("--out-bundle", default=str(REPO_ROOT / "ml" / "data" / "human_play_v4_bundle.pt"), help="Output HumanMetaBundle + V4 .pt shard")
    ap.add_argument("--out-stats", default=str(REPO_ROOT / "ml" / "data" / "human_data_stats.json"), help="Output JSON stats summary")
    ap.add_argument("--split-seed", type=int, default=DEFAULT_VAL_SEED)
    ap.add_argument("--split-val-frac", type=float, default=DEFAULT_VAL_FRAC)
    ap.add_argument("--only-exclude-locked-val", action="store_true", help="Only exclude the locked val manifest UIDs (do not also hash-holdout 20%% of new hands)")
    ap.add_argument("--bot-usernames", default="nickitak", help="Comma-separated bot usernames to exclude from human play targets")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    input_paths = [Path(p) for p in args.input] if args.input else discover_default_inputs()
    if not input_paths:
        print("ERROR: No input JSONL files found.", file=sys.stderr)
        return 1

    bot_names = frozenset(x.strip().lower() for x in args.bot_usernames.split(",") if x.strip())
    val_source = Path(args.val_source) if args.val_source else None
    val_manifest = Path(args.val_manifest)
    locked_val_uids = load_or_build_locked_val_uids(
        val_source_path=val_source,
        manifest_path=val_manifest,
        seed=args.split_seed,
        val_frac=args.split_val_frac,
    )

    exclude_hash_val = not args.only_exclude_locked_val
    all_hands, pass_samples_train, merge_info = merge_human_logs(
        input_paths=input_paths,
        locked_val_uids=locked_val_uids,
        bot_usernames=bot_names,
        exclude_hash_val=exclude_hash_val,
        seed=args.split_seed,
        val_frac=args.split_val_frac,
    )
    stats = compute_dataset_stats(
        all_hands=all_hands,
        locked_val_uids=locked_val_uids,
        exclude_hash_val=exclude_hash_val,
        seed=args.split_seed,
        val_frac=args.split_val_frac,
    )
    bundle_meta = export_training_shards(
        all_hands=all_hands,
        pass_samples_train=pass_samples_train,
        locked_val_uids=locked_val_uids,
        out_train_jsonl=Path(args.out_train_jsonl),
        out_bundle_pt=Path(args.out_bundle),
        exclude_hash_val=exclude_hash_val,
        seed=args.split_seed,
        val_frac=args.split_val_frac,
        device=torch.device(args.device),
    )

    assert stats["train_val_overlap"] == 0, f"DATA LEAKAGE: train_val_overlap={stats['train_val_overlap']}"
    full_report = {
        "refreshed_at_unix": int(time.time()),
        "inputs": [str(p) for p in input_paths],
        "locked_val_manifest": str(val_manifest),
        "n_locked_val_uids": len(locked_val_uids),
        "train_val_overlap": int(stats["train_val_overlap"]),
        "merge_info": merge_info,
        "dataset_stats": stats,
        "spectated_summary": stats["spectated_summary"],
        "bundle_meta": bundle_meta,
    }
    out_stats_p = Path(args.out_stats)
    out_stats_p.parent.mkdir(parents=True, exist_ok=True)
    out_stats_p.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    print("=" * 80)
    print("IRONHEART HUMAN DATA PIPELINE SUMMARY (ZERO-LEAKAGE VERIFIED)")
    print("=" * 80)
    print(f"Inputs ({len(input_paths)} files): {', '.join(p.name for p in input_paths)}")
    print(f"Locked PlayOK Val UIDs: {len(locked_val_uids)} | train_val_overlap={stats['train_val_overlap']} (manifest: {val_manifest})")
    print(
        f"Hands: {stats['n_total_unique_clean_hands']} unique clean | "
        f"TRAIN={stats['n_train_hands']} | LOCKED_VAL={stats['n_locked_val_hands']} | "
        f"EXTRA_HASH_VAL={stats['n_extra_hash_val_hands']}"
    )
    print(
        f"Sources: {stats['by_source']} | Rated: {stats['by_rated']} | "
        f"Targets: {stats['by_target_score']}"
    )
    print(f"Pass dirs: {stats['by_pass_dir']}")
    print(
        f"Unique Human Players: {stats['unique_human_players']} "
        f"(rated={stats['unique_rated_human_players']}, guest={stats['unique_guest_human_players']}) | "
        f"Seats: {stats['seat_breakdown']}"
    )
    elo = stats["elo_distribution"]
    if elo.get("n_rated_seats", 0) > 0:
        print(
            f"Human Elo (n={elo['n_rated_seats']}): min={elo['min']} p10={elo['p10']} "
            f"p25={elo['p25']} med={elo['median']} mean={elo['mean']} p75={elo['p75']} "
            f"p90={elo['p90']} max={elo['max']} | GM>=1700={elo['n_gm_seats_ge1700']} "
            f"(train={elo['n_gm_seats_ge1700_train']})"
        )
        print(f"Elo buckets: {elo['buckets']}")
    print(
        f"Training Rows: play_nf_train={bundle_meta['n_play_nf_train']:,} "
        f"(locked_val={bundle_meta['n_play_nf_locked_val']:,}) | "
        f"belief_train={bundle_meta['n_belief_train']:,} | "
        f"passes_train={bundle_meta['n_real_passes_train']}"
    )
    print(f"Wrote train JSONL -> {args.out_train_jsonl} ({bundle_meta['train_jsonl_hands']} hands)")
    print(f"Wrote V4/HumanPlayNet bundle -> {args.out_bundle} ({bundle_meta['export_sec']}s)")
    print(f"Wrote stats -> {args.out_stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
