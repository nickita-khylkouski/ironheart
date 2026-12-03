#!/usr/bin/env python3
"""Live PlayOK human-game forensics for IronHeart Chrome-extension hand logs.

Reads the JSONL hand records emitted by the extension content script
(``IRONHEART_LOG_HAND`` in ``extension/content.js`` / ``extension/background.js``,
persisted under ``chrome.storage.local["ironheart_hand_log"]`` and streamed to
the optional native ``/log`` endpoint, which appends them to
``ml/data/live_hands.jsonl``) and computes human-play / performance analytics.

Record schema (per logged hand, seat 0 is always us)::

    {
      "id": "playok:<tableId>:<handSerial>",
      "site": "playok" | "cardgames",
      "tableId": ..., "handSerial": int,
      "ts_start": ms, "ts_end": ms,
      "my_rating": int|null, "end_rating": int|null,
      "target_score": int, "objective": str, "pass_dir": str,
      "start_match_scores": [4 ints], "end_match_scores": [4 ints],
      "initial_hand": [13 card codes], "post_pass_hand": [13 codes],
      "passed_out": [3 codes], "received": [3 codes],
      "completed_tricks": [{"leader": 0..3, "cards": [4 codes clockwise from leader]}],
      "decisions": [{"ts", "mode": "pass"|"play", "trick_idx", "trick_len",
                     "bot", "backend", "best_card", "best_pass",
                     "top_ev", "second_ev", "is_dd"}],
      "bot": str, "engine": str, "flush_reason": str
    }

Card codes are 2-char ``<rank><suit>`` with rank in ``2-9TJQKA`` (``T`` = 10)
and suit in ``HDCS`` (e.g. ``QS`` = queen of spades, ``2C`` = two of clubs).

Usage:
    python ml/analyze_live.py                     # ml/data/live_hands.jsonl
    python ml/analyze_live.py --input path/to.jsonl
    python ml/analyze_live.py --pull-macbook     # rsync from the laptop first
    python ml/analyze_live.py --json             # machine-readable output
    python ml/analyze_live.py --synthetic-test   # self-tests on fixtures

Stdlib only -- runs with any Python 3 (>=3.8), including the project venv.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

RANK_VALUE = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
              "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
HIGH_HEART_RANKS = {"Q", "K", "A"}          # "high hearts" for received stats
AK_SPADES = {"AS", "KS"}                     # A/K of spades
EARLY_BREAK_MAX_IDX = 3                      # tricks 1-4 (1-based) == idx 0-3
MACBOOK_REMOTE = "macbook:~/projects/ironheart/ml/data/live_hands.jsonl"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "ml" / "data" / "live_hands.jsonl"


# --------------------------------------------------------------------------- #
# Card / trick primitives
# --------------------------------------------------------------------------- #

def rank_of(code: str) -> int:
    return RANK_VALUE.get(code[0], 0) if code and len(code) >= 1 else 0


def suit_of(code: str) -> str:
    return code[1] if code and len(code) >= 2 else ""


def trick_winner(trick: dict) -> int:
    """Seat (0=us, relative) that won a trick: highest card of the lead suit."""
    leader = trick.get("leader", 0)
    cards = trick.get("cards") or []
    if not cards:
        return leader
    lead_suit = suit_of(cards[0])
    best_idx, best_val = 0, rank_of(cards[0])
    for i, c in enumerate(cards):
        if suit_of(c) == lead_suit and rank_of(c) > best_val:
            best_val, best_idx = rank_of(c), i
    return (leader + best_idx) % 4


def trick_points(trick: dict) -> int:
    """Penalty points in a trick: 1 per heart + 13 for the queen of spades."""
    pts = 0
    for c in trick.get("cards") or []:
        if suit_of(c) == "H":
            pts += 1
        if c == "QS":
            pts += 13
    return pts


def hand_raw_points(rec: dict) -> list[int]:
    """Penalty points taken by each seat in this hand, from the tricks alone."""
    pts = [0, 0, 0, 0]
    for t in rec.get("completed_tricks") or []:
        pts[trick_winner(t)] += trick_points(t)
    return pts


def score_delta(rec: dict):
    """(end - start) match scores, or None if end scores were not logged."""
    start, end = rec.get("start_match_scores"), rec.get("end_match_scores")
    if not (isinstance(start, list) and isinstance(end, list)
            and len(start) == 4 and len(end) == 4):
        return None
    return [e - s for s, e in zip(start, end)]


def detect_moon(rec: dict):
    """Return {'shooter', 'branch'} if someone took all 26 points, else None.

    branch is inferred from the match-score delta: '-26_self' (shooter takes
    -26, opponents 0) or '+26_opponents' (shooter 0, opponents +26); falls back
    to 'unknown' when the delta does not match either PlayOK choice.
    """
    raw = hand_raw_points(rec)
    if max(raw) != 26:
        return None
    shooter = raw.index(26)
    delta = score_delta(rec)
    if delta is None:
        branch = "unknown_no_delta"
    elif delta[shooter] == -26 and all(d == 0 for i, d in enumerate(delta) if i != shooter):
        branch = "-26_self"
    elif delta[shooter] == 0 and all(d == 26 for i, d in enumerate(delta) if i != shooter):
        branch = "+26_opponents"
    else:
        branch = "unknown_delta"
    return {"shooter": shooter, "branch": branch, "raw_points": raw}


def qs_trick_index(rec: dict):
    """0-based index of the trick containing QS, or None if not played."""
    for i, t in enumerate(rec.get("completed_tricks") or []):
        if "QS" in (t.get("cards") or []):
            return i
    return None


def hearts_break_index(rec: dict):
    """0-based index of the first trick containing a heart, or None."""
    for i, t in enumerate(rec.get("completed_tricks") or []):
        if any(suit_of(c) == "H" for c in (t.get("cards") or [])):
            return i
    return None


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_records(path: Path):
    """Parse a .jsonl file -> (records, n_bad_lines). Bad lines are skipped."""
    records, bad = [], 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                records.append(obj)
            else:
                bad += 1
    return records, bad


def pull_macbook(dest: Path) -> Path:
    """Rsync the laptop's live_hands.jsonl cleanly (never partial on failure)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.jsonl")
    print(f"[pull] rsync {MACBOOK_REMOTE} -> {tmp}", file=sys.stderr)
    try:
        subprocess.run(["rsync", "-az", "--partial-dir=.rsync-tmp",
                        f"{MACBOOK_REMOTE}", str(tmp)], check=True)
    except FileNotFoundError:
        raise SystemExit("error: rsync not found on this machine")
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"error: rsync from {MACBOOK_REMOTE} failed (exit {exc.returncode}); "
            "is the `macbook` SSH alias up? Local file left untouched.")
    tmp.replace(dest)  # atomic: dest only changes once the copy is complete
    print(f"[pull] wrote {dest}", file=sys.stderr)
    return dest


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #

def _avg(xs):
    return (sum(xs) / len(xs)) if xs else None


def analyze(records) -> dict:
    complete = [r for r in records
                if len(r.get("completed_tricks") or []) >= 13]
    partial = [r for r in records
               if len(r.get("completed_tricks") or []) < 13]

    # --- rating trajectory -------------------------------------------------- #
    series = [r["my_rating"] for r in records if isinstance(r.get("my_rating"), (int, float))]
    latest = None
    for r in reversed(records):
        if isinstance(r.get("end_rating"), (int, float)):
            latest = r["end_rating"]
            break
        if isinstance(r.get("my_rating"), (int, float)):
            latest = r["my_rating"]
            break
    ratings = {
        "count": len(series),
        "start": series[0] if series else None,
        "min": min(series) if series else None,
        "max": max(series) if series else None,
        "latest": latest,
        "net": (latest - series[0]) if (series and latest is not None) else None,
        "series": series,
    }

    # --- points / queen / moons (complete hands only) ----------------------- #
    raws = [hand_raw_points(r) for r in complete]
    our_pts = [p[0] for p in raws]
    human_pts = [p[1:] for p in raws]
    qs_ours = qs_humans = 0
    moons = {"ours_shot": 0, "humans_shot": 0, "conceded_by_us": 0,
             "conceded_by_humans": 0, "hands": []}
    for r in complete:
        qi = qs_trick_index(r)
        if qi is not None:
            if trick_winner(r["completed_tricks"][qi]) == 0:
                qs_ours += 1
            else:
                qs_humans += 1
        moon = detect_moon(r)
        if moon:
            shooter = moon["shooter"]
            moons["hands"].append({"id": r.get("id"), "shooter": shooter,
                                   "branch": moon["branch"]})
            if shooter == 0:
                moons["ours_shot"] += 1
                moons["conceded_by_humans"] += 1  # opponents took the moon points
            else:
                moons["humans_shot"] += 1
                moons["conceded_by_us"] += 1      # a human shot it against us
    n_qs = qs_ours + qs_humans
    points = {
        "our_avg_per_hand": _avg(our_pts),
        "our_total": sum(our_pts),
        "human_avg_per_hand_per_seat": _avg([p for seat in human_pts for p in seat]),
        "human_total": sum(p for seat in human_pts for p in seat),
        "per_seat_avg": [(_avg([p[s] for p in raws]) if raws else None) for s in range(4)],
        "per_seat_total": [sum(p[s] for p in raws) for s in range(4)],
    }
    queen = {"hands_with_qs": n_qs, "ours_taken": qs_ours, "humans_taken": qs_humans,
             "our_rate": (qs_ours / n_qs if n_qs else None),
             "human_rate": (qs_humans / n_qs if n_qs else None)}

    # --- pairwise (us vs each opponent, per complete hand) ------------------ #
    pairwise = []
    for seat in (1, 2, 3):
        wins = ties = losses = 0
        margins = []
        for p in raws:
            margins.append(p[0] - p[seat])  # negative = we took fewer = good
            if p[0] < p[seat]:
                wins += 1
            elif p[0] == p[seat]:
                ties += 1
            else:
                losses += 1
        pairwise.append({"seat": seat, "hands": len(raws), "wins": wins,
                         "ties": ties, "losses": losses,
                         "avg_margin": _avg(margins),
                         "total_margin": sum(margins)})
    # Per-match roll-up, grouped by tableId (delta-based where available).
    matches = defaultdict(lambda: {"hands": 0, "our_delta": 0, "our_raw": 0,
                                   "opp_raw": [0, 0, 0], "delta_hands": 0})
    for r in complete:
        m = matches[str(r.get("tableId"))]
        m["hands"] += 1
        raw = hand_raw_points(r)
        m["our_raw"] += raw[0]
        for s in (1, 2, 3):
            m["opp_raw"][s - 1] += raw[s]
        d = score_delta(r)
        if d is not None:
            m["our_delta"] += d[0]
            m["delta_hands"] += 1
    match_rows = [{"tableId": k, **v} for k, v in sorted(matches.items())]

    # --- human behavioural profile ------------------------------------------ #
    # Q-spade hunting: a human *leads* spades while QS is still unplayed.
    hunting = {"human_leads_qs_out": 0, "human_spade_leads_qs_out": 0,
               "hunting_leads": 0}
    break_idxs, qs_dump_idxs, qs_dump_ours = [], [], 0
    for r in complete:
        tricks = r.get("completed_tricks") or []
        seen_cards = set()
        for t in tricks:
            if "QS" not in seen_cards:  # QS still out at the start of this trick
                if t.get("leader", 0) != 0:
                    hunting["human_leads_qs_out"] += 1
                    cards = t.get("cards") or []
                    if cards and suit_of(cards[0]) == "S":
                        hunting["human_spade_leads_qs_out"] += 1
                        hunting["hunting_leads"] += 1
            seen_cards.update(t.get("cards") or [])
        bi = hearts_break_index(r)
        if bi is not None:
            break_idxs.append(bi)
        qi = qs_trick_index(r)
        if qi is not None:
            qs_dump_idxs.append(qi)
            if trick_winner(tricks[qi]) == 0:
                qs_dump_ours += 1
    early = sum(1 for i in break_idxs if i <= EARLY_BREAK_MAX_IDX)
    late = len(break_idxs) - early
    hearts = {"hands_with_break": len(break_idxs), "early_breaks": early,
              "late_breaks": late,
              "early_rate": (early / len(break_idxs) if break_idxs else None),
              "avg_break_trick_idx": _avg(break_idxs),   # 0-based
              "avg_break_trick_number": (_avg(break_idxs) + 1 if break_idxs else None),
              "break_trick_indices": break_idxs}
    qs_dump = {"qs_tricks": len(qs_dump_idxs),
               "avg_trick_idx": _avg(qs_dump_idxs),      # 0-based
               "avg_trick_number": (_avg(qs_dump_idxs) + 1 if qs_dump_idxs else None),
               "captured_by_us": qs_dump_ours,
               "captured_by_humans": len(qs_dump_idxs) - qs_dump_ours,
               "trick_indices": qs_dump_idxs}

    # Cards humans pass to us (`received`).
    with_recv = [r for r in records if r.get("received")]
    def _has(r, pred):
        return any(pred(c) for c in (r.get("received") or []))
    def _void_clearing(r):
        initial_suits = {suit_of(c) for c in (r.get("initial_hand") or [])}
        if not initial_suits:
            return False
        return any(suit_of(c) not in initial_suits for c in (r.get("received") or []))
    recv = {
        "hands_with_received": len(with_recv),
        "qs_count": sum(1 for r in with_recv if _has(r, lambda c: c == "QS")),
        "as_ks_count": sum(1 for r in with_recv if _has(r, lambda c: c in AK_SPADES)),
        "high_hearts_count": sum(1 for r in with_recv
                                 if _has(r, lambda c: c[0] in HIGH_HEART_RANKS and suit_of(c) == "H")),
        "void_clearing_count": sum(1 for r in with_recv if _void_clearing(r)),
        "total_received_cards": sum(len(r.get("received") or []) for r in with_recv),
    }
    for key in ("qs", "as_ks", "high_hearts", "void_clearing"):
        recv[f"{key}_rate"] = (recv[f"{key}_count"] / len(with_recv)
                               if with_recv else None)

    # --- engine decisions: closest calls, DD vs PIMC ------------------------ #
    decisions, dd, n_play, n_pass = [], 0, 0, 0
    for r in records:
        for d in r.get("decisions") or []:
            top, second = d.get("top_ev"), d.get("second_ev")
            gap = (top - second) if (isinstance(top, (int, float))
                                     and isinstance(second, (int, float))) else None
            row = {"hand_id": r.get("id"), "mode": d.get("mode"),
                   "trick_idx": d.get("trick_idx"), "best_card": d.get("best_card"),
                   "best_pass": d.get("best_pass"), "top_ev": top,
                   "second_ev": second, "gap": gap, "is_dd": bool(d.get("is_dd"))}
            decisions.append(row)
            dd += 1 if row["is_dd"] else 0
            n_play += 1 if d.get("mode") == "play" else 0
            n_pass += 1 if d.get("mode") == "pass" else 0
    gaps = [d["gap"] for d in decisions if d["gap"] is not None]
    closest = sorted([d for d in decisions if d["gap"] is not None],
                     key=lambda d: d["gap"])[:5]
    decisions_out = {
        "total": len(decisions), "play": n_play, "pass": n_pass,
        "dd": dd, "pimc": len(decisions) - dd,
        "dd_rate": (dd / len(decisions) if decisions else None),
        "avg_gap": _avg(gaps), "min_gap": min(gaps) if gaps else None,
        "closest": closest,
    }

    # --- biggest (worst-for-us) score swings -------------------------------- #
    swings = []
    for r in records:
        d = score_delta(r)
        if d is None:
            continue
        qi = qs_trick_index(r)
        moon = detect_moon(r)
        swings.append({
            "hand_id": r.get("id"), "our_delta": d[0],
            "our_raw_points": hand_raw_points(r)[0],
            "took_qs_by_us": (qi is not None
                              and trick_winner(r["completed_tricks"][qi]) == 0),
            "shot_moon": bool(moon and moon["shooter"] == 0),
            "conceded_moon": bool(moon and moon["shooter"] != 0),
            "moon_branch": moon["branch"] if moon else None,
            "tricks": len(r.get("completed_tricks") or []),
        })
    swings.sort(key=lambda s: -s["our_delta"])  # largest match-score jump = worst

    pass_dirs = Counter(str(r.get("pass_dir")) for r in records)
    sites = Counter(str(r.get("site")) for r in records)

    return {
        "hands_logged": len(records),
        "complete_hands": len(complete),
        "partial_hands": len(partial),
        "complete_rate": (len(complete) / len(records) if records else None),
        "sites": dict(sites),
        "pass_dirs": dict(pass_dirs),
        "ratings": ratings,
        "points": points,
        "queen": queen,
        "moons": moons,
        "pairwise": pairwise,
        "matches": match_rows,
        "human_behavior": {
            "qs_hunting": {
                **hunting,
                "hunting_rate_of_spade_leads": (
                    hunting["hunting_leads"] / hunting["human_spade_leads_qs_out"]
                    if hunting["human_spade_leads_qs_out"] else None),
                "hunting_rate_of_human_leads": (
                    hunting["hunting_leads"] / hunting["human_leads_qs_out"]
                    if hunting["human_leads_qs_out"] else None),
            },
            "hearts_break": hearts,
            "qs_dump": qs_dump,
            "received": recv,
        },
        "decisions": decisions_out,
        "biggest_swings": swings[:5],
    }


# --------------------------------------------------------------------------- #
# Human-readable report
# --------------------------------------------------------------------------- #

def _fmt(x, digits=2):
    return "n/a" if x is None else (f"{x:.{digits}f}" if isinstance(x, float) else str(x))


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def format_report(a: dict) -> str:
    r, p, q, hb, d = (a["ratings"], a["points"], a["queen"],
                      a["human_behavior"], a["decisions"])
    L = []
    L.append("== IronHeart live PlayOK forensics ==")
    L.append(f"Hands logged: {a['hands_logged']} "
             f"(complete 13-trick: {a['complete_hands']}, partial: {a['partial_hands']})"
             + (f" sites={a['sites']}" if a["sites"] else ""))

    L.append("\n-- Rating trajectory --")
    if r["count"]:
        L.append(f"points={r['count']}  start={r['start']}  min={r['min']}  "
                 f"max={r['max']}  latest={r['latest']}  net={r['net']:+}" if r["net"] is not None
                 else f"points={r['count']}  start={r['start']}  latest={r['latest']}")
    else:
        L.append("no ratings logged")

    L.append("\n-- Points / queen / moons (complete hands) --")
    L.append(f"our avg points/hand: {_fmt(p['our_avg_per_hand'])}  "
             f"(total {p['our_total']})  |  humans avg/seat: {_fmt(p['human_avg_per_hand_per_seat'])}")
    L.append(f"per-seat avg points: [{', '.join(_fmt(x) for x in p['per_seat_avg'])}] (seat 0 = us)")
    L.append(f"Q-spades taken: us {q['ours_taken']} ({_pct(q['our_rate'])}) vs "
             f"humans {q['humans_taken']} ({_pct(q['human_rate'])}) of {q['hands_with_qs']} QS hands")
    m = a["moons"]
    L.append(f"moons shot: us {m['ours_shot']}  humans {m['humans_shot']}  "
             f"(conceded by us {m['conceded_by_us']}, by humans {m['conceded_by_humans']})")
    for h in m["hands"]:
        L.append(f"  moon: {h['id']} shooter=seat{h['shooter']} branch={h['branch']}")

    L.append("\n-- Pairwise (us vs each opponent, per hand) --")
    for row in a["pairwise"]:
        L.append(f"  vs seat{row['seat']}: W{row['wins']} T{row['ties']} L{row['losses']} "
                 f"avg margin {_fmt(row['avg_margin'])} total {row['total_margin']}")
    for row in a["matches"]:
        L.append(f"  match table={row['tableId']}: hands={row['hands']} "
                 f"our raw={row['our_raw']} our match-delta={row['our_delta']} "
                 f"(over {row['delta_hands']} hands)")

    L.append("\n-- Human behavioural profile --")
    h = hb["qs_hunting"]
    L.append(f"Q-spade hunting: {h['hunting_leads']} spade leads while QS out / "
             f"{h['human_spade_leads_qs_out']} human spade leads while QS out "
             f"({_pct(h['hunting_rate_of_spade_leads'])}), / {h['human_leads_qs_out']} "
             f"human leads while QS out ({_pct(h['hunting_rate_of_human_leads'])})")
    hh = hb["hearts_break"]
    L.append(f"hearts broken: {hh['hands_with_break']} hands; early (tricks 1-4) "
             f"{hh['early_breaks']} ({_pct(hh['early_rate'])}) vs late {hh['late_breaks']}; "
             f"avg break trick #{_fmt(hh['avg_break_trick_number'])}")
    qd = hb["qs_dump"]
    L.append(f"QS dumped/captured: avg trick #{_fmt(qd['avg_trick_number'])} "
             f"(idx {_fmt(qd['avg_trick_idx'])}); captured by us {qd['captured_by_us']} "
             f"vs humans {qd['captured_by_humans']}")
    rv = hb["received"]
    L.append(f"cards humans pass to us (n={rv['hands_with_received']} hands with received): "
             f"QS {_pct(rv['qs_rate'])}, A/K spades {_pct(rv['as_ks_rate'])}, "
             f"high hearts {_pct(rv['high_hearts_rate'])}, void-clearing {_pct(rv['void_clearing_rate'])} "
             f"(cards total {rv['total_received_cards']})")

    L.append("\n-- Engine decisions --")
    L.append(f"decisions: {d['total']} (play {d['play']}, pass {d['pass']}); "
             f"exact DD {d['dd']} vs PIMC {d['pimc']} (DD {_pct(d['dd_rate'])}); "
             f"avg gap {_fmt(d['avg_gap'])}")
    for c in d["closest"]:
        L.append(f"  closest: {c['hand_id']} mode={c['mode']} trick_idx={c['trick_idx']} "
                 f"best={c['best_card'] or c['best_pass']} gap={_fmt(c['gap'])} "
                 f"(top {c['top_ev']} vs second {c['second_ev']}) dd={c['is_dd']}")

    L.append("\n-- Biggest worst-for-us score swings (match-score delta) --")
    for s in a["biggest_swings"]:
        flags = [k for k in ("took_qs_by_us", "shot_moon", "conceded_moon") if s[k]]
        L.append(f"  {s['hand_id']}: delta {s['our_delta']:+} raw pts {s['our_raw_points']} "
                 f"tricks {s['tricks']}" + (f" [{', '.join(flags)}]" if flags else ""))
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Synthetic self-test
# --------------------------------------------------------------------------- #

def _T(leader, cards):
    assert len(cards) == 4
    return {"leader": leader, "cards": list(cards)}


def _base_rec(**kw):
    rec = {"id": "playok:T1:1", "site": "playok", "tableId": "T1", "handSerial": 1,
           "ts_start": 1_700_000_000_000, "ts_end": 1_700_000_060_000,
           "my_rating": 1500, "end_rating": 1510, "target_score": 100,
           "objective": "playok_pairwise", "pass_dir": "left",
           "start_match_scores": [10, 20, 30, 40],
           "end_match_scores": [15, 25, 35, 45],
           "initial_hand": [], "post_pass_hand": [], "passed_out": [],
           "received": [], "completed_tricks": [], "decisions": [],
           "bot": "gm-ultra", "engine": "wasm", "flush_reason": "13_tricks"}
    rec.update(kw)
    return rec


def _norm(code):
    return code  # already canonical "QS" style


def _synthetic_records():
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
    deck = [f"{rk}{s}" for s in "HDCS" for rk in ranks]
    assert len(deck) == 52 and len(set(deck)) == 52

    # -- Hand A: normal complete hand, chunked deck, leaders rotate 0..3 ---- #
    tricks_a, leaders = [], [0, 1, 2, 3]
    for i in range(13):
        tricks_a.append(_T(leaders[i % 4], deck[i * 4:(i + 1) * 4]))
    # QS lands in chunk index 10 (deck[10] == "QS": hearts are idx 0-12, QS is
    # the 11th card). Trick 2 (idx 2) is led by seat2 with a spade? deck[8:12]
    # = [9H, TH, JH, QH] -- adjust one trick so a human demonstrably hunts QS:
    # trick idx 1 is led by seat1; force its lead card to a spade (AS, idx 15?).
    # Simpler: swap deck[4] (lead of trick 1) with "AS" (deck index 51).
    a_cards = [c for t in tricks_a for c in t["cards"]]
    as_idx, lead_idx = a_cards.index("AS"), 4
    a_cards[as_idx], a_cards[lead_idx] = a_cards[lead_idx], a_cards[as_idx]
    tricks_a = [_T(leaders[i % 4], a_cards[i * 4:(i + 1) * 4]) for i in range(13)]
    assert tricks_a[1]["leader"] == 1 and tricks_a[1]["cards"][0] == "AS"
    initial_a = [c for c in deck if c not in ("QS", "AH", "2D")]  # void in hearts? no:
    # initial_hand must be 13 disjoint-ish cards for the void test; hearts present
    # except AH, so AH in received counts as high-hearts but NOT void-clearing.
    initial_a = ["2D", "3D", "4D", "5D", "2C", "3C", "4C", "5C", "2S", "3S", "4S", "5S", "9H"]
    hand_a = _base_rec(
        id="playok:T1:1", my_rating=1500, end_rating=1490,
        start_match_scores=[10, 20, 30, 40], end_match_scores=[15, 27, 32, 40],
        initial_hand=initial_a, passed_out=["2D", "3D", "4D"],
        received=["QS", "AH", "2D"], completed_tricks=tricks_a,
        decisions=[
            {"ts": 1, "mode": "play", "trick_idx": 3, "trick_len": 1,
             "bot": "gm-ultra", "backend": "wasm", "best_card": "AS",
             "best_pass": None, "top_ev": 0.50, "second_ev": 0.40, "is_dd": False},
            {"ts": 2, "mode": "play", "trick_idx": 5, "trick_len": 0,
             "bot": "gm-ultra", "backend": "wasm", "best_card": "2C",
             "best_pass": None, "top_ev": 5.0, "second_ev": 1.0, "is_dd": True},
            {"ts": 3, "mode": "pass", "trick_idx": 0, "trick_len": 0,
             "bot": "gm-ultra", "backend": "wasm", "best_card": None,
             "best_pass": ["2D", "3D", "4D"], "top_ev": -1.0, "second_ev": -1.05,
             "is_dd": False},
        ])

    # -- Hands B/C: moon hands (one seat takes all 26 points) --------------- #
    def _moon_tricks(leader_seat):
        # Lead card is the highest *remaining* card of the lead suit, so no
        # follower can ever beat it: the leader wins every trick. Lead suits
        # cycle C/D/S (never hearts, so heart followers are always off-suit).
        # QS is queued first among point cards, so it is dumped in trick 0.
        remaining = list(deck)
        points_q = ["QS"] + [c for c in deck if c[1] == "H"]
        tricks = []
        lead_suits = ["C", "D", "S"]
        # Reserve each suit's highest cards as leads (C x5, D x4, S x4);
        # every follower card of that suit is lower, so the leader always wins.
        plan = Counter(lead_suits[i % 3] for i in range(13))
        reserve = {}
        for suit, n in plan.items():
            reserve[suit] = sorted((c for c in deck if c[1] == suit and c != "QS"),
                                   key=rank_of, reverse=True)[:n]
            remaining = [c for c in remaining if c not in reserve[suit]]
        for i in range(13):
            suit = lead_suits[i % 3]
            lead = reserve[suit].pop(0)
            followers = []
            for _ in range(3):
                if points_q:
                    card = points_q.pop(0)
                else:
                    card = next(c for c in remaining if c not in followers)
                followers.append(card)
                remaining.remove(card)
            tricks.append(_T(leader_seat, [lead] + followers))
        assert not remaining and not points_q
        return tricks

    tricks_b = _moon_tricks(2)
    used_b = {x for t in tricks_b for x in t["cards"]}
    assert used_b == set(deck), f"moon hand must use the full deck, missing {set(deck)-used_b}"
    assert hand_raw_points(_base_rec(completed_tricks=tricks_b))[2] == 26
    hand_b = _base_rec(
        id="playok:T1:2", handSerial=2, my_rating=1490, end_rating=1520,
        start_match_scores=[10, 20, 30, 40], end_match_scores=[36, 46, 30, 66],
        initial_hand=["2C", "3C", "4C", "5C", "6C", "7C", "8C", "9C", "TC", "JC",
                      "QC", "KC", "AC"],
        passed_out=["2C", "3C", "4C"], received=["AS", "2D", "3D"],
        completed_tricks=tricks_b, pass_dir="right",
        decisions=[{"ts": 4, "mode": "play", "trick_idx": 9, "trick_len": 2,
                    "bot": "gm-ultra", "backend": "wasm", "best_card": "KS",
                    "best_pass": None, "top_ev": 10.0, "second_ev": 9.0,
                    "is_dd": True}])

    # -- Hand C: our moon (-26 to self), seat0 takes everything -------------- #
    tricks_c = _moon_tricks(0)
    assert {x for t in tricks_c for x in t["cards"]} == set(deck)
    assert hand_raw_points(_base_rec(completed_tricks=tricks_c))[0] == 26
    hand_c = _base_rec(
        id="playok:T2:1", tableId="T2", handSerial=1, my_rating=1520,
        end_rating=1520, start_match_scores=[30, 30, 30, 30],
        end_match_scores=[4, 30, 30, 30], completed_tricks=tricks_c,
        received=[], decisions=[])

    # -- Hand D: partial hand (5 tricks), no end scores ---------------------- #
    hand_d = _base_rec(id="playok:T2:2", tableId="T2", handSerial=2,
                       my_rating=1520, end_rating=None, end_match_scores=None,
                       completed_tricks=tricks_a[:5], flush_reason="deal",
                       decisions=[])

    # -- Hand E: complete hand with no hearts played? (hearts all in tricks) --
    # Reuse hand A tricks but different scores/rating for trajectory + received
    # stats: second received-bearing hand (AS present, no QS/high hearts).
    hand_e = _base_rec(
        id="playok:T1:3", handSerial=3, my_rating=1510, end_rating=1510,
        start_match_scores=[15, 27, 32, 40], end_match_scores=[15, 27, 32, 40],
        initial_hand=["2H", "3H", "4H", "5H", "6H", "2C", "3C", "4C", "5C", "6C",
                      "7C", "8C", "9C"],
        received=["AS", "2D", "3D"], completed_tricks=list(tricks_a),
        decisions=[{"ts": 5, "mode": "play", "trick_idx": 0, "trick_len": 0,
                    "bot": "gm-ultra", "backend": "wasm", "best_card": "2H",
                    "best_pass": None, "top_ev": None, "second_ev": None,
                    "is_dd": False}])
    return [hand_a, hand_b, hand_c, hand_d, hand_e]


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def synthetic_test() -> None:
    records = _synthetic_records()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "live_hands.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                        encoding="utf-8")
        loaded, bad = load_records(path)
    _check(bad == 0 and len(loaded) == 5, f"loader: bad={bad} n={len(loaded)}")
    a = analyze(loaded)

    # --- counts / completeness ------------------------------------------- #
    _check(a["hands_logged"] == 5, a["hands_logged"])
    _check(a["complete_hands"] == 4 and a["partial_hands"] == 1, a)
    _check(abs(a["complete_rate"] - 0.8) < 1e-9, a["complete_rate"])

    # --- rating trajectory (starts 1500,1490,1520,1520,1510; latest end 1510) #
    r = a["ratings"]
    _check(r["start"] == 1500 and r["min"] == 1490 and r["max"] == 1520, r)
    _check(r["latest"] == 1510 and r["net"] == 10, r)

    # --- points / queen / moons (independent recomputation) ----------------- #
    exp_raw = [hand_raw_points(rec) for rec in records if len(rec["completed_tricks"]) >= 13]
    exp_our_avg = sum(p[0] for p in exp_raw) / len(exp_raw)
    _check(abs(a["points"]["our_avg_per_hand"] - exp_our_avg) < 1e-9, a["points"])
    _check(a["points"]["per_seat_total"] == [sum(p[s] for p in exp_raw) for s in range(4)],
           a["points"]["per_seat_total"])
    # Moon hands: B raw seat2=26, C raw seat0=26; A/E are chunked normal hands.
    _check(a["moons"]["humans_shot"] == 1 and a["moons"]["ours_shot"] == 1, a["moons"])
    _check(a["moons"]["conceded_by_us"] == 1 and a["moons"]["conceded_by_humans"] == 1,
           a["moons"])
    branches = {h["shooter"]: h["branch"] for h in a["moons"]["hands"]}
    _check(branches.get(2) == "+26_opponents", branches)   # hand B delta
    _check(branches.get(0) == "-26_self", branches)        # hand C delta
    # QS: deck order is H,D,C,S suits, so QS is card #50 -> trick idx 12 in
    # the chunked hands A/E; moon hands queue QS first, dumped in trick 0.
    _check(qs_trick_index(records[0]) == 12, qs_trick_index(records[0]))
    _check(qs_trick_index(records[1]) == 0, qs_trick_index(records[1]))
    _check(a["queen"]["hands_with_qs"] == 4, a["queen"])
    _check(a["queen"]["ours_taken"] + a["queen"]["humans_taken"] == 4, a["queen"])
    # Hand C is our moon so we certainly took QS there.
    _check(a["queen"]["ours_taken"] >= 1, a["queen"])

    # --- pairwise ------------------------------------------------------------ #
    for row in a["pairwise"]:
        _check(row["hands"] == 4, row)
        exp_margin = sum(p[0] - p[row["seat"]] for p in exp_raw)
        _check(row["total_margin"] == exp_margin, row)
        _check(row["wins"] + row["ties"] + row["losses"] == 4, row)
    _check(any(m["tableId"] == "T1" and m["hands"] == 3 for m in a["matches"]), a["matches"])
    _check(any(m["tableId"] == "T2" and m["hands"] == 1 for m in a["matches"]), a["matches"])

    # --- human behaviour ----------------------------------------------------- #
    hb = a["human_behavior"]
    # Hunting: recompute independently.
    exp_hunt = exp_spade_leads = exp_human_leads = 0
    for rec in records:
        if len(rec["completed_tricks"]) < 13:
            continue
        seen = set()
        for t in rec["completed_tricks"]:
            if "QS" not in seen and t["leader"] != 0:
                exp_human_leads += 1
                if t["cards"][0][1] == "S":
                    exp_spade_leads += 1
                    exp_hunt += 1
            seen.update(t["cards"])
    h = hb["qs_hunting"]
    _check(h["hunting_leads"] == exp_hunt and exp_hunt >= 1, h)  # AS lead in hand A
    _check(h["human_spade_leads_qs_out"] == exp_spade_leads, h)
    _check(h["human_leads_qs_out"] == exp_human_leads, h)
    _check(abs(h["hunting_rate_of_spade_leads"]
               - exp_hunt / exp_spade_leads) < 1e-9, h)
    # Hearts break: every complete hand contains all 13 hearts, so all break.
    hh = hb["hearts_break"]
    _check(hh["hands_with_break"] == 4, hh)
    _check(hh["early_breaks"] + hh["late_breaks"] == 4, hh)
    exp_breaks = [hearts_break_index(rec) for rec in records
                  if len(rec["completed_tricks"]) >= 13]
    _check(hh["break_trick_indices"] == exp_breaks, hh)
    _check(abs(hh["avg_break_trick_idx"] - sum(exp_breaks) / 4) < 1e-9, hh)
    exp_early = sum(1 for i in exp_breaks if i <= 3)
    _check(hh["early_breaks"] == exp_early and hh["late_breaks"] == 4 - exp_early, hh)
    # QS dump indices.
    exp_qs = [qs_trick_index(rec) for rec in records
              if len(rec["completed_tricks"]) >= 13]
    qd = hb["qs_dump"]
    _check(qd["trick_indices"] == exp_qs, qd)
    _check(abs(qd["avg_trick_idx"] - sum(exp_qs) / 4) < 1e-9, qd)
    _check(qd["captured_by_us"] == a["queen"]["ours_taken"], qd)
    _check(qd["captured_by_humans"] == a["queen"]["humans_taken"], qd)
    # Received: hands A, B, E have received (C/D empty). QS only in A;
    # AS in B and E; AH (high heart) only in A; void-clearing: B's initial has
    # no spade/diamond so AS/2D/3D received clear a void; A's initial has
    # spades+diamonds+hearts(9H) so none; E's initial has hearts+clubs only,
    # so AS/2D/3D are void-clearing too. => QS 1/3, AS 2/3, high-H 1/3, void 2/3.
    rv = hb["received"]
    _check(rv["hands_with_received"] == 3, rv)
    _check(rv["qs_count"] == 1 and rv["as_ks_count"] == 2, rv)
    _check(rv["high_hearts_count"] == 1 and rv["void_clearing_count"] == 2, rv)
    _check(abs(rv["qs_rate"] - 1 / 3) < 1e-9 and abs(rv["void_clearing_rate"] - 2 / 3) < 1e-9, rv)

    # --- decisions: closest gaps, DD vs PIMC -------------------------------- #
    d = a["decisions"]
    _check(d["total"] == 5 and d["play"] == 4 and d["pass"] == 1, d)
    _check(d["dd"] == 2 and d["pimc"] == 3, d)  # DD: hand A #2 + hand B #1
    _check(d["closest"][0]["best_pass"] == ["2D", "3D", "4D"]
           and abs(d["closest"][0]["gap"] - 0.05) < 1e-9, d["closest"])
    _check(abs(d["closest"][1]["gap"] - 0.10) < 1e-9, d["closest"])  # hand A play
    _check(d["min_gap"] == d["closest"][0]["gap"], d)

    # --- swings: worst is hand B (+26 delta for us, conceded moon) ---------- #
    sw = a["biggest_swings"]
    _check(sw[0]["hand_id"] == "playok:T1:2" and sw[0]["our_delta"] == 26, sw)
    _check(sw[0]["conceded_moon"] is True, sw)
    # Hand C improved us by -26 (our moon) and must sort last among deltas.
    _check(any(s["hand_id"] == "playok:T2:1" and s["our_delta"] == -26
               and s["shot_moon"] for s in sw), sw)
    _check([s["our_delta"] for s in sw] == sorted(
        [s["our_delta"] for s in sw], reverse=True), sw)

    print("synthetic-test: all metrics verified "
          f"({len(records)} hands, {len(exp_raw)} complete)")
    print(format_report(a))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=None,
                    help=f"JSONL path (default: {DEFAULT_INPUT})")
    ap.add_argument("--pull-macbook", action="store_true",
                    help=f"rsync {MACBOOK_REMOTE} to the input path first")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a report")
    ap.add_argument("--synthetic-test", action="store_true",
                    help="run self-tests on synthetic PlayOK fixtures and exit")
    args = ap.parse_args(argv)

    if args.synthetic_test:
        synthetic_test()
        return 0

    path = args.input or DEFAULT_INPUT
    if args.pull_macbook:
        pull_macbook(path)
    if not path.exists():
        print(f"error: no such file: {path}", file=sys.stderr)
        print("hint: run with --pull-macbook to fetch it from the laptop, "
              "or --input <path>", file=sys.stderr)
        return 2
    records, bad = load_records(path)
    if bad:
        print(f"warning: skipped {bad} malformed line(s) in {path}", file=sys.stderr)
    result = analyze(records)
    result["input"] = str(path)
    result["bad_lines_skipped"] = bad
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
