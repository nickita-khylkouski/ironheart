#!/usr/bin/env python3
"""Read-only forensics diagnostic for Ironheart live PlayOK moon-defense & PassDir=Right leaks.

Reads `ml/data/live_hands.jsonl` and verifies:
1. Pass-direction -> actual recipient seat mapping (checks for seat-rotation / pass-locking bugs).
2. PassDir=Right Q-spades capture rate, statistical significance, recvQS->ateQS conversion, and A/K-spade pass rates.
3. Exact DD 108ms deadline truncation rates by trick index (especially trick 6 vs trick 7+).
4. Complete taxonomy of all shot-against hands (+26 vs -26, s0 preventability, co-defender human blunders, DD vs PIMC).
5. Detailed trace summaries for canonical smoking-gun hands.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RANK_ORDER = {r: i for i, r in enumerate("23456789TJQKA")}
WORLD_RE = re.compile(r"(\d+)/(\d+)u,\s*(\d+)w")


def resolve_trick(leader: int, cards: list[str]) -> tuple[int, int]:
    lead_suit = cards[0][1]
    best_i = 0
    best_r = RANK_ORDER[cards[0][0]]
    pts = 0
    for i, c in enumerate(cards):
        if c == "QS":
            pts += 13
        elif c[1] == "H":
            pts += 1
        if c[1] == lead_suit and RANK_ORDER[c[0]] > best_r:
            best_r = RANK_ORDER[c[0]]
            best_i = i
    return (leader + best_i) % 4, pts


def load_complete_hands(path: Path) -> list[dict[str, Any]]:
    hands: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["_line"] = idx
            if len(r.get("completed_tricks") or []) == 13:
                hands.append(r)
    return hands


def reconstruct_post_hands(ct: list[dict[str, Any]]) -> list[set[str]]:
    rem = [set() for _ in range(4)]
    for t in ct:
        leader = t["leader"]
        for i, c in enumerate(t["cards"]):
            rem[(leader + i) % 4].add(c)
    return rem


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def audit_pass_seat_mapping(hands: list[dict[str, Any]]) -> None:
    section("1. PASS-DIRECTION -> ACTUAL SEAT MAPPING VERIFICATION")
    pass_seat_counts: dict[str, Counter] = defaultdict(Counter)
    recv_seat_counts: dict[str, Counter] = defaultdict(Counter)
    pdir_fb_counts: Counter = Counter()
    mismatches = []
    expected_map = {"left": 1, "across": 2, "right": 3}

    for r in hands:
        pd = r.get("pass_dir") or "unknown"
        card_seat: dict[str, int] = {}
        for t in r["completed_tricks"]:
            for i, c in enumerate(t["cards"]):
                card_seat[c] = (t["leader"] + i) % 4
        exp = expected_map.get(pd)
        for c in r.get("passed_out") or []:
            s = card_seat.get(c, -1)
            pass_seat_counts[pd][s] += 1
            if exp is not None and s != exp:
                mismatches.append((r["_line"], pd, c, s, exp))
        for c in r.get("received") or []:
            s = card_seat.get(c, -1)
            recv_seat_counts[pd][s] += 1
        for d in r.get("decisions") or []:
            if d.get("mode") == "pass":
                pdir_fb_counts[(pd, bool(d.get("pass_dir_fallback")))] += 1

    total_passed = sum(sum(c.values()) for c in pass_seat_counts.values())
    total_recv = sum(sum(c.values()) for c in recv_seat_counts.values())
    for pd in ["left", "right", "across", "hold"]:
        if pd in pass_seat_counts:
            print(f"  passed_out  pass_dir={pd:6s} -> actual seat played: {dict(pass_seat_counts[pd])}")
    for pd in ["left", "right", "across", "hold"]:
        if pd in recv_seat_counts:
            print(f"  received    pass_dir={pd:6s} -> actual seat played: {dict(recv_seat_counts[pd])}")
    print(f"  Total passed cards verified: {total_passed} | Mismatches vs (left->1, across->2, right->3): {len(mismatches)}")
    print(f"  Total received cards verified: {total_recv} (all seat 0? {all(list(c.keys()) == [0] for c in recv_seat_counts.values() if c)})")
    print(f"  pass_dir_fallback counts: {dict(sorted(pdir_fb_counts.items()))}")


def audit_pass_dir_right(hands: list[dict[str, Any]]) -> None:
    section("2. PASS_DIR=RIGHT QS CAPTURE & PASSING ASYMMETRY FORENSICS")
    stats = {}
    for pd in ["left", "right", "across", "hold"]:
        arr = [r for r in hands if r.get("pass_dir") == pd]
        n = len(arr)
        if not n:
            continue
        ate_by_seat = [0, 0, 0, 0]
        holder_when_s0_ate = Counter()
        method_when_s0_ate = Counter()
        recv_qs_tot = 0
        recv_qs_ate = 0
        pass_qs_tot = 0
        pass_qs_ate = 0
        init_qs_tot = 0
        post_qs_tot = 0
        pass_aks_cards = 0
        void_cd_created = 0
        raw_pts_sum = 0
        delta_pts_sum = 0
        delta_n = 0

        for r in arr:
            ct = r["completed_tricks"]
            pts = [0, 0, 0, 0]
            card_seat = {}
            qs_info = None
            for ti, t in enumerate(ct):
                w, p = resolve_trick(t["leader"], t["cards"])
                pts[w] += p
                for i, c in enumerate(t["cards"]):
                    card_seat[c] = (t["leader"] + i) % 4
                if "QS" in t["cards"]:
                    qs_info = (ti, t["leader"], t["cards"], w)
            raw_pts_sum += pts[0]
            s0, s1 = r.get("start_match_scores"), r.get("end_match_scores")
            if s0 and s1 and len(s0) == 4 and len(s1) == 4:
                delta_pts_sum += s1[0] - s0[0]
                delta_n += 1

            po = set(r.get("passed_out") or [])
            rv = set(r.get("received") or [])
            ih = set(r.get("initial_hand") or [])
            ph = set(r.get("post_pass_hand") or [])
            kept = ih - po
            if "QS" in ih:
                init_qs_tot += 1
            if "QS" in po:
                pass_qs_tot += 1
            if "QS" in rv:
                recv_qs_tot += 1
            if "QS" in ph:
                post_qs_tot += 1
            pass_aks_cards += sum(1 for c in po if c in ("AS", "KS"))
            if any(any(c[1] == s for c in ih) and not any(c[1] == s for c in kept) for s in "CD"):
                void_cd_created += 1

            if qs_info:
                _, leader, cards, w = qs_info
                ate_by_seat[w] += 1
                if w == 0:
                    qs_seat = card_seat["QS"]
                    holder_when_s0_ate[qs_seat] += 1
                    lead_suit = cards[0][1]
                    if qs_seat == 0:
                        method_when_s0_ate["s0_held_QS"] += 1
                    elif lead_suit == "S":
                        method_when_s0_ate[f"spade_trick_from_s{qs_seat}"] += 1
                    else:
                        method_when_s0_ate[f"offsuit_slough_by_s{qs_seat}"] += 1
                    if "QS" in rv:
                        recv_qs_ate += 1
                    if "QS" in po:
                        pass_qs_ate += 1

        p0 = ate_by_seat[0] / n
        z_vs_25 = (p0 - 0.25) / math.sqrt(0.25 * 0.75 / n)
        stats[pd] = (ate_by_seat[0], n)
        print(
            f"  {pd:6s} n={n:2d} | s0_ateQS={ate_by_seat[0]:2d} ({100*p0:4.1f}%, z25={z_vs_25:+.2f}) "
            f"| seats={[f'{100*x/n:.1f}%' for x in ate_by_seat]} "
            f"| raw={raw_pts_sum/n:.2f} delta={delta_pts_sum/max(delta_n,1):.2f}"
        )
        print(
            f"         initQS={init_qs_tot:2d} passQS={pass_qs_tot:2d} (ate={pass_qs_ate}) "
            f"recvQS={recv_qs_tot:2d} (ate={recv_qs_ate}/{recv_qs_tot}={100*recv_qs_ate/max(recv_qs_tot,1):.1f}%) "
            f"postQS={post_qs_tot:2d} | passAKS={pass_aks_cards/n:.2f}/h voidCD={100*void_cd_created/n:.1f}%"
        )
        print(
            f"         when_s0_ateQS: holder={dict(sorted(holder_when_s0_ate.items()))} "
            f"methods={dict(method_when_s0_ate.most_common(5))}"
        )

    k_r, n_r = stats["right"]
    k_la = stats["left"][0] + stats["across"][0]
    n_la = stats["left"][1] + stats["across"][1]
    p_pool = (k_r + k_la) / (n_r + n_la)
    z_r_la = (k_r / n_r - k_la / n_la) / math.sqrt(p_pool * (1 - p_pool) * (1 / n_r + 1 / n_la))
    print(f"\n  Two-proportion z-test: Right ({k_r}/{n_r}={100*k_r/n_r:.1f}%) vs Left+Across ({k_la}/{n_la}={100*k_la/n_la:.1f}%): z = {z_r_la:+.2f}")


def audit_dd_deadline_truncation(hands: list[dict[str, Any]]) -> None:
    section("3. ENDGAME DD 108ms DEADLINE TRUNCATION AUDIT (ALL COMPLETE HANDS)")
    by_trick: dict[int, dict[str, Any]] = {}
    for r in hands:
        for d in r.get("decisions") or []:
            if d.get("mode") != "play" or not d.get("is_dd"):
                continue
            ti = d.get("trick_idx")
            cands = d.get("move_candidates") or []
            reason = cands[0].get("reason", "") if cands else ""
            if any(x in reason for x in ("forced legal move", "Normal /", "StopMoon", "WatchMoon", "ShootMoon")):
                continue
            st = by_trick.setdefault(
                ti,
                {"n": 0, "exact": 0, "le12": 0, "gt12": 0, "zero": 0, "worlds": [], "ms": []},
            )
            st["n"] += 1
            if d.get("elapsed_ms") is not None:
                st["ms"].append(d["elapsed_ms"])
            if "DD deadline" in reason:
                st["zero"] += 1
                st["worlds"].append(0)
            elif "DD-Exact" in reason:
                st["exact"] += 1
                m = WORLD_RE.search(reason)
                if m:
                    st["worlds"].append(int(m.group(3)))
            elif "DD-Mixed" in reason:
                m = WORLD_RE.search(reason)
                w = int(m.group(3)) if m else 0
                st["worlds"].append(w)
                if w <= 12:
                    st["le12"] += 1
                else:
                    st["gt12"] += 1
            else:
                m = WORLD_RE.search(reason)
                if m:
                    st["worlds"].append(int(m.group(3)))

    print("  trick |   n | DD-Exact      | DD-Mixed <=12w | DD-Mixed >12w | 0w Deadline | med_w | med_ms / p90_ms")
    for ti in sorted(by_trick):
        st = by_trick[ti]
        n = st["n"]
        ws = sorted(st["worlds"])
        ms = sorted(st["ms"])
        med_w = ws[len(ws) // 2] if ws else 0
        med_ms = ms[len(ms) // 2] if ms else 0
        p90_ms = ms[int(0.9 * (len(ms) - 1))] if ms else 0
        print(
            f"    t{ti:02d} | {n:3d} | {st['exact']:3d} ({100*st['exact']/n:5.1f}%) "
            f"| {st['le12']:4d} ({100*st['le12']/n:5.1f}%)  "
            f"| {st['gt12']:4d} ({100*st['gt12']/n:5.1f}%) "
            f"| {st['zero']:3d} ({100*st['zero']/n:4.1f}%) "
            f"| {med_w:5d} | {med_ms:5.0f}ms / {p90_ms:5.0f}ms"
        )


def audit_moon_defense(hands: list[dict[str, Any]]) -> None:
    section("4. SHOT-AGAINST MOON DEFENSE TAXONOMY (+26 vs -26, PREVENTABILITY, CO-DEFENDERS)")
    sa_records = []
    sf_count = 0
    total_raw_pts_0 = 0
    total_delta_pts_0 = 0
    delta_hands = 0

    for r in hands:
        ct = r["completed_tricks"]
        pts = [0, 0, 0, 0]
        for t in ct:
            w, p = resolve_trick(t["leader"], t["cards"])
            pts[w] += p
        total_raw_pts_0 += pts[0]
        s0, s1 = r.get("start_match_scores"), r.get("end_match_scores")
        delta = [s1[i] - s0[i] for i in range(4)] if (s0 and s1 and len(s0) == 4 and len(s1) == 4) else None
        if delta is not None:
            total_delta_pts_0 += delta[0]
            delta_hands += 1

        sh = next((i for i in range(4) if pts[i] == 26), None)
        if sh == 0:
            sf_count += 1
            continue
        if sh not in (1, 2, 3):
            continue

        sign = "+26" if (delta and delta[0] == 26) else ("-26" if (delta and delta[0] == 0) else "?")
        rem = reconstruct_post_hands(ct)
        decs = {d["trick_idx"]: d for d in (r.get("decisions") or []) if d.get("mode") == "play"}

        sh_wins = []
        for ti, t in enumerate(ct):
            w, p = resolve_trick(t["leader"], t["cards"])
            if w == sh:
                win_c = t["cards"][(sh - t["leader"]) % 4]
                sh_wins.append((ti, t["cards"][0][1], win_c, p))

        s0_direct = []
        s0_slough_stop = []
        s0_slough_stop_after_pts = []
        s0_fed_qs = None
        opp_direct = []
        opp_slough_stop = []
        opp_qs = []
        t6_dd_worlds = None

        cur_pts = [0, 0, 0, 0]
        for ti, t in enumerate(ct):
            leader, cards = t["leader"], t["cards"]
            lead_suit = cards[0][1]
            w, p = resolve_trick(leader, cards)
            win_c = cards[(w - leader) % 4]
            d = decs.get(ti)

            if ti == 6 and d and d.get("is_dd"):
                cands = d.get("move_candidates") or []
                reason = cands[0].get("reason", "") if cands else ""
                m = WORLD_RE.search(reason)
                if m:
                    t6_dd_worlds = int(m.group(3))
                elif "DD deadline" in reason:
                    t6_dd_worlds = 0

            for i, c in enumerate(cards):
                seat = (leader + i) % 4
                if seat == sh:
                    continue
                if w == sh and p > 0 and c[1] == lead_suit and win_c[1] == lead_suit:
                    higher = sorted(
                        [x for x in rem[seat] if x[1] == lead_suit and RANK_ORDER[x[0]] > RANK_ORDER[win_c[0]]],
                        key=lambda x: RANK_ORDER[x[0]],
                    )
                    if higher:
                        ev = (ti, f"s{seat}", c, higher, win_c, p, cur_pts[sh], d.get("is_dd") if (seat == 0 and d) else None)
                        if seat == 0:
                            s0_direct.append(ev)
                        else:
                            opp_direct.append(ev)
                if c[1] != lead_suit:
                    later = [
                        (lti, lwc)
                        for (lti, ls, lwc, _lp) in sh_wins
                        if lti > ti and ls == c[1] and RANK_ORDER[c[0]] > RANK_ORDER[lwc[0]]
                    ]
                    if later:
                        ev = (ti, f"s{seat}", c, later[0], cur_pts[sh], d.get("is_dd") if (seat == 0 and d) else None)
                        if seat == 0:
                            s0_slough_stop.append(ev)
                            if cur_pts[sh] > 0:
                                s0_slough_stop_after_pts.append(ev)
                        else:
                            opp_slough_stop.append(ev)
                    if c == "QS" and w == sh:
                        if seat == 0:
                            s0_fed_qs = (ti, cur_pts[sh])
                        else:
                            opp_qs.append((ti, f"s{seat}", cur_pts[sh]))

            for i, c in enumerate(cards):
                rem[(leader + i) % 4].discard(c)
            cur_pts[w] += p

        pass_recip = {"left": 1, "across": 2, "right": 3}.get(r.get("pass_dir"))
        passed_to_sh = r.get("passed_out") if pass_recip == sh else []
        sa_records.append(
            {
                "line": r["_line"],
                "pdir": r.get("pass_dir"),
                "sh": sh,
                "sign": sign,
                "scores": s0,
                "end_scores": s1,
                "target": r.get("target_score"),
                "passed_to_sh": passed_to_sh,
                "s0_direct": s0_direct,
                "s0_slough_stop": s0_slough_stop,
                "s0_slough_stop_after_pts": s0_slough_stop_after_pts,
                "s0_fed_qs": s0_fed_qs,
                "opp_direct": opp_direct,
                "opp_slough_stop": opp_slough_stop,
                "opp_qs": opp_qs,
                "t6_dd_worlds": t6_dd_worlds,
            }
        )

    n_all = len(hands)
    plus26 = [x for x in sa_records if x["sign"] == "+26"]
    minus26 = [x for x in sa_records if x["sign"] == "-26"]
    print(f"  Complete 13-trick hands: {n_all}")
    print(f"  Shot-for (nickitak):     {sf_count}/{n_all} ({100*sf_count/n_all:.2f}%)")
    print(
        f"  Shot-against TOTAL:      {len(sa_records)}/{n_all} ({100*len(sa_records)/n_all:.2f}%) "
        f"-> +26: {len(plus26)} ({100*len(plus26)/n_all:.2f}%, +{26*len(plus26)/n_all:.2f} pts/hand) "
        f"| -26: {len(minus26)} ({100*len(minus26)/n_all:.2f}%, 0 raw pts to s0)"
    )
    print(f"  Avg raw pts/hand (s0):   {total_raw_pts_0/n_all:.2f} | Avg match-delta pts/hand (s0): {total_delta_pts_0/max(delta_hands,1):.2f}")

    for label, sub in [("ALL SHOT-AGAINST", sa_records), ("+26 HARMFUL MOONS", plus26), ("-26 SELF-SUBTRACT MOONS", minus26)]:
        m = len(sub)
        if not m:
            continue
        c_s0_dir = sum(1 for x in sub if x["s0_direct"])
        c_s0_dir_dd = sum(1 for x in sub if any(e[7] is True for e in x["s0_direct"]))
        c_s0_sl = sum(1 for x in sub if x["s0_slough_stop"])
        c_s0_sl_after = sum(1 for x in sub if x["s0_slough_stop_after_pts"])
        c_s0_sl_after_dd = sum(1 for x in sub if any(e[5] is True for e in x["s0_slough_stop_after_pts"]))
        c_opp_dir = sum(1 for x in sub if x["opp_direct"])
        c_opp_sl = sum(1 for x in sub if x["opp_slough_stop"])
        c_opp_qs = sum(1 for x in sub if x["opp_qs"])
        c_opp_any = sum(1 for x in sub if x["opp_direct"] or x["opp_slough_stop"] or x["opp_qs"])
        c_pass_sh = sum(1 for x in sub if x["passed_to_sh"])
        t6_le12 = sum(1 for x in sub if x["t6_dd_worlds"] is not None and x["t6_dd_worlds"] <= 12)
        t6_known = sum(1 for x in sub if x["t6_dd_worlds"] is not None)
        print(f"\n  --- {label} (n={m}) ---")
        print(f"    s0 missed direct point-trick stop:              {c_s0_dir:2d}/{m} ({100*c_s0_dir/m:4.1f}%) [in DD: {c_s0_dir_dd}]")
        print(f"    s0 sloughed future stopper (any trick):         {c_s0_sl:2d}/{m} ({100*c_s0_sl/m:4.1f}%)")
        print(f"    s0 sloughed future stopper AFTER sh_pts > 0:    {c_s0_sl_after:2d}/{m} ({100*c_s0_sl_after/m:4.1f}%) [in DD: {c_s0_sl_after_dd}]")
        print(f"    co-def human missed direct point-trick stop:    {c_opp_dir:2d}/{m} ({100*c_opp_dir/m:4.1f}%)")
        print(f"    co-def human sloughed future stopper:           {c_opp_sl:2d}/{m} ({100*c_opp_sl/m:4.1f}%)")
        print(f"    co-def human dumped QS off-suit onto shooter:   {c_opp_qs:2d}/{m} ({100*c_opp_qs/m:4.1f}%)")
        print(f"    co-def human ANY clear stop blunder:            {c_opp_any:2d}/{m} ({100*c_opp_any/m:4.1f}%)")
        print(f"    s0 passed 3 cards directly to shooter:          {c_pass_sh:2d}/{m} ({100*c_pass_sh/m:4.1f}%)")
        if t6_known:
            print(f"    t06 DD hit deadline at <=12 worlds:             {t6_le12:2d}/{t6_known} ({100*t6_le12/t6_known:4.1f}%)")

    section("5. KEY SMOKING-GUN HANDS (DECISION-LEVEL EVIDENCE)")
    spotlight = {6, 63, 77, 106, 231, 237, 272, 309, 351}
    by_line = {r["_line"]: r for r in hands}
    for x in sa_records:
        if x["line"] not in spotlight:
            continue
        r = by_line[x["line"]]
        print(
            f"\n  L{x['line']} | pdir={x['pdir']} sh=s{x['sh']} {x['sign']} "
            f"| scores={x['scores']}->{x['end_scores']}/{x['target']} | passed={r.get('passed_out')}"
        )
        if x["s0_direct"]:
            print(f"    s0_direct_stop_missed:  {x['s0_direct']}")
        if x["s0_slough_stop_after_pts"]:
            print(f"    s0_slough_stop_pts>0:   {x['s0_slough_stop_after_pts']}")
        if x["opp_direct"]:
            print(f"    co_def_direct_missed:   {x['opp_direct']}")
        if x["opp_slough_stop"]:
            print(f"    co_def_slough_stopper:  {x['opp_slough_stop'][:3]}")
        if x["opp_qs"]:
            print(f"    co_def_dumped_QS:       {x['opp_qs']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ironheart live PlayOK moon-defense & PassDir=Right forensics.")
    parser.add_argument(
        "--live-hands",
        type=Path,
        default=Path("ml/data/live_hands.jsonl"),
        help="Path to live_hands.jsonl",
    )
    args = parser.parse_args()
    hands = load_complete_hands(args.live_hands)
    print(f"Loaded {len(hands)} complete 13-trick hands from {args.live_hands}")
    audit_pass_seat_mapping(hands)
    audit_pass_dir_right(hands)
    audit_dd_deadline_truncation(hands)
    audit_moon_defense(hands)


if __name__ == "__main__":
    main()
