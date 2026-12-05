#!/usr/bin/env python3
"""Pull and deduplicate high-Elo PlayOK spectated hands from our Boat spectator fleet.

Usage:
  python3 scripts/sync_boat_spectators.py
  python3 scripts/sync_boat_spectators.py --boxes bx_kj27azkg bx_4w6rebbb ...
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BX_BIN = "/Users/nickita/explainer-fleet/bx"
DEFAULT_BOXES = [
    "bx_kj27azkg",
    "bx_4w6rebbb",
    "bx_bhhsa9kw",
    "bx_g9rpsb5j",
    "bx_hkqyv6t9",
    "bx_w9ag4yjg",
]
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", nargs="+", default=DEFAULT_BOXES)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--keepalive",
        action="store_true",
        help="Also renew each box's rolling Boat TTL (--hours 5) so boxes stay alive overnight.",
    )
    args = ap.parse_args()

    from datetime import datetime
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_uids = set()
    existing_count = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                existing_count += 1
                try:
                    rec = json.loads(line)
                    uid = rec.get("hand_uid") or rec.get("id")
                    if uid:
                        seen_uids.add(uid)
                except Exception:
                    pass

    added_lines = []
    per_box_stats = []
    with tempfile.TemporaryDirectory(prefix="ironheart_spec_sync_") as tmpdir:
        for box in args.boxes:
            if args.keepalive:
                try:
                    subprocess.run(
                        [BX_BIN, "extend", box, "--hours", "5"],
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                except Exception:
                    pass
            dst = Path(tmpdir) / f"{box}.jsonl"
            res = subprocess.run(
                [BX_BIN, "scp", f"{box}:/tmp/spectated_hands.jsonl", str(dst)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res.returncode != 0 or not dst.exists():
                per_box_stats.append((box, 0, 0, "no_file_yet"))
                continue
            total_b = 0
            new_b = 0
            with dst.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_b += 1
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    uid = rec.get("hand_uid") or rec.get("id")
                    if uid and uid in seen_uids:
                        continue
                    if uid:
                        seen_uids.add(uid)
                    added_lines.append(line)
                    new_b += 1
            per_box_stats.append((box, total_b, new_b, "ok"))

    if added_lines:
        with out_path.open("a", encoding="utf-8") as f:
            for line in added_lines:
                f.write(line + "\n")

    print(f"[{ts}] Synced {len(args.boxes)} Boat spectator boxes -> {out_path}" + (" (keepalive=5h)" if args.keepalive else ""))
    for box, tot, new, st in per_box_stats:
        print(f"  {box}: {tot:4d} remote | +{new:4d} new unique ({st})")
    print(f"Corpus total: {existing_count} -> {existing_count + len(added_lines)} (+{len(added_lines)} new unique hands)")


if __name__ == "__main__":
    main()
