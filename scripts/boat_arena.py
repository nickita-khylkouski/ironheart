#!/usr/bin/env python3
"""
IronHeart v5 Distributed Boat Arena & Fleet Sync Orchestrator.

Runs massive unseen-seed duplicate arenas (`arena` or `arena-v5`) across N
Boat xlarge sandboxes (16 physical AMD EPYC cores each, e.g., 20 boxes = 320
cores), syncing models/binaries over datacenter HTTPS from a master box and
aggregating exact duplicate-set / family-level paired bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BOX_BIN = os.environ.get("BOAT_BIN", "/Users/nickita/.ascii/bin/box")


def run_box(args: List[str], timeout: int = 300) -> str:
    cmd = [BOX_BIN, "--no-update"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"box {' '.join(args)} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def ssh_script(box_id: str, script: str, timeout: int = 600) -> str:
    b64 = base64.b64encode(script.encode()).decode()
    return run_box(["ssh", box_id, "--", f"bash -lc 'echo {b64} | base64 -d | bash'"], timeout=timeout)


def ensure_master_http(master_id: str, serve_dir: str, port: int = 9091) -> str:
    script = f"""set -euo pipefail
if [ -f /tmp/http{port}.pid ]; then kill -9 $(cat /tmp/http{port}.pid) 2>/dev/null || true; fi
nohup python3 -m http.server {port} --directory {serve_dir} > /tmp/http{port}.log 2>&1 </dev/null &
echo $! > /tmp/http{port}.pid
sleep 0.5
curl -sfI http://127.0.0.1:{port}/ > /dev/null
"""
    ssh_script(master_id, script, timeout=60)
    out = run_box(["host", "--public", "--json", master_id, str(port)], timeout=60)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                ev = json.loads(line)
                if "url" in ev:
                    return ev["url"].rstrip("/")
            except json.JSONDecodeError:
                pass
    raise RuntimeError(f"Could not extract URL for port {port}:\n{out}")


def sync_binary_and_models(master_id: str, workers: List[str], models: List[str], rebuild_master: bool) -> str:
    """Pull origin/main + rebuild on master (if requested), expose binary+models on 9091, sync to all workers."""
    if rebuild_master:
        print(f"[arena] Pulling origin/main & building native release binary on master {master_id}...", flush=True)
        t0 = time.time()
        ssh_script(
            master_id,
            """set -euo pipefail
cd /home/user/ironheart
git pull --ff-only origin main
RUSTFLAGS="-C target-cpu=native" cargo build --release
mkdir -p /tmp/boat_dist/models
cp target/release/ironheart /tmp/boat_dist/ironheart
""",
            timeout=300,
        )
        print(f"[arena] Master binary rebuilt in {time.time() - t0:.1f}s", flush=True)
    else:
        ssh_script(
            master_id,
            """set -euo pipefail
cd /home/user/ironheart
mkdir -p /tmp/boat_dist/models
cp target/release/ironheart /tmp/boat_dist/ironheart
""",
            timeout=60,
        )

    model_copies = []
    for m in models:
        bn = os.path.basename(m)
        model_copies.append(f"cp -f '{m}' '/tmp/boat_dist/models/{bn}'")
    if model_copies:
        ssh_script(master_id, "set -euo pipefail\n" + "\n".join(model_copies), timeout=60)

    url = ensure_master_http(master_id, "/tmp/boat_dist", 9091)
    print(f"[arena] Distributing binary + {len(models)} model(s) from {url} to {len(workers)} boxes...", flush=True)

    def _sync_one(bid: str) -> None:
        m_cmds = "\n".join(
            f"curl -sfS '{url}/models/{os.path.basename(m)}' -o '/home/user/ironheart/models/{os.path.basename(m)}'"
            for m in models
        )
        ssh_script(
            bid,
            f"""set -euo pipefail
mkdir -p /home/user/ironheart/target/release /home/user/ironheart/models
curl -sfS '{url}/ironheart' -o /home/user/ironheart/target/release/ironheart.tmp
chmod +x /home/user/ironheart/target/release/ironheart.tmp
mv -f /home/user/ironheart/target/release/ironheart.tmp /home/user/ironheart/target/release/ironheart
{m_cmds}
""",
            timeout=120,
        )

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(workers), 20)) as ex:
        list(ex.map(_sync_one, workers))
    print(f"[arena] Synced {len(workers)} boxes in {time.time() - t0:.1f}s", flush=True)
    return url


def mean_ci_95(values: List[float]) -> Tuple[float, float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = sum(values) / n
    if n == 1:
        return m, 0.0, m, m
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    se = math.sqrt(var / n)
    return m, se, m - 1.96 * se, m + 1.96 * se


def elo_from_winrate(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return 400.0 * math.log10((3.0 * p) / (1.0 - p))


def run_distributed_arena(args: argparse.Namespace) -> None:
    workers = list(args.boxes)
    models = [p for p in (args.belief_model, args.play_model, args.pass_model) if p]
    if not args.skip_sync:
        sync_binary_and_models(args.master, workers, models, rebuild_master=args.rebuild)

    n = len(workers)
    base = args.sets // n
    rem = args.sets % n
    slices = []
    for i, bid in enumerate(workers):
        s = base + (1 if i < rem else 0)
        if s > 0:
            # Distinct non-overlapping seed per box for independent duplicate sets
            box_seed = args.seed + i * 100_003
            slices.append((i, bid, s, box_seed))

    def _run_slice(item: Tuple[int, str, int, int]) -> Dict[str, Any]:
        idx, bid, sets_n, bseed = item
        flags = [
            f"--challenger {args.challenger}",
            f"--defender {args.defender}",
            f"--sets {sets_n}",
            f"--seed {bseed}",
            f"--objective {args.objective}",
            f"--json-out /tmp/arena_out_{idx}.json",
        ]
        if args.allow_moon_minus_26:
            flags.append("--allow-moon-minus-26")
        if args.target is not None:
            flags.append(f"--target {args.target}")
        if args.belief_model:
            flags.append(f"--belief-model /home/user/ironheart/models/{os.path.basename(args.belief_model)}")
        if args.play_model:
            flags.append(f"--play-model /home/user/ironheart/models/{os.path.basename(args.play_model)}")
        if args.pass_model:
            flags.append(f"--pass-model /home/user/ironheart/models/{os.path.basename(args.pass_model)}")
        if args.extra_flags:
            flags.append(args.extra_flags)
        flag_str = " ".join(flags)
        t0 = time.time()
        out = ssh_script(
            bid,
            f"""set -euo pipefail
cd /home/user/ironheart
./target/release/ironheart arena {flag_str} > /tmp/arena_stdout_{idx}.txt
cat /tmp/arena_out_{idx}.json
""",
            timeout=540,
        )
        # Extract JSON object from stdout
        start = out.find("{")
        if start < 0:
            raise RuntimeError(f"No JSON in output from {bid}:\n{out[:500]}")
        rep = json.loads(out[start:])
        rep["_box_id"] = bid
        rep["_elapsed_s"] = round(time.time() - t0, 1)
        return rep

    print(
        f"[arena] Running {args.challenger} vs 3x {args.defender} ({args.sets} duplicate sets = "
        f"{args.sets * 4} matches, objective={args.objective}) across {len(slices)} Boat xlarge boxes "
        f"({len(slices) * 16} EPYC cores)...",
        flush=True,
    )
    t_all = time.time()
    reports = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slices)) as ex:
        futs = {ex.submit(_run_slice, sl): sl for sl in slices}
        for fut in concurrent.futures.as_completed(futs):
            rep = fut.result()
            reports.append(rep)
            st = rep["stats"]
            pw = st.get("pairwise_score_per_match")
            pw_str = f" pairwise={pw:.2f}" if pw is not None else ""
            print(
                f"[arena]   DONE {rep['_box_id']} ({rep['_elapsed_s']}s) "
                f"matches={st['total_matches']} win={st['win_rate']*100:.2f}%{pw_str}",
                flush=True,
            )

    # Aggregate set-level paired stats across all boxes
    all_sets = []
    for rep in reports:
        all_sets.extend(rep.get("sets", []))
    total_matches = sum(r["stats"]["total_matches"] for r in reports)
    win_rates = [s["win_rate"] for s in all_sets]
    wr_m, wr_se, wr_lo, wr_hi = mean_ci_95(win_rates)
    elo_m = elo_from_winrate(wr_m)
    elo_lo = elo_from_winrate(wr_lo)
    elo_hi = elo_from_winrate(wr_hi)

    pw_vals = [s["pairwise_score"] for s in all_sets if s.get("pairwise_score") is not None]
    pw_m, pw_se, pw_lo, pw_hi = mean_ci_95(pw_vals) if pw_vals else (None, None, None, None)

    avg_pts_c = sum(r["stats"]["avg_points_per_hand_challenger"] * r["stats"]["total_matches"] for r in reports) / max(1, total_matches)
    avg_pts_d = sum(r["stats"]["avg_points_per_hand_defenders"] * r["stats"]["total_matches"] for r in reports) / max(1, total_matches)
    qs_c = sum(r["stats"]["qs_rate_challenger"] * r["stats"]["total_matches"] for r in reports) / max(1, total_matches)
    qs_d = sum(r["stats"]["qs_rate_defenders"] * r["stats"]["total_matches"] for r in reports) / max(1, total_matches)

    print("\n================ COMBINED BOAT FLEET ARENA REPORT ================", flush=True)
    print(f"Matchup   : {args.challenger} vs 3x {args.defender} (objective={args.objective}, moon-26={args.allow_moon_minus_26})")
    print(f"Models    : belief={args.belief_model} play={args.play_model} pass={args.pass_model}")
    print(f"Scale     : {len(all_sets)} duplicate sets = {total_matches} matches across {len(slices)} boxes ({time.time() - t_all:.1f}s)")
    print(f"1st Place : {wr_m*100:.2f}% ± {1.96*wr_se*100:.2f}%  (95% CI [{wr_lo*100:.2f}%, {wr_hi*100:.2f}%])")
    print(f"1st Elo   : {elo_m:+.1f}  (95% CI [{elo_lo:+.1f}, {elo_hi:+.1f}])")
    if pw_m is not None:
        print(f"Pairwise  : {pw_m:.3f} ± {1.96*pw_se:.3f} / match  (delta vs 25.0: {pw_m-25.0:+.3f}, 95% CI [{pw_lo:.3f}, {pw_hi:.3f}])")
    print(f"Pts/hand  : challenger {avg_pts_c:.3f} vs defenders {avg_pts_d:.3f}  |  Q♠ rate: {qs_c*100:.2f}% vs {qs_d*100:.2f}%")
    print("==================================================================\n", flush=True)

    if args.json_out:
        summary = {
            "challenger": args.challenger,
            "defender": args.defender,
            "objective": args.objective,
            "allow_moon_minus_26": args.allow_moon_minus_26,
            "models": {"belief": args.belief_model, "play": args.play_model, "pass": args.pass_model},
            "sets": len(all_sets),
            "matches": total_matches,
            "elapsed_s": round(time.time() - t_all, 1),
            "win_rate": {"mean": wr_m, "se": wr_se, "ci95": [wr_lo, wr_hi]},
            "elo": {"mean": elo_m, "ci95": [elo_lo, elo_hi]},
            "pairwise": None if pw_m is None else {"mean": pw_m, "se": pw_se, "delta_vs_25": pw_m - 25.0, "ci95": [pw_lo, pw_hi]},
            "avg_points_per_hand": {"challenger": avg_pts_c, "defenders": avg_pts_d},
            "qs_rate": {"challenger": qs_c, "defenders": qs_d},
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2))
        print(f"[arena] Wrote combined summary JSON -> {args.json_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed IronHeart arena across N Boat xlarge boxes")
    ap.add_argument("--master", required=True)
    ap.add_argument("--boxes", nargs="+", required=True)
    ap.add_argument("--challenger", default="gm-fast")
    ap.add_argument("--defender", default="gm-fast")
    ap.add_argument("--sets", type=int, default=400, help="Total duplicate sets across all boxes (x4 matches)")
    ap.add_argument("--seed", type=int, default=20269001)
    ap.add_argument("--objective", default="playok", choices=["wta", "playok"])
    ap.add_argument("--allow-moon-minus-26", action="store_true")
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--belief-model", default=None, help="Path on master box (e.g. /home/user/ironheart/models/belief_gen0_playok75.ihbn)")
    ap.add_argument("--play-model", default=None)
    ap.add_argument("--pass-model", default=None)
    ap.add_argument("--rebuild", action="store_true", help="git pull + cargo build --release on master first")
    ap.add_argument("--skip-sync", action="store_true", help="Skip distributing binary/models to worker boxes")
    ap.add_argument("--extra-flags", default="", help="Extra CLI flags passed verbatim to `ironheart arena`")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    run_distributed_arena(args)


if __name__ == "__main__":
    main()
