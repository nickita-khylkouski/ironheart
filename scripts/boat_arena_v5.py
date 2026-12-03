#!/usr/bin/env python3
"""
Distributed Wave 3 Matched-Clock Arena (`ironheart arena-v5`) across N Boat xlarge boxes.

Each box calibrates its own local hardware CostTable once, then runs `procs_per_box`
disjoint `--first-family` slices concurrently (default 8 on 16-core EPYC to prevent
CPU contention on matched-clock budgets), returning exact combined paired family
differences vs Arm C (Wave 2 PIMC) with 10,000-resample 95% bootstrap CIs!
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

BOX_BIN = os.environ.get("BOAT_BIN", "/Users/nickita/.ascii/bin/box")


def ssh_box(box_id: str, script: str, timeout: int = 1800) -> str:
    b64 = base64.b64encode(script.encode()).decode()
    proc = subprocess.run(
        [BOX_BIN, "--no-update", "ssh", box_id, "--", f"echo {b64} | base64 -d | bash"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ssh {box_id} failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
        )
    return proc.stdout


def bootstrap_ci(diffs: np.ndarray, resamples: int = 10000, seed: int = 2026) -> Tuple[float, float, float]:
    n = len(diffs)
    mean = float(diffs.mean())
    if n <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def run_box_slices(
    box_id: str,
    slices: List[Tuple[int, int]],
    args: argparse.Namespace,
) -> List[dict]:
    t0 = time.time()
    model_flags = []
    if args.belief_model:
        model_flags.append(f"--belief-model {shlex.quote(args.belief_model)}")
    if args.play_model:
        model_flags.append(f"--play-model {shlex.quote(args.play_model)}")
    if args.pass_model:
        model_flags.append(f"--pass-model {shlex.quote(args.pass_model)}")
    mstr = " ".join(model_flags)
    vstr = ",".join(args.variants)
    cstr = ",".join(str(c) for c in args.clocks)

    lines = [
        "set -euo pipefail",
        "rm -rf /tmp/av5_out && mkdir -p /tmp/av5_out",
        f"{shlex.quote(args.binary)} arena-v5 --rules {args.rules} {mstr} "
        f"--calibrate-costs /tmp/av5_cost.json --calibration-samples {args.calibration_samples}",
        "PIDS=()",
    ]
    for si, (ff, nf) in enumerate(slices):
        cmd = (
            f"{shlex.quote(args.binary)} arena-v5 --rules {args.rules} --pool {args.pool} "
            f"--first-family {ff} --families {nf} --clocks {cstr} --variants {vstr} "
            f"--cost-table /tmp/av5_cost.json {mstr} "
            f"> /tmp/av5_out/slice_{si}.json &"
        )
        lines.append(cmd)
        lines.append("PIDS+=($!)")
    lines.append('for p in "${PIDS[@]}"; do wait "$p"; done')
    lines.append('python3 -c \'import glob,json; print(json.dumps([json.load(open(f)) for f in sorted(glob.glob("/tmp/av5_out/slice_*.json"))]))\'')

    out = ssh_box(box_id, "\n".join(lines), timeout=3600)
    # Last line is JSON array of slice ArenaReports
    for ln in reversed(out.splitlines()):
        ln = ln.strip()
        if ln.startswith("[") and ln.endswith("]"):
            reps = json.loads(ln)
            dt = time.time() - t0
            print(f"[arena-v5] DONE {box_id} ({dt:.1f}s) slices={len(reps)} families={sum(r['families'] for r in reps)}", flush=True)
            return reps
    raise RuntimeError(f"No JSON output from {box_id}:\n{out[-1500:]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed matched-clock arena-v5 on Boat fleet")
    ap.add_argument("--boxes", nargs="+", required=True)
    ap.add_argument("--binary", default="/tmp/ironheart_bin")
    ap.add_argument("--rules", default="playok75", choices=["playok75", "cardgames100"])
    ap.add_argument("--pool", default="development", choices=["development", "final"])
    ap.add_argument("--families", type=int, default=144, help="Total families (each family = 4 duplicate matches)")
    ap.add_argument("--first-family", type=int, default=0)
    ap.add_argument("--procs-per-box", type=int, default=8, help="Concurrent single-threaded arena-v5 procs per 16-core box")
    ap.add_argument("--clocks", nargs="+", type=int, default=[25])
    ap.add_argument("--variants", nargs="+", default=["A", "B", "C", "F"])
    ap.add_argument("--calibration-samples", type=int, default=12)
    ap.add_argument("--belief-model", default=None)
    ap.add_argument("--play-model", default=None)
    ap.add_argument("--pass-model", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    total_slots = len(args.boxes) * args.procs_per_box
    base = args.families // total_slots
    rem = args.families % total_slots
    box_slices: Dict[str, List[Tuple[int, int]]] = {b: [] for b in args.boxes}
    cur = args.first_family
    slot_i = 0
    for b in args.boxes:
        for _ in range(args.procs_per_box):
            nf = base + (1 if slot_i < rem else 0)
            if nf > 0:
                box_slices[b].append((cur, nf))
                cur += nf
            slot_i += 1

    active_boxes = [(b, sl) for b, sl in box_slices.items() if sl]
    print(
        f"[arena-v5] Launching {args.families} families ({args.families*4} matches/variant) "
        f"variants={args.variants} clocks={args.clocks}ms across {len(active_boxes)} Boat boxes "
        f"({sum(len(s) for _, s in active_boxes)} procs)...",
        flush=True,
    )
    t0 = time.time()
    all_reports: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_boxes)) as ex:
        futs = [ex.submit(run_box_slices, b, sl, args) for b, sl in active_boxes]
        for fut in concurrent.futures.as_completed(futs):
            all_reports.extend(fut.result())

    all_reports.sort(key=lambda r: r["first_family"])
    wall = time.time() - t0
    summary = {"families": args.families, "wall_s": round(wall, 1), "clocks": {}}

    for ms in args.clocks:
        by_mode: Dict[str, dict] = {}
        for rep in all_reports:
            clk = next(c for c in rep["clocks"] if c["budget_ms"] == ms)
            for arm in clk["arms"]:
                m = arm["mode"]
                e = by_mode.setdefault(
                    m,
                    {
                        "scores": [],
                        "decisions": 0,
                        "misses": 0.0,
                        "triggers": 0.0,
                        "p50": [],
                        "p95": [],
                        "p99": [],
                        "sbm": [],
                        "fcf": [],
                    },
                )
                e["scores"].extend(arm["family_scores"])
                d = arm["decisions"]
                e["decisions"] += d
                e["misses"] += arm["deadline_miss_rate"] * d
                e["triggers"] += arm["trigger_rate"] * d
                e["p50"].append(arm["p50_us"])
                e["p95"].append(arm["p95_us"])
                e["p99"].append(arm["p99_us"])
                if arm["trigger_rate"] > 0:
                    e["sbm"].append(arm["supported_bucket_mass"])
                    e["fcf"].append(arm["followups_changed_frac"])

        c_scores = np.array(by_mode["C_Wave2Pimc"]["scores"], dtype=np.float64)
        print(f"\n================ MATCHED-CLOCK ARENA-V5 ({ms}ms, {len(c_scores)} families = {len(c_scores)*4} matches/arm, {wall:.1f}s) ================")
        print(f"{'Variant':<26} {'MeanU01':>8} {'vs C (95% CI)':>24} {'Miss%':>7} {'Trig%':>7} {'p50/p95/p99 us':>18}")
        clk_sum = {}
        for m, e in by_mode.items():
            sc = np.array(e["scores"], dtype=np.float64)
            diff = sc - c_scores
            g, lo, hi = bootstrap_ci(diff)
            miss_pct = 100.0 * e["misses"] / max(1, e["decisions"])
            trig_pct = 100.0 * e["triggers"] / max(1, e["decisions"])
            p50 = int(np.median(e["p50"]))
            p95 = int(np.median(e["p95"]))
            p99 = int(np.median(e["p99"]))
            print(
                f"{m:<26} {sc.mean():>8.4f} {g:>+8.4f} [{lo:>+7.4f},{hi:>+7.4f}] "
                f"{miss_pct:>6.2f}% {trig_pct:>6.1f}% {p50:>5}/{p95:>5}/{p99:>5}"
            )
            clk_sum[m] = {
                "mean_u01": float(sc.mean()),
                "gain_vs_c": g,
                "ci95_vs_c": [lo, hi],
                "paired_var": float(diff.var(ddof=1)) if len(diff) > 1 else 0.0,
                "miss_rate": e["misses"] / max(1, e["decisions"]),
                "trigger_rate": e["triggers"] / max(1, e["decisions"]),
                "p50_us": p50,
                "p95_us": p95,
                "p99_us": p99,
            }
        summary["clocks"][str(ms)] = clk_sum

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[arena-v5] Wrote summary JSON -> {args.json_out}")


if __name__ == "__main__":
    main()
