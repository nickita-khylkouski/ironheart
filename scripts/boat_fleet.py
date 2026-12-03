#!/usr/bin/env python3
"""
IronHeart v5 Boat Fleet Orchestrator.

Runs massive multi-box distributed `ironheart gen-data` across N xlarge Boat
sandboxes (16 physical AMD EPYC cores each, e.g., 20 boxes = 320 cores!),
streaming shards directly box-to-box into a master Boat trainer box over HTTPS
with zero Mac Mini / MacBook CPU or bandwidth load.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

BOX_BIN = os.environ.get("BOAT_BIN", "/Users/nickita/.ascii/bin/box")


def run_box(args: List[str], timeout: int = 120, retries: int = 4) -> str:
    cmd = [BOX_BIN, "--no-update"] + args
    last_err = None
    for attempt in range(retries):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return proc.stdout
        msg = f"box {' '.join(args)} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        last_err = msg
        if attempt + 1 < retries and ("timed out" in proc.stdout or "could not reach" in proc.stdout or "502" in proc.stdout or "503" in proc.stdout):
            time.sleep(2.0 * (attempt + 1))
            continue
        raise RuntimeError(msg)
    raise RuntimeError(last_err or "box failed")


def parse_json_lines(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def create_worker(snapshot: str, box_type: str, ttl: int) -> str:
    out = run_box(
        ["new", "--type", box_type, "--from", snapshot, "--ttl", str(ttl), "--json"],
        timeout=180,
    )
    events = parse_json_lines(out)
    for ev in reversed(events):
        if "id" in ev:
            return ev["id"]
    raise RuntimeError(f"Could not parse sandbox ID from:\n{out}")


def delete_worker(box_id: str) -> None:
    try:
        run_box(["delete", "--yes", box_id], timeout=60)
    except Exception as exc:
        print(f"[warn] failed to delete {box_id}: {exc}", file=sys.stderr)


def start_receiver(master_id: str, dest_dir: str, port: int, token: str) -> str:
    import base64
    receiver_py = f"""
import http.server, os, pathlib
DEST = pathlib.Path({dest_dir!r}).expanduser()
DEST.mkdir(parents=True, exist_ok=True)
TOKEN = {token!r}

class ReusableServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True

class Handler(http.server.BaseHTTPRequestHandler):
    def _handle_upload(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_response(403); self.end_headers(); return
        rel = self.path.lstrip("/")
        if ".." in rel or not rel:
            self.send_response(400); self.end_headers(); return
        n = int(self.headers.get("Content-Length", "0"))
        target = DEST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        rem = n
        with open(tmp, "wb") as f:
            while rem > 0:
                chunk = self.rfile.read(min(rem, 1024 * 1024))
                if not chunk:
                    break
                f.write(chunk)
                rem -= len(chunk)
        os.replace(tmp, target)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"OK {{n}}\\n".encode())
    def do_PUT(self):
        self._handle_upload()
    def do_POST(self):
        self._handle_upload()
    def do_GET(self):
        if self.headers.get("X-Token") == TOKEN:
            self.send_response(200); self.end_headers(); self.wfile.write(b"TOKEN_OK\\n")
        else:
            self.send_response(403); self.end_headers(); self.wfile.write(b"BAD_TOKEN\\n")
    def log_message(self, fmt, *args):
        pass

ReusableServer(("0.0.0.0", {port}), Handler).serve_forever()
"""
    b64 = base64.b64encode(receiver_py.encode()).decode()
    launcher = f"""set -e
if [ -f /tmp/ironheart_receiver.pid ]; then kill -9 $(cat /tmp/ironheart_receiver.pid) 2>/dev/null || true; fi
pkill -9 -f '[i]ronheart_shard_receiver.py' 2>/dev/null || true
fuser -k {port}/tcp 2>/dev/null || true
sleep 0.5
echo {b64} | base64 -d > /tmp/ironheart_shard_receiver.py
nohup python3 /tmp/ironheart_shard_receiver.py > /tmp/ironheart_receiver.log 2>&1 </dev/null &
echo $! > /tmp/ironheart_receiver.pid
sleep 0.8
curl -sf -H 'X-Token: {token}' http://127.0.0.1:{port}/ | grep -q TOKEN_OK
"""
    lb64 = base64.b64encode(launcher.encode()).decode()
    run_box(["ssh", master_id, "--", f"bash -lc 'echo {lb64} | base64 -d | bash'"], timeout=90)
    host_out = run_box(["host", "--public", "--json", master_id, str(port)], timeout=60)
    events = parse_json_lines(host_out)
    for ev in reversed(events):
        if "url" in ev:
            url = ev["url"].rstrip("/")
            # Verify public URL also responds with our exact token
            subprocess.run(["curl", "-sf", "-H", f"X-Token: {token}", f"{url}/"], check=True, stdout=subprocess.DEVNULL, timeout=30)
            return url
    for tok in host_out.split():
        if tok.startswith("https://"):
            url = tok.rstrip("/")
            subprocess.run(["curl", "-sf", "-H", f"X-Token: {token}", f"{url}/"], check=True, stdout=subprocess.DEVNULL, timeout=30)
            return url
    raise RuntimeError(f"Could not extract public URL from box host:\n{host_out}")


def run_worker_job(
    idx: int,
    box_id: str,
    kind: str,
    generation: int,
    first_game: int,
    games: int,
    seed: int,
    teacher: str,
    rules: str,
    workers_per_box: int,
    worlds: int | None,
    sample_rate: float,
    upload_url: str,
    token: str,
    subdir: str,
    binary: str = "./target/release/ironheart",
    belief_model: str | None = None,
    play_model: str | None = None,
    pass_model: str | None = None,
) -> Dict[str, object]:
    import base64
    if idx > 0:
        time.sleep(0.25 * idx)
    t0 = time.time()
    worlds_flag = f"--worlds {worlds}" if worlds is not None else ""
    model_flags = []
    if belief_model:
        model_flags.append(f"--belief-model {shlex.quote(belief_model)}")
    if play_model:
        model_flags.append(f"--play-model {shlex.quote(play_model)}")
    if pass_model:
        model_flags.append(f"--pass-model {shlex.quote(pass_model)}")
    model_str = " ".join(model_flags)
    script = f"""set -euo pipefail
cd /home/user/ironheart
OUT="/tmp/shards_{kind}_{idx}"
rm -rf "$OUT" && mkdir -p "$OUT"
{shlex.quote(binary)} gen-data \\
  --kind {kind} --generation {generation} \\
  --first-game {first_game} --games {games} \\
  --seed {seed} --teacher {teacher} --rules {rules} \\
  --workers {workers_per_box} {worlds_flag} --sample-rate {sample_rate} \\
  {model_str} \\
  --out "$OUT"
for f in "$OUT"/*.bin; do
  [ -f "$f" ] || continue
  bn=$(basename "$f")
  curl -sfS --retry 5 --retry-delay 2 -X PUT \\
    -H "Content-Type: application/octet-stream" \\
    -H "X-Token: {token}" \\
    --data-binary @"$f" \\
    "{upload_url}/{subdir}/$bn" > /dev/null
done
rm -rf "$OUT"
echo "WORKER_DONE idx={idx} box={box_id}"
"""
    b64 = base64.b64encode(script.encode()).decode()
    out = run_box(["ssh", box_id, "--", f"bash -lc 'echo {b64} | base64 -d | bash'"], timeout=3600)
    dt = time.time() - t0
    rec_line = [ln for ln in out.splitlines() if "records=" in ln or "records_per_sec=" in ln]
    return {"idx": idx, "box_id": box_id, "elapsed_s": round(dt, 1), "summary": " | ".join(rec_line)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run distributed IronHeart gen-data on N Boat xlarge boxes")
    ap.add_argument("--master", required=True, help="Master Boat sandbox ID receiving shards")
    ap.add_argument("--snapshot", default="ironheart-v5-epyc", help="Snapshot name for workers")
    ap.add_argument("--boxes", type=int, default=20, help="Number of concurrent worker boxes")
    ap.add_argument("--type", default="xlarge", help="Boat box type (default: xlarge)")
    ap.add_argument("--workers-per-box", type=int, default=16, help="Rayon workers per box")
    ap.add_argument("--ttl", type=int, default=7200, help="Worker sandbox TTL seconds")
    ap.add_argument("--kind", choices=["belief", "value", "play", "pass"], default=None)
    ap.add_argument("--games", type=int, default=None, help="Total games across all boxes (single-kind mode)")
    ap.add_argument("--seed", type=int, default=20260001)
    ap.add_argument(
        "--jobs",
        nargs="*",
        default=[],
        help="Multi-job specs kind:games:seed (e.g. belief:100000:20260001 value:500000:20260002)",
    )
    ap.add_argument("--generation", type=int, default=0)
    ap.add_argument("--first-game", type=int, default=0)
    ap.add_argument("--teacher", default="wave1")
    ap.add_argument("--rules", default="playok75")
    ap.add_argument("--worlds", type=int, default=None)
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--binary", default="./target/release/ironheart", help="Binary path on worker boxes")
    ap.add_argument("--belief-model", default=None, help="Path to belief .ihbn on worker boxes")
    ap.add_argument("--play-model", default=None, help="Path to play .ihbn on worker boxes")
    ap.add_argument("--pass-model", default=None, help="Path to pass .ihbn on worker boxes")
    ap.add_argument("--dest-dir", default="/home/user/ironheart/ml/data/gen0_playok75", help="Base dir on master box")
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--keep-workers", action="store_true", help="Do not delete worker boxes after completion")
    ap.add_argument("--reuse-boxes", nargs="*", default=[], help="Reuse existing worker box IDs")
    args = ap.parse_args()

    jobs: List[Tuple[str, int, int]] = []
    if args.jobs:
        for spec in args.jobs:
            k, g, s = spec.split(":")
            jobs.append((k, int(g), int(s)))
    elif args.kind and args.games:
        jobs.append((args.kind, args.games, args.seed))
    else:
        ap.error("Provide either --jobs kind:games:seed ... or --kind + --games")

    token = secrets.token_hex(16)
    print(f"[fleet] Starting HTTP receiver on master {args.master}:{args.port} -> {args.dest_dir}", flush=True)
    upload_url = start_receiver(args.master, args.dest_dir, args.port, token)
    print(f"[fleet] Receiver live at {upload_url}", flush=True)

    created_boxes: List[str] = []
    if args.reuse_boxes:
        worker_ids = list(args.reuse_boxes)
        print(f"[fleet] Reusing {len(worker_ids)} worker boxes: {worker_ids}", flush=True)
    else:
        print(f"[fleet] Provisioning {args.boxes} x {args.type} Boat sandboxes from snapshot '{args.snapshot}'...", flush=True)
        t_boot = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.boxes, 20)) as ex:
            futs = [ex.submit(create_worker, args.snapshot, args.type, args.ttl) for _ in range(args.boxes)]
            worker_ids = [f.result() for f in futs]
        created_boxes = list(worker_ids)
        print(f"[fleet] {len(worker_ids)} boxes ready ({len(worker_ids)*args.workers_per_box} cores) in {time.time() - t_boot:.1f}s", flush=True)

    errors = []
    try:
        for (kind, total_games, seed) in jobs:
            n = len(worker_ids)
            base = total_games // n
            rem = total_games % n
            slices: List[Tuple[int, str, int, int]] = []
            cur = args.first_game
            for i, bid in enumerate(worker_ids):
                g = base + (1 if i < rem else 0)
                if g > 0:
                    slices.append((i, bid, cur, g))
                    cur += g

            t_run = time.time()
            print(f"[fleet] === JOB kind={kind} games={total_games} seed={seed} across {len(slices)} boxes ({len(slices)*args.workers_per_box} cores) ===", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(slices)) as ex:
                fut_map = {
                    ex.submit(
                        run_worker_job,
                        i,
                        bid,
                        kind,
                        args.generation,
                        fg,
                        g,
                        seed,
                        args.teacher,
                        args.rules,
                        args.workers_per_box,
                        args.worlds,
                        args.sample_rate,
                        upload_url,
                        token,
                        kind,
                        args.binary,
                        args.belief_model,
                        args.play_model,
                        args.pass_model,
                    ): bid
                    for (i, bid, fg, g) in slices
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    bid = fut_map[fut]
                    try:
                        res = fut.result()
                        print(f"[fleet]   [{kind}] DONE {res['box_id']} ({res['elapsed_s']}s) {res['summary']}", flush=True)
                    except Exception as exc:
                        print(f"[fleet]   [{kind}] ERROR {bid}: {exc}", file=sys.stderr, flush=True)
                        errors.append((kind, bid, str(exc)))
            print(f"[fleet] === FINISHED kind={kind} games={total_games} in {time.time() - t_run:.1f}s ===", flush=True)
    finally:
        if created_boxes and not args.keep_workers:
            print(f"[fleet] Cleaning up {len(created_boxes)} temporary worker boxes...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(created_boxes), 20)) as ex:
                list(ex.map(delete_worker, created_boxes))

    if errors:
        print(f"[fleet] Completed with {len(errors)} errors", file=sys.stderr)
        sys.exit(1)
    print("[fleet] ALL JOBS SUCCEEDED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
