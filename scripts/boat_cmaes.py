#!/usr/bin/env python3
"""
IronHeart v5 Boat xlarge PlayOK75 Pairwise CMA-ES Orchestrator.

Launches neural-aware PlayOK75 Pairwise tuning (`ironheart tune`) on a Boat
`xlarge` sandbox (16 physical AMD EPYC cores, zero local CPU!), streams live
per-generation progress, and prints + saves the winning weights JSON locally.

Examples:
  # Tune HeuristicWeights inside gm-fast with belief_gen0 + pass_gen0 on an existing box:
  python3 scripts/boat_cmaes.py --box <box_id> --mode gm-cma \
      --belief-model /home/user/ironheart/models/belief_gen0_playok75.ihbn \
      --pass-model /home/user/ironheart/models/pass_gen0_playok75.ihbn \
      --iters 20 --sets 32 --confirm-sets 80 \
      --out-weights weights/playok75_gm_cma.json

  # Tune SearchWeights on a fresh Boat xlarge box from a snapshot:
  python3 scripts/boat_cmaes.py --snapshot <snap_id> --cleanup --rebuild --mode search \
      --belief-model /home/user/ironheart/models/belief_gen0_playok75.ihbn \
      --pass-model /home/user/ironheart/models/pass_gen0_playok75.ihbn \
      --iters 16 --sets 24 --confirm-sets 64 \
      --out-weights weights/playok75_search_weights.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

BOX_BIN = os.environ.get("BOAT_BIN", "/Users/nickita/.ascii/bin/box")


def run_box(args: List[str], timeout: int = 300, retries: int = 3) -> str:
    cmd = [BOX_BIN, "--no-update"] + args
    last_err: Optional[str] = None
    for attempt in range(retries):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return proc.stdout
        msg = (
            f"box {' '.join(args)} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        last_err = msg
        if attempt + 1 < retries and any(
            tok in proc.stdout or tok in proc.stderr
            for tok in ("timed out", "could not reach", "502", "503")
        ):
            time.sleep(2.0 * (attempt + 1))
            continue
        raise RuntimeError(msg)
    raise RuntimeError(last_err or "box failed")


def ssh_script(box_id: str, script: str, timeout: int = 600) -> str:
    b64 = base64.b64encode(script.encode()).decode()
    return run_box(
        ["ssh", box_id, "--", f"bash -lc 'echo {b64} | base64 -d | bash'"],
        timeout=timeout,
    )


def ssh_stream(box_id: str, script: str) -> int:
    b64 = base64.b64encode(script.encode()).decode()
    cmd = [
        BOX_BIN,
        "--no-update",
        "ssh",
        box_id,
        "--",
        f"bash -lc 'echo {b64} | base64 -d | bash'",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait()


def create_xlarge_box(snapshot: str, box_type: str, ttl: int) -> str:
    out = run_box(
        ["new", "--type", box_type, "--from", snapshot, "--ttl", str(ttl), "--json"],
        timeout=180,
    )
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                ev = json.loads(line)
                if "id" in ev:
                    return str(ev["id"])
            except json.JSONDecodeError:
                pass
    raise RuntimeError(f"Could not parse sandbox ID from:\n{out}")


def delete_box(box_id: str) -> None:
    try:
        run_box(["delete", "--yes", box_id], timeout=60)
    except Exception as exc:
        print(f"[cmaes] warn: failed to delete {box_id}: {exc}", file=sys.stderr, flush=True)


def upload_text_file(box_id: str, local_path: Path, remote_path: str) -> None:
    b64 = base64.b64encode(local_path.read_bytes()).decode()
    remote_dir = os.path.dirname(remote_path) or "/tmp"
    ssh_script(
        box_id,
        f"""set -euo pipefail
mkdir -p {shlex.quote(remote_dir)}
echo {shlex.quote(b64)} | base64 -d > {shlex.quote(remote_path)}
""",
        timeout=60,
    )


def sync_from_master(master_id: str, worker_id: str, models: List[str], port: int = 9092) -> None:
    copies = [
        "set -euo pipefail",
        "mkdir -p /tmp/boat_cmaes_dist/models",
        "cp -f /home/user/ironheart/target/release/ironheart /tmp/boat_cmaes_dist/ironheart",
    ]
    for m in models:
        bn = os.path.basename(m)
        copies.append(f"cp -f {shlex.quote(m)} {shlex.quote(f'/tmp/boat_cmaes_dist/models/{bn}')}")
    copies.extend(
        [
            f"if [ -f /tmp/http{port}.pid ]; then kill -9 $(cat /tmp/http{port}.pid) 2>/dev/null || true; fi",
            f"nohup python3 -m http.server {port} --directory /tmp/boat_cmaes_dist > /tmp/http{port}.log 2>&1 </dev/null &",
            f"echo $! > /tmp/http{port}.pid",
            "sleep 0.5",
            f"curl -sfI http://127.0.0.1:{port}/ > /dev/null",
        ]
    )
    ssh_script(master_id, "\n".join(copies), timeout=90)
    out = run_box(["host", "--public", "--json", master_id, str(port)], timeout=60)
    url = None
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                ev = json.loads(line)
                if "url" in ev:
                    url = str(ev["url"]).rstrip("/")
                    break
            except json.JSONDecodeError:
                pass
    if not url:
        raise RuntimeError(f"Could not extract HTTP URL from master {master_id}:\n{out}")

    dl_lines = [
        "set -euo pipefail",
        "mkdir -p /home/user/ironheart/target/release /home/user/ironheart/models",
        f"curl -sfS {shlex.quote(f'{url}/ironheart')} -o /home/user/ironheart/target/release/ironheart.tmp",
        "chmod +x /home/user/ironheart/target/release/ironheart.tmp",
        "mv -f /home/user/ironheart/target/release/ironheart.tmp /home/user/ironheart/target/release/ironheart",
    ]
    for m in models:
        bn = os.path.basename(m)
        dl_lines.append(
            f"curl -sfS {shlex.quote(f'{url}/models/{bn}')} -o {shlex.quote(f'/home/user/ironheart/models/{bn}')}"
        )
    print(f"[cmaes] Syncing binary + {len(models)} model(s) from {master_id} -> {worker_id}...", flush=True)
    ssh_script(worker_id, "\n".join(dl_lines), timeout=180)


def run_remote_cmaes(args: argparse.Namespace) -> None:
    created_box = False
    box_id = args.box
    if not box_id:
        if not args.snapshot:
            raise SystemExit("Must pass either --box <id> or --snapshot <snap_id>.")
        print(
            f"[cmaes] Provisioning Boat {args.box_type} sandbox from snapshot {args.snapshot} (ttl={args.ttl}s)...",
            flush=True,
        )
        box_id = create_xlarge_box(args.snapshot, args.box_type, args.ttl)
        created_box = True
        print(f"[cmaes] Provisioned sandbox {box_id}", flush=True)

    try:
        models = [p for p in (args.belief_model, args.pass_model) if p]
        if args.master and args.master != box_id:
            sync_from_master(args.master, box_id, models)
            if args.belief_model:
                args.belief_model = f"/home/user/ironheart/models/{os.path.basename(args.belief_model)}"
            if args.pass_model:
                args.pass_model = f"/home/user/ironheart/models/{os.path.basename(args.pass_model)}"

        if args.rebuild:
            print(f"[cmaes] Pulling origin/main & building native release binary on {box_id}...", flush=True)
            t_b = time.time()
            ssh_script(
                box_id,
                """set -euo pipefail
cd /home/user/ironheart
git pull --ff-only origin main
RUSTFLAGS="-C target-cpu=native" cargo build --release
""",
                timeout=360,
            )
            print(f"[cmaes] Rebuilt release binary in {time.time() - t_b:.1f}s", flush=True)

        remote_init_w: Optional[str] = None
        if args.init_weights:
            p = Path(args.init_weights)
            if p.is_file():
                remote_init_w = "/tmp/cmaes_init_weights.json"
                upload_text_file(box_id, p, remote_init_w)
            else:
                remote_init_w = args.init_weights

        remote_init_sw: Optional[str] = None
        if args.init_search_weights:
            p = Path(args.init_search_weights)
            if p.is_file():
                remote_init_sw = "/tmp/cmaes_init_search_weights.json"
                upload_text_file(box_id, p, remote_init_sw)
            else:
                remote_init_sw = args.init_search_weights

        remote_out = "/tmp/cmaes_best_weights.json"
        remote_log = "/tmp/cmaes_telemetry.json"

        flags = [
            f"--mode {shlex.quote(args.mode)}",
            f"--objective {shlex.quote(args.objective)}",
            f"--iters {args.iters}",
            f"--sets {args.sets}",
            f"--confirm-sets {args.confirm_sets}",
            f"--spsa-c {args.spsa_c}",
            f"--spsa-a {args.spsa_a}",
            f"--anchor {shlex.quote(args.anchor)}",
            f"--seed {args.seed}",
            f"--out-weights {shlex.quote(remote_out)}",
            f"--log-out {shlex.quote(remote_log)}",
        ]
        if args.allow_moon_minus_26:
            flags.append("--allow-moon-minus-26")
        if args.target is not None:
            flags.append(f"--target {args.target}")
        if args.fine:
            flags.append("--fine")
        if args.no_league:
            flags.append("--no-league")
        if remote_init_w:
            flags.append(f"--init-weights {shlex.quote(remote_init_w)}")
        if remote_init_sw:
            flags.append(f"--init-search-weights {shlex.quote(remote_init_sw)}")
        if args.belief_model:
            flags.append(f"--belief-model {shlex.quote(args.belief_model)}")
        if args.pass_model:
            flags.append(f"--pass-model {shlex.quote(args.pass_model)}")

        cmd_line = f"{shlex.quote(args.binary)} tune " + " ".join(flags)
        print(f"[cmaes] Running on Boat {box_id} (16 EPYC cores, zero local CPU):", flush=True)
        print(f"[cmaes]   {cmd_line}", flush=True)

        t0 = time.time()
        rc = ssh_stream(
            box_id,
            f"""set -euo pipefail
cd /home/user/ironheart
rm -f {shlex.quote(remote_out)} {shlex.quote(remote_log)}
{cmd_line}
""",
        )
        if rc != 0:
            raise RuntimeError(f"Remote ironheart tune failed on {box_id} with exit code {rc}")
        elapsed = time.time() - t0
        print(f"\n[cmaes] Completed in {elapsed:.1f}s on {box_id}. Fetching winning weights...", flush=True)

        weights_txt = ssh_script(box_id, f"cat {shlex.quote(remote_out)}", timeout=60).strip()
        # Validate JSON
        weights_obj = json.loads(weights_txt)
        pretty = json.dumps(weights_obj, indent=2)

        out_path = Path(args.out_weights)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(pretty + "\n")

        if args.log_out:
            log_txt = ssh_script(box_id, f"cat {shlex.quote(remote_log)}", timeout=60).strip()
            log_path = Path(args.log_out)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(log_txt + "\n")
            print(f"[cmaes] Saved telemetry JSON -> {log_path}", flush=True)

        print(f"\n================ WINNING WEIGHTS ({out_path}) ================", flush=True)
        print(pretty, flush=True)
        print("==============================================================", flush=True)
    finally:
        if created_box and args.cleanup:
            print(f"[cmaes] Cleaning up temporary sandbox {box_id}...", flush=True)
            delete_box(box_id)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Launch PlayOK75 Pairwise CMA-ES tuning on a Boat xlarge box (16 EPYC cores)"
    )
    ap.add_argument("--box", default=None, help="Existing Boat box ID to run on")
    ap.add_argument("--snapshot", default=None, help="Snapshot ID to provision a fresh Boat xlarge box")
    ap.add_argument("--box-type", default="xlarge", help="Boat box size when provisioning (default: xlarge)")
    ap.add_argument("--ttl", type=int, default=7200, help="Sandbox TTL in seconds when provisioning")
    ap.add_argument("--cleanup", action="store_true", help="Delete provisioned sandbox on exit")
    ap.add_argument("--master", default=None, help="Optional master box ID to sync binary + models from")
    ap.add_argument("--rebuild", action="store_true", help="git pull + native cargo build --release before tuning")
    ap.add_argument("--binary", default="/home/user/ironheart/target/release/ironheart")

    ap.add_argument("--mode", default="gm-cma", choices=["cma", "gm-cma", "search", "pattern"])
    ap.add_argument("--objective", default="playok", choices=["playok", "wta"])
    ap.add_argument("--allow-moon-minus-26", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--sets", type=int, default=32)
    ap.add_argument("--confirm-sets", type=int, default=80)
    ap.add_argument("--spsa-c", type=float, default=0.22)
    ap.add_argument("--spsa-a", type=float, default=0.22)
    ap.add_argument("--anchor", default="gen6")
    ap.add_argument("--init-weights", default=None, help="Local or remote JSON path for initial HeuristicWeights")
    ap.add_argument("--init-search-weights", default=None, help="Local or remote JSON path for initial SearchWeights")
    ap.add_argument("--belief-model", default=None, help="Remote path to belief .ihbn on box (or master)")
    ap.add_argument("--pass-model", default=None, help="Remote path to pass .ihbn on box (or master)")
    ap.add_argument("--fine", action="store_true")
    ap.add_argument("--no-league", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out-weights", default="weights/playok75_tuned.json", help="Local path to save winning weights JSON")
    ap.add_argument("--log-out", default=None, help="Optional local path to save tuning telemetry JSON")

    args = ap.parse_args()
    run_remote_cmaes(args)


if __name__ == "__main__":
    main()
