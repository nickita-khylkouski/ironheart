#!/usr/bin/env python3
"""
IronHeart Distributed Boat Gate Runner (`scripts/boat_gate.py`).

Runs high-precision duplicate-family WTA gates (128, 256, 512+ families; 4 matches/family)
across our Boat sandbox fleet with:
  - Weighted load balancing across boxes (default: `bx_duzy7bu9` at 0.7x share).
  - Automatic source sync + remote x86-64-v3 release build (`--sync-build`), optional remote
    unit tests (`--run-tests`), and datacenter HTTPS binary fan-out (`--sync-bin`).
  - Pre-flight IEEE CRC32 verification of binary and all model checkpoints across every box.
  - Chunked execution with automatic retry and live running Δ Elo / 95% CI / ETA progress.
  - Exact 10,000-resample family-paired bootstrap 95% CIs for Δ Elo, Δ p_first, Table Elo
    (both 4xGM and `--opp-zoo` Human-Zoo), Δ Q♠/100, Δ conceded moons/100, Δ own moons/100,
    and play/pass/deep_dd latency telemetry.

Examples:
  # Sync local src/, build on Boat, run unit tests, fan out binary to all 5 boxes:
  python3 scripts/boat_gate.py --sync-build --run-tests --sync-only

  # 256-family Human-Zoo A/A baseline for v11:
  python3 scripts/boat_gate.py --families 256 --opp-zoo --aa --label v11_zoo_aa

  # 256-family 4xGM dev gate for --alpha-mu-v2:
  python3 scripts/boat_gate.py --families 256 --label alpha_mu_v2_4xgm -- --alpha-mu-v2

  # 512-family Final promotion gate:
  python3 scripts/boat_gate.py --families 512 --pool final --label cand_final -- --alpha-mu-v2
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import random
import secrets
import shlex
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

BOX_BIN = os.environ.get("BOAT_BIN", "/Users/nickita/.ascii/bin/box")
DEFAULT_BOXES = [
    "bx_6b4km3ex",
    "bx_5m5pwf2m",
    "bx_hzb3qb28",
    "bx_rysfsvah",
    "bx_duzy7bu9",
]
DEFAULT_WEIGHTS: Dict[str, float] = {
    "bx_duzy7bu9": 0.75,
    "bx_5m5pwf2m": 0.92,
}
REPO_ROOT = Path(__file__).resolve().parent.parent
TRANSIENT_MARKERS = (
    "timed out",
    "could not reach",
    "502",
    "503",
    "504",
    "connection reset",
    "broken pipe",
    "unexpected eof",
    "kex_exchange_identification",
)


def _is_transient(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in TRANSIENT_MARKERS)


def run_box(args: Sequence[str], timeout: int = 180, retries: int = 3) -> str:
    cmd = [BOX_BIN, "--no-update", *args]
    last_err = ""
    for attempt in range(retries):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            last_err = f"timeout after {timeout}s running: {' '.join(cmd)}"
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(last_err) from exc
        if proc.returncode == 0:
            return proc.stdout
        msg = (
            f"box {' '.join(args)} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
        )
        last_err = msg
        if attempt + 1 < retries and _is_transient(proc.stdout + "\n" + proc.stderr):
            time.sleep(2.0 * (attempt + 1))
            continue
        raise RuntimeError(msg)
    raise RuntimeError(last_err or "box command failed")


def ssh_box(box_id: str, script: str, timeout: int = 1800, retries: int = 3) -> str:
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return run_box(
        ["ssh", box_id, "--", f"echo {b64} | base64 -d | bash"],
        timeout=timeout,
        retries=retries,
    )


def parse_json_lines(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    return out


def extract_last_json_object(text: str) -> dict:
    """Parse pretty-printed JSON object from stdout (skipping any SSH/stderr banners)."""
    idx = text.find("{")
    if idx < 0:
        raise ValueError(f"No JSON object found in output:\n{text[-1500:]}")
    # Try parsing from the first '{' or, if banners contained '{', search from the end.
    dec = json.JSONDecoder()
    candidates = [i for i, ch in enumerate(text) if ch == "{"]
    for pos in candidates:
        if pos > 0 and text[pos - 1] not in ("\n", "\r", " ", "\t"):
            continue
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and "family_wins" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: parse entire text from first '{'
    obj, _ = dec.raw_decode(text, idx)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON was not an object")
    return obj


def allocate_families(
    boxes: Sequence[str],
    weights: Dict[str, float],
    total_families: int,
    first_family: int,
) -> Dict[str, Tuple[int, int]]:
    """Allocate `total_families` across `boxes` via largest-remainder weighted apportionment."""
    if total_families <= 0:
        return {b: (first_family, 0) for b in boxes}
    ws = [max(0.0, float(weights.get(b, 1.0))) for b in boxes]
    w_sum = sum(ws)
    if w_sum <= 0.0:
        raise ValueError("Sum of box weights must be positive")
    exact = [total_families * (w / w_sum) for w in ws]
    counts = [int(math.floor(x)) for x in exact]
    rem = total_families - sum(counts)
    if rem > 0:
        order = sorted(
            range(len(boxes)),
            key=lambda i: (exact[i] - counts[i], ws[i], -i),
            reverse=True,
        )
        for i in order[:rem]:
            counts[i] += 1
    out: Dict[str, Tuple[int, int]] = {}
    cur = first_family
    for b, n in zip(boxes, counts):
        out[b] = (cur, n)
        cur += n
    return out


def chunk_range(start: int, count: int, chunk_size: int) -> List[Tuple[int, int]]:
    chunks: List[Tuple[int, int]] = []
    cur = start
    end = start + count
    step = max(1, chunk_size)
    while cur < end:
        n = min(step, end - cur)
        chunks.append((cur, n))
        cur += n
    return chunks


def sync_and_build(
    build_box: str,
    remote_repo: str,
    run_tests: bool = False,
    head_overlay: Sequence[str] = (),
) -> None:
    """Pack local src/ + Cargo manifests (or HEAD + overlay files), upload to build_box, and compile."""
    t0 = time.time()
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = tf.name
    try:
        if head_overlay:
            print(
                f"[build] Packing git HEAD (src/, Cargo.toml, Cargo.lock) + overlay {list(head_overlay)}...",
                flush=True,
            )
            with tempfile.TemporaryDirectory() as stage_dir:
                stage = Path(stage_dir)
                arch = subprocess.run(
                    ["git", "archive", "HEAD", "src", "Cargo.toml", "Cargo.lock"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    check=True,
                )
                import io

                with tarfile.open(fileobj=io.BytesIO(arch.stdout), mode="r:") as src_tar:
                    src_tar.extractall(stage)
                for rel in head_overlay:
                    src_p = REPO_ROOT / rel
                    dst_p = stage / rel
                    if not src_p.exists():
                        raise FileNotFoundError(f"Overlay file not found: {src_p}")
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    dst_p.write_bytes(src_p.read_bytes())
                with tarfile.open(tar_path, "w:gz") as out_tar:
                    for rel in ("src", "Cargo.toml", "Cargo.lock"):
                        out_tar.add(stage / rel, arcname=rel)
        else:
            print(f"[build] Packing local src/, Cargo.toml, Cargo.lock from {REPO_ROOT}...", flush=True)
            with tarfile.open(tar_path, "w:gz") as tar:
                for rel in ("src", "Cargo.toml", "Cargo.lock"):
                    full = REPO_ROOT / rel
                    if not full.exists():
                        raise FileNotFoundError(f"Missing required path: {full}")
                    tar.add(full, arcname=rel)
        size_kb = os.path.getsize(tar_path) / 1024.0
        print(f"[build] Uploading {size_kb:.1f} KiB archive -> {build_box}:/tmp/ironheart_src.tar.gz", flush=True)
        run_box(["scp", tar_path, f"{build_box}:/tmp/ironheart_src.tar.gz"], timeout=180)
    finally:
        if os.path.exists(tar_path):
            os.remove(tar_path)

    test_block = ""
    if run_tests:
        test_block = """
echo "[remote] Running Rust unit tests (arena_v5::wta & search::is_search)..."
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release --lib arena_v5::wta -- --nocapture
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release --lib search::is_search -- --nocapture
"""
    build_script = f"""set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd {shlex.quote(remote_repo)}
rm -rf src
tar -xzf /tmp/ironheart_src.tar.gz -C {shlex.quote(remote_repo)}
rm -f /tmp/ironheart_src.tar.gz
find src -type f -exec touch {{}} +
echo "[remote] Building release binary with RUSTFLAGS='-C target-cpu=x86-64-v3'..."
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --bin ironheart
{test_block}
ls -lh target/release/ironheart
"""
    out = ssh_box(build_box, build_script, timeout=1800, retries=1)
    for line in out.splitlines()[-25:]:
        print(f"  {line}", flush=True)
    print(f"[build] Build complete on {build_box} in {time.time() - t0:.1f}s.", flush=True)


def distribute_binary(
    build_box: str,
    target_boxes: Sequence[str],
    binary_path: str,
    port: int = 18765,
) -> None:
    """Fan out `binary_path` from `build_box` to all other boxes over datacenter HTTPS."""
    peers = [b for b in target_boxes if b != build_box]
    if not peers:
        return
    t0 = time.time()
    token = secrets.token_hex(16)
    bin_dir = os.path.dirname(binary_path)
    bin_name = os.path.basename(binary_path)
    print(f"[sync] Serving {binary_path} from {build_box} -> {len(peers)} boxes...", flush=True)

    server_py = f"""
import http.server, os
TOKEN = {token!r}
BIN_PATH = {binary_path!r}

class ReusableServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_response(403); self.end_headers(); return
        if self.path == "/ping":
            self.send_response(200); self.end_headers(); self.wfile.write(b"OK\\n"); return
        if self.path != "/bin":
            self.send_response(404); self.end_headers(); return
        st = os.stat(BIN_PATH)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(st.st_size))
        self.end_headers()
        with open(BIN_PATH, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                self.wfile.write(buf)
    def log_message(self, fmt, *args):
        pass

ReusableServer(("0.0.0.0", {port}), Handler).serve_forever()
"""
    srv_b64 = base64.b64encode(server_py.encode("utf-8")).decode("ascii")
    start_cmd = f"""set -euo pipefail
if [ -f /tmp/ih_bin_srv.pid ]; then kill -9 $(cat /tmp/ih_bin_srv.pid) 2>/dev/null || true; fi
pkill -9 -f '[i]h_bin_srv.py' 2>/dev/null || true
fuser -k {port}/tcp 2>/dev/null || true
sleep 0.3
echo {srv_b64} | base64 -d > /tmp/ih_bin_srv.py
nohup python3 /tmp/ih_bin_srv.py > /tmp/ih_bin_srv.log 2>&1 </dev/null &
echo $! > /tmp/ih_bin_srv.pid
sleep 0.5
curl -sf -H 'X-Token: {token}' http://127.0.0.1:{port}/ping | grep -q OK
"""
    ssh_box(build_box, start_cmd, timeout=90)
    try:
        host_out = run_box(["host", "--public", "--json", build_box, str(port)], timeout=60)
        url = ""
        for ev in reversed(parse_json_lines(host_out)):
            if "url" in ev:
                url = ev["url"].rstrip("/")
                break
        if not url:
            for tok in host_out.split():
                if tok.startswith("https://"):
                    url = tok.rstrip("/")
                    break
        if not url:
            raise RuntimeError(f"Failed to obtain public URL from box host:\n{host_out}")

        def pull_one(peer: str) -> None:
            pull_cmd = f"""set -euo pipefail
mkdir -p {shlex.quote(bin_dir)}
tmp={shlex.quote(binary_path + '.part')}
curl -sfL --retry 3 -H 'X-Token: {token}' {shlex.quote(url + '/bin')} -o "$tmp"
chmod +x "$tmp"
mv -f "$tmp" {shlex.quote(binary_path)}
"""
            ssh_box(peer, pull_cmd, timeout=180)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(peers)) as ex:
            futs = {ex.submit(pull_one, p): p for p in peers}
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        print(f"[sync] Binary distributed to {len(peers)} boxes ({bin_name}) in {time.time() - t0:.1f}s.", flush=True)
    finally:
        stop_cmd = "if [ -f /tmp/ih_bin_srv.pid ]; then kill -9 $(cat /tmp/ih_bin_srv.pid) 2>/dev/null || true; fi; rm -f /tmp/ih_bin_srv.pid /tmp/ih_bin_srv.py"
        try:
            ssh_box(build_box, stop_cmd, timeout=30, retries=1)
        except Exception:
            pass


def collect_extra_model_paths(extra_flags: Sequence[str]) -> List[str]:
    paths: List[str] = []
    model_opts = {"--candidate-play", "--candidate-pass", "--candidate-belief", "--root-transformer"}
    i = 0
    while i < len(extra_flags):
        tok = extra_flags[i]
        if (tok in model_opts or tok.endswith("-model")) and i + 1 < len(extra_flags):
            paths.append(extra_flags[i + 1])
            i += 2
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k in model_opts or k.endswith("-model"):
                paths.append(v)
        i += 1
    return paths


def verify_crc32_fleet(
    boxes: Sequence[str],
    binary_path: str,
    models_dir: str,
    extra_paths: Sequence[str] = (),
) -> Dict[str, str]:
    """Compute IEEE CRC32 (zlib.crc32) of binary + models on every box and assert exact match."""
    files = [
        binary_path,
        f"{models_dir.rstrip('/')}/belief.ihbn",
        f"{models_dir.rstrip('/')}/play.ihbn",
        f"{models_dir.rstrip('/')}/pass.ihbn",
    ]
    for p in extra_paths:
        if p not in files:
            files.append(p)

    py_snippet = (
        "import json, os, sys, zlib\n"
        f"paths = {files!r}\n"
        "res = {}\n"
        "for p in paths:\n"
        "    if not os.path.exists(p):\n"
        "        res[p] = 'MISSING'\n"
        "        continue\n"
        "    crc = 0\n"
        "    with open(p, 'rb') as f:\n"
        "        for chunk in iter(lambda: f.read(1 << 20), b''):\n"
        "            crc = zlib.crc32(chunk, crc)\n"
        "    res[p] = f'{crc & 0xffffffff:08x}'\n"
        "print(json.dumps(res))\n"
    )
    script = f"python3 -c {shlex.quote(py_snippet)}"

    def check_box(b: str) -> Tuple[str, Dict[str, str]]:
        out = ssh_box(b, script, timeout=60)
        for line in reversed(out.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                return b, json.loads(s)
        raise RuntimeError(f"No CRC JSON from {b}:\n{out}")

    results: Dict[str, Dict[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(boxes)) as ex:
        for b, crcs in ex.map(check_box, boxes):
            results[b] = crcs

    ref_box = boxes[0]
    ref = results[ref_box]
    mismatches = []
    for p in files:
        if ref[p] == "MISSING":
            mismatches.append(f"{ref_box}: {p} is MISSING")
        for b in boxes[1:]:
            if results[b][p] != ref[p]:
                mismatches.append(f"{b}: {p} crc={results[b][p]} != {ref_box} crc={ref[p]}")
    if mismatches:
        raise RuntimeError("Fleet CRC32 verification FAILED:\n  " + "\n  ".join(mismatches))

    short = ", ".join(f"{os.path.basename(p)}={ref[p]}" for p in files)
    print(f"[crc32] Verified identical across {len(boxes)} boxes: {short}", flush=True)
    return ref


def calc_elo(a: float, b: float, n: int) -> Optional[float]:
    if n <= 0:
        return None
    if (a <= 0.0 and b <= 0.0) or (a >= n and b >= n):
        return None
    if a <= 0.0 or b >= n:
        return float("-inf")
    if b <= 0.0 or a >= n:
        return float("inf")
    odds = (a * (n - b)) / (b * (n - a))
    return 400.0 * math.log10(odds)


def calc_table_elo(wins: float, matches: int) -> Optional[float]:
    if matches <= 0:
        return None
    p = wins / matches
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    return 400.0 * math.log10((3.0 * p) / (1.0 - p))


def _quantile_idx(n: int) -> Tuple[int, int]:
    return max(0, n // 40 - 1), min(n - 1, n - n // 40 - 1)


def bootstrap_paired_wins(
    wins_rows: Sequence[Sequence[float]],
    resamples: int = 10000,
    seed: int = 2026,
) -> dict:
    """Paired family bootstrap matching wta.rs odds-ratio Elo, Table Elo & Δp_first."""
    k = len(wins_rows)
    n = 4 * k
    sum_c = sum(float(r[0]) for r in wins_rows)
    sum_b = sum(float(r[1]) for r in wins_rows)
    p_c = sum_c / n if n else 0.0
    p_b = sum_b / n if n else 0.0
    delta_p = p_c - p_b
    delta_elo = calc_elo(sum_c, sum_b, n)
    cand_telo = calc_table_elo(sum_c, n)
    ctrl_telo = calc_table_elo(sum_b, n)

    if k < 2:
        return {
            "matches_per_arm": n,
            "candidate_wins": sum_c,
            "control_wins": sum_b,
            "candidate_p_first": p_c,
            "control_p_first": p_b,
            "candidate_table_elo": cand_telo,
            "control_table_elo": ctrl_telo,
            "delta_p": delta_p,
            "delta_p_ci95": None,
            "delta_elo": delta_elo,
            "delta_elo_ci95": None,
            "cand_table_elo_ci95": None,
            "ctrl_table_elo_ci95": None,
            "undefined_elo_resamples": 0,
            "bootstrap_replicates": 0,
        }

    lo_idx, hi_idx = _quantile_idx(resamples)
    if np is not None:
        wins_arr = np.asarray(wins_rows, dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, k, size=(resamples, k))
        sa = wins_arr[idx, 0].sum(axis=1)
        sb = wins_arr[idx, 1].sum(axis=1)

        dp = np.sort((sa - sb) / n)
        dp_ci = [float(dp[lo_idx]), float(dp[hi_idx])]

        undef_mask = ((sa <= 0.0) & (sb <= 0.0)) | ((sa >= n) & (sb >= n))
        undefined = int(undef_mask.sum())
        valid = ~undef_mask
        de = np.empty(int(valid.sum()), dtype=np.float64)
        va = sa[valid]
        vb = sb[valid]
        neg_inf = (va <= 0.0) | (vb >= n)
        pos_inf = (vb <= 0.0) | (va >= n)
        finite = ~(neg_inf | pos_inf)
        de[neg_inf] = -np.inf
        de[pos_inf] = np.inf
        de[finite] = 400.0 * np.log10((va[finite] * (n - vb[finite])) / (vb[finite] * (n - va[finite])))
        de.sort()
        elo_lo = float("-inf") if lo_idx < undefined else float(de[lo_idx - undefined])
        elo_hi = float("inf") if hi_idx >= len(de) else float(de[hi_idx])

        def _table_elo_ci(s_vec) -> List[float]:
            p_vec = s_vec / n
            te = np.empty_like(p_vec)
            te[p_vec <= 0.0] = -np.inf
            te[p_vec >= 1.0] = np.inf
            mid = (p_vec > 0.0) & (p_vec < 1.0)
            te[mid] = 400.0 * np.log10((3.0 * p_vec[mid]) / (1.0 - p_vec[mid]))
            te.sort()
            return [float(te[lo_idx]), float(te[hi_idx])]

        cand_te_ci = _table_elo_ci(sa)
        ctrl_te_ci = _table_elo_ci(sb)
    else:
        rng = random.Random(seed)
        ca = [float(r[0]) for r in wins_rows]
        cb = [float(r[1]) for r in wins_rows]
        dp_list: List[float] = []
        de_list: List[float] = []
        te_a: List[float] = []
        te_b: List[float] = []
        inv_n = 1.0 / n
        log10 = math.log10
        randrange = rng.randrange
        for _ in range(resamples):
            sa_i = 0.0
            sb_i = 0.0
            for _ in range(k):
                j = randrange(k)
                sa_i += ca[j]
                sb_i += cb[j]
            dp_list.append((sa_i - sb_i) * inv_n)
            e = calc_elo(sa_i, sb_i, n)
            if e is not None:
                de_list.append(e)
            pa = sa_i * inv_n
            pb = sb_i * inv_n
            te_a.append(float("-inf") if pa <= 0.0 else (float("inf") if pa >= 1.0 else 400.0 * log10((3.0 * pa) / (1.0 - pa))))
            te_b.append(float("-inf") if pb <= 0.0 else (float("inf") if pb >= 1.0 else 400.0 * log10((3.0 * pb) / (1.0 - pb))))
        dp_list.sort()
        de_list.sort()
        te_a.sort()
        te_b.sort()
        dp_ci = [dp_list[lo_idx], dp_list[hi_idx]]
        undefined = resamples - len(de_list)
        elo_lo = float("-inf") if lo_idx < undefined else de_list[lo_idx - undefined]
        elo_hi = float("inf") if hi_idx >= len(de_list) else de_list[hi_idx]
        cand_te_ci = [te_a[lo_idx], te_a[hi_idx]]
        ctrl_te_ci = [te_b[lo_idx], te_b[hi_idx]]

    return {
        "matches_per_arm": n,
        "candidate_wins": sum_c,
        "control_wins": sum_b,
        "candidate_p_first": p_c,
        "control_p_first": p_b,
        "candidate_table_elo": cand_telo,
        "control_table_elo": ctrl_telo,
        "cand_table_elo_ci95": cand_te_ci,
        "ctrl_table_elo_ci95": ctrl_te_ci,
        "delta_p": delta_p,
        "delta_p_ci95": dp_ci,
        "delta_elo": delta_elo,
        "delta_elo_ci95": [elo_lo, elo_hi],
        "undefined_elo_resamples": undefined,
        "bootstrap_replicates": resamples,
    }


def bootstrap_paired_rate(
    counts_rows: Sequence[Sequence[Sequence[int]]],
    num_col: int,
    den_col: int,
    resamples: int = 10000,
    seed: int = 2026,
) -> dict:
    """Paired family bootstrap for arm-specific rate difference per 100 hands."""
    # counts_rows shape: (K, 2, 5) -> [family, arm (0=cand, 1=ctrl), count_field]
    k = len(counts_rows)
    c_num_v = [int(r[0][num_col]) for r in counts_rows]
    c_den_v = [int(r[0][den_col]) for r in counts_rows]
    b_num_v = [int(r[1][num_col]) for r in counts_rows]
    b_den_v = [int(r[1][den_col]) for r in counts_rows]
    c_num = float(sum(c_num_v))
    c_den = float(sum(c_den_v))
    b_num = float(sum(b_num_v))
    b_den = float(sum(b_den_v))
    cand_rate = (100.0 * c_num / c_den) if c_den > 0 else None
    ctrl_rate = (100.0 * b_num / b_den) if b_den > 0 else None
    delta = (cand_rate - ctrl_rate) if (cand_rate is not None and ctrl_rate is not None) else None

    if k < 2:
        return {
            "candidate_per_100": cand_rate,
            "control_per_100": ctrl_rate,
            "delta_per_100": delta,
            "ci95": None,
        }

    lo_idx, hi_idx = _quantile_idx(resamples)
    if np is not None:
        counts_arr = np.asarray(counts_rows, dtype=np.int64)
        rng = np.random.default_rng(seed + num_col * 31 + den_col)
        idx = rng.integers(0, k, size=(resamples, k))
        cn = counts_arr[idx, 0, num_col].sum(axis=1)
        cd = counts_arr[idx, 0, den_col].sum(axis=1)
        bn = counts_arr[idx, 1, num_col].sum(axis=1)
        bd = counts_arr[idx, 1, den_col].sum(axis=1)
        valid = (cd > 0) & (bd > 0)
        diffs = np.sort(100.0 * (cn[valid] / cd[valid] - bn[valid] / bd[valid]))
        undef = resamples - len(diffs)
        lo = -100.0 if lo_idx < undef else float(diffs[lo_idx - undef])
        hi = 100.0 if hi_idx >= len(diffs) else float(diffs[hi_idx])
        ci = [lo, hi]
    else:
        rng = random.Random(seed + num_col * 31 + den_col)
        randrange = rng.randrange
        diffs_list: List[float] = []
        for _ in range(resamples):
            cn_i = cd_i = bn_i = bd_i = 0
            for _ in range(k):
                j = randrange(k)
                cn_i += c_num_v[j]
                cd_i += c_den_v[j]
                bn_i += b_num_v[j]
                bd_i += b_den_v[j]
            if cd_i > 0 and bd_i > 0:
                diffs_list.append(100.0 * (cn_i / cd_i - bn_i / bd_i))
        diffs_list.sort()
        undef = resamples - len(diffs_list)
        lo = -100.0 if lo_idx < undef else diffs_list[lo_idx - undef]
        hi = 100.0 if hi_idx >= len(diffs_list) else diffs_list[hi_idx]
        ci = [lo, hi]

    return {
        "candidate_per_100": cand_rate,
        "control_per_100": ctrl_rate,
        "delta_per_100": delta,
        "ci95": ci,
    }


def fmt_num(x: Optional[float], signed: bool = False, digits: int = 1) -> str:
    if x is None:
        return "null"
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def fmt_ci(ci: Optional[Sequence[float]], signed: bool = True, digits: int = 1) -> str:
    if not ci:
        return "[n/a]"
    return f"[{fmt_num(ci[0], signed=signed, digits=digits)}, {fmt_num(ci[1], signed=signed, digits=digits)}]"


def summarize_latencies(chunk_reports: Sequence[dict]) -> dict:
    """Aggregate per-chunk [p50, p95, p99] ms across chunks using median of chunk percentiles."""
    out = {}
    for metric in ("play_ms_p50_p95_p99", "pass_ms_p50_p95_p99", "deep_dd_ms_p50_p95_p99"):
        short = metric.replace("_ms_p50_p95_p99", "")
        arm_vals = {}
        for arm in ("candidate", "control"):
            rows = [
                r[arm][metric]
                for r in chunk_reports
                if isinstance(r.get(arm, {}).get(metric), list) and len(r[arm][metric]) == 3
            ]
            if rows:
                arm_vals[arm] = [float(statistics.median(row[i] for row in rows)) for i in range(3)]
            else:
                arm_vals[arm] = None
        delta_p50 = (
            arm_vals["candidate"][0] - arm_vals["control"][0]
            if arm_vals["candidate"] and arm_vals["control"]
            else None
        )
        out[short] = {
            "candidate_p50_p95_p99_ms": arm_vals["candidate"],
            "control_p50_p95_p99_ms": arm_vals["control"],
            "delta_p50_ms": delta_p50,
        }
    return out


def run_chunk(
    box_id: str,
    first_family: int,
    families: int,
    args: argparse.Namespace,
    extra_flags: Sequence[str],
) -> dict:
    cmd_parts = [
        shlex.quote(args.binary),
        "arena-wta",
        "--pool",
        shlex.quote(args.pool),
        "--tier",
        shlex.quote(args.tier),
        "--target",
        str(args.target),
        "--first-family",
        str(first_family),
        "--families",
        str(families),
        "--models",
        shlex.quote(args.models_dir),
    ]
    if args.opp_zoo:
        cmd_parts.append("--opp-zoo")
    if args.aa:
        cmd_parts.append("--aa")
    for tok in extra_flags:
        cmd_parts.append(shlex.quote(tok))

    script = f"set -euo pipefail\ncd {shlex.quote(args.remote_repo)}\n" + " ".join(cmd_parts) + "\n"
    out = ssh_box(box_id, script, timeout=args.chunk_timeout, retries=3)
    rep = extract_last_json_object(out)
    if rep.get("first_family") != first_family or rep.get("families") != families:
        raise RuntimeError(
            f"{box_id}: unexpected chunk range got ({rep.get('first_family')}, {rep.get('families')}) "
            f"expected ({first_family}, {families})"
        )
    return rep


def validate_and_merge(
    chunk_reports: Sequence[dict],
    first_family: int,
    total_families: int,
) -> Tuple[List[List[float]], List[List[List[int]]], dict]:
    if not chunk_reports:
        raise RuntimeError("No chunk reports received")
    first = chunk_reports[0]
    for rep in chunk_reports[1:]:
        for key in (
            "pool",
            "tier",
            "target",
            "objective",
            "qs_breaks_hearts",
            "allow_moon_minus_26",
            "tie_at_target",
            "effective_configurations",
            "executable_crc32",
        ):
            if rep.get(key) != first.get(key):
                raise RuntimeError(f"Chunk incompatibility on field '{key}'")

    by_idx: Dict[int, Tuple[List[float], List[List[int]]]] = {}
    for rep in chunk_reports:
        ff = int(rep["first_family"])
        wins = rep["family_wins"]
        counts = rep["family_counts"]
        if len(wins) != len(counts):
            raise RuntimeError("Mismatched family_wins vs family_counts length")
        for i, (w, crow) in enumerate(zip(wins, counts)):
            idx = ff + i
            if int(crow["index"]) != idx:
                raise RuntimeError(f"Corrupt family index {crow['index']} != {idx}")
            if idx in by_idx:
                raise RuntimeError(f"Duplicate family index {idx}")
            by_idx[idx] = (w, crow["arms"])

    expected = list(range(first_family, first_family + total_families))
    missing = [i for i in expected if i not in by_idx]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} families: {missing[:10]}")

    wins_rows = [[float(v) for v in by_idx[i][0]] for i in expected]
    counts_rows = [[[int(v) for v in arm] for arm in by_idx[i][1]] for i in expected]
    return wins_rows, counts_rows, first


def parse_weights(raw_weights: Sequence[str]) -> Dict[str, float]:
    out = dict(DEFAULT_WEIGHTS)
    for item in raw_weights:
        if "=" not in item:
            raise ValueError(f"Invalid --weights entry '{item}', expected box_id=weight")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v)
    return out


def sanitize_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "+inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Distributed Boat WTA gate runner (128 / 256 / 512 families, 4xGM & Human-Zoo)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--boxes", nargs="+", default=DEFAULT_BOXES, help="Boat sandbox IDs")
    ap.add_argument(
        "--weights",
        nargs="*",
        default=[],
        help="Per-box load weights as box_id=float (default: bx_duzy7bu9=0.7, others=1.0)",
    )
    ap.add_argument("--families", type=int, default=256, help="Total duplicate families (e.g. 128, 256, 512)")
    ap.add_argument("--first-family", type=int, default=0, help="Starting family index")
    ap.add_argument("--chunk-size", type=int, default=8, help="Families per arena-wta chunk (dynamic queue by default)")
    ap.add_argument("--static-split", action="store_true", help="Use static weighted family split instead of dynamic work queue")
    ap.add_argument("--checkpoint-dir", default=None, help="Directory to cache/resume completed chunk JSONs")
    ap.add_argument("--chunk-timeout", type=int, default=1800, help="Timeout per chunk in seconds")
    ap.add_argument("--pool", default="development", choices=["development", "final"])
    ap.add_argument("--tier", default="gm", choices=["gm", "gm-ultra"])
    ap.add_argument("--target", type=int, default=75)
    ap.add_argument("--opp-zoo", action="store_true", help="Evaluate against the 3-seat Human-Zoo table")
    ap.add_argument("--aa", action="store_true", help="Run symmetric A/A check")
    ap.add_argument("--remote-repo", default="/home/user/ironheart")
    ap.add_argument("--binary", default="/home/user/ironheart/target/release/ironheart")
    ap.add_argument("--models-dir", default="/home/user/ironheart/models")
    ap.add_argument("--sync-build", action="store_true", help="Sync local src/, compile on boxes[0], and distribute binary")
    ap.add_argument(
        "--head-overlay",
        nargs="+",
        default=[],
        help="With --sync-build, start from git HEAD and overlay only these working-tree paths",
    )
    ap.add_argument("--sync-bin", action="store_true", help="Distribute existing binary from boxes[0] to all boxes")
    ap.add_argument("--run-tests", action="store_true", help="Run arena_v5::wta & search::is_search unit tests during --sync-build")
    ap.add_argument("--sync-only", action="store_true", help="Exit after sync/build/CRC32 verification")
    ap.add_argument("--bootstraps", type=int, default=10000, help="Paired bootstrap resamples")
    ap.add_argument("--label", default="", help="Optional human-readable run label")
    ap.add_argument("--json-out", default=None, help="Optional path to save full JSON summary")

    args, extra_flags = ap.parse_known_args()
    if extra_flags and extra_flags[0] == "--":
        extra_flags = extra_flags[1:]

    boxes: List[str] = list(args.boxes)
    if not boxes:
        raise SystemExit("At least one Boat box is required")
    weights = parse_weights(args.weights)

    if args.sync_build:
        sync_and_build(boxes[0], args.remote_repo, run_tests=args.run_tests, head_overlay=args.head_overlay)
        distribute_binary(boxes[0], boxes, args.binary)
    elif args.sync_bin:
        distribute_binary(boxes[0], boxes, args.binary)

    extra_models = collect_extra_model_paths(extra_flags)
    crc_map = verify_crc32_fleet(boxes, args.binary, args.models_dir, extra_paths=extra_models)
    if args.sync_only:
        print("[gate] --sync-only requested; exiting after verified sync.", flush=True)
        return

    ckpt_dir: Optional[Path] = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mode_tag = "Human-Zoo" if args.opp_zoo else "4xGM"
    if args.aa:
        mode_tag += " A/A"
    label_str = f" [{args.label}]" if args.label else ""
    bin_crc = crc_map[args.binary]

    # Build chunk schedule (either static weighted per-box or dynamic shared work queue)
    if args.static_split:
        alloc = allocate_families(boxes, weights, args.families, args.first_family)
        active = [(b, ff, nf) for b, (ff, nf) in alloc.items() if nf > 0]
        all_chunks: List[Tuple[int, int]] = []
        per_box_chunks: Dict[str, List[Tuple[int, int]]] = {}
        for b, ff, nf in active:
            chs = chunk_range(ff, nf, args.chunk_size)
            per_box_chunks[b] = chs
            all_chunks.extend(chs)
        split_desc = "static weighted: " + ", ".join(f"{b}:{nf} (w={weights.get(b, 1.0):.2g})" for b, _, nf in active)
    else:
        # Dynamic work queue: fast boxes naturally pull more chunks; tail uses half-sized chunks to minimize stragglers.
        all_chunks = []
        cur = args.first_family
        end = args.first_family + args.families
        tail_threshold = max(args.chunk_size, len(boxes) * args.chunk_size)
        while cur < end:
            rem = end - cur
            step = args.chunk_size if rem > tail_threshold else max(4, args.chunk_size // 2)
            n = min(step, rem)
            all_chunks.append((cur, n))
            cur += n
        active = [(b, 0, 0) for b in boxes if weights.get(b, 1.0) > 0]
        per_box_chunks = {}
        split_desc = f"dynamic queue ({len(all_chunks)} chunks across {len(active)} boxes, chunk={args.chunk_size})"

    print(
        f"\n[gate]{label_str} Launching {args.families} {args.pool} families ({args.families * 4} matches/arm) "
        f"| mode={mode_tag} | tier={args.tier} | extra={' '.join(extra_flags) or '(none)'}",
        flush=True,
    )
    print(f"[gate] Schedule: {split_desc}", flush=True)

    t0 = time.time()
    lock = threading.Lock()
    completed_reports: List[dict] = []
    live_wins: List[List[float]] = []
    box_counts: Dict[str, int] = {b: 0 for b, _, _ in active}

    # Load any valid cached chunks from checkpoint_dir
    pending_chunks: List[Tuple[int, int]] = []
    resumed_fams = 0
    for c_ff, c_nf in all_chunks:
        loaded = None
        if ckpt_dir is not None:
            cp = ckpt_dir / f"chunk_{c_ff:05d}_{c_nf:04d}.json"
            if cp.exists():
                try:
                    cand = json.loads(cp.read_text())
                    if (
                        cand.get("executable_crc32") == bin_crc
                        and cand.get("first_family") == c_ff
                        and cand.get("families") == c_nf
                        and bool(cand.get("opp_zoo", False)) == bool(args.opp_zoo)
                    ):
                        loaded = cand
                except Exception:
                    loaded = None
        if loaded is not None:
            completed_reports.append(loaded)
            live_wins.extend(loaded["family_wins"])
            resumed_fams += c_nf
        else:
            pending_chunks.append((c_ff, c_nf))

    if resumed_fams > 0:
        print(
            f"[gate] Resumed {resumed_fams}/{args.families} families from {ckpt_dir} "
            f"({len(pending_chunks)} chunks remaining).",
            flush=True,
        )

    pending_set = set(pending_chunks)
    queue_idx = 0
    ran_fams_this_session = 0

    def record_chunk(box_id: str, c_ff: int, c_nf: int, rep: dict) -> None:
        nonlocal ran_fams_this_session
        if ckpt_dir is not None:
            cp = ckpt_dir / f"chunk_{c_ff:05d}_{c_nf:04d}.json"
            tmp = ckpt_dir / f".chunk_{c_ff:05d}_{c_nf:04d}.tmp"
            tmp.write_text(json.dumps(rep))
            os.replace(tmp, cp)
        with lock:
            completed_reports.append(rep)
            live_wins.extend(rep["family_wins"])
            box_counts[box_id] = box_counts.get(box_id, 0) + c_nf
            ran_fams_this_session += c_nf
            done = len(live_wins)
            elapsed = time.time() - t0
            rem_fams = args.families - done
            eta = (elapsed / ran_fams_this_session) * rem_fams if ran_fams_this_session > 0 else 0.0
            st = bootstrap_paired_wins(live_wins, resamples=1000, seed=2026)
            telo_str = ""
            if args.opp_zoo:
                telo_str = (
                    f" | TableElo {fmt_num(st['candidate_table_elo'], signed=True)}"
                    f" vs {fmt_num(st['control_table_elo'], signed=True)}"
                )
            print(
                f"  [{done:>3}/{args.families} ({100.0 * done / args.families:5.1f}%) | "
                f"{elapsed:5.1f}s | ETA ~{eta:4.0f}s | {box_id} +{c_nf}] "
                f"ΔElo {fmt_num(st['delta_elo'], signed=True)} {fmt_ci(st['delta_elo_ci95'])} | "
                f"p {st['candidate_p_first']:.4f} vs {st['control_p_first']:.4f}{telo_str}",
                flush=True,
            )

    def worker_static(box_id: str) -> None:
        for c_ff, c_nf in per_box_chunks[box_id]:
            if (c_ff, c_nf) not in pending_set:
                continue
            rep = run_chunk(box_id, c_ff, c_nf, args, extra_flags)
            record_chunk(box_id, c_ff, c_nf, rep)

    def worker_dynamic(box_id: str) -> None:
        nonlocal queue_idx
        while True:
            with lock:
                if queue_idx >= len(pending_chunks):
                    return
                c_ff, c_nf = pending_chunks[queue_idx]
                queue_idx += 1
            rep = run_chunk(box_id, c_ff, c_nf, args, extra_flags)
            record_chunk(box_id, c_ff, c_nf, rep)

    if pending_chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(active)) as ex:
            if args.static_split:
                futs = [ex.submit(worker_static, b) for b, _, _ in active]
            else:
                futs = [ex.submit(worker_dynamic, b) for b, _, _ in active]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    wall = time.time() - t0
    wins_rows, counts_rows, first_rep = validate_and_merge(
        completed_reports, args.first_family, args.families
    )
    paired_wins = bootstrap_paired_wins(wins_rows, resamples=args.bootstraps, seed=2026)
    rate_qs = bootstrap_paired_rate(counts_rows, 2, 1, resamples=args.bootstraps, seed=2026)
    rate_own_moon = bootstrap_paired_rate(counts_rows, 3, 0, resamples=args.bootstraps, seed=2026)
    rate_conc_moon = bootstrap_paired_rate(counts_rows, 4, 0, resamples=args.bootstraps, seed=2026)
    lat = summarize_latencies(completed_reports)

    print(
        f"\n==================== BOAT GATE RESULT{label_str} ({mode_tag}, {args.families} fam = {args.families * 4} matches/arm, {wall:.1f}s) ===================="
    )
    print(f"Pool/Tier      : {args.pool} / {args.tier} (target {args.target}) | extra: {' '.join(extra_flags) or '(none)'}")
    print(f"Binary CRC32   : {first_rep['executable_crc32']}")
    print(
        f"Δ Elo          : {fmt_num(paired_wins['delta_elo'], signed=True, digits=2)} "
        f"95% CI {fmt_ci(paired_wins['delta_elo_ci95'], signed=True, digits=2)} "
        f"({args.bootstraps} paired resamples)"
    )
    print(
        f"Δ p_first      : {fmt_num(paired_wins['delta_p'], signed=True, digits=4)} "
        f"95% CI {fmt_ci(paired_wins['delta_p_ci95'], signed=True, digits=4)} "
        f"(cand {paired_wins['candidate_p_first']:.4f} [{paired_wins['candidate_wins']:.1f}/{paired_wins['matches_per_arm']}] "
        f"vs ctrl {paired_wins['control_p_first']:.4f} [{paired_wins['control_wins']:.1f}/{paired_wins['matches_per_arm']}])"
    )
    print(
        f"Table Elo      : cand {fmt_num(paired_wins['candidate_table_elo'], signed=True, digits=1)} "
        f"{fmt_ci(paired_wins['cand_table_elo_ci95'], signed=True, digits=1)} | "
        f"ctrl {fmt_num(paired_wins['control_table_elo'], signed=True, digits=1)} "
        f"{fmt_ci(paired_wins['ctrl_table_elo_ci95'], signed=True, digits=1)}"
    )
    print(
        f"Δ Q♠ / 100 ord : {fmt_num(rate_qs['delta_per_100'], signed=True, digits=2)} "
        f"95% CI {fmt_ci(rate_qs['ci95'], signed=True, digits=2)} "
        f"(cand {fmt_num(rate_qs['candidate_per_100'], digits=2)} vs ctrl {fmt_num(rate_qs['control_per_100'], digits=2)})"
    )
    print(
        f"Δ ConcMoons/100: {fmt_num(rate_conc_moon['delta_per_100'], signed=True, digits=2)} "
        f"95% CI {fmt_ci(rate_conc_moon['ci95'], signed=True, digits=2)} "
        f"(cand {fmt_num(rate_conc_moon['candidate_per_100'], digits=2)} vs ctrl {fmt_num(rate_conc_moon['control_per_100'], digits=2)})"
    )
    print(
        f"Δ OwnMoons/100 : {fmt_num(rate_own_moon['delta_per_100'], signed=True, digits=2)} "
        f"95% CI {fmt_ci(rate_own_moon['ci95'], signed=True, digits=2)} "
        f"(cand {fmt_num(rate_own_moon['candidate_per_100'], digits=2)} vs ctrl {fmt_num(rate_own_moon['control_per_100'], digits=2)})"
    )
    for k, title in (("play", "Play ms"), ("pass", "Pass ms"), ("deep_dd", "DeepDD ms")):
        c_ms = lat[k]["candidate_p50_p95_p99_ms"]
        b_ms = lat[k]["control_p50_p95_p99_ms"]
        d_ms = lat[k]["delta_p50_ms"]
        if c_ms and b_ms:
            print(
                f"{title:<14} : cand p50/p95/p99={c_ms[0]:.2f}/{c_ms[1]:.2f}/{c_ms[2]:.2f} | "
                f"ctrl={b_ms[0]:.2f}/{b_ms[1]:.2f}/{b_ms[2]:.2f} | Δp50={d_ms:+.2f} ms"
            )
    print("=" * 100, flush=True)

    summary = sanitize_json(
        {
            "label": args.label,
            "mode": mode_tag,
            "opp_zoo": args.opp_zoo,
            "aa": args.aa,
            "pool": args.pool,
            "tier": args.tier,
            "target": args.target,
            "first_family": args.first_family,
            "families": args.families,
            "extra_flags": list(extra_flags),
            "wall_seconds": round(wall, 2),
            "boxes": [b for b, _, _ in active],
            "box_families_run": box_counts,
            "crc32": crc_map,
            "executable_crc32": first_rep["executable_crc32"],
            "effective_configurations": first_rep["effective_configurations"],
            "paired_wins": paired_wins,
            "paired_rates": {
                "ordinary_qs_per_100_ordinary_hands": rate_qs,
                "conceded_moons_per_100_hands": rate_conc_moon,
                "own_moons_per_100_hands": rate_own_moon,
            },
            "latency_ms": lat,
            "family_wins": wins_rows,
            "family_counts": counts_rows,
        }
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[gate] Saved full JSON report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
