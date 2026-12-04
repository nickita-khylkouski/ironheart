#!/usr/bin/env python3
"""Idempotent one-command refresh & Modal sync for the IronHeart PlayOK human dataset.

Safely snapshots live-growing logs (`ml/data/live_hands.jsonl`, `ml/data/playok_spectated_hands.jsonl`)
without locking or touching running collectors, merges with all historical logs via
`ml/human_data_pipeline.py`, hard-asserts 0 overlap with `ml/data/locked_playok_val_uids.json`,
reports fresh dataset + >=1700 Elo spectated + live `nickitak` v11 Elo/pts trends, and optionally
pushes updated shards to Modal volume `ironheart-v7-gpu` (`/vol/data/...`).

Usage:
    # Local refresh only:
    ml/.venv/bin/python ml/refresh_human_dataset.py

    # Refresh + upload updated shards to Modal volume `ironheart-v7-gpu`:
    ml/.venv/bin/python ml/refresh_human_dataset.py --upload-modal
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from human_data_pipeline import (  # noqa: E402
    DEFAULT_BOT_USERNAMES,
    DEFAULT_VAL_FRAC,
    DEFAULT_VAL_SEED,
    compute_dataset_stats,
    discover_default_inputs,
    export_training_shards,
    load_or_build_locked_val_uids,
    merge_human_logs,
)

RANK_ORDER = {r: i for i, r in enumerate("23456789TJQKA")}

DEFAULT_LIVE_HANDS = REPO_ROOT / "ml" / "data" / "live_hands.jsonl"
DEFAULT_SPECTATED_HANDS = REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl"
DEFAULT_VAL_SOURCE = Path("/tmp/live_hands_all.jsonl")
DEFAULT_VAL_MANIFEST = REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"
DEFAULT_OUT_TRAIN = REPO_ROOT / "ml" / "data" / "human_hands_train.jsonl"
DEFAULT_OUT_BUNDLE = REPO_ROOT / "ml" / "data" / "human_play_v4_bundle.pt"
DEFAULT_OUT_STATS = REPO_ROOT / "ml" / "data" / "human_data_stats.json"


def _resolve_trick(leader: int, cards: list[str]) -> tuple[int, int]:
    ls = cards[0][1]
    best_i = 0
    best_r = RANK_ORDER[cards[0][0]]
    pts = 0
    for i, c in enumerate(cards):
        if c == "QS":
            pts += 13
        elif c[1] == "H":
            pts += 1
        if c[1] == ls and RANK_ORDER[c[0]] > best_r:
            best_r = RANK_ORDER[c[0]]
            best_i = i
    return (leader + best_i) % 4, pts


def _snapshot_file(src: Path, dst_dir: Path, idx: int) -> Path:
    """Create a read-only point-in-time snapshot of a (possibly live-growing) JSONL file."""
    dst = dst_dir / f"{idx:02d}_{src.name}"
    shutil.copyfile(src, dst)
    return dst


def _verify_zero_leakage_on_disk(train_jsonl: Path, manifest_path: Path) -> tuple[int, int]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    locked = {str(u) for u in manifest["val_uids"]}
    train_uids: set[str] = set()
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            u = rec.get("hand_uid")
            if u:
                train_uids.add(str(u))
    overlap = locked & train_uids
    assert len(overlap) == 0, (
        f"CRITICAL ZERO-LEAKAGE FAILURE: {len(overlap)} locked val UIDs found in {train_jsonl}!"
    )
    return len(train_uids), len(locked)


def _compute_spectated_elo_summary(all_hands: list[Any]) -> dict[str, Any]:
    spec = [h for h in all_hands if h.source_kind == "spectator"]
    n_spec = len(spec)
    ge1700_any = 0
    ge1700_avg = 0
    ge1400_any = 0
    rated_seats: list[int] = []
    players: set[str] = set()
    for h in spec:
        rats = [r for r in h.seat_ratings if r is not None]
        rated_seats.extend(rats)
        for u in h.seat_usernames:
            if u:
                players.add(u.lower())
        if any(r >= 1700 for r in rats):
            ge1700_any += 1
        if rats and (sum(rats) / len(rats)) >= 1700.0:
            ge1700_avg += 1
        if any(r >= 1400 for r in rats):
            ge1400_any += 1
    return {
        "n_spectated_hands": n_spec,
        "n_spectated_ge1700_any_seat": ge1700_any,
        "n_spectated_ge1700_table_avg": ge1700_avg,
        "n_spectated_ge1400_any_seat": ge1400_any,
        "n_unique_spectated_players": len(players),
        "mean_spectated_seat_elo": round(sum(rated_seats) / len(rated_seats), 1) if rated_seats else None,
        "max_spectated_seat_elo": max(rated_seats) if rated_seats else None,
    }


def _compute_live_nickitak_trend(live_snapshot: Path) -> dict[str, Any]:
    if not live_snapshot.is_file():
        return {"n_complete_hands": 0}

    rows: list[dict[str, Any]] = []
    with live_snapshot.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ct = r.get("completed_tricks") or []
            if len(ct) != 13:
                continue
            pts = [0, 0, 0, 0]
            for t in ct:
                w, p = _resolve_trick(t["leader"], t["cards"])
                pts[w] += p
            sh = next((i for i in range(4) if pts[i] == 26), None)
            s0, s1 = r.get("start_match_scores"), r.get("end_match_scores")
            delta0 = (s1[0] - s0[0]) if (s0 and s1 and len(s0) == 4 and len(s1) == 4) else None
            rating = r.get("end_rating") if isinstance(r.get("end_rating"), int) else r.get("my_rating")
            rows.append(
                {
                    "raw0": pts[0],
                    "delta0": delta0,
                    "shooter": sh,
                    "sa_plus26": sh in (1, 2, 3) and delta0 == 26,
                    "sa_minus26": sh in (1, 2, 3) and delta0 == 0,
                    "sf": sh == 0,
                    "rating": rating if isinstance(rating, int) else None,
                    "bot": r.get("bot"),
                }
            )

    if not rows:
        return {"n_complete_hands": 0}

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        deltas = [x["delta0"] for x in sub if x["delta0"] is not None]
        sa_all = sum(1 for x in sub if x["shooter"] in (1, 2, 3))
        sa_p26 = sum(1 for x in sub if x["sa_plus26"])
        sa_m26 = sum(1 for x in sub if x["sa_minus26"])
        sf = sum(1 for x in sub if x["sf"])
        return {
            "n": n,
            "avg_raw_pts": round(sum(x["raw0"] for x in sub) / n, 3),
            "avg_delta_pts": round(sum(deltas) / len(deltas), 3) if deltas else None,
            "shot_against_pct": round(100.0 * sa_all / n, 2),
            "shot_against_plus26_pct": round(100.0 * sa_p26 / n, 2),
            "shot_against_minus26_pct": round(100.0 * sa_m26 / n, 2),
            "shot_for_pct": round(100.0 * sf / n, 2),
        }

    ratings = [x["rating"] for x in rows if x["rating"] is not None]
    last50 = rows[-50:] if len(rows) >= 50 else rows
    prev_slice = rows[:-50] if len(rows) > 50 else []
    return {
        "n_complete_hands": len(rows),
        "rating_first": ratings[0] if ratings else None,
        "rating_latest": ratings[-1] if ratings else None,
        "rating_min": min(ratings) if ratings else None,
        "rating_max": max(ratings) if ratings else None,
        "rating_delta": (ratings[-1] - ratings[0]) if len(ratings) >= 2 else None,
        "overall": _agg(rows),
        "prior_before_last50": _agg(prev_slice) if prev_slice else None,
        "last50": _agg(last50),
    }


def _has_local_modal_auth() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return (Path.home() / ".modal.toml").is_file()


def _upload_to_modal(
    files: list[tuple[Path, str]],
    volume_name: str,
    modal_ssh: str,
) -> None:
    """Upload refreshed artifacts to Modal volume (locally if authed, else via SSH hop)."""
    if _has_local_modal_auth():
        print(f"\n[modal] Uploading {len(files)} files directly to volume `{volume_name}`...")
        for local_p, remote_p in files:
            cmd = ["uvx", "--from", "modal", "modal", "volume", "put", "-f", volume_name, str(local_p), remote_p]
            subprocess.run(cmd, check=True)
        subprocess.run(["uvx", "--from", "modal", "modal", "volume", "ls", volume_name, "data"], check=True)
        return

    if not modal_ssh:
        raise RuntimeError(
            "Local Modal auth (~/.modal.toml or MODAL_TOKEN_ID) not found and --modal-ssh is empty."
        )

    remote_stage = "/tmp/ironheart_refresh_upload"
    print(f"\n[modal] Local auth absent -> staging {len(files)} files via `{modal_ssh}:{remote_stage}`...")
    subprocess.run(["ssh", modal_ssh, f"mkdir -p {remote_stage}"], check=True)
    for local_p, _ in files:
        subprocess.run(["scp", "-q", str(local_p), f"{modal_ssh}:{remote_stage}/{local_p.name}"], check=True)

    put_cmds = [
        f'uvx --from modal modal volume put -f {volume_name} "{remote_stage}/{local_p.name}" "{remote_p}"'
        for local_p, remote_p in files
    ]
    put_cmds.append(f"uvx --from modal modal volume ls {volume_name} data")
    full_remote_cmd = 'export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"; ' + " && ".join(put_cmds)
    subprocess.run(["ssh", modal_ssh, full_remote_cmd], check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Refresh PlayOK human training dataset & optionally sync to Modal.")
    ap.add_argument("--live-hands", default=str(DEFAULT_LIVE_HANDS), help="Live bot JSONL (read-only snapshot)")
    ap.add_argument("--spectated-hands", default=str(DEFAULT_SPECTATED_HANDS), help="Passive spectator JSONL (read-only snapshot)")
    ap.add_argument("--val-source", default=str(DEFAULT_VAL_SOURCE), help="Locked val reference JSONL")
    ap.add_argument("--val-manifest", default=str(DEFAULT_VAL_MANIFEST), help="Permanent locked val UIDs JSON")
    ap.add_argument("--out-train-jsonl", default=str(DEFAULT_OUT_TRAIN), help="Output train JSONL")
    ap.add_argument("--out-bundle", default=str(DEFAULT_OUT_BUNDLE), help="Output .pt bundle")
    ap.add_argument("--out-stats", default=str(DEFAULT_OUT_STATS), help="Output stats JSON")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--upload-modal", action="store_true", help="Upload refreshed shards to Modal volume")
    ap.add_argument("--modal-volume", default="ironheart-v7-gpu", help="Target Modal volume name")
    ap.add_argument("--modal-ssh", default="macbook", help="SSH host fallback holding ~/.modal.toml ('' to disable)")
    args = ap.parse_args(argv)

    t0 = time.time()
    out_train = Path(args.out_train_jsonl)
    out_bundle = Path(args.out_bundle)
    out_stats = Path(args.out_stats)
    val_manifest = Path(args.val_manifest)
    val_source = Path(args.val_source) if args.val_source else None

    # Record previous counts for clean delta reporting
    prev_stats: dict[str, Any] = {}
    if out_stats.is_file():
        try:
            prev_stats = json.loads(out_stats.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_stats = {}

    # Discover all inputs and snapshot live-growing files cleanly into a temp dir
    raw_inputs = discover_default_inputs()
    for extra_p in (Path(args.live_hands), Path(args.spectated_hands)):
        if extra_p.is_file() and extra_p.resolve() not in {p.resolve() for p in raw_inputs}:
            raw_inputs.insert(0, extra_p)
    if not raw_inputs:
        print("ERROR: No input JSONL files found.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="ih_human_refresh_") as tmp:
        tmp_dir = Path(tmp)
        snapped_inputs: list[Path] = []
        live_snap: Path | None = None
        live_target = Path(args.live_hands).resolve()
        for idx, p in enumerate(raw_inputs):
            snap = _snapshot_file(p, tmp_dir, idx)
            snapped_inputs.append(snap)
            if p.resolve() == live_target:
                live_snap = snap

        locked_val_uids = load_or_build_locked_val_uids(
            val_source_path=val_source,
            manifest_path=val_manifest,
            seed=DEFAULT_VAL_SEED,
            val_frac=DEFAULT_VAL_FRAC,
        )

        all_hands, pass_samples_train, merge_info = merge_human_logs(
            input_paths=snapped_inputs,
            locked_val_uids=locked_val_uids,
            bot_usernames=DEFAULT_BOT_USERNAMES,
            exclude_hash_val=True,
            seed=DEFAULT_VAL_SEED,
            val_frac=DEFAULT_VAL_FRAC,
        )
        stats = compute_dataset_stats(
            all_hands=all_hands,
            locked_val_uids=locked_val_uids,
            exclude_hash_val=True,
            seed=DEFAULT_VAL_SEED,
            val_frac=DEFAULT_VAL_FRAC,
        )
        bundle_meta = export_training_shards(
            all_hands=all_hands,
            pass_samples_train=pass_samples_train,
            locked_val_uids=locked_val_uids,
            out_train_jsonl=out_train,
            out_bundle_pt=out_bundle,
            exclude_hash_val=True,
            seed=DEFAULT_VAL_SEED,
            val_frac=DEFAULT_VAL_FRAC,
            device=torch.device(args.device),
        )
        spec_summary = _compute_spectated_elo_summary(all_hands)
        nick_trend = _compute_live_nickitak_trend(live_snap) if live_snap is not None else {"n_complete_hands": 0}

    # Independent on-disk zero-leakage hard assertion!
    n_train_disk, n_locked_disk = _verify_zero_leakage_on_disk(out_train, val_manifest)
    assert n_train_disk == bundle_meta["train_jsonl_hands"], "Train JSONL hand count mismatch!"

    full_report = {
        "refreshed_at_unix": int(time.time()),
        "inputs": [str(p) for p in raw_inputs],
        "locked_val_manifest": str(val_manifest),
        "n_locked_val_uids": n_locked_disk,
        "train_val_overlap": 0,
        "merge_info": merge_info,
        "dataset_stats": stats,
        "spectated_summary": spec_summary,
        "live_nickitak_trend": nick_trend,
        "bundle_meta": bundle_meta,
    }
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    # Compute deltas vs previous refresh
    prev_ds = prev_stats.get("dataset_stats", {})
    prev_bm = prev_stats.get("bundle_meta", {})
    d_total = stats["n_total_unique_clean_hands"] - prev_ds.get("n_total_unique_clean_hands", 0)
    d_train = stats["n_train_hands"] - prev_ds.get("n_train_hands", 0)
    d_spec = spec_summary["n_spectated_hands"] - prev_ds.get("by_source", {}).get("spectator", 0)
    d_rows = bundle_meta["n_play_nf_train"] - prev_bm.get("n_play_nf_train", 0)

    print("=" * 80)
    print("IRONHEART HUMAN DATASET REFRESH SUMMARY (ZERO-LEAKAGE HARD-VERIFIED)")
    print("=" * 80)
    print(f"Snapshotted inputs ({len(raw_inputs)}): {', '.join(p.name for p in raw_inputs)}")
    print(f"Zero-leakage check: 0 overlap across {n_train_disk} train UIDs vs {n_locked_disk} locked val UIDs [PASS]")
    print(
        f"Unique clean hands: {stats['n_total_unique_clean_hands']} ({d_total:+d}) | "
        f"TRAIN={stats['n_train_hands']} ({d_train:+d}) | "
        f"LOCKED_VAL={stats['n_locked_val_hands']} | EXTRA_HASH_VAL={stats['n_extra_hash_val_hands']}"
    )
    print(
        f"Training rows: play_nf_train={bundle_meta['n_play_nf_train']:,} ({d_rows:+,d}) | "
        f"belief_train={bundle_meta['n_belief_train']:,} | passes_train={bundle_meta['n_real_passes_train']}"
    )
    print(
        f"Spectated hands: {spec_summary['n_spectated_hands']} ({d_spec:+d}) | "
        f">=1700 Elo (any seat)={spec_summary['n_spectated_ge1700_any_seat']} | "
        f">=1700 Elo (table avg)={spec_summary['n_spectated_ge1700_table_avg']} | "
        f">=1400 Elo={spec_summary['n_spectated_ge1400_any_seat']} | "
        f"mean_elo={spec_summary['mean_spectated_seat_elo']} max_elo={spec_summary['max_spectated_seat_elo']}"
    )
    if nick_trend.get("n_complete_hands", 0) > 0:
        ov = nick_trend["overall"]
        l50 = nick_trend["last50"]
        pr = nick_trend["prior_before_last50"]
        print(
            f"Live nickitak (v11 gm-ultra, n={nick_trend['n_complete_hands']} hands): "
            f"Elo {nick_trend['rating_first']} -> {nick_trend['rating_latest']} "
            f"(delta={nick_trend['rating_delta']:+d}, min={nick_trend['rating_min']}, max={nick_trend['rating_max']})"
        )
        print(
            f"  Overall: raw={ov['avg_raw_pts']:.2f} delta={ov['avg_delta_pts']} pts/h | "
            f"SA={ov['shot_against_pct']:.2f}% (+26:{ov['shot_against_plus26_pct']:.2f}%, -26:{ov['shot_against_minus26_pct']:.2f}%) | "
            f"SF={ov['shot_for_pct']:.2f}%"
        )
        if pr:
            print(
                f"  Trend:   prior({pr['n']}h) raw={pr['avg_raw_pts']:.2f} delta={pr['avg_delta_pts']} SA+26={pr['shot_against_plus26_pct']:.2f}% "
                f"-> last50 raw={l50['avg_raw_pts']:.2f} delta={l50['avg_delta_pts']} SA+26={l50['shot_against_plus26_pct']:.2f}%"
            )
    print(f"Bundle size: {out_bundle.stat().st_size / (1024*1024):.1f} MiB | Refresh elapsed: {time.time() - t0:.2f}s")

    if args.upload_modal:
        upload_list = [
            (out_train, "/data/human_hands_train.jsonl"),
            (out_bundle, "/data/human_play_v4_bundle.pt"),
            (out_stats, "/data/human_data_stats.json"),
            (val_manifest, "/data/locked_playok_val_uids.json"),
        ]
        _upload_to_modal(upload_list, args.modal_volume, args.modal_ssh)
        print(f"[modal] Sync complete -> volume `{args.modal_volume}` (/vol/data/...)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
