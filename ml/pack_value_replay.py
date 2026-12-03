"""Pack Rust value-replay JSONL into family-disjoint, hash-verified NPZ shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from obs import CanonicalObs, PLAY_BAG_ROWS, sparse_indices_play

BUCKETS = {"leaf": 0, "control": 1, "sibling": 2}
DTYPES = {
    "family": np.uint64, "branch": np.int64, "bucket": np.int8,
    "ctx_h": np.float32, "ctx_th": np.float32, "ctx_cw": np.bool_,
    "ctx_qc": np.int64, "ctx_qb": np.bool_, "target_hearts": np.float32,
    "target_queen": np.int64, "target_u": np.float32, "class_mask": np.bool_,
    "component_mask": np.bool_, "component_u": np.float32, "moon_u": np.float32,
    "reference_u": np.float32, "scores": np.int16, "target_score": np.int64,
    "actor": np.int64, "root_seat": np.int64,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_for(family: int, seed: int) -> str:
    # Hash the family once; rows/branches/views can never cross the split boundary.
    key = hashlib.sha256(f"value-replay-v1/{seed}/{family}".encode()).digest()
    percentile = int.from_bytes(key[:8], "little") % 100
    return "train" if percentile < 70 else "selection" if percentile < 85 else "final"


def pack(source: Path, output: Path, models: Path, seed: int, provenance: dict) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    grouped = {name: [] for name in ("train", "selection", "final")}
    unique = set()
    groups = {}
    root_seats = {}
    def source_lines():
        with source.open() as handle:
            yield from handle
    for line_no, line in enumerate(source_lines(), 1):
        row = json.loads(line)
        identity = (row["family"], row["root"], row["branch"], row["bucket"], row["actor"])
        if identity in unique:
            raise ValueError(f"duplicate replay row at line {line_no}: {identity}")
        unique.add(identity)
        hearts = np.asarray(row["target_hearts"])
        queen = int(row["target_queen"])
        h = np.asarray(row["ctx_h"])
        if hearts.shape != (4,) or (hearts < h).any() or hearts.sum() != 13 or not 0 <= queen < 4:
            raise ValueError(f"invalid final heart/queen label at line {line_no}")
        if hearts[queen] == 13:
            supported = row["class_mask"][queen + 1]
        else:
            supported = False
            for w in range(4):
                b = h.copy()
                b[w] += row["ctx_th"]
                cells = row["component_mask"][9*(4*w+queen):9*(4*w+queen+1)]
                supported |= bool(row["class_mask"][0] and any(cells) and (hearts >= b).all())
        if not supported:
            raise ValueError(f"realized outcome has zero support at line {line_no}")
        flat = np.asarray(row.pop("obs"), dtype=np.int64)
        if flat.shape != (418,) or (flat < 0).any() or (flat > 255).any():
            raise ValueError(f"invalid canonical observation at line {line_no}")
        obs = CanonicalObs(cards=flat[:364].reshape(52, 7).tolist(), globals=flat[364:].tolist())
        dense = np.concatenate([(flat[:364].reshape(52, 7)[:, plane] > 0).astype(np.float32)
                                for plane in (0, 1, 2, 5)])
        sparse = [i for i in sparse_indices_play(obs) if i >= 208]
        if len(sparse) > 106:
            raise ValueError(f"sparse width overflow at line {line_no}: {len(sparse)}")
        # Child observations record the just-played root action. Card plane 3
        # is its absolute play ordinal; plane 4 is owner relative to child actor.
        if row["bucket"] == "sibling":
            cards = flat[:364].reshape(52, 7)
            latest = int(cards[:, 3].argmax())
            if cards[latest, 3] == 0 or cards[latest, 4] not in (1, 2, 3, 4):
                raise ValueError(f"cannot recover sibling root seat at line {line_no}")
            seat = (int(row["actor"]) + int(cards[latest, 4]) - 1) % 4
            root_key = (row["family"], row["root"])
            if root_key in root_seats and root_seats[root_key] != seat:
                raise ValueError(f"inconsistent root observer at line {line_no}")
            root_seats[root_key] = seat
        elif row["bucket"] == "control":
            root_key = (row["family"], row["root"])
            if root_key in root_seats and root_seats[root_key] != row["actor"]:
                raise ValueError(f"inconsistent control observer at line {line_no}")
            root_seats[root_key] = int(row["actor"])
        row["root_key"] = (row["family"], row["root"])
        row["dense"] = dense
        row["sparse"] = sparse[:-54] + [PLAY_BAG_ROWS] * (106 - len(sparse)) + sparse[-54:]
        key = (row["family"], row.pop("root"))
        row["group"] = groups.setdefault(key, len(groups))
        row["bucket"] = BUCKETS[row["bucket"]]
        grouped[split_for(int(row["family"]), seed)].append(row)
    for rows in grouped.values():
        for row in rows:
            if row["root_key"] not in root_seats:
                raise ValueError(f"root has no retained child/control to recover observer: {row['root_key']}")
            row["root_seat"] = root_seats[row.pop("root_key")]
    manifest = {
        "schema": "ironheart.value-replay.v1",
        "producer_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "models": {name: {"sha256": sha256(models / f"{name}.ihbn")}
                   for name in ("play", "pass", "belief")},
        "splits": {},
        "provenance": {
            **provenance, "source_jsonl_sha256": sha256(source), "split_seed": seed,
            "collector_source_sha256": sha256(Path("examples/value_replay.rs")),
            "pack_source_sha256": sha256(Path(__file__)),
            "split_rule": "SHA256(value-replay-v1/seed/family) mod100: 70/15/15",
            "labels": "play-origin only; one sampled posterior world per root; actor-visible continuations through terminal without DD cutoff; determined children omitted",
            "row_weighting": "uniform rows; sibling alternatives and leaf queries overrepresented relative to natural production traffic",
        },
    }
    for name, rows in grouped.items():
        if not rows:
            raise ValueError(f"no rows in {name}; collect more families")
        arrays = {k: np.asarray([r[k] for r in rows], dtype=dtype) for k, dtype in DTYPES.items()}
        for key, dtype in (("dense", np.float32), ("sparse", np.int64), ("group", np.int64)):
            arrays[key] = np.asarray([r[key] for r in rows], dtype=dtype)
        path = output / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        manifest["splits"][name] = {
            "path": path.name, "sha256": sha256(path), "rows": len(rows),
            "families": sorted(set(int(r["family"]) for r in rows)),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--split-seed", type=int, default=73)
    p.add_argument("--collector-command", required=True)
    args = p.parse_args()
    result = pack(args.source, args.output, args.models, args.split_seed,
                  {"collector_command": args.collector_command})
    print(json.dumps({k: {"rows": v["rows"], "families": len(v["families"])}
                      for k, v in result["splits"].items()}))


if __name__ == "__main__":
    main()
