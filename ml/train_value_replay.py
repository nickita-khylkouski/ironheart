#!/usr/bin/env python3
"""Targeted offline value-head-only trainer for the IronHeart PlayNet.

Motivation (docs/EXPERIMENT_LOG.md §15, ml/opt_reviews/v9_transfer_diagnosis.md):
V8 changed play value, policy and belief together and the match data could not
attribute the result. This trainer isolates the value head: every parameter is
frozen except `PlayNetGPU.value.weight` / `.bias`. The frozen trunk can be
precomputed once, so a full run is a small linear fit over cached activations.

The trainer consumes a versioned replay manifest (`ironheart.value-replay.v1`)
produced by `examples/value_replay.rs` and packed by the parent process. Every
observation carries the exact Rust-derived expectations (`component_u`,
`moon_u`, `reference_u`) so the Python integration can be verified against the
real incumbent before any training happens.

Semantics mirror `src/bots/nnue.rs`:
  * `compose_value`  : ``V = P_normal * sum(alpha * G/M) + sum_s P_moon[s] * U_moon[s]``
  * `component_index`: ``(w*4 + q)*9 + k``
  * `softmax_masked` : rows with no allowed entry produce all-zero output
  * the observer is already relative seat 0 in every stored tensor
"""

from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod  # noqa: E402
from gpu_models import PlayNetGPU, ValueLossGPU, frozen_ihbn  # noqa: E402

MANIFEST_SCHEMA = "ironheart.value-replay.v1"

# Component layout of the 149-dim value head.
NUM_CLASSES = 5        # 0 = normal, 1..4 = moon by relative shooter
NUM_COMPONENTS = 144   # (w*4 + q)*9 + k
VALUE_DESCRIPTOR_INDEX = 4  # play models: bag, l1, l2, policy, value, policy_tactical
VALUE_TOKENS = 149

# Loss coefficients from the v9 blueprint. Proposed initial values.
COEF_EVENT_BRIER = 0.35
COEF_U01_MSE = 1.0
COEF_SIBLING_MSE = 0.5

# Bucket codes stored in the dataset.
BUCKET_LEAF = 0
BUCKET_CONTROL = 1
BUCKET_SIBLING = 2
BUCKET_NAMES = {BUCKET_LEAF: "leaf", BUCKET_CONTROL: "control", BUCKET_SIBLING: "sibling"}
BRANCH_NONE = 255


class ManifestError(RuntimeError):
    """Raised for any structural problem with the replay manifest or shards."""


# ---------------------------------------------------------------------------
# Manifest + shard validation
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


@dataclass(frozen=True)
class ModelRef:
    name: str
    path: Path
    sha256: str

    def verify(self) -> str:
        actual = _sha256_file(self.path)
        _require(
            actual == self.sha256,
            f"model {self.name!r} sha256 mismatch: manifest {self.sha256} != file {actual}",
        )
        return actual


@dataclass(frozen=True)
class SplitRef:
    name: str
    path: Path
    sha256: str
    rows: int
    families: tuple[int, ...]


@dataclass(frozen=True)
class ReplayManifest:
    path: Path
    producer_commit: str
    models: dict[str, ModelRef]
    splits: dict[str, SplitRef]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def identity(self) -> dict[str, Any]:
        """Stable identity recorded in the run summary."""
        return {
            "manifest": str(self.path),
            "schema": MANIFEST_SCHEMA,
            "producer_commit": self.producer_commit,
            "models": {k: {"sha256": v.sha256} for k, v in sorted(self.models.items())},
            "splits": {
                k: {"sha256": v.sha256, "rows": v.rows, "families": list(v.families)}
                for k, v in sorted(self.splits.items())
            },
        }


def _parse_model_refs(raw: Any, base: Path) -> dict[str, ModelRef]:
    _require(isinstance(raw, dict) and raw, "manifest.models must be a non-empty object")
    refs: dict[str, ModelRef] = {}
    for name, entry in raw.items():
        _require(isinstance(entry, dict), f"manifest.models[{name!r}] must be an object")
        _require("sha256" in entry, f"manifest.models[{name!r}] missing sha256")
        sha = str(entry["sha256"])
        _require(len(sha) == 64, f"manifest.models[{name!r}].sha256 is not 64 hex chars")
        # A model may be referenced by path, or only by hash when it is the
        # incumbent passed on the command line (`--model`).
        if "path" in entry and entry["path"]:
            path = (base / str(entry["path"])).resolve()
            _require(path.exists(), f"model {name!r} not found at {path}")
            refs[name] = ModelRef(name, path, sha)
        else:
            refs[name] = ModelRef(name, Path(""), sha)
    return refs


def _parse_splits(raw: Any, base: Path, require_final: bool = True) -> dict[str, SplitRef]:
    _require(isinstance(raw, dict), "manifest.splits must be an object")
    required_names = ["train", "selection"] + (["final"] if require_final else [])
    for required in required_names:
        _require(required in raw, f"manifest.splits missing {required!r} split")
    splits: dict[str, SplitRef] = {}
    for name, entry in raw.items():
        _require(isinstance(entry, dict), f"manifest.splits[{name!r}] must be an object")
        for key in ("path", "sha256", "rows", "families"):
            _require(key in entry, f"manifest.splits[{name!r}] missing {key!r}")
        path = (base / str(entry["path"])).resolve()
        _require(path.exists(), f"split {name!r} not found at {path}")
        rows = int(entry["rows"])
        _require(rows > 0, f"split {name!r} has non-positive rows")
        families = tuple(sorted(int(f) for f in entry["families"]))
        _require(families, f"split {name!r} has no families")
        _require(len(set(families)) == len(families), f"split {name!r} family list has duplicates")
        splits[name] = SplitRef(name, path, str(entry["sha256"]), rows, families)
    return splits


def _check_split_disjointness(splits: dict[str, SplitRef]) -> None:
    names = sorted(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a].families) & set(splits[b].families)
            _require(
                not overlap,
                f"split leakage: families shared between {a!r} and {b!r}: {sorted(overlap)[:8]}",
            )


def load_manifest(path: str | Path, require_final: bool = True) -> ReplayManifest:
    """Read, structurally validate and return a replay manifest.

    Verifies file presence, split-family disjointness and every declared hash.
    A missing input raises instead of silently shrinking the run. Pass
    `require_final=False` only for smoke runs whose data carries no final split.
    """
    manifest_path = Path(path).resolve()
    _require(manifest_path.exists(), f"manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text())
    _require(isinstance(raw, dict), "manifest must be a JSON object")
    _require(raw.get("schema") == MANIFEST_SCHEMA, f"manifest schema must be {MANIFEST_SCHEMA!r}")
    _require("producer_commit" in raw, "manifest missing producer_commit")
    base = manifest_path.parent
    models = _parse_model_refs(raw.get("models"), base)
    splits = _parse_splits(raw.get("splits"), base, require_final=require_final)
    _check_split_disjointness(splits)
    return ReplayManifest(
        path=manifest_path,
        producer_commit=str(raw["producer_commit"]),
        models=models,
        splits=splits,
        provenance=dict(raw.get("provenance") or {}),
    )


# ---------------------------------------------------------------------------
# Split data
# ---------------------------------------------------------------------------

# (name, dtype, shape) for every declared array. Shapes are validated at load.
DENSE_W = 208
SPARSE_W = 106

ARRAY_SPECS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "dense": (np.float32, (None, DENSE_W)),
    "sparse": (np.int64, (None, SPARSE_W)),
    "family": (np.uint64, (None,)),
    "group": (np.int64, (None,)),
    "branch": (np.int64, (None,)),
    "bucket": (np.int8, (None,)),
    "ctx_h": (np.float32, (None, 4)),
    "ctx_th": (np.float32, (None,)),
    "ctx_cw": (np.bool_, (None, 4)),
    "ctx_qc": (np.int64, (None,)),
    "ctx_qb": (np.bool_, (None,)),
    "target_hearts": (np.float32, (None, 4)),
    "target_queen": (np.int64, (None,)),
    "target_u": (np.float32, (None, 4)),
    "class_mask": (np.bool_, (None, NUM_CLASSES)),
    "component_mask": (np.bool_, (None, NUM_COMPONENTS)),
    "component_u": (np.float32, (None, NUM_COMPONENTS, 4)),
    "moon_u": (np.float32, (None, 4, 4)),
    "reference_u": (np.float32, (None, 4)),
    "scores": (np.int16, (None, 4)),
    "target_score": (np.int64, (None,)),
    "actor": (np.int64, (None,)),
    "root_seat": (np.int64, (None,)),
}


@dataclass
class SplitData:
    """Validated, on-device arrays for one manifest split."""

    name: str
    arrays: dict[str, np.ndarray]

    @property
    def rows(self) -> int:
        return int(self.arrays["dense"].shape[0])

    def families(self) -> np.ndarray:
        return self.arrays["family"]

    def to_torch(self, device: torch.device) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key, value in self.arrays.items():
            if value.dtype == np.bool_:
                out[key] = torch.from_numpy(value).to(device)
            elif value.dtype == np.int64 or value.dtype == np.int8:
                out[key] = torch.from_numpy(value.astype(np.int64)).to(device)
            elif value.dtype == np.uint64:
                out[key] = torch.from_numpy(value.astype(np.int64)).to(device)
            else:
                out[key] = torch.from_numpy(value).to(device)
        return out


def _validate_split_arrays(name: str, arrays: dict[str, np.ndarray], spec: SplitRef) -> None:
    missing = [k for k in ARRAY_SPECS if k not in arrays]
    _require(not missing, f"split {name!r} missing arrays: {missing}")
    rows = int(arrays["dense"].shape[0])
    _require(rows == spec.rows, f"split {name!r} row count {rows} != manifest rows {spec.rows}")
    for key, (dtype, shape) in ARRAY_SPECS.items():
        arr = arrays[key]
        _require(arr.dtype == dtype, f"split {name!r} array {key!r} dtype {arr.dtype} != {dtype}")
        _require(arr.ndim == len(shape), f"split {name!r} array {key!r} ndim {arr.ndim} != {len(shape)}")
        for axis, expected in enumerate(shape):
            if expected is not None:
                _require(
                    arr.shape[axis] == expected,
                    f"split {name!r} array {key!r} axis {axis} size {arr.shape[axis]} != {expected}",
                )
        _require(arr.shape[0] == rows, f"split {name!r} array {key!r} first dim {arr.shape[0]} != {rows}")

    families = np.unique(arrays["family"])
    _require(
        set(int(f) for f in families) == set(spec.families),
        f"split {name!r} family set differs from manifest declaration",
    )

    for key in ("dense", "ctx_h", "ctx_th", "target_hearts", "target_u",
                "component_u", "moon_u", "reference_u"):
        _require(np.all(np.isfinite(arrays[key])), f"split {name!r} array {key!r} has non-finite values")

    _require(np.all(arrays["ctx_qc"] >= -1) and np.all(arrays["ctx_qc"] <= 3),
             f"split {name!r} ctx_qc outside [-1,3]")
    _require(np.all(arrays["target_queen"] >= 0) and np.all(arrays["target_queen"] <= 3),
             f"split {name!r} target_queen outside [0,3]")
    _require(np.all(arrays["actor"] >= 0) and np.all(arrays["actor"] <= 3),
             f"split {name!r} actor outside [0,3]")
    _require(np.all(arrays["root_seat"] >= 0) and np.all(arrays["root_seat"] <= 3),
             f"split {name!r} root_seat outside [0,3]")
    _require(np.all(np.isin(arrays["bucket"], list(BUCKET_NAMES))),
             f"split {name!r} bucket has unknown code")
    _require(np.all(arrays["branch"] >= 0) and np.all(arrays["branch"] <= 255),
             f"split {name!r} branch outside [0,255]")
    th = arrays["target_hearts"]
    _require(np.all(th >= 0), f"split {name!r} target_hearts negative")
    _require(np.all(np.abs(th.sum(axis=1) - 13.0) < 1e-3),
             f"split {name!r} target_hearts do not sum to 13")
    for key in ("target_u", "reference_u"):
        _require(np.all(arrays[key] >= -1e-4) and np.all(arrays[key] <= 1.0 + 1e-4),
                 f"split {name!r} array {key!r} outside [0,1]")

    # Masks: class support must be non-empty, component support only where normal exists.
    class_mask = arrays["class_mask"]
    _require(np.all(class_mask.any(axis=1)), f"split {name!r} has a row with zero class support")
    component_mask = arrays["component_mask"]
    normal = class_mask[:, 0]
    _require(
        not np.any(component_mask.any(axis=1) & ~normal),
        f"split {name!r} has normal components on rows without normal class support",
    )
    _require(
        not np.any(normal & ~component_mask.any(axis=1)),
        f"split {name!r} has normal class support with no normal component support",
    )

    hearts = arrays["target_hearts"]
    queen = arrays["target_queen"]
    h = arrays["ctx_h"]
    _require(np.all(hearts >= h), f"split {name!r} final hearts precede observed captures")
    moon = hearts[np.arange(rows), queen] == 13
    supported = np.zeros(rows, dtype=bool)
    supported[moon] = class_mask[np.arange(rows)[moon], queen[moon] + 1]
    for w in range(4):
        b = h.copy()
        b[:, w] += arrays["ctx_th"]
        q_cells = component_mask.reshape(rows, 4, 4, 9)[np.arange(rows), w, queen]
        supported |= ~moon & normal & q_cells.any(axis=1) & (hearts >= b).all(axis=1)
    _require(bool(supported.all()), f"split {name!r} realized outcome has zero support")


class SplitLoader:
    """Loads manifest splits on demand and records what was touched.

    Recording is what makes the "final read once" property testable: selection
    code paths must not appear in `loaded` until the final evaluation.
    """

    def __init__(self, manifest: ReplayManifest, verify_hashes: bool = True):
        self.manifest = manifest
        self.verify_hashes = verify_hashes
        self.loaded: list[str] = []
        self._cache: dict[str, SplitData] = {}

    def load(self, name: str) -> SplitData:
        if name in self._cache:
            return self._cache[name]
        spec = self.manifest.splits.get(name)
        _require(spec is not None, f"no split named {name!r}")
        if self.verify_hashes:
            actual = _sha256_file(spec.path)
            _require(
                actual == spec.sha256,
                f"split {name!r} sha256 mismatch: manifest {spec.sha256} != file {actual}",
            )
        with np.load(spec.path, allow_pickle=False) as handle:
            arrays = {key: handle[key] for key in handle.files}
        _validate_split_arrays(name, arrays, spec)
        data = SplitData(name=name, arrays=arrays)
        self._cache[name] = data
        self.loaded.append(name)
        return data


# ---------------------------------------------------------------------------
# Frozen-trunk precompute + differentiable value integration
# ---------------------------------------------------------------------------

def remap_sparse_to_model(
    sparse: torch.Tensor,
    model_rules_id: int,
    state_rules_id: int = 3,
    token_column: int = 102,
) -> torch.Tensor:
    """Remap the rules token (sparse column 102) to the model's native header.

    The production play payload declares rules token 2 while live settlement is
    shared-first rules 3, and the replay producer already encoded rules 2. An
    unconditional remap would corrupt that token, so this inspects the actual
    value: only a token equal to the rules-3 token is rewritten. Any other
    token is left untouched.
    """
    if int(model_rules_id) == int(state_rules_id):
        return sparse
    from gpu_env import _EnvTables

    tb = _EnvTables.get(sparse.device)
    rules2_token = int(tb.global_base_offsets[50].item()) + 2
    rules3_token = int(tb.global_base_offsets[50].item())
    column = sparse[:, token_column]
    valid = (column == rules2_token) | (column == rules3_token)
    if not bool(valid.all()):
        raise ManifestError("every sparse rules token must be native rules-2 or shared-first rules-3")
    if bool((column == rules2_token).all()):
        return sparse
    out = sparse.clone()
    out[:, token_column] = torch.where(column == rules3_token,
                                       torch.full_like(column, rules2_token), column)
    return out


@torch.no_grad()
def precompute_trunk(
    net: PlayNetGPU,
    dense: torch.Tensor,
    sparse: torch.Tensor,
    batch: int = 65536,
) -> torch.Tensor:
    """Run the frozen QAT trunk once and return detached `[N, h2]` activations.

    QAT is on for the whole computation, so these activations are exactly what
    the deployed integer trunk produces (`crelu` of the quantized affine stack).
    Because the trunk never updates, the value head can be fit on this cache.
    """
    device = next(net.parameters()).device
    chunks: list[torch.Tensor] = []
    for start in range(0, dense.shape[0], batch):
        d = dense[start:start + batch].to(device)
        s = sparse[start:start + batch].to(device)
        chunks.append(net.trunk_gpu(d, s).detach())
    return torch.cat(chunks, dim=0) if chunks else torch.empty((0, net.h2_dim), device=device)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Softmax over allowed entries; all-masked rows return zeros.

    Exact mirror of `src/bots/nnue.rs::softmax_masked`, which returns the zero
    vector when no entry is allowed (no NaN, no uniform fallback).
    """
    neg_inf = torch.finfo(logits.dtype).min
    safe = logits.masked_fill(~mask, neg_inf)
    row_max = safe.max(dim=-1, keepdim=True).values
    finite = torch.isfinite(row_max)
    row_max = torch.where(finite, row_max, torch.zeros_like(row_max))
    weights = torch.exp(safe - row_max) * mask
    denom = weights.sum(dim=-1, keepdim=True)
    return weights / denom.clamp_min(torch.finfo(logits.dtype).tiny)


def predict_u(
    value_logits: torch.Tensor,
    class_mask: torch.Tensor,
    component_mask: torch.Tensor,
    component_u: torch.Tensor,
    moon_u: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable expected utility, relative seats -> `[N, 4]`.

    ``V = P_normal * sum_components(alpha * component_u) + sum_s P_moon[s] * moon_u[s]``

    This is the batched form of `compose_value`, with the cached Rust
    expectations supplied by the dataset instead of the utility cache. A row
    with no class support yields zeros rather than NaN.
    """
    vl = value_logits.float()
    cls = masked_softmax(vl[:, :NUM_CLASSES], class_mask)
    comp = masked_softmax(vl[:, NUM_CLASSES:], component_mask)
    normal = torch.einsum("nc,ncj->nj", comp, component_u.float())  # [N, 4]
    out = cls[:, :1] * normal
    moons = cls[:, 1:]                                      # [N, 4] by relative shooter
    out = out + (moons[:, :, None] * moon_u.float()).sum(dim=1)
    return out


def value_nll_and_events(
    value_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    value_loss_fn: ValueLossGPU,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(nll[N], event_brier[N])` from the shared exact ValueLossGPU."""
    return value_loss_fn(
        value_logits,
        h=batch["ctx_h"].float(),
        table_hearts=batch["ctx_th"].float(),
        candidate_w=batch["ctx_cw"],
        queen_completed=batch["ctx_qc"].long(),
        queen_bundled=batch["ctx_qb"],
        target_hearts=batch["target_hearts"].float(),
        target_queen=batch["target_queen"].long(),
        return_event_brier=True,
    )


# ---------------------------------------------------------------------------
# Sibling pairs
# ---------------------------------------------------------------------------

def focal_index(root_seat: torch.Tensor, actor: torch.Tensor) -> torch.Tensor:
    """Relative-seat index of the root observer inside a child's prediction.

    Predictions are stored relative to the acting seat at each stored child.
    The root observer's own utility is at relative seat
    ``(root_seat - actor) mod 4`` in that child's ordering.
    """
    return (root_seat.long() - actor.long()) & 3


def take_focal(pred: torch.Tensor, root_seat: torch.Tensor, actor: torch.Tensor) -> torch.Tensor:
    """Select each row's root-observer utility from a `[N, 4]` relative prediction."""
    return pred.gather(1, focal_index(root_seat, actor).unsqueeze(1)).squeeze(1)


def build_sibling_pairs(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(i, j)` index pairs that are genuine sibling comparisons only.

    Family and group identify the common root board, so two children of the
    same root are comparable even when they were stored under different acting
    seats, outcome contexts or support masks. Only `bucket == sibling` rows
    participate. Every unordered pair of distinct branches within a root is
    emitted (roots have few stored branches). When the dataset contains no such
    pairs nothing is fabricated.
    """
    device = batch["family"].device
    family_np = batch["family"].reshape(-1).cpu().numpy().astype(np.int64)
    group_np = batch["group"].reshape(-1).cpu().numpy().astype(np.int64)
    branch_np = batch["branch"].reshape(-1).cpu().numpy()
    sibling_np = batch["bucket"].reshape(-1).cpu().numpy() == BUCKET_SIBLING
    order_np = np.lexsort((group_np, family_np))
    rows_out: list[int] = []
    for start in range(0, order_np.shape[0]):
        i = order_np[start]
        if not sibling_np[i]:
            continue
        for j in order_np[start + 1:]:
            if (family_np[j], group_np[j]) != (family_np[i], group_np[i]):
                break
            if not sibling_np[j] or branch_np[j] == branch_np[i]:
                continue
            rows_out.append(i)
            rows_out.append(j)
    if rows_out:
        left = torch.tensor(rows_out[0::2], dtype=torch.int64, device=device)
        right = torch.tensor(rows_out[1::2], dtype=torch.int64, device=device)
    else:
        left = torch.zeros(0, dtype=torch.int64, device=device)
        right = torch.zeros(0, dtype=torch.int64, device=device)
    return left, right


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    rows: int
    value_mse: float
    nll: float
    event_brier: float
    sibling_mse: float
    sibling_pairs: int
    by_bucket: dict[str, dict[str, float]]
    by_family: dict[str, Any]
    focal_value_mse: float = float("nan")
    leaf_value_mse: float = float("nan")
    leaf_focal_value_mse: float = float("nan")
    sibling_root_stats: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "value_mse": self.value_mse,
            "focal_value_mse": self.focal_value_mse,
            "leaf_value_mse": self.leaf_value_mse,
            "leaf_focal_value_mse": self.leaf_focal_value_mse,
            "nll": self.nll,
            "event_brier": self.event_brier,
            "sibling_mse": self.sibling_mse,
            "sibling_pairs": self.sibling_pairs,
            "sibling_root_stats": self.sibling_root_stats,
            "by_bucket": self.by_bucket,
            "by_family": self.by_family,
        }


def _family_grouped(value_error: torch.Tensor, families: torch.Tensor) -> dict[str, Any]:
    """Family-grouped mean and standard error (families, not rows, are independent)."""
    uniq, inverse = torch.unique(families, return_inverse=True)
    counts = torch.zeros(uniq.numel(), device=value_error.device).scatter_add_(
        0, inverse, torch.ones_like(value_error)
    )
    sums = torch.zeros(uniq.numel(), device=value_error.device).scatter_add_(0, inverse, value_error)
    means = sums / counts.clamp_min(1.0)
    n = means.numel()
    mean = means.mean()
    if n > 1:
        sem = means.std(unbiased=True) / math.sqrt(n)
    else:
        sem = torch.zeros((), device=value_error.device)
    return {
        "families": int(n),
        "mean": float(mean),
        "sem": float(sem),
        "min": float(means.min()) if n else None,
        "max": float(means.max()) if n else None,
    }


def _pair_root_key(batch: dict[str, torch.Tensor], left: torch.Tensor,
                   right: torch.Tensor) -> torch.Tensor:
    """Root identity `(family, group)` of a sibling pair; both members must agree."""
    same_family = bool((batch["family"][left] == batch["family"][right]).all())
    same_group = bool((batch["group"][left] == batch["group"][right]).all())
    if not (same_family and same_group):
        raise ValueError("sibling pair spans different (family, group) roots")
    return torch.stack([batch["family"][left].long(), batch["group"][left].long()], dim=1)


def _root_mean_and_family_stats(
    per_pair: torch.Tensor,
    root_key: torch.Tensor,
    families: torch.Tensor,
) -> dict[str, Any]:
    """Average pair errors within a root, then report family-clustered uncertainty.

    Sibling pairs from one root are not independent (they share a board), so the
    root is the unit of averaging and the family is the unit of uncertainty.
    """
    if per_pair.numel() == 0:
        return {"pairs": 0, "roots": 0, "families": 0, "mean": float("nan"),
                "sem": float("nan"), "within_root_mean": float("nan")}
    unique, inverse = torch.unique(root_key, dim=0, return_inverse=True)
    root_counts = torch.zeros(unique.shape[0], device=per_pair.device).scatter_add_(
        0, inverse, torch.ones_like(per_pair)
    )
    root_sums = torch.zeros(unique.shape[0], device=per_pair.device).scatter_add_(0, inverse, per_pair)
    root_means = root_sums / root_counts.clamp_min(1.0)
    # Family of each root group is the root key's first column.
    root_family = unique[:, 0]
    uniq_fam, fam_inverse = torch.unique(root_family, return_inverse=True)
    fam_counts = torch.zeros(uniq_fam.numel(), device=per_pair.device).scatter_add_(
        0, fam_inverse, torch.ones_like(root_means)
    )
    fam_sums = torch.zeros(uniq_fam.numel(), device=per_pair.device).scatter_add_(0, fam_inverse, root_means)
    fam_means = fam_sums / fam_counts.clamp_min(1.0)
    n = fam_means.numel()
    mean = fam_means.mean()
    sem = fam_means.std(unbiased=True) / math.sqrt(n) if n > 1 else torch.zeros((), device=per_pair.device)
    return {
        "pairs": int(per_pair.numel()),
        "roots": int(unique.shape[0]),
        "families": int(n),
        "mean": float(mean),
        "sem": float(sem),
        "within_root_mean": float(root_means.mean()),
    }


def evaluate(
    net: PlayNetGPU,
    batch: dict[str, torch.Tensor],
    trunk: torch.Tensor,
    value_loss_fn: ValueLossGPU,
) -> Metrics:
    """Score a split with the current value head.

    Row averages are over the sampler's query distribution, not natural
    play frequencies, and every recorded row comes from play-origin branches.
    """
    with torch.no_grad():
        value_logits = net._lin(trunk, net.value)
        pred = predict_u(
            value_logits, batch["class_mask"], batch["component_mask"],
            batch["component_u"], batch["moon_u"],
        )
        target = batch["target_u"].float()
        # Four-seat MSE (relative ordering) and the root observer's focal MSE.
        value_error = (pred - target).square().mean(dim=1)
        focal_error = (take_focal(pred, batch["root_seat"], batch["actor"])
                       - take_focal(target, batch["root_seat"], batch["actor"])).square()
        nll, events = value_nll_and_events(value_logits, batch, value_loss_fn)

        left, right = build_sibling_pairs(batch)
        sibling_pairs = int(left.numel())
        if sibling_pairs:
            # Compare the two children's focal utility for the shared root observer.
            delta_pred = (take_focal(pred[left], batch["root_seat"][left], batch["actor"][left])
                          - take_focal(pred[right], batch["root_seat"][right], batch["actor"][right]))
            delta_target = (take_focal(target[left], batch["root_seat"][left], batch["actor"][left])
                            - take_focal(target[right], batch["root_seat"][right], batch["actor"][right]))
            per_pair = (delta_pred - delta_target).square()
            root_key = _pair_root_key(batch, left, right)
            root_stats = _root_mean_and_family_stats(per_pair, root_key, batch["family"])
        else:
            per_pair = torch.zeros(0, device=pred.device)
            root_stats = _root_mean_and_family_stats(
                per_pair, torch.zeros((0, 2), dtype=torch.long, device=pred.device), batch["family"]
            )
        sibling_mse = root_stats["within_root_mean"]

        leaf_sel = batch["bucket"] == BUCKET_LEAF
        by_bucket: dict[str, dict[str, float]] = {}
        for code, name in BUCKET_NAMES.items():
            sel = batch["bucket"] == code
            count = int(sel.sum())
            if not count:
                continue
            by_bucket[name] = {
                "rows": count,
                "value_mse": float(value_error[sel].mean()),
                "focal_value_mse": float(focal_error[sel].mean()),
                "nll": float(nll[sel].mean()),
                "event_brier": float(events[sel].mean()),
                "sibling_pairs": sibling_pairs if code == BUCKET_SIBLING else 0,
                "sibling_mse": sibling_mse if code == BUCKET_SIBLING else float("nan"),
            }
        metrics = Metrics(
            rows=int(pred.shape[0]),
            value_mse=float(value_error.mean()),
            nll=float(nll.mean()),
            event_brier=float(events.mean()),
            sibling_mse=sibling_mse,
            sibling_pairs=sibling_pairs,
            by_bucket=by_bucket,
            by_family=_family_grouped(value_error, batch["family"]),
        )
        metrics.focal_value_mse = float(focal_error.mean())
        metrics.leaf_value_mse = float(value_error[leaf_sel].mean()) if bool(leaf_sel.any()) else float("nan")
        metrics.leaf_focal_value_mse = (
            float(focal_error[leaf_sel].mean()) if bool(leaf_sel.any()) else float("nan")
        )
        metrics.sibling_root_stats = root_stats
        return metrics


def paired_value_metrics(candidate, baseline, batch, trunk) -> dict:
    """Paired exact-byte errors, clustered by independent deal families."""
    def stats(values, families):
        if not values.numel():
            return {"families": 0, "family_mean_delta": None, "ci95": None}
        unique, inverse = torch.unique(families, return_inverse=True)
        counts = torch.zeros(unique.numel(), device=values.device).scatter_add_(0, inverse, torch.ones_like(values))
        means = torch.zeros_like(counts).scatter_add_(0, inverse, values) / counts
        arr = means.detach().cpu().numpy()
        rng = np.random.default_rng(20261203)
        boot = arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(axis=1) if len(arr) > 1 else None
        return {"families": len(arr), "family_mean_delta": float(arr.mean()),
                "row_mean_delta": float(values.mean()),
                "ci95": np.quantile(boot, [.025, .975]).tolist() if boot is not None else None, "bootstrap_draws": 10000 if boot is not None else 0}
    with torch.no_grad():
        def predict(net):
            return predict_u(net._lin(trunk, net.value), batch["class_mask"],
                batch["component_mask"], batch["component_u"], batch["moon_u"])
        c, b = predict(candidate), predict(baseline)
        target = batch["target_u"].float()
        cf = take_focal(c, batch["root_seat"], batch["actor"])
        bf = take_focal(b, batch["root_seat"], batch["actor"])
        tf = take_focal(target, batch["root_seat"], batch["actor"])
        leaf = batch["bucket"] == BUCKET_LEAF
        out = {"direction": "candidate minus incumbent; negative is lower error",
               "all_seat_mse": stats(((c-target).square()-(b-target).square()).mean(1), batch["family"]),
               "leaf_focal_mse": stats(((cf-tf).square()-(bf-tf).square())[leaf], batch["family"][leaf])}
        left, right = build_sibling_pairs(batch)
        delta = ((cf[left]-cf[right])-(tf[left]-tf[right])).square() \
              - ((bf[left]-bf[right])-(tf[left]-tf[right])).square()
        if left.numel():
            keys, inverse = torch.unique(_pair_root_key(batch,left,right), dim=0, return_inverse=True)
            counts = torch.zeros(keys.shape[0],device=delta.device).scatter_add_(0,inverse,torch.ones_like(delta))
            root_means = torch.zeros_like(counts).scatter_add_(0,inverse,delta)/counts
            out["sibling_gap_mse"] = stats(root_means, keys[:,0])
            out["sibling_gap_mse"].update({"roots": keys.shape[0], "pairs": left.numel()})
        else:
            out["sibling_gap_mse"] = stats(delta, batch["family"][:0])
        return out


def verify_reference_parity(
    net: PlayNetGPU,
    batch: dict[str, torch.Tensor],
    trunk: torch.Tensor,
    tolerance: float = 2e-5,
) -> dict[str, float]:
    """Confirm the Python integration reproduces Rust's cached `reference_u`.

    `reference_u` is `PlayNet::policy_value(...).value_rel` at the same
    observation, so the two must agree to float32 ordering noise. This runs
    before any training update and is the guard that the loss is optimizing the
    signal Rust actually consumes.
    """
    with torch.no_grad():
        value_logits = net._lin(trunk, net.value)
        pred = predict_u(
            value_logits, batch["class_mask"], batch["component_mask"],
            batch["component_u"], batch["moon_u"],
        )
        reference = batch["reference_u"].float()
        diff = (pred - reference).abs()
        max_abs = float(diff.max()) if diff.numel() else 0.0
    if max_abs > tolerance:
        worst = int(diff.reshape(-1).argmax())
        raise RuntimeError(
            f"reference_u parity failed: max |pred - reference_u| = {max_abs:.3e} "
            f"> {tolerance:.1e} (row {worst // diff.shape[1]}, seat {worst % diff.shape[1]})"
        )
    return {"max_abs": max_abs, "mean_abs": float(diff.mean())}


# ---------------------------------------------------------------------------
# Export: splice only the value descriptor into the incumbent payload
# ---------------------------------------------------------------------------

def _descriptor_offsets(raw: bytes, index: int) -> tuple[int, int, int, int, int, int]:
    """Return `(op, rows, cols, q_off, scale_off, bias_off)` for a descriptor."""
    header_end = ihbn_mod.HEADER_LEN + struct.unpack_from("<I", raw, 20)[0] * ihbn_mod.DESCRIPTOR_LEN
    if header_end > len(raw):
        raise ValueError("descriptor table overruns file")
    o = ihbn_mod.HEADER_LEN + index * ihbn_mod.DESCRIPTOR_LEN
    did, = struct.unpack_from("<H", raw, o)
    if did != index:
        raise ValueError(f"descriptor id {did} != {index}")
    op = raw[o + 2]
    rows, cols, q_off, s_off, b_off, q_len, _ = struct.unpack_from("<7I", raw, o + 4)
    return op, rows, cols, q_off, s_off, b_off


def quantize_value_descriptor(weight: torch.Tensor, bias: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-row int8 quantization of the value layer, matching `quantize_weights`."""
    # Use the same FP32 maximum/division/rounding as qat_linear, including ties.
    w = weight.detach().float()
    maximum = w.abs().amax(dim=1, keepdim=True)
    scale = torch.where(maximum > 1e-30, maximum / 127, torch.ones_like(maximum))
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return {"q": q.cpu().numpy(), "scales": scale.flatten().cpu().numpy(),
            "biases": bias.detach().float().cpu().numpy()}


def export_value_into_incumbent(
    incumbent_bytes: bytes,
    value_desc: dict[str, np.ndarray],
    value_index: int = VALUE_DESCRIPTOR_INDEX,
) -> bytes:
    """Return incumbent bytes with ONLY the value descriptor payload replaced.

    The header (including the rules token 2), arch id and every other
    descriptor stay byte-identical, which is why a normal re-export of the
    frozen layers is not used here. CRC-32 is recomputed over the new tail.
    """
    parsed = ihbn_mod.read_ihbn(incumbent_bytes)
    if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
        raise ValueError("incumbent is not a play model")
    descriptors = parsed["descriptors"]
    if not 0 <= value_index < len(descriptors):
        raise ValueError(f"value descriptor index {value_index} out of range")
    if descriptors[value_index]["rows"] != VALUE_TOKENS:
        raise ValueError(
            f"descriptor {value_index} has {descriptors[value_index]['rows']} rows, expected {VALUE_TOKENS}"
        )
    q = np.ascontiguousarray(value_desc["q"], dtype=np.int8)
    scales = np.ascontiguousarray(value_desc["scales"], dtype=np.float32)
    biases = np.ascontiguousarray(value_desc["biases"], dtype=np.float32)
    op, rows, cols, q_off, s_off, b_off = _descriptor_offsets(incumbent_bytes, value_index)
    if q.shape != (rows, cols) or scales.shape != (rows,) or biases.shape != (rows,):
        raise ValueError(f"value descriptor shape {q.shape} does not match incumbent {rows}x{cols}")
    buf = bytearray(incumbent_bytes)
    buf[q_off:q_off + q.size] = q.tobytes()
    buf[s_off:s_off + scales.size * 4] = scales.tobytes()
    buf[b_off:b_off + biases.size * 4] = biases.tobytes()
    struct.pack_into("<I", buf, 28, binascii.crc32(bytes(buf[ihbn_mod.HEADER_LEN:])) & 0xFFFFFFFF)
    out = bytes(buf)
    ihbn_mod.read_ihbn(out)  # re-validate container, CRC and layout
    return out


def descriptor_hashes(raw: bytes) -> list[str]:
    """Hash each descriptor's q/scale/bias payload, for freeze auditing."""
    parsed = ihbn_mod.read_ihbn(raw)
    hashes = []
    for i in range(len(parsed["descriptors"])):
        op, rows, cols, q_off, s_off, b_off = _descriptor_offsets(raw, i)
        blob = (
            raw[q_off:q_off + rows * cols]
            + raw[s_off:s_off + rows * 4]
            + raw[b_off:b_off + rows * 4]
        )
        hashes.append(hashlib.sha256(blob).hexdigest())
    return hashes


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class ValueReplayConfig:
    manifest: str = ""
    model: str = "models/play.ihbn"
    out_dir: str = "ml/checkpoints/v9_value_replay"
    epochs: int = 20
    batch_size: int = 32768
    lr: float = 1e-4
    lr_min: float = 1e-5
    seed: int = 42
    device: str = "auto"
    max_wall_minutes: float = 0.0
    require_parity: bool = True
    parity_tolerance: float = 2e-5
    selection_every: int = 1
    min_selection_improvement: float = 0.0
    allow_no_final: bool = False


def final_split_missing(loader: "SplitLoader") -> bool:
    """True when the manifest intentionally omits a final split (smoke runs)."""
    return "final" not in loader.manifest.splits


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def freeze_except_value(net: PlayNetGPU) -> list[nn.Parameter]:
    """Freeze every parameter except `value.weight` / `value.bias`."""
    for param in net.parameters():
        param.requires_grad_(False)
    for param in (net.value.weight, net.value.bias):
        param.requires_grad_(True)
    return [net.value.weight, net.value.bias]


def load_incumbent(model_path: str | Path, device: torch.device) -> PlayNetGPU:
    """Build a PlayNetGPU with QAT enabled and warm-start it from a real payload."""
    raw = Path(model_path).read_bytes()
    parsed = ihbn_mod.read_ihbn(raw)
    if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
        raise ValueError(f"{model_path} is not a play payload")
    if parsed["rules_id"] != 2:
        raise ValueError("this isolated experiment requires the production rules-2 play header")
    net = frozen_ihbn(raw, device)
    # The trunk retains original stored integer operands and scales. Only the
    # trainable value projection returns to STE quantization.
    del net.value.weight.ihbn_q
    del net.value.weight.ihbn_scale
    return net


def _cosine_lr(step: int, total: int, lr: float, lr_min: float) -> float:
    if total <= 1:
        return lr
    progress = min(1.0, step / float(total - 1))
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * progress))


def _make_value_loss_fn(device: torch.device) -> ValueLossGPU:
    return ValueLossGPU().to(device)


def _sibling_batch_loss(
    pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
    left: torch.Tensor,
    right: torch.Tensor,
    coef: float,
) -> tuple[torch.Tensor, int]:
    """Root-averaged focal sibling-gap MSE. Pairs are pre-filtered to bucket 2.

    Each pair contributes the root observer's own utility difference between two
    distinct child branches of the same `(family, group)`. Rows are averaged
    within a root before the batch mean so a root with many stored branches does
    not outweigh a root with few.
    """
    if left.numel() == 0:
        return pred.sum() * 0.0, 0
    target = batch["target_u"].float()
    delta_pred = (take_focal(pred[left], batch["root_seat"][left], batch["actor"][left])
                  - take_focal(pred[right], batch["root_seat"][right], batch["actor"][right]))
    delta_target = (take_focal(target[left], batch["root_seat"][left], batch["actor"][left])
                    - take_focal(target[right], batch["root_seat"][right], batch["actor"][right]))
    per_pair = (delta_pred - delta_target).square()
    root_key = _pair_root_key(batch, left, right)
    _, inverse = torch.unique(root_key, dim=0, return_inverse=True)
    root_counts = torch.zeros(inverse.max().item() + 1, device=per_pair.device).scatter_add_(
        0, inverse, torch.ones_like(per_pair)
    )
    root_sums = torch.zeros_like(root_counts).scatter_add_(0, inverse, per_pair)
    root_means = root_sums / root_counts.clamp_min(1.0)
    return coef * root_means.mean(), int(left.numel())


def train_value_replay(cfg: ValueReplayConfig, commit_fn: Any = None) -> dict[str, Any]:
    """Fit the value head only, select on the selection split, test on final once.

    `commit_fn(summary: dict) -> None` is an optional hook (used by the parent
    Modal runner to persist artifacts) and receives the summary before return.
    """
    if cfg.epochs <= 0 or cfg.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = select_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory {out_dir} is not empty; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(cfg.manifest, require_final=not cfg.allow_no_final)
    if "play" not in manifest.models:
        raise ManifestError("manifest must identify the frozen play model")
    model_ref = manifest.models["play"]
    model_path = Path(cfg.model)
    if model_ref is not None and model_ref.path != Path(""):
        model_path = model_ref.path
    if not model_path.exists():
        raise ManifestError(f"play model not found: {model_path}")

    incumbent_bytes = model_path.read_bytes()
    if model_ref is not None:
        actual = _sha256_file(model_path)
        if actual != model_ref.sha256:
            raise ManifestError(
                f"play model sha256 mismatch: manifest {model_ref.sha256} != file {actual}"
            )

    loader = SplitLoader(manifest)
    train_data = loader.load("train")
    selection_data = loader.load("selection")

    train = train_data.to_torch(device)
    selection = selection_data.to_torch(device)
    for split_batch in (train, selection):
        split_batch["sparse"] = remap_sparse_to_model(split_batch["sparse"], 2, 3)

    net = load_incumbent(model_path, device)
    freeze_except_value(net)
    value_loss_fn = _make_value_loss_fn(device)

    incumbent_descriptors = descriptor_hashes(incumbent_bytes)
    frozen_indices = [i for i in range(len(incumbent_descriptors)) if i != VALUE_DESCRIPTOR_INDEX]

    start_time = time.time()
    deadline = start_time + cfg.max_wall_minutes * 60.0 if cfg.max_wall_minutes > 0 else None

    # Fixed-trunk precompute (QAT on, trunk frozen).
    train_trunk = precompute_trunk(net, train["dense"], train["sparse"])
    selection_trunk = precompute_trunk(net, selection["dense"], selection["sparse"])

    # Sibling pairs are a property of the whole split, so they are built once.
    # A minibatch keeps only pairs whose two members both landed in it.
    train_left, train_right = build_sibling_pairs(train)
    train_pair_count = int(train_left.numel())
    if train_pair_count and cfg.batch_size < train["dense"].shape[0]:
        raise ValueError("this pilot requires a full-split batch to preserve every sibling pair")

    # Reference parity must hold on the real incumbent before any update.
    parity: dict[str, Any] = {"checked": False}
    if cfg.require_parity:
        parity_sel = verify_reference_parity(net, selection, selection_trunk, cfg.parity_tolerance)
        parity_train = verify_reference_parity(net, train, train_trunk, cfg.parity_tolerance)
        parity = {"checked": True, "selection": parity_sel, "train": parity_train,
                  "tolerance": cfg.parity_tolerance}

    baseline_selection = evaluate(net, selection, selection_trunk, value_loss_fn)

    optimizer = torch.optim.AdamW([net.value.weight, net.value.bias], lr=cfg.lr, weight_decay=0.0)
    train_rows = train["dense"].shape[0]
    steps_per_epoch = max(1, math.ceil(train_rows / cfg.batch_size))
    total_steps = cfg.epochs * steps_per_epoch
    permutation = torch.randperm(train_rows, device=device)
    best: dict[str, Any] = {
        "step": -1,
        "value_mse": baseline_selection.value_mse,
        "selection": baseline_selection,
        "improved": False,
        "head": {k: v.detach().cpu().clone() for k, v in net.value.state_dict().items()},
        "bytes": incumbent_bytes,
    }
    history: list[dict[str, Any]] = []
    global_step = 0
    stopped_early = False

    for epoch in range(cfg.epochs):
        permutation = torch.randperm(train_rows, device=device)
        for step_in_epoch in range(steps_per_epoch):
            if deadline is not None and time.time() > deadline:
                stopped_early = True
                break
            lr_now = _cosine_lr(global_step, total_steps, cfg.lr, cfg.lr_min)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            offset = (step_in_epoch * cfg.batch_size) % train_rows
            index = permutation[offset:offset + cfg.batch_size]
            if index.numel() == 0:
                continue
            sub = {k: v[index] for k, v in train.items()}
            sub_trunk = train_trunk[index]

            optimizer.zero_grad(set_to_none=True)
            value_logits = net._lin(sub_trunk, net.value)
            nll, events = value_nll_and_events(value_logits, sub, value_loss_fn)
            pred = predict_u(
                value_logits, sub["class_mask"], sub["component_mask"],
                sub["component_u"], sub["moon_u"],
            )
            u_mse = (pred - sub["target_u"].float()).square().mean()
            # Keep only sibling pairs whose two members both fell in this minibatch,
            # mapped to minibatch-local positions for the loss indexing.
            if train_pair_count:
                position = torch.full((train_rows,), -1, dtype=torch.long, device=device)
                position[index] = torch.arange(index.numel(), device=device)
                keep = (position[train_left] >= 0) & (position[train_right] >= 0)
                mb_left = position[train_left[keep]]
                mb_right = position[train_right[keep]]
            else:
                mb_left = mb_right = train_left[:0]
            sibling_loss, pair_count = _sibling_batch_loss(
                pred, sub, mb_left, mb_right, coef=COEF_SIBLING_MSE,
            )
            loss = (
                nll.mean()
                + COEF_EVENT_BRIER * events.mean()
                + COEF_U01_MSE * u_mse
                + sibling_loss
            )
            loss.backward()
            optimizer.step()
            global_step += 1

            if step_in_epoch % 200 == 0:
                history.append({
                    "epoch": epoch, "step": global_step, "lr": lr_now, "loss": float(loss.detach()),
                    "nll": float(nll.mean().detach()), "event_brier": float(events.mean().detach()),
                    "u01_mse": float(u_mse.detach()), "sibling_pairs": pair_count,
                })
            should_select = (
                cfg.selection_every > 0
                and global_step % cfg.selection_every == 0
            )
            if should_select:
                candidate_bytes = export_value_into_incumbent(incumbent_bytes,
                    quantize_value_descriptor(net.value.weight, net.value.bias))
                candidate_eval = frozen_ihbn(candidate_bytes, device)
                metrics = evaluate(candidate_eval, selection, selection_trunk, value_loss_fn)
                if metrics.value_mse < best["value_mse"] - cfg.min_selection_improvement:
                    best = {"step": global_step, "value_mse": metrics.value_mse,
                            "selection": metrics, "improved": True,
                            "head": {k: v.detach().cpu().clone() for k, v in net.value.state_dict().items()},
                            "bytes": candidate_bytes}
                if global_step % (cfg.selection_every * 25) == 0:
                    history.append({"step": global_step, "selection_value_mse": metrics.value_mse,
                                    "best": best["value_mse"]})
        if stopped_early:
            break

    # Snapshot at the actual winning step; the last update is not necessarily best.
    net.value.load_state_dict(best["head"])
    torch.save({**best["head"], "step": best["step"]}, out_dir / "selected_value_head.pt")

    selected_bytes = best["bytes"]
    selected_net = frozen_ihbn(selected_bytes, device)
    selected_metrics = evaluate(selected_net, selection, selection_trunk, value_loss_fn)

    # Final holdout is read exactly once, after selection is frozen. `allow_no_final`
    # lets smoke runs on tiny data avoid touching the real pilot's final shard.
    baseline_final = None
    paired_final = None
    if cfg.allow_no_final:
        final_metrics = None
    else:
        final_data = loader.load("final")
        final = final_data.to_torch(device)
        final["sparse"] = remap_sparse_to_model(final["sparse"], 2, 3)
        final_trunk = precompute_trunk(net, final["dense"], final["sparse"])
        final_metrics = evaluate(selected_net, final, final_trunk, value_loss_fn)
        baseline_net = frozen_ihbn(incumbent_bytes, device)
        baseline_final = evaluate(baseline_net, final, final_trunk, value_loss_fn)
        paired_final = paired_value_metrics(selected_net, baseline_net, final, final_trunk)

    # Export: splice only the value descriptor into the incumbent bytes.
    # Reuse the immutable bytes that won selection; never re-export a later head.
    export_path = out_dir / "selected.ihbn"
    export_path.write_bytes(selected_bytes)

    exported_descriptors = descriptor_hashes(selected_bytes)
    frozen_ok = all(
        exported_descriptors[i] == incumbent_descriptors[i] for i in frozen_indices
    )
    if not frozen_ok:
        raise RuntimeError("export drifted: a frozen descriptor changed bytes")

    elapsed = time.time() - start_time
    summary = {
        "schema": "ironheart.value-replay.summary.v1",
        "producer_commit": manifest.producer_commit,
        "flags": {
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "lr_min": cfg.lr_min,
            "seed": cfg.seed,
            "device": device.type,
            "max_wall_minutes": cfg.max_wall_minutes,
            "require_parity": cfg.require_parity,
            "qat": bool(net.qat),
            "stopped_early": stopped_early,
            "completed_epochs": epoch + (0 if stopped_early else 1),
        },
        "manifest_identity": manifest.identity,
        "model_path": str(model_path),
        "incumbent_sha256": hashlib.sha256(incumbent_bytes).hexdigest(),
        "export_sha256": hashlib.sha256(selected_bytes).hexdigest(),
        "export_path": str(export_path),
        "value_descriptor_index": VALUE_DESCRIPTOR_INDEX,
        "frozen_descriptor_indices": frozen_indices,
        "frozen_descriptor_hashes_ok": frozen_ok,
        "rules_id_preserved": int(ihbn_mod.read_ihbn(selected_bytes)["rules_id"]),
        "parity": parity,
        "baseline_selection": baseline_selection.as_dict(),
        "selected_selection": selected_metrics.as_dict(),
        "selected_flag": bool(best["improved"]),
        "selected_step": int(best["step"]),
        "final_holdout": final_metrics.as_dict() if final_metrics is not None else None,
        "baseline_final_holdout": baseline_final.as_dict() if baseline_final is not None else None,
        "paired_final_changes": paired_final,
        "final_read_once": (loader.loaded.count("final") == 1) if final_metrics is not None else False,
        "final_skipped": final_metrics is None,
        "splits_loaded": list(loader.loaded),
        "family_counts": {
            name: len(manifest.splits[name].families) for name in manifest.splits
        },
        "sibling_pairs_total_train": train_pair_count,
        "history": history,
        "elapsed_seconds": elapsed,
        "notes": [
            "Value-head-only: all non-value parameters frozen and trunk precomputed.",
            "Shared-first U01 settlement targets with the incumbent rules token 2.",
            "All rows are play-origin: this dataset contains no pass-origin branches, "
            "so no pass-origin noninferiority gate can be evaluated from it.",
            "Row averages follow the sampler's query distribution, not natural play "
            "frequencies; they are not calibration weights.",
            "No Elo or match-strength claim is made by this summary.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    if commit_fn is not None:
        commit_fn(summary)
    return summary


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with null so the summary is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return _json_safe(value.item())
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IronHeart offline value-head-only replay trainer")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", default="models/play.ihbn")
    parser.add_argument("--out-dir", default="ml/checkpoints/v9_value_replay")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-wall-minutes", type=float, default=0.0)
    parser.add_argument("--selection-every", type=int, default=1)
    parser.add_argument("--no-parity", action="store_true")
    parser.add_argument("--parity-tolerance", type=float, default=2e-5)
    parser.add_argument("--no-final", action="store_true",
                        help="skip final holdout entirely; select on selection split only")
    args = parser.parse_args(argv)
    cfg = ValueReplayConfig(
        manifest=args.manifest,
        model=args.model,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        seed=args.seed,
        device=args.device,
        max_wall_minutes=args.max_wall_minutes,
        require_parity=not args.no_parity,
        parity_tolerance=args.parity_tolerance,
        selection_every=args.selection_every,
        allow_no_final=args.no_final,
    )
    summary = train_value_replay(cfg)
    print(json.dumps({k: summary[k] for k in (
        "selected_flag", "selected_step", "frozen_descriptor_hashes_ok",
        "final_read_once", "export_sha256", "elapsed_seconds",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
