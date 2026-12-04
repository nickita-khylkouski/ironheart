#!/usr/bin/env python3
"""Offline flexible value residual pilot over the frozen IronHeart play net.

Motivation (docs/EXPERIMENT_LOG.md §19, ml/opt_reviews/value_support_audit.md):
the existing 149-output factored head composes a fixed-component expectation and
therefore provably cannot represent every forced loss (witness: seat-0 U01 floor
0.622700). The held value-only fit could only re-weight inside that same
simplex. Before designing a versioned Rust/IBN ABI, we measure offline whether a
tiny learned residual over legal public features can reduce the runtime utility
error.

This module is deliberately separate from ``train_value_replay.py`` (control) and
does not modify it, the Rust core, the export format or the production payload.

Design (all frozen except the new residual MLP):

* **Frozen reference.** The incumbent play payload is loaded exactly as
  ``train_value_replay`` does (stored INT8 trunk + exported scales, QAT on). The
  frozen trunk activations ``z`` are precomputed once for train and selection.
* **Baseline utility.** ``reference_u`` (cached Rust ``value_rel``) is the
  baseline. Its ``eps`` softmax floor is reused, so the prediction keeps the
  baseline normalisation and simplex structure.
* **Residual head.** A tiny MLP ``[z | reference_u | relative score/target gap |
  root-seat relative score]`` -> hidden -> ``4`` log-utility corrections. The
  label ``target_u`` is never an input. The final projection is zero-initialised,
  so at step 0 the residual is exactly zero and the model reduces to the
  baseline. There are no old component constants to modify: the residual is
  additive in log space.
* ``pred = softmax(log(clamp(reference_u, eps)) + residual)``. This admits
  arbitrarily low actor utility (the .6227 floor is only a baseline artefact)
  while keeping a probability simplex and never being exactly zero.
* **Loss.** Four-seat U01 MSE + 0.5 * root-focal sibling-gap MSE, with leaf rows
  up-weighted 3x (predeclared hypothesis: training emphasis where runtime
  queries actually land). Sibling pairs reuse ``build_sibling_pairs`` and
  ``_sibling_batch_loss`` verbatim. No outcome NLL: a direct utility has no
  outcome distribution.
* **Selection.** Root-focal leaf MSE on the selection split, guarded by "overall
  MSE and root-averaged sibling-gap MSE no worse than baseline". Selection never
  reads the final split; when the manifest has no final split the run passes
  ``require_final=False`` and the summary records ``final_result`` as explicitly
  not loaded.

This is an FP32 prototype. It has no IHBN export, no Rust deployment and no
production-strength claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_value_replay as vr  # noqa: E402

SCHEMA = "ironheart.utility-residual.summary.v1"

# Reused constants from the control trainer (read-only references, not redefined
# semantics): BUCKET_LEAF == 0, sibling pairs compare the shared root observer.
BUCKET_LEAF = vr.BUCKET_LEAF

# Predeclared hypothesis constants (one preset; no tuning).
LEAF_WEIGHT = 3.0
COEF_SIBLING_GAP = 0.5
EPS = 1e-6
DEFAULT_HIDDEN = 32
SOURCE_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


class ResidualError(RuntimeError):
    """Raised for any structural problem with the residual pilot inputs."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ResidualError(message)


def _sha256_file(path: Path) -> str:
    return vr._sha256_file(path)


# ---------------------------------------------------------------------------
# Feature construction (legal public quantities only)
# ---------------------------------------------------------------------------

def build_features(
    trunk: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Concatenate frozen trunk + baseline + relative score/gap public features.

    Every term is a frozen activation or a cached public quantity that is
    available at prediction time: ``reference_u`` (the incumbent's own cached
    value), per-seat match scores and the target score. The supervised label
    ``target_u`` is deliberately **excluded** from the feature vector; including
    it would let the residual copy the label and report a meaningless near-zero
    error. Row means are subtracted from the score terms so the per-row feature
    is invariant to a common additive shift.
    """
    scores = batch["scores"].float()
    target_score = batch["target_score"].float().unsqueeze(1)
    reference_u = batch["reference_u"].float()
    gap = (target_score - scores) / 10.0
    rel_gap = gap - gap.mean(dim=1, keepdim=True)
    rel_scores = (scores - scores.mean(dim=1, keepdim=True)) / 10.0
    return torch.cat([trunk, reference_u, rel_gap, rel_scores], dim=1)


def feature_dim(h2: int) -> int:
    return h2 + 4 + 4 + 4


# ---------------------------------------------------------------------------
# Residual model
# ---------------------------------------------------------------------------

class UtilityResidual(nn.Module):
    """Tiny MLP producing a four-seat log-utility residual; zero at init."""

    def __init__(self, in_dim: int, hidden: int = DEFAULT_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def residual_predict(
    reference_u: torch.Tensor,
    features: torch.Tensor,
    model: UtilityResidual,
) -> torch.Tensor:
    """``softmax(log(clamp(baseU, eps)) + residual)``; a simplex, never exactly 0."""
    log_base = torch.log(torch.clamp(reference_u.float(), min=EPS))
    return torch.softmax(log_base + model(features), dim=1)


def baseline_predict(reference_u: torch.Tensor) -> torch.Tensor:
    """The residual-free prediction at initialisation (baseline preservation)."""
    return torch.softmax(torch.log(torch.clamp(reference_u.float(), min=EPS)), dim=1)


# ---------------------------------------------------------------------------
# Metrics (local helpers; the old trainer is not edited)
# ---------------------------------------------------------------------------

@dataclass
class ResidualMetrics:
    rows: int
    all_seat_mse: float
    leaf_focal_mse: float
    sibling_gap_mse: float
    sibling_pairs: int
    leaf_rows: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "all_seat_mse": self.all_seat_mse,
            "leaf_focal_mse": self.leaf_focal_mse,
            "sibling_gap_mse": self.sibling_gap_mse,
            "sibling_pairs": self.sibling_pairs,
            "leaf_rows": self.leaf_rows,
        }


def _root_averaged_sibling_gap(
    pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
    left: torch.Tensor,
    right: torch.Tensor,
) -> tuple[float, int]:
    """Root-averaged focal sibling-gap MSE, matching the control's aggregation."""
    if left.numel() == 0:
        return float("nan"), 0
    target = batch["target_u"].float()
    delta_pred = (vr.take_focal(pred[left], batch["root_seat"][left], batch["actor"][left])
                  - vr.take_focal(pred[right], batch["root_seat"][right], batch["actor"][right]))
    delta_target = (vr.take_focal(target[left], batch["root_seat"][left], batch["actor"][left])
                    - vr.take_focal(target[right], batch["root_seat"][right], batch["actor"][right]))
    per_pair = (delta_pred - delta_target).square()
    root_key = vr._pair_root_key(batch, left, right)
    _, inverse = torch.unique(root_key, dim=0, return_inverse=True)
    counts = torch.zeros(inverse.max().item() + 1, device=per_pair.device).scatter_add_(
        0, inverse, torch.ones_like(per_pair))
    sums = torch.zeros_like(counts).scatter_add_(0, inverse, per_pair)
    return float((sums / counts.clamp_min(1.0)).mean()), int(left.numel())


@torch.no_grad()
def evaluate_residual(
    model: UtilityResidual,
    features: torch.Tensor,
    batch: dict[str, torch.Tensor],
    leaf_weighted: bool = False,
) -> ResidualMetrics:
    """Score a split; ``leaf_weighted`` reports the training-weighted loss value."""
    pred = residual_predict(batch["reference_u"], features, model)
    target = batch["target_u"].float()
    all_seat = (pred - target).square().mean(dim=1)
    focal = vr.take_focal(pred, batch["root_seat"], batch["actor"])
    focal_target = vr.take_focal(target, batch["root_seat"], batch["actor"])
    focal_err = (focal - focal_target).square()
    leaf = batch["bucket"] == BUCKET_LEAF
    leaf_rows = int(leaf.sum())
    leaf_focal = float(focal_err[leaf].mean()) if leaf_rows else float("nan")
    left, right = vr.build_sibling_pairs(batch)
    sibling_gap, pairs = _root_averaged_sibling_gap(pred, batch, left, right)
    return ResidualMetrics(
        rows=int(pred.shape[0]),
        all_seat_mse=float(all_seat.mean()),
        leaf_focal_mse=leaf_focal,
        sibling_gap_mse=sibling_gap,
        sibling_pairs=pairs,
        leaf_rows=leaf_rows,
    )


@torch.no_grad()
def paired_bootstrap_changes(
    model: UtilityResidual,
    features: torch.Tensor,
    batch: dict[str, torch.Tensor],
    draws: int = 10000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired family bootstrap of candidate-minus-baseline squared-error changes.

    Exploratory only: the selection split has been observed repeatedly, so these
    intervals are not fresh final evidence.
    """
    target = batch["target_u"].float()
    cand = residual_predict(batch["reference_u"], features, model)
    base = baseline_predict(batch["reference_u"])
    families = batch["family"]

    def stats(delta: torch.Tensor, keys: torch.Tensor) -> dict[str, Any]:
        if not delta.numel():
            return {"families": 0, "family_mean_delta": None, "ci95": None}
        uniq, inverse = torch.unique(keys, return_inverse=True)
        counts = torch.zeros(uniq.numel(), device=delta.device).scatter_add_(
            0, inverse, torch.ones_like(delta))
        family_means = torch.zeros_like(counts).scatter_add_(0, inverse, delta) / counts
        arr = family_means.detach().cpu().numpy()
        if arr.size > 1:
            rng = np.random.default_rng(seed)
            boot = arr[rng.integers(0, arr.size, size=(draws, arr.size))].mean(axis=1)
            ci = np.quantile(boot, [0.025, 0.975]).tolist()
        else:
            ci = None
        return {"families": int(arr.size), "family_mean_delta": float(arr.mean()),
                "row_mean_delta": float(delta.mean()), "ci95": ci,
                "bootstrap_draws": draws if ci is not None else 0}

    cand_all = (cand - target).square().mean(dim=1)
    base_all = (base - target).square().mean(dim=1)
    cf = vr.take_focal(cand, batch["root_seat"], batch["actor"])
    bf = vr.take_focal(base, batch["root_seat"], batch["actor"])
    tf = vr.take_focal(target, batch["root_seat"], batch["actor"])
    leaf = batch["bucket"] == BUCKET_LEAF
    out: dict[str, Any] = {
        "direction": "candidate minus baseline; negative is lower error",
        "all_seat_mse": stats(cand_all - base_all, families),
        "leaf_focal_mse": stats(((cf - tf).square() - (bf - tf).square())[leaf], families[leaf]),
    }
    left, right = vr.build_sibling_pairs(batch)
    if left.numel():
        delta = ((cf[left] - cf[right]) - (tf[left] - tf[right])).square() \
              - ((bf[left] - bf[right]) - (tf[left] - tf[right])).square()
        root_key = vr._pair_root_key(batch, left, right)
        uniq, inverse = torch.unique(root_key, dim=0, return_inverse=True)
        counts = torch.zeros(uniq.shape[0], device=delta.device).scatter_add_(
            0, inverse, torch.ones_like(delta))
        root_means = torch.zeros_like(counts).scatter_add_(0, inverse, delta) / counts
        out["sibling_gap_mse"] = stats(root_means, uniq[:, 0])
        out["sibling_gap_mse"].update({"roots": int(uniq.shape[0]), "pairs": int(left.numel())})
    else:
        out["sibling_gap_mse"] = stats(cf[:0], families[:0])
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class ResidualConfig:
    manifest: str = "ml/data/v9_leaf_pilot/packed/manifest.json"
    model: str = "models/play.ihbn"
    out_dir: str = "ml/checkpoints/v9_utility_residual_s42"
    hidden: int = DEFAULT_HIDDEN
    lr: float = 1e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    max_updates: int = 1000
    seed: int = 42
    device: str = "cpu"
    max_wall_minutes: float = 5.0
    require_parity: bool = True
    parity_tolerance: float = 2e-5
    threads: int = 4
    allow_no_final: bool = True
    selection_every: int = 1


def _source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {
        "train_utility_residual.py": hashlib.sha256((here / "train_utility_residual.py").read_bytes()).hexdigest(),
        "train_value_replay.py": hashlib.sha256((here / "train_value_replay.py").read_bytes()).hexdigest(),
    }


def train_utility_residual(cfg: ResidualConfig, commit_fn: Any = None) -> dict[str, Any]:
    """Fit the residual MLP only; frozen payload, control trunk and labels untouched."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    device = vr.select_device(cfg.device)

    out_dir = Path(cfg.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory {out_dir} is not empty; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = vr.load_manifest(cfg.manifest, require_final=not cfg.allow_no_final)
    _require("play" in manifest.models, "manifest must identify the frozen play model")
    model_ref = manifest.models["play"]
    model_path = model_ref.path if model_ref.path != Path("") else Path(cfg.model)
    _require(model_path.exists(), f"play model not found: {model_path}")
    incumbent_bytes = model_path.read_bytes()
    actual_model_sha = _sha256_file(model_path)
    _require(actual_model_sha == model_ref.sha256,
             f"play model sha256 mismatch: manifest {model_ref.sha256} != file {actual_model_sha}")

    loader = vr.SplitLoader(manifest)
    train_data = loader.load("train")
    selection_data = loader.load("selection")
    train = train_data.to_torch(device)
    selection = selection_data.to_torch(device)
    for split_batch in (train, selection):
        split_batch["sparse"] = vr.remap_sparse_to_model(split_batch["sparse"], 2, 3)

    net = vr.load_incumbent(model_path, device)

    start_time = time.time()
    deadline = start_time + cfg.max_wall_minutes * 60.0 if cfg.max_wall_minutes > 0 else None

    # Frozen-trunk precompute. QAT is on and the trunk never updates.
    train_trunk = vr.precompute_trunk(net, train["dense"], train["sparse"])
    selection_trunk = vr.precompute_trunk(net, selection["dense"], selection["sparse"])
    train_features = build_features(train_trunk, train)
    selection_features = build_features(selection_trunk, selection)

    # Frozen-reference parity before any fit: the reused baseline must equal the
    # Rust-cached value at the same observation.
    parity: dict[str, Any] = {"checked": False}
    if cfg.require_parity:
        with torch.no_grad():
            logits = net._lin(selection_trunk, net.value)
            pred = vr.predict_u(logits, selection["class_mask"], selection["component_mask"],
                                selection["component_u"], selection["moon_u"])
            diff = (pred - selection["reference_u"].float()).abs()
            max_abs = float(diff.max())
        _require(max_abs <= cfg.parity_tolerance,
                 f"reference_u parity failed: max |pred - reference| = {max_abs:.3e}")
        parity = {"checked": True, "split": "selection", "max_abs": max_abs,
                  "mean_abs": float(diff.mean()), "tolerance": cfg.parity_tolerance}

    # Frozen-parameter guard: no play-net parameter may receive a gradient.
    for param in net.parameters():
        param.requires_grad_(False)

    model = UtilityResidual(train_features.shape[1], cfg.hidden).to(device)

    baseline_train = evaluate_residual(model, train_features, train)
    baseline_selection = evaluate_residual(model, selection_features, selection)
    with torch.no_grad():
        init_drift = float((residual_predict(selection["reference_u"], selection_features, model)
                            - baseline_predict(selection["reference_u"])).abs().max())
    ridge = float(model.net[0].weight.abs().max().detach())
    _require(init_drift == 0.0, f"initial residual is not exactly zero (max drift {init_drift})")

    train_left, train_right = vr.build_sibling_pairs(train)
    train_pair_count = int(train_left.numel())
    pair_roots = None
    if train_pair_count:
        pair_key = vr._pair_root_key(train, train_left, train_right)
        _, pair_roots = torch.unique(pair_key, dim=0, return_inverse=True)

    # Leaf row weights: 3x for bucket 0, 1x otherwise (predeclared).
    row_weight = torch.where(train["bucket"] == BUCKET_LEAF,
                             torch.full_like(train["target_u"][:, 0], LEAF_WEIGHT),
                             torch.ones_like(train["target_u"][:, 0]))
    row_weight = row_weight / row_weight.mean()
    target_train = train["target_u"].float()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def selection_qualifies(metrics: ResidualMetrics) -> bool:
        return (
            metrics.leaf_focal_mse < baseline_selection.leaf_focal_mse
            and metrics.all_seat_mse <= baseline_selection.all_seat_mse
            and metrics.sibling_gap_mse <= baseline_selection.sibling_gap_mse
        )

    best: dict[str, Any] = {
        "update": -1,
        "qualifies": False,
        "selection": baseline_selection,
        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    history: list[dict[str, Any]] = []
    stopped_early = False
    updates_done = 0

    for update in range(1, cfg.max_updates + 1):
        if deadline is not None and time.time() > deadline:
            stopped_early = True
            break
        progress = update / max(1, cfg.max_updates)
        lr_now = cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        pred = residual_predict(train["reference_u"], train_features, model)
        row_err = (pred - target_train).square().mean(dim=1)
        u_loss = (row_err * row_weight).mean()

        gap_loss = pred.sum() * 0.0
        pair_count = 0
        if train_pair_count:
            # Exact matched-pair gap error, reusing the control's take_focal indexing.
            dp = (vr.take_focal(pred[train_left], train["root_seat"][train_left], train["actor"][train_left])
                  - vr.take_focal(pred[train_right], train["root_seat"][train_right], train["actor"][train_right]))
            dt = (vr.take_focal(target_train[train_left], train["root_seat"][train_left], train["actor"][train_left])
                  - vr.take_focal(target_train[train_right], train["root_seat"][train_right], train["actor"][train_right]))
            per_pair = (dp - dt).square()
            root_counts = torch.zeros(pair_roots.max().item() + 1, device=device).scatter_add_(
                0, pair_roots, torch.ones_like(per_pair))
            root_sums = torch.zeros_like(root_counts).scatter_add_(0, pair_roots, per_pair)
            gap_loss = COEF_SIBLING_GAP * (root_sums / root_counts.clamp_min(1.0)).mean()
            pair_count = train_pair_count
        loss = u_loss + gap_loss
        loss.backward()
        optimizer.step()
        updates_done = update

        should_select = cfg.selection_every > 0 and update % cfg.selection_every == 0
        if should_select or update == 1:
            with torch.no_grad():
                metrics = evaluate_residual(model, selection_features, selection)
            improves = metrics.leaf_focal_mse < best["selection"].leaf_focal_mse
            qualifies = selection_qualifies(metrics)
            if qualifies and (not best["qualifies"] or improves):
                best = {
                    "update": update,
                    "qualifies": True,
                    "selection": metrics,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "grad_norm": float(torch.cat([p.grad.reshape(-1) for p in model.parameters()
                                                  if p.grad is not None]).norm()) if any(
                        p.grad is not None for p in model.parameters()) else 0.0,
                }
            history.append({
                "update": update,
                "lr": lr_now,
                "loss": float(loss.detach()),
                "u01_weighted_mse": float(u_loss.detach()),
                "sibling_gap_loss": float(gap_loss.detach() if torch.is_tensor(gap_loss) else gap_loss),
                "selection_all_seat_mse": metrics.all_seat_mse,
                "selection_leaf_focal_mse": metrics.leaf_focal_mse,
                "selection_sibling_gap_mse": metrics.sibling_gap_mse,
                "qualifies": qualifies,
                "best_update": best["update"],
            })
    if updates_done == 0 and not stopped_early:
        stopped_early = False

    model.load_state_dict(best["state"])
    selected_train = evaluate_residual(model, train_features, train)
    selected_selection = evaluate_residual(model, selection_features, selection)
    paired_selection = paired_bootstrap_changes(model, selection_features, selection)

    torch.save({"state_dict": model.state_dict(),
                "in_dim": train_features.shape[1],
                "hidden": cfg.hidden,
                "selected_update": best["update"]}, out_dir / "residual_head.pt")

    elapsed = time.time() - start_time
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "prototype": {
            "kind": "fp32-utility-residual",
            "ihbn_export": False,
            "rust_deployment": False,
            "production_strength_claim": False,
            "applies_to_held_control": str(Path(cfg.model)),
        },
        "producer_commit": manifest.producer_commit,
        "frozen_inputs": {
            "play_model_path": str(model_path),
            "play_model_sha256_expected": model_ref.sha256,
            "play_model_sha256_actual": actual_model_sha,
            "frozen_parameters": "bag, l1, l2, policy, value, policy_tactical, belief/pass untouched",
            "frozen_trunk": "stored INT8 trunk + exported scales, QAT on, precomputed once",
            "baseline_reference": "cached reference_u (Rust value_rel)",
        },
        "frozen_reference_parity": parity,
        "source_hashes": _source_hashes(),
        "config": {
            "hidden": cfg.hidden,
            "lr": cfg.lr,
            "lr_min": cfg.lr_min,
            "weight_decay": cfg.weight_decay,
            "max_updates": cfg.max_updates,
            "seed": cfg.seed,
            "device": device.type,
            "threads": cfg.threads,
            "max_wall_minutes": cfg.max_wall_minutes,
            "leaf_weight": LEAF_WEIGHT,
            "coef_sibling_gap": COEF_SIBLING_GAP,
            "epsilon": EPS,
            "in_dim": int(train_features.shape[1]),
            "allow_no_final": cfg.allow_no_final,
        },
        "manifest_identity": manifest.identity,
        "splits_loaded": list(loader.loaded),
        "split_rows": {"train": train_data.rows, "selection": selection_data.rows},
        "split_families": {name: len(manifest.splits[name].families) for name in manifest.splits},
        "initial": {
            "residual_max_drift_vs_baseline": init_drift,
            "hidden_weights_max_abs": ridge,
            "baseline_train": baseline_train.as_dict(),
            "baseline_selection": baseline_selection.as_dict(),
        },
        "selected": {
            "flag": bool(best["qualifies"]),
            "update": int(best["update"]),
            "selection": selected_selection.as_dict(),
            "train": selected_train.as_dict(),
        },
        "paired_selection_changes": paired_selection,
        "selection_history": history,
        "iterations": {
            "updates_completed": updates_done,
            "max_updates": cfg.max_updates,
            "stopped_early": stopped_early,
            "sibling_pairs_total_train": train_pair_count,
        },
        "selection_rule": {
            "primary": "selection leaf root-focal MSE must strictly improve over baseline",
            "guards": ["overall all-seat MSE <= baseline", "root-averaged sibling-gap MSE <= baseline"],
            "fallback": "baseline weights retained when no update qualifies",
        },
        "load_history": {
            "splits_loaded_in_order": list(loader.loaded),
            "train_selection_only": set(loader.loaded) <= {"train", "selection"},
        },
        "final_result": None,
        "final_status": "not loaded: final data access forbidden for this pilot",
        "elapsed_seconds": elapsed,
        "notes": [
            "FP32 prototype over frozen public features; not an IHBN/Rust export.",
            "Prediction is softmax(log(clamp(baseU, eps)) + residual); the baseline ",
            "eps floor and normalisation are preserved, so arbitrarily low actor ",
            "utility is representable and the probability simplex is kept.",
            "Initial residual is exactly zero, so step 0 reproduces the baseline.",
            "All rows are play-origin teacher play; this is not production calibration.",
            "The selection split has been inspected repeatedly; bootstrap intervals ",
            "are exploratory and do not constitute fresh final evidence.",
            "No Elo, match-strength or pass-origin gate is claimed by this summary.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    if commit_fn is not None:
        commit_fn(summary)
    return summary


def _json_safe(value: Any) -> Any:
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
    parser = argparse.ArgumentParser(description="IronHeart offline flexible value residual pilot")
    parser.add_argument("--manifest", default="ml/data/v9_leaf_pilot/packed/manifest.json")
    parser.add_argument("--model", default="models/play.ihbn")
    parser.add_argument("--out-dir", default="ml/checkpoints/v9_utility_residual_s42")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-wall-minutes", type=float, default=5.0)
    parser.add_argument("--selection-every", type=int, default=1)
    parser.add_argument("--no-parity", action="store_true")
    parser.add_argument("--require-final", action="store_true",
                        help="do not use this; final data access is forbidden for the pilot")
    args = parser.parse_args(argv)
    if args.require_final:
        raise SystemExit("final data access is forbidden for this pilot")
    cfg = ResidualConfig(
        manifest=args.manifest, model=args.model, out_dir=args.out_dir, hidden=args.hidden,
        lr=args.lr, lr_min=args.lr_min, weight_decay=args.weight_decay,
        max_updates=args.max_updates, seed=args.seed, device=args.device,
        max_wall_minutes=args.max_wall_minutes, require_parity=not args.no_parity,
        threads=args.threads, selection_every=args.selection_every,
    )
    summary = train_utility_residual(cfg)
    print(json.dumps({
        "selected_flag": summary["selected"]["flag"],
        "selected_update": summary["selected"]["update"],
        "initial_residual_max_drift_vs_baseline": summary["initial"]["residual_max_drift_vs_baseline"],
        "final_status": summary["final_status"],
        "splits_loaded": summary["splits_loaded"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
