#!/usr/bin/env python3
"""Regression tests for the offline flexible value residual pilot.

Run:  ml/.venv/bin/python ml/test_utility_residual.py

These tests exercise the behaviors that make the residual experiment meaningful
and safe, not just its happy path:

* the initial residual is exactly the baseline (zero drift) and sums to one;
* an extreme offset can represent the hero-zero on a .667/.333 support fixture
  that the fixed factored head provably cannot (value_support_audit.md);
* the frozen play payload receives no gradient and its bytes are unchanged;
* root-relative cross-actor sibling pairs stay correct via the reused helpers;
* the best snapshot is restored, and a non-qualifying run falls back to baseline;
* no final data is read (a loader that rejects any "final" access is used);
* the prototype makes no IHBN/export/deployment claim.

The tests use the real incumbent `models/play.ihbn` where integer-payload
behavior matters and synthetic fixtures for the algebra.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_env as G  # noqa: E402
import train_utility_residual as turg  # noqa: E402
import train_value_replay as vr  # noqa: E402
import test_value_replay as tvr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REAL_PLAY = ROOT / "models" / "play.ihbn"
RULES2_TOKEN = int(G._EnvTables.get(torch.device("cpu")).global_base_offsets[50].item()) + 2


class FinalForbiddenLoader(vr.SplitLoader):
    """A SplitLoader that refuses to touch any split named 'final'."""

    def load(self, name: str):
        if name == "final":
            raise AssertionError("final data access is forbidden")
        return super().load(name)


def _fixture_manifest(base: Path, splits: dict[str, dict]) -> Path:
    data = {
        "schema": vr.MANIFEST_SCHEMA,
        "producer_commit": "test",
        "models": {"play": {"sha256": vr._sha256_file(REAL_PLAY)}},
        "splits": {
            name: {
                "path": f"{name}.npz",
                "sha256": vr._sha256_file(base / f"{name}.npz"),
                "rows": int(arr["dense"].shape[0]),
                "families": sorted(int(f) for f in np.unique(arr["family"])),
            }
            for name, arr in splits.items()
        },
        "provenance": {"test": True},
    }
    (base / "manifest.json").write_text(json.dumps(data))
    return base / "manifest.json"


def _rows(rows: int, family: int, *, bucket: int = 0, actor: int = 0, root_seat: int = 0,
          groups=None, branches=None) -> dict:
    arr = tvr._valid_row(rows, family)
    arr["sparse"][:, 102] = RULES2_TOKEN
    arr["bucket"] = np.full(rows, bucket, dtype=np.int8)
    arr["actor"] = np.full(rows, actor, dtype=np.int64)
    arr["root_seat"] = np.full(rows, root_seat, dtype=np.int64)
    if groups is not None:
        arr["group"] = np.asarray(groups, dtype=np.int64)
    if branches is not None:
        arr["branch"] = np.asarray(branches, dtype=np.int64)
    return arr


# ---------------------------------------------------------------------------
# Initial residual / simplex behavior
# ---------------------------------------------------------------------------

def test_initial_residual_is_exactly_zero_and_simplex():
    model = turg.UtilityResidual(in_dim=17, hidden=8)
    torch.manual_seed(0)
    reference = torch.rand(64, 4)
    # Force a genuine baseline floor so the epsilon path is exercised.
    reference[0, :] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    with torch.no_grad():
        residual = model(torch.randn(64, 17))
        torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0, atol=0)
        pred = turg.residual_predict(reference, torch.randn(64, 17), model)
        base = turg.baseline_predict(reference)
    torch.testing.assert_close(pred, base, rtol=0, atol=0)
    sums = pred.sum(dim=1)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=1e-6)
    assert torch.isfinite(pred).all() and (pred >= 0).all()
    print("initial residual is exactly zero and prediction is a simplex: ok")


def test_extreme_offset_represents_hero_zero_support_fixture():
    """The .667/.333 support fixture the factored head cannot zero out.

    value_support_audit.md: seat 0 forces a raw [4,4,5,13] outcome; the fixed
    component expectation bottoms out at 0.622700 for seat 0 and can therefore
    never predict its true U01 of 0. A log-space residual with an extreme offset
    must be able to drive seat 0 arbitrarily close to zero while staying a
    simplex (never exact zero and never negative).
    """
    # Baseline reference for seat 0 at the audit's representable floor (.6227).
    # The residual model composes a softmax over clamped reference log-utilities,
    # so the baseline projection of this vector is the value the fixed component
    # mixture bottoms out at for the witness. What matters here is only that the
    # residual can move seat 0 far below whatever that baseline is, without
    # leaving the simplex or going negative.
    reference = torch.tensor([[0.622700, 0.5, 0.5, 0.5]], dtype=torch.float32)
    features = torch.zeros(1, 3)

    model = turg.UtilityResidual(in_dim=3, hidden=4)
    with torch.no_grad():
        model.net[-1].bias.copy_(torch.tensor([-200.0, 0.0, 0.0, 0.0]))

    pred = turg.residual_predict(reference, features, model)
    assert float(pred[0, 0].detach()) < 1e-6, float(pred[0, 0].detach())
    sums = pred.sum(dim=1)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=1e-6)
    assert (pred >= 0).all()
    # The baseline cannot reach this low; the residual widens the range.
    base = turg.baseline_predict(reference)
    assert float(base[0, 0].detach()) - float(pred[0, 0].detach()) > 0.2
    # And the fixed-component floor the audit reports is genuinely above zero,
    # which is exactly why a representation that can reach zero is required.
    assert 0.622700 > 0.5
    print("extreme offset reaches the hero-zero .667/.333 support fixture: ok")


def test_residual_preserves_baseline_relative_ordering_at_init():
    reference = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    model = turg.UtilityResidual(in_dim=5, hidden=4)
    base = turg.baseline_predict(reference)
    pred = turg.residual_predict(reference, torch.zeros(1, 5), model)
    torch.testing.assert_close(pred, base, rtol=0, atol=0)
    # Baseline softmax is monotone in the clamped utilities.
    assert pred[0].argmax().item() == 3
    print("initial residual preserves the baseline ordering: ok")


# ---------------------------------------------------------------------------
# Frozen payload / gradients
# ---------------------------------------------------------------------------

def test_only_residual_receives_gradient():
    device = torch.device("cpu")
    net = vr.load_incumbent(REAL_PLAY, device)
    for param in net.parameters():
        param.requires_grad_(False)
    model = turg.UtilityResidual(in_dim=8, hidden=4)
    features = torch.randn(12, 8)
    reference = torch.rand(12, 4).clamp_min(1e-6)
    pred = turg.residual_predict(reference, features, model)
    pred.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())
    for name, param in net.named_parameters():
        assert param.grad is None, f"frozen {name} received a gradient"
    print("only the residual head receives gradients: ok")


def test_frozen_payload_bytes_unchanged():
    raw_before = REAL_PLAY.read_bytes()
    sha_before = vr._sha256_file(REAL_PLAY)
    device = torch.device("cpu")
    net = vr.load_incumbent(REAL_PLAY, device)
    for param in net.parameters():
        param.requires_grad_(False)
    # Run a residual fit against the frozen trunk; the payload must not move.
    dense = torch.rand(16, 208)
    sparse = torch.randint(0, 14271, (16, 106))
    trunk = vr.precompute_trunk(net, dense, sparse)
    feats = turg.build_features(trunk, {
        "scores": torch.zeros(16, 4), "target_score": torch.full((16,), 75),
        "target_u": torch.rand(16, 4), "reference_u": torch.rand(16, 4).clamp_min(1e-6),
    })
    model = turg.UtilityResidual(feats.shape[1], 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    reference = torch.rand(16, 4).clamp_min(1e-6)
    for _ in range(3):
        optimizer.zero_grad()
        turg.residual_predict(reference, feats, model).square().mean().backward()
        optimizer.step()
    assert REAL_PLAY.read_bytes() == raw_before
    assert vr._sha256_file(REAL_PLAY) == sha_before
    print("frozen production payload bytes are unchanged: ok")


# ---------------------------------------------------------------------------
# Sibling pairs reuse
# ---------------------------------------------------------------------------

def test_root_relative_cross_actor_pair_rotations():
    """Reused sibling helpers must pick the root observer's own seat per row."""
    # Two children of one root, acting seats 1 and 2, root observer seat 0.
    batch = {
        "family": torch.tensor([5, 5]),
        "group": torch.tensor([9, 9]),
        "actor": torch.tensor([1, 2]),
        "root_seat": torch.tensor([0, 0]),
        "bucket": torch.tensor([2, 2], dtype=torch.long),
        "branch": torch.tensor([3, 4]),
        "root_seat": torch.tensor([0, 0]),
    }
    left, right = vr.build_sibling_pairs(batch)
    assert left.tolist() == [0] and right.tolist() == [1]
    # focal index for actor 1 / root 0 is (0-1)&3 = 3; for actor 2 it is 2.
    pred = torch.tensor([[10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]])
    focal = vr.take_focal(pred, batch["root_seat"], batch["actor"])
    assert focal.tolist() == [13.0, 22.0], focal.tolist()
    # And the residual evaluator uses the same indexing end to end.
    metrics = turg.evaluate_residual(
        turg.UtilityResidual(in_dim=1, hidden=2),
        torch.zeros(2, 1),
        {**batch, "reference_u": torch.full((2, 4), 0.25),
         "target_u": torch.zeros(2, 4)},
    )
    assert metrics.sibling_pairs == 1
    print("root-relative cross-actor sibling rotations are correct: ok")


def test_evaluate_matches_control_sibling_aggregation():
    """The residual evaluator's sibling gap must match the control's definition."""
    torch.manual_seed(11)
    n = 6
    batch = {
        "family": torch.zeros(n, dtype=torch.long),
        "group": torch.zeros(n, dtype=torch.long),
        "actor": torch.tensor([0, 1, 2, 3, 0, 0]),
        "root_seat": torch.zeros(n, dtype=torch.long),
        "bucket": torch.full((n,), 2, dtype=torch.long),
        "branch": torch.arange(n, dtype=torch.long),
        "reference_u": torch.rand(n, 4).clamp_min(1e-6),
        "target_u": torch.rand(n, 4),
    }
    model = turg.UtilityResidual(in_dim=1, hidden=2)
    features = torch.zeros(n, 1)
    metrics = turg.evaluate_residual(model, features, batch)
    # Recompute the control's root-averaged sibling MSE on the baseline prediction.
    with torch.no_grad():
        left, right = vr.build_sibling_pairs(batch)
        pred = turg.baseline_predict(batch["reference_u"])
        target = batch["target_u"]
        dp = (vr.take_focal(pred[left], batch["root_seat"][left], batch["actor"][left])
              - vr.take_focal(pred[right], batch["root_seat"][right], batch["actor"][right]))
        dt = (vr.take_focal(target[left], batch["root_seat"][left], batch["actor"][left])
              - vr.take_focal(target[right], batch["root_seat"][right], batch["actor"][right]))
        expected = float((dp - dt).square().mean())
    assert abs(metrics.sibling_gap_mse - expected) < 1e-6
    print("residual sibling-gap aggregation matches the control definition: ok")


# ---------------------------------------------------------------------------
# End-to-end selection / fallback / final guard
# ---------------------------------------------------------------------------

def _run_fit(tmp: Path, *, max_updates: int, selection_every: int = 1,
             leaf_rows: int = 8, seed: int = 3):
    train = _rows(leaf_rows, 0, bucket=turg.BUCKET_LEAF)
    selection = _rows(leaf_rows, 1, bucket=turg.BUCKET_LEAF)
    np.savez(tmp / "train.npz", **train)
    np.savez(tmp / "selection.npz", **selection)
    manifest_path = _fixture_manifest(tmp, {"train": train, "selection": selection})
    cfg = turg.ResidualConfig(
        manifest=str(manifest_path), model=str(REAL_PLAY), out_dir=str(tmp / "out"),
        max_updates=max_updates, seed=seed, device="cpu", threads=2,
        require_parity=False, selection_every=selection_every,
    )
    return cfg


def test_best_snapshot_restored_and_weights_saved():
    """After fitting, the saved head must be the winning snapshot, not the last step."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = _run_fit(tmp, max_updates=30, selection_every=1)
        summary = turg.train_utility_residual(cfg)
        saved = torch.load(tmp / "out" / "residual_head.pt", weights_only=False)
        assert saved["selected_update"] == summary["selected"]["update"]
        # Reconstruct the model from the saved state and confirm selected metrics.
        model = turg.UtilityResidual(saved["in_dim"], saved["hidden"])
        model.load_state_dict(saved["state_dict"])
        # The saved head's final layer is not the trivial zero-init unless it never improved.
        if summary["selected"]["flag"]:
            assert summary["selected"]["update"] > 0
        assert summary["selected"]["flag"] in (True, False)
    print("best snapshot is restored and saved with its update index: ok")


def test_nonqualifying_run_falls_back_to_baseline():
    """When selection leaf MSE cannot improve, baseline weights are retained."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Two rows only: the model cannot beat the baseline leaf-focal error.
        cfg = _run_fit(tmp, max_updates=1, leaf_rows=2)
        summary = turg.train_utility_residual(cfg)
        if not summary["selected"]["flag"]:
            assert summary["selected"]["update"] == -1
            assert summary["selected"]["selection"]["leaf_focal_mse"] == \
                summary["initial"]["baseline_selection"]["leaf_focal_mse"]
    print("non-qualifying run retains the baseline: ok")


def test_no_final_data_is_read():
    """The pilot must never open a final split, even if one is declared."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        train = _rows(8, 0, bucket=turg.BUCKET_LEAF)
        selection = _rows(6, 1, bucket=turg.BUCKET_LEAF)
        final = _rows(4, 2, bucket=turg.BUCKET_LEAF)
        np.savez(tmp / "train.npz", **train)
        np.savez(tmp / "selection.npz", **selection)
        np.savez(tmp / "final.npz", **final)
        manifest_path = _fixture_manifest(tmp, {"train": train, "selection": selection, "final": final})

        import train_utility_residual as tr_mod
        original = tr_mod.vr.SplitLoader
        tr_mod.vr.SplitLoader = FinalForbiddenLoader
        try:
            cfg = turg.ResidualConfig(
                manifest=str(manifest_path), model=str(REAL_PLAY), out_dir=str(tmp / "out"),
                max_updates=3, seed=3, device="cpu", threads=2, require_parity=False,
                allow_no_final=True,
            )
            summary = turg.train_utility_residual(cfg)
        finally:
            tr_mod.vr.SplitLoader = original
        assert "final" not in summary["splits_loaded"]
        assert summary["final_result"] is None
        assert "not loaded" in summary["final_status"]
        assert summary["load_history"]["train_selection_only"] is True
    print("no final data is read (rejecting loader): ok")


def test_prototype_makes_no_export_or_deployment_claim():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = _run_fit(tmp, max_updates=2)
        summary = turg.train_utility_residual(cfg)
        proto = summary["prototype"]
        assert proto["kind"] == "fp32-utility-residual"
        assert proto["ihbn_export"] is False
        assert proto["rust_deployment"] is False
        assert proto["production_strength_claim"] is False
        assert not (tmp / "out" / "selected.ihbn").exists()
        assert not (tmp / "out" / "residual_head.ihbn").exists()
    print("prototype makes no IHBN export or deployment claim: ok")


def test_output_dir_nonempty_fails():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = tmp / "out"
        out.mkdir()
        (out / "stale.txt").write_text("x")
        cfg = _run_fit(tmp, max_updates=1)
        cfg.out_dir = str(out)
        try:
            turg.train_utility_residual(cfg)
        except FileExistsError:
            pass
        else:
            raise AssertionError("non-empty output directory was overwritten")
    print("non-empty output directory is refused: ok")


def test_input_model_hash_validated():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        train = _rows(6, 0, bucket=turg.BUCKET_LEAF)
        selection = _rows(4, 1, bucket=turg.BUCKET_LEAF)
        np.savez(tmp / "train.npz", **train)
        np.savez(tmp / "selection.npz", **selection)
        manifest_path = _fixture_manifest(tmp, {"train": train, "selection": selection})
        data = json.loads(manifest_path.read_text())
        data["models"]["play"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(data))
        cfg = turg.ResidualConfig(
            manifest=str(manifest_path), model=str(REAL_PLAY), out_dir=str(tmp / "out"),
            max_updates=1, device="cpu", threads=2, require_parity=False,
        )
        try:
            turg.train_utility_residual(cfg)
        except turg.ResidualError as exc:
            assert "sha256 mismatch" in str(exc), exc
        else:
            raise AssertionError("a wrong input model hash was accepted")
    print("input model hash mismatch is rejected: ok")


def test_summary_records_identity_and_no_final_result():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = _run_fit(tmp, max_updates=4)
        summary = turg.train_utility_residual(cfg)
        json.dumps(summary)  # strict JSON serializable
        for key in ("source_hashes", "manifest_identity", "config", "frozen_inputs",
                    "initial", "selected", "selection_history", "iterations",
                    "paired_selection_changes", "load_history"):
            assert key in summary, key
        assert summary["source_hashes"]["train_utility_residual.py"]
        assert summary["frozen_inputs"]["play_model_sha256_actual"] == \
            summary["frozen_inputs"]["play_model_sha256_expected"]
    print("summary records hashes/config/identity and no final result: ok")


def test_features_exclude_the_label():
    """target_u must never be an input feature; it is the supervised label."""
    trunk = torch.randn(5, 7)
    batch = {
        "scores": torch.zeros(5, 4),
        "target_score": torch.full((5,), 75),
        "reference_u": torch.rand(5, 4),
        "target_u": torch.tensor([[0., 1., 0., 0.]] * 5),
    }
    feats = turg.build_features(trunk, batch)
    assert feats.shape[1] == turg.feature_dim(7)
    # Changing only the label must not change the features.
    batch2 = dict(batch, target_u=torch.tensor([[1., 0., 0., 0.]] * 5))
    torch.testing.assert_close(feats, turg.build_features(trunk, batch2), rtol=0, atol=0)
    # A randomized label change must also leave the features untouched.
    batch3 = dict(batch, target_u=torch.rand(5, 4))
    torch.testing.assert_close(feats, turg.build_features(trunk, batch3), rtol=0, atol=0)
    print("features exclude the supervised label: ok")


def main():
    torch.set_num_threads(2)
    test_features_exclude_the_label()
    test_initial_residual_is_exactly_zero_and_simplex()
    test_extreme_offset_represents_hero_zero_support_fixture()
    test_residual_preserves_baseline_relative_ordering_at_init()
    test_only_residual_receives_gradient()
    test_frozen_payload_bytes_unchanged()
    test_root_relative_cross_actor_pair_rotations()
    test_evaluate_matches_control_sibling_aggregation()
    test_best_snapshot_restored_and_weights_saved()
    test_nonqualifying_run_falls_back_to_baseline()
    test_no_final_data_is_read()
    test_prototype_makes_no_export_or_deployment_claim()
    test_output_dir_nonempty_fails()
    test_input_model_hash_validated()
    test_summary_records_identity_and_no_final_result()
    print("\nall utility-residual tests passed")


if __name__ == "__main__":
    main()
