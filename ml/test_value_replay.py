#!/usr/bin/env python3
"""Meaningful regression tests for the offline value-head-only trainer.

Run:  ml/.venv/bin/python ml/test_value_replay.py

These tests use the real incumbent `models/play.ihbn` where the behavior under
test depends on the real trunk, real integer payload layout and real rules
token. Synthetic fixtures cover the mask/utility algebra exactly.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ihbn as ihbn_mod
import train_value_replay as vr
from gpu_models import ValueLossGPU
from gpu_utility import GPUUtilityTable

ROOT = Path(__file__).resolve().parent.parent
REAL_PLAY = ROOT / "models" / "play.ihbn"


# ---------------------------------------------------------------------------
# Exact Python mirror of Rust `UtilityExpectationCache` (test-only)
# ---------------------------------------------------------------------------

def _enumerate_heart_tuples(max_sum: int) -> list[tuple[int, int, int, int]]:
    out = []
    for total in range(max_sum + 1):
        for b0 in range(total + 1):
            for b1 in range(total - b0 + 1):
                for b2 in range(total - b0 - b1 + 1):
                    out.append((b0, b1, b2, total - b0 - b1 - b2))
    return out


def _rotate_component_index(k_rel: int, my_seat: int) -> int:
    if k_rel == 0:
        return 0
    if 1 <= k_rel <= 4:
        return 1 + ((my_seat + (k_rel - 1)) & 3)
    return 5 + ((my_seat + (k_rel - 5)) & 3)


class RustExpectationCache:
    """Mirror of `src/bots/nnue.rs::UtilityExpectationCache` for shared-first rules."""

    def __init__(self, scores_abs, target, util_table: GPUUtilityTable):
        self.util = util_table
        self.scores_abs = [int(s) for s in scores_abs]
        self.target = int(target)
        self.tuples = _enumerate_heart_tuples(13)
        self.index_of = {b: i for i, b in enumerate(self.tuples)}
        n = len(self.tuples)
        heart_p = np.array(self._heart_distributions(), dtype=np.float64)
        m = np.zeros((n, 4, 9), dtype=np.float64)
        g = np.zeros((n, 4, 9, 4), dtype=np.float64)
        term_u = {}
        for i, b in enumerate(self.tuples):
            if sum(b) == 13:
                for q in range(4):
                    raw = list(b)
                    raw[q] += 13
                    term_u[(i, q)] = self._utility(raw)
        for i in reversed(range(n)):
            b = self.tuples[i]
            total = sum(b)
            for q in range(4):
                for k in range(9):
                    if total == 13:
                        raw = list(b)
                        raw[q] += 13
                        moon = any(raw[s] == 26 and all(raw[j] == 0 for j in range(4) if j != s)
                                   for s in range(4))
                        if moon:
                            continue
                        m[i, q, k] = 1.0
                        g[i, q, k] = term_u[(i, q)]
                    else:
                        mm = 0.0
                        gg = np.zeros(4)
                        for s in range(4):
                            nb = list(b)
                            nb[s] += 1
                            si = self.index_of[tuple(nb)]
                            mm += heart_p[k, s] * m[si, q, k]
                            gg += heart_p[k, s] * g[si, q, k]
                        m[i, q, k] = mm
                        g[i, q, k] = gg
        self.m, self.g = m, g
        self.moon_u01 = np.zeros((4, 4))
        for s in range(4):
            raw = [0, 0, 0, 0]
            raw[s] = 26
            self.moon_u01[s] = self._utility(raw)

    @staticmethod
    def _heart_distributions():
        p = [[0.25] * 4]
        p += [[0.70 if j == s else 0.10 for j in range(4)] for s in range(4)]
        p += [[0.04 if j == s else 0.32 for j in range(4)] for s in range(4)]
        return p

    def _utility(self, raw_abs):
        scores = torch.tensor([self.scores_abs], dtype=torch.int32)
        points = torch.tensor([raw_abs], dtype=torch.int32)
        u = self.util.hand_outcome_utility(scores, points, self.target, 3)
        return u[0].double().numpy()

    def component_relative(self, b_rel, q_rel, k_rel, my_seat):
        b_abs = [0] * 4
        for r in range(4):
            b_abs[(my_seat + r) & 3] = b_rel[r]
        q_abs = (my_seat + q_rel) & 3
        k_abs = _rotate_component_index(k_rel, my_seat)
        i = self.index_of[tuple(b_abs)]
        gg = self.g[i, q_abs, k_abs]
        g_rel = np.array([gg[(my_seat + r) & 3] for r in range(4)])
        return float(self.m[i, q_abs, k_abs]), g_rel

    def moon_utilities_relative(self, my_seat):
        out = np.zeros((4, 4))
        for r in range(4):
            abs_u = self.moon_u01[(my_seat + r) & 3]
            for j in range(4):
                out[r, j] = abs_u[(my_seat + j) & 3]
        return out


def compose_value_reference(class_logits, component_logits, ctx, cache, my_seat):
    """Straightforward float64 port of `compose_value` for parity checking."""
    class_logits = np.asarray(class_logits, dtype=np.float64)
    component_logits = np.asarray(component_logits, dtype=np.float64).reshape(144)
    class_allowed = ctx["class_mask"]
    comp_allowed = ctx["component_mask"]
    cls = _softmax_masked(class_logits, class_allowed)
    alpha = _softmax_masked(component_logits, comp_allowed)
    v = np.zeros(4)
    if cls[0] > 0.0:
        for w in range(4):
            if not ctx["ctx_cw"][w]:
                continue
            b = list(ctx["ctx_h"])
            b[w] += int(ctx["ctx_th"])
            for q in ctx["allowed_q"][w]:
                for k in range(9):
                    a = alpha[(w * 4 + q) * 9 + k]
                    if a == 0.0:
                        continue
                    mm, gg = cache.component_relative(b, q, k, my_seat)
                    if mm > 0.0:
                        v += cls[0] * a * (gg / mm)
    moons = cache.moon_utilities_relative(my_seat)
    for s in range(4):
        if cls[1 + s] > 0.0:
            v += cls[1 + s] * moons[s]
    return v


def _softmax_masked(logits, allowed):
    allowed = np.asarray(allowed, dtype=bool)
    out = np.zeros_like(logits, dtype=np.float64)
    if not allowed.any():
        return out
    m = logits[allowed].max()
    e = np.exp(logits[allowed] - m)
    out[allowed] = e / e.sum()
    return out


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def real_observation_row(net, seat_index: int = 0):
    """Build one real dense/sparse observation from the deterministic GPU deal."""
    import gpu_env as G
    cards, directions, scores = G.deal_hands_gpu(2, torch.device("cpu"), rules_id=3, target_score=75)
    state = G.apply_passes_gpu(cards, directions, None, scores, rules_id=3, target_score=75)
    legal = G.legal_mask_gpu(state)
    dense, sparse, _tac, _ = G.encode_play_obs_gpu(state, legal_mask=legal)
    sparse = G.sparse_for_rules_id(sparse, net.ihbn_rules_id, 3)
    return dense[seat_index:seat_index + 1], sparse[seat_index:seat_index + 1], state


def build_ctx_from_state(state, seat: int = 0):
    """Rust `outcome_context_from_obs` equivalent for one row (relative seats)."""
    import gpu_env as G
    view = state.batch_view(slice(seat, seat + 1))
    octx = G.outcome_context_gpu(view)
    h = octx["h"][0].long().numpy()
    th = int(octx["table_hearts"][0].item())
    cw = octx["candidate_w"][0].numpy().astype(bool)
    qc = int(octx["queen_completed"][0].item())
    qb = bool(octx["queen_bundled"][0].item())
    return {"ctx_h": h, "ctx_th": th, "ctx_cw": cw, "ctx_qc": qc, "ctx_qb": qb}


def support_masks(ctx):
    """Rust `outcome_distribution` support at zero logits, given ctx."""
    p = np.array(RustExpectationCache._heart_distributions(), dtype=np.float64)
    h = ctx["ctx_h"]
    th = ctx["ctx_th"]
    qc = ctx["ctx_qc"]
    qb = ctx["ctx_qb"]
    r = int(13 - (h.sum() + th))

    class_mask = np.zeros(5, dtype=bool)
    comp_mask = np.zeros(144, dtype=bool)
    allowed_q = {}
    for w in range(4):
        if not ctx["ctx_cw"][w]:
            continue
        b = list(h)
        b[w] += th
        q_allowed = []
        for q in range(4):
            if qc >= 0 and q != qc:
                continue
            if qb and q != 0:
                continue
            q_allowed.append(q)
        allowed_q[w] = q_allowed
        for q in q_allowed:
            for k in range(9):
                # nonmoon_prob = 1 - P(all r residual hearts land on q)
                mm = 1.0 - (p[k][q] ** max(r, 0)) if r > 0 else (
                    1.0 - (1.0 if all(b[j] == 0 for j in range(4) if j != q) else 0.0)
                )
                if mm > 0.0:
                    comp_mask[(w * 4 + q) * 9 + k] = True
    class_mask[0] = comp_mask.any()
    for s in range(4):
        # moon eligible if some candidate w has all hearts concentrated on w
        elig = False
        for w in range(4):
            if not ctx["ctx_cw"][w]:
                continue
            b = list(h)
            b[w] += th
            const = (s in allowed_q.get(w, [])) or True
            if (s in allowed_q.get(w, [])) and all(b[j] == 0 for j in range(4) if j != w):
                elig = True
        class_mask[1 + s] = elig
    return class_mask, comp_mask, allowed_q


def build_fixture_row(net, util_table, seat: int = 0):
    """One fully populated dataset row computed the Rust way."""
    dense, sparse, state = real_observation_row(net, seat)
    with torch.no_grad():
        value_logits = net.value_gpu(dense, sparse)[0].float().numpy()
    ctx = build_ctx_from_state(state, seat)
    class_mask, comp_mask, allowed_q = support_masks(ctx)
    scores_abs = [int(x) for x in state.match_scores[0].tolist()]
    cache = RustExpectationCache(scores_abs, 75, util_table)
    ctx_full = dict(ctx, class_mask=class_mask, component_mask=comp_mask, allowed_q=allowed_q)
    component_u = np.zeros((144, 4), dtype=np.float32)
    for w in range(4):
        if not ctx["ctx_cw"][w]:
            continue
        b = list(ctx["ctx_h"])
        b[w] += ctx["ctx_th"]
        for q in allowed_q[w]:
            for k in range(9):
                i = (w * 4 + q) * 9 + k
                if comp_mask[i]:
                    mm, gg = cache.component_relative(b, q, k, seat)
                    if mm > 0.0:
                        component_u[i] = (gg / mm).astype(np.float32)
    moon_u = cache.moon_utilities_relative(seat).astype(np.float32)
    reference = compose_value_reference(value_logits[:5], value_logits[5:], ctx_full, cache, seat)
    return {
        "dense": dense, "sparse": sparse, "value_logits": value_logits,
        "ctx": ctx, "class_mask": class_mask, "component_mask": comp_mask,
        "component_u": component_u, "moon_u": moon_u, "reference": reference,
    }


def tiny_net(h2: int = 8):
    """A real PlayNetGPU shape, not the incumbent, for fast unit fixtures."""
    net = vr.PlayNetGPU(arch="v2", bag_d=8, h1=8, h2=h2, with_aux=False)
    net.qat = True
    net.eval()
    return net


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_predict_u_exact_on_masks():
    """Utility is an exact differentiable dot given support and expectations."""
    net = tiny_net()
    n = 6
    # Design logits so the intended component/moon dominates exactly.
    class_logits = torch.full((n, 5), -20.0)
    comp_logits = torch.full((n, 144), -20.0)
    class_logits[:, 0] = 0.0            # normal
    comp_logits[:, 10] = 0.0            # a normal component wins
    class_logits[3, 0] = -20.0
    class_logits[3, 2] = 0.0            # row 3: moon shooter rel seat 1
    comp_logits[3, 10] = -20.0
    logits = torch.cat([class_logits, comp_logits], dim=1)

    class_mask = torch.zeros((n, 5), dtype=torch.bool)
    class_mask[:, 0] = True
    class_mask[3, 0] = False
    class_mask[3, 2] = True
    component_mask = torch.zeros((n, 144), dtype=torch.bool)
    component_mask[:, 10] = True

    component_u = torch.randn((n, 144, 4))
    moon_u = torch.randn((n, 4, 4))
    pred = vr.predict_u(logits, class_mask, component_mask, component_u, moon_u)
    assert pred.shape == (n, 4)

    torch.testing.assert_close(pred[:3], component_u[:3, 10], rtol=0, atol=1e-6)
    torch.testing.assert_close(pred[3], moon_u[3, 1], rtol=0, atol=1e-6)

    # No normal support: the normal mass is exactly zero, not NaN or uniform.
    assert torch.isfinite(pred).all()
    # A completely unsupported row produces zeros safely.
    empty_class = torch.zeros((1, 5), dtype=torch.bool)
    empty_comp = torch.zeros((1, 144), dtype=torch.bool)
    zero = vr.predict_u(logits[:1], empty_class, empty_comp, component_u[:1], moon_u[:1])
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
    print("predict_u exact masks/utility: ok")


def test_masked_softmax_matches_rust_all_masked():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.zeros((1, 3), dtype=torch.bool)
    out = vr.masked_softmax(logits, mask)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    mask[0, 1] = True
    out = vr.masked_softmax(logits, mask)
    torch.testing.assert_close(out, torch.tensor([[0.0, 1.0, 0.0]]), rtol=0, atol=1e-6)
    print("masked_softmax all-masked -> zeros: ok")


def test_predict_u_batched_matches_per_row():
    """Batched integration must equal a per-row loop for N>1 (no [N,N,4] broadcast bug)."""
    torch.manual_seed(3)
    n = 7
    logits = torch.randn(n, 149)
    class_mask = torch.zeros(n, 5, dtype=torch.bool)
    component_mask = torch.zeros(n, 144, dtype=torch.bool)
    for i in range(n):
        class_mask[i, i % 5] = True
        if i % 5 == 0:
            class_mask[i, 0] = True
        component_mask[i, i * 3 % 144] = True
        component_mask[i, (i * 3 + 7) % 144] = True
    component_u = torch.randn(n, 144, 4)
    moon_u = torch.randn(n, 4, 4)
    batched = vr.predict_u(logits, class_mask, component_mask, component_u, moon_u)
    assert batched.shape == (n, 4), batched.shape
    rows = [
        vr.predict_u(logits[i:i + 1], class_mask[i:i + 1], component_mask[i:i + 1],
                     component_u[i:i + 1], moon_u[i:i + 1])[0]
        for i in range(n)
    ]
    per_row = torch.stack(rows)
    torch.testing.assert_close(batched, per_row, rtol=0, atol=1e-6)
    print("batched predict_u equals per-row integration for N>1: ok")


def test_reference_parity_real_incumbent():
    """Batched integration must equal the naive Rust-convention composition."""
    if not REAL_PLAY.exists():
        print("real incumbent missing; skipping parity test")
        return
    device = torch.device("cpu")
    net = vr.load_incumbent(REAL_PLAY, device)
    util_table = GPUUtilityTable().to(device)
    fixture = build_fixture_row(net, util_table)
    logits = torch.from_numpy(fixture["value_logits"]).float().unsqueeze(0)
    pred = vr.predict_u(
        logits,
        torch.from_numpy(fixture["class_mask"]).bool().unsqueeze(0),
        torch.from_numpy(fixture["component_mask"]).bool().unsqueeze(0),
        torch.from_numpy(fixture["component_u"]).unsqueeze(0),
        torch.from_numpy(fixture["moon_u"]).unsqueeze(0),
    )[0].numpy()
    max_abs = float(np.abs(pred - fixture["reference"]).max())
    assert max_abs <= 2e-5, f"parity max abs {max_abs:.3e}"
    assert np.isfinite(pred).all()
    print(f"reference parity on real incumbent: max abs {max_abs:.3e} (<= 2e-5)")


def test_only_value_receives_gradient():
    """A training step must leave every non-value parameter without gradients."""
    device = torch.device("cpu")
    net = vr.load_incumbent(REAL_PLAY, device)
    params = vr.freeze_except_value(net)
    assert len(params) == 2
    dense = torch.rand(16, 208)
    sparse = torch.randint(0, 14271, (16, 106))
    trunk = vr.precompute_trunk(net, dense, sparse)
    batch = {
        "ctx_h": torch.randint(0, 5, (16, 4)).float(),
        "ctx_th": torch.zeros(16),
        "ctx_cw": torch.ones(16, 4, dtype=torch.bool),
        "ctx_qc": torch.full((16,), -1, dtype=torch.long),
        "ctx_qb": torch.zeros(16, dtype=torch.bool),
        "target_hearts": torch.zeros(16, 4),
        "target_queen": torch.zeros(16, dtype=torch.long),
        "target_u": torch.rand(16, 4),
        "class_mask": torch.zeros(16, 5, dtype=torch.bool),
        "component_mask": torch.zeros(16, 144, dtype=torch.bool),
        "component_u": torch.rand(16, 144, 4),
        "moon_u": torch.rand(16, 4, 4),
        "family": torch.zeros(16, dtype=torch.long),
        "group": torch.zeros(16, dtype=torch.long),
        "actor": torch.zeros(16, dtype=torch.long),
        "bucket": torch.zeros(16, dtype=torch.long),
        "branch": torch.arange(16, dtype=torch.long),
        "scores": torch.zeros(16, 4, dtype=torch.long),
        "target_score": torch.full((16,), 75, dtype=torch.long),
        "root_seat": torch.zeros(16, dtype=torch.long),
    }
    batch["class_mask"][:, 0] = True
    batch["class_mask"][:, 3] = True
    batch["component_mask"][:, 0] = True
    batch["component_mask"][:, 10] = True
    batch["component_mask"][:, 77] = True
    value_loss_fn = ValueLossGPU().to(device)
    logits = net._lin(trunk, net.value)
    pred = vr.predict_u(logits, batch["class_mask"], batch["component_mask"],
                        batch["component_u"], batch["moon_u"])
    loss = (pred - batch["target_u"]).square().mean()
    loss.backward()
    assert net.value.weight.grad is not None and net.value.weight.grad.abs().max() > 0
    assert net.value.bias.grad is not None and net.value.bias.grad.abs().max() > 0
    for name, param in net.named_parameters():
        if name in ("value.weight", "value.bias"):
            continue
        assert param.grad is None, f"{name} received a gradient"
    # The exact shared ValueLossGPU is differentiable too.
    # The exact shared ValueLossGPU must also drive gradient into the head.
    # Use a real mid-hand context because degenerate contexts are protected by
    # ValueLossGPU's deterministic guards and produce a zero NLL by design.
    import gpu_env as G
    cards, directions, scores = G.deal_hands_gpu(8, torch.device("cpu"), rules_id=3, target_score=75)
    state = G.apply_passes_gpu(cards, directions, None, scores, rules_id=3, target_score=75)
    for _ in range(6):
        G.step_gpu(state, G.legal_mask_gpu(state).long().argmax(1))
    octx = G.outcome_context_gpu(state)
    nll_batch = {
        "ctx_h": octx["h"], "ctx_th": octx["table_hearts"], "ctx_cw": octx["candidate_w"],
        "ctx_qc": octx["queen_completed"], "ctx_qb": octx["queen_bundled"],
        "target_hearts": torch.tensor([[0., 4, 4, 5]]).repeat(8, 1),
        "target_queen": torch.zeros(8, dtype=torch.long),
    }
    net.zero_grad(set_to_none=True)
    logits3 = net._lin(trunk[:8], net.value)
    nll, _ = vr.value_nll_and_events(logits3, nll_batch, value_loss_fn)
    assert torch.isfinite(nll).all()
    nll.mean().backward()
    assert net.value.weight.grad.abs().max() > 0
    print("only value.weight/value.bias receive gradients: ok")


def test_sibling_pairs_cross_actor_and_root_averaged():
    """Siblings are compared by (family, group) across different child actors.

    Distinct branches only, bucket 2 only, and the focal utility is taken for
    the shared root observer. Root-averaged sibling MSE must weight roots
    equally rather than rows equally.
    """
    n = 8
    batch = {
        "family": torch.tensor([0, 0, 0, 0, 0, 0, 1, 1]),
        "group": torch.tensor([7, 7, 7, 7, 9, 9, 7, 7]),
        # Children of the same root stored under different acting seats.
        "actor": torch.tensor([0, 1, 2, 3, 0, 1, 0, 0]),
        "root_seat": torch.tensor([0, 0, 0, 0, 0, 0, 0, 0]),
        "bucket": torch.tensor([2, 2, 2, 2, 2, 2, 2, 1]),  # last row is a control
        "branch": torch.tensor([1, 2, 3, 4, 5, 6, 8, 9]),
        "ctx_qc": torch.full((n,), -1),
        "ctx_qb": torch.zeros(n, dtype=torch.bool),
        "ctx_th": torch.zeros(n),
        "ctx_h": torch.zeros(n, 4),
        "ctx_cw": torch.ones(n, 4, dtype=torch.bool),
        "class_mask": torch.zeros(n, 5, dtype=torch.bool),
        "component_mask": torch.zeros(n, 144, dtype=torch.bool),
        "target_u": torch.randn(n, 4),
        "scores": torch.zeros(n, 4, dtype=torch.long),
        "target_score": torch.full((n,), 75, dtype=torch.long),
    }
    batch["class_mask"][:, 0] = True
    batch["component_mask"][:, 0] = True
    left, right = vr.build_sibling_pairs(batch)
    pairs = set(zip(left.tolist(), right.tolist()))
    # Rows 0..3 share (family 0, group 7): all C(4,2)=6 unordered pairs. Rows
    # 4/5 share (family 0, group 9): one pair. Row 7 is control, so 6 is alone.
    assert pairs == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (4, 5)}, pairs

    # Focal indexing: a child with actor 2 for root_seat 0 must read index 2.
    idx = vr.focal_index(torch.tensor([0, 0]), torch.tensor([2, 0]))
    assert idx.tolist() == [2, 0]
    pred = torch.tensor([[10.0, 11.0, 12.0, 13.0]])
    assert float(vr.take_focal(pred, torch.tensor([0]), torch.tensor([2]))[0]) == 12.0

    # Root-averaged sibling loss: root A (rows 0..3) has three pairs, root B
    # (rows 4..5) has one pair. Averaging within root first, then across roots,
    # must differ from a plain row average when roots have unequal pair counts.
    b2 = dict(batch)
    b2["target_u"] = torch.zeros(n, 4)
    b2["root_seat"] = torch.zeros(n, dtype=torch.long)
    pred0 = torch.zeros(n, 4)
    loss0, count = vr._sibling_batch_loss(pred0, b2, left, right, coef=1.0)
    assert count == 7 and float(loss0) == 0.0

    # Root A (rows 0..3, six pairs): error 1 on the three pairs touching row 0,
    # 0 on the other three -> within-root mean 1/2. Root B (one pair): error 1.
    # Root-averaged loss = (1/2 + 1)/2 = 3/4, not the row average 4/7.
    pred2 = torch.zeros(n, 4)
    pred2[0, 0] = 1.0  # focal(0) = pred[0,0] = 1
    pred2[4, 0] = 1.0  # focal(4) = pred[4,0] = 1
    loss2, _ = vr._sibling_batch_loss(pred2, b2, left, right, coef=1.0)
    assert abs(float(loss2) - 0.75) < 1e-6, float(loss2)
    print("cross-actor siblings + root-averaged focal gap: ok")


def _write_split(path, arrays):
    np.savez(path, **arrays)


def _valid_row(rows, family, group=None, branch=None, bucket=0):
    """Deterministic valid array bundle for `rows` observations."""
    rng = np.random.default_rng(1234 + int(family))
    out = {
        "dense": rng.random((rows, 208)).astype(np.float32),
        "sparse": rng.integers(0, 14271, (rows, 106)).astype(np.int64),
        "family": np.full(rows, family, dtype=np.uint64),
        "group": (np.arange(rows) // 2 if group is None else group).astype(np.int64),
        "branch": (np.arange(rows) % 52 if branch is None else branch).astype(np.int64),
        "bucket": np.full(rows, bucket, dtype=np.int8),
        "ctx_h": np.zeros((rows, 4), dtype=np.float32),
        "ctx_th": np.zeros(rows, dtype=np.float32),
        "ctx_cw": np.ones((rows, 4), dtype=np.bool_),
        "ctx_qc": np.full(rows, -1, dtype=np.int64),
        "ctx_qb": np.zeros(rows, dtype=np.bool_),
        "target_hearts": np.zeros((rows, 4), dtype=np.float32),
        "target_queen": np.zeros(rows, dtype=np.int64),
        "target_u": rng.random((rows, 4)).astype(np.float32),
        "class_mask": np.zeros((rows, 5), dtype=np.bool_),
        "component_mask": np.zeros((rows, 144), dtype=np.bool_),
        "component_u": rng.random((rows, 144, 4)).astype(np.float32),
        "moon_u": rng.random((rows, 4, 4)).astype(np.float32),
        "reference_u": rng.random((rows, 4)).astype(np.float32),
        "scores": np.zeros((rows, 4), dtype=np.int16),
        "target_score": np.full(rows, 75, dtype=np.int64),
        "actor": np.zeros(rows, dtype=np.int64),
        "root_seat": np.zeros(rows, dtype=np.int64),
    }
    out["target_hearts"][:] = [4.,3.,3.,3.]
    out["class_mask"][:, 0] = True
    out["component_mask"][:, 0] = True
    if branch is not None:
        out["branch"] = branch.astype(np.int64)
    return out


def _manifest_dict(base, splits):
    return {
        "schema": vr.MANIFEST_SCHEMA,
        "producer_commit": "test",
        "models": {"play": {"sha256": "0" * 64}},
        "splits": {
            name: {
                "path": f"{name}.npz",
                "sha256": vr._sha256_file(base / f"{name}.npz"),
                "rows": int(arrays["dense"].shape[0]),
                "families": sorted(int(f) for f in np.unique(arrays["family"])),
            }
            for name, arrays in splits.items()
        },
        "provenance": {"test": True},
    }


def _build_manifest_dir(tmp, patch=None):
    base = Path(tmp)
    splits = {
        "train": _valid_row(8, 0),
        "selection": _valid_row(6, 1),
        "final": _valid_row(4, 2),
    }
    if patch:
        patch(splits)
    for name, arrays in splits.items():
        _write_split(base / f"{name}.npz", arrays)
    data = _manifest_dict(base, splits)
    (base / "manifest.json").write_text(json.dumps(data))
    return base, data


def test_split_leakage_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        base, data = _build_manifest_dir(tmp)
        # Force a family overlap between train and selection.
        data["splits"]["selection"]["families"] = [0, 1]
        (base / "manifest.json").write_text(json.dumps(data))
        try:
            vr.load_manifest(base / "manifest.json")
        except vr.ManifestError as exc:
            assert "leakage" in str(exc), exc
        else:
            raise AssertionError("family leakage was accepted")
    print("split family leakage rejected: ok")


def test_hash_mismatch_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        base, data = _build_manifest_dir(tmp)
        data["splits"]["train"]["sha256"] = "f" * 64
        (base / "manifest.json").write_text(json.dumps(data))
        manifest = vr.load_manifest(base / "manifest.json")
        loader = vr.SplitLoader(manifest)
        try:
            loader.load("train")
        except vr.ManifestError as exc:
            assert "sha256 mismatch" in str(exc), exc
        else:
            raise AssertionError("hash mismatch was accepted")
    print("split hash mismatch rejected: ok")


def test_final_only_read_after_selection():
    with tempfile.TemporaryDirectory() as tmp:
        base, _ = _build_manifest_dir(tmp)
        manifest = vr.load_manifest(base / "manifest.json")
        loader = vr.SplitLoader(manifest)
        assert loader.loaded == []
        loader.load("train")
        loader.load("selection")
        assert "final" not in loader.loaded
        loader.load("final")
        assert loader.loaded.count("final") == 1
        loader.load("final")
        assert loader.loaded.count("final") == 1, "final re-loaded; must be read once"
    print("final split read once after selection: ok")


def test_export_preserves_frozen_bytes():
    if not REAL_PLAY.exists():
        print("real incumbent missing; skipping export test")
        return
    raw = REAL_PLAY.read_bytes()
    incumbent = ihbn_mod.read_ihbn(raw)
    net = vr.load_incumbent(REAL_PLAY, torch.device("cpu"))
    with torch.no_grad():
        net.value.weight.add_(0.01 * torch.randn_like(net.value.weight))
    desc = vr.quantize_value_descriptor(net.value.weight, net.value.bias)
    out = vr.export_value_into_incumbent(raw, desc)
    parsed = ihbn_mod.read_ihbn(out)
    assert parsed["rules_id"] == 2, "rules token must stay 2 (shared-first settlement)"
    assert parsed["arch_id"] == incumbent["arch_id"]
    assert len(out) == len(raw)
    # Header and every non-value descriptor must be byte-identical.
    inc_hashes = vr.descriptor_hashes(raw)
    out_hashes = vr.descriptor_hashes(out)
    for i in range(len(inc_hashes)):
        if i == vr.VALUE_DESCRIPTOR_INDEX:
            assert inc_hashes[i] != out_hashes[i], "value descriptor did not change"
        else:
            assert inc_hashes[i] == out_hashes[i], f"frozen descriptor {i} drifted"
    # Header identity through the CRC field: magic, version, kind, quant,
    # schema, rules, arch, count, length must all be preserved. Bytes 28..32
    # are the CRC and are expected to change with the new value payload.
    assert out[:28] == raw[:28], "header bytes (excluding CRC) changed"
    assert struct.unpack_from("<I", out, 24)[0] == struct.unpack_from("<I", raw, 24)[0]
    # And the spliced value bytes match exactly the requested quantization.
    op, rows, cols, q_off, s_off, b_off = vr._descriptor_offsets(out, vr.VALUE_DESCRIPTOR_INDEX)
    assert np.array_equal(np.frombuffer(out, np.int8, rows * cols, q_off), desc["q"].ravel())
    assert np.array_equal(np.frombuffer(out, np.float32, rows, s_off), desc["scales"])
    assert np.array_equal(np.frombuffer(out, np.float32, rows, b_off), desc["biases"])
    print("export preserves header + frozen descriptors byte-for-byte: ok")


def test_end_to_end_small_run():
    """Full trainer path on a tiny synthetic manifest: selection then final once."""
    if not REAL_PLAY.exists():
        print("real incumbent missing; skipping end-to-end test")
        return
    with tempfile.TemporaryDirectory() as tmp:
        # Real collector output already encodes the rules-2 token; make the
        # synthetic shards match so no remap or corruption is required.
        import gpu_env as G
        rules2 = int(G._EnvTables.get(torch.device("cpu")).global_base_offsets[50].item()) + 2
        base, data = _build_manifest_dir(tmp)
        for name in data["splits"]:
            arr = _valid_row(int(data["splits"][name]["rows"]), data["splits"][name]["families"][0])
            arr["sparse"][:, 102] = rules2
            _write_split(Path(tmp) / f"{name}.npz", arr)
            data["splits"][name]["sha256"] = vr._sha256_file(Path(tmp) / f"{name}.npz")
        data["models"]["play"] = {"sha256": vr._sha256_file(REAL_PLAY)}
        (Path(tmp) / "manifest.json").write_text(json.dumps(data))
        out_dir = Path(tmp) / "out"
        cfg = vr.ValueReplayConfig(
            manifest=str(base / "manifest.json"),
            model=str(REAL_PLAY),
            out_dir=str(out_dir),
            epochs=2,
            batch_size=4,
            lr=1e-4,
            seed=7,
            device="cpu",
            require_parity=False,
            selection_every=1,
        )
        summary = vr.train_value_replay(cfg)
        assert summary["frozen_descriptor_hashes_ok"]
        assert summary["final_read_once"]
        assert summary["rules_id_preserved"] == 2
        assert "baseline_selection" in summary and "final_holdout" in summary
        assert (out_dir / "selected.ihbn").exists()
        assert (out_dir / "summary.json").exists()
        # Selection ran before final.
        assert summary["splits_loaded"].index("selection") < summary["splits_loaded"].index("final")
        # Re-running into the same directory must fail rather than overwrite.
        try:
            vr.train_value_replay(cfg)
        except FileExistsError:
            pass
        else:
            raise AssertionError("preexisting output directory was overwritten")
    print("end-to-end small run + overwrite guard: ok")


def test_train_sibling_pairs_survive_minibatching():
    """Global sibling pairs must be filtered to the minibatch, not rebuilt empty."""
    if not REAL_PLAY.exists():
        print("real incumbent missing; skipping minibatch sibling test")
        return
    import gpu_env as G
    rules2 = int(G._EnvTables.get(torch.device("cpu")).global_base_offsets[50].item()) + 2
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        arr = _valid_row(8, 0)
        # One root (family 0, group 0) with eight distinct sibling branches.
        arr["group"] = np.zeros(8, dtype=np.int64)
        arr["bucket"] = np.full(8, 2, dtype=np.int8)
        arr["branch"] = np.arange(8, dtype=np.int64)
        arr["sparse"][:, 102] = rules2
        sel = _valid_row(4, 1)
        sel["sparse"][:, 102] = rules2
        for name, a in (("train", arr), ("selection", sel)):
            _write_split(base / f"{name}.npz", a)
        data = {
            "schema": vr.MANIFEST_SCHEMA, "producer_commit": "sib",
            "models": {"play": {"sha256": vr._sha256_file(REAL_PLAY)}},
            "splits": {
                name: {"path": f"{name}.npz", "sha256": vr._sha256_file(base / f"{name}.npz"),
                       "rows": int(a["dense"].shape[0]),
                       "families": sorted(int(f) for f in np.unique(a["family"]))}
                for name, a in (("train", arr), ("selection", sel))
            },
            "provenance": {},
        }
        (base / "manifest.json").write_text(json.dumps(data))
        # batch-size 8 covers the whole sibling root in one step.
        cfg = vr.ValueReplayConfig(
            manifest=str(base / "manifest.json"), model=str(REAL_PLAY),
            out_dir=str(base / "o"), epochs=1, batch_size=8, seed=5,
            device="cpu", require_parity=False, allow_no_final=True, selection_every=1,
        )
        summary = vr.train_value_replay(cfg)
        # Eight distinct branches of one root give C(8,2)=28 comparable pairs.
        assert summary["sibling_pairs_total_train"] == 28
        assert summary["history"][0]["sibling_pairs"] == 28, summary["sibling_pairs_total_train"]
        assert summary["sibling_pairs_total_train"] == 28
    print("minibatch sibling pairs built from the split, not the batch: ok")


def test_no_final_smoke_run():
    """allow_no_final must run without a final split and never read one."""
    if not REAL_PLAY.exists():
        print("real incumbent missing; skipping no-final smoke test")
        return
    import gpu_env as G
    rules2 = int(G._EnvTables.get(torch.device("cpu")).global_base_offsets[50].item()) + 2
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        splits = {"train": _valid_row(6, 0), "selection": _valid_row(4, 1)}
        for name, arr in splits.items():
            arr["sparse"][:, 102] = rules2
            _write_split(base / f"{name}.npz", arr)
        data = {
            "schema": vr.MANIFEST_SCHEMA,
            "producer_commit": "smoke",
            "models": {"play": {"sha256": vr._sha256_file(REAL_PLAY)}},
            "splits": {
                name: {"path": f"{name}.npz", "sha256": vr._sha256_file(base / f"{name}.npz"),
                       "rows": int(arr["dense"].shape[0]),
                       "families": sorted(int(f) for f in np.unique(arr["family"]))}
                for name, arr in splits.items()
            },
            "provenance": {"smoke": True},
        }
        (base / "manifest.json").write_text(json.dumps(data))
        cfg = vr.ValueReplayConfig(
            manifest=str(base / "manifest.json"), model=str(REAL_PLAY),
            out_dir=str(base / "smoke_out"), epochs=1, batch_size=4, seed=3,
            device="cpu", require_parity=False, allow_no_final=True,
        )
        summary = vr.train_value_replay(cfg)
        assert summary["final_skipped"] and "final" not in summary["splits_loaded"]
    print("allow_no_final smoke run reads no final data: ok")


def test_selection_uses_best_bytes_and_no_gain_keeps_incumbent():
    from unittest.mock import patch
    import gpu_env as G
    token = int(G._EnvTables.get(torch.device("cpu")).global_base_offsets[50]) + 2
    for improve in (True, False):
        with tempfile.TemporaryDirectory() as td:
            base, manifest = _build_manifest_dir(td)
            for name, spec in manifest["splits"].items():
                arrays = _valid_row(spec["rows"], spec["families"][0])
                arrays["sparse"][:, 102] = token
                _write_split(base/f"{name}.npz", arrays)
                spec["sha256"] = vr._sha256_file(base/f"{name}.npz")
            manifest["models"]["play"]["sha256"] = vr._sha256_file(REAL_PLAY)
            (base/"manifest.json").write_text(json.dumps(manifest))
            cfg = vr.ValueReplayConfig(manifest=str(base/"manifest.json"), model=str(REAL_PLAY),
                out_dir=str(base/"fit"), epochs=2, batch_size=100, device="cpu",
                require_parity=False, allow_no_final=True)
            original = vr.evaluate
            captured = {}
            calls = 0
            def score(net, *args):
                nonlocal calls
                calls += 1
                result = original(net, *args)
                if calls == 2:
                    captured["desc"] = {"q": net.value.weight.ihbn_q.cpu().to(torch.int8).numpy(),
                        "scales": net.value.weight.ihbn_scale.cpu().numpy(),
                        "biases": net.value.bias.detach().cpu().numpy()}
                if calls <= 3:
                    result.value_mse = [1., .1 if improve else 2., .5 if improve else 3.][calls-1]
                return result
            with patch.object(vr, "evaluate", side_effect=score):
                summary = vr.train_value_replay(cfg)
            raw = REAL_PLAY.read_bytes()
            expected = vr.export_value_into_incumbent(raw,captured["desc"]) if improve else raw
            assert (base/"fit/selected.ihbn").read_bytes() == expected
            assert summary["selected_flag"] == improve
            assert summary["selected_step"] == (1 if improve else -1)
            assert "final" not in summary["splits_loaded"]  # final exists, but --no-final must skip it
    print("best-step byte snapshot, exact incumbent fallback, present final skipped: ok")


def test_export_uses_float32_qat_rounding():
    w = torch.zeros(149,128)
    w[0,0], w[0,1] = .8079408, .2067565
    desc = vr.quantize_value_descriptor(w,torch.zeros(149))
    assert desc["q"][0,1] == 32  # float64 exporter would round this to 33
    scale = w.abs().amax(1,keepdim=True)/127
    scale[scale==0] = 1
    expected = torch.round(w/scale).clamp(-127,127).to(torch.int8).numpy()
    np.testing.assert_array_equal(desc["q"],expected)
    q, scales = ihbn_mod.quantize_weights(w.numpy(), per="row")
    np.testing.assert_array_equal(q,desc["q"])
    np.testing.assert_array_equal(scales,desc["scales"])
    qcol,scol = ihbn_mod.quantize_weights(w.numpy().T,per="col")
    np.testing.assert_array_equal(qcol,desc["q"].T)
    np.testing.assert_array_equal(scol,desc["scales"])
    qc,sc = ihbn_mod.quantize_channel(w[0].numpy())
    assert qc[1] == 32 and sc == scales[0]
    print("export shares FP32 QAT rounding at a half-bin boundary: ok")


def main():
    torch.set_num_threads(2)
    test_export_uses_float32_qat_rounding()
    test_selection_uses_best_bytes_and_no_gain_keeps_incumbent()
    test_masked_softmax_matches_rust_all_masked()
    test_predict_u_exact_on_masks()
    test_predict_u_batched_matches_per_row()
    test_sibling_pairs_cross_actor_and_root_averaged()
    test_reference_parity_real_incumbent()
    test_only_value_receives_gradient()
    test_split_leakage_rejected()
    test_hash_mismatch_rejected()
    test_final_only_read_after_selection()
    test_export_preserves_frozen_bytes()
    test_end_to_end_small_run()
    test_no_final_smoke_run()
    test_train_sibling_pairs_survive_minibatching()
    print("\nall value-replay tests passed")


if __name__ == "__main__":
    main()
