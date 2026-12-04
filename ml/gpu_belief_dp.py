#!/usr/bin/env python3
"""Exact GPU capacity-constrained belief calibration losses (IronHeart v6).

Gap addressed: ``gpu_train.py::belief_constrained_loss_gpu`` supervises
independent per-card cross-entropy WITHOUT capacity constraints, while
``src/search/neural_belief.rs`` samples opponent hands from the EXACT
capacity-constrained Gibbs distribution::

    P(assignment | logits, caps, allowed)
        = exp(sum_t logits[t, owner[t]]) / Z,   subject to exact counts (c0,c1,c2).

This module provides two GPU losses that close that gap:

1. :func:`sinkhorn_belief_loss_gpu` -- GPU-vectorized differentiable
   Sinkhorn / log-space dual capacity calibration loss. Solves the exact
   entropic-OT / max-entropy dual::

       min_lambda  sum_t logsumexp_j(logits[t,j] + lambda_j)
                   - sum_j c_j * lambda_j

   in ~10-15 fully vectorized iterations (zero dynamic shapes,
   ``torch.compile``-clean, ANY batch of mixed capacities handled
   simultaneously). Produces capacity-balanced marginals
   ``P[t,j] = softmax_j(logits[t,j] + lambda_j)`` with
   ``sum_t P[t,j] == caps[j]`` plus a differentiable NLL + Q-spades Brier
   calibration loss. This is the training loss to wire into ``gpu_train.py``.

2. :func:`exact_dp_belief_loss_gpu` -- exact GPU bucketed
   capacity-constrained DP loss (validation / small batches). Mirrors
   ``train_belief.py::constrained_nll`` + ``exact_marginals`` (forward-backward
   log-sum-exp DP over the ``(c0+1) x (c1+1)`` grid) on GPU so exact joint NLL
   per free card and exact Q-spades Brier can be measured on GPU.

Input convention (matches ``gpu_train.py`` rollout buffers):

* ``logits_156``: ``[B, 156]`` (BeliefNetGPU raw output) or ``[B, 52, 3]``.
* ``owner``: ``[B, 52]`` int, ``0/1/2`` = true relative opponent, ``-1`` = not
  an unseen free candidate (own card / already played / locked singleton).
* ``dom_mask``: ``[B, 52]`` uint8 bitfield, bit ``j`` = opponent ``j`` may hold
  the card (void / penalty-only / zero-capacity already excluded by the env).
* ``caps`` (optional): ``[B, 3]`` long exact residual hand sizes. If ``None``,
  derived as the true-owner counts over free cards (consistent by construction
  with the ``train_belief.py`` ``owner counts == caps`` invariant).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

QS_INDEX = 36  # Q spades card index (matches gpu_env.QS_INDEX)

_NEG = -1e9  # finite -inf surrogate: exp(-1e9) == 0.0 in fp32, keeps autograd finite


# ---------------------------------------------------------------------------
# shared input canonicalization (static shapes only -> torch.compile clean)
# ---------------------------------------------------------------------------

def _as_52_3(logits_156: torch.Tensor) -> torch.Tensor:
    """[B,156] or [B,52,3] -> [B,52,3] float32 view (no copy when possible)."""
    x = logits_156.float()
    if x.dim() == 2 and x.shape[1] == 156:
        return x.view(x.shape[0], 52, 3)
    if x.dim() == 3 and x.shape[1] == 52 and x.shape[2] == 3:
        return x
    raise ValueError(f"logits shape {tuple(logits_156.shape)}: want [B,156] or [B,52,3]")


def _allowed_from_dom(dom_mask: torch.Tensor) -> torch.Tensor:
    """[B,52] uint8 bitfield -> [B,52,3] bool allowed matrix."""
    d = dom_mask.long()
    return torch.stack([(d & 1) != 0, (d & 2) != 0, (d & 4) != 0], dim=2)


def _free_and_caps(
    owner: torch.Tensor,
    allowed: torch.Tensor,
    caps: torch.Tensor | None,
    free_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive free-card mask [B,52] bool and capacities [B,3] long.

    Default free rule mirrors ``belief_constrained_loss_gpu``: unseen
    (``owner >= 0``) with at least 2 legal seats (locked singletons excluded;
    residual caps then equal true-owner counts over free cards, exactly the
    ``train_belief.py`` locked-card convention).
    """
    if free_mask is None:
        free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    else:
        free = free_mask.bool() & (owner >= 0)
    if caps is None:
        own = owner.clamp_min(0)
        c0 = ((own == 0) & free).sum(dim=1)
        c1 = ((own == 1) & free).sum(dim=1)
        c2 = ((own == 2) & free).sum(dim=1)
        caps = torch.stack([c0, c1, c2], dim=1)
    return free, caps.long()


# ---------------------------------------------------------------------------
# 1. Sinkhorn / log-space dual capacity calibration
# ---------------------------------------------------------------------------

@torch.no_grad()
def _no_grad_copy(x: torch.Tensor) -> torch.Tensor:
    return x


def _solve_3x3(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 solve ``x = A^{-1} b`` via explicit adjugate (static-shape,
    compile-clean; avoids ``linalg.solve`` overheads on tiny systems)."""
    a, bb, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    A11, A12, A13 = e * i - f * h, c * h - bb * i, bb * f - c * e
    A21, A22, A23 = f * g - d * i, a * i - c * g, c * d - a * f
    A31, A32, A33 = d * h - e * g, bb * g - a * h, a * e - bb * d
    det = (a * A11 + bb * A21 + c * A31).clamp_min(1e-18)
    x0 = (A11 * b[:, 0] + A12 * b[:, 1] + A13 * b[:, 2]) / det
    x1 = (A21 * b[:, 0] + A22 * b[:, 1] + A23 * b[:, 2]) / det
    x2 = (A31 * b[:, 0] + A32 * b[:, 1] + A33 * b[:, 2]) / det
    return torch.stack([x0, x1, x2], dim=1)


def sinkhorn_marginals(
    logits_52_3: torch.Tensor,
    allowed: torch.Tensor,
    caps: torch.Tensor,
    num_iters: int = 8,
    damping: float = 1.0,
    newton_steps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capacity-balanced marginals via Sinkhorn warmup + Newton finish on the dual.

    Solves ``min_lambda sum_t logsumexp_j(l[t,j]+lambda_j) - sum_j c_j lambda_j``
    with ``num_iters`` multiplicative fixed-point steps
    ``lambda_j += log(c_j / colsum_j)`` (robust global basin) followed by
    ``newton_steps`` full Newton steps on the 3-dim dual (quadratic finish):
    ``g = colsum - c``, ``H[j,k] = sum_t P[t,j](d_jk - P[t,k])`` (column
    covariance: PSD with nullspace ``ones``; jittered 3x3 solve + mean
    projection). All ops are static-shape broadcasts over ``[B,52,3]`` /
    ``[B,3]`` -- no ``nonzero``/``unique``/ragged tensors, compile-clean.

    Returns ``(P, lam)`` with ``P`` row-stochastic over free cards, exactly 0
    on forbidden / non-free cells, and ``colsum(P) ~= caps`` (``< 1e-6``
    after the Newton finish on feasible batches).
    """
    logits = logits_52_3.float()
    B = logits.shape[0]
    dev = logits.device
    free_rows = allowed.any(dim=2)  # [B,52]: participates in the transport
    # A zero-capacity seat can hold nothing: forbid it outright (also covers
    # rows where the env already excluded it; defensive, keeps lambda finite).
    allowed_eff = allowed & (caps[:, None, :] > 0)
    free_rows = free_rows & allowed_eff.any(dim=2)
    active = free_rows.any(dim=1)  # [B]: rows with at least one free card
    c = caps.float()
    # Warm-start lambda from the capacity proportions: with ~zero-mean logits,
    # softmax(lambda)_j = c_j / N gives colsum ~= c immediately, so the fixed-
    # point loop only has to correct logit-driven skew (saves ~5 iterations).
    n_free = free_rows.float().sum(dim=1, keepdim=True).clamp_min(1.0)  # [B,1]
    lam = torch.where(
        c > 0,
        torch.log((c / n_free).clamp_min(1e-12)),
        torch.full((), -20.0, device=dev),
    )
    row_weights = free_rows[:, :, None].float()
    live = (c > 0).float()
    live_count = live.sum(1, keepdim=True).clamp_min(1.0)
    identity = torch.eye(3, device=dev).unsqueeze(0)
    zero = torch.zeros((), device=dev)
    forbidden = torch.full((), _NEG, device=dev)
    for _ in range(int(num_iters)):
        adj = torch.where(
            allowed_eff, logits + lam[:, None, :], forbidden
        )
        log_p = adj - torch.logsumexp(adj, dim=2, keepdim=True)
        p = torch.exp(log_p) * row_weights
        col = p.sum(dim=1)  # [B,3]
        step = torch.log((c / col.clamp_min(1e-12)).clamp_min(1e-12))
        step = torch.where(c > 0, step, zero)
        step = step.clamp(-10.0, 10.0)
        lam = lam + damping * torch.where(active[:, None], step, zero)
        lam = lam.clamp(-20.0, 20.0)
    # Quadratic finish: full Newton steps on the 3-dim dual. g = colsum - c,
    # H[j,k] = sum_t P[t,j] (d_jk - P[t,k]) + jitter (column covariance).
    # H has nullspace `ones` (gauge); jitter + mean-projection fixes it.
    for _ in range(int(newton_steps)):
        adj = torch.where(
            allowed_eff, logits + lam[:, None, :], forbidden
        )
        p = torch.softmax(adj, dim=2) * row_weights
        col = p.sum(dim=1)  # [B,3]
        gvec = col - c
        hess = -torch.einsum("btj,btk->bjk", p, p)
        hess = hess + torch.diag_embed(col)
        # Levenberg-Marquardt damping: floors curvature at 1e-2*max(1,|g|max)
        # so far-from-solution steps stay sane (exact Newton recovered as
        # |g| -> 0); plus 1e-6 jitter for the gauge nullspace before projection.
        gmax = gvec.abs().amax(dim=1).clamp_min(1.0)  # [B]
        hess = hess + identity * (
            1e-6 + 1e-2 * gmax[:, None, None]
        )
        step = _solve_3x3(hess, -gvec)
        # Gauge-projection over LIVE seats only: dead (zero-capacity) seats
        # stay frozen; projecting their garbage component would corrupt the
        # live-seat Newton direction on imbalanced rows like (14,6,0).
        step = step - (step * live).sum(1, keepdim=True) / live_count
        step = step * live
        step = step.clamp(-5.0, 5.0)
        lam = lam + torch.where(active[:, None], step, zero)
        lam = lam.clamp(-20.0, 20.0)
    adj = torch.where(
        allowed_eff, logits + lam[:, None, :], forbidden
    )
    log_p = adj - torch.logsumexp(adj, dim=2, keepdim=True)
    p = torch.exp(log_p) * row_weights
    # Re-zero forbidden cells exactly (exp(-1e9) is already 0; belt & braces
    # for the report's "0 on forbidden cells" guarantee).
    p = torch.where(allowed_eff, p, zero)
    return p, lam


def sinkhorn_belief_loss_gpu(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    caps: torch.Tensor | None = None,
    free_mask: torch.Tensor | None = None,
    num_iters: int = 8,
    newton_steps: int = 5,
    qs_weight: float = 3.0,
    brier_weight: float = 1.0,
    diagnostics: bool = True,
    return_marginals: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Differentiable capacity-calibrated belief loss (drop-in training loss).

    * Calibrated marginals ``P`` from :func:`sinkhorn_marginals` (every op
      differentiable in ``logits_156`` through the unrolled iterations).
    * Weighted NLL ``-log P[t, owner[t]]`` (Q-spades x``qs_weight``).
    * Q-spades Brier ``sum_j (P[QS,j] - onehot)^2`` (differentiable).

    Returns ``(loss_scalar, info)``; ``info`` carries ``marginals`` ``[B,52,3]``,
    ``col_sums``, ``caps``, ``nll``, ``qs_brier``, ``max_col_err``.
    """
    logits = _as_52_3(logits_156)
    allowed = _allowed_from_dom(dom_mask).to(logits.device)
    owner_d = owner.to(logits.device).long()
    caps_d = None if caps is None else caps.to(logits.device).long()
    free, caps_d = _free_and_caps(owner_d, allowed, caps_d, free_mask)
    # Restrict the transport to supervised free cards exactly (locked
    # singletons excluded <=> residual-capacity convention of train_belief).
    allowed_free = allowed & free[:, :, None]
    p, lam = sinkhorn_marginals(
        logits, allowed_free, caps_d, num_iters=num_iters, newton_steps=newton_steps
    )
    own_safe = owner_d.clamp(0, 2)
    log_p = torch.log(p.clamp_min(1e-12))
    nll_cell = -log_p.gather(2, own_safe.unsqueeze(2)).squeeze(2)  # [B,52]
    w = torch.ones((1, 52), device=logits.device, dtype=torch.float32)
    w[0, QS_INDEX] = float(qs_weight)
    w_free = free.float() * w
    nll = (nll_cell * w_free).sum() / w_free.sum().clamp_min(1.0)
    # Differentiable Q-spades Brier over rows where QS is a free card.
    qs_free = free[:, QS_INDEX]
    p_qs = p[:, QS_INDEX]
    truth_prob = p_qs.gather(1, own_safe[:, QS_INDEX, None]).squeeze(1)
    brier = 1.0 + p_qs.square().sum(dim=1) - 2.0 * truth_prob
    qs_brier = (brier * qs_free).sum() / qs_free.sum().clamp_min(1)
    loss = nll + float(brier_weight) * qs_brier
    if not diagnostics:
        if return_marginals:
            return loss, {
                "marginals": p,
                "allowed_free": allowed_free,
                "caps": caps_d,
                "free": free,
            }
        return loss, {}
    with torch.no_grad():
        col_sums = (p * free[:, :, None].float()).sum(dim=1)
        max_col_err = (col_sums - caps_d.float()).abs().max()
    info = {
        "marginals": p,
        "lambda": lam,
        "col_sums": col_sums,
        "caps": caps_d,
        "free": free,
        "allowed_free": allowed_free,
        "nll": nll.detach(),
        "qs_brier": qs_brier.detach(),
        "max_col_err": max_col_err,
        "num_iters": int(num_iters) + int(newton_steps),
    }
    return loss, info


# ---------------------------------------------------------------------------
# 2. Exact GPU bucketed capacity-constrained DP (validation / small batches)
# ---------------------------------------------------------------------------

def _dp_forward(
    fl: torch.Tensor, allowed: torch.Tensor, a_cap: int, c_cap: int, d_cap: int
) -> torch.Tensor:
    """Forward log-sum-exp DP table ``f[t,a,b]`` [Bb,N+1,A+1,C+1] (float32).

    Mirrors ``train_belief.py::constrained_nll`` exactly (same edge/step-live
    masks, hoisted out of the loop here for clarity).
    """
    Bb, N, _ = fl.shape
    dev = fl.device
    ii = torch.arange(a_cap + 1, device=dev).view(1, a_cap + 1, 1)
    jj = torch.arange(c_cap + 1, device=dev).view(1, 1, c_cap + 1)
    edge = torch.stack(
        torch.broadcast_tensors(ii > 0, jj > 0, (ii + jj) >= 0), -1
    )  # [1,A+1,C+1,3]
    f = fl.new_full((Bb, a_cap + 1, c_cap + 1), float("-inf"))
    f[:, 0, 0] = 0.0
    fwd = [f]
    for t in range(N):
        prev = torch.stack(
            (
                F.pad(f, (0, 0, 1, 0))[:, :-1, :],
                F.pad(f, (1, 0, 0, 0))[:, :, :-1],
                f,
            ),
            -1,
        )  # [Bb,A+1,C+1,3]
        z = (prev + fl[:, t, None, None, :]).masked_fill(
            ~(edge & allowed[:, t, None, None, :]), float("-inf")
        )
        k = (t + 1) - ii - jj  # [1,A+1,C+1]: implied D-count at step t+1
        live = torch.isfinite(z).any(-1) & (k >= 0) & (k <= d_cap)
        safe = torch.where(live[..., None], z, torch.zeros((), device=dev))
        f = torch.where(live, torch.logsumexp(safe, -1), f.new_full((), float("-inf")))
        fwd.append(f)
    return torch.stack(fwd, dim=1)  # [Bb,N+1,A+1,C+1]


def exact_ply_nll(logits, owner, domains, ply):
    """Exact Gibbs NLL per free card for each decision at a common hand ply.

    Including singleton cards in both the partition and the truth score cancels
    their logits. One lattice covers every deal despite different voids/passes.
    """
    hand_size = 13 - ply // 4
    unseen = 52 - ply - hand_size
    cards = owner.ge(0).long().topk(unseen, dim=1).indices
    labels = owner.long().gather(1, cards)
    allowed = _allowed_from_dom(domains.gather(1, cards))
    weights = _as_52_3(logits).gather(1, cards[:, :, None].expand(-1, -1, 3))
    table = _dp_forward(weights, allowed, hand_size, hand_size, hand_size)
    rows = torch.arange(len(owner), device=owner.device)
    log_z = table[rows, -1, (labels == 0).sum(1), (labels == 1).sum(1)]
    truth = weights.gather(2, labels[:, :, None]).sum((1, 2))
    return (log_z - truth) / (allowed.sum(2) > 1).sum(1).clamp_min(1)


@torch.no_grad()
def sample_gibbs_owners(logits, allowed, caps, max_hand, worlds, generator=None):
    """Forward-filter/backward-sample using the exact capacity-constrained Gibbs law.

    Rows may have different quotas. Each has the same number of unseen cards at
    this ply. The shared DP grid bounds all quotas, and each backward path starts
    at its own final capacities. The prefix partitions are shared across worlds.
    """
    roots, cards, _ = logits.shape
    forward = _dp_forward(logits.float(), allowed, max_hand, max_hand, max_hand)
    r = torch.arange(roots, device=logits.device).repeat_interleave(worlds)
    a, b = caps[r, 0], caps[r, 1]
    if not torch.isfinite(forward[r, cards, a, b]).all():
        raise ValueError("infeasible public card domains or non-finite belief logits")
    owners = torch.empty((r.numel(), cards), device=r.device, dtype=torch.long)
    noise = torch.rand((cards, r.numel(), 3), device=r.device, generator=generator)
    noise = -torch.log(-torch.log(noise.clamp_min(1e-12)))
    for t in reversed(range(cards)):
        prefix = forward[:, t]
        left = prefix[r, (a-1).clamp_min(0), b].masked_fill(a == 0, -torch.inf)
        across = prefix[r, a, (b-1).clamp_min(0)].masked_fill(b == 0, -torch.inf)
        prev = torch.stack([left, across, prefix[r, a, b]], dim=1)
        weights = (prev + logits[r, t]).masked_fill(~allowed[r, t], -torch.inf)
        seat = (weights + noise[t]).argmax(1)
        owners[:, t] = seat
        a = a - (seat == 0).long()
        b = b - (seat == 1).long()
    return owners


def exact_dp_bucket_loss(
    free_logits: torch.Tensor,
    free_allowed: torch.Tensor,
    free_owner: torch.Tensor,
    caps_tuple: tuple[int, int, int],
    qs_weight: float = 3.0,
    return_marginals: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact joint NLL (+ optional forward-backward marginals) for ONE uniform bucket.

    Mirrors ``train_belief.py::constrained_nll`` + ``exact_marginals``.
    ``free_logits`` [Bb,N,3], ``free_allowed`` [Bb,N,3] bool,
    ``free_owner`` [Bb,N] long, ``caps_tuple`` ``(c0,c1,c2)`` with sum ``N``.

    Returns ``(loss_mean, logz [Bb], marginals [Bb,N,3] | None)``.
    """
    A, C, D = (int(caps_tuple[0]), int(caps_tuple[1]), int(caps_tuple[2]))
    fl = free_logits.float()
    Bb, N, _ = fl.shape
    dev = fl.device
    if N == 0:
        z = torch.zeros((Bb,), device=dev)
        return z.mean(), z, (torch.zeros((Bb, 0, 3), device=dev) if return_marginals else None)
    fwd = _dp_forward(fl, free_allowed, A, C, D)  # [Bb,N+1,A+1,C+1]
    logz = fwd[:, N, A, C]  # [Bb]
    truth = fl.gather(2, free_owner.unsqueeze(-1)).sum((1, 2))
    loss = (logz - truth).mean()
    if not return_marginals:
        return loss, logz, None
    # Backward pass (mirrors train_belief.exact_marginals).
    h = fl.new_full((Bb, A + 1, C + 1), float("-inf"))
    h[:, A, C] = 0.0
    bwd = [None] * (N + 1)
    bwd[N] = h
    for t in range(N - 1, -1, -1):
        cand = []
        for j in range(3):
            shifted = torch.full_like(h, float("-inf"))
            if j == 0:
                shifted[:, :-1, :] = h[:, 1:, :]
            elif j == 1:
                shifted[:, :, :-1] = h[:, :, 1:]
            else:
                shifted = h
            cand.append(fl[:, t, j][:, None, None] + shifted)
        stacked = torch.stack(cand, -1)
        stacked = stacked.masked_fill(~free_allowed[:, t, None, None, :], float("-inf"))
        live = torch.isfinite(stacked).any(-1)
        safe = torch.where(live[..., None], stacked, torch.zeros((), device=dev))
        h = torch.where(live, torch.logsumexp(safe, -1), h.new_full((), float("-inf")))
        bwd[t] = h
    # Forward/backward partitions already cover all card positions. Contract
    # them over both capacity axes in parallel, keeping card order and FP32.
    prefix = fwd[:, :-1]
    suffix = torch.stack(bwd[1:], dim=1)
    marginals = []
    for j in range(3):
        if j == 0:
            shifted = F.pad(suffix[:, :, 1:, :], (0, 0, 0, 1), value=-torch.inf)
        elif j == 1:
            shifted = F.pad(suffix[:, :, :, 1:], (0, 1), value=-torch.inf)
        else:
            shifted = suffix
        w = prefix + fl[:, :, j, None, None] + shifted - logz[:, None, None, None]
        w = w.masked_fill(~free_allowed[:, :, j, None, None], -torch.inf)
        marginals.append(w.masked_fill(~torch.isfinite(w), -torch.inf).exp().sum((2, 3)))
    marg = torch.stack(marginals, dim=-1)
    return loss, logz, marg


def exact_dp_belief_loss_gpu(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    caps: torch.Tensor | None = None,
    qs_weight: float = 3.0,
    return_marginals: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Exact bucketed capacity-constrained DP loss on GPU.

    Buckets batch rows by ``(caps, N_free)`` (same bucketing as
    ``MmapBeliefDataset``) and runs the exact forward(-backward) DP per bucket.
    Pass ``return_marginals=False`` during training to skip the backward DP and
    save >2x compute & VRAM.

    Returns ``(loss_mean_over_rows, info)`` with ``marginals`` ``[B,52,3]``
    (None when ``return_marginals=False``), ``logz`` ``[B]``, ``per_card_nll``,
    ``per_card_nll_tensor`` (differentiable), ``total_cards``, ``qs_brier``,
    ``qs_n``, ``bucket_keys``, and ``num_buckets``.
    """
    logits = _as_52_3(logits_156)
    B = logits.shape[0]
    dev = logits.device
    allowed = _allowed_from_dom(dom_mask).to(dev)
    owner_d = owner.to(dev).long()
    caps_d = None if caps is None else caps.to(dev).long()
    free, caps_d = _free_and_caps(owner_d, allowed, caps_d)
    n_free = free.sum(dim=1)
    marg_full = torch.zeros((B, 52, 3), device=dev) if return_marginals else None
    logz_full = torch.zeros((B,), device=dev)
    joint = torch.zeros((B,), device=dev)  # per-row joint NLL (logZ - truth)
    # Static bucket loop over unique (caps, N) keys (CPU-side grouping only;
    # each bucket's DP itself is fully vectorized on GPU).
    keys = torch.cat([caps_d, n_free[:, None]], dim=1).cpu().tolist()
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for b, k in enumerate(keys):
        buckets.setdefault(tuple(k), []).append(b)
    bucket_keys = []
    for (c0, c1, c2, n), rows in buckets.items():
        bucket_keys.append({"caps": (c0, c1, c2), "n_free": n, "rows": rows})
        if n == 0:
            continue
        assert c0 + c1 + c2 == n, f"bucket caps {(c0, c1, c2)} sum != N {n}"
        idx = torch.tensor(rows, device=dev, dtype=torch.long)
        Bb = len(rows)
        # Vectorized gather of free cards in card order (static shapes only):
        # rank r[c] = (#free cards <= c) - 1; scatter_add into [Bb,n,3].
        fmask = free[idx].float()  # [Bb,52]
        rank = (torch.cumsum(fmask, dim=1) - 1).clamp_min(0).long()  # [Bb,52]
        fl = torch.zeros((Bb, n, 3), device=dev)
        fl.scatter_add_(
            1,
            rank.unsqueeze(-1).expand(Bb, 52, 3),
            logits[idx] * fmask.unsqueeze(-1),
        )
        # Allowed gather: scatter_add bit-counts then threshold. (Plain
        # scatter_ is last-write-wins, so clamped non-free ranks would clobber
        # real bits with False; additive counting is exact since each rank
        # receives exactly one free card and non-free cards add 0.)
        alb = torch.zeros((Bb, n, 3), device=dev)
        alb.scatter_add_(
            1,
            rank.unsqueeze(-1).expand(Bb, 52, 3),
            (allowed[idx] & free[idx][:, :, None]).float(),
        )
        al = alb > 0
        # Owner gather: scatter the (free-masked) owner then it lands on ranks.
        own_sc = torch.zeros((Bb, n), device=dev, dtype=torch.long)
        own_sc.scatter_add_(
            1, rank, (owner_d[idx].clamp_min(0) * free[idx].long()).long()
        )
        loss_b, logz_b, marg_b = exact_dp_bucket_loss(
            fl, al, own_sc, (c0, c1, c2), qs_weight=qs_weight, return_marginals=return_marginals
        )
        _ = loss_b
        if return_marginals and marg_b is not None:
            # Marginal scatter-back to card positions (static-shape only):
            # back[b,c,:] = marg_b[b, rank[b,c], :] on free cards, else 0.
            back = marg_b.gather(1, rank.unsqueeze(-1).expand(Bb, 52, 3))
            back = back * fmask.unsqueeze(-1)
            marg_full[idx] = back
        logz_full[idx] = logz_b
        truth_b = fl.gather(2, own_sc.unsqueeze(-1)).sum((1, 2))
        joint[idx] = logz_b - truth_b
    loss = joint.mean()
    total_cards_t = n_free.sum().clamp_min(1)
    total_cards = int(n_free.sum())
    per_card_t = joint.sum() / total_cards_t.float()
    per_card = float(per_card_t.detach())
    # Exact Q-spades Brier (matches train_belief.evaluate semantics).
    qs_free = free[:, QS_INDEX]
    if return_marginals and marg_full is not None and bool(qs_free.any()):
        p_qs = marg_full[qs_free][:, QS_INDEX, :]
        y = torch.zeros_like(p_qs)
        own_qs = owner_d[qs_free, QS_INDEX].clamp(0, 2)
        y[torch.arange(p_qs.shape[0], device=dev), own_qs] = 1.0
        qs_brier = float(((p_qs - y) ** 2).sum(dim=1).mean())
        qs_n = int(qs_free.sum())
    else:
        qs_brier, qs_n = 0.0, int(qs_free.sum())
    info = {
        "marginals": marg_full,
        "logz": logz_full,
        "joint_nll": joint.detach(),
        "per_card_nll": per_card,
        "per_card_nll_tensor": per_card_t,
        "total_cards": total_cards,
        "qs_brier": qs_brier,
        "qs_n": qs_n,
        "bucket_keys": bucket_keys,
        "num_buckets": len(buckets),
    }
    return loss, info


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def _synthetic_feasible_batch(B: int, seed: int, device: torch.device, n_cards: int = 52):
    """Feasible (logits, owner, dom, caps): plant a true assignment first."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(B, n_cards, 3, generator=g) * 1.2
    # Random free masks + random planted owners meeting random caps.
    free = (torch.rand(B, n_cards, generator=g) < 0.55)
    owner = torch.full((B, n_cards), -1, dtype=torch.long)
    caps = torch.zeros(B, 3, dtype=torch.long)
    for b in range(B):
        cols = torch.nonzero(free[b]).squeeze(1).tolist()
        if not cols:
            cols = [0]
            free[b, 0] = True
        # Real hands never leave > 39 cards unseen (52 - 13 in hand).
        if len(cols) > 39:
            drop = torch.randperm(len(cols), generator=g)[: len(cols) - 39].tolist()
            for d in sorted(drop, reverse=True):
                free[b, cols[d]] = False
                cols.pop(d)
        n = len(cols)
        perm = torch.randperm(n, generator=g).tolist()
        # Realistic Hearts capacities: each seat holds <= 13 cards. Rejection-
        # sample the 3-way split (extreme splits like (2,22,0) are impossible
        # in real play and only stress-test the solver, not the use case).
        for _ in range(100):
            cuts = sorted(torch.randint(0, n + 1, (2,), generator=g).tolist())
            ns = [cuts[0], cuts[1] - cuts[0], n - cuts[1]]
            if all(v <= 13 for v in ns):
                break
        else:
            # Fallback: balanced split (always feasible since N_free <= 52;
            # clamp path keeps exact feasibility by construction below).
            ns = [n // 3, n // 3, n - 2 * (n // 3)]
            while max(ns) > 13:
                i = int(torch.argmax(torch.tensor(ns)))
                ns[i] -= 1
                ns[(i + 1) % 3] += 1
        k = 0
        for j in range(3):
            for _ in range(ns[j]):
                owner[b, cols[perm[k]]] = j
                k += 1
        caps[b] = torch.tensor(ns)
    # Allowed = planted owner bit + 50% random extra bits (feasible by construction).
    allowed = torch.zeros(B, n_cards, 3, dtype=torch.bool)
    for j in range(3):
        allowed[:, :, j] = (owner == j)
    extra = torch.rand(B, n_cards, 3, generator=g) < 0.5
    allowed = allowed | (extra & free.unsqueeze(-1))
    # Every free card keeps its planted bit (guaranteed above); non-free -> no bits.
    allowed = allowed & free.unsqueeze(-1)
    # Residual-capacity convention (mirrors train_belief locked cards): free =
    # popcount>=2, caps = true-owner counts over FREE cards only, so that
    # sum(caps) == N_free exactly and the planted assignment stays feasible.
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    for b in range(B):
        caps[b, 0] = ((owner[b] == 0) & free[b]).sum()
        caps[b, 1] = ((owner[b] == 1) & free[b]).sum()
        caps[b, 2] = ((owner[b] == 2) & free[b]).sum()
    dom = (
        allowed[:, :, 0].long()
        | (allowed[:, :, 1].long() << 1)
        | (allowed[:, :, 2].long() << 2)
    ).to(torch.uint8)
    return (
        logits.to(device),
        owner.to(device),
        dom.to(device),
        caps.to(device),
    )


def _real_env_batch(B: int, n_steps: int, seed: int, device: torch.device):
    """Realistic batch from gpu_env + random BeliefNetGPU logits."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gpu_env import (  # noqa: E402
        QS_INDEX as _QS,
        _EnvTables,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_play_obs_gpu,
        heuristic_pass_gpu,
        heuristic_play_gpu,
        legal_mask_gpu,
        step_gpu,
    )
    from gpu_models import BeliefNetGPU  # noqa: E402

    assert _QS == QS_INDEX
    torch.manual_seed(seed)
    tb = _EnvTables.get(device)
    pre, pdir, scores = deal_hands_gpu(B, device, rules_id=2, target_score=75)
    chosen = heuristic_pass_gpu(pre, pdir)
    state = apply_passes_gpu(pre, pdir, chosen, match_scores=scores, rules_id=2, target_score=75)
    for _ in range(n_steps):
        legal = legal_mask_gpu(state)
        step_gpu(state, heuristic_play_gpu(state, legal))
    my = state.current_actor
    b_idx = torch.arange(B, device=device)
    my_hand = state.hands[b_idx, my]
    played = state.played_ord > 0
    unseen = (~my_hand) & (~played)
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    pen_rel = state.penalty_only.gather(1, abs_of_rel)
    hsz_rel = state.hand_sizes.gather(1, abs_of_rel)
    allowed = torch.zeros(B, 52, 3, dtype=torch.bool, device=device)
    for r in (1, 2, 3):
        elig = (
            unseen
            & (hsz_rel[:, r : r + 1] > 0)
            & (~voids_rel[:, r, :][:, tb.suit_of_card])
            & (~(pen_rel[:, r : r + 1] & (~tb.is_penalty[None, :])))
        )
        allowed[:, :, r - 1] = elig
    # True owner labels from hidden hands.
    abs_opp = (my[:, None] + tb.arange4[None, 1:]) & 3
    opp_hands = state.hands.gather(1, abs_opp[:, :, None].expand(B, 3, 52))
    is_unseen = opp_hands.any(dim=1)
    true_opp = opp_hands.long().argmax(dim=1)
    owner = torch.where(is_unseen, true_opp, torch.full_like(true_opp, -1)).to(torch.long)
    dom = (
        allowed[:, :, 0].long()
        | (allowed[:, :, 1].long() << 1)
        | (allowed[:, :, 2].long() << 2)
    ).to(torch.uint8)
    dense, sparse, _, _ = encode_play_obs_gpu(state)
    net = BeliefNetGPU().to(device).eval()
    with torch.no_grad():
        logits_156 = net.forward_gpu(dense.float(), sparse.long())
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    # Feasibility assertion: every free card's true owner must be allowed.
    own_safe = owner.clamp_min(0)
    ok = allowed.gather(2, own_safe.unsqueeze(2)).squeeze(2)
    assert bool((~ok & free).sum() == 0), "true owner forbidden: env/allowed mismatch"
    return logits_156, owner, dom


def _check_close(name: str, got: float, want: float, tol: float) -> None:
    status = "OK " if abs(got - want) <= tol else "FAIL"
    print(f"  [{status}] {name}: got={got:.6f} want~{want:.6f} tol={tol}")
    assert abs(got - want) <= tol, f"{name}: {got} vs {want}"


def run_self_test(device_str: str = "cpu") -> dict:
    device = torch.device(device_str)
    print(f"== gpu_belief_dp self-test on {device} ==")
    torch.manual_seed(0)
    out: dict = {"device": str(device)}

    # ---- T1: Sinkhorn constraints on synthetic mixed capacities ----
    print("[T1] sinkhorn constraints (mixed caps, B=8)...")
    logits, owner, dom, caps = _synthetic_feasible_batch(8, 7, device)
    loss, info = sinkhorn_belief_loss_gpu(logits, owner, dom, caps=caps, num_iters=15)
    p = info["marginals"]
    allowed = _allowed_from_dom(dom).to(device)
    free = (owner >= 0) & (allowed.sum(2) >= 2)
    with torch.no_grad():
        rowsum = p.sum(2)
        _check_close("rowsum==1 on free", float(rowsum[free].sub(1).abs().max()), 0.0, 1e-5)
        _check_close("rowsum==0 off free", float(rowsum[~free].abs().max()), 0.0, 1e-6)
        _check_close("forbidden cells == 0", float(p[~allowed].abs().max()), 0.0, 1e-6)
        col = (p * free[:, :, None].float()).sum(1)
        err = float((col - caps.float()).abs().max())
        print(f"  [OK ] max|colsum-caps| = {err:.2e} (require < 1e-3)")
        assert err < 1e-3, f"capacity violation {err}"
        out["t1_max_col_err"] = err
    # grad check
    logits_r = logits.detach().requires_grad_(True)
    l2, _ = sinkhorn_belief_loss_gpu(logits_r, owner, dom, caps=caps, num_iters=12)
    l2.backward()
    g = logits_r.grad
    assert g is not None and bool(torch.isfinite(g).all()), "NaN/nonfinite grads!"
    print(f"  [OK ] backward clean; |grad|_max={float(g.detach().abs().max()):.4f} loss={float(l2.detach()):.4f}")
    out["t1_loss"] = float(l2.detach())

    # ---- T2: parity with train_belief exact DP on one bucket ----
    print("[T2] exact-DP parity vs train_belief (single bucket)...")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_belief as tb_mod  # noqa: E402

    g = torch.Generator().manual_seed(123)
    Bb, N = 4, 9
    caps_t = (3, 4, 2)
    fl = torch.randn(Bb, N, 3, generator=g) * 1.5
    al = torch.ones(Bb, N, 3, dtype=torch.bool)
    al[:, ::4, 0] = False
    al[:, 1::5, 2] = False
    own = torch.zeros(Bb, N, dtype=torch.long)
    for b in range(Bb):
        perm = torch.randperm(N, generator=g)
        js = [0] * 3 + [1] * 4 + [2] * 2
        for t, j in zip(perm.tolist(), js):
            own[b, t] = j
    dev = torch.device("cpu")
    hoisted = tb_mod.HoistedMasks(caps_t, dev)
    ref_loss = float(tb_mod.constrained_nll(fl, al, own, hoisted))
    ref_marg = tb_mod.exact_marginals(fl, al, caps_t)
    got_loss, got_logz, got_marg = exact_dp_bucket_loss(fl, al, own, caps_t)
    _check_close("joint NLL", float(got_loss), ref_loss, 1e-4)
    _check_close(
        "marginals maxabs",
        float((got_marg - ref_marg).abs().max()),
        0.0,
        1e-4,
    )
    out["t2_nll"] = float(got_loss)

    # ---- T3: bucketed exact DP on synthetic mixed batch ----
    print("[T3] bucketed exact DP (mixed caps, B=8)...")
    ex_loss, ex_info = exact_dp_belief_loss_gpu(logits, owner, dom, caps=caps)
    print(f"  [OK ] buckets={ex_info['num_buckets']} per_card={ex_info['per_card_nll']:.4f} "
          f"qs_brier={ex_info['qs_brier']:.4f} (n={ex_info['qs_n']})")
    assert ex_info["qs_n"] > 0, "expected some QS-free rows in synthetic batch"
    assert torch.isfinite(ex_loss), "exact DP loss nonfinite"
    out.update(t3_per_card=ex_info["per_card_nll"], t3_qs_brier=ex_info["qs_brier"])

    # ---- T4: sinkhorn vs exact marginals MAE ----
    print("[T4] sinkhorn-vs-exact marginal agreement...")
    with torch.no_grad():
        pe = ex_info["marginals"]
        mae = float(((p - pe).abs() * free[:, :, None].float()).sum() / max(1, int(free.sum()) * 3))
        mx = float(((p - pe).abs() * free[:, :, None].float()).max())
    print(f"  [INFO] MAE={mae:.4f} max={mx:.4f} (entropic approx of exact Gibbs)")
    assert mae < 0.10, f"sinkhorn/exact MAE too large: {mae}"
    print("  [OK ] MAE < 0.10")
    out["t4_mae"] = mae

    # ---- T5: real gpu_env states + BeliefNetGPU logits ----
    print("[T5] real gpu_env states (B=8, 10 heuristic tricks steps)...")
    rlogits, rowner, rdom = _real_env_batch(8, 10, 99, device)
    rlogits_r = rlogits.detach().requires_grad_(True)
    rloss, rinfo = sinkhorn_belief_loss_gpu(rlogits_r, rowner, rdom, num_iters=15)
    rloss.backward()
    assert bool(torch.isfinite(rlogits_r.grad).all()), "NaN grads on real states!"
    assert bool(torch.isfinite(rloss).item()), "NaN loss on real states!"
    print(f"  [OK ] loss={float(rloss):.4f} nll={float(rinfo['nll']):.4f} "
          f"qsb={float(rinfo['qs_brier']):.4f} maxcolerr={float(rinfo['max_col_err']):.2e}")
    assert float(rinfo["max_col_err"]) < 1e-3, "capacity violation on real states"
    rex_loss, rex_info = exact_dp_belief_loss_gpu(
        rlogits.detach(), rowner, rdom
    )
    with torch.no_grad():
        rfree = rinfo["free"]
        rmae = float(
            ((rinfo["marginals"] - rex_info["marginals"]).abs() * rfree[:, :, None].float()).sum()
            / max(1, int(rfree.sum()) * 3)
        )
    print(f"  [OK ] exact: per_card={rex_info['per_card_nll']:.4f} qs_brier={rex_info['qs_brier']:.4f} "
          f"(n={rex_info['qs_n']}) buckets={rex_info['num_buckets']} sink-vs-exact MAE={rmae:.4f}")
    assert rmae < 0.15, f"real-state sink/exact MAE too large: {rmae}"
    out.update(t5_loss=float(rloss), t5_per_card=rex_info["per_card_nll"],
               t5_qs_brier=rex_info["qs_brier"], t5_mae=rmae)

    # ---- T6: benchmark ----
    print("[T6] benchmark (B=512, 8 Sinkhorn + 5 Newton)...")
    blog, bown, bdom, bcaps = _synthetic_feasible_batch(512, 5, device)
    for _ in range(3):  # warmup
        sinkhorn_belief_loss_gpu(blog, bown, bdom, caps=bcaps, num_iters=15)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        sinkhorn_belief_loss_gpu(blog, bown, bdom, caps=bcaps, num_iters=15)
    if device.type == "mps":
        torch.mps.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    print(f"  [INFO] sinkhorn B=512 (8+5 iters): {ms:.2f} ms/batch ({ms/512*1e3:.1f} us/row)")
    out["t6_ms_per_512"] = ms
    # Exact DP timing on a small batch (validation use).
    blog2, bown2, bdom2, bcaps2 = _synthetic_feasible_batch(32, 6, device)
    t0 = time.perf_counter()
    for _ in range(5):
        exact_dp_belief_loss_gpu(blog2, bown2, bdom2, caps=bcaps2)
    if device.type == "mps":
        torch.mps.synchronize()
    out["t6_exact_ms_per_32"] = (time.perf_counter() - t0) / 5 * 1e3
    print(f"  [INFO] exact DP B=32: {out['t6_exact_ms_per_32']:.2f} ms/batch")
    print("== ALL SELF-TESTS PASSED ==")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = ap.parse_args()
    res = run_self_test(args.device)
    print(res)
