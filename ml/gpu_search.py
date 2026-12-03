"""100% GPU-Vectorized Gumbel MuZero Root Search + KataGo Playout Cap Randomization.

Three research results are combined into one batch-parallel, sync-light inner loop that runs on
the *same* GPU tensor environment used for self-play (`gpu_env`), so search, rollout and
training share one simulator with bit-identical rules:

1. **Gumbel MuZero policy improvement** (Danihelka et al., ICLR 2022).
   With `g ~ Gumbel(0,1)` and prior `log pi`, the Gumbel-Top-K action set
   `{a_k} = top-k(g_a + log pi_a)` is an *exact without-replacement sample* of the policy
   (Kool et al. 2019), so it needs no tree and no PUCT. Each candidate is scored by `n`
   on-policy GPU rollout worlds giving an empirical `q_hat(a)`, and the *completed* values
   `q_completed(a) = q_hat(a)` if visited else `v_mix` (the visit-weighted root value) give

       pi_improved = softmax(log pi + sigma(q_completed)),  sigma(q) = (c_visit + max_a n_a) c_scale q

   Two exact facts make this the improvement operator we distil into `PlayNet`:

   * by the Gumbel-max identity, `a* = argmax_a (g_a + log pi_a + sigma(q_completed)_a)`
     computed with the *same* `g` is an exact categorical draw from `pi_improved`
     (so the acting action and the KL target can never disagree in distribution), and
   * exponential tilting is monotone in its sharpness (`d/dc E_{pi_c}[q] = Var_{pi_c}(q) >= 0`),
     hence `E[q_completed(a*)] = E_{pi_improved}[q_completed] >= E_pi[q_completed]`:
     the searched policy's expected completed value is never below the prior's.

   Both are asserted in the self-test (legal support, tilt inequality, and the empirical
   Gumbel-max consistency `E[pi_improved(a*)] == sum_a pi_improved_a^2`).

2. **KataGo playout cap randomization** (Wu 2019). Search only a high-leverage subset
   (`p_search` random + entropy / trick-start / penalty tilt) of positions, so Expert Iteration
   targets arrive on the H100 without slowing the fast self-play loop: non-searched rows keep
   their cheap on-policy PPO targets and searched rows get sharp search targets.

3. **PIMC determinisation under exact public-information feasibility**. Opponent hands are
   re-sampled per world from a belief prior subject to exact voids / penalty-only / hand-size /
   known-passed-card constraints. The sampler enforces **Hall's condition on all 7 seat
   subsets** after every single card assignment, so every emitted world is a feasible full deal
   (a contradiction counter is surfaced instead of silently corrupting a world).

Everything below is written for zero Python loops over the batch, zero `torch.nonzero` and zero
CPU<->GPU syncs *inside the rollout*; the handful of `int(...)` conversions happen once per
search call, at the boundary where the amount of work is sized. Hearts is a synchronous 52-step
game with one `step_idx` per batch, so every world in a search batch sits at the same depth and
the rollout is one flat loop of `PlayNet` forwards.

Interfaces (duck-typed; the only import from `gpu_models` is the value-head heart mixture):
    play_net.forward_gpu(dense_208, sparse_106, tactical_24) -> (pol [N,52], val_logits [N,149])
    oracle_net(oracle_x [N,360]) -> [N,4] u01 in [0,1] for relative seats (seat 0 = viewer)
    belief_net.forward_gpu(dense_208, sparse_106) -> [N,156] hidden-owner logits

Public API
----------
    GumbelSearchConfig                 configuration (paper defaults)
    GumbelSearchResult                 a_star, pi_improved [B,52], q_hat, v_mix, ...
    PlayoutCapResult                   PCR subset + search + dense_targets()
    gumbel_root_search_gpu(...)        (1) root-parallel Gumbel search -> improved policy
    sample_determinization_gpu(...)    constraint-exact belief-weighted PIMC worlds
    value_head_expected_u01_gpu(...)   expected u01 through the 149-dim factored value head
    leverage_score_gpu(...)            KataGo PCR position-importance score
    select_search_subset_gpu(...)      (2) playout-cap subsetting (one shared root forward)
    playout_cap_subset_search_gpu(...) (2) subsetting + search -> ExIt targets
    policy_distill_kl(...)             KL distillation loss for those targets
    index_state(...) / legal_mask_as_acting(...)   GPU state plumbing helpers
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from gpu_env import (
    GPUHeartsState,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_oracle_state_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    step_gpu,
)
from gpu_models import HEART_P_NP
from gpu_utility import GPUUtilityTable

__all__ = [
    "GumbelSearchConfig",
    "GumbelSearchResult",
    "PlayoutCapResult",
    "gumbel_root_search_gpu",
    "sample_determinization_gpu",
    "value_head_expected_u01_gpu",
    "leverage_score_gpu",
    "select_search_subset_gpu",
    "playout_cap_subset_search_gpu",
    "policy_distill_kl",
    "legal_mask_as_acting",
    "index_state",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_CARDS = 52
N_VALUE_LOGITS = 149
N_OPP = 3                       # relative opponents 1..3
_N_SUBSET = 7                   # non-empty subsets of {opp 0,1,2}
_SUBSET_MASKS = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)
_LOG_ZERO = -1e9
_N_HEART_MIX = 9                # `HEART_P_NP.shape[0]`


def _heart_p(device: torch.device) -> torch.Tensor:
    """`[9,4]` residual-hearts mixture used by the 149-dim value head."""
    return torch.as_tensor(HEART_P_NP, device=device, dtype=torch.float32)


def _make_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFF_FFFF)
    return gen


def _autocast(device: torch.device, amp_dtype: Any):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)


def _gumbel(
    shape: Any, device: torch.device, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Gumbel(0,1) noise, clamped away from the `log 0` singularity (never yields NaN)."""
    u = torch.rand(tuple(shape), device=device, dtype=torch.float32, generator=generator)
    u = u.clamp_(1e-6, 1.0 - 1e-6)
    return -torch.log(-torch.log(u))


def _gumbel_like(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """`_gumbel` matching `x`'s shape and device."""
    return _gumbel(x.shape, x.device, generator)


def _masked_log_pi(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """`log softmax` over legal moves only; illegal entries become exactly `-1e9`."""
    return F.log_softmax(logits.float().masked_fill(~legal, _LOG_ZERO), dim=1)


# ---------------------------------------------------------------------------
# State plumbing (pure gathers, zero rules duplication)
# ---------------------------------------------------------------------------

_STATE_TENSOR_FIELDS = (
    "hands",
    "out_cards",
    "in_cards",
    "pass_dir",
    "match_scores",
    "played_ord",
    "played_actor",
    "voids",
    "penalty_only",
    "hand_points",
    "hearts_taken",
    "queen_captor",
    "hand_sizes",
    "opening_leader",
    "current_leader",
    "hearts_broken",
    "cur_trick_cards",
    "cur_trick_winner",
    "cur_trick_win_rank",
    "cur_trick_pts",
    "cur_trick_has_qs",
    "played_bool",
    "cur_lead_suit",
    "card_owner_abs",
)


def index_state(state: GPUHeartsState, idx: torch.Tensor) -> GPUHeartsState:
    """Gather rows `idx` (long `[N]`) out of `state` into a new `GPUHeartsState`.

    Every field is a pure `index_select` on dim 0; `step_idx` is a batch-wide Python int and is
    copied as-is, preserving the invariant that a batch is depth-synchronous.
    """
    idx = idx.to(device=state.device, dtype=torch.long)
    fields = {name: getattr(state, name).index_select(0, idx) for name in _STATE_TENSOR_FIELDS}
    return GPUHeartsState(
        batch_size=int(idx.numel()),
        device=state.device,
        rules_id=state.rules_id,
        target_score=state.target_score,
        step_idx=state.step_idx,
        **fields,
    )


class _ActingView:
    """`GPUHeartsState` facsimile whose actor is forced to `seat`.

    `legal_mask_gpu` reads only `batch_size`, `device`, `hands`, `step_idx`, `hearts_broken`,
    `cur_trick_cards`, `cur_lead_suit`, `b_idx` and the derived `current_actor` / `trick_idx` /
    `trick_len`. All of those rules are *position independent*, so re-using the canonical rules
    function through this view answers "what would `seat` be allowed to play right now?" with
    **zero duplicated rule logic**.
    """

    __slots__ = (
        "batch_size",
        "device",
        "hands",
        "hearts_broken",
        "cur_trick_cards",
        "cur_lead_suit",
        "b_idx",
        "step_idx",
        "current_actor",
        "trick_idx",
        "trick_len",
    )

    def __init__(self, state: GPUHeartsState, seat: torch.Tensor):
        self.batch_size = state.batch_size
        self.device = state.device
        self.hands = state.hands
        self.hearts_broken = state.hearts_broken
        self.cur_trick_cards = state.cur_trick_cards
        self.cur_lead_suit = state.cur_lead_suit
        self.b_idx = state.b_idx
        self.step_idx = state.step_idx
        self.trick_idx = state.trick_idx
        self.trick_len = state.trick_len
        self.current_actor = seat


def legal_mask_as_acting(state: GPUHeartsState, seat: torch.Tensor) -> torch.Tensor:
    """Exact `[N, 52]` legal mask for `seat` as if it were the seat on turn.

    `legal_mask_as_acting(state, state.current_actor)` is bit-identical to
    `legal_mask_gpu(state)` (asserted in the self-test); that equivalence is what lets the
    value-head bootstrap observe *any* seat's hand in distribution.
    """
    return legal_mask_gpu(_ActingView(state, seat))


# ---------------------------------------------------------------------------
# Config / result containers
# ---------------------------------------------------------------------------

@dataclass
class GumbelSearchConfig:
    """Every knob of the search. Defaults follow Danihelka et al. (2022)."""

    # --- action set -------------------------------------------------------
    m: int = 8
    """Gumbel-Top-K candidate budget (paper: 16 with sequential halving; K <= legal count)."""

    worlds: int = 4
    """On-policy rollout worlds (simulations) per candidate action."""

    horizon: int = 8
    """Cards played from the root, *including* the candidate move, before bootstrapping.

    `<= 0`, or any horizon that reaches the end of the hand, rolls the whole hand out and uses
    the exact terminal PlayOK75 / CardGames100 utility instead of a bootstrap value.
    """

    rollout_temp: float = 1.0
    """Temperature of the search rollout policy. `<= 0` = greedy (only useful with `worlds=1`)."""

    # --- improvement operator --------------------------------------------
    c_visit: float = 50.0
    """Paper constant `c_visit`; larger makes the operator sharper (closer to argmax)."""

    c_scale: float | None = None
    """Paper `c_scale`; `None` uses `1 / q_range` (the paper's `1 / (q_max - q_min)`)."""

    q_range: float = 1.0
    """Spread of `q` (u01 in `[0,1]` -> 1.0). Only used when `c_scale is None`."""

    improved_sharpen: float = 1.0
    """Extra multiplier on `sigma` for the *distillation target* only.

    `1.0` is paper-exact for both acting and the target; `< 1` softens the KL target while the
    acting operator stays exact.
    """

    # --- hidden information ----------------------------------------------
    determinize: str = "true"
    """`"true"` = roll out the real deal (zero cost, zero variance vs the simulator; ideal for
    self-play distillation). `"belief"` = PIMC resample every world from the belief prior under
    exact public constraints."""

    out_known: bool = True
    """Honour `state.out_cards` (the actor knows which opponent received its 3 passes)."""

    belief_temp: float = 1.0
    """Temperature applied to belief logits inside `sample_determinization_gpu`."""

    # --- value estimation -------------------------------------------------
    bootstrap: str = "auto"
    """Bootstrap value at a truncated horizon: `"auto"` (oracle if provided, else value head),
    `"oracle"` (perfect-information critic, seat-exact), `"value"` (149-dim value head on the
    target seat's canonical view) or `"none"` (flat 0.5 prior, ablations only)."""

    value_samples: int = 8
    """Monte-Carlo draws through the 149-dim outcome distribution per bootstrap value."""

    root_value: bool = True
    """Compute `v_prior` (149-dim value head) at the root. Supplies `v_mix` for rows that never
    visit a candidate (forced moves) and useful diagnostics."""

    # --- misc -------------------------------------------------------------
    target_score: int = 75
    rules_id: int = 2
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.m < 1:
            raise ValueError("m must be >= 1")
        if self.worlds < 1:
            raise ValueError("worlds must be >= 1")
        if self.value_samples < 1:
            raise ValueError("value_samples must be >= 1")
        if self.determinize not in ("true", "belief"):
            raise ValueError(f"unknown determinize mode {self.determinize!r}")
        if self.bootstrap not in ("auto", "oracle", "value", "none"):
            raise ValueError(f"unknown bootstrap mode {self.bootstrap!r}")

    def resolved_bootstrap(self, oracle_net: Any) -> str:
        if self.bootstrap == "auto":
            return "oracle" if oracle_net is not None else "value"
        if self.bootstrap == "oracle" and oracle_net is None:
            raise ValueError("bootstrap='oracle' requires an oracle_net")
        return self.bootstrap


@dataclass
class GumbelSearchResult:
    """Outputs of one root-parallel Gumbel search.

    `B` roots and `K = min(m, max legal count)` candidate columns.
    """

    action: torch.Tensor            # [B] long, improved action a* (0 on dead rows)
    pi_improved: torch.Tensor       # [B, 52] float32, legality-masked KL target (sums to 1)
    log_pi: torch.Tensor            # [B, 52] float32, prior log-policy (illegal = -1e9)
    gumbel: torch.Tensor            # [B, 52] float32, the `g` used for both selection steps
    legal: torch.Tensor             # [B, 52] bool
    cand_cards: torch.Tensor        # [B, K] long, Gumbel-Top-K candidate moves
    q_hat: torch.Tensor             # [B, K] float32, empirical Q (0.0 where unvisited)
    q_completed: torch.Tensor       # [B, K] float32, `v_mix` completion for unvisited
    visited: torch.Tensor           # [B, K] bool
    v_mix: torch.Tensor             # [B] float32, visit-weighted root value
    v_prior: torch.Tensor           # [B] float32, 149-dim value head at the root
    leverage: torch.Tensor | None = None            # [B] float32, PCR importance if computed
    stats: dict = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.action.shape[0])

    def q_of(self, action: torch.Tensor) -> torch.Tensor:
        """`q_completed` of an arbitrary action vector, `v_mix` where it was not a candidate."""
        hit = (self.cand_cards == action.unsqueeze(1)) & self.visited
        q_true = torch.where(hit, self.q_completed, torch.zeros_like(self.q_completed))
        return torch.where(hit.any(dim=1), q_true.max(dim=1).values, self.v_mix)

    def entropy(self) -> torch.Tensor:
        """Per-row entropy of `pi_improved` (diagnostic)."""
        p = self.pi_improved.clamp_min(1e-12)
        return -(p * p.log()).sum(dim=1)


@dataclass
class PlayoutCapResult:
    """Outputs of KataGo playout-cap randomization over a batch of positions."""

    selected: torch.Tensor          # [B] bool, positions that were searched
    idx: torch.Tensor               # [N] long, searched positions (indices into the batch)
    leverage: torch.Tensor          # [B] float32 in [0,1], position importance
    prob: torch.Tensor              # [B] float32, per-position search probability
    search: GumbelSearchResult | None
    stats: dict = field(default_factory=dict)

    def dense_targets(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`(pi_target [B,52], has_target [B] bool)` — buffer these beside the PPO rollout."""
        pi = torch.zeros((batch_size, N_CARDS), device=self.idx.device, dtype=torch.float32)
        has = torch.zeros((batch_size,), device=self.idx.device, dtype=torch.bool)
        if self.search is not None and int(self.idx.numel()) > 0:
            pi.index_copy_(0, self.idx, self.search.pi_improved)
            has.index_copy_(0, self.idx, torch.ones_like(self.idx, dtype=torch.bool))
        return pi, has


# ---------------------------------------------------------------------------
# (3) Belief-weighted PIMC determinisation with exact Hall feasibility
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_determinization_gpu(
    state: GPUHeartsState,
    *,
    belief_logits: torch.Tensor | None = None,
    n_worlds: int = 1,
    out_known: bool = True,
    temp: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Sample `n_worlds` feasible hidden-hand determinisations per root row.

    Each world is dealt seat-by-seat with a Gumbel-perturbed prior over cards while enforcing
    **Hall's condition on all 7 seat subsets** after every single card assignment. With an exact
    card count (`sum(hand_sizes[1:]) == #unseen`) that condition is necessary *and* sufficient
    for the remaining cards to be completable, so no world is ever left infeasible.

    Constraints honoured (all public information):
      * every opponent's exact remaining hand size,
      * suit voids (`state.voids`),
      * `penalty_only` (after trick 0 a seat that sloughed a penalty holds only penalties),
      * `out_known`: an unseen card the actor passed is held by that pass's recipient,
      * `belief_logits` `[B, 52, 3]`: belief-head logits for relative opponents 1..3.

    Args:
        state: `B` roots, all at the same `step_idx` (Hearts invariant).
        belief_logits: optional `[B, 52, 3]` logits (relative seats 1..3) weighting the deal.
        n_worlds: worlds per root; rows are returned root-major (`index = b * W + w`).
        out_known: honour the known recipients of the actor's passes.
        temp: softmax temperature on `belief_logits` (lower = sharper).
        generator: optional deterministic RNG.

    Returns:
        `(hands [B*W, 4, 52] bool, info dict)` where `info["violations"]` counts assignments
        that fell back to "any allowed card" because the constraints were inconsistent
        (always 0 for a state produced by `gpu_env`).
    """
    if n_worlds < 1:
        raise ValueError("n_worlds must be >= 1")
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    W = int(n_worlds)

    root_of = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(W)     # [N]
    st = index_state(state, root_of)
    N = st.batch_size
    rows = torch.arange(N, device=dev, dtype=torch.long)

    my = st.current_actor                                        # [N]
    my_hand = st.hands[rows, my]                                 # [N,52]
    unseen = (~my_hand) & (st.played_ord == 0)                   # [N,52]

    abs_opp = (my[:, None] + tb.arange4[None, 1:]) & 3           # [N,3]
    voids_opp = st.voids.gather(1, abs_opp[:, :, None].expand(N, N_OPP, 4))          # [N,3,4]
    pen_opp = st.penalty_only.gather(1, abs_opp)                                     # [N,3]
    sizes = st.hand_sizes.gather(1, abs_opp).float()                                 # [N,3]

    # allow[n, card, opp] -- the exact public-information feasibility matrix.
    suit_void = voids_opp.transpose(1, 2)[:, tb.suit_of_card, :]                     # [N,52,3]
    allow = (
        unseen[:, :, None]
        & (~suit_void)
        & (~(pen_opp[:, None, :] & tb.is_penalty[None, :, None]))
    )

    if out_known:
        rec = tb.recip_rel_of_dir[st.pass_dir]                       # [N] in {1,3,2,-1}
        has_rec = rec >= 0
        col = (rec - 1).clamp(0, N_OPP - 1)
        onehot_col = torch.arange(N_OPP, device=dev)[None, None, :] == col[:, None, None]
        is_out_unseen = (
            st.out_cards.gather(1, my[:, None, None].expand(N, 1, N_CARDS)).squeeze(1)
            & unseen
            & has_rec[:, None]
        )
        allow = torch.where(is_out_unseen[:, :, None], onehot_col.expand(N, N_CARDS, N_OPP), allow)

    base = (
        torch.zeros((N, N_CARDS, N_OPP), device=dev, dtype=torch.float32)
        if belief_logits is None
        else belief_logits.float().index_select(0, root_of) / max(1e-6, float(temp))
    )
    subset = torch.tensor(_SUBSET_MASKS, device=dev, dtype=torch.bool)               # [7,3]
    subset_f = subset.to(torch.float32)
    subset_4d = subset.t().reshape(1, 1, N_OPP, _N_SUBSET)                            # [1,1,3,7]

    rem = unseen.clone()                                     # [N,52] cards still to place
    rsz = sizes.clone()                                      # [N,3] remaining quota
    assigned = torch.zeros((N, N_CARDS, N_OPP), device=dev, dtype=torch.bool)
    violations = torch.zeros((N,), device=dev, dtype=torch.float32)

    for seat in range(N_OPP):
        for _ in range(int(sizes[:, seat].max().item())):
            active = rsz[:, seat] > 0                                    # [N]
            allow_rem = allow & rem[:, :, None] & active[:, None, None]
            union = (allow_rem.unsqueeze(-1) & subset_4d).any(dim=2)      # [N,52,7]
            cnt = union.sum(dim=1).float()                               # [N,7]
            need = rsz @ subset_f.t() - subset_f[:, seat][None, :] * active[:, None].float()
            hall_ok = ((cnt[:, None, :] - union.float()) >= need[:, None, :]).all(dim=-1)
            take = allow_rem[:, :, seat] & hall_ok
            feasible = take.any(dim=1)
            violations += (active & (~feasible)).float()
            # A gpu_env state always satisfies Hall (the true deal is a witness); if a caller
            # supplies contradictory constraints we keep the world legal-by-construction and
            # surface the count instead of silently corrupting it.
            take = torch.where(feasible[:, None], take, allow_rem[:, :, seat])
            prio = base[:, :, seat] + _gumbel_like(allow_rem[:, :, seat], generator)
            pick = prio.masked_fill(~take, _LOG_ZERO).argmax(dim=1)
            pick = torch.where(take.any(dim=1), pick, torch.zeros_like(pick))
            card_on = F.one_hot(pick, N_CARDS).bool() & active[:, None]   # [N,52]
            assigned[:, :, seat] |= card_on
            rem = rem & (~card_on)
            rsz[:, seat] -= active.float()

    hands_f = torch.zeros((N, 4, N_CARDS), device=dev, dtype=torch.float32)
    hands_f[rows, my] = my_hand.float()
    hands_f[rows[:, None].expand(N, N_OPP), abs_opp] = assigned.transpose(1, 2).float()

    info = {"violations": int(violations.sum().item()), "n_worlds": W}
    return hands_f > 0.5, info


# ---------------------------------------------------------------------------
# Expected utility through the 149-dim factored value head
# ---------------------------------------------------------------------------

@torch.no_grad()
def value_head_expected_u01_gpu(
    val_logits: torch.Tensor,
    octx: dict[str, torch.Tensor],
    match_scores: torch.Tensor,
    util_table: GPUUtilityTable,
    *,
    viewer: torch.Tensor | None = None,
    n_samples: int = 8,
    temp: float = 1.0,
    target_score: int = 75,
    rules_id: int = 2,
    generator: torch.Generator | None = None,
    return_stats: bool = False,
):
    """Expected PlayOK75 / CardGames100 `u01` in `[0,1]` from the 149-dim factored value head.

    The head factorises a hand outcome as

        class ~ softmax(val[:, :5])                      (0 = normal, c = moon by rel seat c-1)
        (w,q,k) ~ softmax(val[:, 5:].view(4, 4, 9))      (trick winner, Q♠ captor, heart mix)
        d ~ Multinomial(R, p_k)                          (residual hearts over the 4 seats)

    followed by the exact `GPUUtilityTable::u01_hand_outcome`. That utility is a non-linear
    function of the four final point totals, so the expectation has no closed form: we use
    stratified Monte-Carlo over `n_samples` draws of `(class, w, q, k, d)` and map every
    realised outcome back through the exact LUT. The class draw is stratified (the dominant
    variance term), so the estimator error decays as `O(1/n_samples^2)`; it is unbiased.

    Moon-realising outcomes are *not* renormalised away (as the NLL's month-exclusion term
    does) — a realised shoot-the-moon is a legitimate outcome with an exact LUT value.

    Args:
        val_logits: `[N, 149]` value logits from `PlayNetGPU.forward_gpu`.
        octx: `outcome_context_gpu(state, seat=viewer)` in *relative seat* order.
        match_scores: `[N, 4]` scores. With `viewer` they are absolute and get rotated into
            relative order; without it they must already be relative.
        util_table: `GPUUtilityTable`.
        viewer: `[N]` absolute seats the values are requested for (relative seat 0).
        n_samples: Monte-Carlo draws (1 inside a search, 16+ for reporting).
        return_stats: also return `(mean, std, p_moon)`.

    Returns:
        `[N]` float32 in `[0, 1]`, or `(mean, std, p_moon)` when `return_stats=True`.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    dev = val_logits.device
    N = int(val_logits.shape[0])
    if N == 0:
        empty = torch.zeros((0,), device=dev, dtype=torch.float32)
        return (empty, empty, empty) if return_stats else empty
    if int(val_logits.shape[1]) != N_VALUE_LOGITS:
        raise ValueError(f"expected {N_VALUE_LOGITS} value logits, got {val_logits.shape[1]}")
    S = int(n_samples)
    ar4 = torch.arange(4, device=dev, dtype=torch.long)
    eye4 = torch.eye(4, device=dev, dtype=torch.bool)

    vl = val_logits.float() / max(1e-6, float(temp))
    cls_logits = vl[:, :5]
    comp = vl[:, 5:].reshape(N, 4, 4, _N_HEART_MIX)

    h = octx["h"].float()                                    # [N,4]
    th = octx["table_hearts"].float()                        # [N]
    cand_w = octx["candidate_w"].bool()                      # [N,4]
    q_done = octx["queen_completed"].long()                  # [N] -1 or 0..3
    q_bundled = octx["queen_bundled"].bool()                 # [N]

    # Hearts after bundling the open trick onto its unique winner.
    b = h[:, None, :].expand(N, 4, 4).clone()                # [N, w, s]
    b[:, ar4, ar4] = b[:, ar4, ar4] + th[:, None]
    resid = (13.0 - b.sum(dim=2)).clamp_(0.0, 13.0)          # [N, w]

    done = q_done >= 0
    q_ok = F.one_hot(q_done.clamp(0, 3), 4).bool()[:, None, :].expand(N, 4, 4)
    q_ok = torch.where(done[:, None, None], q_ok, torch.ones_like(q_ok))
    q_ok = torch.where(q_bundled[:, None, None], eye4[None].expand(N, 4, 4), q_ok)
    cell_ok = cand_w[:, :, None] & q_ok                       # [N, w, q]

    others_clean = (h.sum(dim=1, keepdim=True) - h) <= 0.5     # [N,4]: all other seats at 0
    moon_ok = others_clean & ((th <= 0.5)[:, None] | cand_w)  # [N,4] shooter 0..3
    normal_ok = cell_ok.any(dim=2).any(dim=1)                  # [N]
    class_ok = torch.cat([normal_ok[:, None], moon_ok], dim=1)  # [N,5]
    class_ok = torch.where(class_ok.any(dim=1, keepdim=True), class_ok, torch.ones_like(class_ok))

    p_cls = torch.softmax(cls_logits.masked_fill(~class_ok, _LOG_ZERO), dim=1)   # [N,5]
    p_moon = p_cls[:, 1:].sum(dim=1)

    # Stratified categorical draws for the class (dominant variance term).
    strata = (
        torch.arange(S, device=dev, dtype=torch.float32)[None, :]
        + torch.rand((N, S), device=dev, generator=generator)
    ) / float(S)
    cls_idx = (p_cls.cumsum(dim=1)[:, None, :] < strata[:, :, None]).sum(dim=2).clamp_(0, 4)

    cell_logits = comp.masked_fill(~cell_ok[:, :, :, None], _LOG_ZERO).reshape(N, 4 * 4 * _N_HEART_MIX)
    cell = torch.multinomial(
        torch.softmax(cell_logits, dim=1), S, replacement=True, generator=generator
    )                                                                    # [N,S]
    w_idx = cell // (4 * _N_HEART_MIX)
    q_idx = (cell % (4 * _N_HEART_MIX)) // _N_HEART_MIX
    k_idx = cell % _N_HEART_MIX

    # d ~ Multinomial(resid[w], p_k) as `resid` iid seat draws (exact, NaN-free, seedable).
    p_k = _heart_p(dev)[k_idx]                                # [N,S,4]
    n_draw = resid.gather(1, w_idx)                           # [N,S]
    seat_pick = (
        p_k.clamp_min(1e-12).log()[:, :, None, :] + _gumbel((N, S, 13, 4), dev, generator)
    ).argmax(dim=-1)                                          # [N,S,13]
    draw_mask = (torch.arange(13, device=dev)[None, None, :] < n_draw[:, :, None]).float()
    d = torch.zeros((N, S, 4), device=dev, dtype=torch.float32)
    d.scatter_add_(2, seat_pick, draw_mask)

    hearts = h[:, None, :].expand(N, S, 4) + d
    hearts = hearts + (ar4[None, None, :] == w_idx[:, :, None]).float() * th[:, None, None]
    points = hearts + 13.0 * (ar4[None, None, :] == q_idx[:, :, None]).float()
    moon_points = 26.0 * (ar4[None, None, :] == (cls_idx - 1).clamp(0, 3)[:, :, None]).float()
    points = torch.where((cls_idx > 0)[:, :, None], moon_points, points)

    if viewer is not None:
        scores = match_scores.gather(1, (viewer.long()[:, None] + ar4[None, :]) & 3)
    else:
        scores = match_scores
    u = util_table.u01_hand_outcome(
        scores[:, None, :].expand(N, S, 4).reshape(N * S, 4),
        points.reshape(N * S, 4),
        target_score=target_score,
        rules_id=rules_id,
    )[:, 0].reshape(N, S)

    mean = u.mean(dim=1).clamp_(0.0, 1.0)
    if not return_stats:
        return mean
    return mean, u.std(dim=1, unbiased=False), p_moon


# ---------------------------------------------------------------------------
# On-policy GPU rollout that scores a candidate move
# ---------------------------------------------------------------------------

def _sample_actions(
    pol_logits: torch.Tensor,
    legal: torch.Tensor,
    temp: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if temp <= 0.0:
        return pol_logits.float().masked_fill(~legal, _LOG_ZERO).argmax(dim=1)
    logp = _masked_log_pi(pol_logits.float() / max(1e-6, float(temp)), legal)
    return torch.multinomial(logp.exp(), 1, replacement=True, generator=generator).squeeze(1)


@torch.no_grad()
def _rollout_utility_gpu(
    state: GPUHeartsState,
    play_net: Any,
    util_table: GPUUtilityTable,
    *,
    to_end: bool,
    steps: int,
    target_seat: torch.Tensor,
    cfg: GumbelSearchConfig,
    oracle_net: Any = None,
    generator: torch.Generator | None = None,
    amp_dtype: Any = None,
) -> torch.Tensor:
    """Score every row of `state` (already post-candidate) with `target_seat`'s u01.

    Plays `steps` further cards with the current `PlayNet` (sampled at `cfg.rollout_temp`) and
    returns the exact terminal utility when `to_end` (or when `steps` happens to exhaust the
    hand), otherwise a truncated-horizon bootstrap value (`OracleCriticGPU` or the 149-dim
    value head). `to_end` is decided by the caller because `horizon <= 0` means "roll the whole
    hand out" regardless of how many cards that is.
    """
    dev = state.device
    total = N_CARDS - int(state.step_idx)
    to_end = bool(to_end) or int(steps) >= total
    mode = cfg.resolved_bootstrap(oracle_net)
    n_play = total if to_end else max(0, int(steps))

    for _ in range(n_play):
        legal = legal_mask_gpu(state)
        dense, sparse, tac, _ = encode_play_obs_gpu(state, legal_mask=legal)
        with _autocast(dev, amp_dtype):
            pol, _ = play_net.forward_gpu(dense, sparse, tac, policy_only=True)
        step_gpu(state, _sample_actions(pol, legal, cfg.rollout_temp, generator))

    if to_end:
        u = util_table.u01_hand_outcome(
            state.match_scores,
            state.hand_points,
            target_score=cfg.target_score,
            rules_id=cfg.rules_id,
        )
        return u.gather(1, target_seat[:, None]).squeeze(1)

    if mode == "oracle":
        with _autocast(dev, amp_dtype):
            v = oracle_net(encode_oracle_state_gpu(state, seat=target_seat, util_table=util_table).float())
        return v.float()[:, 0].clamp_(0.0, 1.0)
    if mode == "value":
        legal_t = legal_mask_as_acting(state, target_seat)
        dense, sparse, tac, _ = encode_play_obs_gpu(state, seat=target_seat, legal_mask=legal_t)
        with _autocast(dev, amp_dtype):
            _, val = play_net.forward_gpu(dense, sparse, tac)
        return value_head_expected_u01_gpu(
            val,
            outcome_context_gpu(state, seat=target_seat),
            state.match_scores,
            util_table,
            viewer=target_seat,
            n_samples=cfg.value_samples,
            target_score=cfg.target_score,
            rules_id=cfg.rules_id,
            generator=generator,
        )
    return torch.full((state.batch_size,), 0.5, device=dev, dtype=torch.float32)


# ---------------------------------------------------------------------------
# (1) Root-parallel Gumbel MuZero search
# ---------------------------------------------------------------------------

def _merge_cfg(cfg: GumbelSearchConfig | None, overrides: dict[str, Any]) -> GumbelSearchConfig:
    base = cfg if cfg is not None else GumbelSearchConfig()
    if not overrides:
        return base
    unknown = set(overrides) - set(GumbelSearchConfig.__dataclass_fields__)
    if unknown:
        raise TypeError(f"unknown GumbelSearchConfig field(s): {sorted(unknown)}")
    return dataclasses.replace(base, **overrides)


def _empty_result(dev: torch.device) -> GumbelSearchResult:
    z = torch.zeros((0, N_CARDS), device=dev, dtype=torch.float32)
    one = torch.zeros((0, 1), device=dev, dtype=torch.float32)
    return GumbelSearchResult(
        action=torch.zeros((0,), device=dev, dtype=torch.long),
        pi_improved=z,
        log_pi=z,
        gumbel=z,
        legal=z.bool(),
        cand_cards=torch.zeros((0, 1), device=dev, dtype=torch.long),
        q_hat=one,
        q_completed=one,
        visited=one.bool(),
        v_mix=torch.zeros((0,), device=dev, dtype=torch.float32),
        v_prior=torch.zeros((0,), device=dev, dtype=torch.float32),
        stats={"batch": 0, "candidates": 0, "worlds": 0, "pairs": 0, "rollouts": 0},
    )


@torch.no_grad()
def gumbel_root_search_gpu(
    state: GPUHeartsState,
    play_net: Any,
    util_table: GPUUtilityTable,
    cfg: GumbelSearchConfig | None = None,
    *,
    prior: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    oracle_net: Any = None,
    belief_net: Any = None,
    amp_dtype: Any = None,
    generator: torch.Generator | None = None,
    **cfg_overrides: Any,
) -> GumbelSearchResult:
    """Gumbel-Top-K root search -> guaranteed policy-improvement (ExIt) target.

    For `B` simultaneous Hearts states this:

    1. computes the prior `log pi` (one `PlayNet` forward),
    2. samples the exact-policy Gumbel-Top-K action set from `g_a + log pi_a`,
    3. branches `|{(root, candidate)}| * worlds` *parallel worlds* on the GPU and rolls each out
       for `cfg.horizon` cards (or to the end of the hand) with the current `PlayNet`, giving
       an empirical `q_hat(a)`,
    4. returns `pi_improved = softmax(log pi + sigma(q_completed - v_mix))` and
       `a* = argmax_a (g_a + log pi_a + sigma(q_completed)_a)`.

    Rows with **<= 1 legal move** cost no rollouts at all: they are excluded from the branch set
    (which requires `legal_count > 1`), get `pi_improved` = the forced move and
    `v_mix = v_prior`. Dead rows (`step_idx == 52`) get an all-zero target and the exact
    terminal utility as `v_mix`.

    Args:
        state: `B` states, all depth-synchronous.
        play_net: `PlayNetGPU`-compatible module exposing `forward_gpu`.
        util_table: `GPUUtilityTable` for exact terminal utilities.
        cfg: `GumbelSearchConfig`; any field can also be overridden as a keyword.
        prior: pre-computed `(legal, pol_logits, val_logits)` for this exact `state`, so the
            playout-cap caller can reuse the root forward it already paid for.
        oracle_net: optional `OracleCriticGPU` for seat-exact bootstrap values.
        belief_net: optional `BeliefNetGPU`; used only when `cfg.determinize == "belief"`.
        amp_dtype: optional autocast dtype (`torch.bfloat16` on an H100).
        generator: optional deterministic RNG (Gumbel noise, rollouts, sampling).

    Returns:
        `GumbelSearchResult`.
    """
    cfg = _merge_cfg(cfg, cfg_overrides)
    dev = state.device
    B = state.batch_size
    if generator is None and cfg.seed is not None:
        generator = _make_generator(dev, cfg.seed)
    if B == 0:
        return _empty_result(dev)

    # ---- 1. Prior --------------------------------------------------------
    if prior is None:
        legal = legal_mask_gpu(state)
        dense, sparse, tac, _ = encode_play_obs_gpu(state, legal_mask=legal)
        with _autocast(dev, amp_dtype):
            pol, val_logits = play_net.forward_gpu(dense, sparse, tac)
        pol = pol.float()
        val_logits = None if val_logits is None else val_logits.float()
    else:
        legal, pol, val_logits = prior
        legal = legal.bool()
        pol = pol.float()
        val_logits = None if val_logits is None else val_logits.float()

    legal_cnt = legal.sum(dim=1)                                   # [B]
    live = legal_cnt > 0
    log_pi = _masked_log_pi(pol, legal)

    # ---- root value from the 149-dim value head --------------------------
    v_prior = torch.full((B,), 0.5, device=dev, dtype=torch.float32)
    if cfg.root_value and val_logits is not None:
        v_prior = value_head_expected_u01_gpu(
            val_logits,
            outcome_context_gpu(state),
            state.match_scores,
            util_table,
            viewer=state.current_actor,
            n_samples=cfg.value_samples,
            target_score=cfg.target_score,
            rules_id=cfg.rules_id,
            generator=generator,
        )

    dead = ~live
    n_dead = int(dead.sum().item())
    if n_dead:
        u_term = util_table.u01_hand_outcome(
            state.match_scores,
            state.hand_points,
            target_score=cfg.target_score,
            rules_id=cfg.rules_id,
        ).gather(1, state.current_actor[:, None]).squeeze(1)
        v_prior = torch.where(dead, u_term, v_prior)

    # ---- 2. Gumbel-Top-K candidate set -----------------------------------
    n_max = int(legal_cnt.max().item())
    K = max(1, min(int(cfg.m), n_max))
    gumbel = _gumbel_like(pol, generator)
    cand = (log_pi + gumbel).topk(K, dim=1).indices                        # [B,K]
    cand_valid = legal.gather(1, cand) & (legal_cnt > 1)[:, None]
    forced_card = log_pi.masked_fill(~legal, _LOG_ZERO).argmax(dim=1, keepdim=True)
    cand = torch.where(cand_valid, cand, forced_card.expand(B, K))

    q_hat = torch.zeros((B, K), device=dev, dtype=torch.float32)
    visited = torch.zeros((B, K), device=dev, dtype=torch.bool)

    det_info: dict[str, Any] = {"violations": 0}
    n_rollouts = 0
    to_end = True
    W = 1

    # ---- 3. Branch |pairs| x worlds parallel worlds ----------------------
    pair_sel = torch.nonzero(cand_valid.reshape(-1), as_tuple=False).squeeze(1)   # [P]
    P = int(pair_sel.numel())
    if P > 0:
        W = int(cfg.worlds)
        target_seat = state.current_actor
        rem_after_cand = N_CARDS - (int(state.step_idx) + 1)
        steps_after = max(0, int(cfg.horizon) - 1)
        to_end = int(cfg.horizon) <= 0 or steps_after >= rem_after_cand

        # 3a. Hidden-hand determinisation, one per world.
        if cfg.determinize == "belief":
            bel = None
            if belief_net is not None:
                dense, sparse, _, _ = encode_play_obs_gpu(state, legal_mask=legal)
                with _autocast(dev, amp_dtype):
                    bel = belief_net.forward_gpu(dense, sparse).float().view(B, N_CARDS, N_OPP)
            hands, det_info = sample_determinization_gpu(
                state,
                belief_logits=bel,
                n_worlds=W,
                out_known=cfg.out_known,
                temp=cfg.belief_temp,
                generator=generator,
            )
        else:
            hands = state.hands.repeat_interleave(W, dim=0)

        base = index_state(state, torch.arange(B, device=dev).repeat_interleave(W))  # [B*W]
        base.hands = hands.to(device=dev, dtype=torch.bool)
        base.hand_sizes = base.hands.sum(dim=2)

        # 3b. Expand to (pair, world) rows and apply the candidate move.
        root_of_pair = torch.div(pair_sel, K, rounding_mode="floor")              # [P]
        card_of_pair = cand.reshape(-1).index_select(0, pair_sel)                  # [P]
        # base rows are root-major over worlds: row = root * W + world
        row_sel = (root_of_pair[:, None] * W + torch.arange(W, device=dev)[None, :]).reshape(-1)
        exp_state = index_state(base, row_sel)                                    # [P*W]
        step_gpu(exp_state, card_of_pair.repeat_interleave(W))

        # 3c. Rollout + exact Q reduction.
        u = _rollout_utility_gpu(
            exp_state,
            play_net,
            util_table,
            to_end=to_end,
            steps=steps_after,
            target_seat=target_seat.index_select(0, root_of_pair).repeat_interleave(W),
            cfg=cfg,
            oracle_net=oracle_net,
            generator=generator,
            amp_dtype=amp_dtype,
        )                                                                          # [P*W]
        n_rollouts = int(u.numel())
        q_pair = u.view(P, W).mean(dim=1)                                          # [P]
        q_hat.view(-1).index_copy_(0, pair_sel, q_pair)
        visited.view(-1).index_copy_(0, pair_sel, torch.ones(P, device=dev, dtype=torch.bool))

    # ---- 4. Completed Q-values + improvement operator --------------------
    counts = visited.float() * float(W)                                           # [B,K]
    tot = counts.sum(dim=1)
    v_mix = torch.where(tot > 0, (q_hat * counts).sum(dim=1) / tot.clamp_min(1e-9), v_prior)
    q_completed = torch.where(visited, q_hat, v_mix[:, None])

    c_scale = cfg.c_scale if cfg.c_scale is not None else 1.0 / max(1e-6, float(cfg.q_range))
    sigma = (float(cfg.c_visit) + counts.max(dim=1).values) * c_scale             # [B]
    # `scatter_` gives no ordering guarantee for duplicate indices, and `cand` pads short rows
    # with a duplicate of a real candidate. So padded slots are redirected to an *illegal*
    # column (always available: <= 13 of 52 cards are ever legal) with a zero delta, which can
    # neither clobber a candidate nor change the target (illegal columns stay at log pi = -1e9).
    # Real candidates are distinct by construction (`topk`), so every visited candidate gets
    # exactly its sigma * (q_hat - v_mix) shift.
    harmless_col = (~legal).float().argmax(dim=1, keepdim=True).expand(B, K)
    delta_full = torch.zeros_like(log_pi)
    delta_full.scatter_(
        1,
        torch.where(visited, cand, harmless_col),
        torch.where(visited, sigma[:, None] * (q_hat - v_mix[:, None]), torch.zeros_like(q_hat)),
    )

    pi_improved = torch.softmax(log_pi + float(cfg.improved_sharpen) * delta_full, dim=1)
    pi_improved = pi_improved * live[:, None].float()

    # Acting operator (paper-exact: `sigma`, never the sharpened target).
    action = (gumbel + log_pi + delta_full).masked_fill(~legal, _LOG_ZERO).argmax(dim=1)
    action = torch.where(live, action, torch.zeros_like(action))

    stats = {
        "batch": B,
        "candidates": K,
        "worlds": W,
        "pairs": P,
        "rollouts": n_rollouts,
        "horizon": int(cfg.horizon),
        "to_end": bool(to_end),
        "determinize": cfg.determinize,
        "bootstrap": cfg.resolved_bootstrap(oracle_net),
        "det_violations": int(det_info.get("violations", 0)),
        "forced_rows": int((live & (legal_cnt == 1)).sum().item()),
        "dead_rows": n_dead,
    }
    return GumbelSearchResult(
        action=action,
        pi_improved=pi_improved,
        log_pi=log_pi,
        gumbel=gumbel,
        legal=legal,
        cand_cards=cand,
        q_hat=q_hat,
        q_completed=q_completed,
        visited=visited,
        v_mix=v_mix,
        v_prior=v_prior,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# (2) KataGo playout cap randomization
# ---------------------------------------------------------------------------

@torch.no_grad()
def leverage_score_gpu(
    state: GPUHeartsState,
    pol_logits: torch.Tensor,
    legal: torch.Tensor,
    *,
    entropy_weight: float = 2.0,
    multi_legal_weight: float = 0.5,
    trick_start_weight: float = 1.0,
    penalty_weight: float = 1.0,
) -> torch.Tensor:
    """KataGo-style position-importance score `[B]` in `[0,1]` for playout-cap selection.

    Hearts positions are not equally informative: a forced 2♣ opening teaches nothing, while a
    free lead with hearts unbroken and Q♠ live is where the hand is actually decided. The score
    mixes normalised policy entropy (where the net is unsure), multi-legal states, trick
    openings and score-carrying tricks, then min-max normalises across the batch (no sync, so it
    stays comparable within a step).
    """
    dev = state.device
    cnt = legal.sum(dim=1).float()                                      # [B]
    multi = (cnt > 1).float()

    logp = _masked_log_pi(pol_logits.float(), legal)
    p = logp.exp()
    ent = -(p * logp.clamp_min(-100.0)).sum(dim=1)                       # [B] nats
    ent_norm = ent / cnt.clamp_min(2.0).log().clamp_min(1e-6)            # [B] in [0,1]

    is_open = torch.full_like(cnt, 1.0 if state.trick_len == 0 else 0.0)
    has_pen = ((state.cur_trick_pts > 0) | state.cur_trick_has_qs).float()

    score = (
        float(entropy_weight) * ent_norm
        + float(multi_legal_weight) * multi
        + float(trick_start_weight) * is_open
        + float(penalty_weight) * has_pen
    )
    score = torch.where(cnt > 0, score, torch.zeros_like(score))
    lo = score.min()
    hi = score.max()
    return ((score - lo) / (hi - lo).clamp_min(1e-6)).clamp_(0.0, 1.0).to(dev)


@torch.no_grad()
def select_search_subset_gpu(
    state: GPUHeartsState,
    play_net: Any,
    *,
    p_search: float = 0.15,
    leverage_tilt: float = 0.5,
    eligible: torch.Tensor | None = None,
    prior: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    amp_dtype: Any = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """KataGo playout-cap subset selection sharing one root forward with the search.

    Each *eligible* position is searched independently with probability

        `p_i = clip(p_search * lift_i / mean_eligible(lift), 0, 1)`,  `lift = 1 + tilt (2 lev - 1)`

    so the expected searched fraction stays `p_search` of the eligible rows (KataGo's playout-cap
    contract) while high-leverage positions are oversampled and forced / trivial positions are
    undersampled.

    Args:
        eligible: optional `[B]` bool mask (e.g. `is_learner`, or `legal.any(-1)`); ineligible
            rows are never searched and are excluded from the probability normalisation.
        prior: optional precomputed `(legal, pol, val_logits)` from the caller's rollout step,
            avoiding a redundant full-batch `encode_play_obs_gpu` + `PlayNet` forward.

    Returns:
        dict with `legal`, `pol`, `val_logits`, `log_pi`, `leverage`, `prob`,
        `selected [B] bool` and `idx [N] long` (empty is allowed and handled by callers).
    """
    B = state.batch_size
    dev = state.device
    if prior is not None:
        legal, pol, val_logits = prior
        pol = pol.float()
        val_logits = None if val_logits is None else val_logits.float()
    else:
        legal = legal_mask_gpu(state)
        dense, sparse, tac, _ = encode_play_obs_gpu(state, legal_mask=legal)
        with _autocast(dev, amp_dtype):
            pol, val_logits = play_net.forward_gpu(dense, sparse, tac)
        pol = pol.float()
        val_logits = None if val_logits is None else val_logits.float()

    leverage = leverage_score_gpu(state, pol, legal)
    live = legal.any(dim=1) if eligible is None else (eligible.bool() & legal.any(dim=1))
    # Mean-preserving leverage tilt: E[p_i] == p_search over the eligible rows, so `p_search`
    # really is the expected searched fraction (KataGo's playout-cap contract) while
    # high-leverage rows are oversampled.
    lift = 1.0 + float(leverage_tilt) * (2.0 * leverage - 1.0)
    lift_mean = (lift * live.float()).sum() / live.float().sum().clamp_min(1.0)
    prob = (float(p_search) * lift / lift_mean.clamp_min(1e-6)).clamp_(0.0, 1.0) * live.float()
    u = torch.rand((B,), device=dev, generator=generator)
    selected = (u < prob) & live
    return {
        "legal": legal,
        "pol": pol,
        "val_logits": val_logits,
        "log_pi": _masked_log_pi(pol, legal),
        "leverage": leverage,
        "prob": prob,
        "selected": selected,
        "idx": torch.nonzero(selected, as_tuple=False).squeeze(1),
    }


@torch.no_grad()
def playout_cap_subset_search_gpu(
    state: GPUHeartsState,
    play_net: Any,
    util_table: GPUUtilityTable,
    cfg: GumbelSearchConfig | None = None,
    *,
    p_search: float = 0.15,
    leverage_tilt: float = 0.5,
    eligible: torch.Tensor | None = None,
    prior: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    oracle_net: Any = None,
    belief_net: Any = None,
    amp_dtype: Any = None,
    generator: torch.Generator | None = None,
    **cfg_overrides: Any,
) -> PlayoutCapResult:
    """KataGo playout cap randomization + Gumbel search -> ExIt targets on the H100.

    Runs the expensive Gumbel MuZero search only on the `p_search` high-leverage subset of the
    batch and returns the search policy for exactly those rows (the root forward is shared, so
    nothing is computed twice). The remaining rows keep their free on-policy PPO targets, so a
    training step can consume

        `L = L_ppo + lambda * mean_{has_target} KL(pi_improved || pi_theta)`

    without slowing the fast self-play loop: search-distillation cost is bounded by `p_search`
    no matter how far the self-play batch scales.

    Returns:
        `PlayoutCapResult`; `dense_targets(B)` gives buffer-ready `[B,52]` targets + mask.
    """
    cfg = _merge_cfg(cfg, cfg_overrides)
    dev = state.device
    B = state.batch_size
    if generator is None and cfg.seed is not None:
        generator = _make_generator(dev, cfg.seed)

    gate = select_search_subset_gpu(
        state,
        play_net,
        p_search=p_search,
        leverage_tilt=leverage_tilt,
        eligible=eligible,
        prior=prior,
        amp_dtype=amp_dtype,
        generator=generator,
    )
    idx = gate["idx"]
    N = int(idx.numel())
    sel_lev = gate["leverage"][gate["selected"]]
    stats = {
        "batch": B,
        "eligible": int((gate["prob"] > 0).sum().item()),
        "searched": N,
        "p_search": float(p_search),
        "expected_searched": float(gate["prob"].sum().item()),
        "leverage_mean_selected": float(sel_lev.mean().item()) if N else 0.0,
        "leverage_mean_all": float(gate["leverage"].mean().item()) if B else 0.0,
    }
    if N == 0:
        stats["skipped"] = True
        return PlayoutCapResult(
            selected=gate["selected"], idx=idx, leverage=gate["leverage"],
            prob=gate["prob"], search=None, stats=stats,
        )

    res = gumbel_root_search_gpu(
        index_state(state, idx),
        play_net,
        util_table,
        cfg,
        prior=(
            gate["legal"].index_select(0, idx),
            gate["pol"].index_select(0, idx),
            None if gate["val_logits"] is None else gate["val_logits"].index_select(0, idx),
        ),
        oracle_net=oracle_net,
        belief_net=belief_net,
        amp_dtype=amp_dtype,
        generator=generator,
    )
    res.leverage = sel_lev
    stats.update({f"search_{k}": v for k, v in res.stats.items()})
    return PlayoutCapResult(
        selected=gate["selected"],
        idx=idx,
        leverage=gate["leverage"],
        prob=gate["prob"],
        search=res,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Training helper: KL-distil the search policy back into PlayNet
# ---------------------------------------------------------------------------

def policy_distill_kl(
    pi_target: torch.Tensor,
    pol_logits: torch.Tensor,
    legal: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-row `KL(pi_target || pi_theta)` in nats, `[N]`, for ExIt / search distillation.

    `pi_target` is already legality-masked by the search, so this is exactly
    `-sum_a pi_target_a log pi_theta_a` up to the constant `H(pi_target)`.
    """
    if legal is not None:
        pol_logits = pol_logits.masked_fill(~legal, _LOG_ZERO)
    logp = F.softmax(pol_logits.float(), dim=1).clamp_min(1e-12).log()
    kl = -(pi_target.float() * logp).sum(dim=1)
    if weight is not None:
        kl = kl * weight.float()
    return kl


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _device() -> torch.device:
    """Self-test device; `IRONHEART_TEST_DEVICE=cpu|mps|cuda` overrides the auto-pick."""
    forced = os.environ.get("IRONHEART_TEST_DEVICE", "").strip()
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_state(B: int, dev: torch.device, step: int = 0, seed: int = 0) -> GPUHeartsState:
    """Deal `B` hands, pass by heuristic, and advance `step` cards (self-test helper)."""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    pre, pdir, ms = deal_hands_gpu(B, dev, generator=gen)
    st = apply_passes_gpu(pre, pdir, heuristic_pass_gpu(pre, pdir), ms)
    for _ in range(int(step)):
        legal = legal_mask_gpu(st)
        step_gpu(st, legal.float().masked_fill(~legal, _LOG_ZERO).argmax(dim=1))
    return st


def _play_net(dev: torch.device):
    """Warm-started (if `models/play.ihbn` exists) frozen `PlayNetGPU`."""
    from gpu_models import PlayNetGPU

    net = PlayNetGPU(arch="v2", with_aux=False).to(dev)
    wpath = _repo_root() / "models" / "play.ihbn"
    if wpath.exists():
        net.load_from_ihbn(wpath)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def _paired_duel(
    state: GPUHeartsState,
    act_a: torch.Tensor,
    act_b: torch.Tensor,
    play_net: Any,
    util_table: GPUUtilityTable,
    *,
    worlds: int,
    steps: int = 0,
) -> torch.Tensor:
    """Paired duplicate evaluation of two action vectors: `u01(a) - u01(b)` per root.

    Both actions are rolled out greedily against common worlds, so the difference is a
    low-variance estimate of the policy gap.
    """
    dev = state.device
    B = state.batch_size
    outs = []
    for act in (act_a, act_b):
        rows = torch.arange(B, device=dev).repeat_interleave(worlds)
        st = index_state(state, rows)
        step_gpu(st, act.index_select(0, rows))
        total = N_CARDS - int(st.step_idx)
        n_play = total if steps <= 0 or steps >= total else int(steps)
        for _ in range(n_play):
            legal = legal_mask_gpu(st)
            d, s, t, _ = encode_play_obs_gpu(st, legal_mask=legal)
            pol, _ = play_net.forward_gpu(d, s, t)
            step_gpu(st, _sample_actions(pol, legal, 0.0, None))
        u = util_table.u01_hand_outcome(
            st.match_scores, st.hand_points,
            target_score=state.target_score, rules_id=state.rules_id,
        ).gather(1, state.current_actor.index_select(0, rows)[:, None]).squeeze(1)
        outs.append(u.view(B, worlds).mean(dim=1))
    return outs[0] - outs[1]


@torch.no_grad()
def _fresh_q_eval(
    state: GPUHeartsState,
    cand: torch.Tensor,
    play_net: Any,
    util_table: GPUUtilityTable,
    *,
    seed: int,
    temp: float = 1.0,
) -> torch.Tensor:
    """Independent full-hand re-evaluation of every `(root, candidate)` move, `[B, K]`.

    Branches each candidate into its own world, rolls the rest of the hand out with the current
    `PlayNet` and returns the exact terminal u01 for the root actor. Used by the self-test to
    check that the search's `q_hat` really predicts terminal value (a seat-perspective or
    branch-plumbing bug would flatten the correlation).
    """
    dev = state.device
    B, K = int(cand.shape[0]), int(cand.shape[1])
    rows = torch.arange(B, device=dev).repeat_interleave(K)
    exp = index_state(state, rows)
    step_gpu(exp, cand.reshape(-1))
    gen = _make_generator(dev, seed)
    for _ in range(N_CARDS - int(exp.step_idx)):
        legal = legal_mask_gpu(exp)
        d, s, t, _ = encode_play_obs_gpu(exp, legal_mask=legal)
        pol, _ = play_net.forward_gpu(d, s, t)
        step_gpu(exp, _sample_actions(pol, legal, temp, gen))
    u = util_table.u01_hand_outcome(
        exp.match_scores, exp.hand_points,
        target_score=state.target_score, rules_id=state.rules_id,
    ).gather(1, state.current_actor.repeat_interleave(K)[:, None]).squeeze(1)
    return u.view(B, K)


def _selftest() -> None:
    import time

    torch.manual_seed(0)
    dev = _device()
    print(f"[selftest] device={dev} torch={torch.__version__}")
    util = GPUUtilityTable().to(dev)
    net = _play_net(dev)
    checks = 0

    def ok(cond: Any, msg: str) -> None:
        nonlocal checks
        assert bool(cond), msg
        checks += 1

    # ---------------- 1. legal-mask shim --------------------------------
    st = _build_state(16, dev, step=7, seed=11)
    ok(torch.equal(legal_mask_gpu(st), legal_mask_as_acting(st, st.current_actor)),
       "legal_mask_as_acting(actor) must equal legal_mask_gpu")
    for depth in (0, 1, 3, 26, 51, 52):        # every trick phase, incl. the last card
        st_d = _build_state(8, dev, step=depth, seed=101 + depth)
        ok(torch.equal(legal_mask_gpu(st_d), legal_mask_as_acting(st_d, st_d.current_actor)),
           f"legal-mask parity must hold at depth {depth}")
    rows = torch.arange(16, device=dev)
    for seat in range(4):
        m = legal_mask_as_acting(st, torch.full((16,), seat, device=dev, dtype=torch.long))
        hand = st.hands[rows, torch.full((16,), seat, device=dev, dtype=torch.long)]
        ok(bool((m & ~hand).sum() == 0), f"seat {seat}: legal mask must be a subset of the hand")
        ok(bool(m.any(dim=1).all()), f"seat {seat}: a legal move must always exist")
    print("[selftest] 1/8 legal-mask shim parity OK")

    # ---------------- 2. determinisation constraints ---------------------
    B2, W = 32, 3
    st2 = _build_state(B2, dev, step=6, seed=23)
    tb = _EnvTables.get(dev)
    hands, info = sample_determinization_gpu(st2, n_worlds=W, generator=_make_gen(dev, 1))
    root = torch.arange(B2 * W, device=dev) // W
    n_rows = torch.arange(B2 * W, device=dev)
    ok(tuple(hands.shape) == (B2 * W, 4, 52), f"determinisation shape {tuple(hands.shape)}")
    ok(info["violations"] == 0, f"worlds must be feasible (violations={info['violations']})")
    actor = st2.current_actor.index_select(0, root)
    ok(torch.equal(hands.sum(dim=2), st2.hand_sizes.index_select(0, root)),
       "worlds must preserve exact hand sizes")
    ok(bool((hands[n_rows, actor] == st2.hands[root, actor]).all()), "own hand must be kept")
    abs_opp = (actor[:, None] + tb.arange4[None, 1:]) & 3
    opp = hands.gather(1, abs_opp[:, :, None].expand(B2 * W, N_OPP, 52))
    voids = st2.voids.index_select(0, root).gather(1, abs_opp[:, :, None].expand(B2 * W, N_OPP, 4))
    ok(bool((opp & voids.gather(2, tb.suit_of_card[None, None, :].expand(B2 * W, N_OPP, 52))).sum() == 0),
       "worlds must respect declared voids")
    pen = st2.penalty_only.index_select(0, root).gather(1, abs_opp)
    ok(bool((opp & (pen[:, :, None] & tb.is_penalty[None, None, :])).sum() == 0),
       "worlds must respect penalty_only")
    # `out_known`: an unseen card the actor passed must sit in the pass recipient's hand.
    rec_rel = tb.recip_rel_of_dir[st2.pass_dir].index_select(0, root)                 # [N]
    rec_col = (rec_rel - 1).clamp(0, N_OPP - 1)
    recipient = opp.gather(1, rec_col[:, None, None].expand(B2 * W, 1, 52)).squeeze(1)
    my_out = st2.out_cards.gather(1, st2.current_actor[:, None, None].expand(B2, 1, 52)).squeeze(1)
    must = (my_out.index_select(0, root) & (st2.played_ord.index_select(0, root) == 0)
            & (rec_rel >= 0)[:, None])
    ok(int(must.sum()) > 0, "test batch must contain unseen passed cards")
    ok(bool(recipient[must].all()), "an unseen passed card must be held by its pass recipient")
    # A saturated belief prior on the true owner must reproduce the true deal exactly.
    abs_opp_b = (st2.current_actor[:, None] + tb.arange4[None, 1:]) & 3
    true_opp = st2.hands.gather(1, abs_opp_b[:, :, None].expand(B2, N_OPP, 52))
    bel = true_opp.transpose(1, 2).float() * 1e6                    # [B,52,3]
    hands_b, info_b = sample_determinization_gpu(
        st2, belief_logits=bel, n_worlds=1, generator=_make_gen(dev, 7)
    )
    got = hands_b.gather(1, abs_opp_b[:, :, None].expand(B2, N_OPP, 52))
    ok(torch.equal(got, true_opp) and info_b["violations"] == 0,
       "a saturated belief prior must reproduce the true deal")
    print("[selftest] 2/8 determinisation constraints OK")

    # ---------------- 3. value head expectation --------------------------
    st8 = _build_state(8, dev, step=20, seed=5)
    pol8, val8 = net.forward_gpu(*encode_play_obs_gpu(st8)[:3])
    v, sd, pm = value_head_expected_u01_gpu(
        val8, outcome_context_gpu(st8), st8.match_scores, util,
        viewer=st8.current_actor, n_samples=6, return_stats=True,
    )
    ok(tuple(v.shape) == (8,) and bool(torch.isfinite(v).all()), "value head expectation finite")
    ok(bool(((v >= 0) & (v <= 1)).all()), f"value head expectation in [0,1] ({v})")
    ok(bool(((sd >= 0) & (pm >= 0) & (pm <= 1)).all()), "value head stats sane")

    # (a) Degenerate exact case: one comp cell and zero residual hearts -> must equal the LUT.
    N = 6
    val_deg = torch.full((N, N_VALUE_LOGITS), -40.0, device=dev)
    val_deg[:, 0] = 40.0                       # class 0 (normal)
    val_deg[:, 5 + 0] = 40.0                   # (w=0, q=0, k=0)
    h_deg = torch.zeros((N, 4), device=dev)
    h_deg[:, 0] = 13.0
    octx_deg = {
        "h": h_deg,
        "table_hearts": torch.zeros((N,), device=dev),
        "candidate_w": torch.ones((N, 4), device=dev, dtype=torch.bool),
        "queen_completed": torch.zeros((N,), device=dev, dtype=torch.long),
        "queen_bundled": torch.zeros((N,), device=dev, dtype=torch.bool),
    }
    ms_deg = torch.zeros((N, 4), device=dev, dtype=torch.int32)
    pts_exact = torch.tensor([26.0, 0.0, 0.0, 0.0], device=dev).expand(N, 4)
    u_exact = util.u01_hand_outcome(ms_deg, pts_exact, target_score=75, rules_id=2)[:, 0]
    v_deg = value_head_expected_u01_gpu(val_deg, octx_deg, ms_deg, util, n_samples=4)
    ok(bool(torch.allclose(v_deg, u_exact, atol=1e-4)),
       f"degenerate value must be LUT-exact: {v_deg[:2].tolist()} vs {u_exact[:2].tolist()}")

    # (b) Residual-hearts Monte-Carlo vs exact enumeration (R=4 -> 35 compositions).
    R = 4
    h_mc = torch.zeros((1, 4), device=dev)
    h_mc[:, 0] = 13.0 - R
    val_mc = torch.full((1, N_VALUE_LOGITS), -40.0, device=dev)
    val_mc[:, 0] = 40.0
    val_mc[:, 5 + 0] = 40.0                    # (w=0, q=0, k=0) -> hearts uniform over seats
    octx_mc = {
        "h": h_mc,
        "table_hearts": torch.zeros((1,), device=dev),
        "candidate_w": torch.ones((1, 4), device=dev, dtype=torch.bool),
        "queen_completed": torch.zeros((1,), device=dev, dtype=torch.long),
        "queen_bundled": torch.zeros((1,), device=dev, dtype=torch.bool),
    }
    ms_mc = torch.zeros((1, 4), device=dev, dtype=torch.int32)
    comps = [[a, b, c, R - a - b - c] for a in range(R + 1) for b in range(R + 1 - a)
             for c in range(R + 1 - a - b)]
    comps_l = torch.tensor(comps, device=dev, dtype=torch.long)
    comps = comps_l.float()
    lf = torch.lgamma(torch.arange(14, device=dev, dtype=torch.float32) + 1.0)
    logw = lf[R] - lf[comps_l].sum(dim=1) + (comps * torch.log(torch.full((1, 4), 0.25, device=dev))).sum(dim=1)
    wts = logw.exp()
    wts = wts / wts.sum()
    pts_c = h_mc + comps
    pts_c[:, 0] = pts_c[:, 0] + 13.0
    u_c = util.u01_hand_outcome(
        ms_mc.expand(int(comps.shape[0]), 4), pts_c, target_score=75, rules_id=2
    )[:, 0]
    u_expect = float((wts * u_c).sum())
    reps = 64
    v_mc = value_head_expected_u01_gpu(
        val_mc.expand(reps, N_VALUE_LOGITS),
        {k: (vv.expand(reps, *vv.shape[1:]) if vv.dim() > 1 else vv.expand(reps)) for k, vv in octx_mc.items()},
        ms_mc.expand(reps, 4),
        util,
        n_samples=16,
        generator=_make_gen(dev, 3),
    )
    ok(abs(float(v_mc.mean()) - u_expect) < 0.05,
       f"MC value {float(v_mc.mean()):.4f} vs exact enumeration {u_expect:.4f}")
    print(f"[selftest] 3/8 value-head expectation OK (exact={u_expect:.4f} mc={float(v_mc.mean()):.4f})")

    # ---------------- 4. search invariants -------------------------------
    st_s = _build_state(48, dev, step=13, seed=31)
    cfg = GumbelSearchConfig(m=6, worlds=3, horizon=8, seed=1234)
    res = gumbel_root_search_gpu(st_s, net, util, cfg)
    K = int(res.cand_cards.shape[1])
    ok(bool(torch.isfinite(res.pi_improved).all()), "pi_improved finite")
    ok(bool(torch.isfinite(res.q_hat).all() and torch.isfinite(res.v_mix).all()), "Q values finite")
    live = res.legal.any(dim=1)
    sums = res.pi_improved.sum(dim=1)
    ok(bool(((sums[live] - 1.0).abs() < 2e-4).all()),
       f"pi_improved must normalise (max err {float((sums[live] - 1).abs().max()):.2e})")
    ok(bool((res.pi_improved[~live] == 0).all()), "dead rows must have an all-zero target")
    ok(int(((res.pi_improved > 1e-9) & (~res.legal)).sum()) == 0, "target support must be legal")
    ok(bool(res.legal.gather(1, res.action[:, None]).squeeze(1)[live].all()), "a* must be legal")
    ok(bool((res.q_completed.abs() <= 1.0 + 1e-6).all()), "q_completed must be a u01")
    # Exponential-tilting monotonicity: the improved policy never has a lower expected
    # completed value than the prior it was built from.
    # The improvement must land on *every* visited candidate, including the padded-duplicate
    # case (`legal_count < K`) where a naive scatter would zero a real candidate's delta.
    _cs = float(cfg.c_visit) + (res.visited.float() * float(cfg.worlds)).max(dim=1).values
    _want = float(cfg.improved_sharpen) * _cs[:, None] * (res.q_hat - res.v_mix[:, None])
    _got = (res.pi_improved.clamp_min(1e-30).log() - res.log_pi).gather(1, res.cand_cards)
    _res = (_got - _want).masked_fill(~res.visited, 0.0)          # only defined up to -log Z
    _n = res.visited.float().sum(dim=1).clamp_min(1.0)
    _dev = (_res - (_res.sum(dim=1) / _n)[:, None]).masked_fill(~res.visited, 0.0)
    ok(float(_dev.abs().max()) < 2e-3,
       "every visited candidate must receive its sigma*(q-v_mix) shift "
       f"(max deviation {float(_dev.abs().max()):.2e})")
    q_vec = torch.zeros_like(res.log_pi).scatter_(1, res.cand_cards, res.q_completed)
    pi_prior = torch.softmax(res.log_pi, dim=1)
    e_prior = (pi_prior * q_vec).sum(dim=1)
    e_imp = (res.pi_improved * q_vec).sum(dim=1)
    ok(bool((e_imp[live] >= e_prior[live] - 1e-5).all()),
       "exponential tilting must not lower E_pi[q_completed]")
    ok(res.stats["rollouts"] == res.stats["pairs"] * cfg.worlds, "rollout bookkeeping")
    # Gumbel-max identity: a* must be distributed like a categorical draw from pi_improved,
    # i.e. E[pi_improved(a*)] == sum_a pi_improved(a)^2.
    st_g = _build_state(768, dev, step=18, seed=808)
    res_g = gumbel_root_search_gpu(
        st_g, net, util, GumbelSearchConfig(m=4, worlds=1, horizon=4, seed=31, root_value=False)
    )
    pi_at = res_g.pi_improved.gather(1, res_g.action[:, None]).squeeze(1)
    sq = (res_g.pi_improved ** 2).sum(dim=1)
    ok(abs(float(pi_at.mean()) - float(sq.mean())) < 0.05,
       f"a* must be a pi_improved sample (E[pi(a*)]={float(pi_at.mean()):.4f} vs sum pi^2="
       f"{float(sq.mean()):.4f})")
    # A* is a draw from pi_improved, so its own mass must be far above the prior's average mass.
    ok(float(pi_at.mean()) > float((1.0 / res_g.legal.sum(dim=1)).mean()),
       "a* must carry more mass than a uniform legal move")

    res_b = gumbel_root_search_gpu(st_s, net, util, cfg)
    ok(torch.equal(res.action, res_b.action) and torch.equal(res.pi_improved, res_b.pi_improved),
       "a fixed seed must be reproducible")
    res_end = gumbel_root_search_gpu(st_s, net, util, cfg, horizon=0)
    ok(res_end.stats["to_end"] and bool(torch.isfinite(res_end.q_hat).all()), "to-end rollout path")
    # With greedy rollouts and one world, a to-the-end `q_hat` must equal the exact terminal
    # utility of that same rollout -- i.e. no bootstrap value ever leaks into the exact path.
    res_ex = gumbel_root_search_gpu(
        st_s, net, util,
        GumbelSearchConfig(m=4, worlds=1, horizon=0, rollout_temp=0.0, seed=3, root_value=False),
    )
    u_ref = _fresh_q_eval(st_s, res_ex.cand_cards, net, util, seed=0, temp=0.0)
    vis_ex = res_ex.visited
    ok(bool(torch.allclose(res_ex.q_hat[vis_ex], u_ref[vis_ex], atol=1e-6)),
       "a to-the-end q_hat must be the exact terminal utility (no bootstrap leakage)")
    res_bel = gumbel_root_search_gpu(
        _build_state(24, dev, step=17, seed=77), net, util, cfg,
        determinize="belief", worlds=2, horizon=6,
    )
    ok(res_bel.stats["det_violations"] == 0, "belief search must emit only feasible worlds")
    print(f"[selftest] 4/8 search invariants OK (K={K}, rollouts={res.stats['rollouts']}, "
          f"E_prior[q]={float(e_prior[live].mean()):.4f} E_improved[q]={float(e_imp[live].mean()):.4f})")

    # ---------------- 5. forced / dead rows are free ---------------------
    st0 = _build_state(64, dev, step=0, seed=3)
    ok(bool((legal_mask_gpu(st0).sum(dim=1) == 1).all()), "step 0 must be a forced move")
    res0 = gumbel_root_search_gpu(st0, net, util, GumbelSearchConfig(m=8, worlds=4, seed=5))
    ok(res0.stats["rollouts"] == 0,
       f"forced rows must cost zero rollouts (got {res0.stats['rollouts']})")
    ok(bool(res0.stats["forced_rows"] == 64), "all 64 rows are forced")
    ok(bool((res0.action == 0).all()), "the forced action is 2♣")
    ok(bool((res0.pi_improved[:, 0] > 0.999).all()), "the forced target is the one-hot 2♣")
    st_dead = _build_state(4, dev, step=52, seed=19)
    res_dead = gumbel_root_search_gpu(st_dead, net, util, GumbelSearchConfig(seed=1))
    ok(res_dead.stats["rollouts"] == 0 and res_dead.stats["dead_rows"] == 4,
       "dead rows cost zero rollouts")
    ok(bool((res_dead.pi_improved == 0).all()), "dead rows get an all-zero target")
    ok(bool(torch.isfinite(res_dead.v_mix).all()), "dead rows still report a finite value")
    print("[selftest] 5/8 forced / dead rows cost zero rollouts OK")

    # ---------------- 6. Q calibration + improvement over raw PlayNet ----
    # (a) Does `q_hat` predict the terminal outcome? Independent full-hand re-evaluation of
    # every candidate in its own world; a branch/seat/value-plumbing bug destroys this.
    st_c = _build_state(192, dev, step=9, seed=41)
    res_c = gumbel_root_search_gpu(st_c, net, util, GumbelSearchConfig(m=6, worlds=8, horizon=8, seed=7))
    q_fresh = _fresh_q_eval(st_c, res_c.cand_cards, net, util, seed=4242)
    vis = res_c.visited.reshape(-1)
    q_hat_f, q_fresh_f = res_c.q_hat.reshape(-1)[vis], q_fresh.reshape(-1)[vis]
    ok(int(vis.sum()) > 300, "calibration needs enough visited candidates")
    corr_all = float(torch.corrcoef(torch.stack([q_hat_f, q_fresh_f]))[0, 1])
    ok(corr_all > 0.5, f"q_hat must predict terminal u01 (corr={corr_all:.3f})")
    root_of = torch.arange(192, device=dev).repeat_interleave(int(res_c.cand_cards.shape[1]))[vis]
    def _centre(x):
        n = torch.zeros(192, device=dev).index_add_(0, root_of, torch.ones_like(x))
        m = torch.zeros(192, device=dev).index_add_(0, root_of, x)
        return x - (m / n.clamp_min(1.0))[root_of]
    corr_within = float(torch.corrcoef(torch.stack([_centre(q_hat_f), _centre(q_fresh_f)]))[0, 1])
    ok(corr_within > 0.0, f"q_hat must discriminate candidates within a root (r={corr_within:.3f})")
    print(f"[selftest] 6a  Q calibration: corr(q_hat, terminal u01)={corr_all:.3f} "
          f"overall, {corr_within:.3f} within-root ({int(vis.sum())} candidate worlds)")

    # (b) Paired duplicate evaluation (common worlds, greedy rollouts) of the search action a*
    # against the raw PlayNet argmax. One Hearts hand has sigma(u01) ~ 0.1, so a 192-hand
    # duplicate resolves only ~+-0.01 of policy gap: this is reported as a *diagnostic*, while
    # section 4 asserts the exact improvement identities.
    st_i = _build_state(192, dev, step=9, seed=41)
    res_i = gumbel_root_search_gpu(
        st_i, net, util, GumbelSearchConfig(m=6, worlds=3, horizon=6, seed=99)
    )
    prior_act = res_i.log_pi.masked_fill(~res_i.legal, _LOG_ZERO).argmax(dim=1)
    duel = _paired_duel(st_i, res_i.action, prior_act, net, util, worlds=1)  # greedy => 1 world
    n_diff = int((res_i.action != prior_act).sum())
    d_mean = float(duel.mean())
    d_se = float(duel.std(unbiased=True) / max(1.0, float(duel.numel()) ** 0.5))
    d_win = float((duel > 0).float().mean())
    ok(abs(d_mean) < 0.35, "duplicate-duel magnitude must be sane")
    ok(d_mean >= -0.05, f"search policy must not regress vs raw PlayNet (dU={d_mean:+.4f})")
    print(f"[selftest] 6/8 improvement duel: search - prior dU01={d_mean:+.4f} +- {d_se:.4f} "
          f"(win rate {d_win:.3f}, {n_diff}/{res_i.batch_size} rows differ, "
          f"v_prior={float(res_i.v_prior.mean()):.3f} v_mix={float(res_i.v_mix.mean()):.3f})")

    # ---------------- 7. playout cap randomization + throughput ----------
    st_p = _build_state(512, dev, step=15, seed=53)
    pcr = playout_cap_subset_search_gpu(
        st_p, net, util, GumbelSearchConfig(m=6, worlds=2, horizon=6, seed=7), p_search=0.15
    )
    n_sel = int(pcr.selected.sum())
    ok(0 < n_sel < 512, f"PCR must search a strict subset ({n_sel}/512)")
    # Mean-preserving tilt => the searched count stays inside a 4-sigma binomial band.
    ok(abs(n_sel - 0.15 * 512) <= 4.0 * (0.15 * 0.85 * 512) ** 0.5,
       f"PCR expected fraction must stay ~p_search (searched {n_sel}/512)")
    ok(int(pcr.idx.numel()) == n_sel, "PCR idx matches the selection")
    ok(pcr.stats["leverage_mean_selected"] >= pcr.stats["leverage_mean_all"] - 1e-6,
       "PCR must favour high-leverage positions")
    pi_dense, has = pcr.dense_targets(512)
    ok(int(has.sum()) == n_sel and bool((pi_dense[has].sum(dim=1) - 1).abs().max() < 2e-4),
       "dense PCR targets are buffer-ready")
    elig = torch.zeros((512,), device=dev, dtype=torch.bool)
    elig[:128] = True
    pcr_e = playout_cap_subset_search_gpu(
        st_p, net, util, GumbelSearchConfig(m=4, worlds=2, horizon=6, seed=11),
        p_search=0.5, eligible=elig,
    )
    n_e = int(pcr_e.selected.sum())
    ok(bool((pcr_e.idx < 128).all()) and 20 <= n_e <= 110,
       f"eligible mask must restrict the search ({n_e} of 128 eligible)")
    empty = playout_cap_subset_search_gpu(st_p, net, util, p_search=0.0)
    ok(int(empty.idx.numel()) == 0 and empty.search is None, "an empty PCR subset is handled")
    logits = torch.randn((n_sel, 52), device=dev)
    kls = policy_distill_kl(pcr.search.pi_improved, logits, pcr.search.legal)
    ok(bool(torch.isfinite(kls).all()) and int(kls.shape[0]) == n_sel, "distillation KL sane")

    st_t = _build_state(256, dev, step=12, seed=61)          # throughput probe
    cfg_t = GumbelSearchConfig(m=8, worlds=4, horizon=8, seed=3)
    gumbel_root_search_gpu(st_t, net, util, cfg_t)            # warm up
    t0 = time.time()
    res_t = gumbel_root_search_gpu(st_t, net, util, cfg_t)
    dt = time.time() - t0
    world_fwd = res_t.stats["rollouts"]
    print(f"[selftest] 7/8 PCR OK ({n_sel}/512 searched, leverage "
          f"{pcr.stats['leverage_mean_selected']:.3f} vs {pcr.stats['leverage_mean_all']:.3f}) | "
          f"{world_fwd} worlds x {res_t.stats['horizon']} cards in {dt * 1e3:.0f} ms "
          f"({world_fwd / max(dt, 1e-9) / 1e3:.1f}k world-rollouts/s)")

    # ---------------- 8. API surface & edge cases -----------------------
    # Keyword config overrides.
    res_kv = gumbel_root_search_gpu(st_s, net, util, m=4, worlds=2, horizon=6, seed=8)
    ok(res_kv.stats["candidates"] == 4 and res_kv.stats["worlds"] == 2, "keyword overrides apply")
    try:
        gumbel_root_search_gpu(st_s, net, util, not_a_field=1)
        ok(False, "unknown config keyword must raise")
    except TypeError:
        ok(True, "unknown config keyword raises TypeError")
    try:
        gumbel_root_search_gpu(st_s, net, util, GumbelSearchConfig(bootstrap="oracle"))
        ok(False, "bootstrap='oracle' without an oracle must raise")
    except ValueError:
        ok(True, "bootstrap='oracle' without a critic raises ValueError")
    # Perfect-information OracleCritic bootstrap (plumbing only; weights are random here).
    from gpu_models import OracleCriticGPU

    oracle = OracleCriticGPU().to(dev).eval()
    res_orc = gumbel_root_search_gpu(st_s, net, util, m=4, worlds=2, horizon=6, seed=8, oracle_net=oracle)
    ok(res_orc.stats["bootstrap"] == "oracle" and bool(torch.isfinite(res_orc.q_hat).all()),
       "oracle bootstrap path")
    ok(bool(((res_orc.q_hat >= 0) & (res_orc.q_hat <= 1)).all()), "oracle-bootstrapped Q in [0,1]")
    # Empty batch.
    empty_batch = index_state(st_s, torch.zeros((0,), device=dev, dtype=torch.long))
    res_e = gumbel_root_search_gpu(empty_batch, net, util)
    ok(res_e.batch_size == 0 and int(res_e.pi_improved.numel()) == 0,
       "an empty batch must return an empty result")
    # index_state / q_of plumbing.
    perm = torch.randperm(48, device=dev)[:8]
    sub = index_state(st_s, perm)
    ok(torch.equal(sub.hands, st_s.hands.index_select(0, perm))
       and torch.equal(sub.hand_points, st_s.hand_points.index_select(0, perm))
       and sub.step_idx == st_s.step_idx, "index_state gathers every field")
    q_at = res.q_of(res.action)
    ok(bool(torch.isfinite(q_at).all()) and bool((q_at - res.v_mix).abs().max() <= 1.0),
       "q_of must return visited Q or v_mix")
    # bootstrap="none" (flat 0.5) makes every q_hat equal -> the operator must collapse to the
    # prior and a* must be the plain Gumbel-Top-1 action.
    r_none = gumbel_root_search_gpu(
        st_s, net, util, GumbelSearchConfig(m=4, worlds=1, horizon=4, bootstrap="none", seed=6)
    )
    ok(bool(torch.allclose(r_none.pi_improved, torch.softmax(r_none.log_pi, dim=1), atol=1e-6)),
       "a flat bootstrap value must leave pi_improved equal to the prior")
    top1 = (r_none.log_pi + r_none.gumbel).masked_fill(~r_none.legal, _LOG_ZERO).argmax(dim=1)
    ok(bool((r_none.action == top1).all()), "a flat bootstrap must select the Gumbel-Top-1 action")
    # Sharpen / c_scale knobs stay numerically clean.
    for kw in ({"improved_sharpen": 0.1}, {"c_scale": 0.05}, {"c_visit": 1.0}, {"q_range": 2.0}):
        r_kw = gumbel_root_search_gpu(st_s, net, util, m=4, worlds=1, horizon=4, seed=4, **kw)
        ok(bool(torch.isfinite(r_kw.pi_improved).all())
           and bool(((r_kw.pi_improved.sum(dim=1)[r_kw.legal.any(1)] - 1).abs() < 2e-4).all()),
           f"config override {kw} keeps a valid distribution")
    print("[selftest] 8/8 API surface & edge cases OK")

    print(f"[selftest] ALL {checks} CHECKS PASSED on {dev}")


def _make_gen(dev: torch.device, seed: int | None) -> torch.Generator | None:
    return _make_generator(dev, seed)


if __name__ == "__main__":
    _selftest()
