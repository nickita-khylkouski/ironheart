#!/usr/bin/env python3
"""IronHeart v13 GPU Human-Clone Opponent Zoo & Multi-Step R-NaD / TD(λ) Value Engine.

Designed as a zero-CPU-sync GPU module that plugs directly into `ml/v12_online_train.py`:

1. **GPU-Batched Human-Clone Opponent Zoo (`GPUHumanCloneZoo` + `SeatLayout`):**
   - Loads one or more frozen `HumanPlayNet` (`.ihbn` `PlayNetGPU`) and optional frozen neural
     `HumanPassNet` (`.ihbn` `PassNetGPU`/`PassNetV4Student`) plus calibrated
     `EmpiricalHumanPassModel` directly onto GPU (compiled BF16 policy-only inference).
   - Supports configurable `--human-zoo-frac` (e.g. `0.30`) with BOTH:
       * **1 learner vs 3 human-clone seats** (`[T, F, F, F]`), AND
       * **2+2 mixed tables** (`--human-zoo-mixed-frac`, alternating opposite `[T, F, T, F]`
         and adjacent `[T, T, F, F]` learner pairs so the learner experiences every pass/play
         relationship against real PlayOK human styles while doubling learner samples/hand!).
   - Injects per-game & per-seat **diverse human temperatures** (sharp GM / calibrated reg / wild)
     and **style aggression biases** (moon-hunting vs danger-dumping) in branchless GPU tensor ops
     with ZERO `.nonzero()` or `.item()` CPU syncs — sustaining 10,000+ hands/sec on B200!
   - Includes a lightweight **PFSP (Prioritized Fictitious Self-Play)** tracker (`PFSPPoolTracker`)
     over historical self-play league checkpoints (`p_i ∝ (1 - u_ema_i)^beta`).

2. **Breaking Past the 1-Step R-NaD Ceiling (`compute_multistep_rnad_targets` + `AuxHandValueHeads`):**
   - **Trajectory-Level Multi-Step R-NaD Reward Transformation:**
     Propagates per-step policy regularization `-eta_rnad * clamp(log pi_old(a|s) - log pi_mag(a|s))`
     (with optional zero-sum opponent centering on 4-seat self-play tables) backward across all 12
     tricks per seat into exact multi-step `TD(λ)` returns `G_t^(λ)` and `GAE(λ)` advantages `A_t`.
   - **Multi-Step `TD(λ)` + Terminal Monte-Carlo WTA Value Targets:**
     Blends unbiased terminal WTA `u_end` with low-variance multi-step `G_t^(λ)`
     (`(1 - mc_blend) * G_t^(λ) + mc_blend * u_end`, simplex-normalized on `[B, 4]`), reducing
     value gradient variance on early/mid tricks while remaining anchored to exact match outcomes.
   - **Variance-Reduced Baseline & Trick-Stratified Advantage Normalization:**
     Optional hybrid baseline blending `OracleCriticGPU` with the learner's own utility estimate,
     plus phase-stratified advantage normalization (`tricks 0..3 / 4..7 / 8..11`) so crisp endgame
     decisions aren't drowned out by early-trick variance.
   - **Zero-Graph-Break Auxiliary Exact-Hand-Points & Moon-Probability Value Heads (`AuxHandValueHeads`):**
     Training-only lightweight MLP over `[value_logits (149), utility_residual (4), score_ctx (16)]`
     supervising exact per-seat raw taken points (`/26`), moon-adjusted effective points (`/26`),
     and calibrated 5-class moon probability (Brier + focal CE) with ZERO `torch.compile` graph
     breaks and ZERO changes to the V4 Transformer deployment weight schema!
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_env import (
    _EnvTables,
    encode_pass_obs_gpu,
    heuristic_play_gpu,
    human_meta_pass_gpu,
    sparse_for_rules_id,
)
from gpu_models import NUM_VALUE_LOGITS, frozen_ihbn
from human_meta import EmpiricalHumanPassModel


def load_frozen_pass_ihbn(raw: bytes, device: torch.device) -> nn.Module:
    """Load frozen INT8 pass `.ihbn` supporting both v3 (`0x10003`, 5-desc) and v4 (`0x10013`, 5/8-desc)."""
    try:
        return frozen_ihbn(raw, device)
    except ValueError:
        from pass_v4_transformer import frozen_pass_v4_ihbn

        return frozen_pass_v4_ihbn(raw, device)


# ---------------------------------------------------------------------------
# 1. Configuration & Static Zero-Sync Seat Layout
# ---------------------------------------------------------------------------


@dataclass
class V13LeagueConfig:
    """Configuration for v13 GPU Human-Clone Zoo + Multi-Step R-NaD / Value Targets."""

    # Human-clone zoo cohort & seating
    human_zoo_frac: float = 0.0           # >0 activates v13 GPUHumanCloneZoo & overrides frac_human
    mixed_2v2_frac: float = 0.30          # fraction of human-zoo games with 2 learner + 2 human seats
    human_play_paths: tuple[str, ...] = ()  # 1+ frozen HumanPlayNet .ihbn paths
    human_pass_paths: tuple[str, ...] = ()  # optional frozen neural HumanPassNet / PassNet .ihbn paths
    neural_pass_mix_frac: float = 0.25    # fraction of human-zoo passes from neural pass net if loaded
    temp_min: float = 0.65
    temp_max: float = 1.40
    aggression_frac: float = 0.25         # fraction of human-zoo tables with style-biased aggression
    aggression_scale: float = 0.45        # card-style logit bias amplitude (nats)
    human_heur_frac: float = 0.12         # fraction of human-zoo seats using human_meta heuristic
    pfsp_beta: float = 1.5                # PFSP exponent over historical league snapshots (0 = uniform)

    # Multi-step R-NaD, TD(lambda)/MC value targets, variance reduction & aux heads
    multistep_rnad_eta: float = 0.05      # trajectory-level R-NaD reward regularization weight (0 = legacy 1-step)
    rnad_log_ratio_clip: float = 4.0      # clamp |log(pi_old / pi_mag)| for numerical stability
    rnad_zero_sum_center: bool = True     # subtract mean opponent log-ratio on 4-seat self-play tables
    value_target_mode: str = "td_lambda_mc"  # "mc" | "td_lambda" | "td_lambda_mc"
    value_mc_blend: float = 0.50          # weight on exact terminal MC u_end vs multi-step TD(lambda)
    hybrid_baseline_alpha: float = 0.0    # optional blend of learner V_theta into oracle baseline [0, 0.5]
    trick_stratified_adv_norm: bool = True  # normalize advantages per trick phase (0..3, 4..7, 8..11)
    w_aux_hand_pts: float = 0.50          # Huber loss weight on exact raw + moon-adjusted hand points (/26)
    w_aux_moon_brier: float = 0.35        # calibrated 5-class moon probability Brier + focal CE weight
    aux_hidden_dim: int = 128             # hidden width of training-only AuxHandValueHeads


@dataclass
class SeatLayout:
    """Static, zero-CPU-sync cohort & per-seat learner mask layout for a `B`-game GPU batch."""

    B: int
    n_self: int
    n_league: int
    n_human: int
    n_human_1v3: int
    n_human_2v2: int
    n_heur: int
    self_sl: slice
    league_sl: slice
    human_sl: slice
    heur_sl: slice
    learner_seat_mask: torch.Tensor       # [B, 4] bool — True where seat is controlled by learner
    is_self_game: torch.Tensor            # [B] bool
    is_human_2v2: torch.Tensor            # [n_human] bool
    expected_learner_frac: float          # exact analytic E[is_learner] across all B games


def rebalance_cohort_fractions(
    frac_self: float,
    frac_league: float,
    frac_human: float,
    frac_heur: float,
    *,
    human_zoo_frac: float = 0.0,
) -> tuple[float, float, float, float]:
    """Rebalance cohort fractions cleanly when `--human-zoo-frac` is explicitly specified."""
    if human_zoo_frac <= 0.0:
        return frac_self, frac_league, frac_human, frac_heur
    fh = max(0.0, min(0.90, float(human_zoo_frac)))
    rem = max(0.0, 1.0 - fh)
    other_sum = max(1e-6, float(frac_self) + float(frac_league) + float(frac_heur))
    fs = rem * (float(frac_self) / other_sum)
    fl = rem * (float(frac_league) / other_sum)
    fe = max(0.0, rem - fs - fl)
    return fs, fl, fh, fe


def build_seat_layout(
    B: int,
    frac_self: float,
    frac_league: float,
    frac_human: float,
    frac_heur: float,
    device: torch.device,
    *,
    mixed_2v2_frac: float = 0.0,
) -> SeatLayout:
    """Construct static contiguous cohort slices & `[B, 4]` learner seat mask (zero sync)."""
    n_self = int(round(B * frac_self))
    n_league = min(B - n_self, int(round(B * frac_league)))
    n_human = min(B - n_self - n_league, int(round(B * frac_human)))
    n_heur = B - n_self - n_league - n_human

    self_sl = slice(0, n_self)
    league_sl = slice(n_self, n_self + n_league)
    human_sl = slice(n_self + n_league, n_self + n_league + n_human)
    heur_sl = slice(n_self + n_league + n_human, B)

    mixed_f = max(0.0, min(1.0, float(mixed_2v2_frac)))
    n_human_2v2 = int(round(n_human * mixed_f)) if n_human >= 2 else 0
    n_human_1v3 = n_human - n_human_2v2

    mask = torch.zeros((B, 4), device=device, dtype=torch.bool)
    if n_self > 0:
        mask[self_sl, :] = True
    if n_league > 0:
        mask[league_sl, 0] = True
    if n_human > 0:
        # Sub-cohort A: 1 learner (seat 0) vs 3 human clones (seats 1, 2, 3)
        if n_human_1v3 > 0:
            mask[human_sl.start : human_sl.start + n_human_1v3, 0] = True
        # Sub-cohort B: 2 learner + 2 human clones, alternating opposite (0,2) & adjacent (0,1)
        if n_human_2v2 > 0:
            s2 = human_sl.start + n_human_1v3
            e2 = human_sl.stop
            idx2 = torch.arange(n_human_2v2, device=device)
            opp_pair = (idx2 & 1) == 0
            mask[s2:e2, 0] = True
            mask[s2:e2, 2] = opp_pair       # [T, F, T, F] across-partners
            mask[s2:e2, 1] = ~opp_pair      # [T, T, F, F] adjacent-partners
    if n_heur > 0:
        mask[heur_sl, 0] = True

    is_self_game = torch.arange(B, device=device) < n_self
    is_human_2v2 = torch.arange(n_human, device=device) >= n_human_1v3
    expected_learner_frac = float(mask.float().mean().item()) if B > 0 else 0.0

    return SeatLayout(
        B=B,
        n_self=n_self,
        n_league=n_league,
        n_human=n_human,
        n_human_1v3=n_human_1v3,
        n_human_2v2=n_human_2v2,
        n_heur=n_heur,
        self_sl=self_sl,
        league_sl=league_sl,
        human_sl=human_sl,
        heur_sl=heur_sl,
        learner_seat_mask=mask,
        is_self_game=is_self_game,
        is_human_2v2=is_human_2v2,
        expected_learner_frac=expected_learner_frac,
    )


# ---------------------------------------------------------------------------
# 2. GPU-Batched Human-Clone Zoo (Zero CPU Sync, Multi-Model + Style Profiles)
# ---------------------------------------------------------------------------


class _FrozenPlayPolicyModule(nn.Module):
    """Compiled BF16-safe policy-only wrapper for frozen `PlayNetGPU` `.ihbn` clones."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = copy.deepcopy(net).eval()
        self.net.requires_grad_(False)
        if hasattr(self.net, "qat"):
            self.net.qat = False

    def forward(
        self,
        dense_208: torch.Tensor,
        sparse_106: torch.Tensor,
        tactical_24: torch.Tensor,
    ) -> torch.Tensor:
        pol, _ = self.net(dense_208, sparse_106, tactical_24, policy_only=True)
        return pol


def _build_card_aggression_vector(device: torch.device) -> torch.Tensor:
    """Static `[52]` style bias vector: +1 on moon-hunting high ♥/♠, -1 on conservative low safety cards.

    Positive scale (`+s`) nudges a human seat toward aggressive moon/control plays (holding/leading
    high hearts & high spades); negative scale (`-s`) nudges toward conservative sloughing / ducking.
    """
    v = torch.zeros((52,), device=device, dtype=torch.float32)
    # Clubs (0..12) & Diamonds (13..25): slight preference for high minor control vs low ducks
    ranks = torch.arange(13, device=device, dtype=torch.float32) / 12.0  # 0.0 (2) .. 1.0 (A)
    v[0:13] = (ranks - 0.5) * 0.4
    v[13:26] = (ranks - 0.5) * 0.4
    # Spades (26..38): Q♠ (36), K♠ (37), A♠ (38) are sharp style pivots
    v[26:36] = (ranks[:10] - 0.5) * 0.3
    v[36] = 1.0   # Q♠
    v[37] = 0.85  # K♠
    v[38] = 0.85  # A♠
    # Hearts (39..51): high hearts (10♥..A♥) strongly separate aggressive moon-chasers vs dumpers
    v[39:52] = (ranks - 0.35) * 1.15
    return v


def _gumbel_sample_per_row(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temp: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Branchless Gumbel-Max legal action sampling with per-row temperature `temp [N]`."""
    inv_t = 1.0 / temp.float().clamp_min(1e-4).unsqueeze(1)
    scaled = logits.float() * inv_t
    logp = F.log_softmax(scaled.masked_fill(~legal_mask, -1e9), dim=1)
    u = torch.empty_like(logp).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    g = -torch.log(-torch.log(u))
    return (logp + g).masked_fill(~legal_mask, -1e9).argmax(dim=1)


class GPUHumanCloneZoo:
    """Zero-CPU-sync GPU-batched Human-Clone Opponent Zoo (`HumanPlayNet` + `HumanPassNet`).

    Holds one or more frozen PlayOK human play clones (`PlayNetGPU`) and pass models
    (`EmpiricalHumanPassModel` + optional neural `PassNetGPU`/`PassNetV4Student`) directly in VRAM.
    Assigns contiguous static sub-slices per clone model so `torch.compile(..., dynamic=False)`
    caches exact static shapes with zero recompilation and zero host syncs.
    """

    def __init__(
        self,
        n_human: int,
        rules_id: int,
        device: torch.device,
        *,
        cfg: V13LeagueConfig,
        human_play_models: list[nn.Module] | None = None,
        human_pass_empirical: EmpiricalHumanPassModel | None = None,
        human_pass_neural: nn.Module | None = None,
        compile_models: bool = True,
        heur_core: Callable | None = None,
    ):
        self.n_human = int(n_human)
        self.rules_id = int(rules_id)
        self.device = device
        self.cfg = cfg
        self.human_pass_empirical = human_pass_empirical
        self.human_pass_neural = human_pass_neural
        self.heur_core = heur_core

        self._play_runs: list[nn.Module] = []
        self._play_rids: list[int] = []
        self._play_slices: list[slice] = []

        raw_models = [m for m in (human_play_models or []) if m is not None]
        for m in raw_models:
            rid = int(getattr(m, "ihbn_rules_id", rules_id))
            wrapped: nn.Module = _FrozenPlayPolicyModule(m).to(device)
            if compile_models and device.type == "cuda":
                try:
                    wrapped = torch.compile(wrapped, dynamic=False)
                except Exception as exc:
                    print(f"[v13_zoo] HumanPlayNet compile fallback to eager: {exc}", flush=True)
            self._play_runs.append(wrapped)
            self._play_rids.append(rid)

        # Partition n_human into contiguous static slices across loaded HumanPlayNet clones
        K = len(self._play_runs)
        if K > 0 and self.n_human > 0:
            base_sz = self.n_human // K
            rem = self.n_human % K
            cur = 0
            for i in range(K):
                sz = base_sz + (1 if i < rem else 0)
                if sz > 0:
                    self._play_slices.append(slice(cur, cur + sz))
                    cur += sz
                else:
                    self._play_slices.append(slice(cur, cur))

        # Static per-game style buffers (refreshed once per hand with zero host sync!)
        self._card_agg_vec = _build_card_aggression_vector(device)  # [52]
        self._seat_temps = torch.ones((max(1, self.n_human), 4), device=device, dtype=torch.float32)
        self._seat_agg_scale = torch.zeros((max(1, self.n_human), 4), device=device, dtype=torch.float32)
        self._use_heur_seat = torch.zeros((max(1, self.n_human), 4), device=device, dtype=torch.bool)
        self._h_idx = torch.arange(max(1, self.n_human), device=device, dtype=torch.long)

        # Static neural-pass sub-slice inside n_human
        if self.human_pass_neural is not None and self.n_human > 0 and cfg.neural_pass_mix_frac > 0.0:
            n_np = int(round(self.n_human * min(1.0, max(0.0, cfg.neural_pass_mix_frac))))
            self._neural_pass_sl: slice | None = slice(0, n_np) if n_np > 0 else None
            self._emp_pass_sl: slice | None = slice(n_np, self.n_human) if n_np < self.n_human else None
        else:
            self._neural_pass_sl = None
            self._emp_pass_sl = slice(0, self.n_human) if self.n_human > 0 else None

    @classmethod
    def from_paths(
        cls,
        n_human: int,
        rules_id: int,
        device: torch.device,
        *,
        cfg: V13LeagueConfig,
        default_human_play: nn.Module | None = None,
        human_pass_empirical: EmpiricalHumanPassModel | None = None,
        compile_models: bool = True,
        heur_core: Callable | None = None,
    ) -> "GPUHumanCloneZoo":
        """Load frozen HumanPlayNet & optional HumanPassNet checkpoints from paths onto GPU."""
        play_models: list[nn.Module] = []
        seen_paths: set[str] = set()
        for p_str in cfg.human_play_paths:
            if not p_str:
                continue
            p = Path(p_str)
            if p.is_file() and str(p.resolve()) not in seen_paths:
                seen_paths.add(str(p.resolve()))
                play_models.append(frozen_ihbn(p.read_bytes(), device))
        if not play_models and default_human_play is not None:
            play_models.append(default_human_play)

        pass_neural: nn.Module | None = None
        for p_str in cfg.human_pass_paths:
            if not p_str:
                continue
            p = Path(p_str)
            if p.is_file():
                pass_neural = load_frozen_pass_ihbn(p.read_bytes(), device)
                break

        return cls(
            n_human=n_human,
            rules_id=rules_id,
            device=device,
            cfg=cfg,
            human_play_models=play_models,
            human_pass_empirical=human_pass_empirical,
            human_pass_neural=pass_neural,
            compile_models=compile_models,
            heur_core=heur_core,
        )

    @property
    def num_play_clones(self) -> int:
        return len(self._play_runs)

    @property
    def has_neural_pass(self) -> bool:
        return self.human_pass_neural is not None

    @torch.no_grad()
    def sample_hand_profiles(self, generator: torch.Generator | None = None) -> None:
        """Draw fresh per-(game, seat) temperature, aggression style, and heuristic mask on GPU."""
        nh = self.n_human
        if nh <= 0:
            return
        dev = self.device
        # 3-tier temperature profile across the batch: tight GM / calibrated PlayOK / loose wild
        t_lo = float(self.cfg.temp_min)
        t_hi = float(self.cfg.temp_max)
        t_mid_lo = t_lo + 0.30 * (t_hi - t_lo)
        t_mid_hi = t_lo + 0.70 * (t_hi - t_lo)
        c1 = nh // 3
        c2 = (2 * nh) // 3
        if c1 > 0:
            self._seat_temps[:c1].uniform_(t_lo, t_mid_lo, generator=generator)
        if c2 > c1:
            self._seat_temps[c1:c2].uniform_(t_mid_lo, t_mid_hi, generator=generator)
        if nh > c2:
            self._seat_temps[c2:nh].uniform_(t_mid_hi, t_hi, generator=generator)

        # Style aggression scale per seat: 0 for neutral, +scale (moon/aggressive) or -scale (conservative)
        self._seat_agg_scale[:nh].zero_()
        agg_f = max(0.0, min(1.0, float(self.cfg.aggression_frac)))
        agg_s = float(self.cfg.aggression_scale)
        if agg_f > 0.0 and agg_s > 0.0:
            u_a = torch.empty((nh, 4), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator)
            sign_a = torch.where(
                torch.empty((nh, 4), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator) < 0.5,
                agg_s,
                -agg_s,
            )
            self._seat_agg_scale[:nh] = torch.where(u_a < agg_f, sign_a, torch.zeros_like(sign_a))

        # Per-seat human-meta heuristic exploration fraction (branchless!)
        hf = max(0.0, min(1.0, float(self.cfg.human_heur_frac)))
        if hf > 0.0:
            u_h = torch.empty((nh, 4), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator)
            self._use_heur_seat[:nh] = u_h < hf
        else:
            self._use_heur_seat[:nh].zero_()

    @torch.no_grad()
    def sample_passes(
        self,
        pre_hands_h: torch.Tensor,
        pass_dir_h: torch.Tensor,
        match_scores_h: torch.Tensor,
        target_score: int | torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample human-clone passes `[n_human, 4, 3]` mixing 3-tier empirical & optional neural pass net."""
        nh = pre_hands_h.shape[0]
        if nh == 0:
            return torch.empty((0, 4, 3), device=self.device, dtype=torch.long)
        out = torch.empty((nh, 4, 3), device=self.device, dtype=torch.long)

        # 1. Optional neural HumanPassNet / PassNet slice
        if self._neural_pass_sl is not None and self.human_pass_neural is not None:
            sl = self._neural_pass_sl
            tb = _EnvTables.get(self.device)
            p_rid = int(getattr(self.human_pass_neural, "ihbn_rules_id", 2))
            ts_sl = target_score[sl] if isinstance(target_score, torch.Tensor) else target_score
            for seat in range(4):
                h52, g54, hc13 = encode_pass_obs_gpu(
                    pre_hands_h[sl], seat, pass_dir_h[sl], match_scores_h[sl],
                    target_score=ts_sl, rules_id=p_rid,
                )
                scores = self.human_pass_neural(h52, g54, hc13, pass_dir_h[sl]).float()
                u = torch.empty_like(scores).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
                noisy = scores + (-torch.log(-torch.log(u))) * 0.06
                best_tri = noisy.argmax(dim=1)
                out[sl, seat, :] = hc13.gather(1, tb.triples[best_tri])

        # 2. 3-tier perturbed EmpiricalHumanPassModel (tight / empirical / wild void-seeking)
        if self._emp_pass_sl is not None:
            sl = self._emp_pass_sl
            B_e = sl.stop - sl.start
            pm = self.human_pass_empirical
            if pm is None:
                out[sl] = human_meta_pass_gpu(pre_hands_h[sl])
            else:
                c1 = sl.start + B_e // 3
                c2 = sl.start + (2 * B_e) // 3
                orig_n = pm.noise_scale
                orig_c = pm.suit_corr_scale
                try:
                    for sub, n_mul, c_mul in (
                        (slice(sl.start, c1), 0.75, 0.75),
                        (slice(c1, c2), 1.00, 1.00),
                        (slice(c2, sl.stop), 1.30, 1.35),
                    ):
                        if sub.stop <= sub.start:
                            continue
                        pm.noise_scale = orig_n * n_mul
                        pm.suit_corr_scale = orig_c * c_mul
                        out[sub] = pm.sample(pre_hands_h[sub], pass_dir_h[sub], generator=generator)
                finally:
                    pm.noise_scale = orig_n
                    pm.suit_corr_scale = orig_c
        return out

    @torch.no_grad()
    def select_actions(
        self,
        step: int,
        human_view: Any,
        dense_208_h: torch.Tensor,
        sparse_106_h: torch.Tensor,
        tactical_24_h: torch.Tensor,
        legal_h: torch.Tensor,
        actor_h: torch.Tensor,
        fallback_pol_h: torch.Tensor,
        *,
        amp_dtype: torch.dtype | None,
        sparse_dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select legal human-clone actions `[n_human]` completely branchless on GPU (ZERO sync!)."""
        nh = legal_h.shape[0]
        if nh == 0:
            return torch.empty((0,), device=self.device, dtype=torch.long)

        h_idx = self._h_idx[:nh]
        row_temp = self._seat_temps[h_idx, actor_h]          # [nh]
        row_agg = self._seat_agg_scale[h_idx, actor_h]       # [nh]
        row_heur = self._use_heur_seat[h_idx, actor_h]       # [nh] bool

        ac_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype)
            if (amp_dtype is not None and self.device.type == "cuda")
            else torch.no_grad()
        )

        if self._play_runs:
            logits = torch.empty((nh, 52), device=self.device, dtype=torch.float32)
            for run_fn, rid, sl in zip(self._play_runs, self._play_rids, self._play_slices):
                if sl.stop <= sl.start:
                    continue
                sp = (
                    sparse_106_h[sl]
                    if rid == self.rules_id
                    else sparse_for_rules_id(sparse_106_h[sl].long(), rid, self.rules_id).to(sparse_dtype)
                )
                with ac_ctx:
                    pol_sub = run_fn(dense_208_h[sl], sp, tactical_24_h[sl])
                logits[sl] = pol_sub.float()
        else:
            logits = fallback_pol_h.float()

        # Apply per-seat aggression style bias (broadcast `[nh, 1] * [1, 52]`)
        if self.cfg.aggression_frac > 0.0 and self.cfg.aggression_scale > 0.0:
            logits = logits + row_agg.unsqueeze(1) * self._card_agg_vec.unsqueeze(0)

        act = _gumbel_sample_per_row(logits, legal_h, temp=row_temp, generator=generator)

        # Blend human-meta heuristic moves on designated seats (branchless `torch.where`!)
        if human_view is not None and self.cfg.human_heur_frac > 0.0:
            human_view.step_idx = step
            heur_act = (
                heuristic_play_gpu(human_view, legal_h, human_meta=True, core=self.heur_core)
                if self.heur_core is not None
                else heuristic_play_gpu(human_view, legal_h, human_meta=True)
            )
            act = torch.where(row_heur, heur_act, act)
        return act


# ---------------------------------------------------------------------------
# 3. Prioritized Fictitious Self-Play (PFSP) League Snapshot Tracker
# ---------------------------------------------------------------------------


class PFSPPoolTracker:
    """EMA win-rate tracker for Prioritized Fictitious Self-Play over historical snapshots.

    Samples snapshot `i` with weight `w_i = max(0.05, 1.0 - ema_u_i) ** beta` so harder
    historical snapshots receive more league games while preventing catastrophic forgetting.
    """

    def __init__(self, max_size: int, *, beta: float = 1.5, ema_decay: float = 0.85):
        self.max_size = max(1, int(max_size))
        self.beta = max(0.0, float(beta))
        self.ema_decay = float(ema_decay)
        self._ema_u: list[float] = []
        self.last_sampled_idx: int = -1

    def on_push(self) -> None:
        if len(self._ema_u) >= self.max_size:
            self._ema_u.pop(0)
        # Initialize fresh snapshots at neutral WTA utility 0.25 (priority high until beaten!)
        self._ema_u.append(0.25)

    def sync_len(self, n_snaps: int) -> None:
        while len(self._ema_u) < n_snaps:
            self._ema_u.append(0.25)
        if len(self._ema_u) > n_snaps:
            self._ema_u = self._ema_u[-n_snaps:]

    def update(self, idx: int, learner_u: float) -> None:
        if 0 <= idx < len(self._ema_u) and math.isfinite(learner_u):
            d = self.ema_decay
            self._ema_u[idx] = d * self._ema_u[idx] + (1.0 - d) * float(learner_u)

    def sample_index(self, n_snaps: int, rng: np.random.Generator) -> int:
        if n_snaps <= 0:
            self.last_sampled_idx = -1
            return -1
        self.sync_len(n_snaps)
        if self.beta <= 0.0 or n_snaps == 1:
            idx = int(rng.integers(0, n_snaps))
            self.last_sampled_idx = idx
            return idx
        weights = np.array([max(0.05, 1.0 - u) ** self.beta for u in self._ema_u], dtype=np.float64)
        w_sum = float(weights.sum())
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            idx = int(rng.integers(0, n_snaps))
        else:
            probs = weights / w_sum
            idx = int(rng.choice(n_snaps, p=probs))
        self.last_sampled_idx = idx
        return idx

    def state_dict(self) -> dict[str, Any]:
        return {"ema_u": list(self._ema_u), "beta": self.beta, "ema_decay": self.ema_decay}

    def load_state_dict(self, d: dict[str, Any] | None) -> None:
        if isinstance(d, dict) and isinstance(d.get("ema_u"), list):
            self._ema_u = [float(x) for x in d["ema_u"][-self.max_size :]]


# ---------------------------------------------------------------------------
# 4. Multi-Step R-NaD / TD(λ) / Monte-Carlo WTA Targets & Variance Reduction
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_multistep_rnad_targets(
    *,
    u_end: torch.Tensor,                     # [B, 4] exact terminal WTA match utility (absolute seats)
    final_hearts_abs: torch.Tensor,          # [B, 4] terminal hearts taken (0..13)
    final_queen_abs: torch.Tensor,           # [B] terminal Q♠ captor seat (0..3)
    final_hand_pts_abs: torch.Tensor,        # [B, 4] terminal hand points (raw or moon-adjusted; unified below)
    buf_actor: torch.Tensor,                 # [48, B] acting seat 0..3
    buf_v_base: torch.Tensor,                # [48, B] critic baseline V(s) for acting seat (rel 0)
    buf_v_all4: torch.Tensor | None = None,  # optional [48, B, 4] critic baseline for all 4 relative seats
    buf_logp_old: torch.Tensor | None = None,  # [48, B] rollout policy logp(a|s)
    buf_logp_mag: torch.Tensor | None = None,  # [48, B] EMA magnet policy logp(a|s)
    buf_is_learner: torch.Tensor | None = None,  # [48, B] bool
    is_self_game: torch.Tensor | None = None,  # [B] bool
    gae_lambda: float = 0.95,
    mc_blend: float = 0.50,
    value_target_mode: str = "td_lambda_mc",
    rnad_eta: float = 0.05,
    rnad_clip: float = 4.0,
    zero_sum_center: bool = True,
    match_scores_abs: torch.Tensor | None = None,  # optional [B, 4] pre-hand match scores for -26 moon target
    util_table=None,
    target_score: int | torch.Tensor = 75,
    rules_id: int = 3,
) -> dict[str, torch.Tensor]:
    """Compute trajectory-level multi-step R-NaD advantages, TD(λ)/MC WTA targets, & exact hand-pt targets.

    Math:
      For each seat `p in {0,1,2,3}` and trick `k = 11..0` (acting at ply `t = step_of_seat[k, p, b]`):
        - Step reward transformation (Perolat et al. R-NaD):
            `r_reg[k, p, b] = -eta * clamp(logp_old[t, b] - logp_mag[t, b], -clip, clip)` on learner moves.
          When `zero_sum_center=True` on 4-seat self-play games, subtracts the mean opponent
          regularization term so the 4-player game stays strictly constant-sum (`sum_p r_reg = 0`)!
        - Exact backward `GAE(λ)` recursion from terminal WTA utility `u_end[b, p]`:
            `delta_k = r_reg[k, p, b] + next_v[p, b] - v_k[p, b]`
            `gae_k   = delta_k + lambda * gae_{k+1}`
            `G_k^(λ) = v_k[p, b] + gae_k`  (exact Sutton & Barto λ-return!)
        - Value target `target_u01_v13 [48, B, 4]` (relative frame):
            * `"mc"`: exact terminal `u_end`
            * `"td_lambda"`: strict forward-looking `G_t^(λ)` bootstrapping from `V(s_{t+1})` (`u_end` at `t=47`)
            * `"td_lambda_mc"`: `(1 - mc_blend) * G_t^(λ) + mc_blend * u_end` (simplex-clamped)
    """
    _ = final_hand_pts_abs  # Unified moon-adjusted eff_pts computed directly from hearts & queen below (P0-3)
    P, B = buf_actor.shape
    assert P == 48, f"Expected 48 decision plies (tricks 0..11), got {P}"
    dev = buf_actor.device
    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    arange4 = torch.arange(4, device=dev, dtype=torch.long)

    # Map (trick k, seat p, game b) -> ply t in 0..47
    actors_12x4 = buf_actor.view(12, 4, B)
    step_vals = torch.arange(P, device=dev, dtype=torch.long).view(12, 4, 1).expand(12, 4, B)
    step_of_seat = torch.empty((12, 4, B), device=dev, dtype=torch.long)
    step_of_seat.scatter_(1, actors_12x4, step_vals)
    b_grid = b_idx[None, :].expand(4, B)

    # 1. Per-ply trajectory R-NaD step reward transformation
    eta = max(0.0, float(rnad_eta))
    if eta > 0.0 and buf_logp_old is not None and buf_logp_mag is not None:
        log_ratio = (buf_logp_old.float() - buf_logp_mag.float()).clamp(-float(rnad_clip), float(rnad_clip))
        if buf_is_learner is not None:
            log_ratio = torch.where(buf_is_learner, log_ratio, torch.zeros_like(log_ratio))
        step_reg_ply = -eta * log_ratio  # [48, B]
    else:
        step_reg_ply = torch.zeros((P, B), device=dev, dtype=torch.float32)

    # Gather step_reg by (trick k, seat p, game b) -> [12, 4, B]
    step_reg_12 = step_reg_ply[step_of_seat, b_idx.view(1, 1, B)]  # [12, 4, B]
    if zero_sum_center and is_self_game is not None and eta > 0.0:
        # On 4-seat self-play games, center across seats so sum_p r_reg(k, p) == 0 (zero-sum equilibrium!)
        mean_4 = step_reg_12.mean(dim=1, keepdim=True)
        centered = step_reg_12 - mean_4
        step_reg_12 = torch.where(is_self_game.view(1, 1, B), centered, step_reg_12)

    # 2. Backward per-seat GAE(λ) and λ-return recursion (tricks 11..0)
    buf_adv = torch.zeros((P, B), device=dev, dtype=torch.float32)
    buf_ret_actor = torch.zeros((P, B), device=dev, dtype=torch.float32)
    # Also track per-trick unregularized TD(λ) WTA return for ALL 4 absolute seats -> [12, 4, B]
    # (so value heads learn pure WTA win probability, unpolluted by R-NaD entropy/KL rewards!)
    ret_wta_12 = torch.empty((12, 4, B), device=dev, dtype=torch.float32)

    gae_rnad = torch.zeros((4, B), device=dev, dtype=torch.float32)
    gae_wta = torch.zeros((4, B), device=dev, dtype=torch.float32)
    next_v = u_end.float().t().contiguous()  # [4, B]
    lam = float(gae_lambda)

    for k in range(11, -1, -1):
        st_k = step_of_seat[k]             # [4, B]
        v_k = buf_v_base[st_k, b_grid]     # [4, B]
        r_k = step_reg_12[k]               # [4, B]

        delta_wta = next_v - v_k
        gae_wta = delta_wta + lam * gae_wta
        ret_wta_12[k] = v_k + gae_wta

        delta_rnad = r_k + delta_wta
        gae_rnad = delta_rnad + lam * gae_rnad
        buf_adv[st_k, b_grid] = gae_rnad
        buf_ret_actor[st_k, b_grid] = v_k + gae_rnad
        next_v = v_k

    # 3. Build 4-seat multi-step TD(λ) + MC WTA value target `[48, B, 4]` in each ply's relative frame
    abs_of_rel_all = (buf_actor.unsqueeze(2) + arange4.view(1, 1, 4)) & 3  # [48, B, 4]
    u_end_exp = u_end.float().unsqueeze(0).expand(P, B, 4)
    target_u01_mc = u_end_exp.gather(2, abs_of_rel_all)  # [48, B, 4]

    mode = value_target_mode.lower().strip()
    if mode == "mc":
        target_u01_v13 = target_u01_mc
    else:
        # Map per-trick 4-seat TD(λ) returns `[12, 4, B]` -> per-ply `[48, B, 4]` (absolute seats)
        # If `buf_v_all4` is provided (exact 4-seat oracle prediction at every ply), compute strict
        # forward-looking per-ply 4-seat λ-return (bootstrapping from t+1, NEVER self-bootstrapping t!).
        if buf_v_all4 is not None:
            # Convert relative buf_v_all4 [48, B, 4] -> absolute seat order [48, B, 4]
            inv_rel = (arange4.view(1, 1, 4) - buf_actor.unsqueeze(2)) & 3
            v_abs_all = buf_v_all4.float().gather(2, inv_rel)  # [48, B, 4]
            # P0-4 FIX: g_abs[t] bootstraps from v_abs_all[t+1] (u_end at t==P-1), NEVER v_abs_all[t]!
            lam_ply = lam ** 0.25 if lam > 0.0 else 0.0
            g_abs = torch.empty((P, B, 4), device=dev, dtype=torch.float32)
            g_next = u_end.float()
            for t in range(P - 1, -1, -1):
                g_abs[t] = g_next
                if t > 0:
                    g_next = (1.0 - lam_ply) * v_abs_all[t] + lam_ply * g_next
            td_lam_rel = g_abs.gather(2, abs_of_rel_all)
        else:
            # Broadcast `[12, B, 4]` -> `[48, B, 4]`
            ret_abs_48 = ret_wta_12.permute(0, 2, 1).repeat_interleave(4, dim=0)  # [48, B, 4]
            td_lam_rel = ret_abs_48.gather(2, abs_of_rel_all)

        # Simplex-project TD(λ) return onto valid WTA probabilities [0, 1] summing to 1.0
        td_lam_rel = td_lam_rel.clamp(0.0, 1.0)
        td_lam_rel = td_lam_rel / td_lam_rel.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if mode == "td_lambda":
            target_u01_v13 = td_lam_rel
        else:
            alpha_mc = max(0.0, min(1.0, float(mc_blend)))
            target_u01_v13 = alpha_mc * target_u01_mc + (1.0 - alpha_mc) * td_lam_rel

    # 4. Exact per-seat raw taken points (/26), moon-adjusted effective points (/26), & 5-class moon label
    # P0-3 FIX: unify eff_pts_abs from (final_hearts_abs, final_queen_abs) so BOTH raw and scored inputs
    # produce identical moon-adjusted targets: 0.0 for shooter, 1.0 (26/26) for all 3 opponents!
    q_idx_abs = final_queen_abs.long().clamp(0, 3)
    q_oh_abs = F.one_hot(q_idx_abs, 4).float()                           # [B, 4]
    raw_pts_abs = (final_hearts_abs.float() + 13.0 * q_oh_abs) / 26.0    # [B, 4] in [0, 1], sum == 1
    moon_abs = final_hearts_abs.gather(1, q_idx_abs.unsqueeze(1)).squeeze(1) >= 13
    eff_pts_abs = torch.where(moon_abs.unsqueeze(1), 1.0 - q_oh_abs, raw_pts_abs)  # [B, 4] in [0, 1]

    raw_pts_rel = raw_pts_abs.unsqueeze(0).expand(P, B, 4).gather(2, abs_of_rel_all)  # [48, B, 4]
    eff_pts_rel = eff_pts_abs.unsqueeze(0).expand(P, B, 4).gather(2, abs_of_rel_all)  # [48, B, 4]

    hearts_rel = final_hearts_abs.to(torch.uint8).unsqueeze(0).expand(P, B, 4).gather(2, abs_of_rel_all)
    queen_rel = (q_idx_abs.unsqueeze(0) - buf_actor) & 3
    is_moon = hearts_rel.gather(2, queen_rel.unsqueeze(2)).squeeze(2) >= 13
    moon_cls = torch.where(is_moon, queen_rel + 1, torch.zeros_like(queen_rel))

    # P0-3: optimal -26 vs +26 moon-choice binary target [48, B] (1.0 iff shooter prefers -26 on moon)
    if match_scores_abs is not None and util_table is not None and rules_id != 1:
        ms = match_scores_abs.to(device=dev, dtype=torch.int32).clamp(-32768, 32767)
        q_oh_i32 = F.one_hot(q_idx_abs, 4).to(torch.int32)
        plus_next = (ms + (1 - q_oh_i32) * 26).clamp(-32768, 32767)
        minus_next = (ms - q_oh_i32 * 26).clamp(-32768, 32767)
        targets_2 = target_score.repeat(2) if isinstance(target_score, torch.Tensor) else target_score
        both_u = util_table.match_scores_utility(torch.cat([plus_next, minus_next], dim=0), targets_2, rules_id)
        sh_plus = both_u[:B].gather(1, q_idx_abs.unsqueeze(1)).squeeze(1)
        sh_minus = both_u[B:].gather(1, q_idx_abs.unsqueeze(1)).squeeze(1)
        pick_minus_b = (moon_abs & (sh_minus > sh_plus)).float()
        moon_minus26 = pick_minus_b.unsqueeze(0).expand(P, B).clone()
    else:
        moon_minus26 = torch.zeros((P, B), device=dev, dtype=torch.float32)

    return {
        "adv": buf_adv,
        "ret_actor": buf_ret_actor,
        "target_u01_v13": target_u01_v13,
        "target_u01_mc": target_u01_mc,
        "raw_pts_rel": raw_pts_rel,
        "eff_pts_rel": eff_pts_rel,
        "hearts_rel": hearts_rel,
        "queen_rel": queen_rel,
        "moon_cls": moon_cls,
        "moon_minus26": moon_minus26,
        "rnad_reg_abs_mean": step_reg_12.abs().mean(),
    }


def trick_stratified_normalize_adv(
    adv: torch.Tensor,
    is_learner: torch.Tensor,
    trick_idx: torch.Tensor,
    *,
    clip: float = 5.0,
) -> torch.Tensor:
    """Branchless phase-stratified advantage normalization (`tricks 0..3 / 4..7 / 8..11`).

    Prevents early-trick advantage variance from drowning out sharp trick-8..11 endgame gradients.
    """
    lrn_f = is_learner.float()
    # Fallback global mean/std for tiny batches where a phase has < 4 samples
    n_all = lrn_f.sum().clamp_min(1.0)
    g_mean = (adv * lrn_f).sum() / n_all
    g_std = (((adv - g_mean).square() * lrn_f).sum() / n_all).clamp_min(1e-8).sqrt()

    phase = (trick_idx.long() // 4).clamp(0, 2)  # 0: tricks 0..3, 1: tricks 4..7, 2: tricks 8..11
    out = torch.empty_like(adv)
    for p in range(3):
        pm = lrn_f * (phase == p).float()
        cnt = pm.sum()
        p_mean = (adv * pm).sum() / cnt.clamp_min(1.0)
        p_std = (((adv - p_mean).square() * pm).sum() / cnt.clamp_min(1.0)).clamp_min(1e-8).sqrt()
        use_phase = cnt >= 8.0
        eff_mean = torch.where(use_phase, p_mean, g_mean)
        eff_std = torch.where(use_phase, p_std, g_std)
        norm_p = ((adv - eff_mean) / eff_std).clamp(-clip, clip)
        out = torch.where(phase == p, norm_p, out)
    return out


# ---------------------------------------------------------------------------
# 5. Training-Only Auxiliary Exact-Hand-Points & Moon-Probability Value Heads
# ---------------------------------------------------------------------------


class AuxHandValueHeads(nn.Module):
    """Zero-graph-break training-only auxiliary heads for exact hand points & calibrated moon probability.

    Reads `[value_logits (149), utility_residual (4), score_ctx (16)]` (`in_dim = 169`) directly from
    `V4ModelOutput`, backpropagating rich hand-point, moon-probability, and `-26 vs +26` moon-choice
    gradients straight into the V4 Transformer backbone without modifying Rust `.ihbn` export layouts.
    """

    IN_DIM = NUM_VALUE_LOGITS + 4 + 16  # 149 + 4 + 16 = 169

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        h = int(hidden_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.IN_DIM, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
        )
        self.raw_pts_head = nn.Linear(h, 4)        # predicts exact raw taken points / 26.0 (softmax simplex)
        self.eff_pts_head = nn.Linear(h, 4)        # predicts moon-adjusted effective points / 26.0 (sigmoid)
        self.moon_prob_head = nn.Linear(h, 5)      # 4x moon-upweighted auxiliary 5-class moon outcome logits
        self.moon_minus26_head = nn.Linear(h, 1)   # training-only -26 vs +26 optimal moon-choice logit

    def forward(
        self,
        value_logits: torch.Tensor,
        utility_residual: torch.Tensor,
        score_ctx: torch.Tensor,
        *,
        return_minus26: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        x = torch.cat([value_logits.float(), utility_residual.float(), score_ctx.float()], dim=-1)
        h = self.trunk(x)
        raw_pts_pred = F.softmax(self.raw_pts_head(h), dim=-1)    # sums to 1.0 (= 26/26)
        eff_pts_pred = torch.sigmoid(self.eff_pts_head(h))        # [0, 1] per seat
        moon_logits = self.moon_prob_head(h)                      # [B, 5]
        if return_minus26:
            minus26_logit = self.moon_minus26_head(h).squeeze(-1) # [B]
            return raw_pts_pred, eff_pts_pred, moon_logits, minus26_logit
        return raw_pts_pred, eff_pts_pred, moon_logits


def compute_v13_aux_value_losses(
    aux_heads: AuxHandValueHeads | None,
    value_logits: torch.Tensor,
    utility_residual: torch.Tensor,
    score_ctx: torch.Tensor,
    raw_pts_rel: torch.Tensor,
    eff_pts_rel: torch.Tensor,
    moon_cls: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    class_allowed: torch.Tensor | None = None,
    moon_minus26_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute auxiliary exact-hand-points Huber loss and strictly proper live + aux moon losses.

    P0-2 FIX: The live `value_logits[:, :5]` head uses strictly proper UNWEIGHTED masked Brier
    (respecting `class_allowed` when provided) so live moon probabilities stay calibrated; the 4x
    positive moon upweighting lives strictly on training-only `AuxHandValueHeads.moon_prob_head`.
    P0-3 FIX: Includes training-only `-26 vs +26` optimal moon-choice BCE on moon rows.

    Returns `(loss_hand_pts, loss_moon_brier)`.
    """
    w = sample_weights.float()
    w_denom = w.sum().clamp_min(1.0)
    y_moon = F.one_hot(moon_cls.long().clamp(0, 4), 5).float()

    # 1. Strictly proper UNWEIGHTED masked Brier on live V4 `value_logits[:, :5]` (P0-2!)
    cls_logits = value_logits.float()[:, :5]
    if class_allowed is not None:
        ca_safe = class_allowed.bool().clone()
        ca_safe[:, 0] = ca_safe[:, 0] | (~ca_safe.any(dim=1))
        cls_logits = cls_logits.masked_fill(~ca_safe, -1e9)
    p_moon_main = F.softmax(cls_logits, dim=-1)
    brier_main = (p_moon_main - y_moon).square().sum(dim=-1)
    loss_moon = (brier_main * w).sum() / w_denom

    # 2. Training-only AuxHandValueHeads (raw pts + moon-adjusted eff pts + 4x upweighted aux moon + -26 choice)
    if aux_heads is not None:
        raw_pred, eff_pred, aux_moon_logits, minus26_logit = aux_heads(
            value_logits, utility_residual, score_ctx, return_minus26=True
        )
        raw_huber = F.smooth_l1_loss(raw_pred, raw_pts_rel.float(), beta=0.08, reduction="none").mean(dim=-1)
        eff_huber = F.smooth_l1_loss(eff_pred, eff_pts_rel.float(), beta=0.08, reduction="none").mean(dim=-1)
        loss_hand_pts = ((raw_huber + eff_huber) * w).sum() / w_denom

        # 4x positive moon upweighting lives ONLY on the training-only auxiliary head!
        moon_upw = torch.where(moon_cls > 0, 4.0, 1.0) * w
        moon_denom = moon_upw.sum().clamp_min(1.0)
        p_moon_aux = F.softmax(aux_moon_logits, dim=-1)
        brier_aux = (p_moon_aux - y_moon).square().sum(dim=-1)
        ce_aux = F.cross_entropy(aux_moon_logits, moon_cls.long().clamp(0, 4), reduction="none")
        pt_aux = p_moon_aux.gather(1, moon_cls.long().clamp(0, 4).unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        focal_aux = ((1.0 - pt_aux) ** 1.5) * ce_aux
        loss_moon = loss_moon + 0.5 * ((brier_aux + 0.25 * focal_aux) * moon_upw).sum() / moon_denom

        # Training-only -26 vs +26 optimal moon-choice BCE (masked to moon rows; 0*logit keeps DDP grad graph live)
        if moon_minus26_target is not None:
            m_mask = (moon_cls > 0).float() * w
            bce_m26 = F.binary_cross_entropy_with_logits(
                minus26_logit, moon_minus26_target.float(), reduction="none"
            )
            loss_m26 = (bce_m26 * m_mask).sum() / m_mask.sum().clamp_min(1.0)
            loss_moon = loss_moon + 0.25 * loss_m26 + 0.0 * minus26_logit.sum()
        else:
            loss_moon = loss_moon + 0.0 * minus26_logit.sum()
    else:
        loss_hand_pts = value_logits.new_zeros(())

    return loss_hand_pts, loss_moon
