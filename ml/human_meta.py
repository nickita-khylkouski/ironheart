#!/usr/bin/env python3
"""PlayOK Human-Meta Opponent Pipeline & Outer-Learning BeliefNet Blender.

Turns logged real PlayOK hands (`live_hands.jsonl`) into:
  1. Compact, hand-split `.pt` training tensors (`pack` subcommand):
     - `play`: Real PlayOK human opponent plays (seats 1, 2, 3, tricks 0..11) with
       bitpacked `tac_bits_52` (12x smaller than float tactical features), `dense_208`,
       `sparse_106`, `legal_mask`, `action`, and deterministic hand-level train/val split.
     - `belief`: Exact ground-truth hidden opponent hands across all 48 plies (both
       seat-0 live POV with exact pass knowledge AND all-seat legal-mask states) for
       10-20% real-data Outer-Learning blending into `BeliefNet`.
     - `pass_model`: Empirical Bayes MLE-fitted, void-seeking GPU `EmpiricalHumanPassModel`
       calibrated directly to real PlayOK humans' card & suit-void pass distribution
       (fixes the 3-same-suit / 2♣ / clubs-vs-spades reality gap in `human_meta_pass_gpu`).
  2. Reusable H100 training utilities (importable by `v9_train.py` / `gpu_train.py`):
     - `HumanMetaBundle`: loads packed `.pt` directly to GPU/CPU VRAM (~15 MB).
     - `EmpiricalHumanPassModel`: drop-in GPU replacement for `human_meta_pass_gpu`.
     - `OuterBeliefBlender`: blends 10-20% real PlayOK human belief states (with optional
       ambiguous-Q♠ oversampling) into synthetic self-play / league belief minibatches.
  3. Lightweight fine-tuning recipes (intended for H100 / GPU; dry-runnable on CPU):
     - `train-human-play`: KL-anchored behavior cloning of a `PlayNetGPU` opponent
       model (`human_meta_play.ihbn`) for the wild validation league.
     - `train-outer-belief`: Outer-Learning `BeliefNetGPU` fine-tuning blending 10-20%
       real PlayOK human hands with 80-90% simulated league rollouts (`belief_outer.ihbn`).

CLI Examples:
    # 1. Pack real PlayOK logs into compact tensors + fit EmpiricalHumanPassModel (~2s on CPU)
    ml/.venv/bin/python ml/human_meta.py pack \\
        --input /tmp/live_hands_all.jsonl --out /tmp/playok_human_meta.pt

    # 2. Inspect packed bundle & verify EmpiricalHumanPassModel reality gap (<2s on CPU)
    ml/.venv/bin/python ml/human_meta.py inspect --bundle /tmp/playok_human_meta.pt

    # 3. Train lightweight Human-Meta opponent PlayNet (H100 / GPU)
    ml/.venv/bin/python ml/human_meta.py train-human-play \\
        --bundle /tmp/playok_human_meta.pt --init-play models_v8/play_latest.ihbn \\
        --out-dir ml/checkpoints/human_meta_play --device cuda

    # 4. Train Outer-Learning BeliefNet with 15% real PlayOK human blend (H100 / GPU)
    ml/.venv/bin/python ml/human_meta.py train-outer-belief \\
        --bundle /tmp/playok_human_meta.pt --init-belief models/belief.ihbn \\
        --play-model models_v8/play_latest.ihbn --pass-model models/pass.ihbn \\
        --real-frac 0.15 --out-dir ml/checkpoints/belief_outer --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ihbn as ihbn_mod
from gpu_belief_dp import (
    QS_INDEX,
    exact_dp_belief_loss_gpu,
    sinkhorn_belief_loss_gpu,
    sinkhorn_marginals,
)
from gpu_env import (
    PLAY_BAG_ROWS,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    human_meta_pass_gpu,
    legal_mask_gpu,
    pack_tactical_bits_core,
    sparse_for_rules_id,
    step_gpu,
    unpack_tactical_bits_gpu,
)
from gpu_models import BeliefNetGPU, PlayNetGPU, frozen_ihbn
from playok_wild_eval import (
    CleanPlayOKHand,
    HumanPassSample,
    INT_TO_PASS_DIR,
    build_playok_batch_state,
    load_clean_playok_hands,
    summarize_pass_triples,
)


# ---------------------------------------------------------------------------
# 1. Data-Driven GPU Empirical PlayOK Human Pass Model
# ---------------------------------------------------------------------------

class EmpiricalHumanPassModel(nn.Module):
    """GPU-vectorized PlayOK human passer fitted to real `received` triples.

    Drop-in replacement for `gpu_env.human_meta_pass_gpu(hands, pass_dir=...)`.
    Captures:
      - Per-direction (left/right/across) Empirical Bayes card log-odds `[3, 52]`
      - Suit void-seeking bonus `[4]` when a suit has 1..3 cards (reproduces real
        PlayOK humans' ~21% 3-same-suit dump rate, ~7% 2♣ pass rate, and clubs/diamonds
        voiding!)
      - Calibrated Gumbel temperature for realistic human variance.
    """

    def __init__(
        self,
        card_logits: torch.Tensor,      # [3, 52] float32
        void_bonus: torch.Tensor,       # [4] float32 (suit C/D/S/H bonus when 1 <= suit_len <= 3)
        short2_bonus: torch.Tensor,     # [4] float32 (extra bonus when suit_len <= 2)
        noise_scale: float = 1.0,
        suit_corr_scale: float = 0.0,   # correlated per-suit commitment noise (drives 3-same-suit void dumps!)
    ):
        super().__init__()
        self.register_buffer("card_logits", card_logits.float().contiguous())
        self.register_buffer("void_bonus", void_bonus.float().contiguous())
        self.register_buffer("short2_bonus", short2_bonus.float().contiguous())
        self.noise_scale = float(noise_scale)
        self.suit_corr_scale = float(suit_corr_scale)

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_logits": self.card_logits.detach().cpu(),
            "void_bonus": self.void_bonus.detach().cpu(),
            "short2_bonus": self.short2_bonus.detach().cpu(),
            "noise_scale": self.noise_scale,
            "suit_corr_scale": self.suit_corr_scale,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], device: torch.device | str = "cpu") -> "EmpiricalHumanPassModel":
        return cls(
            card_logits=d["card_logits"].to(device),
            void_bonus=d["void_bonus"].to(device),
            short2_bonus=d["short2_bonus"].to(device),
            noise_scale=float(d["noise_scale"]),
            suit_corr_scale=float(d.get("suit_corr_scale", 0.0)),
        )

    @torch.no_grad()
    def sample(
        self,
        pre_hands: torch.Tensor,
        pass_dir: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample 3 passed card indices `[B, 4, 3]` from `pre_hands [B, 4, 52]` bool."""
        dev = pre_hands.device
        B = pre_hands.shape[0]
        if pass_dir is None:
            dir_idx = torch.zeros((B,), device=dev, dtype=torch.long)
        else:
            dir_idx = pass_dir.to(dev).long().clamp(0, 2)

        # Base card preference per direction: [B, 1, 52]
        base = self.card_logits[dir_idx].unsqueeze(1)

        # Per-seat suit counts: [B, 4, 4]
        sc = pre_hands.view(B, 4, 4, 13).sum(dim=3)
        is_short3 = (sc >= 1) & (sc <= 3)
        is_short2 = (sc >= 1) & (sc <= 2)
        suit_b = (
            is_short3.float() * self.void_bonus.view(1, 1, 4)
            + is_short2.float() * self.short2_bonus.view(1, 1, 4)
        )
        if self.suit_corr_scale > 0.0:
            # Correlated per-suit commitment (models humans deciding "I'm voiding clubs/hearts this hand!")
            u_s = torch.rand((B, 4, 4), device=dev, generator=generator).clamp(1e-6, 1.0 - 1e-6)
            suit_b = suit_b + (-torch.log(-torch.log(u_s))) * self.suit_corr_scale
        # Expand suit bonus to 52 cards: [B, 4, 52]
        card_void = suit_b.unsqueeze(-1).expand(B, 4, 4, 13).reshape(B, 4, 52)

        # Gumbel noise for Plackett-Luce top-3 sampling (shared across legal cards)
        u = torch.rand(pre_hands.shape, device=dev, generator=generator).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u)) * self.noise_scale

        scores = (base + card_void + gumbel).masked_fill(~pre_hands, -torch.inf)
        return scores.topk(3, dim=-1).indices


def fit_empirical_human_pass_model(
    pass_samples: list[HumanPassSample],
    device: torch.device = torch.device("cpu"),
    sim_deals: int = 2000,
) -> tuple[EmpiricalHumanPassModel, dict[str, Any]]:
    """Fit Empirical Bayes card log-odds + suit-void bonuses to real PlayOK received passes."""
    if not pass_samples:
        raise ValueError("Need at least 1 HumanPassSample to fit EmpiricalHumanPassModel")

    triples = np.array([s.received for s in pass_samples], dtype=np.int64)
    dirs = np.array([s.pass_dir for s in pass_samples], dtype=np.int64)
    real_stats = summarize_pass_triples(triples)

    # 1. Empirical conditional pass probability P(pass c | dealt c):
    # Each card c is dealt to the sender with probability 13/52 = 0.25.
    # Beta-Binomial Empirical Bayes shrinkage: pooled across directions (prior strength alpha=12),
    # then direction-specific shrinkage toward pooled rate (prior strength beta_dir=20).
    N_all = float(len(pass_samples))
    counts_all = np.bincount(triples.ravel(), minlength=52).astype(np.float64)
    dealt_all = N_all * 0.25
    prior_p = 3.0 / 13.0  # uniform pass rate ~0.2308
    alpha_pool = 12.0
    p_pool = np.clip((counts_all + alpha_pool * prior_p) / (dealt_all + alpha_pool), 0.015, 0.92)

    p_dir = np.zeros((3, 52), dtype=np.float64)
    alpha_dir = 20.0
    for d in range(3):
        m = dirs == d
        nd = float(m.sum())
        if nd > 0:
            cd = np.bincount(triples[m].ravel(), minlength=52).astype(np.float64)
            p_dir[d] = np.clip((cd + alpha_dir * p_pool) / (nd * 0.25 + alpha_dir), 0.015, 0.92)
        else:
            p_dir[d] = p_pool

    base_logits = np.log(p_dir / (1.0 - p_dir)).astype(np.float32)  # [3, 52]

    # 2. Fast calibration of suit-void bonuses & correlated suit-commitment noise on random deals
    gen = torch.Generator(device=device).manual_seed(1337)
    pre_hands, _, _ = deal_hands_gpu(sim_deals, device, rules_id=3, target_score=75, generator=gen)
    sim_pdir = torch.arange(sim_deals, device=device, dtype=torch.long) % 3

    target_keys = [
        "qs_pass_rate", "as_pass_rate", "ks_pass_rate", "ah_pass_rate",
        "kh_pass_rate", "qh_pass_rate", "2c_pass_rate", "same_suit_3_rate",
        "avg_high_hearts", "avg_mid_hearts", "avg_low_hearts", "avg_high_minors",
        "share_clubs", "share_diamonds", "share_spades", "share_hearts",
    ]

    best_loss = float("inf")
    best_model: EmpiricalHumanPassModel | None = None
    best_stats: dict[str, float] = {}

    base_t = torch.from_numpy(base_logits).to(device)
    for logit_scale in (0.9, 1.2, 1.5):
        for minor_vb in (0.6, 1.4, 2.2):
            for suit_corr in (1.2, 1.8, 2.4, 3.0):
                vb = torch.tensor([minor_vb, minor_vb * 0.85, minor_vb * 0.30, minor_vb * 0.35], device=device)
                s2 = torch.tensor([minor_vb * 0.30, minor_vb * 0.20, 0.0, 0.0], device=device)
                mdl = EmpiricalHumanPassModel(
                    base_t * logit_scale, vb, s2, noise_scale=1.0, suit_corr_scale=suit_corr
                ).to(device)
                g_sim = torch.Generator(device=device).manual_seed(42)
                samp = mdl.sample(pre_hands, sim_pdir, generator=g_sim).reshape(-1, 3).cpu().numpy()
                st = summarize_pass_triples(samp)
                l1 = sum(abs(st[k] - real_stats[k]) for k in target_keys) / len(target_keys)
                if l1 < best_loss:
                    best_loss = l1
                    best_model = mdl
                    best_stats = st

    assert best_model is not None

    # Iterative proportional fitting on per-card log-odds so marginal card rates & suit shares
    # remain exact after correlated suit-void commitment!
    logits_cur = best_model.card_logits.clone()
    emp_card_freq = (counts_all + 1.0) / (3.0 * N_all + 52.0)
    for _ in range(5):
        mdl_try = EmpiricalHumanPassModel(
            logits_cur,
            best_model.void_bonus,
            best_model.short2_bonus,
            noise_scale=best_model.noise_scale,
            suit_corr_scale=best_model.suit_corr_scale,
        ).to(device)
        g_sim = torch.Generator(device=device).manual_seed(42)
        samp = mdl_try.sample(pre_hands, sim_pdir, generator=g_sim).reshape(-1, 3).cpu().numpy()
        sim_counts = np.bincount(samp.ravel(), minlength=52).astype(np.float64)
        sim_card_freq = (sim_counts + 1.0) / (3.0 * len(samp) + 52.0)
        delta = np.clip(np.log(emp_card_freq / sim_card_freq), -0.8, 0.8).astype(np.float32)
        logits_cur = logits_cur + 0.65 * torch.from_numpy(delta).to(device).unsqueeze(0)
        st = summarize_pass_triples(samp)
        l1 = sum(abs(st[k] - real_stats[k]) for k in target_keys) / len(target_keys)
        if l1 <= best_loss:
            best_loss = l1
            best_model = mdl_try
            best_stats = st

    mdl_fin = EmpiricalHumanPassModel(
        logits_cur,
        best_model.void_bonus,
        best_model.short2_bonus,
        noise_scale=best_model.noise_scale,
        suit_corr_scale=best_model.suit_corr_scale,
    ).to(device)
    g_sim = torch.Generator(device=device).manual_seed(99)
    samp_fin = mdl_fin.sample(pre_hands, sim_pdir, generator=g_sim).reshape(-1, 3).cpu().numpy()
    st_fin = summarize_pass_triples(samp_fin)
    l1_fin = sum(abs(st_fin[k] - real_stats[k]) for k in target_keys) / len(target_keys)
    if l1_fin < best_loss:
        best_loss = l1_fin
        best_model = mdl_fin
        best_stats = st_fin

    fit_info = {
        "n_real_passes": len(pass_samples),
        "calibrated_l1_gap": round(best_loss, 5),
        "real_stats": real_stats,
        "fitted_stats": best_stats,
    }
    return best_model, fit_info


# ---------------------------------------------------------------------------
# 2. Packing PlayOK JSONL -> Compact `.pt` Bundle (Hand-Split Train/Val)
# ---------------------------------------------------------------------------

def _is_val_hand(hand_uid: str, val_frac: float, seed: int) -> bool:
    h = hashlib.sha256(f"{seed}:{hand_uid}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "little") / float(1 << 64)
    return u < val_frac


def pack_playok_dataset(
    jsonl_path: str | Path,
    out_path: str | Path,
    val_frac: float = 0.20,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Pack real PlayOK hands & passes into compact tensors for Human-Meta & Outer-Learning."""
    t0 = time.time()
    hands, pass_samples, audit = load_clean_playok_hands(jsonl_path)
    if not hands:
        raise RuntimeError(f"No clean complete PlayOK hands found in {jsonl_path}")

    N = len(hands)
    hand_is_val = torch.tensor(
        [_is_val_hand(h.hand_uid, val_frac, seed) for h in hands],
        device=device,
        dtype=torch.bool,
    )
    state, play_cards, final_hearts, final_queen = build_playok_batch_state(hands, device, rules_id=3)
    tb = _EnvTables.get(device)
    hold_mask = state.pass_dir == 3

    # Per-hand, per-seat opponent rating (-1 if unknown / seat 0)
    seat_ratings = torch.full((N, 4), -1, device=device, dtype=torch.int16)
    for b, h in enumerate(hands):
        for s_off, rv in enumerate(h.opp_ratings):
            if rv is not None:
                seat_ratings[b, s_off + 1] = int(rv)

    # --- Replay all 48 plies (tricks 0..11) and pack both Play & Belief datasets ---
    p_dense, p_sparse, p_tacbits, p_legal, p_act = [], [], [], [], []
    p_trick, p_pdir, p_hidx, p_rating, p_nf, p_val = [], [], [], [], [], []

    b_dense, b_sparse, b_owner, b_dom, b_caps = [], [], [], [], []
    b_ply, b_s0turn, b_oknown, b_qsfree, b_hidx, b_val = [], [], [], [], [], []

    for ply in range(48):
        ti = ply // 4
        tl = ply % 4
        actor = state.current_actor
        act = play_cards[:, ply]
        legal = legal_mask_gpu(state)
        if not legal[state.b_idx, act].all():
            raise RuntimeError(f"Illegal play encountered during packing at ply={ply}")

        # Encode exact obs for both out_known=True and out_known=False
        d_k, s_k, _, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        d_u, s_u, _, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=False, in_known=False)

        # Compute compact 24-bit tactical bits (12x smaller than float32 tactical_24!)
        abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
        my_hand = state.hands[state.b_idx, actor]
        unseen = (~my_hand) & (~state.played_bool)
        leg_4x13 = legal.view(N, 4, 13)
        packed = torch.cat([leg_4x13, unseen.view(N, 4, 13), my_hand.view(N, 4, 13)], dim=1).float() @ tb.pack_13x2
        leg_bits = packed[:, 0:4, 0].to(torch.int32)
        uns_bits = packed[:, 4:8, 0].to(torch.int32)
        my_suit_cnt = packed[:, 8:12, 1].to(torch.long)
        voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(N, 4, 4))
        hpts_rel = state.hand_points.gather(1, abs_of_rel)
        tac_bits = pack_tactical_bits_core(
            leg_4x13, leg_bits, uns_bits, my_suit_cnt, voids_rel, hpts_rel,
            tl, state.cur_trick_pts, state.cur_lead_suit,
            state.cur_trick_win_rank, state.cur_trick_has_qs, tb,
        ).reshape(N, 52)

        # Exact pass-knowledge mask: True for seat 0 OR any seat on a hold hand
        exact_pk = (actor == 0) | hold_mask
        d_cur = torch.where(exact_pk[:, None], d_k, d_u)
        s_cur = torch.where(exact_pk[:, None], s_k, s_u)

        # --- Belief row (ALL actors have exact ground-truth unseen opponent hands + exact legal mask!) ---
        owner_rel = torch.where(
            unseen,
            (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1),
            -1,
        ).to(torch.int8)
        c_sp = s_cur[:, :52]
        is_dom = (c_sp >= 208) & (c_sp < 572)
        dom_cur = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
        allowed = torch.stack([(dom_cur.long() & 1) != 0, (dom_cur.long() & 2) != 0, (dom_cur.long() & 4) != 0], dim=2)
        free = (owner_rel >= 0) & (allowed.sum(dim=2) >= 2)
        own_s = owner_rel.long().clamp(0, 2)
        caps = torch.stack(
            [((own_s == j) & free).sum(dim=1) for j in range(3)],
            dim=1,
        ).to(torch.uint8)

        b_dense.append(d_cur.to(torch.uint8).cpu())
        b_sparse.append(s_cur.to(torch.int16).cpu())
        b_owner.append(owner_rel.cpu())
        b_dom.append(dom_cur.cpu())
        b_caps.append(caps.cpu())
        b_ply.append(torch.full((N,), ply, dtype=torch.uint8))
        b_s0turn.append((actor == 0).cpu())
        b_oknown.append(exact_pk.cpu())
        b_qsfree.append(free[:, QS_INDEX].cpu())
        b_hidx.append(torch.arange(N, dtype=torch.int32))
        b_val.append(hand_is_val.cpu())

        # --- Human Play row (real PlayOK opponents in seats 1, 2, 3) ---
        m_opp = actor != 0
        if m_opp.any():
            idx = m_opp.nonzero(as_tuple=False).ravel()
            p_dense.append(d_cur[idx].to(torch.uint8).cpu())
            p_sparse.append(s_cur[idx].to(torch.int16).cpu())
            p_tacbits.append(tac_bits[idx].cpu())
            p_legal.append(legal[idx].cpu())
            p_act.append(act[idx].to(torch.uint8).cpu())
            p_trick.append(torch.full((idx.numel(),), ti, dtype=torch.uint8))
            p_pdir.append(state.pass_dir[idx].to(torch.uint8).cpu())
            p_hidx.append(idx.to(torch.int32).cpu())
            p_rating.append(seat_ratings[idx, actor[idx]].cpu())
            p_nf.append((legal[idx].sum(dim=1) >= 2).cpu())
            p_val.append(hand_is_val[idx].cpu())

        step_gpu(state, act)

    # Fit EmpiricalHumanPassModel on all real PlayOK received passes
    pass_model, pass_fit_info = fit_empirical_human_pass_model(pass_samples, device=device)

    play_pack = {
        "dense_208": torch.cat(p_dense, dim=0),
        "sparse_106": torch.cat(p_sparse, dim=0),
        "tac_bits_52": torch.cat(p_tacbits, dim=0),
        "legal_mask": torch.cat(p_legal, dim=0),
        "action": torch.cat(p_act, dim=0),
        "trick_idx": torch.cat(p_trick, dim=0),
        "pass_dir": torch.cat(p_pdir, dim=0),
        "hand_idx": torch.cat(p_hidx, dim=0),
        "opp_rating": torch.cat(p_rating, dim=0),
        "non_forced": torch.cat(p_nf, dim=0),
        "is_val": torch.cat(p_val, dim=0),
    }
    belief_pack = {
        "dense_208": torch.cat(b_dense, dim=0),
        "sparse_106": torch.cat(b_sparse, dim=0),
        "owner": torch.cat(b_owner, dim=0),
        "dom_mask": torch.cat(b_dom, dim=0),
        "caps": torch.cat(b_caps, dim=0),
        "ply": torch.cat(b_ply, dim=0),
        "is_seat0_turn": torch.cat(b_s0turn, dim=0),
        "out_known": torch.cat(b_oknown, dim=0),
        "qs_free": torch.cat(b_qsfree, dim=0),
        "hand_idx": torch.cat(b_hidx, dim=0),
        "is_val": torch.cat(b_val, dim=0),
    }
    meta = {
        "source_jsonl": str(jsonl_path),
        "rules_id": 3,
        "qs_breaks_hearts": True,
        "val_frac": val_frac,
        "seed": seed,
        "n_clean_hands": N,
        "n_train_hands": int((~hand_is_val).sum().item()),
        "n_val_hands": int(hand_is_val.sum().item()),
        "n_play_rows": int(play_pack["action"].numel()),
        "n_play_nf_train": int((play_pack["non_forced"] & (~play_pack["is_val"])).sum().item()),
        "n_play_nf_val": int((play_pack["non_forced"] & play_pack["is_val"]).sum().item()),
        "n_belief_rows": int(belief_pack["ply"].numel()),
        "n_belief_s0_train": int((belief_pack["is_seat0_turn"] & (~belief_pack["is_val"])).sum().item()),
        "n_belief_s0_val": int((belief_pack["is_seat0_turn"] & belief_pack["is_val"]).sum().item()),
        "n_belief_qs_free": int(belief_pack["qs_free"].sum().item()),
        "n_real_passes": len(pass_samples),
        "pass_fit_l1_gap": pass_fit_info["calibrated_l1_gap"],
        "audit": dict(audit),
        "pack_sec": round(time.time() - t0, 3),
    }
    bundle = {
        "meta": meta,
        "play": play_pack,
        "belief": belief_pack,
        "pass_model": pass_model.to_dict(),
        "pass_fit_info": pass_fit_info,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_p)
    return meta


# ---------------------------------------------------------------------------
# 3. Reusable Runtime Bundle & Outer-Learning Belief Blender (for H100)
# ---------------------------------------------------------------------------

class HumanMetaBundle:
    """VRAM-resident PlayOK human dataset + empirical pass model for H100 training."""

    def __init__(self, bundle: dict[str, Any], device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.meta: dict[str, Any] = bundle["meta"]
        self.pass_fit_info: dict[str, Any] = bundle.get("pass_fit_info", {})
        pm_dict = bundle.get("pass_model") or {}
        self.pass_model = (
            EmpiricalHumanPassModel.from_dict(pm_dict, self.device)
            if "card_logits" in pm_dict
            else None
        )
        self.play = {k: v.to(self.device) for k, v in bundle["play"].items()}
        self.belief = {k: v.to(self.device) for k, v in bundle["belief"].items()}

        # Precompute index tables for zero-overhead sampling
        p_nf = self.play["non_forced"]
        p_val = self.play["is_val"]
        self.play_train_idx = (p_nf & (~p_val)).nonzero(as_tuple=False).ravel()
        self.play_val_idx = (p_nf & p_val).nonzero(as_tuple=False).ravel()

        b_val = self.belief["is_val"]
        b_s0 = self.belief["is_seat0_turn"]
        b_ok = self.belief["out_known"]
        self.bel_train_all = (~b_val).nonzero(as_tuple=False).ravel()
        self.bel_train_s0 = (b_s0 & (~b_val)).nonzero(as_tuple=False).ravel()
        self.bel_train_ok = (b_ok & (~b_val)).nonzero(as_tuple=False).ravel()
        self.bel_val_s0 = (b_s0 & b_val).nonzero(as_tuple=False).ravel()
        self.bel_val_all = b_val.nonzero(as_tuple=False).ravel()

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "HumanMetaBundle":
        raw = torch.load(path, map_location="cpu", weights_only=False)
        return cls(raw, device=device)

    def sample_play_batch(
        self,
        batch_size: int,
        split: str = "train",
        model_rules_id: int | None = 3,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        pool = self.play_train_idx if split == "train" else self.play_val_idx
        sel = pool[torch.randint(0, pool.numel(), (batch_size,), device=self.device, generator=generator)]
        return self._gather_play(sel, model_rules_id=model_rules_id)

    def get_play_split(self, split: str = "val", model_rules_id: int | None = 3) -> dict[str, torch.Tensor]:
        pool = self.play_train_idx if split == "train" else self.play_val_idx
        return self._gather_play(pool, model_rules_id=model_rules_id)

    def _gather_play(self, idx: torch.Tensor, model_rules_id: int | None = 3) -> dict[str, torch.Tensor]:
        tb = _EnvTables.get(self.device)
        d208 = self.play["dense_208"][idx].float()
        s106 = sparse_for_rules_id(self.play["sparse_106"][idx].long(), model_rules_id, 3)
        tac_bits = self.play["tac_bits_52"][idx].view(-1, 4, 13)
        tac24 = unpack_tactical_bits_gpu(tac_bits, tb=tb, out_dtype=torch.float32)
        out = {
            "dense_208": d208,
            "sparse_106": s106,
            "tactical_24": tac24,
            "legal_mask": self.play["legal_mask"][idx],
            "action": self.play["action"][idx].long(),
            "hand_idx": self.play["hand_idx"][idx].long(),
        }
        if "trick_idx" in self.play:
            out["trick_idx"] = self.play["trick_idx"][idx].long()
        if "opp_rating" in self.play:
            out["opp_rating"] = self.play["opp_rating"][idx].long()
        return out

    def sample_belief_batch(
        self,
        batch_size: int,
        split: str = "train",
        scope: str = "all",  # "all" | "seat0" | "out_known"
        qs_oversample: float = 2.0,
        model_rules_id: int | None = 3,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample real PlayOK belief rows with optional ambiguous-Q♠ oversampling."""
        if split == "val":
            pool = self.bel_val_s0 if scope == "seat0" else self.bel_val_all
        elif scope == "seat0":
            pool = self.bel_train_s0
        elif scope == "out_known":
            pool = self.bel_train_ok
        else:
            pool = self.bel_train_all

        if qs_oversample > 1.0 and split == "train":
            q_flags = self.belief["qs_free"][pool]
            weights = torch.where(q_flags, float(qs_oversample), 1.0)
            chosen = torch.multinomial(weights, batch_size, replacement=True, generator=generator)
            sel = pool[chosen]
        else:
            sel = pool[torch.randint(0, pool.numel(), (batch_size,), device=self.device, generator=generator)]
        return self._gather_belief(sel, model_rules_id=model_rules_id)

    def get_belief_split(
        self, split: str = "val", scope: str = "seat0", model_rules_id: int | None = 3
    ) -> dict[str, torch.Tensor]:
        if split == "val":
            pool = self.bel_val_s0 if scope == "seat0" else self.bel_val_all
        elif scope == "seat0":
            pool = self.bel_train_s0
        else:
            pool = self.bel_train_all
        return self._gather_belief(pool, model_rules_id=model_rules_id)

    def _gather_belief(self, idx: torch.Tensor, model_rules_id: int | None = 3) -> dict[str, torch.Tensor]:
        return {
            "dense_208": self.belief["dense_208"][idx].float(),
            "sparse_106": sparse_for_rules_id(self.belief["sparse_106"][idx].long(), model_rules_id, 3),
            "owner": self.belief["owner"][idx].long(),
            "dom_mask": self.belief["dom_mask"][idx],
            "caps": self.belief["caps"][idx].long(),
            "ply": self.belief["ply"][idx].long(),
            "qs_free": self.belief["qs_free"][idx],
        }


def swap_cd_play_obs(
    dense_208: torch.Tensor,
    sparse_106: torch.Tensor,
    tactical_24: torch.Tensor,
    legal_mask: torch.Tensor,
    action: torch.Tensor,
    flip_mask: torch.Tensor | None = None,
    *,
    enforce_post_trick0: bool = True,
    trick_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Clubs<->Diamonds (C<->D) suit-symmetry augmentation for PlayNetGPU tensors.

    Strictly restricted to `trick_idx >= 1` when `enforce_post_trick0=True` (default)
    because `2♣` leads trick 0 and breaks `C<->D` symmetry on trick 0.
    Matches `gpu_env.swap_cd_state_gpu` bit-for-bit across `dense_208`, `sparse_106`,
    `tactical_24`, `legal_mask`, and `action`.
    """
    tb = _EnvTables.get(dense_208.device)

    if enforce_post_trick0:
        if trick_idx is not None:
            eligible = trick_idx.to(dense_208.device) >= 1
        else:
            eligible = sparse_106[:, 97] > tb.trick_idx_sparse_base
        m = eligible if flip_mask is None else (flip_mask.to(dense_208.device, dtype=torch.bool) & eligible)
    else:
        m = flip_mask.to(dense_208.device, dtype=torch.bool) if flip_mask is not None else None

    if sparse_106.dtype == torch.int16:
        lut = tb.cd_bag_lut_i16
    elif sparse_106.dtype == torch.int32:
        lut = tb.cd_bag_lut_i32
    else:
        lut = tb.cd_bag_lut_long

    cp = tb.cd_card_perm
    d_sw = dense_208[:, tb.cd_dense_perm]
    s_sw = lut[sparse_106[:, tb.cd_sparse_col_perm].long()]
    tac_sw = tactical_24[:, cp, :]
    leg_sw = legal_mask[:, cp]
    act_sw = cp[action.long()].to(action.dtype)

    if m is None:
        return d_sw, s_sw, tac_sw, leg_sw, act_sw

    m2 = m.unsqueeze(1)
    m3 = m.view(-1, 1, 1)
    return (
        torch.where(m2, d_sw, dense_208),
        torch.where(m2, s_sw, sparse_106),
        torch.where(m3, tac_sw, tactical_24),
        torch.where(m2, leg_sw, legal_mask),
        torch.where(m, act_sw, action),
    )


class OuterBeliefBlender:
    """Blends `real_frac` (10-20%) real PlayOK human hidden hands into BeliefNet minibatches.

    Drop-in helper for `ml/v9_train.py::run_v9_belief` or standalone `train-outer-belief`:
        blender = OuterBeliefBlender(bundle, real_frac=0.15, qs_oversample=2.0)
        d, s, own, dom = blender.blend(synth_d, synth_s, synth_own, synth_dom)
    """

    def __init__(
        self,
        bundle: HumanMetaBundle,
        real_frac: float = 0.15,
        scope: str = "all",
        qs_oversample: float = 2.0,
        model_rules_id: int = 3,
    ):
        if not (0.0 <= real_frac <= 0.5):
            raise ValueError(f"real_frac should be in [0.0, 0.5], got {real_frac}")
        self.bundle = bundle
        self.real_frac = float(real_frac)
        self.scope = scope
        self.qs_oversample = float(qs_oversample)
        self.model_rules_id = int(model_rules_id)

    def blend(
        self,
        synth_dense: torch.Tensor,
        synth_sparse: torch.Tensor,
        synth_owner: torch.Tensor,
        synth_dom: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = synth_dense.shape[0]
        n_real = int(round(B * self.real_frac))
        if n_real <= 0:
            return synth_dense, synth_sparse, synth_owner, synth_dom
        n_synth = B - n_real
        rb = self.bundle.sample_belief_batch(
            n_real,
            split="train",
            scope=self.scope,
            qs_oversample=self.qs_oversample,
            model_rules_id=self.model_rules_id,
            generator=generator,
        )
        return (
            torch.cat([synth_dense[:n_synth].float(), rb["dense_208"]], dim=0),
            torch.cat([synth_sparse[:n_synth].long(), rb["sparse_106"]], dim=0),
            torch.cat([synth_owner[:n_synth].long(), rb["owner"]], dim=0),
            torch.cat([synth_dom[:n_synth], rb["dom_mask"]], dim=0),
        )


# ---------------------------------------------------------------------------
# 4. Recipe A: Lightweight Human-Meta Opponent PlayNet (`human_meta_play.ihbn`)
# ---------------------------------------------------------------------------

def _fit_logit_temp(logits: torch.Tensor, legal: torch.Tensor, act: torch.Tensor) -> float:
    """Find scalar T > 0 minimizing masked policy NLL on a calibration set."""
    best_t = 1.0
    best_nll = float("inf")
    for ti in range(70, 221, 2):  # 0.70 .. 2.20 step 0.02
        t = ti / 100.0
        masked = (logits / t).masked_fill(~legal, -1e9)
        nll = float(-F.log_softmax(masked, dim=1).gather(1, act.unsqueeze(1)).mean().item())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    # Local 0.005 refinement
    lo = max(0.50, best_t - 0.04)
    hi = min(2.50, best_t + 0.04)
    for k in range(17):
        t = lo + (hi - lo) * (k / 16.0)
        masked = (logits / t).masked_fill(~legal, -1e9)
        nll = float(-F.log_softmax(masked, dim=1).gather(1, act.unsqueeze(1)).mean().item())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return float(best_t)


def _scale_playnet_policy_temp(net: PlayNetGPU, temp: float) -> None:
    """Scale both policy and policy_tactical linear heads by 1/temp (preserves Top-1/Top-2 & value)."""
    if abs(temp - 1.0) < 1e-6:
        return
    inv_t = 1.0 / float(temp)
    with torch.no_grad():
        net.policy.weight.mul_(inv_t)
        net.policy.bias.mul_(inv_t)
        net.policy_tactical.weight.mul_(inv_t)
        net.policy_tactical.bias.mul_(inv_t)


DEFAULT_ELO_ZOO_BANDS: tuple[dict[str, Any], ...] = (
    {"tag": "elo1300_1550", "min_elo": 1300, "max_elo": 1550},
    {"tag": "elo1600_1799", "min_elo": 1600, "max_elo": 1799},
    {"tag": "elo1800p", "min_elo": 1800, "max_elo": 0},
)


def train_human_meta_play(
    bundle_path: str | Path,
    init_play_path: str | Path,
    out_dir: str | Path,
    *,
    device_str: str = "cuda",
    steps: int = 400,
    batch_size: int = 512,
    lr: float = 1e-4,
    weight_decay: float = 1e-3,
    kl_anchor: float = 0.15,
    label_smoothing: float = 0.03,
    freeze_trunk: bool = False,
    qat: bool = True,
    eval_every: int = 25,
    seed: int = 42,
    ema_decay: float = 0.0,
    calibrate_temp: bool = False,
    elo_w1600: float = 1.0,
    elo_w1700: float = 1.0,
    elo_w1800: float = 1.0,
    elo_w1900: float = 1.0,
    min_elo: int = 0,
    max_elo: int = 0,
    min_elo_fallback_rows: int = 256,
    val_min_elo_rows: int = 32,
    cd_symmetry_aug: bool = False,
    out_filename: str = "human_meta_play.ihbn",
) -> dict[str, Any]:
    """Fine-tune a KL-anchored Human-Meta PlayNet opponent on real PlayOK human plays."""
    torch.manual_seed(seed)
    device = torch.device(device_str)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    bundle = HumanMetaBundle.load(bundle_path, device=device)
    init_raw = Path(init_play_path).read_bytes()
    init_hdr = ihbn_mod.read_ihbn(init_raw)
    arch = "v3" if init_hdr["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3 else "v2"
    rules_id = int(init_hdr["rules_id"])

    anchor = frozen_ihbn(init_raw, device)

    def _elo_band_mask(pool: torch.Tensor) -> torch.Tensor:
        elos = bundle.play["opp_rating"][pool]
        mask = torch.ones_like(elos, dtype=torch.bool)
        if min_elo > 0:
            mask = mask & (elos >= int(min_elo))
        if max_elo > 0:
            mask = mask & (elos <= int(max_elo))
        return mask

    # Optional Elo band filtering (`min_elo > 0` and/or `max_elo > 0`) on train pool.
    base_train_pool = bundle.play_train_idx
    n_train_before_elo = int(base_train_pool.numel())
    min_elo_applied = 0
    max_elo_applied = 0
    elo_fallback_boost = 1.0
    if (min_elo > 0 or max_elo > 0) and "opp_rating" in bundle.play:
        band_mask = _elo_band_mask(base_train_pool)
        n_band_rows = int(band_mask.sum().item())
        if n_band_rows >= max(1, int(min_elo_fallback_rows)):
            base_train_pool = base_train_pool[band_mask]
            min_elo_applied = int(min_elo)
            max_elo_applied = int(max_elo)
        elif n_band_rows > 0 and int(min_elo_fallback_rows) <= 0:
            base_train_pool = base_train_pool[band_mask]
            min_elo_applied = int(min_elo)
            max_elo_applied = int(max_elo)
        else:
            # Graceful fallback when strict Elo band corpus is still small: keep all train plays
            # and heavily upweight in-band rows so the model stays well-regularized.
            elo_fallback_boost = max(4.0, float(elo_w1700) * 2.0)
            print(
                f"[human-meta-play] WARN: only {n_band_rows} train plays in Elo band [{min_elo}, {max_elo or 'inf'}] "
                f"(< fallback threshold {min_elo_fallback_rows}); keeping all {n_train_before_elo} train plays "
                f"and upweighting in-band rows by {elo_fallback_boost:.1f}x.",
                flush=True,
            )
    n_train_after_elo = int(base_train_pool.numel())

    # Phase 0C-1 P1: Elo-matched validation split so checkpoint selection aligns with the
    # target clone Elo band (safe fallback to unfiltered val if filtered val < val_min_elo_rows).
    val_pool_all = bundle.play_val_idx
    n_val_before_elo = int(val_pool_all.numel())
    val_pool = val_pool_all
    val_elo_matched = False
    if (min_elo > 0 or max_elo > 0) and "opp_rating" in bundle.play and n_val_before_elo > 0:
        val_mask = _elo_band_mask(val_pool_all)
        n_val_band = int(val_mask.sum().item())
        if n_val_band >= max(1, int(val_min_elo_rows)):
            val_pool = val_pool_all[val_mask]
            val_elo_matched = True
        else:
            print(
                f"[human-meta-play] WARN: only {n_val_band} val plays in Elo band [{min_elo}, {max_elo or 'inf'}] "
                f"(< {val_min_elo_rows}); falling back to unfiltered val split ({n_val_before_elo} rows).",
                flush=True,
            )
    n_val_after_elo = int(val_pool.numel())

    def _make_net() -> PlayNetGPU:
        m = PlayNetGPU(arch=arch, with_aux=False).to(device)
        m.load_from_ihbn(init_raw, allow_wider=False)
        m.qat = qat
        if freeze_trunk:
            for mod in (m.bag, m.l1, m.l2, m.value):
                mod.requires_grad_(False)
            m.bag_bias.requires_grad_(False)
        else:
            # Keep value head frozen so only opponent play policy adapts cleanly
            m.value.requires_grad_(False)
        return m

    def _run_loop(
        train_pool: torch.Tensor,
        eval_data: dict[str, torch.Tensor],
        n_steps: int,
        loop_seed: int,
        verbose: bool,
    ) -> tuple[bytes, bytes, int, dict[str, float]]:
        net = _make_net()
        ema_net = _make_net() if ema_decay > 0.0 else None
        if ema_net is not None:
            ema_net.requires_grad_(False)
            ema_net.load_state_dict(net.state_dict())

        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

        use_elo_weights = (
            elo_w1600 > 1.0
            or elo_w1700 > 1.0
            or elo_w1800 > 1.0
            or elo_w1900 > 1.0
            or elo_fallback_boost > 1.0
        ) and ("opp_rating" in bundle.play)
        sample_weights: torch.Tensor | None = None
        if use_elo_weights:
            pool_elo = bundle.play["opp_rating"][train_pool]
            sample_weights = torch.ones(train_pool.numel(), device=device, dtype=torch.float32)
            for thresh, w in (
                (1600, elo_w1600),
                (1700, elo_w1700),
                (1800, elo_w1800),
                (1900, elo_w1900),
            ):
                if w > 1.0:
                    sample_weights = torch.where(
                        pool_elo >= thresh,
                        torch.maximum(sample_weights, torch.full_like(sample_weights, float(w))),
                        sample_weights,
                    )
            if elo_fallback_boost > 1.0 and (min_elo > 0 or max_elo > 0):
                in_band = _elo_band_mask(train_pool)
                sample_weights = torch.where(
                    in_band,
                    torch.maximum(sample_weights, torch.full_like(sample_weights, float(elo_fallback_boost))),
                    sample_weights,
                )

        has_val = int(eval_data["action"].numel()) > 0

        @torch.no_grad()
        def _eval_split(model: nn.Module) -> dict[str, float]:
            if not has_val:
                return {"val_nll": 0.0, "val_top1": 0.0, "val_top2": 0.0, "val_n": 0}
            model.eval()
            pol, _ = model(eval_data["dense_208"], eval_data["sparse_106"], eval_data["tactical_24"], policy_only=True)
            masked = pol.float().masked_fill(~eval_data["legal_mask"], -1e9)
            logp = F.log_softmax(masked, dim=1)
            act = eval_data["action"]
            nll = float(-logp.gather(1, act.unsqueeze(1)).mean().item())
            top1 = float((masked.argmax(dim=1) == act).float().mean().item())
            top2 = float((masked.topk(2, dim=1).indices == act.unsqueeze(1)).any(dim=1).float().mean().item())
            return {"val_nll": nll, "val_top1": top1, "val_top2": top2, "val_n": int(act.numel())}

        base_m = _eval_split(anchor)
        best_nll = base_m["val_nll"] if has_val else float("inf")
        best_raw_local = init_raw
        best_step_local = 0
        gen = torch.Generator(device=device).manual_seed(loop_seed)

        if verbose:
            print(
                f"[human-meta-play] device={device} arch={arch} freeze_trunk={freeze_trunk} "
                f"ema={ema_decay} cal_T={calibrate_temp} cd_sym={cd_symmetry_aug} "
                f"elo_band=[{min_elo_applied}/{min_elo}, {max_elo_applied}/{max_elo}] val_matched={val_elo_matched} "
                f"elo_w=({elo_w1600},{elo_w1700},{elo_w1800},{elo_w1900}) "
                f"train_n={train_pool.numel()} val_n={eval_data['action'].numel()} | "
                f"base val_nll={base_m['val_nll']:.4f} val_top1={base_m['val_top1']*100:.2f}%"
            )

        for step in range(1, n_steps + 1):
            net.train()
            if sample_weights is not None:
                chosen = torch.multinomial(sample_weights, batch_size, replacement=True, generator=gen)
                sel = train_pool[chosen]
            else:
                sel = train_pool[torch.randint(0, train_pool.numel(), (batch_size,), device=device, generator=gen)]
            batch = bundle._gather_play(sel, model_rules_id=rules_id)
            d_in = batch["dense_208"]
            s_in = batch["sparse_106"]
            tac_in = batch["tactical_24"]
            legal = batch["legal_mask"]
            act = batch["action"]
            if cd_symmetry_aug:
                flip_m = torch.rand(act.shape[0], device=device, generator=gen) < 0.5
                d_in, s_in, tac_in, legal, act = swap_cd_play_obs(
                    d_in,
                    s_in,
                    tac_in,
                    legal,
                    act,
                    flip_mask=flip_m,
                    enforce_post_trick0=True,
                    trick_idx=batch.get("trick_idx"),
                )

            pol, _ = net(d_in, s_in, tac_in, policy_only=True)

            masked = pol.float().masked_fill(~legal, -1e9)
            logp = F.log_softmax(masked, dim=1)
            nll_hard = -logp.gather(1, act.unsqueeze(1)).squeeze(1)

            if label_smoothing > 0.0:
                legal_f = legal.float()
                n_leg = legal_f.sum(dim=1).clamp_min(1.0)
                ce_unif = -(logp * legal_f).sum(dim=1) / n_leg
                ce = ((1.0 - label_smoothing) * nll_hard + label_smoothing * ce_unif).mean()
            else:
                ce = nll_hard.mean()

            if kl_anchor > 0.0:
                with torch.no_grad():
                    a_pol, _ = anchor(d_in, s_in, tac_in, policy_only=True)
                    a_masked = a_pol.float().masked_fill(~legal, -1e9)
                    a_logp = F.log_softmax(a_masked, dim=1)
                    a_p = a_logp.exp() * legal.float()
                kl = (a_p * (a_logp - logp).masked_fill(~legal, 0.0)).sum(dim=1).mean()
            else:
                kl = torch.zeros((), device=device)

            loss = ce + kl_anchor * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            if ema_net is not None:
                with torch.no_grad():
                    # Warm up EMA decay early so step 1..50 don't lag at anchor
                    d = min(ema_decay, (1.0 + step) / (10.0 + step))
                    for p_ema, p in zip(ema_net.parameters(), net.parameters()):
                        p_ema.mul_(d).add_(p, alpha=1.0 - d)

            eval_model = ema_net if ema_net is not None else net
            if step % eval_every == 0 or step == n_steps:
                vm = _eval_split(eval_model)
                tag = ""
                if (not has_val) or (vm["val_nll"] < best_nll):
                    best_nll = vm["val_nll"]
                    best_step_local = step
                    best_raw_local = eval_model.export_ihbn(rules_id)
                    ihbn_mod.read_ihbn(best_raw_local)
                    tag = " *BEST*"
                if verbose:
                    print(
                        f"  step {step:4d}/{n_steps}: ce={ce.item():.4f} kl={kl.item():.4f} | "
                        f"val_nll={vm['val_nll']:.4f} val_top1={vm['val_top1']*100:.2f}%{tag}"
                    )

        latest_model = ema_net if ema_net is not None else net
        latest_raw_local = latest_model.export_ihbn(rules_id)
        ihbn_mod.read_ihbn(latest_raw_local)
        return best_raw_local, latest_raw_local, best_step_local, base_m

    val_data = bundle._gather_play(val_pool, model_rules_id=rules_id)
    best_raw, latest_raw, best_step, base_metrics = _run_loop(
        base_train_pool, val_data, steps, seed, verbose=True
    )

    calibrated_temp = 1.0
    if calibrate_temp:
        # Fit scalar logit temperature T strictly on an internal 85/15 hand-grouped split of TRAIN ONLY
        # (zero access to val_data / locked PlayOK validation hands!).
        tr_idx = base_train_pool
        tr_hidx = bundle.play["hand_idx"][tr_idx]
        uniq_h = torch.unique(tr_hidx)
        if uniq_h.numel() >= 4:
            g_split = torch.Generator(device="cpu").manual_seed(seed + 7919)
            perm = torch.randperm(uniq_h.numel(), generator=g_split).to(device)
            n_cal_h = max(1, int(round(uniq_h.numel() * 0.15)))
            cal_hands = uniq_h[perm[:n_cal_h]]
            is_cal = torch.isin(tr_hidx, cal_hands)
            fit_pool = tr_idx[~is_cal]
            cal_pool = tr_idx[is_cal]
            if fit_pool.numel() > 0 and cal_pool.numel() > 0:
                cal_data = bundle._gather_play(cal_pool, model_rules_id=rules_id)
                cal_steps = max(eval_every, best_step if best_step > 0 else steps)
                _, cal_latest_raw, _, _ = _run_loop(fit_pool, cal_data, cal_steps, seed + 17, verbose=False)
                cal_net = frozen_ihbn(cal_latest_raw, device)
                with torch.no_grad():
                    c_pol, _ = cal_net(cal_data["dense_208"], cal_data["sparse_106"], cal_data["tactical_24"], policy_only=True)
                    calibrated_temp = _fit_logit_temp(c_pol.float(), cal_data["legal_mask"], cal_data["action"])
                print(
                    f"[human-meta-play] internal train-only calibration ({n_cal_h} train hands, {cal_pool.numel()} plays): "
                    f"T={calibrated_temp:.3f} (val untouched)"
                )
                # Apply calibrated scalar temperature to best checkpoint and re-export bit-exact .ihbn
                cal_export = _make_net()
                cal_export.load_from_ihbn(best_raw, allow_wider=False)
                _scale_playnet_policy_temp(cal_export, calibrated_temp)
                best_raw = cal_export.export_ihbn(rules_id)
                ihbn_mod.read_ihbn(best_raw)

    out_best = out_p / out_filename
    out_latest = out_p / (Path(out_filename).stem + "_latest.ihbn")
    out_best.write_bytes(best_raw)
    out_latest.write_bytes(latest_raw)

    # Verify quantized exported `.ihbn` on Elo-matched (and unfiltered) held-out PlayOK val split!
    best_qnet = frozen_ihbn(best_raw, device)

    @torch.no_grad()
    def _eval_q_dict(ev: dict[str, torch.Tensor]) -> dict[str, float]:
        if int(ev["action"].numel()) <= 0:
            return {"val_nll": 0.0, "val_top1": 0.0, "val_top2": 0.0, "val_n": 0}
        pol, _ = best_qnet(ev["dense_208"], ev["sparse_106"], ev["tactical_24"], policy_only=True)
        masked = pol.float().masked_fill(~ev["legal_mask"], -1e9)
        logp = F.log_softmax(masked, dim=1)
        act = ev["action"]
        return {
            "val_nll": float(-logp.gather(1, act.unsqueeze(1)).mean().item()),
            "val_top1": float((masked.argmax(dim=1) == act).float().mean().item()),
            "val_top2": float((masked.topk(2, dim=1).indices == act.unsqueeze(1)).any(dim=1).float().mean().item()),
            "val_n": int(act.numel()),
        }

    best_q_metrics = _eval_q_dict(val_data)
    best_q_all_val = (
        _eval_q_dict(bundle._gather_play(val_pool_all, model_rules_id=rules_id))
        if val_elo_matched
        else best_q_metrics
    )
    summary = {
        "recipe": "train-human-play",
        "base": base_metrics,
        "best_step": best_step,
        "ema_decay": ema_decay,
        "calibrated_temp": calibrated_temp,
        "cd_symmetry_aug": cd_symmetry_aug,
        "min_elo_requested": int(min_elo),
        "min_elo_applied": int(min_elo_applied),
        "max_elo_requested": int(max_elo),
        "max_elo_applied": int(max_elo_applied),
        "val_elo_matched": bool(val_elo_matched),
        "n_train_rows_before_elo": n_train_before_elo,
        "n_train_rows_after_elo": n_train_after_elo,
        "n_val_rows_before_elo": n_val_before_elo,
        "n_val_rows_after_elo": n_val_after_elo,
        "elo_w1600": elo_w1600,
        "elo_w1700": elo_w1700,
        "elo_w1800": elo_w1800,
        "elo_w1900": elo_w1900,
        "best_quantized": best_q_metrics,
        "best_quantized_all_val": best_q_all_val,
        "exported_ihbn": str(out_best),
        "latest_ihbn": str(out_latest),
    }
    (out_p / f"{Path(out_filename).stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_p / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def refresh_gm_human_clones(
    *,
    input_paths: list[str | Path] | None = None,
    val_manifest_path: str | Path = REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json",
    val_source_path: str | Path | None = None,
    init_play_path: str | Path = REPO_ROOT / "models" / "play.ihbn",
    out_dir: str | Path = REPO_ROOT / "ml" / "checkpoints" / "gm_human_clones",
    min_elo: int = 1700,
    max_elo: int = 0,
    extra_gm_min_elos: tuple[int, ...] | list[int] = (),
    min_elo_fallback_rows: int = 256,
    val_min_elo_rows: int = 32,
    elo_w1600: float = 1.5,
    elo_w1700: float = 2.5,
    elo_w1800: float = 3.5,
    elo_w1900: float = 4.5,
    train_elo_zoo: bool = False,
    elo_zoo_bands: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    cd_symmetry_aug: bool = True,
    steps: int = 600,
    batch_size: int = 512,
    lr: float = 1e-4,
    kl_anchor: float = 0.15,
    label_smoothing: float = 0.03,
    ema_decay: float = 0.99,
    calibrate_temp: bool = True,
    qat: bool = True,
    eval_every: int = 50,
    bot_usernames: frozenset[str] = frozenset({"nickitak"}),
    fallback_pass_bundle_path: str | Path | None = None,
    device_str: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Automatic zero-leakage GM Human Clone & 3-Clone Elo Zoo refresh hook.

    1. Ingests latest `playok_spectated_hands.jsonl` + `live_hands*.jsonl` via read-only
       `ml/human_data_pipeline.py` (`merge_human_logs`, `load_or_build_locked_val_uids`,
       `export_training_shards`) with hard zero-overlap verification against
       `locked_playok_val_uids.json`.
    2. Fits fresh `EmpiricalHumanPassModel` on non-val real passes (preserving fallback pass
       model if spectator-only inputs contain zero seat-0 passes).
    3. Retrains a fresh GM-filtered (`min_elo`, Elo-weighted) `HumanPlayNet` with exact
       post-trick-0 `C<->D` suit-symmetry augmentation, EMA, Elo-matched validation selection,
       and train-only temperature calibration (`human_meta_play_gm{min_elo}.ihbn`).
    4. When `train_elo_zoo=True`, also trains the 3-clone Elo zoo (`1300-1550`, `1600-1799`,
       `1800+`) so `GPUHumanCloneZoo` gets realistic multi-skill human diversity.
    """
    import human_data_pipeline as hdp

    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    resolved_inputs: list[Path] = []
    if input_paths:
        for p in input_paths:
            pp = Path(p)
            if pp.is_file():
                resolved_inputs.append(pp)
    else:
        for cand in (
            REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl",
            REPO_ROOT / "ml" / "data" / "live_hands.jsonl",
            Path("/vol/data/playok_spectated_hands.jsonl"),
            Path("/vol/data/live_hands_all.jsonl"),
            Path("/vol/data/live_hands.jsonl"),
            *hdp.discover_default_inputs(),
        ):
            if cand.is_file() and cand.resolve() not in {x.resolve() for x in resolved_inputs}:
                resolved_inputs.append(cand)

    if not resolved_inputs:
        raise FileNotFoundError("refresh_gm_human_clones: no PlayOK JSONL input files found")

    val_manifest_p = Path(val_manifest_path)
    if not val_manifest_p.is_file() and Path("/vol/data/locked_playok_val_uids.json").is_file():
        val_manifest_p = Path("/vol/data/locked_playok_val_uids.json")
    val_source_p = Path(val_source_path) if val_source_path else None
    locked_val_uids = hdp.load_or_build_locked_val_uids(
        val_source_path=val_source_p,
        manifest_path=val_manifest_p,
        seed=hdp.DEFAULT_VAL_SEED,
        val_frac=hdp.DEFAULT_VAL_FRAC,
    )

    all_hands, pass_samples_train, merge_info = hdp.merge_human_logs(
        input_paths=resolved_inputs,
        locked_val_uids=locked_val_uids,
        bot_usernames=bot_usernames,
        exclude_hash_val=True,
        seed=hdp.DEFAULT_VAL_SEED,
        val_frac=hdp.DEFAULT_VAL_FRAC,
    )
    stats = hdp.compute_dataset_stats(
        all_hands=all_hands,
        locked_val_uids=locked_val_uids,
        exclude_hash_val=True,
        seed=hdp.DEFAULT_VAL_SEED,
        val_frac=hdp.DEFAULT_VAL_FRAC,
    )

    tag = f"gm{int(min_elo)}" if int(min_elo) > 0 else "all"
    out_train_jsonl = out_p / f"human_hands_{tag}_train.jsonl"
    out_bundle_pt = out_p / f"human_play_{tag}_bundle.pt"
    bundle_meta = hdp.export_training_shards(
        all_hands=all_hands,
        pass_samples_train=pass_samples_train,
        locked_val_uids=locked_val_uids,
        out_train_jsonl=out_train_jsonl,
        out_bundle_pt=out_bundle_pt,
        exclude_hash_val=True,
        seed=hdp.DEFAULT_VAL_SEED,
        val_frac=hdp.DEFAULT_VAL_FRAC,
        device=torch.device("cpu"),
    )

    # Hard zero-leakage check on exported training JSONL vs locked_val_uids
    exported_train_uids: set[str] = set()
    with open(out_train_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            exported_train_uids.add(str(json.loads(line)["hand_uid"]))
    overlap = exported_train_uids & locked_val_uids
    assert len(overlap) == 0, f"GM refresh leakage detected: {len(overlap)} locked val UIDs in train JSONL!"

    # If spectator-only inputs had zero seat-0 passes, optionally carry forward EmpiricalHumanPassModel
    # from a fallback bundle so GPUHumanCloneZoo always has a calibrated pass model ready.
    if not pass_samples_train and fallback_pass_bundle_path and Path(fallback_pass_bundle_path).is_file():
        fb_raw = torch.load(fallback_pass_bundle_path, map_location="cpu", weights_only=False)
        if isinstance(fb_raw.get("pass_model"), dict) and "card_logits" in fb_raw["pass_model"]:
            cur_bundle = torch.load(out_bundle_pt, map_location="cpu", weights_only=False)
            cur_bundle["pass_model"] = fb_raw["pass_model"]
            cur_bundle["pass_fit_info"] = fb_raw.get("pass_fit_info", {})
            torch.save(cur_bundle, out_bundle_pt)

    play_summary = train_human_meta_play(
        bundle_path=out_bundle_pt,
        init_play_path=init_play_path,
        out_dir=out_p,
        device_str=device_str,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        kl_anchor=kl_anchor,
        label_smoothing=label_smoothing,
        qat=qat,
        eval_every=eval_every,
        seed=seed,
        ema_decay=ema_decay,
        calibrate_temp=calibrate_temp,
        elo_w1600=elo_w1600,
        elo_w1700=elo_w1700,
        elo_w1800=elo_w1800,
        elo_w1900=elo_w1900,
        min_elo=min_elo,
        max_elo=max_elo,
        min_elo_fallback_rows=min_elo_fallback_rows,
        val_min_elo_rows=val_min_elo_rows,
        cd_symmetry_aug=cd_symmetry_aug,
        out_filename=f"human_meta_play_{tag}.ihbn",
    )

    extra_gm_summaries: dict[str, Any] = {}
    extra_gm_ihbns: dict[str, str] = {}
    for ei, ex_elo_raw in enumerate(extra_gm_min_elos or ()):
        ex_elo = int(ex_elo_raw)
        if ex_elo <= 0 or ex_elo == int(min_elo):
            continue
        ex_tag = f"gm{ex_elo}"
        ex_sum = train_human_meta_play(
            bundle_path=out_bundle_pt,
            init_play_path=init_play_path,
            out_dir=out_p,
            device_str=device_str,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            kl_anchor=kl_anchor,
            label_smoothing=label_smoothing,
            qat=qat,
            eval_every=eval_every,
            seed=seed + 37 * (ei + 1),
            ema_decay=ema_decay,
            calibrate_temp=calibrate_temp,
            elo_w1600=elo_w1600,
            elo_w1700=elo_w1700,
            elo_w1800=elo_w1800,
            elo_w1900=elo_w1900,
            min_elo=ex_elo,
            max_elo=0,
            min_elo_fallback_rows=min_elo_fallback_rows,
            val_min_elo_rows=val_min_elo_rows,
            cd_symmetry_aug=cd_symmetry_aug,
            out_filename=f"human_meta_play_{ex_tag}.ihbn",
        )
        extra_gm_summaries[ex_tag] = ex_sum
        extra_gm_ihbns[ex_tag] = str(ex_sum["exported_ihbn"])

    elo_zoo_summaries: dict[str, Any] = {}
    elo_zoo_ihbns: list[str] = []
    if train_elo_zoo:
        bands = list(elo_zoo_bands) if elo_zoo_bands is not None else list(DEFAULT_ELO_ZOO_BANDS)
        for bi, band in enumerate(bands):
            b_tag = str(band["tag"])
            b_min = int(band.get("min_elo", 0))
            b_max = int(band.get("max_elo", 0))
            # Bounded lower/mid bands use uniform sampling within band; top open-ended band keeps GM Elo weighting
            use_gm_w = (b_max == 0 and b_min >= 1700)
            b_sum = train_human_meta_play(
                bundle_path=out_bundle_pt,
                init_play_path=init_play_path,
                out_dir=out_p,
                device_str=device_str,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                kl_anchor=kl_anchor,
                label_smoothing=label_smoothing,
                qat=qat,
                eval_every=eval_every,
                seed=seed + 101 * (bi + 1),
                ema_decay=ema_decay,
                calibrate_temp=calibrate_temp,
                elo_w1600=elo_w1600 if use_gm_w else 1.0,
                elo_w1700=elo_w1700 if use_gm_w else 1.0,
                elo_w1800=elo_w1800 if use_gm_w else 1.0,
                elo_w1900=elo_w1900 if use_gm_w else 1.0,
                min_elo=b_min,
                max_elo=b_max,
                min_elo_fallback_rows=min_elo_fallback_rows,
                val_min_elo_rows=val_min_elo_rows,
                cd_symmetry_aug=cd_symmetry_aug,
                out_filename=f"human_meta_play_{b_tag}.ihbn",
            )
            elo_zoo_summaries[b_tag] = b_sum
            elo_zoo_ihbns.append(str(b_sum["exported_ihbn"]))

    artifacts: dict[str, Any] = {
        "human_play_ihbn": play_summary["exported_ihbn"],
        "human_bundle_pt": str(out_bundle_pt),
        "human_train_jsonl": str(out_train_jsonl),
    }
    if extra_gm_ihbns:
        artifacts["extra_gm_play_ihbns"] = extra_gm_ihbns
        for ex_tag, ex_path in extra_gm_ihbns.items():
            artifacts[f"human_play_{ex_tag}_ihbn"] = ex_path
    if elo_zoo_ihbns:
        artifacts["elo_zoo_play_ihbns"] = elo_zoo_ihbns
        artifacts["human_play_paths"] = ",".join(elo_zoo_ihbns)

    summary = {
        "recipe": "refresh-gm-clones",
        "elapsed_sec": round(time.time() - t0, 2),
        "inputs": [str(p) for p in resolved_inputs],
        "locked_val_manifest": str(val_manifest_p),
        "n_locked_val_uids": len(locked_val_uids),
        "zero_leakage_overlap": len(overlap),
        "merge_info": merge_info,
        "dataset_stats": stats,
        "bundle_meta": bundle_meta,
        "play_summary": play_summary,
        "extra_gm_summaries": extra_gm_summaries,
        "elo_zoo_summaries": elo_zoo_summaries,
        "artifacts": artifacts,
    }
    (out_p / "gm_refresh_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 5. Recipe B: Outer-Learning BeliefNet (10-20% Real PlayOK Blend + League)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_outer_belief_rollout(
    play_net: nn.Module,
    pass_net: nn.Module,
    human_pass: EmpiricalHumanPassModel,
    human_play: nn.Module | None,
    B: int,
    rules_id: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect simulated BeliefNet trajectories mixing strong bots + Empirical PlayOK Humans."""
    p_rid = getattr(play_net, "ihbn_rules_id", rules_id)
    h_rid = getattr(human_play, "ihbn_rules_id", rules_id) if human_play is not None else rules_id
    pass_rid = getattr(pass_net, "ihbn_rules_id", 2)
    tb = _EnvTables.get(device)

    pre_hands, pdir, mscores = deal_hands_gpu(B, device, rules_id=rules_id, target_score=75, generator=generator)
    # Seat 0 uses shipped PassNet; seats 1..3 are 40% PassNet, 20% heuristic, 40% EmpiricalHumanPassModel!
    passes = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
    for seat in range(4):
        h52, g54, hc13 = encode_pass_obs_gpu(pre_hands, seat, pdir, mscores, target_score=75, rules_id=pass_rid)
        best_t = pass_net(h52, g54, hc13, pdir).argmax(dim=1)
        passes[:, seat, :] = hc13.gather(1, tb.triples[best_t])

    n_bot = int(B * 0.40)
    n_heur = int(B * 0.20)
    if n_heur > 0:
        gp = heuristic_pass_gpu(pre_hands[n_bot : n_bot + n_heur], pdir[n_bot : n_bot + n_heur])
        passes[n_bot : n_bot + n_heur, 1:] = gp[:, 1:]
    if n_bot + n_heur < B:
        hp = human_pass.sample(pre_hands[n_bot + n_heur :], pdir[n_bot + n_heur :], generator=generator)
        passes[n_bot + n_heur :, 1:] = hp[:, 1:]

    state = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=rules_id, target_score=75)
    heur_sl = slice(n_bot, n_bot + n_heur)
    hum_sl = slice(n_bot + n_heur, B)
    heur_view = state.batch_view(heur_sl) if n_heur > 0 else None
    hum_view = state.batch_view(hum_sl) if (B - (n_bot + n_heur)) > 0 else None

    d_list, s_list, o_list, dm_list = [], [], [], []
    for ply in range(48):
        actor = state.current_actor
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)

        # Record seat-0 observations (where seat 0 reads bot/heur/human opponents!)
        m0 = actor == 0
        if m0.any():
            idx0 = m0.nonzero(as_tuple=False).ravel()
            my_hand0 = state.hands[idx0, 0]
            unseen0 = (~my_hand0) & (~state.played_bool[idx0])
            own0 = torch.where(unseen0, state.card_owner_abs[idx0].long() - 1, -1).to(torch.int8)
            c_sp = s106[idx0, :52]
            is_dom = (c_sp >= 208) & (c_sp < 572)
            dom0 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
            d_list.append(d208[idx0])
            s_list.append(s106[idx0])
            o_list.append(own0)
            dm_list.append(dom0)

        # Choose actions for all seats
        sp_p = sparse_for_rules_id(s106, p_rid, rules_id)
        pol, _ = play_net(d208, sp_p, tac24, policy_only=True)
        act = pol.masked_fill(~legal, -1e9).argmax(dim=1)

        if heur_view is not None:
            is_opp_h = actor[heur_sl] != 0
            if is_opp_h.any():
                act_h = heuristic_play_gpu(heur_view, legal[heur_sl], human_meta=False)
                act[heur_sl] = torch.where(is_opp_h, act_h, act[heur_sl])

        if hum_view is not None:
            is_opp_hm = actor[hum_sl] != 0
            if is_opp_hm.any():
                if human_play is not None:
                    sp_hm = sparse_for_rules_id(s106[hum_sl], h_rid, rules_id)
                    hpol, _ = human_play(d208[hum_sl], sp_hm, tac24[hum_sl], policy_only=True)
                    probs = F.softmax(hpol.float().masked_fill(~legal[hum_sl], -1e9), dim=1)
                    act_hm = torch.multinomial(probs, 1, generator=generator).squeeze(1)
                else:
                    act_hm = heuristic_play_gpu(hum_view, legal[hum_sl], human_meta=True)
                act[hum_sl] = torch.where(is_opp_hm, act_hm, act[hum_sl])

        step_gpu(state, act)

    return (
        torch.cat(d_list, dim=0),
        torch.cat(s_list, dim=0),
        torch.cat(o_list, dim=0),
        torch.cat(dm_list, dim=0),
    )


def train_outer_belief(
    bundle_path: str | Path,
    init_belief_path: str | Path,
    play_model_path: str | Path,
    pass_model_path: str | Path,
    out_dir: str | Path,
    *,
    human_play_path: str | Path | None = None,
    device_str: str = "cuda",
    iters: int = 200,
    rollout_games: int = 512,
    minibatch_size: int = 2048,
    real_frac: float = 0.15,
    real_scope: str = "all",
    qs_oversample: float = 2.0,
    lr: float = 2e-5,
    kl_anchor: float = 0.15,
    qs_weight: float = 2.0,
    brier_weight: float = 0.25,
    qat: bool = True,
    eval_every: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Outer-Learning BeliefNet: blend 10-20% real PlayOK hands into Sinkhorn belief updates."""
    torch.manual_seed(seed)
    device = torch.device(device_str)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    bundle = HumanMetaBundle.load(bundle_path, device=device)
    init_raw = Path(init_belief_path).read_bytes()
    init_hdr = ihbn_mod.read_ihbn(init_raw)
    rules_id = int(init_hdr["rules_id"])

    anchor = frozen_ihbn(init_raw, device)
    play_net = frozen_ihbn(Path(play_model_path).read_bytes(), device)
    pass_net = frozen_ihbn(Path(pass_model_path).read_bytes(), device)
    human_play = frozen_ihbn(Path(human_play_path).read_bytes(), device) if human_play_path else None

    net = BeliefNetGPU().to(device)
    net.load_from_ihbn(init_raw)
    net.qat = qat

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, iters), eta_min=lr * 0.1)

    blender = OuterBeliefBlender(
        bundle,
        real_frac=real_frac,
        scope=real_scope,
        qs_oversample=qs_oversample,
        model_rules_id=rules_id,
    )

    val_real = bundle.get_belief_split("val", scope="seat0", model_rules_id=rules_id)
    gen_val = torch.Generator(device=device).manual_seed(seed + 999)
    val_synth_d, val_synth_s, val_synth_o, val_synth_dm = _collect_outer_belief_rollout(
        play_net, pass_net, bundle.pass_model, human_play, B=64, rules_id=rules_id, device=device, generator=gen_val
    )

    @torch.no_grad()
    def _eval_belief(model: nn.Module) -> dict[str, float]:
        model.eval()
        logits_r = model(val_real["dense_208"], val_real["sparse_106"])
        _, info_r = exact_dp_belief_loss_gpu(logits_r, val_real["owner"], val_real["dom_mask"])
        logits_s = model(val_synth_d, sparse_for_rules_id(val_synth_s, rules_id, rules_id))
        _, info_s = exact_dp_belief_loss_gpu(logits_s, val_synth_o, val_synth_dm)
        return {
            "real_nll": float(info_r["per_card_nll"]),
            "real_qs_brier": float(info_r["qs_brier"]),
            "synth_nll": float(info_s["per_card_nll"]),
            "synth_qs_brier": float(info_s["qs_brier"]),
        }

    base_eval = _eval_belief(anchor)
    best_score = base_eval["real_nll"] + 0.5 * base_eval["real_qs_brier"] + 0.5 * base_eval["synth_nll"]
    best_raw = init_raw
    best_iter = 0
    gen = torch.Generator(device=device).manual_seed(seed)

    print(
        f"[outer-belief] device={device} real_frac={real_frac:.2f} scope={real_scope} "
        f"qs_oversample={qs_oversample} | base real_nll={base_eval['real_nll']:.4f} "
        f"real_qsB={base_eval['real_qs_brier']:.4f} synth_nll={base_eval['synth_nll']:.4f}"
    )

    for it in range(1, iters + 1):
        sd, ss, so, sdm = _collect_outer_belief_rollout(
            play_net, pass_net, bundle.pass_model, human_play,
            B=rollout_games, rules_id=rules_id, device=device, generator=gen,
        )
        n_tot = sd.shape[0]
        perm = torch.randperm(n_tot, device=device, generator=gen)
        net.train()
        losses = []
        for off in range(0, n_tot, minibatch_size):
            mb_idx = perm[off : off + minibatch_size]
            if mb_idx.numel() < 32:
                continue
            d_b, s_b, o_b, dm_b = blender.blend(
                sd[mb_idx], ss[mb_idx], so[mb_idx], sdm[mb_idx], generator=gen
            )
            logits = net(d_b, s_b)
            loss_sk, info_sk = sinkhorn_belief_loss_gpu(
                logits, o_b, dm_b, qs_weight=qs_weight, brier_weight=brier_weight, diagnostics=True
            )
            if kl_anchor > 0.0:
                with torch.no_grad():
                    a_logits = anchor(d_b, s_b)
                    allowed_free = (
                        torch.stack([(dm_b.long() & 1) != 0, (dm_b.long() & 2) != 0, (dm_b.long() & 4) != 0], dim=2)
                        & info_sk["free"][:, :, None]
                    )
                    p_anc, _ = sinkhorn_marginals(a_logits.float().view(-1, 52, 3), allowed_free, info_sk["caps"])
                p_stu = info_sk["marginals"].clamp_min(1e-12)
                kl_cell = (p_anc * (torch.log(p_anc.clamp_min(1e-12)) - torch.log(p_stu))).sum(dim=2)
                kl = (kl_cell * info_sk["free"].float()).sum() / info_sk["free"].float().sum().clamp_min(1.0)
            else:
                kl = torch.zeros((), device=device)

            loss = loss_sk + kl_anchor * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        if it % eval_every == 0 or it == iters:
            ev = _eval_belief(net)
            score = ev["real_nll"] + 0.5 * ev["real_qs_brier"] + 0.5 * ev["synth_nll"]
            tag = ""
            if score < best_score:
                best_score = score
                best_iter = it
                best_raw = net.export_ihbn(rules_id)
                ihbn_mod.read_ihbn(best_raw)
                (out_p / "belief_outer.ihbn").write_bytes(best_raw)
                tag = " *BEST*"
            print(
                f"  iter {it:4d}/{iters}: loss={np.mean(losses):.4f} | "
                f"real_nll={ev['real_nll']:.4f} real_qsB={ev['real_qs_brier']:.4f} | "
                f"synth_nll={ev['synth_nll']:.4f} synth_qsB={ev['synth_qs_brier']:.4f}{tag}"
            )

    latest_raw = net.export_ihbn(rules_id)
    ihbn_mod.read_ihbn(latest_raw)
    (out_p / "belief_outer_latest.ihbn").write_bytes(latest_raw)
    if not (out_p / "belief_outer.ihbn").is_file():
        (out_p / "belief_outer.ihbn").write_bytes(best_raw)

    best_q = _eval_belief(frozen_ihbn(best_raw, device))
    summary = {
        "recipe": "train-outer-belief",
        "real_frac": real_frac,
        "base": base_eval,
        "best_iter": best_iter,
        "best_quantized": best_q,
        "exported_ihbn": str(out_p / "belief_outer.ihbn"),
    }
    (out_p / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 6. CLI (pack / inspect / train-human-play / train-outer-belief)
# ---------------------------------------------------------------------------

def cmd_inspect(bundle_path: str | Path, device_str: str = "cpu") -> int:
    device = torch.device(device_str)
    b = HumanMetaBundle.load(bundle_path, device=device)
    size_mb = Path(bundle_path).stat().st_size / (1024 * 1024)
    m = b.meta
    print("=" * 80)
    print(f"HUMAN-META BUNDLE: {bundle_path} ({size_mb:.2f} MB)")
    print("=" * 80)
    print(
        f"Hands: {m['n_clean_hands']} clean ({m['n_train_hands']} train / {m['n_val_hands']} val, "
        f"val_frac={m['val_frac']}, seed={m['seed']})"
    )
    print(
        f"Play Pack (real PlayOK humans): {m['n_play_rows']:,} total plays | "
        f"non-forced: {m['n_play_nf_train']:,} train / {m['n_play_nf_val']:,} val"
    )
    print(
        f"Belief Pack (exact hidden hands): {m['n_belief_rows']:,} total states "
        f"(seat-0 POV: {m['n_belief_s0_train']:,} train / {m['n_belief_s0_val']:,} val | "
        f"ambiguous Q♠: {m['n_belief_qs_free']:,})"
    )
    # Smoke-test OuterBeliefBlender & EmpiricalHumanPassModel
    pb = b.sample_play_batch(64, split="train")
    bb = b.sample_belief_batch(64, split="train", qs_oversample=2.0)
    gen = torch.Generator(device=device).manual_seed(7)
    pre, pdir, _ = deal_hands_gpu(2000, device, rules_id=3, target_score=75, generator=gen)
    pdir = torch.arange(2000, device=device, dtype=torch.long) % 3
    emp_passes = b.pass_model.sample(pre, pdir, generator=gen).reshape(-1, 3).cpu().numpy()
    synth_passes = human_meta_pass_gpu(pre).reshape(-1, 3).cpu().numpy()
    st_real = b.pass_fit_info["real_stats"]
    st_emp = summarize_pass_triples(emp_passes)
    st_syn = summarize_pass_triples(synth_passes)

    print("\nEmpiricalHumanPassModel vs Real PlayOK vs old synthetic human_meta_pass_gpu:")
    print(f"{'Metric':<22} {'Real PlayOK':>13} {'Fitted Emp':>13} {'Old Synth':>13}")
    print("-" * 64)
    for lbl, k, pct in (
        ("Q♠ passed", "qs_pass_rate", True),
        ("A♠/K♠ passed", "ak_spades_rate", True),
        ("A♥ passed", "ah_pass_rate", True),
        ("K♥ passed", "kh_pass_rate", True),
        ("2♣ passed", "2c_pass_rate", True),
        ("3-Same-Suit dump", "same_suit_3_rate", True),
        ("Avg High ♥ (QKA)", "avg_high_hearts", False),
        ("Avg Mid ♥ (7-J)", "avg_mid_hearts", False),
        ("Avg Low ♥ (2-6)", "avg_low_hearts", False),
        ("Avg High C/D", "avg_high_minors", False),
        ("Avg Low non-♥", "avg_low_non_hearts", False),
        ("Share Clubs", "share_clubs", True),
        ("Share Diamonds", "share_diamonds", True),
        ("Share Spades", "share_spades", True),
        ("Share Hearts", "share_hearts", True),
    ):
        if pct:
            print(f"{lbl:<22} {st_real[k]*100:12.1f}% {st_emp[k]*100:12.1f}% {st_syn[k]*100:12.1f}%")
        else:
            print(f"{lbl:<22} {st_real[k]:13.3f} {st_emp[k]:13.3f} {st_syn[k]:13.3f}")

    gap_keys = [
        "qs_pass_rate", "as_pass_rate", "ks_pass_rate", "ah_pass_rate",
        "kh_pass_rate", "qh_pass_rate", "2c_pass_rate", "same_suit_3_rate",
        "avg_high_hearts", "avg_mid_hearts", "avg_low_hearts", "avg_high_minors",
    ]
    l1_old = sum(abs(st_syn[k] - st_real[k]) for k in gap_keys) / len(gap_keys)
    l1_new = sum(abs(st_emp[k] - st_real[k]) for k in gap_keys) / len(gap_keys)
    print(f"\nReality Gap L1: old human_meta_pass_gpu={l1_old:.4f} -> fitted EmpiricalHumanPassModel={l1_new:.4f}")
    print(
        f"Sampler smoke-test OK: play_batch tac24={tuple(pb['tactical_24'].shape)}, "
        f"belief_batch owner={tuple(bb['owner'].shape)}, qs_free_frac={bb['qs_free'].float().mean():.2f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PlayOK Human-Meta Pipeline & Outer-Learning Blender")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack live_hands.jsonl into compact train/val .pt bundle")
    p_pack.add_argument("--input", default="/tmp/live_hands_all.jsonl")
    p_pack.add_argument("--out", default="/tmp/playok_human_meta.pt")
    p_pack.add_argument("--val-frac", type=float, default=0.20)
    p_pack.add_argument("--seed", type=int, default=42)
    p_pack.add_argument("--device", default="cpu")

    p_insp = sub.add_parser("inspect", help="Inspect packed bundle & EmpiricalHumanPassModel fit")
    p_insp.add_argument("--bundle", default="/tmp/playok_human_meta.pt")
    p_insp.add_argument("--device", default="cpu")

    p_hp = sub.add_parser("train-human-play", help="Fine-tune lightweight Human-Meta opponent PlayNet")
    p_hp.add_argument("--bundle", required=True)
    p_hp.add_argument("--init-play", default=str(REPO_ROOT / "models_v8" / "play_latest.ihbn"))
    p_hp.add_argument("--out-dir", default="ml/checkpoints/human_meta_play")
    p_hp.add_argument("--device", default="cuda")
    p_hp.add_argument("--steps", type=int, default=400)
    p_hp.add_argument("--batch-size", type=int, default=512)
    p_hp.add_argument("--lr", type=float, default=1e-4)
    p_hp.add_argument("--kl-anchor", type=float, default=0.15)
    p_hp.add_argument("--label-smoothing", type=float, default=0.03)
    p_hp.add_argument("--freeze-trunk", action="store_true")
    p_hp.add_argument("--no-qat", action="store_true")
    p_hp.add_argument("--eval-every", type=int, default=25)
    p_hp.add_argument("--ema-decay", type=float, default=0.0)
    p_hp.add_argument("--calibrate-temp", action="store_true")
    p_hp.add_argument("--cd-sym", action="store_true", help="Enable exact post-trick-0 C<->D suit-symmetry augmentation")
    p_hp.add_argument("--min-elo", type=int, default=0, help="Filter human plays to opp_rating >= min_elo")
    p_hp.add_argument("--max-elo", type=int, default=0, help="Optional upper Elo bound (opp_rating <= max_elo)")
    p_hp.add_argument("--elo-w1600", type=float, default=1.0)
    p_hp.add_argument("--elo-w1700", type=float, default=1.0)
    p_hp.add_argument("--elo-w1800", type=float, default=1.0)
    p_hp.add_argument("--elo-w1900", type=float, default=1.0)
    p_hp.add_argument("--seed", type=int, default=42)

    p_gm = sub.add_parser(
        "refresh-gm-clones",
        help="Zero-leakage GM corpus merge + EmpiricalHumanPassModel refit + fresh GM HumanPlayNet / 3-Clone Elo Zoo retrain",
    )
    p_gm.add_argument("--input", action="append", default=None, help="Input PlayOK JSONL file(s)")
    p_gm.add_argument("--val-manifest", default=str(REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"))
    p_gm.add_argument("--val-source", default=None)
    p_gm.add_argument("--init-play", default=str(REPO_ROOT / "models" / "play.ihbn"))
    p_gm.add_argument("--out-dir", default=str(REPO_ROOT / "ml" / "checkpoints" / "gm_human_clones"))
    p_gm.add_argument("--min-elo", type=int, default=1700)
    p_gm.add_argument("--max-elo", type=int, default=0)
    p_gm.add_argument("--extra-gm-min-elos", default="1850", help="Comma-separated extra elite GM min-Elo clones to train (e.g. '1850'; '' to skip)")
    p_gm.add_argument("--elo-zoo", action="store_true", help="Also train 3-clone Elo zoo (1300-1550, 1600-1799, 1800+)")
    p_gm.add_argument("--min-elo-fallback-rows", type=int, default=256)
    p_gm.add_argument("--elo-w1600", type=float, default=1.5)
    p_gm.add_argument("--elo-w1700", type=float, default=2.5)
    p_gm.add_argument("--elo-w1800", type=float, default=3.5)
    p_gm.add_argument("--elo-w1900", type=float, default=4.5)
    p_gm.add_argument("--no-cd-sym", action="store_true")
    p_gm.add_argument("--steps", type=int, default=600)
    p_gm.add_argument("--batch-size", type=int, default=512)
    p_gm.add_argument("--lr", type=float, default=1e-4)
    p_gm.add_argument("--kl-anchor", type=float, default=0.15)
    p_gm.add_argument("--ema-decay", type=float, default=0.99)
    p_gm.add_argument("--no-calibrate-temp", action="store_true")
    p_gm.add_argument("--no-qat", action="store_true")
    p_gm.add_argument("--eval-every", type=int, default=50)
    p_gm.add_argument("--fallback-pass-bundle", default=None)
    p_gm.add_argument("--device", default="cuda")
    p_gm.add_argument("--seed", type=int, default=42)

    p_ob = sub.add_parser("train-outer-belief", help="Outer-Learning BeliefNet with 10-20% PlayOK blend")
    p_ob.add_argument("--bundle", required=True)
    p_ob.add_argument("--init-belief", default=str(REPO_ROOT / "models" / "belief.ihbn"))
    p_ob.add_argument("--play-model", default=str(REPO_ROOT / "models_v8" / "play_latest.ihbn"))
    p_ob.add_argument("--pass-model", default=str(REPO_ROOT / "models" / "pass.ihbn"))
    p_ob.add_argument("--human-play-model", default=None)
    p_ob.add_argument("--out-dir", default="ml/checkpoints/belief_outer")
    p_ob.add_argument("--device", default="cuda")
    p_ob.add_argument("--iters", type=int, default=200)
    p_ob.add_argument("--rollout-games", type=int, default=512)
    p_ob.add_argument("--minibatch-size", type=int, default=2048)
    p_ob.add_argument("--real-frac", type=float, default=0.15)
    p_ob.add_argument("--real-scope", choices=["all", "seat0", "out_known"], default="all")
    p_ob.add_argument("--qs-oversample", type=float, default=2.0)
    p_ob.add_argument("--lr", type=float, default=2e-5)
    p_ob.add_argument("--kl-anchor", type=float, default=0.15)
    p_ob.add_argument("--qs-weight", type=float, default=2.0)
    p_ob.add_argument("--brier-weight", type=float, default=0.25)
    p_ob.add_argument("--no-qat", action="store_true")
    p_ob.add_argument("--eval-every", type=int, default=10)
    p_ob.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "pack":
        meta = pack_playok_dataset(
            args.input, args.out, val_frac=args.val_frac, seed=args.seed, device=torch.device(args.device)
        )
        print(json.dumps(meta, indent=2))
        return 0
    if args.cmd == "inspect":
        return cmd_inspect(args.bundle, device_str=args.device)
    if args.cmd == "train-human-play":
        res = train_human_meta_play(
            args.bundle, args.init_play, args.out_dir,
            device_str=args.device, steps=args.steps, batch_size=args.batch_size,
            lr=args.lr, kl_anchor=args.kl_anchor, label_smoothing=args.label_smoothing,
            freeze_trunk=args.freeze_trunk, qat=not args.no_qat,
            eval_every=args.eval_every, seed=args.seed,
            ema_decay=args.ema_decay, calibrate_temp=args.calibrate_temp,
            elo_w1600=args.elo_w1600, elo_w1700=args.elo_w1700,
            elo_w1800=args.elo_w1800, elo_w1900=args.elo_w1900,
            min_elo=args.min_elo, max_elo=args.max_elo, cd_symmetry_aug=args.cd_sym,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "refresh-gm-clones":
        extra_elos = tuple(
            int(tok.strip())
            for tok in str(args.extra_gm_min_elos or "").split(",")
            if tok.strip()
        )
        res = refresh_gm_human_clones(
            input_paths=args.input,
            val_manifest_path=args.val_manifest,
            val_source_path=args.val_source,
            init_play_path=args.init_play,
            out_dir=args.out_dir,
            min_elo=args.min_elo,
            max_elo=args.max_elo,
            extra_gm_min_elos=extra_elos,
            train_elo_zoo=args.elo_zoo,
            min_elo_fallback_rows=args.min_elo_fallback_rows,
            elo_w1600=args.elo_w1600,
            elo_w1700=args.elo_w1700,
            elo_w1800=args.elo_w1800,
            elo_w1900=args.elo_w1900,
            cd_symmetry_aug=not args.no_cd_sym,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            kl_anchor=args.kl_anchor,
            ema_decay=args.ema_decay,
            calibrate_temp=not args.no_calibrate_temp,
            qat=not args.no_qat,
            eval_every=args.eval_every,
            fallback_pass_bundle_path=args.fallback_pass_bundle,
            device_str=args.device,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "train-outer-belief":
        res = train_outer_belief(
            args.bundle, args.init_belief, args.play_model, args.pass_model, args.out_dir,
            human_play_path=args.human_play_model, device_str=args.device,
            iters=args.iters, rollout_games=args.rollout_games, minibatch_size=args.minibatch_size,
            real_frac=args.real_frac, real_scope=args.real_scope, qs_oversample=args.qs_oversample,
            lr=args.lr, kl_anchor=args.kl_anchor, qs_weight=args.qs_weight,
            brier_weight=args.brier_weight, qat=not args.no_qat,
            eval_every=args.eval_every, seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
