#!/usr/bin/env python3
"""Production-matched Rust GM-WTA ExIt Trainer (`exit-belief`, `exit-play`, `exit-pass`).

Trains IronHeart `.ihbn` heads directly on `IHDS` shards produced by
`ironheart gen-data --teacher gm-wta --rules playok75`, eliminating the
raw-rollout / human-meta distribution shift between GPU self-play and Rust
`GrandmasterBot` search:
  1. `exit-belief`: 4x-GM search trajectories -> Sinkhorn + exact DP NLL + KL(v7).
  2. `exit-play`: DD-backed 32-world GM search roots -> regret-weighted policy CE +
     pairwise Q ranking + KL(v6) anchor + value-preservation anchor (zero value drift).
  3. `exit-pass`: DD-backed 286-triple GM search hands -> top-10 shortlist + top-1
     pairwise ranking + listwise CE + KL(v5) anchor.

All three models warm-start from the shipped production `.ihbn` weights, use exact
factorized integer-TF32 QAT (`qat=True`), split strictly by `family_id`, and export
bit-exact INT8 `rules_id=3` `.ihbn` checkpoints.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as dataset_mod
import ihbn as ihbn_mod
import obs as obs_mod
import train_nnue as nnue_mod
from gpu_belief_dp import (
    QS_INDEX,
    exact_dp_belief_loss_gpu,
    sinkhorn_belief_loss_gpu,
    sinkhorn_marginals,
)
from gpu_env import PLAY_BAG_ROWS, sparse_for_rules_id
from gpu_models import BeliefNetGPU, PassNetGPU, PlayNetGPU, frozen_ihbn
from gpu_train import (
    _atomic_write_bytes,
    _make_adamw,
    _select_device,
    initialize_rules_row,
)
from v9_train import _belief_kl_to_anchor

_LOG_ZERO = -1e9
_GLOBAL_OFFSETS_NP = np.asarray(obs_mod.GLOBAL_OFFSETS, dtype=np.int64)
_BIT_U64 = (np.uint64(1) << np.arange(52, dtype=np.uint64))


@dataclass
class ExitConfig:
    kind: str = "belief"  # "belief" | "play" | "pass"
    data_dirs: tuple[str, ...] = ()
    warm_start_dir: str = str(Path(__file__).resolve().parent.parent / "models")
    init_checkpoint: str = ""  # optional override for student warm-start (anchor stays shipped)
    out_dir: str = "ml/checkpoints/gm_wta_exit"
    rules_id: int = 3
    seed: int = 42
    epochs: int = 12
    batch_size: int = 2048
    lr: float = 3e-5
    weight_decay: float = 1e-4
    kl_anchor_coef: float = 0.20
    qat: bool = True
    # belief-specific
    belief_qs_weight: float = 2.0
    belief_brier_weight: float = 0.25
    belief_exact_steps: int = 8
    belief_exact_batch: int = 64
    belief_val_cap: int = 2048
    # play-specific
    play_temp: float = 0.015
    play_rank_coef: float = 0.50
    play_val_preserve_coef: float = 2.0
    play_min_spread: float = 1e-4
    play_freeze_trunk: bool = False
    # pass-specific
    pass_temp: float = 0.025
    pass_list_coef: float = 0.25
    pass_anchor_temp: float = 0.50
    val_frac: float = 0.10
    # optional PlayOK Outer-Learning real-human blend for exit-belief
    human_meta_bundle: str = ""
    human_real_frac: float = 0.0


# ---------------------------------------------------------------------------
# Exact IHDS -> GPU Encoder (100% Parity with Rust obs.rs & gpu_env.py)
# ---------------------------------------------------------------------------

def load_ihds_records(data_dirs: tuple[str, ...], expected_kind: int) -> np.ndarray:
    """Load and concatenate all IHDS .bin shards matching `expected_kind`."""
    chunks = []
    n_shards = 0
    for d in data_dirs:
        p = Path(d)
        files = sorted(p.glob("*.bin")) if p.is_dir() else [p]
        for fp in files:
            hdr, recs = dataset_mod.load_shard(fp)
            if hdr["kind"] != expected_kind:
                raise ValueError(f"{fp}: kind={hdr['kind']} != expected {expected_kind}")
            if hdr["records"] > 0:
                chunks.append(np.array(recs, copy=True))
                n_shards += 1
    if not chunks:
        raise RuntimeError(f"No non-empty shards found in {data_dirs}")
    out = np.concatenate(chunks, axis=0)
    print(f"[gm_wta_exit] loaded {len(out):,} records from {n_shards} shards", flush=True)
    return out


def split_by_family(family_ids: np.ndarray, val_frac: float = 0.10, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic family-level train/val split with zero family leakage."""
    uniq = np.unique(family_ids)
    # Hash each unique family id deterministically
    h = ((uniq.astype(np.uint64) ^ np.uint64(seed * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF))
         * np.uint64(0xBF58476D1CE4E5B9))
    h ^= h >> np.uint64(31)
    is_val_fam = (h % np.uint64(10000)) < np.uint64(int(round(val_frac * 10000)))
    if not is_val_fam.any() and len(uniq) > 1:
        is_val_fam[0] = True
    val_fams = uniq[is_val_fam]
    val_mask = np.isin(family_ids, val_fams)
    return np.nonzero(~val_mask)[0], np.nonzero(val_mask)[0]


def encode_play_or_belief_batch_np(
    cards: np.ndarray, globals_: np.ndarray, rules_id: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `obs.decode_batch` outputs into `(dense_208 uint8, sparse_106 int16)`
    matching `gpu_env.encode_play_obs_gpu` & `src/ml/obs.rs` bit-for-bit."""
    B = cards.shape[0]
    dense_208 = np.concatenate(
        [cards[:, :, 0], cards[:, :, 1], cards[:, :, 2], cards[:, :, 5]], axis=1
    ).astype(np.uint8)

    c_idx = np.arange(52, dtype=np.int64)[None, :]
    ords = cards[:, :, 3].astype(np.int64)
    acts = cards[:, :, 4].astype(np.int64)
    doms = cards[:, :, 6].astype(np.int64)

    joint_idx = obs_mod.JOINT_OFFSET + ((c_idx * 52 + np.maximum(ords - 1, 0)) * 4 + np.maximum(acts - 1, 0))
    dom_idx = obs_mod.DOMAIN_OFFSET + c_idx * 7 + np.maximum(doms - 1, 0)
    card_sparse = np.where(ords > 0, joint_idx, np.where(doms > 0, dom_idx, PLAY_BAG_ROWS))

    g = globals_.astype(np.int64).copy()
    if rules_id == 3:
        g[:, 50] = 0
    glob_sparse = obs_mod.GLOBAL_BASE + _GLOBAL_OFFSETS_NP[None, :] + g
    sparse_106 = np.concatenate([card_sparse, glob_sparse], axis=1).astype(np.int16)
    return dense_208, sparse_106


def encode_pass_batch_np(
    cards: np.ndarray, globals_: np.ndarray, rules_id: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `obs.decode_batch` outputs into `(hand_52 uint8, global_sparse_54 int16, hand_cards_13 int16)`
    matching `gpu_env.encode_pass_obs_gpu` & `PassNetGPU.forward_gpu` bit-for-bit."""
    hand_52 = (cards[:, :, 0] > 0).astype(np.uint8)
    g = globals_.astype(np.int64).copy()
    if rules_id == 3:
        g[:, 50] = 0
    glob_sparse_54 = (52 + _GLOBAL_OFFSETS_NP[None, :] + g).astype(np.int16)
    # Extract sorted 13 card indices per row
    B = hand_52.shape[0]
    rows, cols = np.nonzero(hand_52)
    if len(rows) != B * 13:
        raise ValueError(f"Expected 13 cards per pass hand, got {len(rows)} for B={B}")
    hand_cards_13 = cols.reshape(B, 13).astype(np.int16)
    return hand_52, glob_sparse_54, hand_cards_13


# ---------------------------------------------------------------------------
# 1. GM-WTA ExIt Belief Trainer
# ---------------------------------------------------------------------------

def train_exit_belief(
    cfg: ExitConfig,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw_recs = load_ihds_records(cfg.data_dirs, expected_kind=1)
    # Decode in chunks to keep RAM modest
    chunk = 32768
    n = len(raw_recs)
    dense_all = np.empty((n, 208), dtype=np.uint8)
    sparse_all = np.empty((n, 106), dtype=np.int16)
    dom_all = np.empty((n, 52), dtype=np.uint8)
    owner_all = np.full((n, 52), -1, dtype=np.int8)
    fam_all = np.empty(n, dtype=np.int64)

    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        sub = raw_recs[lo:hi]
        dec = obs_mod.decode_batch(sub, cfg.rules_id)
        d208, s106 = encode_play_or_belief_batch_np(dec["cards"], dec["globals"], cfg.rules_id)
        dense_all[lo:hi] = d208
        sparse_all[lo:hi] = s106
        dom_all[lo:hi] = dec["cards"][:, :, 6]
        fam_all[lo:hi] = dec["family"]

        # Suffix bytes 128..152 = u64[3] (opp1, opp2, opp3 hands in relative seats 1..3)
        opp_masks = np.ascontiguousarray(sub[:, 128:152]).view("<u8").reshape(-1, 3)
        for opp in range(3):
            has = ((opp_masks[:, opp][:, None] & _BIT_U64[None, :]) != 0)
            owner_all[lo:hi] = np.where(has, np.int8(opp), owner_all[lo:hi])

    del raw_recs

    # Keep only rows with at least 1 genuinely ambiguous free card (popcount(dom) >= 2)
    dom_cnt = (dom_all & 1) + ((dom_all >> 1) & 1) + ((dom_all >> 2) & 1)
    amb_row = (dom_cnt >= 2).any(axis=1)
    keep = np.nonzero(amb_row)[0]
    dense_all = dense_all[keep]
    sparse_all = sparse_all[keep]
    dom_all = dom_all[keep]
    owner_all = owner_all[keep]
    fam_all = fam_all[keep]

    tr_idx, va_idx = split_by_family(fam_all, cfg.val_frac, cfg.seed)
    # Build held-out exact-DP validation set focused on ambiguous-Q♠ + general rows
    rng = np.random.default_rng(cfg.seed)
    va_qs_amb = va_idx[((dom_all[va_idx, QS_INDEX] & 1)
                        + ((dom_all[va_idx, QS_INDEX] >> 1) & 1)
                        + ((dom_all[va_idx, QS_INDEX] >> 2) & 1)) >= 2]
    va_eval_qs = va_qs_amb[rng.permutation(len(va_qs_amb))[: min(cfg.belief_val_cap, len(va_qs_amb))]]
    va_eval_all = va_idx[rng.permutation(len(va_idx))[: min(cfg.belief_val_cap, len(va_idx))]]

    v7_raw = (Path(cfg.warm_start_dir) / "belief.ihbn").read_bytes()
    v7_bel = frozen_ihbn(v7_raw, device)
    bel_rid = ihbn_mod.read_ihbn(v7_raw)["rules_id"]

    init_raw = Path(cfg.init_checkpoint).read_bytes() if cfg.init_checkpoint else v7_raw
    init_bel = frozen_ihbn(init_raw, device) if cfg.init_checkpoint else v7_bel
    net = BeliefNetGPU().to(device)
    net.load_from_ihbn(init_raw)
    init_rid = ihbn_mod.read_ihbn(init_raw)["rules_id"]
    initialize_rules_row(net.emb.weight, obs_mod.GLOBAL_BASE, init_rid, cfg.rules_id)
    net.qat = cfg.qat

    def _to_dev(idx):
        return (
            torch.from_numpy(dense_all[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(sparse_all[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(owner_all[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(dom_all[idx]).to(device=device, dtype=torch.uint8),
        )

    @torch.no_grad()
    def _eval_exact(model, idx_arr, batch=256):
        nll_num = 0.0
        card_den = 0
        qsb_num = 0.0
        qs_den = 0
        m_rid = getattr(model, "ihbn_rules_id", None)
        for lo in range(0, len(idx_arr), batch):
            d, s, o, dm = _to_dev(idx_arr[lo : lo + batch])
            s_nat = sparse_for_rules_id(s, m_rid, cfg.rules_id)
            logits = model(d, s_nat).float()
            _, info = exact_dp_belief_loss_gpu(logits, o, dm, return_marginals=True)
            tc = int(info.get("total_cards", len(d)))
            qn = int(info.get("qs_n", 0))
            nll_num += float(info["per_card_nll"]) * tc
            card_den += tc
            if qn > 0:
                qsb_num += float(info["qs_brier"]) * qn
                qs_den += qn
        return nll_num / max(1, card_den), qsb_num / max(1, qs_den)

    human_blender = None
    val_real_pack = None
    blend_gen = None
    if cfg.human_meta_bundle and cfg.human_real_frac > 0.0:
        from human_meta import HumanMetaBundle, OuterBeliefBlender

        hm_bundle = HumanMetaBundle.load(cfg.human_meta_bundle, device=device)
        human_blender = OuterBeliefBlender(
            hm_bundle,
            real_frac=cfg.human_real_frac,
            scope="all",
            qs_oversample=2.0,
            model_rules_id=cfg.rules_id,
        )
        val_real_pack = hm_bundle.get_belief_split("val", scope="seat0", model_rules_id=cfg.rules_id)
        blend_gen = torch.Generator(device=device).manual_seed(cfg.seed + 1337)

    @torch.no_grad()
    def _eval_real(model):
        if val_real_pack is None:
            return None, None
        m_rid = getattr(model, "ihbn_rules_id", None)
        s_nat = sparse_for_rules_id(val_real_pack["sparse_106"], m_rid, cfg.rules_id)
        logits = model(val_real_pack["dense_208"], s_nat).float()
        _, info = exact_dp_belief_loss_gpu(logits, val_real_pack["owner"], val_real_pack["dom_mask"], return_marginals=True)
        return float(info["per_card_nll"]), float(info["qs_brier"])

    base_all_nll, base_all_qsb = _eval_exact(init_bel, va_eval_all)
    base_qs_nll, base_qs_qsb = _eval_exact(init_bel, va_eval_qs) if len(va_eval_qs) else (base_all_nll, base_all_qsb)
    base_real_nll, base_real_qsb = _eval_real(init_bel)
    best_score = 0.5 * base_all_nll + 0.5 * base_qs_qsb + 0.5 * base_all_qsb
    if base_real_nll is not None and base_real_qsb is not None:
        best_score += 0.5 * base_real_nll + 0.5 * base_real_qsb
    best_epoch = -1
    best_path = out_dir / "belief_best.ihbn"

    real_msg = (
        f" real_playok(nll={base_real_nll:.4f}, qsB={base_real_qsb:.4f}, blend={cfg.human_real_frac:.2f})"
        if base_real_nll is not None
        else ""
    )
    print(
        f"[exit-belief] train={len(tr_idx):,} val={len(va_idx):,} (qs_amb={len(va_eval_qs):,}) | "
        f"init-base all(nll={base_all_nll:.4f}, qsB={base_all_qsb:.4f}) qs_amb(nll={base_qs_nll:.4f}, qsB={base_qs_qsb:.4f}){real_msg}",
        flush=True,
    )

    opt = _make_adamw(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device)
    steps_per_ep = math.ceil(len(tr_idx) / cfg.batch_size) + cfg.belief_exact_steps
    total_steps = max(1, cfg.epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=cfg.lr * 0.1)

    history = []
    for ep in range(1, cfg.epochs + 1):
        t_ep = time.time()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        net.train()
        acc_sink = acc_kl = 0.0
        n_steps = 0
        for lo in range(0, len(perm), cfg.batch_size):
            d, s, o, dm = _to_dev(perm[lo : lo + cfg.batch_size])
            if human_blender is not None:
                d, s, o, dm = human_blender.blend(d, s, o, dm, generator=blend_gen)
            opt.zero_grad(set_to_none=True)
            logits = net(d, s)
            sink_loss, s_info = sinkhorn_belief_loss_gpu(
                logits, o, dm, num_iters=8, newton_steps=5,
                qs_weight=cfg.belief_qs_weight, brier_weight=cfg.belief_brier_weight,
                diagnostics=False, return_marginals=True,
            )
            with torch.no_grad():
                v7_logits = v7_bel(d, sparse_for_rules_id(s, bel_rid, cfg.rules_id))
                p_anc, _ = sinkhorn_marginals(
                    v7_logits.float().view(-1, 52, 3),
                    s_info["allowed_free"],
                    s_info["caps"],
                    num_iters=8,
                    newton_steps=5,
                )
            p_stu = s_info["marginals"]
            free_m = s_info["free"].float()
            kl_cell = (p_anc * (torch.log(p_anc.clamp_min(1e-7)) - torch.log(p_stu.clamp_min(1e-7)))).sum(dim=2)
            kl_loss = (kl_cell * free_m).sum() / free_m.sum().clamp_min(1.0)
            loss = sink_loss + cfg.kl_anchor_coef * kl_loss
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            acc_sink += float(sink_loss.item())
            acc_kl += float(kl_loss.item())
            n_steps += 1

        # Exact DP per-card NLL refinement steps per epoch (normalized scale + KL anchor, forward-only DP)
        acc_ex = 0.0
        for _ in range(cfg.belief_exact_steps):
            pick = tr_idx[rng.integers(0, len(tr_idx), size=min(cfg.belief_exact_batch, len(tr_idx)))]
            d, s, o, dm = _to_dev(pick)
            if human_blender is not None:
                d, s, o, dm = human_blender.blend(d, s, o, dm, generator=blend_gen)
            opt.zero_grad(set_to_none=True)
            logits = net(d, s)
            _, ex_info = exact_dp_belief_loss_gpu(logits, o, dm, return_marginals=False)
            ex_nll = ex_info["per_card_nll_tensor"]
            with torch.no_grad():
                v7_logits = v7_bel(d, sparse_for_rules_id(s, bel_rid, cfg.rules_id))
            kl_ex = _belief_kl_to_anchor(logits, v7_logits, o, dm)
            ex_loss = ex_nll + cfg.kl_anchor_coef * kl_ex
            ex_loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            acc_ex += float(ex_nll.item())

        raw_exp = net.export_ihbn(cfg.rules_id)
        ihbn_mod.read_ihbn(raw_exp)
        cand = frozen_ihbn(raw_exp, device)
        all_nll, all_qsb = _eval_exact(cand, va_eval_all)
        qs_nll, qs_qsb = _eval_exact(cand, va_eval_qs) if len(va_eval_qs) else (all_nll, all_qsb)
        real_nll, real_qsb = _eval_real(cand)
        score = 0.5 * all_nll + 0.5 * qs_qsb + 0.5 * all_qsb
        if real_nll is not None and real_qsb is not None:
            score += 0.5 * real_nll + 0.5 * real_qsb
        promoted = score < best_score
        if promoted:
            best_score = score
            best_epoch = ep
            _atomic_write_bytes(best_path, raw_exp)
        _atomic_write_bytes(out_dir / "belief_latest.ihbn", raw_exp)
        rec = {
            "epoch": ep,
            "dt": round(time.time() - t_ep, 2),
            "sink": round(acc_sink / max(1, n_steps), 5),
            "kl": round(acc_kl / max(1, n_steps), 5),
            "exact": round(acc_ex / max(1, cfg.belief_exact_steps), 5),
            "val_all_nll": round(all_nll, 5),
            "val_all_qsb": round(all_qsb, 5),
            "val_qs_nll": round(qs_nll, 5),
            "val_qs_qsb": round(qs_qsb, 5),
            "val_real_nll": round(real_nll, 5) if real_nll is not None else None,
            "val_real_qsb": round(real_qsb, 5) if real_qsb is not None else None,
            "promoted": promoted,
        }
        history.append(rec)
        real_ep_msg = f" real(nll={real_nll:.4f}, qsB={real_qsb:.4f})" if real_nll is not None else ""
        print(
            f"[exit-belief ep {ep:2d}/{cfg.epochs}] dt={rec['dt']:.1f}s sink={rec['sink']:.4f} kl={rec['kl']:.4f} | "
            f"val all(nll={all_nll:.4f}, qsB={all_qsb:.4f}) qs_amb(nll={qs_nll:.4f}, qsB={qs_qsb:.4f}){real_ep_msg}"
            + (" [BEST]" if promoted else ""),
            flush=True,
        )
        if commit_fn is not None:
            commit_fn()

    summary = {
        "kind": "exit-belief",
        "config": asdict(cfg),
        "train_rows": int(len(tr_idx)),
        "val_rows": int(len(va_idx)),
        "base": {"all_nll": base_all_nll, "all_qsb": base_all_qsb, "qs_nll": base_qs_nll, "qs_qsb": base_qs_qsb},
        "best_epoch": best_epoch,
        "has_best": best_path.is_file(),
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    if commit_fn is not None:
        commit_fn()
    return summary


# ---------------------------------------------------------------------------
# 2. GM-WTA ExIt Play Policy Trainer (DD-Backed 32-World Roots)
# ---------------------------------------------------------------------------

def train_exit_play(
    cfg: ExitConfig,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw_recs = load_ihds_records(cfg.data_dirs, expected_kind=3)
    n = len(raw_recs)
    dec = obs_mod.decode_batch(raw_recs, cfg.rules_id)
    dense_all, sparse_all = encode_play_or_belief_batch_np(dec["cards"], dec["globals"], cfg.rules_id)
    tac_state = nnue_mod._extract_play_tactical_state(dec["cards"], dec["globals"])
    tac_all = nnue_mod.play_tactical_features_batch_np(tac_state)
    fam_all = dec["family"]

    legal_u64 = np.ascontiguousarray(raw_recs[:, 128:136]).view("<u8").ravel()
    legal_bool = ((legal_u64[:, None] & _BIT_U64[None, :]) != 0)
    u_all = np.ascontiguousarray(raw_recs[:, 140 : 140 + 52 * 4]).view("<f4").reshape(n, 52).copy()
    del raw_recs, dec, tac_state

    # Filter to genuine decision points (>= 2 legal moves and non-trivial utility spread)
    n_leg = legal_bool.sum(axis=1)
    u_pos = np.where(legal_bool, u_all, -1e9).max(axis=1)
    u_neg = np.where(legal_bool, u_all, 1e9).min(axis=1)
    spread = np.maximum(0.0, u_pos - u_neg)
    keep = np.nonzero((n_leg >= 2) & (spread >= cfg.play_min_spread))[0]

    dense_all = dense_all[keep]
    sparse_all = sparse_all[keep]
    tac_all = tac_all[keep]
    legal_bool = legal_bool[keep]
    u_all = u_all[keep]
    spread = spread[keep]
    fam_all = fam_all[keep]

    tr_idx, va_idx = split_by_family(fam_all, cfg.val_frac, cfg.seed)

    v6_raw = (Path(cfg.warm_start_dir) / "play.ihbn").read_bytes()
    v6_play = frozen_ihbn(v6_raw, device)
    v6_rid = ihbn_mod.read_ihbn(v6_raw)["rules_id"]
    v6_arch = "v3" if ihbn_mod.read_ihbn(v6_raw)["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3 else "v2"

    init_raw = Path(cfg.init_checkpoint).read_bytes() if cfg.init_checkpoint else v6_raw
    init_play = frozen_ihbn(init_raw, device) if cfg.init_checkpoint else v6_play
    init_hdr = ihbn_mod.read_ihbn(init_raw)
    arch = "v3" if init_hdr["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3 else v6_arch
    net = PlayNetGPU(arch=arch, with_aux=False).to(device)
    net.load_from_ihbn(init_raw)
    initialize_rules_row(net.bag.weight, obs_mod.GLOBAL_BASE, init_hdr["rules_id"], cfg.rules_id)
    net.qat = cfg.qat

    # Freeze value head weights & preserve value logits on trunk updates
    net.value.requires_grad_(False)
    if cfg.play_freeze_trunk:
        for mod in (net.bag, net.l1, net.l2):
            mod.requires_grad_(False)
        net.bag_bias.requires_grad_(False)

    def _to_dev(idx):
        return (
            torch.from_numpy(dense_all[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(sparse_all[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(tac_all[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(legal_bool[idx]).to(device=device, dtype=torch.bool),
            torch.from_numpy(u_all[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(spread[idx]).to(device=device, dtype=torch.float32),
        )

    @torch.no_grad()
    def _eval_play(model, idx_arr, batch=1024):
        m_rid = getattr(model, "ihbn_rules_id", None)
        tot_regret = 0.0
        tot_top1 = 0.0
        tot_kl_v6 = 0.0
        tot_val_mse = 0.0
        tot_n = 0
        for lo in range(0, len(idx_arr), batch):
            d, s, tac, leg, u, _ = _to_dev(idx_arr[lo : lo + batch])
            s_nat = sparse_for_rules_id(s, m_rid, cfg.rules_id)
            pol, val = model(d, s_nat, tac, policy_only=False)
            pol = pol.float().masked_fill(~leg, _LOG_ZERO)
            best_u = u.masked_fill(~leg, -1e9).max(dim=1).values
            pick = pol.argmax(dim=1)
            pick_u = u.gather(1, pick[:, None]).squeeze(1)
            regret = (best_u - pick_u).clamp_min(0.0)
            top1 = ((best_u - pick_u) <= 1e-4).float()

            v6_pol, v6_val = v6_play(d, sparse_for_rules_id(s, v6_rid, cfg.rules_id), tac, policy_only=False)
            v6_pol = v6_pol.float().masked_fill(~leg, _LOG_ZERO)
            p_v6 = torch.softmax(v6_pol, dim=1)
            log_p_v6 = torch.log_softmax(v6_pol, dim=1)
            log_p_s = torch.log_softmax(pol, dim=1)
            kl = (p_v6 * (log_p_v6 - log_p_s)).masked_fill(~leg, 0.0).sum(dim=1)
            vmse = (val.float() - v6_val.float()).square().mean(dim=1)

            b = len(d)
            tot_regret += float(regret.sum().item())
            tot_top1 += float(top1.sum().item())
            tot_kl_v6 += float(kl.sum().item())
            tot_val_mse += float(vmse.sum().item())
            tot_n += b
        tot_n = max(1, tot_n)
        return {
            "regret": tot_regret / tot_n,
            "top1": tot_top1 / tot_n,
            "kl_v6": tot_kl_v6 / tot_n,
            "val_mse": tot_val_mse / tot_n,
        }

    base_va = _eval_play(init_play, va_idx)
    best_regret = base_va["regret"]
    best_epoch = -1
    best_path = out_dir / "play_best.ihbn"

    print(
        f"[exit-play] train={len(tr_idx):,} val={len(va_idx):,} freeze_trunk={cfg.play_freeze_trunk} | "
        f"base val regret={base_va['regret']:.5f} top1={base_va['top1']:.4f}",
        flush=True,
    )

    params = [p for p in net.parameters() if p.requires_grad]
    opt = _make_adamw(params, lr=cfg.lr, weight_decay=cfg.weight_decay, device=device)
    total_steps = max(1, cfg.epochs * math.ceil(len(tr_idx) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=cfg.lr * 0.1)
    rng = np.random.default_rng(cfg.seed)

    history = []
    for ep in range(1, cfg.epochs + 1):
        t_ep = time.time()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        net.train()
        acc_ce = acc_rk = acc_kl = acc_vm = 0.0
        n_steps = 0
        for lo in range(0, len(perm), cfg.batch_size):
            d, s, tac, leg, u, sp = _to_dev(perm[lo : lo + cfg.batch_size])
            opt.zero_grad(set_to_none=True)
            pol, val = net(d, s, tac, policy_only=False)
            pol_m = pol.float().masked_fill(~leg, _LOG_ZERO)
            log_p = torch.log_softmax(pol_m, dim=1)

            # Softmax target over DD-backed legal utilities
            u_m = u.masked_fill(~leg, -1e9)
            u_rel = (u_m - u_m.max(dim=1, keepdim=True).values).masked_fill(~leg, -1e9)
            p_tgt = torch.softmax(u_rel / cfg.play_temp, dim=1)
            row_w = (sp / 0.05).clamp(0.25, 2.5)
            ce = (-(p_tgt * log_p).masked_fill(~leg, 0.0).sum(dim=1) * row_w).mean()

            # Pairwise margin ranking loss over all legal pairs (i, j) with u_i > u_j + 0.005
            du = u[:, :, None] - u[:, None, :]  # [B, 52, 52]
            pair_mask = leg[:, :, None] & leg[:, None, :] & (du > 0.005)
            dpol = pol.float()[:, :, None] - pol.float()[:, None, :]
            pair_w = du.clamp(0.0, 0.25) * pair_mask.float()
            rk = (F.softplus(-dpol) * pair_w).sum() / pair_w.sum().clamp_min(1e-6)

            with torch.no_grad():
                v6_pol, v6_val = v6_play(d, sparse_for_rules_id(s, v6_rid, cfg.rules_id), tac, policy_only=False)
                v6_pol_m = v6_pol.float().masked_fill(~leg, _LOG_ZERO)
                p_v6 = torch.softmax(v6_pol_m, dim=1)
                log_p_v6 = torch.log_softmax(v6_pol_m, dim=1)
            kl = (p_v6 * (log_p_v6 - log_p)).masked_fill(~leg, 0.0).sum(dim=1).mean()
            vmse = (val.float() - v6_val.float()).square().mean()

            loss = ce + cfg.play_rank_coef * rk + cfg.kl_anchor_coef * kl + cfg.play_val_preserve_coef * vmse
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            acc_ce += float(ce.item())
            acc_rk += float(rk.item())
            acc_kl += float(kl.item())
            acc_vm += float(vmse.item())
            n_steps += 1

        raw_exp = net.export_ihbn(cfg.rules_id)
        ihbn_mod.read_ihbn(raw_exp)
        cand = frozen_ihbn(raw_exp, device)
        va = _eval_play(cand, va_idx)
        promoted = va["regret"] < best_regret and va["val_mse"] < 0.05
        if promoted:
            best_regret = va["regret"]
            best_epoch = ep
            _atomic_write_bytes(best_path, raw_exp)
        _atomic_write_bytes(out_dir / "play_latest.ihbn", raw_exp)
        rec = {
            "epoch": ep,
            "dt": round(time.time() - t_ep, 2),
            "ce": round(acc_ce / max(1, n_steps), 5),
            "rk": round(acc_rk / max(1, n_steps), 5),
            "kl": round(acc_kl / max(1, n_steps), 5),
            "val_regret": round(va["regret"], 6),
            "val_dRegret": round(va["regret"] - base_va["regret"], 6),
            "val_top1": round(va["top1"], 5),
            "val_kl_v6": round(va["kl_v6"], 5),
            "val_vmse": round(va["val_mse"], 6),
            "promoted": promoted,
        }
        history.append(rec)
        print(
            f"[exit-play ep {ep:2d}/{cfg.epochs}] dt={rec['dt']:.1f}s ce={rec['ce']:.4f} kl={rec['kl']:.4f} | "
            f"val regret={va['regret']:.5f} (d={va['regret'] - base_va['regret']:+.5f}) "
            f"top1={va['top1']:.4f} vmse={va['val_mse']:.5f}"
            + (" [BEST]" if promoted else ""),
            flush=True,
        )
        if commit_fn is not None:
            commit_fn()

    summary = {
        "kind": "exit-play",
        "config": asdict(cfg),
        "train_rows": int(len(tr_idx)),
        "val_rows": int(len(va_idx)),
        "base_val": base_va,
        "best_epoch": best_epoch,
        "best_regret": best_regret,
        "has_best": best_path.is_file(),
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    if commit_fn is not None:
        commit_fn()
    return summary


# ---------------------------------------------------------------------------
# 3. GM-WTA ExIt Pass Trainer (Full 286-Triple DD-Backed Hands)
# ---------------------------------------------------------------------------

def train_exit_pass(
    cfg: ExitConfig,
    device: torch.device,
    commit_fn: Callable[[], None] | None = None,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw_recs = load_ihds_records(cfg.data_dirs, expected_kind=4)
    n = len(raw_recs)
    dec = obs_mod.decode_batch(raw_recs, cfg.rules_id)
    hand_52, glob_54, hc_13 = encode_pass_batch_np(dec["cards"], dec["globals"], cfg.rules_id)
    pdir_all = dec["pass_dir"].astype(np.int64)
    fam_all = dec["family"]
    u_all = np.ascontiguousarray(raw_recs[:, 132 : 132 + 286 * 4]).view("<f4").reshape(n, 286).copy()
    del raw_recs, dec

    tr_idx, va_idx = split_by_family(fam_all, cfg.val_frac, cfg.seed)

    v5_raw = (Path(cfg.warm_start_dir) / "pass.ihbn").read_bytes()
    v5_pass = frozen_ihbn(v5_raw, device)
    v5_rid = ihbn_mod.read_ihbn(v5_raw)["rules_id"]

    init_raw = Path(cfg.init_checkpoint).read_bytes() if cfg.init_checkpoint else v5_raw
    init_pass = frozen_ihbn(init_raw, device) if cfg.init_checkpoint else v5_pass
    init_rid = ihbn_mod.read_ihbn(init_raw)["rules_id"]
    net = PassNetGPU().to(device)
    net.load_from_ihbn(init_raw)
    initialize_rules_row(net.bag.weight, 52, init_rid, cfg.rules_id)
    net.qat = cfg.qat

    def _remap_pass_glob(g54: torch.Tensor, target_rid: int | None) -> torch.Tensor:
        if target_rid is None or int(target_rid) == int(cfg.rules_id):
            return g54
        out = g54.clone()
        rid = int(target_rid)
        out[:, 50] = 52 + int(obs_mod.GLOBAL_OFFSETS[50]) + (0 if rid == 3 else rid)
        return out

    def _to_dev(idx):
        return (
            torch.from_numpy(hand_52[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(glob_54[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(hc_13[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(pdir_all[idx]).to(device=device, dtype=torch.long),
            torch.from_numpy(u_all[idx]).to(device=device, dtype=torch.float32),
        )

    @torch.no_grad()
    def _eval_pass(model, idx_arr, batch=1024):
        m_rid = getattr(model, "ihbn_rules_id", None)
        tot_top1 = 0.0
        tot_top5 = 0.0
        tot_top10 = 0.0
        tot_oracle = 0.0
        tot_n = 0
        for lo in range(0, len(idx_arr), batch):
            h, g, hc, pd, u = _to_dev(idx_arr[lo : lo + batch])
            scores = model(h, _remap_pass_glob(g, m_rid), hc, pd).float()
            top1_idx = scores.argmax(dim=1)
            tot_top1 += float(u.gather(1, top1_idx[:, None]).squeeze(1).sum().item())
            top5_idx = scores.topk(5, dim=1).indices
            tot_top5 += float(u.gather(1, top5_idx).max(dim=1).values.sum().item())
            top10_idx = scores.topk(10, dim=1).indices
            tot_top10 += float(u.gather(1, top10_idx).max(dim=1).values.sum().item())
            tot_oracle += float(u.max(dim=1).values.sum().item())
            tot_n += len(h)
        tot_n = max(1, tot_n)
        top1_u = tot_top1 / tot_n
        top5_u = tot_top5 / tot_n
        top10_u = tot_top10 / tot_n
        oracle_u = tot_oracle / tot_n
        return {
            "top1_u": float(top1_u),
            "top5_u": float(top5_u),
            "top10_u": float(top10_u),
            "oracle_u": float(oracle_u),
            "top1_regret": float(oracle_u - top1_u),
            "top10_regret": float(oracle_u - top10_u),
        }

    base_va = _eval_pass(init_pass, va_idx)
    best_metric = base_va["top10_u"] + 0.5 * base_va["top5_u"] + 0.25 * base_va["top1_u"]
    best_epoch = -1
    best_path = out_dir / "pass_best.ihbn"

    print(
        f"[exit-pass] train={len(tr_idx):,} val={len(va_idx):,} | "
        f"base val top1={base_va['top1_u']:.5f} top5={base_va['top5_u']:.5f} top10={base_va['top10_u']:.5f} "
        f"(oracle={base_va['oracle_u']:.5f})",
        flush=True,
    )

    opt = _make_adamw(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device)
    total_steps = max(1, cfg.epochs * max(1, math.ceil(len(tr_idx) / cfg.batch_size)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=cfg.lr * 0.1)
    rng = np.random.default_rng(cfg.seed)

    history = []
    for ep in range(1, cfg.epochs + 1):
        t_ep = time.time()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        net.train()
        acc_rk = acc_ls = acc_kl = 0.0
        n_steps = 0
        for lo in range(0, len(perm), cfg.batch_size):
            h, g, hc, pd, u = _to_dev(perm[lo : lo + cfg.batch_size])
            opt.zero_grad(set_to_none=True)
            scores = net(h, g, hc, pd).float()

            # Focus pairwise ranking on top-12 candidates vs ALL 286 triples (exact match to GM K=10 shortlist)
            top_k = 12
            top_vals, top_idx = torch.topk(u, k=top_k, dim=1)
            top_scores = scores.gather(1, top_idx)  # [B, 12]
            du = top_vals[:, :, None] - u[:, None, :]  # [B, 12, 286]
            ds = top_scores[:, :, None] - scores[:, None, :]
            w = du.clamp_min(0.0)
            rk_loss = (F.softplus(-ds) * w).sum() / w.sum().clamp_min(1e-6)

            # Listwise CE over all 286 triples
            u_rel = u - u.max(dim=1, keepdim=True).values
            p_tgt = torch.softmax(u_rel / cfg.pass_temp, dim=1)
            ls_loss = -(p_tgt * torch.log_softmax(scores, dim=1)).sum(dim=1).mean()

            # KL anchor to shipped v5
            with torch.no_grad():
                v5_scores = v5_pass(h, _remap_pass_glob(g, v5_rid), hc, pd).float()
                p_v5 = torch.softmax(v5_scores / cfg.pass_anchor_temp, dim=1)
                log_p_v5 = torch.log_softmax(v5_scores / cfg.pass_anchor_temp, dim=1)
            log_p_s = torch.log_softmax(scores / cfg.pass_anchor_temp, dim=1)
            kl_loss = (p_v5 * (log_p_v5 - log_p_s)).sum(dim=1).mean()

            loss = rk_loss + cfg.pass_list_coef * ls_loss + cfg.kl_anchor_coef * kl_loss
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            acc_rk += float(rk_loss.item())
            acc_ls += float(ls_loss.item())
            acc_kl += float(kl_loss.item())
            n_steps += 1

        raw_exp = net.export_ihbn(cfg.rules_id)
        ihbn_mod.read_ihbn(raw_exp)
        cand = frozen_ihbn(raw_exp, device)
        va = _eval_pass(cand, va_idx)
        metric = va["top10_u"] + 0.5 * va["top5_u"] + 0.25 * va["top1_u"]
        promoted = metric > best_metric
        if promoted:
            best_metric = metric
            best_epoch = ep
            _atomic_write_bytes(best_path, raw_exp)
        _atomic_write_bytes(out_dir / "pass_latest.ihbn", raw_exp)
        rec = {
            "epoch": ep,
            "dt": round(time.time() - t_ep, 2),
            "rk": round(acc_rk / max(1, n_steps), 5),
            "ls": round(acc_ls / max(1, n_steps), 5),
            "kl": round(acc_kl / max(1, n_steps), 5),
            "val_dTop1": round(va["top1_u"] - base_va["top1_u"], 5),
            "val_dTop5": round(va["top5_u"] - base_va["top5_u"], 5),
            "val_dTop10": round(va["top10_u"] - base_va["top10_u"], 5),
            "promoted": promoted,
        }
        history.append(rec)
        print(
            f"[exit-pass ep {ep:2d}/{cfg.epochs}] dt={rec['dt']:.1f}s rk={rec['rk']:.4f} kl={rec['kl']:.4f} | "
            f"dTop1={rec['val_dTop1']:+.5f} dTop5={rec['val_dTop5']:+.5f} dTop10={rec['val_dTop10']:+.5f}"
            + (" [BEST]" if promoted else ""),
            flush=True,
        )
        if commit_fn is not None:
            commit_fn()

    summary = {
        "kind": "exit-pass",
        "config": asdict(cfg),
        "train_rows": int(len(tr_idx)),
        "val_rows": int(len(va_idx)),
        "base_val": base_va,
        "best_epoch": best_epoch,
        "has_best": best_path.is_file(),
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
    if commit_fn is not None:
        commit_fn()
    return summary


def run_exit(
    cfg: ExitConfig,
    device_str: str = "auto",
    commit_fn: Callable[[], None] | None = None,
) -> dict:
    device = _select_device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cfg.kind == "belief":
        return train_exit_belief(cfg, device, commit_fn=commit_fn)
    if cfg.kind == "play":
        return train_exit_play(cfg, device, commit_fn=commit_fn)
    if cfg.kind == "pass":
        return train_exit_pass(cfg, device, commit_fn=commit_fn)
    raise ValueError(f"Unsupported exit kind: {cfg.kind!r}")
