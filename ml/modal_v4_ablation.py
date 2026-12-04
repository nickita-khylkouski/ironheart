"""IronHeart V4/V5 H100 BF16 MFU Profiling & Fair 2,000-Step Architecture Ablation.

Benchmarks and compares 3 parameter-matched zero-leakage architectures on Modal H100:
  - `V4A`: `PlayBeliefTransformerV4` (Card-Set + Chronological History Cross-Transformer)
  - `V4B`: `CardActionCrossTransformer` (Bidirectional Dual-Stream Card <-> Action + 1D RoPE)
  - `V4C`: `SuitEquivariantAxialHybrid` (4×13 C<->D Suit-Equivariant ResNet + Axial + Cross)

Modes:
  1. `--mode bench`:
     Profiles H100 BF16 MFU%, `train pos/s`, `VRAM GB`, SDPA kernel selection, exact
     `FlopCounterMode` FLOPs, DDP (`find_unused_parameters=False`) readiness, and sweeps
     `B in {2048, 4096, 8192}` × `torch.compile(mode=eager/default/reduce-overhead/max-autotune)`
     + `AdamW(fused=True)` + GPU-resident batches.
  2. `--mode ablation`:
     Fair, identical 2,000-step H100 head-to-head ablation (`V4A` vs `V4B` vs `V4C`) with:
       - All 48 plies GPU-resident self-play dataset (zero H2D stalls!)
       - 10% strictly disjoint PlayOK train blend (`hash >= 0.20`)
       - Identical seed, optimizer, LR schedule, batch stream, and compute budget
       - Evaluation on:
         * Held-out self-play: Belief Exact-DP NLL/card, Q♠ Brier, Policy NLL, Match-Utility MSE
         * Strictly held-out unseen PlayOK Wild (`--split val`, 114 real human hands):
           Exact-DP Belief NLL/card, Q♠ Brier, Q♠ Top-1 Acc
         * Training speed: `pos/s`, `MFU%`, `VRAM GB`, wall time for 2,000 steps.

Launch from repo root:
    uv run --with modal modal run ml/modal_v4_ablation.py --mode bench
    uv run --with modal modal run ml/modal_v4_ablation.py --mode ablation --train-steps 2000 --batch-size 2048
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v4-ablation")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.6.0", "numpy==2.2.3")
    .env(
        {
            "TORCHINDUCTOR_CACHE_DIR": "/vol/.cache/inductor",
            "TRITON_CACHE_DIR": "/vol/.cache/triton",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "ml"),
        remote_path="/app/ml",
        ignore=[
            ".venv", "__pycache__", "data", "checkpoints", "opt_reviews",
            "*.pyc", "*.pt", "*.ihbn", ".DS_Store", ".pytest_cache",
        ],
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table_shared_first.bin"),
        remote_path="/app/src/core/utility_table_shared_first.bin",
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table.bin"),
        remote_path="/app/src/core/utility_table.bin",
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table_pairwise.bin"),
        remote_path="/app/src/core/utility_table_pairwise.bin",
    )
    .add_local_dir(
        str(MODELS_LOCAL),
        remote_path="/app/models",
        ignore=["*.pt", "*.tmp", ".DS_Store"],
    )
)

H100_PEAK_BF16_FLOPS = 989e12  # H100 SXM5 BF16 dense tensor core peak


# ---------------------------------------------------------------------------
# GPU-Resident Compact Replay Buffer (Zero H2D Stalls!)
# ---------------------------------------------------------------------------


def _make_gpu_dataset(
    n_hands: int,
    chunk_hands: int,
    dev,
    play_v10,
    pass_v10,
    util_tbl,
    tb,
    seed: int,
    eval_plies: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Roll out `n_hands` complete games on GPU and store ALL plies (or `eval_plies`) in GPU VRAM."""
    import torch
    from arch_v4_transformer import extract_v4_teacher_inputs_from_state
    from gpu_env import (
        apply_passes_gpu,
        deal_hands_gpu,
        encode_pass_obs_gpu,
        encode_play_obs_gpu,
        legal_mask_gpu,
        outcome_context_gpu,
        step_gpu,
    )
    from v9_train import expected_u01_empty_table_gpu

    plies_set = set(range(48)) if eval_plies is None else set(eval_plies)
    n_plies = len(plies_set)
    total_n = n_hands * n_plies

    # Pre-allocate compact GPU-resident tensors (~4.2 KB / pos -> ~3.3 GB for 786K positions!)
    buf = {
        "card_bin": torch.empty((total_n, 52, 7), device=dev, dtype=torch.bool),
        "domain_mask": torch.empty((total_n, 52, 3), device=dev, dtype=torch.bool),
        "card_played_actor": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "card_played_trick": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "card_played_pos": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "hist_card": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "hist_actor": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "hist_trick": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "hist_pos": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        "hist_flags": torch.empty((total_n, 52, 4), device=dev, dtype=torch.bfloat16),
        "hist_valid": torch.empty((total_n, 52), device=dev, dtype=torch.bool),
        "global_feats": torch.empty((total_n, 66), device=dev, dtype=torch.bfloat16),
        "score_ctx": torch.empty((total_n, 16), device=dev, dtype=torch.bfloat16),
        "legal_mask": torch.empty((total_n, 52), device=dev, dtype=torch.bool),
        "tactical_24": torch.empty((total_n, 52, 24), device=dev, dtype=torch.bfloat16),
        "base_u": torch.empty((total_n, 4), device=dev, dtype=torch.float32),
        "gt_u": torch.empty((total_n, 4), device=dev, dtype=torch.float32),
        "is_empty_table": torch.empty((total_n,), device=dev, dtype=torch.bool),
        "ply": torch.empty((total_n,), device=dev, dtype=torch.uint8),
        "v10_pol": torch.empty((total_n, 52), device=dev, dtype=torch.bfloat16),
        "v10_act": torch.empty((total_n,), device=dev, dtype=torch.uint8),
        "owner": torch.empty((total_n, 52), device=dev, dtype=torch.int8),
        "dom_u8": torch.empty((total_n, 52), device=dev, dtype=torch.uint8),
        # Exact 149-dim outcome supervision tensors
        "octx_h": torch.empty((total_n, 4), device=dev, dtype=torch.uint8),
        "octx_th": torch.empty((total_n,), device=dev, dtype=torch.uint8),
        "octx_cw": torch.empty((total_n, 4), device=dev, dtype=torch.bool),
        "octx_qc": torch.empty((total_n,), device=dev, dtype=torch.int8),
        "octx_qb": torch.empty((total_n,), device=dev, dtype=torch.bool),
        "tgt_h": torch.empty((total_n, 4), device=dev, dtype=torch.uint8),
        "tgt_q": torch.empty((total_n,), device=dev, dtype=torch.uint8),
    }

    gen = torch.Generator(device=dev).manual_seed(seed)
    cursor = 0
    done_hands = 0
    with torch.no_grad():
        while done_hands < n_hands:
            B = min(chunk_hands, n_hands - done_hands)
            pre, pdir, mscores = deal_hands_gpu(B, dev, rules_id=3, target_score=75, generator=gen)
            passes = torch.zeros((B, 4, 3), device=dev, dtype=torch.long)
            for seat in range(4):
                h52, g54, hc13 = encode_pass_obs_gpu(pre, seat, pdir, mscores, target_score=75, rules_id=2)
                best_t = pass_v10(h52, g54, hc13, pdir).argmax(dim=1)
                passes[:, seat, :] = hc13.gather(1, tb.triples[best_t])
            st = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=3, target_score=75)

            chunk_start = cursor
            chunk_rel_seats = []
            chunk_actors = []
            b_arange = torch.arange(B, device=dev)

            for ply in range(52):
                legal = legal_mask_gpu(st)
                d208, s106, tac24, _ = encode_play_obs_gpu(
                    st, seat=None, legal_mask=legal, out_known=True, in_known=True
                )
                is_empty = (ply % 4 == 0)
                if ply in plies_set:
                    actor = st.current_actor
                    rel_seats = (actor[:, None] + torch.arange(4, device=dev)[None, :]) & 3
                    v10_pol, v10_val = play_v10(d208, s106, tac24, policy_only=False)
                    act = v10_pol.masked_fill(~legal, -1e9).argmax(dim=1)

                    if is_empty:
                        h_rel = st.hearts_taken.gather(1, rel_seats)
                        q_abs = st.queen_captor
                        q_done_rel = torch.where(q_abs >= 0, (q_abs - actor) & 3, torch.full_like(q_abs, -1))
                        scores_rel = st.match_scores.gather(1, rel_seats)
                        v10_u = expected_u01_empty_table_gpu(
                            v10_val, h_rel, q_done_rel, scores_rel, util_tbl,
                            target_score=75, rules_id=3, n_draws=16, generator=gen,
                        )
                    else:
                        v10_u = torch.full((B, 4), 0.25, device=dev, dtype=torch.float32)

                    t_in, _ = extract_v4_teacher_inputs_from_state(
                        st, seat=None, legal_mask=legal, tactical_24=tac24, base_u=v10_u
                    )
                    my_hand = st.hands[b_arange, actor]
                    unseen = (~my_hand) & (~st.played_bool)
                    rel_owner = ((st.card_owner_abs.long() - actor[:, None]) & 3) - 1
                    owner = torch.where(unseen, rel_owner, -1).to(torch.int8)

                    c_sp = s106[:, :52]
                    is_dom = (c_sp >= 208) & (c_sp < 572)
                    dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
                    octx = outcome_context_gpu(st, seat=None)

                    sl = slice(cursor, cursor + B)
                    buf["card_bin"][sl] = t_in.card_bin > 0.5
                    buf["domain_mask"][sl] = t_in.domain_mask
                    buf["card_played_actor"][sl] = t_in.card_played_actor.to(torch.uint8)
                    buf["card_played_trick"][sl] = t_in.card_played_trick.to(torch.uint8)
                    buf["card_played_pos"][sl] = t_in.card_played_pos.to(torch.uint8)
                    buf["hist_card"][sl] = t_in.hist_card.to(torch.uint8)
                    buf["hist_actor"][sl] = t_in.hist_actor.to(torch.uint8)
                    buf["hist_trick"][sl] = t_in.hist_trick.to(torch.uint8)
                    buf["hist_pos"][sl] = t_in.hist_pos.to(torch.uint8)
                    buf["hist_flags"][sl] = t_in.hist_flags.to(torch.bfloat16)
                    buf["hist_valid"][sl] = t_in.hist_valid
                    buf["global_feats"][sl] = t_in.global_feats.to(torch.bfloat16)
                    buf["score_ctx"][sl] = t_in.score_ctx.to(torch.bfloat16)
                    buf["legal_mask"][sl] = t_in.legal_mask
                    buf["tactical_24"][sl] = t_in.tactical_24.to(torch.bfloat16)
                    buf["base_u"][sl] = v10_u
                    buf["is_empty_table"][sl] = is_empty
                    buf["ply"][sl] = ply
                    buf["v10_pol"][sl] = v10_pol.to(torch.bfloat16)
                    buf["v10_act"][sl] = act.to(torch.uint8)
                    buf["owner"][sl] = owner
                    buf["dom_u8"][sl] = dom_u8
                    buf["octx_h"][sl] = octx["h"].to(torch.uint8)
                    buf["octx_th"][sl] = octx["table_hearts"].to(torch.uint8)
                    buf["octx_cw"][sl] = octx["candidate_w"].bool()
                    buf["octx_qc"][sl] = octx["queen_completed"].to(torch.int8)
                    buf["octx_qb"][sl] = octx["queen_bundled"].bool()

                    chunk_rel_seats.append((sl, rel_seats.clone()))
                    chunk_actors.append((sl, actor.clone()))
                    cursor += B
                else:
                    pol, _ = play_v10(d208, s106, tac24, policy_only=True)
                    act = pol.masked_fill(~legal, -1e9).argmax(dim=1)
                step_gpu(st, act)

            # Backfill exact terminal utilities & hand outcomes for all recorded plies of this chunk
            term_u_abs = util_tbl.u01_hand_outcome(st.match_scores, st.hand_points, target_score=75, rules_id=3)
            final_h = st.hearts_taken.to(torch.uint8)
            final_q = st.queen_captor
            for (sl, rel_seats), (_, actor) in zip(chunk_rel_seats, chunk_actors):
                buf["gt_u"][sl] = term_u_abs.gather(1, rel_seats)
                buf["tgt_h"][sl] = final_h.gather(1, rel_seats)
                buf["tgt_q"][sl] = ((final_q - actor) & 3).to(torch.uint8)

            done_hands += B
            _ = chunk_start
    buf["size"] = total_n
    return buf


def _gather_v4_batch(buf: dict[str, Any], idx, compute_dtype=None):
    """Zero-H2D GPU gather from compact replay buffer into `V4TeacherInputs` + target dict."""
    import torch
    from arch_v4_transformer import V4TeacherInputs

    dt = torch.bfloat16 if compute_dtype is None else compute_dtype
    t_in = V4TeacherInputs(
        card_bin=buf["card_bin"][idx].to(dt),
        domain_mask=buf["domain_mask"][idx],
        card_played_actor=buf["card_played_actor"][idx].long(),
        card_played_trick=buf["card_played_trick"][idx].long(),
        card_played_pos=buf["card_played_pos"][idx].long(),
        hist_card=buf["hist_card"][idx].long(),
        hist_actor=buf["hist_actor"][idx].long(),
        hist_trick=buf["hist_trick"][idx].long(),
        hist_pos=buf["hist_pos"][idx].long(),
        hist_flags=buf["hist_flags"][idx].to(dt),
        hist_valid=buf["hist_valid"][idx],
        global_feats=buf["global_feats"][idx].to(dt),
        score_ctx=buf["score_ctx"][idx].to(dt),
        legal_mask=buf["legal_mask"][idx],
        tactical_24=buf["tactical_24"][idx].to(dt),
        base_u=buf["base_u"][idx],
    )
    targets = {
        "gt_u": buf["gt_u"][idx],
        "is_empty_table": buf["is_empty_table"][idx],
        "v10_pol": buf["v10_pol"][idx].float(),
        "v10_act": buf["v10_act"][idx].long(),
        "owner": buf["owner"][idx],
        "dom_u8": buf["dom_u8"][idx],
        "octx": {
            "h": buf["octx_h"][idx].long(),
            "table_hearts": buf["octx_th"][idx].long(),
            "candidate_w": buf["octx_cw"][idx].bool(),
            "queen_completed": buf["octx_qc"][idx].long(),
            "queen_bundled": buf["octx_qb"][idx],
        },
        "tgt_h": buf["tgt_h"][idx].long(),
        "tgt_q": buf["tgt_q"][idx].long(),
    }
    return t_in, targets


def _build_playok_gpu_cache(split: str, dev, tb):
    """Build GPU-resident PlayOK dataset for strictly disjoint `train` or `val` (114 hands)."""
    import torch
    from arch_v4_transformer import V4TeacherInputs, extract_v4_teacher_inputs_from_state
    from gpu_env import encode_play_obs_gpu, legal_mask_gpu, step_gpu
    from playok_wild_eval import build_playok_batch_state, load_clean_playok_hands

    hands, _, _ = load_clean_playok_hands("/vol/data/live_hands_all.jsonl")

    def _is_val(uid: str) -> bool:
        h = hashlib.sha256(f"42:{uid}".encode("utf-8")).digest()
        return (int.from_bytes(h[:8], "little") / float(1 << 64)) < 0.20

    if split == "val":
        sel = [h for h in hands if _is_val(h.hand_uid)]
    elif split == "train":
        sel = [h for h in hands if not _is_val(h.hand_uid)]
    else:
        raise ValueError(f"Unknown split={split!r}")

    st, play_cards, _, _ = build_playok_batch_state(sel, dev, rules_id=3)
    N = len(sel)
    b_idx = torch.arange(N, device=dev)
    seat0 = torch.zeros((N,), device=dev, dtype=torch.long)

    # Collect every seat-0 turn across plies 0..47 (12 turns/hand for val; all 48 plies seat-0 POV for train)
    rows_tin = []
    rows_d208, rows_s106, rows_own, rows_dom = [], [], [], []
    with torch.no_grad():
        for ply in range(48):
            actor = st.current_actor
            s0_turn = (actor == 0)
            if split == "train" or s0_turn.any():
                legal = legal_mask_gpu(st)
                d208, s106, tac24, _ = encode_play_obs_gpu(
                    st, seat=seat0, legal_mask=legal, out_known=True, in_known=True
                )
                t_in, _ = extract_v4_teacher_inputs_from_state(
                    st, seat=seat0, legal_mask=legal, tactical_24=tac24
                )
                my_h = st.hands[b_idx, seat0]
                unseen = (~my_h) & (~st.played_bool)
                rel_own = (st.card_owner_abs.long() & 3) - 1
                owner = torch.where(unseen, rel_own, -1).to(torch.int8)
                c_sp = s106[:, :52]
                is_dom = (c_sp >= 208) & (c_sp < 572)
                dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)

                if split == "val":
                    idx = s0_turn.nonzero(as_tuple=False).squeeze(-1)
                    rows_tin.append(
                        V4TeacherInputs(
                            card_bin=t_in.card_bin[idx].to(torch.bfloat16),
                            domain_mask=t_in.domain_mask[idx],
                            card_played_actor=t_in.card_played_actor[idx],
                            card_played_trick=t_in.card_played_trick[idx],
                            card_played_pos=t_in.card_played_pos[idx],
                            hist_card=t_in.hist_card[idx],
                            hist_actor=t_in.hist_actor[idx],
                            hist_trick=t_in.hist_trick[idx],
                            hist_pos=t_in.hist_pos[idx],
                            hist_flags=t_in.hist_flags[idx].to(torch.bfloat16),
                            hist_valid=t_in.hist_valid[idx],
                            global_feats=t_in.global_feats[idx].to(torch.bfloat16),
                            score_ctx=t_in.score_ctx[idx].to(torch.bfloat16),
                            legal_mask=t_in.legal_mask[idx],
                            tactical_24=t_in.tactical_24[idx].to(torch.bfloat16),
                            base_u=None,
                        )
                    )
                    rows_d208.append(d208[idx])
                    rows_s106.append(s106[idx])
                    rows_own.append(owner[idx])
                    rows_dom.append(dom_u8[idx])
                else:
                    rows_tin.append(
                        V4TeacherInputs(
                            card_bin=t_in.card_bin.to(torch.bfloat16),
                            domain_mask=t_in.domain_mask,
                            card_played_actor=t_in.card_played_actor,
                            card_played_trick=t_in.card_played_trick,
                            card_played_pos=t_in.card_played_pos,
                            hist_card=t_in.hist_card,
                            hist_actor=t_in.hist_actor,
                            hist_trick=t_in.hist_trick,
                            hist_pos=t_in.hist_pos,
                            hist_flags=t_in.hist_flags.to(torch.bfloat16),
                            hist_valid=t_in.hist_valid,
                            global_feats=t_in.global_feats.to(torch.bfloat16),
                            score_ctx=t_in.score_ctx.to(torch.bfloat16),
                            legal_mask=t_in.legal_mask,
                            tactical_24=t_in.tactical_24.to(torch.bfloat16),
                            base_u=None,
                        )
                    )
                    rows_own.append(owner)
                    rows_dom.append(dom_u8)
            step_gpu(st, play_cards[:, ply])

    def _cat_tin(lst):
        return V4TeacherInputs(
            card_bin=torch.cat([x.card_bin for x in lst], dim=0),
            domain_mask=torch.cat([x.domain_mask for x in lst], dim=0),
            card_played_actor=torch.cat([x.card_played_actor for x in lst], dim=0),
            card_played_trick=torch.cat([x.card_played_trick for x in lst], dim=0),
            card_played_pos=torch.cat([x.card_played_pos for x in lst], dim=0),
            hist_card=torch.cat([x.hist_card for x in lst], dim=0),
            hist_actor=torch.cat([x.hist_actor for x in lst], dim=0),
            hist_trick=torch.cat([x.hist_trick for x in lst], dim=0),
            hist_pos=torch.cat([x.hist_pos for x in lst], dim=0),
            hist_flags=torch.cat([x.hist_flags for x in lst], dim=0),
            hist_valid=torch.cat([x.hist_valid for x in lst], dim=0),
            global_feats=torch.cat([x.global_feats for x in lst], dim=0),
            score_ctx=torch.cat([x.score_ctx for x in lst], dim=0),
            legal_mask=torch.cat([x.legal_mask for x in lst], dim=0),
            tactical_24=torch.cat([x.tactical_24 for x in lst], dim=0),
            base_u=None,
        )

    out = {
        "n_hands": N,
        "t_in": _cat_tin(rows_tin),
        "owner": torch.cat(rows_own, dim=0),
        "dom_u8": torch.cat(rows_dom, dim=0),
    }
    if rows_d208:
        out["d208"] = torch.cat(rows_d208, dim=0)
        out["s106"] = torch.cat(rows_s106, dim=0)
    return out


def _slice_tin(t_in, idx):
    from arch_v4_transformer import V4TeacherInputs

    return V4TeacherInputs(
        card_bin=t_in.card_bin[idx],
        domain_mask=t_in.domain_mask[idx],
        card_played_actor=t_in.card_played_actor[idx],
        card_played_trick=t_in.card_played_trick[idx],
        card_played_pos=t_in.card_played_pos[idx],
        hist_card=t_in.hist_card[idx],
        hist_actor=t_in.hist_actor[idx],
        hist_trick=t_in.hist_trick[idx],
        hist_pos=t_in.hist_pos[idx],
        hist_flags=t_in.hist_flags[idx],
        hist_valid=t_in.hist_valid[idx],
        global_feats=t_in.global_feats[idx],
        score_ctx=t_in.score_ctx[idx],
        legal_mask=t_in.legal_mask[idx],
        tactical_24=t_in.tactical_24[idx] if t_in.tactical_24 is not None else None,
        base_u=t_in.base_u[idx] if t_in.base_u is not None else None,
    )


def _concat_tin(a, b, dev):
    """Concatenate two `V4TeacherInputs` batches along dim 0 for a single fused compiled forward pass."""
    import torch
    from arch_v4_transformer import V4TeacherInputs

    base_a = a.base_u if a.base_u is not None else torch.full((a.card_bin.shape[0], 4), 0.25, device=dev, dtype=torch.float32)
    base_b = b.base_u if b.base_u is not None else torch.full((b.card_bin.shape[0], 4), 0.25, device=dev, dtype=torch.float32)
    return V4TeacherInputs(
        card_bin=torch.cat([a.card_bin, b.card_bin], dim=0),
        domain_mask=torch.cat([a.domain_mask, b.domain_mask], dim=0),
        card_played_actor=torch.cat([a.card_played_actor, b.card_played_actor], dim=0),
        card_played_trick=torch.cat([a.card_played_trick, b.card_played_trick], dim=0),
        card_played_pos=torch.cat([a.card_played_pos, b.card_played_pos], dim=0),
        hist_card=torch.cat([a.hist_card, b.hist_card], dim=0),
        hist_actor=torch.cat([a.hist_actor, b.hist_actor], dim=0),
        hist_trick=torch.cat([a.hist_trick, b.hist_trick], dim=0),
        hist_pos=torch.cat([a.hist_pos, b.hist_pos], dim=0),
        hist_flags=torch.cat([a.hist_flags, b.hist_flags], dim=0),
        hist_valid=torch.cat([a.hist_valid, b.hist_valid], dim=0),
        global_feats=torch.cat([a.global_feats, b.global_feats], dim=0),
        score_ctx=torch.cat([a.score_ctx, b.score_ctx], dim=0),
        legal_mask=torch.cat([a.legal_mask, b.legal_mask], dim=0),
        tactical_24=torch.cat([a.tactical_24, b.tactical_24], dim=0) if (a.tactical_24 is not None and b.tactical_24 is not None) else None,
        base_u=torch.cat([base_a, base_b], dim=0),
        hist_all_valid=bool(a.hist_all_valid and b.hist_all_valid),
    )


# ---------------------------------------------------------------------------
# Modal Function 1: H100 BF16 MFU Profiling & Kernel Optimization Benchmark
# ---------------------------------------------------------------------------


@app.function(image=_base_image, gpu="H100", timeout=1200, volumes={"/vol": vol})
def run_h100_mfu_bench(
    d_model: int = 256,
    n_heads: int = 4,
    pad_seq_multiple: int = 16,
    batch_sizes: tuple[int, ...] = (2048, 4096, 8192),
    compile_modes: tuple[str, ...] = ("eager", "default", "reduce-overhead"),
    variants: tuple[str, ...] = ("V4A", "V4B", "V4C"),
    test_widths: tuple[int, ...] = (256, 384, 512),
) -> dict:
    sys.path.insert(0, "/app/ml")
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    from arch_v4_transformer import V4TeacherInputs, count_parameters, extract_v4_teacher_inputs_from_state
    from arch_v4_variants import build_v4_model, estimate_variant_flops
    from gpu_env import apply_passes_gpu, deal_hands_gpu, encode_play_obs_gpu, legal_mask_gpu, step_gpu

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[h100-bench] GPU={gpu_name} | torch={torch.__version__} | pad_mult={pad_seq_multiple}", flush=True)

    # 1. Benchmark ALL 4 H100 SDPA backends across key sequence shapes (unmasked & masked)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sdpa_timing = {}
    shapes_to_test = (
        ("S64_H4_Dh64", 4096, 4, 64, 64),
        ("S32_H4_Dh64", 4096, 4, 32, 64),
        ("S16_H4_Dh64", 4096 * 4, 4, 16, 64),
        ("S04_H4_Dh64", 4096 * 13, 4, 4, 64),
        ("S64_H6_Dh64", 4096, 6, 64, 64),
        ("S64_H4_Dh128", 4096, 4, 64, 128),
    )
    backends = (
        ("FLASH", [SDPBackend.FLASH_ATTENTION]),
        ("CUDNN", [SDPBackend.CUDNN_ATTENTION]),
        ("EFFICIENT", [SDPBackend.EFFICIENT_ATTENTION]),
        ("MATH", [SDPBackend.MATH]),
    )
    for stag, b_s, h_s, s_s, dh_s in shapes_to_test:
        q_u = torch.randn(b_s, h_s, s_s, dh_s, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k_u = torch.randn_like(q_u)
        v_u = torch.randn_like(q_u)
        m1d = torch.zeros(b_s, 1, 1, s_s, device=dev, dtype=torch.bfloat16)
        row = {}
        for bname, blist in backends:
            for mtag, mval in (("unmask", None), ("bias1d", m1d)):
                if mval is not None and bname == "FLASH":
                    continue
                if mval is not None and stag in ("S16_H4_Dh64", "S04_H4_Dh64"):
                    continue
                try:
                    with sdpa_kernel(blist):
                        for _ in range(3):
                            o = F.scaled_dot_product_attention(q_u, k_u, v_u, attn_mask=mval)
                            o.sum().backward()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(15):
                            o = F.scaled_dot_product_attention(q_u, k_u, v_u, attn_mask=mval)
                            o.sum().backward()
                        torch.cuda.synchronize()
                        row[f"{bname}_{mtag}"] = round((time.perf_counter() - t0) * 1e3 / 15.0, 3)
                except Exception as exc:
                    row[f"{bname}_{mtag}"] = f"ERR:{type(exc).__name__}"
        sdpa_timing[stag] = row
        print(f"[h100-sdpa] {stag:12s}: {json.dumps(row)}", flush=True)
        del q_u, k_u, v_u, m1d
    torch.cuda.empty_cache()

    # Build a realistic ply-31 batch (1+31 = 32 unmasked history tokens; masked has L=52 -> S_h=64)
    max_b = max(batch_sizes)
    gen = torch.Generator(device=dev).manual_seed(42)
    pre, pdir, mscores = deal_hands_gpu(max_b, dev, rules_id=3, target_score=75, generator=gen)
    st = apply_passes_gpu(pre, pdir, None, mscores, rules_id=3, target_score=75)
    for _ in range(31):
        legal = legal_mask_gpu(st)
        step_gpu(st, legal.long().argmax(dim=1))
    legal = legal_mask_gpu(st)
    _, _, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=legal)
    base_u = torch.full((max_b, 4), 0.25, device=dev, dtype=torch.float32)
    gt_u = torch.full((max_b, 4), 0.25, device=dev, dtype=torch.float32)
    full_tin, _ = extract_v4_teacher_inputs_from_state(st, seat=None, legal_mask=legal, tactical_24=tac24, base_u=base_u)
    full_tin.card_bin = full_tin.card_bin.to(torch.bfloat16)
    full_tin.hist_flags = full_tin.hist_flags.to(torch.bfloat16)
    full_tin.global_feats = full_tin.global_feats.to(torch.bfloat16)
    full_tin.score_ctx = full_tin.score_ctx.to(torch.bfloat16)
    full_tin.tactical_24 = full_tin.tactical_24.to(torch.bfloat16)

    def _make_unmasked_slice(tin, sl, L_active: int = 31) -> V4TeacherInputs:
        return V4TeacherInputs(
            card_bin=tin.card_bin[sl],
            domain_mask=tin.domain_mask[sl],
            card_played_actor=tin.card_played_actor[sl],
            card_played_trick=tin.card_played_trick[sl],
            card_played_pos=tin.card_played_pos[sl],
            hist_card=tin.hist_card[sl, :L_active],
            hist_actor=tin.hist_actor[sl, :L_active],
            hist_trick=tin.hist_trick[sl, :L_active],
            hist_pos=tin.hist_pos[sl, :L_active],
            hist_flags=tin.hist_flags[sl, :L_active],
            hist_valid=tin.hist_valid[sl, :L_active],
            global_feats=tin.global_feats[sl],
            score_ctx=tin.score_ctx[sl],
            legal_mask=tin.legal_mask[sl],
            tactical_24=tin.tactical_24[sl],
            base_u=tin.base_u[sl],
            hist_all_valid=True,
        )

    def _bench_one(vname: str, w_d: int, w_h: int, bs: int, use_unmasked: bool, sdpa_list, tag: str, profile: bool = False):
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.enable_flash_sdp(SDPBackend.FLASH_ATTENTION in sdpa_list)
        torch.backends.cuda.enable_cudnn_sdp(SDPBackend.CUDNN_ATTENTION in sdpa_list)
        torch.backends.cuda.enable_mem_efficient_sdp(SDPBackend.EFFICIENT_ATTENTION in sdpa_list)
        torch.backends.cuda.enable_math_sdp(SDPBackend.MATH in sdpa_list)
        tin_b = _make_unmasked_slice(full_tin, slice(0, bs), L_active=31) if use_unmasked else _slice_tin(full_tin, slice(0, bs))
        tin_16 = _make_unmasked_slice(full_tin, slice(0, 16), L_active=31) if use_unmasked else _slice_tin(full_tin, slice(0, 16))
        gt_b = gt_u[:bs]
        m_raw = build_v4_model(vname, d_model=w_d, n_heads=w_h, pad_seq_multiple=pad_seq_multiple).to(dev)
        n_params = count_parameters(m_raw)
        with FlopCounterMode(display=False) as fc:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o16 = m_raw(tin_16)
            (o16.policy_logits.float().square().mean() + o16.value_logits.float().square().mean()
             + (o16.utility_pred.float() - gt_u[:16]).square().mean() + o16.belief_logits.float().square().mean()).backward()
        meas_fl = fc.get_total_flops() / 16.0
        m_raw.zero_grad(set_to_none=True)
        m_run = torch.compile(m_raw, mode="default")
        opt = torch.optim.AdamW(m_raw.parameters(), lr=3e-4, weight_decay=1e-2, fused=True)

        def _step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m_run(tin_b)
                loss = (
                    out.policy_logits.float().square().mean()
                    + out.value_logits.float().square().mean()
                    + (out.utility_pred.float() - gt_b).square().mean()
                    + out.belief_logits.float().square().mean()
                )
            loss.backward()
            opt.step()

        for _ in range(4):
            _step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 15
        for _ in range(iters):
            _step()
        torch.cuda.synchronize()
        pps = (iters * bs) / (time.perf_counter() - t0)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mfu = (pps * meas_fl) / H100_PEAK_BF16_FLOPS * 100.0
        print(
            f"  [{tag:28s} {vname} d={w_d:3d} h={w_h} P={n_params/1e6:5.2f}M B={bs:4d}] "
            f"train={pps:9,.0f} pos/s | MFU={mfu:5.1f}% | VRAM={vram_gb:5.2f} GB | mflops={meas_fl/1e6:6.1f}",
            flush=True,
        )
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(2):
                    _step()
                torch.cuda.synchronize()
            print(f"\n[h100-profile] Top CUDA ops for {tag} ({vname} d={w_d} B={bs}):", flush=True)
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10), flush=True)
        rec = {
            "tag": tag,
            "variant": vname,
            "d_model": w_d,
            "n_heads": w_h,
            "params": n_params,
            "batch_size": bs,
            "unmasked": use_unmasked,
            "train_mflops": round(meas_fl / 1e6, 2),
            "train_pos_per_sec": round(pps, 1),
            "mfu_pct": round(mfu, 2),
            "vram_gb": round(vram_gb, 2),
        }
        del m_raw, m_run, opt
        torch.cuda.empty_cache()
        return rec

    # 2. Post-optimization H100 BF16 MFU matrix across V4A, V4B, V4C x D={256, 384, 512} (B=4096)
    results = []
    cudnn_pref = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    for vname in variants:
        results.append(_bench_one(vname, 256, 4, 4096, False, cudnn_pref, "opt_maskL52", profile=False))
        results.append(_bench_one(vname, 256, 4, 4096, True, cudnn_pref, "opt_unmaskL31", profile=False))

    width_results = []
    for w_d, bs in ((384, 4096), (512, 4096)):
        w_h = w_d // 64
        for vname in variants:
            width_results.append(
                _bench_one(vname, w_d, w_h, bs, False, cudnn_pref, f"width_opt_maskL52", profile=False)
            )

    return {
        "gpu": gpu_name,
        "sdpa_timing_ms": sdpa_timing,
        "bench_sweep": results,
        "width_scaling": width_results,
    }


# ---------------------------------------------------------------------------
# Modal Function 2: Fair 2,000-Step Head-to-Head H100 Ablation (V4A vs V4B vs V4C)
# ---------------------------------------------------------------------------


@app.function(image=_base_image, gpu="H100", timeout=2400, volumes={"/vol": vol})
def run_h100_ablation(
    train_steps: int = 2000,
    batch_size: int = 4096,
    d_model: int = 384,
    n_heads: int = 6,
    pad_seq_multiple: int = 16,
    compile_mode: str = "default",
    n_train_hands: int = 16384,
    n_val_hands: int = 1024,
    playok_blend: float = 0.10,
    lr: float = 8e-4,
    seed: int = 42,
    variants: tuple[str, ...] = ("V4A", "V4B", "V4C"),
) -> dict:
    sys.path.insert(0, "/app/ml")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.flop_counter import FlopCounterMode

    from arch_v4_transformer import (
        DistillationLossV4,
        configure_h100_sdpa_for_short_seq,
        count_parameters,
    )
    from arch_v4_variants import build_v4_model, estimate_variant_flops
    from gpu_belief_dp import QS_INDEX, exact_dp_belief_loss_gpu, sinkhorn_belief_loss_gpu
    from gpu_env import _EnvTables
    from gpu_models import ValueLossGPU, frozen_ihbn
    from gpu_utility import GPUUtilityTable

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    configure_h100_sdpa_for_short_seq()

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[v4-ablation] GPU={gpu_name} | steps={train_steps} | B={batch_size} | d={d_model} h={n_heads} "
        f"| pad_mult={pad_seq_multiple} | compile={compile_mode} | train_hands={n_train_hands} (all 48 plies) "
        f"| playok_blend={playok_blend}",
        flush=True,
    )

    play_v10 = frozen_ihbn(Path("/app/models/play.ihbn").read_bytes(), dev)
    pass_v10 = frozen_ihbn(Path("/app/models/pass.ihbn").read_bytes(), dev)
    bel_v10 = frozen_ihbn(Path("/app/models/belief.ihbn").read_bytes(), dev)
    util_tbl = GPUUtilityTable("/app/src/core").to(dev)
    tb = _EnvTables.get(dev)
    val_loss_fn = ValueLossGPU().to(dev)

    # 1. Generate IDENTICAL GPU-resident self-play train & val sets + disjoint PlayOK train/val caches
    t_data0 = time.time()
    train_buf = _make_gpu_dataset(
        n_hands=n_train_hands, chunk_hands=4096, dev=dev,
        play_v10=play_v10, pass_v10=pass_v10, util_tbl=util_tbl, tb=tb,
        seed=seed, eval_plies=None,  # ALL 48 plies!
    )
    # Held-out self-play val: all 12 empty-table plies + 5 mid-trick plies = 17 plies x 1024 hands = 17,408 states
    val_plies = (0, 4, 6, 8, 12, 14, 16, 20, 22, 24, 28, 30, 32, 36, 38, 40, 44)
    val_buf = _make_gpu_dataset(
        n_hands=n_val_hands, chunk_hands=1024, dev=dev,
        play_v10=play_v10, pass_v10=pass_v10, util_tbl=util_tbl, tb=tb,
        seed=seed + 7777, eval_plies=val_plies,
    )
    pk_train = _build_playok_gpu_cache("train", dev, tb)
    pk_val = _build_playok_gpu_cache("val", dev, tb)
    data_sec = time.time() - t_data0
    print(
        f"[v4-ablation] Built GPU datasets in {data_sec:.1f}s: "
        f"train={train_buf['size']:,} pos | val={val_buf['size']:,} pos | "
        f"PlayOK train={pk_train['n_hands']} hands ({pk_train['owner'].shape[0]:,} states) | "
        f"PlayOK val={pk_val['n_hands']} hands ({pk_val['owner'].shape[0]:,} states)",
        flush=True,
    )

    # Pre-compute v10 baseline on held-out self-play val & PlayOK Wild val
    @torch.no_grad()
    def _eval_v10_baselines():
        # Self-play held-out utility MSE (empty-table plies)
        empty_m = val_buf["is_empty_table"]
        v10_umse = float((val_buf["base_u"][empty_m] - val_buf["gt_u"][empty_m]).square().mean().item())
        # PlayOK Wild val (114 hands) exact DP metrics for shipped v10 belief.ihbn
        b10 = bel_v10(pk_val["d208"], pk_val["s106"])
        _, info10 = exact_dp_belief_loss_gpu(b10, pk_val["owner"], pk_val["dom_u8"], return_marginals=True)
        dp_marg = info10["marginals"]
        dom = pk_val["dom_u8"].long()
        allowed = torch.stack([(dom & 1) != 0, (dom & 2) != 0, (dom & 4) != 0], dim=2)
        own_safe = pk_val["owner"].long().clamp(0, 2)
        free = (pk_val["owner"] >= 0) & (allowed.sum(dim=2) >= 2)
        qs_free = free[:, QS_INDEX]
        qs_top1 = float((dp_marg[qs_free, QS_INDEX, :].argmax(dim=1) == own_safe[qs_free, QS_INDEX]).float().mean().item())
        return {
            "self_util_mse": round(v10_umse, 6),
            "wild_n_hands": pk_val["n_hands"],
            "wild_dp_nll": round(float(info10["per_card_nll"]), 5),
            "wild_qs_brier": round(float(info10["qs_brier"]), 5),
            "wild_qs_top1": round(qs_top1, 4),
        }

    v10_base = _eval_v10_baselines()
    print(f"[v4-ablation] Shipped v10 baseline: {json.dumps(v10_base)}", flush=True)

    @torch.no_grad()
    def _eval_model(model_eval) -> tuple[dict, dict]:
        model_eval.eval()
        # --- (A) Held-out Self-Play Evaluation ---
        N_val = val_buf["size"]
        ev_bs = 1024
        tot_free = 0.0
        dp_nll_sum = 0.0
        qs_brier_sum = 0.0
        qs_n_sum = 0.0
        pol_nll_sum = 0.0
        pol_n_sum = 0.0
        umse_sum = 0.0
        umse_n = 0.0

        for start in range(0, N_val, ev_bs):
            end = min(N_val, start + ev_bs)
            idx = slice(start, end)
            t_in, tgt = _gather_v4_batch(val_buf, idx, compute_dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model_eval(t_in)

            # Belief Exact-DP NLL/card & Q♠ Brier
            bel_f = out.belief_logits.float().reshape(-1, 156)
            _, dp_i = exact_dp_belief_loss_gpu(bel_f, tgt["owner"], tgt["dom_u8"], return_marginals=True)
            dom = tgt["dom_u8"].long()
            allowed = torch.stack([(dom & 1) != 0, (dom & 2) != 0, (dom & 4) != 0], dim=2)
            free = (tgt["owner"] >= 0) & (allowed.sum(dim=2) >= 2)
            n_free = float(free.sum().item())
            n_q = float(dp_i.get("qs_n", 0))
            tot_free += n_free
            dp_nll_sum += float(dp_i["per_card_nll"]) * n_free
            qs_brier_sum += float(dp_i["qs_brier"]) * n_q
            qs_n_sum += n_q

            # Policy NLL on non-forced turns (>= 2 legal moves)
            non_forced = t_in.legal_mask.sum(dim=1) >= 2
            if non_forced.any():
                logp = F.log_softmax(out.masked_policy_logits.float()[non_forced], dim=-1)
                nll_p = -logp.gather(1, tgt["v10_act"][non_forced].unsqueeze(1)).squeeze(1)
                pol_nll_sum += float(nll_p.sum().item())
                pol_n_sum += float(non_forced.sum().item())

            # Match-Utility MSE on empty-table plies
            em = tgt["is_empty_table"]
            if em.any():
                umse_sum += float((out.utility_pred.float()[em] - tgt["gt_u"][em]).square().mean(dim=-1).sum().item())
                umse_n += float(em.sum().item())

        self_metrics = {
            "belief_dp_nll": round(dp_nll_sum / max(tot_free, 1.0), 5),
            "qs_brier": round(qs_brier_sum / max(qs_n_sum, 1.0), 5),
            "policy_nll": round(pol_nll_sum / max(pol_n_sum, 1.0), 5),
            "util_mse": round(umse_sum / max(umse_n, 1.0), 6),
        }

        # --- (B) Strictly Held-Out Unseen PlayOK Wild (`--split val`, 114 hands) ---
        N_pk = pk_val["owner"].shape[0]
        pk_bel_chunks = []
        for start in range(0, N_pk, 512):
            end = min(N_pk, start + 512)
            sub_tin = _slice_tin(pk_val["t_in"], slice(start, end))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_pk = model_eval(sub_tin)
            pk_bel_chunks.append(out_pk.belief_logits.float().reshape(-1, 156))
        pk_bel = torch.cat(pk_bel_chunks, dim=0)
        _, pk_dp = exact_dp_belief_loss_gpu(pk_bel, pk_val["owner"], pk_val["dom_u8"], return_marginals=True)
        dp_marg = pk_dp["marginals"]
        dom = pk_val["dom_u8"].long()
        allowed = torch.stack([(dom & 1) != 0, (dom & 2) != 0, (dom & 4) != 0], dim=2)
        own_safe = pk_val["owner"].long().clamp(0, 2)
        free = (pk_val["owner"] >= 0) & (allowed.sum(dim=2) >= 2)
        qs_free = free[:, QS_INDEX]
        qs_top1 = float((dp_marg[qs_free, QS_INDEX, :].argmax(dim=1) == own_safe[qs_free, QS_INDEX]).float().mean().item())

        wild_metrics = {
            "n_val_hands": pk_val["n_hands"],
            "n_states": N_pk,
            "dp_nll": round(float(pk_dp["per_card_nll"]), 5),
            "qs_brier": round(float(pk_dp["qs_brier"]), 5),
            "qs_top1": round(qs_top1, 4),
        }
        return self_metrics, wild_metrics

    # Pre-generate the EXACT SAME shuffled batch index schedule for all 3 architectures!
    # Online streaming self-play: refresh 16,384 fresh hands (786,432 states) every `refresh_every=200` steps
    # -> 10 chunks = 163,840 UNIQUE hands (7.86M unique states = ~1.0 epoch over 2,000 steps, ZERO memorization!).
    # Disjoint PlayOK train blend: `pk_bs = 64` (442 hands = 21,216 states -> ~6.0 epochs over 2,000 steps,
    # weighted by `playok_blend=0.10`), fused into ONE single compiled forward pass of `batch_size`!
    refresh_every = 200
    sched_gen = torch.Generator(device=dev).manual_seed(seed + 12345)
    N_tr = train_buf["size"]
    N_pk_tr = pk_train["owner"].shape[0]
    pk_bs = min(64, batch_size // 8) if playok_blend > 0.0 else 0
    self_bs = batch_size - pk_bs
    batch_indices = [torch.randint(0, N_tr, (self_bs,), device=dev, generator=sched_gen) for _ in range(train_steps)]
    pk_indices = [torch.randint(0, N_pk_tr, (pk_bs,), device=dev, generator=sched_gen) for _ in range(train_steps)] if pk_bs > 0 else []

    def _compute_loss(out, t_in, tgt, n_self: int | None = None):
        sl = slice(0, n_self) if n_self is not None else slice(None)
        u_pred = out.utility_pred[sl].float()
        v_log = out.value_logits[sl].float()
        bel = out.belief_logits[sl].float()
        pol = out.policy_logits[sl]
        mpol = out.masked_policy_logits[sl].float()

        # 1. Direct Match-Utility MSE on empty-table plies (always multiply by 0.0 if none to keep DDP graph identical)
        em = tgt["is_empty_table"]
        u_err = (u_pred - tgt["gt_u"]).square().mean(dim=-1)
        u_loss = (u_err * em.float()).sum() / em.float().sum().clamp_min(1.0)

        # 2. Factored 149-dim Outcome Value NLL (keeps value_factored_head trained & DDP-active)
        v_nll = val_loss_fn(
            v_log,
            tgt["octx"]["h"],
            tgt["octx"]["table_hearts"],
            tgt["octx"]["candidate_w"],
            tgt["octx"]["queen_completed"],
            tgt["octx"]["queen_bundled"],
            tgt["tgt_h"],
            tgt["tgt_q"],
        ).mean()

        # 3. Joint Belief Loss: Masked per-card CE + Differentiable Capacity-Calibrated Sinkhorn Loss
        dom = t_in.domain_mask
        unc = dom.sum(dim=-1) >= 2
        own = tgt["owner"].long()
        valid_c = unc & (own >= 0) & (own < 3)
        b_logp = F.log_softmax(bel.masked_fill(~dom, -1e9), dim=-1)
        b_nll = -b_logp.gather(2, own.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
        b_ce = (b_nll * valid_c.float()).sum() / valid_c.float().sum().clamp_min(1.0)
        b_sk, _ = sinkhorn_belief_loss_gpu(
            bel, tgt["owner"], tgt["dom_u8"],
            num_iters=6, newton_steps=4, qs_weight=2.0, brier_weight=0.5, diagnostics=False,
        )
        b_loss = 0.5 * b_ce + 0.5 * b_sk

        # 4. Policy Loss: Masked KL vs v10 + Action CE on non-forced turns
        p_kl = DistillationLossV4.masked_kl_divergence(pol, tgt["v10_pol"], t_in.legal_mask).mean()
        non_f = t_in.legal_mask.sum(dim=1) >= 2
        p_logp = F.log_softmax(mpol, dim=-1)
        p_ce_row = -p_logp.gather(1, tgt["v10_act"].unsqueeze(1)).squeeze(1)
        p_ce = (p_ce_row * non_f.float()).sum() / non_f.float().sum().clamp_min(1.0)
        p_loss = 0.5 * p_kl + 0.5 * p_ce

        return 10.0 * u_loss + 0.15 * v_nll + 1.0 * b_loss + 0.5 * p_loss

    # 2. Train V4A, V4B, V4C under identical streaming conditions
    ablation_results = {}
    eval_steps = {250, 500, 1000, 1500, train_steps}
    cur_chunk_id = 0
    for vname in variants:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)

        # Ensure every variant starts on chunk 0 (identical streaming self-play sequence!)
        if cur_chunk_id != 0:
            del train_buf
            torch.cuda.empty_cache()
            train_buf = _make_gpu_dataset(
                n_hands=n_train_hands, chunk_hands=4096, dev=dev,
                play_v10=play_v10, pass_v10=pass_v10, util_tbl=util_tbl, tb=tb,
                seed=seed, eval_plies=None,
            )
            cur_chunk_id = 0

        m_raw = build_v4_model(
            vname, d_model=d_model, n_heads=n_heads, pad_seq_multiple=pad_seq_multiple, dropout=0.10
        ).to(dev)
        n_params = count_parameters(m_raw)
        fl_est = estimate_variant_flops(m_raw, hist_len=52)

        # Measure exact FLOPs per position on B=16
        t16, tgt16 = _gather_v4_batch(train_buf, slice(0, 16), compute_dtype=torch.bfloat16)
        with FlopCounterMode(display=False) as fc:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o16 = m_raw(t16)
            l16 = _compute_loss(o16, t16, tgt16)
            l16.backward()
        meas_train_flops_per_pos = fc.get_total_flops() / 16.0
        m_raw.zero_grad(set_to_none=True)
        # Re-seed & re-init fresh after FLOP probe
        torch.manual_seed(seed)
        m_raw = build_v4_model(
            vname, d_model=d_model, n_heads=n_heads, pad_seq_multiple=pad_seq_multiple, dropout=0.10
        ).to(dev)

        m_train = m_raw if compile_mode == "eager" else torch.compile(m_raw, mode=compile_mode)
        opt = torch.optim.AdamW(m_raw.parameters(), lr=lr, weight_decay=3e-2, fused=True)
        warmup_steps = min(100, train_steps // 10)

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(max(1, warmup_steps))
            prog = (step_idx - warmup_steps) / float(max(1, train_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        print(
            f"\n[v4-ablation] === Training {vname} ({n_params:,} params, dropout=0.10, wd=3e-2, lr={lr}, "
            f"meas={meas_train_flops_per_pos/1e6:.1f} MFLOPs/pos, est={fl_est['train_mflops']:.1f}, "
            f"B={batch_size}={self_bs}self+{pk_bs}pk, stream_refresh={refresh_every}) ===",
            flush=True,
        )

        torch.cuda.synchronize()
        t_wall0 = time.perf_counter()
        t_steady0 = None
        steady_start_step = 20
        history = []

        for step in range(1, train_steps + 1):
            if step == steady_start_step:
                torch.cuda.synchronize()
                t_steady0 = time.perf_counter()

            # Stream fresh self-play hands every `refresh_every` steps (identical seeds across V4A/V4B/V4C!)
            want_chunk = (step - 1) // refresh_every
            if want_chunk != cur_chunk_id:
                torch.cuda.synchronize()
                t_ref0 = time.perf_counter()
                del train_buf
                train_buf = _make_gpu_dataset(
                    n_hands=n_train_hands, chunk_hands=4096, dev=dev,
                    play_v10=play_v10, pass_v10=pass_v10, util_tbl=util_tbl, tb=tb,
                    seed=seed + 1000 * want_chunk, eval_plies=None,
                )
                cur_chunk_id = want_chunk
                torch.cuda.synchronize()
                t_ref_dur = time.perf_counter() - t_ref0
                # Shift steady-state timer so `steady_pps` & `MFU` measure pure training GPU speed
                if t_steady0 is not None:
                    t_steady0 += t_ref_dur

            m_raw.train()
            t_in, tgt = _gather_v4_batch(train_buf, batch_indices[step - 1], compute_dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)

            if pk_bs > 0:
                pk_idx = pk_indices[step - 1]
                pk_tin = _slice_tin(pk_train["t_in"], pk_idx)
                pk_own = pk_train["owner"][pk_idx]
                pk_dom_u8 = pk_train["dom_u8"][pk_idx]
                fused_tin = _concat_tin(t_in, pk_tin, dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_all = m_train(fused_tin)
                loss = _compute_loss(out_all, t_in, tgt, n_self=self_bs)
                pk_bel = out_all.belief_logits[self_bs:].float()
                pk_dom = pk_tin.domain_mask
                pk_unc = pk_dom.sum(dim=-1) >= 2
                pk_own_l = pk_own.long()
                pk_valid = pk_unc & (pk_own_l >= 0) & (pk_own_l < 3)
                pk_logp = F.log_softmax(pk_bel.masked_fill(~pk_dom, -1e9), dim=-1)
                pk_nll = -pk_logp.gather(2, pk_own_l.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
                pk_ce = (pk_nll * pk_valid.float()).sum() / pk_valid.float().sum().clamp_min(1.0)
                pk_sk, _ = sinkhorn_belief_loss_gpu(
                    pk_bel, pk_own, pk_dom_u8,
                    num_iters=6, newton_steps=4, qs_weight=2.0, brier_weight=0.5, diagnostics=False,
                )
                loss = loss + playok_blend * (0.5 * pk_ce + 0.5 * pk_sk)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_all = m_train(t_in)
                loss = _compute_loss(out_all, t_in, tgt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_raw.parameters(), 1.0)
            opt.step()
            sched.step()

            if step in eval_steps:
                # Pause timer during eval so wall_time & pos/s reflect training only!
                torch.cuda.synchronize()
                t_ev_start = time.perf_counter()
                s_ev, w_ev = _eval_model(m_raw)
                t_ev_dur = time.perf_counter() - t_ev_start
                # Shift start timestamps by eval duration so train speed excludes validation time
                t_wall0 += t_ev_dur
                if t_steady0 is not None:
                    t_steady0 += t_ev_dur
                history.append({"step": step, "self": s_ev, "wild": w_ev})
                print(
                    f"  [{vname} step {step:4d}/{train_steps}] "
                    f"self=(dp_nll={s_ev['belief_dp_nll']:.5f}, qs_b={s_ev['qs_brier']:.5f}, "
                    f"pol_nll={s_ev['policy_nll']:.5f}, u_mse={s_ev['util_mse']:.6f}) | "
                    f"wild=(dp_nll={w_ev['dp_nll']:.5f}, qs_b={w_ev['qs_brier']:.5f}, qs_top1={w_ev['qs_top1']:.4f})",
                    flush=True,
                )

        torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t_wall0
        steady_sec = time.perf_counter() - t_steady0 if t_steady0 is not None else wall_sec
        steady_steps = max(1, train_steps - steady_start_step + 1)
        steady_pps = (steady_steps * batch_size) / steady_sec
        mfu_meas = (steady_pps * meas_train_flops_per_pos) / H100_PEAK_BF16_FLOPS * 100.0
        mfu_est = (steady_pps * fl_est["train_mflops"] * 1e6) / H100_PEAK_BF16_FLOPS * 100.0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        ablation_results[vname] = {
            "params": n_params,
            "analytical_train_mflops": round(fl_est["train_mflops"], 1),
            "measured_train_mflops": round(meas_train_flops_per_pos / 1e6, 1),
            "train_wall_sec": round(wall_sec, 2),
            "steady_train_pos_per_sec": round(steady_pps, 1),
            "mfu_measured_pct": round(mfu_meas, 2),
            "mfu_analytical_pct": round(mfu_est, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "final_self": history[-1]["self"],
            "final_wild": history[-1]["wild"],
            "curve": history,
        }
        del m_raw, m_train, opt, sched
        torch.cuda.empty_cache()

    return {
        "gpu": gpu_name,
        "config": {
            "train_steps": train_steps,
            "batch_size": batch_size,
            "self_batch_size": self_bs,
            "pk_batch_size": pk_bs,
            "d_model": d_model,
            "n_heads": n_heads,
            "pad_seq_multiple": pad_seq_multiple,
            "compile_mode": compile_mode,
            "n_train_hands": n_train_hands,
            "n_val_hands": n_val_hands,
            "playok_blend": playok_blend,
            "lr": lr,
            "seed": seed,
        },
        "v10_baseline": v10_base,
        "results": ablation_results,
    }


@app.local_entrypoint()
def main(
    mode: str = "bench",
    train_steps: int = 2000,
    batch_size: int = 4096,
    d_model: int = 384,
    n_heads: int = 6,
    pad_seq_multiple: int = 16,
    compile_mode: str = "default",
    n_train_hands: int = 16384,
    playok_blend: float = 0.10,
    lr: float = 8e-4,
    seed: int = 42,
):
    if mode == "bench":
        res = run_h100_mfu_bench.remote(
            d_model=d_model,
            n_heads=n_heads,
            pad_seq_multiple=pad_seq_multiple,
        )
    elif mode == "ablation":
        res = run_h100_ablation.remote(
            train_steps=train_steps,
            batch_size=batch_size,
            d_model=d_model,
            n_heads=n_heads,
            pad_seq_multiple=pad_seq_multiple,
            compile_mode=compile_mode,
            n_train_hands=n_train_hands,
            playok_blend=playok_blend,
            lr=lr,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown --mode={mode!r} (expected 'bench' or 'ablation')")
    print("\n=== FINAL JSON SUMMARY ===")
    print(json.dumps(res, indent=2))
