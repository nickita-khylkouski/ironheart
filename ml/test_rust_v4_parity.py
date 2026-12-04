#!/usr/bin/env python3
"""End-to-End Python -> Rust Cross-Language Numerical Parity Fixture Generator & Gate.

Instantiates real PyTorch V4 models, exports `.ihbn` binaries through the production
exporters (`ml/export_v4_ihbn.py` & `ml/pass_v4_transformer.py`), simulates 16 diverse
realistic Hearts play states + 8 diverse 13-card pass hands in `ml/gpu_env.py`, and
dumps all inputs, intermediate features, PyTorch FP32 outputs, and Python INT8-reference
outputs for verification by `tests/v4_python_rust_parity.rs` on x86_64 AVX2 / ARM64 NEON.

Usage:
    ml/.venv/bin/python ml/test_rust_v4_parity.py --out-dir /tmp/ironheart_v4_parity
"""
from __future__ import annotations

import argparse
import binascii
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ihbn as ihbn_mod  # noqa: E402
from arch_v4_transformer import (  # noqa: E402
    PlayBeliefTransformerV4,
    PlayNetV4Student,
    TRICK_REL_BAG_ROWS,
    V4StudentConfig,
    V4TeacherConfig,
    compose_utility_residual,
    extract_v4_teacher_inputs_from_state,
)
from export_v4_ihbn import (  # noqa: E402
    export_v4_student_ihbn,
    export_v4_transformer_ihbn,
    read_ihbn_v4,
    v4_student_int8_forward,
)
from gpu_env import (  # noqa: E402
    PLAY_BAG_ROWS,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    step_gpu,
)
from pass_v4_transformer import (  # noqa: E402
    ARCH_ID_PASS_V4,
    PassNetV4Student,
    PassV4StudentConfig,
    compute_kept_profile_24,
)


def _align16(x: int) -> int:
    return (x + 15) & ~15


def serialize_pass_v4_ihbn_8desc(descriptors: list[dict[str, Any]], rules_id: int = 3) -> bytes:
    """Serialize 8-descriptor `PassNetV4Student` (`MODEL_KIND_PASS=3`, `ARCH_ID_PASS_V4=0x0001_0013`).

    Note: `ml/pass_v4_transformer.py` currently only exposes `export_ihbn_compat` (5 descriptors,
    `ARCH_ID_PASS_V3`), while `build_ihbn_descriptors()` already emits the exact 8 descriptors.
    This helper writes the exact 16B-aligned `.ihbn` container expected by `src/ml/ihbn.rs`.
    """
    n = len(descriptors)
    if n != 8:
        raise ValueError(f"Expected 8 descriptors for PassNetV4Student, got {n}")
    cursor = ihbn_mod.HEADER_LEN + n * ihbn_mod.DESCRIPTOR_LEN
    payloads: list[tuple[int, bytes]] = []
    infos: list[tuple[int, int, int, int, int, int]] = []
    for i, d in enumerate(descriptors):
        op = int(d["op"])
        q = np.asarray(d["q"], dtype=np.int8)
        scales = np.asarray(d["scales"], dtype=np.float32).ravel()
        biases = np.asarray(d["biases"], dtype=np.float32).ravel()
        rows, cols = q.shape
        vec = cols if op == ihbn_mod.OP_EMBED_BAG else rows
        assert scales.shape == (vec,) and biases.shape == (vec,)
        assert np.all(np.isfinite(scales)) and np.all(scales > 0)
        assert np.all(np.isfinite(biases))
        q_bytes = q.tobytes()
        s_bytes = scales.astype("<f4", copy=False).tobytes()
        b_bytes = biases.astype("<f4", copy=False).tobytes()
        cursor = _align16(cursor)
        qo = cursor
        payloads.append((qo, q_bytes))
        cursor += len(q_bytes)
        cursor = _align16(cursor)
        so = cursor
        payloads.append((so, s_bytes))
        cursor += len(s_bytes)
        cursor = _align16(cursor)
        bo = cursor
        payloads.append((bo, b_bytes))
        cursor += len(b_bytes)
        infos.append((rows, cols, qo, so, bo, len(q_bytes)))

    buf = bytearray(cursor)
    buf[0:4] = b"IHBN"
    struct.pack_into("<H", buf, 4, ihbn_mod.IHBN_VERSION)
    buf[6] = ihbn_mod.MODEL_KIND_PASS
    buf[7] = ihbn_mod.IHBN_QUANT
    struct.pack_into("<I", buf, 8, ihbn_mod.OBS_SCHEMA)
    struct.pack_into("<I", buf, 12, int(rules_id))
    struct.pack_into("<I", buf, 16, int(ARCH_ID_PASS_V4))
    struct.pack_into("<I", buf, 20, n)
    struct.pack_into("<I", buf, 24, cursor)
    for i, d in enumerate(descriptors):
        rows, cols, qo, so, bo, qlen = infos[i]
        o = ihbn_mod.HEADER_LEN + i * ihbn_mod.DESCRIPTOR_LEN
        struct.pack_into("<H", buf, o, i)
        buf[o + 2] = int(d["op"])
        buf[o + 3] = 0
        struct.pack_into("<I", buf, o + 4, rows)
        struct.pack_into("<I", buf, o + 8, cols)
        struct.pack_into("<I", buf, o + 12, qo)
        struct.pack_into("<I", buf, o + 16, so)
        struct.pack_into("<I", buf, o + 20, bo)
        struct.pack_into("<I", buf, o + 24, qlen)
        struct.pack_into("<I", buf, o + 28, 0)
    for off, blob in payloads:
        buf[off : off + len(blob)] = blob
    crc = binascii.crc32(bytes(buf[ihbn_mod.HEADER_LEN :])) & 0xFFFFFFFF
    struct.pack_into("<I", buf, 28, crc)
    return bytes(buf)


def pass_int8_reference_forward(
    descs: list[dict[str, Any]],
    hand_13: list[int],
    pass_sparse_indices: list[int],
    pass_dir: int,
    kept_profile_24: np.ndarray,
) -> np.ndarray:
    """Exact Python INT8 integer-reference forward pass for 5-desc or 8-desc PassNetV4Student."""
    h = ihbn_mod.embedding_bag_crelu(descs[0], pass_sparse_indices)
    z = ihbn_mod.crelu(ihbn_mod.affine(descs[1], h))
    a = ihbn_mod.affine(descs[2], z)
    g = ihbn_mod.affine(descs[3], z)
    p_full = ihbn_mod.affine(descs[4], z)

    dir_safe = min(max(int(pass_dir), 0), 2)
    pair_scores = {}
    for i in range(13):
        ci = hand_13[i]
        for j in range(i + 1, 13):
            cj = hand_13[j]
            row = dir_safe * 1326 + (cj * (cj - 1) // 2 + ci)
            pair_scores[(i, j)] = float(p_full[row])

    # Exact interaction features (16 dims)
    suits = [c // 13 for c in hand_13]
    count_h = [0, 0, 0, 0]
    for s in suits:
        count_h[s] += 1
    h_has_qs = 36 in hand_13
    h_sp_below = sum(1 for c in hand_13 if 26 <= c < 36)

    has_triple = len(descs) == 8
    g_ctx = ihbn_mod.affine(descs[5], z) if has_triple else None

    scores = np.zeros(286, dtype=np.float32)
    t_idx = 0
    for i in range(13):
        for j in range(i + 1, 13):
            for k in range(j + 1, 13):
                c0, c1, c2 = hand_13[i], hand_13[j], hand_13[k]
                s0, s1, s2 = suits[i], suits[j], suits[k]
                count_t = [0, 0, 0, 0]
                count_t[s0] += 1
                count_t[s1] += 1
                count_t[s2] += 1
                inter = np.zeros(16, dtype=np.float32)
                for s in range(4):
                    hc = count_h[s]
                    kc = hc - count_t[s]
                    if hc > 0 and kc == 0:
                        inter[s] = 1.0
                    if hc >= 2 and kc == 1:
                        inter[4 + s] = 1.0
                t_qs = c0 == 36 or c1 == 36 or c2 == 36
                t_ks = c0 == 37 or c1 == 37 or c2 == 37
                t_as = c0 == 38 or c1 == 38 or c2 == 38
                p_sp_below = sum(1 for c in (c0, c1, c2) if 26 <= c < 36)
                if h_has_qs and not t_qs:
                    k_sp_below = h_sp_below - p_sp_below
                    if k_sp_below == 0:
                        inter[8] = 1.0
                    elif k_sp_below == 1:
                        inter[9] = 1.0
                if t_qs and (t_ks or t_as):
                    inter[10] = 1.0
                if t_qs and p_sp_below > 0:
                    inter[11] = 1.0
                if t_ks and t_as:
                    inter[12] = 1.0
                if count_t[3] >= 2:
                    inter[13] = 1.0
                if sum(1 for c in (c0, c1, c2) if c >= 49) >= 2:
                    inter[14] = 1.0
                if s0 == s1 == s2:
                    inter[15] = 1.0

                sc = (
                    float(a[c0])
                    + float(a[c1])
                    + float(a[c2])
                    + pair_scores[(i, j)]
                    + pair_scores[(i, k)]
                    + pair_scores[(j, k)]
                    + float(np.dot(g, inter))
                )
                if has_triple:
                    g_kp = ihbn_mod.affine(descs[6], kept_profile_24[t_idx])
                    h_tri = ihbn_mod.crelu(g_ctx + g_kp)
                    res = ihbn_mod.affine(descs[7], h_tri)[0]
                    sc += float(res)
                scores[t_idx] = np.float32(sc)
                t_idx += 1
    return scores


def swap_cd_card(c: int) -> int:
    if c < 13:
        return c + 13
    if c < 26:
        return c - 13
    return c


def swap_cd_canonical_obs(cards: list[list[int]], globals54: list[int]) -> tuple[list[list[int]], list[int]]:
    new_cards = [[0] * 7 for _ in range(52)]
    for c in range(52):
        new_cards[swap_cd_card(c)] = list(cards[c])
    new_g = list(globals54)
    # Swap voids_rel suit 0 <-> suit 1 for each relative seat (globals[10..26])
    for r in range(4):
        base = 10 + r * 4
        new_g[base], new_g[base + 1] = new_g[base + 1], new_g[base]
    # Swap my_suit_cnt suit 0 <-> suit 1 (globals[38..42])
    new_g[38], new_g[39] = new_g[39], new_g[38]
    return new_cards, new_g


def extract_canonical_obs_from_state(
    state,
    idx: int,
    legal_mask_row: torch.Tensor,
    g_row: torch.Tensor,
    dom_mask_row: torch.Tensor,
    out_known: bool = True,
    in_known: bool = True,
) -> tuple[list[list[int]], list[int]]:
    """Build exact `CanonicalObs` (`cards[52][7]`, `globals[54]`) matching `src/ml/obs.rs`."""
    my = int(state.current_actor[idx].item())
    my_hand = state.hands[idx, my].tolist()
    my_out = state.out_cards[idx, my].tolist() if out_known else [False] * 52
    my_in = state.in_cards[idx, my].tolist() if in_known else [False] * 52
    played_bool = state.played_bool[idx].tolist()
    played_ord = state.played_ord[idx].tolist()
    played_actor = state.played_actor[idx].tolist()
    legal = legal_mask_row.tolist()
    dom = dom_mask_row.tolist()  # [52, 3] bool

    cards = []
    for c in range(52):
        ord_v = int(played_ord[c]) if played_bool[c] else 0
        actor_v = (((int(played_actor[c]) - my) & 3) + 1) if ord_v > 0 else 0
        dmask = (1 if dom[c][0] else 0) | (2 if dom[c][1] else 0) | (4 if dom[c][2] else 0)
        cards.append(
            [
                1 if my_hand[c] else 0,
                1 if my_out[c] else 0,
                1 if my_in[c] else 0,
                ord_v,
                actor_v,
                1 if legal[c] else 0,
                dmask,
            ]
        )
    globals54 = [int(x) for x in g_row.tolist()]
    return cards, globals54


def collect_play_states(dev: torch.device, gen: torch.Generator) -> list[dict[str, Any]]:
    """Simulate 16 diverse, realistic Hearts play states across rules, phases, scores, and C<->D pairs."""
    # Capture 14 distinct real game states across two batches (rules_id=3 WTA & rules_id=2 Pairwise),
    # then append 2 exact C<->D swapped twins (states 14 = swap(states 2), 15 = swap(states 9)) -> 16 total.
    configs = [
        # (rules_id, target_score, batch_size, capture_specs: list[(batch_row, ply, tag)])
        (
            3,
            75,
            8,
            [
                (0, 0, "wta_trick0_lead_2c"),
                (1, 3, "wta_trick0_follow3"),
                (2, 9, "wta_early_mid_follow1"),
                (3, 18, "wta_mid_follow2"),
                (4, 24, "wta_mid_lead"),
                (5, 31, "wta_late_follow3"),
                (6, 37, "wta_endgame_follow1"),
                (7, 42, "wta_endgame_follow2"),
            ],
        ),
        (
            2,
            75,
            6,
            [
                (0, 2, "pw_trick0_follow2"),
                (1, 13, "pw_early_follow1"),
                (2, 20, "pw_mid_lead"),
                (3, 27, "pw_mid_follow3"),
                (4, 34, "pw_late_follow2"),
                (5, 44, "pw_endgame_lead"),
            ],
        ),
    ]

    captured: list[dict[str, Any]] = []
    for batch_idx, (rules_id, target_score, B, specs) in enumerate(configs):
        pre, pdir, mscores = deal_hands_gpu(B, dev, rules_id=rules_id, target_score=target_score, generator=gen)
        # Inject rich score regimes (negative post-moon, near-75 cliff, blowout, tight tie)
        score_overrides = [
            [-26, 42, 55, 63],
            [68, 69, 71, 74],
            [0, 14, 28, 41],
            [52, 12, 66, 39],
            [-10, 60, 72, 48],
            [33, 33, 35, 34],
            [18, 59, 64, 70],
            [45, 51, 22, 67],
        ]
        for r in range(B):
            mscores[r] = torch.tensor(score_overrides[r], dtype=mscores.dtype, device=dev)
        passes = heuristic_pass_gpu(pre, pdir)
        state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)

        spec_by_ply: dict[int, list[tuple[int, str]]] = {}
        for row, ply, tag in specs:
            spec_by_ply.setdefault(ply, []).append((row, tag))

        for ply in range(46):
            legal = legal_mask_gpu(state)
            if ply in spec_by_ply:
                d208, s106, tac24, g54 = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
                # Realistic base_u for even states, None for odd states
                t_in_none, tr_sp = extract_v4_teacher_inputs_from_state(
                    state, legal_mask=legal, tactical_24=tac24, out_known=True, in_known=True, base_u=None
                )
                for row, tag in spec_by_ply[ply]:
                    # Construct canonical sparse indices for exact Python INT8 student reference
                    s_row = [int(x) for x in s106[row].tolist() if int(x) < PLAY_BAG_ROWS]
                    d_row = d208[row].tolist()
                    can_idx = [i for i, v in enumerate(d_row) if v > 0.5] + s_row
                    tr_row = [int(x) for x in tr_sp[row].tolist() if int(x) < TRICK_REL_BAG_ROWS]
                    cards, globals54 = extract_canonical_obs_from_state(
                        state, row, legal[row], g54[row], t_in_none.domain_mask[row]
                    )
                    captured.append(
                        {
                            "tag": tag,
                            "rules_id": rules_id,
                            "target_score": target_score,
                            "cards": cards,
                            "globals": globals54,
                            "d208": d208[row : row + 1].clone(),
                            "s106": s106[row : row + 1].clone(),
                            "tac24": tac24[row : row + 1].clone(),
                            "tr_sp": tr_sp[row : row + 1].clone(),
                            "can_idx": can_idx,
                            "tr_idx": tr_row,
                            "teacher_in": type(t_in_none)(
                                card_bin=t_in_none.card_bin[row : row + 1].clone(),
                                domain_mask=t_in_none.domain_mask[row : row + 1].clone(),
                                card_played_actor=t_in_none.card_played_actor[row : row + 1].clone(),
                                card_played_trick=t_in_none.card_played_trick[row : row + 1].clone(),
                                card_played_pos=t_in_none.card_played_pos[row : row + 1].clone(),
                                hist_card=t_in_none.hist_card[row : row + 1].clone(),
                                hist_actor=t_in_none.hist_actor[row : row + 1].clone(),
                                hist_trick=t_in_none.hist_trick[row : row + 1].clone(),
                                hist_pos=t_in_none.hist_pos[row : row + 1].clone(),
                                hist_flags=t_in_none.hist_flags[row : row + 1].clone(),
                                hist_valid=t_in_none.hist_valid[row : row + 1].clone(),
                                global_feats=t_in_none.global_feats[row : row + 1].clone(),
                                score_ctx=t_in_none.score_ctx[row : row + 1].clone(),
                                legal_mask=t_in_none.legal_mask[row : row + 1].clone(),
                                tactical_24=t_in_none.tactical_24[row : row + 1].clone(),
                                base_u=None,
                            ),
                        }
                    )
            actions = heuristic_play_gpu(state, legal)
            step_gpu(state, actions)

    # Also add 2 explicit C<->D swapped states by re-encoding directly from swapped states!
    # We swap suits 0 <-> 1 inside a fresh 2-game batch at ply 15 (WTA) and ply 29 (PW)
    for rules_id, target_ply, tag_base in [(3, 15, "cd_pair_wta_ply15"), (2, 29, "cd_pair_pw_ply29")]:
        pre, pdir, mscores = deal_hands_gpu(1, dev, rules_id=rules_id, target_score=75, generator=gen)
        # Build swapped twin in slot 1 (swap cards 0..12 <-> 13..25)
        perm = torch.tensor([swap_cd_card(c) for c in range(52)], dtype=torch.long, device=dev)
        pre2 = torch.cat([pre, pre[:, :, perm]], dim=0)
        pdir2 = torch.cat([pdir, pdir], dim=0)
        ms2 = torch.cat([mscores, mscores], dim=0)
        passes2 = heuristic_pass_gpu(pre2, pdir2)
        # Force exact C<->D swapped passes so state remains an exact C<->D twin!
        passes2[1] = perm[passes2[0]]
        st = apply_passes_gpu(pre2, pdir2, passes2, ms2, rules_id=rules_id, target_score=75)
        for ply in range(target_ply):
            leg = legal_mask_gpu(st)
            act = heuristic_play_gpu(st, leg)
            # Keep twin action exact C<->D swap if legal
            act_swap = perm[act[0]]
            if leg[1, act_swap]:
                act[1] = act_swap
            step_gpu(st, act)
        leg = legal_mask_gpu(st)
        d208, s106, tac24, g54 = encode_play_obs_gpu(st, seat=None, legal_mask=leg, out_known=True, in_known=True)
        t_in, tr_sp = extract_v4_teacher_inputs_from_state(
            st, legal_mask=leg, tactical_24=tac24, out_known=True, in_known=True, base_u=None
        )
        # Take slot 1 (the swapped twin) so total play states = 16!
        row = 1
        s_row = [int(x) for x in s106[row].tolist() if int(x) < PLAY_BAG_ROWS]
        can_idx = [i for i, v in enumerate(d208[row].tolist()) if v > 0.5] + s_row
        tr_row = [int(x) for x in tr_sp[row].tolist() if int(x) < TRICK_REL_BAG_ROWS]
        cards, globals54 = extract_canonical_obs_from_state(st, row, leg[row], g54[row], t_in.domain_mask[row])
        captured.append(
            {
                "tag": tag_base,
                "rules_id": rules_id,
                "target_score": 75,
                "cards": cards,
                "globals": globals54,
                "d208": d208[row : row + 1].clone(),
                "s106": s106[row : row + 1].clone(),
                "tac24": tac24[row : row + 1].clone(),
                "tr_sp": tr_sp[row : row + 1].clone(),
                "can_idx": can_idx,
                "tr_idx": tr_row,
                "teacher_in": type(t_in)(
                    card_bin=t_in.card_bin[row : row + 1].clone(),
                    domain_mask=t_in.domain_mask[row : row + 1].clone(),
                    card_played_actor=t_in.card_played_actor[row : row + 1].clone(),
                    card_played_trick=t_in.card_played_trick[row : row + 1].clone(),
                    card_played_pos=t_in.card_played_pos[row : row + 1].clone(),
                    hist_card=t_in.hist_card[row : row + 1].clone(),
                    hist_actor=t_in.hist_actor[row : row + 1].clone(),
                    hist_trick=t_in.hist_trick[row : row + 1].clone(),
                    hist_pos=t_in.hist_pos[row : row + 1].clone(),
                    hist_flags=t_in.hist_flags[row : row + 1].clone(),
                    hist_valid=t_in.hist_valid[row : row + 1].clone(),
                    global_feats=t_in.global_feats[row : row + 1].clone(),
                    score_ctx=t_in.score_ctx[row : row + 1].clone(),
                    legal_mask=t_in.legal_mask[row : row + 1].clone(),
                    tactical_24=t_in.tactical_24[row : row + 1].clone(),
                    base_u=None,
                ),
            }
        )

    assert len(captured) == 16, f"Expected 16 play states, got {len(captured)}"
    return captured


def collect_pass_cases(dev: torch.device, gen: torch.Generator) -> list[dict[str, Any]]:
    """Build 8 diverse 13-card pass hands across Left/Right/Across, WTA/Pairwise, and a C<->D twin."""
    pre, _, mscores = deal_hands_gpu(7, dev, rules_id=3, target_score=75, generator=gen)
    # Build slot 7 as exact C<->D swap of slot 6
    perm = torch.tensor([swap_cd_card(c) for c in range(52)], dtype=torch.long, device=dev)
    pre8 = torch.cat([pre, pre[6:7, :, perm]], dim=0)
    score_rows = [
        [0, 0, 0, 0],
        [-26, 40, 52, 60],
        [68, 69, 71, 74],
        [15, 32, 48, 61],
        [55, 22, 11, 70],
        [30, 30, 30, 30],
        [12, 44, 28, 63],
        [12, 44, 28, 63],
    ]
    ms8 = torch.tensor(score_rows, dtype=mscores.dtype, device=dev)
    dirs = [0, 1, 2, 0, 1, 2, 0, 0]  # Left, Right, Across, ... (6 & 7 share dir=0)
    rules_ids = [3, 3, 3, 2, 2, 2, 3, 3]
    tags = [
        "pass_left_wta_even",
        "pass_right_wta_neg_moon",
        "pass_across_wta_cliff",
        "pass_left_pw_mid",
        "pass_right_pw_trail",
        "pass_across_pw_tied",
        "pass_left_wta_cd_orig",
        "pass_left_wta_cd_swap",
    ]

    cases = []
    for idx in range(8):
        rid = rules_ids[idx]
        pdir_t = torch.tensor([dirs[idx]], dtype=torch.long, device=dev)
        hand52, gsp54, hand13 = encode_pass_obs_gpu(
            pre8[idx : idx + 1], seat_idx=0, pass_dir=pdir_t, match_scores=ms8[idx : idx + 1], target_score=75, rules_id=rid
        )
        kp24 = compute_kept_profile_24(hand13)[0].cpu().numpy()  # [286, 24]
        hand_list = [int(c) for c in hand13[0].tolist()]
        # Build exact CanonicalObs for pass hand (globals[50] = rid, Rust remaps 3->0 internally)
        cards = [[0] * 7 for _ in range(52)]
        for c in hand_list:
            cards[c][0] = 1
        # Decode raw globals from gsp54 minus pass_global_offsets, restoring globals[50] = rid
        tb = _EnvTables.get(dev)
        g_raw = (gsp54[0] - tb.pass_global_offsets).tolist()
        g_raw[50] = rid
        pass_sparse = hand_list + [int(x) for x in gsp54[0].tolist()]
        cases.append(
            {
                "tag": tags[idx],
                "rules_id": rid,
                "pass_dir": dirs[idx],
                "hand_13": hand_list,
                "cards": cards,
                "globals": [int(x) for x in g_raw],
                "hand52": hand52,
                "gsp54": gsp54,
                "hand13": hand13,
                "pass_sparse": pass_sparse,
                "kept_profile_24": kp24,
            }
        )
    return cases


def collect_trained_pass_cases_16(dev: torch.device, gen: torch.Generator) -> list[dict[str, Any]]:
    """Build 16 diverse 13-card pass hands across Left/Right/Across, WTA/Pairwise, cliffs, and C<->D twins."""
    pre, _, mscores = deal_hands_gpu(14, dev, rules_id=3, target_score=75, generator=gen)
    perm = torch.tensor([swap_cd_card(c) for c in range(52)], dtype=torch.long, device=dev)
    # Append 2 exact C<->D swapped twins (slot 14 = swap(slot 12), slot 15 = swap(slot 13))
    pre16 = torch.cat([pre, pre[12:14, :, perm]], dim=0)
    score_rows = [
        [0, 0, 0, 0],
        [-26, 40, 52, 60],
        [68, 69, 71, 74],
        [15, 32, 48, 61],
        [55, 22, 11, 70],
        [30, 30, 30, 30],
        [72, 18, 45, 63],
        [-10, 62, 64, 71],
        [44, 51, 39, 27],
        [70, 70, 68, 66],
        [5, 65, 58, 49],
        [24, 19, 61, 73],
        [12, 44, 28, 63],
        [58, 37, 46, 21],
        [12, 44, 28, 63],
        [58, 37, 46, 21],
    ]
    ms16 = torch.tensor(score_rows, dtype=mscores.dtype, device=dev)
    dirs = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1]
    rules_ids = [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 3, 2, 3, 2]
    tags = [
        "deal00_left_wta_open",
        "deal01_right_wta_neg_moon",
        "deal02_across_wta_cliff74",
        "deal03_left_wta_mid",
        "deal04_right_wta_trail",
        "deal05_across_wta_tied",
        "deal06_left_wta_danger72",
        "deal07_right_wta_postmoon",
        "deal08_across_pw_mid",
        "deal09_left_pw_cliff70",
        "deal10_right_pw_lead",
        "deal11_across_pw_close",
        "deal12_left_wta_cd_orig",
        "deal13_right_pw_cd_orig",
        "deal14_left_wta_cd_swap",
        "deal15_right_pw_cd_swap",
    ]

    cases = []
    tb = _EnvTables.get(dev)
    for idx in range(16):
        rid = rules_ids[idx]
        pdir_t = torch.tensor([dirs[idx]], dtype=torch.long, device=dev)
        hand52, gsp54, hand13 = encode_pass_obs_gpu(
            pre16[idx : idx + 1],
            seat_idx=0,
            pass_dir=pdir_t,
            match_scores=ms16[idx : idx + 1],
            target_score=75,
            rules_id=rid,
        )
        kp24 = compute_kept_profile_24(hand13)[0].cpu().numpy()
        hand_list = [int(c) for c in hand13[0].tolist()]
        cards = [[0] * 7 for _ in range(52)]
        for c in hand_list:
            cards[c][0] = 1
        g_raw = (gsp54[0] - tb.pass_global_offsets).tolist()
        g_raw[50] = rid
        pass_sparse = hand_list + [int(x) for x in gsp54[0].tolist()]
        cases.append(
            {
                "tag": tags[idx],
                "rules_id": rid,
                "target_score": 75,
                "match_scores": score_rows[idx],
                "pass_dir": dirs[idx],
                "hand_13": hand_list,
                "cards": cards,
                "globals": [int(x) for x in g_raw],
                "hand52": hand52,
                "gsp54": gsp54,
                "hand13": hand13,
                "pass_sparse": pass_sparse,
                "kept_profile_24": kp24,
            }
        )
    return cases


def generate_trained_pass_parity(
    path_8desc: Path,
    path_compat: Path,
    out_json: Path,
    seed: int,
) -> None:
    """Verify real H100-trained pass `.ihbn` files through `frozen_pass_v4_ihbn` + INT8 reference."""
    from pass_v4_transformer import frozen_pass_v4_ihbn, read_ihbn_pass_v4

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)

    raw_8 = path_8desc.read_bytes()
    raw_c = path_compat.read_bytes()
    parsed_8 = read_ihbn_pass_v4(raw_8)
    parsed_c = read_ihbn_pass_v4(raw_c)
    net_8 = frozen_pass_v4_ihbn(raw_8, dev)
    net_c = frozen_pass_v4_ihbn(raw_c, dev)

    cases = collect_trained_pass_cases_16(dev, gen)
    out_cases = []
    max_py_self_8 = 0.0
    max_py_self_c = 0.0
    with torch.no_grad():
        for pc in cases:
            kp_t = torch.from_numpy(pc["kept_profile_24"]).unsqueeze(0)
            pdir_t = torch.tensor([pc["pass_dir"]], dtype=torch.long, device=dev)
            sc8_frozen = net_8(pc["hand52"], pc["gsp54"], pc["hand13"], pdir_t, kept_profile_24=kp_t)[0].cpu().numpy()
            scc_frozen = net_c(pc["hand52"], pc["gsp54"], pc["hand13"], pdir_t)[0].cpu().numpy()
            sc8_int8 = pass_int8_reference_forward(
                parsed_8["descriptors"], pc["hand_13"], pc["pass_sparse"], pc["pass_dir"], pc["kept_profile_24"]
            )
            scc_int8 = pass_int8_reference_forward(
                parsed_c["descriptors"], pc["hand_13"], pc["pass_sparse"], pc["pass_dir"], pc["kept_profile_24"]
            )
            max_py_self_8 = max(max_py_self_8, float(np.max(np.abs(sc8_frozen - sc8_int8))))
            max_py_self_c = max(max_py_self_c, float(np.max(np.abs(scc_frozen - scc_int8))))
            out_cases.append(
                {
                    "tag": pc["tag"],
                    "rules_id": pc["rules_id"],
                    "target_score": pc["target_score"],
                    "match_scores": pc["match_scores"],
                    "pass_dir": pc["pass_dir"],
                    "hand_13": pc["hand_13"],
                    "cards": pc["cards"],
                    "globals": pc["globals"],
                    "v4_8desc_frozen": sc8_frozen.tolist(),
                    "v4_8desc_int8": sc8_int8.tolist(),
                    "compat_frozen": scc_frozen.tolist(),
                    "compat_int8": scc_int8.tolist(),
                }
            )

    payload = {
        "seed": seed,
        "v4_8desc_meta": {
            "filename": path_8desc.name,
            "bytes": len(raw_8),
            "crc32": f"0x{struct.unpack_from('<I', raw_8, 28)[0]:08x}",
            "arch_id": int(parsed_8["arch_id"]),
            "rules_id": int(parsed_8["rules_id"]),
            "num_descriptors": len(parsed_8["descriptors"]),
            "bag_d": int(parsed_8["descriptors"][0]["cols"]),
            "ctx_d": int(parsed_8["descriptors"][1]["rows"]),
            "triple_res_dim": int(parsed_8["descriptors"][5]["rows"]),
            "py_frozen_vs_int8_max_abs": max_py_self_8,
        },
        "compat_meta": {
            "filename": path_compat.name,
            "bytes": len(raw_c),
            "crc32": f"0x{struct.unpack_from('<I', raw_c, 28)[0]:08x}",
            "arch_id": int(parsed_c["arch_id"]),
            "rules_id": int(parsed_c["rules_id"]),
            "num_descriptors": len(parsed_c["descriptors"]),
            "bag_d": int(parsed_c["descriptors"][0]["cols"]),
            "ctx_d": int(parsed_c["descriptors"][1]["rows"]),
            "py_frozen_vs_int8_max_abs": max_py_self_c,
        },
        "cases": out_cases,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))
    print(f"Generated real trained pass parity bundle -> {out_json} ({out_json.stat().st_size:,} bytes, 16 deals)")
    print(
        f"  8-desc ({path_8desc.name}): {len(raw_8):,} B, crc={payload['v4_8desc_meta']['crc32']}, "
        f"widths=({payload['v4_8desc_meta']['bag_d']},{payload['v4_8desc_meta']['ctx_d']},{payload['v4_8desc_meta']['triple_res_dim']}), "
        f"py frozen vs int8 max_abs={max_py_self_8:.2e}"
    )
    print(
        f"  compat ({path_compat.name}): {len(raw_c):,} B, crc={payload['compat_meta']['crc32']}, "
        f"widths=({payload['compat_meta']['bag_d']},{payload['compat_meta']['ctx_d']}), "
        f"py frozen vs int8 max_abs={max_py_self_c:.2e}"
    )


def generate_real_v12_suite(
    play_v4_path: Path,
    teacher_v4_path: Path,
    teacher_pt_path: Path,
    pass_r2_path: Path,
    out_json: Path,
    seed: int,
) -> None:
    """Generate real Run-1 Python reference outputs for play_v4.ihbn, teacher_v4.ihbn (+ best_v12.pt), and pass_v12_v4_8desc_r2.ihbn."""
    from export_v4_ihbn import load_v4_teacher_checkpoint
    from pass_v4_transformer import frozen_pass_v4_ihbn, read_ihbn_pass_v4

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)

    raw_play = play_v4_path.read_bytes()
    raw_teacher = teacher_v4_path.read_bytes()
    raw_pass = pass_r2_path.read_bytes()

    parsed_play = read_ihbn_v4(raw_play)
    parsed_teacher = read_ihbn_v4(raw_teacher)
    parsed_pass = read_ihbn_pass_v4(raw_pass)
    net_pass = frozen_pass_v4_ihbn(raw_pass, dev)

    teacher, teacher_meta = load_v4_teacher_checkpoint(teacher_pt_path, dev)
    teacher.eval()

    play_states = collect_play_states(dev, gen)
    play_cases_json = []
    with torch.no_grad():
        for st in play_states:
            st_int8 = v4_student_int8_forward(
                parsed_play,
                st["can_idx"],
                st["tr_idx"],
                st["teacher_in"].score_ctx[0].cpu().numpy(),
                st["tac24"][0].cpu().numpy(),
            )
            tr_out = teacher(st["teacher_in"], policy_only=False)
            played_cnt = sum(1 for row in st["cards"] if row[3] > 0)
            play_cases_json.append(
                {
                    "tag": st["tag"],
                    "rules_id": st["rules_id"],
                    "target_score": st["target_score"],
                    "played_count": played_cnt,
                    "cards": st["cards"],
                    "globals": st["globals"],
                    "play_v4_int8": {
                        "policy_logits": st_int8["policy_logits"].tolist(),
                        "value_logits": st_int8["value_logits"].tolist(),
                        "utility_residual": st_int8["utility_residual"].tolist(),
                        "utility_pred": compose_utility_residual(
                            torch.from_numpy(st_int8["utility_residual"]).unsqueeze(0), None, mode="simplex"
                        )[0].cpu().numpy().tolist(),
                        "belief_logits": st_int8["belief_logits"].reshape(-1).tolist(),
                    },
                    "teacher_fp32": {
                        "policy_logits": tr_out.policy_logits[0].cpu().numpy().tolist(),
                        "value_logits": tr_out.value_logits[0].cpu().numpy().tolist(),
                        "utility_residual": tr_out.utility_residual[0].cpu().numpy().tolist(),
                        "utility_pred": tr_out.utility_pred[0].cpu().numpy().tolist(),
                        "belief_logits": tr_out.belief_logits[0].reshape(-1).cpu().numpy().tolist(),
                    },
                }
            )

    pass_cases = collect_trained_pass_cases_16(dev, gen)
    pass_cases_json = []
    max_py_pass_self = 0.0
    with torch.no_grad():
        for pc in pass_cases:
            kp_t = torch.from_numpy(pc["kept_profile_24"]).unsqueeze(0)
            pdir_t = torch.tensor([pc["pass_dir"]], dtype=torch.long, device=dev)
            sc_frozen = net_pass(pc["hand52"], pc["gsp54"], pc["hand13"], pdir_t, kept_profile_24=kp_t)[0].cpu().numpy()
            sc_int8 = pass_int8_reference_forward(
                parsed_pass["descriptors"], pc["hand_13"], pc["pass_sparse"], pc["pass_dir"], pc["kept_profile_24"]
            )
            max_py_pass_self = max(max_py_pass_self, float(np.max(np.abs(sc_frozen - sc_int8))))
            pass_cases_json.append(
                {
                    "tag": pc["tag"],
                    "rules_id": pc["rules_id"],
                    "target_score": pc["target_score"],
                    "match_scores": pc["match_scores"],
                    "pass_dir": pc["pass_dir"],
                    "hand_13": pc["hand_13"],
                    "cards": pc["cards"],
                    "globals": pc["globals"],
                    "v4_8desc_frozen": sc_frozen.tolist(),
                    "v4_8desc_int8": sc_int8.tolist(),
                }
            )

    t_words = [int(w) for w in parsed_teacher["descriptors"][0]["words"].tolist()]
    payload = {
        "seed": seed,
        "play_v4_meta": {
            "filename": play_v4_path.name,
            "bytes": len(raw_play),
            "crc32": f"0x{struct.unpack_from('<I', raw_play, 28)[0]:08x}",
            "arch_id": int(parsed_play["arch_id"]),
            "rules_id": int(parsed_play["rules_id"]),
            "num_descriptors": len(parsed_play["descriptors"]),
        },
        "teacher_v4_meta": {
            "filename": teacher_v4_path.name,
            "bytes": len(raw_teacher),
            "crc32": f"0x{struct.unpack_from('<I', raw_teacher, 28)[0]:08x}",
            "arch_id": int(parsed_teacher["arch_id"]),
            "rules_id": int(parsed_teacher["rules_id"]),
            "num_descriptors": len(parsed_teacher["descriptors"]),
            "d_model": t_words[1],
            "n_heads": t_words[2],
            "d_ff": t_words[3],
            "n_hist_layers": t_words[4],
            "n_card_layers": t_words[5],
            "n_reg_tokens": t_words[12] if len(t_words) > 12 else 0,
            "ckpt_step": int(teacher_meta.get("step", 0)) if isinstance(teacher_meta, dict) else 0,
        },
        "pass_r2_meta": {
            "filename": pass_r2_path.name,
            "bytes": len(raw_pass),
            "crc32": f"0x{struct.unpack_from('<I', raw_pass, 28)[0]:08x}",
            "arch_id": int(parsed_pass["arch_id"]),
            "rules_id": int(parsed_pass["rules_id"]),
            "num_descriptors": len(parsed_pass["descriptors"]),
            "bag_d": int(parsed_pass["descriptors"][0]["cols"]),
            "ctx_d": int(parsed_pass["descriptors"][1]["rows"]),
            "triple_res_dim": int(parsed_pass["descriptors"][5]["rows"]),
            "py_frozen_vs_int8_max_abs": max_py_pass_self,
        },
        "play_cases": play_cases_json,
        "pass_cases": pass_cases_json,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))
    print(f"Generated real Run-1 V12 parity bundle -> {out_json} ({out_json.stat().st_size:,} B)")
    print(f"  play_v4   : {play_v4_path.name} ({len(raw_play):,} B, crc={payload['play_v4_meta']['crc32']}, descs={payload['play_v4_meta']['num_descriptors']})")
    print(f"  teacher_v4: {teacher_v4_path.name} ({len(raw_teacher):,} B, crc={payload['teacher_v4_meta']['crc32']}, descs={payload['teacher_v4_meta']['num_descriptors']}, D={t_words[1]}, H={t_words[2]}, F={t_words[3]}, Lh={t_words[4]}, Lc={t_words[5]}, reg={payload['teacher_v4_meta']['n_reg_tokens']})")
    print(f"  pass_r2   : {pass_r2_path.name} ({len(raw_pass):,} B, crc={payload['pass_r2_meta']['crc32']}, descs={payload['pass_r2_meta']['num_descriptors']}, py_self={max_py_pass_self:.2e})")


def generate_v4c_flagship_suite(
    flagship_dir: Path,
    out_json: Path,
    seed: int,
) -> None:
    """Generate Python reference outputs for v12_full_v4c_d384/{teacher_v4,belief,play}.ihbn + ply 0/26/48 states."""
    from eval_playok_wild_v4 import load_v4_transformer_from_ihbn
    from gpu_models import frozen_ihbn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)

    teacher_path = flagship_dir / "teacher_v4.ihbn"
    belief_path = flagship_dir / "belief.ihbn"
    play_path = flagship_dir / "play.ihbn"

    raw_teacher = teacher_path.read_bytes()
    raw_belief = belief_path.read_bytes()
    raw_play = play_path.read_bytes()

    parsed_teacher = read_ihbn_v4(raw_teacher)
    parsed_belief = ihbn_mod.read_ihbn(raw_belief)
    parsed_play = ihbn_mod.read_ihbn(raw_play)

    teacher_net, _ = load_v4_transformer_from_ihbn(raw_teacher, dev)
    teacher_net.eval()
    belief_net = frozen_ihbn(raw_belief, dev).eval()
    play_net = frozen_ihbn(raw_play, dev).eval()

    # 16 diverse states + 3 exact ply states (0, 26, 48) for single-core latency benchmarking
    play_states = collect_play_states(dev, gen)

    pre, pdir, mscores = deal_hands_gpu(1, dev, rules_id=3, target_score=75, generator=gen)
    mscores[0] = torch.tensor([18, 42, 55, 61], dtype=mscores.dtype, device=dev)
    passes = heuristic_pass_gpu(pre, pdir)
    st_bench = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=3, target_score=75)
    for ply in range(49):
        leg = legal_mask_gpu(st_bench)
        if ply in (0, 26, 48):
            d208, s106, tac24, g54 = encode_play_obs_gpu(
                st_bench, seat=None, legal_mask=leg, out_known=True, in_known=True
            )
            t_in, tr_sp = extract_v4_teacher_inputs_from_state(
                st_bench, legal_mask=leg, tactical_24=tac24, out_known=True, in_known=True, base_u=None
            )
            cards, globals54 = extract_canonical_obs_from_state(
                st_bench, 0, leg[0], g54[0], t_in.domain_mask[0]
            )
            play_states.append(
                {
                    "tag": f"bench_ply_{ply}",
                    "rules_id": 3,
                    "target_score": 75,
                    "cards": cards,
                    "globals": globals54,
                    "d208": d208.clone(),
                    "s106": s106.clone(),
                    "tac24": tac24.clone(),
                    "tr_sp": tr_sp.clone(),
                    "teacher_in": t_in,
                }
            )
        if ply < 48:
            act = heuristic_play_gpu(st_bench, leg)
            step_gpu(st_bench, act)

    cases_json = []
    with torch.no_grad():
        for st in play_states:
            tr_out = teacher_net(st["teacher_in"], policy_only=False)
            bel_out = belief_net(st["d208"], st["s106"])
            pol_v3, val_v3 = play_net(st["d208"], st["s106"], st["tac24"])
            played_cnt = sum(1 for row in st["cards"] if row[3] > 0)
            cases_json.append(
                {
                    "tag": st["tag"],
                    "rules_id": st["rules_id"],
                    "target_score": st["target_score"],
                    "played_count": played_cnt,
                    "cards": st["cards"],
                    "globals": st["globals"],
                    "teacher_fp32": {
                        "policy_logits": tr_out.policy_logits[0].cpu().numpy().tolist(),
                        "value_logits": tr_out.value_logits[0].cpu().numpy().tolist(),
                        "utility_residual": tr_out.utility_residual[0].cpu().numpy().tolist(),
                        "utility_pred": tr_out.utility_pred[0].cpu().numpy().tolist(),
                        "belief_logits": tr_out.belief_logits[0].reshape(-1).cpu().numpy().tolist(),
                    },
                    "belief_v3_frozen": bel_out[0].reshape(-1).cpu().numpy().tolist(),
                    "play_v3_policy_frozen": pol_v3[0].cpu().numpy().tolist(),
                    "play_v3_value_frozen": val_v3[0].cpu().numpy().tolist(),
                }
            )

    t_words = [int(w) for w in parsed_teacher["descriptors"][0]["words"].tolist()]
    payload = {
        "seed": seed,
        "teacher_v4_meta": {
            "filename": teacher_path.name,
            "bytes": len(raw_teacher),
            "crc32": f"0x{struct.unpack_from('<I', raw_teacher, 28)[0]:08x}",
            "arch_id": int(parsed_teacher["arch_id"]),
            "rules_id": int(parsed_teacher["rules_id"]),
            "num_descriptors": len(parsed_teacher["descriptors"]),
            "d_model": t_words[1],
            "n_heads": t_words[2],
            "d_ff": t_words[3],
            "n_hist_layers": t_words[4],
            "n_card_layers": t_words[5],
            "n_reg_tokens": t_words[12] if len(t_words) > 12 else 0,
            "ckpt_step": 1500,
        },
        "belief_v3_meta": {
            "filename": belief_path.name,
            "bytes": len(raw_belief),
            "crc32": f"0x{struct.unpack_from('<I', raw_belief, 28)[0]:08x}",
            "arch_id": int(parsed_belief["arch_id"]),
            "rules_id": int(parsed_belief["rules_id"]),
            "num_descriptors": len(parsed_belief["descriptors"]),
        },
        "play_v3_meta": {
            "filename": play_path.name,
            "bytes": len(raw_play),
            "crc32": f"0x{struct.unpack_from('<I', raw_play, 28)[0]:08x}",
            "arch_id": int(parsed_play["arch_id"]),
            "rules_id": int(parsed_play["rules_id"]),
            "num_descriptors": len(parsed_play["descriptors"]),
        },
        "cases": cases_json,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))
    print(f"Generated v4c_d384 flagship suite -> {out_json} ({out_json.stat().st_size:,} B, {len(cases_json)} states)")
    print(
        f"  teacher_v4: {len(raw_teacher):,} B, crc={payload['teacher_v4_meta']['crc32']}, "
        f"descs={payload['teacher_v4_meta']['num_descriptors']}, D={t_words[1]}, H={t_words[2]}, F={t_words[3]}, Lh={t_words[4]}, Lc={t_words[5]}, reg={payload['teacher_v4_meta']['n_reg_tokens']}"
    )
    print(
        f"  belief.ihbn: {len(raw_belief):,} B, crc={payload['belief_v3_meta']['crc32']}, arch=0x{payload['belief_v3_meta']['arch_id']:08x}, descs={payload['belief_v3_meta']['num_descriptors']}"
    )
    print(
        f"  play.ihbn  : {len(raw_play):,} B, crc={payload['play_v3_meta']['crc32']}, arch=0x{payload['play_v3_meta']['arch_id']:08x}, descs={payload['play_v3_meta']['num_descriptors']}"
    )


def generate_native_v4c_parity_suite(
    out_dir: Path,
    real_v4c_ckpt: Path | None,
    shipped_v4a_ihbn: Path | None,
    seed: int,
) -> None:
    """Generate native V4C Layout C (0x0001_0007) Python->Rust parity fixtures:
      - `v4c_synth_d384.ihbn` (synthetic V4C D=384, H=6, dh=64, F=960, S=3, A=1, Lh=1, Lc=3)
      - `v4c_synth_d512.ihbn` (synthetic V4C D=512, H=8, dh=64, F=1280, S=3, A=1, Lh=1, Lc=3)
      - `v4c_real_d384.ihbn`  (native export of trained `best_v12.pt`, zero distillation!)
      - `native_v4c_parity.json` (19 states: 16 diverse incl. C<->D twins + ply 0/26/48 bench states)
    """
    from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig
    from eval_playok_wild_v4 import load_v4_transformer_from_ihbn, load_v4c_axial_from_ihbn
    from export_v4_ihbn import (
        ARCH_ID_PLAY_V4C_AXIAL,
        export_v4c_axial_ihbn,
        load_v4_teacher_checkpoint,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _dump_out(o) -> dict[str, list[float]]:
        return {
            "policy_logits": o.policy_logits[0].float().cpu().numpy().tolist(),
            "value_logits": o.value_logits[0].float().cpu().numpy().tolist(),
            "utility_residual": o.utility_residual[0].float().cpu().numpy().tolist(),
            "utility_pred": o.utility_pred[0].float().cpu().numpy().tolist(),
            "belief_logits": o.belief_logits[0].float().reshape(-1).cpu().numpy().tolist(),
        }

    def _make_synth_v4c(d_model: int, n_heads: int, d_ff: int) -> tuple[SuitEquivariantAxialHybrid, bytes, dict[str, Any]]:
        cfg = V4CConfig(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_stem_blocks=3,
            n_axial_layers=1,
            n_hist_layers=1,
            n_card_layers=3,
            max_history_len=52,
            qk_norm=True,
            strict_cd_equivariance=True,
            utility_hidden=128,
            utility_mode="simplex",
            use_tactical_modulation=True,
            with_pass_head=False,
            pad_seq_multiple=8,
        )
        m = SuitEquivariantAxialHybrid(cfg).eval()
        with torch.no_grad():
            # Activate zero-init parameters (FiLM, rel biases, utility residual) for non-trivial parity!
            for sblk in m.stem_blocks:
                nn.init.normal_(sblk.film.weight, std=0.05)
                nn.init.normal_(sblk.film.bias, std=0.02)
            nn.init.normal_(m.hist_rel_suit_bias, std=0.25)
            nn.init.normal_(m.cross_rel_suit_bias, std=0.25)
            nn.init.normal_(m.utility_res_net[3].weight, std=0.18)
            nn.init.normal_(m.utility_res_net[3].bias, std=0.08)
            if m.card_reg_tokens is not None:
                nn.init.normal_(m.card_reg_tokens, std=0.15)
        raw, man = export_v4c_axial_ihbn(m, rules_id=3, include_belief_head=True)
        return m, raw, man

    synth384, raw_s384, man_s384 = _make_synth_v4c(384, 6, 960)
    (out_dir / "v4c_synth_d384.ihbn").write_bytes(raw_s384)
    synth384_deq, _ = load_v4c_axial_from_ihbn(raw_s384, dev)

    synth512, raw_s512, man_s512 = _make_synth_v4c(512, 8, 1280)
    (out_dir / "v4c_synth_d512.ihbn").write_bytes(raw_s512)
    synth512_deq, _ = load_v4c_axial_from_ihbn(raw_s512, dev)

    real_net = None
    real_deq = None
    real_meta = None
    if real_v4c_ckpt is not None and real_v4c_ckpt.is_file():
        real_net, ck_meta = load_v4_teacher_checkpoint(real_v4c_ckpt, dev)
        assert isinstance(real_net, SuitEquivariantAxialHybrid), f"Expected V4C checkpoint, got {type(real_net)}"
        raw_real, man_real = export_v4c_axial_ihbn(real_net, rules_id=3, include_belief_head=True)
        (out_dir / "v4c_real_d384.ihbn").write_bytes(raw_real)
        real_deq, _ = load_v4c_axial_from_ihbn(raw_real, dev)
        real_meta = {
            "filename": "v4c_real_d384.ihbn",
            "bytes": len(raw_real),
            "crc32": f"0x{struct.unpack_from('<I', raw_real, 28)[0]:08x}",
            "arch_id": int(ARCH_ID_PLAY_V4C_AXIAL),
            "num_descriptors": man_real["num_descriptors"],
            "params": man_real["params"],
            "ckpt_path": str(real_v4c_ckpt),
            "d_model": int(real_net.cfg.d_model),
            "n_heads": int(real_net.cfg.n_heads),
            "d_ff": int(real_net.cfg.d_ff),
            "n_stem_blocks": int(real_net.cfg.n_stem_blocks),
            "n_axial_layers": int(real_net.cfg.n_axial_layers),
            "n_hist_layers": int(real_net.cfg.n_hist_layers),
            "n_card_layers": int(real_net.cfg.n_card_layers),
            "n_reg_tokens": int(man_real["n_reg_tokens"]),
            "strict_cd_equivariance": bool(real_net.cfg.strict_cd_equivariance),
        }

    shipped_v4a = None
    shipped_v4a_meta = None
    if shipped_v4a_ihbn is not None and shipped_v4a_ihbn.is_file():
        raw_v4a = shipped_v4a_ihbn.read_bytes()
        shipped_v4a, rid_v4a = load_v4_transformer_from_ihbn(raw_v4a, dev)
        parsed_v4a = read_ihbn_v4(raw_v4a)
        shipped_v4a_meta = {
            "path": str(shipped_v4a_ihbn),
            "bytes": len(raw_v4a),
            "crc32": f"0x{struct.unpack_from('<I', raw_v4a, 28)[0]:08x}",
            "arch_id": int(parsed_v4a["arch_id"]),
            "rules_id": int(rid_v4a),
            "num_descriptors": len(parsed_v4a["descriptors"]),
        }

    # Collect 16 diverse states (incl. C<->D swapped twins at indices 14, 15) + exact ply 0 / 26 / 48 states
    play_states = collect_play_states(dev, gen)
    pre, pdir, mscores = deal_hands_gpu(1, dev, rules_id=3, target_score=75, generator=gen)
    mscores[0] = torch.tensor([18, 42, 55, 61], dtype=mscores.dtype, device=dev)
    passes = heuristic_pass_gpu(pre, pdir)
    st_bench = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=3, target_score=75)
    for ply in range(49):
        leg = legal_mask_gpu(st_bench)
        if ply in (0, 26, 48):
            d208, s106, tac24, g54 = encode_play_obs_gpu(
                st_bench, seat=None, legal_mask=leg, out_known=True, in_known=True
            )
            t_in, tr_sp = extract_v4_teacher_inputs_from_state(
                st_bench, legal_mask=leg, tactical_24=tac24, out_known=True, in_known=True, base_u=None
            )
            cards, globals54 = extract_canonical_obs_from_state(
                st_bench, 0, leg[0], g54[0], t_in.domain_mask[0]
            )
            play_states.append(
                {
                    "tag": f"bench_ply_{ply}",
                    "rules_id": 3,
                    "target_score": 75,
                    "cards": cards,
                    "globals": globals54,
                    "teacher_in": t_in,
                }
            )
        if ply < 48:
            act = heuristic_play_gpu(st_bench, leg)
            step_gpu(st_bench, act)

    cases_json = []
    with torch.no_grad():
        for st in play_states:
            tin = st["teacher_in"]
            played_cnt = sum(1 for row in st["cards"] if row[3] > 0)
            entry: dict[str, Any] = {
                "tag": st["tag"],
                "rules_id": st["rules_id"],
                "played_count": played_cnt,
                "cards": st["cards"],
                "globals": st["globals"],
                "synth384_fp32": _dump_out(synth384(tin, policy_only=False)),
                "synth384_deq": _dump_out(synth384_deq(tin, policy_only=False)),
                "synth512_fp32": _dump_out(synth512(tin, policy_only=False)),
                "synth512_deq": _dump_out(synth512_deq(tin, policy_only=False)),
                "real384_fp32": _dump_out(real_net(tin, policy_only=False)) if real_net is not None else None,
                "real384_deq": _dump_out(real_deq(tin, policy_only=False)) if real_deq is not None else None,
                "shipped_v4a_deq": _dump_out(shipped_v4a(tin, policy_only=False)) if shipped_v4a is not None else None,
            }
            cases_json.append(entry)

    payload = {
        "seed": seed,
        "synth384_meta": {
            "filename": "v4c_synth_d384.ihbn",
            "bytes": len(raw_s384),
            "crc32": f"0x{struct.unpack_from('<I', raw_s384, 28)[0]:08x}",
            "num_descriptors": man_s384["num_descriptors"],
            "params": man_s384["params"],
        },
        "synth512_meta": {
            "filename": "v4c_synth_d512.ihbn",
            "bytes": len(raw_s512),
            "crc32": f"0x{struct.unpack_from('<I', raw_s512, 28)[0]:08x}",
            "num_descriptors": man_s512["num_descriptors"],
            "params": man_s512["params"],
        },
        "real384_meta": real_meta,
        "shipped_v4a_meta": shipped_v4a_meta,
        "cases": cases_json,
    }
    out_json = out_dir / "native_v4c_parity.json"
    out_json.write_text(json.dumps(payload))
    print(f"Generated native V4C parity suite in {out_dir} ({len(cases_json)} states):")
    print(f"  v4c_synth_d384.ihbn : {len(raw_s384):,} B ({man_s384['num_descriptors']} descs, {man_s384['params']:,} params)")
    print(f"  v4c_synth_d512.ihbn : {len(raw_s512):,} B ({man_s512['num_descriptors']} descs, {man_s512['params']:,} params)")
    if real_meta is not None:
        print(f"  v4c_real_d384.ihbn  : {real_meta['bytes']:,} B ({real_meta['num_descriptors']} descs, {real_meta['params']:,} params, crc={real_meta['crc32']})")
    if shipped_v4a_meta is not None:
        print(f"  shipped teacher_v4  : {shipped_v4a_meta['bytes']:,} B ({shipped_v4a_meta['num_descriptors']} descs, arch=0x{shipped_v4a_meta['arch_id']:08x})")
    print(f"  native_v4c_parity.json : {out_json.stat().st_size:,} B")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Python->Rust V4 cross-language parity fixtures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/ironheart_v4_parity"),
        help="Output directory for .ihbn files and parity_cases.json",
    )
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--trained-pass-8desc", type=Path, default=None, help="Real trained 8-desc pass .ihbn path")
    parser.add_argument("--trained-pass-compat", type=Path, default=None, help="Real trained 5-desc compat pass .ihbn path")
    parser.add_argument(
        "--trained-out",
        type=Path,
        default=None,
        help="Output JSON path for real trained pass parity cases (defaults to <out-dir>/trained_pass_cases.json)",
    )
    parser.add_argument("--real-play-v4", type=Path, default=None, help="Real Run-1 play_v4.ihbn path")
    parser.add_argument("--real-teacher-v4", type=Path, default=None, help="Real Run-1 teacher_v4.ihbn path")
    parser.add_argument("--real-teacher-pt", type=Path, default=None, help="Real Run-1 best_v12.pt path")
    parser.add_argument("--real-pass-r2", type=Path, default=None, help="Real Run-1 pass_v12_v4_8desc_r2.ihbn path")
    parser.add_argument("--real-out", type=Path, default=None, help="Output JSON path for real Run-1 suite")
    parser.add_argument("--v4c-flagship-dir", type=Path, default=None, help="Directory containing v4c_d384 teacher_v4.ihbn, belief.ihbn, play.ihbn")
    parser.add_argument("--v4c-out", type=Path, default=None, help="Output JSON path for v4c_d384 flagship suite")
    parser.add_argument("--native-v4c-suite", action="store_true", help="Generate native V4C Layout C (D=384, D=512, real ckpt + V4A compat) parity suite")
    parser.add_argument("--native-v4c-ckpt", type=Path, default=None, help="Path to trained V4C checkpoint (.pt) for native Layout C parity")
    parser.add_argument("--shipped-v4a-ihbn", type=Path, default=None, help="Path to shipped V4A teacher_v4.ihbn for backward-compat check")
    args = parser.parse_args()

    if args.native_v4c_suite:
        generate_native_v4c_parity_suite(args.out_dir, args.native_v4c_ckpt, args.shipped_v4a_ihbn, args.seed)
        return

    if args.v4c_flagship_dir is not None:
        v4c_out = args.v4c_out or (args.out_dir / "flagship_suite.json")
        generate_v4c_flagship_suite(args.v4c_flagship_dir, v4c_out, args.seed)
        return

    if (
        args.real_play_v4 is not None
        and args.real_teacher_v4 is not None
        and args.real_teacher_pt is not None
        and args.real_pass_r2 is not None
    ):
        real_out = args.real_out or (args.out_dir / "real_v12_suite.json")
        generate_real_v12_suite(
            args.real_play_v4,
            args.real_teacher_v4,
            args.real_teacher_pt,
            args.real_pass_r2,
            real_out,
            args.seed,
        )
        return

    if args.trained_pass_8desc is not None and args.trained_pass_compat is not None:
        trained_out = args.trained_out or (args.out_dir / "trained_pass_cases.json")
        generate_trained_pass_parity(args.trained_pass_8desc, args.trained_pass_compat, trained_out, args.seed)
        return

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    # 1. Instantiate & export PlayNetV4Student (Layout A, 11 descriptors including belief head)
    student_cfg = V4StudentConfig(
        bag_d=128,
        trick_bag_d=64,
        h1=192,
        h2=192,
        h3=128,
        util_hidden=64,
        with_belief_head=True,
        utility_mode="simplex",
    )
    play_student = PlayNetV4Student(student_cfg).eval()
    with torch.no_grad():
        # Non-zero utility residual head so residual parity is non-trivially tested
        nn.init.normal_(play_student.util_res_out.weight, std=0.18)
        nn.init.normal_(play_student.util_res_out.bias, std=0.08)
    play_student_bytes, play_student_manifest = export_v4_student_ihbn(play_student, rules_id=3)
    (out_dir / "play_v4_student.ihbn").write_bytes(play_student_bytes)
    play_student_parsed = read_ihbn_v4(play_student_bytes)

    # 2. Instantiate & export PlayBeliefTransformerV4 (Layout B, n_reg_tokens=3, qk_norm=True, has_belief_head=True)
    teacher_cfg = V4TeacherConfig(
        d_model=128,
        n_heads=4,
        d_ff=256,
        n_hist_layers=2,
        n_card_layers=2,
        max_history_len=52,
        qk_norm=True,
        utility_hidden=64,
        utility_mode="simplex",
        use_tactical_modulation=True,
        pad_seq_multiple=8,  # => n_reg_tokens = 3!
        with_pass_head=False,
    )
    teacher = PlayBeliefTransformerV4(teacher_cfg).eval()
    with torch.no_grad():
        nn.init.normal_(teacher.utility_res_net[3].weight, std=0.18)
        nn.init.normal_(teacher.utility_res_net[3].bias, std=0.08)
        if teacher.card_reg_tokens is not None:
            nn.init.normal_(teacher.card_reg_tokens, std=0.15)
    teacher_bytes, teacher_manifest = export_v4_transformer_ihbn(teacher, rules_id=3, include_belief_head=True)
    (out_dir / "play_v4_transformer.ihbn").write_bytes(teacher_bytes)

    # 3. Instantiate & export PassNetV4Student:
    #    (a) 5-desc compat (`export_ihbn_compat`), (b) 8-desc V4 with non-zero triple_out, (c) 8-desc zero-init warm-start
    pass_cfg_5 = PassV4StudentConfig(bag_d=128, ctx_d=192, triple_res_dim=32, with_triple_res=False)
    pass_compat5 = PassNetV4Student(pass_cfg_5).eval()
    pass_compat5_bytes = pass_compat5.export_ihbn_compat(rules_id=3)
    (out_dir / "pass_v4_compat5.ihbn").write_bytes(pass_compat5_bytes)
    pass_compat5_descs = pass_compat5.build_ihbn_descriptors()

    pass_cfg_8 = PassV4StudentConfig(bag_d=128, ctx_d=192, triple_res_dim=32, with_triple_res=True)
    pass_v4_zero = PassNetV4Student(pass_cfg_8).eval()
    with torch.no_grad():
        pass_v4_zero.bag.weight.copy_(pass_compat5.bag.weight)
        pass_v4_zero.bag_bias.copy_(pass_compat5.bag_bias)
        pass_v4_zero.context.weight.copy_(pass_compat5.context.weight)
        pass_v4_zero.context.bias.copy_(pass_compat5.context.bias)
        pass_v4_zero.single.weight.copy_(pass_compat5.single.weight)
        pass_v4_zero.single.bias.copy_(pass_compat5.single.bias)
        pass_v4_zero.interaction.weight.copy_(pass_compat5.interaction.weight)
        pass_v4_zero.interaction.bias.copy_(pass_compat5.interaction.bias)
        pass_v4_zero.pair.weight.copy_(pass_compat5.pair.weight)
        pass_v4_zero.pair.bias.copy_(pass_compat5.pair.bias)
        pass_v4_zero.triple_out.weight.zero_()
        pass_v4_zero.triple_out.bias.zero_()
    pass_v4_zero_bytes = serialize_pass_v4_ihbn_8desc(pass_v4_zero.build_ihbn_descriptors(), rules_id=3)
    (out_dir / "pass_v4_student8_zeroinit.ihbn").write_bytes(pass_v4_zero_bytes)

    pass_v4 = PassNetV4Student(pass_cfg_8).eval()
    with torch.no_grad():
        pass_v4.load_state_dict(pass_v4_zero.state_dict())
        nn.init.normal_(pass_v4.triple_out.weight, std=0.25)
        nn.init.normal_(pass_v4.triple_out.bias, std=0.05)
    pass_v4_descs = pass_v4.build_ihbn_descriptors()
    pass_v4_bytes = serialize_pass_v4_ihbn_8desc(pass_v4_descs, rules_id=3)
    (out_dir / "pass_v4_student8.ihbn").write_bytes(pass_v4_bytes)

    # 4. Generate 16 play states & run Python FP32 + INT8-ref oracles
    play_states = collect_play_states(dev, gen)
    play_cases_json = []
    with torch.no_grad():
        for st in play_states:
            # PlayNetV4Student FP32
            st_out = play_student(
                st["d208"],
                st["s106"],
                tactical_24=st["tac24"],
                trick_rel_sparse=st["tr_sp"],
                score_ctx=st["teacher_in"].score_ctx,
                legal_mask=st["teacher_in"].legal_mask,
                domain_mask=st["teacher_in"].domain_mask,
                base_u=None,
            )
            # PlayNetV4Student exact INT8 reference
            st_int8 = v4_student_int8_forward(
                play_student_parsed,
                st["can_idx"],
                st["tr_idx"],
                st["teacher_in"].score_ctx[0].cpu().numpy(),
                st["tac24"][0].cpu().numpy(),
            )
            # PlayBeliefTransformerV4 FP32
            tr_out = teacher(st["teacher_in"], policy_only=False)

            play_cases_json.append(
                {
                    "tag": st["tag"],
                    "rules_id": st["rules_id"],
                    "cards": st["cards"],
                    "globals": st["globals"],
                    "tactical_24": st["tac24"][0].cpu().numpy().tolist(),
                    "trick_rel_sparse": sorted(st["tr_idx"]),
                    "score_ctx_16": st["teacher_in"].score_ctx[0].cpu().numpy().tolist(),
                    "global_feats_66": st["teacher_in"].global_feats[0].cpu().numpy().tolist(),
                    "student_fp32": {
                        "policy_logits": st_out.policy_logits[0].cpu().numpy().tolist(),
                        "value_logits": st_out.value_logits[0].cpu().numpy().tolist(),
                        "utility_residual": st_out.utility_residual[0].cpu().numpy().tolist(),
                        "utility_pred": st_out.utility_pred[0].cpu().numpy().tolist(),
                        "belief_logits": st_out.belief_logits[0].reshape(-1).cpu().numpy().tolist(),
                    },
                    "student_int8": {
                        "policy_logits": st_int8["policy_logits"].tolist(),
                        "value_logits": st_int8["value_logits"].tolist(),
                        "utility_residual": st_int8["utility_residual"].tolist(),
                        "utility_pred": compose_utility_residual(
                            torch.from_numpy(st_int8["utility_residual"]).unsqueeze(0), None, mode="simplex"
                        )[0].cpu().numpy().tolist(),
                        "belief_logits": st_int8["belief_logits"].reshape(-1).tolist(),
                    },
                    "transformer_fp32": {
                        "policy_logits": tr_out.policy_logits[0].cpu().numpy().tolist(),
                        "value_logits": tr_out.value_logits[0].cpu().numpy().tolist(),
                        "utility_residual": tr_out.utility_residual[0].cpu().numpy().tolist(),
                        "utility_pred": tr_out.utility_pred[0].cpu().numpy().tolist(),
                        "belief_logits": tr_out.belief_logits[0].reshape(-1).cpu().numpy().tolist(),
                    },
                }
            )

    # 5. Generate 8 pass cases & run Python FP32 + INT8-ref oracles
    pass_cases = collect_pass_cases(dev, gen)
    pass_cases_json = []
    with torch.no_grad():
        for pc in pass_cases:
            kp_t = torch.from_numpy(pc["kept_profile_24"]).unsqueeze(0)
            pdir_t = torch.tensor([pc["pass_dir"]], dtype=torch.long, device=dev)
            sc5_fp32 = pass_compat5(pc["hand52"], pc["gsp54"], pc["hand13"], pdir_t)[0].cpu().numpy()
            sc8_fp32 = pass_v4(pc["hand52"], pc["gsp54"], pc["hand13"], pdir_t, kept_profile_24=kp_t)[0].cpu().numpy()
            sc5_int8 = pass_int8_reference_forward(
                pass_compat5_descs, pc["hand_13"], pc["pass_sparse"], pc["pass_dir"], pc["kept_profile_24"]
            )
            sc8_int8 = pass_int8_reference_forward(
                pass_v4_descs, pc["hand_13"], pc["pass_sparse"], pc["pass_dir"], pc["kept_profile_24"]
            )
            pass_cases_json.append(
                {
                    "tag": pc["tag"],
                    "rules_id": pc["rules_id"],
                    "pass_dir": pc["pass_dir"],
                    "hand_13": pc["hand_13"],
                    "cards": pc["cards"],
                    "globals": pc["globals"],
                    "kept_profile_24": pc["kept_profile_24"].tolist(),
                    "compat5_fp32": sc5_fp32.tolist(),
                    "compat5_int8": sc5_int8.tolist(),
                    "v4_8desc_fp32": sc8_fp32.tolist(),
                    "v4_8desc_int8": sc8_int8.tolist(),
                }
            )

    payload = {
        "seed": args.seed,
        "manifests": {
            "play_v4_student": play_student_manifest,
            "play_v4_transformer": teacher_manifest,
            "pass_v4_compat5_bytes": len(pass_compat5_bytes),
            "pass_v4_student8_bytes": len(pass_v4_bytes),
            "pass_v4_student8_zeroinit_bytes": len(pass_v4_zero_bytes),
        },
        "play_cases": play_cases_json,
        "pass_cases": pass_cases_json,
    }
    json_path = out_dir / "parity_cases.json"
    json_path.write_text(json.dumps(payload))
    print(f"Generated V4 parity fixtures in {out_dir}:")
    print(f"  play_v4_student.ihbn         : {len(play_student_bytes):,} bytes ({play_student_manifest['num_descriptors']} descs)")
    print(f"  play_v4_transformer.ihbn     : {len(teacher_bytes):,} bytes ({teacher_manifest['num_descriptors']} descs, n_reg={teacher_manifest['n_reg_tokens']})")
    print(f"  pass_v4_compat5.ihbn         : {len(pass_compat5_bytes):,} bytes (5 descs)")
    print(f"  pass_v4_student8.ihbn        : {len(pass_v4_bytes):,} bytes (8 descs, ARCH_ID_PASS_V4)")
    print(f"  pass_v4_student8_zeroinit.ihbn: {len(pass_v4_zero_bytes):,} bytes (8 descs, triple_out=0)")
    print(f"  parity_cases.json            : {json_path.stat().st_size:,} bytes (16 play states, 8 pass hands)")


if __name__ == "__main__":
    main()
