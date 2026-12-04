#!/usr/bin/env python3
"""Zero-Leakage PlayOK Wild Benchmark v4 for IronHeart v10/v11/v12 & V4 Models.

Evaluates ANY combination of IronHeart models on the permanently locked 114-hand
PlayOK validation split (`ml/data/locked_playok_val_uids.json`, hard-asserting
0 overlap against `ml/data/human_hands_train.jsonl`):
  - Shipped v10/v11 IHBN v2/v3 bundles (`belief.ihbn` + `play.ihbn` + `pass.ihbn`)
  - HumanPlayNet checkpoints (`human_meta_play.ihbn`)
  - IHBN v4 Layout A (`play_v4.ihbn`, `PlayNetV4Student` — Play + unified Belief)
  - IHBN v4 Layout B (`teacher_v4.ihbn`, `PlayBeliefTransformerV4` — Play + Belief)
  - PyTorch `.pt` v4 checkpoints (`best_v12.pt`, student `.pt`, etc.)
  - Compatible `pass_v12_compat.ihbn` / `PassNet` `.ihbn` models

Metrics reported overall + sliced by Phase (`t0-3`, `t4-8`, `t9-12`),
Elo (`>=1700` high-Elo, `>=1400`, `<1700` general humans), and Tactical Spots
(`qs_active`, `moon_threat`):
  - Belief: Belief CE (exact DP NLL/card), Sinkhorn NLL/card, Q♠ Brier, Void Accuracy, Void Brier
  - Play (non-forced legal >= 2): Top-1, Top-2, Top-3, Policy NLL, Perplexity
  - Pass (when pass models provided): Exact 3/3 match vs live gm-ultra, Mean overlap/3,
    Q♠/A♠K♠/2♣/3-same-suit rates, and L1 reality gap vs real PlayOK human passes.

Usage:
  # Default: evaluates shipped v10/v11 baseline + hp_v2 (+ /tmp/pass_v12_compat.ihbn if present)
  ml/.venv/bin/python ml/eval_playok_wild_v4.py

  # Gate any v12 / V4 checkpoints (comma-separated composite or standalone files):
  ml/.venv/bin/python ml/eval_playok_wild_v4.py \\
    --model v10_v11=models/belief.ihbn,models/play.ihbn,models/pass.ihbn \\
    --model hp_v2=ml/checkpoints/v12_human_play/human_meta_play.ihbn \\
    --model v4_student=/tmp/test_play_v4.ihbn \\
    --model v4_teacher=/tmp/test_teacher_v4.ihbn \\
    --out-json /tmp/wild_v4_report.json --out-md /tmp/wild_v4_report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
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

import ihbn as ihbn_mod  # noqa: E402
from arch_v4_transformer import (  # noqa: E402
    ARCH_ID_PLAY_V4,
    PLAY_BAG_ROWS,
    TRICK_REL_BAG_ROWS,
    PlayBeliefTransformerV4,
    PlayNetV4Student,
    V4StudentConfig,
    V4TeacherConfig,
    V4TeacherInputs,
    extract_trick_rel_sparse_from_history,
    extract_v4_teacher_inputs_from_state,
)
from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig  # noqa: E402
from export_v4_ihbn import (  # noqa: E402
    ARCH_ID_PLAY_V4_TRANSFORMER,
    ARCH_ID_PLAY_V4C_AXIAL,
    MODEL_KIND_PLAY_TRANSFORMER,
    OP_F32_TENSOR,
    OP_META_U32,
    OP_RMSNORM,
    load_v4_teacher_checkpoint,
    read_ihbn_v4,
)
from gpu_belief_dp import exact_dp_belief_loss_gpu, sinkhorn_belief_loss_gpu  # noqa: E402
from gpu_env import (  # noqa: E402
    QS_INDEX,
    _EnvTables,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    legal_mask_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_models import frozen_ihbn  # noqa: E402
from collections import Counter  # noqa: E402
from human_data_pipeline import (  # noqa: E402
    DEFAULT_BOT_USERNAMES,
    UnifiedHumanHand,
    _validate_and_normalize_record,
)
from pass_v4_transformer import (  # noqa: E402
    ARCH_ID_PASS_V4,
    frozen_pass_v4_ihbn,
)
from playok_wild_eval import (  # noqa: E402
    CleanPlayOKHand,
    HumanPassSample,
    build_playok_batch_state,
    load_clean_playok_hands,
    summarize_pass_triples,
)
from v12_online_train import concat_v4_inputs, normalize_v4_output, slice_v4_inputs  # noqa: E402

DEFAULT_LOCKED_VAL_MANIFEST = REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"
DEFAULT_TRAIN_JSONL = REPO_ROOT / "ml" / "data" / "human_hands_train.jsonl"
DEFAULT_VAL_INPUT = Path("/tmp/live_hands_all.jsonl")
DEFAULT_SPECTATED_JSONL = REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl"
DEFAULT_HP_V2 = REPO_ROOT / "ml" / "checkpoints" / "v12_human_play" / "human_meta_play.ihbn"


# ---------------------------------------------------------------------------
# 1. Exact IHBN v4 (Layout A & Layout B) & PyTorch .pt Loaders
# ---------------------------------------------------------------------------


def _dequant_embed(desc: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    w = desc["q"].astype(np.float32) * desc["scales"].astype(np.float32)[None, :]
    b = desc["biases"].astype(np.float32)
    return torch.from_numpy(w), torch.from_numpy(b)


def _dequant_affine(desc: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    w = desc["q"].astype(np.float32) * desc["scales"].astype(np.float32)[:, None]
    b = desc["biases"].astype(np.float32)
    return torch.from_numpy(w), torch.from_numpy(b)


def load_v4_student_from_ihbn(raw: bytes, device: torch.device) -> tuple[PlayNetV4Student, int]:
    """Load IHBN v4 Layout A (`ARCH_ID_PLAY_V4 = 0x0001_0005`) into vectorized `PlayNetV4Student`."""
    parsed = read_ihbn_v4(raw)
    if parsed["arch_id"] != ARCH_ID_PLAY_V4:
        raise ValueError(f"Expected Layout A arch_id={ARCH_ID_PLAY_V4:#x}, got {parsed['arch_id']:#x}")
    ds = parsed["descriptors"]
    bag_d = int(ds[0]["cols"])
    trick_bag_d = int(ds[1]["cols"])
    h1 = int(ds[2]["rows"])
    h2 = int(ds[3]["rows"])
    h3 = int(ds[4]["rows"])
    util_hidden = int(ds[8]["rows"])
    score_ctx_dim = int(ds[8]["cols"]) - h3
    with_belief = len(ds) >= 11

    cfg = V4StudentConfig(
        bag_d=bag_d,
        trick_bag_d=trick_bag_d,
        h1=h1,
        h2=h2,
        h3=h3,
        util_hidden=util_hidden,
        score_ctx_dim=score_ctx_dim,
        with_belief_head=with_belief,
    )
    student = PlayNetV4Student(cfg)
    with torch.no_grad():
        bw, bb = _dequant_embed(ds[0])
        student.bag.weight[:PLAY_BAG_ROWS].copy_(bw)
        student.bag.weight[PLAY_BAG_ROWS].zero_()
        student.bag_bias.copy_(bb)

        tw, tb = _dequant_embed(ds[1])
        student.trick_bag.weight[:TRICK_REL_BAG_ROWS].copy_(tw)
        student.trick_bag.weight[TRICK_REL_BAG_ROWS].zero_()
        student.trick_bag_bias.copy_(tb)

        for mod, idx in (
            (student.l1, 2),
            (student.l2, 3),
            (student.l3, 4),
            (student.policy, 5),
            (student.value, 6),
            (student.policy_tactical, 7),
            (student.util_res_h, 8),
            (student.util_res_out, 9),
        ):
            w, b = _dequant_affine(ds[idx])
            mod.weight.copy_(w)
            mod.bias.copy_(b)

        if with_belief and student.belief is not None:
            w, b = _dequant_affine(ds[10])
            student.belief.weight.copy_(w)
            student.belief.bias.copy_(b)

    student.qat = False
    student.to(device).eval()
    student.requires_grad_(False)
    return student, int(parsed["rules_id"])


def load_v4_transformer_from_ihbn(
    raw: bytes, device: torch.device
) -> tuple[PlayBeliefTransformerV4 | SuitEquivariantAxialHybrid, int]:
    """Load IHBN v4 Layout B (`0x0001_0006`) or Layout C (`0x0001_0007`) into PyTorch."""
    parsed = read_ihbn_v4(raw)
    if parsed["arch_id"] == ARCH_ID_PLAY_V4C_AXIAL:
        return load_v4c_axial_from_ihbn(raw, device)
    if parsed["arch_id"] != ARCH_ID_PLAY_V4_TRANSFORMER:
        raise ValueError(
            f"Expected Layout B/C arch_id={ARCH_ID_PLAY_V4_TRANSFORMER:#x}/{ARCH_ID_PLAY_V4C_AXIAL:#x}, got {parsed['arch_id']:#x}"
        )
    ds = parsed["descriptors"]
    if ds[0]["op"] != OP_META_U32:
        raise ValueError("Layout B descriptor 0 must be OP_META_U32")
    mw = [int(x) for x in ds[0]["words"].tolist()]
    _, D, H, F_dim, n_hist, n_card, L_max, qk_norm, u_hid, u_mode, use_tac, has_bel, n_reg = mw[:13]

    if n_reg == 0:
        pad_mult = 1
    elif n_reg == 3:
        pad_mult = 8
    elif n_reg == 11:
        pad_mult = 16
    else:
        pad_mult = 53 + n_reg

    cfg = V4TeacherConfig(
        d_model=D,
        n_heads=H,
        d_ff=F_dim,
        n_hist_layers=n_hist,
        n_card_layers=n_card,
        max_history_len=L_max,
        qk_norm=bool(qk_norm),
        utility_hidden=u_hid,
        utility_mode="simplex" if u_mode == 0 else "logit",
        use_tactical_modulation=bool(use_tac),
        with_pass_head=False,
        pad_seq_multiple=pad_mult,
    )
    teacher = PlayBeliefTransformerV4(cfg)
    cur = 1

    def _take_emb() -> torch.Tensor:
        nonlocal cur
        w, _ = _dequant_embed(ds[cur])
        cur += 1
        return w

    def _load_lin(lin: nn.Linear) -> None:
        nonlocal cur
        w, b = _dequant_affine(ds[cur])
        cur += 1
        lin.weight.copy_(w)
        if lin.bias is not None:
            lin.bias.copy_(b)

    def _load_rms(norm_mod: nn.Module) -> None:
        nonlocal cur
        d = ds[cur]
        cur += 1
        if d["op"] != OP_RMSNORM:
            raise ValueError(f"Expected OP_RMSNORM at descriptor {cur - 1}, got op={d['op']}")
        norm_mod.weight.copy_(torch.from_numpy(d["weight"].astype(np.float32)))
        if hasattr(norm_mod, "eps"):
            norm_mod.eps = float(d["eps"])

    with torch.no_grad():
        teacher.suit_emb.weight.copy_(_take_emb())
        teacher.rank_emb.weight.copy_(_take_emb())
        teacher.card_emb.weight.copy_(_take_emb())
        teacher.card_actor_emb.weight.copy_(_take_emb())
        teacher.card_trick_emb.weight.copy_(_take_emb())
        teacher.card_pos_emb.weight.copy_(_take_emb())
        _load_lin(teacher.card_feat_proj)
        if n_reg > 0 and teacher.card_reg_tokens is not None:
            teacher.card_reg_tokens.copy_(_take_emb().reshape(1, n_reg, D))
        teacher.hist_cls_token.copy_(_take_emb().reshape(1, 1, D))
        teacher.hist_actor_emb.weight.copy_(_take_emb())
        teacher.hist_trick_emb.weight.copy_(_take_emb())
        teacher.hist_pos_emb.weight.copy_(_take_emb())
        teacher.hist_ord_emb.weight.copy_(_take_emb())
        _load_lin(teacher.hist_flag_proj)
        _load_lin(teacher.global_encoder[0])
        _load_rms(teacher.global_encoder[1])
        _load_lin(teacher.global_encoder[3])

        for blk in teacher.hist_blocks:
            _load_rms(blk.norm1)
            _load_lin(blk.attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.attn.q_norm)
                _load_rms(blk.attn.k_norm)
            _load_lin(blk.attn.out_proj)
            _load_rms(blk.norm2)
            _load_lin(blk.ffn.w_gate_up)
            _load_lin(blk.ffn.w_down)
        _load_rms(teacher.hist_norm_out)

        for blk in teacher.card_blocks:
            _load_rms(blk.norm_self)
            _load_lin(blk.self_attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.self_attn.q_norm)
                _load_rms(blk.self_attn.k_norm)
            _load_lin(blk.self_attn.out_proj)
            _load_rms(blk.norm_cross_q)
            _load_rms(blk.norm_cross_kv)
            _load_lin(blk.cross_attn.q_proj)
            _load_lin(blk.cross_attn.kv_proj)
            if cfg.qk_norm:
                _load_rms(blk.cross_attn.q_norm)
                _load_rms(blk.cross_attn.k_norm)
            _load_lin(blk.cross_attn.out_proj)
            _load_rms(blk.norm_ffn)
            _load_lin(blk.ffn.w_gate_up)
            _load_lin(blk.ffn.w_down)
        _load_rms(teacher.card_norm_out)

        _load_lin(teacher.state_pool_proj[0])
        _load_rms(teacher.state_pool_proj[1])
        _load_lin(teacher.policy_card_head[0])
        _load_lin(teacher.policy_card_head[2])
        if use_tac and teacher.policy_tactical_head is not None:
            _load_lin(teacher.policy_tactical_head)
        _load_lin(teacher.value_factored_head)
        _load_lin(teacher.utility_res_net[0])
        _load_rms(teacher.utility_res_net[1])
        _load_lin(teacher.utility_res_net[3])
        if has_bel and getattr(teacher, "belief_card_head", None) is not None:
            _load_lin(teacher.belief_card_head[0])
            _load_lin(teacher.belief_card_head[2])

    if cur != len(ds):
        raise ValueError(f"Layout B loader descriptor count mismatch: consumed {cur} != {len(ds)}")
    teacher.to(device).eval()
    teacher.requires_grad_(False)
    return teacher, int(parsed["rules_id"])


def load_v4c_axial_from_ihbn(raw: bytes, device: torch.device) -> tuple[SuitEquivariantAxialHybrid, int]:
    """Load IHBN v4 Layout C (`ARCH_ID_PLAY_V4C_AXIAL = 0x0001_0007`) into `SuitEquivariantAxialHybrid`."""
    parsed = read_ihbn_v4(raw)
    if parsed["arch_id"] != ARCH_ID_PLAY_V4C_AXIAL:
        raise ValueError(
            f"Expected Layout C arch_id={ARCH_ID_PLAY_V4C_AXIAL:#x}, got {parsed['arch_id']:#x}"
        )
    ds = parsed["descriptors"]
    if ds[0]["op"] != OP_META_U32:
        raise ValueError("Layout C descriptor 0 must be OP_META_U32")
    mw = [int(x) for x in ds[0]["words"].tolist()]
    (
        _, D, H, F_dim, n_stem, n_axial, n_hist, n_card, L_max,
        qk_norm, strict_cd, u_hid, u_mode, use_tac, has_bel, n_reg,
    ) = mw[:16]

    if n_reg == 0:
        pad_mult = 1
    elif n_reg == 3:
        pad_mult = 8
    elif n_reg == 11:
        pad_mult = 16
    else:
        pad_mult = 53 + n_reg

    cfg = V4CConfig(
        d_model=D,
        n_heads=H,
        d_ff=F_dim,
        n_stem_blocks=n_stem,
        n_axial_layers=n_axial,
        n_hist_layers=n_hist,
        n_card_layers=n_card,
        max_history_len=L_max,
        qk_norm=bool(qk_norm),
        strict_cd_equivariance=bool(strict_cd),
        utility_hidden=u_hid,
        utility_mode="simplex" if u_mode == 0 else "logit",
        use_tactical_modulation=bool(use_tac),
        with_pass_head=False,
        pad_seq_multiple=pad_mult,
    )
    teacher = SuitEquivariantAxialHybrid(cfg)
    cur = 1

    def _take_emb() -> torch.Tensor:
        nonlocal cur
        w, _ = _dequant_embed(ds[cur])
        cur += 1
        return w

    def _load_lin(lin: nn.Linear) -> None:
        nonlocal cur
        w, b = _dequant_affine(ds[cur])
        cur += 1
        lin.weight.copy_(w)
        if lin.bias is not None:
            lin.bias.copy_(b)

    def _load_rms(norm_mod: nn.Module) -> None:
        nonlocal cur
        d = ds[cur]
        cur += 1
        if d["op"] != OP_RMSNORM:
            raise ValueError(f"Expected OP_RMSNORM at descriptor {cur - 1}, got op={d['op']}")
        norm_mod.weight.copy_(torch.from_numpy(d["weight"].astype(np.float32)))
        if hasattr(norm_mod, "eps"):
            norm_mod.eps = float(d["eps"])

    def _take_f32() -> torch.Tensor:
        nonlocal cur
        d = ds[cur]
        cur += 1
        if d["op"] != OP_F32_TENSOR:
            raise ValueError(f"Expected OP_F32_TENSOR at descriptor {cur - 1}, got op={d['op']}")
        return torch.from_numpy(d["values"].astype(np.float32))

    with torch.no_grad():
        teacher.suit_role_emb.weight.copy_(_take_emb())
        teacher.rank_emb.weight.copy_(_take_emb())
        teacher.card_actor_emb.weight.copy_(_take_emb())
        teacher.card_trick_emb.weight.copy_(_take_emb())
        teacher.card_pos_emb.weight.copy_(_take_emb())
        _load_lin(teacher.grid_in_proj)
        _load_lin(teacher.global_inv_encoder[0])
        _load_rms(teacher.global_inv_encoder[1])
        _load_lin(teacher.global_inv_encoder[3])
        if n_reg > 0 and teacher.card_reg_tokens is not None:
            teacher.card_reg_tokens.copy_(_take_emb().reshape(1, n_reg, D))

        for blk in teacher.stem_blocks:
            _load_rms(blk.norm1)
            _load_lin(blk.film)
            _load_lin(blk.conv_rank)
            _load_lin(blk.proj_local)
            _load_lin(blk.proj_suit_mean)
            _load_lin(blk.proj_rank_mean)
            _load_rms(blk.norm2)
            _load_lin(blk.out_proj)

        for blk in teacher.axial_blocks:
            blk.suit_reg_tokens.copy_(_take_emb().reshape(1, 3, D))
            _load_rms(blk.norm_rank)
            _load_lin(blk.rank_attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.rank_attn.q_norm)
                _load_rms(blk.rank_attn.k_norm)
            _load_lin(blk.rank_attn.out_proj)
            _load_rms(blk.norm_suit)
            _load_lin(blk.suit_attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.suit_attn.q_norm)
                _load_rms(blk.suit_attn.k_norm)
            _load_lin(blk.suit_attn.out_proj)
            _load_rms(blk.norm_ffn)
            _load_lin(blk.ffn.w_gate_up)
            _load_lin(blk.ffn.w_down)

        teacher.hist_cls_token.copy_(_take_emb().reshape(1, 1, D))
        teacher.hist_lead_role_emb.weight.copy_(_take_emb())
        teacher.hist_role_emb.weight.copy_(_take_emb())
        teacher.hist_actor_emb.weight.copy_(_take_emb())
        teacher.hist_trick_emb.weight.copy_(_take_emb())
        teacher.hist_pos_emb.weight.copy_(_take_emb())
        teacher.hist_ord_emb.weight.copy_(_take_emb())
        _load_lin(teacher.hist_flag_proj)
        teacher.hist_rel_suit_bias.copy_(_take_f32())
        teacher.cross_rel_suit_bias.copy_(_take_f32())

        for blk in teacher.hist_blocks:
            _load_rms(blk.norm1)
            _load_lin(blk.attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.attn.q_norm)
                _load_rms(blk.attn.k_norm)
            _load_lin(blk.attn.out_proj)
            _load_rms(blk.norm2)
            _load_lin(blk.ffn.w_gate_up)
            _load_lin(blk.ffn.w_down)
        _load_rms(teacher.hist_norm_out)

        for blk in teacher.card_blocks:
            _load_rms(blk.norm_self)
            _load_lin(blk.self_attn.qkv_proj)
            if cfg.qk_norm:
                _load_rms(blk.self_attn.q_norm)
                _load_rms(blk.self_attn.k_norm)
            _load_lin(blk.self_attn.out_proj)
            _load_rms(blk.norm_cross_q)
            _load_rms(blk.norm_cross_kv)
            _load_lin(blk.cross_attn.q_proj)
            _load_lin(blk.cross_attn.kv_proj)
            if cfg.qk_norm:
                _load_rms(blk.cross_attn.q_norm)
                _load_rms(blk.cross_attn.k_norm)
            _load_lin(blk.cross_attn.out_proj)
            _load_rms(blk.norm_ffn)
            _load_lin(blk.ffn.w_gate_up)
            _load_lin(blk.ffn.w_down)
        _load_rms(teacher.card_norm_out)

        _load_lin(teacher.state_pool_proj[0])
        _load_rms(teacher.state_pool_proj[1])
        _load_lin(teacher.policy_card_head[0])
        _load_lin(teacher.policy_card_head[2])
        if use_tac and teacher.policy_tactical_head is not None:
            _load_lin(teacher.policy_tactical_head)
        _load_lin(teacher.value_factored_head)
        _load_lin(teacher.utility_res_net[0])
        _load_rms(teacher.utility_res_net[1])
        _load_lin(teacher.utility_res_net[3])
        if has_bel and getattr(teacher, "belief_card_head", None) is not None:
            _load_lin(teacher.belief_card_head[0])
            _load_lin(teacher.belief_card_head[2])

    if cur != len(ds):
        raise ValueError(f"Layout C loader descriptor count mismatch: consumed {cur} != {len(ds)}")
    teacher.to(device).eval()
    teacher.requires_grad_(False)
    return teacher, int(parsed["rules_id"])


@dataclass
class LoadedModelBundle:
    name: str
    sources: list[str]
    kind_tags: list[str]
    belief_v3: nn.Module | None = None
    belief_v3_rid: int = 3
    play_v3: nn.Module | None = None
    play_v3_rid: int = 3
    pass_v3: nn.Module | None = None
    pass_v3_rid: int = 3
    v4_student: PlayNetV4Student | None = None
    v4_student_rid: int = 3
    v4_teacher: nn.Module | None = None
    v4_teacher_rid: int = 3


def _attach_file(bundle: LoadedModelBundle, path: Path, device: torch.device) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    bundle.sources.append(str(path))
    suf = path.suffix.lower()

    if suf == ".ihbn":
        raw = path.read_bytes()
        if len(raw) < ihbn_mod.HEADER_LEN or raw[0:4] != b"IHBN":
            raise ValueError(f"Not a valid IHBN file: {path}")
        model_kind = raw[6]
        _, rules_id, arch_id, count, _, _ = struct.unpack_from("<6I", raw, 8)

        if arch_id == ARCH_ID_PLAY_V4:
            student, rid = load_v4_student_from_ihbn(raw, device)
            bundle.v4_student = student
            bundle.v4_student_rid = rid
            bundle.kind_tags.append(f"ihbn_v4_layoutA(descs={count})")
        elif arch_id == ARCH_ID_PLAY_V4_TRANSFORMER and model_kind == MODEL_KIND_PLAY_TRANSFORMER:
            teacher, rid = load_v4_transformer_from_ihbn(raw, device)
            bundle.v4_teacher = teacher
            bundle.v4_teacher_rid = rid
            bundle.kind_tags.append(f"ihbn_v4_layoutB(descs={count})")
        elif arch_id == ARCH_ID_PLAY_V4C_AXIAL and model_kind == MODEL_KIND_PLAY_TRANSFORMER:
            teacher, rid = load_v4c_axial_from_ihbn(raw, device)
            bundle.v4_teacher = teacher
            bundle.v4_teacher_rid = rid
            bundle.kind_tags.append(f"ihbn_v4c_layoutC(descs={count})")
        elif model_kind == ihbn_mod.MODEL_KIND_BELIEF:
            net = frozen_ihbn(raw, device)
            bundle.belief_v3 = net
            bundle.belief_v3_rid = int(rules_id)
            bundle.kind_tags.append("ihbn_belief_v3")
        elif model_kind == ihbn_mod.MODEL_KIND_PLAY:
            net = frozen_ihbn(raw, device)
            bundle.play_v3 = net
            bundle.play_v3_rid = int(rules_id)
            bundle.kind_tags.append(f"ihbn_play(arch={arch_id:#x})")
        elif model_kind == ihbn_mod.MODEL_KIND_PASS:
            if arch_id == ARCH_ID_PASS_V4:
                net = frozen_pass_v4_ihbn(raw, device)
                bundle.pass_v3 = net
                bundle.pass_v3_rid = int(rules_id)
                bundle.kind_tags.append(f"ihbn_pass_v4(descs={count})")
            else:
                net = frozen_ihbn(raw, device)
                bundle.pass_v3 = net
                bundle.pass_v3_rid = int(rules_id)
                bundle.kind_tags.append(f"ihbn_pass(descs={count})")
        else:
            raise ValueError(f"Unsupported IHBN kind={model_kind} arch={arch_id:#x} in {path}")
    elif suf == ".pt":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "model" in ck and ("arch" in ck or "arch_meta" in ck):
            teacher, meta = load_v4_teacher_checkpoint(path, device)
            bundle.v4_teacher = teacher
            bundle.v4_teacher_rid = 3
            bundle.kind_tags.append(f"pt_v4_teacher({meta.get('arch', ck.get('arch', 'v4'))})")
        elif isinstance(ck, dict) and ("student" in ck or "student_state_dict" in ck):
            sd = ck.get("student") or ck["student_state_dict"]
            cfg_d = ck.get("student_cfg") or {}
            student = PlayNetV4Student(V4StudentConfig(**cfg_d) if isinstance(cfg_d, dict) and cfg_d else None)
            student.load_state_dict(sd, strict=True)
            student.qat = False
            student.to(device).eval()
            student.requires_grad_(False)
            bundle.v4_student = student
            bundle.v4_student_rid = 3
            bundle.kind_tags.append("pt_v4_student")
        else:
            raise ValueError(f"Unrecognized .pt checkpoint schema in {path} (keys={list(ck.keys())[:8]})")
    else:
        raise ValueError(f"Unsupported model file extension {suf!r} for {path}")


def load_model_spec(spec: str, device: torch.device) -> LoadedModelBundle:
    """Parse `name=path1[,path2,...]` into a `LoadedModelBundle`."""
    if "=" in spec:
        name, rhs = spec.split("=", 1)
        name = name.strip()
    else:
        rhs = spec
        name = Path(rhs.split(",")[0]).stem
    bundle = LoadedModelBundle(name=name, sources=[], kind_tags=[])
    for part in rhs.split(","):
        p_str = part.strip()
        if not p_str:
            continue
        # Optional prefix like belief:path or play:path
        if ":" in p_str and not Path(p_str).is_file():
            _, p_str = p_str.split(":", 1)
        _attach_file(bundle, Path(p_str).expanduser(), device)
    return bundle


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Locked Val Loader & Trajectory Extractor
# ---------------------------------------------------------------------------


def _load_uid_set_from_jsonl(jsonl_path: Path) -> set[str]:
    uids: set[str] = set()
    if not jsonl_path.is_file():
        return uids
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            u = rec.get("hand_uid")
            if u:
                uids.add(str(u))
    return uids


def load_locked_val_hands(
    manifest_path: Path,
    input_jsonl: Path,
    train_jsonl: Path | None,
    extra_high_elo_jsonl: Path | None = None,
    high_elo_min: int = 1700,
) -> tuple[list[UnifiedHumanHand], list[HumanPassSample], dict[str, Any]]:
    """Load strictly the 114 locked PlayOK val hands (+ optional unseen >=1700 spectated hands)
    while hard-asserting 0 overlap with the training JSONL.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing locked val manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    locked_uids = {str(u) for u in manifest["val_uids"]}

    train_uids = _load_uid_set_from_jsonl(train_jsonl) if train_jsonl is not None else set()
    leak = locked_uids & train_uids
    assert len(leak) == 0, f"CRITICAL ZERO-LEAKAGE FAILURE: {len(leak)} locked val UIDs found in {train_jsonl}!"

    by_uid: dict[str, UnifiedHumanHand] = {}
    val_pass_samples: list[HumanPassSample] = []

    # Load from primary val source JSONL
    clean_hands, all_pass_samples, _ = load_clean_playok_hands(input_jsonl)
    val_hand_uids_found: set[str] = set()
    audit: Counter = Counter()
    with open(input_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uh = _validate_and_normalize_record(rec, str(input_jsonl), DEFAULT_BOT_USERNAMES, audit)
            if uh is None:
                continue
            uid = uh.clean.hand_uid
            if uid in locked_uids and uid not in by_uid:
                by_uid[uid] = uh
                val_hand_uids_found.add(uid)

    if len(by_uid) != len(locked_uids):
        raise RuntimeError(
            f"Expected all {len(locked_uids)} locked val UIDs in {input_jsonl}, found {len(by_uid)}"
        )

    # Extract pass samples strictly belonging to locked val hands
    val_pass_sigs = {
        (uh.clean.pass_dir, uh.clean.received_s0, uh.clean.passed_out_s0)
        for uh in by_uid.values()
        if uh.clean.received_s0
    }
    val_pass_samples = [
        ps for ps in all_pass_samples if (ps.pass_dir, ps.received, ps.passed_out) in val_pass_sigs
    ]

    # Optionally append strictly-unseen high-Elo spectated hands (asserting 0 train overlap!)
    n_extra_high_elo = 0
    if extra_high_elo_jsonl is not None and extra_high_elo_jsonl.is_file():
        with open(extra_high_elo_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uh = _validate_and_normalize_record(
                    rec, str(extra_high_elo_jsonl), DEFAULT_BOT_USERNAMES, audit
                )
                if uh is None:
                    continue
                uid = uh.clean.hand_uid
                if uid in train_uids or uid in by_uid:
                    continue
                # Include unseen high-Elo hands
                if any((r is not None and r >= high_elo_min) for r in uh.seat_ratings):
                    by_uid[uid] = uh
                    n_extra_high_elo += 1

    # Final hard zero-leakage assertion
    eval_uids = set(by_uid.keys())
    assert len(eval_uids & train_uids) == 0, "Zero-leakage invariant violated!"

    ordered = [by_uid[u] for u in sorted(by_uid.keys())]
    info = {
        "locked_val_manifest": str(manifest_path),
        "n_locked_val_uids": len(locked_uids),
        "n_locked_val_loaded": len(val_hand_uids_found),
        "n_extra_unseen_high_elo_hands": n_extra_high_elo,
        "n_total_eval_hands": len(ordered),
        "n_train_uids_checked": len(train_uids),
        "train_val_overlap": 0,
        "n_val_pass_samples": len(val_pass_samples),
        "eval_uids_sha256_12": hashlib.sha256(",".join(sorted(eval_uids)).encode()).hexdigest()[:12],
    }
    return ordered, val_pass_samples, info


@torch.no_grad()
def build_eval_trajectories(
    hands: list[UnifiedHumanHand],
    device: torch.device,
) -> dict[str, Any]:
    """Replay hands cleanly into Belief (seat-0 live POV) + Human Play (all human seats) batches.

    Extracts BOTH v3 (`dense_208`, `sparse_106`, `tactical_24`) AND V4 (`V4TeacherInputs`,
    `trick_rel_sparse`) features with exact zero pass-leakage!
    """
    N = len(hands)
    clean_hands = [h.clean for h in hands]
    state, play_cards, _, _ = build_playok_batch_state(clean_hands, device, rules_id=3)
    tb = _EnvTables.get(device)
    hold_mask = state.pass_dir == 3

    is_locked_hand = torch.tensor([h.source_kind != "spectator" for h in hands], device=device, dtype=torch.bool)
    has_exact_s0 = torch.tensor([h.has_exact_s0_pass for h in hands], device=device, dtype=torch.bool)
    seat_is_human = torch.tensor([list(h.seat_is_human) for h in hands], device=device, dtype=torch.bool)
    seat_ratings = torch.tensor(
        [[-1 if r is None else int(r) for r in h.seat_ratings] for h in hands],
        device=device,
        dtype=torch.long,
    )
    # Per-hand max opponent rating for Belief high-Elo slicing
    hand_max_elo = seat_ratings.max(dim=1).values

    # Belief accumulators (seat-0 POV on live_bot hands, and seat-0 POV on spectated hands with exact_pk=hold)
    b_dense, b_sparse, b_tac, b_trsp, b_v4 = [], [], [], [], []
    b_owner, b_dom, b_trick, b_qs_active, b_moon_threat, b_max_elo, b_hidx, b_is_locked = (
        [], [], [], [], [], [], [], []
    )
    # True opponent card counts per suit [N_b, 3, 4] for Void Accuracy!
    b_true_opp_suit_cnt = []

    # Play accumulators (all real human seats, non-forced legal >= 2)
    p_dense, p_sparse, p_tac, p_trsp, p_v4 = [], [], [], [], []
    p_legal, p_act, p_trick, p_qs_active, p_moon_threat, p_elo, p_hidx, p_is_locked = (
        [], [], [], [], [], [], [], []
    )

    for ply in range(48):  # tricks 0..11 (trick 12 has 0 free belief cards & 1 forced legal card)
        ti = ply // 4
        actor = state.current_actor
        act = play_cards[:, ply]
        legal = legal_mask_gpu(state)
        if not legal[state.b_idx, act].all():
            raise RuntimeError(f"Legality invariant failed at ply={ply}")

        # Tactical flags BEFORE playing current card
        qs_active = ~state.played_bool[:, QS_INDEX]
        # Moon threat: exactly one player has taken points so far, and has >= 10 pts (or >= 5 hearts)
        hp = state.hand_points  # [N, 4]
        n_nonzero = (hp > 0).sum(dim=1)
        max_pts = hp.max(dim=1).values
        moon_threat = (n_nonzero == 1) & (max_pts >= 10)

        d_k, s_k, tac_k, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        d_u, s_u, tac_u, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=False, in_known=False)
        t_k, _ = extract_v4_teacher_inputs_from_state(
            state, seat=None, legal_mask=legal, tactical_24=tac_k, out_known=True, in_known=True
        )
        t_u, _ = extract_v4_teacher_inputs_from_state(
            state, seat=None, legal_mask=legal, tactical_24=tac_u, out_known=False, in_known=False
        )
        tr_sp_all = extract_trick_rel_sparse_from_history(
            t_k.hist_card, t_k.hist_actor, t_k.hist_trick, t_k.hist_pos, t_k.hist_flags, t_k.hist_valid
        )

        exact_pk = hold_mask | ((actor == 0) & has_exact_s0)
        m1 = exact_pk.unsqueeze(1)
        m2 = exact_pk.unsqueeze(1).unsqueeze(2)
        d_cur = torch.where(m1, d_k, d_u)
        s_cur = torch.where(m1, s_k, s_u)
        tac_cur = torch.where(m2, tac_k, tac_u)
        t_cur = V4TeacherInputs(
            card_bin=torch.where(m2, t_k.card_bin, t_u.card_bin),
            domain_mask=torch.where(m2, t_k.domain_mask, t_u.domain_mask),
            card_played_actor=t_k.card_played_actor,
            card_played_trick=t_k.card_played_trick,
            card_played_pos=t_k.card_played_pos,
            hist_card=t_k.hist_card,
            hist_actor=t_k.hist_actor,
            hist_trick=t_k.hist_trick,
            hist_pos=t_k.hist_pos,
            hist_flags=t_k.hist_flags,
            hist_valid=t_k.hist_valid,
            global_feats=torch.where(m1, t_k.global_feats, t_u.global_feats),
            score_ctx=t_k.score_ctx,
            legal_mask=t_k.legal_mask,
            tactical_24=tac_cur,
            base_u=None,
        )

        # --- Belief rows: Seat-0 turn (exact live POV for bot hands; Seat-0 POV for spectated) ---
        m_s0 = actor == 0
        if m_s0.any():
            idx = m_s0.nonzero(as_tuple=False).ravel()
            my_hand = state.hands[idx, 0]
            unseen = (~my_hand) & (~state.played_bool[idx])
            own = torch.where(unseen, state.card_owner_abs[idx] - 1, -1).to(torch.int8)
            c_sp = s_cur[idx, :52]
            is_dom = (c_sp >= 208) & (c_sp < 572)
            dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)

            # True remaining unseen card count per (opp_rel in 0..2, suit in 0..3)
            own_4x13 = own.view(-1, 4, 13)
            opp_suit_cnt = torch.stack(
                [(own_4x13 == j).sum(dim=2) for j in range(3)], dim=1
            ).to(torch.uint8)  # [M, 3, 4]

            b_dense.append(d_cur[idx].float())
            b_sparse.append(s_cur[idx].long())
            b_tac.append(tac_cur[idx].float())
            b_trsp.append(tr_sp_all[idx].long())
            b_v4.append(slice_v4_inputs(t_cur, idx))
            b_owner.append(own)
            b_dom.append(dom_u8)
            b_true_opp_suit_cnt.append(opp_suit_cnt)
            b_trick.append(torch.full((idx.numel(),), ti, device=device, dtype=torch.long))
            b_qs_active.append(qs_active[idx])
            b_moon_threat.append(moon_threat[idx])
            b_max_elo.append(hand_max_elo[idx])
            b_hidx.append(idx)
            b_is_locked.append(is_locked_hand[idx])

        # --- Real Human Play rows (non-forced legal >= 2) ---
        m_hum_nf = seat_is_human[state.b_idx, actor] & (legal.sum(dim=1) >= 2)
        if m_hum_nf.any():
            idx = m_hum_nf.nonzero(as_tuple=False).ravel()
            p_dense.append(d_cur[idx].float())
            p_sparse.append(s_cur[idx].long())
            p_tac.append(tac_cur[idx].float())
            p_trsp.append(tr_sp_all[idx].long())
            p_v4.append(slice_v4_inputs(t_cur, idx))
            p_legal.append(legal[idx])
            p_act.append(act[idx].long())
            p_trick.append(torch.full((idx.numel(),), ti, device=device, dtype=torch.long))
            p_qs_active.append(qs_active[idx])
            p_moon_threat.append(moon_threat[idx])
            p_elo.append(seat_ratings[idx, actor[idx]])
            p_hidx.append(idx)
            p_is_locked.append(is_locked_hand[idx])

        step_gpu(state, act)

    return {
        "n_hands": N,
        "belief": {
            "dense_208": torch.cat(b_dense, dim=0),
            "sparse_106": torch.cat(b_sparse, dim=0),
            "tactical_24": torch.cat(b_tac, dim=0),
            "trick_rel_sparse": torch.cat(b_trsp, dim=0),
            "v4_in": concat_v4_inputs(b_v4),
            "owner": torch.cat(b_owner, dim=0),
            "dom_mask": torch.cat(b_dom, dim=0),
            "true_opp_suit_cnt": torch.cat(b_true_opp_suit_cnt, dim=0),
            "trick": torch.cat(b_trick, dim=0),
            "qs_active": torch.cat(b_qs_active, dim=0),
            "moon_threat": torch.cat(b_moon_threat, dim=0),
            "max_elo": torch.cat(b_max_elo, dim=0),
            "hand_idx": torch.cat(b_hidx, dim=0),
            "is_locked": torch.cat(b_is_locked, dim=0),
        },
        "play": {
            "dense_208": torch.cat(p_dense, dim=0),
            "sparse_106": torch.cat(p_sparse, dim=0),
            "tactical_24": torch.cat(p_tac, dim=0),
            "trick_rel_sparse": torch.cat(p_trsp, dim=0),
            "v4_in": concat_v4_inputs(p_v4),
            "legal_mask": torch.cat(p_legal, dim=0),
            "action": torch.cat(p_act, dim=0),
            "trick": torch.cat(p_trick, dim=0),
            "qs_active": torch.cat(p_qs_active, dim=0),
            "moon_threat": torch.cat(p_moon_threat, dim=0),
            "elo": torch.cat(p_elo, dim=0),
            "hand_idx": torch.cat(p_hidx, dim=0),
            "is_locked": torch.cat(p_is_locked, dim=0),
        },
    }


# ---------------------------------------------------------------------------
# 3. Metric Computation (Belief CE, Q♠ Brier, Void Acc, Play Top-1/2/3/NLL, Pass)
# ---------------------------------------------------------------------------


def _belief_slice_metrics(
    dp_nll_sum: torch.Tensor,
    sk_nll_sum: torch.Tensor,
    n_free: torch.Tensor,
    qs_brier: torch.Tensor,
    qs_free: torch.Tensor,
    void_correct_sum: torch.Tensor,
    void_brier_sum: torch.Tensor,
    void_uncertain_cnt: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int | None]:
    n_rows = int(mask.sum().item())
    if n_rows == 0:
        return {
            "belief_ce_dp": None,
            "belief_ce_sk": None,
            "qs_brier": None,
            "qs_n": 0,
            "void_acc": None,
            "void_brier": None,
            "void_n": 0,
            "n_states": 0,
            "n_free_cards": 0,
        }
    nf = float(n_free[mask].sum().item())
    dp_ce = float(dp_nll_sum[mask].sum().item() / nf) if nf > 0 else None
    sk_ce = float(sk_nll_sum[mask].sum().item() / nf) if nf > 0 else None

    qm = mask & qs_free
    qn = int(qm.sum().item())
    qb = float(qs_brier[qm].mean().item()) if qn > 0 else None

    vn = int(void_uncertain_cnt[mask].sum().item())
    va = float(void_correct_sum[mask].sum().item() / vn) if vn > 0 else None
    vb = float(void_brier_sum[mask].sum().item() / vn) if vn > 0 else None
    return {
        "belief_ce_dp": dp_ce,
        "belief_ce_sk": sk_ce,
        "qs_brier": qb,
        "qs_n": qn,
        "void_acc": va,
        "void_brier": vb,
        "void_n": vn,
        "n_states": n_rows,
        "n_free_cards": int(nf),
    }


@torch.no_grad()
def evaluate_belief_logits(logits_in: torch.Tensor, bdat: dict[str, Any]) -> dict[str, Any]:
    """Compute exact DP Belief CE, Sinkhorn NLL/c, Q♠ Brier, & Void Accuracy across all slices."""
    own = bdat["owner"]
    dom = bdat["dom_mask"]
    M = int(own.shape[0])
    logits_156 = logits_in.float().reshape(M, 156)
    logits_3 = logits_156.view(M, 52, 3)

    dom_l = dom.long()
    allowed = torch.stack([(dom_l & 1) != 0, (dom_l & 2) != 0, (dom_l & 4) != 0], dim=2)
    free = (own >= 0) & (allowed.sum(dim=2) >= 2)
    n_free = free.sum(dim=1).float()
    own_s = own.long().clamp(0, 2)

    # 1. Exact capacity-constrained Gibbs DP (exact match to Rust neural_belief.rs & playok_wild_eval.py)
    _, dp_info = exact_dp_belief_loss_gpu(logits_156, own, dom)
    dp_marg = dp_info["marginals"]  # [M, 52, 3]
    dp_logz = dp_info["logz"]       # [M]
    truth_sum = (logits_3.gather(2, own_s.unsqueeze(2)).squeeze(2) * free.float()).sum(dim=1)
    dp_nll_sum = dp_logz - truth_sum

    # 2. Sinkhorn capacity-calibrated marginal NLL/card
    _, sk_info = sinkhorn_belief_loss_gpu(logits_156, own, dom, diagnostics=True)
    sk_marg = sk_info["marginals"]
    sk_p_true = sk_marg.gather(2, own_s.unsqueeze(2)).squeeze(2).clamp_min(1e-12)
    sk_nll_sum = (-torch.log(sk_p_true) * free.float()).sum(dim=1)

    # 3. Exact Q♠ Brier on ambiguous Q♠-free seats (using exact DP marginals)
    qs_free = free[:, QS_INDEX]
    qs_p = dp_marg[:, QS_INDEX, :]  # [M, 3]
    qs_y = F.one_hot(own_s[:, QS_INDEX], num_classes=3).float()
    qs_brier = ((qs_p - qs_y) ** 2).sum(dim=1)

    # 4. Void Accuracy & Brier on uncertain (opp j in 0..2, suit s in 0..3) pairs using DP marginals
    probs = dp_marg * allowed.float()
    unseen = own >= 0  # [M, 52]
    unseen_4x13 = unseen.view(M, 4, 13)
    allow_4x13x3 = (allowed & unseen.unsqueeze(2)).view(M, 4, 13, 3)  # [M, 4, 13, 3]
    probs_4x13x3 = (probs * unseen.unsqueeze(2).float()).view(M, 4, 13, 3)  # [M, 4, 13, 3]

    # Opponent j is NOT already known-void in suit s iff allow_cnt > 0
    # AND opponent j is NOT already forced to hold a card of suit s (i.e. no card with only j allowed)
    n_allowed_per_card = allow_4x13x3.sum(dim=3, keepdim=True)  # [M, 4, 13, 1]
    forced_j = allow_4x13x3 & (n_allowed_per_card == 1)
    can_hold_j = allow_4x13x3.any(dim=2)  # [M, 4, 3]
    must_hold_j = forced_j.any(dim=2)     # [M, 4, 3]
    uncertain_void = can_hold_j & (~must_hold_j)  # [M, 4, 3]

    # P(void in suit s for opp j) = prod_{c in unseen(s)} (1 - p[c, j])
    log_not_j = torch.log((1.0 - probs_4x13x3).clamp(min=1e-7))
    p_void_4x3 = torch.exp((log_not_j * unseen_4x13.unsqueeze(3).float()).sum(dim=2))  # [M, 4, 3]
    p_void = p_void_4x3.transpose(1, 2)  # [M, 3, 4]
    unc_m = uncertain_void.transpose(1, 2)  # [M, 3, 4]
    true_void = (bdat["true_opp_suit_cnt"] == 0).float()  # [M, 3, 4]

    void_correct = ((p_void >= 0.5).float() == true_void).float() * unc_m.float()
    void_brier = ((p_void - true_void) ** 2) * unc_m.float()
    void_correct_sum = void_correct.sum(dim=(1, 2))
    void_brier_sum = void_brier.sum(dim=(1, 2))
    void_unc_cnt = unc_m.sum(dim=(1, 2))

    # Build standard slices (locked val overall + breakdowns; plus extra >=1700 if present)
    locked = bdat["is_locked"]
    tr = bdat["trick"]
    elo = bdat["max_elo"]
    slices_def = [
        ("overall_locked", locked),
        ("t0_3", locked & (tr <= 3)),
        ("t4_8", locked & (tr >= 4) & (tr <= 8)),
        ("t9_12", locked & (tr >= 9)),
        ("elo_ge_1700", elo >= 1700),  # spans locked + optional unseen >=1700 spectated hands
        ("elo_lt_1700", locked & (elo >= 0) & (elo < 1700)),
        ("elo_ge_1400", locked & (elo >= 1400)),
        ("qs_active", locked & bdat["qs_active"]),
        ("moon_threat", locked & bdat["moon_threat"]),
    ]
    return {
        name: _belief_slice_metrics(
            dp_nll_sum, sk_nll_sum, n_free, qs_brier, qs_free,
            void_correct_sum, void_brier_sum, void_unc_cnt, mask,
        )
        for name, mask in slices_def
    }


def _play_slice_metrics(
    top1: torch.Tensor,
    top2: torch.Tensor,
    top3: torch.Tensor,
    nll: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int | None]:
    n = int(mask.sum().item())
    if n == 0:
        return {"top1": None, "top2": None, "top3": None, "nll": None, "ppl": None, "n": 0}
    mean_nll = float(nll[mask].mean().item())
    return {
        "top1": float(top1[mask].mean().item()),
        "top2": float(top2[mask].mean().item()),
        "top3": float(top3[mask].mean().item()),
        "nll": mean_nll,
        "ppl": float(math.exp(min(mean_nll, 20.0))),
        "n": n,
    }


@torch.no_grad()
def evaluate_play_logits(logits_52: torch.Tensor, pdat: dict[str, Any]) -> dict[str, Any]:
    """Compute Play Top-1 / Top-2 / Top-3 / NLL / PPL on non-forced plays across all slices."""
    legal = pdat["legal_mask"]
    act = pdat["action"]
    masked = logits_52.float().masked_fill(~legal, -1e9)
    logp = F.log_softmax(masked, dim=1)
    nll = -logp.gather(1, act.unsqueeze(1)).squeeze(1)
    top1 = (masked.argmax(dim=1) == act).float()
    top2 = (masked.topk(2, dim=1).indices == act.unsqueeze(1)).any(dim=1).float()
    top3 = (masked.topk(3, dim=1).indices == act.unsqueeze(1)).any(dim=1).float()

    locked = pdat["is_locked"]
    tr = pdat["trick"]
    elo = pdat["elo"]
    slices_def = [
        ("overall_locked", locked),
        ("t0_3", locked & (tr <= 3)),
        ("t4_8", locked & (tr >= 4) & (tr <= 8)),
        ("t9_12", locked & (tr >= 9)),
        ("elo_ge_1700", elo >= 1700),
        ("elo_lt_1700", locked & (elo >= 0) & (elo < 1700)),
        ("elo_ge_1400", locked & (elo >= 1400)),
        ("qs_active", locked & pdat["qs_active"]),
        ("moon_threat", locked & pdat["moon_threat"]),
    ]
    return {name: _play_slice_metrics(top1, top2, top3, nll, mask) for name, mask in slices_def}


def _spade_guard_metrics(
    init_hands_13: np.ndarray,
    chosen_3: np.ndarray,
) -> dict[str, float]:
    """Compute Q♠ and A♠/K♠ guard-stripping rates from `[N, 13]` dealt hands & `[N, 3]` passes."""
    n = len(chosen_3)
    if n == 0:
        return {}
    has_qs_init = np.any(init_hands_13 == 36, axis=1)
    passed_qs = np.any(chosen_3 == 36, axis=1)
    has_as_init = np.any(init_hands_13 == 38, axis=1)
    has_ks_init = np.any(init_hands_13 == 37, axis=1)
    has_aks_init = has_as_init | has_ks_init
    passed_aks_cnt = (chosen_3 == 37).sum(axis=1) + (chosen_3 == 38).sum(axis=1)
    passed_aks = passed_aks_cnt > 0

    low_s_init = ((init_hands_13 >= 26) & (init_hands_13 <= 35)).sum(axis=1)
    low_s_passed = ((chosen_3 >= 26) & (chosen_3 <= 35)).sum(axis=1)
    low_s_kept = low_s_init - low_s_passed

    # Exact PassDir=Right guard-strip spot: dealt A♠/K♠ (without Q♠) and <=2 low spades,
    # yet stripped A♠/K♠ (leaving <=2 low spades exposed if Q♠ arrives from Left!).
    risky_aks_hand = has_aks_init & (~has_qs_init) & (low_s_init <= 2)
    stripped_risky = risky_aks_hand & passed_aks & (low_s_kept <= 2)

    return {
        "qs_pass_given_held": float(passed_qs[has_qs_init].mean()) if has_qs_init.any() else 0.0,
        "aks_cards_per_hand": float(passed_aks_cnt.mean()),
        "aks_pass_given_held": float(passed_aks[has_aks_init].mean()) if has_aks_init.any() else 0.0,
        "aks_strip_le2_low_cond": float(stripped_risky[risky_aks_hand].mean()) if risky_aks_hand.any() else 0.0,
        "aks_strip_le2_low_all": float(stripped_risky.mean()),
        "avg_kept_low_spades": float(low_s_kept.mean()),
    }


@torch.no_grad()
def evaluate_pass_model(
    pass_net: nn.Module,
    rules_id: int,
    val_pass_samples: list[HumanPassSample],
    device: torch.device,
    sim_deals: int = 1200,
) -> dict[str, Any]:
    """Evaluate a PassNet `.ihbn` against real PlayOK locked-val human passes & live gm-ultra,
    including per-PassDir (`left`/`right`/`across`) and A♠/K♠ guard-stripping metrics.
    """
    tb = _EnvTables.get(device)
    gen = torch.Generator(device=device).manual_seed(2026)
    pre_hands, _, mscores = deal_hands_gpu(sim_deals, device, rules_id=3, target_score=75, generator=gen)
    pdir = torch.arange(sim_deals, device=device, dtype=torch.long) % 3

    pnet_triples = []
    pnet_inits = []
    pnet_dirs = []
    for seat in range(4):
        h52, g54, hc13 = encode_pass_obs_gpu(pre_hands, seat, pdir, mscores, target_score=75, rules_id=rules_id)
        scores_286 = pass_net(h52, g54, hc13, pdir)
        best_t = scores_286.argmax(dim=1)
        chosen_cards = hc13.gather(1, tb.triples[best_t])
        pnet_triples.append(chosen_cards.cpu().numpy())
        pnet_inits.append(hc13.cpu().numpy())
        pnet_dirs.append(pdir.cpu().numpy())
    sim_arr = np.concatenate(pnet_triples, axis=0)
    sim_inits = np.concatenate(pnet_inits, axis=0)
    sim_dirs = np.concatenate(pnet_dirs, axis=0)
    sim_stats = summarize_pass_triples(sim_arr)
    sim_stats.update(_spade_guard_metrics(sim_inits, sim_arr))

    real_triples = np.array([s.received for s in val_pass_samples], dtype=np.int64)
    real_stats = summarize_pass_triples(real_triples) if len(real_triples) else {}

    gap_keys = (
        "qs_pass_rate", "as_pass_rate", "ks_pass_rate", "2c_pass_rate",
        "same_suit_3_rate", "share_clubs", "share_diamonds", "share_spades", "share_hearts",
    )
    l1_gap = (
        float(np.mean([abs(real_stats[k] - sim_stats[k]) for k in gap_keys]))
        if real_stats
        else None
    )

    # Exact 3/3 match & overlap vs live gm-ultra passed_out on locked val hands (overall + per dir)
    valid_s0 = [
        s for s in val_pass_samples
        if s.initial_hand_s0 is not None and s.passed_out is not None and len(s.initial_hand_s0) == 13
    ]
    exact3 = None
    mean_ov = None
    s0_ovs_by_dir: dict[int, list[int]] = {0: [], 1: [], 2: []}
    if valid_s0:
        B = len(valid_s0)
        pre_s0 = torch.zeros((B, 4, 52), device=device, dtype=torch.bool)
        for i, s in enumerate(valid_s0):
            pre_s0[i, 0, list(s.initial_hand_s0)] = True
        pdir_s0 = torch.tensor([s.pass_dir for s in valid_s0], device=device, dtype=torch.long)
        mscores_s0 = torch.zeros((B, 4), device=device, dtype=torch.long)
        h52, g54, hc13 = encode_pass_obs_gpu(pre_s0, 0, pdir_s0, mscores_s0, target_score=75, rules_id=rules_id)
        best_t = pass_net(h52, g54, hc13, pdir_s0).argmax(dim=1)
        pred_cards = hc13.gather(1, tb.triples[best_t]).cpu().numpy()
        ovs = [len(set(pred_cards[i].tolist()) & set(valid_s0[i].passed_out)) for i in range(B)]
        exact3 = float(np.mean([o == 3 for o in ovs]))
        mean_ov = float(np.mean(ovs))
        for i, s in enumerate(valid_s0):
            if s.pass_dir in s0_ovs_by_dir:
                s0_ovs_by_dir[s.pass_dir].append(ovs[i])

    # Per-PassDir breakdown (0=left, 1=right, 2=across)
    dir_names = {0: "left", 1: "right", 2: "across"}
    by_pass_dir: dict[str, dict[str, Any]] = {}
    for d_idx, d_name in dir_names.items():
        m = sim_dirs == d_idx
        d_sim = summarize_pass_triples(sim_arr[m])
        d_sim.update(_spade_guard_metrics(sim_inits[m], sim_arr[m]))
        d_real_list = [s.received for s in val_pass_samples if s.pass_dir == d_idx]
        d_real = (
            summarize_pass_triples(np.array(d_real_list, dtype=np.int64))
            if d_real_list
            else {}
        )
        d_l1 = (
            float(np.mean([abs(d_real[k] - d_sim[k]) for k in gap_keys]))
            if d_real
            else None
        )
        d_ovs = s0_ovs_by_dir[d_idx]
        by_pass_dir[d_name] = {
            "n_sim": int(m.sum()),
            "n_val_real": len(d_real_list),
            "n_s0_compare": len(d_ovs),
            "exact3_vs_gmultra": float(np.mean([o == 3 for o in d_ovs])) if d_ovs else None,
            "mean_overlap_vs_gmultra": float(np.mean(d_ovs)) if d_ovs else None,
            "l1_gap_vs_real_humans": d_l1,
            "sim_stats": d_sim,
            "real_val_stats": d_real,
        }

    return {
        "n_val_passes": len(val_pass_samples),
        "n_s0_compare": len(valid_s0),
        "exact3_vs_gmultra": exact3,
        "mean_overlap_vs_gmultra": mean_ov,
        "l1_gap_vs_real_humans": l1_gap,
        "sim_stats": sim_stats,
        "real_val_stats": real_stats,
        "by_pass_dir": by_pass_dir,
    }


@torch.no_grad()
def _forward_teacher_batched(
    teacher: nn.Module,
    v4_in: V4TeacherInputs,
    *,
    policy_only: bool,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    N = int(v4_in.card_bin.shape[0])
    pols = []
    bels = []
    for s in range(0, N, batch_size):
        idx = torch.arange(s, min(N, s + batch_size), device=v4_in.card_bin.device)
        sub = slice_v4_inputs(v4_in, idx)
        out = normalize_v4_output(teacher(sub, policy_only=policy_only))
        pols.append(out.policy_logits.float())
        if not policy_only and out.belief_logits is not None:
            bels.append(out.belief_logits.float())
    pol_all = torch.cat(pols, dim=0)
    bel_all = torch.cat(bels, dim=0) if bels else None
    return pol_all, bel_all


@torch.no_grad()
def evaluate_model_bundle(
    bundle: LoadedModelBundle,
    traj: dict[str, Any],
    val_pass_samples: list[HumanPassSample],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    t0 = time.time()
    bdat = traj["belief"]
    pdat = traj["play"]
    res: dict[str, Any] = {
        "name": bundle.name,
        "kinds": bundle.kind_tags,
        "sources": bundle.sources,
        "belief": None,
        "play": None,
        "pass": None,
    }

    # 1. Belief evaluation
    if bundle.v4_teacher is not None:
        _, bel_l = _forward_teacher_batched(bundle.v4_teacher, bdat["v4_in"], policy_only=False, batch_size=batch_size)
        if bel_l is not None:
            res["belief"] = evaluate_belief_logits(bel_l, bdat)
    elif bundle.v4_student is not None and bundle.v4_student.belief is not None:
        sp = sparse_for_rules_id(bdat["sparse_106"], bundle.v4_student_rid, 3)
        out = bundle.v4_student(
            bdat["dense_208"], sp, bdat["tactical_24"],
            trick_rel_sparse=bdat["trick_rel_sparse"],
            score_ctx=bdat["v4_in"].score_ctx,
            policy_only=False,
        )
        if out.belief_logits is not None:
            res["belief"] = evaluate_belief_logits(out.belief_logits.float(), bdat)
    elif bundle.belief_v3 is not None:
        sp = sparse_for_rules_id(bdat["sparse_106"], bundle.belief_v3_rid, 3)
        bel_l = bundle.belief_v3(bdat["dense_208"], sp)
        res["belief"] = evaluate_belief_logits(bel_l.float(), bdat)

    # 2. Play evaluation
    if bundle.v4_teacher is not None:
        pol_l, _ = _forward_teacher_batched(bundle.v4_teacher, pdat["v4_in"], policy_only=True, batch_size=batch_size)
        res["play"] = evaluate_play_logits(pol_l, pdat)
    elif bundle.v4_student is not None:
        sp = sparse_for_rules_id(pdat["sparse_106"], bundle.v4_student_rid, 3)
        out = bundle.v4_student(
            pdat["dense_208"], sp, pdat["tactical_24"],
            trick_rel_sparse=pdat["trick_rel_sparse"],
            policy_only=True,
        )
        res["play"] = evaluate_play_logits(out.policy_logits.float(), pdat)
    elif bundle.play_v3 is not None:
        sp = sparse_for_rules_id(pdat["sparse_106"], bundle.play_v3_rid, 3)
        pol_l, _ = bundle.play_v3(pdat["dense_208"], sp, pdat["tactical_24"], policy_only=True)
        res["play"] = evaluate_play_logits(pol_l.float(), pdat)

    # 3. Pass evaluation
    if bundle.pass_v3 is not None:
        res["pass"] = evaluate_pass_model(bundle.pass_v3, bundle.pass_v3_rid, val_pass_samples, device)

    res["elapsed_sec"] = round(time.time() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# 4. Crisp Markdown Formatter
# ---------------------------------------------------------------------------


def _fmt_f(v: float | None, dec: int = 4) -> str:
    return "-" if v is None else f"{v:.{dec}f}"


def _fmt_pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.2f}%"


def render_markdown_report(dataset_info: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# IronHeart PlayOK Wild Benchmark v4 (Zero-Leakage Locked Val)")
    lines.append("")
    lines.append(
        f"- **Locked Val Split**: `{dataset_info['n_locked_val_loaded']}` hands "
        f"(`sha256_12={dataset_info['eval_uids_sha256_12']}`, `train_val_overlap={dataset_info['train_val_overlap']}` "
        f"checked against `{dataset_info['n_train_uids_checked']}` train UIDs)"
    )
    if dataset_info["n_extra_unseen_high_elo_hands"] > 0:
        lines.append(
            f"- **Extra Unseen High-Elo (>=1700) Spectated Hands**: "
            f"`{dataset_info['n_extra_unseen_high_elo_hands']}` hands (0 train overlap)"
        )
    lines.append("")

    # Table 1: Overall Summary
    lines.append("## 1. Overall Locked-Val Summary (`114` Hands)")
    lines.append("")
    lines.append(
        "| Model | Format | Belief CE (DP) | Sk NLL/c | Q♠ Brier | Void Acc | Void Brier | "
        "Play Top-1 | Play Top-3 | Play NLL | PPL | Time |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        b = (r["belief"] or {}).get("overall_locked", {})
        p = (r["play"] or {}).get("overall_locked", {})
        fmt_s = ", ".join(r["kinds"])
        lines.append(
            f"| `{r['name']}` | {fmt_s} | {_fmt_f(b.get('belief_ce_dp'))} | {_fmt_f(b.get('belief_ce_sk'))} | "
            f"{_fmt_f(b.get('qs_brier'))} | {_fmt_pct(b.get('void_acc'))} | {_fmt_f(b.get('void_brier'))} | "
            f"{_fmt_pct(p.get('top1'))} | {_fmt_pct(p.get('top3'))} | {_fmt_f(p.get('nll'))} | "
            f"{_fmt_f(p.get('ppl'), 3)} | {r['elapsed_sec']:.2f}s |"
        )
    lines.append("")

    # Table 2: Belief Slice Breakdown
    bel_models = [r for r in results if r["belief"] is not None]
    if bel_models:
        lines.append("## 2. Belief Breakdown (Phase / Elo / Tactical Spots)")
        lines.append("")
        lines.append(
            "| Model | Slice | States | Belief CE (DP) | Q♠ Brier (N) | Void Acc (N) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in bel_models:
            for sname in ("overall_locked", "t0_3", "t4_8", "t9_12", "elo_ge_1700", "elo_ge_1400", "elo_lt_1700", "qs_active", "moon_threat"):
                m = r["belief"][sname]
                lines.append(
                    f"| `{r['name']}` | `{sname}` | {m['n_states']} | {_fmt_f(m['belief_ce_dp'])} | "
                    f"{_fmt_f(m['qs_brier'])} ({m['qs_n']}) | {_fmt_pct(m['void_acc'])} ({m['void_n']}) |"
                )
        lines.append("")

    # Table 3: Play Slice Breakdown
    play_models = [r for r in results if r["play"] is not None]
    if play_models:
        lines.append("## 3. Human Play Breakdown (Non-Forced Legal>=2: Phase / Elo / Tactical)")
        lines.append("")
        lines.append("| Model | Slice | N | Top-1 | Top-2 | Top-3 | Play NLL | PPL |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in play_models:
            for sname in ("overall_locked", "t0_3", "t4_8", "t9_12", "elo_ge_1700", "elo_ge_1400", "elo_lt_1700", "qs_active", "moon_threat"):
                m = r["play"][sname]
                lines.append(
                    f"| `{r['name']}` | `{sname}` | {m['n']} | {_fmt_pct(m['top1'])} | "
                    f"{_fmt_pct(m['top2'])} | {_fmt_pct(m['top3'])} | {_fmt_f(m['nll'])} | {_fmt_f(m['ppl'], 3)} |"
                )
        lines.append("")

    # Table 4: Pass Models
    pass_models = [r for r in results if r["pass"] is not None]
    if pass_models:
        lines.append("## 4. Pass Model Evaluation (vs Locked-Val Real Humans & Live gm-ultra)")
        lines.append("")
        lines.append(
            "| Model | Val Passes | Exact 3/3 vs gm-u | Overlap/3 vs gm-u | L1 Gap vs Humans | "
            "Q♠% | A♠/K♠% | 2♣% | 3-Same-Suit% |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        ref_real = pass_models[0]["pass"].get("real_val_stats", {})
        if ref_real:
            lines.append(
                f"| *Real PlayOK Humans (val)* | {ref_real.get('n', 0)} | - | - | 0.0000 | "
                f"{_fmt_pct(ref_real.get('qs_pass_rate'))} | {_fmt_pct(ref_real.get('ak_spades_rate'))} | "
                f"{_fmt_pct(ref_real.get('2c_pass_rate'))} | {_fmt_pct(ref_real.get('same_suit_3_rate'))} |"
            )
        for r in pass_models:
            pm = r["pass"]
            ss = pm["sim_stats"]
            lines.append(
                f"| `{r['name']}` | {pm['n_val_passes']} | {_fmt_pct(pm['exact3_vs_gmultra'])} | "
                f"{_fmt_f(pm['mean_overlap_vs_gmultra'], 2)} | {_fmt_f(pm['l1_gap_vs_real_humans'])} | "
                f"{_fmt_pct(ss.get('qs_pass_rate'))} | {_fmt_pct(ss.get('ak_spades_rate'))} | "
                f"{_fmt_pct(ss.get('2c_pass_rate'))} | {_fmt_pct(ss.get('same_suit_3_rate'))} |"
            )
        lines.append("")

        # Table 4b: Per-PassDir & A♠/K♠ Guard-Stripping Breakdown
        lines.append("### 4b. Pass Breakdown by `PassDir` & `A♠/K♠` Guard-Stripping")
        lines.append("")
        lines.append(
            "| Model | PassDir | Exact 3/3 | Ov/3 | L1 Gap | Q♠|held | A♠/K♠ /h | Strip A♠/K♠ (<=2 low♠) | Avg Kept Low♠ |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in pass_models:
            by_d = r["pass"].get("by_pass_dir") or {}
            for d_name in ("left", "right", "across"):
                dm = by_d.get(d_name)
                if not dm:
                    continue
                ds = dm["sim_stats"]
                lines.append(
                    f"| `{r['name']}` | `{d_name}` | {_fmt_pct(dm.get('exact3_vs_gmultra'))} | "
                    f"{_fmt_f(dm.get('mean_overlap_vs_gmultra'), 2)} | {_fmt_f(dm.get('l1_gap_vs_real_humans'))} | "
                    f"{_fmt_pct(ds.get('qs_pass_given_held'))} | {_fmt_f(ds.get('aks_cards_per_hand'), 3)} | "
                    f"{_fmt_pct(ds.get('aks_strip_le2_low_cond'))} | {_fmt_f(ds.get('avg_kept_low_spades'), 2)} |"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def _default_model_specs() -> list[str]:
    specs: list[str] = []
    # Shipped v10/v11 baseline (support both models/v10_*.ihbn and models/*.ihbn)
    b_p = REPO_ROOT / "models" / "v10_belief.ihbn"
    if not b_p.is_file():
        b_p = REPO_ROOT / "models" / "belief.ihbn"
    pl_p = REPO_ROOT / "models" / "v10_play.ihbn"
    if not pl_p.is_file():
        pl_p = REPO_ROOT / "models" / "play.ihbn"
    pa_p = REPO_ROOT / "models" / "v10_pass.ihbn"
    if not pa_p.is_file():
        pa_p = REPO_ROOT / "models" / "pass.ihbn"
    parts = [str(p) for p in (b_p, pl_p, pa_p) if p.is_file()]
    if parts:
        specs.append("v10_v11_shipped=" + ",".join(parts))
    if DEFAULT_HP_V2.is_file():
        specs.append(f"hp_v2={DEFAULT_HP_V2}")
    pass_v12 = Path("/tmp/pass_v12_compat.ihbn")
    if pass_v12.is_file():
        specs.append(f"pass_v12_compat={pass_v12}")
    pass_v12_8d = Path("/tmp/pass_v12_v4_8desc.ihbn")
    if pass_v12_8d.is_file():
        specs.append(f"pass_v12_v4_8desc={pass_v12_8d}")
    return specs


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Zero-leakage PlayOK Wild Benchmark v4 for v10/v11/v12, IHBN v4 Layout A/B, & .pt checkpoints"
    )
    ap.add_argument("--manifest", default=str(DEFAULT_LOCKED_VAL_MANIFEST), help="Locked val UIDs manifest JSON")
    ap.add_argument("--input", default=str(DEFAULT_VAL_INPUT), help="Primary PlayOK JSONL containing locked val hands")
    ap.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN_JSONL), help="Train JSONL for hard 0-overlap assertion")
    ap.add_argument(
        "--extra-high-elo",
        default=str(DEFAULT_SPECTATED_JSONL),
        help="Optional spectated JSONL for unseen >=1700 Elo slice (strictly excluding train UIDs; '' to disable)",
    )
    ap.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Model spec `name=path1[,path2,...]` (supports .ihbn v2/v3/v4-A/v4-B/pass and .pt v4 checkpoints)",
    )
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--batch-size", type=int, default=256, help="Batch size for V4 Transformer inference")
    ap.add_argument("--out-json", default="", help="Optional output JSON report path")
    ap.add_argument("--out-md", default="", help="Optional output Markdown report path")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    model_specs = args.models if args.models else _default_model_specs()
    if not model_specs:
        raise RuntimeError("No models specified or discovered via default paths.")

    extra_p = Path(args.extra_high_elo) if args.extra_high_elo else None
    hands, val_pass_samples, dataset_info = load_locked_val_hands(
        manifest_path=Path(args.manifest),
        input_jsonl=Path(args.input),
        train_jsonl=Path(args.train_jsonl) if args.train_jsonl else None,
        extra_high_elo_jsonl=extra_p,
    )
    traj = build_eval_trajectories(hands, device=device)

    results = []
    for spec in model_specs:
        bundle = load_model_spec(spec, device=device)
        res = evaluate_model_bundle(bundle, traj, val_pass_samples, device=device, batch_size=args.batch_size)
        results.append(res)

    total_sec = round(time.time() - t0, 3)
    md = render_markdown_report(dataset_info, results)
    print(md)
    print(f"Total benchmark time: {total_sec:.2f}s (device={device})")

    payload = {
        "dataset_info": dataset_info,
        "total_sec": total_sec,
        "results": results,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {p}")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")
        print(f"Wrote Markdown report -> {p}")


if __name__ == "__main__":
    main()
