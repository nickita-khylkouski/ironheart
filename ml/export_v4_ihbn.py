#!/usr/bin/env python3
"""IronHeart V4 Teacher -> INT8 `.ihbn` Student Distillation & Export Pipeline.

Supports distilling any trained V4/v12 Teacher checkpoint (`best_v12.pt`) into BOTH:
  1. **Drop-in IHBN v3 (`--mode v3`):** Exports exact Rust-compatible `belief.ihbn`
     (`BeliefNetGPU` 64->192->128->156) and `play.ihbn` (`PlayNetGPU` v3 256->192->128)
     with Factorized Integer-TF32 QAT for instant drop-in verification in Rust & PlayOK wild eval!
  2. **Unified IHBN v4 (`--mode v4`):** Distills into `PlayNetV4Student` (11 INT8 descriptors:
     canonical bag + 2048-row trick-relation bag + 3-layer CReLU trunk + policy + 149-dim value +
     tactical + direct match-utility residual + unified belief head) and exports `play_v4.ihbn`
     (`ARCH_ID_PLAY_V4 = 0x0001_0005`), verified with round-trip CRC-32 & integer-reference parity!
  3. **Both (`--mode both`):** Distills & exports both v3 drop-ins and v4 unified student in one pass.
"""
from __future__ import annotations

import argparse
import binascii
import json
import math
import struct
import sys
import time
from contextlib import nullcontext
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
    TRICK_REL_BAG_ROWS,
    DistillationLossV4,
    DistillationLossWeights,
    PlayBeliefTransformerV4,
    PlayNetV4Student,
    V4ModelOutput,
    V4StudentConfig,
    V4TeacherConfig,
    V4TeacherInputs,
    compose_utility_residual,
    configure_h100_sdpa_for_short_seq,
    count_parameters,
    estimate_student_budget,
    extract_trick_rel_sparse_from_history,
    extract_v4_teacher_inputs_from_state,
    mask_belief_logits,
    mask_policy_logits,
)
from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig  # noqa: E402
from gpu_belief_dp import QS_INDEX, exact_dp_belief_loss_gpu, sinkhorn_belief_loss_gpu  # noqa: E402
from gpu_env import (  # noqa: E402
    PLAY_BAG_ROWS,
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_models import HEART_P_NP, BeliefNetGPU, PlayNetGPU, ValueLossGPU, crelu, frozen_ihbn  # noqa: E402
from gpu_utility import GPUUtilityTable  # noqa: E402
from human_meta import swap_cd_play_obs  # noqa: E402
from v12_online_train import (  # noqa: E402
    PlayOKV4Cache,
    V12Config,
    _IncrementalV4Tracker,
    _choose_passes_with_net,
    _exact_belief_metrics,
    build_selfplay_val_set,
    build_v12_model,
    load_strict_playok_splits,
    normalize_v4_output,
    sample_perturbed_human_passes,
    slice_v4_inputs,
    swap_cd_v4_inputs,
)


# ---------------------------------------------------------------------------
# 1. IHBN v4 Binary Container Writer, Reader, & Integer-Reference Forward
#    Layout A: PlayNetV4Student           (model_kind=2, arch_id=0x0001_0005, 10 or 11 descs)
#    Layout B: PlayBeliefTransformerV4    (model_kind=4, arch_id=0x0001_0006, >= 17 descs)
#    Layout C: SuitEquivariantAxialHybrid (model_kind=4, arch_id=0x0001_0007, >= 22 descs)
# ---------------------------------------------------------------------------

MODEL_KIND_PLAY_TRANSFORMER = 4
ARCH_ID_PLAY_V4_TRANSFORMER = 0x0001_0006
ARCH_ID_PLAY_V4C_AXIAL = 0x0001_0007
OP_RMSNORM = 3
OP_META_U32 = 4
OP_F32_TENSOR = 5


def _align16(x: int) -> int:
    return (x + 15) & ~15


def write_ihbn_v4(
    descriptors: list[dict[str, Any]],
    rules_id: int = 3,
    *,
    model_kind: int = ihbn_mod.MODEL_KIND_PLAY,
    arch_id: int = ARCH_ID_PLAY_V4,
) -> bytes:
    """Serialize IHBN v4 Layout A (`PlayNetV4Student`), Layout B (`PlayBeliefTransformerV4`),
    or Layout C (`SuitEquivariantAxialHybrid`) into 16B-aligned `.ihbn` bytes matching
    `src/ml/ihbn.rs` & `src/ml/v4_infer.rs` byte-for-byte.
    """
    n = len(descriptors)
    if arch_id == ARCH_ID_PLAY_V4:
        if model_kind != ihbn_mod.MODEL_KIND_PLAY or n not in (10, 11):
            raise ValueError(
                f"IHBN v4 Layout A expects kind={ihbn_mod.MODEL_KIND_PLAY}, arch={ARCH_ID_PLAY_V4:#x}, n in (10,11); "
                f"got kind={model_kind}, arch={arch_id:#x}, n={n}"
            )
    elif arch_id == ARCH_ID_PLAY_V4_TRANSFORMER:
        if model_kind != MODEL_KIND_PLAY_TRANSFORMER or n < 17:
            raise ValueError(
                f"IHBN v4 Layout B expects kind={MODEL_KIND_PLAY_TRANSFORMER}, arch={ARCH_ID_PLAY_V4_TRANSFORMER:#x}, n>=17; "
                f"got kind={model_kind}, arch={arch_id:#x}, n={n}"
            )
    elif arch_id == ARCH_ID_PLAY_V4C_AXIAL:
        if model_kind != MODEL_KIND_PLAY_TRANSFORMER or n < 22:
            raise ValueError(
                f"IHBN v4 Layout C expects kind={MODEL_KIND_PLAY_TRANSFORMER}, arch={ARCH_ID_PLAY_V4C_AXIAL:#x}, n>=22; "
                f"got kind={model_kind}, arch={arch_id:#x}, n={n}"
            )
    else:
        raise ValueError(f"Unsupported IHBN v4 arch_id={arch_id:#x}")

    cursor = ihbn_mod.HEADER_LEN + n * ihbn_mod.DESCRIPTOR_LEN
    payloads: list[tuple[int, bytes]] = []
    infos: list[tuple[int, int, int, int, int, int]] = []  # (rows, cols, qo, so, bo, qlen)

    for i, d in enumerate(descriptors):
        op = int(d["op"])
        if op in (ihbn_mod.OP_EMBED_BAG, ihbn_mod.OP_AFFINE):
            q = np.asarray(d["q"], dtype=np.int8)
            scales = np.asarray(d["scales"], dtype=np.float32).ravel()
            biases = np.asarray(d["biases"], dtype=np.float32).ravel()
            rows, cols = q.shape
            vec = cols if op == ihbn_mod.OP_EMBED_BAG else rows
            if scales.shape != (vec,) or biases.shape != (vec,):
                raise ValueError(f"descriptor {i}: scale/bias length must be {vec}")
            if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
                raise ValueError(f"descriptor {i}: scales must be positive finite")
            if not np.all(np.isfinite(biases)):
                raise ValueError(f"descriptor {i}: biases must be finite")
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
        elif op == OP_RMSNORM:
            eps = float(d["eps"])
            weight = np.asarray(d["weight"], dtype=np.float32).ravel()
            if not np.isfinite(eps) or eps <= 0.0:
                raise ValueError(f"descriptor {i}: OP_RMSNORM eps must be positive finite, got {eps}")
            if not np.all(np.isfinite(weight)) or weight.size == 0:
                raise ValueError(f"descriptor {i}: OP_RMSNORM weights must be finite and non-empty")
            rows, cols = 1, int(weight.size)
            s_bytes = struct.pack("<f", eps)
            b_bytes = weight.astype("<f4", copy=False).tobytes()
            cursor = _align16(cursor)
            so = cursor
            payloads.append((so, s_bytes))
            cursor += len(s_bytes)
            cursor = _align16(cursor)
            bo = cursor
            payloads.append((bo, b_bytes))
            cursor += len(b_bytes)
            infos.append((rows, cols, 0, so, bo, 0))
        elif op == OP_META_U32:
            words = np.asarray(d["words"], dtype="<u4").ravel()
            if words.size == 0 or words.size > 1024:
                raise ValueError(f"descriptor {i}: OP_META_U32 invalid word count {words.size}")
            rows, cols = 1, int(words.size)
            q_bytes = words.tobytes()
            cursor = _align16(cursor)
            qo = cursor
            payloads.append((qo, q_bytes))
            cursor += len(q_bytes)
            infos.append((rows, cols, qo, 0, 0, len(q_bytes)))
        elif op == OP_F32_TENSOR:
            vals = np.asarray(d["values"], dtype=np.float32)
            if vals.ndim == 2:
                rows, cols = int(vals.shape[0]), int(vals.shape[1])
            elif vals.ndim == 1:
                rows, cols = int(d.get("rows", 1)), int(d.get("cols", vals.size))
            else:
                raise ValueError(f"descriptor {i}: OP_F32_TENSOR must be 1D or 2D, got ndim={vals.ndim}")
            if rows <= 0 or cols <= 0 or rows * cols != vals.size or vals.size > 1_000_000:
                raise ValueError(f"descriptor {i}: OP_F32_TENSOR invalid shape {rows}x{cols}")
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"descriptor {i}: OP_F32_TENSOR contains non-finite values")
            b_bytes = np.ascontiguousarray(vals, dtype="<f4").tobytes()
            cursor = _align16(cursor)
            bo = cursor
            payloads.append((bo, b_bytes))
            cursor += len(b_bytes)
            infos.append((rows, cols, 0, 0, bo, 0))
        else:
            raise ValueError(f"descriptor {i}: unsupported op={op}")

    total = cursor
    buf = bytearray(total)
    buf[0:4] = b"IHBN"
    struct.pack_into("<H", buf, 4, ihbn_mod.IHBN_VERSION)
    buf[6] = int(model_kind)
    buf[7] = ihbn_mod.IHBN_QUANT
    struct.pack_into("<I", buf, 8, ihbn_mod.OBS_SCHEMA)
    struct.pack_into("<I", buf, 12, int(rules_id))
    struct.pack_into("<I", buf, 16, int(arch_id))
    struct.pack_into("<I", buf, 20, n)
    struct.pack_into("<I", buf, 24, total)

    for i, d in enumerate(descriptors):
        rows, cols, qo, so, bo, q_len = infos[i]
        o = ihbn_mod.HEADER_LEN + i * ihbn_mod.DESCRIPTOR_LEN
        struct.pack_into("<H", buf, o, i)
        buf[o + 2] = int(d["op"])
        buf[o + 3] = 0
        struct.pack_into("<I", buf, o + 4, rows)
        struct.pack_into("<I", buf, o + 8, cols)
        struct.pack_into("<I", buf, o + 12, qo)
        struct.pack_into("<I", buf, o + 16, so)
        struct.pack_into("<I", buf, o + 20, bo)
        struct.pack_into("<I", buf, o + 24, q_len)
        struct.pack_into("<I", buf, o + 28, 0)

    for off, blob in payloads:
        buf[off : off + len(blob)] = blob

    crc = binascii.crc32(bytes(buf[ihbn_mod.HEADER_LEN :])) & 0xFFFFFFFF
    struct.pack_into("<I", buf, 28, crc)
    return bytes(buf)


def read_ihbn_v4(data: bytes) -> dict[str, Any]:
    """Parse & strictly validate an IHBN v4 Layout A, B, or C container (CRC-32, 16B align, zero pad)."""
    if len(data) < ihbn_mod.HEADER_LEN:
        raise ValueError("short header")
    if data[0:4] != b"IHBN":
        raise ValueError("bad magic")
    (version,) = struct.unpack_from("<H", data, 4)
    if version != ihbn_mod.IHBN_VERSION:
        raise ValueError(f"unsupported version {version}")
    model_kind, quant = data[6], data[7]
    if quant != ihbn_mod.IHBN_QUANT:
        raise ValueError(f"bad quant: {quant}")
    schema, rules_id, arch_id, count, file_len, crc = struct.unpack_from("<6I", data, 8)
    if schema != ihbn_mod.OBS_SCHEMA:
        raise ValueError(f"schema mismatch {schema:#x}")
    if arch_id == ARCH_ID_PLAY_V4:
        if model_kind != ihbn_mod.MODEL_KIND_PLAY or count not in (10, 11):
            raise ValueError(f"bad Layout A header: kind={model_kind} arch={arch_id:#x} count={count}")
    elif arch_id == ARCH_ID_PLAY_V4_TRANSFORMER:
        if model_kind != MODEL_KIND_PLAY_TRANSFORMER or count < 17:
            raise ValueError(f"bad Layout B header: kind={model_kind} arch={arch_id:#x} count={count}")
    elif arch_id == ARCH_ID_PLAY_V4C_AXIAL:
        if model_kind != MODEL_KIND_PLAY_TRANSFORMER or count < 22:
            raise ValueError(f"bad Layout C header: kind={model_kind} arch={arch_id:#x} count={count}")
    else:
        raise ValueError(f"not IHBN v4: arch={arch_id:#x} count={count}")
    if file_len != len(data):
        raise ValueError(f"file length mismatch: hdr={file_len} actual={len(data)}")
    if (binascii.crc32(data[ihbn_mod.HEADER_LEN :]) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC-32 mismatch")

    header_end = ihbn_mod.HEADER_LEN + count * ihbn_mod.DESCRIPTOR_LEN
    descriptors = []
    intervals = [(0, header_end)]
    for i in range(count):
        o = ihbn_mod.HEADER_LEN + i * ihbn_mod.DESCRIPTOR_LEN
        (did,) = struct.unpack_from("<H", data, o)
        op, res = data[o + 2], data[o + 3]
        rows, cols, qo, so, bo, qlen, res2 = struct.unpack_from("<7I", data, o + 4)
        if did != i or res != 0 or res2 != 0:
            raise ValueError("descriptor id/reserved")
        if op in (ihbn_mod.OP_EMBED_BAG, ihbn_mod.OP_AFFINE):
            if qlen != rows * cols:
                raise ValueError("q_len")
            vec = cols if op == ihbn_mod.OP_EMBED_BAG else rows
            for off, ln in ((qo, qlen), (so, vec * 4), (bo, vec * 4)):
                if off % 16 or off + ln > len(data):
                    raise ValueError("payload bounds/alignment")
                intervals.append((off, off + ln))
            q = np.frombuffer(data, dtype=np.int8, count=qlen, offset=qo).reshape(rows, cols).copy()
            scales = np.frombuffer(data, dtype="<f4", count=vec, offset=so).astype(np.float32, copy=True)
            biases = np.frombuffer(data, dtype="<f4", count=vec, offset=bo).astype(np.float32, copy=True)
            descriptors.append(
                {"id": did, "op": op, "rows": rows, "cols": cols, "q": q, "scales": scales, "biases": biases}
            )
        elif op == OP_RMSNORM:
            if rows != 1 or qo != 0 or qlen != 0:
                raise ValueError("OP_RMSNORM invalid header")
            for off, ln in ((so, 4), (bo, cols * 4)):
                if off % 16 or off + ln > len(data):
                    raise ValueError("OP_RMSNORM payload bounds/alignment")
                intervals.append((off, off + ln))
            (eps,) = struct.unpack_from("<f", data, so)
            if not np.isfinite(eps) or eps <= 0.0:
                raise ValueError("OP_RMSNORM invalid eps")
            weight = np.frombuffer(data, dtype="<f4", count=cols, offset=bo).astype(np.float32, copy=True)
            descriptors.append(
                {"id": did, "op": op, "rows": rows, "cols": cols, "eps": float(eps), "weight": weight}
            )
        elif op == OP_META_U32:
            if rows != 1 or cols > 1024 or qlen != cols * 4 or so != 0 or bo != 0:
                raise ValueError("OP_META_U32 invalid header")
            if qo % 16 or qo + qlen > len(data):
                raise ValueError("OP_META_U32 bounds/alignment")
            intervals.append((qo, qo + qlen))
            words = np.frombuffer(data, dtype="<u4", count=cols, offset=qo).copy()
            descriptors.append(
                {"id": did, "op": op, "rows": rows, "cols": cols, "words": words}
            )
        elif op == OP_F32_TENSOR:
            cnt = rows * cols
            if cnt == 0 or cnt > 1_000_000 or qo != 0 or qlen != 0 or so != 0:
                raise ValueError("OP_F32_TENSOR invalid header")
            blen = cnt * 4
            if bo % 16 or bo + blen > len(data):
                raise ValueError("OP_F32_TENSOR bounds/alignment")
            intervals.append((bo, bo + blen))
            values = np.frombuffer(data, dtype="<f4", count=cnt, offset=bo).astype(np.float32, copy=True).reshape(rows, cols)
            if not np.all(np.isfinite(values)):
                raise ValueError("OP_F32_TENSOR non-finite value")
            descriptors.append(
                {"id": did, "op": op, "rows": rows, "cols": cols, "values": values}
            )
        else:
            raise ValueError(f"unsupported op {op}")

    intervals.sort()
    for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
        if s2 < e1:
            raise ValueError("overlapping payloads")
    cursor = header_end
    for s, e in intervals[1:]:
        if s > cursor and any(data[cursor:s]):
            raise ValueError("non-zero padding")
        cursor = max(cursor, e)
    if cursor < len(data) and any(data[cursor:]):
        raise ValueError("non-zero trailing padding")

    return {
        "model_kind": model_kind,
        "rules_id": rules_id,
        "schema": schema,
        "arch_id": arch_id,
        "descriptors": descriptors,
    }


def v4_student_int8_forward(
    parsed_v4: dict[str, Any],
    canonical_indices: list[int],
    trick_rel_indices: list[int],
    score_ctx_16: np.ndarray,
    tactical_52x24: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Exact integer-reference forward pass for IHBN v4 (Rust NEON/AVX2 reference oracle)."""
    ds = parsed_v4["descriptors"]
    h_can = ihbn_mod.embedding_bag_crelu(ds[0], canonical_indices)
    h_tr = ihbn_mod.embedding_bag_crelu(ds[1], trick_rel_indices)
    h = np.concatenate([h_can, h_tr], axis=0)
    h = ihbn_mod.crelu(ihbn_mod.affine(ds[2], h))
    h = ihbn_mod.crelu(ihbn_mod.affine(ds[3], h))
    z = ihbn_mod.crelu(ihbn_mod.affine(ds[4], h))

    pol = ihbn_mod.affine(ds[5], z)
    val = ihbn_mod.affine(ds[6], z)
    g_tac = ihbn_mod.affine(ds[7], z)
    if tactical_52x24 is not None:
        pol = pol + (tactical_52x24.astype(np.float32) @ g_tac).astype(np.float32)

    u_in = np.concatenate([z, np.clip(score_ctx_16.astype(np.float32), 0.0, 1.0)], axis=0)
    u_h = ihbn_mod.crelu(ihbn_mod.affine(ds[8], u_in))
    u_res = ihbn_mod.affine(ds[9], u_h)

    out = {"policy_logits": pol, "value_logits": val, "utility_residual": u_res}
    if len(ds) >= 11:
        out["belief_logits"] = ihbn_mod.affine(ds[10], z).reshape(52, 3)
    return out


def export_v4_student_ihbn(student: PlayNetV4Student, rules_id: int = 3) -> tuple[bytes, dict[str, Any]]:
    """Quantize & serialize `PlayNetV4Student` to validated IHBN v4 bytes + Rust descriptor manifest."""
    descs = student.build_ihbn_v4_descriptors()
    raw = write_ihbn_v4(descs, rules_id=rules_id)
    parsed = read_ihbn_v4(raw)
    util_res_flags = 1 if bool(getattr(student, "use_base_u_residual", True)) else 0
    names = [
        "bag", "trick_bag", "l1", "l2", "l3",
        "policy", "value", "policy_tactical", "util_res_h", "util_res_out", "belief",
    ]
    manifest = {
        "arch_id": f"0x{ARCH_ID_PLAY_V4:08x}",
        "rules_id": int(rules_id),
        "util_res_flags": util_res_flags,
        "num_descriptors": len(descs),
        "file_bytes": len(raw),
        "student_params": count_parameters(student),
        "student_budget": estimate_student_budget(student.cfg),
        "descriptors": [
            {
                "id": d["id"],
                "name": names[d["id"]] if d["id"] < len(names) else f"layer_{d['id']}",
                "op": "OP_EMBED_BAG" if d["op"] == ihbn_mod.OP_EMBED_BAG else "OP_AFFINE",
                "rows": d["rows"],
                "cols": d["cols"],
            }
            for d in parsed["descriptors"]
        ],
    }
    return raw, manifest


def export_v4_transformer_ihbn(
    teacher: PlayBeliefTransformerV4 | SuitEquivariantAxialHybrid,
    rules_id: int = 3,
    *,
    include_belief_head: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Quantize & serialize `PlayBeliefTransformerV4` (Layout B, `0x0001_0006`) or
    `SuitEquivariantAxialHybrid` (Layout C, `0x0001_0007`) into IHBN v4 bytes
    matching `src/ml/v4_infer.rs` byte-for-byte!
    """
    if isinstance(teacher, SuitEquivariantAxialHybrid):
        return export_v4c_axial_ihbn(teacher, rules_id=rules_id, include_belief_head=include_belief_head)

    cfg = teacher.cfg
    D = int(cfg.d_model)
    H = int(cfg.n_heads)
    F_dim = int(cfg.d_ff)
    L_max = int(cfg.max_history_len)
    u_mode = 0 if cfg.utility_mode == "simplex" else 1
    use_tac = 1 if (cfg.use_tactical_modulation and teacher.policy_tactical_head is not None) else 0
    has_bel = 1 if (include_belief_head and getattr(teacher, "belief_card_head", None) is not None) else 0

    def _emb_desc(weight_t: torch.Tensor) -> dict[str, Any]:
        w = weight_t.detach().cpu().float().numpy()
        q, scales = ihbn_mod.quantize_weights(w, per="col")
        biases = np.zeros(w.shape[1], dtype=np.float32)
        return {"op": ihbn_mod.OP_EMBED_BAG, "q": q, "scales": scales, "biases": biases}

    def _lin_desc(lin: nn.Linear) -> dict[str, Any]:
        w = lin.weight.detach().cpu().float().numpy()
        q, scales = ihbn_mod.quantize_weights(w, per="row")
        if lin.bias is not None:
            biases = lin.bias.detach().cpu().float().numpy().astype(np.float32)
        else:
            biases = np.zeros(w.shape[0], dtype=np.float32)
        return {"op": ihbn_mod.OP_AFFINE, "q": q, "scales": scales, "biases": biases}

    def _rms_desc(norm_mod: nn.Module) -> dict[str, Any]:
        w = norm_mod.weight.detach().cpu().float().numpy().astype(np.float32)
        eps = float(getattr(norm_mod, "eps", 1e-6))
        return {"op": OP_RMSNORM, "eps": eps, "weight": w}

    n_reg = int(getattr(teacher, "_n_reg_tokens", 0))
    if n_reg > 0 and getattr(teacher, "card_reg_tokens", None) is None:
        n_reg = 0

    meta_words = np.array(
        [
            1,                       # format_rev = 1
            D,                       # d_model
            H,                       # n_heads
            F_dim,                   # d_ff
            int(cfg.n_hist_layers),  # n_hist_layers
            int(cfg.n_card_layers),  # n_card_layers
            L_max,                   # max_history_len
            1 if cfg.qk_norm else 0, # qk_norm
            int(cfg.utility_hidden), # utility_hidden
            u_mode,                  # utility_mode (0=simplex, 1=logit)
            use_tac,                 # use_tactical_modulation
            has_bel,                 # has_belief_head
            n_reg,                   # n_reg_tokens (0..=12, e.g. 3 for pad_seq_multiple=8)
            0, 0, 0,                 # reserved
        ],
        dtype="<u4",
    )

    descs: list[dict[str, Any]] = [
        {"op": OP_META_U32, "words": meta_words},
        _emb_desc(teacher.suit_emb.weight),
        _emb_desc(teacher.rank_emb.weight),
        _emb_desc(teacher.card_emb.weight),
        _emb_desc(teacher.card_actor_emb.weight),
        _emb_desc(teacher.card_trick_emb.weight),
        _emb_desc(teacher.card_pos_emb.weight),
        _lin_desc(teacher.card_feat_proj),
    ]
    if n_reg > 0:
        descs.append(_emb_desc(teacher.card_reg_tokens.reshape(n_reg, D)))
    descs.extend(
        [
            _emb_desc(teacher.hist_cls_token.reshape(1, D)),
            _emb_desc(teacher.hist_actor_emb.weight),
            _emb_desc(teacher.hist_trick_emb.weight),
            _emb_desc(teacher.hist_pos_emb.weight),
            _emb_desc(teacher.hist_ord_emb.weight),
            _lin_desc(teacher.hist_flag_proj),
            _lin_desc(teacher.global_encoder[0]),
            _rms_desc(teacher.global_encoder[1]),
            _lin_desc(teacher.global_encoder[3]),
        ]
    )

    # Stage A: Chronological history encoder blocks
    for blk in teacher.hist_blocks:
        descs.append(_rms_desc(blk.norm1))
        descs.append(_lin_desc(blk.attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.attn.q_norm))
            descs.append(_rms_desc(blk.attn.k_norm))
        descs.append(_lin_desc(blk.attn.out_proj))
        descs.append(_rms_desc(blk.norm2))
        descs.append(_lin_desc(blk.ffn.w_gate_up))
        descs.append(_lin_desc(blk.ffn.w_down))
    descs.append(_rms_desc(teacher.hist_norm_out))

    # Stage B: Card-attention + History cross-attention blocks
    for blk in teacher.card_blocks:
        descs.append(_rms_desc(blk.norm_self))
        descs.append(_lin_desc(blk.self_attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.self_attn.q_norm))
            descs.append(_rms_desc(blk.self_attn.k_norm))
        descs.append(_lin_desc(blk.self_attn.out_proj))
        descs.append(_rms_desc(blk.norm_cross_q))
        descs.append(_rms_desc(blk.norm_cross_kv))
        descs.append(_lin_desc(blk.cross_attn.q_proj))
        descs.append(_lin_desc(blk.cross_attn.kv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.cross_attn.q_norm))
            descs.append(_rms_desc(blk.cross_attn.k_norm))
        descs.append(_lin_desc(blk.cross_attn.out_proj))
        descs.append(_rms_desc(blk.norm_ffn))
        descs.append(_lin_desc(blk.ffn.w_gate_up))
        descs.append(_lin_desc(blk.ffn.w_down))
    descs.append(_rms_desc(teacher.card_norm_out))

    # Readout heads
    descs.append(_lin_desc(teacher.state_pool_proj[0]))
    descs.append(_rms_desc(teacher.state_pool_proj[1]))
    descs.append(_lin_desc(teacher.policy_card_head[0]))
    descs.append(_lin_desc(teacher.policy_card_head[2]))
    if use_tac:
        descs.append(_lin_desc(teacher.policy_tactical_head))
    descs.append(_lin_desc(teacher.value_factored_head))
    descs.append(_lin_desc(teacher.utility_res_net[0]))
    descs.append(_rms_desc(teacher.utility_res_net[1]))
    descs.append(_lin_desc(teacher.utility_res_net[3]))
    if has_bel:
        descs.append(_lin_desc(teacher.belief_card_head[0]))
        descs.append(_lin_desc(teacher.belief_card_head[2]))

    raw = write_ihbn_v4(
        descs,
        rules_id=rules_id,
        model_kind=MODEL_KIND_PLAY_TRANSFORMER,
        arch_id=ARCH_ID_PLAY_V4_TRANSFORMER,
    )
    parsed = read_ihbn_v4(raw)
    manifest = {
        "layout": "B_PlayBeliefTransformerV4",
        "model_kind": MODEL_KIND_PLAY_TRANSFORMER,
        "arch_id": f"0x{ARCH_ID_PLAY_V4_TRANSFORMER:08x}",
        "rules_id": int(rules_id),
        "num_descriptors": len(descs),
        "file_bytes": len(raw),
        "params": count_parameters(teacher),
        "pad_seq_multiple": int(cfg.pad_seq_multiple),
        "n_reg_tokens": n_reg,
        "exact_rust_root_parity": True,
        "meta_u32": [int(x) for x in meta_words.tolist()],
        "parsed_descriptors": len(parsed["descriptors"]),
    }
    return raw, manifest


def export_v4c_axial_ihbn(
    teacher: SuitEquivariantAxialHybrid,
    rules_id: int = 3,
    *,
    include_belief_head: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Quantize & serialize native `SuitEquivariantAxialHybrid` (`V4C`) into Layout C IHBN v4 bytes
    (`model_kind = 4`, `arch_id = 0x0001_0007`), matching `src/ml/v4_infer.rs::load_v4c` byte-for-byte!
    """
    cfg = teacher.cfg
    D = int(cfg.d_model)
    H = int(cfg.n_heads)
    F_dim = int(cfg.d_ff)
    L_max = int(cfg.max_history_len)
    u_mode = 0 if cfg.utility_mode == "simplex" else 1
    use_tac = 1 if (cfg.use_tactical_modulation and teacher.policy_tactical_head is not None) else 0
    has_bel = 1 if (include_belief_head and getattr(teacher, "belief_card_head", None) is not None) else 0

    def _emb_desc(weight_t: torch.Tensor) -> dict[str, Any]:
        w = weight_t.detach().cpu().float().numpy()
        q, scales = ihbn_mod.quantize_weights(w, per="col")
        biases = np.zeros(w.shape[1], dtype=np.float32)
        return {"op": ihbn_mod.OP_EMBED_BAG, "q": q, "scales": scales, "biases": biases}

    def _lin_desc(lin: nn.Linear) -> dict[str, Any]:
        w = lin.weight.detach().cpu().float().numpy()
        q, scales = ihbn_mod.quantize_weights(w, per="row")
        if lin.bias is not None:
            biases = lin.bias.detach().cpu().float().numpy().astype(np.float32)
        else:
            biases = np.zeros(w.shape[0], dtype=np.float32)
        return {"op": ihbn_mod.OP_AFFINE, "q": q, "scales": scales, "biases": biases}

    def _rms_desc(norm_mod: nn.Module) -> dict[str, Any]:
        w = norm_mod.weight.detach().cpu().float().numpy().astype(np.float32)
        eps = float(getattr(norm_mod, "eps", 1e-6))
        return {"op": OP_RMSNORM, "eps": eps, "weight": w}

    def _f32_desc(tensor: torch.Tensor) -> dict[str, Any]:
        vals = tensor.detach().cpu().float().numpy().astype(np.float32, copy=False)
        return {"op": OP_F32_TENSOR, "values": vals}

    n_reg = int(getattr(teacher, "_n_reg_tokens", 0))
    if n_reg > 0 and getattr(teacher, "card_reg_tokens", None) is None:
        n_reg = 0

    util_res_flags = int(getattr(cfg, "util_res_flags", 0))
    if util_res_flags == 0 and (
        bool(getattr(teacher, "use_base_u_residual", False))
        or bool(getattr(cfg, "use_base_u_residual", False))
    ):
        util_res_flags = 1
    grid_feat_dim = int(teacher.grid_in_proj.weight.shape[1])

    meta_words = np.array(
        [
            1,                                      # [0]  format_rev = 1
            D,                                      # [1]  d_model
            H,                                      # [2]  n_heads
            F_dim,                                  # [3]  d_ff
            int(cfg.n_stem_blocks),                 # [4]  n_stem_blocks
            int(cfg.n_axial_layers),                # [5]  n_axial_layers
            int(cfg.n_hist_layers),                 # [6]  n_hist_layers
            int(cfg.n_card_layers),                 # [7]  n_card_layers
            L_max,                                  # [8]  max_history_len
            1 if cfg.qk_norm else 0,                # [9]  qk_norm
            1 if cfg.strict_cd_equivariance else 0, # [10] strict_cd_equivariance
            int(cfg.utility_hidden),                # [11] utility_hidden
            u_mode,                                 # [12] utility_mode (0=simplex, 1=logit)
            use_tac,                                # [13] use_tactical_modulation
            has_bel,                                # [14] has_belief_head
            n_reg,                                  # [15] n_reg_tokens
            util_res_flags,                         # [16] util_res_flags (0=legacy base_u=None, 1=v13 detached base_u + abs_gap)
            grid_feat_dim,                          # [17] grid_feat_dim (19=legacy, 20=v13 is_2c_active)
            0, 0,                                   # [18..19] reserved
        ],
        dtype="<u4",
    )

    # Inputs
    descs: list[dict[str, Any]] = [
        {"op": OP_META_U32, "words": meta_words},
        _emb_desc(teacher.suit_role_emb.weight),
        _emb_desc(teacher.rank_emb.weight),
        _emb_desc(teacher.card_actor_emb.weight),
        _emb_desc(teacher.card_trick_emb.weight),
        _emb_desc(teacher.card_pos_emb.weight),
        _lin_desc(teacher.grid_in_proj),
        _lin_desc(teacher.global_inv_encoder[0]),
        _rms_desc(teacher.global_inv_encoder[1]),
        _lin_desc(teacher.global_inv_encoder[3]),
    ]
    if n_reg > 0:
        descs.append(_emb_desc(teacher.card_reg_tokens.reshape(n_reg, D)))

    # Stage 1: Suit-equivariant 4×13 ResNet stem
    for blk in teacher.stem_blocks:
        descs.append(_rms_desc(blk.norm1))
        descs.append(_lin_desc(blk.film))
        descs.append(_lin_desc(blk.conv_rank))
        descs.append(_lin_desc(blk.proj_local))
        descs.append(_lin_desc(blk.proj_suit_mean))
        descs.append(_lin_desc(blk.proj_rank_mean))
        descs.append(_rms_desc(blk.norm2))
        descs.append(_lin_desc(blk.out_proj))

    # Stage 2: 4×13 Axial-Attention blocks
    for blk in teacher.axial_blocks:
        descs.append(_emb_desc(blk.suit_reg_tokens.reshape(3, D)))
        descs.append(_rms_desc(blk.norm_rank))
        descs.append(_lin_desc(blk.rank_attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.rank_attn.q_norm))
            descs.append(_rms_desc(blk.rank_attn.k_norm))
        descs.append(_lin_desc(blk.rank_attn.out_proj))
        descs.append(_rms_desc(blk.norm_suit))
        descs.append(_lin_desc(blk.suit_attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.suit_attn.q_norm))
            descs.append(_rms_desc(blk.suit_attn.k_norm))
        descs.append(_lin_desc(blk.suit_attn.out_proj))
        descs.append(_rms_desc(blk.norm_ffn))
        descs.append(_lin_desc(blk.ffn.w_gate_up))
        descs.append(_lin_desc(blk.ffn.w_down))

    # Stage 3: Suit-equivariant chronological history encoder + relative suit biases
    descs.extend(
        [
            _emb_desc(teacher.hist_cls_token.reshape(1, D)),
            _emb_desc(teacher.hist_lead_role_emb.weight),
            _emb_desc(teacher.hist_role_emb.weight),
            _emb_desc(teacher.hist_actor_emb.weight),
            _emb_desc(teacher.hist_trick_emb.weight),
            _emb_desc(teacher.hist_pos_emb.weight),
            _emb_desc(teacher.hist_ord_emb.weight),
            _lin_desc(teacher.hist_flag_proj),
            _f32_desc(teacher.hist_rel_suit_bias),
            _f32_desc(teacher.cross_rel_suit_bias),
        ]
    )
    for blk in teacher.hist_blocks:
        descs.append(_rms_desc(blk.norm1))
        descs.append(_lin_desc(blk.attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.attn.q_norm))
            descs.append(_rms_desc(blk.attn.k_norm))
        descs.append(_lin_desc(blk.attn.out_proj))
        descs.append(_rms_desc(blk.norm2))
        descs.append(_lin_desc(blk.ffn.w_gate_up))
        descs.append(_lin_desc(blk.ffn.w_down))
    descs.append(_rms_desc(teacher.hist_norm_out))

    # Stage 4: Global Card self-attention + History cross-attention blocks
    for blk in teacher.card_blocks:
        descs.append(_rms_desc(blk.norm_self))
        descs.append(_lin_desc(blk.self_attn.qkv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.self_attn.q_norm))
            descs.append(_rms_desc(blk.self_attn.k_norm))
        descs.append(_lin_desc(blk.self_attn.out_proj))
        descs.append(_rms_desc(blk.norm_cross_q))
        descs.append(_rms_desc(blk.norm_cross_kv))
        descs.append(_lin_desc(blk.cross_attn.q_proj))
        descs.append(_lin_desc(blk.cross_attn.kv_proj))
        if cfg.qk_norm:
            descs.append(_rms_desc(blk.cross_attn.q_norm))
            descs.append(_rms_desc(blk.cross_attn.k_norm))
        descs.append(_lin_desc(blk.cross_attn.out_proj))
        descs.append(_rms_desc(blk.norm_ffn))
        descs.append(_lin_desc(blk.ffn.w_gate_up))
        descs.append(_lin_desc(blk.ffn.w_down))
    descs.append(_rms_desc(teacher.card_norm_out))

    # Readout heads
    descs.append(_lin_desc(teacher.state_pool_proj[0]))
    descs.append(_rms_desc(teacher.state_pool_proj[1]))
    descs.append(_lin_desc(teacher.policy_card_head[0]))
    descs.append(_lin_desc(teacher.policy_card_head[2]))
    if use_tac:
        descs.append(_lin_desc(teacher.policy_tactical_head))
    descs.append(_lin_desc(teacher.value_factored_head))
    descs.append(_lin_desc(teacher.utility_res_net[0]))
    descs.append(_rms_desc(teacher.utility_res_net[1]))
    descs.append(_lin_desc(teacher.utility_res_net[3]))
    if has_bel:
        descs.append(_lin_desc(teacher.belief_card_head[0]))
        descs.append(_lin_desc(teacher.belief_card_head[2]))

    raw = write_ihbn_v4(
        descs,
        rules_id=rules_id,
        model_kind=MODEL_KIND_PLAY_TRANSFORMER,
        arch_id=ARCH_ID_PLAY_V4C_AXIAL,
    )
    parsed = read_ihbn_v4(raw)
    manifest = {
        "layout": "C_SuitEquivariantAxialHybrid",
        "model_kind": MODEL_KIND_PLAY_TRANSFORMER,
        "arch_id": f"0x{ARCH_ID_PLAY_V4C_AXIAL:08x}",
        "rules_id": int(rules_id),
        "num_descriptors": len(descs),
        "file_bytes": len(raw),
        "params": count_parameters(teacher),
        "pad_seq_multiple": int(cfg.pad_seq_multiple),
        "n_reg_tokens": n_reg,
        "util_res_flags": int(util_res_flags),
        "grid_feat_dim": int(grid_feat_dim),
        "strict_cd_equivariance": bool(cfg.strict_cd_equivariance),
        "exact_rust_root_parity": True,
        "meta_u32": [int(x) for x in meta_words.tolist()],
        "parsed_descriptors": len(parsed["descriptors"]),
    }
    return raw, manifest


# ---------------------------------------------------------------------------
# 2. Detached 4-Seat Base-U, Masked Value KL, C<->D Symmetry & Student Helpers
# ---------------------------------------------------------------------------

_HEART_P_CACHE: dict[torch.device, torch.Tensor] = {}
_CD_TRICK_REL_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_heart_p_table(device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    t = _HEART_P_CACHE.get(dev)
    if t is None:
        t = torch.from_numpy(HEART_P_NP.astype(np.float32)).to(dev)
        _HEART_P_CACHE[dev] = t
    return t


def _get_cd_trick_rel_lut(device: torch.device) -> torch.Tensor:
    """Exact 2049-entry C<->D permutation LUT for `extract_trick_rel_sparse_from_history` indices."""
    dev = torch.device(device)
    lut = _CD_TRICK_REL_LUT_CACHE.get(dev)
    if lut is not None:
        return lut
    arr = np.arange(TRICK_REL_BAG_ROWS + 1, dtype=np.int64)
    swap_s = (1, 0, 2, 3)
    # Token A [0..512): (((actor * 4 + lead_suit) * 4 + play_suit) * 4 + pos) * 2 + followed
    for actor in range(4):
        for ls in range(4):
            for ps in range(4):
                for pos in range(4):
                    for fol in range(2):
                        src = (((actor * 4 + ls) * 4 + ps) * 4 + pos) * 2 + fol
                        dst = (((actor * 4 + swap_s[ls]) * 4 + swap_s[ps]) * 4 + pos) * 2 + fol
                        arr[src] = dst
    # Token B [512..1024): 512 + (((actor * 4 + trick_bucket) * 4 + play_suit) * 4 + rank_bucket) * 2 + is_slough
    for actor in range(4):
        for tbk in range(4):
            for ps in range(4):
                for rbk in range(4):
                    for slg in range(2):
                        src = 512 + (((actor * 4 + tbk) * 4 + ps) * 4 + rbk) * 2 + slg
                        dst = 512 + (((actor * 4 + tbk) * 4 + swap_s[ps]) * 4 + rbk) * 2 + slg
                        arr[src] = dst
    # Token C1 [1024..1280): 1024 + (((trick_bucket * 4 + winner_rel) * 4 + pts_bucket) * 4 + lead_suit)
    for tbk in range(4):
        for win in range(4):
            for pbk in range(4):
                for ls in range(4):
                    src = 1024 + (((tbk * 4 + win) * 4 + pbk) * 4 + ls)
                    dst = 1024 + (((tbk * 4 + win) * 4 + pbk) * 4 + swap_s[ls])
                    arr[src] = dst
    # Token C2 [1280..1408): 1280 + (((actor * 4 + play_suit) * 4 + sloughed_tier) * 2 + is_qs)
    for actor in range(4):
        for ps in range(4):
            for tier in range(4):
                for is_qs in range(2):
                    src = 1280 + (((actor * 4 + ps) * 4 + tier) * 2 + is_qs)
                    dst = 1280 + (((actor * 4 + swap_s[ps]) * 4 + tier) * 2 + is_qs)
                    arr[src] = dst
    # Token C3 [1408..1536): current in-progress trick (actor, pos, role) is suit-invariant
    # Token C4 [1536..1600): 1536 + (((dir_bit * 4 + actor) * 4 + suit) * 2 + is_high)
    for dbit in range(2):
        for actor in range(4):
            for suit in range(4):
                for is_hi in range(2):
                    src = 1536 + (((dbit * 4 + actor) * 4 + suit) * 2 + is_hi)
                    dst = 1536 + (((dbit * 4 + actor) * 4 + swap_s[suit]) * 2 + is_hi)
                    arr[src] = dst
    lut = torch.from_numpy(arr).to(dev)
    _CD_TRICK_REL_LUT_CACHE[dev] = lut
    return lut


def _model_uses_base_u_residual(model: nn.Module, *, default: bool = False) -> bool:
    """Detect whether a Teacher or Student expects real detached `base_u` in `score_ctx[:, :4]` & composition."""
    if hasattr(model, "use_base_u_residual"):
        return bool(getattr(model, "use_base_u_residual"))
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        if hasattr(cfg, "use_base_u_residual"):
            return bool(getattr(cfg, "use_base_u_residual"))
        if hasattr(cfg, "util_res_flags"):
            return bool(int(getattr(cfg, "util_res_flags")) & 1)
    return bool(default)


@torch.no_grad()
def value_head_expected_u01_4seat_gpu(
    val_logits: torch.Tensor,
    octx: dict[str, torch.Tensor],
    scores_rel: torch.Tensor,
    util_table: GPUUtilityTable,
    *,
    n_samples: int = 8,
    temp: float = 1.0,
    target_score: int | torch.Tensor = 75,
    rules_id: int = 3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact 4-seat expected U01 `[N, 4]` from the 149-dim factored value head (detached, zero sync).

    Vectorized 4-seat generalization of `gpu_search.py::value_head_expected_u01_gpu` matching
    Rust `nnue.rs::compose_value(&class, &comp, &ctx, cache, my_seat)` across all 4 relative seats.
    """
    dev = val_logits.device
    N = int(val_logits.shape[0])
    if N == 0:
        return torch.zeros((0, 4), device=dev, dtype=torch.float32)

    S = max(1, int(n_samples))
    ar4 = torch.arange(4, device=dev, dtype=torch.long)
    eye4 = torch.eye(4, device=dev, dtype=torch.bool)
    log_zero = -1e9

    vl = val_logits.detach().float() / max(1e-6, float(temp))
    cls_logits = vl[:, :5]
    comp = vl[:, 5:].reshape(N, 4, 4, 9)

    h = octx["h"].float().to(dev)
    th = octx["table_hearts"].float().to(dev)
    cand_w = octx["candidate_w"].bool().to(dev)
    q_done = octx["queen_completed"].long().to(dev)
    q_bundled = octx["queen_bundled"].bool().to(dev)

    b = h[:, None, :].expand(N, 4, 4).clone()
    b[:, ar4, ar4] = b[:, ar4, ar4] + th[:, None]
    resid = (13.0 - b.sum(dim=2)).clamp_(0.0, 13.0)

    done = q_done >= 0
    q_ok = F.one_hot(q_done.clamp(0, 3), 4).bool()[:, None, :].expand(N, 4, 4)
    q_ok = torch.where(done[:, None, None], q_ok, torch.ones_like(q_ok))
    q_ok = torch.where(q_bundled[:, None, None], eye4[None].expand(N, 4, 4), q_ok)
    cell_ok = cand_w[:, :, None] & q_ok

    concentrated = b.sum(2, keepdim=True) == b
    moon_ok = (cell_ok & concentrated).any(dim=1)
    normal_cells = cell_ok & (~concentrated | (resid[:, :, None] > 0))
    normal_ok = normal_cells.any(dim=2).any(dim=1)
    class_ok = torch.cat([normal_ok[:, None], moon_ok], dim=1)
    class_ok = torch.where(class_ok.any(dim=1, keepdim=True), class_ok, torch.ones_like(class_ok))

    p_cls = torch.softmax(cls_logits.masked_fill(~class_ok, log_zero), dim=1)
    strata = (
        torch.arange(S, device=dev, dtype=torch.float32)[None, :]
        + torch.rand((N, S), device=dev, generator=generator)
    ) / float(S)
    cls_idx = (p_cls.cumsum(dim=1)[:, None, :] < strata[:, :, None]).sum(dim=2).clamp_(0, 4)

    safe_cells = torch.where(normal_ok[:, None, None], normal_cells, torch.ones_like(normal_cells))
    cell_logits = comp.masked_fill(~safe_cells[:, :, :, None], log_zero).reshape(N, 144)
    cell = torch.multinomial(torch.softmax(cell_logits, dim=1), S, replacement=True, generator=generator)
    w_idx = cell // 36
    q_idx = (cell % 36) // 9
    k_idx = cell % 9

    p_k = _get_heart_p_table(dev)[k_idx]  # [N, S, 4]
    n_draw = resid.gather(1, w_idx)       # [N, S]
    u_g = torch.rand((N, S, 13, 4), device=dev, generator=generator).clamp_(1e-7, 1.0 - 1e-7)
    gumbel = -torch.log(-torch.log(u_g))
    draws = p_k.clamp_min(1e-12).log()[:, :, None, :] + gumbel
    seat_pick = draws.argmax(-1)

    draw_index = torch.arange(13, device=dev)[None, None, :]
    batch = torch.arange(N, device=dev)[:, None]
    conditional = concentrated[batch, w_idx, q_idx] & (n_draw > 0)
    pq = p_k.gather(2, q_idx[:, :, None]).squeeze(2).clamp(1e-6, 1.0 - 1e-6)
    uniform = torch.rand((N, S), device=dev, generator=generator).clamp(1e-7, 1.0 - 1e-7)
    first = (torch.log1p(-uniform * (1.0 - pq.pow(n_draw))) / pq.log()).floor().clamp_min(0)
    first = torch.minimum(first, (n_draw - 1).clamp_min(0))
    non_q = draws.masked_fill(ar4 == q_idx[:, :, None, None], -torch.inf).argmax(-1)
    seat_pick = torch.where(conditional[:, :, None] & (draw_index < first[:, :, None]), q_idx[:, :, None], seat_pick)
    seat_pick = torch.where(conditional[:, :, None] & (draw_index == first[:, :, None]), non_q, seat_pick)
    draw_mask = (draw_index < n_draw[:, :, None]).float()
    d = torch.zeros((N, S, 4), device=dev, dtype=torch.float32)
    d.scatter_add_(2, seat_pick, draw_mask)

    hearts = h[:, None, :].expand(N, S, 4) + d
    hearts = hearts + (ar4[None, None, :] == w_idx[:, :, None]).float() * th[:, None, None]
    points = hearts + 13.0 * (ar4[None, None, :] == q_idx[:, :, None]).float()
    moon_points = 26.0 * (ar4[None, None, :] == (cls_idx - 1).clamp(0, 3)[:, :, None]).float()
    points = torch.where((cls_idx > 0)[:, :, None], moon_points, points)

    tgt_rep = (
        target_score.to(device=dev, dtype=torch.int32).reshape(N).repeat_interleave(S)
        if isinstance(target_score, torch.Tensor)
        else int(target_score)
    )
    u_all = util_table.u01_hand_outcome(
        scores_rel.to(device=dev, dtype=torch.int32)[:, None, :].expand(N, S, 4).reshape(N * S, 4),
        points.reshape(N * S, 4),
        target_score=tgt_rep,
        rules_id=rules_id,
    ).reshape(N, S, 4)
    return u_all.mean(dim=1).clamp_(0.0, 1.0)


def compute_value_support_masks(
    octx: dict[str, torch.Tensor],
    val_loss_fn: ValueLossGPU,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `(class_allowed [B, 5], comp_allowed [B, 144])` masks matching `ValueLossGPU`."""
    h_f = octx["h"].float()
    th_tab = octx["table_hearts"].float()
    B = h_f.shape[0]
    b = h_f[:, None, :] + val_loss_fn.eye4_f[None, :, :] * th_tab[:, None, None]
    b_sum = h_f.sum(dim=1) + th_tab
    r_int = (13.0 - b_sum).round().clamp(0, 13).long()

    q_done = octx["queen_completed"]
    done = q_done >= 0
    q_done_safe = q_done.long().clamp(0, 3)
    q_allowed = (~done[:, None, None]) | val_loss_fn.eye4[q_done_safe][:, None, :]
    q_allowed = torch.where(octx["queen_bundled"][:, None, None], val_loss_fn.eye4[None], q_allowed)
    allowed_wq = octx["candidate_w"][:, :, None].bool() & q_allowed

    conc = (b_sum[:, None, None] - b) == 0.0
    m_gt = (~conc[:, :, :, None]) | (val_loss_fn.one_minus_pow[r_int][:, None, :, :] > 1e-12)
    comp_allowed = (allowed_wq[:, :, :, None] & m_gt).reshape(B, 144)
    any_comp = comp_allowed.any(dim=1)
    moon_elig = (allowed_wq & conc).any(dim=1)
    class_allowed = torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)
    class_allowed[:, 0] = class_allowed[:, 0] | (~class_allowed.any(dim=1))
    return class_allowed, comp_allowed


def compute_moon_threat_mask(
    octx_h: torch.Tensor,
    octx_qc: torch.Tensor,
    *,
    min_pts: int = 4,
) -> torch.Tensor:
    """Detect active moon-threat states where exactly 1 seat holds all completed points (`>= min_pts`)."""
    ar4 = torch.arange(4, device=octx_h.device, dtype=torch.long)
    has_q = (octx_qc.long().unsqueeze(1) == ar4[None, :]) & (octx_qc.long().unsqueeze(1) >= 0)
    pts_done = octx_h.long() + 13 * has_q.long()
    tot_pts = pts_done.sum(dim=1)
    max_pts = pts_done.max(dim=1).values
    return (tot_pts >= int(min_pts)) & (max_pts == tot_pts)


def _recover_scores_and_target_from_global_feats(
    global_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover exact relative match scores `[B, 4]` and per-hand `target_score [B]` from `global_feats [B, 66]`."""
    tgt = (global_feats[:, 12].float() * 100.0).round().clamp_min(1.0)
    scores_rel = (global_feats[:, 0:4].float() * tgt.unsqueeze(1)).round().to(torch.int32)
    return scores_rel, tgt.to(torch.int32)


def _swap_cd_distill_student_batch(
    d208: torch.Tensor,
    s106: torch.Tensor,
    tac24: torch.Tensor,
    tr_sp: torch.Tensor,
    legal: torch.Tensor,
    dom_b: torch.Tensor,
    dom_u8: torch.Tensor,
    owner: torch.Tensor,
    t_pol: torch.Tensor,
    t_bel: torch.Tensor,
    trick_idx: torch.Tensor,
    flip_mask: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Exact Clubs<->Diamonds (C<->D) suit-symmetry augmentation for distillation student tensors (`trick >= 1`)."""
    dev = d208.device
    tb = _EnvTables.get(dev)
    cp = tb.cd_card_perm
    tr_lut = _get_cd_trick_rel_lut(dev)

    m = flip_mask.to(device=dev, dtype=torch.bool) & (trick_idx.to(device=dev) >= 1)
    if not bool(m.any()):
        return d208, s106, tac24, tr_sp, legal, dom_b, dom_u8, owner, t_pol, t_bel

    dummy_act = torch.zeros((d208.shape[0],), device=dev, dtype=torch.long)
    d208_o, s106_o, tac24_o, legal_o, _ = swap_cd_play_obs(
        d208, s106, tac24, legal, dummy_act, m, enforce_post_trick0=True, trick_idx=trick_idx
    )
    m2 = m.unsqueeze(1)
    m3 = m.view(-1, 1, 1)
    tr_sp_o = torch.where(m2, tr_lut[tr_sp.long()].to(tr_sp.dtype), tr_sp)
    dom_b_o = torch.where(m3, dom_b[:, cp, :], dom_b)
    dom_u8_o = torch.where(m2, dom_u8[:, cp], dom_u8)
    owner_o = torch.where(m2, owner[:, cp], owner)
    t_pol_o = torch.where(m2, t_pol[:, cp], t_pol)
    t_bel_o = torch.where(m3, t_bel[:, cp, :], t_bel)
    return d208_o, s106_o, tac24_o, tr_sp_o, legal_o, dom_b_o, dom_u8_o, owner_o, t_pol_o, t_bel_o


def _forward_v4_student_with_base_u(
    student: PlayNetV4Student,
    d208: torch.Tensor,
    s106: torch.Tensor,
    tac24: torch.Tensor | None,
    *,
    tr_sp: torch.Tensor | None,
    sctx: torch.Tensor,
    octx: dict[str, torch.Tensor],
    scores_rel: torch.Tensor,
    target_score: int | torch.Tensor,
    util_table: GPUUtilityTable,
    rules_id: int,
    legal_mask: torch.Tensor,
    domain_mask: torch.Tensor | None,
    use_base_u: bool = True,
    n_u_samples: int = 8,
    generator: torch.Generator | None = None,
) -> tuple[V4ModelOutput, torch.Tensor | None]:
    """Single-trunk forward pass for `PlayNetV4Student` feeding real detached `base_u` into `score_ctx[:, :4]`
    and `compose_utility_residual`, eliminating the `p_i^2` squaring bug on distilled `play_v4.ihbn`.
    """
    z = student.trunk(d208, s106, trick_rel_sparse=tr_sp)

    pol = student._lin(z, student.policy)
    if tac24 is not None:
        g_tac = student._lin(z, student.policy_tactical)
        pol = pol + (tac24.to(g_tac.dtype) * g_tac.unsqueeze(1)).sum(dim=2)
    masked_pol = mask_policy_logits(pol, legal_mask)

    val = student._lin(z, student.value)

    base_u: torch.Tensor | None = None
    s_ctx_live = sctx.to(z.dtype).clamp(0.0, 1.0)
    if use_base_u:
        base_u = value_head_expected_u01_4seat_gpu(
            val.detach(),
            octx,
            scores_rel,
            util_table,
            n_samples=n_u_samples,
            target_score=target_score,
            rules_id=rules_id,
            generator=generator,
        )
        s_ctx_live = s_ctx_live.clone()
        s_ctx_live[:, :4] = base_u.to(s_ctx_live.dtype).clamp(0.0, 1.0)

    util_in = torch.cat([z, s_ctx_live], dim=1)
    u_h = crelu(student._lin(util_in, student.util_res_h))
    util_res = student._lin(u_h, student.util_res_out)
    util_pred = compose_utility_residual(util_res, base_u=base_u, mode=student.cfg.utility_mode)

    belief_logits = None
    masked_belief = None
    if student.belief is not None:
        belief_logits = student._lin(z, student.belief).view(d208.shape[0], 52, 3)
        masked_belief = mask_belief_logits(belief_logits, domain_mask)

    out = V4ModelOutput(
        policy_logits=pol,
        masked_policy_logits=masked_pol,
        value_logits=val,
        utility_residual=util_res,
        utility_pred=util_pred,
        belief_logits=belief_logits,
        masked_belief_logits=masked_belief,
    )
    return out, base_u


def frozen_v4_student_ihbn(raw_ihbn_v4: bytes, device: torch.device) -> PlayNetV4Student:
    """Reconstruct an exact INT8-quantized `PlayNetV4Student(qat=True)` directly from exported `.ihbn` bytes."""
    parsed = read_ihbn_v4(raw_ihbn_v4)
    if parsed["arch_id"] != ARCH_ID_PLAY_V4:
        raise ValueError(f"Expected ARCH_ID_PLAY_V4, got {parsed['arch_id']:#x}")
    ds = parsed["descriptors"]
    cfg = V4StudentConfig(
        bag_d=int(ds[0]["cols"]),
        trick_bag_d=int(ds[1]["cols"]),
        h1=int(ds[2]["rows"]),
        h2=int(ds[3]["rows"]),
        h3=int(ds[4]["rows"]),
        util_hidden=int(ds[8]["rows"]),
        with_belief_head=(len(ds) >= 11),
    )
    net = PlayNetV4Student(cfg)
    with torch.no_grad():
        net.bag.weight[:PLAY_BAG_ROWS].copy_(torch.from_numpy(ds[0]["q"].astype(np.float32) * ds[0]["scales"][None, :]))
        net.bag.weight[PLAY_BAG_ROWS].zero_()
        net.bag_bias.copy_(torch.from_numpy(ds[0]["biases"].copy()))

        net.trick_bag.weight[:TRICK_REL_BAG_ROWS].copy_(
            torch.from_numpy(ds[1]["q"].astype(np.float32) * ds[1]["scales"][None, :])
        )
        net.trick_bag.weight[TRICK_REL_BAG_ROWS].zero_()
        net.trick_bag_bias.copy_(torch.from_numpy(ds[1]["biases"].copy()))

        lin_mods: list[nn.Linear] = [
            net.l1, net.l2, net.l3, net.policy, net.value,
            net.policy_tactical, net.util_res_h, net.util_res_out,
        ]
        if net.belief is not None:
            lin_mods.append(net.belief)
        for mod, d in zip(lin_mods, ds[2:], strict=True):
            mod.weight.copy_(torch.from_numpy(d["q"].astype(np.float32) * d["scales"][:, None]))
            mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
    net.eval().requires_grad_(False).to(device)
    net.qat = True
    return net


# ---------------------------------------------------------------------------
# 3. Online Distillation Batch Generator (50% V4C + 35% PlayOK + 15% Human/Heur)
# ---------------------------------------------------------------------------


def load_v4_teacher_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    arch_override: str = "",
) -> tuple[nn.Module, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = arch_override or str(ck.get("arch", "v4a"))
    arch_meta = ck.get("arch_meta", {})
    cfg_kw = dict(arch_meta.get("config", {})) if isinstance(arch_meta, dict) else {}
    # Pass saved architecture config kwargs for all variants (v4a, v4b, v4c, D=384/512, etc.)
    model, meta = build_v12_model(arch, **cfg_kw)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model, meta


@torch.no_grad()
def _teacher_forward_calibrated(
    teacher: nn.Module,
    v4_in: V4TeacherInputs,
    octx: dict[str, torch.Tensor],
    scores_rel: torch.Tensor,
    target_score: int | torch.Tensor,
    util_table: GPUUtilityTable,
    *,
    rules_id: int,
    amp_dtype: torch.dtype | None,
    generator: torch.Generator | None = None,
    n_u_samples: int = 8,
) -> V4ModelOutput:
    """Run frozen V4 teacher; if `use_base_u_residual`, feed real detached `base_u` into second-stage utility."""
    dev = v4_in.card_bin.device
    ac_ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    with ac_ctx:
        t_out = normalize_v4_output(teacher(v4_in, policy_only=False))
    if _model_uses_base_u_residual(teacher, default=False) and t_out.value_logits is not None:
        t_bu = value_head_expected_u01_4seat_gpu(
            t_out.value_logits.detach(),
            octx,
            scores_rel,
            util_table,
            n_samples=n_u_samples,
            target_score=target_score,
            rules_id=rules_id,
            generator=generator,
        )
        sctx_bu = v4_in.score_ctx.clone()
        sctx_bu[:, :4] = t_bu.to(sctx_bu.dtype).clamp(0.0, 1.0)
        v4_bu = V4TeacherInputs(
            card_bin=v4_in.card_bin,
            domain_mask=v4_in.domain_mask,
            card_played_actor=v4_in.card_played_actor,
            card_played_trick=v4_in.card_played_trick,
            card_played_pos=v4_in.card_played_pos,
            hist_card=v4_in.hist_card,
            hist_actor=v4_in.hist_actor,
            hist_trick=v4_in.hist_trick,
            hist_pos=v4_in.hist_pos,
            hist_flags=v4_in.hist_flags,
            hist_valid=v4_in.hist_valid,
            global_feats=v4_in.global_feats,
            score_ctx=sctx_bu,
            legal_mask=v4_in.legal_mask,
            tactical_24=v4_in.tactical_24,
            base_u=t_bu,
            hist_all_valid=v4_in.hist_all_valid,
        )
        with ac_ctx:
            t_out = normalize_v4_output(teacher(v4_bu, policy_only=False))
    return t_out


@torch.no_grad()
def _collect_distill_rollout(
    teacher: nn.Module,
    play_v10: nn.Module | None,
    pass_v10: nn.Module,
    human_play: nn.Module | None,
    human_pass,
    util_table: GPUUtilityTable,
    *,
    B: int,
    rules_id: int,
    target_score: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    generator: torch.Generator,
    teacher_frac_of_sim: float = 50.0 / 65.0,
    teacher_rollout_temp: float = 0.75,
) -> dict[str, Any]:
    """Generate fresh mixed on-policy V4C teacher (~77% of sim -> 50% total) + human/heuristic (~23% -> 15% total)
    rollouts and label sampled plies with frozen V4 Teacher outputs.
    """
    tb = _EnvTables.get(device)
    hp_rid = int(getattr(human_play, "ihbn_rules_id", rules_id)) if human_play is not None else rules_id

    pre, pdir, mscores = deal_hands_gpu(B, device, rules_id=rules_id, target_score=target_score, generator=generator)
    passes = _choose_passes_with_net(
        pass_v10, pre, pdir, mscores, target_score, rules_id, explore_eps=0.10, generator=generator
    )
    n_teacher = max(1, min(B, int(round(B * float(teacher_frac_of_sim)))))
    n_rem = B - n_teacher
    n_hum = (n_rem * 3) // 5 if human_play is not None else (n_rem // 2)
    teacher_sl = slice(0, n_teacher)
    hum_sl = slice(n_teacher, n_teacher + n_hum)
    heur_sl = slice(n_teacher + n_hum, B)

    # Mix human passes into half of teacher rollouts + all human-clone rollouts for realistic pass coverage
    t_hum_pass_start = n_teacher // 2
    if t_hum_pass_start < n_teacher:
        passes[t_hum_pass_start:n_teacher, 1:] = sample_perturbed_human_passes(
            human_pass, pre[t_hum_pass_start:n_teacher], pdir[t_hum_pass_start:n_teacher], generator=generator
        )[:, 1:]
    if hum_sl.stop > hum_sl.start:
        passes[hum_sl, 1:] = sample_perturbed_human_passes(
            human_pass, pre[hum_sl], pdir[hum_sl], generator=generator
        )[:, 1:]
    if heur_sl.stop > heur_sl.start:
        passes[heur_sl, 1:] = heuristic_pass_gpu(pre[heur_sl], pdir[heur_sl])[:, 1:]

    state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)
    teacher_v13 = bool(getattr(getattr(teacher, "cfg", None), "v13_mode", False))
    tracker = _IncrementalV4Tracker(B, device, v13_mode=teacher_v13)
    hum_view = state.batch_view(hum_sl) if hum_sl.stop > hum_sl.start else None
    heur_view = state.batch_view(heur_sl) if heur_sl.stop > heur_sl.start else None
    ac_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    # Sample 12 diverse plies across tricks 0..11 (always ensuring coverage across early/mid/endgame)
    chosen_plies = sorted(torch.randperm(48, device=device, generator=generator)[:12].tolist())
    ply_set = set(chosen_plies)

    rec_d208, rec_s106, rec_tac, rec_trsp, rec_sctx = [], [], [], [], []
    rec_legal, rec_dom_b, rec_dom_u8, rec_owner, rec_abs_rel = [], [], [], [], []
    rec_t_pol, rec_t_val, rec_t_u, rec_t_bel = [], [], [], []
    rec_oh, rec_oth, rec_ocw, rec_oqc, rec_oqb = [], [], [], [], []
    rec_scores_rel, rec_tgt, rec_ti = [], [], []

    # Half of teacher cohort uses argmax, half samples at temperature for broad on-policy support
    n_t_argmax = n_teacher // 2
    tgt_vec = torch.full((B,), int(target_score), device=device, dtype=torch.int32)

    for ply in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        c_sp = s106[:, :52]
        dom_u8 = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
        v4_in = tracker.extract_step(state, legal, tac24, dom_u8, out_known=True, in_known=True)

        teacher_pol_for_act: torch.Tensor | None = None
        if ply in ply_set:
            actor = state.current_actor
            abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
            scores_rel = state.match_scores.gather(1, abs_of_rel).to(torch.int32)
            my_h = state.hands[state.b_idx, actor]
            unseen = (~my_h) & (~state.played_bool)
            own = torch.where(
                unseen, (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            tr_sp = extract_trick_rel_sparse_from_history(
                v4_in.hist_card,
                v4_in.hist_actor,
                v4_in.hist_trick,
                v4_in.hist_pos,
                v4_in.hist_flags,
                v4_in.hist_valid,
                passed_out_mask=v4_in.card_bin[:, :, 1] > 0.5,
                passed_in_mask=v4_in.card_bin[:, :, 2] > 0.5,
            )
            octx = outcome_context_gpu(state, seat=None)
            t_out = _teacher_forward_calibrated(
                teacher, v4_in, octx, scores_rel, tgt_vec, util_table,
                rules_id=rules_id, amp_dtype=amp_dtype, generator=generator,
            )
            teacher_pol_for_act = t_out.policy_logits.float()[teacher_sl]

            rec_d208.append(d208)
            rec_s106.append(s106)
            rec_tac.append(tac24)
            rec_trsp.append(tr_sp)
            rec_sctx.append(v4_in.score_ctx)
            rec_legal.append(legal)
            rec_dom_b.append(v4_in.domain_mask)
            rec_dom_u8.append(dom_u8)
            rec_owner.append(own)
            rec_abs_rel.append(abs_of_rel)
            rec_t_pol.append(t_out.policy_logits.float())
            rec_t_val.append(t_out.value_logits.float())
            rec_t_u.append(t_out.utility_pred.float())
            rec_t_bel.append(t_out.belief_logits.float())
            rec_oh.append(octx["h"])
            rec_oth.append(octx["table_hearts"])
            rec_ocw.append(octx["candidate_w"])
            rec_oqc.append(octx["queen_completed"])
            rec_oqb.append(octx["queen_bundled"])
            rec_scores_rel.append(scores_rel)
            rec_tgt.append(tgt_vec)
            rec_ti.append(torch.full((B,), ply // 4, device=device, dtype=torch.uint8))

        # Action selection:
        # 1) Teacher on-policy slice (`0:n_teacher`) driven by frozen V4C Teacher (NOT play_v10!)
        act = torch.empty((B,), device=device, dtype=torch.long)
        if teacher_pol_for_act is None:
            with ac_ctx:
                t_pol_step = normalize_v4_output(
                    teacher(slice_v4_inputs(v4_in, teacher_sl), policy_only=True)
                ).policy_logits.float()
        else:
            t_pol_step = teacher_pol_for_act
        t_masked = t_pol_step.masked_fill(~legal[teacher_sl], -1e9)
        t_act = t_masked.argmax(dim=1)
        if n_t_argmax < n_teacher and teacher_rollout_temp > 0.0:
            sub_logits = (t_pol_step[n_t_argmax:] / float(teacher_rollout_temp)).masked_fill(
                ~legal[n_t_argmax:n_teacher], -1e9
            )
            sub_probs = F.softmax(sub_logits, dim=1)
            t_act[n_t_argmax:] = torch.multinomial(sub_probs, 1, generator=generator).squeeze(1)
        act[teacher_sl] = t_act

        # 2) Human-clone slice (`hum_sl`)
        if hum_sl.stop > hum_sl.start:
            if human_play is not None:
                sp_hp = sparse_for_rules_id(s106[hum_sl], hp_rid, rules_id)
                hp_pol, _ = human_play(d208[hum_sl], sp_hp, tac24[hum_sl], policy_only=True)
                probs = F.softmax(hp_pol.float().masked_fill(~legal[hum_sl], -1e9), dim=1)
                act[hum_sl] = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            else:
                assert hum_view is not None
                hum_view.step_idx = ply
                act[hum_sl] = heuristic_play_gpu(hum_view, legal[hum_sl], exploiter_mode=False)

        # 3) Exploiter / heuristic slice (`heur_sl`)
        if heur_view is not None:
            heur_view.step_idx = ply
            act[heur_sl] = heuristic_play_gpu(heur_view, legal[heur_sl], exploiter_mode=True)

        tracker.record_play(state, act, ply)
        step_gpu(state, act)

    term_u_abs = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
    )
    gt_u = torch.cat([term_u_abs.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_h = torch.cat([state.hearts_taken.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_q = torch.cat([(state.queen_captor.clamp(0, 3) - a[:, 0]) & 3 for a in rec_abs_rel], dim=0)

    _ = play_v10
    return {
        "d208": torch.cat(rec_d208, dim=0),
        "s106": torch.cat(rec_s106, dim=0),
        "tac24": torch.cat(rec_tac, dim=0),
        "tr_sp": torch.cat(rec_trsp, dim=0),
        "sctx": torch.cat(rec_sctx, dim=0),
        "legal": torch.cat(rec_legal, dim=0),
        "dom_b": torch.cat(rec_dom_b, dim=0),
        "dom_u8": torch.cat(rec_dom_u8, dim=0),
        "owner": torch.cat(rec_owner, dim=0),
        "t_pol": torch.cat(rec_t_pol, dim=0),
        "t_val": torch.cat(rec_t_val, dim=0),
        "t_u": torch.cat(rec_t_u, dim=0),
        "t_bel": torch.cat(rec_t_bel, dim=0),
        "gt_u": gt_u,
        "gt_h": gt_h,
        "gt_q": gt_q,
        "octx_h": torch.cat(rec_oh, dim=0),
        "octx_th": torch.cat(rec_oth, dim=0),
        "octx_cw": torch.cat(rec_ocw, dim=0),
        "octx_qc": torch.cat(rec_oqc, dim=0),
        "octx_qb": torch.cat(rec_oqb, dim=0),
        "scores_rel": torch.cat(rec_scores_rel, dim=0),
        "target_score": torch.cat(rec_tgt, dim=0),
        "trick_idx": torch.cat(rec_ti, dim=0),
    }


@torch.no_grad()
def _label_playok_train_chunk(
    teacher: nn.Module,
    playok_train: PlayOKV4Cache,
    n_states: int,
    util_table: GPUUtilityTable,
    *,
    rules_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    generator: torch.Generator,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Sample `n_states` real PlayOK train states and label them on-the-fly with the frozen V4 Teacher."""
    total = int(playok_train.owner.shape[0])
    idx = torch.randint(0, total, (n_states,), device=playok_train.owner.device, generator=generator)
    inp = slice_v4_inputs(playok_train.inp, idx)

    d208 = playok_train.dense_208[idx].to(device=device, dtype=torch.float32)
    s106 = playok_train.sparse_106[idx].to(device=device, dtype=torch.long)
    tac24 = inp.tactical_24.to(device=device, dtype=torch.float32)
    tr_sp = extract_trick_rel_sparse_from_history(
        inp.hist_card.to(device),
        inp.hist_actor.to(device),
        inp.hist_trick.to(device),
        inp.hist_pos.to(device),
        inp.hist_flags.to(device),
        inp.hist_valid.to(device),
        passed_out_mask=inp.card_bin[:, :, 1].to(device) > 0.5,
        passed_in_mask=inp.card_bin[:, :, 2].to(device) > 0.5,
    )
    sctx = inp.score_ctx.to(device=device, dtype=torch.float32)
    legal = inp.legal_mask.to(device=device, dtype=torch.bool)
    dom_b = inp.domain_mask.to(device=device, dtype=torch.bool)
    dom_u8 = playok_train.dom_mask[idx].to(device=device, dtype=torch.uint8)
    owner = playok_train.owner[idx].to(device=device, dtype=torch.int8)
    gt_u = playok_train.target_u01[idx].to(device=device, dtype=torch.float32)
    gt_h = playok_train.hearts_rel[idx].to(device=device, dtype=torch.long)
    gt_q = playok_train.queen_rel[idx].to(device=device, dtype=torch.long)
    oh = playok_train.octx_h[idx].to(device=device, dtype=torch.long)
    oth = playok_train.octx_th[idx].to(device=device, dtype=torch.long)
    ocw = playok_train.octx_cw[idx].to(device=device, dtype=torch.bool)
    oqc = playok_train.octx_qc[idx].to(device=device, dtype=torch.long)
    oqb = playok_train.octx_qb[idx].to(device=device, dtype=torch.bool)
    ti = playok_train.trick_idx[idx].to(device=device, dtype=torch.uint8)
    scores_rel, tgt_scores = _recover_scores_and_target_from_global_feats(inp.global_feats.to(device))

    t_pol_l, t_val_l, t_u_l, t_bel_l = [], [], [], []
    for s0 in range(0, n_states, chunk_size):
        s1 = min(n_states, s0 + chunk_size)
        sl = slice(s0, s1)
        sub_in = slice_v4_inputs(inp, sl)
        sub_octx = {
            "h": oh[sl],
            "table_hearts": oth[sl],
            "candidate_w": ocw[sl],
            "queen_completed": oqc[sl],
            "queen_bundled": oqb[sl],
        }
        t_out = _teacher_forward_calibrated(
            teacher, sub_in, sub_octx, scores_rel[sl], tgt_scores[sl], util_table,
            rules_id=rules_id, amp_dtype=amp_dtype, generator=generator,
        )
        t_pol_l.append(t_out.policy_logits.float())
        t_val_l.append(t_out.value_logits.float())
        t_u_l.append(t_out.utility_pred.float())
        t_bel_l.append(t_out.belief_logits.float())

    return {
        "d208": d208,
        "s106": s106,
        "tac24": tac24,
        "tr_sp": tr_sp,
        "sctx": sctx,
        "legal": legal,
        "dom_b": dom_b,
        "dom_u8": dom_u8,
        "owner": owner,
        "t_pol": torch.cat(t_pol_l, dim=0),
        "t_val": torch.cat(t_val_l, dim=0),
        "t_u": torch.cat(t_u_l, dim=0),
        "t_bel": torch.cat(t_bel_l, dim=0),
        "gt_u": gt_u,
        "gt_h": gt_h,
        "gt_q": gt_q,
        "octx_h": oh,
        "octx_th": oth,
        "octx_cw": ocw,
        "octx_qc": oqc,
        "octx_qb": oqb,
        "scores_rel": scores_rel,
        "target_score": tgt_scores,
        "trick_idx": ti,
    }


def _concat_distill_pools(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([a[k], b[k]], dim=0) for k in a}


# ---------------------------------------------------------------------------
# 4. Automated Quantized Evaluation on `playok_val` & `self_val`
# ---------------------------------------------------------------------------


@torch.no_grad()
def _build_distill_self_val_rich(
    play_v10: nn.Module,
    pass_v10: nn.Module,
    human_pass,
    util_table: GPUUtilityTable,
    device: torch.device,
    *,
    n_games: int = 128,
    rules_id: int = 3,
    target_score: int = 75,
    seed: int = 5555,
    plies: tuple[int, ...] = (8, 16, 24, 32, 40),
    v13_mode: bool = False,
) -> dict[str, Any]:
    """Fixed-seed held-out validation set (including exact Trick 8 = ply 32) with full `octx` & `scores_rel`."""
    gen = torch.Generator(device=device).manual_seed(seed)
    tb = _EnvTables.get(device)
    p_rid = int(getattr(play_v10, "ihbn_rules_id", rules_id))

    pre, pdir, mscores = deal_hands_gpu(n_games, device, rules_id=rules_id, target_score=target_score, generator=gen)
    passes = _choose_passes_with_net(
        pass_v10, pre, pdir, mscores, target_score, rules_id, explore_eps=0.0, generator=gen
    )
    half = n_games // 2
    if human_pass is not None and half < n_games:
        passes[half:, 1:] = human_pass.sample(pre[half:], pdir[half:], generator=gen)[:, 1:]
    state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)

    ply_set = set(plies)
    snaps: list[dict[str, Any]] = []
    for ply in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        sp_p = sparse_for_rules_id(s106, p_rid, rules_id)
        pol, _ = play_v10(d208, sp_p, tac24, policy_only=True)
        if ply in ply_set:
            actor = state.current_actor
            abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
            scores_rel = state.match_scores.gather(1, abs_of_rel).to(torch.int32)
            my_h = state.hands[state.b_idx, actor]
            unseen = (~my_h) & (~state.played_bool)
            own = torch.where(
                unseen, (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            c_sp = s106[:, :52]
            dom_u8 = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
            v4_in, tr_sp = extract_v4_teacher_inputs_from_state(
                state, seat=None, legal_mask=legal, tactical_24=tac24, out_known=True, in_known=True, v13_mode=v13_mode
            )
            octx = outcome_context_gpu(state, seat=None)
            snaps.append(
                {
                    "inp": v4_in,
                    "d208": d208,
                    "s106": s106,
                    "tac24": tac24,
                    "tr_sp": tr_sp,
                    "legal": legal,
                    "owner": own,
                    "dom_u8": dom_u8,
                    "abs_of_rel": abs_of_rel.clone(),
                    "scores_rel": scores_rel,
                    "target_score": torch.full((n_games,), int(target_score), device=device, dtype=torch.int32),
                    "trick_idx": torch.full((n_games,), ply // 4, device=device, dtype=torch.uint8),
                    "octx_h": octx["h"],
                    "octx_th": octx["table_hearts"],
                    "octx_cw": octx["candidate_w"],
                    "octx_qc": octx["queen_completed"],
                    "octx_qb": octx["queen_bundled"],
                }
            )
        act = pol.masked_fill(~legal, -1e9).argmax(dim=1)
        step_gpu(state, act)

    term_u_abs = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
    )
    from v12_online_train import concat_v4_inputs

    return {
        "inp": concat_v4_inputs([s["inp"] for s in snaps]),
        "d208": torch.cat([s["d208"] for s in snaps], dim=0),
        "s106": torch.cat([s["s106"] for s in snaps], dim=0),
        "tac24": torch.cat([s["tac24"] for s in snaps], dim=0),
        "tr_sp": torch.cat([s["tr_sp"] for s in snaps], dim=0),
        "legal": torch.cat([s["legal"] for s in snaps], dim=0),
        "owner": torch.cat([s["owner"] for s in snaps], dim=0),
        "dom_u8": torch.cat([s["dom_u8"] for s in snaps], dim=0),
        "gt_u": torch.cat([term_u_abs.gather(1, s["abs_of_rel"]) for s in snaps], dim=0),
        "scores_rel": torch.cat([s["scores_rel"] for s in snaps], dim=0),
        "target_score": torch.cat([s["target_score"] for s in snaps], dim=0),
        "trick_idx": torch.cat([s["trick_idx"] for s in snaps], dim=0),
        "octx_h": torch.cat([s["octx_h"] for s in snaps], dim=0),
        "octx_th": torch.cat([s["octx_th"] for s in snaps], dim=0),
        "octx_cw": torch.cat([s["octx_cw"] for s in snaps], dim=0),
        "octx_qc": torch.cat([s["octx_qc"] for s in snaps], dim=0),
        "octx_qb": torch.cat([s["octx_qb"] for s in snaps], dim=0),
    }


@torch.no_grad()
def evaluate_quantized_v4_student(
    quant_student: PlayNetV4Student,
    teacher: nn.Module,
    dataset: dict[str, Any] | PlayOKV4Cache,
    util_table: GPUUtilityTable,
    *,
    rules_id: int = 3,
    amp_dtype: torch.dtype | None = None,
    chunk_size: int = 512,
    use_base_u: bool = True,
    seed: int = 12345,
) -> dict[str, Any]:
    """Comprehensive quantized INT8 evaluation of `PlayNetV4Student` against Teacher + GT labels.

    Reports:
      - `pol_top1_vs_teacher`, `pol_kl_vs_teacher` (non-forced turns)
      - `val_t8_brier`, `val_t8_rmse` (Trick-8 utility Brier/MSE & RMSE vs GT)
      - `val_all_brier`, `val_all_rmse`, `val_vs_teacher_rmse`
      - `belief_dp_nll`, `belief_ce`, `qs_brier`, `qs_top1`, `qs_n`
      - `moon_threat_qs_brier`, `moon_threat_qs_n` (`>=10` pts single-seat moon threat)
      - `moon_threat_pts4_qs_brier`, `moon_threat_pts4_qs_n` (`>=4` pts single-seat moon threat)
    """
    dev = next(quant_student.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    quant_student.eval()

    if isinstance(dataset, PlayOKV4Cache):
        inp = dataset.inp
        d208 = dataset.dense_208.to(device=dev, dtype=torch.float32)
        s106 = dataset.sparse_106.to(device=dev, dtype=torch.long)
        tac24 = inp.tactical_24.to(device=dev, dtype=torch.float32)
        tr_sp = extract_trick_rel_sparse_from_history(
            inp.hist_card.to(dev),
            inp.hist_actor.to(dev),
            inp.hist_trick.to(dev),
            inp.hist_pos.to(dev),
            inp.hist_flags.to(dev),
            inp.hist_valid.to(dev),
            passed_out_mask=inp.card_bin[:, :, 1].to(dev) > 0.5,
            passed_in_mask=inp.card_bin[:, :, 2].to(dev) > 0.5,
        )
        legal = inp.legal_mask.to(device=dev, dtype=torch.bool)
        dom_b = inp.domain_mask.to(device=dev, dtype=torch.bool)
        dom_u8 = dataset.dom_mask.to(device=dev, dtype=torch.uint8)
        owner = dataset.owner.to(device=dev, dtype=torch.int8)
        gt_u = dataset.target_u01.to(device=dev, dtype=torch.float32)
        oh = dataset.octx_h.to(device=dev, dtype=torch.long)
        oth = dataset.octx_th.to(device=dev, dtype=torch.long)
        ocw = dataset.octx_cw.to(device=dev, dtype=torch.bool)
        oqc = dataset.octx_qc.to(device=dev, dtype=torch.long)
        oqb = dataset.octx_qb.to(device=dev, dtype=torch.bool)
        ti = dataset.trick_idx.to(device=dev, dtype=torch.uint8)
        scores_rel, tgt_scores = _recover_scores_and_target_from_global_feats(inp.global_feats.to(dev))
    else:
        inp = dataset["inp"]
        d208 = dataset["d208"].to(device=dev, dtype=torch.float32)
        s106 = dataset["s106"].to(device=dev, dtype=torch.long)
        tac24 = dataset["tac24"].to(device=dev, dtype=torch.float32)
        tr_sp = dataset["tr_sp"].to(device=dev, dtype=torch.long)
        legal = dataset["legal"].to(device=dev, dtype=torch.bool)
        dom_b = inp.domain_mask.to(device=dev, dtype=torch.bool)
        dom_u8 = dataset["dom_u8"].to(device=dev, dtype=torch.uint8)
        owner = dataset["owner"].to(device=dev, dtype=torch.int8)
        gt_u = dataset["gt_u"].to(device=dev, dtype=torch.float32)
        oh = dataset["octx_h"].to(device=dev, dtype=torch.long)
        oth = dataset["octx_th"].to(device=dev, dtype=torch.long)
        ocw = dataset["octx_cw"].to(device=dev, dtype=torch.bool)
        oqc = dataset["octx_qc"].to(device=dev, dtype=torch.long)
        oqb = dataset["octx_qb"].to(device=dev, dtype=torch.bool)
        ti = dataset["trick_idx"].to(device=dev, dtype=torch.uint8)
        scores_rel = dataset["scores_rel"].to(device=dev, dtype=torch.int32)
        tgt_scores = dataset["target_score"].to(device=dev, dtype=torch.int32)

    M = int(d208.shape[0])
    if M == 0:
        return {"n_states": 0}

    s_pol_l, s_u_l, s_bel_l = [], [], []
    t_pol_l, t_u_l = [], []
    for s0 in range(0, M, chunk_size):
        s1 = min(M, s0 + chunk_size)
        sl = slice(s0, s1)
        sub_in = slice_v4_inputs(inp, sl)
        sub_octx = {
            "h": oh[sl],
            "table_hearts": oth[sl],
            "candidate_w": ocw[sl],
            "queen_completed": oqc[sl],
            "queen_bundled": oqb[sl],
        }
        t_out = _teacher_forward_calibrated(
            teacher, sub_in, sub_octx, scores_rel[sl], tgt_scores[sl], util_table,
            rules_id=rules_id, amp_dtype=amp_dtype, generator=gen, n_u_samples=16,
        )
        s_out, _ = _forward_v4_student_with_base_u(
            quant_student,
            d208[sl], s106[sl], tac24[sl],
            tr_sp=tr_sp[sl],
            sctx=sub_in.score_ctx.to(dev),
            octx=sub_octx,
            scores_rel=scores_rel[sl],
            target_score=tgt_scores[sl],
            util_table=util_table,
            rules_id=rules_id,
            legal_mask=legal[sl],
            domain_mask=dom_b[sl],
            use_base_u=use_base_u,
            n_u_samples=16,
            generator=gen,
        )
        s_pol_l.append(s_out.policy_logits.float())
        s_u_l.append(s_out.utility_pred.float())
        s_bel_l.append(s_out.belief_logits.float())
        t_pol_l.append(t_out.policy_logits.float())
        t_u_l.append(t_out.utility_pred.float())

    s_pol = torch.cat(s_pol_l, dim=0)
    s_u = torch.cat(s_u_l, dim=0)
    s_bel = torch.cat(s_bel_l, dim=0)  # [M, 52, 3]
    t_pol = torch.cat(t_pol_l, dim=0)
    t_u = torch.cat(t_u_l, dim=0)

    # 1. Policy agreement & KL vs Teacher on non-forced turns
    nf = legal.sum(dim=1) >= 2
    if bool(nf.any()):
        pol_top1 = float(
            (
                s_pol[nf].masked_fill(~legal[nf], -1e9).argmax(dim=1)
                == t_pol[nf].masked_fill(~legal[nf], -1e9).argmax(dim=1)
            )
            .float()
            .mean()
            .item()
        )
        pol_kl = float(DistillationLossV4.masked_kl_divergence(s_pol[nf], t_pol[nf], legal[nf]).mean().item())
    else:
        pol_top1, pol_kl = float("nan"), float("nan")

    # 2. Value / Utility Brier & RMSE (overall & Trick-8)
    all_brier = float((s_u - gt_u).square().mean().item())
    all_rmse = math.sqrt(max(0.0, all_brier))
    vs_t_rmse = math.sqrt(max(0.0, float((s_u - t_u).square().mean().item())))
    t8_mask = ti == 8
    t8_n = int(t8_mask.sum().item())
    if t8_n > 0:
        t8_brier = float((s_u[t8_mask] - gt_u[t8_mask]).square().mean().item())
        t8_rmse = math.sqrt(max(0.0, t8_brier))
    else:
        t8_brier, t8_rmse = float("nan"), float("nan")

    # 3. Belief DP NLL, per-card masked CE, Q♠ Brier, and moon_threat Q♠ Brier
    bel_156 = s_bel.reshape(M, 156)
    _, dp_info = exact_dp_belief_loss_gpu(bel_156, owner, dom_u8, return_marginals=True)
    bel_dp_nll = float(dp_info["joint_nll"].double().sum().item()) / max(1.0, float(dp_info["total_cards"]))
    marg = dp_info["marginals"]  # [M, 52, 3]

    unc = (dom_b.sum(dim=-1) >= 2) & (owner >= 0) & (owner < 3)
    if bool(unc.any()):
        s_bel_m = mask_belief_logits(s_bel, dom_b)
        ce_all = F.cross_entropy(s_bel_m.reshape(-1, 3), owner.long().clamp(0, 2).reshape(-1), reduction="none").view(M, 52)
        bel_ce = float((ce_all * unc.float()).sum().item() / unc.float().sum().clamp_min(1.0).item())
    else:
        bel_ce = float("nan")

    d_l = dom_u8.long()
    allowed = torch.stack([(d_l & 1) != 0, (d_l & 2) != 0, (d_l & 4) != 0], dim=2)
    qs_free = (owner[:, QS_INDEX] >= 0) & (allowed[:, QS_INDEX, :].sum(dim=1) >= 2)

    def _qs_slice_metrics(sel: torch.Tensor) -> tuple[float, float, int]:
        m_q = qs_free & sel
        n_q = int(m_q.sum().item())
        if n_q == 0:
            return float("nan"), float("nan"), 0
        p_qs = marg[m_q, QS_INDEX, :]
        own_qs = owner[m_q, QS_INDEX].long().clamp(0, 2)
        y_qs = F.one_hot(own_qs, 3).float()
        brier = float((p_qs - y_qs).square().sum(dim=1).mean().item())
        top1 = float((p_qs.argmax(dim=1) == own_qs).float().mean().item())
        return round(brier, 5), round(top1, 4), n_q

    qs_brier, qs_top1, qs_n = _qs_slice_metrics(torch.ones((M,), device=dev, dtype=torch.bool))
    mt10 = compute_moon_threat_mask(oh, oqc, min_pts=10)
    mt4 = compute_moon_threat_mask(oh, oqc, min_pts=4)
    mt10_brier, mt10_top1, mt10_n = _qs_slice_metrics(mt10)
    mt4_brier, mt4_top1, mt4_n = _qs_slice_metrics(mt4)

    return {
        "n_states": M,
        "pol_top1_vs_teacher": round(pol_top1, 4) if math.isfinite(pol_top1) else None,
        "pol_kl_vs_teacher": round(pol_kl, 5) if math.isfinite(pol_kl) else None,
        "val_t8_n": t8_n,
        "val_t8_brier": round(t8_brier, 6) if math.isfinite(t8_brier) else None,
        "val_t8_rmse": round(t8_rmse, 5) if math.isfinite(t8_rmse) else None,
        "val_all_brier": round(all_brier, 6),
        "val_all_rmse": round(all_rmse, 5),
        "val_vs_teacher_rmse": round(vs_t_rmse, 5),
        "belief_dp_nll": round(bel_dp_nll, 5),
        "belief_ce": round(bel_ce, 5) if math.isfinite(bel_ce) else None,
        "qs_brier": qs_brier if math.isfinite(qs_brier) else None,
        "qs_top1": qs_top1 if math.isfinite(qs_top1) else None,
        "qs_n": qs_n,
        "moon_threat_qs_brier": mt10_brier if math.isfinite(mt10_brier) else None,
        "moon_threat_qs_top1": mt10_top1 if math.isfinite(mt10_top1) else None,
        "moon_threat_qs_n": mt10_n,
        "moon_threat_pts4_qs_brier": mt4_brier if math.isfinite(mt4_brier) else None,
        "moon_threat_pts4_qs_n": mt4_n,
    }


# ---------------------------------------------------------------------------
# 5. Distillation Runners: Mode 1 (Drop-In IHBN v3) & Mode 2 (IHBN v4 Student)
# ---------------------------------------------------------------------------


def _cosine_warmup_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return lr_max * float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def distill_and_export(
    teacher_ckpt: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "both",                   # "v3" | "v4" | "both" | "teacher"
    arch_override: str = "",
    steps: int = 4000,
    rollout_games: int = 512,
    minibatch_size: int = 2048,
    lr: float = 6e-4,
    lr_min: float = 3e-5,
    qat_start_frac: float = 0.70,
    moon_threat_weight: float = 2.5,
    teacher_rollout_temp: float = 0.75,
    playok_mix_frac: float = 0.35,
    rules_id: int = 3,
    target_score: int = 75,
    models_dir: str | Path = REPO_ROOT / "models",
    core_dir: str | Path = REPO_ROOT / "src" / "core",
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    human_bundle_path: str = "",
    human_play_path: str = "",
    device_str: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Distill a trained V4 teacher into IHBN v3 (`belief.ihbn` + `play.ihbn`) and/or IHBN v4 (`play_v4.ihbn`)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        configure_h100_sdpa_for_short_seq()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    gen = torch.Generator(device=device).manual_seed(seed)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mdir = Path(models_dir)

    teacher, teacher_meta = load_v4_teacher_checkpoint(teacher_ckpt, device, arch_override=arch_override)

    # Fast direct teacher-only export (V4A Layout B or native V4C Layout C) — zero distillation overhead!
    if mode == "teacher":
        if not isinstance(teacher, (PlayBeliefTransformerV4, SuitEquivariantAxialHybrid)):
            raise TypeError(
                f"--mode teacher supports PlayBeliefTransformerV4 (V4A) and SuitEquivariantAxialHybrid (V4C), "
                f"got {type(teacher).__name__}"
            )
        t_raw, t_manifest = export_v4_transformer_ihbn(teacher, rules_id=rules_id)
        t_p = out_p / "teacher_v4.ihbn"
        t_p.write_bytes(t_raw)
        (out_p / "teacher_v4_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
        summary: dict[str, Any] = {
            "teacher_ckpt": str(teacher_ckpt),
            "teacher_meta": teacher_meta,
            "mode": mode,
            "steps": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "exports": {
                "v4_transformer": {
                    "teacher_v4_ihbn": str(t_p),
                    "manifest": t_manifest,
                }
            },
        }
        (out_p / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    util_table = GPUUtilityTable(core_dir).to(device)
    play_v10 = frozen_ihbn((mdir / "play.ihbn").read_bytes(), device)
    from v13_league_zoo import load_frozen_pass_ihbn
    pass_v10 = load_frozen_pass_ihbn((mdir / "pass.ihbn").read_bytes(), device)
    human_play = (
        frozen_ihbn(Path(human_play_path).read_bytes(), device)
        if (human_play_path and Path(human_play_path).is_file())
        else None
    )

    # Auto-discover refreshed zero-leakage human corpus & locked val manifest if not explicitly overridden
    default_htrain = REPO_ROOT / "ml" / "data" / "human_hands_train.jsonl"
    default_locked = REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"
    default_bundle = REPO_ROOT / "ml" / "data" / "human_play_v4_bundle.pt"
    eff_htrain = human_train_jsonl or (str(default_htrain) if default_htrain.is_file() else "")
    eff_locked = locked_val_uids_json or (str(default_locked) if default_locked.is_file() else "")
    eff_bundle = human_bundle_path or (str(default_bundle) if default_bundle.is_file() else "")

    teacher_v13 = bool(getattr(getattr(teacher, "cfg", None), "v13_mode", False))
    v12_cfg = V12Config(
        playok_jsonl=playok_jsonl,
        human_train_jsonl=eff_htrain,
        locked_val_uids_json=eff_locked,
        human_bundle_path=eff_bundle,
        models_dir=str(mdir),
        core_dir=str(core_dir),
        v13_mode=teacher_v13,
    )
    playok_train, playok_val, human_pass, playok_info = load_strict_playok_splits(v12_cfg, util_table, device)

    self_val = _build_distill_self_val_rich(
        play_v10, pass_v10, human_pass, util_table, device,
        n_games=128, rules_id=rules_id, target_score=target_score, seed=seed + 5555,
        v13_mode=teacher_v13,
    )

    do_v3 = mode in ("v3", "both")
    do_v4 = mode in ("v4", "both")

    bel_v3: BeliefNetGPU | None = None
    play_v3: PlayNetGPU | None = None
    v4_stu: PlayNetV4Student | None = None
    opt_entries: list[tuple[torch.optim.Optimizer, float]] = []  # (opt, lr_scale)

    if do_v3:
        bel_v3 = BeliefNetGPU().to(device)
        if (mdir / "belief.ihbn").is_file():
            bel_v3.load_from_ihbn(mdir / "belief.ihbn")
        bel_v3.qat = False
        play_v3 = PlayNetGPU(arch="v3", with_aux=False).to(device)
        if (mdir / "play.ihbn").is_file():
            play_v3.load_from_ihbn(mdir / "play.ihbn", allow_wider=True)
        play_v3.qat = False
        opt_entries.append((torch.optim.AdamW(bel_v3.parameters(), lr=lr * 0.5, weight_decay=1e-4), 0.5))
        opt_entries.append((torch.optim.AdamW(play_v3.parameters(), lr=lr * 0.5, weight_decay=1e-4), 0.5))

    if do_v4:
        v4_stu = PlayNetV4Student(V4StudentConfig()).to(device)
        v4_stu.use_base_u_residual = True  # Rust `PlayPolicyValueNet::eval_v4` always feeds `Some(base_u)`!
        if (mdir / "play.ihbn").is_file():
            tmp_v3 = PlayNetGPU(arch="v3", with_aux=False).to(device)
            tmp_v3.load_from_ihbn(mdir / "play.ihbn", allow_wider=True)
            v4_stu.warm_start_from_v3(tmp_v3)
            del tmp_v3
        v4_stu.qat = False
        opt_entries.append((torch.optim.AdamW(v4_stu.parameters(), lr=lr, weight_decay=1e-4), 1.0))

    val_loss_fn = ValueLossGPU().to(device)
    d_weights = DistillationLossWeights()

    warmup_steps = max(1, int(round(steps * 0.05)))
    qat_start_step = max(1, int(round(steps * float(qat_start_frac))))
    use_stu_base_u = _model_uses_base_u_residual(v4_stu, default=True) if v4_stu is not None else True

    buf: dict[str, torch.Tensor] | None = None
    buf_probs: torch.Tensor | None = None
    buf_inv_w: torch.Tensor | None = None
    buf_uses = 0
    max_buf_uses = 0

    for step in range(1, steps + 1):
        # 1. Warmup + Cosine LR schedule
        cur_lr = _cosine_warmup_lr(step, steps, lr, lr_min, warmup_steps)
        for opt, scale in opt_entries:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * scale

        # 2. FP32/BF16 warmup for first 70% of steps -> QAT fine-tune for final 30%
        in_qat = step > qat_start_step
        if bel_v3 is not None:
            bel_v3.qat = in_qat
        if play_v3 is not None:
            play_v3.qat = in_qat
        if v4_stu is not None:
            v4_stu.qat = in_qat

        # 3. Refresh mixed pool (50% V4C Teacher + 35% real playok_train + 15% human-clone/heuristic)
        if buf is None or buf_uses >= max_buf_uses:
            sim_buf = _collect_distill_rollout(
                teacher, play_v10, pass_v10, human_play, human_pass, util_table,
                B=rollout_games, rules_id=rules_id, target_score=target_score,
                device=device, amp_dtype=amp_dtype, generator=gen,
                teacher_frac_of_sim=50.0 / 65.0,
                teacher_rollout_temp=teacher_rollout_temp,
            )
            if playok_train is not None and playok_train.owner.shape[0] > 0 and playok_mix_frac > 0.0:
                n_sim = int(sim_buf["d208"].shape[0])
                pk_frac = min(0.80, max(0.05, float(playok_mix_frac)))
                n_pk = max(1, int(round(n_sim * pk_frac / (1.0 - pk_frac))))
                pk_buf = _label_playok_train_chunk(
                    teacher, playok_train, n_pk, util_table,
                    rules_id=rules_id, device=device, amp_dtype=amp_dtype, generator=gen,
                )
                buf = _concat_distill_pools(sim_buf, pk_buf)
            else:
                buf = sim_buf

            # Moon-threat upsampling (2x-3x) with exact inverse-propensity correction for value_logits
            is_mt = compute_moon_threat_mask(buf["octx_h"], buf["octx_qc"], min_pts=4)
            w_samp = torch.where(is_mt, float(moon_threat_weight), 1.0)
            buf_probs = w_samp / w_samp.sum().clamp_min(1e-8)
            buf_inv_w = 1.0 / w_samp
            buf_uses = 0
            max_buf_uses = max(1, int(buf["d208"].shape[0]) // max(1, minibatch_size))

        # Importance-weighted draw from pool
        idx = torch.multinomial(buf_probs, minibatch_size, replacement=True, generator=gen)
        buf_uses += 1

        d208 = buf["d208"][idx]
        s106 = buf["s106"][idx]
        tac24 = buf["tac24"][idx]
        tr_sp = buf["tr_sp"][idx]
        sctx = buf["sctx"][idx]
        legal = buf["legal"][idx]
        dom_b = buf["dom_b"][idx]
        dom_u8 = buf["dom_u8"][idx]
        owner = buf["owner"][idx]
        t_pol = buf["t_pol"][idx]
        t_val = buf["t_val"][idx]
        t_u = buf["t_u"][idx]
        t_bel = buf["t_bel"][idx]
        gt_u = buf["gt_u"][idx]
        gt_h = buf["gt_h"][idx]
        gt_q = buf["gt_q"][idx]
        scores_rel = buf["scores_rel"][idx]
        tgt_scores = buf["target_score"][idx]
        trick_idx = buf["trick_idx"][idx]
        inv_prop_w = buf_inv_w[idx]
        val_w = inv_prop_w / inv_prop_w.mean().clamp_min(1e-8)  # Unbiased value_logits weighting!
        octx = {
            "h": buf["octx_h"][idx],
            "table_hearts": buf["octx_th"][idx],
            "candidate_w": buf["octx_cw"][idx],
            "queen_completed": buf["octx_qc"][idx],
            "queen_bundled": buf["octx_qb"][idx],
        }

        # 4. Exact C<->D symmetry augmentation strictly on `trick_idx >= 1`
        flip_mask = torch.rand((minibatch_size,), device=device, generator=gen) < 0.5
        d208, s106, tac24, tr_sp, legal, dom_b, dom_u8, owner, t_pol, t_bel = _swap_cd_distill_student_batch(
            d208, s106, tac24, tr_sp, legal, dom_b, dom_u8, owner, t_pol, t_bel, trick_idx, flip_mask
        )

        # Exact legal support masks for value KL (`class_allowed [B,5]`, `comp_allowed [B,144]`)
        cls_allowed, comp_allowed = compute_value_support_masks(octx, val_loss_fn)

        for opt, _ in opt_entries:
            opt.zero_grad(set_to_none=True)

        l_v3_b = 0.0
        l_v3_p = 0.0
        l_v4 = 0.0
        stu_ac = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if (amp_dtype is not None and not in_qat)
            else nullcontext()
        )

        # Mode 1: Drop-in IHBN v3 (BeliefNetGPU + PlayNetGPU)
        if bel_v3 is not None and play_v3 is not None:
            bel_v3.train()
            play_v3.train()
            with stu_ac:
                b_logits = bel_v3(d208, s106)
            loss_b_sk, _ = sinkhorn_belief_loss_gpu(
                b_logits.float(), owner, dom_u8, qs_weight=3.0, brier_weight=1.0, diagnostics=False
            )
            unc = dom_b.sum(dim=-1) >= 2
            kl_b = (
                DistillationLossV4.masked_kl_divergence(b_logits.float().view(-1, 52, 3), t_bel, dom_b) * unc.float()
            ).sum() / unc.float().sum().clamp_min(1.0)
            loss_b = loss_b_sk + 0.5 * kl_b
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(bel_v3.parameters(), 1.0)
            l_v3_b = float(loss_b.detach().item())

            with stu_ac:
                p_logits, v_logits = play_v3(d208, s106, tac24, policy_only=False)
            p_kl = DistillationLossV4.masked_kl_divergence(p_logits.float(), t_pol, legal).mean()
            v_nll = (
                val_loss_fn(
                    v_logits.float(), octx["h"], octx["table_hearts"], octx["candidate_w"],
                    octx["queen_completed"], octx["queen_bundled"], gt_h, gt_q,
                )
                * val_w
            ).mean()
            v_kl = (
                (
                    DistillationLossV4.masked_kl_divergence(v_logits.float()[:, :5], t_val[:, :5], cls_allowed)
                    + DistillationLossV4.masked_kl_divergence(v_logits.float()[:, 5:], t_val[:, 5:], comp_allowed)
                )
                * val_w
            ).mean()
            loss_p = p_kl + 0.35 * v_nll + 0.35 * v_kl
            loss_p.backward()
            torch.nn.utils.clip_grad_norm_(play_v3.parameters(), 1.0)
            l_v3_p = float(loss_p.detach().item())

        # Mode 2: Unified IHBN v4 (`PlayNetV4Student`) with real detached `base_u` & masked value KL
        if v4_stu is not None:
            v4_stu.train()
            with stu_ac:
                s_out, _ = _forward_v4_student_with_base_u(
                    v4_stu,
                    d208, s106, tac24,
                    tr_sp=tr_sp,
                    sctx=sctx,
                    octx=octx,
                    scores_rel=scores_rel,
                    target_score=tgt_scores,
                    util_table=util_table,
                    rules_id=rules_id,
                    legal_mask=legal,
                    domain_mask=dom_b,
                    use_base_u=use_stu_base_u,
                    n_u_samples=8,
                    generator=gen,
                )
            # 1) Policy KL (full moon-threat upsampled emphasis)
            loss_pol_kl = DistillationLossV4.masked_kl_divergence(
                s_out.policy_logits.float(), t_pol, legal, temperature=d_weights.policy_temp
            ).mean()

            # 2) Masked Value NLL + Masked Value KL (importance-weighted by `val_w` -> ZERO class-balance distortion!)
            s_val_f = s_out.value_logits.float()
            loss_val_nll = (
                val_loss_fn(
                    s_val_f, octx["h"], octx["table_hearts"], octx["candidate_w"],
                    octx["queen_completed"], octx["queen_bundled"], gt_h, gt_q,
                )
                * val_w
            ).mean()
            kl_cls = DistillationLossV4.masked_kl_divergence(
                s_val_f[:, :5], t_val[:, :5], cls_allowed, temperature=d_weights.value_temp
            )
            kl_comp = DistillationLossV4.masked_kl_divergence(
                s_val_f[:, 5:], t_val[:, 5:], comp_allowed, temperature=d_weights.value_temp
            )
            loss_val_kl = ((kl_cls + kl_comp) * val_w).mean()

            # 3) Direct Match-Utility Residual MSE (against blended GT + Teacher U01)
            u_target = (1.0 - d_weights.util_teacher_blend) * gt_u + d_weights.util_teacher_blend * t_u
            loss_util_mse = (s_out.utility_pred.float() - u_target).square().mean()

            # 4) Domain-masked Belief NLL + KL + Capacity-Calibrated Sinkhorn
            s_bel_f = s_out.belief_logits.float()
            unc = dom_b.sum(dim=-1) >= 2
            valid_card = unc & (owner >= 0) & (owner < 3)
            s_bel_m = mask_belief_logits(s_bel_f, dom_b)
            ce_all = F.cross_entropy(
                s_bel_m.reshape(-1, 3), owner.long().clamp(0, 2).reshape(-1), reduction="none"
            ).view(-1, 52)
            loss_bel_nll = (ce_all * valid_card.float()).sum() / valid_card.float().sum().clamp_min(1.0)
            kl_cards = DistillationLossV4.masked_kl_divergence(
                s_bel_f, t_bel, dom_b, temperature=d_weights.belief_temp
            )
            loss_bel_kl = (kl_cards * unc.float()).sum() / unc.float().sum().clamp_min(1.0)
            sk_s, _ = sinkhorn_belief_loss_gpu(
                s_bel_f.reshape(-1, 156), owner, dom_u8, qs_weight=3.0, brier_weight=1.0, diagnostics=False
            )

            loss_stu = (
                d_weights.w_policy_kl * loss_pol_kl
                + d_weights.w_value_nll * loss_val_nll
                + d_weights.w_value_kl * loss_val_kl
                + d_weights.w_utility_mse * loss_util_mse
                + d_weights.w_belief_nll * loss_bel_nll
                + d_weights.w_belief_kl * loss_bel_kl
                + 0.5 * sk_s
            )
            loss_stu.backward()
            torch.nn.utils.clip_grad_norm_(v4_stu.parameters(), 1.0)
            l_v4 = float(loss_stu.detach().item())

        for opt, _ in opt_entries:
            opt.step()

        if step % max(1, steps // 10) == 0 or step == steps or step == qat_start_step + 1:
            phase = "QAT" if in_qat else "FP/BF16"
            print(
                f"[distill step {step:4d}/{steps} {phase:7s} lr={cur_lr:.2e}] "
                f"v3_bel={l_v3_b:.4f} v3_play={l_v3_p:.4f} v4_stu={l_v4:.4f}",
                flush=True,
            )

    # Export & verify quantized binaries
    summary: dict[str, Any] = {
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_meta": teacher_meta,
        "mode": mode,
        "steps": steps,
        "minibatch_size": minibatch_size,
        "lr": lr,
        "lr_min": lr_min,
        "qat_start_frac": qat_start_frac,
        "moon_threat_weight": moon_threat_weight,
        "playok_mix_frac": playok_mix_frac if playok_train is not None else 0.0,
        "use_base_u_residual": use_stu_base_u,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "playok_info": playok_info,
        "exports": {},
    }

    if bel_v3 is not None and play_v3 is not None:
        bel_raw = bel_v3.export_ihbn(rules_id)
        ihbn_mod.read_ihbn(bel_raw)
        play_raw = play_v3.export_ihbn(rules_id)
        ihbn_mod.read_ihbn(play_raw)
        bel_p = out_p / "belief.ihbn"
        play_p = out_p / "play.ihbn"
        bel_p.write_bytes(bel_raw)
        play_p.write_bytes(play_raw)

        bel_q = frozen_ihbn(bel_raw, device)
        v3_eval = {
            "self_val": _exact_belief_metrics(bel_q(self_val["d208"], self_val["s106"]), self_val["owner"], self_val["dom_u8"])
        }
        if playok_val is not None:
            v3_eval["playok_val"] = _exact_belief_metrics(
                bel_q(playok_val.dense_208.float(), playok_val.sparse_106.long()),
                playok_val.owner,
                playok_val.dom_mask,
            )
        summary["exports"]["v3"] = {
            "belief_ihbn": str(bel_p),
            "belief_bytes": len(bel_raw),
            "play_ihbn": str(play_p),
            "play_bytes": len(play_raw),
            "quantized_belief_eval": v3_eval,
        }

    if v4_stu is not None:
        v4_raw, manifest = export_v4_student_ihbn(v4_stu, rules_id=rules_id)
        v4_p = out_p / "play_v4.ihbn"
        v4_p.write_bytes(v4_raw)
        (out_p / "play_v4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        parity = verify_v4_student_int8_parity(v4_stu, v4_raw, util_table=util_table, rules_id=rules_id)

        # Automated quantitative quantized INT8 eval on `self_val` + `playok_val`
        quant_stu = frozen_v4_student_ihbn(v4_raw, device)
        quant_eval: dict[str, Any] = {
            "self_val": evaluate_quantized_v4_student(
                quant_stu, teacher, self_val, util_table,
                rules_id=rules_id, amp_dtype=amp_dtype, use_base_u=use_stu_base_u,
            )
        }
        if playok_val is not None and playok_val.owner.shape[0] > 0:
            quant_eval["playok_val"] = evaluate_quantized_v4_student(
                quant_stu, teacher, playok_val, util_table,
                rules_id=rules_id, amp_dtype=amp_dtype, use_base_u=use_stu_base_u,
            )
        print(f"[distill quantized eval] {json.dumps(quant_eval, indent=2)}", flush=True)

        summary["exports"]["v4"] = {
            "play_v4_ihbn": str(v4_p),
            "manifest": manifest,
            "int8_parity": parity,
            "quantized_eval": quant_eval,
        }

    # Layout B / Layout C direct INT8 export for Rust search-root `V4TransformerNet`
    if mode in ("v4", "both", "teacher") and isinstance(
        teacher, (PlayBeliefTransformerV4, SuitEquivariantAxialHybrid)
    ):
        t_raw, t_manifest = export_v4_transformer_ihbn(teacher, rules_id=rules_id)
        t_p = out_p / "teacher_v4.ihbn"
        t_p.write_bytes(t_raw)
        (out_p / "teacher_v4_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
        summary["exports"]["v4_transformer"] = {
            "teacher_v4_ihbn": str(t_p),
            "manifest": t_manifest,
        }

    (out_p / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


@torch.no_grad()
def verify_v4_student_int8_parity(
    student: PlayNetV4Student,
    raw_ihbn_v4: bytes,
    *,
    util_table: GPUUtilityTable | None = None,
    rules_id: int = 3,
) -> dict[str, Any]:
    """Verify bit-level INT8 parity between `PlayNetV4Student(qat=True)` and `v4_student_int8_forward`
    with real detached `base_u` fed into `score_ctx[:, :4]` and `compose_utility_residual`!
    """
    parsed = read_ihbn_v4(raw_ihbn_v4)
    stu_cpu = PlayNetV4Student(student.cfg).cpu().eval()
    stu_cpu.load_state_dict(student.state_dict())
    stu_cpu.qat = True

    pre, pdir, scores = deal_hands_gpu(2, torch.device("cpu"), rules_id=rules_id, target_score=75)
    st = apply_passes_gpu(pre, pdir, None, scores, rules_id=rules_id, target_score=75)
    for _ in range(14):
        leg = legal_mask_gpu(st)
        step_gpu(st, leg.long().argmax(dim=1))
    leg = legal_mask_gpu(st)
    d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=leg)
    t_in, tr_sp = extract_v4_teacher_inputs_from_state(st, seat=None, legal_mask=leg, tactical_24=tac24)

    # Compute realistic detached base_u for parity check (mirrors Rust `nnue.rs::eval_v4`)
    if util_table is not None:
        ut_cpu = GPUUtilityTable(REPO_ROOT / "src" / "core").cpu()
    else:
        ut_cpu = GPUUtilityTable(REPO_ROOT / "src" / "core").cpu()
    octx = outcome_context_gpu(st, seat=None)
    octx_1 = {k: v[:1] for k, v in octx.items()}
    tb = _EnvTables.get(torch.device("cpu"))
    actor = st.current_actor[:1]
    abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
    scores_rel_1 = st.match_scores[:1].gather(1, abs_of_rel).to(torch.int32)

    gen = torch.Generator(device=torch.device("cpu")).manual_seed(77)
    out_pt, base_u = _forward_v4_student_with_base_u(
        stu_cpu,
        d208[:1], s106[:1], tac24[:1],
        tr_sp=tr_sp[:1],
        sctx=t_in.score_ctx[:1],
        octx=octx_1,
        scores_rel=scores_rel_1,
        target_score=75,
        util_table=ut_cpu,
        rules_id=rules_id,
        legal_mask=leg[:1],
        domain_mask=t_in.domain_mask[:1],
        use_base_u=True,
        n_u_samples=8,
        generator=gen,
    )
    assert base_u is not None
    sctx_ref = t_in.score_ctx[:1].clone()
    sctx_ref[:, :4] = base_u.clamp(0.0, 1.0)

    can_idx = d208[0].nonzero(as_tuple=False).ravel().tolist() + [
        int(v) for v in s106[0].tolist() if int(v) < PLAY_BAG_ROWS
    ]
    tr_idx = [int(v) for v in tr_sp[0].tolist() if int(v) < TRICK_REL_BAG_ROWS]
    out_ref = v4_student_int8_forward(
        parsed, can_idx, tr_idx, sctx_ref[0].numpy(), tac24[0].numpy()
    )

    pol_diff = float(np.max(np.abs(out_pt.policy_logits[0].numpy() - out_ref["policy_logits"])))
    val_diff = float(np.max(np.abs(out_pt.value_logits[0].numpy() - out_ref["value_logits"])))
    util_diff = float(np.max(np.abs(out_pt.utility_residual[0].numpy() - out_ref["utility_residual"])))
    bel_diff = float(np.max(np.abs(out_pt.belief_logits[0].numpy() - out_ref["belief_logits"])))
    ref_u_pred = compose_utility_residual(
        torch.from_numpy(out_ref["utility_residual"]).unsqueeze(0),
        base_u=base_u,
        mode=stu_cpu.cfg.utility_mode,
    )[0].numpy()
    util_pred_diff = float(np.max(np.abs(out_pt.utility_pred[0].numpy() - ref_u_pred)))
    max_diff = max(pol_diff, val_diff, util_diff, util_pred_diff, bel_diff)
    assert max_diff < 5e-3, f"IHBN v4 INT8 parity drift too large: {max_diff}"
    return {
        "policy_max_diff": round(pol_diff, 6),
        "value_max_diff": round(val_diff, 6),
        "utility_max_diff": round(util_diff, 6),
        "utility_pred_max_diff": round(util_pred_diff, 6),
        "belief_max_diff": round(bel_diff, 6),
        "ok": True,
    }


def run_self_test() -> dict[str, Any]:
    """Fast CPU self-test for IHBN v4 Layout A (Student), Layout B (V4A), & Layout C (V4C) (<3s)."""
    torch.manual_seed(0)
    stu = PlayNetV4Student(V4StudentConfig())
    raw_a, man_a = export_v4_student_ihbn(stu, rules_id=3)
    parity_a = verify_v4_student_int8_parity(stu, raw_a)

    t_cfg = V4TeacherConfig(d_model=256, n_heads=4, d_ff=768, n_hist_layers=2, n_card_layers=4, pad_seq_multiple=8)
    teacher = PlayBeliefTransformerV4(t_cfg)
    raw_b, man_b = export_v4_transformer_ihbn(teacher, rules_id=3)
    parsed_b = read_ihbn_v4(raw_b)
    assert parsed_b["model_kind"] == MODEL_KIND_PLAY_TRANSFORMER
    assert parsed_b["arch_id"] == ARCH_ID_PLAY_V4_TRANSFORMER
    assert len(parsed_b["descriptors"]) == man_b["num_descriptors"]
    assert int(parsed_b["descriptors"][0]["words"][12]) == 3

    c_cfg = V4CConfig(
        d_model=384, n_heads=6, d_ff=960,
        n_stem_blocks=3, n_axial_layers=1, n_hist_layers=1, n_card_layers=3,
        pad_seq_multiple=8, strict_cd_equivariance=True,
    )
    teacher_c = SuitEquivariantAxialHybrid(c_cfg)
    raw_c, man_c = export_v4_transformer_ihbn(teacher_c, rules_id=3)
    parsed_c = read_ihbn_v4(raw_c)
    assert parsed_c["model_kind"] == MODEL_KIND_PLAY_TRANSFORMER
    assert parsed_c["arch_id"] == ARCH_ID_PLAY_V4C_AXIAL
    assert len(parsed_c["descriptors"]) == man_c["num_descriptors"]
    assert int(parsed_c["descriptors"][0]["words"][15]) == 3
    assert int(parsed_c["descriptors"][0]["words"][16]) == man_c["util_res_flags"]
    assert int(parsed_c["descriptors"][0]["words"][17]) == int(teacher_c.grid_in_proj.weight.shape[1])

    # Verify v13 `use_base_u_residual=True` auto-export into OP_META_U32[16] == 1
    teacher_c.use_base_u_residual = True
    raw_c13, man_c13 = export_v4_transformer_ihbn(teacher_c, rules_id=3)
    parsed_c13 = read_ihbn_v4(raw_c13)
    assert int(parsed_c13["descriptors"][0]["words"][16]) == 1
    assert man_c13["util_res_flags"] == 1
    return {
        "layout_a_student": {
            "bytes": man_a["file_bytes"],
            "descriptors": man_a["num_descriptors"],
            "util_res_flags": man_a["util_res_flags"],
            "parity": parity_a,
        },
        "layout_b_transformer": {
            "bytes": man_b["file_bytes"],
            "descriptors": man_b["num_descriptors"],
            "n_reg_tokens": man_b["n_reg_tokens"],
            "params": man_b["params"],
            "exact_rust_root_parity": man_b["exact_rust_root_parity"],
            "ok": True,
        },
        "layout_c_v4c_axial": {
            "bytes": man_c["file_bytes"],
            "descriptors": man_c["num_descriptors"],
            "n_reg_tokens": man_c["n_reg_tokens"],
            "util_res_flags": man_c["util_res_flags"],
            "util_res_flags_v13": man_c13["util_res_flags"],
            "grid_feat_dim": man_c["grid_feat_dim"],
            "params": man_c["params"],
            "strict_cd_equivariance": man_c["strict_cd_equivariance"],
            "exact_rust_root_parity": man_c["exact_rust_root_parity"],
            "ok": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IronHeart V4 Teacher -> IHBN v3 / v4 Distillation & Export")
    ap.add_argument("--teacher-ckpt", default="", help="Path to trained v12/v13 teacher checkpoint (best_v12.pt)")
    ap.add_argument("--arch", default="", help="Optional architecture override")
    ap.add_argument("--mode", choices=("v3", "v4", "both", "teacher"), default="both")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--rollout-games", type=int, default=512)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--qat-start-frac", type=float, default=0.70)
    ap.add_argument("--moon-threat-weight", type=float, default=2.5)
    ap.add_argument("--teacher-rollout-temp", type=float, default=0.75)
    ap.add_argument("--playok-mix-frac", type=float, default=0.35)
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    ap.add_argument("--core-dir", default=str(REPO_ROOT / "src" / "core"))
    ap.add_argument("--playok-jsonl", default="")
    ap.add_argument("--human-train-jsonl", default="")
    ap.add_argument("--locked-val-uids", default="")
    ap.add_argument("--human-bundle-path", default="")
    ap.add_argument("--human-play-path", default="")
    ap.add_argument("--out-dir", default="ml/checkpoints/v12_export")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true", help="Run fast IHBN v4 round-trip & parity test")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if not args.teacher_ckpt:
        ap.error("--teacher-ckpt is required unless --self-test is set")

    res = distill_and_export(
        args.teacher_ckpt,
        args.out_dir,
        mode=args.mode,
        arch_override=args.arch,
        steps=args.steps,
        rollout_games=args.rollout_games,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        qat_start_frac=args.qat_start_frac,
        moon_threat_weight=args.moon_threat_weight,
        teacher_rollout_temp=args.teacher_rollout_temp,
        playok_mix_frac=args.playok_mix_frac,
        models_dir=args.models_dir,
        core_dir=args.core_dir,
        playok_jsonl=args.playok_jsonl,
        human_train_jsonl=args.human_train_jsonl,
        locked_val_uids_json=args.locked_val_uids,
        human_bundle_path=args.human_bundle_path,
        human_play_path=args.human_play_path,
        device_str=args.device,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
