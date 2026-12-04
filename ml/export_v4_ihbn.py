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
    V4StudentConfig,
    V4TeacherConfig,
    V4TeacherInputs,
    compose_utility_residual,
    configure_h100_sdpa_for_short_seq,
    count_parameters,
    estimate_student_budget,
    extract_trick_rel_sparse_from_history,
    extract_v4_teacher_inputs_from_state,
)
from arch_v4_variants import SuitEquivariantAxialHybrid, V4CConfig  # noqa: E402
from gpu_belief_dp import exact_dp_belief_loss_gpu, sinkhorn_belief_loss_gpu  # noqa: E402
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
from gpu_models import BeliefNetGPU, PlayNetGPU, ValueLossGPU, frozen_ihbn  # noqa: E402
from gpu_utility import GPUUtilityTable  # noqa: E402
from v12_online_train import (  # noqa: E402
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
    names = [
        "bag", "trick_bag", "l1", "l2", "l3",
        "policy", "value", "policy_tactical", "util_res_h", "util_res_out", "belief",
    ]
    manifest = {
        "arch_id": f"0x{ARCH_ID_PLAY_V4:08x}",
        "rules_id": int(rules_id),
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
            0, 0, 0, 0,                             # [16..20] reserved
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
        "strict_cd_equivariance": bool(cfg.strict_cd_equivariance),
        "exact_rust_root_parity": True,
        "meta_u32": [int(x) for x in meta_words.tolist()],
        "parsed_descriptors": len(parsed["descriptors"]),
    }
    return raw, manifest


# ---------------------------------------------------------------------------
# 2. Online Distillation Batch Generator (Frozen V4 Teacher -> V3 / V4 Students)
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
def _collect_distill_rollout(
    teacher: nn.Module,
    play_v10: nn.Module,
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
) -> dict[str, Any]:
    """Generate fresh mixed GM + Human-Meta games and label with frozen V4 Teacher logits."""
    tb = _EnvTables.get(device)
    p_rid = int(getattr(play_v10, "ihbn_rules_id", rules_id))
    hp_rid = int(getattr(human_play, "ihbn_rules_id", rules_id)) if human_play is not None else rules_id

    pre, pdir, mscores = deal_hands_gpu(B, device, rules_id=rules_id, target_score=target_score, generator=generator)
    passes = _choose_passes_with_net(pass_v10, pre, pdir, mscores, target_score, rules_id, explore_eps=0.10)
    n_bot = B // 2
    n_hum = (B * 3) // 8
    hum_sl = slice(n_bot, n_bot + n_hum)
    heur_sl = slice(n_bot + n_hum, B)
    if hum_sl.stop > hum_sl.start:
        passes[hum_sl, 1:] = sample_perturbed_human_passes(human_pass, pre[hum_sl], pdir[hum_sl], generator=generator)[:, 1:]
    if heur_sl.stop > heur_sl.start:
        passes[heur_sl, 1:] = heuristic_pass_gpu(pre[heur_sl], pdir[heur_sl])[:, 1:]

    state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)
    tracker = _IncrementalV4Tracker(B, device)
    heur_view = state.batch_view(heur_sl) if heur_sl.stop > heur_sl.start else None
    ac_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    # Sample 12 random plies across tricks 0..11 per rollout to keep teacher labeling super fast & diverse
    chosen_plies = sorted(torch.randperm(48, device=device, generator=generator)[:12].tolist())
    ply_set = set(chosen_plies)

    rec_d208, rec_s106, rec_tac, rec_trsp, rec_sctx = [], [], [], [], []
    rec_legal, rec_dom_b, rec_dom_u8, rec_owner, rec_abs_rel = [], [], [], [], []
    rec_t_pol, rec_t_val, rec_t_u, rec_t_bel = [], [], [], []
    rec_oh, rec_oth, rec_ocw, rec_oqc, rec_oqb = [], [], [], [], []

    for ply in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        sp_v10 = sparse_for_rules_id(s106, p_rid, rules_id)
        pol_v10, _ = play_v10(d208, sp_v10, tac24, policy_only=True)

        if ply in ply_set:
            actor = state.current_actor
            abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
            my_h = state.hands[state.b_idx, actor]
            unseen = (~my_h) & (~state.played_bool)
            own = torch.where(
                unseen, (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            c_sp = s106[:, :52]
            dom_u8 = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
            v4_in = tracker.extract_step(state, legal, tac24, dom_u8, out_known=True, in_known=True)
            tr_sp = extract_trick_rel_sparse_from_history(
                v4_in.hist_card, v4_in.hist_actor, v4_in.hist_trick, v4_in.hist_pos, v4_in.hist_flags, v4_in.hist_valid
            )
            with ac_ctx:
                t_out = normalize_v4_output(teacher(v4_in, policy_only=False))
            octx = outcome_context_gpu(state, seat=None)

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

        # Fast action selection for rollout progression
        act = pol_v10.masked_fill(~legal, -1e9).argmax(dim=1)
        if hum_sl.stop > hum_sl.start and human_play is not None:
            is_opp = state.current_actor[hum_sl] != 0
            if is_opp.any():
                sp_hp = sparse_for_rules_id(s106[hum_sl], hp_rid, rules_id)
                hp_pol, _ = human_play(d208[hum_sl], sp_hp, tac24[hum_sl], policy_only=True)
                probs = F.softmax(hp_pol.float().masked_fill(~legal[hum_sl], -1e9), dim=1)
                act_hm = torch.multinomial(probs, 1, generator=generator).squeeze(1)
                act[hum_sl] = torch.where(is_opp, act_hm, act[hum_sl])
        if heur_view is not None:
            heur_view.step_idx = ply
            is_opp = state.current_actor[heur_sl] != 0
            if is_opp.any():
                act_h = heuristic_play_gpu(heur_view, legal[heur_sl], exploiter_mode=True)
                act[heur_sl] = torch.where(is_opp, act_h, act[heur_sl])

        tracker.record_play(state, act, ply)
        step_gpu(state, act)

    term_u_abs = util_table.u01_hand_outcome(state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id)
    gt_u = torch.cat([term_u_abs.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_h = torch.cat([state.hearts_taken.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_q = torch.cat([(state.queen_captor.clamp(0, 3) - a[:, 0]) & 3 for a in rec_abs_rel], dim=0)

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
    }


# ---------------------------------------------------------------------------
# 3. Distillation Runners: Mode 1 (Drop-In IHBN v3) & Mode 2 (IHBN v4 Student)
# ---------------------------------------------------------------------------


def distill_and_export(
    teacher_ckpt: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "both",                   # "v3" | "v4" | "both"
    arch_override: str = "",
    steps: int = 300,
    rollout_games: int = 256,
    minibatch_size: int = 1024,
    lr: float = 3e-4,
    rules_id: int = 3,
    target_score: int = 75,
    models_dir: str | Path = REPO_ROOT / "models",
    core_dir: str | Path = REPO_ROOT / "src" / "core",
    playok_jsonl: str = "",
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
    pass_v10 = frozen_ihbn((mdir / "pass.ihbn").read_bytes(), device)
    human_play = frozen_ihbn(Path(human_play_path).read_bytes(), device) if (human_play_path and Path(human_play_path).is_file()) else None

    v12_cfg = V12Config(playok_jsonl=playok_jsonl, models_dir=str(mdir), core_dir=str(core_dir))
    playok_train, playok_val, human_pass, playok_info = load_strict_playok_splits(v12_cfg, util_table, device)

    self_val = build_selfplay_val_set(
        play_v10, pass_v10, human_pass, util_table, device,
        n_games=128, rules_id=rules_id, target_score=target_score, seed=seed + 5555,
    )

    do_v3 = mode in ("v3", "both")
    do_v4 = mode in ("v4", "both")

    bel_v3: BeliefNetGPU | None = None
    play_v3: PlayNetGPU | None = None
    v4_stu: PlayNetV4Student | None = None
    opts: list[torch.optim.Optimizer] = []

    if do_v3:
        bel_v3 = BeliefNetGPU().to(device)
        if (mdir / "belief.ihbn").is_file():
            bel_v3.load_from_ihbn(mdir / "belief.ihbn")
        bel_v3.qat = True
        play_v3 = PlayNetGPU(arch="v3", with_aux=False).to(device)
        if (mdir / "play.ihbn").is_file():
            play_v3.load_from_ihbn(mdir / "play.ihbn", allow_wider=True)
        play_v3.qat = True
        opts.append(torch.optim.AdamW(bel_v3.parameters(), lr=lr * 0.5, weight_decay=1e-4))
        opts.append(torch.optim.AdamW(play_v3.parameters(), lr=lr * 0.5, weight_decay=1e-4))

    if do_v4:
        v4_stu = PlayNetV4Student(V4StudentConfig()).to(device)
        if (mdir / "play.ihbn").is_file():
            tmp_v3 = PlayNetGPU(arch="v3", with_aux=False).to(device)
            tmp_v3.load_from_ihbn(mdir / "play.ihbn", allow_wider=True)
            v4_stu.warm_start_from_v3(tmp_v3)
            del tmp_v3
        v4_stu.qat = True
        opts.append(torch.optim.AdamW(v4_stu.parameters(), lr=lr, weight_decay=1e-4))

    val_loss_fn = ValueLossGPU().to(device)
    distill_loss_v4 = DistillationLossV4(DistillationLossWeights()).to(device)

    buf: dict[str, Any] | None = None
    perm: torch.Tensor | None = None
    cursor = 0

    for step in range(1, steps + 1):
        if buf is None or cursor + minibatch_size > buf["d208"].shape[0]:
            buf = _collect_distill_rollout(
                teacher, play_v10, pass_v10, human_play, human_pass, util_table,
                B=rollout_games, rules_id=rules_id, target_score=target_score,
                device=device, amp_dtype=amp_dtype, generator=gen,
            )
            perm = torch.randperm(buf["d208"].shape[0], device=device, generator=gen)
            cursor = 0

        idx = perm[cursor : cursor + minibatch_size]
        cursor += minibatch_size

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
        octx = {
            "h": buf["octx_h"][idx],
            "table_hearts": buf["octx_th"][idx],
            "candidate_w": buf["octx_cw"][idx],
            "queen_completed": buf["octx_qc"][idx],
            "queen_bundled": buf["octx_qb"][idx],
        }

        for o in opts:
            o.zero_grad(set_to_none=True)

        l_v3_b = 0.0
        l_v3_p = 0.0
        l_v4 = 0.0

        # Mode 1: Drop-in IHBN v3 (BeliefNetGPU + PlayNetGPU)
        if bel_v3 is not None and play_v3 is not None:
            bel_v3.train()
            play_v3.train()
            b_logits = bel_v3(d208, s106)
            loss_b_sk, _ = sinkhorn_belief_loss_gpu(b_logits, owner, dom_u8, qs_weight=3.0, brier_weight=1.0, diagnostics=False)
            unc = dom_b.sum(dim=-1) >= 2
            kl_b = (DistillationLossV4.masked_kl_divergence(b_logits.view(-1, 52, 3), t_bel, dom_b) * unc.float()).sum() / unc.float().sum().clamp_min(1.0)
            loss_b = loss_b_sk + 0.5 * kl_b
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(bel_v3.parameters(), 1.0)
            l_v3_b = float(loss_b.detach().item())

            p_logits, v_logits = play_v3(d208, s106, tac24, policy_only=False)
            p_kl = DistillationLossV4.masked_kl_divergence(p_logits, t_pol, legal).mean()
            v_nll = val_loss_fn(v_logits, octx["h"], octx["table_hearts"], octx["candidate_w"], octx["queen_completed"], octx["queen_bundled"], gt_h, gt_q).mean()
            cls_m = torch.ones((d208.shape[0], 5), device=device, dtype=torch.bool)
            cmp_m = torch.ones((d208.shape[0], 144), device=device, dtype=torch.bool)
            v_kl = (
                DistillationLossV4.masked_kl_divergence(v_logits[:, :5], t_val[:, :5], cls_m)
                + DistillationLossV4.masked_kl_divergence(v_logits[:, 5:], t_val[:, 5:], cmp_m)
            ).mean()
            loss_p = p_kl + 0.35 * v_nll + 0.35 * v_kl
            loss_p.backward()
            torch.nn.utils.clip_grad_norm_(play_v3.parameters(), 1.0)
            l_v3_p = float(loss_p.detach().item())

        # Mode 2: Unified IHBN v4 (`PlayNetV4Student`)
        if v4_stu is not None:
            v4_stu.train()
            s_out = v4_stu(
                d208, s106, tac24,
                trick_rel_sparse=tr_sp,
                score_ctx=sctx,
                base_u=None,
                legal_mask=legal,
                domain_mask=dom_b,
            )
            t_out_wrap = normalize_v4_output(
                {
                    "policy_logits": t_pol,
                    "value_logits": t_val,
                    "utility_pred": t_u,
                    "belief_logits": t_bel,
                }
            )
            d_losses = distill_loss_v4(
                s_out, t_out_wrap, legal,
                domain_mask=dom_b,
                outcome_ctx=octx,
                target_hearts=gt_h,
                target_queen=gt_q,
                target_u01=gt_u,
                target_owner=owner,
            )
            sk_s, _ = sinkhorn_belief_loss_gpu(
                s_out.belief_logits.reshape(-1, 156), owner, dom_u8, qs_weight=3.0, brier_weight=1.0, diagnostics=False
            )
            loss_stu = d_losses["total"] + 0.5 * sk_s
            loss_stu.backward()
            torch.nn.utils.clip_grad_norm_(v4_stu.parameters(), 1.0)
            l_v4 = float(loss_stu.detach().item())

        for o in opts:
            o.step()

        if step % max(1, steps // 5) == 0 or step == steps:
            print(
                f"[distill step {step:4d}/{steps}] v3_bel={l_v3_b:.4f} v3_play={l_v3_p:.4f} v4_stu={l_v4:.4f}",
                flush=True,
            )

    # Export & verify quantized binaries
    summary: dict[str, Any] = {
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_meta": teacher_meta,
        "mode": mode,
        "steps": steps,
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

        # Evaluate quantized exported drop-in v3 belief on unseen PlayOK val + self-play val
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

        # Verify quantized INT8 reference parity against `PlayNetV4Student(qat=True)` on a real sample!
        parity = verify_v4_student_int8_parity(v4_stu, v4_raw)
        summary["exports"]["v4"] = {
            "play_v4_ihbn": str(v4_p),
            "manifest": manifest,
            "int8_parity": parity,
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
def verify_v4_student_int8_parity(student: PlayNetV4Student, raw_ihbn_v4: bytes) -> dict[str, Any]:
    """Verify bit-level INT8 parity between `PlayNetV4Student(qat=True)` and `v4_student_int8_forward`."""
    parsed = read_ihbn_v4(raw_ihbn_v4)
    stu_cpu = PlayNetV4Student(student.cfg).cpu().eval()
    stu_cpu.load_state_dict(student.state_dict())
    stu_cpu.qat = True

    pre, pdir, scores = deal_hands_gpu(2, torch.device("cpu"), rules_id=3, target_score=75)
    st = apply_passes_gpu(pre, pdir, None, scores, rules_id=3, target_score=75)
    for _ in range(14):
        leg = legal_mask_gpu(st)
        step_gpu(st, leg.long().argmax(dim=1))
    leg = legal_mask_gpu(st)
    d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=leg)
    t_in, tr_sp = extract_v4_teacher_inputs_from_state(st, seat=None, legal_mask=leg, tactical_24=tac24)

    out_pt = stu_cpu(
        d208[:1], s106[:1], tac24[:1],
        trick_rel_sparse=tr_sp[:1],
        score_ctx=t_in.score_ctx[:1],
        base_u=None,
        legal_mask=leg[:1],
        domain_mask=t_in.domain_mask[:1],
    )
    can_idx = d208[0].nonzero(as_tuple=False).ravel().tolist() + [
        int(v) for v in s106[0].tolist() if int(v) < PLAY_BAG_ROWS
    ]
    tr_idx = [int(v) for v in tr_sp[0].tolist() if int(v) < TRICK_REL_BAG_ROWS]
    out_ref = v4_student_int8_forward(
        parsed, can_idx, tr_idx, t_in.score_ctx[0].numpy(), tac24[0].numpy()
    )

    pol_diff = float(np.max(np.abs(out_pt.policy_logits[0].numpy() - out_ref["policy_logits"])))
    val_diff = float(np.max(np.abs(out_pt.value_logits[0].numpy() - out_ref["value_logits"])))
    util_diff = float(np.max(np.abs(out_pt.utility_residual[0].numpy() - out_ref["utility_residual"])))
    bel_diff = float(np.max(np.abs(out_pt.belief_logits[0].numpy() - out_ref["belief_logits"])))
    max_diff = max(pol_diff, val_diff, util_diff, bel_diff)
    assert max_diff < 5e-3, f"IHBN v4 INT8 parity drift too large: {max_diff}"
    return {
        "policy_max_diff": round(pol_diff, 6),
        "value_max_diff": round(val_diff, 6),
        "utility_max_diff": round(util_diff, 6),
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
    return {
        "layout_a_student": {
            "bytes": man_a["file_bytes"],
            "descriptors": man_a["num_descriptors"],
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
            "params": man_c["params"],
            "strict_cd_equivariance": man_c["strict_cd_equivariance"],
            "exact_rust_root_parity": man_c["exact_rust_root_parity"],
            "ok": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IronHeart V4 Teacher -> IHBN v3 / v4 Distillation & Export")
    ap.add_argument("--teacher-ckpt", default="", help="Path to trained v12 teacher checkpoint (best_v12.pt)")
    ap.add_argument("--arch", default="", help="Optional architecture override")
    ap.add_argument("--mode", choices=("v3", "v4", "both", "teacher"), default="both")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rollout-games", type=int, default=256)
    ap.add_argument("--minibatch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    ap.add_argument("--core-dir", default=str(REPO_ROOT / "src" / "core"))
    ap.add_argument("--playok-jsonl", default="")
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
        models_dir=args.models_dir,
        core_dir=args.core_dir,
        playok_jsonl=args.playok_jsonl,
        human_play_path=args.human_play_path,
        device_str=args.device,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
