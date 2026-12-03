"""Exact Python mirror of the `.ihbn` INT8 writer/reader and integer-reference
forward pass (V5 spec §1.4). Mirrors `src/ml/ihbn.rs` byte-for-byte.

Layout: 32-byte header, 32-byte descriptors, each payload (q / scales / biases)
16-byte aligned with zero padding, IEEE CRC-32 over bytes [32..EOF).
"""
from __future__ import annotations

import binascii
import json
import struct

import numpy as np

OBS_SCHEMA = 0x0005_0001
IHBN_VERSION = 1
IHBN_QUANT = 1
MODEL_KIND_BELIEF = 1
MODEL_KIND_PLAY = 2
MODEL_KIND_PASS = 3
ARCH_ID_PLAY_V1 = 0x0001_0002
ARCH_ID_PLAY_V2 = 0x0001_0003
ARCH_ID_PLAY_V3 = 0x0001_0004
OP_EMBED_BAG = 1
OP_AFFINE = 2
HEADER_LEN = 32
DESCRIPTOR_LEN = 32


def _align16(x: int) -> int:
    return (x + 15) & ~15


def round_ties_even(x):
    """Round half to even (np.rint semantics). Works on scalars / arrays."""
    return np.rint(np.asarray(x, dtype=np.float64))


def quantize_channel(values: np.ndarray):
    """Per-channel quantization: s=max(abs)/127, q=round_ties_even(W/s) in
    [-127,127]; all-zero channel uses s=1. Returns (q int8, s float32)."""
    v = np.asarray(values, dtype=np.float32).ravel()
    max_abs = float(np.max(np.abs(v))) if v.size else 0.0
    s = 1.0 if max_abs == 0.0 else max_abs / 127.0
    q = np.clip(round_ties_even(v / s), -127, 127).astype(np.int8)
    return q, np.float32(s)


def quantize_weights(W: np.ndarray, per: str = "row"):
    """Quantize a 2-D weight matrix per output row (affine) or per output
    column (embedding bag). Returns (q int8 [rows,cols], scales f32 [n],
    biases are supplied separately by the caller)."""
    W = np.asarray(W, dtype=np.float32)
    if per == "row":
        qs, ss = [], []
        for r in range(W.shape[0]):
            q, s = quantize_channel(W[r])
            qs.append(q)
            ss.append(s)
        return np.stack(qs).astype(np.int8), np.asarray(ss, dtype=np.float32)
    elif per == "col":
        qs, ss = [], []
        for c in range(W.shape[1]):
            q, s = quantize_channel(W[:, c])
            qs.append(q)
            ss.append(s)
        qmat = np.stack(qs, axis=1).astype(np.int8)
        return qmat, np.asarray(ss, dtype=np.float32)
    raise ValueError(per)


def write_ihbn(model_kind: int, rules_id: int, descriptors, arch_id: int | None = None) -> bytes:
    """Serialize descriptors to .ihbn bytes.

    Each descriptor is a dict: {op, q: int8 ndarray [rows,cols],
    scales: f32 ndarray, biases: f32 ndarray}. IDs are assigned in order.
    """
    if model_kind not in (1, 2, 3):
        raise ValueError("model_kind")
    n = len(descriptors)
    if arch_id is None:
        if model_kind == MODEL_KIND_PLAY and n == 6:
            arch_id = ARCH_ID_PLAY_V2
        else:
            arch_id = 0x0001_0000 + model_kind
    if model_kind == MODEL_KIND_PLAY:
        if not (
            (arch_id == ARCH_ID_PLAY_V1 and n == 5)
            or (arch_id in (ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3) and n == 6)
        ):
            raise ValueError(f"play arch_id/layer count mismatch: arch={arch_id:#x} n={n}")
    elif arch_id != 0x0001_0000 + model_kind:
        raise ValueError(f"arch_id mismatch: kind={model_kind} arch={arch_id:#x}")
    cursor = HEADER_LEN + n * DESCRIPTOR_LEN
    payloads = []  # (desc_index, kind, bytes)
    infos = []
    for i, d in enumerate(descriptors):
        q = np.asarray(d["q"], dtype=np.int8)
        scales = np.asarray(d["scales"], dtype=np.float32).ravel()
        biases = np.asarray(d["biases"], dtype=np.float32).ravel()
        rows, cols = q.shape
        vec = cols if d["op"] == OP_EMBED_BAG else rows
        if scales.shape != (vec,) or biases.shape != (vec,):
            raise ValueError(f"descriptor {i}: scale/bias length must be {vec}")
        if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
            raise ValueError(f"descriptor {i}: scales must be positive finite")
        if not np.all(np.isfinite(biases)):
            raise ValueError(f"descriptor {i}: biases must be finite")
        offs = {}
        for kind, blob in (("q", q.tobytes()), ("scale", scales.tobytes()), ("bias", biases.tobytes())):
            cursor = _align16(cursor)
            offs[kind] = cursor
            payloads.append((cursor, blob))
            cursor += len(blob)
        infos.append((rows, cols, offs, len(q.tobytes())))
    total = cursor
    buf = bytearray(total)  # zero padding everywhere by construction
    buf[0:4] = b"IHBN"
    struct.pack_into("<H", buf, 4, IHBN_VERSION)
    buf[6] = model_kind
    buf[7] = IHBN_QUANT
    struct.pack_into("<I", buf, 8, OBS_SCHEMA)
    struct.pack_into("<I", buf, 12, int(rules_id))
    struct.pack_into("<I", buf, 16, int(arch_id))
    struct.pack_into("<I", buf, 20, n)
    struct.pack_into("<I", buf, 24, total)
    for i, d in enumerate(descriptors):
        rows, cols, offs, q_len = infos[i]
        o = HEADER_LEN + i * DESCRIPTOR_LEN
        struct.pack_into("<H", buf, o, i)
        buf[o + 2] = d["op"]
        buf[o + 3] = 0
        struct.pack_into("<I", buf, o + 4, rows)
        struct.pack_into("<I", buf, o + 8, cols)
        struct.pack_into("<I", buf, o + 12, offs["q"])
        struct.pack_into("<I", buf, o + 16, offs["scale"])
        struct.pack_into("<I", buf, o + 20, offs["bias"])
        struct.pack_into("<I", buf, o + 24, q_len)
        struct.pack_into("<I", buf, o + 28, 0)
    for off, blob in payloads:
        buf[off:off + len(blob)] = blob
    crc = binascii.crc32(bytes(buf[HEADER_LEN:])) & 0xFFFFFFFF
    struct.pack_into("<I", buf, 28, crc)
    return bytes(buf)


def read_ihbn(data: bytes) -> dict:
    """Parse + validate a .ihbn container (mirrors Rust load validation)."""
    if len(data) < HEADER_LEN:
        raise ValueError("short header")
    if data[0:4] != b"IHBN":
        raise ValueError("bad magic")
    version, = struct.unpack_from("<H", data, 4)
    if version != IHBN_VERSION:
        raise ValueError("version")
    model_kind, quant = data[6], data[7]
    if model_kind not in (1, 2, 3) or quant != IHBN_QUANT:
        raise ValueError("kind/quant")
    schema, rules_id, arch_id, count, file_len, crc = struct.unpack_from("<6I", data, 8)
    if schema != OBS_SCHEMA:
        raise ValueError(f"schema mismatch {schema:#x}")
    if model_kind == MODEL_KIND_PLAY:
        arch_ok = (arch_id == ARCH_ID_PLAY_V1 and count == 5) or (
            arch_id in (ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3) and count == 6
        )
    else:
        arch_ok = arch_id == 0x0001_0000 + model_kind
    if not arch_ok:
        raise ValueError(f"arch mismatch: kind={model_kind} arch={arch_id:#x} count={count}")
    if file_len != len(data):
        raise ValueError("file length")
    if (binascii.crc32(data[HEADER_LEN:]) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC mismatch")
    header_end = HEADER_LEN + count * DESCRIPTOR_LEN
    if header_end > len(data):
        raise ValueError("descriptor overrun")
    descriptors = []
    intervals = [(0, header_end)]
    for i in range(count):
        o = HEADER_LEN + i * DESCRIPTOR_LEN
        did, = struct.unpack_from("<H", data, o)
        op, res = data[o + 2], data[o + 3]
        rows, cols, qo, so, bo, qlen, res2 = struct.unpack_from("<7I", data, o + 4)
        if did != i or res != 0 or res2 != 0:
            raise ValueError("descriptor id/reserved")
        if op not in (OP_EMBED_BAG, OP_AFFINE):
            raise ValueError("op")
        if qlen != rows * cols:
            raise ValueError("q_len")
        vec = cols if op == OP_EMBED_BAG else rows
        for off, ln in ((qo, qlen), (so, vec * 4), (bo, vec * 4)):
            if off % 16 or off + ln > len(data):
                raise ValueError("payload bounds/alignment")
            intervals.append((off, off + ln))
        q = np.frombuffer(data, dtype=np.int8, count=qlen, offset=qo).reshape(rows, cols).copy()
        scales = np.frombuffer(data, dtype=np.float32, count=vec, offset=so).copy()
        biases = np.frombuffer(data, dtype=np.float32, count=vec, offset=bo).copy()
        if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
            raise ValueError("scales")
        if not np.all(np.isfinite(biases)):
            raise ValueError("biases")
        descriptors.append({"id": did, "op": op, "rows": rows, "cols": cols,
                            "q": q, "scales": scales, "biases": biases})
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
    return {"model_kind": model_kind, "rules_id": rules_id, "schema": schema,
            "arch_id": arch_id, "descriptors": descriptors}


# ---- integer-reference forward (mirrors Rust kernels exactly) ----

def embedding_bag_accum(desc: dict, indices) -> np.ndarray:
    q = desc["q"].astype(np.int64)
    acc = np.zeros(desc["cols"], dtype=np.int64)
    for r in indices:
        acc += q[int(r)]
    return acc


def embedding_bag_crelu(desc: dict, indices) -> np.ndarray:
    acc = embedding_bag_accum(desc, indices).astype(np.float32)
    return np.clip(desc["biases"] + acc * desc["scales"], 0.0, 1.0).astype(np.float32)


def quantize_activation(x) -> np.ndarray:
    return np.clip(round_ties_even(127.0 * np.asarray(x, dtype=np.float64)), -127, 127).astype(np.int64)


def affine_i32(desc: dict, qx: np.ndarray) -> np.ndarray:
    return desc["q"].astype(np.int64) @ np.asarray(qx, dtype=np.int64)


def affine(desc: dict, x) -> np.ndarray:
    qx = quantize_activation(x)
    dot = affine_i32(desc, qx).astype(np.float32)
    return (desc["biases"] + dot * desc["scales"] / np.float32(127.0)).astype(np.float32)


def affine_gather_rows(desc: dict, x, rows) -> np.ndarray:
    qx = quantize_activation(x)
    rows = list(rows)
    dot = desc["q"].astype(np.int64)[rows] @ qx
    return (desc["biases"][rows] + dot.astype(np.float32) * desc["scales"][rows] / np.float32(127.0)).astype(np.float32)


def crelu(x):
    return np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def belief_forward(model: dict, indices):
    """Integer-reference belief forward. Returns dict with bag_accum (int list),
    activations, quantized codes, and logits (float list) — the golden fixture
    intermediates."""
    ds = model["descriptors"]
    if model["model_kind"] != MODEL_KIND_BELIEF or len(ds) != 4:
        raise ValueError("belief model expected")
    bag_accum = embedding_bag_accum(ds[0], indices)
    bag_act = embedding_bag_crelu(ds[0], indices)
    h1_raw = affine(ds[1], bag_act)
    h1 = crelu(h1_raw)
    h2_raw = affine(ds[2], h1)
    h2 = crelu(h2_raw)
    logits = affine(ds[3], h2)
    return {
        "bag_accum": [int(v) for v in bag_accum],
        "bag_activation": [float(v) for v in bag_act],
        "q_bag": [int(v) for v in quantize_activation(bag_act)],
        "h1_raw": [float(v) for v in h1_raw],
        "h1": [float(v) for v in h1],
        "q_h1": [int(v) for v in quantize_activation(h1)],
        "h2_raw": [float(v) for v in h2_raw],
        "h2": [float(v) for v in h2],
        "q_h2": [int(v) for v in quantize_activation(h2)],
        "logits": [float(v) for v in logits],
    }


def export_golden_fixture(fixture: dict, weights_bytes: bytes, out_json, out_ihbn=None):
    """Write a golden fixture JSON (+ optional .ihbn bytes) to disk paths."""
    with open(out_json, "w") as f:
        json.dump(fixture, f, indent=1, sort_keys=True)
    if out_ihbn is not None:
        with open(out_ihbn, "wb") as f:
            f.write(weights_bytes)
