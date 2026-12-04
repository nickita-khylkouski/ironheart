#!/usr/bin/env python3
"""IronHeart v12 Release Verification & Manifest Generator.

Fast, zero-GPU-dependency local release gate that runs before committing/pushing v12:
  1. Executes all Python & JS unit test suites:
       - `ml/test_pass_v4.py`
       - `ml/test_arch_v4.py` (via pytest if installed, else built-in parametrize runner)
       - `scripts/test_playok_bridge.mjs` (via node)
  2. Strictly verifies every promoted & candidate `.ihbn` binary in:
       - `models/` (`belief.ihbn`, `play.ihbn`, `pass.ihbn`, `teacher_v4.ihbn`)
       - `extension/models/` (`belief.ihbn`, `play.ihbn`, `pass.ihbn`)
       - `ml/checkpoints/v12_full_v4c_d384/`
       - `ml/checkpoints/v12_full_v4a/`
       - `ml/checkpoints/v12_pass/`
       - `ml/checkpoints/v12_human_play/` & `ml/checkpoints/v12_human_play_v3/` (when present)
     Checking magic (`IHBN`), version (`1`), `model_kind`, `quant`, `obs_schema`,
     `arch_id`, `rules_id`, `desc_count`, exact `file_len`, IEEE CRC-32 over `[32..EOF)`,
     16-byte payload alignment, non-overlapping intervals, exact zero padding,
     finite positive scales / finite biases (plus OP_RMSNORM eps/weights & OP_META_U32),
     and promotion SHA-256 parity between `models/`, `extension/models/`, and source checkpoints.
  3. Runs `ml/eval_playok_wild_v4.py` on CPU across the promoted `models/` + `models/teacher_v4.ihbn`
     + `extension/models/` and all v12 candidate checkpoints, hard-asserting
     `train_val_overlap == 0` and 100% locked-val coverage.
  4. Writes machine-readable `ml/opt_reviews/v12_release_manifest.json` and a crisp
     Markdown summary table `ml/opt_reviews/v12_release_summary.md`.
"""
from __future__ import annotations

import argparse
import binascii
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# IHBN Universal Binary Specification Constants (v1..v4 + PassV4 + Transformer)
# ---------------------------------------------------------------------------

IHBN_MAGIC = b"IHBN"
IHBN_VERSION = 1
IHBN_QUANT_INT8 = 1
OBS_SCHEMA_V5 = 0x0005_0001
HEADER_LEN = 32
DESCRIPTOR_LEN = 32

MODEL_KIND_BELIEF = 1
MODEL_KIND_PLAY = 2
MODEL_KIND_PASS = 3
MODEL_KIND_PLAY_TRANSFORMER = 4

MODEL_KIND_NAMES = {
    MODEL_KIND_BELIEF: "belief",
    MODEL_KIND_PLAY: "play",
    MODEL_KIND_PASS: "pass",
    MODEL_KIND_PLAY_TRANSFORMER: "play_transformer",
}

OP_EMBED_BAG = 1
OP_AFFINE = 2
OP_RMSNORM = 3
OP_META_U32 = 4

OP_NAMES = {
    OP_EMBED_BAG: "OP_EMBED_BAG",
    OP_AFFINE: "OP_AFFINE",
    OP_RMSNORM: "OP_RMSNORM",
    OP_META_U32: "OP_META_U32",
}

ARCH_ID_BELIEF_V1 = 0x0001_0001
ARCH_ID_PLAY_V2 = 0x0001_0002
ARCH_ID_PASS_V1 = 0x0001_0003
ARCH_ID_PLAY_V3 = 0x0001_0004
ARCH_ID_PLAY_V4 = 0x0001_0005
ARCH_ID_PLAY_V4_TRANSFORMER = 0x0001_0006
ARCH_ID_PASS_V4 = 0x0001_0013

ARCH_LABELS = {
    ARCH_ID_BELIEF_V1: "BeliefV3_4desc",
    ARCH_ID_PLAY_V2: "PlayV2_5desc",
    ARCH_ID_PASS_V1: "PassCompat_5desc",
    ARCH_ID_PLAY_V3: "PlayV3_6desc",
    ARCH_ID_PLAY_V4: "PlayV4Student_LayoutA",
    ARCH_ID_PLAY_V4_TRANSFORMER: "PlayV4Transformer_LayoutB",
    ARCH_ID_PASS_V4: "PassV4Student_8desc",
}

# Candidate directories to scan for .ihbn binaries (relative to REPO_ROOT)
CANDIDATE_DIRS: list[tuple[str, str, bool]] = [
    ("models", "promoted_models", True),
    ("extension/models", "promoted_extension_models", True),
    ("ml/checkpoints/v12_full_v4c_d384", "v12_full_v4c_d384", True),
    ("ml/checkpoints/v12_full_v4a", "v12_full_v4a", True),
    ("ml/checkpoints/v12_pass", "v12_pass", True),
    ("ml/checkpoints/v12_human_play", "v12_human_play", False),
    ("ml/checkpoints/v12_human_play_v3", "v12_human_play_v3", False),
]

REQUIRED_PROMOTED_FILES: list[str] = [
    "models/belief.ihbn",
    "models/play.ihbn",
    "models/pass.ihbn",
    "models/teacher_v4.ihbn",
    "extension/models/belief.ihbn",
    "extension/models/play.ihbn",
    "extension/models/pass.ihbn",
]


# ---------------------------------------------------------------------------
# 1. Universal IHBN Binary Integrity Verifier (stdlib-only, zero shortcuts)
# ---------------------------------------------------------------------------


def _validate_arch_layout(model_kind: int, arch_id: int, desc_count: int) -> tuple[bool, str]:
    if model_kind == MODEL_KIND_BELIEF:
        if arch_id == ARCH_ID_BELIEF_V1 and desc_count == 4:
            return True, ARCH_LABELS[arch_id]
        return False, f"unexpected belief arch={arch_id:#010x} desc_count={desc_count}"
    if model_kind == MODEL_KIND_PLAY:
        if arch_id == ARCH_ID_PLAY_V2 and desc_count == 5:
            return True, ARCH_LABELS[arch_id]
        if arch_id == ARCH_ID_PLAY_V3 and desc_count == 6:
            return True, ARCH_LABELS[arch_id]
        if arch_id == ARCH_ID_PLAY_V4 and desc_count in (10, 11):
            return True, f"{ARCH_LABELS[arch_id]}_{desc_count}desc"
        return False, f"unexpected play arch={arch_id:#010x} desc_count={desc_count}"
    if model_kind == MODEL_KIND_PASS:
        if arch_id == ARCH_ID_PASS_V1 and desc_count == 5:
            return True, ARCH_LABELS[arch_id]
        if arch_id == ARCH_ID_PASS_V4 and desc_count in (5, 8):
            return True, f"PassV4Student_{desc_count}desc"
        return False, f"unexpected pass arch={arch_id:#010x} desc_count={desc_count}"
    if model_kind == MODEL_KIND_PLAY_TRANSFORMER:
        if arch_id == ARCH_ID_PLAY_V4_TRANSFORMER and desc_count >= 17:
            return True, f"{ARCH_LABELS[arch_id]}_{desc_count}desc"
        return False, f"unexpected transformer arch={arch_id:#010x} desc_count={desc_count}"
    return False, f"unsupported model_kind={model_kind}"


def verify_ihbn_binary(path: Path) -> dict[str, Any]:
    """Strictly verify a single `.ihbn` file (v1–v4, PassV4, Layout A/B)."""
    rel = str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
    raw = path.read_bytes()
    actual_len = len(raw)
    sha256_full = hashlib.sha256(raw).hexdigest()

    result: dict[str, Any] = {
        "path": rel,
        "bytes": actual_len,
        "sha256": sha256_full,
        "sha256_12": sha256_full[:12],
        "ok": False,
        "errors": [],
    }
    errors: list[str] = result["errors"]

    if actual_len < HEADER_LEN:
        errors.append(f"file too short ({actual_len} < {HEADER_LEN})")
        return result

    magic = raw[0:4]
    if magic != IHBN_MAGIC:
        errors.append(f"bad magic {magic!r} != {IHBN_MAGIC!r}")

    (version,) = struct.unpack_from("<H", raw, 4)
    model_kind = raw[6]
    quant = raw[7]
    schema, rules_id, arch_id, desc_count, file_len, hdr_crc = struct.unpack_from("<6I", raw, 8)
    computed_crc = binascii.crc32(raw[HEADER_LEN:]) & 0xFFFFFFFF

    result.update(
        {
            "magic": magic.decode("ascii", errors="replace"),
            "version": int(version),
            "model_kind": int(model_kind),
            "model_kind_name": MODEL_KIND_NAMES.get(model_kind, f"unknown({model_kind})"),
            "quant": int(quant),
            "obs_schema": f"0x{schema:08x}",
            "rules_id": int(rules_id),
            "arch_id": f"0x{arch_id:08x}",
            "desc_count": int(desc_count),
            "header_file_len": int(file_len),
            "crc32": f"0x{hdr_crc:08x}",
            "crc32_computed": f"0x{computed_crc:08x}",
            "crc32_ok": hdr_crc == computed_crc,
        }
    )

    if version != IHBN_VERSION:
        errors.append(f"unsupported version {version} != {IHBN_VERSION}")
    if quant != IHBN_QUANT_INT8:
        errors.append(f"unsupported quant {quant} != {IHBN_QUANT_INT8}")
    if schema != OBS_SCHEMA_V5:
        errors.append(f"obs_schema mismatch 0x{schema:08x} != 0x{OBS_SCHEMA_V5:08x}")

    layout_ok, layout_label = _validate_arch_layout(model_kind, arch_id, desc_count)
    result["layout"] = layout_label if layout_ok else "INVALID"
    if not layout_ok:
        errors.append(layout_label)

    if file_len != actual_len:
        errors.append(f"file_len mismatch: header={file_len} actual={actual_len}")
    if hdr_crc != computed_crc:
        errors.append(f"CRC-32 mismatch: header=0x{hdr_crc:08x} computed=0x{computed_crc:08x}")

    header_end = HEADER_LEN + desc_count * DESCRIPTOR_LEN
    if header_end > actual_len:
        errors.append(f"descriptor table overrun: header_end={header_end} > actual={actual_len}")
        return result

    intervals: list[tuple[int, int, str]] = [(0, header_end, "header+descs")]
    op_counts: dict[str, int] = {}
    total_q_weights = 0
    total_f32_params = 0
    min_scale = math.inf
    max_scale = 0.0
    max_abs_bias = 0.0
    meta_u32_words: list[int] | None = None

    for i in range(desc_count):
        off = HEADER_LEN + i * DESCRIPTOR_LEN
        (did,) = struct.unpack_from("<H", raw, off)
        op, res = raw[off + 2], raw[off + 3]
        rows, cols, qo, so, bo, qlen, res2 = struct.unpack_from("<7I", raw, off + 4)

        if did != i:
            errors.append(f"desc[{i}]: id={did} != {i}")
        if res != 0 or res2 != 0:
            errors.append(f"desc[{i}]: non-zero reserved fields (res={res}, res2={res2})")

        op_name = OP_NAMES.get(op, f"OP_{op}")
        op_counts[op_name] = op_counts.get(op_name, 0) + 1

        if op in (OP_EMBED_BAG, OP_AFFINE):
            if rows == 0 or cols == 0:
                errors.append(f"desc[{i}]: zero dimension rows={rows} cols={cols}")
                continue
            if qlen != rows * cols:
                errors.append(f"desc[{i}]: q_len={qlen} != rows*cols={rows * cols}")
                continue
            vec = cols if op == OP_EMBED_BAG else rows
            sb_bytes = vec * 4
            bounds_ok = True
            for label, p_off, p_len in (("q", qo, qlen), ("scale", so, sb_bytes), ("bias", bo, sb_bytes)):
                if p_off % 16 != 0:
                    errors.append(f"desc[{i}].{label}: offset {p_off} not 16-byte aligned")
                    bounds_ok = False
                if p_off < header_end or p_off + p_len > actual_len:
                    errors.append(
                        f"desc[{i}].{label}: range [{p_off}, {p_off + p_len}) out of bounds [{header_end}, {actual_len}]"
                    )
                    bounds_ok = False
                else:
                    intervals.append((p_off, p_off + p_len, f"desc[{i}].{label}"))
            if not bounds_ok:
                continue

            scales = struct.unpack_from(f"<{vec}f", raw, so)
            biases = struct.unpack_from(f"<{vec}f", raw, bo)

            bad_scales = sum(1 for v in scales if (not math.isfinite(v) or v <= 0.0))
            bad_biases = sum(1 for v in biases if not math.isfinite(v))
            if bad_scales:
                errors.append(f"desc[{i}]: {bad_scales}/{vec} scales non-finite or <= 0")
            if bad_biases:
                errors.append(f"desc[{i}]: {bad_biases}/{vec} biases non-finite")
            if not bad_scales and vec > 0:
                s_min = min(scales)
                s_max = max(scales)
                if s_min < min_scale:
                    min_scale = s_min
                if s_max > max_scale:
                    max_scale = s_max
            if not bad_biases and vec > 0:
                b_max = max(abs(v) for v in biases)
                if b_max > max_abs_bias:
                    max_abs_bias = b_max

            total_q_weights += qlen
            total_f32_params += 2 * vec

        elif op == OP_RMSNORM:
            if rows != 1 or cols == 0 or qo != 0 or qlen != 0:
                errors.append(
                    f"desc[{i}]: OP_RMSNORM invalid header rows={rows} cols={cols} qo={qo} qlen={qlen}"
                )
                continue
            bounds_ok = True
            for label, p_off, p_len in (("eps", so, 4), ("weight", bo, cols * 4)):
                if p_off % 16 != 0:
                    errors.append(f"desc[{i}].{label}: offset {p_off} not 16-byte aligned")
                    bounds_ok = False
                if p_off < header_end or p_off + p_len > actual_len:
                    errors.append(
                        f"desc[{i}].{label}: range [{p_off}, {p_off + p_len}) out of bounds"
                    )
                    bounds_ok = False
                else:
                    intervals.append((p_off, p_off + p_len, f"desc[{i}].{label}"))
            if not bounds_ok:
                continue
            (eps,) = struct.unpack_from("<f", raw, so)
            if not math.isfinite(eps) or eps <= 0.0:
                errors.append(f"desc[{i}]: OP_RMSNORM invalid eps={eps}")
            weights = struct.unpack_from(f"<{cols}f", raw, bo)
            bad_w = sum(1 for v in weights if not math.isfinite(v))
            if bad_w:
                errors.append(f"desc[{i}]: OP_RMSNORM {bad_w}/{cols} weights non-finite")
            total_f32_params += cols + 1

        elif op == OP_META_U32:
            if rows != 1 or cols == 0 or cols > 1024 or qlen != cols * 4 or so != 0 or bo != 0:
                errors.append(
                    f"desc[{i}]: OP_META_U32 invalid header rows={rows} cols={cols} qlen={qlen} so={so} bo={bo}"
                )
                continue
            if qo % 16 != 0:
                errors.append(f"desc[{i}].meta: offset {qo} not 16-byte aligned")
                continue
            if qo < header_end or qo + qlen > actual_len:
                errors.append(f"desc[{i}].meta: range [{qo}, {qo + qlen}) out of bounds")
                continue
            intervals.append((qo, qo + qlen, f"desc[{i}].meta"))
            meta_u32_words = list(struct.unpack_from(f"<{cols}I", raw, qo))
        else:
            errors.append(f"desc[{i}]: unsupported op={op}")

    # Verify non-overlapping payloads & exact zero padding everywhere
    intervals.sort(key=lambda t: (t[0], t[1]))
    overlap_count = 0
    for (s1, e1, n1), (s2, e2, n2) in zip(intervals, intervals[1:]):
        if s2 < e1:
            overlap_count += 1
            if overlap_count <= 5:
                errors.append(f"overlapping payloads: {n1}[{s1},{e1}) vs {n2}[{s2},{e2})")

    nonzero_pad_gaps = 0
    pad_bytes_total = 0
    cursor = header_end
    for s, e, _ in intervals[1:]:
        if s > cursor:
            gap = raw[cursor:s]
            pad_bytes_total += len(gap)
            if any(gap):
                nonzero_pad_gaps += 1
                if nonzero_pad_gaps <= 5:
                    errors.append(f"non-zero padding in gap [{cursor}, {s})")
        if e > cursor:
            cursor = e
    if cursor < actual_len:
        tail = raw[cursor:actual_len]
        pad_bytes_total += len(tail)
        if any(tail):
            nonzero_pad_gaps += 1
            errors.append(f"non-zero trailing padding in [{cursor}, {actual_len})")

    result.update(
        {
            "op_counts": op_counts,
            "int8_weights": total_q_weights,
            "f32_params": total_f32_params,
            "padding_bytes": pad_bytes_total,
            "alignment_ok": not any("aligned" in e for e in errors),
            "zero_padding_ok": nonzero_pad_gaps == 0,
            "no_overlaps_ok": overlap_count == 0,
            "scale_min": None if math.isinf(min_scale) else round(min_scale, 8),
            "scale_max": None if max_scale == 0.0 else round(max_scale, 8),
            "max_abs_bias": round(max_abs_bias, 6),
        }
    )
    if meta_u32_words is not None:
        result["meta_u32"] = meta_u32_words

    result["ok"] = len(errors) == 0
    return result


def scan_and_verify_ihbn_candidates() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan all candidate directories and verify every `.ihbn` file found."""
    dir_records: list[dict[str, Any]] = []
    binary_records: list[dict[str, Any]] = []

    for rel_dir, group_tag, expected_present in CANDIDATE_DIRS:
        dpath = REPO_ROOT / rel_dir
        exists = dpath.is_dir()
        files = sorted(dpath.glob("*.ihbn")) if exists else []
        dir_records.append(
            {
                "dir": rel_dir,
                "group": group_tag,
                "present": exists,
                "expected_present": expected_present,
                "ihbn_count": len(files),
            }
        )
        for fp in files:
            rec = verify_ihbn_binary(fp)
            rec["group"] = group_tag
            binary_records.append(rec)

    return dir_records, binary_records


def verify_promotion_parity(binary_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify all required promoted files exist and satisfy cross-directory SHA-256 & layout parity."""
    by_path = {b["path"]: b for b in binary_records}
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. All required promoted artifacts exist and passed binary verification
    for req in REQUIRED_PROMOTED_FILES:
        rec = by_path.get(req)
        ok = bool(rec and rec["ok"])
        checks.append(
            {
                "check": f"required_present:{req}",
                "ok": ok,
                "sha256_12": rec["sha256_12"] if rec else None,
                "layout": rec.get("layout") if rec else None,
            }
        )
        if not ok:
            errors.append(f"required promoted binary missing or invalid: {req}")

    # 2. Exact SHA-256 byte-parity between models/ and extension/models/ for belief & play
    for fname in ("belief.ihbn", "play.ihbn"):
        m_rec = by_path.get(f"models/{fname}")
        e_rec = by_path.get(f"extension/models/{fname}")
        ok = bool(m_rec and e_rec and m_rec["sha256"] == e_rec["sha256"])
        checks.append(
            {
                "check": f"parity:models/{fname}==extension/models/{fname}",
                "ok": ok,
                "models_sha256_12": m_rec["sha256_12"] if m_rec else None,
                "extension_sha256_12": e_rec["sha256_12"] if e_rec else None,
            }
        )
        if not ok:
            errors.append(f"SHA-256 mismatch between models/{fname} and extension/models/{fname}")

    # 3. Layout constraints for promoted teacher_v4 & extension WASM-compat pass
    t_rec = by_path.get("models/teacher_v4.ihbn")
    t_ok = bool(
        t_rec
        and t_rec["ok"]
        and t_rec.get("model_kind") == MODEL_KIND_PLAY_TRANSFORMER
        and t_rec.get("arch_id") == f"0x{ARCH_ID_PLAY_V4_TRANSFORMER:08x}"
    )
    checks.append(
        {
            "check": "layout:models/teacher_v4.ihbn==LayoutB_Transformer",
            "ok": t_ok,
            "layout": t_rec.get("layout") if t_rec else None,
        }
    )
    if not t_ok:
        errors.append("models/teacher_v4.ihbn is not a valid Layout B PlayBeliefTransformerV4")

    ep_rec = by_path.get("extension/models/pass.ihbn")
    ep_ok = bool(ep_rec and ep_rec["ok"] and ep_rec.get("desc_count") == 5)
    checks.append(
        {
            "check": "layout:extension/models/pass.ihbn==5desc_WASM_compat",
            "ok": ep_ok,
            "layout": ep_rec.get("layout") if ep_rec else None,
        }
    )
    if not ep_ok:
        errors.append("extension/models/pass.ihbn must be a valid 5-descriptor WASM-compatible pass model")

    # 4. Source provenance mapping (match each promoted binary against v12 checkpoints)
    provenance: dict[str, list[str]] = {}
    ckpt_records = [b for b in binary_records if b["path"].startswith("ml/checkpoints/")]
    for req in REQUIRED_PROMOTED_FILES:
        rec = by_path.get(req)
        if not rec:
            continue
        matches = [c["path"] for c in ckpt_records if c["sha256"] == rec["sha256"]]
        provenance[req] = matches

    return {
        "ok": len(errors) == 0,
        "checks": checks,
        "provenance": provenance,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 2. Unit Test Suite Runners (Python + Node, zero GPU dependency)
# ---------------------------------------------------------------------------


_INLINE_PYTEST_RUNNER = r"""
import importlib.util
import inspect
import itertools
import sys
import time
import types
from pathlib import Path

test_path = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(test_path.parent))

# Minimal zero-dependency pytest shim supporting @pytest.mark.parametrize
pytest_mod = types.ModuleType("pytest")

class _MarkNamespace:
    @staticmethod
    def parametrize(argnames, argvalues):
        names = [n.strip() for n in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
        vals = list(argvalues)
        def _dec(fn):
            existing = getattr(fn, "_ih_parametrize", [])
            existing.append((names, vals))
            fn._ih_parametrize = existing
            return fn
        return _dec

pytest_mod.mark = _MarkNamespace()
sys.modules["pytest"] = pytest_mod

spec = importlib.util.spec_from_file_location(test_path.stem, test_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

t0 = time.perf_counter()
passed = 0
for name, obj in list(mod.__dict__.items()):
    if not (name.startswith("test_") and callable(obj)):
        continue
    params = getattr(obj, "_ih_parametrize", None)
    if not params:
        obj()
        passed += 1
        print(f"PASS {name}", flush=True)
    else:
        # Expand decorators in outer-to-inner order
        blocks = list(reversed(params))
        all_names = []
        combos_lists = []
        for names, vals in blocks:
            all_names.extend(names)
            norm = []
            for v in vals:
                if len(names) == 1:
                    norm.append((v,))
                else:
                    norm.append(tuple(v))
            combos_lists.append(norm)
        for prod in itertools.product(*combos_lists):
            flat = [x for tup in prod for x in tup]
            kwargs = dict(zip(all_names, flat))
            label = "-".join(str(x) for x in flat)
            obj(**kwargs)
            passed += 1
            print(f"PASS {name}[{label}]", flush=True)

print(f"All {passed} tests passed in {time.perf_counter() - t0:.2f}s", flush=True)
"""


def _resolve_python(override: str | None) -> str:
    if override:
        return override
    venv_py = REPO_ROOT / "ml" / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _has_pytest(py_bin: str) -> bool:
    cp = subprocess.run(
        [py_bin, "-c", "import pytest"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return cp.returncode == 0


def _run_subprocess_suite(name: str, cmd: list[str], cwd: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cp = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    out = (cp.stdout or "").strip()
    err = (cp.stderr or "").strip()
    pass_lines = [ln for ln in out.splitlines() if ln.strip().startswith("PASS ")]
    summary_line = ""
    for ln in reversed(out.splitlines()):
        s = ln.strip()
        if s:
            summary_line = s
            break
    m_passed = re.search(r"(\d+)\s+(?:PlayOK simulation\s+)?tests?\s+passed|(\d+)\s+passed", out)
    cases_passed = int(m_passed.group(1) or m_passed.group(2)) if m_passed else len(pass_lines)

    return {
        "name": name,
        "command": " ".join(cmd),
        "ok": cp.returncode == 0,
        "returncode": cp.returncode,
        "elapsed_sec": elapsed,
        "cases_passed": cases_passed,
        "summary": summary_line,
        "stderr_tail": "\n".join(err.splitlines()[-15:]) if err else "",
        "stdout_tail": "\n".join(out.splitlines()[-15:]) if (cp.returncode != 0 and out) else "",
    }


def run_unit_test_suites(py_bin: str, node_bin: str) -> list[dict[str, Any]]:
    suites: list[dict[str, Any]] = []

    # 1. ml/test_pass_v4.py
    suites.append(
        _run_subprocess_suite(
            "ml/test_pass_v4.py",
            [py_bin, "ml/test_pass_v4.py"],
            REPO_ROOT,
        )
    )

    # 2. ml/test_arch_v4.py (use pytest if installed, else built-in parametrize shim)
    if _has_pytest(py_bin):
        arch_cmd = [py_bin, "-m", "pytest", "-q", "ml/test_arch_v4.py"]
    else:
        arch_cmd = [py_bin, "-c", _INLINE_PYTEST_RUNNER, "ml/test_arch_v4.py"]
    suites.append(
        _run_subprocess_suite(
            "ml/test_arch_v4.py",
            arch_cmd,
            REPO_ROOT,
        )
    )

    # 3. scripts/test_playok_bridge.mjs
    suites.append(
        _run_subprocess_suite(
            "scripts/test_playok_bridge.mjs",
            [node_bin, "scripts/test_playok_bridge.mjs"],
            REPO_ROOT,
        )
    )
    return suites


# ---------------------------------------------------------------------------
# 3. Zero-Leakage PlayOK Wild Benchmark Runner
# ---------------------------------------------------------------------------


def discover_wild_eval_model_specs(binary_records: list[dict[str, Any]] | None = None) -> list[tuple[str, str]]:
    """Discover promoted `models/` + `models/teacher_v4.ihbn` + `extension/models/` + v12 candidates."""
    specs: list[tuple[str, str]] = []
    sha_by_rel = {b["path"]: b["sha256"] for b in (binary_records or [])}

    # 1. Promoted v12 core bundle (`models/belief.ihbn`, `models/play.ihbn`, `models/pass.ihbn`)
    promoted_core = [
        REPO_ROOT / "models" / fn
        for fn in ("belief.ihbn", "play.ihbn", "pass.ihbn")
        if (REPO_ROOT / "models" / fn).is_file()
    ]
    if promoted_core:
        specs.append(("promoted_v12_core", ",".join(str(p) for p in promoted_core)))

    # 2. Promoted v12 root transformer (`models/teacher_v4.ihbn`)
    promoted_teacher = REPO_ROOT / "models" / "teacher_v4.ihbn"
    if promoted_teacher.is_file():
        specs.append(("promoted_v12_teacher_v4", str(promoted_teacher)))

    # 3. Promoted browser extension bundle (`extension/models/{belief,play,pass}.ihbn`)
    ext_parts = [
        REPO_ROOT / "extension" / "models" / fn
        for fn in ("belief.ihbn", "play.ihbn", "pass.ihbn")
        if (REPO_ROOT / "extension" / "models" / fn).is_file()
    ]
    if ext_parts:
        specs.append(("promoted_extension", ",".join(str(p) for p in ext_parts)))

    # 4. v12 PassNet candidates
    pass_dir = REPO_ROOT / "ml" / "checkpoints" / "v12_pass"
    for name, fname in (
        ("v12_pass_compat", "pass_v12_compat.ihbn"),
        ("v12_pass_v4_8desc", "pass_v12_v4_8desc.ihbn"),
        ("v12_pass_v4_8desc_r2", "pass_v12_v4_8desc_r2.ihbn"),
    ):
        p = pass_dir / fname
        if p.is_file():
            specs.append((name, str(p)))

    # 5. v12 Full runs: v4c_d384 & v4a (skip byte-identical duplicates of promoted models/teacher_v4)
    prom_bel_sha = sha_by_rel.get("models/belief.ihbn")
    prom_play_sha = sha_by_rel.get("models/play.ihbn")
    prom_tf_sha = sha_by_rel.get("models/teacher_v4.ihbn")
    for tag, rel_dir in (
        ("v12_v4c_d384", "ml/checkpoints/v12_full_v4c_d384"),
        ("v12_v4a", "ml/checkpoints/v12_full_v4a"),
    ):
        d = REPO_ROOT / rel_dir
        if not d.is_dir():
            continue
        bel_p = d / "belief.ihbn"
        play_p = d / "play.ihbn"
        v3_same_as_promoted = (
            bel_p.is_file()
            and play_p.is_file()
            and prom_bel_sha is not None
            and prom_play_sha is not None
            and sha_by_rel.get(f"{rel_dir}/belief.ihbn") == prom_bel_sha
            and sha_by_rel.get(f"{rel_dir}/play.ihbn") == prom_play_sha
        )
        v3_parts = [str(p) for p in (bel_p, play_p) if p.is_file()]
        if v3_parts and not v3_same_as_promoted:
            specs.append((f"{tag}_v3_dropin", ",".join(v3_parts)))
        play_v4_p = d / "play_v4.ihbn"
        if play_v4_p.is_file():
            specs.append((f"{tag}_play_v4", str(play_v4_p)))
        teacher_v4_p = d / "teacher_v4.ihbn"
        tf_same_as_promoted = (
            teacher_v4_p.is_file()
            and prom_tf_sha is not None
            and sha_by_rel.get(f"{rel_dir}/teacher_v4.ihbn") == prom_tf_sha
        )
        if teacher_v4_p.is_file() and not tf_same_as_promoted:
            specs.append((f"{tag}_teacher_v4", str(teacher_v4_p)))
        best_pt_p = d / "best_v12.pt"
        if best_pt_p.is_file():
            specs.append((f"{tag}_best_pt", str(best_pt_p)))

    # 6. v12 Human-Meta Play checkpoints (when present)
    for name, rel_p in (
        ("v12_human_play_v2", "ml/checkpoints/v12_human_play/human_meta_play.ihbn"),
        ("v12_human_play_v3", "ml/checkpoints/v12_human_play_v3/human_meta_play.ihbn"),
    ):
        p = REPO_ROOT / rel_p
        if p.is_file():
            specs.append((name, str(p)))

    return specs


def run_playok_wild_eval(
    py_bin: str,
    *,
    manifest_path: Path,
    val_input: Path,
    train_jsonl: Path,
    extra_high_elo: Path | None,
    binary_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    specs = discover_wild_eval_model_specs(binary_records)
    if not specs:
        return {"ok": False, "error": "no models discovered for wild eval"}

    with tempfile.NamedTemporaryFile(prefix="ih_wild_v4_", suffix=".json", delete=False) as tf:
        tmp_json = Path(tf.name)

    cmd = [
        py_bin,
        "ml/eval_playok_wild_v4.py",
        "--device",
        "cpu",
        "--manifest",
        str(manifest_path),
        "--input",
        str(val_input),
        "--train-jsonl",
        str(train_jsonl),
        "--extra-high-elo",
        str(extra_high_elo) if (extra_high_elo and extra_high_elo.is_file()) else "",
        "--out-json",
        str(tmp_json),
    ]
    for name, rhs in specs:
        cmd.extend(["--model", f"{name}={rhs}"])

    t0 = time.perf_counter()
    cp = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    try:
        if cp.returncode != 0 or not tmp_json.is_file():
            return {
                "ok": False,
                "returncode": cp.returncode,
                "elapsed_sec": elapsed,
                "error": "eval_playok_wild_v4.py failed",
                "stderr_tail": "\n".join((cp.stderr or "").splitlines()[-25:]),
                "stdout_tail": "\n".join((cp.stdout or "").splitlines()[-20:]),
            }
        payload = json.loads(tmp_json.read_text(encoding="utf-8"))
    finally:
        if tmp_json.is_file():
            tmp_json.unlink()

    dinfo = payload.get("dataset_info", {})
    errors: list[str] = []

    overlap = dinfo.get("train_val_overlap")
    if overlap != 0:
        errors.append(f"ZERO-LEAKAGE VIOLATION: train_val_overlap={overlap} != 0")
    n_uids = dinfo.get("n_locked_val_uids", 0)
    n_loaded = dinfo.get("n_locked_val_loaded", 0)
    if n_uids <= 0 or n_loaded != n_uids:
        errors.append(f"incomplete locked val set: loaded {n_loaded}/{n_uids}")

    # Verify all returned metrics are finite and compute crisp deltas vs promoted v12 core
    results = payload.get("results", [])
    baseline = next((r for r in results if r["name"] == "promoted_v12_core"), None)
    base_bel = (baseline.get("belief") or {}).get("overall_locked", {}) if baseline else {}
    base_play = (baseline.get("play") or {}).get("overall_locked", {}) if baseline else {}

    compact_rows: list[dict[str, Any]] = []
    for r in results:
        bel_all = (r.get("belief") or {}).get("overall_locked")
        play_all = (r.get("play") or {}).get("overall_locked")
        pass_m = r.get("pass")

        for section, dct in (("belief", bel_all), ("play", play_all)):
            if dct:
                for k, v in dct.items():
                    if isinstance(v, float) and not math.isfinite(v):
                        errors.append(f"{r['name']}.{section}.{k} is non-finite ({v})")

        row: dict[str, Any] = {
            "name": r["name"],
            "kinds": r.get("kinds", []),
            "elapsed_sec": r.get("elapsed_sec"),
            "belief_ce_dp": bel_all.get("belief_ce_dp") if bel_all else None,
            "belief_ce_sk": bel_all.get("belief_ce_sk") if bel_all else None,
            "qs_brier": bel_all.get("qs_brier") if bel_all else None,
            "void_acc": bel_all.get("void_acc") if bel_all else None,
            "play_top1": play_all.get("top1") if play_all else None,
            "play_top3": play_all.get("top3") if play_all else None,
            "play_nll": play_all.get("nll") if play_all else None,
            "play_ppl": play_all.get("ppl") if play_all else None,
            "deltas_vs_promoted": {},
        }
        if bel_all and base_bel:
            if bel_all.get("belief_ce_dp") is not None and base_bel.get("belief_ce_dp") is not None:
                row["deltas_vs_promoted"]["belief_ce_dp"] = round(
                    bel_all["belief_ce_dp"] - base_bel["belief_ce_dp"], 5
                )
            if bel_all.get("qs_brier") is not None and base_bel.get("qs_brier") is not None:
                row["deltas_vs_promoted"]["qs_brier"] = round(
                    bel_all["qs_brier"] - base_bel["qs_brier"], 5
                )
            if bel_all.get("void_acc") is not None and base_bel.get("void_acc") is not None:
                row["deltas_vs_promoted"]["void_acc"] = round(
                    bel_all["void_acc"] - base_bel["void_acc"], 5
                )
        if play_all and base_play:
            if play_all.get("top1") is not None and base_play.get("top1") is not None:
                row["deltas_vs_promoted"]["play_top1"] = round(
                    play_all["top1"] - base_play["top1"], 5
                )
            if play_all.get("nll") is not None and base_play.get("nll") is not None:
                row["deltas_vs_promoted"]["play_nll"] = round(
                    play_all["nll"] - base_play["nll"], 5
                )
        if pass_m:
            ss = pass_m.get("sim_stats") or {}
            right_d = ((pass_m.get("by_pass_dir") or {}).get("right") or {}).get("sim_stats") or {}
            row["pass"] = {
                "exact3_vs_gmultra": pass_m.get("exact3_vs_gmultra"),
                "mean_overlap_vs_gmultra": pass_m.get("mean_overlap_vs_gmultra"),
                "l1_gap_vs_real_humans": pass_m.get("l1_gap_vs_real_humans"),
                "qs_pass_rate": ss.get("qs_pass_rate"),
                "ak_spades_rate": ss.get("ak_spades_rate"),
                "right_aks_strip_le2_low_cond": right_d.get("aks_strip_le2_low_cond"),
            }
        compact_rows.append(row)

    return {
        "ok": len(errors) == 0,
        "elapsed_sec": elapsed,
        "dataset_info": dinfo,
        "train_val_overlap_zero": overlap == 0,
        "errors": errors,
        "models_evaluated": len(compact_rows),
        "summary_rows": compact_rows,
        "full_results": results,
    }


# ---------------------------------------------------------------------------
# 4. Git Metadata & Markdown Summary Renderer
# ---------------------------------------------------------------------------


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        cp = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return cp.stdout.strip() if cp.returncode == 0 else ""

    return {
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": _run(["rev-parse", "--short=12", "HEAD"]),
        "dirty": bool(_run(["status", "--porcelain"])),
    }


def _fmt_f(v: float | None, dec: int = 4) -> str:
    return "-" if v is None else f"{v:.{dec}f}"


def _fmt_delta(v: float | None, dec: int = 4, pct: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v * 100:+.2f}pp"
    return f"{v:+.{dec}f}"


def _fmt_pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.2f}%"


def _fmt_bytes(n: int) -> str:
    if n >= 1_048_576:
        return f"{n / 1_048_576:.2f} MB ({n:,} B)"
    return f"{n / 1024:.1f} KB ({n:,} B)"


def render_markdown_summary(manifest: dict[str, Any]) -> str:
    lines: list[str] = []
    status = manifest["status"]
    lines.append(f"# IronHeart v12 Release Verification Summary (`{status}`)")
    lines.append("")
    git = manifest["git"]
    lines.append(
        f"- **Timestamp (UTC)**: `{manifest['generated_at_utc']}` | "
        f"**Git**: `{git['branch']}@{git['commit']}` (dirty={git['dirty']})"
    )
    lines.append(f"- **Total Wall Time**: `{manifest['total_elapsed_sec']:.2f}s` (CPU-only, zero GPU dependency)")
    lines.append("")

    # 1. Unit Tests
    lines.append("## 1. Unit Test Suites")
    lines.append("")
    tests = manifest.get("tests")
    if tests is None:
        lines.append("_Skipped via `--skip-tests`._")
    else:
        lines.append("| Suite | Status | Cases | Time | Summary |")
        lines.append("|---|---|---:|---:|---|")
        for t in tests:
            st = "PASS" if t["ok"] else f"FAIL (rc={t['returncode']})"
            lines.append(
                f"| `{t['name']}` | **{st}** | {t['cases_passed']} | {t['elapsed_sec']:.2f}s | {t['summary']} |"
            )
    lines.append("")

    # 2. IHBN Binary Integrity
    lines.append("## 2. `.ihbn` Binary Integrity Verification")
    lines.append("")
    dirs = manifest["candidate_dirs"]
    absent_dirs = [d["dir"] for d in dirs if not d["present"]]
    if absent_dirs:
        lines.append(
            f"- **Pending optional directories (not yet present)**: "
            + ", ".join(f"`{d}`" for d in absent_dirs)
        )
        lines.append("")

    bins = manifest["ihbn_binaries"]
    n_ok = sum(1 for b in bins if b["ok"])
    lines.append(f"Verified **{n_ok}/{len(bins)}** `.ihbn` binaries (magic, version, kind/arch/descs, file_len, IEEE CRC-32, 16B align, zero pad, finite positive scales & finite biases):")
    lines.append("")
    lines.append("| Artifact | Layout | Kind | Arch | Rules | Descs | Size | CRC-32 | SHA-256 (12) | Status |")
    lines.append("|---|---|---|---|---:|---:|---:|---|---|---|")
    for b in bins:
        st = "PASS" if b["ok"] else "FAIL"
        lines.append(
            f"| `{b['path']}` | {b.get('layout', '-')} | `{b.get('model_kind_name', '-')}` | "
            f"`{b.get('arch_id', '-')}` | {b.get('rules_id', '-')} | {b.get('desc_count', '-')} | "
            f"{_fmt_bytes(b['bytes'])} | `{b.get('crc32', '-')}` | `{b['sha256_12']}` | **{st}** |"
        )
    lines.append("")

    # 2b. Promotion Parity & Source Provenance
    promo = manifest.get("promotion_parity")
    if promo is not None:
        lines.append("### 2b. Promoted Models Parity & Provenance (`models/` & `extension/models/`)")
        lines.append("")
        p_ok = sum(1 for c in promo["checks"] if c["ok"])
        lines.append(f"Promotion checks: **{p_ok}/{len(promo['checks'])} PASS**")
        lines.append("")
        lines.append("| Promoted Artifact | Layout | SHA-256 (12) | Source Checkpoint Match |")
        lines.append("|---|---|---|---|")
        by_path = {b["path"]: b for b in bins}
        for req in REQUIRED_PROMOTED_FILES:
            rec = by_path.get(req)
            srcs = promo.get("provenance", {}).get(req) or []
            src_str = ", ".join(f"`{s}`" for s in srcs) if srcs else "-"
            lines.append(
                f"| `{req}` | {rec.get('layout', '-') if rec else 'MISSING'} | "
                f"`{rec['sha256_12'] if rec else '-'}` | {src_str} |"
            )
        lines.append("")

    # 3. PlayOK Wild Zero-Leakage Eval
    lines.append("## 3. Zero-Leakage PlayOK Wild Benchmark (Promoted v12 & Candidates)")
    lines.append("")
    wild = manifest.get("playok_wild_eval")
    if wild is None:
        lines.append("_Skipped via `--skip-wild-eval`._")
    elif not wild.get("ok") and "dataset_info" not in wild:
        lines.append(f"**FAILED**: `{wild.get('error', 'unknown error')}`")
    else:
        di = wild["dataset_info"]
        lines.append(
            f"- **Zero-Leakage Assertion**: `train_val_overlap = {di['train_val_overlap']}` "
            f"(checked `{di['n_locked_val_loaded']}/{di['n_locked_val_uids']}` locked val hands "
            f"against `{di['n_train_uids_checked']}` train UIDs, `sha256_12={di['eval_uids_sha256_12']}`, "
            f"extra unseen >=1700 Elo hands: `{di['n_extra_unseen_high_elo_hands']}`)"
        )
        lines.append("")

        bp_rows = [r for r in wild["summary_rows"] if r["belief_ce_dp"] is not None or r["play_top1"] is not None]
        if bp_rows:
            lines.append("### 3a. Belief & Human Play (Locked Val `114` Hands)")
            lines.append("")
            lines.append(
                "| Model | Belief CE (DP) | Δ vs Promoted | Q♠ Brier | Void Acc | "
                "Play Top-1 | Δ vs Promoted | Play Top-3 | Play NLL | Δ NLL |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in bp_rows:
                d = r["deltas_vs_promoted"]
                is_base = r["name"] == "promoted_v12_core"
                lines.append(
                    f"| `{r['name']}` | {_fmt_f(r['belief_ce_dp'])} | "
                    f"{'base' if is_base else _fmt_delta(d.get('belief_ce_dp'))} | "
                    f"{_fmt_f(r['qs_brier'])} | {_fmt_pct(r['void_acc'])} | "
                    f"{_fmt_pct(r['play_top1'])} | "
                    f"{'base' if is_base else _fmt_delta(d.get('play_top1'), pct=True)} | "
                    f"{_fmt_pct(r['play_top3'])} | {_fmt_f(r['play_nll'])} | "
                    f"{'base' if is_base else _fmt_delta(d.get('play_nll'))} |"
                )
            lines.append("")

        pass_rows = [r for r in wild["summary_rows"] if r.get("pass") is not None]
        if pass_rows:
            lines.append("### 3b. PassNet Candidates (vs Locked-Val Real Humans & Live `gm-ultra`)")
            lines.append("")
            lines.append(
                "| Model | Exact 3/3 vs gm-u | Overlap/3 | L1 Gap vs Humans | Q♠% | A♠/K♠% | Right Strip A♠/K♠ (<=2 low♠) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for r in pass_rows:
                pm = r["pass"]
                lines.append(
                    f"| `{r['name']}` | {_fmt_pct(pm.get('exact3_vs_gmultra'))} | "
                    f"{_fmt_f(pm.get('mean_overlap_vs_gmultra'), 2)} | "
                    f"{_fmt_f(pm.get('l1_gap_vs_real_humans'))} | "
                    f"{_fmt_pct(pm.get('qs_pass_rate'))} | "
                    f"{_fmt_pct(pm.get('ak_spades_rate'))} | "
                    f"{_fmt_pct(pm.get('right_aks_strip_le2_low_cond'))} |"
                )
            lines.append("")

    if manifest["failures"]:
        lines.append("## Failures")
        lines.append("")
        for f in manifest["failures"]:
            lines.append(f"- {f}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IronHeart v12 Release Verification & Manifest Generator")
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "ml" / "opt_reviews" / "v12_release_manifest.json"),
        help="Output machine-readable JSON manifest path",
    )
    ap.add_argument(
        "--out-md",
        default=str(REPO_ROOT / "ml" / "opt_reviews" / "v12_release_summary.md"),
        help="Output Markdown summary report path",
    )
    ap.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "ml" / "data" / "locked_playok_val_uids.json"),
        help="Locked PlayOK val UIDs manifest JSON",
    )
    ap.add_argument(
        "--val-input",
        default="/tmp/live_hands_all.jsonl",
        help="Primary PlayOK JSONL containing all locked val hands",
    )
    ap.add_argument(
        "--train-jsonl",
        default=str(REPO_ROOT / "ml" / "data" / "human_hands_train.jsonl"),
        help="Train JSONL for hard 0-overlap zero-leakage assertion",
    )
    ap.add_argument(
        "--extra-high-elo",
        default=str(REPO_ROOT / "ml" / "data" / "playok_spectated_hands.jsonl"),
        help="Optional spectated JSONL for unseen >=1700 Elo slice",
    )
    ap.add_argument("--python", default="", help="Optional Python interpreter override (default: ml/.venv/bin/python)")
    ap.add_argument("--node", default="", help="Optional Node.js binary override")
    ap.add_argument("--skip-tests", action="store_true", help="Skip unit test suites")
    ap.add_argument("--skip-wild-eval", action="store_true", help="Skip PlayOK wild benchmark")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    py_bin = _resolve_python(args.python or None)
    node_bin = args.node or shutil.which("node") or "node"
    failures: list[str] = []

    print("[1/3] Running unit test suites...", flush=True)
    tests: list[dict[str, Any]] | None = None
    if not args.skip_tests:
        tests = run_unit_test_suites(py_bin, node_bin)
        for t in tests:
            tag = "PASS" if t["ok"] else "FAIL"
            print(f"  {tag:4s} {t['name']:34s} ({t['cases_passed']:2d} cases, {t['elapsed_sec']:.2f}s)", flush=True)
            if not t["ok"]:
                failures.append(f"unit test failed: {t['name']} (rc={t['returncode']})")
    else:
        print("  SKIP (--skip-tests)", flush=True)

    print("[2/3] Verifying promoted & candidate .ihbn binaries...", flush=True)
    dir_records, binary_records = scan_and_verify_ihbn_candidates()
    for d in dir_records:
        if d["expected_present"] and not d["present"]:
            failures.append(f"expected directory missing: {d['dir']}")
    if not binary_records:
        failures.append("no .ihbn binaries found to verify")
    for b in binary_records:
        tag = "PASS" if b["ok"] else "FAIL"
        print(
            f"  {tag:4s} {b['path']:54s} {b.get('layout', '-'):34s} crc={b.get('crc32', '-')} ({b['bytes']:,} B)",
            flush=True,
        )
        if not b["ok"]:
            failures.append(f"ihbn verification failed: {b['path']}: {'; '.join(b['errors'])}")

    promotion_parity = verify_promotion_parity(binary_records)
    p_tag = "PASS" if promotion_parity["ok"] else "FAIL"
    p_ok = sum(1 for c in promotion_parity["checks"] if c["ok"])
    print(f"  {p_tag:4s} promotion_parity ({p_ok}/{len(promotion_parity['checks'])} checks)", flush=True)
    for err in promotion_parity["errors"]:
        failures.append(f"promotion parity failed: {err}")

    print("[3/3] Running zero-leakage PlayOK wild benchmark (CPU)...", flush=True)
    wild: dict[str, Any] | None = None
    if not args.skip_wild_eval:
        wild = run_playok_wild_eval(
            py_bin,
            manifest_path=Path(args.manifest),
            val_input=Path(args.val_input),
            train_jsonl=Path(args.train_jsonl),
            extra_high_elo=Path(args.extra_high_elo) if args.extra_high_elo else None,
            binary_records=binary_records,
        )
        if wild.get("ok"):
            di = wild["dataset_info"]
            print(
                f"  PASS eval_playok_wild_v4.py ({wild['models_evaluated']} models, "
                f"train_val_overlap={di['train_val_overlap']}, "
                f"locked_val={di['n_locked_val_loaded']}/{di['n_locked_val_uids']}, "
                f"{wild['elapsed_sec']:.2f}s)",
                flush=True,
            )
        else:
            err_msg = wild.get("error") or "; ".join(wild.get("errors", []))
            print(f"  FAIL eval_playok_wild_v4.py: {err_msg}", flush=True)
            failures.append(f"playok wild eval failed: {err_msg}")
    else:
        print("  SKIP (--skip-wild-eval)", flush=True)

    total_elapsed = round(time.perf_counter() - t0, 2)
    status = "PASS" if not failures else "FAIL"

    manifest: dict[str, Any] = {
        "schema_version": "ironheart.v12_release_manifest.v1",
        "status": status,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_sec": total_elapsed,
        "git": _git_info(),
        "environment": {
            "python": py_bin,
            "node": node_bin,
        },
        "failures": failures,
        "tests": tests,
        "candidate_dirs": dir_records,
        "ihbn_binaries": binary_records,
        "promotion_parity": promotion_parity,
        "playok_wild_eval": wild,
    }

    md_text = render_markdown_summary(manifest)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text + "\n", encoding="utf-8")

    print("", flush=True)
    print(f"STATUS: {status} (total={total_elapsed:.2f}s)", flush=True)
    print(f"Manifest JSON -> {out_json}", flush=True)
    print(f"Summary MD    -> {out_md}", flush=True)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
