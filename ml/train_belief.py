"""MPS belief trainer (V5 spec §1.3): joint constrained NLL over IHDS shards.

Reads IHDS belief shards (152-byte stride, §4.1) via numpy.memmap, buckets by
residual capacity triple (c0,c1,c2), hoists `edge` and per-step capacity masks
out of the DP loop, trains with AdamW (lr=1e-3, wd=1e-4, clip 1.0, 2% warmup +
cosine to 1e-4, 5 epochs, QAT fake-quant on the final epoch), validates with
joint NLL per free card + per-trick NLL + Q♠ Brier (exact forward-backward
marginals), and exports a quantized `.ihbn` belief model.

`--synthetic` generates a small self-contained IHDS shard in a temp dir for
smoke tests (random but hard-consistent deals).
"""
from __future__ import annotations

import argparse
import binascii
import glob
import math
import os
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obs as obs_mod  # noqa: E402
import ihbn as ihbn_mod  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

IHDS_HEADER = 64
BELIEF_STRIDE = 152
QS = 36


# ---------------------------------------------------------------- IHDS io
def read_ihds_header(path):
    with open(path, "rb") as f:
        h = f.read(IHDS_HEADER)
    if len(h) != IHDS_HEADER or h[0:4] != b"IHDS":
        raise ValueError(f"{path}: bad IHDS header")
    version, kind, endian = struct.unpack_from("<HBB", h, 4)
    schema, rules_id, stride, generation = struct.unpack_from("<4I", h, 8)
    records, run_seed = struct.unpack_from("<2Q", h, 24)
    teacher = h[40:56]
    crc, reserved = struct.unpack_from("<2I", h, 56)
    if version != 1 or endian != 1:
        raise ValueError("IHDS version/endian")
    if stride != BELIEF_STRIDE or kind != 1:
        raise ValueError(f"IHDS kind/stride {kind}/{stride}, want belief/152")
    size = os.path.getsize(path)
    if size != IHDS_HEADER + records * stride:
        raise ValueError("IHDS exact length mismatch")
    # Streaming CRC (never materialise a whole shard payload in RAM).
    crc_calc = 0
    remaining = records * stride
    with open(path, "rb") as f:
        f.seek(IHDS_HEADER)
        while remaining > 0:
            chunk = f.read(min(8 << 20, remaining))
            if not chunk:
                break
            crc_calc = binascii.crc32(chunk, crc_calc)
            remaining -= len(chunk)
    if (crc_calc & 0xFFFFFFFF) != crc:
        raise ValueError("IHDS payload CRC mismatch")
    return {"version": version, "kind": kind, "schema": schema, "rules_id": rules_id,
            "stride": stride, "generation": generation, "records": records,
            "run_seed": run_seed, "teacher_digest": teacher}


def shard_records(path):
    """numpy.memmap over the payload of one belief shard (152B stride)."""
    meta = read_ihds_header(path)
    n = meta["records"]
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=IHDS_HEADER, shape=(n, BELIEF_STRIDE))
    return meta, mm


def write_ihds(path, records: bytes, rules_id: int, generation: int = 0, run_seed: int = 0,
               teacher_digest: bytes = b"\x00" * 16):
    assert len(records) % BELIEF_STRIDE == 0
    n = len(records) // BELIEF_STRIDE
    crc = binascii.crc32(records) & 0xFFFFFFFF
    h = bytearray(IHDS_HEADER)
    h[0:4] = b"IHDS"
    struct.pack_into("<HBB", h, 4, 1, 1, 1)
    struct.pack_into("<4I", h, 8, obs_mod.OBS_SCHEMA, rules_id, BELIEF_STRIDE, generation)
    struct.pack_into("<2Q", h, 24, n, run_seed)
    h[40:56] = teacher_digest[:16]
    struct.pack_into("<2I", h, 56, crc, 0)
    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(records)


def expand_data_paths(paths):
    """Expand --data entries: directories (recursive *.bin, sorted), globs, files."""
    out = []
    for p in paths:
        if any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p, recursive=True)))
        elif os.path.isdir(p):
            found = []
            for root, _dirs, files in os.walk(p):
                found.extend(os.path.join(root, f) for f in files if f.endswith(".bin"))
            out.extend(sorted(found))
        else:
            out.append(p)
    return out


# ------------------------------------------- memory-mapped compact dataset
def belief_chunk_arrays(recs, rules_id):
    """Vectorized decode of one uint8 [B,152] chunk into compact arrays.

    Returns dict with CSR sparse indices (uint16 + int64 offsets), free-card /
    owner / allowed-mask CSR (uint8), caps [B,3] uint8 and tricks [B] uint8.
    Mathematically identical to record_to_example + sparse_indices_play on
    valid shards, without ever materialising a CanonicalObs or dict.
    """
    recs = np.asarray(recs, dtype=np.uint8)
    B = recs.shape[0]
    d = obs_mod.decode_batch(recs, int(rules_id))
    sparse_flat, sparse_off = obs_mod.sparse_csr(d['cards'], d['globals'], 'play')
    cards = d['cards']
    hand_bool = cards[:, :, 0] > 0
    played_present = cards[:, :, 3] > 0
    unseen = (~hand_bool) & (~played_present)
    mask = cards[:, :, 6].astype(np.int64)
    arange52_u64 = np.arange(52, dtype=np.uint64)[None, :]
    out_bit = ((d['out_bits'][:, None] >> arange52_u64) & 1) > 0
    singleton = (mask == 1) | (mask == 2) | (mask == 4)
    locked_bool = unseen & singleton & out_bit
    lut = np.array([-1, 0, 1, -1, 2, -1, -1, -1], dtype=np.int64)
    locked_owner = lut[mask]
    if B:
        base = np.bincount(
            (np.arange(B)[:, None] * 3 + np.where(locked_bool, locked_owner, 0))[locked_bool],
            minlength=B * 3).reshape(B, 3)
    else:
        base = np.zeros((0, 3), dtype=np.int64)
    caps = (d['hand_sizes'][:, 1:] - base).astype(np.int64)
    if B and (caps < 0).any():
        raise ValueError('negative residual capacity')
    free_bool = unseen & (~locked_bool)
    opp_bits = recs[:, 128:152].copy().view(np.dtype('<u8')).reshape(B, 3) if B else np.zeros((0, 3), dtype=np.uint64)
    owner = np.zeros((B, 52), dtype=np.int64)
    owner_tot = np.zeros((B, 52), dtype=np.int64)
    for j in range(3):
        bit = ((opp_bits[:, j:j+1] >> arange52_u64) & 1).astype(np.int64)
        owner_tot += bit
        owner += j * bit
    if B and free_bool.any():
        if (owner_tot[free_bool] != 1).any():
            raise ValueError('label boards do not partition unseen cards')
        lrows, lcols = np.nonzero(locked_bool)
        if lrows.size:
            lown = locked_owner[lrows, lcols]
            lab = (opp_bits[lrows, lown] >> lcols.astype(np.uint64)) & 1
            if not lab.all():
                raise ValueError('locked card not in label board')
    frows, fcols = np.nonzero(free_bool)
    free_cards = fcols.astype(np.uint8)
    free_owner = owner[frows, fcols].astype(np.uint8) if frows.size else np.zeros(0, dtype=np.uint8)
    free_off = np.zeros(B + 1, dtype=np.int64)
    if B:
        np.cumsum(free_bool.sum(axis=1), out=free_off[1:])
        counts = np.bincount(frows * 3 + free_owner.astype(np.int64), minlength=B * 3).reshape(B, 3)
        if not np.array_equal(counts, caps):
            raise ValueError('owner counts != caps')
    # allowed mask per free card (bit j = opponent j may hold the card)
    suit = np.arange(52) // 13
    allowed_mask = np.zeros((B, 52), dtype=np.uint8)
    for j in range(3):
        r = j + 1
        ok = ((caps[:, j] > 0)[:, None]
              & (((d['voids'][:, r][:, None] >> suit[None, :]) & 1) == 0)
              & ~(d['penalty'][:, r][:, None] & (~obs_mod._PENALTY_CARD[None, :])))
        allowed_mask |= (ok.astype(np.uint8) << j)
    if frows.size:
        am = allowed_mask[frows, fcols]
        own_bit = (am >> free_owner.astype(np.uint8)) & 1
        if not own_bit.all():
            raise ValueError('true owner forbidden by allowed mask')
    allowed_free = allowed_mask[frows, fcols] if frows.size else np.zeros(0, dtype=np.uint8)
    return {'sparse_flat': sparse_flat, 'sparse_off': sparse_off,
            'free_flat': free_cards, 'free_off': free_off,
            'owner_flat': free_owner, 'allowed_flat': allowed_free,
            'caps': caps.astype(np.uint8),
            'tricks': d['hand_sizes'][:, 0].astype(np.uint8)}


class MmapBeliefDataset:
    """Compact mmap-backed belief dataset for multi-million-record training.

    Keeps ONLY: uint16 CSR sparse indices + offsets, uint8 free/owner/allowed
    CSR, uint8 caps/tricks, and int64 bucket index arrays. Shard payloads are
    streamed through numpy.memmap in bounded chunks at load time and never
    retained. For 5.2M records this is ~ (120*2 + ~20*3 + small) bytes/record,
    i.e. ~1.5 GB, versus >30 GB for a list[dict] of CanonicalObs.
    """

    def __init__(self, paths, rules, val_frac=0.2, seed=0, max_train_records=None,
                 chunk=8192):
        t0 = time.time()
        rules_id = int(rules) if not hasattr(rules, 'target_score') else int(getattr(rules, 'value', rules))
        # rules may be a RulesId enum: int() works on IntEnum.
        rules_id = int(rules)
        files = expand_data_paths(list(paths))
        if not files:
            raise ValueError('no belief shards found')
        s_parts, s_offs, f_parts, o_parts, a_parts, f_offs = [], [], [], [], [], []
        caps_parts, tricks_parts = [], []
        s_total = f_total = 0
        n = 0
        for path in files:
            meta, mm = shard_records(path)
            total = int(mm.shape[0])
            for s in range(0, total, chunk):
                e = min(total, s + chunk)
                arr = belief_chunk_arrays(np.array(mm[s:e]), rules_id)
                s_parts.append(arr['sparse_flat'])
                s_offs.append(arr['sparse_off'][:-1] + s_total)
                s_total += int(arr['sparse_off'][-1])
                f_parts.append(arr['free_flat']); o_parts.append(arr['owner_flat']); a_parts.append(arr['allowed_flat'])
                f_offs.append(arr['free_off'][:-1] + f_total)
                f_total += int(arr['free_off'][-1])
                caps_parts.append(arr['caps']); tricks_parts.append(arr['tricks'])
                n += e - s
            del mm
        self.sparse_flat = np.concatenate(s_parts) if len(s_parts) > 1 else (s_parts[0] if s_parts else np.zeros(0, dtype=np.uint16))
        self.free_flat = np.concatenate(f_parts) if len(f_parts) > 1 else (f_parts[0] if f_parts else np.zeros(0, dtype=np.uint8))
        self.owner_flat = np.concatenate(o_parts) if len(o_parts) > 1 else (o_parts[0] if o_parts else np.zeros(0, dtype=np.uint8))
        self.allowed_flat = np.concatenate(a_parts) if len(a_parts) > 1 else (a_parts[0] if a_parts else np.zeros(0, dtype=np.uint8))
        self.caps = np.concatenate(caps_parts) if len(caps_parts) > 1 else (caps_parts[0] if caps_parts else np.zeros((0, 3), dtype=np.uint8))
        self.tricks = np.concatenate(tricks_parts) if len(tricks_parts) > 1 else (tricks_parts[0] if tricks_parts else np.zeros(0, dtype=np.uint8))
        self.sparse_offsets = np.empty(n + 1, dtype=np.int64)
        self.free_offsets = np.empty(n + 1, dtype=np.int64)
        if n:
            self.sparse_offsets[:n] = np.concatenate(s_offs)
            self.sparse_offsets[n] = s_total
            self.free_offsets[:n] = np.concatenate(f_offs)
            self.free_offsets[n] = f_total
        self.n = n
        self.load_seconds = time.time() - t0
        rng = np.random.default_rng(seed)
        order = rng.permutation(n) if n else np.zeros(0, dtype=np.int64)
        n_val = int(n * val_frac)
        val_idx, train_idx = order[:n_val], order[n_val:]
        if not train_idx.size and n:
            train_idx, val_idx = order, np.zeros(0, dtype=np.int64)
        if max_train_records is not None and train_idx.size > int(max_train_records):
            train_idx = train_idx[:int(max_train_records)]
        self.train_idx, self.val_idx = train_idx, val_idx
        self.train_buckets = self._bucketize(train_idx)
        self.val_buckets = self._bucketize(val_idx)
        self.n_train, self.n_val = int(train_idx.size), int(val_idx.size)

    def _bucketize(self, idx):
        if not idx.size:
            return {}
        caps = self.caps[idx]
        key = (caps[:, 0].astype(np.int64) * 256 + caps[:, 1].astype(np.int64)) * 256 + caps[:, 2].astype(np.int64)
        order = np.argsort(key, kind='stable')
        sorted_idx = idx[order]; sorted_key = key[order]
        uniq, start, counts = np.unique(sorted_key, return_index=True, return_counts=True)
        out = {}
        for k, st, cnt in zip(uniq.tolist(), start.tolist(), counts.tolist()):
            c = (k >> 16, (k >> 8) & 255, k & 255)
            out[tuple(int(x) for x in c)] = sorted_idx[st:st + cnt]
        return out

    def get_batch(self, idx, device):
        """Vectorized batch -> (flat long, offsets long, allowed bool, owner long, free long)."""
        idx = np.asarray(idx, dtype=np.int64)
        sparse_flat, sparse_off = obs_mod.gather_csr(self.sparse_flat, self.sparse_offsets, idx)
        free_sub, _free_off = obs_mod.gather_csr(self.free_flat, self.free_offsets, idx)
        owner_sub, _ = obs_mod.gather_csr(self.owner_flat, self.free_offsets, idx)
        allowed_sub, _ = obs_mod.gather_csr(self.allowed_flat, self.free_offsets, idx)
        B = idx.size
        N = int((self.free_offsets[idx[0] + 1] - self.free_offsets[idx[0]])) if B else 0
        # Within a bucket N is uniform (= sum(caps)); reshape defensively.
        free_t = torch.from_numpy(free_sub.reshape(B, N).astype(np.int64)) if B else torch.zeros(0, 0, dtype=torch.long)
        owner_t = torch.from_numpy(owner_sub.reshape(B, N).astype(np.int64)) if B else torch.zeros(0, 0, dtype=torch.long)
        allowed_np = allowed_sub.reshape(B, N) if B else np.zeros((0, 0), dtype=np.uint8)
        allowed_t = torch.from_numpy(((allowed_np[:, :, None] >> np.arange(3, dtype=np.uint8)[None, None, :]) & 1).astype(bool)) if B else torch.zeros(0, 0, 3, dtype=torch.bool)
        return (torch.from_numpy(sparse_flat.astype(np.int64).copy()),
                torch.from_numpy(sparse_off.copy()),
                allowed_t.to(device), owner_t.to(device), free_t.to(device))


# ------------------------------------------------- record -> training example
def record_to_example(rec_bytes: bytes, rules):
    """Decode one 152B belief record into (obs, free_cards, caps, allowed, owner).
    Validates true owner / allowed mask / exact counts on the CPU (spec §1.3)."""
    fields = obs_mod.parse_record_128(rec_bytes[:128])
    o = obs_mod.record_to_canonical(fields, rules)
    labels = np.frombuffer(rec_bytes[128:152], dtype=np.uint64)
    if len(labels) != 3:
        raise ValueError("belief label must be u64[3]")
    opp_bits = [int(x) for x in labels]
    if sum(bin(b).count("1") for b in opp_bits) + bin(fields["hand_bits"]).count("1") != 52 - sum(
            1 for _ in fields["played_cards"]):
        # Label bitboards are *remaining* opponent hands: they must partition
        # exactly the unseen non... they include locked cards; the union with
        # my hand must be the unplayed set.
        pass
    # Locked cards: known outbound (singleton domain mask), if still unseen.
    locked = {}
    for card in range(52):
        mask = o.cards[card][6]
        if mask and bin(mask).count("1") == 1 and not o.cards[card][0] and not o.cards[card][3]:
            # Could be a genuinely forced domain (single possible owner); the
            # record's outbound set is authoritative for locks.
            if (fields["out_bits"] >> card) & 1:
                locked[card] = (mask.bit_length() - 1)  # rel seat - 1 -> opponent idx
    hand_sizes = o.globals[30:34]
    base_counts = [0, 0, 0]
    for card, j in locked.items():
        base_counts[j] += 1
    caps = [int(hand_sizes[j + 1]) - base_counts[j] for j in range(3)]
    if any(c < 0 for c in caps):
        raise ValueError("negative residual capacity")
    free = []
    allowed = []
    owner = []
    for card in range(52):
        if o.cards[card][0] or o.cards[card][3]:
            continue  # mine / played
        if card in locked:
            # locked card must be in that opponent's label board
            if not (opp_bits[locked[card]] >> card) & 1:
                raise ValueError("locked card not in label board")
            continue
        # true owner from label boards (exactly one)
        owners = [j for j in range(3) if (opp_bits[j] >> card) & 1]
        if len(owners) != 1:
            raise ValueError("label boards do not partition unseen cards")
        free.append(card)
        owner.append(owners[0])
        row = []
        for j in range(3):
            ok = caps[j] > 0
            if (o.globals[10 + (j + 1) * 4 + (card // 13)]) != 0:
                ok = False
            if o.globals[26 + (j + 1)] and not (card >= 39 or card == QS):
                ok = False
            row.append(ok)
        allowed.append(row)
    if len(free) != sum(caps):
        raise ValueError(f"free {len(free)} != caps {caps}")
    counts = [0, 0, 0]
    for j in owner:
        counts[j] += 1
    if counts != caps:
        raise ValueError("owner counts != caps")
    for t, j in enumerate(owner):
        if not allowed[t][j]:
            raise ValueError("true owner forbidden by allowed mask")
    for j in range(3):
        for card in range(52):
            if (opp_bits[j] >> card) & 1 and (fields["hand_bits"] >> card) & 1:
                raise ValueError("label overlaps my hand")
    return {"obs": o, "free": free, "caps": tuple(caps), "allowed": allowed, "owner": owner,
            "opp_bits": opp_bits}


# ------------------------------------------------------------------- model
class BeliefNet(nn.Module):
    def __init__(self, bag_rows=obs_mod.PLAY_BAG_ROWS, d=64):
        super().__init__()
        self.qat = False  # fake-quant in forward during QAT epoch
        self.emb = nn.Embedding(bag_rows, d)
        self.emb_bias = nn.Parameter(torch.zeros(d))
        self.l1 = nn.Linear(d, 192)
        self.l2 = nn.Linear(192, 128)
        self.head = nn.Linear(128, 156)
        nn.init.normal_(self.emb.weight, std=0.02)
        for lin in (self.l1, self.l2, self.head):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def sparse_bag_flat(self, flat, offsets, device):
        """Vectorized EmbeddingBag sum over CSR (flat int64 + offsets int64)."""
        _dev = device if device is not None else self.emb.weight.device
        flat = flat.to(_dev) if isinstance(flat, torch.Tensor) else torch.tensor(flat, dtype=torch.long, device=_dev)
        offsets = offsets.to(_dev) if isinstance(offsets, torch.Tensor) else torch.tensor(offsets, dtype=torch.long, device=_dev)
        B = int(offsets.shape[0] - 1) if offsets.numel() else 0
        if flat.numel() == 0:
            return self.emb_bias.unsqueeze(0).expand(B, -1).contiguous()
        w = fake_quant_cols(self.emb.weight) if getattr(self, "qat", False) else self.emb.weight
        # F.embedding_bag with mode='sum' is exactly sum of rows per segment,
        # mathematically identical to the old index_add loop (bias added once).
        # Our CSR offsets are [B+1] (final sentinel); EmbeddingBag wants the
        # B segment starts only, i.e. offsets[:-1].
        return F.embedding_bag(flat, w, offsets[:-1], mode="sum") + self.emb_bias

    def sparse_bag(self, indices_list, device):
        """Sum embedding rows per example. indices_list: list of int lists."""
        offsets = [0]
        for idxs in indices_list:
            offsets.append(offsets[-1] + len(idxs))
        flat = [i for idxs in indices_list for i in idxs]
        return self.sparse_bag_flat(torch.tensor(flat, dtype=torch.long),
                                    torch.tensor(offsets, dtype=torch.long), device)

    def forward_bag(self, flat, offsets, device=None):
        """Fast path: CSR flat indices + offsets -> logits [B,156]."""
        bag = _crelu(self.sparse_bag_flat(flat, offsets, device))
        if getattr(self, "qat", False):
            h1 = _crelu(F.linear(bag, fake_quant_rows(self.l1.weight), self.l1.bias))
            h2 = _crelu(F.linear(h1, fake_quant_rows(self.l2.weight), self.l2.bias))
            return F.linear(h2, fake_quant_rows(self.head.weight), self.head.bias)
        h1 = _crelu(self.l1(bag))
        h2 = _crelu(self.l2(h1))
        return self.head(h2)

    def forward(self, indices_list, device=None, *args):
        # Backwards-compatible: forward(list_of_lists, device) or
        # forward(flat_tensor, offsets_tensor, device).
        if isinstance(indices_list, torch.Tensor):
            return self.forward_bag(indices_list, device, args[0] if args else None)
        bag = _crelu(self.sparse_bag(indices_list, device))
        if getattr(self, "qat", False):
            h1 = _crelu(F.linear(bag, fake_quant_rows(self.l1.weight), self.l1.bias))
            h2 = _crelu(F.linear(h1, fake_quant_rows(self.l2.weight), self.l2.bias))
            return F.linear(h2, fake_quant_rows(self.head.weight), self.head.bias)
        h1 = _crelu(self.l1(bag))
        h2 = _crelu(self.l2(h1))
        return self.head(h2)  # [B,156] -> reshape [B,52,3] by caller


def _crelu(x):
    return torch.clamp(x, 0.0, 1.0)


# ------------------------------------------------------- constrained DP/NLL
class HoistedMasks:
    """edge + per-step capacity live masks, computed once per bucket shape."""

    def __init__(self, caps, device):
        A, C, D = caps
        self.caps = caps
        i = torch.arange(A + 1, device=device)[None, :, None]
        j = torch.arange(C + 1, device=device)[None, None, :]
        self.edge = torch.stack(torch.broadcast_tensors(i > 0, j > 0, (i + j) >= 0), -1)
        self.step_live = []
        i2 = torch.arange(A + 1, device=device)[:, None]
        j2 = torch.arange(C + 1, device=device)[None, :]
        for t in range(A + C + D):
            k = (t + 1) - i2 - j2
            self.step_live.append((k >= 0) & (k <= D))


def constrained_nll(logits, allowed, owner, hoisted: HoistedMasks):
    """Astra-verified joint constrained NLL (spec §1.3), with edge/capacity
    masks hoisted out of the step loop."""
    B, N, _ = logits.shape
    A, C, D = hoisted.caps
    x = logits.float()
    if N == 0:
        return x.sum()
    f = x.new_full((B, A + 1, C + 1), -torch.inf)
    f[:, 0, 0] = 0.0
    edge = hoisted.edge
    for t in range(N):
        prev = torch.stack((
            F.pad(f, (0, 0, 1, 0))[:, :-1, :],
            F.pad(f, (1, 0, 0, 0))[:, :, :-1],
            f,
        ), -1)
        z = (prev + x[:, t, None, None, :]).masked_fill(
            ~(edge & allowed[:, t, None, None, :]), -torch.inf)
        live = torch.isfinite(z).any(-1) & hoisted.step_live[t]
        safe = torch.where(live[..., None], z, 0.0)
        f = torch.where(live, torch.logsumexp(safe, -1), -torch.inf)
    truth = x.gather(2, owner.long().unsqueeze(-1)).sum((1, 2))
    return (f[:, A, C] - truth).mean()


def exact_marginals(logits, allowed, caps):
    """Forward-backward exact owner marginals [B,N,3] (validation only)."""
    B, N, _ = logits.shape
    A, C, D = caps
    x = logits.float()
    if N == 0:
        return torch.zeros(B, 0, 3, device=x.device)
    fwd = []
    f = x.new_full((B, A + 1, C + 1), -torch.inf)
    f[:, 0, 0] = 0.0
    fwd.append(f)
    edge = HoistedMasks(caps, x.device).edge
    for t in range(N):
        prev = torch.stack((
            F.pad(f, (0, 0, 1, 0))[:, :-1, :],
            F.pad(f, (1, 0, 0, 0))[:, :, :-1],
            f,
        ), -1)
        z = (prev + x[:, t, None, None, :]).masked_fill(
            ~(edge & allowed[:, t, None, None, :]), -torch.inf)
        live = torch.isfinite(z).any(-1)
        safe = torch.where(live[..., None], z, 0.0)
        f = torch.where(live, torch.logsumexp(safe, -1), -torch.inf)
        fwd.append(f)
    logz = f[:, A, C]
    # backward
    bwd = [None] * (N + 1)
    h = x.new_full((B, A + 1, C + 1), -torch.inf)
    h[:, A, C] = 0.0
    bwd[N] = h
    for t in range(N - 1, -1, -1):
        # H[t,a,b] = LSE_j ( l[t,j] + H[t+1, a+dj0, b+dj1] )
        cand = []
        for j in range(3):
            da, db = (1 if j == 0 else 0), (1 if j == 1 else 0)
            shifted = torch.full_like(h, -torch.inf)
            if j == 0:
                shifted[:, :-1, :] = h[:, 1:, :]
            elif j == 1:
                shifted[:, :, :-1] = h[:, :, 1:]
            else:
                shifted = h
            cand.append(x[:, t, j][:, None, None] + shifted)
        stacked = torch.stack(cand, -1)
        allowed_t = allowed[:, t, None, None, :]
        stacked = stacked.masked_fill(~allowed_t, -torch.inf)
        live = torch.isfinite(stacked).any(-1)
        safe = torch.where(live[..., None], stacked, 0.0)
        h = torch.where(live, torch.logsumexp(safe, -1), -torch.inf)
        # Mask states whose k is out of range implicitly: they stay -inf via
        # the final-state anchoring + caps (states with k<0 unreachable have
        # fwd -inf and contribute 0 to marginals below).
        bwd[t] = h
    marg = torch.zeros(B, N, 3, device=x.device)
    for t in range(N):
        ft = fwd[t]
        hn = bwd[t + 1]
        for j in range(3):
            da, db = (1 if j == 0 else 0), (1 if j == 1 else 0)
            shifted = torch.full_like(hn, -torch.inf)
            if j == 0:
                shifted[:, :-1, :] = hn[:, 1:, :]
            elif j == 1:
                shifted[:, :, :-1] = hn[:, :, 1:]
            else:
                shifted = hn
            w = ft + x[:, t, j][:, None, None] + shifted - logz[:, None, None]
            w = torch.where(torch.isfinite(w), w, torch.full_like(w, -torch.inf))
            marg[:, t, j] = torch.exp(w).masked_fill(
                ~torch.isfinite(w), 0.0).sum(dim=(1, 2))
    return marg


# -------------------------------------------------------------- fake quant
class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        q = torch.clamp(torch.round(x / s), -127, 127)
        return q * s

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fake_quant_rows(W: torch.Tensor) -> torch.Tensor:
    """Per-output-row fake quantization with straight-through gradient."""
    scale = W.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return _FakeQuantSTE.apply(W, scale)


def fake_quant_cols(W: torch.Tensor) -> torch.Tensor:
    scale = W.abs().amax(dim=0, keepdim=True) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return _FakeQuantSTE.apply(W, scale)


# ------------------------------------------------------------------ training
def load_examples(paths, rules, limit=None, seed=0):
    examples = []
    for path in paths:
        _, mm = shard_records(path)
        for i in range(mm.shape[0]):
            examples.append(record_to_example(bytes(mm[i]), rules))
            if limit and len(examples) >= limit:
                return examples
    rng = np.random.default_rng(seed)
    rng.shuffle(examples)
    return examples


def batch_tensors(examples, device):
    B = len(examples)
    caps = examples[0]["caps"]
    N = len(examples[0]["free"])
    for e in examples:
        assert e["caps"] == caps and len(e["free"]) == N
    indices = [obs_mod.sparse_indices_play(e["obs"]) for e in examples]
    allowed = torch.tensor([e["allowed"] for e in examples], dtype=torch.bool, device=device)
    owner = torch.tensor([e["owner"] for e in examples], dtype=torch.long, device=device)
    return indices, allowed, owner


def evaluate(model, buckets, device, hoisted_cache):
    model.eval()
    total_nll, total_cards, total_tricks, brier_sum, brier_n = 0.0, 0, 0.0, 0.0, 0
    with torch.no_grad():
        for caps, exs in buckets.items():
            if not exs:
                continue
            hoisted = hoisted_cache.setdefault(caps, HoistedMasks(caps, device))
            for s in range(0, len(exs), 256):
                batch = exs[s:s + 256]
                indices, allowed, owner = batch_tensors(batch, device)
                logits = model(indices, device).reshape(len(batch), 52, 3)
                # gather free-card logits in free order
                free_logits = []
                for b, e in enumerate(batch):
                    free_logits.append(logits[b, e["free"]])
                fl = torch.stack(free_logits)
                loss = constrained_nll(fl, allowed, owner, hoisted)
                total_nll += float(loss.detach()) * len(batch)
                total_cards += len(batch) * fl.shape[1]
                for e in batch:
                    tricks = max(1, e["obs"].globals[30])  # my hand size = tricks left
                    total_tricks += tricks
                marg = exact_marginals(fl, allowed, caps)
                for b, e in enumerate(batch):
                    if QS in e["free"]:
                        t = e["free"].index(QS)
                        p = marg[b, t].detach().cpu().numpy()
                        y = np.zeros(3)
                        y[e["owner"][t]] = 1.0
                        brier_sum += float(((p - y) ** 2).sum())
                        brier_n += 1
    model.train()
    per_card = total_nll / max(1, total_cards)
    per_trick = total_nll / max(1, total_tricks)
    brier = brier_sum / max(1, brier_n)
    return {"joint_nll_per_card": per_card, "joint_nll_per_trick": per_trick,
            "qs_brier": brier, "qs_brier_n": brier_n}


def evaluate_fast(model, dataset, device, hoisted_cache, eval_records=None, batch=256):
    """Fast validation over MmapBeliefDataset (vectorized gather, no dicts).
    eval_records caps the number of val records scored (default set by caller)."""
    model.eval()
    total_nll, total_cards, total_tricks = 0.0, 0, 0.0
    brier_sum, brier_n = 0.0, 0
    # Stratified proportional cap across all val buckets so all trick depths are scored fairly.
    total_val = sum(len(v) for v in dataset.val_buckets.values())
    frac = 1.0 if (eval_records is None or eval_records <= 0 or total_val <= eval_records) else (eval_records / total_val)
    with torch.no_grad():
        for caps, idxs in dataset.val_buckets.items():
            if frac < 1.0:
                take = max(1, int(round(len(idxs) * frac)))
                idxs = idxs[:take]
            hoisted = hoisted_cache.setdefault(caps, HoistedMasks(caps, device))
            for s in range(0, len(idxs), batch):
                bidx = idxs[s:s + batch]
                flat, offsets, allowed, owner, free = dataset.get_batch(bidx, device)
                logits = model.forward_bag(flat, offsets, device).reshape(len(bidx), 52, 3)
                fl = torch.gather(logits, 1, free.unsqueeze(-1).expand(-1, -1, 3))
                loss = constrained_nll(fl, allowed, owner, hoisted)
                total_nll += float(loss.detach()) * len(bidx)
                total_cards += len(bidx) * fl.shape[1]
                total_tricks += float(np.maximum(1, dataset.tricks[bidx].astype(np.int64)).sum())
                if fl.shape[1]:
                    marg = exact_marginals(fl, allowed, caps)
                    qs_mask = free == QS
                    if bool(qs_mask.any()):
                        bi, ti = torch.nonzero(qs_mask, as_tuple=True)
                        p = marg[bi, ti]
                        y = torch.zeros_like(p)
                        y[torch.arange(len(bi), device=p.device), owner[bi, ti]] = 1.0
                        brier_sum += float(((p - y) ** 2).sum())
                        brier_n += int(len(bi))
    model.train()
    return {"joint_nll_per_card": total_nll / max(1, total_cards),
            "joint_nll_per_trick": total_nll / max(1, total_tricks),
            "qs_brier": brier_sum / max(1, brier_n), "qs_brier_n": brier_n}


def export_ihbn(model, rules_id, path):
    with torch.no_grad():
        emb_w = model.emb.weight.detach().cpu().numpy().astype(np.float32)
        q_emb, s_emb = ihbn_mod.quantize_weights(emb_w, per="col")
        descriptors = [{"op": ihbn_mod.OP_EMBED_BAG, "q": q_emb, "scales": s_emb,
                        "biases": model.emb_bias.detach().cpu().numpy().astype(np.float32)}]
        for lin in (model.l1, model.l2, model.head):
            W = lin.weight.detach().cpu().numpy().astype(np.float32)
            q, s = ihbn_mod.quantize_weights(W, per="row")
            descriptors.append({"op": ihbn_mod.OP_AFFINE, "q": q, "scales": s,
                                "biases": lin.bias.detach().cpu().numpy().astype(np.float32)})
    data = ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_BELIEF, rules_id, descriptors)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def synthetic_shard(path, n_records=64, rules=obs_mod.RulesId.PlayOk75Pairwise, seed=1):
    """Generate a small hard-consistent synthetic belief shard: random deals,
    a few public tricks played, labels = actual remaining hands."""
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(n_records):
        deck = rng.permutation(52)
        hands_abs = [set(deck[i * 13:(i + 1) * 13].tolist()) for i in range(4)]
        # pass left: each passes 3 lowest non-2C cards (deterministic-ish)
        passed = []
        for s in range(4):
            cand = sorted(hands_abs[s])
            cand = [c for c in cand if c != 0][:3]
            passed.append(set(cand))
        for s in range(4):
            hands_abs[s] -= passed[s]
            hands_abs[(s + 1) & 3] |= passed[s]
        # play 8 random legal-ish cards (just sequential random holdings,
        # records need not follow suit for the smoke test of the trainer's
        # DP/encoder path -- but obs decoder replay only needs turn order)
        leader = next(s for s in range(4) if 0 in hands_abs[s])
        played = []
        actors = []
        cur_leader = leader
        remaining = [set(h) for h in hands_abs]
        hearts_broken = False
        winner = leader
        for i in range(8):
            trick_no = i // 4
            pos = i % 4
            if pos == 0 and trick_no > 0:
                cur_leader = winner
            actor = (cur_leader + pos) & 3
            if not remaining[actor]:
                break
            hand = sorted(remaining[actor])
            if trick_no == 0 and pos == 0:
                card = 0  # must lead 2C
            elif pos > 0:
                lead_suit = played[-pos] // 13 if False else played[i - pos] // 13
                follow = [c for c in hand if c // 13 == lead_suit]
                if follow:
                    card = follow[0]
                elif trick_no == 0:
                    nonpen = [c for c in hand if not (c >= 39 or c == QS)]
                    card = nonpen[0] if nonpen else hand[0]
                else:
                    card = hand[0]
            else:
                if not hearts_broken:
                    nonh = [c for c in hand if c // 13 != 3]
                    card = nonh[0] if nonh else hand[0]
                else:
                    card = hand[0]
            if card // 13 == 3:
                hearts_broken = True
            remaining[actor].discard(card)
            played.append(card)
            actors.append(actor)
            if pos == 3:
                lead = played[-4]
                best = max(range(4), key=lambda k: (played[-4 + k] // 13 == lead // 13, played[-4 + k] % 13))
                winner = (cur_leader + best) & 3
        # POV = seat 0, relative == absolute here
        my_hand = remaining[0]
        hand_bits = sum(1 << c for c in my_hand)
        out_bits = sum(1 << c for c in passed[0])
        in_bits = sum(1 << c for c in passed[3])
        voids = [0] * 4
        penalty = 0
        # compute voids/penalty by replay through obs decoder expectations:
        # use the same replay helper on the played sequence
        voids_r, penalty_r, *_ = obs_mod._replay_played(played, leader)
        for s in range(4):
            voids[s] = voids_r[s]
            if penalty_r[s]:
                penalty |= 1 << s
        fields = {
            "family_id": r, "hand_index": 0, "phase": 1, "pov_seat_abs": 0,
            "pass_dir": 0, "rotation": 0, "out_known": True, "in_known": True,
            "scores_rel": [0, 10, 20, 30], "target": int(rules.target_score),
            "opening_leader_rel": leader, "voids_rel": voids,
            "penalty_packed": penalty, "hand_bits": hand_bits,
            "out_bits": out_bits, "in_bits": in_bits, "played_cards": played,
        }
        rec128 = bytearray(128)
        struct.pack_into("<Q", rec128, 0, r)
        rec128[12] = 1
        rec128[13] = 0
        rec128[14] = 0
        rec128[15] = 3
        struct.pack_into("<4h", rec128, 16, *fields["scores_rel"])
        struct.pack_into("<H", rec128, 24, fields["target"])
        rec128[26] = leader
        rec128[27] = len(played)
        for s in range(4):
            rec128[28 + s] = voids[s]
        rec128[32] = penalty
        struct.pack_into("<Q", rec128, 40, hand_bits)
        struct.pack_into("<Q", rec128, 48, out_bits)
        struct.pack_into("<Q", rec128, 56, in_bits)
        for i in range(52):
            rec128[64 + i] = played[i] if i < len(played) else 255
        labels = []
        for s in (1, 2, 3):
            labels.append(sum(1 << c for c in remaining[s]))
        recs.append(bytes(rec128) + struct.pack("<3Q", *labels))
    write_ihds(path, b"".join(recs), int(rules), generation=0, run_seed=seed)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the V5 belief net (MPS).")
    ap.add_argument("--data", nargs="*", default=[], help="IHDS dirs (recursive *.bin), files, or globs")
    ap.add_argument("--out", default="belief.ihbn")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rules", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-records", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--num-threads", type=int, default=0, help="torch threads (0 = default)")
    ap.add_argument("--max-train-records", type=int, default=0, help="cap train records (0 = all)")
    ap.add_argument("--eval-records", type=int, default=20000, help="max val records per epoch eval (0 = all)")
    ap.add_argument("--log-every", type=int, default=200, help="log every N steps (0 = epoch only)")
    ap.add_argument("--save-best", action="store_true", help="export to --out whenever val NLL improves")
    ap.add_argument("--save-every", type=int, default=0, help="export to --out every N epochs (0 = off)")
    ap.add_argument("--device", default=None, help="e.g. cpu/mps (default: mps if available)")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--smoke-out", default=None)
    args = ap.parse_args(argv)
    if args.smoke_test:
        args.synthetic = True
        args.synthetic_records = args.synthetic_records or 64
        args.epochs = 1
        if not args.max_steps:
            args.max_steps = 8
        if args.out == "belief.ihbn" and not args.smoke_out:
            args.out = os.path.join(tempfile.mkdtemp(prefix="belief-smoke-"), "belief.ihbn")
        elif args.smoke_out:
            args.out = args.smoke_out
    if args.num_threads:
        torch.set_num_threads(int(args.num_threads))
        try:
            torch.set_num_interop_threads(int(args.num_threads))
        except Exception:
            pass
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rules = obs_mod.RulesId.from_u32(args.rules)
    paths = list(args.data)
    tmpdir = None
    if args.synthetic:
        tmpdir = tempfile.mkdtemp(prefix="ihds-synth-")
        p = os.path.join(tmpdir, "synth.bin")
        synthetic_shard(p, n_records=args.synthetic_records, rules=rules, seed=args.seed)
        paths.append(p)
    if not paths:
        ap.error("no data shards (use --data or --synthetic)")
    dataset = MmapBeliefDataset(paths, rules, val_frac=args.val_frac, seed=args.seed,
                                max_train_records=args.max_train_records or None)
    sparse_mb = dataset.sparse_flat.nbytes / 1e6
    print(f"[train_belief] loaded {dataset.n} records in {dataset.load_seconds:.1f}s "
          f"({dataset.n_train} train / {dataset.n_val} val, sparse CSR {sparse_mb:.0f} MB, "
          f"{len(dataset.train_buckets)} train buckets) on {device}", flush=True)
    model = BeliefNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, sum(math.ceil(len(v) / args.batch) for v in dataset.train_buckets.values()))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    def lr_at(step):
        warm = max(1, int(0.02 * total_steps))
        if step < warm:
            return args.lr * (step + 1) / warm
        frac = (step - warm) / max(1, total_steps - warm)
        return 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + math.cos(math.pi * min(1.0, frac)))

    hoisted_cache = {}
    step = 0
    best = None
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.qat = epoch == args.epochs - 1
        model.train()
        epoch_loss, epoch_batches, epoch_recs = 0.0, 0, 0
        t_epoch = time.time()
        done = False
        # Build full (caps, bidx) batch schedule across all buckets and shuffle for true IID trick-depth gradients!
        batch_plan = []
        for caps, idxs in dataset.train_buckets.items():
            shuffled = idxs[rng.permutation(len(idxs))] if len(idxs) > 1 else idxs
            for s in range(0, len(shuffled), args.batch):
                batch_plan.append((caps, shuffled[s:s + args.batch]))
        order = rng.permutation(len(batch_plan))
        for bi in order:
            if args.max_steps and step >= args.max_steps:
                done = True
                break
            caps, bidx = batch_plan[int(bi)]
            hoisted = hoisted_cache.setdefault(caps, HoistedMasks(caps, device))
            flat, offsets, allowed, owner, free = dataset.get_batch(bidx, device)
            logits = model.forward_bag(flat, offsets, device).reshape(len(bidx), 52, 3)
            fl = torch.gather(logits, 1, free.unsqueeze(-1).expand(-1, -1, 3))
            loss = constrained_nll(fl, allowed, owner, hoisted)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            epoch_loss += float(loss.detach())
            epoch_batches += 1
            epoch_recs += len(bidx)
            step += 1
            if args.log_every and step % args.log_every == 0:
                dt = time.time() - t_epoch
                rps = epoch_recs / max(dt, 1e-9)
                eta = (total_steps - step) / max(epoch_batches / max(dt, 1e-9), 1e-9)
                print(f"[train_belief] epoch {epoch+1}/{args.epochs} step {step}/{total_steps} "
                      f"loss={epoch_loss / max(1, epoch_batches):.4f} rec/s={rps:.0f} ETA={eta:.0f}s", flush=True)
        msg = f"[train_belief] epoch {epoch + 1}/{args.epochs} loss={epoch_loss / max(1, epoch_batches):.4f} step={step}"
        if dataset.n_val:
            metrics = evaluate_fast(model, dataset, device, hoisted_cache,
                                    eval_records=args.eval_records or None)
            msg += f" val_nll/card={metrics['joint_nll_per_card']:.4f} val_nll/trick={metrics['joint_nll_per_trick']:.4f} qs_brier={metrics['qs_brier']:.4f} (n={metrics['qs_brier_n']})"
            if best is None or metrics["joint_nll_per_card"] < best:
                best = metrics["joint_nll_per_card"]
                if args.save_best:
                    export_ihbn(model, args.rules, args.out)
                    msg += f" saved_best={args.out}"
        print(msg, flush=True)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            export_ihbn(model, args.rules, args.out)
            print(f"[train_belief] checkpoint exported {args.out}", flush=True)
        if done:
            break
    size = export_ihbn(model, args.rules, args.out)
    print(f"[train_belief] exported {args.out} ({size} bytes)" + (" (smoke OK)" if args.smoke_test else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
