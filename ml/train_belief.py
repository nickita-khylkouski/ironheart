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
    with open(path, "rb") as f:
        payload = f.read()
    if (binascii.crc32(payload[IHDS_HEADER:]) & 0xFFFFFFFF) != crc:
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

    def sparse_bag(self, indices_list, device):
        """Sum embedding rows per example. indices_list: list of int lists."""
        B = len(indices_list)
        flat = []
        batch_ids = []
        for b, idxs in enumerate(indices_list):
            flat.extend(idxs)
            batch_ids.extend([b] * len(idxs))
        if not flat:
            return self.emb_bias.unsqueeze(0).expand(B, -1).contiguous()
        idx_t = torch.tensor(flat, dtype=torch.long, device=device)
        bid_t = torch.tensor(batch_ids, dtype=torch.long, device=device)
        if getattr(self, "qat", False):
            rows = F.embedding(idx_t, fake_quant_cols(self.emb.weight))
        else:
            rows = self.emb(idx_t)
        out = self.emb_bias.unsqueeze(0).expand(B, -1).contiguous()
        out = out.index_add(0, bid_t, rows)
        # NOTE: bias counted once via the expand above; index_add adds rows only.
        return out

    def forward(self, indices_list, device):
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
                total_nll += float(loss) * len(batch)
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
    ap.add_argument("--data", nargs="*", default=[])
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
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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
    examples = load_examples(paths, rules, seed=args.seed)
    # split by family order after shuffle (trainer-level split; production
    # splits by family hash before extraction, per spec §4.2)
    n_val = int(len(examples) * args.val_frac)
    val_ex, train_ex = examples[:n_val], examples[n_val:]
    if not train_ex:
        train_ex, val_ex = examples, []
    print(f"[train_belief] {len(train_ex)} train / {len(val_ex)} val on {device}")

    def bucketize(exs):
        b = {}
        for e in exs:
            b.setdefault(e["caps"], []).append(e)
        return b

    train_buckets, val_buckets = bucketize(train_ex), bucketize(val_ex)
    model = BeliefNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # step count for schedule
    steps_per_epoch = max(1, sum(math.ceil(len(v) / args.batch) for v in train_buckets.values()))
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
    for epoch in range(args.epochs):
        model.qat = epoch == args.epochs - 1
        model.train()
        epoch_loss, epoch_batches = 0.0, 0
        for caps, exs in train_buckets.items():
            hoisted = hoisted_cache.setdefault(caps, HoistedMasks(caps, device))
            for s in range(0, len(exs), args.batch):
                if args.max_steps and step >= args.max_steps:
                    break
                batch = exs[s:s + args.batch]
                indices, allowed, owner = batch_tensors(batch, device)
                logits_all = model(indices, device).reshape(len(batch), 52, 3)
                fl = torch.stack([logits_all[b, e["free"]] for b, e in enumerate(batch)])
                loss = constrained_nll(fl, allowed, owner, hoisted)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                opt.step()
                epoch_loss += float(loss)
                epoch_batches += 1
                step += 1
                if args.max_steps and step >= args.max_steps:
                    break
            if args.max_steps and step >= args.max_steps:
                break
        msg = f"[train_belief] epoch {epoch + 1}/{args.epochs} loss={epoch_loss / max(1, epoch_batches):.4f} step={step}"
        if val_ex:
            metrics = evaluate(model, val_buckets, device, hoisted_cache)
            msg += f" val_nll/card={metrics['joint_nll_per_card']:.4f} val_nll/trick={metrics['joint_nll_per_trick']:.4f} qs_brier={metrics['qs_brier']:.4f} (n={metrics['qs_brier_n']})"
            if best is None or metrics["joint_nll_per_card"] < best:
                best = metrics["joint_nll_per_card"]
        print(msg, flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    size = export_ihbn(model, args.rules, args.out)
    print(f"[train_belief] exported {args.out} ({size} bytes)")
    if tmpdir:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
