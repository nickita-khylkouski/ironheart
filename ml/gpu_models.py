"""GPU-native Deployable NNUE Models (.ihbn ABI) + PerfectDou Oracle Critic + KataGo Aux Heads.

Key GPU optimizations:
- Zero-sync Hybrid GEMM + Fixed-Width Padded Gather for EmbeddingBag:
  `dense_208 @ W[:208] + W_pad[sparse_106].sum(dim=1) + bag_bias`
  is mathematically identical to `F.embedding_bag` on `sparse_indices_play`, yet uses
  Tensor Core GEMM for the 4 binary card planes and fixed-shape `[B, 106]` gather with
  zero `torch.nonzero` and zero CPU-GPU syncs (`torch.compile` & CUDA-Graph clean!).
- Training-only KataGo auxiliary heads on `PlayNetGPU` (hidden-card ownership, Q♠ captor,
  moon outcome, per-seat points) — discarded cleanly on `.ihbn` export (zero runtime cost).
- PerfectDou `OracleCriticGPU` sees all 4 hands during H100 self-play to produce ultra-low-
  variance GAE advantages without leaking perfect info into the deployable actor.
- Full warm-start from existing `.ihbn` weights AND exact INT8 QAT `.ihbn` export!
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ihbn as ihbn_mod
import obs as obs_mod
from gpu_env import ORACLE_DIM, PASS_BAG_ROWS, PLAY_BAG_ROWS, _EnvTables

ARCH_ID_PLAY_V2 = ihbn_mod.ARCH_ID_PLAY_V2  # 0x0001_0003
ARCH_ID_PLAY_V3 = 0x0001_0004               # Dynamic-width v6 PlayNet (same 6 descriptors)

NUM_PLAY_TACTICAL_FEATURES = 24
NUM_VALUE_LOGITS = 149
NUM_TRIPLES = 286
PAIR_MATRIX_ROWS = 3 * 1326

HEART_P_NP = np.array(
    [[0.25] * 4]
    + [[0.70 if j == s else 0.10 for j in range(4)] for s in range(4)]
    + [[0.04 if j == s else 0.32 for j in range(4)] for s in range(4)],
    dtype=np.float32,
)  # [9, 4]


def crelu(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)


def fake_quant_weight(w: torch.Tensor, per_row: bool) -> torch.Tensor:
    dim = 1 if per_row else 0
    scale = w.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    what = q * scale
    return w + (what - w).detach()


def fake_quant_activation(x: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(127.0 * x), 0.0, 127.0) / 127.0
    return x + (q - x).detach()


def _dequant_desc_weight(desc: dict) -> np.ndarray:
    """Dequantize an `.ihbn` descriptor back to float32 weight matrix for warm-start."""
    q = desc["q"].astype(np.float32)
    s = desc["scales"].astype(np.float32)
    if desc["op"] == ihbn_mod.OP_EMBED_BAG:
        return q * s[None, :]
    return q * s[:, None]


def _quant_embed_desc(w_np: np.ndarray, b_np: np.ndarray) -> dict:
    q, s = ihbn_mod.quantize_weights(w_np, per="col")
    return {
        "op": ihbn_mod.OP_EMBED_BAG,
        "q": q,
        "scales": s,
        "biases": np.asarray(b_np, dtype=np.float32),
    }


def _quant_affine_desc(w_np: np.ndarray, b_np: np.ndarray) -> dict:
    q, s = ihbn_mod.quantize_weights(w_np, per="row")
    return {
        "op": ihbn_mod.OP_AFFINE,
        "q": q,
        "scales": s,
        "biases": np.asarray(b_np, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# PlayNetGPU (supports v2 exact ABI [144->128->96] & v3 wider [256->256->160])
# ---------------------------------------------------------------------------

class PlayNetGPU(nn.Module):
    def __init__(
        self,
        arch: str = "v2",
        bag_d: int | None = None,
        h1: int | None = None,
        h2: int | None = None,
        with_aux: bool = True,
    ):
        super().__init__()
        if arch == "v2":
            bag_d = 144 if bag_d is None else bag_d
            h1 = 128 if h1 is None else h1
            h2 = 96 if h2 is None else h2
        elif arch == "v3":
            bag_d = 256 if bag_d is None else bag_d
            h1 = 256 if h1 is None else h1
            h2 = 160 if h2 is None else h2
        else:
            raise ValueError(f"Unsupported PlayNetGPU arch: {arch!r}")

        self.arch = arch
        self.bag_d = bag_d
        self.h1_dim = h1
        self.h2_dim = h2
        self.with_aux = with_aux
        self.qat = False

        # Core deployable `.ihbn` layers (exact 6 descriptors)
        self.bag = nn.Embedding(PLAY_BAG_ROWS, bag_d)
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bag_bias = nn.Parameter(torch.zeros(bag_d))
        self.l1 = nn.Linear(bag_d, h1)
        self.l2 = nn.Linear(h1, h2)
        self.policy = nn.Linear(h2, 52)
        self.value = nn.Linear(h2, NUM_VALUE_LOGITS)
        self.policy_tactical = nn.Linear(h2, NUM_PLAY_TACTICAL_FEATURES)

        # Training-only KataGo auxiliary heads (discarded on .ihbn export -> zero runtime cost!)
        if with_aux:
            self.aux_ownership = nn.Linear(h2, 52 * 3)  # hidden card owner logits (rel seats 1,2,3)
            self.aux_points = nn.Linear(h2, 4)          # expected final raw hand points / 26
            self.aux_qs = nn.Linear(h2, 4)              # Q♠ final captor logits (rel seats 0..3)
            self.aux_moon = nn.Linear(h2, 5)            # 0=no moon, 1..4=rel seat shoots moon
        else:
            self.aux_ownership = None
            self.aux_points = None
            self.aux_qs = None
            self.aux_moon = None

        # Constant zero row buffer for padded fixed-width gather
        self.register_buffer("_zero_row", torch.zeros(1, bag_d), persistent=False)

    def _w(self, lin: nn.Linear) -> torch.Tensor:
        return fake_quant_weight(lin.weight, True) if self.qat else lin.weight

    def trunk_gpu(self, dense_208: torch.Tensor, sparse_106: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU trunk from `(dense_208 [B,208], sparse_106 [B,106])`."""
        w_bag = fake_quant_weight(self.bag.weight, False) if self.qat else self.bag.weight
        # 1. Binary card planes (0:hand, 1:out, 2:in, 5:legal) -> Tensor Core GEMM!
        h_bin = F.linear(dense_208.to(w_bag.dtype), w_bag[:208].t())
        # 2. Fixed-width sparse gather (52 domain/played w/ PAD=14272 + 54 globals)
        zero_row = self._zero_row.to(dtype=w_bag.dtype, device=w_bag.device)
        w_pad = torch.cat([w_bag, zero_row], dim=0)  # [14273, D]
        h_sp = F.embedding(sparse_106, w_pad).sum(dim=1)
        h = crelu(h_bin + h_sp + self.bag_bias.to(w_bag.dtype))
        if self.qat:
            h = fake_quant_activation(h)

        h = crelu(F.linear(h, self._w(self.l1), self.l1.bias))
        if self.qat:
            h = fake_quant_activation(h)
        h = crelu(F.linear(h, self._w(self.l2), self.l2.bias))
        if self.qat:
            h = fake_quant_activation(h)
        return h

    def forward_gpu(
        self,
        dense_208: torch.Tensor,
        sparse_106: torch.Tensor,
        tactical_24: torch.Tensor,
        return_aux: bool = False,
    ):
        z = self.trunk_gpu(dense_208, sparse_106)
        pol = F.linear(z, self._w(self.policy), self.policy.bias)
        g_tac = F.linear(z, self._w(self.policy_tactical), self.policy_tactical.bias)
        pol = pol + torch.einsum("bf,bcf->bc", g_tac, tactical_24.to(g_tac.dtype))
        val = F.linear(z, self._w(self.value), self.value.bias)
        if not return_aux or not self.with_aux:
            return pol, val
        aux = {
            "ownership": self.aux_ownership(z).view(-1, 52, 3),
            "points": self.aux_points(z),
            "qs": self.aux_qs(z),
            "moon": self.aux_moon(z),
        }
        return pol, val, aux

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(self.bag.weight.detach().cpu().float().numpy(), self.bag_bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l1.weight.detach().cpu().float().numpy(), self.l1.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l2.weight.detach().cpu().float().numpy(), self.l2.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.policy.weight.detach().cpu().float().numpy(), self.policy.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.value.weight.detach().cpu().float().numpy(), self.value.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.policy_tactical.weight.detach().cpu().float().numpy(), self.policy_tactical.bias.detach().cpu().float().numpy()),
        ]
        arch_id = ARCH_ID_PLAY_V2 if (self.arch == "v2" and self.bag_d == 144 and self.h1_dim == 128 and self.h2_dim == 96) else ARCH_ID_PLAY_V3
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_PLAY, rules_id, descs, arch_id=arch_id)

    def load_from_ihbn(self, path: str | Path) -> None:
        """Warm-start weights from an existing `.ihbn` play model."""
        parsed = ihbn_mod.read_ihbn(Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
            raise ValueError("not a play .ihbn model")
        ds = parsed["descriptors"]
        with torch.no_grad():
            bw = torch.from_numpy(_dequant_desc_weight(ds[0]))
            bb = torch.from_numpy(ds[0]["biases"].copy())
            if bw.shape != self.bag.weight.shape:
                raise ValueError(f"bag shape mismatch: file {tuple(bw.shape)} vs net {tuple(self.bag.weight.shape)}")
            self.bag.weight.copy_(bw)
            self.bag_bias.copy_(bb)
            for mod, d in ((self.l1, ds[1]), (self.l2, ds[2]), (self.policy, ds[3]), (self.value, ds[4])):
                mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
            if len(ds) >= 6:
                self.policy_tactical.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[5])))
                self.policy_tactical.bias.copy_(torch.from_numpy(ds[5]["biases"].copy()))


# ---------------------------------------------------------------------------
# PerfectDou Oracle Critic (Training-Only Perfect-Information Value Network)
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(F.silu(h))


class OracleCriticGPU(nn.Module):
    """Asymmetric Perfect-Information Critic (PerfectDou PID / Suphx Oracle Guiding).

    Takes `[B, ORACLE_DIM]` (all 4 hands + exact public state + match scores) and predicts
    `[B, 4]` expected end-of-hand PlayOK75 utility `u01` for all 4 relative seats (seat 0 = actor).
    Used strictly during training for ultra-low-variance GAE advantage estimation.
    """

    def __init__(self, in_dim: int = ORACLE_DIM, hidden: int = 384, n_blocks: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([_ResBlock(hidden) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 4)

    def forward(self, oracle_x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(oracle_x))
        for blk in self.blocks:
            h = blk(h)
        # Utility u01 lies in [0, 1]
        return torch.sigmoid(self.head(self.norm_out(h)))


# ---------------------------------------------------------------------------
# PassNetGPU (exact PassNet .ihbn ABI, zero-sync GPU forward)
# ---------------------------------------------------------------------------

class PassNetGPU(nn.Module):
    def __init__(self, bag_d: int = 64, ctx_d: int = 128):
        super().__init__()
        self.bag_d = bag_d
        self.ctx_d = ctx_d
        self.qat = False
        self.bag = nn.Embedding(PASS_BAG_ROWS, bag_d)
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bag_bias = nn.Parameter(torch.zeros(bag_d))
        self.context = nn.Linear(bag_d, ctx_d)
        self.single = nn.Linear(ctx_d, 52)
        self.interaction = nn.Linear(ctx_d, 16)
        self.pair = nn.Linear(ctx_d, PAIR_MATRIX_ROWS)

    def _w(self, lin: nn.Linear) -> torch.Tensor:
        return fake_quant_weight(lin.weight, True) if self.qat else lin.weight

    def trunk_gpu(self, hand_52: torch.Tensor, global_sparse_54: torch.Tensor) -> torch.Tensor:
        w_bag = fake_quant_weight(self.bag.weight, False) if self.qat else self.bag.weight
        h_hand = F.linear(hand_52.to(w_bag.dtype), w_bag[:52].t())
        h_glob = F.embedding(global_sparse_54, w_bag).sum(dim=1)
        h = crelu(h_hand + h_glob + self.bag_bias.to(w_bag.dtype))
        if self.qat:
            h = fake_quant_activation(h)
        z = crelu(F.linear(h, self._w(self.context), self.context.bias))
        if self.qat:
            z = fake_quant_activation(z)
        return z

    def forward_gpu(
        self,
        hand_52: torch.Tensor,
        global_sparse_54: torch.Tensor,
        hand_cards_13: torch.Tensor,
        pass_dir: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact [B, 286] pass triple scores on GPU (zero CPU syncs)."""
        B = hand_52.shape[0]
        dev = hand_52.device
        tb = _EnvTables.get(dev)

        z = self.trunk_gpu(hand_52, global_sparse_54)  # [B, 128]
        a = F.linear(z, self._w(self.single), self.single.bias)             # [B, 52]
        g = F.linear(z, self._w(self.interaction), self.interaction.bias)   # [B, 16]

        # Clamp pass_dir to [0, 2] for pair table lookup (Hold hands ignored downstream)
        dir_safe = pass_dir.clamp(0, 2)
        ci = hand_cards_13[:, tb.pair_i]  # [B, 78]
        cj = hand_cards_13[:, tb.pair_j]  # [B, 78]
        pid = cj * (cj - 1) // 2 + ci
        pair_rows = dir_safe.unsqueeze(1) * 1326 + pid  # [B, 78]

        w_pair = self._w(self.pair)  # [3978, 128]
        pair_scores = torch.einsum("bd,bpd->bp", z, w_pair[pair_rows]) + self.pair.bias[pair_rows]

        # Assemble [B, 13, 13] symmetric pair score matrix
        pair_mat = torch.zeros((B, 13, 13), device=dev, dtype=a.dtype)
        pair_mat[:, tb.pair_i, tb.pair_j] = pair_scores
        pair_mat[:, tb.pair_j, tb.pair_i] = pair_scores

        ti, tj, tk = tb.triples[:, 0], tb.triples[:, 1], tb.triples[:, 2]
        s = (
            a.gather(1, hand_cards_13[:, ti])
            + a.gather(1, hand_cards_13[:, tj])
            + a.gather(1, hand_cards_13[:, tk])
            + pair_mat[:, ti, tj]
            + pair_mat[:, ti, tk]
            + pair_mat[:, tj, tk]
        )

        # 16 interaction features (§3)
        feats = _pass_interaction_features_gpu(hand_cards_13, tb)
        return s + torch.einsum("bg,btg->bt", g, feats.to(g.dtype))

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(self.bag.weight.detach().cpu().float().numpy(), self.bag_bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.context.weight.detach().cpu().float().numpy(), self.context.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.single.weight.detach().cpu().float().numpy(), self.single.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.interaction.weight.detach().cpu().float().numpy(), self.interaction.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.pair.weight.detach().cpu().float().numpy(), self.pair.bias.detach().cpu().float().numpy()),
        ]
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_PASS, rules_id, descs)

    def load_from_ihbn(self, path: str | Path) -> None:
        parsed = ihbn_mod.read_ihbn(Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PASS:
            raise ValueError("not a pass .ihbn model")
        ds = parsed["descriptors"]
        with torch.no_grad():
            self.bag.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[0])))
            self.bag_bias.copy_(torch.from_numpy(ds[0]["biases"].copy()))
            for mod, d in ((self.context, ds[1]), (self.single, ds[2]), (self.interaction, ds[3]), (self.pair, ds[4])):
                mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))


def _pass_interaction_features_gpu(hand_cards_13: torch.Tensor, tb: _EnvTables) -> torch.Tensor:
    """Exact 16 binary interaction features [B, 286, 16] mirroring `train_nnue.py` & `nnue.rs`."""
    B = hand_cards_13.shape[0]
    dev = hand_cards_13.device
    suit = hand_cards_13 // 13  # [B, 13]
    count_h = torch.zeros((B, 4), device=dev, dtype=torch.int32)
    count_h.scatter_add_(1, suit, torch.ones_like(suit, dtype=torch.int32))

    t_cards = hand_cards_13[:, tb.triples]  # [B, 286, 3]
    t_suit = t_cards // 13
    count_t = torch.zeros((B, 286, 4), device=dev, dtype=torch.int32)
    count_t.scatter_add_(2, t_suit, torch.ones_like(t_suit, dtype=torch.int32))
    count_k = count_h[:, None, :] - count_t

    f = torch.zeros((B, 286, 16), device=dev, dtype=torch.float32)
    f[:, :, 0:4] = ((count_h[:, None, :] > 0) & (count_k == 0)).float()
    f[:, :, 4:8] = ((count_h[:, None, :] >= 2) & (count_k == 1)).float()
    qs_t = (t_cards == 36).any(dim=2)
    qs_k = (hand_cards_13 == 36).any(dim=1)[:, None] & (~qs_t)
    sp_below = ((t_cards >= 26) & (t_cards < 36)).sum(dim=2)
    sp_below_h = ((hand_cards_13 >= 26) & (hand_cards_13 < 36)).sum(dim=1)[:, None]
    sp_below_k = sp_below_h - sp_below
    f[:, :, 8] = (qs_k & (sp_below_k == 0)).float()
    f[:, :, 9] = (qs_k & (sp_below_k == 1)).float()
    f[:, :, 10] = (qs_t & (((t_cards == 37) | (t_cards == 38)).any(dim=2))).float()
    f[:, :, 11] = (qs_t & (sp_below > 0)).float()
    f[:, :, 12] = ((t_cards == 37).any(dim=2) & (t_cards == 38).any(dim=2)).float()
    f[:, :, 13] = ((t_suit == 3).sum(dim=2) >= 2).float()
    big_h = ((t_cards == 49) | (t_cards == 50) | (t_cards == 51)).sum(dim=2)
    f[:, :, 14] = (big_h >= 2).float()
    f[:, :, 15] = (t_suit == t_suit[:, :, 0:1]).all(dim=2).float()
    return f


# ---------------------------------------------------------------------------
# BeliefNetGPU (exact BeliefNet .ihbn ABI, zero-sync GPU forward)
# ---------------------------------------------------------------------------

class BeliefNetGPU(nn.Module):
    def __init__(self, bag_d: int = 64, h1: int = 192, h2: int = 128):
        super().__init__()
        self.bag_d = bag_d
        self.qat = False
        self.emb = nn.Embedding(PLAY_BAG_ROWS, bag_d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.emb_bias = nn.Parameter(torch.zeros(bag_d))
        self.l1 = nn.Linear(bag_d, h1)
        self.l2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, 156)  # 52 cards * 3 opponents
        self.register_buffer("_zero_row", torch.zeros(1, bag_d), persistent=False)

    def _w(self, lin: nn.Linear) -> torch.Tensor:
        return fake_quant_weight(lin.weight, True) if self.qat else lin.weight

    def forward_gpu(self, dense_208: torch.Tensor, sparse_106: torch.Tensor) -> torch.Tensor:
        w_emb = fake_quant_weight(self.emb.weight, False) if self.qat else self.emb.weight
        h_bin = F.linear(dense_208.to(w_emb.dtype), w_emb[:208].t())
        zero_row = self._zero_row.to(dtype=w_emb.dtype, device=w_emb.device)
        w_pad = torch.cat([w_emb, zero_row], dim=0)
        h_sp = F.embedding(sparse_106, w_pad).sum(dim=1)
        bag = crelu(h_bin + h_sp + self.emb_bias.to(w_emb.dtype))
        if self.qat:
            bag = fake_quant_activation(bag)
        h1 = crelu(F.linear(bag, self._w(self.l1), self.l1.bias))
        if self.qat:
            h1 = fake_quant_activation(h1)
        h2 = crelu(F.linear(h1, self._w(self.l2), self.l2.bias))
        if self.qat:
            h2 = fake_quant_activation(h2)
        return F.linear(h2, self._w(self.head), self.head.bias)  # [B, 156]

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(self.emb.weight.detach().cpu().float().numpy(), self.emb_bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l1.weight.detach().cpu().float().numpy(), self.l1.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l2.weight.detach().cpu().float().numpy(), self.l2.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.head.weight.detach().cpu().float().numpy(), self.head.bias.detach().cpu().float().numpy()),
        ]
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_BELIEF, rules_id, descs)

    def load_from_ihbn(self, path: str | Path) -> None:
        parsed = ihbn_mod.read_ihbn(Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_BELIEF:
            raise ValueError("not a belief .ihbn model")
        ds = parsed["descriptors"]
        with torch.no_grad():
            self.emb.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[0])))
            self.emb_bias.copy_(torch.from_numpy(ds[0]["biases"].copy()))
            for mod, d in ((self.l1, ds[1]), (self.l2, ds[2]), (self.head, ds[3])):
                mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))


# ---------------------------------------------------------------------------
# Exact GPU Factored 149-dim Outcome Value NLL Loss (§2.2, Zero CPU Syncs!)
# ---------------------------------------------------------------------------

class ValueLossGPU(nn.Module):
    """GPU-native exact 149-dim factored outcome distribution NLL (§2.2)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("heart_p", torch.from_numpy(HEART_P_NP))                 # [9, 4]
        self.register_buffer("heart_logp", torch.from_numpy(np.log(HEART_P_NP)))      # [9, 4]
        lf = np.zeros(14, dtype=np.float32)
        for n in range(1, 14):
            lf[n] = lf[n - 1] + math.log(n)
        self.register_buffer("logfact", torch.from_numpy(lf))                         # [14]
        self.register_buffer("eye4", torch.eye(4, dtype=torch.bool))                  # [4, 4]
        self.register_buffer("arange4", torch.arange(4, dtype=torch.long))

    def forward(
        self,
        value_logits: torch.Tensor,
        h: torch.Tensor,
        table_hearts: torch.Tensor,
        candidate_w: torch.Tensor,
        queen_completed: torch.Tensor,
        queen_bundled: torch.Tensor,
        target_hearts: torch.Tensor,
        target_queen: torch.Tensor,
    ) -> torch.Tensor:
        """Exact per-example outcome NLL `[B]` float32 (mirrors `train_nnue.py::value_nll`)."""
        vl = value_logits.float()
        B = vl.shape[0]
        class_logits = vl[:, :5]
        comp = vl[:, 5:].reshape(B, 4, 4, 9)

        # b[b, w, s]: hearts after bundling table_hearts to candidate w
        b = h[:, None, :].expand(B, 4, 4).clone()
        b[:, self.arange4, self.arange4] += table_hearts[:, None]
        R = (13.0 - b.sum(dim=2)).clamp_min(0.0)  # [B, 4]

        # Allowed (w, q)
        done = queen_completed >= 0
        q_done_safe = queen_completed.clamp(0, 3)
        q_done_mask = F.one_hot(q_done_safe, num_classes=4).bool()[:, None, :].expand(B, 4, 4)
        q_allowed = torch.where(done[:, None, None], q_done_mask, torch.ones((B, 4, 4), device=vl.device, dtype=torch.bool))
        q_allowed = torch.where(queen_bundled[:, None, None], self.eye4[None].expand(B, 4, 4), q_allowed)
        allowed_wq = candidate_w[:, :, None] & q_allowed  # [B, 4, 4]

        # Moon-exclusion normalizer M[b, w, q, k]
        conc = (b.sum(dim=2, keepdim=True) - b) == 0  # [B, 4, 4]
        moon_prob = self.heart_p.t()[None, None, :, :] ** R[:, :, None, None]  # [B, 4, 4, 9]
        M = torch.where(conc[:, :, :, None], 1.0 - moon_prob, torch.ones_like(moon_prob))
        comp_allowed = allowed_wq[:, :, :, None] & (M > 1e-12)
        comp_allowed_flat = comp_allowed.reshape(B, 144)
        any_comp = comp_allowed_flat.any(dim=1)

        moon_elig = (allowed_wq & conc).any(dim=1)  # [B, 4]
        class_allowed = torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)  # [B, 5]
        class_allowed_safe = torch.where(
            class_allowed.any(dim=1, keepdim=True),
            class_allowed,
            torch.ones_like(class_allowed),
        )
        cls_masked = class_logits.masked_fill(~class_allowed_safe, -1e9)
        log_p_cls = cls_masked - torch.logsumexp(cls_masked, dim=1, keepdim=True)

        # Target classification: moon iff target_hearts[q] == 13
        th = target_hearts.float()
        tq = target_queen.long().clamp(0, 3)
        tq_hearts = th.gather(1, tq.unsqueeze(1)).squeeze(1)
        is_moon = tq_hearts >= 12.5
        moon_nll = -log_p_cls.gather(1, (tq + 1).unsqueeze(1)).squeeze(1)

        # Normal branch: sum over allowed (w, k) consistent with residual d = target_hearts - b_w >= 0
        comp_flat = comp.reshape(B, 144).masked_fill(~comp_allowed_flat, -1e9)
        log_mix = (comp_flat - torch.logsumexp(comp_flat, dim=1, keepdim=True)).reshape(B, 4, 4, 9)

        # Select q = tq: log_mix_q [B, 4, 9], allowed_q [B, 4, 9], M_q [B, 4, 9]
        q_idx = tq.view(B, 1, 1, 1).expand(B, 4, 1, 9)
        log_mix_q = log_mix.gather(2, q_idx).squeeze(2)        # [B, 4, 9]
        allowed_q = comp_allowed.gather(2, q_idx).squeeze(2)   # [B, 4, 9]
        M_q = M.gather(2, q_idx).squeeze(2).clamp_min(1e-12)   # [B, 4, 9]

        d = th[:, None, :] - b  # [B, 4, 4]
        d_valid = (d >= -0.5).all(dim=2)  # [B, 4]
        d_int = d.round().clamp(0, 13).long()
        R_int = R.round().clamp(0, 13).long()

        # Multinomial log PMF: log(R!) - sum_s log(d_s!) + sum_s d_s * log(p_k[s])
        log_coeff = self.logfact[R_int] - self.logfact[d_int].sum(dim=2)  # [B, 4]
        # d_int [B, 4, 4] x heart_logp [9, 4] -> [B, 4, 9]
        log_pk = torch.einsum("bws,ks->bwk", d_int.float(), self.heart_logp)
        log_pmf = log_coeff[:, :, None] + log_pk - torch.log(M_q)  # [B, 4, 9]

        valid_wk = allowed_q & d_valid[:, :, None]
        term = (log_mix_q + log_pmf).masked_fill(~valid_wk, -1e9)
        log_normal = torch.logsumexp(term.reshape(B, 36), dim=1)
        normal_nll = -(log_p_cls[:, 0] + log_normal)

        return torch.where(is_moon, moon_nll, normal_nll)
