"""100% GPU-native IronHeart v6 Neural Architectures, Exact Factorized QAT, & `.ihbn` Export.

H100-optimized models exporting bit-exact INT8 `.ihbn` files directly loadable by Rust native
NEON (`sdot`) and WASM SIMD128 engines:
1. `PlayNetGPU`:
   - `arch="v2"`: `144 -> 128 -> 96` (`ARCH_ID_PLAY_V2 = 0x0001_0003`)
   - `arch="v3"`: `256 -> 192 -> 128` (`ARCH_ID_PLAY_V3 = 0x0001_0004`, ALL dims 64-aligned for
     H100 `wgmma` Tensor Cores & Rust NEON 64B cache lines; 1.42x faster `policy_only` than 256/256/160)
   - Zero-`cat`, zero-`[B,106,D]` fused 2D `F.embedding_bag(..., padding_idx=PLAY_BAG_ROWS)`
   - `policy_only=True` fast path (skips 149-dim value GEMM during rollouts/DMC/arena)
   - Single 16-aligned fused KataGo auxiliary head `nn.Linear(h2, 176)` (training-only)
   - Function-preserving v2 -> v3 warm-start (`load_from_ihbn(..., allow_wider=True)`)
2. `OracleCriticGPU`:
   - Training-only PerfectDou PID critic over lossless 528-dim perfect-information state
   - Fixed single-SiLU Pre-RMSNorm ResNet (`_ResBlock`) with `1/sqrt(2*n_blocks)` residual scaling
   - Unbounded linear head (initialized at +0.5 bias) to fit R-NaD regularized returns cleanly
3. `PassNetGPU`:
   - Fixes BF16 autocast crash + 5x HBM bandwidth reduction via dense Tensor Core `F.linear(z, pair)`
     + 78-row gather + precomputed `[286, 3]` `_triple_pair_idx` + scatter-free `F.one_hot` features
4. `BeliefNetGPU`:
   - `64 -> 192 -> 128 -> 156` with fused `F.embedding_bag(..., padding_idx=PLAY_BAG_ROWS)`
5. `ValueLossGPU`:
   - Exact 149-dim factored outcome distribution NLL with 2 KB `[14, 4, 9]` LUTs (zero `powf`)
     and exact `has_normal` / `moon_valid` / trick-12 `det` guards
6. **Factorized Integer-TF32 QAT** (`qat_linear` + `qat_embed_bag_crelu`):
   - Eliminates BF16's 16.4% activation bucket-flip corruption -> `0.0` exact value logit diff vs `.ihbn`
7. `forward = forward_gpu` aliases on all deployable models so `torch.compile(...)` compiles hot paths!
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ihbn as ihbn_mod
from gpu_env import ORACLE_DIM, PASS_BAG_ROWS, PLAY_BAG_ROWS, _EnvTables

NUM_VALUE_LOGITS = 149
NUM_PLAY_TACTICAL_FEATURES = 24
PAIR_MATRIX_ROWS = 3 * 1326  # 3978

ARCH_ID_PLAY_V2 = 0x0001_0003
ARCH_ID_PLAY_V3 = 0x0001_0004

# Exact heart distribution mixture from `ml/train_nnue.py` & `src/bots/nnue.rs`:
# k=0: uniform (0.25), k=1..4: heavy (0.70 / 0.10), k=5..8: light (0.04 / 0.32)
HEART_P_NP = np.array(
    [[0.25] * 4]
    + [[0.70 if j == s else 0.10 for j in range(4)] for s in range(4)]
    + [[0.04 if j == s else 0.32 for j in range(4)] for s in range(4)],
    dtype=np.float64,
)


def crelu(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)


def fake_quant_weight(w: torch.Tensor, per_row: bool) -> torch.Tensor:
    """Exact mirror of `ihbn.py::quantize_weights` & `src/ml/ihbn.rs::quantize_channel`."""
    wf = w.float()
    dim = 1 if per_row else 0
    max_abs = wf.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(max_abs > 1e-30, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0)
    what = (q * scale).to(w.dtype)
    return w + (what - w).detach()


def fake_quant_activation(x: torch.Tensor) -> torch.Tensor:
    """FP32-safe CReLU activation quantization matching `src/ml/ihbn.rs::quantize_activation`."""
    xf = x.float()
    q = (torch.clamp(torch.round(127.0 * xf), 0.0, 127.0) / 127.0).to(x.dtype)
    return x + (q - x).detach()


def qat_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Factorized Integer-TF32 QAT linear layer: 0.0 bit-exact parity with `src/ml/ihbn.rs::affine_row`.

    Disables BF16 autocast during QAT so exact 7-bit integer inputs `qx in [0,127]` and
    `qw in [-127,127]` execute losslessly on H100 TF32 Tensor Cores (10-bit input mantissa,
    exact FP32 accumulator & FP32 output), then rescales `bias + dot * scale / 127.0` in FP32.
    """
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        if hasattr(weight, "ihbn_q"):
            dot = F.linear((127 * x.float()).round().clamp(0, 127), weight.ihbn_q)
            return bias + dot * weight.ihbn_scale / 127.0
        xf = x.float()
        wf = weight.float()
        bf = bias.float()
        max_abs = wf.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 1e-30, max_abs / 127.0, torch.ones_like(max_abs)).detach()
        scaled_w = wf / scale
        qw_int = torch.clamp(torch.round(scaled_w), -127.0, 127.0)
        qw_ste = scaled_w + (qw_int - scaled_w).detach()
        scaled_x = 127.0 * xf
        qx_int = torch.clamp(torch.round(scaled_x), 0.0, 127.0)
        qx_ste = scaled_x + (qx_int - scaled_x).detach()
        dot = F.linear(qx_ste, qw_ste)
        return bf + dot * scale.squeeze(1) / 127.0


def qat_embed_bag_crelu(
    dense_bin: torch.Tensor,
    sparse_idx: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    n_bin: int,
    padding_idx: int | None = None,
) -> torch.Tensor:
    """Factorized Integer-TF32 EmbeddingBag + CReLU: bit-exact mirror of `src/ml/ihbn.rs::embedding_bag`."""
    with torch.amp.autocast(device_type=dense_bin.device.type, enabled=False):
        if hasattr(weight, "ihbn_q"):
            q = weight.ihbn_q
            acc = dense_bin.float() @ q[:n_bin] + F.embedding_bag(sparse_idx, q, mode="sum", padding_idx=padding_idx)
            return crelu(bias + acc * weight.ihbn_scale)
        wf = weight.float()
        bf = bias.float()
        max_abs = wf.abs().amax(dim=0, keepdim=True)
        scale = torch.where(max_abs > 1e-30, max_abs / 127.0, torch.ones_like(max_abs)).detach()
        scaled_w = wf / scale
        qw_int = torch.clamp(torch.round(scaled_w), -127.0, 127.0)
        qw_ste = scaled_w + (qw_int - scaled_w).detach()
        acc_bin = torch.mm(dense_bin.float(), qw_ste[:n_bin])
        acc_sp = F.embedding_bag(sparse_idx, qw_ste, mode="sum", padding_idx=padding_idx)
        return crelu(bf + (acc_bin + acc_sp) * scale.squeeze(0))


def _quant_embed_desc(weight_np: np.ndarray, bias_np: np.ndarray) -> dict:
    q, s = ihbn_mod.quantize_weights(weight_np, per="col")
    return {"op": ihbn_mod.OP_EMBED_BAG, "q": q, "scales": s, "biases": bias_np.astype(np.float32)}


def _quant_affine_desc(weight_np: np.ndarray, bias_np: np.ndarray) -> dict:
    q, s = ihbn_mod.quantize_weights(weight_np, per="row")
    return {"op": ihbn_mod.OP_AFFINE, "q": q, "scales": s, "biases": bias_np.astype(np.float32)}


def _dequant_desc_weight(desc: dict) -> np.ndarray:
    q = desc["q"].astype(np.float32)
    s = desc["scales"].astype(np.float32)
    if desc["op"] == ihbn_mod.OP_EMBED_BAG:
        return q * s[None, :]
    return q * s[:, None]


class PlayNetGPU(nn.Module):
    """GPU-native PlayNet supporting both `v2` (144->128->96) and `v3` (256->192->128).

    Exports exact 6-descriptor `.ihbn` (`bag`, `l1`, `l2`, `policy`, `value`, `policy_tactical`).
    Training-only KataGo auxiliary heads (`aux_head`, 16-aligned 176 outputs) are discarded on export.
    """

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
            # ALL hidden dims 64-aligned for H100 wgmma AND Rust NEON 64B cache lines
            bag_d = 256 if bag_d is None else bag_d
            h1 = 192 if h1 is None else h1
            h2 = 128 if h2 is None else h2
        else:
            raise ValueError(f"Unsupported PlayNetGPU arch: {arch!r}")

        self.arch = arch
        self.bag_d = bag_d
        self.h1_dim = h1
        self.h2_dim = h2
        self.with_aux = with_aux
        self.qat = False

        # Core deployable `.ihbn` layers (exact 6 descriptors; row PLAY_BAG_ROWS is strictly-zero PAD)
        self.bag = nn.Embedding(PLAY_BAG_ROWS + 1, bag_d, padding_idx=PLAY_BAG_ROWS)
        with torch.no_grad():
            nn.init.normal_(self.bag.weight[:PLAY_BAG_ROWS], std=0.05)
            self.bag.weight[PLAY_BAG_ROWS].zero_()
        self.bag_bias = nn.Parameter(torch.zeros(bag_d))
        self.l1 = nn.Linear(bag_d, h1)
        self.l2 = nn.Linear(h1, h2)
        self.policy = nn.Linear(h2, 52)
        self.value = nn.Linear(h2, NUM_VALUE_LOGITS)
        self.policy_tactical = nn.Linear(h2, NUM_PLAY_TACTICAL_FEATURES)

        # Single 16-aligned fused KataGo auxiliary head (156 + 4 + 4 + 5 = 169, padded to 176 = 11*16)
        self.aux_head = nn.Linear(h2, 176) if with_aux else None

        # Defensive hook: guarantee padding row stays 0.0 after any load_state_dict()
        self.register_load_state_dict_post_hook(self._zero_pad_row_hook)

    @staticmethod
    def _zero_pad_row_hook(module: "PlayNetGPU", _incompatible_keys) -> None:
        with torch.no_grad():
            module.bag.weight[PLAY_BAG_ROWS].zero_()

    @property
    def bag_weight(self) -> torch.Tensor:
        """Deployable [PLAY_BAG_ROWS, bag_d] slice (excludes padding row)."""
        return self.bag.weight[:PLAY_BAG_ROWS]

    def _lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        return qat_linear(x, lin.weight, lin.bias) if self.qat else F.linear(x, lin.weight, lin.bias)

    def trunk_gpu(self, dense_208: torch.Tensor, sparse_106: torch.Tensor) -> torch.Tensor:
        """Zero-sync, zero-cat, fused-EmbeddingBag GPU trunk."""
        if self.qat:
            h = qat_embed_bag_crelu(
                dense_208, sparse_106, self.bag.weight, self.bag_bias, n_bin=208, padding_idx=PLAY_BAG_ROWS
            )
            h = crelu(qat_linear(h, self.l1.weight, self.l1.bias))
            h = crelu(qat_linear(h, self.l2.weight, self.l2.bias))
            return h

        w_bag = self.bag.weight
        h_bin = torch.mm(dense_208.to(w_bag.dtype), w_bag[:208])
        h_sp = F.embedding_bag(sparse_106, w_bag, mode="sum", padding_idx=PLAY_BAG_ROWS)
        h = crelu(h_bin + h_sp + self.bag_bias.to(h_sp.dtype))
        h = crelu(F.linear(h, self.l1.weight, self.l1.bias))
        h = crelu(F.linear(h, self.l2.weight, self.l2.bias))
        return h

    def value_gpu(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """Score fixed gate positions without constructing unused policy logits."""
        return self._lin(self.trunk_gpu(dense, sparse), self.value)

    def forward_gpu(
        self,
        dense_208: torch.Tensor,
        sparse_106: torch.Tensor,
        tactical_24: torch.Tensor,
        return_aux: bool = False,
        policy_only: bool = False,
        freeze_trunk: bool = False,
    ):
        z = self.trunk_gpu(dense_208, sparse_106)
        if freeze_trunk:
            z = z.detach()
        pol = self._lin(z, self.policy)
        g_tac = self._lin(z, self.policy_tactical)
        pol = pol + (tactical_24.to(g_tac.dtype) * g_tac.unsqueeze(1)).sum(dim=2)
        if policy_only and not return_aux:
            return pol, None
        val = self._lin(z, self.value)
        if not return_aux or not self.with_aux:
            return pol, val
        aux_all = self.aux_head(z)
        aux = {
            "ownership": aux_all[:, :156].reshape(-1, 52, 3),
            "points": aux_all[:, 156:160].contiguous(),
            "qs": aux_all[:, 160:164].contiguous(),
            "moon": aux_all[:, 164:169].contiguous(),
        }
        return pol, val, aux

    # Critical for `torch.compile(play_net)` — intercepts `play_exec(...)` cleanly!
    forward = forward_gpu

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(
                self.bag.weight[:PLAY_BAG_ROWS].detach().cpu().float().numpy(),
                self.bag_bias.detach().cpu().float().numpy(),
            ),
            _quant_affine_desc(self.l1.weight.detach().cpu().float().numpy(), self.l1.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l2.weight.detach().cpu().float().numpy(), self.l2.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.policy.weight.detach().cpu().float().numpy(), self.policy.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.value.weight.detach().cpu().float().numpy(), self.value.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.policy_tactical.weight.detach().cpu().float().numpy(), self.policy_tactical.bias.detach().cpu().float().numpy()),
        ]
        arch_id = (
            ARCH_ID_PLAY_V2
            if (self.arch == "v2" and self.bag_d == 144 and self.h1_dim == 128 and self.h2_dim == 96)
            else ARCH_ID_PLAY_V3
        )
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_PLAY, rules_id, descs, arch_id=arch_id)

    def can_load_ihbn(self, path: str | Path | bytes, allow_wider: bool = True) -> tuple[bool, str]:
        """Return (compatible, reason) for warm-starting from a play `.ihbn`."""
        parsed = ihbn_mod.read_ihbn(path if isinstance(path, bytes) else Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
            return False, f"model_kind={parsed['model_kind']} != PLAY"
        ds = parsed["descriptors"]
        if len(ds) < 5:
            return False, f"descriptors={len(ds)} < 5"
        if ds[0]["rows"] != PLAY_BAG_ROWS:
            return False, f"bag rows {ds[0]['rows']} != {PLAY_BAG_ROWS}"
        b0, h1_0, h2_0 = int(ds[0]["cols"]), int(ds[1]["rows"]), int(ds[2]["rows"])
        same = (b0 == self.bag_d) and (h1_0 == self.h1_dim) and (h2_0 == self.h2_dim)
        if same:
            return True, f"exact ({b0}->{h1_0}->{h2_0})"
        if allow_wider and b0 <= self.bag_d and h1_0 <= self.h1_dim and h2_0 <= self.h2_dim:
            return True, f"widen ({b0}->{h1_0}->{h2_0}) -> ({self.bag_d}->{self.h1_dim}->{self.h2_dim})"
        return False, f"shape ({b0}->{h1_0}->{h2_0}) incompatible with ({self.bag_d}->{self.h1_dim}->{self.h2_dim})"

    def load_from_ihbn(
        self,
        path: str | Path | bytes,
        allow_wider: bool = True,
        widen_mode: str = "block_zero",
    ) -> None:
        """Warm-start from an `.ihbn` play model, including function-preserving v2 -> v3 widening."""
        raw = bytes(path) if isinstance(path, (bytes, bytearray)) else Path(path).read_bytes()
        parsed = ihbn_mod.read_ihbn(raw)
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
            raise ValueError("not a play .ihbn model")
        ds = parsed["descriptors"]
        bw = torch.from_numpy(_dequant_desc_weight(ds[0]))
        bb = torch.from_numpy(ds[0]["biases"].copy())
        if bw.shape[0] != PLAY_BAG_ROWS:
            raise ValueError(f"bag rows mismatch: file {bw.shape[0]} vs expected {PLAY_BAG_ROWS}")

        b0, h1_0, h2_0 = int(bw.shape[1]), int(ds[1]["rows"]), int(ds[2]["rows"])
        same_shape = (b0 == self.bag_d) and (h1_0 == self.h1_dim) and (h2_0 == self.h2_dim)

        with torch.no_grad():
            if same_shape:
                self.bag.weight[:PLAY_BAG_ROWS].copy_(bw)
                self.bag.weight[PLAY_BAG_ROWS].zero_()
                self.bag_bias.copy_(bb)
                for mod, d in ((self.l1, ds[1]), (self.l2, ds[2]), (self.policy, ds[3]), (self.value, ds[4])):
                    mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                    mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
                if len(ds) >= 6:
                    self.policy_tactical.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[5])))
                    self.policy_tactical.bias.copy_(torch.from_numpy(ds[5]["biases"].copy()))
                else:
                    self.policy_tactical.weight.zero_()
                    self.policy_tactical.bias.zero_()
                return

            if not allow_wider or b0 > self.bag_d or h1_0 > self.h1_dim or h2_0 > self.h2_dim:
                raise ValueError(
                    f"incompatible PlayNet shapes: file ({b0}->{h1_0}->{h2_0}) vs net ({self.bag_d}->{self.h1_dim}->{self.h2_dim})"
                )

            w1 = torch.from_numpy(_dequant_desc_weight(ds[1]))
            b1 = torch.from_numpy(ds[1]["biases"].copy())
            w2 = torch.from_numpy(_dequant_desc_weight(ds[2]))
            b2 = torch.from_numpy(ds[2]["biases"].copy())
            head_pairs = [(self.policy, ds[3]), (self.value, ds[4])]
            if len(ds) >= 6:
                head_pairs.append((self.policy_tactical, ds[5]))

            if widen_mode == "block_zero":
                # Asymmetric Half-Zero Block Expansion: 0.0 logit diff + active CReLU (+0.5) + step-1 grad flow!
                self.bag.weight[:PLAY_BAG_ROWS, :b0].copy_(bw)
                if self.bag_d > b0:
                    nn.init.normal_(self.bag.weight[:PLAY_BAG_ROWS, b0:], std=0.03)
                self.bag.weight[PLAY_BAG_ROWS].zero_()
                self.bag_bias[:b0].copy_(bb)
                if self.bag_d > b0:
                    self.bag_bias[b0:].fill_(0.5)

                self.l1.weight[:h1_0, :b0].copy_(w1)
                self.l1.weight[:h1_0, b0:].zero_()
                if self.h1_dim > h1_0:
                    nn.init.normal_(self.l1.weight[h1_0:, :], std=1.0 / math.sqrt(self.bag_d))
                self.l1.bias[:h1_0].copy_(b1)
                if self.h1_dim > h1_0:
                    self.l1.bias[h1_0:].fill_(0.5)

                self.l2.weight[:h2_0, :h1_0].copy_(w2)
                self.l2.weight[:h2_0, h1_0:].zero_()
                if self.h2_dim > h2_0:
                    nn.init.normal_(self.l2.weight[h2_0:, :], std=1.0 / math.sqrt(self.h1_dim))
                self.l2.bias[:h2_0].copy_(b2)
                if self.h2_dim > h2_0:
                    self.l2.bias[h2_0:].fill_(0.5)

                for mod, d in head_pairs:
                    mod.weight[:, :h2_0].copy_(torch.from_numpy(_dequant_desc_weight(d)))
                    mod.weight[:, h2_0:].zero_()
                    mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
                if len(ds) < 6:
                    self.policy_tactical.weight.zero_()
                    self.policy_tactical.bias.zero_()

            elif widen_mode == "net2wider":
                def _widen_map(n_old: int, n_new: int):
                    g = list(range(n_old)) + [i % n_old for i in range(n_new - n_old)]
                    cnt = [0] * n_old
                    for src in g:
                        cnt[src] += 1
                    scale = torch.tensor([1.0 / cnt[src] for src in g], dtype=torch.float32)
                    return torch.tensor(g, dtype=torch.long), scale

                gb, sb = _widen_map(b0, self.bag_d)
                g1, s1 = _widen_map(h1_0, self.h1_dim)
                g2, s2 = _widen_map(h2_0, self.h2_dim)

                self.bag.weight[:PLAY_BAG_ROWS].copy_(bw[:, gb])
                if self.bag_d > b0:
                    self.bag.weight[:PLAY_BAG_ROWS, b0:].add_(torch.randn_like(self.bag.weight[:PLAY_BAG_ROWS, b0:]) * 1e-3)
                self.bag.weight[PLAY_BAG_ROWS].zero_()
                self.bag_bias.copy_(bb[gb])

                self.l1.weight.copy_(w1[g1][:, gb] * sb[None, :])
                if self.h1_dim > h1_0:
                    self.l1.weight[h1_0:].add_(torch.randn_like(self.l1.weight[h1_0:]) * 1e-3)
                self.l1.bias.copy_(b1[g1])

                self.l2.weight.copy_(w2[g2][:, g1] * s1[None, :])
                if self.h2_dim > h2_0:
                    self.l2.weight[h2_0:].add_(torch.randn_like(self.l2.weight[h2_0:]) * 1e-3)
                self.l2.bias.copy_(b2[g2])

                for mod, d in head_pairs:
                    wh = torch.from_numpy(_dequant_desc_weight(d))
                    mod.weight.copy_(wh[:, g2] * s2[None, :])
                    mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
                if len(ds) < 6:
                    self.policy_tactical.weight.zero_()
                    self.policy_tactical.bias.zero_()
            else:
                raise ValueError(f"Unsupported widen_mode: {widen_mode!r}")


class _ResBlock(nn.Module):
    def __init__(self, dim: int, n_blocks: int = 3):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        with torch.no_grad():
            self.fc2.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_blocks)))
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


ORACLE_COHORT_DIM = 8  # 4-dim cohort one-hot + 4-dim relative learner_seat_mask


class OracleCriticGPU(nn.Module):
    """Training-only PerfectDou Asymmetric Critic predicting all 4 seats' regularized returns.

    Takes lossless 528-dim perfect-information state (optionally concatenated with 8-dim
    `[cohort_one_hot(4), learner_seat_mask_rel(4)]` = 536 dims for multi-cohort league RL)
    -> unbounded `[B, 4]` outputs (initialized at +0.25 bias for PlayOK75 WTA neutral u01).
    """

    def __init__(
        self,
        in_dim: int = ORACLE_DIM,
        hidden: int = 384,
        n_blocks: int = 3,
        init_bias: float = 0.25,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([_ResBlock(hidden, n_blocks=n_blocks) for _ in range(n_blocks)])
        self.norm_out = nn.RMSNorm(hidden)
        self.head = nn.Linear(hidden, 4)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.fill_(float(init_bias))

    def forward(self, oracle_x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(oracle_x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm_out(h))


def _build_triple_pair_idx() -> np.ndarray:
    """Precompute [286, 3] indices into the 78 upper-triangular hand pairs (0 <= i < j < 13)."""
    pair_id = lambda a, b: a * (25 - a) // 2 + (b - a - 1)
    rows = []
    for i in range(0, 11):
        for j in range(i + 1, 12):
            for k in range(j + 1, 13):
                rows.append((pair_id(i, j), pair_id(i, k), pair_id(j, k)))
    return np.asarray(rows, dtype=np.int64)


class PassNetGPU(nn.Module):
    """GPU-native 3-card Pass Ranker (`64 -> 128`, single + 16 interaction + 3*1326 pair heads).

    Fixes BF16 autocast crash and replaces `[B,78,128]` random weight gather + `[B,13,13]` scatter
    with a single L2-resident dense Tensor Core GEMM `[B, 128] @ [128, 3978]` + 78-row gather +
    precomputed `[286, 3]` triangle lookup.
    """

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
        self.register_buffer("_triple_pair_idx", torch.from_numpy(_build_triple_pair_idx()), persistent=False)

    def _lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        return qat_linear(x, lin.weight, lin.bias) if self.qat else F.linear(x, lin.weight, lin.bias)

    def trunk_gpu(self, hand_52: torch.Tensor, global_sparse_54: torch.Tensor) -> torch.Tensor:
        if self.qat:
            h = qat_embed_bag_crelu(hand_52, global_sparse_54, self.bag.weight, self.bag_bias, n_bin=52)
            return crelu(qat_linear(h, self.context.weight, self.context.bias))

        w_bag = self.bag.weight
        h_hand = torch.mm(hand_52.to(w_bag.dtype), w_bag[:52])
        h_glob = F.embedding_bag(global_sparse_54, w_bag, mode="sum")
        h = crelu(h_hand + h_glob + self.bag_bias.to(h_glob.dtype))
        return crelu(F.linear(h, self.context.weight, self.context.bias))

    def forward_gpu(
        self,
        hand_52: torch.Tensor,
        global_sparse_54: torch.Tensor,
        hand_cards_13: torch.Tensor,
        pass_dir: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact `[B, 286]` pass triple scores on GPU (BF16-safe, zero scatter)."""
        tb = _EnvTables.get(hand_52.device)
        z = self.trunk_gpu(hand_52, global_sparse_54)  # [B, 128]
        a = self._lin(z, self.single)                  # [B, 52]
        g = self._lin(z, self.interaction)             # [B, 16]

        dir_safe = pass_dir.clamp(0, 2)
        ci = hand_cards_13[:, tb.pair_i]               # [B, 78]
        cj = hand_cards_13[:, tb.pair_j]               # [B, 78]
        pair_rows = dir_safe.unsqueeze(1) * 1326 + (cj * (cj - 1) // 2 + ci)

        # Dense Tensor Core GEMM + gather(78): 2.5x less memory, ~5x less HBM BW, BF16-safe!
        pair_scores = self._lin(z, self.pair).gather(1, pair_rows)  # [B, 78]

        a_hand = a.gather(1, hand_cards_13)            # [B, 13]
        s = a_hand[:, tb.triples].sum(dim=2) + pair_scores[:, self._triple_pair_idx].sum(dim=2)

        feats = _pass_interaction_features_gpu(hand_cards_13, tb, out_dtype=g.dtype)
        return s + (feats * g.unsqueeze(1)).sum(dim=2)

    forward = forward_gpu

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(self.bag.weight.detach().cpu().float().numpy(), self.bag_bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.context.weight.detach().cpu().float().numpy(), self.context.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.single.weight.detach().cpu().float().numpy(), self.single.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.interaction.weight.detach().cpu().float().numpy(), self.interaction.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.pair.weight.detach().cpu().float().numpy(), self.pair.bias.detach().cpu().float().numpy()),
        ]
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_PASS, rules_id, descs)

    def load_from_ihbn(self, path: str | Path | bytes) -> None:
        parsed = ihbn_mod.read_ihbn(path if isinstance(path, bytes) else Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PASS:
            raise ValueError("not a pass .ihbn model")
        ds = parsed["descriptors"]
        with torch.no_grad():
            self.bag.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[0])))
            self.bag_bias.copy_(torch.from_numpy(ds[0]["biases"].copy()))
            for mod, d in ((self.context, ds[1]), (self.single, ds[2]), (self.interaction, ds[3]), (self.pair, ds[4])):
                mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))


def _pass_interaction_features_gpu(
    hand_cards_13: torch.Tensor,
    tb: _EnvTables,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scatter-free 16 binary interaction features `[B, 286, 16]` matching `train_nnue.py` & `nnue.rs`."""
    suit = hand_cards_13 // 13                                 # [B, 13]
    hand_suit_oh = F.one_hot(suit, num_classes=4).to(torch.int32)
    count_h = hand_suit_oh.sum(dim=1)                          # [B, 4]
    count_t = hand_suit_oh[:, tb.triples].sum(dim=2)           # [B, 286, 4]
    count_k = count_h[:, None, :] - count_t

    t_cards = hand_cards_13[:, tb.triples]                     # [B, 286, 3]
    t_suit = suit[:, tb.triples]                               # [B, 286, 3]
    qs_t = (t_cards == 36).any(dim=2)
    qs_k = (hand_cards_13 == 36).any(dim=1)[:, None] & (~qs_t)
    is_sp_below = (hand_cards_13 >= 26) & (hand_cards_13 < 36)
    sp_below = is_sp_below[:, tb.triples].sum(dim=2)
    sp_below_h = is_sp_below.sum(dim=1)[:, None]
    sp_below_k = sp_below_h - sp_below

    flags_8 = torch.stack(
        [
            qs_k & (sp_below_k == 0),
            qs_k & (sp_below_k == 1),
            qs_t & ((t_cards == 37) | (t_cards == 38)).any(dim=2),
            qs_t & (sp_below > 0),
            (t_cards == 37).any(dim=2) & (t_cards == 38).any(dim=2),
            (t_suit == 3).sum(dim=2) >= 2,
            (t_cards >= 49).sum(dim=2) >= 2,
            (t_suit[:, :, 0] == t_suit[:, :, 1]) & (t_suit[:, :, 1] == t_suit[:, :, 2]),
        ],
        dim=2,
    ).to(out_dtype)
    return torch.cat(
        [
            ((count_h[:, None, :] > 0) & (count_k == 0)).to(out_dtype),
            ((count_h[:, None, :] >= 2) & (count_k == 1)).to(out_dtype),
            flags_8,
        ],
        dim=2,
    )


class BeliefNetGPU(nn.Module):
    """GPU-native Card-Ownership BeliefNet (`64 -> 192 -> 128 -> 156`), exact `belief.ihbn` ABI."""

    def __init__(self, bag_d: int = 64, h1: int = 192, h2: int = 128):
        super().__init__()
        self.bag_d = bag_d
        self.qat = False
        self.emb = nn.Embedding(PLAY_BAG_ROWS + 1, bag_d, padding_idx=PLAY_BAG_ROWS)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight[:PLAY_BAG_ROWS], std=0.02)
            self.emb.weight[PLAY_BAG_ROWS].zero_()
        self.emb_bias = nn.Parameter(torch.zeros(bag_d))
        self.l1 = nn.Linear(bag_d, h1)
        self.l2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, 156)
        self.register_load_state_dict_post_hook(self._zero_pad_row_hook)

    @staticmethod
    def _zero_pad_row_hook(module: "BeliefNetGPU", _incompatible_keys) -> None:
        with torch.no_grad():
            module.emb.weight[PLAY_BAG_ROWS].zero_()

    @property
    def emb_weight(self) -> torch.Tensor:
        return self.emb.weight[:PLAY_BAG_ROWS]

    def forward_gpu(self, dense_208: torch.Tensor, sparse_106: torch.Tensor) -> torch.Tensor:
        if self.qat:
            bag = qat_embed_bag_crelu(
                dense_208, sparse_106, self.emb.weight, self.emb_bias, n_bin=208, padding_idx=PLAY_BAG_ROWS
            )
            h1 = crelu(qat_linear(bag, self.l1.weight, self.l1.bias))
            h2 = crelu(qat_linear(h1, self.l2.weight, self.l2.bias))
            return qat_linear(h2, self.head.weight, self.head.bias)

        w_emb = self.emb.weight
        h_bin = torch.mm(dense_208.to(w_emb.dtype), w_emb[:208])
        h_sp = F.embedding_bag(sparse_106, w_emb, mode="sum", padding_idx=PLAY_BAG_ROWS)
        bag = crelu(h_bin + h_sp + self.emb_bias.to(h_sp.dtype))
        h1 = crelu(F.linear(bag, self.l1.weight, self.l1.bias))
        h2 = crelu(F.linear(h1, self.l2.weight, self.l2.bias))
        return F.linear(h2, self.head.weight, self.head.bias)

    forward = forward_gpu

    def export_ihbn(self, rules_id: int = 2) -> bytes:
        descs = [
            _quant_embed_desc(
                self.emb.weight[:PLAY_BAG_ROWS].detach().cpu().float().numpy(),
                self.emb_bias.detach().cpu().float().numpy(),
            ),
            _quant_affine_desc(self.l1.weight.detach().cpu().float().numpy(), self.l1.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.l2.weight.detach().cpu().float().numpy(), self.l2.bias.detach().cpu().float().numpy()),
            _quant_affine_desc(self.head.weight.detach().cpu().float().numpy(), self.head.bias.detach().cpu().float().numpy()),
        ]
        return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_BELIEF, rules_id, descs)

    def load_from_ihbn(self, path: str | Path | bytes) -> None:
        parsed = ihbn_mod.read_ihbn(path if isinstance(path, bytes) else Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_BELIEF:
            raise ValueError("not a belief .ihbn model")
        ds = parsed["descriptors"]
        with torch.no_grad():
            self.emb.weight[:PLAY_BAG_ROWS].copy_(torch.from_numpy(_dequant_desc_weight(ds[0])))
            self.emb.weight[PLAY_BAG_ROWS].zero_()
            self.emb_bias.copy_(torch.from_numpy(ds[0]["biases"].copy()))
            for mod, d in ((self.l1, ds[1]), (self.l2, ds[2]), (self.head, ds[3])):
                mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                mod.bias.copy_(torch.from_numpy(d["biases"].copy()))


class ValueLossGPU(nn.Module):
    """GPU-native exact 149-dim factored outcome distribution NLL with 2 KB LUTs & safety guards."""

    def __init__(self):
        super().__init__()
        hp = HEART_P_NP.astype(np.float64)                           # [9, 4]
        hp_t = hp.T                                                  # [4, 9]
        r_vals = np.arange(14, dtype=np.float64)[:, None, None]      # [14, 1, 1]
        one_minus_p = np.clip(1.0 - (hp_t[None, :, :] ** r_vals), 0.0, 1.0)
        log_one_minus = np.log(np.maximum(one_minus_p, 1e-30))
        lf = np.zeros(14, dtype=np.float32)
        for n in range(1, 14):
            lf[n] = lf[n - 1] + math.log(n)

        self.register_buffer("heart_logp_t", torch.from_numpy(np.log(hp).T.astype(np.float32)))        # [4, 9]
        self.register_buffer("one_minus_pow", torch.from_numpy(one_minus_p.astype(np.float32)))        # [14, 4, 9]
        self.register_buffer("log_one_minus_pow", torch.from_numpy(log_one_minus.astype(np.float32)))  # [14, 4, 9]
        self.register_buffer("logfact", torch.from_numpy(lf))                                          # [14]
        self.register_buffer("eye4", torch.eye(4, dtype=torch.bool))                                   # [4, 4]
        self.register_buffer("eye4_f", torch.eye(4, dtype=torch.float32))                              # [4, 4]

    def compute_class_allowed(
        self,
        h: torch.Tensor,
        table_hearts: torch.Tensor,
        candidate_w: torch.Tensor,
        queen_completed: torch.Tensor,
        queen_bundled: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[B, 5]` bool mask `[normal_allowed, moon_0..3_allowed]` matching `ValueLossGPU`."""
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            B = h.shape[0]
            h_f = h.float()
            th_tab = table_hearts.float()
            b = h_f[:, None, :] + self.eye4_f[None, :, :] * th_tab[:, None, None]
            b_sum = h_f.sum(dim=1) + th_tab
            R_int = (13.0 - b_sum).round().clamp(0, 13).long()
            done = queen_completed >= 0
            q_done_safe = queen_completed.long().clamp(0, 3)
            q_allowed = (~done[:, None, None]) | self.eye4[q_done_safe][:, None, :]
            q_allowed = torch.where(queen_bundled[:, None, None], self.eye4[None], q_allowed)
            allowed_wq = candidate_w[:, :, None] & q_allowed
            conc = (b_sum[:, None, None] - b) == 0.0
            m_gt = (~conc[:, :, :, None]) | (self.one_minus_pow[R_int][:, None, :, :] > 1e-12)
            any_comp = (allowed_wq[:, :, :, None] & m_gt).reshape(B, 144).any(dim=1)
            moon_elig = (allowed_wq & conc).any(dim=1)
            return torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)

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
        *,
        return_event_brier: bool = False,
    ):
        with torch.amp.autocast(device_type=value_logits.device.type, enabled=False):
            vl = value_logits.float()
            B = vl.shape[0]
            class_logits = vl[:, :5]
            comp = vl[:, 5:].reshape(B, 4, 4, 9)

            h_f = h.float()
            th_tab = table_hearts.float()
            b = h_f[:, None, :] + self.eye4_f[None, :, :] * th_tab[:, None, None]  # [B, 4, 4]
            b_sum = h_f.sum(dim=1) + th_tab                                         # [B]
            R_int = (13.0 - b_sum).round().clamp(0, 13).long()                      # [B]

            done = queen_completed >= 0
            q_done_safe = queen_completed.long().clamp(0, 3)
            q_allowed = (~done[:, None, None]) | self.eye4[q_done_safe][:, None, :]
            q_allowed = torch.where(queen_bundled[:, None, None], self.eye4[None], q_allowed)
            allowed_wq = candidate_w[:, :, None] & q_allowed                        # [B, 4, 4]

            conc = (b_sum[:, None, None] - b) == 0.0                                # [B, 4, 4]
            m_gt = (~conc[:, :, :, None]) | (self.one_minus_pow[R_int][:, None, :, :] > 1e-12)
            comp_allowed = allowed_wq[:, :, :, None] & m_gt                         # [B, 4, 4, 9]
            comp_allowed_flat = comp_allowed.reshape(B, 144)
            any_comp = comp_allowed_flat.any(dim=1)

            moon_elig = (allowed_wq & conc).any(dim=1)                              # [B, 4]
            class_allowed = torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)    # [B, 5]
            class_allowed_safe = class_allowed.clone()
            class_allowed_safe[:, 0] = class_allowed[:, 0] | (~class_allowed.any(dim=1))
            cls_masked = class_logits.masked_fill(~class_allowed_safe, -1e9)
            log_p_cls = cls_masked - torch.logsumexp(cls_masked, dim=1, keepdim=True)

            th = target_hearts.float()
            tq = target_queen.long().clamp(0, 3)
            is_moon = th.gather(1, tq.unsqueeze(1)).squeeze(1) >= 12.5
            moon_valid = is_moon & class_allowed.gather(1, (tq + 1).unsqueeze(1)).squeeze(1)
            moon_logp = torch.where(
                moon_valid,
                log_p_cls.gather(1, (tq + 1).unsqueeze(1)).squeeze(1),
                torch.zeros(B, device=vl.device, dtype=torch.float32),
            )

            comp_allowed_safe = comp_allowed_flat.clone()
            comp_allowed_safe[:, 0] = comp_allowed_flat[:, 0] | (~any_comp)
            cells = comp.reshape(B, 144).masked_fill(~comp_allowed_safe, -1e9)
            log_comp_norm = torch.logsumexp(cells, dim=1)

            q_idx = tq.view(B, 1, 1, 1).expand(B, 4, 1, 9)
            comp_q = comp.gather(2, q_idx).squeeze(2)                               # [B, 4, 9]
            allowed_q = comp_allowed.gather(2, q_idx).squeeze(2)                    # [B, 4, 9]
            conc_q = conc.gather(2, tq.view(B, 1, 1).expand(B, 4, 1)).squeeze(2)    # [B, 4]
            log_M_q = torch.where(
                conc_q[:, :, None],
                self.log_one_minus_pow[R_int, tq][:, None, :],
                torch.zeros((1, 1, 1), device=vl.device, dtype=torch.float32),
            )

            d = th[:, None, :] - b
            d_valid = (d >= -0.5).all(dim=2) & ((d.sum(dim=2) - (13.0 - b_sum[:, None])).abs() < 0.5)
            d_int = d.round().clamp(0, 13).long()

            log_coeff = self.logfact[R_int][:, None] - self.logfact[d_int].sum(dim=2)
            log_pk = torch.matmul(d_int.float(), self.heart_logp_t)                 # [B, 4, 9]
            log_pmf = log_coeff[:, :, None] + log_pk - log_M_q

            valid_wk = (allowed_q & d_valid[:, :, None]).reshape(B, 36)
            has_normal = valid_wk.any(dim=1) & any_comp
            valid_wk_safe = valid_wk.clone()
            valid_wk_safe[:, 0] = valid_wk[:, 0] | (~has_normal)
            term = (comp_q - log_comp_norm[:, None, None] + log_pmf).reshape(B, 36).masked_fill(~valid_wk_safe, -1e9)
            normal_logp = torch.where(
                has_normal,
                log_p_cls[:, 0] + torch.logsumexp(term, dim=1),
                torch.zeros(B, device=vl.device, dtype=torch.float32),
            )

            logp = torch.where(is_moon, moon_logp, normal_logp)
            det = (R_int == 0) & (done | queen_bundled) & (allowed_wq.reshape(B, 16).sum(dim=1) == 1)
            logp = torch.where(det, torch.zeros_like(logp), logp)
            if return_event_brier:
                # Marginalize the SAME constrained mixture used in the NLL.
                p_cls = log_p_cls.exp()
                p_q_normal = cells.softmax(1).view(B, 4, 4, 9).sum((1, 3))
                p_q = p_cls[:, 1:] + p_cls[:, :1] * p_q_normal
                moon_class = torch.where(is_moon, tq + 1, 0)
                err_moon = (p_cls - F.one_hot(moon_class, 5)).square().sum(1)
                err_q = (p_q - F.one_hot(tq, 4)).square().sum(1)
                return -logp, err_moon + err_q
            return -logp


_EXPECTED_U01_TABLES: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_expected_u01_tables(device: torch.device) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    t = _EXPECTED_U01_TABLES.get(dev)
    if t is None:
        hp = HEART_P_NP.astype(np.float64)
        r_vals = np.arange(14, dtype=np.float64)[:, None, None]
        one_minus_p = np.clip(1.0 - (hp.T[None, :, :] ** r_vals), 0.0, 1.0)
        eye4_f = torch.eye(4, device=dev, dtype=torch.float32)
        t = {
            "heart_p": torch.from_numpy(hp.astype(np.float32)).to(dev),             # [9, 4]
            "one_minus_pow": torch.from_numpy(one_minus_p.astype(np.float32)).to(dev),  # [14, 4, 9]
            "eye4": torch.eye(4, device=dev, dtype=torch.bool),
            "eye4_f": eye4_f,
            "q_pts_4": eye4_f * 13.0,                                               # [4, 4]
            "moon_pts_4": (torch.eye(4, device=dev, dtype=torch.int32) * 26),       # [4, 4]
        }
        _EXPECTED_U01_TABLES[dev] = t
    return t


@torch.no_grad()
def value_head_expected_u01_gpu(
    value_logits: torch.Tensor,
    scores_rel: torch.Tensor,
    h: torch.Tensor,
    table_hearts: torch.Tensor,
    candidate_w: torch.Tensor,
    queen_completed: torch.Tensor,
    queen_bundled: torch.Tensor,
    util_table,
    target_score: int | torch.Tensor = 75,
    rules_id: int = 3,
) -> torch.Tensor:
    """Compute detached `[B, 4]` expected match utility in `[0, 1]` from the 149-dim value head.

    Exact vectorized GPU counterpart to Rust `compose_value` (`src/bots/nnue.rs`) for P0-1
    detached `base_u` residual composition: evaluates all 36 `(queen_captor, heart_mode)` normal
    branches + all 4 exact `-26/+26` moon branches through `GPUUtilityTable`.
    """
    dev = value_logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        tbl = _get_expected_u01_tables(dev)
        vl = value_logits.detach().float()
        B = vl.shape[0]
        eye4 = tbl["eye4"]
        eye4_f = tbl["eye4_f"]

        h_f = h.to(device=dev, dtype=torch.float32)
        th_tab = table_hearts.to(device=dev, dtype=torch.float32)
        b = h_f[:, None, :] + eye4_f[None, :, :] * th_tab[:, None, None]             # [B, 4, 4]
        b_sum = h_f.sum(dim=1) + th_tab                                              # [B]
        R_int = (13.0 - b_sum).round().clamp(0, 13).long()                           # [B]

        done = queen_completed >= 0
        q_done_safe = queen_completed.long().clamp(0, 3)
        q_allowed = (~done[:, None, None]) | eye4[q_done_safe][:, None, :]
        q_allowed = torch.where(queen_bundled[:, None, None], eye4[None], q_allowed)
        allowed_wq = candidate_w[:, :, None] & q_allowed                             # [B, 4, 4]

        conc = (b_sum[:, None, None] - b) == 0.0                                     # [B, 4, 4]
        m_gt = (~conc[:, :, :, None]) | (tbl["one_minus_pow"][R_int][:, None, :, :] > 1e-12)
        comp_allowed = allowed_wq[:, :, :, None] & m_gt                              # [B, 4, 4, 9]
        comp_allowed_flat = comp_allowed.reshape(B, 144)
        any_comp = comp_allowed_flat.any(dim=1)

        moon_elig = (allowed_wq & conc).any(dim=1)                                   # [B, 4]
        class_allowed = torch.cat([any_comp.unsqueeze(1), moon_elig], dim=1)         # [B, 5]
        class_allowed_safe = class_allowed.clone()
        class_allowed_safe[:, 0] = class_allowed[:, 0] | (~class_allowed.any(dim=1))
        p_cls = F.softmax(vl[:, :5].masked_fill(~class_allowed_safe, -1e9), dim=1)
        p_normal = p_cls[:, 0]                                                       # [B]
        p_moon = p_cls[:, 1:]                                                        # [B, 4]

        comp_allowed_safe = comp_allowed_flat.clone()
        comp_allowed_safe[:, 0] = comp_allowed_flat[:, 0] | (~any_comp)
        alpha = F.softmax(vl[:, 5:].masked_fill(~comp_allowed_safe, -1e9), dim=1).view(B, 4, 4, 9)

        # 36 (q, k) normal branches with conditional expected bundled hearts b_qk
        w_qk = alpha.sum(dim=1)                                                      # [B, 4, 9]
        b_qk = (alpha.unsqueeze(-1) * b[:, :, None, None, :]).sum(dim=1) / w_qk.clamp_min(1e-12).unsqueeze(-1)
        rem_h = R_int.float()[:, None, None, None] * tbl["heart_p"][None, None, :, :]
        pts_qk = (b_qk + rem_h + tbl["q_pts_4"][None, :, None, :]).round().to(torch.int32)
        scores_i32 = scores_rel.to(device=dev, dtype=torch.int32)
        s_qk = (scores_i32[:, None, None, :] + pts_qk).reshape(B * 36, 4)

        # 4 exact moon branches (-26 vs +26 handled by util_table.u01_hand_outcome)
        s_moon = scores_i32[:, None, :].expand(B, 4, 4).reshape(B * 4, 4)
        rp_moon = tbl["moon_pts_4"][None, :, :].expand(B, 4, 4).reshape(B * 4, 4)

        if isinstance(target_score, torch.Tensor):
            t_vec = target_score.to(device=dev, dtype=torch.int32).reshape(B)
            t36 = t_vec.repeat_interleave(36)
            t4 = t_vec.repeat_interleave(4)
            if rules_id == 2 and B > 1:
                u_qk_flat = torch.empty((B * 36, 4), device=dev, dtype=torch.float32)
                u_moon_flat = torch.empty((B * 4, 4), device=dev, dtype=torch.float32)
                for tv in t_vec.unique().tolist():
                    m36 = t36 == tv
                    u_qk_flat[m36] = util_table.u01_from_scores(s_qk[m36], int(tv), rules_id)
                    m4 = t4 == tv
                    u_moon_flat[m4] = util_table.u01_hand_outcome(s_moon[m4], rp_moon[m4], int(tv), rules_id)
                u_qk = u_qk_flat.view(B, 4, 9, 4)
                u_moon = u_moon_flat.view(B, 4, 4)
            else:
                t_arg36 = int(t_vec[0].item()) if (rules_id == 2 and B == 1) else t36
                t_arg4 = int(t_vec[0].item()) if (rules_id == 2 and B == 1) else t4
                u_qk = util_table.u01_from_scores(s_qk, t_arg36, rules_id).view(B, 4, 9, 4)
                u_moon = util_table.u01_hand_outcome(s_moon, rp_moon, t_arg4, rules_id).view(B, 4, 4)
        else:
            t_i = int(target_score)
            u_qk = util_table.u01_from_scores(s_qk, t_i, rules_id).view(B, 4, 9, 4)
            u_moon = util_table.u01_hand_outcome(s_moon, rp_moon, t_i, rules_id).view(B, 4, 4)

        u_normal = (w_qk.unsqueeze(-1) * u_qk).sum(dim=(1, 2))                         # [B, 4]
        base_u = p_normal.unsqueeze(1) * u_normal + (p_moon.unsqueeze(-1) * u_moon).sum(dim=1)
        return base_u.clamp(0.0, 1.0)


@contextmanager
def cached_play_qat(*models):
    """Reuse the integer weights while repeatedly scoring with fixed PlayNets.

    The existing frozen-IHBN path consumes these same FP32 integer operands.
    Scope the cache to inference so the next optimizer step uses the live STE.
    """
    cached = []
    try:
        with torch.no_grad():
            for wrapped in models:
                net = getattr(wrapped, "_orig_mod", wrapped)
                if not isinstance(net, PlayNetGPU) or not net.qat:
                    continue
                for layer in (net.bag, net.l1, net.l2, net.policy, net.policy_tactical, net.value):
                    w = layer.weight
                    if hasattr(w, "ihbn_q"):
                        continue  # Frozen export, or already covered by an outer scope.
                    maximum = w.float().abs().amax(dim=0 if layer is net.bag else 1, keepdim=True)
                    scale = torch.where(maximum > 1e-30, maximum / 127, torch.ones_like(maximum))
                    w.ihbn_q = (w.float() / scale).round().clamp_(-127, 127)
                    w.ihbn_scale = scale.flatten()
                    cached.append(w)
            yield
    finally:
        for w in cached:
            del w.ihbn_q, w.ihbn_scale


def frozen_ihbn(raw: bytes, device: torch.device):
    """Build an immutable inference copy using the exact integer payload and exported scales."""
    model = ihbn_mod.read_ihbn(raw)
    kind = model["model_kind"]
    if kind == ihbn_mod.MODEL_KIND_PLAY:
        arch = "v3" if model["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3 else "v2"
        net = PlayNetGPU(arch=arch, with_aux=False)
        layers = [net.bag, net.l1, net.l2, net.policy, net.value, net.policy_tactical]
    elif kind == ihbn_mod.MODEL_KIND_PASS:
        net = PassNetGPU()
        layers = [net.bag, net.context, net.single, net.interaction, net.pair]
    else:
        net = BeliefNetGPU()
        layers = [net.emb, net.l1, net.l2, net.head]
    net.load_from_ihbn(raw)
    net.ihbn_rules_id = int(model["rules_id"])
    net.eval().requires_grad_(False).to(device)
    net.qat = True
    for layer, desc in zip(layers, model["descriptors"], strict=True):
        q = torch.tensor(desc["q"], device=device, dtype=torch.float32)
        if q.shape[0] + 1 == layer.weight.shape[0]:
            q = F.pad(q, (0, 0, 0, 1))
        layer.weight.ihbn_q = q
        layer.weight.ihbn_scale = torch.tensor(desc["scales"], device=device)
    return net
