"""IronHeart V4 Next-Gen Architecture: Card-Attention Sequence Transformer Teacher + Distilled INT8 Student.

Inspired by *GO-MCTS* (2024) and *DTCard* (2026) for imperfect-information trick-taking games,
this module resolves the five structural bottlenecks of the `v3` sparse-bag MLP (`256->192->128`):
1. **Chronological Trick-Order & Causal Response Modeling:** A dedicated Play-Sequence Transformer
   encodes every played card `(card, rel_actor, trick_idx, trick_pos, followed_suit, took_lead,
   trick_pts, is_current_trick)` in exact chronological order, sharing parameters across tricks
   rather than memorizing 10,816 isolated `(card, ordinal, actor)` bag rows.
2. **Cross-Suit & Intra-Suit Card-to-Card Attention:** A 53-token Card Transformer (`[GLOBAL]` +
   52 cards) performs full card-to-card self-attention and cross-attends directly into the
   chronological play sequence via H100 `bf16` FlashAttention (`F.scaled_dot_product_attention`).
3. **Breaking the 144-Bucket Conditional Independence Ceiling:** Both Teacher and Student expose
   an unfrozen **Direct Match-Utility Residual head** (zero-initialized at step 0) alongside the
   149-dim factored outcome head (5 class + 144 `(w, q, k)` buckets), eliminating the fixed-mixture
   utility floor on sharp/forced-loss states while preserving smooth probability semantics.
4. **Joint Trick-Order-Aware Belief Prediction:** Per-card `[B, 52, 3]` opponent ownership logits
   are read directly out of contextualized card tokens (Teacher) and a unified head (Student),
   eliminating the separate bag-MLP belief pass.
5. **Fast Quantization-Friendly Distilled Student (`PlayNetV4Student`):** Uses ONLY `OP_EMBED_BAG`
   + `OP_AFFINE` + `CReLU` (100% compatible with IronHeart's Rust NEON `sdot` / AVX2 / WASM SIMD128
   `.ihbn` INT8 engine, targeting `< 0.05 ms` in Rust INT8 and `< 1.5 ms` even in unoptimized CPU
   execution) while adding a compact Trick-Relation sparse bag and continuous score context.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

import ihbn as ihbn_mod
from gpu_env import PLAY_BAG_ROWS, QS_INDEX, GPUHeartsState, _EnvTables
from gpu_models import (
    NUM_PLAY_TACTICAL_FEATURES,
    NUM_VALUE_LOGITS,
    PlayNetGPU,
    ValueLossGPU,
    crelu,
    qat_embed_bag_crelu,
    qat_linear,
)

# Proposed Phase-4 `.ihbn` architecture ID for PlayNetV4Student (11 descriptors).
ARCH_ID_PLAY_V4 = 0x0001_0005

# Compact trick-relation sparse bag for V4 Student:
# Captures who played what suit/penalty in response to which lead suit & trick position,
# with dense parameter sharing across all 13 tricks (unlike v3's 10,816 isolated rows).
# Layout (total = 2048 rows, exact power-of-two):
#   [0..512):    (rel_actor[4], lead_suit[4], played_suit[4], trick_pos[4], followed[2]) -> 512 rows
#   [512..1024): (rel_actor[4], trick_bucket[4], suit[4], rank_bucket[4], is_slough[2])  -> 512 rows
#   [1024..1536): (rel_actor[4], leader_rel[4], lead_suit[4], took_lead[2], has_pts[2], trick_pos[2_hi]) -> 512 rows
#   [1536..1792): (rel_actor[4], played_card_penalty_kind[4], trick_bucket[4], followed[2], won_trick[2]) -> 256 rows
#   [1792..2048): current partial-trick exact context: (trick_pos[4], card_suit[4], card_rank_hi[4], is_win[2], has_pts[2]) -> 256 rows
TRICK_REL_BAG_ROWS = 2048
NUM_STUDENT_SCORE_CTX = 16
NUM_TEACHER_GLOBAL_FEATURES = 66


# ---------------------------------------------------------------------------
# Configuration & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4TeacherConfig:
    """Hyperparameters for `PlayBeliefTransformerV4` (all dims 64-aligned for H100 Tensor Cores)."""

    d_model: int = 256
    n_heads: int = 4   # head_dim=64 for H100 FlashAttention / cuDNN SDPA wgmma kernels
    d_ff: int = 768    # SwiGLU hidden width (3 * d_model, 64-aligned)
    n_hist_layers: int = 2
    n_card_layers: int = 4
    dropout: float = 0.0
    max_history_len: int = 52
    qk_norm: bool = True
    utility_hidden: int = 128
    utility_mode: Literal["simplex", "logit"] = "simplex"
    use_tactical_modulation: bool = True
    with_pass_head: bool = False
    pad_seq_multiple: int = 8  # Pads card & history seq lens to multiple of 8 (56) or 16 (64)
    util_res_flags: int = 0    # 0 = legacy v12 unclamped, 1 = v13 detached base_u + 2*tanh clamp + abs_gap/bust_danger

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.d_model % 64 != 0 or self.d_ff % 64 != 0:
            raise ValueError("d_model and d_ff must be 64-aligned for H100 Tensor Cores")
        if self.utility_mode not in ("simplex", "logit"):
            raise ValueError(f"Unsupported utility_mode={self.utility_mode!r}")
        if self.pad_seq_multiple < 1:
            raise ValueError(f"pad_seq_multiple must be >= 1, got {self.pad_seq_multiple}")
        if self.util_res_flags not in (0, 1):
            raise ValueError(f"util_res_flags must be 0 or 1, got {self.util_res_flags}")

    @property
    def n_global_tokens(self) -> int:
        m = self.pad_seq_multiple
        total = ((53 + m - 1) // m) * m
        return total - 52

    @property
    def card_seq_len(self) -> int:
        return 52 + self.n_global_tokens

    def hist_seq_len(self, hist_len: int | None = None) -> int:
        L = self.max_history_len if hist_len is None else int(hist_len)
        m = self.pad_seq_multiple
        return ((1 + L + m - 1) // m) * m


@dataclass(frozen=True)
class V4StudentConfig:
    """Hyperparameters for `PlayNetV4Student` (100% IHBN INT8 `OP_EMBED_BAG` + `OP_AFFINE` + `CReLU`)."""

    bag_d: int = 256
    trick_bag_d: int = 64
    h1: int = 256
    h2: int = 192
    h3: int = 128
    util_hidden: int = 64
    score_ctx_dim: int = NUM_STUDENT_SCORE_CTX
    utility_mode: Literal["simplex", "logit"] = "simplex"
    with_belief_head: bool = True
    util_res_flags: int = 0

    def __post_init__(self) -> None:
        for name, val in (
            ("bag_d", self.bag_d),
            ("trick_bag_d", self.trick_bag_d),
            ("h1", self.h1),
            ("h2", self.h2),
            ("h3", self.h3),
            ("util_hidden", self.util_hidden),
        ):
            if val % 64 != 0:
                raise ValueError(f"{name}={val} must be 64-aligned for NEON/AVX2 cache lines & H100 wgmma")
        if self.utility_mode not in ("simplex", "logit"):
            raise ValueError(f"Unsupported utility_mode={self.utility_mode!r}")
        if self.util_res_flags not in (0, 1):
            raise ValueError(f"util_res_flags must be 0 or 1, got {self.util_res_flags}")


@dataclass
class V4TeacherInputs:
    """Structured lossless input batch for `PlayBeliefTransformerV4`.

    Card-level tensors (shape `[B, 52, ...]`):
      - `card_bin`: `[B, 52, 7]` float — `[in_hand, passed_out, passed_in, legal, is_played,
        in_cur_trick, is_cur_winner]`
      - `domain_mask`: `[B, 52, 3]` bool — valid opponent owners (relative seats 1, 2, 3)
      - `card_played_actor`: `[B, 52]` long — `0` if unplayed, `1..4` for relative seat `0..3`
      - `card_played_trick`: `[B, 52]` long — `0` if unplayed, `1..13` for trick `0..12`
      - `card_played_pos`: `[B, 52]` long — `0` if unplayed, `1..4` for trick position `0..3`

    Chronological play sequence (length `L <= 52`, padded beyond `hist_len`):
      - `hist_card`: `[B, L]` long — card id `0..51`, padding `52`
      - `hist_actor`: `[B, L]` long — relative actor `0..3`, padding `4`
      - `hist_trick`: `[B, L]` long — trick index `0..12`, padding `13`
      - `hist_pos`: `[B, L]` long — position in trick `0..3`, padding `4`
      - `hist_flags`: `[B, L, 4]` float — `[followed_suit, took_lead, trick_pts / 16.0, is_cur_trick]`
      - `hist_valid`: `[B, L]` bool — True for observed plays `0..len-1`, False for padded slots

    Global & utility context:
      - `global_feats`: `[B, 66]` float — smooth continuous + one-hot global game state
      - `score_ctx`: `[B, 16]` float — normalized score/gap/tempo context for utility residual
      - `legal_mask`: `[B, 52]` bool — legal moves for the acting seat
      - `tactical_24`: optional `[B, 52, 24]` float — IronHeart tactical card indicators
      - `base_u`: optional `[B, 4]` float — 144-bucket baseline expected U01 (for residual composition)
    """

    card_bin: torch.Tensor
    domain_mask: torch.Tensor
    card_played_actor: torch.Tensor
    card_played_trick: torch.Tensor
    card_played_pos: torch.Tensor
    hist_card: torch.Tensor
    hist_actor: torch.Tensor
    hist_trick: torch.Tensor
    hist_pos: torch.Tensor
    hist_flags: torch.Tensor
    hist_valid: torch.Tensor
    global_feats: torch.Tensor
    score_ctx: torch.Tensor
    legal_mask: torch.Tensor
    tactical_24: torch.Tensor | None = None
    base_u: torch.Tensor | None = None
    hist_all_valid: bool = False  # True when all hist slots [0..L) are valid (enables unmasked FlashAttention!)


@dataclass
class V4ModelOutput:
    """Unified forward output shared by V4 Teachers (`V4A`/`V4B`/`V4C`) and `PlayNetV4Student`."""

    policy_logits: torch.Tensor        # [B, 52] raw policy logits
    masked_policy_logits: torch.Tensor # [B, 52] illegal actions masked to -1e9
    value_logits: torch.Tensor | None  # [B, 149] factored 5-class + 144-bucket logits
    utility_residual: torch.Tensor | None  # [B, 4] unfrozen direct match-utility residual
    utility_pred: torch.Tensor | None  # [B, 4] composed match utility in (0, 1)
    belief_logits: torch.Tensor | None # [B, 52, 3] raw opponent ownership logits
    masked_belief_logits: torch.Tensor | None  # [B, 52, 3] impossible owners masked to -1e9
    pass_logits: torch.Tensor | None = None  # optional [B, 52] per-card pass score logits


# ---------------------------------------------------------------------------
# Masking & Utility Residual Helpers
# ---------------------------------------------------------------------------


def mask_policy_logits(
    policy_logits: torch.Tensor,
    legal_mask: torch.Tensor | None,
    fill_value: float = -1e9,
) -> torch.Tensor:
    """Mask illegal policy actions to `fill_value`, preserving exact gradients on legal cards."""
    if legal_mask is None:
        return policy_logits
    mask = legal_mask.to(dtype=torch.bool, device=policy_logits.device)
    has_any = mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    return policy_logits.masked_fill(~safe_mask, fill_value)


def mask_belief_logits(
    belief_logits: torch.Tensor,
    domain_mask: torch.Tensor | None,
    fill_value: float = -1e9,
) -> torch.Tensor:
    """Mask impossible opponent owners `[B, 52, 3]`, avoiding all-`-inf` rows on played/in-hand cards."""
    if domain_mask is None:
        return belief_logits
    mask = domain_mask.to(dtype=torch.bool, device=belief_logits.device)
    has_any = mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    return belief_logits.masked_fill(~safe_mask, fill_value)


def compose_utility_residual(
    utility_residual: torch.Tensor,
    base_u: torch.Tensor | None = None,
    mode: Literal["simplex", "logit"] = "simplex",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compose baseline 144-bucket U01 with an unfrozen direct utility residual.

    - `mode="simplex"` (WTA / `train_utility_residual.py` parity):
      `softmax(log(clamp(base_u, eps)) + residual, dim=-1)` -> sums to 1.0, admits arbitrarily low
      actor utility (breaking the 0.6227 factored floor), and reduces to `base_u` when `residual == 0`.
    - `mode="logit"` (general `[0, 1]` including PlayOK75 Pairwise where `sum(u) == 2.0`):
      `sigmoid(logit(clamp(base_u, eps, 1 - eps)) + residual)` -> exact identity when `residual == 0`.
    """
    res = utility_residual.float()
    if mode == "simplex":
        if base_u is None:
            return F.softmax(res, dim=-1)
        log_base = torch.log(base_u.float().clamp(min=eps))
        return F.softmax(log_base + res, dim=-1)
    if mode == "logit":
        if base_u is None:
            return torch.sigmoid(res)
        p = base_u.float().clamp(min=eps, max=1.0 - eps)
        base_logit = torch.log(p) - torch.log1p(-p)
        return torch.sigmoid(base_logit + res)
    raise ValueError(f"Unsupported mode={mode!r}")


def build_student_score_ctx(
    scores_rel: torch.Tensor,
    target_score: torch.Tensor | int | float,
    trick_idx: torch.Tensor | int,
    trick_len: torch.Tensor | int,
    hearts_broken: torch.Tensor,
    qs_live: torch.Tensor,
    base_u: torch.Tensor | None = None,
    *,
    v13_mode: bool = False,
) -> torch.Tensor:
    """Construct quantization-friendly `[B, 16]` score/tempo context strictly in `[0, 1]`.

    - Legacy (`v13_mode=False`, `util_res_flags=0`):
      `[base_u(4), rel_gap_01(4), rel_s_01(4), trick_idx/12, trick_len/3, hearts_broken, qs_live]`.
    - v13 (`v13_mode=True`, `util_res_flags=1`, mirrors `obs.rs::build_student_score_ctx_v13`):
      `[base_u(4), rel_s_01(4), bust_danger(4), trick_idx/12, trick_len/3, hearts_broken, qs_live]`,
      where `bust_danger = 0.5 + 0.5 * tanh((target_score - s - 26.0) / 20.0)`.
    """
    B = scores_rel.shape[0]
    dev = scores_rel.device
    s = scores_rel.float()
    if isinstance(target_score, torch.Tensor):
        tgt = target_score.float().to(dev).view(B, 1)
    else:
        tgt = torch.full((B, 1), float(target_score), device=dev, dtype=torch.float32)

    rel_s = (s - s.mean(dim=1, keepdim=True)) / 25.0
    rel_s_01 = 0.5 + 0.5 * torch.tanh(rel_s)

    if base_u is None:
        bu = torch.full((B, 4), 0.25, device=dev, dtype=torch.float32)
    else:
        bu = base_u.float().clamp(0.0, 1.0)

    if isinstance(trick_idx, torch.Tensor):
        t_idx = (trick_idx.float().to(dev).view(B, 1) / 12.0).clamp(0.0, 1.0)
    else:
        t_idx = torch.full((B, 1), min(max(float(trick_idx) / 12.0, 0.0), 1.0), device=dev)

    if isinstance(trick_len, torch.Tensor):
        t_len = (trick_len.float().to(dev).view(B, 1) / 3.0).clamp(0.0, 1.0)
    else:
        t_len = torch.full((B, 1), min(max(float(trick_len) / 3.0, 0.0), 1.0), device=dev)

    hb = hearts_broken.float().to(dev).view(B, 1).clamp(0.0, 1.0)
    ql = qs_live.float().to(dev).view(B, 1).clamp(0.0, 1.0)
    if v13_mode:
        bust_danger = 0.5 + 0.5 * torch.tanh((tgt - s - 26.0) / 20.0)
        return torch.cat([bu, rel_s_01, bust_danger, t_idx, t_len, hb, ql], dim=1)
    gap = (tgt - s) / 25.0
    rel_gap = gap - gap.mean(dim=1, keepdim=True)
    rel_gap_01 = 0.5 + 0.5 * torch.tanh(rel_gap)
    return torch.cat([bu, rel_gap_01, rel_s_01, t_idx, t_len, hb, ql], dim=1)


# ---------------------------------------------------------------------------
# Transformer Building Blocks (H100 BF16 FlashAttention / SDPA Optimized)
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    """Pre-norm SwiGLU FFN with `1 / sqrt(2 * n_layers)` output projection scaling."""

    def __init__(self, d_model: int, d_ff: int, n_layers: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout
        with torch.no_grad():
            self.w_down.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_layers)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return self.w_down(h)


class _FastRMSNorm(nn.Module):
    """RMSNorm that casts FP32 master weight to `x.dtype` under BF16 autocast for fused kernel dispatch."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = (int(normalized_shape),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


def build_additive_attn_mask(
    key_valid_mask: torch.Tensor,
    dtype: torch.dtype,
    neg_val: float = -1e4,
) -> torch.Tensor:
    """Convert `[B, S_k]` bool validity mask to `[B, 1, 1, S_k]` additive float/bf16 SDPA bias.

    Using a finite additive bias (`-1e4`, where `exp(-1e4) == 0.0` in both FP32 and BF16) triggers
    fused cuDNN / Memory-Efficient SDPA kernels on H100 (unlike bool masks on unaligned lengths)
    and guarantees zero NaN gradients even on edge-case rows.
    """
    zeros = torch.zeros((), device=key_valid_mask.device, dtype=dtype)
    negs = torch.full((), neg_val, device=key_valid_mask.device, dtype=dtype)
    return torch.where(key_valid_mask, zeros, negs)[:, None, None, :]


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 1000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 1D RoPE `(cos, sin)` buffers of shape `[1, seq_len, 1, head_dim // 2]`."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [seq_len, half]
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D RoPE to `x` of shape `[B, S, H, Dh]` (applied before transpose while contiguous)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[:, : x.shape[1], :, :].to(dtype=x.dtype)
    s = sin[:, : x.shape[1], :, :].to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class _MultiHeadAttentionSDPA(nn.Module):
    """FlashAttention / cuDNN SDPA multi-head self- or cross-attention with optional QK-RMSNorm & RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        is_cross: bool = False,
        qk_norm: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_cross = is_cross
        self.dropout = dropout

        if is_cross:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        else:
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _FastRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = _FastRMSNorm(self.head_dim) if qk_norm else nn.Identity()

        with torch.no_grad():
            self.out_proj.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_layers)))

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run fused SDPA attention.

        Supports:
          - `attn_bias`: precomputed `[B, 1|H, 1|S_q, S_k]` additive float/bf16 mask/bias (fastest!)
          - `key_valid_mask`: optional `[B, S_k]` bool tensor (converted to additive bias if `attn_bias` is None)
          - `rope_cos`, `rope_sin`: optional 1D RoPE tables for self-attention `[1, S, 1, Dh//2]`
        """
        B, S_q, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        if self.is_cross:
            assert kv is not None
            S_k = kv.shape[1]
            q = self.q_norm(self.q_proj(x).view(B, S_q, H, Dh))
            k, v = self.kv_proj(kv).view(B, S_k, 2, H, Dh).unbind(dim=2)
            k = self.k_norm(k)
        else:
            q, k, v = self.qkv_proj(x).view(B, S_q, 3, H, Dh).unbind(dim=2)
            q = self.q_norm(q)
            k = self.k_norm(k)
            if rope_cos is not None and rope_sin is not None:
                q = apply_rotary_emb(q, rope_cos, rope_sin)
                k = apply_rotary_emb(k, rope_cos, rope_sin)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = attn_bias
        if attn_mask is None and key_valid_mask is not None:
            attn_mask = build_additive_attn_mask(key_valid_mask, q.dtype)
        elif attn_mask is not None and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)

        drop_p = self.dropout if self.training else 0.0
        if S_q <= 16 and k.shape[2] <= 16 and attn_mask is None:
            # Tiny sequences (4-suit and 16-rank axial mixing): direct BF16 matmul avoids FMHA
            # 64x64 tile waste (measured 5.05 ms vs 7.16 ms EFFICIENT vs 22.86 ms FLASH on H100),
            # eliminates CUDA 16-bit gridDim.z overflow at B*13 > 65535 (MB=8192), and bypasses
            # PyTorch 2.11+cu128 sm_100 FlashAttention-2 backward Xid 31 FAULT_PDE on S=4.
            scale = 1.0 / math.sqrt(Dh)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            if drop_p > 0.0:
                weights = F.dropout(weights, p=drop_p, training=True)
            out = torch.matmul(weights, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(B, S_q, D)
        return self.out_proj(out)


def configure_h100_sdpa_for_short_seq() -> None:
    """Configure PyTorch CUDA SDPA backends for short-sequence (`S <= 64`) H100 BF16 training.

    On H100 (PyTorch 2.6+cu124), CUTLASS `EFFICIENT_ATTENTION` is 2.33x–2.79x faster than
    `FLASH_ATTENTION` at `S=32..64, Dh=64` (1.09 ms vs 2.53 ms at `B=4096, H=4, S=64`), because
    FlashAttention-2's 128x64 tiles and 4-kernel backward loop are tuned for long LLM contexts.
    Idempotent and safe no-op on CPU-only environments.
    """
    if torch.cuda.is_available():
        for fn_name, val in (
            ("enable_flash_sdp", False),
            ("enable_cudnn_sdp", True),
            ("enable_mem_efficient_sdp", True),
            ("enable_math_sdp", True),
        ):
            fn = getattr(torch.backends.cuda, fn_name, None)
            if callable(fn):
                fn(val)


class _HistoryEncoderBlock(nn.Module):
    """Pre-RMSNorm Self-Attention + SwiGLU block over chronological play sequence."""

    def __init__(self, cfg: V4TeacherConfig):
        super().__init__()
        self.norm1 = _FastRMSNorm(cfg.d_model)
        self.attn = _MultiHeadAttentionSDPA(
            cfg.d_model,
            cfg.n_heads,
            n_layers=cfg.n_hist_layers,
            is_cross=False,
            qk_norm=cfg.qk_norm,
            dropout=cfg.dropout,
        )
        self.norm2 = _FastRMSNorm(cfg.d_model)
        self.ffn = _SwiGLU(cfg.d_model, cfg.d_ff, n_layers=cfg.n_hist_layers, dropout=cfg.dropout)

    def forward(
        self,
        h: torch.Tensor,
        valid_f: torch.Tensor | None,
        attn_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), attn_bias=attn_bias)
        h = h + self.ffn(self.norm2(h))
        # Strict zeroing on padded slots prevents any residual leak from padding tokens.
        return h * valid_f if valid_f is not None else h


class _CardTransformerBlock(nn.Module):
    """Pre-RMSNorm Card Self-Attention + History Cross-Attention + SwiGLU block."""

    def __init__(self, cfg: V4TeacherConfig):
        super().__init__()
        self.norm_self = _FastRMSNorm(cfg.d_model)
        self.self_attn = _MultiHeadAttentionSDPA(
            cfg.d_model,
            cfg.n_heads,
            n_layers=cfg.n_card_layers,
            is_cross=False,
            qk_norm=cfg.qk_norm,
            dropout=cfg.dropout,
        )
        self.norm_cross_q = _FastRMSNorm(cfg.d_model)
        self.norm_cross_kv = _FastRMSNorm(cfg.d_model)
        self.cross_attn = _MultiHeadAttentionSDPA(
            cfg.d_model,
            cfg.n_heads,
            n_layers=cfg.n_card_layers,
            is_cross=True,
            qk_norm=cfg.qk_norm,
            dropout=cfg.dropout,
        )
        self.norm_ffn = _FastRMSNorm(cfg.d_model)
        self.ffn = _SwiGLU(cfg.d_model, cfg.d_ff, n_layers=cfg.n_card_layers, dropout=cfg.dropout)

    def forward(
        self,
        card_seq: torch.Tensor,
        hist_seq: torch.Tensor,
        hist_attn_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        card_seq = card_seq + self.self_attn(self.norm_self(card_seq))
        card_seq = card_seq + self.cross_attn(
            self.norm_cross_q(card_seq),
            kv=self.norm_cross_kv(hist_seq),
            attn_bias=hist_attn_bias,
        )
        card_seq = card_seq + self.ffn(self.norm_ffn(card_seq))
        return card_seq


# ---------------------------------------------------------------------------
# Teacher: PlayBeliefTransformerV4 (Baseline V4A)
# ---------------------------------------------------------------------------


class PlayBeliefTransformerV4(nn.Module):
    """H100-optimized Card-Attention + Chronological Trick-Sequence Transformer Teacher (V4A).

    Jointly predicts:
      1. `policy_logits [B, 52]` (+ legal-masked logits) directly from contextualized card tokens
         with optional tactical-feature gating.
      2. `value_logits [B, 149]` exact 5-class + 144-bucket factored hand outcome distribution.
      3. `utility_residual [B, 4]` & `utility_pred [B, 4]` via an unfrozen zero-initialized Direct
         Match-Utility Residual head (breaking the 144-bucket conditional independence ceiling).
      4. `belief_logits [B, 52, 3]` per-card opponent ownership logits with full trick-order
         awareness via card-to-history cross-attention.
      5. Optional `pass_logits [B, 52]` per-card pass score head when `cfg.with_pass_head=True`.
    """

    def __init__(self, cfg: V4TeacherConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else V4TeacherConfig()
        D = self.cfg.d_model
        self._n_global_tokens = self.cfg.n_global_tokens
        self._n_reg_tokens = self._n_global_tokens - 1

        # Constant card suit/rank & history ordinal buffers (zero per-forward allocations)
        self.register_buffer("_card_ids", torch.arange(52, dtype=torch.long), persistent=False)
        self.register_buffer("_card_suits", torch.arange(52, dtype=torch.long) // 13, persistent=False)
        self.register_buffer("_card_ranks", torch.arange(52, dtype=torch.long) % 13, persistent=False)
        self.register_buffer("_hist_ord_idx", torch.arange(self.cfg.max_history_len, dtype=torch.long), persistent=False)

        # Shared structured card identity embeddings (factorized suit + rank + exact card)
        self.suit_emb = nn.Embedding(5, D)   # 0..3 suits, 4=pad
        self.rank_emb = nn.Embedding(14, D)  # 0..12 ranks, 13=pad
        self.card_emb = nn.Embedding(53, D, padding_idx=52)

        # Per-card dynamic status embeddings (for the 52 card tokens)
        self.card_actor_emb = nn.Embedding(5, D)   # 0=unplayed, 1..4=rel seat
        self.card_trick_emb = nn.Embedding(14, D)  # 0=unplayed, 1..13=trick
        self.card_pos_emb = nn.Embedding(5, D)     # 0=unplayed, 1..4=pos
        # card_bin(7) + domain_mask(3) = 10 continuous/binary card features
        self.card_feat_proj = nn.Linear(10, D)

        # Learned global register tokens (aligns S_c = 52 + n_global_tokens to multiple of 8/16!)
        if self._n_reg_tokens > 0:
            self.card_reg_tokens = nn.Parameter(torch.randn(1, self._n_reg_tokens, D) * 0.02)
        else:
            self.card_reg_tokens = None

        # Chronological history token embeddings
        self.hist_cls_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.hist_actor_emb = nn.Embedding(5, D, padding_idx=4)   # 0..3 rel seat, 4=pad
        self.hist_trick_emb = nn.Embedding(14, D, padding_idx=13) # 0..12 trick, 13=pad
        self.hist_pos_emb = nn.Embedding(5, D, padding_idx=4)     # 0..3 pos, 4=pad
        self.hist_ord_emb = nn.Embedding(self.cfg.max_history_len, D)
        self.hist_flag_proj = nn.Linear(4, D)

        # Global state encoder -> [GLOBAL] token
        self.global_encoder = nn.Sequential(
            nn.Linear(NUM_TEACHER_GLOBAL_FEATURES, D),
            _FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        # Stage A: Chronological Trick-Sequence Encoder
        self.hist_blocks = nn.ModuleList([_HistoryEncoderBlock(self.cfg) for _ in range(self.cfg.n_hist_layers)])
        self.hist_norm_out = _FastRMSNorm(D)

        # Stage B: Card-Attention + History Cross-Attention Transformer
        self.card_blocks = nn.ModuleList([_CardTransformerBlock(self.cfg) for _ in range(self.cfg.n_card_layers)])
        self.card_norm_out = _FastRMSNorm(D)

        # Pooled state readout (global_tok + hist_cls_tok + hand_mean + unseen_mean)
        self.state_pool_proj = nn.Sequential(
            nn.Linear(4 * D, D),
            _FastRMSNorm(D),
            nn.SiLU(),
        )

        # Head 1: Policy (per-card contextual readout + optional tactical modulation)
        self.policy_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.policy_tactical_head = (
            nn.Linear(D, NUM_PLAY_TACTICAL_FEATURES) if self.cfg.use_tactical_modulation else None
        )

        # Head 2: Exact 149-dim Factored Outcome Head (5 class + 144 buckets)
        self.value_factored_head = nn.Linear(D, NUM_VALUE_LOGITS)

        # Head 3: Unfrozen Direct Match-Utility Residual Head (zero-initialized final layer)
        self.utility_res_net = nn.Sequential(
            nn.Linear(D + NUM_STUDENT_SCORE_CTX, self.cfg.utility_hidden),
            _FastRMSNorm(self.cfg.utility_hidden),
            nn.SiLU(),
            nn.Linear(self.cfg.utility_hidden, 4),
        )
        with torch.no_grad():
            self.utility_res_net[-1].weight.zero_()
            self.utility_res_net[-1].bias.zero_()

        # Head 4: Per-card Opponent Ownership / Belief Head [B, 52, 3]
        self.belief_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 3),
        )

        # Head 5 (optional): Per-card Pass Head [B, 52]
        self.pass_card_head = (
            nn.Sequential(
                nn.Linear(D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            if self.cfg.with_pass_head
            else None
        )

    def _encode_history(
        self, inp: V4TeacherInputs
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, L = inp.hist_card.shape
        dev = inp.hist_card.device

        if inp.hist_all_valid:
            # Fast unmasked path (ply-bucketed batches): ZERO padding, attn_mask=None -> pure FlashAttention-2!
            if L == 0:
                comp_dtype = self.hist_flag_proj.weight.dtype
                if torch.is_autocast_enabled():
                    comp_dtype = torch.get_autocast_dtype(dev.type)
                hist_seq = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
            else:
                safe_card = inp.hist_card.clamp(0, 51)
                safe_suit = safe_card // 13
                safe_rank = safe_card % 13
                safe_actor = inp.hist_actor.clamp(0, 3)
                safe_trick = inp.hist_trick.clamp(0, 12)
                safe_pos = inp.hist_pos.clamp(0, 3)
                ord_idx = self._hist_ord_idx[:L].unsqueeze(0)
                h_flag = self.hist_flag_proj(inp.hist_flags)
                comp_dtype = h_flag.dtype
                h_tok = (
                    self.card_emb(safe_card).to(comp_dtype)
                    + self.suit_emb(safe_suit).to(comp_dtype)
                    + self.rank_emb(safe_rank).to(comp_dtype)
                    + self.hist_actor_emb(safe_actor).to(comp_dtype)
                    + self.hist_trick_emb(safe_trick).to(comp_dtype)
                    + self.hist_pos_emb(safe_pos).to(comp_dtype)
                    + self.hist_ord_emb(ord_idx).to(comp_dtype)
                    + h_flag
                )
                cls_tok = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
                hist_seq = torch.cat([cls_tok, h_tok], dim=1)  # [B, 1 + L, D]
            for blk in self.hist_blocks:
                hist_seq = blk(hist_seq, None, None)
            hist_seq = self.hist_norm_out(hist_seq)
            return hist_seq, None

        valid = inp.hist_valid.to(dtype=torch.bool)
        # Sanitize padded indices so arbitrary garbage in padded slots has ZERO effect!
        safe_card = torch.where(valid, inp.hist_card.clamp(0, 51), 52)
        safe_suit = torch.where(valid, safe_card // 13, 4)
        safe_rank = torch.where(valid, safe_card % 13, 13)
        safe_actor = torch.where(valid, inp.hist_actor.clamp(0, 3), 4)
        safe_trick = torch.where(valid, inp.hist_trick.clamp(0, 12), 13)
        safe_pos = torch.where(valid, inp.hist_pos.clamp(0, 3), 4)

        ord_idx = self._hist_ord_idx[:L].unsqueeze(0)
        h_flag = self.hist_flag_proj(inp.hist_flags)
        comp_dtype = h_flag.dtype
        h_flag = torch.where(valid.unsqueeze(-1), h_flag, torch.zeros_like(h_flag))

        h_tok = (
            self.card_emb(safe_card).to(comp_dtype)
            + self.suit_emb(safe_suit).to(comp_dtype)
            + self.rank_emb(safe_rank).to(comp_dtype)
            + self.hist_actor_emb(safe_actor).to(comp_dtype)
            + self.hist_trick_emb(safe_trick).to(comp_dtype)
            + self.hist_pos_emb(safe_pos).to(comp_dtype)
            + self.hist_ord_emb(ord_idx).to(comp_dtype)
            + h_flag
        )
        h_tok = h_tok * valid.unsqueeze(-1).to(comp_dtype)

        cls_tok = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
        hist_seq = torch.cat([cls_tok, h_tok], dim=1)  # [B, 1 + L, D]
        cls_valid = torch.ones((B, 1), device=dev, dtype=torch.bool)
        hist_valid = torch.cat([cls_valid, valid], dim=1)  # [B, 1 + L]

        # Pad history sequence length to multiple of pad_seq_multiple (e.g. 53 -> 56 or 64)
        s_target = self.cfg.hist_seq_len(L)
        pad_tail = s_target - (1 + L)
        if pad_tail > 0:
            hist_seq = F.pad(hist_seq, (0, 0, 0, pad_tail))
            hist_valid = F.pad(hist_valid, (0, pad_tail), value=False)

        valid_f = hist_valid.unsqueeze(-1).to(comp_dtype)
        hist_attn_bias = build_additive_attn_mask(hist_valid, comp_dtype)

        for blk in self.hist_blocks:
            hist_seq = blk(hist_seq, valid_f, hist_attn_bias)
        hist_seq = self.hist_norm_out(hist_seq) * valid_f
        return hist_seq, hist_attn_bias

    def _encode_cards(self, inp: V4TeacherInputs) -> torch.Tensor:
        B = inp.card_bin.shape[0]
        card_feats = torch.cat([inp.card_bin, inp.domain_mask.to(inp.card_bin.dtype)], dim=-1)
        feat_proj = self.card_feat_proj(card_feats)
        comp_dtype = feat_proj.dtype

        base_id = (
            self.card_emb(self._card_ids).to(comp_dtype)
            + self.suit_emb(self._card_suits).to(comp_dtype)
            + self.rank_emb(self._card_ranks).to(comp_dtype)
        ).unsqueeze(0).expand(B, 52, -1)

        card_tok = (
            base_id
            + self.card_actor_emb(inp.card_played_actor.clamp(0, 4)).to(comp_dtype)
            + self.card_trick_emb(inp.card_played_trick.clamp(0, 13)).to(comp_dtype)
            + self.card_pos_emb(inp.card_played_pos.clamp(0, 4)).to(comp_dtype)
            + feat_proj
        )
        global_tok = self.global_encoder(inp.global_feats).to(comp_dtype).unsqueeze(1)  # [B, 1, D]
        if self.card_reg_tokens is not None:
            reg_toks = self.card_reg_tokens.to(comp_dtype).expand(B, -1, -1)
            return torch.cat([global_tok, reg_toks, card_tok], dim=1)  # [B, n_global + 52, D]
        return torch.cat([global_tok, card_tok], dim=1)  # [B, 53, D]

    def forward(
        self,
        inp: V4TeacherInputs,
        *,
        policy_only: bool = False,
        return_dict: bool = False,
        base_u_fn=None,
    ) -> V4ModelOutput | dict[str, torch.Tensor | None]:
        hist_seq, hist_attn_bias = self._encode_history(inp)
        card_seq = self._encode_cards(inp)

        for blk in self.card_blocks:
            card_seq = blk(card_seq, hist_seq, hist_attn_bias)
        card_seq = self.card_norm_out(card_seq)

        n_g = self._n_global_tokens
        global_tok = card_seq[:, :n_g, :].mean(dim=1)  # [B, D] (aggregates global + register tokens)
        card_toks = card_seq[:, n_g:, :]               # [B, 52, D]
        hist_cls = hist_seq[:, 0, :]                   # [B, D]

        # Masked means over own-hand cards and unseen cards give sharp hand-structure summaries
        in_hand_w = inp.card_bin[:, :, 0:1].to(card_toks.dtype)
        unseen_w = ((1.0 - inp.card_bin[:, :, 0:1]) * (1.0 - inp.card_bin[:, :, 4:5])).to(card_toks.dtype)
        hand_mean = (card_toks * in_hand_w).sum(dim=1) / in_hand_w.sum(dim=1).clamp_min(1.0)
        unseen_mean = (card_toks * unseen_w).sum(dim=1) / unseen_w.sum(dim=1).clamp_min(1.0)
        pooled = self.state_pool_proj(torch.cat([global_tok, hist_cls, hand_mean, unseen_mean], dim=-1))

        # Policy logits
        policy_logits = self.policy_card_head(card_toks).squeeze(-1)  # [B, 52]
        if self.policy_tactical_head is not None and inp.tactical_24 is not None:
            g_tac = self.policy_tactical_head(pooled)  # [B, 24]
            policy_logits = policy_logits + (inp.tactical_24.to(g_tac.dtype) * g_tac.unsqueeze(1)).sum(dim=2)
        masked_policy = mask_policy_logits(policy_logits, inp.legal_mask)

        if policy_only:
            out = V4ModelOutput(
                policy_logits=policy_logits,
                masked_policy_logits=masked_policy,
                value_logits=None,
                utility_residual=None,
                utility_pred=None,
                belief_logits=None,
                masked_belief_logits=None,
                pass_logits=None,
            )
            return out.__dict__ if return_dict else out

        # Factored 149-dim value logits
        value_logits = self.value_factored_head(pooled)

        # Unfrozen Direct Match-Utility Residual
        eff_base_u = inp.base_u
        score_ctx = inp.score_ctx.to(pooled.dtype)
        if base_u_fn is not None:
            eff_base_u = base_u_fn(value_logits.detach())
            if self.cfg.util_res_flags != 0 and eff_base_u is not None:
                score_ctx = torch.cat(
                    [eff_base_u.clamp(0.0, 1.0).to(pooled.dtype), score_ctx[:, 4:]], dim=-1
                )
        util_in = torch.cat([pooled, score_ctx], dim=-1)
        utility_residual = self.utility_res_net(util_in)
        if self.cfg.util_res_flags != 0:
            utility_residual = 2.0 * torch.tanh(utility_residual)
        utility_pred = compose_utility_residual(
            utility_residual, base_u=eff_base_u, mode=self.cfg.utility_mode
        )

        # Per-card Opponent Ownership / Belief logits [B, 52, 3]
        belief_logits = self.belief_card_head(card_toks)
        masked_belief = mask_belief_logits(belief_logits, inp.domain_mask)

        # Optional per-card Pass head [B, 52]
        pass_logits = self.pass_card_head(card_toks).squeeze(-1) if self.pass_card_head is not None else None

        out = V4ModelOutput(
            policy_logits=policy_logits,
            masked_policy_logits=masked_policy,
            value_logits=value_logits,
            utility_residual=utility_residual,
            utility_pred=utility_pred,
            belief_logits=belief_logits,
            masked_belief_logits=masked_belief,
            pass_logits=pass_logits,
        )
        return out.__dict__ if return_dict else out


# ---------------------------------------------------------------------------
# Distillation Student: PlayNetV4Student (100% IHBN INT8 Compatible)
# ---------------------------------------------------------------------------


class PlayNetV4Student(nn.Module):
    """Fast, quantization-friendly (`int8` IHBN-compatible) V4 Distillation Student.

    Architecture (11 IHBN descriptors, ONLY `OP_EMBED_BAG` + `OP_AFFINE` + `CReLU`):
      - Desc 0 (`OP_EMBED_BAG`): Canonical bag `14272 -> 256` + CReLU
      - Desc 1 (`OP_EMBED_BAG`): Trick-relation bag `2048 -> 64` + CReLU (zero-cost concat -> `320`)
      - Desc 2 (`OP_AFFINE`): `l1 (320 -> 256)` + CReLU
      - Desc 3 (`OP_AFFINE`): `l2 (256 -> 192)` + CReLU
      - Desc 4 (`OP_AFFINE`): `l3 (192 -> 128)` + CReLU (unfrozen trunk)
      - Desc 5 (`OP_AFFINE`): `policy (128 -> 52)`
      - Desc 6 (`OP_AFFINE`): `value (128 -> 149)` (5-class + 144-bucket factored head)
      - Desc 7 (`OP_AFFINE`): `policy_tactical (128 -> 24)`
      - Desc 8 (`OP_AFFINE`): `util_res_h (128 + 16 = 144 -> 64)` + CReLU
      - Desc 9 (`OP_AFFINE`): `util_res_out (64 -> 4)` (zero-initialized direct utility residual!)
      - Desc 10 (`OP_AFFINE`): `belief (128 -> 156)` (optional unified `[52, 3]` belief head)

    All hidden widths are 64-aligned for Apple Silicon NEON `sdot`, x86 AVX2, and H100 `wgmma`.
    Supports Factorized Integer-TF32 QAT (`self.qat = True`) for exact INT8 `.ihbn` parity.
    """

    def __init__(self, cfg: V4StudentConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else V4StudentConfig()
        self.qat = False

        # Desc 0: Canonical 14272-row sparse bag (row PLAY_BAG_ROWS is strictly-zero PAD)
        self.bag = nn.Embedding(PLAY_BAG_ROWS + 1, self.cfg.bag_d, padding_idx=PLAY_BAG_ROWS)
        with torch.no_grad():
            nn.init.normal_(self.bag.weight[:PLAY_BAG_ROWS], std=0.05)
            self.bag.weight[PLAY_BAG_ROWS].zero_()
        self.bag_bias = nn.Parameter(torch.zeros(self.cfg.bag_d))

        # Desc 1: Compact 2048-row Trick-Relation sparse bag (row TRICK_REL_BAG_ROWS is PAD)
        self.trick_bag = nn.Embedding(
            TRICK_REL_BAG_ROWS + 1, self.cfg.trick_bag_d, padding_idx=TRICK_REL_BAG_ROWS
        )
        with torch.no_grad():
            nn.init.normal_(self.trick_bag.weight[:TRICK_REL_BAG_ROWS], std=0.04)
            self.trick_bag.weight[TRICK_REL_BAG_ROWS].zero_()
        self.trick_bag_bias = nn.Parameter(torch.zeros(self.cfg.trick_bag_d))

        # Desc 2..4: Unfrozen 3-layer CReLU MLP trunk (320 -> 256 -> 192 -> 128)
        trunk_in = self.cfg.bag_d + self.cfg.trick_bag_d
        self.l1 = nn.Linear(trunk_in, self.cfg.h1)
        self.l2 = nn.Linear(self.cfg.h1, self.cfg.h2)
        self.l3 = nn.Linear(self.cfg.h2, self.cfg.h3)

        # Desc 5..7: Policy, 149-dim Factored Value, and Tactical Policy heads
        self.policy = nn.Linear(self.cfg.h3, 52)
        self.value = nn.Linear(self.cfg.h3, NUM_VALUE_LOGITS)
        self.policy_tactical = nn.Linear(self.cfg.h3, NUM_PLAY_TACTICAL_FEATURES)

        # Desc 8..9: Unfrozen Direct Match-Utility Residual head (zero-init output)
        self.util_res_h = nn.Linear(self.cfg.h3 + self.cfg.score_ctx_dim, self.cfg.util_hidden)
        self.util_res_out = nn.Linear(self.cfg.util_hidden, 4)
        with torch.no_grad():
            self.util_res_out.weight.zero_()
            self.util_res_out.bias.zero_()

        # Desc 10: Unified Per-Card Opponent Ownership / Belief head [52 * 3 = 156]
        self.belief = nn.Linear(self.cfg.h3, 156) if self.cfg.with_belief_head else None

        self.register_load_state_dict_post_hook(self._zero_pad_rows_hook)

    @staticmethod
    def _zero_pad_rows_hook(module: "PlayNetV4Student", _incompatible_keys) -> None:
        with torch.no_grad():
            module.bag.weight[PLAY_BAG_ROWS].zero_()
            module.trick_bag.weight[TRICK_REL_BAG_ROWS].zero_()

    def _lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        return qat_linear(x, lin.weight, lin.bias) if self.qat else F.linear(x, lin.weight, lin.bias)

    def _trick_bag_crelu(
        self,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        trick_rel_sparse: torch.Tensor | None,
    ) -> torch.Tensor:
        if trick_rel_sparse is None:
            return crelu(self.trick_bag_bias.to(dtype)).unsqueeze(0).expand(B, -1)
        if self.qat:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                wf = self.trick_bag.weight.float()
                bf = self.trick_bag_bias.float()
                max_abs = wf.abs().amax(dim=0, keepdim=True)
                scale = torch.where(max_abs > 1e-30, max_abs / 127.0, torch.ones_like(max_abs)).detach()
                scaled_w = wf / scale
                qw_int = torch.clamp(torch.round(scaled_w), -127.0, 127.0)
                qw_ste = scaled_w + (qw_int - scaled_w).detach()
                acc = F.embedding_bag(
                    trick_rel_sparse, qw_ste, mode="sum", padding_idx=TRICK_REL_BAG_ROWS
                )
                return crelu(bf + acc * scale.squeeze(0))
        acc = F.embedding_bag(
            trick_rel_sparse, self.trick_bag.weight, mode="sum", padding_idx=TRICK_REL_BAG_ROWS
        )
        return crelu(acc + self.trick_bag_bias.to(acc.dtype))

    def trunk(
        self,
        dense_208: torch.Tensor,
        sparse_106: torch.Tensor,
        trick_rel_sparse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unfrozen INT8-QAT-compatible trunk producing `[B, h3]` activations in `[0, 1]`."""
        B = dense_208.shape[0]
        if self.qat:
            h_can = qat_embed_bag_crelu(
                dense_208,
                sparse_106,
                self.bag.weight,
                self.bag_bias,
                n_bin=208,
                padding_idx=PLAY_BAG_ROWS,
            )
            h_tr = self._trick_bag_crelu(B, dense_208.device, h_can.dtype, trick_rel_sparse)
            h = torch.cat([h_can, h_tr], dim=1)
            h = crelu(qat_linear(h, self.l1.weight, self.l1.bias))
            h = crelu(qat_linear(h, self.l2.weight, self.l2.bias))
            h = crelu(qat_linear(h, self.l3.weight, self.l3.bias))
            return h

        w_bag = self.bag.weight
        h_bin = torch.mm(dense_208.to(w_bag.dtype), w_bag[:208])
        h_sp = F.embedding_bag(sparse_106, w_bag, mode="sum", padding_idx=PLAY_BAG_ROWS)
        h_can = crelu(h_bin + h_sp + self.bag_bias.to(h_sp.dtype))
        h_tr = self._trick_bag_crelu(B, dense_208.device, h_can.dtype, trick_rel_sparse)
        h = torch.cat([h_can, h_tr], dim=1)
        h = crelu(F.linear(h, self.l1.weight, self.l1.bias))
        h = crelu(F.linear(h, self.l2.weight, self.l2.bias))
        h = crelu(F.linear(h, self.l3.weight, self.l3.bias))
        return h

    def forward(
        self,
        dense_208: torch.Tensor,
        sparse_106: torch.Tensor,
        tactical_24: torch.Tensor | None = None,
        *,
        trick_rel_sparse: torch.Tensor | None = None,
        score_ctx: torch.Tensor | None = None,
        base_u: torch.Tensor | None = None,
        base_u_fn=None,
        legal_mask: torch.Tensor | None = None,
        domain_mask: torch.Tensor | None = None,
        policy_only: bool = False,
        return_dict: bool = False,
    ) -> V4ModelOutput | dict[str, torch.Tensor | None]:
        B = dense_208.shape[0]
        z = self.trunk(dense_208, sparse_106, trick_rel_sparse=trick_rel_sparse)

        pol = self._lin(z, self.policy)
        if tactical_24 is not None:
            g_tac = self._lin(z, self.policy_tactical)
            pol = pol + (tactical_24.to(g_tac.dtype) * g_tac.unsqueeze(1)).sum(dim=2)

        # Default legal mask can be read directly from dense_208[:, 156:208] if omitted!
        if legal_mask is None:
            legal_mask = dense_208[:, 156:208] > 0.5
        masked_pol = mask_policy_logits(pol, legal_mask)

        if policy_only:
            out = V4ModelOutput(
                policy_logits=pol,
                masked_policy_logits=masked_pol,
                value_logits=None,
                utility_residual=None,
                utility_pred=None,
                belief_logits=None,
                masked_belief_logits=None,
            )
            return out.__dict__ if return_dict else out

        val = self._lin(z, self.value)

        eff_base_u = base_u
        if base_u_fn is not None:
            eff_base_u = base_u_fn(val.detach())

        if score_ctx is None:
            s_ctx = torch.full(
                (B, self.cfg.score_ctx_dim), 0.5, device=z.device, dtype=z.dtype
            )
            if eff_base_u is not None and self.cfg.util_res_flags != 0:
                s_ctx = torch.cat([eff_base_u.clamp(0.0, 1.0).to(z.dtype), s_ctx[:, 4:]], dim=1)
        else:
            s_ctx = score_ctx.to(z.dtype).clamp(0.0, 1.0)
            if base_u_fn is not None and eff_base_u is not None and self.cfg.util_res_flags != 0:
                s_ctx = torch.cat([eff_base_u.clamp(0.0, 1.0).to(z.dtype), s_ctx[:, 4:]], dim=1)
        util_in = torch.cat([z, s_ctx], dim=1)
        u_h = crelu(self._lin(util_in, self.util_res_h))
        util_res = self._lin(u_h, self.util_res_out)
        if self.cfg.util_res_flags != 0:
            util_res = 2.0 * torch.tanh(util_res)
        util_pred = compose_utility_residual(util_res, base_u=eff_base_u, mode=self.cfg.utility_mode)

        belief_logits = None
        masked_belief = None
        if self.belief is not None:
            belief_logits = self._lin(z, self.belief).view(B, 52, 3)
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
        return out.__dict__ if return_dict else out

    @torch.no_grad()
    def warm_start_from_v3(self, v3_net: PlayNetGPU) -> None:
        """Warm-start canonical bag & compatible heads from a `v3` `PlayNetGPU`."""
        if v3_net.bag_d != self.cfg.bag_d:
            raise ValueError(f"v3 bag_d={v3_net.bag_d} != student bag_d={self.cfg.bag_d}")
        self.bag.weight[:PLAY_BAG_ROWS].copy_(v3_net.bag.weight[:PLAY_BAG_ROWS])
        self.bag.weight[PLAY_BAG_ROWS].zero_()
        self.bag_bias.copy_(v3_net.bag_bias)
        if v3_net.h2_dim == self.cfg.h3:
            self.policy.weight.copy_(v3_net.policy.weight)
            self.policy.bias.copy_(v3_net.policy.bias)
            self.value.weight.copy_(v3_net.value.weight)
            self.value.bias.copy_(v3_net.value.bias)
            self.policy_tactical.weight.copy_(v3_net.policy_tactical.weight)
            self.policy_tactical.bias.copy_(v3_net.policy_tactical.bias)

    def build_ihbn_v4_descriptors(self) -> list[dict]:
        """Quantize all deployable layers into IHBN INT8 descriptors (10 or 11 descriptors)."""
        def _q_emb(w: torch.Tensor, b: torch.Tensor) -> dict:
            q, s = ihbn_mod.quantize_weights(w.detach().cpu().float().numpy(), per="col")
            return {"op": ihbn_mod.OP_EMBED_BAG, "q": q, "scales": s, "biases": b.detach().cpu().float().numpy()}

        def _q_aff(lin: nn.Linear) -> dict:
            q, s = ihbn_mod.quantize_weights(lin.weight.detach().cpu().float().numpy(), per="row")
            return {"op": ihbn_mod.OP_AFFINE, "q": q, "scales": s, "biases": lin.bias.detach().cpu().float().numpy()}

        descs = [
            _q_emb(self.bag.weight[:PLAY_BAG_ROWS], self.bag_bias),
            _q_emb(self.trick_bag.weight[:TRICK_REL_BAG_ROWS], self.trick_bag_bias),
            _q_aff(self.l1),
            _q_aff(self.l2),
            _q_aff(self.l3),
            _q_aff(self.policy),
            _q_aff(self.value),
            _q_aff(self.policy_tactical),
            _q_aff(self.util_res_h),
            _q_aff(self.util_res_out),
        ]
        if self.belief is not None:
            descs.append(_q_aff(self.belief))
        return descs

    def ihbn_v4_size_bytes(self) -> int:
        """Exact byte size of the 16-byte-aligned INT8 `.ihbn` payload."""
        descs = self.build_ihbn_v4_descriptors()
        cursor = ihbn_mod.HEADER_LEN + len(descs) * ihbn_mod.DESCRIPTOR_LEN
        for d in descs:
            for blob_len in (d["q"].nbytes, d["scales"].nbytes, d["biases"].nbytes):
                cursor = (cursor + 15) & ~15
                cursor += blob_len
        return cursor


# ---------------------------------------------------------------------------
# Distillation Loss Module (Policy KL + 144-Bucket NLL + Utility MSE + Belief NLL)
# ---------------------------------------------------------------------------


@dataclass
class DistillationLossWeights:
    """Loss weighting & temperature schedule for V4 Teacher -> Student distillation."""

    w_policy_kl: float = 1.0
    w_value_nll: float = 1.0
    w_value_kl: float = 0.5
    w_utility_mse: float = 2.0
    w_belief_nll: float = 0.5
    w_belief_kl: float = 0.25
    policy_temp: float = 1.0
    value_temp: float = 1.0
    belief_temp: float = 1.0
    util_teacher_blend: float = 0.5  # blend between ground-truth U01 & teacher U01 when both present


class DistillationLossV4(nn.Module):
    """Joint multi-head distillation loss for `PlayBeliefTransformerV4 -> PlayNetV4Student`.

    Combines:
      1. **Masked Policy KL (`policy_kl`):** Temperature-scaled `KL(p_T || p_S) * T^2` over legal moves.
      2. **144-Bucket Factored Value NLL + KL (`value_nll`, `value_kl`):** Exact 149-dim factored hand
         outcome NLL via `ValueLossGPU` (when ground-truth outcome targets are provided) + soft
         Teacher->Student KL across the 5-class & 144-bucket distributions.
      3. **Direct Match-Utility MSE (`utility_mse`):** 4-seat MSE on composed direct utilities
         against ground-truth U01 and/or Teacher predicted U01 (supports per-sample leaf weights).
      4. **Domain-Masked Belief NLL + KL (`belief_nll`, `belief_kl`):** Per-card opponent ownership
         cross-entropy (ground truth) + soft Teacher->Student KL restricted to uncertain unseen cards.
    """

    def __init__(self, weights: DistillationLossWeights | None = None):
        super().__init__()
        self.weights = weights if weights is not None else DistillationLossWeights()
        self.value_loss_gpu = ValueLossGPU()

    @staticmethod
    def masked_kl_divergence(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        valid_mask: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Safe per-row `KL(softmax(T/tau) || softmax(S/tau)) * tau^2` over `valid_mask` entries.

        Rows with <= 1 valid entry contribute exact 0.0 (zero NaN risk on forced single-legal turns).
        """
        t_f = teacher_logits.detach().float() / temperature
        s_f = student_logits.float() / temperature
        mask = valid_mask.to(dtype=torch.bool, device=s_f.device)
        n_valid = mask.sum(dim=-1)
        active = n_valid >= 2
        safe_mask = torch.where(active.unsqueeze(-1), mask, torch.ones_like(mask))

        t_m = t_f.masked_fill(~safe_mask, -1e9)
        s_m = s_f.masked_fill(~safe_mask, -1e9)
        log_p_t = F.log_softmax(t_m, dim=-1)
        log_p_s = F.log_softmax(s_m, dim=-1)
        p_t = log_p_t.exp() * safe_mask.float()
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (temperature * temperature)
        return torch.where(active, kl, torch.zeros_like(kl))

    def forward(
        self,
        student_out: V4ModelOutput,
        teacher_out: V4ModelOutput,
        legal_mask: torch.Tensor,
        *,
        domain_mask: torch.Tensor | None = None,
        # Optional ground-truth supervision targets:
        outcome_ctx: dict[str, torch.Tensor] | None = None,
        target_hearts: torch.Tensor | None = None,
        target_queen: torch.Tensor | None = None,
        target_u01: torch.Tensor | None = None,
        target_owner: torch.Tensor | None = None,  # [B, 52] in {0,1,2}, -1 for ignored
        sample_weight: torch.Tensor | None = None,  # [B] optional (e.g. 3x leaf weight)
    ) -> dict[str, torch.Tensor]:
        w = self.weights
        B = student_out.policy_logits.shape[0]
        dev = student_out.policy_logits.device
        zero = student_out.policy_logits.new_zeros((), dtype=torch.float32)

        if sample_weight is None:
            sw = torch.ones((B,), device=dev, dtype=torch.float32)
        else:
            sw = sample_weight.float().to(dev)
        sw_norm = sw / sw.mean().clamp_min(1e-8)

        # 1. Policy KL over legal moves
        pol_kl_row = self.masked_kl_divergence(
            student_out.policy_logits,
            teacher_out.policy_logits,
            legal_mask,
            temperature=w.policy_temp,
        )
        loss_policy_kl = (pol_kl_row * sw_norm).mean()

        # 2. 144-Bucket Factored Value NLL (exact ground truth) + Value KL (teacher soft targets)
        loss_value_nll = zero
        loss_value_kl = zero
        if student_out.value_logits is not None:
            if outcome_ctx is not None and target_hearts is not None and target_queen is not None:
                nll_row = self.value_loss_gpu(
                    student_out.value_logits,
                    outcome_ctx["h"],
                    outcome_ctx["table_hearts"],
                    outcome_ctx["candidate_w"],
                    outcome_ctx["queen_completed"],
                    outcome_ctx["queen_bundled"],
                    target_hearts,
                    target_queen,
                )
                loss_value_nll = (nll_row * sw_norm).mean()
            if teacher_out.value_logits is not None:
                cls_mask = torch.ones((B, 5), device=dev, dtype=torch.bool)
                comp_mask = torch.ones((B, 144), device=dev, dtype=torch.bool)
                kl_cls = self.masked_kl_divergence(
                    student_out.value_logits[:, :5],
                    teacher_out.value_logits[:, :5],
                    cls_mask,
                    temperature=w.value_temp,
                )
                kl_comp = self.masked_kl_divergence(
                    student_out.value_logits[:, 5:],
                    teacher_out.value_logits[:, 5:],
                    comp_mask,
                    temperature=w.value_temp,
                )
                loss_value_kl = ((kl_cls + kl_comp) * sw_norm).mean()

        # 3. Direct Match-Utility MSE
        loss_util_mse = zero
        if student_out.utility_pred is not None:
            s_u = student_out.utility_pred.float()
            t_u = teacher_out.utility_pred.detach().float() if teacher_out.utility_pred is not None else None
            if target_u01 is not None and t_u is not None:
                gt_u = target_u01.float().to(dev)
                u_target = (1.0 - w.util_teacher_blend) * gt_u + w.util_teacher_blend * t_u
                mse_row = (s_u - u_target).square().mean(dim=-1)
                loss_util_mse = (mse_row * sw_norm).mean()
            elif target_u01 is not None:
                mse_row = (s_u - target_u01.float().to(dev)).square().mean(dim=-1)
                loss_util_mse = (mse_row * sw_norm).mean()
            elif t_u is not None:
                mse_row = (s_u - t_u).square().mean(dim=-1)
                loss_util_mse = (mse_row * sw_norm).mean()

        # 4. Per-Card Belief NLL (ground truth) + Belief KL (teacher soft beliefs)
        loss_belief_nll = zero
        loss_belief_kl = zero
        if student_out.belief_logits is not None:
            s_bel = student_out.belief_logits.float()  # [B, 52, 3]
            if domain_mask is not None:
                dom = domain_mask.to(dtype=torch.bool, device=dev)
            else:
                dom = torch.ones((B, 52, 3), device=dev, dtype=torch.bool)
            uncertain = dom.sum(dim=-1) >= 2  # [B, 52]

            if target_owner is not None:
                tgt = target_owner.long().to(dev)  # [B, 52], -1 = ignore
                valid_card = uncertain & (tgt >= 0) & (tgt < 3)
                # Also verify target is inside domain mask
                safe_tgt = tgt.clamp(0, 2)
                s_masked = mask_belief_logits(s_bel, dom)
                ce_all = F.cross_entropy(
                    s_masked.reshape(-1, 3), safe_tgt.reshape(-1), reduction="none"
                ).view(B, 52)
                card_w = valid_card.float() * sw_norm.unsqueeze(1)
                denom = card_w.sum().clamp_min(1.0)
                loss_belief_nll = (ce_all * card_w).sum() / denom

            if teacher_out.belief_logits is not None:
                kl_cards = self.masked_kl_divergence(
                    s_bel, teacher_out.belief_logits, dom, temperature=w.belief_temp
                )  # [B, 52]
                card_w = uncertain.float() * sw_norm.unsqueeze(1)
                denom = card_w.sum().clamp_min(1.0)
                loss_belief_kl = (kl_cards * card_w).sum() / denom

        total = (
            w.w_policy_kl * loss_policy_kl
            + w.w_value_nll * loss_value_nll
            + w.w_value_kl * loss_value_kl
            + w.w_utility_mse * loss_util_mse
            + w.w_belief_nll * loss_belief_nll
            + w.w_belief_kl * loss_belief_kl
        )
        return {
            "total": total,
            "policy_kl": loss_policy_kl,
            "value_nll": loss_value_nll,
            "value_kl": loss_value_kl,
            "utility_mse": loss_util_mse,
            "belief_nll": loss_belief_nll,
            "belief_kl": loss_belief_kl,
        }


# ---------------------------------------------------------------------------
# Feature Extraction Bridge (`GPUHeartsState` -> V4 Teacher & V4 Student)
# ---------------------------------------------------------------------------


def extract_v4_teacher_inputs_from_state(
    state: GPUHeartsState,
    *,
    seat: torch.Tensor | None = None,
    legal_mask: torch.Tensor | None = None,
    tactical_24: torch.Tensor | None = None,
    base_u: torch.Tensor | None = None,
    out_known: bool | torch.Tensor = True,
    in_known: bool | torch.Tensor = True,
    max_history_len: int = 52,
    v13_mode: bool = False,
) -> tuple[V4TeacherInputs, torch.Tensor]:
    """Extract lossless `V4TeacherInputs` AND Student `trick_rel_sparse [B, L_rel]` from `GPUHeartsState`.

    Zero CPU-GPU synchronizations: runs completely vectorized on CPU, MPS, or H100 CUDA.
    Returns `(teacher_inputs, trick_rel_sparse)`.
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor if seat is None else seat
    b_idx = state.b_idx
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3  # [B, 4]

    my_hand = state.hands[b_idx, my]  # [B, 52] bool
    if legal_mask is None:
        from gpu_env import _legal_mask_from_hand

        legal_mask = (
            _legal_mask_from_hand(
                my_hand,
                state.hearts_broken,
                state.cur_lead_suit,
                state.trick_len == 0,
                state.trick_idx == 0,
                tb,
                state.qs_breaks_hearts,
            )
            if seat is None
            else torch.zeros_like(my_hand)
        )

    if isinstance(out_known, torch.Tensor):
        out_k_mask = out_known.to(device=dev, dtype=torch.bool).view(B, 1)
        my_out = state.out_cards[b_idx, my] & out_k_mask
        out_k_feat = out_k_mask.float()
        has_out_known = True
    else:
        my_out = state.out_cards[b_idx, my] if out_known else torch.zeros_like(my_hand)
        out_k_feat = torch.full((B, 1), 1.0 if out_known else 0.0, device=dev)
        has_out_known = bool(out_known)

    if isinstance(in_known, torch.Tensor):
        in_k_mask = in_known.to(device=dev, dtype=torch.bool).view(B, 1)
        my_in = state.in_cards[b_idx, my] & in_k_mask
        in_k_feat = in_k_mask.float()
    else:
        my_in = state.in_cards[b_idx, my] if in_known else torch.zeros_like(my_hand)
        in_k_feat = torch.full((B, 1), 1.0 if in_known else 0.0, device=dev)

    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))  # [B, 4, 4]
    pen_rel = state.penalty_only.gather(1, abs_of_rel)                        # [B, 4]
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel)                       # [B, 4]
    hpts_rel = state.hand_points.gather(1, abs_of_rel)                        # [B, 4]
    scores_rel = state.match_scores.gather(1, abs_of_rel)                     # [B, 4]

    played_bool = state.played_bool                                           # [B, 52]
    unseen = (~my_hand) & (~played_bool)

    # Exact 3-bit opponent domain mask [B, 52, 3]
    base_ok = (hsizes_rel[:, 1:, None] > 0) & (~voids_rel[:, 1:, :])          # [B, 3, 4]
    nonpen_ok = base_ok & (~pen_rel[:, 1:, None])                             # [B, 3, 4]
    suit_ok = torch.cat([nonpen_ok[:, :, :3], base_ok[:, :, 3:4]], dim=2)     # [B, 3, 4]
    card_ok = suit_ok[:, :, :, None].expand(B, 3, 4, 13).reshape(B, 3, 52).transpose(1, 2)  # [B, 52, 3]
    # Q♠ is a penalty card -> allowed for penalty-only seats
    qs_ok = base_ok[:, :, 2].unsqueeze(1)                                     # [B, 1, 3]
    card_ok = torch.where(tb.is_qs.view(1, 52, 1), qs_ok, card_ok)
    domain_mask = card_ok & unseen.unsqueeze(-1)
    if has_out_known:
        recip = tb.recip_rel_of_dir[state.pass_dir]                           # [B] in {1,2,3,-1}
        known_out = unseen & my_out & (recip[:, None] > 0)                    # [B, 52]
        out_oh = F.one_hot((recip - 1).clamp(0, 2), num_classes=3).bool()     # [B, 3]
        domain_mask = torch.where(known_out.unsqueeze(-1), out_oh.unsqueeze(1), domain_mask)

    # Reconstruct exact chronological sequence [B, L] from played_ord (1..step_idx)
    L_cur = int(state.step_idx)
    L_pad = max_history_len
    ord_long = state.played_ord.long()                                        # [B, 52] 0 or 1..L_cur
    rel_actor_card = (state.played_actor.long() - my[:, None]) & 3            # [B, 52]

    hist_card = torch.full((B, L_pad), 52, device=dev, dtype=torch.long)
    hist_actor = torch.full((B, L_pad), 4, device=dev, dtype=torch.long)
    hist_trick = torch.full((B, L_pad), 13, device=dev, dtype=torch.long)
    hist_pos = torch.full((B, L_pad), 4, device=dev, dtype=torch.long)
    hist_flags = torch.zeros((B, L_pad, 4), device=dev, dtype=torch.float32)
    hist_valid = torch.zeros((B, L_pad), device=dev, dtype=torch.bool)

    if L_cur > 0:
        # Scatter each played card into its exact chronological slot (ord - 1)
        pos_slot = (ord_long - 1).clamp(0, L_pad - 1)
        # Only played cards scatter; unplayed cards do not overwrite valid slots because we
        # build scatter buffers of size L_pad + 1 and route unplayed cards to sentinel slot L_pad.
        sentinel = L_pad
        dst = torch.where(played_bool, pos_slot, sentinel)
        buf_card = torch.full((B, L_pad + 1), 52, device=dev, dtype=torch.long)
        buf_actor = torch.full((B, L_pad + 1), 4, device=dev, dtype=torch.long)
        buf_card.scatter_(1, dst, tb.arange52.unsqueeze(0).expand(B, 52))
        buf_actor.scatter_(1, dst, rel_actor_card)
        hist_card = buf_card[:, :L_pad]
        hist_actor = buf_actor[:, :L_pad]

        slots = torch.arange(L_pad, device=dev, dtype=torch.long)
        valid_1d = slots < L_cur
        hist_valid = valid_1d.unsqueeze(0).expand(B, L_pad)
        hist_trick = torch.where(hist_valid, (slots // 4).unsqueeze(0).expand(B, L_pad), 13)
        hist_pos = torch.where(hist_valid, (slots % 4).unsqueeze(0).expand(B, L_pad), 4)

        # Compute intra-trick causal signals: lead_suit, followed_suit, took_lead, trick_pts, is_cur_trick
        n_tricks_touched = (L_cur + 3) // 4
        lead_slots = (slots // 4) * 4                                         # [L_pad]
        lead_cards = hist_card[:, lead_slots].clamp(0, 51)                    # [B, L_pad]
        lead_suit = lead_cards // 13
        play_suit = hist_card.clamp(0, 51) // 13
        play_rank = hist_card.clamp(0, 51) % 13
        followed = (play_suit == lead_suit) & hist_valid

        # Intra-trick running max rank among suit-followers (vectorized over 13x4 blocks!)
        eff_rank = torch.where(followed, play_rank, -1).view(B, 13, 4)        # [B, 13, 4]
        prev_max = torch.cat(
            [torch.full((B, 13, 1), -2, device=dev, dtype=torch.long), eff_rank.cummax(dim=2).values[:, :, :-1]],
            dim=2,
        )
        took_lead = ((eff_rank > prev_max) & (eff_rank >= 0)).view(B, 52) & hist_valid

        # Cumulative points within each trick
        pts_card = torch.where(hist_valid, tb.card_points[hist_card.clamp(0, 51)], 0).view(B, 13, 4)
        trick_pts_cum = pts_card.cumsum(dim=2).view(B, 52).float() / 16.0
        cur_trick_mask = hist_valid & (hist_trick == (L_cur // 4))

        hist_flags = torch.stack(
            [followed.float(), took_lead.float(), trick_pts_cum, cur_trick_mask.float()], dim=-1
        )
        _ = n_tricks_touched

    # Per-card dynamic fields
    card_played_actor = torch.where(played_bool, rel_actor_card + 1, 0)
    card_played_trick = torch.where(played_bool, ((ord_long - 1).clamp_min(0) // 4) + 1, 0)
    card_played_pos = torch.where(played_bool, ((ord_long - 1).clamp_min(0) % 4) + 1, 0)

    in_cur_trick = torch.zeros((B, 52), device=dev, dtype=torch.bool)
    is_cur_winner = torch.zeros((B, 52), device=dev, dtype=torch.bool)
    if state.trick_len > 0:
        for p in range(state.trick_len):
            c_p = state.cur_trick_cards[:, p].clamp(0, 51)
            in_cur_trick[b_idx, c_p] = True
            win_is_p = ((state.current_leader + p) & 3) == state.cur_trick_winner
            is_cur_winner[b_idx, c_p] |= win_is_p

    card_bin = torch.stack(
        [
            my_hand.float(),
            my_out.float(),
            my_in.float(),
            legal_mask.float(),
            played_bool.float(),
            in_cur_trick.float(),
            is_cur_winner.float(),
        ],
        dim=-1,
    )

    # Smooth 66-dim Global Context vector
    if isinstance(state.target_score, torch.Tensor):
        tgt_t = state.target_score.to(device=dev, dtype=torch.float32).view(B, 1)
    else:
        tgt_t = torch.full((B, 1), float(state.target_score), device=dev, dtype=torch.float32)
    s_f = scores_rel.float()
    gap = (tgt_t - s_f) / 25.0
    gap_feat = gap.clamp(-1.0, 4.0) if v13_mode else (gap - gap.mean(dim=1, keepdim=True))
    rel_s = (s_f - s_f.mean(dim=1, keepdim=True)) / 25.0
    my_suit_cnt = my_hand.view(B, 4, 13).sum(dim=2).float() / 13.0

    cur_leader_rel = (state.current_leader - my) & 3
    open_leader_rel = (state.opening_leader - my) & 3
    cur_win_rel = (
        torch.full((B,), 4, device=dev, dtype=torch.long)
        if state.trick_len == 0
        else ((state.cur_trick_winner - my) & 3)
    )
    cur_pts = (
        torch.zeros((B, 1), device=dev, dtype=torch.float32)
        if state.trick_len == 0
        else (state.cur_trick_pts.float().unsqueeze(1) / 16.0)
    )

    global_feats = torch.cat(
        [
            s_f / tgt_t.clamp_min(1.0),                                          # 4
            rel_s,                                                               # 4
            gap_feat,                                                            # 4 (v12: rel_gap; v13: abs_gap)
            tgt_t / 100.0,                                                       # 1
            voids_rel.reshape(B, 16).float(),                                    # 16
            pen_rel.float(),                                                     # 4
            hsizes_rel.float() / 13.0,                                           # 4
            hpts_rel.float() / 26.0,                                             # 4
            my_suit_cnt,                                                         # 4
            F.one_hot(state.pass_dir.clamp(0, 3), 4).float(),                    # 4
            F.one_hot(torch.full((B,), min(max(state.rules_id, 0), 3), device=dev, dtype=torch.long), 4).float(),  # 4
            torch.full((B, 1), state.trick_idx / 12.0, device=dev),              # 1
            torch.full((B, 1), state.trick_len / 3.0, device=dev),               # 1
            state.hearts_broken.float().unsqueeze(1),                            # 1
            out_k_feat,                                                          # 1
            in_k_feat,                                                           # 1
            F.one_hot(cur_leader_rel, 4).float(),                                # 4
            F.one_hot(open_leader_rel, 4).float(),                               # 4 (total = 66!)
        ],
        dim=1,
    )
    # Note: cur_win_rel & cur_pts are already encoded explicitly in card_bin[:, :, 5..6] and hist_flags[:, :, 2..3]
    _ = cur_win_rel, cur_pts

    qs_live = ~played_bool[:, QS_INDEX]
    score_ctx = build_student_score_ctx(
        scores_rel,
        state.target_score,
        state.trick_idx,
        state.trick_len,
        state.hearts_broken,
        qs_live,
        base_u=base_u,
        v13_mode=v13_mode,
    )

    # Compact Student trick-relation sparse indices [B, L_rel] (padded with TRICK_REL_BAG_ROWS)
    trick_rel_sparse = extract_trick_rel_sparse_from_history(
        hist_card,
        hist_actor,
        hist_trick,
        hist_pos,
        hist_flags,
        hist_valid,
        passed_out_mask=my_out,
        passed_in_mask=my_in,
    )

    teacher_inp = V4TeacherInputs(
        card_bin=card_bin,
        domain_mask=domain_mask,
        card_played_actor=card_played_actor,
        card_played_trick=card_played_trick,
        card_played_pos=card_played_pos,
        hist_card=hist_card,
        hist_actor=hist_actor,
        hist_trick=hist_trick,
        hist_pos=hist_pos,
        hist_flags=hist_flags,
        hist_valid=hist_valid,
        global_feats=global_feats,
        score_ctx=score_ctx,
        legal_mask=legal_mask,
        tactical_24=tactical_24,
        base_u=base_u,
    )
    return teacher_inp, trick_rel_sparse


def extract_trick_rel_sparse_from_history(
    hist_card: torch.Tensor,
    hist_actor: torch.Tensor,
    hist_trick: torch.Tensor,
    hist_pos: torch.Tensor,
    hist_flags: torch.Tensor,
    hist_valid: torch.Tensor,
    *,
    passed_out_mask: torch.Tensor | None = None,
    passed_in_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build compact relational trick-event bag indices in `[0, 2048)` (+ `2048` PAD).

    Bit-exact mirror of `trick_rel_sparse_indices_buf` in `src/ml/obs.rs`:
      - `[0..512)`:     per-play `(rel_actor[4], lead_suit[4], play_suit[4], trick_pos[4], followed[2])`
      - `[512..1024)`:  per-play `(rel_actor[4], trick_bucket[4], suit[4], rank_bucket[4], is_slough[2])`
      - `[1024..1280)`: completed trick `(trick_bucket[4], winner_rel[4], pts_bucket[4], lead_suit[4])`
      - `[1280..1408)`: off-suit sloughs `(rel_actor[4], sloughed_suit[4], sloughed_tier[4], is_qs[2])`
      - `[1408..1536)`: current in-progress trick `(rel_actor[4], cur_trick_pos[4], role[6])`
      - `[1536..1600)`: passed-out (dir=0) / passed-in (dir=1) played cards `(dir[2], actor[4], suit[4], is_high[2])`
    """
    B, L = hist_card.shape
    dev = hist_card.device
    if L == 0:
        return torch.full((B, 1), TRICK_REL_BAG_ROWS, device=dev, dtype=torch.long)

    valid = hist_valid.bool()
    safe_card = hist_card.clamp(0, 51)
    safe_actor = hist_actor.clamp(0, 3)
    safe_trick = hist_trick.clamp(0, 12)
    safe_pos = hist_pos.clamp(0, 3)

    slots = torch.arange(L, device=dev, dtype=torch.long)
    lead_slots = (slots // 4) * 4
    lead_valid = valid & valid[:, lead_slots]
    lead_suit = hist_card[:, lead_slots].clamp(0, 51) // 13
    play_suit = safe_card // 13
    play_rank = safe_card % 13

    followed = (play_suit == lead_suit).long()
    is_slough = 1 - followed
    trick_bucket = (safe_trick * 4) // 13       # 0..3 (opening / early / mid / endgame)
    rank_bucket = (play_rank * 4) // 13         # 0..3 (low / mid-low / mid-high / high)

    tok_a = (((safe_actor * 4 + lead_suit) * 4 + play_suit) * 4 + safe_pos) * 2 + followed
    tok_b = 512 + (((safe_actor * 4 + trick_bucket) * 4 + play_suit) * 4 + rank_bucket) * 2 + is_slough

    # [1280..1408): off-suit sloughs
    sloughed_tier = torch.where(
        play_rank <= 3,
        0,
        torch.where(play_rank <= 7, 1, torch.where(play_rank <= 10, 2, 3)),
    )
    is_qs_slough = (safe_card == QS_INDEX).long()
    tok_slough = 1280 + (((safe_actor * 4 + play_suit) * 4 + sloughed_tier) * 2 + is_qs_slough)

    tok_a = torch.where(lead_valid, tok_a, TRICK_REL_BAG_ROWS)
    tok_b = torch.where(lead_valid, tok_b, TRICK_REL_BAG_ROWS)
    tok_slough = torch.where(lead_valid & (is_slough == 1), tok_slough, TRICK_REL_BAG_ROWS)

    # [1024..1280): completed tricks & [1408..1536): current in-progress trick order
    rem = L % 4
    if rem != 0:
        pad_n = 4 - rem
        c4 = F.pad(safe_card, (0, pad_n), value=0)
        a4 = F.pad(safe_actor, (0, pad_n), value=0)
        v4 = F.pad(valid, (0, pad_n), value=False)
    else:
        c4, a4, v4 = safe_card, safe_actor, valid
    n_tricks = c4.shape[1] // 4
    c4 = c4.view(B, n_tricks, 4)
    a4 = a4.view(B, n_tricks, 4)
    v4 = v4.view(B, n_tricks, 4)

    t_cnt = v4.sum(dim=2)                                       # [B, n_tricks]
    lead_suit_t = c4[:, :, 0] // 13                             # [B, n_tricks]
    s4 = c4 // 13
    r4 = c4 % 13
    follows4 = v4 & (s4 == lead_suit_t.unsqueeze(2))
    eff_r4 = torch.where(follows4, r4, -1)
    win_pos = eff_r4.argmax(dim=2)                              # [B, n_tricks]
    winner_rel = a4.gather(2, win_pos.unsqueeze(2)).squeeze(2)  # [B, n_tricks]
    pts4 = torch.where(v4, (s4 == 3).long() + (c4 == QS_INDEX).long() * 13, 0).sum(dim=2)
    pts_bucket = torch.where(
        pts4 == 0, 0, torch.where(pts4 <= 2, 1, torch.where(pts4 <= 4, 2, 3))
    )
    trick_idx_t = torch.arange(n_tricks, device=dev, dtype=torch.long).unsqueeze(0)
    t_bucket = (trick_idx_t * 4) // 13
    is_done = (t_cnt == 4) & v4[:, :, 0]
    tok_done = torch.where(
        is_done,
        1024 + (((t_bucket * 4 + winner_rel) * 4 + pts_bucket) * 4 + lead_suit_t),
        TRICK_REL_BAG_ROWS,
    )

    is_inprog = (t_cnt >= 1) & (t_cnt < 4) & v4[:, :, 0]
    pos_3 = torch.arange(3, device=dev, dtype=torch.long).view(1, 1, 3)
    s3 = s4[:, :, :3]
    c3 = c4[:, :, :3]
    a3 = a4[:, :, :3]
    is_win_3 = pos_3 == win_pos.unsqueeze(2)
    role_3 = torch.where(
        pos_3 == 0,
        0,
        torch.where(
            s3 == lead_suit_t.unsqueeze(2),
            torch.where(is_win_3, 1, 2),
            torch.where(c3 == QS_INDEX, 3, torch.where(s3 == 3, 4, 5)),
        ),
    )
    cur_valid = is_inprog.unsqueeze(2) & v4[:, :, :3]
    tok_cur = torch.where(
        cur_valid,
        1408 + ((a3 * 4 + pos_3) * 6 + role_3),
        TRICK_REL_BAG_ROWS,
    ).reshape(B, n_tricks * 3)

    # [1536..1600): passed-out (dir=0) / passed-in (dir=1) played cards
    is_high = ((play_rank >= 9) | (safe_card == QS_INDEX)).long()
    parts = [tok_a, tok_b, tok_slough, tok_done, tok_cur]
    if passed_out_mask is not None:
        played_out = valid & passed_out_mask.bool().gather(1, safe_card)
        tok_pout = torch.where(
            played_out,
            1536 + (((0 * 4 + safe_actor) * 4 + play_suit) * 2 + is_high),
            TRICK_REL_BAG_ROWS,
        )
        parts.append(tok_pout)
    if passed_in_mask is not None:
        played_in = valid & passed_in_mask.bool().gather(1, safe_card)
        tok_pin = torch.where(
            played_in,
            1536 + (((1 * 4 + safe_actor) * 4 + play_suit) * 2 + is_high),
            TRICK_REL_BAG_ROWS,
        )
        parts.append(tok_pin)

    return torch.cat(parts, dim=1)


# ---------------------------------------------------------------------------
# Parameter, FLOPs, Latency & H100 Throughput Analysis
# ---------------------------------------------------------------------------


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    """Exact scalar parameter count."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def estimate_teacher_flops(cfg: V4TeacherConfig, hist_len: int = 52) -> dict[str, float]:
    """Exact theoretical forward FLOPs (2 * MACs) per position for `PlayBeliefTransformerV4`.

    `hist_len=52` matches the default fixed-shape `[B, 52]` history tensor (padded to `cfg.hist_seq_len(52)`).
    Pass a smaller `hist_len` only when evaluating sliced short-history batches.
    """
    D = cfg.d_model
    F_dim = cfg.d_ff
    S_h = cfg.hist_seq_len(hist_len)
    S_c = cfg.card_seq_len

    # Linear projections: 2 * in * out * tokens
    # Attention QK^T + AV: 4 * S_q * S_k * D
    hist_attn = cfg.n_hist_layers * (2 * S_h * (4 * D * D) + 4 * S_h * S_h * D)
    hist_ffn = cfg.n_hist_layers * (2 * S_h * (3 * D * F_dim))

    card_self = cfg.n_card_layers * (2 * S_c * (4 * D * D) + 4 * S_c * S_c * D)
    card_cross = cfg.n_card_layers * (2 * S_c * (2 * D * D) + 2 * S_h * (2 * D * D) + 4 * S_c * S_h * D)
    card_ffn = cfg.n_card_layers * (2 * S_c * (3 * D * F_dim))

    # Encoders & heads
    enc_flops = (
        2 * 52 * (10 * D)
        + 2 * hist_len * (4 * D)
        + 2 * (NUM_TEACHER_GLOBAL_FEATURES * D + D * D)
        + 2 * (4 * D * D)
    )
    head_flops = (
        2 * 52 * (D * (D // 2) + (D // 2) * 1)       # policy_card_head
        + 2 * (D * NUM_VALUE_LOGITS)                  # value_factored_head
        + 2 * ((D + NUM_STUDENT_SCORE_CTX) * cfg.utility_hidden + cfg.utility_hidden * 4)
        + 2 * 52 * (D * (D // 2) + (D // 2) * 3)     # belief_card_head
        + (2 * 52 * (D * (D // 2) + (D // 2) * 1) if cfg.with_pass_head else 0)
    )
    fwd_flops = float(hist_attn + hist_ffn + card_self + card_cross + card_ffn + enc_flops + head_flops)
    train_flops = 3.0 * fwd_flops  # forward + backward (activation + weight grads)

    h100_peak_bf16 = 989e12
    return {
        "hist_len": float(hist_len),
        "S_c": float(S_c),
        "S_h": float(S_h),
        "fwd_mflops": fwd_flops / 1e6,
        "train_mflops": train_flops / 1e6,
        "h100_fwd_pos_per_sec_35pct_mfu": (0.35 * h100_peak_bf16) / fwd_flops,
        "h100_train_pos_per_sec_35pct_mfu": (0.35 * h100_peak_bf16) / train_flops,
        "h100_train_pos_per_sec_25pct_mfu": (0.25 * h100_peak_bf16) / train_flops,
    }


def estimate_student_budget(cfg: V4StudentConfig) -> dict[str, float]:
    """Exact INT8 MACs, FLOPs, weight size, and CPU latency budget for `PlayNetV4Student`."""
    trunk_in = cfg.bag_d + cfg.trick_bag_d
    # Average active bag lookups: ~106 canonical + ~52 trick-relation tokens
    bag_adds = 106 * cfg.bag_d + 52 * cfg.trick_bag_d

    macs_trunk = trunk_in * cfg.h1 + cfg.h1 * cfg.h2 + cfg.h2 * cfg.h3
    macs_policy = cfg.h3 * 52 + cfg.h3 * NUM_PLAY_TACTICAL_FEATURES
    macs_value = cfg.h3 * NUM_VALUE_LOGITS
    macs_util = (cfg.h3 + cfg.score_ctx_dim) * cfg.util_hidden + cfg.util_hidden * 4
    macs_belief = cfg.h3 * 156 if cfg.with_belief_head else 0

    macs_policy_only = macs_trunk + macs_policy
    macs_full = macs_trunk + macs_policy + macs_value + macs_util + macs_belief

    # Conservative single-core throughput estimates for Rust INT8 kernels (`src/ml/ihbn.rs`):
    # - Apple Silicon NEON `sdot`: ~15-25 G-INT8-MAC/s effective (memory/loop overhead included)
    # - x86_64 AVX2 `vpmaddwd`: ~8-14 G-INT8-MAC/s effective
    neon_mac_per_s = 15e9
    avx2_mac_per_s = 8e9
    overhead_ms = 0.008  # sparse index loop + CReLU quantization + softmax overhead (~8 us)

    return {
        "bag_i32_adds": float(bag_adds),
        "macs_policy_only": float(macs_policy_only),
        "macs_full": float(macs_full),
        "flops_full_k": float(2 * macs_full + bag_adds) / 1e3,
        "est_rust_neon_ms": overhead_ms + (macs_full / neon_mac_per_s) * 1e3,
        "est_rust_avx2_ms": overhead_ms + (macs_full / avx2_mac_per_s) * 1e3,
        "target_budget_ms": 1.5,
    }
