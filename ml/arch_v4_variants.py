"""IronHeart V4/V5 Challenger Neural Architectures (`V4B` & `V4C`) + Unified Factory.

All 3 architectures share the EXACT same zero-leakage public-observation input contract
(`V4TeacherInputs`) and unified multi-head output contract (`V4ModelOutput`: Policy 52-way,
149-dim Factored Value, Unfrozen Direct Match-Utility Residual, Joint Exact-DP Belief [52, 3],
and optional Pass head [52]), and are H100 BF16 Tensor-Core, `torch.compile`, and DDP ready:

  - **Baseline `V4A` (`PlayBeliefTransformerV4` in `arch_v4_transformer.py`):**
    Card-Set Transformer (52 card + global/register tokens) with one-way cross-attention to a
    separate chronological play-history encoder.
  - **Challenger `V4B` (`CardActionCrossTransformer`):**
    True Bidirectional Dual-Stream Co-Attention Transformer over 52 Card tokens and up to 52
    Chronological Trick/Play Action tokens (with explicit lead-suit & 6-way tactical play-role
    embeddings + 1D RoPE along exact play order + SwiGLU + QK-RMSNorm). Both streams cross-attend
    to each other at every layer so action interpretation dynamically conditions on card/hand state.
  - **Challenger `V4C` (`SuitEquivariantAxialHybrid`):**
    Suphx/Bridge-inspired `4x13` Suit×Rank Hybrid combining:
      1) A mathematically `C <-> D` suit-equivariant 2D ResNet stem (rank-axis convolutions +
         DeepSets cross-suit/cross-rank pooling + FiLM global conditioning),
      2) `4x13` Axial-Attention Transformer blocks (intra-suit rank attention + cross-suit rank
         attention), and
      3) Global Card-Attention + Chronological History Cross-Attention with `C <-> D`-invariant
         relative suit-match attention biases.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

from arch_v4_transformer import (
    NUM_STUDENT_SCORE_CTX,
    NUM_TEACHER_GLOBAL_FEATURES,
    PlayBeliefTransformerV4,
    V4ModelOutput,
    V4TeacherConfig,
    V4TeacherInputs,
    _FastRMSNorm,
    _MultiHeadAttentionSDPA,
    _SwiGLU,
    build_additive_attn_mask,
    build_rope_cache,
    compose_utility_residual,
    estimate_teacher_flops,
    mask_belief_logits,
    mask_policy_logits,
)
from gpu_env import QS_INDEX
from gpu_models import NUM_PLAY_TACTICAL_FEATURES, NUM_VALUE_LOGITS


# ---------------------------------------------------------------------------
# Shared Chronological Action Feature Extractor (Zero Leakage, Pure Vectorized)
# ---------------------------------------------------------------------------


def _derive_action_stream_tokens(
    inp: V4TeacherInputs,
    ord_idx_buf: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Derive sanitized chronological action token IDs with strict zero padding leakage.

    Returns:
      `(valid, safe_card, safe_suit, safe_rank, safe_lead_suit, safe_role,
        safe_actor, safe_trick, safe_pos)`
      all of shape `[B, L]`.
    """
    B, L = inp.hist_card.shape
    valid = inp.hist_valid.to(dtype=torch.bool)

    safe_card = torch.where(valid, inp.hist_card.clamp(0, 51), 52)
    safe_suit = torch.where(valid, safe_card // 13, 4)
    safe_rank = torch.where(valid, safe_card % 13, 13)
    safe_actor = torch.where(valid, inp.hist_actor.clamp(0, 3), 4)
    safe_trick = torch.where(valid, inp.hist_trick.clamp(0, 12), 13)
    safe_pos = torch.where(valid, inp.hist_pos.clamp(0, 3), 4)

    # Lead card of each play's trick (strictly gated by valid & lead_valid)
    lead_slots = (ord_idx_buf[:L] // 4) * 4  # [L]
    lead_valid = valid[:, lead_slots] & valid
    lead_card = torch.where(lead_valid, safe_card[:, lead_slots].clamp(0, 51), 52)
    safe_lead_suit = torch.where(lead_valid, lead_card // 13, 4)

    # 6-way tactical play role (0..5, 6=pad):
    #   0: lead, 1: follow+took_lead, 2: follow+duck,
    #   3: slough penalty (H or Q♠), 4: slough high non-pen (J/Q/K/A), 5: slough low non-pen
    followed = (inp.hist_flags[:, :, 0] > 0.5) & valid
    took_lead = (inp.hist_flags[:, :, 1] > 0.5) & valid
    is_lead_pos = (safe_pos == 0) & valid
    is_pen = ((safe_suit == 3) | (safe_card == QS_INDEX)) & valid
    is_hi = (safe_rank >= 9) & valid

    slough_role = torch.where(is_pen, 3, torch.where(is_hi, 4, 5))
    follow_role = torch.where(took_lead, 1, 2)
    active_role = torch.where(is_lead_pos, 0, torch.where(followed, follow_role, slough_role))
    safe_role = torch.where(valid, active_role, 6)

    return (
        valid,
        safe_card,
        safe_suit,
        safe_rank,
        safe_lead_suit,
        safe_role,
        safe_actor,
        safe_trick,
        safe_pos,
    )


# ---------------------------------------------------------------------------
# Challenger V4B: CardActionCrossTransformer (Bidirectional Dual-Stream + RoPE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4BConfig:
    """Hyperparameters for `CardActionCrossTransformer` (`V4B`), parameter-matched to `V4A`."""

    d_model: int = 256
    n_heads: int = 4       # head_dim = 64 for H100 FlashAttention / cuDNN SDPA wgmma
    d_ff: int = 640        # SwiGLU hidden width (64-aligned; ~6.9M params at n_layers=3)
    n_layers: int = 3      # Bidirectional dual-stream co-attention layers
    dropout: float = 0.0
    max_history_len: int = 52
    qk_norm: bool = True
    use_rope: bool = True
    use_learned_pos: bool = True
    utility_hidden: int = 128
    utility_mode: Literal["simplex", "logit"] = "simplex"
    use_tactical_modulation: bool = True
    with_pass_head: bool = False
    pad_seq_multiple: int = 8
    util_res_flags: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for 1D RoPE")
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
        return ((53 + m - 1) // m) * m - 52

    @property
    def card_seq_len(self) -> int:
        return 52 + self.n_global_tokens

    def hist_seq_len(self, hist_len: int | None = None) -> int:
        L = self.max_history_len if hist_len is None else int(hist_len)
        m = self.pad_seq_multiple
        return ((1 + L + m - 1) // m) * m


class _DualStreamCrossBlock(nn.Module):
    """Bidirectional Card <-> Action Co-Attention + Self-Attention + SwiGLU block."""

    def __init__(self, cfg: V4BConfig):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        L = cfg.n_layers

        # Card stream self-attention (unmasked -> FlashAttention-2 / cuDNN SDPA)
        self.norm_c_self = _FastRMSNorm(D)
        self.card_self_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=False, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )

        # Action stream self-attention (1D RoPE + additive padding bias)
        self.norm_a_self = _FastRMSNorm(D)
        self.act_self_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=False, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )

        # Bidirectional cross-attention (Card <- Action AND Action <- Card)
        self.norm_c_cross = _FastRMSNorm(D)
        self.norm_a_cross = _FastRMSNorm(D)
        self.c2a_cross_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=True, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.a2c_cross_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=True, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )

        # Dual SwiGLU FFNs
        self.norm_c_ffn = _FastRMSNorm(D)
        self.card_ffn = _SwiGLU(D, cfg.d_ff, n_layers=L, dropout=cfg.dropout)
        self.norm_a_ffn = _FastRMSNorm(D)
        self.act_ffn = _SwiGLU(D, cfg.d_ff, n_layers=L, dropout=cfg.dropout)

    def forward(
        self,
        card_seq: torch.Tensor,
        act_seq: torch.Tensor,
        act_valid_f: torch.Tensor | None,
        act_attn_bias: torch.Tensor | None,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Intra-stream self-attention
        card_seq = card_seq + self.card_self_attn(self.norm_c_self(card_seq))
        act_seq = act_seq + self.act_self_attn(
            self.norm_a_self(act_seq),
            attn_bias=act_attn_bias,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        if act_valid_f is not None:
            act_seq = act_seq * act_valid_f

        # 2. Symmetric bidirectional cross-attention
        c_n = self.norm_c_cross(card_seq)
        a_n = self.norm_a_cross(act_seq)
        card_seq = card_seq + self.c2a_cross_attn(c_n, kv=a_n, attn_bias=act_attn_bias)
        act_seq = act_seq + self.a2c_cross_attn(a_n, kv=c_n)
        if act_valid_f is not None:
            act_seq = act_seq * act_valid_f

        # 3. Dual SwiGLU FFNs
        card_seq = card_seq + self.card_ffn(self.norm_c_ffn(card_seq))
        act_seq = act_seq + self.act_ffn(self.norm_a_ffn(act_seq))
        if act_valid_f is not None:
            act_seq = act_seq * act_valid_f
        return card_seq, act_seq


class CardActionCrossTransformer(nn.Module):
    """Challenger `V4B`: Bidirectional Dual-Stream Card × Chronological Action Transformer."""

    def __init__(self, cfg: V4BConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else V4BConfig()
        D = self.cfg.d_model
        self._n_global_tokens = self.cfg.n_global_tokens
        self._n_reg_tokens = self._n_global_tokens - 1

        # Constant card & ordinal indices
        self.register_buffer("_card_ids", torch.arange(52, dtype=torch.long), persistent=False)
        self.register_buffer("_card_suits", torch.arange(52, dtype=torch.long) // 13, persistent=False)
        self.register_buffer("_card_ranks", torch.arange(52, dtype=torch.long) % 13, persistent=False)
        self.register_buffer("_hist_ord_idx", torch.arange(self.cfg.max_history_len, dtype=torch.long), persistent=False)

        # 1D RoPE cache for chronological action stream (up to padded S_a)
        max_s_a = self.cfg.hist_seq_len(self.cfg.max_history_len)
        rope_cos, rope_sin = build_rope_cache(max_s_a, D // self.cfg.n_heads)
        self.register_buffer("_rope_cos", rope_cos, persistent=False)
        self.register_buffer("_rope_sin", rope_sin, persistent=False)

        # Shared structured card identity embeddings
        self.suit_emb = nn.Embedding(5, D, padding_idx=4)
        self.rank_emb = nn.Embedding(14, D, padding_idx=13)
        self.card_emb = nn.Embedding(53, D, padding_idx=52)

        # Card-stream dynamic embeddings
        self.card_actor_emb = nn.Embedding(5, D)
        self.card_trick_emb = nn.Embedding(14, D)
        self.card_pos_emb = nn.Embedding(5, D)
        self.card_feat_proj = nn.Linear(10, D)

        if self._n_reg_tokens > 0:
            self.card_reg_tokens = nn.Parameter(torch.randn(1, self._n_reg_tokens, D) * 0.02)
        else:
            self.card_reg_tokens = None

        # Action-stream rich chronological embeddings
        self.act_cls_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.act_actor_emb = nn.Embedding(5, D, padding_idx=4)
        self.act_trick_emb = nn.Embedding(14, D, padding_idx=13)
        self.act_pos_emb = nn.Embedding(5, D, padding_idx=4)
        self.act_lead_suit_emb = nn.Embedding(5, D, padding_idx=4)
        self.act_role_emb = nn.Embedding(7, D, padding_idx=6)
        self.act_ord_emb = nn.Embedding(self.cfg.max_history_len, D) if self.cfg.use_learned_pos else None
        self.act_flag_proj = nn.Linear(4, D)

        # Global encoder
        self.global_encoder = nn.Sequential(
            nn.Linear(NUM_TEACHER_GLOBAL_FEATURES, D),
            _FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        # Bidirectional dual-stream backbone
        self.blocks = nn.ModuleList([_DualStreamCrossBlock(self.cfg) for _ in range(self.cfg.n_layers)])
        self.card_norm_out = _FastRMSNorm(D)
        self.act_norm_out = _FastRMSNorm(D)

        # Pooled readout (global_tok + act_cls + hand_mean + unseen_mean)
        self.state_pool_proj = nn.Sequential(
            nn.Linear(4 * D, D),
            _FastRMSNorm(D),
            nn.SiLU(),
        )

        # Joint output heads (identical contract to V4A)
        self.policy_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.policy_tactical_head = (
            nn.Linear(D, NUM_PLAY_TACTICAL_FEATURES) if self.cfg.use_tactical_modulation else None
        )
        self.value_factored_head = nn.Linear(D, NUM_VALUE_LOGITS)
        self.utility_res_net = nn.Sequential(
            nn.Linear(D + NUM_STUDENT_SCORE_CTX, self.cfg.utility_hidden),
            _FastRMSNorm(self.cfg.utility_hidden),
            nn.SiLU(),
            nn.Linear(self.cfg.utility_hidden, 4),
        )
        with torch.no_grad():
            self.utility_res_net[-1].weight.zero_()
            self.utility_res_net[-1].bias.zero_()

        self.belief_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 3),
        )
        self.pass_card_head = (
            nn.Sequential(
                nn.Linear(D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            if self.cfg.with_pass_head
            else None
        )

    def _encode_streams(
        self, inp: V4TeacherInputs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, L = inp.hist_card.shape
        dev = inp.hist_card.device

        # --- Card stream ---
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
        global_tok = self.global_encoder(inp.global_feats).to(comp_dtype).unsqueeze(1)
        if self.card_reg_tokens is not None:
            reg_toks = self.card_reg_tokens.to(comp_dtype).expand(B, -1, -1)
            card_seq = torch.cat([global_tok, reg_toks, card_tok], dim=1)
        else:
            card_seq = torch.cat([global_tok, card_tok], dim=1)

        # --- Chronological Action stream ---
        if inp.hist_all_valid:
            if L == 0:
                act_seq = self.act_cls_token.to(comp_dtype).expand(B, 1, -1)
            else:
                (
                    _valid,
                    safe_card,
                    safe_suit,
                    safe_rank,
                    safe_lead_suit,
                    safe_role,
                    safe_actor,
                    safe_trick,
                    safe_pos,
                ) = _derive_action_stream_tokens(inp, self._hist_ord_idx)
                a_flag = self.act_flag_proj(inp.hist_flags).to(comp_dtype)
                a_tok = (
                    self.card_emb(safe_card).to(comp_dtype)
                    + self.suit_emb(safe_suit).to(comp_dtype)
                    + self.rank_emb(safe_rank).to(comp_dtype)
                    + self.act_lead_suit_emb(safe_lead_suit).to(comp_dtype)
                    + self.act_role_emb(safe_role).to(comp_dtype)
                    + self.act_actor_emb(safe_actor).to(comp_dtype)
                    + self.act_trick_emb(safe_trick).to(comp_dtype)
                    + self.act_pos_emb(safe_pos).to(comp_dtype)
                    + a_flag
                )
                if self.act_ord_emb is not None:
                    a_tok = a_tok + self.act_ord_emb(self._hist_ord_idx[:L].unsqueeze(0)).to(comp_dtype)
                cls_tok = self.act_cls_token.to(comp_dtype).expand(B, 1, -1)
                act_seq = torch.cat([cls_tok, a_tok], dim=1)
            return card_seq, act_seq, None, None

        (
            valid,
            safe_card,
            safe_suit,
            safe_rank,
            safe_lead_suit,
            safe_role,
            safe_actor,
            safe_trick,
            safe_pos,
        ) = _derive_action_stream_tokens(inp, self._hist_ord_idx)

        a_flag = self.act_flag_proj(inp.hist_flags).to(comp_dtype)
        a_flag = torch.where(valid.unsqueeze(-1), a_flag, torch.zeros_like(a_flag))

        a_tok = (
            self.card_emb(safe_card).to(comp_dtype)
            + self.suit_emb(safe_suit).to(comp_dtype)
            + self.rank_emb(safe_rank).to(comp_dtype)
            + self.act_lead_suit_emb(safe_lead_suit).to(comp_dtype)
            + self.act_role_emb(safe_role).to(comp_dtype)
            + self.act_actor_emb(safe_actor).to(comp_dtype)
            + self.act_trick_emb(safe_trick).to(comp_dtype)
            + self.act_pos_emb(safe_pos).to(comp_dtype)
            + a_flag
        )
        if self.act_ord_emb is not None:
            a_tok = a_tok + self.act_ord_emb(self._hist_ord_idx[:L].unsqueeze(0)).to(comp_dtype)
        a_tok = a_tok * valid.unsqueeze(-1).to(comp_dtype)

        cls_tok = self.act_cls_token.to(comp_dtype).expand(B, 1, -1)
        act_seq = torch.cat([cls_tok, a_tok], dim=1)
        cls_valid = torch.ones((B, 1), device=dev, dtype=torch.bool)
        act_valid = torch.cat([cls_valid, valid], dim=1)

        s_target = self.cfg.hist_seq_len(L)
        pad_tail = s_target - (1 + L)
        if pad_tail > 0:
            act_seq = F.pad(act_seq, (0, 0, 0, pad_tail))
            act_valid = F.pad(act_valid, (0, pad_tail), value=False)

        act_valid_f = act_valid.unsqueeze(-1).to(comp_dtype)
        act_attn_bias = build_additive_attn_mask(act_valid, comp_dtype)
        return card_seq, act_seq, act_valid_f, act_attn_bias

    def forward(
        self,
        inp: V4TeacherInputs,
        *,
        policy_only: bool = False,
        return_dict: bool = False,
        base_u_fn=None,
    ) -> V4ModelOutput | dict[str, torch.Tensor | None]:
        card_seq, act_seq, act_valid_f, act_attn_bias = self._encode_streams(inp)
        rope_cos = self._rope_cos if self.cfg.use_rope else None
        rope_sin = self._rope_sin if self.cfg.use_rope else None

        for blk in self.blocks:
            card_seq, act_seq = blk(card_seq, act_seq, act_valid_f, act_attn_bias, rope_cos, rope_sin)

        card_seq = self.card_norm_out(card_seq)
        act_cls = self.act_norm_out(act_seq[:, 0, :])

        n_g = self._n_global_tokens
        global_tok = card_seq[:, :n_g, :].mean(dim=1)
        card_toks = card_seq[:, n_g:, :]

        in_hand_w = inp.card_bin[:, :, 0:1].to(card_toks.dtype)
        unseen_w = ((1.0 - inp.card_bin[:, :, 0:1]) * (1.0 - inp.card_bin[:, :, 4:5])).to(card_toks.dtype)
        hand_mean = (card_toks * in_hand_w).sum(dim=1) / in_hand_w.sum(dim=1).clamp_min(1.0)
        unseen_mean = (card_toks * unseen_w).sum(dim=1) / unseen_w.sum(dim=1).clamp_min(1.0)
        pooled = self.state_pool_proj(torch.cat([global_tok, act_cls, hand_mean, unseen_mean], dim=-1))

        policy_logits = self.policy_card_head(card_toks).squeeze(-1)
        if self.policy_tactical_head is not None and inp.tactical_24 is not None:
            g_tac = self.policy_tactical_head(pooled)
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

        value_logits = self.value_factored_head(pooled)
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
        belief_logits = self.belief_card_head(card_toks)
        masked_belief = mask_belief_logits(belief_logits, inp.domain_mask)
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
# Challenger V4C: SuitEquivariantAxialHybrid (4x13 ResNet + Axial + Cross)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4CConfig:
    """Hyperparameters for `SuitEquivariantAxialHybrid` (`V4C`), parameter-matched to `V4A`."""

    d_model: int = 256
    n_heads: int = 4       # head_dim = 64 for H100 CUTLASS/cuDNN SDPA wgmma
    d_ff: int = 640        # SwiGLU hidden width (64-aligned)
    n_stem_blocks: int = 3 # Suit-equivariant 4x13 ResNet stem blocks
    n_axial_layers: int = 1 # 4x13 Axial-Attention (rank-axis + suit-axis) blocks
    n_hist_layers: int = 1 # Suit-equivariant history encoder layers
    n_card_layers: int = 3 # Global card self-attn + suit-equivariant history cross-attn layers
    dropout: float = 0.0
    max_history_len: int = 52
    qk_norm: bool = True
    strict_cd_equivariance: bool = True  # Exact mathematical C <-> D minor-suit equivariance
    utility_hidden: int = 128
    utility_mode: Literal["simplex", "logit"] = "simplex"
    use_tactical_modulation: bool = True
    with_pass_head: bool = False
    pad_seq_multiple: int = 8
    util_res_flags: int = 0  # 0 = legacy v12 unclamped, 1 = v13 detached base_u + 2*tanh clamp + abs_gap/bust_danger
    grid_feat_dim: int = 19  # 19 = legacy v12, 20 = v13 (+ ch19 is_2c_active = (card==0) & (trick_idx==0))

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
        if self.grid_feat_dim not in (19, 20):
            raise ValueError(f"grid_feat_dim must be 19 or 20, got {self.grid_feat_dim}")

    @property
    def n_global_tokens(self) -> int:
        m = self.pad_seq_multiple
        return ((53 + m - 1) // m) * m - 52

    @property
    def card_seq_len(self) -> int:
        return 52 + self.n_global_tokens

    def hist_seq_len(self, hist_len: int | None = None) -> int:
        L = self.max_history_len if hist_len is None else int(hist_len)
        m = self.pad_seq_multiple
        return ((1 + L + m - 1) // m) * m


class _SuitEquivResBlock(nn.Module):
    """Suit-equivariant 4×13 ResNet block (rank-axis 1×3 shift-GEMM + cross-suit/rank DeepSets pool + FiLM).

    Operates natively on `[B, 4, 13, D]` using a single SM90 Tensor Core GEMM for the 3-rank local
    neighborhood (100% mathematically identical to `Conv2d((1, 3), padding=(0, 1))` with zero layout
    permutes!). 100% permutation-equivariant across suits!
    """

    def __init__(self, d_model: int, n_blocks: int):
        super().__init__()
        self.norm1 = _FastRMSNorm(d_model)
        self.film = nn.Linear(d_model, 2 * d_model)
        # Local 3-rank window linear (mathematically identical to Conv2d(1, 3), zero permutes!)
        self.conv_rank = nn.Linear(3 * d_model, d_model, bias=False)
        # DeepSets suit-equivariant cross-suit & intra-suit context projections
        self.proj_local = nn.Linear(d_model, d_model, bias=False)
        self.proj_suit_mean = nn.Linear(d_model, d_model, bias=False)
        self.proj_rank_mean = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = _FastRMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        with torch.no_grad():
            self.film.weight.zero_()
            self.film.bias.zero_()
            self.out_proj.weight.mul_(1.0 / math.sqrt(2.0 * max(1, n_blocks)))

    def forward(self, x: torch.Tensor, g_cond: torch.Tensor) -> torch.Tensor:
        # x: [B, 4, 13, D], g_cond: [B, D]
        h = self.norm1(x)
        scale, shift = self.film(g_cond).chunk(2, dim=-1)  # [B, D] each
        h = h * (1.0 + scale[:, None, None, :]) + shift[:, None, None, :]

        # Exact (1, 3) rank-axis convolution via contiguous 3-window shift + single SM90 BF16 GEMM
        h_pad = F.pad(h, (0, 0, 1, 1))  # [B, 4, 15, D]
        h_win = torch.cat([h_pad[:, :, :-2, :], h_pad[:, :, 1:-1, :], h_pad[:, :, 2:, :]], dim=-1)
        h_act = F.silu(self.conv_rank(h_win))

        # Equivariant cross-suit (dim=1) & cross-rank (dim=2) context mixing
        suit_mean = h_act.mean(dim=1, keepdim=True)  # [B, 1, 13, D]
        rank_mean = h_act.mean(dim=2, keepdim=True)  # [B, 4, 1, D]
        mixed = self.proj_local(h_act) + self.proj_suit_mean(suit_mean) + self.proj_rank_mean(rank_mean)
        out = self.out_proj(F.silu(self.norm2(mixed)))
        return x + out


class _AxialSuitRankBlock(nn.Module):
    """4×13 Axial-Attention block: intra-suit rank attention (16-aligned) + cross-suit attention + SwiGLU."""

    def __init__(self, cfg: V4CConfig):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        L = cfg.n_axial_layers

        # 3 learned suit-shared register tokens pad 13 ranks -> 16 tokens for FlashAttention!
        self.suit_reg_tokens = nn.Parameter(torch.randn(1, 3, D) * 0.02)

        self.norm_rank = _FastRMSNorm(D)
        self.rank_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=False, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.norm_suit = _FastRMSNorm(D)
        self.suit_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=False, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.norm_ffn = _FastRMSNorm(D)
        self.ffn = _SwiGLU(D, cfg.d_ff, n_layers=L, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 4, 13, D]
        B, S_suit, S_rank, D = x.shape

        # 1. Intra-suit Rank-Axis Self-Attention: [B*4, 16, D] (unmasked FlashAttention)
        x_r = self.norm_rank(x).reshape(B * S_suit, S_rank, D)
        reg = self.suit_reg_tokens.to(x_r.dtype).expand(B * S_suit, -1, -1)
        r_in = torch.cat([reg, x_r], dim=1)  # [B*4, 16, D]
        r_out = self.rank_attn(r_in)
        reg_summary = r_out[:, :3, :].mean(dim=1, keepdim=True)  # [B*4, 1, D]
        x = x + (r_out[:, 3:, :] + reg_summary).reshape(B, S_suit, S_rank, D)

        # 2. Cross-Suit Self-Attention at each rank: [B*13, 4, D] (100% suit-equivariant)
        x_s = self.norm_suit(x).transpose(1, 2).reshape(B * S_rank, S_suit, D)
        s_out = self.suit_attn(x_s).reshape(B, S_rank, S_suit, D).transpose(1, 2)
        x = x + s_out

        # 3. SwiGLU FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x


class _RelSuitHistoryBlock(nn.Module):
    """History self-attention block supporting relative suit-match attention bias."""

    def __init__(self, cfg: V4CConfig):
        super().__init__()
        self.norm1 = _FastRMSNorm(cfg.d_model)
        self.attn = _MultiHeadAttentionSDPA(
            cfg.d_model,
            cfg.n_heads,
            n_layers=max(1, cfg.n_hist_layers),
            is_cross=False,
            qk_norm=cfg.qk_norm,
            dropout=cfg.dropout,
        )
        self.norm2 = _FastRMSNorm(cfg.d_model)
        self.ffn = _SwiGLU(cfg.d_model, cfg.d_ff, n_layers=max(1, cfg.n_hist_layers), dropout=cfg.dropout)

    def forward(
        self, h: torch.Tensor, valid_f: torch.Tensor | None, attn_bias: torch.Tensor
    ) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), attn_bias=attn_bias)
        h = h + self.ffn(self.norm2(h))
        return h * valid_f if valid_f is not None else h


class _GlobalCardCrossBlock(nn.Module):
    """Global Card self-attention + suit-equivariant History cross-attention + SwiGLU."""

    def __init__(self, cfg: V4CConfig):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        L = max(1, cfg.n_card_layers)
        self.norm_self = _FastRMSNorm(D)
        self.self_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=False, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.norm_cross_q = _FastRMSNorm(D)
        self.norm_cross_kv = _FastRMSNorm(D)
        self.cross_attn = _MultiHeadAttentionSDPA(
            D, H, n_layers=L, is_cross=True, qk_norm=cfg.qk_norm, dropout=cfg.dropout
        )
        self.norm_ffn = _FastRMSNorm(D)
        self.ffn = _SwiGLU(D, cfg.d_ff, n_layers=L, dropout=cfg.dropout)

    def forward(
        self,
        card_seq: torch.Tensor,
        hist_seq: torch.Tensor,
        cross_attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        card_seq = card_seq + self.self_attn(self.norm_self(card_seq))
        card_seq = card_seq + self.cross_attn(
            self.norm_cross_q(card_seq),
            kv=self.norm_cross_kv(hist_seq),
            attn_bias=cross_attn_bias,
        )
        card_seq = card_seq + self.ffn(self.norm_ffn(card_seq))
        return card_seq


class SuitEquivariantAxialHybrid(nn.Module):
    """Challenger `V4C`: 4×13 Suit-Equivariant (`C <-> D`) ResNet + Axial-Attention + Card Cross-Transformer."""

    # Suit-invariant global feature slice indices from `global_feats [B, 66]`:
    # [0..13) scores/gaps/target, [29..41) pen/hsizes/hpts, [45..66) pass_dir/rules/trick/leaders -> 46 dims
    # Per-suit slices: [13..29) voids_rel [4 seats x 4 suits], [41..45) my_suit_cnt [4 suits] -> [4, 5]
    NUM_GLOBAL_INV = 46

    def __init__(self, cfg: V4CConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else V4CConfig()
        D = self.cfg.d_model
        H = self.cfg.n_heads
        self._n_global_tokens = self.cfg.n_global_tokens
        self._n_reg_tokens = self._n_global_tokens - 1

        # Static index buffers
        self.register_buffer("_card_suits", torch.arange(52, dtype=torch.long) // 13, persistent=False)
        self.register_buffer("_card_ranks", torch.arange(52, dtype=torch.long) % 13, persistent=False)
        self.register_buffer("_hist_ord_idx", torch.arange(self.cfg.max_history_len, dtype=torch.long), persistent=False)

        # Suit role mapping: if strict_cd_equivariance, C(0) & D(1) share role 0, S(2)->1, H(3)->2, pad(4)->3
        if self.cfg.strict_cd_equivariance:
            suit_role_lut = torch.tensor([0, 0, 1, 2, 3], dtype=torch.long)
            n_suit_roles = 4
            suit_pad_idx = 3
        else:
            suit_role_lut = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
            n_suit_roles = 5
            suit_pad_idx = 4
        self.register_buffer("_suit_role_lut", suit_role_lut, persistent=False)

        # Static suit-equivariant 4x13 grid structural indicators: [1, 4, 13, 4]
        # Channels: [is_qs, is_spade, is_heart, rank_norm] (identical for C and D!)
        grid_static = torch.zeros((1, 4, 13, 4), dtype=torch.float32)
        grid_static[0, 2, 10, 0] = 1.0  # Q♠
        grid_static[0, 2, :, 1] = 1.0   # Spades
        grid_static[0, 3, :, 2] = 1.0   # Hearts
        grid_static[0, :, :, 3] = torch.arange(13, dtype=torch.float32) / 12.0
        self.register_buffer("_grid_static", grid_static, persistent=False)
        grid_is_2c = torch.zeros((1, 4, 13, 1), dtype=torch.float32)
        grid_is_2c[0, 0, 0, 0] = 1.0  # 2♣ (suit 0, rank 0)
        self.register_buffer("_grid_is_2c", grid_is_2c, persistent=False)

        # Shared suit-role & rank embeddings
        self.suit_role_emb = nn.Embedding(n_suit_roles, D, padding_idx=suit_pad_idx)
        self.rank_emb = nn.Embedding(14, D, padding_idx=13)

        # Per-card dynamic embeddings (4x13 grid)
        self.card_actor_emb = nn.Embedding(5, D)
        self.card_trick_emb = nn.Embedding(14, D)
        self.card_pos_emb = nn.Embedding(5, D)
        # card_bin(7) + domain_mask(3) + suit_feats(5) + grid_static(4) [+ is_2c_active(1)] = 19 or 20 channels
        self.grid_in_proj = nn.Linear(self.cfg.grid_feat_dim, D)

        # Suit-invariant global encoder (46 dims -> D)
        self.global_inv_encoder = nn.Sequential(
            nn.Linear(self.NUM_GLOBAL_INV, D),
            _FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        if self._n_reg_tokens > 0:
            self.card_reg_tokens = nn.Parameter(torch.randn(1, self._n_reg_tokens, D) * 0.02)
        else:
            self.card_reg_tokens = None

        # Stage 1: Suit-Equivariant 4×13 ResNet Stem
        self.stem_blocks = nn.ModuleList(
            [_SuitEquivResBlock(D, self.cfg.n_stem_blocks) for _ in range(self.cfg.n_stem_blocks)]
        )

        # Stage 2: 4×13 Axial-Attention Blocks (Intra-Suit Rank + Cross-Suit)
        self.axial_blocks = nn.ModuleList(
            [_AxialSuitRankBlock(self.cfg) for _ in range(self.cfg.n_axial_layers)]
        )

        # Stage 3: Suit-Equivariant Chronological History Encoder + Relative Suit-Match Biases
        self.hist_cls_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.hist_lead_role_emb = nn.Embedding(n_suit_roles, D, padding_idx=suit_pad_idx)
        self.hist_role_emb = nn.Embedding(7, D, padding_idx=6)
        self.hist_actor_emb = nn.Embedding(5, D, padding_idx=4)
        self.hist_trick_emb = nn.Embedding(14, D, padding_idx=13)
        self.hist_pos_emb = nn.Embedding(5, D, padding_idx=4)
        self.hist_ord_emb = nn.Embedding(self.cfg.max_history_len, D)
        self.hist_flag_proj = nn.Linear(4, D)

        # Learned per-head relative suit-match attention biases (100% C<->D invariant!)
        # History self-attn: [same_play_suit, same_lead_suit, play_matches_lead]
        self.hist_rel_suit_bias = nn.Parameter(torch.zeros(H, 3))
        # Card<-History cross-attn: [card_matches_hist_play, card_matches_hist_lead]
        self.cross_rel_suit_bias = nn.Parameter(torch.zeros(H, 2))

        self.hist_blocks = nn.ModuleList(
            [_RelSuitHistoryBlock(self.cfg) for _ in range(self.cfg.n_hist_layers)]
        )
        self.hist_norm_out = _FastRMSNorm(D)

        # Stage 4: Global Card-Attention + History Cross-Attention Blocks
        self.card_blocks = nn.ModuleList(
            [_GlobalCardCrossBlock(self.cfg) for _ in range(self.cfg.n_card_layers)]
        )
        self.card_norm_out = _FastRMSNorm(D)

        # Pooled readout (invariant under C <-> D)
        self.state_pool_proj = nn.Sequential(
            nn.Linear(4 * D, D),
            _FastRMSNorm(D),
            nn.SiLU(),
        )

        # Joint output heads (identical contract to V4A / V4B)
        self.policy_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.policy_tactical_head = (
            nn.Linear(D, NUM_PLAY_TACTICAL_FEATURES) if self.cfg.use_tactical_modulation else None
        )
        self.value_factored_head = nn.Linear(D, NUM_VALUE_LOGITS)
        self.utility_res_net = nn.Sequential(
            nn.Linear(D + NUM_STUDENT_SCORE_CTX, self.cfg.utility_hidden),
            _FastRMSNorm(self.cfg.utility_hidden),
            nn.SiLU(),
            nn.Linear(self.cfg.utility_hidden, 4),
        )
        with torch.no_grad():
            self.utility_res_net[-1].weight.zero_()
            self.utility_res_net[-1].bias.zero_()

        self.belief_card_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 3),
        )
        self.pass_card_head = (
            nn.Sequential(
                nn.Linear(D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            if self.cfg.with_pass_head
            else None
        )

    def _split_global_feats(self, global_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split 66-dim `global_feats` into 46-dim suit-invariant global & `[B, 4, 5]` per-suit features."""
        B = global_feats.shape[0]
        g_inv = torch.cat(
            [global_feats[:, 0:13], global_feats[:, 29:41], global_feats[:, 45:66]], dim=-1
        )  # [B, 46]
        # voids_rel in global_feats[:, 13:29] is flattened [B, 4_seats, 4_suits]
        voids_by_suit = global_feats[:, 13:29].view(B, 4, 4).transpose(1, 2)  # [B, 4_suits, 4_seats]
        my_suit_cnt = global_feats[:, 41:45].unsqueeze(-1)                    # [B, 4_suits, 1]
        suit_feats = torch.cat([voids_by_suit, my_suit_cnt], dim=-1)          # [B, 4, 5]
        return g_inv, suit_feats

    def _encode_history_with_rel_bias(
        self, inp: V4TeacherInputs
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        B, L = inp.hist_card.shape
        dev = inp.hist_card.device
        pad_suit_cls = torch.full((B, 1), 4, device=dev, dtype=torch.long)

        if inp.hist_all_valid:
            if L == 0:
                comp_dtype = inp.global_feats.dtype
                hist_seq = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
                h_suit = pad_suit_cls
                h_lead = pad_suit_cls
                zero_bias = torch.zeros((B, self.cfg.n_heads, 1, 1), device=dev, dtype=comp_dtype)
                for blk in self.hist_blocks:
                    hist_seq = blk(hist_seq, None, zero_bias)
                hist_seq = self.hist_norm_out(hist_seq)
                return hist_seq, None, h_suit, h_lead

            (
                _valid,
                _safe_card,
                safe_suit,
                safe_rank,
                safe_lead_suit,
                safe_role,
                safe_actor,
                safe_trick,
                safe_pos,
            ) = _derive_action_stream_tokens(inp, self._hist_ord_idx)
            safe_suit_role = self._suit_role_lut[safe_suit]
            safe_lead_role = self._suit_role_lut[safe_lead_suit]
            h_flag = self.hist_flag_proj(inp.hist_flags)
            comp_dtype = h_flag.dtype
            h_tok = (
                self.suit_role_emb(safe_suit_role).to(comp_dtype)
                + self.rank_emb(safe_rank).to(comp_dtype)
                + self.hist_lead_role_emb(safe_lead_role).to(comp_dtype)
                + self.hist_role_emb(safe_role).to(comp_dtype)
                + self.hist_actor_emb(safe_actor).to(comp_dtype)
                + self.hist_trick_emb(safe_trick).to(comp_dtype)
                + self.hist_pos_emb(safe_pos).to(comp_dtype)
                + self.hist_ord_emb(self._hist_ord_idx[:L].unsqueeze(0)).to(comp_dtype)
                + h_flag
            )
            cls_tok = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
            hist_seq = torch.cat([cls_tok, h_tok], dim=1)
            h_suit = torch.cat([pad_suit_cls, safe_suit], dim=1)
            h_lead = torch.cat([pad_suit_cls, safe_lead_suit], dim=1)

            is_play_tok = h_suit < 4
            pair_ok = is_play_tok[:, :, None] & is_play_tok[:, None, :]
            same_play = ((h_suit[:, :, None] == h_suit[:, None, :]) & pair_ok).to(comp_dtype)
            same_lead = ((h_lead[:, :, None] == h_lead[:, None, :]) & pair_ok).to(comp_dtype)
            play_eq_lead = ((h_suit[:, :, None] == h_lead[:, None, :]) & pair_ok).to(comp_dtype)
            w_h = self.hist_rel_suit_bias.to(comp_dtype)
            rel_h_bias = (
                w_h[:, 0].view(1, -1, 1, 1) * same_play[:, None, :, :]
                + w_h[:, 1].view(1, -1, 1, 1) * same_lead[:, None, :, :]
                + w_h[:, 2].view(1, -1, 1, 1) * play_eq_lead[:, None, :, :]
            )
            for blk in self.hist_blocks:
                hist_seq = blk(hist_seq, None, rel_h_bias)
            hist_seq = self.hist_norm_out(hist_seq)
            return hist_seq, None, h_suit, h_lead

        (
            valid,
            _safe_card,
            safe_suit,
            safe_rank,
            safe_lead_suit,
            safe_role,
            safe_actor,
            safe_trick,
            safe_pos,
        ) = _derive_action_stream_tokens(inp, self._hist_ord_idx)

        safe_suit_role = self._suit_role_lut[safe_suit]
        safe_lead_role = self._suit_role_lut[safe_lead_suit]

        h_flag = self.hist_flag_proj(inp.hist_flags)
        comp_dtype = h_flag.dtype
        h_flag = torch.where(valid.unsqueeze(-1), h_flag, torch.zeros_like(h_flag))

        h_tok = (
            self.suit_role_emb(safe_suit_role).to(comp_dtype)
            + self.rank_emb(safe_rank).to(comp_dtype)
            + self.hist_lead_role_emb(safe_lead_role).to(comp_dtype)
            + self.hist_role_emb(safe_role).to(comp_dtype)
            + self.hist_actor_emb(safe_actor).to(comp_dtype)
            + self.hist_trick_emb(safe_trick).to(comp_dtype)
            + self.hist_pos_emb(safe_pos).to(comp_dtype)
            + self.hist_ord_emb(self._hist_ord_idx[:L].unsqueeze(0)).to(comp_dtype)
            + h_flag
        )
        h_tok = h_tok * valid.unsqueeze(-1).to(comp_dtype)

        cls_tok = self.hist_cls_token.to(comp_dtype).expand(B, 1, -1)
        hist_seq = torch.cat([cls_tok, h_tok], dim=1)  # [B, 1 + L, D]
        cls_valid = torch.ones((B, 1), device=dev, dtype=torch.bool)
        hist_valid = torch.cat([cls_valid, valid], dim=1)

        # Suit IDs aligned to hist_seq (4 = CLS / pad -> never matches valid suit 0..3!)
        h_suit = torch.cat([pad_suit_cls, safe_suit], dim=1)
        h_lead = torch.cat([pad_suit_cls, safe_lead_suit], dim=1)

        s_target = self.cfg.hist_seq_len(L)
        pad_tail = s_target - (1 + L)
        if pad_tail > 0:
            hist_seq = F.pad(hist_seq, (0, 0, 0, pad_tail))
            hist_valid = F.pad(hist_valid, (0, pad_tail), value=False)
            h_suit = F.pad(h_suit, (0, pad_tail), value=4)
            h_lead = F.pad(h_lead, (0, pad_tail), value=4)

        valid_f = hist_valid.unsqueeze(-1).to(comp_dtype)
        base_bias = build_additive_attn_mask(hist_valid, comp_dtype)  # [B, 1, 1, S_h]

        # Build C<->D-invariant relative suit-match bias [B, H, S_h, S_h]
        is_play_tok = h_suit < 4  # [B, S_h] (False for CLS and pad!)
        pair_ok = is_play_tok[:, :, None] & is_play_tok[:, None, :]  # [B, S_h, S_h]
        same_play = ((h_suit[:, :, None] == h_suit[:, None, :]) & pair_ok).to(comp_dtype)
        same_lead = ((h_lead[:, :, None] == h_lead[:, None, :]) & pair_ok).to(comp_dtype)
        play_eq_lead = ((h_suit[:, :, None] == h_lead[:, None, :]) & pair_ok).to(comp_dtype)

        w_h = self.hist_rel_suit_bias.to(comp_dtype)  # [H, 3]
        rel_h_bias = (
            w_h[:, 0].view(1, -1, 1, 1) * same_play[:, None, :, :]
            + w_h[:, 1].view(1, -1, 1, 1) * same_lead[:, None, :, :]
            + w_h[:, 2].view(1, -1, 1, 1) * play_eq_lead[:, None, :, :]
        )
        hist_attn_bias = base_bias + rel_h_bias  # [B, H, S_h, S_h]

        for blk in self.hist_blocks:
            hist_seq = blk(hist_seq, valid_f, hist_attn_bias)
        hist_seq = self.hist_norm_out(hist_seq) * valid_f
        return hist_seq, base_bias, h_suit, h_lead

    def _build_cross_attn_bias(
        self,
        base_hist_bias: torch.Tensor | None,
        h_suit: torch.Tensor,
        h_lead: torch.Tensor,
        comp_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build `[B, H, S_c, S_h]` additive bias combining padding mask + C<->D-invariant suit match."""
        n_g = self._n_global_tokens

        is_h_play = h_suit < 4  # [B, S_h]
        # Card suit IDs [52] vs history suit IDs [B, S_h] -> [B, 52, S_h]
        c_suit = self._card_suits[None, :, None]  # [1, 52, 1]
        c_eq_play = ((c_suit == h_suit[:, None, :]) & is_h_play[:, None, :]).to(comp_dtype)
        c_eq_lead = ((c_suit == h_lead[:, None, :]) & is_h_play[:, None, :]).to(comp_dtype)

        w_c = self.cross_rel_suit_bias.to(comp_dtype)  # [H, 2]
        card_bias = (
            w_c[:, 0].view(1, -1, 1, 1) * c_eq_play[:, None, :, :]
            + w_c[:, 1].view(1, -1, 1, 1) * c_eq_lead[:, None, :, :]
        )  # [B, H, 52, S_h]
        # Global/register tokens get 0.0 suit-match bias
        full_rel = F.pad(card_bias, (0, 0, n_g, 0))  # [B, H, S_c, S_h]
        return full_rel if base_hist_bias is None else (base_hist_bias + full_rel)

    def forward(
        self,
        inp: V4TeacherInputs,
        *,
        policy_only: bool = False,
        return_dict: bool = False,
        base_u_fn=None,
    ) -> V4ModelOutput | dict[str, torch.Tensor | None]:
        B = inp.card_bin.shape[0]
        g_inv, suit_feats = self._split_global_feats(inp.global_feats)
        global_tok = self.global_inv_encoder(g_inv)  # [B, D]
        comp_dtype = global_tok.dtype

        # Build 4×13 Suit×Rank Grid [B, 4, 13, D]
        cb_grid = inp.card_bin.view(B, 4, 13, 7).to(comp_dtype)
        dm_grid = inp.domain_mask.view(B, 4, 13, 3).to(comp_dtype)
        sf_grid = suit_feats.to(comp_dtype).unsqueeze(2).expand(B, 4, 13, 5)
        st_grid = self._grid_static.to(comp_dtype).expand(B, 4, 13, 4)

        if self.cfg.grid_feat_dim == 20:
            # Channel 19: is_2c_active = (card == 0) & (trick_idx == 0).
            # Zero for all trick_idx >= 1 (exact C <-> D equivariance preserved on tricks 1..12).
            is_t0 = (inp.global_feats[:, 53] < (0.5 / 12.0)).to(comp_dtype).view(B, 1, 1, 1)
            is_2c_grid = self._grid_is_2c.to(comp_dtype) * is_t0
            grid_in = torch.cat([cb_grid, dm_grid, sf_grid, st_grid, is_2c_grid], dim=-1)  # [B, 4, 13, 20]
        else:
            grid_in = torch.cat([cb_grid, dm_grid, sf_grid, st_grid], dim=-1)  # [B, 4, 13, 19]
        grid = self.grid_in_proj(grid_in)

        suit_roles_4 = self._suit_role_lut[:4]  # [4]
        base_sr = (
            self.suit_role_emb(suit_roles_4).to(comp_dtype)[:, None, :]
            + self.rank_emb(self._card_ranks[:13]).to(comp_dtype)[None, :, :]
        ).unsqueeze(0)  # [1, 4, 13, D]

        grid = (
            grid
            + base_sr
            + self.card_actor_emb(inp.card_played_actor.clamp(0, 4)).to(comp_dtype).view(B, 4, 13, -1)
            + self.card_trick_emb(inp.card_played_trick.clamp(0, 13)).to(comp_dtype).view(B, 4, 13, -1)
            + self.card_pos_emb(inp.card_played_pos.clamp(0, 4)).to(comp_dtype).view(B, 4, 13, -1)
        )

        # Stage 1: Suit-Equivariant 4×13 ResNet Stem
        for sblk in self.stem_blocks:
            grid = sblk(grid, global_tok)

        # Stage 2: 4×13 Axial-Attention Blocks
        for ablk in self.axial_blocks:
            grid = ablk(grid)

        # Stage 3: Suit-Equivariant History Encoder
        hist_seq, base_hist_bias, h_suit, h_lead = self._encode_history_with_rel_bias(inp)
        cross_attn_bias = self._build_cross_attn_bias(base_hist_bias, h_suit, h_lead, comp_dtype)

        # Stage 4: Global Card-Attention + History Cross-Attention
        card_tok = grid.reshape(B, 52, -1)
        if self.card_reg_tokens is not None:
            reg_toks = self.card_reg_tokens.to(comp_dtype).expand(B, -1, -1)
            card_seq = torch.cat([global_tok.unsqueeze(1), reg_toks, card_tok], dim=1)
        else:
            card_seq = torch.cat([global_tok.unsqueeze(1), card_tok], dim=1)

        for cblk in self.card_blocks:
            card_seq = cblk(card_seq, hist_seq, cross_attn_bias)
        card_seq = self.card_norm_out(card_seq)

        n_g = self._n_global_tokens
        global_out = card_seq[:, :n_g, :].mean(dim=1)
        card_toks = card_seq[:, n_g:, :]
        hist_cls = hist_seq[:, 0, :]

        in_hand_w = inp.card_bin[:, :, 0:1].to(card_toks.dtype)
        unseen_w = ((1.0 - inp.card_bin[:, :, 0:1]) * (1.0 - inp.card_bin[:, :, 4:5])).to(card_toks.dtype)
        hand_mean = (card_toks * in_hand_w).sum(dim=1) / in_hand_w.sum(dim=1).clamp_min(1.0)
        unseen_mean = (card_toks * unseen_w).sum(dim=1) / unseen_w.sum(dim=1).clamp_min(1.0)
        pooled = self.state_pool_proj(torch.cat([global_out, hist_cls, hand_mean, unseen_mean], dim=-1))

        policy_logits = self.policy_card_head(card_toks).squeeze(-1)
        if self.policy_tactical_head is not None and inp.tactical_24 is not None:
            g_tac = self.policy_tactical_head(pooled)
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

        value_logits = self.value_factored_head(pooled)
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
        belief_logits = self.belief_card_head(card_toks)
        masked_belief = mask_belief_logits(belief_logits, inp.domain_mask)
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
# Unified Factory & Exact Theoretical FLOPs Estimator
# ---------------------------------------------------------------------------


VariantName = Literal["V4A", "V4B", "V4C"]


def build_v4_model(
    variant: VariantName,
    *,
    d_model: int = 256,
    n_heads: int = 4,
    pad_seq_multiple: int = 8,
    with_pass_head: bool = False,
    dropout: float = 0.0,
    **extra_cfg: object,
) -> nn.Module:
    """Build parameter-matched `V4A`, `V4B`, or `V4C` with identical input/output contracts.

    Accepts optional config-dataclass overrides via `**extra_cfg` (e.g., `d_ff`, `n_card_layers`,
    `utility_hidden`, `qk_norm`) so saved `arch_meta["config"]` dicts round-trip cleanly.
    """
    v = variant.upper()
    if v == "V4A":
        cfg_kw: dict[str, object] = dict(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=3 * d_model,  # 768 for d=256 (~6.71M params)
            n_hist_layers=2,
            n_card_layers=4,
            dropout=dropout,
            with_pass_head=with_pass_head,
            pad_seq_multiple=pad_seq_multiple,
        )
        cfg_kw.update(extra_cfg)
        return PlayBeliefTransformerV4(V4TeacherConfig(**cfg_kw))  # type: ignore[arg-type]
    if v == "V4B":
        # 64-aligned d_ff (~2.5 * d_model = 640 for d=256 -> ~6.92M params)
        d_ff = ((int(round(2.5 * d_model)) + 63) // 64) * 64
        cfg_kw = dict(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=3,
            dropout=dropout,
            with_pass_head=with_pass_head,
            pad_seq_multiple=pad_seq_multiple,
        )
        cfg_kw.update(extra_cfg)
        return CardActionCrossTransformer(V4BConfig(**cfg_kw))  # type: ignore[arg-type]
    if v == "V4C":
        d_ff = ((int(round(2.5 * d_model)) + 63) // 64) * 64
        cfg_kw = dict(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_stem_blocks=3,
            n_axial_layers=1,
            n_hist_layers=1,
            n_card_layers=3,
            dropout=dropout,
            with_pass_head=with_pass_head,
            pad_seq_multiple=pad_seq_multiple,
        )
        cfg_kw.update(extra_cfg)
        return SuitEquivariantAxialHybrid(V4CConfig(**cfg_kw))  # type: ignore[arg-type]
    raise ValueError(f"Unknown V4 variant: {variant!r} (expected 'V4A', 'V4B', or 'V4C')")


def estimate_variant_flops(model: nn.Module, hist_len: int = 52) -> dict[str, float]:
    """Exact theoretical forward & training (3x fwd) FLOPs per position for V4A, V4B, or V4C."""
    cfg = model.cfg
    if isinstance(model, PlayBeliefTransformerV4):
        return estimate_teacher_flops(cfg, hist_len=hist_len)

    D = cfg.d_model
    F_dim = cfg.d_ff
    S_c = cfg.card_seq_len
    S_h = cfg.hist_seq_len(hist_len)

    head_flops = (
        2 * 52 * (D * (D // 2) + (D // 2) * 1)
        + 2 * (D * NUM_VALUE_LOGITS)
        + 2 * ((D + NUM_STUDENT_SCORE_CTX) * cfg.utility_hidden + cfg.utility_hidden * 4)
        + 2 * 52 * (D * (D // 2) + (D // 2) * 3)
        + (2 * 52 * (D * (D // 2) + (D // 2) * 1) if cfg.with_pass_head else 0)
    )

    if isinstance(model, CardActionCrossTransformer):
        c_self = cfg.n_layers * (2 * S_c * (4 * D * D) + 4 * S_c * S_c * D)
        a_self = cfg.n_layers * (2 * S_h * (4 * D * D) + 4 * S_h * S_h * D)
        c2a = cfg.n_layers * (2 * S_c * (2 * D * D) + 2 * S_h * (2 * D * D) + 4 * S_c * S_h * D)
        a2c = cfg.n_layers * (2 * S_h * (2 * D * D) + 2 * S_c * (2 * D * D) + 4 * S_h * S_c * D)
        ffns = cfg.n_layers * (2 * (S_c + S_h) * (3 * D * F_dim))
        enc = (
            2 * 52 * (10 * D)
            + 2 * hist_len * (4 * D)
            + 2 * (NUM_TEACHER_GLOBAL_FEATURES * D + D * D)
            + 2 * (4 * D * D)
        )
        fwd_flops = float(c_self + a_self + c2a + a2c + ffns + enc + head_flops)
    elif isinstance(model, SuitEquivariantAxialHybrid):
        # Stem: 3 blocks on 4x13=52 cells (conv 1x3 + 3 linear D->D + out_proj D->D + film)
        stem = cfg.n_stem_blocks * (
            2 * 52 * (3 * D * D)          # conv_rank (1x3)
            + 2 * 52 * (D * D)            # proj_local
            + 2 * 13 * (D * D)            # proj_suit_mean
            + 2 * 4 * (D * D)             # proj_rank_mean
            + 2 * 52 * (D * D)            # out_proj
            + 2 * (D * 2 * D)             # film
        )
        # Axial: rank attn (4 suits x 16 tokens) + suit attn (13 ranks x 4 tokens) + SwiGLU (52 tokens)
        axial = cfg.n_axial_layers * (
            4 * (2 * 16 * (4 * D * D) + 4 * 16 * 16 * D)
            + 13 * (2 * 4 * (4 * D * D) + 4 * 4 * 4 * D)
            + 2 * 52 * (3 * D * F_dim)
        )
        # History encoder
        hist = cfg.n_hist_layers * (2 * S_h * (4 * D * D) + 4 * S_h * S_h * D + 2 * S_h * (3 * D * F_dim))
        # Global card + cross blocks
        card = cfg.n_card_layers * (
            2 * S_c * (4 * D * D) + 4 * S_c * S_c * D
            + 2 * S_c * (2 * D * D) + 2 * S_h * (2 * D * D) + 4 * S_c * S_h * D
            + 2 * S_c * (3 * D * F_dim)
        )
        enc = (
            2 * 52 * (cfg.grid_feat_dim * D)
            + 2 * hist_len * (4 * D)
            + 2 * (SuitEquivariantAxialHybrid.NUM_GLOBAL_INV * D + D * D)
            + 2 * (4 * D * D)
        )
        fwd_flops = float(stem + axial + hist + card + enc + head_flops)
    else:
        raise TypeError(f"Unsupported model type for FLOPs estimation: {type(model).__name__}")

    train_flops = 3.0 * fwd_flops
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
