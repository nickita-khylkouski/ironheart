//! IronHeart V4 INT8 SIMD Inference Engine (`PlayNetV4Student` + `PlayBeliefTransformerV4`).
//!
//! # IHBN v4 Binary Specification (Container Version 1, 16-Byte Aligned, IEEE CRC-32)
//!
//! All V4 models share the exact canonical `.ihbn` container format (`src/ml/ihbn.rs` / `ml/ihbn.py`):
//! - **32-byte header** (`LE`):
//!   - `[0..4]`   magic = `b"IHBN"`
//!   - `[4..6]`   version = `1u16`
//!   - `[6]`      model_kind: `2` (`MODEL_KIND_PLAY` for Student) or `4` (`MODEL_KIND_PLAY_TRANSFORMER` for Root Transformer)
//!   - `[7]`      quant = `1u8` (symmetric per-channel INT8)
//!   - `[8..12]`  schema = `0x0005_0001u32` (`OBS_SCHEMA`)
//!   - `[12..16]` rules_id (`1` = CardGamesIo100, `2` = PlayOk75Pairwise, `3` = PlayOk75Wta)
//!   - `[16..20]` arch_id:
//!     - `0x0001_0005` (`ARCH_ID_PLAY_V4`): `PlayNetV4Student` (`desc_count` = 10 or 11)
//!     - `0x0001_0006` (`ARCH_ID_PLAY_V4_TRANSFORMER`): `PlayBeliefTransformerV4` (`V4A`, `desc_count` >= 17)
//!     - `0x0001_0007` (`ARCH_ID_PLAY_V4C_AXIAL`): `SuitEquivariantAxialHybrid` (`V4C`, `desc_count` >= 20)
//!   - `[20..24]` desc_count (`u32`)
//!   - `[24..28]` file_len (`u32`, exact total byte length)
//!   - `[28..32]` crc32 (`u32`, IEEE CRC-32 over `[32..EOF)`)
//! - **Descriptor table** (`desc_count × 32` bytes starting at offset 32, `id = 0..desc_count`):
//!   - `[0..2]`   id (`u16`), `[2]` op (`u8`), `[3]` reserved (`0`)
//!   - `[4..8]`   rows (`u32`), `[8..12]` cols (`u32`)
//!   - `[12..16]` q_offset (`u32`), `[16..20]` scale_offset (`u32`), `[20..24]` bias_offset (`u32`)
//!   - `[24..28]` q_len (`u32`), `[28..32]` reserved (`0`)
//! - **Opcodes**:
//!   - `OP_EMBED_BAG = 1`: `q: i8[rows, cols]` (`q_len = rows*cols`), `scales: f32[cols]` (>0), `biases: f32[cols]`
//!   - `OP_AFFINE = 2`: `q: i8[rows, cols]` (`q_len = rows*cols`), `scales: f32[rows]` (>0), `biases: f32[rows]`
//!   - `OP_RMSNORM = 3`: `rows = 1`, `cols = dim`, `q_offset = 0`, `q_len = 0`, `scales: f32[1] = [eps]` (>0), `biases: f32[dim]` (weights)
//!   - `OP_META_U32 = 4`: `rows = 1`, `cols = n_words`, `q: u32[n_words]` (`q_len = n_words*4`), `scale_offset = 0`, `bias_offset = 0`
//!   - `OP_F32_TENSOR = 5`: `rows × cols` exact finite `f32` tensor in `bias_offset`, `q_offset = 0`, `q_len = 0`, `scale_offset = 0`
//! - Every non-empty payload is **16-byte aligned**, non-overlapping, with **strict zero padding** in all gaps.
//!
//! ## Layout A: `PlayNetV4Student` (`model_kind = 2`, `arch_id = 0x0001_0005`)
//! Exact 10 descriptors (without belief head) or 11 descriptors (with unified belief head):
//! - Desc 0  (`OP_EMBED_BAG`): `bag` `[14272, bag_d]` (default `bag_d = 256`) + CReLU
//! - Desc 1  (`OP_EMBED_BAG`): `trick_bag` `[2048, trick_bag_d]` (default `trick_bag_d = 64`) + CReLU
//! - Desc 2  (`OP_AFFINE`):    `l1` `[h1, bag_d + trick_bag_d]` (default `[256, 320]`) + CReLU
//! - Desc 3  (`OP_AFFINE`):    `l2` `[h2, h1]` (default `[192, 256]`) + CReLU
//! - Desc 4  (`OP_AFFINE`):    `l3` `[h3, h2]` (default `[128, 192]`) + CReLU
//! - Desc 5  (`OP_AFFINE`):    `policy` `[52, h3]`
//! - Desc 6  (`OP_AFFINE`):    `value` `[149, h3]`
//! - Desc 7  (`OP_AFFINE`):    `policy_tactical` `[24, h3]`
//! - Desc 8  (`OP_AFFINE`):    `util_res_h` `[util_h, h3 + 16]` (default `[64, 144]`) + CReLU
//! - Desc 9  (`OP_AFFINE`):    `util_res_out` `[4, util_h]`
//! - Desc 10 (`OP_AFFINE`, optional): `belief` `[156, h3]` (`[52, 3]` card-major rel-opponent logits)
//!
//! ## Layout B: `PlayBeliefTransformerV4` (`model_kind = 4`, `arch_id = 0x0001_0006`)
//! - Desc 0 (`OP_META_U32`, `1×16` u32s):
//!   `[format_rev=1, d_model, n_heads, d_ff, n_hist_layers, n_card_layers, max_history_len,
//!     qk_norm, utility_hidden, utility_mode (0=simplex,1=logit), use_tactical, has_belief_head,
//!     n_reg_tokens (0..=12; e.g. 3 for pad_seq_multiple=8 -> S_c=56), 0, 0, 0]`
//! - Embeddings & Projections: `suit_emb(5×D)`, `rank_emb(14×D)`, `card_emb(53×D)`,
//!   `card_actor_emb(5×D)`, `card_trick_emb(14×D)`, `card_pos_emb(5×D)`, `card_feat_proj(D×10)`,
//!   `[card_reg_tokens(n_reg_tokens×D) if n_reg_tokens > 0]`, `hist_cls_token(1×D)`,
//!   `hist_actor_emb(5×D)`, `hist_trick_emb(14×D)`, `hist_pos_emb(5×D)`, `hist_ord_emb(L×D)`,
//!   `hist_flag_proj(D×4)`, `global_encoder.0(D×66)`, `global_encoder.1(RMSNorm D)`, `global_encoder.3(D×D)`.
//! - Stage A (`n_hist_layers` blocks): `norm1(D)`, `qkv_proj(3D×D)`, `[q_norm(Dh), k_norm(Dh)]`,
//!   `out_proj(D×D)`, `norm2(D)`, `w_gate_up(2F×D)`, `w_down(D×F)`, followed by `hist_norm_out(D)`.
//! - Stage B (`n_card_layers` blocks): `norm_self(D)`, `self_qkv(3D×D)`, `[q_norm(Dh), k_norm(Dh)]`,
//!   `self_out(D×D)`, `norm_cross_q(D)`, `norm_cross_kv(D)`, `cross_q(D×D)`, `cross_kv(2D×D)`,
//!   `[q_norm(Dh), k_norm(Dh)]`, `cross_out(D×D)`, `norm_ffn(D)`, `w_gate_up(2F×D)`, `w_down(D×F)`,
//!   followed by `card_norm_out(D)`.
//! - Readout heads: `state_pool_proj.0(D×4D)`, `state_pool_proj.1(RMSNorm D)`,
//!   `policy_card_head.0(D/2×D)`, `policy_card_head.2(1×D/2)`, `[policy_tactical_head(24×D)]`,
//!   `value_factored_head(149×D)`, `utility_res_net.0(Uh×(D+16))`, `utility_res_net.1(RMSNorm Uh)`,
//!   `utility_res_net.3(4×Uh)`, `[belief_card_head.0(D/2×D), belief_card_head.2(3×D/2)]`.
//!
//! ## Layout C: `SuitEquivariantAxialHybrid` (`V4C`, `model_kind = 4`, `arch_id = 0x0001_0007`)
//! - Desc 0 (`OP_META_U32`, `1×20` u32s):
//!   `[format_rev=1, d_model, n_heads, d_ff, n_stem_blocks, n_axial_layers, n_hist_layers,
//!     n_card_layers, max_history_len, qk_norm, strict_cd_equivariance, utility_hidden,
//!     utility_mode (0=simplex,1=logit), use_tactical, has_belief_head, n_reg_tokens, 0, 0, 0, 0]`
//! - Grid & Global Input: `suit_role_emb(n_sr×D)`, `rank_emb(14×D)`, `card_actor_emb(5×D)`,
//!   `card_trick_emb(14×D)`, `card_pos_emb(5×D)`, `grid_in_proj(D×19)`, `global_inv_encoder.0(D×46)`,
//!   `global_inv_encoder.1(RMSNorm D)`, `global_inv_encoder.3(D×D)`, `[card_reg_tokens(n_reg×D)]`.
//! - Stage 1 (`n_stem_blocks` blocks): `norm1(D)`, `film(2D×D)`, `conv_rank(D×3D)`,
//!   `proj_local(D×D)`, `proj_suit_mean(D×D)`, `proj_rank_mean(D×D)`, `norm2(D)`, `out_proj(D×D)`.
//! - Stage 2 (`n_axial_layers` blocks): `suit_reg_tokens(3×D)`, `norm_rank(D)`, `rank_qkv(3D×D)`,
//!   `[rank_q_norm(Dh), rank_k_norm(Dh)]`, `rank_out(D×D)`, `norm_suit(D)`, `suit_qkv(3D×D)`,
//!   `[suit_q_norm(Dh), suit_k_norm(Dh)]`, `suit_out(D×D)`, `norm_ffn(D)`, `w_gate_up(2F×D)`, `w_down(D×F)`.
//! - Stage 3 (Suit-Equivariant History): `hist_cls_token(1×D)`, `hist_lead_role_emb(n_sr×D)`,
//!   `hist_role_emb(7×D)`, `hist_actor_emb(5×D)`, `hist_trick_emb(14×D)`, `hist_pos_emb(5×D)`,
//!   `hist_ord_emb(L×D)`, `hist_flag_proj(D×4)`, `hist_rel_suit_bias(F32 H×3)`,
//!   `cross_rel_suit_bias(F32 H×2)`, `n_hist_layers` history blocks, `hist_norm_out(D)`.
//! - Stage 4 (`n_card_layers` blocks): identical to Layout B Stage B + `card_norm_out(D)`.
//! - Readout heads: identical to Layout B.

use crate::bots::nnue::{
    NUM_PLAY_TACTICAL_FEATURES, NUM_VALUE_LOGITS, UtilityExpectationCache, add_tactical_dots_into,
    compose_value, outcome_context_from_obs,
};
use crate::ml::ihbn::{
    ARCH_ID_PLAY_V4_TRANSFORMER, ARCH_ID_PLAY_V4C_AXIAL, Descriptor, IhbnModel,
    MODEL_KIND_PLAY_TRANSFORMER, OP_AFFINE, OP_EMBED_BAG, OP_F32_TENSOR, OP_RMSNORM,
    dot_i8_signed_rhs127, dot4_i8_signed_rhs127, dot4x2_i8_signed_rhs127,
    dot4x4_i8_signed_rhs127, dot8x8_i8_signed_rhs127, has_fast_dot4x4_i8, has_fast_dot8x8_i8,
    round_ties_even,
};
use crate::ml::obs::{
    CanonicalObs, ModelRules, NUM_STUDENT_SCORE_CTX, NUM_TEACHER_GLOBAL_FEATURES,
    build_student_score_ctx, build_student_score_ctx_v13, build_v4_teacher_global_feats,
    build_v4_teacher_global_feats_v13,
};

/// Utility residual composition mode (mirrors `compose_utility_residual` in `ml/arch_v4_transformer.py`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum UtilityComposeMode {
    /// WTA / simplex: `softmax(log(clamp(base_u, 1e-6)) + residual)` -> sums to 1.0.
    Simplex = 0,
    /// General `[0, 1]` (e.g. PlayOK75 Pairwise where `sum(u) == 2.0`):
    /// `sigmoid(logit(clamp(base_u, 1e-6, 1 - 1e-6)) + residual)`.
    Logit = 1,
}

impl UtilityComposeMode {
    #[inline]
    pub const fn for_rules(rules: ModelRules) -> Self {
        match rules {
            ModelRules::CardGamesIo100 | ModelRules::PlayOk75Wta => Self::Simplex,
            ModelRules::PlayOk75Pairwise => Self::Logit,
        }
    }
    #[inline]
    pub const fn for_objective(objective: crate::core::MatchObjective) -> Self {
        match objective {
            crate::core::MatchObjective::WinnerTakeAll
            | crate::core::MatchObjective::PlayOkSharedFirst => Self::Simplex,
            crate::core::MatchObjective::PlayOkPairwise => Self::Logit,
        }
    }
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Simplex),
            1 => Some(Self::Logit),
            _ => None,
        }
    }
}

/// Compose baseline 144-bucket expected utility `base_u` with direct match-utility residual.
/// Exact mirror of `compose_utility_residual` in `ml/arch_v4_transformer.py`:
/// reduces to exact `base_u` when `residual == [0.0; 4]`.
#[inline]
pub fn compose_utility_residual(
    residual: [f32; 4],
    base_u: [f32; 4],
    mode: UtilityComposeMode,
) -> [f32; 4] {
    const EPS: f32 = 1e-6;
    match mode {
        UtilityComposeMode::Simplex => {
            let mut logits = [0.0f32; 4];
            let mut max_l = f32::NEG_INFINITY;
            for i in 0..4 {
                let l = base_u[i].max(EPS).ln() + residual[i];
                logits[i] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut exps = [0.0f32; 4];
            let mut sum = 0.0f32;
            for i in 0..4 {
                let e = (logits[i] - max_l).exp();
                exps[i] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.25 };
            [exps[0] * inv, exps[1] * inv, exps[2] * inv, exps[3] * inv]
        }
        UtilityComposeMode::Logit => {
            let mut out = [0.0f32; 4];
            for i in 0..4 {
                let p = base_u[i].clamp(EPS, 1.0 - EPS);
                let base_logit = p.ln() - (1.0 - p).ln();
                let z = base_logit + residual[i];
                out[i] = 1.0 / (1.0 + (-z).exp());
            }
            out
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ===========================================================================
// PlayBeliefTransformerV4: Zero-Alloc INT8 SIMD Engine
// ===========================================================================

/// Architecture family loaded into [`V4TransformerNet`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum V4TransformerArch {
    /// Layout B (`0x0001_0006`): `PlayBeliefTransformerV4` (`V4A`).
    V4A,
    /// Layout C (`0x0001_0007`): `SuitEquivariantAxialHybrid` (`V4C`).
    V4C,
}

/// Validated hyperparameters parsed from Desc 0 (`OP_META_U32`) of a V4 Transformer `.ihbn`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct V4TransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub n_hist_layers: usize,
    pub n_card_layers: usize,
    pub max_history_len: usize,
    pub qk_norm: bool,
    pub utility_hidden: usize,
    pub utility_mode: UtilityComposeMode,
    pub use_tactical_modulation: bool,
    pub has_belief_head: bool,
    /// Number of learned global register tokens (`n_global_tokens - 1`, e.g. `3` for `pad_seq_multiple=8` -> `S_c=56`).
    pub n_reg_tokens: usize,
}

impl V4TransformerConfig {
    #[inline]
    pub const fn n_global_tokens(&self) -> usize {
        1 + self.n_reg_tokens
    }

    #[inline]
    pub const fn card_seq_len(&self) -> usize {
        52 + self.n_global_tokens()
    }
}

/// Additional `V4C` (`SuitEquivariantAxialHybrid`) hyperparameters parsed from Layout C Desc 0.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct V4cAxialConfig {
    pub n_stem_blocks: usize,
    pub n_axial_layers: usize,
    pub strict_cd_equivariance: bool,
}

impl V4cAxialConfig {
    #[inline]
    pub const fn n_suit_roles(&self) -> usize {
        if self.strict_cd_equivariance { 4 } else { 5 }
    }

    #[inline]
    pub const fn suit_role(&self, suit: usize) -> usize {
        if self.strict_cd_equivariance {
            match suit {
                0 | 1 => 0, // Clubs & Diamonds share minor-suit role 0
                2 => 1,     // Spades
                3 => 2,     // Hearts
                _ => 3,     // Pad
            }
        } else {
            if suit < 4 { suit } else { 4 }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct HistBlockDescs {
    norm1: usize,
    qkv_proj: usize,
    q_norm: Option<usize>,
    k_norm: Option<usize>,
    out_proj: usize,
    norm2: usize,
    w_gate_up: usize,
    w_down: usize,
}

#[derive(Copy, Clone, Debug)]
struct CardBlockDescs {
    norm_self: usize,
    self_qkv: usize,
    self_q_norm: Option<usize>,
    self_k_norm: Option<usize>,
    self_out: usize,
    norm_cross_q: usize,
    norm_cross_kv: usize,
    cross_q: usize,
    cross_kv: usize,
    cross_q_norm: Option<usize>,
    cross_k_norm: Option<usize>,
    cross_out: usize,
    norm_ffn: usize,
    w_gate_up: usize,
    w_down: usize,
}

#[derive(Copy, Clone, Debug)]
struct StemBlockDescs {
    norm1: usize,
    film: usize,
    conv_rank: usize,
    proj_local: usize,
    proj_suit_mean: usize,
    proj_rank_mean: usize,
    norm2: usize,
    out_proj: usize,
}

#[derive(Copy, Clone, Debug)]
struct AxialBlockDescs {
    suit_reg_tokens: usize,
    norm_rank: usize,
    rank_qkv: usize,
    rank_q_norm: Option<usize>,
    rank_k_norm: Option<usize>,
    rank_out: usize,
    norm_suit: usize,
    suit_qkv: usize,
    suit_q_norm: Option<usize>,
    suit_k_norm: Option<usize>,
    suit_out: usize,
    norm_ffn: usize,
    w_gate_up: usize,
    w_down: usize,
}

#[derive(Copy, Clone, Debug)]
struct ReadoutHeadDescs {
    state_pool_0: usize,
    state_pool_1: usize,
    policy_card_0: usize,
    policy_card_2: usize,
    policy_tactical: Option<usize>,
    value_factored: usize,
    util_res_0: usize,
    util_res_1: usize,
    util_res_3: usize,
    belief_card_0: Option<usize>,
    belief_card_2: Option<usize>,
}

#[derive(Clone, Debug)]
struct TransformerLayout {
    suit_emb: usize,
    rank_emb: usize,
    card_emb: usize,
    card_actor_emb: usize,
    card_trick_emb: usize,
    card_pos_emb: usize,
    card_feat_proj: usize,
    card_reg_tokens: Option<usize>,
    hist_cls_token: usize,
    hist_actor_emb: usize,
    hist_trick_emb: usize,
    hist_pos_emb: usize,
    hist_ord_emb: usize,
    hist_flag_proj: usize,
    global_enc_0: usize,
    global_enc_1: usize,
    global_enc_3: usize,
    hist_blocks: Vec<HistBlockDescs>,
    hist_norm_out: usize,
    card_blocks: Vec<CardBlockDescs>,
    card_norm_out: usize,
    heads: ReadoutHeadDescs,
}

#[derive(Clone, Debug)]
struct V4cAxialLayout {
    suit_role_emb: usize,
    rank_emb: usize,
    card_actor_emb: usize,
    card_trick_emb: usize,
    card_pos_emb: usize,
    grid_in_proj: usize,
    global_inv_enc_0: usize,
    global_inv_enc_1: usize,
    global_inv_enc_3: usize,
    card_reg_tokens: Option<usize>,
    stem_blocks: Vec<StemBlockDescs>,
    axial_blocks: Vec<AxialBlockDescs>,
    hist_cls_token: usize,
    hist_lead_role_emb: usize,
    hist_role_emb: usize,
    hist_actor_emb: usize,
    hist_trick_emb: usize,
    hist_pos_emb: usize,
    hist_ord_emb: usize,
    hist_flag_proj: usize,
    hist_rel_suit_bias: Vec<f32>,
    cross_rel_suit_bias: Vec<f32>,
    hist_blocks: Vec<HistBlockDescs>,
    hist_norm_out: usize,
    card_blocks: Vec<CardBlockDescs>,
    card_norm_out: usize,
    heads: ReadoutHeadDescs,
}

#[derive(Clone, Debug)]
enum TransformerLayoutKind {
    V4A(TransformerLayout),
    V4C(V4cAxialLayout),
}

const V4C_NUM_GLOBAL_INV: usize = 46;

/// Reusable zero-allocation workspace for [`V4TransformerNet`].
/// Allocate once per thread/bot and pass `&mut scratch` to every root evaluation!
#[derive(Clone, Debug)]
pub struct V4TransformerScratch {
    arch: V4TransformerArch,
    d_model: usize,
    head_dim: usize,
    d_ff: usize,
    max_history_len: usize,
    card_seq_len: usize,
    utility_hidden: usize,
    hist_seq: Vec<f32>,
    card_seq: Vec<f32>,
    norm_buf: Vec<f32>,
    kv_norm_buf: Vec<f32>,
    q_act: Vec<i8>,
    s_act: Vec<f32>,
    qkv_buf: Vec<f32>,
    kv_buf: Vec<f32>,
    sdpa_k: Vec<f32>,
    sdpa_v: Vec<f32>,
    attn_out: Vec<f32>,
    attn_scores: Vec<f32>,
    ffn_gate_up: Vec<f32>,
    ffn_act: Vec<f32>,
    card_mid: Vec<f32>,
    pool_in: Vec<f32>,
    pooled: Vec<f32>,
    util_in: Vec<f32>,
    util_h: Vec<f32>,
    util_h_norm: Vec<f32>,
    // V4C-only reusable workspaces (empty for V4A -> zero extra memory overhead on V4A)
    v4c_film: Vec<f32>,
    v4c_win: Vec<f32>,
    v4c_h_act: Vec<f32>,
    v4c_suit_mean: Vec<f32>,
    v4c_suit_proj: Vec<f32>,
    v4c_rank_mean: Vec<f32>,
    v4c_rank_proj: Vec<f32>,
    v4c_axial_in: Vec<f32>,
    v4c_axial_out: Vec<f32>,
    v4c_hist_suit: [u8; 53],
    v4c_hist_lead: [u8; 53],
}

impl V4TransformerScratch {
    pub fn new(cfg: &V4TransformerConfig) -> Self {
        Self::new_for_arch(cfg, V4TransformerArch::V4A)
    }

    pub fn new_for_arch(cfg: &V4TransformerConfig, arch: V4TransformerArch) -> Self {
        let d = cfg.d_model;
        let dh = cfg.head_dim;
        let f = cfg.d_ff;
        let max_hist_seq = 1 + cfg.max_history_len;
        let card_seq_len = cfg.card_seq_len();
        let max_seq = match arch {
            V4TransformerArch::V4A => max_hist_seq.max(card_seq_len),
            // Stage 2 axial rank-attention batches 4 suits × 16 tokens = 64 tokens.
            V4TransformerArch::V4C => max_hist_seq.max(card_seq_len).max(64),
        };
        let max_k = (4 * d)
            .max(f)
            .max(d + NUM_STUDENT_SCORE_CTX)
            .max(NUM_TEACHER_GLOBAL_FEATURES)
            .max(cfg.utility_hidden);
        let is_v4c = arch == V4TransformerArch::V4C;
        Self {
            arch,
            d_model: d,
            head_dim: dh,
            d_ff: f,
            max_history_len: cfg.max_history_len,
            card_seq_len,
            utility_hidden: cfg.utility_hidden,
            hist_seq: vec![0.0; max_hist_seq * d],
            card_seq: vec![0.0; card_seq_len * d],
            norm_buf: vec![0.0; max_seq * d],
            kv_norm_buf: vec![0.0; max_hist_seq * d],
            q_act: vec![0i8; max_seq * max_k],
            s_act: vec![0.0; max_seq],
            qkv_buf: vec![0.0; max_seq * 3 * d],
            kv_buf: vec![0.0; max_hist_seq * 2 * d],
            sdpa_k: vec![0.0; max_seq * dh],
            sdpa_v: vec![0.0; max_seq * dh],
            attn_out: vec![0.0; max_seq * d],
            attn_scores: vec![0.0; max_seq],
            ffn_gate_up: vec![0.0; max_seq * 2 * f],
            ffn_act: vec![0.0; max_seq * f],
            card_mid: vec![0.0; 52 * (d / 2)],
            pool_in: vec![0.0; 4 * d],
            pooled: vec![0.0; d],
            util_in: vec![0.0; d + NUM_STUDENT_SCORE_CTX],
            util_h: vec![0.0; cfg.utility_hidden],
            util_h_norm: vec![0.0; cfg.utility_hidden],
            v4c_film: if is_v4c { vec![0.0; 2 * d] } else { Vec::new() },
            v4c_win: if is_v4c { vec![0.0; 52 * 3 * d] } else { Vec::new() },
            v4c_h_act: if is_v4c { vec![0.0; 52 * d] } else { Vec::new() },
            v4c_suit_mean: if is_v4c { vec![0.0; 13 * d] } else { Vec::new() },
            v4c_suit_proj: if is_v4c { vec![0.0; 13 * d] } else { Vec::new() },
            v4c_rank_mean: if is_v4c { vec![0.0; 4 * d] } else { Vec::new() },
            v4c_rank_proj: if is_v4c { vec![0.0; 4 * d] } else { Vec::new() },
            v4c_axial_in: if is_v4c { vec![0.0; 64 * d] } else { Vec::new() },
            v4c_axial_out: if is_v4c { vec![0.0; 64 * d] } else { Vec::new() },
            v4c_hist_suit: [4u8; 53],
            v4c_hist_lead: [4u8; 53],
        }
    }

    /// Returns `true` iff this workspace matches `cfg` with zero reallocation needed (for V4A).
    #[inline]
    pub fn matches_cfg(&self, cfg: &V4TransformerConfig) -> bool {
        self.d_model == cfg.d_model
            && self.head_dim == cfg.head_dim
            && self.d_ff == cfg.d_ff
            && self.max_history_len == cfg.max_history_len
            && self.card_seq_len == cfg.card_seq_len()
            && self.utility_hidden == cfg.utility_hidden
    }

    /// Returns `true` iff this workspace matches both architecture and shape of `net`.
    #[inline]
    pub fn matches_net(&self, net: &V4TransformerNet) -> bool {
        self.arch == net.arch && self.matches_cfg(&net.cfg)
    }

    /// Total workspace memory footprint in bytes.
    pub fn bytes_allocated(&self) -> usize {
        (self.hist_seq.capacity()
            + self.card_seq.capacity()
            + self.norm_buf.capacity()
            + self.kv_norm_buf.capacity()
            + self.s_act.capacity()
            + self.qkv_buf.capacity()
            + self.kv_buf.capacity()
            + self.sdpa_k.capacity()
            + self.sdpa_v.capacity()
            + self.attn_out.capacity()
            + self.attn_scores.capacity()
            + self.ffn_gate_up.capacity()
            + self.ffn_act.capacity()
            + self.card_mid.capacity()
            + self.pool_in.capacity()
            + self.pooled.capacity()
            + self.util_in.capacity()
            + self.util_h.capacity()
            + self.util_h_norm.capacity()
            + self.v4c_film.capacity()
            + self.v4c_win.capacity()
            + self.v4c_h_act.capacity()
            + self.v4c_suit_mean.capacity()
            + self.v4c_suit_proj.capacity()
            + self.v4c_rank_mean.capacity()
            + self.v4c_rank_proj.capacity()
            + self.v4c_axial_in.capacity()
            + self.v4c_axial_out.capacity())
            * std::mem::size_of::<f32>()
            + self.q_act.capacity()
    }
}

thread_local! {
    static V4_TRANSFORMER_TL_SCRATCH: std::cell::RefCell<Option<V4TransformerScratch>> =
        const { std::cell::RefCell::new(None) };
}

/// Complete forward output of [`V4TransformerNet`] at the search root.
#[derive(Clone, Debug)]
pub struct V4TransformerOutput {
    pub policy_logits: [f32; 52],
    pub policy_probs: [f32; 52],
    pub best_card: Option<usize>,
    pub value_logits: [f32; NUM_VALUE_LOGITS],
    pub base_u_rel: [f32; 4],
    pub utility_residual: [f32; 4],
    pub value_rel: [f32; 4],
    pub belief_logits: Option<[f32; 156]>,
}

impl V4TransformerOutput {
    /// Raw per-card opponent belief logits reshaped as `[[f32; 3]; 52]` (`[left, across, right]`).
    /// Preferred input for `PreparedBelief` (avoids softmax -> log round-trip precision loss).
    #[inline]
    pub fn belief_card_logits(&self) -> Option<[[f32; 3]; 52]> {
        let logits = self.belief_logits.as_ref()?;
        let mut out = [[0.0f32; 3]; 52];
        for c in 0..52 {
            out[c] = [logits[c * 3], logits[c * 3 + 1], logits[c * 3 + 2]];
        }
        Some(out)
    }

    /// Per-card 3-way softmax probabilities over the 3 relative opponents `[left, across, right]`.
    /// Returns uniform `[1/3; 3]` for all cards if the model has no belief head.
    pub fn belief_card_probs(&self) -> [[f32; 3]; 52] {
        let Some(logits) = &self.belief_logits else {
            return [[1.0 / 3.0; 3]; 52];
        };
        let mut probs = [[0.0f32; 3]; 52];
        for c in 0..52 {
            let l0 = logits[c * 3];
            let l1 = logits[c * 3 + 1];
            let l2 = logits[c * 3 + 2];
            let m = l0.max(l1).max(l2);
            let e0 = (l0 - m).exp();
            let e1 = (l1 - m).exp();
            let e2 = (l2 - m).exp();
            let sum = e0 + e1 + e2;
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                probs[c] = [e0 * inv, e1 * inv, e2 * inv];
            } else {
                probs[c] = [1.0 / 3.0; 3];
            }
        }
        probs
    }

    /// Masked softmax over `legal_mask` bits (`0..52`), zeroing all illegal cards.
    #[inline]
    pub fn legal_policy_probs(&self, legal_mask: u64) -> [f32; 52] {
        masked_softmax_52(&self.policy_logits, legal_mask).0
    }
}

/// Quantized INT8 SIMD V4 Root Transformer engine (`V4A` Layout B and native `V4C` Layout C).
#[derive(Clone, Debug)]
pub struct V4TransformerNet {
    pub model: IhbnModel,
    pub rules: ModelRules,
    pub arch: V4TransformerArch,
    pub cfg: V4TransformerConfig,
    pub v4c_cfg: Option<V4cAxialConfig>,
    util_res_flags: u32,
    grid_feat_dim: usize,
    layout: TransformerLayoutKind,
}

impl V4TransformerNet {
    /// Utility residual & score-context mode flag (`0` = legacy v12 standalone, `1` = v13 detached `base_u` residual + `2*tanh` clamp).
    #[inline]
    pub const fn util_res_flags(&self) -> u32 {
        self.util_res_flags
    }

    /// V4C per-card grid feature width (`19` for legacy v12, `20` for v13 with `is_2c_active`; `0` for V4A).
    #[inline]
    pub const fn grid_feat_dim(&self) -> usize {
        self.grid_feat_dim
    }

    pub fn from_ihbn_bytes(bytes: &[u8]) -> Result<Self, String> {
        let model = IhbnModel::load(bytes).map_err(|e| e.0)?;
        if model.model_kind != MODEL_KIND_PLAY_TRANSFORMER {
            return Err(format!(
                "v4_transformer: expected kind={MODEL_KIND_PLAY_TRANSFORMER}, got kind={} arch={:#x}",
                model.model_kind, model.arch_id
            ));
        }
        match model.arch_id {
            ARCH_ID_PLAY_V4_TRANSFORMER => Self::load_v4a(model),
            ARCH_ID_PLAY_V4C_AXIAL => Self::load_v4c(model),
            other => Err(format!(
                "v4_transformer: unsupported arch_id {other:#x} (expected {ARCH_ID_PLAY_V4_TRANSFORMER:#x} or {ARCH_ID_PLAY_V4C_AXIAL:#x})"
            )),
        }
    }

    fn validate_common_dims(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        n_hist_layers: usize,
        n_card_layers: usize,
        max_history_len: usize,
        utility_hidden: usize,
        n_reg_tokens: usize,
    ) -> Result<usize, String> {
        if d_model < 16
            || d_model > 1024
            || d_model % 2 != 0
            || n_heads == 0
            || d_model % n_heads != 0
        {
            return Err(format!(
                "v4_transformer: invalid d_model={d_model} / n_heads={n_heads}"
            ));
        }
        let head_dim = d_model / n_heads;
        if head_dim > 128 {
            return Err(format!(
                "v4_transformer: head_dim={head_dim} exceeds max (128)"
            ));
        }
        if d_ff < 16 || d_ff > 4096 {
            return Err(format!("v4_transformer: invalid d_ff={d_ff}"));
        }
        if n_hist_layers > 16 || n_card_layers > 16 {
            return Err("v4_transformer: layer count exceeds max (16)".into());
        }
        if max_history_len == 0 || max_history_len > 52 {
            return Err(format!(
                "v4_transformer: invalid max_history_len={max_history_len}"
            ));
        }
        if utility_hidden < 8 || utility_hidden > 1024 {
            return Err(format!(
                "v4_transformer: invalid utility_hidden={utility_hidden}"
            ));
        }
        if n_reg_tokens > 12 {
            return Err(format!(
                "v4_transformer: n_reg_tokens={n_reg_tokens} exceeds max (12)"
            ));
        }
        Ok(head_dim)
    }

    fn take_desc(
        model: &IhbnModel,
        cursor: &mut usize,
        op: u8,
        rows: usize,
        cols: usize,
        name: &str,
    ) -> Result<usize, String> {
        let id = *cursor;
        *cursor += 1;
        let d = model
            .descriptor(id)
            .map_err(|e| format!("v4_transformer: missing {name} (desc {id}): {e}"))?;
        if d.op != op || d.rows != rows || d.cols != cols {
            return Err(format!(
                "v4_transformer: {name} (desc {id}) got op={} {}x{}, expected op={op} {rows}x{cols}",
                d.op, d.rows, d.cols
            ));
        }
        Ok(id)
    }

    fn parse_hist_blocks(
        model: &IhbnModel,
        cursor: &mut usize,
        cfg: &V4TransformerConfig,
    ) -> Result<Vec<HistBlockDescs>, String> {
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let dh = cfg.head_dim;
        let mut hist_blocks = Vec::with_capacity(cfg.n_hist_layers);
        for l in 0..cfg.n_hist_layers {
            let norm1 = Self::take_desc(model, cursor, OP_RMSNORM, 1, d, &format!("hist[{l}].norm1"))?;
            let qkv_proj = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                3 * d,
                d,
                &format!("hist[{l}].attn.qkv_proj"),
            )?;
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("hist[{l}].attn.q_norm"),
                    )?),
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("hist[{l}].attn.k_norm"),
                    )?),
                )
            } else {
                (None, None)
            };
            let out_proj = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                d,
                &format!("hist[{l}].attn.out_proj"),
            )?;
            let norm2 = Self::take_desc(model, cursor, OP_RMSNORM, 1, d, &format!("hist[{l}].norm2"))?;
            let w_gate_up = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                2 * f,
                d,
                &format!("hist[{l}].ffn.w_gate_up"),
            )?;
            let w_down = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                f,
                &format!("hist[{l}].ffn.w_down"),
            )?;
            hist_blocks.push(HistBlockDescs {
                norm1,
                qkv_proj,
                q_norm,
                k_norm,
                out_proj,
                norm2,
                w_gate_up,
                w_down,
            });
        }
        Ok(hist_blocks)
    }

    fn parse_card_blocks(
        model: &IhbnModel,
        cursor: &mut usize,
        cfg: &V4TransformerConfig,
    ) -> Result<Vec<CardBlockDescs>, String> {
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let dh = cfg.head_dim;
        let mut card_blocks = Vec::with_capacity(cfg.n_card_layers);
        for l in 0..cfg.n_card_layers {
            let norm_self =
                Self::take_desc(model, cursor, OP_RMSNORM, 1, d, &format!("card[{l}].norm_self"))?;
            let self_qkv = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                3 * d,
                d,
                &format!("card[{l}].self_attn.qkv_proj"),
            )?;
            let (self_q_norm, self_k_norm) = if cfg.qk_norm {
                (
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("card[{l}].self_attn.q_norm"),
                    )?),
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("card[{l}].self_attn.k_norm"),
                    )?),
                )
            } else {
                (None, None)
            };
            let self_out = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                d,
                &format!("card[{l}].self_attn.out_proj"),
            )?;
            let norm_cross_q = Self::take_desc(
                model,
                cursor,
                OP_RMSNORM,
                1,
                d,
                &format!("card[{l}].norm_cross_q"),
            )?;
            let norm_cross_kv = Self::take_desc(
                model,
                cursor,
                OP_RMSNORM,
                1,
                d,
                &format!("card[{l}].norm_cross_kv"),
            )?;
            let cross_q = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                d,
                &format!("card[{l}].cross_attn.q_proj"),
            )?;
            let cross_kv = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                2 * d,
                d,
                &format!("card[{l}].cross_attn.kv_proj"),
            )?;
            let (cross_q_norm, cross_k_norm) = if cfg.qk_norm {
                (
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("card[{l}].cross_attn.q_norm"),
                    )?),
                    Some(Self::take_desc(
                        model,
                        cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("card[{l}].cross_attn.k_norm"),
                    )?),
                )
            } else {
                (None, None)
            };
            let cross_out = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                d,
                &format!("card[{l}].cross_attn.out_proj"),
            )?;
            let norm_ffn =
                Self::take_desc(model, cursor, OP_RMSNORM, 1, d, &format!("card[{l}].norm_ffn"))?;
            let w_gate_up = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                2 * f,
                d,
                &format!("card[{l}].ffn.w_gate_up"),
            )?;
            let w_down = Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                d,
                f,
                &format!("card[{l}].ffn.w_down"),
            )?;
            card_blocks.push(CardBlockDescs {
                norm_self,
                self_qkv,
                self_q_norm,
                self_k_norm,
                self_out,
                norm_cross_q,
                norm_cross_kv,
                cross_q,
                cross_kv,
                cross_q_norm,
                cross_k_norm,
                cross_out,
                norm_ffn,
                w_gate_up,
                w_down,
            });
        }
        Ok(card_blocks)
    }

    fn parse_readout_heads(
        model: &IhbnModel,
        cursor: &mut usize,
        cfg: &V4TransformerConfig,
    ) -> Result<ReadoutHeadDescs, String> {
        let d = cfg.d_model;
        let state_pool_0 = Self::take_desc(model, cursor, OP_AFFINE, d, 4 * d, "state_pool_proj.0")?;
        let state_pool_1 = Self::take_desc(model, cursor, OP_RMSNORM, 1, d, "state_pool_proj.1")?;
        let policy_card_0 =
            Self::take_desc(model, cursor, OP_AFFINE, d / 2, d, "policy_card_head.0")?;
        let policy_card_2 =
            Self::take_desc(model, cursor, OP_AFFINE, 1, d / 2, "policy_card_head.2")?;
        let policy_tactical = if cfg.use_tactical_modulation {
            Some(Self::take_desc(
                model,
                cursor,
                OP_AFFINE,
                NUM_PLAY_TACTICAL_FEATURES,
                d,
                "policy_tactical_head",
            )?)
        } else {
            None
        };
        let value_factored = Self::take_desc(
            model,
            cursor,
            OP_AFFINE,
            NUM_VALUE_LOGITS,
            d,
            "value_factored_head",
        )?;
        let util_res_0 = Self::take_desc(
            model,
            cursor,
            OP_AFFINE,
            cfg.utility_hidden,
            d + NUM_STUDENT_SCORE_CTX,
            "utility_res_net.0",
        )?;
        let util_res_1 =
            Self::take_desc(model, cursor, OP_RMSNORM, 1, cfg.utility_hidden, "utility_res_net.1")?;
        let util_res_3 =
            Self::take_desc(model, cursor, OP_AFFINE, 4, cfg.utility_hidden, "utility_res_net.3")?;
        let (belief_card_0, belief_card_2) = if cfg.has_belief_head {
            (
                Some(Self::take_desc(
                    model,
                    cursor,
                    OP_AFFINE,
                    d / 2,
                    d,
                    "belief_card_head.0",
                )?),
                Some(Self::take_desc(
                    model,
                    cursor,
                    OP_AFFINE,
                    3,
                    d / 2,
                    "belief_card_head.2",
                )?),
            )
        } else {
            (None, None)
        };
        Ok(ReadoutHeadDescs {
            state_pool_0,
            state_pool_1,
            policy_card_0,
            policy_card_2,
            policy_tactical,
            value_factored,
            util_res_0,
            util_res_1,
            util_res_3,
            belief_card_0,
            belief_card_2,
        })
    }

    fn load_v4a(model: IhbnModel) -> Result<Self, String> {
        let rules = ModelRules::from_u32(model.rules_id)
            .ok_or_else(|| format!("v4_transformer: unknown rules_id {}", model.rules_id))?;
        let meta = model.meta_u32(0).map_err(|e| e.0)?;
        if meta.len() < 16 {
            return Err(format!(
                "v4_transformer: desc 0 OP_META_U32 must have 16 u32 words, got {}",
                meta.len()
            ));
        }
        if meta[0] != 1 {
            return Err(format!("v4_transformer: unsupported format_rev {}", meta[0]));
        }
        let util_res_flags = match meta[13] {
            0 | 1 => meta[13],
            v => return Err(format!("v4_transformer: invalid util_res_flags {v}")),
        };
        if meta[14..16].iter().any(|&v| v != 0) {
            return Err("v4_transformer: reserved meta words [14..16] must be zero".into());
        }
        let d_model = meta[1] as usize;
        let n_heads = meta[2] as usize;
        let d_ff = meta[3] as usize;
        let n_hist_layers = meta[4] as usize;
        let n_card_layers = meta[5] as usize;
        let max_history_len = meta[6] as usize;
        let qk_norm = match meta[7] {
            0 => false,
            1 => true,
            v => return Err(format!("v4_transformer: invalid qk_norm flag {v}")),
        };
        let utility_hidden = meta[8] as usize;
        let utility_mode = UtilityComposeMode::from_u32(meta[9])
            .ok_or_else(|| format!("v4_transformer: invalid utility_mode {}", meta[9]))?;
        let use_tactical_modulation = match meta[10] {
            0 => false,
            1 => true,
            v => return Err(format!("v4_transformer: invalid use_tactical flag {v}")),
        };
        let has_belief_head = match meta[11] {
            0 => false,
            1 => true,
            v => return Err(format!("v4_transformer: invalid has_belief_head flag {v}")),
        };
        let n_reg_tokens = meta[12] as usize;
        let head_dim = Self::validate_common_dims(
            d_model,
            n_heads,
            d_ff,
            n_hist_layers,
            n_card_layers,
            max_history_len,
            utility_hidden,
            n_reg_tokens,
        )?;

        let cfg = V4TransformerConfig {
            d_model,
            n_heads,
            head_dim,
            d_ff,
            n_hist_layers,
            n_card_layers,
            max_history_len,
            qk_norm,
            utility_hidden,
            utility_mode,
            use_tactical_modulation,
            has_belief_head,
            n_reg_tokens,
        };

        let mut cursor = 1usize;
        let d = d_model;
        let suit_emb = Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "suit_emb")?;
        let rank_emb = Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "rank_emb")?;
        let card_emb = Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 53, d, "card_emb")?;
        let card_actor_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "card_actor_emb")?;
        let card_trick_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "card_trick_emb")?;
        let card_pos_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "card_pos_emb")?;
        let card_feat_proj =
            Self::take_desc(&model, &mut cursor, OP_AFFINE, d, 10, "card_feat_proj")?;
        let card_reg_tokens = if n_reg_tokens > 0 {
            Some(Self::take_desc(
                &model,
                &mut cursor,
                OP_EMBED_BAG,
                n_reg_tokens,
                d,
                "card_reg_tokens",
            )?)
        } else {
            None
        };
        let hist_cls_token =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 1, d, "hist_cls_token")?;
        let hist_actor_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "hist_actor_emb")?;
        let hist_trick_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "hist_trick_emb")?;
        let hist_pos_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "hist_pos_emb")?;
        let hist_ord_emb = Self::take_desc(
            &model,
            &mut cursor,
            OP_EMBED_BAG,
            max_history_len,
            d,
            "hist_ord_emb",
        )?;
        let hist_flag_proj =
            Self::take_desc(&model, &mut cursor, OP_AFFINE, d, 4, "hist_flag_proj")?;
        let global_enc_0 = Self::take_desc(
            &model,
            &mut cursor,
            OP_AFFINE,
            d,
            NUM_TEACHER_GLOBAL_FEATURES,
            "global_enc.0",
        )?;
        let global_enc_1 =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "global_enc.1")?;
        let global_enc_3 = Self::take_desc(&model, &mut cursor, OP_AFFINE, d, d, "global_enc.3")?;

        let hist_blocks = Self::parse_hist_blocks(&model, &mut cursor, &cfg)?;
        let hist_norm_out =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "hist_norm_out")?;
        let card_blocks = Self::parse_card_blocks(&model, &mut cursor, &cfg)?;
        let card_norm_out =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "card_norm_out")?;
        let heads = Self::parse_readout_heads(&model, &mut cursor, &cfg)?;

        if cursor != model.descriptors().len() {
            return Err(format!(
                "v4_transformer: descriptor count mismatch: expected {cursor}, got {}",
                model.descriptors().len()
            ));
        }

        Ok(Self {
            model,
            rules,
            arch: V4TransformerArch::V4A,
            cfg,
            v4c_cfg: None,
            util_res_flags,
            grid_feat_dim: 0,
            layout: TransformerLayoutKind::V4A(TransformerLayout {
                suit_emb,
                rank_emb,
                card_emb,
                card_actor_emb,
                card_trick_emb,
                card_pos_emb,
                card_feat_proj,
                card_reg_tokens,
                hist_cls_token,
                hist_actor_emb,
                hist_trick_emb,
                hist_pos_emb,
                hist_ord_emb,
                hist_flag_proj,
                global_enc_0,
                global_enc_1,
                global_enc_3,
                hist_blocks,
                hist_norm_out,
                card_blocks,
                card_norm_out,
                heads,
            }),
        })
    }

    fn load_v4c(model: IhbnModel) -> Result<Self, String> {
        let rules = ModelRules::from_u32(model.rules_id)
            .ok_or_else(|| format!("v4c_axial: unknown rules_id {}", model.rules_id))?;
        let meta = model.meta_u32(0).map_err(|e| e.0)?;
        if meta.len() < 20 {
            return Err(format!(
                "v4c_axial: desc 0 OP_META_U32 must have 20 u32 words, got {}",
                meta.len()
            ));
        }
        if meta[0] != 1 {
            return Err(format!("v4c_axial: unsupported format_rev {}", meta[0]));
        }
        let util_res_flags = match meta[16] {
            0 | 1 => meta[16],
            v => return Err(format!("v4c_axial: invalid util_res_flags {v}")),
        };
        let grid_feat_dim = match meta[17] {
            0 | 19 => 19usize,
            20 => 20usize,
            v => return Err(format!("v4c_axial: unsupported grid_feat_dim {v} (expected 0, 19, or 20)")),
        };
        if meta[18..20].iter().any(|&v| v != 0) {
            return Err("v4c_axial: reserved meta words [18..20] must be zero".into());
        }
        let d_model = meta[1] as usize;
        let n_heads = meta[2] as usize;
        let d_ff = meta[3] as usize;
        let n_stem_blocks = meta[4] as usize;
        let n_axial_layers = meta[5] as usize;
        let n_hist_layers = meta[6] as usize;
        let n_card_layers = meta[7] as usize;
        let max_history_len = meta[8] as usize;
        let qk_norm = match meta[9] {
            0 => false,
            1 => true,
            v => return Err(format!("v4c_axial: invalid qk_norm flag {v}")),
        };
        let strict_cd_equivariance = match meta[10] {
            0 => false,
            1 => true,
            v => return Err(format!("v4c_axial: invalid strict_cd_equivariance flag {v}")),
        };
        let utility_hidden = meta[11] as usize;
        let utility_mode = UtilityComposeMode::from_u32(meta[12])
            .ok_or_else(|| format!("v4c_axial: invalid utility_mode {}", meta[12]))?;
        let use_tactical_modulation = match meta[13] {
            0 => false,
            1 => true,
            v => return Err(format!("v4c_axial: invalid use_tactical flag {v}")),
        };
        let has_belief_head = match meta[14] {
            0 => false,
            1 => true,
            v => return Err(format!("v4c_axial: invalid has_belief_head flag {v}")),
        };
        let n_reg_tokens = meta[15] as usize;

        if n_stem_blocks > 16 || n_axial_layers > 16 {
            return Err("v4c_axial: stem/axial layer count exceeds max (16)".into());
        }
        let head_dim = Self::validate_common_dims(
            d_model,
            n_heads,
            d_ff,
            n_hist_layers,
            n_card_layers,
            max_history_len,
            utility_hidden,
            n_reg_tokens,
        )?;

        let cfg = V4TransformerConfig {
            d_model,
            n_heads,
            head_dim,
            d_ff,
            n_hist_layers,
            n_card_layers,
            max_history_len,
            qk_norm,
            utility_hidden,
            utility_mode,
            use_tactical_modulation,
            has_belief_head,
            n_reg_tokens,
        };
        let v4c_cfg = V4cAxialConfig {
            n_stem_blocks,
            n_axial_layers,
            strict_cd_equivariance,
        };

        let mut cursor = 1usize;
        let d = d_model;
        let f = d_ff;
        let dh = head_dim;
        let h = n_heads;
        let n_sr = v4c_cfg.n_suit_roles();

        // Grid & global inputs
        let suit_role_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, n_sr, d, "suit_role_emb")?;
        let rank_emb = Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "rank_emb")?;
        let card_actor_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "card_actor_emb")?;
        let card_trick_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "card_trick_emb")?;
        let card_pos_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "card_pos_emb")?;
        let grid_in_proj = Self::take_desc(
            &model,
            &mut cursor,
            OP_AFFINE,
            d,
            grid_feat_dim,
            "grid_in_proj",
        )?;
        let global_inv_enc_0 = Self::take_desc(
            &model,
            &mut cursor,
            OP_AFFINE,
            d,
            V4C_NUM_GLOBAL_INV,
            "global_inv_encoder.0",
        )?;
        let global_inv_enc_1 =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "global_inv_encoder.1")?;
        let global_inv_enc_3 =
            Self::take_desc(&model, &mut cursor, OP_AFFINE, d, d, "global_inv_encoder.3")?;
        let card_reg_tokens = if n_reg_tokens > 0 {
            Some(Self::take_desc(
                &model,
                &mut cursor,
                OP_EMBED_BAG,
                n_reg_tokens,
                d,
                "card_reg_tokens",
            )?)
        } else {
            None
        };

        // Stage 1: Suit-equivariant 4x13 ResNet stem
        let mut stem_blocks = Vec::with_capacity(n_stem_blocks);
        for l in 0..n_stem_blocks {
            let norm1 =
                Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, &format!("stem[{l}].norm1"))?;
            let film = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                2 * d,
                d,
                &format!("stem[{l}].film"),
            )?;
            let conv_rank = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                3 * d,
                &format!("stem[{l}].conv_rank"),
            )?;
            let proj_local = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("stem[{l}].proj_local"),
            )?;
            let proj_suit_mean = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("stem[{l}].proj_suit_mean"),
            )?;
            let proj_rank_mean = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("stem[{l}].proj_rank_mean"),
            )?;
            let norm2 =
                Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, &format!("stem[{l}].norm2"))?;
            let out_proj = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("stem[{l}].out_proj"),
            )?;
            stem_blocks.push(StemBlockDescs {
                norm1,
                film,
                conv_rank,
                proj_local,
                proj_suit_mean,
                proj_rank_mean,
                norm2,
                out_proj,
            });
        }

        // Stage 2: 4x13 Axial-Attention blocks
        let mut axial_blocks = Vec::with_capacity(n_axial_layers);
        for l in 0..n_axial_layers {
            let suit_reg_tokens = Self::take_desc(
                &model,
                &mut cursor,
                OP_EMBED_BAG,
                3,
                d,
                &format!("axial[{l}].suit_reg_tokens"),
            )?;
            let norm_rank = Self::take_desc(
                &model,
                &mut cursor,
                OP_RMSNORM,
                1,
                d,
                &format!("axial[{l}].norm_rank"),
            )?;
            let rank_qkv = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                3 * d,
                d,
                &format!("axial[{l}].rank_attn.qkv_proj"),
            )?;
            let (rank_q_norm, rank_k_norm) = if qk_norm {
                (
                    Some(Self::take_desc(
                        &model,
                        &mut cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("axial[{l}].rank_attn.q_norm"),
                    )?),
                    Some(Self::take_desc(
                        &model,
                        &mut cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("axial[{l}].rank_attn.k_norm"),
                    )?),
                )
            } else {
                (None, None)
            };
            let rank_out = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("axial[{l}].rank_attn.out_proj"),
            )?;
            let norm_suit = Self::take_desc(
                &model,
                &mut cursor,
                OP_RMSNORM,
                1,
                d,
                &format!("axial[{l}].norm_suit"),
            )?;
            let suit_qkv = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                3 * d,
                d,
                &format!("axial[{l}].suit_attn.qkv_proj"),
            )?;
            let (suit_q_norm, suit_k_norm) = if qk_norm {
                (
                    Some(Self::take_desc(
                        &model,
                        &mut cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("axial[{l}].suit_attn.q_norm"),
                    )?),
                    Some(Self::take_desc(
                        &model,
                        &mut cursor,
                        OP_RMSNORM,
                        1,
                        dh,
                        &format!("axial[{l}].suit_attn.k_norm"),
                    )?),
                )
            } else {
                (None, None)
            };
            let suit_out = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                d,
                &format!("axial[{l}].suit_attn.out_proj"),
            )?;
            let norm_ffn = Self::take_desc(
                &model,
                &mut cursor,
                OP_RMSNORM,
                1,
                d,
                &format!("axial[{l}].norm_ffn"),
            )?;
            let w_gate_up = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                2 * f,
                d,
                &format!("axial[{l}].ffn.w_gate_up"),
            )?;
            let w_down = Self::take_desc(
                &model,
                &mut cursor,
                OP_AFFINE,
                d,
                f,
                &format!("axial[{l}].ffn.w_down"),
            )?;
            axial_blocks.push(AxialBlockDescs {
                suit_reg_tokens,
                norm_rank,
                rank_qkv,
                rank_q_norm,
                rank_k_norm,
                rank_out,
                norm_suit,
                suit_qkv,
                suit_q_norm,
                suit_k_norm,
                suit_out,
                norm_ffn,
                w_gate_up,
                w_down,
            });
        }

        // Stage 3: Suit-equivariant history encoder + relative suit biases
        let hist_cls_token =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 1, d, "hist_cls_token")?;
        let hist_lead_role_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, n_sr, d, "hist_lead_role_emb")?;
        let hist_role_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 7, d, "hist_role_emb")?;
        let hist_actor_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "hist_actor_emb")?;
        let hist_trick_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 14, d, "hist_trick_emb")?;
        let hist_pos_emb =
            Self::take_desc(&model, &mut cursor, OP_EMBED_BAG, 5, d, "hist_pos_emb")?;
        let hist_ord_emb = Self::take_desc(
            &model,
            &mut cursor,
            OP_EMBED_BAG,
            max_history_len,
            d,
            "hist_ord_emb",
        )?;
        let hist_flag_proj =
            Self::take_desc(&model, &mut cursor, OP_AFFINE, d, 4, "hist_flag_proj")?;
        let hist_rel_suit_bias_id =
            Self::take_desc(&model, &mut cursor, OP_F32_TENSOR, h, 3, "hist_rel_suit_bias")?;
        let cross_rel_suit_bias_id =
            Self::take_desc(&model, &mut cursor, OP_F32_TENSOR, h, 2, "cross_rel_suit_bias")?;
        let hist_rel_suit_bias = model
            .f32_tensor(hist_rel_suit_bias_id)
            .map_err(|e| format!("v4c_axial: hist_rel_suit_bias: {e}"))?;
        let cross_rel_suit_bias = model
            .f32_tensor(cross_rel_suit_bias_id)
            .map_err(|e| format!("v4c_axial: cross_rel_suit_bias: {e}"))?;

        let hist_blocks = Self::parse_hist_blocks(&model, &mut cursor, &cfg)?;
        let hist_norm_out =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "hist_norm_out")?;

        // Stage 4: Global card self-attention + suit-equivariant history cross-attention
        let card_blocks = Self::parse_card_blocks(&model, &mut cursor, &cfg)?;
        let card_norm_out =
            Self::take_desc(&model, &mut cursor, OP_RMSNORM, 1, d, "card_norm_out")?;
        let heads = Self::parse_readout_heads(&model, &mut cursor, &cfg)?;

        if cursor != model.descriptors().len() {
            return Err(format!(
                "v4c_axial: descriptor count mismatch: expected {cursor}, got {}",
                model.descriptors().len()
            ));
        }

        Ok(Self {
            model,
            rules,
            arch: V4TransformerArch::V4C,
            cfg,
            v4c_cfg: Some(v4c_cfg),
            util_res_flags,
            grid_feat_dim,
            layout: TransformerLayoutKind::V4C(V4cAxialLayout {
                suit_role_emb,
                rank_emb,
                card_actor_emb,
                card_trick_emb,
                card_pos_emb,
                grid_in_proj,
                global_inv_enc_0,
                global_inv_enc_1,
                global_inv_enc_3,
                card_reg_tokens,
                stem_blocks,
                axial_blocks,
                hist_cls_token,
                hist_lead_role_emb,
                hist_role_emb,
                hist_actor_emb,
                hist_trick_emb,
                hist_pos_emb,
                hist_ord_emb,
                hist_flag_proj,
                hist_rel_suit_bias,
                cross_rel_suit_bias,
                hist_blocks,
                hist_norm_out,
                card_blocks,
                card_norm_out,
                heads,
            }),
        })
    }

    pub fn make_scratch(&self) -> V4TransformerScratch {
        V4TransformerScratch::new_for_arch(&self.cfg, self.arch)
    }

    /// Quantize `n_tokens` contiguous `f32` vectors of length `k` into `q_act[0..n_tokens*k]`
    /// (`-127..=127`) and per-token scale `s_act[0..n_tokens]`.
    /// SIMD fast paths (AVX2 & ARM64 NEON) use IEEE-754 round-ties-to-even (`_mm256_round_ps` /
    /// `vrndnq_f32`) and are bit-exact with scalar `round_ties_even`.
    #[inline]
    fn quantize_tokens_dynamic(
        x: &[f32],
        n_tokens: usize,
        k: usize,
        q_act: &mut [i8],
        s_act: &mut [f32],
    ) {
        for t in 0..n_tokens {
            let src = &x[t * k..(t + 1) * k];
            let dst = &mut q_act[t * k..(t + 1) * k];
            let max_abs = Self::max_abs_f32_fast(src);
            if max_abs == 0.0 {
                s_act[t] = 1.0;
                dst.fill(0);
            } else {
                let s = max_abs / 127.0;
                let inv_s = 127.0 / max_abs;
                s_act[t] = s;
                Self::quantize_row_i8_fast(src, inv_s, dst);
            }
        }
    }

    #[inline(always)]
    fn max_abs_f32_fast(src: &[f32]) -> f32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = src.len();
            let sign_mask = _mm256_set1_ps(-0.0f32);
            let mut m0 = _mm256_setzero_ps();
            let mut m1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src.as_ptr().add(i)));
                let v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src.as_ptr().add(i + 8)));
                m0 = _mm256_max_ps(m0, v0);
                m1 = _mm256_max_ps(m1, v1);
                i += 16;
            }
            m0 = _mm256_max_ps(m0, m1);
            while i + 8 <= n {
                let v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src.as_ptr().add(i)));
                m0 = _mm256_max_ps(m0, v0);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(m0, 1);
            let lo = _mm256_castps256_ps128(m0);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
            let m1s = _mm_max_ss(m2, _mm_movehl_ps(m2, m2));
            let mut max_abs = _mm_cvtss_f32(m1s);
            while i < n {
                let a = (*src.get_unchecked(i)).abs();
                if a > max_abs {
                    max_abs = a;
                }
                i += 1;
            }
            return max_abs;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = src.len();
            let mut m0 = vdupq_n_f32(0.0);
            let mut m1 = vdupq_n_f32(0.0);
            let mut m2 = vdupq_n_f32(0.0);
            let mut m3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(src.as_ptr().add(i))));
                m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 4))));
                m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 8))));
                m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 12))));
                i += 16;
            }
            m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
            while i + 4 <= n {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(src.as_ptr().add(i))));
                i += 4;
            }
            let mut max_abs = vmaxvq_f32(m0);
            while i < n {
                let a = (*src.get_unchecked(i)).abs();
                if a > max_abs {
                    max_abs = a;
                }
                i += 1;
            }
            return max_abs;
        }
        #[allow(unreachable_code)]
        {
            let mut max_abs = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            max_abs
        }
    }

    #[inline(always)]
    fn quantize_row_i8_fast(src: &[f32], inv_s: f32, dst: &mut [i8]) {
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = src.len();
            let vinv = _mm256_set1_ps(inv_s);
            let vmin = _mm256_set1_ps(-127.0);
            let vmax = _mm256_set1_ps(127.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let f0 = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), vinv);
                let f1 = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i + 8)), vinv);
                let r0 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        vmin,
                    ),
                    vmax,
                );
                let r1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps(f1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        vmin,
                    ),
                    vmax,
                );
                let q0 = _mm256_cvttps_epi32(r0);
                let q1 = _mm256_cvttps_epi32(r1);
                let p16_0 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q0),
                    _mm256_extracti128_si256(q0, 1),
                );
                let p16_1 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q1),
                    _mm256_extracti128_si256(q1, 1),
                );
                let p8 = _mm_packs_epi16(p16_0, p16_1);
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, p8);
                i += 16;
            }
            while i + 8 <= n {
                let f0 = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), vinv);
                let r0 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        vmin,
                    ),
                    vmax,
                );
                let q0 = _mm256_cvttps_epi32(r0);
                let p16 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q0),
                    _mm256_extracti128_si256(q0, 1),
                );
                let p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(dst.as_mut_ptr().add(i) as *mut __m128i, p8);
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    round_ties_even(*src.get_unchecked(i) * inv_s).clamp(-127.0, 127.0) as i8;
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = src.len();
            let vinv = vdupq_n_f32(inv_s);
            let vmin = vdupq_n_f32(-127.0);
            let vmax = vdupq_n_f32(127.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let q0 = vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), vinv)), vmin),
                    vmax,
                ));
                let q1 = vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 4)), vinv)),
                        vmin,
                    ),
                    vmax,
                ));
                let q2 = vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 8)), vinv)),
                        vmin,
                    ),
                    vmax,
                ));
                let q3 = vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 12)), vinv)),
                        vmin,
                    ),
                    vmax,
                ));
                let p16_0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                let p16_1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                let p8 = vcombine_s8(vqmovn_s16(p16_0), vqmovn_s16(p16_1));
                vst1q_s8(dst.as_mut_ptr().add(i), p8);
                i += 16;
            }
            while i + 4 <= n {
                let q0 = vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), vinv)), vmin),
                    vmax,
                ));
                let p16 = vqmovn_s32(q0);
                let p8 = vqmovn_s16(vcombine_s16(p16, p16));
                let lane = vget_lane_u32(vreinterpret_u32_s8(p8), 0);
                std::ptr::write_unaligned(dst.as_mut_ptr().add(i) as *mut u32, lane);
                i += 4;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    round_ties_even(*src.get_unchecked(i) * inv_s).clamp(-127.0, 127.0) as i8;
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for i in 0..src.len() {
                dst[i] = round_ties_even(src[i] * inv_s).clamp(-127.0, 127.0) as i8;
            }
        }
    }

    /// Batched INT8 SIMD linear layer: `out[t, r] = bias[r] + dot_i8(W[r], q_x[t]) * (scale_w[r] * s_x[t])`
    /// (or `+=` when `ADD_RESIDUAL = true`). Zero heap allocations.
    fn linear_i8_batched<const ADD_RESIDUAL: bool>(
        &self,
        desc_id: usize,
        x: &[f32],
        n_tokens: usize,
        q_act: &mut [i8],
        s_act: &mut [f32],
        out: &mut [f32],
    ) {
        let d: Descriptor = *self.model.descriptor(desc_id).expect("valid desc");
        let rows = d.rows;
        let k = d.cols;
        debug_assert_eq!(d.op, OP_AFFINE);
        debug_assert!(x.len() >= n_tokens * k);
        debug_assert!(out.len() >= n_tokens * rows);

        Self::quantize_tokens_dynamic(x, n_tokens, k, q_act, s_act);

        // Weight-stationary tiling: outer loop over weight blocks (streamed ONCE from L2/L3,
        // scales/biases loaded ONCE), inner loop over L1-resident quantized tokens:
        // - ARM64 i8mm (`smmla`): 8×8 weight-by-token tiles (1024 MACs / 16B step)
        // - x86_64 AVX-512 VNNI (`vpdpbusd`) & ARM64 `sdot`: 4×4 tiles
        // - x86_64 AVX2: 4×2 tiles
        // Epilogue writes `dt` outer / `dr` inner so every token gets a contiguous 16B/32B store!
        let use_8x8 = has_fast_dot8x8_i8() && n_tokens >= 8;
        let use_4x4 = has_fast_dot4x4_i8();
        let mut r = 0usize;

        if use_8x8 {
            while r + 8 <= rows {
                let ws = [
                    self.model.q_row(&d, r),
                    self.model.q_row(&d, r + 1),
                    self.model.q_row(&d, r + 2),
                    self.model.q_row(&d, r + 3),
                    self.model.q_row(&d, r + 4),
                    self.model.q_row(&d, r + 5),
                    self.model.q_row(&d, r + 6),
                    self.model.q_row(&d, r + 7),
                ];
                let sw = [
                    self.model.scale(&d, r),
                    self.model.scale(&d, r + 1),
                    self.model.scale(&d, r + 2),
                    self.model.scale(&d, r + 3),
                    self.model.scale(&d, r + 4),
                    self.model.scale(&d, r + 5),
                    self.model.scale(&d, r + 6),
                    self.model.scale(&d, r + 7),
                ];
                let bw = [
                    self.model.bias(&d, r),
                    self.model.bias(&d, r + 1),
                    self.model.bias(&d, r + 2),
                    self.model.bias(&d, r + 3),
                    self.model.bias(&d, r + 4),
                    self.model.bias(&d, r + 5),
                    self.model.bias(&d, r + 6),
                    self.model.bias(&d, r + 7),
                ];

                let mut t = 0usize;
                while t + 8 <= n_tokens {
                    let xs = [
                        &q_act[t * k..(t + 1) * k],
                        &q_act[(t + 1) * k..(t + 2) * k],
                        &q_act[(t + 2) * k..(t + 3) * k],
                        &q_act[(t + 3) * k..(t + 4) * k],
                        &q_act[(t + 4) * k..(t + 5) * k],
                        &q_act[(t + 5) * k..(t + 6) * k],
                        &q_act[(t + 6) * k..(t + 7) * k],
                        &q_act[(t + 7) * k..(t + 8) * k],
                    ];
                    let dots = dot8x8_i8_signed_rhs127(ws, xs);
                    for dt in 0..8 {
                        let base = (t + dt) * rows + r;
                        let sxt = s_act[t + dt];
                        let dst = &mut out[base..base + 8];
                        for dr in 0..8 {
                            let v = bw[dr] + (dots[dr][dt] as f32) * (sw[dr] * sxt);
                            if ADD_RESIDUAL {
                                dst[dr] += v;
                            } else {
                                dst[dr] = v;
                            }
                        }
                    }
                    t += 8;
                }
                while t + 4 <= n_tokens {
                    let x0 = &q_act[t * k..(t + 1) * k];
                    let x1 = &q_act[(t + 1) * k..(t + 2) * k];
                    let x2 = &q_act[(t + 2) * k..(t + 3) * k];
                    let x3 = &q_act[(t + 3) * k..(t + 4) * k];
                    let d0 = dot4x4_i8_signed_rhs127(ws[0], ws[1], ws[2], ws[3], x0, x1, x2, x3);
                    let d1 = dot4x4_i8_signed_rhs127(ws[4], ws[5], ws[6], ws[7], x0, x1, x2, x3);
                    for dt in 0..4 {
                        let base = (t + dt) * rows + r;
                        let sxt = s_act[t + dt];
                        let dst = &mut out[base..base + 8];
                        for dr in 0..4 {
                            let v0 = bw[dr] + (d0[dr][dt] as f32) * (sw[dr] * sxt);
                            let v1 = bw[dr + 4] + (d1[dr][dt] as f32) * (sw[dr + 4] * sxt);
                            if ADD_RESIDUAL {
                                dst[dr] += v0;
                                dst[dr + 4] += v1;
                            } else {
                                dst[dr] = v0;
                                dst[dr + 4] = v1;
                            }
                        }
                    }
                    t += 4;
                }
                while t + 2 <= n_tokens {
                    let x0 = &q_act[t * k..(t + 1) * k];
                    let x1 = &q_act[(t + 1) * k..(t + 2) * k];
                    let d0 = dot4x2_i8_signed_rhs127(ws[0], ws[1], ws[2], ws[3], x0, x1);
                    let d1 = dot4x2_i8_signed_rhs127(ws[4], ws[5], ws[6], ws[7], x0, x1);
                    for dt in 0..2 {
                        let base = (t + dt) * rows + r;
                        let sxt = s_act[t + dt];
                        let dst = &mut out[base..base + 8];
                        for dr in 0..4 {
                            let v0 = bw[dr] + (d0[dr][dt] as f32) * (sw[dr] * sxt);
                            let v1 = bw[dr + 4] + (d1[dr][dt] as f32) * (sw[dr + 4] * sxt);
                            if ADD_RESIDUAL {
                                dst[dr] += v0;
                                dst[dr + 4] += v1;
                            } else {
                                dst[dr] = v0;
                                dst[dr + 4] = v1;
                            }
                        }
                    }
                    t += 2;
                }
                if t < n_tokens {
                    let x0 = &q_act[t * k..(t + 1) * k];
                    let sx0 = s_act[t];
                    let d0 = dot4_i8_signed_rhs127(ws[0], ws[1], ws[2], ws[3], x0);
                    let d1 = dot4_i8_signed_rhs127(ws[4], ws[5], ws[6], ws[7], x0);
                    let base = t * rows + r;
                    let dst = &mut out[base..base + 8];
                    for dr in 0..4 {
                        let v0 = bw[dr] + (d0[dr] as f32) * (sw[dr] * sx0);
                        let v1 = bw[dr + 4] + (d1[dr] as f32) * (sw[dr + 4] * sx0);
                        if ADD_RESIDUAL {
                            dst[dr] += v0;
                            dst[dr + 4] += v1;
                        } else {
                            dst[dr] = v0;
                            dst[dr + 4] = v1;
                        }
                    }
                }
                r += 8;
            }
        }

        while r + 4 <= rows {
            let w0 = self.model.q_row(&d, r);
            let w1 = self.model.q_row(&d, r + 1);
            let w2 = self.model.q_row(&d, r + 2);
            let w3 = self.model.q_row(&d, r + 3);
            let sw = [
                self.model.scale(&d, r),
                self.model.scale(&d, r + 1),
                self.model.scale(&d, r + 2),
                self.model.scale(&d, r + 3),
            ];
            let bw = [
                self.model.bias(&d, r),
                self.model.bias(&d, r + 1),
                self.model.bias(&d, r + 2),
                self.model.bias(&d, r + 3),
            ];

            let mut t = 0usize;
            if use_4x4 {
                while t + 4 <= n_tokens {
                    let x0 = &q_act[t * k..(t + 1) * k];
                    let x1 = &q_act[(t + 1) * k..(t + 2) * k];
                    let x2 = &q_act[(t + 2) * k..(t + 3) * k];
                    let x3 = &q_act[(t + 3) * k..(t + 4) * k];
                    let dots = dot4x4_i8_signed_rhs127(w0, w1, w2, w3, x0, x1, x2, x3);
                    for dt in 0..4 {
                        let base = (t + dt) * rows + r;
                        let sxt = s_act[t + dt];
                        let dst = &mut out[base..base + 4];
                        let v0 = bw[0] + (dots[0][dt] as f32) * (sw[0] * sxt);
                        let v1 = bw[1] + (dots[1][dt] as f32) * (sw[1] * sxt);
                        let v2 = bw[2] + (dots[2][dt] as f32) * (sw[2] * sxt);
                        let v3 = bw[3] + (dots[3][dt] as f32) * (sw[3] * sxt);
                        if ADD_RESIDUAL {
                            dst[0] += v0;
                            dst[1] += v1;
                            dst[2] += v2;
                            dst[3] += v3;
                        } else {
                            dst[0] = v0;
                            dst[1] = v1;
                            dst[2] = v2;
                            dst[3] = v3;
                        }
                    }
                    t += 4;
                }
            }
            while t + 2 <= n_tokens {
                let x0 = &q_act[t * k..(t + 1) * k];
                let x1 = &q_act[(t + 1) * k..(t + 2) * k];
                let sx0 = s_act[t];
                let sx1 = s_act[t + 1];
                let dots = dot4x2_i8_signed_rhs127(w0, w1, w2, w3, x0, x1);
                let base0 = t * rows + r;
                let dst0 = &mut out[base0..base0 + 4];
                for dr in 0..4 {
                    let v0 = bw[dr] + (dots[dr][0] as f32) * (sw[dr] * sx0);
                    if ADD_RESIDUAL {
                        dst0[dr] += v0;
                    } else {
                        dst0[dr] = v0;
                    }
                }
                let base1 = (t + 1) * rows + r;
                let dst1 = &mut out[base1..base1 + 4];
                for dr in 0..4 {
                    let v1 = bw[dr] + (dots[dr][1] as f32) * (sw[dr] * sx1);
                    if ADD_RESIDUAL {
                        dst1[dr] += v1;
                    } else {
                        dst1[dr] = v1;
                    }
                }
                t += 2;
            }
            if t < n_tokens {
                let x0 = &q_act[t * k..(t + 1) * k];
                let sx0 = s_act[t];
                let dots = dot4_i8_signed_rhs127(w0, w1, w2, w3, x0);
                let base0 = t * rows + r;
                let dst0 = &mut out[base0..base0 + 4];
                for dr in 0..4 {
                    let v = bw[dr] + (dots[dr] as f32) * (sw[dr] * sx0);
                    if ADD_RESIDUAL {
                        dst0[dr] += v;
                    } else {
                        dst0[dr] = v;
                    }
                }
            }
            r += 4;
        }
        for row in r..rows {
            let wr = self.model.q_row(&d, row);
            let sw = self.model.scale(&d, row);
            let bw = self.model.bias(&d, row);
            for t in 0..n_tokens {
                let xt = &q_act[t * k..(t + 1) * k];
                let v = bw + (dot_i8_signed_rhs127(wr, xt) as f32) * (sw * s_act[t]);
                let idx = t * rows + row;
                if ADD_RESIDUAL {
                    out[idx] += v;
                } else {
                    out[idx] = v;
                }
            }
        }
    }

    #[inline(always)]
    fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = a.len();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
                acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
                let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
                let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
                acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
                i += 16;
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            while i + 8 <= n {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                acc0 = _mm256_fmadd_ps(va, vb, acc0);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(acc0, 1);
            let lo = _mm256_castps256_ps128(acc0);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let shuf2 = _mm_movehl_ps(shuf, s2);
            let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));
            while i < n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
                i += 1;
            }
            return sum;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = a.len();
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = vfmaq_f32(
                    acc0,
                    vld1q_f32(a.as_ptr().add(i)),
                    vld1q_f32(b.as_ptr().add(i)),
                );
                acc1 = vfmaq_f32(
                    acc1,
                    vld1q_f32(a.as_ptr().add(i + 4)),
                    vld1q_f32(b.as_ptr().add(i + 4)),
                );
                acc2 = vfmaq_f32(
                    acc2,
                    vld1q_f32(a.as_ptr().add(i + 8)),
                    vld1q_f32(b.as_ptr().add(i + 8)),
                );
                acc3 = vfmaq_f32(
                    acc3,
                    vld1q_f32(a.as_ptr().add(i + 12)),
                    vld1q_f32(b.as_ptr().add(i + 12)),
                );
                i += 16;
            }
            acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            while i + 4 <= n {
                acc0 = vfmaq_f32(
                    acc0,
                    vld1q_f32(a.as_ptr().add(i)),
                    vld1q_f32(b.as_ptr().add(i)),
                );
                i += 4;
            }
            let mut sum = vaddvq_f32(acc0);
            while i < n {
                sum += *a.get_unchecked(i) * *b.get_unchecked(i);
                i += 1;
            }
            return sum;
        }
        #[allow(unreachable_code)]
        {
            let mut dot = 0.0f32;
            for c in 0..a.len() {
                dot += a[c] * b[c];
            }
            dot
        }
    }

    #[inline(always)]
    fn axpy_f32_fast(out: &mut [f32], w: f32, v: &[f32]) {
        debug_assert_eq!(out.len(), v.len());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = out.len();
            let vw = _mm256_set1_ps(w);
            let mut i = 0usize;
            while i + 16 <= n {
                let o0 = _mm256_loadu_ps(out.as_ptr().add(i));
                let v0 = _mm256_loadu_ps(v.as_ptr().add(i));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, v0, o0));
                let o1 = _mm256_loadu_ps(out.as_ptr().add(i + 8));
                let v1 = _mm256_loadu_ps(v.as_ptr().add(i + 8));
                _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), _mm256_fmadd_ps(vw, v1, o1));
                i += 16;
            }
            while i + 8 <= n {
                let o0 = _mm256_loadu_ps(out.as_ptr().add(i));
                let v0 = _mm256_loadu_ps(v.as_ptr().add(i));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, v0, o0));
                i += 8;
            }
            while i < n {
                *out.get_unchecked_mut(i) += w * *v.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = out.len();
            let vw = vdupq_n_f32(w);
            let mut i = 0usize;
            while i + 16 <= n {
                let o0 = vld1q_f32(out.as_ptr().add(i));
                let v0 = vld1q_f32(v.as_ptr().add(i));
                vst1q_f32(out.as_mut_ptr().add(i), vfmaq_f32(o0, vw, v0));
                let o1 = vld1q_f32(out.as_ptr().add(i + 4));
                let v1 = vld1q_f32(v.as_ptr().add(i + 4));
                vst1q_f32(out.as_mut_ptr().add(i + 4), vfmaq_f32(o1, vw, v1));
                let o2 = vld1q_f32(out.as_ptr().add(i + 8));
                let v2 = vld1q_f32(v.as_ptr().add(i + 8));
                vst1q_f32(out.as_mut_ptr().add(i + 8), vfmaq_f32(o2, vw, v2));
                let o3 = vld1q_f32(out.as_ptr().add(i + 12));
                let v3 = vld1q_f32(v.as_ptr().add(i + 12));
                vst1q_f32(out.as_mut_ptr().add(i + 12), vfmaq_f32(o3, vw, v3));
                i += 16;
            }
            while i + 4 <= n {
                let o0 = vld1q_f32(out.as_ptr().add(i));
                let v0 = vld1q_f32(v.as_ptr().add(i));
                vst1q_f32(out.as_mut_ptr().add(i), vfmaq_f32(o0, vw, v0));
                i += 4;
            }
            while i < n {
                *out.get_unchecked_mut(i) += w * *v.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for c in 0..out.len() {
                out[c] += w * v[c];
            }
        }
    }

    /// Vectorized `dst[c] = src[c] * inv_rms * w[c]` (AVX2+FMA & ARM64 NEON).
    #[inline(always)]
    fn rmsnorm_scale_mul_fast(src: &[f32], w: &[f32], inv_rms: f32, dst: &mut [f32]) {
        debug_assert_eq!(src.len(), w.len());
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = src.len();
            let vs = _mm256_set1_ps(inv_rms);
            let mut i = 0usize;
            while i + 16 <= n {
                let s0 = _mm256_loadu_ps(src.as_ptr().add(i));
                let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(s0, vs), w0));
                let s1 = _mm256_loadu_ps(src.as_ptr().add(i + 8));
                let w1 = _mm256_loadu_ps(w.as_ptr().add(i + 8));
                _mm256_storeu_ps(
                    dst.as_mut_ptr().add(i + 8),
                    _mm256_mul_ps(_mm256_mul_ps(s1, vs), w1),
                );
                i += 16;
            }
            while i + 8 <= n {
                let s0 = _mm256_loadu_ps(src.as_ptr().add(i));
                let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(s0, vs), w0));
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *src.get_unchecked(i) * inv_rms * *w.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = src.len();
            let vs = vdupq_n_f32(inv_rms);
            let mut i = 0usize;
            while i + 16 <= n {
                let o0 = vmulq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), vs), vld1q_f32(w.as_ptr().add(i)));
                let o1 = vmulq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 4)), vs), vld1q_f32(w.as_ptr().add(i + 4)));
                let o2 = vmulq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 8)), vs), vld1q_f32(w.as_ptr().add(i + 8)));
                let o3 = vmulq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 12)), vs), vld1q_f32(w.as_ptr().add(i + 12)));
                vst1q_f32(dst.as_mut_ptr().add(i), o0);
                vst1q_f32(dst.as_mut_ptr().add(i + 4), o1);
                vst1q_f32(dst.as_mut_ptr().add(i + 8), o2);
                vst1q_f32(dst.as_mut_ptr().add(i + 12), o3);
                i += 16;
            }
            while i + 4 <= n {
                let o0 = vmulq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), vs), vld1q_f32(w.as_ptr().add(i)));
                vst1q_f32(dst.as_mut_ptr().add(i), o0);
                i += 4;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *src.get_unchecked(i) * inv_rms * *w.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for c in 0..src.len() {
                dst[c] = src[c] * inv_rms * w[c];
            }
        }
    }

    /// Vectorized in-place `buf[c] = buf[c] * inv_rms * w[c]` (AVX2+FMA & ARM64 NEON).
    #[inline(always)]
    fn rmsnorm_scale_mul_inplace_fast(buf: &mut [f32], w: &[f32], inv_rms: f32) {
        debug_assert_eq!(buf.len(), w.len());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let n = buf.len();
            let vs = _mm256_set1_ps(inv_rms);
            let mut i = 0usize;
            while i + 16 <= n {
                let b0 = _mm256_loadu_ps(buf.as_ptr().add(i));
                let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
                _mm256_storeu_ps(buf.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(b0, vs), w0));
                let b1 = _mm256_loadu_ps(buf.as_ptr().add(i + 8));
                let w1 = _mm256_loadu_ps(w.as_ptr().add(i + 8));
                _mm256_storeu_ps(
                    buf.as_mut_ptr().add(i + 8),
                    _mm256_mul_ps(_mm256_mul_ps(b1, vs), w1),
                );
                i += 16;
            }
            while i + 8 <= n {
                let b0 = _mm256_loadu_ps(buf.as_ptr().add(i));
                let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
                _mm256_storeu_ps(buf.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(b0, vs), w0));
                i += 8;
            }
            while i < n {
                *buf.get_unchecked_mut(i) =
                    *buf.get_unchecked(i) * inv_rms * *w.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let n = buf.len();
            let vs = vdupq_n_f32(inv_rms);
            let mut i = 0usize;
            while i + 16 <= n {
                let o0 = vmulq_f32(vmulq_f32(vld1q_f32(buf.as_ptr().add(i)), vs), vld1q_f32(w.as_ptr().add(i)));
                let o1 = vmulq_f32(vmulq_f32(vld1q_f32(buf.as_ptr().add(i + 4)), vs), vld1q_f32(w.as_ptr().add(i + 4)));
                let o2 = vmulq_f32(vmulq_f32(vld1q_f32(buf.as_ptr().add(i + 8)), vs), vld1q_f32(w.as_ptr().add(i + 8)));
                let o3 = vmulq_f32(vmulq_f32(vld1q_f32(buf.as_ptr().add(i + 12)), vs), vld1q_f32(w.as_ptr().add(i + 12)));
                vst1q_f32(buf.as_mut_ptr().add(i), o0);
                vst1q_f32(buf.as_mut_ptr().add(i + 4), o1);
                vst1q_f32(buf.as_mut_ptr().add(i + 8), o2);
                vst1q_f32(buf.as_mut_ptr().add(i + 12), o3);
                i += 16;
            }
            while i + 4 <= n {
                let o0 = vmulq_f32(vmulq_f32(vld1q_f32(buf.as_ptr().add(i)), vs), vld1q_f32(w.as_ptr().add(i)));
                vst1q_f32(buf.as_mut_ptr().add(i), o0);
                i += 4;
            }
            while i < n {
                *buf.get_unchecked_mut(i) =
                    *buf.get_unchecked(i) * inv_rms * *w.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for c in 0..buf.len() {
                buf[c] = buf[c] * inv_rms * w[c];
            }
        }
    }

    #[inline]
    fn rmsnorm_seq(&self, desc_id: usize, src: &[f32], n_tokens: usize, dst: &mut [f32]) {
        let d = self.cfg.d_model;
        let desc = self.model.descriptor(desc_id).expect("rmsnorm desc");
        let eps = self.model.scale(desc, 0);
        let inv_d = 1.0 / (d as f32);
        // Load RMSNorm weights once onto the stack (zero heap alloc, avoids repeated byte decoding).
        let mut w_stack = [0.0f32; 1024];
        let w = &mut w_stack[..d];
        for c in 0..d {
            w[c] = self.model.bias(desc, c);
        }
        for t in 0..n_tokens {
            let s = &src[t * d..(t + 1) * d];
            let o = &mut dst[t * d..(t + 1) * d];
            let sum_sq = Self::dot_f32_fast(s, s);
            let inv_rms = (sum_sq * inv_d + eps).sqrt().recip();
            Self::rmsnorm_scale_mul_fast(s, w, inv_rms, o);
        }
    }

    #[inline]
    fn rmsnorm_inplace(&self, desc_id: usize, buf: &mut [f32]) {
        let desc = self.model.descriptor(desc_id).expect("rmsnorm desc");
        let n = desc.cols;
        let eps = self.model.scale(desc, 0);
        let mut w_stack = [0.0f32; 1024];
        if n <= w_stack.len() {
            let w = &mut w_stack[..n];
            for c in 0..n {
                w[c] = self.model.bias(desc, c);
            }
            let sum_sq = Self::dot_f32_fast(&buf[..n], &buf[..n]);
            let inv_rms = (sum_sq / (n as f32) + eps).sqrt().recip();
            Self::rmsnorm_scale_mul_inplace_fast(&mut buf[..n], w, inv_rms);
        } else {
            let sum_sq = Self::dot_f32_fast(&buf[..n], &buf[..n]);
            let inv_rms = (sum_sq / (n as f32) + eps).sqrt().recip();
            for c in 0..n {
                buf[c] = buf[c] * inv_rms * self.model.bias(desc, c);
            }
        }
    }

    #[inline]
    fn rmsnorm_inplace_with_weights(buf: &mut [f32], w: &[f32], eps: f32) {
        let n = w.len();
        let sum_sq = Self::dot_f32_fast(&buf[..n], &buf[..n]);
        let inv_rms = (sum_sq / (n as f32) + eps).sqrt().recip();
        Self::rmsnorm_scale_mul_inplace_fast(&mut buf[..n], w, inv_rms);
    }

    /// Branchless degree-6 Cody-Waite `exp(x)` accurate to `< 2e-7` relative error over `[-87, 88]`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[inline(always)]
    unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        unsafe {
            let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0)), _mm256_set1_ps(-87.0));
            let k = _mm256_round_ps(
                _mm256_mul_ps(x, _mm256_set1_ps(1.442_695_040_888_963_4f32)),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
            );
            let r = _mm256_fnmadd_ps(
                k,
                _mm256_set1_ps(-2.121_944_40e-4f32),
                _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_359_375f32), x),
            );
            let mut p = _mm256_set1_ps(0.001_388_888_9f32);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008_333_334f32));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041_666_668f32));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166_666_67f32));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f32));
            p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
            let ki = _mm256_cvtps_epi32(k);
            let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
                23,
            ));
            _mm256_mul_ps(p, pow2k)
        }
    }

    /// Branchless degree-6 Cody-Waite `exp(x)` accurate to `< 2e-7` relative error over `[-87, 88]`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn fast_exp_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        unsafe {
            let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-87.0));
            let k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_040_888_963_4f32)));
            let r = vfmsq_f32(
                vfmsq_f32(x, k, vdupq_n_f32(0.693_359_375f32)),
                k,
                vdupq_n_f32(-2.121_944_40e-4f32),
            );
            let mut p = vdupq_n_f32(0.001_388_888_9f32);
            p = vfmaq_f32(vdupq_n_f32(0.008_333_334f32), p, r);
            p = vfmaq_f32(vdupq_n_f32(0.041_666_668f32), p, r);
            p = vfmaq_f32(vdupq_n_f32(0.166_666_67f32), p, r);
            p = vfmaq_f32(vdupq_n_f32(0.5f32), p, r);
            p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), p, vmulq_f32(r, r));
            let ki = vcvtq_s32_f32(k);
            let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
            vmulq_f32(p, pow2k)
        }
    }

    /// Vectorized in-place softmax over `scores[..]` given `max_s = max(scores)`.
    #[inline(always)]
    fn softmax_inplace_fast(scores: &mut [f32], max_s: f32) {
        let n = scores.len();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let vmax = _mm256_set1_ps(max_s);
            let mut vsum = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let s = _mm256_loadu_ps(scores.as_ptr().add(i));
                let e = Self::fast_exp_avx2(_mm256_sub_ps(s, vmax));
                _mm256_storeu_ps(scores.as_mut_ptr().add(i), e);
                vsum = _mm256_add_ps(vsum, e);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(vsum, 1);
            let lo = _mm256_castps256_ps128(vsum);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let mut sum_e = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
            while i < n {
                let e = (*scores.get_unchecked(i) - max_s).exp();
                *scores.get_unchecked_mut(i) = e;
                sum_e += e;
                i += 1;
            }
            let inv_sum = 1.0 / sum_e;
            let vinv = _mm256_set1_ps(inv_sum);
            let mut j = 0usize;
            while j + 8 <= n {
                let e = _mm256_loadu_ps(scores.as_ptr().add(j));
                _mm256_storeu_ps(scores.as_mut_ptr().add(j), _mm256_mul_ps(e, vinv));
                j += 8;
            }
            while j < n {
                *scores.get_unchecked_mut(j) *= inv_sum;
                j += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let vmax = vdupq_n_f32(max_s);
            let mut vsum0 = vdupq_n_f32(0.0);
            let mut vsum1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let e0 = Self::fast_exp_neon(vsubq_f32(vld1q_f32(scores.as_ptr().add(i)), vmax));
                let e1 =
                    Self::fast_exp_neon(vsubq_f32(vld1q_f32(scores.as_ptr().add(i + 4)), vmax));
                vst1q_f32(scores.as_mut_ptr().add(i), e0);
                vst1q_f32(scores.as_mut_ptr().add(i + 4), e1);
                vsum0 = vaddq_f32(vsum0, e0);
                vsum1 = vaddq_f32(vsum1, e1);
                i += 8;
            }
            while i + 4 <= n {
                let e0 = Self::fast_exp_neon(vsubq_f32(vld1q_f32(scores.as_ptr().add(i)), vmax));
                vst1q_f32(scores.as_mut_ptr().add(i), e0);
                vsum0 = vaddq_f32(vsum0, e0);
                i += 4;
            }
            let mut sum_e = vaddvq_f32(vaddq_f32(vsum0, vsum1));
            while i < n {
                let e = (*scores.get_unchecked(i) - max_s).exp();
                *scores.get_unchecked_mut(i) = e;
                sum_e += e;
                i += 1;
            }
            let inv_sum = 1.0 / sum_e;
            let vinv = vdupq_n_f32(inv_sum);
            let mut j = 0usize;
            while j + 8 <= n {
                vst1q_f32(
                    scores.as_mut_ptr().add(j),
                    vmulq_f32(vld1q_f32(scores.as_ptr().add(j)), vinv),
                );
                vst1q_f32(
                    scores.as_mut_ptr().add(j + 4),
                    vmulq_f32(vld1q_f32(scores.as_ptr().add(j + 4)), vinv),
                );
                j += 8;
            }
            while j + 4 <= n {
                vst1q_f32(
                    scores.as_mut_ptr().add(j),
                    vmulq_f32(vld1q_f32(scores.as_ptr().add(j)), vinv),
                );
                j += 4;
            }
            while j < n {
                *scores.get_unchecked_mut(j) *= inv_sum;
                j += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            let mut sum_e = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_s).exp();
                *s = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e;
            for s in scores.iter_mut() {
                *s *= inv_sum;
            }
        }
    }

    /// Vectorized fused SwiGLU: `dst[k] = silu(gate[k]) * up[k]` (AVX2+FMA & ARM64 NEON).
    #[inline(always)]
    fn swiglu_fast(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        debug_assert_eq!(gate.len(), up.len());
        debug_assert_eq!(gate.len(), dst.len());
        let n = gate.len();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let g = _mm256_loadu_ps(gate.as_ptr().add(i));
                let u = _mm256_loadu_ps(up.as_ptr().add(i));
                let e = Self::fast_exp_avx2(_mm256_sub_ps(zero, g));
                let res = _mm256_div_ps(_mm256_mul_ps(g, u), _mm256_add_ps(one, e));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), res);
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) = silu(*gate.get_unchecked(i)) * *up.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let one = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let g0 = vld1q_f32(gate.as_ptr().add(i));
                let u0 = vld1q_f32(up.as_ptr().add(i));
                let g1 = vld1q_f32(gate.as_ptr().add(i + 4));
                let u1 = vld1q_f32(up.as_ptr().add(i + 4));
                let e0 = Self::fast_exp_neon(vnegq_f32(g0));
                let e1 = Self::fast_exp_neon(vnegq_f32(g1));
                vst1q_f32(
                    dst.as_mut_ptr().add(i),
                    vdivq_f32(vmulq_f32(g0, u0), vaddq_f32(one, e0)),
                );
                vst1q_f32(
                    dst.as_mut_ptr().add(i + 4),
                    vdivq_f32(vmulq_f32(g1, u1), vaddq_f32(one, e1)),
                );
                i += 8;
            }
            while i + 4 <= n {
                let g0 = vld1q_f32(gate.as_ptr().add(i));
                let u0 = vld1q_f32(up.as_ptr().add(i));
                let e0 = Self::fast_exp_neon(vnegq_f32(g0));
                vst1q_f32(
                    dst.as_mut_ptr().add(i),
                    vdivq_f32(vmulq_f32(g0, u0), vaddq_f32(one, e0)),
                );
                i += 4;
            }
            while i < n {
                *dst.get_unchecked_mut(i) = silu(*gate.get_unchecked(i)) * *up.get_unchecked(i);
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for k in 0..n {
                dst[k] = silu(gate[k]) * up[k];
            }
        }
    }

    /// Vectorized in-place SiLU: `buf[k] = buf[k] / (1 + exp(-buf[k]))`.
    #[inline(always)]
    fn silu_inplace_fast(buf: &mut [f32]) {
        let n = buf.len();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        unsafe {
            use std::arch::x86_64::*;
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let x = _mm256_loadu_ps(buf.as_ptr().add(i));
                let e = Self::fast_exp_avx2(_mm256_sub_ps(zero, x));
                _mm256_storeu_ps(buf.as_mut_ptr().add(i), _mm256_div_ps(x, _mm256_add_ps(one, e)));
                i += 8;
            }
            while i < n {
                let v = *buf.get_unchecked(i);
                *buf.get_unchecked_mut(i) = silu(v);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let one = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let x0 = vld1q_f32(buf.as_ptr().add(i));
                let x1 = vld1q_f32(buf.as_ptr().add(i + 4));
                let e0 = Self::fast_exp_neon(vnegq_f32(x0));
                let e1 = Self::fast_exp_neon(vnegq_f32(x1));
                vst1q_f32(buf.as_mut_ptr().add(i), vdivq_f32(x0, vaddq_f32(one, e0)));
                vst1q_f32(buf.as_mut_ptr().add(i + 4), vdivq_f32(x1, vaddq_f32(one, e1)));
                i += 8;
            }
            while i + 4 <= n {
                let x0 = vld1q_f32(buf.as_ptr().add(i));
                let e0 = Self::fast_exp_neon(vnegq_f32(x0));
                vst1q_f32(buf.as_mut_ptr().add(i), vdivq_f32(x0, vaddq_f32(one, e0)));
                i += 4;
            }
            while i < n {
                let v = *buf.get_unchecked(i);
                *buf.get_unchecked_mut(i) = silu(v);
                i += 1;
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            for v in buf.iter_mut() {
                *v = silu(*v);
            }
        }
    }

    /// Register-blocked `scores[j] = dot(q, k_packed[j]) * scale` returning `max_j scores[j]`.
    /// Specialized for `dh == 64` (V4C D=384/D=512), `dh == 32` (Teacher-Full / Root-Small / Root-Med),
    /// and `dh == 16` (Nano): loads `q` ONCE into SIMD registers and processes 4 contiguous keys per iteration.
    #[inline(always)]
    fn sdpa_scores_row(
        q: &[f32],
        k_packed: &[f32],
        s_k: usize,
        dh: usize,
        scale: f32,
        scores: &mut [f32],
    ) -> f32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if dh == 64 {
            unsafe {
                use std::arch::x86_64::*;
                let qp = q.as_ptr();
                let q0 = _mm256_loadu_ps(qp);
                let q1 = _mm256_loadu_ps(qp.add(8));
                let q2 = _mm256_loadu_ps(qp.add(16));
                let q3 = _mm256_loadu_ps(qp.add(24));
                let q4 = _mm256_loadu_ps(qp.add(32));
                let q5 = _mm256_loadu_ps(qp.add(40));
                let q6 = _mm256_loadu_ps(qp.add(48));
                let q7 = _mm256_loadu_ps(qp.add(56));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale4 = _mm_set1_ps(scale);
                let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 64);
                    let mut c0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p0));
                    c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), c0);
                    c0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p0.add(16)), c0);
                    c0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p0.add(24)), c0);
                    c0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(p0.add(32)), c0);
                    c0 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(p0.add(40)), c0);
                    c0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(p0.add(48)), c0);
                    c0 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(p0.add(56)), c0);

                    let p1 = p0.add(64);
                    let mut c1 = _mm256_mul_ps(q0, _mm256_loadu_ps(p1));
                    c1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p1.add(8)), c1);
                    c1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p1.add(16)), c1);
                    c1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p1.add(24)), c1);
                    c1 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(p1.add(32)), c1);
                    c1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(p1.add(40)), c1);
                    c1 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(p1.add(48)), c1);
                    c1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(p1.add(56)), c1);

                    let p2 = p0.add(128);
                    let mut c2 = _mm256_mul_ps(q0, _mm256_loadu_ps(p2));
                    c2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p2.add(8)), c2);
                    c2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p2.add(16)), c2);
                    c2 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p2.add(24)), c2);
                    c2 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(p2.add(32)), c2);
                    c2 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(p2.add(40)), c2);
                    c2 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(p2.add(48)), c2);
                    c2 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(p2.add(56)), c2);

                    let p3 = p0.add(192);
                    let mut c3 = _mm256_mul_ps(q0, _mm256_loadu_ps(p3));
                    c3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p3.add(8)), c3);
                    c3 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p3.add(16)), c3);
                    c3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p3.add(24)), c3);
                    c3 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(p3.add(32)), c3);
                    c3 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(p3.add(40)), c3);
                    c3 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(p3.add(48)), c3);
                    c3 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(p3.add(56)), c3);

                    let h01 = _mm256_hadd_ps(c0, c1);
                    let h23 = _mm256_hadd_ps(c2, c3);
                    let h0123 = _mm256_hadd_ps(h01, h23);
                    let dots4 = _mm_mul_ps(
                        _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1)),
                        vscale4,
                    );
                    _mm_storeu_ps(sp.add(j), dots4);
                    vmax4 = _mm_max_ps(vmax4, dots4);
                    j += 4;
                }
                let m2 = _mm_max_ps(vmax4, _mm_movehdup_ps(vmax4));
                let mut max_s = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
                while j < s_k {
                    let p0 = kp.add(j * 64);
                    let mut c0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p0));
                    c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), c0);
                    c0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p0.add(16)), c0);
                    c0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p0.add(24)), c0);
                    c0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(p0.add(32)), c0);
                    c0 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(p0.add(40)), c0);
                    c0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(p0.add(48)), c0);
                    c0 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(p0.add(56)), c0);
                    let s4 = _mm_add_ps(_mm256_castps256_ps128(c0), _mm256_extractf128_ps(c0, 1));
                    let shuf = _mm_movehdup_ps(s4);
                    let s2 = _mm_add_ps(s4, shuf);
                    let s = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2))) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        } else if dh == 32 {
            unsafe {
                use std::arch::x86_64::*;
                let qp = q.as_ptr();
                let q0 = _mm256_loadu_ps(qp);
                let q1 = _mm256_loadu_ps(qp.add(8));
                let q2 = _mm256_loadu_ps(qp.add(16));
                let q3 = _mm256_loadu_ps(qp.add(24));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale4 = _mm_set1_ps(scale);
                let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 32);
                    let mut c0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p0));
                    c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), c0);
                    c0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p0.add(16)), c0);
                    c0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p0.add(24)), c0);

                    let p1 = p0.add(32);
                    let mut c1 = _mm256_mul_ps(q0, _mm256_loadu_ps(p1));
                    c1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p1.add(8)), c1);
                    c1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p1.add(16)), c1);
                    c1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p1.add(24)), c1);

                    let p2 = p0.add(64);
                    let mut c2 = _mm256_mul_ps(q0, _mm256_loadu_ps(p2));
                    c2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p2.add(8)), c2);
                    c2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p2.add(16)), c2);
                    c2 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p2.add(24)), c2);

                    let p3 = p0.add(96);
                    let mut c3 = _mm256_mul_ps(q0, _mm256_loadu_ps(p3));
                    c3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p3.add(8)), c3);
                    c3 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p3.add(16)), c3);
                    c3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p3.add(24)), c3);

                    let h01 = _mm256_hadd_ps(c0, c1);
                    let h23 = _mm256_hadd_ps(c2, c3);
                    let h0123 = _mm256_hadd_ps(h01, h23);
                    let dots4 = _mm_mul_ps(
                        _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1)),
                        vscale4,
                    );
                    _mm_storeu_ps(sp.add(j), dots4);
                    vmax4 = _mm_max_ps(vmax4, dots4);
                    j += 4;
                }
                let m2 = _mm_max_ps(vmax4, _mm_movehdup_ps(vmax4));
                let mut max_s = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
                while j < s_k {
                    let p0 = kp.add(j * 32);
                    let mut c0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p0));
                    c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), c0);
                    c0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p0.add(16)), c0);
                    c0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p0.add(24)), c0);
                    let s4 = _mm_add_ps(_mm256_castps256_ps128(c0), _mm256_extractf128_ps(c0, 1));
                    let shuf = _mm_movehdup_ps(s4);
                    let s2 = _mm_add_ps(s4, shuf);
                    let s = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2))) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        } else if dh == 16 {
            unsafe {
                use std::arch::x86_64::*;
                let qp = q.as_ptr();
                let q0 = _mm256_loadu_ps(qp);
                let q1 = _mm256_loadu_ps(qp.add(8));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale4 = _mm_set1_ps(scale);
                let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 16);
                    let c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(p0)));
                    let c1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(24)), _mm256_mul_ps(q0, _mm256_loadu_ps(p0.add(16))));
                    let c2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(40)), _mm256_mul_ps(q0, _mm256_loadu_ps(p0.add(32))));
                    let c3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(56)), _mm256_mul_ps(q0, _mm256_loadu_ps(p0.add(48))));
                    let h0123 = _mm256_hadd_ps(_mm256_hadd_ps(c0, c1), _mm256_hadd_ps(c2, c3));
                    let dots4 = _mm_mul_ps(
                        _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1)),
                        vscale4,
                    );
                    _mm_storeu_ps(sp.add(j), dots4);
                    vmax4 = _mm_max_ps(vmax4, dots4);
                    j += 4;
                }
                let m2 = _mm_max_ps(vmax4, _mm_movehdup_ps(vmax4));
                let mut max_s = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
                while j < s_k {
                    let p0 = kp.add(j * 16);
                    let c0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(p0)));
                    let s4 = _mm_add_ps(_mm256_castps256_ps128(c0), _mm256_extractf128_ps(c0, 1));
                    let shuf = _mm_movehdup_ps(s4);
                    let s2 = _mm_add_ps(s4, shuf);
                    let s = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2))) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if dh == 64 {
            unsafe {
                use std::arch::aarch64::*;
                let qp = q.as_ptr();
                let q0 = vld1q_f32(qp);
                let q1 = vld1q_f32(qp.add(4));
                let q2 = vld1q_f32(qp.add(8));
                let q3 = vld1q_f32(qp.add(12));
                let q4 = vld1q_f32(qp.add(16));
                let q5 = vld1q_f32(qp.add(20));
                let q6 = vld1q_f32(qp.add(24));
                let q7 = vld1q_f32(qp.add(28));
                let q8 = vld1q_f32(qp.add(32));
                let q9 = vld1q_f32(qp.add(36));
                let q10 = vld1q_f32(qp.add(40));
                let q11 = vld1q_f32(qp.add(44));
                let q12 = vld1q_f32(qp.add(48));
                let q13 = vld1q_f32(qp.add(52));
                let q14 = vld1q_f32(qp.add(56));
                let q15 = vld1q_f32(qp.add(60));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale = vdupq_n_f32(scale);
                let mut vmax4 = vdupq_n_f32(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 64);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));
                    c0 = vfmaq_f32(c0, q4, vld1q_f32(p0.add(16)));
                    c0 = vfmaq_f32(c0, q5, vld1q_f32(p0.add(20)));
                    c0 = vfmaq_f32(c0, q6, vld1q_f32(p0.add(24)));
                    c0 = vfmaq_f32(c0, q7, vld1q_f32(p0.add(28)));
                    c0 = vfmaq_f32(c0, q8, vld1q_f32(p0.add(32)));
                    c0 = vfmaq_f32(c0, q9, vld1q_f32(p0.add(36)));
                    c0 = vfmaq_f32(c0, q10, vld1q_f32(p0.add(40)));
                    c0 = vfmaq_f32(c0, q11, vld1q_f32(p0.add(44)));
                    c0 = vfmaq_f32(c0, q12, vld1q_f32(p0.add(48)));
                    c0 = vfmaq_f32(c0, q13, vld1q_f32(p0.add(52)));
                    c0 = vfmaq_f32(c0, q14, vld1q_f32(p0.add(56)));
                    c0 = vfmaq_f32(c0, q15, vld1q_f32(p0.add(60)));

                    let p1 = p0.add(64);
                    let mut c1 = vmulq_f32(q0, vld1q_f32(p1));
                    c1 = vfmaq_f32(c1, q1, vld1q_f32(p1.add(4)));
                    c1 = vfmaq_f32(c1, q2, vld1q_f32(p1.add(8)));
                    c1 = vfmaq_f32(c1, q3, vld1q_f32(p1.add(12)));
                    c1 = vfmaq_f32(c1, q4, vld1q_f32(p1.add(16)));
                    c1 = vfmaq_f32(c1, q5, vld1q_f32(p1.add(20)));
                    c1 = vfmaq_f32(c1, q6, vld1q_f32(p1.add(24)));
                    c1 = vfmaq_f32(c1, q7, vld1q_f32(p1.add(28)));
                    c1 = vfmaq_f32(c1, q8, vld1q_f32(p1.add(32)));
                    c1 = vfmaq_f32(c1, q9, vld1q_f32(p1.add(36)));
                    c1 = vfmaq_f32(c1, q10, vld1q_f32(p1.add(40)));
                    c1 = vfmaq_f32(c1, q11, vld1q_f32(p1.add(44)));
                    c1 = vfmaq_f32(c1, q12, vld1q_f32(p1.add(48)));
                    c1 = vfmaq_f32(c1, q13, vld1q_f32(p1.add(52)));
                    c1 = vfmaq_f32(c1, q14, vld1q_f32(p1.add(56)));
                    c1 = vfmaq_f32(c1, q15, vld1q_f32(p1.add(60)));

                    let p2 = p0.add(128);
                    let mut c2 = vmulq_f32(q0, vld1q_f32(p2));
                    c2 = vfmaq_f32(c2, q1, vld1q_f32(p2.add(4)));
                    c2 = vfmaq_f32(c2, q2, vld1q_f32(p2.add(8)));
                    c2 = vfmaq_f32(c2, q3, vld1q_f32(p2.add(12)));
                    c2 = vfmaq_f32(c2, q4, vld1q_f32(p2.add(16)));
                    c2 = vfmaq_f32(c2, q5, vld1q_f32(p2.add(20)));
                    c2 = vfmaq_f32(c2, q6, vld1q_f32(p2.add(24)));
                    c2 = vfmaq_f32(c2, q7, vld1q_f32(p2.add(28)));
                    c2 = vfmaq_f32(c2, q8, vld1q_f32(p2.add(32)));
                    c2 = vfmaq_f32(c2, q9, vld1q_f32(p2.add(36)));
                    c2 = vfmaq_f32(c2, q10, vld1q_f32(p2.add(40)));
                    c2 = vfmaq_f32(c2, q11, vld1q_f32(p2.add(44)));
                    c2 = vfmaq_f32(c2, q12, vld1q_f32(p2.add(48)));
                    c2 = vfmaq_f32(c2, q13, vld1q_f32(p2.add(52)));
                    c2 = vfmaq_f32(c2, q14, vld1q_f32(p2.add(56)));
                    c2 = vfmaq_f32(c2, q15, vld1q_f32(p2.add(60)));

                    let p3 = p0.add(192);
                    let mut c3 = vmulq_f32(q0, vld1q_f32(p3));
                    c3 = vfmaq_f32(c3, q1, vld1q_f32(p3.add(4)));
                    c3 = vfmaq_f32(c3, q2, vld1q_f32(p3.add(8)));
                    c3 = vfmaq_f32(c3, q3, vld1q_f32(p3.add(12)));
                    c3 = vfmaq_f32(c3, q4, vld1q_f32(p3.add(16)));
                    c3 = vfmaq_f32(c3, q5, vld1q_f32(p3.add(20)));
                    c3 = vfmaq_f32(c3, q6, vld1q_f32(p3.add(24)));
                    c3 = vfmaq_f32(c3, q7, vld1q_f32(p3.add(28)));
                    c3 = vfmaq_f32(c3, q8, vld1q_f32(p3.add(32)));
                    c3 = vfmaq_f32(c3, q9, vld1q_f32(p3.add(36)));
                    c3 = vfmaq_f32(c3, q10, vld1q_f32(p3.add(40)));
                    c3 = vfmaq_f32(c3, q11, vld1q_f32(p3.add(44)));
                    c3 = vfmaq_f32(c3, q12, vld1q_f32(p3.add(48)));
                    c3 = vfmaq_f32(c3, q13, vld1q_f32(p3.add(52)));
                    c3 = vfmaq_f32(c3, q14, vld1q_f32(p3.add(56)));
                    c3 = vfmaq_f32(c3, q15, vld1q_f32(p3.add(60)));

                    let dots4 =
                        vmulq_f32(vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3)), vscale);
                    vst1q_f32(sp.add(j), dots4);
                    vmax4 = vmaxq_f32(vmax4, dots4);
                    j += 4;
                }
                let mut max_s = vmaxvq_f32(vmax4);
                while j < s_k {
                    let p0 = kp.add(j * 64);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));
                    c0 = vfmaq_f32(c0, q4, vld1q_f32(p0.add(16)));
                    c0 = vfmaq_f32(c0, q5, vld1q_f32(p0.add(20)));
                    c0 = vfmaq_f32(c0, q6, vld1q_f32(p0.add(24)));
                    c0 = vfmaq_f32(c0, q7, vld1q_f32(p0.add(28)));
                    c0 = vfmaq_f32(c0, q8, vld1q_f32(p0.add(32)));
                    c0 = vfmaq_f32(c0, q9, vld1q_f32(p0.add(36)));
                    c0 = vfmaq_f32(c0, q10, vld1q_f32(p0.add(40)));
                    c0 = vfmaq_f32(c0, q11, vld1q_f32(p0.add(44)));
                    c0 = vfmaq_f32(c0, q12, vld1q_f32(p0.add(48)));
                    c0 = vfmaq_f32(c0, q13, vld1q_f32(p0.add(52)));
                    c0 = vfmaq_f32(c0, q14, vld1q_f32(p0.add(56)));
                    c0 = vfmaq_f32(c0, q15, vld1q_f32(p0.add(60)));
                    let s = vaddvq_f32(c0) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        } else if dh == 32 {
            unsafe {
                use std::arch::aarch64::*;
                let qp = q.as_ptr();
                let q0 = vld1q_f32(qp);
                let q1 = vld1q_f32(qp.add(4));
                let q2 = vld1q_f32(qp.add(8));
                let q3 = vld1q_f32(qp.add(12));
                let q4 = vld1q_f32(qp.add(16));
                let q5 = vld1q_f32(qp.add(20));
                let q6 = vld1q_f32(qp.add(24));
                let q7 = vld1q_f32(qp.add(28));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale = vdupq_n_f32(scale);
                let mut vmax4 = vdupq_n_f32(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 32);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));
                    c0 = vfmaq_f32(c0, q4, vld1q_f32(p0.add(16)));
                    c0 = vfmaq_f32(c0, q5, vld1q_f32(p0.add(20)));
                    c0 = vfmaq_f32(c0, q6, vld1q_f32(p0.add(24)));
                    c0 = vfmaq_f32(c0, q7, vld1q_f32(p0.add(28)));

                    let p1 = p0.add(32);
                    let mut c1 = vmulq_f32(q0, vld1q_f32(p1));
                    c1 = vfmaq_f32(c1, q1, vld1q_f32(p1.add(4)));
                    c1 = vfmaq_f32(c1, q2, vld1q_f32(p1.add(8)));
                    c1 = vfmaq_f32(c1, q3, vld1q_f32(p1.add(12)));
                    c1 = vfmaq_f32(c1, q4, vld1q_f32(p1.add(16)));
                    c1 = vfmaq_f32(c1, q5, vld1q_f32(p1.add(20)));
                    c1 = vfmaq_f32(c1, q6, vld1q_f32(p1.add(24)));
                    c1 = vfmaq_f32(c1, q7, vld1q_f32(p1.add(28)));

                    let p2 = p0.add(64);
                    let mut c2 = vmulq_f32(q0, vld1q_f32(p2));
                    c2 = vfmaq_f32(c2, q1, vld1q_f32(p2.add(4)));
                    c2 = vfmaq_f32(c2, q2, vld1q_f32(p2.add(8)));
                    c2 = vfmaq_f32(c2, q3, vld1q_f32(p2.add(12)));
                    c2 = vfmaq_f32(c2, q4, vld1q_f32(p2.add(16)));
                    c2 = vfmaq_f32(c2, q5, vld1q_f32(p2.add(20)));
                    c2 = vfmaq_f32(c2, q6, vld1q_f32(p2.add(24)));
                    c2 = vfmaq_f32(c2, q7, vld1q_f32(p2.add(28)));

                    let p3 = p0.add(96);
                    let mut c3 = vmulq_f32(q0, vld1q_f32(p3));
                    c3 = vfmaq_f32(c3, q1, vld1q_f32(p3.add(4)));
                    c3 = vfmaq_f32(c3, q2, vld1q_f32(p3.add(8)));
                    c3 = vfmaq_f32(c3, q3, vld1q_f32(p3.add(12)));
                    c3 = vfmaq_f32(c3, q4, vld1q_f32(p3.add(16)));
                    c3 = vfmaq_f32(c3, q5, vld1q_f32(p3.add(20)));
                    c3 = vfmaq_f32(c3, q6, vld1q_f32(p3.add(24)));
                    c3 = vfmaq_f32(c3, q7, vld1q_f32(p3.add(28)));

                    let dots4 =
                        vmulq_f32(vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3)), vscale);
                    vst1q_f32(sp.add(j), dots4);
                    vmax4 = vmaxq_f32(vmax4, dots4);
                    j += 4;
                }
                let mut max_s = vmaxvq_f32(vmax4);
                while j < s_k {
                    let p0 = kp.add(j * 32);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));
                    c0 = vfmaq_f32(c0, q4, vld1q_f32(p0.add(16)));
                    c0 = vfmaq_f32(c0, q5, vld1q_f32(p0.add(20)));
                    c0 = vfmaq_f32(c0, q6, vld1q_f32(p0.add(24)));
                    c0 = vfmaq_f32(c0, q7, vld1q_f32(p0.add(28)));
                    let s = vaddvq_f32(c0) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        } else if dh == 16 {
            unsafe {
                use std::arch::aarch64::*;
                let qp = q.as_ptr();
                let q0 = vld1q_f32(qp);
                let q1 = vld1q_f32(qp.add(4));
                let q2 = vld1q_f32(qp.add(8));
                let q3 = vld1q_f32(qp.add(12));
                let kp = k_packed.as_ptr();
                let sp = scores.as_mut_ptr();
                let vscale = vdupq_n_f32(scale);
                let mut vmax4 = vdupq_n_f32(f32::NEG_INFINITY);
                let mut j = 0usize;
                while j + 4 <= s_k {
                    let p0 = kp.add(j * 16);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));

                    let p1 = p0.add(16);
                    let mut c1 = vmulq_f32(q0, vld1q_f32(p1));
                    c1 = vfmaq_f32(c1, q1, vld1q_f32(p1.add(4)));
                    c1 = vfmaq_f32(c1, q2, vld1q_f32(p1.add(8)));
                    c1 = vfmaq_f32(c1, q3, vld1q_f32(p1.add(12)));

                    let p2 = p0.add(32);
                    let mut c2 = vmulq_f32(q0, vld1q_f32(p2));
                    c2 = vfmaq_f32(c2, q1, vld1q_f32(p2.add(4)));
                    c2 = vfmaq_f32(c2, q2, vld1q_f32(p2.add(8)));
                    c2 = vfmaq_f32(c2, q3, vld1q_f32(p2.add(12)));

                    let p3 = p0.add(48);
                    let mut c3 = vmulq_f32(q0, vld1q_f32(p3));
                    c3 = vfmaq_f32(c3, q1, vld1q_f32(p3.add(4)));
                    c3 = vfmaq_f32(c3, q2, vld1q_f32(p3.add(8)));
                    c3 = vfmaq_f32(c3, q3, vld1q_f32(p3.add(12)));

                    let dots4 =
                        vmulq_f32(vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3)), vscale);
                    vst1q_f32(sp.add(j), dots4);
                    vmax4 = vmaxq_f32(vmax4, dots4);
                    j += 4;
                }
                let mut max_s = vmaxvq_f32(vmax4);
                while j < s_k {
                    let p0 = kp.add(j * 16);
                    let mut c0 = vmulq_f32(q0, vld1q_f32(p0));
                    c0 = vfmaq_f32(c0, q1, vld1q_f32(p0.add(4)));
                    c0 = vfmaq_f32(c0, q2, vld1q_f32(p0.add(8)));
                    c0 = vfmaq_f32(c0, q3, vld1q_f32(p0.add(12)));
                    let s = vaddvq_f32(c0) * scale;
                    *sp.add(j) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    j += 1;
                }
                return max_s;
            }
        }
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..s_k {
            let k_slice = &k_packed[j * dh..(j + 1) * dh];
            let s = Self::dot_f32_fast(q, k_slice) * scale;
            scores[j] = s;
            if s > max_s {
                max_s = s;
            }
        }
        max_s
    }

    /// Register-resident `out[c] = sum_j probs[j] * v_packed[j, c]` with ZERO intermediate memory
    /// roundtrips for `dh == 64`, `dh == 32`, and `dh == 16`, and contiguous SIMD fallback for arbitrary `dh`.
    #[inline(always)]
    fn sdpa_pv_row(probs: &[f32], v_packed: &[f32], s_k: usize, dh: usize, out: &mut [f32]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if dh == 64 {
            unsafe {
                use std::arch::x86_64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();
                for j in 0..s_k {
                    let wa = _mm256_set1_ps(*probs.get_unchecked(j));
                    let pa = vp.add(j * 64);
                    a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa), a0);
                    a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(8)), a1);
                    a2 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(16)), a2);
                    a3 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(24)), a3);
                    a4 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(32)), a4);
                    a5 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(40)), a5);
                    a6 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(48)), a6);
                    a7 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(56)), a7);
                }
                let op = out.as_mut_ptr();
                _mm256_storeu_ps(op, a0);
                _mm256_storeu_ps(op.add(8), a1);
                _mm256_storeu_ps(op.add(16), a2);
                _mm256_storeu_ps(op.add(24), a3);
                _mm256_storeu_ps(op.add(32), a4);
                _mm256_storeu_ps(op.add(40), a5);
                _mm256_storeu_ps(op.add(48), a6);
                _mm256_storeu_ps(op.add(56), a7);
                return;
            }
        } else if dh == 32 {
            unsafe {
                use std::arch::x86_64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut b0 = _mm256_setzero_ps();
                let mut b1 = _mm256_setzero_ps();
                let mut b2 = _mm256_setzero_ps();
                let mut b3 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 2 <= s_k {
                    let wa = _mm256_set1_ps(*probs.get_unchecked(j));
                    let wb = _mm256_set1_ps(*probs.get_unchecked(j + 1));
                    let pa = vp.add(j * 32);
                    let pb = pa.add(32);
                    a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa), a0);
                    a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(8)), a1);
                    a2 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(16)), a2);
                    a3 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(24)), a3);
                    b0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb), b0);
                    b1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb.add(8)), b1);
                    b2 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb.add(16)), b2);
                    b3 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb.add(24)), b3);
                    j += 2;
                }
                a0 = _mm256_add_ps(a0, b0);
                a1 = _mm256_add_ps(a1, b1);
                a2 = _mm256_add_ps(a2, b2);
                a3 = _mm256_add_ps(a3, b3);
                if j < s_k {
                    let wa = _mm256_set1_ps(*probs.get_unchecked(j));
                    let pa = vp.add(j * 32);
                    a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa), a0);
                    a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(8)), a1);
                    a2 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(16)), a2);
                    a3 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(24)), a3);
                }
                let op = out.as_mut_ptr();
                _mm256_storeu_ps(op, a0);
                _mm256_storeu_ps(op.add(8), a1);
                _mm256_storeu_ps(op.add(16), a2);
                _mm256_storeu_ps(op.add(24), a3);
                return;
            }
        } else if dh == 16 {
            unsafe {
                use std::arch::x86_64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut b0 = _mm256_setzero_ps();
                let mut b1 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 2 <= s_k {
                    let wa = _mm256_set1_ps(*probs.get_unchecked(j));
                    let wb = _mm256_set1_ps(*probs.get_unchecked(j + 1));
                    let pa = vp.add(j * 16);
                    let pb = pa.add(16);
                    a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa), a0);
                    a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(8)), a1);
                    b0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb), b0);
                    b1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(pb.add(8)), b1);
                    j += 2;
                }
                a0 = _mm256_add_ps(a0, b0);
                a1 = _mm256_add_ps(a1, b1);
                if j < s_k {
                    let wa = _mm256_set1_ps(*probs.get_unchecked(j));
                    let pa = vp.add(j * 16);
                    a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa), a0);
                    a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(pa.add(8)), a1);
                }
                let op = out.as_mut_ptr();
                _mm256_storeu_ps(op, a0);
                _mm256_storeu_ps(op.add(8), a1);
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if dh == 64 {
            unsafe {
                use std::arch::aarch64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut a4 = vdupq_n_f32(0.0);
                let mut a5 = vdupq_n_f32(0.0);
                let mut a6 = vdupq_n_f32(0.0);
                let mut a7 = vdupq_n_f32(0.0);
                let mut a8 = vdupq_n_f32(0.0);
                let mut a9 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a12 = vdupq_n_f32(0.0);
                let mut a13 = vdupq_n_f32(0.0);
                let mut a14 = vdupq_n_f32(0.0);
                let mut a15 = vdupq_n_f32(0.0);
                for j in 0..s_k {
                    let wa = vdupq_n_f32(*probs.get_unchecked(j));
                    let pa = vp.add(j * 64);
                    a0 = vfmaq_f32(a0, wa, vld1q_f32(pa));
                    a1 = vfmaq_f32(a1, wa, vld1q_f32(pa.add(4)));
                    a2 = vfmaq_f32(a2, wa, vld1q_f32(pa.add(8)));
                    a3 = vfmaq_f32(a3, wa, vld1q_f32(pa.add(12)));
                    a4 = vfmaq_f32(a4, wa, vld1q_f32(pa.add(16)));
                    a5 = vfmaq_f32(a5, wa, vld1q_f32(pa.add(20)));
                    a6 = vfmaq_f32(a6, wa, vld1q_f32(pa.add(24)));
                    a7 = vfmaq_f32(a7, wa, vld1q_f32(pa.add(28)));
                    a8 = vfmaq_f32(a8, wa, vld1q_f32(pa.add(32)));
                    a9 = vfmaq_f32(a9, wa, vld1q_f32(pa.add(36)));
                    a10 = vfmaq_f32(a10, wa, vld1q_f32(pa.add(40)));
                    a11 = vfmaq_f32(a11, wa, vld1q_f32(pa.add(44)));
                    a12 = vfmaq_f32(a12, wa, vld1q_f32(pa.add(48)));
                    a13 = vfmaq_f32(a13, wa, vld1q_f32(pa.add(52)));
                    a14 = vfmaq_f32(a14, wa, vld1q_f32(pa.add(56)));
                    a15 = vfmaq_f32(a15, wa, vld1q_f32(pa.add(60)));
                }
                let op = out.as_mut_ptr();
                vst1q_f32(op, a0);
                vst1q_f32(op.add(4), a1);
                vst1q_f32(op.add(8), a2);
                vst1q_f32(op.add(12), a3);
                vst1q_f32(op.add(16), a4);
                vst1q_f32(op.add(20), a5);
                vst1q_f32(op.add(24), a6);
                vst1q_f32(op.add(28), a7);
                vst1q_f32(op.add(32), a8);
                vst1q_f32(op.add(36), a9);
                vst1q_f32(op.add(40), a10);
                vst1q_f32(op.add(44), a11);
                vst1q_f32(op.add(48), a12);
                vst1q_f32(op.add(52), a13);
                vst1q_f32(op.add(56), a14);
                vst1q_f32(op.add(60), a15);
                return;
            }
        } else if dh == 32 {
            unsafe {
                use std::arch::aarch64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut a4 = vdupq_n_f32(0.0);
                let mut a5 = vdupq_n_f32(0.0);
                let mut a6 = vdupq_n_f32(0.0);
                let mut a7 = vdupq_n_f32(0.0);
                let mut b0 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);
                let mut b4 = vdupq_n_f32(0.0);
                let mut b5 = vdupq_n_f32(0.0);
                let mut b6 = vdupq_n_f32(0.0);
                let mut b7 = vdupq_n_f32(0.0);
                let mut j = 0usize;
                while j + 2 <= s_k {
                    let wa = vdupq_n_f32(*probs.get_unchecked(j));
                    let wb = vdupq_n_f32(*probs.get_unchecked(j + 1));
                    let pa = vp.add(j * 32);
                    let pb = pa.add(32);
                    a0 = vfmaq_f32(a0, wa, vld1q_f32(pa));
                    a1 = vfmaq_f32(a1, wa, vld1q_f32(pa.add(4)));
                    a2 = vfmaq_f32(a2, wa, vld1q_f32(pa.add(8)));
                    a3 = vfmaq_f32(a3, wa, vld1q_f32(pa.add(12)));
                    a4 = vfmaq_f32(a4, wa, vld1q_f32(pa.add(16)));
                    a5 = vfmaq_f32(a5, wa, vld1q_f32(pa.add(20)));
                    a6 = vfmaq_f32(a6, wa, vld1q_f32(pa.add(24)));
                    a7 = vfmaq_f32(a7, wa, vld1q_f32(pa.add(28)));
                    b0 = vfmaq_f32(b0, wb, vld1q_f32(pb));
                    b1 = vfmaq_f32(b1, wb, vld1q_f32(pb.add(4)));
                    b2 = vfmaq_f32(b2, wb, vld1q_f32(pb.add(8)));
                    b3 = vfmaq_f32(b3, wb, vld1q_f32(pb.add(12)));
                    b4 = vfmaq_f32(b4, wb, vld1q_f32(pb.add(16)));
                    b5 = vfmaq_f32(b5, wb, vld1q_f32(pb.add(20)));
                    b6 = vfmaq_f32(b6, wb, vld1q_f32(pb.add(24)));
                    b7 = vfmaq_f32(b7, wb, vld1q_f32(pb.add(28)));
                    j += 2;
                }
                a0 = vaddq_f32(a0, b0);
                a1 = vaddq_f32(a1, b1);
                a2 = vaddq_f32(a2, b2);
                a3 = vaddq_f32(a3, b3);
                a4 = vaddq_f32(a4, b4);
                a5 = vaddq_f32(a5, b5);
                a6 = vaddq_f32(a6, b6);
                a7 = vaddq_f32(a7, b7);
                if j < s_k {
                    let wa = vdupq_n_f32(*probs.get_unchecked(j));
                    let pa = vp.add(j * 32);
                    a0 = vfmaq_f32(a0, wa, vld1q_f32(pa));
                    a1 = vfmaq_f32(a1, wa, vld1q_f32(pa.add(4)));
                    a2 = vfmaq_f32(a2, wa, vld1q_f32(pa.add(8)));
                    a3 = vfmaq_f32(a3, wa, vld1q_f32(pa.add(12)));
                    a4 = vfmaq_f32(a4, wa, vld1q_f32(pa.add(16)));
                    a5 = vfmaq_f32(a5, wa, vld1q_f32(pa.add(20)));
                    a6 = vfmaq_f32(a6, wa, vld1q_f32(pa.add(24)));
                    a7 = vfmaq_f32(a7, wa, vld1q_f32(pa.add(28)));
                }
                let op = out.as_mut_ptr();
                vst1q_f32(op, a0);
                vst1q_f32(op.add(4), a1);
                vst1q_f32(op.add(8), a2);
                vst1q_f32(op.add(12), a3);
                vst1q_f32(op.add(16), a4);
                vst1q_f32(op.add(20), a5);
                vst1q_f32(op.add(24), a6);
                vst1q_f32(op.add(28), a7);
                return;
            }
        } else if dh == 16 {
            unsafe {
                use std::arch::aarch64::*;
                let vp = v_packed.as_ptr();
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut b0 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);
                let mut j = 0usize;
                while j + 2 <= s_k {
                    let wa = vdupq_n_f32(*probs.get_unchecked(j));
                    let wb = vdupq_n_f32(*probs.get_unchecked(j + 1));
                    let pa = vp.add(j * 16);
                    let pb = pa.add(16);
                    a0 = vfmaq_f32(a0, wa, vld1q_f32(pa));
                    a1 = vfmaq_f32(a1, wa, vld1q_f32(pa.add(4)));
                    a2 = vfmaq_f32(a2, wa, vld1q_f32(pa.add(8)));
                    a3 = vfmaq_f32(a3, wa, vld1q_f32(pa.add(12)));
                    b0 = vfmaq_f32(b0, wb, vld1q_f32(pb));
                    b1 = vfmaq_f32(b1, wb, vld1q_f32(pb.add(4)));
                    b2 = vfmaq_f32(b2, wb, vld1q_f32(pb.add(8)));
                    b3 = vfmaq_f32(b3, wb, vld1q_f32(pb.add(12)));
                    j += 2;
                }
                a0 = vaddq_f32(a0, b0);
                a1 = vaddq_f32(a1, b1);
                a2 = vaddq_f32(a2, b2);
                a3 = vaddq_f32(a3, b3);
                if j < s_k {
                    let wa = vdupq_n_f32(*probs.get_unchecked(j));
                    let pa = vp.add(j * 16);
                    a0 = vfmaq_f32(a0, wa, vld1q_f32(pa));
                    a1 = vfmaq_f32(a1, wa, vld1q_f32(pa.add(4)));
                    a2 = vfmaq_f32(a2, wa, vld1q_f32(pa.add(8)));
                    a3 = vfmaq_f32(a3, wa, vld1q_f32(pa.add(12)));
                }
                let op = out.as_mut_ptr();
                vst1q_f32(op, a0);
                vst1q_f32(op.add(4), a1);
                vst1q_f32(op.add(8), a2);
                vst1q_f32(op.add(12), a3);
                return;
            }
        }
        out.fill(0.0);
        for j in 0..s_k {
            let v_slice = &v_packed[j * dh..(j + 1) * dh];
            Self::axpy_f32_fast(out, probs[j], v_slice);
        }
    }

    /// Multi-head SDPA over `qkv` (`stride_q = 3*D`, `Q=[0..D), K=[D..2D), V=[2D..3D)`).
    /// Packs per-head `K`/`V` into L1D-hot `sdpa_k`/`sdpa_v`, runs register-blocked `Q·K^T`,
    /// vectorized fast-exp softmax, and register-resident `P·V`.
    #[allow(clippy::too_many_arguments)]
    fn self_attention_sdpa(
        &self,
        qkv: &mut [f32],
        n_tokens: usize,
        q_norm: Option<usize>,
        k_norm: Option<usize>,
        sdpa_k: &mut [f32],
        sdpa_v: &mut [f32],
        attn_scores: &mut [f32],
        attn_out: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let stride = 3 * d;
        let scale = (dh as f32).sqrt().recip();

        if let (Some(qn), Some(kn)) = (q_norm, k_norm) {
            let qd = self.model.descriptor(qn).expect("q_norm");
            let kd = self.model.descriptor(kn).expect("k_norm");
            let q_eps = self.model.scale(qd, 0);
            let k_eps = self.model.scale(kd, 0);
            let mut qw = [0.0f32; 128];
            let mut kw = [0.0f32; 128];
            for c in 0..dh {
                qw[c] = self.model.bias(qd, c);
                kw[c] = self.model.bias(kd, c);
            }
            for t in 0..n_tokens {
                let base = t * stride;
                for h in 0..n_heads {
                    let q_off = base + h * dh;
                    Self::rmsnorm_inplace_with_weights(
                        &mut qkv[q_off..q_off + dh],
                        &qw[..dh],
                        q_eps,
                    );
                    let k_off = base + d + h * dh;
                    Self::rmsnorm_inplace_with_weights(
                        &mut qkv[k_off..k_off + dh],
                        &kw[..dh],
                        k_eps,
                    );
                }
            }
        }

        let k_pack = &mut sdpa_k[..n_tokens * dh];
        let v_pack = &mut sdpa_v[..n_tokens * dh];
        let scores = &mut attn_scores[..n_tokens];

        for h in 0..n_heads {
            let h_off = h * dh;
            for j in 0..n_tokens {
                let dst = j * dh;
                let base = j * stride;
                k_pack[dst..dst + dh]
                    .copy_from_slice(&qkv[base + d + h_off..base + d + h_off + dh]);
                v_pack[dst..dst + dh]
                    .copy_from_slice(&qkv[base + 2 * d + h_off..base + 2 * d + h_off + dh]);
            }
            for i in 0..n_tokens {
                let q_slice = &qkv[i * stride + h_off..i * stride + h_off + dh];
                let max_s = Self::sdpa_scores_row(q_slice, k_pack, n_tokens, dh, scale, scores);
                Self::softmax_inplace_fast(scores, max_s);
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + dh];
                Self::sdpa_pv_row(scores, v_pack, n_tokens, dh, out_slice);
            }
        }
    }

    /// Multi-head cross-attention SDPA (`q_buf [S_q, D]`, `kv_buf [S_k, 2*D]`).
    #[allow(clippy::too_many_arguments)]
    fn cross_attention_sdpa(
        &self,
        q_buf: &mut [f32],
        kv_buf: &mut [f32],
        s_q: usize,
        s_k: usize,
        q_norm: Option<usize>,
        k_norm: Option<usize>,
        sdpa_k: &mut [f32],
        sdpa_v: &mut [f32],
        attn_scores: &mut [f32],
        attn_out: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let kv_stride = 2 * d;
        let scale = (dh as f32).sqrt().recip();

        if let (Some(qn), Some(kn)) = (q_norm, k_norm) {
            let qd = self.model.descriptor(qn).expect("q_norm");
            let kd = self.model.descriptor(kn).expect("k_norm");
            let q_eps = self.model.scale(qd, 0);
            let k_eps = self.model.scale(kd, 0);
            let mut qw = [0.0f32; 128];
            let mut kw = [0.0f32; 128];
            for c in 0..dh {
                qw[c] = self.model.bias(qd, c);
                kw[c] = self.model.bias(kd, c);
            }
            for i in 0..s_q {
                let base = i * d;
                for h in 0..n_heads {
                    Self::rmsnorm_inplace_with_weights(
                        &mut q_buf[base + h * dh..base + (h + 1) * dh],
                        &qw[..dh],
                        q_eps,
                    );
                }
            }
            for j in 0..s_k {
                let base = j * kv_stride;
                for h in 0..n_heads {
                    Self::rmsnorm_inplace_with_weights(
                        &mut kv_buf[base + h * dh..base + (h + 1) * dh],
                        &kw[..dh],
                        k_eps,
                    );
                }
            }
        }

        let k_pack = &mut sdpa_k[..s_k * dh];
        let v_pack = &mut sdpa_v[..s_k * dh];
        let scores = &mut attn_scores[..s_k];

        for h in 0..n_heads {
            let h_off = h * dh;
            for j in 0..s_k {
                let dst = j * dh;
                let base = j * kv_stride;
                k_pack[dst..dst + dh].copy_from_slice(&kv_buf[base + h_off..base + h_off + dh]);
                v_pack[dst..dst + dh]
                    .copy_from_slice(&kv_buf[base + d + h_off..base + d + h_off + dh]);
            }
            for i in 0..s_q {
                let q_slice = &q_buf[i * d + h_off..i * d + h_off + dh];
                let max_s = Self::sdpa_scores_row(q_slice, k_pack, s_k, dh, scale, scores);
                Self::softmax_inplace_fast(scores, max_s);
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + dh];
                Self::sdpa_pv_row(scores, v_pack, s_k, dh, out_slice);
            }
        }
    }

    /// Multi-head history self-attention SDPA with `C <-> D`-invariant relative suit-match bias.
    /// `rel_bias` has shape `[n_heads, 3]` (`[same_play_suit, same_lead_suit, play_eq_lead]`).
    #[allow(clippy::too_many_arguments)]
    fn self_attention_sdpa_biased(
        &self,
        qkv: &mut [f32],
        n_tokens: usize,
        q_norm: Option<usize>,
        k_norm: Option<usize>,
        rel_bias: &[f32],
        h_suit: &[u8],
        h_lead: &[u8],
        sdpa_k: &mut [f32],
        sdpa_v: &mut [f32],
        attn_scores: &mut [f32],
        attn_out: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let stride = 3 * d;
        let scale = (dh as f32).sqrt().recip();

        if let (Some(qn), Some(kn)) = (q_norm, k_norm) {
            let qd = self.model.descriptor(qn).expect("q_norm");
            let kd = self.model.descriptor(kn).expect("k_norm");
            let q_eps = self.model.scale(qd, 0);
            let k_eps = self.model.scale(kd, 0);
            let mut qw = [0.0f32; 128];
            let mut kw = [0.0f32; 128];
            for c in 0..dh {
                qw[c] = self.model.bias(qd, c);
                kw[c] = self.model.bias(kd, c);
            }
            for t in 0..n_tokens {
                let base = t * stride;
                for h in 0..n_heads {
                    let q_off = base + h * dh;
                    Self::rmsnorm_inplace_with_weights(
                        &mut qkv[q_off..q_off + dh],
                        &qw[..dh],
                        q_eps,
                    );
                    let k_off = base + d + h * dh;
                    Self::rmsnorm_inplace_with_weights(
                        &mut qkv[k_off..k_off + dh],
                        &kw[..dh],
                        k_eps,
                    );
                }
            }
        }

        let k_pack = &mut sdpa_k[..n_tokens * dh];
        let v_pack = &mut sdpa_v[..n_tokens * dh];
        let scores = &mut attn_scores[..n_tokens];

        for h in 0..n_heads {
            let h_off = h * dh;
            let w_sp = rel_bias[h * 3];
            let w_sl = rel_bias[h * 3 + 1];
            let w_pl = rel_bias[h * 3 + 2];
            for j in 0..n_tokens {
                let dst = j * dh;
                let base = j * stride;
                k_pack[dst..dst + dh]
                    .copy_from_slice(&qkv[base + d + h_off..base + d + h_off + dh]);
                v_pack[dst..dst + dh]
                    .copy_from_slice(&qkv[base + 2 * d + h_off..base + 2 * d + h_off + dh]);
            }
            for i in 0..n_tokens {
                let q_slice = &qkv[i * stride + h_off..i * stride + h_off + dh];
                let mut max_s = Self::sdpa_scores_row(q_slice, k_pack, n_tokens, dh, scale, scores);
                let si = h_suit[i];
                if si < 4 {
                    let li = h_lead[i];
                    max_s = scores[0];
                    for j in 1..n_tokens {
                        let sj = h_suit[j];
                        if sj < 4 {
                            let lj = h_lead[j];
                            let mut b = 0.0f32;
                            if si == sj {
                                b += w_sp;
                            }
                            if li == lj {
                                b += w_sl;
                            }
                            if si == lj {
                                b += w_pl;
                            }
                            scores[j] += b;
                        }
                        if scores[j] > max_s {
                            max_s = scores[j];
                        }
                    }
                }
                Self::softmax_inplace_fast(scores, max_s);
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + dh];
                Self::sdpa_pv_row(scores, v_pack, n_tokens, dh, out_slice);
            }
        }
    }

    /// Multi-head Card <- History cross-attention SDPA with `C <-> D`-invariant relative suit-match bias.
    /// `rel_bias` has shape `[n_heads, 2]` (`[card_eq_hist_play, card_eq_hist_lead]`).
    /// Tokens `0..n_g` (global/register) receive zero bias; tokens `n_g..n_g+52` have suit `(i - n_g) / 13`.
    #[allow(clippy::too_many_arguments)]
    fn cross_attention_sdpa_biased(
        &self,
        q_buf: &mut [f32],
        kv_buf: &mut [f32],
        s_q: usize,
        s_k: usize,
        n_g: usize,
        q_norm: Option<usize>,
        k_norm: Option<usize>,
        rel_bias: &[f32],
        h_suit: &[u8],
        h_lead: &[u8],
        sdpa_k: &mut [f32],
        sdpa_v: &mut [f32],
        attn_scores: &mut [f32],
        attn_out: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let kv_stride = 2 * d;
        let scale = (dh as f32).sqrt().recip();

        if let (Some(qn), Some(kn)) = (q_norm, k_norm) {
            let qd = self.model.descriptor(qn).expect("q_norm");
            let kd = self.model.descriptor(kn).expect("k_norm");
            let q_eps = self.model.scale(qd, 0);
            let k_eps = self.model.scale(kd, 0);
            let mut qw = [0.0f32; 128];
            let mut kw = [0.0f32; 128];
            for c in 0..dh {
                qw[c] = self.model.bias(qd, c);
                kw[c] = self.model.bias(kd, c);
            }
            for i in 0..s_q {
                let base = i * d;
                for h in 0..n_heads {
                    Self::rmsnorm_inplace_with_weights(
                        &mut q_buf[base + h * dh..base + (h + 1) * dh],
                        &qw[..dh],
                        q_eps,
                    );
                }
            }
            for j in 0..s_k {
                let base = j * kv_stride;
                for h in 0..n_heads {
                    Self::rmsnorm_inplace_with_weights(
                        &mut kv_buf[base + h * dh..base + (h + 1) * dh],
                        &kw[..dh],
                        k_eps,
                    );
                }
            }
        }

        let k_pack = &mut sdpa_k[..s_k * dh];
        let v_pack = &mut sdpa_v[..s_k * dh];
        let scores = &mut attn_scores[..s_k];

        for h in 0..n_heads {
            let h_off = h * dh;
            let w_cp = rel_bias[h * 2];
            let w_cl = rel_bias[h * 2 + 1];
            let mut suit_bias = [[0.0f32; 53]; 4];
            for s in 0..4u8 {
                for j in 0..s_k {
                    if h_suit[j] < 4 {
                        let mut b = 0.0f32;
                        if s == h_suit[j] {
                            b += w_cp;
                        }
                        if s == h_lead[j] {
                            b += w_cl;
                        }
                        suit_bias[s as usize][j] = b;
                    }
                }
            }

            for j in 0..s_k {
                let dst = j * dh;
                let base = j * kv_stride;
                k_pack[dst..dst + dh].copy_from_slice(&kv_buf[base + h_off..base + h_off + dh]);
                v_pack[dst..dst + dh]
                    .copy_from_slice(&kv_buf[base + d + h_off..base + d + h_off + dh]);
            }
            for i in 0..s_q {
                let q_slice = &q_buf[i * d + h_off..i * d + h_off + dh];
                let mut max_s = Self::sdpa_scores_row(q_slice, k_pack, s_k, dh, scale, scores);
                if i >= n_g {
                    let sb = &suit_bias[(i - n_g) / 13][..s_k];
                    max_s = f32::NEG_INFINITY;
                    for j in 0..s_k {
                        let v = scores[j] + sb[j];
                        scores[j] = v;
                        if v > max_s {
                            max_s = v;
                        }
                    }
                }
                Self::softmax_inplace_fast(scores, max_s);
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + dh];
                Self::sdpa_pv_row(scores, v_pack, s_k, dh, out_slice);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_swiglu_residual(
        &self,
        norm_desc: usize,
        w_gate_up_desc: usize,
        w_down_desc: usize,
        seq: &mut [f32],
        n_tokens: usize,
        norm_buf: &mut [f32],
        q_act: &mut [i8],
        s_act: &mut [f32],
        ffn_gate_up: &mut [f32],
        ffn_act: &mut [f32],
    ) {
        let f = self.cfg.d_ff;
        self.rmsnorm_seq(norm_desc, seq, n_tokens, norm_buf);
        self.linear_i8_batched::<false>(w_gate_up_desc, norm_buf, n_tokens, q_act, s_act, ffn_gate_up);
        for t in 0..n_tokens {
            let gu = &ffn_gate_up[t * 2 * f..(t + 1) * 2 * f];
            let dst = &mut ffn_act[t * f..(t + 1) * f];
            Self::swiglu_fast(&gu[..f], &gu[f..2 * f], dst);
        }
        self.linear_i8_batched::<true>(w_down_desc, ffn_act, n_tokens, q_act, s_act, seq);
    }

    /// Encode chronological play history for `V4A` into `scratch.hist_seq[0..s_h * D]` and return `s_h = 1 + n_played`.
    fn encode_history(
        &self,
        obs: &CanonicalObs,
        layout: &TransformerLayout,
        scratch: &mut V4TransformerScratch,
    ) -> usize {
        let d = self.cfg.d_model;
        let max_l = self.cfg.max_history_len;

        // Gather played cards sorted by chronological ordinal (1..=52).
        let mut slot_card = [52u8; 52];
        let mut slot_actor = [4u8; 52];
        let mut max_slot_plus1 = 0usize;
        for c in 0..52usize {
            let ord = obs.cards[c][3];
            if ord > 0 && (ord as usize) <= max_l {
                let slot = (ord as usize) - 1;
                slot_card[slot] = c as u8;
                slot_actor[slot] = obs.cards[c][4].saturating_sub(1) & 3;
                if slot + 1 > max_slot_plus1 {
                    max_slot_plus1 = slot + 1;
                }
            }
        }

        // Token 0 = [CLS_HIST]
        let cls_desc = *self.model.descriptor(layout.hist_cls_token).unwrap();
        scratch.hist_seq[..d].fill(0.0);
        self.model
            .embedding_row_add_scaled(&cls_desc, 0, &mut scratch.hist_seq[..d]);

        // Collect active played tokens in chronological order and build their 4-dim flags.
        let mut active_slots = [0usize; 52];
        let mut flags_buf = [0.0f32; 52 * 4];
        let mut n_active = 0usize;
        let cur_trick = max_slot_plus1 / 4;

        let card_pts = |c: usize| -> f32 {
            if c == 36 {
                13.0
            } else if c >= 39 {
                1.0
            } else {
                0.0
            }
        };

        for trick in 0..13usize {
            let base = trick * 4;
            if base >= max_slot_plus1 {
                break;
            }
            let lead_card = slot_card[base] as usize;
            let lead_suit = if lead_card < 52 { lead_card / 13 } else { 4 };
            let mut max_rank: i32 = -2;
            let mut cum_pts = 0.0f32;
            for pos in 0..4usize {
                let slot = base + pos;
                if slot >= max_l {
                    break;
                }
                let c = slot_card[slot] as usize;
                if c >= 52 {
                    continue;
                }
                let suit = c / 13;
                let rank = (c % 13) as i32;
                let followed = suit == lead_suit;
                let took_lead = if followed && rank > max_rank {
                    max_rank = rank;
                    true
                } else {
                    false
                };
                cum_pts += card_pts(c);
                let is_cur = trick == cur_trick;
                let foff = n_active * 4;
                flags_buf[foff] = if followed { 1.0 } else { 0.0 };
                flags_buf[foff + 1] = if took_lead { 1.0 } else { 0.0 };
                flags_buf[foff + 2] = cum_pts / 16.0;
                flags_buf[foff + 3] = if is_cur { 1.0 } else { 0.0 };
                active_slots[n_active] = slot;
                n_active += 1;
            }
        }

        if n_active > 0 {
            // Project hist_flag_proj(flags) directly into hist_seq[1..1+n_active]
            self.linear_i8_batched::<false>(
                layout.hist_flag_proj,
                &flags_buf[..n_active * 4],
                n_active,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.hist_seq[d..(1 + n_active) * d],
            );

            let card_emb = *self.model.descriptor(layout.card_emb).unwrap();
            let suit_emb = *self.model.descriptor(layout.suit_emb).unwrap();
            let rank_emb = *self.model.descriptor(layout.rank_emb).unwrap();
            let actor_emb = *self.model.descriptor(layout.hist_actor_emb).unwrap();
            let trick_emb = *self.model.descriptor(layout.hist_trick_emb).unwrap();
            let pos_emb = *self.model.descriptor(layout.hist_pos_emb).unwrap();
            let ord_emb = *self.model.descriptor(layout.hist_ord_emb).unwrap();

            for i in 0..n_active {
                let slot = active_slots[i];
                let c = slot_card[slot] as usize;
                let actor = slot_actor[slot] as usize;
                let trick = slot / 4;
                let pos = slot % 4;
                let dst = &mut scratch.hist_seq[(1 + i) * d..(2 + i) * d];
                self.model.embedding_row_add_scaled(&card_emb, c, dst);
                self.model.embedding_row_add_scaled(&suit_emb, c / 13, dst);
                self.model.embedding_row_add_scaled(&rank_emb, c % 13, dst);
                self.model.embedding_row_add_scaled(&actor_emb, actor, dst);
                self.model.embedding_row_add_scaled(&trick_emb, trick, dst);
                self.model.embedding_row_add_scaled(&pos_emb, pos, dst);
                self.model.embedding_row_add_scaled(&ord_emb, slot, dst);
            }
        }

        let s_h = 1 + n_active;
        // Stage A: History Encoder blocks
        for blk in &layout.hist_blocks {
            self.rmsnorm_seq(blk.norm1, &scratch.hist_seq, s_h, &mut scratch.norm_buf);
            self.linear_i8_batched::<false>(
                blk.qkv_proj,
                &scratch.norm_buf,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            self.self_attention_sdpa(
                &mut scratch.qkv_buf,
                s_h,
                blk.q_norm,
                blk.k_norm,
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.out_proj,
                &scratch.attn_out,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.hist_seq,
            );
            self.run_swiglu_residual(
                blk.norm2,
                blk.w_gate_up,
                blk.w_down,
                &mut scratch.hist_seq,
                s_h,
                &mut scratch.norm_buf,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.ffn_gate_up,
                &mut scratch.ffn_act,
            );
        }
        // Final history norm
        for t in 0..s_h {
            self.rmsnorm_inplace(
                layout.hist_norm_out,
                &mut scratch.hist_seq[t * d..(t + 1) * d],
            );
        }
        s_h
    }

    /// Encode `[GLOBAL]` + optional register tokens + 52 card tokens for `V4A` into `scratch.card_seq[0..s_c * D]`.
    fn encode_cards(
        &self,
        obs: &CanonicalObs,
        layout: &TransformerLayout,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();

        // Token 0: [GLOBAL] = global_enc.3(silu(rmsnorm(global_enc.0(global_feats_66))))
        let gfeats = if self.util_res_flags != 0 {
            build_v4_teacher_global_feats_v13(obs)
        } else {
            build_v4_teacher_global_feats(obs)
        };
        self.linear_i8_batched::<false>(
            layout.global_enc_0,
            &gfeats,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.norm_buf[..d],
        );
        self.rmsnorm_inplace(layout.global_enc_1, &mut scratch.norm_buf[..d]);
        Self::silu_inplace_fast(&mut scratch.norm_buf[..d]);
        self.linear_i8_batched::<false>(
            layout.global_enc_3,
            &scratch.norm_buf[..d],
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[..d],
        );

        // Tokens 1..n_g: optional learned global register tokens (`card_reg_tokens`)
        if let Some(reg_desc_id) = layout.card_reg_tokens {
            let reg_desc = *self.model.descriptor(reg_desc_id).unwrap();
            for r in 0..self.cfg.n_reg_tokens {
                let dst = &mut scratch.card_seq[(1 + r) * d..(2 + r) * d];
                dst.fill(0.0);
                self.model.embedding_row_add_scaled(&reg_desc, r, dst);
            }
        }

        // Identify current partial-trick cards and current winner card
        let trick_idx = obs.globals[45];
        let trick_len = obs.globals[46].min(3);
        let start_ord = trick_idx.saturating_mul(4).saturating_add(1);
        let end_ord = trick_idx.saturating_mul(4).saturating_add(trick_len);
        let cur_win_rel = obs.globals[52];

        let mut card_feats = [0.0f32; 52 * 10];
        for c in 0..52usize {
            let row = &obs.cards[c];
            let ord = row[3];
            let is_played = ord > 0;
            let in_cur = trick_len > 0 && ord >= start_ord && ord <= end_ord;
            let is_win = in_cur && cur_win_rel < 4 && row[4].saturating_sub(1) == cur_win_rel;
            let dom = row[6];
            let off = c * 10;
            card_feats[off] = f32::from(row[0] != 0);
            card_feats[off + 1] = f32::from(row[1] != 0);
            card_feats[off + 2] = f32::from(row[2] != 0);
            card_feats[off + 3] = f32::from(row[5] != 0);
            card_feats[off + 4] = f32::from(is_played);
            card_feats[off + 5] = f32::from(in_cur);
            card_feats[off + 6] = f32::from(is_win);
            card_feats[off + 7] = f32::from((dom & 1) != 0);
            card_feats[off + 8] = f32::from((dom & 2) != 0);
            card_feats[off + 9] = f32::from((dom & 4) != 0);
        }

        self.linear_i8_batched::<false>(
            layout.card_feat_proj,
            &card_feats,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[n_g * d..s_c * d],
        );

        let card_emb = *self.model.descriptor(layout.card_emb).unwrap();
        let suit_emb = *self.model.descriptor(layout.suit_emb).unwrap();
        let rank_emb = *self.model.descriptor(layout.rank_emb).unwrap();
        let actor_emb = *self.model.descriptor(layout.card_actor_emb).unwrap();
        let trick_emb = *self.model.descriptor(layout.card_trick_emb).unwrap();
        let pos_emb = *self.model.descriptor(layout.card_pos_emb).unwrap();

        for c in 0..52usize {
            let ord = obs.cards[c][3];
            let (actor_idx, trick_emb_idx, pos_idx) = if ord > 0 {
                let s = (ord as usize) - 1;
                (
                    (obs.cards[c][4] as usize).min(4),
                    ((s / 4) + 1).min(13),
                    ((s % 4) + 1).min(4),
                )
            } else {
                (0, 0, 0)
            };
            let dst = &mut scratch.card_seq[(n_g + c) * d..(n_g + 1 + c) * d];
            self.model.embedding_row_add_scaled(&card_emb, c, dst);
            self.model.embedding_row_add_scaled(&suit_emb, c / 13, dst);
            self.model.embedding_row_add_scaled(&rank_emb, c % 13, dst);
            self.model.embedding_row_add_scaled(&actor_emb, actor_idx, dst);
            self.model.embedding_row_add_scaled(&trick_emb, trick_emb_idx, dst);
            self.model.embedding_row_add_scaled(&pos_emb, pos_idx, dst);
        }
    }

    /// Stage 3 of `V4C`: Suit-equivariant chronological history encoder + relative suit-match attention bias.
    /// Populates `scratch.hist_seq[0..s_h * D]`, `scratch.v4c_hist_suit[0..s_h]`, and `scratch.v4c_hist_lead[0..s_h]`.
    fn encode_history_v4c(
        &self,
        obs: &CanonicalObs,
        layout: &V4cAxialLayout,
        v4c_cfg: V4cAxialConfig,
        scratch: &mut V4TransformerScratch,
    ) -> usize {
        let d = self.cfg.d_model;
        let max_l = self.cfg.max_history_len;

        let mut slot_card = [52u8; 52];
        let mut slot_actor = [4u8; 52];
        let mut max_slot_plus1 = 0usize;
        for c in 0..52usize {
            let ord = obs.cards[c][3];
            if ord > 0 && (ord as usize) <= max_l {
                let slot = (ord as usize) - 1;
                slot_card[slot] = c as u8;
                slot_actor[slot] = obs.cards[c][4].saturating_sub(1) & 3;
                if slot + 1 > max_slot_plus1 {
                    max_slot_plus1 = slot + 1;
                }
            }
        }

        // Token 0 = [CLS_HIST] with suit/lead sentinel 4 (never matches valid suits 0..3)
        let cls_desc = *self.model.descriptor(layout.hist_cls_token).unwrap();
        scratch.hist_seq[..d].fill(0.0);
        self.model
            .embedding_row_add_scaled(&cls_desc, 0, &mut scratch.hist_seq[..d]);
        scratch.v4c_hist_suit[0] = 4;
        scratch.v4c_hist_lead[0] = 4;

        let mut active_slots = [0usize; 52];
        let mut active_roles = [6u8; 52];
        let mut flags_buf = [0.0f32; 52 * 4];
        let mut n_active = 0usize;
        let cur_trick = max_slot_plus1 / 4;

        let card_pts = |c: usize| -> f32 {
            if c == 36 {
                13.0
            } else if c >= 39 {
                1.0
            } else {
                0.0
            }
        };

        for trick in 0..13usize {
            let base = trick * 4;
            if base >= max_slot_plus1 {
                break;
            }
            let lead_card = slot_card[base] as usize;
            let lead_suit = if lead_card < 52 { lead_card / 13 } else { 4 };
            let mut max_rank: i32 = -2;
            let mut cum_pts = 0.0f32;
            for pos in 0..4usize {
                let slot = base + pos;
                if slot >= max_l {
                    break;
                }
                let c = slot_card[slot] as usize;
                if c >= 52 {
                    continue;
                }
                let suit = c / 13;
                let rank = (c % 13) as i32;
                let followed = suit == lead_suit;
                let took_lead = if followed && rank > max_rank {
                    max_rank = rank;
                    true
                } else {
                    false
                };
                cum_pts += card_pts(c);
                let is_cur = trick == cur_trick;
                let foff = n_active * 4;
                flags_buf[foff] = if followed { 1.0 } else { 0.0 };
                flags_buf[foff + 1] = if took_lead { 1.0 } else { 0.0 };
                flags_buf[foff + 2] = cum_pts / 16.0;
                flags_buf[foff + 3] = if is_cur { 1.0 } else { 0.0 };

                // 6-way tactical play role (mirrors `_derive_action_stream_tokens`):
                //   0: lead, 1: follow+took_lead, 2: follow+duck,
                //   3: slough penalty (H or Q♠), 4: slough high (J/Q/K/A), 5: slough low
                let role: u8 = if pos == 0 {
                    0
                } else if followed {
                    if took_lead { 1 } else { 2 }
                } else if suit == 3 || c == 36 {
                    3
                } else if rank >= 9 {
                    4
                } else {
                    5
                };

                active_slots[n_active] = slot;
                active_roles[n_active] = role;
                scratch.v4c_hist_suit[1 + n_active] = suit as u8;
                scratch.v4c_hist_lead[1 + n_active] = lead_suit as u8;
                n_active += 1;
            }
        }

        if n_active > 0 {
            self.linear_i8_batched::<false>(
                layout.hist_flag_proj,
                &flags_buf[..n_active * 4],
                n_active,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.hist_seq[d..(1 + n_active) * d],
            );

            let suit_role_emb = *self.model.descriptor(layout.suit_role_emb).unwrap();
            let rank_emb = *self.model.descriptor(layout.rank_emb).unwrap();
            let lead_role_emb = *self.model.descriptor(layout.hist_lead_role_emb).unwrap();
            let role_emb = *self.model.descriptor(layout.hist_role_emb).unwrap();
            let actor_emb = *self.model.descriptor(layout.hist_actor_emb).unwrap();
            let trick_emb = *self.model.descriptor(layout.hist_trick_emb).unwrap();
            let pos_emb = *self.model.descriptor(layout.hist_pos_emb).unwrap();
            let ord_emb = *self.model.descriptor(layout.hist_ord_emb).unwrap();

            for i in 0..n_active {
                let slot = active_slots[i];
                let c = slot_card[slot] as usize;
                let suit = c / 13;
                let lead_suit = scratch.v4c_hist_lead[1 + i] as usize;
                let actor = slot_actor[slot] as usize;
                let trick = slot / 4;
                let pos = slot % 4;
                let dst = &mut scratch.hist_seq[(1 + i) * d..(2 + i) * d];
                self.model
                    .embedding_row_add_scaled(&suit_role_emb, v4c_cfg.suit_role(suit), dst);
                self.model.embedding_row_add_scaled(&rank_emb, c % 13, dst);
                self.model
                    .embedding_row_add_scaled(&lead_role_emb, v4c_cfg.suit_role(lead_suit), dst);
                self.model
                    .embedding_row_add_scaled(&role_emb, active_roles[i] as usize, dst);
                self.model.embedding_row_add_scaled(&actor_emb, actor, dst);
                self.model.embedding_row_add_scaled(&trick_emb, trick, dst);
                self.model.embedding_row_add_scaled(&pos_emb, pos, dst);
                self.model.embedding_row_add_scaled(&ord_emb, slot, dst);
            }
        }

        let s_h = 1 + n_active;

        for blk in &layout.hist_blocks {
            self.rmsnorm_seq(blk.norm1, &scratch.hist_seq, s_h, &mut scratch.norm_buf);
            self.linear_i8_batched::<false>(
                blk.qkv_proj,
                &scratch.norm_buf,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            self.self_attention_sdpa_biased(
                &mut scratch.qkv_buf,
                s_h,
                blk.q_norm,
                blk.k_norm,
                &layout.hist_rel_suit_bias,
                &scratch.v4c_hist_suit[..s_h],
                &scratch.v4c_hist_lead[..s_h],
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.out_proj,
                &scratch.attn_out,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.hist_seq,
            );
            self.run_swiglu_residual(
                blk.norm2,
                blk.w_gate_up,
                blk.w_down,
                &mut scratch.hist_seq,
                s_h,
                &mut scratch.norm_buf,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.ffn_gate_up,
                &mut scratch.ffn_act,
            );
        }
        for t in 0..s_h {
            self.rmsnorm_inplace(
                layout.hist_norm_out,
                &mut scratch.hist_seq[t * d..(t + 1) * d],
            );
        }
        s_h
    }

    /// Encode V4C suit-invariant global token (`card_seq[0..D]`), optional register tokens (`card_seq[D..n_g*D]`),
    /// and initial `4×13` card grid (`card_seq[n_g*D..s_c*D]`).
    fn encode_v4c_grid_and_global(
        &self,
        obs: &CanonicalObs,
        layout: &V4cAxialLayout,
        v4c_cfg: V4cAxialConfig,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();

        // Split 66-dim global_feats -> 46-dim suit-invariant global + [4, 5] per-suit features
        let gfeats = if self.util_res_flags != 0 {
            build_v4_teacher_global_feats_v13(obs)
        } else {
            build_v4_teacher_global_feats(obs)
        };
        let mut g_inv = [0.0f32; V4C_NUM_GLOBAL_INV];
        g_inv[0..13].copy_from_slice(&gfeats[0..13]);
        g_inv[13..25].copy_from_slice(&gfeats[29..41]);
        g_inv[25..46].copy_from_slice(&gfeats[45..66]);

        let mut suit_feats = [[0.0f32; 5]; 4];
        for s in 0..4usize {
            suit_feats[s][0] = gfeats[13 + s];
            suit_feats[s][1] = gfeats[13 + 4 + s];
            suit_feats[s][2] = gfeats[13 + 8 + s];
            suit_feats[s][3] = gfeats[13 + 12 + s];
            suit_feats[s][4] = gfeats[41 + s];
        }

        // Token 0: global_tok = global_inv_encoder(g_inv)
        self.linear_i8_batched::<false>(
            layout.global_inv_enc_0,
            &g_inv,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.norm_buf[..d],
        );
        self.rmsnorm_inplace(layout.global_inv_enc_1, &mut scratch.norm_buf[..d]);
        Self::silu_inplace_fast(&mut scratch.norm_buf[..d]);
        self.linear_i8_batched::<false>(
            layout.global_inv_enc_3,
            &scratch.norm_buf[..d],
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[..d],
        );

        // Tokens 1..n_g: optional learned global register tokens (`card_reg_tokens`)
        if let Some(reg_desc_id) = layout.card_reg_tokens {
            let reg_desc = *self.model.descriptor(reg_desc_id).unwrap();
            for r in 0..self.cfg.n_reg_tokens {
                let dst = &mut scratch.card_seq[(1 + r) * d..(2 + r) * d];
                dst.fill(0.0);
                self.model.embedding_row_add_scaled(&reg_desc, r, dst);
            }
        }

        // 19-dim (legacy) or 20-dim (v13: + is_2c_active) per-cell grid features:
        // card_bin(7) + domain_mask(3) + suit_feats(5) + grid_static(4) [+ is_2c_active(1)]
        let trick_idx = obs.globals[45];
        let trick_len = obs.globals[46].min(3);
        let start_ord = trick_idx.saturating_mul(4).saturating_add(1);
        let end_ord = trick_idx.saturating_mul(4).saturating_add(trick_len);
        let cur_win_rel = obs.globals[52];

        let gdim = self.grid_feat_dim;
        debug_assert!(gdim == 19 || gdim == 20);
        let mut grid_in = [0.0f32; 52 * 20];
        for c in 0..52usize {
            let s = c / 13;
            let r = c % 13;
            let row = &obs.cards[c];
            let ord = row[3];
            let is_played = ord > 0;
            let in_cur = trick_len > 0 && ord >= start_ord && ord <= end_ord;
            let is_win = in_cur && cur_win_rel < 4 && row[4].saturating_sub(1) == cur_win_rel;
            let dom = row[6];
            let off = c * gdim;
            grid_in[off] = f32::from(row[0] != 0);
            grid_in[off + 1] = f32::from(row[1] != 0);
            grid_in[off + 2] = f32::from(row[2] != 0);
            grid_in[off + 3] = f32::from(row[5] != 0);
            grid_in[off + 4] = f32::from(is_played);
            grid_in[off + 5] = f32::from(in_cur);
            grid_in[off + 6] = f32::from(is_win);
            grid_in[off + 7] = f32::from((dom & 1) != 0);
            grid_in[off + 8] = f32::from((dom & 2) != 0);
            grid_in[off + 9] = f32::from((dom & 4) != 0);
            grid_in[off + 10..off + 15].copy_from_slice(&suit_feats[s]);
            grid_in[off + 15] = if c == 36 { 1.0 } else { 0.0 };
            grid_in[off + 16] = if s == 2 { 1.0 } else { 0.0 };
            grid_in[off + 17] = if s == 3 { 1.0 } else { 0.0 };
            grid_in[off + 18] = (r as f32) / 12.0;
            if gdim == 20 {
                grid_in[off + 19] = if c == 0 && trick_idx == 0 { 1.0 } else { 0.0 };
            }
        }

        self.linear_i8_batched::<false>(
            layout.grid_in_proj,
            &grid_in[..52 * gdim],
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[n_g * d..s_c * d],
        );

        let suit_role_emb = *self.model.descriptor(layout.suit_role_emb).unwrap();
        let rank_emb = *self.model.descriptor(layout.rank_emb).unwrap();
        let actor_emb = *self.model.descriptor(layout.card_actor_emb).unwrap();
        let trick_emb = *self.model.descriptor(layout.card_trick_emb).unwrap();
        let pos_emb = *self.model.descriptor(layout.card_pos_emb).unwrap();

        for c in 0..52usize {
            let ord = obs.cards[c][3];
            let (actor_idx, trick_emb_idx, pos_idx) = if ord > 0 {
                let s = (ord as usize) - 1;
                (
                    (obs.cards[c][4] as usize).min(4),
                    ((s / 4) + 1).min(13),
                    ((s % 4) + 1).min(4),
                )
            } else {
                (0, 0, 0)
            };
            let dst = &mut scratch.card_seq[(n_g + c) * d..(n_g + 1 + c) * d];
            self.model
                .embedding_row_add_scaled(&suit_role_emb, v4c_cfg.suit_role(c / 13), dst);
            self.model.embedding_row_add_scaled(&rank_emb, c % 13, dst);
            self.model.embedding_row_add_scaled(&actor_emb, actor_idx, dst);
            self.model.embedding_row_add_scaled(&trick_emb, trick_emb_idx, dst);
            self.model.embedding_row_add_scaled(&pos_emb, pos_idx, dst);
        }
    }

    /// Stage 1 & Stage 2 of `V4C`: 4×13 Suit-Equivariant ResNet Stem + Axial-Attention blocks.
    /// Reads `global_tok` from `card_seq[0..D]` and updates `grid` in-place at `card_seq[n_g*D..s_c*D]`.
    fn run_v4c_stem_and_axial(
        &self,
        layout: &V4cAxialLayout,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let grid_off = n_g * d;
        let grid_end = grid_off + 52 * d;

        // Stage 1: Suit-Equivariant 4×13 ResNet Stem
        for blk in &layout.stem_blocks {
            // 1a. h = norm1(grid) * (1 + scale) + shift
            self.rmsnorm_seq(
                blk.norm1,
                &scratch.card_seq[grid_off..grid_end],
                52,
                &mut scratch.norm_buf,
            );
            self.linear_i8_batched::<false>(
                blk.film,
                &scratch.card_seq[0..d],
                1,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_film,
            );
            {
                let (scale, shift) = scratch.v4c_film.split_at(d);
                for t in 0..52usize {
                    let row = &mut scratch.norm_buf[t * d..(t + 1) * d];
                    for k in 0..d {
                        row[k] = row[k] * (1.0 + scale[k]) + shift[k];
                    }
                }
            }

            // 1b. Zero-padded (1, 3) rank window -> [52, 3*D]
            for s in 0..4usize {
                for r in 0..13usize {
                    let cell = s * 13 + r;
                    let wbase = cell * 3 * d;
                    if r == 0 {
                        scratch.v4c_win[wbase..wbase + d].fill(0.0);
                    } else {
                        let prev = (cell - 1) * d;
                        scratch.v4c_win[wbase..wbase + d]
                            .copy_from_slice(&scratch.norm_buf[prev..prev + d]);
                    }
                    let cur = cell * d;
                    scratch.v4c_win[wbase + d..wbase + 2 * d]
                        .copy_from_slice(&scratch.norm_buf[cur..cur + d]);
                    if r == 12 {
                        scratch.v4c_win[wbase + 2 * d..wbase + 3 * d].fill(0.0);
                    } else {
                        let next = (cell + 1) * d;
                        scratch.v4c_win[wbase + 2 * d..wbase + 3 * d]
                            .copy_from_slice(&scratch.norm_buf[next..next + d]);
                    }
                }
            }

            // 1c. h_act = silu(conv_rank(h_win))
            self.linear_i8_batched::<false>(
                blk.conv_rank,
                &scratch.v4c_win,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_h_act,
            );
            Self::silu_inplace_fast(&mut scratch.v4c_h_act);

            // 1d. Equivariant cross-suit (dim=1) & cross-rank (dim=2) means
            // Paired `(C+D)+(S+H)` summation preserves bit-exact `C <-> D` equivariance!
            for r in 0..13usize {
                let c0 = r * d;
                let c1 = (13 + r) * d;
                let c2 = (26 + r) * d;
                let c3 = (39 + r) * d;
                let dst = &mut scratch.v4c_suit_mean[r * d..(r + 1) * d];
                for k in 0..d {
                    let cd = scratch.v4c_h_act[c0 + k] + scratch.v4c_h_act[c1 + k];
                    let sh = scratch.v4c_h_act[c2 + k] + scratch.v4c_h_act[c3 + k];
                    dst[k] = 0.25 * (cd + sh);
                }
            }
            let inv_13 = 1.0f32 / 13.0;
            for s in 0..4usize {
                let dst = &mut scratch.v4c_rank_mean[s * d..(s + 1) * d];
                dst.fill(0.0);
                for r in 0..13usize {
                    let src = &scratch.v4c_h_act[(s * 13 + r) * d..(s * 13 + r + 1) * d];
                    for k in 0..d {
                        dst[k] += src[k];
                    }
                }
                for k in 0..d {
                    dst[k] *= inv_13;
                }
            }

            // 1e. mixed = proj_local(h_act) + proj_suit_mean(suit_mean) + proj_rank_mean(rank_mean)
            self.linear_i8_batched::<false>(
                blk.proj_local,
                &scratch.v4c_h_act,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.attn_out[..52 * d],
            );
            self.linear_i8_batched::<false>(
                blk.proj_suit_mean,
                &scratch.v4c_suit_mean,
                13,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_suit_proj,
            );
            self.linear_i8_batched::<false>(
                blk.proj_rank_mean,
                &scratch.v4c_rank_mean,
                4,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_rank_proj,
            );
            for s in 0..4usize {
                let rp = &scratch.v4c_rank_proj[s * d..(s + 1) * d];
                for r in 0..13usize {
                    let sp = &scratch.v4c_suit_proj[r * d..(r + 1) * d];
                    let dst = &mut scratch.attn_out[(s * 13 + r) * d..(s * 13 + r + 1) * d];
                    for k in 0..d {
                        dst[k] += sp[k] + rp[k];
                    }
                }
            }

            // 1f. grid += out_proj(silu(norm2(mixed)))
            self.rmsnorm_seq(blk.norm2, &scratch.attn_out, 52, &mut scratch.norm_buf);
            Self::silu_inplace_fast(&mut scratch.norm_buf[..52 * d]);
            self.linear_i8_batched::<true>(
                blk.out_proj,
                &scratch.norm_buf,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_seq[grid_off..grid_end],
            );
        }

        // Stage 2: 4×13 Axial-Attention Blocks (Intra-Suit Rank + Cross-Suit + SwiGLU)
        for blk in &layout.axial_blocks {
            // 2a. Intra-suit Rank-Axis Self-Attention: [4, 16, D] (batched 64-token GEMMs)
            self.rmsnorm_seq(
                blk.norm_rank,
                &scratch.card_seq[grid_off..grid_end],
                52,
                &mut scratch.norm_buf,
            );
            let suit_reg_desc = *self.model.descriptor(blk.suit_reg_tokens).unwrap();
            // Decode 3 suit_reg_tokens once into suit 0 prefix, then reuse for suits 1..4
            scratch.v4c_axial_in[..3 * d].fill(0.0);
            for reg_idx in 0..3usize {
                self.model.embedding_row_add_scaled(
                    &suit_reg_desc,
                    reg_idx,
                    &mut scratch.v4c_axial_in[reg_idx * d..(reg_idx + 1) * d],
                );
            }
            for s in 0..4usize {
                let dst_suit = s * 16 * d;
                if s > 0 {
                    scratch
                        .v4c_axial_in
                        .copy_within(0..3 * d, dst_suit);
                }
                scratch.v4c_axial_in[dst_suit + 3 * d..dst_suit + 16 * d]
                    .copy_from_slice(&scratch.norm_buf[s * 13 * d..(s + 1) * 13 * d]);
            }

            self.linear_i8_batched::<false>(
                blk.rank_qkv,
                &scratch.v4c_axial_in,
                64,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            for s in 0..4usize {
                self.self_attention_sdpa(
                    &mut scratch.qkv_buf[s * 16 * 3 * d..(s + 1) * 16 * 3 * d],
                    16,
                    blk.rank_q_norm,
                    blk.rank_k_norm,
                    &mut scratch.sdpa_k,
                    &mut scratch.sdpa_v,
                    &mut scratch.attn_scores,
                    &mut scratch.attn_out[s * 16 * d..(s + 1) * 16 * d],
                );
            }
            self.linear_i8_batched::<false>(
                blk.rank_out,
                &scratch.attn_out,
                64,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_axial_out,
            );
            let inv_3 = 1.0f32 / 3.0;
            for s in 0..4usize {
                let sbase = s * 16 * d;
                let reg_sum = &mut scratch.norm_buf[..d];
                for k in 0..d {
                    reg_sum[k] = (scratch.v4c_axial_out[sbase + k]
                        + scratch.v4c_axial_out[sbase + d + k]
                        + scratch.v4c_axial_out[sbase + 2 * d + k])
                        * inv_3;
                }
                for r in 0..13usize {
                    let src = &scratch.v4c_axial_out[sbase + (3 + r) * d..sbase + (4 + r) * d];
                    let dst =
                        &mut scratch.card_seq[grid_off + (s * 13 + r) * d..grid_off + (s * 13 + r + 1) * d];
                    for k in 0..d {
                        dst[k] += src[k] + reg_sum[k];
                    }
                }
            }

            // 2b. Cross-Suit Self-Attention at each rank: [13, 4, D] (batched 52-token GEMMs)
            self.rmsnorm_seq(
                blk.norm_suit,
                &scratch.card_seq[grid_off..grid_end],
                52,
                &mut scratch.norm_buf,
            );
            for r in 0..13usize {
                for s in 0..4usize {
                    let dst = (r * 4 + s) * d;
                    let src = (s * 13 + r) * d;
                    scratch.v4c_axial_in[dst..dst + d]
                        .copy_from_slice(&scratch.norm_buf[src..src + d]);
                }
            }
            self.linear_i8_batched::<false>(
                blk.suit_qkv,
                &scratch.v4c_axial_in,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            for r in 0..13usize {
                self.self_attention_sdpa(
                    &mut scratch.qkv_buf[r * 4 * 3 * d..(r + 1) * 4 * 3 * d],
                    4,
                    blk.suit_q_norm,
                    blk.suit_k_norm,
                    &mut scratch.sdpa_k,
                    &mut scratch.sdpa_v,
                    &mut scratch.attn_scores,
                    &mut scratch.attn_out[r * 4 * d..(r + 1) * 4 * d],
                );
            }
            self.linear_i8_batched::<false>(
                blk.suit_out,
                &scratch.attn_out,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.v4c_axial_out,
            );
            for r in 0..13usize {
                for s in 0..4usize {
                    let src = &scratch.v4c_axial_out[(r * 4 + s) * d..(r * 4 + s + 1) * d];
                    let dst =
                        &mut scratch.card_seq[grid_off + (s * 13 + r) * d..grid_off + (s * 13 + r + 1) * d];
                    for k in 0..d {
                        dst[k] += src[k];
                    }
                }
            }

            // 2c. SwiGLU FFN on 52 grid cells
            self.run_swiglu_residual(
                blk.norm_ffn,
                blk.w_gate_up,
                blk.w_down,
                &mut scratch.card_seq[grid_off..grid_end],
                52,
                &mut scratch.norm_buf,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.ffn_gate_up,
                &mut scratch.ffn_act,
            );
        }
    }

    /// Pool `[global_tok (mean of 0..n_g), hist_cls, hand_mean, unseen_mean]` into `scratch.pooled`.
    fn pool_state_into_scratch(
        &self,
        obs: &CanonicalObs,
        heads: &ReadoutHeadDescs,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();

        if n_g == 1 {
            scratch.pool_in[0..d].copy_from_slice(&scratch.card_seq[0..d]);
        } else {
            scratch.pool_in[0..d].fill(0.0);
            for g in 0..n_g {
                let tok = &scratch.card_seq[g * d..(g + 1) * d];
                for k in 0..d {
                    scratch.pool_in[k] += tok[k];
                }
            }
            let inv_g = 1.0 / (n_g as f32);
            for k in 0..d {
                scratch.pool_in[k] *= inv_g;
            }
        }
        scratch.pool_in[d..2 * d].copy_from_slice(&scratch.hist_seq[0..d]);
        scratch.pool_in[2 * d..4 * d].fill(0.0);
        let mut n_hand = 0u32;
        let mut n_unseen = 0u32;
        for c in 0..52usize {
            let tok = &scratch.card_seq[(n_g + c) * d..(n_g + 1 + c) * d];
            if obs.cards[c][0] != 0 {
                n_hand += 1;
                for k in 0..d {
                    scratch.pool_in[2 * d + k] += tok[k];
                }
            } else if obs.cards[c][3] == 0 {
                n_unseen += 1;
                for k in 0..d {
                    scratch.pool_in[3 * d + k] += tok[k];
                }
            }
        }
        let inv_hand = 1.0 / (n_hand.max(1) as f32);
        let inv_unseen = 1.0 / (n_unseen.max(1) as f32);
        for k in 0..d {
            scratch.pool_in[2 * d + k] *= inv_hand;
            scratch.pool_in[3 * d + k] *= inv_unseen;
        }
        self.linear_i8_batched::<false>(
            heads.state_pool_0,
            &scratch.pool_in,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.pooled,
        );
        self.rmsnorm_inplace(heads.state_pool_1, &mut scratch.pooled);
        Self::silu_inplace_fast(&mut scratch.pooled);
    }

    /// Evaluate Head 2 (149-dim factored value) and Head 3 (direct match-utility residual)
    /// from `scratch.pooled`. Bit-exact between `forward_with_scratch` and `eval_value_with_scratch`.
    fn eval_value_heads(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        heads: &ReadoutHeadDescs,
        scratch: &mut V4TransformerScratch,
    ) -> ([f32; NUM_VALUE_LOGITS], [f32; 4], [f32; 4], [f32; 4]) {
        let d = self.cfg.d_model;

        // Head 2: 149-dim Factored Value Head
        let mut value_logits = [0.0f32; NUM_VALUE_LOGITS];
        self.linear_i8_batched::<false>(
            heads.value_factored,
            &scratch.pooled,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut value_logits,
        );
        let base_u_rel = if let Some(c) = cache {
            let mut class = [0.0f32; 5];
            class.copy_from_slice(&value_logits[..5]);
            let mut comp = [0.0f32; 144];
            comp.copy_from_slice(&value_logits[5..]);
            let ctx = outcome_context_from_obs(obs);
            compose_value(&class, &comp, &ctx, c, my_seat)
        } else {
            [0.25; 4]
        };

        // Head 3: Direct Match-Utility Residual Head
        let (utility_residual, value_rel) = match cache {
            Some(c)
                if UtilityComposeMode::for_objective(c.objective())
                    != UtilityComposeMode::for_objective(self.rules.objective()) =>
            {
                ([0.0f32; 4], base_u_rel)
            }
            _ => {
                let is_v13 = self.util_res_flags != 0;
                let score_ctx = if is_v13 {
                    build_student_score_ctx_v13(obs, cache.map(|_| base_u_rel))
                } else {
                    // Legacy v12 models were trained with base_u=None (score_ctx[0..4]=0.25)
                    // and standalone softmax(residual) / sigmoid(residual).
                    build_student_score_ctx(obs, None)
                };
                scratch.util_in[..d].copy_from_slice(&scratch.pooled);
                scratch.util_in[d..d + NUM_STUDENT_SCORE_CTX].copy_from_slice(&score_ctx);
                self.linear_i8_batched::<false>(
                    heads.util_res_0,
                    &scratch.util_in,
                    1,
                    &mut scratch.q_act,
                    &mut scratch.s_act,
                    &mut scratch.util_h,
                );
                self.model
                    .rmsnorm_into(heads.util_res_1, &scratch.util_h, &mut scratch.util_h_norm)
                    .expect("util_res rmsnorm");
                Self::silu_inplace_fast(&mut scratch.util_h_norm);
                let mut residual = [0.0f32; 4];
                self.linear_i8_batched::<false>(
                    heads.util_res_3,
                    &scratch.util_h_norm,
                    1,
                    &mut scratch.q_act,
                    &mut scratch.s_act,
                    &mut residual,
                );
                let mode = cache
                    .map(|c| UtilityComposeMode::for_objective(c.objective()))
                    .unwrap_or(self.cfg.utility_mode);
                if is_v13 {
                    for r in &mut residual {
                        *r = 2.0 * r.tanh();
                    }
                    let composed = compose_utility_residual(residual, base_u_rel, mode);
                    (residual, composed)
                } else {
                    let uniform_base = match mode {
                        UtilityComposeMode::Simplex => [0.25; 4],
                        UtilityComposeMode::Logit => [0.5; 4],
                    };
                    let composed = compose_utility_residual(residual, uniform_base, mode);
                    (residual, composed)
                }
            }
        };
        (value_logits, base_u_rel, utility_residual, value_rel)
    }

    /// Shared readout heads for both `V4A` and `V4C`:
    /// pooled state -> policy (+ optional tactical modulation), 149-dim value, direct utility residual, belief [52×3].
    fn run_readout_heads(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        heads: &ReadoutHeadDescs,
        scratch: &mut V4TransformerScratch,
    ) -> V4TransformerOutput {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();

        self.pool_state_into_scratch(obs, heads, scratch);

        // Head 1: Policy (per-card readout + optional tactical modulation)
        let card_toks = &scratch.card_seq[n_g * d..s_c * d];
        self.linear_i8_batched::<false>(
            heads.policy_card_0,
            card_toks,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_mid,
        );
        Self::silu_inplace_fast(&mut scratch.card_mid);
        let mut policy_logits = [0.0f32; 52];
        self.linear_i8_batched::<false>(
            heads.policy_card_2,
            &scratch.card_mid,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut policy_logits,
        );
        let legal_mask = obs.legal_mask();
        if let Some(tac_desc) = heads.policy_tactical {
            let mut g_tac = [0.0f32; NUM_PLAY_TACTICAL_FEATURES];
            self.linear_i8_batched::<false>(
                tac_desc,
                &scratch.pooled,
                1,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut g_tac,
            );
            add_tactical_dots_into(obs, &g_tac, legal_mask, &mut policy_logits);
        }
        let (policy_probs, best_card) = masked_softmax_52(&policy_logits, legal_mask);

        // Head 2 + Head 3: Factored Value + Direct Match-Utility Residual
        let (value_logits, base_u_rel, utility_residual, value_rel) =
            self.eval_value_heads(obs, cache, my_seat, heads, scratch);

        // Head 4: Unified Per-Card Opponent Belief Head [52, 3]
        let card_toks = &scratch.card_seq[n_g * d..s_c * d];
        let belief_logits = if let (Some(b0), Some(b2)) = (heads.belief_card_0, heads.belief_card_2)
        {
            self.linear_i8_batched::<false>(
                b0,
                card_toks,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_mid,
            );
            Self::silu_inplace_fast(&mut scratch.card_mid);
            let mut bel = [0.0f32; 156];
            self.linear_i8_batched::<false>(
                b2,
                &scratch.card_mid,
                52,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut bel,
            );
            Some(bel)
        } else {
            None
        };

        V4TransformerOutput {
            policy_logits,
            policy_probs,
            best_card,
            value_logits,
            base_u_rel,
            utility_residual,
            value_rel,
            belief_logits,
        }
    }

    fn encode_backbone_v4a(
        &self,
        obs: &CanonicalObs,
        layout: &TransformerLayout,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let s_c = self.cfg.card_seq_len();

        // Stage A: Chronological Play-Sequence Encoder
        let s_h = self.encode_history(obs, layout, scratch);

        // Stage B: (n_g + 52)-token Card-Attention + History Cross-Attention Transformer
        self.encode_cards(obs, layout, scratch);
        for blk in &layout.card_blocks {
            // 1. Card Self-Attention
            self.rmsnorm_seq(blk.norm_self, &scratch.card_seq, s_c, &mut scratch.norm_buf);
            self.linear_i8_batched::<false>(
                blk.self_qkv,
                &scratch.norm_buf,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            self.self_attention_sdpa(
                &mut scratch.qkv_buf,
                s_c,
                blk.self_q_norm,
                blk.self_k_norm,
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.self_out,
                &scratch.attn_out,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_seq,
            );

            // 2. Card -> History Cross-Attention
            self.rmsnorm_seq(blk.norm_cross_q, &scratch.card_seq, s_c, &mut scratch.norm_buf);
            self.rmsnorm_seq(
                blk.norm_cross_kv,
                &scratch.hist_seq,
                s_h,
                &mut scratch.kv_norm_buf,
            );
            self.linear_i8_batched::<false>(
                blk.cross_q,
                &scratch.norm_buf,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf[..s_c * d],
            );
            self.linear_i8_batched::<false>(
                blk.cross_kv,
                &scratch.kv_norm_buf,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.kv_buf[..s_h * 2 * d],
            );
            self.cross_attention_sdpa(
                &mut scratch.qkv_buf[..s_c * d],
                &mut scratch.kv_buf[..s_h * 2 * d],
                s_c,
                s_h,
                blk.cross_q_norm,
                blk.cross_k_norm,
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.cross_out,
                &scratch.attn_out,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_seq,
            );

            // 3. SwiGLU FFN
            self.run_swiglu_residual(
                blk.norm_ffn,
                blk.w_gate_up,
                blk.w_down,
                &mut scratch.card_seq,
                s_c,
                &mut scratch.norm_buf,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.ffn_gate_up,
                &mut scratch.ffn_act,
            );
        }
        for t in 0..s_c {
            self.rmsnorm_inplace(
                layout.card_norm_out,
                &mut scratch.card_seq[t * d..(t + 1) * d],
            );
        }
    }

    fn encode_backbone_v4c(
        &self,
        obs: &CanonicalObs,
        layout: &V4cAxialLayout,
        scratch: &mut V4TransformerScratch,
    ) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();
        let v4c_cfg = self.v4c_cfg.expect("v4c_cfg present for V4C layout");

        // Inputs + Stage 1 (4×13 ResNet Stem) + Stage 2 (4×13 Axial-Attention)
        self.encode_v4c_grid_and_global(obs, layout, v4c_cfg, scratch);
        self.run_v4c_stem_and_axial(layout, scratch);

        // Stage 3: Suit-Equivariant History Encoder
        let s_h = self.encode_history_v4c(obs, layout, v4c_cfg, scratch);

        // Stage 4: Global Card Self-Attention + Biased History Cross-Attention + SwiGLU
        for blk in &layout.card_blocks {
            // 1. Global Card Self-Attention
            self.rmsnorm_seq(blk.norm_self, &scratch.card_seq, s_c, &mut scratch.norm_buf);
            self.linear_i8_batched::<false>(
                blk.self_qkv,
                &scratch.norm_buf,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf,
            );
            self.self_attention_sdpa(
                &mut scratch.qkv_buf,
                s_c,
                blk.self_q_norm,
                blk.self_k_norm,
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.self_out,
                &scratch.attn_out,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_seq,
            );

            // 2. Card -> History Cross-Attention with C<->D-invariant suit-match bias
            self.rmsnorm_seq(blk.norm_cross_q, &scratch.card_seq, s_c, &mut scratch.norm_buf);
            self.rmsnorm_seq(
                blk.norm_cross_kv,
                &scratch.hist_seq,
                s_h,
                &mut scratch.kv_norm_buf,
            );
            self.linear_i8_batched::<false>(
                blk.cross_q,
                &scratch.norm_buf,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.qkv_buf[..s_c * d],
            );
            self.linear_i8_batched::<false>(
                blk.cross_kv,
                &scratch.kv_norm_buf,
                s_h,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.kv_buf[..s_h * 2 * d],
            );
            self.cross_attention_sdpa_biased(
                &mut scratch.qkv_buf[..s_c * d],
                &mut scratch.kv_buf[..s_h * 2 * d],
                s_c,
                s_h,
                n_g,
                blk.cross_q_norm,
                blk.cross_k_norm,
                &layout.cross_rel_suit_bias,
                &scratch.v4c_hist_suit[..s_h],
                &scratch.v4c_hist_lead[..s_h],
                &mut scratch.sdpa_k,
                &mut scratch.sdpa_v,
                &mut scratch.attn_scores,
                &mut scratch.attn_out,
            );
            self.linear_i8_batched::<true>(
                blk.cross_out,
                &scratch.attn_out,
                s_c,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.card_seq,
            );

            // 3. SwiGLU FFN
            self.run_swiglu_residual(
                blk.norm_ffn,
                blk.w_gate_up,
                blk.w_down,
                &mut scratch.card_seq,
                s_c,
                &mut scratch.norm_buf,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.ffn_gate_up,
                &mut scratch.ffn_act,
            );
        }
        for t in 0..s_c {
            self.rmsnorm_inplace(
                layout.card_norm_out,
                &mut scratch.card_seq[t * d..(t + 1) * d],
            );
        }
    }

    /// Full zero-allocation forward pass at the search root (`V4A` or native `V4C`):
    /// produces policy logits/probs, 149-dim factored value, composed direct utility residual,
    /// and unified `[52×3]` opponent belief logits in ONE pass!
    pub fn forward_with_scratch(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        scratch: &mut V4TransformerScratch,
    ) -> V4TransformerOutput {
        debug_assert!(
            scratch.matches_net(self),
            "V4TransformerScratch must match net architecture & config (use net.make_scratch())"
        );
        match &self.layout {
            TransformerLayoutKind::V4A(layout) => {
                self.encode_backbone_v4a(obs, layout, scratch);
                self.run_readout_heads(obs, cache, my_seat, &layout.heads, scratch)
            }
            TransformerLayoutKind::V4C(layout) => {
                self.encode_backbone_v4c(obs, layout, scratch);
                self.run_readout_heads(obs, cache, my_seat, &layout.heads, scratch)
            }
        }
    }

    /// Value-only zero-allocation forward pass (`V4A` or native `V4C`; skips both 52-token policy & belief heads).
    /// Bit-exact with `forward_with_scratch(...).value_rel`.
    pub fn eval_value_with_scratch(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        scratch: &mut V4TransformerScratch,
    ) -> [f32; 4] {
        debug_assert!(
            scratch.matches_net(self),
            "V4TransformerScratch must match net architecture & config (use net.make_scratch())"
        );
        match &self.layout {
            TransformerLayoutKind::V4A(layout) => {
                self.encode_backbone_v4a(obs, layout, scratch);
                self.pool_state_into_scratch(obs, &layout.heads, scratch);
                self.eval_value_heads(obs, cache, my_seat, &layout.heads, scratch).3
            }
            TransformerLayoutKind::V4C(layout) => {
                self.encode_backbone_v4c(obs, layout, scratch);
                self.pool_state_into_scratch(obs, &layout.heads, scratch);
                self.eval_value_heads(obs, cache, my_seat, &layout.heads, scratch).3
            }
        }
    }

    /// Convenience allocating wrapper around [`Self::forward_with_scratch`].
    pub fn forward(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
    ) -> V4TransformerOutput {
        let mut scratch = self.make_scratch();
        self.forward_with_scratch(obs, cache, my_seat, &mut scratch)
    }

    /// Zero-allocation, lock-free thread-local root evaluation.
    /// Reuses a per-thread [`V4TransformerScratch`] across moves and Rayon workers,
    /// re-allocating only if architecture or shape (`d_model`, `d_ff`, `max_history_len`,
    /// `card_seq_len`, or `utility_hidden`) changes.
    pub fn eval_root_tl(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
    ) -> V4TransformerOutput {
        V4_TRANSFORMER_TL_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let needs_alloc = slot.as_ref().is_none_or(|s| !s.matches_net(self));
            if needs_alloc {
                *slot = Some(self.make_scratch());
            }
            let scratch = slot.as_mut().expect("thread-local scratch initialized");
            self.forward_with_scratch(obs, cache, my_seat, scratch)
        })
    }

    /// Zero-allocation, lock-free thread-local value-only evaluation for 1-cycle lookahead
    /// (skips 52-token policy & belief heads; bit-exact with `eval_root_tl(...).value_rel`).
    pub fn eval_value_tl(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
    ) -> [f32; 4] {
        V4_TRANSFORMER_TL_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let needs_alloc = slot.as_ref().is_none_or(|s| !s.matches_net(self));
            if needs_alloc {
                *slot = Some(self.make_scratch());
            }
            let scratch = slot.as_mut().expect("thread-local scratch initialized");
            self.eval_value_with_scratch(obs, cache, my_seat, scratch)
        })
    }
}

#[inline]
fn masked_softmax_52(logits: &[f32; 52], mask: u64) -> ([f32; 52], Option<usize>) {
    let mut probs = [0.0f32; 52];
    let mut max_v = f32::NEG_INFINITY;
    let mut best = None;
    let mut bits = mask;
    while bits != 0 {
        let c = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if best.is_none() || logits[c] > max_v {
            max_v = logits[c];
            best = Some(c);
        }
    }
    if max_v.is_finite() {
        let mut sum = 0.0f32;
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let e = (logits[c] - max_v).exp();
            probs[c] = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let mut bits = mask;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                probs[c] *= inv;
            }
        }
    }
    (probs, best)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::card::{Card, CardSet, PassDirection};
    use crate::core::game::{Deal, HandState};
    use crate::core::rules::MatchObjective;
    use crate::ml::ihbn::{IhbnWriteDesc, dot_i8_scalar, write_ihbn_bytes};
    use rand::{RngCore, SeedableRng, rngs::SmallRng};

    /// Build a valid synthetic `PlayBeliefTransformerV4` `.ihbn` binary for any config (legacy `util_res_flags = 0`).
    pub(crate) fn build_synthetic_v4_transformer(
        cfg: &V4TransformerConfig,
        rules: ModelRules,
        zero_util_out: bool,
        seed: u64,
    ) -> Vec<u8> {
        build_synthetic_v4_transformer_with_flags(cfg, rules, zero_util_out, 0, seed)
    }

    fn build_synthetic_v4_transformer_with_flags(
        cfg: &V4TransformerConfig,
        rules: ModelRules,
        zero_util_out: bool,
        util_res_flags: u32,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let dh = cfg.head_dim;

        let mk_emb = |rng: &mut SmallRng, rows: usize, cols: usize| -> IhbnWriteDesc {
            let q: Vec<i8> = (0..rows * cols)
                .map(|_| ((rng.next_u32() % 121) as i32 - 60) as i8)
                .collect();
            IhbnWriteDesc::EmbedBag {
                rows,
                cols,
                q,
                scales: vec![0.004; cols],
                biases: vec![0.0; cols],
            }
        };
        let mk_aff = |rng: &mut SmallRng,
                      rows: usize,
                      cols: usize,
                      with_bias: bool,
                      zero_all: bool|
         -> IhbnWriteDesc {
            let q: Vec<i8> = if zero_all {
                vec![0i8; rows * cols]
            } else {
                (0..rows * cols)
                    .map(|_| ((rng.next_u32() % 121) as i32 - 60) as i8)
                    .collect()
            };
            let biases: Vec<f32> = if with_bias && !zero_all {
                (0..rows)
                    .map(|_| ((rng.next_u32() % 200) as f32 - 100.0) * 0.001)
                    .collect()
            } else {
                vec![0.0; rows]
            };
            IhbnWriteDesc::Affine {
                rows,
                cols,
                q,
                scales: vec![if zero_all { 1.0 } else { 0.003 }; rows],
                biases,
            }
        };
        let mk_rms = |rng: &mut SmallRng, dim: usize| -> IhbnWriteDesc {
            let weights: Vec<f32> = (0..dim)
                .map(|_| 0.8 + ((rng.next_u32() % 40) as f32) * 0.01)
                .collect();
            IhbnWriteDesc::RmsNorm {
                dim,
                eps: 1e-6,
                weights,
            }
        };

        let mut descs = Vec::new();
        descs.push(IhbnWriteDesc::MetaU32 {
            values: vec![
                1,
                d as u32,
                cfg.n_heads as u32,
                f as u32,
                cfg.n_hist_layers as u32,
                cfg.n_card_layers as u32,
                cfg.max_history_len as u32,
                u32::from(cfg.qk_norm),
                cfg.utility_hidden as u32,
                cfg.utility_mode as u32,
                u32::from(cfg.use_tactical_modulation),
                u32::from(cfg.has_belief_head),
                cfg.n_reg_tokens as u32,
                util_res_flags,
                0,
                0,
            ],
        });
        descs.push(mk_emb(&mut rng, 5, d));
        descs.push(mk_emb(&mut rng, 14, d));
        descs.push(mk_emb(&mut rng, 53, d));
        descs.push(mk_emb(&mut rng, 5, d));
        descs.push(mk_emb(&mut rng, 14, d));
        descs.push(mk_emb(&mut rng, 5, d));
        descs.push(mk_aff(&mut rng, d, 10, true, false));
        if cfg.n_reg_tokens > 0 {
            descs.push(mk_emb(&mut rng, cfg.n_reg_tokens, d));
        }
        descs.push(mk_emb(&mut rng, 1, d));
        descs.push(mk_emb(&mut rng, 5, d));
        descs.push(mk_emb(&mut rng, 14, d));
        descs.push(mk_emb(&mut rng, 5, d));
        descs.push(mk_emb(&mut rng, cfg.max_history_len, d));
        descs.push(mk_aff(&mut rng, d, 4, true, false));
        descs.push(mk_aff(&mut rng, d, NUM_TEACHER_GLOBAL_FEATURES, true, false));
        descs.push(mk_rms(&mut rng, d));
        descs.push(mk_aff(&mut rng, d, d, true, false));

        for _ in 0..cfg.n_hist_layers {
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * f, d, false, false));
            descs.push(mk_aff(&mut rng, d, f, false, false));
        }
        descs.push(mk_rms(&mut rng, d));

        for _ in 0..cfg.n_card_layers {
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_aff(&mut rng, 2 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * f, d, false, false));
            descs.push(mk_aff(&mut rng, d, f, false, false));
        }
        descs.push(mk_rms(&mut rng, d));
        descs.push(mk_aff(&mut rng, d, 4 * d, true, false));
        descs.push(mk_rms(&mut rng, d));
        descs.push(mk_aff(&mut rng, d / 2, d, true, false));
        descs.push(mk_aff(&mut rng, 1, d / 2, true, false));
        if cfg.use_tactical_modulation {
            descs.push(mk_aff(&mut rng, NUM_PLAY_TACTICAL_FEATURES, d, true, false));
        }
        descs.push(mk_aff(&mut rng, NUM_VALUE_LOGITS, d, true, false));
        descs.push(mk_aff(
            &mut rng,
            cfg.utility_hidden,
            d + NUM_STUDENT_SCORE_CTX,
            true,
            false,
        ));
        descs.push(mk_rms(&mut rng, cfg.utility_hidden));
        descs.push(mk_aff(&mut rng, 4, cfg.utility_hidden, true, zero_util_out));
        if cfg.has_belief_head {
            descs.push(mk_aff(&mut rng, d / 2, d, true, false));
            descs.push(mk_aff(&mut rng, 3, d / 2, true, false));
        }

        write_ihbn_bytes(
            MODEL_KIND_PLAY_TRANSFORMER,
            rules.as_u32(),
            ARCH_ID_PLAY_V4_TRANSFORMER,
            &descs,
        )
        .expect("synthetic v4 transformer bytes")
    }

    fn sample_obs_at_ply(ply: usize) -> CanonicalObs {
        let mut hands = [CardSet::EMPTY; 4];
        for c in 0..52u8 {
            hands[(c % 4) as usize].insert(Card(c));
        }
        let mut st = HandState::new_with_objective(
            Deal { hands },
            PassDirection::Left,
            [25, 42, 68, 55],
            100,
            MatchObjective::WinnerTakeAll,
            false,
        );
        st.apply_passes([
            [Card(4), Card(8), Card(12)],
            [Card(1), Card(5), Card(9)],
            [Card(2), Card(6), Card(10)],
            [Card(3), Card(7), Card(11)],
        ]);
        for _ in 0..ply.min(50) {
            let c = st.legal_moves_for_current().first().unwrap();
            st.play_card(c);
        }
        let pov = st.current_player();
        let view = st.view_for(pov);
        CanonicalObs::from_player_view(&view, ModelRules::CardGamesIo100, true, true)
    }

    #[test]
    fn compose_utility_residual_zero_is_exact_identity() {
        let base_wta = [0.62, 0.18, 0.12, 0.08];
        let got_wta = compose_utility_residual([0.0; 4], base_wta, UtilityComposeMode::Simplex);
        for i in 0..4 {
            assert!((got_wta[i] - base_wta[i]).abs() < 1e-6);
        }
        // Negative residual breaks the 0.6227 ceiling cleanly!
        let sharp = compose_utility_residual([-4.0, 1.0, 1.0, 1.0], base_wta, UtilityComposeMode::Simplex);
        assert!(sharp[0] < 0.05 && (sharp.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let base_pw = [0.75, 0.60, 0.40, 0.25];
        let got_pw = compose_utility_residual([0.0; 4], base_pw, UtilityComposeMode::Logit);
        for i in 0..4 {
            assert!((got_pw[i] - base_pw[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn linear_i8_batched_bit_exact_with_scalar_reference() {
        let cfg = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 128,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 32,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let bytes = build_synthetic_v4_transformer(&cfg, ModelRules::CardGamesIo100, false, 777);
        let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
        let mut scratch = net.make_scratch();

        // Test non-multiple-of-4 and 4x4-aligned token counts (1, 2, 3, 5, 13, 53, 56) against scalar dot_i8_scalar
        let desc_id = match net.layout {
            TransformerLayoutKind::V4A(ref l) => l.hist_blocks[0].qkv_proj, // [192, 64]
            TransformerLayoutKind::V4C(_) => unreachable!(),
        };
        let d = *net.model.descriptor(desc_id).unwrap();
        for n_tok in [1usize, 2, 3, 5, 13, 53, 56] {
            let x: Vec<f32> = (0..n_tok * d.cols)
                .map(|i| ((i * 37 % 200) as f32 - 100.0) * 0.03)
                .collect();
            let mut out_simd = vec![0.0f32; n_tok * d.rows];
            net.linear_i8_batched::<false>(
                desc_id,
                &x,
                n_tok,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut out_simd,
            );
            // Scalar reference using exact same quantized inputs
            for t in 0..n_tok {
                let qx = &scratch.q_act[t * d.cols..(t + 1) * d.cols];
                let sx = scratch.s_act[t];
                for r in 0..d.rows {
                    let dot = dot_i8_scalar(net.model.q_row(&d, r), qx);
                    let expected = net.model.bias(&d, r) + (dot as f32) * (net.model.scale(&d, r) * sx);
                    assert_eq!(
                        out_simd[t * d.rows + r].to_bits(),
                        expected.to_bits(),
                        "bit-exact mismatch at n_tok={n_tok} t={t} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn v4_transformer_forward_zero_alloc_reuse_and_parity() {
        for n_reg_tokens in [0usize, 3] {
            let cfg = V4TransformerConfig {
                d_model: 64,
                n_heads: 4,
                head_dim: 16,
                d_ff: 192,
                n_hist_layers: 2,
                n_card_layers: 2,
                max_history_len: 52,
                qk_norm: true,
                utility_hidden: 64,
                utility_mode: UtilityComposeMode::Simplex,
                use_tactical_modulation: true,
                has_belief_head: true,
                n_reg_tokens,
            };
            let bytes =
                build_synthetic_v4_transformer_with_flags(&cfg, ModelRules::CardGamesIo100, true, 1, 42);
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
            assert_eq!(net.util_res_flags(), 1);
            assert_eq!(net.cfg.card_seq_len(), 53 + n_reg_tokens);
            let cache =
                UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
            let mut scratch = net.make_scratch();
            let cap_before = scratch.bytes_allocated();

            for ply in [0usize, 5, 26, 47] {
                let obs = sample_obs_at_ply(ply);
                let out1 = net.forward_with_scratch(&obs, Some(&cache), 0, &mut scratch);
                let out2 = net.forward(&obs, Some(&cache), 0);

                // Exact determinism & scratch reuse (no capacity growth!)
                assert_eq!(scratch.bytes_allocated(), cap_before);
                assert_eq!(out1.policy_logits, out2.policy_logits);
                assert_eq!(out1.value_logits, out2.value_logits);
                assert_eq!(out1.value_rel, out2.value_rel);
                assert_eq!(out1.belief_logits, out2.belief_logits);
                // Zero-init utility_res_out -> residual == 0 and value_rel == compose_utility_residual([0;4], base_u_rel, Simplex)!
                let expected_u =
                    compose_utility_residual([0.0; 4], out1.base_u_rel, cfg.utility_mode);
                let sum_v: f32 = out1.value_rel.iter().sum();
                assert!((sum_v - 1.0).abs() < 1e-5, "reg={n_reg_tokens} ply={ply} simplex sum={sum_v}");
                for s in 0..4 {
                    assert!(
                        out1.utility_residual[s].abs() < 1e-7,
                        "reg={n_reg_tokens} ply={ply} seat={s}: non-zero residual {}",
                        out1.utility_residual[s]
                    );
                    assert!(
                        (out1.value_rel[s] - expected_u[s]).abs() < 1e-6,
                        "reg={n_reg_tokens} ply={ply} seat={s}: val={} vs expected={}",
                        out1.value_rel[s],
                        expected_u[s]
                    );
                }
                // Policy probabilities finite and sum to 1 over legal cards
                let sum_p: f32 = out1.policy_probs.iter().sum();
                assert!((sum_p - 1.0).abs() < 1e-5, "reg={n_reg_tokens} ply={ply} sum_p={sum_p}");
                assert!(out1.best_card.is_some());
                assert!(out1.belief_logits.unwrap().iter().all(|x| x.is_finite()));
            }
        }

        // Also verify Logit mode (PlayOK75 Pairwise) exact identity with zero-init utility_res_out
        let cfg_logit = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 192,
            n_hist_layers: 2,
            n_card_layers: 2,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Logit,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let bytes_logit = build_synthetic_v4_transformer_with_flags(
            &cfg_logit,
            ModelRules::PlayOk75Pairwise,
            true,
            1,
            43,
        );
        let net_logit = V4TransformerNet::from_ihbn_bytes(&bytes_logit).unwrap();
        let cache_pw =
            UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Pairwise);
        let obs0 = sample_obs_at_ply(0);
        let out_pw = net_logit.forward(&obs0, Some(&cache_pw), 0);
        for s in 0..4 {
            assert!(out_pw.utility_residual[s].abs() < 1e-7);
            assert!(
                (out_pw.value_rel[s] - out_pw.base_u_rel[s]).abs() < 1e-5,
                "logit mode seat={s}: val={} vs base={}",
                out_pw.value_rel[s],
                out_pw.base_u_rel[s]
            );
        }
    }

    #[test]
    fn v4_transformer_mismatched_objective_bypasses_residual_no_halving() {
        // PlayOk75Wta (Simplex) V4TransformerNet with ACTIVE non-zero utility_res_3
        // evaluated under a PlayOk75Pairwise cache (sum(base_u_rel) == 2.0) MUST bypass
        // utility_residual and return exact base_u_rel without halving!
        let cfg = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 192,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let bytes = build_synthetic_v4_transformer(&cfg, ModelRules::PlayOk75Wta, false, 777);
        let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
        let obs = sample_obs_at_ply(12);

        let cache_pw =
            UtilityExpectationCache::new([18, 34, 49, 27], 75, ModelRules::PlayOk75Pairwise);
        let out_pw = net.forward(&obs, Some(&cache_pw), 0);
        let sum_base: f32 = out_pw.base_u_rel.iter().sum();
        let sum_val: f32 = out_pw.value_rel.iter().sum();
        assert!((sum_base - 2.0).abs() < 1e-2, "expected pairwise base sum~2.0, got {sum_base}");
        assert!((sum_val - 2.0).abs() < 1e-2, "mismatched objective halved pairwise sum: {sum_val}");
        assert_eq!(out_pw.utility_residual, [0.0; 4]);
        assert_eq!(out_pw.value_rel, out_pw.base_u_rel);

        // Verify belief_card_logits() reshapes raw belief_logits without softmax/log distortion
        let flat = out_pw.belief_logits.expect("belief logits present");
        let grid = out_pw.belief_card_logits().expect("belief card logits present");
        for c in 0..52 {
            assert_eq!(grid[c], [flat[c * 3], flat[c * 3 + 1], flat[c * 3 + 2]]);
        }

        // Under matching PlayOk75Wta cache, active residual IS applied and sums to 1.0
        let cache_wta =
            UtilityExpectationCache::new([18, 34, 49, 27], 75, ModelRules::PlayOk75Wta);
        let out_wta = net.forward(&obs, Some(&cache_wta), 0);
        let sum_wta: f32 = out_wta.value_rel.iter().sum();
        assert!((sum_wta - 1.0).abs() < 1e-5, "matching wta simplex sum={sum_wta}");
        assert!(out_wta.utility_residual.iter().any(|&v| v.abs() > 1e-4));
    }

    #[test]
    #[ignore = "release latency microbenchmark"]
    fn v4_transformer_latency_benchmark() {
        use std::{hint::black_box, time::Instant};

        let cache = UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
        let obs_early = sample_obs_at_ply(4);
        let obs_mid = sample_obs_at_ply(26);
        let obs_late = sample_obs_at_ply(48);

        let configs = [
            ("Nano (D=64 H=4 F=192 Lh=2 Lc=3)", 64, 4, 192, 2, 3, 200),
            ("Root-Small (D=128 H=4 F=256 Lh=1 Lc=2)", 128, 4, 256, 1, 2, 120),
            ("Root-Med (D=128 H=4 F=384 Lh=2 Lc=3)", 128, 4, 384, 2, 3, 60),
            ("Teacher-Full (D=256 H=8 F=768 Lh=2 Lc=4)", 256, 8, 768, 2, 4, 20),
        ];

        for (name, d_model, n_heads, d_ff, n_hist, n_card, iters) in configs {
            let cfg = V4TransformerConfig {
                d_model,
                n_heads,
                head_dim: d_model / n_heads,
                d_ff,
                n_hist_layers: n_hist,
                n_card_layers: n_card,
                max_history_len: 52,
                qk_norm: true,
                utility_hidden: 64,
                utility_mode: UtilityComposeMode::Simplex,
                use_tactical_modulation: true,
                has_belief_head: true,
                n_reg_tokens: 3, // default pad_seq_multiple=8 -> S_c = 56 (4x4 NEON aligned!)
            };
            let bytes = build_synthetic_v4_transformer(&cfg, ModelRules::CardGamesIo100, false, 99);
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
            let mut scratch = net.make_scratch();

            for (ply_name, obs) in [("ply4", &obs_early), ("ply26", &obs_mid), ("ply48", &obs_late)] {
                for _ in 0..5 {
                    black_box(net.forward_with_scratch(black_box(obs), Some(&cache), 0, &mut scratch));
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    black_box(net.forward_with_scratch(black_box(obs), Some(&cache), 0, &mut scratch));
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                println!(
                    "V4Transformer {name} [{ply_name}] ({:.1} KB weights, {:.1} KB scratch): {us:.1} us/eval ({:.3} ms)",
                    bytes.len() as f64 / 1024.0,
                    scratch.bytes_allocated() as f64 / 1024.0,
                    us / 1000.0
                );
            }
        }
    }

    #[test]
    #[ignore = "per-stage release profiler for V4TransformerNet"]
    fn v4_transformer_stage_profile() {
        use std::{hint::black_box, time::Instant};

        let obs = sample_obs_at_ply(26);
        let cfg = V4TransformerConfig {
            d_model: 256,
            n_heads: 8,
            head_dim: 32,
            d_ff: 768,
            n_hist_layers: 2,
            n_card_layers: 4,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let bytes = build_synthetic_v4_transformer(&cfg, ModelRules::CardGamesIo100, false, 99);
        let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
        let cache = UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
        let mut scratch = net.make_scratch();

        // Warmup
        for _ in 0..5 {
            black_box(net.forward_with_scratch(black_box(&obs), Some(&cache), 0, &mut scratch));
        }

        let iters = 40usize;
        let t_total_0 = Instant::now();
        for _ in 0..iters {
            black_box(net.forward_with_scratch(black_box(&obs), Some(&cache), 0, &mut scratch));
        }
        let total_us = t_total_0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let d = net.cfg.d_model;
        let f = net.cfg.d_ff;
        let s_c = net.cfg.card_seq_len();
        let s_h = 27usize; // 1 + 26 played cards at ply 26

        // Measure each primitive across exact per-forward call counts at ply=26
        let mut us_emb_hist = 0.0;
        let mut us_emb_cards = 0.0;
        let mut us_rmsnorm = 0.0;
        let mut us_quant_attn = 0.0;
        let mut us_gemm_attn = 0.0;
        let mut us_quant_ffn = 0.0;
        let mut us_gemm_ffn = 0.0;
        let mut us_sdpa_self = 0.0;
        let mut us_sdpa_cross = 0.0;
        let mut us_swiglu = 0.0;
        let mut us_sdpa_exp_only = 0.0;

        let v4a_layout = match net.layout {
            TransformerLayoutKind::V4A(ref l) => l,
            TransformerLayoutKind::V4C(_) => unreachable!(),
        };

        for _ in 0..iters {
            let t0 = Instant::now();
            net.encode_cards(&obs, v4a_layout, &mut scratch);
            us_emb_cards += t0.elapsed().as_secs_f64() * 1e6;

            // History blocks (2 layers, s_h=27)
            let t0 = Instant::now();
            let actual_sh = net.encode_history(&obs, v4a_layout, &mut scratch);
            us_emb_hist += t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(actual_sh, s_h);

            // Card blocks (4 layers, s_c=56, s_h=27)
            for blk in &v4a_layout.card_blocks {
                let t0 = Instant::now();
                net.rmsnorm_seq(blk.norm_self, &scratch.card_seq, s_c, &mut scratch.norm_buf);
                us_rmsnorm += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                V4TransformerNet::quantize_tokens_dynamic(&scratch.norm_buf, s_c, d, &mut scratch.q_act, &mut scratch.s_act);
                us_quant_attn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<false>(blk.self_qkv, &scratch.norm_buf, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.qkv_buf);
                us_gemm_attn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.self_attention_sdpa(
                    &mut scratch.qkv_buf,
                    s_c,
                    blk.self_q_norm,
                    blk.self_k_norm,
                    &mut scratch.sdpa_k,
                    &mut scratch.sdpa_v,
                    &mut scratch.attn_scores,
                    &mut scratch.attn_out,
                );
                us_sdpa_self += t0.elapsed().as_secs_f64() * 1e6;

                // Measure just softmax_inplace_fast across n_heads * s_c rows
                let t0 = Instant::now();
                for _ in 0..(net.cfg.n_heads * s_c) {
                    V4TransformerNet::softmax_inplace_fast(&mut scratch.attn_scores[..s_c], 1.0);
                }
                black_box(scratch.attn_scores[0]);
                us_sdpa_exp_only += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<true>(blk.self_out, &scratch.attn_out, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.card_seq);
                us_gemm_attn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.rmsnorm_seq(blk.norm_cross_q, &scratch.card_seq, s_c, &mut scratch.norm_buf);
                net.rmsnorm_seq(blk.norm_cross_kv, &scratch.hist_seq, s_h, &mut scratch.kv_norm_buf);
                us_rmsnorm += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<false>(blk.cross_q, &scratch.norm_buf, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.qkv_buf[..s_c * d]);
                net.linear_i8_batched::<false>(blk.cross_kv, &scratch.kv_norm_buf, s_h, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.kv_buf[..s_h * 2 * d]);
                us_gemm_attn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.cross_attention_sdpa(
                    &mut scratch.qkv_buf[..s_c * d],
                    &mut scratch.kv_buf[..s_h * 2 * d],
                    s_c,
                    s_h,
                    blk.cross_q_norm,
                    blk.cross_k_norm,
                    &mut scratch.sdpa_k,
                    &mut scratch.sdpa_v,
                    &mut scratch.attn_scores,
                    &mut scratch.attn_out,
                );
                us_sdpa_cross += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<true>(blk.cross_out, &scratch.attn_out, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.card_seq);
                us_gemm_attn += t0.elapsed().as_secs_f64() * 1e6;

                // FFN
                let t0 = Instant::now();
                net.rmsnorm_seq(blk.norm_ffn, &scratch.card_seq, s_c, &mut scratch.norm_buf);
                us_rmsnorm += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<false>(blk.w_gate_up, &scratch.norm_buf, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.ffn_gate_up);
                us_gemm_ffn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                for t in 0..s_c {
                    let gu = &scratch.ffn_gate_up[t * 2 * f..(t + 1) * 2 * f];
                    let dst = &mut scratch.ffn_act[t * f..(t + 1) * f];
                    V4TransformerNet::swiglu_fast(&gu[..f], &gu[f..2 * f], dst);
                }
                us_swiglu += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                V4TransformerNet::quantize_tokens_dynamic(&scratch.ffn_act, s_c, f, &mut scratch.q_act, &mut scratch.s_act);
                us_quant_ffn += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.linear_i8_batched::<true>(blk.w_down, &scratch.ffn_act, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.card_seq);
                us_gemm_ffn += t0.elapsed().as_secs_f64() * 1e6;
            }
        }

        let inv = 1.0 / iters as f64;
        println!("\n=== V4Transformer Teacher-Full (D=256 H=8 F=768 Lh=2 Lc=4, ply26) Stage Profile ===");
        println!("  Total forward_with_scratch    : {:7.1} us (100.0%)", total_us);
        println!("  encode_history (all 2 layers) : {:7.1} us ({:5.1}%)", us_emb_hist * inv, 100.0 * us_emb_hist * inv / total_us);
        println!("  encode_cards (emb+proj)       : {:7.1} us ({:5.1}%)", us_emb_cards * inv, 100.0 * us_emb_cards * inv / total_us);
        println!("  card 4L: gemm_ffn (incl quant): {:7.1} us ({:5.1}%)", us_gemm_ffn * inv, 100.0 * us_gemm_ffn * inv / total_us);
        println!("  card 4L: gemm_attn(incl quant): {:7.1} us ({:5.1}%)", us_gemm_attn * inv, 100.0 * us_gemm_attn * inv / total_us);
        println!("  card 4L: swiglu silu(gate)*up : {:7.1} us ({:5.1}%)", us_swiglu * inv, 100.0 * us_swiglu * inv / total_us);
        println!("  card 4L: sdpa_self (56x56x8H) : {:7.1} us ({:5.1}%)", us_sdpa_self * inv, 100.0 * us_sdpa_self * inv / total_us);
        println!("    (est. self-attn softmax)    : {:7.1} us ({:5.1}%)", us_sdpa_exp_only * inv, 100.0 * us_sdpa_exp_only * inv / total_us);
        println!("  card 4L: sdpa_cross(56x27x8H) : {:7.1} us ({:5.1}%)", us_sdpa_cross * inv, 100.0 * us_sdpa_cross * inv / total_us);
        println!("  card 4L: rmsnorm_seq (4x4)    : {:7.1} us ({:5.1}%)", us_rmsnorm * inv, 100.0 * us_rmsnorm * inv / total_us);
        println!("  ref quantize 56x256 (x4)      : {:7.1} us | quantize 56x768 (x4): {:7.1} us", us_quant_attn * inv, us_quant_ffn * inv);
    }


    #[test]
    fn eval_root_tl_zero_alloc_thread_local_and_output_helpers() {
        let obs_a = sample_obs_at_ply(12);
        let obs_b = sample_obs_at_ply(34);
        let cache = UtilityExpectationCache::new([10, 22, 35, 48], 75, ModelRules::PlayOk75Wta);

        let cfg_small = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 128,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 32,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 0,
        };
        let cfg_med = V4TransformerConfig {
            d_model: 128,
            n_heads: 4,
            head_dim: 32,
            d_ff: 256,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: false,
            n_reg_tokens: 3,
        };

        let net_small = V4TransformerNet::from_ihbn_bytes(&build_synthetic_v4_transformer(
            &cfg_small,
            ModelRules::PlayOk75Wta,
            false,
            4101,
        ))
        .unwrap();
        let net_med = V4TransformerNet::from_ihbn_bytes(&build_synthetic_v4_transformer(
            &cfg_med,
            ModelRules::PlayOk75Wta,
            false,
            4102,
        ))
        .unwrap();

        let ref_a = net_small.forward(&obs_a, Some(&cache), 0);
        let tl_a1 = net_small.eval_root_tl(&obs_a, Some(&cache), 0);
        let tl_a2 = net_small.eval_root_tl(&obs_a, Some(&cache), 0);
        assert_eq!(ref_a.policy_logits, tl_a1.policy_logits);
        assert_eq!(ref_a.policy_logits, tl_a2.policy_logits);
        assert_eq!(ref_a.value_rel, tl_a1.value_rel);
        assert_eq!(ref_a.belief_logits, tl_a1.belief_logits);

        // Switch configs on the same thread (triggers clean re-allocation) and switch back!
        let ref_med = net_med.forward(&obs_b, Some(&cache), 0);
        let tl_med = net_med.eval_root_tl(&obs_b, Some(&cache), 0);
        assert_eq!(ref_med.policy_logits, tl_med.policy_logits);
        assert_eq!(ref_med.value_rel, tl_med.value_rel);

        let tl_back = net_small.eval_root_tl(&obs_a, Some(&cache), 0);
        assert_eq!(ref_a.policy_logits, tl_back.policy_logits);

        // Lock-free value-only forward pass must be bit-exact with full forward value_rel.
        assert_eq!(net_small.eval_value_tl(&obs_a, Some(&cache), 0), ref_a.value_rel);
        assert_eq!(net_med.eval_value_tl(&obs_b, Some(&cache), 0), ref_med.value_rel);
        assert_eq!(
            net_small.eval_value_tl(&obs_a, None, 0),
            net_small.forward(&obs_a, None, 0).value_rel
        );

        // Belief card probabilities: 3-way softmax per card (sums to 1.0), uniform if no head
        let bel_probs = tl_a1.belief_card_probs();
        let bel_logits = tl_a1.belief_logits.unwrap();
        for c in 0..52 {
            let s: f32 = bel_probs[c].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "card {c} belief sum={s}");
            let m = bel_logits[c * 3]
                .max(bel_logits[c * 3 + 1])
                .max(bel_logits[c * 3 + 2]);
            let e = [
                (bel_logits[c * 3] - m).exp(),
                (bel_logits[c * 3 + 1] - m).exp(),
                (bel_logits[c * 3 + 2] - m).exp(),
            ];
            let es = e[0] + e[1] + e[2];
            for k in 0..3 {
                assert!((bel_probs[c][k] - e[k] / es).abs() < 1e-6);
            }
        }
        let no_bel_probs = tl_med.belief_card_probs();
        for c in 0..52 {
            for k in 0..3 {
                assert!((no_bel_probs[c][k] - 1.0 / 3.0).abs() < 1e-6);
            }
        }

        // legal_policy_probs helper masks illegal cards to 0.0 and matches obs legal mask
        let mask = obs_a.legal_mask();
        let lp = tl_a1.legal_policy_probs(mask);
        assert_eq!(lp, tl_a1.policy_probs);
        let custom_mask = (1u64 << 0) | (1u64 << 13) | (1u64 << 36);
        let clp = tl_a1.legal_policy_probs(custom_mask);
        let mut csum = 0.0f32;
        for c in 0..52 {
            if (custom_mask & (1u64 << c)) != 0 {
                assert!(clp[c] > 0.0);
                csum += clp[c];
            } else {
                assert_eq!(clp[c], 0.0);
            }
        }
        assert!((csum - 1.0).abs() < 1e-6);

        // Concurrent multi-thread safety (zero lock contention across threads)
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                handles.push(s.spawn(|| {
                    let o = net_small.eval_root_tl(&obs_a, Some(&cache), 0);
                    assert_eq!(o.policy_logits, ref_a.policy_logits);
                    assert_eq!(o.value_rel, ref_a.value_rel);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn f32_simd_sdpa_rmsnorm_and_quant_match_scalar() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 6.0
        };

        for &n in &[1usize, 3, 4, 7, 8, 15, 16, 19, 31, 32, 64, 128, 256] {
            let a: Vec<f32> = (0..n).map(|_| next_f32()).collect();
            let b: Vec<f32> = (0..n).map(|_| next_f32()).collect();
            let w: Vec<f32> = (0..n).map(|_| next_f32().abs() + 0.1).collect();

            // 1. dot_f32_fast vs scalar
            let scalar_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let simd_dot = V4TransformerNet::dot_f32_fast(&a, &b);
            assert!(
                (simd_dot - scalar_dot).abs() <= 1e-4 * (1.0 + scalar_dot.abs()),
                "n={n} dot mismatch: simd={simd_dot} scalar={scalar_dot}"
            );

            // 2. axpy_f32_fast vs scalar
            let scale = -0.375f32;
            let mut out_simd = a.clone();
            let mut out_scalar = a.clone();
            V4TransformerNet::axpy_f32_fast(&mut out_simd, scale, &b);
            for i in 0..n {
                out_scalar[i] += scale * b[i];
                assert!(
                    (out_simd[i] - out_scalar[i]).abs() <= 1e-5,
                    "n={n} axpy[{i}] mismatch: simd={} scalar={}",
                    out_simd[i],
                    out_scalar[i]
                );
            }

            // 3. rmsnorm_scale_mul_fast & rmsnorm_scale_mul_inplace_fast vs scalar
            let inv_rms = 0.42f32;
            let mut dst_simd = vec![0.0f32; n];
            V4TransformerNet::rmsnorm_scale_mul_fast(&a, &w, inv_rms, &mut dst_simd);
            let mut inp_simd = a.clone();
            V4TransformerNet::rmsnorm_scale_mul_inplace_fast(&mut inp_simd, &w, inv_rms);
            for i in 0..n {
                let ref_v = a[i] * inv_rms * w[i];
                assert!((dst_simd[i] - ref_v).abs() <= 1e-6);
                assert!((inp_simd[i] - ref_v).abs() <= 1e-6);
            }

            // 4. max_abs_f32_fast & quantize_row_i8_fast bit-exact vs scalar
            let scalar_max = a.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            assert_eq!(V4TransformerNet::max_abs_f32_fast(&a), scalar_max);
            if scalar_max > 0.0 {
                let inv_s = 127.0 / scalar_max;
                let mut q_simd = vec![0i8; n];
                V4TransformerNet::quantize_row_i8_fast(&a, inv_s, &mut q_simd);
                for i in 0..n {
                    let q_ref = round_ties_even(a[i] * inv_s).clamp(-127.0, 127.0) as i8;
                    assert_eq!(
                        q_simd[i], q_ref,
                        "n={n} quant[{i}] mismatch: simd={} ref={}",
                        q_simd[i], q_ref
                    );
                }
            }
        }
    }

    #[test]
    fn simd_fast_exp_swiglu_and_packed_sdpa_match_scalar() {
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 14.0
        };

        // 1. softmax_inplace_fast across sizes including odd/tail & extreme negative scores
        for &n in &[1usize, 3, 4, 7, 8, 13, 27, 53, 56, 64] {
            let mut s_simd: Vec<f32> = (0..n).map(|_| next_f32()).collect();
            if n >= 3 {
                s_simd[0] = -120.0; // extreme underflow clamp check
                s_simd[n - 1] = 15.0; // clear peak
            }
            let max_s = s_simd.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s_ref = s_simd.clone();
            let mut sum_ref = 0.0f32;
            for v in &mut s_ref {
                *v = (*v - max_s).exp();
                sum_ref += *v;
            }
            for v in &mut s_ref {
                *v /= sum_ref;
            }

            V4TransformerNet::softmax_inplace_fast(&mut s_simd, max_s);
            let sum_simd: f32 = s_simd.iter().sum();
            assert!((sum_simd - 1.0).abs() < 1e-5, "n={n} softmax sum={sum_simd}");
            for i in 0..n {
                assert!(
                    (s_simd[i] - s_ref[i]).abs() < 1e-6,
                    "n={n} softmax[{i}]: simd={} ref={}",
                    s_simd[i],
                    s_ref[i]
                );
            }
        }

        // 2. swiglu_fast & silu_inplace_fast across sizes & extreme +/-120 values
        for &n in &[1usize, 3, 4, 7, 8, 15, 16, 31, 64, 192, 768] {
            let mut g: Vec<f32> = (0..n).map(|_| next_f32()).collect();
            let u: Vec<f32> = (0..n).map(|_| next_f32()).collect();
            if n >= 4 {
                g[0] = -120.0;
                g[1] = 120.0;
                g[2] = 0.0;
            }
            let mut dst = vec![0.0f32; n];
            V4TransformerNet::swiglu_fast(&g, &u, &mut dst);
            let mut silu_buf = g.clone();
            V4TransformerNet::silu_inplace_fast(&mut silu_buf);
            for i in 0..n {
                let ref_silu = silu(g[i]);
                let ref_sw = ref_silu * u[i];
                assert!(
                    (silu_buf[i] - ref_silu).abs() <= 1e-5 * (1.0 + ref_silu.abs()),
                    "n={n} silu[{i}] x={}: simd={} ref={}",
                    g[i],
                    silu_buf[i],
                    ref_silu
                );
                assert!(
                    (dst[i] - ref_sw).abs() <= 1e-5 * (1.0 + ref_sw.abs()),
                    "n={n} swiglu[{i}]: simd={} ref={}",
                    dst[i],
                    ref_sw
                );
            }
        }

        // 3. sdpa_scores_row + sdpa_pv_row across specialized (16, 32) and general head dims (8, 24, 48, 64)
        for &dh in &[8usize, 16, 24, 32, 48, 64] {
            for &s_k in &[1usize, 3, 4, 5, 27, 53, 56] {
                let q: Vec<f32> = (0..dh).map(|_| next_f32() * 0.2).collect();
                let k_pack: Vec<f32> = (0..s_k * dh).map(|_| next_f32() * 0.2).collect();
                let v_pack: Vec<f32> = (0..s_k * dh).map(|_| next_f32() * 0.2).collect();
                let scale = (dh as f32).sqrt().recip();

                let mut scores_simd = vec![0.0f32; s_k];
                let max_simd =
                    V4TransformerNet::sdpa_scores_row(&q, &k_pack, s_k, dh, scale, &mut scores_simd);
                let mut scores_ref = vec![0.0f32; s_k];
                let mut max_ref = f32::NEG_INFINITY;
                for j in 0..s_k {
                    let dot: f32 = (0..dh).map(|c| q[c] * k_pack[j * dh + c]).sum();
                    scores_ref[j] = dot * scale;
                    max_ref = max_ref.max(scores_ref[j]);
                }
                assert!(
                    (max_simd - max_ref).abs() < 1e-5,
                    "dh={dh} s_k={s_k} max_s mismatch: {max_simd} vs {max_ref}"
                );
                for j in 0..s_k {
                    assert!(
                        (scores_simd[j] - scores_ref[j]).abs() < 1e-5,
                        "dh={dh} s_k={s_k} score[{j}]: {} vs {}",
                        scores_simd[j],
                        scores_ref[j]
                    );
                }

                V4TransformerNet::softmax_inplace_fast(&mut scores_simd, max_simd);
                let mut out_simd = vec![0.0f32; dh];
                V4TransformerNet::sdpa_pv_row(&scores_simd, &v_pack, s_k, dh, &mut out_simd);
                let mut out_ref = vec![0.0f32; dh];
                for j in 0..s_k {
                    for c in 0..dh {
                        out_ref[c] += scores_simd[j] * v_pack[j * dh + c];
                    }
                }
                for c in 0..dh {
                    assert!(
                        (out_simd[c] - out_ref[c]).abs() < 1e-5,
                        "dh={dh} s_k={s_k} pv[{c}]: {} vs {}",
                        out_simd[c],
                        out_ref[c]
                    );
                }
            }
        }
    }

    /// Build a valid synthetic native `V4C` (`SuitEquivariantAxialHybrid`, Layout C, `0x0001_0007`) `.ihbn` binary (legacy `util_res_flags=0, grid_feat_dim=19`).
    pub(crate) fn build_synthetic_v4c_axial(
        cfg: &V4TransformerConfig,
        v4c: &V4cAxialConfig,
        rules: ModelRules,
        zero_util_out: bool,
        seed: u64,
    ) -> Vec<u8> {
        build_synthetic_v4c_axial_with_flags(cfg, v4c, rules, zero_util_out, 0, 19, seed)
    }

    fn build_synthetic_v4c_axial_with_flags(
        cfg: &V4TransformerConfig,
        v4c: &V4cAxialConfig,
        rules: ModelRules,
        zero_util_out: bool,
        util_res_flags: u32,
        grid_feat_dim: usize,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let dh = cfg.head_dim;
        let h = cfg.n_heads;
        let n_sr = v4c.n_suit_roles();

        let mk_emb = |rng: &mut SmallRng, rows: usize, cols: usize| -> IhbnWriteDesc {
            let q: Vec<i8> = (0..rows * cols)
                .map(|_| ((rng.next_u32() % 121) as i32 - 60) as i8)
                .collect();
            IhbnWriteDesc::EmbedBag {
                rows,
                cols,
                q,
                scales: vec![0.004; cols],
                biases: vec![0.0; cols],
            }
        };
        let mk_aff = |rng: &mut SmallRng,
                      rows: usize,
                      cols: usize,
                      with_bias: bool,
                      zero_all: bool|
         -> IhbnWriteDesc {
            let q: Vec<i8> = if zero_all {
                vec![0i8; rows * cols]
            } else {
                (0..rows * cols)
                    .map(|_| ((rng.next_u32() % 121) as i32 - 60) as i8)
                    .collect()
            };
            let biases: Vec<f32> = if with_bias && !zero_all {
                (0..rows)
                    .map(|_| ((rng.next_u32() % 200) as f32 - 100.0) * 0.001)
                    .collect()
            } else {
                vec![0.0; rows]
            };
            IhbnWriteDesc::Affine {
                rows,
                cols,
                q,
                scales: vec![if zero_all { 1.0 } else { 0.003 }; rows],
                biases,
            }
        };
        let mk_rms = |rng: &mut SmallRng, dim: usize| -> IhbnWriteDesc {
            let weights: Vec<f32> = (0..dim)
                .map(|_| 0.8 + ((rng.next_u32() % 40) as f32) * 0.01)
                .collect();
            IhbnWriteDesc::RmsNorm {
                dim,
                eps: 1e-6,
                weights,
            }
        };
        let mk_f32 = |rng: &mut SmallRng, rows: usize, cols: usize| -> IhbnWriteDesc {
            let values: Vec<f32> = (0..rows * cols)
                .map(|_| ((rng.next_u32() % 200) as f32 - 100.0) * 0.005)
                .collect();
            IhbnWriteDesc::F32Tensor { rows, cols, values }
        };

        let meta_grid_dim: u32 = if grid_feat_dim == 19 { 0 } else { grid_feat_dim as u32 };
        let mut descs = Vec::new();
        descs.push(IhbnWriteDesc::MetaU32 {
            values: vec![
                1,
                d as u32,
                h as u32,
                f as u32,
                v4c.n_stem_blocks as u32,
                v4c.n_axial_layers as u32,
                cfg.n_hist_layers as u32,
                cfg.n_card_layers as u32,
                cfg.max_history_len as u32,
                u32::from(cfg.qk_norm),
                u32::from(v4c.strict_cd_equivariance),
                cfg.utility_hidden as u32,
                cfg.utility_mode as u32,
                u32::from(cfg.use_tactical_modulation),
                u32::from(cfg.has_belief_head),
                cfg.n_reg_tokens as u32,
                util_res_flags,
                meta_grid_dim,
                0,
                0,
            ],
        });

        // Inputs
        descs.push(mk_emb(&mut rng, n_sr, d)); // suit_role_emb
        descs.push(mk_emb(&mut rng, 14, d));   // rank_emb
        descs.push(mk_emb(&mut rng, 5, d));    // card_actor_emb
        descs.push(mk_emb(&mut rng, 14, d));   // card_trick_emb
        descs.push(mk_emb(&mut rng, 5, d));    // card_pos_emb
        descs.push(mk_aff(&mut rng, d, grid_feat_dim, true, false));       // grid_in_proj
        descs.push(mk_aff(&mut rng, d, V4C_NUM_GLOBAL_INV, true, false));  // global_inv_enc_0
        descs.push(mk_rms(&mut rng, d));                                   // global_inv_enc_1
        descs.push(mk_aff(&mut rng, d, d, true, false));                   // global_inv_enc_3
        if cfg.n_reg_tokens > 0 {
            descs.push(mk_emb(&mut rng, cfg.n_reg_tokens, d));             // card_reg_tokens
        }

        // Stage 1: Stem blocks
        for _ in 0..v4c.n_stem_blocks {
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * d, d, true, false));
            descs.push(mk_aff(&mut rng, d, 3 * d, false, false));
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, d, d, false, false));
        }

        // Stage 2: Axial blocks
        for _ in 0..v4c.n_axial_layers {
            descs.push(mk_emb(&mut rng, 3, d));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * f, d, false, false));
            descs.push(mk_aff(&mut rng, d, f, false, false));
        }

        // Stage 3: History encoder
        descs.push(mk_emb(&mut rng, 1, d));                     // hist_cls_token
        descs.push(mk_emb(&mut rng, n_sr, d));                  // hist_lead_role_emb
        descs.push(mk_emb(&mut rng, 7, d));                     // hist_role_emb
        descs.push(mk_emb(&mut rng, 5, d));                     // hist_actor_emb
        descs.push(mk_emb(&mut rng, 14, d));                    // hist_trick_emb
        descs.push(mk_emb(&mut rng, 5, d));                     // hist_pos_emb
        descs.push(mk_emb(&mut rng, cfg.max_history_len, d));   // hist_ord_emb
        descs.push(mk_aff(&mut rng, d, 4, true, false));        // hist_flag_proj
        descs.push(mk_f32(&mut rng, h, 3));                     // hist_rel_suit_bias
        descs.push(mk_f32(&mut rng, h, 2));                     // cross_rel_suit_bias
        for _ in 0..cfg.n_hist_layers {
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * f, d, false, false));
            descs.push(mk_aff(&mut rng, d, f, false, false));
        }
        descs.push(mk_rms(&mut rng, d)); // hist_norm_out

        // Stage 4: Card blocks
        for _ in 0..cfg.n_card_layers {
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 3 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_aff(&mut rng, 2 * d, d, false, false));
            if cfg.qk_norm {
                descs.push(mk_rms(&mut rng, dh));
                descs.push(mk_rms(&mut rng, dh));
            }
            descs.push(mk_aff(&mut rng, d, d, false, false));
            descs.push(mk_rms(&mut rng, d));
            descs.push(mk_aff(&mut rng, 2 * f, d, false, false));
            descs.push(mk_aff(&mut rng, d, f, false, false));
        }
        descs.push(mk_rms(&mut rng, d)); // card_norm_out

        // Readout heads
        descs.push(mk_aff(&mut rng, d, 4 * d, true, false));
        descs.push(mk_rms(&mut rng, d));
        descs.push(mk_aff(&mut rng, d / 2, d, true, false));
        descs.push(mk_aff(&mut rng, 1, d / 2, true, false));
        if cfg.use_tactical_modulation {
            descs.push(mk_aff(&mut rng, NUM_PLAY_TACTICAL_FEATURES, d, true, false));
        }
        descs.push(mk_aff(&mut rng, NUM_VALUE_LOGITS, d, true, false));
        descs.push(mk_aff(
            &mut rng,
            cfg.utility_hidden,
            d + NUM_STUDENT_SCORE_CTX,
            true,
            false,
        ));
        descs.push(mk_rms(&mut rng, cfg.utility_hidden));
        descs.push(mk_aff(&mut rng, 4, cfg.utility_hidden, true, zero_util_out));
        if cfg.has_belief_head {
            descs.push(mk_aff(&mut rng, d / 2, d, true, false));
            descs.push(mk_aff(&mut rng, 3, d / 2, true, false));
        }

        write_ihbn_bytes(
            MODEL_KIND_PLAY_TRANSFORMER,
            rules.as_u32(),
            ARCH_ID_PLAY_V4C_AXIAL,
            &descs,
        )
        .expect("synthetic v4c axial bytes")
    }

    fn swap_cd_card_idx(c: usize) -> usize {
        if c < 13 {
            c + 13
        } else if c < 26 {
            c - 13
        } else {
            c
        }
    }

    fn swap_cd_obs(obs: &CanonicalObs) -> CanonicalObs {
        let mut out = *obs;
        for r in 0..13usize {
            out.cards.swap(r, 13 + r);
        }
        for seat in 0..4usize {
            let base = 10 + seat * 4;
            out.globals.swap(base, base + 1);
        }
        out.globals.swap(38, 39);
        out
    }

    #[test]
    fn v4c_axial_forward_zero_alloc_equivariance_and_tl_switch() {
        let cache_wta =
            UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Wta);
        let cache_pw =
            UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Pairwise);

        for n_reg_tokens in [0usize, 3] {
            let cfg = V4TransformerConfig {
                d_model: 64,
                n_heads: 4,
                head_dim: 16,
                d_ff: 160,
                n_hist_layers: 1,
                n_card_layers: 2,
                max_history_len: 52,
                qk_norm: true,
                utility_hidden: 64,
                utility_mode: UtilityComposeMode::Simplex,
                use_tactical_modulation: true,
                has_belief_head: true,
                n_reg_tokens,
            };
            let v4c_cfg = V4cAxialConfig {
                n_stem_blocks: 2,
                n_axial_layers: 1,
                strict_cd_equivariance: true,
            };
            let bytes = build_synthetic_v4c_axial_with_flags(
                &cfg,
                &v4c_cfg,
                ModelRules::PlayOk75Wta,
                true,
                1,
                19,
                1337,
            );
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
            assert_eq!(net.util_res_flags(), 1);
            assert_eq!(net.grid_feat_dim(), 19);
            assert_eq!(net.arch, V4TransformerArch::V4C);
            assert_eq!(net.v4c_cfg, Some(v4c_cfg));
            assert_eq!(net.cfg.card_seq_len(), 53 + n_reg_tokens);

            let mut scratch = net.make_scratch();
            let cap_before = scratch.bytes_allocated();

            for ply in [0usize, 5, 26, 47] {
                let obs = sample_obs_at_ply(ply);
                let out1 = net.forward_with_scratch(&obs, Some(&cache_wta), 0, &mut scratch);
                let out2 = net.forward(&obs, Some(&cache_wta), 0);
                let out_tl = net.eval_root_tl(&obs, Some(&cache_wta), 0);

                // Zero-alloc scratch reuse + exact determinism across forward / forward_with_scratch / eval_root_tl
                assert_eq!(scratch.bytes_allocated(), cap_before);
                assert_eq!(out1.policy_logits, out2.policy_logits);
                assert_eq!(out1.policy_logits, out_tl.policy_logits);
                assert_eq!(out1.value_logits, out2.value_logits);
                assert_eq!(out1.value_rel, out2.value_rel);
                assert_eq!(out1.belief_logits, out2.belief_logits);

                // Zero-init utility residual => exact simplex identity
                let expected_u =
                    compose_utility_residual([0.0; 4], out1.base_u_rel, cfg.utility_mode);
                for s in 0..4 {
                    assert!(out1.utility_residual[s].abs() < 1e-7);
                    assert!((out1.value_rel[s] - expected_u[s]).abs() < 1e-6);
                }
                let sum_p: f32 = out1.policy_probs.iter().sum();
                assert!((sum_p - 1.0).abs() < 1e-5);
                assert!(out1.best_card.is_some());
                assert!(out1.belief_logits.unwrap().iter().all(|x| x.is_finite()));

                // C <-> D suit-swap equivariance!
                // Stages 1-3 are bit-exact via paired (C+D)+(S+H) summation; Stage 4 56-token SDPA
                // IEEE-754 non-associativity (~1e-6, differs slightly between x86 AVX2 and ARM64 NEON FMA)
                // can occasionally cross a +/-0.5 INT8 dynamic-quantization boundary -> O(1e-3) max_abs
                // with >0.9999 cosine similarity.
                let obs_sw = swap_cd_obs(&obs);
                let out_sw = net.forward_with_scratch(&obs_sw, Some(&cache_wta), 0, &mut scratch);
                assert_eq!(scratch.bytes_allocated(), cap_before);

                let bel_orig = out1.belief_logits.unwrap();
                let bel_sw = out_sw.belief_logits.unwrap();
                let mut pol_dot = 0.0f64;
                let mut pol_n1 = 0.0f64;
                let mut pol_n2 = 0.0f64;
                for c in 0..52usize {
                    let cs = swap_cd_card_idx(c);
                    let a = out1.policy_logits[c];
                    let b = out_sw.policy_logits[cs];
                    let dp = (b - a).abs();
                    assert!(
                        dp < 0.03,
                        "reg={n_reg_tokens} ply={ply} card={c}->{cs} policy equivariance diff={dp}"
                    );
                    pol_dot += (a as f64) * (b as f64);
                    pol_n1 += (a as f64) * (a as f64);
                    pol_n2 += (b as f64) * (b as f64);
                    for k in 0..3 {
                        let db = (bel_sw[cs * 3 + k] - bel_orig[c * 3 + k]).abs();
                        assert!(
                            db < 0.03,
                            "reg={n_reg_tokens} ply={ply} card={c}->{cs} bel[{k}] equivariance diff={db}"
                        );
                    }
                }
                if pol_n1 > 1e-12 && pol_n2 > 1e-12 {
                    let cos = pol_dot / (pol_n1.sqrt() * pol_n2.sqrt());
                    assert!(cos > 0.999, "reg={n_reg_tokens} ply={ply} policy eq cos={cos}");
                }
                for i in 0..NUM_VALUE_LOGITS {
                    let dv = (out_sw.value_logits[i] - out1.value_logits[i]).abs();
                    assert!(dv < 0.03, "reg={n_reg_tokens} ply={ply} val[{i}] inv diff={dv}");
                }
                for s in 0..4 {
                    let du = (out_sw.value_rel[s] - out1.value_rel[s]).abs();
                    assert!(du < 5e-3, "reg={n_reg_tokens} ply={ply} u[{s}] inv diff={du}");
                }
            }

            // Mismatched objective bypasses utility residual (no halving!)
            let obs12 = sample_obs_at_ply(12);
            let out_pw = net.forward(&obs12, Some(&cache_pw), 0);
            assert_eq!(out_pw.utility_residual, [0.0; 4]);
            assert_eq!(out_pw.value_rel, out_pw.base_u_rel);
        }

        // Thread-local `eval_root_tl` seamlessly switches V4A <-> V4C on the same thread!
        let cfg_v4a = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 192,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let cfg_v4c = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 192,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 64,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let v4c_meta = V4cAxialConfig {
            n_stem_blocks: 2,
            n_axial_layers: 1,
            strict_cd_equivariance: true,
        };
        let net_a = V4TransformerNet::from_ihbn_bytes(&build_synthetic_v4_transformer(
            &cfg_v4a,
            ModelRules::PlayOk75Wta,
            false,
            9001,
        ))
        .unwrap();
        let net_c = V4TransformerNet::from_ihbn_bytes(&build_synthetic_v4c_axial(
            &cfg_v4c,
            &v4c_meta,
            ModelRules::PlayOk75Wta,
            false,
            9002,
        ))
        .unwrap();
        let obs20 = sample_obs_at_ply(20);
        let ref_a = net_a.forward(&obs20, Some(&cache_wta), 0);
        let ref_c = net_c.forward(&obs20, Some(&cache_wta), 0);
        assert_eq!(net_a.eval_root_tl(&obs20, Some(&cache_wta), 0).policy_logits, ref_a.policy_logits);
        assert_eq!(net_c.eval_root_tl(&obs20, Some(&cache_wta), 0).policy_logits, ref_c.policy_logits);
        assert_eq!(net_a.eval_root_tl(&obs20, Some(&cache_wta), 0).policy_logits, ref_a.policy_logits);
        assert_eq!(net_c.eval_root_tl(&obs20, Some(&cache_wta), 0).policy_logits, ref_c.policy_logits);
    }

    #[test]
    #[ignore = "release latency microbenchmark for native V4C D=256/384/512"]
    fn v4c_axial_latency_benchmark() {
        use std::{hint::black_box, time::Instant};

        let cache = UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Wta);
        let obs_p0 = sample_obs_at_ply(0);
        let obs_p26 = sample_obs_at_ply(26);
        let obs_p48 = sample_obs_at_ply(48);

        let configs = [
            ("V4C-D256 (D=256 H=4 dh=64 F=640 S=3 A=1 Lh=1 Lc=3)", 256, 4, 640, 3, 1, 1, 3, 40),
            ("V4C-D384 (D=384 H=6 dh=64 F=960 S=3 A=1 Lh=1 Lc=3)", 384, 6, 960, 3, 1, 1, 3, 30),
            ("V4C-D512 (D=512 H=8 dh=64 F=1280 S=3 A=1 Lh=1 Lc=3)", 512, 8, 1280, 3, 1, 1, 3, 20),
        ];

        for (name, d_model, n_heads, d_ff, n_stem, n_axial, n_hist, n_card, iters) in configs {
            let cfg = V4TransformerConfig {
                d_model,
                n_heads,
                head_dim: d_model / n_heads,
                d_ff,
                n_hist_layers: n_hist,
                n_card_layers: n_card,
                max_history_len: 52,
                qk_norm: true,
                utility_hidden: 128,
                utility_mode: UtilityComposeMode::Simplex,
                use_tactical_modulation: true,
                has_belief_head: true,
                n_reg_tokens: 3,
            };
            let v4c = V4cAxialConfig {
                n_stem_blocks: n_stem,
                n_axial_layers: n_axial,
                strict_cd_equivariance: true,
            };
            let bytes = build_synthetic_v4c_axial(&cfg, &v4c, ModelRules::PlayOk75Wta, false, 1337);
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
            let mut scratch = net.make_scratch();

            for (ply_name, obs) in [("ply0", &obs_p0), ("ply26", &obs_p26), ("ply48", &obs_p48)] {
                for _ in 0..5 {
                    black_box(net.forward_with_scratch(black_box(obs), Some(&cache), 0, &mut scratch));
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    black_box(net.forward_with_scratch(black_box(obs), Some(&cache), 0, &mut scratch));
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                println!(
                    "V4C-Axial {name} [{ply_name}] ({:.1} KB weights, {:.1} KB scratch): {us:.1} us/eval ({:.3} ms)",
                    bytes.len() as f64 / 1024.0,
                    scratch.bytes_allocated() as f64 / 1024.0,
                    us / 1000.0
                );
            }
        }
    }

    #[test]
    #[ignore = "per-stage release profiler for native V4C D=384 and D=512"]
    fn v4c_axial_stage_profile() {
        use std::{hint::black_box, time::Instant};

        let obs = sample_obs_at_ply(26);
        let cache = UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Wta);

        for (label, d_model, n_heads, d_ff, iters) in [
            ("V4C-D384 (D=384 H=6 dh=64 F=960 S=3 A=1 Lh=1 Lc=3)", 384usize, 6usize, 960usize, 30usize),
            ("V4C-D512 (D=512 H=8 dh=64 F=1280 S=3 A=1 Lh=1 Lc=3)", 512usize, 8usize, 1280usize, 20usize),
        ] {
            let cfg = V4TransformerConfig {
                d_model,
                n_heads,
                head_dim: d_model / n_heads,
                d_ff,
                n_hist_layers: 1,
                n_card_layers: 3,
                max_history_len: 52,
                qk_norm: true,
                utility_hidden: 128,
                utility_mode: UtilityComposeMode::Simplex,
                use_tactical_modulation: true,
                has_belief_head: true,
                n_reg_tokens: 3,
            };
            let v4c = V4cAxialConfig {
                n_stem_blocks: 3,
                n_axial_layers: 1,
                strict_cd_equivariance: true,
            };
            let bytes = build_synthetic_v4c_axial(&cfg, &v4c, ModelRules::PlayOk75Wta, false, 1337);
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
            let mut scratch = net.make_scratch();
            let layout = match net.layout {
                TransformerLayoutKind::V4C(ref l) => l,
                TransformerLayoutKind::V4A(_) => unreachable!(),
            };
            let d = net.cfg.d_model;
            let s_c = net.cfg.card_seq_len();
            let n_g = net.cfg.n_global_tokens();

            for _ in 0..5 {
                black_box(net.forward_with_scratch(black_box(&obs), Some(&cache), 0, &mut scratch));
            }
            let t_tot = Instant::now();
            for _ in 0..iters {
                black_box(net.forward_with_scratch(black_box(&obs), Some(&cache), 0, &mut scratch));
            }
            let total_us = t_tot.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut us_grid_enc = 0.0;
            let mut us_stem_axial = 0.0;
            let mut us_hist = 0.0;
            let mut us_card_blocks = 0.0;
            let mut us_readout = 0.0;

            for _ in 0..iters {
                let t0 = Instant::now();
                net.encode_v4c_grid_and_global(&obs, layout, v4c, &mut scratch);
                us_grid_enc += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                net.run_v4c_stem_and_axial(layout, &mut scratch);
                us_stem_axial += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                let s_h = net.encode_history_v4c(&obs, layout, v4c, &mut scratch);
                us_hist += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                for blk in &layout.card_blocks {
                    net.rmsnorm_seq(blk.norm_self, &scratch.card_seq, s_c, &mut scratch.norm_buf);
                    net.linear_i8_batched::<false>(blk.self_qkv, &scratch.norm_buf, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.qkv_buf);
                    net.self_attention_sdpa(&mut scratch.qkv_buf, s_c, blk.self_q_norm, blk.self_k_norm, &mut scratch.sdpa_k, &mut scratch.sdpa_v, &mut scratch.attn_scores, &mut scratch.attn_out);
                    net.linear_i8_batched::<true>(blk.self_out, &scratch.attn_out, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.card_seq);
                    net.rmsnorm_seq(blk.norm_cross_q, &scratch.card_seq, s_c, &mut scratch.norm_buf);
                    net.rmsnorm_seq(blk.norm_cross_kv, &scratch.hist_seq, s_h, &mut scratch.kv_norm_buf);
                    net.linear_i8_batched::<false>(blk.cross_q, &scratch.norm_buf, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.qkv_buf[..s_c * d]);
                    net.linear_i8_batched::<false>(blk.cross_kv, &scratch.kv_norm_buf, s_h, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.kv_buf[..s_h * 2 * d]);
                    net.cross_attention_sdpa_biased(&mut scratch.qkv_buf[..s_c * d], &mut scratch.kv_buf[..s_h * 2 * d], s_c, s_h, n_g, blk.cross_q_norm, blk.cross_k_norm, &layout.cross_rel_suit_bias, &scratch.v4c_hist_suit[..s_h], &scratch.v4c_hist_lead[..s_h], &mut scratch.sdpa_k, &mut scratch.sdpa_v, &mut scratch.attn_scores, &mut scratch.attn_out);
                    net.linear_i8_batched::<true>(blk.cross_out, &scratch.attn_out, s_c, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.card_seq);
                    net.run_swiglu_residual(blk.norm_ffn, blk.w_gate_up, blk.w_down, &mut scratch.card_seq, s_c, &mut scratch.norm_buf, &mut scratch.q_act, &mut scratch.s_act, &mut scratch.ffn_gate_up, &mut scratch.ffn_act);
                }
                for t in 0..s_c {
                    net.rmsnorm_inplace(layout.card_norm_out, &mut scratch.card_seq[t * d..(t + 1) * d]);
                }
                us_card_blocks += t0.elapsed().as_secs_f64() * 1e6;

                let t0 = Instant::now();
                black_box(net.run_readout_heads(&obs, Some(&cache), 0, &layout.heads, &mut scratch));
                us_readout += t0.elapsed().as_secs_f64() * 1e6;
            }
            let inv = 1.0 / iters as f64;
            println!("\n=== Native {label} [ply26] Stage Profile ({:.2} MB weights) ===", bytes.len() as f64 / (1024.0 * 1024.0));
            println!("  Total forward_with_scratch  : {:7.1} us (100.0%)", total_us);
            println!("  Input grid + global encode  : {:7.1} us ({:5.1}%)", us_grid_enc * inv, 100.0 * us_grid_enc * inv / total_us);
            println!("  Stage 1+2 (3xStem + 1xAxial): {:7.1} us ({:5.1}%)", us_stem_axial * inv, 100.0 * us_stem_axial * inv / total_us);
            println!("  Stage 3 (History 1L)        : {:7.1} us ({:5.1}%)", us_hist * inv, 100.0 * us_hist * inv / total_us);
            println!("  Stage 4 (Card Cross 3L)     : {:7.1} us ({:5.1}%)", us_card_blocks * inv, 100.0 * us_card_blocks * inv / total_us);
            println!("  Readout heads (Pol/Val/Bel) : {:7.1} us ({:5.1}%)", us_readout * inv, 100.0 * us_readout * inv / total_us);
        }
    }

    #[test]
    fn v4c_legacy_v12_standalone_vs_v13_residual_wta_compat_and_is_2c_active() {
        let cfg = V4TransformerConfig {
            d_model: 64,
            n_heads: 4,
            head_dim: 16,
            d_ff: 128,
            n_hist_layers: 1,
            n_card_layers: 1,
            max_history_len: 52,
            qk_norm: true,
            utility_hidden: 32,
            utility_mode: UtilityComposeMode::Simplex,
            use_tactical_modulation: true,
            has_belief_head: true,
            n_reg_tokens: 3,
        };
        let v4c = V4cAxialConfig {
            n_stem_blocks: 1,
            n_axial_layers: 1,
            strict_cd_equivariance: true,
        };
        let obs26 = sample_obs_at_ply(26);
        let cache_shared =
            UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Wta);
        let cache_wta =
            UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
        let cache_pw =
            UtilityExpectationCache::new([25, 42, 68, 55], 75, ModelRules::PlayOk75Pairwise);

        // 1. Legacy v12 (util_res_flags=0, grid_feat_dim=19): standalone softmax(residual), NO p^2 squaring!
        let bytes_v12 =
            build_synthetic_v4c_axial_with_flags(&cfg, &v4c, ModelRules::PlayOk75Wta, false, 0, 19, 901);
        let net_v12 = V4TransformerNet::from_ihbn_bytes(&bytes_v12).unwrap();
        assert_eq!(net_v12.util_res_flags(), 0);
        assert_eq!(net_v12.grid_feat_dim(), 19);
        let out_v12 = net_v12.forward(&obs26, Some(&cache_shared), 0);
        let expected_standalone =
            compose_utility_residual(out_v12.utility_residual, [0.25; 4], UtilityComposeMode::Simplex);
        for s in 0..4 {
            assert!(
                (out_v12.value_rel[s] - expected_standalone[s]).abs() < 1e-6,
                "legacy v12 must compose against uniform [0.25;4] (no p^2 squaring): {} vs {}",
                out_v12.value_rel[s],
                expected_standalone[s]
            );
        }

        // 2. v13 (util_res_flags=1, grid_feat_dim=20): clamped 2*tanh residual + live base_u,
        //    Simplex cross-objective compatible (PlayOk75Wta <-> CardGamesIo100), Pairwise still bypasses!
        let bytes_v13 =
            build_synthetic_v4c_axial_with_flags(&cfg, &v4c, ModelRules::PlayOk75Wta, false, 1, 20, 902);
        let net_v13 = V4TransformerNet::from_ihbn_bytes(&bytes_v13).unwrap();
        assert_eq!(net_v13.util_res_flags(), 1);
        assert_eq!(net_v13.grid_feat_dim(), 20);
        let out_shared = net_v13.forward(&obs26, Some(&cache_shared), 0);
        let out_wta = net_v13.forward(&obs26, Some(&cache_wta), 0);
        let out_pw = net_v13.forward(&obs26, Some(&cache_pw), 0);
        for s in 0..4 {
            assert!(out_shared.utility_residual[s].abs() <= 2.0 + 1e-6);
            assert!(out_wta.utility_residual[s].abs() <= 2.0 + 1e-6);
        }
        // Cross-Simplex WTA (CardGamesIo100) runs utility_res_net (non-zero residual!)
        assert!(out_wta.utility_residual.iter().any(|&v| v.abs() > 1e-4));
        let expected_wta =
            compose_utility_residual(out_wta.utility_residual, out_wta.base_u_rel, UtilityComposeMode::Simplex);
        for s in 0..4 {
            assert!((out_wta.value_rel[s] - expected_wta[s]).abs() < 1e-6);
        }
        // Logit Pairwise cache STILL bypasses Simplex residual without halving
        assert_eq!(out_pw.utility_residual, [0.0; 4]);
        assert_eq!(out_pw.value_rel, out_pw.base_u_rel);

        // 3. grid_feat_dim=20 (`is_2c_active`): breaks C<->D symmetry at ply 0 (trick_idx==0),
        //    preserves C<->D equivariance at ply 26 (trick_idx >= 1)!
        let obs0 = sample_obs_at_ply(0);
        let obs0_sw = swap_cd_obs(&obs0);
        let o0 = net_v13.forward(&obs0, Some(&cache_shared), 0);
        let o0_sw = net_v13.forward(&obs0_sw, Some(&cache_shared), 0);
        let mut max_t0_diff = 0.0f32;
        for c in 0..52usize {
            let cs = swap_cd_card_idx(c);
            max_t0_diff = max_t0_diff.max((o0.policy_logits[c] - o0_sw.policy_logits[cs]).abs());
        }
        assert!(
            max_t0_diff > 1e-4,
            "is_2c_active at trick 0 must distinguish 2C from 2D (diff={max_t0_diff})"
        );

        let obs26_sw = swap_cd_obs(&obs26);
        let o26 = net_v13.forward(&obs26, Some(&cache_shared), 0);
        let o26_sw = net_v13.forward(&obs26_sw, Some(&cache_shared), 0);
        for c in 0..52usize {
            let cs = swap_cd_card_idx(c);
            let dp = (o26.policy_logits[c] - o26_sw.policy_logits[cs]).abs();
            assert!(
                dp < 0.03,
                "at trick >= 1 (ply 26), is_2c_active==0 so C<->D equivariance must hold: c={c} diff={dp}"
            );
        }
    }
}
