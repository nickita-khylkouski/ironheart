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
//!     - `0x0001_0006` (`ARCH_ID_PLAY_V4_TRANSFORMER`): `PlayBeliefTransformerV4` (`desc_count` >= 17)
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

use crate::bots::nnue::{
    NUM_PLAY_TACTICAL_FEATURES, NUM_VALUE_LOGITS, UtilityExpectationCache, add_tactical_dots_into,
    compose_value, outcome_context_from_obs,
};
use crate::ml::ihbn::{
    ARCH_ID_PLAY_V4_TRANSFORMER, Descriptor, IhbnModel, MODEL_KIND_PLAY_TRANSFORMER, OP_AFFINE,
    OP_EMBED_BAG, OP_RMSNORM, dot_i8_signed_rhs127, dot4_i8_signed_rhs127,
    dot4x2_i8_signed_rhs127, dot4x4_i8_signed_rhs127, dot8x8_i8_signed_rhs127,
    has_fast_dot4x4_i8, has_fast_dot8x8_i8, round_ties_even,
};
use crate::ml::obs::{
    CanonicalObs, ModelRules, NUM_STUDENT_SCORE_CTX, NUM_TEACHER_GLOBAL_FEATURES,
    build_student_score_ctx, build_v4_teacher_global_feats,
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

/// Reusable zero-allocation workspace for [`V4TransformerNet`].
/// Allocate once per thread/bot and pass `&mut scratch` to every root evaluation!
#[derive(Clone, Debug)]
pub struct V4TransformerScratch {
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
}

impl V4TransformerScratch {
    pub fn new(cfg: &V4TransformerConfig) -> Self {
        let d = cfg.d_model;
        let dh = cfg.head_dim;
        let f = cfg.d_ff;
        let max_hist_seq = 1 + cfg.max_history_len;
        let card_seq_len = cfg.card_seq_len();
        let max_seq = max_hist_seq.max(card_seq_len);
        let max_k = (4 * d)
            .max(f)
            .max(d + NUM_STUDENT_SCORE_CTX)
            .max(NUM_TEACHER_GLOBAL_FEATURES)
            .max(cfg.utility_hidden);
        Self {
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
        }
    }

    /// Returns `true` iff this workspace matches `cfg` with zero reallocation needed.
    #[inline]
    pub fn matches_cfg(&self, cfg: &V4TransformerConfig) -> bool {
        self.d_model == cfg.d_model
            && self.head_dim == cfg.head_dim
            && self.d_ff == cfg.d_ff
            && self.max_history_len == cfg.max_history_len
            && self.card_seq_len == cfg.card_seq_len()
            && self.utility_hidden == cfg.utility_hidden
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
            + self.util_h_norm.capacity())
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

/// Quantized INT8 SIMD `PlayBeliefTransformerV4` engine for direct search-root inference.
#[derive(Clone, Debug)]
pub struct V4TransformerNet {
    pub model: IhbnModel,
    pub rules: ModelRules,
    pub cfg: V4TransformerConfig,
    layout: TransformerLayout,
}

impl V4TransformerNet {
    pub fn from_ihbn_bytes(bytes: &[u8]) -> Result<Self, String> {
        let model = IhbnModel::load(bytes).map_err(|e| e.0)?;
        if model.model_kind != MODEL_KIND_PLAY_TRANSFORMER
            || model.arch_id != ARCH_ID_PLAY_V4_TRANSFORMER
        {
            return Err(format!(
                "v4_transformer: expected kind={MODEL_KIND_PLAY_TRANSFORMER} arch={ARCH_ID_PLAY_V4_TRANSFORMER:#x}, got kind={} arch={:#x}",
                model.model_kind, model.arch_id
            ));
        }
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
        if meta[13..16].iter().any(|&v| v != 0) {
            return Err("v4_transformer: reserved meta words [13..16] must be zero".into());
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

        if d_model < 16 || d_model > 1024 || d_model % 2 != 0 || n_heads == 0 || d_model % n_heads != 0 {
            return Err(format!(
                "v4_transformer: invalid d_model={d_model} / n_heads={n_heads}"
            ));
        }
        let head_dim = d_model / n_heads;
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

        // Cursor-walk and validate every descriptor shape & opcode in exact canonical order.
        let mut cursor = 1usize;
        let mut take = |op: u8, rows: usize, cols: usize, name: &str| -> Result<usize, String> {
            let id = cursor;
            cursor += 1;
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
        };

        let d = d_model;
        let f = d_ff;
        let dh = head_dim;

        let suit_emb = take(OP_EMBED_BAG, 5, d, "suit_emb")?;
        let rank_emb = take(OP_EMBED_BAG, 14, d, "rank_emb")?;
        let card_emb = take(OP_EMBED_BAG, 53, d, "card_emb")?;
        let card_actor_emb = take(OP_EMBED_BAG, 5, d, "card_actor_emb")?;
        let card_trick_emb = take(OP_EMBED_BAG, 14, d, "card_trick_emb")?;
        let card_pos_emb = take(OP_EMBED_BAG, 5, d, "card_pos_emb")?;
        let card_feat_proj = take(OP_AFFINE, d, 10, "card_feat_proj")?;
        let card_reg_tokens = if n_reg_tokens > 0 {
            Some(take(OP_EMBED_BAG, n_reg_tokens, d, "card_reg_tokens")?)
        } else {
            None
        };
        let hist_cls_token = take(OP_EMBED_BAG, 1, d, "hist_cls_token")?;
        let hist_actor_emb = take(OP_EMBED_BAG, 5, d, "hist_actor_emb")?;
        let hist_trick_emb = take(OP_EMBED_BAG, 14, d, "hist_trick_emb")?;
        let hist_pos_emb = take(OP_EMBED_BAG, 5, d, "hist_pos_emb")?;
        let hist_ord_emb = take(OP_EMBED_BAG, max_history_len, d, "hist_ord_emb")?;
        let hist_flag_proj = take(OP_AFFINE, d, 4, "hist_flag_proj")?;
        let global_enc_0 = take(OP_AFFINE, d, NUM_TEACHER_GLOBAL_FEATURES, "global_enc.0")?;
        let global_enc_1 = take(OP_RMSNORM, 1, d, "global_enc.1")?;
        let global_enc_3 = take(OP_AFFINE, d, d, "global_enc.3")?;

        let mut hist_blocks = Vec::with_capacity(n_hist_layers);
        for l in 0..n_hist_layers {
            let norm1 = take(OP_RMSNORM, 1, d, &format!("hist[{l}].norm1"))?;
            let qkv_proj = take(OP_AFFINE, 3 * d, d, &format!("hist[{l}].attn.qkv_proj"))?;
            let (q_norm, k_norm) = if qk_norm {
                (
                    Some(take(OP_RMSNORM, 1, dh, &format!("hist[{l}].attn.q_norm"))?),
                    Some(take(OP_RMSNORM, 1, dh, &format!("hist[{l}].attn.k_norm"))?),
                )
            } else {
                (None, None)
            };
            let out_proj = take(OP_AFFINE, d, d, &format!("hist[{l}].attn.out_proj"))?;
            let norm2 = take(OP_RMSNORM, 1, d, &format!("hist[{l}].norm2"))?;
            let w_gate_up = take(OP_AFFINE, 2 * f, d, &format!("hist[{l}].ffn.w_gate_up"))?;
            let w_down = take(OP_AFFINE, d, f, &format!("hist[{l}].ffn.w_down"))?;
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
        let hist_norm_out = take(OP_RMSNORM, 1, d, "hist_norm_out")?;

        let mut card_blocks = Vec::with_capacity(n_card_layers);
        for l in 0..n_card_layers {
            let norm_self = take(OP_RMSNORM, 1, d, &format!("card[{l}].norm_self"))?;
            let self_qkv = take(OP_AFFINE, 3 * d, d, &format!("card[{l}].self_attn.qkv_proj"))?;
            let (self_q_norm, self_k_norm) = if qk_norm {
                (
                    Some(take(OP_RMSNORM, 1, dh, &format!("card[{l}].self_attn.q_norm"))?),
                    Some(take(OP_RMSNORM, 1, dh, &format!("card[{l}].self_attn.k_norm"))?),
                )
            } else {
                (None, None)
            };
            let self_out = take(OP_AFFINE, d, d, &format!("card[{l}].self_attn.out_proj"))?;
            let norm_cross_q = take(OP_RMSNORM, 1, d, &format!("card[{l}].norm_cross_q"))?;
            let norm_cross_kv = take(OP_RMSNORM, 1, d, &format!("card[{l}].norm_cross_kv"))?;
            let cross_q = take(OP_AFFINE, d, d, &format!("card[{l}].cross_attn.q_proj"))?;
            let cross_kv = take(OP_AFFINE, 2 * d, d, &format!("card[{l}].cross_attn.kv_proj"))?;
            let (cross_q_norm, cross_k_norm) = if qk_norm {
                (
                    Some(take(OP_RMSNORM, 1, dh, &format!("card[{l}].cross_attn.q_norm"))?),
                    Some(take(OP_RMSNORM, 1, dh, &format!("card[{l}].cross_attn.k_norm"))?),
                )
            } else {
                (None, None)
            };
            let cross_out = take(OP_AFFINE, d, d, &format!("card[{l}].cross_attn.out_proj"))?;
            let norm_ffn = take(OP_RMSNORM, 1, d, &format!("card[{l}].norm_ffn"))?;
            let w_gate_up = take(OP_AFFINE, 2 * f, d, &format!("card[{l}].ffn.w_gate_up"))?;
            let w_down = take(OP_AFFINE, d, f, &format!("card[{l}].ffn.w_down"))?;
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
        let card_norm_out = take(OP_RMSNORM, 1, d, "card_norm_out")?;
        let state_pool_0 = take(OP_AFFINE, d, 4 * d, "state_pool_proj.0")?;
        let state_pool_1 = take(OP_RMSNORM, 1, d, "state_pool_proj.1")?;
        let policy_card_0 = take(OP_AFFINE, d / 2, d, "policy_card_head.0")?;
        let policy_card_2 = take(OP_AFFINE, 1, d / 2, "policy_card_head.2")?;
        let policy_tactical = if use_tactical_modulation {
            Some(take(
                OP_AFFINE,
                NUM_PLAY_TACTICAL_FEATURES,
                d,
                "policy_tactical_head",
            )?)
        } else {
            None
        };
        let value_factored = take(OP_AFFINE, NUM_VALUE_LOGITS, d, "value_factored_head")?;
        let util_res_0 = take(
            OP_AFFINE,
            utility_hidden,
            d + NUM_STUDENT_SCORE_CTX,
            "utility_res_net.0",
        )?;
        let util_res_1 = take(OP_RMSNORM, 1, utility_hidden, "utility_res_net.1")?;
        let util_res_3 = take(OP_AFFINE, 4, utility_hidden, "utility_res_net.3")?;
        let (belief_card_0, belief_card_2) = if has_belief_head {
            (
                Some(take(OP_AFFINE, d / 2, d, "belief_card_head.0")?),
                Some(take(OP_AFFINE, 3, d / 2, "belief_card_head.2")?),
            )
        } else {
            (None, None)
        };

        if cursor != model.descriptors().len() {
            return Err(format!(
                "v4_transformer: descriptor count mismatch: expected {cursor}, got {}",
                model.descriptors().len()
            ));
        }

        Ok(Self {
            model,
            rules,
            cfg,
            layout: TransformerLayout {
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
            },
        })
    }

    pub fn make_scratch(&self) -> V4TransformerScratch {
        V4TransformerScratch::new(&self.cfg)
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
        let mut w_stack = [0.0f32; 512];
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
        let mut w_stack = [0.0f32; 512];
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
    /// Specialized for `dh == 32` (Teacher-Full / Root-Small / Root-Med) and `dh == 16` (Nano):
    /// loads `q` ONCE into SIMD registers and processes 4 contiguous keys per iteration.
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
        if dh == 32 {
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
        if dh == 32 {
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
    /// roundtrips for `dh == 32` and `dh == 16`, and contiguous SIMD fallback for arbitrary `dh`.
    #[inline(always)]
    fn sdpa_pv_row(probs: &[f32], v_packed: &[f32], s_k: usize, dh: usize, out: &mut [f32]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if dh == 32 {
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
        if dh == 32 {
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

    /// Encode chronological play history into `scratch.hist_seq[0..s_h * D]` and return `s_h = 1 + n_played`.
    fn encode_history(&self, obs: &CanonicalObs, scratch: &mut V4TransformerScratch) -> usize {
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
        let cls_desc = *self.model.descriptor(self.layout.hist_cls_token).unwrap();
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
                self.layout.hist_flag_proj,
                &flags_buf[..n_active * 4],
                n_active,
                &mut scratch.q_act,
                &mut scratch.s_act,
                &mut scratch.hist_seq[d..(1 + n_active) * d],
            );

            let card_emb = *self.model.descriptor(self.layout.card_emb).unwrap();
            let suit_emb = *self.model.descriptor(self.layout.suit_emb).unwrap();
            let rank_emb = *self.model.descriptor(self.layout.rank_emb).unwrap();
            let actor_emb = *self.model.descriptor(self.layout.hist_actor_emb).unwrap();
            let trick_emb = *self.model.descriptor(self.layout.hist_trick_emb).unwrap();
            let pos_emb = *self.model.descriptor(self.layout.hist_pos_emb).unwrap();
            let ord_emb = *self.model.descriptor(self.layout.hist_ord_emb).unwrap();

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
        for blk in &self.layout.hist_blocks {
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
                self.layout.hist_norm_out,
                &mut scratch.hist_seq[t * d..(t + 1) * d],
            );
        }
        s_h
    }

    /// Encode `[GLOBAL]` + optional register tokens + 52 card tokens into `scratch.card_seq[0..s_c * D]`.
    fn encode_cards(&self, obs: &CanonicalObs, scratch: &mut V4TransformerScratch) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();

        // Token 0: [GLOBAL] = global_enc.3(silu(rmsnorm(global_enc.0(global_feats_66))))
        let gfeats = build_v4_teacher_global_feats(obs);
        self.linear_i8_batched::<false>(
            self.layout.global_enc_0,
            &gfeats,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.norm_buf[..d],
        );
        self.rmsnorm_inplace(self.layout.global_enc_1, &mut scratch.norm_buf[..d]);
        Self::silu_inplace_fast(&mut scratch.norm_buf[..d]);
        self.linear_i8_batched::<false>(
            self.layout.global_enc_3,
            &scratch.norm_buf[..d],
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[..d],
        );

        // Tokens 1..n_g: optional learned global register tokens (`card_reg_tokens`)
        if let Some(reg_desc_id) = self.layout.card_reg_tokens {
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
            self.layout.card_feat_proj,
            &card_feats,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_seq[n_g * d..s_c * d],
        );

        let card_emb = *self.model.descriptor(self.layout.card_emb).unwrap();
        let suit_emb = *self.model.descriptor(self.layout.suit_emb).unwrap();
        let rank_emb = *self.model.descriptor(self.layout.rank_emb).unwrap();
        let actor_emb = *self.model.descriptor(self.layout.card_actor_emb).unwrap();
        let trick_emb = *self.model.descriptor(self.layout.card_trick_emb).unwrap();
        let pos_emb = *self.model.descriptor(self.layout.card_pos_emb).unwrap();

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

    /// Run Stage A (history encoder), Stage B (card self/cross-attention blocks), and
    /// state pooling into `scratch.pooled` (and final `scratch.card_seq`).
    fn encode_backbone_pooled(&self, obs: &CanonicalObs, scratch: &mut V4TransformerScratch) {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();
        debug_assert_eq!(scratch.d_model, d);
        debug_assert_eq!(scratch.d_ff, self.cfg.d_ff);

        // Stage A: Chronological Play-Sequence Encoder
        let s_h = self.encode_history(obs, scratch);

        // Stage B: (n_g + 52)-token Card-Attention + History Cross-Attention Transformer
        self.encode_cards(obs, scratch);
        for blk in &self.layout.card_blocks {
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
                self.layout.card_norm_out,
                &mut scratch.card_seq[t * d..(t + 1) * d],
            );
        }

        // Pooled state readout: [global_tok (mean of 0..n_g), hist_cls, hand_mean, unseen_mean]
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
            self.layout.state_pool_0,
            &scratch.pool_in,
            1,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.pooled,
        );
        self.rmsnorm_inplace(self.layout.state_pool_1, &mut scratch.pooled);
        Self::silu_inplace_fast(&mut scratch.pooled);
    }

    /// Evaluate Head 2 (149-dim factored value) and Head 3 (direct match-utility residual)
    /// from `scratch.pooled`. Bit-exact between `forward_with_scratch` and `eval_value_with_scratch`.
    fn eval_value_heads(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        scratch: &mut V4TransformerScratch,
    ) -> ([f32; NUM_VALUE_LOGITS], [f32; 4], [f32; 4], [f32; 4]) {
        let d = self.cfg.d_model;

        // Head 2: 149-dim Factored Value Head
        let mut value_logits = [0.0f32; NUM_VALUE_LOGITS];
        self.linear_i8_batched::<false>(
            self.layout.value_factored,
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
        // Guard against objective mismatch (e.g., Simplex PlayOk75Wta/CardGamesIo100 model
        // evaluated under a PlayOk75Pairwise cache where sum(base_u) == 2.0): applying Simplex
        // softmax to pairwise utilities would halve every seat's utility even at delta == 0.
        let (utility_residual, value_rel) = match cache {
            Some(c) if c.objective() != self.rules.objective() => ([0.0f32; 4], base_u_rel),
            _ => {
                let score_ctx = build_student_score_ctx(obs, cache.map(|_| base_u_rel));
                scratch.util_in[..d].copy_from_slice(&scratch.pooled);
                scratch.util_in[d..d + NUM_STUDENT_SCORE_CTX].copy_from_slice(&score_ctx);
                self.linear_i8_batched::<false>(
                    self.layout.util_res_0,
                    &scratch.util_in,
                    1,
                    &mut scratch.q_act,
                    &mut scratch.s_act,
                    &mut scratch.util_h,
                );
                self.model
                    .rmsnorm_into(self.layout.util_res_1, &scratch.util_h, &mut scratch.util_h_norm)
                    .expect("util_res rmsnorm");
                Self::silu_inplace_fast(&mut scratch.util_h_norm);
                let mut residual = [0.0f32; 4];
                self.linear_i8_batched::<false>(
                    self.layout.util_res_3,
                    &scratch.util_h_norm,
                    1,
                    &mut scratch.q_act,
                    &mut scratch.s_act,
                    &mut residual,
                );
                let mode = cache
                    .map(|c| UtilityComposeMode::for_objective(c.objective()))
                    .unwrap_or(self.cfg.utility_mode);
                let composed = compose_utility_residual(residual, base_u_rel, mode);
                (residual, composed)
            }
        };
        (value_logits, base_u_rel, utility_residual, value_rel)
    }

    /// Full zero-allocation forward pass at the search root:
    /// produces policy logits/probs, 149-dim factored value, composed direct utility residual,
    /// and unified `[52×3]` opponent belief logits in ONE pass!
    pub fn forward_with_scratch(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        scratch: &mut V4TransformerScratch,
    ) -> V4TransformerOutput {
        let d = self.cfg.d_model;
        let n_g = self.cfg.n_global_tokens();
        let s_c = self.cfg.card_seq_len();
        self.encode_backbone_pooled(obs, scratch);

        // Head 1: Policy (per-card readout + optional tactical modulation)
        let card_toks = &scratch.card_seq[n_g * d..s_c * d];
        self.linear_i8_batched::<false>(
            self.layout.policy_card_0,
            card_toks,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut scratch.card_mid,
        );
        Self::silu_inplace_fast(&mut scratch.card_mid);
        let mut policy_logits = [0.0f32; 52];
        self.linear_i8_batched::<false>(
            self.layout.policy_card_2,
            &scratch.card_mid,
            52,
            &mut scratch.q_act,
            &mut scratch.s_act,
            &mut policy_logits,
        );
        let legal_mask = obs.legal_mask();
        if let Some(tac_desc) = self.layout.policy_tactical {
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
            self.eval_value_heads(obs, cache, my_seat, scratch);

        // Head 4: Unified Per-Card Opponent Belief Head [52, 3]
        let card_toks = &scratch.card_seq[n_g * d..s_c * d];
        let belief_logits = if let (Some(b0), Some(b2)) =
            (self.layout.belief_card_0, self.layout.belief_card_2)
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

    /// Value-only zero-allocation forward pass (skips both 52-token policy & belief heads).
    /// Bit-exact with `forward_with_scratch(...).value_rel`.
    pub fn eval_value_with_scratch(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
        scratch: &mut V4TransformerScratch,
    ) -> [f32; 4] {
        self.encode_backbone_pooled(obs, scratch);
        self.eval_value_heads(obs, cache, my_seat, scratch).3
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
    /// re-allocating only if `d_model`, `d_ff`, `max_history_len`, `card_seq_len`, or
    /// `utility_hidden` changes.
    pub fn eval_root_tl(
        &self,
        obs: &CanonicalObs,
        cache: Option<&UtilityExpectationCache>,
        my_seat: usize,
    ) -> V4TransformerOutput {
        V4_TRANSFORMER_TL_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let needs_alloc = slot.as_ref().is_none_or(|s| !s.matches_cfg(&self.cfg));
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
            let needs_alloc = slot.as_ref().is_none_or(|s| !s.matches_cfg(&self.cfg));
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

    /// Build a valid synthetic `PlayBeliefTransformerV4` `.ihbn` binary for any config.
    pub(crate) fn build_synthetic_v4_transformer(
        cfg: &V4TransformerConfig,
        rules: ModelRules,
        zero_util_out: bool,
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
                0,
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
        let desc_id = net.layout.hist_blocks[0].qkv_proj; // [192, 64]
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
            let bytes = build_synthetic_v4_transformer(&cfg, ModelRules::CardGamesIo100, true, 42);
            let net = V4TransformerNet::from_ihbn_bytes(&bytes).unwrap();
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
        let bytes_logit =
            build_synthetic_v4_transformer(&cfg_logit, ModelRules::PlayOk75Pairwise, true, 43);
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

        for _ in 0..iters {
            let t0 = Instant::now();
            net.encode_cards(&obs, &mut scratch);
            us_emb_cards += t0.elapsed().as_secs_f64() * 1e6;

            // History blocks (2 layers, s_h=27)
            let t0 = Instant::now();
            let actual_sh = net.encode_history(&obs, &mut scratch);
            us_emb_hist += t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(actual_sh, s_h);

            // Card blocks (4 layers, s_c=56, s_h=27)
            for blk in &net.layout.card_blocks {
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
}
