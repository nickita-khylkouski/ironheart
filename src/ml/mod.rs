//! V5 neural observation / weight ABI (Wave 2A): canonical encoder, sparse
//! bag layout, and the pure-Rust `.ihbn` INT8 inference engine.

pub mod ihbn;
pub mod obs;
pub mod v4_infer;

pub use ihbn::{
    ARCH_ID_PASS_V3, ARCH_ID_PASS_V4, ARCH_ID_PLAY_V1, ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3,
    ARCH_ID_PLAY_V4, ARCH_ID_PLAY_V4_TRANSFORMER, ARCH_ID_PLAY_V4C_AXIAL, BeliefForward,
    Descriptor, IhbnError, IhbnModel, IhbnResult, IhbnWriteDesc, MODEL_KIND_BELIEF,
    MODEL_KIND_PASS, MODEL_KIND_PLAY, MODEL_KIND_PLAY_TRANSFORMER, Model, OP_AFFINE, OP_EMBED_BAG,
    OP_F32_TENSOR, OP_META_U32, OP_RMSNORM, crc32_ieee, crelu, quantize_activation,
    round_ties_even, write_ihbn_bytes,
};
pub use obs::{
    BAG_ROWS, BELIEF_BAG_ROWS, BIN_PLANE_OFFSETS, CanonicalObs, DOMAIN_OFFSET, GLOBAL_BASE,
    GLOBAL_OFFSETS, GLOBAL_TABLE_ROWS, GLOBAL_TABLE_SIZES, JOINT_OFFSET, MAX_PASS_SPARSE_INDICES,
    MAX_TRICK_REL_SPARSE_INDICES, ModelRules, NUM_STUDENT_SCORE_CTX, NUM_TEACHER_GLOBAL_FEATURES,
    OBS_SCHEMA, PASS_BAG_ROWS, PLAY_BAG_ROWS, RecordRules, RulesId, TRICK_REL_BAG_ROWS, abs_seat,
    build_student_score_ctx, build_v4_teacher_global_feats, decode_scores_rel_and_target,
    encode_record_128, from_record_128, rel_seat, sparse_indices_belief, sparse_indices_pass,
    sparse_indices_pass_buf, sparse_indices_play, trick_rel_sparse_indices_buf, u01_from_scores,
    u01_hand_outcome,
};
pub use v4_infer::{
    UtilityComposeMode, V4TransformerArch, V4TransformerConfig, V4TransformerNet,
    V4TransformerOutput, V4TransformerScratch, V4cAxialConfig, compose_utility_residual,
};
