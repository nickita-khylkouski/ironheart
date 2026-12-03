//! V5 neural observation / weight ABI (Wave 2A): canonical encoder, sparse
//! bag layout, and the pure-Rust `.ihbn` INT8 inference engine.

pub mod ihbn;
pub mod obs;

pub use ihbn::{
    ARCH_ID_PLAY_V1, ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3, BeliefForward, Descriptor, IhbnError,
    IhbnModel, IhbnResult, MODEL_KIND_BELIEF, MODEL_KIND_PASS, MODEL_KIND_PLAY, Model, OP_AFFINE,
    OP_EMBED_BAG, crc32_ieee, crelu, quantize_activation, round_ties_even,
};
pub use obs::{
    BAG_ROWS, BELIEF_BAG_ROWS, BIN_PLANE_OFFSETS, CanonicalObs, DOMAIN_OFFSET, GLOBAL_BASE,
    GLOBAL_OFFSETS, GLOBAL_TABLE_ROWS, GLOBAL_TABLE_SIZES, JOINT_OFFSET, OBS_SCHEMA, PASS_BAG_ROWS,
    PLAY_BAG_ROWS, ModelRules, RecordRules, RulesId, abs_seat, encode_record_128, from_record_128, rel_seat,
    sparse_indices_belief, sparse_indices_pass, sparse_indices_play, u01_from_scores,
    u01_hand_outcome,
};
