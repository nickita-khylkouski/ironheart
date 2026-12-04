//! Wave 2 data generation pipeline: `IHDS` binary shards (§4.1) and
//! unbiased equal-world teacher labeling (§4.2).
//!
//! Isolation: this module lives at `src/dataset.rs` (not `src/ml/*`) so it
//! never conflicts with the parallel Wave 2 belief agent.
//!
//! Invariants enforced here:
//! * Exact 64-byte header, exact 128-byte common observation record and
//!   exact label suffixes/strides for all four kinds.
//! * Worker-count-invariant deterministic seeding keyed by
//!   `(run_seed, game_id, stream_id)` via SplitMix64.
//! * Play/pass labels are NEVER PIMC CRN-racer survivor counts or pruned
//!   loser values: every legal card / every one of the 286 triples is
//!   evaluated on the SAME freshly sampled posterior worlds (a fresh
//!   stream, independent of any gameplay racer, never peeking the true
//!   hidden hands) with a CRN-shared frozen continuation and a DD leaf
//!   under one declared solver cap (`cards_left <= 24`) for every cell.
//! * Information boundary: the 128-byte observation contains only the
//!   focal player's hand, legally known pass sets, public history, voids
//!   and scores. Opponent hands appear ONLY in the belief *label* suffix.

use crate::bots::HeuristicWeights;
use crate::bots::heuristic::HeuristicBot;
use crate::bots::nnue::{PassRankerNet, PlayPolicyValueNet};
use crate::core::PlayerView;
use crate::core::card::{Card, CardSet, PassDirection};
use crate::core::game::PassView;
use crate::core::game::{Bot, Deal, HandState};
use crate::core::rules::MatchObjective;
use crate::core::utility::hand_outcome_utility_with_rules;
use crate::ml::ihbn::IhbnModel;
use crate::ml::obs::{CanonicalObs, ModelRules};
use crate::search::neural_belief::PreparedBelief;
use crate::search::pimc::{GrandmasterBot, PimcConfig, rollout_observation};
use crate::search::sampler::{SampledWorld, SearchWeights, sample_worlds_with_weights};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------
// Constants / ABI
// ---------------------------------------------------------------------------

pub const SHARD_MAGIC: &[u8; 4] = b"IHDS";
pub const SHARD_VERSION: u16 = 1;
pub const SHARD_ENDIAN: u8 = 1;
pub const OBS_SCHEMA: u32 = 0x0005_0001;
pub const HEADER_LEN: usize = 64;
pub const OBS_LEN: usize = 128;

pub const KIND_BELIEF: u8 = 1;
pub const KIND_VALUE: u8 = 2;
pub const KIND_PLAY: u8 = 3;
pub const KIND_PASS: u8 = 4;

pub const STRIDE_BELIEF: u32 = 152;
pub const STRIDE_VALUE: u32 = 136;
pub const STRIDE_PLAY: u32 = 352;
pub const STRIDE_PASS: u32 = 1280;

pub const RULES_CARDGAMES100: u32 = ModelRules::CardGamesIo100.as_u32();
pub const RULES_PLAYOK75: u32 = ModelRules::PlayOk75Wta.as_u32();
pub const RULES_PLAYOK75_PAIRWISE: u32 = ModelRules::PlayOk75Pairwise.as_u32();

/// Default labeling budgets (§4.2).
pub const DEFAULT_PLAY_WORLDS: usize = 32;
pub const DEFAULT_PASS_WORLDS: usize = 16;
/// One declared DD solver cap for every candidate/world cell.
pub const DD_NODE_LIMIT: u64 = 8192;
pub const DD_CARDS_LEFT: u32 = 24;

/// Stream IDs for SplitMix64 seeding: `(run_seed, game_id, stream_id)`.
pub const STREAM_DEAL: u64 = 0;
pub const STREAM_SELECT: u64 = 1;
pub const STREAM_PLAY_WORLD: u64 = 2;
pub const STREAM_PASS_WORLD: u64 = 3;
pub const STREAM_DROPOUT: u64 = 4;
pub const STREAM_VALUE: u64 = 5;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GenKind {
    Belief,
    Value,
    Play,
    Pass,
}

impl GenKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "belief" => Some(GenKind::Belief),
            "value" => Some(GenKind::Value),
            "play" => Some(GenKind::Play),
            "pass" => Some(GenKind::Pass),
            _ => None,
        }
    }
    pub fn code(self) -> u8 {
        match self {
            GenKind::Belief => KIND_BELIEF,
            GenKind::Value => KIND_VALUE,
            GenKind::Play => KIND_PLAY,
            GenKind::Pass => KIND_PASS,
        }
    }
    pub fn stride(self) -> u32 {
        match self {
            GenKind::Belief => STRIDE_BELIEF,
            GenKind::Value => STRIDE_VALUE,
            GenKind::Play => STRIDE_PLAY,
            GenKind::Pass => STRIDE_PASS,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            GenKind::Belief => "belief",
            GenKind::Value => "value",
            GenKind::Play => "play",
            GenKind::Pass => "pass",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RulesConfig {
    pub id: u32,
    pub target: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
    /// Utility range used to normalise to U01: WTA utilities live in
    /// `[0,100]`, PlayOK pairwise payoffs in `[0,50]` (spec §0).
    pub utility_range: f32,
}

impl RulesConfig {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cardgames100" => Some(RulesConfig {
                id: RULES_CARDGAMES100,
                target: 100,
                objective: MatchObjective::WinnerTakeAll,
                allow_moon_minus_26: false,
                utility_range: 100.0,
            }),
            "playok75" | "playok75_wta" => Some(RulesConfig {
                id: RULES_PLAYOK75,
                target: 75,
                objective: MatchObjective::PlayOkSharedFirst,
                allow_moon_minus_26: true,
                utility_range: 100.0,
            }),
            "playok75_pairwise" => Some(RulesConfig {
                id: RULES_PLAYOK75_PAIRWISE,
                target: 75,
                objective: MatchObjective::PlayOkPairwise,
                allow_moon_minus_26: true,
                utility_range: 50.0,
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenConfig {
    pub kind: GenKind,
    pub generation: u32,
    pub first_game: u64,
    pub games: u64,
    pub run_seed: u64,
    pub teacher: String,
    pub belief_model: Option<PathBuf>,
    pub play_model: Option<PathBuf>,
    pub pass_model: Option<PathBuf>,
    pub rules: RulesConfig,
    pub workers: usize,
    pub out_dir: std::path::PathBuf,
    pub worlds_override: Option<usize>,
    pub sample_rate: f64,
}

impl GenConfig {
    pub fn play_worlds(&self) -> usize {
        self.worlds_override.unwrap_or(DEFAULT_PLAY_WORLDS).max(1)
    }
    pub fn pass_worlds(&self) -> usize {
        self.worlds_override.unwrap_or(DEFAULT_PASS_WORLDS).max(1)
    }
}

// ---------------------------------------------------------------------------
// CRC-32 (IEEE) and SHA-256 (teacher digest; no extra crate dependency)
// ---------------------------------------------------------------------------

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// First 16 bytes of SHA-256 over the frozen teacher manifest.
pub fn teacher_digest(teacher: &str, generation: u32, rules_id: u32) -> [u8; 16] {
    let manifest = format!("ironheart-teacher:{teacher}:gen{generation}:rules{rules_id}:v1");
    let d = sha256(manifest.as_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

// ---------------------------------------------------------------------------
// Deterministic seeding (SplitMix64), worker-count invariant
// ---------------------------------------------------------------------------

#[inline]
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed keyed ONLY by `(run_seed, game_id, stream_id)`.
#[inline]
pub fn seed_for(run_seed: u64, game_id: u64, stream_id: u64) -> u64 {
    let mut h = splitmix64(run_seed ^ 0x4948_4453);
    h = splitmix64(h ^ game_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = splitmix64(h ^ stream_id.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h
}

pub fn rng_for(run_seed: u64, game_id: u64, stream_id: u64) -> SmallRng {
    SmallRng::seed_from_u64(seed_for(run_seed, game_id, stream_id))
}

/// Seeded hash of `(family_id, hand_idx, seat, play_ordinal)` used to
/// preselect play labeling positions (§4.2), independently of race outcome.
pub fn labeling_hash(family_id: u64, hand_idx: u32, seat: u8, play_ordinal: u32) -> u64 {
    let mut h = splitmix64(family_id ^ 0x1A2B_3C4D);
    h = splitmix64(h ^ (hand_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = splitmix64(h ^ ((seat as u64) << 32) ^ (play_ordinal as u64));
    h
}

// ---------------------------------------------------------------------------
// Header / record encoding
// ---------------------------------------------------------------------------

pub fn build_header(
    kind: GenKind,
    rules_id: u32,
    generation: u32,
    records: u64,
    run_seed: u64,
    digest: [u8; 16],
    payload_crc32: u32,
) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[0..4].copy_from_slice(SHARD_MAGIC);
    h[4..6].copy_from_slice(&SHARD_VERSION.to_le_bytes());
    h[6] = kind.code();
    h[7] = SHARD_ENDIAN;
    h[8..12].copy_from_slice(&OBS_SCHEMA.to_le_bytes());
    h[12..16].copy_from_slice(&rules_id.to_le_bytes());
    h[16..20].copy_from_slice(&kind.stride().to_le_bytes());
    h[20..24].copy_from_slice(&generation.to_le_bytes());
    h[24..32].copy_from_slice(&records.to_le_bytes());
    h[32..40].copy_from_slice(&run_seed.to_le_bytes());
    h[40..56].copy_from_slice(&digest);
    h[56..60].copy_from_slice(&payload_crc32.to_le_bytes());
    h[60..64].copy_from_slice(&0u32.to_le_bytes()); // reserved
    h
}

/// Chronological public play order: completed tricks in order (leader,
/// leader+1, ...), then the current partial trick in play order.
pub fn played_order(state: &HandState) -> Vec<u8> {
    let mut out = Vec::with_capacity(state.history_len as usize * 4 + state.trick_len as usize);
    for t in state.history[..state.history_len as usize].iter() {
        for c in t.cards.iter() {
            out.push(c.0);
        }
    }
    for c in state.trick_cards[..state.trick_len as usize].iter() {
        out.push(c.0);
    }
    out
}

#[inline]
fn rel(abs: usize, pov: usize) -> usize {
    (abs + 4 - pov) & 3
}

pub struct ObsInput {
    pub family_id: u64,
    pub hand_idx: u32,
    pub phase: u8, // 0=pass, 1=play
    pub pov: usize,
    pub pass_dir: PassDirection,
    pub flags: u8, // bit0 out_known, bit1 in_known, bits2..3 rotation
    pub out_set: u64,
    pub in_set: u64,
}

/// Encode the exact 128-byte common observation record (§4.1).
/// `state` must be the snapshot the observation describes; for pass-phase
/// rows `state` is pre-pass and the opening leader is reported as 255.
pub fn encode_observation(state: &HandState, obs: &ObsInput) -> [u8; OBS_LEN] {
    let pov = obs.pov;
    let mut r = [0u8; OBS_LEN];
    r[0..8].copy_from_slice(&obs.family_id.to_le_bytes());
    r[8..12].copy_from_slice(&obs.hand_idx.to_le_bytes());
    r[12] = obs.phase;
    r[13] = pov as u8;
    r[14] = obs.pass_dir as u8;
    r[15] = obs.flags;
    for i in 0..4 {
        // Relative seat i holds absolute seat (pov + i) & 3.
        let abs = (pov + i) & 3;
        r[16 + i * 2..18 + i * 2].copy_from_slice(&state.match_scores[abs].to_le_bytes());
    }
    r[24..26].copy_from_slice(&state.target_score.to_le_bytes());
    let played = played_order(state);
    let l = played.len() as u8;
    let opening_rel: u8 = if obs.phase == 0 {
        255 // never expose who held 2C before simultaneous passing
    } else {
        let first = if state.history_len > 0 {
            state.history[0].leader as usize
        } else {
            state.trick_leader
        };
        rel(first, pov) as u8
    };
    r[26] = opening_rel;
    r[27] = l;
    for i in 0..4 {
        r[28 + i] = state.void_mask[(pov + i) & 3];
    }
    let mut pen = 0u8;
    for i in 0..4 {
        if state.only_penalty_trick0[(pov + i) & 3] {
            pen |= 1u8 << i;
        }
    }
    r[32] = pen;
    // 33..40 zero (already)
    r[40..48].copy_from_slice(&state.hands[pov].0.to_le_bytes());
    r[48..56].copy_from_slice(&obs.out_set.to_le_bytes());
    r[56..64].copy_from_slice(&obs.in_set.to_le_bytes());
    for i in 0..52 {
        r[64 + i] = if i < played.len() { played[i] } else { 255 };
    }
    // 116..128 zero (already)
    r
}

fn full_pass_sets(state: &HandState, pov: usize) -> (u64, u64, u8) {
    if state.pass_dir == PassDirection::Hold {
        (0, 0, 0b11) // hold: both sets known empty
    } else {
        (state.passed[pov].0, state.received[pov].0, 0b11)
    }
}

/// Opponent pass-memory dropout (§4.2): on non-hold play rows, half the
/// rows keep full visibility; the other half sample one of the four
/// `(out_known, in_known)` masks uniformly and clear hidden sets.
/// Returns `(out_set, in_set, flags)` with `bit0=out_known, bit1=in_known`.
pub fn dropout_sets(state: &HandState, pov: usize, rng: &mut SmallRng) -> (u64, u64, u8) {
    if state.pass_dir == PassDirection::Hold {
        return (0, 0, 0b11);
    }
    let (out, inn, _) = full_pass_sets(state, pov);
    if rng.gen_bool(0.5) {
        (out, inn, 0b11)
    } else {
        let mask: u8 = rng.gen_range(0..4u8);
        let out_known = mask & 1 != 0;
        let in_known = mask & 2 != 0;
        (
            if out_known { out } else { 0 },
            if in_known { inn } else { 0 },
            mask,
        )
    }
}

// ---------------------------------------------------------------------------
// Frozen continuation + U01
// ---------------------------------------------------------------------------

/// Checkpoints are read and validated once before workers or arena clocks start.
#[derive(Default)]
pub struct NeuralModels {
    pub belief: Option<Arc<IhbnModel>>,
    pub play: Option<Arc<PlayPolicyValueNet>>,
    pub pass: Option<Arc<PassRankerNet>>,
    pub checkpoint_id: String,
}

impl NeuralModels {
    pub fn load(
        belief: Option<&Path>,
        play: Option<&Path>,
        pass: Option<&Path>,
        rules: impl Into<ModelRules>,
    ) -> Result<Self, String> {
        let rules = rules.into();
        fn read<T>(
            path: Option<&Path>,
            name: &str,
            manifest: &mut String,
            decode: impl FnOnce(&[u8]) -> Result<T, String>,
        ) -> Result<Option<Arc<T>>, String> {
            let Some(path) = path else { return Ok(None) };
            let bytes =
                std::fs::read(path).map_err(|e| format!("{name} {}: {e}", path.display()))?;
            let model = decode(&bytes).map_err(|e| format!("{name} {}: {e}", path.display()))?;
            use std::fmt::Write;
            write!(manifest, "{name}=").unwrap();
            for b in sha256(&bytes) {
                write!(manifest, "{b:02x}").unwrap();
            }
            Ok(Some(Arc::new(model)))
        }
        let mut checkpoint_id = String::new();
        let compat = |model_rules: ModelRules| -> bool {
            model_rules == rules
                || (rules == ModelRules::PlayOk75Wta && model_rules == ModelRules::PlayOk75Pairwise)
        };
        let belief = read(belief, "belief", &mut checkpoint_id, |bytes| {
            let net = IhbnModel::from_bytes(bytes).map_err(|e| e.to_string())?;
            let mr = ModelRules::from_u32(net.rules_id)
                .ok_or_else(|| format!("unknown belief rules_id {}", net.rules_id))?;
            if !compat(mr) {
                return Err("belief model rules mismatch".into());
            }
            net.validate_belief().map_err(|e| e.to_string())?;
            Ok(net)
        })?;
        let play = read(play, "play", &mut checkpoint_id, |bytes| {
            let net = PlayPolicyValueNet::from_ihbn_bytes(bytes)?;
            if !compat(net.rules) {
                return Err("play model rules mismatch".into());
            }
            Ok(net)
        })?;
        let pass = read(pass, "pass", &mut checkpoint_id, |bytes| {
            let net = PassRankerNet::from_ihbn_bytes(bytes)?;
            if !compat(net.rules) {
                return Err("pass model rules mismatch".into());
            }
            Ok(net)
        })?;
        Ok(Self {
            belief,
            play,
            pass,
            checkpoint_id,
        })
    }

    fn for_generator(cfg: &GenConfig) -> Result<Self, String> {
        Self::load(
            cfg.belief_model.as_deref(),
            cfg.play_model.as_deref(),
            cfg.pass_model.as_deref(),
            ModelRules::from_u32(cfg.rules.id).ok_or("unknown dataset rules")?,
        )
    }

    #[cfg(feature = "native")]
    fn teacher_digest(&self, cfg: &GenConfig) -> [u8; 16] {
        let teacher = format!("{}{}", cfg.teacher, self.checkpoint_id);
        teacher_digest(&teacher, cfg.generation, cfg.rules.id)
    }
}

enum Continuation {
    Gen8(HeuristicBot),
    GmFast(GrandmasterBot),
    Neural(Arc<PlayPolicyValueNet>),
    GmWta(Arc<PlayPolicyValueNet>, HeuristicBot),
}

impl Continuation {
    fn from_teacher(teacher: &str, models: &NeuralModels) -> Self {
        match teacher.trim().to_ascii_lowercase().as_str() {
            "gm-wta" => models
                .play
                .clone()
                .map(|net| Self::GmWta(net, HeuristicBot::gen8()))
                .unwrap_or_else(|| Self::Gen8(HeuristicBot::gen8())),
            "neural" => models
                .play
                .clone()
                .map(Self::Neural)
                .unwrap_or_else(|| Self::Gen8(HeuristicBot::gen8())),
            "gm-fast" | "gm_fast" | "gmfast" => {
                Continuation::GmFast(GrandmasterBot::with_search_weights(
                    "gm-fast",
                    HeuristicWeights::default(),
                    SearchWeights::default(),
                    PimcConfig::fast(),
                ))
            }
            // "wave1" (frozen Wave 1 rollout at gen 0) and "gen8" both map
            // to the frozen gen8 heuristic continuation (§4.2).
            _ => Continuation::Gen8(HeuristicBot::gen8()),
        }
    }
    fn choose(&self, state: &HandState, seat: usize, focal: usize, seed: u64) -> Card {
        match self {
            Self::GmWta(net, heur) => {
                let view = state.view_for(seat);
                let legal = view.legal_moves();
                if legal.len() == 1 {
                    return legal.first().unwrap();
                }
                // Match v10 production Rust PIMC rollouts (`full_neural_opp_rollout`):
                // focal always uses neural argmax; opponents use 100% neural argmax
                // unless an active moon run is underway (50/50 neural/Gen8 defense).
                let scorers = state.hand_points.iter().filter(|&&p| p > 0).count();
                let max_pts = state.hand_points.iter().copied().max().unwrap_or(0);
                let moon_alert = scorers == 1 && max_pts >= 8;
                let use_neural = seat == focal || !moon_alert || (((seed ^ seat as u64) & 1) == 0);
                if use_neural {
                    let obs = rollout_observation(&view, net.rules);
                    Card(net.best_legal_card(&obs).unwrap() as u8)
                } else {
                    heur.choose_play_from_state(state, seat)
                }
            }
            Self::Neural(net) => {
                let view = state.view_for(seat);
                let legal = view.legal_moves();
                if legal.len() == 1 {
                    return legal.first().unwrap();
                }
                let obs = rollout_observation(&view, net.rules);
                let policy = net.policy_only(&obs);
                if seat == focal {
                    return Card(policy.best_card.unwrap() as u8);
                }
                // Same uniform for the same world, actor and public ordinal across candidates.
                let mut u = rng_for(seed, played_count(state) as u64, seat as u64).r#gen::<f32>();
                for card in legal.iter() {
                    u -= policy.probs[card.index()];
                    if u <= 0. {
                        return card;
                    }
                }
                legal.iter().last().unwrap()
            }
            Continuation::Gen8(bot) => bot.choose_play_from_state(state, seat),
            Continuation::GmFast(bot) => bot.choose_play(&state.view_for(seat)),
        }
    }
}

#[inline]
pub fn u01_focal(
    match_scores: [i16; 4],
    raw_points: [u8; 4],
    target: u16,
    objective: MatchObjective,
    allow_moon: bool,
    range: f32,
    focal: usize,
) -> f32 {
    let u =
        hand_outcome_utility_with_rules(match_scores, raw_points, target, objective, allow_moon);
    (u[focal] / range).clamp(0.0, 1.0)
}

fn cards_left(state: &HandState) -> u32 {
    state.hands.iter().map(|h| h.len()).sum::<u32>() + state.trick_len as u32
}

/// Roll out `state` (already containing the candidate play, if any) to the
/// end of the hand with the frozen continuation, using one DD-leaf attempt
/// under the shared cap when `cards_left <= 24`. Returns focal U01.
/// This is a fresh equal-world rollout - never a PIMC racer survivor value.
fn rollout_u01(
    state: &HandState,
    cont: &Continuation,
    focal: usize,
    rules: RulesConfig,
    seed: u64,
) -> f32 {
    let mut st = *state;
    let mut dd_tried = false;
    while !st.is_finished() {
        if !dd_tried && st.trick_len == 0 && cards_left(&st) <= DD_CARDS_LEFT {
            dd_tried = true;
            let eg = crate::search::endgame::EndgameState::from_determinized(
                &st.view_for(focal),
                st.hands,
            );
            // Clear the thread-local TT so exact-vs-fallback does not depend
            // on TT warmth (worker/thread history): bit-identical labels
            // for workers=1 vs workers=4.
            let solved = crate::search::endgame::with_thread_local_solver(DD_NODE_LIMIT, |s| {
                s.clear();
                s.solve_value_fast(&eg, DD_NODE_LIMIT)
            });
            if let Some(vals) = solved {
                return (vals[focal] / rules.utility_range).clamp(0.0, 1.0);
            }
        }
        let p = st.current_player();
        let card = cont.choose(&st, p, focal, seed);
        st.play_card(card);
    }
    u01_focal(
        st.match_scores,
        st.hand_points,
        st.target_score,
        st.objective,
        st.allow_moon_minus_26,
        rules.utility_range,
        focal,
    )
}

/// Finish a hand with the frozen value continuation; return raw points, hearts per absolute
/// seat and absolute queen captor (derived from completed tricks).
fn finish_value(
    state: &HandState,
    cont: &Continuation,
    focal: usize,
    seed: u64,
) -> ([u8; 4], [u8; 4], usize) {
    let mut st = *state;
    while !st.is_finished() {
        let p = st.current_player();
        let card = cont.choose(&st, p, focal, seed);
        st.play_card(card);
    }
    let mut hearts = [0u8; 4];
    let mut queen_captor = 0usize;
    for t in st.history[..st.history_len as usize].iter() {
        let w = t.winner as usize;
        for c in t.cards.iter() {
            if c.is_heart() {
                hearts[w] += 1;
            }
            if c.is_queen_spades() {
                queen_captor = w;
            }
        }
    }
    (st.hand_points, hearts, queen_captor)
}

fn sample_posterior_worlds(
    view: &PlayerView,
    belief: Option<&IhbnModel>,
    n: usize,
    rng: &mut SmallRng,
) -> Vec<SampledWorld> {
    if let Some(net) = belief {
        // A failed preparation consumes no draws from the labeling stream.
        if let Some(prepared) = ModelRules::from_u32(net.rules_id)
            .and_then(|rules| PreparedBelief::prepare_with_model(view, net, rules).ok())
        {
            return prepared.sample_worlds_stratified(n, rng);
        }
    }
    sample_worlds_with_weights(view, n, &SearchWeights::default(), rng)
}

/// Simultaneous passes have no public opening leader or pass memories. Pre-pass
/// opponent hands are dealt uniformly at random; never feed OOD phase-0 states
/// into the play-phase `BeliefNet`.
fn prepass_worlds(
    view: PassView,
    _rules: ModelRules,
    _belief: Option<&IhbnModel>,
    n: usize,
    rng: &mut SmallRng,
) -> Vec<SampledWorld> {
    let unseen = CardSet::FULL.difference(view.hand);
    let mut hands = [CardSet::EMPTY; 4];
    hands[view.seat] = view.hand;
    // Uniform pre-pass deals matching true Deal::random distribution.
    (0..n)
        .map(|_| {
            let mut deck = unseen.to_vec();
            // Use usize draws as in the original Fisher-Yates implementation.
            for k in (1..deck.len()).rev() {
                deck.swap(k, rng.gen_range(0..=k));
            }
            let mut cards = deck.chunks_exact(13);
            for (s, hand) in hands.iter_mut().enumerate() {
                if s != view.seat {
                    *hand = CardSet(
                        cards
                            .next()
                            .unwrap()
                            .iter()
                            .fold(0, |bits, c| bits | c.bit()),
                    );
                }
            }
            SampledWorld { hands, weight: 1. }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Self-play traces with diverse Wave 1 opponents (§4.2 belief rows)
// ---------------------------------------------------------------------------

fn make_bots(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Box<dyn Bot>> {
    if cfg.teacher.eq_ignore_ascii_case("gm-wta") {
        let mut bots: Vec<Box<dyn Bot>> = Vec::with_capacity(4);
        let mut pcfg = PimcConfig::fast();
        pcfg.enable_v10_search();
        for i in 0..4 {
            let mut gm = GrandmasterBot::with_search_weights(
                if i == 0 { "gm-wta-0" } else { "gm-wta" },
                HeuristicWeights::gen8_champion(),
                SearchWeights::v4_champion(),
                pcfg.clone(),
            );
            gm = gm.with_neural_models(
                models.belief.clone(),
                models.play.clone(),
                models.pass.clone(),
            );
            bots.push(Box::new(gm));
        }
        return bots;
    }
    let mut gm = GrandmasterBot::new("gm-fast", HeuristicWeights::default(), PimcConfig::fast());
    if cfg.teacher.eq_ignore_ascii_case("neural") {
        gm = gm.with_neural_models(
            models.belief.clone(),
            models.play.clone(),
            models.pass.clone(),
        );
    }
    let pool: Vec<Box<dyn Bot>> = vec![
        Box::new(HeuristicBot::gen8()),
        Box::new(HeuristicBot::gen7()),
        Box::new(HeuristicBot::gen6()),
        Box::new(gm),
    ];
    let rot = (game_id % 4) as usize;
    let mut v = pool;
    v.rotate_left(rot);
    v
}

struct Trace {
    snapshots: Vec<(HandState, usize)>, // (state before play, player to act)
}

fn prepass_state(cfg: &GenConfig, game_id: u64) -> HandState {
    let mut rng = rng_for(cfg.run_seed, game_id, STREAM_DEAL);
    let deal = Deal::random(&mut rng);
    let scores = if cfg.teacher.eq_ignore_ascii_case("gm-wta") {
        let tgt = cfg.rules.target as i16;
        // 20% opening hand [0,0,0,0]; 80% realistic mid/late match boards in [0, tgt-1].
        if rng.gen_range(0..5u8) == 0 {
            [0i16; 4]
        } else {
            let hands_played = rng.gen_range(1..=6i16);
            let mut s = [0i16; 4];
            for _ in 0..hands_played {
                // Distribute ~26 points per prior hand randomly across seats.
                let q_seat = rng.gen_range(0..4usize);
                s[q_seat] += 13;
                for _ in 0..13 {
                    s[rng.gen_range(0..4usize)] += 1;
                }
                if s.iter().any(|&v| v >= tgt) {
                    // Undo last hand so board stays live (< tgt).
                    let max_v = *s.iter().max().unwrap();
                    let shift = max_v - (tgt - 1);
                    for v in s.iter_mut() {
                        *v = (*v - shift).max(0);
                    }
                    break;
                }
            }
            s
        }
    } else {
        [0i16; 4]
    };
    HandState::new_with_objective(
        deal,
        PassDirection::from_hand_index(game_id as usize),
        scores,
        cfg.rules.target,
        cfg.rules.objective,
        cfg.rules.allow_moon_minus_26,
    )
}

fn simulate_trace(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Trace {
    let mut state = prepass_state(cfg, game_id);
    let bots = make_bots(cfg, models, game_id);
    if state.pass_dir != PassDirection::Hold {
        let mut passes = [[Card::TWO_CLUBS; 3]; 4];
        for p in 0..4 {
            passes[p] = bots[p].choose_pass_for(state.pass_view(p));
        }
        state.apply_passes(passes);
    }
    let mut snapshots = Vec::with_capacity(52);
    while !state.is_finished() {
        let p = state.current_player();
        snapshots.push((state, p));
        let view = state.view_for(p);
        let card = bots[p].choose_play(&view);
        state.play_card(card);
    }
    Trace { snapshots }
}

/// Choose a snapshot by minimum `labeling_hash` among those passing
/// `accept` - a seeded preselection independent of any race outcome.
fn select_snapshot(
    cfg: &GenConfig,
    game_id: u64,
    snapshots: &[(HandState, usize)],
    accept: &dyn Fn(&HandState, usize) -> bool,
) -> Option<usize> {
    let mut best: Option<(u64, usize)> = None;
    for (i, (st, seat)) in snapshots.iter().enumerate() {
        if !accept(st, *seat) {
            continue;
        }
        let ordinal = played_count(st);
        let h = labeling_hash(game_id, 0, *seat as u8, ordinal);
        if best.is_none() || h < best.unwrap().0 {
            best = Some((h, i));
        }
    }
    let (h, idx) = best?;
    // sample-rate gate on the selected hash (normalised to [0,1))
    let u = (h >> 11) as f64 / (1u64 << 53) as f64;
    if cfg.sample_rate < 1.0 && u >= cfg.sample_rate {
        return None;
    }
    Some(idx)
}

#[inline]
fn played_count(state: &HandState) -> u32 {
    state.history_len as u32 * 4 + state.trick_len as u32
}

// ---------------------------------------------------------------------------
// Per-game record generation (pure in (run_seed, game_id): worker invariant)
// ---------------------------------------------------------------------------

pub fn generate_game_records(cfg: &GenConfig, game_id: u64) -> Vec<Vec<u8>> {
    let models = NeuralModels::for_generator(cfg).expect("load teacher models");
    generate_loaded(cfg, &models, game_id)
}

fn generate_loaded(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Vec<u8>> {
    // Cold DD solver per game: gm-fast's internal DD leaf must not depend
    // on this thread's history from other games/workers.
    crate::search::endgame::with_thread_local_solver(0, |s| s.clear());
    match cfg.kind {
        GenKind::Belief => gen_belief(cfg, models, game_id),
        GenKind::Value => gen_value(cfg, models, game_id),
        GenKind::Play => gen_play(cfg, models, game_id),
        GenKind::Pass => gen_pass(cfg, models, game_id),
    }
}

fn obs_input_play(state: &HandState, pov: usize, flags: u8, out: u64, inn: u64) -> ObsInput {
    ObsInput {
        family_id: 0, // filled by caller with game_id
        hand_idx: 0,
        phase: 1,
        pov,
        pass_dir: state.pass_dir,
        flags: flags | ((pov as u8 & 3) << 2), // bits2..3 = rotation (= POV seat)
        out_set: out,
        in_set: inn,
    }
}

fn gen_belief(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Vec<u8>> {
    let trace = simulate_trace(cfg, models, game_id);
    let mut out = Vec::new();
    let mut sel_rng = rng_for(cfg.run_seed, game_id, STREAM_SELECT);
    for (state, pov) in trace.snapshots.iter() {
        if cfg.sample_rate < 1.0 && !sel_rng.gen_bool(cfg.sample_rate) {
            continue;
        }
        let (o, i, f) = full_pass_sets(state, *pov);
        let mut obs = obs_input_play(state, *pov, f, o, i);
        obs.family_id = game_id;
        let mut rec = encode_observation(state, &obs).to_vec();
        // Label: actual remaining opponent bitboards, relative order,
        // including locked cards. Label-only; never in the observation.
        for r in 1..4 {
            let abs = (pov + r) & 3;
            rec.extend_from_slice(&state.hands[abs].0.to_le_bytes());
        }
        debug_assert_eq!(rec.len(), STRIDE_BELIEF as usize);
        out.push(rec);
    }
    out
}

fn gen_value(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Vec<u8>> {
    let trace = simulate_trace(cfg, models, game_id);
    let Some(idx) = select_snapshot(cfg, game_id, &trace.snapshots, &|_, _| true) else {
        return Vec::new();
    };
    let (state, pov) = &trace.snapshots[idx];
    let cont = Continuation::from_teacher(&cfg.teacher, models);
    let (_raw, hearts, queen_captor) = finish_value(
        state,
        &cont,
        *pov,
        seed_for(cfg.run_seed, game_id, STREAM_VALUE),
    );
    let (o, i, f) = full_pass_sets(state, *pov);
    let mut obs = obs_input_play(state, *pov, f, o, i);
    obs.family_id = game_id;
    let mut rec = encode_observation(state, &obs).to_vec();
    for r in 0..4 {
        rec.push(hearts[(pov + r) & 3]);
    }
    rec.push(rel(queen_captor, *pov) as u8);
    rec.extend_from_slice(&[0u8; 3]);
    debug_assert_eq!(rec.len(), STRIDE_VALUE as usize);
    vec![rec]
}

fn gen_play(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Vec<u8>> {
    let trace = simulate_trace(cfg, models, game_id);
    // Preselect: skip forced 1-card moves.
    let Some(idx) = select_snapshot(cfg, game_id, &trace.snapshots, &|st, _| {
        st.legal_moves_for_current().len() > 1
    }) else {
        return Vec::new();
    };
    let (snapshot, focal) = &trace.snapshots[idx];
    let focal = *focal;
    let legal = snapshot.legal_moves_for_current();
    let legal_cards: Vec<Card> = legal.iter().collect();
    if legal_cards.len() <= 1 {
        return Vec::new();
    }
    // Fresh posterior worlds from a fresh stream (NEVER true hidden hands,
    // NEVER the gameplay racer's worlds) - shared by EVERY legal card.
    let n_worlds = cfg.play_worlds();
    let mut world_rng = rng_for(cfg.run_seed, game_id, STREAM_PLAY_WORLD);
    let view = snapshot.view_for(focal);
    let worlds = sample_posterior_worlds(&view, models.belief.as_deref(), n_worlds, &mut world_rng);
    if worlds.is_empty() {
        return Vec::new();
    }
    let cont = Continuation::from_teacher(&cfg.teacher, models);
    let mut sums = [0f64; 52];
    let seed = seed_for(cfg.run_seed, game_id, STREAM_PLAY_WORLD);
    for (i, world) in worlds.iter().enumerate() {
        let base = GrandmasterBot::build_determinized_state(&view, world.hands);
        let rollout_seed = splitmix64(seed ^ i as u64);
        for &card in &legal_cards {
            let mut st = base;
            st.play_card(card);
            sums[card.index()] +=
                f64::from(rollout_u01(&st, &cont, focal, cfg.rules, rollout_seed));
        }
    }
    let means = sums.map(|sum| (sum / worlds.len() as f64) as f32);
    let mut legal_mask = 0u64;
    for c in &legal_cards {
        legal_mask |= c.bit();
    }
    // Opponent pass-memory dropout on the recorded observation only; the
    // teacher target above is the full-view target.
    let mut drop_rng = rng_for(cfg.run_seed, game_id, STREAM_DROPOUT);
    let (o, i, f) = dropout_sets(snapshot, focal, &mut drop_rng);
    let mut obs = obs_input_play(snapshot, focal, f, o, i);
    obs.family_id = game_id;
    let mut rec = encode_observation(snapshot, &obs).to_vec();
    rec.extend_from_slice(&legal_mask.to_le_bytes());
    rec.extend_from_slice(&(worlds.len() as u16).to_le_bytes());
    rec.extend_from_slice(&0u16.to_le_bytes());
    for v in means.iter() {
        rec.extend_from_slice(&v.to_le_bytes());
    }
    rec.extend_from_slice(&[0u8; 4]);
    debug_assert_eq!(rec.len(), STRIDE_PLAY as usize);
    vec![rec]
}

/// All 286 triples in exact lexicographic hand-position order
/// `(i=0..10, j=i+1..11, k=j+1..12)` over the ascending 13-card hand.
pub fn pass_triples(sorted_hand: &[Card; 13]) -> [[Card; 3]; 286] {
    let mut out = [[Card::TWO_CLUBS; 3]; 286];
    let mut n = 0usize;
    for i in 0..11 {
        for j in (i + 1)..12 {
            for k in (j + 1)..13 {
                out[n] = [sorted_hand[i], sorted_hand[j], sorted_hand[k]];
                n += 1;
            }
        }
    }
    debug_assert_eq!(n, 286);
    out
}

fn gen_pass(cfg: &GenConfig, models: &NeuralModels, game_id: u64) -> Vec<Vec<u8>> {
    let pre_pass = prepass_state(cfg, game_id);
    if pre_pass.pass_dir == PassDirection::Hold {
        return Vec::new();
    }
    let focal = (game_id % 4) as usize;
    // sample-rate gate by seeded hash of the pre-pass state
    let h = labeling_hash(game_id, 0, focal as u8, 0);
    let u = (h >> 11) as f64 / (1u64 << 53) as f64;
    if cfg.sample_rate < 1.0 && u >= cfg.sample_rate {
        return Vec::new();
    }
    let our_hand = pre_pass.hands[focal];
    let mut hand_cards: Vec<Card> = our_hand.iter().collect();
    hand_cards.sort_by_key(|c| c.0);
    let mut sorted = [Card::TWO_CLUBS; 13];
    sorted.copy_from_slice(&hand_cards);
    let triples = pass_triples(&sorted);

    // Every candidate faces the same sampled hands and simultaneous opponent passes.
    let n_worlds = cfg.pass_worlds();
    let mut rng = rng_for(cfg.run_seed, game_id, STREAM_PASS_WORLD);
    let cont = Continuation::from_teacher(&cfg.teacher, models);
    let opp_bot = HeuristicBot::gen8();
    let is_gm_wta = cfg.teacher.eq_ignore_ascii_case("gm-wta");
    let pass_net = models
        .pass
        .as_deref()
        .filter(|_| is_gm_wta || cfg.teacher.eq_ignore_ascii_case("neural"));
    let mut sums = [0f64; 286];
    let view = pre_pass.pass_view(focal);
    let rules = ModelRules::from_u32(cfg.rules.id).unwrap();
    let worlds = prepass_worlds(view, rules, models.belief.as_deref(), n_worlds, &mut rng);
    let seed = seed_for(cfg.run_seed, game_id, STREAM_PASS_WORLD);
    for (i, world) in worlds.iter().enumerate() {
        let rollout_seed = splitmix64(seed ^ i as u64);
        let world_hands = world.hands;
        let mut opp_passes = [[Card::TWO_CLUBS; 3]; 4];
        for seat in (0..4).filter(|&s| s != focal) {
            let use_net = pass_net.is_some() && (!is_gm_wta || (((i + seat) & 1) == 0));
            opp_passes[seat] = if use_net {
                let net = pass_net.unwrap();
                net.score_all(&CanonicalObs::from_pass_hand(
                    seat,
                    world_hands[seat],
                    view.pass_dir,
                    view.match_scores,
                    view.target_score,
                    net.rules,
                ))
                .best_cards
                .map(Card)
            } else {
                opp_bot.choose_pass_for(PassView {
                    seat,
                    hand: world_hands[seat],
                    ..view
                })
            };
        }
        let base = HandState::new_with_objective(
            Deal { hands: world_hands },
            view.pass_dir,
            view.match_scores,
            view.target_score,
            view.objective,
            view.allow_moon_minus_26,
        );
        for (ti, triple) in triples.iter().enumerate() {
            let mut passes = opp_passes;
            passes[focal] = *triple;
            let mut st = base;
            st.apply_passes(passes);
            sums[ti] += rollout_u01(&st, &cont, focal, cfg.rules, rollout_seed) as f64;
        }
    }
    let means: Vec<f32> = sums
        .iter()
        .map(|s| (s / n_worlds.max(1) as f64) as f32)
        .collect();
    let obs = ObsInput {
        family_id: game_id,
        hand_idx: 0,
        phase: 0,
        pov: focal,
        pass_dir: pre_pass.pass_dir,
        flags: ((focal as u8 & 3) << 2), // both pass sets unknown pre-pass
        out_set: 0,
        in_set: 0,
    };
    let mut rec = encode_observation(&pre_pass, &obs).to_vec();
    rec.extend_from_slice(&(n_worlds as u16).to_le_bytes());
    rec.extend_from_slice(&0u16.to_le_bytes());
    for v in &means {
        rec.extend_from_slice(&v.to_le_bytes());
    }
    rec.extend_from_slice(&[0u8; 4]);
    debug_assert_eq!(rec.len(), STRIDE_PASS as usize);
    vec![rec]
}

// ---------------------------------------------------------------------------
// Shard writer (native): Rayon workers, unique .tmp shard, flush + rename
// ---------------------------------------------------------------------------

#[cfg(feature = "native")]
pub struct GenSummary {
    pub records: u64,
    pub shards: Vec<std::path::PathBuf>,
    pub elapsed_secs: f64,
    pub records_per_sec: f64,
    pub cpu_hours: f64,
}

#[cfg(feature = "native")]
pub fn write_shard(
    out_dir: &std::path::Path,
    cfg: &GenConfig,
    payload: &[u8],
    records: u64,
    worker_idx: usize,
    first: u64,
    last: u64,
) -> std::io::Result<Option<std::path::PathBuf>> {
    let models = NeuralModels::for_generator(cfg).map_err(std::io::Error::other)?;
    write_shard_with_digest(
        out_dir,
        cfg,
        models.teacher_digest(cfg),
        payload,
        records,
        worker_idx,
        first,
        last,
    )
}

#[cfg(feature = "native")]
fn write_shard_with_digest(
    out_dir: &std::path::Path,
    cfg: &GenConfig,
    digest: [u8; 16],
    payload: &[u8],
    records: u64,
    worker_idx: usize,
    first: u64,
    last: u64,
) -> std::io::Result<Option<std::path::PathBuf>> {
    if records == 0 {
        return Ok(None);
    }
    std::fs::create_dir_all(out_dir)?;
    let crc = crc32_ieee(payload);
    let header = build_header(
        cfg.kind,
        cfg.rules.id,
        cfg.generation,
        records,
        cfg.run_seed,
        digest,
        crc,
    );
    let name = format!(
        "{}-g{}-games{:06}-{:06}-seed{}-w{:02}",
        cfg.kind.as_str(),
        cfg.generation,
        first,
        last,
        cfg.run_seed,
        worker_idx
    );
    let tmp = out_dir.join(format!("{name}.tmp"));
    let fin = out_dir.join(format!("{name}.bin"));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&header)?;
        f.write_all(payload)?;
        f.flush()?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &fin)?;
    Ok(Some(fin))
}

#[cfg(feature = "native")]
pub fn run_gen_data(cfg: &GenConfig) -> std::io::Result<GenSummary> {
    use rayon::prelude::*;
    let models = NeuralModels::for_generator(cfg).map_err(std::io::Error::other)?;
    let start = std::time::Instant::now();
    let workers = cfg.workers.max(1);
    // Partition global game IDs into `workers` contiguous unique ranges.
    let total = cfg.games;
    let mut chunks: Vec<Vec<u64>> = vec![Vec::new(); workers];
    for i in 0..total {
        let w = ((i as u128 * workers as u128) / total.max(1) as u128) as usize;
        chunks[w.min(workers - 1)].push(cfg.first_game + i);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("rayon thread pool");
    let results: Vec<(u64, Option<std::path::PathBuf>)> = pool.install(|| {
        chunks
            .par_iter()
            .enumerate()
            .map(|(wi, chunk)| {
                let mut payload = Vec::new();
                let mut records = 0u64;
                for &gid in chunk {
                    for rec in generate_loaded(cfg, &models, gid) {
                        payload.extend_from_slice(&rec);
                        records += 1;
                    }
                }
                let (first, last) = match (chunk.first(), chunk.last()) {
                    (Some(&f), Some(&l)) => (f, l),
                    _ => (cfg.first_game, cfg.first_game),
                };
                let path = write_shard_with_digest(
                    &cfg.out_dir,
                    cfg,
                    models.teacher_digest(cfg),
                    &payload,
                    records,
                    wi,
                    first,
                    last,
                )
                .expect("write shard");
                (records, path)
            })
            .collect()
    });
    let elapsed = start.elapsed().as_secs_f64();
    let records: u64 = results.iter().map(|(n, _)| *n).sum();
    let shards: Vec<_> = results.into_iter().filter_map(|(_, p)| p).collect();
    Ok(GenSummary {
        records,
        shards: shards.clone(),
        elapsed_secs: elapsed,
        records_per_sec: if elapsed > 0.0 {
            records as f64 / elapsed
        } else {
            0.0
        },
        cpu_hours: elapsed * workers as f64 / 3600.0,
    })
}

/// Deterministic in-memory generation over explicit game IDs, sorted by
/// game_id then record order (used by worker-invariance tests).
pub fn generate_records_for_games(cfg: &GenConfig, game_ids: &[u64]) -> Vec<(u64, Vec<u8>)> {
    let mut out = Vec::new();
    let models = NeuralModels::for_generator(cfg).expect("load teacher models");
    for &gid in game_ids {
        for rec in generate_loaded(cfg, &models, gid) {
            out.push((gid, rec));
        }
    }
    out
}

// Re-export for validator reuse.
pub fn legal_mask_for(state: &HandState) -> u64 {
    let p = state.current_player();
    crate::core::rules::legal_moves_with_profile(
        state.hands[p],
        state.lead_suit(),
        state.trick_idx,
        state.hearts_broken,
        state.qs_breaks_hearts,
    )
    .0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(kind: GenKind) -> GenConfig {
        GenConfig {
            kind,
            generation: 0,
            first_game: 0,
            games: 1,
            run_seed: 42,
            teacher: "gen8".to_string(),
            belief_model: None,
            play_model: None,
            pass_model: None,
            rules: RulesConfig::parse("cardgames100").unwrap(),
            workers: 1,
            out_dir: std::path::PathBuf::from("/tmp"),
            worlds_override: Some(4),
            sample_rate: 1.0,
        }
    }

    #[test]
    fn stride_sizes_exact() {
        assert_eq!(GenKind::Belief.stride(), 152);
        assert_eq!(GenKind::Value.stride(), 136);
        assert_eq!(GenKind::Play.stride(), 352);
        assert_eq!(GenKind::Pass.stride(), 1280);
        assert_eq!(STRIDE_BELIEF, OBS_LEN as u32 + 24);
        assert_eq!(STRIDE_VALUE, OBS_LEN as u32 + 8);
        assert_eq!(STRIDE_PLAY, OBS_LEN as u32 + 8 + 2 + 2 + 52 * 4 + 4);
        assert_eq!(STRIDE_PASS, OBS_LEN as u32 + 4 + 286 * 4 + 4);
        assert_eq!(HEADER_LEN, 64);
    }

    #[test]
    fn crc32_ieee_known_vector() {
        // CRC-32/ISO-HDLC of "123456789" is 0xCBF43926.
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0);
    }

    #[test]
    fn header_layout_exact() {
        let d = teacher_digest("gen8", 0, 1);
        let h = build_header(GenKind::Play, 1, 7, 3, 99, d, 0xDEAD_BEEF);
        assert_eq!(&h[0..4], b"IHDS");
        assert_eq!(u16::from_le_bytes(h[4..6].try_into().unwrap()), 1);
        assert_eq!(h[6], KIND_PLAY);
        assert_eq!(h[7], 1);
        assert_eq!(
            u32::from_le_bytes(h[8..12].try_into().unwrap()),
            0x0005_0001
        );
        assert_eq!(u32::from_le_bytes(h[16..20].try_into().unwrap()), 352);
        assert_eq!(
            u32::from_le_bytes(h[56..60].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(u32::from_le_bytes(h[60..64].try_into().unwrap()), 0);
    }

    #[test]
    fn seed_worker_invariance() {
        for s in 0..8u64 {
            assert_eq!(seed_for(7, 3, s), seed_for(7, 3, s));
        }
        assert_ne!(seed_for(7, 3, 0), seed_for(7, 4, 0));
        assert_ne!(seed_for(7, 3, 0), seed_for(7, 3, 1));
    }

    #[test]
    fn pass_triples_286_lexicographic() {
        let hand: Vec<Card> = (0..13u8).map(Card).collect();
        let mut sorted = [Card::TWO_CLUBS; 13];
        sorted.copy_from_slice(&hand);
        let t = pass_triples(&sorted);
        assert_eq!(t.len(), 286);
        assert_eq!(t[0], [Card(0), Card(1), Card(2)]);
        assert_eq!(t[1], [Card(0), Card(1), Card(3)]);
        assert_eq!(t[285], [Card(10), Card(11), Card(12)]);
        // All unique.
        let mut seen = std::collections::HashSet::new();
        for tr in t.iter() {
            assert!(seen.insert([tr[0].0, tr[1].0, tr[2].0]));
        }
        assert_eq!(seen.len(), 286);
    }

    #[test]
    fn zero_hidden_hand_leakage() {
        // Changing opponent hands must not change the 128-byte observation.
        let trace = simulate_trace(&cfg(GenKind::Belief), &NeuralModels::default(), 0);
        let (state, pov) = &trace.snapshots[10];
        let (o, i, f) = full_pass_sets(state, *pov);
        let mut obs = obs_input_play(state, *pov, f, o, i);
        obs.family_id = 0;
        let before = encode_observation(state, &obs);
        let mut mutated = *state;
        for p in 0..4 {
            if p != *pov {
                mutated.hands[p] = CardSet(crate::core::FULL_DECK_BITS & !state.hands[*pov].0);
                // keep sizes plausible is irrelevant: encoder must not read them
                mutated.hands[p] = CardSet(mutated.hands[p].0 & 0x1FFF);
            }
        }
        let after = encode_observation(&mutated, &obs);
        assert_eq!(before, after);
        // Own hand is present exactly at 40..48.
        assert_eq!(
            u64::from_le_bytes(before[40..48].try_into().unwrap()),
            state.hands[*pov].0
        );
    }

    #[test]
    fn dataset_profile_ids_separate_wta_from_archived_pairwise() {
        let live = RulesConfig::parse("playok75").unwrap();
        let previous = RulesConfig::parse("playok75_pairwise").unwrap();
        assert_eq!((live.id, live.objective, live.allow_moon_minus_26), (3, MatchObjective::PlayOkSharedFirst, true));
        assert_eq!((previous.id, previous.objective), (2, MatchObjective::PlayOkPairwise));
        assert_ne!(teacher_digest("gm", 1, live.id), teacher_digest("gm", 1, previous.id));
    }

    #[test]
    fn neural_label_worlds_exclude_private_deal_and_pass_history() {
        let rules = ModelRules::PlayOk75Pairwise;
        let net = IhbnModel::load_for(
            include_bytes!("../tests/fixtures/v5_belief_golden.ihbn"),
            rules,
        )
        .unwrap();
        let mut rng = rng_for(4, 1, STREAM_DEAL);
        let deal = Deal::random(&mut rng);
        let mut state = HandState::new_with_objective(
            deal,
            PassDirection::Left,
            [0; 4],
            75,
            rules.objective(),
            true,
        );
        let pov = (state.trick_leader + 1) % 4;
        let mut other = state;
        let first = state.trick_leader;
        let second = (pov + 1) % 4;
        other.hands.swap(first, second);
        other.trick_leader = second;
        let pre = |s: &HandState| {
            prepass_worlds(
                s.pass_view(pov),
                rules,
                Some(&net),
                4,
                &mut rng_for(4, 1, STREAM_PASS_WORLD),
            )
            .into_iter()
            .map(|w| w.hands)
            .collect::<Vec<_>>()
        };
        assert_eq!(pre(&state), pre(&other));

        let passes = std::array::from_fn(|p| {
            state.hands[p]
                .iter()
                .take(3)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        });
        state.apply_passes(passes);
        let mut other = state;
        other.hands.swap(first, second);
        other.passed.swap(first, second);
        other.received.swap(first, second);
        other.initial_hands.swap(first, second);
        let sample = |s: &HandState| {
            sample_posterior_worlds(
                &s.view_for(pov),
                Some(&net),
                2,
                &mut rng_for(4, 1, STREAM_PLAY_WORLD),
            )
        };
        let expected = PreparedBelief::prepare_with_model(&state.view_for(pov), &net, rules)
            .unwrap()
            .sample_worlds_stratified(2, &mut rng_for(4, 1, STREAM_PLAY_WORLD));
        for ((a, b), direct) in sample(&state).iter().zip(sample(&other)).zip(expected) {
            assert_eq!(a.hands, direct.hands);
            assert_eq!(a.hands, b.hands);
            let view = state.view_for(pov);
            let st = GrandmasterBot::build_determinized_state(&view, a.hands);
            for opp in (0..4).filter(|&s| s != pov) {
                assert_eq!(
                    st.passed[opp],
                    if view.received_from == Some(opp) {
                        view.received
                    } else {
                        CardSet::EMPTY
                    }
                );
                assert_eq!(
                    st.received[opp],
                    if view.passed_to == Some(opp) {
                        view.passed_out
                    } else {
                        CardSet::EMPTY
                    }
                );
            }
        }

        let mut inconsistent = state.view_for(pov);
        inconsistent.hand_points[0] = 1; // No trick has been played.
        assert!(PreparedBelief::prepare_with_model(&inconsistent, &net, rules).is_err());
        let draw = |belief| {
            sample_posterior_worlds(
                &inconsistent,
                belief,
                3,
                &mut rng_for(4, 1, STREAM_PLAY_WORLD),
            )
            .into_iter()
            .map(|world| world.hands)
            .collect::<Vec<_>>()
        };
        assert_eq!(draw(Some(&net)), draw(None));
    }

    #[cfg(feature = "native")]
    #[test]
    fn neural_teacher_play_rows_are_worker_invariant() {
        let mut c = cfg(GenKind::Play);
        c.teacher = "neural".into();
        c.rules = RulesConfig::parse("playok75_pairwise").unwrap();
        c.belief_model = Some(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v5_belief_golden.ihbn"),
        );
        c.games = 2;
        c.worlds_override = Some(1);
        let dir = std::env::temp_dir().join(format!("neural-worker-test-{}", std::process::id()));
        let mut payloads = Vec::new();
        for workers in [1, 2] {
            c.workers = workers;
            c.out_dir = dir.join(workers.to_string());
            let run = run_gen_data(&c).unwrap();
            assert_eq!(run.records, 2);
            let mut bytes = Vec::new();
            for shard in run.shards {
                bytes.extend_from_slice(&std::fs::read(shard).unwrap()[HEADER_LEN..]);
            }
            payloads.push(bytes);
        }
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(payloads[0], payloads[1]);
    }

    #[test]
    fn dropout_flags_cover_masks_and_clear_sets() {
        let trace = simulate_trace(&cfg(GenKind::Play), &NeuralModels::default(), 1);
        // Find a non-hold snapshot.
        let (state, pov) = trace
            .snapshots
            .iter()
            .find(|(s, _)| s.pass_dir != PassDirection::Hold)
            .map(|(s, p)| (s.clone(), *p))
            .unwrap();
        let (full_out, full_in, _) = full_pass_sets(&state, pov);
        let mut seen_masks = std::collections::HashSet::new();
        for seed in 0..200u64 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let (o, i, f) = dropout_sets(&state, pov, &mut rng);
            assert!(f <= 3);
            if f & 1 == 0 {
                assert_eq!(o, 0);
            } else {
                assert_eq!(o, full_out);
            }
            if f & 2 == 0 {
                assert_eq!(i, 0);
            } else {
                assert_eq!(i, full_in);
            }
            seen_masks.insert(f);
        }
        assert!(seen_masks.len() >= 2, "dropout should vary");
    }

    #[test]
    fn worker_invariance_records_identical() {
        for kind in [
            GenKind::Belief,
            GenKind::Value,
            GenKind::Play,
            GenKind::Pass,
        ] {
            let c = cfg(kind);
            let games = [0u64, 1, 2];
            // "workers=1": sequential in order. "workers=4": partition into
            // 4 chunks then reassemble sorted by game_id - must be identical.
            let sequential = generate_records_for_games(&c, &games);
            let mut chunks: Vec<Vec<(u64, Vec<u8>)>> = vec![Vec::new(); 4];
            for (idx, &g) in games.iter().enumerate() {
                chunks[idx % 4].extend(generate_records_for_games(&c, &[g]));
            }
            let mut parallel: Vec<(u64, Vec<u8>)> = chunks.into_iter().flatten().collect();
            parallel.sort_by_key(|(g, _)| *g);
            assert_eq!(sequential.len(), parallel.len(), "kind {kind:?}");
            for ((g1, r1), (g2, r2)) in sequential.iter().zip(parallel.iter()) {
                assert_eq!(g1, g2);
                assert_eq!(r1, r2, "kind {kind:?} game {g1} records differ");
            }
            for (_, rec) in &sequential {
                assert_eq!(rec.len(), kind.stride() as usize);
            }
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn end_to_end_all_kinds_write_and_crc() {
        for kind in [
            GenKind::Belief,
            GenKind::Value,
            GenKind::Play,
            GenKind::Pass,
        ] {
            let dir = std::env::temp_dir().join(format!(
                "ihds-test-{}-{}",
                kind.as_str(),
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let mut c = cfg(kind);
            c.out_dir = dir.clone();
            c.games = 2;
            c.workers = 2;
            let summary = run_gen_data(&c).unwrap();
            assert!(summary.records > 0, "kind {kind:?} produced no records");
            assert!(!summary.shards.is_empty());
            for shard in &summary.shards {
                let bytes = std::fs::read(shard).unwrap();
                assert!(bytes.len() >= HEADER_LEN);
                assert_eq!(&bytes[0..4], b"IHDS");
                let stride = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
                assert_eq!(stride, kind.stride());
                let records = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
                assert_eq!(bytes.len(), HEADER_LEN + records as usize * stride as usize);
                let crc_stored = u32::from_le_bytes(bytes[56..60].try_into().unwrap());
                assert_eq!(crc_stored, crc32_ieee(&bytes[HEADER_LEN..]));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
