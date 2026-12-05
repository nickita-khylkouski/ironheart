//! Wave 2B · Play policy + factored 144-component / 4-moon value NNUE and the
//! 286-pass neural ranker (V5 spec §2, §3, §1.1, §1.4, §6).
//!
//! Wave 2 ABI unification: this module no longer carries a private copy of
//! the canonical observation encoder, sparse-bag layout, `.ihbn` loader or
//! rules-id handling. All of those come from the single canonical source
//! `crate::ml::obs` / `crate::ml::ihbn` (Wave 2A), so `nnue.rs`,
//! `neural_belief.rs`, `obs.rs` and `ml/obs.py` agree field-for-field:
//!
//! * Sparse bag rows come from `sparse_indices_play` / `sparse_indices_pass`
//!   (`PLAY_BAG_ROWS = 14272`, `PASS_BAG_ROWS = 2936`). The old private
//!   `plane * 52 + c` row for plane 5 (`5*52 = 260`) collided with domain
//!   rows `208..572`; the canonical `BIN_PLANE_OFFSETS = [0,52,104,156]`
//!   fixes this.
//! * Rules identity is `ModelRules` (`CardGamesIo100 = 1 -> /100.0`,
//!   `PlayOk75Pairwise = 2 -> /50.0`) via `u01_hand_outcome`. The old
//!   private `RULES_WINNER_TAKE_ALL = 0 / RULES_PLAYOK75 = 1` with a flat
//!   `/100.0` divisor mis-scaled PlayOK pairwise utilities by 2x.
//! * `.ihbn` parsing / INT8 kernels come from `crate::ml::ihbn::IhbnModel`.
//!
//! Seat convention ( §0): network seat `r = (absolute - my_seat) & 3`, relative
//! seat 0 is always the observer. The utility cache is stored in *absolute*
//! seat order and rotated at query time.

use std::sync::Mutex;

use crate::core::card::{Card, CardSet, PassDirection};
use crate::core::rules::MatchObjective;
use crate::core::{Bot, PlayerView};
use crate::ml::ihbn::{
    ARCH_ID_PASS_V3, ARCH_ID_PASS_V4, ARCH_ID_PLAY_V1, ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3,
    ARCH_ID_PLAY_V4, IhbnModel, MODEL_KIND_PASS, MODEL_KIND_PLAY, OP_AFFINE, OP_EMBED_BAG,
    OP_META_U32, crelu, dot_i8, dot4_i8_signed_rhs127, dot4x2_i8_signed_rhs127,
    dot4x4_i8_signed_rhs127, quantize_activation,
};
use crate::ml::obs::{
    CanonicalObs, MAX_PASS_SPARSE_INDICES, MAX_TRICK_REL_SPARSE_INDICES, ModelRules,
    NUM_STUDENT_SCORE_CTX, PASS_BAG_ROWS, PLAY_BAG_ROWS, TRICK_REL_BAG_ROWS,
    build_student_score_ctx, build_student_score_ctx_v13, sparse_indices_pass_buf,
    sparse_indices_play, trick_rel_sparse_indices_buf, u01_hand_outcome,
};
use crate::ml::v4_infer::{UtilityComposeMode, compose_utility_residual};

pub use crate::ml::ihbn::{MODEL_KIND_BELIEF, Model};
/// Re-exported canonical ABI (previous private duplicates were deleted).
pub use crate::ml::obs::{BIN_PLANE_OFFSETS, DOMAIN_OFFSET, GLOBAL_BASE, JOINT_OFFSET, OBS_SCHEMA};

/// Backwards-compatible alias for the play policy+value network.
pub type PlayPolicyValueNet = PlayNet;
/// Type name used by the Wave 2 integration spec for the belief model.
pub type NeuralBeliefNet = IhbnModel;

pub const PLAY_BAG_D: usize = 144;
pub const PASS_BAG_D: usize = 64;
pub const NUM_COMPONENTS: usize = 144; // 4 w * 4 q * 9 k
pub const NUM_VALUE_LOGITS: usize = 149; // 5 + 144
pub const NUM_PLAY_TACTICAL_FEATURES: usize = 24;
pub const NUM_BELIEF_LOGITS: usize = 156; // 52 cards * 3 opponent seats
pub const NUM_TRIPLES: usize = 286;
pub const NUM_PAIRS: usize = 78; // C(13,2)
pub const PAIR_MATRIX_ROWS: usize = 3 * 1326; // 3 dirs * C(52,2)
pub const NUM_KEPT_PROFILE_FEATS: usize = 24;

/// Component index: `((w*4 + q)*9 + k)`.
#[inline(always)]
pub const fn component_index(w: usize, q: usize, k: usize) -> usize {
    (w * 4 + q) * 9 + k
}

/// Pair id for global card ids `i<j`: `j*(j-1)/2 + i`.
#[inline(always)]
pub const fn pair_id(i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    j * (j - 1) / 2 + i
}

/// Pair matrix row: `dir*1326 + pair_id`.
#[inline(always)]
pub const fn pair_row(dir: usize, i: usize, j: usize) -> usize {
    dir * 1326 + pair_id(i, j)
}

// ===========================================================================
// §1.1 · canonical observation (delegates to crate::ml::obs)
// ===========================================================================

/// Helper accessors on the canonical observation (the canonical type itself
/// lives in `crate::ml::obs`; these inherent helpers are provided here for
/// the NNUE policy/pass code paths).
impl CanonicalObs {
    pub fn legal_mask(&self) -> u64 {
        let mut m = 0u64;
        for c in 0..52 {
            if self.cards[c][5] != 0 {
                m |= 1u64 << c;
            }
        }
        m
    }
    pub fn played_count(&self) -> usize {
        self.cards.iter().filter(|c| c[3] != 0).count()
    }
    pub fn hand_cards(&self) -> Vec<u8> {
        (0..52u8)
            .filter(|&c| self.cards[c as usize][0] != 0)
            .collect()
    }
    pub fn phase(&self) -> u8 {
        self.globals[42]
    }
    pub fn pass_dir(&self) -> u8 {
        self.globals[43]
    }
}

/// Canonical rules identity for a view, from its Wave 1 objective.
pub fn rules_id_from_view(view: &PlayerView) -> ModelRules {
    ModelRules::from_match(view.objective, view.allow_moon_minus_26)
}

/// Rules identity inferred from a match target (pre-pass has no objective).
pub fn rules_id_from_target(target_score: u16) -> ModelRules {
    if target_score == ModelRules::PlayOk75Pairwise.target_score() {
        ModelRules::PlayOk75Wta
    } else {
        ModelRules::CardGamesIo100
    }
}

#[inline(always)]
pub fn rules_objective(rules: impl Into<ModelRules>) -> (MatchObjective, bool) {
    let rules = rules.into();
    (rules.objective(), rules.allow_moon_minus_26())
}

/// Encode a `PlayerView` for `view.seat`. `phase`: 0 = pass, 1 = play.
/// Delegates to `crate::ml::obs::CanonicalObs`; `initial_hand` is excluded.
pub fn encode_view(view: &PlayerView, phase: u8) -> CanonicalObs {
    let rules = rules_id_from_view(view);
    if phase == 0 {
        CanonicalObs::from_pass_hand(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
            rules,
        )
    } else {
        CanonicalObs::from_player_view(
            view,
            rules,
            view.pass_dir == PassDirection::Hold || view.passed_out.len() == 3,
            view.pass_dir == PassDirection::Hold || view.received.len() == 3,
        )
    }
}

pub fn encode_view_play(view: &PlayerView) -> CanonicalObs {
    encode_view(view, 1)
}
pub fn encode_view_pass(view: &PlayerView) -> CanonicalObs {
    encode_view(view, 0)
}

/// Pre-pass observation from the `Bot::choose_pass` signature (absolute scores).
pub fn encode_prepass(
    hand: CardSet,
    seat: usize,
    pass_dir: PassDirection,
    match_scores: [i16; 4],
    target_score: u16,
) -> CanonicalObs {
    CanonicalObs::from_pass_hand(
        seat,
        hand,
        pass_dir,
        match_scores,
        target_score,
        rules_id_from_target(target_score),
    )
}

#[inline]
fn softmax_masked_array<const N: usize>(logits: &[f32; N], allowed: &[bool; N]) -> [f32; N] {
    let mut m = f32::NEG_INFINITY;
    for i in 0..N {
        if allowed[i] {
            m = m.max(logits[i]);
        }
    }
    let mut out = [0f32; N];
    if !m.is_finite() {
        return out;
    }
    let mut s = 0f32;
    for i in 0..N {
        if allowed[i] {
            let e = (logits[i] - m).exp();
            out[i] = e;
            s += e;
        }
    }
    if s > 0.0 {
        for v in out.iter_mut() {
            *v /= s;
        }
    }
    out
}

#[allow(dead_code)]
fn logsumexp_masked(logits: &[f32], allowed: &[bool]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            m = m.max(l);
        }
    }
    if !m.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut s = 0f32;
    for (i, &l) in logits.iter().enumerate() {
        if allowed[i] {
            s += (l - m).exp();
        }
    }
    m + s.ln()
}

#[inline(always)]
pub fn quantize_row(x: &[f32]) -> Vec<i32> {
    x.iter()
        .map(|&v| (127.0 * v).round_ties_even().clamp(-127.0, 127.0) as i32)
        .collect()
}

const PLAY_V3_MIN_WIDTH: usize = 16;
const PLAY_V3_MAX_WIDTH: usize = 1024;

fn check_desc_op(
    model: &IhbnModel,
    id: usize,
    op: u8,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<(), String> {
    let d = model
        .descriptor(id)
        .map_err(|e| format!("ihbn: missing {name} descriptor: {e}"))?;
    if d.op != op {
        return Err(format!("ihbn: {name} op {} != expected {op}", d.op));
    }
    if d.rows != rows || d.cols != cols {
        return Err(format!(
            "ihbn: {name} dims {}x{} != expected {rows}x{cols}",
            d.rows, d.cols
        ));
    }
    Ok(())
}

// ===========================================================================
// §2.2 · outcome distribution primitives
// ===========================================================================

/// The 9 fixed heart distributions `p_k` (§2.2 step 4).
pub fn heart_distributions() -> [[f32; 4]; 9] {
    let mut p = [[0f32; 4]; 9];
    p[0] = [0.25, 0.25, 0.25, 0.25];
    for s in 0..4 {
        for j in 0..4 {
            p[1 + s][j] = if j == s { 0.70 } else { 0.10 };
            p[5 + s][j] = if j == s { 0.04 } else { 0.32 };
        }
    }
    p
}

pub fn log_factorial_table() -> [f32; 14] {
    let mut t = [0f32; 14];
    for n in 1..14 {
        t[n] = t[n - 1] + (n as f32).ln();
    }
    t
}

/// Multinomial log-PMF of residual `d` (sum must equal `r`), `-inf` if invalid.
pub fn multinomial_log_pmf(d: [i32; 4], r: u8, p: [f32; 4]) -> f32 {
    let lf = log_factorial_table();
    if r > 13 || d.iter().any(|x| !(0..=13).contains(x)) || d.iter().sum::<i32>() != i32::from(r) {
        return f32::NEG_INFINITY;
    }
    let mut v = lf[r as usize];
    for s in 0..4 {
        v -= lf[d[s] as usize];
        if d[s] > 0 {
            v += (d[s] as f32) * p[s].ln();
        }
    }
    v
}

/// `M[b,q,k]`: probability of a non-moon under `p_k` (§2.2 step 5).
/// A moon needs every heart with seat `q`: possible only if all committed
/// hearts `b` already belong to `q`, with probability `p_k[q]^R`.
pub fn nonmoon_prob(b: [u8; 4], q: usize, r: u8, p: [f32; 4]) -> f32 {
    for s in 0..4 {
        if s != q && b[s] > 0 {
            return 1.0;
        }
    }
    1.0 - p[q].powi(r as i32)
}

/// Publicly derived outcome context (§2.2 steps 2–3), relative seats.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OutcomeContext {
    pub h: [u8; 4],                     // completed-trick hearts by rel seat
    pub queen_completed: Option<usize>, // rel seat, if captured in a completed trick
    pub table_hearts: u8,               // bundled tabled hearts (or ALL uncaptured if final trick)
    pub queen_bundled: bool,            // queen is on the table (or bundled in the final trick)
    pub candidate_w: [bool; 4],         // possible winners of the penalty bundle
    pub is_final_trick: bool,
}

impl OutcomeContext {
    pub fn new(
        h: [u8; 4],
        queen_completed: Option<usize>,
        table_hearts: u8,
        queen_bundled: bool,
        candidate_w: [bool; 4],
        is_final_trick: bool,
    ) -> Self {
        Self {
            h,
            queen_completed,
            table_hearts,
            queen_bundled,
            candidate_w,
            is_final_trick,
        }
    }

    pub fn bundled_b(&self, w: usize) -> [u8; 4] {
        let mut b = self.h;
        b[w] = b[w].saturating_add(self.table_hearts);
        b
    }

    /// Residual hearts still to distribute AFTER bundling: `R = 13 - sum(b)`.
    pub fn residual_r(&self) -> u8 {
        13u8.saturating_sub(self.h.iter().sum::<u8>().saturating_add(self.table_hearts))
    }

    pub fn allowed_q(&self, w: usize, q: usize) -> bool {
        if let Some(qc) = self.queen_completed {
            return q == qc;
        }
        if self.queen_bundled {
            return q == w;
        }
        true
    }

    /// Moon eligibility, computed BEFORE masking normal components (§2.2 step 5):
    /// moon `s` feasible iff some allowed `(w,q=s)` has all committed hearts in
    /// `b_w` belonging to `s` (remaining hearts can then all go to `s`).
    pub fn moon_eligible(&self) -> [bool; 4] {
        let mut out = [false; 4];
        for s in 0..4 {
            for w in 0..4 {
                if !self.candidate_w[w] || !self.allowed_q(w, s) {
                    continue;
                }
                let b = self.bundled_b(w);
                if b.iter().enumerate().all(|(j, &v)| j == s || v == 0) {
                    out[s] = true;
                    break;
                }
            }
        }
        out
    }

    /// If all penalties are awarded (single possible raw outcome), return it.
    pub fn deterministic_raw(&self) -> Option<[u8; 4]> {
        // All penalties awarded: no residual hearts and the queen is captured
        // or bundled with the tabled penalties.
        if self.residual_r() != 0 || (self.queen_completed.is_none() && !self.queen_bundled) {
            return None;
        }
        let r = self.residual_r();
        // possible (b,q) pairs
        let mut seen: Option<([u8; 4], usize)> = None;
        for w in 0..4 {
            if !self.candidate_w[w] {
                continue;
            }
            let b = self.bundled_b(w);
            for q in 0..4 {
                if !self.allowed_q(w, q) {
                    continue;
                }
                // residual hearts can reach this (b,q) iff at least one d for
                // some k has positive support (all p_k > 0, so always possible)
                // and, for the normal branch, the outcome is not excluded by
                // moon-conditioning handled by the caller. The raw pair set:
                match seen {
                    None => seen = Some((b, q)),
                    Some(prev) if prev != (b, q) => return None,
                    _ => {}
                }
            }
        }
        let _ = r;
        seen.map(|(b, q)| {
            let mut raw = b;
            raw[q] += 13;
            raw
        })
    }
}

fn trick_winner(leader: usize, cards: &[Card]) -> usize {
    let lead_suit = cards[0].suit();
    let mut best = leader;
    let mut best_rank = cards[0].rank_u8();
    for (i, &c) in cards.iter().enumerate().skip(1) {
        if c.suit() == lead_suit && c.rank_u8() > best_rank {
            best_rank = c.rank_u8();
            best = (leader + i) & 3;
        }
    }
    best
}

/// Derive the outcome context from a `PlayerView` (relative seats).
pub fn outcome_context_from_view(view: &PlayerView) -> OutcomeContext {
    let seat = view.seat;
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    // h = completed-trick HEARTS only (hand_points also counts the queen's 13).
    let mut h = [0u8; 4];
    let mut queen_completed: Option<usize> = None;
    for t in 0..(view.history_len as usize) {
        let tr = &view.history[t];
        let w = rel(tr.winner as usize);
        h[w] += tr.cards.iter().filter(|c| c.is_heart()).count() as u8;
        if tr.cards.iter().any(|c| c.is_queen_spades()) {
            queen_completed = Some(w);
        }
    }
    let trick_len = view.trick_len as usize;
    let table_slice = &view.trick_cards[..trick_len];
    let mut table_hearts = 0u8;
    let mut table_qs = false;
    for &c in table_slice {
        if c.is_heart() {
            table_hearts += 1;
        }
        if c.is_queen_spades() {
            table_qs = true;
        }
    }
    let is_final = view.trick_idx == 12;
    let mut ctx = build_context(
        h,
        queen_completed,
        table_hearts,
        table_qs,
        trick_len,
        view.trick_leader,
        seat,
        is_final,
    );
    // precise candidate set when a penalty is on the table (or final trick):
    // current winner ∪ seats yet to play.
    if trick_len > 0 && (table_hearts > 0 || table_qs || is_final) {
        let mut cand = [false; 4];
        if let Some((w, _, _)) = view.current_trick_status() {
            cand[rel(w)] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[rel((view.trick_leader + trick_len + i) & 3)] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

fn build_context(
    h: [u8; 4],
    queen_completed: Option<usize>,
    table_hearts: u8,
    table_qs: bool,
    trick_len: usize,
    trick_leader_abs: usize,
    seat: usize,
    is_final: bool,
) -> OutcomeContext {
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    let uncaptured_hearts = 13u8.saturating_sub(h.iter().sum());
    let mut candidate_w = [false; 4];
    let (eff_hearts, queen_bundled) = if is_final {
        // bundle ALL uncaptured penalties with the final winner
        let qb = queen_completed.is_none();
        let eff = uncaptured_hearts;
        if trick_len == 0 {
            candidate_w = [true; 4];
        } else {
            // winner + seats yet to play (larger public set, V1)
            let winner_abs = {
                // recompute from table: caller passes leader; winner unknown here
                // -> use all seats still able to act plus leader if not excluded.
                // We approximate with winner ∪ remaining ∪ {leader} is too wide;
                // instead the from_view/from_obs paths set candidates precisely
                // via the table winner. This generic path keeps leader+remaining.
                trick_leader_abs
            };
            let _ = winner_abs;
            for i in 0..(4 - trick_len) {
                candidate_w[rel((trick_leader_abs + trick_len + i) & 3)] = true;
            }
            candidate_w[rel(trick_leader_abs)] = true;
        }
        (eff, qb)
    } else if table_hearts == 0 && !table_qs {
        candidate_w[0] = true; // dummy w=0, nothing bundled
        (0, false)
    } else {
        (table_hearts, table_qs)
    };
    let _ = seat;
    OutcomeContext::new(
        h,
        queen_completed,
        eff_hearts,
        queen_bundled,
        candidate_w,
        is_final,
    )
}

/// Derive the outcome context from the canonical observation alone.
pub fn outcome_context_from_obs(obs: &CanonicalObs) -> OutcomeContext {
    // h is completed HEARTS (globals 34..37 are total raw points, incl. queen).
    let mut h = [0u8; 4];
    // played cards by ordinal
    let completed = usize::from(obs.globals[45]).min(13) * 4;
    let mut by_ord = [None; 53];
    for (card, fields) in obs.cards.iter().enumerate() {
        if fields[3] > 0 {
            by_ord[usize::from(fields[3])] =
                Some((Card(card as u8), fields[4].saturating_sub(1) as usize));
        }
    }
    let mut queen_completed = None;
    for trick in by_ord[1..=completed].chunks_exact(4) {
        let [Some((a, leader)), Some((b, _)), Some((c, _)), Some((d, _))] = *trick else {
            continue; // Earlier tricks can be absent after reconnect.
        };
        let cards = [a, b, c, d];
        let winner = trick_winner(leader, &cards);
        h[winner] += cards.iter().filter(|c| c.is_heart()).count() as u8;
        if cards.contains(&Card::QUEEN_SPADES) {
            queen_completed = Some(winner);
        }
    }
    let mut table_hearts = 0u8;
    let mut table_qs = false;
    let mut trick_len = 0usize;
    for slot in &by_ord[completed + 1..] {
        if let Some((card, _)) = *slot {
            trick_len += 1;
            if card.is_heart() {
                table_hearts += 1;
            }
            if card.is_queen_spades() {
                table_qs = true;
            }
        }
    }
    let is_final = obs.globals[45] == 12;
    let leader = obs.globals[44] as usize; // relative (4 = unavailable)
    let leader = if leader > 3 { 0 } else { leader };

    let mut ctx = build_context(
        h,
        queen_completed,
        table_hearts,
        table_qs,
        trick_len,
        leader,
        0,
        is_final,
    );
    // precise candidate set when a penalty is on the table (non-final):
    // current winner ∪ seats yet to play.
    if !is_final && (table_hearts > 0 || table_qs) {
        let mut cand = [false; 4];
        if obs.globals[52] <= 3 {
            cand[obs.globals[52] as usize] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[(leader + trick_len + i) & 3] = true;
        }
        ctx.candidate_w = cand;
    }
    // final-trick mid-trick: winner ∪ remaining (precise)
    if is_final && trick_len > 0 {
        let mut cand = [false; 4];
        if obs.globals[52] <= 3 {
            cand[obs.globals[52] as usize] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[(leader + trick_len + i) & 3] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

/// Refine the view-derived context with the exact current winner (the generic
/// `build_context` cannot see it). Called by `outcome_context_from_view`'s
/// callers that need precision; `from_view` already unions leader+remaining
/// for the final trick, which is a superset of winner ∪ remaining.
pub fn outcome_context_from_view_precise(view: &PlayerView) -> OutcomeContext {
    let mut ctx = outcome_context_from_view(view);
    let trick_len = view.trick_len as usize;
    let seat = view.seat;
    let rel = |abs: usize| (abs + 4 - seat) & 3;
    let has_penalty_on_table = ctx.table_hearts > 0 || ctx.queen_bundled && view.trick_len > 0;
    if trick_len > 0 && (has_penalty_on_table || ctx.is_final_trick) {
        let mut cand = [false; 4];
        if let Some((w, _, _)) = view.current_trick_status() {
            cand[rel(w)] = true;
        }
        for i in 0..(4usize.saturating_sub(trick_len)) {
            cand[rel((view.trick_leader + trick_len + i) & 3)] = true;
        }
        ctx.candidate_w = cand;
    }
    ctx
}

#[derive(Clone, Debug)]
pub struct OutcomeDistribution {
    pub normal_prob: f32,
    pub moon_prob: [f32; 4],
    /// alpha over the 144 components (0 for masked components).
    pub alpha: [f32; 144],
}

impl OutcomeDistribution {
    pub fn total_mass(&self) -> f32 {
        self.normal_prob + self.moon_prob.iter().sum::<f32>()
    }
}

/// Structured mixture (§2.2): softmax over 5 classes (masked) then softmax
/// over surviving normal components (`M>0`, allowed `(w,q)`).
pub fn outcome_distribution(
    class_logits: &[f32; 5],
    component_logits: &[f32; 144],
    ctx: &OutcomeContext,
) -> OutcomeDistribution {
    let p = heart_distributions();
    let r = ctx.residual_r();

    // deterministic all-penalties-awarded shortcut
    if let Some(raw) = ctx.deterministic_raw() {
        let mut out = OutcomeDistribution {
            normal_prob: 0.0,
            moon_prob: [0.0; 4],
            alpha: [0.0; 144],
        };
        if let Some(s) = crate::core::moon_shooter_of(raw) {
            out.moon_prob[s] = 1.0;
        } else {
            out.normal_prob = 1.0;
            // put alpha on the (b,q,k=0) component matching the raw outcome
            for w in 0..4 {
                if !ctx.candidate_w[w] {
                    continue;
                }
                let b = ctx.bundled_b(w);
                for q in 0..4 {
                    if ctx.allowed_q(w, q) {
                        let mut rr = b;
                        rr[q] += 13;
                        if rr == raw {
                            out.alpha[component_index(w, q, 0)] = 1.0;
                            return out;
                        }
                    }
                }
            }
        }
        return out;
    }

    // component masks
    let mut comp_allowed = [false; 144];
    let mut any_comp = false;
    for w in 0..4 {
        if !ctx.candidate_w[w] {
            continue;
        }
        let b = ctx.bundled_b(w);
        for q in 0..4 {
            if !ctx.allowed_q(w, q) {
                continue;
            }
            for k in 0..9 {
                let m = nonmoon_prob(b, q, r, p[k]);
                if m > 0.0 {
                    comp_allowed[component_index(w, q, k)] = true;
                    any_comp = true;
                }
            }
        }
    }
    let moon_elig = ctx.moon_eligible();
    let mut class_allowed = [false; 5];
    class_allowed[0] = any_comp;
    for s in 0..4 {
        class_allowed[1 + s] = moon_elig[s];
    }
    let class_probs = softmax_masked_array(class_logits, &class_allowed);
    let alpha = softmax_masked_array(component_logits, &comp_allowed);
    OutcomeDistribution {
        normal_prob: class_probs[0],
        moon_prob: [
            class_probs[1],
            class_probs[2],
            class_probs[3],
            class_probs[4],
        ],
        alpha,
    }
}

// ===========================================================================
// §2.3 · utility expectation cache (2,380 states)
// ===========================================================================

#[inline(always)]
/// End-of-hand utility on `[0,1]`, delegated to the canonical
/// `crate::ml::obs::u01_hand_outcome` (WTA /100, PlayOK pairwise /50).
pub fn utility_u01(
    start_scores: [i16; 4],
    raw: [u8; 4],
    target: u16,
    rules: impl Into<ModelRules>,
) -> [f32; 4] {
    u01_hand_outcome(start_scores, raw, target, rules)
}

/// All heart tuples with `sum <= max_sum`, ordered by increasing total then
/// lexicographic `(b0,b1,b2)` (b3 determined).
pub fn enumerate_heart_tuples(max_sum: u8) -> Vec<[u8; 4]> {
    let mut out = Vec::new();
    for total in 0..=max_sum {
        for b0 in 0..=total {
            for b1 in 0..=(total - b0) {
                for b2 in 0..=(total - b0 - b1) {
                    out.push([b0, b1, b2, total - b0 - b1 - b2]);
                }
            }
        }
    }
    out
}

/// Rotate a relative heavy/light component index to absolute seats:
/// uniform stays 0; heavy `1+s -> 1+((my+s)&3)`; light `5+s -> 5+((my+s)&3)`.
#[inline(always)]
pub fn rotate_component_index(k_rel: usize, my_seat: usize) -> usize {
    match k_rel {
        0 => 0,
        1..=4 => 1 + ((my_seat + (k_rel - 1)) & 3),
        _ => 5 + ((my_seat + (k_rel - 5)) & 3),
    }
}

#[derive(Clone, Debug)]
pub struct UtilityExpectationCache {
    pub start_scores: [i16; 4], // absolute seat order
    pub target_score: u16,
    pub rules: ModelRules,
    objective: MatchObjective,
    minus: bool,
    pub tuples: Vec<[u8; 4]>,
    index_of: Vec<i32>,          // 14^4 dense lookup, -1 = absent
    succ: Vec<[i32; 4]>,         // successor tuple index per seat (or -1)
    m: Vec<f32>,                 // [tuple][q][k]
    g: Vec<f32>,                 // [tuple][q][k][seat_abs]
    pub moon_u01: [[f32; 4]; 4], // per absolute shooter: U01(S, 26 e_s) absolute
}

impl UtilityExpectationCache {
    pub fn key(&self) -> ([i16; 4], u16, ModelRules) {
        (self.start_scores, self.target_score, self.rules)
    }

    #[inline]
    pub const fn objective(&self) -> MatchObjective {
        self.objective
    }

    pub fn new(start_scores: [i16; 4], target_score: u16, rules_id: impl Into<ModelRules>) -> Self {
        let rules_id = rules_id.into();
        Self::with_match_rules(
            start_scores,
            target_score,
            rules_id,
            rules_id.objective(),
            rules_id.allow_moon_minus_26(),
        )
    }

    pub(crate) fn matches_view(&self, view: &PlayerView) -> bool {
        self.start_scores == view.match_scores
            && self.target_score == view.target_score
            && self.objective == view.objective
            && self.minus == view.allow_moon_minus_26
    }

    pub(crate) fn for_view(view: &PlayerView) -> Self {
        Self::with_match_rules(
            view.match_scores,
            view.target_score,
            rules_id_from_view(view),
            view.objective,
            view.allow_moon_minus_26,
        )
    }

    fn with_match_rules(
        start_scores: [i16; 4],
        target_score: u16,
        rules_id: ModelRules,
        objective: MatchObjective,
        minus: bool,
    ) -> Self {
        let utility = |raw| {
            crate::core::hand_outcome_utility_with_rules(
                start_scores,
                raw,
                target_score,
                objective,
                minus,
            )
            .map(|u| crate::search::is_search::normalize(u, objective))
        };
        let tuples = enumerate_heart_tuples(13);
        debug_assert_eq!(tuples.len(), 2380);
        let mut index_of = vec![-1i32; 14 * 14 * 14 * 14];
        let idx = |b: [u8; 4]| -> usize {
            (((b[0] as usize) * 14 + b[1] as usize) * 14 + b[2] as usize) * 14 + b[3] as usize
        };
        for (i, &b) in tuples.iter().enumerate() {
            index_of[idx(b)] = i as i32;
        }
        let mut succ = vec![[-1i32; 4]; tuples.len()];
        for (i, &b) in tuples.iter().enumerate() {
            for s in 0..4 {
                let mut nb = b;
                nb[s] += 1;
                if nb[s] <= 13 {
                    succ[i][s] = index_of[idx(nb)];
                }
            }
        }
        let n = tuples.len();
        let mut m = vec![0f32; n * 4 * 9];
        let mut g = vec![0f32; n * 4 * 9 * 4];
        let p = heart_distributions();
        // terminal utility per (tuple,q) computed once, reused across k
        let mut term_u: Vec<[f32; 4]> = vec![[0.0; 4]; n * 4];
        for (i, &b) in tuples.iter().enumerate() {
            if b.iter().sum::<u8>() == 13 {
                for q in 0..4 {
                    let mut raw = b;
                    raw[q] += 13;
                    term_u[i * 4 + q] = utility(raw);
                }
            }
        }
        // descending total order (tuples are ascending; iterate in reverse groups)
        for i in (0..n).rev() {
            let b = tuples[i];
            let sum: u8 = b.iter().sum();
            for q in 0..4 {
                for k in 0..9 {
                    let base = (i * 4 + q) * 9 + k;
                    if sum == 13 {
                        let mut raw = b;
                        raw[q] += 13;
                        let is_moon = raw.iter().filter(|&&v| v == 26).count() == 1
                            || raw.iter().filter(|&&v| v == 0).count() == 3 && raw.contains(&26);
                        // exact moon test: some seat has 26 and others 0
                        let moon =
                            (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                        let _ = is_moon;
                        let mm = if moon { 0.0 } else { 1.0 };
                        m[base] = mm;
                        if mm > 0.0 {
                            let u = term_u[i * 4 + q];
                            for s in 0..4 {
                                g[base * 4 + s] = u[s];
                            }
                        }
                    } else {
                        let mut mm = 0f32;
                        let mut gg = [0f32; 4];
                        for s in 0..4 {
                            let si = succ[i][s];
                            debug_assert!(si >= 0);
                            let sb = (si as usize * 4 + q) * 9 + k;
                            let w = p[k][s];
                            mm += w * m[sb];
                            for j in 0..4 {
                                gg[j] += w * g[sb * 4 + j];
                            }
                        }
                        m[base] = mm;
                        for j in 0..4 {
                            g[base * 4 + j] = gg[j];
                        }
                    }
                }
            }
        }
        let mut moon_u01 = [[0f32; 4]; 4];
        for s in 0..4 {
            let mut raw = [0u8; 4];
            raw[s] = 26;
            moon_u01[s] = utility(raw);
        }
        Self {
            start_scores,
            target_score,
            rules: rules_id,
            objective,
            minus,
            tuples,
            index_of,
            succ,
            m,
            g,
            moon_u01,
        }
    }

    pub fn tuple_count(&self) -> usize {
        self.tuples.len()
    }

    /// Static successor table: tuple index of `b + e_s` per seat, or -1.
    pub fn successor(&self, b: [u8; 4], s: usize) -> Option<usize> {
        let i = self.tuple_index(b)?;
        let v = *self.succ[i].get(s)?;
        if v < 0 { None } else { Some(v as usize) }
    }

    pub fn tuple_index(&self, b: [u8; 4]) -> Option<usize> {
        if b.iter().any(|&x| x > 13) {
            return None;
        }
        let i = (((b[0] as usize) * 14 + b[1] as usize) * 14 + b[2] as usize) * 14 + b[3] as usize;
        let v = self.index_of[i];
        if v < 0 { None } else { Some(v as usize) }
    }

    /// `(M, G)` in absolute seat order.
    pub fn component_abs(&self, b: [u8; 4], q: usize, k: usize) -> (f32, [f32; 4]) {
        let i = self.tuple_index(b).expect("b sum must be <= 13");
        let base = (i * 4 + q) * 9 + k;
        (
            self.m[base],
            [
                self.g[base * 4],
                self.g[base * 4 + 1],
                self.g[base * 4 + 2],
                self.g[base * 4 + 3],
            ],
        )
    }

    /// `(M, G)` rotated into the observer's relative seat order. `b_rel`,
    /// `q_rel`, `k_rel` are relative; the heavy/light index rotates too.
    pub fn component_relative(
        &self,
        b_rel: [u8; 4],
        q_rel: usize,
        k_rel: usize,
        my_seat: usize,
    ) -> (f32, [f32; 4]) {
        let mut b_abs = [0u8; 4];
        for r in 0..4 {
            b_abs[(my_seat + r) & 3] = b_rel[r];
        }
        let q_abs = (my_seat + q_rel) & 3;
        let k_abs = rotate_component_index(k_rel, my_seat);
        let (mm, gg) = self.component_abs(b_abs, q_abs, k_abs);
        let mut g_rel = [0f32; 4];
        for r in 0..4 {
            g_rel[r] = gg[(my_seat + r) & 3];
        }
        (mm, g_rel)
    }

    /// Moon utilities rotated to relative order, indexed by relative shooter.
    pub fn moon_utilities_relative(&self, my_seat: usize) -> [[f32; 4]; 4] {
        let mut out = [[0f32; 4]; 4];
        for r in 0..4 {
            let abs_u = self.moon_u01[(my_seat + r) & 3];
            for j in 0..4 {
                out[r][j] = abs_u[(my_seat + j) & 3];
            }
        }
        out
    }
}

/// Exact inference composition (§2.3):
/// `V = P_N * sum alpha * G/M + sum_s P_moon,s * U_moon[s]`, relative seats.
pub fn compose_value(
    class_logits: &[f32; 5],
    component_logits: &[f32; 144],
    ctx: &OutcomeContext,
    cache: &UtilityExpectationCache,
    my_seat: usize,
) -> [f32; 4] {
    let dist = outcome_distribution(class_logits, component_logits, ctx);
    let mut v = [0f32; 4];
    if dist.normal_prob > 0.0 {
        for w in 0..4 {
            if !ctx.candidate_w[w] {
                continue;
            }
            let b = ctx.bundled_b(w);
            for q in 0..4 {
                if !ctx.allowed_q(w, q) {
                    continue;
                }
                for k in 0..9 {
                    let a = dist.alpha[component_index(w, q, k)];
                    if a == 0.0 {
                        continue;
                    }
                    let (mm, gg) = cache.component_relative(b, q, k, my_seat);
                    if mm > 0.0 {
                        for j in 0..4 {
                            v[j] += dist.normal_prob * a * (gg[j] / mm);
                        }
                    }
                }
            }
        }
    }
    let moons = cache.moon_utilities_relative(my_seat);
    for s in 0..4 {
        if dist.moon_prob[s] > 0.0 {
            for j in 0..4 {
                v[j] += dist.moon_prob[s] * moons[s][j];
            }
        }
    }
    v
}

// ===========================================================================
// §2.1 · play network (PlayPolicyValueNet, aliases PlayNet)
// ===========================================================================

/// 24 exact O(1) per-card tactical interaction features derived purely from
/// `CanonicalObs`, mirrored bit-for-bit in `ml/train_nnue.py`.
/// Illegal cards receive all zeros.
pub fn play_card_tactical_features(obs: &CanonicalObs) -> [[f32; NUM_PLAY_TACTICAL_FEATURES]; 52] {
    let mut out = [[0.0f32; NUM_PLAY_TACTICAL_FEATURES]; 52];
    let mut hand_mask = 0u64;
    let mut legal_mask = 0u64;
    let mut played_mask = 0u64;
    for c in 0..52usize {
        let bit = 1u64 << c;
        if obs.cards[c][0] > 0 {
            hand_mask |= bit;
        }
        if obs.cards[c][5] > 0 {
            legal_mask |= bit;
        }
        if obs.cards[c][3] > 0 {
            played_mask |= bit;
        }
    }
    if legal_mask == 0 {
        return out;
    }
    let full_deck = (1u64 << 52) - 1;
    let unseen_mask = full_deck & !hand_mask & !played_mask;

    let trick_idx = obs.globals[45];
    let trick_len = obs.globals[46].min(3);
    let trick_pts = obs.globals[53];
    let start_ord = trick_idx.saturating_mul(4).saturating_add(1);
    let end_ord = trick_idx.saturating_mul(4).saturating_add(trick_len);

    let mut lead_suit: Option<usize> = None;
    let mut cur_win_rank: usize = 0;
    let mut trick_has_qs = false;
    if trick_len > 0 {
        for c in 0..52usize {
            let ord = obs.cards[c][3];
            if ord == start_ord {
                lead_suit = Some(c / 13);
                break;
            }
        }
        if let Some(ls) = lead_suit {
            for c in 0..52usize {
                let ord = obs.cards[c][3];
                if ord >= start_ord && ord <= end_ord {
                    if c == 36 {
                        trick_has_qs = true;
                    }
                    if c / 13 == ls {
                        let r = c % 13;
                        if r > cur_win_rank {
                            cur_win_rank = r;
                        }
                    }
                }
            }
        }
    }

    let mut hand_suit_cnt = [0u32; 4];
    let mut legal_suit_ranks = [0u16; 4];
    let mut unseen_suit_ranks = [0u16; 4];
    let mut opp_behind_void = [false; 4];
    for s in 0..4usize {
        let shift = s * 13;
        let smask = 0x1FFF_u64 << shift;
        hand_suit_cnt[s] = (hand_mask & smask).count_ones();
        legal_suit_ranks[s] = ((legal_mask >> shift) & 0x1FFF) as u16;
        unseen_suit_ranks[s] = ((unseen_mask >> shift) & 0x1FFF) as u16;
        if trick_len < 3 {
            let max_r = (3 - trick_len) as usize;
            for rel in 1..=max_r {
                if obs.globals[10 + rel * 4 + s] > 0 {
                    opp_behind_void[s] = true;
                    break;
                }
            }
        }
    }

    let qs_live_elsewhere = (unseen_mask & (1u64 << 36)) != 0;
    let hp = [
        obs.globals[34],
        obs.globals[35],
        obs.globals[36],
        obs.globals[37],
    ];
    let hp_sum: u16 = hp.iter().map(|&x| x as u16).sum();
    let moon_alert = hp.iter().any(|&x| x >= 10 && x as u16 == hp_sum);

    let is_leading = trick_len == 0;
    let f_trick_pts = if trick_pts > 0 { 1.0 } else { 0.0 };
    let f_trick_qs = if trick_has_qs { 1.0 } else { 0.0 };
    let f_4th = if trick_len == 3 { 1.0 } else { 0.0 };
    let f_3rd = if trick_len == 2 { 1.0 } else { 0.0 };
    let f_2nd = if trick_len == 1 { 1.0 } else { 0.0 };
    let f_qs_live = if qs_live_elsewhere { 1.0 } else { 0.0 };
    let f_moon = if moon_alert { 1.0 } else { 0.0 };

    let mut m = legal_mask;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        let s = c / 13;
        let r = c % 13;
        let leg_s = legal_suit_ranks[s];
        let uns_s = unseen_suit_ranks[s];
        let below_r = (1u16 << r) - 1;
        let above_r = (!((1u16 << (r + 1)) - 1)) & 0x1FFF;

        let is_follow = !is_leading && lead_suit == Some(s);
        let is_slough = !is_leading && lead_suit != Some(s);
        let beats = is_follow && r > cur_win_rank;

        // Mask of ranks strictly between cur_win_rank and r
        let lowest_winner = if beats {
            let between_mask = below_r & (!((1u16 << (cur_win_rank + 1)) - 1));
            (leg_s & between_mask) == 0
        } else {
            false
        };
        let highest_ducker = if is_follow && !beats {
            let below_win = (1u16 << cur_win_rank) - 1;
            let between_mask = above_r & below_win;
            (leg_s & between_mask) == 0
        } else {
            false
        };

        let f = &mut out[c];
        f[0] = if is_leading { 1.0 } else { 0.0 };
        f[1] = if is_follow { 1.0 } else { 0.0 };
        f[2] = if is_slough { 1.0 } else { 0.0 };
        f[3] = if beats { 1.0 } else { 0.0 };
        f[4] = if lowest_winner { 1.0 } else { 0.0 };
        f[5] = if highest_ducker { 1.0 } else { 0.0 };
        f[6] = if (leg_s & below_r) == 0 { 1.0 } else { 0.0 };
        f[7] = if (leg_s & above_r) == 0 { 1.0 } else { 0.0 };
        f[8] = (r as f32) / 12.0;
        f[9] = if c == 36 { 1.0 } else { 0.0 };
        f[10] = if c == 37 || c == 38 { 1.0 } else { 0.0 };
        f[11] = if s == 3 { 1.0 } else { 0.0 };
        f[12] = f_trick_pts;
        f[13] = f_trick_qs;
        f[14] = f_4th;
        f[15] = f_3rd;
        f[16] = f_2nd;
        f[17] = if (uns_s & above_r) == 0 { 1.0 } else { 0.0 };
        f[18] = if uns_s != 0 && (uns_s & below_r) == 0 {
            1.0
        } else {
            0.0
        };
        f[19] = if hand_suit_cnt[s] == 1 { 1.0 } else { 0.0 };
        f[20] = if hand_suit_cnt[s] == 2 { 1.0 } else { 0.0 };
        f[21] = f_qs_live;
        f[22] = if opp_behind_void[s] { 1.0 } else { 0.0 };
        f[23] = f_moon;
    }
    out
}

/// Fast hot-path variant of [`play_card_tactical_features`] that computes `dot(g, f(c))`
/// directly into `logits[c]` for cards in `legal_mask`, avoiding the 5 KB `[[f32; 24]; 52]`
/// zero-initialized table on every rollout ply. Bit-exact with `play_card_tactical_features`.
pub(crate) fn add_tactical_dots_into(
    obs: &CanonicalObs,
    g: &[f32; NUM_PLAY_TACTICAL_FEATURES],
    legal_mask: u64,
    logits: &mut [f32; 52],
) {
    if legal_mask == 0 {
        return;
    }
    let mut hand_mask = 0u64;
    let mut played_mask = 0u64;
    let trick_idx = obs.globals[45];
    let trick_len = obs.globals[46].min(3);
    let trick_pts = obs.globals[53];
    let start_ord = trick_idx.saturating_mul(4).saturating_add(1);
    let end_ord = trick_idx.saturating_mul(4).saturating_add(trick_len);
    let mut lead_suit: Option<usize> = None;
    let mut trick_cards = [0usize; 3];
    let mut trick_cnt = 0usize;
    let mut trick_has_qs = false;

    for c in 0..52usize {
        let bit = 1u64 << c;
        let row = &obs.cards[c];
        if row[0] > 0 {
            hand_mask |= bit;
        }
        let ord = row[3];
        if ord > 0 {
            played_mask |= bit;
            if trick_len > 0 && ord >= start_ord && ord <= end_ord {
                if ord == start_ord {
                    lead_suit = Some(c / 13);
                }
                if c == 36 {
                    trick_has_qs = true;
                }
                if trick_cnt < 3 {
                    trick_cards[trick_cnt] = c;
                    trick_cnt += 1;
                }
            }
        }
    }
    let mut cur_win_rank = 0usize;
    if let Some(ls) = lead_suit {
        for &c in &trick_cards[..trick_cnt] {
            if c / 13 == ls {
                let r = c % 13;
                if r > cur_win_rank {
                    cur_win_rank = r;
                }
            }
        }
    }
    let full_deck = (1u64 << 52) - 1;
    let unseen_mask = full_deck & !hand_mask & !played_mask;

    let mut hand_suit_cnt = [0u32; 4];
    let mut legal_suit_ranks = [0u16; 4];
    let mut unseen_suit_ranks = [0u16; 4];
    let mut opp_behind_void = [false; 4];
    for s in 0..4usize {
        let shift = s * 13;
        let smask = 0x1FFF_u64 << shift;
        hand_suit_cnt[s] = (hand_mask & smask).count_ones();
        legal_suit_ranks[s] = ((legal_mask >> shift) & 0x1FFF) as u16;
        unseen_suit_ranks[s] = ((unseen_mask >> shift) & 0x1FFF) as u16;
        if trick_len < 3 {
            let max_r = (3 - trick_len) as usize;
            for rel in 1..=max_r {
                if obs.globals[10 + rel * 4 + s] > 0 {
                    opp_behind_void[s] = true;
                    break;
                }
            }
        }
    }

    let qs_live_elsewhere = (unseen_mask & (1u64 << 36)) != 0;
    let hp = [
        obs.globals[34],
        obs.globals[35],
        obs.globals[36],
        obs.globals[37],
    ];
    let hp_sum: u16 = hp.iter().map(|&x| x as u16).sum();
    let moon_alert = hp.iter().any(|&x| x >= 10 && x as u16 == hp_sum);

    let is_leading = trick_len == 0;
    let f_trick_pts = if trick_pts > 0 { 1.0f32 } else { 0.0 };
    let f_trick_qs = if trick_has_qs { 1.0f32 } else { 0.0 };
    let f_4th = if trick_len == 3 { 1.0f32 } else { 0.0 };
    let f_3rd = if trick_len == 2 { 1.0f32 } else { 0.0 };
    let f_2nd = if trick_len == 1 { 1.0f32 } else { 0.0 };
    let f_qs_live = if qs_live_elsewhere { 1.0f32 } else { 0.0 };
    let f_moon = if moon_alert { 1.0f32 } else { 0.0 };

    let mut m = legal_mask;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        let s = c / 13;
        let r = c % 13;
        let leg_s = legal_suit_ranks[s];
        let uns_s = unseen_suit_ranks[s];
        let below_r = (1u16 << r) - 1;
        let above_r = (!((1u16 << (r + 1)) - 1)) & 0x1FFF;
        let is_follow = !is_leading && lead_suit == Some(s);
        let is_slough = !is_leading && lead_suit != Some(s);
        let beats = is_follow && r > cur_win_rank;
        let lowest_winner = if beats {
            let between_mask = below_r & (!((1u16 << (cur_win_rank + 1)) - 1));
            (leg_s & between_mask) == 0
        } else {
            false
        };
        let highest_ducker = if is_follow && !beats {
            let below_win = (1u16 << cur_win_rank) - 1;
            let between_mask = above_r & below_win;
            (leg_s & between_mask) == 0
        } else {
            false
        };
        let f = [
            if is_leading { 1.0 } else { 0.0 },
            if is_follow { 1.0 } else { 0.0 },
            if is_slough { 1.0 } else { 0.0 },
            if beats { 1.0 } else { 0.0 },
            if lowest_winner { 1.0 } else { 0.0 },
            if highest_ducker { 1.0 } else { 0.0 },
            if (leg_s & below_r) == 0 { 1.0 } else { 0.0 },
            if (leg_s & above_r) == 0 { 1.0 } else { 0.0 },
            (r as f32) / 12.0,
            if c == 36 { 1.0 } else { 0.0 },
            if c == 37 || c == 38 { 1.0 } else { 0.0 },
            if s == 3 { 1.0 } else { 0.0 },
            f_trick_pts,
            f_trick_qs,
            f_4th,
            f_3rd,
            f_2nd,
            if (uns_s & above_r) == 0 { 1.0 } else { 0.0 },
            if uns_s != 0 && (uns_s & below_r) == 0 { 1.0 } else { 0.0 },
            if hand_suit_cnt[s] == 1 { 1.0 } else { 0.0 },
            if hand_suit_cnt[s] == 2 { 1.0 } else { 0.0 },
            f_qs_live,
            if opp_behind_void[s] { 1.0 } else { 0.0 },
            f_moon,
        ];
        let mut dot = 0.0f32;
        for k in 0..NUM_PLAY_TACTICAL_FEATURES {
            dot += g[k] * f[k];
        }
        logits[c] += dot;
    }
}

/// Play architecture variant auto-detected from the `.ihbn` header `arch_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayNetKind {
    V1,
    V2,
    V3,
    V4Student,
}

/// Play policy + factored value network backed by the canonical
/// `crate::ml::ihbn::IhbnModel`.
/// Supports:
/// - v1 (`ARCH_ID_PLAY_V1`, 5 descriptors: bag, linear1, linear2, policy, value)
/// - v2 (`ARCH_ID_PLAY_V2`, 6 descriptors: + policy_tactical 24x96)
/// - v3 (`ARCH_ID_PLAY_V3`, 6 descriptors: dynamic trunk widths `bag_d -> h1_d -> h2_d`)
/// - v4 student (`ARCH_ID_PLAY_V4`, 10 or 11 descriptors: canonical bag + trick-relation bag,
///   3-layer CReLU MLP `l1 -> l2 -> l3`, policy, 149-dim factored value, 24-dim tactical head,
///   2-layer direct match-utility residual head, and optional 156-dim unified belief head).
#[derive(Clone)]
pub struct PlayNet {
    pub model: IhbnModel,
    pub rules: ModelRules,
    pub has_tactical: bool,
    pub kind: PlayNetKind,
    pub has_belief: bool,
    pub util_res_flags: u32,
}

impl PlayNet {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        Self::from_ihbn_bytes(data)
    }

    /// Load from `.ihbn` bytes (canonical name for the Wave 2 spec).
    /// Auto-detects v1, v2, v3, and v4 Student play models from `arch_id`.
    pub fn from_ihbn_bytes(data: &[u8]) -> Result<Self, String> {
        let model = IhbnModel::load(data).map_err(|e| e.0)?;
        if model.model_kind != MODEL_KIND_PLAY {
            return Err(format!(
                "ihbn: model_kind {} != play ({MODEL_KIND_PLAY})",
                model.model_kind
            ));
        }
        let n_desc = model.descriptors().len();
        let rules = ModelRules::from_u32(model.rules_id)
            .ok_or_else(|| format!("ihbn: unknown rules_id {}", model.rules_id))?;

        if model.arch_id == ARCH_ID_PLAY_V4 {
            if n_desc != 10 && n_desc != 11 {
                return Err(format!(
                    "play v4: expected 10 or 11 descriptors, got {n_desc}"
                ));
            }
            let d0 = model.descriptor(0).map_err(|e| format!("ihbn: bag: {e}"))?;
            let d1 = model
                .descriptor(1)
                .map_err(|e| format!("ihbn: trick_bag: {e}"))?;
            let d2 = model.descriptor(2).map_err(|e| format!("ihbn: l1: {e}"))?;
            let d3 = model.descriptor(3).map_err(|e| format!("ihbn: l2: {e}"))?;
            let d4 = model.descriptor(4).map_err(|e| format!("ihbn: l3: {e}"))?;
            let d8 = model
                .descriptor(8)
                .map_err(|e| format!("ihbn: util_res_h: {e}"))?;
            let (bag_d, trick_bag_d, h1, h2, h3, util_h) =
                (d0.cols, d1.cols, d2.rows, d3.rows, d4.rows, d8.rows);
            for (nm, w, max_w) in [
                ("bag", bag_d, PLAY_V3_MAX_WIDTH),
                ("trick_bag", trick_bag_d, 512),
                ("l1", h1, PLAY_V3_MAX_WIDTH),
                ("l2", h2, PLAY_V3_MAX_WIDTH),
                ("l3", h3, PLAY_V3_MAX_WIDTH),
                ("util_res_h", util_h, 512),
            ] {
                if !(PLAY_V3_MIN_WIDTH..=max_w).contains(&w) {
                    return Err(format!(
                        "play v4: {nm} width {w} outside [{PLAY_V3_MIN_WIDTH}..={max_w}]"
                    ));
                }
            }
            check_desc_op(&model, 0, OP_EMBED_BAG, PLAY_BAG_ROWS, bag_d, "bag")?;
            check_desc_op(
                &model,
                1,
                OP_EMBED_BAG,
                TRICK_REL_BAG_ROWS,
                trick_bag_d,
                "trick_bag",
            )?;
            check_desc_op(&model, 2, OP_AFFINE, h1, bag_d + trick_bag_d, "l1")?;
            check_desc_op(&model, 3, OP_AFFINE, h2, h1, "l2")?;
            check_desc_op(&model, 4, OP_AFFINE, h3, h2, "l3")?;
            check_desc_op(&model, 5, OP_AFFINE, 52, h3, "policy")?;
            check_desc_op(&model, 6, OP_AFFINE, NUM_VALUE_LOGITS, h3, "value")?;
            check_desc_op(
                &model,
                7,
                OP_AFFINE,
                NUM_PLAY_TACTICAL_FEATURES,
                h3,
                "policy_tactical",
            )?;
            check_desc_op(
                &model,
                8,
                OP_AFFINE,
                util_h,
                h3 + NUM_STUDENT_SCORE_CTX,
                "util_res_h",
            )?;
            check_desc_op(&model, 9, OP_AFFINE, 4, util_h, "util_res_out")?;
            let (has_belief, util_res_flags) = if n_desc == 11 {
                let d10 = model
                    .descriptor(10)
                    .map_err(|e| format!("ihbn: desc 10: {e}"))?;
                if d10.op == OP_META_U32 {
                    let meta = model.meta_u32(10).map_err(|e| e.0)?;
                    if meta.is_empty() {
                        return Err("play v4: OP_META_U32 must have at least 1 word".into());
                    }
                    let flags = match meta[0] {
                        0 | 1 => meta[0],
                        v => return Err(format!("play v4: invalid util_res_flags {v}")),
                    };
                    (false, flags)
                } else {
                    check_desc_op(&model, 10, OP_AFFINE, NUM_BELIEF_LOGITS, h3, "belief")?;
                    (true, 1)
                }
            } else {
                (false, 1)
            };
            return Ok(Self {
                model,
                rules,
                has_tactical: true,
                kind: PlayNetKind::V4Student,
                has_belief,
                util_res_flags,
            });
        }

        let (kind, has_tactical, dynamic_widths) = match (model.arch_id, n_desc) {
            (ARCH_ID_PLAY_V1, 5) => (PlayNetKind::V1, false, false),
            (ARCH_ID_PLAY_V2, 6) => (PlayNetKind::V2, true, false),
            (ARCH_ID_PLAY_V3, 6) => (PlayNetKind::V3, true, true),
            _ => {
                return Err(format!(
                    "play: expected 5 (v1), 6 (v2/v3), or 10..=12 (v4) descriptors, got arch={:#x} n={n_desc}",
                    model.arch_id
                ));
            }
        };
        let (bag_d, h1_d, h2_d) = if dynamic_widths {
            let d0 = model.descriptor(0).map_err(|e| format!("ihbn: bag: {e}"))?;
            let d1 = model
                .descriptor(1)
                .map_err(|e| format!("ihbn: linear1: {e}"))?;
            let d2 = model
                .descriptor(2)
                .map_err(|e| format!("ihbn: linear2: {e}"))?;
            for (nm, w) in [("bag", d0.cols), ("linear1", d1.rows), ("linear2", d2.rows)] {
                if !(PLAY_V3_MIN_WIDTH..=PLAY_V3_MAX_WIDTH).contains(&w) {
                    return Err(format!(
                        "play v3: {nm} width {w} outside [{PLAY_V3_MIN_WIDTH}..={PLAY_V3_MAX_WIDTH}]"
                    ));
                }
            }
            (d0.cols, d1.rows, d2.rows)
        } else {
            (PLAY_BAG_D, 128, 96)
        };
        check_desc_op(&model, 0, OP_EMBED_BAG, PLAY_BAG_ROWS, bag_d, "bag")?;
        check_desc_op(&model, 1, OP_AFFINE, h1_d, bag_d, "linear1")?;
        check_desc_op(&model, 2, OP_AFFINE, h2_d, h1_d, "linear2")?;
        check_desc_op(&model, 3, OP_AFFINE, 52, h2_d, "policy")?;
        check_desc_op(&model, 4, OP_AFFINE, NUM_VALUE_LOGITS, h2_d, "value")?;
        if has_tactical {
            check_desc_op(
                &model,
                5,
                OP_AFFINE,
                NUM_PLAY_TACTICAL_FEATURES,
                h2_d,
                "policy_tactical",
            )?;
        }
        Ok(Self {
            model,
            rules,
            has_tactical,
            kind,
            has_belief: false,
            util_res_flags: 0,
        })
    }

    #[inline]
    pub fn is_v4(&self) -> bool {
        self.kind == PlayNetKind::V4Student
    }

    #[inline]
    pub fn util_res_flags(&self) -> u32 {
        self.util_res_flags
    }

    #[inline]
    pub fn has_belief_head(&self) -> bool {
        self.has_belief
    }

    #[inline]
    fn policy_desc(&self) -> usize {
        if self.is_v4() { 5 } else { 3 }
    }

    #[inline]
    fn value_desc(&self) -> usize {
        if self.is_v4() { 6 } else { 4 }
    }

    #[inline]
    fn tactical_desc(&self) -> usize {
        if self.is_v4() { 7 } else { 5 }
    }

    /// Trunk widths: `(bag_d, h1, final_trunk_d)`.
    /// For v1/v2/v3 this is `(bag_d, h1_d, h2_d)`; for v4 Student this is `(bag_d, h1, h3)`.
    #[inline]
    pub fn widths(&self) -> (usize, usize, usize) {
        let ds = self.model.descriptors();
        if self.is_v4() {
            (ds[0].cols, ds[2].rows, ds[4].rows)
        } else {
            (ds[0].cols, ds[1].rows, ds[2].rows)
        }
    }

    /// Detailed widths for v4 Student: `(bag_d, trick_bag_d, h1, h2, h3, util_h)`.
    #[inline]
    pub fn v4_widths(&self) -> Option<(usize, usize, usize, usize, usize, usize)> {
        if !self.is_v4() {
            return None;
        }
        let ds = self.model.descriptors();
        Some((
            ds[0].cols, ds[1].cols, ds[2].rows, ds[3].rows, ds[4].rows, ds[8].rows,
        ))
    }

    fn bag_indices(obs: &CanonicalObs) -> Vec<usize> {
        let mut idx = Vec::new();
        sparse_indices_play(obs, &mut idx);
        idx
    }

    /// Shared trunk -> CReLU features (`96`-dim for v1/v2, `h2_d` for v3, `h3` for v4 Student).
    pub fn trunk(&self, obs: &CanonicalObs) -> Vec<f32> {
        let rows = Self::bag_indices(obs);
        let h_can = self
            .model
            .embedding_bag(0, &rows)
            .expect("play bag embedding");
        if self.is_v4() {
            let mut trick_buf = [0usize; MAX_TRICK_REL_SPARSE_INDICES];
            let trick_len = trick_rel_sparse_indices_buf(obs, &mut trick_buf);
            let h_tr = self
                .model
                .embedding_bag(1, &trick_buf[..trick_len])
                .expect("play v4 trick bag embedding");
            let mut h_cat = Vec::with_capacity(h_can.len() + h_tr.len());
            h_cat.extend_from_slice(&h_can);
            h_cat.extend_from_slice(&h_tr);
            let h = self.model.affine_crelu(2, &h_cat).expect("play v4 l1");
            let h = self.model.affine_crelu(3, &h).expect("play v4 l2");
            self.model.affine_crelu(4, &h).expect("play v4 l3")
        } else {
            let h = self.model.affine_crelu(1, &h_can).expect("play linear1");
            self.model.affine_crelu(2, &h).expect("play linear2")
        }
    }

    /// Run trunk once and output quantized `i8` final trunk activations (`q_z`) without heap allocs
    /// for all standard v1/v2/v3/v4 widths (up to 512 on the ultra-compact L1 stack path, and
    /// stack-allocated up to 1536 for wide v4 models).
    fn eval_trunk_q(&self, obs: &CanonicalObs, q_z_out: &mut [i8]) {
        let mut rows_buf = [0usize; crate::ml::obs::MAX_PLAY_SPARSE_INDICES];
        let rows_len = crate::ml::obs::sparse_indices_play_buf(obs, &mut rows_buf);
        let rows = &rows_buf[..rows_len];

        if let Some((bag_d, trick_bag_d, h1, h2, h3, _util_h)) = self.v4_widths() {
            debug_assert_eq!(q_z_out.len(), h3);
            let mut trick_buf = [0usize; MAX_TRICK_REL_SPARSE_INDICES];
            let trick_len = trick_rel_sparse_indices_buf(obs, &mut trick_buf);
            let trick_rows = &trick_buf[..trick_len];
            let cat_d = bag_d + trick_bag_d;
            if cat_d <= 512 && h1 <= 512 && h2 <= 512 && h3 <= 512 {
                let mut acc = [0i32; 512];
                let mut q_cat = [0i8; 512];
                let mut q_h1 = [0i8; 512];
                let mut q_h2 = [0i8; 512];
                self.model
                    .embedding_bag_crelu_quantized_into(
                        0,
                        rows,
                        &mut acc[..bag_d],
                        &mut q_cat[..bag_d],
                    )
                    .expect("play v4 bag");
                self.model
                    .embedding_bag_crelu_quantized_into(
                        1,
                        trick_rows,
                        &mut acc[..trick_bag_d],
                        &mut q_cat[bag_d..cat_d],
                    )
                    .expect("play v4 trick_bag");
                self.model
                    .affine_crelu_quantized_into(2, &q_cat[..cat_d], &mut q_h1[..h1])
                    .expect("play v4 l1");
                self.model
                    .affine_crelu_quantized_into(3, &q_h1[..h1], &mut q_h2[..h2])
                    .expect("play v4 l2");
                self.model
                    .affine_crelu_quantized_into(4, &q_h2[..h2], q_z_out)
                    .expect("play v4 l3");
            } else if cat_d <= 1536 && h1 <= 1536 && h2 <= 1536 && h3 <= 1536 {
                let mut acc = [0i32; 1536];
                let mut q_cat = [0i8; 1536];
                let mut q_h1 = [0i8; 1536];
                let mut q_h2 = [0i8; 1536];
                self.model
                    .embedding_bag_crelu_quantized_into(
                        0,
                        rows,
                        &mut acc[..bag_d],
                        &mut q_cat[..bag_d],
                    )
                    .expect("play v4 bag");
                self.model
                    .embedding_bag_crelu_quantized_into(
                        1,
                        trick_rows,
                        &mut acc[..trick_bag_d],
                        &mut q_cat[bag_d..cat_d],
                    )
                    .expect("play v4 trick_bag");
                self.model
                    .affine_crelu_quantized_into(2, &q_cat[..cat_d], &mut q_h1[..h1])
                    .expect("play v4 l1");
                self.model
                    .affine_crelu_quantized_into(3, &q_h1[..h1], &mut q_h2[..h2])
                    .expect("play v4 l2");
                self.model
                    .affine_crelu_quantized_into(4, &q_h2[..h2], q_z_out)
                    .expect("play v4 l3");
            } else {
                let z = self.trunk(obs);
                for (dst, &v) in q_z_out.iter_mut().zip(z.iter()) {
                    *dst = crate::ml::ihbn::quantize_activation(v) as i8;
                }
            }
            return;
        }

        let (bag_d, h1_d, h2_d) = self.widths();
        debug_assert_eq!(q_z_out.len(), h2_d);
        let mut acc = [0i32; 512];
        let mut q_bag = [0i8; 512];
        let mut q_h1 = [0i8; 512];
        if bag_d <= 512 && h1_d <= 512 && h2_d <= 512 {
            self.model
                .embedding_bag_crelu_quantized_into(
                    0,
                    rows,
                    &mut acc[..bag_d],
                    &mut q_bag[..bag_d],
                )
                .expect("play bag");
            self.model
                .affine_crelu_quantized_into(1, &q_bag[..bag_d], &mut q_h1[..h1_d])
                .expect("play linear1");
            self.model
                .affine_crelu_quantized_into(2, &q_h1[..h1_d], q_z_out)
                .expect("play linear2");
        } else {
            let z = self.trunk(obs);
            for (dst, &v) in q_z_out.iter_mut().zip(z.iter()) {
                *dst = crate::ml::ihbn::quantize_activation(v) as i8;
            }
        }
    }

    fn policy_logits_from_qz(&self, obs: &CanonicalObs, q_z: &[i8]) -> [f32; 52] {
        let mut out = [0.0f32; 52];
        self.model
            .affine_q_into(self.policy_desc(), q_z, &mut out)
            .expect("play policy head");
        if self.has_tactical {
            let mut g = [0.0f32; NUM_PLAY_TACTICAL_FEATURES];
            self.model
                .affine_q_into(self.tactical_desc(), q_z, &mut g)
                .expect("play tactical head");
            add_tactical_dots_into(obs, &g, obs.legal_mask(), &mut out);
        }
        out
    }

    /// Evaluate the V4 Student direct match-utility residual head (`Desc 8 -> CReLU -> Desc 9`)
    /// from already-quantized `q_z` and optional 144-bucket `base_u` without heap allocations.
    fn eval_utility_residual_from_qz(
        &self,
        obs: &CanonicalObs,
        q_z: &[i8],
        base_u: Option<[f32; 4]>,
    ) -> [f32; 4] {
        debug_assert!(self.is_v4());
        let h3 = q_z.len();
        let util_h = self.model.descriptors()[8].rows;
        let in_d = h3 + NUM_STUDENT_SCORE_CTX;
        let is_v13 = self.util_res_flags != 0;
        let s_ctx = if is_v13 {
            build_student_score_ctx_v13(obs, base_u)
        } else {
            build_student_score_ctx(obs, None)
        };
        let mut delta = [0.0f32; 4];
        if in_d <= 528 && util_h <= 512 {
            let mut q_in = [0i8; 528];
            let mut q_uh = [0i8; 512];
            q_in[..h3].copy_from_slice(q_z);
            for i in 0..NUM_STUDENT_SCORE_CTX {
                q_in[h3 + i] = crate::ml::ihbn::quantize_activation(s_ctx[i]) as i8;
            }
            self.model
                .affine_crelu_quantized_into(8, &q_in[..in_d], &mut q_uh[..util_h])
                .expect("play v4 util_res_h");
            self.model
                .affine_q_into(9, &q_uh[..util_h], &mut delta)
                .expect("play v4 util_res_out");
        } else {
            let mut q_in = vec![0i8; in_d];
            let mut q_uh = vec![0i8; util_h];
            q_in[..h3].copy_from_slice(q_z);
            for i in 0..NUM_STUDENT_SCORE_CTX {
                q_in[h3 + i] = crate::ml::ihbn::quantize_activation(s_ctx[i]) as i8;
            }
            self.model
                .affine_crelu_quantized_into(8, &q_in, &mut q_uh)
                .expect("play v4 util_res_h");
            self.model
                .affine_q_into(9, &q_uh, &mut delta)
                .expect("play v4 util_res_out");
        }
        if is_v13 {
            for d in &mut delta {
                *d = 2.0 * d.tanh();
            }
        }
        delta
    }

    pub fn policy_logits_from_trunk(&self, z: &[f32]) -> [f32; 52] {
        let v = self
            .model
            .affine(self.policy_desc(), z)
            .expect("play policy head");
        let mut out = [0f32; 52];
        out.copy_from_slice(&v);
        out
    }

    /// Full policy logits combining card-identity `a[c]` with optional v2/v3/v4
    /// state-conditioned tactical feature dot product `dot(g(z), f_card(c, obs))`.
    pub fn policy_logits_for_obs(&self, obs: &CanonicalObs, z: &[f32]) -> [f32; 52] {
        let mut out = self.policy_logits_from_trunk(z);
        if self.has_tactical {
            let g = self
                .model
                .affine(self.tactical_desc(), z)
                .expect("play tactical head");
            let feats = play_card_tactical_features(obs);
            let mut m = obs.legal_mask();
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut dot = 0.0f32;
                let fc = &feats[c];
                for k in 0..NUM_PLAY_TACTICAL_FEATURES {
                    dot += g[k] * fc[k];
                }
                out[c] += dot;
            }
        }
        out
    }

    pub fn value_logits_from_trunk(&self, z: &[f32]) -> [f32; 149] {
        let v = self
            .model
            .affine(self.value_desc(), z)
            .expect("play value head");
        let mut out = [0f32; 149];
        out.copy_from_slice(&v);
        out
    }

    pub fn play_logits(&self, obs: &CanonicalObs) -> ([f32; 52], [f32; 149]) {
        let z = self.trunk(obs);
        (
            self.policy_logits_for_obs(obs, &z),
            self.value_logits_from_trunk(&z),
        )
    }

    /// Raw 4-seat direct utility residual `delta` for V4 Student models (`None` for v1/v2/v3).
    pub fn utility_residual(&self, obs: &CanonicalObs, base_u: Option<[f32; 4]>) -> Option<[f32; 4]> {
        if !self.is_v4() {
            return None;
        }
        let h3 = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h3 <= 512 {
            &mut qz_stack[..h3]
        } else {
            qz_heap.resize(h3, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        Some(self.eval_utility_residual_from_qz(obs, q_z, base_u))
    }

    /// Zero-alloc evaluation of the optional V4 Student unified belief head (`[52 * 3 = 156]`).
    /// Returns `false` if this model has no belief head.
    pub fn belief_logits_into(
        &self,
        obs: &CanonicalObs,
        out: &mut [f32; NUM_BELIEF_LOGITS],
    ) -> bool {
        if !self.has_belief {
            return false;
        }
        let h3 = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h3 <= 512 {
            &mut qz_stack[..h3]
        } else {
            qz_heap.resize(h3, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        self.model
            .affine_q_into(10, q_z, out)
            .expect("play v4 belief head");
        true
    }

    /// Hot path for opponent rollouts: policy head only, no value head and no
    /// outcome composition (§2.1).
    #[inline]
    fn masked_softmax_52(logits: &[f32; 52], mask: u64) -> ([f32; 52], Option<usize>) {
        let mut probs = [0.0f32; 52];
        let mut m = f32::NEG_INFINITY;
        let mut best: Option<usize> = None;
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if best.is_none() || logits[c] > m {
                m = logits[c];
                best = Some(c);
            }
        }
        if m.is_finite() {
            let mut s = 0.0f32;
            let mut bits = mask;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = (logits[c] - m).exp();
                probs[c] = e;
                s += e;
            }
            if s > 0.0 {
                let inv = 1.0 / s;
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

    pub fn policy_only(&self, obs: &CanonicalObs) -> PolicyOutput {
        let h_out = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h_out <= 512 {
            &mut qz_stack[..h_out]
        } else {
            qz_heap.resize(h_out, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        let logits = self.policy_logits_from_qz(obs, q_z);
        let (probs, best_card) = Self::masked_softmax_52(&logits, obs.legal_mask());
        PolicyOutput {
            logits,
            probs,
            best_card,
        }
    }

    /// Full path: policy + composed value (relative seats), zero-alloc quantized trunk.
    /// For V4 Student models, automatically applies the direct match-utility residual
    /// (`util_res_h -> util_res_out -> compose_utility_residual`) on top of the 144-bucket base.
    pub fn policy_value(
        &self,
        obs: &CanonicalObs,
        cache: &UtilityExpectationCache,
        my_seat: usize,
    ) -> PlayValueOutput {
        self.policy_value_belief(obs, cache, my_seat).0
    }

    /// Single-trunk evaluation of policy + composed value + optional V4 unified belief head.
    pub fn policy_value_belief(
        &self,
        obs: &CanonicalObs,
        cache: &UtilityExpectationCache,
        my_seat: usize,
    ) -> (PlayValueOutput, Option<[f32; NUM_BELIEF_LOGITS]>) {
        let h_out = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h_out <= 512 {
            &mut qz_stack[..h_out]
        } else {
            qz_heap.resize(h_out, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        let logits = self.policy_logits_from_qz(obs, q_z);
        let (p, _) = Self::masked_softmax_52(&logits, obs.legal_mask());
        let mut vlogits = [0.0f32; 149];
        self.model
            .affine_q_into(self.value_desc(), q_z, &mut vlogits)
            .expect("play value head");
        let mut class = [0f32; 5];
        class.copy_from_slice(&vlogits[..5]);
        let mut comp = [0f32; 144];
        comp.copy_from_slice(&vlogits[5..]);
        let ctx = outcome_context_from_obs(obs);
        let base_u = compose_value(&class, &comp, &ctx, cache, my_seat);
        let value = if self.is_v4()
            && UtilityComposeMode::for_objective(cache.objective())
                == UtilityComposeMode::for_objective(self.rules.objective())
        {
            let mode = UtilityComposeMode::for_objective(cache.objective());
            if self.util_res_flags != 0 {
                let delta = self.eval_utility_residual_from_qz(obs, q_z, Some(base_u));
                compose_utility_residual(delta, base_u, mode)
            } else {
                let delta = self.eval_utility_residual_from_qz(obs, q_z, None);
                let uniform_base = match mode {
                    UtilityComposeMode::Simplex => [0.25; 4],
                    UtilityComposeMode::Logit => [0.5; 4],
                };
                compose_utility_residual(delta, uniform_base, mode)
            }
        } else {
            base_u
        };
        let belief = if self.has_belief {
            let mut b = [0.0f32; NUM_BELIEF_LOGITS];
            self.model
                .affine_q_into(10, q_z, &mut b)
                .expect("play v4 belief head");
            Some(b)
        } else {
            None
        };
        (
            PlayValueOutput {
                policy_probs: p,
                policy_logits: logits,
                value_logits: vlogits,
                value_rel: value,
            },
            belief,
        )
    }

    /// Zero-alloc fast rollout argmax: evaluates ONLY legal card rows (via `affine_q_mask_into`)
    /// and skips `exp()` softmax. Bit-exact argmax with `policy_only`.
    pub fn best_legal_card(&self, obs: &CanonicalObs) -> Option<usize> {
        let mask = obs.legal_mask();
        if mask == 0 {
            return None;
        }
        if mask.is_power_of_two() {
            return Some(mask.trailing_zeros() as usize);
        }
        let h_out = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h_out <= 512 {
            &mut qz_stack[..h_out]
        } else {
            qz_heap.resize(h_out, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        let mut logits = [f32::NEG_INFINITY; 52];
        self.model
            .affine_q_mask_into(self.policy_desc(), q_z, mask, &mut logits)
            .expect("play policy head");
        if self.has_tactical {
            let mut g = [0.0f32; NUM_PLAY_TACTICAL_FEATURES];
            self.model
                .affine_q_into(self.tactical_desc(), q_z, &mut g)
                .expect("play tactical head");
            add_tactical_dots_into(obs, &g, mask, &mut logits);
        }
        let mut best_c = None;
        let mut best_v = f32::NEG_INFINITY;
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            if best_c.is_none() || logits[c] > best_v {
                best_v = logits[c];
                best_c = Some(c);
            }
        }
        best_c
    }

    /// Zero-alloc value-leaf path: runs quantized trunk + value head (+ V4 utility residual if v4)
    /// ONLY, skipping the 52-row policy head, 24-dim tactical head, and softmax.
    /// Bit-exact with `policy_value().value_rel`.
    pub fn value_only(
        &self,
        obs: &CanonicalObs,
        cache: &UtilityExpectationCache,
        my_seat: usize,
    ) -> [f32; 4] {
        let h_out = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h_out <= 512 {
            &mut qz_stack[..h_out]
        } else {
            qz_heap.resize(h_out, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        let mut vlogits = [0.0f32; 149];
        self.model
            .affine_q_into(self.value_desc(), q_z, &mut vlogits)
            .expect("play value head");
        let mut class = [0f32; 5];
        class.copy_from_slice(&vlogits[..5]);
        let mut comp = [0f32; 144];
        comp.copy_from_slice(&vlogits[5..]);
        let ctx = outcome_context_from_obs(obs);
        let base_u = compose_value(&class, &comp, &ctx, cache, my_seat);
        if self.is_v4()
            && UtilityComposeMode::for_objective(cache.objective())
                == UtilityComposeMode::for_objective(self.rules.objective())
        {
            let mode = UtilityComposeMode::for_objective(cache.objective());
            if self.util_res_flags != 0 {
                let delta = self.eval_utility_residual_from_qz(obs, q_z, Some(base_u));
                compose_utility_residual(delta, base_u, mode)
            } else {
                let delta = self.eval_utility_residual_from_qz(obs, q_z, None);
                let uniform_base = match mode {
                    UtilityComposeMode::Simplex => [0.25; 4],
                    UtilityComposeMode::Logit => [0.5; 4],
                };
                compose_utility_residual(delta, uniform_base, mode)
            }
        } else {
            base_u
        }
    }
}

#[derive(Clone, Debug)]
pub struct PolicyOutput {
    pub logits: [f32; 52],
    pub probs: [f32; 52],
    pub best_card: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct PlayValueOutput {
    pub policy_probs: [f32; 52],
    pub policy_logits: [f32; 52],
    pub value_logits: [f32; 149],
    pub value_rel: [f32; 4],
}

// ===========================================================================
// §3 · 286-pass ranker
// ===========================================================================

/// Lexicographic triple enumeration by position in the ascending 13-card hand:
/// `i=0..10, j=i+1..11, k=j+1..12`.
pub fn pass_triples() -> [[usize; 3]; NUM_TRIPLES] {
    let mut out = [[0usize; 3]; NUM_TRIPLES];
    let mut n = 0usize;
    for i in 0..=10 {
        for j in (i + 1)..=11 {
            for k in (j + 1)..=12 {
                out[n] = [i, j, k];
                n += 1;
            }
        }
    }
    debug_assert_eq!(n, NUM_TRIPLES);
    out
}

/// The 16 exact binary interaction features `f(T)` (§3).
pub fn interaction_features(hand: &[u8; 13], triple: [usize; 3]) -> [f32; 16] {
    let mut in_t = [false; 13];
    for &p in &triple {
        in_t[p] = true;
    }
    let card = |pos: usize| hand[pos] as usize;
    let suit_of = |c: usize| c / 13;
    let mut count_h = [0i32; 4];
    let mut count_k = [0i32; 4];
    for pos in 0..13 {
        let s = suit_of(card(pos));
        count_h[s] += 1;
        if !in_t[pos] {
            count_k[s] += 1;
        }
    }
    let t_cards = [card(triple[0]), card(triple[1]), card(triple[2])];
    let mut k_cards = [0usize; 10];
    let mut ki = 0usize;
    for pos in 0..13 {
        if !in_t[pos] {
            k_cards[ki] = card(pos);
            ki += 1;
        }
    }
    let mut f = [0f32; 16];
    for s in 0..4 {
        f[s] = f32::from(count_h[s] > 0 && count_k[s] == 0);
        f[4 + s] = f32::from(count_h[s] >= 2 && count_k[s] == 1);
    }
    let qs = 36usize;
    let spades_below_q_in = |set: &[usize]| set.iter().filter(|&&c| c >= 26 && c < 36).count();
    let k_has_qs = k_cards.contains(&qs);
    let t_has_qs = t_cards.contains(&qs);
    f[8] = f32::from(k_has_qs && spades_below_q_in(&k_cards) == 0);
    f[9] = f32::from(k_has_qs && spades_below_q_in(&k_cards) == 1);
    f[10] = f32::from(t_has_qs && (t_cards.contains(&37) || t_cards.contains(&38)));
    f[11] = f32::from(t_has_qs && spades_below_q_in(&t_cards) > 0);
    f[12] = f32::from(t_cards.contains(&37) && t_cards.contains(&38));
    f[13] = f32::from(t_cards.iter().filter(|&&c| c >= 39).count() >= 2);
    f[14] = f32::from(t_cards.iter().filter(|&&c| c >= 49).count() >= 2);
    f[15] = f32::from(t_cards.iter().all(|&c| suit_of(c) == suit_of(t_cards[0])));
    f
}

/// Exact 24-dim `C <-> D`-invariant kept/passed triple profile in `[0, 1]`.
/// Bit-exact mirror of `compute_kept_profile_24` in `ml/pass_v4_transformer.py`:
/// - `0..4`:   kept suit lengths (`min(C,D)*0.1`, `max(C,D)*0.1`, `S*0.1`, `H*0.1`)
/// - `4..8`:   newly created voids (`n_minor_voids*0.5`, `any_minor_void`, `spade_void`, `heart_void`)
/// - `8..11`:  newly created singletons (`n_minor_sing*0.5`, `spade_sing`, `heart_sing`)
/// - `11..15`: Q♠ structure (`kept_has_qs`, `passed_has_qs`, `kept_spades_below_qs*0.1`, `passed_spades_below_qs/3`)
/// - `15..19`: K♠/A♠ structure (`kept_has_ks`, `kept_has_as`, `passed_has_ks`, `passed_has_as`)
/// - `19..21`: Heart danger (`passed_hearts/3`, `passed_high_hearts/3` for Q♥/K♥/A♥)
/// - `21..24`: Suit coherence (`all_same_suit`, `any_same_suit_pair`, `passed_same_minor_pair`)
pub fn compute_kept_profile_24(
    hand: &[u8; 13],
    triple: [usize; 3],
) -> [f32; NUM_KEPT_PROFILE_FEATS] {
    let pre = PassHandPrecomp::new(hand);
    pre.kept_profile_24(triple)
}

/// Precomputed hand invariants for zero-allocation 286-triple evaluation.
struct PassHandPrecomp {
    cards: [u8; 13],
    suits: [u8; 13],
    count_h: [u8; 4],
    h_has_qs: bool,
    h_has_ks: bool,
    h_has_as: bool,
    h_sp_below: u8,
}

/// Exact `quantize_activation(k as f32 * 0.1)` lookup for `k in 0..=10`.
const Q_TENTH: [i8; 11] = [0, 13, 25, 38, 51, 64, 76, 89, 102, 114, 127];
/// Exact `quantize_activation(k as f32 / 3.0)` lookup for `k in 0..=3`.
const Q_THIRD: [i8; 4] = [0, 42, 85, 127];
/// Exact `quantize_activation(k as f32 * 0.5)` lookup for `k in 0..=2`.
const Q_HALF: [i8; 3] = [0, 64, 127];

impl PassHandPrecomp {
    #[inline]
    fn new(hand: &[u8; 13]) -> Self {
        let mut suits = [0u8; 13];
        let mut count_h = [0u8; 4];
        let mut h_has_qs = false;
        let mut h_has_ks = false;
        let mut h_has_as = false;
        let mut h_sp_below = 0u8;
        for p in 0..13usize {
            let c = hand[p];
            let s = c / 13;
            suits[p] = s;
            count_h[s as usize] += 1;
            if c == 36 {
                h_has_qs = true;
            } else if c == 37 {
                h_has_ks = true;
            } else if c == 38 {
                h_has_as = true;
            } else if (26..36).contains(&c) {
                h_sp_below += 1;
            }
        }
        Self {
            cards: *hand,
            suits,
            count_h,
            h_has_qs,
            h_has_ks,
            h_has_as,
            h_sp_below,
        }
    }

    /// Exact dot product `dot(g[0..16], interaction_features(hand, triple))` reusing hand invariants.
    #[inline]
    fn interaction_dot(&self, g: &[f32; 16], triple: [usize; 3]) -> f32 {
        let [i, j, k] = triple;
        let c0 = self.cards[i];
        let c1 = self.cards[j];
        let c2 = self.cards[k];
        let s0 = self.suits[i] as usize;
        let s1 = self.suits[j] as usize;
        let s2 = self.suits[k] as usize;
        let mut count_t = [0u8; 4];
        count_t[s0] += 1;
        count_t[s1] += 1;
        count_t[s2] += 1;

        let mut acc = 0.0f32;
        for s in 0..4usize {
            let hc = self.count_h[s];
            let kc = hc - count_t[s];
            if hc > 0 && kc == 0 {
                acc += g[s];
            }
            if hc >= 2 && kc == 1 {
                acc += g[4 + s];
            }
        }
        let t_has_qs = c0 == 36 || c1 == 36 || c2 == 36;
        let t_has_ks = c0 == 37 || c1 == 37 || c2 == 37;
        let t_has_as = c0 == 38 || c1 == 38 || c2 == 38;
        let p_sp_below = u8::from((26..36).contains(&c0))
            + u8::from((26..36).contains(&c1))
            + u8::from((26..36).contains(&c2));
        let k_has_qs = self.h_has_qs && !t_has_qs;
        if k_has_qs {
            let k_sp_below = self.h_sp_below - p_sp_below;
            if k_sp_below == 0 {
                acc += g[8];
            } else if k_sp_below == 1 {
                acc += g[9];
            }
        }
        if t_has_qs && (t_has_ks || t_has_as) {
            acc += g[10];
        }
        if t_has_qs && p_sp_below > 0 {
            acc += g[11];
        }
        if t_has_ks && t_has_as {
            acc += g[12];
        }
        if count_t[3] >= 2 {
            acc += g[13];
        }
        let p_hi_hearts = u8::from(c0 >= 49) + u8::from(c1 >= 49) + u8::from(c2 >= 49);
        if p_hi_hearts >= 2 {
            acc += g[14];
        }
        if s0 == s1 && s1 == s2 {
            acc += g[15];
        }
        acc
    }

    #[inline]
    fn kept_profile_24(&self, triple: [usize; 3]) -> [f32; NUM_KEPT_PROFILE_FEATS] {
        let [i, j, k] = triple;
        let c0 = self.cards[i];
        let c1 = self.cards[j];
        let c2 = self.cards[k];
        let s0 = self.suits[i] as usize;
        let s1 = self.suits[j] as usize;
        let s2 = self.suits[k] as usize;
        let mut count_t = [0u8; 4];
        count_t[s0] += 1;
        count_t[s1] += 1;
        count_t[s2] += 1;

        let hc = self.count_h[0];
        let hd = self.count_h[1];
        let hs = self.count_h[2];
        let hh = self.count_h[3];
        let kc = hc - count_t[0];
        let kd = hd - count_t[1];
        let ks = hs - count_t[2];
        let kh = hh - count_t[3];

        let void_c = hc > 0 && kc == 0;
        let void_d = hd > 0 && kd == 0;
        let sing_c = hc >= 2 && kc == 1;
        let sing_d = hd >= 2 && kd == 1;

        let p_has_qs = c0 == 36 || c1 == 36 || c2 == 36;
        let p_has_ks = c0 == 37 || c1 == 37 || c2 == 37;
        let p_has_as = c0 == 38 || c1 == 38 || c2 == 38;
        let p_sp_below = u8::from((26..36).contains(&c0))
            + u8::from((26..36).contains(&c1))
            + u8::from((26..36).contains(&c2));
        let k_sp_below = self.h_sp_below - p_sp_below;
        let p_hi_hearts = u8::from(c0 >= 49) + u8::from(c1 >= 49) + u8::from(c2 >= 49);

        [
            (kc.min(kd) as f32) * 0.1,
            (kc.max(kd) as f32) * 0.1,
            (ks as f32) * 0.1,
            (kh as f32) * 0.1,
            ((u8::from(void_c) + u8::from(void_d)) as f32) * 0.5,
            f32::from(void_c || void_d),
            f32::from(hs > 0 && ks == 0),
            f32::from(hh > 0 && kh == 0),
            ((u8::from(sing_c) + u8::from(sing_d)) as f32) * 0.5,
            f32::from(hs >= 2 && ks == 1),
            f32::from(hh >= 2 && kh == 1),
            f32::from(self.h_has_qs && !p_has_qs),
            f32::from(p_has_qs),
            (k_sp_below as f32) * 0.1,
            (p_sp_below as f32) / 3.0,
            f32::from(self.h_has_ks && !p_has_ks),
            f32::from(self.h_has_as && !p_has_as),
            f32::from(p_has_ks),
            f32::from(p_has_as),
            (count_t[3] as f32) / 3.0,
            (p_hi_hearts as f32) / 3.0,
            f32::from(s0 == s1 && s1 == s2),
            f32::from(s0 == s1 || s1 == s2 || s0 == s2),
            f32::from(count_t[0] >= 2 || count_t[1] >= 2),
        ]
    }

    /// Direct quantized `kept_profile_24` padded to 32 bytes (trailing 8 zeros) for single-vector
    /// AVX2/NEON INT8 dot products. Bit-exact with `quantize_activation(kept_profile_24(triple)[m])`.
    #[inline]
    fn kept_profile_24_q32(&self, triple: [usize; 3]) -> [i8; 32] {
        let [i, j, k] = triple;
        let c0 = self.cards[i];
        let c1 = self.cards[j];
        let c2 = self.cards[k];
        let s0 = self.suits[i] as usize;
        let s1 = self.suits[j] as usize;
        let s2 = self.suits[k] as usize;
        let mut count_t = [0u8; 4];
        count_t[s0] += 1;
        count_t[s1] += 1;
        count_t[s2] += 1;

        let hc = self.count_h[0];
        let hd = self.count_h[1];
        let hs = self.count_h[2];
        let hh = self.count_h[3];
        let kc = (hc - count_t[0]) as usize;
        let kd = (hd - count_t[1]) as usize;
        let ks = (hs - count_t[2]) as usize;
        let kh = (hh - count_t[3]) as usize;

        let void_c = hc > 0 && kc == 0;
        let void_d = hd > 0 && kd == 0;
        let sing_c = hc >= 2 && kc == 1;
        let sing_d = hd >= 2 && kd == 1;

        let p_has_qs = c0 == 36 || c1 == 36 || c2 == 36;
        let p_has_ks = c0 == 37 || c1 == 37 || c2 == 37;
        let p_has_as = c0 == 38 || c1 == 38 || c2 == 38;
        let p_sp_below = (u8::from((26..36).contains(&c0))
            + u8::from((26..36).contains(&c1))
            + u8::from((26..36).contains(&c2))) as usize;
        let k_sp_below = (self.h_sp_below as usize) - p_sp_below;
        let p_hi_hearts =
            (u8::from(c0 >= 49) + u8::from(c1 >= 49) + u8::from(c2 >= 49)) as usize;

        let qb = |b: bool| -> i8 { if b { 127 } else { 0 } };
        let mut out = [0i8; 32];
        out[0] = Q_TENTH[kc.min(kd)];
        out[1] = Q_TENTH[kc.max(kd)];
        out[2] = Q_TENTH[ks];
        out[3] = Q_TENTH[kh];
        out[4] = Q_HALF[usize::from(void_c) + usize::from(void_d)];
        out[5] = qb(void_c || void_d);
        out[6] = qb(hs > 0 && ks == 0);
        out[7] = qb(hh > 0 && kh == 0);
        out[8] = Q_HALF[usize::from(sing_c) + usize::from(sing_d)];
        out[9] = qb(hs >= 2 && ks == 1);
        out[10] = qb(hh >= 2 && kh == 1);
        out[11] = qb(self.h_has_qs && !p_has_qs);
        out[12] = qb(p_has_qs);
        out[13] = Q_TENTH[k_sp_below];
        out[14] = Q_THIRD[p_sp_below];
        out[15] = qb(self.h_has_ks && !p_has_ks);
        out[16] = qb(self.h_has_as && !p_has_as);
        out[17] = qb(p_has_ks);
        out[18] = qb(p_has_as);
        out[19] = Q_THIRD[count_t[3] as usize];
        out[20] = Q_THIRD[p_hi_hearts];
        out[21] = qb(s0 == s1 && s1 == s2);
        out[22] = qb(s0 == s1 || s1 == s2 || s0 == s2);
        out[23] = qb(count_t[0] >= 2 || count_t[1] >= 2);
        out
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum PassArch {
    /// 5-descriptor pass ranker (`bag`, `context`, `single`, `interaction`, `pair`),
    /// covering classic v3 (`64 -> 128`) and widened v4 compat (`128 -> 192`).
    V3Compat { bag_d: usize, ctx_d: usize },
    /// 8-descriptor V4 Student (`ARCH_ID_PASS_V4 = 0x0001_0013`):
    /// 5 core descriptors + zero-init 3-way `kept_24` CReLU synergy residual
    /// (`triple_ctx [R, ctx_d]`, `triple_kept [R, 24]`, `triple_out [1, R]`).
    V4TripleRes {
        bag_d: usize,
        ctx_d: usize,
        triple_res_dim: usize,
    },
}

const PASS_MIN_WIDTH: usize = 16;
const PASS_MAX_WIDTH: usize = 1024;
const PASS_TRIPLE_RES_MIN: usize = 8;
const PASS_TRIPLE_RES_MAX: usize = 256;

/// 286-pass neural ranker backed by the canonical `.ihbn` model.
/// Auto-detects both 5-descriptor v3/compat (`bag`, `context`, `single`, `interaction`, `pair`)
/// and 8-descriptor V4 Student (`ARCH_ID_PASS_V4`, adding `triple_ctx`, `triple_kept`, `triple_out`).
#[derive(Clone)]
pub struct PassRankerNet {
    pub model: IhbnModel,
    pub rules: ModelRules,
    arch: PassArch,
}

#[derive(Clone, Debug)]
pub struct PassScores {
    pub scores: [f32; NUM_TRIPLES],
    pub best_index: usize,
    pub best_triple: [usize; 3], // positions in the ascending hand
    pub best_cards: [u8; 3],     // global card ids
}

impl PassRankerNet {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        Self::from_ihbn_bytes(data)
    }

    /// Load from `.ihbn` bytes (auto-detects 5-descriptor v3/compat and 8-descriptor V4 Student).
    pub fn from_ihbn_bytes(data: &[u8]) -> Result<Self, String> {
        let model = IhbnModel::load(data).map_err(|e| e.0)?;
        if model.model_kind != MODEL_KIND_PASS {
            return Err(format!(
                "ihbn: model_kind {} != pass ({MODEL_KIND_PASS})",
                model.model_kind
            ));
        }
        let n_descs = model.descriptors().len();
        if n_descs != 5 && n_descs != 8 {
            return Err(format!(
                "pass: expected 5 (v3/compat) or 8 (v4 triple_res) descriptors, got {n_descs}"
            ));
        }
        if n_descs == 8 && model.arch_id != ARCH_ID_PASS_V4 {
            return Err(format!(
                "pass: 8-descriptor model requires arch_id {ARCH_ID_PASS_V4:#x}, got {:#x}",
                model.arch_id
            ));
        }
        if n_descs == 5 && model.arch_id != ARCH_ID_PASS_V3 && model.arch_id != ARCH_ID_PASS_V4 {
            return Err(format!(
                "pass: unsupported arch_id {:#x} for 5-descriptor pass model",
                model.arch_id
            ));
        }
        let d0 = model
            .descriptor(0)
            .map_err(|e| format!("ihbn: missing bag descriptor: {e}"))?;
        let d1 = model
            .descriptor(1)
            .map_err(|e| format!("ihbn: missing context descriptor: {e}"))?;
        let bag_d = d0.cols;
        let ctx_d = d1.rows;
        if !(PASS_MIN_WIDTH..=PASS_MAX_WIDTH).contains(&bag_d)
            || !(PASS_MIN_WIDTH..=PASS_MAX_WIDTH).contains(&ctx_d)
        {
            return Err(format!(
                "pass: bag_d={bag_d} or ctx_d={ctx_d} out of supported range [{PASS_MIN_WIDTH}..={PASS_MAX_WIDTH}]"
            ));
        }
        check_desc_op(&model, 0, OP_EMBED_BAG, PASS_BAG_ROWS, bag_d, "bag")?;
        check_desc_op(&model, 1, OP_AFFINE, ctx_d, bag_d, "context")?;
        check_desc_op(&model, 2, OP_AFFINE, 52, ctx_d, "single")?;
        check_desc_op(&model, 3, OP_AFFINE, 16, ctx_d, "interaction")?;
        check_desc_op(&model, 4, OP_AFFINE, PAIR_MATRIX_ROWS, ctx_d, "pair")?;

        let arch = if n_descs == 8 {
            let d5 = model
                .descriptor(5)
                .map_err(|e| format!("ihbn: missing triple_ctx descriptor: {e}"))?;
            let r_dim = d5.rows;
            if !(PASS_TRIPLE_RES_MIN..=PASS_TRIPLE_RES_MAX).contains(&r_dim) {
                return Err(format!(
                    "pass: triple_res_dim={r_dim} out of supported range [{PASS_TRIPLE_RES_MIN}..={PASS_TRIPLE_RES_MAX}]"
                ));
            }
            check_desc_op(&model, 5, OP_AFFINE, r_dim, ctx_d, "triple_ctx")?;
            check_desc_op(
                &model,
                6,
                OP_AFFINE,
                r_dim,
                NUM_KEPT_PROFILE_FEATS,
                "triple_kept",
            )?;
            check_desc_op(&model, 7, OP_AFFINE, 1, r_dim, "triple_out")?;
            PassArch::V4TripleRes {
                bag_d,
                ctx_d,
                triple_res_dim: r_dim,
            }
        } else {
            PassArch::V3Compat { bag_d, ctx_d }
        };

        let rules = ModelRules::from_u32(model.rules_id)
            .ok_or_else(|| format!("ihbn: unknown rules_id {}", model.rules_id))?;
        Ok(Self { model, rules, arch })
    }

    #[inline]
    pub fn is_v4(&self) -> bool {
        self.model.arch_id == ARCH_ID_PASS_V4
    }

    #[inline]
    pub fn has_triple_res(&self) -> bool {
        matches!(self.arch, PassArch::V4TripleRes { .. })
    }

    /// `(bag_d, ctx_d, optional_triple_res_dim)`.
    #[inline]
    pub fn widths(&self) -> (usize, usize, Option<usize>) {
        match self.arch {
            PassArch::V3Compat { bag_d, ctx_d } => (bag_d, ctx_d, None),
            PassArch::V4TripleRes {
                bag_d,
                ctx_d,
                triple_res_dim,
            } => (bag_d, ctx_d, Some(triple_res_dim)),
        }
    }

    #[inline]
    fn eval_trunk_q(&self, obs: &CanonicalObs, q_z: &mut [i8]) {
        let (bag_d, ctx_d, _) = self.widths();
        debug_assert_eq!(q_z.len(), ctx_d);
        let mut rows = [0usize; MAX_PASS_SPARSE_INDICES];
        let n_rows = sparse_indices_pass_buf(obs, &mut rows);
        let mut acc_bag = [0i32; PASS_MAX_WIDTH];
        let mut q_bag = [0i8; PASS_MAX_WIDTH];
        self.model
            .embedding_bag_crelu_quantized_into(
                0,
                &rows[..n_rows],
                &mut acc_bag[..bag_d],
                &mut q_bag[..bag_d],
            )
            .expect("pass bag embedding");
        self.model
            .affine_crelu_quantized_into(1, &q_bag[..bag_d], q_z)
            .expect("pass context");
    }

    pub fn trunk(&self, obs: &CanonicalObs) -> Vec<f32> {
        let mut rows = [0usize; MAX_PASS_SPARSE_INDICES];
        let n_rows = sparse_indices_pass_buf(obs, &mut rows);
        let h = self
            .model
            .embedding_bag(0, &rows[..n_rows])
            .expect("pass bag embedding");
        self.model.affine_crelu(1, &h).expect("pass context")
    }

    /// Gathered pair scores for the 78 pairs of this hand, in `(i,j)` position
    /// order. Only 78 rows of the `3*1326` matrix are touched (§3).
    pub fn pair_scores_gathered(&self, z: &[f32], hand: &[u8; 13], dir: usize) -> [f32; NUM_PAIRS] {
        let dir_safe = dir.min(2);
        let mut rows = [0usize; NUM_PAIRS];
        let mut n = 0usize;
        for i in 0..13 {
            for j in (i + 1)..13 {
                rows[n] = pair_row(dir_safe, hand[i] as usize, hand[j] as usize);
                n += 1;
            }
        }
        let mut qz = [0i8; PASS_MAX_WIDTH];
        for (dst, &v) in qz[..z.len()].iter_mut().zip(z.iter()) {
            *dst = quantize_activation(v) as i8;
        }
        let mut out = [0f32; NUM_PAIRS];
        self.model
            .affine_gather_rows_q_into(4, &qz[..z.len()], &rows, &mut out)
            .expect("pass pair gather");
        out
    }

    /// Full `3*1326` reference matmul (test/parity only).
    pub fn pair_scores_full(&self, z: &[f32]) -> Vec<f32> {
        self.model.affine(4, z).expect("pass pair full")
    }

    /// Zero-allocation INT8 SIMD 3-way `kept_24` CReLU residual over all 286 triples:
    /// `res[t] = triple_out(crelu(triple_ctx(z) + triple_kept(kept_24(t))))`.
    fn add_v4_triple_residual(
        &self,
        q_z: &[i8],
        pre: &PassHandPrecomp,
        triples: &[[usize; 3]; NUM_TRIPLES],
        r_dim: usize,
        scores: &mut [f32; NUM_TRIPLES],
    ) {
        let mut g_ctx = [0.0f32; PASS_TRIPLE_RES_MAX];
        self.model
            .affine_q_into(5, q_z, &mut g_ctx[..r_dim])
            .expect("pass triple_ctx");

        let d6 = *self.model.descriptor(6).expect("pass triple_kept");
        let d7 = *self.model.descriptor(7).expect("pass triple_out");

        // Pre-pad each 24-byte weight row of `triple_kept` to 32 bytes (trailing 8 zeros) on stack
        // so AVX2 / NEON `sdot` executes a single full-width vector with zero tail loop.
        let mut w6_pad = [[0i8; 32]; PASS_TRIPLE_RES_MAX];
        let mut s6 = [0.0f32; PASS_TRIPLE_RES_MAX];
        let mut b6 = [0.0f32; PASS_TRIPLE_RES_MAX];
        for r in 0..r_dim {
            w6_pad[r][..NUM_KEPT_PROFILE_FEATS].copy_from_slice(self.model.q_row(&d6, r));
            s6[r] = self.model.scale(&d6, r);
            b6[r] = self.model.bias(&d6, r);
        }

        let w7 = self.model.q_row(&d7, 0);
        let s7 = self.model.scale(&d7, 0);
        let b7 = self.model.bias(&d7, 0);

        let _ = (dot4x4_i8_signed_rhs127, dot4x2_i8_signed_rhs127, dot4_i8_signed_rhs127);

        let mut t = 0usize;
        #[cfg(target_arch = "aarch64")]
        while t + 4 <= NUM_TRIPLES {
            let x0 = pre.kept_profile_24_q32(triples[t]);
            let x1 = pre.kept_profile_24_q32(triples[t + 1]);
            let x2 = pre.kept_profile_24_q32(triples[t + 2]);
            let x3 = pre.kept_profile_24_q32(triples[t + 3]);
            let mut qh = [[0i8; PASS_TRIPLE_RES_MAX]; 4];
            let mut r = 0usize;
            while r + 4 <= r_dim {
                let dots = dot4x4_i8_signed_rhs127(
                    &w6_pad[r],
                    &w6_pad[r + 1],
                    &w6_pad[r + 2],
                    &w6_pad[r + 3],
                    &x0,
                    &x1,
                    &x2,
                    &x3,
                );
                for dr in 0..4 {
                    let row = r + dr;
                    let sr = s6[row];
                    let br = b6[row];
                    let gc = g_ctx[row];
                    for dt in 0..4 {
                        let g_kp = br + (dots[dr][dt] as f32) * sr / 127.0;
                        qh[dt][row] = quantize_activation(crelu(gc + g_kp)) as i8;
                    }
                }
                r += 4;
            }
            while r < r_dim {
                let sr = s6[r];
                let br = b6[r];
                let gc = g_ctx[r];
                let xs = [&x0, &x1, &x2, &x3];
                for dt in 0..4 {
                    let dot = dot_i8(&w6_pad[r], xs[dt]);
                    let g_kp = br + (dot as f32) * sr / 127.0;
                    qh[dt][r] = quantize_activation(crelu(gc + g_kp)) as i8;
                }
                r += 1;
            }
            for dt in 0..4 {
                let dot7 = dot_i8(w7, &qh[dt][..r_dim]);
                scores[t + dt] += b7 + (dot7 as f32) * s7 / 127.0;
            }
            t += 4;
        }

        while t + 2 <= NUM_TRIPLES {
            let x0 = pre.kept_profile_24_q32(triples[t]);
            let x1 = pre.kept_profile_24_q32(triples[t + 1]);
            let mut qh0 = [0i8; PASS_TRIPLE_RES_MAX];
            let mut qh1 = [0i8; PASS_TRIPLE_RES_MAX];
            let mut r = 0usize;
            while r + 4 <= r_dim {
                let dots = dot4x2_i8_signed_rhs127(
                    &w6_pad[r],
                    &w6_pad[r + 1],
                    &w6_pad[r + 2],
                    &w6_pad[r + 3],
                    &x0,
                    &x1,
                );
                for dr in 0..4 {
                    let row = r + dr;
                    let sr = s6[row];
                    let br = b6[row];
                    let gc = g_ctx[row];
                    let g_kp0 = br + (dots[dr][0] as f32) * sr / 127.0;
                    let g_kp1 = br + (dots[dr][1] as f32) * sr / 127.0;
                    qh0[row] = quantize_activation(crelu(gc + g_kp0)) as i8;
                    qh1[row] = quantize_activation(crelu(gc + g_kp1)) as i8;
                }
                r += 4;
            }
            while r < r_dim {
                let sr = s6[r];
                let br = b6[r];
                let gc = g_ctx[r];
                let d0 = dot_i8(&w6_pad[r], &x0);
                let d1 = dot_i8(&w6_pad[r], &x1);
                qh0[r] = quantize_activation(crelu(gc + (br + (d0 as f32) * sr / 127.0))) as i8;
                qh1[r] = quantize_activation(crelu(gc + (br + (d1 as f32) * sr / 127.0))) as i8;
                r += 1;
            }
            let dot7_0 = dot_i8(w7, &qh0[..r_dim]);
            let dot7_1 = dot_i8(w7, &qh1[..r_dim]);
            scores[t] += b7 + (dot7_0 as f32) * s7 / 127.0;
            scores[t + 1] += b7 + (dot7_1 as f32) * s7 / 127.0;
            t += 2;
        }

        while t < NUM_TRIPLES {
            let x0 = pre.kept_profile_24_q32(triples[t]);
            let mut qh0 = [0i8; PASS_TRIPLE_RES_MAX];
            let mut r = 0usize;
            while r + 4 <= r_dim {
                let dots = dot4_i8_signed_rhs127(
                    &w6_pad[r],
                    &w6_pad[r + 1],
                    &w6_pad[r + 2],
                    &w6_pad[r + 3],
                    &x0,
                );
                for dr in 0..4 {
                    let row = r + dr;
                    let g_kp = b6[row] + (dots[dr] as f32) * s6[row] / 127.0;
                    qh0[row] = quantize_activation(crelu(g_ctx[row] + g_kp)) as i8;
                }
                r += 4;
            }
            while r < r_dim {
                let d0 = dot_i8(&w6_pad[r], &x0);
                let g_kp = b6[r] + (d0 as f32) * s6[r] / 127.0;
                qh0[r] = quantize_activation(crelu(g_ctx[r] + g_kp)) as i8;
                r += 1;
            }
            let dot7_0 = dot_i8(w7, &qh0[..r_dim]);
            scores[t] += b7 + (dot7_0 as f32) * s7 / 127.0;
            t += 1;
        }
    }

    pub fn score_all(&self, obs: &CanonicalObs) -> PassScores {
        let mut hand = [0u8; 13];
        let mut n = 0usize;
        for c in 0..52u8 {
            if obs.cards[c as usize][0] != 0 {
                if n < 13 {
                    hand[n] = c;
                }
                n += 1;
            }
        }
        debug_assert_eq!(n, 13, "pass ranker needs a 13-card hand");
        self.score_all_from_hand(&hand, obs)
    }

    /// Zero-allocation INT8 SIMD evaluation of all 286 pass triples (both v3 5-desc and v4 8-desc).
    pub fn score_all_from_hand(&self, hand: &[u8; 13], obs: &CanonicalObs) -> PassScores {
        let dir = (obs.pass_dir() as usize).min(2);
        let (_, ctx_d, triple_res_dim) = self.widths();
        let mut qz_buf = [0i8; PASS_MAX_WIDTH];
        let q_z = &mut qz_buf[..ctx_d];
        self.eval_trunk_q(obs, q_z);

        let mut a = [0.0f32; 52];
        let mut g = [0.0f32; 16];
        self.model
            .affine_q_into(2, q_z, &mut a)
            .expect("pass single");
        self.model
            .affine_q_into(3, q_z, &mut g)
            .expect("pass interaction");

        let mut pair_rows = [0usize; NUM_PAIRS];
        let mut n = 0usize;
        for i in 0..13 {
            for j in (i + 1)..13 {
                pair_rows[n] = pair_row(dir, hand[i] as usize, hand[j] as usize);
                n += 1;
            }
        }
        let mut pairs = [0.0f32; NUM_PAIRS];
        self.model
            .affine_gather_rows_q_into(4, q_z, &pair_rows, &mut pairs)
            .expect("pass pair gather");

        let mut pair_of = [[0f32; 13]; 13];
        let mut p_idx = 0usize;
        for i in 0..13 {
            for j in (i + 1)..13 {
                pair_of[i][j] = pairs[p_idx];
                pair_of[j][i] = pairs[p_idx];
                p_idx += 1;
            }
        }

        let pre = PassHandPrecomp::new(hand);
        let triples = pass_triples();
        let mut scores = [0f32; NUM_TRIPLES];
        for (t, &triple) in triples.iter().enumerate() {
            let [i, j, k] = triple;
            scores[t] = a[hand[i] as usize]
                + a[hand[j] as usize]
                + a[hand[k] as usize]
                + pair_of[i][j]
                + pair_of[i][k]
                + pair_of[j][k]
                + pre.interaction_dot(&g, triple);
        }

        if let Some(r_dim) = triple_res_dim {
            self.add_v4_triple_residual(q_z, &pre, &triples, r_dim, &mut scores);
        }

        let mut best_index = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (t, &s) in scores.iter().enumerate() {
            if s > best_v {
                best_v = s;
                best_index = t;
            }
        }
        let bt = triples[best_index];
        PassScores {
            scores,
            best_index,
            best_triple: bt,
            best_cards: [hand[bt[0]], hand[bt[1]], hand[bt[2]]],
        }
    }

    /// Top-K triples by score as global card ids, highest first. Used to
    /// seed MC-Passer candidate sets in `GrandmasterBot`.
    pub fn top_k(&self, obs: &CanonicalObs, k: usize) -> Vec<([u8; 3], f32)> {
        let mut hand = [0u8; 13];
        let mut n = 0usize;
        for c in 0..52u8 {
            if obs.cards[c as usize][0] != 0 {
                if n < 13 {
                    hand[n] = c;
                }
                n += 1;
            }
        }
        let s = self.score_all_from_hand(&hand, obs);
        let triples = pass_triples();
        let mut order: Vec<usize> = (0..NUM_TRIPLES).collect();
        order.sort_by(|&a, &b| s.scores[b].total_cmp(&s.scores[a]));
        order
            .into_iter()
            .take(k.min(NUM_TRIPLES))
            .map(|idx| {
                let t = triples[idx];
                ([hand[t[0]], hand[t[1]], hand[t[2]]], s.scores[idx])
            })
            .collect()
    }

    /// All 286 legal pass triples with neural scores, sorted highest first.
    pub fn score_all_sorted(&self, obs: &CanonicalObs) -> Vec<([u8; 3], f32)> {
        self.top_k(obs, NUM_TRIPLES)
    }
}

// ===========================================================================
// Bot wrapper
// ===========================================================================

pub struct NnueBot {
    pub play: Option<PlayNet>,
    pub pass: Option<PassRankerNet>,
    cache: Mutex<Option<UtilityExpectationCache>>,
}

impl NnueBot {
    pub fn new(play: Option<PlayNet>, pass: Option<PassRankerNet>) -> Self {
        Self {
            play,
            pass,
            cache: Mutex::new(None),
        }
    }
    pub fn empty() -> Self {
        Self::new(None, None)
    }
    pub fn from_bytes(play: Option<&[u8]>, pass: Option<&[u8]>) -> Result<Self, String> {
        let play = match play {
            Some(b) => Some(PlayNet::load(b)?),
            None => None,
        };
        let pass = match pass {
            Some(b) => Some(PassRankerNet::load(b)?),
            None => None,
        };
        Ok(Self::new(play, pass))
    }
    pub fn rules_id(&self) -> ModelRules {
        self.play
            .as_ref()
            .map(|p| p.rules)
            .or_else(|| self.pass.as_ref().map(|p| p.rules))
            .unwrap_or(ModelRules::CardGamesIo100)
    }
    /// Build (once per score/target/rules key) and retain the utility cache.
    /// Deliberately does not clone the 1.7 MB cache out of the mutex.
    fn ensure_cache(&self, view: &PlayerView) {
        let mut guard = self.cache.lock().unwrap();
        if guard.as_ref().is_none_or(|c| !c.matches_view(view)) {
            *guard = Some(UtilityExpectationCache::for_view(view));
        }
    }
}

impl Bot for NnueBot {
    fn name(&self) -> &str {
        "nnue"
    }

    fn choose_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        if pass_dir != PassDirection::Hold {
            if let Some(net) = &self.pass {
                let obs = CanonicalObs::from_pass_hand(
                    seat,
                    hand,
                    pass_dir,
                    match_scores,
                    target_score,
                    net.rules,
                );
                let s = net.score_all(&obs);
                return [
                    Card(s.best_cards[0]),
                    Card(s.best_cards[1]),
                    Card(s.best_cards[2]),
                ];
            }
        }
        crate::bots::GreedyBot.choose_pass(seat, hand, pass_dir, match_scores, target_score)
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        if let Some(net) = &self.play {
            let obs = crate::search::pimc::rollout_observation(view, net.rules);
            // policy_only hot path; value head is not needed to pick the card.
            let out = net.policy_only(&obs);
            if let Some(c) = out.best_card {
                let card = Card(c as u8);
                if legal.contains(card) {
                    return card;
                }
            }
            // keep the cache warm so a later value query on this seat is hot
            self.ensure_cache(view);
        }
        crate::bots::GreedyBot.choose_play(view)
    }
}

// ===========================================================================
// tests
// ===========================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::OnceLock;

    // deterministic xorshift64* rng (no external state)
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % (n as u64)) as usize
        }
    }

    /// Build a valid random `.ihbn` container for the given layer shapes
    /// `(rows, cols, is_bag)` using the canonical `src/ml/ihbn.rs` layout
    /// (32-byte header, 32-byte descriptors, 16-aligned payloads, CRC-32).
    fn build_random_ihbn(
        rng: &mut Rng,
        kind: u8,
        rules: ModelRules,
        shapes: &[(usize, usize, bool)],
    ) -> Vec<u8> {
        use crate::ml::ihbn::crc32_ieee;
        let ndesc = shapes.len();
        let mut cursor = 32 + ndesc * 32;
        let mut descs: Vec<(usize, usize, bool, usize, usize, usize, usize)> = Vec::new();
        let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();
        for (rows, cols, is_bag) in shapes {
            let q: Vec<i8> = (0..rows * cols).map(|_| (rng.f32() * 60.0) as i8).collect();
            let nvec = if *is_bag { *cols } else { *rows };
            let scale = vec![0.01f32; nvec];
            let bias: Vec<f32> = (0..nvec).map(|_| rng.f32() * 0.02).collect();
            let mut offs = [0usize; 3];
            for (slot, chunk) in [
                q.iter().map(|&x| x as u8).collect::<Vec<_>>(),
                scale
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect::<Vec<_>>(),
                bias.iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect::<Vec<_>>(),
            ]
            .iter()
            .enumerate()
            {
                cursor = (cursor + 15) & !15;
                offs[slot] = cursor;
                payloads.push((cursor, chunk.clone()));
                cursor += chunk.len();
            }
            descs.push((
                *rows,
                *cols,
                *is_bag,
                offs[0],
                offs[1],
                offs[2],
                rows * cols,
            ));
        }
        let total = cursor;
        let mut file = vec![0u8; total];
        file[0..4].copy_from_slice(b"IHBN");
        file[4..6].copy_from_slice(&1u16.to_le_bytes());
        file[6] = kind;
        file[7] = 1;
        file[8..12].copy_from_slice(&crate::ml::obs::OBS_SCHEMA.to_le_bytes());
        file[12..16].copy_from_slice(&rules.as_u32().to_le_bytes());
        file[16..20].copy_from_slice(&(0x0001_0000u32 + kind as u32).to_le_bytes());
        file[20..24].copy_from_slice(&(ndesc as u32).to_le_bytes());
        file[24..28].copy_from_slice(&(total as u32).to_le_bytes());
        for (i, (rows, cols, is_bag, qo, so, bo, qlen)) in descs.iter().enumerate() {
            let o = 32 + i * 32;
            file[o..o + 2].copy_from_slice(&(i as u16).to_le_bytes());
            file[o + 2] = if *is_bag { 1 } else { 2 };
            file[o + 4..o + 8].copy_from_slice(&(*rows as u32).to_le_bytes());
            file[o + 8..o + 12].copy_from_slice(&(*cols as u32).to_le_bytes());
            file[o + 12..o + 16].copy_from_slice(&(*qo as u32).to_le_bytes());
            file[o + 16..o + 20].copy_from_slice(&(*so as u32).to_le_bytes());
            file[o + 20..o + 24].copy_from_slice(&(*bo as u32).to_le_bytes());
            file[o + 24..o + 28].copy_from_slice(&(*qlen as u32).to_le_bytes());
        }
        for (off, chunk) in &payloads {
            file[*off..off + chunk.len()].copy_from_slice(chunk);
        }
        let crc = crc32_ieee(&file[32..]);
        file[28..32].copy_from_slice(&crc.to_le_bytes());
        file
    }

    fn random_play_net(seed: u64) -> PlayNet {
        let mut rng = Rng(seed);
        let bytes = build_random_ihbn(
            &mut rng,
            crate::ml::ihbn::MODEL_KIND_PLAY,
            ModelRules::PlayOk75Pairwise,
            &[
                (PLAY_BAG_ROWS, 144, true),
                (128, 144, false),
                (96, 128, false),
                (52, 96, false),
                (NUM_VALUE_LOGITS, 96, false),
            ],
        );
        PlayNet::from_ihbn_bytes(&bytes).expect("random play net must load")
    }
    fn random_pass_net(seed: u64) -> PassRankerNet {
        let mut rng = Rng(seed);
        let bytes = build_random_ihbn(
            &mut rng,
            crate::ml::ihbn::MODEL_KIND_PASS,
            ModelRules::PlayOk75Pairwise,
            &[
                (PASS_BAG_ROWS, 64, true),
                (128, 64, false),
                (52, 128, false),
                (16, 128, false),
                (PAIR_MATRIX_ROWS, 128, false),
            ],
        );
        PassRankerNet::from_ihbn_bytes(&bytes).expect("random pass net must load")
    }

    fn test_cache() -> &'static UtilityExpectationCache {
        static CACHE: OnceLock<UtilityExpectationCache> = OnceLock::new();
        CACHE.get_or_init(|| {
            UtilityExpectationCache::new([70, -10, 85, 74], 75, ModelRules::PlayOk75Pairwise)
        })
    }

    fn test_view() -> PlayerView {
        let hand = CardSet(
            Card::parse("2C").unwrap().bit()
                | Card::parse("5C").unwrap().bit()
                | Card::parse("9D").unwrap().bit()
                | Card::parse("JC").unwrap().bit(),
        );
        let mut history = [crate::core::CompletedTrick::default(); 13];
        // trick 0: seat0 2C, seat1 5D, seat2 9H, seat3 QS -> winner seat3 (QS not lead suit; 5D wins? lead clubs, 2C only club -> seat0 wins) -> use plain winner 0
        history[0] = crate::core::CompletedTrick {
            leader: 0,
            winner: 0,
            points: 14,
            cards: [
                Card::parse("2C").unwrap(),
                Card::parse("5D").unwrap(),
                Card::parse("9H").unwrap(),
                Card::QUEEN_SPADES,
            ],
        };
        PlayerView {
            seat: 0,
            hand,
            initial_hand: hand,
            pass_dir: PassDirection::Left,
            passed_out: CardSet::from_card(Card::parse("AH").unwrap()),
            passed_to: Some(1),
            received: CardSet::from_card(Card::parse("3S").unwrap()),
            received_from: Some(3),
            played: CardSet::FULL.difference(hand),
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0, 0b0100, 0, 0],
            hand_sizes: [4, 3, 3, 2],
            only_penalty_trick0: [false, true, false, false],
            trick_idx: 3,
            trick_leader: 3,
            trick_cards: [
                Card::parse("7H").unwrap(),
                Card::parse("KD").unwrap(),
                Card::TWO_CLUBS,
                Card::TWO_CLUBS,
            ],
            trick_len: 1,
            hearts_broken: true,
            hand_points: [14, 0, 0, 0],
            match_scores: [-10, 40, 52, 60],
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            qs_breaks_hearts: true,
            history,
            history_len: 1,
        }
    }

    #[test]
    fn bag_row_counts_match_spec() {
        // Unified canonical layout from crate::ml::obs (Wave 2A).
        assert_eq!(PLAY_BAG_ROWS, 14272);
        assert_eq!(PASS_BAG_ROWS, 2936);
        assert_eq!(
            crate::ml::obs::GLOBAL_OFFSETS[53] + crate::ml::obs::GLOBAL_TABLE_SIZES[53],
            crate::ml::obs::GLOBAL_TABLE_ROWS
        );
        assert_eq!(crate::ml::obs::GLOBAL_TABLE_ROWS, 2884);
        // Binary planes 0,1,2,5 occupy BIN_PLANE_OFFSETS (0,52,104,156);
        // plane 5 must NOT collide with domain rows (208..572) via 5*52=260.
        assert_eq!(crate::ml::obs::BIN_PLANE_OFFSETS, [0, 52, 104, 156]);
        assert_eq!(crate::ml::obs::DOMAIN_OFFSET, 208);
        assert_eq!(crate::ml::obs::JOINT_OFFSET, 572);
        assert_eq!(crate::ml::obs::GLOBAL_BASE, 11388);
        // ModelRules: CardGamesIo100=1 (/100), PlayOk75Pairwise=2 (/50).
        assert_eq!(ModelRules::CardGamesIo100.as_u32(), 1);
        assert_eq!(ModelRules::PlayOk75Pairwise.as_u32(), 2);
    }

    #[test]
    fn encode_view_fields() {
        let mut v = test_view();
        v.trick_idx = v.history_len;
        v.passed_out.insert(Card::parse("TH").unwrap());
        v.passed_out.insert(Card::parse("JH").unwrap());
        let obs = encode_view_play(&v);
        // scores relative: seat0 first, -10 -> 32758 = 0x7FF6 -> bytes F6 7F
        assert_eq!(obs.globals[0], 0xF6);
        assert_eq!(obs.globals[1], 0x7F);
        assert_eq!(obs.globals[8], 75);
        assert_eq!(obs.phase(), 1);
        assert_eq!(obs.pass_dir(), 0);
        assert_eq!(obs.globals[34], 14, "completed hearts of seat0");
        assert_eq!(obs.globals[26 + 1], 1, "only-penalty trick0 for rel seat1");
        // played ordinal of 2C = 1, actor rel 0 -> col4 = 1
        assert_eq!(obs.cards[0][3], 1);
        assert_eq!(obs.cards[0][4], 1);
        // QS played ordinal 4
        assert_eq!(obs.cards[36][3], 4);
        // known outbound AH (card 51): col1=1, domain singleton for recipient rel1 -> bit0 = 1
        assert_eq!(obs.cards[51][1], 1);
        assert_eq!(obs.cards[51][6], 1);
        // hand card 2C has col0
        assert_eq!(obs.cards[0][0], 1);
        // current table points: 7H is 1 heart
        assert_eq!(obs.globals[53], 1);
        // bag rows: contains global rows and joint rows, count sane
        let mut rows = Vec::new();
        sparse_indices_play(&obs, &mut rows);
        assert!(rows.len() > 54);
        assert!(rows.iter().all(|&r| r < PLAY_BAG_ROWS));
    }

    #[test]
    fn reconnect_ordinals_and_outcome_context_keep_the_table_separate() {
        let v = test_view();
        assert!(v.history_len < v.trick_idx);
        let obs = encode_view_play(&v);
        let offset = 4 * (v.trick_idx - v.history_len);
        assert_eq!(obs.cards[v.history[0].cards[0].index()][3], offset + 1);
        assert_eq!(obs.globals[51], 4);
        assert_eq!(
            outcome_context_from_obs(&obs),
            outcome_context_from_view(&v)
        );
        assert!(crate::ml::encode_record_128(&obs, 0, 0, 0, 0).is_err());

        let mut end = CanonicalObs::default();
        end.globals[45] = 13;
        end.cards[51][3] = 52;
        assert_eq!(outcome_context_from_obs(&end).table_hearts, 0);
    }

    #[test]
    fn encode_prepass_is_pass_phase() {
        let hand = CardSet::FULL.difference(CardSet(0x1_FFFF_FFFF_FFFFu64 & !0u64)); // placeholder replaced below
        let _ = hand;
        let mut bits = 0u64;
        for c in [0u8, 5, 9, 13, 20, 26, 30, 33, 39, 44, 48, 50, 51] {
            bits |= 1u64 << c;
        }
        let obs = encode_prepass(
            CardSet(bits),
            2,
            PassDirection::Across,
            [10, 20, 30, 40],
            100,
        );
        assert_eq!(obs.phase(), 0);
        assert_eq!(obs.pass_dir(), 2);
        for c in 0..52 {
            assert_eq!(obs.cards[c][5], 0, "col5 zero at pass time");
            assert_eq!(obs.cards[c][6], 0, "col6 zero pre-pass");
        }
        assert_eq!(obs.globals[30], 13);
        assert_eq!(obs.hand_cards().len(), 13);
        let mut rows = Vec::new();
        crate::ml::sparse_indices_pass(&obs, &mut rows);
        assert!(rows.iter().all(|&r| r < PASS_BAG_ROWS));
    }

    #[test]
    fn ihbn_loader_rejects_bad_inputs() {
        assert!(PlayNet::from_ihbn_bytes(b"nope").is_err());
        assert!(PlayNet::from_ihbn_bytes(&[0u8; 64]).is_err());
        assert!(PassRankerNet::from_ihbn_bytes(&[0u8; 64]).is_err());
    }

    #[test]
    fn heart_distributions_sum_to_one() {
        for p in heart_distributions() {
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(p.iter().all(|&x| x > 0.0));
        }
    }

    #[test]
    fn outcome_total_mass_all_cases() {
        let mut rng = Rng(12345);
        let contexts: Vec<OutcomeContext> = vec![
            // nothing on table, queen free
            OutcomeContext::new(
                [3, 2, 1, 0],
                None,
                0,
                false,
                [true, false, false, false],
                false,
            ),
            // tabled hearts + tabled queen
            OutcomeContext::new(
                [2, 1, 0, 0],
                None,
                3,
                true,
                [true, true, false, false],
                false,
            ),
            // captured queen, 13 raw points on another seat already
            OutcomeContext::new(
                [13, 0, 0, 0],
                Some(2),
                0,
                false,
                [true, false, false, false],
                false,
            ),
            // R=0, all hearts captured
            OutcomeContext::new(
                [5, 4, 3, 1],
                Some(1),
                0,
                false,
                [true, false, false, false],
                false,
            ),
            // moon-shaped b (13 hearts with queen captor) -> deterministic moon
            OutcomeContext::new(
                [0, 0, 0, 13],
                Some(3),
                0,
                false,
                [true, false, false, false],
                false,
            ),
            // final trick, all four candidates, queen bundled
            OutcomeContext::new([4, 4, 3, 1], None, 1, true, [true, true, true, true], true),
            // final trick, queen already captured, hearts bundled
            OutcomeContext::new(
                [4, 4, 3, 1],
                Some(0),
                1,
                false,
                [true, true, false, false],
                true,
            ),
            // completed hearts only on one seat (moon still eligible)
            OutcomeContext::new(
                [6, 0, 0, 0],
                None,
                0,
                false,
                [true, false, false, false],
                false,
            ),
        ];
        for ctx in &contexts {
            for _ in 0..20 {
                let class: [f32; 5] = [rng.f32(), rng.f32(), rng.f32(), rng.f32(), rng.f32()];
                let mut comp = [0f32; 144];
                for v in comp.iter_mut() {
                    *v = rng.f32() * 3.0;
                }
                let d = outcome_distribution(&class, &comp, ctx);
                let mass = d.total_mass();
                assert!((mass - 1.0).abs() <= 2e-5, "mass {mass} ctx {ctx:?}");
                assert!(d.normal_prob >= 0.0 && d.moon_prob.iter().all(|&x| x >= 0.0));
                let alpha_sum: f32 = d.alpha.iter().sum();
                if d.normal_prob > 0.0 {
                    assert!((alpha_sum - 1.0).abs() <= 2e-5, "alpha sum {alpha_sum}");
                }
            }
        }
    }

    #[test]
    fn moon_eligibility_cases() {
        // hearts split across two seats -> no moon
        let ctx = OutcomeContext::new(
            [3, 2, 0, 0],
            None,
            0,
            false,
            [true, false, false, false],
            false,
        );
        assert_eq!(ctx.moon_eligible(), [false; 4]);
        // all completed hearts on seat 1, queen free -> only moon_1
        let ctx = OutcomeContext::new(
            [0, 5, 0, 0],
            None,
            0,
            false,
            [true, false, false, false],
            false,
        );
        assert_eq!(ctx.moon_eligible(), [false, true, false, false]);
        // tabled hearts bundled to w=2 and completed hearts on seat 2 -> moon_2 via w=2
        let ctx = OutcomeContext::new(
            [0, 0, 4, 0],
            None,
            2,
            false,
            [false, false, true, false],
            false,
        );
        assert!(ctx.moon_eligible()[2]);
        // queen captured by 0 kills moon_1
        let ctx = OutcomeContext::new(
            [0, 5, 0, 0],
            Some(0),
            0,
            false,
            [true, false, false, false],
            false,
        );
        assert!(!ctx.moon_eligible()[1]);
    }

    fn brute_allocations(r: u8) -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        for a in 0..=r {
            for b in 0..=(r - a) {
                for c in 0..=(r - a - b) {
                    out.push([a, b, c, r - a - b - c]);
                }
            }
        }
        out
    }

    #[test]
    fn cache_matches_brute_force_enumeration() {
        let cache = test_cache();
        assert_eq!(cache.tuple_count(), 2380);
        let p = heart_distributions();
        let mut rng = Rng(777);
        // test many (b,q,k), incl. R=0 and sum=13
        let mut cases: Vec<([u8; 4], usize, usize)> = Vec::new();
        for _ in 0..60 {
            let b = cache.tuples[rng.below(2380)];
            cases.push((b, rng.below(4), rng.below(9)));
        }
        cases.push(([13, 0, 0, 0], 0, 0)); // moon-shaped terminal
        cases.push(([13, 0, 0, 0], 1, 3)); // 13 on another seat than queen captor
        cases.push(([4, 3, 3, 3], 2, 8)); // sum 13
        cases.push(([0, 0, 0, 0], 3, 5)); // R=13
        for (b, q, k) in cases {
            let r = 13 - b.iter().sum::<u8>();
            // brute M and G (absolute seats; cache stores absolute)
            let mut m_brute = 0f32;
            let mut g_brute = [0f32; 4];
            let mut mass = 0f32;
            for d in brute_allocations(r) {
                let pmf = multinomial_log_pmf(
                    [d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32],
                    r,
                    p[k],
                )
                .exp();
                mass += pmf;
                let mut raw = b;
                for s in 0..4 {
                    raw[s] += d[s];
                }
                raw[q] += 13;
                let moon = (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                if !moon {
                    m_brute += pmf;
                    let u = utility_u01(cache.start_scores, raw, cache.target_score, cache.rules);
                    for j in 0..4 {
                        g_brute[j] += pmf * u[j];
                    }
                }
            }
            assert!((mass - 1.0).abs() <= 2e-5, "multinomial mass {mass}");
            let (m, g) = cache.component_abs(b, q, k);
            assert!(
                (m - m_brute).abs() <= 2e-5,
                "M {m} vs brute {m_brute} b={b:?} q={q} k={k}"
            );
            for j in 0..4 {
                assert!(
                    (g[j] - g_brute[j]).abs() <= 2e-5,
                    "G[{j}] {} vs brute {} b={b:?} q={q} k={k}",
                    g[j],
                    g_brute[j]
                );
            }
        }
    }

    #[test]
    fn cache_composition_matches_direct_enumeration() {
        let cache = test_cache();
        let mut rng = Rng(4242);
        let ctx = OutcomeContext::new(
            [3, 1, 0, 2],
            None,
            2,
            true,
            [true, true, false, true],
            false,
        );
        let class: [f32; 5] = [rng.f32(), rng.f32(), rng.f32(), rng.f32(), rng.f32()];
        let mut comp = [0f32; 144];
        for v in comp.iter_mut() {
            *v = rng.f32() * 2.0;
        }
        // direct enumeration over all raw outcomes under the predicted mixture
        let dist = outcome_distribution(&class, &comp, &ctx);
        assert!((dist.total_mass() - 1.0).abs() <= 2e-5);
        let p = heart_distributions();
        let r = ctx.residual_r();
        let mut direct = [0f32; 4];
        // normal part: sum over components of alpha * sum_d pmf/M * U01(raw)
        for w in 0..4 {
            if !ctx.candidate_w[w] {
                continue;
            }
            let b = ctx.bundled_b(w);
            for q in 0..4 {
                if !ctx.allowed_q(w, q) {
                    continue;
                }
                for k in 0..9 {
                    let a = dist.alpha[component_index(w, q, k)];
                    if a == 0.0 {
                        continue;
                    }
                    let mm = nonmoon_prob(b, q, r, p[k]);
                    for d in brute_allocations(r) {
                        let pmf = multinomial_log_pmf(
                            [d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32],
                            r,
                            p[k],
                        )
                        .exp();
                        let mut raw = b;
                        for s in 0..4 {
                            raw[s] += d[s];
                        }
                        raw[q] += 13;
                        let moon =
                            (0..4).any(|s| raw[s] == 26 && (0..4).all(|j| j == s || raw[j] == 0));
                        if moon {
                            continue; // conditioned out by M
                        }
                        // cache is in absolute seats with my_seat=0 -> relative == absolute
                        let u =
                            utility_u01(cache.start_scores, raw, cache.target_score, cache.rules);
                        for j in 0..4 {
                            direct[j] += dist.normal_prob * a * (pmf / mm) * u[j];
                        }
                    }
                }
            }
        }
        for s in 0..4 {
            if dist.moon_prob[s] > 0.0 {
                let u = cache.moon_u01[s];
                for j in 0..4 {
                    direct[j] += dist.moon_prob[s] * u[j];
                }
            }
        }
        let v = compose_value(&class, &comp, &ctx, cache, 0);
        for j in 0..4 {
            assert!(
                (v[j] - direct[j]).abs() <= 2e-5,
                "V[{j}] {} vs direct {}",
                v[j],
                direct[j]
            );
        }
    }

    #[test]
    fn cache_rotation_consistency() {
        let scores = [10i16, 20, 30, 40];
        let cache = UtilityExpectationCache::new(scores, 75, ModelRules::PlayOk75Pairwise);
        // rotate scores by my_seat and query in relative coordinates
        let my = 2usize;
        let mut rel_scores = [0i16; 4];
        for r in 0..4 {
            rel_scores[r] = scores[(my + r) & 3];
        }
        // a cache built on rel_scores with my_seat=0 must agree after rotation
        let cache_rel = UtilityExpectationCache::new(rel_scores, 75, ModelRules::PlayOk75Pairwise);
        let b_rel = [2u8, 1, 0, 3];
        let (m1, g1) = cache.component_relative(b_rel, 1, 6, my);
        let (m2, g2) = cache_rel.component_relative(b_rel, 1, 6, 0);
        assert!((m1 - m2).abs() <= 1e-6);
        for j in 0..4 {
            assert!(
                (g1[j] - g2[j]).abs() <= 1e-6,
                "rotated G[{j}] {} vs {}",
                g1[j],
                g2[j]
            );
        }
        // uniform component is rotation invariant in k; heavy/light rotate
        assert_eq!(rotate_component_index(0, 3), 0);
        assert_eq!(rotate_component_index(1, 1), 2); // heavy rel0 -> abs seat1 -> heavy_1
        assert_eq!(rotate_component_index(5, 3), 5 + 3);
        // moon utilities rotate
        let moons = cache.moon_utilities_relative(my);
        for r in 0..4 {
            assert_eq!(moons[r], cache_rel.moon_u01[r]);
        }
    }

    #[test]
    fn negative_scores_near_termination_cache() {
        let cache =
            UtilityExpectationCache::new([-26, 58, 62, 70], 75, ModelRules::PlayOk75Pairwise);
        for b in [[0u8, 0, 0, 0], [5, 4, 3, 1], [13, 0, 0, 0]] {
            for q in 0..4 {
                let (m, g) = cache.component_abs(b, q, 0);
                assert!(m >= 0.0 && m <= 1.0 + 1e-6);
                assert!(g.iter().all(|&x| x >= -1e-6 && x <= 1.0 + 1e-6));
            }
        }
    }

    #[test]
    fn pass_triples_286_unique_sorted() {
        let triples = pass_triples();
        assert_eq!(triples.len(), 286);
        assert_eq!(triples[0], [0, 1, 2]);
        assert_eq!(triples[285], [10, 11, 12]);
        let mut seen = std::collections::HashSet::new();
        for t in triples {
            assert!(t[0] < t[1] && t[1] < t[2] && t[2] < 13);
            assert!(seen.insert(t), "duplicate triple {t:?}");
            // popcount of the 13-bit mask is exactly 3
            let mask: u32 = (1 << t[0]) | (1 << t[1]) | (1 << t[2]);
            assert_eq!(mask.count_ones(), 3);
        }
        // lexicographic order
        for w in triples.windows(2) {
            assert!(w[0] < w[1]);
        }
        // index parity spot checks: (0,1,k) occupies 0..10, (0,2,k) starts at 11
        assert_eq!(triples[1], [0, 1, 3]);
        assert_eq!(triples[10], [0, 1, 12]);
        assert_eq!(triples[11], [0, 2, 3]);
    }

    #[test]
    fn pass_interaction_features_spot() {
        // hand: all spades low + QS etc. Use ascending hand 0..13 minus 12 plus 36 etc.
        let hand: [u8; 13] = [0, 1, 2, 13, 14, 26, 27, 28, 36, 37, 39, 40, 41];
        // pass the three spades below Q (positions 5,6,7)
        let f = interaction_features(&hand, [5, 6, 7]);
        assert_eq!(f[15], 1.0, "all same suit");
        assert_eq!(f[8], 1.0, "QS in K, no spades below Q in K");
        // pass QS + KS + AS (positions 8,9 and need AS: not present) -> use different hand
        let hand2: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 36, 37, 38, 39];
        let f2 = interaction_features(&hand2, [9, 10, 11]); // QS,KS,AS
        assert_eq!(f2[10], 1.0);
        assert_eq!(f2[12], 1.0);
        assert_eq!(f2[8], 0.0);
        // pass two hearts
        let hand3: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 49, 50, 51];
        let f3 = interaction_features(&hand3, [10, 11, 12]); // QH,KH,AH
        assert_eq!(f3[13], 1.0);
        assert_eq!(f3[14], 1.0);
        assert_eq!(f3[15], 1.0);
    }

    #[test]
    fn pass_pair_gather_matches_full_matmul() {
        let net = random_pass_net(99);
        let mut rng = Rng(5);
        let z: Vec<f32> = (0..128).map(|_| rng.f32() * 0.5).collect();
        let hand: [u8; 13] = [0, 4, 8, 13, 17, 22, 26, 30, 33, 36, 39, 45, 51];
        for dir in 0..3 {
            let gathered = net.pair_scores_gathered(&z, &hand, dir);
            let full = net.pair_scores_full(&z);
            let mut n = 0usize;
            for i in 0..13 {
                for j in (i + 1)..13 {
                    let row = pair_row(dir, hand[i] as usize, hand[j] as usize);
                    assert!(
                        (gathered[n] - full[row]).abs() <= 1e-6,
                        "dir {dir} pair {n}: gathered {} vs full {}",
                        gathered[n],
                        full[row]
                    );
                    n += 1;
                }
            }
        }
    }

    #[test]
    fn invalid_heart_counts_cannot_alias_or_overrun_cache() {
        let cache = test_cache();
        for b in [[0, 0, 0, 14], [255, 0, 0, 0]] {
            assert_eq!(cache.tuple_index(b), None);
        }
        assert_eq!(cache.successor([0; 4], 4), None);
        for d in [[14, 0, 0, 0], [i32::MAX; 4]] {
            assert_eq!(multinomial_log_pmf(d, 14, [0.25; 4]), f32::NEG_INFINITY);
        }
    }

    #[test]
    fn pass_score_all_best_and_shapes() {
        let net = random_pass_net(7);
        let mut bits = 0u64;
        for c in [0u8, 5, 9, 13, 20, 26, 30, 33, 36, 39, 44, 48, 51] {
            bits |= 1u64 << c;
        }
        let obs = encode_prepass(CardSet(bits), 0, PassDirection::Left, [0, 0, 0, 0], 75);
        let s = net.score_all(&obs);
        assert_eq!(s.scores.len(), 286);
        assert!(s.scores.iter().all(|x| x.is_finite()));
        // best is argmax with lowest-index tie break
        let mut best = 0usize;
        for i in 1..286 {
            if s.scores[i] > s.scores[best] {
                best = i;
            }
        }
        assert_eq!(s.best_index, best);
        assert_eq!(s.best_triple, pass_triples()[best]);
    }

    #[test]
    fn play_policy_masking_and_paths() {
        let net = random_play_net(11);
        let v = test_view();
        let obs = encode_view_play(&v);
        let out = net.policy_only(&obs);
        let mask = obs.legal_mask();
        let psum: f32 = out.probs.iter().sum();
        assert!((psum - 1.0).abs() <= 1e-5, "policy mass {psum}");
        for c in 0..52 {
            if mask & (1u64 << c) == 0 {
                assert_eq!(out.probs[c], 0.0, "illegal card {c} must be masked");
            }
        }
        assert!(out.best_card.is_some());
        // policy_value policy part agrees with policy_only
        let cache = test_cache();
        let full = net.policy_value(&obs, cache, 0);
        for c in 0..52 {
            assert!((full.policy_probs[c] - out.probs[c]).abs() <= 1e-6);
        }
        assert!(full.value_rel.iter().all(|&x| x.is_finite()));
        assert!(
            full.value_rel
                .iter()
                .all(|&x| x >= -1e-6 && x <= 1.0 + 1e-6)
        );
        // logits shapes
        let (pl, vl) = net.play_logits(&obs);
        assert_eq!(pl.len(), 52);
        assert_eq!(vl.len(), 149);
    }

    #[test]
    fn play_v3_validates_width_bounds_and_descriptor_ops() {
        use crate::ml::ihbn::{ARCH_ID_PLAY_V3, MODEL_KIND_PLAY, OP_AFFINE, OP_EMBED_BAG, crc32_ieee};

        let make_v3_bytes = |seed: u64, bag_d: usize, h1_d: usize, h2_d: usize| -> Vec<u8> {
            let mut rng = Rng(seed);
            let mut bytes = build_random_ihbn(
                &mut rng,
                MODEL_KIND_PLAY,
                ModelRules::PlayOk75Pairwise,
                &[
                    (PLAY_BAG_ROWS, bag_d, true),
                    (h1_d, bag_d, false),
                    (h2_d, h1_d, false),
                    (52, h2_d, false),
                    (NUM_VALUE_LOGITS, h2_d, false),
                    (NUM_PLAY_TACTICAL_FEATURES, h2_d, false),
                ],
            );
            bytes[16..20].copy_from_slice(&ARCH_ID_PLAY_V3.to_le_bytes());
            let crc = crc32_ieee(&bytes[32..]);
            bytes[28..32].copy_from_slice(&crc.to_le_bytes());
            bytes
        };

        // 1) Valid V3 (256 -> 192 -> 128) loads cleanly and zero-alloc policy_only matches play_logits
        let valid_bytes = make_v3_bytes(31415, 256, 192, 128);
        let net = PlayNet::from_ihbn_bytes(&valid_bytes).expect("valid v3 net must load");
        assert_eq!(net.widths(), (256, 192, 128));
        let obs = encode_view_play(&test_view());
        let fast = net.policy_only(&obs);
        let (full_logits, _) = net.play_logits(&obs);
        for c in 0..52 {
            assert!(
                (fast.logits[c] - full_logits[c]).abs() <= 1e-6,
                "v3 policy_only logit[{c}] {} vs play_logits {}",
                fast.logits[c],
                full_logits[c]
            );
        }

        // 2) Rejects widths below PLAY_V3_MIN_WIDTH (16) and above PLAY_V3_MAX_WIDTH (1024)
        let too_small = make_v3_bytes(101, 8, 64, 64);
        assert!(
            PlayNet::from_ihbn_bytes(&too_small).is_err(),
            "bag_d=8 below min width must be rejected"
        );
        let too_large = make_v3_bytes(102, 64, 1040, 64);
        assert!(
            PlayNet::from_ihbn_bytes(&too_large).is_err(),
            "h1_d=1040 above max width must be rejected"
        );

        // 3) Rejects mismatched descriptor op codes (with valid recomputed CRC)
        let mut wrong_op0 = valid_bytes.clone();
        wrong_op0[32 + 2] = OP_AFFINE;
        let crc0 = crc32_ieee(&wrong_op0[32..]);
        wrong_op0[28..32].copy_from_slice(&crc0.to_le_bytes());
        assert!(
            PlayNet::from_ihbn_bytes(&wrong_op0).is_err(),
            "desc 0 with OP_AFFINE instead of OP_EMBED_BAG must be rejected"
        );

        let mut wrong_op1 = valid_bytes.clone();
        wrong_op1[32 + 32 + 2] = OP_EMBED_BAG;
        let crc1 = crc32_ieee(&wrong_op1[32..]);
        wrong_op1[28..32].copy_from_slice(&crc1.to_le_bytes());
        assert!(
            PlayNet::from_ihbn_bytes(&wrong_op1).is_err(),
            "desc 1 with OP_EMBED_BAG instead of OP_AFFINE must be rejected"
        );
    }

    #[test]
    fn deterministic_all_penalties_awarded_compose() {
        let cache = test_cache();
        // all hearts captured, queen captured by seat 1: raw = [5,4+13,3,1]
        let ctx = OutcomeContext::new(
            [5, 4, 3, 1],
            Some(1),
            0,
            false,
            [true, false, false, false],
            false,
        );
        let class = [0.3, -1.0, 0.2, 0.0, 1.0];
        let comp = [0.7f32; 144];
        let d = outcome_distribution(&class, &comp, &ctx);
        assert!((d.total_mass() - 1.0).abs() <= 2e-5);
        assert_eq!(d.normal_prob, 1.0);
        let v = compose_value(&class, &comp, &ctx, cache, 0);
        let expect = utility_u01(
            cache.start_scores,
            [5, 17, 3, 1],
            cache.target_score,
            ModelRules::PlayOk75Pairwise,
        );
        for j in 0..4 {
            assert!(
                (v[j] - expect[j]).abs() <= 2e-5,
                "V[{j}] {} vs {}",
                v[j],
                expect[j]
            );
        }
    }

    /// Python-vs-Rust `.ihbn` parity (§6): run with the fixture generated by
    /// `ml/train_nnue.py --smoke-test`. Env: NNUE_PLAY_IHBN, NNUE_PASS_IHBN,
    /// NNUE_PARITY_FIXTURE. Max abs diff must be <= 2e-4 on both models.
    #[test]
    #[ignore]
    fn python_rust_ihbn_parity() {
        let play_path = std::env::var("NNUE_PLAY_IHBN").expect("set NNUE_PLAY_IHBN");
        let pass_path = std::env::var("NNUE_PASS_IHBN").expect("set NNUE_PASS_IHBN");
        let fix_path = std::env::var("NNUE_PARITY_FIXTURE").expect("set NNUE_PARITY_FIXTURE");
        let play = PlayNet::from_ihbn_bytes(&std::fs::read(&play_path).unwrap()).unwrap();
        let pass = PassRankerNet::from_ihbn_bytes(&std::fs::read(&pass_path).unwrap()).unwrap();
        let text = std::fs::read_to_string(&fix_path).unwrap();
        let fix: serde_json::Value = serde_json::from_str(&text).unwrap();
        let to_obs = |o: &serde_json::Value| -> CanonicalObs {
            let mut obs = CanonicalObs::default();
            for c in 0..52 {
                for k in 0..7 {
                    obs.cards[c][k] = o["cards"][c][k].as_u64().unwrap() as u8;
                }
            }
            for g in 0..54 {
                obs.globals[g] = o["globals"][g].as_u64().unwrap() as u8;
            }
            obs
        };
        let play_obs = to_obs(&fix["play_obs"]);
        let (pl, vl) = play.play_logits(&play_obs);
        let exp_pl: Vec<f64> = fix["play_policy_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let exp_vl: Vec<f64> = fix["play_value_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let mut maxd = 0f64;
        for i in 0..52 {
            maxd = maxd.max((pl[i] as f64 - exp_pl[i]).abs());
        }
        for i in 0..149 {
            maxd = maxd.max((vl[i] as f64 - exp_vl[i]).abs());
        }
        assert!(maxd <= 2e-4, "play parity max abs diff {maxd} > 2e-4");
        let pass_obs = to_obs(&fix["pass_obs"]);
        let s = pass.score_all(&pass_obs);
        let exp: Vec<f64> = fix["pass_scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let mut maxd = 0f64;
        for i in 0..286 {
            maxd = maxd.max((s.scores[i] as f64 - exp[i]).abs());
        }
        assert!(maxd <= 2e-4, "pass parity max abs diff {maxd} > 2e-4");
        eprintln!("parity ok: play+pass max abs diff <= 2e-4");
    }

    /// Release latency microbenchmark (§6): run with
    /// `cargo test --release latency_benchmark -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn latency_benchmark() {
        use std::time::Instant;
        let play = random_play_net(2024);
        let pass = random_pass_net(2025);
        let v = test_view();
        let obs = encode_view_play(&v);
        let cache = test_cache();
        // warm-up
        for _ in 0..200 {
            let _ = play.policy_value(&obs, cache, 0);
        }
        let n = 10_000;
        let mut times = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            let _ = play.policy_value(&obs, cache, 0);
            times.push(t.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)];
        eprintln!(
            "play encode+policy+value ns: p50={:.0} p95={:.0} p99={:.0} (target p95 < 60000)",
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
        // cold cache build
        let t = Instant::now();
        let c = UtilityExpectationCache::new([70, -10, 85, 74], 75, ModelRules::PlayOk75Pairwise);
        eprintln!(
            "cold utility cache build: {:.1} ms ({} states)",
            t.elapsed().as_secs_f64() * 1000.0,
            c.tuple_count()
        );
        // pass all-286
        let mut bits = 0u64;
        for cc in [0u8, 5, 9, 13, 20, 26, 30, 33, 36, 39, 44, 48, 51] {
            bits |= 1u64 << cc;
        }
        let pobs = encode_prepass(CardSet(bits), 0, PassDirection::Left, [0, 0, 0, 0], 75);
        for _ in 0..100 {
            let _ = pass.score_all(&pobs);
        }
        let mut times = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            let _ = pass.score_all(&pobs);
            times.push(t.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)];
        eprintln!(
            "pass all-286 ns: p50={:.0} p95={:.0} p99={:.0} (target p95 < 500000)",
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
    }

    pub(crate) fn build_synthetic_v4_student_ihbn(
        seed: u64,
        rules: ModelRules,
        bag_d: usize,
        trick_bag_d: usize,
        h1: usize,
        h2: usize,
        h3: usize,
        util_h: usize,
        zero_util_out: bool,
        with_belief: bool,
    ) -> Vec<u8> {
        build_synthetic_v4_student_ihbn_with_flags(
            seed,
            rules,
            bag_d,
            trick_bag_d,
            h1,
            h2,
            h3,
            util_h,
            zero_util_out,
            with_belief,
            None,
        )
    }

    fn build_synthetic_v4_student_ihbn_with_flags(
        seed: u64,
        rules: ModelRules,
        bag_d: usize,
        trick_bag_d: usize,
        h1: usize,
        h2: usize,
        h3: usize,
        util_h: usize,
        zero_util_out: bool,
        with_belief: bool,
        util_res_flags: Option<u32>,
    ) -> Vec<u8> {
        use crate::ml::ihbn::{IhbnWriteDesc, write_ihbn_bytes};
        let mut rng = Rng(seed);
        let mk_bag = |rng: &mut Rng, rows: usize, cols: usize| -> IhbnWriteDesc {
            let q: Vec<i8> = (0..rows * cols).map(|_| (rng.f32() * 55.0) as i8).collect();
            let scales = vec![0.008f32; cols];
            let biases: Vec<f32> = (0..cols).map(|_| rng.f32() * 0.02).collect();
            IhbnWriteDesc::EmbedBag {
                rows,
                cols,
                q,
                scales,
                biases,
            }
        };
        let mk_aff = |rng: &mut Rng, rows: usize, cols: usize, zero: bool| -> IhbnWriteDesc {
            let q: Vec<i8> = if zero {
                vec![0i8; rows * cols]
            } else {
                (0..rows * cols).map(|_| (rng.f32() * 60.0) as i8).collect()
            };
            let scales = vec![0.01f32; rows];
            let biases: Vec<f32> = if zero {
                vec![0.0f32; rows]
            } else {
                (0..rows).map(|_| rng.f32() * 0.03).collect()
            };
            IhbnWriteDesc::Affine {
                rows,
                cols,
                q,
                scales,
                biases,
            }
        };
        let mut descs = vec![
            mk_bag(&mut rng, PLAY_BAG_ROWS, bag_d),
            mk_bag(&mut rng, TRICK_REL_BAG_ROWS, trick_bag_d),
            mk_aff(&mut rng, h1, bag_d + trick_bag_d, false),
            mk_aff(&mut rng, h2, h1, false),
            mk_aff(&mut rng, h3, h2, false),
            mk_aff(&mut rng, 52, h3, false),
            mk_aff(&mut rng, NUM_VALUE_LOGITS, h3, false),
            mk_aff(&mut rng, NUM_PLAY_TACTICAL_FEATURES, h3, false),
            mk_aff(&mut rng, util_h, h3 + NUM_STUDENT_SCORE_CTX, false),
            mk_aff(&mut rng, 4, util_h, zero_util_out),
        ];
        if with_belief {
            descs.push(mk_aff(&mut rng, NUM_BELIEF_LOGITS, h3, false));
        }
        if let Some(flags) = util_res_flags {
            descs.push(IhbnWriteDesc::MetaU32 {
                values: vec![flags, 0, 0, 0],
            });
        }
        write_ihbn_bytes(MODEL_KIND_PLAY, rules.as_u32(), ARCH_ID_PLAY_V4, &descs)
            .expect("synthetic v4 student write_ihbn_bytes")
    }

    #[test]
    fn play_v4_student_10_and_11_desc_parity_and_utility_residual() {
        let obs = encode_view_play(&test_view());
        let cache = test_cache();

        // 1a. Legacy standalone V4 Student (11-desc with OP_META_U32 util_res_flags=0) -> standalone sigmoid/softmax(delta)
        let bytes11_legacy = build_synthetic_v4_student_ihbn_with_flags(
            4201,
            ModelRules::PlayOk75Pairwise,
            256,
            64,
            256,
            192,
            128,
            64,
            true,
            false,
            Some(0),
        );
        let net11_legacy = PlayNet::from_ihbn_bytes(&bytes11_legacy)
            .expect("legacy OP_META_U32 v4 student must load");
        assert!(net11_legacy.is_v4());
        assert_eq!(net11_legacy.util_res_flags(), 0);
        assert!(!net11_legacy.has_belief_head());
        let pv_leg = net11_legacy.policy_value(&obs, cache, 0);
        for s in 0..4 {
            // Standalone logit mode with zero residual -> sigmoid(0) = 0.5
            assert!((pv_leg.value_rel[s] - 0.5).abs() < 1e-5);
        }

        // 1b. v13 10-descriptor V4 Student (default util_res_flags=1) with zero util_res_out -> exact 144-bucket base_u identity
        let bytes10 = build_synthetic_v4_student_ihbn(
            4201,
            ModelRules::PlayOk75Pairwise,
            256,
            64,
            256,
            192,
            128,
            64,
            true,
            false,
        );
        let net10 = PlayNet::from_ihbn_bytes(&bytes10).expect("10-desc v4 student must load");
        assert!(net10.is_v4());
        assert_eq!(net10.util_res_flags(), 1);
        assert_eq!(net10.kind, PlayNetKind::V4Student);
        assert!(!net10.has_belief_head());
        assert_eq!(net10.widths(), (256, 256, 128));
        assert_eq!(net10.v4_widths(), Some((256, 64, 256, 192, 128, 64)));

        let pol = net10.policy_only(&obs);
        let (ref_pl, ref_vl) = net10.play_logits(&obs);
        for c in 0..52 {
            assert!(
                (pol.logits[c] - ref_pl[c]).abs() < 1e-5,
                "v4 policy_only vs play_logits mismatch at {c}"
            );
        }
        assert_eq!(net10.best_legal_card(&obs), pol.best_card);

        let pv10 = net10.policy_value(&obs, cache, 0);
        let vo10 = net10.value_only(&obs, cache, 0);
        for i in 0..149 {
            assert!((pv10.value_logits[i] - ref_vl[i]).abs() < 1e-5);
        }
        let mut class = [0f32; 5];
        class.copy_from_slice(&ref_vl[..5]);
        let mut comp = [0f32; 144];
        comp.copy_from_slice(&ref_vl[5..]);
        let base_u = compose_value(&class, &comp, &outcome_context_from_obs(&obs), cache, 0);
        for s in 0..4 {
            assert!(
                (pv10.value_rel[s] - base_u[s]).abs() < 1e-5,
                "v13 zero util_res_out must preserve 144-bucket base_u[{s}]: {} vs {}",
                pv10.value_rel[s],
                base_u[s]
            );
            assert!((vo10[s] - pv10.value_rel[s]).abs() < 1e-6);
        }
        let mut b_buf = [0.0f32; NUM_BELIEF_LOGITS];
        assert!(!net10.belief_logits_into(&obs, &mut b_buf));

        // 1c. v13 11-descriptor V4 Student (belief + default util_res_flags=1):
        //     Simplex cross-objective compatibility (PlayOk75Wta <-> CardGamesIo100) + 2*tanh clamp!
        let bytes11_wta = build_synthetic_v4_student_ihbn(
            4203,
            ModelRules::PlayOk75Wta,
            256,
            64,
            256,
            192,
            128,
            64,
            false,
            true,
        );
        let net11_wta =
            PlayNet::from_ihbn_bytes(&bytes11_wta).expect("v13 11-desc belief v4 student must load");
        assert!(net11_wta.is_v4() && net11_wta.has_belief_head() && net11_wta.util_res_flags() == 1);
        let cache_wta100 =
            UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
        let delta11 = net11_wta.utility_residual(&obs, Some([0.25; 4])).unwrap();
        assert!(delta11.iter().all(|&x| x.abs() <= 2.0 + 1e-6));
        let pv11_wta = net11_wta.policy_value(&obs, &cache_wta100, 0);
        let sum11_wta: f32 = pv11_wta.value_rel.iter().sum();
        assert!((sum11_wta - 1.0).abs() < 1e-5);

        // 2. 11-descriptor V4 Student with active util_res_out + unified belief head
        let bytes11 = build_synthetic_v4_student_ihbn(
            4202,
            ModelRules::CardGamesIo100,
            256,
            64,
            256,
            192,
            128,
            64,
            false,
            true,
        );
        let net11 = PlayNet::from_ihbn_bytes(&bytes11).expect("11-desc v4 student must load");
        assert!(net11.is_v4());
        assert!(net11.has_belief_head());
        let cache_cg100 =
            UtilityExpectationCache::new([25, 42, 68, 55], 100, ModelRules::CardGamesIo100);
        let (pv11, belief11) = net11.policy_value_belief(&obs, &cache_cg100, 0);
        let vo11 = net11.value_only(&obs, &cache_cg100, 0);
        let u_sum: f32 = pv11.value_rel.iter().sum();
        assert!((u_sum - 1.0).abs() < 1e-5, "simplex sum {u_sum}");
        for s in 0..4 {
            assert!(pv11.value_rel[s] >= 0.0 && pv11.value_rel[s] <= 1.0);
            assert!((vo11[s] - pv11.value_rel[s]).abs() < 1e-6);
        }
        let delta = net11.utility_residual(&obs, None).unwrap();
        assert!(delta.iter().any(|&x| x.abs() > 1e-4));

        let b_comb = belief11.expect("11-desc v4 student must produce belief logits");
        assert!(net11.belief_logits_into(&obs, &mut b_buf));
        for i in 0..NUM_BELIEF_LOGITS {
            assert!((b_comb[i] - b_buf[i]).abs() < 1e-6);
        }

        // 3. Reject malformed descriptor counts for ARCH_ID_PLAY_V4
        let bad = crate::ml::ihbn::write_ihbn_bytes(
            MODEL_KIND_PLAY,
            ModelRules::CardGamesIo100.as_u32(),
            ARCH_ID_PLAY_V4,
            &[],
        )
        .expect("empty desc container writes");
        assert!(PlayNet::from_ihbn_bytes(&bad).is_err());
    }

    #[test]
    fn v4_student_mismatched_objective_bypasses_residual_no_halving() {
        // PlayOk75Wta (Simplex) V4 Student with ACTIVE non-zero utility_residual head
        // evaluated under a PlayOk75Pairwise cache (sum(base_u) == 2.0) MUST bypass
        // utility_residual and return exact base_u without halving!
        let bytes = build_synthetic_v4_student_ihbn(
            4299,
            ModelRules::PlayOk75Wta,
            256,
            64,
            256,
            192,
            128,
            64,
            false,
            true,
        );
        let net = PlayNet::from_ihbn_bytes(&bytes).expect("v4 student load");
        let obs = encode_view_play(&test_view());
        let cache_pw =
            UtilityExpectationCache::new([18, 34, 49, 27], 75, ModelRules::PlayOk75Pairwise);

        let (pv, _) = net.policy_value_belief(&obs, &cache_pw, 0);
        let vo = net.value_only(&obs, &cache_pw, 0);

        let mut class = [0f32; 5];
        class.copy_from_slice(&pv.value_logits[..5]);
        let mut comp = [0f32; 144];
        comp.copy_from_slice(&pv.value_logits[5..]);
        let base_u = compose_value(&class, &comp, &outcome_context_from_obs(&obs), &cache_pw, 0);

        let sum_base: f32 = base_u.iter().sum();
        let sum_pv: f32 = pv.value_rel.iter().sum();
        let sum_vo: f32 = vo.iter().sum();
        assert!((sum_base - 2.0).abs() < 1e-2, "expected pairwise sum~2.0, got {sum_base}");
        assert!((sum_pv - 2.0).abs() < 1e-2, "policy_value_belief halved pairwise sum: {sum_pv}");
        assert!((sum_vo - 2.0).abs() < 1e-2, "value_only halved pairwise sum: {sum_vo}");
        for s in 0..4 {
            assert!(
                (pv.value_rel[s] - base_u[s]).abs() < 1e-6,
                "policy_value_belief[{s}]={} != base_u[{s}]={}",
                pv.value_rel[s],
                base_u[s]
            );
            assert!(
                (vo[s] - base_u[s]).abs() < 1e-6,
                "value_only[{s}]={} != base_u[{s}]={}",
                vo[s],
                base_u[s]
            );
        }

        // Under matching PlayOk75Wta cache, active residual IS applied and sums to 1.0
        let cache_wta =
            UtilityExpectationCache::new([18, 34, 49, 27], 75, ModelRules::PlayOk75Wta);
        let (pv_wta, _) = net.policy_value_belief(&obs, &cache_wta, 0);
        let vo_wta = net.value_only(&obs, &cache_wta, 0);
        let sum_wta: f32 = pv_wta.value_rel.iter().sum();
        assert!((sum_wta - 1.0).abs() < 1e-5, "matching wta simplex sum={sum_wta}");
        for s in 0..4 {
            assert!((vo_wta[s] - pv_wta.value_rel[s]).abs() < 1e-6);
        }
    }

    /// Release latency microbenchmark for `PlayNetV4Student` (`ARCH_ID_PLAY_V4`):
    /// `cargo test --release --lib -- --ignored --nocapture v4_student_latency_benchmark`
    #[test]
    #[ignore]
    fn v4_student_latency_benchmark() {
        use std::hint::black_box;
        use std::time::Instant;
        let bytes = build_synthetic_v4_student_ihbn(
            202604,
            ModelRules::PlayOk75Pairwise,
            256,
            64,
            256,
            192,
            128,
            64,
            false,
            true,
        );
        let net = PlayNet::from_ihbn_bytes(&bytes).expect("v4 student load");
        let obs = encode_view_play(&test_view());
        let cache = test_cache();
        let mut belief_buf = [0.0f32; NUM_BELIEF_LOGITS];

        eprintln!(
            "V4 Student model size: {:.2} MB (11 descs: bag=256, trick=64, h1=256, h2=192, h3=128, util_h=64, belief=156)",
            bytes.len() as f64 / (1024.0 * 1024.0)
        );

        let n = 10_000usize;
        let bench = |label: &str, mut f: Box<dyn FnMut()>| {
            for _ in 0..500 {
                f();
            }
            let mut times = Vec::with_capacity(n);
            let t_all = Instant::now();
            for _ in 0..n {
                let t = Instant::now();
                f();
                times.push(t.elapsed().as_nanos() as f64);
            }
            let mean_us = t_all.elapsed().as_secs_f64() * 1e6 / (n as f64);
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)] / 1000.0;
            eprintln!(
                "  {label:<24}: mean={mean_us:6.2} us | p50={:6.2} us | p95={:6.2} us | p99={:6.2} us",
                pct(0.50),
                pct(0.95),
                pct(0.99)
            );
        };

        bench(
            "best_legal_card",
            Box::new(|| {
                black_box(net.best_legal_card(black_box(&obs)));
            }),
        );
        bench(
            "policy_only",
            Box::new(|| {
                black_box(net.policy_only(black_box(&obs)));
            }),
        );
        bench(
            "value_only (+util_res)",
            Box::new(|| {
                black_box(net.value_only(black_box(&obs), cache, 0));
            }),
        );
        bench(
            "policy_value (+util)",
            Box::new(|| {
                black_box(net.policy_value(black_box(&obs), cache, 0));
            }),
        );
        bench(
            "policy_value_belief",
            Box::new(|| {
                black_box(net.policy_value_belief(black_box(&obs), cache, 0));
            }),
        );
        bench(
            "belief_logits_into",
            Box::new(|| {
                black_box(net.belief_logits_into(black_box(&obs), &mut belief_buf));
            }),
        );
    }

    pub(crate) fn build_synthetic_v4_pass_ihbn(
        seed: u64,
        rules: ModelRules,
        bag_d: usize,
        ctx_d: usize,
        triple_res_dim: Option<usize>,
        zero_triple_out: bool,
        cd_symmetric: bool,
    ) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mk_emb = |rng: &mut Rng, rows: usize, cols: usize, sym_cd: bool| {
            let mut q = vec![0i8; rows * cols];
            for v in &mut q {
                *v = ((rng.next() % 121) as i32 - 60) as i8;
            }
            if sym_cd && rows >= 26 {
                for r in 0..13 {
                    let src = q[r * cols..(r + 1) * cols].to_vec();
                    q[(13 + r) * cols..(14 + r) * cols].copy_from_slice(&src);
                }
            }
            let scales = (0..cols)
                .map(|_| 0.008 + ((rng.next() % 20) as f32) * 0.0005)
                .collect();
            let biases = (0..cols)
                .map(|_| ((rng.next() % 100) as f32 - 50.0) * 0.005)
                .collect();
            crate::ml::ihbn::IhbnWriteDesc::EmbedBag {
                rows,
                cols,
                q,
                scales,
                biases,
            }
        };
        let mk_aff = |rng: &mut Rng, rows: usize, cols: usize, zero_all: bool| {
            let q = if zero_all {
                vec![0i8; rows * cols]
            } else {
                (0..rows * cols)
                    .map(|_| ((rng.next() % 121) as i32 - 60) as i8)
                    .collect()
            };
            let scales = if zero_all {
                vec![1.0f32; rows]
            } else {
                (0..rows)
                    .map(|_| 0.01 + ((rng.next() % 20) as f32) * 0.0005)
                    .collect()
            };
            let biases = if zero_all {
                vec![0.0f32; rows]
            } else {
                (0..rows)
                    .map(|_| ((rng.next() % 100) as f32 - 50.0) * 0.004)
                    .collect()
            };
            crate::ml::ihbn::IhbnWriteDesc::Affine {
                rows,
                cols,
                q,
                scales,
                biases,
            }
        };

        let bag = mk_emb(&mut rng, PASS_BAG_ROWS, bag_d, cd_symmetric);
        let context = mk_aff(&mut rng, ctx_d, bag_d, false);
        let mut single = mk_aff(&mut rng, 52, ctx_d, false);
        let mut interaction = mk_aff(&mut rng, 16, ctx_d, false);
        let mut pair = mk_aff(&mut rng, PAIR_MATRIX_ROWS, ctx_d, false);

        if cd_symmetric {
            let cd_card = |c: usize| -> usize {
                if c < 13 {
                    c + 13
                } else if c < 26 {
                    c - 13
                } else {
                    c
                }
            };
            if let crate::ml::ihbn::IhbnWriteDesc::Affine {
                q, scales, biases, ..
            } = &mut single
            {
                for r in 0..13 {
                    let src = q[r * ctx_d..(r + 1) * ctx_d].to_vec();
                    q[(13 + r) * ctx_d..(14 + r) * ctx_d].copy_from_slice(&src);
                    scales[13 + r] = scales[r];
                    biases[13 + r] = biases[r];
                }
            }
            if let crate::ml::ihbn::IhbnWriteDesc::Affine {
                q, scales, biases, ..
            } = &mut interaction
            {
                for (a, b) in [(0usize, 1usize), (4, 5)] {
                    let src = q[a * ctx_d..(a + 1) * ctx_d].to_vec();
                    q[b * ctx_d..(b + 1) * ctx_d].copy_from_slice(&src);
                    scales[b] = scales[a];
                    biases[b] = biases[a];
                }
            }
            if let crate::ml::ihbn::IhbnWriteDesc::Affine {
                q, scales, biases, ..
            } = &mut pair
            {
                for dir in 0..3usize {
                    for c1 in 0..52usize {
                        for c2 in (c1 + 1)..52usize {
                            let s1 = cd_card(c1);
                            let s2 = cd_card(c2);
                            let (lo, hi) = if s1 < s2 { (s1, s2) } else { (s2, s1) };
                            let r_orig = pair_row(dir, c1, c2);
                            let r_swap = pair_row(dir, lo, hi);
                            if r_orig < r_swap {
                                let src = q[r_orig * ctx_d..(r_orig + 1) * ctx_d].to_vec();
                                q[r_swap * ctx_d..(r_swap + 1) * ctx_d].copy_from_slice(&src);
                                scales[r_swap] = scales[r_orig];
                                biases[r_swap] = biases[r_orig];
                            }
                        }
                    }
                }
            }
        }

        let mut descs = vec![bag, context, single, interaction, pair];
        let arch_id = if let Some(r_dim) = triple_res_dim {
            descs.push(mk_aff(&mut rng, r_dim, ctx_d, false));
            // triple_kept has bias=False in Python (zero biases)
            let mut tk = mk_aff(&mut rng, r_dim, NUM_KEPT_PROFILE_FEATS, false);
            if let crate::ml::ihbn::IhbnWriteDesc::Affine { biases, .. } = &mut tk {
                biases.fill(0.0);
            }
            descs.push(tk);
            descs.push(mk_aff(&mut rng, 1, r_dim, zero_triple_out));
            ARCH_ID_PASS_V4
        } else {
            ARCH_ID_PASS_V3
        };

        crate::ml::ihbn::write_ihbn_bytes(MODEL_KIND_PASS, rules.as_u32(), arch_id, &descs)
            .expect("synthetic v4 pass ihbn bytes")
    }

    #[test]
    fn pass_v4_kept_profile_24_exact_and_cd_invariant() {
        // 1. Verify quantized lookup tables are bit-exact with quantize_activation
        for k in 0..=10usize {
            assert_eq!(Q_TENTH[k] as i32, quantize_activation((k as f32) * 0.1));
        }
        for k in 0..=3usize {
            assert_eq!(Q_THIRD[k] as i32, quantize_activation((k as f32) / 3.0));
        }
        for k in 0..=2usize {
            assert_eq!(Q_HALF[k] as i32, quantize_activation((k as f32) * 0.5));
        }

        // 2. Concrete spot-check covering all 24 features
        // Hand: 2C(0), 3C(1), 2D(13), 3D(14), 4D(15), 2S(26), 5S(29), QS(36), KS(37), AS(38), 2H(39), QH(49), AH(51)
        let hand: [u8; 13] = [0, 1, 13, 14, 15, 26, 29, 36, 37, 38, 39, 49, 51];
        // Pass [2C, 3C, QH] -> indices [0, 1, 11]: voids Clubs (kc=0, kd=3), keeps QS/KS/AS + 2 spades below QS, passes 1 high heart + same minor pair
        let kp = compute_kept_profile_24(&hand, [0, 1, 11]);
        assert!((kp[0] - 0.0).abs() < 1e-6); // min(0,3)*0.1
        assert!((kp[1] - 0.3).abs() < 1e-6); // max(0,3)*0.1
        assert!((kp[2] - 0.5).abs() < 1e-6); // ks=5 -> 0.5
        assert!((kp[3] - 0.2).abs() < 1e-6); // kh=2 -> 0.2
        assert!((kp[4] - 0.5).abs() < 1e-6); // 1 minor void -> 0.5
        assert_eq!(kp[5], 1.0);              // any_minor_void
        assert_eq!(kp[6], 0.0);              // void_s
        assert_eq!(kp[7], 0.0);              // void_h
        assert_eq!(kp[8], 0.0);              // n_minor_sing
        assert_eq!(kp[9], 0.0);              // sing_s
        assert_eq!(kp[10], 0.0);             // sing_h
        assert_eq!(kp[11], 1.0);             // k_has_qs
        assert_eq!(kp[12], 0.0);             // p_has_qs
        assert!((kp[13] - 0.2).abs() < 1e-6);// k_sp_below = 2 -> 0.2
        assert_eq!(kp[14], 0.0);             // p_sp_below = 0
        assert_eq!(kp[15], 1.0);             // k_has_ks
        assert_eq!(kp[16], 1.0);             // k_has_as
        assert_eq!(kp[17], 0.0);             // p_has_ks
        assert_eq!(kp[18], 0.0);             // p_has_as
        assert!((kp[19] - 1.0 / 3.0).abs() < 1e-6); // p_hearts = 1/3
        assert!((kp[20] - 1.0 / 3.0).abs() < 1e-6); // p_hi_hearts = 1/3
        assert_eq!(kp[21], 0.0);             // all_same
        assert_eq!(kp[22], 1.0);             // any_pair
        assert_eq!(kp[23], 1.0);             // same_minor_pair (2 Clubs)

        // Pass [QS, KS, AS] -> indices [7, 8, 9]: all same suit (Spades), passed QS/KS/AS, kept 2 spades below QS
        let kp2 = compute_kept_profile_24(&hand, [7, 8, 9]);
        assert_eq!(kp2[11], 0.0); // k_has_qs
        assert_eq!(kp2[12], 1.0); // p_has_qs
        assert_eq!(kp2[17], 1.0); // p_has_ks
        assert_eq!(kp2[18], 1.0); // p_has_as
        assert_eq!(kp2[21], 1.0); // all_same
        assert_eq!(kp2[22], 1.0); // any_pair
        assert_eq!(kp2[23], 0.0); // same_minor_pair

        // 3. Fuzz across 20 random hands x 286 triples: [0,1] bounds, quantized LUT parity,
        // interaction_dot parity, AND exact C<->D invariance!
        let mut rng = Rng(0xC0DE_5137);
        let triples = pass_triples();
        let g_test: [f32; 16] = std::array::from_fn(|i| ((i as f32) - 7.5) * 0.13);
        let cd_swap = |c: u8| -> u8 {
            if c < 13 {
                c + 13
            } else if c < 26 {
                c - 13
            } else {
                c
            }
        };

        for _ in 0..20 {
            let mut deck: Vec<u8> = (0..52).collect();
            for i in (1..52).rev() {
                let j = (rng.next() as usize) % (i + 1);
                deck.swap(i, j);
            }
            let mut h = [0u8; 13];
            h.copy_from_slice(&deck[..13]);
            h.sort_unstable();

            let mut h_cd = h.map(cd_swap);
            h_cd.sort_unstable();

            let pre = PassHandPrecomp::new(&h);
            let pre_cd = PassHandPrecomp::new(&h_cd);

            for &tri in &triples {
                let kp_f = pre.kept_profile_24(tri);
                let kp_q = pre.kept_profile_24_q32(tri);
                for m in 0..NUM_KEPT_PROFILE_FEATS {
                    assert!(kp_f[m] >= 0.0 && kp_f[m] <= 1.0, "out of [0,1]: {m}={}", kp_f[m]);
                    assert_eq!(
                        kp_q[m] as i32,
                        quantize_activation(kp_f[m]),
                        "q32 mismatch at feat {m}"
                    );
                }
                assert_eq!(&kp_q[24..32], &[0i8; 8]);

                // interaction_dot vs interaction_features
                let f16 = interaction_features(&h, tri);
                let ref_dot: f32 = (0..16).map(|m| g_test[m] * f16[m]).sum();
                let fast_dot = pre.interaction_dot(&g_test, tri);
                assert!((ref_dot - fast_dot).abs() < 1e-5);

                // Strict C<->D invariance of kept_profile_24
                let mut sw_pos = [0usize; 3];
                for p in 0..3 {
                    let target = cd_swap(h[tri[p]]);
                    sw_pos[p] = h_cd.iter().position(|&x| x == target).unwrap();
                }
                sw_pos.sort_unstable();
                let kp_cd = pre_cd.kept_profile_24(sw_pos);
                for m in 0..NUM_KEPT_PROFILE_FEATS {
                    assert_eq!(
                        kp_f[m].to_bits(),
                        kp_cd[m].to_bits(),
                        "C<->D invariance failed at feat {m}"
                    );
                }
            }
        }
    }

    #[test]
    fn pass_v4_student_8_desc_parity_warmstart_and_cd_equivariance() {
        // 1. Default 8-descriptor PassNetV4Student (bag=128, ctx=192, triple_res_dim=32 -> ~1.16 MiB)
        let bytes_v4 = build_synthetic_v4_pass_ihbn(
            20260410,
            ModelRules::PlayOk75Wta,
            128,
            192,
            Some(32),
            false,
            false,
        );
        let mib = bytes_v4.len() as f64 / (1024.0 * 1024.0);
        assert!(
            (1.10..=1.22).contains(&mib),
            "expected ~1.16 MiB for default PassNetV4Student, got {mib:.3} MiB"
        );
        let net_v4 = PassRankerNet::from_ihbn_bytes(&bytes_v4).expect("8-desc v4 pass must load");
        assert!(net_v4.is_v4());
        assert!(net_v4.has_triple_res());
        assert_eq!(net_v4.widths(), (128, 192, Some(32)));

        let hand_arr: [u8; 13] = [0, 2, 7, 13, 18, 22, 26, 30, 36, 38, 41, 49, 51];
        let mut hand_set = CardSet::EMPTY;
        for &c in &hand_arr {
            hand_set.insert(Card(c));
        }
        let obs = CanonicalObs::from_pass_hand(
            0,
            hand_set,
            PassDirection::Left,
            [18, 44, 52, 31],
            75,
            ModelRules::PlayOk75Wta,
        );

        // 2. Exact scalar reference parity (using IhbnModel::embedding_bag / affine / compute_kept_profile_24)
        // across both R=32 (SIMD aligned) and R=18 (non-multiple-of-4 tail)
        for r_dim in [32usize, 18] {
            let b = build_synthetic_v4_pass_ihbn(
                7700 + r_dim as u64,
                ModelRules::PlayOk75Wta,
                128,
                192,
                Some(r_dim),
                false,
                false,
            );
            let net = PassRankerNet::from_ihbn_bytes(&b).expect("v4 pass load");
            let got = net.score_all_from_hand(&hand_arr, &obs);

            // Reference scalar evaluation
            let z = net.trunk(&obs);
            let a = net.model.affine(2, &z).unwrap();
            let g = net.model.affine(3, &z).unwrap();
            let pairs = net.pair_scores_gathered(&z, &hand_arr, 0);
            let g_ctx = net.model.affine(5, &z).unwrap();
            let mut pair_of = [[0.0f32; 13]; 13];
            let mut n = 0;
            for i in 0..13 {
                for j in (i + 1)..13 {
                    pair_of[i][j] = pairs[n];
                    pair_of[j][i] = pairs[n];
                    n += 1;
                }
            }
            let triples = pass_triples();
            for (t, &tri) in triples.iter().enumerate() {
                let [i, j, k] = tri;
                let f = interaction_features(&hand_arr, tri);
                let mut ref_s = a[hand_arr[i] as usize]
                    + a[hand_arr[j] as usize]
                    + a[hand_arr[k] as usize]
                    + pair_of[i][j]
                    + pair_of[i][k]
                    + pair_of[j][k];
                let mut idot = 0.0f32;
                for m in 0..16 {
                    idot += g[m] * f[m];
                }
                ref_s += idot;
                let kp = compute_kept_profile_24(&hand_arr, tri);
                let g_kp = net.model.affine(6, &kp).unwrap();
                let h_tri: Vec<f32> = (0..r_dim).map(|r| crelu(g_ctx[r] + g_kp[r])).collect();
                let res = net.model.affine(7, &h_tri).unwrap()[0];
                ref_s += res;
                assert!(
                    (got.scores[t] - ref_s).abs() < 1e-5,
                    "R={r_dim} triple {t}: simd={} vs ref={ref_s}",
                    got.scores[t]
                );
            }
        }

        // 3. Zero-init triple_out warm-start identity vs 5-descriptor widened compat (128->192)
        let bytes_v4_zero = build_synthetic_v4_pass_ihbn(
            9090,
            ModelRules::PlayOk75Wta,
            128,
            192,
            Some(32),
            true,
            false,
        );
        let bytes_v3_compat = build_synthetic_v4_pass_ihbn(
            9090,
            ModelRules::PlayOk75Wta,
            128,
            192,
            None,
            false,
            false,
        );
        let net_zero = PassRankerNet::from_ihbn_bytes(&bytes_v4_zero).unwrap();
        let net_compat = PassRankerNet::from_ihbn_bytes(&bytes_v3_compat).unwrap();
        assert!(!net_compat.is_v4());
        assert!(!net_compat.has_triple_res());
        assert_eq!(net_compat.widths(), (128, 192, None));
        let s_zero = net_zero.score_all(&obs);
        let s_compat = net_compat.score_all(&obs);
        assert_eq!(s_zero.best_index, s_compat.best_index);
        for t in 0..NUM_TRIPLES {
            assert_eq!(
                s_zero.scores[t].to_bits(),
                s_compat.scores[t].to_bits(),
                "zero-init warm-start mismatch at triple {t}"
            );
        }

        // 4. Strict C<->D equivariance across all 286 triples with ACTIVE random 3-way triple residual!
        let bytes_sym = build_synthetic_v4_pass_ihbn(
            5555,
            ModelRules::PlayOk75Wta,
            128,
            192,
            Some(32),
            false,
            true,
        );
        let net_sym = PassRankerNet::from_ihbn_bytes(&bytes_sym).unwrap();
        let cd_swap = |c: u8| -> u8 {
            if c < 13 {
                c + 13
            } else if c < 26 {
                c - 13
            } else {
                c
            }
        };
        let mut hand_cd = hand_arr.map(cd_swap);
        hand_cd.sort_unstable();
        let mut set_cd = CardSet::EMPTY;
        for &c in &hand_cd {
            set_cd.insert(Card(c));
        }
        let obs_cd = CanonicalObs::from_pass_hand(
            0,
            set_cd,
            PassDirection::Left,
            [18, 44, 52, 31],
            75,
            ModelRules::PlayOk75Wta,
        );
        let s_orig = net_sym.score_all_from_hand(&hand_arr, &obs);
        let s_swap = net_sym.score_all_from_hand(&hand_cd, &obs_cd);
        let triples = pass_triples();
        for (t, &tri) in triples.iter().enumerate() {
            let mut sw_pos = [0usize; 3];
            for p in 0..3 {
                let target = cd_swap(hand_arr[tri[p]]);
                sw_pos[p] = hand_cd.iter().position(|&x| x == target).unwrap();
            }
            sw_pos.sort_unstable();
            let t_swap = triples.iter().position(|&x| x == sw_pos).unwrap();
            assert!(
                (s_orig.scores[t] - s_swap.scores[t_swap]).abs() < 1e-5,
                "C<->D equivariance mismatch at t={t} -> {t_swap}: {} vs {}",
                s_orig.scores[t],
                s_swap.scores[t_swap]
            );
        }

        // 5. Reject malformed 8-desc container with wrong arch_id (ARCH_ID_PASS_V3)
        let mut bad_arch = bytes_v4.clone();
        bad_arch[16..20].copy_from_slice(&ARCH_ID_PASS_V3.to_le_bytes());
        let crc = crate::ml::ihbn::crc32_ieee(&bad_arch[32..]);
        bad_arch[28..32].copy_from_slice(&crc.to_le_bytes());
        assert!(PassRankerNet::from_ihbn_bytes(&bad_arch).is_err());
    }

    /// Release latency microbenchmark for 5-desc v3 vs 8-desc `PassNetV4Student` (all 286 triples):
    /// `cargo test --release --lib -- --ignored --nocapture pass_v4_student_latency_benchmark`
    #[test]
    #[ignore]
    fn pass_v4_student_latency_benchmark() {
        use std::hint::black_box;
        use std::time::Instant;

        let bytes_v3 =
            build_synthetic_v4_pass_ihbn(3030, ModelRules::PlayOk75Wta, 64, 128, None, false, false);
        let bytes_v4 = build_synthetic_v4_pass_ihbn(
            3031,
            ModelRules::PlayOk75Wta,
            128,
            192,
            Some(32),
            false,
            false,
        );
        let net_v3 = PassRankerNet::from_ihbn_bytes(&bytes_v3).unwrap();
        let net_v4 = PassRankerNet::from_ihbn_bytes(&bytes_v4).unwrap();

        let hand_arr: [u8; 13] = [0, 2, 7, 13, 18, 22, 26, 30, 36, 38, 41, 49, 51];
        let mut hand_set = CardSet::EMPTY;
        for &c in &hand_arr {
            hand_set.insert(Card(c));
        }
        let obs = CanonicalObs::from_pass_hand(
            0,
            hand_set,
            PassDirection::Left,
            [18, 44, 52, 31],
            75,
            ModelRules::PlayOk75Wta,
        );

        let n = 5_000usize;
        for (label, net, sz) in [
            ("PassNetV3 (5-desc, 64->128)", &net_v3, bytes_v3.len()),
            (
                "PassNetV4Student (8-desc, 128->192, R=32)",
                &net_v4,
                bytes_v4.len(),
            ),
        ] {
            for _ in 0..300 {
                black_box(net.score_all_from_hand(black_box(&hand_arr), black_box(&obs)));
            }
            let mut times = Vec::with_capacity(n);
            let t_all = Instant::now();
            for _ in 0..n {
                let t = Instant::now();
                black_box(net.score_all_from_hand(black_box(&hand_arr), black_box(&obs)));
                times.push(t.elapsed().as_nanos() as f64);
            }
            let mean_us = t_all.elapsed().as_secs_f64() * 1e6 / (n as f64);
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |p: f64| times[((p * (n as f64 - 1.0)) as usize).min(n - 1)] / 1000.0;
            println!(
                "{label:<44} ({:.2} MiB): mean={mean_us:6.2} us | p50={:6.2} us | p95={:6.2} us | p99={:6.2} us (all 286 triples)",
                sz as f64 / (1024.0 * 1024.0),
                pct(0.50),
                pct(0.95),
                pct(0.99),
            );
        }
    }
}
