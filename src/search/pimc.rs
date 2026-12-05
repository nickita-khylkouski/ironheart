use crate::bots::heuristic::{HeuristicBot, HeuristicWeights, PlayMode};
use crate::bots::nnue::{
    PassRankerNet, PlayPolicyValueNet, UtilityExpectationCache,
};
use crate::core::game::PassView;
use crate::core::{
    Bot, Card, CardSet, Deal, HandState, MatchObjective, MoveEval, POINTS_BITS, PassDirection,
    PassEval, PlayerView, Rank, Suit, hand_outcome_utility_with_rules, scored_points_with_rules,
};
use crate::ml::ihbn::IhbnModel;
use crate::ml::obs::CanonicalObs;
use crate::search::endgame::{
    EndgameState, equivalent_representative, prune_equivalent_moves, with_thread_local_solver,
};
use crate::search::neural_belief::PreparedBelief;
use crate::search::sampler::{
    SampledWorld, SearchWeights, deduplicate_worlds, sample_worlds_with_weights,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
#[cfg(feature = "native")]
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    static TL_UTILITY_CACHE: RefCell<Option<UtilityExpectationCache>> = const { RefCell::new(None) };
}

/// Evaluate `play_net`'s factored 144-component value head for `my` using a
/// thread-local `UtilityExpectationCache` keyed by `(match_scores, target_score, rules)`,
/// scaled back to match utility units (`[0, 50]` for PlayOK pairwise, `[0, 100]` for WTA).
#[inline]
pub(crate) fn eval_neural_value_utility(net: &PlayPolicyValueNet, view: &PlayerView, my: usize) -> f64 {
    let obs = rollout_observation(view, net.rules);
    let v_u01 = TL_UTILITY_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_none_or(|c| !c.matches_view(view)) {
            *slot = Some(UtilityExpectationCache::for_view(view));
        }
        net.value_only(&obs, slot.as_ref().unwrap(), view.seat)
            [crate::ml::obs::rel_seat(view.seat, my)]
    });
    let scale = match view.objective {
        MatchObjective::PlayOkPairwise => 50.0,
        MatchObjective::WinnerTakeAll | MatchObjective::PlayOkSharedFirst => 100.0,
    };
    (v_u01 as f64) * scale
}

/// Public, no-lookahead proof that every remaining trick is forced for the
/// acting leader, plus exact settlement of all remaining penalty points.
///
/// O(1) 4-suit bitmask check: every suit held by the leader must either be void
/// in all unseen hands or have its lowest card strictly higher than every unseen
/// card of that suit.
#[inline]
fn exact_sweep_settlement(view: &PlayerView) -> Option<[f32; 4]> {
    if view.trick_len != 0 || view.trick_leader != view.seat || view.hand.is_empty() {
        return None;
    }
    let lh = view.hand.0;
    let unseen = CardSet::FULL.0 & !(view.played.0 | lh);
    for s in 0..4 {
        let sm = 0x1fffu64 << (s * 13);
        let h = lh & sm;
        let u = unseen & sm;
        if h != 0 && u != 0 && h.trailing_zeros() <= 63 - u.leading_zeros() {
            return None;
        }
    }
    let mut raw = view.hand_points;
    let remaining: u32 = 26u32.saturating_sub(raw.iter().map(|&p| p as u32).sum());
    raw[view.seat] = raw[view.seat].saturating_add(remaining as u8);
    Some(hand_outcome_utility_with_rules(
        view.match_scores,
        raw,
        view.target_score,
        view.objective,
        view.allow_moon_minus_26,
    ))
}

/// Fast O(1) forced-sweep settlement directly on `&HandState` (zero `PlayerView` copy).
#[inline]
pub(crate) fn exact_sweep_settlement_state(st: &HandState) -> Option<[f32; 4]> {
    if st.trick_len != 0 {
        return None;
    }
    let leader = st.trick_leader;
    let lh = st.hands[leader].0;
    if lh == 0 {
        return None;
    }
    let unseen = CardSet::FULL.0 & !(st.played.0 | lh);
    for s in 0..4 {
        let sm = 0x1fffu64 << (s * 13);
        let h = lh & sm;
        let u = unseen & sm;
        if h != 0 && u != 0 && h.trailing_zeros() <= 63 - u.leading_zeros() {
            return None;
        }
    }
    let mut raw = st.hand_points;
    let remaining: u32 = 26u32.saturating_sub(raw.iter().map(|&p| p as u32).sum());
    raw[leader] = raw[leader].saturating_add(remaining as u8);
    Some(hand_outcome_utility_with_rules(
        st.match_scores,
        raw,
        st.target_score,
        st.objective,
        st.allow_moon_minus_26,
    ))
}

/// Configuration for `GrandmasterBot v4` (Exact Posterior MH-PIMC + CRN Paired Racing +
/// Thread-Local Exact Double-Dummy Endgame Solver + Stratified Archetype MC-Passer).
#[derive(Clone, Debug)]
pub struct PimcConfig {
    /// Base number of posterior worlds sampled during early/midgame play.
    pub play_worlds: usize,
    /// Number of posterior worlds solved in the exact DD endgame.
    pub endgame_worlds: usize,
    /// Switch to exact Double-Dummy Max^n solver when total unplayed cards `<= endgame_exact_cards`.
    pub endgame_exact_cards: u8,
    /// Node budget per world for the exact DD solver (overflow falls back cleanly to rollout).
    pub endgame_node_limit: u64,
    /// Top-K diverse archetype candidate passes evaluated by MC-Passer (<= 1 = pure heuristic pass).
    pub pass_top_k: usize,
    /// Total rollout worlds for finalists in 3-Stage CRN Racing MC-Passer.
    pub pass_worlds: usize,
    /// Parallelize world evaluation across CPU cores (ideal for `gm-deep` / `advise`).
    pub parallel_worlds: bool,
    /// Whether `rollout_until` uses `play_net.policy_only()` for `p == my` when `play_net` is attached.
    pub neural_rollout_policy: bool,
    /// Root neural policy prior blend weight (divided by `eff_worlds_used.sqrt()`; `0.0` = disabled).
    pub neural_prior_blend: f64,
    /// Optional trick index (`0..11`) at which rollouts evaluate `play_net.policy_value()` as a leaf.
    pub neural_value_leaf_trick: Option<u8>,
    /// Blend weight for neural value leaf vs rollout (`1.0` = return leaf value immediately).
    pub neural_value_leaf_blend: f64,
    /// Opt-in: at the first eligible neural value leaf, replace the factored
    /// estimate with an exact point settlement whenever public information
    /// proves every remaining trick is forced for the acting leader. Default
    /// `false`: existing behavior and checkpoint semantics are untouched.
    pub neural_value_exact_sweep: bool,
    /// Use `play_net` for 50% of opponent rollout moves (`(world_idx + p) & 1 == 0`) for realistic strong defense.
    pub neural_opp_rollout: bool,
    /// Use `play_net` (policy + value leaf) inside MC-Passer world rollouts (`eval_pass_on_worlds`).
    pub neural_pass_rollout: bool,
    /// v10 opt-in: exact systematic Q♠ stratification in `PreparedBelief::sample_worlds_stratified`.
    pub stratified_qs_belief: bool,
    /// v10 opt-in: retain completed DD worlds on deadline + thin-root Bayesian shrinkage with pre-screen EV.
    pub dd_partial_and_shrink: bool,
    /// v10 opt-in: attempt 3-trick exact DD leaf (`trick_idx == 10`, 2,000 node cap) in play/pass rollouts.
    pub rollout_dd3_leaf: bool,
    /// v10 opt-in: use `pass_net` for 50% of simulated opponents inside `sample_pass_worlds`.
    pub neural_opp_pass: bool,
    /// v10 opt-in: unconditional moon-inclusive O(1) sweep (`trick_idx >= 5`), `has_active_moon_run`
    /// `scorers <= 1` fix, and consistent `pass_net` tie-break prior scale in MC-Passer.
    pub v10_moon_and_pass_fixes: bool,
    /// v10 opt-in: treat exact DD roots with `exact_worlds_count == completed && completed >= 12`
    /// as pure exact DD even when pre-screening pruned bad moves or deadline stopped early.
    pub dd_clean_prior: bool,
    /// v10 opt-in: use `play_net` for 100% of opponent rollout moves when `!moon_alert`
    /// (instead of 50% Gen8 heuristic).
    pub full_neural_opp_rollout: bool,
    /// v11 opt-in: 1-to-2-ply αμ / shared-followup root refinement on close early tricks (0..=5).
    pub alpha_mu: bool,
    /// v11 opt-in: Arjonilla et al. early-trick public/private belief mixture weight (`0.0` = disabled).
    pub belief_mix_lambda: f64,
    /// v11.5 opt-in: SIMD-funded αμ v2 (32 worlds, 320 rollout cap, gated 3rd candidate,
    /// ply-2 rollout reservation, and graceful top-2 retention on cap).
    pub alpha_mu_v2: bool,
    /// v11.5 opt-in: sharpness- & ambiguity-adaptive cosine schedule for `belief_mix_lambda`.
    pub belief_mix_adaptive: bool,
    /// v11.5 opt-in: exact Arjonilla linear mixture `(1-λ)P_private + λP_uniform` instead of geometric tempering.
    pub belief_mix_linear: bool,
    /// v11.5 opt-in: use `pass_net` for 100% of simulated opponents inside `sample_pass_worlds`.
    pub full_neural_opp_pass: bool,
    /// v11.5 opt-in: variance-calibrated `pass_net` prior shrinkage weight in MC-Passer (`0.0` = disabled).
    pub pass_prior_blend: f64,
    /// v11.5/v12 opt-in: eliminate Co-Defender Perfection Delusion during opponent moon threats
    /// (keep realistic mixed co-defender rollouts instead of forcing 100% `opp-sharp-def`, and
    /// blend endgame DD 0.65/0.35 with realistic rollouts during `StopMoon`/`WatchMoon`).
    pub moon_safe_def: bool,
    /// v12/v13 calibrated log-prob prior blend weight when `root_transformer` is attached
    /// (replaces `play_net` root prior at 0 extra cost; ignored when `root_transformer.is_none()`).
    pub root_transformer_prior_blend: f64,
    /// v13 opt-in: cap the `1 / sqrt(eff_worlds_used)` prior denominator at `sqrt(144)` when
    /// `root_transformer` is attached, preventing larger PIMC world budgets (`gm-ultra`) from
    /// diluting the `V4TransformerNet` root policy prior.
    pub root_transformer_prior_non_diluting: bool,
    /// v12 opt-in: temperature applied to `V4TransformerNet` raw belief logits before Exact-DP
    /// (`1.0` = natively calibrated Sinkhorn+DP logits).
    pub root_transformer_belief_temp: f32,
    /// v12 opt-in: prefer `PlayPolicyValueNet::belief_logits_into` (`4.76us` V4Student unified
    /// belief head) over legacy `belief_net` when `root_transformer` is not attached.
    pub use_play_v4_belief: bool,
    /// v13 Neon Top-K RootTF+PIMC Pass Search configuration.
    pub pass_search: crate::search::pass_rollout::PassSearchConfig,
    /// Optional human-opponent rollout probability `[0.0, 1.0]` when `opp_human_play` is attached.
    /// Defaults to `0.0` (disabled) until Boat-gated positive. Never applies to focal seat `my`.
    pub opp_human_blend: f64,
    /// When `true` and `opp_human_play` is attached, apply human-opponent rollouts ONLY during
    /// opponent moon threats / realistic co-defender defense (`co_def_realistic || opp_moon_threat`).
    pub opp_human_moon_only: bool,
}

impl PimcConfig {
    /// Enable the full v10 candidate search suite.
    pub fn enable_v10_search(&mut self) {
        self.neural_value_exact_sweep = true;
        self.stratified_qs_belief = true;
        self.dd_partial_and_shrink = true;
        self.rollout_dd3_leaf = true;
        self.neural_opp_pass = true;
        self.v10_moon_and_pass_fixes = true;
        self.dd_clean_prior = true;
        self.full_neural_opp_rollout = true;
    }

    /// Ultra-fast PIMC suitable for large tournament benchmarks & SearchWeights co-evolution.
    pub fn fast() -> Self {
        Self {
            play_worlds: 20,
            endgame_worlds: 20,
            endgame_exact_cards: 20, // 5 tricks
            endgame_node_limit: 120_000,
            pass_top_k: 8,
            pass_worlds: 42, // exact multiple of 3 for 1/3 Q♠ stratification
            parallel_worlds: false,
            neural_rollout_policy: true,
            neural_prior_blend: 0.75,
            neural_value_leaf_trick: Some(8),
            neural_value_leaf_blend: 0.35,
            neural_value_exact_sweep: false,
            neural_opp_rollout: true,
            neural_pass_rollout: true,
            stratified_qs_belief: false,
            dd_partial_and_shrink: false,
            rollout_dd3_leaf: false,
            neural_opp_pass: false,
            v10_moon_and_pass_fixes: false,
            dd_clean_prior: false,
            full_neural_opp_rollout: false,
            alpha_mu: false,
            belief_mix_lambda: 0.0,
            alpha_mu_v2: false,
            belief_mix_adaptive: false,
            belief_mix_linear: false,
            full_neural_opp_pass: false,
            pass_prior_blend: 0.0,
            moon_safe_def: false,
            root_transformer_prior_blend: 0.85,
            root_transformer_prior_non_diluting: false,
            root_transformer_belief_temp: 1.0,
            use_play_v4_belief: false,
            pass_search: crate::search::pass_rollout::PassSearchConfig::disabled(),
            opp_human_blend: 0.0,
            opp_human_moon_only: false,
        }
    }

    /// Standard Grandmaster strength (v12/v13 verified stack: V4C Root Transformer + 8-desc PassV4 + 5-trick DD20 + 0.08 linear belief mix).
    pub fn standard() -> Self {
        Self {
            play_worlds: 96,
            endgame_worlds: 64,
            endgame_exact_cards: 20, // 5 tricks (v12 gated: +13.2 4xGM / +26.8 Zoo, -68..-83 ms DeepDD)
            endgame_node_limit: 400_000,
            pass_top_k: 10,
            pass_worlds: 141, // exact multiple of 3 for 1/3 Q♠ stratification
            parallel_worlds: false,
            neural_rollout_policy: true,
            neural_prior_blend: 0.75,
            neural_value_leaf_trick: Some(8),
            neural_value_leaf_blend: 0.35,
            neural_value_exact_sweep: true,
            neural_opp_rollout: true,
            neural_pass_rollout: true,
            stratified_qs_belief: true,
            dd_partial_and_shrink: true,
            rollout_dd3_leaf: true,
            neural_opp_pass: true,
            v10_moon_and_pass_fixes: true,
            dd_clean_prior: true,
            full_neural_opp_rollout: true,
            alpha_mu: true,
            belief_mix_lambda: 0.08,
            alpha_mu_v2: false,
            belief_mix_adaptive: false,
            belief_mix_linear: false,
            full_neural_opp_pass: false,
            pass_prior_blend: 0.0,
            moon_safe_def: true,
            root_transformer_prior_blend: 0.85,
            root_transformer_prior_non_diluting: false,
            root_transformer_belief_temp: 1.0,
            use_play_v4_belief: false,
            pass_search: crate::search::pass_rollout::PassSearchConfig::disabled(),
            opp_human_blend: 0.0,
            opp_human_moon_only: false,
        }
    }

    /// Deep Advisor / Tournament-Killer mode (multi-core parallel worlds + v12/v13 5-trick exact DD endgame).
    pub fn deep() -> Self {
        Self {
            play_worlds: 112,
            endgame_worlds: 64,
            endgame_exact_cards: 20, // 5 tricks (v12 gated: cures Trick-6/7 108 ms DD deadline collapse)
            endgame_node_limit: 900_000,
            pass_top_k: 12,
            pass_worlds: 141, // exact multiple of 3 for 1/3 Q♠ stratification
            parallel_worlds: true,
            neural_rollout_policy: true,
            neural_prior_blend: 0.75,
            neural_value_leaf_trick: Some(8),
            neural_value_leaf_blend: 0.35,
            neural_value_exact_sweep: true,
            neural_opp_rollout: true,
            neural_pass_rollout: true,
            stratified_qs_belief: true,
            dd_partial_and_shrink: true,
            rollout_dd3_leaf: true,
            neural_opp_pass: true,
            v10_moon_and_pass_fixes: true,
            dd_clean_prior: true,
            full_neural_opp_rollout: true,
            alpha_mu: true,
            belief_mix_lambda: 0.08,
            alpha_mu_v2: false,
            belief_mix_adaptive: false,
            belief_mix_linear: false,
            full_neural_opp_pass: false,
            pass_prior_blend: 0.0,
            moon_safe_def: true,
            root_transformer_prior_blend: 0.85,
            root_transformer_prior_non_diluting: false,
            root_transformer_belief_temp: 1.0,
            use_play_v4_belief: false,
            pass_search: crate::search::pass_rollout::PassSearchConfig::disabled(),
            opp_human_blend: 0.0,
            opp_human_moon_only: false,
        }
    }

    /// Max-Elo Grandmaster mode (240 posterior MH-PIMC worlds + 80-world exact DD + 282-world 16-archetype MC-Passer).
    pub fn ultra() -> Self {
        #[cfg(feature = "native")]
        {
            Self {
                play_worlds: 240,
                endgame_worlds: 80,
                endgame_exact_cards: 20, // 5 tricks exact DD (v12 gated: +46.1 4xGM / +27.7 Zoo w/ RootTF)
                endgame_node_limit: 900_000,
                pass_top_k: 16,
                pass_worlds: 282, // exact multiple of 3 for 1/3 Q♠ stratification
                parallel_worlds: true,
                neural_rollout_policy: true,
                neural_prior_blend: 0.75,
                neural_value_leaf_trick: Some(8),
                neural_value_leaf_blend: 0.35,
                neural_value_exact_sweep: true,
                neural_opp_rollout: true,
                neural_pass_rollout: true,
                stratified_qs_belief: true,
                dd_partial_and_shrink: true,
                rollout_dd3_leaf: true,
                neural_opp_pass: true,
                v10_moon_and_pass_fixes: true,
                dd_clean_prior: true,
                full_neural_opp_rollout: true,
                alpha_mu: true,
                belief_mix_lambda: 0.08,
                alpha_mu_v2: false,
                belief_mix_adaptive: false,
                belief_mix_linear: false,
                full_neural_opp_pass: false,
                pass_prior_blend: 0.0,
                moon_safe_def: true,
                root_transformer_prior_blend: 0.85,
                root_transformer_prior_non_diluting: false,
                root_transformer_belief_temp: 1.0,
                use_play_v4_belief: false,
                pass_search: crate::search::pass_rollout::PassSearchConfig::disabled(),
            opp_human_blend: 0.0,
            opp_human_moon_only: false,
            }
        }
        #[cfg(not(feature = "native"))]
        {
            Self {
                play_worlds: 240,
                endgame_worlds: 80,
                endgame_exact_cards: 20, // 5 tricks exact DD in single-threaded WASM (fast & high solve %)
                endgame_node_limit: 400_000,
                pass_top_k: 16,
                pass_worlds: 282, // exact multiple of 3 for 1/3 Q♠ stratification
                parallel_worlds: false,
                neural_rollout_policy: true,
                neural_prior_blend: 0.75,
                neural_value_leaf_trick: Some(8),
                neural_value_leaf_blend: 0.35,
                neural_value_exact_sweep: true,
                neural_opp_rollout: true,
                neural_pass_rollout: true,
                stratified_qs_belief: true,
                dd_partial_and_shrink: true,
                rollout_dd3_leaf: true,
                neural_opp_pass: true,
                v10_moon_and_pass_fixes: true,
                dd_clean_prior: true,
                full_neural_opp_rollout: true,
                alpha_mu: true,
                belief_mix_lambda: 0.08,
                alpha_mu_v2: false,
                belief_mix_adaptive: false,
                belief_mix_linear: false,
                full_neural_opp_pass: false,
                pass_prior_blend: 0.0,
                moon_safe_def: true,
                root_transformer_prior_blend: 0.85,
                root_transformer_prior_non_diluting: false,
                root_transformer_belief_temp: 1.0,
                use_play_v4_belief: false,
                pass_search: crate::search::pass_rollout::PassSearchConfig::disabled(),
            opp_human_blend: 0.0,
            opp_human_moon_only: false,
            }
        }
    }
}

/// Numerically stable 5-class moon probability softmax masked by `OutcomeContext::moon_eligible()`.
/// Class 0 = normal hand, classes 1..=4 = relative seats 0..=3 shooting the moon.
#[inline]
pub(crate) fn masked_moon_class_probs(
    value_logits: &[f32],
    ctx: &crate::bots::nnue::OutcomeContext,
) -> [f64; 5] {
    if value_logits.len() < 5 {
        return [0.0; 5];
    }
    let moon_elig = ctx.moon_eligible();
    let any_moon_done = ctx.queen_completed.is_some_and(|s| ctx.h[s] >= 13);
    let allow = [
        !any_moon_done,
        moon_elig[0],
        moon_elig[1],
        moon_elig[2],
        moon_elig[3],
    ];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..5 {
        if allow[i] && value_logits[i].is_finite() && value_logits[i] > max_l {
            max_l = value_logits[i];
        }
    }
    if !max_l.is_finite() {
        return [0.0; 5];
    }
    let mut exps = [0.0f64; 5];
    let mut sum = 0.0f64;
    for i in 0..5 {
        if allow[i] && value_logits[i].is_finite() {
            let e = f64::from((value_logits[i] - max_l).exp());
            exps[i] = e;
            sum += e;
        }
    }
    if sum <= 0.0 {
        return [0.0; 5];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

/// Sum neural policy probabilities over exact equivalence classes before taking `ln`,
/// eliminating the artificial `-ln(k)` penalty on `k`-card equivalent runs.
/// Returns `(log_prior_per_card, summed_prob_by_rep)`.
#[inline]
pub(crate) fn eq_class_log_prior(
    probs: &[f32; 52],
    legal: CardSet,
    blockers: CardSet,
) -> ([f32; 52], [f64; 52]) {
    let mut eq_prob = [0.0f64; 52];
    for c in legal.iter() {
        let rep = equivalent_representative(c, legal, blockers);
        let p = (probs[c.index()] as f64).max(0.0);
        if p.is_finite() {
            eq_prob[rep.index()] += p;
        }
    }
    let mut p_max = 0.0f64;
    for c in legal.iter() {
        let rep = equivalent_representative(c, legal, blockers);
        let p = eq_prob[rep.index()];
        if p > p_max {
            p_max = p;
        }
    }
    let p_max = p_max.max(1e-9);
    let mut lp = [f32::NEG_INFINITY; 52];
    for c in legal.iter() {
        let rep = equivalent_representative(c, legal, blockers);
        lp[c.index()] = ((eq_prob[rep.index()] / p_max).max(1e-6).ln()) as f32;
    }
    (lp, eq_prob)
}

/// Smooth Empirical-Bayes variance gate `1 / (1 + (gap / (1.5 * se))^4)`.
/// Equals 1.0 on ties (`gap == 0`), smoothly decays to 0 when `gap >> se`.
#[inline]
pub(crate) fn eb_variance_gate(gap: f64, se: f64) -> f64 {
    if gap <= 1e-6 || !se.is_finite() {
        return 1.0;
    }
    if se <= 1e-6 {
        return 0.0;
    }
    let z = gap / se;
    1.0 / (1.0 + (z / 1.5).powi(4))
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A sampled opponent may know only one side of the focal player's pass.
pub(crate) fn rollout_observation(
    view: &PlayerView,
    rules: crate::ml::obs::ModelRules,
) -> CanonicalObs {
    let hold = view.pass_dir == PassDirection::Hold;
    CanonicalObs::from_player_view(
        view,
        rules,
        hold || view.passed_out.len() == 3,
        hold || view.received.len() == 3,
    )
}

enum PreparedSampler {
    Single(PreparedBelief),
    Linear(crate::search::is_search::PreparedMixedBelief),
}

/// Non-NN Grandmaster Hearts Engine (v5) combining:
/// 1. Exact Posterior Bitboard MH-Sampler with O(52) Bayesian clues & constraint propagation
/// 2. Heterogeneous CRN-Safe Opponent Rollout Ensemble with direct `&HandState` rollouts,
///    zero-point early exit, and 2-trick exact DD leaf cutoff
/// 3. 3-Stage CRN Paired Racing (Successive Halving) at both PIMC play root and MC-Passer
/// 4. Thread-local Exact Double-Dummy Max^n Endgame Solver with world deduplication,
///    unbiased pre-screening, and strategy-fusion rollout blending
/// 5. Diverse-Archetype MC-Passer with exact 1/3 Stratified Q♠ placement
pub struct GrandmasterBot {
    pub label: String,
    pub rollout_bot: HeuristicBot,
    pub(crate) opp_bots: [HeuristicBot; 4],
    pub search_weights: SearchWeights,
    pub cfg: PimcConfig,
    pass_rules: (MatchObjective, bool),
    pub(crate) dd_lut: bool,
    pub(crate) dd_budget_ms: Option<u64>,
    pub(crate) play_budget_ms: Option<u64>,
    seed_counter: AtomicU64,
    /// Optional neural belief model (`.ihbn` belief). When `Some`, play /
    /// endgame worlds are drawn from the exact-DP neural sampler
    /// (`PreparedBelief`), falling back to the Wave 1 MH sampler only on
    /// `InconsistentObservation`. Default `None`: Wave 1 behavior untouched.
    pub belief_net: Option<Arc<IhbnModel>>,
    /// Optional play policy/value network. When `Some`, my rollout decisions
    /// use the fast neural policy (`policy_only`) inside rollouts.
    pub play_net: Option<Arc<PlayPolicyValueNet>>,
    /// Optional pass ranker network. When `Some`, its top-K triples seed /
    /// replace the MC-Passer candidate set (see `evaluate_pass_candidates`).
    pub pass_net: Option<Arc<PassRankerNet>>,
    /// Optional v12 Root Transformer network (`V4TransformerNet`, INT8 SIMD).
    /// When `Some`, evaluated once per non-trivial play root via `eval_root_tl` to supply
    /// unified `[52x3]` Sinkhorn+DP belief logits, calibrated `legal_policy_probs` root prior,
    /// and zero-cost early moon-threat escalation. Default `None`: v11 behavior untouched.
    pub root_transformer: Option<Arc<crate::ml::V4TransformerNet>>,
    /// Optional human-opponent play policy network (`PlayPolicyValueNet`) trained on real human
    /// games. When `Some` and `cfg.opp_human_blend > 0.0`, deterministically models OPPONENT
    /// rollout moves (`p != my`) while focal seat `my` ALWAYS continues using `play_net`.
    pub opp_human_play: Option<Arc<PlayPolicyValueNet>>,
    /// Optional diagnostic counter: the number of first eligible neural value
    /// leaf queries evaluated (empty-table, lead, in the leaf trick window).
    /// Purely observational and `None` by default.
    pub(crate) leaf_first_queries: Option<Arc<AtomicU64>>,
    /// Optional diagnostic counter: how many of those first leaf queries the
    /// public exact-sweep proof matched. Purely observational and `None` by
    /// default.
    pub(crate) leaf_proof_matches: Option<Arc<AtomicU64>>,
}

impl GrandmasterBot {
    pub fn new(label: impl Into<String>, weights: HeuristicWeights, cfg: PimcConfig) -> Self {
        Self::with_search_weights(label, weights, SearchWeights::default(), cfg)
    }

    pub fn with_search_weights(
        label: impl Into<String>,
        weights: HeuristicWeights,
        search_weights: SearchWeights,
        cfg: PimcConfig,
    ) -> Self {
        let rollout_bot = HeuristicBot::new("rollout-primary", weights.clone());

        // Heterogeneous CRN-safe opponent ensemble:
        // [0] primary weights
        // [1] sharp moon-defense specialist
        // [2] Gen 6 Champion (diverse lead/void style)
        // [3] aggressive-spade / cautious-moon variant
        let mut w_sharp_def = weights.clone();
        w_sharp_def.moon_stop_pts_trigger = 13.0;
        w_sharp_def.moon_stop_early_hearts = 3.5;
        w_sharp_def.moon_def_kill_bonus *= 1.15;

        let mut w_aggro_spade = weights.clone();
        w_aggro_spade.lead_bleed_spades_bonus *= 1.25;
        w_aggro_spade.moon_shoot_threshold += 1.5;
        w_aggro_spade.follow_void_behind_risk *= 1.15;

        let opp_bots = [
            HeuristicBot::new("opp-primary", weights),
            HeuristicBot::new("opp-sharp-def", w_sharp_def),
            HeuristicBot::new("opp-gen6", HeuristicWeights::gen6_champion()),
            HeuristicBot::new("opp-aggro-spade", w_aggro_spade),
        ];

        Self {
            label: label.into(),
            rollout_bot,
            opp_bots,
            search_weights,
            cfg,
            pass_rules: (MatchObjective::WinnerTakeAll, false),
            dd_lut: false,
            dd_budget_ms: None,
            play_budget_ms: None,
            seed_counter: AtomicU64::new(0x517CC1B727220A95),
            belief_net: None,
            play_net: None,
            pass_net: None,
            root_transformer: None,
            opp_human_play: None,
            leaf_first_queries: None,
            leaf_proof_matches: None,
        }
    }

    /// Set an optional per-play soft wall-clock ceiling (in milliseconds) for PIMC racing & αμ.
    /// When `None` (default), PIMC racing is 100% deterministic and clock-independent.
    pub fn set_play_budget_ms(&mut self, ms: Option<u64>) {
        self.play_budget_ms = ms;
    }

    /// Smoothly throttle search budgets based on remaining match clock (e.g. PlayOK 7-minute timer)
    /// so live matches never flag on time while keeping full Grandmaster strength when >= 120s remain.
    pub fn apply_clock_guardrails(&mut self, time_remaining_ms: u64) {
        let cap_opt = |slot: &mut Option<u64>, cap: u64| {
            *slot = Some(slot.map_or(cap, |cur| cur.min(cap)));
        };
        if time_remaining_ms >= 120_000 {
            cap_opt(&mut self.play_budget_ms, 600);
        } else if time_remaining_ms >= 60_000 {
            cap_opt(&mut self.play_budget_ms, 250);
            cap_opt(&mut self.dd_budget_ms, 108);
            self.cfg.play_worlds = self.cfg.play_worlds.min(144);
        } else if time_remaining_ms >= 25_000 {
            self.cfg.alpha_mu = false;
            self.cfg.alpha_mu_v2 = false;
            self.cfg.play_worlds = self.cfg.play_worlds.min(96);
            self.cfg.endgame_worlds = self.cfg.endgame_worlds.min(48);
            self.cfg.pass_worlds = self.cfg.pass_worlds.min(90);
            cap_opt(&mut self.play_budget_ms, 100);
            cap_opt(&mut self.dd_budget_ms, 60);
        } else {
            self.cfg.alpha_mu = false;
            self.cfg.alpha_mu_v2 = false;
            self.cfg.play_worlds = self.cfg.play_worlds.min(32);
            self.cfg.endgame_worlds = self.cfg.endgame_worlds.min(24);
            self.cfg.pass_worlds = self.cfg.pass_worlds.min(42);
            self.cfg.pass_top_k = self.cfg.pass_top_k.min(6);
            cap_opt(&mut self.play_budget_ms, 40);
            cap_opt(&mut self.dd_budget_ms, 30);
        }
    }

    /// Score- and hand-aware match-clock budget controller (e.g. PlayOK 7-minute clock).
    ///
    /// - Keeps a hard 45s safety buffer and estimates remaining non-trivial decisions from
    ///   `target_score - max(match_scores)` and `cards_in_hand`.
    /// - For `gm-ultra`, scales search UP into two clock-funded deep tiers (`clock-high` /
    ///   `clock-high-dd7` and `clock-med`) when abundant per-decision budget exists
    ///   (`>= 150s` remaining and `>= 900ms/decision`), funding deeper PIMC worlds, 6-trick
    ///   (24-card) and 7-trick (28-card) exact DD, wider MC-Passer, and deeper αμ v2 on close
    ///   moves while forced/trivial moves still exit immediately.
    /// - For normal/low clock or non-`gm-ultra` tiers, delegates to `apply_clock_guardrails`
    ///   so live matches never flag.
    pub fn apply_clock_budget(
        &mut self,
        time_remaining_ms: u64,
        match_scores: [u16; 4],
        target_score: u16,
        cards_in_hand: u8,
    ) -> &'static str {
        let max_score = match_scores.iter().copied().max().unwrap_or(0);
        let target = target_score.max(1);
        let rem_hands = ((target.saturating_sub(max_score) as f64) / 13.5)
            .ceil()
            .clamp(1.0, 14.0);
        let rem_dec = (rem_hands - 1.0) * 9.0 + (cards_in_hand as f64 * 0.72).max(1.0);
        let per_decision_ms = (time_remaining_ms.saturating_sub(45_000) as f64) / rem_dec;

        if self.label == "gm-ultra" && time_remaining_ms >= 150_000 && per_decision_ms >= 900.0 {
            if time_remaining_ms >= 220_000 && per_decision_ms >= 1_400.0 {
                self.cfg.play_worlds = self.cfg.play_worlds.max(480);
                self.play_budget_ms = Some(1_600);
                self.cfg.endgame_worlds = self.cfg.endgame_worlds.max(160);
                self.cfg.pass_worlds = self.cfg.pass_worlds.max(564);
                self.cfg.pass_top_k = self.cfg.pass_top_k.max(22);
                self.cfg.alpha_mu = true;
                self.cfg.alpha_mu_v2 = true;
                if cards_in_hand <= 7 && time_remaining_ms >= 240_000 {
                    self.cfg.endgame_exact_cards = self.cfg.endgame_exact_cards.max(28);
                    self.dd_budget_ms = Some(900);
                    self.cfg.endgame_node_limit = self.cfg.endgame_node_limit.max(2_500_000);
                    return "clock-high-dd7";
                }
                self.cfg.endgame_exact_cards = self.cfg.endgame_exact_cards.max(24);
                self.dd_budget_ms = Some(650);
                self.cfg.endgame_node_limit = self.cfg.endgame_node_limit.max(1_600_000);
                return "clock-high";
            }

            self.cfg.play_worlds = self.cfg.play_worlds.max(360);
            self.play_budget_ms = Some(900);
            self.cfg.endgame_worlds = self.cfg.endgame_worlds.max(120);
            self.cfg.endgame_exact_cards = self.cfg.endgame_exact_cards.max(24);
            self.dd_budget_ms = Some(350);
            self.cfg.endgame_node_limit = self.cfg.endgame_node_limit.max(1_600_000);
            self.cfg.pass_worlds = self.cfg.pass_worlds.max(420);
            self.cfg.pass_top_k = self.cfg.pass_top_k.max(18);
            self.cfg.alpha_mu = true;
            self.cfg.alpha_mu_v2 = true;
            return "clock-med";
        }

        self.apply_clock_guardrails(time_remaining_ms);
        if time_remaining_ms >= 120_000 {
            "clock-normal"
        } else if time_remaining_ms >= 60_000 {
            "clock-cautious"
        } else if time_remaining_ms >= 25_000 {
            "clock-low"
        } else {
            "clock-critical"
        }
    }

    /// Attach shared diagnostic counters for the first eligible neural value
    /// leaf queries and public exact-sweep proof matches. Pure observation:
    /// the proof is computed for counting only unless `neural_value_exact_sweep`
    /// is set. Counter work can still affect a wall-clock-limited search.
    /// Builder form.
    pub fn with_leaf_diagnostics(
        mut self,
        first_leaf_queries: Arc<AtomicU64>,
        proved_leaf_queries: Arc<AtomicU64>,
    ) -> Self {
        self.leaf_first_queries = Some(first_leaf_queries);
        self.leaf_proof_matches = Some(proved_leaf_queries);
        self
    }

    /// Attach (or clear) shared diagnostic leaf counters in place.
    pub fn set_leaf_diagnostics(&mut self, counters: Option<(Arc<AtomicU64>, Arc<AtomicU64>)>) {
        match counters {
            Some((first, proved)) => {
                self.leaf_first_queries = Some(first);
                self.leaf_proof_matches = Some(proved);
            }
            None => {
                self.leaf_first_queries = None;
                self.leaf_proof_matches = None;
            }
        }
    }

    /// The attached `(first_leaf_queries, proved_leaf_queries)` counters, if any.
    pub fn leaf_diagnostics(&self) -> Option<(&Arc<AtomicU64>, &Arc<AtomicU64>)> {
        match (&self.leaf_first_queries, &self.leaf_proof_matches) {
            (Some(first), Some(proved)) => Some((first, proved)),
            _ => None,
        }
    }

    /// Whether any leaf diagnostic counter is attached.
    #[inline]
    fn leaf_diagnostics_enabled(&self) -> bool {
        self.leaf_first_queries.is_some() || self.leaf_proof_matches.is_some()
    }

    #[inline]
    pub(crate) fn count_leaf_first_query(&self) {
        if let Some(c) = &self.leaf_first_queries {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn count_leaf_proof_match(&self) {
        if let Some(c) = &self.leaf_proof_matches {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Compute the public exact-sweep proof at most once per leaf query, only
    /// when the exact-sweep flag or a diagnostic counter asks for it. Returns
    /// the exact all-seat settlement utility when the proof holds.
    #[inline]
    pub(crate) fn leaf_exact_sweep(&self, pv: &PlayerView) -> Option<[f32; 4]> {
        if !(self.cfg.neural_value_exact_sweep || self.leaf_diagnostics_enabled()) {
            return None;
        }
        self.count_leaf_first_query();
        let proved = exact_sweep_settlement(pv);
        if proved.is_some() {
            self.count_leaf_proof_match();
        }
        proved
    }

    /// Rules for legacy pass callers that supply only a target score.
    pub fn with_pass_rules(mut self, objective: MatchObjective, allow_moon_minus_26: bool) -> Self {
        self.pass_rules = (objective, allow_moon_minus_26);
        self
    }

    /// Attach (or replace) the neural belief model. Builder form.
    pub fn with_belief_net(mut self, net: Arc<IhbnModel>) -> Self {
        self.belief_net = Some(net);
        self
    }
    /// Attach (or replace) the play policy/value network. Builder form.
    pub fn with_play_net(mut self, net: Arc<PlayPolicyValueNet>) -> Self {
        self.play_net = Some(net);
        self
    }
    /// Attach (or replace) the pass ranker network. Builder form.
    pub fn with_pass_net(mut self, net: Arc<PassRankerNet>) -> Self {
        self.pass_net = Some(net);
        self
    }
    /// Attach all optional neural models at once. Builder form.
    pub fn with_neural_models(
        mut self,
        belief_net: Option<Arc<IhbnModel>>,
        play_net: Option<Arc<PlayPolicyValueNet>>,
        pass_net: Option<Arc<PassRankerNet>>,
    ) -> Self {
        self.belief_net = belief_net;
        self.play_net = play_net;
        self.pass_net = pass_net;
        self
    }
    pub fn set_belief_net(&mut self, net: Option<Arc<IhbnModel>>) {
        self.belief_net = net;
    }
    pub fn set_play_net(&mut self, net: Option<Arc<PlayPolicyValueNet>>) {
        self.play_net = net;
    }
    pub fn set_pass_net(&mut self, net: Option<Arc<PassRankerNet>>) {
        self.pass_net = net;
    }
    pub fn with_root_transformer(mut self, net: Arc<crate::ml::V4TransformerNet>) -> Self {
        self.root_transformer = Some(net);
        self
    }
    pub fn set_root_transformer(&mut self, net: Option<Arc<crate::ml::V4TransformerNet>>) {
        self.root_transformer = net;
    }
    /// Attach (or replace) the optional human-opponent rollout play policy network. Builder form.
    pub fn with_opp_human_play(mut self, net: Arc<PlayPolicyValueNet>) -> Self {
        self.opp_human_play = Some(net);
        self
    }
    /// Attach (or clear) the optional human-opponent rollout play policy network in place.
    pub fn set_opp_human_play(&mut self, net: Option<Arc<PlayPolicyValueNet>>) {
        self.opp_human_play = net;
    }

    #[inline]
    fn effective_belief_mix_lambda(&self, pb: &PreparedBelief, trick_idx: u8) -> f64 {
        if self.cfg.belief_mix_lambda <= 0.0 || trick_idx >= 7 {
            return 0.0;
        }
        if self.cfg.belief_mix_adaptive {
            let mix_cfg = crate::search::is_search::BeliefMixtureConfig::adaptive_cosine(
                self.cfg.belief_mix_lambda,
            );
            mix_cfg.adaptive_lambda(pb, trick_idx)
        } else {
            let mix_cfg = crate::search::is_search::BeliefMixtureConfig::with_early_lambda(
                self.cfg.belief_mix_lambda,
            );
            mix_cfg.lambda_for_trick(trick_idx)
        }
    }

    /// Fixed (non-adaptive) geometric tempering lambda when applicable, so we can scale logits
    /// BEFORE building the Exact-DP table (1 DP build instead of 2; Bug #3 fix).
    #[inline]
    fn fixed_geometric_mix_lambda(&self, trick_idx: u8) -> f64 {
        if self.cfg.belief_mix_lambda > 0.0
            && !self.cfg.belief_mix_linear
            && !self.cfg.belief_mix_adaptive
            && trick_idx < 7
        {
            crate::search::is_search::BeliefMixtureConfig::with_early_lambda(
                self.cfg.belief_mix_lambda,
            )
            .lambda_for_trick(trick_idx)
        } else {
            0.0
        }
    }

    /// Build a `PreparedSampler` from raw `[52x3]` belief logits (reused across `V4TransformerNet`,
    /// `PlayNetV4Student`, and legacy `belief_net`) with single-pass DP when geometric tempering
    /// has a known fixed `lambda`.
    fn prepare_sampler_from_logits(
        &self,
        view: &PlayerView,
        raw_156: &[f32; 156],
        temp: f32,
    ) -> Option<PreparedSampler> {
        let inv_t = 1.0 / temp.max(1e-3);
        let mut logits = std::array::from_fn(|c| {
            std::array::from_fn(|j| raw_156[c * 3 + j] * inv_t)
        });
        let fixed_geom = self.fixed_geometric_mix_lambda(view.trick_idx);
        if fixed_geom > 1e-9 {
            let s = (1.0 - fixed_geom).clamp(0.0, 1.0) as f32;
            for row in &mut logits {
                for v in row {
                    *v *= s;
                }
            }
            return PreparedBelief::prepare(view, &logits)
                .ok()
                .map(PreparedSampler::Single);
        }
        let pb = PreparedBelief::prepare(view, &logits).ok()?;
        let lambda = self.effective_belief_mix_lambda(&pb, view.trick_idx);
        if lambda > 1e-9 {
            if self.cfg.belief_mix_linear {
                return Some(PreparedSampler::Linear(
                    crate::search::is_search::PreparedMixedBelief::from_private_with_lambda(
                        pb, lambda,
                    ),
                ));
            }
            if let Ok(mixed) =
                crate::search::is_search::build_mixed_prepared_belief_with_lambda(&pb, lambda)
            {
                return Some(PreparedSampler::Single(mixed));
            }
        }
        Some(PreparedSampler::Single(pb))
    }

    fn eval_legacy_belief_logits(&self, view: &PlayerView) -> Option<[f32; 156]> {
        let net = self.belief_net.as_ref()?;
        let rules = crate::ml::obs::ModelRules::from_u32(net.rules_id)?;
        let obs = rollout_observation(view, rules);
        let mut idx_buf = [0usize; crate::ml::obs::MAX_PLAY_SPARSE_INDICES];
        let idx_len = crate::ml::obs::sparse_indices_play_buf(&obs, &mut idx_buf);
        let mut logits_arr = [0.0f32; 156];
        net.belief_logits_into(&idx_buf[..idx_len], &mut logits_arr)
            .ok()?;
        Some(logits_arr)
    }

    /// Prepare the exact-DP neural belief table once for `view` (when a belief
    /// net is attached and the observation is consistent). Reusing this across
    /// PIMC racing rounds avoids running the neural forward pass + DP 3x per move.
    pub fn prepare_belief_for_view(&self, view: &PlayerView) -> Option<PreparedBelief> {
        let raw = self.eval_legacy_belief_logits(view)?;
        let mut logits = std::array::from_fn(|c| std::array::from_fn(|j| raw[c * 3 + j]));
        if self.cfg.belief_mix_lambda > 0.0 && !self.cfg.belief_mix_adaptive && view.trick_idx < 7 {
            let lambda = crate::search::is_search::BeliefMixtureConfig::with_early_lambda(
                self.cfg.belief_mix_lambda,
            )
            .lambda_for_trick(view.trick_idx);
            if lambda > 1e-9 {
                let s = (1.0 - lambda).clamp(0.0, 1.0) as f32;
                for row in &mut logits {
                    for v in row {
                        *v *= s;
                    }
                }
                return PreparedBelief::prepare(view, &logits).ok();
            }
        }
        let pb = PreparedBelief::prepare(view, &logits).ok()?;
        let lambda = self.effective_belief_mix_lambda(&pb, view.trick_idx);
        if lambda > 1e-9 {
            if let Ok(mixed) =
                crate::search::is_search::build_mixed_prepared_belief_with_lambda(&pb, lambda)
            {
                return Some(mixed);
            }
        }
        Some(pb)
    }

    fn prepare_sampler_for_view(&self, view: &PlayerView) -> Option<PreparedSampler> {
        let raw = self.eval_legacy_belief_logits(view)?;
        self.prepare_sampler_from_logits(view, &raw, 1.0)
    }

    /// Sample posterior worlds for `view`: neural exact-DP sampler when a
    /// belief net is attached, falling back to the Wave 1 MH sampler only
    /// if the neural preparation reports `InconsistentObservation`.
    pub fn sample_worlds_for_view(
        &self,
        view: &PlayerView,
        count: usize,
        rng: &mut SmallRng,
    ) -> Vec<SampledWorld> {
        let prepared = self.prepare_sampler_for_view(view);
        self.sample_worlds_with_prepared(prepared.as_ref(), view, count, rng)
    }

    #[inline]
    fn sample_worlds_with_prepared(
        &self,
        prepared: Option<&PreparedSampler>,
        view: &PlayerView,
        count: usize,
        rng: &mut SmallRng,
    ) -> Vec<SampledWorld> {
        match prepared {
            Some(PreparedSampler::Single(p)) => {
                if self.cfg.stratified_qs_belief {
                    p.sample_worlds_stratified(count, rng)
                } else {
                    p.sample_worlds(count, rng)
                }
            }
            Some(PreparedSampler::Linear(m)) => {
                m.sample_worlds(count, self.cfg.stratified_qs_belief, rng)
            }
            None => sample_worlds_with_weights(view, count, &self.search_weights, rng),
        }
    }

    #[inline]
    fn eval_play_net_with_legal(
        net: &PlayPolicyValueNet,
        view: &PlayerView,
        legal: CardSet,
    ) -> Option<Card> {
        let obs = rollout_observation(view, net.rules);
        let c = Card(net.best_legal_card(&obs)? as u8);
        if legal.contains(c) {
            Some(c)
        } else {
            None
        }
    }

    #[inline]
    fn eval_play_net_from_state(
        net: &PlayPolicyValueNet,
        state: &HandState,
        seat: usize,
    ) -> Option<Card> {
        let legal = crate::core::rules::legal_moves_with_profile(
            state.hands[seat],
            state.lead_suit(),
            state.trick_idx,
            state.hearts_broken,
            state.qs_breaks_hearts,
        );
        if legal.len() == 1 {
            return legal.first();
        }
        Self::eval_play_net_with_legal(net, &state.view_for(seat), legal)
    }

    /// Fast neural play choice for `seat` in a determinized state, if a play
    /// net is attached and its policy argmax is legal.
    /// Short-circuits forced plays directly on `&HandState` before copying `PlayerView`.
    pub fn neural_play_from_state(&self, state: &HandState, seat: usize) -> Option<Card> {
        let net = self.play_net.as_ref()?;
        Self::eval_play_net_from_state(net, state, seat)
    }

    /// Fast neural play choice directly from a view (pure neural bot path).
    pub fn neural_play(&self, view: &PlayerView) -> Option<Card> {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first();
        }
        let net = self.play_net.as_ref()?;
        Self::eval_play_net_with_legal(net, view, legal)
    }

    /// Fast human-opponent neural play choice for opponent seat `seat` (`seat != my`)
    /// in a determinized state. Never call for focal seat `my`.
    #[inline]
    pub(crate) fn opp_human_play_from_state(
        &self,
        state: &HandState,
        seat: usize,
    ) -> Option<Card> {
        let net = self.opp_human_play.as_ref()?;
        Self::eval_play_net_from_state(net, state, seat)
    }

    /// Fast human-opponent neural play choice from an already-constructed opponent `PlayerView`.
    #[inline]
    pub(crate) fn opp_human_play_for_view(&self, view: &PlayerView) -> Option<Card> {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first();
        }
        let net = self.opp_human_play.as_ref()?;
        Self::eval_play_net_with_legal(net, view, legal)
    }

    /// True when an OPPONENT (`sole != my`) is the sole point-scorer with >= 6 points
    /// (active opponent moon threat where realistic human co-defender behavior matters most).
    #[inline(always)]
    pub(crate) fn opp_moon_threat(st: &HandState, my: usize) -> bool {
        let mut scorers = 0u32;
        let mut sole = 0usize;
        for s in 0..4 {
            if st.hand_points[s] > 0 {
                scorers += 1;
                sole = s;
            }
        }
        scorers == 1 && sole != my && st.hand_points[sole] >= 6
    }

    /// Deterministically decide whether opponent seat `p` (`p != my`) should be simulated using
    /// `self.opp_human_play` on this rollout decision. Focal seat `my` NEVER uses `opp_human_play`.
    #[inline]
    pub(crate) fn should_use_opp_human(
        &self,
        st: &HandState,
        p: usize,
        my: usize,
        world_idx: usize,
        co_def_realistic: bool,
    ) -> bool {
        if p == my || self.opp_human_play.is_none() || self.cfg.opp_human_blend <= 0.0 {
            return false;
        }
        if self.cfg.opp_human_moon_only && !co_def_realistic && !Self::opp_moon_threat(st, my) {
            return false;
        }
        let blend = self.cfg.opp_human_blend.clamp(0.0, 1.0);
        if blend >= 1.0 {
            return true;
        }
        let key = (world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((st.trick_idx as u64) << 8)
            ^ (p as u64);
        let h = splitmix64(key);
        let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u < blend
    }

    /// Direct neural pass choice (fast path for `pass_top_k <= 1`).
    pub fn neural_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> Option<[Card; 3]> {
        let net = self.pass_net.as_ref()?;
        if pass_dir == PassDirection::Hold {
            return None;
        }
        let obs = CanonicalObs::from_pass_hand(
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            net.rules,
        );
        let s = net.score_all(&obs);
        Some([
            Card(s.best_cards[0]),
            Card(s.best_cards[1]),
            Card(s.best_cards[2]),
        ])
    }

    /// Deterministic per-decision RNG seeded purely from public game state + hand
    /// (invariant to thread scheduling and worker count for reproducible benchmarks).
    #[inline]
    fn decision_rng_for_view(&self, view: &PlayerView) -> SmallRng {
        let _ = self.seed_counter.load(Ordering::Relaxed);
        let mut h = splitmix64(view.hand.bits() ^ 0x517C_C1B7_2722_0A95);
        h = splitmix64(h ^ view.played.bits());
        h = splitmix64(
            h ^ ((view.seat as u64) << 60)
                ^ ((view.trick_idx as u64) << 52)
                ^ ((view.trick_len as u64) << 48)
                ^ ((view.trick_leader as u64) << 44)
                ^ (view.passed_out.bits().rotate_left(17))
                ^ (view.received.bits().rotate_left(33)),
        );
        let scores_pack = ((view.match_scores[0] as u16) as u64)
            | (((view.match_scores[1] as u16) as u64) << 16)
            | (((view.match_scores[2] as u16) as u64) << 32)
            | (((view.match_scores[3] as u16) as u64) << 48);
        h = splitmix64(h ^ scores_pack ^ ((view.target_score as u64) << 11));
        SmallRng::seed_from_u64(h)
    }

    #[inline]
    pub(crate) fn decision_rng_for_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> SmallRng {
        let mut h = splitmix64(hand.bits() ^ 0xA5A5_5A5A_1234_5678);
        let scores_pack = ((match_scores[0] as u16) as u64)
            | (((match_scores[1] as u16) as u64) << 16)
            | (((match_scores[2] as u16) as u64) << 32)
            | (((match_scores[3] as u16) as u64) << 48);
        h = splitmix64(
            h ^ ((seat as u64) << 60)
                ^ ((pass_dir as u64) << 56)
                ^ scores_pack
                ^ ((target_score as u64) << 7),
        );
        SmallRng::seed_from_u64(h)
    }

    /// Deterministic CRN-safe policy selection: `my` uses primary weights; opponents rotate
    /// across the 4-style ensemble keyed by `(world_idx + seat) & 3`.
    #[inline(always)]
    pub(crate) fn bot_for_seat(&self, seat: usize, my: usize, world_idx: usize) -> &HeuristicBot {
        if seat == my {
            &self.rollout_bot
        } else {
            &self.opp_bots[(world_idx + seat) & 3]
        }
    }

    /// True ONLY when opponent `p` faces a real active moon threat (sole scorer has >= 8 pts,
    /// OR `p` received a blatant 3-low-card moon pass all <= 9 while moon is still unbroken).
    /// Surgical so normal non-moon tricks keep full neural opponent rollouts.
    #[inline(always)]
    fn opp_moon_alert(st: &HandState, p: usize) -> bool {
        let mut scorers = 0u32;
        let mut sole = 0usize;
        for s in 0..4 {
            if st.hand_points[s] > 0 {
                scorers += 1;
                sole = s;
            }
        }
        if scorers >= 2 {
            return false;
        }
        if scorers == 1 {
            // Only non-scorers are on moon alert against `sole`.
            return sole != p && st.hand_points[sole] >= 8;
        }
        let recv = st.received[p];
        recv.len() == 3 && recv.iter().all(|c| c.rank_u8() <= 7)
    }

    /// Returns `(force_sharp_def, realistic_co_defender)`:
    /// - When `moon_safe_def == false` (v11 default): matches `opp_moon_alert(st, p)` exactly.
    /// - When `moon_safe_def == true`: keeps sharp `opp_bots[1]` defense when opponents defend
    ///   against OUR (`my`) moon shoot, but avoids Co-Defender Perfection Delusion when an
    ///   OPPONENT is the moon threat (keeping realistic mixed neural/ensemble co-defenders).
    #[inline(always)]
    pub(crate) fn opp_moon_alert_for(st: &HandState, p: usize, my: usize, moon_safe_def: bool) -> (bool, bool) {
        if !Self::opp_moon_alert(st, p) {
            return (false, false);
        }
        if !moon_safe_def {
            return (true, false);
        }
        // Check whether focal player `my` is the sole scorer (our own moon attempt).
        let my_shooting = st.hand_points[my] >= 8
            && (0..4).all(|s| s == my || st.hand_points[s] == 0);
        if my_shooting {
            (true, false)
        } else {
            // Opponent is threatening a moon: do NOT assume hyper-vigilant co-defender perfection.
            (false, true)
        }
    }

    /// True when a moon is still unbroken with >= 6 points collected or 0 points scored so far
    /// (protects trick-8+ rollouts from imperfect-info value-leaf distortion on active moon runs).
    #[inline(always)]
    fn has_active_moon_run(st: &HandState) -> bool {
        let mut scorers = 0u32;
        let mut max_pts = 0u8;
        for s in 0..4 {
            let p = st.hand_points[s];
            if p > 0 {
                scorers += 1;
                if p > max_pts {
                    max_pts = p;
                }
            }
        }
        scorers == 0 || (scorers == 1 && max_pts >= 6)
    }

    #[inline(always)]
    pub(crate) fn has_active_moon_run_cfg(&self, st: &HandState) -> bool {
        Self::has_active_moon_run(st)
    }

    /// Build a determinized `HandState` from an imperfect-information `PlayerView` and sampled `hands`.
    pub(crate) fn build_determinized_state(view: &PlayerView, hands: [CardSet; 4]) -> HandState {
        let mut initial_hands = [CardSet::EMPTY; 4];
        for p in 0..4 {
            // Note: opponent passes are unobserved, so opponent `initial_hands` reflect post-pass cards;
            // for `view.seat` we preserve the exact pre-pass `view.initial_hand`.
            initial_hands[p] = hands[p].union(view.played_by[p]);
        }
        initial_hands[view.seat] = view.initial_hand;
        let mut passed = [CardSet::EMPTY; 4];
        let mut received = [CardSet::EMPTY; 4];
        passed[view.seat] = view.passed_out;
        received[view.seat] = view.received;
        if let Some(to) = view.passed_to {
            received[to] = view.passed_out;
        }
        if let Some(from) = view.received_from {
            passed[from] = view.received;
        }

        HandState {
            initial_hands,
            hands,
            pass_dir: view.pass_dir,
            passed,
            received,
            played: view.played,
            played_by: view.played_by,
            void_mask: view.void_mask,
            only_penalty_trick0: view.only_penalty_trick0,
            trick_idx: view.trick_idx,
            trick_leader: view.trick_leader,
            trick_cards: view.trick_cards,
            trick_len: view.trick_len,
            hearts_broken: view.hearts_broken,
            hand_points: view.hand_points,
            match_scores: view.match_scores,
            target_score: view.target_score,
            objective: view.objective,
            allow_moon_minus_26: view.allow_moon_minus_26,
            qs_breaks_hearts: view.qs_breaks_hearts,
            history: view.history,
            history_len: view.history_len,
        }
    }

    /// Minimal exact blocker set for root card-equivalence pruning:
    /// all live cards in hands (`unseen | my_hand`), plus ONLY the current winning card
    /// when following suit (dead cards & off-suit sloughs in the current trick never block equivalence).
    #[inline]
    fn root_equivalence_blockers(view: &PlayerView) -> CardSet {
        let mut blockers = view.unseen_cards().union(view.hand);
        if let Some(lead_suit) = view.lead_suit() {
            if view.hand.has_suit(lead_suit) {
                if let Some((_, best_rank, _)) = view.current_trick_status() {
                    blockers.insert(Card::new(lead_suit, Rank::from_u8(best_rank)));
                }
            }
        }
        blockers
    }

    /// Roll out one candidate move from `base_state` to end of hand using direct `&HandState`
    /// policies, zero-point early exit, and a 2-trick exact DD leaf cutoff at trick 11.
    #[inline]
    pub(crate) fn rollout_move(&self, base_state: &HandState, my: usize, card: Card, world_idx: usize) -> f64 {
        self.rollout_until(base_state, my, card, world_idx, || false)
            .expect("unlimited rollout")
    }

    #[inline]
    pub(crate) fn rollout_until(
        &self,
        base_state: &HandState,
        my: usize,
        card: Card,
        world_idx: usize,
        expired: impl Fn() -> bool,
    ) -> Option<f64> {
        let mut st = *base_state;
        st.play_card(card);
        let mut leaf_val: Option<f64> = None;
        let leaf_blend = self.cfg.neural_value_leaf_blend.clamp(0.0, 1.0);
        while !st.is_finished() {
            if expired() {
                return None;
            }
            if st.trick_len == 0 {
                // Zero-point rollout exit: all 26 penalty points are already scored in `hand_points`!
                if (st.played.0 & POINTS_BITS) == POINTS_BITS {
                    break;
                }
                // Moon-inclusive O(1) forced-sweep settlement (trick_idx >= 5): exact settlement
                // even during active moon runs and across tricks 5..12.
                if self.cfg.v10_moon_and_pass_fixes
                    && self.cfg.neural_value_exact_sweep
                    && st.trick_idx >= 5
                {
                    if let Some(u) = exact_sweep_settlement_state(&st) {
                        self.count_leaf_first_query();
                        self.count_leaf_proof_match();
                        return Some(u[my] as f64);
                    }
                }
                // Optional neural factored-value leaf cutoff / blend (trick_idx in [t, 11)).
                // Finish active moon runs with the determinized stoppers.
                if leaf_val.is_none() && leaf_blend > 0.0 && !self.has_active_moon_run_cfg(&st) {
                    if let (Some(t), Some(net)) = (self.cfg.neural_value_leaf_trick, self.play_net.as_ref()) {
                        if st.trick_idx >= t && st.trick_idx < 11 {
                            let pv = st.view_for(st.current_player());
                            // Opt-in exact public sweep: replace the neural leaf with the
                            // exact point settlement when every remaining trick is proved.
                            let proved = self.leaf_exact_sweep(&pv);
                            if self.cfg.neural_value_exact_sweep {
                                if let Some(u) = proved {
                                    return Some(u[my] as f64);
                                }
                            }
                            let v = eval_neural_value_utility(net, &pv, my);
                            if leaf_blend >= 1.0 { return Some(v); }
                            leaf_val = Some(v);
                        }
                    }
                }
                // v10 Opt-in 3-Trick Exact DD Leaf Cutoff (12 cards left, tight 2k node cap):
                // falls through cleanly to trick 11 on overflow.
                if self.cfg.rollout_dd3_leaf && st.trick_idx == 10 {
                    let eg = EndgameState::from_hand_state(&st);
                    if let Some(vals) = with_thread_local_solver(2_000, |solver| {
                        solver.solve_value_fast(&eg, 2_000)
                    }) {
                        let rollout_u = vals[my] as f64;
                        return Some(match leaf_val {
                            Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
                            None => rollout_u,
                        });
                    }
                }
                // 2-Trick Exact DD Leaf Cutoff (8 cards left): eliminates endgame rollout noise!
                if st.trick_idx == 11 {
                    let eg = EndgameState::from_hand_state(&st);
                    if let Some(vals) = with_thread_local_solver(3_000, |solver| {
                        solver.solve_value_fast(&eg, 3_000)
                    }) {
                        let rollout_u = vals[my] as f64;
                        return Some(match leaf_val {
                            Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
                            None => rollout_u,
                        });
                    }
                }
            }
            let p = st.current_player();
            let (sharp_moon_alert, co_def_realistic) = if p != my {
                Self::opp_moon_alert_for(&st, p, my, self.cfg.moon_safe_def)
            } else {
                (false, false)
            };
            // Optional human-opponent rollout model: applies ONLY to opponent seats (p != my)
            // and never weakens sharp defense against our own moon shoot.
            let use_opp_human = p != my
                && !sharp_moon_alert
                && self.should_use_opp_human(&st, p, my, world_idx, co_def_realistic);
            // Fast neural rollout: my decisions use the play net policy when
            // attached and `neural_rollout_policy` is enabled; when
            // `neural_opp_rollout` is enabled, opponent rollout seats use the
            // neural policy (except under `sharp_moon_alert`, or mixed 50/50
            // with heterogeneous heuristic co-defenders under `moon_safe_def`).
            let use_neural = (p == my && self.cfg.neural_rollout_policy)
                || (p != my
                    && !sharp_moon_alert
                    && self.cfg.neural_opp_rollout
                    && ((self.cfg.full_neural_opp_rollout && !co_def_realistic)
                        || ((world_idx + p) & 1 == 0)));
            let mv = if use_opp_human {
                self.opp_human_play_from_state(&st, p).unwrap_or_else(|| {
                    if use_neural {
                        self.neural_play_from_state(&st, p).unwrap_or_else(|| {
                            self.bot_for_seat(p, my, world_idx)
                                .choose_play_from_state(&st, p)
                        })
                    } else {
                        self.bot_for_seat(p, my, world_idx)
                            .choose_play_from_state(&st, p)
                    }
                })
            } else if use_neural {
                self.neural_play_from_state(&st, p).unwrap_or_else(|| {
                    self.bot_for_seat(p, my, world_idx)
                        .choose_play_from_state(&st, p)
                })
            } else if sharp_moon_alert {
                self.opp_bots[1].choose_play_from_state(&st, p)
            } else {
                self.bot_for_seat(p, my, world_idx)
                    .choose_play_from_state(&st, p)
            };
            st.play_card(mv);
        }
        let rollout_u = crate::core::utility::hand_outcome_utility_with_rules(
            st.match_scores,
            st.hand_points,
            st.target_score,
            st.objective,
            st.allow_moon_minus_26,
        )[my] as f64;
        Some(match leaf_val {
            Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
            None => rollout_u,
        })
    }

    /// Evaluate a subset of candidate moves across shared CRN worlds, returning per-move
    /// per-world score vectors aligned with `worlds`.
    fn rollout_moves_on_worlds(
        &self,
        view: &PlayerView,
        worlds: &[SampledWorld],
        active: &[usize],
        moves: &[Card],
        base_world_idx: usize,
    ) -> Vec<Vec<f64>> {
        let my = view.seat;
        let k = active.len();
        let nw = worlds.len();
        if k == 0 || nw == 0 {
            return vec![Vec::new(); k];
        }

        #[cfg(feature = "native")]
        if self.cfg.parallel_worlds && nw >= 12 {
            debug_assert!(k <= 13);
            let per_world: Vec<[f64; 13]> = worlds
                .par_iter()
                .enumerate()
                .map(|(local_idx, w)| {
                    let base_state = Self::build_determinized_state(view, w.hands);
                    let w_idx = base_world_idx + local_idx;
                    let mut row = [0.0f64; 13];
                    for (slot, &m_idx) in active.iter().enumerate() {
                        row[slot] = self.rollout_move(&base_state, my, moves[m_idx], w_idx);
                    }
                    row
                })
                .collect();
            let mut by_move = vec![Vec::with_capacity(nw); k];
            for row in &per_world {
                for slot in 0..k {
                    by_move[slot].push(row[slot]);
                }
            }
            return by_move;
        }

        let mut by_move = vec![Vec::with_capacity(nw); k];
        for (local_idx, w) in worlds.iter().enumerate() {
            let base_state = Self::build_determinized_state(view, w.hands);
            let w_idx = base_world_idx + local_idx;
            for (slot, &m_idx) in active.iter().enumerate() {
                by_move[slot].push(self.rollout_move(&base_state, my, moves[m_idx], w_idx));
            }
        }
        by_move
    }

    /// Adaptive world budget multiplier based on tactical leverage.
    #[inline]
    fn adaptive_world_count(&self, view: &PlayerView, mode: PlayMode, base: usize) -> usize {
        if base <= 8 {
            return base;
        }
        let max_s = *view.match_scores.iter().max().unwrap();
        let high_stakes = mode != PlayMode::Normal
            || i32::from(max_s) >= i32::from(view.target_score.saturating_sub(24))
            || (view.qs_still_out()
                && (view.lead_suit() == Some(Suit::Spades)
                    || view.hand.has_qs()
                    || view.hand.contains(Card::ACE_SPADES)
                    || view.hand.contains(Card::KING_SPADES)));

        if high_stakes {
            ((base * 3) / 2).min(base + 32)
        } else if view.trick_idx == 0
            || (view.trick_len == 3
                && view
                    .current_trick_status()
                    .map(|(_, _, pts)| pts == 0)
                    .unwrap_or(false)
                && i32::from(max_s) < i32::from(view.target_score.saturating_sub(32)))
        {
            ((base * 2) / 3).max(8)
        } else {
            base
        }
    }

    /// Evaluate every legal play via Exact Endgame DD-PIMC (with world dedup, pre-screening,
    /// strategy-fusion rollout blending & rollout fallback) or 3-Stage CRN Paired Racing PIMC.
    fn evaluate_plays(&self, view: &PlayerView) -> Vec<MoveEval> {
        let deadline = self
            .dd_budget_ms
            .map(|ms| std::time::Instant::now() + std::time::Duration::from_millis(ms));
        self.evaluate_plays_with_deadline(view, deadline.is_some(), || {
            deadline.is_some_and(|t| std::time::Instant::now() >= t)
        })
    }

    fn evaluate_plays_with_deadline(
        &self,
        view: &PlayerView,
        has_deadline: bool,
        dd_expired: impl Fn() -> bool + Sync,
    ) -> Vec<MoveEval> {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            let c = legal.first().unwrap();
            return vec![MoveEval {
                card: c,
                score: 0.0,
                reason: "forced legal move".to_string(),
            }];
        }

        // Zero-point root exit: all 26 penalty points are already scored!
        if view.remaining_points_in_deck() == 0 {
            let mut evals = self.rollout_bot.explain_play(view);
            for mv in &mut evals {
                mv.reason = format!("ZeroPoints-Forced | {}", mv.reason);
            }
            return evals;
        }

        let my = view.seat;

        // Exact minimal equivalence blockers at root
        let blockers = Self::root_equivalence_blockers(view);
        let pruned = prune_equivalent_moves(legal, blockers);
        if pruned.len() <= 1 {
            let mut evals = self.rollout_bot.explain_play(view);
            for mv in &mut evals {
                mv.reason = format!("Equivalent-Forced | {}", mv.reason);
            }
            return evals;
        }

        let moves: Vec<Card> = pruned.iter().collect();
        let num_moves = moves.len();

        // v12 Root Transformer: evaluated ONCE per non-trivial play root (skips ~35-42% trivial moves).
        // Supplies unified [52x3] Sinkhorn+DP belief logits, calibrated legal_policy_probs root prior,
        // and zero-cost early opponent moon-threat escalation.
        let root_v4: Option<crate::ml::V4TransformerOutput> =
            self.root_transformer.as_ref().map(|tf| {
                let obs = rollout_observation(view, tf.rules);
                TL_UTILITY_CACHE.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    if slot.as_ref().is_none_or(|c| !c.matches_view(view)) {
                        *slot = Some(UtilityExpectationCache::for_view(view));
                    }
                    tf.eval_root_tl(&obs, slot.as_ref(), my)
                })
            });
        // Equivalence-class summed root policy prior (eliminates -ln(k) penalty on k-card runs).
        let root_v4_eq_prior: Option<([f32; 52], [f64; 52])> = root_v4.as_ref().map(|o| {
            let probs = o.legal_policy_probs(legal.bits());
            eq_class_log_prior(&probs, legal, blockers)
        });
        // Mask 5-way moon class logits with exact OutcomeContext::moon_eligible() so dead/busted
        // moons never spuriously trigger WatchMoon.
        let neural_opp_moon_seat: Option<usize> = root_v4.as_ref().and_then(|o| {
            let ctx = crate::bots::nnue::outcome_context_from_view_precise(view);
            let probs = masked_moon_class_probs(&o.value_logits[..5], &ctx);
            let mut opp_max = 0.0f64;
            let mut best_rel = 1usize;
            for rel in 1..4usize {
                let p = probs[1 + rel];
                if p > opp_max {
                    opp_max = p;
                    best_rel = rel;
                }
            }
            (opp_max >= 0.08).then_some((my + best_rel) & 3)
        });

        // Precompute heuristic scores for calibrated prior shrinkage & equivalent-card tiebreaks
        let (mode, priors) = self.rollout_bot.root_priors(view);
        let effective_mode = match (mode, neural_opp_moon_seat) {
            (PlayMode::Normal, Some(seat)) => PlayMode::WatchMoon(seat),
            _ => mode,
        };
        let h_scores = priors.map(|(score, _)| score);
        let h_max = h_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        // Unified 4-tier PreparedSampler (reused across both Exact-DD endgame and PIMC-Race):
        //   Tier 1: V4TransformerNet raw Sinkhorn+DP belief_logits (never belief_card_probs!)
        //   Tier 2: PlayNetV4Student 4.76us unified belief head (when opt-in or belief_net absent)
        //   Tier 3: Legacy belief_net (.ihbn)
        //   Tier 4: None (Wave-1 MH fallback)
        let prepared_belief: Option<PreparedSampler> = root_v4
            .as_ref()
            .and_then(|o| o.belief_logits.as_ref())
            .and_then(|b| {
                self.prepare_sampler_from_logits(view, b, self.cfg.root_transformer_belief_temp)
            })
            .or_else(|| {
                if !self.cfg.use_play_v4_belief && self.belief_net.is_some() {
                    return None;
                }
                let net = self.play_net.as_ref()?;
                if !net.has_belief_head() {
                    return None;
                }
                let obs = rollout_observation(view, net.rules);
                let mut b = [0.0f32; 156];
                net.belief_logits_into(&obs, &mut b)
                    .then(|| self.prepare_sampler_from_logits(view, &b, 1.0))
                    .flatten()
            })
            .or_else(|| self.prepare_sampler_for_view(view));

        let cards_left = view.hand_sizes.iter().sum::<u8>();
        let bonus_cards = if view.qs_played() && view.remaining_points_in_deck() <= 5 {
            4u8
        } else {
            0u8
        };
        let exact_threshold = self.cfg.endgame_exact_cards.saturating_add(bonus_cards);
        // T6-T7 Moon-Threat DD Trigger: when a sole opponent scorer has >= 5 pts and <= 28 cards
        // remain (Tricks 6-7+), escalate to bounded DD with moon-safe strategy-fusion blending.
        let opp_sole_moon_pts: u8 = {
            let mut scorers = 0u8;
            let mut sole = 0usize;
            for s in 0..4 {
                if view.hand_points[s] > 0 {
                    scorers += 1;
                    sole = s;
                }
            }
            if scorers == 1 && sole != my {
                view.hand_points[sole]
            } else {
                0
            }
        };
        let moon_threat_dd = self.cfg.endgame_exact_cards > 0
            && opp_sole_moon_pts >= 5
            && cards_left <= 28;
        let use_exact = cards_left <= exact_threshold || moon_threat_dd;

        let mut rng = self.decision_rng_for_view(view);

        let mut rep_ev = [0.0f64; 52];
        let eff_worlds_used: f64;
        let mut method_tag: String;
        let mut is_pure_exact_dd = false;
        let mut eval_world_scores: Vec<Vec<f64>> = vec![Vec::new(); num_moves];
        let mut eval_world_weights: Vec<f64> = Vec::new();

        if use_exact {
            let raw_worlds = self.sample_worlds_with_prepared(
                prepared_belief.as_ref(),
                view,
                self.cfg.endgame_worlds,
                &mut rng,
            );
            let raw_count = raw_worlds.len();
            if raw_count == 0 {
                let mut fb = self.rollout_bot.explain_play(view);
                for mv in &mut fb {
                    mv.reason = format!("HeuristicFallback (0w) | {}", mv.reason);
                }
                return fb;
            }

            // Pre-screen large move sets in deep endgames (6+ tricks, > 4 moves) on UNBIASED
            // pre-deduplication random draws (never on a lexicographic bitboard prefix!).
            let mut active_indices: Vec<usize> = (0..num_moves).collect();
            let mut screen_ev: Option<Vec<f64>> = None;
            let mut screen_scores_saved: Option<(Vec<Vec<f64>>, Vec<f64>)> = None;
            let mut screen_worlds_used = 0usize;
            let mut screen_leader_idx = 0usize;

            if cards_left >= 21 && num_moves > 4 && (!has_deadline || !dd_expired()) {
                let screen_n = raw_worlds.len().min(12);
                let mut screen_scores = vec![Vec::with_capacity(screen_n); num_moves];
                let mut screen_weights = Vec::with_capacity(screen_n);
                let screen_chunk = if !has_deadline && self.cfg.parallel_worlds {
                    screen_n.max(1)
                } else {
                    1
                };
                for chunk in raw_worlds[..screen_n].chunks(screen_chunk) {
                    if has_deadline && dd_expired() {
                        break;
                    }
                    let chunk_scores = self.rollout_moves_on_worlds(
                        view,
                        chunk,
                        &active_indices,
                        &moves,
                        screen_weights.len(),
                    );
                    for (m_idx, vals) in chunk_scores.into_iter().enumerate() {
                        screen_scores[m_idx].extend(vals);
                    }
                    screen_weights.extend(chunk.iter().map(|w| w.weight));
                }
                if !screen_weights.is_empty() {
                    let means: Vec<f64> = screen_scores
                        .iter()
                        .map(|v| weighted_mean(v, &screen_weights))
                        .collect();
                    let mut order: Vec<usize> = (0..num_moves).collect();
                    order.sort_by(|&a, &b| means[b].total_cmp(&means[a]));
                    let leader = order[0];
                    screen_leader_idx = leader;

                    let mut survivors = Vec::with_capacity(num_moves);
                    for (rank, &m_idx) in order.iter().enumerate() {
                        if rank < 4 {
                            survivors.push(m_idx);
                        } else {
                            let gap = means[leader] - means[m_idx];
                            let se = paired_se(
                                &screen_scores[leader],
                                &screen_scores[m_idx],
                                &screen_weights,
                            );
                            if gap <= 3.0 * se.max(0.05) {
                                survivors.push(m_idx);
                            }
                        }
                    }
                    active_indices = survivors;
                    screen_worlds_used = screen_weights.len();
                    screen_ev = Some(means);
                    screen_scores_saved = Some((screen_scores, screen_weights));
                }
            }

            let worlds = deduplicate_worlds(raw_worlds);
            let uniq_count = worlds.len();
            let all_worlds_w: f64 = worlds.iter().map(|w| w.weight).sum();

            let mut active_moves = CardSet::EMPTY;
            for &m_idx in &active_indices {
                active_moves.insert(moves[m_idx]);
            }

            // Mitigate omniscient-DD strategy fusion on uncertain 6+ trick Q♠ / ShootMoon / StopMoon states.
            // Under `moon_safe_def`, also blend DD (<= 0.65) with realistic imperfect-co-defender rollouts
            // whenever defending against an opponent moon threat (`StopMoon` / `WatchMoon` / `opp_sole_moon_pts >= 5`, >= 4 tricks left).
            let moon_safe_blend = self.cfg.moon_safe_def
                && cards_left >= 16
                && (opp_sole_moon_pts >= 5
                    || matches!(
                        effective_mode,
                        PlayMode::StopMoon(_) | PlayMode::WatchMoon(_)
                    ));
            let blend_rollout = moon_safe_blend
                || (cards_left >= 21
                    && (view.qs_still_out()
                        || matches!(effective_mode, PlayMode::ShootMoon | PlayMode::StopMoon(_))));
            let base_dd_alpha = self.search_weights.dd_uncertain_blend.clamp(0.0, 1.0);
            let dd_alpha = if moon_safe_blend {
                base_dd_alpha.min(0.65)
            } else {
                base_dd_alpha
            };

            let lut = (self.dd_lut && cards_left >= 17 && (!has_deadline || !dd_expired())).then(|| {
                super::endgame::TerminalLut::new(
                    view.match_scores,
                    view.target_score,
                    view.objective,
                    view.allow_moon_minus_26,
                )
            });
            let solve_one_world =
                |w_idx: usize, w: &SampledWorld| -> Option<([f64; 52], f64, usize)> {
                    if has_deadline && dd_expired() {
                        return None;
                    }
                    let eg = EndgameState::from_determinized(view, w.hands);
                    // Important: drop thread-local solver borrow BEFORE any fallback/blend rollout!
                    let dd_res = with_thread_local_solver(self.cfg.endgame_node_limit, |solver| {
                        solver.reset_nodes();
                        if has_deadline {
                            solver.solve_root_with_lut(&eg, active_moves, lut.as_ref(), &dd_expired)
                        } else {
                            solver.solve_root_with_lut(&eg, active_moves, lut.as_ref(), &|| false)
                        }
                    });

                    let mut local = [0.0f64; 52];
                    Some(match dd_res {
                        Some(dd_vals) => {
                            if blend_rollout && dd_alpha < 0.999 {
                                if has_deadline && dd_expired() {
                                    return None;
                                }
                                let base_state = Self::build_determinized_state(view, w.hands);
                                for &m_idx in &active_indices {
                                    let c = moves[m_idx];
                                    let r_val = if has_deadline {
                                        self.rollout_until(&base_state, my, c, w_idx, &dd_expired)?
                                    } else {
                                        self.rollout_move(&base_state, my, c, w_idx)
                                    };
                                    let blended = dd_alpha * (dd_vals[c.index()] as f64)
                                        + (1.0 - dd_alpha) * r_val;
                                    local[c.index()] = blended * w.weight;
                                }
                            } else {
                                for &m_idx in &active_indices {
                                    let c = moves[m_idx];
                                    local[c.index()] = (dd_vals[c.index()] as f64) * w.weight;
                                }
                            }
                            (local, w.weight, 1usize)
                        }
                        None => {
                            if has_deadline && dd_expired() {
                                return None;
                            }
                            let base_state = Self::build_determinized_state(view, w.hands);
                            for &m_idx in &active_indices {
                                let c = moves[m_idx];
                                let r_val = if has_deadline {
                                    self.rollout_until(&base_state, my, c, w_idx, &dd_expired)?
                                } else {
                                    self.rollout_move(&base_state, my, c, w_idx)
                                };
                                local[c.index()] = r_val * w.weight;
                            }
                            (local, w.weight, 0usize)
                        }
                    })
                };

            let mut rep_sum = [0.0f64; 52];
            let mut total_w = 0.0f64;
            let mut exact_worlds_count = 0usize;
            let mut dd_world_scores: Vec<Vec<f64>> = vec![Vec::new(); num_moves];
            let mut dd_world_weights: Vec<f64> = Vec::new();

            let mut order: Vec<_> = (0..worlds.len()).collect();
            if has_deadline {
                // Dedup sorts worlds by bitboard. A timed prefix of that order is biased.
                use rand::seq::SliceRandom;
                order.shuffle(&mut rng);
            }
            let block_size = if !has_deadline {
                order.len()
            } else if self.cfg.parallel_worlds && worlds.len() >= 8 {
                4
            } else {
                1
            };
            let mut completed = 0;
            if !has_deadline || !dd_expired() {
                for block in order.chunks(block_size.max(1)) {
                    #[cfg(feature = "native")]
                    let results: Vec<Option<_>> = if self.cfg.parallel_worlds && worlds.len() >= 8 {
                        block
                            .par_iter()
                            .map(|&i| solve_one_world(i, &worlds[i]))
                            .collect()
                    } else {
                        block
                            .iter()
                            .map(|&i| solve_one_world(i, &worlds[i]))
                            .collect()
                    };
                    #[cfg(not(feature = "native"))]
                    let results: Vec<Option<_>> = block
                        .iter()
                        .map(|&i| solve_one_world(i, &worlds[i]))
                        .collect();
                    if self.cfg.dd_partial_and_shrink {
                        let mut hit_deadline = false;
                        for item in results {
                            if let Some((loc, ww, ex)) = item {
                                completed += 1;
                                let inv_ww = if ww > 0.0 { 1.0 / ww } else { 1.0 };
                                for &m_idx in &active_indices {
                                    let idx = moves[m_idx].index();
                                    rep_sum[idx] += loc[idx];
                                    dd_world_scores[m_idx].push(loc[idx] * inv_ww);
                                }
                                dd_world_weights.push(ww);
                                total_w += ww;
                                exact_worlds_count += ex;
                            } else {
                                hit_deadline = true;
                            }
                        }
                        if hit_deadline {
                            break;
                        }
                    } else {
                        let Some(done_block): Option<Vec<_>> = results.into_iter().collect() else {
                            break;
                        };
                        completed += done_block.len();
                        for (loc, ww, ex) in done_block {
                            let inv_ww = if ww > 0.0 { 1.0 / ww } else { 1.0 };
                            for &m_idx in &active_indices {
                                let idx = moves[m_idx].index();
                                rep_sum[idx] += loc[idx];
                                dd_world_scores[m_idx].push(loc[idx] * inv_ww);
                            }
                            dd_world_weights.push(ww);
                            total_w += ww;
                            exact_worlds_count += ex;
                        }
                    }
                }
            }
            if completed == 0 {
                if self.cfg.dd_partial_and_shrink {
                    if let Some(ref s_ev) = screen_ev {
                        for (m_idx, &c) in moves.iter().enumerate() {
                            rep_ev[c.index()] = s_ev[m_idx];
                        }
                        if let Some((ss, sw)) = screen_scores_saved {
                            eval_world_scores = ss;
                            eval_world_weights = sw;
                        }
                        eff_worlds_used = (screen_worlds_used as f64).max(1.0);
                        method_tag =
                            format!("DD deadline (pre-screen rollout, {}w)", screen_worlds_used);
                    } else if !self.play_budget_ms.is_some_and(|ms| ms <= 15) {
                        // Bounded CRN PIMC fallback instead of pure 1-ply heuristic collapse on 0-world DD timeout.
                        let fb_worlds: Vec<SampledWorld> =
                            order.iter().take(16).map(|&i| worlds[i]).collect();
                        let fb_scores = self.rollout_moves_on_worlds(
                            view,
                            &fb_worlds,
                            &active_indices,
                            &moves,
                            0,
                        );
                        let fb_weights: Vec<f64> = fb_worlds.iter().map(|w| w.weight).collect();
                        let fb_total_w: f64 = fb_weights.iter().sum();
                        for (slot, &m_idx) in active_indices.iter().enumerate() {
                            rep_ev[moves[m_idx].index()] =
                                weighted_mean(&fb_scores[slot], &fb_weights);
                            eval_world_scores[m_idx] = fb_scores[slot].clone();
                        }
                        eval_world_weights = fb_weights;
                        eff_worlds_used = if all_worlds_w > 0.0 {
                            ((raw_count as f64) * (fb_total_w / all_worlds_w)).max(1.0)
                        } else {
                            (fb_worlds.len() as f64).max(1.0)
                        };
                        method_tag = format!("DD-Timeout->PIMC ({:.0}w)", eff_worlds_used);
                    } else {
                        let mut fallback = self.rollout_bot.explain_play(view);
                        for m in &mut fallback {
                            m.reason.push_str(" | DD deadline (0 complete blocks)");
                        }
                        return fallback;
                    }
                } else {
                    let mut fallback = self.rollout_bot.explain_play(view);
                    for m in &mut fallback {
                        m.reason.push_str(" | DD deadline (0 complete blocks)");
                    }
                    return fallback;
                }
            } else {
                let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
                let mut active_best_ev = f64::NEG_INFINITY;
                // Thin-root Bayesian shrinkage: when a deadline stops deep DD at <12 worlds,
                // blend with the unbiased 12-world pre-screen EV to prevent 4-world variance blowups.
                let thin_dd_w = if self.cfg.dd_partial_and_shrink && completed < 12 && screen_ev.is_some() {
                    (completed as f64) / ((completed as f64) + 6.0)
                } else {
                    1.0
                };
                for &m_idx in &active_indices {
                    let idx = moves[m_idx].index();
                    let dd_ev = rep_sum[idx] * inv_w;
                    let ev = if let Some(ref s_ev) = screen_ev {
                        thin_dd_w * dd_ev + (1.0 - thin_dd_w) * s_ev[m_idx]
                    } else {
                        dd_ev
                    };
                    rep_ev[idx] = ev;
                    if ev > active_best_ev {
                        active_best_ev = ev;
                    }
                }

                // CRN-calibrate any pre-screened-out moves below the active moves
                if let Some(ref s_ev) = screen_ev {
                    let leader_dd_ev = rep_ev[moves[screen_leader_idx].index()];
                    let leader_s_ev = s_ev[screen_leader_idx];
                    for m_idx in 0..num_moves {
                        if !active_moves.contains(moves[m_idx]) {
                            let diff = (s_ev[m_idx] - leader_s_ev).min(-1e-3);
                            rep_ev[moves[m_idx].index()] =
                                (leader_dd_ev + diff).min(active_best_ev - 1e-3);
                        }
                    }
                }

                eval_world_scores = dd_world_scores;
                eval_world_weights = dd_world_weights;

                let uses_rollout = blend_rollout && dd_alpha < 0.999;
                is_pure_exact_dd = if self.cfg.dd_clean_prior {
                    exact_worlds_count == completed && completed >= 12 && !uses_rollout
                } else {
                    exact_worlds_count == uniq_count
                        && !uses_rollout
                        && active_indices.len() == num_moves
                };
                eff_worlds_used = if all_worlds_w > 0.0 {
                    ((raw_count as f64) * (total_w / all_worlds_w)).max(completed as f64)
                } else {
                    (completed as f64).max(1.0)
                };
                let method = if is_pure_exact_dd {
                    "DD-Exact"
                } else if uses_rollout {
                    "DD-Blend"
                } else {
                    "DD-Mixed"
                };
                method_tag = format!("{method} ({exact_worlds_count}/{completed}u, {eff_worlds_used:.0}w)");
            }
        } else {
            // 3-Stage CRN Paired Racing (Successive Halving) PIMC
            #[cfg(not(target_arch = "wasm32"))]
            let play_deadline: Option<std::time::Instant> = self
                .play_budget_ms
                .map(|ms| std::time::Instant::now() + std::time::Duration::from_millis(ms));
            #[cfg(not(target_arch = "wasm32"))]
            let play_expired =
                || play_deadline.is_some_and(|t| std::time::Instant::now() >= t);
            #[cfg(target_arch = "wasm32")]
            let play_expired = || false;

            let adaptive_worlds =
                self.adaptive_world_count(view, effective_mode, self.cfg.play_worlds);
            let total_rollout_budget = adaptive_worlds * num_moves.min(5);

            // Protect the Root Transformer's top-2 equivalence classes through Round 1 so
            // noisy 8-12 world screening never prematurely eliminates the neural favorite.
            let v4_protected: [Option<usize>; 2] =
                if let Some((_, ref eq_prob)) = root_v4_eq_prior {
                    let mut order_v4: Vec<usize> = (0..num_moves).collect();
                    order_v4.sort_by(|&a, &b| {
                        eq_prob[moves[b].index()].total_cmp(&eq_prob[moves[a].index()])
                    });
                    [order_v4.first().copied(), order_v4.get(1).copied()]
                } else {
                    [None, None]
                };

            let mut active: Vec<usize> = (0..num_moves).collect();
            let mut world_scores: Vec<Vec<f64>> = vec![Vec::new(); num_moves];
            let mut world_weights: Vec<f64> = Vec::new();
            let mut spent_rollouts = 0usize;
            let mut total_worlds_used = 0usize;

            // --- Round 1: Screen all pruned moves inversely to branching factor ---
            // Prevents Lead-Early (10-11 moves) from burning 73% of budget in Round 1 and starving finals.
            let w1_by_branch = (total_rollout_budget * 3) / (10 * num_moves.max(1));
            let w1 = w1_by_branch
                .clamp(8, (adaptive_worlds / 3).max(8))
                .min(adaptive_worlds);
            let worlds1 = self.sample_worlds_with_prepared(prepared_belief.as_ref(), view, w1, &mut rng);
            let n1 = worlds1.len();
            if n1 == 0 {
                let mut fb = self.rollout_bot.explain_play(view);
                for mv in &mut fb {
                    mv.reason = format!("HeuristicFallback (0w) | {}", mv.reason);
                }
                return fb;
            }
            let r1_scores = self.rollout_moves_on_worlds(view, &worlds1, &active, &moves, 0);
            for (slot, &m_idx) in active.iter().enumerate() {
                world_scores[m_idx].extend_from_slice(&r1_scores[slot]);
            }
            for w in &worlds1 {
                world_weights.push(w.weight);
            }
            spent_rollouts += active.len() * n1;
            total_worlds_used += n1;

            active.sort_by(|&a, &b| {
                let ma = weighted_mean(&world_scores[a], &world_weights);
                let mb = weighted_mean(&world_scores[b], &world_weights);
                mb.total_cmp(&ma)
                    .then_with(|| h_scores[moves[b].index()].total_cmp(&h_scores[moves[a].index()]))
            });

            let obj_ev_scale = if view.objective == MatchObjective::PlayOkPairwise {
                0.5
            } else {
                1.0
            };
            let mut done = n1 <= 1 || n1 >= adaptive_worlds || active.len() <= 1 || play_expired();
            if !done && total_worlds_used >= 8 {
                let l = active[0];
                let r = active[1];
                let mean_l = weighted_mean(&world_scores[l], &world_weights);
                let gap12 = mean_l - weighted_mean(&world_scores[r], &world_weights);
                let se12 = paired_se(&world_scores[l], &world_scores[r], &world_weights);
                let beats_r = gap12 > 0.35 * obj_ev_scale && gap12 > 3.2 * se12.max(1e-6);
                let beats_v4 = match v4_protected[0] {
                    Some(p0) if p0 != l => {
                        let gap_v4 = mean_l - weighted_mean(&world_scores[p0], &world_weights);
                        let se_v4 = paired_se(&world_scores[l], &world_scores[p0], &world_weights);
                        gap_v4 > 0.35 * obj_ev_scale && gap_v4 > 3.2 * se_v4.max(1e-6)
                    }
                    _ => true,
                };
                if beats_r && beats_v4 {
                    done = true;
                }
            }

            // Prune Round 1 survivors (min 2, max ceil(M/2).min(4)) + V4C top-2 protection
            if !done && active.len() > 2 {
                let l = active[0];
                let mean_l = weighted_mean(&world_scores[l], &world_weights);
                let max_keep = num_moves.div_ceil(2).clamp(2, 4);
                let mut next_active = Vec::with_capacity(max_keep + 2);
                next_active.push(l);
                for &m_idx in active.iter().skip(1) {
                    if next_active.len() >= max_keep {
                        break;
                    }
                    let gap = mean_l - weighted_mean(&world_scores[m_idx], &world_weights);
                    let se = paired_se(&world_scores[l], &world_scores[m_idx], &world_weights);
                    if next_active.len() < 2 || gap <= 2.2 * se.max(0.05) {
                        next_active.push(m_idx);
                    }
                }
                for p_opt in v4_protected {
                    if let Some(p_idx) = p_opt {
                        if !next_active.contains(&p_idx) {
                            next_active.push(p_idx);
                        }
                    }
                }
                active = next_active;
            }

            // --- Round 2: Fresh CRN worlds on surviving contenders ---
            if !done && !play_expired() {
                let rem_budget = total_rollout_budget.saturating_sub(spent_rollouts);
                let w2_cap = (rem_budget / active.len().max(1)).max(8);
                let w2 = (adaptive_worlds / 2).max(12).min(w2_cap);
                let worlds2 = self.sample_worlds_with_prepared(prepared_belief.as_ref(), view, w2, &mut rng);
                let n2 = worlds2.len();
                let r2_scores = self.rollout_moves_on_worlds(
                    view,
                    &worlds2,
                    &active,
                    &moves,
                    total_worlds_used,
                );
                for (slot, &m_idx) in active.iter().enumerate() {
                    world_scores[m_idx].extend_from_slice(&r2_scores[slot]);
                }
                for w in &worlds2 {
                    world_weights.push(w.weight);
                }
                spent_rollouts += active.len() * n2;
                total_worlds_used += n2;

                active.sort_by(|&a, &b| {
                    let ma = weighted_mean(&world_scores[a], &world_weights);
                    let mb = weighted_mean(&world_scores[b], &world_weights);
                    mb.total_cmp(&ma).then_with(|| {
                        h_scores[moves[b].index()].total_cmp(&h_scores[moves[a].index()])
                    })
                });

                let l = active[0];
                let r = active[1];
                let gap12 = weighted_mean(&world_scores[l], &world_weights)
                    - weighted_mean(&world_scores[r], &world_weights);
                let se12 = paired_se(&world_scores[l], &world_scores[r], &world_weights);
                if gap12 > 0.25 * obj_ev_scale && gap12 > 2.8 * se12.max(1e-6) {
                    done = true;
                } else if active.len() > 2 {
                    let mean_l = weighted_mean(&world_scores[l], &world_weights);
                    let mut finalists = vec![active[0], active[1]];
                    if active.len() >= 3 {
                        let c3 = active[2];
                        let gap13 = mean_l - weighted_mean(&world_scores[c3], &world_weights);
                        let se13 = paired_se(&world_scores[l], &world_scores[c3], &world_weights);
                        if gap13 <= 1.4 * se13.max(0.05) {
                            finalists.push(c3);
                        }
                    }
                    active = finalists;
                }
            }

            // --- Round 3 (Finals): Focus remaining rollout budget on the 2-3 finalists ---
            let mut amu_worlds: Option<Vec<SampledWorld>> = None;
            if !done && !play_expired() {
                let rem_budget = total_rollout_budget.saturating_sub(spent_rollouts);
                let w3 = (rem_budget / active.len().max(1)).max(8).min(adaptive_worlds.saturating_mul(2));
                let worlds3 = self.sample_worlds_with_prepared(prepared_belief.as_ref(), view, w3, &mut rng);
                let n3 = worlds3.len();
                let r3_scores = self.rollout_moves_on_worlds(
                    view,
                    &worlds3,
                    &active,
                    &moves,
                    total_worlds_used,
                );
                for (slot, &m_idx) in active.iter().enumerate() {
                    world_scores[m_idx].extend_from_slice(&r3_scores[slot]);
                }
                for w in &worlds3 {
                    world_weights.push(w.weight);
                }
                total_worlds_used += n3;
                if self.cfg.alpha_mu || self.cfg.alpha_mu_v2 {
                    amu_worlds = Some(worlds3);
                }

                active.sort_by(|&a, &b| {
                    let ma = weighted_mean(&world_scores[a], &world_weights);
                    let mb = weighted_mean(&world_scores[b], &world_weights);
                    mb.total_cmp(&ma).then_with(|| {
                        h_scores[moves[b].index()].total_cmp(&h_scores[moves[a].index()])
                    })
                });
            }

            // CRN drift-calibrated EVs: finalists keep exact cumulative EV; eliminated moves keep
            // exact paired gap relative to the finalist leader on their shared worlds.
            let leader = active[0];
            let leader_final_ev = weighted_mean(&world_scores[leader], &world_weights);
            for m_idx in 0..num_moves {
                let nm = world_scores[m_idx].len();
                let ev = if nm == total_worlds_used {
                    weighted_mean(&world_scores[m_idx], &world_weights)
                } else {
                    let m_ev = weighted_mean(&world_scores[m_idx], &world_weights[..nm]);
                    let l_ev_nm = weighted_mean(&world_scores[leader][..nm], &world_weights[..nm]);
                    let paired_diff = (m_ev - l_ev_nm).min(-1e-3);
                    leader_final_ev + paired_diff
                };
                rep_ev[moves[m_idx].index()] = ev;
            }

            eff_worlds_used = (total_worlds_used as f64).max(1.0);
            method_tag = format!("PIMC-Race ({}w)", total_worlds_used);

            // Optional v11/v11.5 αμ / shared-followup root refinement on close early tricks (0..=5)
            if (self.cfg.alpha_mu || self.cfg.alpha_mu_v2)
                && active.len() >= 2
                && view.trick_idx <= 5
                && !play_expired()
            {
                let mut amu_cfg = if self.cfg.alpha_mu_v2 {
                    match self.play_budget_ms {
                        Some(ms) if ms >= 1_200 => {
                            crate::search::is_search::AlphaMuConfig::clock_funded_high()
                        }
                        Some(ms) if ms >= 850 => {
                            crate::search::is_search::AlphaMuConfig::clock_funded_med()
                        }
                        _ => crate::search::is_search::AlphaMuConfig::v2_simd(),
                    }
                } else {
                    crate::search::is_search::AlphaMuConfig::default()
                };
                #[cfg(not(target_arch = "wasm32"))]
                let amu_budget_ok = if let Some(deadline) = play_deadline {
                    let rem_ms = deadline
                        .saturating_duration_since(std::time::Instant::now())
                        .as_millis() as u64;
                    if rem_ms < 2 {
                        false
                    } else {
                        amu_cfg.budget_ms = amu_cfg.budget_ms.min(rem_ms);
                        true
                    }
                } else {
                    true
                };
                #[cfg(target_arch = "wasm32")]
                let amu_budget_ok = true;
                let l_idx = active[0];
                let r_idx = active[1];
                if amu_budget_ok
                    && crate::search::is_search::should_trigger_alpha_mu(
                        view.trick_idx,
                        &world_scores[l_idx],
                        &world_scores[r_idx],
                        &world_weights,
                        view.objective,
                        &amu_cfg,
                    )
                {
                    let cand_cards: Vec<Card> = if self.cfg.alpha_mu_v2 {
                        let mut cands = vec![moves[l_idx], moves[r_idx]];
                        if active.len() >= 3 && amu_cfg.max_root_candidates >= 3 {
                            let c3 = active[2];
                            if crate::search::is_search::should_trigger_alpha_mu(
                                view.trick_idx,
                                &world_scores[l_idx],
                                &world_scores[c3],
                                &world_weights,
                                view.objective,
                                &amu_cfg,
                            ) {
                                cands.push(moves[c3]);
                            }
                        }
                        cands
                    } else {
                        active
                            .iter()
                            .take(amu_cfg.max_root_candidates)
                            .map(|&m_idx| moves[m_idx])
                            .collect()
                    };
                    let mut eval_worlds = amu_worlds.unwrap_or_else(|| {
                        self.sample_worlds_with_prepared(
                            prepared_belief.as_ref(),
                            view,
                            amu_cfg.max_worlds,
                            &mut rng,
                        )
                    });
                    if self.cfg.alpha_mu_v2 && eval_worlds.len() < amu_cfg.max_worlds {
                        let need = amu_cfg.max_worlds - eval_worlds.len();
                        let extra = self.sample_worlds_with_prepared(
                            prepared_belief.as_ref(),
                            view,
                            need,
                            &mut rng,
                        );
                        eval_worlds.extend(extra);
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    let res = {
                        let t0 = std::time::Instant::now();
                        crate::search::is_search::refine_root_alpha_mu_gm_with_clock(
                            self,
                            view,
                            &cand_cards,
                            &eval_worlds,
                            &amu_cfg,
                            || t0.elapsed(),
                        )
                    };
                    #[cfg(target_arch = "wasm32")]
                    let res = crate::search::is_search::refine_root_alpha_mu_gm_with_clock(
                        self,
                        view,
                        &cand_cards,
                        &eval_worlds,
                        &amu_cfg,
                        || std::time::Duration::ZERO,
                    );
                    if res.overrode_leader {
                        if let Some(lead_cand) =
                            res.candidates.iter().find(|c| c.card == res.pimc_leader)
                        {
                            let anchor = leader_final_ev - lead_cand.shared_ev_utility;
                            for cand in &res.candidates {
                                rep_ev[cand.card.index()] = anchor + cand.shared_ev_utility;
                            }
                        }
                        method_tag = format!("PIMC-Race+AlphaMu ({}w)", total_worlds_used);
                    }
                }
            }

            eval_world_scores = world_scores;
            eval_world_weights = world_weights;
        }

        // Calibrated heuristic prior shrinkage for noisy PIMC rollouts; skipped on pure exact DD
        // so heuristic biases never override exact tactical lines (e.g. leading bare Q♠).
        let obj_ev_scale = if view.objective == MatchObjective::PlayOkPairwise {
            0.5
        } else {
            1.0
        };
        let prior_scale = if is_pure_exact_dd {
            0.0
        } else {
            (self.search_weights.prior_blend * obj_ev_scale) / eff_worlds_used.sqrt()
        };
        let effective_neural_prior_blend = if root_v4.is_some() {
            self.cfg.root_transformer_prior_blend
        } else {
            self.cfg.neural_prior_blend
        };
        let neural_prior_denom = if root_v4.is_some() && self.cfg.root_transformer_prior_non_diluting {
            eff_worlds_used.min(144.0).sqrt()
        } else {
            eff_worlds_used.sqrt()
        };
        let neural_prior_scale = if is_pure_exact_dd || effective_neural_prior_blend <= 0.0 {
            0.0
        } else {
            (effective_neural_prior_blend * obj_ev_scale) / neural_prior_denom
        };
        let neural_prior: Option<([f32; 52], f64)> = if neural_prior_scale > 0.0 {
            if let Some((lp, _)) = root_v4_eq_prior {
                Some((lp, 0.0))
            } else {
                self.play_net.as_ref().map(|net| {
                    let obs = rollout_observation(view, net.rules);
                    let out = net.policy_only(&obs);
                    let mut n_max = f32::NEG_INFINITY;
                    for c in legal.iter() {
                        let l = out.logits[c.index()];
                        if l.is_finite() && l > n_max {
                            n_max = l;
                        }
                    }
                    let mut probs = [0.0f32; 52];
                    if n_max.is_finite() {
                        let mut sum = 0.0f32;
                        for c in legal.iter() {
                            let l = out.logits[c.index()];
                            if l.is_finite() {
                                let e = (l - n_max).exp();
                                probs[c.index()] = e;
                                sum += e;
                            }
                        }
                        if sum > 0.0 {
                            for c in legal.iter() {
                                probs[c.index()] /= sum;
                            }
                        }
                    }
                    let (lp, _) = eq_class_log_prior(&probs, legal, blockers);
                    (lp, 0.0)
                })
            }
        } else {
            None
        };

        // Smooth Empirical-Bayes variance gate per equivalence-class representative:
        // attenuates the neural prior on moves decisively separated from the EV leader
        // (`gap >> se`) while preserving full prior strength on close/noisy decisions.
        let mut ev_leader_idx = 0usize;
        let mut ev_leader_val = f64::NEG_INFINITY;
        for m_idx in 0..num_moves {
            let v = rep_ev[moves[m_idx].index()];
            if v > ev_leader_val {
                ev_leader_val = v;
                ev_leader_idx = m_idx;
            }
        }
        let leader_card = moves[ev_leader_idx];
        let mut rep_eb_gate = [1.0f64; 52];
        if neural_prior.is_some() && !eval_world_weights.is_empty() {
            let leader_ws = &eval_world_scores[ev_leader_idx];
            for m_idx in 0..num_moves {
                if m_idx == ev_leader_idx {
                    continue;
                }
                let n_shared = leader_ws
                    .len()
                    .min(eval_world_scores[m_idx].len())
                    .min(eval_world_weights.len());
                if n_shared >= 4 {
                    let gap = (ev_leader_val - rep_ev[moves[m_idx].index()]).max(0.0);
                    let se = paired_se(
                        &leader_ws[..n_shared],
                        &eval_world_scores[m_idx][..n_shared],
                        &eval_world_weights[..n_shared],
                    );
                    rep_eb_gate[moves[m_idx].index()] = eb_variance_gate(gap, se);
                }
            }
        }
        let leader_n_norm = if let Some((ref n_logits, n_max)) = neural_prior {
            if n_max.is_finite() {
                (n_logits[leader_card.index()] as f64 - n_max).clamp(-3.0, 0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let mut evals = Vec::with_capacity(legal.len() as usize);
        for c in legal.iter() {
            let rep = equivalent_representative(c, legal, blockers);
            let ev = rep_ev[rep.index()];
            let hs = h_scores[c.index()];
            let h_norm = ((hs - h_max) / 15.0).clamp(-3.0, 0.0);
            let n_adj = if let Some((ref n_logits, n_max)) = neural_prior {
                if n_max.is_finite() {
                    let n_norm = (n_logits[c.index()] as f64 - n_max).clamp(-3.0, 0.0);
                    let gate = rep_eb_gate[rep.index()];
                    neural_prior_scale * (leader_n_norm + gate * (n_norm - leader_n_norm))
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let score = ev + prior_scale * h_norm + n_adj;
            evals.push(MoveEval {
                card: c,
                score,
                reason: format!("{} | EV={:.2} ({})", method_tag, ev, priors[c.index()].1),
            });
        }
        evals.sort_by(|a, b| {
            let pa = root_v4
                .as_ref()
                .map_or(h_scores[a.card.index()], |o| o.policy_logits[a.card.index()] as f64);
            let pb = root_v4
                .as_ref()
                .map_or(h_scores[b.card.index()], |o| o.policy_logits[b.card.index()] as f64);
            descending_score_then_prior(a.score, pa, b.score, pb)
        });
        evals
    }

    /// Generate `count` Common-Random-Numbers pass worlds with exact 1/3 Stratified Q♠ placement
    /// (when we don't hold Q♠) and heterogeneous opponent passes (parallelized when enabled).
    #[allow(clippy::too_many_arguments)]
    fn sample_pass_worlds(
        &self,
        view: PassView,
        count: usize,
        base_world_idx: usize,
        rng: &mut SmallRng,
    ) -> Vec<(Deal, [[Card; 3]; 4])> {
        let PassView { seat, hand, .. } = view;
        let opps = [(seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3];
        let we_have_qs = hand.has_qs();

        // Build `count` stratified deals deterministically from `rng`
        let mut deals = Vec::with_capacity(count);
        if we_have_qs {
            let mut deck_buf: Vec<Card> = CardSet::FULL.difference(hand).iter().collect();
            for _ in 0..count {
                for i in (1..deck_buf.len()).rev() {
                    let j = rng.gen_range(0..=i);
                    deck_buf.swap(i, j);
                }
                let mut hands = [CardSet::EMPTY; 4];
                hands[seat] = hand;
                for (o_idx, &opp) in opps.iter().enumerate() {
                    let mut m = 0u64;
                    for c in 0..13 {
                        m |= deck_buf[o_idx * 13 + c].bit();
                    }
                    hands[opp] = CardSet(m);
                }
                deals.push(Deal { hands });
            }
        } else {
            // Exact 1/3 stratification of Q♠ across opponents in randomized blocks of 3!
            let mut other_38: Vec<Card> = CardSet::FULL
                .difference(hand)
                .without(Card::QUEEN_SPADES)
                .iter()
                .collect();
            let mut block_perm = [0usize, 1, 2];
            for k in 0..count {
                let slot_in_block = (base_world_idx + k) % 3;
                if k == 0 || slot_in_block == 0 {
                    block_perm = [0, 1, 2];
                    for i in (1..3).rev() {
                        let j = rng.gen_range(0..=i);
                        block_perm.swap(i, j);
                    }
                }
                let qs_o_idx = block_perm[slot_in_block];

                for i in (1..other_38.len()).rev() {
                    let j = rng.gen_range(0..=i);
                    other_38.swap(i, j);
                }
                let mut hands = [CardSet::EMPTY; 4];
                hands[seat] = hand;
                let mut cursor = 0usize;
                for (o_idx, &opp) in opps.iter().enumerate() {
                    let mut m = 0u64;
                    let take = if o_idx == qs_o_idx {
                        m |= Card::QUEEN_SPADES.bit();
                        12
                    } else {
                        13
                    };
                    for _ in 0..take {
                        m |= other_38[cursor].bit();
                        cursor += 1;
                    }
                    hands[opp] = CardSet(m);
                }
                deals.push(Deal { hands });
            }
        }

        // Compute opponent passes using the CRN-safe heterogeneous ensemble
        // (and 50% `pass_net` when `cfg.neural_opp_pass` is enabled).
        let compute_opp_passes = |(k, deal): (usize, Deal)| -> (Deal, [[Card; 3]; 4]) {
            let w_idx = base_world_idx + k;
            let mut opp_passes = [[Card::TWO_CLUBS; 3]; 4];
            for &opp in &opps {
                let use_neural = self.cfg.neural_opp_pass
                    && self.pass_net.is_some()
                    && (self.cfg.full_neural_opp_pass || ((w_idx + opp) & 1 == 0));
                opp_passes[opp] = if use_neural {
                    self.neural_pass(
                        opp,
                        deal.hands[opp],
                        view.pass_dir,
                        view.match_scores,
                        view.target_score,
                    )
                    .unwrap_or_else(|| {
                        self.opp_bots[(w_idx + opp) & 3].choose_pass_for(PassView {
                            seat: opp,
                            hand: deal.hands[opp],
                            ..view
                        })
                    })
                } else {
                    self.opp_bots[(w_idx + opp) & 3].choose_pass_for(PassView {
                        seat: opp,
                        hand: deal.hands[opp],
                        ..view
                    })
                };
            }
            (deal, opp_passes)
        };

        #[cfg(feature = "native")]
        if self.cfg.parallel_worlds && count >= 12 {
            return deals
                .into_par_iter()
                .enumerate()
                .map(compute_opp_passes)
                .collect();
        }
        deals
            .into_iter()
            .enumerate()
            .map(compute_opp_passes)
            .collect()
    }

    /// Roll out one candidate pass across `world_deals` using direct `&HandState` rollouts,
    /// zero-point early exit, and the CRN-safe heterogeneous opponent ensemble.
    /// Returns per-world `(utility, scored_points)`.
    #[allow(clippy::too_many_arguments)]
    fn eval_pass_on_worlds(
        &self,
        view: PassView,
        triple: [Card; 3],
        world_deals: &[(Deal, [[Card; 3]; 4])],
        base_world_idx: usize,
    ) -> Vec<(f64, Option<f64>)> {
        let PassView {
            seat,
            pass_dir,
            match_scores,
            target_score,
            objective,
            allow_moon_minus_26,
            ..
        } = view;
        let eval_one =
            |(local_idx, (deal, opp_passes)): (usize, &(Deal, [[Card; 3]; 4]))| -> (f64, Option<f64>) {
                let w_idx = base_world_idx + local_idx;
                let mut passes = *opp_passes;
                passes[seat] = triple;
                let mut st = HandState::new_with_objective(
                    *deal,
                    pass_dir,
                    match_scores,
                    target_score,
                    objective,
                    allow_moon_minus_26,
                );
                st.qs_breaks_hearts = view.qs_breaks_hearts;
                st.apply_passes(passes);
                let mut leaf_val: Option<f64> = None;
                let leaf_blend = self.cfg.neural_value_leaf_blend.clamp(0.0, 1.0);
                while !st.is_finished() {
                    if st.trick_len == 0 {
                        if (st.played.0 & POINTS_BITS) == POINTS_BITS {
                            break;
                        }
                        if self.cfg.v10_moon_and_pass_fixes
                            && self.cfg.neural_value_exact_sweep
                            && st.trick_idx >= 5
                        {
                            if let Some(u) = exact_sweep_settlement_state(&st) {
                                self.count_leaf_first_query();
                                self.count_leaf_proof_match();
                                return (u[seat] as f64, None);
                            }
                        }
                        if self.cfg.neural_pass_rollout
                            && leaf_val.is_none()
                            && leaf_blend > 0.0
                            && !self.has_active_moon_run_cfg(&st)
                        {
                            if let (Some(t), Some(net)) = (self.cfg.neural_value_leaf_trick, self.play_net.as_ref()) {
                                if st.trick_idx >= t && st.trick_idx < 11 {
                                    let pv = st.view_for(st.current_player());
                                    // Opt-in exact public sweep: replace the neural leaf
                                    // with the exact point settlement when proved.
                                    let proved = self.leaf_exact_sweep(&pv);
                                    if self.cfg.neural_value_exact_sweep {
                                        if let Some(u) = proved {
                                            return (u[seat] as f64, None);
                                        }
                                    }
                                    let v = eval_neural_value_utility(net, &pv, seat);
                                    if leaf_blend >= 1.0 { return (v, None); }
                                    leaf_val = Some(v);
                                }
                            }
                        }
                        // v10 Opt-in 3-Trick Exact DD Leaf Cutoff (12 cards left, tight 2k node cap).
                        if self.cfg.rollout_dd3_leaf && st.trick_idx == 10 {
                            let eg = EndgameState::from_hand_state(&st);
                            if let Some(vals) = with_thread_local_solver(2_000, |solver| {
                                solver.solve_value_fast(&eg, 2_000)
                            }) {
                                let rollout_u = vals[seat] as f64;
                                let u_final = match leaf_val {
                                    Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
                                    None => rollout_u,
                                };
                                return (u_final, None);
                            }
                        }
                        // 2-Trick Exact DD Leaf Cutoff (8 cards left): eliminates endgame noise in pass eval!
                        if st.trick_idx == 11 {
                            let eg = EndgameState::from_hand_state(&st);
                            if let Some(vals) = with_thread_local_solver(3_000, |solver| {
                                solver.solve_value_fast(&eg, 3_000)
                            }) {
                                let rollout_u = vals[seat] as f64;
                                let u_final = match leaf_val {
                                    Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
                                    None => rollout_u,
                                };
                                return (u_final, None);
                            }
                        }
                    }
                    let p = st.current_player();
                    let (sharp_moon_alert, co_def_realistic) = if p != seat {
                        Self::opp_moon_alert_for(&st, p, seat, self.cfg.moon_safe_def)
                    } else {
                        (false, false)
                    };
                    let use_opp_human = self.cfg.neural_pass_rollout
                        && p != seat
                        && !sharp_moon_alert
                        && self.should_use_opp_human(&st, p, seat, w_idx, co_def_realistic);
                    let use_neural = self.cfg.neural_pass_rollout
                        && ((p == seat && self.cfg.neural_rollout_policy)
                            || (p != seat
                                && !sharp_moon_alert
                                && self.cfg.neural_opp_rollout
                                && ((self.cfg.full_neural_opp_rollout && !co_def_realistic)
                                    || ((w_idx + p) & 1 == 0))));
                    let mv = if use_opp_human {
                        self.opp_human_play_from_state(&st, p).unwrap_or_else(|| {
                            if use_neural {
                                self.neural_play_from_state(&st, p).unwrap_or_else(|| {
                                    self.bot_for_seat(p, seat, w_idx)
                                        .choose_play_from_state(&st, p)
                                })
                            } else {
                                self.bot_for_seat(p, seat, w_idx)
                                    .choose_play_from_state(&st, p)
                            }
                        })
                    } else if use_neural {
                        self.neural_play_from_state(&st, p).unwrap_or_else(|| {
                            self.bot_for_seat(p, seat, w_idx)
                                .choose_play_from_state(&st, p)
                        })
                    } else if sharp_moon_alert {
                        self.opp_bots[1].choose_play_from_state(&st, p)
                    } else {
                        self.bot_for_seat(p, seat, w_idx)
                            .choose_play_from_state(&st, p)
                    };
                    st.play_card(mv);
                }
                let (scored, _) = scored_points_with_rules(
                    match_scores,
                    st.hand_points,
                    target_score,
                    st.objective,
                    st.allow_moon_minus_26,
                );
                let u = hand_outcome_utility_with_rules(
                    match_scores,
                    st.hand_points,
                    target_score,
                    st.objective,
                    st.allow_moon_minus_26,
                );
                let rollout_u = u[seat] as f64;
                let u_final = match leaf_val {
                    Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
                    None => rollout_u,
                };
                (u_final, Some(scored[seat] as f64))
            };

        #[cfg(feature = "native")]
        if self.cfg.parallel_worlds && world_deals.len() >= 12 {
            return world_deals.par_iter().enumerate().map(eval_one).collect();
        }
        world_deals.iter().enumerate().map(eval_one).collect()
    }

    /// Evaluate diverse archetype candidate passes (plus an optional `extra_cand` for teacher-regret
    /// auditing) using Stratified Q♠ Placement and 3-Stage CRN Paired Racing across ALL tiers.
    pub fn evaluate_pass_candidates(
        &self,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        seat: usize,
        target_score: u16,
        extra_cand: Option<CardSet>,
    ) -> Vec<PassEval> {
        self.evaluate_pass_view(
            PassView {
                seat,
                hand,
                pass_dir,
                match_scores,
                target_score,
                objective: self.pass_rules.0,
                allow_moon_minus_26: self.pass_rules.1,
                qs_breaks_hearts: self.pass_rules.1,
            },
            extra_cand,
        )
    }

    fn evaluate_pass_view(&self, view: PassView, extra_cand: Option<CardSet>) -> Vec<PassEval> {
        if self.cfg.pass_search.enabled {
            return crate::search::pass_rollout::evaluate_pass_topk(
                self,
                view,
                &self.cfg.pass_search,
                extra_cand,
            );
        }
        let PassView {
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            ..
        } = view;
        // Fast neural pass: pass_top_k <= 1 with a pass net attached uses the
        // ranker directly (no MC-Passer).
        if self.cfg.pass_top_k <= 1 {
            if let Some(triple) = self.neural_pass(seat, hand, pass_dir, match_scores, target_score)
            {
                return vec![PassEval {
                    cards: triple,
                    score: 0.0,
                    reason: "NeuralPass (pass_net direct, pass_top_k<=1)".to_string(),
                }];
            }
        }
        if self.cfg.pass_worlds == 0 || pass_dir == PassDirection::Hold {
            // Hold / no MC budget: prefer the neural direct pass if attached.
            if let Some(triple) = self.neural_pass(seat, hand, pass_dir, match_scores, target_score)
            {
                return vec![PassEval {
                    cards: triple,
                    score: 0.0,
                    reason: "NeuralPass (pass_net direct)".to_string(),
                }];
            }
            return self
                .rollout_bot
                .explain_pass_for(view);
        }

        // Build diverse archetype shortlist via HeuristicBot::score_pass_archetypes_for
        let archetypes = self.rollout_bot.score_pass_archetypes_for(
            hand,
            pass_dir,
            match_scores,
            seat,
            target_score,
            view.objective,
        );

        let mut shortlist: Vec<([Card; 3], CardSet, f64, &'static str)> =
            Vec::with_capacity(self.cfg.pass_top_k + 1);
        // Neural top-K/2 triples first, leaving half the shortlist for diverse heuristic
        // archetypes (defensive, void, Q♠-dump, moon) so PassRankerNet can never crowd out
        // normal defensive passes when it fixates on a single archetype.
        let neural_cap = (self.cfg.pass_top_k + 1) / 2;
        let mut neural_masks: Vec<CardSet> = Vec::new();
        let mut neural_all: Vec<(CardSet, f64)> = Vec::new();
        if let Some(net) = &self.pass_net {
            let obs = CanonicalObs::from_pass_hand(
                seat,
                hand,
                pass_dir,
                match_scores,
                target_score,
                net.rules,
            );
            let scored = if self.cfg.v10_moon_and_pass_fixes {
                net.score_all_sorted(&obs)
            } else {
                net.top_k(&obs, neural_cap)
            };
            for (cards, score) in scored {
                let mut mask = CardSet::EMPTY;
                for &c in &cards {
                    mask.insert(Card(c));
                }
                if self.cfg.v10_moon_and_pass_fixes {
                    neural_all.push((mask, score as f64));
                }
                if neural_masks.len() < neural_cap
                    && mask.len() == 3
                    && mask.difference(hand).is_empty()
                    && !neural_masks.contains(&mask)
                {
                    neural_masks.push(mask);
                    shortlist.push((
                        [Card(cards[0]), Card(cards[1]), Card(cards[2])],
                        mask,
                        score as f64,
                        "neural",
                    ));
                }
            }
        }
        let consistent_prior = |mask: CardSet, h_score: f64| -> f64 {
            if self.cfg.v10_moon_and_pass_fixes && !neural_all.is_empty() {
                neural_all
                    .iter()
                    .find(|(m, _)| *m == mask)
                    .map(|(_, s)| *s)
                    .unwrap_or(f64::NEG_INFINITY)
            } else {
                h_score
            }
        };
        // Pick one representative per distinct archetype tag first so specialized
        // keep-qs / endgame / moon passes are not truncated behind multiple def passes.
        for target_kind in ["def", "void", "keep-qs", "endgame", "moon"] {
            if shortlist.len() >= self.cfg.pass_top_k {
                break;
            }
            if let Some((mask, kind, h_score)) = archetypes.iter().find(|(m, k, _)| {
                *k == target_kind
                    && m.len() == 3
                    && m.difference(hand).is_empty()
                    && !shortlist.iter().any(|x| x.1 == *m)
            }) {
                shortlist.push((
                    cardset_to_triple(*mask),
                    *mask,
                    consistent_prior(*mask, *h_score as f64),
                    *kind,
                ));
            }
        }
        for (mask, kind, h_score) in &archetypes {
            if shortlist.len() >= self.cfg.pass_top_k {
                break;
            }
            if mask.len() == 3
                && mask.difference(hand).is_empty()
                && !shortlist.iter().any(|x| x.1 == *mask)
            {
                shortlist.push((
                    cardset_to_triple(*mask),
                    *mask,
                    consistent_prior(*mask, *h_score as f64),
                    *kind,
                ));
            }
        }
        // Guarantee the heuristic best archetype is in the union.
        if let Some((mask, kind, h_score)) = archetypes.first() {
            if mask.len() == 3
                && mask.difference(hand).is_empty()
                && !shortlist.iter().any(|x| x.1 == *mask)
            {
                if shortlist.len() >= self.cfg.pass_top_k && !shortlist.is_empty() {
                    shortlist.pop();
                }
                shortlist.push((
                    cardset_to_triple(*mask),
                    *mask,
                    consistent_prior(*mask, *h_score as f64),
                    *kind,
                ));
            }
        }

        // Include optional `extra_cand` (e.g. student's chosen pass during regret auditing)
        if let Some(ec) = extra_cand {
            if ec.len() == 3
                && ec.difference(hand).is_empty()
                && !shortlist.iter().any(|x| x.1 == ec)
            {
                let h_score = archetypes
                    .iter()
                    .find(|(m, _, _)| *m == ec)
                    .map(|(_, _, s)| *s as f64)
                    .unwrap_or_else(|| shortlist.last().map(|x| x.2 - 1.0).unwrap_or(-10.0));
                shortlist.push((
                    cardset_to_triple(ec),
                    ec,
                    consistent_prior(ec, h_score),
                    "extra",
                ));
            }
        }

        if shortlist.is_empty() {
            return self
                .rollout_bot
                .explain_pass_for(view);
        }

        let num_cands = shortlist.len();
        let mut rng = self.decision_rng_for_pass(seat, hand, pass_dir, match_scores, target_score);

        // 3-Stage CRN Paired Racing with exact multiple-of-3 rounds for 1/3 Q♠ stratification!
        let round3 = |n: usize| -> usize { ((n + 2) / 3) * 3 };
        let total_target = round3(self.cfg.pass_worlds.max(9));
        let w1 = round3((total_target / 5).max(9)).min(total_target);
        let rem_after_1 = total_target.saturating_sub(w1);
        let w2 = if rem_after_1 >= 9 {
            round3((total_target / 3).max(12)).min(rem_after_1)
        } else {
            rem_after_1
        };
        let w3 = total_target.saturating_sub(w1 + w2);

        let mut active: Vec<usize> = (0..num_cands).collect();
        let mut u_vals: Vec<Vec<f64>> = vec![Vec::new(); num_cands];
        let mut pts_sum = vec![Some(0.0f64); num_cands];
        let mut total_w = 0usize;

        // --- Round 1: Screen all candidates on w1 stratified CRN worlds ---
        let s1_deals = self.sample_pass_worlds(
            view,
            w1,
            0,
            &mut rng,
        );
        for &c_idx in &active {
            let res = self.eval_pass_on_worlds(view, shortlist[c_idx].0, &s1_deals, 0);
            for (u, p) in res {
                u_vals[c_idx].push(u);
                pts_sum[c_idx] = pts_sum[c_idx].zip(p).map(|(sum, pts)| sum + pts);
            }
        }
        total_w += w1;

        active.sort_by(|&a, &b| {
            let ma = mean_unweighted(&u_vals[a]);
            let mb = mean_unweighted(&u_vals[b]);
            mb.total_cmp(&ma)
                .then_with(|| shortlist[b].2.total_cmp(&shortlist[a].2))
        });

        let pass_ev_scale = if view.objective == MatchObjective::PlayOkPairwise {
            0.5
        } else {
            1.0
        };
        let mut done = active.len() <= 1 || w2 == 0;
        if !done && active.len() >= 2 {
            let l = active[0];
            let r = active[1];
            let gap12 = mean_unweighted(&u_vals[l]) - mean_unweighted(&u_vals[r]);
            let se12 = paired_se_unweighted(&u_vals[l], &u_vals[r]);
            if gap12 > 0.45 * pass_ev_scale && gap12 > 3.0 * se12.max(1e-6) {
                done = true;
            }
        }

        // Keep top 4-6 contenders via paired-SE after Round 1
        if !done && active.len() > 4 {
            let l = active[0];
            let mean_l = mean_unweighted(&u_vals[l]);
            let mut next_active = Vec::with_capacity(6);
            for (rank, &c_idx) in active.iter().enumerate() {
                if rank < 4 {
                    next_active.push(c_idx);
                } else if next_active.len() < 6 {
                    let gap = mean_l - mean_unweighted(&u_vals[c_idx]);
                    let se = paired_se_unweighted(&u_vals[l], &u_vals[c_idx]);
                    if gap <= 2.2 * se.max(0.05) {
                        next_active.push(c_idx);
                    }
                }
            }
            active = next_active;
        }

        // --- Round 2: +w2 stratified CRN worlds on surviving contenders ---
        if !done {
            let s2_deals = self.sample_pass_worlds(
                view,
                w2,
                total_w,
                &mut rng,
            );
            for &c_idx in &active {
                let res = self.eval_pass_on_worlds(view, shortlist[c_idx].0, &s2_deals, total_w);
                for (u, p) in res {
                    u_vals[c_idx].push(u);
                    pts_sum[c_idx] = pts_sum[c_idx].zip(p).map(|(sum, pts)| sum + pts);
                }
            }
            total_w += w2;

            active.sort_by(|&a, &b| {
                let ma = mean_unweighted(&u_vals[a]);
                let mb = mean_unweighted(&u_vals[b]);
                mb.total_cmp(&ma)
                    .then_with(|| shortlist[b].2.total_cmp(&shortlist[a].2))
            });

            if active.len() >= 2 {
                let l = active[0];
                let r = active[1];
                let gap12 = mean_unweighted(&u_vals[l]) - mean_unweighted(&u_vals[r]);
                let se12 = paired_se_unweighted(&u_vals[l], &u_vals[r]);
                if gap12 > 0.30 * pass_ev_scale && gap12 > 2.6 * se12.max(1e-6) {
                    done = true;
                } else if active.len() > 2 {
                    let mean_l = mean_unweighted(&u_vals[l]);
                    let mut finalists = vec![active[0], active[1]];
                    if active.len() >= 3 {
                        let c3 = active[2];
                        let gap13 = mean_l - mean_unweighted(&u_vals[c3]);
                        let se13 = paired_se_unweighted(&u_vals[l], &u_vals[c3]);
                        if gap13 <= 1.6 * se13.max(0.05) {
                            finalists.push(c3);
                        }
                    }
                    active = finalists;
                }
            }
        }

        // --- Round 3 (Finals): Remaining worlds on top 2-3 finalists ---
        if !done && w3 > 0 && active.len() >= 2 {
            let s3_deals = self.sample_pass_worlds(
                view,
                w3,
                total_w,
                &mut rng,
            );
            for &c_idx in &active {
                let res = self.eval_pass_on_worlds(view, shortlist[c_idx].0, &s3_deals, total_w);
                for (u, p) in res {
                    u_vals[c_idx].push(u);
                    pts_sum[c_idx] = pts_sum[c_idx].zip(p).map(|(sum, pts)| sum + pts);
                }
            }
            total_w += w3;

            active.sort_by(|&a, &b| {
                let ma = mean_unweighted(&u_vals[a]);
                let mb = mean_unweighted(&u_vals[b]);
                mb.total_cmp(&ma)
                    .then_with(|| shortlist[b].2.total_cmp(&shortlist[a].2))
            });
        }

        // CRN drift-calibrated PassEval list (finalists exact, eliminated keep exact paired gap)
        let leader = active[0];
        let leader_final_ev = mean_unweighted(&u_vals[leader]);
        let pass_prior_scale = if self.cfg.pass_prior_blend > 0.0
            && self.cfg.v10_moon_and_pass_fixes
            && !neural_all.is_empty()
        {
            (self.cfg.pass_prior_blend * pass_ev_scale) / (total_w as f64).max(1.0).sqrt()
        } else {
            0.0
        };
        let max_prior = if pass_prior_scale > 0.0 {
            shortlist
                .iter()
                .map(|x| x.2)
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            f64::NEG_INFINITY
        };
        let mut evals = Vec::with_capacity(num_cands);

        for c_idx in 0..num_cands {
            let (triple, _mask, prior, kind) = shortlist[c_idx];
            let nc = u_vals[c_idx].len();
            let raw_u = mean_unweighted(&u_vals[c_idx]);
            let pts_note = pts_sum[c_idx]
                .map(|sum| format!(", avg {:.2} pts/hand", sum / nc as f64))
                .unwrap_or_default();
            let cal_u = if nc == total_w {
                raw_u
            } else {
                let l_ev_nc = mean_unweighted(&u_vals[leader][..nc]);
                let paired_diff = (raw_u - l_ev_nc).min(-1e-3);
                leader_final_ev + paired_diff
            };
            let score = if pass_prior_scale > 0.0 && max_prior.is_finite() {
                let p_norm = if prior.is_finite() {
                    (prior - max_prior).clamp(-3.0, 0.0)
                } else {
                    -3.0
                };
                cal_u + pass_prior_scale * p_norm
            } else {
                cal_u
            };
            evals.push((PassEval {
                cards: triple,
                score,
                reason: format!(
                    "MC-Pass [{}] ({}w): EV={:.2}{}",
                    kind, nc, cal_u, pts_note
                ),
            }, prior));
        }
        evals.sort_by(|(a, ap), (b, bp)| descending_score_then_prior(a.score, *ap, b.score, *bp));
        evals.into_iter().map(|(pass, _)| pass).collect()
    }
}

#[inline]
pub(crate) fn descending_score_then_prior(a: f64, a_prior: f64, b: f64, b_prior: f64) -> std::cmp::Ordering {
    b.total_cmp(&a).then_with(|| b_prior.total_cmp(&a_prior))
}

#[inline]
pub(crate) fn cardset_to_triple(cs: CardSet) -> [Card; 3] {
    let mut out = [Card::TWO_CLUBS; 3];
    let mut i = 0usize;
    for c in cs.iter() {
        if i < 3 {
            out[i] = c;
            i += 1;
        }
    }
    out
}

#[inline]
fn weighted_mean(vals: &[f64], weights: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&v, &w) in vals.iter().zip(weights.iter()) {
        num += v * w;
        den += w;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

/// Exact paired standard error of `mean(a - b)` across shared weighted CRN worlds.
#[inline]
fn paired_se(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    let n = a.len().min(b.len()).min(weights.len());
    if n <= 1 {
        return f64::INFINITY;
    }
    let mut w_sum = 0.0;
    let mut w_sq = 0.0;
    let mut diff_sum = 0.0;
    for i in 0..n {
        let w = weights[i];
        w_sum += w;
        w_sq += w * w;
        diff_sum += w * (a[i] - b[i]);
    }
    if w_sum <= 0.0 || w_sq <= 0.0 {
        return f64::INFINITY;
    }
    let n_eff = (w_sum * w_sum) / w_sq;
    if n_eff <= 1.05 {
        return f64::INFINITY;
    }
    let mean_d = diff_sum / w_sum;
    let mut var_num = 0.0;
    for i in 0..n {
        let d = (a[i] - b[i]) - mean_d;
        var_num += weights[i] * d * d;
    }
    let var_d = (var_num / w_sum) * (n_eff / (n_eff - 1.0));
    (var_d / n_eff).max(0.0).sqrt()
}

#[inline]
pub(crate) fn mean_unweighted(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / vals.len() as f64
}

#[inline]
pub(crate) fn paired_se_unweighted(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n <= 1 {
        return f64::INFINITY;
    }
    let nf = n as f64;
    let mut sum = 0.0;
    for i in 0..n {
        sum += a[i] - b[i];
    }
    let mean = sum / nf;
    let mut sq = 0.0;
    for i in 0..n {
        let d = (a[i] - b[i]) - mean;
        sq += d * d;
    }
    let var = sq / (nf - 1.0);
    (var / nf).max(0.0).sqrt()
}

impl Bot for GrandmasterBot {
    fn name(&self) -> &str {
        &self.label
    }

    fn choose_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        self.evaluate_pass_candidates(hand, pass_dir, match_scores, seat, target_score, None)[0]
            .cards
    }

    fn explain_pass_for(&self, view: PassView) -> Vec<PassEval> {
        let mut ranked = self.evaluate_pass_view(view, None);
        ranked.truncate(5);
        ranked
    }

    fn choose_pass_for(&self, view: PassView) -> [Card; 3] {
        self.evaluate_pass_view(view, None)[0].cards
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        self.evaluate_plays(view)[0].card
    }

    fn explain_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        let mut res =
            self.evaluate_pass_candidates(hand, pass_dir, match_scores, seat, target_score, None);
        res.truncate(5);
        res
    }

    fn explain_play(&self, view: &PlayerView) -> Vec<MoveEval> {
        self.evaluate_plays(view)
    }
}

#[cfg(test)]
mod pass_tests {
    use super::*;
    #[test]
    fn small_world_budgets_and_unsolved_dd_fall_back_cleanly() {
        let mut rng = SmallRng::seed_from_u64(34);
        let mut s = HandState::new(Deal::random(&mut rng), PassDirection::Hold, [0; 4], 75);
        for _ in 0..8 {
            s.play_card(s.legal_moves_for_current().first().unwrap());
        }
        let v = s.view_for(s.current_player());
        assert!(v.legal_moves().len() > 1);
        for budget in [0, 1, 2, 3] {
            let mut cfg = PimcConfig::fast();
            cfg.play_worlds = budget;
            let bot = GrandmasterBot::new("small", HeuristicWeights::default(), cfg);
            let ranking = bot.explain_play(&v);
            assert!(
                ranking
                    .iter()
                    .all(|m| v.legal_moves().contains(m.card) && m.score.is_finite())
            );
            if budget > 0 {
                assert!(ranking[0].reason.contains(&format!("({budget}w)")));
            }
        }
        let mut cfg = PimcConfig::fast();
        cfg.endgame_worlds = 2;
        cfg.endgame_exact_cards = 52;
        cfg.endgame_node_limit = 1;
        let bot = GrandmasterBot::new("capped", HeuristicWeights::default(), cfg);
        assert!(!bot.explain_play(&v)[0].reason.contains("DD-Exact"));
    }

    #[test]
    fn strict_utility_beats_an_opposing_heuristic_tiebreak() {
        use std::cmp::Ordering::Less;
        assert_eq!(
            descending_score_then_prior(10.00001, -100., 10., 100.),
            Less
        );
        assert_eq!(descending_score_then_prior(10., 100., 10., -100.), Less);
    }

    #[test]
    fn pass_rollout_settles_playok_moon_under_active_rules() {
        // Reverse a left pass so each seat finishes with a whole suit.
        // The club holder leads and takes all 26 points on every continuation.
        let passes: [[Card; 3]; 4] =
            std::array::from_fn(|s| std::array::from_fn(|i| Card((13 * ((s + 1) % 4) + i) as u8)));
        let deal = Deal {
            hands: std::array::from_fn(|s| {
                let mut hand = CardSet(Suit::ALL[s].mask_bits());
                for c in passes[(s + 3) % 4] {
                    hand.remove(c);
                }
                for c in passes[s] {
                    hand.insert(c);
                }
                hand
            }),
        };
        let scores = [27, 0, 35, 55];
        let state = HandState::new_with_objective(
            deal,
            PassDirection::Left,
            scores,
            75,
            MatchObjective::PlayOkPairwise,
            true,
        );
        let bot = GrandmasterBot::new("test", HeuristicWeights::default(), PimcConfig::fast());
        let expected = |objective, minus| {
            hand_outcome_utility_with_rules(scores, [26, 0, 0, 0], 75, objective, minus)[0] as f64
        };
        let pair = MatchObjective::PlayOkPairwise;
        assert_ne!(expected(pair, true), expected(pair, false));
        assert_ne!(
            expected(pair, true),
            expected(MatchObjective::WinnerTakeAll, false)
        );
        for (objective, allow_moon_minus_26) in [
            (pair, true),
            (pair, false),
            (MatchObjective::WinnerTakeAll, false),
            (MatchObjective::WinnerTakeAll, true),
        ] {
            let view = PassView {
                qs_breaks_hearts: allow_moon_minus_26,
                objective,
                allow_moon_minus_26,
                ..state.pass_view(0)
            };
            let result = bot.eval_pass_on_worlds(view, passes[0], &[(deal, passes)], 0);
            assert_eq!(result[0].0, expected(objective, allow_moon_minus_26));
            assert!(
                result[0].1.is_none(),
                "the DD leaf has no observed final hand points"
            );
        }
    }

    fn build_test_play_net(rules: crate::ml::obs::ModelRules) -> Arc<PlayPolicyValueNet> {
        use crate::bots::nnue::{NUM_VALUE_LOGITS, PLAY_BAG_D};
        use crate::ml::ihbn::{MODEL_KIND_PLAY, crc32_ieee};
        use crate::ml::obs::{OBS_SCHEMA, PLAY_BAG_ROWS};

        let shapes: [(usize, usize, bool); 5] = [
            (PLAY_BAG_ROWS, PLAY_BAG_D, true),
            (128, 144, false),
            (96, 128, false),
            (52, 96, false),
            (NUM_VALUE_LOGITS, 96, false),
        ];
        let ndesc = shapes.len();
        let mut cursor = 32 + ndesc * 32;
        let mut descs = Vec::new();
        let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();
        for (idx, &(rows, cols, is_bag)) in shapes.iter().enumerate() {
            let q = vec![0u8; rows * cols];
            let nvec = if is_bag { cols } else { rows };
            let scale = vec![0.01f32; nvec];
            let bias: Vec<f32> = if idx == 3 {
                // Distinct policy logits per card so neural_prior_blend produces non-zero deltas
                (0..nvec).map(|i| (i as f32) * 0.1).collect()
            } else {
                vec![0.0f32; nvec]
            };
            let mut offs = [0usize; 3];
            for (slot, chunk) in [
                q,
                scale.iter().flat_map(|s| s.to_le_bytes()).collect(),
                bias.iter().flat_map(|s| s.to_le_bytes()).collect(),
            ]
            .into_iter()
            .enumerate()
            {
                cursor = (cursor + 15) & !15;
                offs[slot] = cursor;
                let len = chunk.len();
                payloads.push((cursor, chunk));
                cursor += len;
            }
            descs.push((rows, cols, is_bag, offs[0], offs[1], offs[2], rows * cols));
        }
        let mut file = vec![0u8; cursor];
        file[0..4].copy_from_slice(b"IHBN");
        file[4..6].copy_from_slice(&1u16.to_le_bytes());
        file[6] = MODEL_KIND_PLAY;
        file[7] = 1;
        file[8..12].copy_from_slice(&OBS_SCHEMA.to_le_bytes());
        file[12..16].copy_from_slice(&rules.as_u32().to_le_bytes());
        file[16..20].copy_from_slice(&0x0001_0002u32.to_le_bytes());
        file[20..24].copy_from_slice(&(ndesc as u32).to_le_bytes());
        file[24..28].copy_from_slice(&(cursor as u32).to_le_bytes());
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
        Arc::new(PlayPolicyValueNet::from_ihbn_bytes(&file).expect("valid test play net"))
    }

    #[test]
    fn value_leaf_rotates_actor_output_and_settles_with_live_rules() {
        let net = build_test_play_net(crate::ml::ModelRules::PlayOk75Pairwise);
        let mut rng = SmallRng::seed_from_u64(193);
        let mut st = HandState::new_with_objective(
            Deal::random(&mut rng),
            PassDirection::Hold,
            [60, 0, 30, 59],
            75,
            MatchObjective::WinnerTakeAll,
            true,
        );
        let mut cfg = PimcConfig::fast();
        cfg.neural_value_leaf_trick = Some(1);
        cfg.neural_value_leaf_blend = 1.0;
        let bot = GrandmasterBot::new("leaf", HeuristicWeights::default(), cfg)
            .with_play_net(net.clone());
        loop {
            let focal = st.current_player();
            let card = st.legal_moves_for_current().first().unwrap();
            let before = st;
            st.play_card(card);
            assert!(st.trick_idx < 11, "fixture needs a non-focal eligible leaf");
            let actor = st.current_player();
            if st.trick_len != 0 || actor == focal || GrandmasterBot::has_active_moon_run(&st) {
                continue;
            }
            let v = st.view_for(actor);
            let cache = UtilityExpectationCache::for_view(&v);
            let mut classic = v.clone();
            classic.allow_moon_minus_26 = false;
            assert!(!cache.matches_view(&classic));
            assert_eq!(
                cache.moon_u01[0],
                hand_outcome_utility_with_rules(
                    v.match_scores,
                    [26, 0, 0, 0],
                    75,
                    MatchObjective::WinnerTakeAll,
                    true
                )
                .map(|u| u / 100.0)
            );
            let reference = net.policy_value(&rollout_observation(&v, net.rules), &cache, actor);
            let expected = f64::from(reference.value_rel[(focal + 4 - actor) & 3]) * 100.;
            assert_ne!(expected, f64::from(reference.value_rel[0]) * 100.);
            assert_eq!(bot.rollout_move(&before, focal, card, 0), expected);
            break;
        }
    }

    #[test]
    fn pimc_config_neural_defaults_are_calibrated() {
        for cfg in [
            PimcConfig::fast(),
            PimcConfig::standard(),
            PimcConfig::deep(),
            PimcConfig::ultra(),
        ] {
            assert!(cfg.neural_rollout_policy);
            assert_eq!(cfg.neural_prior_blend, 0.75);
            assert_eq!(cfg.neural_value_leaf_trick, Some(8));
            assert_eq!(cfg.neural_value_leaf_blend, 0.35);
            assert!(cfg.neural_opp_rollout);
            assert!(cfg.neural_pass_rollout);
        }
    }

    #[test]
    fn neural_value_leaf_and_prior_modes_scale_and_blend_correctly() {
        let mut rng = SmallRng::seed_from_u64(42);
        let deal = Deal::random(&mut rng);

        // PlayOK75 Pairwise: value leaf returns u01 * 50.0 when blend == 1.0,
        // and linearly blends with rollout when blend == 0.5.
        let play_net_pk = build_test_play_net(crate::ml::obs::ModelRules::PlayOk75Pairwise);
        let mut st = HandState::new_with_objective(
            deal,
            PassDirection::Hold,
            [10, 20, 30, 40],
            75,
            MatchObjective::PlayOkPairwise,
            true,
        );
        // Play trick 0 up to the last card so the candidate play triggers trick_idx == 1, trick_len == 0
        for _ in 0..3 {
            let p = st.current_player();
            let mv = st.view_for(p).legal_moves().first().unwrap();
            st.play_card(mv);
        }
        let my = st.current_player();
        let card = st.view_for(my).legal_moves().first().unwrap();

        let mut cfg_roll = PimcConfig::fast();
        cfg_roll.neural_rollout_policy = false;
        cfg_roll.neural_value_leaf_trick = None;
        let bot_roll = GrandmasterBot::new("roll", HeuristicWeights::default(), cfg_roll)
            .with_play_net(play_net_pk.clone());
        let u_roll = bot_roll.rollout_move(&st, my, card, 0);

        let mut cfg_leaf1 = PimcConfig::fast();
        cfg_leaf1.neural_rollout_policy = false;
        cfg_leaf1.neural_value_leaf_trick = Some(1);
        cfg_leaf1.neural_value_leaf_blend = 1.0;
        let bot_leaf1 = GrandmasterBot::new("leaf1", HeuristicWeights::default(), cfg_leaf1)
            .with_play_net(play_net_pk.clone());
        let u_leaf1 = bot_leaf1.rollout_move(&st, my, card, 0);
        assert!(
            (0.0..=50.0).contains(&u_leaf1),
            "PlayOK neural leaf should be in [0, 50], got {u_leaf1}"
        );

        let mut cfg_leaf_half = PimcConfig::fast();
        cfg_leaf_half.neural_rollout_policy = false;
        cfg_leaf_half.neural_value_leaf_trick = Some(1);
        cfg_leaf_half.neural_value_leaf_blend = 0.5;
        let bot_leaf_half =
            GrandmasterBot::new("leaf_half", HeuristicWeights::default(), cfg_leaf_half)
                .with_play_net(play_net_pk.clone());
        let u_half = bot_leaf_half.rollout_move(&st, my, card, 0);
        let expected_half = 0.5 * u_leaf1 + 0.5 * u_roll;
        assert!(
            (u_half - expected_half).abs() < 1e-6,
            "blend=0.5 mismatch: got {u_half}, expected {expected_half}"
        );

        // Root neural prior blend + disabled rollout policy runs cleanly
        let mut cfg_prior = PimcConfig::fast();
        cfg_prior.play_worlds = 8;
        cfg_prior.neural_rollout_policy = false;
        cfg_prior.neural_prior_blend = 0.5;
        let bot_prior = GrandmasterBot::new("prior", HeuristicWeights::default(), cfg_prior)
            .with_play_net(play_net_pk);
        let evals = bot_prior.explain_play(&st.view_for(my));
        assert!(!evals.is_empty());

        // WTA scaling check: value leaf returns u01 * 100.0
        let play_net_wta = build_test_play_net(crate::ml::obs::ModelRules::CardGamesIo100);
        let mut st_wta = HandState::new_with_objective(
            deal,
            PassDirection::Hold,
            [10, 20, 30, 40],
            100,
            MatchObjective::WinnerTakeAll,
            false,
        );
        for _ in 0..3 {
            let p = st_wta.current_player();
            let mv = st_wta.view_for(p).legal_moves().first().unwrap();
            st_wta.play_card(mv);
        }
        let my_wta = st_wta.current_player();
        let card_wta = st_wta.view_for(my_wta).legal_moves().first().unwrap();
        let mut cfg_wta = PimcConfig::fast();
        cfg_wta.neural_rollout_policy = false;
        cfg_wta.neural_value_leaf_trick = Some(1);
        cfg_wta.neural_value_leaf_blend = 1.0;
        let bot_wta = GrandmasterBot::new("wta-leaf", HeuristicWeights::default(), cfg_wta)
            .with_play_net(play_net_wta);
        let u_wta = bot_wta.rollout_move(&st_wta, my_wta, card_wta, 0);
        assert!(
            (0.0..=100.0).contains(&u_wta),
            "WTA neural leaf should be in [0, 100], got {u_wta}"
        );
    }

    // --- Exact public sweep leaf experiment ---------------------------------

    fn cards(s: &str) -> Vec<Card> {
        s.split_whitespace()
            .map(|x| Card::parse(x).unwrap())
            .collect()
    }

    /// Reconstruct the reachable 32-card (8 cards/seat left) witness from
    /// `examples/value_support_audit.rs`: seat 0 leads trick 8 holding the four
    /// outstanding hearts plus A♠. Every own lead wins; the final raw vector is
    /// forced to [4,4,5,13] and seat 1 alone finishes first.
    fn sweep_witness_state() -> HandState {
        let rows = [
            "2C 3C 4C AC",
            "2S QS 3S KS",
            "3H TH 4H 2H",
            "7H 5H 9H 6H",
            "2D 3D AD 8H",
            "5C 6C KC 7C",
            "4S 5S JS 6S",
            "QC 8C 9C TC",
            "AS 4D 9D 7S",
            "JH 5D TD JC",
            "QH 6D JD 8S",
            "KH 7D QD 9S",
            "AH 8D KD TS",
        ]
        .map(cards);
        let mut hands = [CardSet::EMPTY; 4];
        for row in &rows {
            for p in 0..4 {
                hands[p].insert(row[p]);
            }
        }
        assert!(hands.iter().all(|h| h.len() == 13));
        let scores = [55, 54, 60, 65];
        let dir = PassDirection::from_hand_index(9);
        let mut initial = hands;
        let mut passes = [[Card::parse("2C").unwrap(); 3]; 4];
        for p in 0..4 {
            if let Some(to) = dir.recipient(p) {
                passes[p] = hands[to]
                    .iter()
                    .take(3)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap();
                for c in passes[p] {
                    initial[to].remove(c);
                    initial[p].insert(c);
                }
            }
        }
        let mut st = HandState::new_with_objective(
            Deal { hands: initial },
            dir,
            scores,
            75,
            MatchObjective::PlayOkSharedFirst,
            true,
        );
        st.apply_passes(passes);
        assert_eq!(st.hands, hands);
        for row in &rows[..8] {
            for _ in 0..4 {
                let c = row[st.current_player()];
                assert!(st.legal_moves_for_current().contains(c));
                st.play_card(c);
            }
        }
        assert_eq!(
            (st.trick_idx, st.current_player(), st.hand_points),
            (8, 0, [0, 4, 5, 13])
        );
        st
    }

    fn dd_value(view: &PlayerView, hands: [CardSet; 4], nodes: u64) -> [f32; 4] {
        let eg = EndgameState::from_determinized(view, hands);
        let mut solver = crate::search::endgame::EndgameSolver::new();
        solver
            .solve_value_fast(&eg, nodes)
            .expect("sufficient DD budget")
    }

    #[test]
    fn exact_sweep_positive_matches_double_dummy() {
        let st = sweep_witness_state();
        let v = st.view_for(0);
        let proved = exact_sweep_settlement(&v).expect("public sweep proof must hold");
        let dd = dd_value(&v, st.hands, 1_000_000);
        assert_eq!(dd[0], 0., "witness seat 0 is not first");
        for p in 0..4 {
            assert!(
                (proved[p] - dd[p]).abs() < 1e-4,
                "seat {p}: proof {proved:?} vs DD {dd:?}"
            );
        }
        // Exact raw settlement must be the forced [4,4,5,13].
        let expected = hand_outcome_utility_with_rules(
            st.match_scores,
            [4, 4, 5, 13],
            75,
            MatchObjective::PlayOkSharedFirst,
            true,
        );
        assert_eq!(proved, expected);
    }

    #[test]
    fn exact_sweep_rejects_partial_table_nonleader_and_losing_card() {
        let st = sweep_witness_state();
        // Positive control: empty table, actor on lead.
        assert!(exact_sweep_settlement(&st.view_for(0)).is_some());

        // Partial table: a card of trick 8 is already down.
        let mut partial = st;
        let lead = partial.legal_moves_for_current().first().unwrap();
        partial.play_card(lead);
        assert_eq!(partial.trick_len, 1);
        assert!(exact_sweep_settlement(&partial.view_for(partial.current_player())).is_none());

        // Non-leader: seat 1 holds no sweep and is not on lead at an empty table.
        let nonleader = st.view_for(1);
        assert_ne!(nonleader.trick_leader, nonleader.seat);
        assert!(exact_sweep_settlement(&nonleader).is_none());

        // One card loses: remove the highest heart from the leader and give it
        // to an opponent, so one own heart no longer outranks the unseen heart.
        let mut rigged = st;
        let ace_hearts = Card::parse("AH").unwrap();
        rigged.hands[0].remove(ace_hearts);
        rigged.hands[1].insert(ace_hearts);
        assert!(exact_sweep_settlement(&rigged.view_for(0)).is_none());
    }

    /// Seeded, legal three-trick states: compare the public-proof settlement
    /// against exhaustive DD whenever the proof fires, across seats,
    /// objectives, and moon rules. Guarantees at least one positive is tested.
    #[test]
    fn exact_sweep_matches_dd_across_seeded_three_trick_states() {
        let objectives = [
            MatchObjective::WinnerTakeAll,
            MatchObjective::PlayOkPairwise,
            MatchObjective::PlayOkSharedFirst,
        ];
        let mut positives = 0usize;
        let mut tested = 0usize;
        let mut seats_seen = [false; 4];
        for seed in 0..160u64 {
            let mut rng = SmallRng::seed_from_u64(0xE0 + seed);
            let deal = Deal::random(&mut rng);
            // Play the first ten tricks with a deterministic highest-card
            // policy, keeping every move legal; 12 cards remain.
            for objective in objectives {
                for allow_moon_minus_26 in [false, true] {
                    let mut st = HandState::new_with_objective(
                        deal,
                        PassDirection::Hold,
                        [10, 20, 30, 40],
                        75,
                        objective,
                        allow_moon_minus_26,
                    );
                    while st.trick_idx < 10 {
                        let p = st.current_player();
                        let mv = st.view_for(p).legal_moves().iter().last().unwrap();
                        st.play_card(mv);
                    }
                    if st.is_finished() {
                        continue;
                    }
                    let actor = st.current_player();
                    let v = st.view_for(actor);
                    tested += 1;
                    let Some(proved) = exact_sweep_settlement(&v) else {
                        continue;
                    };
                    positives += 1;
                    seats_seen[actor] = true;
                    let dd = dd_value(&v, st.hands, 5_000_000);
                    for p in 0..4 {
                        assert!(
                            (proved[p] - dd[p]).abs() < 1e-3,
                            "seed {seed} obj {objective:?} moon {allow_moon_minus_26} seat {p}: proof {proved:?} vs DD {dd:?}"
                        );
                    }
                }
            }
        }
        eprintln!("exact sweep positives: {positives}/{tested}; positive leader coverage {seats_seen:?}");
        assert!(tested > 0, "no legal three-trick states were exercised");
        assert!(
            positives > 0,
            "seeded sweep never fired; the positive comparison must actually run"
        );
        assert!(
            seats_seen.iter().all(|&s| s),
            "the positive comparison must cover the acting leader seat"
        );
    }

    #[test]
    fn exact_sweep_flag_is_isolated_to_candidate_config() {
        // The diagnostic counters are purely observational; the flag is the only
        // switch that changes controller output.
        let mut control = PimcConfig::fast();
        control.neural_value_exact_sweep = false;
        let mut candidate = PimcConfig::fast();
        candidate.neural_value_exact_sweep = true;
        // Every other field is inherited unchanged.
        assert_eq!(candidate.play_worlds, control.play_worlds);
        assert_eq!(candidate.neural_value_leaf_blend, 0.35);
        assert_eq!(candidate.neural_value_leaf_trick, Some(8));
        assert_eq!(candidate.neural_prior_blend, 0.75);
        assert_eq!(candidate.neural_opp_rollout, control.neural_opp_rollout);
        assert_eq!(candidate.neural_pass_rollout, control.neural_pass_rollout);

        // Fast preset keeps the experiment off for isolated tests; promoted v10 tiers enable it.
        assert!(!PimcConfig::fast().neural_value_exact_sweep);
        for cfg in [
            PimcConfig::standard(),
            PimcConfig::deep(),
            PimcConfig::ultra(),
        ] {
            assert!(cfg.neural_value_exact_sweep);
            assert!(cfg.stratified_qs_belief);
            assert!(cfg.dd_partial_and_shrink);
            assert!(cfg.rollout_dd3_leaf);
            assert!(cfg.neural_opp_pass);
            assert!(cfg.v10_moon_and_pass_fixes);
            assert!(cfg.dd_clean_prior);
            assert!(cfg.full_neural_opp_rollout);
        }
    }

    #[test]
    fn leaf_diagnostics_count_first_queries_and_proof_matches() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let st = sweep_witness_state();
        let v = st.view_for(0);
        assert!(exact_sweep_settlement(&v).is_some());

        let first = Arc::new(AtomicU64::new(0));
        let proved = Arc::new(AtomicU64::new(0));
        let mut cfg = PimcConfig::fast();
        cfg.neural_rollout_policy = false;
        cfg.neural_value_leaf_trick = Some(8);
        cfg.neural_value_leaf_blend = 0.35;
        assert!(!cfg.neural_value_exact_sweep);
        let bot = GrandmasterBot::new("diag", HeuristicWeights::default(), cfg)
            .with_leaf_diagnostics(first.clone(), proved.clone());
        // Diagnostics compute the proof for counting but do not override output.
        let _ = bot.rollout_move(&st, 0, Card::parse("AS").unwrap(), 0);
        assert_eq!(first.load(Ordering::Relaxed), 0);
        assert_eq!(proved.load(Ordering::Relaxed), 0);
        let net = Arc::new(PlayPolicyValueNet::load(include_bytes!("../../models/play.ihbn")).unwrap());
        let bot = bot.with_play_net(net.clone());
        let diagnostic_value = bot.rollout_move(&st, 0, Card::parse("AS").unwrap(), 0);
        assert_eq!(first.load(Ordering::Relaxed), 1);
        assert_eq!(proved.load(Ordering::Relaxed), 1);
        let reference = GrandmasterBot::new("reference", HeuristicWeights::default(), bot.cfg.clone())
            .with_play_net(net);
        assert_eq!(diagnostic_value, reference.rollout_move(&st, 0, Card::parse("AS").unwrap(), 0));
        let (a, b) = bot.leaf_diagnostics().unwrap();
        assert!(Arc::ptr_eq(a, &first) && Arc::ptr_eq(b, &proved));

        // No default-profile proof work: without flag or counters the query is skipped.
        let plain = GrandmasterBot::new("plain", HeuristicWeights::default(), PimcConfig::fast());
        assert!(plain.leaf_diagnostics().is_none());
    }

    #[test]
    fn bug7_prescreen_deadline_expands_equivalents_and_applies_tiebreak() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut found_view = None;
        for seed in 0..200u64 {
            let mut rng = SmallRng::seed_from_u64(0xB067 + seed);
            let mut s = HandState::new(Deal::random(&mut rng), PassDirection::Hold, [0; 4], 100);
            while s.trick_idx < 6 && !s.is_finished() {
                let mv = s.legal_moves_for_current().first().unwrap();
                s.play_card(mv);
            }
            if s.is_finished() || s.trick_len != 0 {
                continue;
            }
            let v = s.view_for(s.current_player());
            let legal = v.legal_moves();
            let blockers = GrandmasterBot::root_equivalence_blockers(&v);
            let pruned = prune_equivalent_moves(legal, blockers);
            if v.hand_sizes.iter().sum::<u8>() >= 21
                && v.remaining_points_in_deck() > 0
                && pruned.len() > 4
                && legal.len() > pruned.len()
            {
                found_view = Some((v, legal, blockers));
                break;
            }
        }
        let (v, legal, blockers) = found_view.expect("expected 7-trick state with equivalent moves");

        let mut cfg = PimcConfig::fast();
        cfg.endgame_exact_cards = 28;
        cfg.endgame_worlds = 8;
        cfg.dd_partial_and_shrink = true;
        cfg.neural_rollout_policy = false;
        cfg.neural_opp_rollout = false;
        let bot = GrandmasterBot::new("bug7", HeuristicWeights::default(), cfg);

        let calls = AtomicUsize::new(0);
        let evals = bot.evaluate_plays_with_deadline(&v, true, || {
            calls.fetch_add(1, Ordering::Relaxed) >= 5
        });

        assert_eq!(evals.len(), legal.len() as usize, "must expand all legal moves");
        assert!(
            evals[0].reason.contains("DD deadline (pre-screen rollout"),
            "unexpected reason: {}",
            evals[0].reason
        );
        for c in legal.iter() {
            assert!(
                evals.iter().any(|m| m.card == c && m.score.is_finite()),
                "missing legal card {c:?}"
            );
        }

        let (_, priors) = bot.rollout_bot.root_priors(&v);
        for (i, a) in evals.iter().enumerate() {
            let rep_a = equivalent_representative(a.card, legal, blockers);
            for b in evals.iter().skip(i + 1) {
                let rep_b = equivalent_representative(b.card, legal, blockers);
                if rep_a == rep_b {
                    assert!(
                        a.score > b.score
                            || (a.score == b.score
                                && priors[a.card.index()].0 >= priors[b.card.index()].0),
                        "equivalent moves {:?} and {:?} out of heuristic tie-break order",
                        a.card,
                        b.card
                    );
                }
            }
        }
    }

    #[test]
    fn dd_partial_and_shrink_retains_partial_parallel_block() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut rng = SmallRng::seed_from_u64(0xDD04);
        let mut found = None;
        for _ in 0..100 {
            let mut s = HandState::new(Deal::random(&mut rng), PassDirection::Hold, [0; 4], 100);
            while s.trick_idx < 11 && !s.is_finished() {
                let mv = s.legal_moves_for_current().first().unwrap();
                s.play_card(mv);
            }
            if s.is_finished() || s.trick_len != 0 {
                continue;
            }
            let v = s.view_for(s.current_player());
            if v.remaining_points_in_deck() == 0 {
                continue;
            }
            let legal = v.legal_moves();
            let blockers = GrandmasterBot::root_equivalence_blockers(&v);
            if prune_equivalent_moves(legal, blockers).len() == 2 {
                let bot_probe = GrandmasterBot::new(
                    "probe",
                    HeuristicWeights::default(),
                    PimcConfig::fast(),
                );
                let mut drng = bot_probe.decision_rng_for_view(&v);
                let raw = bot_probe.sample_worlds_for_view(&v, 16, &mut drng);
                if deduplicate_worlds(raw).len() >= 8 {
                    found = Some(v);
                    break;
                }
            }
        }
        let v = found.expect("expected 2-trick state with 2 pruned moves and >=8 unique worlds");

        let mut cfg = PimcConfig::fast();
        cfg.endgame_exact_cards = 20;
        cfg.endgame_worlds = 16;
        cfg.parallel_worlds = true;
        cfg.dd_partial_and_shrink = true;
        let bot_retain = GrandmasterBot::new("retain", HeuristicWeights::default(), cfg.clone());
        let calls = AtomicUsize::new(0);
        // 1 pre-loop check + 9 checks in the 4-world block (3 checks/world for 2 pruned moves):
        // guarantees 1..=3 worlds complete and at least 1 aborts under any thread interleaving.
        let evals = bot_retain.evaluate_plays_with_deadline(&v, true, || {
            calls.fetch_add(1, Ordering::Relaxed) >= 10
        });
        assert_eq!(evals.len(), v.legal_moves().len() as usize);
        assert!(
            !evals[0].reason.contains("DD deadline (0 complete blocks)"),
            "expected partial parallel block to retain completed worlds, got: {}",
            evals[0].reason
        );
        assert!(
            (1..=3).any(|k| evals[0].reason.contains(&format!("({k}/{k}u, "))),
            "expected 1..=3 retained unique worlds in reason, got: {}",
            evals[0].reason
        );

        cfg.dd_partial_and_shrink = false;
        let bot_discard = GrandmasterBot::new("discard", HeuristicWeights::default(), cfg);
        let calls_discard = AtomicUsize::new(0);
        let fb = bot_discard.evaluate_plays_with_deadline(&v, true, || {
            calls_discard.fetch_add(1, Ordering::Relaxed) >= 10
        });
        assert!(
            fb[0].reason.contains("DD deadline (0 complete blocks)"),
            "expected discard when dd_partial_and_shrink=false, got: {}",
            fb[0].reason
        );
    }

    #[test]
    fn v13_defaults_and_clock_guardrails_tiers() {
        // Verified defaults preserve v12's 0.85 Root Transformer prior (4.0 rejected by 128-fam 4xGM gate).
        for cfg in [
            PimcConfig::fast(),
            PimcConfig::standard(),
            PimcConfig::deep(),
            PimcConfig::ultra(),
        ] {
            assert_eq!(cfg.root_transformer_prior_blend, 0.85);
            assert!(!cfg.root_transformer_prior_non_diluting);
        }

        // Tier 1 (>= 120s): keeps full GM search depth, sets 600ms soft play ceiling.
        let mut t1 = GrandmasterBot::new("t1", HeuristicWeights::default(), PimcConfig::ultra());
        t1.apply_clock_guardrails(180_000);
        assert_eq!(t1.play_budget_ms, Some(600));
        assert_eq!(t1.cfg.play_worlds, 240);
        assert!(t1.cfg.alpha_mu);

        // Tier 2 (60..120s): caps play_worlds <= 144, play_budget_ms <= 250, dd_budget_ms <= 108.
        let mut t2 = GrandmasterBot::new("t2", HeuristicWeights::default(), PimcConfig::ultra());
        t2.apply_clock_guardrails(90_000);
        assert_eq!(t2.play_budget_ms, Some(250));
        assert_eq!(t2.dd_budget_ms, Some(108));
        assert_eq!(t2.cfg.play_worlds, 144);
        assert!(t2.cfg.alpha_mu);

        // Tier 3 (25..60s): disables alpha_mu, caps play/endgame/pass worlds & budgets.
        let mut t3 = GrandmasterBot::new("t3", HeuristicWeights::default(), PimcConfig::ultra());
        t3.apply_clock_guardrails(40_000);
        assert!(!t3.cfg.alpha_mu && !t3.cfg.alpha_mu_v2);
        assert_eq!(t3.cfg.play_worlds, 96);
        assert_eq!(t3.cfg.endgame_worlds, 48);
        assert_eq!(t3.cfg.pass_worlds, 90);
        assert_eq!(t3.play_budget_ms, Some(100));
        assert_eq!(t3.dd_budget_ms, Some(60));

        // Tier 4 (< 25s): emergency fast clock mode so live matches never flag on time.
        let mut t4 = GrandmasterBot::new("t4", HeuristicWeights::default(), PimcConfig::ultra());
        t4.apply_clock_guardrails(10_000);
        assert!(!t4.cfg.alpha_mu && !t4.cfg.alpha_mu_v2);
        assert_eq!(t4.cfg.play_worlds, 32);
        assert_eq!(t4.cfg.endgame_worlds, 24);
        assert_eq!(t4.cfg.pass_worlds, 42);
        assert_eq!(t4.cfg.pass_top_k, 6);
        assert_eq!(t4.play_budget_ms, Some(40));
        assert_eq!(t4.dd_budget_ms, Some(30));

        // Monotonic tightening: already-stricter budget is never relaxed.
        let mut tight = GrandmasterBot::new("tight", HeuristicWeights::default(), PimcConfig::standard());
        tight.set_play_budget_ms(Some(50));
        tight.apply_clock_guardrails(180_000);
        assert_eq!(tight.play_budget_ms, Some(50));

        // Offline determinism: play_budget_ms == None yields identical results across calls.
        let mut rng = SmallRng::seed_from_u64(0x1313);
        let st = HandState::new(Deal::random(&mut rng), PassDirection::Hold, [0; 4], 75);
        let v = st.view_for(st.current_player());
        let bot = GrandmasterBot::new("det", HeuristicWeights::default(), PimcConfig::fast());
        assert_eq!(bot.play_budget_ms, None);
        let e1 = bot.explain_play(&v);
        let e2 = bot.explain_play(&v);
        assert_eq!(e1.len(), e2.len());
        for (a, b) in e1.iter().zip(e2.iter()) {
            assert_eq!(a.card, b.card);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }

    #[test]
    fn eq_class_log_prior_no_ln_k_penalty() {
        use crate::core::card::{Rank, Suit};
        let c4 = Card::new(Suit::Clubs, Rank::Four);
        let c5 = Card::new(Suit::Clubs, Rank::Five);
        let c6 = Card::new(Suit::Clubs, Rank::Six);
        let d2 = Card::new(Suit::Diamonds, Rank::Two);
        let mut legal = CardSet::EMPTY;
        for c in [c4, c5, c6, d2] {
            legal.insert(c);
        }
        // No blockers between 4♣, 5♣, 6♣ -> single equivalence class of size 3; 2♦ is singleton.
        let blockers = CardSet::EMPTY;
        let mut probs = [0.0f32; 52];
        // Split 0.60 across the 3 equivalent clubs (0.20 each) vs 0.40 on singleton 2♦.
        probs[c4.index()] = 0.20;
        probs[c5.index()] = 0.20;
        probs[c6.index()] = 0.20;
        probs[d2.index()] = 0.40;

        let (lp, eq_prob) = eq_class_log_prior(&probs, legal, blockers);
        let rep_c = equivalent_representative(c4, legal, blockers);
        assert!((eq_prob[rep_c.index()] - 0.60).abs() < 1e-6);
        assert!((eq_prob[d2.index()] - 0.40).abs() < 1e-6);
        // The 3-card club run must have log-prior 0.0 (highest class), beating singleton 2♦!
        assert!((lp[c4.index()] as f64).abs() < 1e-6);
        assert!((lp[c5.index()] as f64).abs() < 1e-6);
        assert!((lp[c6.index()] as f64).abs() < 1e-6);
        assert!(
            ((lp[d2.index()] as f64) - (0.40f64 / 0.60f64).ln()).abs() < 1e-5,
            "unexpected singleton log prior: {}",
            lp[d2.index()]
        );
    }

    #[test]
    fn masked_moon_class_probs_blocks_ineligible_seats() {
        // Two different seats have already scored hearts -> nobody is moon-eligible.
        let ctx = crate::bots::nnue::OutcomeContext::new(
            [2, 3, 0, 0],
            None,
            0,
            false,
            [true; 4],
            false,
        );
        let logits = [0.0f32, 10.0, 12.0, 11.0, 9.0];
        let probs = masked_moon_class_probs(&logits, &ctx);
        assert!((probs[0] - 1.0).abs() < 1e-12);
        for rel in 0..4 {
            assert_eq!(probs[1 + rel], 0.0, "ineligible seat {rel} leaked moon prob");
        }

        // Only relative seat 2 has scored -> only class 0 (normal) and class 3 (rel=2) allowed.
        let ctx2 = crate::bots::nnue::OutcomeContext::new(
            [0, 0, 8, 0],
            None,
            0,
            false,
            [true; 4],
            false,
        );
        let probs2 = masked_moon_class_probs(&[1.0f32, 20.0, 20.0, 1.0, 20.0], &ctx2);
        assert_eq!(probs2[1], 0.0);
        assert_eq!(probs2[2], 0.0);
        assert_eq!(probs2[4], 0.0);
        assert!((probs2[0] - 0.5).abs() < 1e-6);
        assert!((probs2[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn eb_variance_gate_smooth_transition() {
        assert_eq!(eb_variance_gate(0.0, 1.0), 1.0);
        let at_half = eb_variance_gate(1.5, 1.0);
        assert!((at_half - 0.5).abs() < 1e-12, "at z=1.5 gate should be 0.5, got {at_half}");
        let decisive = eb_variance_gate(6.0, 1.0); // z=6 -> 1 / (1 + 4^4) = 1/257
        assert!(decisive < 0.005, "expected decisive gap to gate near 0, got {decisive}");
        assert_eq!(eb_variance_gate(0.5, 0.0), 0.0);
    }

    #[test]
    fn apply_clock_budget_scale_up_and_guardrail_tiers() {
        // 1. gm-ultra with abundant clock (360s, 13 cards, 0-0-0-0 to 75):
        //    rem_hands = ceil(75/13.5)=6, rem_dec = 5*9 + 13*0.72 = 54.36 -> per_dec = 315_000/54.36 = 5794ms -> clock-high
        let mut ultra_high =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        let tier = ultra_high.apply_clock_budget(360_000, [0, 0, 0, 0], 75, 13);
        assert_eq!(tier, "clock-high");
        assert_eq!(ultra_high.cfg.play_worlds, 480);
        assert_eq!(ultra_high.play_budget_ms, Some(1_600));
        assert_eq!(ultra_high.cfg.endgame_worlds, 160);
        assert_eq!(ultra_high.cfg.endgame_exact_cards, 24);
        assert_eq!(ultra_high.dd_budget_ms, Some(650));
        assert_eq!(ultra_high.cfg.endgame_node_limit, 1_600_000);
        assert_eq!(ultra_high.cfg.pass_worlds, 564);
        assert_eq!(ultra_high.cfg.pass_top_k, 22);
        assert!(ultra_high.cfg.alpha_mu && ultra_high.cfg.alpha_mu_v2);

        // 2. gm-ultra at 7 cards with >= 240s unlocks 7-trick (28-card) exact DD @ 900ms / 2.5M nodes.
        let mut ultra_dd7 =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        let tier_dd7 = ultra_dd7.apply_clock_budget(260_000, [20, 15, 10, 5], 75, 7);
        assert_eq!(tier_dd7, "clock-high-dd7");
        assert_eq!(ultra_dd7.cfg.endgame_exact_cards, 28);
        assert_eq!(ultra_dd7.dd_budget_ms, Some(900));
        assert_eq!(ultra_dd7.cfg.endgame_node_limit, 2_500_000);

        // 3. gm-ultra with 230s at 7 cards stays at 6-trick DD24 (240s gate for DD28).
        let mut ultra_dd6 =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        let tier_dd6 = ultra_dd6.apply_clock_budget(230_000, [20, 15, 10, 5], 75, 7);
        assert_eq!(tier_dd6, "clock-high");
        assert_eq!(ultra_dd6.cfg.endgame_exact_cards, 24);
        assert_eq!(ultra_dd6.dd_budget_ms, Some(650));

        // 4. gm-ultra medium-high clock (170s, 0-0-0-0 to 100 -> rem_hands=8, rem_dec=72.36 -> per_dec=1727ms,
        //    time < 220s -> clock-med).
        let mut ultra_med =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        let tier_med = ultra_med.apply_clock_budget(170_000, [0, 0, 0, 0], 100, 13);
        assert_eq!(tier_med, "clock-med");
        assert_eq!(ultra_med.cfg.play_worlds, 360);
        assert_eq!(ultra_med.play_budget_ms, Some(900));
        assert_eq!(ultra_med.cfg.endgame_worlds, 120);
        assert_eq!(ultra_med.cfg.endgame_exact_cards, 24);
        assert_eq!(ultra_med.dd_budget_ms, Some(350));
        assert_eq!(ultra_med.cfg.pass_worlds, 420);
        assert_eq!(ultra_med.cfg.pass_top_k, 18);
        assert!(ultra_med.cfg.alpha_mu_v2);

        // 5. Score-aware pacing: at 160s remaining in a 14-hand marathon (0-0-0-0 to 200 -> rem_hands=14,
        //    rem_dec=126.36 -> per_dec=910ms -> med; at 155s -> per_dec=870ms < 900ms -> clock-normal!).
        let mut ultra_pace =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        let tier_pace = ultra_pace.apply_clock_budget(155_000, [0, 0, 0, 0], 200, 13);
        assert_eq!(tier_pace, "clock-normal");
        assert_eq!(ultra_pace.cfg.play_worlds, 240);
        assert_eq!(ultra_pace.play_budget_ms, Some(600));

        // 6. Low clock anti-flag guardrails still engage cleanly.
        let mut ultra_low =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra());
        assert_eq!(
            ultra_low.apply_clock_budget(20_000, [0, 0, 0, 0], 75, 13),
            "clock-critical"
        );
        assert!(!ultra_low.cfg.alpha_mu && !ultra_low.cfg.alpha_mu_v2);
        assert_eq!(ultra_low.cfg.play_worlds, 32);
        assert_eq!(ultra_low.play_budget_ms, Some(40));
        assert_eq!(ultra_low.dd_budget_ms, Some(30));

        // 7. Non-gm-ultra tier NEVER scales up even with 400s remaining.
        let mut std_bot =
            GrandmasterBot::new("gm", HeuristicWeights::default(), PimcConfig::standard());
        let std_tier = std_bot.apply_clock_budget(400_000, [0, 0, 0, 0], 75, 7);
        assert_eq!(std_tier, "clock-normal");
        assert_eq!(std_bot.cfg.play_worlds, 96);
        assert_eq!(std_bot.cfg.endgame_exact_cards, 20);
        assert_eq!(std_bot.play_budget_ms, Some(600));
    }

    #[test]
    fn opp_human_gating_and_focal_isolation() {
        let mut rng = SmallRng::seed_from_u64(0xCAFE_1234);
        let mut st = HandState::new(Deal::random(&mut rng), PassDirection::Hold, [0; 4], 75);
        let play_bytes = crate::bots::nnue::tests::build_synthetic_v4_student_ihbn(
            7703,
            crate::ml::obs::ModelRules::PlayOk75Pairwise,
            64,
            32,
            64,
            64,
            32,
            32,
            false,
            true,
        );
        let hnet = Arc::new(
            crate::bots::nnue::PlayPolicyValueNet::from_ihbn_bytes(&play_bytes)
                .expect("synthetic play net"),
        );

        let mut bot =
            GrandmasterBot::new("gm-ultra", HeuristicWeights::default(), PimcConfig::ultra())
                .with_opp_human_play(hnet);
        // Default opp_human_blend == 0.0 -> never triggers for anyone.
        assert_eq!(bot.cfg.opp_human_blend, 0.0);
        assert!(!bot.should_use_opp_human(&st, 1, 0, 0, false));
        assert!(!bot.should_use_opp_human(&st, 1, 0, 0, true));

        // With blend == 1.0: focal seat `my == 0` NEVER uses opp_human_play; opponents ALWAYS do.
        bot.cfg.opp_human_blend = 1.0;
        assert!(!bot.should_use_opp_human(&st, 0, 0, 0, false));
        assert!(!bot.should_use_opp_human(&st, 0, 0, 0, true));
        assert!(bot.should_use_opp_human(&st, 1, 0, 0, false));
        assert!(bot.should_use_opp_human(&st, 2, 0, 7, false));

        // With blend == 0.5: deterministic & near 50% across worlds.
        bot.cfg.opp_human_blend = 0.5;
        let mut hits = 0usize;
        for w in 0..200 {
            let a = bot.should_use_opp_human(&st, 1, 0, w, false);
            let b = bot.should_use_opp_human(&st, 1, 0, w, false);
            assert_eq!(a, b, "should_use_opp_human must be deterministic");
            if a {
                hits += 1;
            }
        }
        assert!(
            (70..=130).contains(&hits),
            "0.5 blend should trigger ~100/200 times, got {hits}"
        );

        // With opp_human_moon_only == true:
        bot.cfg.opp_human_blend = 1.0;
        bot.cfg.opp_human_moon_only = true;
        // 0-0-0-0 on trick 0 (no moon threat yet) -> must NOT trigger!
        assert!(!bot.should_use_opp_human(&st, 1, 0, 0, false));
        // Focal seat `my == 0` shooting (10-0-0-0) -> must NOT trigger (not an opponent moon threat)!
        st.hand_points = [10, 0, 0, 0];
        assert!(!bot.should_use_opp_human(&st, 1, 0, 0, false));
        // Opponent seat 2 threatening moon (0-0-10-0) -> MUST trigger for opponent seats!
        st.hand_points = [0, 0, 10, 0];
        assert!(bot.should_use_opp_human(&st, 1, 0, 0, false));
        assert!(!bot.should_use_opp_human(&st, 0, 0, 0, false));
        // co_def_realistic == true -> MUST trigger for opponent seats!
        st.hand_points = [0, 0, 0, 0];
        assert!(bot.should_use_opp_human(&st, 1, 0, 0, true));
        // Broken moon (2 scorers: 10 and 2) -> must NOT trigger when co_def_realistic == false.
        st.hand_points = [2, 0, 10, 0];
        assert!(!bot.should_use_opp_human(&st, 1, 0, 0, false));
    }
}
