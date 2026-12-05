//! Neon Top-K RootTF+PIMC Pass Search (`v13/topk-pass-search`).
//!
//! Combines three orthogonal signals on paired Common-Random-Number (CRN) worlds
//! with exact 1/3 Q♠ stratification:
//! 1. **PassV4 Prior (`PassRankerNet`, 24 µs)**: scores all 286 legal 3-card passes
//!    in calibrated PlayOK75 WTA logit units (`ΔU ≈ 7.5 · Δlogit` from `pass_temp = 0.075`),
//!    proposes the top-K candidates, and supplies an Empirical-Bayes precision prior
//!    (`prior_pseudo_worlds`) that eliminates Winner's Curse across every search stage.
//! 2. **Rao-Blackwellized Root Transformer Post-Pass Evaluation (`V4TransformerNet`)**:
//!    when `root_transformer` is attached, evaluates each candidate's post-pass 13-card
//!    hand across CRN received-card worlds at seat 0's first post-pass turn (Trick 0 or
//!    Trick 1), analytically marginalizing out all 36 unseen opponent cards and rollout
//!    play variance via the 144-component + 4-moon + `utility_res_net` value head.
//! 3. **CRN Neural Play Rollouts (`PlayPolicyValueNet` + Exact DD leaves)**:
//!    evaluates surviving candidates on identical opponent deals & opponent passes with
//!    exact `PlayOk75` / `CardGamesIo100` terminal settlement, explicit moon-shoot &
//!    moon-concession accounting, and optional fast `PlayNet` Trick-0 value control variate.

use crate::bots::nnue::UtilityExpectationCache;
use crate::core::game::PassView;
use crate::core::{
    Bot, Card, CardSet, Deal, HandState, MatchObjective, POINTS_BITS, PassDirection, PassEval,
    hand_outcome_utility_with_rules, score_hand, scored_points_with_rules,
};
use crate::ml::obs::CanonicalObs;
use crate::search::endgame::{EndgameState, with_thread_local_solver};
use crate::search::pimc::{
    GrandmasterBot, cardset_to_triple, descending_score_then_prior, eval_neural_value_utility,
    exact_sweep_settlement_state, mean_unweighted, paired_se_unweighted, rollout_observation,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
#[cfg(feature = "native")]
use rayon::prelude::*;

/// Configuration for Neon Top-K RootTF+PIMC Pass Search.
#[derive(Clone, Debug)]
pub struct PassSearchConfig {
    /// Enable Top-K RootTF+PIMC Pass Search (when `false`, uses legacy MC-Passer).
    pub enabled: bool,
    /// Number of Top-K `PassV4` candidates to consider (e.g. `6` or `8`).
    pub top_k: usize,
    /// Optional heuristic safety anchors appended if not already in Top-K (`0` = pure PassV4 Top-K).
    pub heuristic_anchors: usize,
    /// Adaptive early-exit margin in `PassV4` logit units (`top1 - top2 >= skip_logit_margin`
    /// returns `PassV4` Top-1 immediately). Set to `f64::INFINITY` to always search.
    pub skip_logit_margin: f64,
    /// Total CRN rollout worlds for finalists (rounded up to multiple of 3 for 1/3 Q♠ stratification).
    pub rollout_worlds: usize,
    /// Two-stage EB-posterior racing (`true`: screen all K on `stage1_worlds`, finish top survivors
    /// on remaining worlds; `false`: flat CRN across all K candidates on all `rollout_worlds`).
    pub use_racing: bool,
    /// Fraction of `rollout_worlds` used in Stage 1 when `use_racing == true` (e.g. `0.35`).
    pub stage1_fraction: f64,
    /// Maximum survivors advancing from Stage 1 to Stage 2 when `use_racing == true` (e.g. `3` or `4`).
    pub stage2_survivors: usize,
    /// Empirical-Bayes prior strength in equivalent CRN worlds (`W_0`).
    /// `0.0` disables prior fusion; larger values shrink noisy MC differences toward `PassV4`.
    pub prior_pseudo_worlds: f64,
    /// Calibrated WTA utility points (`[0, 100]` scale) per unit of `PassV4` logit difference.
    /// Derived directly from `PassV4` training temperature `pass_temp = 0.075` -> `7.5`.
    pub prior_logit_scale: f64,
    /// Number of CRN worlds evaluated with `V4TransformerNet` (`root_transformer`) per candidate
    /// (rounded up to multiple of 3; `0` disables RootTF pass evaluation).
    pub root_tf_worlds: usize,
    /// Equivalent CRN rollout worlds per single `RootTF` evaluation (Rao-Blackwell precision multiplier).
    pub root_tf_equiv_worlds: f64,
    /// Trick index (`0`, `1`, or `2`) at which `RootTF` evaluates the post-pass `PlayerView`.
    pub root_tf_trick: u8,
    /// Diamond-Funnel mode: when `true` and `use_racing == true`, run fast Stage-1 CRN rollouts
    /// on all `K` candidates first, then concentrate deep `RootTF` + Stage-2 CRN rollouts on the
    /// surviving finalists (enables 2-3x more `RootTF` worlds per finalist at lower latency!).
    pub root_tf_on_finalists: bool,
    /// Optional blend weight `[0.0, 1.0]` for fast `PlayNet` Trick-0 value control variate
    /// inside each rollout world (works even without `root_transformer`).
    pub t0_play_value_blend: f64,
    /// Percentage (`0..=100`) of simulated opponents passing with `PassV4` (remainder use heuristic ensemble).
    pub opp_neural_pass_pct: u8,
    /// Softmax temperature for neural opponent passes (`0.0` = deterministic argmax).
    pub opp_neural_pass_temp: f64,
    /// Explicit moon-concession risk aversion bonus/penalty (0.0 = exact WTA utility only).
    pub conc_moon_penalty: f64,
}

impl Default for PassSearchConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl PassSearchConfig {
    /// Disabled (preserves exact legacy v12 MC-Passer behavior).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            top_k: 8,
            heuristic_anchors: 2,
            skip_logit_margin: f64::INFINITY,
            rollout_worlds: 120,
            use_racing: true,
            stage1_fraction: 0.35,
            stage2_survivors: 4,
            prior_pseudo_worlds: 45.0,
            prior_logit_scale: 7.5,
            root_tf_worlds: 0,
            root_tf_equiv_worlds: 6.0,
            root_tf_trick: 1,
            root_tf_on_finalists: true,
            t0_play_value_blend: 0.0,
            opp_neural_pass_pct: 67,
            opp_neural_pass_temp: 0.0,
            conc_moon_penalty: 0.0,
        }
    }

    /// Standard single-core / `gm` preset (v3-B: Exact v12 5+5 Shortlist + 3-Stage CRN + Finalist-Only Trick-0 RootTF).
    pub fn standard() -> Self {
        Self {
            enabled: true,
            top_k: 5,
            heuristic_anchors: 5,
            skip_logit_margin: f64::INFINITY,
            rollout_worlds: 141,
            use_racing: true,
            stage1_fraction: 0.21,
            stage2_survivors: 3,
            prior_pseudo_worlds: 0.0,
            prior_logit_scale: 7.5,
            root_tf_worlds: 30,
            root_tf_equiv_worlds: 3.0,
            root_tf_trick: 0,
            root_tf_on_finalists: true,
            t0_play_value_blend: 0.0,
            opp_neural_pass_pct: 50,
            opp_neural_pass_temp: 0.0,
            conc_moon_penalty: 0.0,
        }
    }

    /// Multi-core `gm-ultra` preset (~125 ms p50 / 139 ms p95 on 8 cores: v3-B Finalist-Only Trick-0 RootTF).
    pub fn ultra() -> Self {
        Self {
            enabled: true,
            top_k: 5,
            heuristic_anchors: 5,
            skip_logit_margin: f64::INFINITY,
            rollout_worlds: 141,
            use_racing: true,
            stage1_fraction: 0.21,
            stage2_survivors: 3,
            prior_pseudo_worlds: 0.0,
            prior_logit_scale: 7.5,
            root_tf_worlds: 30,
            root_tf_equiv_worlds: 3.0,
            root_tf_trick: 0,
            root_tf_on_finalists: true,
            t0_play_value_blend: 0.0,
            opp_neural_pass_pct: 50,
            opp_neural_pass_temp: 0.0,
            conc_moon_penalty: 0.0,
        }
    }
}

/// One candidate 3-card pass in the Top-K shortlist.
#[derive(Clone, Copy, Debug)]
pub struct PassCandidate {
    pub triple: [Card; 3],
    pub mask: CardSet,
    /// Calibrated `PassV4` logit (or heuristic score if `pass_net` is absent).
    pub prior_logit: f64,
    pub tag: &'static str,
}

/// Per-world rollout outcome with explicit moon accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassWorldOutcome {
    /// Final blended WTA/Pairwise utility for hero (`[0, 100]` or `[0, 50]`).
    pub utility: f64,
    /// Observed scored points if rollout reached terminal settlement (not DD leaf).
    pub scored_pts: Option<f64>,
    /// True if hero shot the moon in this world.
    pub own_moon: bool,
    /// True if an opponent shot the moon in this world.
    pub conc_moon: bool,
}

/// Per-world Root Transformer post-pass evaluation outcome.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootTfWorldOutcome {
    /// Expected WTA/Pairwise utility for hero (`[0, 100]` or `[0, 50]`).
    pub utility: f64,
    /// Predicted self-moon probability `[0, 1]` from `value_logits[1]`.
    pub own_moon_prob: f64,
    /// Predicted opponent-moon probability `[0, 1]` from `sum(value_logits[2..5])`.
    pub conc_moon_prob: f64,
}

#[inline]
pub(crate) fn round_up_3(n: usize) -> usize {
    ((n + 2) / 3) * 3
}

#[inline]
fn utility_scale(objective: MatchObjective) -> f64 {
    match objective {
        MatchObjective::PlayOkPairwise => 50.0,
        MatchObjective::WinnerTakeAll | MatchObjective::PlayOkSharedFirst => 100.0,
    }
}

#[inline]
fn pass_ev_scale(objective: MatchObjective) -> f64 {
    if objective == MatchObjective::PlayOkPairwise {
        0.5
    } else {
        1.0
    }
}

/// Sample `count` paired CRN opponent deals + realistic opponent passes.
/// Every candidate pass is evaluated on these EXACT SAME `(Deal, [[Card; 3]; 4])` tuples.
/// When hero does not hold `Q♠`, stratifies `Q♠` exactly 1/3 across the 3 opponents in
/// randomized blocks of 3 worlds.
pub(crate) fn sample_crn_pass_worlds(
    bot: &GrandmasterBot,
    view: PassView,
    count: usize,
    base_world_idx: usize,
    opp_neural_pct: u8,
    opp_neural_temp: f64,
    rng: &mut SmallRng,
) -> Vec<(Deal, [[Card; 3]; 4])> {
    let PassView { seat, hand, .. } = view;
    let opps = [(seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3];
    let we_have_qs = hand.has_qs();

    let mut deals = Vec::with_capacity(count);
    let mut opp_seeds = Vec::with_capacity(count);
    let need_opp_seed = opp_neural_temp > 1e-6;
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
            opp_seeds.push(if need_opp_seed { rng.r#gen::<u64>() } else { 0 });
        }
    } else {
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
            opp_seeds.push(if need_opp_seed { rng.r#gen::<u64>() } else { 0 });
        }
    }

    let pct = usize::from(opp_neural_pct.min(100));
    let compute_opp_passes = |(k, (deal, w_seed)): (usize, (Deal, u64))| -> (Deal, [[Card; 3]; 4]) {
        let w_idx = base_world_idx + k;
        let mut opp_passes = [[Card::TWO_CLUBS; 3]; 4];
        for (o_idx, &opp) in opps.iter().enumerate() {
            let use_neural = if bot.pass_net.is_none() || pct == 0 {
                false
            } else if pct >= 100 {
                true
            } else if pct == 50 {
                (w_idx + opp) & 1 == 0
            } else {
                let bucket = ((w_idx * 3 + o_idx) * 37 + 13) % 100;
                bucket < pct
            };
            opp_passes[opp] = if use_neural {
                choose_neural_opp_pass(
                    bot,
                    opp,
                    deal.hands[opp],
                    view,
                    opp_neural_temp,
                    w_seed.wrapping_add((o_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
                .unwrap_or_else(|| {
                    bot.opp_bots[(w_idx + opp) & 3].choose_pass_for(PassView {
                        seat: opp,
                        hand: deal.hands[opp],
                        ..view
                    })
                })
            } else {
                bot.opp_bots[(w_idx + opp) & 3].choose_pass_for(PassView {
                    seat: opp,
                    hand: deal.hands[opp],
                    ..view
                })
            };
        }
        (deal, opp_passes)
    };

    let pairs: Vec<(Deal, u64)> = deals.into_iter().zip(opp_seeds).collect();
    #[cfg(feature = "native")]
    if bot.cfg.parallel_worlds && count >= 12 {
        return pairs
            .into_par_iter()
            .enumerate()
            .map(compute_opp_passes)
            .collect();
    }
    pairs
        .into_iter()
        .enumerate()
        .map(compute_opp_passes)
        .collect()
}

fn choose_neural_opp_pass(
    bot: &GrandmasterBot,
    opp: usize,
    hand: CardSet,
    view: PassView,
    temp: f64,
    seed: u64,
) -> Option<[Card; 3]> {
    let net = bot.pass_net.as_ref()?;
    if view.pass_dir == PassDirection::Hold {
        return None;
    }
    let obs = CanonicalObs::from_pass_hand(
        opp,
        hand,
        view.pass_dir,
        view.match_scores,
        view.target_score,
        net.rules,
    );
    if temp <= 1e-6 {
        let s = net.score_all(&obs);
        return Some([
            Card(s.best_cards[0]),
            Card(s.best_cards[1]),
            Card(s.best_cards[2]),
        ]);
    }
    let top = net.top_k(&obs, 6);
    if top.is_empty() {
        return None;
    }
    let max_l = f64::from(top[0].1);
    let inv_t = 1.0 / temp;
    let mut weights = [0.0f64; 6];
    let mut sum = 0.0f64;
    for (i, &(_, sc)) in top.iter().enumerate() {
        let w = ((f64::from(sc) - max_l) * inv_t).clamp(-40.0, 0.0).exp();
        weights[i] = w;
        sum += w;
    }
    if sum <= 0.0 {
        let c = top[0].0;
        return Some([Card(c[0]), Card(c[1]), Card(c[2])]);
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut cut = rng.gen_range(0.0..sum);
    for (i, &(c, _)) in top.iter().enumerate() {
        cut -= weights[i];
        if cut <= 0.0 {
            return Some([Card(c[0]), Card(c[1]), Card(c[2])]);
        }
    }
    let c = top[top.len() - 1].0;
    Some([Card(c[0]), Card(c[1]), Card(c[2])])
}

/// Build the Top-K candidate pass shortlist from `PassV4` (plus optional heuristic anchors
/// and optional `extra_cand`). Also returns `Some(margin)` where `margin = top1 - top2`
/// in `PassV4` logit units when `pass_net` is attached.
pub(crate) fn build_top_k_shortlist(
    bot: &GrandmasterBot,
    view: PassView,
    cfg: &PassSearchConfig,
    extra_cand: Option<CardSet>,
) -> (Vec<PassCandidate>, Option<f64>) {
    let k_target = cfg.top_k.max(1);
    let mut shortlist: Vec<PassCandidate> = Vec::with_capacity(k_target + cfg.heuristic_anchors + 1);
    let mut top_margin: Option<f64> = None;
    let mut neural_all: Vec<(CardSet, f64)> = Vec::new();

    if let Some(net) = &bot.pass_net {
        let obs = CanonicalObs::from_pass_hand(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
            net.rules,
        );
        let scored = net.score_all_sorted(&obs);
        for (cards, score) in scored {
            let mut mask = CardSet::EMPTY;
            for &c in &cards {
                mask.insert(Card(c));
            }
            if mask.len() != 3 || !mask.difference(view.hand).is_empty() {
                continue;
            }
            let sc = f64::from(score);
            neural_all.push((mask, sc));
            if shortlist.len() < k_target && !shortlist.iter().any(|x| x.mask == mask) {
                shortlist.push(PassCandidate {
                    triple: [Card(cards[0]), Card(cards[1]), Card(cards[2])],
                    mask,
                    prior_logit: sc,
                    tag: "passv4",
                });
            }
        }
        if shortlist.len() >= 2 {
            top_margin = Some(shortlist[0].prior_logit - shortlist[1].prior_logit);
        }
    }

    let lookup_prior = |mask: CardSet, fallback: f64| -> f64 {
        if !neural_all.is_empty() {
            neural_all
                .iter()
                .find(|(m, _)| *m == mask)
                .map(|(_, s)| *s)
                .unwrap_or(f64::NEG_INFINITY)
        } else {
            fallback
        }
    };

    // Append heuristic candidates either as fallback (when pass_net absent) or as optional anchors.
    let need_heuristic = shortlist.is_empty() || cfg.heuristic_anchors > 0 || extra_cand.is_some();
    if need_heuristic {
        let archetypes = bot.rollout_bot.score_pass_archetypes_for(
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.seat,
            view.target_score,
            view.objective,
        );
        if shortlist.is_empty() {
            for target_kind in ["def", "void", "keep-qs", "endgame", "moon"] {
                if shortlist.len() >= k_target {
                    break;
                }
                if let Some((mask, kind, h_score)) = archetypes.iter().find(|(m, k, _)| {
                    *k == target_kind
                        && m.len() == 3
                        && m.difference(view.hand).is_empty()
                        && !shortlist.iter().any(|x| x.mask == *m)
                }) {
                    shortlist.push(PassCandidate {
                        triple: cardset_to_triple(*mask),
                        mask: *mask,
                        prior_logit: f64::from(*h_score),
                        tag: *kind,
                    });
                }
            }
            for (mask, kind, h_score) in &archetypes {
                if shortlist.len() >= k_target {
                    break;
                }
                if mask.len() == 3
                    && mask.difference(view.hand).is_empty()
                    && !shortlist.iter().any(|x| x.mask == *mask)
                {
                    shortlist.push(PassCandidate {
                        triple: cardset_to_triple(*mask),
                        mask: *mask,
                        prior_logit: f64::from(*h_score),
                        tag: *kind,
                    });
                }
            }
        } else if cfg.heuristic_anchors > 0 {
            let mut added = 0usize;
            // 1. Prioritize 1 representative per distinct Gen8 tactical archetype so specialized
            //    keep-qs / endgame / moon passes are never truncated behind multiple def passes.
            for target_kind in ["def", "void", "keep-qs", "endgame", "moon"] {
                if added >= cfg.heuristic_anchors {
                    break;
                }
                if let Some((mask, kind, h_score)) = archetypes.iter().find(|(m, k, _)| {
                    *k == target_kind
                        && m.len() == 3
                        && m.difference(view.hand).is_empty()
                        && !shortlist.iter().any(|x| x.mask == *m)
                }) {
                    shortlist.push(PassCandidate {
                        triple: cardset_to_triple(*mask),
                        mask: *mask,
                        prior_logit: lookup_prior(*mask, f64::from(*h_score)),
                        tag: *kind,
                    });
                    added += 1;
                }
            }
            // 2. Fill remaining heuristic anchor slots from top diversity-filtered Gen8
            //    archetypes (def#2, def#3, def#4, void#2, etc.) — preserves full defensive
            //    coverage (strict superset of v12's 5+5 shortlist when top_k>=5, anchors>=5).
            for (mask, kind, h_score) in &archetypes {
                if added >= cfg.heuristic_anchors {
                    break;
                }
                if mask.len() == 3
                    && mask.difference(view.hand).is_empty()
                    && !shortlist.iter().any(|x| x.mask == *mask)
                {
                    shortlist.push(PassCandidate {
                        triple: cardset_to_triple(*mask),
                        mask: *mask,
                        prior_logit: lookup_prior(*mask, f64::from(*h_score)),
                        tag: *kind,
                    });
                    added += 1;
                }
            }
            // 3. Guarantee the #1 Gen8 heuristic archetype is always in the union.
            if let Some((mask, kind, h_score)) = archetypes.first() {
                if mask.len() == 3
                    && mask.difference(view.hand).is_empty()
                    && !shortlist.iter().any(|x| x.mask == *mask)
                {
                    shortlist.push(PassCandidate {
                        triple: cardset_to_triple(*mask),
                        mask: *mask,
                        prior_logit: lookup_prior(*mask, f64::from(*h_score)),
                        tag: *kind,
                    });
                }
            }
        }

        if let Some(ec) = extra_cand {
            if ec.len() == 3
                && ec.difference(view.hand).is_empty()
                && !shortlist.iter().any(|x| x.mask == ec)
            {
                let h_score = archetypes
                    .iter()
                    .find(|(m, _, _)| *m == ec)
                    .map(|(_, _, s)| f64::from(*s))
                    .unwrap_or_else(|| {
                        shortlist
                            .last()
                            .map(|x| x.prior_logit - 1.0)
                            .unwrap_or(-10.0)
                    });
                shortlist.push(PassCandidate {
                    triple: cardset_to_triple(ec),
                    mask: ec,
                    prior_logit: lookup_prior(ec, h_score),
                    tag: "extra",
                });
            }
        }
    }

    (shortlist, top_margin)
}

/// Step a freshly-passed `HandState` forward using fast `play_net` (or heuristic fallback)
/// until `st.trick_idx >= target_trick && st.current_player() == seat`, or the hand finishes.
#[inline]
fn advance_to_seat_turn(
    bot: &GrandmasterBot,
    st: &mut HandState,
    seat: usize,
    w_idx: usize,
    target_trick: u8,
) {
    while !st.is_finished() {
        if st.trick_idx >= target_trick && st.current_player() == seat {
            return;
        }
        let p = st.current_player();
        let use_opp_human = p != seat && bot.should_use_opp_human(st, p, seat, w_idx, false);
        let mv = if use_opp_human {
            bot.opp_human_play_from_state(st, p).unwrap_or_else(|| {
                if bot.play_net.is_some() {
                    bot.neural_play_from_state(st, p).unwrap_or_else(|| {
                        bot.bot_for_seat(p, seat, w_idx)
                            .choose_play_from_state(st, p)
                    })
                } else {
                    bot.bot_for_seat(p, seat, w_idx)
                        .choose_play_from_state(st, p)
                }
            })
        } else if bot.play_net.is_some() {
            bot.neural_play_from_state(st, p).unwrap_or_else(|| {
                bot.bot_for_seat(p, seat, w_idx)
                    .choose_play_from_state(st, p)
            })
        } else {
            bot.bot_for_seat(p, seat, w_idx)
                .choose_play_from_state(st, p)
        };
        st.play_card(mv);
    }
}

/// Evaluate all `(candidate, world)` pairs using `V4TransformerNet` (`root_transformer`) at
/// seat 0's first post-pass turn (`target_trick` = 0 or 1).
/// Returns `[cand_idx][world_idx]` outcomes.
pub(crate) fn eval_candidates_root_tf(
    bot: &GrandmasterBot,
    view: PassView,
    cands: &[PassCandidate],
    active: &[usize],
    worlds: &[(Deal, [[Card; 3]; 4])],
    base_world_idx: usize,
    target_trick: u8,
) -> Option<Vec<Vec<RootTfWorldOutcome>>> {
    let tf = bot.root_transformer.as_ref()?;
    if worlds.is_empty() || active.is_empty() {
        return None;
    }

    // Build shared UtilityExpectationCache ONCE for this pass decision's exact match rules!
    let mut probe_st = HandState::new_with_objective(
        worlds[0].0,
        view.pass_dir,
        view.match_scores,
        view.target_score,
        view.objective,
        view.allow_moon_minus_26,
    );
    probe_st.qs_breaks_hearts = view.qs_breaks_hearts;
    let probe_pv = probe_st.view_for(view.seat);
    let cache = UtilityExpectationCache::for_view(&probe_pv);
    let scale = utility_scale(view.objective);

    let n_active = active.len();
    let n_worlds = worlds.len();
    let total_tasks = n_active * n_worlds;

    let eval_task = |task_idx: usize| -> RootTfWorldOutcome {
        let a_pos = task_idx / n_worlds;
        let local_w = task_idx % n_worlds;
        let c_idx = active[a_pos];
        let (deal, opp_passes) = &worlds[local_w];
        let w_idx = base_world_idx + local_w;

        let mut passes = *opp_passes;
        passes[view.seat] = cands[c_idx].triple;
        let mut st = HandState::new_with_objective(
            *deal,
            view.pass_dir,
            view.match_scores,
            view.target_score,
            view.objective,
            view.allow_moon_minus_26,
        );
        st.qs_breaks_hearts = view.qs_breaks_hearts;
        st.apply_passes(passes);

        advance_to_seat_turn(bot, &mut st, view.seat, w_idx, target_trick);
        let pv = st.view_for(view.seat);
        let obs = rollout_observation(&pv, tf.rules);
        let out = tf.eval_root_tl(&obs, Some(&cache), view.seat);
        let utility = f64::from(out.value_rel[0]) * scale;

        // Extract calibrated self-moon and opp-moon probabilities masked by moon_eligible().
        let ctx = crate::bots::nnue::outcome_context_from_view_precise(&pv);
        let probs = crate::search::pimc::masked_moon_class_probs(&out.value_logits[..5], &ctx);
        let own_moon_prob = probs[1];
        let conc_moon_prob = probs[2] + probs[3] + probs[4];

        RootTfWorldOutcome {
            utility,
            own_moon_prob,
            conc_moon_prob,
        }
    };

    let flat: Vec<RootTfWorldOutcome> = {
        #[cfg(feature = "native")]
        if bot.cfg.parallel_worlds && total_tasks >= 8 {
            (0..total_tasks).into_par_iter().map(eval_task).collect()
        } else {
            (0..total_tasks).map(eval_task).collect()
        }
        #[cfg(not(feature = "native"))]
        {
            (0..total_tasks).map(eval_task).collect()
        }
    };

    let mut per_active = Vec::with_capacity(n_active);
    for a_pos in 0..n_active {
        let start = a_pos * n_worlds;
        per_active.push(flat[start..start + n_worlds].to_vec());
    }
    Some(per_active)
}

/// Evaluate all `(active_candidate, world)` pairs via fast CRN neural play rollouts
/// with exact PlayOK75 / CardGames.io utility, explicit moon accounting, Trick-8 leaf,
/// 2/3-trick exact DD cutoff, and optional Trick-0 `PlayNet` control variate.
pub(crate) fn eval_candidates_rollouts(
    bot: &GrandmasterBot,
    view: PassView,
    cands: &[PassCandidate],
    active: &[usize],
    worlds: &[(Deal, [[Card; 3]; 4])],
    base_world_idx: usize,
    t0_play_value_blend: f64,
) -> Vec<Vec<PassWorldOutcome>> {
    let n_active = active.len();
    let n_worlds = worlds.len();
    if n_active == 0 || n_worlds == 0 {
        return vec![Vec::new(); n_active];
    }

    let t0_blend = t0_play_value_blend.clamp(0.0, 1.0);
    let total_tasks = n_active * n_worlds;

    let eval_task = |task_idx: usize| -> PassWorldOutcome {
        let a_pos = task_idx / n_worlds;
        let local_w = task_idx % n_worlds;
        let c_idx = active[a_pos];
        let (deal, opp_passes) = &worlds[local_w];
        let w_idx = base_world_idx + local_w;

        eval_single_rollout(
            bot,
            view,
            cands[c_idx].triple,
            *deal,
            *opp_passes,
            w_idx,
            t0_blend,
        )
    };

    let flat: Vec<PassWorldOutcome> = {
        #[cfg(feature = "native")]
        if bot.cfg.parallel_worlds && total_tasks >= 16 {
            (0..total_tasks).into_par_iter().map(eval_task).collect()
        } else {
            (0..total_tasks).map(eval_task).collect()
        }
        #[cfg(not(feature = "native"))]
        {
            (0..total_tasks).map(eval_task).collect()
        }
    };

    let mut per_active = Vec::with_capacity(n_active);
    for a_pos in 0..n_active {
        let start = a_pos * n_worlds;
        per_active.push(flat[start..start + n_worlds].to_vec());
    }
    per_active
}

fn eval_single_rollout(
    bot: &GrandmasterBot,
    view: PassView,
    triple: [Card; 3],
    deal: Deal,
    opp_passes: [[Card; 3]; 4],
    w_idx: usize,
    t0_blend: f64,
) -> PassWorldOutcome {
    let PassView {
        seat,
        pass_dir,
        match_scores,
        target_score,
        objective,
        allow_moon_minus_26,
        ..
    } = view;
    let mut passes = opp_passes;
    passes[seat] = triple;
    let mut st = HandState::new_with_objective(
        deal,
        pass_dir,
        match_scores,
        target_score,
        objective,
        allow_moon_minus_26,
    );
    st.qs_breaks_hearts = view.qs_breaks_hearts;
    st.apply_passes(passes);

    let mut t0_val: Option<f64> = None;
    let mut leaf_val: Option<f64> = None;
    let leaf_blend = bot.cfg.neural_value_leaf_blend.clamp(0.0, 1.0);

    let finish = |rollout_u: f64,
                  scored_pts: Option<f64>,
                  own_moon: bool,
                  conc_moon: bool,
                  leaf_val: Option<f64>,
                  t0_val: Option<f64>|
     -> PassWorldOutcome {
        let u_mid = match leaf_val {
            Some(v) => leaf_blend * v + (1.0 - leaf_blend) * rollout_u,
            None => rollout_u,
        };
        let u_final = match t0_val {
            Some(v0) if t0_blend > 0.0 => t0_blend * v0 + (1.0 - t0_blend) * u_mid,
            _ => u_mid,
        };
        PassWorldOutcome {
            utility: u_final,
            scored_pts,
            own_moon,
            conc_moon,
        }
    };

    while !st.is_finished() {
        // Optional fast PlayNet Trick-0 value control variate at seat 0's first turn.
        if t0_blend > 0.0
            && t0_val.is_none()
            && st.trick_idx == 0
            && st.current_player() == seat
        {
            if let Some(net) = bot.play_net.as_ref() {
                let pv = st.view_for(seat);
                t0_val = Some(eval_neural_value_utility(net, &pv, seat));
            }
        }

        if st.trick_len == 0 {
            if (st.played.0 & POINTS_BITS) == POINTS_BITS {
                break;
            }
            if bot.cfg.v10_moon_and_pass_fixes
                && bot.cfg.neural_value_exact_sweep
                && st.trick_idx >= 5
            {
                if let Some(u) = exact_sweep_settlement_state(&st) {
                    bot.count_leaf_first_query();
                    bot.count_leaf_proof_match();
                    // Check if forced sweep yields a moon for the leader.
                    let rem: u8 = 26u8.saturating_sub(st.hand_points.iter().sum());
                    let mut raw = st.hand_points;
                    raw[st.trick_leader] = raw[st.trick_leader].saturating_add(rem);
                    let (_, shooter) = score_hand(raw);
                    let own_m = shooter == Some(seat);
                    let conc_m = shooter.is_some_and(|s| s != seat);
                    return finish(u[seat] as f64, None, own_m, conc_m, None, t0_val);
                }
            }
            if bot.cfg.neural_pass_rollout
                && leaf_val.is_none()
                && leaf_blend > 0.0
                && !bot.has_active_moon_run_cfg(&st)
            {
                if let (Some(t), Some(net)) =
                    (bot.cfg.neural_value_leaf_trick, bot.play_net.as_ref())
                {
                    if st.trick_idx >= t && st.trick_idx < 11 {
                        let pv = st.view_for(st.current_player());
                        let proved = bot.leaf_exact_sweep(&pv);
                        if bot.cfg.neural_value_exact_sweep {
                            if let Some(u) = proved {
                                let rem: u8 = 26u8.saturating_sub(st.hand_points.iter().sum());
                                let mut raw = st.hand_points;
                                raw[st.trick_leader] = raw[st.trick_leader].saturating_add(rem);
                                let (_, shooter) = score_hand(raw);
                                let own_m = shooter == Some(seat);
                                let conc_m = shooter.is_some_and(|s| s != seat);
                                return finish(u[seat] as f64, None, own_m, conc_m, None, t0_val);
                            }
                        }
                        let v = eval_neural_value_utility(net, &pv, seat);
                        if leaf_blend >= 1.0 {
                            return finish(v, None, false, false, None, t0_val);
                        }
                        leaf_val = Some(v);
                    }
                }
            }
            if bot.cfg.rollout_dd3_leaf && st.trick_idx == 10 {
                let eg = EndgameState::from_hand_state(&st);
                if let Some(vals) =
                    with_thread_local_solver(2_000, |solver| solver.solve_value_fast(&eg, 2_000))
                {
                    let (own_m, conc_m) = dd_leaf_moon_flags(&st, seat, vals);
                    return finish(vals[seat] as f64, None, own_m, conc_m, leaf_val, t0_val);
                }
            }
            if st.trick_idx == 11 {
                let eg = EndgameState::from_hand_state(&st);
                if let Some(vals) =
                    with_thread_local_solver(3_000, |solver| solver.solve_value_fast(&eg, 3_000))
                {
                    let (own_m, conc_m) = dd_leaf_moon_flags(&st, seat, vals);
                    return finish(vals[seat] as f64, None, own_m, conc_m, leaf_val, t0_val);
                }
            }
        }
        let p = st.current_player();
        let (sharp_moon_alert, co_def_realistic) = if p != seat {
            GrandmasterBot::opp_moon_alert_for(&st, p, seat, bot.cfg.moon_safe_def)
        } else {
            (false, false)
        };
        let use_opp_human = bot.cfg.neural_pass_rollout
            && p != seat
            && !sharp_moon_alert
            && bot.should_use_opp_human(&st, p, seat, w_idx, co_def_realistic);
        let use_neural = bot.cfg.neural_pass_rollout
            && ((p == seat && bot.cfg.neural_rollout_policy)
                || (p != seat
                    && !sharp_moon_alert
                    && bot.cfg.neural_opp_rollout
                    && ((bot.cfg.full_neural_opp_rollout && !co_def_realistic)
                        || ((w_idx + p) & 1 == 0))));
        let mv = if use_opp_human {
            bot.opp_human_play_from_state(&st, p).unwrap_or_else(|| {
                if use_neural {
                    bot.neural_play_from_state(&st, p).unwrap_or_else(|| {
                        bot.bot_for_seat(p, seat, w_idx)
                            .choose_play_from_state(&st, p)
                    })
                } else {
                    bot.bot_for_seat(p, seat, w_idx)
                        .choose_play_from_state(&st, p)
                }
            })
        } else if use_neural {
            bot.neural_play_from_state(&st, p).unwrap_or_else(|| {
                bot.bot_for_seat(p, seat, w_idx)
                    .choose_play_from_state(&st, p)
            })
        } else if sharp_moon_alert {
            bot.opp_bots[1].choose_play_from_state(&st, p)
        } else {
            bot.bot_for_seat(p, seat, w_idx)
                .choose_play_from_state(&st, p)
        };
        st.play_card(mv);
    }

    let (scored, shooter) = scored_points_with_rules(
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
    let own_moon = shooter == Some(seat);
    let conc_moon = shooter.is_some_and(|s| s != seat);
    finish(
        u[seat] as f64,
        Some(scored[seat] as f64),
        own_moon,
        conc_moon,
        leaf_val,
        t0_val,
    )
}

/// Recover exact `(own_moon, conc_moon)` flags at an endgame DD leaf (`trick_idx == 10` or `11`).
/// Fast path returns `(false, false)` whenever `>= 2` seats have already scored or when `vals`
/// does not match any eligible shooter's moon settlement vector. Only on a live moon match does
/// it step the remaining `<= 3` tricks under exact `EndgameSolver::best_move`.
pub(crate) fn dd_leaf_moon_flags(st: &HandState, seat: usize, vals: [f32; 4]) -> (bool, bool) {
    let mut scorers = 0usize;
    let mut sole = 0usize;
    for s in 0..4 {
        if st.hand_points[s] > 0 {
            scorers += 1;
            sole = s;
        }
    }
    if scorers >= 2 {
        return (false, false);
    }
    let mut any_match = false;
    for shooter in 0..4 {
        if scorers == 1 && shooter != sole {
            continue;
        }
        let mut raw = [0u8; 4];
        raw[shooter] = 26;
        let moon_u = hand_outcome_utility_with_rules(
            st.match_scores,
            raw,
            st.target_score,
            st.objective,
            st.allow_moon_minus_26,
        );
        if (0..4).all(|p| (vals[p] - moon_u[p]).abs() < 1e-3) {
            any_match = true;
            break;
        }
    }
    if !any_match {
        return (false, false);
    }
    let mut cur = st.clone();
    let solved = with_thread_local_solver(4_000, |solver| {
        while !cur.is_finished() {
            let p = cur.current_player();
            let pv = cur.view_for(p);
            let eg = EndgameState::from_determinized(&pv, cur.hands);
            solver.reset_nodes();
            let Some((mv, _)) = solver.best_move(&eg) else {
                return false;
            };
            cur.play_card(mv);
        }
        true
    });
    if solved {
        let (_, shooter) = score_hand(cur.hand_points);
        (shooter == Some(seat), shooter.is_some_and(|s| s != seat))
    } else if scorers == 1 {
        (sole == seat, sole != seat)
    } else {
        (false, false)
    }
}

/// Paired control-variate / correlation-discounted fusion inputs for MC rollouts (`N` worlds)
/// and RootTF (`M` worlds) evaluated on overlapping CRN worlds `0..min(N, M)`.
///
/// Eliminates double-counting of shared worlds:
/// - When `M > N`: returns CV-adjusted `cv_mc` with variance-reduced `eff_n`, and `tf_means = None, adj_tf_w = 0.0`.
/// - When `0 < M <= N`: returns `mc_means`, `N`, sampling-drift-corrected `cv_tf`, and
///   correlation-discounted `adj_tf_w = tf_equiv_worlds * (1 - rho^2 * M / N).max(0.0)`.
pub(crate) fn paired_cv_fusion_inputs(
    active: &[usize],
    mc_u_vals: &[Vec<f64>],
    tf_u_vals: Option<&[Vec<f64>]>,
    tf_equiv_worlds: f64,
    num_cands: usize,
) -> (Vec<f64>, usize, Option<Vec<f64>>, f64) {
    let mc_means: Vec<f64> = (0..num_cands)
        .map(|c| mean_unweighted(&mc_u_vals[c]))
        .collect();
    let n_mc = active
        .iter()
        .map(|&c| mc_u_vals[c].len())
        .min()
        .unwrap_or(0);

    let Some(tf_vals) = tf_u_vals else {
        return (mc_means, n_mc, None, 0.0);
    };
    if tf_equiv_worlds <= 0.0 {
        return (mc_means, n_mc, None, 0.0);
    }
    let m_tf = active
        .iter()
        .map(|&c| tf_vals[c].len())
        .min()
        .unwrap_or(0);
    if m_tf == 0 {
        return (mc_means, n_mc, None, 0.0);
    }
    let tf_means_full: Vec<f64> = (0..num_cands)
        .map(|c| mean_unweighted(&tf_vals[c]))
        .collect();
    if n_mc == 0 {
        return (mc_means, 0, Some(tf_means_full), tf_equiv_worlds);
    }

    let k = n_mc.min(m_tf);
    let m_act = active.len();

    // Estimate pooled within-candidate correlation on candidate-centered contrasts (or raw when m_act == 1).
    let (rho_sq, beta, gamma) = if k >= 3 && m_act >= 1 {
        let mut world_avg_x = vec![0.0f64; k];
        let mut world_avg_y = vec![0.0f64; k];
        if m_act >= 2 {
            let inv_m = 1.0 / m_act as f64;
            for w in 0..k {
                let mut sx = 0.0;
                let mut sy = 0.0;
                for &c in active {
                    sx += mc_u_vals[c][w];
                    sy += tf_vals[c][w];
                }
                world_avg_x[w] = sx * inv_m;
                world_avg_y[w] = sy * inv_m;
            }
        }
        let mut cov = 0.0f64;
        let mut var_x = 0.0f64;
        let mut var_y = 0.0f64;
        let inv_k = 1.0 / k as f64;
        for &c in active {
            let mut mx = 0.0;
            let mut my = 0.0;
            for w in 0..k {
                mx += mc_u_vals[c][w] - world_avg_x[w];
                my += tf_vals[c][w] - world_avg_y[w];
            }
            mx *= inv_k;
            my *= inv_k;
            for w in 0..k {
                let dx = (mc_u_vals[c][w] - world_avg_x[w]) - mx;
                let dy = (tf_vals[c][w] - world_avg_y[w]) - my;
                cov += dx * dy;
                var_x += dx * dx;
                var_y += dy * dy;
            }
        }
        if cov > 0.0 && var_x > 1e-12 && var_y > 1e-12 {
            let r2 = ((cov * cov) / (var_x * var_y)).clamp(0.0, 1.0);
            let b = (cov / var_y).clamp(0.0, 1.5);
            let g = (cov / var_x).clamp(0.0, 1.5);
            (r2, b, g)
        } else {
            (0.0, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };

    if m_tf > n_mc {
        let mut cv_mc = mc_means.clone();
        for &c in active {
            let y_k = mean_unweighted(&tf_vals[c][..k]);
            cv_mc[c] = mc_means[c] - beta * (y_k - tf_means_full[c]);
        }
        let var_factor = (1.0 - rho_sq * ((m_tf - n_mc) as f64 / m_tf as f64)).clamp(0.25, 1.0);
        let eff_n = ((n_mc as f64) / var_factor).round().max(n_mc as f64) as usize;
        (cv_mc, eff_n, None, 0.0)
    } else {
        let mut cv_tf = tf_means_full.clone();
        for &c in active {
            let x_k = mean_unweighted(&mc_u_vals[c][..k]);
            cv_tf[c] = tf_means_full[c] - gamma * (x_k - mc_means[c]);
        }
        let adj_tf_w = (tf_equiv_worlds * (1.0 - rho_sq * (m_tf as f64 / n_mc as f64))).max(0.0);
        (mc_means, n_mc, Some(cv_tf), adj_tf_w)
    }
}

/// Fuse centered Rollout EV, centered RootTF EV, and centered PassV4 Prior via
/// Empirical-Bayes precision weighting over `active` candidates.
///
/// All signals are centered across `active` so global calibration offsets between
/// `PassV4`, `RootTF`, and `PlayNet` rollouts cancel out identically while preserving
/// exact within-hand candidate differences.
pub(crate) fn compute_eb_fused_scores(
    active: &[usize],
    mc_means: &[f64],
    mc_worlds: usize,
    tf_means: Option<&[f64]>,
    tf_equiv_worlds: f64,
    priors: &[f64],
    prior_pseudo_worlds: f64,
    prior_scale_wta: f64,
    conc_rates: &[f64],
    conc_moon_penalty: f64,
) -> Vec<f64> {
    let m = active.len();
    if m == 0 {
        return Vec::new();
    }
    let w_mc = mc_worlds as f64;
    let w_tf = if tf_means.is_some() && tf_equiv_worlds > 0.0 {
        tf_equiv_worlds
    } else {
        0.0
    };

    // Check whether finite priors exist for active candidates.
    let max_prior = active
        .iter()
        .map(|&c| priors[c])
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let has_prior = prior_pseudo_worlds > 0.0 && prior_scale_wta > 0.0 && max_prior.is_finite();
    let w_p = if has_prior { prior_pseudo_worlds } else { 0.0 };

    let total_w = w_mc + w_tf + w_p;
    if total_w <= 0.0 {
        return vec![0.0; m];
    }

    // Center each active signal so baseline level comes from MC/TF mean and differences fuse cleanly.
    let mc_avg = if w_mc > 0.0 {
        active.iter().map(|&c| mc_means[c]).sum::<f64>() / m as f64
    } else {
        0.0
    };
    let tf_avg = if let Some(tf) = tf_means {
        if w_tf > 0.0 {
            active.iter().map(|&c| tf[c]).sum::<f64>() / m as f64
        } else {
            0.0
        }
    } else {
        0.0
    };
    let base_level = if w_mc > 0.0 && w_tf > 0.0 {
        (w_mc * mc_avg + w_tf * tf_avg) / (w_mc + w_tf)
    } else if w_mc > 0.0 {
        mc_avg
    } else if w_tf > 0.0 {
        tf_avg
    } else {
        0.0
    };

    // Clamp relative prior logits to [-4.0, 0.0] to prevent a single extreme outlier prior
    // from dominating valid candidates.
    let prior_vals: Vec<f64> = if has_prior {
        active
            .iter()
            .map(|&c| {
                if priors[c].is_finite() {
                    (priors[c] - max_prior).clamp(-4.0, 0.0) * prior_scale_wta
                } else {
                    -4.0 * prior_scale_wta
                }
            })
            .collect()
    } else {
        vec![0.0; m]
    };
    let prior_avg = if has_prior {
        prior_vals.iter().sum::<f64>() / m as f64
    } else {
        0.0
    };

    let mut fused = Vec::with_capacity(m);
    for (i, &c) in active.iter().enumerate() {
        let mut num = 0.0;
        if w_mc > 0.0 {
            num += w_mc * (mc_means[c] - mc_avg);
        }
        if let Some(tf) = tf_means {
            if w_tf > 0.0 {
                num += w_tf * (tf[c] - tf_avg);
            }
        }
        if has_prior {
            num += w_p * (prior_vals[i] - prior_avg);
        }
        let mut score = base_level + num / total_w;
        if conc_moon_penalty > 0.0 {
            score -= conc_moon_penalty * conc_rates[c];
        }
        fused.push(score);
    }
    fused
}

/// Main entrypoint: Neon Top-K RootTF+PIMC Pass Search for `GrandmasterBot`.
pub fn evaluate_pass_topk(
    bot: &GrandmasterBot,
    view: PassView,
    cfg: &PassSearchConfig,
    extra_cand: Option<CardSet>,
) -> Vec<PassEval> {
    let PassView {
        seat,
        hand,
        pass_dir,
        match_scores,
        target_score,
        ..
    } = view;

    // Hold hand: no-op fallback (cannot pass on Hold).
    if pass_dir == PassDirection::Hold {
        return bot.rollout_bot.explain_pass_for(view);
    }

    // Build Top-K candidate shortlist from PassV4 (with optional heuristic anchors).
    let (shortlist, top_margin) = build_top_k_shortlist(bot, view, cfg, extra_cand);
    if shortlist.is_empty() {
        return bot.rollout_bot.explain_pass_for(view);
    }

    // Fast path: 1 candidate, zero search budget, or adaptive slam-dunk logit margin!
    let has_tf = bot.root_transformer.is_some() && cfg.root_tf_worlds > 0;
    let no_search_budget = cfg.rollout_worlds == 0 && !has_tf;
    let slam_dunk_skip = extra_cand.is_none()
        && bot.pass_net.is_some()
        && top_margin.is_some_and(|m| m >= cfg.skip_logit_margin);

    if shortlist.len() == 1 || no_search_budget || slam_dunk_skip {
        let reason_tag = if slam_dunk_skip {
            format!(
                "TopK-Pass [passv4-skip] (margin={:.2})",
                top_margin.unwrap_or(0.0)
            )
        } else {
            "TopK-Pass [passv4-direct]".to_string()
        };
        return shortlist
            .iter()
            .map(|c| PassEval {
                cards: c.triple,
                score: c.prior_logit,
                reason: reason_tag.clone(),
            })
            .collect();
    }

    let num_cands = shortlist.len();
    let ev_scale = pass_ev_scale(view.objective);
    let prior_scale_wta = cfg.prior_logit_scale * ev_scale;
    let priors: Vec<f64> = shortlist.iter().map(|c| c.prior_logit).collect();

    let mut rng = bot.decision_rng_for_pass(seat, hand, pass_dir, match_scores, target_score);

    // Determine 3-stage CRN world schedule (exact multiples of 3 for 1/3 Q♠ stratification).
    let total_rollout_target = if cfg.rollout_worlds > 0 {
        round_up_3(cfg.rollout_worlds.max(3))
    } else {
        0
    };
    let tf_target = if has_tf {
        round_up_3(cfg.root_tf_worlds.max(3))
    } else {
        0
    };

    let (w1, w2, w3) = if !cfg.use_racing || total_rollout_target <= 18 || num_cands <= 2 {
        (total_rollout_target, 0, 0)
    } else {
        let s1_raw = ((total_rollout_target as f64) * cfg.stage1_fraction.clamp(0.15, 0.45))
            .round() as usize;
        let w1 = round_up_3(s1_raw.max(9)).min(total_rollout_target);
        let rem1 = total_rollout_target.saturating_sub(w1);
        let w2 = if rem1 >= 9 {
            round_up_3((total_rollout_target / 3).max(12)).min(rem1)
        } else {
            rem1
        };
        let w3 = total_rollout_target.saturating_sub(w1 + w2);
        (w1, w2, w3)
    };

    let defer_tf_to_finalists =
        cfg.root_tf_on_finalists && tf_target > 0 && w1 > 0 && num_cands > 1;

    // Sample Stage 1 CRN worlds (if deferring RootTF to finalists, only sample w1 worlds now).
    let s1_count = if defer_tf_to_finalists {
        w1
    } else {
        w1.max(tf_target)
    };
    let mut all_worlds = sample_crn_pass_worlds(
        bot,
        view,
        s1_count,
        0,
        cfg.opp_neural_pass_pct,
        cfg.opp_neural_pass_temp,
        &mut rng,
    );

    let mut active: Vec<usize> = (0..num_cands).collect();
    let mut mc_u_vals: Vec<Vec<f64>> = vec![Vec::new(); num_cands];
    let mut pts_sum: Vec<Option<f64>> = vec![Some(0.0); num_cands];
    let mut own_moons: Vec<usize> = vec![0; num_cands];
    let mut conc_moons: Vec<usize> = vec![0; num_cands];
    let mut tf_means: Option<Vec<f64>> = None;
    let mut tf_u_vals: Option<Vec<Vec<f64>>> = None;
    let mut tf_own_m: Vec<f64> = vec![0.0; num_cands];
    let mut tf_conc_m: Vec<f64> = vec![0.0; num_cands];
    let mut total_mc_w = 0usize;
    let mut elim_snapshot: Vec<Option<(usize, f64)>> = vec![None; num_cands];

    // --- Optional Stage-1 RootTF (when not deferring to close finalists) ---
    if tf_target > 0 && !defer_tf_to_finalists {
        if let Some(tf_res) = eval_candidates_root_tf(
            bot,
            view,
            &shortlist,
            &active,
            &all_worlds[..tf_target],
            0,
            cfg.root_tf_trick,
        ) {
            let mut means = vec![0.0; num_cands];
            let mut u_vals = vec![Vec::new(); num_cands];
            for (a_pos, &c_idx) in active.iter().enumerate() {
                let n = tf_res[a_pos].len().max(1) as f64;
                u_vals[c_idx] = tf_res[a_pos].iter().map(|r| r.utility).collect();
                means[c_idx] = u_vals[c_idx].iter().sum::<f64>() / n;
                tf_own_m[c_idx] = tf_res[a_pos].iter().map(|r| r.own_moon_prob).sum::<f64>() / n;
                tf_conc_m[c_idx] = tf_res[a_pos].iter().map(|r| r.conc_moon_prob).sum::<f64>() / n;
            }
            tf_means = Some(means);
            tf_u_vals = Some(u_vals);
        }
    }

    let mc_means_now = |vals: &[Vec<f64>]| -> Vec<f64> {
        vals.iter().map(|v| mean_unweighted(v)).collect()
    };
    let conc_rates_now = |vals: &[Vec<f64>], cm: &[usize], tf_cm: &[f64]| -> Vec<f64> {
        (0..num_cands)
            .map(|c| {
                let n = vals[c].len();
                if n > 0 {
                    cm[c] as f64 / n as f64
                } else {
                    tf_cm[c]
                }
            })
            .collect()
    };

    let rank_active = |act: &[usize],
                       mc_u: &[Vec<f64>],
                       tf_u: Option<&[Vec<f64>]>,
                       tf_eq: f64,
                       cr: &[f64]|
     -> Vec<(usize, f64)> {
        let (mc_m, mc_w_eff, tfm_cv, tf_w_eff) =
            paired_cv_fusion_inputs(act, mc_u, tf_u, tf_eq, num_cands);
        let fused = compute_eb_fused_scores(
            act,
            &mc_m,
            mc_w_eff,
            tfm_cv.as_deref(),
            tf_w_eff,
            &priors,
            cfg.prior_pseudo_worlds,
            prior_scale_wta,
            cr,
            cfg.conc_moon_penalty,
        );
        let mut order: Vec<(usize, f64)> =
            act.iter().copied().zip(fused.iter().copied()).collect();
        order.sort_by(|&(a, sa), &(b, sb)| {
            descending_score_then_prior(sa, priors[a], sb, priors[b])
        });
        order
    };

    let run_mc_batch = |act: &[usize],
                        worlds_slice: &[(Deal, [[Card; 3]; 4])],
                        base_idx: usize,
                        mc_u: &mut [Vec<f64>],
                        pts: &mut [Option<f64>],
                        om: &mut [usize],
                        cm: &mut [usize]| {
        let res = eval_candidates_rollouts(
            bot,
            view,
            &shortlist,
            act,
            worlds_slice,
            base_idx,
            cfg.t0_play_value_blend,
        );
        for (a_pos, &c_idx) in act.iter().enumerate() {
            for r in &res[a_pos] {
                mc_u[c_idx].push(r.utility);
                pts[c_idx] = pts[c_idx].zip(r.scored_pts).map(|(s, p)| s + p);
                if r.own_moon {
                    om[c_idx] += 1;
                }
                if r.conc_moon {
                    cm[c_idx] += 1;
                }
            }
        }
    };

    // --- Stage 1 Rollouts (all K candidates) ---
    if w1 > 0 {
        run_mc_batch(
            &active,
            &all_worlds[..w1],
            0,
            &mut mc_u_vals,
            &mut pts_sum,
            &mut own_moons,
            &mut conc_moons,
        );
        total_mc_w += w1;
    }

    let tf_equiv_now = |tfm: &Option<Vec<f64>>| -> f64 {
        if tfm.is_some() {
            cfg.root_tf_equiv_worlds * (tf_target as f64)
        } else {
            0.0
        }
    };

    let cr1 = conc_rates_now(&mc_u_vals, &conc_moons, &tf_conc_m);
    let s1_order = rank_active(
        &active,
        &mc_u_vals,
        tf_u_vals.as_deref(),
        tf_equiv_now(&tf_means),
        &cr1,
    );
    active = s1_order.iter().map(|&(c, _)| c).collect();

    let mut done = active.len() <= 1 || (w2 == 0 && w3 == 0);
    if !done && active.len() >= 2 && total_mc_w >= 18 {
        let l = active[0];
        let r = active[1];
        let gap12 = s1_order[0].1 - s1_order[1].1;
        let se12 = paired_se_unweighted(&mc_u_vals[l], &mc_u_vals[r]);
        if gap12 > 0.45 * ev_scale && gap12 > 3.0 * se12.max(1e-6) {
            done = true;
        }
    }

    // Keep top 4..=6 contenders via paired-SE after Stage 1 (matching v12's safe retention).
    if !done && active.len() > 4 {
        let l = s1_order[0].0;
        let lead_sc = s1_order[0].1;
        let mut next_active = Vec::with_capacity(6);
        for (rank, &(c_idx, sc)) in s1_order.iter().enumerate() {
            if rank < 4 {
                next_active.push(c_idx);
            } else if next_active.len() < 6 {
                let gap = lead_sc - sc;
                let se = paired_se_unweighted(&mc_u_vals[l], &mc_u_vals[c_idx]);
                if gap <= 2.2 * se.max(0.05) {
                    next_active.push(c_idx);
                } else {
                    elim_snapshot[c_idx] = Some((l, sc - lead_sc));
                }
            } else {
                elim_snapshot[c_idx] = Some((l, sc - lead_sc));
            }
        }
        active = next_active;
    }

    // --- Stage 2 Rollouts (top 4..=6 contenders) ---
    if !done && w2 > 0 {
        let base = all_worlds.len();
        let need_end = total_mc_w + w2;
        if need_end > base {
            let extra = sample_crn_pass_worlds(
                bot,
                view,
                need_end - base,
                base,
                cfg.opp_neural_pass_pct,
                cfg.opp_neural_pass_temp,
                &mut rng,
            );
            all_worlds.extend(extra);
        }
        run_mc_batch(
            &active,
            &all_worlds[total_mc_w..total_mc_w + w2],
            total_mc_w,
            &mut mc_u_vals,
            &mut pts_sum,
            &mut own_moons,
            &mut conc_moons,
        );
        total_mc_w += w2;

        let cr2 = conc_rates_now(&mc_u_vals, &conc_moons, &tf_conc_m);
        let s2_order = rank_active(
            &active,
            &mc_u_vals,
            tf_u_vals.as_deref(),
            tf_equiv_now(&tf_means),
            &cr2,
        );
        active = s2_order.iter().map(|&(c, _)| c).collect();

        if active.len() >= 2 {
            let l = active[0];
            let r = active[1];
            let gap12 = s2_order[0].1 - s2_order[1].1;
            let se12 = paired_se_unweighted(&mc_u_vals[l], &mc_u_vals[r]);
            if gap12 > 0.30 * ev_scale && gap12 > 2.6 * se12.max(1e-6) {
                done = true;
            } else if active.len() > 2 {
                let keep_max = cfg.stage2_survivors.clamp(2, active.len());
                let lead_sc = s2_order[0].1;
                let mut finalists = Vec::with_capacity(keep_max);
                for (rank, &(c_idx, sc)) in s2_order.iter().enumerate() {
                    if rank < 2 {
                        finalists.push(c_idx);
                    } else if finalists.len() < keep_max {
                        let gap = lead_sc - sc;
                        let se = paired_se_unweighted(&mc_u_vals[l], &mc_u_vals[c_idx]);
                        if gap <= 1.8 * se.max(0.05) {
                            finalists.push(c_idx);
                        } else {
                            elim_snapshot[c_idx] = Some((l, sc - lead_sc));
                        }
                    } else {
                        elim_snapshot[c_idx] = Some((l, sc - lead_sc));
                    }
                }
                active = finalists;
            }
        }
    }

    // --- Stage 3 (Finals): Remaining CRN rollouts + Finalist-Only RootTF on close battles ---
    if !done && w3 > 0 && active.len() >= 2 {
        let base = all_worlds.len();
        let need_end = total_mc_w + w3;
        if need_end > base {
            let extra = sample_crn_pass_worlds(
                bot,
                view,
                need_end - base,
                base,
                cfg.opp_neural_pass_pct,
                cfg.opp_neural_pass_temp,
                &mut rng,
            );
            all_worlds.extend(extra);
        }
        run_mc_batch(
            &active,
            &all_worlds[total_mc_w..total_mc_w + w3],
            total_mc_w,
            &mut mc_u_vals,
            &mut pts_sum,
            &mut own_moons,
            &mut conc_moons,
        );
        total_mc_w += w3;
    }

    // Finalist-Only Rao-Blackwellized RootTF: run ONLY on genuinely close finalists (`< 2.6 SE`)
    // that survived 3-stage MC racing, reusing the exact `0..tf_target` CRN worlds!
    if !done && defer_tf_to_finalists && active.len() >= 2 {
        let cr_pre_tf = conc_rates_now(&mc_u_vals, &conc_moons, &tf_conc_m);
        let pre_order = rank_active(&active, &mc_u_vals, None, 0.0, &cr_pre_tf);
        let l = pre_order[0].0;
        let r = pre_order[1].0;
        let gap12 = pre_order[0].1 - pre_order[1].1;
        let se12 = paired_se_unweighted(&mc_u_vals[l], &mc_u_vals[r]);
        let mc_decisive = total_mc_w >= 60 && gap12 > 0.40 * ev_scale && gap12 > 2.6 * se12.max(1e-6);

        if !mc_decisive {
            // Narrow to top `stage2_survivors` if flat/no-racing left many active candidates.
            if active.len() > cfg.stage2_survivors.max(2) {
                let keep_max = cfg.stage2_survivors.clamp(2, active.len());
                let lead_sc = pre_order[0].1;
                let mut narrowed = Vec::with_capacity(keep_max);
                for (rank, &(c_idx, sc)) in pre_order.iter().enumerate() {
                    if rank < keep_max {
                        narrowed.push(c_idx);
                    } else {
                        elim_snapshot[c_idx] = Some((l, sc - lead_sc));
                    }
                }
                active = narrowed;
            }
            if tf_target > all_worlds.len() {
                let base = all_worlds.len();
                let extra = sample_crn_pass_worlds(
                    bot,
                    view,
                    tf_target - base,
                    base,
                    cfg.opp_neural_pass_pct,
                    cfg.opp_neural_pass_temp,
                    &mut rng,
                );
                all_worlds.extend(extra);
            }
            if let Some(tf_res) = eval_candidates_root_tf(
                bot,
                view,
                &shortlist,
                &active,
                &all_worlds[..tf_target],
                0,
                cfg.root_tf_trick,
            ) {
                let mut means = vec![0.0; num_cands];
                let mut u_vals = vec![Vec::new(); num_cands];
                for (a_pos, &c_idx) in active.iter().enumerate() {
                    let n = tf_res[a_pos].len().max(1) as f64;
                    u_vals[c_idx] = tf_res[a_pos].iter().map(|r| r.utility).collect();
                    means[c_idx] = u_vals[c_idx].iter().sum::<f64>() / n;
                    tf_own_m[c_idx] =
                        tf_res[a_pos].iter().map(|r| r.own_moon_prob).sum::<f64>() / n;
                    tf_conc_m[c_idx] =
                        tf_res[a_pos].iter().map(|r| r.conc_moon_prob).sum::<f64>() / n;
                }
                tf_means = Some(means);
                tf_u_vals = Some(u_vals);
            }
        }
    }

    let tf_equiv_total = tf_equiv_now(&tf_means);

    // --- Final CRN Drift-Calibrated Empirical-Bayes Ranking ---
    let mc_final = mc_means_now(&mc_u_vals);
    let cr_final = conc_rates_now(&mc_u_vals, &conc_moons, &tf_conc_m);
    let (mc_fused_in, mc_w_eff, tf_fused_in, tf_w_eff) = paired_cv_fusion_inputs(
        &active,
        &mc_u_vals,
        tf_u_vals.as_deref(),
        tf_equiv_total,
        num_cands,
    );
    let final_fused = compute_eb_fused_scores(
        &active,
        &mc_fused_in,
        mc_w_eff,
        tf_fused_in.as_deref(),
        tf_w_eff,
        &priors,
        cfg.prior_pseudo_worlds,
        prior_scale_wta,
        &cr_final,
        cfg.conc_moon_penalty,
    );

    // Find overall finalist leader.
    let mut best_pos = 0usize;
    for i in 1..active.len() {
        if descending_score_then_prior(
            final_fused[i],
            priors[active[i]],
            final_fused[best_pos],
            priors[active[best_pos]],
        )
        .is_lt()
        {
            best_pos = i;
        }
    }
    let leader = active[best_pos];
    let leader_final_score = final_fused[best_pos];

    // Map eliminated candidates onto the finalist scale preserving exact paired gap.
    let mut active_scores = vec![None; num_cands];
    for (i, &c_idx) in active.iter().enumerate() {
        active_scores[c_idx] = Some(final_fused[i]);
    }
    let s1_score_of = |c: usize| -> f64 {
        s1_order
            .iter()
            .find(|&&(id, _)| id == c)
            .map(|&(_, sc)| sc)
            .unwrap_or(f64::NEG_INFINITY)
    };
    let leader_s1_score = s1_score_of(leader);

    let mut evals: Vec<(PassEval, f64)> = Vec::with_capacity(num_cands);
    for c_idx in 0..num_cands {
        let cand = shortlist[c_idx];
        let nc = mc_u_vals[c_idx].len();
        let score = match active_scores[c_idx] {
            Some(s) => s,
            None => {
                let paired_diff = if let Some((_, rel)) = elim_snapshot[c_idx] {
                    rel.min(-1e-3)
                } else {
                    (s1_score_of(c_idx) - leader_s1_score).min(-1e-3)
                };
                leader_final_score + paired_diff
            }
        };
        let tf_note = match &tf_means {
            Some(tfm) if !defer_tf_to_finalists || active_scores[c_idx].is_some() => {
                format!(", TF={:.2}({}w)", tfm[c_idx], tf_target)
            }
            _ => String::new(),
        };
        let mc_note = if nc > 0 {
            let own_pct = 100.0 * own_moons[c_idx] as f64 / nc as f64;
            let conc_pct = 100.0 * conc_moons[c_idx] as f64 / nc as f64;
            format!(
                ", MC={:.2}({}w, om={:.1}%, cm={:.1}%)",
                mc_final[c_idx], nc, own_pct, conc_pct
            )
        } else {
            String::new()
        };
        evals.push((
            PassEval {
                cards: cand.triple,
                score,
                reason: format!(
                    "TopK-Pass [{}]: EB={:.2}, prior={:.2}{}{}",
                    cand.tag, score, cand.prior_logit, tf_note, mc_note
                ),
            },
            cand.prior_logit,
        ));
    }
    evals.sort_by(|(a, ap), (b, bp)| descending_score_then_prior(a.score, *ap, b.score, *bp));
    evals.into_iter().map(|(pe, _)| pe).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::HeuristicWeights;
    use crate::search::PimcConfig;

    fn sample_pass_view(seed: u64, pass_dir: PassDirection) -> PassView {
        let mut rng = SmallRng::seed_from_u64(seed);
        let deal = Deal::random(&mut rng);
        PassView {
            seat: 0,
            hand: deal.hands[0],
            pass_dir,
            match_scores: [24, 38, 12, 45],
            target_score: 75,
            objective: MatchObjective::PlayOkSharedFirst,
            allow_moon_minus_26: true,
            qs_breaks_hearts: true,
        }
    }

    #[test]
    fn hold_hand_returns_legal_noop_without_panicking() {
        let mut cfg = PimcConfig::fast();
        cfg.pass_search = PassSearchConfig::standard();
        cfg.pass_search.rollout_worlds = 12;
        let bot = GrandmasterBot::new("hold-test", HeuristicWeights::gen8_champion(), cfg);
        let view = sample_pass_view(42, PassDirection::Hold);
        let res = evaluate_pass_topk(&bot, view, &bot.cfg.pass_search, None);
        assert!(!res.is_empty());
        for pe in &res {
            let mut m = CardSet::EMPTY;
            for c in pe.cards {
                assert!(view.hand.contains(c));
                m.insert(c);
            }
            assert_eq!(m.len(), 3);
        }
    }

    #[test]
    fn crn_worlds_stratify_qs_and_stay_deterministic_across_calls() {
        let mut cfg = PimcConfig::fast();
        cfg.pass_search = PassSearchConfig::standard();
        let bot = GrandmasterBot::new("crn-test", HeuristicWeights::gen8_champion(), cfg);

        // Find a deal where seat 0 does NOT hold Q♠.
        let mut seed = 100u64;
        let view = loop {
            let v = sample_pass_view(seed, PassDirection::Left);
            if !v.hand.has_qs() {
                break v;
            }
            seed += 1;
        };

        let mut rng1 = bot.decision_rng_for_pass(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
        );
        let mut rng2 = bot.decision_rng_for_pass(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
        );
        let w1 = sample_crn_pass_worlds(&bot, view, 18, 0, 67, 0.0, &mut rng1);
        let w2 = sample_crn_pass_worlds(&bot, view, 18, 0, 67, 0.0, &mut rng2);

        // Exact determinism across repeated calls.
        assert_eq!(w1.len(), 18);
        for i in 0..18 {
            assert_eq!(w1[i].0.hands, w2[i].0.hands);
            assert_eq!(w1[i].1, w2[i].1);
        }

        // Exact 1/3 Q♠ stratification across opponents (6 times per opponent in 18 worlds).
        let mut qs_counts = [0usize; 4];
        for (deal, opp_passes) in &w1 {
            assert_eq!(deal.hands[view.seat], view.hand);
            for s in 1..4 {
                assert_eq!(deal.hands[s].len(), 13);
                if deal.hands[s].has_qs() {
                    qs_counts[s] += 1;
                }
                // Opponent pass legality
                let mut pm = CardSet::EMPTY;
                for &c in &opp_passes[s] {
                    assert!(deal.hands[s].contains(c));
                    pm.insert(c);
                }
                assert_eq!(pm.len(), 3);
            }
        }
        assert_eq!(qs_counts, [0, 6, 6, 6]);
    }

    #[test]
    fn topk_pass_is_legal_and_deterministic_single_vs_parallel() {
        let view = sample_pass_view(777, PassDirection::Right);
        let mut ps = PassSearchConfig::standard();
        ps.top_k = 6;
        ps.rollout_worlds = 24;
        ps.use_racing = true;
        ps.root_tf_worlds = 0;
        ps.skip_logit_margin = f64::INFINITY;

        let mut cfg_seq = PimcConfig::fast();
        cfg_seq.parallel_worlds = false;
        cfg_seq.pass_search = ps.clone();
        let bot_seq = GrandmasterBot::new("seq", HeuristicWeights::gen8_champion(), cfg_seq);

        let mut cfg_par = PimcConfig::fast();
        cfg_par.parallel_worlds = true;
        cfg_par.pass_search = ps;
        let bot_par = GrandmasterBot::new("par", HeuristicWeights::gen8_champion(), cfg_par);

        let r_seq = evaluate_pass_topk(&bot_seq, view, &bot_seq.cfg.pass_search, None);
        let r_par = evaluate_pass_topk(&bot_par, view, &bot_par.cfg.pass_search, None);

        assert_eq!(r_seq.len(), r_par.len());
        assert!(!r_seq.is_empty());
        for (a, b) in r_seq.iter().zip(r_par.iter()) {
            assert_eq!(a.cards, b.cards);
            assert!((a.score - b.score).abs() < 1e-12);
            let mut m = CardSet::EMPTY;
            for c in a.cards {
                assert!(view.hand.contains(c));
                m.insert(c);
            }
            assert_eq!(m.len(), 3);
        }
    }

    #[test]
    fn eb_fusion_invariance_and_asymptotic_limits() {
        let active = [0usize, 1, 2];
        let mc = [30.0, 28.0, 26.0];
        let tf = [50.0, 52.0, 48.0]; // shifted +20 vs MC: must not bias candidate order!
        let priors = [10.0, 10.4, 9.8];
        let conc = [0.0; 3];

        // Pure MC (W_0 = 0, W_tf = 0)
        let s_mc = compute_eb_fused_scores(&active, &mc, 100, None, 0.0, &priors, 0.0, 7.5, &conc, 0.0);
        assert!((s_mc[0] - 30.0).abs() < 1e-12);
        assert!((s_mc[1] - 28.0).abs() < 1e-12);
        assert!((s_mc[2] - 26.0).abs() < 1e-12);

        // Shift invariance of priors and TF
        let priors_shifted = [110.0, 110.4, 109.8];
        let tf_shifted = [10.0, 12.0, 8.0];
        let f1 = compute_eb_fused_scores(&active, &mc, 100, Some(&tf), 50.0, &priors, 100.0, 7.5, &conc, 0.0);
        let f2 = compute_eb_fused_scores(
            &active,
            &mc,
            100,
            Some(&tf_shifted),
            50.0,
            &priors_shifted,
            100.0,
            7.5,
            &conc,
            0.0,
        );
        // Candidate differences must be bit-identical under arbitrary additive shifts!
        for i in 0..3 {
            for j in 0..3 {
                assert!(((f1[i] - f1[j]) - (f2[i] - f2[j])).abs() < 1e-10);
            }
        }

        // Huge prior pseudo-worlds must agree with prior argmax (candidate 1).
        let f_prior =
            compute_eb_fused_scores(&active, &mc, 10, None, 0.0, &priors, 1e6, 7.5, &conc, 0.0);
        assert!(f_prior[1] > f_prior[0] && f_prior[0] > f_prior[2]);
    }

    #[test]
    fn v12_parity_shortlist_and_pure_mc_without_tf_or_prior() {
        // Without pass_net, heuristic fallback produces exact top-K diverse archetypes;
        // verify legality, exact count, and identical pure-MC ranking vs legacy v12!
        for seed in [11u64, 29, 73, 101] {
            let view = sample_pass_view(seed, PassDirection::Left);
            let mut cfg_v12 = PimcConfig::fast();
            cfg_v12.pass_top_k = 8;
            cfg_v12.pass_worlds = 36;
            cfg_v12.parallel_worlds = false;
            cfg_v12.pass_search = PassSearchConfig::disabled();
            let bot_v12 = GrandmasterBot::new("v12", HeuristicWeights::gen8_champion(), cfg_v12);

            let mut cfg_v13 = PimcConfig::fast();
            cfg_v13.pass_top_k = 8;
            cfg_v13.pass_worlds = 36;
            cfg_v13.parallel_worlds = false;
            let mut ps = PassSearchConfig::standard();
            ps.top_k = 8;
            ps.heuristic_anchors = 8;
            ps.rollout_worlds = 36;
            ps.stage1_fraction = 0.20;
            ps.prior_pseudo_worlds = 0.0;
            ps.root_tf_worlds = 0;
            ps.opp_neural_pass_pct = 50;
            cfg_v13.pass_search = ps;
            let bot_v13 = GrandmasterBot::new("v13", HeuristicWeights::gen8_champion(), cfg_v13);

            let r12 = bot_v12.explain_pass_for(view);
            let r13 = bot_v13.explain_pass_for(view);
            assert!(!r12.is_empty() && !r13.is_empty());
            // Verify Top-1 exact parity when pure-MC matches v12 parameters.
            assert_eq!(r12[0].cards, r13[0].cards, "seed={seed}: v12 vs v13 pure-MC mismatch");
        }
    }

    #[test]
    fn paired_cv_eliminates_correlated_world_double_counting() {
        let active = [0usize, 1];
        // Case 1: M == N and Y == X + const (rho^2 == 1.0) -> adj_tf_w must be exactly 0.0.
        let mc_eq = vec![
            vec![10.0, 20.0, 30.0, 12.0, 28.0, 20.0],
            vec![14.0, 16.0, 22.0, 18.0, 20.0, 24.0],
        ];
        let tf_eq = vec![
            mc_eq[0].iter().map(|v| v + 5.0).collect::<Vec<_>>(),
            mc_eq[1].iter().map(|v| v + 5.0).collect::<Vec<_>>(),
        ];
        let (_, n_out, _, adj_w) =
            paired_cv_fusion_inputs(&active, &mc_eq, Some(&tf_eq), 40.0, 2);
        assert_eq!(n_out, 6);
        assert!(
            adj_w.abs() < 1e-9,
            "expected 0.0 adj_tf_w when M==N and rho^2==1, got {adj_w}"
        );

        // Case 2: M > N (M=12, N=4) and Y == X (rho^2 == 1.0) -> CV recovers exact M-world mean
        // with variance-reduced eff_n == 12 and tf_means == None, adj_tf_w == 0.0.
        let full_x0 = vec![10.0, 30.0, 12.0, 28.0, 40.0, 42.0, 38.0, 44.0, 36.0, 46.0, 34.0, 40.0];
        let full_x1 = vec![20.0, 20.0, 22.0, 18.0, 10.0, 12.0, 14.0, 16.0, 12.0, 10.0, 14.0, 12.0];
        let mc_sub = vec![full_x0[..4].to_vec(), full_x1[..4].to_vec()];
        let tf_full = vec![full_x0.clone(), full_x1.clone()];
        let (cv_mc, eff_n, tf_opt, adj_w2) =
            paired_cv_fusion_inputs(&active, &mc_sub, Some(&tf_full), 80.0, 2);
        assert!(tf_opt.is_none());
        assert_eq!(adj_w2, 0.0);
        assert_eq!(eff_n, 12);
        let true_m0 = mean_unweighted(&full_x0);
        let true_m1 = mean_unweighted(&full_x1);
        assert!((cv_mc[0] - true_m0).abs() < 1e-9);
        assert!((cv_mc[1] - true_m1).abs() < 1e-9);
    }

    #[test]
    fn dd_leaf_moon_flags_detects_forced_moon_and_ignores_busted() {
        use crate::core::card::{Rank, Suit};
        // Construct a 1-trick (trick_idx == 12 / trick 11) hand where seat 2 has 25 pts
        // and holds A♥ (last heart) to guarantee a 26-pt moon sweep!
        let mut hands = [CardSet::EMPTY; 4];
        hands[0].insert(Card::new(Suit::Clubs, Rank::Two));
        hands[1].insert(Card::new(Suit::Clubs, Rank::Three));
        hands[2].insert(Card::new(Suit::Hearts, Rank::Ace));
        hands[3].insert(Card::new(Suit::Clubs, Rank::Four));

        let mut st = HandState::new(Deal { hands }, PassDirection::Hold, [0; 4], 75);
        st.trick_idx = 12;
        st.trick_leader = 2;
        st.trick_len = 0;
        st.hearts_broken = true;
        st.hand_points = [0, 0, 25, 0];
        st.played = CardSet::FULL
            .difference(hands[0])
            .difference(hands[1])
            .difference(hands[2])
            .difference(hands[3]);

        let mut raw_moon = [0u8; 4];
        raw_moon[2] = 26;
        let moon_vals = hand_outcome_utility_with_rules(
            st.match_scores,
            raw_moon,
            st.target_score,
            st.objective,
            st.allow_moon_minus_26,
        );
        // From seat 0's perspective: opponent (seat 2) shot the moon -> (own=false, conc=true).
        assert_eq!(dd_leaf_moon_flags(&st, 0, moon_vals), (false, true));
        // From seat 2's perspective: own moon -> (own=true, conc=false).
        assert_eq!(dd_leaf_moon_flags(&st, 2, moon_vals), (true, false));

        // If two seats already scored, moon is impossible -> fast-path (false, false).
        st.hand_points = [1, 0, 24, 0];
        assert_eq!(dd_leaf_moon_flags(&st, 0, moon_vals), (false, false));
    }
}
