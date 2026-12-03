//! Arena: duplicate-match challenger benchmarks, single-hand benchmarks,
//! and rich diagnostics for the `ironheart` Hearts engine.
//!
//! All benchmarks are deterministic given `seed` (modulo stateful bots such
//! as `RandomBot`, whose internal atomic counter is intentionally shared)
//! and are parallelised with `rayon`.
//!
//! Conventions used throughout this module:
//! * The focal bot (challenger / target) always plays seat 0. Seat rotation
//!   is achieved by rotating every deal, so seat 0 sees all four original
//!   card hands across the four rotations of a duplicate set.
//! * "Defenders" are the three other seats, all played by the defender /
//!   opponent bot. Defender averages are per-defender-seat averages unless
//!   a field name says otherwise (`moons_conceded_per_1000` is an event
//!   rate: defender moon events per 1000 hands).
//! * Win-rate confidence intervals are paired / set-level: each duplicate
//!   set contributes one win-rate observation and the standard error is
//!   computed across sets. This is variance-reduced versus treating every
//!   match as independent, because the four rotations of a set share the
//!   same 24 pre-generated deals.
//! * Elo delta is the exact 4-player logistic form relative to the 1/4
//!   baseline: `400 * log10(3p / (1 - p))`, where `p` is the challenger's
//!   win rate. It is 0 at `p = 0.25`, positive above, negative below.

use crate::core::{match_winner, play_hand, Bot, CardSet, Deal, PassDirection, DEFAULT_TARGET_SCORE};
use crate::core::{
    choose_moon_option, match_is_terminal, pairwise_payoff, HandState, MatchObjective,
};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::Serialize;

const MATCHES_PER_SET: usize = 4;
const DEALS_PER_SET: usize = 24;
const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

// ---------------------------------------------------------------------------
// Small statistics helpers
// ---------------------------------------------------------------------------

/// Mean, standard error and 95% CI (`mean ± 1.96 * se`) of `values`.
///
/// Returns `(mean, se, ci_low, ci_high)`. Empty input yields all zeros;
/// a single observation yields `se = 0` and a degenerate interval.
pub(crate) fn mean_se_ci(values: &[f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() == 1 {
        return (mean, 0.0, mean, mean);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    let se = (var / n).max(0.0).sqrt();
    (mean, se, mean - 1.96 * se, mean + 1.96 * se)
}

/// 4-player logistic Elo delta versus the 25% baseline.
///
/// `elo = 400 * log10(3p / (1 - p))`. Perfect / winless records are
/// smoothed with a half-match correction so the result stays finite.
fn elo_delta(wins: f64, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let p = if wins == 0.0 {
        0.5 / total as f64
    } else if wins == total as f64 {
        1.0 - 0.5 / total as f64
    } else {
        wins / total as f64
    };
    400.0 * (3.0 * p / (1.0 - p)).log10()
}

fn pass_dir_name(dir: PassDirection) -> &'static str {
    match dir {
        PassDirection::Left => "Left",
        PassDirection::Right => "Right",
        PassDirection::Across => "Across",
        PassDirection::Hold => "Hold",
    }
}

fn pass_dir_index(dir: PassDirection) -> usize {
    match dir {
        PassDirection::Left => 0,
        PassDirection::Right => 1,
        PassDirection::Across => 2,
        PassDirection::Hold => 3,
    }
}

// ---------------------------------------------------------------------------
// 1. Duplicate-match challenger benchmark
// ---------------------------------------------------------------------------

/// Rules shared by duplicate arena and tuner matches.
#[derive(Clone, Copy)]
pub(crate) struct MatchRules {
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
}

impl MatchRules {
    pub(crate) fn classic(target_score: u16) -> Self {
        Self {
            target_score,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
        }
    }

    fn play_hand(
        self,
        bots: [&dyn Bot; 4],
        deal: Deal,
        dir: PassDirection,
        scores: [i16; 4],
    ) -> ([i16; 4], Option<usize>, usize) {
        let mut state = HandState::new_with_objective(
            deal,
            dir,
            scores,
            self.target_score,
            self.objective,
            self.allow_moon_minus_26,
        );
        if dir != PassDirection::Hold {
            state.apply_passes(std::array::from_fn(|p| {
                bots[p].choose_pass(p, state.hands[p], dir, scores, self.target_score)
            }));
        }
        let mut qs_taker = 0;
        while !state.is_finished() {
            let p = state.current_player();
            let card = bots[p].choose_play(&state.view_for(p));
            if let Some(trick) = state.play_card(card) {
                if trick.cards.iter().any(|c| c.is_queen_spades()) {
                    qs_taker = trick.winner as usize;
                }
            }
        }
        let (points, shooter) = state.final_hand_scores();
        let mut delta = points.map(i16::from);
        if let Some(p) = shooter {
            if self.allow_moon_minus_26
                && choose_moon_option(scores, p, self.target_score, self.objective) < 0
            {
                delta = [0; 4];
                delta[p] = -26;
            }
        }
        (delta, shooter, qs_taker)
    }

    pub(crate) fn play_match(
        self,
        bots: [&dyn Bot; 4],
        deals: &[Deal],
        rotation: usize,
        rng: &mut SmallRng,
    ) -> ArenaMatch {
        assert!(
            self.target_score <= i16::MAX as u16,
            "target must fit signed match scores"
        );
        assert!(
            self.target_score > 0 || self.objective == MatchObjective::WinnerTakeAll,
            "PlayOK needs a positive match target"
        );
        let mut out = ArenaMatch::default();
        loop {
            let index = out.hands_played;
            let deal = deals
                .get(index)
                .copied()
                .unwrap_or_else(|| Deal::random(rng));
            let (delta, shooter, qs) = self.play_hand(
                bots,
                deal.rotated(rotation),
                PassDirection::from_hand_index(index),
                out.final_scores,
            );
            out.final_scores =
                std::array::from_fn(|p| out.final_scores[p].saturating_add(delta[p]));
            if let Some(p) = shooter {
                out.moons_shot[p] += 1;
            }
            out.qs_taken[qs] += 1;
            out.hands_played += 1;
            if match_is_terminal(out.final_scores, self.target_score, self.objective) {
                return out;
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct ArenaMatch {
    pub final_scores: [i16; 4],
    hands_played: usize,
    moons_shot: [u32; 4],
    qs_taken: [u32; 4],
}

impl ArenaMatch {
    /// Divide first-place credit equally among tied leaders.
    fn first_place_credit(&self) -> f64 {
        let challenger = self.final_scores[0];
        if self.final_scores[1..]
            .iter()
            .any(|&score| score < challenger)
        {
            return 0.0;
        }
        1.0 / self
            .final_scores
            .iter()
            .filter(|&&s| s == challenger)
            .count() as f64
    }

    pub(crate) fn objective_share(&self, objective: MatchObjective) -> f64 {
        match objective {
            MatchObjective::WinnerTakeAll => self.first_place_credit(),
            MatchObjective::PlayOkPairwise => self.pairwise_score() / 100.0,
        }
    }

    fn pairwise_score(&self) -> f64 {
        pairwise_payoff(self.final_scores)[0] as f64
    }

    pub(crate) fn defender_mean(&self) -> f64 {
        self.final_scores[1..]
            .iter()
            .map(|&s| f64::from(s))
            .sum::<f64>()
            / 3.0
    }
}

/// Result of one duplicate match set (one fixed stream of 24 deals played
/// in all four seat rotations).
#[derive(Clone, Debug, Serialize)]
pub struct DuplicateMatchResult {
    pub set_idx: usize,
    pub matches: usize,
    /// Outright first places. Win rate also includes split credit for tied firsts.
    pub challenger_wins: usize,
    pub tied_first_matches: usize,
    /// Mean realized PlayOK payoff per match, on the 0–50 scale.
    pub pairwise_score: f64,
    pub win_rate: f64,
    pub avg_final_score_challenger: f64,
    pub avg_final_score_defenders: f64,
    pub avg_points_per_hand_challenger: f64,
    pub avg_points_per_hand_defenders: f64,
    /// Fraction of hands (per defender seat) in which Q♠ was taken.
    pub qs_rate_challenger: f64,
    pub qs_rate_defenders: f64,
    pub moons_shot_challenger: u32,
    pub moons_shot_defenders: u32,
    pub total_hands: usize,
    pub avg_hands_per_match: f64,
}

/// Aggregate statistics across all duplicate match sets.
#[derive(Clone, Debug, Serialize)]
pub struct ChallengerStats {
    pub total_matches: usize,
    /// Outright first places. Win rate also includes split credit for tied firsts.
    pub challenger_wins: usize,
    pub tied_first_matches: usize,
    /// Mean realized PlayOK payoff per match, on the 0–50 scale.
    pub pairwise_score: f64,
    /// Matches in which the challenger finished below first place.
    pub defender_wins: usize,
    pub pairwise_ci_low: f64,
    pub pairwise_ci_high: f64,
    /// Win rate as a fraction in `[0, 1]`.
    pub win_rate: f64,
    pub win_rate_pct: f64,
    /// 95% CI (paired set-level SE), as fractions in `[0, 1]`.
    pub ci_low: f64,
    pub ci_high: f64,
    /// 4-player logistic Elo delta versus the 25% baseline.
    pub elo_delta: f64,
    pub avg_final_score_challenger: f64,
    pub avg_final_score_defenders: f64,
    pub avg_points_per_hand_challenger: f64,
    pub avg_points_per_hand_defenders: f64,
    /// Q♠ taken rate per hand per seat.
    pub qs_rate_challenger: f64,
    pub qs_rate_defenders: f64,
    /// Moons shot per 1000 hands per seat.
    pub moons_shot_per_1000_challenger: f64,
    pub moons_shot_per_1000_defenders: f64,
    /// Defender moon events per 1000 hands (moons the challenger conceded).
    pub moons_conceded_per_1000: f64,
    pub avg_hands_per_match: f64,
}

/// Full report for [`run_challenger_benchmark`].
#[derive(Clone, Debug, Serialize)]
pub struct ChallengerReport {
    pub challenger_name: String,
    pub defender_name: String,
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
    pub num_sets: usize,
    pub matches_per_set: usize,
    pub stats: ChallengerStats,
    pub sets: Vec<DuplicateMatchResult>,
}

impl ChallengerReport {
    pub fn print_report(&self) {
        let s = &self.stats;
        println!("=== Challenger benchmark: {} vs {} ===", self.challenger_name, self.defender_name);
        println!(
            "Sets: {}  Matches: {} ({} per set, {} deals per set)  Target: {}",
            self.num_sets, s.total_matches, self.matches_per_set, DEALS_PER_SET, self.target_score
        );
        println!("Objective: {:?}  Moon -26: {}", self.objective, self.allow_moon_minus_26);
        println!(
            "First places: {} outright, {} tied / {} matches. Split-credit rate {:.2}%  (95% CI {:.2}% .. {:.2}%)",
            s.challenger_wins,
            s.tied_first_matches,
            s.total_matches,
            s.win_rate_pct,
            (s.ci_low * 100.0).clamp(0.0, 100.0),
            (s.ci_high * 100.0).clamp(0.0, 100.0)
        );
        if self.objective == MatchObjective::PlayOkPairwise {
            println!("Pairwise score: {:.4} / 50 (95% set CI {:.4} .. {:.4}; equal-seat baseline 25)",
                s.pairwise_score, s.pairwise_ci_low, s.pairwise_ci_high);
        }
        println!("First-place Elo delta vs 25% baseline: {:+.1}", s.elo_delta);
        println!(
            "Avg final score: challenger {:.2}  vs  defenders {:.2}",
            s.avg_final_score_challenger, s.avg_final_score_defenders
        );
        println!(
            "Avg points/hand: challenger {:.3}  vs  defenders {:.3}",
            s.avg_points_per_hand_challenger, s.avg_points_per_hand_defenders
        );
        println!(
            "Q♠ taken rate/hand/seat: challenger {:.3}  vs  defenders {:.3}",
            s.qs_rate_challenger, s.qs_rate_defenders
        );
        println!(
            "Moons shot per 1000 hands/seat: challenger {:.2}  vs  defenders {:.2}  (conceded {:.2})",
            s.moons_shot_per_1000_challenger, s.moons_shot_per_1000_defenders, s.moons_conceded_per_1000
        );
        println!("Avg hands per match: {:.2}", s.avg_hands_per_match);
        if !self.sets.is_empty() {
            println!("Per-set win rates: {:?}", self.sets.iter().map(|r| r.win_rate).collect::<Vec<_>>());
        }
    }
}

/// Play one duplicate set: a fixed stream of 24 deals, all 4 rotations.
fn run_one_set(
    set_idx: usize,
    challenger: &dyn Bot,
    defender: &dyn Bot,
    rules: MatchRules,
    seed: u64,
) -> DuplicateMatchResult {
    let mut rng = SmallRng::seed_from_u64(seed ^ (set_idx as u64).wrapping_mul(SEED_MIX).wrapping_add(0xA53A));
    let deals: Vec<Deal> = (0..DEALS_PER_SET).map(|_| Deal::random(&mut rng)).collect();

    let bots: [&dyn Bot; 4] = [challenger, defender, defender, defender];

    let mut challenger_wins = 0usize;
    let mut first_credit = 0.0;
    let mut tied_first_matches = 0;
    let mut pairwise_sum = 0.0;
    let mut final_chal_sum = 0f64;
    let mut final_def_sum = 0f64; // sum of per-match per-defender-seat means
    let mut qs_chal = 0f64;
    let mut qs_def = 0f64; // total defender Q♠ takes
    let mut moons_chal = 0u32;
    let mut moons_def = 0u32;
    let mut total_hands = 0usize;

    for rotation in 0..MATCHES_PER_SET {
        // PlayOK uses the same continued stream if a match outlasts the 24 deals.
        // Retain the historical rotation seeds for classic benchmarks.
        let mut rng_match = match rules.objective {
            MatchObjective::PlayOkPairwise => rng.clone(),
            MatchObjective::WinnerTakeAll => SmallRng::seed_from_u64(
                seed ^ ((set_idx * MATCHES_PER_SET + rotation) as u64)
                    .wrapping_mul(SEED_MIX)
                    .wrapping_add(0x51ED),
            ),
        };
        let out = rules.play_match(bots, &deals, rotation, &mut rng_match);
        let credit = out.first_place_credit();
        challenger_wins += usize::from(credit == 1.0);
        tied_first_matches += usize::from(credit > 0.0 && credit < 1.0);
        first_credit += credit;
        pairwise_sum += out.pairwise_score();
        final_chal_sum += f64::from(out.final_scores[0]);
        final_def_sum += out.defender_mean();
        qs_chal += out.qs_taken[0] as f64;
        qs_def += (out.qs_taken[1] + out.qs_taken[2] + out.qs_taken[3]) as f64;
        moons_chal += out.moons_shot[0];
        moons_def += out.moons_shot[1] + out.moons_shot[2] + out.moons_shot[3];
        total_hands += out.hands_played;
    }

    let matches = MATCHES_PER_SET as f64;
    let hands_f = total_hands.max(1) as f64;
    DuplicateMatchResult {
        set_idx,
        matches: MATCHES_PER_SET,
        challenger_wins,
        tied_first_matches,
        pairwise_score: pairwise_sum / matches,
        win_rate: first_credit / matches,
        avg_final_score_challenger: final_chal_sum / matches,
        avg_final_score_defenders: final_def_sum / matches,
        avg_points_per_hand_challenger: final_chal_sum / hands_f,
        avg_points_per_hand_defenders: final_def_sum / hands_f,
        qs_rate_challenger: qs_chal / hands_f,
        qs_rate_defenders: qs_def / (3.0 * hands_f),
        moons_shot_challenger: moons_chal,
        moons_shot_defenders: moons_def,
        total_hands,
        avg_hands_per_match: total_hands as f64 / matches,
    }
}

/// Run the duplicate-match challenger benchmark in parallel with rayon.
///
/// Each of the `num_sets` sets pre-generates 24 deals deterministically
/// from `seed + set_idx`, then plays all four seat rotations of a
/// `target_score`-point match with `challenger` at seat 0 against three
/// copies of `defender`.
pub fn run_challenger_benchmark(
    challenger: &dyn Bot,
    defender: &dyn Bot,
    num_sets: usize,
    target_score: u16,
    seed: u64,
) -> ChallengerReport {
    run_challenger_benchmark_with_rules(challenger, defender, num_sets, target_score, seed,
        MatchObjective::WinnerTakeAll, false)
}

/// Evaluate realized terminal outcomes under explicit match and moon rules.
pub fn run_challenger_benchmark_with_rules(
    challenger: &dyn Bot,
    defender: &dyn Bot,
    num_sets: usize,
    target_score: u16,
    seed: u64,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> ChallengerReport {
    let rules = MatchRules { target_score, objective, allow_moon_minus_26 };
    let sets: Vec<DuplicateMatchResult> = (0..num_sets)
        .into_par_iter()
        .map(|set_idx| run_one_set(set_idx, challenger, defender, rules, seed))
        .collect();

    let total_matches: usize = sets.iter().map(|s| s.matches).sum();
    let challenger_wins: usize = sets.iter().map(|s| s.challenger_wins).sum();
    let total_hands: usize = sets.iter().map(|s| s.total_hands).sum();
    let moons_chal: u32 = sets.iter().map(|s| s.moons_shot_challenger).sum();
    let moons_def: u32 = sets.iter().map(|s| s.moons_shot_defenders).sum();

    // Weighted aggregates (matches / hands differ slightly between sets).
    let matches_f = total_matches.max(1) as f64;
    let hands_f = total_hands.max(1) as f64;
    let avg_final_chal = sets.iter().map(|s| s.avg_final_score_challenger * s.matches as f64).sum::<f64>() / matches_f;
    let avg_final_def = sets.iter().map(|s| s.avg_final_score_defenders * s.matches as f64).sum::<f64>() / matches_f;
    let avg_pts_chal = sets.iter().map(|s| s.avg_points_per_hand_challenger * s.total_hands as f64).sum::<f64>() / hands_f;
    let avg_pts_def = sets.iter().map(|s| s.avg_points_per_hand_defenders * s.total_hands as f64).sum::<f64>() / hands_f;
    let qs_chal = sets.iter().map(|s| s.qs_rate_challenger * s.total_hands as f64).sum::<f64>();
    let qs_def = sets.iter().map(|s| s.qs_rate_defenders * 3.0 * s.total_hands as f64).sum::<f64>();

    // Paired set-level CI for the win rate (variance-reduced).
    let set_rates: Vec<f64> = sets.iter().map(|s| s.win_rate).collect();
    let (win_rate, _se, ci_low, ci_high) = mean_se_ci(&set_rates);
    let pairwise_scores: Vec<_> = sets.iter().map(|s| s.pairwise_score).collect();
    let (pairwise_score, _, pairwise_ci_low, pairwise_ci_high) = mean_se_ci(&pairwise_scores);
    let tied_first_matches: usize = sets.iter().map(|s| s.tied_first_matches).sum();
    let stats = ChallengerStats {
        total_matches,
        challenger_wins,
        tied_first_matches,
        defender_wins: total_matches - challenger_wins - tied_first_matches,
        pairwise_score,
        pairwise_ci_low: pairwise_ci_low.max(0.0),
        pairwise_ci_high: pairwise_ci_high.min(50.0),
        win_rate,
        win_rate_pct: win_rate * 100.0,
        ci_low: ci_low.clamp(0.0, 1.0),
        ci_high: ci_high.clamp(0.0, 1.0),
        elo_delta: elo_delta(win_rate * total_matches as f64, total_matches),
        avg_final_score_challenger: avg_final_chal,
        avg_final_score_defenders: avg_final_def,
        avg_points_per_hand_challenger: avg_pts_chal,
        avg_points_per_hand_defenders: avg_pts_def,
        qs_rate_challenger: if total_hands == 0 { 0.0 } else { qs_chal / hands_f },
        qs_rate_defenders: if total_hands == 0 { 0.0 } else { qs_def / (3.0 * hands_f) },
        moons_shot_per_1000_challenger: if total_hands == 0 { 0.0 } else { moons_chal as f64 * 1000.0 / hands_f },
        moons_shot_per_1000_defenders: if total_hands == 0 { 0.0 } else { moons_def as f64 * 1000.0 / (3.0 * hands_f) },
        moons_conceded_per_1000: if total_hands == 0 { 0.0 } else { moons_def as f64 * 1000.0 / hands_f },
        avg_hands_per_match: if total_matches == 0 { 0.0 } else { total_hands as f64 / matches_f },
    };

    ChallengerReport {
        challenger_name: challenger.name().to_string(),
        defender_name: defender.name().to_string(),
        target_score,
        objective,
        allow_moon_minus_26,
        num_sets,
        matches_per_set: MATCHES_PER_SET,
        stats,
        sets,
    }
}

// ---------------------------------------------------------------------------
// 2. Single-hand benchmark
// ---------------------------------------------------------------------------

/// Per-pass-direction breakdown for [`SingleHandReport`].
#[derive(Clone, Debug, Serialize)]
pub struct PassDirStats {
    pub pass_dir: PassDirection,
    pub hands: usize,
    /// Paired mean point difference (challenger minus defender mean).
    pub mean_diff: f64,
    pub se: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub challenger_avg_pts: f64,
    pub defender_avg_pts: f64,
    pub challenger_qs_rate: f64,
    pub defender_qs_rate: f64,
    pub moons_challenger: u32,
    pub moons_defenders: u32,
}

/// Report for [`run_single_hand_benchmark`].
#[derive(Clone, Debug, Serialize)]
pub struct SingleHandReport {
    pub challenger_name: String,
    pub defender_name: String,
    pub num_deals: usize,
    pub total_hands: usize,
    /// Paired mean point difference per hand (challenger minus defender mean;
    /// negative favours the challenger).
    pub mean_diff: f64,
    pub se: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub challenger_avg_pts: f64,
    pub defender_avg_pts: f64,
    pub challenger_qs_rate: f64,
    pub defender_qs_rate: f64,
    pub moons_challenger: u32,
    pub moons_defenders: u32,
    pub by_pass_dir: [PassDirStats; 4],
}

impl SingleHandReport {
    pub fn print_report(&self) {
        println!(
            "=== Single-hand benchmark: {} vs {} ===",
            self.challenger_name, self.defender_name
        );
        println!("Deals: {}  Hands: {} ({} rotations x pass dirs per deal)", self.num_deals, self.total_hands, 4);
        println!(
            "Paired mean diff/hand (challenger - defender mean): {:+.3}  (SE {:.3}, 95% CI {:+.3} .. {:+.3})",
            self.mean_diff, self.se, self.ci_low, self.ci_high
        );
        println!(
            "Avg scored pts/hand: challenger {:.3}  vs  defenders {:.3}",
            self.challenger_avg_pts, self.defender_avg_pts
        );
        println!(
            "Q♠ rate/hand/seat: challenger {:.3}  vs  defenders {:.3}",
            self.challenger_qs_rate, self.defender_qs_rate
        );
        println!("Moons shot: challenger {}  vs  defenders {}", self.moons_challenger, self.moons_defenders);
        println!("By pass direction:");
        for b in &self.by_pass_dir {
            println!(
                "  {:<5} hands={:<6} diff={:+.3} (95% CI {:+.3} .. {:+.3})  chal={:.3} def={:.3}",
                pass_dir_name(b.pass_dir),
                b.hands,
                b.mean_diff,
                b.ci_low,
                b.ci_high,
                b.challenger_avg_pts,
                b.defender_avg_pts
            );
        }
    }
}

#[derive(Clone, Copy, Default)]
struct HandAgg {
    diff: f64,
    chal_pts: f64,
    def_pts_mean: f64,
    chal_qs: f64,
    def_qs_count: f64,
    chal_moon: u32,
    def_moons: u32,
}

fn summarise_hands(aggs: &[HandAgg]) -> (f64, f64, f64, f64, f64, f64, f64, f64, u32, u32) {
    if aggs.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0);
    }
    let diffs: Vec<f64> = aggs.iter().map(|a| a.diff).collect();
    let (mean_diff, se, ci_low, ci_high) = mean_se_ci(&diffs);
    let n = aggs.len() as f64;
    let chal_avg = aggs.iter().map(|a| a.chal_pts).sum::<f64>() / n;
    let def_avg = aggs.iter().map(|a| a.def_pts_mean).sum::<f64>() / n;
    let chal_qs = aggs.iter().map(|a| a.chal_qs).sum::<f64>() / n;
    let def_qs = aggs.iter().map(|a| a.def_qs_count).sum::<f64>() / (3.0 * n);
    let chal_moons: u32 = aggs.iter().map(|a| a.chal_moon).sum();
    let def_moons: u32 = aggs.iter().map(|a| a.def_moons).sum();
    (mean_diff, se, ci_low, ci_high, chal_avg, def_avg, chal_qs, def_qs, chal_moons, def_moons)
}

/// Play `num_deals` random deals across all 4 rotations and all 4 pass
/// directions (`num_deals * 4` hands total, in parallel with rayon).
///
/// Each deal is played four times, once per rotation; the pass direction
/// for rotation `rot` of deal `deal_idx` is `(deal_idx + rot) % 4`, so
/// every deal contributes one hand to every pass direction and the
/// rotation / pass-direction effects are de-correlated across deals.
/// The challenger plays seat 0 against three defenders.
pub fn run_single_hand_benchmark(
    challenger: &dyn Bot,
    defender: &dyn Bot,
    num_deals: usize,
    seed: u64,
) -> SingleHandReport {
    run_single_hand_benchmark_with_rules(challenger, defender, num_deals, seed,
        DEFAULT_TARGET_SCORE, MatchObjective::WinnerTakeAll, false)
}

pub fn run_single_hand_benchmark_with_rules(
    challenger: &dyn Bot, defender: &dyn Bot, num_deals: usize, seed: u64,
    target_score: u16, objective: MatchObjective, allow_moon_minus_26: bool,
) -> SingleHandReport {
    let rules = MatchRules { target_score, objective, allow_moon_minus_26 };
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x51A6_1E5);
    let deals: Vec<Deal> = (0..num_deals).map(|_| Deal::random(&mut rng)).collect();

    // Flatten to (deal_idx, rotation) tasks.
    let tasks: Vec<(usize, usize)> = (0..num_deals)
        .flat_map(|d| (0..4).map(move |r| (d, r)))
        .collect();

    let results: Vec<(PassDirection, HandAgg)> = tasks
        .par_iter()
        .map(|&(deal_idx, rotation)| {
            let deal = deals[deal_idx].rotated(rotation);
            let pass_dir = match (deal_idx + rotation) % 4 {
                0 => PassDirection::Left,
                1 => PassDirection::Right,
                2 => PassDirection::Across,
                _ => PassDirection::Hold,
            };
            let bots: [&dyn Bot; 4] = [challenger, defender, defender, defender];
            let (delta, moon_shooter, qs_taker) = rules.play_hand(bots, deal, pass_dir, [0; 4]);
            let chal = f64::from(delta[0]);
            let def_mean = delta[1..].iter().map(|&s| f64::from(s)).sum::<f64>() / 3.0;
            let agg = HandAgg {
                diff: chal - def_mean,
                chal_pts: chal,
                def_pts_mean: def_mean,
                chal_qs: f64::from(qs_taker == 0),
                def_qs_count: f64::from(qs_taker != 0),
                chal_moon: u32::from(moon_shooter == Some(0)),
                def_moons: u32::from(moon_shooter.is_some_and(|p| p != 0)),
            };
            (pass_dir, agg)
        })
        .collect();

    let all: Vec<HandAgg> = results.iter().map(|(_, a)| *a).collect();
    let (mean_diff, se, ci_low, ci_high, chal_avg, def_avg, chal_qs, def_qs, _, _) =
        summarise_hands(&all);
    let moons_challenger: u32 = all.iter().map(|a| a.chal_moon).sum();
    let moons_defenders: u32 = all.iter().map(|a| a.def_moons).sum();

    let by_pass_dir = std::array::from_fn(|i| {
        let dir = match i {
            0 => PassDirection::Left,
            1 => PassDirection::Right,
            2 => PassDirection::Across,
            _ => PassDirection::Hold,
        };
        let bucket: Vec<HandAgg> = results
            .iter()
            .filter(|(d, _)| pass_dir_index(*d) == i)
            .map(|(_, a)| *a)
            .collect();
        let (md, bse, blo, bhi, bchal, bdef, bchal_qs, bdef_qs, _, _) = summarise_hands(&bucket);
        PassDirStats {
            pass_dir: dir,
            hands: bucket.len(),
            mean_diff: md,
            se: bse,
            ci_low: blo,
            ci_high: bhi,
            challenger_avg_pts: bchal,
            defender_avg_pts: bdef,
            challenger_qs_rate: bchal_qs,
            defender_qs_rate: bdef_qs,
            moons_challenger: bucket.iter().map(|a| a.chal_moon).sum(),
            moons_defenders: bucket.iter().map(|a| a.def_moons).sum(),
        }
    });

    SingleHandReport {
        challenger_name: challenger.name().to_string(),
        defender_name: defender.name().to_string(),
        num_deals,
        total_hands: results.len(),
        mean_diff,
        se,
        ci_low,
        ci_high,
        challenger_avg_pts: chal_avg,
        defender_avg_pts: def_avg,
        challenger_qs_rate: chal_qs,
        defender_qs_rate: def_qs,
        moons_challenger,
        moons_defenders,
        by_pass_dir,
    }
}

// ---------------------------------------------------------------------------
// 3. Diagnostics
// ---------------------------------------------------------------------------

/// One of the target's worst hands (took >= 13 raw points or suffered a moon).
#[derive(Clone, Debug, Serialize)]
pub struct BlunderHand {
    pub initial_hand: CardSet,
    pub pass_dir: PassDirection,
    pub passed_cards: CardSet,
    pub received_cards: CardSet,
    /// Raw (pre-moon) points for all four seats in this hand.
    pub raw_points: [u8; 4],
    /// Target's raw points in this hand.
    pub target_raw_points: u8,
    /// Target's scored points in this hand (after moon adjustment).
    pub scored_points_target: u8,
    /// Match scores before this hand.
    pub match_scores: [i16; 4],
    /// Compact trick-by-trick log, e.g. `T0: 0>2 2C 5C 9C KC (+0); ...`.
    pub log: String,
}

/// Rich failure / action diagnostics for one target bot.
#[derive(Clone, Debug, Serialize)]
pub struct DiagnosticsReport {
    pub target_name: String,
    pub opponents_name: String,
    pub num_matches: usize,
    pub total_hands: usize,
    pub target_wins: usize,
    pub win_rate: f64,
    pub qs_taken_when_holding_qs: u32,
    /// Target took Q♠ in a hand where it did not hold Q♠ (caught by Q♠).
    pub qs_taken_when_not_holding_qs: u32,
    pub qs_taken_by_pass_dir: [u32; 4],
    pub moons_made: u32,
    pub moons_suffered: u32,
    /// Hands where the target took 18..=25 raw points (failed moon attempts).
    pub failed_moon_attempts: u32,
    pub avg_pts_by_pass_dir: [f64; 4],
    /// Matches lost after entering the final hand 1st or within 10 of 1st.
    pub endgame_close_losses: u32,
    /// Hands where the 4th-place player took points to reach >= 100 while
    /// the target was not in 1st place.
    pub endgame_bust_helps: u32,
    /// Mean scored points in hands where the target won trick 0.
    pub trick0_avg_pts_after_winning_trick0: f64,
    /// Fraction of hands where the target won trick 0.
    pub trick0_win_rate: f64,
    /// Top 10 worst hands (target >= 13 raw points or suffered a moon).
    pub worst_hands: Vec<BlunderHand>,
}

impl DiagnosticsReport {
    pub fn print_report(&self) {
        println!(
            "=== Diagnostics: {} vs {} ===",
            self.target_name, self.opponents_name
        );
        println!(
            "Matches: {}  Hands: {}  Wins: {} ({:.1}%)",
            self.num_matches,
            self.total_hands,
            self.target_wins,
            self.win_rate * 100.0
        );
        println!(
            "Q♠ taken: holding {}  vs  not holding (caught) {}",
            self.qs_taken_when_holding_qs, self.qs_taken_when_not_holding_qs
        );
        println!(
            "Q♠ taken by pass dir [L/R/A/H]: {:?}",
            self.qs_taken_by_pass_dir
        );
        println!(
            "Moons made: {}  suffered: {}  failed attempts (18-25 pts): {}",
            self.moons_made, self.moons_suffered, self.failed_moon_attempts
        );
        println!("Avg scored pts by pass dir [L/R/A/H]: {:?}", self.avg_pts_by_pass_dir);
        println!("Endgame close losses: {}", self.endgame_close_losses);
        println!("Endgame bust helps: {}", self.endgame_bust_helps);
        println!(
            "Trick 0: win rate {:.1}%  avg pts after winning trick 0: {:.3}",
            self.trick0_win_rate * 100.0,
            self.trick0_avg_pts_after_winning_trick0
        );
        if !self.worst_hands.is_empty() {
            println!("Worst hands (top {}):", self.worst_hands.len());
            for (i, h) in self.worst_hands.iter().enumerate() {
                println!(
                    "  {}. pass={} raw_target={} scored_target={} pre_scores={:?} initial={} passed={} received={}",
                    i + 1,
                    pass_dir_name(h.pass_dir),
                    h.target_raw_points,
                    h.scored_points_target,
                    h.match_scores,
                    h.initial_hand,
                    h.passed_cards,
                    h.received_cards
                );
                println!("     {}", h.log);
            }
        }
    }
}

#[derive(Default)]
struct MatchDiag {
    hands: usize,
    won: bool,
    qs_holding: u32,
    qs_not_holding: u32,
    qs_by_pass: [u32; 4],
    moons_made: u32,
    moons_suffered: u32,
    failed_moons: u32,
    pts_sum_by_pass: [f64; 4],
    pts_count_by_pass: [u32; 4],
    close_loss: bool,
    bust_helps: u32,
    trick0_wins: u32,
    trick0_pts_sum: f64,
    worst: Vec<BlunderHand>,
}

fn trick_log(state: &crate::core::HandState) -> String {
    let mut parts = Vec::with_capacity(state.history_len as usize);
    for i in 0..state.history_len as usize {
        let t = &state.history[i];
        let cards: Vec<String> = t.cards.iter().map(|c| c.to_string()).collect();
        parts.push(format!("T{}: {}>{} {} (+{})", i, t.leader, t.winner, cards.join(" "), t.points));
    }
    parts.join("; ")
}

/// Play one full 100-point match for the target at seat 0 and collect
/// diagnostics for that match.
fn run_one_diagnostic_match(
    match_idx: usize,
    target: &dyn Bot,
    opponents: &dyn Bot,
    seed: u64,
) -> MatchDiag {
    let rotation = match_idx % 4;
    let mut rng = SmallRng::seed_from_u64(seed ^ (match_idx as u64).wrapping_mul(SEED_MIX).wrapping_add(0xD1A6));
    let bots: [&dyn Bot; 4] = [target, opponents, opponents, opponents];

    let mut scores = [0i16; 4];
    let mut hand_idx = 0usize;
    let mut diag = MatchDiag::default();

    loop {
        let deal = Deal::random(&mut rng).rotated(rotation);
        let pass_dir = PassDirection::from_hand_index(hand_idx);
        let pre_scores = scores;
        let (state, outcome) = play_hand(deal, pass_dir, scores, DEFAULT_TARGET_SCORE, bots);
        diag.hands += 1;

        let target_raw = outcome.raw_points[0];
        let target_scored = outcome.scored_points[0];

        // --- Q♠ diagnostics (holding = held after the pass, i.e. at trick 0).
        if outcome.qs_taker == 0 {
            let post_pass = CardSet(
                (state.initial_hands[0].0 & !state.passed[0].0) | state.received[0].0,
            );
            if post_pass.has_qs() {
                diag.qs_holding += 1;
            } else {
                diag.qs_not_holding += 1;
            }
            diag.qs_by_pass[pass_dir_index(pass_dir)] += 1;
        }

        // --- Moon diagnostics.
        let suffered_moon = outcome.moon_shooter.is_some_and(|m| m != 0);
        if outcome.moon_shooter == Some(0) {
            diag.moons_made += 1;
        }
        if suffered_moon {
            diag.moons_suffered += 1;
        }
        if (18..=25).contains(&target_raw) {
            diag.failed_moons += 1;
        }

        // --- Points by pass direction (scored points).
        let pidx = pass_dir_index(pass_dir);
        diag.pts_sum_by_pass[pidx] += target_scored as f64;
        diag.pts_count_by_pass[pidx] += 1;

        // --- Trick 0.
        if state.history_len >= 1 && state.history[0].winner == 0 {
            diag.trick0_wins += 1;
            diag.trick0_pts_sum += target_scored as f64;
        }

        // --- Endgame bust help: unique 4th-place player took points and
        // reached >= 100 while the target was not in 1st place.
        {
            let min_pre = pre_scores.iter().copied().min().unwrap_or(0);
            let target_is_first = pre_scores[0] == min_pre;
            if !target_is_first {
                let max_pre = pre_scores.iter().copied().max().unwrap_or(0);
                let fourth: Vec<usize> = (0..4).filter(|&s| s != 0 && pre_scores[s] == max_pre).collect();
                if fourth.len() == 1 {
                    let seat = fourth[0];
                    let gained = outcome.scored_points[seat] as i16;
                    if gained > 0 && pre_scores[seat] + gained >= DEFAULT_TARGET_SCORE as i16 {
                        diag.bust_helps += 1;
                    }
                }
            }
        }

        // --- Worst hands.
        if target_raw >= 13 || suffered_moon {
            diag.worst.push(BlunderHand {
                initial_hand: state.initial_hands[0],
                pass_dir,
                passed_cards: state.passed[0],
                received_cards: state.received[0],
                raw_points: outcome.raw_points,
                target_raw_points: target_raw,
                scored_points_target: target_scored,
                match_scores: pre_scores,
                log: trick_log(&state),
            });
        }

        for p in 0..4 {
            scores[p] = scores[p].saturating_add(outcome.scored_points[p] as i16);
        }
        hand_idx += 1;

        if let Some(winner) = match_winner(scores, DEFAULT_TARGET_SCORE) {
            diag.won = winner == 0;
            // Close loss: entered this final hand 1st or within 10 of 1st.
            let min_pre = pre_scores.iter().copied().min().unwrap_or(0);
            if !diag.won && pre_scores[0] <= min_pre.saturating_add(10) {
                diag.close_loss = true;
            }
            break;
        }
    }

    diag
}

/// Play `num_matches` full 100-point matches and collect rich diagnostics
/// for `target` (seat 0, rotating across matches).
pub fn run_diagnostics(
    target: &dyn Bot,
    opponents: &dyn Bot,
    num_matches: usize,
    seed: u64,
) -> DiagnosticsReport {
    let per_match: Vec<MatchDiag> = (0..num_matches)
        .into_par_iter()
        .map(|m| run_one_diagnostic_match(m, target, opponents, seed))
        .collect();

    let mut total_hands = 0usize;
    let mut target_wins = 0usize;
    let mut qs_holding = 0u32;
    let mut qs_not_holding = 0u32;
    let mut qs_by_pass = [0u32; 4];
    let mut moons_made = 0u32;
    let mut moons_suffered = 0u32;
    let mut failed_moons = 0u32;
    let mut pts_sum = [0f64; 4];
    let mut pts_count = [0u32; 4];
    let mut close_losses = 0u32;
    let mut bust_helps = 0u32;
    let mut trick0_wins = 0u32;
    let mut trick0_pts_sum = 0f64;
    let mut worst: Vec<BlunderHand> = Vec::new();

    for d in &per_match {
        total_hands += d.hands;
        if d.won {
            target_wins += 1;
        }
        qs_holding += d.qs_holding;
        qs_not_holding += d.qs_not_holding;
        for i in 0..4 {
            qs_by_pass[i] += d.qs_by_pass[i];
            pts_sum[i] += d.pts_sum_by_pass[i];
            pts_count[i] += d.pts_count_by_pass[i];
        }
        moons_made += d.moons_made;
        moons_suffered += d.moons_suffered;
        failed_moons += d.failed_moons;
        if d.close_loss {
            close_losses += 1;
        }
        bust_helps += d.bust_helps;
        trick0_wins += d.trick0_wins;
        trick0_pts_sum += d.trick0_pts_sum;
        worst.extend(d.worst.iter().cloned());
    }

    worst.sort_by(|a, b| {
        b.scored_points_target
            .cmp(&a.scored_points_target)
            .then_with(|| b.target_raw_points.cmp(&a.target_raw_points))
    });
    worst.truncate(10);

    let avg_pts_by_pass_dir = std::array::from_fn(|i| {
        if pts_count[i] == 0 { 0.0 } else { pts_sum[i] / pts_count[i] as f64 }
    });

    DiagnosticsReport {
        target_name: target.name().to_string(),
        opponents_name: opponents.name().to_string(),
        num_matches,
        total_hands,
        target_wins,
        win_rate: if num_matches == 0 { 0.0 } else { target_wins as f64 / num_matches as f64 },
        qs_taken_when_holding_qs: qs_holding,
        qs_taken_when_not_holding_qs: qs_not_holding,
        qs_taken_by_pass_dir: qs_by_pass,
        moons_made,
        moons_suffered,
        failed_moon_attempts: failed_moons,
        avg_pts_by_pass_dir,
        endgame_close_losses: close_losses,
        endgame_bust_helps: bust_helps,
        trick0_avg_pts_after_winning_trick0: if trick0_wins == 0 {
            0.0
        } else {
            trick0_pts_sum / trick0_wins as f64
        },
        trick0_win_rate: if total_hands == 0 { 0.0 } else { trick0_wins as f64 / total_hands as f64 },
        worst_hands: worst,
    }
}

// ---------------------------------------------------------------------------
// 4. Empirical Outcome Collector (for Exact Markov DP Utility Calibration)
// ---------------------------------------------------------------------------

/// Play `num_hands` self-play hands across all 4 pass directions in parallel and return
/// the exact empirical probability distribution over sorted scored hand outcomes `[u8; 4]`
/// (the 220 integer partitions of 26 plus `[0, 26, 26, 26]` for Shooting the Moon).
pub fn collect_empirical_outcomes(
    bot: &dyn Bot,
    num_hands: usize,
    seed: u64,
) -> Vec<([u8; 4], f64)> {
    use std::collections::HashMap;
    let bots: [&dyn Bot; 4] = [bot, bot, bot, bot];
    let counts = (0..num_hands)
        .into_par_iter()
        .fold(HashMap::<[u8; 4], u64>::new, |mut acc, idx| {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((idx as u64).wrapping_mul(SEED_MIX)),
            );
            let deal = Deal::random(&mut rng);
            let pass_dir = PassDirection::from_hand_index(idx);
            let (_st, out) = play_hand(deal, pass_dir, [0, 0, 0, 0], DEFAULT_TARGET_SCORE, bots);
            let mut s = out.scored_points;
            s.sort_unstable();
            *acc.entry(s).or_insert(0) += 1;
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });

    let total = counts.values().sum::<u64>().max(1) as f64;
    let mut out: Vec<([u8; 4], f64)> = counts
        .into_iter()
        .map(|(k, v)| (k, v as f64 / total))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

// ---------------------------------------------------------------------------
// 5. Move & Pass EV-Regret Forensics (`ironheart diff`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct BucketRegret {
    pub bucket: String,
    pub decisions: usize,
    pub disagreements: usize,
    pub agreement_rate: f64,
    pub total_regret: f64,
    pub mean_regret: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegretEvent {
    pub match_idx: usize,
    pub hand_idx: usize,
    pub bucket: String,
    pub trick_idx: u8,
    pub pre_scores: [i16; 4],
    pub hand_pts: [u8; 4],
    pub hand: String,
    pub trick: String,
    pub student_choice: String,
    pub teacher_choice: String,
    pub teacher_reason: String,
    pub student_ev: f32,
    pub teacher_ev: f32,
    pub regret: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct DiffReport {
    pub student_name: String,
    pub teacher_name: String,
    pub opponents_name: String,
    pub num_matches: usize,
    pub total_decisions: usize,
    pub total_disagreements: usize,
    pub overall_agreement_rate: f64,
    pub total_regret_per_match: f64,
    pub endgame_regret_per_match: f64,
    pub buckets: Vec<BucketRegret>,
    pub top_regrets: Vec<RegretEvent>,
}

impl DiffReport {
    pub fn print_report(&self) {
        println!(
            "=== Move & Pass Diff: student={} vs teacher={} (opp={}) ===",
            self.student_name, self.teacher_name, self.opponents_name
        );
        println!(
            "Matches: {}  Decisions: {}  Agreement: {:.2}%  Regret/match: {:.2} EV pts (Endgame: {:.2})",
            self.num_matches,
            self.total_decisions,
            self.overall_agreement_rate * 100.0,
            self.total_regret_per_match,
            self.endgame_regret_per_match
        );
        println!("Regret breakdown by phase:");
        for b in &self.buckets {
            if b.decisions > 0 {
                println!(
                    "  {:<14} dec={:>5}  agree={:>5.1}%  total_reg={:>7.1}  mean_reg={:.3}",
                    b.bucket,
                    b.decisions,
                    b.agreement_rate * 100.0,
                    b.total_regret,
                    b.mean_regret
                );
            }
        }
        println!("Top {} highest-regret blunders:", self.top_regrets.len());
        for (i, e) in self.top_regrets.iter().enumerate() {
            println!(
                "  {:>2}. [{}] M{} H{} T{} scores={:?} hpts={:?} regret={:+.2} | stu={} ({:.2}) vs tea={} ({:.2}) [{}] | hand={} | trick={}",
                i + 1,
                e.bucket,
                e.match_idx,
                e.hand_idx,
                e.trick_idx,
                e.pre_scores,
                e.hand_pts,
                e.regret,
                e.student_choice,
                e.student_ev,
                e.teacher_choice,
                e.teacher_ev,
                e.teacher_reason,
                e.hand,
                e.trick
            );
        }
    }
}

/// Compare `student` against `teacher` decision-by-decision across `num_matches`
/// (with `student` at seat 0 vs 3x `opponents`), surfacing exact EV regret by phase
/// and the worst concrete blunders so development never gets locked into a blind spot.
pub fn run_move_diff(
    student: &dyn Bot,
    teacher: &dyn Bot,
    teacher_gm: Option<&crate::search::GrandmasterBot>,
    opponents: &dyn Bot,
    num_matches: usize,
    top_n: usize,
    seed: u64,
) -> DiffReport {
    use crate::core::HandState;

    const BUCKET_NAMES: [&str; 8] = [
        "Pass-Left",
        "Pass-Right",
        "Pass-Across",
        "Lead-Early",
        "Lead-Late",
        "Follow-2nd3rd",
        "Follow-4th",
        "Slough",
    ];

    struct MatchAcc {
        dec: [usize; 8],
        dis: [usize; 8],
        reg: [f64; 8],
        endgame_reg: f64,
        events: Vec<RegretEvent>,
    }

    let per_match: Vec<MatchAcc> = (0..num_matches)
        .into_par_iter()
        .map(|m_idx| {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((m_idx as u64).wrapping_mul(SEED_MIX)) ^ 0xD1FF_BEEF,
            );
            let mut scores = [0i16; 4];
            let mut hand_idx = 0usize;
            let mut acc = MatchAcc {
                dec: [0; 8],
                dis: [0; 8],
                reg: [0.0; 8],
                endgame_reg: 0.0,
                events: Vec::new(),
            };

            while match_winner(scores, DEFAULT_TARGET_SCORE).is_none() && hand_idx < 40 {
                let deal = Deal::random(&mut rng);
                let pass_dir = PassDirection::from_hand_index(hand_idx);
                let mut state = HandState::new(deal, pass_dir, scores, DEFAULT_TARGET_SCORE);
                let is_endgame = scores.iter().copied().max().unwrap_or(0) >= 75;

                // Pass phase
                if pass_dir != PassDirection::Hold {
                    let mut passes = [[crate::core::Card::TWO_CLUBS; 3]; 4];
                    let stu_pass = student.choose_pass(
                        0,
                        state.hands[0],
                        pass_dir,
                        scores,
                        DEFAULT_TARGET_SCORE,
                    );
                    passes[0] = stu_pass;
                    for p in 1..4 {
                        passes[p] = opponents.choose_pass(
                            p,
                            state.hands[p],
                            pass_dir,
                            scores,
                            DEFAULT_TARGET_SCORE,
                        );
                    }
                    let stu_pass_set = CardSet(
                        stu_pass[0].bit() | stu_pass[1].bit() | stu_pass[2].bit(),
                    );

                    let evals = if let Some(gm) = teacher_gm {
                        gm.evaluate_pass_candidates(
                            state.hands[0],
                            pass_dir,
                            scores,
                            0,
                            DEFAULT_TARGET_SCORE,
                            Some(stu_pass_set),
                        )
                    } else {
                        teacher.explain_pass(
                            0,
                            state.hands[0],
                            pass_dir,
                            scores,
                            DEFAULT_TARGET_SCORE,
                        )
                    };

                    let b_idx = match pass_dir {
                        PassDirection::Left => 0,
                        PassDirection::Right => 1,
                        PassDirection::Across => 2,
                        PassDirection::Hold => 0,
                    };
                    acc.dec[b_idx] += 1;
                    if let Some(best) = evals.first() {
                        let best_set = CardSet(
                            best.cards[0].bit() | best.cards[1].bit() | best.cards[2].bit(),
                        );
                        if best_set != stu_pass_set {
                            acc.dis[b_idx] += 1;
                            let stu_ev = evals
                                .iter()
                                .find(|e| {
                                    CardSet(
                                        e.cards[0].bit() | e.cards[1].bit() | e.cards[2].bit(),
                                    ) == stu_pass_set
                                })
                                .map(|e| e.score)
                                .unwrap_or_else(|| {
                                    evals.last().map(|e| e.score).unwrap_or(best.score)
                                });
                            let regret = (best.score - stu_ev).max(0.0);
                            acc.reg[b_idx] += regret;
                            if is_endgame {
                                acc.endgame_reg += regret;
                            }
                            if regret >= 0.75 {
                                acc.events.push(RegretEvent {
                                    match_idx: m_idx,
                                    hand_idx,
                                    bucket: BUCKET_NAMES[b_idx].to_string(),
                                    trick_idx: 0,
                                    pre_scores: scores,
                                    hand_pts: [0; 4],
                                    hand: format!("{}", state.hands[0]),
                                    trick: format!("Pass {:?}", pass_dir),
                                    student_choice: format!("{}", stu_pass_set),
                                    teacher_choice: format!("{}", best_set),
                                    teacher_reason: best.reason.clone(),
                                    student_ev: stu_ev as f32,
                                    teacher_ev: best.score as f32,
                                    regret: regret as f32,
                                });
                            }
                        }
                    }
                    state.apply_passes(passes);
                }

                // Play phase (52 plies)
                while !state.is_finished() {
                    let seat = state.current_player();
                    let view = state.view_for(seat);
                    let card = if seat == 0 {
                        let legal = view.legal_moves();
                        let stu_card = student.choose_play(&view);
                        if legal.len() > 1 {
                            let b_idx = match view.trick_len {
                                0 => {
                                    if view.trick_idx < 6 {
                                        3
                                    } else {
                                        4
                                    }
                                }
                                1 | 2 => {
                                    if view.hand.has_suit(view.lead_suit().unwrap()) {
                                        5
                                    } else {
                                        7
                                    }
                                }
                                _ => {
                                    if view.hand.has_suit(view.lead_suit().unwrap()) {
                                        6
                                    } else {
                                        7
                                    }
                                }
                            };
                            acc.dec[b_idx] += 1;
                            let evals = teacher.explain_play(&view);
                            if let Some(best) = evals.first() {
                                if best.card != stu_card {
                                    let stu_ev = evals
                                        .iter()
                                        .find(|e| e.card == stu_card)
                                        .map(|e| e.score)
                                        .unwrap_or(best.score);
                                    let regret = (best.score - stu_ev).max(0.0);
                                    if regret > 0.05 {
                                        acc.dis[b_idx] += 1;
                                    }
                                    acc.reg[b_idx] += regret;
                                    if is_endgame {
                                        acc.endgame_reg += regret;
                                    }
                                    if regret >= 1.5 {
                                        let trick_s = (0..view.trick_len as usize)
                                            .map(|i| format!("{}", view.trick_cards[i]))
                                            .collect::<Vec<_>>()
                                            .join(" ");
                                        acc.events.push(RegretEvent {
                                            match_idx: m_idx,
                                            hand_idx,
                                            bucket: BUCKET_NAMES[b_idx].to_string(),
                                            trick_idx: view.trick_idx,
                                            pre_scores: scores,
                                            hand_pts: view.hand_points,
                                            hand: format!("{}", view.hand),
                                            trick: trick_s,
                                            student_choice: format!("{}", stu_card),
                                            teacher_choice: format!("{}", best.card),
                                            teacher_reason: best.reason.clone(),
                                            student_ev: stu_ev as f32,
                                            teacher_ev: best.score as f32,
                                            regret: regret as f32,
                                        });
                                    }
                                }
                            }
                        }
                        stu_card
                    } else {
                        opponents.choose_play(&view)
                    };
                    state.play_card(card);
                }

                let (scored, _) = crate::core::score_hand(state.hand_points);
                for p in 0..4 {
                    scores[p] = scores[p].saturating_add(scored[p] as i16);
                }
                hand_idx += 1;
            }
            acc
        })
        .collect();

    let mut dec = [0usize; 8];
    let mut dis = [0usize; 8];
    let mut reg = [0.0f64; 8];
    let mut endgame_reg = 0.0f64;
    let mut events = Vec::new();
    for m in per_match {
        for i in 0..8 {
            dec[i] += m.dec[i];
            dis[i] += m.dis[i];
            reg[i] += m.reg[i];
        }
        endgame_reg += m.endgame_reg;
        events.extend(m.events);
    }

    events.sort_by(|a, b| b.regret.total_cmp(&a.regret));
    events.truncate(top_n);

    let total_decisions: usize = dec.iter().sum();
    let total_disagreements: usize = dis.iter().sum();
    let total_regret: f64 = reg.iter().sum();
    let buckets: Vec<BucketRegret> = (0..8)
        .map(|i| BucketRegret {
            bucket: BUCKET_NAMES[i].to_string(),
            decisions: dec[i],
            disagreements: dis[i],
            agreement_rate: if dec[i] == 0 {
                1.0
            } else {
                1.0 - (dis[i] as f64 / dec[i] as f64)
            },
            total_regret: reg[i],
            mean_regret: if dec[i] == 0 {
                0.0
            } else {
                reg[i] / dec[i] as f64
            },
        })
        .collect();

    DiffReport {
        student_name: student.name().to_string(),
        teacher_name: teacher.name().to_string(),
        opponents_name: opponents.name().to_string(),
        num_matches,
        total_decisions,
        total_disagreements,
        overall_agreement_rate: if total_decisions == 0 {
            1.0
        } else {
            1.0 - (total_disagreements as f64 / total_decisions as f64)
        },
        total_regret_per_match: if num_matches == 0 {
            0.0
        } else {
            total_regret / num_matches as f64
        },
        endgame_regret_per_match: if num_matches == 0 {
            0.0
        } else {
            endgame_reg / num_matches as f64
        },
        buckets,
        top_regrets: events,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::{GreedyBot, RandomBot};

    #[test]
    fn elo_is_zero_at_baseline_and_monotone() {
        assert!(elo_delta(25.0, 100).abs() < 1e-9);
        assert!(elo_delta(50.0, 100) > 0.0);
        assert!(elo_delta(10.0, 100) < 0.0);
        assert!(elo_delta(100.0, 100).is_finite());
        assert!(elo_delta(0.0, 100).is_finite());
        assert_eq!(elo_delta(0.0, 0), 0.0);
    }

    #[test]
    fn mean_se_ci_basic() {
        let (mean, se, lo, hi) = mean_se_ci(&[1.0, 2.0, 3.0, 4.0]);
        assert!((mean - 2.5).abs() < 1e-12);
        assert!(se > 0.0);
        assert!(lo < mean && mean < hi);
        assert_eq!(mean_se_ci(&[]), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(mean_se_ci(&[7.0]), (7.0, 0.0, 7.0, 7.0));
    }

    #[test]
    fn playok_split_first_and_pairwise_utility() {
        let tied = ArenaMatch {
            final_scores: [-8, -8, 20, 75],
            ..Default::default()
        };
        assert_eq!(tied.first_place_credit(), 0.5);
        assert!((tied.pairwise_score() - 125.0 / 3.0).abs() < 1e-5);
        let second = ArenaMatch {
            final_scores: [10, 0, 20, 75],
            ..Default::default()
        };
        assert_eq!(second.first_place_credit(), 0.0);
        assert!((second.objective_share(MatchObjective::PlayOkPairwise) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn arena_scores_both_moon_choices() {
        use crate::core::Suit;
        let deal = Deal {
            hands: Suit::ALL.map(|s| CardSet(s.mask_bits())),
        };
        let rules = MatchRules {
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
        };
        // Seat zero has every club and takes all 13 tricks.
        let hand = |scores| rules.play_hand([&GreedyBot; 4], deal, PassDirection::Hold, scores);
        assert_eq!(hand([50, 60, 65, 70]), ([0, 26, 26, 26], Some(0), 0));
        let scores = [28, 0, 35, 0];
        assert_eq!(hand(scores), ([-26, 0, 0, 0], Some(0), 0));
        let plus_only = MatchRules {
            allow_moon_minus_26: false,
            ..rules
        };
        assert_eq!(
            plus_only
                .play_hand([&GreedyBot; 4], deal, PassDirection::Hold, scores)
                .0,
            [0, 26, 26, 26]
        );
    }

    #[test]
    fn classic_arena_matches_core_in_all_four_rotations() {
        let rules = MatchRules::classic(100);
        let mut rng = SmallRng::seed_from_u64(123);
        let deals: Vec<_> = (0..24).map(|_| Deal::random(&mut rng)).collect();
        for rotation in 0..4 {
            let bots: [&dyn Bot; 4] = [&GreedyBot; 4];
            let expected = crate::core::play_match(bots, 100, &deals, rotation, &mut rng.clone());
            let actual = rules.play_match(bots, &deals, rotation, &mut rng.clone());
            assert_eq!(actual.final_scores, expected.final_scores);
            assert_eq!(actual.hands_played, expected.hands_played);
            assert_eq!(actual.moons_shot, expected.moons_shot);
            assert_eq!(actual.qs_taken, expected.qs_taken);
            assert_eq!(actual.first_place_credit(), f64::from(expected.winner == 0));
        }
    }

    #[test]
    fn challenger_benchmark_shapes() {
        let greedy = GreedyBot;
        let random = RandomBot::new(7);
        let report = run_challenger_benchmark(&greedy, &random, 2, DEFAULT_TARGET_SCORE, 123);
        assert_eq!(report.stats.total_matches, 8);
        assert_eq!(report.sets.len(), 2);
        assert!(report.sets.iter().all(|s| s.matches == 4));
        assert!((0.0..=1.0).contains(&report.stats.win_rate));
        assert!(report.stats.ci_low <= report.stats.ci_high);
        assert!(report.stats.ci_low >= 0.0 && report.stats.ci_high <= 1.0);
        assert!(report.stats.avg_hands_per_match > 0.0);
        // Q♠ rates are per-seat rates in [0, 1].
        assert!((0.0..=1.0).contains(&report.stats.qs_rate_challenger));
        assert!((0.0..=1.0).contains(&report.stats.qs_rate_defenders));
        // Serialises.
        let json = serde_json::to_string(&report).expect("report serialises");
        assert!(json.contains("win_rate"));
    }

    #[test]
    fn challenger_benchmark_empty_sets() {
        let greedy = GreedyBot;
        let random = RandomBot::new(1);
        let report = run_challenger_benchmark(&greedy, &random, 0, DEFAULT_TARGET_SCORE, 1);
        assert_eq!(report.stats.total_matches, 0);
        assert_eq!(report.stats.win_rate, 0.0);
        assert_eq!(report.stats.elo_delta, 0.0);
    }

    #[test]
    fn single_hand_benchmark_shapes() {
        let greedy = GreedyBot;
        let random = RandomBot::new(3);
        let report = run_single_hand_benchmark(&greedy, &random, 8, 99);
        assert_eq!(report.total_hands, 32);
        assert_eq!(report.by_pass_dir.iter().map(|b| b.hands).sum::<usize>(), 32);
        assert!(report.by_pass_dir.iter().all(|b| b.hands == 8));
        assert!(report.ci_low <= report.mean_diff && report.mean_diff <= report.ci_high);
        assert!(report.se >= 0.0);
        // Total scored table points per hand is 26, or 78 (+52) whenever a moon is shot.
        let total_avg = report.challenger_avg_pts + 3.0 * report.defender_avg_pts;
        let expected_avg = 26.0
            + 52.0 * ((report.moons_challenger + report.moons_defenders) as f64)
                / (report.total_hands as f64);
        assert!((total_avg - expected_avg).abs() < 1e-9, "avg total {total_avg} vs {expected_avg}");
        let json = serde_json::to_string(&report).expect("report serialises");
        assert!(json.contains("mean_diff"));
    }

    #[test]
    fn diagnostics_shapes() {
        let greedy = GreedyBot;
        let random = RandomBot::new(5);
        let report = run_diagnostics(&greedy, &random, 4, 42);
        assert_eq!(report.num_matches, 4);
        assert!(report.total_hands > 0);
        assert!((0.0..=1.0).contains(&report.win_rate));
        // Every hand has exactly one Q♠ taker; target split must not exceed hands.
        assert!(report.qs_taken_when_holding_qs + report.qs_taken_when_not_holding_qs <= report.total_hands as u32);
        assert_eq!(
            report.qs_taken_by_pass_dir.iter().sum::<u32>(),
            report.qs_taken_when_holding_qs + report.qs_taken_when_not_holding_qs
        );
        assert!(report.worst_hands.len() <= 10);
        for h in &report.worst_hands {
            assert!(h.target_raw_points >= 13 || h.raw_points.iter().any(|&p| p == 26));
            assert!(!h.log.is_empty());
        }
        assert!((0.0..=1.0).contains(&report.trick0_win_rate));
        let json = serde_json::to_string(&report).expect("report serialises");
        assert!(json.contains("qs_taken_when_holding_qs"));
    }
}
