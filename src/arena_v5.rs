//! Single-threaded, matched-clock duplicate matches. The statistical unit is
//! one family of four focal seat rotations, with its own sequence of deals.
pub mod wta;

use crate::bots::nnue::{PassRankerNet, PlayPolicyValueNet, UtilityExpectationCache};
use crate::bots::{HeuristicBot, HeuristicWeights};
use crate::core::*;
use crate::dataset::NeuralModels;
use crate::ml::{
    ihbn::IhbnModel,
    obs::{CanonicalObs, ModelRules},
};
use crate::search::is_search::{self, *};
use crate::search::neural_belief::PreparedBelief;
use crate::search::pimc::rollout_observation;
use crate::search::{GrandmasterBot, PimcConfig};
use VariantMode::*;
use clap::{Args, ValueEnum};
use rand::{Rng, SeedableRng, rngs::SmallRng};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BOOTSTRAPS: usize = 10_000;
const PRIMARY_MS: u64 = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
pub enum Rules {
    #[value(name = "playok75")]
    PlayOk75Wta,
    #[value(name = "playok75_pairwise")]
    PlayOk75Pairwise,
    #[value(name = "cardgames100")]
    CardGames100Wta,
}
impl Rules {
    fn target(self) -> u16 {
        match self {
            Self::PlayOk75Wta | Self::PlayOk75Pairwise => 75,
            Self::CardGames100Wta => 100,
        }
    }
    fn objective(self) -> MatchObjective {
        match self {
            Self::PlayOk75Pairwise => MatchObjective::PlayOkPairwise,
            Self::PlayOk75Wta => MatchObjective::PlayOkSharedFirst,
            Self::CardGames100Wta => MatchObjective::WinnerTakeAll,
        }
    }
    fn minus(self) -> bool {
        self != Self::CardGames100Wta
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
pub enum Pool {
    Development,
    Final,
}
impl Pool {
    fn family(self, i: usize) -> u64 {
        // Disjoint input domains of a permutation, even if both pools use the same index.
        mix(2 * i as u64 + u64::from(self == Self::Final))
    }
}

/// Pre-pass private inputs exclude other hands and the pre-pass 2-club leader.
pub trait PassProvider {
    fn pass(
        &self,
        seat: usize,
        hand: CardSet,
        dir: PassDirection,
        scores: [i16; 4],
        rules: Rules,
    ) -> [Card; 3];
}
impl PassProvider for HeuristicBot {
    fn pass(
        &self,
        seat: usize,
        hand: CardSet,
        dir: PassDirection,
        scores: [i16; 4],
        rules: Rules,
    ) -> [Card; 3] {
        self.choose_pass_for(PassView {
            seat,
            hand,
            pass_dir: dir,
            match_scores: scores,
            target_score: rules.target(),
            objective: rules.objective(),
            allow_moon_minus_26: rules.minus(),
            qs_breaks_hearts: rules.minus(),
        })
    }
}

struct ArenaBelief {
    net: Option<Arc<IhbnModel>>,
    mh: Wave1MhBeliefProvider,
}

impl BeliefProvider for ArenaBelief {
    type Error = &'static str;

    fn prepare<'a>(
        &'a self,
        view: &'a PlayerView,
    ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error> {
        let draw: Box<dyn Fn(u64) -> [CardSet; 4] + 'a> = match self.net.as_ref().and_then(|net| {
            PreparedBelief::prepare_with_model(view, net, ModelRules::from_u32(net.rules_id)?).ok()
        }) {
            Some(prepared) => {
                Box::new(move |seed| prepared.sample(&mut SmallRng::seed_from_u64(seed)).hands)
            }
            None => Box::new(self.mh.prepare(view)?),
        };
        Ok(draw)
    }
}

struct ArenaPlay {
    net: Option<Arc<PlayPolicyValueNet>>,
    value_only: bool,
    heuristic: Wave1HeuristicProvider,
    cache: Mutex<Option<UtilityExpectationCache>>,
}
impl PolicyValueProvider for ArenaPlay {
    fn policy_scores(&self, view: &PlayerView) -> [f32; 52] {
        if self.value_only {
            return self.heuristic.policy_scores(view);
        }
        match &self.net {
            Some(net) => {
                let obs = rollout_observation(view, net.rules);
                net.policy_logits_for_obs(&obs, &net.trunk(&obs))
            }
            None => self.heuristic.policy_scores(view),
        }
    }
    fn value_u01(&self, view: &PlayerView) -> f32 {
        let Some(net) = &self.net else {
            return self.heuristic.value_u01(view);
        };
        let mut guard = self.cache.lock().unwrap();
        if guard.as_ref().is_none_or(|c| !c.matches_view(view)) {
            *guard = Some(UtilityExpectationCache::for_view(view));
        }
        net.policy_value(
            &rollout_observation(view, net.rules),
            guard.as_ref().unwrap(),
            view.seat,
        )
        .value_rel[0]
    }
}

struct ArenaPass {
    net: Option<Arc<PassRankerNet>>,
    heuristic: HeuristicBot,
}
impl PassProvider for ArenaPass {
    fn pass(
        &self,
        seat: usize,
        hand: CardSet,
        dir: PassDirection,
        scores: [i16; 4],
        rules: Rules,
    ) -> [Card; 3] {
        match &self.net {
            Some(net) => net
                .score_all(&CanonicalObs::from_pass_hand(
                    seat,
                    hand,
                    dir,
                    scores,
                    rules.target(),
                    net.rules,
                ))
                .best_cards
                .map(Card),
            None => self.heuristic.pass(seat, hand, dir, scores, rules),
        }
    }
}

/// An integration supplies a single frozen model bundle, validated against the
/// rules at load. All arms C..H and the neural PIMC opponent share its weights.
pub struct Models<B, P, S> {
    pub belief: B,
    pub play: P,
    pub pass: S,
    pub rules: Rules,
    pub checkpoint_id: String,
    /// All three providers use frozen neural checkpoints.
    pub neural: bool,
}

#[derive(Args, Debug)]
pub struct ArenaArgs {
    /// Number of independent four-rotation families per clock.
    #[arg(long, default_value_t = 1)]
    pub families: usize,
    /// Global index of the first duplicate family in this shard.
    #[arg(long, default_value_t = 0)]
    pub first_family: usize,
    /// Belief checkpoint (.ihbn) for B through H.
    #[arg(long)]
    pub belief_model: Option<PathBuf>,
    /// Play/value checkpoint (.ihbn) for C through H.
    #[arg(long)]
    pub play_model: Option<PathBuf>,
    /// Use Wave1HeuristicProvider (gen8) for policy_scores while using --play-model for value_u01.
    #[arg(long)]
    pub value_only_play_model: bool,
    /// Pass ranker checkpoint (.ihbn) for C through H.
    #[arg(long)]
    pub pass_model: Option<PathBuf>,
    /// Comma-separated subset of 10,25,50. Primary clock is always 25 ms.
    #[arg(long, value_delimiter = ',', default_value = "25")]
    pub clocks: Vec<u64>,
    /// Comma-separated variant letters. C is always included as the paired reference.
    #[arg(long, value_delimiter = ',', default_value = "A,B,C,D,E,F,G,H")]
    pub variants: Vec<char>,
    #[arg(long, value_enum, default_value = "playok75")]
    pub rules: Rules,
    #[arg(long, value_enum, default_value = "development")]
    pub pool: Pool,
    /// Sample variance of development F-C family differences at the primary clock.
    #[arg(long)]
    pub development_variance: Option<f64>,
    /// Load a p95 table calibrated for this device and provider bundle.
    #[arg(long)]
    pub cost_table: Option<PathBuf>,
    /// Measure all four cost strata on development roots and write the table, then exit.
    #[arg(long, conflicts_with = "cost_table")]
    pub calibrate_costs: Option<PathBuf>,
    #[arg(long, default_value_t = 100)]
    pub calibration_samples: usize,
}

pub struct ArenaConfig {
    pub first_family: usize,
    pub families: usize,
    pub clocks: Vec<u64>,
    pub variants: Vec<VariantMode>,
    pub rules: Rules,
    pub pool: Pool,
    pub development_variance: Option<f64>,
    pub costs: CostTable,
}

fn family_indices(first: usize, count: usize) -> Result<std::ops::Range<usize>, String> {
    let end = first.checked_add(count).ok_or("family range overflows")?;
    if count == 0 || (end - 1) as u64 > u64::MAX / 2 {
        return Err("empty family range or index outside seed domain".into());
    }
    Ok(first..end)
}

pub fn powered_family_count(variance: f64) -> usize {
    // Two-sided alpha=.05, 80% power, paired gain=.005.
    (((1.95996398454_f64 + 0.84162123357).powi(2) * variance / 0.005_f64.powi(2)).ceil() as usize)
        .max(2000)
}

pub fn family_bootstrap(gains: &[f64], seed: u64) -> (f64, [f64; 2]) {
    assert!(!gains.is_empty());
    let n = gains.len();
    let mean = gains.iter().sum::<f64>() / n as f64;
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut draws = Vec::with_capacity(BOOTSTRAPS);
    for _ in 0..BOOTSTRAPS {
        let total: f64 = (0..n).map(|_| gains[rng.gen_range(0..n)]).sum();
        draws.push(total / n as f64);
    }
    draws.sort_unstable_by(f64::total_cmp);
    (mean, [draws[249], draws[9749]])
}

#[derive(Default)]
struct Counters {
    clocks: Vec<u64>,
    misses: usize,
    triggers: usize,
    supported: usize,
    branches: usize,
    changed: usize,
    fitted: usize,
}
impl Counters {
    fn add(&mut self, s: IsSearchStats) {
        self.clocks.push(s.elapsed_us);
        self.misses += usize::from(s.deadline_missed);
        self.triggers += usize::from(s.triggered);
        self.supported += s.supported_branches;
        self.branches += s.evaluation_branches;
        self.changed += s.changed_buckets;
        self.fitted += s.fitted_buckets;
    }
}

#[derive(Serialize)]
pub struct ArmReport {
    pub mode: VariantMode,
    pub matches: usize,
    pub decisions: usize,
    pub mean_paired_gain_vs_c: f64,
    pub family_bootstrap_95_ci: [f64; 2],
    pub deadline_miss_rate: f64,
    pub trigger_rate: f64,
    pub supported_bucket_mass: Option<f64>,
    pub followups_changed_frac: Option<f64>,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub family_scores: Vec<f64>,
    pub paired_family_variance: Option<f64>,
}
#[derive(Serialize)]
pub struct ClockReport {
    pub budget_ms: u64,
    pub arms: Vec<ArmReport>,
    pub recommended_final_families: Option<usize>,
    pub promote_f: Option<bool>,
}
#[derive(Serialize)]
pub struct ArenaReport {
    pub first_family: usize,
    pub rules_id: Rules,
    pub pool: Pool,
    pub checkpoint_id: String,
    /// All three providers use frozen neural checkpoints.
    pub neural: bool,
    pub families: usize,
    pub primary_ms: u64,
    pub bootstrap_resamples: usize,
    pub opponents: [&'static str; 3],
    pub costs: CostTable,
    pub clocks: Vec<ClockReport>,
}

struct Lineup<'a, B, P, S> {
    models: &'a Models<B, P, S>,
    wave1: GrandmasterBot,
    mh: Wave1MhBeliefProvider,
    heuristic: Wave1HeuristicProvider,
}
impl<'a, B: BeliefProvider, P: PolicyValueProvider, S: PassProvider> Lineup<'a, B, P, S> {
    fn new(models: &'a Models<B, P, S>) -> Self {
        Self {
            models,
            wave1: GrandmasterBot::new(
                "frozen Wave 1",
                HeuristicWeights::gen8_champion(),
                PimcConfig::standard(),
            ),
            mh: Default::default(),
            heuristic: Default::default(),
        }
    }
    fn play(&self, v: &PlayerView, cfg: &SearchConfig<'_>) -> Result<Decision, String> {
        match cfg.mode {
            A_Wave1Pimc => decide(v, &self.mh, &self.heuristic, cfg).map_err(str::to_owned),
            B_NeuralBelief => {
                decide(v, &self.models.belief, &self.heuristic, cfg).map_err(|e| e.to_string())
            }
            _ => decide(v, &self.models.belief, &self.models.play, cfg).map_err(|e| e.to_string()),
        }
    }
    fn run_match(
        &self,
        family: u64,
        focal: usize,
        mode: VariantMode,
        budget: Duration,
        costs: &CostTable,
        mut scores: [i16; 4],
        counters: &mut Counters,
    ) -> Result<f64, String> {
        let rules = self.models.rules;
        crate::search::endgame::with_thread_local_solver(self.wave1.cfg.endgame_node_limit, |s| {
            s.clear()
        });
        // Identical absolute-seat deals across rotations and across variants,
        // including extra hands when the counterfactual matches stop at different times.
        for hand in 0.. {
            let seed = mix(family.wrapping_add((hand as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let deal = Deal::random(&mut SmallRng::seed_from_u64(mix(seed ^ 0x4445414c)));
            let dir = PassDirection::from_hand_index(hand);
            let mut st = HandState::new_with_objective(
                deal,
                dir,
                scores,
                rules.target(),
                rules.objective(),
                rules.minus(),
            );
            // Rotate the frozen lineup against the deals. Every focal arm faces
            // precisely the same Wave 1 PIMC, neural PIMC, and heuristic opponents.
            let role = |seat| match (seat + 4 - focal) & 3 {
                0 => Some(mode),
                1 => Some(A_Wave1Pimc),
                2 => Some(C_Wave2Pimc),
                _ => None,
            };
            if dir != PassDirection::Hold {
                let passes = std::array::from_fn(|seat| match role(seat) {
                    Some(A_Wave1Pimc | B_NeuralBelief) => {
                        self.wave1.choose_pass_for(st.pass_view(seat))
                    }
                    None => self
                        .heuristic
                        .0
                        .pass(seat, st.hands[seat], dir, scores, rules),
                    _ => self
                        .models
                        .pass
                        .pass(seat, st.hands[seat], dir, scores, rules),
                });
                st.apply_passes(passes);
            }
            while !st.is_finished() {
                let seat = st.current_player();
                let view = st.view_for(seat);
                let card = if let Some(arm) = role(seat) {
                    let cfg = SearchConfig {
                        mode: arm,
                        seed: mix(
                            seed ^ ((focal * 256 + view.played.len() as usize * 4 + seat) as u64)
                        ),
                        budget,
                        costs,
                        wave1: &self.wave1,
                    };
                    let decision = self.play(&view, &cfg)?;
                    if seat == focal {
                        counters.add(decision.stats);
                    }
                    decision.card
                } else {
                    self.heuristic.0.choose_play(&view)
                };
                st.play_card(card);
            }
            scores = next_scores(scores, st.hand_points, rules);
            if match_is_terminal(scores, rules.target(), rules.objective()) {
                return Ok(f64::from(is_search::normalize(
                    match_scores_utility_for(scores, rules.target(), rules.objective())[focal],
                    rules.objective(),
                )));
            }
        }
        unreachable!()
    }
}

fn next_scores(scores: [i16; 4], points: [u8; 4], rules: Rules) -> [i16; 4] {
    let (delta, shooter) = score_hand(points);
    if let Some(s) = shooter.filter(|_| rules.minus()) {
        let (minus, plus) = moon_branch_scores(scores, s);
        return if choose_moon_option(scores, s, rules.target(), rules.objective()) < 0 {
            minus
        } else {
            plus
        };
    }
    std::array::from_fn(|i| scores[i].saturating_add(i16::from(delta[i])))
}

fn report(
    mode: VariantMode,
    scores: Vec<f64>,
    baseline: &[f64],
    mut counts: Counters,
) -> ArmReport {
    assert_eq!(scores.len(), baseline.len());
    let gains: Vec<_> = scores.iter().zip(baseline).map(|(s, b)| s - b).collect();
    let (gain, ci) = family_bootstrap(&gains, 0x3f61b282);
    let n = gains.len();
    let variance =
        (n > 1).then(|| gains.iter().map(|d| (d - gain).powi(2)).sum::<f64>() / (n - 1) as f64);
    counts.clocks.sort_unstable();
    let decisions = counts.clocks.len();
    let percentile = |p: usize| counts.clocks[(p * decisions).div_ceil(100) - 1];
    let ratio = |n, d| (d > 0).then(|| n as f64 / d as f64);
    ArmReport {
        mode,
        matches: scores.len() * 4,
        decisions,
        mean_paired_gain_vs_c: gain,
        family_bootstrap_95_ci: ci,
        deadline_miss_rate: counts.misses as f64 / decisions as f64,
        trigger_rate: counts.triggers as f64 / decisions as f64,
        supported_bucket_mass: ratio(counts.supported, counts.branches),
        followups_changed_frac: ratio(counts.changed, counts.fitted),
        p50_us: percentile(50),
        p95_us: percentile(95),
        p99_us: percentile(99),
        family_scores: scores,
        paired_family_variance: variance,
    }
}

pub fn run_arena<B: BeliefProvider, P: PolicyValueProvider, S: PassProvider>(
    cfg: &ArenaConfig,
    models: &Models<B, P, S>,
) -> Result<ArenaReport, String> {
    if cfg.rules != models.rules {
        return Err("checkpoint and arena rules differ".into());
    }
    if cfg.families == 0
        || cfg.clocks.is_empty()
        || cfg.variants.is_empty()
        || cfg.clocks.iter().any(|ms| ![10, 25, 50].contains(ms))
    {
        return Err("choose positive family count, variants, and clocks in 10,25,50".into());
    }
    let modes: Vec<_> = VariantMode::ALL
        .into_iter()
        .filter(|m| cfg.variants.contains(m) || *m == C_Wave2Pimc)
        .collect();
    let mut complete_final = false;
    if cfg.pool == Pool::Final {
        let variance = cfg
            .development_variance
            .filter(|x| x.is_finite() && *x >= 0.)
            .ok_or("final pool requires development F-C family variance")?;
        // Final shards contribute family scores; only a full powered run can promote F.
        complete_final = cfg.first_family == 0 && cfg.families >= powered_family_count(variance);
        if !models.neural
            || models.checkpoint_id.is_empty()
            || ![10, 25, 50].iter().all(|ms| cfg.clocks.contains(ms))
            || cfg.costs.runtime != Runtime::CURRENT
            || cfg
                .costs
                .plan_p95_us
                .iter()
                .flatten()
                .any(|p| p.is_none_or(|us| us == 0))
            || !modes.contains(&F_FullGatedBucket)
            || cfg.rules != Rules::PlayOk75Wta
        {
            return Err("final comparison requires frozen neural models, calibrated PlayOK C/F at 10/25/50 ms".into());
        }
    }
    let lineup = Lineup::new(models);
    let mut clocks = Vec::new();
    for &ms in &cfg.clocks {
        let results = run_families(&lineup, cfg, &modes, Duration::from_millis(ms), [0; 4])?;
        let reference = results.iter().find(|r| r.mode == C_Wave2Pimc).unwrap();
        let full = results.iter().find(|r| r.mode == F_FullGatedBucket);
        let primary = ms == PRIMARY_MS && cfg.rules == Rules::PlayOk75Wta;
        let plan = full
            .and_then(|f| f.paired_family_variance)
            .filter(|_| primary && cfg.pool == Pool::Development && models.neural)
            .map(powered_family_count);
        let promote = full.filter(|_| primary && complete_final).map(|f| {
            f.family_bootstrap_95_ci[0] > 0.
                && f.deadline_miss_rate <= reference.deadline_miss_rate + 0.001
        });
        clocks.push(ClockReport {
            budget_ms: ms,
            arms: results,
            recommended_final_families: plan,
            promote_f: promote,
        });
    }
    Ok(ArenaReport {
        rules_id: cfg.rules,
        pool: cfg.pool,
        checkpoint_id: models.checkpoint_id.clone(),
        neural: models.neural,
        families: cfg.families,
        first_family: cfg.first_family,
        primary_ms: PRIMARY_MS,
        bootstrap_resamples: BOOTSTRAPS,
        opponents: ["A_Wave1Pimc", "C_Wave2Pimc", "Gen8"],
        costs: cfg.costs.clone(),
        clocks,
    })
}

fn run_families<B: BeliefProvider, P: PolicyValueProvider, S: PassProvider>(
    lineup: &Lineup<B, P, S>,
    cfg: &ArenaConfig,
    modes: &[VariantMode],
    budget: Duration,
    initial: [i16; 4],
) -> Result<Vec<ArmReport>, String> {
    let mut totals: Vec<_> = modes
        .iter()
        .map(|_| (Vec::new(), Counters::default()))
        .collect();
    for i in family_indices(cfg.first_family, cfg.families)? {
        for step in 0..modes.len() {
            // Counterbalance execution order across families.
            let j = (step + i % modes.len()) % modes.len();
            let (scores, counts) = &mut totals[j];
            let sum: f64 = (0..4)
                .map(|seat| {
                    lineup.run_match(
                        cfg.pool.family(i),
                        seat,
                        modes[j],
                        budget,
                        &cfg.costs,
                        initial,
                        counts,
                    )
                })
                .sum::<Result<f64, String>>()?;
            scores.push(sum / 4.);
        }
    }
    let baseline = totals[modes.iter().position(|&m| m == C_Wave2Pimc).unwrap()]
        .0
        .clone();
    Ok(modes
        .iter()
        .zip(totals)
        .map(|(&mode, (scores, counts))| report(mode, scores, &baseline, counts))
        .collect())
}

/// Exercise the actual hot plan on varying legal roots from a disjoint development deal stream.
pub fn calibrate<B: BeliefProvider, P: PolicyValueProvider, S: PassProvider>(
    models: &Models<B, P, S>,
    per_cell: usize,
) -> Result<CostTable, String> {
    assert!(per_cell > 0);
    let timer = Instant::now();
    let mut samples: [[Vec<u64>; 2]; 2] = Default::default();
    let mut rng = SmallRng::seed_from_u64(0x941a3f5937);
    let bot = HeuristicBot::gen8();
    let rules = models.rules;
    for hand in 0.. {
        let dir = PassDirection::from_hand_index(hand);
        let scores = std::array::from_fn(|_| rng.gen_range(0..rules.target() as i16));
        let mut state = HandState::new_with_objective(
            Deal::random(&mut rng),
            dir,
            scores,
            rules.target(),
            rules.objective(),
            rules.minus(),
        );
        if dir != PassDirection::Hold {
            state.apply_passes(std::array::from_fn(|s| {
                models.pass.pass(s, state.hands[s], dir, scores, rules)
            }));
        }
        while state.trick_idx < 6 {
            let view = state.view_for(state.current_player());
            let mut actions = view.legal_moves().to_vec();
            let logits = models.play.policy_scores(&view);
            actions.sort_by(|a, b| {
                logits[b.index()]
                    .total_cmp(&logits[a.index()])
                    .then(a.cmp(b))
            });
            for count in 2..=3 {
                let cell = &mut samples[count - 2][view.trick_idx as usize / 3];
                if actions.len() >= count && cell.len() <= per_cell {
                    cell.extend(
                        measure_plan(
                            &view,
                            &actions[..count],
                            rng.r#gen(),
                            &models.belief,
                            &models.play,
                            || timer.elapsed(),
                        )
                        .map_err(|e| e.to_string())?,
                    );
                }
            }
            state.play_card(bot.choose_play(&view));
        }
        if samples.iter().flatten().all(|v| v.len() > per_cell) {
            break;
        }
    }
    let mut costs = CostTable::default();
    for (i, bands) in samples.iter_mut().enumerate() {
        for (j, times) in bands.iter_mut().enumerate() {
            costs.record(i + 2, (j * 3) as u8, &mut times[1..]);
        }
    }
    Ok(costs)
}

#[derive(Serialize, Deserialize)]
struct Calibration {
    rules: Rules,
    checkpoint_id: String,
    device: String,
    debug_build: bool,
    costs: CostTable,
}

fn calibration_device() -> Result<String, String> {
    // Bind a table to the machine where it was measured, including the
    // native architecture. The library/WASM helper accepts a caller-owned table.
    let hostname = std::process::Command::new("hostname")
        .output()
        .map_err(|e| e.to_string())?;
    if !hostname.status.success() {
        return Err("could not identify the calibration host".into());
    }
    let host = String::from_utf8(hostname.stdout).map_err(|e| e.to_string())?;
    Ok(format!(
        "{}/{}/{}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        host.trim()
    ))
}

pub fn cli(args: ArenaArgs) -> Result<(), String> {
    let rules_id = match args.rules {
        Rules::PlayOk75Pairwise => ModelRules::PlayOk75Pairwise,
        Rules::PlayOk75Wta => ModelRules::PlayOk75Wta,
        Rules::CardGames100Wta => ModelRules::CardGamesIo100,
    };
    let nets = NeuralModels::load(
        args.belief_model.as_deref(),
        args.play_model.as_deref(),
        args.pass_model.as_deref(),
        rules_id,
    )?;
    let models = Models {
        neural: nets.belief.is_some() && nets.play.is_some() && nets.pass.is_some(),
        checkpoint_id: {
            let mut id = if nets.checkpoint_id.is_empty() {
                "wave1-mh-gen8-development-substitutes".into()
            } else {
                nets.checkpoint_id
            };
            if args.value_only_play_model {
                id.push_str("+value-only-play");
            }
            id
        },
        belief: ArenaBelief {
            net: nets.belief,
            mh: Default::default(),
        },
        play: ArenaPlay {
            net: nets.play,
            value_only: args.value_only_play_model,
            heuristic: Default::default(),
            cache: Mutex::default(),
        },
        pass: ArenaPass {
            net: nets.pass,
            heuristic: HeuristicBot::gen8(),
        },
        rules: args.rules,
    };
    if let Some(path) = args.calibrate_costs {
        if args.calibration_samples == 0 {
            return Err("calibration-samples must be positive".into());
        }
        let calibration = Calibration {
            rules: args.rules,
            checkpoint_id: models.checkpoint_id.clone(),
            device: calibration_device()?,
            debug_build: cfg!(debug_assertions),
            costs: calibrate(&models, args.calibration_samples)?,
        };
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&calibration).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    let costs = if let Some(path) = args.cost_table {
        let calibration: Calibration =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if calibration.rules != models.rules
            || calibration.checkpoint_id != models.checkpoint_id
            || calibration.device != calibration_device()?
            || calibration.debug_build != cfg!(debug_assertions)
            || calibration.costs.runtime != Runtime::CURRENT
        {
            return Err("cost table does not match the current runtime, device, profile, rules or model bundle".into());
        }
        calibration.costs
    } else {
        CostTable::default()
    };
    let variants = args
        .variants
        .iter()
        .map(|c| match c.to_ascii_uppercase() {
            c @ 'A'..='H' => Ok(VariantMode::ALL[c as usize - 'A' as usize]),
            other => Err(format!("unknown arena variant {other}")),
        })
        .collect::<Result<_, _>>()?;
    let cfg = ArenaConfig {
        families: args.families,
        first_family: args.first_family,
        clocks: args.clocks,
        variants,
        rules: args.rules,
        pool: args.pool,
        development_variance: args.development_variance,
        costs,
    };
    let result = run_arena(&cfg, &models)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bootstrap_resamples_family_means() {
        assert_eq!(family_bootstrap(&[0.125; 4], 26), (0.125, [0.125, 0.125]));
        // Exact two-cluster bootstrap has masses 1/4, 1/2, 1/4.
        assert_eq!(family_bootstrap(&[-0.25, 0.75], 26), (0.25, [-0.25, 0.75]));
        assert_eq!(powered_family_count(0.), 2000);
        assert_eq!(powered_family_count(0.01), 3140);
    }
    #[test]
    fn distributed_ranges_preserve_family_seeds() {
        for pool in [Pool::Development, Pool::Final] {
            let seeds = |first, count| {
                family_indices(first, count)
                    .unwrap()
                    .map(|i| pool.family(i))
            };
            assert!(seeds(0, 100).chain(seeds(100, 100)).eq(seeds(0, 200)));
            assert_ne!(pool.family(0), pool.family(100));
        }
        assert!(family_indices(usize::MAX, 2).is_err());
    }

    #[test]
    fn matched_clock_duplicate_family_smoke() {
        let models = Models {
            belief: Wave1MhBeliefProvider::default(),
            play: Wave1HeuristicProvider::default(),
            pass: HeuristicBot::gen8(),
            rules: Rules::PlayOk75Pairwise,
            checkpoint_id: "test".into(),
            neural: false,
        };
        let modes = [
            A_Wave1Pimc,
            B_NeuralBelief,
            C_Wave2Pimc,
            D_OccupancyProbeOnly,
            E_GatedGreedyFollowup,
            F_FullGatedBucket,
            G_UngatedBucket,
            H_PerWorldMaxDiagnostic,
        ];
        let cfg = ArenaConfig {
            families: 1,
            first_family: 100,
            clocks: vec![10],
            variants: modes.to_vec(),
            rules: models.rules,
            pool: Pool::Development,
            development_variance: None,
            costs: Default::default(),
        };
        let mut lineup = Lineup::new(&models);
        lineup.wave1.cfg.pass_top_k = 1;
        // Near-terminal scores keep all 32 actual matches short. Every engine
        // still takes full turns and settles the hand and terminal match.
        let reports =
            run_families(&lineup, &cfg, &modes, Duration::from_millis(10), [74; 4]).unwrap();
        assert_eq!(reports.len(), 8);
        for r in reports {
            assert_eq!(r.matches, 4);
            assert!(r.decisions >= 52 && r.p50_us <= r.p95_us && r.p95_us <= r.p99_us);
            assert_eq!(r.family_scores.len(), 1);
            assert_eq!(r.family_bootstrap_95_ci, [r.mean_paired_gain_vs_c; 2]);
            if r.mode == C_Wave2Pimc {
                assert_eq!(r.mean_paired_gain_vs_c, 0.);
            }
        }
    }

    #[test]
    fn arena_play_value_only_uses_heuristic_policy_and_neural_value() {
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
            let scale: Vec<u8> = vec![0.01f32; nvec]
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let bias: Vec<u8> = if idx == 3 {
                (0..nvec)
                    .map(|i| (i as f32) * 0.25)
                    .flat_map(|s| s.to_le_bytes())
                    .collect()
            } else {
                vec![0.0f32; nvec]
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect()
            };
            let mut offs = [0usize; 3];
            for (slot, chunk) in [q, scale, bias].into_iter().enumerate() {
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
        file[12..16].copy_from_slice(&ModelRules::PlayOk75Pairwise.as_u32().to_le_bytes());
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
        let net = Arc::new(PlayPolicyValueNet::from_ihbn_bytes(&file).expect("play net"));

        let deal = Deal::random(&mut SmallRng::seed_from_u64(7));
        let st = HandState::new_with_objective(
            deal,
            PassDirection::Hold,
            [10, 20, 30, 40],
            75,
            MatchObjective::PlayOkPairwise,
            true,
        );
        let view = st.view_for(st.current_player());
        let heur = Wave1HeuristicProvider::default();

        let full = ArenaPlay {
            net: Some(net.clone()),
            value_only: false,
            heuristic: Wave1HeuristicProvider::default(),
            cache: Mutex::default(),
        };
        let val_only = ArenaPlay {
            net: Some(net),
            value_only: true,
            heuristic: Wave1HeuristicProvider::default(),
            cache: Mutex::default(),
        };

        assert_eq!(val_only.policy_scores(&view), heur.policy_scores(&view));
        assert_ne!(full.policy_scores(&view), heur.policy_scores(&view));
        assert_eq!(val_only.value_u01(&view), full.value_u01(&view));
    }
}
