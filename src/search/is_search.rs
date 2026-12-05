//! Anytime root PIMC with a separately fitted, frozen next-decision policy.
//! All maps, streams and caches are local to a single root.
use super::endgame::{EndgameState, equivalent_representative, with_thread_local_solver};
use super::neural_belief::{InconsistentObservation, PreparedBelief};
use super::pimc::rollout_observation;
use super::sampler::{SampledWorld, SearchWeights, prepare_sampler};
use super::{GrandmasterBot, PimcConfig};
use crate::bots::HeuristicBot;
use crate::core::*;
use rand::{Rng, SeedableRng, rngs::SmallRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

const PILOT: usize = 16;
const FIT: usize = 64;
const EVALUATE: usize = 32;
const SUPPORT: usize = 8;
const SCREEN_STREAM: u64 = 0;
const OCCUPANCY_STREAM: u64 = 1;
const FIT_STREAM: u64 = 2;
const EVALUATE_STREAM: u64 = 3;

pub trait BeliefProvider: Sync {
    type Error: std::fmt::Display;
    /// Prepare constraints/network/DP once. Each distinct random seed draws one
    /// independent particle. The representation makes non-unit weights impossible.
    fn prepare<'a>(
        &'a self,
        root: &'a PlayerView,
    ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error>;
}

#[derive(Default)]
pub struct Wave1MhBeliefProvider {
    weights: SearchWeights,
}

impl BeliefProvider for Wave1MhBeliefProvider {
    type Error = &'static str;
    fn prepare<'a>(
        &'a self,
        root: &'a PlayerView,
    ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error> {
        let prepared = prepare_sampler(root, &self.weights);
        let feasible = prepared
            .draw_independent(&mut SmallRng::seed_from_u64(0))
            .ok_or("no feasible deal for the public observation")?;
        Ok(move |seed| {
            prepared
                .draw_independent(&mut SmallRng::seed_from_u64(seed))
                .unwrap_or(feasible)
        })
    }
}

pub trait PolicyValueProvider: Sync {
    /// Temperature-one logits. Illegal entries are always masked by search.
    fn policy_scores(&self, view: &PlayerView) -> [f32; 52];
    /// Focal observer's utility under greedy focal and sampled opponent play.
    fn value_u01(&self, view: &PlayerView) -> f32;
}

pub struct Wave1HeuristicProvider(pub HeuristicBot);
impl Default for Wave1HeuristicProvider {
    fn default() -> Self {
        Self(HeuristicBot::gen8())
    }
}
impl PolicyValueProvider for Wave1HeuristicProvider {
    fn policy_scores(&self, v: &PlayerView) -> [f32; 52] {
        self.0.policy_scores(v)
    }
    fn value_u01(&self, v: &PlayerView) -> f32 {
        let rem = v.remaining_points_in_deck();
        let low = (u16::from(rem) * 12 / 100) as u8;
        (0..4)
            .map(|heavy| {
                let mut raw = v.hand_points.map(|p| p + low);
                raw[heavy] += rem - 4 * low;
                u01(
                    v.match_scores,
                    raw,
                    v.target_score,
                    v.objective,
                    v.allow_moon_minus_26,
                )[v.seat]
            })
            .sum::<f32>()
            * 0.25
    }
}

pub fn u01(
    scores: [i16; 4],
    raw: [u8; 4],
    target: u16,
    objective: MatchObjective,
    minus: bool,
) -> [f32; 4] {
    hand_outcome_utility_with_rules(scores, raw, target, objective, minus)
        .map(|x| normalize(x, objective))
}

pub(crate) fn normalize(u: f32, objective: MatchObjective) -> f32 {
    let max = match objective {
        MatchObjective::PlayOkPairwise => 50.,
        MatchObjective::WinnerTakeAll | MatchObjective::PlayOkSharedFirst => 100.,
    };
    (u / max).clamp(0., 1.)
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VariantMode {
    A_Wave1Pimc,
    B_NeuralBelief,
    C_Wave2Pimc,
    D_OccupancyProbeOnly,
    E_GatedGreedyFollowup,
    F_FullGatedBucket,
    G_UngatedBucket,
    H_PerWorldMaxDiagnostic,
}
use VariantMode::*;

impl VariantMode {
    pub const ALL: [Self; 8] = [
        A_Wave1Pimc,
        B_NeuralBelief,
        C_Wave2Pimc,
        D_OccupancyProbeOnly,
        E_GatedGreedyFollowup,
        F_FullGatedBucket,
        G_UngatedBucket,
        H_PerWorldMaxDiagnostic,
    ];
}

#[derive(Default, Clone, Debug, Serialize)]
pub struct IsSearchStats {
    pub triggered: bool,
    pub deadline_missed: bool,
    /// Fractions over independent evaluation branches and supported fitted buckets respectively.
    pub supported_bucket_mass: f64,
    pub followups_changed_frac: f64,
    /// In screen rank order, one fraction per retained action.
    pub repeat_mass: Vec<f64>,
    pub elapsed_us: u64,
    pub complete_pimc_worlds: usize,
    pub complete_evaluation_worlds: usize,
    pub supported_branches: usize,
    pub evaluation_branches: usize,
    pub changed_buckets: usize,
    pub fitted_buckets: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Runtime {
    Native,
    Wasm,
}
impl Runtime {
    pub const CURRENT: Self = if cfg!(target_arch = "wasm32") {
        Self::Wasm
    } else {
        Self::Native
    };
}

/// Device-specific p95 microseconds, indexed by retained count (2,3) and trick
/// band (zero-based 0..2,3..5). Missing calibration disables the production gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CostTable {
    pub runtime: Runtime,
    pub plan_p95_us: [[Option<u64>; 2]; 2],
}
impl Default for CostTable {
    fn default() -> Self {
        Self {
            runtime: Runtime::CURRENT,
            plan_p95_us: Default::default(),
        }
    }
}
impl CostTable {
    pub fn record(&mut self, candidates: usize, trick_idx: u8, samples: &mut [u64]) {
        assert!((2..=3).contains(&candidates) && trick_idx <= 5 && !samples.is_empty());
        samples.sort_unstable();
        self.plan_p95_us[candidates - 2][trick_idx as usize / 3] =
            Some(samples[(95 * samples.len()).div_ceil(100) - 1].max(1));
    }
    fn permits(&self, candidates: usize, trick: u8, remaining: Duration) -> bool {
        if self.runtime != Runtime::CURRENT || trick > 5 {
            return false;
        }
        self.plan_p95_us[candidates - 2][trick as usize / 3]
            .is_some_and(|us| us > 0 && remaining.as_nanos() >= u128::from(us) * 1100)
    }
}

pub(crate) fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn particle_seed(seed: u64, stream: u64, i: usize) -> u64 {
    mix(mix(seed ^ stream) ^ i as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BucketKey {
    pub root_candidate: u8,
    pub event_count: u8,
    pub events: [u8; 6],
}

fn observation(state: &HandState, seat: usize, root: &PlayerView) -> PlayerView {
    let mut v = state.view_for(seat);
    v.initial_hand = CardSet::EMPTY;
    // Real observations may omit one or both pass triples. A direction alone
    // does not prove a triple is known. Across can establish both edges.
    let my_out = root.passed_to.filter(|_| root.passed_out.len() == 3);
    let my_in = root.received_from.filter(|_| root.received.len() == 3);
    v.passed_to = if seat == root.seat {
        my_out
    } else {
        my_in.filter(|&s| s == seat).map(|_| root.seat)
    };
    v.received_from = if seat == root.seat {
        my_in
    } else {
        my_out.filter(|&s| s == seat).map(|_| root.seat)
    };
    if v.passed_to.is_none() {
        v.passed_out = CardSet::EMPTY;
    }
    if v.received_from.is_none() {
        v.received = CardSet::EMPTY;
    }
    v
}

fn top_policy(v: &PlayerView, policy: &impl PolicyValueProvider) -> Vec<Card> {
    let mut legal = v.legal_moves().to_vec();
    if legal.len() > 1 {
        let logits = policy.policy_scores(v);
        legal.sort_by(|a, b| {
            logits[b.index()]
                .total_cmp(&logits[a.index()])
                .then(a.cmp(b))
        });
    }
    legal.truncate(3);
    legal
}

fn policy_play(v: &PlayerView, policy: &impl PolicyValueProvider, seed: u64, greedy: bool) -> Card {
    let legal = v.legal_moves();
    let first = legal.first().unwrap();
    if legal.len() == 1 {
        return first;
    }
    let scores = policy.policy_scores(v);
    let mut best = first;
    for c in legal.iter() {
        if scores[c.index()] > scores[best.index()] {
            best = c;
        }
    }
    if greedy {
        return best;
    }
    // One uniform per (particle, absolute actor, public ordinal), independent
    // of how many random draws an alternative root/follow-up consumed.
    let bits = mix(seed ^ (4 * v.played.len() as u64 + v.seat as u64));
    let uniform = (bits >> 11) as f64 / (1u64 << 53) as f64;
    let mut weights = [0.; 52];
    let mut sum = 0.;
    for c in legal.iter() {
        let w = ((scores[c.index()] - scores[best.index()]) as f64).exp();
        weights[c.index()] = w;
        sum += w;
    }
    let mut cut = uniform * sum;
    for c in legal.iter() {
        cut -= weights[c.index()];
        if cut < 0. {
            return c;
        }
    }
    best
}

struct Branch {
    state: HandState,
    seed: u64,
}

fn advance_checked(
    mut state: HandState,
    a: Card,
    root: &PlayerView,
    policy: &impl PolicyValueProvider,
    seed: u64,
    check: &impl Fn() -> Result<(), Expired>,
) -> Result<(BucketKey, Branch), Expired> {
    let mut key = BucketKey {
        root_candidate: a.0,
        event_count: 0,
        events: [0; 6],
    };
    state.play_card(a);
    while !state.is_finished() && state.current_player() != root.seat {
        check()?;
        let seat = state.current_player();
        let v = observation(&state, seat, root);
        let c = policy_play(&v, policy, seed, false);
        key.events[key.event_count as usize] =
            (((seat + 4 - root.seat) & 3) * 52 + c.index()) as u8;
        key.event_count += 1;
        state.play_card(c);
    }
    Ok((key, Branch { state, seed }))
}

fn terminal(state: &HandState, seat: usize) -> f32 {
    u01(
        state.match_scores,
        state.hand_points,
        state.target_score,
        state.objective,
        state.allow_moon_minus_26,
    )[seat]
}

fn exact_root(v: &PlayerView, config: &PimcConfig) -> bool {
    let bonus = if v.qs_played() && v.remaining_points_in_deck() <= 5 {
        4
    } else {
        0
    };
    v.hand_sizes.iter().copied().map(u32::from).sum::<u32>()
        <= u32::from(config.endgame_exact_cards) + bonus
}

fn rollout_checked(
    st: &HandState,
    action: Card,
    root: &PlayerView,
    policy: &impl PolicyValueProvider,
    seed: u64,
    check: &impl Fn() -> Result<(), Expired>,
) -> Result<f32, Expired> {
    let mut st = *st;
    st.play_card(action);
    while !st.is_finished() && st.hand_points.iter().sum::<u8>() < 26 {
        check()?;
        if st.trick_idx >= 11 {
            let eg = EndgameState::from_determinized(&st.view_for(root.seat), st.hands);
            if let Some(u) = with_thread_local_solver(3000, |s| s.solve_value_fast(&eg, 3000)) {
                return Ok(normalize(u[root.seat], root.objective));
            }
        }
        let seat = st.current_player();
        let v = observation(&st, seat, root);
        st.play_card(policy_play(&v, policy, seed, seat == root.seat));
    }
    Ok(terminal(&st, root.seat))
}

#[derive(Default)]
struct DebugBuckets {
    #[cfg(debug_assertions)]
    seen: HashMap<BucketKey, PlayerView>,
}
impl DebugBuckets {
    #[inline]
    fn check(&mut self, _key: BucketKey, _branch: &Branch, _root: &PlayerView) {
        #[cfg(debug_assertions)]
        {
            let v = observation(&_branch.state, _root.seat, _root);
            let old = self.seen.entry(_key).or_insert(v);
            debug_assert_eq!(old.legal_moves(), v.legal_moves());
            debug_assert_eq!(*old, v);
        }
    }
}

fn paired(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let differences = || a.iter().zip(b).map(|(&x, &y)| f64::from(x) - f64::from(y));
    let m = differences().sum::<f64>() / n;
    let se = (differences().map(|d| (d - m).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    (m, se)
}

#[derive(Clone, Copy)]
struct Frozen {
    count: usize,
    action: Card,
    top: [Card; 3],
    len: usize,
}

fn fit_bucket(
    branches: &[Branch],
    root: &PlayerView,
    policy: &impl PolicyValueProvider,
    mode: VariantMode,
    check: &impl Fn() -> Result<(), Expired>,
) -> Result<Frozen, Expired> {
    let v = observation(&branches[0].state, root.seat, root);
    let choices = top_policy(&v, policy);
    let mut frozen = Frozen {
        count: branches.len(),
        action: choices[0],
        top: [choices[0]; 3],
        len: choices.len(),
    };
    frozen.top[..choices.len()].copy_from_slice(&choices);
    if branches.len() < SUPPORT || choices.len() == 1 || mode == E_GatedGreedyFollowup {
        return Ok(frozen);
    }
    let mut scores = Vec::new();
    let mut best_bound = 0.002;
    for c in choices {
        let mut values = Vec::with_capacity(branches.len());
        for branch in branches {
            check()?;
            values.push(rollout_checked(
                &branch.state,
                c,
                root,
                policy,
                branch.seed,
                check,
            )?);
        }
        if scores.is_empty() {
            scores = values;
            continue;
        }
        let (m, se) = paired(&values, &scores);
        if m - se > best_bound {
            frozen.action = c;
            best_bound = m - se;
        }
    }
    Ok(frozen)
}

fn evaluate_checked(
    key: BucketKey,
    branch: &Branch,
    map: &HashMap<BucketKey, Frozen>,
    cache: &mut HashMap<BucketKey, f32>,
    root: &PlayerView,
    policy: &impl PolicyValueProvider,
    mode: VariantMode,
    check: &impl Fn() -> Result<(), Expired>,
) -> Result<(f32, bool), Expired> {
    check()?;
    if branch.state.is_finished() {
        return Ok((terminal(&branch.state, root.seat), false));
    }
    let Some(f) = map.get(&key).filter(|f| f.count >= SUPPORT) else {
        // V is trained with the unseen bucket's default greedy first action.
        return Ok((
            *cache
                .entry(key)
                .or_insert_with(|| policy.value_u01(&observation(&branch.state, root.seat, root))),
            false,
        ));
    };
    let score = |c| rollout_checked(&branch.state, c, root, policy, branch.seed, check);
    let value = if mode == H_PerWorldMaxDiagnostic {
        let mut best = f32::NEG_INFINITY;
        for &c in &f.top[..f.len] {
            check()?;
            best = best.max(score(c)?);
        }
        best
    } else {
        score(f.action)?
    };
    Ok((value, true))
}

#[derive(Clone, Copy, Debug)]
struct Expired;

struct Search<'a, D, P, T> {
    root: &'a PlayerView,
    draw: D,
    policy: &'a P,
    seed: u64,
    mode: VariantMode,
    elapsed: T,
    budget: Duration,
    debug: DebugBuckets,
    stats: IsSearchStats,
}
impl<D: Fn(u64) -> [CardSet; 4], P: PolicyValueProvider, T: Fn() -> Duration> Search<'_, D, P, T> {
    fn check(&self) -> Result<(), Expired> {
        if (self.elapsed)() >= self.budget {
            Err(Expired)
        } else {
            Ok(())
        }
    }
    fn particle(&self, stream: u64, i: usize) -> (HandState, u64) {
        let seed = particle_seed(self.seed, stream, i);
        (
            GrandmasterBot::build_determinized_state(self.root, (self.draw)(mix(seed))),
            mix(!seed),
        )
    }
    fn branch(
        &mut self,
        state: HandState,
        a: Card,
        seed: u64,
    ) -> Result<(BucketKey, Branch), Expired> {
        self.check()?;
        let (key, b) = advance_checked(state, a, self.root, self.policy, seed, &|| self.check())?;
        self.debug.check(key, &b, self.root);
        Ok((key, b))
    }
    fn occupancy(&mut self, candidates: &[Card]) -> Result<bool, Expired> {
        let mut counts = vec![HashMap::new(); candidates.len()];
        for i in 0..PILOT {
            self.check()?;
            let (st, seed) = self.particle(OCCUPANCY_STREAM, i);
            for (&a, counts) in candidates.iter().zip(&mut counts) {
                let (key, _) = self.branch(st, a, seed)?;
                *counts.entry(key).or_insert(0usize) += 1;
            }
        }
        self.stats.repeat_mass = counts
            .iter()
            .map(|c| c.values().filter(|&&n| n >= 2).sum::<usize>() as f64 / PILOT as f64)
            .collect();
        Ok(self
            .stats
            .repeat_mass
            .iter()
            .filter(|&&r| r >= 0.25)
            .count()
            >= 2)
    }

    fn plan(&mut self, candidates: &[Card]) -> Result<Card, Expired> {
        self.stats.triggered = true;
        let mut buckets: HashMap<BucketKey, Vec<Branch>> = HashMap::new();
        for i in 0..FIT {
            self.check()?;
            let (st, seed) = self.particle(FIT_STREAM, i);
            for &a in candidates {
                let (key, b) = self.branch(st, a, seed)?;
                if !b.state.is_finished() {
                    buckets.entry(key).or_default().push(b);
                }
            }
        }
        let mut map = HashMap::with_capacity(buckets.len());
        let mut changed = 0;
        let mut fitted = 0;
        // Stable bucket traversal also makes cold DD-cache behavior reproducible.
        let mut groups: Vec<_> = buckets.into_iter().collect();
        groups.sort_unstable_by_key(|(key, _)| (key.root_candidate, key.event_count, key.events));
        for (key, branches) in groups {
            self.check()?;
            let f = fit_bucket(&branches, self.root, self.policy, self.mode, &|| {
                self.check()
            })?;
            if f.count >= SUPPORT && f.len > 1 {
                fitted += 1;
                changed += usize::from(f.action != f.top[0]);
            }
            map.insert(key, f);
        }
        let mut values = vec![Vec::with_capacity(EVALUATE); candidates.len()];
        let mut cache = HashMap::new();
        let mut supported = 0;
        for i in 0..EVALUATE {
            self.check()?;
            let (st, seed) = self.particle(EVALUATE_STREAM, i);
            for (&a, row) in candidates.iter().zip(&mut values) {
                let (key, b) = self.branch(st, a, seed)?;
                let (v, hit) = evaluate_checked(
                    key,
                    &b,
                    &map,
                    &mut cache,
                    self.root,
                    self.policy,
                    self.mode,
                    &|| self.check(),
                )?;
                supported += usize::from(hit);
                row.push(v);
            }
        }
        self.check()?;
        self.stats.complete_evaluation_worlds = EVALUATE;
        self.stats.evaluation_branches = EVALUATE * candidates.len();
        self.stats.supported_branches = supported;
        self.stats.supported_bucket_mass = supported as f64 / self.stats.evaluation_branches as f64;
        self.stats.fitted_buckets = fitted;
        self.stats.changed_buckets = changed;
        self.stats.followups_changed_frac = changed as f64 / fitted.max(1) as f64;
        let mut best = candidates[0];
        let mut gain = 0.;
        for (i, row) in values.iter().enumerate().skip(1) {
            let (m, se) = paired(row, &values[0]);
            if m > 0.002_f64.max(se) && (m > gain || (m == gain && candidates[i] < best)) {
                best = candidates[i];
                gain = m;
            }
        }
        Ok(best)
    }
}

/// Inputs common to the timed PIMC baseline and the information-set extension.
/// A/B use the frozen Wave 1 continuation; supply the Wave 1 sampler for A,
/// and the neural sampler for B. C through H share all three providers.
pub struct SearchConfig<'a> {
    pub mode: VariantMode,
    pub seed: u64,
    pub budget: Duration,
    pub costs: &'a CostTable,
    pub wave1: &'a GrandmasterBot,
}

#[derive(Debug)]
pub struct Decision {
    pub card: Card,
    pub pimc_fallback: Card,
    pub stats: IsSearchStats,
}

/// Complete one ordinary Wave 1 PIMC world before invoking any external
/// encoder or belief provider. All actions use the same deal and ensemble.
fn initial_pimc(root: &PlayerView, legal: &[Card], cfg: &SearchConfig<'_>) -> Card {
    let seed = mix(cfg.seed ^ 0xaad6a7a947e41fcb);
    let prepared = prepare_sampler(root, &cfg.wave1.search_weights);
    let Some(hands) = prepared.draw_independent(&mut SmallRng::seed_from_u64(seed)) else {
        return cfg.wave1.rollout_bot.choose_play(root);
    };
    let st = GrandmasterBot::build_determinized_state(root, hands);
    let mut best = legal[0];
    let mut best_value = f64::NEG_INFINITY;
    for &c in legal {
        let value = cfg
            .wave1
            .rollout_move(&st, root.seat, c, (seed & 3) as usize);
        if value > best_value {
            best_value = value;
            best = c;
        }
    }
    best
}

/// `elapsed` must include time since the request started, including any external
/// preparation. On WASM pass a clock backed by performance.now(). A caller
/// already running PIMC can hand in its completed answer, even after expiry.
/// Otherwise the first complete single-world PIMC block initializes the answer.
/// This indivisible startup can itself overrun very small clocks.
pub fn decide_with_clock<B: BeliefProvider>(
    root: &PlayerView,
    belief: &B,
    policy: &impl PolicyValueProvider,
    cfg: &SearchConfig<'_>,
    elapsed: impl Fn() -> Duration,
    saved_pimc: Option<Card>,
) -> Result<Decision, B::Error> {
    let legal = root.legal_moves().to_vec();
    debug_assert!(saved_pimc.is_none_or(|c| legal.contains(&c)));
    let finish = |card: Card, fallback: Card, mut stats: IsSearchStats| {
        let time = elapsed();
        stats.elapsed_us = time.as_micros() as u64;
        stats.deadline_missed |= time >= cfg.budget;
        Ok(Decision {
            card: if stats.deadline_missed {
                fallback
            } else {
                card
            },
            pimc_fallback: fallback,
            stats,
        })
    };
    if legal.len() == 1 {
        return finish(legal[0], legal[0], IsSearchStats::default());
    }
    if let Some(saved) = saved_pimc.filter(|_| elapsed() >= cfg.budget) {
        return finish(saved, saved, IsSearchStats::default());
    }
    let mut root = *root;
    root.initial_hand = CardSet::EMPTY;
    if root.passed_out.len() != 3 {
        root.passed_to = None;
        root.passed_out = CardSet::EMPTY;
    }
    if root.received.len() != 3 {
        root.received_from = None;
        root.received = CardSet::EMPTY;
    }
    let mut fallback = saved_pimc.unwrap_or_else(|| initial_pimc(&root, &legal, cfg));
    if elapsed() >= cfg.budget {
        return finish(fallback, fallback, IsSearchStats::default());
    }
    let draw = belief.prepare(&root)?;
    let mut search = Search {
        root: &root,
        draw,
        policy,
        seed: cfg.seed,
        mode: cfg.mode,
        elapsed: &elapsed,
        budget: cfg.budget,
        debug: Default::default(),
        stats: Default::default(),
    };
    let dd = exact_root(&root, &cfg.wave1.cfg);
    let mut scores = vec![Vec::with_capacity(PILOT); legal.len()];
    let mut sums = vec![0.0_f64; legal.len()];
    let mut order: Vec<usize> = (0..legal.len()).collect();
    let mut last_block = Duration::ZERO;
    let mut i = 0;
    let answer = (|| -> Result<Card, Expired> {
        loop {
            let start = elapsed();
            search.check()?;
            // Keep the last complete block when another is unlikely to fit.
            if start.saturating_add(last_block) >= cfg.budget {
                break;
            }
            let (st, seed) = search.particle(SCREEN_STREAM, i);
            let checked = || search.check();
            checked()?;
            let exact = if dd {
                let eg = EndgameState::from_determinized(&root, st.hands);
                let limit = cfg.wave1.cfg.endgame_node_limit;
                with_thread_local_solver(limit, |s| {
                    s.reset_nodes();
                    s.solve_root_until(&eg, root.legal_moves(), &|| search.check().is_err())
                })
            } else {
                None
            };
            let mut block = Vec::with_capacity(legal.len());
            for &c in &legal {
                checked()?;
                block.push(if let Some(ref u) = exact {
                    normalize(u[c.index()], root.objective)
                } else if matches!(cfg.mode, A_Wave1Pimc | B_NeuralBelief) {
                    normalize(
                        cfg.wave1
                            .rollout_until(&st, root.seat, c, (seed & 3) as usize, || {
                                search.check().is_err()
                            })
                            .ok_or(Expired)? as f32,
                        root.objective,
                    )
                } else {
                    rollout_checked(&st, c, &root, policy, seed, &checked)?
                });
            }
            checked()?;
            for (j, v) in block.into_iter().enumerate() {
                sums[j] += f64::from(v);
                if i < PILOT {
                    scores[j].push(v);
                }
            }
            i += 1;
            order.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]).then(a.cmp(&b)));
            fallback = legal[order[0]];
            search.stats.complete_pimc_worlds = i;
            last_block = elapsed().saturating_sub(start);
            search.check()?;

            if i != PILOT || matches!(cfg.mode, A_Wave1Pimc | B_NeuralBelief | C_Wave2Pimc) {
                continue;
            }
            let ungated = cfg.mode == G_UngatedBucket;
            let leader = &scores[order[0]];
            let (gap, se) = paired(leader, &scores[order[1]]);
            if !ungated && (root.trick_idx > 5 || dd || gap > 0.020_f64.max(1.5 * se)) {
                continue;
            }
            let mut candidates = vec![legal[order[0]], legal[order[1]]];
            if let Some(&third) = order.get(2) {
                let (gap, se) = paired(leader, &scores[third]);
                if gap <= 0.015_f64.max(1.5 * se) {
                    candidates.push(legal[third]);
                }
            }
            if !ungated {
                if cfg.mode != D_OccupancyProbeOnly
                    && !cfg
                        .costs
                        .permits(candidates.len(), root.trick_idx, Duration::MAX)
                {
                    continue;
                }
                let recurring = search.occupancy(&candidates)?;
                if !recurring
                    || cfg.mode == D_OccupancyProbeOnly
                    || !cfg.costs.permits(
                        candidates.len(),
                        root.trick_idx,
                        cfg.budget.saturating_sub(elapsed()),
                    )
                {
                    continue;
                }
            }
            return search.plan(&candidates);
        }
        Ok(fallback)
    })();
    if answer.is_err() {
        search.stats.deadline_missed = true;
    }
    let stats = std::mem::take(&mut search.stats);
    drop(search); // Charge prepared-belief and debug-map cleanup before committing the move.
    finish(answer.unwrap_or(fallback), fallback, stats)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn decide<B: BeliefProvider>(
    root: &PlayerView,
    belief: &B,
    policy: &impl PolicyValueProvider,
    cfg: &SearchConfig<'_>,
) -> Result<Decision, B::Error> {
    let start = std::time::Instant::now();
    decide_with_clock(root, belief, policy, cfg, || start.elapsed(), None)
}

/// Measure exactly the work the budget gate has yet to do: fresh fit and
/// evaluation draws, fitting, cache misses, and independent continuation scoring.
/// Omit roots that fail occupancy: most random roots need only sparse backoff
/// and would underestimate the cost on roots that actually reach the gate.
pub fn measure_plan<B: BeliefProvider>(
    root: &PlayerView,
    candidates: &[Card],
    seed: u64,
    belief: &B,
    policy: &impl PolicyValueProvider,
    now: impl Fn() -> Duration,
) -> Result<Option<u64>, B::Error> {
    assert!(
        (2..=3).contains(&candidates.len())
            && candidates.iter().all(|&a| root.legal_moves().contains(a))
    );
    let draw = belief.prepare(root)?;
    let mut s = Search {
        root,
        draw,
        policy,
        seed,
        mode: F_FullGatedBucket,
        elapsed: &now,
        budget: Duration::MAX,
        debug: Default::default(),
        stats: Default::default(),
    };
    if !s
        .occupancy(candidates)
        .expect("unlimited calibration clock")
    {
        return Ok(None);
    }
    let start = now();
    s.plan(candidates).expect("unlimited calibration clock");
    Ok(Some(
        now().saturating_sub(start).as_nanos().div_ceil(1000) as u64
    ))
}

// ============================================================================
// Upgrade B — Mixture of Public & Private Belief Distributions
// (Arjonilla, Saffidine, Cazenave — IEEE CoG 2023 / arXiv:2405.14346)
// ============================================================================

/// Decay schedule controlling how the public/uniform belief mixing weight `lambda(t)`
/// decreases with trick depth `t = trick_idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BeliefMixSchedule {
    /// Linearly decays from `lambda_early` at `decay_start_trick` to `lambda_late` at `decay_end_trick`.
    Linear,
    /// Convex quadratic decay: stays stronger on tricks 0-1 and drops faster toward midgame.
    Quadratic,
    /// Smooth half-cosine decay from `lambda_early` to `lambda_late`.
    Cosine,
}

/// Configuration for Public-Private Belief Mixing (Arjonilla, Saffidine, Cazenave — IEEE CoG 2023 /
/// arXiv:2405.14346): dynamically blends a private neural/Bayesian belief distribution with a
/// public/uniform feasible smoothing component based on trick depth.
///
/// Early in the hand (tricks 0..=6), neural beliefs can be overconfident and collapse sampled worlds
/// onto a narrow support (missing critical Q♠, void, or moon holdings) while leaking private pass/hand
/// structure. Annealing `lambda(t)` smoothly down to `lambda_late` (typically `0.0` at trick 7+)
/// preserves diversity early while handing exact posterior beliefs to the deep DD endgame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeliefMixtureConfig {
    /// Public/uniform mixing weight at or before `decay_start_trick` (clamped to `[0, 1]`).
    pub lambda_early: f64,
    /// Floor public/uniform mixing weight at or after `decay_end_trick` (clamped to `[0, 1]`).
    pub lambda_late: f64,
    /// Zero-based trick index where decay starts (default: `0`).
    pub decay_start_trick: u8,
    /// Zero-based trick index where `lambda` reaches `lambda_late` (default: `7`, i.e., trick 8+).
    pub decay_end_trick: u8,
    /// Decay curve shape between `decay_start_trick` and `decay_end_trick`.
    pub schedule: BeliefMixSchedule,
}

impl Default for BeliefMixtureConfig {
    fn default() -> Self {
        Self::arjonilla_default()
    }
}

impl BeliefMixtureConfig {
    /// Default trick-annealed public-private mixture: `0.25` at trick 0 decaying linearly to `0.0`
    /// by trick 7 (exact DD endgame boundary).
    pub const fn arjonilla_default() -> Self {
        Self {
            lambda_early: 0.25,
            lambda_late: 0.0,
            decay_start_trick: 0,
            decay_end_trick: 7,
            schedule: BeliefMixSchedule::Linear,
        }
    }

    /// Pure private belief (no public/uniform mixing at any trick depth).
    pub const fn disabled() -> Self {
        Self {
            lambda_early: 0.0,
            lambda_late: 0.0,
            decay_start_trick: 0,
            decay_end_trick: 7,
            schedule: BeliefMixSchedule::Linear,
        }
    }

    /// Convenience constructor for a CLI/config flag `--belief-mix <lambda_early>`.
    pub fn with_early_lambda(lambda_early: f64) -> Self {
        Self {
            lambda_early: lambda_early.clamp(0.0, 1.0),
            ..Self::arjonilla_default()
        }
    }

    /// Smooth cosine schedule decaying from `lambda_early` at trick 0 to `0.0` at trick 6
    /// (exact DD boundary), designed to pair with [`Self::adaptive_lambda`].
    pub fn adaptive_cosine(lambda_early: f64) -> Self {
        Self {
            lambda_early: lambda_early.clamp(0.0, 1.0),
            lambda_late: 0.0,
            decay_start_trick: 0,
            decay_end_trick: 6,
            schedule: BeliefMixSchedule::Cosine,
        }
    }

    /// Compute the public/uniform mixing weight `lambda(trick_idx) in [0.0, 1.0]`.
    #[inline]
    pub fn lambda_for_trick(&self, trick_idx: u8) -> f64 {
        let early = self.lambda_early.clamp(0.0, 1.0);
        let late = self.lambda_late.clamp(0.0, 1.0);
        if self.decay_end_trick <= self.decay_start_trick {
            return if trick_idx <= self.decay_start_trick {
                early
            } else {
                late
            };
        }
        if trick_idx <= self.decay_start_trick {
            return early;
        }
        if trick_idx >= self.decay_end_trick {
            return late;
        }
        let progress = f64::from(trick_idx - self.decay_start_trick)
            / f64::from(self.decay_end_trick - self.decay_start_trick);
        let decay = match self.schedule {
            BeliefMixSchedule::Linear => 1.0 - progress,
            BeliefMixSchedule::Quadratic => (1.0 - progress).powi(2),
            BeliefMixSchedule::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()),
        };
        (late + (early - late) * decay).clamp(0.0, 1.0)
    }

    /// Sharpness- and ambiguity-adaptive mixing weight in `[0.0, 0.40]`.
    ///
    /// Boosts public/uniform smoothing when the neural belief is highly peaked (sharp) while
    /// many unseen cards remain free (early tricks / off-policy opponents), and tapers cleanly
    /// when public void constraints already dominate or beliefs are already well-calibrated.
    #[inline]
    pub fn adaptive_lambda(&self, private: &PreparedBelief, trick_idx: u8) -> f64 {
        let base = self.lambda_for_trick(trick_idx);
        if base <= 1e-9 || private.free_cards.is_empty() {
            return 0.0;
        }
        let sharpness = belief_sharpness_u01(private);
        let unseen_frac = (private.free_cards.len() as f64 / 39.0).clamp(0.0, 1.0);
        let mult = 0.65 + 1.10 * sharpness * (0.40 + 0.60 * unseen_frac);
        (base * mult).clamp(0.0, 0.40)
    }
}

/// O(N) gauge-invariant normalized KL-from-uniform sharpness score in `[0.0, 1.0]` across all
/// free cards with `>= 2` legally allowed opponents (`0.0` = perfectly uniform, `1.0` = maximally
/// peaked).
///
/// Column-centers per-opponent logits across allowed free cards before computing row-wise KL
/// because capacity-constrained Gibbs / Exact-DP / Sinkhorn beliefs are invariant to arbitrary
/// column shifts `L[i][j] += b_j`.
pub fn belief_sharpness_u01(private: &PreparedBelief) -> f64 {
    let mut col_sum = [0.0_f64; 3];
    let mut col_cnt = [0usize; 3];
    for (i, &mask) in private.allowed_masks.iter().enumerate() {
        if mask.count_ones() < 2 {
            continue;
        }
        let row = private.logits[i];
        for j in 0..3 {
            if (mask & (1 << j)) != 0 {
                let v = f64::from(row[j]);
                if v.is_finite() {
                    col_sum[j] += v;
                    col_cnt[j] += 1;
                }
            }
        }
    }
    let col_mean = std::array::from_fn::<f64, 3, _>(|j| {
        if col_cnt[j] > 0 {
            col_sum[j] / (col_cnt[j] as f64)
        } else {
            0.0
        }
    });

    let mut sum_kl = 0.0_f64;
    let mut count = 0usize;
    for (i, &mask) in private.allowed_masks.iter().enumerate() {
        let k = mask.count_ones() as usize;
        if k < 2 {
            continue;
        }
        let row = private.logits[i];
        let mut centered = [0.0_f64; 3];
        let mut max_l = f64::NEG_INFINITY;
        for j in 0..3 {
            if (mask & (1 << j)) != 0 {
                let v = f64::from(row[j]) - col_mean[j];
                centered[j] = v;
                if v > max_l {
                    max_l = v;
                }
            }
        }
        if !max_l.is_finite() {
            continue;
        }
        let mut z = 0.0_f64;
        let mut probs = [0.0_f64; 3];
        for j in 0..3 {
            if (mask & (1 << j)) != 0 {
                let e = (centered[j] - max_l).exp();
                probs[j] = e;
                z += e;
            }
        }
        if z <= 0.0 {
            continue;
        }
        let inv_z = 1.0 / z;
        let mut entropy = 0.0_f64;
        for j in 0..3 {
            if (mask & (1 << j)) != 0 {
                let p = probs[j] * inv_z;
                if p > 1e-12 {
                    entropy -= p * p.ln();
                }
            }
        }
        let max_h = (k as f64).ln();
        let kl_norm = ((max_h - entropy) / max_h).clamp(0.0, 1.0);
        sum_kl += kl_norm;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum_kl / (count as f64)
    }
}

/// Blend a slice of private belief weights in-place with a uniform smoothing distribution:
/// `w_i' = (1 - lambda(t)) * w_i + lambda(t) * mean(w)`.
///
/// Preserves total mass (`sum(w') == sum(w)`), leaves already-uniform weights invariant,
/// is an exact identity at `lambda == 0.0`, and guarantees strictly positive weights whenever
/// `lambda > 0.0` and total mass is positive. Returns the applied `lambda(t)`.
pub fn mix_belief_weights(weights: &mut [f64], trick_idx: u8, cfg: &BeliefMixtureConfig) -> f64 {
    let lambda = cfg.lambda_for_trick(trick_idx);
    if weights.is_empty() || lambda <= 0.0 {
        return lambda;
    }
    let total: f64 = weights
        .iter()
        .map(|&w| if w.is_finite() && w > 0.0 { w } else { 0.0 })
        .sum();
    if total <= 0.0 {
        for w in weights.iter_mut() {
            *w = 1.0;
        }
        return lambda;
    }
    let uniform_mass = total / (weights.len() as f64);
    let keep = 1.0 - lambda;
    for w in weights.iter_mut() {
        let clean = if w.is_finite() && *w > 0.0 { *w } else { 0.0 };
        *w = keep * clean + lambda * uniform_mass;
    }
    lambda
}

/// In-place public/uniform weight smoothing directly over a slice of [`SampledWorld`]s
/// (e.g. deduplicated or importance-weighted worlds in `pimc.rs`). Returns applied `lambda(t)`.
pub fn mix_world_weights(
    worlds: &mut [SampledWorld],
    trick_idx: u8,
    cfg: &BeliefMixtureConfig,
) -> f64 {
    let lambda = cfg.lambda_for_trick(trick_idx);
    if worlds.is_empty() || lambda <= 0.0 {
        return lambda;
    }
    let total: f64 = worlds
        .iter()
        .map(|w| {
            if w.weight.is_finite() && w.weight > 0.0 {
                w.weight
            } else {
                0.0
            }
        })
        .sum();
    if total <= 0.0 {
        for w in worlds.iter_mut() {
            w.weight = 1.0;
        }
        return lambda;
    }
    let uniform_mass = total / (worlds.len() as f64);
    let keep = 1.0 - lambda;
    for w in worlds.iter_mut() {
        let clean = if w.weight.is_finite() && w.weight > 0.0 {
            w.weight
        } else {
            0.0
        };
        w.weight = keep * clean + lambda * uniform_mass;
    }
    lambda
}

/// Normalize and linearly blend an explicit private weight vector with an explicit public
/// weight vector: `p_mix[i] = (1 - lambda(t)) * p_priv[i] + lambda(t) * p_pub[i]`.
///
/// Both input distributions are normalized independently to probability simplexes (falling back
/// to uniform if non-positive), making the mixture invariant to positive rescaling of either vector.
pub fn mix_private_and_public_weights(
    private_weights: &[f64],
    public_weights: &[f64],
    trick_idx: u8,
    cfg: &BeliefMixtureConfig,
) -> Vec<f64> {
    assert_eq!(private_weights.len(), public_weights.len());
    let n = private_weights.len();
    if n == 0 {
        return Vec::new();
    }
    let norm = |xs: &[f64]| -> Vec<f64> {
        let sum: f64 = xs
            .iter()
            .map(|&x| if x.is_finite() && x > 0.0 { x } else { 0.0 })
            .sum();
        if sum <= 0.0 {
            vec![1.0 / (n as f64); n]
        } else {
            let inv = 1.0 / sum;
            xs.iter()
                .map(|&x| if x.is_finite() && x > 0.0 { x * inv } else { 0.0 })
                .collect()
        }
    };
    let p_priv = norm(private_weights);
    let p_pub = norm(public_weights);
    let lambda = cfg.lambda_for_trick(trick_idx);
    let keep = 1.0 - lambda;
    p_priv
        .into_iter()
        .zip(p_pub)
        .map(|(a, b)| keep * a + lambda * b)
        .collect()
}

fn rebuild_prepared_with_scale(
    private: &PreparedBelief,
    logit_scale: f32,
) -> Result<PreparedBelief, InconsistentObservation> {
    let allowed: Vec<[bool; 3]> = private
        .allowed_masks
        .iter()
        .map(|&m| [(m & 1) != 0, (m & 2) != 0, (m & 4) != 0])
        .collect();
    let logits: Vec<[f32; 3]> = if logit_scale == 0.0 {
        vec![[0.0f32; 3]; private.free_cards.len()]
    } else {
        private
            .logits
            .iter()
            .map(|l| [l[0] * logit_scale, l[1] * logit_scale, l[2] * logit_scale])
            .collect()
    };
    PreparedBelief::from_parts(
        private.my_seat as usize,
        private.base_hands,
        private.free_cards.clone(),
        private.capacities_rel,
        allowed,
        logits,
    )
}

/// Build a single logit-tempered [`PreparedBelief`] representing the geometric mixture
/// `P_mix(w) proportional to P_private(w)^(1 - lambda(t)) * P_uniform(w)^lambda(t)` over the
/// exact same feasible hard-constraint set.
///
/// Drop-in one-line upgrade for `GrandmasterBot::prepare_belief_for_view`: preserves exact DP
/// ancestral sampling and `sample_worlds_stratified` Q♠ stratification with zero extra runtime
/// during sampling, and returns `private.clone()` unchanged when `lambda(t) == 0`.
pub fn build_mixed_prepared_belief(
    private: &PreparedBelief,
    trick_idx: u8,
    cfg: &BeliefMixtureConfig,
) -> Result<PreparedBelief, InconsistentObservation> {
    build_mixed_prepared_belief_with_lambda(private, cfg.lambda_for_trick(trick_idx))
}

/// Build a single logit-tempered [`PreparedBelief`] with an explicit mixing weight `lambda`.
pub fn build_mixed_prepared_belief_with_lambda(
    private: &PreparedBelief,
    lambda: f64,
) -> Result<PreparedBelief, InconsistentObservation> {
    let lambda = lambda.clamp(0.0, 1.0);
    if lambda <= 1e-9 || private.free_cards.is_empty() {
        return Ok(private.clone());
    }
    let scale = (1.0 - lambda).clamp(0.0, 1.0) as f32;
    rebuild_prepared_with_scale(private, scale)
}

/// Cached exact linear mixture `(1 - lambda(t)) * P_private + lambda(t) * P_uniform` over the
/// exact hard-constraint set of a [`PreparedBelief`] (Arjonilla, Saffidine, Cazenave — CoG 2023).
///
/// Build once per root and reuse across all CRN racing rounds in `pimc.rs`; the uniform feasible
/// DP table is only constructed when `lambda(t) > 0` and free cards remain.
#[derive(Clone, Debug)]
pub struct PreparedMixedBelief {
    private: PreparedBelief,
    uniform: Option<PreparedBelief>,
    lambda: f64,
}

impl PreparedMixedBelief {
    /// Wrap a prepared private neural belief with its trick-dependent uniform smoothing component.
    pub fn from_private(private: PreparedBelief, trick_idx: u8, cfg: &BeliefMixtureConfig) -> Self {
        let lambda = cfg.lambda_for_trick(trick_idx);
        Self::from_private_with_lambda(private, lambda)
    }

    /// Wrap a prepared private neural belief with an explicit uniform mixing weight `lambda`.
    pub fn from_private_with_lambda(private: PreparedBelief, lambda: f64) -> Self {
        let lambda = lambda.clamp(0.0, 1.0);
        if lambda <= 1e-9 || private.free_cards.is_empty() {
            return Self {
                private,
                uniform: None,
                lambda: 0.0,
            };
        }
        match rebuild_prepared_with_scale(&private, 0.0) {
            Ok(unif) => Self {
                private,
                uniform: Some(unif),
                lambda,
            },
            Err(_) => Self {
                private,
                uniform: None,
                lambda: 0.0,
            },
        }
    }

    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    #[inline]
    pub fn private(&self) -> &PreparedBelief {
        &self.private
    }

    #[inline]
    pub fn uniform(&self) -> Option<&PreparedBelief> {
        self.uniform.as_ref()
    }

    /// Sample `count` worlds from the exact linear mixture `(1 - lambda) * P_private + lambda * P_uniform`,
    /// using stochastic rounding for exact marginal expectation at any `count >= 1` and Fisher-Yates
    /// shuffling so every prefix/block (e.g. Round-1 racing, DD chunks) is unbiased.
    pub fn sample_worlds<R: Rng + ?Sized>(
        &self,
        count: usize,
        stratified: bool,
        rng: &mut R,
    ) -> Vec<SampledWorld> {
        if count == 0 {
            return Vec::new();
        }
        let Some(ref unif) = self.uniform else {
            return if stratified {
                self.private.sample_worlds_stratified(count, rng)
            } else {
                self.private.sample_worlds(count, rng)
            };
        };
        if self.lambda <= 1e-9 {
            return if stratified {
                self.private.sample_worlds_stratified(count, rng)
            } else {
                self.private.sample_worlds(count, rng)
            };
        }
        let exact_pub = (count as f64) * self.lambda;
        let floor_pub = exact_pub.floor() as usize;
        let frac = exact_pub - (floor_pub as f64);
        let extra = usize::from(frac > 0.0 && rng.gen_range(0.0f64..1.0f64) < frac);
        let n_pub = (floor_pub + extra).min(count);
        let n_priv = count - n_pub;

        let mut worlds = Vec::with_capacity(count);
        if n_priv > 0 {
            let priv_w = if stratified {
                self.private.sample_worlds_stratified(n_priv, rng)
            } else {
                self.private.sample_worlds(n_priv, rng)
            };
            worlds.extend(priv_w);
        }
        if n_pub > 0 {
            let pub_w = if stratified {
                unif.sample_worlds_stratified(n_pub, rng)
            } else {
                unif.sample_worlds(n_pub, rng)
            };
            worlds.extend(pub_w);
        }
        if n_priv > 0 && n_pub > 0 {
            for k in (1..worlds.len()).rev() {
                let j = rng.gen_range(0..=k);
                worlds.swap(k, j);
            }
        }
        worlds
    }
}

/// One-shot helper to sample `count` worlds from the exact linear mixture
/// `(1 - lambda(t)) * P_private + lambda(t) * P_uniform`.
pub fn sample_mixed_worlds<R: Rng + ?Sized>(
    private: &PreparedBelief,
    trick_idx: u8,
    count: usize,
    stratified: bool,
    cfg: &BeliefMixtureConfig,
    rng: &mut R,
) -> Vec<SampledWorld> {
    PreparedMixedBelief::from_private(private.clone(), trick_idx, cfg)
        .sample_worlds(count, stratified, rng)
}

// ============================================================================
// Upgrade A — Lightweight 1-to-2-Ply αμ (AlphaMu) / Shared-Followup Refinement
// (Inspired by NukkAI's NooK αμ search & our BucketKey IS-search)
// ============================================================================

/// Match-utility scale factor mapping normalized `[0, 1]` utility back to raw match utility
/// (`50.0` for `PlayOkPairwise`, `100.0` for `WinnerTakeAll` and `PlayOkSharedFirst`).
#[inline]
pub fn utility_scale(objective: MatchObjective) -> f64 {
    match objective {
        MatchObjective::PlayOkPairwise => 50.0,
        MatchObjective::WinnerTakeAll | MatchObjective::PlayOkSharedFirst => 100.0,
    }
}

/// Public-observable strategic abstraction of a focal next-decision state.
/// Used exclusively to pool sparse exact buckets (`count < min_bucket_support`) into a
/// coarser consistent policy without ever leaking hidden information or admitting strategy fusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CoarseIsKey {
    pub root_candidate: u8,
    /// Exact focal legal move bitmask: guarantees every candidate follow-up is legal across all worlds in the bucket.
    pub legal_mask: u64,
    pub trick_idx: u8,
    pub trick_len: u8,
    /// `0..=3` for lead suit, or `4` when the focal player is leading.
    pub lead_suit: u8,
    /// `0` when leading, `1` for 2..6, `2` for 7..T, `3` for J..A.
    pub winning_rank_band: u8,
    /// Public flags: bit0=hearts_broken, bit1=qs_played, bit2=trick_has_qs, bit3=trick_has_hearts, bit4=focal_leads.
    pub flags: u8,
}

fn coarse_is_key(root_candidate: Card, state: &HandState, focal_seat: usize) -> CoarseIsKey {
    let legal_mask = state.legal_moves_for_current().bits();
    let trick_len = state.trick_len;
    let (lead_suit, winning_rank_band, trick_has_qs, trick_has_hearts) = if trick_len == 0 {
        (4u8, 0u8, false, false)
    } else {
        let lead = state.trick_cards[0].suit();
        let mut best_rank = state.trick_cards[0].rank_u8();
        let mut has_qs = false;
        let mut has_h = false;
        for i in 0..trick_len as usize {
            let c = state.trick_cards[i];
            has_qs |= c.is_queen_spades();
            has_h |= c.is_heart();
            if c.suit() == lead && c.rank_u8() > best_rank {
                best_rank = c.rank_u8();
            }
        }
        let band = match best_rank {
            0..=4 => 1,
            5..=8 => 2,
            _ => 3,
        };
        (lead.index() as u8, band, has_qs, has_h)
    };
    let focal_leads = trick_len == 0 && state.trick_leader == focal_seat;
    let flags = u8::from(state.hearts_broken)
        | (u8::from((state.played.0 & QS_BIT) != 0) << 1)
        | (u8::from(trick_has_qs) << 2)
        | (u8::from(trick_has_hearts) << 3)
        | (u8::from(focal_leads) << 4);
    CoarseIsKey {
        root_candidate: root_candidate.0,
        legal_mask,
        trick_idx: state.trick_idx,
        trick_len,
        lead_suit,
        winning_rank_band,
        flags,
    }
}

/// Configuration for lightweight 1-to-2-ply αμ / shared-followup root refinement on tricks 1–6.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlphaMuConfig {
    /// Maximum zero-based trick index where refinement activates (default: `5` => tricks 1..=6).
    pub max_trick_idx: u8,
    /// Focal decision plies after the root move (`1` = next focal turn; `2` = recursive 2-ply refinement).
    pub max_ply: u8,
    /// Maximum number of close PIMC root finalists to refine (`2..=3`, default: `3`).
    pub max_root_candidates: usize,
    /// Maximum posterior worlds evaluated from the supplied world slice (default: `24`).
    pub max_worlds: usize,
    /// Maximum top policy follow-ups considered inside each supported information set (default: `3`).
    pub max_followups: usize,
    /// Minimum worlds in an IS bucket to optimize a shared follow-up (default: `3`).
    /// Smaller buckets stay strictly on baseline `b_0`, preventing singleton max-bias / strategy fusion.
    pub min_bucket_support: usize,
    /// Pool sparse exact buckets (`< min_bucket_support`) into public-observable [`CoarseIsKey`] buckets
    /// to preserve coverage on early tricks without sacrificing IS soundness (default: `true`).
    pub allow_coarse_fallback: bool,
    /// Minimum supported world-weight fraction required across `>= 2` root candidates to allow an override.
    pub min_repeat_mass: f64,
    /// Root closeness gate in `[0, 1]` utility: refine when runner-up is within `max(close_gap_u01, close_gap_se * se)`.
    pub close_gap_u01: f64,
    pub close_gap_se: f64,
    /// Shrinkage margin in `[0, 1]` utility for a bucket follow-up to beat baseline `b_0` (guards LOO stability).
    pub followup_margin_u01: f64,
    pub followup_margin_se: f64,
    /// Paired significance margin in `[0, 1]` utility required for αμ to override the PIMC root leader.
    pub root_override_margin_u01: f64,
    pub root_override_margin_se: f64,
    /// Hard wall-clock budget in milliseconds (default: `10` ms, keeping p99 strictly `< 15` ms).
    pub budget_ms: u64,
    /// Hard cap on continuation leaf rollouts across the entire root refinement (default: `144`).
    pub max_rollouts: usize,
    /// Minimum worlds inside a ply-1 bucket before ply-2 recursion is considered (default: `6`).
    pub ply2_min_worlds: usize,
    /// Maximum continuation rollouts allocated to ply-2 recursion per root (default: `36`).
    pub ply2_max_rollouts: usize,
    /// When true (v2_simd), reserve rollouts for remaining root candidates before ply-2 recursion
    /// and retain completed `[0, 1]` root evaluations if a 3rd candidate hits `max_rollouts`.
    pub retain_completed_on_cap: bool,
}

impl Default for AlphaMuConfig {
    fn default() -> Self {
        Self::production_default()
    }
}

impl AlphaMuConfig {
    /// Production-tuned `< 15 ms` configuration for tricks 1–6 (2-ply capable, 24 worlds, 10 ms wall cap).
    pub const fn production_default() -> Self {
        Self {
            max_trick_idx: 5,
            max_ply: 2,
            max_root_candidates: 3,
            max_worlds: 24,
            max_followups: 3,
            min_bucket_support: 3,
            allow_coarse_fallback: true,
            min_repeat_mass: 0.20,
            close_gap_u01: 0.025,
            close_gap_se: 1.5,
            followup_margin_u01: 0.003,
            followup_margin_se: 0.75,
            root_override_margin_u01: 0.002,
            root_override_margin_se: 0.85,
            budget_ms: 10,
            max_rollouts: 144,
            ply2_min_worlds: 6,
            ply2_max_rollouts: 36,
            retain_completed_on_cap: false,
        }
    }

    /// SIMD-funded v11.5/v12 αμ configuration: 32 worlds, 320 rollout cap, 15 ms wall cap,
    /// ply-2 rollout reservation, and graceful top-2 retention if candidate #3 hits cap.
    pub const fn v2_simd() -> Self {
        Self {
            max_trick_idx: 5,
            max_ply: 2,
            max_root_candidates: 3,
            max_worlds: 32,
            max_followups: 3,
            min_bucket_support: 3,
            allow_coarse_fallback: true,
            min_repeat_mass: 0.20,
            close_gap_u01: 0.030,
            close_gap_se: 1.65,
            followup_margin_u01: 0.0025,
            followup_margin_se: 0.70,
            root_override_margin_u01: 0.002,
            root_override_margin_se: 0.80,
            budget_ms: 15,
            max_rollouts: 320,
            ply2_min_worlds: 6,
            ply2_max_rollouts: 64,
            retain_completed_on_cap: true,
        }
    }

    /// Clock-funded medium-high αμ configuration: 40 worlds, 480 rollout cap, 80 ms wall cap,
    /// triggered only when top-2 PIMC moves are statistically close.
    pub const fn clock_funded_med() -> Self {
        Self {
            max_worlds: 40,
            budget_ms: 80,
            max_rollouts: 480,
            ply2_max_rollouts: 96,
            ..Self::v2_simd()
        }
    }

    /// Clock-funded high αμ configuration: 48 worlds, 640 rollout cap, 200 ms wall cap,
    /// triggered only when top-2 PIMC moves are statistically close.
    pub const fn clock_funded_high() -> Self {
        Self {
            max_worlds: 48,
            budget_ms: 200,
            max_rollouts: 640,
            ply2_max_rollouts: 144,
            ..Self::v2_simd()
        }
    }

    /// Ultra-lightweight 1-ply configuration (ideal for fast/WASM latency tiers).
    pub const fn fast_1ply() -> Self {
        Self {
            max_ply: 1,
            max_worlds: 16,
            budget_ms: 6,
            max_rollouts: 84,
            ply2_max_rollouts: 0,
            ..Self::production_default()
        }
    }
}

/// Per-candidate evaluation summary returned by αμ root refinement.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AlphaMuCandidateScore {
    pub card: Card,
    /// Fusion-free, LOO cross-fitted shared-policy EV in `[0, 1]`.
    pub shared_ev_u01: f64,
    /// Same shared-policy EV rescaled to raw match utility (`[0, 50]` or `[0, 100]`).
    pub shared_ev_utility: f64,
    /// Per-world optimistic max EV in `[0, 1]` (diagnostic upper bound showing strategy fusion).
    pub fused_ev_u01: f64,
    /// Strategy-fusion inflation `fused_ev_u01 - shared_ev_u01`.
    pub fusion_gap_u01: f64,
    /// Paired mean gain over `candidates[0]` in `[0, 1]`.
    pub gain_vs_leader_u01: f64,
    /// Paired standard error of gain over `candidates[0]` in `[0, 1]`.
    pub se_vs_leader_u01: f64,
    /// Fraction of world weight covered by supported exact or coarse IS buckets.
    pub supported_weight_frac: f64,
    /// Exact `BucketKey` buckets reaching `min_bucket_support`.
    pub exact_supported_buckets: usize,
    /// Pooled `CoarseIsKey` buckets reaching `min_bucket_support`.
    pub coarse_supported_buckets: usize,
    /// Supported buckets whose fitted shared follow-up differed from baseline `b_0`.
    pub changed_followups: usize,
}

/// Telemetry counters for a single αμ root refinement call.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AlphaMuStats {
    pub triggered: bool,
    pub deadline_hit: bool,
    pub rollout_cap_hit: bool,
    pub worlds_used: usize,
    pub rollouts_used: usize,
    pub ply2_buckets_refined: usize,
    pub ply2_rollouts_used: usize,
    pub pruned_followup_rollouts: usize,
    pub elapsed_us: u64,
}

/// Outcome of lightweight αμ root refinement, ready for `pimc.rs` to consume cleanly.
#[derive(Clone, Debug, Serialize)]
pub struct AlphaMuResult {
    /// Final selected move (`pimc_leader` if gated off, expired, or margin not cleared).
    pub chosen_card: Card,
    /// Original PIMC leader (`candidates[0]`).
    pub pimc_leader: Card,
    /// True iff αμ statistically overrode `pimc_leader` with a challenger.
    pub overrode_leader: bool,
    /// Per-candidate evaluation breakdown in input candidate order.
    pub candidates: Vec<AlphaMuCandidateScore>,
    pub stats: AlphaMuStats,
}

/// Oracle interface decoupling lightweight αμ search from the underlying rollout/policy engine.
pub trait AlphaMuOracle {
    /// Choose an opponent's play while advancing from a focal move to the focal player's next turn.
    fn opponent_play(
        &self,
        state: &HandState,
        seat: usize,
        root: &PlayerView,
        world_idx: usize,
    ) -> Card;

    /// Rank up to `max_k` legal follow-up moves for the focal player at `view`,
    /// with index `0` being the baseline consistent policy move.
    fn rank_focal_followups(&self, view: &PlayerView, max_k: usize) -> Vec<Card>;

    /// Evaluate playing focal `action` from `state` in world `world_idx`, returning focal utility
    /// normalized to `[0, 1]`, or `None` if `expired()` fired.
    fn evaluate_continuation(
        &self,
        state: &HandState,
        action: Card,
        root: &PlayerView,
        world_idx: usize,
        expired: &dyn Fn() -> bool,
    ) -> Option<f64>;
}

/// Production [`AlphaMuOracle`] backed directly by [`GrandmasterBot`] (reusing its neural policy,
/// heuristic fallback, exact sweep settlement, and 2/3-trick DD rollout leaves).
pub struct GmAlphaMuOracle<'a>(pub &'a GrandmasterBot);

#[inline]
fn followup_equivalence_blockers(view: &PlayerView) -> CardSet {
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

/// Rank legal moves by descending score, then deduplicate exact equivalence classes
/// (keeping the highest-scoring representative per class) before truncating to `max_k`.
#[inline]
pub(crate) fn canonical_top_k_followups(
    view: &PlayerView,
    scores: &[f32; 52],
    max_k: usize,
) -> Vec<Card> {
    let legal_set = view.legal_moves();
    let mut legal = legal_set.to_vec();
    if legal.len() <= 1 {
        return legal;
    }
    legal.sort_by(|a, b| {
        scores[b.index()]
            .total_cmp(&scores[a.index()])
            .then(a.cmp(b))
    });
    let blockers = followup_equivalence_blockers(view);
    let cap = max_k.max(1);
    let mut seen_reps = CardSet::EMPTY;
    let mut out = Vec::with_capacity(cap.min(legal.len()));
    for c in legal {
        let rep = equivalent_representative(c, legal_set, blockers);
        if !seen_reps.contains(rep) {
            seen_reps.insert(rep);
            out.push(c);
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

impl AlphaMuOracle for GmAlphaMuOracle<'_> {
    fn opponent_play(
        &self,
        state: &HandState,
        seat: usize,
        root: &PlayerView,
        world_idx: usize,
    ) -> Card {
        let legal = crate::core::rules::legal_moves_with_profile(
            state.hands[seat],
            state.lead_suit(),
            state.trick_idx,
            state.hearts_broken,
            state.qs_breaks_hearts,
        );
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        let (sharp_moon_alert, co_def_realistic) =
            GrandmasterBot::opp_moon_alert_for(state, seat, root.seat, self.0.cfg.moon_safe_def);
        if !sharp_moon_alert
            && self
                .0
                .should_use_opp_human(state, seat, root.seat, world_idx, co_def_realistic)
        {
            let obs_view = observation(state, seat, root);
            if let Some(c) = self.0.opp_human_play_for_view(&obs_view) {
                if legal.contains(c) {
                    return c;
                }
            }
        }
        let use_neural = !sharp_moon_alert
            && self.0.cfg.neural_opp_rollout
            && self.0.play_net.is_some()
            && ((self.0.cfg.full_neural_opp_rollout && !co_def_realistic)
                || ((world_idx + seat) & 1 == 0));
        if use_neural {
            let obs_view = observation(state, seat, root);
            if let Some(c) = self.0.neural_play(&obs_view) {
                if legal.contains(c) {
                    return c;
                }
            }
        }
        if sharp_moon_alert {
            self.0.opp_bots[1].choose_play_from_state(state, seat)
        } else {
            self.0
                .bot_for_seat(seat, root.seat, world_idx)
                .choose_play_from_state(state, seat)
        }
    }

    fn rank_focal_followups(&self, view: &PlayerView, max_k: usize) -> Vec<Card> {
        let legal_set = view.legal_moves();
        if legal_set.len() <= 1 {
            return legal_set.to_vec();
        }
        let scores: [f32; 52] = if self.0.cfg.neural_rollout_policy {
            if let Some(ref net) = self.0.play_net {
                let obs = rollout_observation(view, net.rules);
                net.policy_only(&obs).logits
            } else {
                self.0.rollout_bot.policy_scores(view)
            }
        } else {
            self.0.rollout_bot.policy_scores(view)
        };
        canonical_top_k_followups(view, &scores, max_k)
    }

    fn evaluate_continuation(
        &self,
        state: &HandState,
        action: Card,
        root: &PlayerView,
        world_idx: usize,
        expired: &dyn Fn() -> bool,
    ) -> Option<f64> {
        let raw_u = self
            .0
            .rollout_until(state, root.seat, action, world_idx, || expired())?;
        Some((raw_u / utility_scale(root.objective)).clamp(0.0, 1.0))
    }
}

/// Adapter allowing any [`PolicyValueProvider`] to drive lightweight αμ root refinement.
pub struct PolicyValueAlphaMuOracle<'a, P: PolicyValueProvider> {
    pub policy: &'a P,
    pub seed: u64,
}

impl<P: PolicyValueProvider> AlphaMuOracle for PolicyValueAlphaMuOracle<'_, P> {
    fn opponent_play(
        &self,
        state: &HandState,
        seat: usize,
        root: &PlayerView,
        world_idx: usize,
    ) -> Card {
        let v = observation(state, seat, root);
        policy_play(&v, self.policy, mix(self.seed ^ world_idx as u64), false)
    }

    fn rank_focal_followups(&self, view: &PlayerView, max_k: usize) -> Vec<Card> {
        let legal_set = view.legal_moves();
        if legal_set.len() <= 1 {
            return legal_set.to_vec();
        }
        let logits = self.policy.policy_scores(view);
        canonical_top_k_followups(view, &logits, max_k)
    }

    fn evaluate_continuation(
        &self,
        state: &HandState,
        action: Card,
        root: &PlayerView,
        world_idx: usize,
        expired: &dyn Fn() -> bool,
    ) -> Option<f64> {
        rollout_checked(
            state,
            action,
            root,
            self.policy,
            mix(self.seed ^ world_idx as u64),
            &|| if expired() { Err(Expired) } else { Ok(()) },
        )
        .ok()
        .map(f64::from)
    }
}

/// Weighted mean and Kish-effective paired standard error of `a - b` under weights `w`.
fn weighted_paired_stats(a: &[f64], b: &[f64], w: &[f64]) -> (f64, f64) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), w.len());
    let mut sw = 0.0_f64;
    let mut sw2 = 0.0_f64;
    let mut sd = 0.0_f64;
    for i in 0..a.len() {
        let wi = w[i];
        if wi > 0.0 {
            sw += wi;
            sw2 += wi * wi;
            sd += wi * (a[i] - b[i]);
        }
    }
    if sw <= 0.0 {
        return (0.0, 0.0);
    }
    let mean = sd / sw;
    let n_eff = (sw * sw) / sw2.max(f64::MIN_POSITIVE);
    if n_eff <= 1.0 + 1e-9 {
        return (mean, 0.0);
    }
    let mut var_num = 0.0_f64;
    for i in 0..a.len() {
        let wi = w[i];
        if wi > 0.0 {
            let diff = (a[i] - b[i]) - mean;
            var_num += wi * diff * diff;
        }
    }
    let var = (var_num / sw).max(0.0);
    let se = (var / (n_eff - 1.0)).sqrt();
    (mean, se)
}

fn weighted_mean_vals(vals: &[f64], w: &[f64]) -> f64 {
    let mut sw = 0.0_f64;
    let mut sv = 0.0_f64;
    for (&v, &wi) in vals.iter().zip(w) {
        if wi > 0.0 {
            sw += wi;
            sv += wi * v;
        }
    }
    if sw > 0.0 { sv / sw } else { 0.0 }
}

/// Fast O(W) closeness gate for `pimc.rs` to check whether a root's top two PIMC racing
/// finalists are close enough on tricks 1–6 to justify αμ shared-followup refinement.
///
/// `leader_scores` and `runner_up_scores` are raw match-utility world vectors (in `[0, 50]` or
/// `[0, 100]` matching `objective`), aligned with `weights`.
pub fn should_trigger_alpha_mu(
    trick_idx: u8,
    leader_scores: &[f64],
    runner_up_scores: &[f64],
    weights: &[f64],
    objective: MatchObjective,
    cfg: &AlphaMuConfig,
) -> bool {
    if trick_idx > cfg.max_trick_idx {
        return false;
    }
    let n = leader_scores
        .len()
        .min(runner_up_scores.len())
        .min(weights.len());
    if n < cfg.min_bucket_support.max(2) {
        return false;
    }
    let inv_scale = 1.0 / utility_scale(objective);
    let (gap_raw, se_raw) = weighted_paired_stats(
        &leader_scores[..n],
        &runner_up_scores[..n],
        &weights[..n],
    );
    let gap = gap_raw.abs() * inv_scale;
    let se = se_raw * inv_scale;
    gap <= cfg.close_gap_u01.max(cfg.close_gap_se * se)
}

#[derive(Clone, Copy)]
struct AlphaMuBranch {
    state: HandState,
    weight: f64,
    world_idx: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlphaMuStop {
    Deadline,
    RolloutCap,
}

struct AlphaMuEnv<'a, O: AlphaMuOracle + ?Sized, T: Fn() -> Duration> {
    oracle: &'a O,
    root: &'a PlayerView,
    cfg: &'a AlphaMuConfig,
    elapsed: &'a T,
    budget: Duration,
}

impl<O: AlphaMuOracle + ?Sized, T: Fn() -> Duration> AlphaMuEnv<'_, O, T> {
    #[inline]
    fn check_deadline(&self) -> Result<(), AlphaMuStop> {
        if (self.elapsed)() >= self.budget {
            Err(AlphaMuStop::Deadline)
        } else {
            Ok(())
        }
    }

    fn eval_continuation(
        &self,
        state: &HandState,
        action: Card,
        world_idx: usize,
        rollouts_left: &mut usize,
        stats: &mut AlphaMuStats,
        is_ply2: bool,
    ) -> Result<f64, AlphaMuStop> {
        self.check_deadline()?;
        if *rollouts_left == 0 || stats.rollouts_used >= self.cfg.max_rollouts {
            return Err(AlphaMuStop::RolloutCap);
        }
        *rollouts_left -= 1;
        stats.rollouts_used += 1;
        if is_ply2 {
            stats.ply2_rollouts_used += 1;
        }
        let elapsed = self.elapsed;
        let budget = self.budget;
        let stop_fn = || elapsed() >= budget;
        self.oracle
            .evaluate_continuation(state, action, self.root, world_idx, &stop_fn)
            .ok_or(AlphaMuStop::Deadline)
    }
}

struct PlyCandidateEval {
    shared_vals: Vec<f64>,
    fused_vals: Vec<f64>,
    supported_weight_frac: f64,
    exact_supported_buckets: usize,
    coarse_supported_buckets: usize,
    changed_followups: usize,
}

fn advance_alpha_mu<O: AlphaMuOracle + ?Sized, T: Fn() -> Duration>(
    env: &AlphaMuEnv<'_, O, T>,
    mut state: HandState,
    action: Card,
    world_idx: usize,
) -> Result<(BucketKey, Option<CoarseIsKey>, HandState), AlphaMuStop> {
    let mut key = BucketKey {
        root_candidate: action.0,
        event_count: 0,
        events: [0; 6],
    };
    state.play_card(action);
    while !state.is_finished() && state.current_player() != env.root.seat {
        env.check_deadline()?;
        let seat = state.current_player();
        let c = env.oracle.opponent_play(&state, seat, env.root, world_idx);
        debug_assert!(state.legal_moves_for_current().contains(c));
        let idx = key.event_count as usize;
        if idx < key.events.len() {
            key.events[idx] = (((seat + 4 - env.root.seat) & 3) * 52 + c.index()) as u8;
        }
        key.event_count = key.event_count.saturating_add(1);
        state.play_card(c);
    }
    let coarse = if state.is_finished() {
        None
    } else {
        Some(coarse_is_key(action, &state, env.root.seat))
    };
    Ok((key, coarse, state))
}

#[allow(clippy::too_many_arguments)]
fn eval_supported_bucket<O: AlphaMuOracle + ?Sized, T: Fn() -> Duration>(
    env: &AlphaMuEnv<'_, O, T>,
    members: &[usize],
    advanced_states: &[HandState],
    base_branches: &[AlphaMuBranch],
    remaining_ply: u8,
    ply2_reserve: usize,
    rollouts_left: &mut usize,
    stats: &mut AlphaMuStats,
    is_ply2: bool,
    shared_out: &mut [f64],
    fused_out: &mut [f64],
) -> Result<bool, AlphaMuStop> {
    let n = members.len();
    debug_assert!(n >= 1);
    let rep_state = &advanced_states[members[0]];
    let rep_view = observation(rep_state, env.root.seat, env.root);
    let followups = env
        .oracle
        .rank_focal_followups(&rep_view, env.cfg.max_followups.max(1));
    if followups.is_empty() {
        return Ok(false);
    }
    if followups.len() == 1 {
        let b0 = followups[0];
        for &idx in members {
            let v = env.eval_continuation(
                &advanced_states[idx],
                b0,
                base_branches[idx].world_idx,
                rollouts_left,
                stats,
                is_ply2,
            )?;
            shared_out[idx] = v;
            fused_out[idx] = v;
        }
        return Ok(false);
    }

    let k = followups.len();
    let member_weights: Vec<f64> = members.iter().map(|&idx| base_branches[idx].weight).collect();
    let total_w: f64 = member_weights.iter().sum();
    let total_w2: f64 = member_weights.iter().map(|&w| w * w).sum();
    let max_w: f64 = member_weights.iter().copied().fold(0.0_f64, f64::max);
    let mut suffix_w = vec![0.0_f64; n];
    let mut acc_w = 0.0_f64;
    for i in (0..n).rev() {
        suffix_w[i] = acc_w;
        acc_w += member_weights[i];
    }

    let mut q_mat: Vec<Vec<f64>> = vec![Vec::with_capacity(n); k];
    debug_assert!(k <= 13);
    let mut completed_row = [false; 13];

    // Row 0: baseline consistent policy move (always evaluated across the full bucket).
    let mut best_weighted_sum = 0.0_f64;
    for i in 0..n {
        let idx = members[i];
        let q = env.eval_continuation(
            &advanced_states[idx],
            followups[0],
            base_branches[idx].world_idx,
            rollouts_left,
            stats,
            is_ply2,
        )?;
        q_mat[0].push(q);
        best_weighted_sum += member_weights[i] * q;
    }
    completed_row[0] = true;

    // Rows 1..k: evaluate challenger follow-ups with exact LOO-safe αμ optimistic upper-bound pruning.
    for m in 1..k {
        let mut running_sum = 0.0_f64;
        let mut pruned = false;
        for i in 0..n {
            let idx = members[i];
            let q = env.eval_continuation(
                &advanced_states[idx],
                followups[m],
                base_branches[idx].world_idx,
                rollouts_left,
                stats,
                is_ply2,
            )?;
            q_mat[m].push(q);
            running_sum += member_weights[i] * q;
            // Even if every remaining world scored 1.0, row `m` cannot beat `best_weighted_sum`
            // on the full bucket OR on any leave-one-out fold (which shifts sums by at most `max_w`).
            if i + 1 < n && (running_sum + suffix_w[i]) <= best_weighted_sum - max_w - 1e-12 {
                stats.pruned_followup_rollouts += n - 1 - i;
                pruned = true;
                break;
            }
        }
        if !pruned {
            completed_row[m] = true;
            if running_sum > best_weighted_sum {
                best_weighted_sum = running_sum;
            }
        }
    }

    // Optional ply-2 recursive shared-followup refinement when the bucket's top-2 follow-ups are close.
    if remaining_ply >= 2
        && !is_ply2
        && n >= env.cfg.ply2_min_worlds.max(env.cfg.min_bucket_support)
        && rep_state.trick_idx <= env.cfg.max_trick_idx
        && stats.ply2_rollouts_used < env.cfg.ply2_max_rollouts
    {
        let mut ranked = [0usize; 13];
        let mut ranked_len = 0usize;
        for m in 0..k {
            if completed_row[m] {
                ranked[ranked_len] = m;
                ranked_len += 1;
            }
        }
        if ranked_len >= 2 {
            let mut means = [f64::NEG_INFINITY; 13];
            for &m in &ranked[..ranked_len] {
                means[m] = weighted_mean_vals(&q_mat[m], &member_weights);
            }
            ranked[..ranked_len]
                .sort_by(|&a, &b| means[b].total_cmp(&means[a]).then(a.cmp(&b)));
            let (m0, m1) = (ranked[0], ranked[1]);
            let (gap, se) = weighted_paired_stats(&q_mat[m0], &q_mat[m1], &member_weights);
            if gap <= env.cfg.close_gap_u01.max(env.cfg.close_gap_se * se) {
                let sub_branches: Vec<AlphaMuBranch> = members
                    .iter()
                    .map(|&idx| AlphaMuBranch {
                        state: advanced_states[idx],
                        weight: base_branches[idx].weight,
                        world_idx: base_branches[idx].world_idx,
                    })
                    .collect();
                let avail_for_ply2 = rollouts_left.saturating_sub(ply2_reserve);
                let init_ply2 = env
                    .cfg
                    .ply2_max_rollouts
                    .saturating_sub(stats.ply2_rollouts_used)
                    .min(avail_for_ply2);
                if init_ply2 >= 2 * n {
                    let mut ply2_left = init_ply2;
                    let sub_cands = [followups[m0], followups[m1]];
                    let ply2_res = eval_ply_states(
                        env,
                        &sub_branches,
                        &sub_cands,
                        1,
                        &mut ply2_left,
                        stats,
                        true,
                    );
                    let consumed = init_ply2.saturating_sub(ply2_left);
                    *rollouts_left = rollouts_left.saturating_sub(consumed);
                    match ply2_res {
                        Ok(ply2_evals) => {
                            if ply2_evals
                                .iter()
                                .any(|e| e.supported_weight_frac >= env.cfg.min_repeat_mass)
                            {
                                q_mat[m0] = ply2_evals[0].shared_vals.clone();
                                q_mat[m1] = ply2_evals[1].shared_vals.clone();
                                stats.ply2_buckets_refined += 1;
                            }
                        }
                        Err(AlphaMuStop::RolloutCap) => {
                            // Gracefully keep ply-1 evaluations when only the ply-2 rollout sub-cap fired.
                        }
                        Err(AlphaMuStop::Deadline) => return Err(AlphaMuStop::Deadline),
                    }
                }
            }
        }
    }

    // Full-sample fitted action check for diagnostics.
    let mut fitted_m = 0usize;
    let mut best_gain = 0.0_f64;
    for m in 1..k {
        if !completed_row[m] {
            continue;
        }
        let (diff, se) = weighted_paired_stats(&q_mat[m], &q_mat[0], &member_weights);
        if diff > env.cfg.followup_margin_u01.max(env.cfg.followup_margin_se * se)
            && diff > best_gain
        {
            fitted_m = m;
            best_gain = diff;
        }
    }

    // Leave-One-Out (LOO) cross-fitted consistent policy values: O(K) per world, zero winner's curse,
    // zero extra rollouts, and immune to single-world strategy fusion.
    let mut sum_d = [0.0_f64; 13];
    let mut sum_d2 = [0.0_f64; 13];
    for m in 1..k {
        if !completed_row[m] {
            continue;
        }
        for i in 0..n {
            let d = q_mat[m][i] - q_mat[0][i];
            sum_d[m] += member_weights[i] * d;
            sum_d2[m] += member_weights[i] * d * d;
        }
    }

    for i in 0..n {
        let wi = member_weights[i];
        let w_rem = total_w - wi;
        let w2_rem = (total_w2 - wi * wi).max(0.0);
        let n_eff_rem = if w2_rem > 0.0 {
            (w_rem * w_rem) / w2_rem
        } else {
            0.0
        };
        let mut chosen_m = 0usize;
        let mut best_loo_diff = 0.0_f64;
        if w_rem > 0.0 && n_eff_rem > 1.0 + 1e-9 {
            for m in 1..k {
                if !completed_row[m] {
                    continue;
                }
                let di = q_mat[m][i] - q_mat[0][i];
                let mean_rem = (sum_d[m] - wi * di) / w_rem;
                let var_rem = ((sum_d2[m] - wi * di * di) / w_rem - mean_rem * mean_rem).max(0.0);
                let se_rem = (var_rem / (n_eff_rem - 1.0)).sqrt();
                let thresh = env
                    .cfg
                    .followup_margin_u01
                    .max(env.cfg.followup_margin_se * se_rem);
                if mean_rem > thresh && mean_rem > best_loo_diff {
                    chosen_m = m;
                    best_loo_diff = mean_rem;
                }
            }
        }
        let idx = members[i];
        shared_out[idx] = q_mat[chosen_m][i];
        let mut best_world = q_mat[0][i];
        for m in 1..k {
            if i < q_mat[m].len() && q_mat[m][i] > best_world {
                best_world = q_mat[m][i];
            }
        }
        fused_out[idx] = best_world;
    }

    Ok(fitted_m != 0)
}

fn eval_ply_states<O: AlphaMuOracle + ?Sized, T: Fn() -> Duration>(
    env: &AlphaMuEnv<'_, O, T>,
    base_branches: &[AlphaMuBranch],
    candidates: &[Card],
    remaining_ply: u8,
    rollouts_left: &mut usize,
    stats: &mut AlphaMuStats,
    is_ply2: bool,
) -> Result<Vec<PlyCandidateEval>, AlphaMuStop> {
    let n = base_branches.len();
    let total_weight: f64 = base_branches.iter().map(|b| b.weight).sum();
    let min_support = env.cfg.min_bucket_support.max(2);
    let mut results = Vec::with_capacity(candidates.len());

    for (cand_pos, &cand) in candidates.iter().enumerate() {
        env.check_deadline()?;
        let remaining_cands = candidates.len().saturating_sub(cand_pos + 1);
        let ply2_reserve = if env.cfg.retain_completed_on_cap && !is_ply2 {
            remaining_cands.saturating_mul(n).saturating_mul(2)
        } else {
            0
        };
        let eval_cand = |rollouts_left: &mut usize,
                         stats: &mut AlphaMuStats|
         -> Result<PlyCandidateEval, AlphaMuStop> {
            let mut advanced_states = Vec::with_capacity(n);
            let mut coarse_keys = Vec::with_capacity(n);
            let mut exact_buckets: HashMap<BucketKey, Vec<usize>> = HashMap::new();
            let mut shared_vals = vec![0.0_f64; n];
            let mut fused_vals = vec![0.0_f64; n];

            for (i, b) in base_branches.iter().enumerate() {
                let (exact_key, coarse_key, next_state) =
                    advance_alpha_mu(env, b.state, cand, b.world_idx)?;
                if next_state.is_finished() {
                    let tv = f64::from(terminal(&next_state, env.root.seat));
                    shared_vals[i] = tv;
                    fused_vals[i] = tv;
                } else {
                    exact_buckets.entry(exact_key).or_default().push(i);
                }
                advanced_states.push(next_state);
                coarse_keys.push(coarse_key);
            }

            // Deterministic traversal order across exact buckets.
            let mut exact_groups: Vec<(BucketKey, Vec<usize>)> =
                exact_buckets.into_iter().collect();
            exact_groups
                .sort_unstable_by_key(|(k, _)| (k.root_candidate, k.event_count, k.events));

            let mut supported_weight = 0.0_f64;
            let mut exact_supported = 0usize;
            let mut coarse_supported = 0usize;
            let mut changed_followups = 0usize;
            let mut sparse_indices: Vec<usize> = Vec::new();

            // Tier 1: Exact IS buckets with sufficient support.
            for (_, members) in exact_groups {
                if members.len() >= min_support {
                    exact_supported += 1;
                    supported_weight += members
                        .iter()
                        .map(|&idx| base_branches[idx].weight)
                        .sum::<f64>();
                    let changed = eval_supported_bucket(
                        env,
                        &members,
                        &advanced_states,
                        base_branches,
                        remaining_ply,
                        ply2_reserve,
                        rollouts_left,
                        stats,
                        is_ply2,
                        &mut shared_vals,
                        &mut fused_vals,
                    )?;
                    changed_followups += usize::from(changed);
                } else {
                    sparse_indices.extend(members);
                }
            }

            // Tier 2 (optional): Pool sparse exact buckets into public-observable CoarseIsKey buckets.
            let mut unsupported_indices: Vec<usize> = Vec::new();
            if env.cfg.allow_coarse_fallback && sparse_indices.len() >= min_support {
                let mut coarse_buckets: HashMap<CoarseIsKey, Vec<usize>> = HashMap::new();
                for idx in sparse_indices {
                    if let Some(ck) = coarse_keys[idx] {
                        coarse_buckets.entry(ck).or_default().push(idx);
                    }
                }
                let mut coarse_groups: Vec<(CoarseIsKey, Vec<usize>)> =
                    coarse_buckets.into_iter().collect();
                coarse_groups.sort_unstable_by_key(|(k, _)| *k);
                for (_, members) in coarse_groups {
                    if members.len() >= min_support {
                        coarse_supported += 1;
                        supported_weight += members
                            .iter()
                            .map(|&idx| base_branches[idx].weight)
                            .sum::<f64>();
                        let changed = eval_supported_bucket(
                            env,
                            &members,
                            &advanced_states,
                            base_branches,
                            remaining_ply,
                            ply2_reserve,
                            rollouts_left,
                            stats,
                            is_ply2,
                            &mut shared_vals,
                            &mut fused_vals,
                        )?;
                        changed_followups += usize::from(changed);
                    } else {
                        unsupported_indices.extend(members);
                    }
                }
            } else {
                unsupported_indices = sparse_indices;
            }

            // Tier 3: Unsupported singleton/tiny buckets strictly play baseline policy b_0 (zero fusion!).
            unsupported_indices.sort_unstable();
            for idx in unsupported_indices {
                let v = observation(&advanced_states[idx], env.root.seat, env.root);
                let b0 = env
                    .oracle
                    .rank_focal_followups(&v, 1)
                    .first()
                    .copied()
                    .unwrap_or_else(|| v.legal_moves().first().unwrap());
                let q = env.eval_continuation(
                    &advanced_states[idx],
                    b0,
                    base_branches[idx].world_idx,
                    rollouts_left,
                    stats,
                    is_ply2,
                )?;
                shared_vals[idx] = q;
                fused_vals[idx] = q;
            }

            let supported_weight_frac = if total_weight > 0.0 {
                (supported_weight / total_weight).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Ok(PlyCandidateEval {
                shared_vals,
                fused_vals,
                supported_weight_frac,
                exact_supported_buckets: exact_supported,
                coarse_supported_buckets: coarse_supported,
                changed_followups,
            })
        };

        match eval_cand(rollouts_left, stats) {
            Ok(ev) => results.push(ev),
            Err(AlphaMuStop::RolloutCap)
                if env.cfg.retain_completed_on_cap && !is_ply2 && results.len() >= 2 =>
            {
                stats.rollout_cap_hit = true;
                break;
            }
            Err(stop) => return Err(stop),
        }
    }

    Ok(results)
}

fn sanitize_root(root: &PlayerView) -> PlayerView {
    let mut clean = *root;
    clean.initial_hand = CardSet::EMPTY;
    if clean.passed_out.len() != 3 {
        clean.passed_to = None;
        clean.passed_out = CardSet::EMPTY;
    }
    if clean.received.len() != 3 {
        clean.received_from = None;
        clean.received = CardSet::EMPTY;
    }
    clean
}

/// Lightweight 1-to-2-ply αμ / shared-followup root refinement for close early-game decisions
/// (tricks 1–6), generic over [`AlphaMuOracle`] and clock source (100% WASM-safe).
///
/// Re-evaluates the top 2–3 close root candidates across a shared posterior world vector under a
/// **consistent single policy per information set** (Leave-One-Out cross-fitted, with exact
/// LOO-safe αμ optimistic upper-bound pruning and optional 2-ply recursion), strictly bounded by
/// `cfg.budget_ms` and `cfg.max_rollouts`. Never overrides `candidates[0]` on deadline/cap expiry.
pub fn refine_root_alpha_mu<O: AlphaMuOracle + ?Sized>(
    oracle: &O,
    root: &PlayerView,
    candidates: &[Card],
    worlds: &[SampledWorld],
    cfg: &AlphaMuConfig,
    elapsed: impl Fn() -> Duration,
) -> AlphaMuResult {
    let legal = root.legal_moves();
    let pimc_leader = candidates
        .first()
        .copied()
        .unwrap_or_else(|| legal.first().expect("at least one legal move"));
    let finish = |chosen_card: Card,
                  overrode_leader: bool,
                  cand_scores: Vec<AlphaMuCandidateScore>,
                  mut stats: AlphaMuStats| {
        stats.elapsed_us = elapsed().as_micros() as u64;
        AlphaMuResult {
            chosen_card,
            pimc_leader,
            overrode_leader,
            candidates: cand_scores,
            stats,
        }
    };

    if root.trick_idx > cfg.max_trick_idx || candidates.len() < 2 || worlds.is_empty() {
        return finish(pimc_leader, false, Vec::new(), AlphaMuStats::default());
    }

    let max_cands = cfg.max_root_candidates.clamp(2, 3);
    let active_cands: Vec<Card> = candidates
        .iter()
        .copied()
        .filter(|&c| legal.contains(c))
        .take(max_cands)
        .collect();
    if active_cands.len() < 2 {
        return finish(pimc_leader, false, Vec::new(), AlphaMuStats::default());
    }

    let n_worlds = worlds.len().min(cfg.max_worlds.max(1));
    let clean_root = sanitize_root(root);

    let mut raw_weights: Vec<f64> = worlds[..n_worlds]
        .iter()
        .map(|w| {
            if w.weight.is_finite() && w.weight > 0.0 {
                w.weight
            } else {
                0.0
            }
        })
        .collect();
    let total_w: f64 = raw_weights.iter().sum();
    if total_w <= 0.0 {
        for w in &mut raw_weights {
            *w = 1.0;
        }
    }

    let base_branches: Vec<AlphaMuBranch> = worlds[..n_worlds]
        .iter()
        .enumerate()
        .map(|(i, w)| AlphaMuBranch {
            state: GrandmasterBot::build_determinized_state(&clean_root, w.hands),
            weight: raw_weights[i],
            world_idx: i,
        })
        .collect();

    let mut stats = AlphaMuStats {
        triggered: true,
        worlds_used: n_worlds,
        ..AlphaMuStats::default()
    };
    let budget = Duration::from_millis(cfg.budget_ms);
    let env = AlphaMuEnv {
        oracle,
        root: &clean_root,
        cfg,
        elapsed: &elapsed,
        budget,
    };
    let mut rollouts_left = cfg.max_rollouts;
    let evals = match eval_ply_states(
        &env,
        &base_branches,
        &active_cands,
        cfg.max_ply.clamp(1, 2),
        &mut rollouts_left,
        &mut stats,
        false,
    ) {
        Ok(v) => v,
        Err(AlphaMuStop::Deadline) => {
            stats.deadline_hit = true;
            return finish(pimc_leader, false, Vec::new(), stats);
        }
        Err(AlphaMuStop::RolloutCap) => {
            stats.rollout_cap_hit = true;
            return finish(pimc_leader, false, Vec::new(), stats);
        }
    };

    if elapsed() >= budget {
        stats.deadline_hit = true;
        return finish(pimc_leader, false, Vec::new(), stats);
    }

    let scale = utility_scale(clean_root.objective);
    let leader_shared = &evals[0].shared_vals;
    let mut cand_scores = Vec::with_capacity(active_cands.len());
    for (idx, (&card, ev)) in active_cands.iter().zip(&evals).enumerate() {
        let shared_ev = weighted_mean_vals(&ev.shared_vals, &raw_weights);
        let fused_ev = weighted_mean_vals(&ev.fused_vals, &raw_weights);
        let (gain, se) = if idx == 0 {
            (0.0, 0.0)
        } else {
            weighted_paired_stats(&ev.shared_vals, leader_shared, &raw_weights)
        };
        cand_scores.push(AlphaMuCandidateScore {
            card,
            shared_ev_u01: shared_ev,
            shared_ev_utility: shared_ev * scale,
            fused_ev_u01: fused_ev,
            fusion_gap_u01: (fused_ev - shared_ev).max(0.0),
            gain_vs_leader_u01: gain,
            se_vs_leader_u01: se,
            supported_weight_frac: ev.supported_weight_frac,
            exact_supported_buckets: ev.exact_supported_buckets,
            coarse_supported_buckets: ev.coarse_supported_buckets,
            changed_followups: ev.changed_followups,
        });
    }

    let supported_cands = cand_scores
        .iter()
        .filter(|c| c.supported_weight_frac >= cfg.min_repeat_mass)
        .count();
    let mut best_card = active_cands[0];
    let mut best_gain = 0.0_f64;
    if supported_cands >= 2 {
        for c in cand_scores.iter().skip(1) {
            let threshold = cfg
                .root_override_margin_u01
                .max(cfg.root_override_margin_se * c.se_vs_leader_u01);
            if c.gain_vs_leader_u01 > threshold
                && (c.gain_vs_leader_u01 > best_gain
                    || (c.gain_vs_leader_u01 == best_gain && c.card < best_card))
            {
                best_card = c.card;
                best_gain = c.gain_vs_leader_u01;
            }
        }
    }

    let overrode = best_card != active_cands[0];
    finish(best_card, overrode, cand_scores, stats)
}

/// WASM-safe [`GrandmasterBot`] entrypoint for lightweight 1-to-2-ply αμ root refinement.
pub fn refine_root_alpha_mu_gm_with_clock(
    bot: &GrandmasterBot,
    root: &PlayerView,
    candidates: &[Card],
    worlds: &[SampledWorld],
    cfg: &AlphaMuConfig,
    elapsed: impl Fn() -> Duration,
) -> AlphaMuResult {
    let oracle = GmAlphaMuOracle(bot);
    refine_root_alpha_mu(&oracle, root, candidates, worlds, cfg, elapsed)
}

/// Native [`GrandmasterBot`] entrypoint for lightweight 1-to-2-ply αμ root refinement using
/// `std::time::Instant::now()` with strict `< 15 ms` default budget enforcement.
#[cfg(not(target_arch = "wasm32"))]
pub fn refine_root_alpha_mu_gm(
    bot: &GrandmasterBot,
    root: &PlayerView,
    candidates: &[Card],
    worlds: &[SampledWorld],
    cfg: &AlphaMuConfig,
) -> AlphaMuResult {
    let start = std::time::Instant::now();
    refine_root_alpha_mu_gm_with_clock(bot, root, candidates, worlds, cfg, || start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn advance(
        st: HandState,
        a: Card,
        root: &PlayerView,
        policy: &impl PolicyValueProvider,
        seed: u64,
    ) -> (BucketKey, Branch) {
        advance_checked(st, a, root, policy, seed, &|| Ok(())).unwrap()
    }
    fn rollout(
        st: &HandState,
        a: Card,
        root: &PlayerView,
        policy: &impl PolicyValueProvider,
        seed: u64,
    ) -> f32 {
        rollout_checked(st, a, root, policy, seed, &|| Ok(())).unwrap()
    }
    fn evaluate_branch(
        key: BucketKey,
        b: &Branch,
        map: &HashMap<BucketKey, Frozen>,
        cache: &mut HashMap<BucketKey, f32>,
        root: &PlayerView,
        policy: &impl PolicyValueProvider,
        mode: VariantMode,
    ) -> (f32, bool) {
        evaluate_checked(key, b, map, cache, root, policy, mode, &|| Ok(())).unwrap()
    }
    struct Flat;
    impl PolicyValueProvider for Flat {
        fn policy_scores(&self, _: &PlayerView) -> [f32; 52] {
            [0.; 52]
        }
        fn value_u01(&self, _: &PlayerView) -> f32 {
            0.375
        }
    }
    struct Known([CardSet; 4]);
    impl BeliefProvider for Known {
        type Error = std::convert::Infallible;
        fn prepare<'a>(
            &'a self,
            _: &'a PlayerView,
        ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error> {
            Ok(|_| self.0)
        }
    }
    fn gm() -> GrandmasterBot {
        GrandmasterBot::new(
            "test",
            crate::bots::HeuristicWeights::gen8_champion(),
            PimcConfig::standard(),
        )
    }
    fn late(seed: u64) -> HandState {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut st = HandState::new(
            Deal::random(&mut rng),
            PassDirection::Hold,
            [35, 50, 62, 70],
            100,
        );
        while st.played.len() < 43 {
            let legal = st.legal_moves_for_current().to_vec();
            st.play_card(legal[rng.gen_range(0..legal.len())]);
        }
        st
    }
    fn conflict() -> (PlayerView, Card, Branch, Branch, Card, Card) {
        // Seed reconstructs all 43 legal public plays. Only the unplayed JD
        // and TH change hands; both exchanges agree with the entire history.
        let state = late(120);
        let root = state.view_for(state.current_player());
        let a = Card(10);
        let mut other = state;
        let (x, y) = (Card(22), Card(47));
        assert!(state.hands[3].contains(x) && state.hands[0].contains(y));
        assert!(!root.is_void(3, y.suit()) && !root.is_void(0, x.suit()));
        other.hands[3] = other.hands[3].without(x).with(y);
        other.hands[0] = other.hands[0].without(y).with(x);
        let deal = crate::core::Deal {
            hands: std::array::from_fn(|s| other.hands[s].union(root.played_by[s])),
        };
        let mut replay = HandState::new(
            deal,
            PassDirection::Hold,
            root.match_scores,
            root.target_score,
        );
        let public = root.history[..root.history_len as usize]
            .iter()
            .flat_map(|t| t.cards)
            .chain(root.trick_cards[..root.trick_len as usize].iter().copied());
        for c in public {
            assert!(replay.legal_moves_for_current().contains(c));
            replay.play_card(c);
        }
        assert_eq!(root, replay.view_for(root.seat));
        let (key, b1) = advance(state, a, &root, &Flat, 1);
        let (key2, b2) = advance(replay, a, &root, &Flat, 1);
        assert_eq!(key, key2);
        assert_eq!(key.event_count, 0);
        let choices = b1.state.legal_moves_for_current().to_vec();
        assert_eq!(choices.len(), 2);
        (root, a, b1, b2, choices[1], choices[0])
    }
    #[test]
    fn shared_followup_vs_per_world_dd_maxima() {
        let (root, a, b1, b2, opt1, opt2) = conflict();
        assert_eq!(
            observation(&b1.state, root.seat, &root),
            observation(&b2.state, root.seat, &root)
        );
        let key = BucketKey {
            root_candidate: a.0,
            event_count: 0,
            events: [0; 6],
        };
        // Twelve worlds favor opt1, four favor opt2. F must fit opt1
        // even when it later encounters a fresh opt2 world.
        let fit: Vec<_> = (0..16)
            .map(|i| Branch {
                state: if i < 12 { b1.state } else { b2.state },
                seed: i,
            })
            .collect();
        let frozen = fit_bucket(&fit, &root, &Flat, F_FullGatedBucket, &|| Ok(())).unwrap();
        assert_eq!(frozen.action, opt1);
        let map = HashMap::from([(key, frozen)]);
        let mut cache = HashMap::new();
        assert_ne!(opt1, opt2);
        let mut strict = false;
        for (br, opt) in [(&b1, opt1), (&b2, opt2)] {
            let dd = EndgameState::from_determinized(&br.state.view_for(root.seat), br.state.hands);
            let (vals, exact) = with_thread_local_solver(3000, |s| s.solve_root_checked(&dd));
            assert!(exact);
            let dd_opt = vals
                .iter()
                .max_by(|a, b| a.1[root.seat].total_cmp(&b.1[root.seat]))
                .unwrap();
            assert_eq!(dd_opt.0, opt);
            let (f, hit) =
                evaluate_branch(key, br, &map, &mut cache, &root, &Flat, F_FullGatedBucket);
            assert!(hit);
            assert_eq!(f, rollout(&br.state, frozen.action, &root, &Flat, br.seed));
            let (h, _) = evaluate_branch(
                key,
                br,
                &map,
                &mut cache,
                &root,
                &Flat,
                H_PerWorldMaxDiagnostic,
            );
            assert_eq!(h, normalize(dd_opt.1[root.seat], root.objective));
            strict |= h > f;
        }
        assert!(strict);
    }

    #[test]
    fn next_observation_with_six_intervening_plays() {
        // All 13 clubs belong to one suit hand initially. Move the ace
        // to LHO and one smaller club to each of the remaining opponents.
        let mut hands = Suit::ALL.map(|s| CardSet(s.mask_bits()));
        for (seat, club, other) in [(1, 12, 13), (2, 1, 26), (3, 2, 39)] {
            hands[0] = hands[0].without(Card(club)).with(Card(other));
            hands[seat] = hands[seat].without(Card(other)).with(Card(club));
        }
        let state = HandState::new(Deal { hands }, PassDirection::Hold, [0; 4], 100);
        let root = state.view_for(0);
        let (key, b) = advance(state, Card::TWO_CLUBS, &root, &Flat, 123);
        assert_eq!(key.event_count, 6);
        assert_eq!(key.events.map(|e| e / 52), [1, 2, 3, 1, 2, 3]);
        assert_eq!(b.state.trick_leader, 1);
        assert_eq!(b.state.trick_len, 3);
        assert_eq!(b.state.current_player(), 0);
        let (_, _, zero, _, _, _) = conflict();
        assert_eq!(zero.state.trick_len, 0);
    }

    #[test]
    fn ordered_keys_survive_hash_collisions() {
        use std::hash::{BuildHasherDefault, Hasher};
        #[derive(Default)]
        struct Collision;
        impl Hasher for Collision {
            fn write(&mut self, _: &[u8]) {}
            fn finish(&self) -> u64 {
                0
            }
        }
        let a = BucketKey {
            root_candidate: 3,
            event_count: 2,
            events: [52 + 5, 104 + 8, 0, 0, 0, 0],
        };
        let b = BucketKey {
            events: [52 + 8, 104 + 5, 0, 0, 0, 0],
            ..a
        };
        let mut m = HashMap::<_, _, BuildHasherDefault<Collision>>::default();
        m.insert(a, 1);
        m.insert(b, 2);
        m.insert(
            BucketKey {
                root_candidate: 4,
                ..a
            },
            3,
        );
        assert_eq!(m.len(), 3);
        assert_eq!(m[&a], 1);
        assert_eq!(m[&b], 2);
    }

    #[test]
    fn partial_pass_evidence_for_every_direction_and_missing_edges() {
        for dir in [
            PassDirection::Left,
            PassDirection::Right,
            PassDirection::Across,
            PassDirection::Hold,
        ] {
            let mut rng = SmallRng::seed_from_u64(77);
            let mut st = HandState::new(Deal::random(&mut rng), dir, [0; 4], 75);
            let passes = st.hands.map(|h| h.to_vec()[..3].try_into().unwrap());
            st.apply_passes(passes);
            for me in 0..4 {
                for flags in 0..4 {
                    let mut root = st.view_for(me);
                    if flags & 1 == 0 {
                        root.passed_out = CardSet::EMPTY;
                    }
                    if flags & 2 == 0 {
                        root.received = CardSet::EMPTY;
                    }
                    let sim = GrandmasterBot::build_determinized_state(&root, st.hands);
                    for seat in 0..4 {
                        let v = observation(&sim, seat, &root);
                        assert_eq!(v.initial_hand, CardSet::EMPTY);
                        let outgoing = dir != PassDirection::Hold
                            && ((seat == me && flags & 1 != 0)
                                || (Some(seat) == dir.sender(me) && flags & 2 != 0));
                        let incoming = dir != PassDirection::Hold
                            && ((seat == me && flags & 2 != 0)
                                || (Some(seat) == dir.recipient(me) && flags & 1 != 0));
                        assert_eq!(
                            v.passed_to,
                            if outgoing { dir.recipient(seat) } else { None }
                        );
                        assert_eq!(
                            v.received_from,
                            if incoming { dir.sender(seat) } else { None }
                        );
                        assert_eq!(
                            v.passed_out,
                            if outgoing {
                                st.passed[seat]
                            } else {
                                CardSet::EMPTY
                            }
                        );
                        assert_eq!(
                            v.received,
                            if incoming {
                                st.received[seat]
                            } else {
                                CardSet::EMPTY
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unseen_and_sparse_buckets_share_cached_focal_value() {
        let (root, a, b1, b2, _, _) = conflict();
        let key = BucketKey {
            root_candidate: a.0,
            event_count: 0,
            events: [0; 6],
        };
        let mut cache = HashMap::new();
        let mut map = HashMap::new();
        for b in [&b1, &b2] {
            assert_eq!(
                evaluate_branch(key, b, &map, &mut cache, &root, &Flat, F_FullGatedBucket),
                (0.375, false)
            );
            let sparse = fit_bucket(
                std::slice::from_ref(b),
                &root,
                &Flat,
                F_FullGatedBucket,
                &|| Ok(()),
            )
            .unwrap();
            assert_eq!(
                sparse.action,
                b.state.legal_moves_for_current().first().unwrap()
            );
            map.insert(key, sparse);
        }
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn reserve_uses_complete_plan_p95_and_runtime() {
        let mut c = CostTable::default();
        assert!(!c.permits(2, 0, Duration::MAX));
        c.record(2, 0, &mut (1..=100).collect::<Vec<_>>());
        assert!(!c.permits(2, 2, Duration::from_nanos(104499)));
        assert!(c.permits(2, 2, Duration::from_nanos(104500)));
        assert!(!c.permits(3, 2, Duration::MAX));
        assert!(!c.permits(2, 3, Duration::MAX));
        c.runtime = Runtime::Wasm;
        assert!(!c.permits(2, 0, Duration::MAX));
    }

    #[test]
    fn exact_gate_fits_repeated_immediate_leads_and_probe_returns_to_pimc() {
        struct Lowest;
        impl PolicyValueProvider for Lowest {
            fn policy_scores(&self, _: &PlayerView) -> [f32; 52] {
                std::array::from_fn(|i| -(i as f32) * 1000.)
            }
            fn value_u01(&self, _: &PlayerView) -> f32 {
                panic!("all buckets supported")
            }
        }
        let mut hands = Suit::ALL.map(|s| CardSet(s.mask_bits()));
        for (seat, club, other) in [(1, 0, 13), (2, 1, 26), (3, 2, 39)] {
            hands[0] = hands[0].without(Card(club)).with(Card(other));
            hands[seat] = hands[seat].without(Card(other)).with(Card(club));
        }
        let mut state = HandState::new(Deal { hands }, PassDirection::Hold, [0; 4], 100);
        for c in 0..3 {
            state.play_card(Card(c));
        }
        let root = state.view_for(0);
        let belief = Known(state.hands);
        let gm = gm();
        let mut costs = CostTable::default();
        costs.record(3, 0, &mut [1]);
        for mode in [
            D_OccupancyProbeOnly,
            E_GatedGreedyFollowup,
            F_FullGatedBucket,
            H_PerWorldMaxDiagnostic,
        ] {
            let ticks = Cell::new(0);
            let cfg = SearchConfig {
                mode,
                seed: 8,
                budget: Duration::from_millis(100),
                costs: &costs,
                wave1: &gm,
            };
            let decision = decide_with_clock(
                &root,
                &belief,
                &Lowest,
                &cfg,
                || {
                    ticks.set(ticks.get() + 1);
                    Duration::from_nanos(ticks.get() * 100)
                },
                None,
            )
            .unwrap();
            assert_eq!(decision.stats.repeat_mass, vec![1.; 3]);
            if mode == D_OccupancyProbeOnly {
                assert!(!decision.stats.triggered);
                assert!(decision.stats.complete_pimc_worlds > 16);
            } else {
                assert!(decision.stats.triggered && !decision.stats.deadline_missed);
                assert_eq!(decision.stats.complete_evaluation_worlds, 32);
                assert_eq!(decision.stats.supported_bucket_mass, 1.);
                assert_eq!(decision.card, root.legal_moves().first().unwrap());
            }
        }
    }

    #[test]
    fn slow_prepare_returns_completed_pimc_before_drawing_a_particle() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Slow(AtomicBool);
        impl BeliefProvider for Slow {
            type Error = std::convert::Infallible;
            fn prepare<'a>(
                &'a self,
                _: &'a PlayerView,
            ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error> {
                self.0.store(true, Ordering::Relaxed);
                Ok(|_| panic!("draw after preparation exhausted the clock"))
            }
        }
        let st = late(120);
        let root = st.view_for(st.current_player());
        let gm = gm();
        let costs = CostTable::default();
        let cfg = SearchConfig {
            mode: F_FullGatedBucket,
            seed: 17,
            budget: Duration::from_millis(25),
            costs: &costs,
            wave1: &gm,
        };
        let expected = initial_pimc(&root, &root.legal_moves().to_vec(), &cfg);
        let slow = Slow(AtomicBool::new(false));
        let d = decide_with_clock(
            &root,
            &slow,
            &Flat,
            &cfg,
            || {
                if slow.0.load(Ordering::Relaxed) {
                    cfg.budget
                } else {
                    Duration::ZERO
                }
            },
            None,
        )
        .unwrap();
        assert!(d.stats.deadline_missed && !d.stats.triggered);
        assert_eq!(d.card, expected);
    }

    #[test]
    fn fresh_streams_complete_blocks_and_interruptions() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct Instrumented {
            hands: [CardSet; 4],
            draws: Arc<AtomicUsize>,
            prepares: AtomicUsize,
            seeds: std::sync::Mutex<Vec<u64>>,
        }
        impl BeliefProvider for Instrumented {
            type Error = std::convert::Infallible;
            fn prepare<'a>(
                &'a self,
                _: &'a PlayerView,
            ) -> Result<impl Fn(u64) -> [CardSet; 4] + 'a, Self::Error> {
                self.prepares.fetch_add(1, Ordering::Relaxed);
                Ok(|s| {
                    self.seeds.lock().unwrap().push(s);
                    self.draws.fetch_add(1, Ordering::Relaxed);
                    self.hands
                })
            }
        }
        let state = late(120);
        let root = state.view_for(state.current_player());
        let draws = Arc::new(AtomicUsize::new(0));
        let provider = Instrumented {
            hands: state.hands,
            draws: draws.clone(),
            prepares: 0.into(),
            seeds: Default::default(),
        };
        let gm = gm();
        let costs = CostTable::default();
        let cfg = SearchConfig {
            mode: G_UngatedBucket,
            seed: 7,
            budget: Duration::from_secs(1),
            costs: &costs,
            wave1: &gm,
        };
        let last_world_checks = Cell::new(0);
        let full = decide_with_clock(
            &root,
            &provider,
            &Flat,
            &cfg,
            || {
                if draws.load(Ordering::Relaxed) == 16 + 64 + 32 {
                    last_world_checks.set(last_world_checks.get() + 1);
                }
                Duration::ZERO
            },
            None,
        )
        .unwrap();
        assert!(last_world_checks.get() >= 5);
        assert_eq!(full.stats.complete_pimc_worlds, 16);
        assert_eq!(full.stats.complete_evaluation_worlds, 32);
        assert!(full.stats.triggered && full.stats.supported_bucket_mass > 0.);
        let seeds = provider.seeds.lock().unwrap().clone();
        assert_eq!(seeds.len(), 16 + 64 + 32);
        assert_eq!(
            seeds.iter().collect::<std::collections::HashSet<_>>().len(),
            seeds.len()
        );
        assert_eq!(provider.prepares.load(Ordering::Relaxed), 1);

        // Interrupt the final candidate of particle 32, before committing evaluation.
        draws.store(0, Ordering::Relaxed);
        let calls = Cell::new(0);
        let partial = decide_with_clock(
            &root,
            &provider,
            &Flat,
            &cfg,
            || {
                if draws.load(Ordering::Relaxed) == 16 + 64 + 32 {
                    calls.set(calls.get() + 1);
                }
                if calls.get() >= last_world_checks.get() - 2 {
                    cfg.budget
                } else {
                    Duration::ZERO
                }
            },
            None,
        )
        .unwrap();
        assert!(partial.stats.deadline_missed);
        assert_eq!(partial.stats.complete_evaluation_worlds, 0);
        assert_eq!(partial.card, full.pimc_fallback);
        assert!(root.legal_moves().contains(partial.card));

        // An existing PIMC result can also arrive after the deadline itself.
        let before = provider.prepares.load(Ordering::Relaxed);
        let expired = decide_with_clock(
            &root,
            &provider,
            &Flat,
            &cfg,
            || cfg.budget,
            Some(partial.card),
        )
        .unwrap();
        assert_eq!(expired.card, partial.card);
        assert_eq!(provider.prepares.load(Ordering::Relaxed), before);
    }

    fn early_lead_state() -> HandState {
        // Seat 0 holds 5C..AC + 2D + 2S + 2H; seats 1,2,3 hold 2C,3C,4C + remaining D,S,H.
        // After 2C, 3C, 4C are played on trick 0, seat 0 acts on trick 0 (trick_idx == 0)
        // and any club wins immediately so seat 0 leads trick 1.
        let mut hands = Suit::ALL.map(|s| CardSet(s.mask_bits()));
        for (seat, club, other) in [(1, 0, 13), (2, 1, 26), (3, 2, 39)] {
            hands[0] = hands[0].without(Card(club)).with(Card(other));
            hands[seat] = hands[seat].without(Card(other)).with(Card(club));
        }
        let mut state = HandState::new(Deal { hands }, PassDirection::Hold, [20, 20, 20, 20], 100);
        for c in 0..3 {
            state.play_card(Card(c));
        }
        state
    }

    #[test]
    fn alpha_mu_beats_strategy_fusion_witness_hand() {
        // Classic strategy-fusion trap on trick 1 (trick_idx == 0 <= 5):
        // - `a_fused` (PIMC/DD leader): all 16 worlds share one exact IS bucket with follow-ups
        //   `b0`, `b1`. Half the worlds score (1.0, 0.0) and half score (0.0, 1.0).
        //   Per-world-max (strategy fusion) inflates `a_fused` to 1.00, while any consistent
        //   single policy scores 0.50.
        // - `a_safe` (challenger): scores 0.78 consistently across all 16 worlds.
        // AlphaMu MUST reject `a_fused` and select `a_safe`.
        let state = early_lead_state();
        let root = state.view_for(0);
        assert_eq!(root.trick_idx, 0);
        let a_fused = Card(3); // 5C
        let a_safe = Card(4); // 6C
        let b0 = Card(5); // 7C
        let b1 = Card(6); // 8C

        struct FusionWitness {
            a_fused: Card,
            b0: Card,
            b1: Card,
        }
        impl AlphaMuOracle for FusionWitness {
            fn opponent_play(&self, st: &HandState, _: usize, _: &PlayerView, _: usize) -> Card {
                st.legal_moves_for_current().first().unwrap()
            }
            fn rank_focal_followups(&self, v: &PlayerView, max_k: usize) -> Vec<Card> {
                let legal = v.legal_moves();
                let mut out = Vec::new();
                for c in [self.b0, self.b1] {
                    if legal.contains(c) && out.len() < max_k {
                        out.push(c);
                    }
                }
                if out.is_empty() {
                    out.push(legal.first().unwrap());
                }
                out
            }
            fn evaluate_continuation(
                &self,
                st: &HandState,
                action: Card,
                _: &PlayerView,
                world_idx: usize,
                _: &dyn Fn() -> bool,
            ) -> Option<f64> {
                if st.played.contains(self.a_fused) {
                    let first_half = world_idx < 8;
                    let v = if action == self.b0 {
                        if first_half { 1.0 } else { 0.0 }
                    } else if action == self.b1 {
                        if first_half { 0.0 } else { 1.0 }
                    } else {
                        0.0
                    };
                    Some(v)
                } else {
                    Some(0.78)
                }
            }
        }

        let worlds: Vec<SampledWorld> = (0..16)
            .map(|_| SampledWorld {
                hands: state.hands,
                weight: 1.0,
            })
            .collect();
        let oracle = FusionWitness { a_fused, b0, b1 };
        let cfg = AlphaMuConfig {
            max_ply: 1,
            max_worlds: 16,
            budget_ms: 500,
            max_rollouts: 256,
            ..AlphaMuConfig::production_default()
        };
        let res = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a_fused, a_safe],
            &worlds,
            &cfg,
            || Duration::ZERO,
        );
        assert!(res.stats.triggered && !res.stats.deadline_hit && !res.stats.rollout_cap_hit);
        assert!(res.overrode_leader);
        assert_eq!(res.pimc_leader, a_fused);
        assert_eq!(res.chosen_card, a_safe);
        assert_eq!(res.candidates.len(), 2);
        // Per-world-max (strategy fusion) ranked a_fused (1.00) above a_safe (0.78),
        // while consistent single-policy αμ ranked a_safe (0.78) above a_fused (0.50).
        assert!(res.candidates[0].fused_ev_u01 > res.candidates[1].fused_ev_u01);
        assert!((res.candidates[0].fused_ev_u01 - 1.0).abs() < 1e-9);
        assert!((res.candidates[0].shared_ev_u01 - 0.50).abs() < 1e-9);
        assert!((res.candidates[0].fusion_gap_u01 - 0.50).abs() < 1e-9);
        assert!((res.candidates[1].shared_ev_u01 - 0.78).abs() < 1e-9);
        assert!(res.candidates[1].fusion_gap_u01 < 1e-9);
        assert_eq!(res.candidates[0].exact_supported_buckets, 1);
    }

    #[test]
    fn alpha_mu_discovers_shared_followup_over_greedy_baseline() {
        // Challenger `a_plan` looks weak under greedy follow-up `b0` (0.25 everywhere),
        // but its shared follow-up `b1` scores 0.90 on 12/16 worlds and 0.10 on 4/16 worlds
        // (true consistent IS value = 0.70, beating `a_leader`'s 0.55).
        // LOO cross-fitting must discover `b1`, commit to it even on the 4 minority worlds
        // (no X-ray vision), and flip the root decision to `a_plan`.
        let state = early_lead_state();
        let root = state.view_for(0);
        let a_leader = Card(3);
        let a_plan = Card(4);
        let b0 = Card(5);
        let b1 = Card(6);

        struct PlanWitness {
            a_plan: Card,
            b0: Card,
            b1: Card,
        }
        impl AlphaMuOracle for PlanWitness {
            fn opponent_play(&self, st: &HandState, _: usize, _: &PlayerView, _: usize) -> Card {
                st.legal_moves_for_current().first().unwrap()
            }
            fn rank_focal_followups(&self, v: &PlayerView, max_k: usize) -> Vec<Card> {
                let legal = v.legal_moves();
                let mut out = Vec::new();
                for c in [self.b0, self.b1] {
                    if legal.contains(c) && out.len() < max_k {
                        out.push(c);
                    }
                }
                out
            }
            fn evaluate_continuation(
                &self,
                st: &HandState,
                action: Card,
                _: &PlayerView,
                world_idx: usize,
                _: &dyn Fn() -> bool,
            ) -> Option<f64> {
                if st.played.contains(self.a_plan) {
                    if action == self.b0 {
                        Some(0.25)
                    } else if world_idx < 12 {
                        Some(0.90)
                    } else {
                        Some(0.10)
                    }
                } else {
                    Some(0.55)
                }
            }
        }

        let worlds: Vec<SampledWorld> = (0..16)
            .map(|_| SampledWorld {
                hands: state.hands,
                weight: 1.0,
            })
            .collect();
        let oracle = PlanWitness { a_plan, b0, b1 };
        let cfg = AlphaMuConfig {
            max_ply: 1,
            max_worlds: 16,
            budget_ms: 500,
            max_rollouts: 256,
            ..AlphaMuConfig::production_default()
        };
        let res = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a_leader, a_plan],
            &worlds,
            &cfg,
            || Duration::ZERO,
        );
        assert!(res.overrode_leader);
        assert_eq!(res.chosen_card, a_plan);
        assert_eq!(res.candidates[1].changed_followups, 1);
        // Consistent LOO commits to b1 across all 16 worlds: (12*0.90 + 4*0.10) / 16 = 0.70.
        assert!((res.candidates[1].shared_ev_u01 - 0.70).abs() < 1e-9);
        // Per-world-max cheats on the 4 minority worlds (0.25 instead of 0.10): 0.7375.
        assert!((res.candidates[1].fused_ev_u01 - 0.7375).abs() < 1e-9);
        assert!((res.candidates[1].fusion_gap_u01 - 0.0375).abs() < 1e-9);
    }

    #[test]
    fn alpha_mu_singleton_buckets_never_fuse_and_coarse_fallback_recovers() {
        // Advance trick 0 so seat 0 leads trick 1 (`trick_idx == 1`). Opponent 1 sloughs a
        // different diamond in every world `w in 0..8`, shattering exact BucketKeys into 8
        // singletons while preserving an identical public CoarseIsKey on trick 2.
        let mut state = early_lead_state();
        state.play_card(Card(3)); // seat 0 wins trick 0, leads trick 1
        let root = state.view_for(0);
        assert_eq!(root.trick_idx, 1);
        assert_eq!(root.trick_len, 0);
        let a0 = Card(5); // 7C
        let a1 = Card(6); // 8C
        let b0 = Card(7); // 9C
        let b1 = Card(8); // TC

        struct DistinctOppOracle {
            a1: Card,
            b0: Card,
            b1: Card,
        }
        impl AlphaMuOracle for DistinctOppOracle {
            fn opponent_play(
                &self,
                st: &HandState,
                seat: usize,
                _: &PlayerView,
                world_idx: usize,
            ) -> Card {
                if seat == 1 {
                    Card(14 + (world_idx as u8))
                } else {
                    st.legal_moves_for_current().first().unwrap()
                }
            }
            fn rank_focal_followups(&self, v: &PlayerView, max_k: usize) -> Vec<Card> {
                let legal = v.legal_moves();
                let mut out = Vec::new();
                for c in [self.b0, self.b1] {
                    if legal.contains(c) && out.len() < max_k {
                        out.push(c);
                    }
                }
                out
            }
            fn evaluate_continuation(
                &self,
                st: &HandState,
                action: Card,
                _: &PlayerView,
                _: usize,
                _: &dyn Fn() -> bool,
            ) -> Option<f64> {
                if st.played.contains(self.a1) {
                    Some(if action == self.b1 { 0.85 } else { 0.30 })
                } else {
                    Some(0.50)
                }
            }
        }

        let worlds: Vec<SampledWorld> = (0..8)
            .map(|_| SampledWorld {
                hands: state.hands,
                weight: 1.0,
            })
            .collect();
        let oracle = DistinctOppOracle { a1, b0, b1 };

        // Without coarse fallback: all 8 exact buckets are singletons -> strictly baseline b0,
        // zero fusion, no override.
        let strict_cfg = AlphaMuConfig {
            max_ply: 1,
            max_worlds: 8,
            min_bucket_support: 3,
            allow_coarse_fallback: false,
            budget_ms: 500,
            max_rollouts: 128,
            ..AlphaMuConfig::production_default()
        };
        let strict_res = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a0, a1],
            &worlds,
            &strict_cfg,
            || Duration::ZERO,
        );
        assert_eq!(strict_res.candidates[1].exact_supported_buckets, 0);
        assert_eq!(strict_res.candidates[1].coarse_supported_buckets, 0);
        assert_eq!(strict_res.candidates[1].supported_weight_frac, 0.0);
        assert!((strict_res.candidates[1].shared_ev_u01 - 0.30).abs() < 1e-9);
        assert!((strict_res.candidates[1].fused_ev_u01 - 0.30).abs() < 1e-9);
        assert!(!strict_res.overrode_leader);

        // With coarse fallback: all 8 worlds pool into 1 public-observable CoarseIsKey bucket
        // (same legal_mask, trick 2 lead, hearts broken) and discover shared follow-up b1.
        let coarse_cfg = AlphaMuConfig {
            allow_coarse_fallback: true,
            ..strict_cfg
        };
        let coarse_res = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a0, a1],
            &worlds,
            &coarse_cfg,
            || Duration::ZERO,
        );
        assert_eq!(coarse_res.candidates[1].exact_supported_buckets, 0);
        assert_eq!(coarse_res.candidates[1].coarse_supported_buckets, 1);
        assert!((coarse_res.candidates[1].supported_weight_frac - 1.0).abs() < 1e-9);
        assert!((coarse_res.candidates[1].shared_ev_u01 - 0.85).abs() < 1e-9);
        assert!(coarse_res.overrode_leader);
        assert_eq!(coarse_res.chosen_card, a1);
    }

    #[test]
    fn alpha_mu_two_ply_refinement_and_strict_budgets() {
        let state = early_lead_state();
        let root = state.view_for(0);
        let a0 = Card(3); // 5C
        let a1 = Card(4); // 6C
        let b0 = Card(5); // 7C
        let b1 = Card(6); // 8C
        let c0 = Card(7); // 9C
        let c1 = Card(8); // TC

        struct TwoPlyWitness {
            a1: Card,
            b0: Card,
            b1: Card,
            c0: Card,
            c1: Card,
        }
        impl AlphaMuOracle for TwoPlyWitness {
            fn opponent_play(&self, st: &HandState, _: usize, _: &PlayerView, _: usize) -> Card {
                st.legal_moves_for_current().first().unwrap()
            }
            fn rank_focal_followups(&self, v: &PlayerView, max_k: usize) -> Vec<Card> {
                let legal = v.legal_moves();
                let prefs = if v.trick_idx <= 1 {
                    [self.b0, self.b1]
                } else {
                    [self.c0, self.c1]
                };
                let mut out = Vec::new();
                for c in prefs {
                    if legal.contains(c) && out.len() < max_k {
                        out.push(c);
                    }
                }
                if out.is_empty() {
                    out.push(legal.first().unwrap());
                }
                out
            }
            fn evaluate_continuation(
                &self,
                st: &HandState,
                action: Card,
                _: &PlayerView,
                _: usize,
                _: &dyn Fn() -> bool,
            ) -> Option<f64> {
                if st.trick_idx == 1 {
                    // Ply-1 static rollout looks dead-even (0.50) across both follow-ups.
                    Some(0.50)
                } else if st.played.contains(self.a1)
                    && st.played.contains(self.b1)
                    && action == self.c1
                {
                    // Ply-2 uncovers a winning 2-step consistent plan: a1 -> b1 -> c1.
                    Some(0.90)
                } else {
                    Some(0.50)
                }
            }
        }

        let worlds: Vec<SampledWorld> = (0..8)
            .map(|_| SampledWorld {
                hands: state.hands,
                weight: 1.0,
            })
            .collect();
        let oracle = TwoPlyWitness { a1, b0, b1, c0, c1 };
        let cfg = AlphaMuConfig {
            max_ply: 2,
            max_worlds: 8,
            ply2_min_worlds: 6,
            ply2_max_rollouts: 80,
            max_rollouts: 256,
            budget_ms: 500,
            ..AlphaMuConfig::production_default()
        };
        let res = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a0, a1],
            &worlds,
            &cfg,
            || Duration::ZERO,
        );
        assert!(res.stats.ply2_buckets_refined >= 1);
        assert!(res.stats.ply2_rollouts_used <= cfg.ply2_max_rollouts);
        assert!(res.overrode_leader);
        assert_eq!(res.chosen_card, a1);
        assert!((res.candidates[1].shared_ev_u01 - 0.90).abs() < 1e-9);

        // Strict wall-clock deadline cap: returns pimc_leader without overriding.
        let expired = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a0, a1],
            &worlds,
            &cfg,
            || Duration::from_millis(cfg.budget_ms),
        );
        assert!(expired.stats.deadline_hit);
        assert!(!expired.overrode_leader);
        assert_eq!(expired.chosen_card, a0);

        // Strict rollout cap: never exceeds max_rollouts and falls back to pimc_leader.
        let capped_cfg = AlphaMuConfig {
            max_rollouts: 5,
            ..cfg
        };
        let capped = refine_root_alpha_mu(
            &oracle,
            &root,
            &[a0, a1],
            &worlds,
            &capped_cfg,
            || Duration::ZERO,
        );
        assert!(capped.stats.rollout_cap_hit);
        assert!(capped.stats.rollouts_used <= 5);
        assert!(!capped.overrode_leader);
        assert_eq!(capped.chosen_card, a0);

        // Closeness gate rejects late tricks (> max_trick_idx) and wide-gap roots.
        let w = vec![1.0; 16];
        let close_a = vec![50.0; 16];
        let close_b = vec![49.0; 16];
        let far_b = vec![20.0; 16];
        assert!(should_trigger_alpha_mu(
            2,
            &close_a,
            &close_b,
            &w,
            MatchObjective::WinnerTakeAll,
            &cfg
        ));
        assert!(!should_trigger_alpha_mu(
            6,
            &close_a,
            &close_b,
            &w,
            MatchObjective::WinnerTakeAll,
            &cfg
        ));
        assert!(!should_trigger_alpha_mu(
            2,
            &close_a,
            &far_b,
            &w,
            MatchObjective::WinnerTakeAll,
            &cfg
        ));

        // Smoke test production GrandmasterBot adapter on a real early-trick view.
        let bot = gm();
        let gm_cfg = AlphaMuConfig {
            max_ply: 1,
            max_worlds: 4,
            min_bucket_support: 2,
            max_followups: 2,
            max_rollouts: 32,
            budget_ms: 500,
            ..AlphaMuConfig::production_default()
        };
        let gm_res = refine_root_alpha_mu_gm_with_clock(
            &bot,
            &root,
            &[a0, a1],
            &worlds[..4],
            &gm_cfg,
            || Duration::ZERO,
        );
        assert!(gm_res.stats.triggered);
        assert!(root.legal_moves().contains(gm_res.chosen_card));
    }

    #[test]
    fn belief_mixture_schedule_and_weight_invariances() {
        // 1. Schedule monotonicity and endpoint exactness for all 3 decay curves.
        for schedule in [
            BeliefMixSchedule::Linear,
            BeliefMixSchedule::Quadratic,
            BeliefMixSchedule::Cosine,
        ] {
            let cfg = BeliefMixtureConfig {
                lambda_early: 0.30,
                lambda_late: 0.05,
                decay_start_trick: 0,
                decay_end_trick: 7,
                schedule,
            };
            assert!((cfg.lambda_for_trick(0) - 0.30).abs() < 1e-12);
            assert!((cfg.lambda_for_trick(7) - 0.05).abs() < 1e-12);
            assert!((cfg.lambda_for_trick(12) - 0.05).abs() < 1e-12);
            let mut prev = cfg.lambda_for_trick(0);
            for t in 1..=12 {
                let cur = cfg.lambda_for_trick(t);
                assert!(cur <= prev + 1e-12 && (0.0..=1.0).contains(&cur));
                prev = cur;
            }
        }

        // 2. Weight mixing invariances: mass conservation, zero-lambda identity,
        // full-lambda uniformity, uniform fixed-point, and anti-collapse ESS monotonicity.
        let orig = [100.0, 0.0, 0.0, 0.0];
        let orig_sum: f64 = orig.iter().sum();

        // Zero-lambda identity (trick 7+ under default config).
        let def_cfg = BeliefMixtureConfig::arjonilla_default();
        let mut late_w = orig;
        assert_eq!(mix_belief_weights(&mut late_w, 7, &def_cfg), 0.0);
        assert_eq!(late_w, orig);

        // Full-lambda uniformity.
        let full_cfg = BeliefMixtureConfig::with_early_lambda(1.0);
        let mut unif_w = orig;
        assert!((mix_belief_weights(&mut unif_w, 0, &full_cfg) - 1.0).abs() < 1e-12);
        for &w in &unif_w {
            assert!((w - 25.0).abs() < 1e-12);
        }

        // Uniform input is a fixed point for every lambda.
        let mut already_unif = [3.5; 6];
        mix_belief_weights(&mut already_unif, 0, &def_cfg);
        for &w in &already_unif {
            assert!((w - 3.5).abs() < 1e-12);
        }

        // Mass conservation + strict positivity + monotonically increasing ESS with lambda.
        let ess = |xs: &[f64]| -> f64 {
            let s: f64 = xs.iter().sum();
            let s2: f64 = xs.iter().map(|x| x * x).sum();
            (s * s) / s2
        };
        let mut prev_ess = ess(&orig);
        for lam in [0.10, 0.25, 0.50, 0.80, 1.0] {
            let mut w = orig;
            let cfg = BeliefMixtureConfig::with_early_lambda(lam);
            mix_belief_weights(&mut w, 0, &cfg);
            assert!((w.iter().sum::<f64>() - orig_sum).abs() < 1e-10);
            assert!(w.iter().all(|&x| x > 0.0));
            let e = ess(&w);
            assert!(e > prev_ess);
            prev_ess = e;
        }

        // SampledWorld in-place wrapper preserves total mass.
        let st = early_lead_state();
        let mut worlds = vec![
            SampledWorld {
                hands: st.hands,
                weight: 10.0,
            },
            SampledWorld {
                hands: st.hands,
                weight: 0.0,
            },
            SampledWorld {
                hands: st.hands,
                weight: 2.0,
            },
        ];
        mix_world_weights(&mut worlds, 0, &def_cfg);
        let sum_w: f64 = worlds.iter().map(|w| w.weight).sum();
        assert!((sum_w - 12.0).abs() < 1e-10);
        assert!(worlds.iter().all(|w| w.weight > 0.0));

        // Two-distribution public+private simplex invariance & positive-scale invariance.
        let p1 = [9.0, 1.0, 0.0, 0.0];
        let p1_scaled = [900.0, 100.0, 0.0, 0.0];
        let q1 = [1.0, 1.0, 1.0, 1.0];
        let q1_scaled = [7.0, 7.0, 7.0, 7.0];
        let m1 = mix_private_and_public_weights(&p1, &q1, 0, &def_cfg);
        let m2 = mix_private_and_public_weights(&p1_scaled, &q1_scaled, 0, &def_cfg);
        assert!((m1.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (a, b) in m1.iter().zip(&m2) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!((m1[0] - (0.75 * 0.9 + 0.25 * 0.25)).abs() < 1e-12);
    }

    #[test]
    fn prepared_belief_mixture_preserves_constraints_and_smooths_marginals() {
        // Construct a constrained 6-free-card PreparedBelief where opponent 0 (seat 1) is void
        // in card 3 and private neural logits are overconfident (+8 / -8) on card 2.
        let my_hand = CardSet::from_card(Card(0)).with(Card(1));
        let base_hands = [my_hand, CardSet::EMPTY, CardSet::EMPTY, CardSet::EMPTY];
        let free_cards = vec![2, 3, 4, 5, 6, 7];
        let caps = [2, 2, 2];
        let allowed = vec![
            [true, true, true],  // card 2
            [false, true, true], // card 3: forbidden for seat 1 (hard void constraint)
            [true, true, true],
            [true, true, true],
            [true, true, true],
            [true, true, true],
        ];
        let logits = vec![
            [8.0, -8.0, -8.0], // overconfident private belief assigning card 2 to seat 1
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let private =
            PreparedBelief::from_parts(0, base_hands, free_cards, caps, allowed, logits).unwrap();
        let m_priv = private.owner_marginals();
        assert!(m_priv[0][0] > 0.999);
        assert_eq!(m_priv[1][0], 0.0);

        // 1. Logit-tempered geometric mixture (`build_mixed_prepared_belief`):
        // - trick 7+ (lambda == 0) is identical to private.
        let cfg = BeliefMixtureConfig::with_early_lambda(0.50);
        let late_pb = build_mixed_prepared_belief(&private, 7, &cfg).unwrap();
        assert!((late_pb.owner_marginals()[0][0] - m_priv[0][0]).abs() < 1e-6);

        // - lambda == 1.0 gives exact constrained uniform marginals while keeping hard void!
        let unif_pb =
            build_mixed_prepared_belief(&private, 0, &BeliefMixtureConfig::with_early_lambda(1.0))
                .unwrap();
        let m_unif = unif_pb.owner_marginals();
        assert!(m_unif[0][0] < 0.50 && m_unif[0][0] > 0.25);
        assert_eq!(m_unif[1][0], 0.0);

        // - intermediate lambda strictly smooths extreme marginal toward uniform.
        let mid_pb = build_mixed_prepared_belief(&private, 0, &cfg).unwrap();
        let m_mid = mid_pb.owner_marginals();
        assert!(m_mid[0][0] > m_unif[0][0] && m_mid[0][0] < m_priv[0][0]);
        assert_eq!(m_mid[1][0], 0.0);

        // 2. Exact linear mixture (`PreparedMixedBelief` + `sample_mixed_worlds`):
        let mix_cfg = BeliefMixtureConfig::with_early_lambda(0.30);
        let mixed = PreparedMixedBelief::from_private(private.clone(), 0, &mix_cfg);
        assert!((mixed.lambda() - 0.30).abs() < 1e-12);
        assert!(mixed.uniform().is_some());

        let all_cards = CardSet((1u64 << 8) - 1);
        for stratified in [false, true] {
            let mut rng = SmallRng::seed_from_u64(42 + u64::from(stratified));
            let worlds = mixed.sample_worlds(600, stratified, &mut rng);
            assert_eq!(worlds.len(), 600);
            let mut seat1_has_c2 = 0usize;
            for w in &worlds {
                assert_eq!(w.hands[0], my_hand);
                assert!(!w.hands[1].contains(Card(3))); // hard void preserved in every world!
                assert_eq!(w.hands[1].len(), 2);
                assert_eq!(w.hands[2].len(), 2);
                assert_eq!(w.hands[3].len(), 2);
                let mut seen = 0u64;
                for h in w.hands {
                    assert_eq!(seen & h.bits(), 0);
                    seen |= h.bits();
                }
                assert_eq!(seen, all_cards.bits());
                if w.hands[1].contains(Card(2)) {
                    seat1_has_c2 += 1;
                }
            }
            // Expected rate = 0.70 * ~1.0 + 0.30 * m_unif[0][0] (~0.82), strictly de-collapsed.
            let frac = seat1_has_c2 as f64 / 600.0;
            assert!(frac > 0.65 && frac < 0.95);
        }

        // At trick 7+ (lambda == 0), PreparedMixedBelief does not even build a uniform DP table.
        let late_mixed = PreparedMixedBelief::from_private(private, 7, &mix_cfg);
        assert_eq!(late_mixed.lambda(), 0.0);
        assert!(late_mixed.uniform().is_none());
    }

    #[test]
    fn adaptive_belief_sharpness_and_cosine_lambda() {
        let my_hand = CardSet::from_card(Card(0)).with(Card(1));
        let base_hands = [my_hand, CardSet::EMPTY, CardSet::EMPTY, CardSet::EMPTY];
        let free_cards = vec![2, 3, 4, 5, 6, 7];
        let caps = [2, 2, 2];
        let allowed = vec![[true, true, true]; 6];

        let uniform_pb = PreparedBelief::from_parts(
            0,
            base_hands,
            free_cards.clone(),
            caps,
            allowed.clone(),
            vec![[0.0, 0.0, 0.0]; 6],
        )
        .unwrap();
        let sharp_pb = PreparedBelief::from_parts(
            0,
            base_hands,
            free_cards,
            caps,
            allowed,
            vec![
                [8.0, -8.0, -8.0],
                [8.0, -8.0, -8.0],
                [-8.0, 8.0, -8.0],
                [-8.0, 8.0, -8.0],
                [-8.0, -8.0, 8.0],
                [-8.0, -8.0, 8.0],
            ],
        )
        .unwrap();

        let s_unif = belief_sharpness_u01(&uniform_pb);
        let s_sharp = belief_sharpness_u01(&sharp_pb);
        assert!(s_unif < 1e-6, "uniform sharpness should be ~0, got {s_unif}");
        assert!(s_sharp > 0.85, "sharp belief sharpness should be high, got {s_sharp}");

        let cfg = BeliefMixtureConfig::adaptive_cosine(0.20);
        let lam_unif_t0 = cfg.adaptive_lambda(&uniform_pb, 0);
        let lam_sharp_t0 = cfg.adaptive_lambda(&sharp_pb, 0);
        assert!(
            lam_sharp_t0 > lam_unif_t0 + 0.05,
            "sharp belief should receive stronger early smoothing: sharp={lam_sharp_t0} vs unif={lam_unif_t0}"
        );
        assert!(lam_sharp_t0 <= 0.35 + 1e-9);
        assert_eq!(cfg.adaptive_lambda(&sharp_pb, 7), 0.0);

        let mut prev = lam_sharp_t0;
        for t in 1..=7 {
            let cur = cfg.adaptive_lambda(&sharp_pb, t);
            assert!(cur <= prev + 1e-12);
            prev = cur;
        }
    }

    #[test]
    fn alpha_mu_v2_retains_top2_on_candidate3_rollout_cap() {
        let st = early_lead_state();
        let root = st.view_for(st.current_player());
        let legal: Vec<Card> = root.legal_moves().iter().collect();
        assert!(legal.len() >= 3);
        let cands = [legal[0], legal[1], legal[2]];

        // 4 identical worlds give 1 exact supported bucket per candidate.
        let worlds: Vec<SampledWorld> = (0..4)
            .map(|_| SampledWorld {
                hands: st.hands,
                weight: 1.0,
            })
            .collect();
        let policy = Wave1HeuristicProvider::default();
        let oracle = PolicyValueAlphaMuOracle {
            policy: &policy,
            seed: 0xC0FFEE,
        };

        // Each candidate with 4 worlds and max_followups=2 needs 8 rollouts.
        // Setting max_rollouts=18 allows candidates 0 & 1 (16 rollouts) to complete
        // and forces candidate 2 to hit RolloutCap after 2 rollouts.
        let base_cfg = AlphaMuConfig {
            max_ply: 1,
            max_root_candidates: 3,
            max_worlds: 4,
            max_followups: 2,
            min_bucket_support: 2,
            max_rollouts: 18,
            budget_ms: 500,
            retain_completed_on_cap: false,
            ..AlphaMuConfig::production_default()
        };
        let v1_res = refine_root_alpha_mu(
            &oracle,
            &root,
            &cands,
            &worlds,
            &base_cfg,
            || Duration::ZERO,
        );
        assert!(v1_res.stats.rollout_cap_hit);
        assert!(
            v1_res.candidates.is_empty(),
            "v1 production_default discards all candidates on RolloutCap"
        );
        assert!(!v1_res.overrode_leader);

        let v2_cfg = AlphaMuConfig {
            retain_completed_on_cap: true,
            ..base_cfg
        };
        let v2_res = refine_root_alpha_mu(
            &oracle,
            &root,
            &cands,
            &worlds,
            &v2_cfg,
            || Duration::ZERO,
        );
        assert!(v2_res.stats.rollout_cap_hit);
        assert_eq!(
            v2_res.candidates.len(),
            2,
            "v2 retain_completed_on_cap should keep completed top-2 evaluations"
        );
        assert_eq!(v2_res.candidates[0].card, cands[0]);
        assert_eq!(v2_res.candidates[1].card, cands[1]);
        assert!(root.legal_moves().contains(v2_res.chosen_card));
    }

    #[test]
    fn belief_sharpness_is_column_gauge_invariant() {
        let my_hand = CardSet::from_card(Card(0)).with(Card(1));
        let base_hands = [my_hand, CardSet::EMPTY, CardSet::EMPTY, CardSet::EMPTY];
        let free_cards = vec![2, 3, 4, 5, 6, 7];
        let caps = [2, 2, 2];
        let allowed = vec![
            [true, true, true],
            [false, true, true],
            [true, true, true],
            [true, true, true],
            [true, true, true],
            [true, true, true],
        ];
        // Uniform belief with a large benign column gauge bias [+2.4, -1.1, -1.3]:
        let biased_unif = vec![[2.4, -1.1, -1.3]; 6];
        let pb_unif = PreparedBelief::from_parts(
            0,
            base_hands,
            free_cards.clone(),
            caps,
            allowed.clone(),
            biased_unif,
        )
        .unwrap();
        assert!(
            belief_sharpness_u01(&pb_unif) < 1e-12,
            "uniform belief with column gauge offset must have ~0 sharpness, got {}",
            belief_sharpness_u01(&pb_unif)
        );

        // Non-uniform belief: adding arbitrary column offsets b = [+3.25, -1.75, +0.9] must
        // preserve sharpness identically.
        let base_logits = vec![
            [2.0, -0.5, -1.5],
            [0.0, 0.8, -0.8],
            [-1.0, 1.5, -0.5],
            [0.3, -0.2, -0.1],
            [-0.4, -0.4, 0.8],
            [1.1, -0.9, -0.2],
        ];
        let shift = [3.25f32, -1.75f32, 0.90f32];
        let shifted_logits: Vec<[f32; 3]> = base_logits
            .iter()
            .map(|r| [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]])
            .collect();
        let pb_base = PreparedBelief::from_parts(
            0,
            base_hands,
            free_cards.clone(),
            caps,
            allowed.clone(),
            base_logits,
        )
        .unwrap();
        let pb_shifted =
            PreparedBelief::from_parts(0, base_hands, free_cards, caps, allowed, shifted_logits)
                .unwrap();
        let s_base = belief_sharpness_u01(&pb_base);
        let s_shifted = belief_sharpness_u01(&pb_shifted);
        assert!(s_base > 0.15, "expected non-trivial sharpness, got {s_base}");
        assert!(
            (s_base - s_shifted).abs() < 1e-6,
            "sharpness must be invariant to column gauge shift: base={s_base} vs shifted={s_shifted}"
        );
    }

    #[test]
    fn canonical_top_k_followups_deduplicates_equivalents() {
        // Hand holds 4 contiguous diamonds (5♦, 6♦, 7♦, 8♦) plus 2♣, with all other cards
        // unseen, leading trick 1: 5♦/6♦/7♦/8♦ are a single exact equivalence class!
        let d5 = Card::new(Suit::Diamonds, Rank::Five);
        let d6 = Card::new(Suit::Diamonds, Rank::Six);
        let d7 = Card::new(Suit::Diamonds, Rank::Seven);
        let d8 = Card::new(Suit::Diamonds, Rank::Eight);
        let c2 = Card::new(Suit::Clubs, Rank::Two);
        let hand = CardSet::from_card(d5)
            .with(d6)
            .with(d7)
            .with(d8)
            .with(c2);
        let mut view = PlayerView {
            seat: 0,
            hand,
            initial_hand: hand,
            pass_dir: PassDirection::Hold,
            passed_out: CardSet::EMPTY,
            passed_to: None,
            received: CardSet::EMPTY,
            received_from: None,
            played: CardSet::EMPTY,
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0; 4],
            only_penalty_trick0: [false; 4],
            hand_sizes: [5, 5, 5, 5],
            trick_idx: 8,
            trick_leader: 0,
            trick_cards: [Card::TWO_CLUBS; 4],
            trick_len: 0,
            hearts_broken: true,
            hand_points: [0; 4],
            match_scores: [0; 4],
            target_score: 100,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            history: [crate::core::CompletedTrick::default(); 13],
            history_len: 0,
        };
        let mut scores = [0.0f32; 52];
        scores[d8.index()] = 10.0;
        scores[d7.index()] = 9.9;
        scores[d6.index()] = 9.8;
        scores[d5.index()] = 9.7;
        scores[c2.index()] = 5.0;

        let top2 = canonical_top_k_followups(&view, &scores, 2);
        assert_eq!(
            top2,
            vec![d8, c2],
            "equivalent diamonds should collapse to one class so distinct 2♣ gets slot 2"
        );

        // If 6♦ is NOT in hand (still unseen), then 5♦ and {7♦, 8♦} become two distinct classes.
        view.hand = view.hand.without(d6);
        let top2_split = canonical_top_k_followups(&view, &scores, 2);
        assert_eq!(
            top2_split,
            vec![d8, d5],
            "unseen 6♦ splits {{7♦, 8♦}} from 5♦ into two distinct equivalence classes"
        );
    }
}
