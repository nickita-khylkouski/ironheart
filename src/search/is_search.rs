//! Anytime root PIMC with a separately fitted, frozen next-decision policy.
//! All maps, streams and caches are local to a single root.
use super::endgame::{EndgameState, with_thread_local_solver};
use super::sampler::{SearchWeights, prepare_sampler};
use super::{GrandmasterBot, PimcConfig};
use crate::bots::HeuristicBot;
use crate::core::*;
use rand::{SeedableRng, rngs::SmallRng};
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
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
}
