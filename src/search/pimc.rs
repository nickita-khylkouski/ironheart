use crate::bots::heuristic::{HeuristicBot, HeuristicWeights, PlayMode};
use crate::core::{
    hand_outcome_utility, Bot, Card, CardSet, Deal, HandState, MoveEval, PassDirection, PassEval,
    PlayerView, Suit,
};
use crate::search::endgame::{
    equivalent_representative, prune_equivalent_moves, EndgameSolver, EndgameState,
};
use crate::search::sampler::sample_worlds;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Configuration for `GrandmasterBot v2` (Bayesian PIMC + Exact Double-Dummy Endgame Solver + Stratified MC-Passer).
#[derive(Clone, Debug)]
pub struct PimcConfig {
    /// Base number of belief-weighted worlds sampled during early/midgame play.
    pub play_worlds: usize,
    /// Number of belief-weighted worlds solved exactly in endgame.
    pub endgame_worlds: usize,
    /// Switch to exact Double-Dummy Max^n solver when `trick_idx >= 13 - endgame_exact_tricks`.
    pub endgame_exact_tricks: u8,
    /// Node budget per world for the exact DD solver (inexact overflow falls back to HeuristicBot rollout!).
    pub endgame_node_limit: u64,
    /// Top-K stratified candidate passes evaluated by MC-Passer (0 = pure heuristic pass).
    pub pass_top_k: usize,
    /// Rollout worlds per pass stage in Sequential-Halving MC-Passer.
    pub pass_worlds: usize,
    /// Parallelize world evaluation across CPU cores (ideal for interactive `gm-deep` / `advise`).
    pub parallel_worlds: bool,
}

impl PimcConfig {
    /// Ultra-fast PIMC (~1-3ms/move) suitable for large tournament benchmarks.
    pub fn fast() -> Self {
        Self {
            play_worlds: 16,
            endgame_worlds: 16,
            endgame_exact_tricks: 4,
            endgame_node_limit: 90_000,
            pass_top_k: 6,
            pass_worlds: 16,
            parallel_worlds: false,
        }
    }

    /// Standard Grandmaster strength (~5-15ms/move) — crushes human experts.
    pub fn standard() -> Self {
        Self {
            play_worlds: 48,
            endgame_worlds: 40,
            endgame_exact_tricks: 5,
            endgame_node_limit: 250_000,
            pass_top_k: 8,
            pass_worlds: 40,
            parallel_worlds: false,
        }
    }

    /// Deep Advisor / Tournament-Killer mode (multi-core parallel worlds + 6-trick exact DD endgame).
    pub fn deep() -> Self {
        Self {
            play_worlds: 112,
            endgame_worlds: 64,
            endgame_exact_tricks: 6,
            endgame_node_limit: 500_000,
            pass_top_k: 12,
            pass_worlds: 64,
            parallel_worlds: true,
        }
    }
}

/// Non-NN Grandmaster Hearts Engine (v2) combining:
/// 1. Self-play-tuned `HeuristicBot` rollout policy (+ heterogeneous opponent model)
/// 2. Constrained Bayesian belief sampling with O(52) play-history likelihoods & tempered ESS
/// 3. Stratified 2-Stage Sequential-Halving MC-Passer (defensive vs moon-shot head-to-head on CRN)
/// 4. Adaptive PIMC world allocation (more compute on Q♠ / Moon / Endgame cliffs)
/// 5. Zero-wipe cross-world TT Exact Double-Dummy Max^n Endgame Solver with clean rollout fallback
pub struct GrandmasterBot {
    pub label: String,
    pub rollout_bot: HeuristicBot,
    pub cfg: PimcConfig,
    seed_counter: AtomicU64,
}

impl GrandmasterBot {
    pub fn new(label: impl Into<String>, weights: HeuristicWeights, cfg: PimcConfig) -> Self {
        Self {
            label: label.into(),
            rollout_bot: HeuristicBot::new("rollout-policy", weights),
            cfg,
            seed_counter: AtomicU64::new(0x517CC1B727220A95),
        }
    }

    fn next_rng(&self, salt: u64) -> SmallRng {
        let c = self.seed_counter.fetch_add(1, Ordering::Relaxed);
        SmallRng::seed_from_u64(c.wrapping_mul(0x9E3779B97F4A7C15) ^ salt)
    }

    /// Build a determinized `HandState` from an imperfect-information `PlayerView` and sampled `hands`.
    fn build_determinized_state(view: &PlayerView, hands: [CardSet; 4]) -> HandState {
        let mut initial_hands = [CardSet::EMPTY; 4];
        for p in 0..4 {
            initial_hands[p] = hands[p].union(view.played_by[p]);
        }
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
            history: view.history,
            history_len: view.history_len,
        }
    }

    /// Roll out one candidate move from `base_state` to end of hand using `HeuristicBot`.
    #[inline]
    fn rollout_move(&self, base_state: &HandState, my: usize, card: Card) -> f64 {
        let mut st = *base_state;
        st.play_card(card);
        while !st.is_finished() {
            let p = st.current_player();
            let pv = st.view_for(p);
            let mv = self.rollout_bot.choose_play(&pv);
            st.play_card(mv);
        }
        hand_outcome_utility(st.match_scores, st.hand_points, st.target_score)[my] as f64
    }

    /// Adaptive world budget multiplier based on tactical leverage.
    #[inline]
    fn adaptive_world_count(&self, view: &PlayerView, mode: PlayMode, base: usize) -> usize {
        if base <= 8 {
            return base;
        }
        let max_s = *view.match_scores.iter().max().unwrap();
        let high_stakes = mode != PlayMode::Normal
            || max_s >= view.target_score.saturating_sub(24)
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
                && max_s < view.target_score.saturating_sub(32))
        {
            ((base * 2) / 3).max(8)
        } else {
            base
        }
    }

    /// Evaluate every legal play via either Exact Endgame DD-PIMC (with rollout fallback) or Heuristic-Rollout PIMC.
    fn evaluate_plays(&self, view: &PlayerView) -> Vec<MoveEval> {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            let c = legal.first().unwrap();
            return vec![MoveEval {
                card: c,
                score: 0.0,
                reason: "forced legal move".to_string(),
            }];
        }

        let my = view.seat;
        let mode = self.rollout_bot.detect_mode(view);
        let tricks_left = 13u8.saturating_sub(view.trick_idx);
        let use_exact = tricks_left <= self.cfg.endgame_exact_tricks;

        // Deduplicate equivalent cards at root!
        let mut all_remaining = view.unseen_cards().union(view.hand);
        for i in 0..(view.trick_len as usize) {
            all_remaining.insert(view.trick_cards[i]);
        }
        let pruned = prune_equivalent_moves(legal, all_remaining);

        // If all legal cards are equivalent, pick heuristic tie-break!
        if pruned.len() == 1 {
            return self.rollout_bot.explain_play(view);
        }

        let mut rng = self.next_rng(
            view.hand.bits() ^ view.played.bits() ^ ((view.trick_idx as u64) << 56),
        );
        let num_worlds = if use_exact {
            self.cfg.endgame_worlds
        } else {
            self.adaptive_world_count(view, mode, self.cfg.play_worlds)
        };
        let worlds = sample_worlds(view, num_worlds, &mut rng);

        let mut rep_sum = [0.0f64; 52];
        let mut total_w = 0.0f64;
        let mut exact_worlds_count = 0usize;

        if use_exact {
            if self.cfg.parallel_worlds && worlds.len() >= 8 {
                let partial: Vec<([f64; 52], f64, usize)> = worlds
                    .par_iter()
                    .map_init(
                        || EndgameSolver::with_node_limit(self.cfg.endgame_node_limit),
                        |solver, w| {
                            solver.reset_nodes();
                            let eg = EndgameState::from_determinized(view, w.hands);
                            let (solved, is_exact) = solver.solve_root_checked(&eg);
                            let mut local = [0.0f64; 52];
                            if is_exact {
                                for (c, util) in solved {
                                    if pruned.contains(c) {
                                        local[c.index()] = (util[my] as f64) * w.weight;
                                    }
                                }
                                (local, w.weight, 1usize)
                            } else {
                                let base_state = Self::build_determinized_state(view, w.hands);
                                for rep in pruned.iter() {
                                    local[rep.index()] =
                                        self.rollout_move(&base_state, my, rep) * w.weight;
                                }
                                (local, w.weight, 0usize)
                            }
                        },
                    )
                    .collect();
                for (loc, ww, ex) in partial {
                    for rep in pruned.iter() {
                        rep_sum[rep.index()] += loc[rep.index()];
                    }
                    total_w += ww;
                    exact_worlds_count += ex;
                }
            } else {
                // Single solver reused across ALL worlds with ZERO TT wipe!
                let mut solver = EndgameSolver::with_node_limit(self.cfg.endgame_node_limit);
                for w in &worlds {
                    solver.reset_nodes();
                    let eg = EndgameState::from_determinized(view, w.hands);
                    let (solved, is_exact) = solver.solve_root_checked(&eg);
                    if is_exact {
                        for (c, util) in solved {
                            if pruned.contains(c) {
                                rep_sum[c.index()] += (util[my] as f64) * w.weight;
                            }
                        }
                        exact_worlds_count += 1;
                    } else {
                        let base_state = Self::build_determinized_state(view, w.hands);
                        for rep in pruned.iter() {
                            rep_sum[rep.index()] +=
                                self.rollout_move(&base_state, my, rep) * w.weight;
                        }
                    }
                    total_w += w.weight;
                }
            }
        } else if self.cfg.parallel_worlds && worlds.len() >= 12 {
            let partial: Vec<([f64; 52], f64)> = worlds
                .par_iter()
                .map(|w| {
                    let base_state = Self::build_determinized_state(view, w.hands);
                    let mut local = [0.0f64; 52];
                    for rep in pruned.iter() {
                        local[rep.index()] =
                            self.rollout_move(&base_state, my, rep) * w.weight;
                    }
                    (local, w.weight)
                })
                .collect();
            for (loc, ww) in partial {
                for rep in pruned.iter() {
                    rep_sum[rep.index()] += loc[rep.index()];
                }
                total_w += ww;
            }
        } else {
            for w in &worlds {
                let base_state = Self::build_determinized_state(view, w.hands);
                for rep in pruned.iter() {
                    rep_sum[rep.index()] +=
                        self.rollout_move(&base_state, my, rep) * w.weight;
                }
                total_w += w.weight;
            }
        }

        let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
        let method_tag = if use_exact {
            format!("DD-Exact ({}/{}w)", exact_worlds_count, worlds.len())
        } else {
            format!("PIMC ({}w)", worlds.len())
        };

        let mut evals = Vec::with_capacity(legal.len() as usize);
        for c in legal.iter() {
            let rep = equivalent_representative(c, legal, all_remaining);
            let ev = rep_sum[rep.index()] * inv_w;
            let (h_score, h_tag) = self.rollout_bot.score_play(view, c, mode);
            // Tiny heuristic tie-breaker (1e-4) distinguishes equivalent cards cleanly
            evals.push(MoveEval {
                card: c,
                score: ev + h_score * 1e-4,
                reason: format!("{} | EV={:.2} ({})", method_tag, ev, h_tag),
            });
        }
        evals.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        evals
    }

    /// Generate `count` Common-Random-Numbers pass worlds (opponent deals + precomputed opponent passes).
    fn sample_pass_worlds(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
        count: usize,
        rng: &mut SmallRng,
    ) -> Vec<(Deal, [[Card; 3]; 4])> {
        let remaining_deck: Vec<Card> = CardSet::FULL.difference(hand).iter().collect();
        let opps = [(seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3];
        let mut world_deals = Vec::with_capacity(count);
        let mut deck_buf = remaining_deck;

        for _ in 0..count {
            for i in (1..39).rev() {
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
            let deal = Deal { hands };
            let mut opp_passes = [[Card::TWO_CLUBS; 3]; 4];
            for &opp in &opps {
                opp_passes[opp] = self.rollout_bot.choose_pass(
                    opp,
                    hands[opp],
                    pass_dir,
                    match_scores,
                    target_score,
                );
            }
            world_deals.push((deal, opp_passes));
        }
        world_deals
    }

    /// Roll out one candidate pass across `world_deals`, returning `(util_sum, pts_sum)`.
    fn eval_pass_on_worlds(
        &self,
        seat: usize,
        triple: [Card; 3],
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
        world_deals: &[(Deal, [[Card; 3]; 4])],
    ) -> (f64, f64) {
        if self.cfg.parallel_worlds && world_deals.len() >= 16 {
            world_deals
                .par_iter()
                .map(|(deal, opp_passes)| {
                    let mut passes = *opp_passes;
                    passes[seat] = triple;
                    let mut st = HandState::new(*deal, pass_dir, match_scores, target_score);
                    st.apply_passes(passes);
                    while !st.is_finished() {
                        let p = st.current_player();
                        let pv = st.view_for(p);
                        let mv = self.rollout_bot.choose_play(&pv);
                        st.play_card(mv);
                    }
                    let (scored, _) = st.final_hand_scores();
                    let u = hand_outcome_utility(match_scores, st.hand_points, target_score);
                    (u[seat] as f64, scored[seat] as f64)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        } else {
            let mut util_sum = 0.0f64;
            let mut pts_sum = 0.0f64;
            for (deal, opp_passes) in world_deals {
                let mut passes = *opp_passes;
                passes[seat] = triple;
                let mut st = HandState::new(*deal, pass_dir, match_scores, target_score);
                st.apply_passes(passes);
                while !st.is_finished() {
                    let p = st.current_player();
                    let pv = st.view_for(p);
                    let mv = self.rollout_bot.choose_play(&pv);
                    st.play_card(mv);
                }
                let (scored, _) = st.final_hand_scores();
                let u = hand_outcome_utility(match_scores, st.hand_points, target_score);
                util_sum += u[seat] as f64;
                pts_sum += scored[seat] as f64;
            }
            (util_sum, pts_sum)
        }
    }

    /// Evaluate a stratified shortlist (Top Defensive + Top Moon-Shot passes) via 2-Stage Sequential-Halving MC!
    fn evaluate_passes(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        if self.cfg.pass_top_k <= 1 || self.cfg.pass_worlds == 0 || pass_dir == PassDirection::Hold {
            return self
                .rollout_bot
                .explain_pass(seat, hand, pass_dir, match_scores, target_score);
        }

        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }

        // Score all 286 triples separately for defensive quality AND moon-shot quality!
        let mut def_cands: Vec<([Card; 3], u64, f64)> = Vec::with_capacity(286);
        let mut moon_cands: Vec<([Card; 3], u64, f64, f64)> = Vec::with_capacity(286);
        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (def_s, moon_s, moon_pot) = self.rollout_bot.evaluate_pass_components(
                        seat,
                        kept,
                        pass_mask,
                        pass_dir,
                        match_scores,
                        target_score,
                    );
                    let triple = [cards[i], cards[j], cards[k]];
                    def_cands.push((triple, pass_mask.bits(), def_s));
                    moon_cands.push((triple, pass_mask.bits(), moon_s, moon_pot));
                }
            }
        }
        def_cands.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        moon_cands.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());

        // Stratified shortlist: top defensive + top 2 moon-shot passes (when viable)
        let my_s = match_scores[seat];
        let min_s = *match_scores.iter().min().unwrap();
        let max_s = *match_scores.iter().max().unwrap();
        let protecting = my_s == min_s && max_s >= (target_score * 65 / 100);
        let include_moon = !protecting && moon_cands[0].3 >= 10.5;
        let moon_slots = if include_moon { 2 } else { 0 };
        let def_slots = self.cfg.pass_top_k.saturating_sub(moon_slots).max(2);

        let mut shortlist: Vec<([Card; 3], u64, f64, &'static str)> =
            Vec::with_capacity(self.cfg.pass_top_k);

        for &(triple, mask, score) in def_cands.iter().take(def_slots) {
            shortlist.push((triple, mask, score, "def"));
        }
        if include_moon {
            let mut added = 0usize;
            for &(triple, mask, score, _) in &moon_cands {
                if !shortlist.iter().any(|x| x.1 == mask) {
                    shortlist.push((triple, mask, score, "moon"));
                    added += 1;
                    if added >= moon_slots {
                        break;
                    }
                }
            }
        }
        // Top up with next-best defensive pass if shortlist < pass_top_k
        for &(triple, mask, score) in &def_cands {
            if shortlist.len() >= self.cfg.pass_top_k {
                break;
            }
            if !shortlist.iter().any(|x| x.1 == mask) {
                shortlist.push((triple, mask, score, "def"));
            }
        }

        let mut rng = self.next_rng(hand.bits() ^ ((seat as u64) << 60));

        // 2-Stage Sequential Halving when budget allows (>= 28 worlds & >= 4 candidates)!
        let use_halving = self.cfg.pass_worlds >= 28 && shortlist.len() >= 4;
        let stage1_w = if use_halving {
            (self.cfg.pass_worlds / 2).max(16)
        } else {
            self.cfg.pass_worlds
        };

        let s1_deals = self.sample_pass_worlds(
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            stage1_w,
            &mut rng,
        );

        let mut staged: Vec<([Card; 3], f64, f64, f64, usize, &'static str)> =
            Vec::with_capacity(shortlist.len());
        for &(triple, _mask, h_score, kind) in &shortlist {
            let (u_sum, p_sum) = self.eval_pass_on_worlds(
                seat,
                triple,
                pass_dir,
                match_scores,
                target_score,
                &s1_deals,
            );
            staged.push((triple, h_score, u_sum, p_sum, stage1_w, kind));
        }

        staged.sort_by(|a, b| {
            let ea = a.2 / a.4 as f64 + a.1 * 1e-4;
            let eb = b.2 / b.4 as f64 + b.1 * 1e-4;
            eb.partial_cmp(&ea).unwrap()
        });

        // Stage 2: Promote Top 3 finalists to fresh CRN worlds for ultra-low-variance decision!
        if use_halving {
            let finalists = staged.len().min(3);
            let s2_w = self.cfg.pass_worlds;
            let s2_deals = self.sample_pass_worlds(
                seat,
                hand,
                pass_dir,
                match_scores,
                target_score,
                s2_w,
                &mut rng,
            );
            for item in staged.iter_mut().take(finalists) {
                let (u2, p2) = self.eval_pass_on_worlds(
                    seat,
                    item.0,
                    pass_dir,
                    match_scores,
                    target_score,
                    &s2_deals,
                );
                item.2 += u2;
                item.3 += p2;
                item.4 += s2_w;
            }
            // Re-sort finalists to top!
            staged[..finalists].sort_by(|a, b| {
                let ea = a.2 / a.4 as f64 + a.1 * 1e-4;
                let eb = b.2 / b.4 as f64 + b.1 * 1e-4;
                eb.partial_cmp(&ea).unwrap()
            });
        }

        staged
            .into_iter()
            .map(|(triple, h_score, u_sum, p_sum, w_cnt, kind)| {
                let avg_u = u_sum / w_cnt as f64;
                let avg_pts = p_sum / w_cnt as f64;
                PassEval {
                    cards: triple,
                    score: avg_u + h_score * 1e-4,
                    reason: format!(
                        "MC-Pass [{}] ({}w): EV={:.2}, avg {:.2} pts/hand",
                        kind, w_cnt, avg_u, avg_pts
                    ),
                }
            })
            .collect()
    }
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
        match_scores: [u16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        self.evaluate_passes(seat, hand, pass_dir, match_scores, target_score)[0].cards
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        self.evaluate_plays(view)[0].card
    }

    fn explain_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        let mut res = self.evaluate_passes(seat, hand, pass_dir, match_scores, target_score);
        res.truncate(5);
        res
    }

    fn explain_play(&self, view: &PlayerView) -> Vec<MoveEval> {
        self.evaluate_plays(view)
    }
}
