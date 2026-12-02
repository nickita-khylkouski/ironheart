use crate::bots::heuristic::{HeuristicBot, HeuristicWeights};
use crate::core::{
    hand_outcome_utility, Bot, Card, CardSet, Deal, HandState, MoveEval, PassDirection, PassEval,
    PlayerView,
};
use crate::search::endgame::{equivalent_representative, prune_equivalent_moves, EndgameSolver, EndgameState};
use crate::search::sampler::sample_worlds;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicU64, Ordering};

/// Configuration for `GrandmasterBot` (Belief-Weighted PIMC + Exact Double-Dummy Endgame Solver).
#[derive(Clone, Debug)]
pub struct PimcConfig {
    /// Number of belief-weighted worlds sampled during early/midgame play.
    pub play_worlds: usize,
    /// Number of belief-weighted worlds solved exactly in endgame.
    pub endgame_worlds: usize,
    /// Switch to exact Double-Dummy Max^n solver when `trick_idx >= 13 - endgame_exact_tricks`.
    pub endgame_exact_tricks: u8,
    /// Node budget per world for the exact DD solver.
    pub endgame_node_limit: u64,
    /// Top-K heuristic passes to verify via Monte Carlo full-hand rollouts (0 = pure heuristic pass).
    pub pass_top_k: usize,
    /// Rollout worlds per candidate pass in MC-Passer.
    pub pass_worlds: usize,
}

impl PimcConfig {
    /// Ultra-fast PIMC (~1-3ms/move) suitable for large tournament benchmarks.
    pub fn fast() -> Self {
        Self {
            play_worlds: 16,
            endgame_worlds: 16,
            endgame_exact_tricks: 4,
            endgame_node_limit: 80_000,
            pass_top_k: 5,
            pass_worlds: 16,
        }
    }

    /// Standard Grandmaster strength (~5-15ms/move) — crushes human experts.
    pub fn standard() -> Self {
        Self {
            play_worlds: 40,
            endgame_worlds: 32,
            endgame_exact_tricks: 5,
            endgame_node_limit: 200_000,
            pass_top_k: 8,
            pass_worlds: 36,
        }
    }

    /// Deep Advisor / Tournament-Killer mode (~30-80ms/move).
    pub fn deep() -> Self {
        Self {
            play_worlds: 96,
            endgame_worlds: 64,
            endgame_exact_tricks: 5,
            endgame_node_limit: 400_000,
            pass_top_k: 12,
            pass_worlds: 64,
        }
    }
}

/// Non-NN Grandmaster Hearts Engine combining:
/// 1. Self-play-tuned `HeuristicBot` rollout policy & pass filter
/// 2. Constrained Bayesian weighted belief sampling (`sample_worlds`)
/// 3. Monte Carlo PIMC pass optimization (`pass_top_k` x `pass_worlds`)
/// 4. Exact Double-Dummy Max^n Endgame Solver (`EndgameSolver`) for the final 4-5 tricks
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

    /// Evaluate every legal play via either Exact Endgame DD-PIMC or Heuristic-Rollout PIMC.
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
        let tricks_left = 13u8.saturating_sub(view.trick_idx);
        let use_exact = tricks_left <= self.cfg.endgame_exact_tricks;

        // Deduplicate equivalent cards at root!
        let mut all_remaining = view.unseen_cards().union(view.hand);
        for i in 0..(view.trick_len as usize) {
            all_remaining.insert(view.trick_cards[i]);
        }
        let pruned = prune_equivalent_moves(legal, all_remaining);

        // If all legal cards are equivalent (e.g., 7♦, 8♦ with no unseen card between), pick heuristic tie-break!
        if pruned.len() == 1 {
            return self.rollout_bot.explain_play(view);
        }

        let mut rng = self.next_rng(view.hand.bits() ^ view.played.bits() ^ ((view.trick_idx as u64) << 56));
        let num_worlds = if use_exact {
            self.cfg.endgame_worlds
        } else {
            self.cfg.play_worlds
        };
        let worlds = sample_worlds(view, num_worlds, &mut rng);

        let mut rep_sum = [0.0f64; 52];
        let mut total_w = 0.0f64;

        if use_exact {
            let mut solver = EndgameSolver::with_node_limit(self.cfg.endgame_node_limit);
            for w in &worlds {
                solver.clear();
                let eg = EndgameState::from_determinized(view, w.hands);
                let solved = solver.solve_root(&eg);
                for (c, util) in solved {
                    if pruned.contains(c) {
                        rep_sum[c.index()] += (util[my] as f64) * w.weight;
                    }
                }
                total_w += w.weight;
            }
        } else {
            for w in &worlds {
                let base_state = Self::build_determinized_state(view, w.hands);
                for rep in pruned.iter() {
                    let mut st = base_state;
                    st.play_card(rep);
                    // Fast rollout to end of hand using our tuned HeuristicBot!
                    while !st.is_finished() {
                        let p = st.current_player();
                        let pv = st.view_for(p);
                        let mv = self.rollout_bot.choose_play(&pv);
                        st.play_card(mv);
                    }
                    let u = hand_outcome_utility(st.match_scores, st.hand_points, st.target_score);
                    rep_sum[rep.index()] += (u[my] as f64) * w.weight;
                }
                total_w += w.weight;
            }
        }

        let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
        let mode = self.rollout_bot.detect_mode(view);
        let method_tag = if use_exact {
            format!("DD-Exact ({}w)", worlds.len())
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

    /// Evaluate top-K candidate passes via Monte Carlo full-hand rollouts.
    fn evaluate_passes(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        // First score all 286 triples with our tuned heuristic passer to shortlist top-K
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        let mut cands: Vec<([Card; 3], f64)> = Vec::with_capacity(286);
        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (s, _) = self.rollout_bot.evaluate_pass_candidate(
                        seat,
                        kept,
                        pass_mask,
                        pass_dir,
                        match_scores,
                        target_score,
                    );
                    cands.push(([cards[i], cards[j], cards[k]], s));
                }
            }
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        if self.cfg.pass_top_k <= 1 || self.cfg.pass_worlds == 0 || pass_dir == PassDirection::Hold {
            return self
                .rollout_bot
                .explain_pass(seat, hand, pass_dir, match_scores, target_score);
        }

        cands.truncate(self.cfg.pass_top_k);

        // Pre-sample `pass_worlds` random opponent deals (Common Random Numbers across all K candidates!)
        let mut rng = self.next_rng(hand.bits() ^ ((seat as u64) << 60));
        let remaining_deck: Vec<Card> = CardSet::FULL.difference(hand).iter().collect();
        let opps = [(seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3];

        let mut world_deals: Vec<(Deal, [[Card; 3]; 4])> = Vec::with_capacity(self.cfg.pass_worlds);
        let mut deck_buf = remaining_deck;
        for _ in 0..self.cfg.pass_worlds {
            // Shuffle 39 unseen cards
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
            // Precompute opponent passes ONCE per world (huge speedup!)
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

        let mut results = Vec::with_capacity(cands.len());
        for &(triple, h_score) in &cands {
            let mut util_sum = 0.0f64;
            let mut pts_sum = 0.0f64;
            for (deal, opp_passes) in &world_deals {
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
            let avg_u = util_sum / self.cfg.pass_worlds as f64;
            let avg_pts = pts_sum / self.cfg.pass_worlds as f64;
            results.push(PassEval {
                cards: triple,
                score: avg_u + h_score * 1e-4,
                reason: format!(
                    "MC-Pass ({}w): EV={:.2}, avg {:.2} pts/hand",
                    self.cfg.pass_worlds, avg_u, avg_pts
                ),
            });
        }

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results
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
