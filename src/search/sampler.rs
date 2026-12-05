use crate::core::{Card, CardSet, PlayerView, Suit, POINTS_BITS};
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Number of tunable parameters in [`SearchWeights`].
pub const NUM_SEARCH_PARAMS: usize = 21;

/// Tunable Bayesian belief likelihoods and PIMC / MH-sampler hyperparameters.
/// Every parameter is positive-magnitude (penalties are subtracted in log-likelihood space)
/// and directly optimizable via CMA-ES / self-play co-evolution.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchWeights {
    // --- Pass-received Bayesian clues (0..7) ---
    pub pass_void_bonus: f64,             // 0: Bonus if sender is void in suit of 2+ passed cards
    pub pass_short_bonus: f64,            // 1: Bonus if sender has singleton in suit of 2+ passed cards
    pub pass_long_pen: f64,               // 2: Penalty if sender still holds 4+ cards in suit of 2+ passed cards
    pub pass_qs_low_spades: f64,          // 3: Bonus/pen scale for low spades when sender passed Q♠ / A♠ / K♠
    pub pass_ak_spade_no_qs_pen: f64,     // 4: Penalty if sender passed A♠/K♠ without Q♠ yet still holds Q♠
    pub pass_high_offsuit_above_pen: f64, // 5: Penalty per strictly higher card in ♣/♦ when sender passed J/Q/K
    pub pass_low_moon_hearts_bonus: f64,  // 6: Bonus per high heart when sender sent a smooth low moon pass

    // --- Play-history Bayesian clues (7..18) ---
    pub duck_under_ak_pen: f64,           // 7: Penalty for holding Q♠ after ducking < Q♠ under A♠/K♠
    pub led_low_spade_pen: f64,           // 8: Penalty for holding Q♠ after leading a low spade while Q♠ out
    pub played_ak_early_bonus: f64,       // 9: Bonus for holding Q♠ after leading or playing A♠/K♠ early
    pub slough_no_qs_pen: f64,            // 10: Penalty for holding Q♠ after sloughing non-penalty on trick >= 1
    pub slough_no_ak_pen: f64,            // 11: Penalty for holding A♠/K♠ after sloughing non-penalty while Q♠ out
    pub slough_higher_pen: f64,           // 12: Penalty per card strictly above a sloughed card in the same suit
    pub duck_gap_pen: f64,                // 13: Penalty per card strictly between ducked rank and winning rank
    pub overtake_below_pen: f64,          // 14: Penalty per card below winning rank after overtaking a point trick
    pub free_shed_4th_ak_pen: f64,        // 15: Penalty for holding A♠/K♠ after ducking 4th-seat 0-pt spade trick
    pub moon_top_h_bonus: f64,            // 16: Bonus per top heart (Q♥/K♥/A♥) held by live moon candidate
    pub moon_qs_bonus: f64,               // 17: Bonus for Q♠ held by live moon candidate

    // --- Sampler & PIMC hyperparameters (18..21) ---
    pub mh_steps: f64,                    // 18: Metropolis-Hastings 2-card swap rejuvenation steps per world
    pub prior_blend: f64,                 // 19: Calibrated heuristic prior shrinkage scale (divided by sqrt(N))
    pub dd_uncertain_blend: f64,          // 20: Weight of DD vs rollout on uncertain 6+ trick Q♠/moon states
}

impl Default for SearchWeights {
    fn default() -> Self {
        Self::v4_champion()
    }
}

impl SearchWeights {
    /// Track-2 SearchWeights v4 Champion tuned across 48,000 duplicate `gm-fast` matches vs `Gen 7 Champion`
    /// (47.30% / +172.1 Elo over Gen 7 Champion, -12.90 pts/match, Q♠ 0.243 vs 0.252).
    pub fn v4_champion() -> Self {
        Self {
            pass_void_bonus: 0.60,
            pass_short_bonus: 0.24,
            pass_long_pen: 0.52,
            pass_qs_low_spades: 0.44,
            pass_ak_spade_no_qs_pen: 0.72,
            pass_high_offsuit_above_pen: 0.36,
            pass_low_moon_hearts_bonus: 0.304,

            duck_under_ak_pen: 3.77,
            led_low_spade_pen: 1.5225,
            played_ak_early_bonus: 1.0875,
            slough_no_qs_pen: 3.19,
            slough_no_ak_pen: 1.16,
            slough_higher_pen: 0.58,
            duck_gap_pen: 0.7975,
            overtake_below_pen: 1.595,
            free_shed_4th_ak_pen: 2.32,
            moon_top_h_bonus: 0.609,
            moon_qs_bonus: 0.7975,

            mh_steps: 32.0,
            prior_blend: 0.20,
            dd_uncertain_blend: 0.72,
        }
    }
}

impl SearchWeights {
    pub const NUM_SEARCH_PARAMS: usize = NUM_SEARCH_PARAMS;

    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.pass_void_bonus,
            self.pass_short_bonus,
            self.pass_long_pen,
            self.pass_qs_low_spades,
            self.pass_ak_spade_no_qs_pen,
            self.pass_high_offsuit_above_pen,
            self.pass_low_moon_hearts_bonus,
            self.duck_under_ak_pen,
            self.led_low_spade_pen,
            self.played_ak_early_bonus,
            self.slough_no_qs_pen,
            self.slough_no_ak_pen,
            self.slough_higher_pen,
            self.duck_gap_pen,
            self.overtake_below_pen,
            self.free_shed_4th_ak_pen,
            self.moon_top_h_bonus,
            self.moon_qs_bonus,
            self.mh_steps,
            self.prior_blend,
            self.dd_uncertain_blend,
        ]
    }

    pub fn from_vec(v: &[f64]) -> Self {
        let d = Self::default();
        let g = |i: usize, fallback: f64| v.get(i).copied().unwrap_or(fallback);
        let mut s = Self {
            pass_void_bonus: g(0, d.pass_void_bonus),
            pass_short_bonus: g(1, d.pass_short_bonus),
            pass_long_pen: g(2, d.pass_long_pen),
            pass_qs_low_spades: g(3, d.pass_qs_low_spades),
            pass_ak_spade_no_qs_pen: g(4, d.pass_ak_spade_no_qs_pen),
            pass_high_offsuit_above_pen: g(5, d.pass_high_offsuit_above_pen),
            pass_low_moon_hearts_bonus: g(6, d.pass_low_moon_hearts_bonus),
            duck_under_ak_pen: g(7, d.duck_under_ak_pen),
            led_low_spade_pen: g(8, d.led_low_spade_pen),
            played_ak_early_bonus: g(9, d.played_ak_early_bonus),
            slough_no_qs_pen: g(10, d.slough_no_qs_pen),
            slough_no_ak_pen: g(11, d.slough_no_ak_pen),
            slough_higher_pen: g(12, d.slough_higher_pen),
            duck_gap_pen: g(13, d.duck_gap_pen),
            overtake_below_pen: g(14, d.overtake_below_pen),
            free_shed_4th_ak_pen: g(15, d.free_shed_4th_ak_pen),
            moon_top_h_bonus: g(16, d.moon_top_h_bonus),
            moon_qs_bonus: g(17, d.moon_qs_bonus),
            mh_steps: g(18, d.mh_steps),
            prior_blend: g(19, d.prior_blend),
            dd_uncertain_blend: g(20, d.dd_uncertain_blend),
        };
        s.clamp_in_place();
        s
    }

    pub fn clamp_in_place(&mut self) {
        self.pass_void_bonus = self.pass_void_bonus.clamp(0.0, 3.0);
        self.pass_short_bonus = self.pass_short_bonus.clamp(0.0, 2.0);
        self.pass_long_pen = self.pass_long_pen.clamp(0.0, 3.0);
        self.pass_qs_low_spades = self.pass_qs_low_spades.clamp(0.0, 2.5);
        self.pass_ak_spade_no_qs_pen = self.pass_ak_spade_no_qs_pen.clamp(0.0, 3.5);
        self.pass_high_offsuit_above_pen = self.pass_high_offsuit_above_pen.clamp(0.0, 2.5);
        self.pass_low_moon_hearts_bonus = self.pass_low_moon_hearts_bonus.clamp(0.0, 2.0);

        self.duck_under_ak_pen = self.duck_under_ak_pen.clamp(0.0, 5.0);
        self.led_low_spade_pen = self.led_low_spade_pen.clamp(0.0, 3.5);
        self.played_ak_early_bonus = self.played_ak_early_bonus.clamp(0.0, 3.0);
        self.slough_no_qs_pen = self.slough_no_qs_pen.clamp(0.0, 5.0);
        self.slough_no_ak_pen = self.slough_no_ak_pen.clamp(0.0, 3.5);
        self.slough_higher_pen = self.slough_higher_pen.clamp(0.0, 2.5);
        self.duck_gap_pen = self.duck_gap_pen.clamp(0.0, 2.5);
        self.overtake_below_pen = self.overtake_below_pen.clamp(0.0, 3.5);
        self.free_shed_4th_ak_pen = self.free_shed_4th_ak_pen.clamp(0.0, 4.0);
        self.moon_top_h_bonus = self.moon_top_h_bonus.clamp(0.0, 2.0);
        self.moon_qs_bonus = self.moon_qs_bonus.clamp(0.0, 2.5);

        self.mh_steps = self.mh_steps.clamp(0.0, 48.0);
        self.prior_blend = self.prior_blend.clamp(0.0, 0.25);
        self.dd_uncertain_blend = self.dd_uncertain_blend.clamp(0.25, 1.0);
    }

    pub fn param_scales() -> Vec<f64> {
        vec![
            0.30, // 0: pass_void_bonus
            0.15, // 1: pass_short_bonus
            0.30, // 2: pass_long_pen
            0.25, // 3: pass_qs_low_spades
            0.35, // 4: pass_ak_spade_no_qs_pen
            0.20, // 5: pass_high_offsuit_above_pen
            0.18, // 6: pass_low_moon_hearts_bonus
            0.60, // 7: duck_under_ak_pen
            0.35, // 8: led_low_spade_pen
            0.30, // 9: played_ak_early_bonus
            0.55, // 10: slough_no_qs_pen
            0.35, // 11: slough_no_ak_pen
            0.20, // 12: slough_higher_pen
            0.25, // 13: duck_gap_pen
            0.35, // 14: overtake_below_pen
            0.45, // 15: free_shed_4th_ak_pen
            0.20, // 16: moon_top_h_bonus
            0.25, // 17: moon_qs_bonus
            6.0,  // 18: mh_steps
            0.02, // 19: prior_blend
            0.10, // 20: dd_uncertain_blend
        ]
    }
}

/// A single belief-consistent determinization of all 4 hands with its posterior weight.
#[derive(Copy, Clone, Debug)]
pub struct SampledWorld {
    pub hands: [CardSet; 4],
    pub weight: f64,
}

/// Type alias for callers referring to weighted determinized worlds.
pub type WeightedWorld = SampledWorld;

/// Exact posterior bitboard sampler using default [`SearchWeights`].
pub fn sample_worlds<R: Rng + ?Sized>(
    view: &PlayerView,
    num_worlds: usize,
    rng: &mut R,
) -> Vec<SampledWorld> {
    sample_worlds_with_weights(view, num_worlds, &SearchWeights::default(), rng)
}

/// Exact posterior bitboard belief sampler for imperfect-information Hearts.
///
/// Enforces 100% of HARD constraints:
/// 1. Exact hand for `view.seat`
/// 2. Exact remaining hand sizes for all 3 opponents
/// 3. Exact remaining passed cards locked into `view.passed_to`
/// 4. Observed suit voids (`view.void_mask`, including leading Hearts before broken)
/// 5. Trick-0 only-penalty-card constraint (`view.only_penalty_trick0`)
///
/// Uses fixed-point constraint propagation + randomized backtracking fallback to eliminate
/// dead ends in tight endgames, followed by ergodic multi-chain Metropolis-Hastings
/// (4 chains, burn-in `max(64, 2 * mh_steps)`, thinning `max(12, mh_steps / 2)`,
/// 82% 2-card swaps + 18% 3-cycle rotations, exact unclamped delta-LL) toward the
/// exact Bayesian posterior (`weight = 1.0` for MH worlds).
pub fn sample_worlds_with_weights<R: Rng + ?Sized>(
    view: &PlayerView,
    num_worlds: usize,
    sw: &SearchWeights,
    rng: &mut R,
) -> Vec<SampledWorld> {
    sample_prepared(&prepare_sampler(view, sw), num_worlds, 4, rng)
}

pub(crate) struct PreparedSampler<'a> {
    view: &'a PlayerView,
    sw: &'a SearchWeights,
    base_hands: [CardSet; 4],
    need: [u8; 3],
    opps: [usize; 3],
    locked_by_opp: [u64; 3],
    free_allowed: [u64; 3],
    clues: PlayClues,
    effective_mh: usize,
    free_cards: [(Card, u8); 52],
    n_free: usize,
    c1_end: usize,
    c2_end: usize,
    inconsistent: bool,
}

pub(crate) fn prepare_sampler<'a>(
    view: &'a PlayerView,
    sw: &'a SearchWeights,
) -> PreparedSampler<'a> {
    let my = view.seat;
    let opps: [usize; 3] = [(my + 1) & 3, (my + 2) & 3, (my + 3) & 3];

    // Base hands: own hand + locked remaining passed cards
    let mut base_hands = [CardSet::EMPTY; 4];
    base_hands[my] = view.hand;

    let missing_history = view.history_len < view.trick_idx
        && view.played.len() < (u32::from(view.trick_idx) * 4 + u32::from(view.trick_len));
    let mut inconsistent = false;
    let mut locked_mask = view.hand.union(view.played);
    let remaining_pass = view.known_passed_remaining();
    if let Some(to) = view.passed_to {
        if to >= 4 || to == my || !(remaining_pass.intersection(view.hand)).is_empty() {
            inconsistent = true;
        } else if view
            .played_by
            .iter()
            .enumerate()
            .any(|(s, cards)| s != to && !cards.intersection(view.passed_out).is_empty())
        {
            inconsistent = true;
        } else if !missing_history {
            inconsistent |= remaining_pass.len() > u32::from(view.hand_sizes[to])
                || remaining_pass.iter().any(|c| {
                    view.is_void(to, c.suit()) || (view.only_penalty_trick0[to] && !c.is_penalty())
                });
            base_hands[to] = remaining_pass;
            locked_mask = locked_mask.union(remaining_pass);
        }
    }

    // Once the opening trick has been missed, its compulsory lead is dead.
    if missing_history {
        locked_mask.insert(Card::TWO_CLUBS);
    } else if view.trick_idx == 0 && !view.played.contains(Card::TWO_CLUBS) {
        let leader = view.trick_leader;
        if leader < 4 && leader != my && !locked_mask.contains(Card::TWO_CLUBS) {
            base_hands[leader].insert(Card::TWO_CLUBS);
            locked_mask.insert(Card::TWO_CLUBS);
        }
        inconsistent |= leader >= 4 || !base_hands[leader].contains(Card::TWO_CLUBS);
    }
    let mut rem_pool = CardSet::FULL.difference(locked_mask);
    let mut need = [0u8; 3];
    for (idx, &opp) in opps.iter().enumerate() {
        inconsistent |= base_hands[opp].len() > u32::from(view.hand_sizes[opp]);
        need[idx] = view.hand_sizes[opp].saturating_sub(base_hands[opp].len() as u8);
    }

    // Build per-opponent 64-bit allowed bitboards over `rem_pool`
    let mut allowed = [0u64; 3];
    for (idx, &opp) in opps.iter().enumerate() {
        if need[idx] == 0 {
            continue;
        }
        let mut mask = rem_pool.0;
        for suit in Suit::ALL {
            if view.is_void(opp, suit) {
                mask &= !suit.mask_bits();
            }
        }
        if view.only_penalty_trick0[opp] {
            mask &= POINTS_BITS;
        }
        if missing_history && view.passed_to.is_some_and(|to| to != opp) {
            mask &= !remaining_pass.0;
        }
        allowed[idx] = mask;
    }

    // Fixed-point constraint propagation assumes every card in `rem_pool` belongs to one of
    // the 3 opponents (`sum(need) == rem_pool.len()`). When reconnecting mid-hand with
    // unobserved earlier tricks (`rem_pool.len() > sum(need)`), some cards in `rem_pool` are
    // already dead/played, so any card with 0 allowed opponents is guaranteed dead.
    let initial_total_need: u8 = need[0].saturating_add(need[1]).saturating_add(need[2]);
    let has_unobserved_dead = (rem_pool.len() as u8) > initial_total_need;

    let any_allowed = allowed[0] | allowed[1] | allowed[2];
    let uncovered = rem_pool.0 & !any_allowed;
    if uncovered != 0 {
        if has_unobserved_dead {
            // Guaranteed dead cards (all remaining opponents are void in this suit/category)
            rem_pool.0 &= !uncovered;
        } else {
            // Full-pool input has impossible void/constraint combination: never violate hard voids!
            inconsistent = true;
        }
    }

    if has_unobserved_dead {
        for idx in 0..3 {
            if need[idx] == 0 {
                allowed[idx] = 0;
            }
        }
    } else if !inconsistent {
        // Fixed-point constraint propagation: lock all mathematically forced cards once!
        loop {
            let mut changed = false;

            // Clear allowed masks for opponents who need 0 cards
            for idx in 0..3 {
                if need[idx] == 0 && allowed[idx] != 0 {
                    allowed[idx] = 0;
                    changed = true;
                }
            }

            // Rule A: Opponent's remaining need equals their count of allowed cards -> assign ALL!
            for idx in 0..3 {
                let a_bits = allowed[idx] & rem_pool.0;
                let cnt = a_bits.count_ones() as u8;
                if need[idx] > 0 && cnt > 0 && cnt == need[idx] {
                    base_hands[opps[idx]].0 |= a_bits;
                    rem_pool.0 &= !a_bits;
                    need[idx] = 0;
                    allowed[0] &= !a_bits;
                    allowed[1] &= !a_bits;
                    allowed[2] &= !a_bits;
                    allowed[idx] = 0;
                    changed = true;
                }
            }

            // Rule B: Card with only 1 allowed opponent -> assign immediately!
            let only0 = allowed[0] & !allowed[1] & !allowed[2] & rem_pool.0;
            let only1 = allowed[1] & !allowed[0] & !allowed[2] & rem_pool.0;
            let only2 = allowed[2] & !allowed[0] & !allowed[1] & rem_pool.0;
            let singles = [only0, only1, only2];
            for idx in 0..3 {
                let mut bits = singles[idx];
                while bits != 0 && need[idx] > 0 {
                    let c_idx = bits.trailing_zeros() as u8;
                    let bit = 1u64 << c_idx;
                    bits &= bits - 1;
                    base_hands[opps[idx]].0 |= bit;
                    rem_pool.0 &= !bit;
                    need[idx] -= 1;
                    allowed[0] &= !bit;
                    allowed[1] &= !bit;
                    allowed[2] &= !bit;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }
    }

    // Build compact free-card list (capacity 52 so partial/mid-hand pools never overflow)
    let mut free_cards = [(Card::TWO_CLUBS, 0u8); 52];
    let mut n_free = 0usize;
    if !inconsistent {
        for c in rem_pool.iter() {
            let bit = c.bit();
            let mut mask = 0u8;
            for idx in 0..3 {
                if need[idx] > 0 && (allowed[idx] & bit) != 0 {
                    mask |= 1u8 << idx;
                }
            }
            if mask == 0 {
                if has_unobserved_dead {
                    continue;
                }
                inconsistent = true;
                break;
            }
            free_cards[n_free] = (c, mask);
            n_free += 1;
        }
    }

    // Sort by constraint tightness (1-allowed -> 2-allowed -> 3-allowed)
    free_cards[..n_free].sort_unstable_by_key(|&(_, m)| m.count_ones());

    let mut c1_end = 0;
    while c1_end < n_free && free_cards[c1_end].1.count_ones() == 1 {
        c1_end += 1;
    }
    let mut c2_end = c1_end;
    while c2_end < n_free && free_cards[c2_end].1.count_ones() == 2 {
        c2_end += 1;
    }

    // Exact locked masks after constraint propagation (used to compute `unlocked` for MH swaps)
    let locked_by_opp = [
        base_hands[opps[0]].0,
        base_hands[opps[1]].0,
        base_hands[opps[2]].0,
    ];
    let free_allowed = [
        allowed[0] & rem_pool.0,
        allowed[1] & rem_pool.0,
        allowed[2] & rem_pool.0,
    ];

    let clues = PlayClues::extract(view);
    let mh_steps = sw.mh_steps.round().max(0.0) as usize;
    let effective_mh = if n_free <= 1 {
        0
    } else {
        mh_steps.min(n_free * 3)
    };

    PreparedSampler {
        view, sw, base_hands, need, opps, locked_by_opp, free_allowed, clues,
        effective_mh, free_cards, n_free, c1_end, c2_end, inconsistent,
    }
}

impl PreparedSampler<'_> {
    pub(crate) fn draw_independent(&self, rng: &mut impl Rng) -> Option<[CardSet; 4]> {
        // Fresh chain per independent draw, including its own burn-in.
        sample_prepared(self, 1, 1, rng)
            .into_iter()
            .next()
            .map(|w| w.hands)
    }
}

fn sample_prepared<R: Rng + ?Sized>(
    prepared: &PreparedSampler<'_>,
    num_worlds: usize,
    chain_count: usize,
    rng: &mut R,
) -> Vec<SampledWorld> {
    let PreparedSampler {
        view, sw, base_hands, need, opps, locked_by_opp, free_allowed,
        ref clues, effective_mh, mut free_cards, n_free, c1_end, c2_end, inconsistent,
    } = *prepared;
    if inconsistent {
        return Vec::new();
    }
    let target_worlds = num_worlds.max(1);
    let total_need: usize = (need[0] as usize) + (need[1] as usize) + (need[2] as usize);
    if total_need == 0 {
        return vec![SampledWorld { hands: base_hands, weight: 1.0 }];
    }
    if n_free < total_need {
        return Vec::new();
    }

    // Partial-pool path (mid-hand reconnect where earlier tricks were unobserved, so
    // `n_free > total_need` and `n_free - total_need` cards in `free_cards` are dead):
    // deal `total_need` cards respecting observed voids & hand sizes, leaving the rest dead.
    if total_need < n_free {
        let mut worlds = Vec::with_capacity(target_worlds);
        let max_attempts = target_worlds * 8 + 24;
        let mut attempts = 0usize;
        while worlds.len() < target_worlds && attempts < max_attempts {
            attempts += 1;
            shuffle_slice(&mut free_cards[..n_free], rng);
            let mut hands = base_hands;
            let mut rem_need = need;
            let mut left = total_need;
            for i in 0..n_free {
                if left == 0 {
                    break;
                }
                let (card, mask) = free_cards[i];
                let mut choices = [0usize; 3];
                let mut weights = [0u32; 3];
                let mut total_w = 0u32;
                let mut m = 0usize;
                for idx in 0..3 {
                    if ((mask >> idx) & 1) != 0 && rem_need[idx] > 0 {
                        choices[m] = idx;
                        let w = rem_need[idx] as u32;
                        weights[m] = w;
                        total_w += w;
                        m += 1;
                    }
                }
                if m == 0 {
                    // Treat this card as one of the unobserved already-played cards.
                    continue;
                }
                let pick_idx = if m == 1 {
                    choices[0]
                } else {
                    let mut r = rng.gen_range(0..total_w);
                    let mut chosen = choices[0];
                    for j in 0..m {
                        if r < weights[j] {
                            chosen = choices[j];
                            break;
                        }
                        r -= weights[j];
                    }
                    chosen
                };
                hands[opps[pick_idx]].insert(card);
                rem_need[pick_idx] -= 1;
                left -= 1;
            }
            if left == 0 {
                let world = rejuvenate_world(
                    view,
                    hands,
                    &opps,
                    &locked_by_opp,
                    &free_allowed,
                    clues,
                    sw,
                    effective_mh,
                    rng,
                );
                worlds.push(world);
            }
        }
        return worlds;
    }

    // Ergodic multi-chain fast path (used whenever MH is enabled): 4 chains
    // with burn-in + thinning. Falls through to the per-world paths below
    // when MH is disabled (effective_mh == 0) or no chain could start.
    if effective_mh > 0 {
        if let Some(worlds) = sample_worlds_multichain(
            view,
            target_worlds,
            chain_count,
            sw,
            rng,
            base_hands,
            need,
            &opps,
            &locked_by_opp,
            &free_allowed,
            clues,
            effective_mh,
            &mut free_cards[..n_free],
            c1_end,
            c2_end,
        ) {
            return worlds;
        }
    }

    let mut worlds = Vec::with_capacity(target_worlds);
    let max_attempts = target_worlds * 8 + 24;
    let mut attempts = 0usize;

    while worlds.len() < target_worlds && attempts < max_attempts {
        attempts += 1;
        shuffle_slice(&mut free_cards[c1_end..c2_end], rng);
        shuffle_slice(&mut free_cards[c2_end..n_free], rng);

        let mut hands = base_hands;
        let mut rem_need = need;
        let mut ok = true;

        for i in 0..n_free {
            let (card, mask) = free_cards[i];
            let mut choices = [0usize; 3];
            let mut weights = [0u32; 3];
            let mut total_w = 0u32;
            let mut m = 0usize;
            for idx in 0..3 {
                if ((mask >> idx) & 1) != 0 && rem_need[idx] > 0 {
                    choices[m] = idx;
                    let w = rem_need[idx] as u32;
                    weights[m] = w;
                    total_w += w;
                    m += 1;
                }
            }
            if m == 0 {
                ok = false;
                break;
            }
            let pick_idx = if m == 1 {
                choices[0]
            } else {
                let mut r = rng.gen_range(0..total_w);
                let mut chosen = choices[0];
                for j in 0..m {
                    if r < weights[j] {
                        chosen = choices[j];
                        break;
                    }
                    r -= weights[j];
                }
                chosen
            };
            hands[opps[pick_idx]].insert(card);
            rem_need[pick_idx] -= 1;
        }

        if ok {
            let world = rejuvenate_world(
                view,
                hands,
                &opps,
                &locked_by_opp,
                &free_allowed,
                clues,
                sw,
                effective_mh,
                rng,
            );
            worlds.push(world);
        }
    }

    // Randomized backtracking fallback if tight void constraints caused sequential dead ends
    let mut bt_tries = 0usize;
    let max_bt_tries = target_worlds.saturating_sub(worlds.len()) * 2 + 4;
    while worlds.len() < target_worlds && bt_tries < max_bt_tries {
        bt_tries += 1;
        shuffle_slice(&mut free_cards[c1_end..c2_end], rng);
        shuffle_slice(&mut free_cards[c2_end..n_free], rng);

        let mut hands = base_hands;
        let mut rem_need = need;
        let mut budget = 4096usize;
        if backtrack_assign_rand(
            &free_cards[..n_free],
            0,
            &opps,
            &mut hands,
            &mut rem_need,
            &mut budget,
            rng,
        ) {
            let world = rejuvenate_world(
                view,
                hands,
                &opps,
                &locked_by_opp,
                &free_allowed,
                clues,
                sw,
                effective_mh,
                rng,
            );
            worlds.push(world);
        } else if !worlds.is_empty() {
            break;
        }
    }

    worlds
}

/// One ergodic Metropolis-Hastings chain over feasible opponent deals.
///
/// State is the full 4-hand deal plus, per opponent, the unlocked (non-forced)
/// cards and the cached per-opponent log-likelihood. A proposal only touches
/// the 2 opponents in a swap (or all 3 in a 3-cycle), so the exact
/// log-likelihood delta is the change in just those opponents'
/// [`per_opp_log_likelihood`] contributions -- a fast local recompute that is
/// algebraically identical to a full [`compute_log_likelihood_unclamped`]
/// difference (the remaining opponents and any constant pass term cancel).
struct MhChain {
    hands: [CardSet; 4],
    unlocked: [u64; 3],
    per_opp: [f64; 3],
    log_p: f64,
}

impl MhChain {
    fn new(
        view: &PlayerView,
        hands: [CardSet; 4],
        opps: &[usize; 3],
        locked_by_opp: &[u64; 3],
        clues: &PlayClues,
        sw: &SearchWeights,
    ) -> Self {
        let unlocked = [
            hands[opps[0]].0 & !locked_by_opp[0],
            hands[opps[1]].0 & !locked_by_opp[1],
            hands[opps[2]].0 & !locked_by_opp[2],
        ];
        let mut per_opp = [0.0f64; 3];
        for idx in 0..3 {
            per_opp[idx] = per_opp_log_likelihood(view, opps[idx], hands[opps[idx]], clues, sw);
        }
        let log_p = per_opp[0] + per_opp[1] + per_opp[2];
        Self {
            hands,
            unlocked,
            per_opp,
            log_p,
        }
    }

    fn run_steps<R: Rng + ?Sized>(
        &mut self,
        steps: usize,
        view: &PlayerView,
        opps: &[usize; 3],
        locked_by_opp: &[u64; 3],
        allowed: &[u64; 3],
        clues: &PlayClues,
        sw: &SearchWeights,
        rng: &mut R,
    ) {
        for _ in 0..steps {
            self.step(view, opps, locked_by_opp, allowed, clues, sw, rng);
        }
    }

    /// One MH proposal: 82% 2-card swap, 18% 3-cycle rotation. The 3-cycle
    /// share is deliberately in the 15-20% band so the chain stays ergodic
    /// when disjoint suit voids make every 2-card swap infeasible.
    #[allow(clippy::too_many_arguments)]
    fn step<R: Rng + ?Sized>(
        &mut self,
        view: &PlayerView,
        opps: &[usize; 3],
        locked_by_opp: &[u64; 3],
        allowed: &[u64; 3],
        clues: &PlayClues,
        sw: &SearchWeights,
        rng: &mut R,
    ) {
        if rng.gen_range(0..100u32) < 18 {
            self.step_cycle(view, opps, locked_by_opp, allowed, clues, sw, rng);
        } else {
            self.step_swap(view, opps, locked_by_opp, allowed, clues, sw, rng);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_swap<R: Rng + ?Sized>(
        &mut self,
        view: &PlayerView,
        opps: &[usize; 3],
        locked_by_opp: &[u64; 3],
        allowed: &[u64; 3],
        clues: &PlayClues,
        sw: &SearchWeights,
        rng: &mut R,
    ) {
        const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        let (a, b) = PAIRS[rng.gen_range(0..3usize)];
        let cand_a = self.unlocked[a] & allowed[b];
        let cand_b = self.unlocked[b] & allowed[a];
        let na = cand_a.count_ones();
        let nb = cand_b.count_ones();
        if na == 0 || nb == 0 {
            return;
        }
        let b1 = 1u64 << nth_bit(cand_a, rng.gen_range(0..na));
        let b2 = 1u64 << nth_bit(cand_b, rng.gen_range(0..nb));
        let new_ua = (self.unlocked[a] ^ b1) | b2;
        let new_ub = (self.unlocked[b] ^ b2) | b1;
        // Exact reverse proposal cardinality ratio (na * nb) / (na_new * nb_new).
        let na_new = (new_ua & allowed[b]).count_ones();
        let nb_new = (new_ub & allowed[a]).count_ones();
        if na_new == 0 || nb_new == 0 {
            return;
        }
        // Fast local delta-LL: only opponents a and b change.
        let new_ha = locked_by_opp[a] | new_ua;
        let new_hb = locked_by_opp[b] | new_ub;
        let new_ll_a = per_opp_log_likelihood(view, opps[a], CardSet(new_ha), clues, sw);
        let new_ll_b = per_opp_log_likelihood(view, opps[b], CardSet(new_hb), clues, sw);
        let delta = (new_ll_a + new_ll_b) - (self.per_opp[a] + self.per_opp[b]);
        let q_log_ratio = if na_new == na && nb_new == nb {
            0.0
        } else {
            ((na as f64) * (nb as f64) / ((na_new as f64) * (nb_new as f64))).ln()
        };
        let log_alpha = delta + q_log_ratio;
        // Only exp() of a non-positive number is ever taken here; a very
        // negative value underflows to 0.0 (rejection), never overflows.
        if log_alpha >= 0.0 || rng.r#gen::<f64>() < log_alpha.exp() {
            self.hands[opps[a]] = CardSet(new_ha);
            self.hands[opps[b]] = CardSet(new_hb);
            self.unlocked[a] = new_ua;
            self.unlocked[b] = new_ub;
            self.per_opp[a] = new_ll_a;
            self.per_opp[b] = new_ll_b;
            self.log_p += delta;
        }
    }

    /// 3-cycle rotation: the cards held by the three opponents are rotated
    /// one step along the cycle (in either direction). Each card is picked
    /// uniformly from the cards unlocked at its source opponent that are
    /// allowed at its destination; the reverse move picks the same three
    /// cards in the opposite direction, giving the exact proposal ratio
    /// (n0*n1*n2) / (n0'*n1'*n2') from the reverse candidate counts. A
    /// 2-card swap cannot move a state in which every pairwise exchange is
    /// void-forbidden, but a 3-cycle can, so this restores ergodicity under
    /// disjoint voids.
    #[allow(clippy::too_many_arguments)]
    fn step_cycle<R: Rng + ?Sized>(
        &mut self,
        view: &PlayerView,
        opps: &[usize; 3],
        locked_by_opp: &[u64; 3],
        allowed: &[u64; 3],
        clues: &PlayClues,
        sw: &SearchWeights,
        rng: &mut R,
    ) {
        // dest[idx] = opponent index the card currently at idx moves to.
        let forward = rng.gen_bool(0.5);
        let dest: [usize; 3] = if forward { [2, 0, 1] } else { [1, 2, 0] };
        let dest_rev: [usize; 3] = if forward { [1, 2, 0] } else { [2, 0, 1] };
        let mut bits = [0u64; 3];
        let mut ns = [0u32; 3];
        for idx in 0..3 {
            let cand = self.unlocked[idx] & allowed[dest[idx]];
            let n = cand.count_ones();
            if n == 0 {
                return;
            }
            ns[idx] = n;
            bits[idx] = 1u64 << nth_bit(cand, rng.gen_range(0..n));
        }
        let mut new_unlocked = self.unlocked;
        for idx in 0..3 {
            new_unlocked[idx] ^= bits[idx];
        }
        for idx in 0..3 {
            new_unlocked[dest[idx]] |= bits[idx];
        }
        // Reverse candidate counts in the proposed state (same 3 cards,
        // opposite rotation). Each picked card was feasible at its source,
        // so each reverse candidate set is non-empty; guard regardless.
        let mut ns_rev = [0u32; 3];
        for idx in 0..3 {
            let n = (new_unlocked[idx] & allowed[dest_rev[idx]]).count_ones();
            if n == 0 {
                return;
            }
            ns_rev[idx] = n;
        }
        // Fast local delta-LL: all three opponents change.
        let mut new_ll = [0.0f64; 3];
        let mut new_hands_bits = [0u64; 3];
        for idx in 0..3 {
            new_hands_bits[idx] = locked_by_opp[idx] | new_unlocked[idx];
            new_ll[idx] =
                per_opp_log_likelihood(view, opps[idx], CardSet(new_hands_bits[idx]), clues, sw);
        }
        let delta = (new_ll[0] + new_ll[1] + new_ll[2])
            - (self.per_opp[0] + self.per_opp[1] + self.per_opp[2]);
        let q_log_ratio = ((ns[0] as f64) * (ns[1] as f64) * (ns[2] as f64)
            / ((ns_rev[0] as f64) * (ns_rev[1] as f64) * (ns_rev[2] as f64)))
            .ln();
        let log_alpha = delta + q_log_ratio;
        if log_alpha >= 0.0 || rng.r#gen::<f64>() < log_alpha.exp() {
            for idx in 0..3 {
                self.hands[opps[idx]] = CardSet(new_hands_bits[idx]);
                self.unlocked[idx] = new_unlocked[idx];
                self.per_opp[idx] = new_ll[idx];
            }
            self.log_p += delta;
        }
    }

    fn to_world(&self) -> SampledWorld {
        // Chain states are (thinned) approximate exact-posterior draws.
        SampledWorld {
            hands: self.hands,
            weight: 1.0,
        }
    }
}

/// Bitboard Metropolis-Hastings rejuvenation toward the exact Bayesian
/// posterior, using the ergodic [`MhChain`] (2-card swaps plus 18%
/// 3-cycle rotations) with fast local delta-LL. Single-chain entry point
/// retained for the per-world fallback paths.
#[allow(clippy::too_many_arguments)]
fn rejuvenate_world<R: Rng + ?Sized>(
    view: &PlayerView,
    hands: [CardSet; 4],
    opps: &[usize; 3],
    locked_by_opp: &[u64; 3],
    allowed: &[u64; 3],
    clues: &PlayClues,
    sw: &SearchWeights,
    steps: usize,
    rng: &mut R,
) -> SampledWorld {
    if steps == 0 {
        let log_p = compute_log_likelihood(view, &hands, clues, sw);
        // The only place exp(log_p) itself is taken. `SearchWeights` values
        // from production paths are clamped to finite ranges
        // (`clamp_in_place` / `from_vec`), so |log_p| is O(10^1), far below
        // the f64 exp overflow point (~709); the clamp below is only an
        // exp-saturation guard, not a posterior plateau.
        return SampledWorld {
            hands,
            weight: log_p.clamp(-700.0, 700.0).exp(),
        };
    }
    let mut chain = MhChain::new(view, hands, opps, locked_by_opp, clues, sw);
    chain.run_steps(steps, view, opps, locked_by_opp, allowed, clues, sw, rng);
    chain.to_world()
}

/// One randomized sequential feasible assignment of the free cards, or
/// `None` on a dead end (tight void constraints).
#[allow(clippy::too_many_arguments)]
fn try_sequential_assignment<R: Rng + ?Sized>(
    free_cards: &mut [(Card, u8)],
    c1_end: usize,
    c2_end: usize,
    base_hands: [CardSet; 4],
    need: [u8; 3],
    opps: &[usize; 3],
    rng: &mut R,
) -> Option<[CardSet; 4]> {
    shuffle_slice(&mut free_cards[c1_end..c2_end], rng);
    shuffle_slice(&mut free_cards[c2_end..], rng);
    let mut hands = base_hands;
    let mut rem_need = need;
    for i in 0..free_cards.len() {
        let (card, mask) = free_cards[i];
        let mut choices = [0usize; 3];
        let mut weights = [0u32; 3];
        let mut total_w = 0u32;
        let mut m = 0usize;
        for idx in 0..3 {
            if ((mask >> idx) & 1) != 0 && rem_need[idx] > 0 {
                choices[m] = idx;
                weights[m] = rem_need[idx] as u32;
                total_w += weights[m];
                m += 1;
            }
        }
        if m == 0 {
            return None;
        }
        let pick_idx = if m == 1 {
            choices[0]
        } else {
            let mut r = rng.gen_range(0..total_w);
            let mut chosen = choices[0];
            for j in 0..m {
                if r < weights[j] {
                    chosen = choices[j];
                    break;
                }
                r -= weights[j];
            }
            chosen
        };
        hands[opps[pick_idx]].insert(card);
        rem_need[pick_idx] -= 1;
    }
    Some(hands)
}

/// One randomized backtracking feasible assignment, or `None` if the node
/// budget is exhausted without finding one.
#[allow(clippy::too_many_arguments)]
fn try_backtrack_assignment<R: Rng + ?Sized>(
    free_cards: &mut [(Card, u8)],
    c1_end: usize,
    c2_end: usize,
    base_hands: [CardSet; 4],
    need: [u8; 3],
    opps: &[usize; 3],
    rng: &mut R,
) -> Option<[CardSet; 4]> {
    shuffle_slice(&mut free_cards[c1_end..c2_end], rng);
    shuffle_slice(&mut free_cards[c2_end..], rng);
    let mut hands = base_hands;
    let mut rem_need = need;
    let mut budget = 4096usize;
    if backtrack_assign_rand(
        free_cards,
        0,
        opps,
        &mut hands,
        &mut rem_need,
        &mut budget,
        rng,
    ) {
        Some(hands)
    } else {
        None
    }
}

/// Ergodic multi-chain sampler: 4 independent chains, each initialized from
/// a constraint-propagated randomized assignment, burned in for
/// `max(64, 2 * effective_mh)` MH steps, then thinned every
/// `max(12, effective_mh / 2)` steps, round-robin across chains until
/// `target_worlds` worlds are produced. Total MH work is
/// `4 * burn_in + target_worlds * thin` steps instead of
/// `target_worlds * effective_mh` independent short chains, so latency for
/// `num_worlds <= 240` stays at or below the old per-world scheme while
/// each emitted world comes from a far longer, better-mixed chain.
/// Returns `None` if no feasible initial assignment could be built at all,
/// so the caller can fall back to the per-world paths.
#[allow(clippy::too_many_arguments)]
fn sample_worlds_multichain<R: Rng + ?Sized>(
    view: &PlayerView,
    target_worlds: usize,
    chain_count: usize,
    sw: &SearchWeights,
    rng: &mut R,
    base_hands: [CardSet; 4],
    need: [u8; 3],
    opps: &[usize; 3],
    locked_by_opp: &[u64; 3],
    free_allowed: &[u64; 3],
    clues: &PlayClues,
    effective_mh: usize,
    free_cards: &mut [(Card, u8)],
    c1_end: usize,
    c2_end: usize,
) -> Option<Vec<SampledWorld>> {
    let burn_in = (2 * effective_mh).max(64);
    let thin = (effective_mh / 2).max(12);
    let mut chains: Vec<MhChain> = Vec::with_capacity(chain_count);
    for _ in 0..chain_count {
        let mut initial = None;
        for _ in 0..16 {
            initial =
                try_sequential_assignment(free_cards, c1_end, c2_end, base_hands, need, opps, rng);
            if initial.is_some() {
                break;
            }
        }
        if initial.is_none() {
            for _ in 0..4 {
                initial = try_backtrack_assignment(
                    free_cards, c1_end, c2_end, base_hands, need, opps, rng,
                );
                if initial.is_some() {
                    break;
                }
            }
        }
        match initial {
            Some(hands) => chains.push(MhChain::new(view, hands, opps, locked_by_opp, clues, sw)),
            None => break,
        }
    }
    if chains.is_empty() {
        return None;
    }
    for chain in &mut chains {
        chain.run_steps(
            burn_in,
            view,
            opps,
            locked_by_opp,
            free_allowed,
            clues,
            sw,
            rng,
        );
    }
    let mut worlds = Vec::with_capacity(target_worlds);
    let mut idx = 0usize;
    while worlds.len() < target_worlds {
        let n_chains = chains.len();
        let chain = &mut chains[idx % n_chains];
        chain.run_steps(
            thin,
            view,
            opps,
            locked_by_opp,
            free_allowed,
            clues,
            sw,
            rng,
        );
        worlds.push(chain.to_world());
        idx += 1;
    }
    Some(worlds)
}

/// Sort sampled worlds by `all four hands` and merge identical worlds by summing weights.
/// Dramatic speedup in late endgames where void constraints collapse the state space.
pub fn deduplicate_worlds(mut worlds: Vec<SampledWorld>) -> Vec<SampledWorld> {
    if worlds.len() <= 1 {
        return worlds;
    }
    worlds.sort_unstable_by_key(|w| w.hands.map(|hand| hand.0));
    let mut out: Vec<SampledWorld> = Vec::with_capacity(worlds.len());
    for w in worlds {
        if let Some(last) = out.last_mut() {
            if last.hands == w.hands {
                last.weight += w.weight;
                continue;
            }
        }
        out.push(w);
    }
    out
}

#[inline(always)]
fn nth_bit(mut mask: u64, mut n: u32) -> u8 {
    while n > 0 {
        mask &= mask - 1;
        n -= 1;
    }
    mask.trailing_zeros() as u8
}

/// Precomputed O(52) Bayesian play-history & pass clues extracted ONCE per `sample_worlds` call.
struct PlayClues {
    /// Opponent led a spade < Q♠ while Q♠ was still unseen -> unlikely to hold Q♠.
    led_low_spade_qs_out: [bool; 4],
    /// Opponent followed a spade < Q♠ onto a trick already headed by K♠ or A♠ -> almost certainly does NOT hold Q♠.
    ducked_under_ak_spade: [bool; 4],
    /// Opponent led A♠/K♠ or played A♠/K♠ in 2nd/3rd seat when NO A♠/K♠ was already on table and !qs_seen.
    played_ak_spade_early: [bool; 4],
    /// Opponent sloughed a non-point Club/Diamond on trick >= 1 while Q♠ unseen (not live moon, not bust-guard).
    sloughed_non_penalty_qs_out: [bool; 4],
    /// Opponent sloughed a Heart on trick >= 1 while Q♠ unseen (not live moon, not bust-guard).
    sloughed_heart_qs_out: [bool; 4],
    /// Opponent sloughed a non-point Spade on trick >= 1 while Q♠ unseen (not live moon, not bust-guard).
    sloughed_low_spade_qs_out: [bool; 4],
    /// Opponent ducked in 4th seat on a clean 0-point Spade trick while Q♠ unseen -> unlikely to hold A♠/K♠.
    ducked_4th_clean_spade_qs_out: [bool; 4],
    /// Cards strictly higher than a sloughed card in `[opp][suit]` (includes Hearts!).
    no_above_mask: [[u16; 4]; 4],
    /// Highest-duck gap mask `[opp][suit]`: ranks strictly between ducked rank and winning rank.
    duck_gap_mask: [[u16; 4]; 4],
    /// Forced-overtake floor `[opp][suit]`: ranks strictly below winning rank after overtaking a point trick.
    no_below_mask: [[u16; 4]; 4],
    /// Live moon candidate (strictly filtered so a Q♠ victim with 0 hearts is NOT falsely flagged).
    live_moon_cand: Option<usize>,
    /// True iff `received_from` sent a smooth low moon-tell pass (no penalty, no A♠/K♠, sum_rank <= 15).
    sender_low_moon_pass: bool,
}

impl PlayClues {
    fn extract(view: &PlayerView) -> Self {
        let sender_low_moon_pass = view.received_from.is_some()
            && view.received.len() == 3
            && (view.received.0 & POINTS_BITS) == 0
            && !view.received.contains(Card::ACE_SPADES)
            && !view.received.contains(Card::KING_SPADES)
            && view
                .received
                .iter()
                .map(|c| c.rank_u8() as u32)
                .sum::<u32>()
                <= 15;

        // Compute exact hearts & Q♠ taken per seat from completed trick history
        let mut total_hearts = [0u8; 4];
        let mut total_qs = [false; 4];
        for t in 0..(view.history_len as usize) {
            let tr = &view.history[t];
            let w = tr.winner as usize;
            for &card in &tr.cards {
                if card.is_queen_spades() {
                    total_qs[w] = true;
                } else if card.is_heart() {
                    total_hearts[w] += 1;
                }
            }
        }
        // Handle synthetic advisor states where hand_points was populated without trick history
        if view.history_len == 0 {
            let qs_gone = view.qs_played();
            for s in 0..4usize {
                let pts = view.hand_points[s];
                if pts >= 13 && qs_gone {
                    total_qs[s] = true;
                    total_hearts[s] = pts - 13;
                } else {
                    total_hearts[s] = pts;
                }
            }
        }

        let live_moon_cand = view.live_moon_candidate().filter(|&s| {
            if s == view.seat {
                return false;
            }
            let pts = view.hand_points[s];
            let h = total_hearts[s];
            let q = total_qs[s];
            let low_pass_tell = sender_low_moon_pass && view.received_from == Some(s);
            h >= 4 || (q && h >= 2) || (low_pass_tell && pts >= 2)
        });

        let mut c = Self {
            led_low_spade_qs_out: [false; 4],
            ducked_under_ak_spade: [false; 4],
            played_ak_spade_early: [false; 4],
            sloughed_non_penalty_qs_out: [false; 4],
            sloughed_heart_qs_out: [false; 4],
            sloughed_low_spade_qs_out: [false; 4],
            ducked_4th_clean_spade_qs_out: [false; 4],
            no_above_mask: [[0u16; 4]; 4],
            duck_gap_mask: [[0u16; 4]; 4],
            no_below_mask: [[0u16; 4]; 4],
            live_moon_cand,
            sender_low_moon_pass,
        };

        let min_match_score = *view.match_scores.iter().min().unwrap_or(&0);
        let mut qs_seen = false;
        let mut run_pts = [0u8; 4];
        let mut run_hearts = [0u8; 4];
        let mut run_qs = [false; 4];

        for t in 0..(view.history_len as usize) {
            let tr = &view.history[t];
            c.process_trick(
                view,
                t as u8,
                tr.leader as usize,
                &tr.cards,
                min_match_score,
                &run_pts,
                &run_hearts,
                &run_qs,
                &mut qs_seen,
            );
            let w = tr.winner as usize;
            run_pts[w] = run_pts[w].saturating_add(tr.points);
            for &card in &tr.cards {
                if card.is_queen_spades() {
                    run_qs[w] = true;
                } else if card.is_heart() {
                    run_hearts[w] = run_hearts[w].saturating_add(1);
                }
            }
        }

        // Also inspect cards already played in the CURRENT in-progress trick!
        if view.trick_len > 0 {
            let len = (view.trick_len as usize).min(4);
            c.process_trick(
                view,
                view.trick_idx,
                view.trick_leader,
                &view.trick_cards[..len],
                min_match_score,
                &run_pts,
                &run_hearts,
                &run_qs,
                &mut qs_seen,
            );
        }

        c
    }

    #[allow(clippy::too_many_arguments)]
    fn process_trick(
        &mut self,
        view: &PlayerView,
        trick_idx: u8,
        leader: usize,
        cards: &[Card],
        min_match_score: i16,
        run_pts: &[u8; 4],
        run_hearts: &[u8; 4],
        run_qs: &[bool; 4],
        qs_seen: &mut bool,
    ) {
        if cards.is_empty() {
            return;
        }
        let lead_card = cards[0];
        let lead_suit = lead_card.suit();

        // Determine if there is an active sole scorer before this trick
        let mut sole_scorer: Option<usize> = None;
        let mut scorers = 0u8;
        for s in 0..4usize {
            if run_pts[s] > 0 {
                scorers += 1;
                sole_scorer = Some(s);
            }
        }
        let active_sole = if scorers == 1 { sole_scorer } else { None };

        let is_live_moon_seat = |seat: usize| -> bool {
            if self.live_moon_cand == Some(seat) {
                return true;
            }
            if active_sole == Some(seat) {
                let low_tell = self.sender_low_moon_pass && view.received_from == Some(seat);
                run_hearts[seat] >= 4
                    || (run_qs[seat] && run_hearts[seat] >= 2)
                    || (low_tell && run_pts[seat] >= 2)
            } else {
                false
            }
        };

        let is_stop_moon_for = |seat: usize| -> bool {
            if let Some(m) = self.live_moon_cand {
                if m != seat {
                    return true;
                }
            }
            if let Some(m) = active_sole {
                if m != seat && (run_pts[m] >= 12 || run_hearts[m] >= 5) {
                    return true;
                }
            }
            false
        };

        let mut best_rank = lead_card.rank_u8();
        let mut best_seat = leader;
        let mut trick_pts = lead_card.points();
        let mut qs_on_trick = lead_card.is_queen_spades();
        let mut ak_spade_on_table = false;

        // Offset 0: Lead clues
        if lead_suit == Suit::Spades && !*qs_seen {
            let r0 = lead_card.rank_u8();
            if r0 < 10 {
                self.led_low_spade_qs_out[leader] = true;
            } else if r0 >= 11 {
                // Leading A♠ or K♠ while Q♠ is still unseen!
                self.played_ak_spade_early[leader] = true;
                ak_spade_on_table = true;
            }
        }
        if lead_card.is_queen_spades() {
            *qs_seen = true;
        }

        // Offsets 1..cards.len()
        for (offset, &card) in cards.iter().enumerate().skip(1) {
            let seat = (leader + offset) & 3;
            let r = card.rank_u8();
            let s_idx = card.suit_idx();
            let qs_was_unseen = !*qs_seen && !card.is_queen_spades();
            let seat_moon = is_live_moon_seat(seat);
            let seat_stop_moon = is_stop_moon_for(seat);

            if card.suit() == lead_suit {
                // Following suit
                if lead_suit == Suit::Spades {
                    if qs_was_unseen && ak_spade_on_table && r < 10 {
                        self.ducked_under_ak_spade[seat] = true;
                    }
                    if r >= 11 {
                        // Bug fix: ONLY flag played_ak_spade_early if NO A♠/K♠ was already on table!
                        // Dumping K♠ under an already-played A♠ is a safe dump, NOT a Q♠ clue.
                        if qs_was_unseen && !ak_spade_on_table && (offset == 1 || offset == 2) {
                            self.played_ak_spade_early[seat] = true;
                        }
                        ak_spade_on_table = true;
                    }
                    // 4th-seat clean spade duck while Q♠ still out -> unlikely to hold A♠ or K♠!
                    if offset == 3 && qs_was_unseen && trick_pts == 0 && r < best_rank {
                        self.ducked_4th_clean_spade_qs_out[seat] = true;
                    }
                }

                // Highest-duck gap mask: followed with r < best_rank -> unlikely to hold (r, best_rank)
                // Exclude seat_stop_moon: defenders deliberately duck low hearts under the shooter's
                // A♥ to keep K♥/Q♥ stoppers, so a low duck there says nothing about K♥/Q♥.
                if r < best_rank && !seat_moon && !seat_stop_moon && r + 1 < best_rank {
                    let mut gap = ((1u16 << best_rank) - 1) & !((1u16 << (r + 1)) - 1);
                    if lead_suit == Suit::Spades && best_rank > 10 {
                        // Exclude Q♠ bit 10 (handled by dedicated ducked_under_ak_spade rule)
                        gap &= !(1u16 << 10);
                    }
                    self.duck_gap_mask[seat][s_idx] |= gap;
                }

                // Forced-overtake floor: overtook a point trick -> unlikely to hold ranks < best_rank
                if r > best_rank
                    && (trick_pts > 0
                        || lead_suit == Suit::Hearts
                        || qs_on_trick
                        || card.is_queen_spades())
                    && !seat_moon
                    && !seat_stop_moon
                    && best_rank > 0
                {
                    let below = (1u16 << best_rank) - 1;
                    self.no_below_mask[seat][s_idx] |= below;
                }

                if r > best_rank {
                    best_rank = r;
                    best_seat = seat;
                }
            } else {
                // Sloughing off-suit!
                // Bust-guard: if seat is NOT in 1st place and dumping Q♠ on `best_seat` would end the match,
                // seat may rationally hold Q♠ back.
                let bust_guard = view.match_scores[seat] > min_match_score
                    && i32::from(view.match_scores[best_seat]) + i32::from(run_pts[best_seat]) + 13
                        >= i32::from(view.target_score);

                if !card.is_penalty() {
                    // Non-point slough: players shed higher ranks before lower ranks in the same suit
                    if !seat_moon && r < 12 {
                        let mut above = 0x1FFFu16 & !((1u16 << (r + 1)) - 1);
                        if card.suit() == Suit::Spades {
                            above &= !((1u16 << 10) | (1u16 << 11) | (1u16 << 12));
                        }
                        self.no_above_mask[seat][s_idx] |= above;
                    }
                    if trick_idx >= 1 && qs_was_unseen && !seat_moon && !bust_guard {
                        if card.suit() == Suit::Spades {
                            self.sloughed_low_spade_qs_out[seat] = true;
                        } else {
                            self.sloughed_non_penalty_qs_out[seat] = true;
                        }
                    }
                } else if card.is_heart() && trick_idx >= 1 {
                    // Heart slough: unlikely to hold strictly higher hearts (unless keeping moon stopper)
                    if !seat_moon && !seat_stop_moon && r < 12 {
                        let above = 0x1FFFu16 & !((1u16 << (r + 1)) - 1);
                        self.no_above_mask[seat][Suit::Hearts as usize] |= above;
                    }
                    if qs_was_unseen && !seat_moon && !bust_guard {
                        self.sloughed_heart_qs_out[seat] = true;
                    }
                }
            }

            trick_pts = trick_pts.saturating_add(card.points());
            if card.is_queen_spades() {
                qs_on_trick = true;
                *qs_seen = true;
            }
        }
    }
}

#[inline]
fn shuffle_slice<T, R: Rng + ?Sized>(slice: &mut [T], rng: &mut R) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        slice.swap(i, j);
    }
}

/// Randomized backtracking assignment with node budget to solve tight void endgames cleanly.
fn backtrack_assign_rand<R: Rng + ?Sized>(
    cards: &[(Card, u8)],
    pos: usize,
    opps: &[usize; 3],
    hands: &mut [CardSet; 4],
    rem_need: &mut [u8; 3],
    budget: &mut usize,
    rng: &mut R,
) -> bool {
    if pos == cards.len() {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    *budget -= 1;

    let (card, mask) = cards[pos];
    let mut order = [0usize, 1, 2];
    let r = rng.gen_range(0..6usize);
    match r {
        1 => order.swap(0, 1),
        2 => order.swap(0, 2),
        3 => order.swap(1, 2),
        4 => {
            order.swap(0, 1);
            order.swap(1, 2);
        }
        5 => {
            order.swap(0, 2);
            order.swap(1, 2);
        }
        _ => {}
    }

    for &idx in &order {
        if ((mask >> idx) & 1) != 0 && rem_need[idx] > 0 {
            hands[opps[idx]].insert(card);
            rem_need[idx] -= 1;
            if backtrack_assign_rand(cards, pos + 1, opps, hands, rem_need, budget, rng) {
                return true;
            }
            rem_need[idx] += 1;
            hands[opps[idx]].remove(card);
        }
    }
    false
}

/// Full Bayesian log-likelihood of a candidate hand assignment under
/// received-pass inversion and O(52) play-history inference.
///
/// This is the UNCLAMPED log-likelihood: it is deliberately not bounded to
/// any range. The previous clamp to [-6.0, +4.0] created a flat plateau
/// inside Metropolis-Hastings -- every deal violating several clues
/// (log_p of -12 to -22) collapsed to -6.0, so `log_p_new - log_p_cur`
/// was exactly 0.0 and bad swaps were accepted with probability 1.0.
/// MH acceptance only ever exponentiates a non-positive `log_alpha`
/// (guarded by `log_alpha >= 0.0 ||`), where underflow to 0 is a correct
/// rejection; see [`rejuvenate_world`] for the one exp(log_p) weight path.
#[inline]
fn compute_log_likelihood(
    view: &PlayerView,
    hands: &[CardSet; 4],
    clues: &PlayClues,
    sw: &SearchWeights,
) -> f64 {
    compute_log_likelihood_unclamped(view, hands, clues, sw)
}

/// Unclamped full log-likelihood; see [`compute_log_likelihood`].
#[inline]
fn compute_log_likelihood_unclamped(
    view: &PlayerView,
    hands: &[CardSet; 4],
    clues: &PlayClues,
    sw: &SearchWeights,
) -> f64 {
    let mut log_p = 0.0f64;
    // Received-pass terms for a sender who is our own seat are a constant
    // (our hand is fixed across every candidate deal); include them so this
    // stays exactly the full likelihood. In practice `received_from` is an
    // opponent, in which case the term is inside `per_opp_log_likelihood`.
    if let Some(sender) = view.received_from {
        if sender == view.seat && !view.received.is_empty() {
            log_p += pass_log_likelihood(view, sender, hands[sender], clues, sw);
        }
    }
    for opp in 0..4usize {
        if opp == view.seat {
            continue;
        }
        log_p += per_opp_log_likelihood(view, opp, hands[opp], clues, sw);
    }
    log_p
}

/// Log-likelihood contribution of a single opponent's hand: received-pass
/// inversion (if they sent us cards), play-history clues, and the live
/// moon-shooter term. Summing this over the opponents is exactly
/// [`compute_log_likelihood_unclamped`], which is what makes the local
/// delta-LL in [`MhChain`] exact.
#[inline]
fn per_opp_log_likelihood(
    view: &PlayerView,
    opp: usize,
    hand: CardSet,
    clues: &PlayClues,
    sw: &SearchWeights,
) -> f64 {
    let mut log_p = 0.0f64;
    if view.received_from == Some(opp) && !view.received.is_empty() {
        log_p += pass_log_likelihood(view, opp, hand, clues, sw);
    }
    log_p += play_log_likelihood(view, opp, hand, clues, sw);
    // Live moon-shooter posterior: boost worlds where the candidate holds
    // top hearts / Q♠.
    if clues.live_moon_cand == Some(opp) {
        let top_h = (hand.suit_bits(Suit::Hearts) >> 10).count_ones(); // Q♥, K♥, A♥
        log_p += (top_h as f64) * sw.moon_top_h_bonus;
        if hand.has_qs() {
            log_p += sw.moon_qs_bonus;
        }
    }
    log_p
}

/// Received-pass full Bayesian inversion for one sender. `sender_hand` is
/// the sender's candidate remaining hand; the sender's full hand also
/// includes the cards they already played (`view.played_by[sender]`).
fn pass_log_likelihood(
    view: &PlayerView,
    sender: usize,
    sender_hand: CardSet,
    clues: &PlayClues,
    sw: &SearchWeights,
) -> f64 {
    let mut log_p = 0.0f64;
    let sender_full = sender_hand.union(view.played_by[sender]);

    // 1a. Sender passed 2+ cards of a non-heart suit -> likely void or short in that suit
    for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades] {
        let rec_len = view.received.suit_len(suit);
        if rec_len >= 2 {
            let s_len = sender_full.suit_len(suit);
            if s_len == 0 {
                log_p += sw.pass_void_bonus * (rec_len as f64 - 1.0);
            } else if s_len == 1 {
                log_p += sw.pass_short_bonus;
            } else if s_len >= 4 {
                log_p -= sw.pass_long_pen;
            }
        }
    }

    // 1a2. Singleton high pass (rec_len == 1, e.g. a bare A♦ or K♣): a
    // sender who passes a lone J/Q/K/A of a suit is also likely void or
    // short in that suit, at half the 2+-card strength. Low singleton
    // passes (e.g. 2♣) carry no such signal. Hearts use the same 0.85
    // scaling as the 2+-heart rule below.
    for suit in Suit::ALL {
        if view.received.suit_len(suit) == 1 {
            if let Some(hi_c) = view.received.highest_in_suit(suit) {
                if hi_c.rank_u8() >= 9 {
                    let scale = if suit == Suit::Hearts { 0.85 } else { 1.0 };
                    let s_len = sender_full.suit_len(suit);
                    if s_len == 0 {
                        log_p += sw.pass_void_bonus * scale * 0.5;
                    } else if s_len == 1 {
                        log_p += sw.pass_short_bonus * scale * 0.5;
                    } else if s_len >= 4 {
                        log_p -= sw.pass_long_pen * scale * 0.5;
                    }
                }
            }
        }
    }

    // 1b. Sender passed 2+ Hearts -> boost sender holding <= 1 heart
    let rec_hearts = view.received.suit_len(Suit::Hearts);
    if rec_hearts >= 2 {
        let s_h = sender_full.suit_len(Suit::Hearts);
        if s_h == 0 {
            log_p += sw.pass_void_bonus * 0.85;
        } else if s_h == 1 {
            log_p += sw.pass_short_bonus;
        } else if s_h >= 4 {
            log_p -= sw.pass_long_pen * 0.65;
        }
    }

    // 1c. Sender passed Q♠ -> boost <= 2 low spades, penalize >= 4 low spades
    let low_spades = (sender_full.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
    if view.received.has_qs() {
        if low_spades <= 2 {
            log_p += sw.pass_qs_low_spades;
        } else if low_spades >= 4 {
            log_p -= sw.pass_qs_low_spades * 1.25;
        }
    } else if view.received.contains(Card::ACE_SPADES) || view.received.contains(Card::KING_SPADES)
    {
        // 1d. Sender passed A♠/K♠ WITHOUT Q♠ -> unlikely they kept Q♠, likely short in low spades
        if sender_full.has_qs() {
            log_p -= sw.pass_ak_spade_no_qs_pen;
        }
        if low_spades <= 2 {
            log_p += sw.pass_qs_low_spades * 0.75;
        } else if low_spades >= 4 {
            log_p -= sw.pass_qs_low_spades * 1.10;
        }
    }

    // 1e. Sender passed high off-suit (J/Q/K/A of ♣/♦/♥) -> penalize
    // strictly higher unseen cards the sender still holds. Hearts are
    // included: passing a high heart while keeping a higher heart is the
    // same inverted signal as in clubs/diamonds. (Spades stay excluded:
    // Q♠/A♠/K♠ passes are handled by 1c/1d.) Rank A needs no special
    // handling -- nothing is strictly above it, so its penalty is 0.
    for suit in [Suit::Clubs, Suit::Diamonds, Suit::Hearts] {
        if let Some(hi_c) = view.received.highest_in_suit(suit) {
            let r = hi_c.rank_u8();
            if (9..=12).contains(&r) {
                let higher = sender_hand.count_above(suit, r);
                if higher > 0 {
                    log_p -= sw.pass_high_offsuit_above_pen * (higher as f64);
                }
            }
        }
    }

    // 1f. Smooth moon-pass tell (3 low non-penalty non-AK♠ cards, sum_rank <= 15)
    if clues.sender_low_moon_pass {
        let high_hearts = (sender_full.suit_bits(Suit::Hearts) >> 9).count_ones(); // J♥..A♥
        log_p += (high_hearts as f64) * sw.pass_low_moon_hearts_bonus;
        if sender_full.has_qs() {
            log_p += sw.pass_low_moon_hearts_bonus * 0.75;
        }
    }
    log_p
}

/// O(52) play-history Bayesian likelihoods for a single opponent's hand.
fn play_log_likelihood(
    view: &PlayerView,
    opp: usize,
    h: CardSet,
    clues: &PlayClues,
    sw: &SearchWeights,
) -> f64 {
    let mut log_p = 0.0f64;
    let has_qs = h.has_qs();
    let qs_out = view.qs_still_out();

    if qs_out {
        if has_qs {
            if clues.ducked_under_ak_spade[opp] && clues.live_moon_cand != Some(opp) {
                log_p -= sw.duck_under_ak_pen;
            }
            if clues.led_low_spade_qs_out[opp] {
                log_p -= sw.led_low_spade_pen;
            }
            if clues.played_ak_spade_early[opp] {
                log_p += sw.played_ak_early_bonus;
            }
        }

        // Negative inference from sloughs while Q♠ is unseen
        if clues.sloughed_low_spade_qs_out[opp] {
            if has_qs {
                log_p -= sw.slough_no_qs_pen * 1.10;
            }
            if h.contains(Card::ACE_SPADES) {
                log_p -= sw.slough_no_ak_pen * 1.75;
            }
            if h.contains(Card::KING_SPADES) {
                log_p -= sw.slough_no_ak_pen * 1.75;
            }
        } else if clues.sloughed_non_penalty_qs_out[opp] {
            if has_qs {
                log_p -= sw.slough_no_qs_pen;
            }
            if h.contains(Card::ACE_SPADES) {
                log_p -= sw.slough_no_ak_pen;
            }
            if h.contains(Card::KING_SPADES) {
                log_p -= sw.slough_no_ak_pen;
            }
            let high_hearts = (h.suit_bits(Suit::Hearts) >> 9).count_ones();
            if high_hearts > 0 {
                log_p -= sw.slough_higher_pen * 0.65 * (high_hearts as f64);
            }
        } else if clues.sloughed_heart_qs_out[opp] && has_qs {
            log_p -= sw.slough_no_qs_pen * 0.90;
        }

        // 4th-seat clean spade duck while Q♠ out -> unlikely to hold A♠ or K♠
        if clues.ducked_4th_clean_spade_qs_out[opp] {
            if h.contains(Card::ACE_SPADES) {
                log_p -= sw.free_shed_4th_ak_pen;
            }
            if h.contains(Card::KING_SPADES) {
                log_p -= sw.free_shed_4th_ak_pen;
            }
        }
    }

    // Bitboard rank-ordering likelihoods across all 4 suits (O(4) popcounts!)
    for s_idx in 0..4usize {
        let suit = Suit::from_u8(s_idx as u8);
        let sbits = h.suit_bits(suit);
        if sbits == 0 {
            continue;
        }
        let na = clues.no_above_mask[opp][s_idx];
        if na != 0 {
            let cnt = (sbits & na).count_ones();
            if cnt > 0 {
                log_p -= sw.slough_higher_pen * (cnt as f64);
            }
        }
        let dg = clues.duck_gap_mask[opp][s_idx];
        if dg != 0 {
            let cnt = (sbits & dg).count_ones();
            if cnt > 0 {
                log_p -= sw.duck_gap_pen * (cnt as f64);
            }
        }
        let nb = clues.no_below_mask[opp][s_idx];
        if nb != 0 {
            let cnt = (sbits & nb).count_ones();
            if cnt > 0 {
                log_p -= sw.overtake_below_pen * (cnt as f64);
            }
        }
    }
    log_p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{CompletedTrick, PassDirection, Rank};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use std::time::Instant;

    /// Fixed unseen pool for the exact-enumeration tests: Q♠ and A♠ plus
    /// two clubs and two diamonds (6 cards, 2 per opponent).
    fn pool_cards() -> [Card; 6] {
        [
            Card::QUEEN_SPADES,
            Card::ACE_SPADES,
            Card::new(Suit::Clubs, Rank::Six),
            Card::new(Suit::Clubs, Rank::Nine),
            Card::new(Suit::Diamonds, Rank::Six),
            Card::new(Suit::Diamonds, Rank::Nine),
        ]
    }

    /// Small late-endgame view: 2 cards each, disjoint voids (seat 1 void
    /// diamonds, seat 2 void clubs, seat 3 void hearts), and two completed
    /// tricks carrying play clues:
    /// - trick 0: seat 1 leads K♠, seats 2/3 duck low spades under it
    ///   (ducked-under-AK + duck-gap clues, Q♠ still unseen);
    /// - trick 1: seat 3 sloughs a non-point diamond while Q♠ is unseen
    ///   (slough clues + no-above mask for higher diamonds).
    fn exact_view() -> PlayerView {
        let hand = CardSet::EMPTY
            .with(Card::new(Suit::Hearts, Rank::Two))
            .with(Card::new(Suit::Hearts, Rank::Three));
        let mut pool = CardSet::EMPTY;
        for c in pool_cards() {
            pool.insert(c);
        }
        let played = CardSet::FULL.difference(hand.union(pool));
        let mut history = [CompletedTrick {
            leader: 0,
            winner: 0,
            points: 0,
            cards: [Card::TWO_CLUBS; 4],
        }; 13];
        history[0] = CompletedTrick {
            leader: 1,
            winner: 1,
            points: 0,
            cards: [
                Card::KING_SPADES,
                Card::new(Suit::Spades, Rank::Three),
                Card::new(Suit::Spades, Rank::Four),
                Card::new(Suit::Spades, Rank::Two),
            ],
        };
        history[1] = CompletedTrick {
            leader: 2,
            winner: 1,
            points: 0,
            cards: [
                Card::new(Suit::Clubs, Rank::Two),
                Card::new(Suit::Diamonds, Rank::Three),
                Card::new(Suit::Clubs, Rank::Three),
                Card::new(Suit::Clubs, Rank::Four),
            ],
        };
        PlayerView {
            seat: 0,
            hand,
            initial_hand: hand,
            pass_dir: PassDirection::Hold,
            passed_out: CardSet::EMPTY,
            passed_to: None,
            received: CardSet::EMPTY,
            received_from: None,
            played,
            played_by: [CardSet::EMPTY; 4],
            void_mask: [
                0,
                1 << (Suit::Diamonds as u8),
                1 << (Suit::Clubs as u8),
                1 << (Suit::Hearts as u8),
            ],
            hand_sizes: [2, 2, 2, 2],
            only_penalty_trick0: [false; 4],
            trick_idx: 2,
            trick_leader: 0,
            trick_cards: [Card::TWO_CLUBS; 4],
            trick_len: 0,
            hearts_broken: false,
            hand_points: [0; 4],
            match_scores: [0; 4],
            target_score: 100,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            objective: crate::core::rules::MatchObjective::WinnerTakeAll,
            history,
            history_len: 2,
        }
    }

    #[test]
    fn conflicting_pass_and_reconnect_voids_cannot_produce_a_world() {
        let mut v = exact_view();
        v.passed_to = Some(1);
        v.passed_out = CardSet::from_card(pool_cards()[4]); // Diamond, seat 1 is void.
        let weights = SearchWeights::default();
        let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
        assert!(
            prepare_sampler(&v, &weights)
                .draw_independent(&mut rng)
                .is_none()
        );
        v.trick_idx = 11;
        v.history_len = 0;
        v.played = CardSet::EMPTY;
        v.passed_out.insert(Card::QUEEN_SPADES);
        assert_eq!(v.known_qs_holder(), None);
        v.void_mask[1] = 15;
        assert!(sample_worlds(&v, 2, &mut rng).is_empty());
        v.void_mask[1] = 0;
        let worlds = sample_worlds(&v, 32, &mut rng);
        assert!(!worlds.is_empty());
        let mut a = worlds[0];
        a.weight = 1.0;
        let mut b = a;
        b.hands[3] = CardSet::EMPTY;
        let unique = deduplicate_worlds(vec![a, b, a]);
        assert_eq!(unique.len(), 2, "identical fourth hands must be grouped on reconnect");
        assert_eq!(unique.iter().find(|w| w.hands == a.hands).unwrap().weight, 2.0);
        for w in worlds {
            assert!(w.hands.iter().all(|h| !h.contains(Card::TWO_CLUBS)));
            assert!(!w.hands[2].contains(pool_cards()[4]) && !w.hands[3].contains(pool_cards()[4]));
        }
    }

    /// Per-opponent allowed masks over the pool, replicating the sampler's
    /// hard-constraint construction (voids only; no trick-0 restriction).
    fn allowed_for(view: &PlayerView, pool: &[Card; 6]) -> [u64; 3] {
        let opps = [1usize, 2, 3];
        let mut allowed = [0u64; 3];
        for (idx, &opp) in opps.iter().enumerate() {
            let mut mask = 0u64;
            for &c in pool {
                let mut ok = true;
                for suit in Suit::ALL {
                    if c.suit() == suit && view.is_void(opp, suit) {
                        ok = false;
                    }
                }
                if ok {
                    mask |= c.bit();
                }
            }
            allowed[idx] = mask;
        }
        allowed
    }

    #[test]
    fn log_likelihood_is_unclamped_below_old_plateau() {
        let view = exact_view();
        let clues = PlayClues::extract(&view);
        let mut sw = SearchWeights::default();
        // Amplify clue weights so a multiply-violating deal lands far below
        // the old -6.0 clamp.
        sw.duck_under_ak_pen = 5.0;
        sw.slough_no_qs_pen = 5.0;
        sw.slough_higher_pen = 5.0;
        sw.duck_gap_pen = 5.0;

        // Worst deal: seat 2 (ducked under K♠) holds Q♠, seat 3 (sloughed
        // 3♦) holds 9♦ above the sloughed card.
        let mut worst = [CardSet::EMPTY; 4];
        worst[0] = view.hand;
        worst[1] = CardSet::EMPTY
            .with(Card::ACE_SPADES)
            .with(Card::new(Suit::Clubs, Rank::Six));
        worst[2] = CardSet::EMPTY
            .with(Card::QUEEN_SPADES)
            .with(Card::new(Suit::Diamonds, Rank::Six));
        worst[3] = CardSet::EMPTY
            .with(Card::new(Suit::Diamonds, Rank::Nine))
            .with(Card::new(Suit::Clubs, Rank::Nine));

        let mut best = worst;
        best[2] = CardSet::EMPTY
            .with(Card::ACE_SPADES)
            .with(Card::new(Suit::Diamonds, Rank::Six));
        best[1] = CardSet::EMPTY
            .with(Card::QUEEN_SPADES)
            .with(Card::new(Suit::Clubs, Rank::Six));

        let ll_worst = compute_log_likelihood_unclamped(&view, &worst, &clues, &sw);
        let ll_best = compute_log_likelihood_unclamped(&view, &best, &clues, &sw);
        assert!(
            ll_worst < -6.0,
            "unclamped LL should reach below the old -6.0 plateau, got {ll_worst}"
        );
        assert!(
            (ll_best - ll_worst).abs() > 1.0,
            "LL difference between violating and clean deals must not collapse to 0 (best={ll_best}, worst={ll_worst})"
        );
        // The kept name is the same unclamped function.
        assert_eq!(compute_log_likelihood(&view, &worst, &clues, &sw), ll_worst);
        // The per-opponent decomposition used for delta-LL sums exactly to
        // the full unclamped LL.
        let mut sum = 0.0;
        for opp in 1..4usize {
            sum += per_opp_log_likelihood(&view, opp, worst[opp], &clues, &sw);
        }
        assert!(
            (sum - ll_worst).abs() < 1e-12,
            "per-opponent sum {sum} must equal full LL {ll_worst}"
        );
    }

    #[test]
    fn exact_enumeration_matches_mh_posterior() {
        let view = exact_view();
        let pool = pool_cards();
        let allowed = allowed_for(&view, &pool);
        let clues = PlayClues::extract(&view);
        let sw = SearchWeights::default();

        // --- Exact ground truth: enumerate every feasible deal. ---
        let mut deals: Vec<([CardSet; 4], f64)> = Vec::new();
        for i in 0..6 {
            for j in (i + 1)..6 {
                let a = [pool[i], pool[j]];
                if a.iter().any(|c| (allowed[0] & c.bit()) == 0) {
                    continue;
                }
                let rem1: Vec<Card> = pool
                    .iter()
                    .copied()
                    .filter(|c| *c != a[0] && *c != a[1])
                    .collect();
                for k in 0..4 {
                    for l in (k + 1)..4 {
                        let b = [rem1[k], rem1[l]];
                        if b.iter().any(|c| (allowed[1] & c.bit()) == 0) {
                            continue;
                        }
                        let mut c_cards = rem1.clone();
                        c_cards.remove(l);
                        c_cards.remove(k);
                        if c_cards.iter().any(|c| (allowed[2] & c.bit()) == 0) {
                            continue;
                        }
                        let mut hands = [CardSet::EMPTY; 4];
                        hands[0] = view.hand;
                        for c in a {
                            hands[1].insert(c);
                        }
                        for c in b {
                            hands[2].insert(c);
                        }
                        for c in c_cards {
                            hands[3].insert(c);
                        }
                        let ll = compute_log_likelihood_unclamped(&view, &hands, &clues, &sw);
                        deals.push((hands, ll));
                    }
                }
            }
        }
        assert!(
            deals.len() >= 8,
            "expected >=8 feasible deals, got {}",
            deals.len()
        );
        let max_ll = deals
            .iter()
            .map(|(_, ll)| *ll)
            .fold(f64::NEG_INFINITY, f64::max);
        let total_w: f64 = deals.iter().map(|(_, ll)| (ll - max_ll).exp()).sum();
        // Exact marginals: ownership[opp][card], and Q♠ holder probabilities.
        let mut exact_card = [[0.0f64; 6]; 3];
        let mut exact_qs = [0.0f64; 3];
        for (hands, ll) in &deals {
            let w = (ll - max_ll).exp() / total_w;
            for idx in 0..3 {
                let opp = 1 + idx;
                if hands[opp].has_qs() {
                    exact_qs[idx] += w;
                }
                for (ci, &c) in pool.iter().enumerate() {
                    if hands[opp].contains(c) {
                        exact_card[idx][ci] += w;
                    }
                }
            }
        }

        // --- Empirical MH posterior from the public sampler. ---
        let start = Instant::now();
        let mut rng = SmallRng::seed_from_u64(4242);
        let worlds = sample_worlds_with_weights(&view, 6000, &sw, &mut rng);
        let elapsed = start.elapsed();
        let start240 = Instant::now();
        let mut rng240 = SmallRng::seed_from_u64(7);
        let worlds240 = sample_worlds_with_weights(&view, 240, &sw, &mut rng240);
        let elapsed240 = start240.elapsed();
        eprintln!(
            "sampler latency: 6000 worlds in {elapsed:?}, 240 worlds in {elapsed240:?} ({} exact deals)",
            deals.len()
        );
        assert_eq!(worlds.len(), 6000);
        assert_eq!(worlds240.len(), 240);
        assert!(
            elapsed240.as_secs() < 5,
            "240-world latency regressed: {elapsed240:?}"
        );

        // Hard constraints on every emitted world.
        for w in &worlds {
            assert_eq!(w.hands[0], view.hand);
            for idx in 0..3 {
                let opp = 1 + idx;
                assert_eq!(w.hands[opp].len(), 2, "hand size for seat {opp}");
                for c in w.hands[opp].iter() {
                    assert!(
                        (allowed[idx] & c.bit()) != 0,
                        "card {c} in void-forbidden hand of seat {opp}"
                    );
                }
            }
        }

        let total_emp: f64 = worlds.iter().map(|w| w.weight).sum();
        let mut emp_card = [[0.0f64; 6]; 3];
        let mut emp_qs = [0.0f64; 3];
        for w in &worlds {
            let p = w.weight / total_emp;
            for idx in 0..3 {
                let opp = 1 + idx;
                if w.hands[opp].has_qs() {
                    emp_qs[idx] += p;
                }
                for (ci, &c) in pool.iter().enumerate() {
                    if w.hands[opp].contains(c) {
                        emp_card[idx][ci] += p;
                    }
                }
            }
        }

        // Tight total-variation / L1 agreement with exact exp(LL) truth.
        let qs_tv = 0.5
            * (0..3)
                .map(|idx| (emp_qs[idx] - exact_qs[idx]).abs())
                .sum::<f64>();
        let mut card_l1 = 0.0;
        let mut card_max = 0.0f64;
        for idx in 0..3 {
            for ci in 0..6 {
                let d = (emp_card[idx][ci] - exact_card[idx][ci]).abs();
                card_l1 += d;
                card_max = card_max.max(d);
            }
        }
        eprintln!(
            "exact-vs-MH: Qs TV={qs_tv:.4} exact_qs={exact_qs:?} emp_qs={emp_qs:?} card L1={card_l1:.4} max card err={card_max:.4}"
        );
        assert!(
            qs_tv < 0.08,
            "Q♠ placement TV {qs_tv} too large (exact {exact_qs:?} vs emp {emp_qs:?})"
        );
        assert!(
            card_l1 < 0.75 && card_max < 0.08,
            "per-card marginal L1 {card_l1} / max {card_max} too large"
        );
    }

    #[test]
    fn three_cycle_is_ergodic_where_pair_swaps_are_frozen() {
        // Disjoint voids: opp0 void clubs, opp1 void diamonds, opp2 void
        // spades. State (Q♠, 2♣, 2♦) has NO feasible 2-card swap: each
        // pairwise exchange sends a card into a void suit. The 3-cycle
        // (Q♠->opp1, 2♣->opp2, 2♦->opp0) is feasible, so only a chain with
        // 3-cycle proposals can leave this state.
        let hand = CardSet::EMPTY
            .with(Card::new(Suit::Hearts, Rank::Two))
            .with(Card::new(Suit::Hearts, Rank::Three));
        let view = PlayerView {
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
            void_mask: [
                0,
                1 << (Suit::Clubs as u8),
                1 << (Suit::Diamonds as u8),
                1 << (Suit::Spades as u8),
            ],
            hand_sizes: [2, 1, 1, 1],
            only_penalty_trick0: [false; 4],
            trick_idx: 2,
            trick_leader: 0,
            trick_cards: [Card::TWO_CLUBS; 4],
            trick_len: 0,
            hearts_broken: false,
            hand_points: [0; 4],
            match_scores: [0; 4],
            target_score: 100,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            objective: crate::core::rules::MatchObjective::WinnerTakeAll,
            history: [CompletedTrick {
                leader: 0,
                winner: 0,
                points: 0,
                cards: [Card::TWO_CLUBS; 4],
            }; 13],
            history_len: 0,
        };
        let opps = [1usize, 2, 3];
        let qs = Card::QUEEN_SPADES;
        let c2 = Card::new(Suit::Clubs, Rank::Two);
        let d2 = Card::new(Suit::Diamonds, Rank::Two);
        let mut allowed = [0u64; 3];
        for idx in 0..3 {
            let mut mask = (qs.bit() | c2.bit() | d2.bit())
                & !(CardSet::FULL
                    .suit_mask([Suit::Clubs, Suit::Diamonds, Suit::Spades][idx])
                    .0);
            // The line above removes the whole suit; intersect back to the
            // three pool cards actually allowed for this opponent.
            mask &= qs.bit() | c2.bit() | d2.bit();
            allowed[idx] = mask;
        }
        // Sanity: every pairwise swap candidate set is empty in this state.
        let unlocked0 = [qs.bit(), c2.bit(), d2.bit()];
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            assert!(
                (unlocked0[a] & allowed[b]) == 0 || (unlocked0[b] & allowed[a]) == 0,
                "pair ({a},{b}) should be swap-frozen"
            );
        }

        let mut hands = [CardSet::EMPTY; 4];
        hands[0] = hand;
        hands[1] = CardSet::from_card(qs);
        hands[2] = CardSet::from_card(c2);
        hands[3] = CardSet::from_card(d2);
        let rotated = {
            let mut r = hands;
            r[1] = CardSet::from_card(d2);
            r[2] = CardSet::from_card(qs);
            r[3] = CardSet::from_card(c2);
            r
        };

        let clues = PlayClues::extract(&view);
        let sw = SearchWeights::from_vec(&[0.0; 21]);
        let locked = [0u64; 3];
        let mut chain = MhChain::new(&view, hands, &opps, &locked, &clues, &sw);
        let mut rng = SmallRng::seed_from_u64(99);
        let mut seen_original = 0usize;
        let mut seen_rotated = 0usize;
        for _ in 0..600 {
            chain.step(&view, &opps, &locked, &allowed, &clues, &sw, &mut rng);
            if chain.hands == hands {
                seen_original += 1;
            } else if chain.hands == rotated {
                seen_rotated += 1;
            } else {
                panic!("chain left the feasible 2-state set: {:?}", chain.hands);
            }
        }
        assert!(
            seen_rotated > 0,
            "3-cycle proposals never moved the pair-swap-frozen state"
        );
        assert!(
            seen_original > 0,
            "chain never returned to the original state (not ergodic)"
        );
    }
}
