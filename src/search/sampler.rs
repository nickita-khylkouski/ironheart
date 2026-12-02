use crate::core::{Card, CardSet, PlayerView, Suit, POINTS_BITS};
use rand::Rng;

/// A single belief-consistent determinization of all 4 hands with its Bayesian soft weight.
#[derive(Copy, Clone, Debug)]
pub struct SampledWorld {
    pub hands: [CardSet; 4],
    pub weight: f64,
}

/// Fast constrained belief sampler for imperfect-information Hearts.
///
/// Enforces 100% of HARD constraints:
/// 1. Exact hand for `view.seat`
/// 2. Exact remaining hand sizes for all 3 opponents
/// 3. Exact remaining passed cards locked into `view.passed_to`
/// 4. Observed suit voids (`view.void_mask`)
/// 5. Trick-0 only-penalty-card constraint (`view.only_penalty_trick0`)
///
/// Applies Bayesian SOFT constraint weighting:
/// - Received pass clues (if sender passed us 2-3 cards of a suit, boost weight if sender is void/short in that suit;
///   if sender passed us Q♠/A♠/K♠, boost weight if sender has few spades; if sender passed 3 low cards, boost weight on high cards).
/// - Play-signal clues (if opponent led spades early while Q♠ out, mild boost on holding < Q♠).
pub fn sample_worlds<R: Rng + ?Sized>(
    view: &PlayerView,
    num_worlds: usize,
    rng: &mut R,
) -> Vec<SampledWorld> {
    let my = view.seat;
    let opps: [usize; 3] = [(my + 1) & 3, (my + 2) & 3, (my + 3) & 3];

    // Base hands: own hand + locked remaining passed cards
    let mut base_hands = [CardSet::EMPTY; 4];
    base_hands[my] = view.hand;

    let mut locked_mask = view.hand.union(view.played);
    if let Some(to) = view.passed_to {
        let rem_passed = view.known_passed_remaining();
        // Guard against impossible hand size if called in custom advisor state
        if rem_passed.len() as u8 <= view.hand_sizes[to] {
            base_hands[to] = rem_passed;
            locked_mask = locked_mask.union(rem_passed);
        }
    }

    let pool = CardSet::FULL.difference(locked_mask);
    let mut need = [0u8; 3];
    for (idx, &opp) in opps.iter().enumerate() {
        need[idx] = view.hand_sizes[opp].saturating_sub(base_hands[opp].len() as u8);
    }

    // Build array of unknown cards with their allowed opponent bitmask (3 bits: bit 0..3 -> opps[0..3])
    let mut unknown_cards = [(Card::TWO_CLUBS, 0u8); 39];
    let mut n_unk = 0usize;
    for c in pool.iter() {
        let mut allowed = 0u8;
        let suit = c.suit();
        for (idx, &opp) in opps.iter().enumerate() {
            if need[idx] == 0 {
                continue;
            }
            if view.is_void(opp, suit) {
                continue;
            }
            if view.only_penalty_trick0[opp] && (c.bit() & POINTS_BITS) == 0 {
                continue;
            }
            allowed |= 1u8 << idx;
        }
        // Fallback in case inconsistent external advisor input left 0 allowed
        if allowed == 0 {
            for idx in 0..3 {
                if need[idx] > 0 {
                    allowed |= 1u8 << idx;
                }
            }
        }
        unknown_cards[n_unk] = (c, allowed);
        n_unk += 1;
    }

    // Sort cards by most constrained first (1 allowed -> 2 allowed -> 3 allowed)
    unknown_cards[..n_unk].sort_unstable_by_key(|&(_, mask)| mask.count_ones());

    let mut worlds = Vec::with_capacity(num_worlds);
    let max_attempts = num_worlds * 12 + 32;
    let mut attempts = 0usize;

    // Partition boundaries for shuffling within equal constraint classes
    let mut c1_end = 0;
    while c1_end < n_unk && unknown_cards[c1_end].1.count_ones() == 1 {
        c1_end += 1;
    }
    let mut c2_end = c1_end;
    while c2_end < n_unk && unknown_cards[c2_end].1.count_ones() == 2 {
        c2_end += 1;
    }

    let clues = PlayClues::extract(view);

    while worlds.len() < num_worlds && attempts < max_attempts {
        attempts += 1;
        // Shuffle within each constraint tier (2-allowed and 3-allowed)
        shuffle_slice(&mut unknown_cards[c1_end..c2_end], rng);
        shuffle_slice(&mut unknown_cards[c2_end..n_unk], rng);

        let mut hands = base_hands;
        let mut rem_need = need;
        let mut ok = true;

        for i in 0..n_unk {
            let (card, mask) = unknown_cards[i];
            // Pick among allowed opponents that still need cards, weighted by remaining need!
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
            let weight = compute_soft_weight(view, &hands, &clues);
            worlds.push(SampledWorld { hands, weight });
        }
    }

    // Emergency fallback (if extremely tight void constraints needed exact backtracking)
    if worlds.is_empty() {
        let mut hands = base_hands;
        let mut rem_need = need;
        if backtrack_assign(&unknown_cards[..n_unk], 0, &opps, &mut hands, &mut rem_need) {
            let weight = compute_soft_weight(view, &hands, &clues);
            worlds.push(SampledWorld { hands, weight });
        } else {
            // Unconstrained fallback (only possible on corrupted manual input)
            let mut hands = base_hands;
            let mut rem_need = need;
            for i in 0..n_unk {
                let (card, _) = unknown_cards[i];
                for idx in 0..3 {
                    if rem_need[idx] > 0 {
                        hands[opps[idx]].insert(card);
                        rem_need[idx] -= 1;
                        break;
                    }
                }
            }
            worlds.push(SampledWorld { hands, weight: 1.0 });
        }
    }

    worlds
}

/// Precomputed O(52) Bayesian play-history clues extracted ONCE per `sample_worlds` call.
struct PlayClues {
    /// Opponent led a spade < Q♠ while Q♠ was still unseen -> unlikely to hold Q♠.
    led_low_spade_qs_out: [bool; 4],
    /// Opponent followed a spade < Q♠ onto a trick already headed by K♠ or A♠ -> almost certainly does NOT hold Q♠!
    ducked_under_ak_spade: [bool; 4],
    /// Opponent played A♠ or K♠ in 2nd/3rd seat before Q♠ appeared -> likely holds Q♠ or no lower spades.
    played_ak_spade_early: [bool; 4],
    /// Opponent sloughed a non-point card of `suit` (stores `rank + 1`, 0 = none).
    /// Holding strictly higher cards of that suit afterward is less likely.
    sloughed_non_point_rank: [[u8; 4]; 4],
    /// Live moon candidate (opponent with >= 5 pts and sole scorer).
    live_moon_cand: Option<usize>,
}

impl PlayClues {
    fn extract(view: &PlayerView) -> Self {
        let mut c = Self {
            led_low_spade_qs_out: [false; 4],
            ducked_under_ak_spade: [false; 4],
            played_ak_spade_early: [false; 4],
            sloughed_non_point_rank: [[0u8; 4]; 4],
            live_moon_cand: view.live_moon_candidate().filter(|&s| s != view.seat && view.hand_points[s] >= 5),
        };

        let mut qs_seen = false;
        for t in 0..(view.history_len as usize) {
            let tr = &view.history[t];
            let leader = tr.leader as usize;
            let lead_suit = tr.cards[0].suit();

            if lead_suit == Suit::Spades && !qs_seen {
                let lead_card = tr.cards[0];
                if lead_card.rank_u8() < 10 {
                    c.led_low_spade_qs_out[leader] = true;
                }
            }

            let mut ak_spade_on_table = false;
            for offset in 0..4usize {
                let seat = (leader + offset) & 3;
                let card = tr.cards[offset];
                if card.is_queen_spades() {
                    qs_seen = true;
                }
                if lead_suit == Suit::Spades && card.suit() == Suit::Spades {
                    if !qs_seen && ak_spade_on_table && card.rank_u8() < 10 {
                        c.ducked_under_ak_spade[seat] = true;
                    }
                    if card.rank_u8() >= 11 {
                        if !qs_seen && (offset == 1 || offset == 2) {
                            c.played_ak_spade_early[seat] = true;
                        }
                        ak_spade_on_table = true;
                    }
                } else if offset > 0 && card.suit() != lead_suit && !card.is_penalty() {
                    let s_idx = card.suit() as usize;
                    let r1 = card.rank_u8() + 1;
                    if r1 > c.sloughed_non_point_rank[seat][s_idx] {
                        c.sloughed_non_point_rank[seat][s_idx] = r1;
                    }
                }
            }
        }

        // Also inspect cards already played in the CURRENT in-progress trick!
        if view.trick_len > 0 {
            let leader = view.trick_leader;
            let lead_suit = view.trick_cards[0].suit();
            if lead_suit == Suit::Spades && !qs_seen && view.trick_cards[0].rank_u8() < 10 {
                c.led_low_spade_qs_out[leader] = true;
            }
            let mut ak_spade_on_table = false;
            for offset in 0..(view.trick_len as usize) {
                let seat = (leader + offset) & 3;
                let card = view.trick_cards[offset];
                if card.is_queen_spades() {
                    qs_seen = true;
                }
                if lead_suit == Suit::Spades && card.suit() == Suit::Spades {
                    if !qs_seen && ak_spade_on_table && card.rank_u8() < 10 {
                        c.ducked_under_ak_spade[seat] = true;
                    }
                    if card.rank_u8() >= 11 {
                        if !qs_seen && (offset == 1 || offset == 2) {
                            c.played_ak_spade_early[seat] = true;
                        }
                        ak_spade_on_table = true;
                    }
                } else if offset > 0 && card.suit() != lead_suit && !card.is_penalty() {
                    let s_idx = card.suit() as usize;
                    let r1 = card.rank_u8() + 1;
                    if r1 > c.sloughed_non_point_rank[seat][s_idx] {
                        c.sloughed_non_point_rank[seat][s_idx] = r1;
                    }
                }
            }
        }

        c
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

fn backtrack_assign(
    cards: &[(Card, u8)],
    pos: usize,
    opps: &[usize; 3],
    hands: &mut [CardSet; 4],
    rem_need: &mut [u8; 3],
) -> bool {
    if pos == cards.len() {
        return true;
    }
    let (card, mask) = cards[pos];
    for idx in 0..3 {
        if ((mask >> idx) & 1) != 0 && rem_need[idx] > 0 {
            hands[opps[idx]].insert(card);
            rem_need[idx] -= 1;
            if backtrack_assign(cards, pos + 1, opps, hands, rem_need) {
                return true;
            }
            rem_need[idx] += 1;
            hands[opps[idx]].remove(card);
        }
    }
    false
}

/// Tempered Bayesian soft-constraint weighting based on received pass clues + O(52) play history.
/// Clamped to `[-1.5, +1.5]` (weight ratio <= 20x) to prevent Effective Sample Size collapse!
#[inline]
fn compute_soft_weight(view: &PlayerView, hands: &[CardSet; 4], clues: &PlayClues) -> f64 {
    let mut log_w = 0.0f64;

    // 1. Received-pass structural clues
    if let Some(sender) = view.received_from {
        if !view.received.is_empty() {
            let sender_full = hands[sender].union(view.played_by[sender]);

            // Clue 1: Sender passed us 2+ cards of a non-heart suit -> likely void or short in that suit!
            for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades] {
                let rec_len = view.received.suit_len(suit);
                if rec_len >= 2 {
                    let s_len = sender_full.suit_len(suit);
                    if s_len == 0 {
                        log_w += 0.65 * (rec_len as f64 - 1.0);
                    } else if s_len == 1 {
                        log_w += 0.25;
                    } else if s_len >= 4 {
                        log_w -= 0.5;
                    }
                }
            }

            // Clue 2: Sender passed us Q♠ -> unlikely they have 4+ low spades!
            if view.received.has_qs() {
                let low_spades = (sender_full.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
                if low_spades <= 2 {
                    log_w += 0.35;
                } else if low_spades >= 4 {
                    log_w -= 0.6;
                }
            }

            // Clue 3: Sender passed us 3 low cards (all rank <= 5) -> possible Moon Shooter!
            let all_low = view.received.iter().all(|c| c.rank_u8() <= 5);
            if all_low {
                let high_hearts = (sender_full.suit_bits(Suit::Hearts) >> 9).count_ones(); // J♥..A♥
                log_w += (high_hearts as f64) * 0.30;
            }
        }
    }

    // 2. O(52) Play-history Bayesian likelihoods
    let qs_out = view.qs_still_out();
    for opp in 0..4usize {
        if opp == view.seat {
            continue;
        }
        let h = hands[opp];

        if qs_out && h.has_qs() {
            if clues.ducked_under_ak_spade[opp] {
                // Nobody ducks Q♠ under A♠/K♠ unless shooting the moon!
                if clues.live_moon_cand != Some(opp) {
                    log_w -= 1.35;
                }
            }
            if clues.led_low_spade_qs_out[opp] {
                log_w -= 0.75;
            }
            if clues.played_ak_spade_early[opp] {
                log_w += 0.45;
            }
        }

        // Slough inference: players shed high cards of a suit before lower cards
        for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades] {
            let sl_r1 = clues.sloughed_non_point_rank[opp][suit as usize];
            if sl_r1 > 0 {
                let sl_rank = sl_r1 - 1;
                let higher_left = h.count_above(suit, sl_rank);
                if higher_left > 0 {
                    // Don't penalize holding Q♠ or A♠/K♠ if those have special rules, just mild penalty
                    log_w -= 0.20 * (higher_left as f64);
                }
            }
        }
    }

    // 3. Live moon-shooter posterior: boost worlds where the candidate actually holds top hearts / Q♠
    if let Some(cand) = clues.live_moon_cand {
        let h = hands[cand];
        let top_h = (h.suit_bits(Suit::Hearts) >> 10).count_ones(); // Q♥, K♥, A♥
        log_w += (top_h as f64) * 0.28;
        if h.has_qs() {
            log_w += 0.30;
        }
    }

    log_w.clamp(-1.5, 1.5).exp()
}
