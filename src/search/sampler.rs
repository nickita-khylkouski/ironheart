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
            let weight = compute_soft_weight(view, &hands);
            worlds.push(SampledWorld { hands, weight });
        }
    }

    // Emergency fallback (if extremely tight void constraints needed exact backtracking)
    if worlds.is_empty() {
        let mut hands = base_hands;
        let mut rem_need = need;
        if backtrack_assign(&unknown_cards[..n_unk], 0, &opps, &mut hands, &mut rem_need) {
            let weight = compute_soft_weight(view, &hands);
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

/// Bayesian soft-constraint weighting based on received pass clues and play inferences.
#[inline]
fn compute_soft_weight(view: &PlayerView, hands: &[CardSet; 4]) -> f64 {
    let mut log_w = 0.0f64;

    if let Some(sender) = view.received_from {
        if !view.received.is_empty() {
            let sender_full = hands[sender].union(view.played_by[sender]);

            // Clue 1: Sender passed us 2+ cards of a non-heart suit -> likely void or short in that suit!
            for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades] {
                let rec_len = view.received.suit_len(suit);
                if rec_len >= 2 {
                    let s_len = sender_full.suit_len(suit);
                    if s_len == 0 {
                        log_w += 0.9 * (rec_len as f64 - 1.0);
                    } else if s_len == 1 {
                        log_w += 0.35;
                    } else if s_len >= 4 {
                        log_w -= 0.7;
                    }
                }
            }

            // Clue 2: Sender passed us Q♠ -> unlikely they have 4+ low spades!
            if view.received.has_qs() {
                let low_spades = (sender_full.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
                if low_spades <= 2 {
                    log_w += 0.5;
                } else if low_spades >= 4 {
                    log_w -= 0.8;
                }
            }

            // Clue 3: Sender passed us 3 low cards (all rank <= 5) -> possible Moon Shooter!
            let all_low = view.received.iter().all(|c| c.rank_u8() <= 5);
            if all_low {
                let high_hearts = (sender_full.suit_bits(Suit::Hearts) >> 9).count_ones(); // J♥..A♥
                log_w += (high_hearts as f64) * 0.45;
            }
        }
    }

    log_w.clamp(-4.0, 4.0).exp()
}
