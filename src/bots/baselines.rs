use crate::core::{Bot, Card, CardSet, PassDirection, PlayerView, Suit};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicU64, Ordering};

/// Uniform random legal move baseline.
pub struct RandomBot {
    counter: AtomicU64,
}

impl RandomBot {
    pub fn new(seed: u64) -> Self {
        Self {
            counter: AtomicU64::new(seed),
        }
    }
}

impl Bot for RandomBot {
    fn name(&self) -> &str {
        "random"
    }

    fn choose_pass(
        &self,
        _seat: usize,
        hand: CardSet,
        _pass_dir: PassDirection,
        _match_scores: [i16; 4],
        _target_score: u16,
    ) -> [Card; 3] {
        let seed = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ hand.bits());
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        for i in 0..3 {
            let j = rng.gen_range(i..n);
            cards.swap(i, j);
        }
        [cards[0], cards[1], cards[2]]
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        let len = legal.len();
        if len == 1 {
            return legal.first().unwrap();
        }
        let seed = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut rng = SmallRng::seed_from_u64(
            seed.wrapping_mul(0x9E3779B97F4A7C15) ^ view.hand.bits() ^ view.played.bits(),
        );
        let pick = rng.gen_range(0..len);
        legal.iter().nth(pick as usize).unwrap()
    }
}

/// Simple textbook heuristic baseline (Gen 0):
/// - Passes Q♠, A♠, K♠, then highest cards.
/// - Leads lowest card.
/// - Follows with highest card under current winner if possible, else lowest card (or highest in 4th seat if 0 pts).
/// - Sloughs Q♠, then highest Heart, then highest Spade, then highest card.
pub struct GreedyBot;

impl Bot for GreedyBot {
    fn name(&self) -> &str {
        "greedy"
    }

    fn choose_pass(
        &self,
        _seat: usize,
        hand: CardSet,
        _pass_dir: PassDirection,
        _match_scores: [i16; 4],
        _target_score: u16,
    ) -> [Card; 3] {
        let mut scored = [(0i32, Card::TWO_CLUBS); 13];
        let mut n = 0;
        for c in hand.iter() {
            let s = if c.is_queen_spades() {
                1000
            } else if c == Card::ACE_SPADES {
                950
            } else if c == Card::KING_SPADES {
                900
            } else if c.is_heart() {
                300 + (c.rank_u8() as i32) * 20
            } else {
                (c.rank_u8() as i32) * 15
            };
            scored[n] = (s, c);
            n += 1;
        }
        scored[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0));
        [scored[0].1, scored[1].1, scored[2].1]
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }

        match view.lead_suit() {
            None => {
                // Lead lowest rank card available
                let mut best = legal.first().unwrap();
                for c in legal.iter() {
                    if c.rank_u8() < best.rank_u8() {
                        best = c;
                    }
                }
                best
            }
            Some(lead_suit) => {
                if legal.has_suit(lead_suit) {
                    // Following suit
                    let (_, best_rank, pts) = view.current_trick_status().unwrap();
                    if view.trick_len == 3 && pts == 0 {
                        // 4th seat clean trick: dump highest card (avoid Q♠!)
                        if lead_suit == Suit::Spades {
                            let no_qs = legal.without(Card::QUEEN_SPADES);
                            if let Some(hi) = no_qs.highest_in_suit(Suit::Spades) {
                                return hi;
                            }
                        }
                        return legal.highest_in_suit(lead_suit).unwrap();
                    }
                    // Duck with highest card below current winner
                    if let Some(duck) = legal.highest_below(lead_suit, best_rank) {
                        return duck;
                    }
                    // Forced to overtake: play lowest if 2nd/3rd seat, highest if 4th seat
                    if view.trick_len == 3 {
                        if lead_suit == Suit::Spades {
                            let no_qs = legal.without(Card::QUEEN_SPADES);
                            if let Some(hi) = no_qs.highest_in_suit(Suit::Spades) {
                                return hi;
                            }
                        }
                        legal.highest_in_suit(lead_suit).unwrap()
                    } else {
                        legal.lowest_in_suit(lead_suit).unwrap()
                    }
                } else {
                    // Void slough: Q♠ -> A♠/K♠ -> highest heart -> highest rank
                    if legal.contains(Card::QUEEN_SPADES) {
                        return Card::QUEEN_SPADES;
                    }
                    if view.qs_still_out() {
                        if legal.contains(Card::ACE_SPADES) {
                            return Card::ACE_SPADES;
                        }
                        if legal.contains(Card::KING_SPADES) {
                            return Card::KING_SPADES;
                        }
                    }
                    if let Some(hi_h) = legal.highest_in_suit(Suit::Hearts) {
                        return hi_h;
                    }
                    let mut best = legal.first().unwrap();
                    for c in legal.iter() {
                        if c.rank_u8() > best.rank_u8() {
                            best = c;
                        }
                    }
                    best
                }
            }
        }
    }
}
