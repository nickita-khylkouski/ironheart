use crate::core::card::{Card, CardSet, Suit, HEARTS_BITS, POINTS_BITS};

/// Exact CardGames.io Hearts legal-move generator (zero allocations).
///
/// CardGames.io rules enforced:
/// - Trick 0, seat 0: MUST lead 2♣.
/// - Following suit: MUST follow `lead_suit` if holding any card of `lead_suit`.
/// - Trick 0 off-suit: CANNOT play Hearts or Q♠ unless the hand contains ONLY penalty cards.
/// - Leading after trick 0: CANNOT lead Hearts unless `hearts_broken` is true OR hand is all Hearts.
/// - Q♠ MAY be played on any trick > 0 (even led before hearts are broken) and does NOT break hearts.
#[inline(always)]
pub fn legal_moves(
    hand: CardSet,
    lead_suit: Option<Suit>,
    trick_idx: u8,
    hearts_broken: bool,
) -> CardSet {
    debug_assert!(!hand.is_empty());

    match lead_suit {
        None => {
            if trick_idx == 0 {
                debug_assert!(hand.contains(Card::TWO_CLUBS));
                return CardSet::from_card(Card::TWO_CLUBS);
            }
            if hearts_broken {
                hand
            } else {
                let non_hearts = CardSet(hand.0 & !HEARTS_BITS);
                if non_hearts.is_empty() {
                    hand
                } else {
                    non_hearts
                }
            }
        }
        Some(suit) => {
            let follow = hand.suit_mask(suit);
            if !follow.is_empty() {
                return follow;
            }
            if trick_idx == 0 {
                let non_pts = CardSet(hand.0 & !POINTS_BITS);
                if non_pts.is_empty() {
                    hand
                } else {
                    non_pts
                }
            } else {
                hand
            }
        }
    }
}

/// Evaluate the winner and penalty points of a completed 4-card trick.
/// `leader` is the seat index (0..4) who led `cards[0]`.
#[inline(always)]
pub fn resolve_trick(leader: usize, cards: [Card; 4]) -> (usize, u8) {
    let lead_suit = cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_rank = cards[0].rank_u8();
    let mut pts = cards[0].points();

    let mut i = 1usize;
    while i < 4 {
        let c = cards[i];
        pts += c.points();
        if c.suit() == lead_suit && c.rank_u8() > best_rank {
            best_rank = c.rank_u8();
            best_offset = i;
        }
        i += 1;
    }

    ((leader + best_offset) & 3, pts)
}

/// Apply Shooting the Moon rule to raw hand points (CardGames.io exact rule:
/// shooter gets 0, all 3 opponents get +26).
#[inline(always)]
pub fn score_hand(raw_points: [u8; 4]) -> ([u8; 4], Option<usize>) {
    let mut i = 0;
    while i < 4 {
        if raw_points[i] == 26 {
            let mut out = [26u8; 4];
            out[i] = 0;
            return (out, Some(i));
        }
        i += 1;
    }
    (raw_points, None)
}

/// CardGames.io match termination:
/// Game finishes when >= 1 player reaches >= 100 AND there is a unique lowest score.
/// Returns `Some(winner_seat)` if finished, else `None`.
#[inline(always)]
pub fn match_winner(scores: [u16; 4], target_score: u16) -> Option<usize> {
    let mut max_s = 0u16;
    let mut min_s = u16::MAX;
    let mut min_seat = 0usize;
    let mut min_count = 0u8;

    let mut i = 0;
    while i < 4 {
        let s = scores[i];
        if s > max_s {
            max_s = s;
        }
        if s < min_s {
            min_s = s;
            min_seat = i;
            min_count = 1;
        } else if s == min_s {
            min_count += 1;
        }
        i += 1;
    }

    if max_s >= target_score && min_count == 1 {
        Some(min_seat)
    } else {
        None
    }
}
