use crate::core::card::{Card, CardSet, Suit, HEARTS_BITS, POINTS_BITS};
use serde::{Deserialize, Serialize};

/// Match objective: how a finished match is scored.
///
/// - `WinnerTakeAll` (CardGames.io): the unique lowest score wins outright when
///   someone reaches `target_score`; tied-lowest states continue in sudden death.
/// - `PlayOkPairwise` (PlayOK): the match ends *immediately* when anyone reaches
///   `target_score` (even on a tied-lowest score) and every seat is paid its
///   tie-adjusted pairwise rank score (see [`pairwise_payoff`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchObjective {
    #[default]
    WinnerTakeAll,
    PlayOkPairwise,
    /// PlayOK WTA shares first when the lowest scores tie at settlement.
    PlayOkSharedFirst,
}

impl MatchObjective {
    /// Canonical wire string (`"winner_take_all"` / `"playok_pairwise"`).
    #[inline(always)]
    pub fn as_str(self) -> &'static str {
        match self {
            MatchObjective::WinnerTakeAll | MatchObjective::PlayOkSharedFirst => "winner_take_all",
            MatchObjective::PlayOkPairwise => "playok_pairwise",
        }
    }

    /// Parse a wire string; unknown/empty values fall back to `WinnerTakeAll`
    /// for backward compatibility.
    #[inline(always)]
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "playok" | "playok75" | "playok75_wta" | "playok_shared_first" => Self::PlayOkSharedFirst,
            "playok_pairwise" | "playok75_pairwise" | "pairwise" => MatchObjective::PlayOkPairwise,
            _ => MatchObjective::WinnerTakeAll,
        }
    }
}

/// Whether playing this card unlocks heart leads under the table's rules.
#[inline(always)]
pub fn breaks_hearts(card: Card, qs_breaks_hearts: bool) -> bool {
    card.is_heart() || (qs_breaks_hearts && card == Card::QUEEN_SPADES)
}

/// Record what an unbroken heart lead proves about the leader's remaining cards.
pub fn record_unbroken_heart_lead(voids: &mut u8, penalty_only: &mut bool, qs_breaks_hearts: bool) {
    *voids |= (1 << Suit::Clubs as u8) | (1 << Suit::Diamonds as u8);
    if qs_breaks_hearts {
        *penalty_only = true;
    } else {
        *voids |= 1 << Suit::Spades as u8;
    }
}

/// Exact CardGames.io Hearts legal-move generator (zero allocations).
///
/// CardGames.io rules enforced:
/// - Trick 0, seat 0: MUST lead 2♣.
/// - Following suit: MUST follow `lead_suit` if holding any card of `lead_suit`.
/// - Trick 0 off-suit: CANNOT play Hearts or Q♠ unless the hand contains ONLY penalty cards.
/// - Leading after trick 0: CANNOT lead Hearts unless `hearts_broken` is true OR hand is all Hearts.
/// - Q♠ MAY be played on any trick > 0 (even led before hearts are broken) and breaks hearts when the table enables that rule.
#[inline(always)]
pub fn legal_moves(
    hand: CardSet,
    lead_suit: Option<Suit>,
    trick_idx: u8,
    hearts_broken: bool,
) -> CardSet {
    legal_moves_with_profile(hand, lead_suit, trick_idx, hearts_broken, false)
}

#[inline(always)]
pub fn legal_moves_with_profile(
    hand: CardSet,
    lead_suit: Option<Suit>,
    trick_idx: u8,
    hearts_broken: bool,
    qs_breaks_hearts: bool,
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
                if non_hearts.is_empty() || (qs_breaks_hearts && hand.0 & !POINTS_BITS == 0) {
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

/// Identify the moon shooter in `raw_hand_points`: the seat with 26, or, for an
/// already-scored `[0,26,26,26]` vector, the sole zero seat.
#[inline]
pub fn moon_shooter_of(raw_hand_points: [u8; 4]) -> Option<usize> {
    let n26 = raw_hand_points.iter().filter(|&&p| p == 26).count();
    if n26 == 1 {
        raw_hand_points.iter().position(|&p| p == 26)
    } else if n26 == 3 {
        raw_hand_points.iter().position(|&p| p == 0)
    } else {
        None
    }
}

/// Apply Shooting the Moon rule to raw hand points (CardGames.io exact rule:
/// shooter gets 0, all 3 opponents get +26).
#[inline(always)]
pub fn score_hand(raw_points: [u8; 4]) -> ([u8; 4], Option<usize>) {
    if let Some(shooter) = moon_shooter_of(raw_points) {
        let mut points = [26; 4];
        points[shooter] = 0;
        (points, Some(shooter))
    } else {
        (raw_points, None)
    }
}

/// PlayOK pairwise terminal payoff for seat `i`:
/// `U_i = (50/3) * sum_{j != i} [1 if s[i] < s[j], 0.5 if s[i] == s[j], 0 otherwise]`.
///
/// Untied ranks pay exactly `[50.0, 33.333..., 16.666..., 0.0]` and
/// `sum(U) == 100.0` for *every* score vector, ties included, so the
/// `sum(u) <= 100.0` Korf Max^n invariant is preserved automatically.
#[inline]
pub fn pairwise_payoff(scores: [i16; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let mut acc = 0.0f32;
        for j in 0..4 {
            if i == j {
                continue;
            }
            if scores[i] < scores[j] {
                acc += 1.0;
            } else if scores[i] == scores[j] {
                acc += 0.5;
            }
        }
        out[i] = (50.0 / 3.0) * acc;
    }
    out
}

/// Fraction of first place awarded to each seat on a settled WTA board.
pub fn first_place_shares<T: Ord + Copy>(scores: [T; 4]) -> [f64; 4] {
    let min = *scores.iter().min().unwrap();
    let share = 1.0 / scores.iter().filter(|&&s| s == min).count() as f64;
    scores.map(|s| if s == min { share } else { 0.0 })
}

/// Whether the match is terminal under `objective` (PlayOK: anyone at target,
/// even tied-lowest; WinnerTakeAll: anyone at target *and* a unique lowest).
#[inline(always)]
pub fn match_is_terminal(
    scores: [i16; 4],
    target_score: u16,
    objective: MatchObjective,
) -> bool {
    match objective {
        MatchObjective::PlayOkPairwise | MatchObjective::PlayOkSharedFirst => {
            let target = target_score as i32;
            target > 0 && scores.iter().any(|&s| s as i32 >= target)
        }
        MatchObjective::WinnerTakeAll => match_winner(scores, target_score).is_some(),
    }
}

/// Simulated scores saturate at i16::MAX. A larger target could never end a match.
pub(crate) fn assert_reachable_target(target: u16, objective: MatchObjective) {
    assert!(target <= i16::MAX as u16, "target must fit signed match scores");
    assert!(target > 0 || objective == MatchObjective::WinnerTakeAll, "PlayOK matches need a positive target");
}

/// CardGames.io match termination:
/// Game finishes when >= 1 player reaches >= 100 AND there is a unique lowest score.
/// Returns `Some(winner_seat)` if finished, else `None`.
#[inline(always)]
pub fn match_winner(scores: [i16; 4], target_score: u16) -> Option<usize> {
    let mut max_s = i16::MIN;
    let mut min_s = i16::MAX;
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

    if max_s as i32 >= target_score as i32 && min_count == 1 {
        Some(min_seat)
    } else {
        None
    }
}
