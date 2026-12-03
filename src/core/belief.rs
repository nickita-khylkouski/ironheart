use crate::core::card::{Card, CardSet, PassDirection, Suit, HEARTS_BITS, QS_BIT};
use crate::core::rules::{legal_moves_with_profile, MatchObjective};

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CompletedTrick {
    pub leader: u8,
    pub winner: u8,
    pub points: u8,
    pub cards: [Card; 4],
}

/// Complete, zero-allocation imperfect-information view available to `seat`.
/// Strictly contains ONLY information legally observable by `seat`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlayerView {
    pub seat: usize,
    pub hand: CardSet,
    pub initial_hand: CardSet,
    pub pass_dir: PassDirection,
    pub passed_out: CardSet,
    pub passed_to: Option<usize>,
    pub received: CardSet,
    pub received_from: Option<usize>,

    pub played: CardSet,
    pub played_by: [CardSet; 4],
    /// Bit `suit as u8` is 1 iff that player has shown void in that suit.
    pub void_mask: [u8; 4],
    pub hand_sizes: [u8; 4],
    /// Remaining cards must be penalties (opening slough or PlayOK unbroken heart lead).
    pub only_penalty_trick0: [bool; 4],

    pub trick_idx: u8,
    pub trick_leader: usize,
    pub trick_cards: [Card; 4],
    pub trick_len: u8,
    pub hearts_broken: bool,

    pub hand_points: [u8; 4],
    pub match_scores: [i16; 4],
    pub target_score: u16,
    /// Match objective (`WinnerTakeAll` by default for backward compatibility).
    pub objective: MatchObjective,
    /// PlayOK moon rule: shooter may choose `-26` from self vs `+26` to opponents.
    pub allow_moon_minus_26: bool,
    pub qs_breaks_hearts: bool,

    pub history: [CompletedTrick; 13],
    pub history_len: u8,
}

impl PlayerView {
    #[inline(always)]
    pub fn lead_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(self.trick_cards[0].suit())
        }
    }

    #[inline(always)]
    pub fn legal_moves(&self) -> CardSet {
        legal_moves_with_profile(self.hand, self.lead_suit(), self.trick_idx, self.hearts_broken, self.qs_breaks_hearts)
    }

    /// All cards NOT in my hand and NOT yet played (i.e. distributed among the 3 opponents).
    #[inline(always)]
    pub fn unseen_cards(&self) -> CardSet {
        CardSet::FULL.difference(self.played.union(self.hand))
    }

    /// Passed cards absent from the observed plays. In a reconnect an omitted trick may contain one.
    #[inline(always)]
    pub fn known_passed_remaining(&self) -> CardSet {
        self.passed_out.difference(self.played)
    }

    #[inline(always)]
    pub fn is_void(&self, seat: usize, suit: Suit) -> bool {
        (self.void_mask[seat] & (1u8 << (suit as u8))) != 0
    }

    /// Current winning (seat, rank_u8) and accumulated points in the in-progress trick.
    #[inline(always)]
    pub fn current_trick_status(&self) -> Option<(usize, u8, u8)> {
        if self.trick_len == 0 {
            return None;
        }
        let lead_suit = self.trick_cards[0].suit();
        let mut best_seat = self.trick_leader;
        let mut best_rank = self.trick_cards[0].rank_u8();
        let mut pts = self.trick_cards[0].points();
        let mut i = 1usize;
        while i < self.trick_len as usize {
            let c = self.trick_cards[i];
            pts += c.points();
            if c.suit() == lead_suit && c.rank_u8() > best_rank {
                best_rank = c.rank_u8();
                best_seat = (self.trick_leader + i) & 3;
            }
            i += 1;
        }
        Some((best_seat, best_rank, pts))
    }

    /// Seats yet to act AFTER `self.seat` in the current trick (0 to 3 seats).
    #[inline(always)]
    pub fn remaining_actors_in_trick(&self) -> ([usize; 3], usize) {
        let mut out = [0usize; 3];
        let rem = 3usize.saturating_sub(self.trick_len as usize);
        let mut i = 0;
        while i < rem {
            out[i] = (self.seat + 1 + i) & 3;
            i += 1;
        }
        (out, rem)
    }

    /// Is the Queen of Spades still unplayed?
    #[inline(always)]
    pub fn qs_still_out(&self) -> bool {
        (self.played.0 & QS_BIT) == 0 && !self.hand.has_qs()
    }

    /// Is the Queen of Spades already played?
    #[inline(always)]
    pub fn qs_played(&self) -> bool {
        (self.played.0 & QS_BIT) != 0
    }

    /// Exact seat known to hold Q♠ right now, if known (either me, or I passed it and it hasn't been played).
    #[inline(always)]
    pub fn known_qs_holder(&self) -> Option<usize> {
        if self.hand.has_qs() {
            return Some(self.seat);
        }
        if let Some(to) = self.passed_to {
            if self.history_len == self.trick_idx && self.known_passed_remaining().has_qs() {
                return Some(to);
            }
        }
        None
    }

    /// Total penalty points still unplayed (in hands or current trick? Specifically NOT yet scored in completed tricks).
    #[inline(always)]
    pub fn remaining_points_in_deck(&self) -> u8 {
        let taken: u8 = self.hand_points[0] + self.hand_points[1] + self.hand_points[2] + self.hand_points[3];
        26u8.saturating_sub(taken)
    }

    /// Returns `Some(seat)` if exactly ONE player has taken all penalty points scored so far (> 0),
    /// meaning a moon shot by `seat` is still mathematically live.
    #[inline(always)]
    pub fn live_moon_candidate(&self) -> Option<usize> {
        let mut candidate: Option<usize> = None;
        let mut s = 0;
        while s < 4 {
            if self.hand_points[s] > 0 {
                if candidate.is_some() {
                    return None; // At least 2 players have points -> moon dead!
                }
                candidate = Some(s);
            }
            s += 1;
        }
        candidate
    }

    /// True if no two distinct players have taken penalty points yet (moon still theoretically alive for someone).
    #[inline(always)]
    pub fn is_moon_still_possible(&self) -> bool {
        let mut nonzero = 0u8;
        let mut s = 0;
        while s < 4 {
            if self.hand_points[s] > 0 {
                nonzero += 1;
            }
            s += 1;
        }
        nonzero <= 1
    }

    /// Unseen hearts still held by opponents.
    #[inline(always)]
    pub fn unseen_hearts(&self) -> CardSet {
        CardSet(self.unseen_cards().0 & HEARTS_BITS)
    }

    /// Count of remaining unseen cards in `suit` strictly higher than `card`.
    #[inline(always)]
    pub fn unseen_higher(&self, card: Card) -> u32 {
        self.unseen_cards().count_above(card.suit(), card.rank_u8())
    }

    /// Count of remaining unseen cards in `suit` strictly lower than `card`.
    #[inline(always)]
    pub fn unseen_lower(&self, card: Card) -> u32 {
        self.unseen_cards().count_below(card.suit(), card.rank_u8())
    }
}
