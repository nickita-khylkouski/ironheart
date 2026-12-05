//! Exact double-dummy endgame solver for 4-player Hearts (CardGames.io rules).
//!
//! Intended to be invoked when few tricks remain (typically <= 5-7 tricks,
//! i.e. <= 28 cards). The game is solved exactly under the Max^n model:
//! every seat maximises its own terminal utility ([`hand_outcome_utility`]) at
//! each decision point.
//!
//! v4 High-Performance Exact Optimisations:
//! * **Exact Minimal Blocker Equivalence Pruning** — only cards in hands plus
//!   (when following suit) the single current trick-winning card block
//!   equivalence runs; dead trick cards and sloughs never over-block.
//! * **Canonical Relative-Rank + C/D/S Suit-Symmetry TT Hashing** — compresses
//!   each suit to dense owner sequences and canonicalises `{♣,♦}` (always for
//!   `trick_idx >= 1`) and `{♣,♦,♠}` (once Q♠ is played) for up to 6× hit rate.
//! * **2-Way Depth-Preferred 64-Byte Cache-Line TT** — persistent 4 MB
//!   thread-local table (`65_536` buckets × 2 slots), zero allocation per solve.
//! * **Korf Exact Shallow Max^n Pruning** — exploits `sum(u) <= 100.0` and
//!   `u[i] >= 0.0` at every branching ply (even when the moon is live!), plus
//!   exact forced-move chain extension.
//! * **Tight Sound Upper-Bound Cutoffs** — exact partition maxima for
//!   `rem_pts <= 3`, exact terminal-win reachability, and water-filling bounds
//!   for leading seats.
//! * **Zero-Point, Last-Trick O(1), Mid-Trick Final-Points, and In-Place
//!   Forced-Move Unrolling** + **Moon-Shooter Move Ordering & Killer Table**.
//!
//! Playing a heart breaks hearts. PlayOK also allows Q♠ to break hearts.

use std::cell::RefCell;

use crate::core::belief::PlayerView;
use crate::core::card::{Card, CardSet, Rank, Suit, POINTS_BITS, QS_BIT};
#[cfg(test)]
use crate::core::rules::legal_moves;
use crate::core::rules::{legal_moves_with_profile, resolve_trick};
#[allow(unused_imports)]
use crate::core::utility::{hand_outcome_utility, hand_outcome_utility_with_rules, match_scores_utility_for};
use crate::core::rules::MatchObjective;

/// Number of transposition-table buckets (power of two; 2 slots/bucket = 131_072 slots = 4 MB).
const TT_BUCKETS: usize = 65_536;

/// Total number of slots in the fixed-size transposition table (`TT_BUCKETS * 2`).
pub const TT_SIZE: usize = TT_BUCKETS * 2;

/// Number of entries in the per-solve memoized 4-seat `(ub, lb)` bounds cache (power of two).
const BOUNDS_CACHE_SIZE: usize = 4_096;

/// Default node budget for one [`EndgameSolver`] search.
pub const DEFAULT_NODE_LIMIT: u64 = 2_000_000;

/// Maximum possible utility of any seat (a guaranteed match win).
pub const MAX_UTILITY: f32 = 100.0;

#[inline(always)]
fn sort3_desc(mut a: f32, mut b: f32, mut c: f32) -> [f32; 3] {
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    if b < c {
        std::mem::swap(&mut b, &mut c);
    }
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    [a, b, c]
}

#[inline(always)]
fn norm_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline(always)]
fn utility_tie_hash(u: [f32; 4], player: usize) -> u64 {
    let w0 = (norm_f32_bits(u[0]) as u64) | ((norm_f32_bits(u[1]) as u64) << 32);
    let w1 = (norm_f32_bits(u[2]) as u64) | ((norm_f32_bits(u[3]) as u64) << 32);
    let h = mix64(w0 ^ ((player as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    mix64(h ^ w1.rotate_left(17))
}

/// Strict total order for Max^n utility vectors from `player`'s perspective:
/// 1. Strictly higher `u[player]` wins.
/// 2. On exact tie, prefer lexicographically SMALLER sorted-descending opponent
///    utilities `[hi, mid, lo]` (anti-kingmaker, 100% permutation-invariant).
/// 3. On exact seat-permutation ties, break deterministically via SplitMix64
///    without systematically favoring the clockwise seat `(player + 1) & 3`.
#[inline]
fn prefers(candidate: [f32; 4], current: [f32; 4], player: usize) -> bool {
    if candidate[player] != current[player] {
        return candidate[player] > current[player];
    }
    let o1 = (player + 1) & 3;
    let o2 = (player + 2) & 3;
    let o3 = (player + 3) & 3;
    let cand_opps = sort3_desc(candidate[o1], candidate[o2], candidate[o3]);
    let curr_opps = sort3_desc(current[o1], current[o2], current[o3]);
    for i in 0..3 {
        if cand_opps[i] != curr_opps[i] {
            return cand_opps[i] < curr_opps[i];
        }
    }
    let hc = utility_tie_hash(candidate, player);
    let hb = utility_tie_hash(current, player);
    if hc != hb {
        return hc > hb;
    }
    for offset in 1..4 {
        let seat = (player + offset) & 3;
        if candidate[seat] != current[seat] {
            return candidate[seat] > current[seat];
        }
    }
    false
}

#[cfg(test)]
const BOUND_EPSILON: f32 = 2e-3;
const CUTOFF_EPS: f32 = 1e-4;

/// Sentinel card index indicating "no card".
const NO_CARD: u8 = 255;

/// Transposition table slot flags.
const TT_EMPTY: u8 = 0;
const TT_EXACT: u8 = 1;
const TT_KORF_LB: u8 = 2;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Compact, `Copy` snapshot of a determinized (perfect-information)
/// endgame position.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EndgameState {
    pub hands: [CardSet; 4],
    pub trick_leader: u8,
    pub trick_len: u8,
    pub trick_cards: [Card; 4],
    pub trick_idx: u8,
    pub hearts_broken: bool,
    pub hand_points: [u8; 4],
    pub match_scores: [i16; 4],
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
    pub qs_breaks_hearts: bool,
}

impl EndgameState {
    /// Build an endgame state from an imperfect-information view plus a
    /// determinized distribution of all remaining cards into 4 hands.
    pub fn from_determinized(view: &PlayerView, hands: [CardSet; 4]) -> EndgameState {
        EndgameState {
            hands,
            trick_leader: view.trick_leader as u8,
            trick_len: view.trick_len,
            trick_cards: view.trick_cards,
            trick_idx: view.trick_idx,
            hearts_broken: view.hearts_broken,
            hand_points: view.hand_points,
            match_scores: view.match_scores,
            target_score: view.target_score,
            objective: view.objective,
            allow_moon_minus_26: view.allow_moon_minus_26,
            qs_breaks_hearts: view.qs_breaks_hearts,
        }
    }

    /// Build an `EndgameState` directly from a determinized [`HandState`],
    /// avoiding the ~600-byte `PlayerView` (full 13-trick `history`) copy on
    /// hot rollout 2-trick / 3-trick exact DD leaf cutoffs.
    #[inline(always)]
    pub fn from_hand_state(st: &crate::core::HandState) -> Self {
        Self {
            hands: st.hands,
            trick_leader: st.trick_leader as u8,
            trick_len: st.trick_len,
            trick_cards: st.trick_cards,
            trick_idx: st.trick_idx,
            hearts_broken: st.hearts_broken,
            hand_points: st.hand_points,
            match_scores: st.match_scores,
            target_score: st.target_score,
            objective: st.objective,
            allow_moon_minus_26: st.allow_moon_minus_26,
            qs_breaks_hearts: st.qs_breaks_hearts,
        }
    }

    /// Seat to act now: `(trick_leader + trick_len) % 4`.
    #[inline(always)]
    pub fn current_player(self) -> usize {
        ((self.trick_leader as usize) + (self.trick_len as usize)) & 3
    }

    /// Suit that must be followed, or `None` when leading a new trick.
    #[inline(always)]
    pub fn lead_suit(self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(self.trick_cards[0].suit())
        }
    }

    /// All cards still live: every card in every hand plus the cards
    /// already played into the current trick.
    #[inline(always)]
    pub fn all_remaining(self) -> CardSet {
        let mut all = self.hands[0]
            .union(self.hands[1])
            .union(self.hands[2])
            .union(self.hands[3]);
        let mut i = 0usize;
        while i < (self.trick_len as usize) {
            all.insert(self.trick_cards[i]);
            i += 1;
        }
        all
    }

    /// Exact minimal blocker set for equivalent-move pruning:
    /// all live cards in all 4 hands, plus ONLY the current winning card
    /// of the active trick when the acting player must follow suit.
    /// Dead lower cards and off-suit sloughs in the trick never block equivalence.
    #[inline(always)]
    pub fn move_blockers(self) -> CardSet {
        let all_hands = self.hands[0]
            .union(self.hands[1])
            .union(self.hands[2])
            .union(self.hands[3]);
        if self.trick_len == 0 {
            return all_hands;
        }
        let lead = self.trick_cards[0].suit();
        let player = self.current_player();
        if !self.hands[player].has_suit(lead) {
            return all_hands;
        }
        let mut win_card = self.trick_cards[0];
        let mut i = 1usize;
        while i < self.trick_len as usize {
            let c = self.trick_cards[i];
            if c.suit() == lead && c.rank_u8() > win_card.rank_u8() {
                win_card = c;
            }
            i += 1;
        }
        all_hands.with(win_card)
    }

    /// Terminal utility of the current `hand_points` (moon applied).
    #[inline(always)]
    pub fn terminal_utility(self) -> [f32; 4] {
        hand_outcome_utility_with_rules(self.match_scores, self.hand_points, self.target_score, self.objective, self.allow_moon_minus_26)
    }

    /// Apply `card` (assumed legal for the current player), returning the
    /// successor state. Under classic rules only a heart breaks hearts;
    /// when `qs_breaks_hearts` is set Q♠ also breaks hearts.
    #[allow(dead_code)]
    #[inline(always)]
    fn apply(self, card: Card) -> EndgameState {
        let player = self.current_player();
        let mut next = self;
        next.hands[player] = next.hands[player].without(card);
        if crate::core::rules::breaks_hearts(card, self.qs_breaks_hearts) {
            next.hearts_broken = true;
        }
        next.trick_cards[next.trick_len as usize] = card;
        next.trick_len += 1;
        if next.trick_len == 4 {
            let (winner, pts) = resolve_trick(next.trick_leader as usize, next.trick_cards);
            next.hand_points[winner] += pts;
            next.trick_len = 0;
            next.trick_leader = winner as u8;
            next.trick_idx += 1;
        }
        next
    }
}

/// Four possible queen recipients times the 560 ways to allocate 13 hearts.
/// Sorted stars-and-bars indices pack the vectors into exactly 35 KiB.
pub(crate) struct TerminalLut(Vec<[f32; 4]>);

impl TerminalLut {
    fn index(q: usize, h: [u8; 4]) -> usize {
        let a = h[0] as usize;
        let b = a + h[1] as usize;
        let c = b + h[2] as usize;
        q * 560 + c * (c + 1) * (c + 2) / 6 + b * (b + 1) / 2 + a
    }

    pub(crate) fn new(scores: [i16; 4], target: u16, obj: MatchObjective, minus: bool) -> Self {
        let mut values = vec![[0.; 4]; 2240];
        for a in 0..=13 {
            for b in 0..=13 - a {
                for c in 0..=13 - a - b {
                    let hearts = [a, b, c, 13 - a - b - c];
                    for q in 0..4 {
                        let mut pts = hearts;
                        pts[q] += 13;
                        values[Self::index(q, hearts)] =
                            hand_outcome_utility_with_rules(scores, pts, target, obj, minus);
                    }
                }
            }
        }
        Self(values)
    }

    #[inline]
    fn get(&self, mut points: [u8; 4]) -> Option<[f32; 4]> {
        // Relaxed bound queries and unfinished nodes can include nonterminal tuples.
        let q = points.iter().position(|&p| p >= 13)?;
        if points.iter().map(|&p| u16::from(p)).sum::<u16>() != 26 {
            return None;
        }
        points[q] -= 13;
        Some(self.0[Self::index(q, points)])
    }
}

/// Precomputed per-solve context invariant throughout one search tree.
#[derive(Copy, Clone)]
struct SearchCtx<'a> {
    lut: Option<&'a TerminalLut>,
    match_scores: [i16; 4],
    target_score: u16,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
    qs_breaks_hearts: bool,
    scores_hash: u64,
    /// `moon_utils[m]` is the terminal utility vector if seat `m` shoots the moon.
    moon_utils: [[f32; 4]; 4],
}

impl SearchCtx<'_> {
    fn terminal(&self, points: [u8; 4]) -> [f32; 4] {
        self.lut.and_then(|lut| lut.get(points)).unwrap_or_else(|| {
            hand_outcome_utility_with_rules(
                self.match_scores,
                points,
                self.target_score,
                self.objective,
                self.allow_moon_minus_26,
            )
        })
    }
    #[allow(dead_code)]
    #[inline]
    fn new(match_scores: [i16; 4], target_score: u16) -> Self {
        Self::new_full(
            match_scores,
            target_score,
            MatchObjective::WinnerTakeAll,
            false,
            false,
        )
    }

    #[inline]
    fn new_full(
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
        allow_moon_minus_26: bool,
        qs_breaks_hearts: bool,
    ) -> Self {
        let scores_u64 = (match_scores[0] as u16 as u64)
            | ((match_scores[1] as u16 as u64) << 16)
            | ((match_scores[2] as u16 as u64) << 32)
            | ((match_scores[3] as u16 as u64) << 48);
        let rule_bits = ((qs_breaks_hearts as u64) << 19)
            | ((objective as u64) << 17)
            | ((allow_moon_minus_26 as u64) << 16);
        let scores_hash = mix64(
            scores_u64 ^ (((target_score as u64) | rule_bits).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        let mut moon_utils = [[0.0f32; 4]; 4];
        let mut m = 0usize;
        while m < 4 {
            let mut pts = [0u8; 4];
            pts[m] = 26;
            moon_utils[m] = hand_outcome_utility_with_rules(
                match_scores,
                pts,
                target_score,
                objective,
                allow_moon_minus_26,
            );
            m += 1;
        }
        Self {
            match_scores,
            target_score,
            objective,
            allow_moon_minus_26,
            qs_breaks_hearts,
            scores_hash,
            moon_utils,
            lut: None,
        }
    }
}

/// Lightweight incremental node state passed inside recursion.
#[derive(Copy, Clone)]
struct NodeState {
    hands: [CardSet; 4],
    all_hands: CardSet,
    hand_points: [u8; 4],
    trick_leader: u8,
    trick_len: u8,
    trick_idx: u8,
    hearts_broken: bool,
    trick_lead_suit: u8,
    trick_win_rank: u8,
    trick_win_seat: u8,
    trick_pts: u8,
}

impl NodeState {
    #[inline]
    fn from_endgame(s: &EndgameState) -> Self {
        let all_hands = s.hands[0]
            .union(s.hands[1])
            .union(s.hands[2])
            .union(s.hands[3]);
        let mut trick_lead_suit = 0u8;
        let mut trick_win_rank = 0u8;
        let mut trick_win_seat = s.trick_leader;
        let mut trick_pts = 0u8;
        if s.trick_len > 0 {
            let lead_card = s.trick_cards[0];
            let lead_suit = lead_card.suit();
            trick_lead_suit = lead_suit as u8;
            trick_win_rank = lead_card.rank_u8();
            trick_win_seat = s.trick_leader;
            trick_pts = lead_card.points();
            let mut i = 1usize;
            while i < s.trick_len as usize {
                let c = s.trick_cards[i];
                trick_pts += c.points();
                if c.suit() == lead_suit && c.rank_u8() > trick_win_rank {
                    trick_win_rank = c.rank_u8();
                    trick_win_seat = ((s.trick_leader as usize + i) & 3) as u8;
                }
                i += 1;
            }
        }
        Self {
            hands: s.hands,
            all_hands,
            hand_points: s.hand_points,
            trick_leader: s.trick_leader,
            trick_len: s.trick_len,
            trick_idx: s.trick_idx,
            hearts_broken: s.hearts_broken,
            trick_lead_suit,
            trick_win_rank,
            trick_win_seat,
            trick_pts,
        }
    }

    #[inline(always)]
    fn current_player(&self) -> usize {
        ((self.trick_leader as usize) + (self.trick_len as usize)) & 3
    }

    #[inline(always)]
    fn lead_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(Suit::from_u8(self.trick_lead_suit))
        }
    }

    /// Exact minimal blocker set for equivalent-move pruning.
    #[inline(always)]
    fn move_blockers(&self, player: usize) -> CardSet {
        if self.trick_len == 0 {
            return self.all_hands;
        }
        let lead = Suit::from_u8(self.trick_lead_suit);
        if self.hands[player].has_suit(lead) {
            self.all_hands
                .with(Card::new(lead, Rank::from_u8(self.trick_win_rank)))
        } else {
            self.all_hands
        }
    }

    /// Apply `card` in-place (assumed legal for `self.current_player()`).
    /// Under classic rules only a heart breaks hearts; under PlayOK rules
    /// (`qs_breaks_hearts = true`), Q♠ also breaks hearts.
    #[inline(always)]
    fn apply_in_place(&mut self, card: Card, qs_breaks_hearts: bool) {
        let player = self.current_player();
        self.hands[player] = self.hands[player].without(card);
        self.all_hands = self.all_hands.without(card);
        if crate::core::rules::breaks_hearts(card, qs_breaks_hearts) {
            self.hearts_broken = true;
        }
        let pts = card.points();
        if self.trick_len == 0 {
            self.trick_lead_suit = card.suit() as u8;
            self.trick_win_rank = card.rank_u8();
            self.trick_win_seat = player as u8;
            self.trick_pts = pts;
            self.trick_len = 1;
        } else {
            self.trick_pts += pts;
            if card.suit() as u8 == self.trick_lead_suit && card.rank_u8() > self.trick_win_rank {
                self.trick_win_rank = card.rank_u8();
                self.trick_win_seat = player as u8;
            }
            self.trick_len += 1;
            if self.trick_len == 4 {
                let winner = self.trick_win_seat as usize;
                self.hand_points[winner] += self.trick_pts;
                self.trick_len = 0;
                self.trick_leader = winner as u8;
                self.trick_idx += 1;
                self.trick_pts = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Equivalent-card pruning
// ---------------------------------------------------------------------------

/// True iff `a` and `b` are interchangeable moves: same suit, neither is
/// Q♠, and no other card in `all_remaining` sits strictly between them.
#[cfg(test)]
#[inline(always)]
fn cards_equivalent(a: Card, b: Card, all_remaining: CardSet) -> bool {
    if a.suit() != b.suit() || a.is_queen_spades() || b.is_queen_spades() {
        return false;
    }
    let (lo, hi) = if a.rank_u8() < b.rank_u8() {
        (a.rank_u8(), b.rank_u8())
    } else {
        (b.rank_u8(), a.rank_u8())
    };
    if hi <= lo + 1 {
        return true; // adjacent ranks: nothing can be strictly between
    }
    let bits = all_remaining.suit_bits(a.suit());
    let between = bits & (((1u16 << hi) - 1) & !((1u16 << (lo + 1)) - 1));
    between == 0
}

/// Keep exactly one representative from each contiguous equivalent run of
/// `legal`, where runs are defined by `all_remaining`: sorted by rank
/// within a suit, a card is dropped iff its predecessor in `legal` (same
/// suit) has no live card between them and neither card is Q♠.
///
/// Q♠ is never pruned and never makes a neighbour prunable: J♠, Q♠, K♠
/// therefore always survive as three distinct moves. The result is a
/// subset of `legal` containing its lowest card of every run.
#[inline(always)]
pub fn prune_equivalent_moves(legal: CardSet, all_remaining: CardSet) -> CardSet {
    let mut kept = 0u64;
    let mut s = 0u32;
    while s < 4 {
        let shift = s * 13;
        let mut bits = ((legal.0 >> shift) & 0x1FFF) as u16;
        if bits != 0 {
            let rem = ((all_remaining.0 >> shift) & 0x1FFF) as u16;
            let blockers = rem & !bits;
            let is_spades = s == (Suit::Spades as u32);
            let first_r = bits.trailing_zeros();
            let mut suit_kept = 1u16 << first_r;
            let mut prev_r = first_r;
            bits &= bits - 1;
            while bits != 0 {
                let r = bits.trailing_zeros();
                let gap_mask = ((1u16 << r) - 1) & !((1u16 << (prev_r + 1)) - 1);
                if (blockers & gap_mask) != 0 || (is_spades && (r == 10 || prev_r == 10)) {
                    suit_kept |= 1u16 << r;
                }
                prev_r = r;
                bits &= bits - 1;
            }
            kept |= (suit_kept as u64) << shift;
        }
        s += 1;
    }
    CardSet(kept)
}

/// The representative (kept by [`prune_equivalent_moves`]) that `card`
/// collapses onto: the lowest card of its equivalent run in `legal`.
#[inline(always)]
pub fn equivalent_representative(card: Card, legal: CardSet, all_remaining: CardSet) -> Card {
    if card.is_queen_spades() {
        return card;
    }
    let s = card.suit();
    let r = card.rank_u8() as u32;
    let below_mask = (1u16 << r) - 1;
    let suit_legal = legal.suit_bits(s);
    if (suit_legal & below_mask) == 0 {
        return card;
    }
    let suit_rem = all_remaining.suit_bits(s);
    let mut blockers = suit_rem & !suit_legal;
    if s == Suit::Spades && (suit_legal & (1u16 << 10)) != 0 {
        blockers |= 1u16 << 10;
    }
    let blockers_below = blockers & below_mask;
    let cand_mask = if blockers_below != 0 {
        let hb = 15 - blockers_below.leading_zeros();
        below_mask & !((1u16 << (hb + 1)) - 1)
    } else {
        below_mask
    };
    let candidates = suit_legal & cand_mask;
    if candidates == 0 {
        card
    } else {
        Card::new(s, Rank::from_u8(candidates.trailing_zeros() as u8))
    }
}

// ---------------------------------------------------------------------------
// 2-Way Depth-Preferred Cache-Line Transposition Table + Canonical Hashing
// ---------------------------------------------------------------------------

/// One 32-byte TT slot. Two slots form a single 64-byte cache-line bucket.
/// Stores `best_card` (`0..52` or `NO_CARD = 255`) in the former padding bytes at zero memory cost.
#[derive(Copy, Clone, Default)]
#[repr(C)]
struct TtSlot {
    hash: u64,
    value: [f32; 4],
    cards_rem: u8,
    /// `TT_EMPTY = 0`, `TT_EXACT = 1`, `TT_KORF_LB = 2`.
    flag: u8,
    /// Best or cutoff card (`0..52`), or `NO_CARD` (`255`).
    best_card: u8,
    /// Generation tag matching `EndgameSolver::tt_gen` (avoids 4 MB `tt.fill` on hand change).
    epoch: u8,
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(64))]
struct TtBucket {
    /// Slot 0: depth-preferred (retains larger `cards_rem` subtrees).
    /// Slot 1: always-replace recent slot.
    slots: [TtSlot; 2],
}

const _: () = assert!(std::mem::size_of::<TtSlot>() == 32);
const _: () = assert!(std::mem::size_of::<TtBucket>() == 64);

/// Result of probing the transposition table at a trick boundary.
#[derive(Copy, Clone)]
enum TtProbe {
    Miss,
    Exact([f32; 4], u8),
    KorfLb { value: [f32; 4], best_card: u8 },
}

/// Maps unordered seat pair `(a, b)` (`a != b`) to index `0..6` in `pair_ub`.
const PAIR_IDX: [[usize; 4]; 4] = [
    [0, 0, 1, 2],
    [0, 0, 3, 4],
    [1, 3, 0, 5],
    [2, 4, 5, 0],
];

/// Memoized exact 4-seat `(ub[4], lb[4], pair_ub[6])` score-envelope entry
/// (128 bytes including four lexicographic ceilings), keyed by exact
/// `(hand_points, rem_pts, qs_lump, queen_mask, moon_mask, bounds_gen)`.
#[derive(Copy, Clone, Default)]
#[repr(C, align(64))]
struct BoundsCacheEntry {
    key: u64,
    lex: [[f32; 4]; 4],
    ub: [f32; 4],
    lb: [f32; 4],
    pair_ub: [f32; 6],
}

const _: () = assert!(std::mem::size_of::<BoundsCacheEntry>() == 128);

/// splitmix64 finalizer: excellent avalanche in a few integer ops.
#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Compress a single suit's remaining cards across the 4 hands into a canonical
/// `u32`: `(count << 26) | owner_sequence`, where each remaining card from low
/// to high rank contributes 2 bits encoding its owning seat `0..4`.
///
/// Two positions have identical relative-rank structure in suit `s` iff they
/// produce the exact same `u32`.
#[inline(always)]
fn compress_suit(hands: &[CardSet; 4], all_suit_bits: u16, shift: u32) -> u32 {
    let h0 = ((hands[0].0 >> shift) & 0x1FFF) as u16;
    let h1 = ((hands[1].0 >> shift) & 0x1FFF) as u16;
    let h2 = ((hands[2].0 >> shift) & 0x1FFF) as u16;
    let mut rem = all_suit_bits;
    let mut code = 0u32;
    let mut cnt = 0u32;
    while rem != 0 {
        let lsb = rem & rem.wrapping_neg();
        rem ^= lsb;
        let owner = if (h0 & lsb) != 0 {
            0u32
        } else if (h1 & lsb) != 0 {
            1u32
        } else if (h2 & lsb) != 0 {
            2u32
        } else {
            3u32
        };
        code = (code << 2) | owner;
        cnt += 1;
    }
    (cnt << 26) | code
}

/// Canonical relative-rank + C/D/S suit-symmetry hash supporting BOTH
/// trick-boundary (`trick_len == 0`) AND mid-trick (`trick_len == 1..=3`) states.
///
/// Soundness invariants:
/// * Relative ranks within each suit completely determine trick winners.
/// * Mid-trick, `(lead_code, lead_below)` preserves the exact rank split of
///   remaining `lead_suit` cards around `trick_win_rank` (or `15` if no unplayed
///   seat holds `lead_suit`).
/// * For Spades with Q♠ still live, the exact compressed index of Q♠ is hashed
///   separately so Q♠ can never alias a non-point spade.
/// * For `trick_idx >= 1`:
///   - Non-lead, non-heart, non-Q♠ suits are encoded via `compress_suit` and
///     canonically sorted (2-way C/D symmetry or 6-way C/D/S symmetry once Q♠ is gone).
///     Solo suits of distinct sizes retain distinct `compress_suit` codes so void
///     timing is preserved exactly; equal-size solo suits still collapse canonically.
/// * `hearts_broken` is canonicalised to `true` whenever no heart or no
///   non-heart remains (cannot restrict leading).
#[inline]
fn canonical_tt_hash(node: &NodeState, ctx: &SearchCtx) -> u64 {
    let all = node.all_hands.0;
    let bits = [
        (all & 0x1FFF) as u16,
        ((all >> 13) & 0x1FFF) as u16,
        ((all >> 26) & 0x1FFF) as u16,
        ((all >> 39) & 0x1FFF) as u16,
    ];
    let qs_bit: u16 = 1u16 << 10; // Queen = rank 10 (0=Two .. 10=Queen .. 12=Ace)
    let qs_live = (bits[2] & qs_bit) != 0;
    let is_trick0 = node.trick_idx == 0;

    let qs_tag: u64 = if qs_live {
        let below = (bits[2] & (qs_bit - 1)).count_ones() as u64;
        below + 1
    } else {
        0
    };

    // Hearts-broken only matters when both hearts and non-hearts exist in hands.
    let eff_hb = node.hearts_broken || bits[3] == 0 || (bits[0] | bits[1] | bits[2]) == 0;

    // Compress a non-lead, non-heart, non-Q♠ suit normally (preserves solo suit sizes!).
    let non_point_code = |suit_idx: usize| -> u32 {
        let b = bits[suit_idx];
        if b == 0 {
            return 0;
        }
        compress_suit(&node.hands, b, (suit_idx as u32) * 13)
    };

    let (slot0, slot1, slot2, slot3, lead_kind, lead_below): (u32, u32, u32, u32, u64, u64) =
        if node.trick_len == 0 {
            let h_code = compress_suit(&node.hands, bits[3], 39);
            if is_trick0 {
                (
                    compress_suit(&node.hands, bits[0], 0),
                    compress_suit(&node.hands, bits[1], 13),
                    compress_suit(&node.hands, bits[2], 26),
                    h_code,
                    0,
                    0,
                )
            } else {
                let mut c_code = non_point_code(0);
                let mut d_code = non_point_code(1);
                if qs_live {
                    let s_code = compress_suit(&node.hands, bits[2], 26);
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    (c_code, d_code, s_code, h_code, 0, 0)
                } else {
                    let mut s_code = non_point_code(2);
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    if d_code > s_code {
                        std::mem::swap(&mut d_code, &mut s_code);
                    }
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    (c_code, d_code, s_code, h_code, 0, 0)
                }
            }
        } else {
            let lead = node.trick_lead_suit as usize;
            let lead_shift = (lead as u32) * 13;
            let lead_bits = bits[lead];
            let lead_code = compress_suit(&node.hands, lead_bits, lead_shift);

            // Check if any unplayed seat in this trick can still follow `lead_suit`.
            let mut unplayed_has_lead = false;
            let mut k = node.trick_len as usize;
            while k < 4 {
                let s = ((node.trick_leader as usize) + k) & 3;
                if (((node.hands[s].0 >> lead_shift) & 0x1FFF) as u16) != 0 {
                    unplayed_has_lead = true;
                    break;
                }
                k += 1;
            }
            let lb = if !unplayed_has_lead {
                15u64
            } else {
                (lead_bits & ((1u16 << node.trick_win_rank) - 1)).count_ones() as u64
            };

            if is_trick0 {
                let mut others = [0u32; 3];
                let mut oi = 0usize;
                let mut si = 0usize;
                while si < 4 {
                    if si != lead {
                        others[oi] = compress_suit(&node.hands, bits[si], (si as u32) * 13);
                        oi += 1;
                    }
                    si += 1;
                }
                (lead_code, others[0], others[1], others[2], lead as u64, lb)
            } else if lead == 3 {
                // Hearts led: {C, D, S} are all non-lead.
                let mut c_code = non_point_code(0);
                let mut d_code = non_point_code(1);
                if qs_live {
                    let s_code = compress_suit(&node.hands, bits[2], 26);
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    (lead_code, c_code, d_code, s_code, 2, lb)
                } else {
                    let mut s_code = non_point_code(2);
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    if d_code > s_code {
                        std::mem::swap(&mut d_code, &mut s_code);
                    }
                    if c_code > d_code {
                        std::mem::swap(&mut c_code, &mut d_code);
                    }
                    (lead_code, c_code, d_code, s_code, 2, lb)
                }
            } else if lead == 2 && qs_live {
                // Q♠-bearing Spades led: {C, D} are symmetric non-point, Hearts in slot3.
                let h_code = compress_suit(&node.hands, bits[3], 39);
                let mut c_code = non_point_code(0);
                let mut d_code = non_point_code(1);
                if c_code > d_code {
                    std::mem::swap(&mut c_code, &mut d_code);
                }
                (lead_code, c_code, d_code, h_code, 1, lb)
            } else {
                // Non-point suit led (C, D, or Q♠-free S).
                let h_code = compress_suit(&node.hands, bits[3], 39);
                if qs_live {
                    // `lead` is 0 (C) or 1 (D); other non-point is `1 - lead`; Spades stays in slot2.
                    let other_np = non_point_code(1 - lead);
                    let s_code = compress_suit(&node.hands, bits[2], 26);
                    (lead_code, other_np, s_code, h_code, 0, lb)
                } else {
                    // Other two suits from {0, 1, 2} \ {lead} are symmetric non-point.
                    let (o1, o2) = match lead {
                        0 => (1usize, 2usize),
                        1 => (0usize, 2usize),
                        _ => (0usize, 1usize),
                    };
                    let mut a = non_point_code(o1);
                    let mut b = non_point_code(o2);
                    if a > b {
                        std::mem::swap(&mut a, &mut b);
                    }
                    (lead_code, a, b, h_code, 0, lb)
                }
            }
        };

    let w0 = (slot0 as u64) | ((slot1 as u64) << 32);
    let w1 = (slot2 as u64) | ((slot3 as u64) << 32);
    let w2 = (node.hand_points[0] as u64)
        | ((node.hand_points[1] as u64) << 8)
        | ((node.hand_points[2] as u64) << 16)
        | ((node.hand_points[3] as u64) << 24)
        | (qs_tag << 48)
        | ((eff_hb as u64) << 52)
        | ((is_trick0 as u64) << 53)
        | ((node.trick_leader as u64) << 54)
        | ((node.trick_len as u64) << 56)
        | (lead_kind << 58)
        | (lead_below << 60);

    let mut h = mix64(ctx.scores_hash ^ w0);
    h = mix64(h ^ w1.rotate_left(19));
    if node.trick_len > 0 {
        let mid = ((node.trick_win_seat as u64) | ((node.trick_pts as u64) << 2))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = mix64(h ^ mid);
    }
    mix64(h ^ w2)
}

/// Remove mathematically isomorphic non-point suit moves from `pruned` at non-root nodes
/// (when `trick_idx >= 1` and `player` is leading or void in `lead_suit`):
/// two non-lead, non-heart, non-Q♠ suits with identical `compress_suit` codes
/// collapse to ONE suit (preserves distinct-size solo suits whose void timing differs).
#[inline]
fn prune_symmetric_suits(mut pruned: CardSet, node: &NodeState, player: usize) -> CardSet {
    if node.trick_idx == 0 {
        return pruned;
    }
    let skip_suit: usize = if node.trick_len == 0 {
        4 // leading: no suit is locked as lead_suit
    } else {
        let lead = Suit::from_u8(node.trick_lead_suit);
        if node.hands[player].has_suit(lead) {
            return pruned; // must follow suit: all pruned moves are in `lead`
        }
        node.trick_lead_suit as usize
    };

    let qs_live = (node.all_hands.0 & QS_BIT) != 0;
    let max_suit = if qs_live { 2usize } else { 3usize }; // {C, D} or {C, D, S}

    let mut seen_codes = [0u32; 3];
    let mut seen_n = 0usize;

    let mut s = 0usize;
    while s < max_suit {
        if s != skip_suit {
            let shift = (s as u32) * 13;
            let p_bits = ((pruned.0 >> shift) & 0x1FFF) as u16;
            if p_bits != 0 {
                let all_bits = ((node.all_hands.0 >> shift) & 0x1FFF) as u16;
                let code = compress_suit(&node.hands, all_bits, shift);
                let mut dup = false;
                let mut j = 0usize;
                while j < seen_n {
                    if seen_codes[j] == code {
                        dup = true;
                        break;
                    }
                    j += 1;
                }
                if dup {
                    pruned.0 &= !(0x1FFFu64 << shift);
                } else {
                    seen_codes[seen_n] = code;
                    seen_n += 1;
                }
            }
        }
        s += 1;
    }
    pruned
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

#[cfg(test)]
#[derive(Default, Debug)]
struct ProfStats {
    by_tlen: [u64; 4],
    by_tricks_bucket: [u64; 8], // rem_cards / 4
    zero_pts: u64,
    last_trick: u64,
    mid_final_pts: u64,
    forced_single: u64,
    const_outcome: u64,
    parent_ub_cut: u64,
    tt_exact_hit: u64,
    tt_korf_cut: u64,
    tt_korf_hit_nocut: u64,
    tt_miss: u64,
    bounds_hit: u64,
    bounds_miss: u64,
    branch_nodes: u64,
    moves_total: u64,
    moves_tried: u64,
    korf_cuts: u64,
    ub_cuts: u64,
    first_move_cuts: u64,
}

/// Exact Max^n endgame solver with a reusable 2-way depth-preferred
/// transposition table (with hash moves & Korf-LB entries), memoized 4-seat
/// `(ub, lb)` bounds cache, and per-seat 2-slot killer table. Zero allocation
/// during search.
pub struct EndgameSolver {
    tt: Vec<TtBucket>,
    bounds_cache: Vec<BoundsCacheEntry>,
    context: Option<([i16; 4], u16, MatchObjective, bool, bool)>,
    bounds_gen: u16,
    tt_gen: u8,
    /// Per-seat 2-slot killer table indexed by `cards_rem * 4 + seat`.
    killers: [[u8; 2]; 53 * 4],
    /// Nodes visited by the most recent search (cumulative until cleared/reset).
    pub node_count: u64,
    /// Safety budget: once exceeded, search terminates cleanly and signals `exact = false`.
    pub node_limit: u64,
    #[cfg(test)]
    prof: ProfStats,
}

impl Default for EndgameSolver {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    /// Persistent per-thread 4 MB endgame solver (zero TT allocation across worlds & moves).
    static TLS_SOLVER: RefCell<EndgameSolver> = RefCell::new(EndgameSolver::new());
    /// Persistent per-thread 35 KiB terminal LUT for fast 2-trick rollout DD leaves.
    static TLS_FAST_LUT: RefCell<Option<(([i16; 4], u16, MatchObjective, bool), TerminalLut)>> =
        const { RefCell::new(None) };
}

/// Run `f` against a persistent thread-local [`EndgameSolver`] whose `node_limit`
/// is set to `node_limit` (preserving the 4 MB transposition table across calls).
#[inline]
pub fn with_thread_local_solver<R>(
    node_limit: u64,
    f: impl FnOnce(&mut EndgameSolver) -> R,
) -> R {
    TLS_SOLVER.with(|cell| {
        let mut solver = cell.borrow_mut();
        solver.node_limit = node_limit;
        f(&mut solver)
    })
}

impl EndgameSolver {
    pub fn new() -> Self {
        Self::with_node_limit(DEFAULT_NODE_LIMIT)
    }

    pub fn with_node_limit(node_limit: u64) -> Self {
        EndgameSolver {
            tt: vec![TtBucket::default(); TT_BUCKETS],
            bounds_cache: vec![BoundsCacheEntry::default(); BOUNDS_CACHE_SIZE],
            context: None,
            bounds_gen: 1,
            tt_gen: 1,
            killers: [[NO_CARD; 2]; 53 * 4],
            node_count: 0,
            node_limit,
            #[cfg(test)]
            prof: ProfStats::default(),
        }
    }

    /// Reset node counter and per-solve killers ONLY, preserving transposition-table
    /// and bounds-cache entries across worlds with identical match scores.
    /// Sound because `canonical_tt_hash` includes match_scores and target_score.
    #[inline]
    pub fn reset_nodes(&mut self) {
        self.node_count = 0;
        self.killers = [[NO_CARD; 2]; 53 * 4];
    }

    /// Bump generation tag for O(1) TT invalidation, clearing only on 8-bit wraparound.
    #[inline]
    fn bump_tt_gen(&mut self) {
        self.tt_gen = self.tt_gen.wrapping_add(1);
        if self.tt_gen == 0 {
            self.tt.fill(TtBucket::default());
            self.tt_gen = 1;
        }
    }

    /// Reset node counter, killers, bounds cache, and invalidate the transposition table in O(1).
    pub fn clear(&mut self) {
        self.bump_tt_gen();
        self.context = None;
        self.bounds_gen = self.bounds_gen.wrapping_add(1);
        if self.bounds_gen == 0 {
            for e in self.bounds_cache.iter_mut() {
                e.key = 0;
            }
            self.bounds_gen = 1;
        }
        self.killers = [[NO_CARD; 2]; 53 * 4];
        self.node_count = 0;
    }

    /// Reuse transpositions and bounds only for identical match scores and rules.
    #[inline]
    fn prepare_solve(&mut self, ctx: &SearchCtx) {
        self.prepare_solve_up_to(ctx, 52);
    }

    /// Reuse transpositions and bounds only for identical match scores and rules,
    /// clearing only killer slots reachable at `cards_rem <= max_cards_rem`.
    #[inline]
    fn prepare_solve_up_to(&mut self, ctx: &SearchCtx, max_cards_rem: usize) {
        let slots = (max_cards_rem.min(52) + 1) * 4;
        self.killers[..slots].fill([NO_CARD; 2]);
        let context = (
            ctx.match_scores,
            ctx.target_score,
            ctx.objective,
            ctx.allow_moon_minus_26,
            ctx.qs_breaks_hearts,
        );
        if self.context != Some(context) {
            if self.context.is_some() {
                self.bump_tt_gen();
            }
            self.context = Some(context);
            self.bounds_gen = self.bounds_gen.wrapping_add(1);
            if self.bounds_gen == 0 {
                for e in self.bounds_cache.iter_mut() {
                    e.key = 0;
                }
                self.bounds_gen = 1;
            }
        }
    }

    #[inline(always)]
    fn record_killer(&mut self, cards_rem: usize, player: usize, card: Card) {
        let c = card.0;
        let slot = &mut self.killers[cards_rem * 4 + player];
        if slot[0] != c {
            slot[1] = slot[0];
            slot[0] = c;
        }
    }

    #[inline(always)]
    fn tt_probe(&self, hash: u64) -> TtProbe {
        let epoch = self.tt_gen;
        let bucket = &self.tt[(hash as usize) & (TT_BUCKETS - 1)];
        let s0 = &bucket.slots[0];
        if s0.epoch == epoch && s0.flag != TT_EMPTY && s0.hash == hash {
            return if s0.flag == TT_EXACT {
                TtProbe::Exact(s0.value, s0.best_card)
            } else {
                TtProbe::KorfLb {
                    value: s0.value,
                    best_card: s0.best_card,
                }
            };
        }
        let s1 = &bucket.slots[1];
        if s1.epoch == epoch && s1.flag != TT_EMPTY && s1.hash == hash {
            return if s1.flag == TT_EXACT {
                TtProbe::Exact(s1.value, s1.best_card)
            } else {
                TtProbe::KorfLb {
                    value: s1.value,
                    best_card: s1.best_card,
                }
            };
        }
        TtProbe::Miss
    }

    #[inline(always)]
    fn tt_store_exact(&mut self, hash: u64, value: [f32; 4], cards_rem: u8, best_card: u8) {
        let epoch = self.tt_gen;
        let bucket = &mut self.tt[(hash as usize) & (TT_BUCKETS - 1)];
        let new_slot = TtSlot {
            hash,
            value,
            cards_rem,
            flag: TT_EXACT,
            best_card,
            epoch,
        };
        let s0_empty = bucket.slots[0].epoch != epoch || bucket.slots[0].flag == TT_EMPTY;
        let s1_empty = bucket.slots[1].epoch != epoch || bucket.slots[1].flag == TT_EMPTY;
        if s0_empty || bucket.slots[0].hash == hash {
            bucket.slots[0] = new_slot;
        } else if s1_empty || bucket.slots[1].hash == hash {
            bucket.slots[1] = new_slot;
        } else if bucket.slots[0].flag != TT_EXACT || cards_rem >= bucket.slots[0].cards_rem {
            // Depth-preferred replacement: demote old deep slot to recent slot.
            bucket.slots[1] = bucket.slots[0];
            bucket.slots[0] = new_slot;
        } else {
            bucket.slots[1] = new_slot;
        }
    }

    /// Store a Korf-pruned node's proven lower bound (`value[player]`) and cutoff
    /// move (`best_card`) without ever overwriting an exact entry.
    #[inline(always)]
    fn tt_store_korf_lb(
        &mut self,
        hash: u64,
        value: [f32; 4],
        player: usize,
        cards_rem: u8,
        best_card: u8,
    ) {
        let epoch = self.tt_gen;
        let bucket = &mut self.tt[(hash as usize) & (TT_BUCKETS - 1)];
        let new_slot = TtSlot {
            hash,
            value,
            cards_rem,
            flag: TT_KORF_LB,
            best_card,
            epoch,
        };
        let s0_live = bucket.slots[0].epoch == epoch && bucket.slots[0].flag != TT_EMPTY;
        let s1_live = bucket.slots[1].epoch == epoch && bucket.slots[1].flag != TT_EMPTY;
        // Never overwrite an exact entry for the same or another position.
        if s0_live && bucket.slots[0].hash == hash {
            if bucket.slots[0].flag == TT_KORF_LB && value[player] >= bucket.slots[0].value[player]
            {
                bucket.slots[0] = new_slot;
            }
            return;
        }
        if s1_live && bucket.slots[1].hash == hash {
            if bucket.slots[1].flag == TT_KORF_LB && value[player] >= bucket.slots[1].value[player]
            {
                bucket.slots[1] = new_slot;
            }
            return;
        }
        if !s0_live {
            bucket.slots[0] = new_slot;
        } else if !s1_live || bucket.slots[1].flag == TT_KORF_LB {
            bucket.slots[1] = new_slot;
        }
    }

    /// Memoized exact 4-seat `(ub[4], lb[4], pair_ub[6])` score-envelope lookup.
    #[inline(always)]
    fn get_bounds(
        &mut self,
        ctx: &SearchCtx,
        hand_points: [u8; 4],
        rem_pts: u8,
        qs_lump: bool,
        queen_mask: u8,
        moon_mask: u8,
    ) -> BoundsCacheEntry {
        // Each hand total fits in five bits. Use spare bits in the first two
        // bytes for recipient restrictions.
        let restricted = if qs_lump { u64::from(queen_mask) } else { 0 };
        let key: u64 = (hand_points[0] as u64)
            | ((hand_points[1] as u64) << 8)
            | ((hand_points[2] as u64) << 16)
            | ((hand_points[3] as u64) << 24)
            | ((rem_pts as u64) << 32)
            | ((qs_lump as u64) << 40)
            | ((restricted & 7) << 5)
            | ((restricted >> 3) << 13)
            | ((moon_mask as u64) << 41)
            | ((self.bounds_gen as u64) << 48);
        let idx = ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> (64 - 12)) as usize;
        let entry = self.bounds_cache[idx];
        if entry.key == key {
            #[cfg(test)]
            {
                self.prof.bounds_hit += 1;
            }
            return entry;
        }
        #[cfg(test)]
        {
            self.prof.bounds_miss += 1;
        }
        let (ub, lb, pair_ub, lex) = compute_bounds(ctx, hand_points, rem_pts, qs_lump, queen_mask, moon_mask);
        let new_entry = BoundsCacheEntry {
            key,
            lex,
            ub,
            lb,
            pair_ub,
        };
        self.bounds_cache[idx] = new_entry;
        new_entry
    }

    /// Exact (or node-limited) utility for **every** legal move at the root,
    /// along with a boolean indicating whether every representative finished within
    /// `node_limit` (`true` = exact Max^n values; `false` = budget exceeded).
    pub fn solve_root_checked(&mut self, state: &EndgameState) -> (Vec<(Card, [f32; 4])>, bool) {
        let player = state.current_player();
        if state.hands[player].is_empty() {
            return (Vec::new(), true);
        }
        let lead_suit = state.lead_suit();
        let legal = legal_moves_with_profile(
            state.hands[player],
            lead_suit,
            state.trick_idx,
            state.hearts_broken,
            state.qs_breaks_hearts,
        );
        let blockers = state.move_blockers();
        let pruned = prune_equivalent_moves(legal, blockers);
        let move_count = pruned.len() as usize;

        let ctx = SearchCtx::new_full(
            state.match_scores,
            state.target_score,
            state.objective,
            state.allow_moon_minus_26,
            state.qs_breaks_hearts,
        );
        self.prepare_solve(&ctx);
        let root_node = NodeState::from_endgame(state);
        let tt_move = if root_node.trick_len == 0 {
            let h = canonical_tt_hash(&root_node, &ctx);
            match self.tt_probe(h) {
                TtProbe::Exact(_, bc) => bc,
                TtProbe::KorfLb { best_card, .. } => best_card,
                TtProbe::Miss => NO_CARD,
            }
        } else {
            NO_CARD
        };
        let killers = self.killers[root_node.all_hands.len() as usize * 4 + player];
        let ordered = order_moves(pruned, &root_node, player, tt_move, killers);

        let mut rep_utils: [Option<[f32; 4]>; 52] = [None; 52];
        let mut all_exact = true;
        for &rep in ordered.iter().take(move_count) {
            let mut child = root_node;
            child.apply_in_place(rep, ctx.qs_breaks_hearts);
            // At root we need exact values for EVERY move (for PIMC averaging), so no Korf bound.
            let (value, exact, _korf_cut) = self.search_node(child, &ctx, 4, 0.0);
            if !exact {
                all_exact = false;
            }
            rep_utils[rep.index()] = Some(value);
        }

        let mut out = Vec::with_capacity(legal.len() as usize);
        for card in legal.iter() {
            let rep = equivalent_representative(card, legal, blockers);
            let value = rep_utils[rep.index()].unwrap_or_else(|| state.terminal_utility());
            out.push((card, value));
        }
        (out, all_exact)
    }

    /// Exact utility for a subset `active_moves` of root legal moves (used by
    /// PIMC pre-screened endgame search). Returns `Some([f32; 52])` storing the
    /// acting seat's exact utility for every move in `active_moves & legal`, or
    /// `None` immediately if any representative exceeds `node_limit`.
    pub fn solve_root_for_moves(
        &mut self,
        state: &EndgameState,
        active_moves: CardSet,
    ) -> Option<[f32; 52]> {
        self.solve_root_until(state, active_moves, &|| false)
    }

    pub(crate) fn solve_root_until(
        &mut self,
        state: &EndgameState,
        active_moves: CardSet,
        expired: &impl Fn() -> bool,
    ) -> Option<[f32; 52]> {
        self.solve_root_with_lut(state, active_moves, None, expired)
    }

    pub(crate) fn solve_root_with_lut(
        &mut self,
        state: &EndgameState,
        active_moves: CardSet,
        lut: Option<&TerminalLut>,
        expired: &impl Fn() -> bool,
    ) -> Option<[f32;52]> {
        let player = state.current_player();
        if state.hands[player].is_empty() {
            return Some([0.0f32; 52]);
        }
        let lead_suit = state.lead_suit();
        let legal = legal_moves_with_profile(
            state.hands[player],
            lead_suit,
            state.trick_idx,
            state.hearts_broken,
            state.qs_breaks_hearts,
        );
        let target = active_moves.intersection(legal);
        if target.is_empty() {
            return Some([0.0f32; 52]);
        }

        let blockers = state.move_blockers();
        let pruned = prune_equivalent_moves(target, blockers);
        let move_count = pruned.len() as usize;

        let mut ctx = SearchCtx::new_full(
            state.match_scores,
            state.target_score,
            state.objective,
            state.allow_moon_minus_26,
            state.qs_breaks_hearts,
        );
        ctx.lut = lut;
        self.prepare_solve(&ctx);
        let root_node = NodeState::from_endgame(state);
        let tt_move = if root_node.trick_len == 0 {
            let h = canonical_tt_hash(&root_node, &ctx);
            match self.tt_probe(h) {
                TtProbe::Exact(_, bc) => bc,
                TtProbe::KorfLb { best_card, .. } => best_card,
                TtProbe::Miss => NO_CARD,
            }
        } else {
            NO_CARD
        };
        let killers = self.killers[root_node.all_hands.len() as usize * 4 + player];
        let ordered = order_moves(pruned, &root_node, player, tt_move, killers);

        let mut rep_vals = [0.0f32; 52];
        for &rep in ordered.iter().take(move_count) {
            if expired() {
                return None;
            }
            let mut child = root_node;
            child.apply_in_place(rep, ctx.qs_breaks_hearts);
            let (value, exact, _korf_cut) = self.search_node_until(child, &ctx, 4, 0.0, expired);
            if !exact {
                return None;
            }
            rep_vals[rep.index()] = value[player];
        }

        let mut out = [0.0f32; 52];
        for card in target.iter() {
            let rep = equivalent_representative(card, target, blockers);
            out[card.index()] = rep_vals[rep.index()];
        }
        Some(out)
    }

    /// Solve the exact Max^n utility vector of `state` under a temporary
    /// `node_limit` (used for 2-trick exact DD leaf cutoffs in rollouts).
    /// Returns `Some([f32; 4])` iff exact within `node_limit`, else `None`.
    pub fn solve_value_fast(
        &mut self,
        state: &EndgameState,
        node_limit: u64,
    ) -> Option<[f32; 4]> {
        let prev_limit = self.node_limit;
        self.node_limit = node_limit;
        self.node_count = 0;
        let lut_key = (
            state.match_scores,
            state.target_score,
            state.objective,
            state.allow_moon_minus_26,
        );
        let (val, exact) = TLS_FAST_LUT.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.as_ref().is_none_or(|(k, _)| *k != lut_key) {
                *slot = Some((
                    lut_key,
                    TerminalLut::new(
                        state.match_scores,
                        state.target_score,
                        state.objective,
                        state.allow_moon_minus_26,
                    ),
                ));
            }
            let lut = &slot.as_ref().unwrap().1;
            let mut ctx = SearchCtx::new_full(
                state.match_scores,
                state.target_score,
                state.objective,
                state.allow_moon_minus_26,
                state.qs_breaks_hearts,
            );
            ctx.lut = Some(lut);
            let node = NodeState::from_endgame(state);
            self.prepare_solve_up_to(&ctx, node.all_hands.len() as usize);
            let (val, exact, _korf_cut) = self.search_node(node, &ctx, 4, 0.0);
            (val, exact)
        });
        self.node_limit = prev_limit;
        if exact {
            Some(val)
        } else {
            None
        }
    }

    /// Exact (or node-limited) utility for **every** legal move at the
    /// root, in ascending card order.
    pub fn solve_root(&mut self, state: &EndgameState) -> Vec<(Card, [f32; 4])> {
        self.solve_root_checked(state).0
    }

    /// The completed optimal move and utility vector; None if the budget
    /// prevents an exact root solve or there are no legal root actions.
    pub fn best_move(&mut self, state: &EndgameState) -> Option<(Card, [f32; 4])> {
        let (results, complete) = self.solve_root_checked(state);
        if !complete { return None; }
        let player = state.current_player();
        let mut best: Option<(Card, [f32; 4])> = None;
        for (card, value) in results {
            let better = match best {
                None => true,
                Some((_, best_value)) => prefers(value, best_value, player),
            };
            if better {
                best = Some((card, value));
            }
        }
        best
    }

    /// Convenience wrapper kept for internal/unit-test compatibility.
    #[allow(dead_code)]
    fn search(&mut self, state: &EndgameState) -> ([f32; 4], bool) {
        let ctx = SearchCtx::new_full(
            state.match_scores,
            state.target_score,
            state.objective,
            state.allow_moon_minus_26,
            state.qs_breaks_hearts,
        );
        self.prepare_solve(&ctx);
        let node = NodeState::from_endgame(state);
        let (val, exact, _) = self.search_node(node, &ctx, 4, 0.0);
        (val, exact)
    }

    /// Core Max^n search with in-place forced-move unrolling, memoized 4-seat
    /// `(ub, lb)` envelope, Parent-UB pruning, 4-seat LB-Korf shallow pruning,
    /// canonical TT with hash moves & Korf-LB slots, and per-seat 2-slot killers.
    ///
    /// Returns `(utility_vector, exact, korf_pruned)`:
    /// - `exact == false` means `node_limit` was exceeded.
    /// - `korf_pruned == true` means this node exited early because
    ///   `V(node)[korf_parent] < korf_parent_best` is mathematically proven
    ///   (via Parent-UB or 4-seat LB-Korf), so parent strictly rejects this subtree.
    fn search_node(
        &mut self,
        node: NodeState,
        ctx: &SearchCtx,
        korf_parent: u8,
        korf_parent_best: f32,
    ) -> ([f32; 4], bool, bool) {
        self.search_node_until(node, ctx, korf_parent, korf_parent_best, &|| false)
    }

    fn search_node_until(
        &mut self,
        mut node: NodeState,
        ctx: &SearchCtx,
        korf_parent: u8,
        korf_parent_best: f32,
        expired: &impl Fn() -> bool,
    ) -> ([f32; 4], bool, bool) {
        // In-place forced-move unrolling loop: handles terminal, zero-point,
        // last-trick O(1), mid-trick final-points, and single-move chains
        // without recursion overhead.
        loop {
            self.node_count += 1;
            if self.node_count & 255 == 0 && expired() {
                return ([0.0; 4], false, false);
            }
            #[cfg(test)]
            {
                self.prof.by_tlen[node.trick_len as usize] += 1;
                let b = ((node.all_hands.len() as usize) / 4).min(7);
                self.prof.by_tricks_bucket[b] += 1;
            }

            // 1. Terminal: no cards anywhere and no trick in progress.
            if node.all_hands.is_empty() && node.trick_len == 0 {
                return (
                    ctx.terminal(node.hand_points),
                    true,
                    false,
                );
            }

            // 2. Zero-point shortcut: no penalty points remain in hands or current trick.
            let hands_have_pts = (node.all_hands.0 & POINTS_BITS) != 0;
            if !hands_have_pts && node.trick_pts == 0 {
                #[cfg(test)]
                { self.prof.zero_pts += 1; }
                return (
                    ctx.terminal(node.hand_points),
                    true,
                    false,
                );
            }

            // 3. Last-trick O(1) resolution: at a trick boundary or mid-last-trick
            //    when every remaining seat holds exactly 1 card.
            let rem_cards = node.all_hands.len();
            if node.trick_len == 0 && rem_cards == 4 {
                if node.hands[0].len() == 1
                    && node.hands[1].len() == 1
                    && node.hands[2].len() == 1
                    && node.hands[3].len() == 1
                {
                    #[cfg(test)]
                    { self.prof.last_trick += 1; }
                    let leader = node.trick_leader as usize;
                    let c0 = node.hands[leader].first().unwrap();
                    let c1 = node.hands[(leader + 1) & 3].first().unwrap();
                    let c2 = node.hands[(leader + 2) & 3].first().unwrap();
                    let c3 = node.hands[(leader + 3) & 3].first().unwrap();
                    let (winner, pts) = resolve_trick(leader, [c0, c1, c2, c3]);
                    let mut final_pts = node.hand_points;
                    final_pts[winner] += pts;
                    return (
                        ctx.terminal(final_pts),
                        true,
                        false,
                    );
                }
            } else if node.trick_len > 0 && rem_cards == (4 - node.trick_len as u32) {
                let mut all_one = true;
                let mut k = node.trick_len as usize;
                while k < 4 {
                    let s = ((node.trick_leader as usize) + k) & 3;
                    if node.hands[s].len() != 1 {
                        all_one = false;
                        break;
                    }
                    k += 1;
                }
                if all_one {
                    #[cfg(test)]
                    { self.prof.last_trick += 1; }
                    let mut win_rank = node.trick_win_rank;
                    let mut win_seat = node.trick_win_seat as usize;
                    let mut pts = node.trick_pts;
                    let lead_u8 = node.trick_lead_suit;
                    let mut k = node.trick_len as usize;
                    while k < 4 {
                        let s = ((node.trick_leader as usize) + k) & 3;
                        let c = node.hands[s].first().unwrap();
                        pts += c.points();
                        if c.suit() as u8 == lead_u8 && c.rank_u8() > win_rank {
                            win_rank = c.rank_u8();
                            win_seat = s;
                        }
                        k += 1;
                    }
                    let mut final_pts = node.hand_points;
                    final_pts[win_seat] += pts;
                    return (
                        ctx.terminal(final_pts),
                        true,
                        false,
                    );
                }
            }

            // 4. Node budget check.
            if self.node_count > self.node_limit {
                return (
                    ctx.terminal(node.hand_points),
                    false,
                    false,
                );
            }

            // 4b. O(1) Forced-sweep shortcut at trick boundary: if the leader's lowest card
            //     in every suit they hold strictly outranks all opponents' cards in that suit,
            //     the leader wins every remaining trick regardless of move order and takes all
            //     remaining penalty points. 100% exact.
            if node.trick_len == 0 && rem_cards >= 8 {
                let leader = node.trick_leader as usize;
                let lh = node.hands[leader].0;
                if lh != 0 {
                    let opp = node.all_hands.0 ^ lh;
                    let mut sweeps = true;
                    for s in 0..4 {
                        let sm = 0x1fffu64 << (s * 13);
                        let h = lh & sm;
                        let u = opp & sm;
                        if h != 0 && u != 0 && h.trailing_zeros() <= 63 - u.leading_zeros() {
                            sweeps = false;
                            break;
                        }
                    }
                    if sweeps {
                        let mut raw = node.hand_points;
                        let rem_pts = (node.all_hands.0 & (POINTS_BITS & !QS_BIT)).count_ones() as u8
                            + if (node.all_hands.0 & QS_BIT) != 0 { 13 } else { 0 };
                        raw[leader] += rem_pts;
                        return (ctx.terminal(raw), true, false);
                    }
                }
            }

            let player = node.current_player();
            let hand = node.hands[player];
            if hand.is_empty() {
                return (
                    ctx.terminal(node.hand_points),
                    true,
                    false,
                );
            }

            // 5. Mid-trick final-points shortcut: 4th seat to play, hands have 0 points
            // left, and only the current trick's points remain! Outcome is decided in O(1).
            if !hands_have_pts && node.trick_len == 3 {
                #[cfg(test)]
                { self.prof.mid_final_pts += 1; }
                let lead = Suit::from_u8(node.trick_lead_suit);
                let follow = hand.suit_mask(lead);
                let mut pts_cur_winner = node.hand_points;
                pts_cur_winner[node.trick_win_seat as usize] += node.trick_pts;
                let u_duck =
                    ctx.terminal(pts_cur_winner);

                if follow.is_empty() {
                    return (u_duck, true, false);
                }
                let suit_bits = follow.suit_bits(lead);
                let max_follow_rank = (15 - suit_bits.leading_zeros()) as u8;
                let min_follow_rank = suit_bits.trailing_zeros() as u8;
                if max_follow_rank < node.trick_win_rank {
                    return (u_duck, true, false);
                }
                let mut pts_me = node.hand_points;
                pts_me[player] += node.trick_pts;
                let u_win = ctx.terminal(pts_me);
                if min_follow_rank > node.trick_win_rank {
                    return (u_win, true, false);
                }
                // Player can choose either to win or to duck the last points of the hand!
                return if prefers(u_win, u_duck, player) {
                    (u_win, true, false)
                } else {
                    (u_duck, true, false)
                };
            }

            let lead_suit = node.lead_suit();
            let legal = legal_moves_with_profile(hand, lead_suit, node.trick_idx, node.hearts_broken, ctx.qs_breaks_hearts);
            if legal.is_empty() {
                return (
                    ctx.terminal(node.hand_points),
                    true,
                    false,
                );
            }

            let blockers = node.move_blockers(player);
            let mut pruned = prune_equivalent_moves(legal, blockers);
            let mut move_count = pruned.len() as usize;
            if move_count > 1 {
                pruned = prune_symmetric_suits(pruned, &node, player);
                move_count = pruned.len() as usize;
            }

            // 6. Single-move shortcut: advance in-place without recursion or TT overhead.
            //    Note: forced moves make no choices, so `V(root_of_chain) == V(end_of_chain)`
            //    and `korf_parent` remains valid for Parent-UB (always) and LB-Korf (when != player).
            if move_count == 1 {
                #[cfg(test)]
                { self.prof.forced_single += 1; }
                let card = pruned.first().unwrap();
                node.apply_in_place(card, ctx.qs_breaks_hearts);
                continue;
            }

            // 7. Transposition table lookup (at trick boundaries AND mid-trick when rem_cards >= 6)
            //    BEFORE bounds lookup so exact TT hits return immediately!
            let at_boundary = node.trick_len == 0;
            let use_tt = at_boundary || rem_cards >= 6;
            let hash = if use_tt {
                canonical_tt_hash(&node, ctx)
            } else {
                0
            };
            let mut tt_move = NO_CARD;
            let mut tt_korf_val: Option<[f32; 4]> = None;
            if use_tt {
                match self.tt_probe(hash) {
                    TtProbe::Exact(val, _) => {
                        #[cfg(test)]
                        { self.prof.tt_exact_hit += 1; }
                        return (val, true, false);
                    }
                    TtProbe::KorfLb { value, best_card } => {
                        tt_move = best_card;
                        tt_korf_val = Some(value);
                    }
                    TtProbe::Miss => {
                        #[cfg(test)]
                        { self.prof.tt_miss += 1; }
                    }
                }
            }

            // 8. Memoized exact 4-seat `(ub[4], lb[4], pair_ub[6])` score-envelope lookup,
            //    with locked-trick-winner mid-trick point assignment whenever the current
            //    trick's points are already mathematically locked onto one seat!
            let (eff_hp, eff_rem_pts, eff_qs_lump, eff_moon_mask) =
                effective_bounds_key(&node, player);
            let queen_mask = if !eff_qs_lump {
                0
            } else if ctx.lut.is_some() {
                feasible_queen_winners(&node)
            } else {
                0b1111
            };
            let bounds = self.get_bounds(
                ctx,
                eff_hp,
                eff_rem_pts,
                eff_qs_lump,
                queen_mask,
                eff_moon_mask,
            );
            let ub = bounds.ub;
            let lb = bounds.lb;

            // 8a. Constant-outcome / guaranteed-winner O(1) shortcut:
            //     If every feasible terminal allocation yields identical utilities
            //     (e.g. a seat has already locked a guaranteed match win), return immediately.
            if ub == lb {
                #[cfg(test)]
                { self.prof.const_outcome += 1; }
                return (ub, true, false);
            }

            // 8b. Parent-UB O(1) subtree cutoff (sound even when `player == korf_parent`):
            //     Since `V(node)[korf_parent] <= ub[korf_parent]`, if `ub[korf_parent] < korf_parent_best`
            //     then parent strictly rejects this branch without expanding any children!
            if korf_parent < 4 && ub[korf_parent as usize] + CUTOFF_EPS < korf_parent_best {
                #[cfg(test)]
                { self.prof.parent_ub_cut += 1; }
                return ([0.0; 4], true, true);
            }

            // Precompute exact 4-seat Pairwise LB-Korf threshold (`pair_ub[player][korf_parent]`).
            // Strictly tighter than `100 - lb[q1] - lb[q2]` because it eliminates double-counting
            // of remaining penalty points and Q♠ across the two non-acting seats!
            let korf_sum_active = korf_parent < 4 && (korf_parent as usize) != player;
            let korf_limit = if korf_sum_active {
                bounds.pair_ub[PAIR_IDX[player][korf_parent as usize]] + CUTOFF_EPS
            } else {
                0.0
            };

            // Instant O(1) Korf cutoff using previously proven TT lower bound!
            if let Some(value) = tt_korf_val {
                if korf_sum_active && value[player] + korf_parent_best > korf_limit {
                    #[cfg(test)]
                    { self.prof.tt_korf_cut += 1; }
                    return (value, true, true);
                }
                #[cfg(test)]
                { self.prof.tt_korf_hit_nocut += 1; }
            }

            let cards_rem = rem_cards as usize;
            let killers = self.killers[cards_rem * 4 + player];
            let ordered = order_moves(pruned, &node, player, tt_move, killers);

            let mut best = [0.0f32; 4];
            let mut best_card = NO_CARD;
            let mut have_best = false;
            let mut exact = true;
            let mut korf_pruned = false;

            #[cfg(test)]
            {
                self.prof.branch_nodes += 1;
                self.prof.moves_total += move_count as u64;
            }
            #[cfg(test)]
            let mut tried = 0usize;
            for &card in ordered.iter().take(move_count) {
                #[cfg(test)]
                {
                    tried += 1;
                }
                let mut child = node;
                child.apply_in_place(card, ctx.qs_breaks_hearts);

                // Pass parent bound once we have a baseline (enables Parent-UB for all children
                // and exact Pairwise LB-Korf whenever the child's acting seat != player).
                let (c_kp, c_kb) = if have_best {
                    (player as u8, best[player])
                } else {
                    (4u8, 0.0f32)
                };

                let (value, child_exact, child_korf_cut) =
                    self.search_node_until(child, ctx, c_kp, c_kb, expired);
                if !child_exact && expired() {
                    return ([0.0; 4], false, false);
                }
                exact = exact && child_exact;

                if !child_korf_cut {
                    if !have_best || prefers(value, best, player) {
                        best = value;
                        best_card = card.0;
                        have_best = true;
                    }
                }

                // Exact Pairwise 4-Seat LB-Korf shallow cutoff against our parent!
                if korf_sum_active && have_best && best[player] + korf_parent_best > korf_limit {
                    self.record_killer(cards_rem, player, card);
                    korf_pruned = true;
                    #[cfg(test)]
                    {
                        self.prof.korf_cuts += 1;
                        if tried == 1 { self.prof.first_move_cuts += 1; }
                    }
                    break;
                }

                // Every reachable child payoff lies in this seat’s terminal envelope.
                if have_best && best == bounds.lex[player] {
                    self.record_killer(cards_rem, player, card);
                    #[cfg(test)]
                    {
                        self.prof.ub_cuts += 1;
                        if tried == 1 { self.prof.first_move_cuts += 1; }
                    }
                    break;
                }

                if self.node_count > self.node_limit {
                    exact = false;
                    break;
                }
            }
            #[cfg(test)]
            {
                self.prof.moves_tried += tried as u64;
            }

            if !korf_pruned && best_card != NO_CARD {
                self.record_killer(cards_rem, player, Card(best_card));
            }

            if use_tt && exact {
                let depth_prio = ((cards_rem as u8) << 1) | (at_boundary as u8);
                if !korf_pruned {
                    self.tt_store_exact(hash, best, depth_prio, best_card);
                } else if have_best {
                    self.tt_store_korf_lb(hash, best, player, depth_prio, best_card);
                }
            }
            return (best, exact, korf_pruned);
        }
    }
}

// ---------------------------------------------------------------------------
// Provably Sound Exact 4-Seat Score-Envelope Bounds (UB + LB + Pairwise UB)
// ---------------------------------------------------------------------------

/// Compute the 4-bit mask of seats that can still shoot the moon (`raw_hand_points == 26`)
/// from an effective `(hand_points, rem_pts)` state.
#[inline(always)]
fn moon_mask_from_pts(hand_points: [u8; 4], rem_pts: u8) -> u8 {
    let mut nz_count = 0u8;
    let mut sole = 0usize;
    let mut i = 0usize;
    while i < 4 {
        if hand_points[i] > 0 {
            nz_count += 1;
            sole = i;
        }
        i += 1;
    }
    if nz_count == 0 && rem_pts == 26 {
        0b1111u8
    } else if nz_count == 1 && hand_points[sole] + rem_pts == 26 {
        1u8 << sole
    } else {
        0u8
    }
}

/// Derive the tightest exact `(eff_hp, eff_rem_pts, eff_qs_lump, eff_moon_mask)` key
/// for `node`: if points are on the table mid-trick (`trick_len > 0 && trick_pts > 0`)
/// and the winner of the current trick is already mathematically locked, credit those
/// points immediately to the locked winner!
#[inline(always)]
fn effective_bounds_key(node: &NodeState, player: usize) -> ([u8; 4], u8, bool, u8) {
    let hands_pts = node.all_hands.points();
    let qs_in_hands = (node.all_hands.0 & QS_BIT) != 0;

    if node.trick_len == 0 {
        let mask = moon_mask_from_pts(node.hand_points, hands_pts);
        return (node.hand_points, hands_pts, qs_in_hands, mask);
    }

    if node.trick_pts > 0 {
        let lead = Suit::from_u8(node.trick_lead_suit);
        let win_shift = node.trick_win_rank + 1;
        let mut can_overtake = false;
        let mut k = node.trick_len as usize;
        while k < 4 {
            let s = ((node.trick_leader as usize) + k) & 3;
            let s_bits = node.hands[s].suit_bits(lead);
            if win_shift < 13 && (s_bits >> win_shift) != 0 {
                can_overtake = true;
                break;
            }
            k += 1;
        }
        if !can_overtake {
            // `trick_win_seat` is 100% locked to take `trick_pts`!
            let mut hp = node.hand_points;
            hp[node.trick_win_seat as usize] =
                hp[node.trick_win_seat as usize].saturating_add(node.trick_pts);
            let mask = moon_mask_from_pts(hp, hands_pts);
            return (hp, hands_pts, qs_in_hands, mask);
        }

        // At 4th seat (`trick_len == 3`), if `player` MUST follow suit and their lowest
        // card in `lead_suit` strictly beats `trick_win_rank`, `player` is locked to win!
        if node.trick_len == 3 {
            let follow_bits = node.hands[player].suit_bits(lead);
            if follow_bits != 0 {
                let min_rank = follow_bits.trailing_zeros() as u8;
                if min_rank > node.trick_win_rank {
                    let mut hp = node.hand_points;
                    let extra_heart = if lead == Suit::Hearts { 1u8 } else { 0u8 };
                    hp[player] = hp[player]
                        .saturating_add(node.trick_pts)
                        .saturating_add(extra_heart);
                    let rem = hands_pts.saturating_sub(extra_heart);
                    let mask = moon_mask_from_pts(hp, rem);
                    return (hp, rem, qs_in_hands, mask);
                }
            }
        }
    }

    let rem_pts = hands_pts + node.trick_pts;
    let qs_lump = qs_in_hands || node.trick_pts >= 13;
    let mut mask = moon_mask_from_pts(node.hand_points, rem_pts);
    if mask != 0 && node.trick_pts > 0 {
        // Any seat that already played into this point-bearing trick and is NOT
        // currently winning it cannot win `trick_pts`, so cannot shoot the moon.
        let mut j = 0usize;
        while j < node.trick_len as usize {
            let s = ((node.trick_leader as usize) + j) & 3;
            if s != node.trick_win_seat as usize {
                mask &= !(1u8 << s);
            }
            j += 1;
        }
    }
    (node.hand_points, rem_pts, qs_lump, mask)
}

/// When the queen is on the table, a seat that has already lost the
/// trick or cannot follow above its current winner cannot receive her.
fn feasible_queen_winners(node: &NodeState) -> u8 {
    if node.trick_pts < 13 {
        return 0b1111;
    }
    let lead = Suit::from_u8(node.trick_lead_suit);
    let mut mask = 1 << node.trick_win_seat;
    for offset in node.trick_len as usize..4 {
        let seat = (node.trick_leader as usize + offset) % 4;
        if node.hands[seat].suit_bits(lead) >> (node.trick_win_rank + 1) != 0 {
            mask |= 1 << seat;
        }
    }
    mask
}

/// Compute 100.000% mathematically exact 4-seat `(ub[4], lb[4], pair_ub[6])` bounds
/// over all feasible allocations of `rem_pts` remaining penalty points, accounting for:
/// * Live moon possibilities (`moon_mask`).
/// * Exact 13-point Q♠ lump parity when `qs_lump` is true.
/// * Exact pairwise sum ceiling `pair_ub[i][j] = max(u[i] + u[j])` (eliminates
///   double-counting of remaining penalty points and Q♠ across the two non-acting seats).
fn compute_bounds(
    ctx: &SearchCtx,
    hand_points: [u8; 4],
    rem_pts: u8,
    qs_lump: bool,
    queen_mask: u8,
    moon_mask: u8,
) -> ([f32; 4], [f32; 4], [f32; 6], [[f32; 4]; 4]) {
    if rem_pts == 0 {
        let u = ctx.terminal(hand_points);
        let pair_ub = [
            u[0] + u[1],
            u[0] + u[2],
            u[0] + u[3],
            u[1] + u[2],
            u[1] + u[3],
            u[2] + u[3],
        ];
        return (u, u, pair_ub, [u; 4]);
    }

    let mut lex = [[f32::NEG_INFINITY; 4]; 4];
    let mut ub = [0.0f32; 4];
    let mut lb = [MAX_UTILITY; 4];
    let mut pair_ub = [0.0f32; 6];

    if qs_lump && rem_pts >= 13 {
        let h = rem_pts - 13;
        let mut q_seat = 0usize;
        while q_seat < 4 {
            if queen_mask & (1 << q_seat)==0 {q_seat+=1;continue;}
            let mut hp_q = hand_points;
            hp_q[q_seat] = hp_q[q_seat].saturating_add(13);
            enumerate_exact_bounds(
                ctx,
                hp_q,
                h,
                moon_mask,
                &mut ub,
                &mut lb,
                &mut pair_ub,
                &mut lex,
            );
            q_seat += 1;
        }
    } else {
        enumerate_exact_bounds(
            ctx,
            hand_points,
            rem_pts,
            moon_mask,
            &mut ub,
            &mut lb,
            &mut pair_ub,
            &mut lex,
        );
    }

    (ub, lb, pair_ub, lex)
}

/// Exact enumeration of all 4-seat partitions of `rem` points added to `hp`,
/// folding into `(ub, lb, pair_ub)`. Respects `moon_mask` (skips unreachable
/// 26-pt moon partitions for seats already excluded mid-trick).
#[inline]
fn enumerate_exact_bounds(
    ctx: &SearchCtx,
    hp: [u8; 4],
    rem: u8,
    moon_mask: u8,
    ub: &mut [f32; 4],
    lb: &mut [f32; 4],
    pair_ub: &mut [f32; 6],
    lex: &mut [[f32; 4]; 4],
) {
    let base = [
        ctx.match_scores[0].saturating_add(hp[0] as i16),
        ctx.match_scores[1].saturating_add(hp[1] as i16),
        ctx.match_scores[2].saturating_add(hp[2] as i16),
        ctx.match_scores[3].saturating_add(hp[3] as i16),
    ];
    let r = rem as i16;
    let check_moon = (hp[0] as i16 + r >= 26)
        || (hp[1] as i16 + r >= 26)
        || (hp[2] as i16 + r >= 26)
        || (hp[3] as i16 + r >= 26);

    let mut d0 = 0i16;
    while d0 <= r {
        let r1 = r - d0;
        let s0 = base[0].saturating_add(d0);
        let mut d1 = 0i16;
        while d1 <= r1 {
            let r2 = r1 - d1;
            let s1 = base[1].saturating_add(d1);
            let mut d2 = 0i16;
            while d2 <= r2 {
                let d3 = r2 - d2;
                let pts = [hp[0]+d0 as u8,hp[1]+d1 as u8,hp[2]+d2 as u8,hp[3]+d3 as u8];
                let cached = ctx.lut.and_then(|l| l.get(pts));
                let u = if let Some(v) = cached {
                    if check_moon && pts.iter().enumerate().any(|(s,&p)| p==26 && moon_mask & (1<<s)==0) {
                        d2+=1;
                        continue;
                    }
                    v
                } else if check_moon {
                    let p0 = hp[0].saturating_add(d0 as u8);
                    let p1 = hp[1].saturating_add(d1 as u8);
                    let p2 = hp[2].saturating_add(d2 as u8);
                    let p3 = hp[3].saturating_add(d3 as u8);
                    if p0 == 26 {
                        if (moon_mask & 1) == 0 {
                            d2 += 1;
                            continue;
                        }
                        ctx.moon_utils[0]
                    } else if p1 == 26 {
                        if (moon_mask & 2) == 0 {
                            d2 += 1;
                            continue;
                        }
                        ctx.moon_utils[1]
                    } else if p2 == 26 {
                        if (moon_mask & 4) == 0 {
                            d2 += 1;
                            continue;
                        }
                        ctx.moon_utils[2]
                    } else if p3 == 26 {
                        if (moon_mask & 8) == 0 {
                            d2 += 1;
                            continue;
                        }
                        ctx.moon_utils[3]
                    } else {
                        match_scores_utility_for(
                            [s0, s1, base[2].saturating_add(d2), base[3].saturating_add(d3)],
                            ctx.target_score,
                            ctx.objective,
                        )
                    }
                } else {
                    match_scores_utility_for(
                        [s0, s1, base[2].saturating_add(d2), base[3].saturating_add(d3)],
                        ctx.target_score,
                        ctx.objective,
                    )
                };
                for (seat, ceiling) in lex.iter_mut().enumerate() {
                    if prefers(u, *ceiling, seat) { *ceiling = u; }
                }
                if u[0] > ub[0] { ub[0] = u[0]; }
                if u[1] > ub[1] { ub[1] = u[1]; }
                if u[2] > ub[2] { ub[2] = u[2]; }
                if u[3] > ub[3] { ub[3] = u[3]; }
                if u[0] < lb[0] { lb[0] = u[0]; }
                if u[1] < lb[1] { lb[1] = u[1]; }
                if u[2] < lb[2] { lb[2] = u[2]; }
                if u[3] < lb[3] { lb[3] = u[3]; }
                let p01 = u[0] + u[1];
                if p01 > pair_ub[0] { pair_ub[0] = p01; }
                let p02 = u[0] + u[2];
                if p02 > pair_ub[1] { pair_ub[1] = p02; }
                let p03 = u[0] + u[3];
                if p03 > pair_ub[2] { pair_ub[2] = p03; }
                let p12 = u[1] + u[2];
                if p12 > pair_ub[3] { pair_ub[3] = p12; }
                let p13 = u[1] + u[3];
                if p13 > pair_ub[4] { pair_ub[4] = p13; }
                let p23 = u[2] + u[3];
                if p23 > pair_ub[5] { pair_ub[5] = p23; }
                d2 += 1;
            }
            d1 += 1;
        }
        d0 += 1;
    }
}

/// Convenience wrapper for unit-test compatibility (computes `ub[player]` without Q♠ lump info).
#[allow(dead_code)]
#[inline]
fn upper_bound_for(
    ctx: &SearchCtx,
    hand_points: [u8; 4],
    player: usize,
    rem_pts: u8,
) -> f32 {
    let moon_mask = moon_mask_from_pts(hand_points, rem_pts);
    compute_bounds(ctx, hand_points, rem_pts, false, 15, moon_mask).0[player]
}

// ---------------------------------------------------------------------------
// Move Ordering (TT Hash Move + Per-Seat 2-Slot Killers + DD Heuristics)
// ---------------------------------------------------------------------------

/// Order the (<= 13) pruned moves to maximise Max^n and Pairwise LB-Korf cutoffs:
/// * TT hash move (`tt_move`) goes FIRST!
/// * Per-seat 2-slot killer moves (`killers[0]`, `killers[1]`) go NEXT!
/// * If `player` is a live moon shooter (`hand_points[player] > 0`, sole scorer):
///   reverse ordering — high cards / winning cards first!
/// * Otherwise (normal):
///   - leading: double-dummy safe ducks (opponent holds higher card in suit)
///     before forced winners; non-hearts before hearts; avoid leading Q♠ into own win;
///   - following suit: highest ducking card first, then cheapest winner
///     (or highest card first in 4th seat when the trick currently has 0 pts);
///     dump Q♠ immediately if an unplayed seat behind holds K♠/A♠;
///   - void: Q♠ first, then hearts high-to-low, then other cards high-to-low.
#[inline]
fn order_moves(
    pruned: CardSet,
    node: &NodeState,
    player: usize,
    tt_move: u8,
    killers: [u8; 2],
) -> [Card; 13] {
    let mut moves = [Card::TWO_CLUBS; 13];
    let mut keys = [(0i32, 0i32, 0u8); 13];
    let n = pruned.len() as usize;

    let lead_suit = node.lead_suit();
    let win_rank = node.trick_win_rank;

    // Detect if `player` is a live moon shooter.
    let shooting_moon = node.hand_points[player] > 0
        && node.hand_points[(player + 1) & 3] == 0
        && node.hand_points[(player + 2) & 3] == 0
        && node.hand_points[(player + 3) & 3] == 0;

    let fourth_clean = node.trick_len == 3 && node.trick_pts == 0;
    let opp_hands = CardSet(node.all_hands.0 ^ node.hands[player].0);

    // Precompute whether any unplayed seat behind holds K♠ or A♠ (for Q♠ follow-suit dumping).
    let unplayed_hi_spades = if lead_suit == Some(Suit::Spades) && node.trick_len < 3 {
        let mut bits = 0u16;
        let mut k = (node.trick_len as usize) + 1;
        while k < 4 {
            let s = ((node.trick_leader as usize) + k) & 3;
            bits |= node.hands[s].suit_bits(Suit::Spades);
            k += 1;
        }
        (bits >> 11) != 0
    } else {
        false
    };

    let mut idx = 0usize;
    for card in pruned.iter() {
        let key = if card.0 == tt_move {
            (-20, 0, card.0)
        } else if card.0 == killers[0] {
            (-12, 0, card.0)
        } else if card.0 == killers[1] {
            (-11, 0, card.0)
        } else if shooting_moon {
            match lead_suit {
                None => (0, -(card.rank_u8() as i32), card.0), // lead high winners
                Some(suit) if card.suit() == suit => {
                    let rank = card.rank_u8() as i32;
                    if card.rank_u8() > win_rank {
                        (0, -rank, card.0) // overtake with high card first
                    } else {
                        (1, rank, card.0) // dump lowest loser if forced to lose
                    }
                }
                Some(_) => {
                    // Void while shooting moon: never slough points first; discard lowest non-point.
                    let rank = card.rank_u8() as i32;
                    if card.is_queen_spades() {
                        (3, 0, card.0)
                    } else if card.is_heart() {
                        (2, rank, card.0)
                    } else {
                        (0, rank, card.0)
                    }
                }
            }
        } else {
            match lead_suit {
                None => {
                    // Double-dummy lead ordering: prefer cards an opponent can overtake (safe duck),
                    // non-hearts before hearts, and avoid leading Q♠ unless opponents hold K♠/A♠.
                    let suit = card.suit();
                    let opp_suit = opp_hands.suit_bits(suit);
                    let r = card.rank_u8();
                    let opp_higher = r < 12 && (opp_suit >> (r + 1)) != 0;
                    if card.is_queen_spades() {
                        if opp_higher {
                            (0, 10, card.0)
                        } else {
                            (4, 10, card.0)
                        }
                    } else {
                        let tier = (if card.is_heart() { 1 } else { 0 })
                            + (if opp_higher { 0 } else { 2 });
                        (tier, r as i32, card.0)
                    }
                }
                Some(suit) if card.suit() == suit => {
                    let rank = card.rank_u8() as i32;
                    let below = card.rank_u8() < win_rank;
                    if card.is_queen_spades() {
                        if below || unplayed_hi_spades {
                            (-1, 0, card.0) // safely shed Q♠!
                        } else {
                            (3, 0, card.0) // avoid eating Q♠ ourselves!
                        }
                    } else if fourth_clean {
                        // 4th seat on a clean 0-pt trick: shed highest card first.
                        if below {
                            (0, -rank, card.0)
                        } else {
                            (1, -rank, card.0)
                        }
                    } else if below {
                        (0, -rank, card.0) // highest ducking card first
                    } else {
                        (1, rank, card.0) // cheapest winning card next
                    }
                }
                Some(_) => {
                    let rank = card.rank_u8() as i32;
                    if card.is_queen_spades() {
                        (0, 0, card.0)
                    } else if card.is_heart() {
                        (1, -rank, card.0)
                    } else {
                        (2, -rank, card.0)
                    }
                }
            }
        };
        moves[idx] = card;
        keys[idx] = key;
        idx += 1;
    }

    // Insertion sort on the key tuples (n <= 13, zero allocation).
    let mut i = 1usize;
    while i < n {
        let mut j = i;
        while j > 0 && keys[j] < keys[j - 1] {
            keys.swap(j, j - 1);
            moves.swap(j, j - 1);
            j -= 1;
        }
        i += 1;
    }
    moves
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::belief::CompletedTrick;
    use crate::core::card::{PassDirection, Suit};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    fn card(s: &str) -> Card {
        Card::parse(s).unwrap_or_else(|| panic!("bad card {s}"))
    }

    fn cs(cards: &[&str]) -> CardSet {
        let mut set = CardSet::EMPTY;
        for s in cards {
            set.insert(card(s));
        }
        set
    }

    fn state(
        hands: [CardSet; 4],
        trick_leader: u8,
        trick_len: u8,
        trick_cards: [Card; 4],
        trick_idx: u8,
        hearts_broken: bool,
        hand_points: [u8; 4],
        match_scores: [i16; 4],
    ) -> EndgameState {
        EndgameState {
            hands,
            trick_leader,
            trick_len,
            trick_cards,
            trick_idx,
            hearts_broken,
            hand_points,
            match_scores,
            target_score: 100,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
        }
    }

    fn dummy_trick() -> [Card; 4] {
        [Card::TWO_CLUBS; 4]
    }

    /// Brute-force unpruned Max^n oracle returning `(value, unique_equilibrium)`.
    /// In general-sum Max^n, `value` is order-independent whenever no player
    /// faces two tied optimal moves with differing utilities for other players.
    fn oracle_search(st: &EndgameState) -> ([f32; 4], bool) {
        let all_hands = st.hands[0]
            .union(st.hands[1])
            .union(st.hands[2])
            .union(st.hands[3]);
        if all_hands.is_empty() && st.trick_len == 0 {
            return (st.terminal_utility(), true);
        }
        let player = st.current_player();
        if st.hands[player].is_empty() {
            return (st.terminal_utility(), true);
        }
        let legal = legal_moves_with_profile(st.hands[player], st.lead_suit(), st.trick_idx, st.hearts_broken, st.qs_breaks_hearts);
        let mut best = [0.0f32; 4];
        let mut have_best = false;
        let mut unique = true;
        let mut vals = Vec::new();
        for c in legal.iter() {
            let child = st.apply(c);
            let (v, uq) = oracle_search(&child);
            unique = unique && uq;
            if !have_best || prefers(v, best, player) {
                best = v;
                have_best = true;
            }
            vals.push(v);
        }
        // Check if any move ties `best[player]` while producing a different vector for another seat.
        for v in vals {
            if (v[player] - best[player]).abs() <= 1e-3 {
                let differs = (0..4).any(|q| (v[q] - best[q]).abs() > 1e-3);
                if differs {
                    unique = false;
                }
            }
        }
        (best, unique)
    }

    // -- prune_equivalent_moves -------------------------------------------

    #[test]
    fn prune_collapses_adjacent_clubs_and_hearts() {
        let legal = cs(&["2C", "3C", "4C", "2H", "3H", "9D"]);
        let pruned = prune_equivalent_moves(legal, legal);
        assert!(pruned.contains(card("2C")));
        assert!(!pruned.contains(card("3C")));
        assert!(!pruned.contains(card("4C")));
        assert!(pruned.contains(card("2H")));
        assert!(!pruned.contains(card("3H")));
        assert!(pruned.contains(card("9D")));
        assert_eq!(pruned.len(), 3);
    }

    #[test]
    fn prune_keeps_cards_separated_by_a_live_card() {
        let legal = cs(&["2C", "4C"]);
        let all = cs(&["2C", "3C", "4C"]);
        let pruned = prune_equivalent_moves(legal, all);
        assert_eq!(pruned, legal);
    }

    #[test]
    fn prune_collapses_far_ranks_with_nothing_between() {
        let legal = cs(&["2C", "9C"]);
        let pruned = prune_equivalent_moves(legal, legal);
        assert_eq!(pruned, cs(&["2C"]));
    }

    #[test]
    fn prune_never_collapses_across_queen_spades() {
        let legal = cs(&["JS", "QS", "KS"]);
        let pruned = prune_equivalent_moves(legal, legal);
        assert_eq!(pruned, legal, "J♠, Q♠, K♠ must all survive");

        let legal = cs(&["JS", "KS"]);
        let all = cs(&["JS", "QS", "KS"]);
        assert_eq!(prune_equivalent_moves(legal, all), legal);

        let legal = cs(&["QS", "KS"]);
        assert_eq!(prune_equivalent_moves(legal, legal), legal);
    }

    #[test]
    fn prune_keeps_lowest_of_each_run_and_rep_mapping_agrees() {
        let all = cs(&["2C", "3C", "5C", "6C", "7C"]);
        let legal = cs(&["3C", "6C", "7C"]);
        let pruned = prune_equivalent_moves(legal, all);
        assert_eq!(pruned, cs(&["3C", "6C"]));
        for c in legal.iter() {
            let rep = equivalent_representative(c, legal, all);
            assert!(pruned.contains(rep), "{c:?} -> {rep:?} not kept");
        }
        assert_eq!(equivalent_representative(card("3C"), legal, all), card("3C"));
        assert_eq!(equivalent_representative(card("7C"), legal, all), card("6C"));
    }

    // -- zero-point shortcut ----------------------------------------------

    #[test]
    fn zero_point_remaining_shortcut_is_o1() {
        let st = state(
            [
                cs(&["2C", "2D", "2S", "3C"]),
                cs(&["4C", "4D", "4S", "5C"]),
                cs(&["6C", "6D", "6S", "5D"]),
                cs(&["7C", "7D", "7S", "6S"]),
            ],
            0,
            0,
            dummy_trick(),
            9,
            false,
            [3, 0, 0, 0],
            [80, 80, 80, 80],
        );
        let mut solver = EndgameSolver::new();
        let (value, exact) = solver.search(&st);
        assert!(exact);
        assert_eq!(solver.node_count, 1, "shortcut must not search any trick");
        assert_eq!(
            value,
            hand_outcome_utility([80, 80, 80, 80], [3, 0, 0, 0], 100)
        );
    }

    // -- Q♠ avoidance (2 tricks, mid-trick) --------------------------------

    #[test]
    fn solver_finds_only_move_that_dumps_queen_spades() {
        let st = state(
            [
                cs(&["2D"]),
                cs(&["3D"]),
                cs(&["2S"]),
                cs(&["QS", "AD"]),
            ],
            0,
            3,
            [card("2C"), card("3C"), card("4C"), Card::TWO_CLUBS],
            11,
            false,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        );
        let mut solver = EndgameSolver::new();
        let (best, value) = solver.best_move(&st).expect("completed exact solve");
        assert_eq!(best, card("QS"));
        let hero = 3usize;
        assert!(value[hero] > hand_outcome_utility([0, 0, 0, 0], [0, 0, 0, 13], 100)[hero]);
        let results = solver.solve_root(&st);
        assert_eq!(results.len(), 2);
        let ad_value = results
            .iter()
            .find(|(c, _)| *c == card("AD"))
            .unwrap()
            .1;
        assert!(value[hero] > ad_value[hero]);
    }

    // -- Q♠ avoidance (3 tricks, mid-trick) --------------------------------

    #[test]
    fn solver_finds_only_move_that_dumps_queen_spades_three_tricks() {
        let st = state(
            [
                cs(&["5C", "2D"]),
                cs(&["6C", "3D"]),
                cs(&["3S", "4S"]),
                cs(&["QS", "AD", "2S"]),
            ],
            0,
            3,
            [card("2C"), card("3C"), card("4C"), Card::TWO_CLUBS],
            10,
            false,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        );
        let mut solver = EndgameSolver::new();
        let (best, value) = solver.best_move(&st).expect("completed exact solve");
        assert_eq!(best, card("QS"));
        let hero = 3usize;
        for (c, v) in solver.solve_root(&st) {
            if c != card("QS") {
                assert!(
                    value[hero] > v[hero],
                    "QS dump must strictly beat {c:?}"
                );
            }
        }
    }

    // -- Moon shot (2 tricks, boundary) ------------------------------------

    #[test]
    fn solver_stops_moon_shot_by_leading_hearts() {
        let st = state(
            [cs(&["AH", "2D"]), cs(&["AD", "AS"]), cs(&["QH", "3S"]), cs(&["QS", "4S"])],
            0,
            0,
            dummy_trick(),
            11,
            true,
            [0, 11, 0, 0],
            [50, 50, 50, 50],
        );
        let mut solver = EndgameSolver::new();
        let (best, value) = solver.best_move(&st).expect("completed exact solve");
        assert_eq!(best, card("AH"));
        let results = solver.solve_root(&st);
        let two_d = results
            .iter()
            .find(|(c, _)| *c == card("2D"))
            .unwrap()
            .1;
        assert!(value[0] > two_d[0], "A♥ lead must beat the moon line");
        assert_eq!(value, hand_outcome_utility([50, 50, 50, 50], [15, 11, 0, 0], 100));
        assert_eq!(two_d, hand_outcome_utility([50, 50, 50, 50], [0, 26, 0, 0], 100));
    }

    // -- CardGames.io rule: Q♠ does not break hearts ------------------------

    #[test]
    fn queen_spades_does_not_break_hearts() {
        let st = state(
            [
                cs(&["2D"]),
                cs(&["3D"]),
                cs(&["AS"]),
                cs(&["QS", "AD"]),
            ],
            0,
            3,
            [card("2C"), card("3C"), card("4C"), Card::TWO_CLUBS],
            11,
            false,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        );
        let after_qs = st.apply(card("QS"));
        assert!(!after_qs.hearts_broken, "Q♠ must NOT break hearts");
        let mut hashes = std::collections::HashSet::new();
        let mut solver = EndgameSolver::new();
        let first = SearchCtx::new_full(st.match_scores, 75, st.objective, false, false);
        let mut second = SearchCtx::new_full(st.match_scores, 75, st.objective, true, false);
        second.scores_hash = first.scores_hash;
        solver.prepare_solve(&first);
        solver.tt_store_exact(123, [0.; 4], 5, 0);
        assert!(matches!(solver.tt_probe(123), TtProbe::Exact(..)));
        solver.prepare_solve(&second);
        assert!(matches!(solver.tt_probe(123), TtProbe::Miss));
        for minus in [false, true] {
            for queen_break in [false, true] {
                let state = EndgameState {
                    allow_moon_minus_26: minus,
                    qs_breaks_hearts: queen_break,
                    ..st
                };
                let ctx =
                    SearchCtx::new_full(st.match_scores, 75, st.objective, minus, queen_break);
                let mut node = NodeState::from_endgame(&state);
                assert!(hashes.insert(canonical_tt_hash(&node, &ctx)));
                node.apply_in_place(card("QS"), ctx.qs_breaks_hearts);
                assert_eq!(node.hearts_broken, queen_break);
                assert_eq!(state.apply(card("QS")).hearts_broken, queen_break);
            }
        }
        let after_heart = state(
            [
                cs(&["2D"]),
                cs(&["3D"]),
                cs(&["AS"]),
                cs(&["2H", "AD"]),
            ],
            0,
            3,
            [card("2C"), card("3C"), card("4C"), Card::TWO_CLUBS],
            11,
            false,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        )
        .apply(card("2H"));
        assert!(after_heart.hearts_broken);
        let legal = legal_moves(
            cs(&["2H", "3H", "2D"]),
            None,
            11,
            after_qs.hearts_broken,
        );
        assert_eq!(legal, cs(&["2D"]));
    }

    // -- solve_root expansion over equivalent moves -------------------------

    #[test]
    fn solve_root_expands_equivalent_moves() {
        let st = state(
            [
                cs(&["2C", "3C"]),
                cs(&["4C", "5D"]),
                cs(&["6C", "5S"]),
                cs(&["7C", "6S"]),
            ],
            0,
            0,
            dummy_trick(),
            12,
            true,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        );
        let mut solver = EndgameSolver::new();
        let results = solver.solve_root(&st);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, card("2C"));
        assert_eq!(results[1].0, card("3C"));
        assert_eq!(results[0].1, results[1].1);
    }

    // -- from_determinized ---------------------------------------------------

    #[test]
    fn from_determinized_copies_view_fields() {
        let view = PlayerView {
            seat: 2,
            hand: cs(&["2C"]),
            initial_hand: cs(&["2C"]),
            pass_dir: PassDirection::Hold,
            passed_out: CardSet::EMPTY,
            passed_to: None,
            received: CardSet::EMPTY,
            received_from: None,
            played: cs(&["3C"]),
            played_by: [cs(&["3C"]), CardSet::EMPTY, CardSet::EMPTY, CardSet::EMPTY],
            void_mask: [0; 4],
            hand_sizes: [1, 1, 1, 1],
            only_penalty_trick0: [false; 4],
            trick_idx: 12,
            trick_leader: 1,
            trick_cards: [card("3C"), card("4C"), Card::TWO_CLUBS, Card::TWO_CLUBS],
            trick_len: 2,
            hearts_broken: true,
            hand_points: [1, 2, 3, 4],
            match_scores: [10, 20, 30, 40],
            target_score: 100,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            history: [CompletedTrick::default(); 13],
            history_len: 12,
        };
        let hands = [
            cs(&["2C"]),
            cs(&["5C"]),
            cs(&["6C"]),
            cs(&["7C"]),
        ];
        let st = EndgameState::from_determinized(&view, hands);
        assert_eq!(st.hands, hands);
        assert_eq!(st.trick_leader, 1);
        assert_eq!(st.trick_len, 2);
        assert_eq!(st.trick_cards, view.trick_cards);
        assert_eq!(st.trick_idx, 12);
        assert!(st.hearts_broken);
        assert_eq!(st.hand_points, [1, 2, 3, 4]);
        assert_eq!(st.match_scores, [10, 20, 30, 40]);
        assert_eq!(st.target_score, 100);
        assert_eq!(st.current_player(), 3);
        assert_eq!(st.lead_suit(), Some(Suit::Clubs));
    }

    // -- TT reuse / match-score poisoning ------------------------------------

    #[test]
    fn transposition_table_reuse_is_consistent_and_score_aware() {
        let mk = |scores: [i16; 4]| {
            state(
                [cs(&["AH", "2D"]), cs(&["AD", "AS"]), cs(&["QH", "3S"]), cs(&["QS", "4S"])],
                0,
                0,
                dummy_trick(),
                11,
                true,
                [0, 11, 0, 0],
                scores,
            )
        };
        let mut solver = EndgameSolver::new();
        let (best1, v1) = solver.best_move(&mk([50, 50, 50, 50])).expect("completed exact solve");
        let nodes1 = solver.node_count;
        let (best2, v2) = solver.best_move(&mk([50, 50, 50, 50])).expect("completed exact solve");
        assert_eq!(best1, best2);
        assert_eq!(v1, v2);
        assert!(solver.node_count > nodes1);
        let (_, v3) = solver.best_move(&mk([0, 90, 90, 90])).expect("completed exact solve");
        assert_ne!(v1, v3);
    }

    // -- node limit -----------------------------------------------------------

    #[test]
    fn node_limit_still_returns_every_move() {
        let st = state(
            [
                cs(&["5C", "2D"]),
                cs(&["6C", "3D"]),
                cs(&["AS", "KS"]),
                cs(&["QS", "AD", "2S"]),
            ],
            0,
            3,
            [card("2C"), card("3C"), card("4C"), Card::TWO_CLUBS],
            10,
            false,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        );
        let mut solver = EndgameSolver::with_node_limit(1);
        let results = solver.solve_root(&st);
        assert!(EndgameSolver::with_node_limit(1).best_move(&st).is_none(),
            "an exhausted budget must not produce a provably optimal move");
        assert_eq!(results.len(), 3, "every legal move must be reported");
        for (_, v) in &results {
            assert!(v.iter().all(|u| u.is_finite()));
        }
    }

    // -- terminal state --------------------------------------------------------

    #[test]
    fn terminal_state_returns_hand_outcome_utility() {
        let st = state(
            [CardSet::EMPTY; 4],
            0,
            0,
            dummy_trick(),
            13,
            true,
            [5, 0, 0, 21],
            [90, 90, 90, 90],
        );
        let mut solver = EndgameSolver::new();
        assert!(solver.solve_root(&st).is_empty());
        assert!(solver.best_move(&st).is_none());
        assert_eq!(st.terminal_utility(), hand_outcome_utility([90, 90, 90, 90], [5, 0, 0, 21], 100));
    }

    // -- v4 soundness tests ----------------------------------------------------

    #[test]
    fn upper_bound_soundness_exhaustive_fuzz() {
        // Verify on 20,000 random (match_scores, hand_points, rem_pts) combinations
        // that `upper_bound_for + BOUND_EPSILON >= true_max` across EVERY integer
        // partition of `rem_pts` into 4 seats (including moons!).
        let mut rng = SmallRng::seed_from_u64(0xDEAD_BEEF_1234_5678);
        for case in 0..20_000 {
            let match_scores = [
                rng.gen_range(0..=99i16),
                rng.gen_range(0..=99i16),
                rng.gen_range(0..=99i16),
                rng.gen_range(0..=99i16),
            ];
            let rem_pts = rng.gen_range(1..=10u8);
            let max_already = 26 - rem_pts;
            let mut hand_points = [0u8; 4];
            let mut left = max_already;
            if rng.gen_bool(0.25) {
                // Live moon candidate case
                let m = rng.gen_range(0..4);
                hand_points[m] = left;
            } else {
                for p in 0..3 {
                    let take = if left == 0 { 0 } else { rng.gen_range(0..=left) };
                    hand_points[p] = take;
                    left -= take;
                }
                hand_points[3] = left;
            }

            let ctx = SearchCtx::new(match_scores, 100);
            let mut true_max = [0.0f32; 4];

            // Exhaustively enumerate ALL 4-seat partitions of `rem_pts`.
            for d0 in 0..=rem_pts {
                for d1 in 0..=(rem_pts - d0) {
                    for d2 in 0..=(rem_pts - d0 - d1) {
                        let d3 = rem_pts - d0 - d1 - d2;
                        let pts = [
                            hand_points[0] + d0,
                            hand_points[1] + d1,
                            hand_points[2] + d2,
                            hand_points[3] + d3,
                        ];
                        let u = hand_outcome_utility(match_scores, pts, 100);
                        for p in 0..4 {
                            if u[p] > true_max[p] {
                                true_max[p] = u[p];
                            }
                        }
                    }
                }
            }

            for p in 0..4 {
                let ub = upper_bound_for(&ctx, hand_points, p, rem_pts);
                assert!(
                    ub + BOUND_EPSILON >= true_max[p],
                    "case {case}: seat {p} UB={ub} < true_max={} for match={match_scores:?} hp={hand_points:?} rem={rem_pts}",
                    true_max[p]
                );
            }
        }
    }

    #[test]
    fn canonical_tt_hash_respects_cd_and_cds_suit_symmetry() {
        let ctx = SearchCtx::new([30, 45, 60, 75], 100);

        // Swap Clubs <-> Diamonds while Q♠ is live -> MUST produce identical hash!
        let st_a = state(
            [cs(&["2C", "KD", "QS"]), cs(&["9C", "4D", "2S"]), cs(&["AC", "3H", "AS"]), cs(&["5D", "JH", "7S"])],
            1, 0, dummy_trick(), 10, true, [2, 0, 5, 0], [30, 45, 60, 75],
        );
        let st_b = state(
            [cs(&["2D", "KC", "QS"]), cs(&["9D", "4C", "2S"]), cs(&["AD", "3H", "AS"]), cs(&["5C", "JH", "7S"])],
            1, 0, dummy_trick(), 10, true, [2, 0, 5, 0], [30, 45, 60, 75],
        );
        assert_eq!(
            canonical_tt_hash(&NodeState::from_endgame(&st_a), &ctx),
            canonical_tt_hash(&NodeState::from_endgame(&st_b), &ctx),
        );

        // Relative rank invariance: {2C, 9C, AC} == {4C, 7C, TC}
        let st_c = state(
            [cs(&["4C", "KD", "QS"]), cs(&["7C", "4D", "2S"]), cs(&["TC", "3H", "AS"]), cs(&["5D", "JH", "7S"])],
            1, 0, dummy_trick(), 10, true, [2, 0, 5, 0], [30, 45, 60, 75],
        );
        assert_eq!(
            canonical_tt_hash(&NodeState::from_endgame(&st_a), &ctx),
            canonical_tt_hash(&NodeState::from_endgame(&st_c), &ctx),
        );

        // Swap Spades <-> Clubs once Q♠ is GONE -> MUST produce identical hash!
        let st_no_qs_1 = state(
            [cs(&["2C", "KD", "3S"]), cs(&["9C", "4D", "8S"]), cs(&["AC", "3H", "AS"]), cs(&["5D", "JH", "7S"])],
            2, 0, dummy_trick(), 10, true, [13, 0, 2, 0], [30, 45, 60, 75],
        );
        let st_no_qs_2 = state(
            [cs(&["2S", "KD", "3C"]), cs(&["9S", "4D", "8C"]), cs(&["AS", "3H", "AC"]), cs(&["5D", "JH", "7C"])],
            2, 0, dummy_trick(), 10, true, [13, 0, 2, 0], [30, 45, 60, 75],
        );
        assert_eq!(
            canonical_tt_hash(&NodeState::from_endgame(&st_no_qs_1), &ctx),
            canonical_tt_hash(&NodeState::from_endgame(&st_no_qs_2), &ctx),
        );
    }

    #[test]
    fn solver_matches_unpruned_oracle_on_random_3_trick_endgames() {
        let mut rng = SmallRng::seed_from_u64(0xCAFE_BABE_9999);
        let mut solver = EndgameSolver::new();

        for trial in 0..478 {
            let mut deck: Vec<Card> = CardSet::FULL.iter().collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(0..=i);
                deck.swap(i, j);
            }
            let mut hands = [CardSet::EMPTY; 4];
            for p in 0..4 {
                for k in 0..3 {
                    hands[p].insert(deck[p * 3 + k]);
                }
            }
            let rem_pts =
                hands[0].points() + hands[1].points() + hands[2].points() + hands[3].points();
            let already = 26u8.saturating_sub(rem_pts);
            let mut hand_points = [0u8; 4];
            if rng.gen_bool(0.2) {
                hand_points[rng.gen_range(0..4)] = already;
            } else {
                let mut left = already;
                for p in 0..3 {
                    let t = if left == 0 { 0 } else { rng.gen_range(0..=left) };
                    hand_points[p] = t;
                    left -= t;
                }
                hand_points[3] = left;
            }
            let match_scores = if trial < 200 {
                // Diverse non-terminal & mid-match scores (rare ties!)
                [
                    rng.gen_range(0..=72i16),
                    rng.gen_range(0..=72i16),
                    rng.gen_range(0..=72i16),
                    rng.gen_range(0..=72i16),
                ]
            } else {
                // High-tension endgame scores near 100
                [
                    rng.gen_range(60..=98i16),
                    rng.gen_range(60..=98i16),
                    rng.gen_range(60..=98i16),
                    rng.gen_range(60..=98i16),
                ]
            };
            let leader = rng.gen_range(0..4u8);
            let hb = rng.gen_bool(0.75);
            let mut st = state(hands, leader, 0, dummy_trick(), 10, hb, hand_points, match_scores);
            if trial >= 350 {
                st.target_score = 75;
                st.match_scores = match_scores.map(|s| s - 26);
                st.qs_breaks_hearts = trial % 2 == 0;
                st.allow_moon_minus_26 = trial % 4 < 2;
            }

            st.objective = match trial % 3 {
                0 => MatchObjective::WinnerTakeAll,
                1 => MatchObjective::PlayOkPairwise,
                _ => MatchObjective::PlayOkSharedFirst,
            };
            let (oracle_v, _) = oracle_search(&st);
            let (fast_v, exact) = solver.search(&st);
            assert!(exact, "trial {trial} should finish exact");
            assert_eq!(fast_v, oracle_v, "trial {trial}");
            let actor = st.current_player();
            let legal = legal_moves_with_profile(hands[actor], None, 10, hb, st.qs_breaks_hearts);
            let values = solver.solve_root_for_moves(&st, legal).expect("must be exact");
            for c in legal.iter() {
                let (expected, _) = oracle_search(&st.apply(c));
                assert_eq!(values[c.index()], expected[actor], "trial {trial} move {c:?}");
            }
        }
    }

    fn gen_random_endgame(rng: &mut SmallRng, tricks: usize, trial: usize) -> EndgameState {
        let mut deck: Vec<Card> = CardSet::FULL.iter().collect();
        for i in (1..deck.len()).rev() {
            let j = rng.gen_range(0..=i);
            deck.swap(i, j);
        }
        let mut hands = [CardSet::EMPTY; 4];
        for p in 0..4 {
            for k in 0..tricks {
                hands[p].insert(deck[p * tricks + k]);
            }
        }
        let rem_pts =
            hands[0].points() + hands[1].points() + hands[2].points() + hands[3].points();
        let already = 26u8.saturating_sub(rem_pts);
        let mut hand_points = [0u8; 4];
        if rng.gen_bool(0.20) {
            hand_points[rng.gen_range(0..4)] = already;
        } else {
            let mut left = already;
            for p in 0..3 {
                let t = if left == 0 {
                    0
                } else {
                    rng.gen_range(0..=left)
                };
                hand_points[p] = t;
                left -= t;
            }
            hand_points[3] = left;
        }
        let match_scores = match trial % 4 {
            0 | 1 => [
                rng.gen_range(0..=72i16),
                rng.gen_range(0..=72i16),
                rng.gen_range(0..=72i16),
                rng.gen_range(0..=72i16),
            ],
            2 => [
                rng.gen_range(60..=98i16),
                rng.gen_range(60..=98i16),
                rng.gen_range(60..=98i16),
                rng.gen_range(60..=98i16),
            ],
            _ => {
                // Tied-score tension
                let base = rng.gen_range(35..=85i16);
                [
                    base,
                    base,
                    base.saturating_add(rng.gen_range(0..=15)),
                    base.saturating_sub(rng.gen_range(0..=10)),
                ]
            }
        };
        let leader = rng.gen_range(0..4u8);
        let hb = rng.gen_bool(0.85);
        state(
            hands,
            leader,
            0,
            dummy_trick(),
            (13 - tricks) as u8,
            hb,
            hand_points,
            match_scores,
        )
    }

    #[test]
    fn queen_recipient_mask_covers_every_legal_finish() {
        fn check(st: EndgameState, mask: u8, start_trick: u8) {
            if st.trick_idx != start_trick {
                assert_ne!(mask & (1 << st.trick_leader), 0);
                return;
            }
            let p = st.current_player();
            for card in
                legal_moves(st.hands[p], st.lead_suit(), st.trick_idx, st.hearts_broken).iter()
            {
                check(st.apply(card), mask, start_trick);
            }
        }
        let mut rng = SmallRng::seed_from_u64(0x5fade);
        let mut restricted = 0;
        for i in 0..500 {
            let mut st = gen_random_endgame(&mut rng, 4, i);
            while st.trick_idx == 9 {
                let p = st.current_player();
                let legal =
                    legal_moves(st.hands[p], st.lead_suit(), st.trick_idx, st.hearts_broken);
                let card = if legal.has_qs() {
                    Card::QUEEN_SPADES
                } else {
                    legal.first().unwrap()
                };
                st = st.apply(card);
                let node = NodeState::from_endgame(&st);
                if st.trick_len > 0 && node.trick_pts >= 13 {
                    let mask = feasible_queen_winners(&node);
                    check(st, mask, st.trick_idx);
                    restricted += usize::from(mask != 15);
                }
            }
        }
        assert!(restricted > 10);
    }

    #[test]
    fn timed_root_discards_partial_action_vectors() {
        let mut rng = SmallRng::seed_from_u64(0x17dd);
        let state = gen_random_endgame(&mut rng, 5, 0);
        let player = state.current_player();
        let legal = legal_moves_with_profile(
            state.hands[player],
            None,
            state.trick_idx,
            state.hearts_broken,
            state.qs_breaks_hearts,
        );
        let mut solver = EndgameSolver::new();
        let polls = std::cell::Cell::new(0);
        let result = solver.solve_root_until(&state, legal, &|| {
            polls.set(polls.get() + 1);
            polls.get() >= 2
        });
        assert!(result.is_none());
        solver.reset_nodes();
        assert!(solver.solve_root_for_moves(&state, legal).is_some());
    }

    #[test]
    fn terminal_lut_matches_all_physical_outcomes() {
        for (scores, target) in [
            ([0; 4], 75),
            ([38, 56, 43, 71], 75),
            ([-24, 32, 78, 32], 75),
            ([96, 3, 22, 55], 100),
        ] {
            for obj in [
                MatchObjective::WinnerTakeAll,
                MatchObjective::PlayOkSharedFirst,
                MatchObjective::PlayOkPairwise,
            ] {
                for minus in [false, true] {
                    let lut = TerminalLut::new(scores, target, obj, minus);
                    for a in 0..=26 {
                        for b in 0..=26 - a {
                            for c in 0..=26 - a - b {
                                let pts = [a, b, c, 26 - a - b - c];
                                let u = lut.get(pts);
                                if pts.iter().any(|&p| p >= 13) {
                                    assert_eq!(
                                        u.unwrap().map(f32::to_bits),
                                        hand_outcome_utility_with_rules(
                                            scores, pts, target, obj, minus
                                        )
                                        .map(f32::to_bits)
                                    );
                                } else {
                                    assert!(u.is_none());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lut_root_matches_oracle_two_to_five_tricks() {
        let mut rng = SmallRng::seed_from_u64(0x1705);
        let mut solver = EndgameSolver::new();
        for tricks in 2..=5 {
            let mut tested = 0;
            for trial in 0..16 {
                let mut state = gen_random_endgame(&mut rng, tricks, trial);
                state.target_score = 75;
                state.allow_moon_minus_26 = true;
                state.qs_breaks_hearts = true;
                let p = state.current_player();
                let legal = legal_moves(state.hands[p], None, state.trick_idx, state.hearts_broken);
                let lut = TerminalLut::new(state.match_scores, 75, state.objective, true);
                solver.clear();
                let vals = solver
                    .solve_root_with_lut(&state, legal, Some(&lut), &|| false)
                    .unwrap();
                for c in legal.iter() {
                    let (v, unique) = oracle_search(&state.apply(c));
                    if unique {
                        assert!(
                            (vals[c.index()] - v[p]).abs() < 1e-3,
                            "tricks {tricks} trial {trial} card {c:?}"
                        );
                        tested += 1;
                    }
                }
            }
            assert!(tested > 0, "no unique oracle actions with {tricks} tricks");
        }
    }

    #[test]
    #[ignore]
    fn bench_endgame_6_and_7_tricks() {
        use std::time::Instant;
        for &(tricks, count) in &[(6usize, 40usize), (7usize, 40usize)] {
            for &cap in &[400_000u64, 900_000u64] {
                let mut rng = SmallRng::seed_from_u64(0x2026_0000 + (tricks as u64) * 1000);
                let mut solved = 0usize;
                let mut total_nodes = 0u64;
                let mut solved_nodes = 0u64;
                let mut solver = EndgameSolver::with_node_limit(cap);
                let t0 = Instant::now();
                let mut per_deal = Vec::new();
                for trial in 0..count {
                    let st = gen_random_endgame(&mut rng, tricks, trial);
                    solver.clear();
                    let (_res, exact) = solver.solve_root_checked(&st);
                    total_nodes += solver.node_count;
                    let rem_pts = st.all_remaining().points();
                    let qs = (st.all_remaining().0 & QS_BIT) != 0;
                    per_deal.push((solver.node_count, trial, exact, rem_pts, qs, st.match_scores, st.hand_points));
                    if exact {
                        solved += 1;
                        solved_nodes += solver.node_count;
                    }
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mean_all = total_nodes as f64 / count as f64;
                let mean_solved = if solved > 0 {
                    solved_nodes as f64 / solved as f64
                } else {
                    0.0
                };
                println!(
                    "[BENCH] {tricks}-trick ({} cards), cap={cap}: solved={solved}/{count} ({:.1}%), mean_nodes={mean_all:.0}, mean_solved_nodes={mean_solved:.0}, total_ms={elapsed_ms:.1}ms",
                    tricks * 4,
                    100.0 * solved as f64 / count as f64
                );
                if tricks == 6 && cap == 900_000 {
                    println!("  PROF6: {:?}", solver.prof);
                    per_deal.sort_by(|a, b| b.0.cmp(&a.0));
                    for (nodes, trial, exact, rem_pts, qs, ms, hp) in per_deal.iter().take(10) {
                        println!(
                            "  top6 trial={trial:2} nodes={nodes:7} exact={exact} rem={rem_pts:2} qs={qs:<5} ms={ms:?} hp={hp:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn empty_queen_envelope_has_no_attainable_ceiling() {
        let ctx = SearchCtx::new_full([0; 4], 75, crate::core::rules::MatchObjective::PlayOkSharedFirst, true, true);
        let mut solver = EndgameSolver::new();
        let unrestricted = solver.get_bounds(&ctx, [13, 0, 0, 0], 13, true, 15, 1);
        let empty = solver.get_bounds(&ctx, [13, 0, 0, 0], 13, true, 0, 1);
        assert_ne!(empty.key, unrestricted.key);
        assert_eq!(empty.lex, [[f32::NEG_INFINITY; 4]; 4]);
        assert!(unrestricted.lex.iter().flatten().all(|u| u.is_finite()));
    }

    #[test]
    fn bounds_envelope_soundness_fuzz() {
        let mut rng = SmallRng::seed_from_u64(0x1234_5678_9ABC_DEF0);
        for case in 0..400 {
            let lo = if case % 11 == 0 { -26i16 } else { 0i16 };
            let ms = [
                rng.gen_range(lo..=98i16),
                rng.gen_range(lo..=98i16),
                rng.gen_range(lo..=98i16),
                rng.gen_range(lo..=98i16),
            ];
            let qs_lump = case % 2 == 0;
            let rem_pts = if qs_lump {
                rng.gen_range(13..=20u8)
            } else {
                rng.gen_range(1..=10u8)
            };
            let already = 26u8.saturating_sub(rem_pts);
            let mut hp = [0u8; 4];
            if case % 5 == 0 {
                hp[rng.gen_range(0..4)] = already;
            } else {
                let mut left = already;
                for p in 0..3 {
                    let t = if left == 0 { 0 } else { rng.gen_range(0..=left) };
                    hp[p] = t;
                    left -= t;
                }
                hp[3] = left;
            }
            let target = if case % 7 == 0 { 75u16 } else { 100u16 };
            let obj = if case % 3 == 0 {
                crate::core::rules::MatchObjective::PlayOkPairwise
            } else {
                crate::core::rules::MatchObjective::WinnerTakeAll
            };
            let allow_minus = case % 4 == 0;
            let ctx = SearchCtx::new_full(ms, target, obj, allow_minus, allow_minus);
            let moon_mask = moon_mask_from_pts(hp, rem_pts);
            let (ub, lb, pair_ub, lex) = compute_bounds(&ctx, hp, rem_pts, qs_lump, 15, moon_mask);

            // Independently verify over all feasible allocations via hand_outcome_utility_with_rules.
            let mut true_max = [0.0f32; 4];
            let mut true_min = [MAX_UTILITY; 4];
            let mut allocations = Vec::new();
            let mut true_pair = [0.0f32; 6];

            let mut check_alloc = |final_hp: [u8; 4]| {
                let u = crate::core::utility::hand_outcome_utility_with_rules(
                    ms,
                    final_hp,
                    target,
                    obj,
                    allow_minus,
                );
                allocations.push(u);
                for p in 0..4 {
                    if u[p] > true_max[p] {
                        true_max[p] = u[p];
                    }
                    if u[p] < true_min[p] {
                        true_min[p] = u[p];
                    }
                }
                let pairs = [
                    u[0] + u[1],
                    u[0] + u[2],
                    u[0] + u[3],
                    u[1] + u[2],
                    u[1] + u[3],
                    u[2] + u[3],
                ];
                for idx in 0..6 {
                    if pairs[idx] > true_pair[idx] {
                        true_pair[idx] = pairs[idx];
                    }
                }
            };

            if qs_lump {
                let h = rem_pts - 13;
                for q in 0..4 {
                    for d0 in 0..=h {
                        for d1 in 0..=(h - d0) {
                            for d2 in 0..=(h - d0 - d1) {
                                let d3 = h - d0 - d1 - d2;
                                let mut f = [hp[0] + d0, hp[1] + d1, hp[2] + d2, hp[3] + d3];
                                f[q] += 13;
                                check_alloc(f);
                            }
                        }
                    }
                }
            } else {
                for d0 in 0..=rem_pts {
                    for d1 in 0..=(rem_pts - d0) {
                        for d2 in 0..=(rem_pts - d0 - d1) {
                            let d3 = rem_pts - d0 - d1 - d2;
                            check_alloc([hp[0] + d0, hp[1] + d1, hp[2] + d2, hp[3] + d3]);
                        }
                    }
                }
            }

            for p in 0..4 {
                let mut maximum = allocations[0];
                for &u in &allocations[1..] {
                    if prefers(u, maximum, p) {
                        maximum = u;
                    }
                }
                assert_eq!(lex[p], maximum);
                assert!(
                    (ub[p] - true_max[p]).abs() < 1e-5,
                    "case {case} ub[{p}]: got {} vs true {}",
                    ub[p],
                    true_max[p]
                );
                assert!(
                    (lb[p] - true_min[p]).abs() < 1e-5,
                    "case {case} lb[{p}]: got {} vs true {}",
                    lb[p],
                    true_min[p]
                );
            }
            for idx in 0..6 {
                assert!(
                    (pair_ub[idx] - true_pair[idx]).abs() < 1e-5,
                    "case {case} pair_ub[{idx}]: got {} vs true {}",
                    pair_ub[idx],
                    true_pair[idx]
                );
            }
        }
    }

    #[test]
    fn mid_trick_final_trick_uses_playok75_rules_and_moon_choice() {
        let card = |s: &str| Card::parse(s).unwrap();
        // Trick 12 (final trick), mid-trick (trick_len == 1):
        // Seat 0 led A♥ (1 pt in trick_pts), seats 1,2,3 hold 2♣, 2♦, 2♠ -> seat 0 wins trick
        // for 26 pts total (moon!). At [90, 80, 85, 88] target 100 under PlayOkPairwise + allow_moon_minus_26,
        // seat 0's optimal moon branch is +26 to opponents -> utility [50.0, 0.0, 0.0, 0.0] (NOT WTA 100.0!).
        let st = EndgameState {
            hands: [
                CardSet::EMPTY,
                cs(&["2C"]),
                cs(&["2D"]),
                cs(&["2S"]),
            ],
            trick_idx: 12,
            trick_leader: 0,
            trick_cards: [card("AH"), Card::TWO_CLUBS, Card::TWO_CLUBS, Card::TWO_CLUBS],
            trick_len: 1,
            hearts_broken: true,
            hand_points: [25, 0, 0, 0],
            match_scores: [90, 80, 85, 88],
            target_score: 100,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            qs_breaks_hearts: true,
        };
        let mut solver = EndgameSolver::new();
        let vals = solver
            .solve_value_fast(&st, 100_000)
            .expect("should solve mid-final-trick");
        let expect = hand_outcome_utility_with_rules(
            [90, 80, 85, 88],
            [26, 0, 0, 0],
            100,
            MatchObjective::PlayOkPairwise,
            true,
        );
        for p in 0..4 {
            assert!(
                (vals[p] - expect[p]).abs() < 1e-4,
                "seat {p}: got {} vs PlayOK75 expect {} (WTA would be 100.0!)",
                vals[p],
                expect[p]
            );
        }

        // Also test non-moon PlayOK75 mid-trick final trick at [55, 45, 70, 72] target 75:
        // Seat 0 led 2♣, seat 2 sloughs 2♥ (1 pt), seat 3 wins with A♣ -> raw pts [5, 10, 10, 1]
        // -> final scores [60, 55, 80, 73] (terminal under target 75, PlayOK pairwise in [0, 50]).
        let st2 = EndgameState {
            hands: [
                CardSet::EMPTY,
                cs(&["3C"]),
                cs(&["2H"]),
                cs(&["AC"]),
            ],
            trick_idx: 12,
            trick_leader: 0,
            trick_cards: [card("2C"), Card::TWO_CLUBS, Card::TWO_CLUBS, Card::TWO_CLUBS],
            trick_len: 1,
            hearts_broken: true,
            hand_points: [5, 10, 10, 0],
            match_scores: [55, 45, 70, 72],
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            qs_breaks_hearts: true,
        };
        let vals2 = solver
            .solve_value_fast(&st2, 100_000)
            .expect("should solve non-moon PlayOK75");
        let expect2 = hand_outcome_utility_with_rules(
            [55, 45, 70, 72],
            [5, 10, 10, 1],
            75,
            MatchObjective::PlayOkPairwise,
            true,
        );
        for p in 0..4 {
            assert!(
                (vals2[p] - expect2[p]).abs() < 1e-4,
                "non-moon seat {p}: got {} vs expect {}",
                vals2[p],
                expect2[p]
            );
        }
    }

    #[test]
    fn distinct_size_solo_suits_are_not_collapsed_in_pruning_or_tt() {
        let card = |s: &str| Card::parse(s).unwrap();
        // Player 1 is void in Hearts (led by Seat 0) and owns ALL remaining Clubs {2C, 3C} (size 2)
        // AND ALL remaining Diamonds {4D} (size 1). Sloughing 4D creates a diamond void while
        // sloughing 2C does not — both moves MUST survive `prune_symmetric_suits` and their
        // successor states MUST have distinct `canonical_tt_hash` values.
        let st = EndgameState {
            hands: [
                cs(&["5H", "6H"]),
                cs(&["2C", "3C", "4D"]),
                cs(&["7H", "8H", "9H"]),
                cs(&["TH", "JH", "QH"]),
            ],
            trick_idx: 10,
            trick_leader: 0,
            trick_cards: [card("2H"), Card::TWO_CLUBS, Card::TWO_CLUBS, Card::TWO_CLUBS],
            trick_len: 1,
            hearts_broken: true,
            hand_points: [0, 0, 0, 0],
            match_scores: [0, 0, 0, 0],
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            qs_breaks_hearts: true,
        };
        let node = NodeState::from_endgame(&st);
        let blockers = node.move_blockers(1);
        let pruned_eq = prune_equivalent_moves(node.hands[1], blockers);
        let pruned_sym = prune_symmetric_suits(pruned_eq, &node, 1);
        assert!(
            pruned_sym.has_suit(Suit::Clubs) && pruned_sym.has_suit(Suit::Diamonds),
            "distinct-size solo suits (2C/3C vs 4D) must NOT collapse: {:?}",
            pruned_sym
        );

        let ctx = SearchCtx::new_full(
            st.match_scores,
            st.target_score,
            st.objective,
            st.allow_moon_minus_26,
            st.qs_breaks_hearts,
        );
        let mut after_club = node;
        after_club.apply_in_place(card("2C"), st.qs_breaks_hearts);
        let mut after_diamond = node;
        after_diamond.apply_in_place(card("4D"), st.qs_breaks_hearts);
        assert_ne!(
            canonical_tt_hash(&after_club, &ctx),
            canonical_tt_hash(&after_diamond, &ctx),
            "1-club+1-diamond solo state must NOT alias 2-club+0-diamond solo state in TT"
        );
    }

    #[test]
    fn forced_sweep_matches_unpruned_oracle() {
        let cases = [
            // 3-trick non-moon sweep: leader 1 holds KC, KH, AH >= all opp clubs/hearts.
            (
                [
                    cs(&["2C", "2D", "2S"]),
                    cs(&["KC", "KH", "AH"]),
                    cs(&["3C", "3D", "QS"]),
                    cs(&["2H", "3H", "4D"]),
                ],
                1u8,
                10u8,
                [5u8, 4, 0, 0],
            ),
            // 3-trick live moon sweep: leader 2 holds KS, AS, AH and takes all remaining 17 pts -> 26.
            (
                [
                    cs(&["2S", "2D", "2H"]),
                    cs(&["3S", "3D", "3H"]),
                    cs(&["KS", "AS", "AH"]),
                    cs(&["QS", "4D", "4H"]),
                ],
                2u8,
                10u8,
                [0u8, 0, 9, 0],
            ),
            // 2-trick only-hearts moon sweep: leader 0 holds KH, AH >= 2H, 3H.
            (
                [
                    cs(&["KH", "AH"]),
                    cs(&["2H", "2C"]),
                    cs(&["3H", "3C"]),
                    cs(&["QS", "4C"]),
                ],
                0u8,
                11u8,
                [9u8, 0, 0, 0],
            ),
            // 2-trick non-moon sweep with only hearts in leader's hand.
            (
                [
                    cs(&["KH", "AH"]),
                    cs(&["2H", "2C"]),
                    cs(&["3H", "3C"]),
                    cs(&["QS", "4C"]),
                ],
                0u8,
                11u8,
                [0u8, 9, 0, 0],
            ),
        ];

        let mut solver = EndgameSolver::new();
        for (case_idx, (hands, leader, trick_idx, hand_points)) in cases.into_iter().enumerate() {
            for obj in [
                MatchObjective::WinnerTakeAll,
                MatchObjective::PlayOkPairwise,
                MatchObjective::PlayOkSharedFirst,
            ] {
                for allow_minus in [false, true] {
                    for hb in [false, true] {
                        let mut st = state(
                            hands,
                            leader,
                            0,
                            dummy_trick(),
                            trick_idx,
                            hb,
                            hand_points,
                            [60, 48, 55, 70],
                        );
                        st.target_score = 75;
                        st.objective = obj;
                        st.allow_moon_minus_26 = allow_minus;
                        st.qs_breaks_hearts = allow_minus;

                        let (oracle_v, _) = oracle_search(&st);
                        solver.clear();
                        let (fast_v, exact) = solver.search(&st);
                        assert!(exact, "case {case_idx} must finish exact");
                        assert_eq!(
                            solver.node_count, 1,
                            "case {case_idx} must hit O(1) forced-sweep short-circuit"
                        );
                        assert_eq!(
                            fast_v, oracle_v,
                            "case {case_idx} obj={obj:?} minus={allow_minus} hb={hb}"
                        );

                        solver.clear();
                        let lut_v = solver
                            .solve_value_fast(&st, 10)
                            .expect("forced sweep must finish within 10 nodes");
                        assert_eq!(solver.node_count, 1);
                        assert_eq!(lut_v, oracle_v);
                    }
                }
            }
        }

        // Negative control: seat 0 holds AC > leader 1's KC, so short-circuit must NOT fire.
        let non_sweep = state(
            [
                cs(&["AC", "2D", "2S"]),
                cs(&["KC", "KH", "AH"]),
                cs(&["3C", "3D", "QS"]),
                cs(&["2H", "3H", "4D"]),
            ],
            1,
            0,
            dummy_trick(),
            10,
            false,
            [5, 4, 0, 0],
            [60, 48, 55, 70],
        );
        let (oracle_ns, _) = oracle_search(&non_sweep);
        solver.clear();
        let (fast_ns, exact_ns) = solver.search(&non_sweep);
        assert!(exact_ns);
        assert!(solver.node_count > 1, "non-sweep must not short-circuit at root");
        assert_eq!(fast_ns, oracle_ns);
    }

    #[test]
    fn bitboard_equivalence_and_from_hand_state_parity() {
        // Reference implementations matching the original card-by-card loops verbatim.
        let ref_prune = |legal: CardSet, all_remaining: CardSet| -> CardSet {
            let mut kept = CardSet::EMPTY;
            let mut prev: Option<Card> = None;
            for card in legal.iter() {
                let drop = match prev {
                    Some(p) => p.suit() == card.suit() && cards_equivalent(p, card, all_remaining),
                    None => false,
                };
                if !drop {
                    kept.insert(card);
                }
                prev = Some(card);
            }
            kept
        };
        let ref_rep = |card: Card, legal: CardSet, all_remaining: CardSet| -> Card {
            let mut rep = card;
            loop {
                let mut pred: Option<Card> = None;
                for c in legal.suit_mask(card.suit()).iter() {
                    if c.rank_u8() < rep.rank_u8() {
                        pred = Some(c);
                    }
                }
                match pred {
                    Some(p) if cards_equivalent(p, rep, all_remaining) => rep = p,
                    _ => return rep,
                }
            }
        };

        let mut rng = SmallRng::seed_from_u64(0xE0E0_B175);
        for _ in 0..5_000 {
            let rem_bits = rng.r#gen::<u64>() & CardSet::FULL.0;
            let legal_bits = rem_bits & rng.r#gen::<u64>();
            let rem = CardSet(rem_bits);
            let legal = CardSet(legal_bits);
            assert_eq!(
                prune_equivalent_moves(legal, rem),
                ref_prune(legal, rem),
                "prune_equivalent_moves mismatch for legal={legal_bits:#x} rem={rem_bits:#x}"
            );
            for c in legal.iter() {
                assert_eq!(
                    equivalent_representative(c, legal, rem),
                    ref_rep(c, legal, rem),
                    "equivalent_representative mismatch for card={c} legal={legal_bits:#x} rem={rem_bits:#x}"
                );
            }
        }
        // Explicitly test Q♠ boundaries (J♠, Q♠, K♠, A♠ with Q♠ live vs dead).
        let sp_all = cs(&["9S", "JS", "QS", "KS", "AS"]);
        assert_eq!(prune_equivalent_moves(sp_all, sp_all), ref_prune(sp_all, sp_all));
        let sp_no_q = cs(&["JS", "KS", "AS"]);
        assert_eq!(prune_equivalent_moves(sp_no_q, sp_no_q), ref_prune(sp_no_q, sp_no_q));
        assert_eq!(equivalent_representative(card("AS"), sp_no_q, sp_no_q), card("JS"));
        assert_eq!(equivalent_representative(card("AS"), sp_all, sp_all), card("KS"));
        assert_eq!(equivalent_representative(card("QS"), sp_all, sp_all), card("QS"));

        // Verify EndgameState::from_hand_state matches EndgameState::from_determinized bit-for-bit.
        for seed in 0..32u64 {
            let mut r = SmallRng::seed_from_u64(0x57A7_0000 + seed);
            let mut hs = crate::core::HandState::new_with_objective(
                crate::core::Deal::random(&mut r),
                PassDirection::Hold,
                [12, 24, 36, 48],
                75,
                MatchObjective::PlayOkSharedFirst,
                true,
            );
            hs.qs_breaks_hearts = true;
            // Play 30 random legal cards to reach mid/late tricks.
            for _ in 0..30 {
                let p = hs.current_player();
                let leg = hs.legal_moves_for_current().to_vec();
                let c = leg[r.gen_range(0..leg.len())];
                let _ = p;
                hs.play_card(c);
            }
            let pv = hs.view_for(hs.current_player());
            let a = EndgameState::from_determinized(&pv, hs.hands);
            let b = EndgameState::from_hand_state(&hs);
            assert_eq!(a, b);
        }
    }
}


