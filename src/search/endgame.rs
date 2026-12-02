//! Exact double-dummy endgame solver for 4-player Hearts (CardGames.io rules).
//!
//! Intended to be invoked when few tricks remain (typically <= 5-6 tricks,
//! i.e. <= 24 cards).  The game is solved exactly under the Max^n model:
//! every seat maximises its own terminal utility
//! ([`hand_outcome_utility`]) at each decision point.
//!
//! Optimisations:
//! * **Equivalent-card pruning** — cards of one suit with no other live card
//!   between their ranks are interchangeable (except anything involving
//!   Q♠, which carries 13 points), so only one representative is searched.
//! * **Transposition table at trick boundaries** — a fixed-size, reusable
//!   table keyed by a 64-bit splitmix64 hash of the full boundary state.
//! * **Zero-point shortcut** — if no penalty points remain, the outcome is
//!   already determined and is returned in O(1).
//! * **Move ordering + exact upper-bound cutoffs** — ducking cards first
//!   when following suit, Q♠ / high hearts first when void, lowest first
//!   when leading; stop as soon as a seat reaches its theoretical optimum.
//!
//! CardGames.io rule honoured throughout: **Q♠ does NOT break hearts** —
//! only playing a heart sets `hearts_broken` (see [`EndgameState::apply`]).

use crate::core::belief::PlayerView;
use crate::core::card::{Card, CardSet, Suit, POINTS_BITS};
use crate::core::rules::{legal_moves, resolve_trick};
use crate::core::utility::hand_outcome_utility;

/// Number of entries in the fixed-size transposition table (power of two).
pub const TT_SIZE: usize = 131_072;

/// Default node budget for one [`EndgameSolver`] search.
pub const DEFAULT_NODE_LIMIT: u64 = 2_000_000;

/// Maximum possible utility of any seat (a guaranteed match win).
pub const MAX_UTILITY: f32 = 100.0;

/// Utility within this distance of the theoretical maximum is treated as
/// a guaranteed win; no move can meaningfully improve on it.
const WIN_EPSILON: f32 = 99.999;

/// Tolerance for the exact upper-bound cutoff.
const BOUND_EPSILON: f32 = 1e-4;

/// Tolerance when comparing two moves for the same seat.
const MOVE_EPSILON: f32 = 1e-6;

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
    pub match_scores: [u16; 4],
    pub target_score: u16,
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
    /// already played into the current trick (those still decide who wins
    /// the trick, so they act as blockers for equivalence).
    #[inline(always)]
    pub fn all_remaining(self) -> CardSet {
        let mut all = self
            .hands[0]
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

    /// Terminal utility of the current `hand_points` (moon applied).
    #[inline(always)]
    pub fn terminal_utility(self) -> [f32; 4] {
        hand_outcome_utility(self.match_scores, self.hand_points, self.target_score)
    }

    /// Apply `card` (assumed legal for the current player), returning the
    /// successor state.  Only a heart breaks hearts — Q♠ never does.
    fn apply(self, card: Card) -> EndgameState {
        let player = self.current_player();
        let mut next = self;
        next.hands[player] = next.hands[player].without(card);
        if card.is_heart() {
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

// ---------------------------------------------------------------------------
// Equivalent-card pruning
// ---------------------------------------------------------------------------

/// True iff `a` and `b` are interchangeable moves: same suit, neither is
/// Q♠, and no other card in `all_remaining` sits strictly between them.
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
/// therefore always survive as three distinct moves.  The result is a
/// subset of `legal` containing its lowest card of every run.
#[inline(always)]
pub fn prune_equivalent_moves(legal: CardSet, all_remaining: CardSet) -> CardSet {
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
        // Chain through *every* legal card, kept or not: equivalence is
        // the transitive closure over consecutive legal cards.
        prev = Some(card);
    }
    kept
}

/// The representative (kept by [`prune_equivalent_moves`]) that `card`
/// collapses onto: the lowest card of its equivalent run in `legal`.
pub fn equivalent_representative(card: Card, legal: CardSet, all_remaining: CardSet) -> Card {
    let mut rep = card;
    loop {
        // Highest legal card of the same suit ranked below `rep`.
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
}

// ---------------------------------------------------------------------------
// Transposition table
// ---------------------------------------------------------------------------

/// One fixed-size transposition-table slot: `(hash, utility)` plus a
/// validity flag.  The 64-bit hash makes a wrong hit astronomically
/// unlikely; `occupied` distinguishes an empty slot from a stored zero.
#[derive(Copy, Clone, Default)]
struct TtEntry {
    hash: u64,
    value: [f32; 4],
    occupied: bool,
}

/// splitmix64 finalizer: excellent avalanche for a few integer ops.
#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Hash a trick-boundary state.  Includes everything that determines the
/// future value: hands, leader, hearts-broken flag, exact `hand_points`
/// (utility is nonlinear near 100, so a coarse "moon state" is not
/// enough), plus match scores / target so a reused solver can never be
/// poisoned by a previous search at different match scores.
fn tt_hash(state: &EndgameState) -> u64 {
    let mut h = mix64(state.hands[0].0 ^ 0x9e37_79b9_7f4a_7c15);
    h = mix64(h ^ state.hands[1].0.rotate_left(17));
    h = mix64(h ^ state.hands[2].0.rotate_left(29));
    h = mix64(h ^ state.hands[3].0.rotate_left(43));
    let pts = (state.hand_points[0] as u64)
        | ((state.hand_points[1] as u64) << 8)
        | ((state.hand_points[2] as u64) << 16)
        | ((state.hand_points[3] as u64) << 24);
    h = mix64(h ^ pts);
    let scores = (state.match_scores[0] as u64)
        | ((state.match_scores[1] as u64) << 16)
        | ((state.match_scores[2] as u64) << 32)
        | ((state.match_scores[3] as u64) << 48);
    h = mix64(h ^ scores);
    let misc = (state.trick_leader as u64)
        | ((state.trick_idx as u64) << 8)
        | ((state.target_score as u64) << 16)
        | ((state.hearts_broken as u64) << 32);
    mix64(h ^ misc)
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/// Exact Max^n endgame solver with a reusable fixed-size transposition
/// table.  No allocation happens during search; create once and reuse.
pub struct EndgameSolver {
    tt: Vec<TtEntry>,
    /// Nodes visited by the most recent search (cumulative until cleared).
    pub node_count: u64,
    /// Safety budget: once exceeded, search degrades to the heuristic
    /// "current points stand" evaluation instead of recursing forever.
    pub node_limit: u64,
}

impl Default for EndgameSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl EndgameSolver {
    pub fn new() -> Self {
        Self::with_node_limit(DEFAULT_NODE_LIMIT)
    }

    pub fn with_node_limit(node_limit: u64) -> Self {
        EndgameSolver {
            tt: vec![TtEntry::default(); TT_SIZE],
            node_count: 0,
            node_limit,
        }
    }

    /// Reset node counter ONLY, preserving transposition-table entries across worlds.
    /// Sound because `tt_hash` includes all 4 hands, hand_points, match_scores, target_score,
    /// trick_leader, trick_idx, and hearts_broken.
    #[inline]
    pub fn reset_nodes(&mut self) {
        self.node_count = 0;
    }

    /// Reset node counter and empty the transposition table.
    pub fn clear(&mut self) {
        for entry in self.tt.iter_mut() {
            *entry = TtEntry::default();
        }
        self.node_count = 0;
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
        let legal = legal_moves(
            state.hands[player],
            lead_suit,
            state.trick_idx,
            state.hearts_broken,
        );
        let all_remaining = state.all_remaining();
        let pruned = prune_equivalent_moves(legal, all_remaining);
        let move_count = pruned.len() as usize;
        let ordered = order_moves(pruned, state, lead_suit);

        // Search each representative once, tracking exactness.
        let mut rep_utils: [Option<[f32; 4]>; 52] = [None; 52];
        let mut all_exact = true;
        for &rep in ordered.iter().take(move_count) {
            let child = state.apply(rep);
            let (value, exact) = self.search(&child);
            if !exact {
                all_exact = false;
            }
            rep_utils[rep.index()] = Some(value);
        }

        // Expand to every legal move.
        let mut out = Vec::with_capacity(legal.len() as usize);
        for card in legal.iter() {
            let rep = equivalent_representative(card, legal, all_remaining);
            let value = rep_utils[rep.index()].unwrap_or_else(|| state.terminal_utility());
            out.push((card, value));
        }
        (out, all_exact)
    }

    /// Exact (or node-limited) utility for **every** legal move at the
    /// root, in ascending card order.  Equivalent moves are searched once
    /// via their representative and the resulting utility is expanded
    /// back to every legal card.
    pub fn solve_root(&mut self, state: &EndgameState) -> Vec<(Card, [f32; 4])> {
        self.solve_root_checked(state).0
    }

    /// The provably optimal move (by the acting seat's own utility) and
    /// its exact utility vector.  On a terminal state there is no move;
    /// a dummy card is returned with the terminal utility.
    pub fn best_move(&mut self, state: &EndgameState) -> (Card, [f32; 4]) {
        let results = self.solve_root(state);
        let player = state.current_player();
        let mut best: Option<(Card, [f32; 4])> = None;
        for (card, value) in results {
            let better = match best {
                None => true,
                Some((_, best_value)) => value[player] > best_value[player] + MOVE_EPSILON,
            };
            if better {
                best = Some((card, value));
            }
        }
        best.unwrap_or((Card::TWO_CLUBS, state.terminal_utility()))
    }

    /// Core Max^n search.  Returns the utility vector under optimal play
    /// from `state` and whether it is exact (not node-limited).
    fn search(&mut self, state: &EndgameState) -> ([f32; 4], bool) {
        self.node_count += 1;

        let all_hands = state.hands[0]
            .union(state.hands[1])
            .union(state.hands[2])
            .union(state.hands[3]);

        // Terminal: no cards anywhere and no trick in progress.
        if all_hands.is_empty() && state.trick_len == 0 {
            return (state.terminal_utility(), true);
        }

        // Zero-point shortcut: no penalty points remain in any hand (and
        // none in the current trick), so the outcome is already fixed.
        // At a trick boundary this is the classic O(1) endgame exit.
        if (all_hands.0 & POINTS_BITS) == 0 {
            let trick_pts: u8 = state.trick_cards[..state.trick_len as usize]
                .iter()
                .map(|c| c.points())
                .sum();
            if trick_pts == 0 {
                return (state.terminal_utility(), true);
            }
        }

        if self.node_count > self.node_limit {
            // Budget exhausted: fall back to "points stand" heuristic.
            return (state.terminal_utility(), false);
        }

        let player = state.current_player();
        if state.hands[player].is_empty() {
            return (state.terminal_utility(), true);
        }
        let lead_suit = state.lead_suit();
        let legal = legal_moves(
            state.hands[player],
            lead_suit,
            state.trick_idx,
            state.hearts_broken,
        );
        if legal.is_empty() {
            return (state.terminal_utility(), true);
        }

        let all_remaining = state.all_remaining();
        let pruned = prune_equivalent_moves(legal, all_remaining);
        let move_count = pruned.len() as usize;

        // Single-move shortcut: no TT overhead, recurse directly.
        if move_count == 1 {
            let card = pruned.first().expect("single move must exist");
            let child = state.apply(card);
            return self.search(&child);
        }

        // Transposition table lookup at trick boundaries only.
        let at_boundary = state.trick_len == 0;
        let hash = if at_boundary { tt_hash(state) } else { 0 };
        let slot = if at_boundary {
            (hash as usize) & (TT_SIZE - 1)
        } else {
            0
        };
        if at_boundary {
            let entry = self.tt[slot];
            if entry.occupied && entry.hash == hash {
                return (entry.value, true);
            }
        }

        // Exact upper bound for the player to act, used for cutoffs.
        // Only meaningful at a boundary with the moon dead: then no seat
        // can shoot the moon, taking points can only hurt `player`, and
        // giving every remaining point to the single most favourable
        // opponent is the best case for `player`.
        let upper_bound: Option<f32> = if at_boundary && nonzero_scorers(state) >= 2 {
            Some(upper_bound_for(state, player, all_hands.points()))
        } else {
            None
        };

        let ordered = order_moves(pruned, state, lead_suit);
        let mut best = [0.0f32; 4];
        let mut have_best = false;
        let mut exact = true;

        for card in ordered.iter().take(move_count) {
            let child = state.apply(*card);
            let (value, child_exact) = self.search(&child);
            exact = exact && child_exact;
            if !have_best || value[player] > best[player] + MOVE_EPSILON {
                best = value;
                have_best = true;
            }
            if best[player] >= WIN_EPSILON {
                break; // guaranteed match win: cannot be improved
            }
            if let Some(ub) = upper_bound {
                if best[player] >= ub - BOUND_EPSILON {
                    break; // provably optimal for `player`
                }
            }
            if self.node_count > self.node_limit {
                exact = false;
                break;
            }
        }

        if at_boundary && exact {
            self.tt[slot] = TtEntry {
                hash,
                value: best,
                occupied: true,
            };
        }
        (best, exact)
    }
}

/// Number of seats with `hand_points > 0`.
#[inline(always)]
fn nonzero_scorers(state: &EndgameState) -> u8 {
    let mut n = 0u8;
    let mut i = 0;
    while i < 4 {
        if state.hand_points[i] > 0 {
            n += 1;
        }
        i += 1;
    }
    n
}

/// Provably sound upper bound on `player`'s terminal utility when the moon
/// is dead (`nonzero_scorers >= 2`) and `remaining_points` penalty points
/// remain unallocated.
///
/// * If no opponent can reach `target_score` even with all `remaining_points`,
///   `match_scores_utility[player]` is strictly non-decreasing in every
///   opponent's score, so adding `remaining_points` to ALL opponents
///   simultaneously is a guaranteed (and tight for small `remaining_points`)
///   upper bound.
/// * Near the `target_score` cliff, if `player` is already strictly ahead of
///   at least one opponent (or could overtake via opponent scoring), return
///   `MAX_UTILITY` unless `player` cannot possibly achieve a unique minimum
///   even if every opponent takes `remaining_points`.
fn upper_bound_for(state: &EndgameState, player: usize, remaining_points: u8) -> f32 {
    let mut max_opp_possible = 0u16;
    let mut all_opps_pts = state.hand_points;
    let mut q = 0;
    while q < 4 {
        if q != player {
            all_opps_pts[q] = all_opps_pts[q].saturating_add(remaining_points);
            let s = state.match_scores[q] + all_opps_pts[q] as u16;
            if s > max_opp_possible {
                max_opp_possible = s;
            }
        }
        q += 1;
    }
    let my_score = state.match_scores[player] + state.hand_points[player] as u16;
    if max_opp_possible < state.target_score && my_score < state.target_score {
        // Non-terminal regime: utility[player] is strictly monotone in every opponent score.
        let mut next_scores = [0u16; 4];
        let mut i = 0;
        while i < 4 {
            next_scores[i] = state.match_scores[i] + all_opps_pts[i] as u16;
            i += 1;
        }
        crate::core::utility::match_scores_utility(next_scores, state.target_score)[player]
    } else {
        // Near match-ending cliff: check best single-opponent terminal/non-terminal jump,
        // and stay conservative (MAX_UTILITY) whenever player can still hold unique minimum.
        let mut min_opp_best = u16::MAX;
        let mut i = 0;
        while i < 4 {
            if i != player {
                let s = state.match_scores[i] + all_opps_pts[i] as u16;
                if s < min_opp_best {
                    min_opp_best = s;
                }
            }
            i += 1;
        }
        if my_score < min_opp_best {
            MAX_UTILITY
        } else {
            // Even if every opponent took ALL remaining points, someone still beats or ties player.
            let mut best = f32::NEG_INFINITY;
            let mut k = 0;
            while k < 4 {
                if k != player {
                    let mut pts = state.hand_points;
                    pts[k] = pts[k].saturating_add(remaining_points);
                    let u = hand_outcome_utility(state.match_scores, pts, state.target_score)[player];
                    if u > best {
                        best = u;
                    }
                }
                k += 1;
            }
            let mut next_scores = [0u16; 4];
            let mut j = 0;
            while j < 4 {
                next_scores[j] = state.match_scores[j] + all_opps_pts[j] as u16;
                j += 1;
            }
            best.max(crate::core::utility::match_scores_utility(next_scores, state.target_score)[player])
        }
    }
}

/// Order the (<= 13) pruned moves to maximise Max^n cutoffs:
/// * leading: lowest rank first;
/// * following suit: highest ducking card first, then cheapest winner;
/// * void: Q♠ first, then hearts high-to-low, then other cards high-to-low
///   (dump big cards first).
///
/// Returns the ordered moves in the first `pruned.len()` slots.
fn order_moves(
    pruned: CardSet,
    state: &EndgameState,
    lead_suit: Option<Suit>,
) -> [Card; 13] {
    let mut moves = [Card::TWO_CLUBS; 13];
    let mut keys = [(0i32, 0i32, 0u8); 13];
    let n = pruned.len() as usize;

    // Current winning rank in the lead suit, if a trick is in progress.
    let win_rank: Option<u8> = lead_suit.map(|suit| {
        let mut best = 0u8;
        for i in 0..state.trick_len as usize {
            let c = state.trick_cards[i];
            if c.suit() == suit && c.rank_u8() > best {
                best = c.rank_u8();
            }
        }
        best
    });

    let mut idx = 0usize;
    for card in pruned.iter() {
        let key = match lead_suit {
            None => (0i32, card.rank_u8() as i32, card.0),
            Some(suit) if card.suit() == suit => {
                let rank = card.rank_u8() as i32;
                let below = win_rank.is_some_and(|w| card.rank_u8() < w);
                if below {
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
        };
        moves[idx] = card;
        keys[idx] = key;
        idx += 1;
    }

    // Insertion sort on the key tuples (n <= 13, no allocation).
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
        match_scores: [u16; 4],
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
        }
    }

    fn dummy_trick() -> [Card; 4] {
        [Card::TWO_CLUBS; 4]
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
        // 3C is live in an opponent's hand, so 2C and 4C are NOT equivalent.
        let legal = cs(&["2C", "4C"]);
        let all = cs(&["2C", "3C", "4C"]);
        let pruned = prune_equivalent_moves(legal, all);
        assert_eq!(pruned, legal);
    }

    #[test]
    fn prune_collapses_far_ranks_with_nothing_between() {
        // No live card between 2C and 9C at all: same run, one representative.
        let legal = cs(&["2C", "9C"]);
        let pruned = prune_equivalent_moves(legal, legal);
        assert_eq!(pruned, cs(&["2C"]));
    }

    #[test]
    fn prune_never_collapses_across_queen_spades() {
        let legal = cs(&["JS", "QS", "KS"]);
        let pruned = prune_equivalent_moves(legal, legal);
        assert_eq!(pruned, legal, "J♠, Q♠, K♠ must all survive");

        // Even with Q♠ in an opponent's hand (not legal), J♠/K♠ stay apart.
        let legal = cs(&["JS", "KS"]);
        let all = cs(&["JS", "QS", "KS"]);
        assert_eq!(prune_equivalent_moves(legal, all), legal);

        // Q♠ itself is never pruned by a neighbour either.
        let legal = cs(&["QS", "KS"]);
        assert_eq!(prune_equivalent_moves(legal, legal), legal);
    }

    #[test]
    fn prune_keeps_lowest_of_each_run_and_rep_mapping_agrees() {
        // Runs in `all`: {2C,3C} {5C,6C,7C}; legal picks from both runs.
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
        // 4 tricks of clubs/diamonds/spades (no hearts, no Q♠) remain.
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
        // Leader P0 played 2C, P1 3C, P2 4C (winning).  Hero P3 is void in
        // clubs holding Q♠ + A♦.  Dumping Q♠ now hands 13 to P2; keeping
        // it strands it: P2 leads 2♠ next trick and hero must follow spades
        // with Q♠ and take the trick (and 13) himself.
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
        let (best, value) = solver.best_move(&st);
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
        // 3 tricks remain.  Hero P3 to act on 2C/3C/4C holding Q♠, A♦, 2♠.
        // Only dumping Q♠ now avoids taking 13: any other play lets P2 lead
        // low spades (3♠ then 4♠) and hero's Q♠ is eventually forced to win
        // a spade trick (ducking with 2♠ only postpones it by one lead).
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
        let (best, value) = solver.best_move(&st);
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
        // P1 (moon candidate, 11 pts) can take all 15 remaining points and
        // shoot the moon (11 + 15 = 26) unless hero P0 leads A♥: then hero
        // wins the heart trick and collects 15 pts himself, deadening the
        // moon.  Leading 2♦ instead lets P1 win with A♦, collect Q♥ + Q♠
        // discard (14), then lead A♠ and collect hero's A♥ discard (1) —
        // a completed moon.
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
        let (best, value) = solver.best_move(&st);
        assert_eq!(best, card("AH"));
        let results = solver.solve_root(&st);
        let two_d = results
            .iter()
            .find(|(c, _)| *c == card("2D"))
            .unwrap()
            .1;
        assert!(value[0] > two_d[0], "A♥ lead must beat the moon line");
        // Exact expected line for the A♥ lead: hero takes all 15 points.
        assert_eq!(value, hand_outcome_utility([50, 50, 50, 50], [15, 11, 0, 0], 100));
        // Exact moon line for 2♦: P1 gets 26 raw -> scored as a moon.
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
        // Applying the Q♠ discard must leave hearts unbroken ...
        let after_qs = st.apply(card("QS"));
        assert!(!after_qs.hearts_broken, "Q♠ must NOT break hearts");
        // ... while a heart discard does break them.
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
        // And with hearts unbroken, a leader holding hearts + a diamond
        // may not lead a heart.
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
        // One trick remain; hero leads 2C/3C (equivalent: nothing live
        // between them) and everyone else must follow with higher clubs.
        // Both leads lead to the same outcome and both must be reported.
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
        // Legal leads: both clubs (2C, 3C).  4C-7C are live between/above,
        // but between 2C and 3C nothing is live, so they share a utility.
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
        let mk = |scores: [u16; 4]| {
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
        let (best1, v1) = solver.best_move(&mk([50, 50, 50, 50]));
        let nodes1 = solver.node_count;
        // Second identical solve hits the TT and returns the same answer.
        let (best2, v2) = solver.best_move(&mk([50, 50, 50, 50]));
        assert_eq!(best1, best2);
        assert_eq!(v1, v2);
        assert!(solver.node_count > nodes1); // counter is cumulative
        // A different match score must not be poisoned by cached values:
        // clearing is *not* required, the hash includes match scores.
        let (_, v3) = solver.best_move(&mk([0, 90, 90, 90]));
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
        let (_, v) = solver.best_move(&st);
        assert_eq!(v, hand_outcome_utility([90, 90, 90, 90], [5, 0, 0, 21], 100));
    }
}
