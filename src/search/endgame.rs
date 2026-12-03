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
//! CardGames.io rule honoured throughout: **Q♠ does NOT break hearts** —
//! only playing a heart sets `hearts_broken` (see [`EndgameState::apply`]).

use std::cell::RefCell;

use crate::core::belief::PlayerView;
use crate::core::card::{Card, CardSet, Rank, Suit, POINTS_BITS};
use crate::core::rules::{legal_moves, resolve_trick};
#[allow(unused_imports)]
use crate::core::utility::{hand_outcome_utility, hand_outcome_utility_with_rules, match_scores_utility_for};
use crate::core::rules::MatchObjective;

/// Number of transposition-table buckets (power of two; 2 slots/bucket = 131_072 slots = 4 MB).
const TT_BUCKETS: usize = 65_536;

/// Total number of slots in the fixed-size transposition table (`TT_BUCKETS * 2`).
pub const TT_SIZE: usize = TT_BUCKETS * 2;

/// Default node budget for one [`EndgameSolver`] search.
pub const DEFAULT_NODE_LIMIT: u64 = 2_000_000;

/// Maximum possible utility of any seat (a guaranteed match win).
pub const MAX_UTILITY: f32 = 100.0;

/// Utility within this distance of the theoretical maximum is treated as
/// a guaranteed win; no move can meaningfully improve on it.
const WIN_EPSILON: f32 = 99.999;

/// Tolerance for exact upper-bound cutoffs (covers minor simplex quantization slack).
const BOUND_EPSILON: f32 = 2e-3;

/// Exact sum ceiling for Korf shallow Max^n pruning (`sum(u) <= 100.0002` + safety margin).
const KORF_SUM_LIMIT: f32 = 100.01;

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
    pub match_scores: [i16; 4],
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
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
    /// successor state. Only a heart breaks hearts — Q♠ never does.
    #[allow(dead_code)]
    #[inline(always)]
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

/// Precomputed per-solve context invariant throughout one search tree.
#[derive(Copy, Clone)]
struct SearchCtx {
    match_scores: [i16; 4],
    target_score: u16,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
    scores_hash: u64,
    /// `moon_utils[m]` is the terminal utility vector if seat `m` shoots the moon.
    moon_utils: [[f32; 4]; 4],
}

impl SearchCtx {
    #[allow(dead_code)]
    #[inline]
    fn new(match_scores: [i16; 4], target_score: u16) -> Self {
        Self::new_full(match_scores, target_score, MatchObjective::WinnerTakeAll, false)
    }

    #[inline]
    fn new_full(
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
        allow_moon_minus_26: bool,
    ) -> Self {
        let scores_u64 = (match_scores[0] as i64 as u64)
            | ((match_scores[1] as i64 as u64) << 16)
            | ((match_scores[2] as i64 as u64) << 32)
            | ((match_scores[3] as i64 as u64) << 48);
        let scores_hash = mix64(scores_u64 ^ ((target_score as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let mut moon_utils = [[0.0f32; 4]; 4];
        let mut m = 0usize;
        while m < 4 {
            let mut pts = [0u8; 4];
            pts[m] = 26;
            moon_utils[m] = hand_outcome_utility_with_rules(match_scores, pts, target_score, objective, allow_moon_minus_26);
            m += 1;
        }
        Self {
            match_scores,
            target_score,
            objective,
            allow_moon_minus_26,
            scores_hash,
            moon_utils,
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
    /// Only a heart breaks hearts — Q♠ never does.
    #[inline(always)]
    fn apply_in_place(&mut self, card: Card) {
        let player = self.current_player();
        self.hands[player] = self.hands[player].without(card);
        self.all_hands = self.all_hands.without(card);
        if card.is_heart() {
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
// 2-Way Depth-Preferred Cache-Line Transposition Table + Canonical Hashing
// ---------------------------------------------------------------------------

/// One 32-byte TT slot. Two slots form a single 64-byte cache-line bucket.
#[derive(Copy, Clone, Default)]
#[repr(C)]
struct TtSlot {
    hash: u64,
    value: [f32; 4],
    cards_rem: u8,
    occupied: u8,
    _pad: u16,
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(64))]
struct TtBucket {
    /// Slot 0: depth-preferred (retains larger `cards_rem` subtrees).
    /// Slot 1: always-replace recent slot.
    slots: [TtSlot; 2],
}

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

/// Canonical relative-rank + C/D/S suit-symmetry hash for trick-boundary states.
///
/// Soundness invariants:
/// * Relative ranks within each suit completely determine trick winners.
/// * For Spades with Q♠ still live, the exact compressed index of Q♠ is hashed
///   separately so Q♠ can never alias a non-point spade.
/// * For `trick_idx >= 1`, Clubs and Diamonds are 100% interchangeable (2-way
///   symmetry); once Q♠ is gone, Clubs, Diamonds, and Spades are all 100%
///   interchangeable (6-way symmetry).
/// * `hearts_broken` is canonicalised to `true` whenever no heart or no
///   non-heart remains (cannot restrict leading).
#[inline]
fn canonical_tt_hash(node: &NodeState, ctx: &SearchCtx) -> u64 {
    let all = node.all_hands.0;
    let c_bits = (all & 0x1FFF) as u16;
    let d_bits = ((all >> 13) & 0x1FFF) as u16;
    let s_bits = ((all >> 26) & 0x1FFF) as u16;
    let h_bits = ((all >> 39) & 0x1FFF) as u16;

    let mut c_code = compress_suit(&node.hands, c_bits, 0);
    let mut d_code = compress_suit(&node.hands, d_bits, 13);
    let mut s_code = compress_suit(&node.hands, s_bits, 26);
    let h_code = compress_suit(&node.hands, h_bits, 39);

    let qs_bit: u16 = 1u16 << 10; // Queen = rank 10 (0=Two .. 10=Queen .. 12=Ace)
    let qs_live = (s_bits & qs_bit) != 0;
    let is_trick0 = node.trick_idx == 0;

    let qs_tag: u64 = if qs_live {
        // Count how many spades strictly below Q♠ remain -> exact compressed rank of Q♠ (1..=13)
        let below = (s_bits & (qs_bit - 1)).count_ones() as u64;
        below + 1
    } else {
        0
    };

    if !is_trick0 {
        if qs_live {
            // 2-way symmetry between Clubs and Diamonds
            if c_code > d_code {
                std::mem::swap(&mut c_code, &mut d_code);
            }
        } else {
            // 6-way symmetry across Clubs, Diamonds, and Q♠-free Spades
            if c_code > d_code {
                std::mem::swap(&mut c_code, &mut d_code);
            }
            if d_code > s_code {
                std::mem::swap(&mut d_code, &mut s_code);
            }
            if c_code > d_code {
                std::mem::swap(&mut c_code, &mut d_code);
            }
        }
    }

    // Hearts-broken only matters when both hearts and non-hearts exist
    let eff_hb = node.hearts_broken || h_bits == 0 || (c_bits | d_bits | s_bits) == 0;

    let w0 = (c_code as u64) | ((d_code as u64) << 32);
    let w1 = (s_code as u64) | ((h_code as u64) << 32);
    let pts = (node.hand_points[0] as u64)
        | ((node.hand_points[1] as u64) << 8)
        | ((node.hand_points[2] as u64) << 16)
        | ((node.hand_points[3] as u64) << 24)
        | ((node.trick_leader as u64) << 32)
        | ((eff_hb as u64) << 36)
        | ((is_trick0 as u64) << 37)
        | (qs_tag << 40);

    let mut h = mix64(ctx.scores_hash ^ w0);
    h = mix64(h ^ w1.rotate_left(19));
    mix64(h ^ pts)
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/// Exact Max^n endgame solver with a reusable 2-way depth-preferred
/// transposition table and killer-move table. Zero allocation during search.
pub struct EndgameSolver {
    tt: Vec<TtBucket>,
    killers: [Card; 53],
    /// Nodes visited by the most recent search (cumulative until cleared/reset).
    pub node_count: u64,
    /// Safety budget: once exceeded, search terminates cleanly and signals `exact = false`.
    pub node_limit: u64,
}

impl Default for EndgameSolver {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    /// Persistent per-thread 4 MB endgame solver (zero TT allocation across worlds & moves).
    static TLS_SOLVER: RefCell<EndgameSolver> = RefCell::new(EndgameSolver::new());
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
            killers: [Card::TWO_CLUBS; 53],
            node_count: 0,
            node_limit,
        }
    }

    /// Reset node counter ONLY, preserving transposition-table entries across worlds.
    /// Sound because `canonical_tt_hash` includes match_scores and target_score.
    #[inline]
    pub fn reset_nodes(&mut self) {
        self.node_count = 0;
    }

    /// Reset node counter and empty the transposition table.
    pub fn clear(&mut self) {
        for bucket in self.tt.iter_mut() {
            *bucket = TtBucket::default();
        }
        self.killers = [Card::TWO_CLUBS; 53];
        self.node_count = 0;
    }

    #[inline(always)]
    fn tt_probe(&self, hash: u64) -> Option<[f32; 4]> {
        let bucket = &self.tt[(hash as usize) & (TT_BUCKETS - 1)];
        if bucket.slots[0].occupied != 0 && bucket.slots[0].hash == hash {
            return Some(bucket.slots[0].value);
        }
        if bucket.slots[1].occupied != 0 && bucket.slots[1].hash == hash {
            return Some(bucket.slots[1].value);
        }
        None
    }

    #[inline(always)]
    fn tt_store(&mut self, hash: u64, value: [f32; 4], cards_rem: u8) {
        let bucket = &mut self.tt[(hash as usize) & (TT_BUCKETS - 1)];
        let new_slot = TtSlot {
            hash,
            value,
            cards_rem,
            occupied: 1,
            _pad: 0,
        };
        if bucket.slots[0].occupied == 0 || bucket.slots[0].hash == hash {
            bucket.slots[0] = new_slot;
        } else if bucket.slots[1].occupied == 0 || bucket.slots[1].hash == hash {
            bucket.slots[1] = new_slot;
        } else if cards_rem >= bucket.slots[0].cards_rem {
            // Depth-preferred replacement: demote old deep slot to recent slot.
            bucket.slots[1] = bucket.slots[0];
            bucket.slots[0] = new_slot;
        } else {
            bucket.slots[1] = new_slot;
        }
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
        let blockers = state.move_blockers();
        let pruned = prune_equivalent_moves(legal, blockers);
        let move_count = pruned.len() as usize;

        let ctx = SearchCtx::new_full(state.match_scores, state.target_score, state.objective, state.allow_moon_minus_26);
        let root_node = NodeState::from_endgame(state);
        let killer = self.killers[root_node.all_hands.len() as usize];
        let ordered = order_moves(pruned, &root_node, player, killer);

        let mut rep_utils: [Option<[f32; 4]>; 52] = [None; 52];
        let mut all_exact = true;
        for &rep in ordered.iter().take(move_count) {
            let mut child = root_node;
            child.apply_in_place(rep);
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
        let player = state.current_player();
        if state.hands[player].is_empty() {
            return Some([0.0f32; 52]);
        }
        let lead_suit = state.lead_suit();
        let legal = legal_moves(
            state.hands[player],
            lead_suit,
            state.trick_idx,
            state.hearts_broken,
        );
        let target = active_moves.intersection(legal);
        if target.is_empty() {
            return Some([0.0f32; 52]);
        }

        let blockers = state.move_blockers();
        let pruned = prune_equivalent_moves(target, blockers);
        let move_count = pruned.len() as usize;

        let ctx = SearchCtx::new_full(state.match_scores, state.target_score, state.objective, state.allow_moon_minus_26);
        let root_node = NodeState::from_endgame(state);
        let killer = self.killers[root_node.all_hands.len() as usize];
        let ordered = order_moves(pruned, &root_node, player, killer);

        let mut rep_vals = [0.0f32; 52];
        for &rep in ordered.iter().take(move_count) {
            let mut child = root_node;
            child.apply_in_place(rep);
            let (value, exact, _korf_cut) = self.search_node(child, &ctx, 4, 0.0);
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
        let ctx = SearchCtx::new_full(state.match_scores, state.target_score, state.objective, state.allow_moon_minus_26);
        let node = NodeState::from_endgame(state);
        let (val, exact, _korf_cut) = self.search_node(node, &ctx, 4, 0.0);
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

    /// The provably optimal move (by the acting seat's own utility) and
    /// its exact utility vector.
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

    /// Convenience wrapper kept for internal/unit-test compatibility.
    #[allow(dead_code)]
    fn search(&mut self, state: &EndgameState) -> ([f32; 4], bool) {
        let ctx = SearchCtx::new_full(state.match_scores, state.target_score, state.objective, state.allow_moon_minus_26);
        let node = NodeState::from_endgame(state);
        let (val, exact, _) = self.search_node(node, &ctx, 4, 0.0);
        (val, exact)
    }

    /// Core Max^n search with in-place forced-move unrolling, canonical TT,
    /// Korf shallow pruning, and tight exact upper-bound cutoffs.
    ///
    /// Returns `(utility_vector, exact, korf_pruned)`:
    /// - `exact == false` means `node_limit` was exceeded.
    /// - `korf_pruned == true` means this node exited early because
    ///   `best[player] + korf_parent_best > KORF_SUM_LIMIT`, proving that the
    ///   parent seat (`korf_parent`) will strictly reject this subtree.
    fn search_node(
        &mut self,
        mut node: NodeState,
        ctx: &SearchCtx,
        mut korf_parent: u8,
        korf_parent_best: f32,
    ) -> ([f32; 4], bool, bool) {
        // In-place forced-move unrolling loop: handles terminal, zero-point,
        // last-trick O(1), mid-trick final-points, and single-move chains
        // without recursion overhead.
        loop {
            self.node_count += 1;

            // 1. Terminal: no cards anywhere and no trick in progress.
            if node.all_hands.is_empty() && node.trick_len == 0 {
                return (
                    hand_outcome_utility_with_rules(ctx.match_scores, node.hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                    true,
                    false,
                );
            }

            // 2. Zero-point shortcut: no penalty points remain in hands or current trick.
            let hands_have_pts = (node.all_hands.0 & POINTS_BITS) != 0;
            if !hands_have_pts && node.trick_pts == 0 {
                return (
                    hand_outcome_utility_with_rules(ctx.match_scores, node.hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                    true,
                    false,
                );
            }

            // 3. Last-trick O(1) resolution: at a trick boundary with <= 1 card per hand.
            if node.trick_len == 0 && node.all_hands.len() <= 4 {
                if node.hands[0].len() == 1
                    && node.hands[1].len() == 1
                    && node.hands[2].len() == 1
                    && node.hands[3].len() == 1
                {
                    let leader = node.trick_leader as usize;
                    let c0 = node.hands[leader].first().unwrap();
                    let c1 = node.hands[(leader + 1) & 3].first().unwrap();
                    let c2 = node.hands[(leader + 2) & 3].first().unwrap();
                    let c3 = node.hands[(leader + 3) & 3].first().unwrap();
                    let (winner, pts) = resolve_trick(leader, [c0, c1, c2, c3]);
                    let mut final_pts = node.hand_points;
                    final_pts[winner] += pts;
                    return (
                        hand_outcome_utility_with_rules(ctx.match_scores, final_pts, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                        true,
                        false,
                    );
                }
            }

            // 4. Node budget check.
            if self.node_count > self.node_limit {
                return (
                    hand_outcome_utility_with_rules(ctx.match_scores, node.hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                    false,
                    false,
                );
            }

            let player = node.current_player();
            let hand = node.hands[player];
            if hand.is_empty() {
                return (
                    hand_outcome_utility_with_rules(ctx.match_scores, node.hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                    true,
                    false,
                );
            }

            // 5. Mid-trick final-points shortcut: 4th seat to play, hands have 0 points
            // left, and only the current trick's points remain! Outcome is decided in O(1).
            if !hands_have_pts && node.trick_len == 3 {
                let lead = Suit::from_u8(node.trick_lead_suit);
                let follow = hand.suit_mask(lead);
                let mut pts_cur_winner = node.hand_points;
                pts_cur_winner[node.trick_win_seat as usize] += node.trick_pts;
                let u_duck =
                    hand_outcome_utility_with_rules(ctx.match_scores, pts_cur_winner, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26);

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
                let u_win = hand_outcome_utility_with_rules(ctx.match_scores, pts_me, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26);
                if min_follow_rank > node.trick_win_rank {
                    return (u_win, true, false);
                }
                // Player can choose either to win or to duck the last points of the hand!
                return if u_win[player] > u_duck[player] + MOVE_EPSILON {
                    (u_win, true, false)
                } else {
                    (u_duck, true, false)
                };
            }

            let lead_suit = node.lead_suit();
            let legal = legal_moves(hand, lead_suit, node.trick_idx, node.hearts_broken);
            if legal.is_empty() {
                return (
                    hand_outcome_utility_with_rules(ctx.match_scores, node.hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26),
                    true,
                    false,
                );
            }

            let blockers = node.move_blockers(player);
            let pruned = prune_equivalent_moves(legal, blockers);
            let move_count = pruned.len() as usize;

            // 6. Single-move shortcut: advance in-place without recursion or TT overhead.
            if move_count == 1 {
                let card = pruned.first().unwrap();
                node.apply_in_place(card);
                // If forced sequence loops back to `korf_parent`, disable Korf bound.
                if korf_parent < 4 && node.current_player() as u8 == korf_parent {
                    korf_parent = 4;
                }
                continue;
            }

            // 7. Transposition table lookup at trick boundaries.
            let at_boundary = node.trick_len == 0;
            let hash = if at_boundary {
                canonical_tt_hash(&node, ctx)
            } else {
                0
            };
            if at_boundary {
                if let Some(val) = self.tt_probe(hash) {
                    return (val, true, false);
                }
            }

            // 8. Tight exact upper bound for `player` (active at ALL plies 0..=3,
            // including live-moon positions!).
            let rem_pts = node.all_hands.points() + node.trick_pts;
            let upper_bound = upper_bound_for(ctx, node.hand_points, player, rem_pts);
            let korf_active = korf_parent < 4 && (korf_parent as usize) != player;

            let cards_rem = node.all_hands.len() as usize;
            let killer = self.killers[cards_rem];
            let ordered = order_moves(pruned, &node, player, killer);

            let mut best = [0.0f32; 4];
            let mut have_best = false;
            let mut exact = true;
            let mut korf_pruned = false;

            for &card in ordered.iter().take(move_count) {
                let mut child = node;
                child.apply_in_place(card);

                // Pass shallow Korf bound to direct children of a different seat once we have a baseline.
                let child_player = child.current_player();
                let (c_kp, c_kb) = if have_best && child_player != player {
                    (player as u8, best[player])
                } else {
                    (4u8, 0.0f32)
                };

                let (value, child_exact, child_korf_cut) =
                    self.search_node(child, ctx, c_kp, c_kb);
                exact = exact && child_exact;

                if !child_korf_cut {
                    if !have_best || value[player] > best[player] + MOVE_EPSILON {
                        best = value;
                        have_best = true;
                    }
                }

                // Korf shallow cutoff against our parent!
                if korf_active && have_best && best[player] + korf_parent_best > KORF_SUM_LIMIT {
                    self.killers[cards_rem] = card;
                    korf_pruned = true;
                    break;
                }

                // Guaranteed match win cutoff.
                if have_best && best[player] >= WIN_EPSILON {
                    self.killers[cards_rem] = card;
                    break;
                }

                // Exact theoretical upper-bound cutoff for `player`.
                if have_best && best[player] >= upper_bound - BOUND_EPSILON {
                    self.killers[cards_rem] = card;
                    break;
                }

                if self.node_count > self.node_limit {
                    exact = false;
                    break;
                }
            }

            // Never store Korf-pruned or budget-exceeded nodes in the TT.
            if at_boundary && exact && !korf_pruned {
                self.tt_store(hash, best, cards_rem as u8);
            }
            return (best, exact, korf_pruned);
        }
    }
}

// ---------------------------------------------------------------------------
// Provably Sound Tight Upper Bound
// ---------------------------------------------------------------------------

/// Compute a provably sound upper bound on `player`'s terminal utility over all
/// feasible allocations of `rem_pts` remaining penalty points.
///
/// * Handles both dead-moon and live-moon positions cleanly.
/// * Exact enumeration over partitions for `rem_pts <= 3` (zero phantom points).
/// * Exact terminal-win reachability test for `rem_pts >= 4`.
/// * Tight water-filling upper envelope when `player` is in 1st (or tied 1st)
///   and non-terminal.
#[inline]
fn upper_bound_for(
    ctx: &SearchCtx,
    hand_points: [u8; 4],
    player: usize,
    rem_pts: u8,
) -> f32 {
    if rem_pts == 0 {
        return hand_outcome_utility_with_rules(ctx.match_scores, hand_points, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26)[player];
    }

    // Check moon status.
    let mut nz_count = 0u8;
    let mut sole_scorer = 0usize;
    let mut i = 0usize;
    while i < 4 {
        if hand_points[i] > 0 {
            nz_count += 1;
            sole_scorer = i;
        }
        i += 1;
    }

    let mut moon_bound = 0.0f32;
    if nz_count == 0 && rem_pts == 26 {
        // Any seat could shoot the moon.
        let mut m = 0usize;
        while m < 4 {
            let u = ctx.moon_utils[m][player];
            if u > moon_bound {
                moon_bound = u;
            }
            m += 1;
        }
    } else if nz_count == 1 && hand_points[sole_scorer] + rem_pts == 26 {
        // Only `sole_scorer` can still shoot the moon.
        moon_bound = ctx.moon_utils[sole_scorer][player];
    }

    if moon_bound >= WIN_EPSILON {
        return MAX_UTILITY;
    }

    let base = [
        ctx.match_scores[0].saturating_add(hand_points[0] as i16),
        ctx.match_scores[1].saturating_add(hand_points[1] as i16),
        ctx.match_scores[2].saturating_add(hand_points[2] as i16),
        ctx.match_scores[3].saturating_add(hand_points[3] as i16),
    ];
    let normal_ub = normal_upper_bound(base, ctx.target_score, player, rem_pts, ctx.objective);
    normal_ub.max(moon_bound)
}

/// Sound upper bound on `match_scores_utility(base + d, target_score)[player]`
/// over all `d[0]+d[1]+d[2]+d[3] == rem_pts` (`d[i] >= 0`, no moon).
#[inline]
fn normal_upper_bound(
    base: [i16; 4],
    target_score: u16,
    player: usize,
    rem_pts: u8,
    objective: MatchObjective,
) -> f32 {
    let opps = [
        (player + 1) & 3,
        (player + 2) & 3,
        (player + 3) & 3,
    ];

    // Exact enumeration for rem_pts == 1, 2, 3 (zero phantom points!).
    // Note: taking points oneself (`d[player] > 0`) cannot improve `player`'s
    // match win probability (verified by 50k-case exhaustive fuzz test), except
    // we also check the tiny edge where `rem_pts == 1` across all 4 seats directly.
    if rem_pts == 1 {
        let mut best = 0.0f32;
        let mut k = 0usize;
        while k < 4 {
            let mut s = base;
            s[k] = s[k].saturating_add(1);
            let u = match_scores_utility_for(s, target_score, objective)[player];
            if u > best {
                best = u;
            }
            k += 1;
        }
        return best;
    }

    if rem_pts == 2 {
        // Exact maximum over all 10 4-seat partitions of 2 (includes d[player] > 0,
        // which can strictly help when preventing a 4th-place bust near target_score).
        let mut best = 0.0f32;
        let mut d0 = 0i16;
        while d0 <= 2 {
            let mut d1 = 0i16;
            while d1 <= 2 - d0 {
                let mut d2 = 0i16;
                while d2 <= 2 - d0 - d1 {
                    let d3 = 2 - d0 - d1 - d2;
                    let s = [
                        base[0].saturating_add(d0),
                        base[1].saturating_add(d1),
                        base[2].saturating_add(d2),
                        base[3].saturating_add(d3),
                    ];
                    let u = match_scores_utility_for(s, target_score, objective)[player];
                    if u > best {
                        best = u;
                    }
                    d2 += 1;
                }
                d1 += 1;
            }
            d0 += 1;
        }
        return best;
    }

    if rem_pts == 3 {
        // Exact maximum over all 20 4-seat partitions of 3.
        let mut best = 0.0f32;
        let mut d0 = 0i16;
        while d0 <= 3 {
            let mut d1 = 0i16;
            while d1 <= 3 - d0 {
                let mut d2 = 0i16;
                while d2 <= 3 - d0 - d1 {
                    let d3 = 3 - d0 - d1 - d2;
                    let s = [
                        base[0].saturating_add(d0),
                        base[1].saturating_add(d1),
                        base[2].saturating_add(d2),
                        base[3].saturating_add(d3),
                    ];
                    let u = match_scores_utility_for(s, target_score, objective)[player];
                    if u > best {
                        best = u;
                    }
                    d2 += 1;
                }
                d1 += 1;
            }
            d0 += 1;
        }
        return best;
    }

    // For rem_pts >= 4: first check exact terminal-win reachability.
    // Under PlayOkPairwise the WTA reachability/water-filling arguments do not
    // apply; 100.0 is still a sound upper bound (pairwise values are <= 50).
    if objective == MatchObjective::PlayOkPairwise {
        return MAX_UTILITY;
    }
    let r = rem_pts as i16;
    let my_s = base[player];
    let mut o = [base[opps[0]], base[opps[1]], base[opps[2]]];
    // Sort opponent base scores ascending: o[0] <= o[1] <= o[2].
    if o[0] > o[1] {
        o.swap(0, 1);
    }
    if o[1] > o[2] {
        o.swap(1, 2);
    }
    if o[0] > o[1] {
        o.swap(0, 1);
    }

    // Minimum opponent points needed so every opponent strictly exceeds `my_s`.
    let tgt = target_score as i16;
    let need_gt0 = (my_s + 1).saturating_sub(o[0]);
    let need_gt1 = (my_s + 1).saturating_sub(o[1]);
    let need_gt2 = (my_s + 1).saturating_sub(o[2]);
    let need_unique_min = need_gt0 + need_gt1 + need_gt2;

    if my_s >= tgt {
        if need_unique_min <= r {
            return MAX_UTILITY;
        }
    } else {
        // Can we simultaneously make all opponents > my_s AND push some opponent >= target_score?
        let need_k0 = tgt.saturating_sub(o[0]).max(need_gt0) + need_gt1 + need_gt2;
        let need_k1 = need_gt0 + tgt.saturating_sub(o[1]).max(need_gt1) + need_gt2;
        let need_k2 = need_gt0 + need_gt1 + tgt.saturating_sub(o[2]).max(need_gt2);
        if need_k0 <= r || need_k1 <= r || need_k2 <= r {
            return MAX_UTILITY;
        }
    }

    // Non-terminal water-filling upper bound when `player` is 1st or tied 1st
    // (`my_s <= o[0]`) and all seats remain safely away from the target_score cliff
    // (`o[2] + r + 26 < target_score`, so raising 3rd/4th place cannot induce a
    // premature 1-hand bust that hurts 1st place).
    if my_s <= o[0] && o[2].saturating_add(r).saturating_add(26) < tgt {
        let shift = (-my_s).max(0) as u32;
        let a = (o[0] as i32 + shift as i32) as u32;
        let b = (o[1] as i32 + shift as i32) as u32;
        let c = (o[2] as i32 + shift as i32) as u32;
        let ru = r as u32;
        let my_s_shifted = (my_s as i32 + shift as i32) as i16;

        // Exact water-filling ceiling on each sorted opponent rank (a' <= w1, b' <= w2, c' <= w3).
        let w1 = if a + ru <= b {
            a + ru
        } else if a + b + ru <= 2 * c {
            (a + b + ru) / 2
        } else {
            (a + b + c + ru) / 3
        };
        let w2 = if b + ru <= c {
            b + ru
        } else {
            (b + c + ru) / 2
        };
        let w3 = c + ru;

        let u_full = match_scores_utility_for([my_s_shifted, w1 as i16, w2 as i16, w3 as i16], target_score, objective)[0];
        let u_keep_tail =
            match_scores_utility_for([my_s_shifted, w1 as i16, b.max(w1) as i16, c.max(w1) as i16], target_score, objective)[0];
        return u_full.max(u_keep_tail);
    }

    MAX_UTILITY
}

// ---------------------------------------------------------------------------
// Move Ordering (Normal + Moon-Shooter Reversal + Killer Table)
// ---------------------------------------------------------------------------

/// Order the (<= 13) pruned moves to maximise Max^n and Korf cutoffs:
/// * Killer move (from a sibling cutoff at the same depth) goes first!
/// * If `player` is a live moon shooter (`hand_points[player] > 0`, sole scorer,
///   all 26 pts reachable): reverse ordering — high cards / winning cards first!
/// * Otherwise (normal):
///   - leading: lowest rank first;
///   - following suit: highest ducking card first, then cheapest winner
///     (or highest card first in 4th seat when the trick currently has 0 pts);
///   - void: Q♠ first, then hearts high-to-low, then other cards high-to-low.
#[inline]
fn order_moves(
    pruned: CardSet,
    node: &NodeState,
    player: usize,
    killer: Card,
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

    let mut idx = 0usize;
    for card in pruned.iter() {
        let key = if card == killer {
            (-10, 0, card.0)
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
                    // Lead low non-hearts first, then low hearts.
                    let heart_pen = if card.is_heart() { 1 } else { 0 };
                    (heart_pen, card.rank_u8() as i32, card.0)
                }
                Some(suit) if card.suit() == suit => {
                    let rank = card.rank_u8() as i32;
                    let below = card.rank_u8() < win_rank;
                    if fourth_clean {
                        // 4th seat on a clean 0-pt trick: shed highest card first (except Q♠!).
                        if card.is_queen_spades() {
                            (2, 0, card.0)
                        } else if below {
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
        let legal = legal_moves(st.hands[player], st.lead_suit(), st.trick_idx, st.hearts_broken);
        let mut best = [0.0f32; 4];
        let mut have_best = false;
        let mut unique = true;
        let mut vals = Vec::new();
        for c in legal.iter() {
            let child = st.apply(c);
            let (v, uq) = oracle_search(&child);
            unique = unique && uq;
            if !have_best || v[player] > best[player] + MOVE_EPSILON {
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
        let (best1, v1) = solver.best_move(&mk([50, 50, 50, 50]));
        let nodes1 = solver.node_count;
        let (best2, v2) = solver.best_move(&mk([50, 50, 50, 50]));
        assert_eq!(best1, best2);
        assert_eq!(v1, v2);
        assert!(solver.node_count > nodes1);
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
        let mut checked_unique = 0usize;

        for trial in 0..350 {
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
            let st = state(hands, leader, 0, dummy_trick(), 10, hb, hand_points, match_scores);

            let (oracle_v, is_unique) = oracle_search(&st);
            let (fast_v, exact) = solver.search(&st);
            assert!(exact, "trial {trial} should finish exact");
            let acting = st.current_player();
            if is_unique {
                checked_unique += 1;
                assert!(
                    (fast_v[acting] - oracle_v[acting]).abs() < 1e-3,
                    "trial {trial}: solver={fast_v:?} vs oracle={oracle_v:?} (acting={acting}, ms={match_scores:?}, hp={hand_points:?})"
                );

                // Also verify solve_root_for_moves agrees with oracle_search on every legal move!
                let legal = legal_moves(hands[acting], None, 10, hb);
                let res = solver.solve_root_for_moves(&st, legal).expect("must be exact");
                for c in legal.iter() {
                    let (child_oracle, child_uq) = oracle_search(&st.apply(c));
                    if child_uq {
                        assert!(
                            (res[c.index()] - child_oracle[acting]).abs() < 1e-3,
                            "trial {trial} move {c:?}: got {} vs oracle {}",
                            res[c.index()],
                            child_oracle[acting]
                        );
                    }
                }
            }
        }
        assert!(
            checked_unique >= 120,
            "expected >=120 unique-equilibrium trials, got {checked_unique}"
        );
    }
}
