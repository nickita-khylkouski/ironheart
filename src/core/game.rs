use crate::core::belief::{CompletedTrick, PlayerView};
use crate::core::card::{Card, CardSet, PassDirection, Suit, TWO_CLUBS_BIT};
use crate::core::rules::{
    MatchObjective, legal_moves_with_profile, match_is_terminal, resolve_trick,
};
use rand::Rng;

pub const DEFAULT_TARGET_SCORE: u16 = 100;

/// A pre-dealt 4-player hand deal (52 cards partitioned into 4x13).
/// Enables exact duplicate-deal evaluation across seat rotations.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Deal {
    pub hands: [CardSet; 4],
}

impl Deal {
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Deal {
        let mut deck = [0u8; 52];
        let mut i = 0;
        while i < 52 {
            deck[i] = i as u8;
            i += 1;
        }
        // Fisher-Yates shuffle
        let mut k = 51usize;
        while k > 0 {
            let j = rng.gen_range(0..=k);
            deck.swap(k, j);
            k -= 1;
        }
        let mut hands = [CardSet::EMPTY; 4];
        for p in 0..4 {
            let mut bits = 0u64;
            for c in 0..13 {
                bits |= 1u64 << deck[p * 13 + c];
            }
            hands[p] = CardSet(bits);
        }
        Deal { hands }
    }

    /// Rotate hands clockwise by `shift` seats (0..4) for duplicate-deal variance reduction.
    #[inline(always)]
    pub fn rotated(&self, shift: usize) -> Deal {
        let mut hands = [CardSet::EMPTY; 4];
        for p in 0..4 {
            hands[(p + shift) & 3] = self.hands[p];
        }
        Deal { hands }
    }
}

/// Complete, zero-allocation mutable state for a single 13-trick hand.
#[derive(Copy, Clone, Debug)]
pub struct HandState {
    pub initial_hands: [CardSet; 4],
    pub hands: [CardSet; 4],
    pub pass_dir: PassDirection,
    pub passed: [CardSet; 4],
    pub received: [CardSet; 4],

    pub played: CardSet,
    pub played_by: [CardSet; 4],
    pub void_mask: [u8; 4],
    pub only_penalty_trick0: [bool; 4],

    pub trick_idx: u8,
    pub trick_leader: usize,
    pub trick_cards: [Card; 4],
    pub trick_len: u8,
    pub hearts_broken: bool,

    pub hand_points: [u8; 4],
    pub match_scores: [i16; 4],
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
    pub qs_breaks_hearts: bool,

    pub history: [CompletedTrick; 13],
    pub history_len: u8,
}

impl HandState {
    pub fn new(
        deal: Deal,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> HandState {
        let leader = Self::find_two_clubs(deal.hands);
        HandState {
            initial_hands: deal.hands,
            hands: deal.hands,
            pass_dir,
            passed: [CardSet::EMPTY; 4],
            received: [CardSet::EMPTY; 4],
            played: CardSet::EMPTY,
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0u8; 4],
            only_penalty_trick0: [false; 4],
            trick_idx: 0,
            trick_leader: leader,
            trick_cards: [Card::TWO_CLUBS; 4],
            trick_len: 0,
            hearts_broken: false,
            hand_points: [0u8; 4],
            match_scores,
            target_score,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            history: [CompletedTrick::default(); 13],
            history_len: 0,
        }
    }

    /// Like [`HandState::new`] but with an explicit objective / PlayOK moon rule.
    pub fn new_with_objective(
        deal: Deal,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
        allow_moon_minus_26: bool,
    ) -> HandState {
        let mut s = Self::new(deal, pass_dir, match_scores, target_score);
        s.objective = objective;
        s.allow_moon_minus_26 = allow_moon_minus_26;
        s.qs_breaks_hearts = allow_moon_minus_26;
        s
    }

    #[inline(always)]
    fn find_two_clubs(hands: [CardSet; 4]) -> usize {
        for p in 0..4 {
            if (hands[p].0 & TWO_CLUBS_BIT) != 0 {
                return p;
            }
        }
        0
    }

    /// Execute the 3-card pass for all 4 players.
    pub fn apply_passes(&mut self, passes: [[Card; 3]; 4]) {
        if self.pass_dir == PassDirection::Hold {
            return;
        }
        for p in 0..4 {
            let mut mask = 0u64;
            for c in passes[p] {
                debug_assert!(self.hands[p].contains(c), "Player {p} doesn't hold {:?}", c);
                debug_assert!((mask & c.bit()) == 0, "Duplicate pass card {:?}", c);
                mask |= c.bit();
            }
            self.passed[p] = CardSet(mask);
            self.hands[p] = CardSet(self.hands[p].0 & !mask);
        }
        for p in 0..4 {
            let to = self.pass_dir.recipient(p).unwrap();
            self.received[to] = self.passed[p];
            self.hands[to] = CardSet(self.hands[to].0 | self.passed[p].0);
        }
        self.trick_leader = Self::find_two_clubs(self.hands);
    }

    #[inline(always)]
    pub fn current_player(&self) -> usize {
        (self.trick_leader + self.trick_len as usize) & 3
    }

    #[inline(always)]
    pub fn is_finished(&self) -> bool {
        self.trick_idx >= 13
    }

    #[inline(always)]
    pub fn lead_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(self.trick_cards[0].suit())
        }
    }

    #[inline(always)]
    pub fn legal_moves_for_current(&self) -> CardSet {
        let p = self.current_player();
        legal_moves_with_profile(
            self.hands[p],
            self.lead_suit(),
            self.trick_idx,
            self.hearts_broken,
            self.qs_breaks_hearts,
        )
    }

    /// Play `card` for the current player. Returns `Some(CompletedTrick)` if this card finished the trick.
    #[inline]
    pub fn play_card(&mut self, card: Card) -> Option<CompletedTrick> {
        let p = self.current_player();
        debug_assert!(
            self.legal_moves_for_current().contains(card),
            "Illegal move {:?} by seat {} (legal: {:?}, hand: {:?}, trick: {}, broken: {})",
            card,
            p,
            self.legal_moves_for_current(),
            self.hands[p],
            self.trick_idx,
            self.hearts_broken
        );

        // Update void & trick-0 signals
        if self.trick_len > 0 {
            let lead_suit = self.trick_cards[0].suit();
            if card.suit() != lead_suit {
                self.void_mask[p] |= 1u8 << (lead_suit as u8);
                if self.trick_idx == 0 && card.is_penalty() {
                    self.only_penalty_trick0[p] = true;
                }
            }
        } else if self.trick_idx >= 1 && !self.hearts_broken && card.suit() == Suit::Hearts {
            crate::core::rules::record_unbroken_heart_lead(
                &mut self.void_mask[p], &mut self.only_penalty_trick0[p], self.qs_breaks_hearts,
            );
        }

        if crate::core::rules::breaks_hearts(card, self.qs_breaks_hearts) {
            self.hearts_broken = true;
        }

        self.hands[p].remove(card);
        self.played.insert(card);
        self.played_by[p].insert(card);
        self.trick_cards[self.trick_len as usize] = card;
        self.trick_len += 1;

        if self.trick_len == 4 {
            let (winner, pts) = resolve_trick(self.trick_leader, self.trick_cards);
            self.hand_points[winner] += pts;
            let completed = CompletedTrick {
                leader: self.trick_leader as u8,
                winner: winner as u8,
                points: pts,
                cards: self.trick_cards,
            };
            self.history[self.history_len as usize] = completed;
            self.history_len += 1;
            self.trick_idx += 1;
            self.trick_leader = winner;
            self.trick_len = 0;
            Some(completed)
        } else {
            None
        }
    }

    /// Construct the strictly legal imperfect-information view for `seat`.
    #[inline]
    pub fn view_for(&self, seat: usize) -> PlayerView {
        let mut hand_sizes = [0u8; 4];
        for p in 0..4 {
            hand_sizes[p] = self.hands[p].len() as u8;
        }
        PlayerView {
            seat,
            hand: self.hands[seat],
            initial_hand: self.initial_hands[seat],
            pass_dir: self.pass_dir,
            passed_out: self.passed[seat],
            passed_to: self.pass_dir.recipient(seat),
            received: self.received[seat],
            received_from: self.pass_dir.sender(seat),
            played: self.played,
            played_by: self.played_by,
            void_mask: self.void_mask,
            hand_sizes,
            only_penalty_trick0: self.only_penalty_trick0,
            trick_idx: self.trick_idx,
            trick_leader: self.trick_leader,
            trick_cards: self.trick_cards,
            trick_len: self.trick_len,
            hearts_broken: self.hearts_broken,
            hand_points: self.hand_points,
            match_scores: self.match_scores,
            target_score: self.target_score,
            objective: self.objective,
            allow_moon_minus_26: self.allow_moon_minus_26,
            qs_breaks_hearts: self.qs_breaks_hearts,
            history: self.history,
            history_len: self.history_len,
        }
    }

    /// Final scored points for this hand (applying Shoot the Moon) + optional moon shooter seat.
    #[inline(always)]
    pub fn final_hand_scores(&self) -> ([i16; 4], Option<usize>) {
        debug_assert!(self.is_finished());
        crate::core::scored_points_with_rules(
            self.match_scores,
            self.hand_points,
            self.target_score,
            self.objective,
            self.allow_moon_minus_26,
        )
    }
}

/// Summary statistics for a completed single hand.
#[derive(Copy, Clone, Debug)]
pub struct HandOutcome {
    pub raw_points: [u8; 4],
    pub scored_points: [i16; 4],
    pub moon_shooter: Option<usize>,
    pub qs_taker: usize,
}

/// Summary statistics for a completed 100-point match.
#[derive(Clone, Debug)]
pub struct MatchOutcome {
    pub final_scores: [i16; 4],
    /// Lowest-index first-place seat. Use first_place_shares for WTA statistics.
    pub winner: usize,
    pub hands_played: usize,
    pub moons_shot: [u32; 4],
    pub qs_taken: [u32; 4],
    pub total_hand_points: [i32; 4],
}

impl MatchOutcome {
    pub fn first_place_shares(&self) -> [f64; 4] {
        super::rules::first_place_shares(self.final_scores)
    }
}

/// Candidate play evaluation for advisor/explain mode.
#[derive(Clone, Debug)]
pub struct MoveEval {
    pub card: Card,
    pub score: f64,
    pub reason: String,
}

/// Candidate pass evaluation for advisor/explain mode.
#[derive(Clone, Debug)]
pub struct PassEval {
    pub cards: [Card; 3],
    pub score: f64,
    pub reason: String,
}

/// Private hand and public rules available before simultaneous passing.
#[derive(Clone, Copy)]
pub struct PassView {
    pub seat: usize,
    pub hand: CardSet,
    pub pass_dir: PassDirection,
    pub match_scores: [i16; 4],
    pub target_score: u16,
    pub objective: MatchObjective,
    pub allow_moon_minus_26: bool,
    pub qs_breaks_hearts: bool,
}

impl HandState {
    pub fn pass_view(&self, seat: usize) -> PassView {
        PassView {
            seat,
            hand: self.hands[seat],
            pass_dir: self.pass_dir,
            match_scores: self.match_scores,
            target_score: self.target_score,
            objective: self.objective,
            allow_moon_minus_26: self.allow_moon_minus_26,
            qs_breaks_hearts: self.qs_breaks_hearts,
        }
    }
}

/// Trait implemented by all Hearts bots.
pub trait Bot: Send + Sync {
    fn name(&self) -> &str;

    /// Choose 3 distinct cards from `hand` to pass in `pass_dir`.
    fn choose_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> [Card; 3];

    /// Rules-aware entry point with a compatible default for existing bots.
    fn choose_pass_for(&self, view: PassView) -> [Card; 3] {
        self.choose_pass(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
        )
    }

    /// Choose one legal card to play given the strictly imperfect-information `PlayerView`.
    fn choose_play(&self, view: &PlayerView) -> Card;

    /// Ranked candidate passes with scores and human-readable reasoning.
    fn explain_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        let best = self.choose_pass(seat, hand, pass_dir, match_scores, target_score);
        vec![PassEval {
            cards: best,
            score: 0.0,
            reason: format!("{} recommendation", self.name()),
        }]
    }

    fn explain_pass_for(&self, view: PassView) -> Vec<PassEval> {
        self.explain_pass(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
        )
    }

    /// Ranked legal plays with scores and human-readable reasoning.
    fn explain_play(&self, view: &PlayerView) -> Vec<MoveEval> {
        let best = self.choose_play(view);
        vec![MoveEval {
            card: best,
            score: 0.0,
            reason: format!("{} recommendation", self.name()),
        }]
    }
}

/// Play a single complete hand using the 4 given bots and a pre-dealt `Deal`.
pub fn play_hand(
    deal: Deal,
    pass_dir: PassDirection,
    match_scores: [i16; 4],
    target_score: u16,
    bots: [&dyn Bot; 4],
) -> (HandState, HandOutcome) {
    play_hand_with_objective(
        deal,
        pass_dir,
        match_scores,
        target_score,
        bots,
        MatchObjective::WinnerTakeAll,
        false,
    )
}

/// Like [`play_hand`] but with an explicit match objective / PlayOK moon rule
/// carried in every `PlayerView` (bots see `objective` / `allow_moon_minus_26`).
pub fn play_hand_with_objective(
    deal: Deal,
    pass_dir: PassDirection,
    match_scores: [i16; 4],
    target_score: u16,
    bots: [&dyn Bot; 4],
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> (HandState, HandOutcome) {
    let mut state = HandState::new_with_objective(
        deal,
        pass_dir,
        match_scores,
        target_score,
        objective,
        allow_moon_minus_26,
    );

    if pass_dir != PassDirection::Hold {
        let mut passes = [[Card::TWO_CLUBS; 3]; 4];
        for p in 0..4 {
            passes[p] = bots[p].choose_pass_for(state.pass_view(p));
        }
        state.apply_passes(passes);
    }

    let mut qs_taker = 0usize;
    while !state.is_finished() {
        let p = state.current_player();
        let view = state.view_for(p);
        let card = bots[p].choose_play(&view);
        if let Some(trick) = state.play_card(card) {
            if trick.cards.iter().any(|c| c.is_queen_spades()) {
                qs_taker = trick.winner as usize;
            }
        }
    }

    let (scored_points, moon_shooter) = state.final_hand_scores();
    let outcome = HandOutcome {
        raw_points: state.hand_points,
        scored_points,
        moon_shooter,
        qs_taker,
    };
    (state, outcome)
}

/// Play a complete 100-point CardGames.io match using a stream of pre-generated deals
/// (or generating more via `rng` if a match lasts longer than `deals.len()`).
pub fn play_match<R: Rng + ?Sized>(
    bots: [&dyn Bot; 4],
    target_score: u16,
    predealt: &[Deal],
    seat_rotation: usize,
    rng: &mut R,
) -> MatchOutcome {
    play_match_with_objective(
        bots,
        target_score,
        predealt,
        seat_rotation,
        rng,
        MatchObjective::WinnerTakeAll,
        false,
    )
}

/// Like [`play_match`] with an explicit objective. PlayOK pairwise matches
/// terminate via `match_is_terminal` (any score >= target) and the winner is
/// the pairwise-payoff argmax. When `allow_moon_minus_26` is set, a moon hand
/// selects the higher-utility branch between `-26` for the shooter and classic
/// `+26` for the others via `choose_moon_option`.
pub fn play_match_with_objective<R: Rng + ?Sized>(
    bots: [&dyn Bot; 4],
    target_score: u16,
    predealt: &[Deal],
    seat_rotation: usize,
    rng: &mut R,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> MatchOutcome {
    crate::core::rules::assert_reachable_target(target_score, objective);
    let mut scores = [0i16; 4];
    let mut hand_idx = 0usize;
    let mut moons_shot = [0u32; 4];
    let mut qs_taken = [0u32; 4];
    let mut total_hand_points = [0i32; 4];

    loop {
        let base_deal = if hand_idx < predealt.len() {
            predealt[hand_idx]
        } else {
            Deal::random(rng)
        };
        let deal = base_deal.rotated(seat_rotation);
        let pass_dir = PassDirection::from_hand_index(hand_idx);
        let (_state, outcome) = play_hand_with_objective(
            deal,
            pass_dir,
            scores,
            target_score,
            bots,
            objective,
            allow_moon_minus_26,
        );

        for p in 0..4 {
            scores[p] = scores[p].saturating_add(outcome.scored_points[p]);
            total_hand_points[p] += i32::from(outcome.scored_points[p]);
        }
        if let Some(m) = outcome.moon_shooter {
            moons_shot[m] += 1;
        }
        qs_taken[outcome.qs_taker] += 1;
        hand_idx += 1;

        if match_is_terminal(scores, target_score, objective) {
            let winner = (0..4).min_by_key(|&seat| scores[seat]).unwrap();
            return MatchOutcome {
                final_scores: scores,
                winner,
                hands_played: hand_idx,
                moons_shot,
                qs_taken,
                total_hand_points,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Rank;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    #[test]
    fn opening_ace_winner_with_hearts_and_queen() {
        let mut hands = [CardSet::EMPTY; 4];
        for (seat, idx) in [(0,0),(1,12),(2,1),(3,2),(1,36)] {
            hands[seat].insert(Card(idx));
        }
        for idx in 39..50 { hands[1].insert(Card(idx)); }
        for c in CardSet::FULL.iter() {
            if hands.iter().all(|h| !h.contains(c)) {
                hands.iter_mut().find(|h| h.len() < 13).unwrap().insert(c);
            }
        }
        for playok in [false, true] {
            let mut hand = HandState::new(Deal { hands }, PassDirection::Hold, [0; 4], 75);
            hand.qs_breaks_hearts = playok;
            for idx in [0,12,1,2] { hand.play_card(Card(idx)); }
            let legal = hand.legal_moves_for_current();
            assert_eq!(legal, hand.view_for(1).legal_moves());
            assert_eq!(legal.len(), if playok {12} else {1});
            if playok {
                hand.play_card(Card(39));
                assert_eq!(hand.void_mask[1], 3);
                assert!(hand.only_penalty_trick0[1]);
            }
        }
    }

    #[test]
    fn play_match_playok_moon_picks_optimal_plus_26_branch() {
        struct FixedBot;
        impl Bot for FixedBot {
            fn name(&self) -> &str {
                "FixedBot"
            }
            fn choose_pass(
                &self,
                _seat: usize,
                hand: CardSet,
                _pass_dir: PassDirection,
                _match_scores: [i16; 4],
                _target_score: u16,
            ) -> [Card; 3] {
                // Pass lowest 3 cards in hand
                let mut it = hand.iter();
                [it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]
            }
            fn choose_play(&self, view: &PlayerView) -> Card {
                let legal = view.legal_moves();
                if view.seat == 0 {
                    // Seat 0 always plays highest rank (wins every trick)
                    legal.iter().max_by_key(|c| (c.rank_u8(), c.suit() as u8)).unwrap()
                } else {
                    // Opponents always play lowest rank (feed seat 0)
                    legal.iter().min_by_key(|c| (c.rank_u8(), c.suit() as u8)).unwrap()
                }
            }
        }

        // Deal so that AFTER Left pass (each seat passes lowest 3 bit-index cards = clubs/diamonds):
        // Give Seat 0: 3 low clubs (passed to Seat 1) + 10 high cards (A/K/Q/J/T H, A/K/Q S, A/K D)
        // Give Seat 3: 2C, AC, KC (passed to Seat 0? No, 2C, 3C, 4C are lowest -> passed to Seat 0)
        // Wait: Seat 0 wins every trick if Seat 0 holds ALL Hearts and Spades high cards!
        // Make Seat 0 hold 3C, 4C, 5C (lowest 3, passed away) + A/K/Q/J/T/9/8 H + A/K/Q S = 13 cards.
        // Make Seat 3 hold 2C, AC, KC (3 cards in clubs = lowest 3 in Seat 3 if rest are D/S/H!)
        // Wait: 2C=0, AC=12, KC=11 are ALL < any Diamond (13..25), so Seat 3 passes 2C, KC, AC to Seat 0!
        // Then Seat 0 holds: 2C, KC, AC, A/K/Q/J/T/9/8 H, A/K/Q S!
        // Seat 0 leads 2C? Wait, on Trick 0 Seat 0 plays 2C (highest club? No, AC/KC beat 2C, so Seat 0 must lead 2C and lose Trick 0, which has 0 points!).
        // Then whoever wins Trick 0 leads, and Seat 0 wins EVERY point card (all Hearts & QS)!
        // Let's verify: Seat 0 has 7 highest hearts (8H..AH) + QS/KS/AS, so Seat 0 takes ALL 13 hearts + QS = 26 pts!
        let mut h0 = CardSet::EMPTY;
        let mut h1 = CardSet::EMPTY;
        let mut h2 = CardSet::EMPTY;
        let mut h3 = CardSet::EMPTY;

        // Seat 0 pre-pass: 3C,4C,5C (passed to Seat 1) + 8H..AH (7) + QS,KS,AS (3) = 13
        for c in [
            Card::new(Suit::Clubs, Rank::Three),
            Card::new(Suit::Clubs, Rank::Four),
            Card::new(Suit::Clubs, Rank::Five),
            Card::new(Suit::Hearts, Rank::Eight),
            Card::new(Suit::Hearts, Rank::Nine),
            Card::new(Suit::Hearts, Rank::Ten),
            Card::new(Suit::Hearts, Rank::Jack),
            Card::new(Suit::Hearts, Rank::Queen),
            Card::new(Suit::Hearts, Rank::King),
            Card::new(Suit::Hearts, Rank::Ace),
            Card::new(Suit::Spades, Rank::Queen),
            Card::new(Suit::Spades, Rank::King),
            Card::new(Suit::Spades, Rank::Ace),
        ] {
            h0.insert(c);
        }
        // Seat 3 pre-pass: 2C, KC, AC (passed to Seat 0) + 10 high/mid Diamonds (4D..KD)
        for c in [
            Card::TWO_CLUBS,
            Card::new(Suit::Clubs, Rank::King),
            Card::new(Suit::Clubs, Rank::Ace),
            Card::new(Suit::Diamonds, Rank::Four),
            Card::new(Suit::Diamonds, Rank::Five),
            Card::new(Suit::Diamonds, Rank::Six),
            Card::new(Suit::Diamonds, Rank::Seven),
            Card::new(Suit::Diamonds, Rank::Eight),
            Card::new(Suit::Diamonds, Rank::Nine),
            Card::new(Suit::Diamonds, Rank::Ten),
            Card::new(Suit::Diamonds, Rank::Jack),
            Card::new(Suit::Diamonds, Rank::Queen),
            Card::new(Suit::Diamonds, Rank::King),
        ] {
            h3.insert(c);
        }
        // Distribute remaining 26 cards evenly between h1 and h2
        let rem = CardSet::FULL.difference(h0.union(h3));
        for (idx, c) in rem.iter().enumerate() {
            if idx < 13 {
                h1.insert(c);
            } else {
                h2.insert(c);
            }
        }
        let deal = Deal {
            hands: [h0, h1, h2, h3],
        };
        let bot = FixedBot;
        let bots: [&dyn Bot; 4] = [&bot, &bot, &bot, &bot];
        let mut rng = SmallRng::seed_from_u64(1);

        // At target_score = 26 and scores = [0, 0, 0, 0], seat 0 shooting the moon MUST choose
        // `+26` to opponents -> [0, 26, 26, 26] (immediate terminal 50.0 win in 1 hand),
        // NOT unconditional `-26` ([-26, 0, 0, 0], non-terminal)!
        for (target, objective) in [(u16::MAX, MatchObjective::WinnerTakeAll), (0, MatchObjective::PlayOkPairwise)] {
            let stopped = std::panic::catch_unwind(|| {
                play_match_with_objective([&FixedBot; 4], target, &[], 0, &mut SmallRng::seed_from_u64(1), objective, false)
            });
            assert!(stopped.is_err());
        }
        let out = play_match_with_objective(
            bots,
            26,
            &[deal],
            0,
            &mut rng,
            MatchObjective::PlayOkPairwise,
            true,
        );
        assert_eq!(out.hands_played, 1, "should terminate immediately via +26 moon branch: {out:?}");
        assert_eq!(out.moons_shot, [1, 0, 0, 0]);
        assert_eq!(out.final_scores, [0, 26, 26, 26]);
        assert_eq!(out.total_hand_points, [0, 26, 26, 26]);
        assert_eq!(out.winner, 0);
        let (st, hand) = play_hand_with_objective(
            deal,
            PassDirection::Left,
            [60, 0, 65, 70],
            75,
            bots,
            MatchObjective::WinnerTakeAll,
            true,
        );
        assert_eq!(hand.scored_points, [-26, 0, 0, 0]);
        assert_eq!(st.final_hand_scores(), (hand.scored_points, Some(0)));
    }
}
