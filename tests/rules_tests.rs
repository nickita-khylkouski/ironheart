use ironheart::core::*;

#[test]
fn test_card_bitboard_basics() {
    assert_eq!(Card::TWO_CLUBS.suit(), Suit::Clubs);
    assert_eq!(Card::TWO_CLUBS.rank(), Rank::Two);
    assert_eq!(Card::TWO_CLUBS.points(), 0);

    assert_eq!(Card::QUEEN_SPADES.suit(), Suit::Spades);
    assert_eq!(Card::QUEEN_SPADES.rank(), Rank::Queen);
    assert_eq!(Card::QUEEN_SPADES.points(), 13);
    assert!(Card::QUEEN_SPADES.is_queen_spades());
    assert!(!Card::QUEEN_SPADES.is_heart());

    assert_eq!(Card::ACE_HEARTS.suit(), Suit::Hearts);
    assert_eq!(Card::ACE_HEARTS.rank(), Rank::Ace);
    assert_eq!(Card::ACE_HEARTS.points(), 1);
    assert!(Card::ACE_HEARTS.is_heart());

    assert_eq!(CardSet::FULL.len(), 52);
    assert_eq!(CardSet::FULL.points(), 26);
    assert_eq!(CardSet::HEARTS.points(), 13);
    assert_eq!(CardSet::QUEEN_SPADES.points(), 13);
}

#[test]
fn test_qs_does_not_break_hearts_cardgames_io() {
    // CardGames.io exact rule: Q♠ can be played/led after trick 0 even before hearts break,
    // and playing Q♠ does NOT break hearts!
    let hand = CardSet::EMPTY
        .with(Card::QUEEN_SPADES)
        .with(Card::TWO_HEARTS)
        .with(Card::ACE_HEARTS);

    // Leading on trick 1 before hearts broken: only Q♠ is legal (not Hearts!)
    let legal = legal_moves(hand, None, 1, false);
    assert_eq!(legal, CardSet::from_card(Card::QUEEN_SPADES));

    // Leading on trick 1 with ONLY hearts before hearts broken: all hearts legal
    let all_hearts = CardSet::EMPTY.with(Card::TWO_HEARTS).with(Card::ACE_HEARTS);
    assert_eq!(legal_moves(all_hearts, None, 1, false), all_hearts);
}

#[test]
fn test_trick0_no_points_except_forced() {
    // Void in clubs on trick 0: cannot play Hearts or Q♠ if holding any non-point card
    let hand = CardSet::EMPTY
        .with(Card::QUEEN_SPADES)
        .with(Card::ACE_HEARTS)
        .with(Card::new(Suit::Diamonds, Rank::Three));
    let legal = legal_moves(hand, Some(Suit::Clubs), 0, false);
    assert_eq!(legal, CardSet::from_card(Card::new(Suit::Diamonds, Rank::Three)));

    // Edge case: holding ONLY penalty cards and void in clubs on trick 0
    let only_pts = CardSet::EMPTY
        .with(Card::QUEEN_SPADES)
        .with(Card::ACE_HEARTS);
    assert_eq!(legal_moves(only_pts, Some(Suit::Clubs), 0, false), only_pts);
}

#[test]
fn test_shoot_the_moon_and_match_tiebreak() {
    let (scored, shooter) = score_hand([0, 26, 0, 0]);
    assert_eq!(shooter, Some(1));
    assert_eq!(scored, [26, 0, 26, 26]);

    // Tie at lowest score when >= 100 continues!
    assert_eq!(match_winner([42, 42, 105, 80], 100), None);
    // Unique lowest score when >= 100 finishes!
    assert_eq!(match_winner([41, 42, 105, 80], 100), Some(0));
    // Nobody at 100 yet
    assert_eq!(match_winner([10, 42, 99, 80], 100), None);
}

#[test]
fn test_pass_directions() {
    assert_eq!(PassDirection::from_hand_index(0), PassDirection::Left);
    assert_eq!(PassDirection::from_hand_index(1), PassDirection::Right);
    assert_eq!(PassDirection::from_hand_index(2), PassDirection::Across);
    assert_eq!(PassDirection::from_hand_index(3), PassDirection::Hold);
    assert_eq!(PassDirection::from_hand_index(4), PassDirection::Left);

    assert_eq!(PassDirection::Left.recipient(0), Some(1));
    assert_eq!(PassDirection::Left.sender(1), Some(0));
    assert_eq!(PassDirection::Right.recipient(0), Some(3));
    assert_eq!(PassDirection::Right.sender(3), Some(0));
    assert_eq!(PassDirection::Across.recipient(0), Some(2));
}

#[test]
fn test_sampler_play_clues_downweight_qs_after_duck_under_ace() {
    use ironheart::search::sampler::sample_worlds;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    // Build a realistic Trick-2 state where Seat 1 led A♠ and Seat 2 followed 3♠ (ducked under A♠!),
    // while Q♠ is still unseen in Seat 2 or Seat 3.
    let mut deal_hands = [CardSet::EMPTY; 4];
    deal_hands[0] = CardSet::EMPTY
        .with(Card::TWO_CLUBS)
        .with(Card::new(Suit::Spades, Rank::Two))
        .with(Card::new(Suit::Diamonds, Rank::Two))
        .with(Card::new(Suit::Diamonds, Rank::Three))
        .with(Card::new(Suit::Diamonds, Rank::Four))
        .with(Card::new(Suit::Diamonds, Rank::Five))
        .with(Card::new(Suit::Diamonds, Rank::Six))
        .with(Card::new(Suit::Diamonds, Rank::Seven))
        .with(Card::new(Suit::Diamonds, Rank::Eight))
        .with(Card::new(Suit::Diamonds, Rank::Nine))
        .with(Card::new(Suit::Diamonds, Rank::Ten))
        .with(Card::new(Suit::Diamonds, Rank::Jack))
        .with(Card::new(Suit::Diamonds, Rank::Queen));

    let rest: Vec<Card> = CardSet::FULL.difference(deal_hands[0]).iter().collect();
    // Place A♠ in seat 1, 3♠ in seat 2, Q♠ in seat 3 explicitly
    let mut pool = CardSet::FULL.difference(deal_hands[0]);
    let as_card = Card::ACE_SPADES;
    let s3 = Card::new(Suit::Spades, Rank::Three);
    let qs = Card::QUEEN_SPADES;
    let s4 = Card::new(Suit::Spades, Rank::Four);
    let c3 = Card::new(Suit::Clubs, Rank::Three);
    let c4 = Card::new(Suit::Clubs, Rank::Four);
    let c5 = Card::new(Suit::Clubs, Rank::Five);
    for c in [as_card, s3, qs, s4, c3, c4, c5] {
        pool.remove(c);
    }
    deal_hands[1] = CardSet::EMPTY.with(c3).with(as_card);
    deal_hands[2] = CardSet::EMPTY.with(c4).with(s3);
    deal_hands[3] = CardSet::EMPTY.with(c5).with(qs).with(s4);
    let mut rem_iter = pool.iter();
    for seat in 1..4 {
        while deal_hands[seat].len() < 13 {
            deal_hands[seat].insert(rem_iter.next().unwrap());
        }
    }
    let _ = rest;

    let mut st = HandState::new(Deal { hands: deal_hands }, PassDirection::Hold, [0; 4], 100);
    // Trick 0: seat 0 leads 2♣, seats 1,2,3 follow clubs -> seat 3 wins with 5♣
    st.play_card(Card::TWO_CLUBS);
    st.play_card(c3);
    st.play_card(c4);
    st.play_card(c5);
    // Trick 1: seat 3 leads 4♠, seat 0 plays 2♠, seat 1 plays A♠, seat 2 follows 3♠ (under A♠!) -> seat 1 wins
    st.play_card(s4);
    st.play_card(Card::new(Suit::Spades, Rank::Two));
    st.play_card(as_card);
    st.play_card(s3);

    let view = st.view_for(0);
    let mut rng = SmallRng::seed_from_u64(12345);
    let worlds = sample_worlds(&view, 300, &mut rng);
    assert!(!worlds.is_empty());

    let mut w_s1_qs = 0.0;
    let mut n_s1_qs = 0usize;
    let mut w_s2_qs = 0.0;
    let mut n_s2_qs = 0usize;
    let mut w_s3_qs = 0.0;
    let mut n_s3_qs = 0usize;
    for w in &worlds {
        assert_eq!(w.hands[0], view.hand);
        if w.hands[1].has_qs() {
            w_s1_qs += w.weight;
            n_s1_qs += 1;
        }
        if w.hands[2].has_qs() {
            w_s2_qs += w.weight;
            n_s2_qs += 1;
        }
        if w.hands[3].has_qs() {
            w_s3_qs += w.weight;
            n_s3_qs += 1;
        }
    }
    assert!(n_s1_qs > 0 && n_s2_qs > 0 && n_s3_qs > 0);
    // Seat 2 ducked under A♠ (exp(-1.35)≈0.259) < Seat 3 led 4♠ (exp(-0.75)≈0.472) < Seat 1 played A♠ in 3rd (exp(+0.45)≈1.568)!
    let avg_s1 = w_s1_qs / n_s1_qs as f64;
    let avg_s2 = w_s2_qs / n_s2_qs as f64;
    let avg_s3 = w_s3_qs / n_s3_qs as f64;
    assert!(
        avg_s2 < avg_s3 * 0.65 && avg_s3 < avg_s1 * 0.40,
        "Expected exact PlayClues ordering s2 < s3 < s1 (s2={avg_s2:.3}, s3={avg_s3:.3}, s1={avg_s1:.3})"
    );
}

#[test]
fn test_grandmaster_v2_pass_and_play_valid() {
    use ironheart::bots::HeuristicWeights;
    use ironheart::search::{GrandmasterBot, PimcConfig};
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    let bot = GrandmasterBot::new("gm-test", HeuristicWeights::gen5_champion(), PimcConfig::fast());
    let mut rng = SmallRng::seed_from_u64(99);
    let deal = Deal::random(&mut rng);
    let evals = bot.explain_pass(0, deal.hands[0], PassDirection::Left, [0, 0, 0, 0], 100);
    assert!(!evals.is_empty());
    for &c in &evals[0].cards {
        assert!(deal.hands[0].contains(c));
    }

    let mut st = HandState::new(deal, PassDirection::Hold, [20, 40, 60, 80], 100);
    while !st.is_finished() {
        let p = st.current_player();
        let pv = st.view_for(p);
        let mv = bot.choose_play(&pv);
        assert!(pv.legal_moves().contains(mv));
        st.play_card(mv);
    }
    let (scored, _) = st.final_hand_scores();
    let total: u16 = scored.iter().map(|&x| x as u16).sum();
    assert!(total == 26 || total == 78);
}
