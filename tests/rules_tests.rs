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
