use serde::{Deserialize, Serialize};
use std::fmt;

pub const NUM_PLAYERS: usize = 4;
pub const NUM_SUITS: usize = 4;
pub const NUM_RANKS: usize = 13;
pub const NUM_CARDS: usize = 52;
pub const CARDS_PER_HAND: usize = 13;
pub const PASS_COUNT: usize = 3;

pub const FULL_DECK_BITS: u64 = (1u64 << 52) - 1;
pub const CLUBS_BITS: u64 = 0x1FFF;
pub const DIAMONDS_BITS: u64 = 0x1FFF << 13;
pub const SPADES_BITS: u64 = 0x1FFF << 26;
pub const HEARTS_BITS: u64 = 0x1FFF << 39;
pub const QS_INDEX: u8 = 26 + 10; // Suit::Spades (2) * 13 + Rank::Queen (10) = 36
pub const QS_BIT: u64 = 1u64 << QS_INDEX;
pub const TWO_CLUBS_INDEX: u8 = 0;
pub const TWO_CLUBS_BIT: u64 = 1u64 << TWO_CLUBS_INDEX;
pub const POINTS_BITS: u64 = HEARTS_BITS | QS_BIT;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum Suit {
    Clubs = 0,
    Diamonds = 1,
    Spades = 2,
    Hearts = 3,
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts];

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Suit {
        match v {
            0 => Suit::Clubs,
            1 => Suit::Diamonds,
            2 => Suit::Spades,
            _ => Suit::Hearts,
        }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn shift(self) -> u32 {
        (self as u32) * 13
    }

    #[inline(always)]
    pub const fn mask_bits(self) -> u64 {
        0x1FFFu64 << self.shift()
    }

    #[inline(always)]
    pub const fn symbol(self) -> char {
        match self {
            Suit::Clubs => '♣',
            Suit::Diamonds => '♦',
            Suit::Spades => '♠',
            Suit::Hearts => '♥',
        }
    }

    #[inline(always)]
    pub const fn ascii_char(self) -> char {
        match self {
            Suit::Clubs => 'C',
            Suit::Diamonds => 'D',
            Suit::Spades => 'S',
            Suit::Hearts => 'H',
        }
    }

    pub fn from_char(c: char) -> Option<Suit> {
        match c.to_ascii_uppercase() {
            'C' | '♣' => Some(Suit::Clubs),
            'D' | '♦' => Some(Suit::Diamonds),
            'S' | '♠' => Some(Suit::Spades),
            'H' | '♥' => Some(Suit::Hearts),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum Rank {
    Two = 0,
    Three = 1,
    Four = 2,
    Five = 3,
    Six = 4,
    Seven = 5,
    Eight = 6,
    Nine = 7,
    Ten = 8,
    Jack = 9,
    Queen = 10,
    King = 11,
    Ace = 12,
}

impl Rank {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Rank {
        match v {
            0 => Rank::Two,
            1 => Rank::Three,
            2 => Rank::Four,
            3 => Rank::Five,
            4 => Rank::Six,
            5 => Rank::Seven,
            6 => Rank::Eight,
            7 => Rank::Nine,
            8 => Rank::Ten,
            9 => Rank::Jack,
            10 => Rank::Queen,
            11 => Rank::King,
            _ => Rank::Ace,
        }
    }

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn char(self) -> char {
        match self {
            Rank::Two => '2',
            Rank::Three => '3',
            Rank::Four => '4',
            Rank::Five => '5',
            Rank::Six => '6',
            Rank::Seven => '7',
            Rank::Eight => '8',
            Rank::Nine => '9',
            Rank::Ten => 'T',
            Rank::Jack => 'J',
            Rank::Queen => 'Q',
            Rank::King => 'K',
            Rank::Ace => 'A',
        }
    }

    pub fn from_char(c: char) -> Option<Rank> {
        match c.to_ascii_uppercase() {
            '2' => Some(Rank::Two),
            '3' => Some(Rank::Three),
            '4' => Some(Rank::Four),
            '5' => Some(Rank::Five),
            '6' => Some(Rank::Six),
            '7' => Some(Rank::Seven),
            '8' => Some(Rank::Eight),
            '9' => Some(Rank::Nine),
            'T' => Some(Rank::Ten),
            'J' => Some(Rank::Jack),
            'Q' => Some(Rank::Queen),
            'K' => Some(Rank::King),
            'A' => Some(Rank::Ace),
            _ => None,
        }
    }
}

/// Compact 1-byte card representation (0..52).
/// Clubs: 0..13, Diamonds: 13..26, Spades: 26..39, Hearts: 39..52.
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct Card(pub u8);

impl Card {
    pub const TWO_CLUBS: Card = Card(TWO_CLUBS_INDEX);
    pub const ACE_CLUBS: Card = Card(12);
    pub const QUEEN_SPADES: Card = Card(QS_INDEX);
    pub const KING_SPADES: Card = Card(26 + 11);
    pub const ACE_SPADES: Card = Card(26 + 12);
    pub const JACK_SPADES: Card = Card(26 + 9);
    pub const TWO_HEARTS: Card = Card(39);
    pub const ACE_HEARTS: Card = Card(51);
    pub const KING_HEARTS: Card = Card(50);
    pub const QUEEN_HEARTS: Card = Card(49);

    #[inline(always)]
    pub const fn new(suit: Suit, rank: Rank) -> Card {
        Card((suit as u8) * 13 + (rank as u8))
    }

    #[inline(always)]
    pub const fn from_index(idx: u8) -> Card {
        debug_assert!(idx < 52);
        Card(idx)
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn suit(self) -> Suit {
        Suit::from_u8(self.0 / 13)
    }

    #[inline(always)]
    pub const fn rank(self) -> Rank {
        Rank::from_u8(self.0 % 13)
    }

    #[inline(always)]
    pub const fn rank_u8(self) -> u8 {
        self.0 % 13
    }

    #[inline(always)]
    pub const fn suit_idx(self) -> usize {
        (self.0 / 13) as usize
    }

    #[inline(always)]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    #[inline(always)]
    pub const fn points(self) -> u8 {
        if self.0 >= 39 {
            1
        } else if self.0 == QS_INDEX {
            13
        } else {
            0
        }
    }

    #[inline(always)]
    pub const fn is_heart(self) -> bool {
        self.0 >= 39
    }

    #[inline(always)]
    pub const fn is_queen_spades(self) -> bool {
        self.0 == QS_INDEX
    }

    #[inline(always)]
    pub const fn is_penalty(self) -> bool {
        self.0 >= 39 || self.0 == QS_INDEX
    }

    pub fn parse(s: &str) -> Option<Card> {
        let s = s.trim();
        let chars: Vec<char> = s.chars().collect();
        if chars.len() == 2 {
            let r = Rank::from_char(chars[0])?;
            let su = Suit::from_char(chars[1])?;
            Some(Card::new(su, r))
        } else if chars.len() == 3 && chars[0] == '1' && chars[1] == '0' {
            let su = Suit::from_char(chars[2])?;
            Some(Card::new(su, Rank::Ten))
        } else {
            None
        }
    }

    pub fn colored_str(self) -> String {
        match self.suit() {
            Suit::Hearts | Suit::Diamonds => {
                format!("\x1b[31m{}{}\x1b[0m", self.rank().char(), self.suit().symbol())
            }
            Suit::Spades if self.is_queen_spades() => {
                format!("\x1b[1;35m{}{}\x1b[0m", self.rank().char(), self.suit().symbol())
            }
            _ => format!("{}{}", self.rank().char(), self.suit().symbol()),
        }
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.rank().char(), self.suit().symbol())
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.rank().char(), self.suit().ascii_char())
    }
}

/// 64-bit bitboard representing any subset of the 52-card deck.
#[derive(Copy, Clone, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct CardSet(pub u64);

impl CardSet {
    pub const EMPTY: CardSet = CardSet(0);
    pub const FULL: CardSet = CardSet(FULL_DECK_BITS);
    pub const HEARTS: CardSet = CardSet(HEARTS_BITS);
    pub const SPADES: CardSet = CardSet(SPADES_BITS);
    pub const DIAMONDS: CardSet = CardSet(DIAMONDS_BITS);
    pub const CLUBS: CardSet = CardSet(CLUBS_BITS);
    pub const POINTS: CardSet = CardSet(POINTS_BITS);
    pub const QUEEN_SPADES: CardSet = CardSet(QS_BIT);

    #[inline(always)]
    pub const fn from_card(c: Card) -> CardSet {
        CardSet(c.bit())
    }

    #[inline(always)]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    #[inline(always)]
    pub const fn contains(self, c: Card) -> bool {
        (self.0 & c.bit()) != 0
    }

    #[inline(always)]
    pub fn insert(&mut self, c: Card) {
        self.0 |= c.bit();
    }

    #[inline(always)]
    pub fn remove(&mut self, c: Card) {
        self.0 &= !c.bit();
    }

    #[inline(always)]
    pub const fn with(self, c: Card) -> CardSet {
        CardSet(self.0 | c.bit())
    }

    #[inline(always)]
    pub const fn without(self, c: Card) -> CardSet {
        CardSet(self.0 & !c.bit())
    }

    #[inline(always)]
    pub const fn union(self, other: CardSet) -> CardSet {
        CardSet(self.0 | other.0)
    }

    #[inline(always)]
    pub const fn intersection(self, other: CardSet) -> CardSet {
        CardSet(self.0 & other.0)
    }

    #[inline(always)]
    pub const fn difference(self, other: CardSet) -> CardSet {
        CardSet(self.0 & !other.0)
    }

    #[inline(always)]
    pub const fn complement(self) -> CardSet {
        CardSet(FULL_DECK_BITS & !self.0)
    }

    #[inline(always)]
    pub const fn suit_bits(self, suit: Suit) -> u16 {
        ((self.0 >> suit.shift()) & 0x1FFF) as u16
    }

    #[inline(always)]
    pub const fn suit_mask(self, suit: Suit) -> CardSet {
        CardSet(self.0 & suit.mask_bits())
    }

    #[inline(always)]
    pub const fn suit_len(self, suit: Suit) -> u32 {
        self.suit_bits(suit).count_ones()
    }

    #[inline(always)]
    pub const fn has_suit(self, suit: Suit) -> bool {
        (self.0 & suit.mask_bits()) != 0
    }

    #[inline(always)]
    pub const fn has_qs(self) -> bool {
        (self.0 & QS_BIT) != 0
    }

    #[inline(always)]
    pub const fn hearts_count(self) -> u32 {
        (self.0 & HEARTS_BITS).count_ones()
    }

    #[inline(always)]
    pub const fn points(self) -> u8 {
        ((self.0 & HEARTS_BITS).count_ones() as u8) + if (self.0 & QS_BIT) != 0 { 13 } else { 0 }
    }

    #[inline(always)]
    pub const fn lowest_in_suit(self, suit: Suit) -> Option<Card> {
        let bits = self.suit_bits(suit);
        if bits == 0 {
            None
        } else {
            Some(Card((suit as u8) * 13 + bits.trailing_zeros() as u8))
        }
    }

    #[inline(always)]
    pub const fn highest_in_suit(self, suit: Suit) -> Option<Card> {
        let bits = self.suit_bits(suit);
        if bits == 0 {
            None
        } else {
            Some(Card((suit as u8) * 13 + (15 - bits.leading_zeros() as u8)))
        }
    }

    /// Highest card in `suit` with rank strictly less than `max_rank`.
    #[inline(always)]
    pub const fn highest_below(self, suit: Suit, max_rank: u8) -> Option<Card> {
        let mask = ((1u16 << max_rank) - 1) & self.suit_bits(suit);
        if mask == 0 {
            None
        } else {
            Some(Card((suit as u8) * 13 + (15 - mask.leading_zeros() as u8)))
        }
    }

    /// Lowest card in `suit` with rank strictly greater than `min_rank`.
    #[inline(always)]
    pub const fn lowest_above(self, suit: Suit, min_rank: u8) -> Option<Card> {
        if min_rank >= 12 {
            return None;
        }
        let mask = self.suit_bits(suit) & !((1u16 << (min_rank + 1)) - 1);
        if mask == 0 {
            None
        } else {
            Some(Card((suit as u8) * 13 + mask.trailing_zeros() as u8))
        }
    }

    #[inline(always)]
    pub const fn count_below(self, suit: Suit, rank: u8) -> u32 {
        let mask = self.suit_bits(suit) & ((1u16 << rank) - 1);
        mask.count_ones()
    }

    #[inline(always)]
    pub const fn count_above(self, suit: Suit, rank: u8) -> u32 {
        if rank >= 12 {
            return 0;
        }
        let mask = self.suit_bits(suit) & !((1u16 << (rank + 1)) - 1);
        mask.count_ones()
    }

    #[inline(always)]
    pub fn first(self) -> Option<Card> {
        if self.0 == 0 {
            None
        } else {
            Some(Card(self.0.trailing_zeros() as u8))
        }
    }

    #[inline(always)]
    pub fn iter(self) -> CardSetIter {
        CardSetIter(self.0)
    }

    pub fn to_vec(self) -> Vec<Card> {
        self.iter().collect()
    }

    pub fn format_grouped(self, colored: bool) -> String {
        let mut parts = Vec::new();
        for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts] {
            let s = self.suit_mask(suit);
            if !s.is_empty() {
                let mut cards: Vec<Card> = s.iter().collect();
                cards.reverse(); // High to low
                let line: Vec<String> = cards
                    .into_iter()
                    .map(|c| {
                        if colored {
                            c.colored_str()
                        } else {
                            c.to_string()
                        }
                    })
                    .collect();
                parts.push(line.join(" "));
            }
        }
        parts.join("  |  ")
    }
}

pub struct CardSetIter(u64);

impl Iterator for CardSetIter {
    type Item = Card;

    #[inline(always)]
    fn next(&mut self) -> Option<Card> {
        if self.0 == 0 {
            None
        } else {
            let tz = self.0.trailing_zeros() as u8;
            self.0 &= self.0 - 1;
            Some(Card(tz))
        }
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count_ones() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for CardSetIter {}

impl fmt::Debug for CardSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, c) in self.iter().enumerate() {
            if i > 0 {
                write!(f, " ")?;
            }
            write!(f, "{:?}", c)?;
        }
        write!(f, "]")
    }
}

impl fmt::Display for CardSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.format_grouped(false))
    }
}

/// Pass direction cycle matching CardGames.io: Left -> Right -> Across -> Hold.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PassDirection {
    Left = 0,
    Right = 1,
    Across = 2,
    Hold = 3,
}

impl PassDirection {
    #[inline(always)]
    pub const fn from_hand_index(hand_idx: usize) -> PassDirection {
        match hand_idx % 4 {
            0 => PassDirection::Left,
            1 => PassDirection::Right,
            2 => PassDirection::Across,
            _ => PassDirection::Hold,
        }
    }

    /// Seat that receives cards passed by `seat`.
    #[inline(always)]
    pub const fn recipient(self, seat: usize) -> Option<usize> {
        match self {
            PassDirection::Left => Some((seat + 1) & 3),
            PassDirection::Right => Some((seat + 3) & 3),
            PassDirection::Across => Some((seat + 2) & 3),
            PassDirection::Hold => None,
        }
    }

    /// Seat that sends cards to `seat`.
    #[inline(always)]
    pub const fn sender(self, seat: usize) -> Option<usize> {
        match self {
            PassDirection::Left => Some((seat + 3) & 3),
            PassDirection::Right => Some((seat + 1) & 3),
            PassDirection::Across => Some((seat + 2) & 3),
            PassDirection::Hold => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            PassDirection::Left => "Left",
            PassDirection::Right => "Right",
            PassDirection::Across => "Across",
            PassDirection::Hold => "Hold (No Pass)",
        }
    }
}
