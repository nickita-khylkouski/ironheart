//! Canonical observation encoder (V5 spec §1.1, §4.1, §0).
//!
//! - `OBS_SCHEMA = 0x0005_0001`, relative seats `r = (abs - my) & 3`.
//! - `CanonicalObs` is exactly 418 logical `u8` fields: `cards[52][7]` + `globals[54]`.
//! - `initial_hand` is NEVER used.
//! - Sparse bag layout (shared canonical layout for belief D=64 and play D=144):
//!   binary planes 0,1,2,5 (52 rows each), domain `(card, mask-1)` (52*7),
//!   joint history `((card*52 + ordinal-1)*4 + rel_actor)` (52*52*4),
//!   then all 54 globals in offset order, each with `max_encoded_value+1` rows
//!   (see [`GLOBAL_TABLE_SIZES`]). Total [`PLAY_BAG_ROWS`] = 14272 rows.
//! - Pass bag (§3): 52 hand rows + the same 54 global tables = [`PASS_BAG_ROWS`] = 2936 rows.
//!
//! Global `max_encoded_value` per field (table size = max+1):
//! score/target bytes 255, voids/penalty/hearts/known bits 1, hand sizes & suit
//! counts 13, hand points 26, phase 1, pass_dir 3, seat-valued globals 4
//! (value 4 = unavailable), trick_idx 12, trick_len 3, rules_id 2, table points 16.

use crate::core::PlayerView;
use crate::core::card::{Card, CardSet, FULL_DECK_BITS, PassDirection, Suit};
use crate::core::rules::{MatchObjective, resolve_trick};
use crate::core::utility::{hand_outcome_utility_with_rules, match_scores_utility_for};

pub const OBS_SCHEMA: u32 = 0x0005_0001;

/// Wave 1 rules/objective identity carried by shards, checkpoints and weights.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum ModelRules {
    CardGamesIo100 = 1,
    PlayOk75Pairwise = 2,
    PlayOk75Wta = 3,
}

impl ModelRules {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::CardGamesIo100),
            2 => Some(Self::PlayOk75Pairwise),
            3 => Some(Self::PlayOk75Wta),
            _ => None,
        }
    }
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
    /// Match the live objective to its checkpoint profile.
    pub const fn from_match(objective: MatchObjective, minus: bool) -> Self {
        match objective {
            MatchObjective::PlayOkSharedFirst => Self::PlayOk75Wta,
            MatchObjective::WinnerTakeAll if minus => Self::PlayOk75Wta,
            MatchObjective::WinnerTakeAll => Self::CardGamesIo100,
            MatchObjective::PlayOkPairwise => Self::PlayOk75Pairwise,
        }
    }
    pub const fn target_score(self) -> u16 {
        match self {
            Self::CardGamesIo100 => 100,
            Self::PlayOk75Pairwise | Self::PlayOk75Wta => 75,
        }
    }
    pub const fn objective(self) -> MatchObjective {
        match self {
            Self::PlayOk75Wta => MatchObjective::PlayOkSharedFirst,
            Self::CardGamesIo100 => MatchObjective::WinnerTakeAll,
            Self::PlayOk75Pairwise => MatchObjective::PlayOkPairwise,
        }
    }
    pub const fn allow_moon_minus_26(self) -> bool {
        match self {
            Self::CardGamesIo100 => false,
            Self::PlayOk75Pairwise | Self::PlayOk75Wta => true,
        }
    }
}

/// Closed V5 profile set for existing consumers. New checkpoints use [`ModelRules`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum RulesId {
    CardGamesIo100 = 1,
    PlayOk75Pairwise = 2,
}

impl RulesId {
    pub const fn from_u32(id: u32) -> Option<Self> {
        match id {
            1 => Some(Self::CardGamesIo100),
            2 => Some(Self::PlayOk75Pairwise),
            _ => None,
        }
    }
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
    const fn profile(self) -> ModelRules {
        match self {
            Self::CardGamesIo100 => ModelRules::CardGamesIo100,
            Self::PlayOk75Pairwise => ModelRules::PlayOk75Pairwise,
        }
    }
    pub const fn target_score(self) -> u16 {
        self.profile().target_score()
    }
    pub const fn objective(self) -> MatchObjective {
        self.profile().objective()
    }
    pub const fn allow_moon_minus_26(self) -> bool {
        self.profile().allow_moon_minus_26()
    }
}

impl From<RulesId> for ModelRules {
    fn from(id: RulesId) -> Self {
        id.profile()
    }
}

/// Historical V5 files and current PlayOK records share their byte layout. V5 did
/// not break hearts on the queen. Live variants can specify that rule independently.
pub struct RecordRules {
    pub profile: ModelRules,
    pub qs_breaks_hearts: bool,
}

impl From<RulesId> for RecordRules {
    fn from(id: RulesId) -> Self {
        Self {
            profile: id.profile(),
            qs_breaks_hearts: false,
        }
    }
}

impl From<ModelRules> for RecordRules {
    fn from(profile: ModelRules) -> Self {
        Self {
            profile,
            qs_breaks_hearts: profile != ModelRules::CardGamesIo100,
        }
    }
}

/// Match utility on `[0,1]`: Wave 1 WTA `[0,100]` / 100, PlayOK pairwise `[0,50]` / 50.
pub fn u01_from_scores(scores: [i16; 4], target: u16, rules: impl Into<ModelRules>) -> [f32; 4] {
    let rules = rules.into();
    let u = match_scores_utility_for(scores, target, rules.objective());
    let scale = match rules {
        ModelRules::CardGamesIo100 | ModelRules::PlayOk75Wta => 100.0f32,
        ModelRules::PlayOk75Pairwise => 50.0f32,
    };
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = (u[i] / scale).clamp(0.0, 1.0);
    }
    out
}

/// End-of-hand utility on `[0,1]` (moon scoring / PlayOK -26 choice applied).
pub fn u01_hand_outcome(
    scores: [i16; 4],
    raw_pts: [u8; 4],
    target: u16,
    rules: impl Into<ModelRules>,
) -> [f32; 4] {
    let rules = rules.into();
    let u = hand_outcome_utility_with_rules(
        scores,
        raw_pts,
        target,
        rules.objective(),
        rules.allow_moon_minus_26(),
    );
    let scale = match rules {
        ModelRules::CardGamesIo100 | ModelRules::PlayOk75Wta => 100.0f32,
        ModelRules::PlayOk75Pairwise => 50.0f32,
    };
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = (u[i] / scale).clamp(0.0, 1.0);
    }
    out
}

#[inline(always)]
pub const fn rel_seat(my: usize, abs: usize) -> usize {
    abs.wrapping_sub(my) & 3
}
#[inline(always)]
pub const fn abs_seat(my: usize, rel: usize) -> usize {
    (my + rel) & 3
}

/// Canonical 418-field observation. See module docs / spec §1.1.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CanonicalObs {
    pub cards: [[u8; 7]; 52],
    pub globals: [u8; 54],
}

impl Default for CanonicalObs {
    fn default() -> Self {
        Self {
            cards: [[0u8; 7]; 52],
            globals: [0u8; 54],
        }
    }
}

impl CanonicalObs {
    /// Total logical fields.
    pub const FIELDS: usize = 418;

    fn empty() -> Self {
        Self::default()
    }

    /// Build from a play-phase `PlayerView`. `out_known`/`in_known` distinguish an
    /// observed (possibly empty, on hold) triple from an unknown/omitted triple;
    /// when false the corresponding card planes are zero and the availability
    /// globals are 0. Phase is 1. `initial_hand` is never read.
    pub fn from_player_view(
        view: &PlayerView,
        rules: impl Into<ModelRules>,
        out_known: bool,
        in_known: bool,
    ) -> Self {
        let rules = rules.into();
        let my = view.seat;
        let mut obs = Self::empty();
        // Ordered public plays: completed tricks then current partial trick.
        let mut ordinal_of = [0u8; 52];
        let mut actor_of = [0u8; 52]; // absolute actor
        let mut order_idx = usize::from(view.trick_idx.saturating_sub(view.history_len)) * 4;
        for t in 0..view.history_len as usize {
            let tr = &view.history[t];
            for pos in 0..4 {
                let c = tr.cards[pos];
                let actor = (tr.leader as usize + pos) & 3;
                ordinal_of[c.0 as usize] = (order_idx + 1) as u8;
                actor_of[c.0 as usize] = actor as u8;
                order_idx += 1;
            }
        }
        for pos in 0..view.trick_len as usize {
            let c = view.trick_cards[pos];
            let actor = (view.trick_leader + pos) & 3;
            ordinal_of[c.0 as usize] = (order_idx + 1) as u8;
            actor_of[c.0 as usize] = actor as u8;
            order_idx += 1;
        }
        let legal = legal_mask(
            view.hand,
            view.trick_idx,
            view.trick_len,
            view.trick_cards,
            view.hearts_broken,
            view.qs_breaks_hearts,
            true,
        );
        // Card fields.
        for card_idx in 0..52usize {
            let c = Card(card_idx as u8);
            let in_hand = view.hand.contains(c);
            let in_out = out_known && view.passed_out.contains(c);
            let in_in = in_known && view.received.contains(c);
            let ord = ordinal_of[card_idx];
            let played = ord != 0;
            let actor_rel = if played {
                (rel_seat(my, actor_of[card_idx] as usize) + 1) as u8
            } else {
                0
            };
            let legal_bit = if legal.contains(c) { 1 } else { 0 };
            obs.cards[card_idx][0] = in_hand as u8;
            obs.cards[card_idx][1] = in_out as u8;
            obs.cards[card_idx][2] = in_in as u8;
            obs.cards[card_idx][3] = ord;
            obs.cards[card_idx][4] = actor_rel;
            obs.cards[card_idx][5] = legal_bit;
            obs.cards[card_idx][6] = 0; // filled below (needs masks)
        }
        // Domain masks.
        let mut hand_sizes_rel = [0u8; 4];
        for r in 0..4 {
            hand_sizes_rel[r] = view.hand_sizes[abs_seat(my, r)];
        }
        let out_recip_rel: Option<usize> = if out_known && !view.passed_out.is_empty() {
            view.passed_to.map(|t| rel_seat(my, t))
        } else if out_known && view.passed_to.is_some() {
            // Known empty (hold): no outbound cards anyway.
            None
        } else {
            None
        };
        for card_idx in 0..52usize {
            if obs.cards[card_idx][0] != 0 || obs.cards[card_idx][3] != 0 {
                continue;
            }
            let c = Card(card_idx as u8);
            let mut mask = 0u8;
            if let Some(rr) = out_recip_rel {
                if out_known && view.passed_out.contains(c) {
                    mask = 1u8 << (rr - 1);
                    obs.cards[card_idx][6] = mask;
                    continue;
                }
            }
            for r in 1..=3usize {
                let abs = abs_seat(my, r);
                if hand_sizes_rel[r] == 0 {
                    continue;
                }
                if (view.void_mask[abs] & (1u8 << (c.suit_idx() as u8))) != 0 {
                    continue;
                }
                if view.only_penalty_trick0[abs] && !c.is_penalty() {
                    continue;
                }
                mask |= 1u8 << (r - 1);
            }
            obs.cards[card_idx][6] = mask;
        }
        // Globals.
        let mut g = [0u8; 54];
        for r in 0..4 {
            let s = view.match_scores[abs_seat(my, r)];
            let u = (s as i32 + 32768) as u16;
            g[r * 2] = (u & 0xFF) as u8;
            g[r * 2 + 1] = (u >> 8) as u8;
        }
        g[8] = (view.target_score & 0xFF) as u8;
        g[9] = (view.target_score >> 8) as u8;
        for r in 0..4 {
            let abs = abs_seat(my, r);
            for suit in 0..4usize {
                g[10 + r * 4 + suit] = ((view.void_mask[abs] >> suit) & 1) as u8;
            }
            g[26 + r] = view.only_penalty_trick0[abs] as u8;
            g[30 + r] = view.hand_sizes[abs];
            g[34 + r] = view.hand_points[abs];
        }
        for suit in 0..4usize {
            g[38 + suit] = view.hand.suit_len(Suit::from_u8(suit as u8)) as u8;
        }
        g[42] = 1; // phase = play
        g[43] = view.pass_dir as u8;
        g[44] = rel_seat(my, view.trick_leader) as u8;
        g[45] = view.trick_idx;
        g[46] = view.trick_len;
        g[47] = view.hearts_broken as u8;
        g[48] = out_known as u8;
        g[49] = in_known as u8;
        g[50] = rules.as_u32() as u8;
        let first_leader_abs = if view.history_len > 0 {
            view.history[0].leader as usize
        } else {
            view.trick_leader
        };
        g[51] = if view.history_len < view.trick_idx {
            4
        } else {
            rel_seat(my, first_leader_abs) as u8
        };
        if view.trick_len == 0 {
            g[52] = 4;
            g[53] = 0;
        } else if let Some((best_abs, _rank, pts)) = view.current_trick_status() {
            g[52] = rel_seat(my, best_abs) as u8;
            g[53] = pts;
        } else {
            g[52] = 4;
            g[53] = 0;
        }
        obs.globals = g;
        obs
    }

    /// Pre-pass observation for `seat` holding `hand` (13 cards). Phase 0:
    /// leader/winner unavailable (4), trick fields 0, hand sizes 13, both
    /// pass-availability flags 0, all card planes except column 0 zero.
    pub fn from_pass_hand(
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        rules: impl Into<ModelRules>,
    ) -> Self {
        let rules = rules.into();
        let my = seat & 3;
        let mut obs = Self::empty();
        for card_idx in 0..52usize {
            obs.cards[card_idx][0] = hand.contains(Card(card_idx as u8)) as u8;
        }
        let mut g = [0u8; 54];
        for r in 0..4 {
            let s = match_scores[abs_seat(my, r)];
            let u = (s as i32 + 32768) as u16;
            g[r * 2] = (u & 0xFF) as u8;
            g[r * 2 + 1] = (u >> 8) as u8;
        }
        g[8] = (target_score & 0xFF) as u8;
        g[9] = (target_score >> 8) as u8;
        // 10..29 voids/penalty: 0
        for r in 0..4 {
            g[30 + r] = 13;
            g[34 + r] = 0;
        }
        for suit in 0..4usize {
            g[38 + suit] = hand.suit_len(Suit::from_u8(suit as u8)) as u8;
        }
        g[42] = 0; // phase = pass
        g[43] = pass_dir as u8;
        g[44] = 4;
        g[45] = 0;
        g[46] = 0;
        g[47] = 0;
        g[48] = 0;
        g[49] = 0;
        g[50] = rules.as_u32() as u8;
        g[51] = 4;
        g[52] = 4;
        g[53] = 0;
        obs.globals = g;
        obs
    }

    /// Decode a §4.1 128-byte observation record. Validates hard flags against
    /// replayed public evidence (voids, penalty-only, hand points, hand sizes).
    pub fn from_record_128(rec: &[u8; 128], rules: impl Into<RecordRules>) -> Result<Self, String> {
        from_record_128_impl(rec, rules.into())
    }

    /// Method form of [`sparse_indices_play`].
    pub fn sparse_indices_play(&self, out: &mut Vec<usize>) {
        sparse_indices_play(self, out)
    }
    /// Method form of [`sparse_indices_pass`].
    pub fn sparse_indices_pass(&self, out: &mut Vec<usize>) {
        sparse_indices_pass(self, out)
    }
    /// Flattened 418 fields in order: cards row-major then globals.
    pub fn flat(&self) -> [u8; 418] {
        let mut out = [0u8; 418];
        for i in 0..52 {
            out[i * 7..i * 7 + 7].copy_from_slice(&self.cards[i]);
        }
        out[364..].copy_from_slice(&self.globals);
        out
    }
}

fn legal_mask(
    hand: CardSet,
    trick_idx: u8,
    trick_len: u8,
    trick_cards: [Card; 4],
    hearts_broken: bool,
    qs_breaks_hearts: bool,
    phase_play: bool,
) -> CardSet {
    if !phase_play || hand.is_empty() {
        return CardSet::EMPTY;
    }
    if trick_idx == 0 && trick_len == 0 {
        return hand.intersection(CardSet::from_card(Card::TWO_CLUBS));
    }
    let lead = if trick_len == 0 {
        None
    } else {
        Some(trick_cards[0].suit())
    };
    crate::core::rules::legal_moves_with_profile(hand, lead, trick_idx, hearts_broken, qs_breaks_hearts).intersection(hand)
}

fn read_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn read_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes(b[..2].try_into().unwrap())
}
fn read_i16(b: &[u8]) -> i16 {
    i16::from_le_bytes(b[..2].try_into().unwrap())
}

/// Free-function alias for [`CanonicalObs::from_record_128`].
pub fn from_record_128(
    rec: &[u8; 128],
    rules: impl Into<RecordRules>,
) -> Result<CanonicalObs, String> {
    CanonicalObs::from_record_128(rec, rules)
}

fn from_record_128_impl(
    rec: &[u8; 128],
    record_rules: RecordRules,
) -> Result<CanonicalObs, String> {
    let rules = record_rules.profile;
    // Zero padding blocks.
    if rec[33..39].iter().any(|&b| b != 0) {
        return Err("record reserved bytes 33..39 must be zero".into());
    }
    if rec[116..128].iter().any(|&b| b != 0) {
        return Err("record reserved bytes 116..128 must be zero".into());
    }
    let _family_id = read_u64(&rec[0..8]);
    let _hand_index = read_u32(&rec[8..12]);
    let phase = rec[12];
    let pov_abs = rec[13];
    let pass_dir_byte = rec[14];
    let flags = rec[15];
    if phase > 1 {
        return Err(format!("invalid phase {phase}"));
    }
    if pov_abs > 3 {
        return Err(format!("invalid POV seat {pov_abs}"));
    }
    if pass_dir_byte > 3 {
        return Err(format!("invalid pass_dir {pass_dir_byte}"));
    }
    let out_known = (flags & 1) != 0;
    let in_known = (flags & 2) != 0;
    let _rotation = (flags >> 2) & 3;
    let pass_dir = match pass_dir_byte {
        0 => PassDirection::Left,
        1 => PassDirection::Right,
        2 => PassDirection::Across,
        _ => PassDirection::Hold,
    };
    let mut scores_rel = [0i16; 4];
    for r in 0..4 {
        scores_rel[r] = read_i16(&rec[16 + r * 2..18 + r * 2]);
    }
    let target = read_u16(&rec[24..26]);
    let opening_rel = rec[26];
    let l_count = rec[27];
    if phase == 0 {
        if opening_rel != 255 {
            return Err("opening leader must be 255 (unavailable) before pass".into());
        }
        if l_count != 0 {
            return Err("pre-pass record must have L=0".into());
        }
        if out_known || in_known {
            return Err("pre-pass record must have both pass-known flags clear".into());
        }
    } else if opening_rel > 3 {
        return Err(format!("invalid opening leader {opening_rel}"));
    }
    if l_count >= 52 {
        return Err("play observation requires a remaining decision".into());
    }
    let mut voids_stored = [0u8; 4];
    for r in 0..4 {
        voids_stored[r] = rec[28 + r];
    }
    let penalty_packed = rec[32];
    let hand_bits = read_u64(&rec[40..48]);
    let out_bits = read_u64(&rec[48..56]);
    let in_bits = read_u64(&rec[56..64]);
    if (hand_bits | out_bits | in_bits) & !FULL_DECK_BITS != 0 {
        return Err("card bitboards have bits above 52".into());
    }
    let hand = CardSet(hand_bits);
    let out_set = CardSet(out_bits);
    let in_set = CardSet(in_bits);
    // Played cards.
    let l = l_count as usize;
    let mut played_cards = [0u8; 52];
    let mut seen = [false; 52];
    for i in 0..l {
        let c = rec[64 + i];
        if c >= 52 {
            return Err(format!("played card {c} out of range at position {i}"));
        }
        if seen[c as usize] {
            return Err(format!("duplicate played card {c}"));
        }
        seen[c as usize] = true;
        if i == 0 && c != Card::TWO_CLUBS.0 {
            return Err("opening play must be 2C".into());
        }
        played_cards[i] = c;
    }
    for i in l..52 {
        if rec[64 + i] != 255 {
            return Err("played-card padding must be 255".into());
        }
    }
    // Hand / played disjoint.
    let mut played_bits = 0u64;
    for i in 0..l {
        played_bits |= 1u64 << played_cards[i];
    }
    if hand_bits & played_bits != 0 {
        return Err("current hand overlaps played cards".into());
    }
    // Pass sets.
    if !out_known && out_bits != 0 {
        return Err("outgoing set present but out_known flag clear".into());
    }
    if !in_known && in_bits != 0 {
        return Err("incoming set present but in_known flag clear".into());
    }
    if out_known {
        let expect = if pass_dir == PassDirection::Hold {
            0
        } else {
            3
        };
        if out_set.len() != expect {
            return Err(format!("known outgoing set must have {expect} cards"));
        }
    }
    if in_known {
        let expect = if pass_dir == PassDirection::Hold {
            0
        } else {
            3
        };
        if in_set.len() != expect {
            return Err(format!("known incoming set must have {expect} cards"));
        }
    }
    // Replay public plays (relative seats).
    let mut voids_recon = [0u8; 4];
    let mut penalty_recon = [false; 4];
    let mut hand_points_rel = [0u8; 4];
    let mut hearts_broken = false;
    let mut actor_of_play = [0u8; 52]; // relative actor per played index
    let mut play_counts_rel = [0u8; 4];
    let mut current_leader_rel: usize = if phase == 0 { 0 } else { opening_rel as usize };
    let mut cur_trick: [u8; 4] = [0; 4];
    let mut prev_winner_rel: Option<usize> = None;
    for idx in 0..l {
        let c = played_cards[idx];
        let card = Card(c);
        let trick_idx = (idx / 4) as u8;
        let pos = idx % 4;
        let leader_rel = if pos == 0 {
            if trick_idx == 0 {
                opening_rel as usize
            } else {
                prev_winner_rel.ok_or("missing previous winner")?
            }
        } else {
            current_leader_rel
        };
        if pos == 0 {
            current_leader_rel = leader_rel;
        }
        let actor_rel = (leader_rel + pos) & 3;
        actor_of_play[idx] = actor_rel as u8;
        play_counts_rel[actor_rel] += 1;
        if pos > 0 {
            let lead_suit = Card(cur_trick[0]).suit_idx() as u8;
            if card.suit_idx() as u8 != lead_suit {
                voids_recon[actor_rel] |= 1u8 << lead_suit;
                if trick_idx == 0 && card.is_penalty() {
                    penalty_recon[actor_rel] = true;
                }
            }
        } else if trick_idx >= 1 && !hearts_broken && card.suit_idx() == Suit::Hearts as usize {
            crate::core::rules::record_unbroken_heart_lead(
                &mut voids_recon[actor_rel], &mut penalty_recon[actor_rel], record_rules.qs_breaks_hearts);
        }
        if crate::core::rules::breaks_hearts(card, record_rules.qs_breaks_hearts) {
            hearts_broken = true;
        }
        cur_trick[pos] = c;
        if pos == 3 {
            let cards4 = [
                Card(cur_trick[0]),
                Card(cur_trick[1]),
                Card(cur_trick[2]),
                Card(cur_trick[3]),
            ];
            let (winner_rel, pts) = resolve_trick(leader_rel, cards4);
            hand_points_rel[winner_rel] += pts;
            prev_winner_rel = Some(winner_rel);
            current_leader_rel = winner_rel;
        }
    }
    if voids_recon != voids_stored {
        return Err(format!(
            "void masks mismatch: stored {voids_stored:?} replayed {voids_recon:?}"
        ));
    }
    let mut penalty_stored = [false; 4];
    for r in 0..4 {
        penalty_stored[r] = ((penalty_packed >> r) & 1) != 0;
    }
    if penalty_stored != penalty_recon {
        return Err("penalty-only flags mismatch with replay".into());
    }
    let trick_idx = (l / 4) as u8;
    let trick_len = (l % 4) as u8;
    let mut hand_sizes_rel = [0u8; 4];
    for r in 0..4 {
        hand_sizes_rel[r] = 13u8.saturating_sub(play_counts_rel[r]);
    }
    if phase == 1 {
        // My hand size must match remaining plays.
        if hand.len() as u8 != hand_sizes_rel[0] {
            return Err(format!(
                "hand popcount {} != derived size {}",
                hand.len(),
                hand_sizes_rel[0]
            ));
        }
    } else if hand.len() != 13 {
        return Err("pre-pass hand must have 13 cards".into());
    }
    // Known pass cards played by their recipients.
    if phase == 1 && out_known && !out_set.is_empty() {
        let recip_rel = match pass_dir {
            PassDirection::Left => 1usize,
            PassDirection::Right => 3,
            PassDirection::Across => 2,
            PassDirection::Hold => return Err("hold with outgoing set".into()),
        };
        for idx in 0..l {
            if out_set.contains(Card(played_cards[idx])) && actor_of_play[idx] as usize != recip_rel
            {
                return Err("known outgoing card played by non-recipient".into());
            }
        }
        if out_bits & hand_bits != 0 {
            return Err("outgoing card still in my hand".into());
        }
    }
    if phase == 1 && in_known && !in_set.is_empty() {
        if in_bits & !(hand_bits | played_bits) != 0 {
            return Err("incoming card absent from own hand and plays".into());
        }
        for idx in 0..l {
            if in_set.contains(Card(played_cards[idx])) && actor_of_play[idx] != 0 {
                return Err("known incoming card played by non-me".into());
            }
        }
    }
    // Build canonical.
    let mut obs = CanonicalObs::empty();
    // Ordinal / actor maps.
    let mut ordinal_of = [0u8; 52];
    let mut actor_rel_of = [0u8; 52];
    for idx in 0..l {
        ordinal_of[played_cards[idx] as usize] = (idx + 1) as u8;
        actor_rel_of[played_cards[idx] as usize] = actor_of_play[idx];
    }
    // Current trick cards for legal mask.
    let mut trick_cards_arr = [Card::TWO_CLUBS; 4];
    let start = l - (l % 4);
    for i in 0..(l % 4) {
        trick_cards_arr[i] = Card(played_cards[start + i]);
    }
    if phase == 1
        && trick_idx == 0
        && trick_len == 0
        && ((opening_rel == 0) != hand.contains(Card::TWO_CLUBS))
    {
        return Err("opening hand and leader disagree about 2C".into());
    }
    let legal = legal_mask(
        hand,
        trick_idx,
        trick_len,
        trick_cards_arr,
        hearts_broken,
        record_rules.qs_breaks_hearts,
        phase == 1,
    );
    let out_recip_rel: Option<usize> = if phase == 1 && out_known && !out_set.is_empty() {
        Some(match pass_dir {
            PassDirection::Left => 1,
            PassDirection::Right => 3,
            PassDirection::Across => 2,
            PassDirection::Hold => 0,
        })
    } else {
        None
    };
    for card_idx in 0..52usize {
        let c = Card(card_idx as u8);
        obs.cards[card_idx][0] = hand.contains(c) as u8;
        obs.cards[card_idx][1] = (out_known && out_set.contains(c)) as u8;
        obs.cards[card_idx][2] = (in_known && in_set.contains(c)) as u8;
        let ord = ordinal_of[card_idx];
        obs.cards[card_idx][3] = ord;
        obs.cards[card_idx][4] = if ord != 0 {
            actor_rel_of[card_idx] + 1
        } else {
            0
        };
        obs.cards[card_idx][5] = if phase == 1 && legal.contains(c) {
            1
        } else {
            0
        };
    }
    for card_idx in 0..52usize {
        if phase == 0 || obs.cards[card_idx][0] != 0 || obs.cards[card_idx][3] != 0 {
            continue;
        }
        let c = Card(card_idx as u8);
        if let Some(rr) = out_recip_rel {
            if out_set.contains(c) {
                obs.cards[card_idx][6] = 1u8 << (rr - 1);
                continue;
            }
        }
        let mut mask = 0u8;
        for r in 1..=3usize {
            if hand_sizes_rel[r] == 0 {
                continue;
            }
            if (voids_recon[r] & (1u8 << (c.suit_idx() as u8))) != 0 {
                continue;
            }
            if penalty_recon[r] && !c.is_penalty() {
                continue;
            }
            mask |= 1u8 << (r - 1);
        }
        obs.cards[card_idx][6] = mask;
    }
    let mut g = [0u8; 54];
    for r in 0..4 {
        let u = (scores_rel[r] as i32 + 32768) as u16;
        g[r * 2] = (u & 0xFF) as u8;
        g[r * 2 + 1] = (u >> 8) as u8;
    }
    g[8] = (target & 0xFF) as u8;
    g[9] = (target >> 8) as u8;
    for r in 0..4 {
        for suit in 0..4usize {
            g[10 + r * 4 + suit] = ((voids_recon[r] >> suit) & 1) as u8;
        }
        g[26 + r] = penalty_recon[r] as u8;
        g[30 + r] = hand_sizes_rel[r];
        g[34 + r] = hand_points_rel[r];
    }
    for suit in 0..4usize {
        g[38 + suit] = hand.suit_len(Suit::from_u8(suit as u8)) as u8;
    }
    g[42] = phase;
    g[43] = pass_dir_byte;
    if phase == 0 {
        g[44] = 4;
        g[45] = 0;
        g[46] = 0;
        g[47] = 0;
        g[48] = 0;
        g[49] = 0;
        g[51] = 4;
        g[52] = 4;
        g[53] = 0;
    } else {
        g[44] = current_leader_rel as u8;
        g[45] = trick_idx;
        g[46] = trick_len;
        g[47] = hearts_broken as u8;
        g[48] = out_known as u8;
        g[49] = in_known as u8;
        g[51] = opening_rel;
        if trick_len == 0 {
            g[52] = 4;
            g[53] = 0;
        } else {
            // Current winner among partial trick.
            let mut best_pos = 0usize;
            let mut best_rank = trick_cards_arr[0].rank_u8();
            let mut pts = 0u8;
            for i in 0..trick_len as usize {
                pts += trick_cards_arr[i].points();
                if trick_cards_arr[i].suit() == trick_cards_arr[0].suit()
                    && trick_cards_arr[i].rank_u8() > best_rank
                {
                    best_rank = trick_cards_arr[i].rank_u8();
                    best_pos = i;
                }
            }
            let winner_rel = (current_leader_rel + best_pos) & 3;
            g[52] = winner_rel as u8;
            g[53] = pts;
        }
    }
    g[50] = rules.as_u32() as u8;
    obs.globals = g;
    let _ = pov_abs;
    Ok(obs)
}

/// Encode a `CanonicalObs` into a §4.1 128-byte record. Inverse of
/// [`CanonicalObs::from_record_128`] for observations produced by the
/// constructors in this module. `pov_seat_abs` is the absolute POV seat and
/// `rotation` is stored in flags bits 2..3.
pub fn encode_record_128(
    obs: &CanonicalObs,
    family_id: u64,
    hand_index: u32,
    pov_seat_abs: u8,
    rotation: u8,
) -> Result<[u8; 128], String> {
    if pov_seat_abs > 3 {
        return Err("POV seat > 3".into());
    }
    if rotation > 3 {
        return Err("rotation > 3".into());
    }
    let g = &obs.globals;
    let phase = g[42];
    let pass_dir_byte = g[43];
    let out_known = g[48] != 0;
    let in_known = g[49] != 0;
    if phase == 1 && (g[45] >= 13 || g[51] > 3) {
        return Err("record needs a live decision and a complete trick prefix".into());
    }
    // Played cards ordered by ordinal.
    let mut played = [(0u8, 0u8); 52]; // (ordinal, card)
    let mut l = 0usize;
    let mut hand_bits = 0u64;
    let mut out_bits = 0u64;
    let mut in_bits = 0u64;
    for card_idx in 0..52usize {
        if obs.cards[card_idx][0] != 0 {
            hand_bits |= 1u64 << card_idx;
        }
        if obs.cards[card_idx][1] != 0 {
            out_bits |= 1u64 << card_idx;
        }
        if obs.cards[card_idx][2] != 0 {
            in_bits |= 1u64 << card_idx;
        }
        let ord = obs.cards[card_idx][3];
        if ord != 0 {
            played[l] = (ord, card_idx as u8);
            l += 1;
        }
    }
    played[..l].sort_by_key(|&(o, _)| o);
    for i in 0..l {
        if played[i].0 as usize != i + 1 {
            return Err("play ordinals are not contiguous 1..L".into());
        }
    }
    let mut rec = [0u8; 128];
    rec[0..8].copy_from_slice(&family_id.to_le_bytes());
    rec[8..12].copy_from_slice(&hand_index.to_le_bytes());
    rec[12] = phase;
    rec[13] = pov_seat_abs;
    rec[14] = pass_dir_byte;
    rec[15] = (out_known as u8) | ((in_known as u8) << 1) | (rotation << 2);
    for r in 0..4 {
        let u = ((g[r * 2] as u16) | ((g[r * 2 + 1] as u16) << 8)) as i32 - 32768;
        let s = u as i16;
        rec[16 + r * 2..18 + r * 2].copy_from_slice(&s.to_le_bytes());
    }
    rec[24] = g[8];
    rec[25] = g[9];
    rec[26] = if phase == 0 || g[51] == 4 { 255 } else { g[51] };
    rec[27] = l as u8;
    for r in 0..4 {
        let mut mask = 0u8;
        for suit in 0..4usize {
            if g[10 + r * 4 + suit] != 0 {
                mask |= 1u8 << suit;
            }
        }
        rec[28 + r] = mask;
        if g[26 + r] != 0 {
            rec[32] |= 1u8 << r;
        }
    }
    rec[40..48].copy_from_slice(&hand_bits.to_le_bytes());
    rec[48..56].copy_from_slice(&out_bits.to_le_bytes());
    rec[56..64].copy_from_slice(&in_bits.to_le_bytes());
    for i in 0..52usize {
        rec[64 + i] = if i < l { played[i].1 } else { 255 };
    }
    Ok(rec)
}

// ---- Sparse bag layout ----
pub const BIN_PLANE_OFFSETS: [usize; 4] = [0, 52, 104, 156];
pub const DOMAIN_OFFSET: usize = 208;
pub const JOINT_OFFSET: usize = 572;
pub const GLOBAL_BASE: usize = 11388;
/// Per-global-field table sizes (`max_encoded_value + 1`), in global offset order.
pub const GLOBAL_TABLE_SIZES: [usize; 54] = [
    256, 256, 256, 256, 256, 256, 256, 256, // score bytes
    256, 256, // target bytes
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // voids
    2, 2, 2, 2, // penalty-only
    14, 14, 14, 14, // hand sizes
    27, 27, 27, 27, // hand points
    14, 14, 14, 14, // suit counts
    2,  // phase
    4,  // pass_dir
    5,  // current leader (4=unavailable)
    13, // trick_idx
    4,  // trick_len
    2,  // hearts_broken
    2,  // outbound_known
    2,  // inbound_known
    3,  // rules_id
    5,  // first leader
    5,  // winner
    17, // table points
];

const fn build_global_offsets() -> [usize; 54] {
    let mut offs = [0usize; 54];
    let mut acc = 0usize;
    let mut i = 0usize;
    while i < 54 {
        offs[i] = acc;
        acc += GLOBAL_TABLE_SIZES[i];
        i += 1;
    }
    offs
}
pub const GLOBAL_OFFSETS: [usize; 54] = build_global_offsets();
pub const GLOBAL_TABLE_ROWS: usize = 2884;
/// Total rows in the shared canonical (belief/play) embedding bag.
pub const PLAY_BAG_ROWS: usize = 14272;
pub const BELIEF_BAG_ROWS: usize = PLAY_BAG_ROWS;
pub const BAG_ROWS: usize = PLAY_BAG_ROWS;
/// Pass bag: 52 hand rows + 54 global tables.
pub const PASS_BAG_ROWS: usize = 2936;

fn push_globals(obs: &CanonicalObs, base: usize, out: &mut Vec<usize>) {
    for g in 0..54usize {
        // ID 3 uses the reserved row zero, preserving V5/V6 embedding offsets.
        let v = if g == 50 && obs.globals[g] == ModelRules::PlayOk75Wta as u8 {
            0
        } else {
            obs.globals[g] as usize
        };
        assert!(
            v < GLOBAL_TABLE_SIZES[g],
            "global {g} value {v} out of table range"
        );
        out.push(base + GLOBAL_OFFSETS[g] + v);
    }
}

/// Upper bound on indices emitted by [`sparse_indices_play_buf`] (4*52 + 52 + 52 + 54 = 366).
pub const MAX_PLAY_SPARSE_INDICES: usize = 384;

/// Zero-allocation stack-buffer version of [`sparse_indices_play`].
/// Writes indices into `out[..len]` in exact canonical order and returns `len`.
pub fn sparse_indices_play_buf(obs: &CanonicalObs, out: &mut [usize; MAX_PLAY_SPARSE_INDICES]) -> usize {
    let mut len = 0usize;
    let planes = [0usize, 1, 2, 5];
    for (pi, &plane) in planes.iter().enumerate() {
        let base = BIN_PLANE_OFFSETS[pi];
        for card in 0..52usize {
            if obs.cards[card][plane] != 0 {
                out[len] = base + card;
                len += 1;
            }
        }
    }
    for card in 0..52usize {
        let mask = obs.cards[card][6];
        if mask != 0 {
            out[len] = DOMAIN_OFFSET + card * 7 + (mask as usize - 1);
            len += 1;
        }
    }
    let joint_start = len;
    for card in 0..52usize {
        let ord = obs.cards[card][3];
        if ord != 0 {
            let actor_rel = obs.cards[card][4] as usize - 1;
            out[len] = JOINT_OFFSET + (card * 52 + (ord as usize - 1)) * 4 + actor_rel;
            len += 1;
        }
    }
    debug_assert!(out[joint_start..len].windows(2).all(|w| w[0] < w[1]));
    for g in 0..54usize {
        let v = if g == 50 && obs.globals[g] == ModelRules::PlayOk75Wta as u8 {
            0
        } else {
            obs.globals[g] as usize
        };
        assert!(
            v < GLOBAL_TABLE_SIZES[g],
            "global {g} value {v} out of table range"
        );
        out[len] = GLOBAL_BASE + GLOBAL_OFFSETS[g] + v;
        len += 1;
    }
    len
}

/// Sparse indices into the shared canonical bag ([`PLAY_BAG_ROWS`] rows),
/// in exact table order: binary planes 0,1,2,5; domain; joint history
/// (ascending joint index); globals in offset order. Replaces `out`.
pub fn sparse_indices_play(obs: &CanonicalObs, out: &mut Vec<usize>) {
    let mut buf = [0usize; MAX_PLAY_SPARSE_INDICES];
    let len = sparse_indices_play_buf(obs, &mut buf);
    out.clear();
    out.extend_from_slice(&buf[..len]);
}

/// Alias: belief uses the same canonical bag layout as play.
pub fn sparse_indices_belief(obs: &CanonicalObs, out: &mut Vec<usize>) {
    sparse_indices_play(obs, out)
}

/// Maximum sparse indices emitted for a pass observation (`52` cards + `54` globals = `106`).
pub const MAX_PASS_SPARSE_INDICES: usize = 52 + 54;

/// Sparse indices into the pass bag ([`PASS_BAG_ROWS`] rows): 52 hand rows
/// (card ascending, only cards in hand) then globals in offset order.
/// Replaces `out`.
pub fn sparse_indices_pass(obs: &CanonicalObs, out: &mut Vec<usize>) {
    out.clear();
    for card in 0..52usize {
        if obs.cards[card][0] != 0 {
            out.push(card);
        }
    }
    push_globals(obs, 52, out);
}

/// Zero-allocation stack-buffer version of [`sparse_indices_pass`].
/// Returns the exact number of indices written into `out[..n]`.
pub fn sparse_indices_pass_buf(
    obs: &CanonicalObs,
    out: &mut [usize; MAX_PASS_SPARSE_INDICES],
) -> usize {
    let mut n = 0usize;
    for card in 0..52usize {
        if obs.cards[card][0] != 0 {
            out[n] = card;
            n += 1;
        }
    }
    for g in 0..54usize {
        let v = if g == 50 && obs.globals[g] == ModelRules::PlayOk75Wta as u8 {
            0
        } else {
            obs.globals[g] as usize
        };
        assert!(
            v < GLOBAL_TABLE_SIZES[g],
            "global {g} value {v} out of table range"
        );
        out[n] = 52 + GLOBAL_OFFSETS[g] + v;
        n += 1;
    }
    n
}

// ---- V4 Student & V4 Transformer feature bridges (mirrors ml/arch_v4_transformer.py) ----

/// Compact trick-relation sparse bag rows for `PlayNetV4Student` (`ARCH_ID_PLAY_V4`).
pub const TRICK_REL_BAG_ROWS: usize = 2048;
/// Maximum trick-relation tokens emitted per state (up to 104 base + 13 completed tricks
/// + 52 off-suit sloughs + 3 current-trick plays + 6 passed-out/in plays = 178; 256 for headroom).
pub const MAX_TRICK_REL_SPARSE_INDICES: usize = 256;
/// Quantization-friendly `[0, 1]` score/tempo context width for V4 utility residual head.
pub const NUM_STUDENT_SCORE_CTX: usize = 16;
/// Continuous + one-hot global feature width for `PlayBeliefTransformerV4`.
pub const NUM_TEACHER_GLOBAL_FEATURES: usize = 66;

/// Zero-allocation stack-buffer extraction of V4 Student trick-relation bag indices (`[0, 2048)`).
/// Bit-exact mirror of `extract_trick_rel_sparse_from_history` in `ml/arch_v4_transformer.py`:
/// - `[0..512)`:     per-play `(actor, lead_suit, play_suit, pos, followed)`
/// - `[512..1024)`:  per-play `(actor, trick_bucket, play_suit, rank_bucket, is_slough)`
/// - `[1024..1280)`: completed trick `(trick_bucket, winner_rel, pts_bucket, lead_suit)`
/// - `[1280..1408)`: off-suit sloughs `(actor_rel, sloughed_suit, sloughed_tier, is_qs_slough)`
/// - `[1408..1536)`: current in-progress trick `(actor_rel, cur_trick_pos, cur_trick_role[0..6])`
/// - `[1536..1600)`: passed-out / received card played `(dir_bit, actor_rel, suit, is_high)`
pub fn trick_rel_sparse_indices_buf(
    obs: &CanonicalObs,
    out: &mut [usize; MAX_TRICK_REL_SPARSE_INDICES],
) -> usize {
    let mut slot_card = [52u8; 52];
    let mut slot_actor = [4u8; 52];
    for card in 0..52usize {
        let ord = obs.cards[card][3];
        if ord > 0 && ord <= 52 {
            let slot = (ord as usize) - 1;
            slot_card[slot] = card as u8;
            slot_actor[slot] = obs.cards[card][4].saturating_sub(1) & 3;
        }
    }
    let mut len = 0usize;
    for slot in 0..52usize {
        let play_card = slot_card[slot] as usize;
        if play_card >= 52 {
            continue;
        }
        let lead_slot = (slot / 4) * 4;
        let lead_card = slot_card[lead_slot] as usize;
        if lead_card >= 52 {
            continue;
        }
        let actor = slot_actor[slot] as usize;
        let trick = slot / 4;
        let pos = slot % 4;
        let lead_suit = lead_card / 13;
        let play_suit = play_card / 13;
        let play_rank = play_card % 13;
        let followed = usize::from(play_suit == lead_suit);
        let is_slough = 1 - followed;
        let trick_bucket = (trick * 4) / 13;
        let rank_bucket = (play_rank * 4) / 13;

        let tok_a = (((actor * 4 + lead_suit) * 4 + play_suit) * 4 + pos) * 2 + followed;
        let tok_b =
            512 + (((actor * 4 + trick_bucket) * 4 + play_suit) * 4 + rank_bucket) * 2 + is_slough;
        out[len] = tok_a;
        len += 1;
        out[len] = tok_b;
        len += 1;

        // [1280..1408): off-suit sloughs (actor_rel[4], sloughed_suit[4], sloughed_tier[4], is_qs[2])
        if is_slough == 1 {
            let sloughed_tier = if play_rank <= 3 {
                0
            } else if play_rank <= 7 {
                1
            } else if play_rank <= 10 {
                2
            } else {
                3
            };
            let is_qs_slough = usize::from(play_card == 36);
            out[len] =
                1280 + (((actor * 4 + play_suit) * 4 + sloughed_tier) * 2 + is_qs_slough);
            len += 1;
        }
    }

    // [1024..1280): completed tricks & [1408..1536): current in-progress trick order
    for trick in 0..13usize {
        let base = trick * 4;
        let c0 = slot_card[base] as usize;
        if c0 >= 52 {
            continue;
        }
        let lead_suit = c0 / 13;
        let mut win_pos = 0usize;
        let mut win_rank = c0 % 13;
        let mut pts = usize::from(lead_suit == 3) + if c0 == 36 { 13 } else { 0 };
        let mut count = 1usize;
        for pos in 1..4usize {
            let c = slot_card[base + pos] as usize;
            if c >= 52 {
                break;
            }
            count += 1;
            let s = c / 13;
            let r = c % 13;
            if s == lead_suit && r > win_rank {
                win_rank = r;
                win_pos = pos;
            }
            if s == 3 {
                pts += 1;
            }
            if c == 36 {
                pts += 13;
            }
        }
        if count == 4 {
            let trick_bucket = (trick * 4) / 13;
            let winner_rel = slot_actor[base + win_pos] as usize;
            let pts_bucket = if pts == 0 {
                0
            } else if pts <= 2 {
                1
            } else if pts <= 4 {
                2
            } else {
                3
            };
            out[len] = 1024 + (((trick_bucket * 4 + winner_rel) * 4 + pts_bucket) * 4 + lead_suit);
            len += 1;
        } else {
            // In-progress current trick (1..=3 cards played)
            for pos in 0..count {
                let c = slot_card[base + pos] as usize;
                let actor = slot_actor[base + pos] as usize;
                let s = c / 13;
                let role = if pos == 0 {
                    0
                } else if s == lead_suit {
                    if pos == win_pos { 1 } else { 2 }
                } else if c == 36 {
                    3
                } else if s == 3 {
                    4
                } else {
                    5
                };
                out[len] = 1408 + ((actor * 4 + pos) * 6 + role);
                len += 1;
            }
        }
    }

    // [1536..1600): passed-out (dir=0) / passed-in (dir=1) cards that have been played
    for card in 0..52usize {
        let ord = obs.cards[card][3];
        if ord == 0 || ord > 52 {
            continue;
        }
        let passed_out = obs.cards[card][1] != 0;
        let passed_in = obs.cards[card][2] != 0;
        if !passed_out && !passed_in {
            continue;
        }
        let actor = obs.cards[card][4].saturating_sub(1) as usize & 3;
        let suit = card / 13;
        let is_high = usize::from((card % 13) >= 9 || card == 36);
        if passed_out {
            out[len] = 1536 + (((0 * 4 + actor) * 4 + suit) * 2 + is_high);
            len += 1;
        }
        if passed_in {
            out[len] = 1536 + (((1 * 4 + actor) * 4 + suit) * 2 + is_high);
            len += 1;
        }
    }

    len
}

/// Decode the 4 relative match scores and target score from `CanonicalObs::globals`.
#[inline]
pub fn decode_scores_rel_and_target(obs: &CanonicalObs) -> ([f32; 4], f32) {
    let mut scores = [0.0f32; 4];
    for r in 0..4 {
        let u = (obs.globals[r * 2] as u16) | ((obs.globals[r * 2 + 1] as u16) << 8);
        scores[r] = (u as i32 - 32768) as f32;
    }
    let target = ((obs.globals[8] as u16) | ((obs.globals[9] as u16) << 8)) as f32;
    (scores, target)
}

/// Construct legacy quantization-friendly 16-dim score/tempo context strictly in `[0, 1]`
/// (`util_res_flags == 0`, preserving v12 `.ihbn` bit-for-bit compatibility):
/// `[base_u(4), rel_gap_01(4), rel_s_01(4), trick_idx/12, trick_len/3, hearts_broken, qs_live]`.
pub fn build_student_score_ctx(
    obs: &CanonicalObs,
    base_u: Option<[f32; 4]>,
) -> [f32; NUM_STUDENT_SCORE_CTX] {
    let (s, tgt) = decode_scores_rel_and_target(obs);
    let mut gap = [0.0f32; 4];
    let mut mean_gap = 0.0f32;
    let mut mean_s = 0.0f32;
    for r in 0..4 {
        gap[r] = (tgt - s[r]) / 25.0;
        mean_gap += gap[r];
        mean_s += s[r];
    }
    mean_gap *= 0.25;
    mean_s *= 0.25;

    let bu = match base_u {
        Some(u) => [
            u[0].clamp(0.0, 1.0),
            u[1].clamp(0.0, 1.0),
            u[2].clamp(0.0, 1.0),
            u[3].clamp(0.0, 1.0),
        ],
        None => [0.25; 4],
    };
    let mut out = [0.0f32; NUM_STUDENT_SCORE_CTX];
    for r in 0..4 {
        out[r] = bu[r];
        out[4 + r] = 0.5 + 0.5 * (gap[r] - mean_gap).tanh();
        out[8 + r] = 0.5 + 0.5 * ((s[r] - mean_s) / 25.0).tanh();
    }
    out[12] = (obs.globals[45] as f32 / 12.0).clamp(0.0, 1.0);
    out[13] = (obs.globals[46] as f32 / 3.0).clamp(0.0, 1.0);
    out[14] = (obs.globals[47] as f32).clamp(0.0, 1.0);
    out[15] = if obs.cards[36][3] == 0 { 1.0 } else { 0.0 }; // QS_INDEX = 36
    out
}

/// Construct v13 quantization-friendly 16-dim score/tempo context strictly in `[0, 1]`
/// (`util_res_flags == 1`), replacing redundant `rel_gap == -rel_s` with `bust_danger`:
/// `[base_u(4), rel_s_01(4), bust_danger(4), trick_idx/12, trick_len/3, hearts_broken, qs_live]`,
/// where `bust_danger[r] = 0.5 + 0.5 * tanh((target_score - s[r] - 26.0) / 20.0)`.
/// Exact mirror of `build_student_score_ctx(..., v13_mode=True)` in `ml/arch_v4_transformer.py`.
pub fn build_student_score_ctx_v13(
    obs: &CanonicalObs,
    base_u: Option<[f32; 4]>,
) -> [f32; NUM_STUDENT_SCORE_CTX] {
    let (s, tgt) = decode_scores_rel_and_target(obs);
    let mut mean_s = 0.0f32;
    for r in 0..4 {
        mean_s += s[r];
    }
    mean_s *= 0.25;

    let bu = match base_u {
        Some(u) => [
            u[0].clamp(0.0, 1.0),
            u[1].clamp(0.0, 1.0),
            u[2].clamp(0.0, 1.0),
            u[3].clamp(0.0, 1.0),
        ],
        None => [0.25; 4],
    };
    let mut out = [0.0f32; NUM_STUDENT_SCORE_CTX];
    for r in 0..4 {
        out[r] = bu[r];
        out[4 + r] = 0.5 + 0.5 * ((s[r] - mean_s) / 25.0).tanh();
        out[8 + r] = 0.5 + 0.5 * ((tgt - s[r] - 26.0) / 20.0).tanh();
    }
    out[12] = (obs.globals[45] as f32 / 12.0).clamp(0.0, 1.0);
    out[13] = (obs.globals[46] as f32 / 3.0).clamp(0.0, 1.0);
    out[14] = (obs.globals[47] as f32).clamp(0.0, 1.0);
    out[15] = if obs.cards[36][3] == 0 { 1.0 } else { 0.0 }; // QS_INDEX = 36
    out
}

/// Build the legacy 66-dim continuous + one-hot global feature vector (`util_res_flags == 0`).
/// Exact mirror of `global_feats` in `extract_v4_teacher_inputs_from_state(..., v13_mode=False)`.
pub fn build_v4_teacher_global_feats(obs: &CanonicalObs) -> [f32; NUM_TEACHER_GLOBAL_FEATURES] {
    let (s, tgt) = decode_scores_rel_and_target(obs);
    let tgt_safe = tgt.max(1.0);
    let mut gap = [0.0f32; 4];
    let mut mean_gap = 0.0f32;
    let mut mean_s = 0.0f32;
    for r in 0..4 {
        gap[r] = (tgt - s[r]) / 25.0;
        mean_gap += gap[r];
        mean_s += s[r];
    }
    mean_gap *= 0.25;
    mean_s *= 0.25;

    let mut out = [0.0f32; NUM_TEACHER_GLOBAL_FEATURES];
    let mut idx = 0usize;
    for r in 0..4 {
        out[idx] = s[r] / tgt_safe;
        idx += 1;
    }
    for r in 0..4 {
        out[idx] = (s[r] - mean_s) / 25.0;
        idx += 1;
    }
    for r in 0..4 {
        out[idx] = gap[r] - mean_gap;
        idx += 1;
    }
    out[idx] = tgt / 100.0;
    idx += 1;
    // voids_rel (16)
    for k in 0..16 {
        out[idx] = obs.globals[10 + k] as f32;
        idx += 1;
    }
    // pen_rel (4)
    for r in 0..4 {
        out[idx] = obs.globals[26 + r] as f32;
        idx += 1;
    }
    // hsizes_rel / 13.0 (4)
    for r in 0..4 {
        out[idx] = obs.globals[30 + r] as f32 / 13.0;
        idx += 1;
    }
    // hpts_rel / 26.0 (4)
    for r in 0..4 {
        out[idx] = obs.globals[34 + r] as f32 / 26.0;
        idx += 1;
    }
    // my_suit_cnt / 13.0 (4)
    for suit in 0..4 {
        out[idx] = obs.globals[38 + suit] as f32 / 13.0;
        idx += 1;
    }
    // pass_dir one-hot (4)
    let pass_dir = (obs.globals[43] as usize).min(3);
    out[idx + pass_dir] = 1.0;
    idx += 4;
    // rules_id one-hot (4)
    let rules_id = (obs.globals[50] as usize).min(3);
    out[idx + rules_id] = 1.0;
    idx += 4;
    // trick_idx/12, trick_len/3, hearts_broken, out_known, in_known (5)
    out[idx] = obs.globals[45] as f32 / 12.0;
    idx += 1;
    out[idx] = obs.globals[46] as f32 / 3.0;
    idx += 1;
    out[idx] = obs.globals[47] as f32;
    idx += 1;
    out[idx] = obs.globals[48] as f32;
    idx += 1;
    out[idx] = obs.globals[49] as f32;
    idx += 1;
    // cur_leader_rel one-hot (4)
    let cur_leader = obs.globals[44] as usize;
    if cur_leader < 4 {
        out[idx + cur_leader] = 1.0;
    }
    idx += 4;
    // open_leader_rel one-hot (4)
    let open_leader = obs.globals[51] as usize;
    if open_leader < 4 {
        out[idx + open_leader] = 1.0;
    }
    idx += 4;
    debug_assert_eq!(idx, NUM_TEACHER_GLOBAL_FEATURES);
    out
}

/// Build the v13 66-dim global feature vector (`util_res_flags == 1`), replacing redundant
/// `rel_gap == -rel_s` at `[8..12]` with `abs_gap[r] = clamp((target_score - s[r]) / 25.0, -1.0, 4.0)`.
/// Exact mirror of `global_feats` in `extract_v4_teacher_inputs_from_state(..., v13_mode=True)`.
pub fn build_v4_teacher_global_feats_v13(obs: &CanonicalObs) -> [f32; NUM_TEACHER_GLOBAL_FEATURES] {
    let mut out = build_v4_teacher_global_feats(obs);
    let (s, tgt) = decode_scores_rel_and_target(obs);
    for r in 0..4 {
        out[8 + r] = ((tgt - s[r]) / 25.0).clamp(-1.0, 4.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::card::CardSet;
    use crate::core::game::{Deal, HandState};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn rules_and_u01_ranges() {
        assert_eq!(OBS_SCHEMA, 0x0005_0001);
        assert_eq!(ModelRules::CardGamesIo100.as_u32(), 1);
        assert_eq!(ModelRules::PlayOk75Pairwise.as_u32(), 2);
        assert_eq!(ModelRules::from_u32(1), Some(ModelRules::CardGamesIo100));
        assert_eq!(ModelRules::from_u32(2), Some(ModelRules::PlayOk75Pairwise));
        assert_eq!(ModelRules::from_u32(0), None);
        assert_eq!(ModelRules::CardGamesIo100.target_score(), 100);
        assert_eq!(ModelRules::PlayOk75Pairwise.target_score(), 75);
        assert_eq!(
            ModelRules::CardGamesIo100.objective(),
            MatchObjective::WinnerTakeAll
        );
        assert_eq!(
            ModelRules::PlayOk75Pairwise.objective(),
            MatchObjective::PlayOkPairwise
        );
        assert!(!ModelRules::CardGamesIo100.allow_moon_minus_26());
        assert!(ModelRules::PlayOk75Pairwise.allow_moon_minus_26());
        // Terminal WTA: unique lowest score wins outright.
        let u = u01_from_scores([0, 10, 20, 100], 100, ModelRules::CardGamesIo100);
        assert!(approx(u[0], 1.0) && approx(u[3], 0.0), "{u:?}");
        // Terminal pairwise: [50,33.3,16.7,0]/50 = [1, 2/3, 1/3, 0]
        let p = u01_from_scores([0, 10, 20, 100], 100, ModelRules::PlayOk75Pairwise);
        assert!(
            approx(p[0], 1.0) && approx(p[1], 2.0 / 3.0) && approx(p[3], 0.0),
            "{p:?}"
        );
        for rules in [ModelRules::CardGamesIo100, ModelRules::PlayOk75Pairwise] {
            for scores in [[-26i16, 40, 52, 60], [0, 0, 0, 0], [90, 80, 85, 88]] {
                let v = u01_from_scores(scores, rules.target_score(), rules);
                assert!(
                    v.iter().all(|&x| (0.0..=1.0).contains(&x)),
                    "{rules:?} {scores:?} {v:?}"
                );
                let h = u01_hand_outcome(scores, [3, 7, 6, 10], rules.target_score(), rules);
                assert!(
                    h.iter().all(|&x| (0.0..=1.0).contains(&x)),
                    "{rules:?} {h:?}"
                );
                let m = u01_hand_outcome(scores, [26, 0, 0, 0], rules.target_score(), rules);
                assert!(
                    m.iter().all(|&x| (0.0..=1.0).contains(&x)),
                    "{rules:?} {m:?}"
                );
            }
        }
        assert_eq!(GLOBAL_TABLE_ROWS, 2884);
        assert_eq!(PLAY_BAG_ROWS, 14272);
        assert_eq!(PASS_BAG_ROWS, 2936);
        assert_eq!(
            GLOBAL_OFFSETS[53] + GLOBAL_TABLE_SIZES[53],
            GLOBAL_TABLE_ROWS
        );
    }

    #[test]
    fn pass_obs_and_sparse_counts() {
        let mut hand = CardSet::EMPTY;
        for c in [0u8, 13, 26, 39, 1, 14, 27, 40, 2, 15, 28, 41, 3] {
            hand.insert(Card(c));
        }
        let obs = CanonicalObs::from_pass_hand(
            2,
            hand,
            PassDirection::Right,
            [-5, 10, 20, 30],
            75,
            ModelRules::PlayOk75Pairwise,
        );
        assert_eq!(obs.globals[42], 0);
        assert_eq!(obs.globals[44], 4);
        assert_eq!(obs.globals[51], 4);
        assert_eq!(obs.globals[52], 4);
        assert_eq!(obs.globals[30..34], [13, 13, 13, 13]);
        assert_eq!(obs.globals[48], 0);
        // Scores in relative order starting at seat 2: [20,30,-5,10] -> u+32768
        let decode = |r: usize| -> i32 {
            (obs.globals[r * 2] as i32) | ((obs.globals[r * 2 + 1] as i32) << 8) - 32768
        };
        assert_eq!(
            [decode(0), decode(1), decode(2), decode(3)],
            [20, 30, -5, 10]
        );
        // Only column 0 is set, 13 cards.
        let n: u32 = obs.cards.iter().flat_map(|r| r.iter()).sum::<u8>() as u32;
        assert_eq!(n, 13);
        let mut idx = Vec::new();
        sparse_indices_play(&obs, &mut idx);
        // 13 hand bits (plane0) + 54 globals, no domain (pre-pass), no joint.
        assert_eq!(idx.len(), 13 + 54);
        assert!(idx.iter().all(|&i| i < PLAY_BAG_ROWS));
        let mut pidx = Vec::new();
        sparse_indices_pass(&obs, &mut pidx);
        assert_eq!(pidx.len(), 13 + 54);
        assert!(pidx.iter().all(|&i| i < PASS_BAG_ROWS));
    }

    #[test]
    fn queen_first_then_heart_lead_agrees_across_replays() {
        use crate::search::{GrandmasterBot, PreparedBelief};
        let mut hands = [CardSet::EMPTY; 4];
        let mut assigned = CardSet::EMPTY;
        for (seat, names) in [
            (0, vec!["2C", "2S"]),
            (1, vec!["3C", "QS"]),
            (2, vec!["4C", "KS"]),
            (3, vec!["AC", "AS", "AH", "AD"]),
        ] {
            for name in names {
                let c = Card::parse(name).unwrap();
                assigned.insert(c);
                hands[seat].insert(c);
            }
        }
        let mut rest = CardSet::FULL.difference(assigned).iter();
        for h in &mut hands {
            while h.len() < 13 {
                h.insert(rest.next().unwrap());
            }
        }
        for queen_break in [false, true] {
            let mut state = HandState::new_with_objective(
                Deal { hands },
                PassDirection::Hold,
                [40, 0, 55, 60],
                75,
                MatchObjective::WinnerTakeAll,
                !queen_break,
            );
            state.qs_breaks_hearts = queen_break;
            for name in ["2C", "3C", "4C", "AC", "AS", "2S", "QS", "KS"] {
                state.play_card(Card::parse(name).unwrap());
            }
            let view = state.view_for(3);
            assert_eq!(
                view.legal_moves().contains(Card::parse("AH").unwrap()),
                queen_break
            );
            assert_eq!(
                GrandmasterBot::build_determinized_state(&view, state.hands).qs_breaks_hearts,
                queen_break
            );
            if queen_break {
                state.play_card(Card::parse("AH").unwrap());
                assert_eq!(state.void_mask[3], 0);
            }
            let view = state.view_for(state.current_player());
            PreparedBelief::prepare(&view, &[[0.; 3]; 52]).unwrap();
            let rules = if queen_break {
                ModelRules::PlayOk75Wta
            } else {
                ModelRules::CardGamesIo100
            };
            let obs = CanonicalObs::from_player_view(&view, rules, true, true);
            let rec = encode_record_128(&obs, 0, 0, view.seat as u8, 0).unwrap();
            assert_eq!(CanonicalObs::from_record_128(&rec, rules).unwrap(), obs);
            if queen_break {
                assert_eq!(obs.globals[50], 3);
                let mut indices = Vec::new();
                sparse_indices_play(&obs, &mut indices);
                assert_eq!(indices[indices.len() - 4], GLOBAL_BASE + GLOBAL_OFFSETS[50]);
                sparse_indices_pass(&obs, &mut indices);
                assert_eq!(indices[indices.len() - 4], 52 + GLOBAL_OFFSETS[50]);
            }
        }
    }

    #[test]
    fn heart_queen_exception_agrees_across_api_observation_and_belief() {
        use crate::core::{Deal, HandState};
        use crate::search::PreparedBelief;
        let mut hands = [CardSet::EMPTY; 4];
        for (seat, idx) in [(0, 0), (1, 12), (2, 1), (3, 2), (1, 36)] {
            hands[seat].insert(Card(idx));
        }
        for idx in 39..50 { hands[1].insert(Card(idx)); }
        for c in CardSet::FULL.iter() {
            if hands.iter().all(|h| !h.contains(c)) {
                hands.iter_mut().find(|h| h.len() < 13).unwrap().insert(c);
            }
        }
        let mut st = HandState::new_with_objective(Deal { hands }, PassDirection::Hold,
            [0; 4], 75, MatchObjective::PlayOkSharedFirst, true);
        for idx in [0, 12, 1, 2] { st.play_card(Card(idx)); }
        let lead_view = st.view_for(1);
        let lead_obs = CanonicalObs::from_player_view(&lead_view, ModelRules::PlayOk75Wta, true, true);
        assert_eq!(lead_obs.cards.iter().filter(|c| c[5] != 0).count(), 12);
        assert_eq!(crate::dataset::legal_mask_for(&st), lead_view.legal_moves().0);
        let heuristic = crate::bots::HeuristicBot::new("test", crate::bots::HeuristicWeights::gen8_champion());
        assert!(lead_view.legal_moves().contains(heuristic.choose_play_from_state(&st, 1)));
        st.play_card(Card(39));
        for complete in [false, true] {
            if complete {
                while st.trick_len != 0 { st.play_card(st.legal_moves_for_current().first().unwrap()); }
            }
            assert_eq!(st.void_mask[1] & (1 << Suit::Spades as u8), 0);
            assert!(st.only_penalty_trick0[1]);
            let pov = st.current_player();
            let view = st.view_for(pov);
            PreparedBelief::prepare(&view, &[[0.; 3]; 52]).unwrap();
            let obs = CanonicalObs::from_player_view(&view, ModelRules::PlayOk75Wta, true, true);
            let rec = encode_record_128(&obs, 0, 0, pov as u8, 0).unwrap();
            assert_eq!(CanonicalObs::from_record_128(&rec, ModelRules::PlayOk75Wta).unwrap(), obs);
            let history: Vec<_> = st.history[..st.history_len as usize].iter().map(|t|
                serde_json::json!({"leader": (usize::from(t.leader) + 4 - pov) % 4,
                    "cards": t.cards.map(|c| c.to_string())})).collect();
            let request = serde_json::json!({"bot":"gen7", "mode":"play", "target_score":75,
                "match_scores":[0,0,0,0], "objective":"winner_take_all", "allow_moon_minus_26":true,
                "pass_dir":"hold", "hand":view.hand.iter().map(|c|c.to_string()).collect::<Vec<_>>(),
                "completed_tricks":history,
                "current_trick":{"leader":(st.trick_leader+4-pov)%4,
                    "cards":st.trick_cards[..st.trick_len as usize].iter().map(|c|c.to_string()).collect::<Vec<_>>()}});
            let response: serde_json::Value = serde_json::from_str(&crate::api::evaluate_json(&request.to_string())).unwrap();
            assert_eq!(response["ok"], true, "{response}");
        }
    }

    #[test]
    fn from_player_view_and_record_roundtrip() {
        // Deterministic deal: card i to seat i%4.
        let mut hands = [CardSet::EMPTY; 4];
        for i in 0..52u8 {
            hands[(i % 4) as usize].insert(Card(i));
        }
        let deal = Deal { hands };
        let mut st = HandState::new_with_objective(
            deal,
            PassDirection::Left,
            [-26, 40, 52, 60],
            75,
            MatchObjective::PlayOkPairwise,
            true,
        );
        let passes: [[Card; 3]; 4] = [
            [Card(4), Card(8), Card(12)],
            [Card(1), Card(5), Card(9)],
            [Card(2), Card(6), Card(10)],
            [Card(3), Card(7), Card(11)],
        ];
        st.apply_passes(passes);
        // Play 6 cards (trick0 + 2 of trick1) with first legal move.
        for _ in 0..6 {
            let legal = st.legal_moves_for_current();
            let c = legal.first().unwrap();
            st.play_card(c);
        }
        let view = st.view_for(1);
        let obs = CanonicalObs::from_player_view(&view, ModelRules::PlayOk75Pairwise, true, true);
        assert_eq!(obs.globals[42], 1);
        assert_eq!(obs.globals[45], 1); // trick_idx 1
        assert_eq!(obs.globals[46], 2); // trick_len 2
        assert_eq!(obs.globals[50], 2);
        // 418 fields: flat length is fixed; cards+globals counts.
        assert_eq!(obs.flat().len(), 418);
        // Known outbound card (passed by seat1) still unplayed gets singleton mask.
        // Seat1 passed [1,5,9] left to seat2; none played yet in first 6 plays? Check generically:
        for c in view.passed_out.iter() {
            if !view.played.contains(c) {
                let mask = obs.cards[c.0 as usize][6];
                assert!(
                    mask != 0 && mask.count_ones() == 1,
                    "card {c:?} mask {mask}"
                );
            }
        }
        // Record roundtrip.
        let rec = encode_record_128(&obs, 42, 3, 1, 2).unwrap();
        let obs2 = CanonicalObs::from_record_128(&rec, ModelRules::PlayOk75Pairwise).unwrap();
        assert_eq!(obs, obs2);
        let mut invalid_in = rec;
        let missing = CardSet::FULL
            .difference(view.hand.union(view.played))
            .first()
            .unwrap();
        invalid_in[56..64].copy_from_slice(
            &((view.received.without(view.received.first().unwrap())).bits() | (1u64 << missing.0))
                .to_le_bytes(),
        );
        assert!(CanonicalObs::from_record_128(&invalid_in, ModelRules::PlayOk75Pairwise).is_err());
        let mut finished = rec;
        finished[27] = 52;
        assert!(CanonicalObs::from_record_128(&finished, ModelRules::PlayOk75Pairwise).is_err());
        // Flipping a played card corrupts replay validation.
        let mut bad = rec;
        bad[64] = bad[64].wrapping_add(1) % 52;
        assert!(CanonicalObs::from_record_128(&bad, ModelRules::PlayOk75Pairwise).is_err());
    }
}
