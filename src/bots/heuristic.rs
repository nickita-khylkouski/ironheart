use crate::core::{
    marginal_point_value, Bot, Card, CardSet, MoveEval, PassDirection, PassEval, PlayerView, Suit,
};
use serde::{Deserialize, Serialize};

/// Interpretable, fully tunable parameter vector for the IronHeart Heuristic Engine.
/// Every parameter has a clear Hearts strategic meaning and is directly optimizable
/// via SPSA / CMA-ES / Evolutionary self-play.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeuristicWeights {
    // --- Passing weights ---
    pub pass_keep_qs_base: f64,            // Penalty for keeping Q♠ without enough guards
    pub pass_qs_guard_bonus: f64,          // Value per low spade guard when holding Q♠
    pub pass_qs_safe_threshold: f64,       // Low spade guards where holding Q♠ turns positive (~3.5-4.5)
    pub pass_qs_left_penalty: f64,         // Extra caution passing Q♠ to Left (acts after you)
    pub pass_qs_right_bonus: f64,          // Extra comfort passing Q♠ to Right (acts before you)
    pub pass_keep_as_no_qs: f64,           // Penalty keeping A♠ without Q♠ when guards scarce
    pub pass_keep_ks_no_qs: f64,           // Penalty keeping K♠ without Q♠ when guards scarce
    pub pass_spade_guard_for_ak: f64,      // Relief per low spade when holding A♠/K♠
    pub pass_void_diamond: f64,            // Bonus for voiding Diamonds
    pub pass_void_spade: f64,              // Bonus for voiding Spades (safe from Q♠!)
    pub pass_void_club: f64,               // Bonus/penalty for voiding Clubs (Trick 1 tell)
    pub pass_singleton_side: f64,          // Bonus for singleton in Diamonds/Clubs
    pub pass_doubleton_side: f64,          // Small bonus for doubleton in Diamonds/Clubs
    pub pass_pass_2c_bonus: f64,           // Bonus for passing 2♣ away
    pub pass_keep_ac_trick1_bonus: f64,    // Bonus for keeping A♣ (wins clean Trick 1 -> controls Trick 2)
    pub pass_high_heart_penalty: f64,      // Base penalty per high heart rank (above 6)
    pub pass_low_heart_guard: f64,         // Relief per low heart (2-6) guarding high hearts
    pub pass_moon_stopper_ah: f64,         // Bonus for keeping A♥ as moon-stopper insurance
    pub pass_side_high_card_pen: f64,      // Penalty for high cards (T-A) in Diamonds/Clubs
    pub pass_side_short_high_pen: f64,     // Extra penalty for high cards in short side suits (<= 3 cards)
    pub pass_low_card_bonus: f64,          // Bonus for low safe exit cards (2-5) in side suits
    pub pass_moon_threshold: f64,          // Moon hand score threshold to flip into moon-passing mode
    pub pass_moon_desperation_shift: f64,  // Threshold reduction when far behind in match score

    // --- Tactical Mode Detection ---
    pub moon_shoot_threshold: f64,         // Score needed during play to commit to shooting the moon
    pub moon_stop_pts_trigger: f64,        // Opponent hand_points triggering full StopMoon defense (e.g. 10-14)
    pub moon_stop_early_hearts: f64,       // Hearts-only trigger when opponent has Q♠ or >= 5 hearts

    // --- Play: Lead Weights ---
    pub lead_bleed_spades_bonus: f64,      // Bonus for leading spade < Q♠ when Q♠ is still out
    pub lead_high_bleed_spade_scale: f64,  // Preference for higher spade < Q♠ (e.g. J♠ over 2♠) when bleeding
    pub lead_rank_penalty: f64,            // General preference to lead lower ranks
    pub lead_void_opp_penalty: f64,        // Penalty per opponent known void in led suit
    pub lead_void_qs_risk_penalty: f64,    // Severe penalty leading into void opp when Q♠ still out
    pub lead_passed_suit_penalty: f64,     // Penalty leading suit where opponent passed us cards (likely void!)
    pub lead_hearts_low_bonus: f64,        // Bonus leading low heart once broken to drain opponents
    pub lead_hearts_high_penalty: f64,     // Penalty leading high heart when not shooting moon
    pub lead_short_suit_exit_bonus: f64,   // Bonus leading low card in a short suit to create void
    pub lead_unseen_lower_penalty: f64,    // Penalty proportional to unseen lower cards (risk of winning trick)
    pub lead_qs_dump_avoid: f64,           // Penalty for leading Q♠ itself when not shooting moon
    pub lead_ak_spade_qs_out_pen: f64,     // Penalty leading A♠/K♠ while Q♠ is still out

    // --- Play: Follow-Suit Weights ---
    pub follow_4th_clean_shed: f64,        // Bonus in 4th seat on 0-pt trick for shedding high dangerous cards
    pub follow_4th_clean_spade_ak: f64,    // Extra bonus shedding A♠/K♠ for free in 4th seat when Q♠ out
    pub follow_4th_clean_lead_cost: f64,   // Cost of taking the lead on a 4th-seat clean trick
    pub follow_duck_safety_bonus: f64,     // Bonus for playing highest card below current winning rank
    pub follow_duck_high_bonus: f64,       // Preference for higher ducking card (save lows for later!)
    pub follow_win_pts_scale: f64,         // Weight on expected trick points * marginal utility
    pub follow_2nd3rd_ak_qs_pen: f64,      // Huge penalty playing A♠/K♠ in 2nd/3rd seat while Q♠ unseen behind
    pub follow_2nd3rd_qs_play_pen: f64,    // Penalty playing Q♠ onto a spade trick where nobody beat Q♠ yet
    pub follow_qs_dump_on_ak_bonus: f64,   // Huge bonus playing Q♠ onto a spade trick ALREADY headed by K♠/A♠!
    pub follow_overtake_low_pref: f64,     // When forced to overtake in 2nd/3rd seat, prefer lower card
    pub follow_overtake_4th_shed: f64,     // When forced to overtake in 4th seat, shed highest card
    pub follow_void_behind_risk: f64,      // Estimated points risk per void actor behind us

    // --- Play: Slough (Off-Suit Discard) Weights ---
    pub slough_qs_base: f64,               // Base value of dumping Q♠ when void
    pub slough_ak_spade_qs_out: f64,       // Value of dumping A♠/K♠ when Q♠ is still out
    pub slough_heart_base: f64,            // Base value of dumping a heart
    pub slough_heart_rank_scale: f64,      // Extra value per rank of heart dumped (A♥ > 2♥)
    pub slough_side_rank_scale: f64,       // Value of dumping high side-suit cards (A♦, K♦, etc.)
    pub slough_create_void_bonus: f64,     // Bonus for sloughing the LAST card of a non-heart suit
    pub slough_keep_stopper_pen: f64,      // Penalty for sloughing sole high heart when moon still possible
    pub slough_target_utility_scale: f64,  // Multiplier on exact 100-pt match marginal utility of feeding winner

    // --- Moon Offense & Defense Weights ---
    pub moon_off_win_trick_bonus: f64,     // Bonus for winning tricks / taking points in ShootMoon mode
    pub moon_off_stealth_duck: f64,        // Early-hand preference to duck 0-pt side tricks quietly
    pub moon_def_kill_bonus: f64,          // Massive bonus for taking/painting 1 point to kill a live moon!
    pub moon_def_keep_high_heart: f64,     // Penalty for discarding highest heart onto suspected shooter
    pub moon_def_feed_non_shooter: f64,    // Bonus for sloughing heart onto a fellow defender winning the trick
}

impl Default for HeuristicWeights {
    fn default() -> Self {
        Self::gen1_handcrafted()
    }
}

impl HeuristicWeights {
    /// Handcrafted Grandmaster Gen 1 weights grounded in advanced Hearts theory.
    pub fn gen1_handcrafted() -> Self {
        Self {
            // Passing
            pass_keep_qs_base: -18.0,
            pass_qs_guard_bonus: 5.2,
            pass_qs_safe_threshold: 3.8,
            pass_qs_left_penalty: -3.2,
            pass_qs_right_bonus: 2.0,
            pass_keep_as_no_qs: -11.5,
            pass_keep_ks_no_qs: -9.5,
            pass_spade_guard_for_ak: 3.1,
            pass_void_diamond: 9.5,
            pass_void_spade: 6.5,
            pass_void_club: 2.0, // Lower than diamond because Trick-1 club void is a tell
            pass_singleton_side: 4.2,
            pass_doubleton_side: 1.4,
            pass_pass_2c_bonus: 2.4,
            pass_keep_ac_trick1_bonus: 3.6,
            pass_high_heart_penalty: -1.65,
            pass_low_heart_guard: 1.85,
            pass_moon_stopper_ah: 2.5,
            pass_side_high_card_pen: -0.95,
            pass_side_short_high_pen: -1.35,
            pass_low_card_bonus: 0.75,
            pass_moon_threshold: 17.5,
            pass_moon_desperation_shift: 4.5,

            // Tactical Mode Detection
            moon_shoot_threshold: 16.5,
            moon_stop_pts_trigger: 12.0,
            moon_stop_early_hearts: 5.0,

            // Lead
            lead_bleed_spades_bonus: 7.5,
            lead_high_bleed_spade_scale: 0.55,
            lead_rank_penalty: -1.45,
            lead_void_opp_penalty: -4.5,
            lead_void_qs_risk_penalty: -12.0,
            lead_passed_suit_penalty: -3.2,
            lead_hearts_low_bonus: 3.2,
            lead_hearts_high_penalty: -2.4,
            lead_short_suit_exit_bonus: 2.2,
            lead_unseen_lower_penalty: -1.15,
            lead_qs_dump_avoid: -25.0,
            lead_ak_spade_qs_out_pen: -18.0,

            // Follow
            follow_4th_clean_shed: 1.65,
            follow_4th_clean_spade_ak: 10.5,
            follow_4th_clean_lead_cost: -2.2,
            follow_duck_safety_bonus: 8.5,
            follow_duck_high_bonus: 1.15,
            follow_win_pts_scale: 3.8,
            follow_2nd3rd_ak_qs_pen: -28.0,
            follow_2nd3rd_qs_play_pen: -32.0,
            follow_qs_dump_on_ak_bonus: 45.0,
            follow_overtake_low_pref: -0.95,
            follow_overtake_4th_shed: 1.10,
            follow_void_behind_risk: 2.8,

            // Slough
            slough_qs_base: 42.0,
            slough_ak_spade_qs_out: 24.0,
            slough_heart_base: 10.5,
            slough_heart_rank_scale: 1.45,
            slough_side_rank_scale: 1.15,
            slough_create_void_bonus: 6.5,
            slough_keep_stopper_pen: -4.5,
            slough_target_utility_scale: 1.8,

            // Moon
            moon_off_win_trick_bonus: 18.0,
            moon_off_stealth_duck: 3.5,
            moon_def_kill_bonus: 75.0,
            moon_def_keep_high_heart: -40.0,
            moon_def_feed_non_shooter: 65.0,
        }
    }

    pub const NUM_PARAMS: usize = 63;

    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.pass_keep_qs_base,
            self.pass_qs_guard_bonus,
            self.pass_qs_safe_threshold,
            self.pass_qs_left_penalty,
            self.pass_qs_right_bonus,
            self.pass_keep_as_no_qs,
            self.pass_keep_ks_no_qs,
            self.pass_spade_guard_for_ak,
            self.pass_void_diamond,
            self.pass_void_spade,
            self.pass_void_club,
            self.pass_singleton_side,
            self.pass_doubleton_side,
            self.pass_pass_2c_bonus,
            self.pass_keep_ac_trick1_bonus,
            self.pass_high_heart_penalty,
            self.pass_low_heart_guard,
            self.pass_moon_stopper_ah,
            self.pass_side_high_card_pen,
            self.pass_side_short_high_pen,
            self.pass_low_card_bonus,
            self.pass_moon_threshold,
            self.pass_moon_desperation_shift,
            self.moon_shoot_threshold,
            self.moon_stop_pts_trigger,
            self.moon_stop_early_hearts,
            self.lead_bleed_spades_bonus,
            self.lead_high_bleed_spade_scale,
            self.lead_rank_penalty,
            self.lead_void_opp_penalty,
            self.lead_void_qs_risk_penalty,
            self.lead_passed_suit_penalty,
            self.lead_hearts_low_bonus,
            self.lead_hearts_high_penalty,
            self.lead_short_suit_exit_bonus,
            self.lead_unseen_lower_penalty,
            self.lead_qs_dump_avoid,
            self.lead_ak_spade_qs_out_pen,
            self.follow_4th_clean_shed,
            self.follow_4th_clean_spade_ak,
            self.follow_4th_clean_lead_cost,
            self.follow_duck_safety_bonus,
            self.follow_duck_high_bonus,
            self.follow_win_pts_scale,
            self.follow_2nd3rd_ak_qs_pen,
            self.follow_2nd3rd_qs_play_pen,
            self.follow_qs_dump_on_ak_bonus,
            self.follow_overtake_low_pref,
            self.follow_overtake_4th_shed,
            self.follow_void_behind_risk,
            self.slough_qs_base,
            self.slough_ak_spade_qs_out,
            self.slough_heart_base,
            self.slough_heart_rank_scale,
            self.slough_side_rank_scale,
            self.slough_create_void_bonus,
            self.slough_keep_stopper_pen,
            self.slough_target_utility_scale,
            self.moon_off_win_trick_bonus,
            self.moon_off_stealth_duck,
            self.moon_def_kill_bonus,
            self.moon_def_keep_high_heart,
            self.moon_def_feed_non_shooter,
        ]
    }

    pub fn from_vec(v: &[f64]) -> Self {
        assert!(v.len() >= 63, "Expected 63 weights, got {}", v.len());
        Self {
            pass_keep_qs_base: v[0],
            pass_qs_guard_bonus: v[1],
            pass_qs_safe_threshold: v[2].clamp(1.5, 7.0),
            pass_qs_left_penalty: v[3],
            pass_qs_right_bonus: v[4],
            pass_keep_as_no_qs: v[5],
            pass_keep_ks_no_qs: v[6],
            pass_spade_guard_for_ak: v[7],
            pass_void_diamond: v[8],
            pass_void_spade: v[9],
            pass_void_club: v[10],
            pass_singleton_side: v[11],
            pass_doubleton_side: v[12],
            pass_pass_2c_bonus: v[13],
            pass_keep_ac_trick1_bonus: v[14],
            pass_high_heart_penalty: v[15],
            pass_low_heart_guard: v[16],
            pass_moon_stopper_ah: v[17],
            pass_side_high_card_pen: v[18],
            pass_side_short_high_pen: v[19],
            pass_low_card_bonus: v[20],
            pass_moon_threshold: v[21].clamp(10.0, 30.0),
            pass_moon_desperation_shift: v[22].clamp(0.0, 12.0),
            moon_shoot_threshold: v[23].clamp(9.0, 30.0),
            moon_stop_pts_trigger: v[24].clamp(5.0, 20.0),
            moon_stop_early_hearts: v[25].clamp(3.0, 10.0),
            lead_bleed_spades_bonus: v[26],
            lead_high_bleed_spade_scale: v[27],
            lead_rank_penalty: v[28],
            lead_void_opp_penalty: v[29],
            lead_void_qs_risk_penalty: v[30],
            lead_passed_suit_penalty: v[31],
            lead_hearts_low_bonus: v[32],
            lead_hearts_high_penalty: v[33],
            lead_short_suit_exit_bonus: v[34],
            lead_unseen_lower_penalty: v[35],
            lead_qs_dump_avoid: v[36],
            lead_ak_spade_qs_out_pen: v[37],
            follow_4th_clean_shed: v[38],
            follow_4th_clean_spade_ak: v[39],
            follow_4th_clean_lead_cost: v[40],
            follow_duck_safety_bonus: v[41],
            follow_duck_high_bonus: v[42],
            follow_win_pts_scale: v[43],
            follow_2nd3rd_ak_qs_pen: v[44],
            follow_2nd3rd_qs_play_pen: v[45],
            follow_qs_dump_on_ak_bonus: v[46],
            follow_overtake_low_pref: v[47],
            follow_overtake_4th_shed: v[48],
            follow_void_behind_risk: v[49],
            slough_qs_base: v[50],
            slough_ak_spade_qs_out: v[51],
            slough_heart_base: v[52],
            slough_heart_rank_scale: v[53],
            slough_side_rank_scale: v[54],
            slough_create_void_bonus: v[55],
            slough_keep_stopper_pen: v[56],
            slough_target_utility_scale: v[57],
            moon_off_win_trick_bonus: v[58],
            moon_off_stealth_duck: v[59],
            moon_def_kill_bonus: v[60],
            moon_def_keep_high_heart: v[61],
            moon_def_feed_non_shooter: v[62],
        }
    }

    /// Natural scale per parameter for SPSA / evolutionary perturbations.
    pub fn param_scales() -> Vec<f64> {
        let base = Self::gen1_handcrafted().to_vec();
        base.into_iter()
            .map(|x| (x.abs() * 0.25).max(0.5))
            .collect()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PlayMode {
    Normal,
    ShootMoon,
    StopMoon(usize),
}

#[derive(Clone, Debug)]
pub struct HeuristicBot {
    pub label: String,
    pub w: HeuristicWeights,
}

impl HeuristicBot {
    pub fn new(label: impl Into<String>, w: HeuristicWeights) -> Self {
        Self {
            label: label.into(),
            w,
        }
    }

    pub fn gen1() -> Self {
        Self::new("heuristic-gen1", HeuristicWeights::gen1_handcrafted())
    }

    /// Compute desperation factor (0.0 = comfortable/leading, up to 1.0 = trailing badly near 100).
    #[inline]
    fn desperation(seat: usize, match_scores: [u16; 4], target_score: u16) -> f64 {
        let my = match_scores[seat] as f64;
        let min_s = *match_scores.iter().min().unwrap() as f64;
        let max_s = *match_scores.iter().max().unwrap() as f64;
        let behind = (my - min_s).max(0.0);
        let urgency = ((max_s / target_score as f64) - 0.55).max(0.0) / 0.45;
        ((behind / 35.0) * urgency).clamp(0.0, 1.0)
    }

    /// True if `seat` is currently the sole leader (lowest score) and match is late (max >= 65).
    #[inline]
    fn is_protecting_lead(seat: usize, match_scores: [u16; 4], target_score: u16) -> bool {
        let my = match_scores[seat];
        let min_s = *match_scores.iter().min().unwrap();
        let max_s = *match_scores.iter().max().unwrap();
        my == min_s && max_s >= (target_score * 65 / 100)
    }

    /// Estimate Shooting-the-Moon potential of a 10-card (post-pass) or full hand.
    #[inline]
    fn moon_hand_potential(hand: CardSet) -> f64 {
        let mut score = 0.0f64;

        // Top hearts control (A♥, K♥, Q♥, J♥, T♥)
        let h_bits = hand.suit_bits(Suit::Hearts);
        let h_len = h_bits.count_ones() as f64;
        if (h_bits & (1 << 12)) != 0 {
            score += 4.2; // A♥
        }
        if (h_bits & (1 << 11)) != 0 {
            score += 3.2; // K♥
        }
        if (h_bits & (1 << 10)) != 0 {
            score += 2.3; // Q♥
        }
        if (h_bits & (1 << 9)) != 0 {
            score += 1.4; // J♥
        }
        if (h_bits & (1 << 8)) != 0 {
            score += 0.8; // T♥
        }
        if h_len >= 5.0 {
            score += (h_len - 4.0) * 1.4;
        }
        // Penalty for low unguarded heart gaps if we lack A♥+K♥
        if (h_bits & (1 << 12)) == 0 && (h_bits & (1 << 11)) == 0 {
            score -= 5.0;
        }

        // Top spades control (A♠, K♠, Q♠)
        let s_bits = hand.suit_bits(Suit::Spades);
        if (s_bits & (1 << 12)) != 0 {
            score += 2.4;
        }
        if (s_bits & (1 << 11)) != 0 {
            score += 1.9;
        }
        if (s_bits & (1 << 10)) != 0 {
            score += 1.6;
        }

        // Side suit running power (A/K/Q + length)
        let mut max_side_len = 0u32;
        for suit in [Suit::Clubs, Suit::Diamonds] {
            let bits = hand.suit_bits(suit);
            let len = bits.count_ones();
            if len > max_side_len {
                max_side_len = len;
            }
            if (bits & (1 << 12)) != 0 {
                score += 1.8;
            }
            if (bits & (1 << 11)) != 0 {
                score += 1.1;
            }
            if (bits & (1 << 10)) != 0 {
                score += 0.6;
            }
            // Low cards in short suits are dangerous losers when trying to run the table
            let low_count = (bits & 0x007F).count_ones() as f64; // 2..8
            if len <= 3 && low_count > 0.0 {
                score -= low_count * 1.1;
            }
        }
        if max_side_len >= 5 {
            score += (max_side_len - 4) as f64 * 1.3;
        }

        score
    }

    /// Evaluate a candidate 3-card pass (`pass_mask`) leaving `kept = hand \ pass_mask`.
    pub fn evaluate_pass_candidate(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> (f64, bool) {
        let w = &self.w;
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);

        // Check Moon-Pass mode
        let moon_pot = Self::moon_hand_potential(kept);
        let moon_thresh = w.pass_moon_threshold - desp * w.pass_moon_desperation_shift;
        if moon_pot >= moon_thresh && !protecting {
            // Moon-shooting pass evaluation: maximize moon potential, dump low short-suit losers
            let mut m_score = moon_pot * 3.0;
            for c in passed.iter() {
                if c.is_heart() && c.rank_u8() >= 9 {
                    m_score -= 10.0; // Never pass high hearts when shooting
                }
                if c.is_queen_spades() || c == Card::ACE_SPADES || c == Card::KING_SPADES {
                    m_score -= 8.0;
                }
                // Reward passing low non-heart losers
                if !c.is_heart() && c.rank_u8() <= 7 {
                    m_score += (8 - c.rank_u8()) as f64 * 0.9;
                }
            }
            // Reward voiding a weak short suit to prevent losing lead
            for suit in [Suit::Clubs, Suit::Diamonds] {
                if kept.suit_len(suit) == 0 {
                    m_score += 2.5;
                }
            }
            return (m_score + 100.0, true);
        }

        // Standard + Endgame Defensive Passing evaluation
        let mut score = 0.0f64;

        // 1. Spade structure & Q♠ / A♠ / K♠ danger
        let s_bits = kept.suit_bits(Suit::Spades);
        let low_spades = (s_bits & ((1u16 << 10) - 1)).count_ones() as f64; // 2♠..J♠
        let has_qs = (s_bits & (1 << 10)) != 0;
        let has_ks = (s_bits & (1 << 11)) != 0;
        let has_as = (s_bits & (1 << 12)) != 0;

        if has_qs {
            // Holding Q♠ with >= ~4 low spades is a weapon; with < 3 it's a bomb!
            let guard_delta = low_spades - w.pass_qs_safe_threshold;
            score += w.pass_keep_qs_base + low_spades * w.pass_qs_guard_bonus;
            if guard_delta >= 0.0 {
                score += guard_delta * 2.0;
            }
            // When trailing near 100, keeping a guarded Q♠ is extra valuable as a sniper weapon
            if desp > 0.25 && low_spades >= 3.0 {
                score += desp * 4.5;
            }
        } else {
            // Check directional bonus/penalty if we PASSED Q♠
            if passed.has_qs() {
                match pass_dir {
                    PassDirection::Left => score += w.pass_qs_left_penalty,
                    PassDirection::Right => score += w.pass_qs_right_bonus,
                    _ => {}
                }
            }
            // Keeping A♠/K♠ without Q♠
            if has_as {
                let effective = (w.pass_keep_as_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                score += effective;
                // Passing Q♠ Right while keeping A♠ is much safer than passing Left
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 4.0;
                }
            }
            if has_ks {
                let effective = (w.pass_keep_ks_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                score += effective;
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 3.0;
                }
            }
        }

        // Void in spades is nice (immune to Q♠ on spade leads!)
        if s_bits == 0 {
            score += w.pass_void_spade;
        }

        // 2. Side suits (Clubs & Diamonds): voiding, Trick-1 control, high-card danger
        let c_len = kept.suit_len(Suit::Clubs);
        let d_len = kept.suit_len(Suit::Diamonds);

        if d_len == 0 {
            score += w.pass_void_diamond;
        } else if d_len == 1 {
            score += w.pass_singleton_side;
        } else if d_len == 2 {
            score += w.pass_doubleton_side;
        }

        if c_len == 0 {
            score += w.pass_void_club;
        } else if c_len == 1 {
            score += w.pass_singleton_side * 0.65;
        } else if c_len == 2 {
            score += w.pass_doubleton_side * 0.75;
        }

        // Passing 2♣ & keeping A♣ for Trick 1 control
        if passed.contains(Card::TWO_CLUBS) {
            score += w.pass_pass_2c_bonus;
        }
        if kept.contains(Card::ACE_CLUBS) {
            score += w.pass_keep_ac_trick1_bonus;
        }

        // High cards & low safe exits in Diamonds and Clubs
        for suit in [Suit::Clubs, Suit::Diamonds] {
            let len = kept.suit_len(suit);
            let suit_cards = kept.suit_mask(suit);
            for c in suit_cards.iter() {
                let r = c.rank_u8();
                if r >= 8 {
                    // T, J, Q, K, A
                    let above = (r - 7) as f64;
                    // Exception: A♣ on trick 1 is less bad than A♦
                    let ac_discount = if c == Card::ACE_CLUBS { 0.45 } else { 1.0 };
                    score += above * w.pass_side_high_card_pen * ac_discount;
                    if len <= 3 {
                        score += above * w.pass_side_short_high_pen * ac_discount;
                    }
                } else if r <= 3 {
                    // 2, 3, 4, 5 safe exits
                    score += (4 - r) as f64 * w.pass_low_card_bonus;
                }
            }
        }

        // 3. Hearts structure
        let h_bits = kept.suit_bits(Suit::Hearts);
        let low_hearts = (h_bits & 0x001F).count_ones() as f64; // 2♥..6♥
        let mut high_heart_danger = 0.0f64;
        for c in kept.suit_mask(Suit::Hearts).iter() {
            let r = c.rank_u8();
            if r >= 5 {
                // 7♥..A♥
                high_heart_danger += (r - 4) as f64;
            }
        }
        // Low hearts cushion high hearts
        let net_heart_danger = (high_heart_danger - low_hearts * w.pass_low_heart_guard).max(0.0);
        score += net_heart_danger * w.pass_high_heart_penalty;

        // Keep A♥ as moon stopper (especially when protecting a lead near 100!)
        if kept.contains(Card::ACE_HEARTS) {
            let stopper_mult = if protecting { 2.4 } else { 1.0 };
            score += w.pass_moon_stopper_ah * stopper_mult;
        }

        // Avoid passing 3 cards of same suit if we aren't voiding it (mild signal)
        // Also avoid passing 3 very low cards to an opponent who might shoot moon
        let mut passed_low_cnt = 0;
        for c in passed.iter() {
            if c.rank_u8() <= 3 {
                passed_low_cnt += 1;
            }
        }
        if passed_low_cnt == 3 {
            score -= 1.5;
        }

        (score, false)
    }

    /// Detect current tactical mode: Normal, ShootMoon, or StopMoon(shooter).
    pub fn detect_mode(&self, view: &PlayerView) -> PlayMode {
        let w = &self.w;
        let my = view.seat;

        if let Some(candidate) = view.live_moon_candidate() {
            if candidate != my {
                let pts = view.hand_points[candidate] as f64;
                let has_qs_taken = pts >= 13.0;
                let hearts_taken = if has_qs_taken { pts - 13.0 } else { pts };

                // Trigger StopMoon if opponent has taken lots of points and moon is live!
                let protecting = Self::is_protecting_lead(my, view.match_scores, view.target_score);
                let trigger = if protecting {
                    (w.moon_stop_pts_trigger - 3.0).max(5.0)
                } else {
                    w.moon_stop_pts_trigger
                };

                if pts >= trigger
                    || (hearts_taken >= w.moon_stop_early_hearts)
                    || (has_qs_taken && hearts_taken >= 3.0 && view.trick_idx >= 5)
                {
                    return PlayMode::StopMoon(candidate);
                }
            }
        }

        // Check if WE should shoot the moon (only possible if NO opponent has points!)
        let opp_has_pts = (0..4).any(|s| s != my && view.hand_points[s] > 0);
        if !opp_has_pts {
            let my_pts = view.hand_points[my];
            let rem_pts = view.remaining_points_in_deck();
            if rem_pts == 0 {
                return PlayMode::Normal;
            }
            // If we already have >= 17 points and nobody else has points, COMMIT!
            if my_pts >= 17 {
                return PlayMode::ShootMoon;
            }
            // Otherwise evaluate remaining hand strength + points already secured
            let mut m_score = Self::moon_hand_potential(view.hand) + (my_pts as f64) * 0.85;
            // Bonus if we hold all unseen top hearts
            let unseen_h = view.unseen_hearts();
            if let Some(my_hi_h) = view.hand.highest_in_suit(Suit::Hearts) {
                if unseen_h.count_above(Suit::Hearts, my_hi_h.rank_u8()) == 0 {
                    m_score += 2.5;
                }
            }
            let desp = Self::desperation(my, view.match_scores, view.target_score);
            let thresh = w.moon_shoot_threshold - desp * 4.0;
            if m_score >= thresh {
                return PlayMode::ShootMoon;
            }
        }

        PlayMode::Normal
    }

    /// Score a single legal play candidate `card` given `view` and `mode`.
    pub fn score_play(&self, view: &PlayerView, card: Card, mode: PlayMode) -> (f64, &'static str) {
        match view.lead_suit() {
            None => self.score_lead(view, card, mode),
            Some(lead_suit) => {
                if card.suit() == lead_suit {
                    self.score_follow(view, card, lead_suit, mode)
                } else {
                    self.score_slough(view, card, mode)
                }
            }
        }
    }

    fn score_lead(&self, view: &PlayerView, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let w = &self.w;
        let suit = card.suit();
        let rank = card.rank_u8() as f64;
        let unseen = view.unseen_cards();
        let unseen_suit = unseen.suit_mask(suit);
        let unseen_higher = unseen.count_above(suit, card.rank_u8()) as f64;
        let unseen_lower = unseen.count_below(suit, card.rank_u8()) as f64;

        let mut void_opps = 0u32;
        for s in 0..4 {
            if s != view.seat && view.is_void(s, suit) {
                void_opps += 1;
            }
        }

        // --- ShootMoon Lead ---
        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if unseen_higher == 0.0 {
                // Guaranteed master winner!
                s += w.moon_off_win_trick_bonus + rank * 0.4;
                if suit == Suit::Hearts {
                    s += 6.0; // Drain hearts when boss
                } else if suit == Suit::Spades && view.qs_still_out() && card.rank_u8() >= 11 {
                    s += 8.0; // Hunt the Q♠ with A♠/K♠!
                } else if view.hand.suit_len(suit) >= 3 {
                    s += 4.0; // Run long side suit to squeeze
                }
            } else {
                // Non-master: prefer bleeding a suit we don't control early (stealth) or leading low to retain winners
                s += w.moon_off_stealth_duck - rank * 0.8;
                if suit == Suit::Hearts {
                    s -= 12.0; // Don't hand away a heart trick!
                }
            }
            return (s, "moon-lead");
        }

        // --- StopMoon Lead ---
        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            // If we have a heart that beats all unseen hearts (or is high), lead hearts to take 1 pt and KILL MOON!
            if suit == Suit::Hearts {
                if unseen_higher == 0.0 || !view.is_void(shooter, Suit::Hearts) {
                    s += w.moon_def_kill_bonus * 0.6 + rank * 2.5;
                } else {
                    s += 10.0 - rank;
                }
            } else if !view.is_void(shooter, suit) {
                // Lead a suit the shooter still has, trying to put a fellow defender in the lead or keep control
                if unseen_higher > 0.0 {
                    s += 12.0 - rank * 0.7;
                } else {
                    s += 5.0 - rank * 0.3;
                }
            } else {
                // Avoid leading into shooter's void unless necessary!
                s -= 18.0;
            }
            return (s, "stop-moon-lead");
        }

        // --- Normal / Endgame Lead ---
        let mut score = 0.0f64;
        let mut tag = "safe-lead";

        // 1. Bleeding Spades when Q♠ is still out and we don't hold Q♠!
        if suit == Suit::Spades && view.qs_still_out() {
            if card.rank_u8() < 10 {
                // Leading 2♠..J♠ bleeds spades and flushes Q♠!
                let qs_holder_void = view
                    .known_qs_holder()
                    .map(|h| view.is_void(h, Suit::Spades))
                    .unwrap_or(false);
                if !qs_holder_void {
                    score += w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale;
                    // Extra bonus if we know who has Q♠ isn't void
                    if view.hand.contains(Card::ACE_SPADES) || view.hand.contains(Card::KING_SPADES) {
                        score -= 4.0; // Careful bleeding spades if we hold A♠/K♠ ourselves!
                    }
                    tag = "bleed-spades";
                }
            } else {
                // Leading A♠ or K♠ while Q♠ is still out = suicide!
                score += w.lead_ak_spade_qs_out_pen;
                tag = "ak-spade-risk";
            }
        } else if card.is_queen_spades() {
            score += w.lead_qs_dump_avoid;
            tag = "avoid-lead-qs";
        }

        // 2. General rank & win-probability avoidance
        score += rank * w.lead_rank_penalty;
        score += unseen_lower * w.lead_unseen_lower_penalty;

        // If nobody has any cards left in this suit, we automatically win (0 pts if no hearts/Q♠ dumped? NO! Everyone is void -> MASSIVE dump risk!)
        if unseen_suit.is_empty() {
            score -= 14.0;
            if view.qs_still_out() {
                score -= 18.0;
            }
        }

        // 3. Void opponent penalties (don't lead into sloughing opponents!)
        score += (void_opps as f64) * w.lead_void_opp_penalty;
        if void_opps > 0 && view.qs_still_out() {
            // Check if any void opponent could hold Q♠
            let mut qs_void_threat = false;
            for s in 0..4 {
                if s != view.seat && view.is_void(s, suit) && !view.is_void(s, Suit::Spades) {
                    if view.known_qs_holder().map(|h| h == s).unwrap_or(true) {
                        qs_void_threat = true;
                    }
                }
            }
            if qs_void_threat {
                score += w.lead_void_qs_risk_penalty;
            }
        }

        // 4. Pass inference: if an opponent passed us >= 2 cards of `suit`, they are likely void/short!
        if view.received.suit_len(suit) >= 2 && view.trick_idx <= 6 {
            score += w.lead_passed_suit_penalty;
        }

        // 5. Heart lead dynamics (once hearts are broken)
        if suit == Suit::Hearts {
            if rank <= 4.0 && unseen_higher >= 2.0 {
                score += w.lead_hearts_low_bonus;
                tag = "drain-hearts";
            } else {
                score += (rank - 3.0).max(0.0) * w.lead_hearts_high_penalty;
                tag = "risky-heart-lead";
            }
        }

        // 6. Short-suit exit to create a void (only when low and safe!)
        if suit != Suit::Hearts && view.hand.suit_len(suit) == 1 && rank <= 5.0 && void_opps == 0 {
            score += w.lead_short_suit_exit_bonus;
        }

        // 7. Safe ducking if unseen_higher >= 2
        if unseen_higher >= 2.0 && unseen_lower == 0.0 {
            score += 3.5; // Guaranteed lowest card in suit!
        }

        (score, tag)
    }

    fn score_follow(
        &self,
        view: &PlayerView,
        card: Card,
        lead_suit: Suit,
        mode: PlayMode,
    ) -> (f64, &'static str) {
        let w = &self.w;
        let (cur_winner, best_rank, trick_pts) = view.current_trick_status().unwrap();
        let rank = card.rank_u8();
        let beats_current = rank > best_rank;
        let is_4th = view.trick_len == 3;
        let (behind, n_behind) = view.remaining_actors_in_trick();

        // Count unseen cards in lead_suit that beat `card` (and void actors behind us)
        let unseen = view.unseen_cards();
        let unseen_higher = unseen.count_above(lead_suit, rank);
        let mut void_behind = 0u32;
        let mut non_void_behind = 0u32;
        let mut qs_behind_risk = false;

        for i in 0..n_behind {
            let s = behind[i];
            if view.is_void(s, lead_suit) {
                void_behind += 1;
            } else {
                non_void_behind += 1;
            }
            if view.qs_still_out() && !view.is_void(s, Suit::Spades) {
                if view.known_qs_holder().map(|h| h == s).unwrap_or(true) {
                    qs_behind_risk = true;
                }
            }
        }

        // --- ShootMoon Follow ---
        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if is_4th {
                if beats_current {
                    if trick_pts > 0 || card.is_penalty() {
                        s += w.moon_off_win_trick_bonus * 2.0 + (trick_pts as f64) * 3.0;
                        // Win as cheaply as possible to keep higher masters
                        s -= (rank as f64) * 0.25;
                    } else {
                        // Clean trick: take to keep lead, or duck stealthily early
                        s += if view.trick_idx <= 3 {
                            w.moon_off_stealth_duck
                        } else {
                            w.moon_off_win_trick_bonus * 0.8
                        };
                    }
                } else if trick_pts > 0 {
                    s -= 50.0; // Losing a point trick kills our moon!
                } else {
                    s += w.moon_off_stealth_duck - (rank as f64) * 0.4;
                }
            } else if beats_current {
                if unseen_higher == 0 {
                    s += w.moon_off_win_trick_bonus + (trick_pts as f64) * 2.0;
                } else {
                    s += w.moon_off_win_trick_bonus * 0.4 + (rank as f64) * 0.5;
                }
            } else if trick_pts > 0 {
                s -= 35.0;
            } else {
                s -= (rank as f64) * 0.5;
            }
            return (s, "moon-follow");
        }

        // --- StopMoon Follow ---
        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let trick_has_pts = trick_pts > 0 || card.is_penalty();
            if is_4th {
                if trick_has_pts {
                    if cur_winner == shooter {
                        if beats_current {
                            // OVERTAKE shooter on a point trick -> MOON DEAD!!
                            s += w.moon_def_kill_bonus - (rank as f64) * 0.2;
                        } else {
                            // Can't overtake shooter: DON'T throw high hearts if we can keep a stopper!
                            s -= (rank as f64) * 1.5;
                        }
                    } else {
                        // Fellow defender is ALREADY winning this point trick -> MOON DEAD! Duck!
                        if !beats_current {
                            s += w.moon_def_kill_bonus + (rank as f64) * 0.4;
                        } else {
                            s += w.moon_def_kill_bonus * 0.7;
                        }
                    }
                } else {
                    // 0-point trick: overtake shooter if it stops them from keeping the lead!
                    if cur_winner == shooter && beats_current {
                        s += 18.0 + (rank as f64) * 0.3;
                    } else if !beats_current {
                        s += 8.0 + (rank as f64) * 0.3;
                    }
                }
            } else if trick_has_pts && beats_current {
                s += w.moon_def_kill_bonus * 0.65 + (rank as f64) * 1.2;
            } else if !beats_current && cur_winner != shooter {
                s += 10.0;
            } else if beats_current && cur_winner == shooter {
                s += 14.0 + (rank as f64) * 0.5;
            }
            return (s, "stop-moon-follow");
        }

        // --- Normal / Score-Aware Endgame Follow ---
        let mut score = 0.0f64;
        let mut tag = "follow";

        // Special case: dumping Q♠ onto a spade trick ALREADY headed by K♠ or A♠!
        if card.is_queen_spades() {
            if best_rank > 10 {
                // K♠ or A♠ already played! Guaranteed FREE Q♠ dump!
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    13,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                score += w.follow_qs_dump_on_ak_bonus + util_delta * w.slough_target_utility_scale;
                return (score, "dump-qs-on-ak");
            } else if !is_4th {
                // Playing Q♠ into 2nd/3rd seat when nobody played A♠/K♠ yet = super risky!
                score += w.follow_2nd3rd_qs_play_pen;
                if unseen.contains(Card::ACE_SPADES) || unseen.contains(Card::KING_SPADES) {
                    score += 8.0; // Slight chance someone behind is forced to play A♠/K♠
                }
                return (score, "risky-qs-follow");
            }
        }

        if is_4th {
            // Exact outcome known!
            let total_pts = trick_pts + card.points();
            if beats_current {
                // WE win the trick!
                if total_pts == 0 {
                    // Clean 4th-seat trick! Shed highest dangerous card (A♠/K♠/A♦/K♦/A♣)!
                    score += (rank as f64) * w.follow_4th_clean_shed + w.follow_4th_clean_lead_cost;
                    if lead_suit == Suit::Spades && view.qs_still_out() && rank >= 11 {
                        score += w.follow_4th_clean_spade_ak;
                        tag = "free-shed-ak-spade";
                    } else if view.trick_idx == 0 && card == Card::ACE_CLUBS {
                        score += 4.5; // Classic Trick 1 A♣ capture -> control Trick 2!
                        tag = "win-trick1-ac";
                    } else {
                        tag = "4th-clean-shed";
                    }
                } else {
                    // We win a DIRTY trick!
                    let util_delta = marginal_point_value(
                        view.seat,
                        view.seat,
                        total_pts,
                        view.match_scores,
                        view.hand_points,
                        view.target_score,
                    ) as f64;
                    score += util_delta * w.follow_win_pts_scale;
                    // If forced to win dirty trick, shed highest card (avoiding Q♠ if possible!)
                    if !card.is_queen_spades() {
                        score += (rank as f64) * w.follow_overtake_4th_shed;
                    } else {
                        score -= 45.0;
                    }
                    tag = "4th-forced-take";
                }
            } else {
                // WE duck and `cur_winner` takes `total_pts`!
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    total_pts,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                score += w.follow_duck_safety_bonus
                    + (rank as f64) * w.follow_duck_high_bonus
                    + util_delta * w.follow_win_pts_scale;
                tag = "4th-duck";
            }
            return (score, tag);
        }

        // --- 2nd or 3rd Seat ---
        // Estimate probability that WE win the trick if `beats_current`
        let win_prob = if !beats_current {
            0.0f64
        } else if non_void_behind == 0 || unseen_higher == 0 {
            1.0f64
        } else {
            // Smooth estimate: probability none of the remaining non-void players beat our rank
            let total_unseen_suit = unseen.suit_len(lead_suit).max(1) as f64;
            let p_below = (1.0 - (unseen_higher as f64 / total_unseen_suit)).clamp(0.0, 1.0);
            p_below.powi(non_void_behind as i32)
        };

        // Estimate expected points on this trick
        let mut exp_pts = (trick_pts + card.points()) as f64;
        if view.trick_idx > 0 {
            if lead_suit == Suit::Hearts {
                exp_pts += non_void_behind as f64; // Remaining followers play hearts
            }
            if lead_suit == Suit::Spades && view.qs_still_out() && qs_behind_risk {
                if rank >= 11 {
                    // Playing A♠ or K♠ in 2nd/3rd seat while Q♠ is unseen behind!!
                    score += w.follow_2nd3rd_ak_qs_pen;
                    exp_pts += 11.0;
                    tag = "avoid-ak-into-qs";
                } else if best_rank >= 11 {
                    // Someone ALREADY played A♠/K♠, so ducking below Q♠ is completely safe!
                    score += 6.0;
                }
            }
            // Void players behind us may dump points (or Q♠!)
            if void_behind > 0 {
                exp_pts += (void_behind as f64) * w.follow_void_behind_risk;
                if qs_behind_risk {
                    // Check if a void player behind could dump Q♠
                    for i in 0..n_behind {
                        let s = behind[i];
                        if view.is_void(s, lead_suit) && !view.is_void(s, Suit::Spades) {
                            if view.known_qs_holder().map(|h| h == s).unwrap_or(true) {
                                exp_pts += 6.5;
                            }
                        }
                    }
                }
            }
        }

        if !beats_current {
            // Guaranteed duck! Play highest card below `best_rank`
            score += w.follow_duck_safety_bonus + (rank as f64) * w.follow_duck_high_bonus;
            // Account for marginal value of `cur_winner` taking current points
            if trick_pts > 0 {
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    trick_pts,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                score += util_delta * w.follow_win_pts_scale * 0.5;
            }
            tag = "duck-high";
        } else {
            // We overtake current winner!
            let my_cost = marginal_point_value(
                view.seat,
                view.seat,
                exp_pts.round().clamp(1.0, 26.0) as u8,
                view.match_scores,
                view.hand_points,
                view.target_score,
            ) as f64;

            if exp_pts <= 0.25 && view.trick_idx == 0 {
                // Trick 0 is guaranteed 0 points! Winning with A♣/high club sheds danger safely
                score += (rank as f64) * 1.2;
                tag = "trick0-shed";
            } else {
                // Weigh winning probability * point cost vs shedding rank
                score += win_prob * (my_cost * w.follow_win_pts_scale - 1.5);
                // If we might NOT win (players behind can beat us), playing a higher card sheds danger;
                // if we WILL win and trick has points, prefer lower overtake or shedding appropriately
                if exp_pts > 0.5 {
                    score += (rank as f64) * w.follow_overtake_low_pref * win_prob;
                } else {
                    score += (rank as f64) * 0.65 * (1.0 - win_prob);
                }
                if lead_suit == Suit::Spades && view.qs_still_out() && rank < 10 {
                    // Ducking under Q♠ (e.g. J♠) is super safe!
                    score += 5.5 + (rank as f64) * 0.45;
                    tag = "safe-spade-under-qs";
                }
            }
        }

        (score, tag)
    }

    fn score_slough(&self, view: &PlayerView, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let w = &self.w;
        let (cur_winner, _best_rank, _trick_pts) = view.current_trick_status().unwrap();
        let rank = card.rank_u8() as f64;
        let suit = card.suit();

        // --- ShootMoon Slough ---
        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if card.is_penalty() {
                // NEVER give away a heart or Q♠ when shooting the moon!
                s -= 100.0;
            } else {
                // Dump lowest non-winner card in a weak suit!
                s += 15.0 - rank * 1.4;
                if view.hand.suit_len(suit) == 1 {
                    s += 4.0; // Voiding a loser suit helps run the table
                }
            }
            return (s, "moon-slough");
        }

        // --- StopMoon Slough ---
        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let is_4th = view.trick_len == 3;
            let winner_is_defender = cur_winner != shooter;

            if winner_is_defender && (is_4th || view.trick_len == 2) {
                // PAINT a fellow defender's trick with a Heart (or Q♠) to KILL THE MOON!
                if card.is_heart() {
                    s += w.moon_def_feed_non_shooter - rank * 0.3; // Paint with lowest heart, save A♥ just in case
                    return (s, "paint-defender-kill-moon");
                }
                if card.is_queen_spades() {
                    s += w.moon_def_feed_non_shooter * 0.9;
                    return (s, "paint-qs-kill-moon");
                }
            } else {
                // Shooter is winning! DO NOT dump our highest heart (keep moon stopper!)
                if card.is_heart() {
                    if let Some(hi_h) = view.hand.highest_in_suit(Suit::Hearts) {
                        if card == hi_h {
                            s += w.moon_def_keep_high_heart;
                            return (s, "hold-moon-stopper");
                        }
                    }
                    s -= 18.0 + rank * 1.2;
                    return (s, "avoid-feed-shooter-heart");
                }
                if card.is_queen_spades() {
                    s -= 80.0; // NEVER hand Q♠ to the moon shooter!!
                    return (s, "hold-qs-from-shooter");
                }
            }
            // Otherwise dump a dangerous side card
            s += rank * 1.2;
            return (s, "stop-moon-slough");
        }

        // --- Normal / Score-Aware Endgame Slough ---
        let mut score = 0.0f64;
        let tag;

        if card.is_queen_spades() {
            let util_delta = marginal_point_value(
                view.seat,
                cur_winner,
                13,
                view.match_scores,
                view.hand_points,
                view.target_score,
            ) as f64;
            score += w.slough_qs_base + util_delta * w.slough_target_utility_scale;
            // CRITICAL ENDGAME RULE: if dumping Q♠ pushes 4th place over 100 and hands victory to 1st place (NOT us!),
            // `util_delta` will be strongly NEGATIVE (around -25 to -40!), automatically telling us to HOLD Q♠!
            if view.trick_len == 3 && util_delta < -18.0 {
                score -= 40.0;
                tag = "hold-qs-dont-end-game";
            } else {
                tag = "dump-qs";
            }
            return (score, tag);
        }

        if suit == Suit::Spades && view.qs_still_out() && (card == Card::ACE_SPADES || card == Card::KING_SPADES) {
            score += w.slough_ak_spade_qs_out + rank * 0.5;
            if view.hand.suit_len(Suit::Spades) == 1 {
                score += w.slough_create_void_bonus;
            }
            return (score, "dump-ak-spade");
        }

        if suit == Suit::Hearts {
            let util_delta = marginal_point_value(
                view.seat,
                cur_winner,
                1,
                view.match_scores,
                view.hand_points,
                view.target_score,
            ) as f64;
            score += w.slough_heart_base
                + rank * w.slough_heart_rank_scale
                + util_delta * w.slough_target_utility_scale;

            // Slight reluctance to dump sole high heart stopper early when moon is still possible
            if view.is_moon_still_possible() && card.rank_u8() >= 11 && view.hand.suit_len(Suit::Hearts) == 1 {
                score += w.slough_keep_stopper_pen;
            }
            tag = "dump-heart";
        } else {
            // Side suit discard: shed high cards and create voids!
            score += rank * w.slough_side_rank_scale;
            if view.hand.suit_len(suit) == 1 {
                score += w.slough_create_void_bonus;
                tag = "slough-void";
            } else {
                tag = "slough-high";
            }
        }

        (score, tag)
    }
}

impl Bot for HeuristicBot {
    fn name(&self) -> &str {
        &self.label
    }

    fn choose_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        debug_assert_eq!(n, 13);

        let mut best_score = f64::NEG_INFINITY;
        let mut best_triple = [cards[0], cards[1], cards[2]];

        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (s, _) = self.evaluate_pass_candidate(
                        seat,
                        kept,
                        pass_mask,
                        pass_dir,
                        match_scores,
                        target_score,
                    );
                    if s > best_score {
                        best_score = s;
                        best_triple = [cards[i], cards[j], cards[k]];
                    }
                }
            }
        }
        best_triple
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        let mode = self.detect_mode(view);
        let mut best_card = legal.first().unwrap();
        let mut best_score = f64::NEG_INFINITY;
        for c in legal.iter() {
            let (s, _) = self.score_play(view, c, mode);
            if s > best_score {
                best_score = s;
                best_card = c;
            }
        }
        best_card
    }

    fn explain_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        let mut evals = Vec::with_capacity(286);
        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (s, is_moon) = self.evaluate_pass_candidate(
                        seat,
                        kept,
                        pass_mask,
                        pass_dir,
                        match_scores,
                        target_score,
                    );
                    let reason = if is_moon {
                        "Moon-shot pass (shed low losers)".to_string()
                    } else {
                        let mut tags = Vec::new();
                        if pass_mask.has_qs() {
                            tags.push("pass Q♠");
                        }
                        if kept.has_qs() {
                            tags.push("keep guarded Q♠");
                        }
                        if kept.suit_len(Suit::Diamonds) == 0 {
                            tags.push("void ♦");
                        }
                        if kept.suit_len(Suit::Spades) == 0 {
                            tags.push("void ♠");
                        }
                        if kept.suit_len(Suit::Clubs) == 0 {
                            tags.push("void ♣");
                        }
                        if pass_mask.contains(Card::TWO_CLUBS) {
                            tags.push("shed 2♣");
                        }
                        if tags.is_empty() {
                            "balanced safety pass".to_string()
                        } else {
                            tags.join(", ")
                        }
                    };
                    evals.push(PassEval {
                        cards: [cards[i], cards[j], cards[k]],
                        score: s,
                        reason,
                    });
                }
            }
        }
        evals.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        evals.truncate(5);
        evals
    }

    fn explain_play(&self, view: &PlayerView) -> Vec<MoveEval> {
        let legal = view.legal_moves();
        let mode = self.detect_mode(view);
        let mut evals = Vec::with_capacity(legal.len() as usize);
        for c in legal.iter() {
            let (s, tag) = self.score_play(view, c, mode);
            evals.push(MoveEval {
                card: c,
                score: s,
                reason: format!("{:?} / {}", mode, tag),
            });
        }
        evals.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        evals
    }
}
