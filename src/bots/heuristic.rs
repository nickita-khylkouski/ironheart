use crate::core::{
    marginal_point_value, Bot, Card, CardSet, MoveEval, PassDirection, PassEval, PlayerView, Suit,
};
use serde::{Deserialize, Serialize};

/// Interpretable, fully tunable parameter vector for the IronHeart Heuristic Engine (Gen 2+).
/// Every parameter has a clear Hearts strategic meaning and is directly optimizable
/// via SPSA / CMA-ES / Evolutionary self-play.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeuristicWeights {
    // --- Passing weights (0..26) ---
    pub pass_keep_qs_base: f64,             // 0: Penalty for keeping Q♠ without enough guards
    pub pass_qs_guard_bonus: f64,           // 1: Value per low spade guard when holding Q♠
    pub pass_qs_safe_threshold: f64,        // 2: Low spade guards where holding Q♠ turns positive (~3.5-4.5)
    pub pass_qs_left_penalty: f64,          // 3: Extra caution passing Q♠ to Left (acts after you)
    pub pass_qs_right_bonus: f64,           // 4: Extra comfort passing Q♠ to Right (acts before you)
    pub pass_keep_as_no_qs: f64,            // 5: Penalty keeping A♠ without Q♠ when guards scarce
    pub pass_keep_ks_no_qs: f64,            // 6: Penalty keeping K♠ without Q♠ when guards scarce
    pub pass_spade_guard_for_ak: f64,       // 7: Relief per low spade when holding A♠/K♠
    pub pass_void_diamond: f64,             // 8: Bonus for voiding Diamonds
    pub pass_void_spade: f64,               // 9: Bonus for voiding Spades (safe from Q♠!)
    pub pass_void_club: f64,                // 10: Bonus/penalty for voiding Clubs (Trick 1 tell)
    pub pass_singleton_side: f64,           // 11: Bonus for singleton in Diamonds/Clubs
    pub pass_doubleton_side: f64,           // 12: Small bonus for doubleton in Diamonds/Clubs
    pub pass_pass_2c_bonus: f64,            // 13: Bonus for passing 2♣ away
    pub pass_keep_ac_trick1_bonus: f64,     // 14: Bonus for keeping A♣ (when having safe T1 lead)
    pub pass_high_heart_penalty: f64,       // 15: Base penalty per high heart rank (above 6)
    pub pass_low_heart_guard: f64,          // 16: Relief per low heart (2-6) guarding high hearts
    pub pass_moon_stopper_ah: f64,          // 17: Bonus for keeping A♥ as moon-stopper insurance
    pub pass_side_high_card_pen: f64,       // 18: Penalty for high cards (T-A) in Diamonds/Clubs
    pub pass_side_short_high_pen: f64,      // 19: Extra penalty for high cards in short side suits (<= 3 cards)
    pub pass_low_card_bonus: f64,           // 20: Bonus for low safe exit cards (2-5) in side suits
    pub pass_moon_threshold: f64,           // 21: Moon hand score threshold to flip into moon-passing mode
    pub pass_moon_desperation_shift: f64,   // 22: Threshold reduction when far behind in match score
    pub pass_gift_top_hearts_pen: f64,      // 23: Gen2: Penalty for gifting 2+ top hearts (Q/K/A♥) to same opp!
    pub pass_gift_qs_with_heart_pen: f64,   // 24: Gen2: Penalty for gifting Q♠ + A♥/K♥ together!
    pub pass_void_heart_bonus: f64,         // 25: Gen2: Value of voiding hearts cleanly

    // --- Tactical Mode Detection (26..29) ---
    pub moon_shoot_threshold: f64,          // 26: Score needed during play to commit to shooting the moon
    pub moon_stop_pts_trigger: f64,         // 27: Opponent hand_points triggering full StopMoon defense
    pub moon_stop_early_hearts: f64,        // 28: Hearts-only trigger when opponent has no Q♠ yet

    // --- Play: Lead Weights (29..41) ---
    pub lead_bleed_spades_bonus: f64,       // 29: Bonus for leading spade < Q♠ when Q♠ is still out
    pub lead_high_bleed_spade_scale: f64,   // 30: Preference for higher spade < Q♠ (J♠ over 2♠) when bleeding
    pub lead_rank_penalty: f64,             // 31: General preference to lead lower ranks
    pub lead_void_opp_penalty: f64,         // 32: Penalty per opponent known void in led suit
    pub lead_void_qs_risk_penalty: f64,     // 33: Severe penalty leading into void opp when Q♠ still out
    pub lead_passed_suit_penalty: f64,      // 34: Penalty leading suit where opponent passed us cards
    pub lead_hearts_low_bonus: f64,         // 35: Bonus leading low heart once broken to drain opponents
    pub lead_hearts_high_penalty: f64,      // 36: Penalty leading high heart when not shooting moon
    pub lead_short_suit_exit_bonus: f64,    // 37: Bonus leading low card in a short suit to create void
    pub lead_unseen_lower_penalty: f64,     // 38: Penalty proportional to unseen lower cards
    pub lead_qs_dump_avoid: f64,            // 39: Penalty for leading Q♠ itself when not shooting moon
    pub lead_ak_spade_qs_out_pen: f64,      // 40: Penalty leading A♠/K♠ while Q♠ is still out

    // --- Play: Follow-Suit Weights (41..53) ---
    pub follow_4th_clean_shed: f64,         // 41: Bonus in 4th seat on 0-pt trick for shedding high cards
    pub follow_4th_clean_spade_ak: f64,     // 42: Extra bonus shedding A♠/K♠ for free in 4th seat when Q♠ out
    pub follow_4th_clean_lead_cost: f64,    // 43: Cost of taking the lead on a 4th-seat clean trick
    pub follow_duck_safety_bonus: f64,      // 44: Bonus for playing highest card below current winning rank
    pub follow_duck_high_bonus: f64,        // 45: Preference for higher ducking card (save lows for later!)
    pub follow_win_pts_scale: f64,          // 46: Weight on expected trick points * marginal utility
    pub follow_2nd3rd_ak_qs_pen: f64,       // 47: Huge penalty playing A♠/K♠ in 2nd/3rd seat while Q♠ unseen
    pub follow_2nd3rd_qs_play_pen: f64,     // 48: Penalty playing Q♠ onto spade trick where nobody beat Q♠
    pub follow_qs_dump_on_ak_bonus: f64,    // 49: Huge bonus playing Q♠ onto spade trick headed by K♠/A♠
    pub follow_overtake_low_pref: f64,      // 50: When forced to overtake in 2nd/3rd seat, prefer lower card
    pub follow_overtake_4th_shed: f64,      // 51: When forced to overtake in 4th seat, shed highest card
    pub follow_void_behind_risk: f64,       // 52: Estimated points risk per void actor behind us

    // --- Play: Slough (Off-Suit Discard) Weights (53..64) ---
    pub slough_qs_base: f64,                // 53: Base value of dumping Q♠ when void
    pub slough_ak_spade_qs_out: f64,        // 54: Value of dumping A♠/K♠ when Q♠ is still out
    pub slough_heart_base: f64,             // 55: Base value of dumping a heart
    pub slough_heart_rank_scale: f64,       // 56: Extra value per rank of heart dumped (A♥ > 2♥)
    pub slough_side_rank_scale: f64,        // 57: Value of dumping high side-suit cards (A♦, K♦, etc.)
    pub slough_create_void_bonus: f64,      // 58: Bonus for sloughing the LAST card of a non-heart suit
    pub slough_keep_stopper_pen: f64,       // 59: Penalty for sloughing boss heart while moon possible
    pub slough_boss_heart_to_scorer: f64,   // 60: Gen2: Severe penalty dumping boss heart onto live scorer!
    pub slough_target_utility_scale: f64,   // 61: Multiplier on exact 100-pt match marginal utility
    pub endgame_utility_boost: f64,         // 62: Gen2: Multiplier on marginal utility when max_score >= 78!

    // --- Moon Offense & Defense Weights (63..68) ---
    pub moon_off_win_trick_bonus: f64,      // 63: Bonus for winning tricks / taking points in ShootMoon mode
    pub moon_off_stealth_duck: f64,         // 64: Early-hand preference to duck 0-pt side tricks quietly
    pub moon_def_kill_bonus: f64,           // 65: Massive bonus for taking/painting 1 point to kill moon
    pub moon_def_keep_high_heart: f64,      // 66: Penalty for discarding highest heart onto suspected shooter
    pub moon_def_feed_non_shooter: f64,     // 67: Bonus for sloughing heart onto a fellow defender winning trick

    // --- Gen 5 Precision Asymmetry & Control Weights (68..74) ---
    #[serde(default)]
    pub pass_ak_spade_left_pen: f64,        // 68: Penalty passing A♠/K♠ to Left (acts after you)
    #[serde(default)]
    pub pass_qs_keep_left_bonus: f64,       // 69: Extra comfort keeping guarded Q♠ on Pass-Left
    #[serde(default = "default_trick0_shed")]
    pub trick0_shed_rank_bonus: f64,        // 70: Value of shedding high clubs on Trick 0 (2nd/3rd seat)
    #[serde(default = "default_lead_guaranteed_duck")]
    pub lead_guaranteed_duck_bonus: f64,    // 71: Bonus leading card with 0 unseen lower & >=2 higher
    #[serde(default)]
    pub lead_live_moon_void_pen: f64,       // 72: Penalty leading into a live moon candidate's void suit
    #[serde(default)]
    pub slough_break_hearts_pen: f64,       // 73: Explicit cost of being first to break hearts via slough

    // --- Gen 6 Grandmaster Tactical Features (74..76) ---
    #[serde(default = "default_lead_strip_ak_guard_pen")]
    pub lead_strip_ak_guard_pen: f64,       // 74: Penalty for leading low spade when holding unprotected A♠/K♠
    #[serde(default = "default_lead_flush_void_duck_bonus")]
    pub lead_flush_void_duck_bonus: f64,    // 75: Bonus for leading guaranteed-duck card into an opponent's void (flushes Q♠/hearts!)
}

fn default_trick0_shed() -> f64 {
    0.75
}

fn default_lead_guaranteed_duck() -> f64 {
    3.8
}

fn default_lead_strip_ak_guard_pen() -> f64 {
    -6.5
}

fn default_lead_flush_void_duck_bonus() -> f64 {
    5.0
}

impl Default for HeuristicWeights {
    fn default() -> Self {
        Self::gen6_champion()
    }
}

impl HeuristicWeights {
    /// Original Gen 1 baseline weights (mapped into 74-param struct for exact A/B comparison).
    pub fn gen1_handcrafted() -> Self {
        Self {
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
            pass_void_club: 2.0,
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
            pass_gift_top_hearts_pen: 0.0,
            pass_gift_qs_with_heart_pen: 0.0,
            pass_void_heart_bonus: 0.0,

            moon_shoot_threshold: 16.5,
            moon_stop_pts_trigger: 12.0,
            moon_stop_early_hearts: 5.0,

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

            slough_qs_base: 42.0,
            slough_ak_spade_qs_out: 24.0,
            slough_heart_base: 10.5,
            slough_heart_rank_scale: 1.45,
            slough_side_rank_scale: 1.15,
            slough_create_void_bonus: 6.5,
            slough_keep_stopper_pen: -4.5,
            slough_boss_heart_to_scorer: 0.0,
            slough_target_utility_scale: 1.8,
            endgame_utility_boost: 1.0,

            moon_off_win_trick_bonus: 18.0,
            moon_off_stealth_duck: 3.5,
            moon_def_kill_bonus: 75.0,
            moon_def_keep_high_heart: -40.0,
            moon_def_feed_non_shooter: 65.0,

            pass_ak_spade_left_pen: 0.0,
            pass_qs_keep_left_bonus: 0.0,
            trick0_shed_rank_bonus: 0.75,
            lead_guaranteed_duck_bonus: 3.8,
            lead_live_moon_void_pen: 0.0,
            slough_break_hearts_pen: 0.0,
            lead_strip_ak_guard_pen: 0.0,
            lead_flush_void_duck_bonus: 0.0,
        }
    }

    /// Gen 2 weights incorporating diagnostic-driven structural upgrades.
    pub fn gen2_handcrafted() -> Self {
        let mut w = Self::gen1_handcrafted();
        w.pass_gift_top_hearts_pen = -3.2;
        w.pass_gift_qs_with_heart_pen = -2.5;
        w.pass_void_heart_bonus = 2.0;
        w.pass_keep_ac_trick1_bonus = 2.2;
        w.moon_stop_pts_trigger = 15.0;
        w.moon_stop_early_hearts = 5.0;
        w.slough_keep_stopper_pen = -4.5;
        w.slough_boss_heart_to_scorer = -22.0;
        w.endgame_utility_boost = 1.45;
        w
    }

    /// Gen 5 Champion weights evolved via multi-island Adaptive Step-Doubling Pattern Search
    /// + Block-Wise (1+12) Evolution Strategy over millions of duplicate-deal 100-pt matches
    /// (+69.2 Elo over Gen 2, +303.1 Elo over Greedy at >300,000 hands/sec with zero tree search).
    pub fn gen5_champion() -> Self {
        Self {
            pass_keep_qs_base: -18.713366323018754,
            pass_qs_guard_bonus: -0.5793320396148092,
            pass_qs_safe_threshold: 3.719687022176293,
            pass_qs_left_penalty: -3.1427687700301306,
            pass_qs_right_bonus: 1.9527154126116106,
            pass_keep_as_no_qs: -11.281787390723494,
            pass_keep_ks_no_qs: -11.420964776711251,
            pass_spade_guard_for_ak: 2.66741590942373,
            pass_void_diamond: 9.285814957992944,
            pass_void_spade: 3.064155776525899,
            pass_void_club: 1.846965357183784,
            pass_singleton_side: 4.748692298187262,
            pass_doubleton_side: 1.1925767730221484,
            pass_pass_2c_bonus: 2.405791857511783,
            pass_keep_ac_trick1_bonus: 2.260781917606689,
            pass_high_heart_penalty: -1.7750212968281986,
            pass_low_heart_guard: 1.970784475714186,
            pass_moon_stopper_ah: 2.422877704206684,
            pass_side_high_card_pen: -0.9358779886687174,
            pass_side_short_high_pen: -1.1534033142903946,
            pass_low_card_bonus: 0.7214380261346771,
            pass_moon_threshold: 11.755199023446085,
            pass_moon_desperation_shift: 4.5534477772122335,
            pass_gift_top_hearts_pen: -3.151519595512757,
            pass_gift_qs_with_heart_pen: -2.401415932326313,
            pass_void_heart_bonus: 1.9378105025786394,
            moon_shoot_threshold: 16.593659367000257,
            moon_stop_pts_trigger: 16.333994793557473,
            moon_stop_early_hearts: 5.093636541770893,
            lead_bleed_spades_bonus: 11.816987516874926,
            lead_high_bleed_spade_scale: 0.7124162837392873,
            lead_rank_penalty: -0.9249889301708476,
            lead_void_opp_penalty: -4.600429404810621,
            lead_void_qs_risk_penalty: -11.71900168104382,
            lead_passed_suit_penalty: -5.43422282392193,
            lead_hearts_low_bonus: 3.158085326133365,
            lead_hearts_high_penalty: -2.3685639946000236,
            lead_short_suit_exit_bonus: 2.2581800846381457,
            lead_unseen_lower_penalty: -1.1606110589251926,
            lead_qs_dump_avoid: -24.838766188871737,
            lead_ak_spade_qs_out_pen: -18.1380749789029,
            follow_4th_clean_shed: 2.2816694185806754,
            follow_4th_clean_spade_ak: 10.515433672895284,
            follow_4th_clean_lead_cost: -2.1857260022137446,
            follow_duck_safety_bonus: 8.6890318515062,
            follow_duck_high_bonus: 1.1424958239795586,
            follow_win_pts_scale: 1.7525696548049874,
            follow_2nd3rd_ak_qs_pen: -29.939647942823168,
            follow_2nd3rd_qs_play_pen: -33.23830270968956,
            follow_qs_dump_on_ak_bonus: 44.04892526261399,
            follow_overtake_low_pref: 0.09447808270734082,
            follow_overtake_4th_shed: 1.0840739523767642,
            follow_void_behind_risk: 2.7600132365885477,
            slough_qs_base: 42.015364709620584,
            slough_ak_spade_qs_out: 24.09972150521127,
            slough_heart_base: 10.57201925453185,
            slough_heart_rank_scale: 1.5453466285502149,
            slough_side_rank_scale: 1.1344243265397638,
            slough_create_void_bonus: 6.311610082800968,
            slough_keep_stopper_pen: -4.397183099232679,
            slough_boss_heart_to_scorer: -21.535030128389064,
            slough_target_utility_scale: 1.815575673460236,
            endgame_utility_boost: 1.478561973865323,
            moon_off_win_trick_bonus: 17.90308559479685,
            moon_off_stealth_duck: 3.454565341449328,
            moon_def_kill_bonus: 74.40277321412867,
            moon_def_keep_high_heart: -39.94120505563703,
            moon_def_feed_non_shooter: 64.57826824722426,
            pass_ak_spade_left_pen: 0.0,
            pass_qs_keep_left_bonus: 0.0,
            trick0_shed_rank_bonus: 1.375,
            lead_guaranteed_duck_bonus: 3.8,
            lead_live_moon_void_pen: 0.0,
            slough_break_hearts_pen: 0.0,
            lead_strip_ak_guard_pen: 0.0,
            lead_flush_void_duck_bonus: 0.0,
        }
    }

    /// Gen 6 Champion weights evolved via 3-island Mixed-League Self-Play + Cross-Breeding
    /// with Guard-Aware Spade Bleed and Guaranteed-Duck Void Flush (+326.1 Elo over Greedy,
    /// +81.7 Elo over Gen 2, +19.4 Elo over Gen 5 on 12,000 unseen duplicate matches!).
    pub fn gen6_champion() -> Self {
        Self {
            pass_keep_qs_base: -18.130913233221225,
            pass_qs_guard_bonus: -1.5247548774058242,
            pass_qs_safe_threshold: 3.7138098691769894,
            pass_qs_left_penalty: -4.058172906105539,
            pass_qs_right_bonus: 2.486947597042527,
            pass_keep_as_no_qs: -11.546118258734804,
            pass_keep_ks_no_qs: -12.022196655973044,
            pass_spade_guard_for_ak: 2.55858494909811,
            pass_void_diamond: 8.997611454233883,
            pass_void_spade: 1.636616224314799,
            pass_void_club: 1.9874189209668496,
            pass_singleton_side: 4.748692298187262,
            pass_doubleton_side: 1.1925767730221484,
            pass_pass_2c_bonus: 2.5480882229532567,
            pass_keep_ac_trick1_bonus: 1.089349671758592,
            pass_high_heart_penalty: -1.6299884918234144,
            pass_low_heart_guard: 1.9271788509238563,
            pass_moon_stopper_ah: 2.590923881923088,
            pass_side_high_card_pen: -0.9314349031200484,
            pass_side_short_high_pen: -1.3136946391020128,
            pass_low_card_bonus: 1.7214380261346771,
            pass_moon_threshold: 10.737606596479573,
            pass_moon_desperation_shift: 4.605626796503368,
            pass_gift_top_hearts_pen: -3.826542004387965,
            pass_gift_qs_with_heart_pen: -2.3116533481972388,
            pass_void_heart_bonus: 2.0054333364083266,
            moon_shoot_threshold: 16.593659367000257,
            moon_stop_pts_trigger: 20.0,
            moon_stop_early_hearts: 5.9244344417716555,
            lead_bleed_spades_bonus: 11.318466094903048,
            lead_high_bleed_spade_scale: 0.9313563393721714,
            lead_rank_penalty: -0.550898994667478,
            lead_void_opp_penalty: -6.6302105978595485,
            lead_void_qs_risk_penalty: -11.89400127363406,
            lead_passed_suit_penalty: -4.734285615990074,
            lead_hearts_low_bonus: 2.579899520420014,
            lead_hearts_high_penalty: -2.2288279705101597,
            lead_short_suit_exit_bonus: 2.913325760515858,
            lead_unseen_lower_penalty: 0.45260357913139204,
            lead_qs_dump_avoid: -26.922876900185507,
            lead_ak_spade_qs_out_pen: -15.268901657732588,
            follow_4th_clean_shed: 2.2816694185806754,
            follow_4th_clean_spade_ak: 10.515433672895284,
            follow_4th_clean_lead_cost: -1.9268834354998017,
            follow_duck_safety_bonus: 8.911602486072283,
            follow_duck_high_bonus: 1.0174958239795586,
            follow_win_pts_scale: 1.1114964954479611,
            follow_2nd3rd_ak_qs_pen: -29.93724498243966,
            follow_2nd3rd_qs_play_pen: -33.56169652113222,
            follow_qs_dump_on_ak_bonus: 44.04892526261399,
            follow_overtake_low_pref: 0.09447808270734082,
            follow_overtake_4th_shed: 1.0840739523767642,
            follow_void_behind_risk: 2.323594642095734,
            slough_qs_base: 41.66067114639359,
            slough_ak_spade_qs_out: 24.09972150521127,
            slough_heart_base: 15.82201925453185,
            slough_heart_rank_scale: 1.419826767072334,
            slough_side_rank_scale: 1.503772059044674,
            slough_create_void_bonus: 6.101671207753041,
            slough_keep_stopper_pen: -4.650435832637567,
            slough_boss_heart_to_scorer: -18.002327250673094,
            slough_target_utility_scale: 1.4370389601179436,
            endgame_utility_boost: 1.1532211351540047,
            moon_off_win_trick_bonus: 16.300059587705107,
            moon_off_stealth_duck: 2.4719395179556733,
            moon_def_kill_bonus: 78.40576283007988,
            moon_def_keep_high_heart: -35.3279376151455,
            moon_def_feed_non_shooter: 65.89005975090686,
            pass_ak_spade_left_pen: 0.0,
            pass_qs_keep_left_bonus: 0.0,
            trick0_shed_rank_bonus: 1.819210123766738,
            lead_guaranteed_duck_bonus: 1.2400079519071832,
            lead_live_moon_void_pen: 0.8843338932107494,
            slough_break_hearts_pen: 1.7182561841987418,
            lead_strip_ak_guard_pen: -7.265428362664377,
            lead_flush_void_duck_bonus: 5.0,
        }
    }

    pub const NUM_PARAMS: usize = 76;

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
            self.pass_gift_top_hearts_pen,
            self.pass_gift_qs_with_heart_pen,
            self.pass_void_heart_bonus,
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
            self.slough_boss_heart_to_scorer,
            self.slough_target_utility_scale,
            self.endgame_utility_boost,
            self.moon_off_win_trick_bonus,
            self.moon_off_stealth_duck,
            self.moon_def_kill_bonus,
            self.moon_def_keep_high_heart,
            self.moon_def_feed_non_shooter,
            self.pass_ak_spade_left_pen,
            self.pass_qs_keep_left_bonus,
            self.trick0_shed_rank_bonus,
            self.lead_guaranteed_duck_bonus,
            self.lead_live_moon_void_pen,
            self.slough_break_hearts_pen,
            self.lead_strip_ak_guard_pen,
            self.lead_flush_void_duck_bonus,
        ]
    }

    pub fn from_vec(v: &[f64]) -> Self {
        assert!(v.len() >= Self::NUM_PARAMS, "Expected {} weights, got {}", Self::NUM_PARAMS, v.len());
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
            pass_moon_threshold: v[21].clamp(7.5, 32.0),
            pass_moon_desperation_shift: v[22].clamp(0.0, 12.0),
            pass_gift_top_hearts_pen: v[23],
            pass_gift_qs_with_heart_pen: v[24],
            pass_void_heart_bonus: v[25],
            moon_shoot_threshold: v[26].clamp(9.0, 32.0),
            moon_stop_pts_trigger: v[27].clamp(4.0, 20.0),
            moon_stop_early_hearts: v[28].clamp(2.0, 9.0),
            lead_bleed_spades_bonus: v[29],
            lead_high_bleed_spade_scale: v[30],
            lead_rank_penalty: v[31],
            lead_void_opp_penalty: v[32],
            lead_void_qs_risk_penalty: v[33],
            lead_passed_suit_penalty: v[34],
            lead_hearts_low_bonus: v[35],
            lead_hearts_high_penalty: v[36],
            lead_short_suit_exit_bonus: v[37],
            lead_unseen_lower_penalty: v[38],
            lead_qs_dump_avoid: v[39],
            lead_ak_spade_qs_out_pen: v[40],
            follow_4th_clean_shed: v[41],
            follow_4th_clean_spade_ak: v[42],
            follow_4th_clean_lead_cost: v[43],
            follow_duck_safety_bonus: v[44],
            follow_duck_high_bonus: v[45],
            follow_win_pts_scale: v[46],
            follow_2nd3rd_ak_qs_pen: v[47],
            follow_2nd3rd_qs_play_pen: v[48],
            follow_qs_dump_on_ak_bonus: v[49],
            follow_overtake_low_pref: v[50],
            follow_overtake_4th_shed: v[51],
            follow_void_behind_risk: v[52],
            slough_qs_base: v[53],
            slough_ak_spade_qs_out: v[54],
            slough_heart_base: v[55],
            slough_heart_rank_scale: v[56],
            slough_side_rank_scale: v[57],
            slough_create_void_bonus: v[58],
            slough_keep_stopper_pen: v[59],
            slough_boss_heart_to_scorer: v[60],
            slough_target_utility_scale: v[61],
            endgame_utility_boost: v[62].clamp(0.5, 6.0),
            moon_off_win_trick_bonus: v[63],
            moon_off_stealth_duck: v[64],
            moon_def_kill_bonus: v[65],
            moon_def_keep_high_heart: v[66],
            moon_def_feed_non_shooter: v[67],
            pass_ak_spade_left_pen: v[68],
            pass_qs_keep_left_bonus: v[69],
            trick0_shed_rank_bonus: v[70],
            lead_guaranteed_duck_bonus: v[71],
            lead_live_moon_void_pen: v[72],
            slough_break_hearts_pen: v[73],
            lead_strip_ak_guard_pen: v[74],
            lead_flush_void_duck_bonus: v[75],
        }
    }

    pub fn param_scales() -> Vec<f64> {
        let base = Self::gen2_handcrafted().to_vec();
        let mut s: Vec<f64> = base
            .into_iter()
            .map(|x| (x.abs() * 0.25).max(0.5))
            .collect();
        // Give meaningful step scales to Gen 5 & Gen 6 parameters
        s[68] = 1.5; // pass_ak_spade_left_pen
        s[69] = 1.5; // pass_qs_keep_left_bonus
        s[70] = 0.5; // trick0_shed_rank_bonus
        s[71] = 1.2; // lead_guaranteed_duck_bonus
        s[72] = 4.0; // lead_live_moon_void_pen
        s[73] = 1.5; // slough_break_hearts_pen
        s[74] = 3.0; // lead_strip_ak_guard_pen
        s[75] = 2.5; // lead_flush_void_duck_bonus
        s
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

    pub fn gen2() -> Self {
        Self::new("heuristic-gen2", HeuristicWeights::gen2_handcrafted())
    }

    pub fn gen5() -> Self {
        Self::new("heuristic-gen5", HeuristicWeights::gen5_champion())
    }

    #[inline]
    fn desperation(seat: usize, match_scores: [u16; 4], target_score: u16) -> f64 {
        let my = match_scores[seat] as f64;
        let min_s = *match_scores.iter().min().unwrap() as f64;
        let max_s = *match_scores.iter().max().unwrap() as f64;
        let behind = (my - min_s).max(0.0);
        let urgency = ((max_s / target_score as f64) - 0.55).max(0.0) / 0.45;
        ((behind / 35.0) * urgency).clamp(0.0, 1.0)
    }

    #[inline]
    fn is_protecting_lead(seat: usize, match_scores: [u16; 4], target_score: u16) -> bool {
        let my = match_scores[seat];
        let min_s = *match_scores.iter().min().unwrap();
        let max_s = *match_scores.iter().max().unwrap();
        my == min_s && max_s >= (target_score * 65 / 100)
    }

    /// Endgame urgency multiplier: ramps smoothly when anyone is within 24 points of `target_score`.
    #[inline]
    fn endgame_mult(&self, view: &PlayerView) -> f64 {
        let mut max_live = 0u16;
        for i in 0..4 {
            let s = view.match_scores[i] + view.hand_points[i] as u16;
            if s > max_live {
                max_live = s;
            }
        }
        let thresh = view.target_score.saturating_sub(24);
        if max_live >= thresh {
            let frac = ((max_live - thresh) as f64 / 24.0).clamp(0.0, 1.0);
            1.0 + frac * (self.w.endgame_utility_boost - 1.0)
        } else {
            1.0
        }
    }

    #[inline]
    fn moon_hand_potential(hand: CardSet) -> f64 {
        let mut score = 0.0f64;

        let h_bits = hand.suit_bits(Suit::Hearts);
        let h_len = h_bits.count_ones() as f64;
        let mut top3_hearts = 0u32;
        if (h_bits & (1 << 12)) != 0 {
            score += 4.3;
            top3_hearts += 1;
        }
        if (h_bits & (1 << 11)) != 0 {
            score += 3.3;
            top3_hearts += 1;
        }
        if (h_bits & (1 << 10)) != 0 {
            score += 2.4;
            top3_hearts += 1;
        }
        if (h_bits & (1 << 9)) != 0 {
            score += 1.5;
        }
        if (h_bits & (1 << 8)) != 0 {
            score += 0.8;
        }
        if h_len >= 5.0 {
            score += (h_len - 4.0) * 1.4;
        }
        if top3_hearts == 0 {
            score -= 6.5;
        } else if top3_hearts == 1 && h_len <= 4.0 {
            score -= 2.5;
        }

        let s_bits = hand.suit_bits(Suit::Spades);
        if (s_bits & (1 << 12)) != 0 {
            score += 2.4;
        }
        if (s_bits & (1 << 11)) != 0 {
            score += 1.9;
        }
        if (s_bits & (1 << 10)) != 0 {
            score += 1.7;
        }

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
            let low_count = (bits & 0x007F).count_ones() as f64;
            if len <= 3 && low_count > 0.0 {
                score -= low_count * 1.25;
            }
        }
        if max_side_len >= 5 {
            score += (max_side_len - 4) as f64 * 1.3;
        }

        score
    }

    /// Compute separate `(defensive_score, moon_score, moon_potential)` for a candidate 3-card pass.
    /// Used by `GrandmasterBot`'s stratified MC-Passer so moon passes never crowd out defensive passes.
    pub fn evaluate_pass_components(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [u16; 4],
        target_score: u16,
    ) -> (f64, f64, f64) {
        let w = &self.w;
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);

        // 1. Pure moon-pass score
        let moon_pot = Self::moon_hand_potential(kept);
        let mut m_score = moon_pot * 3.0;
        for c in passed.iter() {
            if c.is_heart() && c.rank_u8() >= 9 {
                m_score -= 11.0;
            }
            if c.is_queen_spades() || c == Card::ACE_SPADES || c == Card::KING_SPADES {
                m_score -= 8.5;
            }
            if !c.is_heart() && c.rank_u8() <= 7 {
                m_score += (8 - c.rank_u8()) as f64 * 0.95;
            }
        }
        for suit in [Suit::Clubs, Suit::Diamonds] {
            if kept.suit_len(suit) == 0 {
                m_score += 2.6;
            }
        }

        // 2. Pure defensive pass score
        let def_score = self.evaluate_defensive_pass(
            kept,
            passed,
            pass_dir,
            desp,
            protecting,
            w,
        );

        (def_score, m_score, moon_pot)
    }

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
        let moon_pot = Self::moon_hand_potential(kept);
        let moon_thresh = w.pass_moon_threshold - desp * w.pass_moon_desperation_shift;
        if moon_pot >= moon_thresh && !protecting {
            let mut m_score = moon_pot * 3.0;
            for c in passed.iter() {
                if c.is_heart() && c.rank_u8() >= 9 {
                    m_score -= 11.0;
                }
                if c.is_queen_spades() || c == Card::ACE_SPADES || c == Card::KING_SPADES {
                    m_score -= 8.5;
                }
                if !c.is_heart() && c.rank_u8() <= 7 {
                    m_score += (8 - c.rank_u8()) as f64 * 0.95;
                }
            }
            for suit in [Suit::Clubs, Suit::Diamonds] {
                if kept.suit_len(suit) == 0 {
                    m_score += 2.6;
                }
            }
            return (m_score + 100.0, true);
        }

        let def_score = self.evaluate_defensive_pass(kept, passed, pass_dir, desp, protecting, w);
        (def_score, false)
    }

    #[inline]
    fn evaluate_defensive_pass(
        &self,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        desp: f64,
        protecting: bool,
        w: &HeuristicWeights,
    ) -> f64 {
        let mut score = 0.0f64;

        // 1. Spade structure
        let s_bits = kept.suit_bits(Suit::Spades);
        let low_spades = (s_bits & ((1u16 << 10) - 1)).count_ones() as f64;
        let has_qs = (s_bits & (1 << 10)) != 0;
        let has_ks = (s_bits & (1 << 11)) != 0;
        let has_as = (s_bits & (1 << 12)) != 0;

        if has_qs {
            let guard_delta = low_spades - w.pass_qs_safe_threshold;
            score += w.pass_keep_qs_base + low_spades * w.pass_qs_guard_bonus;
            if guard_delta >= 0.0 {
                score += guard_delta * 2.0;
            }
            if pass_dir == PassDirection::Left && low_spades >= 2.0 {
                score += w.pass_qs_keep_left_bonus;
            }
            if desp > 0.25 && low_spades >= 3.0 {
                score += desp * 4.5;
            }
        } else {
            if passed.has_qs() {
                match pass_dir {
                    PassDirection::Left => score += w.pass_qs_left_penalty,
                    PassDirection::Right => score += w.pass_qs_right_bonus,
                    _ => {}
                }
            }
            if pass_dir == PassDirection::Left {
                if passed.contains(Card::ACE_SPADES) {
                    score += w.pass_ak_spade_left_pen;
                }
                if passed.contains(Card::KING_SPADES) {
                    score += w.pass_ak_spade_left_pen * 0.8;
                }
            }
            if has_as {
                let effective = (w.pass_keep_as_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                score += effective;
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 4.2;
                }
            }
            if has_ks {
                let effective = (w.pass_keep_ks_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                score += effective;
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 3.2;
                }
            }
        }

        if s_bits == 0 {
            score += w.pass_void_spade;
        }

        // 2. Side suits (Clubs & Diamonds)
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

        if passed.contains(Card::TWO_CLUBS) {
            score += w.pass_pass_2c_bonus;
        }
        // Only reward keeping A♣ if we have a safe Trick-1 lead (low spade < Q♠ or low diamond)!
        if kept.contains(Card::ACE_CLUBS) {
            let has_safe_t1 = low_spades >= 1.0 && !has_qs && !has_as && !has_ks;
            let mult = if has_safe_t1 { 1.3 } else { 0.45 };
            score += w.pass_keep_ac_trick1_bonus * mult;
        }

        for suit in [Suit::Clubs, Suit::Diamonds] {
            let len = kept.suit_len(suit);
            for c in kept.suit_mask(suit).iter() {
                let r = c.rank_u8();
                if r >= 8 {
                    let above = (r - 7) as f64;
                    let ac_discount = if c == Card::ACE_CLUBS { 0.55 } else { 1.0 };
                    score += above * w.pass_side_high_card_pen * ac_discount;
                    if len <= 3 {
                        score += above * w.pass_side_short_high_pen * ac_discount;
                    }
                } else if r <= 3 {
                    score += (4 - r) as f64 * w.pass_low_card_bonus;
                }
            }
        }

        // 3. Hearts structure
        let h_bits = kept.suit_bits(Suit::Hearts);
        if h_bits == 0 {
            score += w.pass_void_heart_bonus;
        } else {
            let low_hearts = (h_bits & 0x001F).count_ones() as f64;
            let mut high_heart_danger = 0.0f64;
            for c in kept.suit_mask(Suit::Hearts).iter() {
                let r = c.rank_u8();
                if r >= 5 {
                    high_heart_danger += (r - 4) as f64;
                }
            }
            let net_heart_danger = (high_heart_danger - low_hearts * w.pass_low_heart_guard).max(0.0);
            score += net_heart_danger * w.pass_high_heart_penalty;
        }

        if kept.contains(Card::ACE_HEARTS) {
            let stopper_mult = if protecting { 2.5 } else { 1.0 };
            score += w.pass_moon_stopper_ah * stopper_mult;
        }

        // 4. Gen2 Anti-Moon-Gift passing checks!
        // Never pass 2+ top hearts (Q♥/K♥/A♥) together to one opponent!
        let passed_h = passed.suit_bits(Suit::Hearts);
        let passed_akq_h = (passed_h >> 10).count_ones();
        let passed_akqj_h = (passed_h >> 9).count_ones();
        if passed_akq_h >= 2 {
            score += w.pass_gift_top_hearts_pen * (passed_akq_h as f64 - 1.0);
        } else if passed_akqj_h >= 2 {
            score += w.pass_gift_top_hearts_pen * 0.5;
        }
        // Never gift Q♠ + A♥/K♥ moon starter kit together!
        if passed.has_qs() && (passed_h & ((1 << 12) | (1 << 11))) != 0 {
            score += w.pass_gift_qs_with_heart_pen;
        }

        let mut passed_low_cnt = 0;
        for c in passed.iter() {
            if c.rank_u8() <= 3 {
                passed_low_cnt += 1;
            }
        }
        if passed_low_cnt == 3 {
            score -= 1.8;
        }

        score
    }

    pub fn detect_mode(&self, view: &PlayerView) -> PlayMode {
        let w = &self.w;
        let my = view.seat;

        // 1. Precision momentum-aware StopMoon check (zero false-positive panic!)
        if let Some(candidate) = view.live_moon_candidate() {
            if candidate != my {
                let pts = view.hand_points[candidate] as f64;
                let has_qs_taken = pts >= 13.0;
                let hearts_taken = if has_qs_taken { pts - 13.0 } else { pts };

                let h_len = view.history_len as usize;
                let won_last_two = h_len >= 2
                    && view.history[h_len - 1].winner as usize == candidate
                    && view.history[h_len - 2].winner as usize == candidate;

                let protecting = Self::is_protecting_lead(my, view.match_scores, view.target_score);
                let trigger = if protecting {
                    (w.moon_stop_pts_trigger - 2.0).max(10.0)
                } else {
                    w.moon_stop_pts_trigger
                };

                let low_pass_tell = view.received_from == Some(candidate)
                    && !view.received.is_empty()
                    && view.received.iter().all(|c| c.rank_u8() <= 5);

                if pts >= trigger
                    || hearts_taken >= w.moon_stop_early_hearts
                    || (won_last_two && (hearts_taken >= 3.0 || (has_qs_taken && hearts_taken >= 1.0)))
                    || (low_pass_tell && won_last_two && pts >= 2.0)
                {
                    return PlayMode::StopMoon(candidate);
                }
            }
        }

        // 2. Disciplined ShootMoon check (only when NO opponent has ANY points!)
        let opp_has_pts = (0..4).any(|s| s != my && view.hand_points[s] > 0);
        if !opp_has_pts {
            let my_pts = view.hand_points[my];
            let rem_pts = view.remaining_points_in_deck();
            if rem_pts == 0 {
                return PlayMode::Normal;
            }
            // If we already hold >= 18 pts and nobody else scored, COMMIT!
            if my_pts >= 18 {
                return PlayMode::ShootMoon;
            }
            // Early moon gate: require genuine top-heart authority if my_pts < 14
            let unseen_h = view.unseen_hearts();
            let my_h = view.hand.suit_mask(Suit::Hearts);
            let unseen_higher_than_my_best = match my_h.highest_in_suit(Suit::Hearts) {
                Some(hi) => unseen_h.count_above(Suit::Hearts, hi.rank_u8()),
                None => unseen_h.len(),
            };
            if my_pts < 13 && unseen_higher_than_my_best >= 2 {
                return PlayMode::Normal;
            }

            let mut m_score = Self::moon_hand_potential(view.hand) + (my_pts as f64) * 0.9;
            if unseen_higher_than_my_best == 0 && !my_h.is_empty() {
                m_score += 3.0;
            }
            let desp = Self::desperation(my, view.match_scores, view.target_score);
            let thresh = w.moon_shoot_threshold - desp * 4.2;
            if m_score >= thresh {
                return PlayMode::ShootMoon;
            }
        }

        PlayMode::Normal
    }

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

        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if unseen_higher == 0.0 {
                s += w.moon_off_win_trick_bonus + rank * 0.4;
                if suit == Suit::Hearts {
                    s += 6.5;
                } else if suit == Suit::Spades && view.qs_still_out() && card.rank_u8() >= 11 {
                    s += 8.5;
                } else if view.hand.suit_len(suit) >= 3 {
                    s += 4.5;
                }
            } else {
                s += w.moon_off_stealth_duck - rank * 0.8;
                if suit == Suit::Hearts {
                    s -= 14.0;
                }
                if suit == Suit::Spades && view.qs_still_out() && !view.hand.has_qs() {
                    // Never lead a non-boss spade while Q♠ is unseen elsewhere during a moon shot!
                    s -= 28.0;
                }
            }
            return (s, "moon-lead");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            if suit == Suit::Hearts {
                // If we hold the boss heart, leading it IMMEDIATELY takes 1 point & kills the moon!
                if unseen_higher == 0.0 {
                    s += w.moon_def_kill_bonus + 20.0;
                } else if !view.is_void(shooter, Suit::Hearts) {
                    s += w.moon_def_kill_bonus * 0.55 + rank * 2.5;
                } else {
                    s += 10.0 - rank;
                }
            } else if !view.is_void(shooter, suit) {
                if unseen_higher > 0.0 {
                    s += 14.0 - rank * 0.7;
                } else {
                    s += 5.0 - rank * 0.3;
                }
            } else {
                // Avoid leading into shooter's void!
                s -= 24.0;
            }
            return (s, "stop-moon-lead");
        }

        // --- Normal / Score-Aware Endgame Lead ---
        let mut score = 0.0f64;
        let mut tag = "safe-lead";

        if suit == Suit::Spades && view.qs_still_out() {
            if card.rank_u8() < 10 {
                let qs_holder_void = view
                    .known_qs_holder()
                    .map(|h| view.is_void(h, Suit::Spades))
                    .unwrap_or(false);
                if !qs_holder_void {
                    let has_as = view.hand.contains(Card::ACE_SPADES);
                    let has_ks = view.hand.contains(Card::KING_SPADES);
                    let ak_cnt = (has_as as u32) + (has_ks as u32);
                    if ak_cnt == 0 {
                        score += w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale;
                        tag = "bleed-spades";
                    } else if w.lead_strip_ak_guard_pen != 0.0 {
                        // Guard-aware spade bleed: NEVER strip our last guard(s) for A♠/K♠!
                        let low_spades =
                            (view.hand.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
                        if low_spades <= ak_cnt {
                            score += w.lead_strip_ak_guard_pen;
                            tag = "preserve-ak-guard";
                        } else if low_spades == ak_cnt + 1 {
                            score += (w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale)
                                * 0.45
                                - 2.5;
                            tag = "cautious-bleed-spades";
                        } else {
                            score += w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale - 3.0;
                            tag = "guarded-bleed-spades";
                        }
                    } else {
                        score += w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale - 4.5;
                        tag = "bleed-spades";
                    }
                }
            } else {
                score += w.lead_ak_spade_qs_out_pen;
                tag = "ak-spade-risk";
            }
        } else if card.is_queen_spades() {
            score += w.lead_qs_dump_avoid;
            tag = "avoid-lead-qs";
        }

        score += rank * w.lead_rank_penalty;
        score += unseen_lower * w.lead_unseen_lower_penalty;

        if unseen_suit.is_empty() {
            score -= 15.0;
            if view.qs_still_out() {
                score -= 20.0;
            }
        }

        let mut qs_void_threat = false;
        if void_opps > 0 && view.qs_still_out() {
            for s in 0..4 {
                if s != view.seat && view.is_void(s, suit) && !view.is_void(s, Suit::Spades) {
                    if view.known_qs_holder().map(|h| h == s).unwrap_or(true) {
                        qs_void_threat = true;
                    }
                }
            }
        }

        let live_moon_risk = view
            .live_moon_candidate()
            .map(|c| c != view.seat && view.hand_points[c] >= 5)
            .unwrap_or(false);

        // Guaranteed-Duck Void Flush: if unseen_lower == 0 && unseen_higher >= 1, WE CANNOT WIN THIS TRICK!
        // Leading into an opponent's void forces them to dump Q♠ or hearts onto ANOTHER opponent for free!
        let guaranteed_duck = unseen_lower == 0.0 && unseen_higher >= 1.0;
        if guaranteed_duck && void_opps > 0 && w.lead_flush_void_duck_bonus != 0.0 && !live_moon_risk
        {
            if qs_void_threat {
                score += w.lead_flush_void_duck_bonus;
                tag = "flush-qs-void";
            } else if view.hearts_broken {
                score += w.lead_flush_void_duck_bonus * 0.45;
                tag = "flush-hearts-void";
            }
        } else {
            score += (void_opps as f64) * w.lead_void_opp_penalty;
            if qs_void_threat {
                score += w.lead_void_qs_risk_penalty;
            }
        }

        // Early moon-prevention: avoid leading into a live moon candidate's void suit!
        if let Some(cand) = view.live_moon_candidate() {
            if cand != view.seat && view.hand_points[cand] >= 5 && view.is_void(cand, suit) {
                score += w.lead_live_moon_void_pen;
            }
        }

        if view.received.suit_len(suit) >= 2 && view.trick_idx <= 6 {
            score += w.lead_passed_suit_penalty;
        }

        if suit == Suit::Hearts {
            if rank <= 4.0 && unseen_higher >= 2.0 {
                score += w.lead_hearts_low_bonus;
                tag = "drain-hearts";
            } else {
                score += (rank - 3.0).max(0.0) * w.lead_hearts_high_penalty;
                tag = "risky-heart-lead";
            }
        }

        if suit != Suit::Hearts && view.hand.suit_len(suit) == 1 && rank <= 5.0 && void_opps == 0 {
            score += w.lead_short_suit_exit_bonus;
        }

        if unseen_higher >= 2.0 && unseen_lower == 0.0 {
            score += w.lead_guaranteed_duck_bonus;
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
        let eg_mult = self.endgame_mult(view);
        let (cur_winner, best_rank, trick_pts) = view.current_trick_status().unwrap();
        let rank = card.rank_u8();
        let beats_current = rank > best_rank;
        let is_4th = view.trick_len == 3;
        let (behind, n_behind) = view.remaining_actors_in_trick();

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

        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if is_4th {
                if beats_current {
                    if trick_pts > 0 || card.is_penalty() {
                        s += w.moon_off_win_trick_bonus * 2.0 + (trick_pts as f64) * 3.0;
                        s -= (rank as f64) * 0.25;
                    } else {
                        s += if view.trick_idx <= 3 {
                            w.moon_off_stealth_duck
                        } else {
                            w.moon_off_win_trick_bonus * 0.8
                        };
                    }
                } else if trick_pts > 0 {
                    s -= 55.0;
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
                s -= 40.0;
            } else {
                s -= (rank as f64) * 0.5;
            }
            return (s, "moon-follow");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let trick_has_pts = trick_pts > 0 || card.is_penalty();
            if is_4th {
                if trick_has_pts {
                    if cur_winner == shooter {
                        if beats_current {
                            s += w.moon_def_kill_bonus - (rank as f64) * 0.2;
                        } else {
                            // Keep highest heart stopper if we can't overtake!
                            s -= (rank as f64) * 2.2;
                        }
                    } else if !beats_current {
                        // Fellow defender wins a point trick -> MOON DEAD!
                        s += w.moon_def_kill_bonus + (rank as f64) * 0.4;
                    } else {
                        s += w.moon_def_kill_bonus * 0.7;
                    }
                } else if cur_winner == shooter && beats_current {
                    s += 22.0 + (rank as f64) * 0.3;
                } else if !beats_current {
                    s += 8.0 + (rank as f64) * 0.3;
                }
            } else if trick_has_pts && beats_current {
                s += w.moon_def_kill_bonus * 0.75 + (rank as f64) * 1.4;
            } else if !beats_current && cur_winner != shooter {
                s += 12.0;
            } else if beats_current && cur_winner == shooter {
                s += 18.0 + (rank as f64) * 0.5;
            }
            return (s, "stop-moon-follow");
        }

        // --- Normal / Score-Aware Endgame Follow ---
        let mut score = 0.0f64;
        let mut tag = "follow";
        let pts_scale = w.follow_win_pts_scale * eg_mult;

        if card.is_queen_spades() {
            if best_rank > 10 {
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    13,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                score += w.follow_qs_dump_on_ak_bonus + util_delta * w.slough_target_utility_scale * eg_mult;
                return (score, "dump-qs-on-ak");
            } else if !is_4th {
                score += w.follow_2nd3rd_qs_play_pen;
                if unseen.contains(Card::ACE_SPADES) || unseen.contains(Card::KING_SPADES) {
                    score += 8.0;
                }
                return (score, "risky-qs-follow");
            }
        }

        if is_4th {
            let total_pts = trick_pts + card.points();
            if beats_current {
                if total_pts == 0 {
                    score += (rank as f64) * w.follow_4th_clean_shed + w.follow_4th_clean_lead_cost;
                    if lead_suit == Suit::Spades && view.qs_still_out() && rank >= 11 {
                        score += w.follow_4th_clean_spade_ak;
                        tag = "free-shed-ak-spade";
                    } else if view.trick_idx == 0 && card == Card::ACE_CLUBS {
                        // Only bonus taking Trick 0 if we have a safe Trick-1 lead!
                        let has_safe_lead = view.qs_still_out()
                            && view.hand.suit_bits(Suit::Spades) & ((1u16 << 10) - 1) != 0
                            && !view.hand.contains(Card::ACE_SPADES)
                            && !view.hand.contains(Card::KING_SPADES);
                        score += if has_safe_lead { 2.5 } else { -1.5 };
                        tag = "win-trick1-ac";
                    } else {
                        tag = "4th-clean-shed";
                    }
                } else {
                    let util_delta = marginal_point_value(
                        view.seat,
                        view.seat,
                        total_pts,
                        view.match_scores,
                        view.hand_points,
                        view.target_score,
                    ) as f64;
                    score += util_delta * pts_scale;
                    if !card.is_queen_spades() {
                        score += (rank as f64) * w.follow_overtake_4th_shed;
                    } else {
                        score -= 45.0;
                    }
                    tag = "4th-forced-take";
                }
            } else {
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    total_pts,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                // Endgame bust-guard: if letting cur_winner take these points severely hurts our match win prob
                // (e.g. pushes 4th place over 100 while we trail 1st), do NOT blindly award duck safety bonus!
                let duck_bonus = if util_delta < -6.0 {
                    0.0
                } else {
                    w.follow_duck_safety_bonus
                };
                score += duck_bonus
                    + (rank as f64) * w.follow_duck_high_bonus
                    + util_delta * pts_scale;
                tag = "4th-duck";
            }
            return (score, tag);
        }

        // --- 2nd or 3rd Seat ---
        let win_prob = if !beats_current {
            0.0f64
        } else if non_void_behind == 0 || unseen_higher == 0 {
            1.0f64
        } else {
            let total_unseen_suit = unseen.suit_len(lead_suit).max(1) as f64;
            let p_below = (1.0 - (unseen_higher as f64 / total_unseen_suit)).clamp(0.0, 1.0);
            p_below.powi(non_void_behind as i32)
        };

        let mut exp_pts = (trick_pts + card.points()) as f64;
        if view.trick_idx > 0 {
            if lead_suit == Suit::Hearts {
                exp_pts += non_void_behind as f64;
            }
            if lead_suit == Suit::Spades && view.qs_still_out() && qs_behind_risk {
                if rank >= 11 {
                    score += w.follow_2nd3rd_ak_qs_pen;
                    exp_pts += 11.5;
                    tag = "avoid-ak-into-qs";
                } else if best_rank >= 11 {
                    score += 6.5;
                }
            }
            if void_behind > 0 {
                exp_pts += (void_behind as f64) * w.follow_void_behind_risk;
                if qs_behind_risk {
                    for i in 0..n_behind {
                        let s = behind[i];
                        if view.is_void(s, lead_suit) && !view.is_void(s, Suit::Spades) {
                            if view.known_qs_holder().map(|h| h == s).unwrap_or(true) {
                                exp_pts += 7.0;
                            }
                        }
                    }
                }
            }
        }

        if !beats_current {
            let mut duck_bonus = w.follow_duck_safety_bonus;
            if trick_pts > 0 {
                let util_delta = marginal_point_value(
                    view.seat,
                    cur_winner,
                    trick_pts,
                    view.match_scores,
                    view.hand_points,
                    view.target_score,
                ) as f64;
                if util_delta < -6.0 {
                    duck_bonus = 0.0;
                }
                score += util_delta * pts_scale * 0.65;
            }
            score += duck_bonus + (rank as f64) * w.follow_duck_high_bonus;
            tag = "duck-high";
        } else {
            let my_cost = marginal_point_value(
                view.seat,
                view.seat,
                exp_pts.round().clamp(1.0, 26.0) as u8,
                view.match_scores,
                view.hand_points,
                view.target_score,
            ) as f64;

            if exp_pts <= 0.25 && view.trick_idx == 0 {
                score += (rank as f64) * w.trick0_shed_rank_bonus;
                tag = "trick0-shed";
            } else {
                score += win_prob * (my_cost * pts_scale - 1.5);
                if exp_pts > 0.5 {
                    score += (rank as f64) * w.follow_overtake_low_pref * win_prob;
                } else {
                    score += (rank as f64) * 0.65 * (1.0 - win_prob);
                }
                if lead_suit == Suit::Spades && view.qs_still_out() && rank < 10 {
                    score += 6.0 + (rank as f64) * 0.50;
                    tag = "safe-spade-under-qs";
                }
            }
        }

        (score, tag)
    }

    fn score_slough(&self, view: &PlayerView, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let w = &self.w;
        let eg_mult = self.endgame_mult(view);
        let (cur_winner, _best_rank, _trick_pts) = view.current_trick_status().unwrap();
        let rank = card.rank_u8() as f64;
        let suit = card.suit();

        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if card.is_penalty() {
                s -= 100.0;
            } else {
                s += 15.0 - rank * 1.4;
                if view.hand.suit_len(suit) == 1 {
                    s += 4.0;
                }
            }
            return (s, "moon-slough");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let is_4th = view.trick_len == 3;
            let winner_is_defender = cur_winner != shooter;
            let (behind, n_behind) = view.remaining_actors_in_trick();
            let lead_suit = view.lead_suit().unwrap();
            let shooter_can_overtake = (0..n_behind)
                .any(|i| behind[i] == shooter && !view.is_void(shooter, lead_suit));

            if winner_is_defender && (is_4th || !shooter_can_overtake) {
                if card.is_heart() {
                    s += w.moon_def_feed_non_shooter - rank * 0.35;
                    return (s, "paint-defender-kill-moon");
                }
                if card.is_queen_spades() {
                    s += w.moon_def_feed_non_shooter * 0.9;
                    return (s, "paint-qs-kill-moon");
                }
            } else {
                // Shooter is winning (or sits behind us and can overtake)! NEVER feed Q♠ or hearts!
                if card.is_queen_spades() {
                    return (-95.0, "hold-qs-from-shooter");
                }
                if card.is_heart() {
                    if let Some(hi_h) = view.hand.highest_in_suit(Suit::Hearts) {
                        if card == hi_h {
                            return (w.moon_def_keep_high_heart - 15.0, "hold-moon-stopper");
                        }
                    }
                    return (-32.0 - rank * 1.5, "avoid-feed-shooter-heart");
                }
            }
            s += rank * 1.2;
            return (s, "stop-moon-slough");
        }

        // --- Normal / Score-Aware Endgame Slough ---
        let mut score = 0.0f64;
        let tag;
        let target_scale = w.slough_target_utility_scale * eg_mult;

        if card.is_queen_spades() {
            let util_delta = marginal_point_value(
                view.seat,
                cur_winner,
                13,
                view.match_scores,
                view.hand_points,
                view.target_score,
            ) as f64;
            // If dumping Q♠ onto cur_winner actively hurts our match win probability (bust-help!),
            // suppress the naive dump bonus so we hold Q♠ for the actual match leader!
            let base_qs = if util_delta < -4.0 { 0.0 } else { w.slough_qs_base };
            score += base_qs + util_delta * target_scale;
            if util_delta < -10.0 {
                score -= 35.0;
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
            // Endgame bust-guard: if dumping a heart onto cur_winner HURTS our match win prob
            // (feeding 4th place near 100 while we trail 1st!), suppress naive dump bonus!
            let heart_base = if util_delta < -0.15 {
                0.0
            } else {
                w.slough_heart_base
            };
            score += heart_base
                + rank * w.slough_heart_rank_scale
                + util_delta * target_scale * if util_delta < -0.15 { 3.0 } else { 1.0 };

            if !view.hearts_broken {
                score += w.slough_break_hearts_pen;
            }

            // Gen2 Boss-Heart Stopper Protection:
            // Only protect the boss heart when cur_winner is a genuine moon candidate (>= 3 pts and sole scorer)
            if view.live_moon_candidate() == Some(cur_winner) && view.hand_points[cur_winner] >= 3 {
                let unseen_h = view.unseen_hearts();
                let is_boss_heart = unseen_h.count_above(Suit::Hearts, card.rank_u8()) == 0;
                if is_boss_heart {
                    score += w.slough_boss_heart_to_scorer;
                }
            } else if view.is_moon_still_possible() && card.rank_u8() >= 11 && view.hand.suit_len(Suit::Hearts) == 1 {
                score += w.slough_keep_stopper_pen;
            }
            tag = "dump-heart";
        } else {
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
