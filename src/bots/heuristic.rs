use crate::core::{
    marginal_point_value_for, match_scores_utility_for, Bot, Card, CardSet,
    CompletedTrick, HandState, MatchObjective, MoveEval, PassDirection, PassEval, PassView,
    PlayerView, Suit, HEARTS_BITS, QS_BIT,
};
use serde::{Deserialize, Serialize};
use std::cell::Cell;

/// Interpretable, fully tunable parameter vector for the IronHeart Heuristic Engine (Gen 2–Gen 7).
/// Every parameter has a clear Hearts strategic meaning, physical sign constraints,
/// and is directly optimizable via SPSA / CMA-ES / Evolutionary self-play.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeuristicWeights {
    // --- Passing weights (0..26) ---
    pub pass_keep_qs_base: f64,             // 0: Penalty for keeping Q♠ without enough guards
    pub pass_qs_guard_bonus: f64,           // 1: Value per concave guard unit when holding Q♠ (clamped >= 0.5)
    pub pass_qs_safe_threshold: f64,        // 2: Low spade guards where holding Q♠ turns positive (~3.0)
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
    pub pass_moon_threshold: f64,           // 21: Moon hand score threshold to flip into moon-passing mode [13..20]
    pub pass_moon_desperation_shift: f64,   // 22: Threshold reduction when far behind in match score
    pub pass_gift_top_hearts_pen: f64,      // 23: Gen2+: Penalty for gifting 2+ top hearts (Q/K/A♥) to same opp!
    pub pass_gift_qs_with_heart_pen: f64,   // 24: Gen2+: Penalty for gifting Q♠ + A♥/K♥ together!
    pub pass_void_heart_bonus: f64,         // 25: Gen2+: Value of voiding hearts cleanly

    // --- Tactical Mode Detection (26..29) ---
    pub moon_shoot_threshold: f64,          // 26: Score needed during play to commit to shooting the moon
    pub moon_stop_pts_trigger: f64,         // 27: Opponent hand_points triggering full StopMoon defense [12..18]
    pub moon_stop_early_hearts: f64,        // 28: Hearts-only trigger when opponent has no Q♠ yet [3.0..5.5]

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
    pub lead_unseen_lower_penalty: f64,     // 38: Penalty on p_win_lead = unseen_lower / unseen_suit_len (clamped <= 0.0)
    pub lead_qs_dump_avoid: f64,            // 39: Penalty for leading Q♠ itself when not shooting moon
    pub lead_ak_spade_qs_out_pen: f64,      // 40: Penalty leading A♠/K♠ while Q♠ is still out

    // --- Play: Follow-Suit Weights (41..53) ---
    pub follow_4th_clean_shed: f64,         // 41: Bonus in 4th seat on 0-pt trick for shedding high cards
    pub follow_4th_clean_spade_ak: f64,     // 42: Extra bonus shedding A♠/K♠ for free in 4th seat (or K♠ under A♠!)
    pub follow_4th_clean_lead_cost: f64,    // 43: Cost of taking the lead on a 4th-seat clean trick
    pub follow_duck_safety_bonus: f64,      // 44: Bonus for playing highest card below current winning rank
    pub follow_duck_high_bonus: f64,        // 45: Preference for higher ducking card (save lows for later!)
    pub follow_win_pts_scale: f64,          // 46: Weight on expected trick points * marginal utility
    pub follow_2nd3rd_ak_qs_pen: f64,       // 47: Huge penalty overtaking with A♠/K♠ in 2nd/3rd seat while Q♠ unseen
    pub follow_2nd3rd_qs_play_pen: f64,     // 48: Penalty playing Q♠ onto spade trick where nobody beat Q♠
    pub follow_qs_dump_on_ak_bonus: f64,    // 49: Huge bonus playing Q♠ onto spade trick headed by K♠/A♠
    pub follow_overtake_low_pref: f64,      // 50: When uncertainly overtaking (win_prob < 0.99), prefer lower card (clamped <= 0.0)
    pub follow_overtake_4th_shed: f64,      // 51: When guaranteed to win (4th or win_prob >= 0.99), shed highest card
    pub follow_void_behind_risk: f64,       // 52: Estimated points risk per void actor behind us

    // --- Play: Slough (Off-Suit Discard) Weights (53..63) ---
    pub slough_qs_base: f64,                // 53: Base value of dumping Q♠ when void
    pub slough_ak_spade_qs_out: f64,        // 54: Value of dumping A♠/K♠ when Q♠ is still out
    pub slough_heart_base: f64,             // 55: Base value of dumping a heart
    pub slough_heart_rank_scale: f64,       // 56: Extra value per rank of heart dumped (A♥ > 2♥)
    pub slough_side_rank_scale: f64,        // 57: Value of dumping high side-suit cards (A♦, K♦, etc.)
    pub slough_create_void_bonus: f64,      // 58: Bonus for sloughing the LAST card of a non-heart suit
    pub slough_keep_stopper_pen: f64,       // 59: Penalty for sloughing boss heart while moon possible
    pub slough_boss_heart_to_scorer: f64,   // 60: Gen2+: Severe penalty dumping boss heart onto live scorer!
    pub slough_target_utility_scale: f64,   // 61: Multiplier on exact 100-pt match marginal utility
    pub endgame_utility_boost: f64,         // 62: Gen2+: Multiplier on marginal utility when max_score >= 76!

    // --- Moon Offense & Defense Weights (63..68) ---
    pub moon_off_win_trick_bonus: f64,      // 63: Bonus for winning tricks / taking points in ShootMoon mode
    pub moon_off_stealth_duck: f64,         // 64: Early-hand preference to duck 0-pt side tricks quietly
    pub moon_def_kill_bonus: f64,           // 65: Massive bonus for taking/painting 1 point to kill moon
    pub moon_def_keep_high_heart: f64,      // 66: Penalty for discarding highest heart onto suspected shooter
    pub moon_def_feed_non_shooter: f64,     // 67: Bonus for sloughing heart onto a fellow defender winning trick

    // --- Gen 5 Precision Asymmetry & Control Weights (68..74) ---
    #[serde(default)]
    pub pass_ak_spade_left_pen: f64,        // 68: Penalty passing A♠/K♠ to Left (clamped <= -0.5)
    #[serde(default)]
    pub pass_qs_keep_left_bonus: f64,       // 69: Extra comfort keeping guarded Q♠ on Pass-Left (clamped >= 0.0)
    #[serde(default = "default_trick0_shed")]
    pub trick0_shed_rank_bonus: f64,        // 70: Value of shedding high clubs on Trick 0 (2nd/3rd seat)
    #[serde(default = "default_lead_guaranteed_duck")]
    pub lead_guaranteed_duck_bonus: f64,    // 71: Bonus leading card with 0 unseen lower & >=2 higher
    #[serde(default)]
    pub lead_live_moon_void_pen: f64,       // 72: Penalty leading into a live moon candidate's void suit (clamped <= 0.0)
    #[serde(default)]
    pub slough_break_hearts_pen: f64,       // 73: Heart-vulnerability-scaled cost of breaking hearts via slough (clamped <= 0.0)

    // --- Gen 6 Grandmaster Tactical Features (74..76) ---
    #[serde(default = "default_lead_strip_ak_guard_pen")]
    pub lead_strip_ak_guard_pen: f64,       // 74: Penalty for leading low spade when holding unprotected A♠/K♠
    #[serde(default = "default_lead_flush_void_duck_bonus")]
    pub lead_flush_void_duck_bonus: f64,    // 75: Bonus for leading guaranteed-duck card into an opponent's void (flushes Q♠/hearts!)

    // --- Gen 7 Forensic Grandmaster Features (76..80) ---
    #[serde(default = "default_pass_gift_spade_boss_combo_pen")]
    pub pass_gift_spade_boss_combo_pen: f64, // 76: Penalty for gifting Q♠ + A♠/K♠ together!
    #[serde(default = "default_lead_suit_freshness_bonus")]
    pub lead_suit_freshness_bonus: f64,      // 77: Orthogonal bonus for fresh suits (unseen_suit_len, clamped >= 0.0)
    #[serde(default = "default_lead_qs_holder_void_hunt_bonus")]
    pub lead_qs_holder_void_hunt_bonus: f64, // 78: Bonus leading low from 1-2 card side suit when holding vulnerable Q♠
    #[serde(default = "default_pass_endgame_target_scale")]
    pub pass_endgame_target_scale: f64,      // 79: Score-aware endgame passing utility multiplier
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

fn default_pass_gift_spade_boss_combo_pen() -> f64 {
    -8.5
}

fn default_lead_suit_freshness_bonus() -> f64 {
    0.45
}

fn default_lead_qs_holder_void_hunt_bonus() -> f64 {
    4.0
}

fn default_pass_endgame_target_scale() -> f64 {
    1.8
}

impl Default for HeuristicWeights {
    fn default() -> Self {
        Self::gen8_champion()
    }
}

impl HeuristicWeights {
    /// Original Gen 1 baseline weights (mapped into 80-param struct for exact A/B comparison).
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
            pass_gift_spade_boss_combo_pen: 0.0,
            lead_suit_freshness_bonus: 0.0,
            lead_qs_holder_void_hunt_bonus: 0.0,
            pass_endgame_target_scale: 0.0,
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
            pass_gift_spade_boss_combo_pen: 0.0,
            lead_suit_freshness_bonus: 0.0,
            lead_qs_holder_void_hunt_bonus: 0.0,
            pass_endgame_target_scale: 0.0,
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
            pass_gift_spade_boss_combo_pen: 0.0,
            lead_suit_freshness_bonus: 0.0,
            lead_qs_holder_void_hunt_bonus: 0.0,
            pass_endgame_target_scale: 0.0,
        }
    }

    /// Gen 7 Grandmaster Seed: combines Gen 6's evolved strengths with ALL 8 forensic blunder fixes,
    /// orthogonalized lead features, concave Q♠ guard curve, 2-tier moon defense, and strict physical sign clamps.
    pub fn gen7_seed() -> Self {
        let mut w = Self::gen6_champion();
        // Fixed concave Q♠ guard curve & Pass-Left asymmetry:
        // 0 low -> -24.0, 1 low -> -20.4, 2 low -> -15.0 (still pass!),
        // 3 low -> -6.0 (-3.5 Left), 4 low -> +0.6 (+3.6 Left)
        w.pass_keep_qs_base = -24.0;
        w.pass_qs_guard_bonus = 3.0;
        w.pass_qs_safe_threshold = 3.0;
        w.pass_ak_spade_left_pen = -2.2;
        w.pass_qs_keep_left_bonus = 2.5;
        // Calibrated moon-pass threshold & anti-moon-gift passing (never overrides bare Q♠ dump!)
        w.pass_moon_threshold = 12.2;
        w.pass_moon_desperation_shift = 4.5;
        w.pass_gift_top_hearts_pen = -4.5;
        w.pass_gift_qs_with_heart_pen = -3.5;
        w.pass_gift_spade_boss_combo_pen = -4.0;
        w.pass_endgame_target_scale = 1.6;
        // 2-tier monotone moon defense triggers
        w.moon_stop_pts_trigger = 15.0;
        w.moon_stop_early_hearts = 4.0;
        // Orthogonal sign-clamped lead features + Q♠-holder void hunting
        w.lead_unseen_lower_penalty = -3.8;
        w.lead_suit_freshness_bonus = 0.45;
        w.lead_live_moon_void_pen = -3.5;
        w.lead_qs_holder_void_hunt_bonus = 3.5;
        w.lead_guaranteed_duck_bonus = 2.2;
        // Follow & slough sign-clamped fixes
        w.follow_win_pts_scale = 1.85;
        w.follow_overtake_low_pref = -0.6;
        w.slough_break_hearts_pen = -1.8;
        w.endgame_utility_boost = 1.45;
        w.clamp_in_place();
        w
    }

    /// Gen 7 Champion weights evolved via 6-Box (96-vCPU) Multi-Island Mirrored sep-CMA-ES
    /// + Pattern Polish + Grand Cross-Breeding on forensic blunder-fixed 80-param engine
    /// (+30.9 Elo / 28.48% over Gen 6 on 40,000 unseen duplicate matches!).
    pub fn gen7_champion() -> Self {
        Self {
            pass_keep_qs_base: -32.80640322173647,
            pass_qs_guard_bonus: 1.9333064840193765,
            pass_qs_safe_threshold: 3.8621505568618835,
            pass_qs_left_penalty: -3.2275460048867535,
            pass_qs_right_bonus: 2.5762871058026064,
            pass_keep_as_no_qs: -14.896075015179186,
            pass_keep_ks_no_qs: -15.373470296733123,
            pass_spade_guard_for_ak: 1.620798868783324,
            pass_void_diamond: 9.302681033626994,
            pass_void_spade: 1.2970029606932507,
            pass_void_club: 1.9377573579281453,
            pass_singleton_side: 5.430055030803624,
            pass_doubleton_side: 1.0811623757838822,
            pass_pass_2c_bonus: 2.570537459373451,
            pass_keep_ac_trick1_bonus: 0.7452295514779089,
            pass_high_heart_penalty: -1.6459109953132853,
            pass_low_heart_guard: 1.917121481743401,
            pass_moon_stopper_ah: 2.0761830559408296,
            pass_side_high_card_pen: -0.848575538025842,
            pass_side_short_high_pen: -2.003224428415261,
            pass_low_card_bonus: 1.6639648858809575,
            pass_moon_threshold: 13.268875883687983,
            pass_moon_desperation_shift: 5.094397287111379,
            pass_gift_top_hearts_pen: -3.193229117366174,
            pass_gift_qs_with_heart_pen: -2.7752660606410764,
            pass_void_heart_bonus: 1.8070275087468348,
            moon_shoot_threshold: 11.75657369441582,
            moon_stop_pts_trigger: 17.506752336325185,
            moon_stop_early_hearts: 4.132730208349306,
            lead_bleed_spades_bonus: 11.087751961823205,
            lead_high_bleed_spade_scale: 1.4826006882236078,
            lead_rank_penalty: 0.1010418371295721,
            lead_void_opp_penalty: -5.947351798585198,
            lead_void_qs_risk_penalty: -12.547302891004351,
            lead_passed_suit_penalty: -6.671447389552125,
            lead_hearts_low_bonus: 1.7871325112215692,
            lead_hearts_high_penalty: -0.9202655599510251,
            lead_short_suit_exit_bonus: 2.5403757919706678,
            lead_unseen_lower_penalty: -2.702825512830306,
            lead_qs_dump_avoid: -31.096405790492156,
            lead_ak_spade_qs_out_pen: -16.517340865017456,
            follow_4th_clean_shed: 1.8146883746611873,
            follow_4th_clean_spade_ak: 11.746012648065141,
            follow_4th_clean_lead_cost: -1.7723969218357714,
            follow_duck_safety_bonus: 7.5588839552638225,
            follow_duck_high_bonus: 0.8279060556864553,
            follow_win_pts_scale: 1.9476635017933839,
            follow_2nd3rd_ak_qs_pen: -27.17257904082189,
            follow_2nd3rd_qs_play_pen: -32.64720568862174,
            follow_qs_dump_on_ak_bonus: 37.35583449508936,
            follow_overtake_low_pref: -0.42711059843563354,
            follow_overtake_4th_shed: 0.37317511631088884,
            follow_void_behind_risk: 2.248652428877912,
            slough_qs_base: 36.3629793751129,
            slough_ak_spade_qs_out: 20.29292593308061,
            slough_heart_base: 10.823308292410301,
            slough_heart_rank_scale: 0.545064740430788,
            slough_side_rank_scale: 1.115050872814935,
            slough_create_void_bonus: 9.549923419187804,
            slough_keep_stopper_pen: -5.758266229921135,
            slough_boss_heart_to_scorer: -18.108492694541603,
            slough_target_utility_scale: 1.5660352813640555,
            endgame_utility_boost: 1.4981871807802372,
            moon_off_win_trick_bonus: 17.90683583068926,
            moon_off_stealth_duck: 2.9964725063249715,
            moon_def_kill_bonus: 79.40891939324067,
            moon_def_keep_high_heart: -36.172577057952864,
            moon_def_feed_non_shooter: 71.2778168770241,
            pass_ak_spade_left_pen: -3.6116754491337346,
            pass_qs_keep_left_bonus: 2.4459019102886495,
            trick0_shed_rank_bonus: 2.009668595483228,
            lead_guaranteed_duck_bonus: 1.706062428923177,
            lead_live_moon_void_pen: -2.325734549841958,
            slough_break_hearts_pen: -1.6657082352697858,
            lead_strip_ak_guard_pen: -9.887796609012472,
            lead_flush_void_duck_bonus: 2.5945363961688725,
            pass_gift_spade_boss_combo_pen: -1.702052894512313,
            lead_suit_freshness_bonus: 0.6883582798557512,
            lead_qs_holder_void_hunt_bonus: 4.016258228649367,
            pass_endgame_target_scale: 1.0766177192756536,
        }
    }

    /// Gen 8 Champion weights: Gen 7 Champion with sign-fixed `lead_rank_penalty`,
    /// tightened `moon_shoot_threshold`, rebalanced lead freshness/spade scaling,
    /// and all 6 verified rollout blunder & pass-archetype fixes.
    pub fn gen8_champion() -> Self {
        let mut w = Self::gen7_champion();
        w.lead_rank_penalty = -0.02;
        w.moon_shoot_threshold = 13.5;
        w.lead_suit_freshness_bonus = 1.15;
        w.lead_unseen_lower_penalty = -2.55;
        w.lead_high_bleed_spade_scale += 0.15;
        w.pass_endgame_target_scale = 1.60;
        w.clamp_in_place();
        w
    }

    pub const NUM_PARAMS: usize = 80;

    /// Enforce physical sign & range invariants so self-play evolution can NEVER invert
    /// Q♠ guards, unseen-lower lead penalty, moon void penalty, overtake preference, or moon triggers.
    pub fn clamp_in_place(&mut self) {
        self.pass_qs_guard_bonus = self.pass_qs_guard_bonus.clamp(0.5, 10.0);
        self.pass_qs_safe_threshold = self.pass_qs_safe_threshold.clamp(2.0, 6.0);
        self.pass_ak_spade_left_pen = self.pass_ak_spade_left_pen.clamp(-12.0, -0.5);
        self.pass_qs_keep_left_bonus = self.pass_qs_keep_left_bonus.clamp(0.0, 10.0);
        self.pass_moon_threshold = self.pass_moon_threshold.clamp(9.5, 18.5);
        self.pass_moon_desperation_shift = self.pass_moon_desperation_shift.clamp(0.0, 8.0);
        self.pass_gift_top_hearts_pen = self.pass_gift_top_hearts_pen.clamp(-20.0, -1.0);
        self.pass_gift_qs_with_heart_pen = self.pass_gift_qs_with_heart_pen.clamp(-14.0, -1.0);
        self.pass_gift_spade_boss_combo_pen =
            self.pass_gift_spade_boss_combo_pen.clamp(-14.0, -1.0);

        self.moon_shoot_threshold = self.moon_shoot_threshold.clamp(11.0, 28.0);
        self.moon_stop_pts_trigger = self.moon_stop_pts_trigger.clamp(12.0, 18.0);
        self.moon_stop_early_hearts = self.moon_stop_early_hearts.clamp(3.0, 6.0);

        self.lead_rank_penalty = self.lead_rank_penalty.clamp(-5.0, 0.0);
        self.lead_unseen_lower_penalty = self.lead_unseen_lower_penalty.clamp(-15.0, 0.0);
        self.lead_suit_freshness_bonus = self.lead_suit_freshness_bonus.clamp(0.0, 4.0);
        self.lead_live_moon_void_pen = self.lead_live_moon_void_pen.clamp(-20.0, 0.0);
        self.lead_qs_holder_void_hunt_bonus = self.lead_qs_holder_void_hunt_bonus.clamp(0.0, 12.0);
        self.lead_strip_ak_guard_pen = self.lead_strip_ak_guard_pen.clamp(-20.0, 0.0);
        self.lead_flush_void_duck_bonus = self.lead_flush_void_duck_bonus.clamp(0.0, 15.0);

        self.follow_overtake_low_pref = self.follow_overtake_low_pref.clamp(-8.0, 0.0);
        self.follow_overtake_4th_shed = self.follow_overtake_4th_shed.clamp(0.0, 8.0);
        self.follow_win_pts_scale = self.follow_win_pts_scale.clamp(0.5, 10.0);
        self.follow_2nd3rd_ak_qs_pen = self.follow_2nd3rd_ak_qs_pen.clamp(-60.0, -5.0);
        self.follow_2nd3rd_qs_play_pen = self.follow_2nd3rd_qs_play_pen.clamp(-60.0, -5.0);

        self.slough_boss_heart_to_scorer = self.slough_boss_heart_to_scorer.clamp(-50.0, -5.0);
        self.slough_keep_stopper_pen = self.slough_keep_stopper_pen.clamp(-25.0, 0.0);
        self.slough_break_hearts_pen = self.slough_break_hearts_pen.clamp(-10.0, 0.0);
        self.endgame_utility_boost = self.endgame_utility_boost.clamp(0.8, 6.0);
        self.pass_endgame_target_scale = self.pass_endgame_target_scale.clamp(0.0, 6.0);

        self.moon_def_kill_bonus = self.moon_def_kill_bonus.clamp(30.0, 150.0);
        self.moon_def_keep_high_heart = self.moon_def_keep_high_heart.clamp(-100.0, -10.0);
        self.moon_def_feed_non_shooter = self.moon_def_feed_non_shooter.clamp(25.0, 150.0);
    }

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
            self.pass_gift_spade_boss_combo_pen,
            self.lead_suit_freshness_bonus,
            self.lead_qs_holder_void_hunt_bonus,
            self.pass_endgame_target_scale,
        ]
    }

    pub fn from_vec(v: &[f64]) -> Self {
        assert!(
            v.len() >= Self::NUM_PARAMS,
            "Expected {} weights, got {}",
            Self::NUM_PARAMS,
            v.len()
        );
        let mut w = Self {
            pass_keep_qs_base: v[0],
            pass_qs_guard_bonus: v[1],
            pass_qs_safe_threshold: v[2],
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
            pass_moon_threshold: v[21],
            pass_moon_desperation_shift: v[22],
            pass_gift_top_hearts_pen: v[23],
            pass_gift_qs_with_heart_pen: v[24],
            pass_void_heart_bonus: v[25],
            moon_shoot_threshold: v[26],
            moon_stop_pts_trigger: v[27],
            moon_stop_early_hearts: v[28],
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
            endgame_utility_boost: v[62],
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
            pass_gift_spade_boss_combo_pen: v[76],
            lead_suit_freshness_bonus: v[77],
            lead_qs_holder_void_hunt_bonus: v[78],
            pass_endgame_target_scale: v[79],
        };
        w.clamp_in_place();
        w
    }

    pub fn param_scales() -> Vec<f64> {
        let base = Self::gen7_seed().to_vec();
        let mut s: Vec<f64> = base
            .into_iter()
            .map(|x| (x.abs() * 0.25).max(0.4))
            .collect();
        // Calibrated step scales for bounded & Gen 5–Gen 7 parameters
        s[27] = 1.5; // moon_stop_pts_trigger
        s[28] = 0.5; // moon_stop_early_hearts
        s[38] = 1.2; // lead_unseen_lower_penalty
        s[50] = 0.4; // follow_overtake_low_pref
        s[68] = 1.2; // pass_ak_spade_left_pen
        s[69] = 1.2; // pass_qs_keep_left_bonus
        s[70] = 0.5; // trick0_shed_rank_bonus
        s[71] = 1.0; // lead_guaranteed_duck_bonus
        s[72] = 1.5; // lead_live_moon_void_pen
        s[73] = 1.0; // slough_break_hearts_pen
        s[74] = 2.5; // lead_strip_ak_guard_pen
        s[75] = 2.0; // lead_flush_void_duck_bonus
        s[76] = 2.0; // pass_gift_spade_boss_combo_pen
        s[77] = 0.25; // lead_suit_freshness_bonus
        s[78] = 1.5; // lead_qs_holder_void_hunt_bonus
        s[79] = 0.6; // pass_endgame_target_scale
        s
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PlayMode {
    Normal,
    WatchMoon(usize),
    ShootMoon,
    StopMoon(usize),
}

/// Zero-copy per-decision play context shared by `choose_play(&PlayerView)` and
/// `choose_play_from_state(&HandState, seat)`. Borrows `&[CompletedTrick]` directly
/// (no 200-byte `PlayerView` memcpy!) and caches `match_scores_utility` / marginal
/// point deltas lazily on the stack across all legal moves.
struct PlayCtx<'a> {
    seat: usize,
    hand: CardSet,
    received: CardSet,
    received_from: Option<usize>,
    void_mask: [u8; 4],
    trick_idx: u8,
    trick_leader: usize,
    trick_cards: [Card; 4],
    trick_len: u8,
    lead_suit: Option<Suit>,
    hearts_broken: bool,
    hand_points: [u8; 4],
    match_scores: [i16; 4],
    target_score: u16,
    history: &'a [CompletedTrick],

    unseen: CardSet,
    unseen_hearts: CardSet,
    qs_still_out: bool,
    known_qs_holder: Option<usize>,
    live_moon_cand: Option<usize>,
    moon_possible: bool,
    trick_status: Option<(usize, u8, u8)>,
    behind: [usize; 3],
    n_behind: usize,

    base_scores: [i16; 4],
    max_live: i16,
    min_live: i16,
    objective: MatchObjective,
    #[allow(dead_code)]
    allow_moon_minus_26: bool,
    obj_scale: f64,
    eg_mult: f64,

    // Lazy utility cache (f32::NAN sentinel => zero exp() calls on 0-pt tricks!)
    u_before: Cell<f32>,
    marg1: [Cell<f32>; 4],
    marg13: [Cell<f32>; 4],
    stop_moon_scale: Cell<f32>,
}

impl<'a> PlayCtx<'a> {
    #[inline]
    fn build(
        seat: usize,
        hand: CardSet,
        passed_out: CardSet,
        passed_to: Option<usize>,
        received: CardSet,
        received_from: Option<usize>,
        played: CardSet,
        void_mask: [u8; 4],
        trick_idx: u8,
        trick_leader: usize,
        trick_cards: [Card; 4],
        trick_len: u8,
        hearts_broken: bool,
        hand_points: [u8; 4],
        match_scores: [i16; 4],
        target_score: u16,
        history: &'a [CompletedTrick],
        objective: MatchObjective,
        allow_moon_minus_26: bool,
        w: &HeuristicWeights,
    ) -> Self {
        let unseen = CardSet::FULL.difference(played.union(hand));
        let unseen_hearts = CardSet(unseen.0 & HEARTS_BITS);
        let qs_still_out = (played.0 & QS_BIT) == 0 && !hand.has_qs();

        let known_qs_holder = if hand.has_qs() {
            Some(seat)
        } else if let Some(to) = passed_to {
            if history.len() == usize::from(trick_idx) && passed_out.difference(played).has_qs() {
                Some(to)
            } else {
                None
            }
        } else {
            None
        };

        let mut nonzero = 0u8;
        let mut live_moon_cand = None;
        for s in 0..4 {
            if hand_points[s] > 0 {
                nonzero += 1;
                live_moon_cand = Some(s);
            }
        }
        if nonzero != 1 {
            live_moon_cand = None;
        }
        let moon_possible = nonzero <= 1;

        let lead_suit = if trick_len == 0 {
            None
        } else {
            Some(trick_cards[0].suit())
        };

        let trick_status = if let Some(ls) = lead_suit {
            let mut best_seat = trick_leader;
            let mut best_rank = trick_cards[0].rank_u8();
            let mut pts = trick_cards[0].points();
            let mut i = 1usize;
            while i < trick_len as usize {
                let c = trick_cards[i];
                pts += c.points();
                if c.suit() == ls && c.rank_u8() > best_rank {
                    best_rank = c.rank_u8();
                    best_seat = (trick_leader + i) & 3;
                }
                i += 1;
            }
            Some((best_seat, best_rank, pts))
        } else {
            None
        };

        let mut behind = [0usize; 3];
        let n_behind = 3usize.saturating_sub(trick_len as usize);
        let mut i = 0usize;
        while i < n_behind {
            behind[i] = (seat + 1 + i) & 3;
            i += 1;
        }

        let mut base_scores = [0i16; 4];
        let mut max_live = i16::MIN;
        let mut min_live = i16::MAX;
        for p in 0..4 {
            let s = match_scores[p].saturating_add(hand_points[p] as i16);
            base_scores[p] = s;
            if s > max_live {
                max_live = s;
            }
            if s < min_live {
                min_live = s;
            }
        }

        let thresh = i32::from(target_score.saturating_sub(24));
        let eg_mult = if i32::from(max_live) >= thresh {
            let frac = ((i32::from(max_live) - thresh) as f64 / 24.0).clamp(0.0, 1.0);
            1.0 + frac * (w.endgame_utility_boost - 1.0)
        } else {
            1.0
        };

        let obj_scale = if objective == MatchObjective::PlayOkPairwise {
            2.0
        } else {
            1.0
        };

        Self {
            seat,
            hand,
            received,
            received_from,
            void_mask,
            trick_idx,
            trick_leader,
            trick_cards,
            trick_len,
            lead_suit,
            hearts_broken,
            hand_points,
            match_scores,
            target_score,
            history,
            unseen,
            unseen_hearts,
            qs_still_out,
            known_qs_holder,
            live_moon_cand,
            moon_possible,
            trick_status,
            behind,
            n_behind,
            base_scores,
            max_live,
            min_live,
            objective,
            allow_moon_minus_26,
            obj_scale,
            eg_mult,
            u_before: Cell::new(f32::NAN),
            marg1: [
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
            ],
            marg13: [
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
                Cell::new(f32::NAN),
            ],
            stop_moon_scale: Cell::new(1.0),
        }
    }

    #[inline]
    fn from_view(view: &'a PlayerView, w: &HeuristicWeights) -> Self {
        Self::build(
            view.seat,
            view.hand,
            view.passed_out,
            view.passed_to,
            view.received,
            view.received_from,
            view.played,
            view.void_mask,
            view.trick_idx,
            view.trick_leader,
            view.trick_cards,
            view.trick_len,
            view.hearts_broken,
            view.hand_points,
            view.match_scores,
            view.target_score,
            &view.history[..view.history_len as usize],
            view.objective,
            view.allow_moon_minus_26,
            w,
        )
    }

    #[inline]
    fn from_state(state: &'a HandState, seat: usize, w: &HeuristicWeights) -> Self {
        Self::build(
            seat,
            state.hands[seat],
            state.passed[seat],
            state.pass_dir.recipient(seat),
            state.received[seat],
            state.pass_dir.sender(seat),
            state.played,
            state.void_mask,
            state.trick_idx,
            state.trick_leader,
            state.trick_cards,
            state.trick_len,
            state.hearts_broken,
            state.hand_points,
            state.match_scores,
            state.target_score,
            &state.history[..state.history_len as usize],
            state.objective,
            state.allow_moon_minus_26,
            w,
        )
    }

    #[inline(always)]
    fn is_void(&self, seat: usize, suit: Suit) -> bool {
        (self.void_mask[seat] & (1u8 << (suit as u8))) != 0
    }

    #[inline(always)]
    fn remaining_points_in_deck(&self) -> u8 {
        let taken =
            self.hand_points[0] + self.hand_points[1] + self.hand_points[2] + self.hand_points[3];
        26u8.saturating_sub(taken)
    }

    #[inline]
    fn smoothed_utility(&self, scores: [i16; 4], rem_pts: u8) -> [f32; 4] {
        if rem_pts == 0 {
            return match_scores_utility_for(scores, self.target_score, self.objective);
        }
        // Distribute unplayed points across 4 symmetric variance-preserving outcomes
        // (`hi + 3 * lo == rem_pts`) so mid-hand `marginal()` avoids instant match-over
        // cliffs while converging smoothly to exact utility as `rem_pts -> 0`.
        let rem = rem_pts as i16;
        let lo = (rem * 12) / 100;
        let hi = rem - 3 * lo;
        let mut acc = [0.0f32; 4];
        for k in 0..4 {
            let mut s = [
                scores[0].saturating_add(lo),
                scores[1].saturating_add(lo),
                scores[2].saturating_add(lo),
                scores[3].saturating_add(lo),
            ];
            s[k] = scores[k].saturating_add(hi);
            let u = match_scores_utility_for(s, self.target_score, self.objective);
            for p in 0..4 {
                acc[p] += u[p];
            }
        }
        [acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25, acc[3] * 0.25]
    }

    #[inline]
    fn u_before(&self) -> f32 {
        let cached = self.u_before.get();
        if !cached.is_nan() {
            return cached;
        }
        let u = self.smoothed_utility(self.base_scores, self.remaining_points_in_deck())[self.seat];
        self.u_before.set(u);
        u
    }

    #[inline]
    fn marginal(&self, target_seat: usize, delta_pts: u8) -> f32 {
        if delta_pts == 0 {
            return 0.0;
        }
        if delta_pts == 1 {
            let cached = self.marg1[target_seat].get();
            if !cached.is_nan() {
                return cached;
            }
            let u0 = self.u_before();
            let mut after = self.base_scores;
            after[target_seat] = after[target_seat].saturating_add(1);
            let rem_after = self.remaining_points_in_deck().saturating_sub(1);
            let val = self.smoothed_utility(after, rem_after)[self.seat] - u0;
            self.marg1[target_seat].set(val);
            return val;
        }
        if delta_pts == 13 {
            let cached = self.marg13[target_seat].get();
            if !cached.is_nan() {
                return cached;
            }
            let u0 = self.u_before();
            let mut after = self.base_scores;
            after[target_seat] = after[target_seat].saturating_add(13);
            let rem_after = self.remaining_points_in_deck().saturating_sub(13);
            let val = self.smoothed_utility(after, rem_after)[self.seat] - u0;
            self.marg13[target_seat].set(val);
            return val;
        }
        let u0 = self.u_before();
        let mut after = self.base_scores;
        after[target_seat] = after[target_seat].saturating_add(delta_pts as i16);
        let rem_after = self.remaining_points_in_deck().saturating_sub(delta_pts);
        self.smoothed_utility(after, rem_after)[self.seat] - u0
    }

    #[inline(always)]
    fn marginal_100(&self, target_seat: usize, delta_pts: u8) -> f64 {
        (self.marginal(target_seat, delta_pts) as f64) * self.obj_scale
    }

    #[inline(always)]
    fn u_before_100(&self) -> f64 {
        (self.u_before() as f64) * self.obj_scale
    }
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

    pub fn gen6() -> Self {
        Self::new("heuristic-gen6", HeuristicWeights::gen6_champion())
    }

    pub fn gen7() -> Self {
        Self::new("heuristic-gen7", HeuristicWeights::gen7_champion())
    }

    pub fn gen8() -> Self {
        Self::new("heuristic-gen8", HeuristicWeights::gen8_champion())
    }

    #[inline]
    fn desperation(seat: usize, match_scores: [i16; 4], target_score: u16) -> f64 {
        let my = match_scores[seat] as f64;
        let min_s = *match_scores.iter().min().unwrap() as f64;
        let max_s = *match_scores.iter().max().unwrap() as f64;
        let behind = (my - min_s).max(0.0);
        let urgency = ((max_s / target_score.max(1) as f64) - 0.55).max(0.0) / 0.45;
        let denom = (target_score.max(1) as f64 * 0.35).max(1.0);
        ((behind / denom) * urgency).clamp(0.0, 1.0)
    }

    #[inline]
    fn is_protecting_lead(seat: usize, match_scores: [i16; 4], target_score: u16) -> bool {
        let my = match_scores[seat];
        let min_s = *match_scores.iter().min().unwrap();
        let max_s = *match_scores.iter().max().unwrap();
        my == min_s && i32::from(max_s) >= i32::from(target_score) * 65 / 100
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

    /// Classic Losing Trick Count (missing top honors among `{A, K, Q}` capped by suit length)
    /// for a 10-card kept hand before receiving 3 cards.
    #[inline]
    fn quick_losers_10card(kept: CardSet) -> u32 {
        let mut losers = 0u32;
        for suit in Suit::ALL {
            let bits = kept.suit_bits(suit);
            let len = bits.count_ones();
            if len == 0 {
                continue;
            }
            let cap = len.min(3);
            if cap >= 1 && (bits & (1 << 12)) == 0 {
                losers += 1;
            }
            if cap >= 2 && (bits & (1 << 11)) == 0 {
                losers += 1;
            }
            if cap >= 3 && (bits & (1 << 10)) == 0 {
                losers += 1;
            }
        }
        losers
    }

    /// Structural gate for committing to a moon-shot pass (kills polarized trash passes while keeping real moons):
    /// (a) >= 2 of {A♥, K♥, Q♥} (or >= 5 hearts with A♥/K♥),
    /// (b) quick_losers <= 5,
    /// (c) spade control (A♠/K♠/Q♠ or <= 2 spades).
    #[inline]
    fn passes_moon_structural_gate(kept: CardSet) -> bool {
        let h_bits = kept.suit_bits(Suit::Hearts);
        let h_len = h_bits.count_ones();
        let has_ah = (h_bits & (1 << 12)) != 0;
        let has_kh = (h_bits & (1 << 11)) != 0;
        let top3_h = (h_bits >> 10).count_ones();
        let heart_ok = top3_h >= 2 || (h_len >= 5 && (has_ah || has_kh));
        if !heart_ok {
            return false;
        }

        if Self::quick_losers_10card(kept) > 5 {
            return false;
        }

        let s_bits = kept.suit_bits(Suit::Spades);
        let s_len = s_bits.count_ones();
        let spade_control = (s_bits >> 10) != 0 || s_len <= 2;
        spade_control
    }

    #[inline]
    fn moon_pass_adj(kept: CardSet, passed: CardSet) -> f64 {
        let mut adj = 0.0f64;
        for c in passed.iter() {
            if c.is_heart() && c.rank_u8() >= 9 {
                adj -= 11.0;
            }
            if c.is_queen_spades() || c == Card::ACE_SPADES || c == Card::KING_SPADES {
                adj -= 8.5;
            }
            if !c.is_heart() && c.rank_u8() <= 7 {
                adj += (8 - c.rank_u8()) as f64 * 0.95;
            }
        }
        for suit in [Suit::Clubs, Suit::Diamonds] {
            if kept.suit_len(suit) == 0 {
                adj += 2.6;
            }
        }
        adj
    }

    /// Precompute endgame passing marginals `(ramp, u_qs, u_h1)` once per pass decision.
    #[inline]
    fn endgame_pass_marginals_for(
        seat: usize,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
    ) -> (f64, f64, f64) {
        let max_s = match_scores[0]
            .max(match_scores[1])
            .max(match_scores[2])
            .max(match_scores[3]);
        let thresh = i32::from(target_score.saturating_sub(28));
        if i32::from(max_s) < thresh {
            return (0.0, 0.0, 0.0);
        }
        let Some(recip) = pass_dir.recipient(seat) else {
            return (0.0, 0.0, 0.0);
        };
        let obj_scale = if objective == MatchObjective::PlayOkPairwise {
            2.0
        } else {
            1.0
        };
        let ramp = ((i32::from(max_s) - thresh) as f64 / 28.0).clamp(0.25, 1.0);
        let u_qs = marginal_point_value_for(
            seat,
            recip,
            13,
            match_scores,
            [0; 4],
            target_score,
            objective,
        ) as f64
            * obj_scale;
        let u_h1 = marginal_point_value_for(
            seat,
            recip,
            4,
            match_scores,
            [0; 4],
            target_score,
            objective,
        ) as f64
            * obj_scale
            / 4.0;
        (ramp, u_qs, u_h1)
    }

    /// Compute separate `(defensive_score, moon_score, moon_potential)` for a candidate 3-card pass.
    /// Used by `GrandmasterBot`'s stratified MC-Passer so moon passes never crowd out defensive passes.
    pub fn evaluate_pass_components(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> (f64, f64, f64) {
        self.evaluate_pass_components_for(
            seat,
            kept,
            passed,
            pass_dir,
            match_scores,
            target_score,
            MatchObjective::WinnerTakeAll,
        )
    }

    pub fn evaluate_pass_components_for(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
    ) -> (f64, f64, f64) {
        let w = &self.w;
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);
        let eg =
            Self::endgame_pass_marginals_for(seat, pass_dir, match_scores, target_score, objective);

        let moon_pot = Self::moon_hand_potential(kept);
        let ql = Self::quick_losers_10card(kept) as f64;
        let m_score = moon_pot * 3.0 + Self::moon_pass_adj(kept, passed) - ql * 2.5;

        let def_score =
            self.evaluate_defensive_pass_inner(kept, passed, pass_dir, desp, protecting, eg, w);

        (def_score, m_score, moon_pot)
    }

    pub fn evaluate_pass_candidate(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> (f64, bool) {
        self.evaluate_pass_candidate_for(
            seat,
            kept,
            passed,
            pass_dir,
            match_scores,
            target_score,
            MatchObjective::WinnerTakeAll,
        )
    }

    pub fn evaluate_pass_candidate_for(
        &self,
        seat: usize,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
    ) -> (f64, bool) {
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);
        let eg =
            Self::endgame_pass_marginals_for(seat, pass_dir, match_scores, target_score, objective);
        self.evaluate_pass_candidate_inner(kept, passed, pass_dir, desp, protecting, eg)
    }

    #[inline]
    fn evaluate_pass_candidate_inner(
        &self,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        desp: f64,
        protecting: bool,
        eg: (f64, f64, f64),
    ) -> (f64, bool) {
        let w = &self.w;
        let def_score =
            self.evaluate_defensive_pass_inner(kept, passed, pass_dir, desp, protecting, eg, w);

        let moon_pot = Self::moon_hand_potential(kept);
        let moon_thresh = w.pass_moon_threshold - desp * w.pass_moon_desperation_shift;
        if !protecting && moon_pot >= moon_thresh && Self::passes_moon_structural_gate(kept) {
            let ql = Self::quick_losers_10card(kept) as f64;
            let moon_calibrated = 32.0
                + (moon_pot - moon_thresh) * 5.0
                + (3.5 - ql) * 3.0
                + Self::moon_pass_adj(kept, passed);
            if moon_calibrated > def_score {
                return (moon_calibrated, true);
            }
        }

        (def_score, false)
    }

    #[inline]
    fn evaluate_defensive_pass_inner(
        &self,
        kept: CardSet,
        passed: CardSet,
        pass_dir: PassDirection,
        desp: f64,
        protecting: bool,
        eg: (f64, f64, f64),
        w: &HeuristicWeights,
    ) -> f64 {
        let mut score = 0.0f64;
        let (eg_ramp, eg_u_qs, eg_u_h1) = eg;

        // 1. Spade structure (concave Q♠ guard curve + Pass-Left/Right asymmetry)
        let s_bits = kept.suit_bits(Suit::Spades);
        let low_spades_u32 = (s_bits & ((1u16 << 10) - 1)).count_ones();
        let low_spades = low_spades_u32 as f64;
        let has_qs = (s_bits & (1 << 10)) != 0;
        let has_ks = (s_bits & (1 << 11)) != 0;
        let has_as = (s_bits & (1 << 12)) != 0;

        if has_qs {
            // Concave Q♠ guard curve (keeps Q♠ only when genuinely well-guarded at 3-4+ low spades!):
            // At gen7_seed defaults (base=-24.0, g=3.0, safe=3.0, keep_left=2.5):
            // 0 low -> -24.0, 1 low -> -20.4, 2 low -> -15.0 (still strongly pass!),
            // 3 low -> -6.0 (-3.5 Left), 4 low -> +0.6 (+3.6 Left).
            let g = w.pass_qs_guard_bonus;
            let eff_units = match low_spades_u32 {
                0 => 0.0,
                1 => 1.2,
                2 => 3.0,
                3 => 6.0,
                n => 8.2 + (n - 4) as f64 * 0.6,
            };
            score += w.pass_keep_qs_base + eff_units * g;
            if low_spades_u32 >= 1 {
                score -= (w.pass_qs_safe_threshold - 3.0) * g;
            }
            if pass_dir == PassDirection::Left {
                if low_spades_u32 >= 4 {
                    score += w.pass_qs_keep_left_bonus * 1.2;
                } else if low_spades_u32 == 3 {
                    score += w.pass_qs_keep_left_bonus;
                }
            }
            if desp > 0.25 && low_spades_u32 >= 3 {
                score += desp * 4.5;
            }
        } else {
            if passed.has_qs() {
                match pass_dir {
                    PassDirection::Left => score += w.pass_qs_left_penalty,
                    PassDirection::Right => {
                        if eg_u_qs >= -5.0 && ((!has_as && !has_ks) || low_spades_u32 >= 2) {
                            score += w.pass_qs_right_bonus;
                        }
                    }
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
            } else if pass_dir == PassDirection::Right {
                if passed.contains(Card::ACE_SPADES) {
                    score += w.pass_ak_spade_left_pen * 0.60;
                }
                if passed.contains(Card::KING_SPADES) {
                    score += w.pass_ak_spade_left_pen * 0.48;
                }
            }
            if has_as {
                let mut effective =
                    (w.pass_keep_as_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                if low_spades_u32 >= 4 {
                    effective = effective.max(-0.5);
                }
                score += effective;
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 4.2;
                } else if passed.has_qs() && pass_dir == PassDirection::Right && low_spades_u32 < 2
                {
                    score -= 2.8;
                }
            }
            if has_ks {
                let mut effective =
                    (w.pass_keep_ks_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5);
                if low_spades_u32 >= 4 {
                    effective = effective.max(-0.5);
                }
                score += effective;
                if passed.has_qs() && pass_dir == PassDirection::Left {
                    score -= 3.2;
                } else if passed.has_qs() && pass_dir == PassDirection::Right && low_spades_u32 < 2
                {
                    score -= 2.2;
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
            let net_heart_danger =
                (high_heart_danger - low_hearts * w.pass_low_heart_guard).max(0.0);
            score += net_heart_danger * w.pass_high_heart_penalty;
        }

        if kept.contains(Card::ACE_HEARTS) {
            let stopper_mult = if protecting { 2.5 } else { 1.0 };
            score += w.pass_moon_stopper_ah * stopper_mult;
        }

        // 4. Strengthened Anti-Moon-Gift passing checks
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
        // Never gift Q♠ + A♠/K♠ together!
        if passed.has_qs() {
            let passed_ak_spades = (passed.contains(Card::ACE_SPADES) as u32)
                + (passed.contains(Card::KING_SPADES) as u32);
            if passed_ak_spades >= 1 {
                let mult = if passed_ak_spades == 2 { 1.5 } else { 1.0 };
                score += w.pass_gift_spade_boss_combo_pen * mult;
            }
        }

        // 5. Score-Aware Endgame Passing (target 1st place; protect 4th-place bust threat if we trail!)
        if eg_ramp > 0.0 && w.pass_endgame_target_scale > 0.0 {
            let scale = w.pass_endgame_target_scale * eg_ramp;
            if passed.has_qs() {
                let qs_mult = if eg_u_qs < -5.0 { 0.65 } else { 0.45 };
                score += (eg_u_qs * qs_mult * scale).clamp(-34.0, 24.0);
            }
            if passed_h != 0 {
                let mut high_h_weight = 0.0f64;
                for c in passed.suit_mask(Suit::Hearts).iter() {
                    let r = c.rank_u8();
                    if r >= 10 {
                        high_h_weight += 1.5;
                    } else if r >= 8 {
                        high_h_weight += 1.0;
                    } else if r >= 6 {
                        high_h_weight += 0.45;
                    }
                }
                if high_h_weight > 0.0 {
                    let h_mult = if eg_u_h1 < -0.5 { 0.85 } else { 0.60 };
                    score += (high_h_weight * eg_u_h1 * h_mult * scale).clamp(-20.0, 14.0);
                }
            }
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

    #[inline]
    fn kept_void_mask(kept: CardSet) -> u8 {
        let mut m = 0u8;
        if kept.suit_len(Suit::Clubs) == 0 {
            m |= 1 << 0;
        }
        if kept.suit_len(Suit::Diamonds) == 0 {
            m |= 1 << 1;
        }
        if kept.suit_len(Suit::Spades) == 0 {
            m |= 1 << 2;
        }
        if kept.suit_len(Suit::Hearts) == 0 {
            m |= 1 << 3;
        }
        m
    }

    /// Evaluates all 286 3-card passes and returns ~10–14 deduplicated diverse archetype candidates
    /// `(pass_mask, tag, score)` for `GrandmasterBot v4`'s stratified MC-Passer:
    /// - Top 3–4 diversity-filtered defensive passes (`"def"`, >= 2 cards different or distinct void mask)
    /// - Best Void / Double-Void pass (`"void"`)
    /// - Best Keep-Guarded-Q♠ pass (`"keep-qs"`, when `hand.has_qs()` & `spades >= 3`)
    /// - Best Score-Targeted / Anti-Bust Endgame pass (`"endgame"`, when `max_score >= target_score - 30`)
    /// - Best 1–2 Moon-Shot passes (`"moon"`, when passing a desperation-adjusted soft gate)
    pub fn score_pass_archetypes(
        &self,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        seat: usize,
        target_score: u16,
    ) -> Vec<(CardSet, &'static str, f32)> {
        self.score_pass_archetypes_for(
            hand,
            pass_dir,
            match_scores,
            seat,
            target_score,
            MatchObjective::WinnerTakeAll,
        )
    }

    pub fn score_pass_archetypes_for(
        &self,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        seat: usize,
        target_score: u16,
        objective: MatchObjective,
    ) -> Vec<(CardSet, &'static str, f32)> {
        if pass_dir == PassDirection::Hold {
            return Vec::new();
        }
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            if n < 13 {
                cards[n] = c;
                n += 1;
            }
        }
        if n < 3 {
            return Vec::new();
        }

        let w = &self.w;
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);
        let eg =
            Self::endgame_pass_marginals_for(seat, pass_dir, match_scores, target_score, objective);
        let obj_scale = if objective == MatchObjective::PlayOkPairwise {
            2.0
        } else {
            1.0
        };
        let max_s = match_scores[0]
            .max(match_scores[1])
            .max(match_scores[2])
            .max(match_scores[3]);
        let in_endgame = i32::from(max_s) >= i32::from(target_score.saturating_sub(30))
            && pass_dir.recipient(seat).is_some();
        let eg_extra_u_qs = if in_endgame {
            let recip = pass_dir.recipient(seat).unwrap();
            marginal_point_value_for(
                seat,
                recip,
                13,
                match_scores,
                [0; 4],
                target_score,
                objective,
            ) as f64
                * obj_scale
        } else {
            0.0
        };
        let eg_extra_u_h1 = if in_endgame {
            let recip = pass_dir.recipient(seat).unwrap();
            marginal_point_value_for(
                seat,
                recip,
                4,
                match_scores,
                [0; 4],
                target_score,
                objective,
            ) as f64
                * obj_scale
                / 4.0
        } else {
            0.0
        };

        let check_keep_qs = hand.has_qs() && hand.suit_len(Suit::Spades) >= 3;
        let moon_soft_thresh =
            (w.pass_moon_threshold - 3.5 - desp * w.pass_moon_desperation_shift).max(10.5);

        struct Cand {
            mask: CardSet,
            void_mask: u8,
            def_score: f64,
            void_score: f64,
            keep_qs_score: f64,
            endgame_score: f64,
            moon_score: f64,
            has_void: bool,
            has_double_void: bool,
            is_keep_qs: bool,
            is_moon_viable: bool,
        }

        let mut all = Vec::with_capacity(286);
        for i in 0..(n - 2) {
            let bi = cards[i].bit();
            for j in (i + 1)..(n - 1) {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..n {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let void_mask = Self::kept_void_mask(kept);
                    let total_voids = void_mask.count_ones();
                    let non_heart_voids = (void_mask & 0x07).count_ones();

                    let def_score = self.evaluate_defensive_pass_inner(
                        kept,
                        pass_mask,
                        pass_dir,
                        desp,
                        protecting,
                        eg,
                        w,
                    );

                    // Void / Double-Void archetype score
                    let has_void = total_voids >= 1;
                    let has_double_void = total_voids >= 2;
                    let void_score = def_score
                        + (non_heart_voids as f64) * 4.5
                        + if has_double_void { 8.5 } else { 0.0 };

                    // Keep-Guarded-Q♠ archetype score (healthy guard bonus so MC-Passer ALWAYS tests keeping Q♠!)
                    let is_keep_qs =
                        check_keep_qs && kept.has_qs() && kept.suit_len(Suit::Spades) >= 3;
                    let keep_qs_score = if is_keep_qs {
                        let kept_low_sp =
                            (kept.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones() as f64;
                        def_score
                            + kept_low_sp * 3.5
                            + if pass_dir == PassDirection::Left { 3.5 } else { 0.0 }
                    } else {
                        f64::NEG_INFINITY
                    };

                    // Score-Targeted / Anti-Bust Endgame archetype score
                    let endgame_score = if in_endgame {
                        let mut es = def_score;
                        if pass_mask.has_qs() {
                            es += (eg_extra_u_qs * 0.95).clamp(-36.0, 28.0);
                        }
                        let ph = pass_mask.suit_bits(Suit::Hearts);
                        if ph != 0 {
                            let mut hw = 0.0f64;
                            for c in pass_mask.suit_mask(Suit::Hearts).iter() {
                                if c.rank_u8() >= 9 {
                                    hw += 1.4;
                                } else if c.rank_u8() >= 7 {
                                    hw += 0.8;
                                }
                            }
                            es += (hw * eg_extra_u_h1 * 1.1).clamp(-18.0, 14.0);
                        }
                        es
                    } else {
                        f64::NEG_INFINITY
                    };

                    // Moon-Shot archetype score (soft desperation-adjusted gate)
                    let moon_pot = Self::moon_hand_potential(kept);
                    let ql = Self::quick_losers_10card(kept);
                    let h_bits = kept.suit_bits(Suit::Hearts);
                    let top3_h = (h_bits >> 10).count_ones();
                    let has_ah_or_kh = (h_bits & ((1 << 12) | (1 << 11))) != 0;
                    let is_moon_viable = !protecting
                        && moon_pot >= moon_soft_thresh
                        && ql <= 5
                        && (top3_h >= 2 || (h_bits.count_ones() >= 4 && has_ah_or_kh));
                    let moon_score = if is_moon_viable {
                        moon_pot * 3.2 + Self::moon_pass_adj(kept, pass_mask) - (ql as f64) * 3.0
                    } else {
                        f64::NEG_INFINITY
                    };

                    all.push(Cand {
                        mask: pass_mask,
                        void_mask,
                        def_score,
                        void_score,
                        keep_qs_score,
                        endgame_score,
                        moon_score,
                        has_void,
                        has_double_void,
                        is_keep_qs,
                        is_moon_viable,
                    });
                }
            }
        }

        let mut out: Vec<(CardSet, &'static str, f32)> = Vec::with_capacity(24);
        let mut chosen_masks: Vec<(CardSet, u8)> = Vec::with_capacity(24);

        fn push_unique(
            out: &mut Vec<(CardSet, &'static str, f32)>,
            chosen_masks: &mut Vec<(CardSet, u8)>,
            mask: CardSet,
            vm: u8,
            tag: &'static str,
            score: f64,
        ) -> bool {
            if chosen_masks.iter().any(|(m, _)| *m == mask) {
                return false;
            }
            chosen_masks.push((mask, vm));
            out.push((mask, tag, score as f32));
            true
        }

        // 1. Top 4 diversity-filtered defensive passes ("def")
        let mut def_order: Vec<usize> = (0..all.len()).collect();
        def_order.sort_by(|&a, &b| {
            all[b]
                .def_score
                .partial_cmp(&all[a].def_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut def_added = 0usize;
        for &idx in &def_order {
            let c = &all[idx];
            let diverse = chosen_masks.is_empty()
                || chosen_masks.iter().all(|(prev_m, prev_vm)| {
                    (c.mask.0 & prev_m.0).count_ones() <= 1 || c.void_mask != *prev_vm
                });
            if diverse
                && push_unique(
                    &mut out,
                    &mut chosen_masks,
                    c.mask,
                    c.void_mask,
                    "def",
                    c.def_score,
                )
            {
                def_added += 1;
                if def_added >= 4 {
                    break;
                }
            }
        }

        // 2. Best Void / Double-Void pass ("void")
        if let Some(best_v) = all
            .iter()
            .filter(|c| c.has_void)
            .max_by(|a, b| {
                a.void_score
                    .partial_cmp(&b.void_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        {
            push_unique(
                &mut out,
                &mut chosen_masks,
                best_v.mask,
                best_v.void_mask,
                "void",
                best_v.void_score,
            );
        }
        if let Some(best_dv) = all
            .iter()
            .filter(|c| c.has_double_void)
            .max_by(|a, b| {
                a.void_score
                    .partial_cmp(&b.void_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        {
            push_unique(
                &mut out,
                &mut chosen_masks,
                best_dv.mask,
                best_dv.void_mask,
                "void",
                best_dv.void_score,
            );
        }

        // 3. Best Keep-Guarded-Q♠ pass ("keep-qs")
        if check_keep_qs {
            let mut kq_order: Vec<usize> = (0..all.len()).filter(|&i| all[i].is_keep_qs).collect();
            kq_order.sort_by(|&a, &b| {
                all[b]
                    .keep_qs_score
                    .partial_cmp(&all[a].keep_qs_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut kq_added = 0usize;
            for &idx in &kq_order {
                let c = &all[idx];
                if push_unique(
                    &mut out,
                    &mut chosen_masks,
                    c.mask,
                    c.void_mask,
                    "keep-qs",
                    c.keep_qs_score,
                ) {
                    kq_added += 1;
                    if kq_added >= 2 {
                        break;
                    }
                }
            }
        }

        // 4. Best Score-Targeted / Anti-Bust Endgame pass ("endgame")
        if in_endgame {
            let mut eg_order: Vec<usize> = (0..all.len()).collect();
            eg_order.sort_by(|&a, &b| {
                all[b]
                    .endgame_score
                    .partial_cmp(&all[a].endgame_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut eg_added = 0usize;
            for &idx in &eg_order {
                let c = &all[idx];
                if push_unique(
                    &mut out,
                    &mut chosen_masks,
                    c.mask,
                    c.void_mask,
                    "endgame",
                    c.endgame_score,
                ) {
                    eg_added += 1;
                    if eg_added >= 2 {
                        break;
                    }
                }
            }
        }

        // 5. Best 1–2 Moon-Shot passes ("moon")
        let mut moon_order: Vec<usize> = (0..all.len()).filter(|&i| all[i].is_moon_viable).collect();
        moon_order.sort_by(|&a, &b| {
            all[b]
                .moon_score
                .partial_cmp(&all[a].moon_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut moon_added = 0usize;
        for &idx in &moon_order {
            let c = &all[idx];
            if push_unique(
                &mut out,
                &mut chosen_masks,
                c.mask,
                c.void_mask,
                "moon",
                c.moon_score,
            ) {
                moon_added += 1;
                if moon_added >= 2 {
                    break;
                }
            }
        }

        // 6. Top up to 16 candidates with remaining top defensive passes (capped at 24)
        for &idx in &def_order {
            if out.len() >= 16 {
                break;
            }
            let c = &all[idx];
            push_unique(
                &mut out,
                &mut chosen_masks,
                c.mask,
                c.void_mask,
                "def",
                c.def_score,
            );
        }
        out.truncate(24);
        out
    }

    // -----------------------------------------------------------------------
    // Tactical Play Helpers (Moon Defense, Moon Losers, Trick-0 Exit, Hearts)
    // -----------------------------------------------------------------------

    /// True if `seat` voluntarily jumped `K♠` or `A♠` in 2nd/3rd seat (`offset == 1 || offset == 2`)
    /// on a spade trick while `Q♠` was not yet played (a classic moon-shooter spade grab!).
    #[inline]
    fn voluntary_spade_grab(history: &[CompletedTrick], seat: usize) -> bool {
        let mut qs_seen = false;
        for t in history {
            if !qs_seen && t.cards[0].suit() == Suit::Spades {
                let mut hi_spade = t.cards[0].rank_u8();
                let mut qs_in_trick = t.cards[0].is_queen_spades();
                for offset in 1..4 {
                    let c = t.cards[offset];
                    let actor = (t.leader as usize + offset) & 3;
                    if (offset == 1 || offset == 2)
                        && actor == seat
                        && !qs_in_trick
                        && (c == Card::KING_SPADES || c == Card::ACE_SPADES)
                        && c.rank_u8() > hi_spade
                    {
                        return true;
                    }
                    if c.is_queen_spades() {
                        qs_in_trick = true;
                    }
                    if c.suit() == Suit::Spades && c.rank_u8() > hi_spade {
                        hi_spade = c.rank_u8();
                    }
                }
            }
            for c in t.cards {
                if c.is_queen_spades() {
                    qs_seen = true;
                    break;
                }
            }
        }
        false
    }

    /// Exact check whether `seat` actually won the trick containing `Q♠`.
    #[inline]
    fn qs_taken_by(history: &[CompletedTrick], seat: usize) -> bool {
        for t in history {
            if t.winner as usize == seat && t.cards.iter().any(|c| c.is_queen_spades()) {
                return true;
            }
        }
        false
    }

    /// True if `seat` ever won two consecutive completed tricks in this hand.
    #[inline]
    fn ever_won_two_consecutive(history: &[CompletedTrick], seat: usize) -> bool {
        if history.len() < 2 {
            return false;
        }
        for i in 1..history.len() {
            if history[i].winner as usize == seat && history[i - 1].winner as usize == seat {
                return true;
            }
        }
        false
    }

    /// Number of contiguous master cards in `suit` (cards with `unseen.count_above(suit, r) == 0`).
    #[inline]
    fn count_masters_in_suit(hand: CardSet, unseen: CardSet, suit: Suit) -> u32 {
        let mut cnt = 0u32;
        for c in hand.suit_mask(suit).iter() {
            if unseen.count_above(suit, c.rank_u8()) == 0 {
                cnt += 1;
            }
        }
        cnt
    }

    /// Realistic unavoidable loser count for `ShootMoon` entry/abort gating:
    /// walks our cards in each suit from highest to lowest (rank-index `j = 0, 1, ...`),
    /// accounting for how many non-void opponents hold the remaining `unseen_len` cards.
    /// Once `j >= eff_opp_len` (cashing our top cards exhausts opponent holdings) or `u_above == 0`,
    /// the remaining cards are winners; total losers in a suit cannot exceed `u_above` of any losing card.
    /// Discounts 1 clean non-heart stealth duck if `trick_idx <= 4`.
    #[inline]
    fn unavoidable_losers(ctx: &PlayCtx) -> u32 {
        let mut raw_losers = 0u32;
        let mut has_clean_stealth_duck = false;

        for suit in Suit::ALL {
            let my_bits = ctx.hand.suit_bits(suit);
            if my_bits == 0 {
                continue;
            }
            let unseen_len = ctx.unseen.suit_len(suit);
            if unseen_len == 0 {
                continue;
            }
            let mut non_void_opps = 0u32;
            for s in 0..4 {
                if s != ctx.seat && !ctx.is_void(s, suit) {
                    non_void_opps += 1;
                }
            }
            let eff_opp_len = match non_void_opps {
                0 | 1 => unseen_len,
                2 => (unseen_len * 2 + 2) / 3,
                _ => (unseen_len + 1) / 2,
            };

            let mut suit_losers = 0u32;
            let mut j = 0u32;
            for r in (0..13u8).rev() {
                if (my_bits & (1u16 << r)) == 0 {
                    continue;
                }
                let u_above = ctx.unseen.count_above(suit, r);
                if u_above > 0 && j < eff_opp_len && suit_losers < u_above {
                    suit_losers += 1;
                }
                j += 1;
            }

            if suit_losers > 0 {
                raw_losers += suit_losers;
                if suit == Suit::Clubs
                    || suit == Suit::Diamonds
                    || (suit == Suit::Spades && !ctx.qs_still_out && !ctx.hand.has_qs())
                {
                    has_clean_stealth_duck = true;
                }
            }
        }

        if ctx.trick_idx <= 4 && has_clean_stealth_duck && raw_losers > 0 {
            raw_losers - 1
        } else {
            raw_losers
        }
    }

    /// If we have exactly 1 non-heart non-master loser card in a safe side suit, return it for stealth-ducking!
    #[inline]
    fn find_single_stealth_loser(ctx: &PlayCtx) -> Option<Card> {
        let mut total_non_heart_losers = 0u32;
        let mut candidate: Option<Card> = None;

        for suit in [Suit::Clubs, Suit::Diamonds, Suit::Spades] {
            let my_bits = ctx.hand.suit_bits(suit);
            if my_bits == 0 {
                continue;
            }
            let unseen_len = ctx.unseen.suit_len(suit);
            if unseen_len == 0 {
                continue;
            }
            let mut non_void_opps = 0u32;
            for s in 0..4 {
                if s != ctx.seat && !ctx.is_void(s, suit) {
                    non_void_opps += 1;
                }
            }
            let eff_opp_len = match non_void_opps {
                0 | 1 => unseen_len,
                2 => (unseen_len * 2 + 2) / 3,
                _ => (unseen_len + 1) / 2,
            };

            let mut suit_losers = 0u32;
            let mut j = 0u32;
            for r in (0..13u8).rev() {
                if (my_bits & (1u16 << r)) == 0 {
                    continue;
                }
                let u_above = ctx.unseen.count_above(suit, r);
                if u_above > 0 && j < eff_opp_len && suit_losers < u_above {
                    suit_losers += 1;
                    total_non_heart_losers += 1;
                    if total_non_heart_losers > 1 {
                        return None;
                    }
                    let c = Card::from_index((suit as u8) * 13 + r);
                    let ak_unseen = ctx.unseen.contains(Card::ACE_SPADES)
                        || ctx.unseen.contains(Card::KING_SPADES);
                    let unseen_higher_hearts = match ctx.hand.highest_in_suit(Suit::Hearts) {
                        Some(hi) => ctx.unseen_hearts.count_above(Suit::Hearts, hi.rank_u8()),
                        None => ctx.unseen_hearts.len(),
                    };
                    let safe_suit = suit != Suit::Spades
                        || (!ctx.qs_still_out && !ctx.hand.has_qs())
                        || (ctx.qs_still_out
                            && !ctx.hand.has_qs()
                            && c.rank_u8() < 10
                            && ak_unseen
                            && unseen_higher_hearts == 0);
                    if safe_suit && !c.is_queen_spades() {
                        candidate = Some(c);
                    }
                }
                j += 1;
            }
        }

        if total_non_heart_losers == 1 {
            candidate
        } else {
            None
        }
    }

    /// True if `rem_hand` (hand AFTER playing Trick 0) has a safe Trick-1 lead:
    /// no vulnerable Q♠ (<= 2 guards), no unguarded A♠/K♠, and at least one safe low exit.
    #[inline]
    fn has_safe_trick1_exit(rem_hand: CardSet) -> bool {
        let s_bits = rem_hand.suit_bits(Suit::Spades);
        let low_spades = (s_bits & ((1u16 << 10) - 1)).count_ones();
        let has_qs = (s_bits & (1 << 10)) != 0;
        let has_ks = (s_bits & (1 << 11)) != 0;
        let has_as = (s_bits & (1 << 12)) != 0;
        let ak_cnt = (has_as as u32) + (has_ks as u32);

        if has_qs && low_spades <= 2 {
            return false;
        }
        if !has_qs && ak_cnt > 0 && low_spades <= ak_cnt {
            return false;
        }

        let safe_spade_exit = !has_qs && ak_cnt == 0 && low_spades >= 1;
        let safe_diamond_exit = (rem_hand.suit_bits(Suit::Diamonds) & 0x001F) != 0; // 2♦..6♦
        let safe_club_exit = (rem_hand.suit_bits(Suit::Clubs) & 0x001F) != 0; // 2♣..6♣
        safe_spade_exit || safe_diamond_exit || safe_club_exit
    }

    /// Heart vulnerability of our remaining hand when considering breaking hearts via slough:
    /// positive when holding unguarded high hearts (>= T♥), negative when void or all low (<= 6♥).
    #[inline]
    fn my_heart_vulnerability(rem_hand: CardSet) -> f64 {
        let h_bits = rem_hand.suit_bits(Suit::Hearts);
        if h_bits == 0 {
            return -1.0;
        }
        let low_h = (h_bits & 0x001F).count_ones() as f64; // 2♥..6♥
        let mid_h = ((h_bits >> 5) & 0x0007).count_ones() as f64; // 7♥..9♥
        let high_h = (h_bits >> 8).count_ones() as f64; // T♥..A♥
        if high_h == 0.0 && mid_h == 0.0 {
            return -0.75;
        }
        let unguarded_high = (high_h - low_h * 0.75).max(0.0);
        if unguarded_high > 0.0 {
            (unguarded_high * 0.75).clamp(0.3, 2.0)
        } else {
            -0.25
        }
    }

    pub fn detect_mode(&self, view: &PlayerView) -> PlayMode {
        let ctx = PlayCtx::from_view(view, &self.w);
        self.detect_mode_ctx(&ctx)
    }

    fn detect_mode_ctx(&self, ctx: &PlayCtx) -> PlayMode {
        let w = &self.w;
        let my = ctx.seat;

        // 1. 2-Tier Monotone Moon Defense (`StopMoon` + `WatchMoon`)
        if let Some(candidate) = ctx.live_moon_cand {
            if candidate != my {
                // Exact match-utility gate: compare current smoothed utility `u_now[my]`
                // against `moon_u[my]` if `candidate` completes the moon (+26 to all others).
                // Never sabotage ourselves in StopMoon when an opponent's moon still leaves us winning!
                let (allow_stop, sm_scale) = {
                    let mut moon_hp = [0u8; 4];
                    moon_hp[candidate] = 26;
                    let moon_u = crate::core::hand_outcome_utility_with_rules(
                        ctx.match_scores,
                        moon_hp,
                        ctx.target_score,
                        ctx.objective,
                        ctx.allow_moon_minus_26,
                    )[my] as f64
                        * ctx.obj_scale;
                    let u_now = ctx.u_before_100();
                    let moon_cost = (u_now - moon_u).max(0.0);
                    let ok = moon_cost > 1.5 && !(moon_u >= 95.0 && moon_cost <= 3.5);
                    let sc = (moon_cost / 11.0).clamp(0.30, 1.35) as f32;
                    (ok, sc)
                };

                if allow_stop {
                    let opp_pts = ctx.hand_points[candidate] as f64;
                    let has_qs_taken = Self::qs_taken_by(ctx.history, candidate);
                    let hearts_taken = if has_qs_taken {
                        (opp_pts - 13.0).max(0.0)
                    } else {
                        opp_pts
                    };

                    let h_len = ctx.history.len();
                    let won_last_two = h_len >= 2
                        && ctx.history[h_len - 1].winner as usize == candidate
                        && ctx.history[h_len - 2].winner as usize == candidate;
                    let vol_spade_grab = Self::voluntary_spade_grab(ctx.history, candidate);

                    let protecting =
                        Self::is_protecting_lead(my, ctx.match_scores, ctx.target_score);
                    let trigger = if protecting {
                        (w.moon_stop_pts_trigger - 2.0).max(12.0)
                    } else {
                        w.moon_stop_pts_trigger
                    };

                    let low_pass_tell = ctx.received_from == Some(candidate)
                        && ctx.received.len() == 3
                        && ctx.received.iter().all(|c| c.rank_u8() <= 7);

                    // Monotone once opp_pts >= 15: never drop out of StopMoon if won_last_two flipped on a 0-pt trick!
                    let monotone_high_pts = opp_pts >= 15.0
                        && (trigger <= 15.0
                            || Self::ever_won_two_consecutive(ctx.history, candidate)
                            || vol_spade_grab);

                    if opp_pts >= trigger
                        || monotone_high_pts
                        || hearts_taken >= w.moon_stop_early_hearts
                        || (has_qs_taken && (won_last_two || vol_spade_grab))
                        || (won_last_two && hearts_taken >= 2.0)
                        || (low_pass_tell && (won_last_two || opp_pts >= 2.0))
                    {
                        ctx.stop_moon_scale.set(sm_scale);
                        return PlayMode::StopMoon(candidate);
                    }

                    // Tier-2 early caution: WatchMoon (protect boss stoppers, break tempo, don't suicide Q♠)
                    if has_qs_taken
                        || (won_last_two && opp_pts >= 1.0)
                        || (low_pass_tell && opp_pts >= 1.0)
                    {
                        return PlayMode::WatchMoon(candidate);
                    }
                }
            }
        } else if ctx.moon_possible {
            // Even before any points are scored, a blatant 3-low-card moon pass (all <= 9, e.g. 5C 7H 9H
            // or 3C 2D 6S) combined with the passer winning tricks warrants WatchMoon caution!
            if let Some(passer) = ctx.received_from {
                if passer != my
                    && ctx.received.len() == 3
                    && ctx.received.iter().all(|c| c.rank_u8() <= 7)
                {
                    let h_len = ctx.history.len();
                    let passer_won_recent = h_len >= 1
                        && ctx.history[h_len - 1].winner as usize == passer;
                    if passer_won_recent || h_len >= 2 {
                        return PlayMode::WatchMoon(passer);
                    }
                }
            }
        }

        // 2. Disciplined Exact Loser-Count ShootMoon Gate
        let all_pts: u8 =
            ctx.hand_points[0] + ctx.hand_points[1] + ctx.hand_points[2] + ctx.hand_points[3];
        if ctx.live_moon_cand == Some(my) || all_pts == 0 {
            let my_pts = ctx.hand_points[my];
            let rem_pts = ctx.remaining_points_in_deck();
            if rem_pts == 0 {
                return PlayMode::Normal;
            }

            let my_h = ctx.hand.suit_mask(Suit::Hearts);
            let unseen_higher_hearts = match my_h.highest_in_suit(Suit::Hearts) {
                Some(hi) => ctx.unseen_hearts.count_above(Suit::Hearts, hi.rank_u8()),
                None => ctx.unseen_hearts.len(),
            };
            let losers = Self::unavoidable_losers(ctx);

            // Already deep in a live moon with realistic run-out: NEVER abort and throw away a locked moon!
            if my_pts >= 18 && unseen_higher_hearts <= 1 {
                return PlayMode::ShootMoon;
            }
            if my_pts >= 14 && unseen_higher_hearts == 0 && losers <= 1 {
                return PlayMode::ShootMoon;
            }

            // Hard-reject only truly hopeless moon attempts; let smooth loser penalty & moon_shoot_threshold
            // control the exact risk-reward frontier!
            if rem_pts >= 3 && my_pts < 14 && unseen_higher_hearts >= 2 {
                return PlayMode::Normal;
            }
            if rem_pts >= 5 && losers >= 5 {
                return PlayMode::Normal;
            }

            let mut m_score = Self::moon_hand_potential(ctx.hand)
                + (my_pts as f64) * 0.9
                - (losers as f64) * 1.45;
            if unseen_higher_hearts == 0 && !my_h.is_empty() {
                m_score += 3.0;
            }
            if losers == 0 && unseen_higher_hearts == 0 {
                m_score += 5.0;
            }
            let mut moon_hp = [0u8; 4];
            moon_hp[my] = 26;
            let moon_win_u = crate::core::hand_outcome_utility_with_rules(
                ctx.match_scores,
                moon_hp,
                ctx.target_score,
                ctx.objective,
                ctx.allow_moon_minus_26,
            )[my] as f64
                * ctx.obj_scale;
            let moon_gain = (moon_win_u - ctx.u_before_100()).clamp(0.0, 60.0);
            let moon_fail_u = marginal_point_value_for(
                my,
                my,
                12,
                ctx.match_scores,
                ctx.hand_points,
                ctx.target_score,
                ctx.objective,
            ) as f64
                * ctx.obj_scale;
            let gain_adj = ((moon_gain - 18.0) / 14.0).clamp(-1.8, 2.5);
            let fail_pen = ((-moon_fail_u - 12.0) / 10.0).clamp(0.0, 2.2);
            let desp = Self::desperation(my, ctx.match_scores, ctx.target_score);
            let thresh = w.moon_shoot_threshold - desp * 3.0 - gain_adj + fail_pen;
            if m_score >= thresh {
                return PlayMode::ShootMoon;
            }
        }

        PlayMode::Normal
    }

    pub fn score_play(&self, view: &PlayerView, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let ctx = PlayCtx::from_view(view, &self.w);
        if matches!(mode, PlayMode::StopMoon(_)) {
            self.detect_mode_ctx(&ctx);
        }
        self.score_play_ctx(&ctx, card, mode)
    }

    pub(crate) fn root_priors(&self, view: &PlayerView) -> (PlayMode, [(f64, &'static str); 52]) {
        let ctx = PlayCtx::from_view(view, &self.w);
        let mode = self.detect_mode_ctx(&ctx);
        let mut priors = [(f64::NEG_INFINITY, ""); 52];
        for card in view.legal_moves().iter() {
            priors[card.index()] = self.score_play_ctx(&ctx, card, mode);
        }
        (mode, priors)
    }

    #[inline]
    fn score_play_ctx(&self, ctx: &PlayCtx, card: Card, mode: PlayMode) -> (f64, &'static str) {
        match ctx.lead_suit {
            None => self.score_lead_ctx(ctx, card, mode),
            Some(lead_suit) => {
                if card.suit() == lead_suit {
                    self.score_follow_ctx(ctx, card, lead_suit, mode)
                } else {
                    self.score_slough_ctx(ctx, card, mode)
                }
            }
        }
    }

    pub(crate) fn policy_scores(&self, view: &PlayerView) -> [f32; 52] {
        let ctx = PlayCtx::from_view(view, &self.w);
        let mode = self.detect_mode_ctx(&ctx);
        let mut scores = [f32::NEG_INFINITY; 52];
        for c in view.legal_moves().iter() {
            scores[c.index()] = self.score_play_ctx(&ctx, c, mode).0 as f32;
        }
        scores
    }

    /// Fast zero-copy direct `&HandState` rollout policy for `GrandmasterBot v4`:
    /// avoids copying the 200-byte `PlayerView` (`history: [CompletedTrick; 13]`),
    /// exits immediately on forced singletons, and caches base utility + marginal point deltas
    /// once per decision. Produces identical play decisions to `choose_play(&state.view_for(seat))`.
    #[inline]
    pub fn choose_play_from_state(&self, state: &HandState, seat: usize) -> Card {
        let hand = state.hands[seat];
        let lead_suit = state.lead_suit();
        let legal = crate::core::rules::legal_moves_with_profile(
            hand, lead_suit, state.trick_idx, state.hearts_broken, state.qs_breaks_hearts);
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        let ctx = PlayCtx::from_state(state, seat, &self.w);
        self.choose_play_with_ctx(&ctx, legal)
    }

    #[inline]
    fn choose_play_with_ctx(&self, ctx: &PlayCtx, legal: CardSet) -> Card {
        let mode = self.detect_mode_ctx(ctx);
        let mut best_card = legal.first().unwrap();
        let mut best_score = f64::NEG_INFINITY;
        for c in legal.iter() {
            let (s, _) = self.score_play_ctx(ctx, c, mode);
            if s > best_score {
                best_score = s;
                best_card = c;
            }
        }
        best_card
    }

    fn score_lead_ctx(&self, ctx: &PlayCtx, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let w = &self.w;
        let suit = card.suit();
        let rank = card.rank_u8() as f64;
        let unseen = ctx.unseen;
        let unseen_suit = unseen.suit_mask(suit);
        let unseen_suit_len = unseen_suit.len() as f64;
        let unseen_higher = unseen.count_above(suit, card.rank_u8()) as f64;
        let unseen_lower = unseen.count_below(suit, card.rank_u8()) as f64;

        let mut void_opps = 0u32;
        for s in 0..4 {
            if s != ctx.seat && ctx.is_void(s, suit) {
                void_opps += 1;
            }
        }

        if mode == PlayMode::ShootMoon {
            // Early stealth duck: if trick_idx <= 4 and we have exactly 1 clean non-heart loser,
            // duck it cleanly BEFORE cashing aces and stranding it (or broadcasting our moon)!
            let allow_stealth =
                ctx.trick_idx <= 4 && (!ctx.hearts_broken || ctx.hand_points[ctx.seat] <= 4);
            if allow_stealth {
                if let Some(stealth) = Self::find_single_stealth_loser(ctx) {
                    if card == stealth {
                        return (w.moon_off_win_trick_bonus + 14.0, "moon-stealth-duck-lead");
                    }
                }
            }

            let mut s = 0.0;
            if unseen_higher == 0.0 {
                s += w.moon_off_win_trick_bonus + rank * 0.4;
                if suit == Suit::Hearts {
                    s += 6.5;
                } else if suit == Suit::Spades && ctx.qs_still_out && card.rank_u8() >= 11 {
                    s += 8.5;
                } else if ctx.hand.suit_len(suit) >= 3 {
                    s += 4.5;
                }
            } else {
                s += w.moon_off_stealth_duck - rank * 0.8;
                if card.is_queen_spades() {
                    // Never stealth-duck Q♠ into unseen A♠/K♠ when K♠ or a non-point loser is available!
                    s -= 35.0;
                }
                if suit == Suit::Hearts {
                    s -= 14.0;
                }
                if suit == Suit::Spades && ctx.qs_still_out && !ctx.hand.has_qs() {
                    if card.rank_u8() < 10
                        && (ctx.unseen.contains(Card::ACE_SPADES)
                            || ctx.unseen.contains(Card::KING_SPADES))
                    {
                        s -= 8.0;
                    } else {
                        // Never lead a non-boss spade into lone unseen Q♠ during a moon shot!
                        s -= 28.0;
                    }
                }
            }
            return (s, "moon-lead");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let sm_scale = ctx.stop_moon_scale.get() as f64;
            if suit == Suit::Hearts {
                // ONLY award moon_def_kill_bonus to the BOSS heart (unseen_higher == 0)!
                if unseen_higher == 0.0 {
                    s += w.moon_def_kill_bonus * sm_scale + 20.0;
                } else {
                    // Non-boss heart: prefer LOW hearts (NEVER crash J♥ into shooter's A♥/K♥!)
                    s += 4.0 - rank * 1.5;
                    if ctx.is_void(shooter, Suit::Hearts) {
                        s -= 8.0;
                    }
                }
            } else if !ctx.is_void(shooter, suit) {
                let defender_void =
                    (0..4).any(|p| p != ctx.seat && p != shooter && ctx.is_void(p, suit));
                if defender_void {
                    // Lead side suit where shooter follows and a fellow defender is void to paint a heart!
                    s += 28.0 - rank * 0.4;
                    if unseen_higher == 0.0 {
                        // Even better if we guarantee winning so the void defender can safely paint us!
                        s += 10.0;
                    }
                } else if unseen_higher > 0.0 {
                    s += 14.0 - rank * 0.7;
                } else {
                    s += 5.0 - rank * 0.3;
                }
                if card.is_queen_spades() {
                    s -= 50.0;
                }
            } else {
                // Avoid leading into shooter's void!
                s -= 24.0;
                if card.is_queen_spades() {
                    s -= 50.0;
                }
            }
            return (s, "stop-moon-lead");
        }

        // --- Normal / WatchMoon / Score-Aware Endgame Lead ---
        let watched_shooter = match mode {
            PlayMode::WatchMoon(s) => Some(s),
            _ => None,
        };
        let mut score = 0.0f64;
        let mut tag = "safe-lead";

        let p_win_lead = if unseen_suit_len > 0.0 {
            unseen_lower / unseen_suit_len
        } else {
            1.0
        };

        if suit == Suit::Spades && ctx.qs_still_out {
            if card.rank_u8() < 10 {
                // Fixed no-op check: count OTHER opponents (excluding known Q♠ holder) void in Spades!
                let mut other_spade_voids = 0u32;
                for s in 0..4 {
                    if s != ctx.seat
                        && Some(s) != ctx.known_qs_holder
                        && ctx.is_void(s, Suit::Spades)
                    {
                        other_spade_voids += 1;
                    }
                }
                let bleed_mult = match other_spade_voids {
                    0 => 1.0,
                    1 => 0.80,
                    _ => 0.35,
                };
                let has_as = ctx.hand.contains(Card::ACE_SPADES);
                let has_ks = ctx.hand.contains(Card::KING_SPADES);
                let ak_cnt = (has_as as u32) + (has_ks as u32);
                if ak_cnt == 0 {
                    score += (w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale)
                        * bleed_mult;
                    tag = "bleed-spades";
                } else if w.lead_strip_ak_guard_pen != 0.0 {
                    // Guard-aware spade bleed: NEVER strip our last guard(s) for A♠/K♠!
                    let low_spades =
                        (ctx.hand.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
                    if low_spades <= ak_cnt {
                        score += w.lead_strip_ak_guard_pen;
                        tag = "preserve-ak-guard";
                    } else if low_spades == ak_cnt + 1 {
                        score += ((w.lead_bleed_spades_bonus
                            + rank * w.lead_high_bleed_spade_scale)
                            * 0.45
                            - 2.5)
                            * bleed_mult;
                        tag = "cautious-bleed-spades";
                    } else {
                        score += (w.lead_bleed_spades_bonus
                            + rank * w.lead_high_bleed_spade_scale
                            - 3.0)
                            * bleed_mult;
                        tag = "guarded-bleed-spades";
                    }
                } else {
                    score += (w.lead_bleed_spades_bonus + rank * w.lead_high_bleed_spade_scale
                        - 4.5)
                        * bleed_mult;
                    tag = "bleed-spades";
                }
            } else {
                score += w.lead_ak_spade_qs_out_pen;
                tag = "ak-spade-risk";
            }
        } else if card.is_queen_spades() {
            {
                let bare_qs = ctx.hand.suit_len(Suit::Spades) == 1;
                let ak_unseen =
                    ctx.unseen.contains(Card::ACE_SPADES) || ctx.unseen.contains(Card::KING_SPADES);
                let has_clean_side_exit = ctx.hand.iter().any(|c| {
                    c.suit() != Suit::Spades && (c.suit() != Suit::Hearts || ctx.hearts_broken) && {
                        let uh = ctx.unseen.count_above(c.suit(), c.rank_u8());
                        let ul = ctx.unseen.count_below(c.suit(), c.rank_u8());
                        uh >= 1 && (ul == 0 || (uh >= 2 && ul <= 3))
                    }
                });
                if !(bare_qs && ak_unseen && !has_clean_side_exit)
                    && !(ak_unseen && unseen_lower == 0.0)
                {
                    score += w.lead_qs_dump_avoid;
                    tag = "avoid-lead-qs";
                } else {
                    if unseen_lower == 0.0 {
                        score += 18.0;
                    } else {
                        score += (1.0 - p_win_lead) * 12.0 - 4.0 * p_win_lead;
                    }
                    tag = "lead-bare-qs-into-ak";
                }
            }
        }

        // Q♠-holder void-hunting lead bonus: when holding vulnerable Q♠ (<= 2 guards),
        // aggressively lead low cards from 1–2 card side suits to create an escape void!
        if ctx.hand.has_qs() && (suit == Suit::Clubs || suit == Suit::Diamonds) {
            let low_spades = (ctx.hand.suit_bits(Suit::Spades) & ((1u16 << 10) - 1)).count_ones();
            let my_len = ctx.hand.suit_len(suit);
            if low_spades <= 2 && (my_len == 1 || my_len == 2) && rank <= 5.0 && unseen_higher >= 1.0
            {
                let bonus = w.lead_qs_holder_void_hunt_bonus + if my_len == 1 { 1.0 } else { 0.0 };
                score += bonus;
                tag = "qs-holder-void-hunt";
            }
        }

        score += rank * w.lead_rank_penalty;

        // Orthogonal sign-clamped lead features:
        // p_win_lead = unseen_lower / unseen_suit_len (clamped <= 0.0)
        // suit_freshness = unseen_suit_len (clamped >= 0.0)
        score += p_win_lead * w.lead_unseen_lower_penalty;
        score += unseen_suit_len * w.lead_suit_freshness_bonus;

        if unseen_suit.is_empty() {
            score -= 15.0;
            if ctx.qs_still_out {
                score -= 20.0;
            }
        }

        let mut qs_void_threat = false;
        if void_opps > 0 && ctx.qs_still_out {
            for s in 0..4 {
                if s != ctx.seat && ctx.is_void(s, suit) && !ctx.is_void(s, Suit::Spades) {
                    if ctx.known_qs_holder.map(|h| h == s).unwrap_or(true) {
                        qs_void_threat = true;
                    }
                }
            }
        }

        let live_moon_risk = watched_shooter.is_some()
            || ctx
                .live_moon_cand
                .map(|c| c != ctx.seat && ctx.hand_points[c] >= 5)
                .unwrap_or(false);

        // Guaranteed-Duck Void Flush (Endgame-Aware!):
        // When max_live >= target_score - 18:
        // - If NOT 1st place and non-void opponent eating points is a bust threat, DISABLE/INVERT flush!
        // - If 1st place and non-void opponent is a bust threat, BOOST flushing onto them!
        let guaranteed_duck = unseen_lower == 0.0 && unseen_higher >= 1.0;
        if guaranteed_duck && void_opps > 0 && w.lead_flush_void_duck_bonus != 0.0 && !live_moon_risk
        {
            if qs_void_threat || ctx.hearts_broken {
                let mut flush_bonus = if qs_void_threat {
                    w.lead_flush_void_duck_bonus
                } else {
                    w.lead_flush_void_duck_bonus * 0.45
                };
                let mut flush_tag = if qs_void_threat {
                    "flush-qs-void"
                } else {
                    "flush-hearts-void"
                };

                if i32::from(ctx.max_live) >= i32::from(ctx.target_score.saturating_sub(18)) {
                    let flush_pts: u8 = if qs_void_threat { 13 } else { 3 };
                    let i_am_first = ctx.base_scores[ctx.seat] == ctx.min_live;
                    let mut nv_cnt = 0u32;
                    let mut avg_util = 0.0f64;
                    for s in 0..4 {
                        if s != ctx.seat && !ctx.is_void(s, suit) {
                            avg_util += ctx.marginal_100(s, flush_pts);
                            nv_cnt += 1;
                        }
                    }
                    if nv_cnt > 0 {
                        avg_util /= nv_cnt as f64;
                    }
                    if !i_am_first && avg_util < -3.0 {
                        flush_bonus = -w.lead_flush_void_duck_bonus * 1.5 + (avg_util * 0.4).max(-14.0);
                        flush_tag = "avoid-flush-bust";
                    } else if i_am_first && avg_util > 5.0 {
                        flush_bonus = flush_bonus * 1.75 + (avg_util * 0.25).min(12.0);
                        flush_tag = "endgame-flush-bust";
                    }
                }

                score += flush_bonus;
                tag = flush_tag;
            }
        } else {
            score += (void_opps as f64) * w.lead_void_opp_penalty;
            if qs_void_threat {
                score += w.lead_void_qs_risk_penalty;
            }
        }

        // Moon-prevention: avoid leading into a live/watched moon candidate's void suit!
        let moon_void_target = watched_shooter.or_else(|| {
            ctx.live_moon_cand
                .filter(|&c| c != ctx.seat && ctx.hand_points[c] >= 5)
        });
        if let Some(cand) = moon_void_target {
            if ctx.is_void(cand, suit) {
                score += w.lead_live_moon_void_pen;
            }
        }

        if ctx.received.suit_len(suit) >= 2 && ctx.trick_idx <= 6 {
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
            if watched_shooter.is_some() && unseen_higher > 0.0 && rank >= 7.0 {
                score -= 5.0;
            }
        }

        if suit != Suit::Hearts
            && ctx.hand.suit_len(suit) == 1
            && rank <= 5.0
            && void_opps == 0
            && unseen_higher >= 1.0
        {
            score += w.lead_short_suit_exit_bonus;
        }

        if unseen_higher >= 2.0 && unseen_lower == 0.0 {
            score += w.lead_guaranteed_duck_bonus;
        }

        (score, tag)
    }

    fn score_follow_ctx(
        &self,
        ctx: &PlayCtx,
        card: Card,
        lead_suit: Suit,
        mode: PlayMode,
    ) -> (f64, &'static str) {
        let w = &self.w;
        let (cur_winner, best_rank, trick_pts) = ctx.trick_status.unwrap();
        let rank = card.rank_u8();
        let beats_current = rank > best_rank;
        let is_4th = ctx.trick_len == 3;
        let unseen = ctx.unseen;
        let unseen_higher = unseen.count_above(lead_suit, rank);

        if mode == PlayMode::ShootMoon {
            // If trick_pts > 0 && !beats_current, the moon DIES on this trick!
            // Delegate immediately to Normal damage-control logic instead of flat -55.0!
            if trick_pts > 0 && !beats_current {
                let can_overtake = ctx
                    .hand
                    .highest_in_suit(lead_suit)
                    .map(|hi| hi.rank_u8() > best_rank)
                    .unwrap_or(false);
                let (norm_s, norm_tag) =
                    self.score_follow_normal_ctx(ctx, card, lead_suit, PlayMode::Normal);
                let adj = if can_overtake { norm_s - 45.0 } else { norm_s };
                return (adj, norm_tag);
            }

            let mut s = 0.0;
            if is_4th {
                if beats_current {
                    if trick_pts > 0 || card.is_penalty() {
                        s += w.moon_off_win_trick_bonus * 2.0 + (trick_pts as f64) * 3.0;
                        s -= (rank as f64) * 0.25;
                    } else {
                        s += if ctx.trick_idx <= 3 {
                            w.moon_off_stealth_duck
                        } else {
                            w.moon_off_win_trick_bonus * 0.8
                        };
                    }
                } else {
                    s += w.moon_off_stealth_duck - (rank as f64) * 0.4;
                }
            } else if beats_current {
                if unseen_higher == 0 {
                    s += w.moon_off_win_trick_bonus + (trick_pts as f64) * 2.0;
                } else {
                    s += w.moon_off_win_trick_bonus * 0.4 + (rank as f64) * 0.5;
                }
            } else {
                s -= (rank as f64) * 0.5;
            }
            return (s, "moon-follow");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let trick_has_pts = trick_pts > 0 || card.is_penalty();
            let shooter_behind = (0..ctx.n_behind).any(|i| ctx.behind[i] == shooter);
            let shooter_can_beat_later = shooter_behind && !ctx.is_void(shooter, lead_suit);

            let has_boss_heart_stopper = ctx
                .hand
                .highest_in_suit(Suit::Hearts)
                .map(|hi| ctx.unseen_hearts.count_above(Suit::Hearts, hi.rank_u8()) == 0)
                .unwrap_or(false);
            let mut trick_has_qs = card.is_queen_spades();
            for i in 0..(ctx.trick_len as usize) {
                if ctx.trick_cards[i].is_queen_spades() {
                    trick_has_qs = true;
                    break;
                }
            }
            let qs_stopper_pen = if trick_has_qs && has_boss_heart_stopper {
                -12.0
            } else {
                0.0
            };

            // Never dump Q♠ to the shooter or where shooter sits behind and can overtake!
            if card.is_queen_spades()
                && !beats_current
                && (cur_winner == shooter || shooter_can_beat_later)
            {
                return (-80.0, "stop-moon-hold-qs");
            }

            let sm_scale = ctx.stop_moon_scale.get() as f64;
            if is_4th {
                if trick_has_pts {
                    if cur_winner == shooter {
                        if beats_current {
                            s += w.moon_def_kill_bonus * sm_scale - (rank as f64) * 0.2
                                + qs_stopper_pen;
                        } else {
                            // Keep highest heart stopper if we can't overtake!
                            s -= (rank as f64) * 2.2;
                        }
                    } else if !beats_current {
                        // Fellow defender wins a point trick -> MOON DEAD!
                        s += w.moon_def_kill_bonus * sm_scale + (rank as f64) * 0.4;
                    } else {
                        s += w.moon_def_kill_bonus * sm_scale * 0.45 - (trick_pts as f64) * 1.5
                            + qs_stopper_pen;
                    }
                } else if cur_winner == shooter && beats_current {
                    s += 22.0 * sm_scale + (rank as f64) * 0.3;
                } else if !beats_current {
                    s += 8.0 + (rank as f64) * 0.3;
                }
            } else if trick_has_pts {
                if cur_winner != shooter && !shooter_can_beat_later {
                    // Fellow defender ALREADY winning AND shooter already played or is void: DUCK!
                    if !beats_current {
                        s += w.moon_def_kill_bonus * sm_scale + (rank as f64) * 0.4;
                    } else {
                        s += w.moon_def_kill_bonus * sm_scale * 0.40 - (trick_pts as f64) * 1.5
                            + qs_stopper_pen;
                    }
                } else if beats_current {
                    s += w.moon_def_kill_bonus * sm_scale * 0.75
                        + (rank as f64) * 1.4
                        + qs_stopper_pen;
                    if unseen_higher == 0 {
                        s += 12.0;
                    }
                } else if cur_winner != shooter {
                    s += 12.0;
                } else {
                    s -= (rank as f64) * 2.0;
                }
            } else if cur_winner == shooter && beats_current {
                s += 18.0 * sm_scale + (rank as f64) * 0.5;
            } else if !beats_current && cur_winner != shooter {
                s += 12.0;
            } else if beats_current && shooter_can_beat_later {
                s += 10.0 * sm_scale + (rank as f64) * 0.5;
            } else {
                s -= (rank as f64) * 0.5;
            }
            return (s, "stop-moon-follow");
        }

        self.score_follow_normal_ctx(ctx, card, lead_suit, mode)
    }

    fn score_follow_normal_ctx(
        &self,
        ctx: &PlayCtx,
        card: Card,
        lead_suit: Suit,
        mode: PlayMode,
    ) -> (f64, &'static str) {
        let w = &self.w;
        let eg_mult = ctx.eg_mult;
        let (cur_winner, best_rank, trick_pts) = ctx.trick_status.unwrap();
        let rank = card.rank_u8();
        let beats_current = rank > best_rank;
        let is_4th = ctx.trick_len == 3;
        let unseen = ctx.unseen;
        let unseen_higher = unseen.count_above(lead_suit, rank);

        let watched_shooter = match mode {
            PlayMode::WatchMoon(s) => Some(s),
            _ => None,
        };

        let mut void_behind = 0u32;
        let mut non_void_behind = 0u32;
        let mut qs_behind_risk = false;

        for i in 0..ctx.n_behind {
            let s = ctx.behind[i];
            if ctx.is_void(s, lead_suit) {
                void_behind += 1;
            } else {
                non_void_behind += 1;
            }
            if ctx.qs_still_out && !ctx.is_void(s, Suit::Spades) {
                if ctx.known_qs_holder.map(|h| h == s).unwrap_or(true) {
                    qs_behind_risk = true;
                }
            }
        }

        let mut score = 0.0f64;
        let mut tag = "follow";
        let pts_scale = w.follow_win_pts_scale * eg_mult;

        // Bare-Q♠ strand penalty: holding Q♠ with only 1 other spade (A♠/K♠),
        // winning with A♠/K♠ leaves bare Q♠ with no void exits!
        let bare_qs_strand_pen = if lead_suit == Suit::Spades
            && ctx.hand.has_qs()
            && ctx.hand.suit_len(Suit::Spades) == 2
            && rank >= 11
            && beats_current
            && ctx.hand.suit_len(Suit::Clubs) > 0
            && ctx.hand.suit_len(Suit::Diamonds) > 0
        {
            -14.0
        } else {
            0.0
        };

        if card.is_queen_spades() {
            if best_rank > 10 {
                let util_delta = ctx.marginal_100(cur_winner, 13);
                // Mirror endgame bust-guard from score_slough!
                let mut base_bonus = if util_delta < -4.0 {
                    0.0
                } else {
                    w.follow_qs_dump_on_ak_bonus
                };
                // Avoid gifting Q♠ to a watched/live moon candidate or a 2nd-seat K♠/A♠ jumper when safer card exists!
                let has_other_spade = ctx.hand.suit_len(Suit::Spades) > 1;
                let cur_winner_won_prev = !ctx.history.is_empty()
                    && ctx.history[ctx.history.len() - 1].winner as usize == cur_winner;
                let second_seat_ak_jumper = ctx.trick_len >= 2
                    && ctx.trick_cards[1].suit() == Suit::Spades
                    && ctx.trick_cards[1].rank_u8() >= 11
                    && cur_winner == ((ctx.trick_leader + 1) & 3)
                    && ctx.moon_possible
                    && (ctx.hand_points[cur_winner] >= 1 || cur_winner_won_prev);
                let live_moon_winner = watched_shooter == Some(cur_winner)
                    || (ctx.live_moon_cand == Some(cur_winner) && ctx.hand_points[cur_winner] >= 2);
                let avoid_gift = has_other_spade && (live_moon_winner || second_seat_ak_jumper);
                if avoid_gift {
                    base_bonus = 0.0;
                    score -= 28.0;
                }
                score += base_bonus + util_delta * w.slough_target_utility_scale * eg_mult;
                if util_delta < -10.0 {
                    score -= 35.0;
                    return (score, "hold-qs-dont-end-game");
                }
                return (
                    score,
                    if avoid_gift {
                        "avoid-gift-qs-moon-jumper"
                    } else {
                        "dump-qs-on-ak"
                    },
                );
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
                score += bare_qs_strand_pen;
                if total_pts == 0 {
                    score += (rank as f64) * w.follow_4th_clean_shed + w.follow_4th_clean_lead_cost;
                    if watched_shooter == Some(cur_winner) && !card.is_queen_spades() {
                        score += 5.5;
                    }
                    if lead_suit == Suit::Spades && ctx.qs_still_out && rank >= 11 {
                        score += w.follow_4th_clean_spade_ak;
                        tag = "free-shed-ak-spade";
                    } else if ctx.trick_idx == 0 {
                        // Trick-0 safe-exit check: penalize winning Trick 0 with vulnerable Q♠, unguarded A♠/K♠, or no low exit!
                        let safe_exit = Self::has_safe_trick1_exit(ctx.hand.without(card));
                        if !safe_exit {
                            score -= 4.5;
                            tag = "trick0-unsafe-lead";
                        } else if card == Card::ACE_CLUBS {
                            score += 2.5;
                            tag = "win-trick1-ac";
                        } else {
                            tag = "4th-clean-shed";
                        }
                    } else {
                        tag = "4th-clean-shed";
                    }
                } else {
                    let util_delta = ctx.marginal_100(ctx.seat, total_pts);
                    score += util_delta * pts_scale;
                    if watched_shooter == Some(cur_winner)
                        && !card.is_queen_spades()
                        && total_pts <= 2
                    {
                        score += 4.0;
                    }
                    if !card.is_queen_spades() {
                        score += (rank as f64) * w.follow_overtake_4th_shed;
                    } else {
                        score -= 45.0;
                    }
                    tag = "4th-forced-take";
                }
            } else {
                let util_delta = ctx.marginal_100(cur_winner, total_pts);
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
        if ctx.trick_idx > 0 {
            if lead_suit == Suit::Hearts {
                exp_pts += non_void_behind as f64;
            }
            if lead_suit == Suit::Spades && ctx.qs_still_out {
                if rank >= 11 && !beats_current {
                    // K♠ under A♠ in 2nd/3rd seat: FREE shed of K♠!
                    score += w.follow_4th_clean_spade_ak;
                    tag = "free-shed-ks-under-as";
                } else if qs_behind_risk {
                    if rank >= 11 && beats_current {
                        score += w.follow_2nd3rd_ak_qs_pen;
                        exp_pts += 11.5;
                        tag = "avoid-ak-into-qs";
                    } else if best_rank >= 11 && !beats_current {
                        score += 6.5;
                    }
                }
            }
            if void_behind > 0 {
                exp_pts += (void_behind as f64) * w.follow_void_behind_risk;
                if qs_behind_risk {
                    for i in 0..ctx.n_behind {
                        let s = ctx.behind[i];
                        if ctx.is_void(s, lead_suit) && !ctx.is_void(s, Suit::Spades) {
                            if ctx.known_qs_holder.map(|h| h == s).unwrap_or(true) {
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
                let util_delta = ctx.marginal_100(cur_winner, trick_pts);
                if util_delta < -6.0 {
                    duck_bonus = 0.0;
                }
                score += util_delta * pts_scale * 0.65;
            }
            score += duck_bonus + (rank as f64) * w.follow_duck_high_bonus;
            if tag == "follow" {
                tag = "duck-high";
            }
        } else {
            score += bare_qs_strand_pen;
            // Fix 0-pt bust hallucination: when exp_pts < 0.25, my_cost = 0.0 (NEVER clamp 0.0 up to 1!)
            let my_cost = if exp_pts < 0.25 {
                0.0f64
            } else {
                ctx.marginal_100(ctx.seat, exp_pts.round().clamp(1.0, 26.0) as u8)
            };

            if exp_pts <= 0.25 && ctx.trick_idx == 0 {
                score += (rank as f64) * w.trick0_shed_rank_bonus;
                let safe_exit = Self::has_safe_trick1_exit(ctx.hand.without(card));
                if !safe_exit {
                    score -= win_prob * 6.5;
                    tag = "trick0-avoid-lead";
                } else {
                    tag = "trick0-shed";
                }
            } else {
                score += win_prob * (my_cost * pts_scale - 1.5);
                if exp_pts <= 0.25
                    && watched_shooter == Some(cur_winner)
                    && !card.is_queen_spades()
                {
                    score += 4.0 * win_prob;
                }
                // Overtake regime split:
                // win_prob >= 0.99 => guaranteed to win anyway => shed HIGHEST card!
                // win_prob < 0.99  => uncertain overtake => prefer LOWER card (follow_overtake_low_pref <= 0)!
                if win_prob >= 0.99 {
                    if !card.is_queen_spades() {
                        score += (rank as f64) * w.follow_overtake_4th_shed;
                    }
                } else if exp_pts > 0.5 {
                    score += (rank as f64) * w.follow_overtake_low_pref * win_prob;
                } else {
                    score += (rank as f64) * 0.65 * (1.0 - win_prob);
                }
                if lead_suit == Suit::Spades && ctx.qs_still_out && rank < 10 {
                    score += 6.0 + (rank as f64) * 0.50;
                    tag = "safe-spade-under-qs";
                }
            }
        }

        (score, tag)
    }

    fn score_slough_ctx(&self, ctx: &PlayCtx, card: Card, mode: PlayMode) -> (f64, &'static str) {
        let w = &self.w;
        let eg_mult = ctx.eg_mult;
        let (cur_winner, _best_rank, trick_pts) = ctx.trick_status.unwrap();
        let lead_suit = ctx.lead_suit.unwrap();
        let rank = card.rank_u8() as f64;
        let suit = card.suit();

        if mode == PlayMode::ShootMoon {
            let mut s = 0.0;
            if card.is_penalty() {
                s -= 100.0;
            } else {
                let unseen_higher = ctx.unseen.count_above(suit, card.rank_u8());
                let suit_len = ctx.hand.suit_len(suit);
                let my_masters = Self::count_masters_in_suit(ctx.hand, ctx.unseen, suit);
                let unseen_suit_len = ctx.unseen.suit_len(suit);
                let is_running_boss_suit = suit_len >= 3
                    && my_masters >= 2
                    && my_masters >= unseen_suit_len.saturating_sub(1);

                s += 15.0 - rank * 1.4;
                if suit_len == 1 && unseen_higher > 0 {
                    // Voiding a non-boss singleton is far better than pitching from a running boss suit (A-K-Q-J-2)!
                    s += 12.0;
                } else if suit_len == 1 {
                    s -= 6.0;
                } else if unseen_higher == 0 {
                    s -= 18.0;
                } else if is_running_boss_suit {
                    s -= 4.5;
                }
            }
            return (s, "moon-slough");
        }

        if let PlayMode::StopMoon(shooter) = mode {
            let mut s = 0.0;
            let sm_scale = ctx.stop_moon_scale.get() as f64;
            let is_4th = ctx.trick_len == 3;
            let winner_is_defender = cur_winner != shooter;
            let shooter_can_overtake = (0..ctx.n_behind)
                .any(|i| ctx.behind[i] == shooter && !ctx.is_void(shooter, lead_suit));

            if winner_is_defender && (is_4th || !shooter_can_overtake) {
                if card.is_heart() {
                    // Dump HIGHEST heart to kill the moon AND clear a future high-heart loser!
                    s += w.moon_def_feed_non_shooter * sm_scale + rank * 0.65;
                    return (s, "paint-defender-kill-moon");
                }
                if card.is_queen_spades() {
                    s += w.moon_def_feed_non_shooter * sm_scale * 0.9;
                    return (s, "paint-qs-kill-moon");
                }
            } else {
                // Shooter is winning (or sits behind us and can overtake)! NEVER feed Q♠ or hearts!
                if card.is_queen_spades() {
                    return (-95.0, "hold-qs-from-shooter");
                }
                if card.is_heart() {
                    if let Some(hi_h) = ctx.hand.highest_in_suit(Suit::Hearts) {
                        if card == hi_h {
                            return (w.moon_def_keep_high_heart - 15.0, "hold-moon-stopper");
                        }
                    }
                    return (-32.0 - rank * 1.5, "avoid-feed-shooter-heart");
                }
            }
            // Non-penalty slough in StopMoon: PROTECT boss stoppers (unseen_higher == 0, e.g. A♦/A♠/A♣/boss K)
            // and guarded 2nd-highest stoppers so we never hand the shooter a free run-out!
            let unseen_higher = ctx.unseen.count_above(suit, card.rank_u8());
            let suit_len = ctx.hand.suit_len(suit);
            if !ctx.is_void(shooter, suit) {
                if unseen_higher == 0 {
                    return (-38.0 - rank * 0.5, "stop-moon-keep-boss-stopper");
                }
                if unseen_higher == 1 && suit_len >= 2 {
                    return (-18.0 - rank * 0.3, "stop-moon-keep-guard-stopper");
                }
            }
            s -= rank * 0.8;
            return (s, "stop-moon-slough");
        }

        // --- Normal / WatchMoon / Score-Aware Endgame Slough ---
        let watched_shooter = match mode {
            PlayMode::WatchMoon(s) => Some(s),
            _ => None,
        };
        let mut score = 0.0f64;
        let tag;
        let target_scale = w.slough_target_utility_scale * eg_mult;

        if card.is_queen_spades() {
            let util_delta = ctx.marginal_100(cur_winner, 13);
            let feeds_watched_shooter = watched_shooter
                .map(|sh| {
                    cur_winner == sh
                        || (0..ctx.n_behind)
                            .any(|i| ctx.behind[i] == sh && !ctx.is_void(sh, lead_suit))
                })
                .unwrap_or(false);
            if feeds_watched_shooter {
                score += util_delta * target_scale - 45.0;
                return (score, "hold-qs-from-watched-moon");
            }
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

        if suit == Suit::Spades
            && ctx.qs_still_out
            && (card == Card::ACE_SPADES || card == Card::KING_SPADES)
        {
            score += w.slough_ak_spade_qs_out + rank * 0.5;
            if watched_shooter.is_some() && ctx.unseen.suit_len(Suit::Spades) <= 4 {
                score -= 16.0;
            }
            if ctx.hand.suit_len(Suit::Spades) == 1 {
                score += w.slough_create_void_bonus;
            }
            return (score, "dump-ak-spade");
        }

        if suit == Suit::Hearts {
            let util_delta = ctx.marginal_100(cur_winner, 1);

            // Boss-Heart Protection in Normal & WatchMoon:
            let h_len = ctx.history.len();
            let cur_winner_streak = h_len >= 2
                && ctx.history[h_len - 1].winner as usize == cur_winner
                && ctx.history[h_len - 2].winner as usize == cur_winner;
            let live_cand_threat = match ctx.live_moon_cand {
                Some(cand) if cand != ctx.seat => {
                    cand == cur_winner
                        || (0..ctx.n_behind)
                            .any(|i| ctx.behind[i] == cand && !ctx.is_void(cand, lead_suit))
                }
                _ => false,
            };
            let streak_threat =
                cur_winner_streak && (ctx.hand_points[cur_winner] as u16 + trick_pts as u16) >= 1;
            let threat_on_trick = ctx.moon_possible && (live_cand_threat || streak_threat);

            let unseen_hearts_above = ctx.unseen_hearts.count_above(Suit::Hearts, card.rank_u8());
            let is_my_highest_heart = ctx.hand.highest_in_suit(Suit::Hearts) == Some(card);
            let protect_stopper = threat_on_trick && is_my_highest_heart && unseen_hearts_above <= 1;

            // Endgame bust-guard + boss-heart stopper protection:
            let heart_base = if util_delta < -0.15 || protect_stopper {
                0.0
            } else {
                w.slough_heart_base
            };
            score += heart_base
                + rank * w.slough_heart_rank_scale
                + util_delta * target_scale * if util_delta < -0.15 { 3.0 } else { 1.0 };

            // Heart-vulnerability-scaled break-hearts cost:
            // penalizes breaking hearts if we hold unguarded high hearts (>= T♥),
            // REWARDS breaking hearts if our remaining hand is void or all low (<= 6♥)!
            if !ctx.hearts_broken {
                let vuln = Self::my_heart_vulnerability(ctx.hand.without(card));
                score += w.slough_break_hearts_pen * vuln;
            }

            if protect_stopper {
                score -= 35.0;
                if ctx.live_moon_cand == Some(cur_winner)
                    && ctx.hand_points[cur_winner] >= 3
                    && unseen_hearts_above == 0
                {
                    score += w.slough_boss_heart_to_scorer * 0.5;
                }
                tag = "protect-moon-stopper";
            } else {
                // If an opponent is the live moon candidate and a FELLOW DEFENDER is winning safely
                // (shooter already played or is void), dumping a heart KILLS the moon immediately!
                let kills_opp_moon = match ctx.live_moon_cand {
                    Some(sh) if sh != ctx.seat && cur_winner != sh => {
                        let sh_behind_can_follow = (0..ctx.n_behind)
                            .any(|i| ctx.behind[i] == sh && !ctx.is_void(sh, lead_suit));
                        ctx.trick_len == 3 || !sh_behind_can_follow
                    }
                    _ => false,
                };
                if kills_opp_moon {
                    score += 14.0;
                    tag = "paint-defender-kill-moon";
                } else {
                    if ctx.moon_possible
                        && card.rank_u8() >= 11
                        && ctx.hand.suit_len(Suit::Hearts) == 1
                    {
                        score += w.slough_keep_stopper_pen;
                    }
                    // WatchMoon directional heart sloughing: avoid feeding watched shooter!
                    if let Some(sh) = watched_shooter {
                        if cur_winner == sh {
                            score -= 6.0;
                        }
                    }
                    tag = "dump-heart";
                }
            }
        } else {
            score += rank * w.slough_side_rank_scale;
            if ctx.hand.suit_len(suit) == 1 {
                score += w.slough_create_void_bonus;
                tag = "slough-void";
            } else {
                tag = "slough-high";
            }
        }

        (score, tag)
    }

    pub fn choose_pass_with_objective(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
    ) -> [Card; 3] {
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        debug_assert_eq!(n, 13);

        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);
        let eg =
            Self::endgame_pass_marginals_for(seat, pass_dir, match_scores, target_score, objective);

        let mut best_score = f64::NEG_INFINITY;
        let mut best_triple = [cards[0], cards[1], cards[2]];

        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (s, _) = self.evaluate_pass_candidate_inner(
                        kept,
                        pass_mask,
                        pass_dir,
                        desp,
                        protecting,
                        eg,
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
        match_scores: [i16; 4],
        target_score: u16,
    ) -> [Card; 3] {
        self.choose_pass_with_objective(
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            MatchObjective::WinnerTakeAll,
        )
    }

    fn choose_pass_for(&self, view: PassView) -> [Card; 3] {
        self.choose_pass_with_objective(
            view.seat,
            view.hand,
            view.pass_dir,
            view.match_scores,
            view.target_score,
            view.objective,
        )
    }

    fn choose_play(&self, view: &PlayerView) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        let ctx = PlayCtx::from_view(view, &self.w);
        self.choose_play_with_ctx(&ctx, legal)
    }

    fn explain_pass(
        &self,
        seat: usize,
        hand: CardSet,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
    ) -> Vec<PassEval> {
        self.explain_pass_for(PassView {
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
        })
    }

    fn explain_pass_for(&self, view: PassView) -> Vec<PassEval> {
        let PassView {
            seat,
            hand,
            pass_dir,
            match_scores,
            target_score,
            objective,
            ..
        } = view;
        let mut cards = [Card::TWO_CLUBS; 13];
        let mut n = 0usize;
        for c in hand.iter() {
            cards[n] = c;
            n += 1;
        }
        let desp = Self::desperation(seat, match_scores, target_score);
        let protecting = Self::is_protecting_lead(seat, match_scores, target_score);
        let eg =
            Self::endgame_pass_marginals_for(seat, pass_dir, match_scores, target_score, objective);

        let mut evals = Vec::with_capacity(286);
        for i in 0..11 {
            let bi = cards[i].bit();
            for j in (i + 1)..12 {
                let bij = bi | cards[j].bit();
                for k in (j + 1)..13 {
                    let pass_mask = CardSet(bij | cards[k].bit());
                    let kept = CardSet(hand.0 & !pass_mask.0);
                    let (s, is_moon) = self.evaluate_pass_candidate_inner(
                        kept,
                        pass_mask,
                        pass_dir,
                        desp,
                        protecting,
                        eg,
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
        let ctx = PlayCtx::from_view(view, &self.w);
        let mode = self.detect_mode_ctx(&ctx);
        let mut evals = Vec::with_capacity(legal.len() as usize);
        for c in legal.iter() {
            let (s, tag) = self.score_play_ctx(&ctx, c, mode);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Rank;

    fn card(suit: Suit, rank: Rank) -> Card {
        Card::new(suit, rank)
    }

    fn cards(list: &[(Suit, Rank)]) -> CardSet {
        let mut s = CardSet::EMPTY;
        for &(su, r) in list {
            s.insert(Card::new(su, r));
        }
        s
    }

    fn base_view(seat: usize, hand: CardSet, played: CardSet) -> PlayerView {
        PlayerView {
            seat,
            hand,
            initial_hand: hand,
            pass_dir: PassDirection::Hold,
            passed_out: CardSet::EMPTY,
            passed_to: None,
            received: CardSet::EMPTY,
            received_from: None,
            played,
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0u8; 4],
            hand_sizes: [hand.len() as u8; 4],
            only_penalty_trick0: [false; 4],
            trick_idx: 4,
            trick_leader: seat,
            trick_cards: [Card::TWO_CLUBS; 4],
            trick_len: 0,
            hearts_broken: false,
            hand_points: [0; 4],
            match_scores: [0; 4],
            target_score: 100,
            allow_moon_minus_26: false,
            qs_breaks_hearts: false,
            objective: crate::core::rules::MatchObjective::WinnerTakeAll,
            history: [CompletedTrick::default(); 13],
            history_len: 0,
        }
    }

    #[test]
    fn lead_thresholds_handle_full_score_range() {
        assert!(HeuristicBot::is_protecting_lead(0, [0, 5000, 2, 3], 5000));
        assert!(!HeuristicBot::is_protecting_lead(
            0,
            [0, 5000, 2, 3],
            u16::MAX
        ));
        assert!(HeuristicBot::desperation(0, [0; 4], 0).is_finite());
    }

    #[test]
    fn test_shoot_moon_leads_ks_before_qs_into_unseen_as() {
        let bot = HeuristicBot::gen8();
        // Match 13 Hand 0 from v4_diff_gen7_vs_gm.json:
        // K♠ Q♠ | A♥ K♥ Q♥ T♥ 9♥ 4♥ 2♥ with A♠ unseen and hearts not broken.
        let hand = cards(&[
            (Suit::Spades, Rank::King),
            (Suit::Spades, Rank::Queen),
            (Suit::Hearts, Rank::Ace),
            (Suit::Hearts, Rank::King),
            (Suit::Hearts, Rank::Queen),
            (Suit::Hearts, Rank::Ten),
            (Suit::Hearts, Rank::Nine),
            (Suit::Hearts, Rank::Four),
            (Suit::Hearts, Rank::Two),
        ]);
        // 16 non-heart/non-spade cards already played in tricks 0..3; A♠ remains unseen!
        let mut played = CardSet::EMPTY;
        for r in [
            Rank::Two,
            Rank::Three,
            Rank::Four,
            Rank::Five,
            Rank::Six,
            Rank::Seven,
            Rank::Eight,
            Rank::Nine,
        ] {
            played.insert(card(Suit::Clubs, r));
            played.insert(card(Suit::Diamonds, r));
        }
        let mut view = base_view(0, hand, played);
        view.trick_idx = 4;
        view.hearts_broken = false;

        assert_eq!(bot.detect_mode(&view), PlayMode::ShootMoon);
        let choice = bot.choose_play(&view);
        assert_eq!(
            choice,
            Card::KING_SPADES,
            "ShootMoon must lead K♠ before Q♠ into unseen A♠, got {choice}"
        );

        // Also if holding Q♠ + a non-point loser (3♣) without K♠, never stealth-duck Q♠!
        let hand2 = hand
            .without(Card::KING_SPADES)
            .with(card(Suit::Clubs, Rank::Three));
        let mut view2 = base_view(0, hand2, played.without(card(Suit::Clubs, Rank::Three)));
        view2.trick_idx = 4;
        view2.hearts_broken = false;
        let (s_qs, _) = bot.score_play(&view2, Card::QUEEN_SPADES, PlayMode::ShootMoon);
        let (s_3c, _) = bot.score_play(&view2, card(Suit::Clubs, Rank::Three), PlayMode::ShootMoon);
        assert!(
            s_3c > s_qs,
            "Non-point loser 3♣ ({s_3c:.2}) must beat Q♠ ({s_qs:.2}) in ShootMoon"
        );
    }

    #[test]
    fn test_shoot_moon_early_single_spade_stealth_duck() {
        let bot = HeuristicBot::gen8();
        // Match 117 Hand 10 from v4_diff_gen7_vs_gm.json:
        // A♣ K♣ | A♦ K♦ | J♠ | A♥ K♥ Q♥ J♥ 6♥ 3♥ 2♥ with A♠, K♠, Q♠ unseen.
        let hand = cards(&[
            (Suit::Clubs, Rank::Ace),
            (Suit::Clubs, Rank::King),
            (Suit::Diamonds, Rank::Ace),
            (Suit::Diamonds, Rank::King),
            (Suit::Spades, Rank::Jack),
            (Suit::Hearts, Rank::Ace),
            (Suit::Hearts, Rank::King),
            (Suit::Hearts, Rank::Queen),
            (Suit::Hearts, Rank::Jack),
            (Suit::Hearts, Rank::Six),
            (Suit::Hearts, Rank::Three),
            (Suit::Hearts, Rank::Two),
        ]);
        let played = cards(&[
            (Suit::Clubs, Rank::Two),
            (Suit::Clubs, Rank::Three),
            (Suit::Clubs, Rank::Four),
            (Suit::Clubs, Rank::Five),
        ]);
        let mut view = base_view(0, hand, played);
        view.trick_idx = 1;
        view.hearts_broken = false;

        assert_eq!(bot.detect_mode(&view), PlayMode::ShootMoon);
        let choice = bot.choose_play(&view);
        assert_eq!(
            choice,
            Card::JACK_SPADES,
            "Must stealth-duck J♠ early before cashing aces and stranding it, got {choice}"
        );

        // Even at trick 3 after an opponent pitched 1 heart onto A♦ (hearts_broken=true, my_pts=1):
        let hand3 = hand
            .without(Card::ACE_CLUBS)
            .without(card(Suit::Diamonds, Rank::Ace));
        let played3 = played
            .with(Card::ACE_CLUBS)
            .with(card(Suit::Clubs, Rank::Six))
            .with(card(Suit::Clubs, Rank::Seven))
            .with(card(Suit::Clubs, Rank::Eight))
            .with(card(Suit::Diamonds, Rank::Ace))
            .with(card(Suit::Diamonds, Rank::Two))
            .with(card(Suit::Diamonds, Rank::Three))
            .with(card(Suit::Hearts, Rank::Five));
        let mut view3 = base_view(0, hand3, played3);
        view3.trick_idx = 3;
        view3.hearts_broken = true;
        view3.hand_points = [1, 0, 0, 0];
        assert_eq!(bot.detect_mode(&view3), PlayMode::ShootMoon);
        assert_eq!(
            bot.choose_play(&view3),
            Card::JACK_SPADES,
            "Must still duck J♠ at trick 3 instead of cashing A♥ first"
        );
    }

    #[test]
    fn test_stop_moon_utility_gate_allows_winning_opp_moon() {
        let bot = HeuristicBot::gen8();
        // Match 5 Hand 12 from v4_diff_gen7_vs_gm.json:
        // Seat 0 at 59, Seat 1 (candidate, 8 pts) at 95, Seat 2 at 67, Seat 3 at 91.
        // If Seat 1 runs the moon: [85, 95, 93, 117] -> Seat 0 wins 100%!
        let hand = cards(&[
            (Suit::Clubs, Rank::Five),
            (Suit::Diamonds, Rank::Queen),
            (Suit::Diamonds, Rank::Jack),
            (Suit::Diamonds, Rank::Nine),
            (Suit::Diamonds, Rank::Two),
            (Suit::Spades, Rank::Three),
            (Suit::Spades, Rank::Two),
        ]);
        let mut view = base_view(0, hand, CardSet::EMPTY);
        view.trick_idx = 6;
        view.trick_leader = 2;
        view.trick_cards[0] = card(Suit::Diamonds, Rank::Three);
        view.trick_cards[1] = card(Suit::Diamonds, Rank::Ten);
        view.trick_len = 2;
        view.hearts_broken = true;
        view.hand_points = [0, 8, 0, 0];
        view.match_scores = [59, 95, 67, 91];

        let mode = bot.detect_mode(&view);
        assert_eq!(
            mode,
            PlayMode::Normal,
            "Must NOT enter StopMoon when opponent's moon gives us 100% match win!"
        );
        let choice = bot.choose_play(&view);
        assert_eq!(
            choice,
            card(Suit::Diamonds, Rank::Nine),
            "Should duck with 9♦ rather than jumping Q♦, got {choice}"
        );

        // Contrast: when opponent's moon hurts us ([68, 70, 80, 90]), StopMoon MUST trigger!
        view.match_scores = [68, 70, 80, 90];
        let (mode, priors) = bot.root_priors(&view);
        assert_eq!(mode, PlayMode::StopMoon(1));
        for ev in bot.explain_play(&view) {
            assert_eq!(ev.score, priors[ev.card.index()].0);
            assert_eq!(ev.score, bot.score_play(&view, ev.card, mode).0);
        }
    }

    #[test]
    fn test_mid_hand_marginal_no_bust_cliff_hallucination() {
        let bot = HeuristicBot::gen8();
        // Match 15 Hand 12 from v4_diff_gen7_vs_gm.json:
        // [72, 70, 77, 93], hand_pts=[0,0,0,0] (26 pts remain, 13 hearts unplayed!),
        // trick 5: 5♠ 3♠ K♠ (Seat 3 winning), Seat 0 holds Q♠ 2♠.
        let hand = cards(&[
            (Suit::Clubs, Rank::Nine),
            (Suit::Diamonds, Rank::Queen),
            (Suit::Spades, Rank::Queen),
            (Suit::Spades, Rank::Two),
            (Suit::Hearts, Rank::Jack),
            (Suit::Hearts, Rank::Four),
            (Suit::Hearts, Rank::Three),
            (Suit::Hearts, Rank::Two),
        ]);
        let mut view = base_view(0, hand, CardSet::EMPTY);
        view.trick_idx = 5;
        view.trick_leader = 1;
        view.trick_cards[0] = card(Suit::Spades, Rank::Five);
        view.trick_cards[1] = card(Suit::Spades, Rank::Three);
        view.trick_cards[2] = Card::KING_SPADES;
        view.trick_len = 3;
        view.hand_points = [0, 0, 0, 0];
        view.match_scores = [72, 70, 77, 93];

        let ctx = PlayCtx::from_view(&view, &bot.w);
        let m_mid = ctx.marginal(3, 13);
        assert!(
            m_mid > -10.0,
            "Mid-hand smoothed marginal(3, 13) should not hallucinate -37 bust cliff, got {m_mid}"
        );
        let choice = bot.choose_play(&view);
        assert_eq!(
            choice,
            Card::QUEEN_SPADES,
            "Should dump Q♠ on K♠ mid-hand with 13 hearts left instead of holding Q♠, got {choice}"
        );

        // Late-hand contrast: when 0 hearts remain (hand_points = [4, 3, 3, 3], rem_pts = 13),
        // dumping Q♠ on Seat 3 really DOES end the match with Seat 1 winning!
        view.hand_points = [4, 3, 3, 3];
        let ctx_late = PlayCtx::from_view(&view, &bot.w);
        let m_late = ctx_late.marginal(3, 13);
        assert!(
            m_late < -10.0,
            "Late-hand marginal(3, 13) with 0 hearts left must detect real match loss, got {m_late}"
        );
    }

    #[test]
    fn test_bare_singleton_qs_lead_drops_flat_avoid_into_unseen_ak() {
        let bot = HeuristicBot::gen8();
        // Bare singleton Q♠ with A♠ unseen as the last unseen spade, and no clean side exit:
        let hand = cards(&[
            (Suit::Spades, Rank::Queen),
            (Suit::Diamonds, Rank::Ace),
            (Suit::Diamonds, Rank::King),
            (Suit::Hearts, Rank::Ace),
            (Suit::Hearts, Rank::King),
        ]);
        // Play all spades except Q♠ and A♠
        let mut played = CardSet::EMPTY;
        for r in 0..10u8 {
            played.insert(Card::from_index(26 + r));
        }
        played.insert(Card::KING_SPADES);

        let mut view = base_view(0, hand, played);
        view.trick_idx = 8;
        view.hearts_broken = true;
        view.hand_points = [2, 3, 4, 0];

        let (s_qs, tag) = bot.score_play(&view, Card::QUEEN_SPADES, PlayMode::Normal);
        assert_eq!(
            tag, "lead-bare-qs-into-ak",
            "Expected bare Q♠ tag, got {tag}"
        );
        assert!(
            s_qs > -10.0,
            "Bare Q♠ into lone unseen A♠ must not receive -31.10 penalty, got {s_qs}"
        );
        assert_eq!(bot.choose_play(&view), Card::QUEEN_SPADES);

        // When holding a clean side exit (2♣) and lower spades remain unseen, still avoid leading Q♠:
        let hand_with_exit = hand.with(Card::TWO_CLUBS);
        let played_with_low = played
            .without(card(Suit::Spades, Rank::Two))
            .without(card(Suit::Spades, Rank::Three));
        let mut view_exit = base_view(0, hand_with_exit, played_with_low);
        view_exit.trick_idx = 8;
        view_exit.hearts_broken = true;
        view_exit.hand_points = [2, 3, 4, 0];
        let (_, tag_exit) = bot.score_play(&view_exit, Card::QUEEN_SPADES, PlayMode::Normal);
        assert_eq!(tag_exit, "avoid-lead-qs");
    }

    #[test]
    fn test_gen8_weights_and_pass_archetypes_cap_and_ql() {
        let w7 = HeuristicWeights::gen7_champion();
        let w8 = HeuristicWeights::gen8_champion();
        assert!(
            w7.lead_rank_penalty > 0.0,
            "gen7_champion must stay untouched"
        );
        assert!(
            w8.lead_rank_penalty < 0.0,
            "gen8 lead_rank_penalty must be negative"
        );
        assert!(
            w8.moon_shoot_threshold >= 13.0,
            "gen8 moon_shoot_threshold must be tightened"
        );

        let bot = HeuristicBot::gen8();
        // Hand with enough defensive variety to produce >= 16 archetypes
        let hand = cards(&[
            (Suit::Clubs, Rank::Ace),
            (Suit::Clubs, Rank::Ten),
            (Suit::Clubs, Rank::Five),
            (Suit::Clubs, Rank::Two),
            (Suit::Diamonds, Rank::King),
            (Suit::Diamonds, Rank::Nine),
            (Suit::Diamonds, Rank::Three),
            (Suit::Spades, Rank::Queen),
            (Suit::Spades, Rank::Jack),
            (Suit::Spades, Rank::Four),
            (Suit::Hearts, Rank::King),
            (Suit::Hearts, Rank::Eight),
            (Suit::Hearts, Rank::Four),
        ]);
        let view = PassView {
            seat: 0, hand, pass_dir: PassDirection::Across, match_scores: [55, 45, 70, 72],
            target_score: 75, objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: true, qs_breaks_hearts: true,
        };
        let ranked = bot.explain_pass_for(view);
        assert_eq!(ranked[0].cards, bot.choose_pass_for(view));
        let pairwise = PassView { objective: MatchObjective::PlayOkPairwise, ..view };
        let other = bot.explain_pass_for(pairwise);
        assert_eq!(other[0].cards, bot.choose_pass_for(pairwise));
        assert!(ranked.iter().any(|p| other.iter().any(|q| p.cards == q.cards && (p.score - q.score).abs() > 1e-6)));

        let arch = bot.score_pass_archetypes(hand, PassDirection::Left, [0; 4], 0, 100);
        assert!(
            arch.len() >= 16 && arch.len() <= 24,
            "score_pass_archetypes must supply >= 16 (<= 24) candidates for gm-ultra, got {}",
            arch.len()
        );

        // Hand where best moon kept hand has ql == 4 or 5 (passes_moon_structural_gate allows ql <= 5)
        let moon_hand = cards(&[
            (Suit::Hearts, Rank::Ace),
            (Suit::Hearts, Rank::King),
            (Suit::Hearts, Rank::Jack),
            (Suit::Hearts, Rank::Ten),
            (Suit::Hearts, Rank::Nine),
            (Suit::Hearts, Rank::Six),
            (Suit::Spades, Rank::Ace),
            (Suit::Spades, Rank::Nine),
            (Suit::Diamonds, Rank::King),
            (Suit::Diamonds, Rank::Eight),
            (Suit::Clubs, Rank::Three),
            (Suit::Clubs, Rank::Four),
            (Suit::Clubs, Rank::Five),
        ]);
        let arch_moon =
            bot.score_pass_archetypes(moon_hand, PassDirection::Left, [65, 20, 20, 20], 0, 100);
        assert!(
            arch_moon.iter().any(|(_, tag, _)| *tag == "moon"),
            "score_pass_archetypes must include moon candidates with ql <= 5: {:?}",
            arch_moon
        );
    }

    #[cfg(feature = "native")]
    #[test]
    #[ignore]
    fn bench_gen8_vs_gen7_unseen() {
        use crate::arena::{run_challenger_benchmark, run_diagnostics};

        let gen8 = HeuristicBot::gen8();
        let gen7 = HeuristicBot::gen7();
        // 600 sets = 2,400 unseen 4-seat rotated matches (seed != tuning seed)
        let rep = run_challenger_benchmark(&gen8, &gen7, 600, 100, 20261208);
        rep.print_report();

        let diag7 = run_diagnostics(&gen7, &gen7, 1500, 20261208);
        let diag8 = run_diagnostics(&gen8, &gen7, 1500, 20261208);
        println!(
            "Gen7 self-diag: hands={} moons_made={} failed_moons={} ({:.2}%) avg_pts={:.3}",
            diag7.total_hands,
            diag7.moons_made,
            diag7.failed_moon_attempts,
            100.0 * diag7.failed_moon_attempts as f64 / diag7.total_hands.max(1) as f64,
            diag7.avg_pts_by_pass_dir.iter().sum::<f64>() / 4.0
        );
        println!(
            "Gen8 vs Gen7 diag: hands={} moons_made={} failed_moons={} ({:.2}%) avg_pts={:.3}",
            diag8.total_hands,
            diag8.moons_made,
            diag8.failed_moon_attempts,
            100.0 * diag8.failed_moon_attempts as f64 / diag8.total_hands.max(1) as f64,
            diag8.avg_pts_by_pass_dir.iter().sum::<f64>() / 4.0
        );
        assert!(
            rep.stats.elo_delta > 0.0,
            "Gen 8 must beat Gen 7 in unseen duplicate self-play, got Elo {:+.1}",
            rep.stats.elo_delta
        );
    }
}
