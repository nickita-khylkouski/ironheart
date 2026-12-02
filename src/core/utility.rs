use crate::core::rules::{match_winner, score_hand};

/// Smooth, accurate 100-point CardGames.io match win-probability / utility estimator.
///
/// Captures ALL critical 100-point endgame dynamics:
/// 1. Exact terminal win/loss when >= 1 player reaches `target_score` with a unique minimum.
/// 2. Tie-continuation handling when leaders are tied at >= `target_score`.
/// 3. Smooth nonlinear win-probability estimation as scores approach 100:
///    - Being in 1st place (lowest score) becomes exponentially more valuable as max_score -> 100.
///    - Pushing the high scorer over 100 is GREAT when you are 1st, and CATASTROPHIC when you are 2nd/3rd/4th!
///    - Feeding points to the current 1st-place leader is far more valuable than feeding points to 4th place.
#[inline]
pub fn match_scores_utility(scores: [u16; 4], target_score: u16) -> [f32; 4] {
    // Check terminal match state first
    if let Some(winner) = match_winner(scores, target_score) {
        let mut u = [0.0f32; 4];
        u[winner] = 100.0;
        return u;
    }

    let max_s = scores[0].max(scores[1]).max(scores[2]).max(scores[3]);
    let min_s = scores[0].min(scores[1]).min(scores[2]).min(scores[3]);

    // Estimate expected remaining hands before match ends.
    // On average the highest scorer gains ~9-11 pts/hand.
    let dist_to_end = if max_s >= target_score {
        // Already >= 100 but tied for first: typically ends in 1 more hand!
        6.0f32
    } else {
        ((target_score - max_s) as f32).max(4.0)
    };

    // Standard deviation of future cumulative score differences scales with sqrt(remaining hands).
    // Roughly 1 hand has ~7.5 pts std dev in score diff; scale smoothly.
    let est_hands_left = (dist_to_end / 10.5).max(0.55);
    let sigma = (est_hands_left.sqrt() * 11.5).max(5.5);

    // Softmin over scores with temperature = sigma approximates win probability!
    let mut weights = [0.0f32; 4];
    let mut sum_w = 0.0f32;
    for i in 0..4 {
        let diff = (scores[i] - min_s) as f32;
        let w = (-diff / sigma).exp();
        weights[i] = w;
        sum_w += w;
    }

    // Blend win-probability (0..100) with a tiny tie-breaker on negative raw score
    // so early game (0-0-0-0) still strongly prefers 0 pts over 1 pt cleanly.
    let inv_sum = 100.0 / sum_w.max(1e-6);
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let win_prob_pct = weights[i] * inv_sum;
        // Small linear score term (~0.15 per point) prevents flat gradients when far behind
        let score_tiebreak = -0.18 * (scores[i] as f32 - min_s as f32);
        out[i] = win_prob_pct + score_tiebreak;
    }
    out
}

/// Evaluate complete end-of-hand utility `[f32; 4]` given pre-hand `match_scores`
/// and raw `hand_points` (applying Shoot the Moon automatically).
#[inline]
pub fn hand_outcome_utility(
    match_scores: [u16; 4],
    raw_hand_points: [u8; 4],
    target_score: u16,
) -> [f32; 4] {
    let (scored, _moon) = score_hand(raw_hand_points);
    let mut next_scores = [0u16; 4];
    for i in 0..4 {
        next_scores[i] = match_scores[i] + scored[i] as u16;
    }
    match_scores_utility(next_scores, target_score)
}

/// Marginal utility delta for `my_seat` if `target_seat` takes `delta_pts` penalty points right now
/// (holding current hand_points fixed, ignoring moon flip).
/// Positive means GOOD for `my_seat`, negative means BAD for `my_seat`.
#[inline]
pub fn marginal_point_value(
    my_seat: usize,
    target_seat: usize,
    delta_pts: u8,
    match_scores: [u16; 4],
    hand_points: [u8; 4],
    target_score: u16,
) -> f32 {
    if delta_pts == 0 {
        return 0.0;
    }
    let mut base = [0u16; 4];
    for i in 0..4 {
        base[i] = match_scores[i] + hand_points[i] as u16;
    }
    let u_before = match_scores_utility(base, target_score)[my_seat];
    let mut after = base;
    after[target_seat] += delta_pts as u16;
    let u_after = match_scores_utility(after, target_score)[my_seat];
    u_after - u_before
}
