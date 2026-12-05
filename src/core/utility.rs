use std::collections::BTreeMap;

use crate::core::rules::{match_is_terminal, match_winner, pairwise_payoff, score_hand, MatchObjective};

/// Non-uniform 4D grid axes for Exact Empirical Markov DP match win-probability lookup.
///
/// Canonical sorted scores `a <= b <= c <= d` map to:
/// - `r  = target_score - d`, clamped at 0 and at the table's max axis (100)
/// - `g1 = b - a` (gap from 1st to 2nd)
/// - `d2 = c - b` (gap from 2nd to 3rd)
/// - `d3 = d - c` (gap from 3rd to 4th)
///
/// Hearts hand outcomes are always `0..26` points, so these distances are fed
/// to the LUT *unscaled*: match utility is translation-invariant, NOT
/// scale-invariant. Multiplying by `100/target_score` (the old 75pt bug) would
/// pretend a 75pt game moves 33% faster per hand.
pub const R_AXIS: [u16; 16] = [0, 1, 2, 4, 6, 9, 12, 16, 20, 26, 33, 42, 52, 65, 80, 100];
pub const G1_AXIS: [u16; 14] = [0, 1, 2, 4, 6, 9, 12, 16, 21, 27, 35, 45, 60, 80];
pub const D2_AXIS: [u16; 10] = [0, 1, 3, 6, 10, 15, 22, 32, 45, 70];
pub const D3_AXIS: [u16; 8] = [0, 2, 5, 10, 18, 28, 42, 70];

const NR: usize = R_AXIS.len();
const NG1: usize = G1_AXIS.len();
const ND2: usize = D2_AXIS.len();
const ND3: usize = D3_AXIS.len();

const STRIDE_D3: usize = 1;
const STRIDE_D2: usize = ND3;
const STRIDE_G1: usize = ND2 * ND3;
const STRIDE_R: usize = NG1 * ND2 * ND3;

const TOTAL_CELLS: usize = NR * STRIDE_R;

/// Exact byte length of `utility_table.bin` (`16 * 14 * 10 * 8 * 6 = 107_520` bytes).
pub const UTILITY_TABLE_BYTES: usize = TOTAL_CELLS * 6;

static UTILITY_TABLE: &[u8; UTILITY_TABLE_BYTES] = include_bytes!("utility_table.bin");

/// PlayOK WTA continuation table, calibrated with the same cell encoding as classic.
/// Reproduce with `calibrate-utility --bot gen7 --hands 500000 --seed 20260707
/// --objective playok_shared_first --out src/core/utility_table_shared_first.bin`.
/// GPU rules ID 3 uses these bytes, with exact 100/k terminal credit outside the LUT.
static UTILITY_TABLE_SHARED_FIRST: &[u8; UTILITY_TABLE_BYTES] =
    include_bytes!("utility_table_shared_first.bin");

/// PlayOK pairwise DP table, same geometry/quantization as `UTILITY_TABLE`
/// (107,520 bytes), calibrated with pairwise terminal payoffs.
static UTILITY_TABLE_PAIRWISE: &[u8; UTILITY_TABLE_BYTES] =
    include_bytes!("utility_table_pairwise.bin");

pub const UTILITY_TABLE_PAIRWISE_BYTES: usize = UTILITY_TABLE_BYTES;

/// All 24 permutations of `[0, 1, 2, 3]`, used for exact seat-symmetrization in Markov DP.
const PERMS_24: [[usize; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

/// Branchless 5-CAS sorting network for 4 `i16` scores, returning `(sorted_scores, seat_order)`.
#[inline(always)]
fn sort4_i16(mut s: [i16; 4]) -> ([i16; 4], [usize; 4]) {
    let mut ord = [0usize, 1, 2, 3];
    #[inline(always)]
    fn cas(s: &mut [i16; 4], ord: &mut [usize; 4], i: usize, j: usize) {
        if s[i] > s[j] {
            s.swap(i, j);
            ord.swap(i, j);
        }
    }
    cas(&mut s, &mut ord, 0, 1);
    cas(&mut s, &mut ord, 2, 3);
    cas(&mut s, &mut ord, 0, 2);
    cas(&mut s, &mut ord, 1, 3);
    cas(&mut s, &mut ord, 1, 2);
    (s, ord)
}

/// Branchless 5-CAS sorting network for 4 `i32` scores (used inside Markov DP).
#[inline(always)]
fn sort4_i32(mut s: [i32; 4]) -> ([i32; 4], [usize; 4]) {
    let mut ord = [0usize, 1, 2, 3];
    #[inline(always)]
    fn cas(s: &mut [i32; 4], ord: &mut [usize; 4], i: usize, j: usize) {
        if s[i] > s[j] {
            s.swap(i, j);
            ord.swap(i, j);
        }
    }
    cas(&mut s, &mut ord, 0, 1);
    cas(&mut s, &mut ord, 2, 3);
    cas(&mut s, &mut ord, 0, 2);
    cas(&mut s, &mut ord, 1, 3);
    cas(&mut s, &mut ord, 1, 2);
    (s, ord)
}

const fn build_const_lut<const N: usize, const M: usize>(axis: &[u16; N]) -> [(u8, f32); M] {
    let mut lut = [(0u8, 0.0f32); M];
    let mut i = 0usize;
    let mut v = 0usize;
    while v < M {
        while i + 1 < N - 1 && (axis[i + 1] as usize) <= v {
            i += 1;
        }
        let lo = axis[i] as f32;
        let hi = axis[i + 1] as f32;
        let frac = if hi > lo { (v as f32 - lo) / (hi - lo) } else { 0.0 };
        lut[v] = (i as u8, frac);
        v += 1;
    }
    lut
}

const R_LUT: [(u8, f32); 101] = build_const_lut(&R_AXIS);
const G1_LUT: [(u8, f32); 81] = build_const_lut(&G1_AXIS);
const D2_LUT: [(u8, f32); 71] = build_const_lut(&D2_AXIS);
const D3_LUT: [(u8, f32); 71] = build_const_lut(&D3_AXIS);

/// Locate interval index `lo in 0..=N-2` and local fraction `t in [0.0, 1.0]` on a sorted axis.
#[allow(dead_code)]
#[inline(always)]
fn axis_locate<const N: usize>(axis: &[u16; N], x: f32) -> (usize, f32) {
    let first = axis[0] as f32;
    if x <= first {
        return (0, 0.0);
    }
    let last = axis[N - 1] as f32;
    if x >= last {
        return (N - 2, 1.0);
    }
    let mut lo = 0usize;
    let mut hi = N - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if (axis[mid] as f32) <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = axis[lo] as f32;
    let b = axis[lo + 1] as f32;
    (lo, (x - a) / (b - a))
}

#[inline(always)]
fn lut_locate<const M: usize>(lut: &[(u8, f32); M], v: u16) -> (usize, f32) {
    let idx = (v as usize).min(M - 1);
    let (i, t) = lut[idx];
    (i as usize, t)
}

/// Decode one quantized `[u16; 3]` cell into 4 canonical rank win probabilities summing to 1.0.
#[inline(always)]
fn read_cell(table: &[u8], cell_idx: usize) -> [f32; 4] {
    let off = cell_idx * 6;
    let p0 = u16::from_le_bytes([table[off], table[off + 1]]);
    let p1 = u16::from_le_bytes([table[off + 2], table[off + 3]]);
    let p2 = u16::from_le_bytes([table[off + 4], table[off + 5]]);
    let p3 = 65535u16
        .saturating_sub(p0.saturating_add(p1))
        .saturating_sub(p2);
    const INV: f32 = 1.0 / 65535.0;
    [
        p0 as f32 * INV,
        p1 as f32 * INV,
        p2 as f32 * INV,
        p3 as f32 * INV,
    ]
}

/// Evaluate match utility against an arbitrary `UTILITY_TABLE_BYTES` table.
#[inline]
fn lookup_utility_with_table(
    table: &[u8],
    scores: [i16; 4],
    target_score: u16,
    objective: MatchObjective,
) -> [f32; 4] {
    debug_assert_eq!(table.len(), UTILITY_TABLE_BYTES);

    // Exact terminal match resolution (objective-specific).
    match objective {
        MatchObjective::WinnerTakeAll => {
            if let Some(winner) = match_winner(scores, target_score) {
                let mut u = [0.0f32; 4];
                u[winner] = 100.0;
                return u;
            }
        }
        MatchObjective::PlayOkSharedFirst => {
            if match_is_terminal(scores, target_score, objective) {
                return super::rules::first_place_shares(scores).map(|v| (100. * v) as f32);
            }
        }
        MatchObjective::PlayOkPairwise => {
            if match_is_terminal(scores, target_score, objective) {
                return pairwise_payoff(scores);
            }
        }
    }

    // Sort canonical scores: s[0] <= s[1] <= s[2] <= s[3].
    let (s, ord) = sort4_i16(scores);
    // Unscaled, translation-invariant distances. `r` is clamped by the LUT at
    // the table's max axis (100) when `target_score > 100` (or scores are far
    // below target); gaps are non-negative after sorting.
    let r = (i32::from(target_score) - i32::from(s[3])).clamp(0, i32::from(u16::MAX)) as u16;
    let g1 = (s[1] as i32 - s[0] as i32).max(0) as u16;
    let d2 = (s[2] as i32 - s[1] as i32).max(0) as u16;
    let d3 = (s[3] as i32 - s[2] as i32).max(0) as u16;

    let ((ir, tr), (ig1, tg1), (id2, td2), (id3, td3)) = (
        lut_locate(&R_LUT, r),
        lut_locate(&G1_LUT, g1),
        lut_locate(&D2_LUT, d2),
        lut_locate(&D3_LUT, d3),
    );

    // 4D Kuhn simplex (Freudenthal triangulation): sort fractional coords descending (5-CAS).
    let mut f = [tr, tg1, td2, td3];
    let mut st = [STRIDE_R, STRIDE_G1, STRIDE_D2, STRIDE_D3];
    #[inline(always)]
    fn cas_desc(f: &mut [f32; 4], st: &mut [usize; 4], i: usize, j: usize) {
        if f[i] < f[j] {
            f.swap(i, j);
            st.swap(i, j);
        }
    }
    cas_desc(&mut f, &mut st, 0, 1);
    cas_desc(&mut f, &mut st, 2, 3);
    cas_desc(&mut f, &mut st, 0, 2);
    cas_desc(&mut f, &mut st, 1, 3);
    cas_desc(&mut f, &mut st, 1, 2);

    let w0 = 1.0 - f[0];
    let w1 = f[0] - f[1];
    let w2 = f[1] - f[2];
    let w3 = f[2] - f[3];
    let w4 = f[3];

    let i0 = ir * STRIDE_R + ig1 * STRIDE_G1 + id2 * STRIDE_D2 + id3 * STRIDE_D3;
    let i1 = i0 + st[0];
    let i2 = i1 + st[1];
    let i3 = i2 + st[2];
    let i4 = i3 + st[3];

    let c0 = read_cell(table, i0);
    let c1 = read_cell(table, i1);
    let c2 = read_cell(table, i2);
    let c3 = read_cell(table, i3);
    let c4 = read_cell(table, i4);

    let mut p = [0.0f32; 4];
    let mut k = 0;
    while k < 4 {
        p[k] = w0 * c0[k] + w1 * c1[k] + w2 * c2[k] + w3 * c3[k] + w4 * c4[k];
        k += 1;
    }

    // Average win probability across tied ranks so equal scores get bit-identical values.
    let mut i = 0;
    while i < 4 {
        let mut j = i + 1;
        while j < 4 && s[j] == s[i] {
            j += 1;
        }
        if j > i + 1 {
            let mut sum = 0.0f32;
            let mut m = i;
            while m < j {
                sum += p[m];
                m += 1;
            }
            let avg = sum / (j - i) as f32;
            let mut m = i;
            while m < j {
                p[m] = avg;
                m += 1;
            }
        }
        i = j;
    }

    // Strictly bounded positive tiebreak preserving:
    // - 0.0 (terminal loss) < out[i] < 100.0 (terminal win) for EVERY live state
    // - sum(out) <= 99.80 + 4 * 0.05 = 100.0 (exact Korf shallow Max^n invariant)
    let min_s = s[0];
    let mut out = [0.0f32; 4];
    let mut k = 0;
    while k < 4 {
        let diff = f32::from(s[k]) - f32::from(min_s);
        let tb = 0.05 / (1.0 + 0.05 * diff);
        out[ord[k]] = 99.80 * p[k] + tb;
        k += 1;
    }
    out
}

/// Exact Empirical Markov DP 100-point CardGames.io match win-probability / utility estimator.
///
/// Uses a precomputed 4D non-uniform grid (`16 × 14 × 10 × 8 = 17,920` cells) with
/// 5-vertex Kuhn simplex interpolation:
/// 1. Exact terminal win/loss (`100.0` / `0.0`) when `>= 1` player reaches `target_score`
///    with a unique minimum.
/// 2. Exact sudden-death tie-continuation probabilities (`r = 0, g1 = 0`).
/// 3. Smooth nonlinear endgame & bust-help dynamics (pushing 4th place toward `target_score`
///    helps 1st place and hurts 2nd/3rd place).
/// 4. Strictly bounded live utilities in `(0.0, 100.0)` with `sum <= 100.0` for Korf Max^n pruning.
///
/// Distances are translation-invariant and are *never* rescaled by
/// `100/target_score`: a 75pt game has the same 0..26pt hand dynamics.
#[inline]
pub fn match_scores_utility(scores: [i16; 4], target_score: u16) -> [f32; 4] {
    match_scores_utility_for(scores, target_score, MatchObjective::WinnerTakeAll)
}

/// Objective-aware match utility. `PlayOkPairwise` uses the pairwise DP table
/// (terminal payoffs `[50, 33.33, 16.67, 0]`, `sum == 100`, live values in
/// `(0.0, 50.0)`), `WinnerTakeAll` uses the win-probability table.
#[inline]
pub fn match_scores_utility_for(
    scores: [i16; 4],
    target_score: u16,
    objective: MatchObjective,
) -> [f32; 4] {
    let table: &[u8] = match objective {
        MatchObjective::WinnerTakeAll => UTILITY_TABLE.as_slice(),
        MatchObjective::PlayOkSharedFirst => UTILITY_TABLE_SHARED_FIRST.as_slice(),
        MatchObjective::PlayOkPairwise => UTILITY_TABLE_PAIRWISE.as_slice(),
    };
    lookup_utility_with_table(table, scores, target_score, objective)
}

/// Evaluate complete end-of-hand utility `[f32; 4]` given pre-hand `match_scores`
/// and raw `hand_points` (applying Shoot the Moon automatically).
#[inline]
pub fn hand_outcome_utility(
    match_scores: [i16; 4],
    raw_hand_points: [u8; 4],
    target_score: u16,
) -> [f32; 4] {
    hand_outcome_utility_for(
        match_scores,
        raw_hand_points,
        target_score,
        MatchObjective::WinnerTakeAll,
    )
}

/// Objective-aware end-of-hand utility (classic moon scoring: shooter 0,
/// opponents +26).
#[inline]
pub fn hand_outcome_utility_for(
    match_scores: [i16; 4],
    raw_hand_points: [u8; 4],
    target_score: u16,
    objective: MatchObjective,
) -> [f32; 4] {
    let (scored, _moon) = score_hand(raw_hand_points);
    let mut next_scores = [0i16; 4];
    for i in 0..4 {
        next_scores[i] = match_scores[i].saturating_add(scored[i] as i16);
    }
    match_scores_utility_for(next_scores, target_score, objective)
}

pub use crate::core::rules::moon_shooter_of;

/// Next scores for the two PlayOK moon branches of `shooter`: the shooter
/// takes `-26` from self, or every opponent takes `+26`.
#[inline]
pub fn moon_branch_scores(
    match_scores: [i16; 4],
    shooter: usize,
) -> ([i16; 4], [i16; 4]) {
    let mut minus = match_scores;
    minus[shooter] = minus[shooter].saturating_sub(26);
    let mut plus = match_scores;
    for i in 0..4 {
        if i != shooter {
            plus[i] = plus[i].saturating_add(26);
        }
    }
    (minus, plus)
}

/// `(minus_26_utility, plus_26_utility)` for a moon shot by `shooter`.
#[inline]
pub fn moon_choice_utilities(
    match_scores: [i16; 4],
    shooter: usize,
    target_score: u16,
    objective: MatchObjective,
) -> ([f32; 4], [f32; 4]) {
    let (minus_scores, plus_scores) = moon_branch_scores(match_scores, shooter);
    (
        match_scores_utility_for(minus_scores, target_score, objective),
        match_scores_utility_for(plus_scores, target_score, objective),
    )
}

/// Break exact (or saturated `R_AXIS=100`) moon utility ties consistently:
/// when the shooter is leading or tied for first (`match_scores[shooter] <= min_opp`),
/// shorten the match (`+26` to opponents); when strictly trailing, lengthen the
/// match (`-26` from self) for more hands to overtake.
#[inline]
fn prefer_plus_26(
    match_scores: [i16; 4],
    shooter: usize,
    minus_u: [f32; 4],
    plus_u: [f32; 4],
) -> bool {
    let diff = plus_u[shooter] - minus_u[shooter];
    if diff > 1e-6 {
        return true;
    }
    if diff < -1e-6 {
        return false;
    }
    let min_opp = (0..4)
        .filter(|&i| i != shooter)
        .map(|i| match_scores[i])
        .min()
        .unwrap_or(match_scores[shooter]);
    match_scores[shooter] <= min_opp
}

/// Optimal PlayOK moon option for `shooter`: `-1` = `-26` from self,
/// `+1` = `+26` to opponents, whichever maximises the shooter's own
/// post-hand continuation utility.
#[inline]
pub fn choose_moon_option(
    match_scores: [i16; 4],
    shooter: usize,
    target_score: u16,
    objective: MatchObjective,
) -> i8 {
    let (minus_u, plus_u) = moon_choice_utilities(match_scores, shooter, target_score, objective);
    if prefer_plus_26(match_scores, shooter, minus_u, plus_u) {
        1
    } else {
        -1
    }
}

/// End-of-hand utility with the PlayOK moon rule. When
/// `allow_moon_minus_26` is true and `raw_hand_points` is a moon, BOTH
/// branches are evaluated with the exact DP and the shooter's
/// higher-utility branch is returned; otherwise classic scoring applies.
#[inline]
pub fn hand_outcome_utility_with_rules(
    match_scores: [i16; 4],
    raw_hand_points: [u8; 4],
    target_score: u16,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> [f32; 4] {
    if allow_moon_minus_26 {
        if let Some(shooter) = moon_shooter_of(raw_hand_points) {
            let (minus_u, plus_u) =
                moon_choice_utilities(match_scores, shooter, target_score, objective);
            return if prefer_plus_26(match_scores, shooter, minus_u, plus_u) {
                plus_u
            } else {
                minus_u
            };
        }
    }
    hand_outcome_utility_for(match_scores, raw_hand_points, target_score, objective)
}

/// Signed match-score delta for a completed hand under the active moon rule.
/// When `allow_moon_minus_26` is true and a moon was shot, uses `choose_moon_option`
/// to select the shooter's optimal `-26` (self) or `+26` (others) branch — matching
/// [`hand_outcome_utility_with_rules`].
#[inline]
pub fn scored_points_with_rules(
    match_scores: [i16; 4],
    raw_hand_points: [u8; 4],
    target_score: u16,
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> ([i16; 4], Option<usize>) {
    let (scored, moon) = score_hand(raw_hand_points);
    let mut delta = [0i16; 4];
    for i in 0..4 {
        delta[i] = scored[i] as i16;
    }
    if allow_moon_minus_26 {
        if let Some(shooter) = moon {
            delta = [0i16; 4];
            if choose_moon_option(match_scores, shooter, target_score, objective) >= 0 {
                for p in 0..4 {
                    if p != shooter {
                        delta[p] = 26;
                    }
                }
            } else {
                delta[shooter] = -26;
            }
        }
    }
    (delta, moon)
}

/// Marginal utility delta for `my_seat` if `target_seat` takes `delta_pts` penalty points right now
/// (holding current hand_points fixed, ignoring moon flip), evaluated under `objective`.
/// Positive means GOOD for `my_seat`, negative means BAD for `my_seat`.
#[inline]
pub fn marginal_point_value_for(
    my_seat: usize,
    target_seat: usize,
    delta_pts: u8,
    match_scores: [i16; 4],
    hand_points: [u8; 4],
    target_score: u16,
    objective: MatchObjective,
) -> f32 {
    if delta_pts == 0 {
        return 0.0;
    }
    let mut base = [0i16; 4];
    for i in 0..4 {
        base[i] = match_scores[i].saturating_add(hand_points[i] as i16);
    }
    let u_before = match_scores_utility_for(base, target_score, objective)[my_seat];
    let mut after = base;
    after[target_seat] = after[target_seat].saturating_add(delta_pts as i16);
    let u_after = match_scores_utility_for(after, target_score, objective)[my_seat];
    u_after - u_before
}

/// Marginal utility delta for `my_seat` if `target_seat` takes `delta_pts` penalty points right now
/// (WinnerTakeAll objective wrapper).
#[inline]
pub fn marginal_point_value(
    my_seat: usize,
    target_seat: usize,
    delta_pts: u8,
    match_scores: [i16; 4],
    hand_points: [u8; 4],
    target_score: u16,
) -> f32 {
    marginal_point_value_for(
        my_seat,
        target_seat,
        delta_pts,
        match_scores,
        hand_points,
        target_score,
        MatchObjective::WinnerTakeAll,
    )
}

// ---------------------------------------------------------------------------
// Offline / Self-Play Empirical Markov DP Calibrator
// ---------------------------------------------------------------------------

fn build_axis_lut<const N: usize>(axis: &[u16; N]) -> Vec<(usize, f64)> {
    let max_v = axis[N - 1] as usize;
    let mut lut = vec![(0usize, 0.0f64); max_v + 1];
    let mut i = 0usize;
    for (v, slot) in lut.iter_mut().enumerate() {
        while i + 1 < N - 1 && (axis[i + 1] as usize) <= v {
            i += 1;
        }
        let lo = axis[i] as f64;
        let hi = axis[i + 1] as f64;
        let frac = if hi > lo {
            (v as f64 - lo) / (hi - lo)
        } else {
            0.0
        };
        *slot = (i, frac);
    }
    lut
}

#[inline]
fn interp_2d_dp(
    v0: &[[f64; 4]],
    d2_lut: &[(usize, f64)],
    d3_lut: &[(usize, f64)],
    d2: i32,
    d3: i32,
) -> [f64; 4] {
    let max_d2 = (d2_lut.len() - 1) as i32;
    let max_d3 = (d3_lut.len() - 1) as i32;
    let (id2, t2) = if d2 >= max_d2 {
        (ND2 - 2, 1.0)
    } else if d2 <= 0 {
        (0, 0.0)
    } else {
        d2_lut[d2 as usize]
    };
    let (id3, t3) = if d3 >= max_d3 {
        (ND3 - 2, 1.0)
    } else if d3 <= 0 {
        (0, 0.0)
    } else {
        d3_lut[d3 as usize]
    };

    let base = id2 * STRIDE_D2 + id3;
    let (w0, w1, w2, p0, p1, p2) = if t2 >= t3 {
        (
            1.0 - t2,
            t2 - t3,
            t3,
            v0[base],
            v0[base + STRIDE_D2],
            v0[base + STRIDE_D2 + 1],
        )
    } else {
        (
            1.0 - t3,
            t3 - t2,
            t2,
            v0[base],
            v0[base + 1],
            v0[base + STRIDE_D2 + 1],
        )
    };

    [
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
        w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
        w0 * p0[3] + w1 * p1[3] + w2 * p2[3],
    ]
}

#[inline]
fn interp_3d_dp(
    v_slice: &[[f64; 4]],
    g1_lut: &[(usize, f64)],
    d2_lut: &[(usize, f64)],
    d3_lut: &[(usize, f64)],
    g1: i32,
    d2: i32,
    d3: i32,
) -> [f64; 4] {
    let max_g1 = (g1_lut.len() - 1) as i32;
    let max_d2 = (d2_lut.len() - 1) as i32;
    let max_d3 = (d3_lut.len() - 1) as i32;

    let (ig1, mut t1) = if g1 >= max_g1 {
        (NG1 - 2, 1.0)
    } else if g1 <= 0 {
        (0, 0.0)
    } else {
        g1_lut[g1 as usize]
    };
    let (id2, mut t2) = if d2 >= max_d2 {
        (ND2 - 2, 1.0)
    } else if d2 <= 0 {
        (0, 0.0)
    } else {
        d2_lut[d2 as usize]
    };
    let (id3, mut t3) = if d3 >= max_d3 {
        (ND3 - 2, 1.0)
    } else if d3 <= 0 {
        (0, 0.0)
    } else {
        d3_lut[d3 as usize]
    };

    let base = ig1 * STRIDE_G1 + id2 * STRIDE_D2 + id3;
    let (mut s1, mut s2, mut s3) = (STRIDE_G1, STRIDE_D2, STRIDE_D3);
    if t1 < t2 {
        std::mem::swap(&mut t1, &mut t2);
        std::mem::swap(&mut s1, &mut s2);
    }
    if t2 < t3 {
        std::mem::swap(&mut t2, &mut t3);
        std::mem::swap(&mut s2, &mut s3);
    }
    if t1 < t2 {
        std::mem::swap(&mut t1, &mut t2);
        std::mem::swap(&mut s1, &mut s2);
    }

    let w0 = 1.0 - t1;
    let w1 = t1 - t2;
    let w2 = t2 - t3;
    let w3 = t3;

    let i1 = base + s1;
    let i2 = i1 + s2;
    let i3 = i2 + s3;

    let p0 = v_slice[base];
    let p1 = v_slice[i1];
    let p2 = v_slice[i2];
    let p3 = v_slice[i3];

    [
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
        w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2],
        w0 * p0[3] + w1 * p1[3] + w2 * p2[3] + w3 * p3[3],
    ]
}

#[inline]
fn enforce_symmetry_dp(mut p: [f64; 4], g1: i32, d2: i32, d3: i32) -> [f64; 4] {
    if g1 == 0 {
        if d2 == 0 {
            if d3 == 0 {
                return [0.25, 0.25, 0.25, 0.25];
            }
            let avg = (p[0] + p[1] + p[2]) / 3.0;
            p[0] = avg;
            p[1] = avg;
            p[2] = avg;
        } else {
            let avg = 0.5 * (p[0] + p[1]);
            p[0] = avg;
            p[1] = avg;
            if d3 == 0 {
                let avg2 = 0.5 * (p[2] + p[3]);
                p[2] = avg2;
                p[3] = avg2;
            }
        }
    } else if d2 == 0 {
        if d3 == 0 {
            let avg = (p[1] + p[2] + p[3]) / 3.0;
            p[1] = avg;
            p[2] = avg;
            p[3] = avg;
        } else {
            let avg = 0.5 * (p[1] + p[2]);
            p[1] = avg;
            p[2] = avg;
        }
    } else if d3 == 0 {
        let avg = 0.5 * (p[2] + p[3]);
        p[2] = avg;
        p[3] = avg;
    }

    let sum = p[0] + p[1] + p[2] + p[3];
    if sum > 0.0 {
        let inv = 1.0 / sum;
        [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
    } else {
        [0.25, 0.25, 0.25, 0.25]
    }
}

/// Largest-remainder quantization of 4 probabilities into `[u16; 3]` such that
/// `q0 + q1 + q2 <= 65535` and `q3 = 65535 - q0 - q1 - q2` minimizes max rounding error.
#[inline]
fn quantize_probs(p: [f64; 4]) -> [u16; 3] {
    let sum = p[0] + p[1] + p[2] + p[3];
    if !sum.is_finite() || sum <= 0.0 {
        return [16384, 16384, 16384];
    }
    let mut q = [0u32; 4];
    let mut rem = [0.0f64; 4];
    let mut q_sum = 0u32;
    for i in 0..4 {
        let v = (p[i] / sum).clamp(0.0, 1.0) * 65535.0;
        let fl = v.floor();
        q[i] = fl as u32;
        rem[i] = v - fl;
        q_sum += q[i];
    }
    let deficit = 65535u32.saturating_sub(q_sum) as usize;
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| rem[b].total_cmp(&rem[a]));
    for &idx in order.iter().take(deficit) {
        q[idx] += 1;
    }
    [q[0] as u16, q[1] as u16, q[2] as u16]
}

/// Pairwise fractions (`U/100`, summing to 1) for a *sorted* score vector.
#[inline]
fn pairwise_fractions_sorted(ns: [i32; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for i in 0..4 {
        let mut acc = 0.0f64;
        for j in 0..4 {
            if i == j { continue; }
            if ns[i] < ns[j] { acc += 1.0; } else if ns[i] == ns[j] { acc += 0.5; }
        }
        out[i] = (50.0 / 3.0) * acc / 100.0;
    }
    out
}

/// Calibrate a `UTILITY_TABLE_BYTES` (107,520-byte) Markov DP utility table directly from
/// empirical hand outcomes `([u8; 4], weight)`.
///
/// Both raw moon points (`[26, 0, 0, 0]`) and already-scored moon points (`[0, 26, 26, 26]`)
/// are handled automatically. Each outcome is averaged uniformly over all 24 seat permutations:
/// - `r = 0`: exact Value Iteration on the `g1 = 0` sudden-death plane (`g1 > 0` is terminal).
/// - `r = 1..=100`: exact backward DP with Gauss-Seidel convergence for `r' == r` transitions.
/// - Extracts the 16 `R_AXIS` slices and packs `[u16; 3]` little-endian per cell.
pub fn calibrate_utility_table(outcomes: &[([u8; 4], f64)]) -> Vec<u8> {
    calibrate_utility_table_with_objective(outcomes, MatchObjective::WinnerTakeAll)
}

/// Objective-aware calibrator: same empirical outcomes / DP machinery, with
/// terminal payoffs taken from `objective` (win/loss vs pairwise rank score).
/// The PlayOK table is produced with the same Gen7 hand-outcome distribution
/// via the `calibrate-utility --objective playok_pairwise` CLI.
///
/// Under PlayOK objectives (`PlayOkSharedFirst` / `PlayOkPairwise`), enables
/// the optimal `-26` vs `+26` moon branch via [`calibrate_utility_table_with_rules`].
pub fn calibrate_utility_table_with_objective(
    outcomes: &[([u8; 4], f64)],
    objective: MatchObjective,
) -> Vec<u8> {
    let allow_moon_minus_26 = matches!(
        objective,
        MatchObjective::PlayOkSharedFirst | MatchObjective::PlayOkPairwise
    );
    calibrate_utility_table_with_rules(outcomes, objective, allow_moon_minus_26)
}

/// Rules-aware utility table calibrator. When `allow_moon_minus_26` is true,
/// moon outcomes evaluate BOTH `+26` (to the other 3 seats) and `-26` (from
/// the shooter) at every `(r, g1, d2, d3)` state, picking the shooter's higher
/// post-hand utility branch and solving the coupled `nr > r` transitions via
/// outer Gauss-Seidel value iteration.
pub fn calibrate_utility_table_with_rules(
    outcomes: &[([u8; 4], f64)],
    objective: MatchObjective,
    allow_moon_minus_26: bool,
) -> Vec<u8> {
    // 1. Aggregate into canonical sorted multisets. When `allow_moon_minus_26`
    //    is true, separate moon outcomes so each shooter evaluates -26 vs +26.
    let mut canonical: BTreeMap<[u8; 4], f64> = BTreeMap::new();
    let mut moon_w_total = 0.0f64;
    let mut total_w = 0.0f64;
    for &(pts, w) in outcomes {
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let sum = pts[0] as u16 + pts[1] as u16 + pts[2] as u16 + pts[3] as u16;
        let is_moon = (sum == 26 && pts.contains(&26))
            || (sum == 78 && pts.iter().filter(|&&p| p == 26).count() == 3 && pts.contains(&0));
        if is_moon && allow_moon_minus_26 {
            moon_w_total += w;
        } else {
            let key = if is_moon {
                [0u8, 26, 26, 26]
            } else {
                let mut s = pts;
                s.sort_unstable();
                s
            };
            *canonical.entry(key).or_insert(0.0) += w;
        }
        total_w += w;
    }

    // Fallback for degenerate/empty outcome slice.
    if total_w <= 0.0 {
        let mut buf = Vec::with_capacity(UTILITY_TABLE_BYTES);
        for &r in &R_AXIS {
            for ig1 in 0..NG1 {
                for _ in 0..(ND2 * ND3) {
                    let q = if r == 0 && ig1 > 0 {
                        [65535u16, 0, 0]
                    } else {
                        [16384u16, 16384, 16384]
                    };
                    buf.extend_from_slice(&q[0].to_le_bytes());
                    buf.extend_from_slice(&q[1].to_le_bytes());
                    buf.extend_from_slice(&q[2].to_le_bytes());
                }
            }
        }
        return buf;
    }

    let moon_w_per_seat = if allow_moon_minus_26 {
        (moon_w_total / total_w) / 4.0
    } else {
        0.0
    };

    // 2. Exact permutation averaging over all 24 seat permutations, deduplicated.
    let mut ordered_map: BTreeMap<[u8; 4], f64> = BTreeMap::new();
    for (tup, w) in canonical {
        let pw = (w / total_w) / 24.0;
        for perm in &PERMS_24 {
            let p = [tup[perm[0]], tup[perm[1]], tup[perm[2]], tup[perm[3]]];
            *ordered_map.entry(p).or_insert(0.0) += pw;
        }
    }

    let mut all_outcomes: Vec<([i32; 4], f64)> = Vec::with_capacity(ordered_map.len() + 4);
    let mut outcomes_x3_pos: Vec<([i32; 4], f64)> = Vec::new();
    let mut outcomes_x3_zero: Vec<([i32; 4], f64)> = Vec::new();
    for (x, w) in ordered_map {
        let xi = [x[0] as i32, x[1] as i32, x[2] as i32, x[3] as i32];
        all_outcomes.push((xi, w));
        if xi[3] > 0 {
            outcomes_x3_pos.push((xi, w));
        } else {
            outcomes_x3_zero.push((xi, w));
        }
    }
    // In sudden death (r = 0), adding +26 to opponents and subtracting -26 from
    // the shooter yield identical relative score gaps, so include moons in `all_outcomes`.
    if moon_w_per_seat > 0.0 {
        for shooter in 0..4 {
            let mut m = [26i32; 4];
            m[shooter] = 0;
            all_outcomes.push((m, moon_w_per_seat));
        }
    }

    let g1_lut = build_axis_lut(&G1_AXIS);
    let d2_lut = build_axis_lut(&D2_AXIS);
    let d3_lut = build_axis_lut(&D3_AXIS);

    let mut v: Vec<Vec<[f64; 4]>> = Vec::with_capacity(101);

    // 3. r = 0: terminal [1, 0, 0, 0] for g1 > 0, Value Iteration for g1 == 0.
    let mut v0 = vec![[1.0f64, 0.0, 0.0, 0.0]; STRIDE_R];
    for (id2, &d2) in D2_AXIS.iter().enumerate() {
        for (id3, &d3) in D3_AXIS.iter().enumerate() {
            let idx = id2 * STRIDE_D2 + id3;
            v0[idx] = if d2 == 0 && d3 == 0 {
                [0.25, 0.25, 0.25, 0.25]
            } else if d2 == 0 {
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
            } else {
                [0.5, 0.5, 0.0, 0.0]
            };
        }
    }

    if objective == MatchObjective::PlayOkPairwise {
        // PlayOK ends the match as soon as anyone reaches target, so `r = 0`
        // cells are themselves terminal: pay the pairwise rank score of the
        // canonical sorted tuple (d = 100, c = 100-d3, b = c-d2, a = b-g1).
        for (ig1, &g1_u16) in G1_AXIS.iter().enumerate() {
            let g1 = g1_u16 as i32;
            for (id2, &d2_u16) in D2_AXIS.iter().enumerate() {
                let d2 = d2_u16 as i32;
                for (id3, &d3_u16) in D3_AXIS.iter().enumerate() {
                    let d3 = d3_u16 as i32;
                    let d = 100i32;
                    let c = d - d3;
                    let b = c - d2;
                    let a = b - g1;
                    let idx = ig1 * STRIDE_G1 + id2 * STRIDE_D2 + id3;
                    v0[idx] = pairwise_fractions_sorted([a, b, c, d]);
                }
            }
        }
    }

    let mut next_plane = vec![[0.0f64; 4]; ND2 * ND3];
    for _iter in 0..200 {
        if objective != MatchObjective::WinnerTakeAll {
            break; // No sudden-death plane to iterate under PlayOK.
        }
        let mut max_diff = 0.0f64;
        for (id2, &d2_u16) in D2_AXIS.iter().enumerate() {
            let d2 = d2_u16 as i32;
            for (id3, &d3_u16) in D3_AXIS.iter().enumerate() {
                let d3 = d3_u16 as i32;
                let c_base = d2;
                let d_base = d2 + d3;
                let mut acc = [0.0f64; 4];

                for &(x, w) in &all_outcomes {
                    let (ns, ord) = sort4_i32([x[0], x[1], c_base + x[2], d_base + x[3]]);
                    if ns[0] < ns[1] {
                        acc[ord[0]] += w;
                    } else {
                        let np = interp_2d_dp(&v0, &d2_lut, &d3_lut, ns[2] - ns[1], ns[3] - ns[2]);
                        acc[ord[0]] += w * np[0];
                        acc[ord[1]] += w * np[1];
                        acc[ord[2]] += w * np[2];
                        acc[ord[3]] += w * np[3];
                    }
                }

                let res = enforce_symmetry_dp(acc, 0, d2, d3);
                let idx = id2 * STRIDE_D2 + id3;
                let old = v0[idx];
                for k in 0..4 {
                    let diff = (res[k] - old[k]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
                next_plane[idx] = res;
            }
        }
        v0[..(ND2 * ND3)].copy_from_slice(&next_plane);
        if max_diff < 1e-10 {
            break;
        }
    }
    v.push(v0);

    // Pre-sort cells by L = g1 + 2*d2 + 3*d3 for fast Gauss-Seidel convergence on r' == r.
    let mut cells: Vec<(i32, usize, i32, i32, i32)> = Vec::with_capacity(STRIDE_R);
    for (ig1, &g1_u16) in G1_AXIS.iter().enumerate() {
        let g1 = g1_u16 as i32;
        for (id2, &d2_u16) in D2_AXIS.iter().enumerate() {
            let d2 = d2_u16 as i32;
            for (id3, &d3_u16) in D3_AXIS.iter().enumerate() {
                let d3 = d3_u16 as i32;
                let idx = ig1 * STRIDE_G1 + id2 * STRIDE_D2 + id3;
                let l_metric = g1 + 2 * d2 + 3 * d3;
                cells.push((l_metric, idx, g1, d2, d3));
            }
        }
    }
    cells.sort_unstable_by_key(|c| c.0);

    // 4. Backward DP for r = 1..=100.
    struct SelfTrans {
        ng1: i32,
        nd2: i32,
        nd3: i32,
        ord: [usize; 4],
        w: f64,
    }

    let settled_fractions = |scores: [i32; 4], zero_plane: &[[f64; 4]]| match objective {
        MatchObjective::PlayOkSharedFirst => super::rules::first_place_shares(scores),
        MatchObjective::PlayOkPairwise => pairwise_fractions_sorted(scores),
        MatchObjective::WinnerTakeAll if scores[0] < scores[1] => [1., 0., 0., 0.],
        MatchObjective::WinnerTakeAll => interp_2d_dp(
            zero_plane, &d2_lut, &d3_lut, scores[2] - scores[1], scores[3] - scores[2],
        ),
    };

    let eval_post_scores = |raw: [i32; 4], planes: &[Vec<[f64; 4]>]| -> [f64; 4] {
        let (ns, ord) = sort4_i32(raw);
        let pay = if ns[3] >= 100 {
            settled_fractions(ns, &planes[0])
        } else {
            let nr = (100 - ns[3]).clamp(0, 100) as usize;
            let plane_idx = nr.min(planes.len() - 1);
            interp_3d_dp(
                &planes[plane_idx],
                &g1_lut,
                &d2_lut,
                &d3_lut,
                ns[1] - ns[0],
                ns[2] - ns[1],
                ns[3] - ns[2],
            )
        };
        let mut out = [0.0f64; 4];
        for k in 0..4 {
            out[ord[k]] = pay[k];
        }
        out
    };

    // Initial backward pass for r = 1..=100 (when allow_moon_minus_26 == false,
    // this single pass is exact; when true, it bootstraps v[1..=100] with +26 moons
    // before coupled -26/+26 outer value iteration).
    let mut init_x3_pos = outcomes_x3_pos.clone();
    let mut init_x3_zero = outcomes_x3_zero.clone();
    if moon_w_per_seat > 0.0 {
        for shooter in 0..3 {
            let mut m = [26i32; 4];
            m[shooter] = 0;
            init_x3_pos.push((m, moon_w_per_seat));
        }
        init_x3_zero.push(([26, 26, 26, 0], moon_w_per_seat));
    }

    for r in 1..=100usize {
        let d_val = 100 - r as i32;
        let mut vr = v[r - 1].clone();
        let mut base_vals = vec![[0.0f64; 4]; STRIDE_R];
        let mut self_cells: Vec<(usize, i32, i32, i32, Vec<SelfTrans>)> = Vec::new();

        for &(_, idx, g1, d2, d3) in &cells {
            let c_val = d_val - d3;
            let b_val = c_val - d2;
            let a_val = b_val - g1;
            let mut acc = [0.0f64; 4];

            // Outcomes with x[3] > 0 strictly decrease r (nr < r).
            for &(x, w) in &init_x3_pos {
                let (ns, ord) =
                    sort4_i32([a_val + x[0], b_val + x[1], c_val + x[2], d_val + x[3]]);
                if ns[3] >= 100 {
                    let pay = settled_fractions(ns, &v[0]);
                    for k in 0..4 {
                        acc[ord[k]] += w * pay[k];
                    }
                } else {
                    let nr = (100 - ns[3]) as usize;
                    let np = interp_3d_dp(
                        &v[nr],
                        &g1_lut,
                        &d2_lut,
                        &d3_lut,
                        ns[1] - ns[0],
                        ns[2] - ns[1],
                        ns[3] - ns[2],
                    );
                    acc[ord[0]] += w * np[0];
                    acc[ord[1]] += w * np[1];
                    acc[ord[2]] += w * np[2];
                    acc[ord[3]] += w * np[3];
                }
            }

            // Outcomes with x[3] == 0 may stay at nr == r.
            let mut self_trans: Vec<SelfTrans> = Vec::new();
            for &(x, w) in &init_x3_zero {
                let (ns, ord) = sort4_i32([a_val + x[0], b_val + x[1], c_val + x[2], d_val]);
                if ns[3] >= 100 {
                    let pay = settled_fractions(ns, &v[0]);
                    for k in 0..4 {
                        acc[ord[k]] += w * pay[k];
                    }
                } else {
                    let nr = (100 - ns[3]) as usize;
                    if nr < r {
                        let np = interp_3d_dp(
                            &v[nr],
                            &g1_lut,
                            &d2_lut,
                            &d3_lut,
                            ns[1] - ns[0],
                            ns[2] - ns[1],
                            ns[3] - ns[2],
                        );
                        acc[ord[0]] += w * np[0];
                        acc[ord[1]] += w * np[1];
                        acc[ord[2]] += w * np[2];
                        acc[ord[3]] += w * np[3];
                    } else {
                        self_trans.push(SelfTrans {
                            ng1: ns[1] - ns[0],
                            nd2: ns[2] - ns[1],
                            nd3: ns[3] - ns[2],
                            ord,
                            w,
                        });
                    }
                }
            }

            if self_trans.is_empty() {
                vr[idx] = enforce_symmetry_dp(acc, g1, d2, d3);
            } else {
                base_vals[idx] = acc;
                self_cells.push((idx, g1, d2, d3, self_trans));
            }
        }

        // Gauss-Seidel convergence on self-referential cells (ordered by increasing L).
        if !self_cells.is_empty() {
            for _sweep in 0..60 {
                let mut max_diff = 0.0f64;
                for (idx, g1, d2, d3, trans) in &self_cells {
                    let idx = *idx;
                    let mut acc = base_vals[idx];
                    for t in trans {
                        let np = interp_3d_dp(&vr, &g1_lut, &d2_lut, &d3_lut, t.ng1, t.nd2, t.nd3);
                        acc[t.ord[0]] += t.w * np[0];
                        acc[t.ord[1]] += t.w * np[1];
                        acc[t.ord[2]] += t.w * np[2];
                        acc[t.ord[3]] += t.w * np[3];
                    }
                    let res = enforce_symmetry_dp(acc, *g1, *d2, *d3);
                    let old = vr[idx];
                    for k in 0..4 {
                        let diff = (res[k] - old[k]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    vr[idx] = res;
                }
                if max_diff < 1e-9 {
                    break;
                }
            }
        }

        v.push(vr);
    }

    // 4b. Coupled -26 vs +26 moon value iteration across r = 1..=100.
    //     When shooter == 3 chooses -26, max(scores) drops so nr > r; outer
    //     Gauss-Seidel sweeps converge rapidly to the exact Bellman fixed point.
    if allow_moon_minus_26 && moon_w_per_seat > 0.0 {
        let mut next_vr = vec![[0.0f64; 4]; STRIDE_R];
        for _outer in 0..60 {
            let mut outer_max_diff = 0.0f64;
            for r in 1..=100usize {
                let d_val = 100 - r as i32;
                for &(_, idx, g1, d2, d3) in &cells {
                    let c_val = d_val - d3;
                    let b_val = c_val - d2;
                    let a_val = b_val - g1;
                    let base_s = [a_val, b_val, c_val, d_val];
                    let mut acc = [0.0f64; 4];

                    for &(x, w) in &outcomes_x3_pos {
                        let u = eval_post_scores(
                            [a_val + x[0], b_val + x[1], c_val + x[2], d_val + x[3]],
                            &v,
                        );
                        for k in 0..4 {
                            acc[k] += w * u[k];
                        }
                    }
                    for &(x, w) in &outcomes_x3_zero {
                        let u = eval_post_scores(
                            [a_val + x[0], b_val + x[1], c_val + x[2], d_val],
                            &v,
                        );
                        for k in 0..4 {
                            acc[k] += w * u[k];
                        }
                    }

                    // Each shooter optimally picks +26 (to others) or -26 (from self).
                    for shooter in 0..4 {
                        let mut s_plus = base_s;
                        for k in 0..4 {
                            if k != shooter {
                                s_plus[k] += 26;
                            }
                        }
                        let mut s_minus = base_s;
                        s_minus[shooter] -= 26;

                        let u_plus = eval_post_scores(s_plus, &v);
                        let u_minus = eval_post_scores(s_minus, &v);

                        let diff = u_plus[shooter] - u_minus[shooter];
                        let pick_plus = if diff > 1e-9 {
                            true
                        } else if diff < -1e-9 {
                            false
                        } else {
                            let min_opp = (0..4)
                                .filter(|&i| i != shooter)
                                .map(|i| base_s[i])
                                .min()
                                .unwrap_or(base_s[shooter]);
                            base_s[shooter] <= min_opp
                        };
                        let chosen = if pick_plus { u_plus } else { u_minus };
                        for k in 0..4 {
                            acc[k] += moon_w_per_seat * chosen[k];
                        }
                    }

                    let res = enforce_symmetry_dp(acc, g1, d2, d3);
                    let old = v[r][idx];
                    for k in 0..4 {
                        let diff = (res[k] - old[k]).abs();
                        if diff > outer_max_diff {
                            outer_max_diff = diff;
                        }
                    }
                    next_vr[idx] = res;
                }
                v[r].copy_from_slice(&next_vr);
            }
            if outer_max_diff < 1e-8 {
                break;
            }
        }
    }

    // 5. Extract the 16 R_AXIS slices and pack little-endian [u16; 3] per cell.
    let mut out = Vec::with_capacity(UTILITY_TABLE_BYTES);
    for &r in &R_AXIS {
        let vr = &v[r as usize];
        for &probs in vr {
            let q = quantize_probs(probs);
            out.extend_from_slice(&q[0].to_le_bytes());
            out.extend_from_slice(&q[1].to_le_bytes());
            out.extend_from_slice(&q[2].to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), UTILITY_TABLE_BYTES);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_size_and_cell_integrity() {
        assert_eq!(UTILITY_TABLE.len(), 107_520);
        for cell in 0..TOTAL_CELLS {
            let off = cell * 6;
            let p0 = u16::from_le_bytes([UTILITY_TABLE[off], UTILITY_TABLE[off + 1]]) as u32;
            let p1 = u16::from_le_bytes([UTILITY_TABLE[off + 2], UTILITY_TABLE[off + 3]]) as u32;
            let p2 = u16::from_le_bytes([UTILITY_TABLE[off + 4], UTILITY_TABLE[off + 5]]) as u32;
            assert!(
                p0 + p1 + p2 <= 65535,
                "cell {cell} probability sum exceeded 65535: {p0}+{p1}+{p2}"
            );
        }
    }

    #[test]
    fn playok_shared_first_settles_exactly_on_target() {
        let obj = MatchObjective::PlayOkSharedFirst;
        for (board, shares) in [
            ([43, 60, 43, 88], [50., 0., 50., 0.]),
            ([-2, -2, 75, -2], [100./3., 100./3., 0., 100./3.]),
            ([75; 4], [25.; 4]),
            ([74, 75, 73, 74], [0., 0., 100., 0.]),
        ] {
            assert!(match_is_terminal(board, 75, obj));
            assert_eq!(match_scores_utility_for(board, 75, obj), shares);
        }
        assert!(!match_is_terminal([0, 0, 30, 74], 75, obj));
        assert!(!match_is_terminal([43, 60, 43, 88], 75, MatchObjective::WinnerTakeAll));
        let (_, plus) = moon_choice_utilities([43, 34, 17, 62], 0, 75, obj);
        assert_eq!(plus, [50., 0., 50., 0.]);
    }

    #[test]
    fn terminal_wins_and_losses_exact() {
        let cases = [
            ([70, 80, 90, 100], 100, 0),
            ([110, 40, 100, 120], 100, 1),
            ([100, 100, 99, 100], 100, 2),
            ([55, 60, 70, 45], 50, 3),
        ];
        for (scores, target, winner) in cases {
            let u = match_scores_utility(scores, target);
            for (i, &val) in u.iter().enumerate() {
                if i == winner {
                    assert_eq!(val, 100.0, "winner {winner} expected 100.0 for {scores:?}");
                } else {
                    assert_eq!(val, 0.0, "loser {i} expected 0.0 for {scores:?}");
                }
            }
        }
    }

    #[test]
    fn non_terminal_states_strictly_bounded_and_korf_sum() {
        let test_states = [
            ([0, 0, 0, 0], 100),
            ([0, 1, 2, 3], 100),
            ([0, 20, 50, 99], 100),
            ([10, 25, 40, 85], 100),
            ([70, 75, 85, 90], 100),
            ([70, 75, 85, 99], 100),
            ([99, 99, 99, 99], 100),
            ([80, 80, 85, 110], 100),
            ([100, 100, 100, 100], 100),
            ([100, 100, 100, 125], 100),
            ([0, 0, 80, 150], 100),
            ([10, 20, 30, 49], 50),
            ([40, 40, 45, 55], 50),
            ([140, 150, 170, 199], 200),
            ([180, 180, 190, 210], 200),
        ];

        for (scores, target) in test_states {
            assert!(
                match_winner(scores, target).is_none(),
                "expected non-terminal for {scores:?} target={target}"
            );
            let u = match_scores_utility(scores, target);
            let mut sum = 0.0f32;
            for (i, &val) in u.iter().enumerate() {
                assert!(
                    val > 0.0 && val < 100.0,
                    "live state {scores:?} seat {i} out of (0, 100): {val}"
                );
                sum += val;
            }
            assert!(
                sum <= 100.001,
                "Korf sum bound violated for {scores:?}: sum={sum}"
            );
        }
    }

    #[test]
    fn equal_scores_get_bit_identical_utility_and_permutation_invariance() {
        let tied_cases = [
            [0i16, 0, 0, 0],
            [50, 50, 70, 90],
            [80, 80, 85, 110],
            [60, 70, 70, 70],
            [90, 90, 90, 105],
            [40, 40, 60, 60],
            [12, 34, 56, 78],
        ];

        for base in tied_cases {
            let u_base = match_scores_utility(base, 100);
            for i in 0..4 {
                for j in (i + 1)..4 {
                    if base[i] == base[j] {
                        assert_eq!(
                            u_base[i].to_bits(),
                            u_base[j].to_bits(),
                            "equal scores must have bit-identical utility for {base:?}: {u_base:?}"
                        );
                    }
                }
            }
            // Verify permutation equivariance across all 24 permutations.
            for perm in &PERMS_24 {
                let permuted = [base[perm[0]], base[perm[1]], base[perm[2]], base[perm[3]]];
                let u_perm = match_scores_utility(permuted, 100);
                for k in 0..4 {
                    assert_eq!(
                        u_perm[k].to_bits(),
                        u_base[perm[k]].to_bits(),
                        "permutation equivariance failed for {base:?} perm={perm:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn smooth_negative_bust_help_slope() {
        // When 2nd place trails by >= 17 pts (needs > 1 hand to overtake 1st), pushing 4th place
        // closer to 100 smoothly hurts both 2nd and 3rd place and strictly helps 1st place.
        for prefix in [[50i16, 70, 85], [55, 72, 85]] {
            for s4 in [90i16, 95, 98] {
                let scores = [prefix[0], prefix[1], prefix[2], s4];
                let mpv_leader = marginal_point_value(0, 3, 1, scores, [0; 4], 100);
                let mpv_second = marginal_point_value(1, 3, 1, scores, [0; 4], 100);
                let mpv_third = marginal_point_value(2, 3, 1, scores, [0; 4], 100);
                assert!(
                    mpv_leader > 0.0,
                    "feeding +1 to 4th place at {scores:?} must help 1st place, got {mpv_leader}"
                );
                assert!(
                    mpv_second < 0.0,
                    "feeding +1 to 4th place at {scores:?} must hurt 2nd place, got {mpv_second}"
                );
                assert!(
                    mpv_third < 0.0,
                    "feeding +1 to 4th place at {scores:?} must hurt 3rd place, got {mpv_third}"
                );
            }
        }

        // At [70, 75, 85, s4], 1st is strictly helped, 3rd (15 pts behind) is strictly hurt,
        // and crossing 100 catastrophically eliminates 2nd place.
        for s4 in [90i16, 95, 98] {
            let scores = [70i16, 75, 85, s4];
            let mpv_leader = marginal_point_value(0, 3, 1, scores, [0; 4], 100);
            let mpv_third = marginal_point_value(2, 3, 1, scores, [0; 4], 100);
            assert!(
                mpv_leader > 0.0,
                "feeding +1 to 4th place at {scores:?} must help 1st place, got {mpv_leader}"
            );
            assert!(
                mpv_third < 0.0,
                "feeding +1 to 4th place at {scores:?} must hurt 3rd place, got {mpv_third}"
            );
        }
        let bust_delta_second = marginal_point_value(1, 3, 2, [70, 75, 85, 98], [0; 4], 100);
        assert!(
            bust_delta_second < -25.0,
            "busting 4th place to 100 must catastrophically hurt 2nd place, got {bust_delta_second}"
        );
    }

    #[test]
    fn sudden_death_tie_accuracy() {
        let u = match_scores_utility([80, 80, 85, 110], 100);
        assert_eq!(
            u[0].to_bits(),
            u[1].to_bits(),
            "tied leaders must have bit-identical utility: {u:?}"
        );
        assert!(
            u[2] < 15.0,
            "3rd place at [80, 80, 85, 110] must be < 15.0, got {}",
            u[2]
        );
        assert!(u[0] > 40.0, "tied leaders should each be > 40.0, got {}", u[0]);
        assert!(u[3] < 2.0, "4th place at 110 should be < 2.0, got {}", u[3]);
    }

    #[test]
    fn hand_outcome_utility_handles_shoot_the_moon() {
        let u = hand_outcome_utility([50, 50, 50, 50], [26, 0, 0, 0], 100);
        assert!(u[0] > 60.0, "moon shooter should strongly lead: {u:?}");
        assert_eq!(u[1].to_bits(), u[2].to_bits());
        assert_eq!(u[2].to_bits(), u[3].to_bits());
    }

    #[test]
    fn calibrate_utility_table_produces_valid_table() {
        let raw_moon_outcomes = [
            ([26u8, 0, 0, 0], 0.04),
            ([0, 0, 13, 13], 0.12),
            ([0, 0, 6, 20], 0.12),
            ([0, 1, 10, 15], 0.16),
            ([0, 2, 8, 16], 0.16),
            ([0, 4, 9, 13], 0.14),
            ([1, 3, 8, 14], 0.14),
            ([2, 5, 6, 13], 0.12),
        ];
        let scored_moon_outcomes = [
            ([0u8, 26, 26, 26], 0.04),
            ([0, 0, 13, 13], 0.12),
            ([0, 0, 6, 20], 0.12),
            ([0, 1, 10, 15], 0.16),
            ([0, 2, 8, 16], 0.16),
            ([0, 4, 9, 13], 0.14),
            ([1, 3, 8, 14], 0.14),
            ([2, 5, 6, 13], 0.12),
        ];

        let table_raw = calibrate_utility_table(&raw_moon_outcomes);
        let table_scored = calibrate_utility_table(&scored_moon_outcomes);
        assert_eq!(table_raw.len(), UTILITY_TABLE_BYTES);
        assert_eq!(
            table_raw, table_scored,
            "raw moon [26,0,0,0] and scored moon [0,26,26,26] must calibrate identically"
        );

        let u_sd = lookup_utility_with_table(&table_raw, [80, 80, 85, 110], 100, MatchObjective::WinnerTakeAll);
        assert_eq!(u_sd[0].to_bits(), u_sd[1].to_bits());
        assert!(u_sd[2] < 15.0, "calibrated sudden death u[2]={}", u_sd[2]);

        for s4 in [90i16, 95, 98] {
            let u0 = lookup_utility_with_table(&table_raw, [50, 70, 85, s4], 100, MatchObjective::WinnerTakeAll);
            let u1 = lookup_utility_with_table(&table_raw, [50, 70, 85, s4 + 1], 100, MatchObjective::WinnerTakeAll);
            assert!(u1[0] > u0[0], "calibrated leader bust-help failed at s4={s4}");
            assert!(u1[1] < u0[1], "calibrated 2nd-place bust-help failed at s4={s4}");
            assert!(u1[2] < u0[2], "calibrated 3rd-place bust-help failed at s4={s4}");
        }
    }

    #[test]
    fn signed_negative_scores_evaluate_cleanly() {
        for scores in [[-26i16, 40, 52, 60], [-10, 0, 12, 24], [-26, -26, 0, 0]] {
            let u = match_scores_utility(scores, 100);
            let sum: f32 = u.iter().sum();
            for &val in &u {
                assert!(val > 0.0 && val < 100.0, "live utility out of range for {scores:?}: {u:?}");
            }
            assert!(sum <= 100.001, "Korf sum violated for {scores:?}: {sum}");
            assert!(u[0] >= u[1] && u[0] >= u[2] && u[0] >= u[3]);
            let up = match_scores_utility_for(scores, 100, MatchObjective::PlayOkPairwise);
            let sump: f32 = up.iter().sum();
            assert!(sump <= 100.001, "pairwise sum violated for {scores:?}: {sump}");
            for &val in &up {
                assert!(val > 0.0 && val < 50.0, "pairwise live utility out of (0,50) for {scores:?}: {up:?}");
            }
        }
        let u = hand_outcome_utility([-26, 40, 52, 60], [3, 7, 6, 10], 100);
        assert!(u.iter().all(|&v| v > 0.0 && v < 100.0));
    }

    #[test]
    fn unscaled_translation_invariance_75pt() {
        for obj in [MatchObjective::WinnerTakeAll, MatchObjective::PlayOkPairwise] {
            let a = match_scores_utility_for([40, 45, 60, 72], 75, obj);
            let b = match_scores_utility_for([65, 70, 85, 97], 100, obj);
            for k in 0..4 {
                assert_eq!(a[k].to_bits(), b[k].to_bits(), "translation invariance failed obj={obj:?} seat {k}: {a:?} vs {b:?}");
            }
        }
        let u = match_scores_utility([0, 10, 20, 30], 200);
        assert!(u.iter().all(|&v| v > 0.0 && v < 100.0));
        assert!(u.iter().sum::<f32>() <= 100.001);
    }

    #[test]
    fn playok_pairwise_terminal_payoffs_sum_to_100() {
        let u = match_scores_utility_for([0, 10, 20, 100], 100, MatchObjective::PlayOkPairwise);
        assert!((u[0] - 50.0).abs() < 1e-4, "{u:?}");
        assert!((u[1] - 100.0 / 3.0).abs() < 1e-4, "{u:?}");
        assert!((u[2] - 50.0 / 3.0).abs() < 1e-4, "{u:?}");
        assert!(u[3].abs() < 1e-6, "{u:?}");
        let t = match_scores_utility_for([50, 50, 100, 100], 100, MatchObjective::PlayOkPairwise);
        assert!((t[0] - 125.0 / 3.0).abs() < 1e-4, "{t:?}");
        assert_eq!(t[0].to_bits(), t[1].to_bits());
        assert!((t[2] - 25.0 / 3.0).abs() < 1e-4, "{t:?}");
        assert_eq!(t[2].to_bits(), t[3].to_bits());
        assert!((t.iter().sum::<f32>() - 100.0).abs() < 1e-3, "{t:?}");
        let w = match_scores_utility_for([50, 50, 100, 100], 100, MatchObjective::WinnerTakeAll);
        assert!(w.iter().all(|&v| v > 0.0 && v < 100.0));
        assert_eq!(UTILITY_TABLE_PAIRWISE.len(), 107_520);
        for cell in 0..TOTAL_CELLS {
            let off = cell * 6;
            let p0 = u16::from_le_bytes([UTILITY_TABLE_PAIRWISE[off], UTILITY_TABLE_PAIRWISE[off + 1]]) as u32;
            let p1 = u16::from_le_bytes([UTILITY_TABLE_PAIRWISE[off + 2], UTILITY_TABLE_PAIRWISE[off + 3]]) as u32;
            let p2 = u16::from_le_bytes([UTILITY_TABLE_PAIRWISE[off + 4], UTILITY_TABLE_PAIRWISE[off + 5]]) as u32;
            assert!(p0 + p1 + p2 <= 65535, "pairwise cell {cell} sum exceeded");
        }
        for scores in [[0i16, 0, 0, 0], [10, 25, 40, 85], [70, 75, 85, 90], [-26, 40, 52, 60]] {
            let v = match_scores_utility_for(scores, 100, MatchObjective::PlayOkPairwise);
            assert!(v.iter().sum::<f32>() <= 100.001, "{scores:?}: {v:?}");
            assert!(v.iter().all(|&x| x > 0.0 && x < 50.0), "{scores:?}: {v:?}");
        }
    }

    #[test]
    fn full_score_range_keeps_live_utilities_finite() {
        let scores = [i16::MIN, -32767, 0, i16::MAX];
        let u = match_scores_utility_for(scores, u16::MAX, MatchObjective::WinnerTakeAll);
        assert!(u.iter().all(|x| x.is_finite() && *x >= 0. && *x <= 100.));
        assert!(u[0] > u[3]);
    }

    #[test]
    fn optimal_moon_minus26_vs_plus26() {
        let ms = [90i16, 80, 85, 88];
        let (minus_u, plus_u) = moon_choice_utilities(ms, 0, 100, MatchObjective::PlayOkPairwise);
        assert!((plus_u[0] - 50.0).abs() < 1e-4, "plus branch should be terminal 50: {plus_u:?}");
        assert!(plus_u[0] >= minus_u[0]);
        assert_eq!(choose_moon_option(ms, 0, 100, MatchObjective::PlayOkPairwise), 1);
        let via_rules = hand_outcome_utility_with_rules(ms, [26, 0, 0, 0], 100, MatchObjective::PlayOkPairwise, true);
        for k in 0..4 { assert_eq!(via_rules[k].to_bits(), plus_u[k].to_bits()); }
        let classic = hand_outcome_utility_with_rules(ms, [26, 0, 0, 0], 100, MatchObjective::PlayOkPairwise, false);
        for k in 0..4 { assert_eq!(classic[k].to_bits(), plus_u[k].to_bits()); }
        for scores in [[20i16, 25, 26, 27], [60, 0, 90, 91], [30, 95, 96, 97], [10, 40, 55, 70]] {
            let (mn, pl) = moon_choice_utilities(scores, 0, 100, MatchObjective::PlayOkPairwise);
            let choice = choose_moon_option(scores, 0, 100, MatchObjective::PlayOkPairwise);
            if choice == 1 {
                assert!(pl[0] >= mn[0], "{scores:?}: choice +1 but minus {mn:?} > plus {pl:?}");
            } else {
                assert_eq!(choice, -1);
                assert!(mn[0] > pl[0], "{scores:?}: choice -1 but plus {pl:?} >= minus {mn:?}");
            }
            let u = hand_outcome_utility_with_rules(scores, [26, 0, 0, 0], 100, MatchObjective::PlayOkPairwise, true);
            let expect = if choice == 1 { pl } else { mn };
            for k in 0..4 { assert_eq!(u[k].to_bits(), expect[k].to_bits()); }
        }
    }

    #[test]
    fn calibrate_pairwise_table_terminal_logic() {
        let outcomes = [
            ([26u8, 0, 0, 0], 0.04),
            ([0, 0, 13, 13], 0.12),
            ([0, 1, 10, 15], 0.16),
            ([0, 2, 8, 16], 0.16),
            ([0, 4, 9, 13], 0.14),
            ([1, 3, 8, 14], 0.14),
            ([2, 5, 6, 13], 0.12),
        ];
        let table = calibrate_utility_table_with_objective(&outcomes, MatchObjective::PlayOkPairwise);
        assert_eq!(table.len(), UTILITY_TABLE_BYTES);
        let u = lookup_utility_with_table(&table, [10, 25, 40, 85], 100, MatchObjective::PlayOkPairwise);
        assert!(u.iter().all(|&v| v > 0.0 && v < 50.0), "{u:?}");
        assert!(u.iter().sum::<f32>() <= 100.001, "{u:?}");
        assert!(u[0] > u[3], "leader should outrank trailer: {u:?}");
    }

    #[test]
    fn marginal_point_value_for_playok75_vs_wta_bust_help() {
        // Seat 0 (55) is in 2nd place behind seat 1 (45), with seats 2 (70) & 3 (72).
        // Busting seat 3 (+13 -> 85 >= 75) locks in 2/3 pairwise wins (33.33/50) for seat 0
        // under PlayOkPairwise (positive delta), whereas under WinnerTakeAll it locks in a
        // 0.0 loss to seat 1 (negative delta)!
        let scores = [55i16, 45, 70, 72];
        let mpv_playok = marginal_point_value_for(
            0, 3, 13, scores, [0; 4], 75, MatchObjective::PlayOkPairwise,
        );
        let mpv_wta = marginal_point_value_for(
            0, 3, 13, scores, [0; 4], 75, MatchObjective::WinnerTakeAll,
        );
        assert!(
            mpv_playok > 0.0,
            "PlayOK75 busting 4th while in 2nd should be positive utility: {mpv_playok}"
        );
        assert!(
            mpv_wta < 0.0,
            "WTA busting 4th while in 2nd should be negative utility: {mpv_wta}"
        );
    }

    #[test]
    fn scored_points_with_rules_matches_choose_moon_option() {
        for minus in [false, true] {
            for objective in [
                MatchObjective::WinnerTakeAll,
                MatchObjective::PlayOkPairwise,
            ] {
                let settle = |p| scored_points_with_rules([60, 0, 30, 59], p, 75, objective, minus);
                assert_eq!(settle([26, 0, 0, 0]), settle([0, 26, 26, 26]));
            }
        }
        // At [90, 80, 85, 88] target 100, +26 to opponents wins immediately (50.0).
        let (delta_plus, shooter) = scored_points_with_rules(
            [90, 80, 85, 88], [26, 0, 0, 0], 100, MatchObjective::PlayOkPairwise, true,
        );
        assert_eq!(shooter, Some(0));
        assert_eq!(delta_plus, [0, 26, 26, 26]);

        // At [60, 0, 90, 91] target 100, +26 busts 90/91 locking seat 0 behind seat 1 (2/3),
        // while -26 drops seat 0 to 34 -> verify scored_points_with_rules matches choose_moon_option.
        for scores in [[60i16, 0, 90, 91], [50, 0, 0, 0], [0, 0, 0, 0], [30, 95, 96, 97]] {
            let opt = choose_moon_option(scores, 0, 100, MatchObjective::PlayOkPairwise);
            let (delta, sh) = scored_points_with_rules(
                scores, [26, 0, 0, 0], 100, MatchObjective::PlayOkPairwise, true,
            );
            assert_eq!(sh, Some(0));
            if opt == 1 {
                assert_eq!(delta, [0, 26, 26, 26], "scores={scores:?}");
            } else {
                assert_eq!(delta, [-26, 0, 0, 0], "scores={scores:?}");
            }
        }
    }

    #[test]
    fn calibrate_playok_minus_26_moon_branch() {
        let outcomes = [
            ([26u8, 0, 0, 0], 0.15),
            ([0, 0, 13, 13], 0.25),
            ([0, 4, 9, 13], 0.30),
            ([2, 6, 8, 10], 0.30),
        ];
        let table_plus =
            calibrate_utility_table_with_rules(&outcomes, MatchObjective::PlayOkPairwise, false);
        let table_minus =
            calibrate_utility_table_with_rules(&outcomes, MatchObjective::PlayOkPairwise, true);
        assert_eq!(table_minus.len(), UTILITY_TABLE_BYTES);

        // At [10, 60, 88, 92] (target 100), trailing players shooting the moon prefer -26
        // instead of +26 (which busts themselves / hands 1st place to seat 0).
        // Under allow_moon_minus_26, trailing seats gain comeback equity vs +26-only!
        let u_plus = lookup_utility_with_table(
            &table_plus,
            [10, 60, 88, 92],
            100,
            MatchObjective::PlayOkPairwise,
        );
        let u_minus = lookup_utility_with_table(
            &table_minus,
            [10, 60, 88, 92],
            100,
            MatchObjective::PlayOkPairwise,
        );
        let sum_minus: f32 = u_minus.iter().sum();
        assert!(
            (99.80..=100.001).contains(&sum_minus),
            "Live PlayOkPairwise utilities must satisfy Korf [99.80, 100.0] invariant: {u_minus:?} (sum={sum_minus})"
        );
        assert!(
            u_minus[3] > u_plus[3] + 0.05,
            "Trailer should benefit from -26 moon option: minus={u_minus:?} vs plus={u_plus:?}"
        );
    }
}
