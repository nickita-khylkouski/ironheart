//! Production-controller duplicate matches. An arm only owns the focal decisions.
use super::{BOOTSTRAPS, Pool, family_indices, mix};
use crate::api::{load_belief_model, load_pass_model, load_play_model, production_gm};
use crate::core::*;
use crate::search::{GrandmasterBot, endgame::with_thread_local_solver};
use clap::Args;
use rand::{Rng, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

const WTA: MatchObjective = MatchObjective::PlayOkSharedFirst;

#[derive(Args)]
pub struct WtaArgs {
    #[arg(long, default_value = "gm", value_parser = ["gm", "gm-ultra"])]
    tier: String,
    #[arg(long, default_value_t = 75)]
    target: u16,
    #[arg(long, default_value_t = 128)]
    families: usize,
    #[arg(long, default_value_t = 0)]
    first_family: usize,
    #[arg(long, value_enum, default_value = "development")]
    pool: Pool,
    #[arg(long, default_value = "models")]
    models: PathBuf,
    /// Freeze GM clocks and defenders for a production comparison.
    #[arg(long, value_parser = ["production"])]
    research_profile: Option<String>,
    /// Comparator continuation for a research run. Defaults to production.
    #[arg(long, value_parser = ["production"])]
    control_profile: Option<String>,
    /// Candidate DD weight at uncertain roots. Omit for the production value.
    #[arg(long)]
    dd_blend: Option<f64>,
    /// Compare two independent baseline executions.
    #[arg(long, conflicts_with_all=["dd_lut","dd_budget_ms","dd_blend","pass_k","candidate_play","candidate_pass","candidate_belief"])]
    aa: bool,
    /// Evaluate the compact terminal LUT and current-trick queen bounds.
    #[arg(long)]
    dd_lut: bool,
    /// Per-play DD budget, checked between complete world blocks and inside DD.
    #[arg(long, value_parser=clap::value_parser!(u64).range(1..=1000))]
    dd_budget_ms: Option<u64>,
    /// Candidate MC pass shortlist size. Omit for the production value.
    #[arg(long)]
    pass_k: Option<usize>,
    /// Optional candidate play model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_play: Option<PathBuf>,
    /// Optional candidate pass model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_pass: Option<PathBuf>,
    /// Optional candidate belief model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_belief: Option<PathBuf>,
}

#[derive(Default)]
struct Stats {
    wins: f64,
    hands: usize,
    conceded: usize,
    queens: usize,
    moons: usize,
    ordinary_qs_takes: usize,
    ordinary_hands: usize,
    play: Vec<u64>,
    pass: Vec<u64>,
    deep_dd: Vec<u64>,
    deep_by_tricks: [Vec<u64>; 2],
}

impl Stats {
    fn merge(&mut self, other: Self) {
        self.wins += other.wins;
        self.hands += other.hands;
        self.conceded += other.conceded;
        self.queens += other.queens;
        self.moons += other.moons;
        self.ordinary_hands += other.ordinary_hands;
        self.ordinary_qs_takes += other.ordinary_qs_takes;
        self.play.extend(other.play);
        self.pass.extend(other.pass);
        self.deep_dd.extend(other.deep_dd);
        for (dest, src) in self.deep_by_tricks.iter_mut().zip(other.deep_by_tricks) {
            dest.extend(src);
        }
    }
    fn report(mut self, matches: usize) -> Value {
        fn ms(v: &mut [u64]) -> Value {
            if v.is_empty() {
                return Value::Null;
            }
            v.sort_unstable();
            json!([50usize, 95, 99].map(|p| v[(p * v.len()).div_ceil(100) - 1] as f64 / 1e6))
        }
        let scale = 100. / self.hands as f64;
        json!({
            "wins": self.wins,
            "matches": matches,
            "p_first": self.wins / matches as f64,
            "hands": self.hands,
            "ordinary_qs_takes": self.ordinary_qs_takes,
            "ordinary_hands": self.ordinary_hands,
            "conceded_moons_per_100": self.conceded as f64 * scale,
            "qs_takes_per_100": self.queens as f64 * scale,
            "own_moons_per_100": self.moons as f64 * scale,
            "play_ms_p50_p95_p99": ms(&mut self.play),
            "pass_ms_p50_p95_p99": ms(&mut self.pass),
            "deep_dd_ms_p50_p95_p99": ms(&mut self.deep_dd),
            "dd_six_ms_p50_p95_p99": ms(&mut self.deep_by_tricks[0]),
            "dd_seven_ms_p50_p95_p99": ms(&mut self.deep_by_tricks[1]),
        })
    }
}

struct Arm {
    engine: GrandmasterBot,
    moon: fn([i16; 4], usize, u16, MatchObjective) -> i8,
}

fn play_match(seed: u64, rotation: usize, target: u16, hero: &Arm, defender: &Arm) -> Stats {
    let mut stats = Stats::default();
    let mut scores = [0i16; 4];
    let seats = [hero, defender, defender, defender];
    for h in 0.. {
        // Coordinate zero is the focal seat. Rotate the same physical deal
        // into these coordinates, including hands beyond either arm's finish.
        let hand_seed = mix(seed.wrapping_add((h as u64).wrapping_mul(0x9e3779b97f4a7c15)));
        let deal =
            Deal::random(&mut SmallRng::seed_from_u64(hand_seed)).rotated((4 - rotation) % 4);
        let dir = PassDirection::from_hand_index(h);
        let mut st = HandState::new_with_objective(deal, dir, scores, target, WTA, true);
        st.qs_breaks_hearts = true;
        if dir != PassDirection::Hold {
            let passes = std::array::from_fn(|s| {
                let now = Instant::now();
                let cards = seats[s].engine.choose_pass_for(st.pass_view(s));
                if s == 0 {
                    stats.pass.push(now.elapsed().as_nanos() as u64);
                }
                cards
            });
            st.apply_passes(passes);
        }
        let mut hero_took_queen = false;
        while !st.is_finished() {
            let seat = st.current_player();
            let view = st.view_for(seat);
            let now = Instant::now();
            let moves = seats[seat].engine.explain_play(&view);
            let card = moves[0].card;
            if seat == 0 {
                let ns = now.elapsed().as_nanos() as u64;
                stats.play.push(ns);
                if (6..=7).contains(&(13 - view.trick_idx)) && moves[0].reason.contains("DD") {
                    stats.deep_dd.push(ns);
                    stats.deep_by_tricks[(7 - view.trick_idx) as usize].push(ns);
                }
            }
            if let Some(t) = st.play_card(card) {
                hero_took_queen |= t.winner == 0 && t.cards.contains(&Card::QUEEN_SPADES);
            }
        }
        stats.hands += 1;
        stats.queens += usize::from(hero_took_queen);
        let (delta, shooter) = score_hand(st.hand_points);
        if let Some(s) = shooter {
            stats.moons += usize::from(s == 0);
            stats.conceded += usize::from(s != 0);
            let (minus, plus) = moon_branch_scores(scores, s);
            scores = if (seats[s].moon)(scores, s, target, WTA) < 0 {
                minus
            } else {
                plus
            };
        } else {
            stats.ordinary_hands += 1;
            stats.ordinary_qs_takes += usize::from(hero_took_queen);
            scores = std::array::from_fn(|s| scores[s].saturating_add(delta[s] as i16));
        }
        if match_is_terminal(scores, target, WTA) {
            stats.wins = crate::core::rules::first_place_shares(scores)[0];
            return stats;
        }
    }
    unreachable!()
}

// Preserve infinite odds and distinguish an unidentified ratio (both arms
// always win or both always lose) from a measured zero Elo difference.
fn elo(a: f64, b: f64, n: usize) -> f64 {
    let odds_ratio = (a * (n as f64 - b)) / (b * (n as f64 - a));
    400. * odds_ratio.log10()
}

fn extended_number(x: f64) -> Value {
    if x.is_nan() {
        Value::Null
    } else if x == f64::INFINITY {
        json!("+inf")
    } else if x == f64::NEG_INFINITY {
        json!("-inf")
    } else {
        json!(x)
    }
}

fn paired(pairs: &[[f64; 2]]) -> Value {
    let n = 4 * pairs.len();
    let sums = pairs.iter().fold([0., 0.], |[a, b], p| [a + p[0], b + p[1]]);
    let mut rng = SmallRng::seed_from_u64(0x17ba7);
    let mut dp = Vec::with_capacity(BOOTSTRAPS);
    let mut de = Vec::with_capacity(BOOTSTRAPS);
    for _ in 0..BOOTSTRAPS {
        let mut s = [0., 0.];
        for _ in pairs {
            let p = pairs[rng.gen_range(0..pairs.len())];
            s[0] += p[0];
            s[1] += p[1];
        }
        dp.push((s[0] - s[1]) / n as f64);
        let odds = elo(s[0], s[1], n);
        if !odds.is_nan() {
            de.push(odds);
        }
    }
    dp.sort_unstable_by(f64::total_cmp);
    de.sort_unstable_by(f64::total_cmp);
    let lo = BOOTSTRAPS / 40 - 1;
    let hi = BOOTSTRAPS - BOOTSTRAPS / 40 - 1;
    // Bound unidentified draws on each side. Dropping them narrows
    // percentile intervals on small pilots that resample all losses.
    let undefined = BOOTSTRAPS - de.len();
    let lower = lo
        .checked_sub(undefined)
        .map_or(f64::NEG_INFINITY, |i| de[i]);
    let upper = de.get(hi).copied().unwrap_or(f64::INFINITY);
    json!({"delta_p":(sums[0]-sums[1])/n as f64,
        "delta_p_ci95":[dp[lo],dp[hi]],"delta_elo":extended_number(elo(sums[0],sums[1],n)),
        "delta_elo_ci95":[extended_number(lower),extended_number(upper)],
        "undefined_elo_resamples":undefined,"bootstrap_replicates":BOOTSTRAPS})
}

pub fn cli(args: WtaArgs) -> Result<(), String> {
    if ![75, 100].contains(&args.target)
        || args.dd_blend.is_some_and(|v| !(0.0..=1.).contains(&v))
        || args.pass_k.is_some_and(|v| !(2..=286).contains(&v))
    {
        return Err("expected target 75/100, DD blend in [0,1], pass K in [2,286]".into());
    }
    let ids = family_indices(args.first_family, args.families)?;
    let load_path = |path: &std::path::Path, loader: fn(&[u8]) -> Result<String, String>| {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        loader(&bytes)?;
        Ok::<_, String>(format!("{:08x}", crate::ml::ihbn::crc32_ieee(&bytes)))
    };
    let belief_crc = load_path(&args.models.join("belief.ihbn"), load_belief_model)?;
    let pass_crc = load_path(&args.models.join("pass.ihbn"), load_pass_model)?;
    let play_crc = load_path(&args.models.join("play.ihbn"), load_play_model)?;
    let checkpoints = json!({
        "belief": belief_crc,
        "pass": pass_crc,
        "play": play_crc,
    });
    let baseline = || Arm {
        engine: production_gm(&args.tier, WTA, true, true),
        moon: choose_moon_option,
    };
    let has_candidate_models = args.candidate_play.is_some()
        || args.candidate_pass.is_some()
        || args.candidate_belief.is_some();
    let mut control = baseline();
    let research = args.research_profile.is_some() || args.control_profile.is_some();
    let defender = baseline();
    if !has_candidate_models && !research {
        control.engine.dd_lut = false;
        control.engine.dd_budget_ms = None;
    }
    let cand_belief_crc = match &args.candidate_belief {
        Some(p) => load_path(p, load_belief_model)?,
        None => belief_crc.clone(),
    };
    let cand_pass_crc = match &args.candidate_pass {
        Some(p) => load_path(p, load_pass_model)?,
        None => pass_crc.clone(),
    };
    let cand_play_crc = match &args.candidate_play {
        Some(p) => load_path(p, load_play_model)?,
        None => play_crc.clone(),
    };
    let candidate_checkpoints = json!({
        "belief": cand_belief_crc,
        "pass": cand_pass_crc,
        "play": cand_play_crc,
    });
    let mut candidate = baseline();
    let custom = args.dd_lut
        || args.dd_budget_ms.is_some()
        || args.dd_blend.is_some()
        || args.pass_k.is_some();
    if research && custom {
        return Err(
            "research profiles require production search settings"
                .into(),
        );
    }
    if !research && (args.aa || custom) {
        candidate.engine.dd_budget_ms = args.dd_budget_ms;
        candidate.engine.dd_lut = args.dd_lut;
    }
    let candidate_lut = candidate.engine.dd_lut;
    let candidate_budget_ms = candidate.engine.dd_budget_ms;
    if let Some(v) = args.dd_blend {
        candidate.engine.search_weights.dd_uncertain_blend = v;
    }
    if let Some(v) = args.pass_k {
        candidate.engine.cfg.pass_top_k = v;
    }
    let defenders = if research { &defender } else { &control };
    let config = |arm: &Arm, crc: &Value| {
        json!({
            "profile": "production", "dd_lut": arm.engine.dd_lut,
            "dd_budget_ms": arm.engine.dd_budget_ms, "pass_k": arm.engine.cfg.pass_top_k,
            "dd_blend": arm.engine.search_weights.dd_uncertain_blend, "checkpoint_crc32": crc
        })
    };
    let configs = json!({"candidate": config(&candidate, &candidate_checkpoints),
        "control": config(&control, &checkpoints), "defenders": config(defenders, &checkpoints)});
    let run = |(family, r): (usize, usize)| {
        let mut stats = [Stats::default(), Stats::default()];
        for offset in 0..2 {
            let arm = (family + r + offset) % 2;
            let clear =
                || with_thread_local_solver(control.engine.cfg.endgame_node_limit, |s| s.clear());
            if control.engine.cfg.parallel_worlds {
                rayon::broadcast(|_| clear());
            }
            clear();
            stats[arm] = play_match(
                args.pool.family(family),
                r,
                args.target,
                if arm == 0 { &candidate } else { &control },
                defenders,
            );
        }
        stats
    };
    let jobs: Vec<_> = ids.flat_map(|f| (0..4).map(move |r| (f, r))).collect();
    let results: Vec<_> = if control.engine.cfg.parallel_worlds {
        jobs.into_iter().map(run).collect()
    } else {
        jobs.into_par_iter().map(run).collect()
    };
    let mut pairs = Vec::new();
    let mut totals = [Stats::default(), Stats::default()];
    for (i, rotation) in results.into_iter().enumerate() {
        if i % 4 == 0 {
            pairs.push([0., 0.]);
        }
        for (a, row) in rotation.into_iter().enumerate() {
            pairs.last_mut().unwrap()[a] += row.wins;
            totals[a].merge(row);
        }
    }
    let [candidate, control] = totals.map(|s| s.report(4 * args.families));
    let report = json!({
        "tier": args.tier,
        "target": args.target,
        "checkpoint_crc32": checkpoints,
        "candidate_checkpoint_crc32": candidate_checkpoints,
        "objective": "winner_take_all",
        "qs_breaks_hearts": true,
        "allow_moon_minus_26": true,
        "tie_at_target": "share_first",
        "control_configuration": if research { "profile-on-production" } else if has_candidate_models { "production" } else { "80e5dac" },
        "defenders": if research { "three frozen production GM copies" } else { "three control-tier copies" },
        "effective_configurations": configs,
        "family_wins_order": ["candidate", "control"],
        "pool": args.pool,
        "first_family": args.first_family,
        "families": args.families,
        "dd_budget_ms": candidate_budget_ms,
        "dd_lut": candidate_lut,
        "workers": rayon::current_num_threads(),
        "dd_blend": args.dd_blend,
        "pass_k": args.pass_k,
        "candidate": candidate,
        "control": control,
        "paired": paired(&pairs),
        "family_wins": pairs,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_bootstrap_keeps_families_intact() {
        let fractional = paired(&[[0.5, 1.5]; 4]);
        assert_eq!(fractional["delta_p"], -0.25);
        assert_eq!(fractional["delta_elo"], elo(0.5, 1.5, 4));
        let report = paired(&[[1., 2.]; 4]);
        assert_eq!(report["delta_p_ci95"], json!([-0.25, -0.25]));
        assert_eq!(
            report["delta_elo_ci95"],
            json!([elo(1., 2., 4), elo(1., 2., 4)])
        );
    }

    #[test]
    fn all_loss_bootstrap_reports_unidentified_odds() {
        let report = paired(&[[0., 0.]]);
        assert!(report["delta_elo"].is_null());
        assert_eq!(report["delta_p"], 0.);
        assert_eq!(report["delta_elo_ci95"], json!(["-inf", "+inf"]));
        assert_eq!(report["undefined_elo_resamples"], BOOTSTRAPS);
    }
}
