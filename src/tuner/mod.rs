use crate::bots::GreedyBot;
use crate::bots::heuristic::{HeuristicBot, HeuristicWeights};
use crate::core::{play_match, Bot, Deal, DEFAULT_TARGET_SCORE};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneStepLog {
    pub iter: usize,
    pub stage: String,
    pub win_rate_vs_base: f64,
    pub win_rate_vs_prev: f64,
    pub avg_pts_diff: f64,
    pub accepted: bool,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneConfig {
    pub iterations: usize,
    pub sets_per_eval: usize,
    pub confirm_sets: usize,
    pub spsa_c: f64,
    pub spsa_a: f64,
    pub seed: u64,
    pub target_score: u16,
    /// Use fine-grained coordinate sweeps `[1.0, 0.5, 0.25, 0.12]` (ideal when polishing a strong champion).
    #[serde(default)]
    pub fine: bool,
    /// Enable Mixed-League evaluation (`[champ, champ, champ]` + `[champ, gen2, greedy]`).
    #[serde(default = "default_league")]
    pub league: bool,
    /// Optional path to write live weight checkpoints on every accepted improvement.
    #[serde(skip)]
    pub checkpoint_path: Option<PathBuf>,
}

fn default_league() -> bool {
    true
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            iterations: 40,
            sets_per_eval: 400, // 400 * 4 = 1,600 duplicate matches per fast eval
            confirm_sets: 1000, // 1,000 * 4 = 4,000 duplicate matches for confirmation gate
            spsa_c: 0.25,
            spsa_a: 0.30,
            seed: 20261202,
            target_score: DEFAULT_TARGET_SCORE,
            fine: false,
            league: true,
            checkpoint_path: None,
        }
    }
}

/// Evaluate candidate vs 3 opponent bots on an IDENTICAL set of duplicate match deals
/// (Common Random Numbers -> minimal variance!).
/// Returns `(win_rate, avg_score_margin_vs_opps)` where higher is better.
pub fn eval_on_shared_deals(
    cand: &HeuristicBot,
    opps: [&dyn Bot; 3],
    match_deals: &[Vec<Deal>],
    target_score: u16,
) -> (f64, f64) {
    let bots: [&dyn Bot; 4] = [cand, opps[0], opps[1], opps[2]];
    let (wins, margin_sum, total_matches) = match_deals
        .par_iter()
        .enumerate()
        .map(|(set_idx, deals)| {
            let mut local_wins = 0.0f64;
            let mut local_margin = 0.0f64;
            let mut rng = SmallRng::seed_from_u64(
                (set_idx as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xCAFE,
            );
            for rot in 0..4 {
                let out = play_match(bots, target_score, deals, rot, &mut rng);
                if out.winner == 0 {
                    local_wins += 1.0;
                }
                let opp_avg =
                    (out.final_scores[1] + out.final_scores[2] + out.final_scores[3]) as f64 / 3.0;
                local_margin += opp_avg - (out.final_scores[0] as f64);
            }
            (local_wins, local_margin, 4usize)
        })
        .reduce(
            || (0.0, 0.0, 0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
        );

    (wins / total_matches as f64, margin_sum / total_matches as f64)
}

#[inline]
fn fitness(win_rate: f64, score_margin: f64) -> f64 {
    win_rate * 100.0 + score_margin * 0.55
}

fn generate_match_sets(num_sets: usize, seed: u64) -> Vec<Vec<Deal>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..num_sets)
        .map(|_| (0..22).map(|_| Deal::random(&mut rng)).collect())
        .collect()
}

/// Approximate standard normal draw via Box-Muller.
#[inline]
fn rand_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.gen_range(1e-12..1.0);
    let u2: f64 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn save_checkpoint(path: &Option<PathBuf>, theta: &[f64]) {
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let w = HeuristicWeights::from_vec(theta);
        if let Ok(json) = serde_json::to_string_pretty(&w) {
            let _ = fs::write(p, json);
        }
    }
}

/// Supercharged 2-Stage Mixed-League Self-Play Optimizer:
/// - **Stage 1: Multi-Scale Adaptive Step-Doubling Coordinate Pattern Search**
///   Sweeps all 74 parameters across 4 scales. Candidates are screened on CRN self-play,
///   confirmed on an independent `confirm_sets` gate vs 3x champion, AND checked against
///   both the Anchor and Mixed-League (`[init_champ, gen2, greedy]`) guard tables!
/// - **Stage 2: Block-Wise `(1 + 16)` Evolution Strategy (ES)**
///   Jointly mutates correlated parameter blocks (Passing, Spades/QS, Moon, Lead, Follow,
///   Slough/Endgame, Gen5-New, Full) with 16 offspring per generation on CRN batches,
///   promoting winners through the independent self-play + league confirmation gates.
pub fn run_spsa_self_play(
    initial: HeuristicWeights,
    anchor: &dyn Bot,
    cfg: &TuneConfig,
) -> (HeuristicWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = HeuristicWeights::param_scales();
    let dim = scales.len();

    let init_bot = HeuristicBot::new("init-champ", initial.clone());
    let gen2_bot = HeuristicBot::gen2();
    let greedy_bot = GreedyBot;

    let mut best_theta = initial.to_vec();
    let mut best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::new();
    let mut step_id = 0usize;

    let val_sets = generate_match_sets(cfg.confirm_sets, cfg.seed ^ 0x1234_5678_9ABC_DEF0);
    let (init_val_wr, init_val_m) =
        eval_on_shared_deals(&best_bot, [anchor, anchor, anchor], &val_sets, cfg.target_score);

    let league_val_sets = if cfg.league {
        generate_match_sets((cfg.confirm_sets / 2).max(200), cfg.seed ^ 0xDEAD_BEEF_CAFE_BABEu64)
    } else {
        Vec::new()
    };
    let (init_league_wr, init_league_m) = if cfg.league {
        eval_on_shared_deals(
            &best_bot,
            [&init_bot, &gen2_bot, &greedy_bot],
            &league_val_sets,
            cfg.target_score,
        )
    } else {
        (0.0, 0.0)
    };

    println!(
        "[TUNE] Initial vs anchor ({} dup): wr={:.2}% ({:+.2}) | league={} wr={:.2}% ({:+.2})",
        cfg.confirm_sets * 4,
        init_val_wr * 100.0,
        init_val_m,
        cfg.league,
        init_league_wr * 100.0,
        init_league_m
    );
    let mut best_val_wr = init_val_wr;
    let mut best_league_wr = init_league_wr;

    // Helper closure logic via inline macro-like helper function for dual validation gate
    let check_guards = |cand_bot: &HeuristicBot,
                        best_v_wr: f64,
                        best_l_wr: f64|
     -> (bool, f64, f64, f64) {
        let (val_wr, val_m) =
            eval_on_shared_deals(cand_bot, [anchor, anchor, anchor], &val_sets, cfg.target_score);
        if val_wr < best_v_wr - 0.0025 {
            return (false, val_wr, val_m, best_l_wr);
        }
        if cfg.league {
            let (l_wr, _l_m) = eval_on_shared_deals(
                cand_bot,
                [&init_bot, &gen2_bot, &greedy_bot],
                &league_val_sets,
                cfg.target_score,
            );
            if l_wr < best_l_wr - 0.0030 {
                return (false, val_wr, val_m, l_wr);
            }
            (true, val_wr, val_m, l_wr)
        } else {
            (true, val_wr, val_m, 0.0)
        }
    };

    // === Stage 1: Multi-Scale Adaptive Step-Doubling Coordinate Pattern Search ===
    let sweep_factors: [f64; 4] = if cfg.fine {
        [1.0, 0.5, 0.25, 0.12]
    } else {
        [2.0, 1.0, 0.5, 0.25]
    };
    println!(
        "\n[STAGE 1] Adaptive Step-Doubling Pattern Search ({} params x {:?}, {} eval / {} confirm matches)",
        dim,
        sweep_factors,
        cfg.sets_per_eval * 4,
        cfg.confirm_sets * 4
    );

    for (s_idx, &factor) in sweep_factors.iter().enumerate() {
        let mut sweep_accepts = 0usize;
        let mut order: Vec<usize> = (0..dim).collect();
        for i in (1..dim).rev() {
            let j = rng.gen_range(0..=i);
            order.swap(i, j);
        }

        for (pos, &idx) in order.iter().enumerate() {
            step_id += 1;
            let base_step = scales[idx] * factor;
            let batch_sets = generate_match_sets(
                cfg.sets_per_eval,
                cfg.seed.wrapping_add((step_id as u64) * 31337 + idx as u64),
            );

            let mut theta_p = best_theta.clone();
            let mut theta_m = best_theta.clone();
            theta_p[idx] += base_step;
            theta_m[idx] -= base_step;

            let bot_p = HeuristicBot::new("c+", HeuristicWeights::from_vec(&theta_p));
            let bot_m = HeuristicBot::new("c-", HeuristicWeights::from_vec(&theta_m));

            let (wr_p, m_p) = eval_on_shared_deals(
                &bot_p,
                [&best_bot, &best_bot, &best_bot],
                &batch_sets,
                cfg.target_score,
            );
            let (wr_m, m_m) = eval_on_shared_deals(
                &bot_m,
                [&best_bot, &best_bot, &best_bot],
                &batch_sets,
                cfg.target_score,
            );

            let (cand_wr, cand_m, cand_dir, cand_theta) = if fitness(wr_p, m_p) >= fitness(wr_m, m_m) {
                (wr_p, m_p, 1.0f64, theta_p)
            } else {
                (wr_m, m_m, -1.0f64, theta_m)
            };

            if (cand_wr > 0.2520 && cand_m > 0.03) || cand_wr > 0.2555 {
                let cand_bot = HeuristicBot::new("cand", HeuristicWeights::from_vec(&cand_theta));
                let confirm_sets = generate_match_sets(
                    cfg.confirm_sets,
                    cfg.seed.wrapping_add((step_id as u64) * 104729 + 13),
                );
                let (c_wr, c_m) = eval_on_shared_deals(
                    &cand_bot,
                    [&best_bot, &best_bot, &best_bot],
                    &confirm_sets,
                    cfg.target_score,
                );

                if (c_wr > 0.2512 && c_m > 0.015) || c_wr > 0.2545 {
                    let (ok, val_wr, _val_m, l_wr) =
                        check_guards(&cand_bot, best_val_wr, best_league_wr);
                    if ok {
                        best_theta = cand_theta;
                        best_bot =
                            HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                        if val_wr > best_val_wr {
                            best_val_wr = val_wr;
                        }
                        if l_wr > best_league_wr {
                            best_league_wr = l_wr;
                        }
                        save_checkpoint(&cfg.checkpoint_path, &best_theta);
                        sweep_accepts += 1;
                        let elapsed = start.elapsed().as_secs_f64();
                        println!(
                            "[PAT S{} {:>2}/{}] param[{:>2}] {}({:.2}) => h2h={:.2}% ({:+.2}) | val={:.2}% | lg={:.2}% ✓ ({:.1}s)",
                            s_idx + 1,
                            pos + 1,
                            dim,
                            idx,
                            if cand_dir > 0.0 { "+" } else { "-" },
                            base_step,
                            c_wr * 100.0,
                            c_m,
                            val_wr * 100.0,
                            l_wr * 100.0,
                            elapsed
                        );
                        logs.push(TuneStepLog {
                            iter: step_id,
                            stage: format!("pattern-s{}", s_idx + 1),
                            win_rate_vs_base: val_wr,
                            win_rate_vs_prev: c_wr,
                            avg_pts_diff: c_m,
                            accepted: true,
                            elapsed_secs: elapsed,
                        });

                        // Adaptive step-doubling: ride this winning gradient up to 3x!
                        let mut ride_step = base_step * 1.5;
                        for _ride in 0..3 {
                            step_id += 1;
                            let mut next_theta = best_theta.clone();
                            next_theta[idx] += cand_dir * ride_step;
                            let next_bot =
                                HeuristicBot::new("ride", HeuristicWeights::from_vec(&next_theta));
                            let ride_sets = generate_match_sets(
                                cfg.confirm_sets,
                                cfg.seed.wrapping_add((step_id as u64) * 65537 + 99),
                            );
                            let (r_wr, r_m) = eval_on_shared_deals(
                                &next_bot,
                                [&best_bot, &best_bot, &best_bot],
                                &ride_sets,
                                cfg.target_score,
                            );
                            if (r_wr > 0.2515 && r_m > 0.015) || r_wr > 0.255 {
                                let (rok, rv_wr, _rv_m, rl_wr) =
                                    check_guards(&next_bot, best_val_wr, best_league_wr);
                                if rok {
                                    best_theta = next_theta;
                                    best_bot = HeuristicBot::new(
                                        "champ",
                                        HeuristicWeights::from_vec(&best_theta),
                                    );
                                    if rv_wr > best_val_wr {
                                        best_val_wr = rv_wr;
                                    }
                                    if rl_wr > best_league_wr {
                                        best_league_wr = rl_wr;
                                    }
                                    save_checkpoint(&cfg.checkpoint_path, &best_theta);
                                    sweep_accepts += 1;
                                    let el = start.elapsed().as_secs_f64();
                                    println!(
                                        "   ↳ [RIDE] param[{:>2}] {}({:.2}) => h2h={:.2}% ({:+.2}) | val={:.2}% | lg={:.2}% ✓ ({:.1}s)",
                                        idx,
                                        if cand_dir > 0.0 { "+" } else { "-" },
                                        ride_step,
                                        r_wr * 100.0,
                                        r_m,
                                        rv_wr * 100.0,
                                        rl_wr * 100.0,
                                        el
                                    );
                                    logs.push(TuneStepLog {
                                        iter: step_id,
                                        stage: format!("ride-s{}", s_idx + 1),
                                        win_rate_vs_base: rv_wr,
                                        win_rate_vs_prev: r_wr,
                                        avg_pts_diff: r_m,
                                        accepted: true,
                                        elapsed_secs: el,
                                    });
                                    ride_step *= 1.5;
                                    continue;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        println!(
            "[PAT S{}] Sweep complete: {} improvements accepted | val={:.2}% | league={:.2}% ({:.1}s)",
            s_idx + 1,
            sweep_accepts,
            best_val_wr * 100.0,
            best_league_wr * 100.0,
            start.elapsed().as_secs_f64()
        );
    }

    // === Stage 2: Block-Wise (1 + 16) Evolution Strategy ===
    let es_rounds = cfg.iterations;
    let lambda = 16usize;
    let blocks: [(&str, std::ops::Range<usize>); 8] = [
        ("passing-spades", 0..10),
        ("passing-all", 0..26),
        ("moon", 21..29),
        ("lead", 29..41),
        ("follow", 41..53),
        ("slough+endgame", 53..68),
        ("gen5-new", 68..dim),
        ("full", 0..dim),
    ];
    println!(
        "\n[STAGE 2] Block-Wise (1+{}) Mixed-League Evolution Strategy ({} rounds)",
        lambda, es_rounds
    );

    let mut es_accepts = 0usize;
    for r in 1..=es_rounds {
        step_id += 1;
        let (block_name, range) = blocks[(r - 1) % blocks.len()].clone();
        let sigma = cfg.spsa_c * (1.0 - 0.65 * (r as f64 / es_rounds.max(1) as f64));
        let batch_sets = generate_match_sets(
            cfg.sets_per_eval,
            cfg.seed.wrapping_add((step_id as u64) * 514229 + r as u64),
        );

        let mut best_off_fit = f64::NEG_INFINITY;
        let mut best_off_wr = 0.0f64;
        let mut best_off_m = 0.0f64;
        let mut best_off_theta = best_theta.clone();

        for _k in 0..lambda {
            let mut cand = best_theta.clone();
            let block_len = range.end - range.start;
            let p_mut = if block_len <= 10 { 0.85 } else { 0.35 };
            let mut touched = 0;
            for i in range.clone() {
                if rng.gen_bool(p_mut) {
                    cand[i] += rand_normal(&mut rng) * scales[i] * sigma;
                    touched += 1;
                }
            }
            if touched == 0 {
                let pick = rng.gen_range(range.clone());
                cand[pick] += rand_normal(&mut rng) * scales[pick] * sigma;
            }

            let bot = HeuristicBot::new("es", HeuristicWeights::from_vec(&cand));
            let (wr, m) = eval_on_shared_deals(
                &bot,
                [&best_bot, &best_bot, &best_bot],
                &batch_sets,
                cfg.target_score,
            );
            let f = fitness(wr, m);
            if f > best_off_fit {
                best_off_fit = f;
                best_off_wr = wr;
                best_off_m = m;
                best_off_theta = cand;
            }
        }

        if (best_off_wr > 0.2535 && best_off_m > 0.04) || best_off_wr > 0.257 {
            let cand_bot = HeuristicBot::new("es-cand", HeuristicWeights::from_vec(&best_off_theta));
            let confirm_sets = generate_match_sets(
                cfg.confirm_sets,
                cfg.seed.wrapping_add((step_id as u64) * 73856093 + 3),
            );
            let (c_wr, c_m) = eval_on_shared_deals(
                &cand_bot,
                [&best_bot, &best_bot, &best_bot],
                &confirm_sets,
                cfg.target_score,
            );
            if (c_wr > 0.2515 && c_m > 0.015) || c_wr > 0.255 {
                let (ok, val_wr, _val_m, l_wr) =
                    check_guards(&cand_bot, best_val_wr, best_league_wr);
                if ok {
                    best_theta = best_off_theta;
                    best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                    if val_wr > best_val_wr {
                        best_val_wr = val_wr;
                    }
                    if l_wr > best_league_wr {
                        best_league_wr = l_wr;
                    }
                    save_checkpoint(&cfg.checkpoint_path, &best_theta);
                    es_accepts += 1;
                    let el = start.elapsed().as_secs_f64();
                    println!(
                        "[ES {:>2}/{}] block={:<14} => h2h={:.2}% ({:+.2}) | val={:.2}% | lg={:.2}% ACCEPTED ✓ ({:.1}s)",
                        r,
                        es_rounds,
                        block_name,
                        c_wr * 100.0,
                        c_m,
                        val_wr * 100.0,
                        l_wr * 100.0,
                        el
                    );
                    logs.push(TuneStepLog {
                        iter: step_id,
                        stage: format!("es-{}", block_name),
                        win_rate_vs_base: val_wr,
                        win_rate_vs_prev: c_wr,
                        avg_pts_diff: c_m,
                        accepted: true,
                        elapsed_secs: el,
                    });
                }
            }
        }
    }
    println!(
        "[STAGE 2] ES complete: {} improvements accepted | final val={:.2}% | league={:.2}% ({:.1}s)",
        es_accepts,
        best_val_wr * 100.0,
        best_league_wr * 100.0,
        start.elapsed().as_secs_f64()
    );

    (HeuristicWeights::from_vec(&best_theta), logs)
}
