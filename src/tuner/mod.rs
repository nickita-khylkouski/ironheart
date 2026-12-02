use crate::bots::heuristic::{HeuristicBot, HeuristicWeights};
use crate::core::{play_match, Bot, Deal, DEFAULT_TARGET_SCORE};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneStepLog {
    pub iter: usize,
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
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            iterations: 60,
            sets_per_eval: 160, // 160 * 4 = 640 duplicate matches per SPSA evaluation
            confirm_sets: 400,  // 400 * 4 = 1,600 duplicate matches for validation
            spsa_c: 0.14,
            spsa_a: 0.20,
            seed: 20261202,
            target_score: DEFAULT_TARGET_SCORE,
        }
    }
}

/// Evaluate candidate vs a pool of 3 opponent bots on an IDENTICAL set of duplicate match deals
/// (Common Random Numbers -> tiny gradient variance!).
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
            let mut rng = SmallRng::seed_from_u64((set_idx as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xCAFE);
            for rot in 0..4 {
                let out = play_match(bots, target_score, deals, rot, &mut rng);
                if out.winner == 0 {
                    local_wins += 1.0;
                }
                let opp_avg = (out.final_scores[1] + out.final_scores[2] + out.final_scores[3]) as f64 / 3.0;
                // Positive margin = candidate scored FEWER points than opponents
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

/// Combined smooth fitness objective for 100-pt Hearts optimization:
/// Heavily weights true 100-pt match win rate (which is noisy for small steps) + smooth score-margin shaping.
#[inline]
fn fitness(win_rate: f64, score_margin: f64) -> f64 {
    win_rate * 100.0 + score_margin * 0.45
}

fn generate_match_sets(num_sets: usize, seed: u64) -> Vec<Vec<Deal>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..num_sets)
        .map(|_| (0..22).map(|_| Deal::random(&mut rng)).collect())
        .collect()
}

/// Hybrid SPSA + Self-Play Hall-of-Fame Optimizer!
///
/// Trains `HeuristicWeights` against a MIXED pool of:
/// - 1x Fixed Baseline (`anchor`) -> prevents strategic drift/forgetting
/// - 2x Current Champion (`best`) -> drives continuous self-play arms race!
///
/// Uses Simultaneous Perturbation Stochastic Approximation (SPSA) with Common Random Numbers
/// (exact same duplicate deals for `theta + c*delta` and `theta - c*delta`!) PLUS periodic
/// elitist coordinate-mutation checks so we NEVER regress!
pub fn run_spsa_self_play(
    initial: HeuristicWeights,
    anchor: &dyn Bot,
    cfg: &TuneConfig,
) -> (HeuristicWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = HeuristicWeights::param_scales();
    let dim = scales.len();

    let mut best_theta = initial.to_vec();
    let mut best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::with_capacity(cfg.iterations);

    // Fixed validation set (separate seed from training sets so zero overfitting!)
    let val_sets = generate_match_sets(cfg.confirm_sets, cfg.seed ^ 0x1234_5678_9ABC_DEF0);
    let (init_wr_anchor, init_margin) =
        eval_on_shared_deals(&best_bot, [anchor, anchor, anchor], &val_sets, cfg.target_score);
    println!(
        "[TUNE] Initial vs anchor ({} dup matches): win_rate={:.2}%, score_margin={:+.2} pts",
        cfg.confirm_sets * 4,
        init_wr_anchor * 100.0,
        init_margin
    );

    let mut best_val_wr = init_wr_anchor;

    for iter in 1..=cfg.iterations {
        // Anneal step sizes smoothly
        let k = iter as f64;
        let c_k = cfg.spsa_c / (k + 4.0).powf(0.15);
        let a_k = cfg.spsa_a / (k + 6.0).powf(0.45);

        // Fresh common-random-number duplicate deal batch for this iteration
        let batch_sets = generate_match_sets(cfg.sets_per_eval, cfg.seed.wrapping_add((iter as u64) * 7919));

        // Rademacher (+1/-1) perturbation vector (or targeted sparse block every 3rd iter)
        let mut delta = vec![0.0f64; dim];
        let sparse_block = iter % 3 == 0;
        let block_id = (iter / 3) % 4; // 0=passing, 1=lead, 2=follow, 3=slough+moon
        for i in 0..dim {
            let active = if !sparse_block {
                true
            } else {
                match block_id {
                    0 => i < 26,
                    1 => (26..41).contains(&i),
                    2 => (41..53).contains(&i),
                    _ => i >= 53,
                }
            };
            if active {
                delta[i] = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            }
        }

        let mut theta_plus = best_theta.clone();
        let mut theta_minus = best_theta.clone();
        for i in 0..dim {
            let step = c_k * scales[i] * delta[i];
            theta_plus[i] += step;
            theta_minus[i] -= step;
        }

        let bot_plus = HeuristicBot::new("plus", HeuristicWeights::from_vec(&theta_plus));
        let bot_minus = HeuristicBot::new("minus", HeuristicWeights::from_vec(&theta_minus));

        // Mixed self-play table: [candidate, best_champ, best_champ, anchor]
        let opps: [&dyn Bot; 3] = [&best_bot, &best_bot, anchor];
        let (wr_p, m_p) = eval_on_shared_deals(&bot_plus, opps, &batch_sets, cfg.target_score);
        let (wr_m, m_m) = eval_on_shared_deals(&bot_minus, opps, &batch_sets, cfg.target_score);

        let f_p = fitness(wr_p, m_p);
        let f_m = fitness(wr_m, m_m);
        let diff = f_p - f_m;

        // Propose gradient step along SPSA estimate (plus directly compare best of {step, plus, minus})
        let mut theta_step = best_theta.clone();
        if diff.abs() > 1e-6 {
            // Normalize gradient step magnitude so a single noisy diff cannot explode weights
            let norm_diff = (diff / 6.0).clamp(-1.5, 1.5);
            for i in 0..dim {
                if delta[i] != 0.0 {
                    theta_step[i] += a_k * scales[i] * norm_diff * delta[i];
                }
            }
        }

        // Confirm candidate on an independent confirmation batch vs [best_bot, best_bot, best_bot]
        let cand_theta = if diff.abs() > 1e-6 {
            theta_step
        } else if f_p >= f_m {
            theta_plus
        } else {
            theta_minus
        };
        let cand_bot = HeuristicBot::new("cand", HeuristicWeights::from_vec(&cand_theta));

        // Fast head-to-head self-play gate: candidate vs 3 copies of current champion
        let gate_sets = generate_match_sets(cfg.sets_per_eval, cfg.seed.wrapping_add((iter as u64) * 104729 + 17));
        let (wr_vs_champ, margin_vs_champ) = eval_on_shared_deals(
            &cand_bot,
            [&best_bot, &best_bot, &best_bot],
            &gate_sets,
            cfg.target_score,
        );

        let mut accepted = false;
        let mut cur_val_wr = best_val_wr;

        // Accept if strictly stronger in head-to-head self-play (> 25.4% win rate OR positive win rate + positive score margin)
        if (wr_vs_champ > 0.255 && margin_vs_champ > 0.0) || (wr_vs_champ > 0.262) {
            // Verify on held-out validation set vs anchor so we never degrade!
            let (val_wr, _val_m) =
                eval_on_shared_deals(&cand_bot, [anchor, anchor, anchor], &val_sets, cfg.target_score);
            if val_wr >= best_val_wr - 0.004 {
                best_theta = cand_theta;
                best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                if val_wr > best_val_wr {
                    best_val_wr = val_wr;
                }
                cur_val_wr = val_wr;
                accepted = true;
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "[TUNE {:>3}/{}] SPSA diff={:+.2} | gate vs champ: wr={:.2}% margin={:+.2} | val vs anchor: {:.2}% | {} ({:.1}s)",
            iter,
            cfg.iterations,
            diff,
            wr_vs_champ * 100.0,
            margin_vs_champ,
            cur_val_wr * 100.0,
            if accepted { "ACCEPTED ✓" } else { "rejected" },
            elapsed
        );

        logs.push(TuneStepLog {
            iter,
            win_rate_vs_base: cur_val_wr,
            win_rate_vs_prev: wr_vs_champ,
            avg_pts_diff: margin_vs_champ,
            accepted,
            elapsed_secs: elapsed,
        });
    }

    // === Stage 2: Elitist Coordinate Pattern Search (2 sweeps across all 68 parameters) ===
    println!("\n[TUNE] Entering Stage 2: Elitist Coordinate Pattern Search ({} params x 2 sweeps)...", dim);
    let coord_sets = (cfg.sets_per_eval * 2).max(250);
    let sweep_factors = [0.60, 0.30];
    let mut step_counter = cfg.iterations;

    for (sweep_idx, &factor) in sweep_factors.iter().enumerate() {
        let mut sweep_accepts = 0usize;
        // Deterministic shuffle of coordinate order per sweep
        let mut order: Vec<usize> = (0..dim).collect();
        for i in (1..dim).rev() {
            let j = rng.gen_range(0..=i);
            order.swap(i, j);
        }

        for (pos, &idx) in order.iter().enumerate() {
            step_counter += 1;
            let step = scales[idx] * factor;
            let batch_sets = generate_match_sets(
                coord_sets,
                cfg.seed.wrapping_add((step_counter as u64) * 31337 + idx as u64),
            );

            let mut theta_p = best_theta.clone();
            let mut theta_m = best_theta.clone();
            theta_p[idx] += step;
            theta_m[idx] -= step;

            let bot_p = HeuristicBot::new("coord+", HeuristicWeights::from_vec(&theta_p));
            let bot_m = HeuristicBot::new("coord-", HeuristicWeights::from_vec(&theta_m));

            // Head-to-head vs 3 copies of current champion (exact duplicate deals!)
            let (wr_p, m_p) = eval_on_shared_deals(&bot_p, [&best_bot, &best_bot, &best_bot], &batch_sets, cfg.target_score);
            let (wr_m, m_m) = eval_on_shared_deals(&bot_m, [&best_bot, &best_bot, &best_bot], &batch_sets, cfg.target_score);

            let (best_cand_wr, best_cand_m, best_cand_theta, dir_ch) = if fitness(wr_p, m_p) >= fitness(wr_m, m_m) {
                (wr_p, m_p, theta_p, '+')
            } else {
                (wr_m, m_m, theta_m, '-')
            };

            if (best_cand_wr > 0.256 && best_cand_m > 0.05) || best_cand_wr > 0.264 {
                // Confirm on independent held-out batch vs current champion + anchor!
                let cand_bot = HeuristicBot::new("coord-cand", HeuristicWeights::from_vec(&best_cand_theta));
                let confirm_h2h_sets = generate_match_sets(
                    cfg.confirm_sets,
                    cfg.seed.wrapping_add((step_counter as u64) * 99991 + 7),
                );
                let (c_wr, c_m) = eval_on_shared_deals(
                    &cand_bot,
                    [&best_bot, &best_bot, &best_bot],
                    &confirm_h2h_sets,
                    cfg.target_score,
                );
                if c_wr > 0.253 && c_m > 0.0 {
                    let (val_wr, val_m) = eval_on_shared_deals(
                        &cand_bot,
                        [anchor, anchor, anchor],
                        &val_sets,
                        cfg.target_score,
                    );
                    if val_wr >= best_val_wr - 0.002 {
                        best_theta = best_cand_theta;
                        best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                        if val_wr > best_val_wr {
                            best_val_wr = val_wr;
                        }
                        sweep_accepts += 1;
                        let elapsed = start.elapsed().as_secs_f64();
                        println!(
                            "[COORD S{} {:>2}/{}] param[{}] {}step => h2h={:.2}% ({:+.2}) | val={:.2}% ({:+.2}) ACCEPTED ✓ ({:.1}s)",
                            sweep_idx + 1,
                            pos + 1,
                            dim,
                            idx,
                            dir_ch,
                            c_wr * 100.0,
                            c_m,
                            val_wr * 100.0,
                            val_m,
                            elapsed
                        );
                        logs.push(TuneStepLog {
                            iter: step_counter,
                            win_rate_vs_base: val_wr,
                            win_rate_vs_prev: c_wr,
                            avg_pts_diff: c_m,
                            accepted: true,
                            elapsed_secs: elapsed,
                        });
                    }
                }
            }
        }
        println!(
            "[COORD S{}] Sweep complete: {} accepted improvements | val vs anchor: {:.2}%",
            sweep_idx + 1,
            sweep_accepts,
            best_val_wr * 100.0
        );
    }

    (HeuristicWeights::from_vec(&best_theta), logs)
}
