use crate::arena::{MatchRules, mean_se_ci};
use crate::bots::GreedyBot;
use crate::bots::heuristic::{HeuristicBot, HeuristicWeights};
use crate::bots::nnue::PassRankerNet;
use crate::core::{Bot, DEFAULT_TARGET_SCORE, Deal, MatchObjective};
use crate::ml::ihbn::IhbnModel;
use crate::search::{GrandmasterBot, PimcConfig, SearchWeights};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Optional neural belief & pass ranker models attached to `GrandmasterBot` instances
/// during tuning (`run_cma_es_search_weights`, `run_cma_es_gm_heuristic`).
#[derive(Clone, Default)]
pub struct TuneNeuralModels {
    pub belief: Option<Arc<IhbnModel>>,
    pub pass: Option<Arc<PassRankerNet>>,
}

impl fmt::Debug for TuneNeuralModels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TuneNeuralModels")
            .field("belief", &self.belief.is_some())
            .field("pass", &self.pass.is_some())
            .finish()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneStepLog {
    #[serde(default)]
    pub objective: MatchObjective,
    pub iter: usize,
    pub stage: String,
    #[serde(alias = "win_rate_vs_base")]
    pub objective_share_vs_base: f64,
    #[serde(alias = "win_rate_vs_prev")]
    pub objective_share_vs_prev: f64,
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
    #[serde(default)]
    pub objective: MatchObjective,
    #[serde(default)]
    pub allow_moon_minus_26: bool,
    /// Use fine-grained coordinate sweeps `[1.0, 0.5, 0.25, 0.12]` (ideal when polishing a strong champion).
    #[serde(default)]
    pub fine: bool,
    /// Enable Mixed-League evaluation.
    #[serde(default = "default_league")]
    pub league: bool,
    /// Optional path to write live weight checkpoints on every accepted improvement.
    #[serde(skip)]
    pub checkpoint_path: Option<PathBuf>,
    /// Optional neural belief & pass models used by `gm-fast` bots during tuning.
    #[serde(skip)]
    pub neural: TuneNeuralModels,
}

fn default_league() -> bool {
    true
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            iterations: 40,
            sets_per_eval: 200,
            confirm_sets: 600,
            spsa_c: 0.25,
            spsa_a: 0.30,
            seed: 20261202,
            target_score: DEFAULT_TARGET_SCORE,
            objective: MatchObjective::WinnerTakeAll,
            allow_moon_minus_26: false,
            fine: false,
            league: true,
            checkpoint_path: None,
            neural: TuneNeuralModels::default(),
        }
    }
}

/// Evaluate ANY challenger bot vs 3 opponent bots on an IDENTICAL set of duplicate match deals
/// (Common Random Numbers -> minimal variance!).
/// Returns `(win_rate, avg_score_margin_vs_opps, paired_se_win_rate)`.
pub fn eval_bot_on_shared_deals(
    cand: &dyn Bot,
    opps: [&dyn Bot; 3],
    match_deals: &[Vec<Deal>],
    target_score: u16,
) -> (f64, f64, f64) {
    evaluate(cand, opps, match_deals, MatchRules::classic(target_score))
}

impl TuneConfig {
    fn evaluate(
        &self,
        cand: &dyn Bot,
        opps: [&dyn Bot; 3],
        deals: &[Vec<Deal>],
    ) -> (f64, f64, f64) {
        let rules = MatchRules {
            target_score: self.target_score,
            objective: self.objective,
            allow_moon_minus_26: self.allow_moon_minus_26,
        };
        evaluate(cand, opps, deals, rules)
    }

    fn fitness(&self, objective_share: f64, score_margin: f64) -> f64 {
        let classic_margin =
            self.objective == MatchObjective::WinnerTakeAll && !self.allow_moon_minus_26;
        objective_share * 100.0
            + if classic_margin {
                score_margin * 0.12
            } else {
                0.0
            }
    }

    fn build_gm_fast(
        &self,
        label: &str,
        weights: HeuristicWeights,
        search_weights: SearchWeights,
    ) -> GrandmasterBot {
        GrandmasterBot::with_search_weights(label, weights, search_weights, PimcConfig::fast())
            .with_neural_models(self.neural.belief.clone(), None, self.neural.pass.clone())
            .with_pass_rules(self.objective, self.allow_moon_minus_26)
    }
}

/// First component is the fraction of total terminal utility (equal-seat baseline 0.25).
/// The standard error is across complete four-rotation sets.
fn evaluate(
    cand: &dyn Bot,
    opps: [&dyn Bot; 3],
    match_deals: &[Vec<Deal>],
    rules: MatchRules,
) -> (f64, f64, f64) {
    let bots: [&dyn Bot; 4] = [cand, opps[0], opps[1], opps[2]];
    let per_set: Vec<(f64, f64)> = match_deals
        .par_iter()
        .enumerate()
        .map(|(set_idx, deals)| {
            let mut local_share = 0.0f64;
            let mut local_margin = 0.0f64;
            let mut rng =
                SmallRng::seed_from_u64((set_idx as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xCAFE);
            for rot in 0..4 {
                let out = match rules.objective {
                    MatchObjective::PlayOkPairwise | MatchObjective::PlayOkSharedFirst => rules.play_match(bots, deals, rot, &mut rng.clone()),
                    MatchObjective::WinnerTakeAll if !rules.allow_moon_minus_26 => rules.play_match(bots, deals, rot, &mut rng),
                    MatchObjective::WinnerTakeAll => rules.play_match(bots, deals, rot, &mut rng.clone()),
                };
                local_share += out.objective_share(rules.objective);
                let opp_avg = out.defender_mean();
                local_margin += opp_avg - (out.final_scores[0] as f64);
            }
            (local_share / 4.0, local_margin / 4.0)
        })
        .collect();

    let shares: Vec<_> = per_set.iter().map(|&(share, _)| share).collect();
    let (mean_share, se, _, _) = mean_se_ci(&shares);
    let mean_margin =
        per_set.iter().map(|&(_, margin)| margin).sum::<f64>() / per_set.len().max(1) as f64;
    (mean_share, mean_margin, se)
}

/// Legacy wrapper for `HeuristicBot` callers.
pub fn eval_on_shared_deals(
    cand: &HeuristicBot,
    opps: [&dyn Bot; 3],
    match_deals: &[Vec<Deal>],
    target_score: u16,
) -> (f64, f64) {
    let (wr, m, _) = eval_bot_on_shared_deals(cand, opps, match_deals, target_score);
    (wr, m)
}

fn generate_match_sets(num_sets: usize, seed: u64) -> Vec<Vec<Deal>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..num_sets)
        .map(|_| (0..24).map(|_| Deal::random(&mut rng)).collect())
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

fn save_search_checkpoint(path: &Option<PathBuf>, theta: &[f64]) {
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let w = SearchWeights::from_vec(theta);
        if let Ok(json) = serde_json::to_string_pretty(&w) {
            let _ = fs::write(p, json);
        }
    }
}

/// Mirrored-Sampling Separable CMA-ES (`sep-CMA-ES`, Ros & Hansen 2008) with
/// Active Multi-Table Mixed-League Fitness & Unbiased Fresh-Seed Paired-z Confirmation Gate.
///
/// Key Gen 7 breakthroughs over legacy Pattern + (1+16)-ES:
/// 1. **Antithetic Mirrored Pairs (`m ± σ · D ⊙ z_k`)** on shared CRN deals cancel 1st-order deal variance.
/// 2. **2-Stage CRN Racing** inside each generation (screen λ=24 on half batch, promote top 10 to full batch).
/// 3. **Active Multi-Table League Objective**: 40% Frontier Self-Play + 25% PFSP Hall-of-Fame + 20% Gen 6 Anchor + 15% Exploit.
/// 4. **Zero Fixed-Seed Validation Ratchet**: confirmation always uses FRESH paired-z tests (`z >= 1.5`).
pub fn run_cma_es_self_play(
    initial: HeuristicWeights,
    anchor: &dyn Bot,
    cfg: &TuneConfig,
) -> (HeuristicWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = HeuristicWeights::param_scales();
    let dim = scales.len();
    let d_f = dim as f64;

    let gen6_bot = HeuristicBot::gen6();
    let gen5_bot = HeuristicBot::gen5();
    let gen2_bot = HeuristicBot::gen2();
    let greedy_bot = GreedyBot;

    let mut mean = initial.to_vec();
    let mut best_theta = mean.clone();
    let mut best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));

    // Hall of Fame archive for PFSP mixed-table diversity
    let mut hof: Vec<HeuristicBot> = vec![
        HeuristicBot::gen6(),
        HeuristicBot::gen5(),
        HeuristicBot::gen2(),
        HeuristicBot::new("init", initial.clone()),
    ];

    // sep-CMA-ES state (Ros & Hansen 2008)
    let lambda = 24usize; // 12 mirrored pairs
    let mu = 10usize;
    let raw_w: Vec<f64> = (1..=mu)
        .map(|i| ((mu as f64 + 0.5).ln() - (i as f64).ln()).max(0.0))
        .collect();
    let w_sum: f64 = raw_w.iter().sum();
    let weights: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    let c_sigma = (mu_eff + 2.0) / (d_f + mu_eff + 5.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (d_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = (4.0 + mu_eff / d_f) / (d_f + 4.0 + 2.0 * mu_eff / d_f);
    let c_1 = 2.0 / ((d_f + 1.3).powi(2) + mu_eff);
    let c_mu = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d_f + 2.0).powi(2) + mu_eff))
        .min(1.0 - c_1);
    let chi_n = d_f.sqrt() * (1.0 - 1.0 / (4.0 * d_f) + 1.0 / (21.0 * d_f * d_f));

    let mut sigma = if cfg.fine { cfg.spsa_c * 0.55 } else { cfg.spsa_c };
    let mut diag_d: Vec<f64> = scales.iter().map(|&s| s.max(1e-3)).collect();
    let mut p_sigma = vec![0.0f64; dim];
    let mut p_c = vec![0.0f64; dim];

    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::new();

    // Read-only initial telemetry against anchor & Gen 6 (never ratcheted!)
    let init_sets = generate_match_sets(cfg.confirm_sets, cfg.seed ^ 0xA11C_E001);
    let (init_anc_wr, init_anc_m, _) = cfg.evaluate(
        &best_bot,
        [anchor, anchor, anchor],
        &init_sets,
    );
    let (init_g6_wr, init_g6_m, _) = cfg.evaluate(
        &best_bot,
        [&gen6_bot, &gen6_bot, &gen6_bot],
        &init_sets,
    );
    println!(
        "[CMA-ES] Init ({} params, λ={}, μ={}, σ={:.3}) | vs anchor={:.2}% ({:+.2}) | vs Gen6={:.2}% ({:+.2})",
        dim,
        lambda,
        mu,
        sigma,
        init_anc_wr * 100.0,
        init_anc_m,
        init_g6_wr * 100.0,
        init_g6_m
    );

    let eval_mixed_league = |cand: &HeuristicBot,
                             champ: &HeuristicBot,
                             hof_a: &HeuristicBot,
                             hof_b: &HeuristicBot,
                             sets_sp: &[Vec<Deal>],
                             sets_hof: &[Vec<Deal>],
                             sets_g6: &[Vec<Deal>],
                             sets_exp: &[Vec<Deal>]|
     -> (f64, f64) {
        let (wr_sp, m_sp, _) =
            cfg.evaluate(cand, [champ, champ, champ], sets_sp);
        if !cfg.league {
            return (wr_sp, cfg.fitness(wr_sp, m_sp));
        }
        let (wr_hof, m_hof, _) =
            cfg.evaluate(cand, [hof_a, hof_b, champ], sets_hof);
        let (wr_g6, m_g6, _) = cfg.evaluate(
            cand,
            [&gen6_bot, &gen6_bot, &gen6_bot],
            sets_g6,
        );
        let (wr_exp, m_exp, _) = cfg.evaluate(
            cand,
            [&gen2_bot, &greedy_bot, champ],
            sets_exp,
        );
        let wr = 0.40 * wr_sp + 0.25 * wr_hof + 0.20 * wr_g6 + 0.15 * wr_exp;
        let fit = 0.40 * cfg.fitness(wr_sp, m_sp)
            + 0.25 * cfg.fitness(wr_hof, m_hof)
            + 0.20 * cfg.fitness(wr_g6, m_g6)
            + 0.15 * cfg.fitness(wr_exp, m_exp);
        (wr, fit)
    };

    let mut accepts = 0usize;
    let total_gens = cfg.iterations.max(1);

    for gen_idx in 1..=total_gens {
        let g_seed = cfg.seed.wrapping_add((gen_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let half_sets = (cfg.sets_per_eval / 2).max(40);
        let sp_n = ((half_sets as f64) * 0.45).round().max(24.0) as usize;
        let hof_n = ((half_sets as f64) * 0.25).round().max(16.0) as usize;
        let g6_n = ((half_sets as f64) * 0.20).round().max(12.0) as usize;
        let exp_n = ((half_sets as f64) * 0.15).round().max(10.0) as usize;

        let sets_sp_1 = generate_match_sets(sp_n, g_seed ^ 0x1111);
        let sets_hof_1 = generate_match_sets(hof_n, g_seed ^ 0x2222);
        let sets_g6_1 = generate_match_sets(g6_n, g_seed ^ 0x3333);
        let sets_exp_1 = generate_match_sets(exp_n, g_seed ^ 0x4444);

        let hof_a_idx = rng.gen_range(0..hof.len());
        let hof_b_idx = rng.gen_range(0..hof.len());
        let hof_a = &hof[hof_a_idx];
        let hof_b = &hof[hof_b_idx];

        // Generate λ/2 antithetic mirrored pairs
        let mut z_vecs: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        let mut x_vecs: Vec<Vec<f64>> = Vec::with_capacity(lambda);
        for _ in 0..(lambda / 2) {
            let z: Vec<f64> = (0..dim).map(|_| rand_normal(&mut rng)).collect();
            let xp: Vec<f64> = (0..dim)
                .map(|i| mean[i] + sigma * diag_d[i] * z[i])
                .collect();
            let xm: Vec<f64> = (0..dim)
                .map(|i| mean[i] - sigma * diag_d[i] * z[i])
                .collect();
            let zm: Vec<f64> = z.iter().map(|&v| -v).collect();
            z_vecs.push(z);
            x_vecs.push(xp);
            z_vecs.push(zm);
            x_vecs.push(xm);
        }

        // Stage 1 screen across all λ candidates
        let mut stage1: Vec<(usize, f64, f64)> = (0..lambda)
            .map(|k| {
                let cand_bot = HeuristicBot::new("cma", HeuristicWeights::from_vec(&x_vecs[k]));
                let (wr, fit) = eval_mixed_league(
                    &cand_bot,
                    &best_bot,
                    hof_a,
                    hof_b,
                    &sets_sp_1,
                    &sets_hof_1,
                    &sets_g6_1,
                    &sets_exp_1,
                );
                (k, fit, wr)
            })
            .collect();
        stage1.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Stage 2 CRN race for top (mu + 2) finalists on fresh extra sets
        let finalists = (mu + 2).min(lambda);
        let sets_sp_2 = generate_match_sets(sp_n, g_seed ^ 0x5555);
        let sets_hof_2 = generate_match_sets(hof_n, g_seed ^ 0x6666);
        let sets_g6_2 = generate_match_sets(g6_n, g_seed ^ 0x7777);
        let sets_exp_2 = generate_match_sets(exp_n, g_seed ^ 0x8888);

        let mut ranked: Vec<(usize, f64, f64)> = stage1[..finalists]
            .iter()
            .map(|&(k, fit1, wr1)| {
                let cand_bot = HeuristicBot::new("cma2", HeuristicWeights::from_vec(&x_vecs[k]));
                let (wr2, fit2) = eval_mixed_league(
                    &cand_bot,
                    &best_bot,
                    hof_a,
                    hof_b,
                    &sets_sp_2,
                    &sets_hof_2,
                    &sets_g6_2,
                    &sets_exp_2,
                );
                (k, 0.5 * (fit1 + fit2), 0.5 * (wr1 + wr2))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Weighted recombination update
        let old_mean = mean.clone();
        let mut z_mean = vec![0.0f64; dim];
        for (rank_i, &(k, _, _)) in ranked.iter().take(mu).enumerate() {
            let wi = weights[rank_i];
            for d in 0..dim {
                z_mean[d] += wi * z_vecs[k][d];
            }
        }
        for d in 0..dim {
            mean[d] = old_mean[d] + sigma * diag_d[d] * z_mean[d];
        }
        // Clamp mean into valid physical parameter space
        mean = HeuristicWeights::from_vec(&mean).to_vec();

        // Update isotropic evolution path p_sigma & global step size sigma (CSA)
        let coeff_ps = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0f64;
        for d in 0..dim {
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + coeff_ps * z_mean[d];
            ps_norm_sq += p_sigma[d] * p_sigma[d];
        }
        let ps_norm = ps_norm_sq.sqrt();
        sigma *= ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp();
        sigma = sigma.clamp(0.03, 0.65);

        // Update covariance evolution path p_c & separable diagonal D
        let h_sig = if ps_norm / (1.0 - (1.0 - c_sigma).powi(2 * gen_idx as i32)).sqrt()
            < (1.4 + 2.0 / (d_f + 1.0)) * chi_n
        {
            1.0
        } else {
            0.0
        };
        let coeff_pc = h_sig * (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for d in 0..dim {
            p_c[d] = (1.0 - c_c) * p_c[d] + coeff_pc * diag_d[d] * z_mean[d];
        }

        // Diagonal variance update (Ros & Hansen sep-CMA-ES)
        let c1_adj = c_1 * (d_f + 2.0) / 3.0;
        let cmu_adj = (c_mu * (d_f + 2.0) / 3.0).min(1.0 - c1_adj);
        let base_decay = (1.0 - c1_adj - cmu_adj).max(0.1);
        for d in 0..dim {
            let mut rank_mu_d = 0.0f64;
            for (rank_i, &(k, _, _)) in ranked.iter().take(mu).enumerate() {
                let y = diag_d[d] * z_vecs[k][d];
                rank_mu_d += weights[rank_i] * y * y;
            }
            let c_dd = base_decay * diag_d[d] * diag_d[d]
                + c1_adj * p_c[d] * p_c[d]
                + cmu_adj * rank_mu_d;
            let lo = scales[d] * 0.15;
            let hi = scales[d] * 2.50;
            diag_d[d] = c_dd.max(1e-12).sqrt().clamp(lo, hi);
        }

        // Every 2 generations (or final gen): unbiased FRESH-seed confirmation gate!
        if gen_idx % 2 == 0 || gen_idx == total_gens {
            // Test both the recombined mean AND the generation's single best offspring on fresh deals
            let best_off_idx = ranked[0].0;
            let cand_mean = HeuristicBot::new("cma-mean", HeuristicWeights::from_vec(&mean));
            let cand_off =
                HeuristicBot::new("cma-off", HeuristicWeights::from_vec(&x_vecs[best_off_idx]));
            let c_sets = generate_match_sets(
                cfg.confirm_sets,
                cfg.seed.wrapping_add((gen_idx as u64).wrapping_mul(104729) + 77),
            );
            let (wr_m, mg_m, se_m) = cfg.evaluate(
                &cand_mean,
                [&best_bot, &best_bot, &best_bot],
                &c_sets,
            );
            let (wr_o, mg_o, se_o) = cfg.evaluate(
                &cand_off,
                [&best_bot, &best_bot, &best_bot],
                &c_sets,
            );
            let (pick_theta, pick_wr, pick_mg, pick_se, pick_tag) =
                if cfg.fitness(wr_m, mg_m) >= cfg.fitness(wr_o, mg_o) {
                    (mean.clone(), wr_m, mg_m, se_m, "mean")
                } else {
                    (
                        HeuristicWeights::from_vec(&x_vecs[best_off_idx]).to_vec(),
                        wr_o,
                        mg_o,
                        se_o,
                        "off",
                    )
                };
            let z_stat = if pick_se > 1e-9 {
                (pick_wr - 0.25) / pick_se
            } else {
                0.0
            };
            let accepted = z_stat >= 1.5 && pick_wr > 0.254;
            let elapsed = start.elapsed().as_secs_f64();

            let mut g6_wr = 0.0;
            if accepted {
                best_theta = pick_theta;
                best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                // Pull mean gently toward accepted champion if offspring won
                if pick_tag == "off" {
                    for d in 0..dim {
                        mean[d] = 0.6 * best_theta[d] + 0.4 * mean[d];
                    }
                }
                hof.push(HeuristicBot::new(
                    format!("hof-g{}", gen_idx),
                    HeuristicWeights::from_vec(&best_theta),
                ));
                if hof.len() > 10 {
                    hof.remove(3); // keep gen6, gen5, gen2 anchored in slots 0..3
                }
                save_checkpoint(&cfg.checkpoint_path, &best_theta);
                accepts += 1;

                let g6_sets = generate_match_sets(
                    (cfg.confirm_sets / 2).max(200),
                    cfg.seed.wrapping_add((gen_idx as u64) * 31337 + 999),
                );
                let (w6, _, _) = cfg.evaluate(
                    &best_bot,
                    [&gen6_bot, &gen6_bot, &gen6_bot],
                    &g6_sets,
                );
                g6_wr = w6;
                println!(
                    "[CMA G{:>2}/{}] σ={:.3} {} h2h={:.2}% (z={:+.2}, {:+.2}pts) | vs Gen6={:.2}% ✓ ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    pick_tag,
                    pick_wr * 100.0,
                    z_stat,
                    pick_mg,
                    g6_wr * 100.0,
                    elapsed
                );
            } else {
                println!(
                    "[CMA G{:>2}/{}] σ={:.3} {} h2h={:.2}% (z={:+.2}, {:+.2}pts) · ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    pick_tag,
                    pick_wr * 100.0,
                    z_stat,
                    pick_mg,
                    elapsed
                );
            }
            logs.push(TuneStepLog {
                objective: cfg.objective,
                iter: gen_idx,
                stage: format!("cma-{}", pick_tag),
                objective_share_vs_base: g6_wr,
                objective_share_vs_prev: pick_wr,
                avg_pts_diff: pick_mg,
                accepted,
                elapsed_secs: elapsed,
            });
        }
    }

    let final_sets = generate_match_sets(cfg.confirm_sets, cfg.seed ^ 0xF1FA_0007);
    let (fin_anc_wr, fin_anc_m, _) = cfg.evaluate(
        &best_bot,
        [anchor, anchor, anchor],
        &final_sets,
    );
    let (fin_g6_wr, fin_g6_m, _) = cfg.evaluate(
        &best_bot,
        [&gen6_bot, &gen6_bot, &gen6_bot],
        &final_sets,
    );
    let (fin_g5_wr, fin_g5_m, _) = cfg.evaluate(
        &best_bot,
        [&gen5_bot, &gen5_bot, &gen5_bot],
        &final_sets,
    );
    println!(
        "[CMA-ES] Complete: {} accepts in {:.1}s | vs anchor={:.2}% ({:+.2}) | vs Gen6={:.2}% ({:+.2}) | vs Gen5={:.2}% ({:+.2})",
        accepts,
        start.elapsed().as_secs_f64(),
        fin_anc_wr * 100.0,
        fin_anc_m,
        fin_g6_wr * 100.0,
        fin_g6_m,
        fin_g5_wr * 100.0,
        fin_g5_m
    );

    (HeuristicWeights::from_vec(&best_theta), logs)
}

/// Track 2 Gen 7 Co-Evolution: Directly tune `SearchWeights` (Bayesian belief weights +
/// MH rejuvenation + PIMC prior blend + DD uncertainty blend) via Mirrored `sep-CMA-ES`
/// PlayOK ranks candidates by terminal pairwise score against three fixed v4 GMs.
/// The classic mixed league uses 60% heuristic and 40% incumbent GM tables.
/// When `cfg.neural.belief` / `cfg.neural.pass` are provided, every `gm-fast` bot uses them.
pub fn run_cma_es_search_weights(
    base_heuristic: HeuristicWeights,
    initial_search: SearchWeights,
    cfg: &TuneConfig,
) -> (SearchWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = SearchWeights::param_scales();
    let dim = scales.len();
    let d_f = dim as f64;

    let h_opp = HeuristicBot::new("h-opp", base_heuristic.clone());
    let mut mean = initial_search.to_vec();
    let mut best_theta = mean.clone();
    let mut best_gm = cfg.build_gm_fast(
        "gm-champ",
        base_heuristic.clone(),
        SearchWeights::from_vec(&best_theta),
    );

    let v4 = cfg.build_gm_fast(
        "gm-v4",
        base_heuristic.clone(),
        SearchWeights::v4_champion(),
    );
    let lambda = 12usize; // 6 mirrored pairs (fast on 16 cores!)
    let mu = 5usize;
    let raw_w: Vec<f64> = (1..=mu)
        .map(|i| ((mu as f64 + 0.5).ln() - (i as f64).ln()).max(0.0))
        .collect();
    let w_sum: f64 = raw_w.iter().sum();
    let weights: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    let c_sigma = (mu_eff + 2.0) / (d_f + mu_eff + 5.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (d_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let chi_n = d_f.sqrt() * (1.0 - 1.0 / (4.0 * d_f) + 1.0 / (21.0 * d_f * d_f));

    let mut sigma = cfg.spsa_c.clamp(0.10, 0.45);
    let diag_d: Vec<f64> = scales.iter().map(|&s| s.max(1e-3)).collect();
    let mut p_sigma = vec![0.0f64; dim];
    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::new();
    let mut accepts = 0usize;
    let total_gens = cfg.iterations.max(1);

    println!(
        "[SEARCH-CMA] Tuning {} SearchWeights params (λ={}, μ={}, eval_sets={}, confirm_sets={}, belief_net={}, pass_net={})",
        dim,
        lambda,
        mu,
        cfg.sets_per_eval,
        cfg.confirm_sets,
        cfg.neural.belief.is_some(),
        cfg.neural.pass.is_some()
    );

    for gen_idx in 1..=total_gens {
        let g_seed = cfg
            .seed
            .wrapping_add((gen_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mixed = cfg.league && cfg.objective != MatchObjective::PlayOkPairwise;
        let (n_h, n_m) = if mixed {
            (
                ((cfg.sets_per_eval as f64) * 0.6).round().max(12.0) as usize,
                ((cfg.sets_per_eval as f64) * 0.4).round().max(8.0) as usize,
            )
        } else {
            (0, cfg.sets_per_eval)
        };
        let sets_h = generate_match_sets(n_h, g_seed ^ 0x101);
        let sets_m = generate_match_sets(n_m, g_seed ^ 0x202);

        let mut z_vecs = Vec::with_capacity(lambda);
        let mut x_vecs = Vec::with_capacity(lambda);
        for _ in 0..(lambda / 2) {
            let z: Vec<f64> = (0..dim).map(|_| rand_normal(&mut rng)).collect();
            let xp: Vec<f64> = (0..dim)
                .map(|i| mean[i] + sigma * diag_d[i] * z[i])
                .collect();
            let xm: Vec<f64> = (0..dim)
                .map(|i| mean[i] - sigma * diag_d[i] * z[i])
                .collect();
            let zm: Vec<f64> = z.iter().map(|&v| -v).collect();
            z_vecs.push(z);
            x_vecs.push(xp);
            z_vecs.push(zm);
            x_vecs.push(xm);
        }

        let mut ranked: Vec<(usize, f64, f64)> = (0..lambda)
            .map(|k| {
                let sw = SearchWeights::from_vec(&x_vecs[k]);
                let cand = cfg.build_gm_fast("gm-cand", base_heuristic.clone(), sw);
                let opponent = if cfg.objective == MatchObjective::PlayOkPairwise {
                    &v4
                } else {
                    &best_gm
                };
                let (wr_m, m_m, _) = cfg.evaluate(&cand, [opponent; 3], &sets_m);
                let self_fit = cfg.fitness(wr_m, m_m);
                if !mixed {
                    return (k, self_fit, wr_m);
                }
                let (wr_h, m_h, _) = cfg.evaluate(&cand, [&h_opp; 3], &sets_h);
                let fit = 0.60 * cfg.fitness(wr_h, m_h) + 0.40 * self_fit;
                (k, fit, 0.60 * wr_h + 0.40 * wr_m)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut z_mean = vec![0.0f64; dim];
        for (rank_i, &(k, _, _)) in ranked.iter().take(mu).enumerate() {
            let wi = weights[rank_i];
            for d in 0..dim {
                z_mean[d] += wi * z_vecs[k][d];
            }
        }
        for d in 0..dim {
            mean[d] += sigma * diag_d[d] * z_mean[d];
        }
        mean = SearchWeights::from_vec(&mean).to_vec();

        let coeff_ps = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0f64;
        for d in 0..dim {
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + coeff_ps * z_mean[d];
            ps_norm_sq += p_sigma[d] * p_sigma[d];
        }
        sigma *= ((c_sigma / d_sigma) * (ps_norm_sq.sqrt() / chi_n - 1.0)).exp();
        sigma = sigma.clamp(0.04, 0.50);

        if gen_idx % 2 == 0 || gen_idx == total_gens {
            let cand_mean = cfg.build_gm_fast(
                "gm-mean",
                base_heuristic.clone(),
                SearchWeights::from_vec(&mean),
            );
            let c_sets = generate_match_sets(
                cfg.confirm_sets,
                cfg.seed.wrapping_add((gen_idx as u64) * 65537 + 19),
            );
            let (wr_m, mg_m, se_m) = cfg.evaluate(
                &cand_mean,
                [&best_gm, &best_gm, &best_gm],
                &c_sets,
            );
            let z_stat = if se_m > 1e-9 {
                (wr_m - 0.25) / se_m
            } else {
                0.0
            };
            let accepted = z_stat >= 1.25 && wr_m > 0.255;
            let elapsed = start.elapsed().as_secs_f64();
            if accepted {
                best_theta = mean.clone();
                best_gm = cfg.build_gm_fast(
                    "gm-champ",
                    base_heuristic.clone(),
                    SearchWeights::from_vec(&best_theta),
                );
                save_search_checkpoint(&cfg.checkpoint_path, &best_theta);
                accepts += 1;
                println!(
                    "[SEARCH-CMA G{:>2}/{}] σ={:.3} h2h={:.2}% (z={:+.2}, {:+.2}pts) ✓ ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    wr_m * 100.0,
                    z_stat,
                    mg_m,
                    elapsed
                );
            } else {
                println!(
                    "[SEARCH-CMA G{:>2}/{}] σ={:.3} h2h={:.2}% (z={:+.2}, {:+.2}pts) · ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    wr_m * 100.0,
                    z_stat,
                    mg_m,
                    elapsed
                );
            }
            logs.push(TuneStepLog {
                objective: cfg.objective,
                iter: gen_idx,
                stage: "search-cma".to_string(),
                objective_share_vs_base: 0.0,
                objective_share_vs_prev: wr_m,
                avg_pts_diff: mg_m,
                accepted,
                elapsed_secs: elapsed,
            });
        }
    }
    println!(
        "[SEARCH-CMA] Done: {} accepts in {:.1}s",
        accepts,
        start.elapsed().as_secs_f64()
    );
    (SearchWeights::from_vec(&best_theta), logs)
}

/// Neural-Aware `gm-fast` HeuristicWeights Co-Evolution (Mirrored `sep-CMA-ES`):
/// Evolves `HeuristicWeights` directly inside `GrandmasterBot(..., PimcConfig::fast())`
/// with optional neural belief (`cfg.neural.belief`) and neural pass (`cfg.neural.pass`)
/// models attached, optimizing terminal PlayOK75 Pairwise or WTA utility!
pub fn run_cma_es_gm_heuristic(
    initial: HeuristicWeights,
    search_weights: SearchWeights,
    cfg: &TuneConfig,
) -> (HeuristicWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = HeuristicWeights::param_scales();
    let dim = scales.len();
    let d_f = dim as f64;

    let base_gm = cfg.build_gm_fast("gm-base", initial.clone(), search_weights.clone());
    let mut mean = initial.to_vec();
    let mut best_theta = mean.clone();
    let mut best_gm = cfg.build_gm_fast(
        "gm-champ",
        HeuristicWeights::from_vec(&best_theta),
        search_weights.clone(),
    );

    let lambda = 12usize; // 6 antithetic mirrored pairs
    let mu = 5usize;
    let raw_w: Vec<f64> = (1..=mu)
        .map(|i| ((mu as f64 + 0.5).ln() - (i as f64).ln()).max(0.0))
        .collect();
    let w_sum: f64 = raw_w.iter().sum();
    let weights: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    let c_sigma = (mu_eff + 2.0) / (d_f + mu_eff + 5.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (d_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = (4.0 + mu_eff / d_f) / (d_f + 4.0 + 2.0 * mu_eff / d_f);
    let c_1 = 2.0 / ((d_f + 1.3).powi(2) + mu_eff);
    let c_mu = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d_f + 2.0).powi(2) + mu_eff))
        .min(1.0 - c_1);
    let chi_n = d_f.sqrt() * (1.0 - 1.0 / (4.0 * d_f) + 1.0 / (21.0 * d_f * d_f));

    let mut sigma = if cfg.fine {
        (cfg.spsa_c * 0.55).clamp(0.05, 0.45)
    } else {
        cfg.spsa_c.clamp(0.08, 0.50)
    };
    let mut diag_d: Vec<f64> = scales.iter().map(|&s| s.max(1e-3)).collect();
    let mut p_sigma = vec![0.0f64; dim];
    let mut p_c = vec![0.0f64; dim];
    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::new();
    let mut accepts = 0usize;
    let total_gens = cfg.iterations.max(1);

    println!(
        "[GM-CMA] Tuning {} HeuristicWeights inside gm-fast (λ={}, μ={}, σ={:.3}, eval_sets={}, confirm_sets={}, belief_net={}, pass_net={})",
        dim,
        lambda,
        mu,
        sigma,
        cfg.sets_per_eval,
        cfg.confirm_sets,
        cfg.neural.belief.is_some(),
        cfg.neural.pass.is_some()
    );

    for gen_idx in 1..=total_gens {
        let g_seed = cfg
            .seed
            .wrapping_add((gen_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (n_champ, n_base) = if cfg.league && accepts > 0 {
            let n1 = (cfg.sets_per_eval / 2).max(1);
            let n2 = cfg.sets_per_eval.saturating_sub(n1).max(1);
            (n1, n2)
        } else {
            (cfg.sets_per_eval.max(1), 0)
        };
        let sets_champ = generate_match_sets(n_champ, g_seed ^ 0x1111);
        let sets_base = generate_match_sets(n_base, g_seed ^ 0x2222);

        let mut z_vecs = Vec::with_capacity(lambda);
        let mut x_vecs = Vec::with_capacity(lambda);
        for _ in 0..(lambda / 2) {
            let z: Vec<f64> = (0..dim).map(|_| rand_normal(&mut rng)).collect();
            let xp: Vec<f64> = (0..dim)
                .map(|i| mean[i] + sigma * diag_d[i] * z[i])
                .collect();
            let xm: Vec<f64> = (0..dim)
                .map(|i| mean[i] - sigma * diag_d[i] * z[i])
                .collect();
            let zm: Vec<f64> = z.iter().map(|&v| -v).collect();
            z_vecs.push(z);
            x_vecs.push(xp);
            z_vecs.push(zm);
            x_vecs.push(xm);
        }

        let mut ranked: Vec<(usize, f64, f64)> = (0..lambda)
            .map(|k| {
                let w = HeuristicWeights::from_vec(&x_vecs[k]);
                let cand = cfg.build_gm_fast("gm-cand", w, search_weights.clone());
                let (wr_c, m_c, _) = cfg.evaluate(&cand, [&best_gm; 3], &sets_champ);
                let fit_c = cfg.fitness(wr_c, m_c);
                if n_base == 0 {
                    return (k, fit_c, wr_c);
                }
                let (wr_b, m_b, _) = cfg.evaluate(&cand, [&base_gm; 3], &sets_base);
                let fit = 0.50 * fit_c + 0.50 * cfg.fitness(wr_b, m_b);
                (k, fit, 0.50 * wr_c + 0.50 * wr_b)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut z_mean = vec![0.0f64; dim];
        for (rank_i, &(k, _, _)) in ranked.iter().take(mu).enumerate() {
            let wi = weights[rank_i];
            for d in 0..dim {
                z_mean[d] += wi * z_vecs[k][d];
            }
        }
        for d in 0..dim {
            mean[d] += sigma * diag_d[d] * z_mean[d];
        }
        mean = HeuristicWeights::from_vec(&mean).to_vec();

        let coeff_ps = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0f64;
        for d in 0..dim {
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + coeff_ps * z_mean[d];
            ps_norm_sq += p_sigma[d] * p_sigma[d];
        }
        let ps_norm = ps_norm_sq.sqrt();
        sigma *= ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp();
        sigma = sigma.clamp(0.03, 0.55);

        let h_sig = if ps_norm / (1.0 - (1.0 - c_sigma).powi(2 * gen_idx as i32)).sqrt()
            < (1.4 + 2.0 / (d_f + 1.0)) * chi_n
        {
            1.0
        } else {
            0.0
        };
        let coeff_pc = h_sig * (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for d in 0..dim {
            p_c[d] = (1.0 - c_c) * p_c[d] + coeff_pc * diag_d[d] * z_mean[d];
        }
        let c1_adj = c_1 * (d_f + 2.0) / 3.0;
        let cmu_adj = (c_mu * (d_f + 2.0) / 3.0).min(1.0 - c1_adj);
        let base_decay = (1.0 - c1_adj - cmu_adj).max(0.1);
        for d in 0..dim {
            let mut rank_mu_d = 0.0f64;
            for (rank_i, &(k, _, _)) in ranked.iter().take(mu).enumerate() {
                let y = diag_d[d] * z_vecs[k][d];
                rank_mu_d += weights[rank_i] * y * y;
            }
            let c_dd = base_decay * diag_d[d] * diag_d[d]
                + c1_adj * p_c[d] * p_c[d]
                + cmu_adj * rank_mu_d;
            let lo = scales[d] * 0.15;
            let hi = scales[d] * 2.50;
            diag_d[d] = c_dd.max(1e-12).sqrt().clamp(lo, hi);
        }

        if gen_idx % 2 == 0 || gen_idx == total_gens {
            let best_off_idx = ranked[0].0;
            let cand_mean = cfg.build_gm_fast(
                "gm-mean",
                HeuristicWeights::from_vec(&mean),
                search_weights.clone(),
            );
            let cand_off = cfg.build_gm_fast(
                "gm-off",
                HeuristicWeights::from_vec(&x_vecs[best_off_idx]),
                search_weights.clone(),
            );
            let c_sets = generate_match_sets(
                cfg.confirm_sets.max(1),
                cfg.seed.wrapping_add((gen_idx as u64) * 104729 + 77),
            );
            let (wr_m, mg_m, se_m) = cfg.evaluate(&cand_mean, [&best_gm; 3], &c_sets);
            let (wr_o, mg_o, se_o) = cfg.evaluate(&cand_off, [&best_gm; 3], &c_sets);
            let (pick_theta, pick_wr, pick_mg, pick_se, pick_tag) =
                if cfg.fitness(wr_m, mg_m) >= cfg.fitness(wr_o, mg_o) {
                    (mean.clone(), wr_m, mg_m, se_m, "mean")
                } else {
                    (
                        HeuristicWeights::from_vec(&x_vecs[best_off_idx]).to_vec(),
                        wr_o,
                        mg_o,
                        se_o,
                        "off",
                    )
                };
            let z_stat = if pick_se > 1e-9 {
                (pick_wr - 0.25) / pick_se
            } else {
                0.0
            };
            let accepted = z_stat >= 1.25 && pick_wr > 0.255;
            let elapsed = start.elapsed().as_secs_f64();
            let mut base_wr = 0.0;
            if accepted {
                best_theta = pick_theta;
                best_gm = cfg.build_gm_fast(
                    "gm-champ",
                    HeuristicWeights::from_vec(&best_theta),
                    search_weights.clone(),
                );
                if pick_tag == "off" {
                    for d in 0..dim {
                        mean[d] = 0.6 * best_theta[d] + 0.4 * mean[d];
                    }
                }
                save_checkpoint(&cfg.checkpoint_path, &best_theta);
                accepts += 1;

                let b_sets = generate_match_sets(
                    (cfg.confirm_sets / 2).max(1),
                    cfg.seed.wrapping_add((gen_idx as u64) * 31337 + 999),
                );
                let (wb, _, _) = cfg.evaluate(&best_gm, [&base_gm; 3], &b_sets);
                base_wr = wb;
                println!(
                    "[GM-CMA G{:>2}/{}] σ={:.3} {} h2h={:.2}% (z={:+.2}, {:+.2}pts) | vs base={:.2}% ✓ ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    pick_tag,
                    pick_wr * 100.0,
                    z_stat,
                    pick_mg,
                    base_wr * 100.0,
                    elapsed
                );
            } else {
                println!(
                    "[GM-CMA G{:>2}/{}] σ={:.3} {} h2h={:.2}% (z={:+.2}, {:+.2}pts) · ({:.1}s)",
                    gen_idx,
                    total_gens,
                    sigma,
                    pick_tag,
                    pick_wr * 100.0,
                    z_stat,
                    pick_mg,
                    elapsed
                );
            }
            logs.push(TuneStepLog {
                objective: cfg.objective,
                iter: gen_idx,
                stage: format!("gm-cma-{}", pick_tag),
                objective_share_vs_base: base_wr,
                objective_share_vs_prev: pick_wr,
                avg_pts_diff: pick_mg,
                accepted,
                elapsed_secs: elapsed,
            });
        }
    }

    let final_sets = generate_match_sets(cfg.confirm_sets.max(1), cfg.seed ^ 0xF1FA_0009);
    let (fin_wr, fin_m, _) = cfg.evaluate(&best_gm, [&base_gm; 3], &final_sets);
    println!(
        "[GM-CMA] Complete: {} accepts in {:.1}s | vs base={:.2}% ({:+.2})",
        accepts,
        start.elapsed().as_secs_f64(),
        fin_wr * 100.0,
        fin_m
    );
    (HeuristicWeights::from_vec(&best_theta), logs)
}

/// Legacy 2-Stage Adaptive Pattern Search + Block-Wise `(1 + 16)` ES (retained for fine coordinate polishing).
pub fn run_spsa_self_play(
    initial: HeuristicWeights,
    anchor: &dyn Bot,
    cfg: &TuneConfig,
) -> (HeuristicWeights, Vec<TuneStepLog>) {
    let start = Instant::now();
    let scales = HeuristicWeights::param_scales();
    let dim = scales.len();

    let init_bot = HeuristicBot::new("init-champ", initial.clone());
    let gen6_bot = HeuristicBot::gen6();
    let greedy_bot = GreedyBot;

    let mut best_theta = initial.to_vec();
    let mut best_bot = HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut logs = Vec::new();
    let mut step_id = 0usize;

    let sweep_factors: [f64; 3] = if cfg.fine {
        [0.6, 0.3, 0.15]
    } else {
        [1.5, 0.75, 0.35]
    };
    println!(
        "\n[PATTERN] Fresh-Seed Coordinate Polish ({} params x {:?}, {} eval / {} confirm matches)",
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

            let (wr_p, m_p, _) = cfg.evaluate(
                &bot_p,
                [&best_bot, &best_bot, &best_bot],
                &batch_sets,
            );
            let (wr_m, m_m, _) = cfg.evaluate(
                &bot_m,
                [&best_bot, &best_bot, &best_bot],
                &batch_sets,
            );

            let (cand_wr, cand_m, cand_dir, cand_theta) =
                if cfg.fitness(wr_p, m_p) >= cfg.fitness(wr_m, m_m) {
                    (wr_p, m_p, 1.0f64, theta_p)
                } else {
                    (wr_m, m_m, -1.0f64, theta_m)
                };

            if cand_wr > 0.2540
                || (cfg.objective != MatchObjective::PlayOkPairwise
                    && !cfg.allow_moon_minus_26
                    && cand_wr > 0.2520
                    && cand_m > 0.04)
            {
                let cand_bot = HeuristicBot::new("cand", HeuristicWeights::from_vec(&cand_theta));
                let confirm_sets = generate_match_sets(
                    cfg.confirm_sets,
                    cfg.seed.wrapping_add((step_id as u64) * 104729 + 13),
                );
                let (c_wr, c_m, c_se) = cfg.evaluate(
                    &cand_bot,
                    [&best_bot, &best_bot, &best_bot],
                    &confirm_sets,
                );
                let z = if c_se > 1e-9 { (c_wr - 0.25) / c_se } else { 0.0 };

                if z >= 1.5 && c_wr > 0.2535 {
                    // Fresh non-ratcheted league sanity check (must not tank vs anchor/Gen6)
                    let ok = if cfg.league {
                        let l_sets = generate_match_sets(
                            (cfg.confirm_sets / 3).max(150),
                            cfg.seed.wrapping_add((step_id as u64) * 7333 + 5),
                        );
                        let (l_cand, _, _) = cfg.evaluate(
                            &cand_bot,
                            [&init_bot, &gen6_bot, &greedy_bot],
                            &l_sets,
                        );
                        let (l_prev, _, _) = cfg.evaluate(
                            &best_bot,
                            [&init_bot, &gen6_bot, &greedy_bot],
                            &l_sets,
                        );
                        l_cand >= l_prev - 0.008
                    } else {
                        true
                    };
                    if ok {
                        best_theta = HeuristicWeights::from_vec(&cand_theta).to_vec();
                        best_bot =
                            HeuristicBot::new("champ", HeuristicWeights::from_vec(&best_theta));
                        save_checkpoint(&cfg.checkpoint_path, &best_theta);
                        sweep_accepts += 1;
                        let elapsed = start.elapsed().as_secs_f64();
                        println!(
                            "[PAT S{} {:>2}/{}] param[{:>2}] {}({:.2}) => h2h={:.2}% (z={:+.2}, {:+.2}) ✓ ({:.1}s)",
                            s_idx + 1,
                            pos + 1,
                            dim,
                            idx,
                            if cand_dir > 0.0 { "+" } else { "-" },
                            base_step,
                            c_wr * 100.0,
                            z,
                            c_m,
                            elapsed
                        );
                        logs.push(TuneStepLog {
                            objective: cfg.objective,
                            iter: step_id,
                            stage: format!("pattern-s{}", s_idx + 1),
                            objective_share_vs_base: 0.0,
                            objective_share_vs_prev: c_wr,
                            avg_pts_diff: c_m,
                            accepted: true,
                            elapsed_secs: elapsed,
                        });
                    }
                }
            }
        }
        println!(
            "[PAT S{}] Sweep complete: {} improvements accepted ({:.1}s)",
            s_idx + 1,
            sweep_accepts,
            start.elapsed().as_secs_f64()
        );
    }

    let final_sets = generate_match_sets(cfg.confirm_sets, cfg.seed ^ 0xBEEF_1234);
    let (anc_wr, anc_m, _) = cfg.evaluate(
        &best_bot,
        [anchor, anchor, anchor],
        &final_sets,
    );
    println!(
        "[PATTERN] Final vs anchor: {:.2}% ({:+.2}) in {:.1}s",
        anc_wr * 100.0,
        anc_m,
        start.elapsed().as_secs_f64()
    );

    (HeuristicWeights::from_vec(&best_theta), logs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuner_uses_terminal_pairwise_ranks_and_ignores_point_margin() {
        let cfg = TuneConfig {
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            ..TuneConfig::default()
        };
        let mut rng = SmallRng::seed_from_u64(14);
        let deals: Vec<_> = (0..24).map(|_| Deal::random(&mut rng)).collect();
        let rules = MatchRules {
            target_score: 75,
            objective: cfg.objective,
            allow_moon_minus_26: true,
        };
        let mut expected = 0.0;
        for rotation in 0..4 {
            let out = rules.play_match([&GreedyBot; 4], &deals, rotation, &mut rng);
            expected += f64::from(crate::core::pairwise_payoff(out.final_scores)[0]) / 4.0;
        }
        let (share, _, _) = cfg.evaluate(&GreedyBot, [&GreedyBot; 3], &[deals]);
        assert!((cfg.fitness(share, 99.0) - expected).abs() < 1e-9);
        assert_eq!(cfg.fitness(share, 99.0), cfg.fitness(share, -99.0));
        let live = TuneConfig {
            objective: MatchObjective::WinnerTakeAll,
            ..cfg
        };
        assert!(live.fitness(0.26, -99.) > live.fitness(0.25, 99.));
        // No predealt prefix: duplicate rotations must share even the fallback deals.
        let (share, _, _) = live.evaluate(&GreedyBot, [&GreedyBot; 3], &[vec![]]);
        assert_eq!(share, 0.25);
    }

    #[test]
    fn tuner_build_gm_fast_attaches_neural_belief_and_pass_models() {
        use crate::bots::nnue::{PAIR_MATRIX_ROWS, PASS_BAG_D};
        use crate::ml::ihbn::{MODEL_KIND_BELIEF, MODEL_KIND_PASS, crc32_ieee};
        use crate::ml::obs::{BELIEF_BAG_ROWS, ModelRules, OBS_SCHEMA, PASS_BAG_ROWS};

        fn build_zero_ihbn(
            kind: u8,
            rules: ModelRules,
            shapes: &[(usize, usize, bool)],
        ) -> Vec<u8> {
            let ndesc = shapes.len();
            let mut cursor = 32 + ndesc * 32;
            let mut descs = Vec::new();
            let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();
            for &(rows, cols, is_bag) in shapes {
                let q = vec![0u8; rows * cols];
                let nvec = if is_bag { cols } else { rows };
                let scale: Vec<u8> = vec![0.01f32; nvec]
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect();
                let bias: Vec<u8> = vec![0.0f32; nvec]
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect();
                let mut offs = [0usize; 3];
                for (slot, chunk) in [q, scale, bias].into_iter().enumerate() {
                    cursor = (cursor + 15) & !15;
                    offs[slot] = cursor;
                    let len = chunk.len();
                    payloads.push((cursor, chunk));
                    cursor += len;
                }
                descs.push((rows, cols, is_bag, offs[0], offs[1], offs[2], rows * cols));
            }
            let mut file = vec![0u8; cursor];
            file[0..4].copy_from_slice(b"IHBN");
            file[4..6].copy_from_slice(&1u16.to_le_bytes());
            file[6] = kind;
            file[7] = 1;
            file[8..12].copy_from_slice(&OBS_SCHEMA.to_le_bytes());
            file[12..16].copy_from_slice(&rules.as_u32().to_le_bytes());
            file[16..20].copy_from_slice(&(0x0001_0000u32 + kind as u32).to_le_bytes());
            file[20..24].copy_from_slice(&(ndesc as u32).to_le_bytes());
            file[24..28].copy_from_slice(&(cursor as u32).to_le_bytes());
            for (i, (rows, cols, is_bag, qo, so, bo, qlen)) in descs.iter().enumerate() {
                let o = 32 + i * 32;
                file[o..o + 2].copy_from_slice(&(i as u16).to_le_bytes());
                file[o + 2] = if *is_bag { 1 } else { 2 };
                file[o + 4..o + 8].copy_from_slice(&(*rows as u32).to_le_bytes());
                file[o + 8..o + 12].copy_from_slice(&(*cols as u32).to_le_bytes());
                file[o + 12..o + 16].copy_from_slice(&(*qo as u32).to_le_bytes());
                file[o + 16..o + 20].copy_from_slice(&(*so as u32).to_le_bytes());
                file[o + 20..o + 24].copy_from_slice(&(*bo as u32).to_le_bytes());
                file[o + 24..o + 28].copy_from_slice(&(*qlen as u32).to_le_bytes());
            }
            for (off, chunk) in &payloads {
                file[*off..off + chunk.len()].copy_from_slice(chunk);
            }
            let crc = crc32_ieee(&file[32..]);
            file[28..32].copy_from_slice(&crc.to_le_bytes());
            file
        }

        let belief_bytes = build_zero_ihbn(
            MODEL_KIND_BELIEF,
            ModelRules::PlayOk75Pairwise,
            &[
                (BELIEF_BAG_ROWS, 128, true),
                (128, 128, false),
                (96, 128, false),
                (156, 96, false),
            ],
        );
        let pass_bytes = build_zero_ihbn(
            MODEL_KIND_PASS,
            ModelRules::PlayOk75Pairwise,
            &[
                (PASS_BAG_ROWS, PASS_BAG_D, true),
                (128, PASS_BAG_D, false),
                (52, 128, false),
                (16, 128, false),
                (PAIR_MATRIX_ROWS, 128, false),
            ],
        );
        let belief = Arc::new(
            IhbnModel::load_for(&belief_bytes, ModelRules::PlayOk75Pairwise).expect("belief model"),
        );
        let pass = Arc::new(PassRankerNet::from_ihbn_bytes(&pass_bytes).expect("pass model"));

        let cfg = TuneConfig {
            target_score: 75,
            objective: MatchObjective::PlayOkPairwise,
            allow_moon_minus_26: true,
            neural: TuneNeuralModels {
                belief: Some(belief),
                pass: Some(pass),
            },
            ..TuneConfig::default()
        };
        let gm = cfg.build_gm_fast("gm-test", HeuristicWeights::default(), SearchWeights::default());
        assert!(gm.belief_net.is_some());
        assert!(gm.pass_net.is_some());
        assert!(gm.play_net.is_none());
    }
}
