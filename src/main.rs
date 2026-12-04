use clap::{Parser, Subcommand};
use ironheart::arena::{
    collect_empirical_outcomes, run_challenger_benchmark_with_rules, run_diagnostics, run_move_diff,
    run_single_hand_benchmark_with_rules,
};
use ironheart::bots::nnue::NnueBot;
use ironheart::bots::{GreedyBot, HeuristicBot, HeuristicWeights, RandomBot};
use ironheart::cli::{run_interactive_play, run_live_advisor, run_local_server};
use ironheart::core::MatchObjective;
use ironheart::core::utility::calibrate_utility_table_with_objective;
use ironheart::core::{Bot, DEFAULT_TARGET_SCORE, Deal, PassDirection, play_hand};
use ironheart::dataset::NeuralModels;
use ironheart::ml::obs::ModelRules;
use ironheart::search::{GrandmasterBot, PimcConfig, SearchWeights};
use ironheart::tuner::{
    TuneConfig, TuneNeuralModels, run_cma_es_gm_heuristic, run_cma_es_search_weights,
    run_cma_es_self_play, run_spsa_self_play,
};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "ironheart",
    version,
    about = "IronHeart: Ultra-fast non-NN Rust Hearts engine for CardGames.io rules"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Args)]
struct MatchArgs {
    /// Match objective. PlayOK defaults to a 75-point target, WTA to 100.
    #[arg(long, default_value = "wta", value_parser = ["wta", "playok", "playok_pairwise"])]
    objective: String,
    /// Let a moon shooter choose between subtracting 26 and giving opponents 26.
    #[arg(long)]
    allow_moon_minus_26: bool,
    /// Override the match target for this objective.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=32767))]
    target: Option<u16>,
}

impl MatchArgs {
    fn objective(&self) -> MatchObjective {
        MatchObjective::parse(&self.objective)
    }

    fn target(&self) -> u16 {
        self.target.unwrap_or(if self.objective == "wta" {
            DEFAULT_TARGET_SCORE
        } else {
            75
        })
    }

    fn minus(&self) -> bool {
        self.allow_moon_minus_26 || self.objective != "wta"
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Run the matched-clock, four-rotation Wave 3 ablation arena
    ArenaV5(ironheart::arena_v5::ArenaArgs),
    /// Benchmark production GM in paired four-seat PlayOK WTA matches
    ArenaWta(ironheart::arena_v5::wta::WtaArgs),
    /// Play interactive Hearts in the terminal against 3 bots
    Play {
        /// Opponent bot tier: random | greedy | gen1 | gen2 | gen5 | gen6 | heuristic | gm-fast | gm | gm-deep
        #[arg(long, default_value = "gm-fast")]
        bot: String,
        /// Advisor bot tier used when typing 'hint' or with --explain
        #[arg(long, default_value = "gm")]
        advisor: String,
        /// Optional JSON weights file for heuristic / gm bots
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional JSON search weights file for gm bots
        #[arg(long)]
        search_weights: Option<PathBuf>,
        /// Automatically show top-3 move recommendations on every turn
        #[arg(long)]
        explain: bool,
        /// Target match score (CardGames.io default = 100)
        #[arg(long, default_value_t = DEFAULT_TARGET_SCORE)]
        target: u16,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Live CardGames.io advisor: enter cards & tricks for real-time optimal pass/play + EV
    Advise {
        /// Advisor tier: heuristic | gm-fast | gm | gm-deep
        #[arg(long, default_value = "gm-deep")]
        bot: String,
        /// Optional JSON weights file
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional JSON search weights file
        #[arg(long)]
        search_weights: Option<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_TARGET_SCORE)]
        target: u16,
    },

    /// Run parallel duplicate-deal tournament benchmark (4-seat rotated matches)
    Arena {
        /// Challenger bot: random | greedy | gen1 | gen2 | gen5 | gen6 | heuristic | gm-fast | gm | gm-deep
        #[arg(long, default_value = "heuristic")]
        challenger: String,
        /// Defender bot (3 copies)
        #[arg(long, default_value = "greedy")]
        defender: String,
        /// Optional JSON weights file for challenger
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional JSON weights file for defender
        #[arg(long)]
        defender_weights: Option<PathBuf>,
        /// Optional JSON search weights file for challenger
        #[arg(long)]
        search_weights: Option<PathBuf>,
        /// Optional JSON search weights file for defender
        #[arg(long)]
        defender_search_weights: Option<PathBuf>,
        /// Number of duplicate sets (each set = 4 seat-rotated matches)
        #[arg(long, default_value_t = 250)]
        sets: usize,
        /// Also run single-hand duplicate benchmark across all 4 pass directions
        #[arg(long)]
        single_hand: bool,
        #[command(flatten)]
        rules: MatchArgs,
        #[arg(long, default_value_t = 1337)]
        seed: u64,
        /// Optional path to write JSON report
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional neural belief model (.ihbn) for the challenger (gm / gm+neural)
        #[arg(long)]
        belief_model: Option<PathBuf>,
        /// Optional neural play policy/value model (.ihbn) for the challenger
        #[arg(long)]
        play_model: Option<PathBuf>,
        /// Optional neural pass ranker model (.ihbn) for the challenger
        #[arg(long)]
        pass_model: Option<PathBuf>,
        /// Disable neural rollout policy for my seat even when --play-model is attached
        #[arg(long)]
        no_neural_rollout_policy: bool,
        /// Root neural policy prior blend weight (0.0 = disabled)
        #[arg(long, default_value_t = 0.75)]
        neural_prior_blend: f64,
        /// Optional trick index (0..11) to evaluate play_net factored value head as a rollout leaf (default: 8)
        #[arg(long)]
        neural_value_leaf_trick: Option<u8>,
        /// Disable neural value leaf even when play_net is attached
        #[arg(long)]
        no_neural_value_leaf: bool,
        /// Blend weight for neural value leaf vs rollout (1.0 = return leaf immediately)
        #[arg(long, default_value_t = 0.35)]
        neural_value_leaf_blend: f64,
        /// Disable mixed neural opponent rollouts (default: enabled when play_net is loaded)
        #[arg(long)]
        no_neural_opp_rollout: bool,
        /// Disable neural rollouts + value leaf inside MC-Passer (default: enabled when play_net is loaded)
        #[arg(long)]
        no_neural_pass_rollout: bool,
    },

    /// Run deep diagnostic analysis (Q♠ rate, moon defense, endgame blunders, worst hands)
    Analyze {
        #[arg(long, default_value = "heuristic")]
        bot: String,
        #[arg(long, default_value = "heuristic")]
        opponents: String,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long)]
        opp_weights: Option<PathBuf>,
        #[arg(long)]
        search_weights: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        matches: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Compare student vs teacher move-by-move & pass-by-pass for EV-regret forensics
    Diff {
        #[arg(long, default_value = "heuristic")]
        student: String,
        #[arg(long, default_value = "gm")]
        teacher: String,
        #[arg(long, default_value = "heuristic")]
        opponents: String,
        #[arg(long)]
        student_weights: Option<PathBuf>,
        #[arg(long)]
        teacher_weights: Option<PathBuf>,
        #[arg(long)]
        search_weights: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        matches: usize,
        #[arg(long, default_value_t = 20)]
        top: usize,
        #[arg(long, default_value_t = 202607)]
        seed: u64,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Calibrate the 4D exact empirical Markov DP match-win utility table from self-play hands
    CalibrateUtility {
        #[arg(long, default_value = "heuristic")]
        bot: String,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long, default_value_t = 400_000)]
        hands: usize,
        /// Output table (defaults to the table for the chosen objective).
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 20260707)]
        seed: u64,
        /// Objective: winner_take_all | playok_shared_first | playok_pairwise
        #[arg(long, default_value = "winner_take_all")]
        objective: String,
    },

    /// Run parallel Self-Play weight optimization (Mirrored sep-CMA-ES, gm-fast CMA, Pattern Polish, or SearchWeights)
    Tune {
        #[command(flatten)]
        rules: MatchArgs,
        /// Tuning mode: cma (default Mirrored sep-CMA-ES) | gm-cma (HeuristicWeights inside gm-fast) | pattern | search
        #[arg(long, default_value = "cma")]
        mode: String,
        #[arg(long, default_value_t = 40)]
        iters: usize,
        #[arg(long, default_value_t = 160)]
        sets: usize,
        #[arg(long, default_value_t = 400)]
        confirm_sets: usize,
        #[arg(long, default_value_t = 0.22)]
        spsa_c: f64,
        #[arg(long, default_value_t = 0.22)]
        spsa_a: f64,
        /// Anchor bot: greedy | gen6 | heuristic
        #[arg(long, default_value = "gen6")]
        anchor: String,
        #[arg(long)]
        init_weights: Option<PathBuf>,
        #[arg(long)]
        init_search_weights: Option<PathBuf>,
        #[arg(long, default_value = "weights/tuned.json")]
        out_weights: PathBuf,
        #[arg(long)]
        log_out: Option<PathBuf>,
        /// Use fine-grained step sizes (ideal when polishing an already strong champion)
        #[arg(long)]
        fine: bool,
        /// Disable Mixed-League tables (pure self-play only)
        #[arg(long)]
        no_league: bool,
        #[arg(long, default_value_t = 20261202)]
        seed: u64,
        /// Optional neural belief model (.ihbn) used by gm-fast during search / gm-cma tuning
        #[arg(long)]
        belief_model: Option<PathBuf>,
        /// Optional neural pass ranker model (.ihbn) used by gm-fast during search / gm-cma tuning
        #[arg(long)]
        pass_model: Option<PathBuf>,
    },

    /// Microbenchmark simulation throughput across all CPU cores
    Bench {
        #[arg(long, default_value_t = 100_000)]
        hands: usize,
        #[arg(long, default_value = "heuristic")]
        bot: String,
        #[arg(long)]
        weights: Option<PathBuf>,
    },

    /// Generate Wave 2 IHDS training shards with unbiased equal-world teacher labels
    GenData {
        #[arg(long)]
        kind: String,
        #[arg(long, default_value_t = 0)]
        generation: u32,
        #[arg(long, default_value_t = 0)]
        first_game: u64,
        #[arg(long, default_value_t = 1)]
        games: u64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "wave1", value_parser = ["wave1", "heuristic", "gen8", "gm-fast", "gm_fast", "gmfast", "neural", "gm-wta"], ignore_case = true)]
        teacher: String,
        /// Belief checkpoint (.ihbn) for sampling label worlds.
        #[arg(long)]
        belief_model: Option<PathBuf>,
        /// Play/value checkpoint (.ihbn) for the neural teacher.
        #[arg(long)]
        play_model: Option<PathBuf>,
        /// Pass ranker checkpoint (.ihbn) for the neural teacher.
        #[arg(long)]
        pass_model: Option<PathBuf>,
        #[arg(long, default_value = "cardgames100")]
        rules: String,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        worlds: Option<usize>,
        #[arg(long, default_value_t = 1.0)]
        sample_rate: f64,
    },

    /// Run optional local HTTP server for multi-core native Chrome extension acceleration
    Serve {
        /// Localhost TCP port (default 7878)
        #[arg(long, default_value_t = 7878)]
        port: u16,
    },
}

fn load_weights(path: &Option<PathBuf>) -> HeuristicWeights {
    match path {
        Some(p) => {
            let txt = fs::read_to_string(p).unwrap_or_else(|e| {
                panic!("Failed to read weights file {}: {}", p.display(), e);
            });
            serde_json::from_str(&txt).unwrap_or_else(|e| {
                panic!("Failed to parse weights JSON {}: {}", p.display(), e);
            })
        }
        None => HeuristicWeights::default(),
    }
}

fn load_search_weights(path: &Option<PathBuf>) -> SearchWeights {
    match path {
        Some(p) => {
            let txt = fs::read_to_string(p).unwrap_or_else(|e| {
                panic!("Failed to read search weights file {}: {}", p.display(), e);
            });
            serde_json::from_str(&txt).unwrap_or_else(|e| {
                panic!("Failed to parse search weights JSON {}: {}", p.display(), e);
            })
        }
        None => SearchWeights::default(),
    }
}

#[derive(Clone, Copy, Debug)]
struct NeuralSearchOpts {
    neural_rollout_policy: bool,
    neural_prior_blend: f64,
    neural_value_leaf_trick: Option<u8>,
    neural_value_leaf_blend: f64,
    neural_opp_rollout: bool,
    neural_pass_rollout: bool,
}

impl Default for NeuralSearchOpts {
    fn default() -> Self {
        Self {
            neural_rollout_policy: true,
            neural_prior_blend: 0.75,
            neural_value_leaf_trick: Some(8),
            neural_value_leaf_blend: 0.35,
            neural_opp_rollout: true,
            neural_pass_rollout: true,
        }
    }
}

/// Build a bot, attaching neural models to gm / nnue challengers.
/// Benchmarks this enables: `gm` vs `gm + neural_belief` (pass only
/// `--belief-model`), `gm + neural_belief + pass_net` (add `--pass-model`),
/// and `nnue` (pure neural bot, `--play-model` / `--pass-model`) vs gen7/gen8.
fn build_bot_with_neural(
    spec: &str,
    weights: &HeuristicWeights,
    sw: &SearchWeights,
    seed: u64,
    neural: &NeuralModels,
    rules: &MatchArgs,
    opts: NeuralSearchOpts,
) -> Box<dyn Bot> {
    match spec.to_ascii_lowercase().as_str() {
        "nnue" => Box::new(NnueBot::new(
            neural.play.clone().map(|a| (*a).clone()),
            neural.pass.clone().map(|a| (*a).clone()),
        )),
        "gm-fast" | "gm" | "grandmaster" | "gm-deep" | "gm-ultra" => {
            let mut cfg = match spec.to_ascii_lowercase().as_str() {
                "gm-fast" => PimcConfig::fast(),
                "gm-deep" => PimcConfig::deep(),
                "gm-ultra" => PimcConfig::ultra(),
                _ => PimcConfig::standard(),
            };
            cfg.neural_rollout_policy = opts.neural_rollout_policy;
            cfg.neural_prior_blend = opts.neural_prior_blend;
            cfg.neural_value_leaf_trick = opts.neural_value_leaf_trick;
            cfg.neural_value_leaf_blend = opts.neural_value_leaf_blend;
            cfg.neural_opp_rollout = opts.neural_opp_rollout;
            cfg.neural_pass_rollout = opts.neural_pass_rollout;
            let mut gm =
                GrandmasterBot::with_search_weights(spec, weights.clone(), sw.clone(), cfg);
            gm = gm.with_neural_models(
                neural.belief.clone(),
                neural.play.clone(),
                neural.pass.clone(),
            );
            Box::new(gm.with_pass_rules(rules.objective(), rules.minus()))
        }
        other => build_bot_with_sw(other, weights, sw, seed),
    }
}

fn build_bot_with_sw(
    spec: &str,
    weights: &HeuristicWeights,
    sw: &SearchWeights,
    seed: u64,
) -> Box<dyn Bot> {
    match spec.to_ascii_lowercase().as_str() {
        "random" => Box::new(RandomBot::new(seed)),
        "greedy" => Box::new(GreedyBot),
        "gen1" => Box::new(HeuristicBot::gen1()),
        "gen2" => Box::new(HeuristicBot::gen2()),
        "gen5" => Box::new(HeuristicBot::gen5()),
        "gen6" => Box::new(HeuristicBot::gen6()),
        "gen7" => Box::new(HeuristicBot::gen7()),
        "gen8" => Box::new(HeuristicBot::gen8()),
        "heuristic" | "h" => Box::new(HeuristicBot::new("heuristic", weights.clone())),
        "gm-fast" => Box::new(GrandmasterBot::with_search_weights(
            "gm-fast",
            weights.clone(),
            sw.clone(),
            PimcConfig::fast(),
        )),
        "gm" | "grandmaster" => Box::new(GrandmasterBot::with_search_weights(
            "gm",
            weights.clone(),
            sw.clone(),
            PimcConfig::standard(),
        )),
        "gm-deep" => Box::new(GrandmasterBot::with_search_weights(
            "gm-deep",
            weights.clone(),
            sw.clone(),
            PimcConfig::deep(),
        )),
        "gm-ultra" => Box::new(GrandmasterBot::with_search_weights(
            "gm-ultra",
            weights.clone(),
            sw.clone(),
            PimcConfig::ultra(),
        )),
        "nnue" => Box::new(NnueBot::empty()),
        other => panic!(
            "Unknown bot '{}'. Expected: random | greedy | gen1 | gen2 | gen5 | gen6 | gen7 | heuristic | gm-fast | gm | gm-deep | gm-ultra | nnue",
            other
        ),
    }
}

fn build_gm_opt(
    spec: &str,
    weights: &HeuristicWeights,
    sw: &SearchWeights,
) -> Option<GrandmasterBot> {
    match spec.to_ascii_lowercase().as_str() {
        "gm-fast" => Some(GrandmasterBot::with_search_weights(
            "gm-fast",
            weights.clone(),
            sw.clone(),
            PimcConfig::fast(),
        )),
        "gm" | "grandmaster" => Some(GrandmasterBot::with_search_weights(
            "gm",
            weights.clone(),
            sw.clone(),
            PimcConfig::standard(),
        )),
        "gm-deep" => Some(GrandmasterBot::with_search_weights(
            "gm-deep",
            weights.clone(),
            sw.clone(),
            PimcConfig::deep(),
        )),
        "gm-ultra" => Some(GrandmasterBot::with_search_weights(
            "gm-ultra",
            weights.clone(),
            sw.clone(),
            PimcConfig::ultra(),
        )),
        _ => None,
    }
}

fn write_json_if<T: serde::Serialize>(path: &Option<PathBuf>, value: &T, label: &str) {
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let json = serde_json::to_string_pretty(value).unwrap();
        fs::write(p, json).expect("Failed to write JSON");
        println!("Saved {} to {}", label, p.display());
    }
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::ArenaWta(args) => {
            if let Err(err) = ironheart::arena_v5::wta::cli(args) {
                eprintln!("arena-wta: {err}");
                std::process::exit(2);
            }
        }
        Commands::ArenaV5(args) => {
            if let Err(err) = ironheart::arena_v5::cli(args) {
                eprintln!("arena-v5: {err}");
                std::process::exit(2);
            }
        }
        Commands::Play {
            bot,
            advisor,
            weights,
            search_weights,
            explain,
            target,
            seed,
        } => {
            let w = load_weights(&weights);
            let sw = load_search_weights(&search_weights);
            let b1 = build_bot_with_sw(&bot, &w, &sw, seed + 1);
            let b2 = build_bot_with_sw(&bot, &w, &sw, seed + 2);
            let b3 = build_bot_with_sw(&bot, &w, &sw, seed + 3);
            let adv = build_bot_with_sw(&advisor, &w, &sw, seed + 99);
            run_interactive_play(
                [b1.as_ref(), b2.as_ref(), b3.as_ref()],
                adv.as_ref(),
                target,
                explain,
                seed,
            );
        }

        Commands::Advise {
            bot,
            weights,
            search_weights,
            target,
        } => {
            let w = load_weights(&weights);
            let sw = load_search_weights(&search_weights);
            let adv = build_bot_with_sw(&bot, &w, &sw, 777);
            run_live_advisor(adv.as_ref(), target);
        }

        Commands::Arena {
            challenger,
            defender,
            weights,
            defender_weights,
            search_weights,
            defender_search_weights,
            sets,
            single_hand,
            rules,
            seed,
            json_out,
            belief_model,
            play_model,
            pass_model,
            no_neural_rollout_policy,
            neural_prior_blend,
            neural_value_leaf_trick,
            no_neural_value_leaf,
            neural_value_leaf_blend,
            no_neural_opp_rollout,
            no_neural_pass_rollout,
        } => {
            let cw = load_weights(&weights);
            let dw = load_weights(&defender_weights);
            let csw = load_search_weights(&search_weights);
            let dsw = load_search_weights(&defender_search_weights);
            let neural = NeuralModels::load(
                belief_model.as_deref(),
                play_model.as_deref(),
                pass_model.as_deref(),
                ModelRules::from_match(rules.objective(), rules.minus()),
            )
            .unwrap_or_else(|e| panic!("arena model: {e}"));
            let leaf_trick = if no_neural_value_leaf {
                None
            } else {
                Some(neural_value_leaf_trick.unwrap_or(8))
            };
            let neural_opts = NeuralSearchOpts {
                neural_rollout_policy: !no_neural_rollout_policy,
                neural_prior_blend,
                neural_value_leaf_trick: leaf_trick,
                neural_value_leaf_blend,
                neural_opp_rollout: !no_neural_opp_rollout,
                neural_pass_rollout: !no_neural_pass_rollout,
            };
            let c_bot =
                build_bot_with_neural(&challenger, &cw, &csw, seed, &neural, &rules, neural_opts);
            let d_bot = build_bot_with_neural(
                &defender,
                &dw,
                &dsw,
                seed + 100,
                &NeuralModels::default(),
                &rules,
                NeuralSearchOpts::default(),
            );

            println!(
                "Arena objective: {} (allow_moon_minus_26={}) target={}",
                rules.objective().as_str(),
                rules.minus(),
                rules.target()
            );

            let t0 = Instant::now();
            let report = run_challenger_benchmark_with_rules(
                c_bot.as_ref(),
                d_bot.as_ref(),
                sets,
                rules.target(),
                seed,
                rules.objective(),
                rules.minus(),
            );
            report.print_report();
            println!("Elapsed: {:.2}s", t0.elapsed().as_secs_f64());

            if single_hand {
                let sh = run_single_hand_benchmark_with_rules(
                    c_bot.as_ref(),
                    d_bot.as_ref(),
                    sets * 4,
                    seed ^ 0xBEEF,
                    rules.target(),
                    rules.objective(),
                    rules.minus(),
                );
                sh.print_report();
            }

            write_json_if(&json_out, &report, "JSON report");
        }

        Commands::Analyze {
            bot,
            opponents,
            weights,
            opp_weights,
            search_weights,
            matches,
            seed,
            json_out,
        } => {
            let tw = load_weights(&weights);
            let ow = load_weights(&opp_weights);
            let sw = load_search_weights(&search_weights);
            let t_bot = build_bot_with_sw(&bot, &tw, &sw, seed);
            let o_bot = build_bot_with_sw(&opponents, &ow, &sw, seed + 55);

            let t0 = Instant::now();
            let diag = run_diagnostics(t_bot.as_ref(), o_bot.as_ref(), matches, seed);
            diag.print_report();
            println!("Elapsed: {:.2}s", t0.elapsed().as_secs_f64());

            write_json_if(&json_out, &diag, "diagnostics JSON");
        }

        Commands::Diff {
            student,
            teacher,
            opponents,
            student_weights,
            teacher_weights,
            search_weights,
            matches,
            top,
            seed,
            json_out,
        } => {
            let stu_w = load_weights(&student_weights);
            let tea_w = load_weights(&teacher_weights);
            let sw = load_search_weights(&search_weights);
            let stu_bot = build_bot_with_sw(&student, &stu_w, &sw, seed);
            let tea_gm = build_gm_opt(&teacher, &tea_w, &sw);
            let tea_box = build_bot_with_sw(&teacher, &tea_w, &sw, seed + 17);
            let opp_bot = build_bot_with_sw(&opponents, &tea_w, &sw, seed + 33);

            let t0 = Instant::now();
            let report = run_move_diff(
                stu_bot.as_ref(),
                tea_box.as_ref(),
                tea_gm.as_ref(),
                opp_bot.as_ref(),
                matches,
                top,
                seed,
            );
            report.print_report();
            println!("Elapsed: {:.2}s", t0.elapsed().as_secs_f64());

            write_json_if(&json_out, &report, "diff report");
        }

        Commands::CalibrateUtility {
            bot,
            weights,
            hands,
            out,
            seed,
            objective,
        } => {
            let w = load_weights(&weights);
            let sw = SearchWeights::default();
            let b = build_bot_with_sw(&bot, &w, &sw, seed);
            let t0 = Instant::now();
            let outcomes = collect_empirical_outcomes(b.as_ref(), hands, seed);
            let moon_rate: f64 = outcomes
                .iter()
                .filter(|(s, _)| *s == [0, 26, 26, 26])
                .map(|(_, p)| *p)
                .sum();
            println!(
                "Collected {} unique outcomes from {} {} hands in {:.2}s (moon rate = {:.2}%)",
                outcomes.len(),
                hands,
                b.name(),
                t0.elapsed().as_secs_f64(),
                moon_rate * 100.0
            );
            let t1 = Instant::now();
            let objective = MatchObjective::parse(&objective);
            let bytes = calibrate_utility_table_with_objective(&outcomes, objective);
            let out = out.unwrap_or_else(|| PathBuf::from(match objective {
                MatchObjective::WinnerTakeAll => "src/core/utility_table.bin",
                MatchObjective::PlayOkPairwise => "src/core/utility_table_pairwise.bin",
                MatchObjective::PlayOkSharedFirst => "src/core/utility_table_shared_first.bin",
            }));
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            fs::write(&out, &bytes).expect("Failed to write utility_table.bin");
            println!(
                "Solved Markov DP & wrote {} bytes to {} in {:.2}s",
                bytes.len(),
                out.display(),
                t1.elapsed().as_secs_f64()
            );
        }

        Commands::Tune {
            rules,
            mode,
            iters,
            sets,
            confirm_sets,
            spsa_c,
            spsa_a,
            anchor,
            init_weights,
            init_search_weights,
            out_weights,
            log_out,
            fine,
            no_league,
            seed,
            belief_model,
            pass_model,
        } => {
            let initial = load_weights(&init_weights);
            let neural = NeuralModels::load(
                belief_model.as_deref(),
                None,
                pass_model.as_deref(),
                ModelRules::from_match(rules.objective(), rules.minus()),
            )
            .unwrap_or_else(|e| panic!("tune model: {e}"));
            let cfg = TuneConfig {
                iterations: iters,
                sets_per_eval: sets,
                confirm_sets,
                spsa_c,
                spsa_a,
                seed,
                target_score: rules.target(),
                objective: rules.objective(),
                allow_moon_minus_26: rules.minus(),
                fine,
                league: !no_league,
                checkpoint_path: Some(out_weights.clone()),
                neural: TuneNeuralModels {
                    belief: neural.belief.clone(),
                    pass: neural.pass.clone(),
                },
            };

            println!(
                "Tuning {:?} at {} points (moon -26: {}, belief_net={}, pass_net={}). Percentages are shares of total terminal utility.",
                cfg.objective,
                cfg.target_score,
                cfg.allow_moon_minus_26,
                cfg.neural.belief.is_some(),
                cfg.neural.pass.is_some()
            );
            match mode.to_ascii_lowercase().as_str() {
                "search" => {
                    let init_sw = load_search_weights(&init_search_weights);
                    let (best_sw, logs) = run_cma_es_search_weights(initial, init_sw, &cfg);
                    write_json_if(&Some(out_weights), &best_sw, "tuned search weights");
                    write_json_if(&log_out, &logs, "tuning telemetry");
                }
                "gm-cma" | "gm_cma" | "gm" => {
                    let init_sw = load_search_weights(&init_search_weights);
                    let (best_w, logs) = run_cma_es_gm_heuristic(initial, init_sw, &cfg);
                    write_json_if(&Some(out_weights), &best_w, "tuned gm-fast weights");
                    write_json_if(&log_out, &logs, "tuning telemetry");
                }
                "pattern" => {
                    let anchor_w = HeuristicWeights::default();
                    let sw = SearchWeights::default();
                    let anchor_bot = build_bot_with_neural(
                        &anchor,
                        &anchor_w,
                        &sw,
                        seed ^ 0x5555,
                        &neural,
                        &rules,
                        NeuralSearchOpts::default(),
                    );
                    let (best_w, logs) = run_spsa_self_play(initial, anchor_bot.as_ref(), &cfg);
                    write_json_if(&Some(out_weights), &best_w, "tuned weights");
                    write_json_if(&log_out, &logs, "tuning telemetry");
                }
                _ => {
                    let anchor_w = HeuristicWeights::default();
                    let sw = SearchWeights::default();
                    let anchor_bot = build_bot_with_neural(
                        &anchor,
                        &anchor_w,
                        &sw,
                        seed ^ 0x5555,
                        &neural,
                        &rules,
                        NeuralSearchOpts::default(),
                    );
                    let (best_w, logs) = run_cma_es_self_play(initial, anchor_bot.as_ref(), &cfg);
                    write_json_if(&Some(out_weights), &best_w, "tuned weights");
                    write_json_if(&log_out, &logs, "tuning telemetry");
                }
            }
        }

        Commands::Bench {
            hands,
            bot,
            weights,
        } => {
            let w = load_weights(&weights);
            let sw = SearchWeights::default();
            let b = build_bot_with_sw(&bot, &w, &sw, 99);
            let start = Instant::now();
            let total_pts: u64 = (0..hands)
                .into_par_iter()
                .map(|i| {
                    let mut rng =
                        SmallRng::seed_from_u64((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
                    let deal = Deal::random(&mut rng);
                    let dir = PassDirection::from_hand_index(i);
                    let bots: [&dyn Bot; 4] = [b.as_ref(), b.as_ref(), b.as_ref(), b.as_ref()];
                    let (_st, out) = play_hand(deal, dir, [0; 4], DEFAULT_TARGET_SCORE, bots);
                    out.scored_points[0] as u64
                })
                .sum();
            let dt = start.elapsed().as_secs_f64();
            println!(
                "Bench [{}]: {} hands ({} tricks) in {:.3}s => {:.0} hands/sec ({:.2}M tricks/sec) | seat0 avg {:.2} pts",
                b.name(),
                hands,
                hands * 13,
                dt,
                hands as f64 / dt,
                (hands * 13) as f64 / dt / 1e6,
                total_pts as f64 / hands as f64
            );
        }

        Commands::GenData {
            kind,
            generation,
            first_game,
            games,
            seed,
            teacher,
            belief_model,
            play_model,
            pass_model,
            rules,
            workers,
            out,
            worlds,
            sample_rate,
        } => {
            let kind = ironheart::dataset::GenKind::parse(&kind)
                .unwrap_or_else(|| panic!("unknown --kind '{kind}' (belief|value|play|pass)"));
            let rules_cfg = ironheart::dataset::RulesConfig::parse(&rules)
                .unwrap_or_else(|| panic!("unknown --rules '{rules}' (cardgames100|playok75|playok75_pairwise)"));
            let cfg = ironheart::dataset::GenConfig {
                kind,
                generation,
                first_game,
                games,
                run_seed: seed,
                teacher,
                belief_model,
                play_model,
                pass_model,
                rules: rules_cfg,
                workers: workers.max(1),
                out_dir: out.clone(),
                worlds_override: worlds,
                sample_rate,
            };
            let summary = ironheart::dataset::run_gen_data(&cfg)
                .unwrap_or_else(|e| panic!("gen-data failed: {e}"));
            println!(
                "gen-data kind={} generation={} records={}",
                kind.as_str(),
                generation,
                summary.records
            );
            println!(
                "wall_clock={:.3}s records_per_sec={:.3} cpu_hours={:.6}",
                summary.elapsed_secs, summary.records_per_sec, summary.cpu_hours
            );
            for p in &summary.shards {
                println!("shard={}", p.display());
            }
        }

        Commands::Serve { port } => {
            run_local_server(port);
        }
    }
}
