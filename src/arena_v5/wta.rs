//! Production-controller duplicate matches. An arm only owns the focal decisions.
use super::{BOOTSTRAPS, Pool, family_indices, mix};
use crate::api::{load_belief_model, load_pass_model, load_play_model, production_gm};
use crate::bots::nnue::{PassRankerNet, PlayPolicyValueNet};
use crate::bots::{GreedyBot, HeuristicBot};
use crate::core::game::PassView;
use crate::core::*;
use crate::ml::obs::CanonicalObs;
use crate::search::{GrandmasterBot, endgame::with_thread_local_solver};
use clap::Args;
use rand::{Rng, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Instant};

const WTA: MatchObjective = MatchObjective::PlayOkSharedFirst;

#[derive(Args)]
pub struct WtaArgs {
    /// Combine compatible, disjoint arena JSON reports without running matches.
    #[arg(long, num_args=1..)]
    summarize: Vec<PathBuf>,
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
    /// Candidate neural value contribution in play and pass continuations (0 disables it).
    #[arg(long)]
    value_leaf_blend: Option<f64>,
    /// Candidate-only opt-in: replace a neural leaf with an exact point
    /// settlement when public information proves every remaining trick is
    /// forced for the acting leader. Control and defenders keep existing
    /// behavior. Not compatible with `--aa`.
    #[arg(long)]
    exact_value_sweep: bool,
    /// Attach separate aggregate leaf counters to candidate and control (not
    /// defenders) and report first eligible leaf queries and public-proof
    /// matches after execution. No value override; instrumentation can affect
    /// wall-clock-limited search work.
    #[arg(long)]
    leaf_diagnostics: bool,
    /// Compare two independent baseline executions.
    #[arg(long, conflicts_with_all=["dd_lut","dd_budget_ms","dd_blend","value_leaf_blend","exact_value_sweep","pass_k","candidate_play","candidate_pass","candidate_belief","root_transformer","root_transformer_prior","root_transformer_belief_temp","use_play_v4_belief","v10_search","play_worlds","pass_worlds","endgame_worlds","no_dd3","no_neural_opp_pass","dd_clean_prior","full_neural_opp","endgame_exact_cards","alpha_mu","belief_mix","alpha_mu_v2","belief_mix_adaptive","belief_mix_linear","full_neural_opp_pass","pass_prior_blend","moon_safe_def","topk_pass","legacy_pass_control","topk_pass_k","topk_pass_worlds","topk_pass_prior_w0","topk_pass_tf_worlds","topk_pass_tf_equiv","topk_pass_tf_trick","topk_pass_skip_margin","topk_pass_opp_neural_pct","topk_pass_t0_val","topk_pass_anchors","topk_pass_flat","topk_pass_tf_all","topk_pass_tf_finalists","control_v12","clock_deep","opp_human_play","opp_human_blend","opp_human_moon_only"])]
    aa: bool,
    /// Symmetric opponent mode: pit the focal bot against a diverse 3-seat Human-Zoo table
    /// (temperature-perturbed neural club human, noisy Gen6 tactical heuristic, and casual Gen2/greedy human)
    /// instead of 3 frozen production GM copies. Compatible with `--aa` to measure baseline Human-Zoo Elo.
    #[arg(long)]
    opp_zoo: bool,
    /// Evaluate the compact terminal LUT and current-trick queen bounds.
    #[arg(long)]
    dd_lut: bool,
    /// Per-play DD budget, checked between complete world blocks and inside DD.
    #[arg(long, value_parser=clap::value_parser!(u64).range(1..=1000))]
    dd_budget_ms: Option<u64>,
    /// Candidate MC pass shortlist size. Omit for the production value.
    #[arg(long)]
    pass_k: Option<usize>,
    /// Candidate-only opt-in: enable the v10 search upgrade pack (exact moon-inclusive O(1) sweep,
    /// Q♠-stratified neural belief, partial DD retention + thin-root shrinkage, 3-trick rollout DD leaf,
    /// neural opponent passes, and consistent pass tie-break prior).
    #[arg(long)]
    v10_search: bool,
    /// Candidate-only override for `PimcConfig::play_worlds`.
    #[arg(long)]
    play_worlds: Option<usize>,
    /// Candidate-only override for `PimcConfig::pass_worlds`.
    #[arg(long)]
    pass_worlds: Option<usize>,
    /// Candidate-only override for `PimcConfig::endgame_worlds`.
    #[arg(long)]
    endgame_worlds: Option<usize>,
    /// Candidate-only override for `PimcConfig::endgame_exact_cards` (e.g. 24 = 6 tricks, 28 = 7 tricks).
    #[arg(long)]
    endgame_exact_cards: Option<u8>,
    /// Candidate-only ablation: disable 3-trick rollout DD leaf when `--v10-search` is set.
    #[arg(long)]
    no_dd3: bool,
    /// Candidate-only ablation: disable neural opponent passes when `--v10-search` is set.
    #[arg(long)]
    no_neural_opp_pass: bool,
    /// Candidate-only opt-in: skip heuristic/neural prior blend on exact DD roots with >=12 completed exact worlds.
    #[arg(long)]
    dd_clean_prior: bool,
    /// Candidate-only opt-in: use neural policy for 100% of opponent rollout moves (when not moon_alert).
    #[arg(long)]
    full_neural_opp: bool,
    /// Candidate-only opt-in (v11): enable 1-to-2-ply αμ / shared-followup root refinement on close early tricks.
    #[arg(long)]
    alpha_mu: bool,
    /// Candidate-only opt-in (v11): early-trick public/private belief mixture weight (e.g. 0.15 or 0.25).
    #[arg(long)]
    belief_mix: Option<f64>,
    /// Candidate-only opt-in (v11.5): SIMD-funded αμ v2 (32 worlds, 320 cap, gated 3rd candidate,
    /// ply-2 rollout reservation, graceful top-2 retention on cap).
    #[arg(long)]
    alpha_mu_v2: bool,
    /// Candidate-only opt-in (v11.5): sharpness- & ambiguity-adaptive cosine belief mixture schedule.
    #[arg(long)]
    belief_mix_adaptive: bool,
    /// Candidate-only opt-in (v11.5): exact Arjonilla linear mixture `(1-λ)P_private + λP_uniform`.
    #[arg(long)]
    belief_mix_linear: bool,
    /// Candidate-only opt-in (v11.5): use `pass_net` for 100% of simulated opponents in MC-Passer.
    #[arg(long)]
    full_neural_opp_pass: bool,
    /// Candidate-only opt-in (v11.5): variance-calibrated `pass_net` prior shrinkage weight in MC-Passer.
    #[arg(long)]
    pass_prior_blend: Option<f64>,
    /// Candidate-only opt-in (v12): eliminate Co-Defender Perfection Delusion during opponent moon threats
    /// (realistic mixed co-defender rollouts + 0.65 DD/rollout blend under StopMoon/WatchMoon).
    #[arg(long)]
    moon_safe_def: bool,
    /// Optional candidate play model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_play: Option<PathBuf>,
    /// Optional candidate pass model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_pass: Option<PathBuf>,
    /// Optional candidate belief model (.ihbn) to benchmark against --models under identical production GM settings.
    #[arg(long)]
    candidate_belief: Option<PathBuf>,
    /// Load a `V4TransformerNet` (.ihbn) into ALL arms (control, defenders, and candidate unless
    /// `--root-transformer` overrides candidate). Use `models/teacher_v4.ihbn` to benchmark true shipped v12.
    #[arg(long)]
    baseline_root_transformer: Option<PathBuf>,
    /// Candidate-only opt-in (v12): attach a `V4TransformerNet` (.ihbn) at the search root
    /// (unified Sinkhorn+DP belief logits + calibrated legal_policy_probs root prior + moon-threat escalation).
    #[arg(long)]
    root_transformer: Option<PathBuf>,
    /// Candidate-only override for `PimcConfig::root_transformer_prior_blend` (default 0.85).
    #[arg(long)]
    root_transformer_prior: Option<f64>,
    /// Candidate-only override for `PimcConfig::root_transformer_belief_temp` (default 1.0).
    #[arg(long)]
    root_transformer_belief_temp: Option<f32>,
    /// Candidate-only opt-in (v12): prefer `PlayNetV4Student::belief_logits_into` (`4.76us` unified
    /// belief head on `--candidate-play`) over legacy `belief.ihbn`.
    #[arg(long)]
    use_play_v4_belief: bool,
    /// Candidate-only opt-in (v13): enable Neon Top-K RootTF+PIMC Pass Search.
    #[arg(long)]
    topk_pass: bool,
    /// Candidate-only opt-in (v13): disable Top-K Pass Search on candidate (useful for A/B gating once promoted).
    #[arg(long)]
    legacy_pass_control: bool,
    /// Candidate-only override for `PassSearchConfig::top_k`.
    #[arg(long)]
    topk_pass_k: Option<usize>,
    /// Candidate-only override for `PassSearchConfig::rollout_worlds`.
    #[arg(long)]
    topk_pass_worlds: Option<usize>,
    /// Candidate-only override for `PassSearchConfig::prior_pseudo_worlds`.
    #[arg(long)]
    topk_pass_prior_w0: Option<f64>,
    /// Candidate-only override for `PassSearchConfig::root_tf_worlds`.
    #[arg(long)]
    topk_pass_tf_worlds: Option<usize>,
    /// Candidate-only override for `PassSearchConfig::root_tf_equiv_worlds`.
    #[arg(long)]
    topk_pass_tf_equiv: Option<f64>,
    /// Candidate-only override for `PassSearchConfig::root_tf_trick` (0 or 1).
    #[arg(long)]
    topk_pass_tf_trick: Option<u8>,
    /// Candidate-only override for `PassSearchConfig::skip_logit_margin`.
    #[arg(long)]
    topk_pass_skip_margin: Option<f64>,
    /// Candidate-only override for `PassSearchConfig::opp_neural_pass_pct` (0..=100).
    #[arg(long)]
    topk_pass_opp_neural_pct: Option<u8>,
    /// Candidate-only override for `PassSearchConfig::t0_play_value_blend` (0.0..=1.0).
    #[arg(long)]
    topk_pass_t0_val: Option<f64>,
    /// Candidate-only override for `PassSearchConfig::heuristic_anchors`.
    #[arg(long)]
    topk_pass_anchors: Option<usize>,
    /// Candidate-only opt-in: disable 2-stage racing in Top-K pass search (use flat CRN).
    #[arg(long)]
    topk_pass_flat: bool,
    /// Candidate-only opt-in: run RootTF on ALL shortlist candidates in Stage 1 (not finalists only).
    #[arg(long)]
    topk_pass_tf_all: bool,
    /// Candidate-only opt-in: defer RootTF to close Stage-3 finalists only.
    #[arg(long)]
    topk_pass_tf_finalists: bool,
    /// Pin control and defenders to shipped v12 search settings (`root_transformer_prior_blend = 0.85`,
    /// `root_transformer_prior_non_diluting = false`) to benchmark promoted v13 candidate defaults
    /// head-to-head against shipped v12.
    #[arg(long)]
    control_v12: bool,
    /// Candidate-only opt-in: benchmark clock-funded `gm-ultra` scale-up (`apply_clock_budget`
    /// high-clock tier: 480 play worlds, 160 endgame worlds, 28-card 7-trick DD @ 900ms / 2.5M
    /// nodes, 564 pass worlds / top-22, clock-funded αμ v2). Can be combined with explicit
    /// overrides such as `--endgame-exact-cards 24 --dd-budget-ms 650`.
    #[arg(long)]
    clock_deep: bool,
    /// Candidate-only opt-in: attach a human-opponent `PlayPolicyValueNet` (`.ihbn`) for opponent
    /// rollout modeling ONLY (focal seat always keeps `play_net`).
    #[arg(long)]
    opp_human_play: Option<PathBuf>,
    /// Candidate-only override for `PimcConfig::opp_human_blend` (`0.0..=1.0`, default `0.0`).
    #[arg(long)]
    opp_human_blend: Option<f64>,
    /// Candidate-only opt-in: restrict human-opponent rollouts to active opponent moon threats /
    /// realistic co-defender defense (`PimcConfig::opp_human_moon_only`).
    #[arg(long)]
    opp_human_moon_only: bool,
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
        fn ms_max(v: &[u64]) -> Value {
            v.iter()
                .copied()
                .max()
                .map(|m| json!(m as f64 / 1e6))
                .unwrap_or(Value::Null)
        }
        let scale = 100. / self.hands as f64;
        let p_first = if matches > 0 {
            self.wins / matches as f64
        } else {
            0.0
        };
        let table_elo = if matches == 0 {
            Value::Null
        } else if p_first <= 0.0 {
            extended_number(f64::NEG_INFINITY)
        } else if p_first >= 1.0 {
            extended_number(f64::INFINITY)
        } else {
            extended_number(400.0 * ((3.0 * p_first) / (1.0 - p_first)).log10())
        };
        let play_pcts = ms(&mut self.play);
        let play_max = ms_max(&self.play);
        let pass_pcts = ms(&mut self.pass);
        let pass_max = ms_max(&self.pass);
        json!({
            "wins": self.wins,
            "matches": matches,
            "p_first": p_first,
            "table_elo": table_elo,
            "hands": self.hands,
            "ordinary_qs_takes": self.ordinary_qs_takes,
            "ordinary_hands": self.ordinary_hands,
            "conceded_moons_per_100": self.conceded as f64 * scale,
            "qs_takes_per_100": self.queens as f64 * scale,
            "own_moons_per_100": self.moons as f64 * scale,
            "play_ms_p50_p95_p99": play_pcts,
            "play_ms_max": play_max,
            "pass_ms_p50_p95_p99": pass_pcts,
            "pass_ms_max": pass_max,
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

enum ZooKind {
    /// Strong club human: temperature-perturbed neural policy & pass ranker (T=0.85).
    NoisyNeural {
        play_net: Option<Arc<PlayPolicyValueNet>>,
        pass_net: Option<Arc<PassRankerNet>>,
        fallback: HeuristicBot,
        temp: f64,
    },
    /// Tactical club heuristic human: Gen6 heuristic with softmax play/pass noise.
    NoisyHeuristic {
        bot: HeuristicBot,
        play_temp: f64,
        pass_temp: f64,
    },
    /// Casual PlayOK human: Gen2 heuristic + noise with 25% GreedyBot habits.
    CasualHybrid {
        bot: HeuristicBot,
        play_temp: f64,
        greedy_prob: f64,
    },
}

struct ZooOpponent {
    label: &'static str,
    kind: ZooKind,
    moon: fn([i16; 4], usize, u16, MatchObjective) -> i8,
}

fn zoo_softmax_pick(scores: &[f64], temp: f64, seed: u64) -> usize {
    if scores.len() <= 1 {
        return 0;
    }
    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_s.is_finite() || temp <= 1e-9 {
        return scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let inv_t = 1.0 / temp;
    let mut weights = Vec::with_capacity(scores.len());
    let mut total = 0.0_f64;
    for &s in scores {
        let w = if s.is_finite() {
            ((s - max_s) * inv_t).clamp(-40.0, 0.0).exp()
        } else {
            0.0
        };
        weights.push(w);
        total += w;
    }
    if total <= 0.0 {
        return 0;
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut cut = rng.gen_range(0.0..total);
    for (i, &w) in weights.iter().enumerate() {
        cut -= w;
        if cut <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

fn zoo_cardset_to_triple(cs: CardSet) -> [Card; 3] {
    let mut out = [Card::TWO_CLUBS; 3];
    let mut i = 0usize;
    for c in cs.iter() {
        if i < 3 {
            out[i] = c;
            i += 1;
        }
    }
    out
}

impl ZooOpponent {
    fn human_zoo_table(
        play_net: Option<Arc<PlayPolicyValueNet>>,
        pass_net: Option<Arc<PassRankerNet>>,
    ) -> [Self; 3] {
        [
            Self {
                label: "club_noisy_neural_t085",
                kind: ZooKind::NoisyNeural {
                    play_net,
                    pass_net,
                    fallback: HeuristicBot::gen6(),
                    temp: 0.85,
                },
                moon: choose_moon_option,
            },
            Self {
                label: "tactical_heuristic_gen6_noisy",
                kind: ZooKind::NoisyHeuristic {
                    bot: HeuristicBot::gen6(),
                    play_temp: 6.0,
                    pass_temp: 8.0,
                },
                moon: choose_moon_option,
            },
            Self {
                label: "casual_gen2_greedy_human",
                kind: ZooKind::CasualHybrid {
                    bot: HeuristicBot::gen2(),
                    play_temp: 10.0,
                    greedy_prob: 0.25,
                },
                moon: choose_moon_option,
            },
        ]
    }

    fn choose_pass(&self, view: PassView, hand_seed: u64) -> [Card; 3] {
        let seed = mix(
            hand_seed
                ^ ((view.seat as u64) << 56)
                ^ view.hand.bits()
                ^ 0x5A00_9A55_1234_5678,
        );
        match &self.kind {
            ZooKind::NoisyNeural {
                pass_net,
                fallback,
                temp,
                ..
            } => {
                if let Some(net) = pass_net {
                    let obs = CanonicalObs::from_pass_hand(
                        view.seat,
                        view.hand,
                        view.pass_dir,
                        view.match_scores,
                        view.target_score,
                        net.rules,
                    );
                    let top = net.top_k(&obs, 8);
                    let valid: Vec<([Card; 3], f64)> = top
                        .into_iter()
                        .filter_map(|(c, s)| {
                            let tri = [Card(c[0]), Card(c[1]), Card(c[2])];
                            let mut m = CardSet::EMPTY;
                            for card in tri {
                                m.insert(card);
                            }
                            if m.len() == 3 && m.difference(view.hand).is_empty() {
                                Some((tri, f64::from(s)))
                            } else {
                                None
                            }
                        })
                        .collect();
                    if !valid.is_empty() {
                        let scores: Vec<f64> = valid.iter().map(|(_, s)| *s).collect();
                        return valid[zoo_softmax_pick(&scores, *temp, seed)].0;
                    }
                }
                fallback.choose_pass_for(view)
            }
            ZooKind::NoisyHeuristic { bot, pass_temp, .. } => {
                let archs = bot.score_pass_archetypes_for(
                    view.hand,
                    view.pass_dir,
                    view.match_scores,
                    view.seat,
                    view.target_score,
                    view.objective,
                );
                let mut cands: Vec<([Card; 3], f64)> = Vec::with_capacity(5);
                for (mask, _, sc) in archs {
                    if mask.len() == 3 && mask.difference(view.hand).is_empty() {
                        cands.push((zoo_cardset_to_triple(mask), f64::from(sc)));
                        if cands.len() >= 5 {
                            break;
                        }
                    }
                }
                if cands.is_empty() {
                    bot.choose_pass_for(view)
                } else {
                    let scores: Vec<f64> = cands.iter().map(|(_, s)| *s).collect();
                    cands[zoo_softmax_pick(&scores, *pass_temp, seed)].0
                }
            }
            ZooKind::CasualHybrid {
                bot, greedy_prob, ..
            } => {
                let mut rng = SmallRng::seed_from_u64(seed);
                if rng.gen_range(0.0..1.0) < *greedy_prob {
                    GreedyBot.choose_pass(
                        view.seat,
                        view.hand,
                        view.pass_dir,
                        view.match_scores,
                        view.target_score,
                    )
                } else {
                    bot.choose_pass_for(view)
                }
            }
        }
    }

    fn choose_play(&self, view: &PlayerView, hand_seed: u64) -> Card {
        let legal = view.legal_moves();
        if legal.len() == 1 {
            return legal.first().unwrap();
        }
        let cards: Vec<Card> = legal.iter().collect();
        let seed = mix(
            hand_seed
                ^ ((view.seat as u64) << 56)
                ^ ((view.trick_idx as u64) << 48)
                ^ view.played.bits()
                ^ view.hand.bits().rotate_left(19),
        );
        match &self.kind {
            ZooKind::NoisyNeural {
                play_net,
                fallback,
                temp,
                ..
            } => {
                if let Some(net) = play_net {
                    let hold = view.pass_dir == PassDirection::Hold;
                    let obs = CanonicalObs::from_player_view(
                        view,
                        net.rules,
                        hold || view.passed_out.len() == 3,
                        hold || view.received.len() == 3,
                    );
                    let out = net.policy_only(&obs);
                    let scores: Vec<f64> = cards
                        .iter()
                        .map(|c| f64::from(out.logits[c.index()]))
                        .collect();
                    return cards[zoo_softmax_pick(&scores, *temp, seed)];
                }
                let mode = fallback.detect_mode(view);
                let scores: Vec<f64> = cards
                    .iter()
                    .map(|&c| fallback.score_play(view, c, mode).0)
                    .collect();
                cards[zoo_softmax_pick(&scores, 6.0, seed)]
            }
            ZooKind::NoisyHeuristic { bot, play_temp, .. } => {
                let mode = bot.detect_mode(view);
                let scores: Vec<f64> = cards
                    .iter()
                    .map(|&c| bot.score_play(view, c, mode).0)
                    .collect();
                cards[zoo_softmax_pick(&scores, *play_temp, seed)]
            }
            ZooKind::CasualHybrid {
                bot,
                play_temp,
                greedy_prob,
            } => {
                let mut rng = SmallRng::seed_from_u64(seed);
                if rng.gen_range(0.0..1.0) < *greedy_prob {
                    GreedyBot.choose_play(view)
                } else {
                    let mode = bot.detect_mode(view);
                    let scores: Vec<f64> = cards
                        .iter()
                        .map(|&c| bot.score_play(view, c, mode).0)
                        .collect();
                    cards[zoo_softmax_pick(&scores, *play_temp, mix(seed))]
                }
            }
        }
    }
}

enum DefenderPool<'a> {
    Production(&'a Arm),
    HumanZoo(&'a [ZooOpponent; 3]),
}

fn play_match_with_defenders(
    seed: u64,
    rotation: usize,
    target: u16,
    hero: &Arm,
    defenders: &DefenderPool<'_>,
) -> Stats {
    let mut stats = Stats::default();
    let mut scores = [0i16; 4];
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
                if s == 0 {
                    let now = Instant::now();
                    let cards = hero.engine.choose_pass_for(st.pass_view(0));
                    stats.pass.push(now.elapsed().as_nanos() as u64);
                    cards
                } else {
                    match defenders {
                        DefenderPool::Production(def) => {
                            def.engine.choose_pass_for(st.pass_view(s))
                        }
                        DefenderPool::HumanZoo(zoo) => {
                            let z = &zoo[(rotation + s - 1) % 3];
                            z.choose_pass(st.pass_view(s), hand_seed)
                        }
                    }
                }
            });
            st.apply_passes(passes);
        }
        let mut hero_took_queen = false;
        while !st.is_finished() {
            let seat = st.current_player();
            let view = st.view_for(seat);
            let card = if seat == 0 {
                let now = Instant::now();
                let moves = hero.engine.explain_play(&view);
                let ns = now.elapsed().as_nanos() as u64;
                stats.play.push(ns);
                if (6..=7).contains(&(13 - view.trick_idx)) && moves[0].reason.contains("DD") {
                    stats.deep_dd.push(ns);
                    stats.deep_by_tricks[(7 - view.trick_idx) as usize].push(ns);
                }
                moves[0].card
            } else {
                match defenders {
                    DefenderPool::Production(def) => def.engine.explain_play(&view)[0].card,
                    DefenderPool::HumanZoo(zoo) => {
                        let z = &zoo[(rotation + seat - 1) % 3];
                        z.choose_play(&view, hand_seed)
                    }
                }
            };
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
            let moon_fn = if s == 0 {
                hero.moon
            } else {
                match defenders {
                    DefenderPool::Production(def) => def.moon,
                    DefenderPool::HumanZoo(zoo) => zoo[(rotation + s - 1) % 3].moon,
                }
            };
            scores = if moon_fn(scores, s, target, WTA) < 0 {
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
    let sums = pairs
        .iter()
        .fold([0., 0.], |[a, b], p| [a + p[0], b + p[1]]);
    if pairs.len() < 2 {
        return json!({"delta_p": (n > 0).then(|| (sums[0]-sums[1])/n as f64),
            "delta_p_ci95": null, "delta_elo": if n>0 {extended_number(elo(sums[0],sums[1],n))} else {Value::Null},
            "delta_elo_ci95": null, "bootstrap_replicates":0, "undefined_elo_resamples":0,
            "uncertainty": "at least two independent families are required"});
    }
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

fn apply_options(candidate: &mut Arm, args: &WtaArgs) {
    if args.clock_deep {
        candidate
            .engine
            .apply_clock_budget(300_000, [0; 4], args.target, 7);
    }
    if let Some(ms) = args.dd_budget_ms {
        candidate.engine.dd_budget_ms = Some(ms);
    }
    if args.dd_lut {
        candidate.engine.dd_lut = true;
    }
    if let Some(v) = args.dd_blend {
        candidate.engine.search_weights.dd_uncertain_blend = v;
    }
    if let Some(v) = args.value_leaf_blend {
        candidate.engine.cfg.neural_value_leaf_blend = v;
    }
    if args.exact_value_sweep {
        candidate.engine.cfg.neural_value_exact_sweep = true;
    }
    if args.v10_search {
        candidate.engine.cfg.enable_v10_search();
    }
    if args.no_dd3 {
        candidate.engine.cfg.rollout_dd3_leaf = false;
    }
    if args.no_neural_opp_pass {
        candidate.engine.cfg.neural_opp_pass = false;
    }
    if let Some(v) = args.play_worlds {
        candidate.engine.cfg.play_worlds = v;
    }
    if let Some(v) = args.pass_worlds {
        candidate.engine.cfg.pass_worlds = v;
    }
    if let Some(v) = args.endgame_worlds {
        candidate.engine.cfg.endgame_worlds = v;
    }
    if let Some(v) = args.endgame_exact_cards {
        candidate.engine.cfg.endgame_exact_cards = v;
    }
    if args.dd_clean_prior {
        candidate.engine.cfg.dd_clean_prior = true;
    }
    if args.full_neural_opp {
        candidate.engine.cfg.full_neural_opp_rollout = true;
    }
    if args.alpha_mu {
        candidate.engine.cfg.alpha_mu = true;
    }
    if let Some(v) = args.belief_mix {
        candidate.engine.cfg.belief_mix_lambda = v.clamp(0.0, 1.0);
    }
    if args.alpha_mu_v2 {
        candidate.engine.cfg.alpha_mu = true;
        candidate.engine.cfg.alpha_mu_v2 = true;
    }
    if args.belief_mix_adaptive {
        candidate.engine.cfg.belief_mix_adaptive = true;
    }
    if args.belief_mix_linear {
        candidate.engine.cfg.belief_mix_linear = true;
    }
    if args.full_neural_opp_pass {
        candidate.engine.cfg.full_neural_opp_pass = true;
    }
    if let Some(v) = args.pass_prior_blend {
        candidate.engine.cfg.pass_prior_blend = v.max(0.0);
    }
    if args.moon_safe_def {
        candidate.engine.cfg.moon_safe_def = true;
    }
    if let Some(v) = args.root_transformer_prior {
        candidate.engine.cfg.root_transformer_prior_blend = v.max(0.0);
    }
    if let Some(v) = args.root_transformer_belief_temp {
        candidate.engine.cfg.root_transformer_belief_temp = v.max(1e-3);
    }
    if args.use_play_v4_belief {
        candidate.engine.cfg.use_play_v4_belief = true;
    }
    if let Some(v) = args.pass_k {
        candidate.engine.cfg.pass_top_k = v;
    }
    if args.topk_pass {
        if !candidate.engine.cfg.pass_search.enabled {
            candidate.engine.cfg.pass_search = if args.tier == "gm-ultra" {
                crate::search::PassSearchConfig::ultra()
            } else {
                crate::search::PassSearchConfig::standard()
            };
        }
        candidate.engine.cfg.pass_search.enabled = true;
    }
    if let Some(v) = args.topk_pass_k {
        candidate.engine.cfg.pass_search.top_k = v;
    }
    if let Some(v) = args.topk_pass_worlds {
        candidate.engine.cfg.pass_search.rollout_worlds = v;
    }
    if let Some(v) = args.topk_pass_prior_w0 {
        candidate.engine.cfg.pass_search.prior_pseudo_worlds = v.max(0.0);
    }
    if let Some(v) = args.topk_pass_tf_worlds {
        candidate.engine.cfg.pass_search.root_tf_worlds = v;
    }
    if let Some(v) = args.topk_pass_tf_equiv {
        candidate.engine.cfg.pass_search.root_tf_equiv_worlds = v.max(0.0);
    }
    if let Some(v) = args.topk_pass_tf_trick {
        candidate.engine.cfg.pass_search.root_tf_trick = v.min(3);
    }
    if let Some(v) = args.topk_pass_skip_margin {
        candidate.engine.cfg.pass_search.skip_logit_margin = v;
    }
    if let Some(v) = args.topk_pass_opp_neural_pct {
        candidate.engine.cfg.pass_search.opp_neural_pass_pct = v.min(100);
    }
    if let Some(v) = args.topk_pass_t0_val {
        candidate.engine.cfg.pass_search.t0_play_value_blend = v.clamp(0.0, 1.0);
    }
    if let Some(v) = args.topk_pass_anchors {
        candidate.engine.cfg.pass_search.heuristic_anchors = v;
    }
    if args.topk_pass_flat {
        candidate.engine.cfg.pass_search.use_racing = false;
    }
    if args.topk_pass_tf_all {
        candidate.engine.cfg.pass_search.root_tf_on_finalists = false;
    }
    if args.topk_pass_tf_finalists {
        candidate.engine.cfg.pass_search.root_tf_on_finalists = true;
    }
    if let Some(v) = args.opp_human_blend {
        candidate.engine.cfg.opp_human_blend = v.clamp(0.0, 1.0);
    }
    if args.opp_human_moon_only {
        candidate.engine.cfg.opp_human_moon_only = true;
    }
}

type Counts = [[usize; 5]; 2];

fn paired_rate(families: &[Counts], numerator: usize, denominator: usize) -> Value {
    let difference = |indices: &[usize]| {
        let mut totals = [[0usize; 2]; 2];
        for &i in indices {
            for (arm, total) in totals.iter_mut().enumerate() {
                total[0] += families[i][arm][numerator];
                total[1] += families[i][arm][denominator];
            }
        }
        let [[a, n], [b, m]] = totals;
        (n > 0 && m > 0).then(|| 100. * (a as f64 / n as f64 - b as f64 / m as f64))
    };
    let mut indices: Vec<_> = (0..families.len()).collect();
    let estimate = difference(&indices);
    if families.len() < 2 {
        return json!({"delta_per_100": estimate, "ci95":null,
            "undefined_resamples":0, "uncertainty":"at least two independent families are required"});
    }
    let mut samples = Vec::with_capacity(BOOTSTRAPS);
    let mut rng = SmallRng::seed_from_u64(0x17ba7);
    for _ in 0..BOOTSTRAPS {
        for i in &mut indices {
            *i = rng.gen_range(0..families.len());
        }
        samples.extend(difference(&indices));
    }
    samples.sort_unstable_by(f64::total_cmp);
    let undefined = BOOTSTRAPS - samples.len();
    let lo = (BOOTSTRAPS / 40 - 1)
        .checked_sub(undefined)
        .map_or(-100., |i| samples[i]);
    let hi = samples
        .get(BOOTSTRAPS - BOOTSTRAPS / 40 - 1)
        .copied()
        .unwrap_or(100.);
    json!({"delta_per_100":estimate, "ci95":[lo,hi], "undefined_resamples":undefined})
}

const COUNT_FIELDS: [&str; 5] = [
    "hands",
    "ordinary_hands",
    "ordinary_qs_takes",
    "own_moons",
    "conceded_moons",
];

fn rate_report(counts: &[Counts]) -> Value {
    json!({
        "ordinary_qs_per_100_ordinary_hands": paired_rate(counts, 2, 1),
        "own_moons_per_100_hands": paired_rate(counts, 3, 0),
        "conceded_moons_per_100_hands": paired_rate(counts, 4, 0)
    })
}

fn summarize(reports: &[Value]) -> Result<Value, String> {
    let first = reports.first().ok_or("no reports")?;
    let mut rows = std::collections::BTreeMap::new();
    for report in reports {
        for key in [
            "pool",
            "tier",
            "target",
            "objective",
            "qs_breaks_hearts",
            "allow_moon_minus_26",
            "tie_at_target",
            "effective_configurations",
            "workers",
            "executable_crc32",
        ] {
            if report[key].is_null() || report[key] != first[key] {
                return Err(format!("missing or incompatible {key}"));
            }
        }
        for arm in ["candidate", "control", "defenders"] {
            let config = &report["effective_configurations"][arm];
            let valid_crc = ["belief", "play", "pass"]
                .iter()
                .all(|k| config["checkpoint_crc32"][k].is_string());
            if arm == "defenders" && config["profile"] == "human_zoo" {
                if !config["zoo_seats"].is_array() || !valid_crc {
                    return Err("incomplete defenders human_zoo configuration".into());
                }
                continue;
            }
            if config["profile"] != "production"
                || !config["dd_lut"].is_boolean()
                || config.get("dd_budget_ms").is_none()
                || !config["pass_k"].is_u64()
                || !config["dd_blend"].is_number()
                || !config["value_leaf_blend"].is_number()
                || !config["exact_value_sweep"].is_boolean()
                || !config["leaf_diagnostics"].is_boolean()
                || !valid_crc
            {
                return Err(format!("incomplete {arm} configuration"));
            }
        }
        let pool = match report["pool"].as_str() {
            Some("Development") => Pool::Development,
            Some("Final") => Pool::Final,
            _ => return Err("unknown family pool".into()),
        };
        let integer = |key: &str| {
            report[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or("invalid family range")
        };
        let indices = family_indices(integer("first_family")?, integer("families")?)?;
        let wins: Vec<[f64; 2]> =
            serde_json::from_value(report["family_wins"].clone()).map_err(|e| e.to_string())?;
        let counts = report["family_counts"]
            .as_array()
            .ok_or("missing family counts")?;
        if wins.len() != indices.len()
            || counts.len() != indices.len()
            || report["family_count_fields"] != json!(COUNT_FIELDS)
            || report["family_wins_order"] != json!(["candidate", "control"])
        {
            return Err("incompatible family rows".into());
        }
        for ((idx, win), row) in indices.zip(wins).zip(counts) {
            let arms: Counts =
                serde_json::from_value(row["arms"].clone()).map_err(|e| e.to_string())?;
            if row["index"].as_u64() != Some(idx as u64)
                || row["family"] != pool.family(idx).to_string()
                || win.iter().any(|v| !(0.0..=4.0).contains(v))
                || arms
                    .iter()
                    .any(|&[hands, ordinary, queen, moons, conceded]| {
                        queen > ordinary
                            || ordinary
                                .checked_add(moons)
                                .and_then(|v| v.checked_add(conceded))
                                != Some(hands)
                    })
                || rows.insert(idx, (win, arms)).is_some()
            {
                return Err(format!("invalid or duplicate family {idx}"));
            }
        }
    }
    if rows.is_empty() {
        return Err("empty reports".into());
    }
    let indices: Vec<_> = rows.keys().copied().collect();
    let (wins, counts): (Vec<_>, Vec<_>) = rows.into_values().unzip();
    let total_matches = 4 * wins.len();
    let sums = wins
        .iter()
        .fold([0.0f64, 0.0f64], |[a, b], w| [a + w[0], b + w[1]]);
    let table_elo = |w: f64| {
        let p = w / total_matches as f64;
        if p <= 0.0 {
            extended_number(f64::NEG_INFINITY)
        } else if p >= 1.0 {
            extended_number(f64::INFINITY)
        } else {
            extended_number(400.0 * ((3.0 * p) / (1.0 - p)).log10())
        }
    };
    Ok(
        json!({"pool":first["pool"], "family_indices":indices, "families":counts.len(),
        "matches_per_arm": total_matches,
        "candidate_p_first": sums[0] / total_matches as f64,
        "control_p_first": sums[1] / total_matches as f64,
        "candidate_table_elo": table_elo(sums[0]),
        "control_table_elo": table_elo(sums[1]),
        "effective_configurations":first["effective_configurations"], "tier":first["tier"], "target":first["target"],
        "paired":paired(&wins), "paired_rates":rate_report(&counts)}),
    )
}

pub fn cli(args: WtaArgs) -> Result<(), String> {
    if !args.summarize.is_empty() {
        let mut reports = Vec::new();
        for path in &args.summarize {
            let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            reports.push(
                serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?,
            );
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&summarize(&reports)?).unwrap()
        );
        return Ok(());
    }
    if ![75, 100].contains(&args.target)
        || args.dd_blend.is_some_and(|v| !(0.0..=1.).contains(&v))
        || args.value_leaf_blend.is_some_and(|v| !(0.0..=1.).contains(&v))
        || args.opp_human_blend.is_some_and(|v| !(0.0..=1.).contains(&v))
        || args.pass_k.is_some_and(|v| !(2..=286).contains(&v))
    {
        return Err(
            "expected target 75/100, DD/value/opp_human blend in [0,1], pass K in [2,286]".into(),
        );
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
    let mut checkpoints = json!({
        "belief": belief_crc,
        "pass": pass_crc,
        "play": play_crc,
    });
    let load_root_tf = |p: &std::path::Path| -> Result<(Arc<crate::ml::V4TransformerNet>, String), String> {
        let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let crc = format!("{:08x}", crate::ml::ihbn::crc32_ieee(&bytes));
        let net = crate::ml::V4TransformerNet::from_ihbn_bytes(&bytes)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        Ok((Arc::new(net), crc))
    };
    let (base_root_tf, base_root_tf_crc) = match &args.baseline_root_transformer {
        Some(p) => {
            let (tf, crc) = load_root_tf(p)?;
            checkpoints["root_transformer"] = json!(crc);
            (Some(tf), Some(crc))
        }
        None => (None, None),
    };
    let baseline = || {
        let mut arm = Arm {
            engine: production_gm(&args.tier, WTA, true, true),
            moon: choose_moon_option,
        };
        if let Some(ref tf) = base_root_tf {
            arm.engine.set_root_transformer(Some(Arc::clone(tf)));
        }
        arm
    };
    let pin_v12 = |arm: &mut Arm| {
        arm.engine.cfg.root_transformer_prior_blend = 0.85;
        arm.engine.cfg.root_transformer_prior_non_diluting = false;
    };
    let mut control = baseline();
    let mut defender = baseline();
    if args.legacy_pass_control {
        control.engine.cfg.pass_search.enabled = false;
        defender.engine.cfg.pass_search.enabled = false;
    }
    if args.control_v12 {
        pin_v12(&mut control);
        pin_v12(&mut defender);
    }
    let zoo_table = args.opp_zoo.then(|| {
        ZooOpponent::human_zoo_table(
            defender.engine.play_net.clone(),
            defender.engine.pass_net.clone(),
        )
    });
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
    let (cand_root_tf, cand_root_tf_crc) = match &args.root_transformer {
        Some(p) => {
            let (tf, crc) = load_root_tf(p)?;
            (Some(tf), Some(crc))
        }
        None => (None, base_root_tf_crc.clone()),
    };
    let (cand_opp_human, cand_opp_human_crc) = match &args.opp_human_play {
        Some(p) => {
            let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let crc = format!("{:08x}", crate::ml::ihbn::crc32_ieee(&bytes));
            let net = crate::bots::nnue::PlayPolicyValueNet::from_ihbn_bytes(&bytes)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            (Some(Arc::new(net)), Some(crc))
        }
        None => (None, None),
    };
    let mut candidate_checkpoints = json!({
        "belief": cand_belief_crc,
        "pass": cand_pass_crc,
        "play": cand_play_crc,
    });
    if let Some(crc) = cand_root_tf_crc {
        candidate_checkpoints["root_transformer"] = json!(crc);
    }
    if let Some(crc) = cand_opp_human_crc {
        candidate_checkpoints["opp_human_play"] = json!(crc);
    }
    let mut candidate = baseline();
    if let Some(tf) = cand_root_tf {
        candidate.engine.set_root_transformer(Some(tf));
    }
    if let Some(hnet) = cand_opp_human {
        candidate.engine.set_opp_human_play(Some(hnet));
    }
    apply_options(&mut candidate, &args);
    if args.leaf_diagnostics {
        for arm in [&mut candidate, &mut control] {
            arm.engine.set_leaf_diagnostics(Some((
                std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            )));
        }
    }
    let candidate_lut = candidate.engine.dd_lut;
    let candidate_budget_ms = candidate.engine.dd_budget_ms;
    let defender_pool = match zoo_table.as_ref() {
        Some(zoo) => DefenderPool::HumanZoo(zoo),
        None => DefenderPool::Production(&defender),
    };
    let config = |arm: &Arm, crc: &Value| {
        let pass_search_json = json!({
            "enabled": arm.engine.cfg.pass_search.enabled,
            "top_k": arm.engine.cfg.pass_search.top_k,
            "anchors": arm.engine.cfg.pass_search.heuristic_anchors,
            "worlds": arm.engine.cfg.pass_search.rollout_worlds,
            "prior_w0": arm.engine.cfg.pass_search.prior_pseudo_worlds,
            "tf_worlds": arm.engine.cfg.pass_search.root_tf_worlds,
            "tf_equiv": arm.engine.cfg.pass_search.root_tf_equiv_worlds,
            "tf_trick": arm.engine.cfg.pass_search.root_tf_trick,
            "tf_on_finalists": arm.engine.cfg.pass_search.root_tf_on_finalists,
            "opp_neural_pct": arm.engine.cfg.pass_search.opp_neural_pass_pct,
        });
        let mut obj = json!({
            "profile": "production", "dd_lut": arm.engine.dd_lut,
            "dd_budget_ms": arm.engine.dd_budget_ms,
            "play_budget_ms": arm.engine.play_budget_ms,
            "pass_k": arm.engine.cfg.pass_top_k,
            "play_worlds": arm.engine.cfg.play_worlds,
            "pass_worlds": arm.engine.cfg.pass_worlds,
            "endgame_worlds": arm.engine.cfg.endgame_worlds,
            "endgame_exact_cards": arm.engine.cfg.endgame_exact_cards,
            "endgame_node_limit": arm.engine.cfg.endgame_node_limit,
            "dd_blend": arm.engine.search_weights.dd_uncertain_blend,
            "value_leaf_blend": arm.engine.cfg.neural_value_leaf_blend,
            "exact_value_sweep": arm.engine.cfg.neural_value_exact_sweep,
            "stratified_qs_belief": arm.engine.cfg.stratified_qs_belief,
            "dd_partial_and_shrink": arm.engine.cfg.dd_partial_and_shrink,
            "rollout_dd3_leaf": arm.engine.cfg.rollout_dd3_leaf,
            "neural_opp_pass": arm.engine.cfg.neural_opp_pass,
            "v10_moon_and_pass_fixes": arm.engine.cfg.v10_moon_and_pass_fixes,
            "dd_clean_prior": arm.engine.cfg.dd_clean_prior,
            "full_neural_opp_rollout": arm.engine.cfg.full_neural_opp_rollout,
        });
        let extra = json!({
            "alpha_mu": arm.engine.cfg.alpha_mu,
            "belief_mix_lambda": arm.engine.cfg.belief_mix_lambda,
            "alpha_mu_v2": arm.engine.cfg.alpha_mu_v2,
            "belief_mix_adaptive": arm.engine.cfg.belief_mix_adaptive,
            "belief_mix_linear": arm.engine.cfg.belief_mix_linear,
            "full_neural_opp_pass": arm.engine.cfg.full_neural_opp_pass,
            "pass_prior_blend": arm.engine.cfg.pass_prior_blend,
            "moon_safe_def": arm.engine.cfg.moon_safe_def,
            "root_transformer": arm.engine.root_transformer.is_some(),
            "root_transformer_prior_blend": arm.engine.cfg.root_transformer_prior_blend,
            "root_transformer_prior_non_diluting": arm.engine.cfg.root_transformer_prior_non_diluting,
            "root_transformer_belief_temp": arm.engine.cfg.root_transformer_belief_temp,
            "use_play_v4_belief": arm.engine.cfg.use_play_v4_belief,
            "opp_human_play": arm.engine.opp_human_play.is_some(),
            "opp_human_blend": arm.engine.cfg.opp_human_blend,
            "opp_human_moon_only": arm.engine.cfg.opp_human_moon_only,
            "pass_search": pass_search_json,
            "leaf_diagnostics": arm.engine.leaf_diagnostics().is_some(),
            "checkpoint_crc32": crc
        });
        if let (Some(dst), Some(src)) = (obj.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        obj
    };
    let defenders_cfg = match zoo_table.as_ref() {
        Some(zoo) => json!({
            "profile": "human_zoo",
            "zoo_seats": zoo.iter().map(|z| z.label).collect::<Vec<_>>(),
            "checkpoint_crc32": checkpoints,
        }),
        None => config(&defender, &checkpoints),
    };
    let configs = json!({"candidate": config(&candidate, &candidate_checkpoints),
        "control": config(&control, &checkpoints), "defenders": defenders_cfg});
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
            stats[arm] = play_match_with_defenders(
                args.pool.family(family),
                r,
                args.target,
                if arm == 0 { &candidate } else { &control },
                &defender_pool,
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
    let mut family_rates = Vec::new();
    let mut family_counts = Vec::new();
    let mut counts = [[0usize; 5]; 2];
    for (i, rotation) in results.into_iter().enumerate() {
        if i % 4 == 0 {
            pairs.push([0., 0.]);
        }
        for (a, row) in rotation.into_iter().enumerate() {
            pairs.last_mut().unwrap()[a] += row.wins;
            let values = [
                row.hands,
                row.ordinary_hands,
                row.ordinary_qs_takes,
                row.moons,
                row.conceded,
            ];
            for (sum, value) in counts[a].iter_mut().zip(values) {
                *sum += value;
            }
            totals[a].merge(row);
        }
        if i % 4 == 3 {
            let index = args.first_family + i / 4;
            family_rates.push(counts);
            family_counts.push(
                json!({"index": index, "family": args.pool.family(index).to_string(),
                "arms": counts}),
            );
            counts = [[0; 5]; 2];
        }
    }
    let diagnostics = |arm: &Arm| arm.engine.leaf_diagnostics().map(|(first, proved)| {
        use std::sync::atomic::Ordering;
        json!({"first_leaf_queries": first.load(Ordering::Relaxed),
               "proved_leaf_queries": proved.load(Ordering::Relaxed)})
    });
    let leaf_diagnostics = args.leaf_diagnostics.then(|| json!({
        "candidate": diagnostics(&candidate), "control": diagnostics(&control),
        "scope": "separate focal-controller aggregates; defenders excluded; no family rates"
    }));
    let [candidate, control] = totals.map(|s| s.report(4 * args.families));
    let executable = std::fs::read(std::env::current_exe().map_err(|e|e.to_string())?)
        .map_err(|e|e.to_string())?;
    let report = json!({
        "executable_crc32": format!("{:08x}", crate::ml::ihbn::crc32_ieee(&executable)),
        "tier": args.tier,
        "target": args.target,
        "checkpoint_crc32": checkpoints,
        "candidate_checkpoint_crc32": candidate_checkpoints,
        "objective": "winner_take_all",
        "qs_breaks_hearts": true,
        "allow_moon_minus_26": true,
        "tie_at_target": "share_first",
        "control_configuration": "production",
        "opp_zoo": args.opp_zoo,
        "defenders": if args.opp_zoo {
            "human_zoo (club_noisy_neural_t085, tactical_heuristic_gen6_noisy, casual_gen2_greedy_human)"
        } else {
            "three frozen production copies"
        },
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
        "value_leaf_blend": args.value_leaf_blend,
        "exact_value_sweep": args.exact_value_sweep,
        "leaf_diagnostics": leaf_diagnostics,
        "candidate": candidate,
        "control": control,
        "paired": paired(&pairs),
        "family_wins": pairs,
        "family_counts": family_counts,
        "paired_rates": rate_report(&family_rates),
        "family_count_fields": COUNT_FIELDS,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_inherit_production() {
        use clap::{CommandFactory, FromArgMatches, Parser};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: WtaArgs,
        }

        for flags in [
            vec![],
            vec!["--aa"],
            vec!["--pass-k", "9"],
            vec!["--dd-blend", "0.4"],
            vec!["--value-leaf-blend", "0"],
            vec!["--dd-budget-ms", "31"],
            vec!["--dd-lut"],
            vec!["--exact-value-sweep"],
            vec!["--leaf-diagnostics"],
        ] {
            let matches = Cli::command().get_matches_from(std::iter::once("test").chain(flags));
            let args = Cli::from_arg_matches(&matches).unwrap().args;
            let baseline = || Arm {
                engine: production_gm("gm", WTA, true, true),
                moon: choose_moon_option,
            };
            let control = baseline();
            let mut candidate = baseline();
            apply_options(&mut candidate, &args);
            assert_eq!(
                candidate.engine.dd_budget_ms,
                args.dd_budget_ms.or(control.engine.dd_budget_ms)
            );
            assert_eq!(
                candidate.engine.dd_lut,
                args.dd_lut || control.engine.dd_lut
            );
            assert_eq!(
                candidate.engine.cfg.pass_top_k,
                args.pass_k.unwrap_or(control.engine.cfg.pass_top_k)
            );
            assert_eq!(candidate.engine.cfg.neural_value_leaf_blend,
                args.value_leaf_blend.unwrap_or(control.engine.cfg.neural_value_leaf_blend));
            assert_eq!(
                candidate.engine.cfg.neural_value_exact_sweep,
                args.exact_value_sweep || control.engine.cfg.neural_value_exact_sweep
            );
            assert_eq!(candidate.engine.cfg.neural_prior_blend,control.engine.cfg.neural_prior_blend);
            assert_eq!(candidate.engine.cfg.neural_rollout_policy,control.engine.cfg.neural_rollout_policy);
            assert_eq!(
                candidate.engine.search_weights.dd_uncertain_blend,
                args.dd_blend
                    .unwrap_or(control.engine.search_weights.dd_uncertain_blend)
            );
        }
    }

    #[test]
    fn summary_checks_family_identity_and_configuration() {
        let config = json!({"profile":"production","dd_lut":true,"dd_budget_ms":108,
            "pass_k":8,"dd_blend":0.4,"value_leaf_blend":0.35,"exact_value_sweep":false,"leaf_diagnostics":false,
            "checkpoint_crc32":{"belief":"b","pass":"s","play":"p"}});
        let report = |idx: usize| {
            json!({
                "pool":Pool::Development,"tier":"gm","target":75,"objective":"winner_take_all",
                "qs_breaks_hearts":true,"allow_moon_minus_26":true,"tie_at_target":"share_first","workers":8,"executable_crc32":"test",
                "effective_configurations":{"candidate":config,"control":config,"defenders":config},
                "family_count_fields":COUNT_FIELDS,"family_wins_order":["candidate","control"],
                "families":1,"first_family":idx,"family_wins":[[1,2]],
                "family_counts":[{"index":idx,"family":Pool::Development.family(idx).to_string(),
                    "arms":[[10,9,3,1,0],[8,6,2,1,1]]}]
            })
        };
        let summary = summarize(&[report(1), report(0)]).unwrap();
        assert_eq!(summary["family_indices"], json!([0, 1]));
        assert!(summarize(&[report(0), report(0)]).is_err());
        let mut corrupt = report(1);
        corrupt["family_counts"][0]["family"] = "123".into();
        assert!(summarize(&[report(0), corrupt]).is_err());
        let mut different = report(1);
        different["effective_configurations"]["control"]["dd_lut"] = false.into();
        assert!(summarize(&[report(0), different]).is_err());
        // The new identity field must be present and identical across arms.
        let mut missing = report(1);
        missing["effective_configurations"]["control"]
            .as_object_mut()
            .unwrap()
            .remove("exact_value_sweep");
        assert!(summarize(&[report(0), missing]).is_err());
        let mut swept = report(1);
        swept["effective_configurations"]["candidate"]["exact_value_sweep"] = true.into();
        assert!(summarize(&[report(0), swept]).is_err());
    }

    #[test]
    fn aa_conflicts_with_exact_sweep_but_allows_symmetric_diagnostics() {
        use clap::{CommandFactory, FromArgMatches, Parser};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: WtaArgs,
        }
        for flags in [
            vec!["--aa", "--exact-value-sweep"],

        ] {
            let matches = Cli::command().try_get_matches_from(std::iter::once("test").chain(flags));
            assert!(matches.is_err(), "--aa must reject candidate-only options");
        }
        assert!(Cli::command().try_get_matches_from(["test", "--aa", "--leaf-diagnostics"]).is_ok());
        // Without --aa the same flags parse cleanly.
        for flags in [
            vec!["--exact-value-sweep"],
            vec!["--leaf-diagnostics"],
        ] {
            let matches = Cli::command().get_matches_from(std::iter::once("test").chain(flags));
            let args = Cli::from_arg_matches(&matches).unwrap().args;
            assert!(!args.aa);
        }
    }

    #[test]
    fn rates_use_arm_specific_denominators() {
        let families = [[[12, 10, 2, 1, 1], [6, 4, 2, 1, 1]]; 3];
        let report = paired_rate(&families, 2, 1);
        assert_eq!(report["delta_per_100"], -30.);
        assert_eq!(report["ci95"], json!([-30., -30.]));
        assert_eq!(
            paired_rate(&[[[0; 5]; 2]], 2, 1)["delta_per_100"],
            Value::Null
        );
    }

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
    fn one_family_reports_no_confidence_interval() {
        let report = paired(&[[2., 1.]]);
        assert_eq!(report["delta_p"], 0.25);
        assert!(report["delta_p_ci95"].is_null());
        assert_eq!(report["bootstrap_replicates"],0);
        let rates = paired_rate(&[[[12,10,2,1,1],[6,4,2,1,1]]],2,1);
        assert_eq!(rates["delta_per_100"],-30.);
        assert!(rates["ci95"].is_null());
    }

    #[test]
    fn all_loss_bootstrap_reports_unidentified_odds() {
        let report = paired(&[[0., 0.];2]);
        assert!(report["delta_elo"].is_null());
        assert_eq!(report["delta_p"], 0.);
        assert_eq!(report["delta_elo_ci95"], json!(["-inf", "+inf"]));
        assert_eq!(report["undefined_elo_resamples"], BOOTSTRAPS);
    }

    #[test]
    fn human_zoo_opponents_are_deterministic_and_legal() {
        let zoo = ZooOpponent::human_zoo_table(None, None);
        let defenders = DefenderPool::HumanZoo(&zoo);
        let mut engine = production_gm("gm", WTA, true, true);
        engine.cfg.play_worlds = 4;
        engine.cfg.pass_worlds = 4;
        engine.cfg.endgame_worlds = 4;
        let hero = Arm {
            engine,
            moon: choose_moon_option,
        };
        let seed = Pool::Development.family(0);
        let a = play_match_with_defenders(seed, 0, 50, &hero, &defenders);
        let b = play_match_with_defenders(seed, 0, 50, &hero, &defenders);
        assert!(a.hands > 0);
        assert_eq!(a.wins, b.wins);
        assert_eq!(a.hands, b.hands);
        assert_eq!(a.ordinary_hands, b.ordinary_hands);
        assert_eq!(a.ordinary_qs_takes, b.ordinary_qs_takes);
        assert_eq!(a.moons, b.moons);
        assert_eq!(a.conceded, b.conceded);
        assert_eq!(a.queens, b.queens);

        // Verify all 3 Zoo seats return valid 3-card passes from a dealt hand.
        let deal = Deal::random(&mut SmallRng::seed_from_u64(seed));
        let st = HandState::new_with_objective(deal, PassDirection::Left, [0; 4], 75, WTA, true);
        for (i, opp) in zoo.iter().enumerate() {
            let pv = st.pass_view(i + 1);
            let pass = opp.choose_pass(pv, seed);
            let mut seen = CardSet::EMPTY;
            for c in pass {
                assert!(pv.hand.contains(c), "{} passed unowned card", opp.label);
                assert!(!seen.contains(c), "{} passed duplicate card", opp.label);
                seen = seen.with(c);
            }
            assert_eq!(seen.len(), 3);
        }
    }

    #[test]
    fn human_zoo_and_v115_cli_flags_and_summarize() {
        use clap::{CommandFactory, FromArgMatches, Parser};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: WtaArgs,
        }

        // --opp-zoo works both standalone and with --aa.
        for flags in [vec!["--opp-zoo"], vec!["--opp-zoo", "--aa"]] {
            let matches = Cli::command()
                .try_get_matches_from(std::iter::once("test").chain(flags))
                .expect("--opp-zoo should parse cleanly");
            let args = Cli::from_arg_matches(&matches).unwrap().args;
            assert!(args.opp_zoo);
        }

        // All v11.5 candidate flags must conflict with --aa.
        for flags in [
            vec!["--aa", "--alpha-mu-v2"],
            vec!["--aa", "--belief-mix-adaptive"],
            vec!["--aa", "--belief-mix-linear"],
            vec!["--aa", "--full-neural-opp-pass"],
            vec!["--aa", "--pass-prior-blend", "2.5"],
        ] {
            let matches =
                Cli::command().try_get_matches_from(std::iter::once("test").chain(flags));
            assert!(matches.is_err(), "--aa must reject v11.5 candidate flags");
        }

        // Applying v11.5 candidate flags modifies only the candidate arm.
        let matches = Cli::command().get_matches_from([
            "test",
            "--alpha-mu-v2",
            "--belief-mix-adaptive",
            "--belief-mix-linear",
            "--full-neural-opp-pass",
            "--pass-prior-blend",
            "2.5",
        ]);
        let args = Cli::from_arg_matches(&matches).unwrap().args;
        let control = Arm {
            engine: production_gm("gm", WTA, true, true),
            moon: choose_moon_option,
        };
        let mut candidate = Arm {
            engine: production_gm("gm", WTA, true, true),
            moon: choose_moon_option,
        };
        apply_options(&mut candidate, &args);
        assert!(!control.engine.cfg.alpha_mu_v2 && candidate.engine.cfg.alpha_mu_v2);
        assert!(
            !control.engine.cfg.belief_mix_adaptive && candidate.engine.cfg.belief_mix_adaptive
        );
        assert!(!control.engine.cfg.belief_mix_linear && candidate.engine.cfg.belief_mix_linear);
        let mut linear_off = Arm {
            engine: production_gm("gm", WTA, true, true),
            moon: choose_moon_option,
        };
        linear_off.engine.cfg.belief_mix_linear = false;
        apply_options(&mut linear_off, &args);
        assert!(linear_off.engine.cfg.belief_mix_linear);
        assert!(
            !control.engine.cfg.full_neural_opp_pass && candidate.engine.cfg.full_neural_opp_pass
        );
        assert_eq!(control.engine.cfg.pass_prior_blend, 0.0);
        assert!((candidate.engine.cfg.pass_prior_blend - 2.5).abs() < 1e-12);

        // summarize() accepts matching human_zoo reports and rejects mixing production + human_zoo.
        let arm_cfg = json!({"profile":"production","dd_lut":true,"dd_budget_ms":108,
            "pass_k":8,"dd_blend":0.4,"value_leaf_blend":0.35,"exact_value_sweep":false,"leaf_diagnostics":false,
            "checkpoint_crc32":{"belief":"b","pass":"s","play":"p"}});
        let zoo_def = json!({"profile":"human_zoo",
            "zoo_seats":["club_noisy_neural_t085","tactical_heuristic_gen6_noisy","casual_gen2_greedy_human"],
            "checkpoint_crc32":{"belief":"b","pass":"s","play":"p"}});
        let make_rep = |idx: usize, def: &Value| {
            json!({
                "pool":Pool::Development,"tier":"gm","target":75,"objective":"winner_take_all",
                "qs_breaks_hearts":true,"allow_moon_minus_26":true,"tie_at_target":"share_first","workers":8,"executable_crc32":"test",
                "effective_configurations":{"candidate":arm_cfg,"control":arm_cfg,"defenders":def},
                "family_count_fields":COUNT_FIELDS,"family_wins_order":["candidate","control"],
                "families":1,"first_family":idx,"family_wins":[[3.0, 2.5]],
                "family_counts":[{"index":idx,"family":Pool::Development.family(idx).to_string(),
                    "arms":[[10,9,1,1,0],[10,8,2,1,1]]}]
            })
        };
        let zoo_sum = summarize(&[make_rep(0, &zoo_def), make_rep(1, &zoo_def)]).unwrap();
        assert!(zoo_sum["candidate_table_elo"].as_f64().unwrap() > 200.0);
        assert!(zoo_sum["control_table_elo"].as_f64().unwrap() > 100.0);
        assert!(summarize(&[make_rep(0, &zoo_def), make_rep(1, &arm_cfg)]).is_err());
    }

    #[test]
    fn clock_deep_and_opp_human_cli_flags() {
        use clap::{CommandFactory, FromArgMatches, Parser};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: WtaArgs,
        }

        let parse = |flags: &[&str]| {
            let matches = Cli::command()
                .try_get_matches_from(std::iter::once("test").chain(flags.iter().copied()))?;
            Ok::<WtaArgs, clap::Error>(Cli::from_arg_matches(&matches).unwrap().args)
        };

        let base = parse(&["--tier", "gm"]).unwrap();
        assert!(!base.clock_deep);
        assert!(base.opp_human_play.is_none());
        assert!(base.opp_human_blend.is_none());
        assert!(!base.opp_human_moon_only);

        let args = parse(&[
            "--tier",
            "gm-ultra",
            "--clock-deep",
            "--opp-human-blend",
            "0.6",
            "--opp-human-moon-only",
        ])
        .unwrap();
        assert!(args.clock_deep);
        assert_eq!(args.opp_human_blend, Some(0.6));
        assert!(args.opp_human_moon_only);

        let mut cand = Arm {
            engine: production_gm("gm-ultra", WTA, true, true),
            moon: choose_moon_option,
        };
        apply_options(&mut cand, &args);
        assert_eq!(cand.engine.cfg.play_worlds, 480);
        assert_eq!(cand.engine.cfg.endgame_exact_cards, 28);
        assert_eq!(cand.engine.dd_budget_ms, Some(900));
        assert_eq!(cand.engine.play_budget_ms, Some(1_600));
        assert!((cand.engine.cfg.opp_human_blend - 0.6).abs() < 1e-9);
        assert!(cand.engine.cfg.opp_human_moon_only);

        // Explicit --endgame-exact-cards / --dd-budget-ms override --clock-deep cleanly.
        let override_args = parse(&[
            "--tier",
            "gm-ultra",
            "--clock-deep",
            "--endgame-exact-cards",
            "24",
            "--dd-budget-ms",
            "650",
        ])
        .unwrap();
        let mut cand2 = Arm {
            engine: production_gm("gm-ultra", WTA, true, true),
            moon: choose_moon_option,
        };
        apply_options(&mut cand2, &override_args);
        assert_eq!(cand2.engine.cfg.play_worlds, 480);
        assert_eq!(cand2.engine.cfg.endgame_exact_cards, 24);
        assert_eq!(cand2.engine.dd_budget_ms, Some(650));

        // --aa rejects --clock-deep and --opp-human-* flags.
        assert!(parse(&["--aa", "--clock-deep"]).is_err());
        assert!(parse(&["--aa", "--opp-human-blend", "0.5"]).is_err());
        assert!(parse(&["--aa", "--opp-human-moon-only"]).is_err());
    }
}
