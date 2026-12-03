//! cargo run --release --example value_replay -- --models models --families 1 --output /tmp/value.jsonl
use clap::Parser;
use ironheart::{
    bots::{HeuristicBot, HeuristicWeights, nnue::*},
    core::*,
    ml::{CanonicalObs, IhbnModel, obs::ModelRules},
    search::{GrandmasterBot, PimcConfig, SearchWeights},
};
use rand::{Rng, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
};
#[derive(Parser)]
struct Args {
    #[arg(long)]
    models: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    families: u64,
    #[arg(long, default_value_t = 0)]
    first_family: u64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    threads: Option<usize>,
}
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn opp_moon_alert(st: &HandState, p: usize) -> bool {
    let mut scorers = 0u32;
    let mut sole = 0usize;
    for s in 0..4 {
        if st.hand_points[s] > 0 {
            scorers += 1;
            sole = s;
        }
    }
    if scorers >= 2 {
        return false;
    }
    if scorers == 1 {
        // Only non-scorers are on moon alert against `sole`.
        return sole != p && st.hand_points[sole] >= 8;
    }
    let recv = st.received[p];
    recv.len() == 3 && recv.iter().all(|c| c.rank_u8() <= 7)
}
fn has_active_moon_run(st: &HandState) -> bool {
    let mut scorers = 0u32;
    let mut total = 0u8;
    for s in 0..4 {
        if st.hand_points[s] > 0 {
            scorers += 1;
            total += st.hand_points[s];
        }
    }
    scorers <= 1 && (total >= 6 || st.hand_points.iter().all(|&p| p == 0))
}
fn build_determinized_state(view: &PlayerView, hands: [CardSet; 4]) -> HandState {
    let mut initial_hands = [CardSet::EMPTY; 4];
    for p in 0..4 {
        // Note: opponent passes are unobserved, so opponent `initial_hands` reflect post-pass cards;
        // for `view.seat` we preserve the exact pre-pass `view.initial_hand`.
        initial_hands[p] = hands[p].union(view.played_by[p]);
    }
    initial_hands[view.seat] = view.initial_hand;
    let mut passed = [CardSet::EMPTY; 4];
    let mut received = [CardSet::EMPTY; 4];
    passed[view.seat] = view.passed_out;
    received[view.seat] = view.received;
    if let Some(to) = view.passed_to {
        received[to] = view.passed_out;
    }
    if let Some(from) = view.received_from {
        passed[from] = view.received;
    }

    HandState {
        initial_hands,
        hands,
        pass_dir: view.pass_dir,
        passed,
        received,
        played: view.played,
        played_by: view.played_by,
        void_mask: view.void_mask,
        only_penalty_trick0: view.only_penalty_trick0,
        trick_idx: view.trick_idx,
        trick_leader: view.trick_leader,
        trick_cards: view.trick_cards,
        trick_len: view.trick_len,
        hearts_broken: view.hearts_broken,
        hand_points: view.hand_points,
        match_scores: view.match_scores,
        target_score: view.target_score,
        objective: view.objective,
        allow_moon_minus_26: view.allow_moon_minus_26,
        qs_breaks_hearts: view.qs_breaks_hearts,
        history: view.history,
        history_len: view.history_len,
    }
}
fn ensemble() -> [HeuristicBot; 4] {
    let weights = HeuristicWeights::gen8_champion();
    let mut w_sharp_def = weights.clone();
    w_sharp_def.moon_stop_pts_trigger = 13.0;
    w_sharp_def.moon_stop_early_hearts = 3.5;
    w_sharp_def.moon_def_kill_bonus *= 1.15;

    let mut w_aggro_spade = weights.clone();
    w_aggro_spade.lead_bleed_spades_bonus *= 1.25;
    w_aggro_spade.moon_shoot_threshold += 1.5;
    w_aggro_spade.follow_void_behind_risk *= 1.15;

    [
        HeuristicBot::new("opp-primary", weights),
        HeuristicBot::new("opp-sharp-def", w_sharp_def),
        HeuristicBot::new("opp-gen6", HeuristicWeights::gen6_champion()),
        HeuristicBot::new("opp-aggro-spade", w_aggro_spade),
    ]
}
fn relative<T: Copy>(x: [T; 4], p: usize) -> [T; 4] {
    std::array::from_fn(|j| x[(p + j) % 4])
}
fn row(
    st: &HandState,
    end: &HandState,
    net: &PlayNet,
    cache: &UtilityExpectationCache,
    family: u64,
    root: &str,
    branch: u8,
    bucket: &str,
) -> Option<Value> {
    let actor = st.current_player();
    let v = st.view_for(actor);
    let hold = v.pass_dir == PassDirection::Hold;
    let obs = CanonicalObs::from_player_view(
        &v,
        net.rules,
        hold || v.passed_out.len() == 3,
        hold || v.received.len() == 3,
    );
    let ctx = outcome_context_from_obs(&obs);
    ctx.deterministic_raw().is_none().then_some(())?;
    let mask = outcome_distribution(&[0.; 5], &[0.; 144], &ctx);
    let class_mask = [
        mask.normal_prob > 0.,
        mask.moon_prob[0] > 0.,
        mask.moon_prob[1] > 0.,
        mask.moon_prob[2] > 0.,
        mask.moon_prob[3] > 0.,
    ];
    let component_mask = mask.alpha.map(|a| a > 0.);
    let mut component_u = [[0.; 4]; 144];
    for w in 0..4 {
        for q in 0..4 {
            for k in 0..9 {
                let i = component_index(w, q, k);
                if component_mask[i] {
                    let (m, g) = cache.component_relative(ctx.bundled_b(w), q, k, actor);
                    assert!(m > 0.);
                    component_u[i] = g.map(|x| x / m);
                }
            }
        }
    }
    let queen = end
        .history
        .iter()
        .find(|t| t.cards.iter().any(|c| (1u64 << c.0) & QS_BIT != 0))
        .unwrap()
        .winner as usize;
    let mut hearts = end.hand_points;
    hearts[queen] -= 13;
    let target_u = relative(
        utility_u01(
            st.match_scores,
            end.hand_points,
            st.target_score,
            ModelRules::PlayOk75Wta,
        ),
        actor,
    );
    Some(
        json!({"family":family,"root":root,"branch":branch,"bucket":bucket,"actor":actor,"obs":obs.flat().as_slice(),"ctx_h":ctx.h,"ctx_th":ctx.table_hearts,"ctx_cw":ctx.candidate_w,"ctx_qc":ctx.queen_completed.map_or(-1,|s|s as i8),"ctx_qb":ctx.queen_bundled,"target_hearts":relative(hearts,actor),"target_queen":(queen+4-actor)%4,"target_u":target_u,"class_mask":class_mask,"component_mask":component_mask.as_slice(),"component_u":component_u.as_slice(),"moon_u":cache.moon_utilities_relative(actor),"reference_u":net.policy_value(&obs,cache,actor).value_rel,"scores":relative(st.match_scores,actor),"target_score":st.target_score}),
    )
}

fn family(id: u64, seed: u64, gm: &GrandmasterBot) -> Vec<Value> {
    let mut rng = SmallRng::seed_from_u64(splitmix64(seed ^ splitmix64(id)));
    let target: i16 = match rng.gen_range(0..20) {
        0 => 150,
        1..=3 => 100,
        _ => 75,
    };
    let lower = if rng.gen_bool(0.35) {
        target - 12
    } else if rng.gen_bool(0.15) {
        -26
    } else {
        0
    };
    let scores = std::array::from_fn(|_| rng.gen_range(lower..target));
    let dir = PassDirection::from_hand_index(id as usize);
    let mut st = HandState::new_with_objective(
        Deal::random(&mut rng).rotated(id as usize % 4),
        dir,
        scores,
        target as u16,
        MatchObjective::PlayOkSharedFirst,
        true,
    );
    if dir != PassDirection::Hold {
        st.apply_passes(std::array::from_fn(|p| gm.choose_pass_for(st.pass_view(p))));
    }
    let cache = UtilityExpectationCache::new(scores, target as u16, ModelRules::PlayOk75Wta);
    let bots = ensemble();
    let mut rows = vec![];
    let roots = [
        rng.gen_range(4..12),
        rng.gen_range(20..28),
        rng.gen_range(28..32),
    ];
    for ply in 0..=roots[2] {
        let focal = st.current_player();
        let view = st.view_for(focal);
        if roots.contains(&ply) {
            let world = gm
                .sample_worlds_for_view(&view, 1, &mut rng)
                .pop()
                .expect("no posterior world");
            let base = build_determinized_state(&view, world.hands);
            let root = format!("{id}/{ply}");
            let mix = rng.gen_range(0..4);
            for card in view.legal_moves().iter() {
                let mut sim = base;
                sim.play_card(card);
                let child = sim;
                let mut leaf = None;
                while !sim.is_finished() {
                    if leaf.is_none()
                        && sim.trick_len == 0
                        && (8..11).contains(&sim.trick_idx)
                        && !has_active_moon_run(&sim)
                        && sim.played.0 & POINTS_BITS != POINTS_BITS
                    {
                        leaf = Some(sim);
                    }
                    let p = sim.current_player();
                    let alert = p != focal && opp_moon_alert(&sim, p);
                    let index = (mix + p) % 4;
                    let pv = sim.view_for(p);
                    let action = if p == focal || (!alert && index % 2 == 0) {
                        gm.neural_play(&pv).unwrap()
                    } else {
                        bots[if alert { 1 } else { index }].choose_play(&pv)
                    };
                    sim.play_card(action);
                }
                let net = gm.play_net.as_ref().unwrap();
                if let Some(r) = row(&child, &sim, net, &cache, id, &root, card.0, "sibling") {
                    rows.push(r);
                }
                if let Some(leaf) = leaf {
                    if let Some(r) = row(&leaf, &sim, net, &cache, id, &root, card.0, "leaf") {
                        rows.push(r);
                    }
                }
                if ply < 28 && card == gm.neural_play(&view).unwrap() {
                    if let Some(r) = row(&base, &sim, net, &cache, id, &root, 255, "control") {
                        rows.push(r);
                    }
                }
            }
        }
        if ply < roots[2] {
            st.play_card(gm.choose_play(&view));
        }
    }
    rows
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Args::parse();
    let read = |name: &str| std::fs::read(a.models.join(name));
    let play = PlayNet::load(&read("play.ihbn")?)?;
    assert_eq!(play.rules as u32, 2);
    let gm = GrandmasterBot::with_search_weights(
        "gm",
        HeuristicWeights::gen8_champion(),
        SearchWeights::v4_champion(),
        PimcConfig::standard(),
    )
    .with_neural_models(
        Some(Arc::new(IhbnModel::load(&read("belief.ihbn")?)?)),
        Some(Arc::new(play)),
        Some(Arc::new(PassRankerNet::load(&read("pass.ihbn")?)?)),
    )
    .with_pass_rules(MatchObjective::PlayOkSharedFirst, true);
    let mut pool = rayon::ThreadPoolBuilder::new();
    if let Some(t) = a.threads {
        pool = pool.num_threads(t);
    }
    let pool = pool.build()?;
    let mut out = BufWriter::new(std::fs::File::create(a.output)?);
    let end = a
        .first_family
        .checked_add(a.families)
        .ok_or("family range overflow")?;
    eprintln!(
        "Standard GM prefix and passing, one posterior world per root, actor-visible ensemble through terminal (no DD cutoff), determined observations omitted. Split by family."
    );
    for start in (a.first_family..end).step_by(pool.current_num_threads()) {
        let batch = pool.install(|| {
            (start..end.min(start.saturating_add(pool.current_num_threads() as u64)))
                .into_par_iter()
                .map(|i| family(i, a.seed, &gm))
                .collect::<Vec<_>>()
        });
        for r in batch.into_iter().flatten() {
            serde_json::to_writer(&mut out, &r)?;
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serialized_matrix_and_labels_follow_actor_rotation() {
        let net = PlayNet::load(include_bytes!("../models/play.ihbn")).unwrap();
        let deal = Deal::random(&mut SmallRng::seed_from_u64(123));
        let scores = [-3, 48, 56, 66];
        for shift in 0..4 {
            let mut st = HandState::new_with_objective(
                deal.rotated(shift),
                PassDirection::Hold,
                relative(scores, (4 - shift) % 4),
                75,
                MatchObjective::PlayOkSharedFirst,
                true,
            );
            for _ in 0..19 {
                st.play_card(st.legal_moves_for_current().first().unwrap());
            }
            let mut end = st;
            while !end.is_finished() {
                end.play_card(end.legal_moves_for_current().first().unwrap());
            }
            let cache = UtilityExpectationCache::new(st.match_scores, 75, ModelRules::PlayOk75Wta);
            let r = row(&st, &end, &net, &cache, 0, "root", 255, "control").unwrap();
            let actor = st.current_player();
            let obs = CanonicalObs::from_player_view(&st.view_for(actor), net.rules, true, true);
            let logits = net.play_logits(&obs).1;
            let softmax = |xs: &[f32], mask: &Value| {
                let mx = xs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask[*i] == true)
                    .map(|(_, x)| *x)
                    .fold(f32::NEG_INFINITY, f32::max);
                let v: Vec<_> = xs
                    .iter()
                    .enumerate()
                    .map(|(i, x)| if mask[i] == true { (x - mx).exp() } else { 0. })
                    .collect();
                let sum: f32 = v.iter().sum();
                v.into_iter().map(|x| x / sum).collect::<Vec<_>>()
            };
            let c = softmax(&logits[..5], &r["class_mask"]);
            let a = softmax(&logits[5..], &r["component_mask"]);
            let mut raw: [u8; 4] = serde_json::from_value(r["target_hearts"].clone()).unwrap();
            assert_eq!(raw.iter().sum::<u8>(), 13);
            raw[r["target_queen"].as_u64().unwrap() as usize] += 13;
            assert_eq!(raw, relative(end.hand_points, actor));
            assert_eq!(r["scores"], json!(relative(st.match_scores, actor)));
            for j in 0..4 {
                let mut u = 0.;
                for i in 0..144 {
                    u += c[0] * a[i] * r["component_u"][i][j].as_f64().unwrap() as f32;
                }
                for s in 0..4 {
                    u += c[s + 1] * r["moon_u"][s][j].as_f64().unwrap() as f32;
                }
                assert!((u - r["reference_u"][j].as_f64().unwrap() as f32).abs() < 1e-5);
            }
        }
    }
}
