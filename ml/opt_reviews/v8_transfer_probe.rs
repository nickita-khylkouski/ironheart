// Read one deal per line: four hand bitsets, direction, target, four start scores.
// Replay exported ranker/policy actions. Emit JSON arrays for independent Python replay.
use ironheart::bots::HeuristicWeights;
use ironheart::bots::nnue::{PassRankerNet, PlayNet, UtilityExpectationCache};
use ironheart::core::*;
use ironheart::ml::{CanonicalObs, IhbnModel, ModelRules};
use ironheart::search::{GrandmasterBot, PimcConfig, SearchWeights};
use std::{io::{self, BufRead}, sync::Arc};

fn main() {
    let read = |path| std::fs::read(path).unwrap();
    let rules = ModelRules::PlayOk75Wta;
    let pass = PassRankerNet::load(&read("models_v7/pass_latest.ihbn")).unwrap();
    let candidate = Arc::new(PlayNet::load(&read("models_v7/play_best.ihbn")).unwrap());
    let anchor = Arc::new(PlayNet::load(&read("models/play.ihbn")).unwrap());
    let belief = Arc::new(IhbnModel::load(&read("models/belief.ihbn")).unwrap());
    let passers: Vec<_> = ["models/pass.ihbn", "models_v7/pass_latest.ihbn"].iter().map(|&path| {
        GrandmasterBot::with_search_weights("pass probe", HeuristicWeights::gen8_champion(),
            SearchWeights::v4_champion(), PimcConfig::standard())
            .with_play_net(anchor.clone()).with_belief_net(belief.clone())
            .with_pass_net(Arc::new(PassRankerNet::load(&read(path)).unwrap()))
    }).collect();
    let mut bots = Vec::new();
    for net in [&anchor, &candidate] {
        for mode in 0..3 { // all components, policy paths only, value path only
            let mut cfg = PimcConfig::standard();
            if mode == 1 { cfg.neural_value_leaf_trick = None; }
            if mode == 2 {
                cfg.neural_prior_blend = 0.;
                cfg.neural_rollout_policy = false;
                cfg.neural_opp_rollout = false;
            }
            bots.push(GrandmasterBot::with_search_weights("probe", HeuristicWeights::gen8_champion(),
                SearchWeights::v4_champion(), cfg).with_play_net(net.clone()).with_belief_net(belief.clone()));
        }
    }
    for line in io::stdin().lock().lines() {
        let v: Vec<u64> = line.unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let hands = std::array::from_fn(|s| CardSet(v[s]));
        let dir = PassDirection::from_hand_index(v[4] as usize);
        let target = v[5] as u16;
        let scores = std::array::from_fn(|s| v[6+s] as i16);
        let cache = UtilityExpectationCache::new(scores, target, rules);
        let mut state = HandState::new_with_objective(Deal {hands}, dir, scores, target, rules.objective(), true);
        if dir != PassDirection::Hold {
            let moves = std::array::from_fn(|seat| {
                let obs = CanonicalObs::from_pass_hand(seat, hands[seat], dir, scores, target, rules);
                let ranked = pass.score_all(&obs);
                let mut idx = vec![];
                obs.sparse_indices_pass(&mut idx);
                let chosen: Vec<_> = passers.iter().map(|b| {
                    let mut cards = b.choose_pass_for(state.pass_view(seat)).map(|c| c.0);
                    cards.sort_unstable();
                    cards
                }).collect();
                println!("[{:?},{:?},{:?},{:?}]", idx, ranked.scores, ranked.best_cards, chosen);
                ranked.best_cards.map(Card)
            });
            state.apply_passes(moves);
        }
        for ply in 0..52 {
            let view = state.view_for(state.current_player());
            let obs = CanonicalObs::from_player_view(&view, rules, true, true);
            let mut idx = vec![];
            obs.sparse_indices_play(&mut idx);
            let out = candidate.policy_value(&obs, &cache, view.seat);
            let action = candidate.policy_only(&obs).best_card.unwrap();
            let search: Vec<_> = if [9, 17].contains(&ply) && view.legal_moves().len() > 1 {
                bots.iter().map(|b| b.explain_play(&view)[0].card.0).collect()
            } else { vec![] };
            println!("[{},{},{:?},{:?},{:?},{:?},{},{:?}]", view.seat, view.hearts_broken,
                idx, out.policy_logits, out.value_logits, out.value_rel, action, search);
            state.play_card(Card(action as u8));
        }
        let u = hand_outcome_utility_with_rules(scores, state.hand_points, target, rules.objective(), true);
        println!("[{:?},{:?}]",state.hand_points,u);
    }
}
