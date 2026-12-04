//! Node-budget probe, independent of model fitting and arena holdouts.
use ironheart::{core::*, search::{EndgameSolver, EndgameState}};
use rand::{Rng, SeedableRng, rngs::SmallRng};
use serde_json::json;
use std::time::Instant;
fn main() {
    let mut rows = Vec::new();
    for id in 0..32 {
        let mut rng = SmallRng::seed_from_u64(8_002_701 + id);
        let scores = std::array::from_fn(|_| rng.gen_range(30..75));
        let mut st = HandState::new_with_objective(Deal::random(&mut rng), PassDirection::Hold,
            scores, 75, MatchObjective::PlayOkSharedFirst, true);
        let prefix = 4 * (7 + id as usize % 4);
        for _ in 0..prefix {
            let legal = st.legal_moves_for_current().to_vec();
            st.play_card(legal[rng.gen_range(0..legal.len())]);
        }
        let view = st.view_for(st.current_player());
        let ending = EndgameState::from_determinized(&view, st.hands);
        let mut solver = EndgameSolver::with_node_limit(400_000);
        let start = Instant::now();
        let (values, complete) = solver.solve_root_checked(&ending);
        rows.push(json!({"id":id,"hands":st.hands.map(|h|h.0),"played":st.played.0,
            "points":st.hand_points,"scores":scores,"leader":st.trick_leader,
            "trick_idx":st.trick_idx,"nodes":solver.node_count,"complete":complete,
            "elapsed_ns":start.elapsed().as_nanos() as u64,
            "values":values.into_iter().map(|(c,v)|(c.0,v)).collect::<Vec<_>>()}));
    }
    println!("{}",serde_json::to_string_pretty(&json!({"node_limit":400000,"deadline":null,
        "seed_base":8002701,"rows":rows})).unwrap());
}
