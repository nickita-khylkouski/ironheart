//! Independent support witness. Run from the crate root.
use ironheart::{
    bots::nnue::*,
    core::*,
    ml::{CanonicalObs, obs::ModelRules},
    search::{EndgameSolver, EndgameState},
};
fn cards(s: &str) -> Vec<Card> {
    s.split_whitespace()
        .map(|x| Card::parse(x).unwrap())
        .collect()
}
fn sweeps(v: &PlayerView) -> bool {
    let others = CardSet::FULL.difference(v.played.union(v.hand));
    v.trick_len == 0
        && v.trick_leader == v.seat
        && v.hand.iter().all(|c| {
            others
                .iter()
                .all(|d| d.suit() != c.suit() || d.rank_u8() < c.rank_u8())
        })
}
fn main() {
    // Each row lists seat order, regardless of the leader.
    let rows = [
        "2C 3C 4C AC",
        "2S QS 3S KS",
        "3H TH 4H 2H",
        "7H 5H 9H 6H",
        "2D 3D AD 8H",
        "5C 6C KC 7C",
        "4S 5S JS 6S",
        "QC 8C 9C TC",
        "AS 4D 9D 7S",
        "JH 5D TD JC",
        "QH 6D JD 8S",
        "KH 7D QD 9S",
        "AH 8D KD TS",
    ]
    .map(cards);
    let mut hands = [CardSet::EMPTY; 4];
    for row in &rows {
        for p in 0..4 {
            hands[p].insert(row[p]);
        }
    }
    assert!(hands.iter().all(|h| h.len() == 13));
    assert_eq!(
        hands.iter().fold(CardSet::EMPTY, |a, b| a.union(*b)),
        CardSet::FULL
    );
    let scores = [55, 54, 60, 65];
    let make_hand = |hands: [CardSet; 4], idx, score| {
        let dir = PassDirection::from_hand_index(idx);
        let mut initial = hands;
        let mut passes = [[Card::parse("2C").unwrap(); 3]; 4];
        for p in 0..4 {
            if let Some(to) = dir.recipient(p) {
                passes[p] = hands[to]
                    .iter()
                    .take(3)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap();
                for c in passes[p] {
                    initial[to].remove(c);
                    initial[p].insert(c);
                }
            }
        }
        let mut st = HandState::new_with_objective(
            Deal { hands: initial },
            dir,
            score,
            75,
            MatchObjective::PlayOkSharedFirst,
            true,
        );
        st.apply_passes(passes);
        assert_eq!(st.hands, hands);
        st
    };
    let mut running = [0; 4];
    // Relabel the entire witness to give each seat its required 13s and 5s.
    for (idx, (queen, five)) in [
        (0, 2),
        (0, 2),
        (1, 2),
        (1, 2),
        (2, 3),
        (2, 3),
        (3, 2),
        (3, 2),
        (3, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut seats = [0; 4];
        seats[queen] = 3;
        seats[five] = 2;
        for (original, p) in (0..4).filter(|&p| p != queen && p != five).enumerate() {
            seats[p] = original;
        }
        let mut prior = make_hand(seats.map(|p| hands[p]), idx, running);
        for row in &rows {
            for _ in 0..4 {
                let c = row[seats[prior.current_player()]];
                assert!(prior.legal_moves_for_current().contains(c));
                prior.play_card(c);
            }
        }
        for p in 0..4 {
            running[p] += prior.hand_points[p] as i16;
            assert!(running[p] < 75);
        }
    }
    assert_eq!(running, scores);
    let mut st = make_hand(hands, 9, scores);
    for row in &rows[..8] {
        for _ in 0..4 {
            let c = row[st.current_player()];
            assert!(st.legal_moves_for_current().contains(c));
            st.play_card(c);
        }
    }
    assert_eq!(
        (st.trick_idx, st.current_player(), st.hand_points),
        (8, 0, [0, 4, 5, 13])
    );
    let v = st.view_for(0);
    assert!(sweeps(&v));
    let net = PlayNet::load(include_bytes!("../models/play.ihbn")).unwrap();
    let obs = CanonicalObs::from_player_view(&v, net.rules, true, true);
    let ctx = outcome_context_from_obs(&obs);
    assert!(ctx.deterministic_raw().is_none());
    let cache = UtilityExpectationCache::new(scores, 75, ModelRules::PlayOk75Wta);
    let eval = |l| compose_value(&[0.; 5], &l, &ctx, &cache, 0)[0];
    let mask = outcome_distribution(&[0.; 5], &[0.; 144], &ctx);
    assert_eq!(mask.moon_prob, [0.; 4]);
    let mut vertices = vec![];
    for i in 0..144 {
        if mask.alpha[i] > 0. {
            let mut l = [-200.; 144];
            l[i] = 200.;
            vertices.push(eval(l));
        }
    }
    vertices.sort_by(f32::total_cmp);
    assert!((vertices[0] - 0.6227).abs() < 1e-5);
    let (_, l) = net.play_logits(&obs);
    let native = compose_value(
        l[..5].try_into().unwrap(),
        l[5..].try_into().unwrap(),
        &ctx,
        &cache,
        0,
    );
    let eg = EndgameState::from_determinized(&v, st.hands);
    let dd = EndgameSolver::new()
        .solve_value_fast(&eg, 1_000_000)
        .unwrap();
    assert_eq!(dd[0], 0.);
    println!(
        "vertices {vertices:?}, neutral {}, native {:?} {native:?}, DD {dd:?}",
        eval([0.; 144]),
        net.rules
    );
    for row in &rows[8..] {
        for _ in 0..4 {
            let c = row[st.current_player()];
            assert!(st.legal_moves_for_current().contains(c));
            st.play_card(c);
        }
    }
    assert_eq!(st.hand_points, [4, 4, 5, 13]);
}
