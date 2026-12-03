//! Seeded legal hold deals. Compare every root outcome before and after a C/D-equivalent solve.
use ironheart::{
    core::*,
    search::endgame::{EndgameSolver, EndgameState},
};

fn cards(list: &str) -> impl Iterator<Item = Card> + '_ {
    list.split_whitespace().map(|c| Card::parse(c).unwrap())
}

fn main() {
    let deal = Deal {
        hands: [
            "2C 5C QC 2D 5D AD 6S 9S 2H 5H 7H TH QH",
            "7C 8D JD KD 2S 3S 5S 7S 8S JS QS AS 8H",
            "3C 6C TC JC 3D 7D TD QD 4S KS JH KH AH",
            "4C 8C 9C KC AC 4D 6D 9D TS 3H 4H 6H 9H",
        ]
        .map(|list| {
            let mut h = CardSet::EMPTY;
            for c in cards(list) {
                h.insert(c);
            }
            h
        }),
    };
    let mut reference = None;
    for rotation in 0..4 {
        let mut scores = [56, 50, 68, 74];
        scores.rotate_right(rotation);
        let mut hand = HandState::new(deal.rotated(rotation), PassDirection::Hold, scores, 75);
        hand.objective = MatchObjective::PlayOkSharedFirst;
        hand.allow_moon_minus_26 = true;
        hand.qs_breaks_hearts = true;
        for c in cards(
            "2C 7C 6C 8C 6D 5D JD 3D 3S 4S TS 6S 9D AD KD 7D 9S 7S KS 3H 3C 9C 5C 2S AC QC 8S JC 4D 2D 8D QD AH 6H 2H 8H JH 9H 7H AS",
        ) {
            assert!(hand.legal_moves_for_current().contains(c));
            hand.play_card(c);
        }
        let st = EndgameState::from_determinized(&hand.view_for(hand.current_player()), hand.hands);
        let mut swapped = st;
        for h in &mut swapped.hands {
            let mask = (1 << 13) - 1;
            h.0 = (h.0 & !(mask | mask << 13)) | ((h.0 & mask) << 13) | ((h.0 >> 13) & mask);
        }
        let (cold, exact) = EndgameSolver::new().solve_root_checked(&st);
        let mut solver = EndgameSolver::new();
        let (swapped_values, complete) = solver.solve_root_checked(&swapped);
        assert!(complete);
        let (warm, exact2) = solver.solve_root_checked(&st);
        assert!(exact && exact2);
        let legal = hand.legal_moves_for_current();
        let cold_actions = EndgameSolver::new()
            .solve_root_for_moves(&st, legal)
            .unwrap();
        let mut action_solver = EndgameSolver::new();
        action_solver
            .solve_root_for_moves(&swapped, CardSet::FULL)
            .unwrap();
        let warm_actions = action_solver.solve_root_for_moves(&st, legal).unwrap();
        let mut normalized = Vec::new();
        for (c, mut v) in cold {
            assert_eq!(cold_actions[c.index()], v[st.current_player()]);
            assert_eq!(warm_actions[c.index()], cold_actions[c.index()]);
            let w = warm.iter().find(|(a, _)| *a == c).unwrap().1;
            assert_eq!(v, w, "rotation {rotation}, card {c}");
            let mapped = Card(match c.0 {
                0..=12 => c.0 + 13,
                13..=25 => c.0 - 13,
                n => n,
            });
            assert_eq!(
                v,
                swapped_values.iter().find(|(a, _)| *a == mapped).unwrap().1
            );
            v.rotate_left(rotation);
            normalized.push((c.0, v));
        }
        normalized.sort_by_key(|x| x.0);
        assert_eq!(reference.get_or_insert(normalized.clone()), &normalized);
    }
}
