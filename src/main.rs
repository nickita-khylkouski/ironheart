use ironheart::bots::{GreedyBot, RandomBot};
use ironheart::core::{play_match, Bot, Deal, DEFAULT_TARGET_SCORE};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::time::Instant;

fn main() {
    let mut rng = SmallRng::seed_from_u64(42);
    let greedy = GreedyBot;
    let r1 = RandomBot::new(1);
    let r2 = RandomBot::new(2);
    let r3 = RandomBot::new(3);
    let bots: [&dyn Bot; 4] = [&greedy, &r1, &r2, &r3];

    let n_matches = 2000;
    let mut wins = [0u32; 4];
    let mut total_hands = 0usize;
    let start = Instant::now();
    let deals: Vec<Deal> = (0..16).map(|_| Deal::random(&mut rng)).collect();

    for _ in 0..n_matches {
        let out = play_match(bots, DEFAULT_TARGET_SCORE, &deals[..0], 0, &mut rng);
        wins[out.winner] += 1;
        total_hands += out.hands_played;
    }
    let dt = start.elapsed().as_secs_f64();
    println!(
        "IronHeart bootstrap sanity: {} matches ({} hands) in {:.3}s ({:.0} hands/sec)",
        n_matches,
        total_hands,
        dt,
        total_hands as f64 / dt
    );
    println!("Wins [Greedy, R1, R2, R3]: {:?}", wins);
}
