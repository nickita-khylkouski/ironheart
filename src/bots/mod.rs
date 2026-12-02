pub mod baselines;
pub mod heuristic;

pub use baselines::{GreedyBot, RandomBot};
pub use heuristic::{HeuristicBot, HeuristicWeights, PlayMode};
