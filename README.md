# IronHeart

IronHeart plays Hearts, a four-player card game. Its peak PlayOK rating of **2,632** placed it **4th among 5,866 players** in the December sample.

[Play in the terminal](#play-in-the-terminal) · [Chrome extension](extension/) · [Training code](ml/gpu_train.py) · [Experiment log](docs/EXPERIMENT_LOG.md)

![The ten and six of spades are on the table. IronHeart chooses the eight from four options in 175 milliseconds.](docs/images/eight-of-spades.png)

In Hearts, you usually want to avoid taking the pile. The eight is the highest card IronHeart can play here without beating the ten. That saves the seven for later.

## Play in the terminal

With [Rust](https://rustup.rs/) installed, run these commands to play against three bots. Type `hint` to see what IronHeart would play.

```sh
git clone https://github.com/nickita-khylkouski/ironheart.git
cd ironheart
cargo run --release -- play --bot gm-fast --advisor gm --seed 42
```

## How it learns

During a game, IronHeart sees its own hand and the cards played so far. It [estimates who holds the remaining cards](src/search/neural_belief.rs) and [plays out possible moves](src/search/pimc.rs).

During training, a [second model](ml/gpu_models.py) can see all four hands. It estimates how likely the bot is to win, so a surprise win earns more credit than an easy one. The simulator played **1.28 billion cards in under two hours** across the [v7](docs/experiments/v7_train_summary.json) and [v8](docs/experiments/v8_train_summary.json) training runs.

## PlayOK results

In PlayOK Hearts, only first place gains rating. If a safe move guarantees second, the bot will risk finishing last for a chance to win.

![Distribution of peak PlayOK ratings. IronHeart sits at 2,632 on the far right, with three accounts above it.](docs/images/playok-ratings.png)

Each dot represents one account’s highest observed rating from December 4–30, 2026. The sample includes players from recorded PlayOK games.

## Technical reference

<details>
<summary>Terminal commands, benchmarks and Chrome setup</summary>

### 1. Play with hints on every turn

```sh
cargo run --release -- play --bot gm --advisor gm-deep --explain
```

### 2. Live CardGames.io Advisor

Use IronHeart side-by-side while playing on [cardgames.io/hearts](https://cardgames.io/hearts/):

```bash
./target/release/ironheart advise --bot gm-deep
```

Enter current match scores (`0 0 0 0`), pass direction (`L`/`R`/`A`/`H`), and your 13-card hand (e.g. `QS KS 4S 2S AH KH 8H 3H AD KD 6D AC 2C`) to get ranked pass and play EV recommendations in real time.

### 3. Run Duplicate-Deal Benchmarks

```bash
# 4,000 matches (1,000 duplicate sets) of Gen 7 Champion vs 3x Greedy
./target/release/ironheart arena --challenger heuristic --defender greedy --sets 1000 --seed 990101

# Compare Grandmaster v4 against Gen 7 Champion (with single-hand breakdown)
./target/release/ironheart arena --challenger gm --defender gen7 --sets 250 --single-hand --seed 990112
```

Available bots: `random`, `greedy`, `gen1`, `gen2`, `gen5`, `gen6`, `gen7` / `heuristic` (`Gen 7 Champion` default), `gm-fast`, `gm`, `gm-deep`.

### 4. Forensics, Utility Calibration & Self-Play Evolution

```bash
# Move-by-move & pass-by-pass EV-regret forensics (student vs teacher)
./target/release/ironheart diff --student gen7 --teacher gm --opponents gen7 --matches 120

# Deep blunder & mirror diagnostics (Q♠ rates, moons, bust-helps, worst hands)
./target/release/ironheart analyze --bot gen7 --opponents gen7 --matches 3000

# Recalibrate the 4D Markov DP match-win utility table from self-play hands
./target/release/ironheart calibrate-utility --bot gen7 --hands 500000 --out src/core/utility_table.bin

# Evolve heuristic weights (Mirrored sep-CMA-ES) or search belief weights
./target/release/ironheart tune --mode cma --iters 60 --sets 250 --confirm-sets 1000 --out-weights weights/custom.json
./target/release/ironheart tune --mode search --iters 30 --sets 60 --out-weights weights/search_custom.json

# Measure raw bitboard simulation throughput across all CPU cores
./target/release/ironheart bench --hands 200000 --bot gen7
```

### 5. Chrome Extension for CardGames.io Hearts (Standalone WASM + Auto-Play)

Play or get live EV highlights directly on [cardgames.io/hearts](https://cardgames.io/hearts/) with **zero external program required** — the entire IronHeart v4 Rust engine compiles to a single **WebAssembly binary** ([`extension/wasm/ironheart.wasm`](extension/wasm/ironheart.wasm)):

1. Open `chrome://extensions/` and enable **Developer mode**.
2. Click **Load unpacked** and select [`extension/`](extension/).
3. Visit **[https://cardgames.io/hearts/](https://cardgames.io/hearts/)** — use **Advisor Mode** (card glow + EV rankings) or toggle **Auto-Play** / **Auto-Deal** across all 4 tiers (`Gen 7`, `gm-fast`, `gm`, `gm-deep`).

For optional multi-core native acceleration on `gm-deep`:

```bash
./target/release/ironheart serve --port 7878
# Then switch Engine → Local Native (:7878) in the extension HUD
```

</details>

<details>
<summary>Engine architecture and original v4 benchmarks</summary>

These benchmarks cover the earlier v4 engine. The [experiment log](docs/EXPERIMENT_LOG.md) describes the later PlayOK setup with v6 play, v7 belief and v5 pass models.

IronHeart v4 combines zero-allocation 64-bit bitboard simulation (**~215k–294k hands/sec**, ~2.8M+ tricks/sec), an **80-parameter `Gen 7 Champion`** heuristic evolved across 1.08M+ distributed Mirrored sep-CMA-ES self-play matches, an exact **4D Markov DP Match-Win Utility Table** calibrated on 500,000 self-play hands, a tuned **21-parameter Posterior Bitboard Metropolis-Hastings PIMC** engine (`SearchWeights::v4_champion()`), a 3-Stage CRN Paired-Racing MC-Passer with 1/3 stratified Q♠ placement, and an **exact 7-trick Double-Dummy $\text{Max}^n$ endgame solver** with canonical rank-squashed transposition table and zero-point early cutoff.

On unseen-seed 100-point duplicate-deal matches:
- Against 3× `Greedy`: **`gm-deep` v4 wins 80.33% (+435.3 Elo)** (avg score **46.09 vs 83.44**, Q♠ **0.174 vs 0.275**).
- Against 3× **`Gen 6 Champion`** (our previous zero-search champion): **`gm-deep` v4 wins 57.67% (+244.5 Elo)** (up **+51.3 Elo** over `gm-deep` v3's 50.33%), **`gm` v4 wins 54.60% (+222.9 Elo)** (up **+41.1 Elo** over v3), and **`gm-fast` v4 wins 48.50% (+180.4 Elo)** (up **+57.5 Elo** over v3).
- Against 3× **`Gen 7 Champion`** (our new default zero-search champion, which beats `Gen 6` by **+28.1 Elo** over 40,000 unseen matches and **−0.429 pts/hand** across 80,000 duplicate hands): **`gm-fast` v4 wins 48.55% (+180.8 Elo)**, **`gm` v4 wins 52.50% (+208.2 Elo)**, and **`gm-deep` v4 wins 53.67% (+216.4 Elo)**.

---

## Highlights

- **Zero Neural Networks**: Pure Rust 64-bit bitboards, domain-engineered Hearts features, exact Bayesian posterior sampling, empirical Markov DP match equity, and exact alpha-beta $\text{Max}^n$ endgame search.
- **Exact CardGames.io Rules**:
  - 4 players, 100-point match target; lowest score wins; ties for lowest score at $\ge 100$ continue until a unique minimum exists.
  - 3-card passing cycle: **Left → Right → Across → Hold** (repeats every 4 hands).
  - **2♣ forced lead** on Trick 0; no Hearts or Q♠ allowed on Trick 0 unless holding only penalty cards.
  - **Q♠ may be played or led on any trick > 0 and does NOT break Hearts** (only a played Heart breaks Hearts).
  - **Shoot the Moon**: taking all 26 penalty points gives the shooter `0` and all 3 opponents `+26`.
- **Exact 4D Markov DP Match-Win Utility (`utility_table.bin`)**: Every heuristic play/pass decision, PIMC rollout, MC-Passer world, and exact endgame node optimizes true nonlinear **100-point match win probability** (`hand_outcome_utility`) from a 4D value-iteration table (107,520 bytes, symmetry-reduced 5-point buckets with multilinear interpolation) calibrated on **500,000 `Gen 7 Champion` self-play hands** (123 empirical joint outcomes, 4.60% moon rate).
- **Exact Posterior MH-PIMC + 7-Trick Double-Dummy Endgame (`GrandmasterBot v4`)**:
  - Constraint-propagated O(52) bitboard Metropolis-Hastings world sampler with **21 tuned `SearchWeights`** (`mh_steps=32`, `prior_blend=0.20`, `dd_uncertain_blend=1.0`, play clues ×1.45, pass clues ×0.80).
  - Heterogeneous CRN-safe 4-bot opponent rollout ensemble with direct `&HandState` rollouts, zero-point early exit, and **2-trick exact DD leaf cutoff**.
  - 3-Stage CRN Paired Racing (Successive Halving) at both PIMC play root and Diverse-Archetype MC-Passer (with exact 1/3 stratified Q♠ placement).
  - Canonical rank-squashed transposition table (`EndgameSolver`) with world deduplication, moon-killer pruning, and strategy-fusion rollout blending up to **7 tricks (28 cards)** deep.
- **Move-Regret Forensics (`ironheart diff`)**: Compares any student vs teacher move-by-move and pass-by-pass across 8 game phases (`Pass-Left/Right/Across`, `Lead-Early/Late`, `Follow-2nd3rd/4th`, `Slough`) to pinpoint exact EV-regret leaks.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        IronHeart v4 Engine (15,757 LOC)                     │
├─────────────────────────────┬───────────────────────────────────────────────┤
│  src/core/                  │  64-bit CardSet bitboards, zero-alloc         │
│  card, rules, game,         │  legal_moves & resolve_trick, exact           │
│  belief, utility,           │  CardGames.io rules, PlayClues, 4D Markov DP  │
│  utility_table.bin          │  match-win table (500k-hand calibrated)       │
├─────────────────────────────┼───────────────────────────────────────────────┤
│  src/bots/heuristic.rs      │  Gen 7 Champion (80 params, zero search):     │
│                             │  • Guard-aware Spade Bleed & Void-Flush Duck  │
│                             │  • Non-leader Threat Penalty & Leader Attack  │
│                             │  • Dynamic Moon Shot & Sharp Moon Defense     │
│                             │  • Match-score Endgame Bust-Guard             │
├─────────────────────────────┼───────────────────────────────────────────────┤
│  src/search/                │  GrandmasterBot v4 (gm-fast / gm / gm-deep)   │
│  sampler, pimc, endgame     │  • 21-param Posterior Bitboard MH-Sampler     │
│                             │  • 3-Stage CRN Racing Archetype MC-Passer     │
│                             │  • Heterogeneous Ensemble Rollouts + 2t DD    │
│                             │  • Exact 5–7 Trick Double-Dummy Max^n Solver  │
│                             │    with Canonical Rank-Squashed TT            │
├─────────────────────────────┼───────────────────────────────────────────────┤
│  src/arena/ & src/tuner/    │  Duplicate-deal 4-rotation Rayon Arena,       │
│                             │  Move-Regret Forensics (`diff`), Blunder      │
│                             │  Diagnostics, Mirrored sep-CMA-ES + Pattern   │
│                             │  Polish + SearchWeights Co-Evolution          │
└─────────────────────────────┴───────────────────────────────────────────────┘
```

### Search Tier Specifications (v4)

| Tier | Play Worlds | Endgame Worlds | Exact DD Depth | DD Node Limit | MC-Passer (Top-K × Worlds) | Parallel Worlds | Typical Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic` (`Gen 7`) | — | — | — | — | Heuristic pass | No | **~3–5 µs/hand** |
| `gm-fast` v4 | 20 | 20 | **5 tricks** (20c) | 120,000 | 8 × 40w (3-stage CRN) | No | ~3 ms/move |
| `gm` v4 | 48 | 40 | **6 tricks** (24c) | 400,000 | 10 × 80w (3-stage CRN) | No | ~15 ms/move |
| `gm-deep` v4 | 112 | 64 | **7 tricks** (28c) | 900,000 | 12 × 140w (3-stage CRN) | **Yes (Rayon)** | ~60–180 ms/move |

---

## Verified Unseen-Seed Benchmarks

All match benchmarks use **4-seat rotated duplicate deals** (each set pre-generates 24 deals deterministically and plays all 4 seat rotations at seat 0 vs 3 copies of the defender to 100 points). Elo delta is computed against the 25% 4-player baseline: $\Delta\text{Elo} = 400 \log_{10}\!\left(\frac{3p}{1-p}\right)$. Every v4 result JSON is saved in [`results/`](results/).

### 1. Evolution & Search Scaling vs 3× `Greedy` (100-pt Matches)

| Engine / Tier | Matches | Win Rate (95% CI) | Elo vs Greedy | Avg Final Score | Avg Pts/Hand | Q♠ Rate | Moons / 1k |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy` vs 3× `Random` | 10,000 | 92.87% | +636.8 (vs Random) | — | 2.27 vs 8.18 | — | — |
| `Gen 1` (Handcrafted) | 10,000 | 56.62% | +237.1 | 53.57 vs 80.00 | 5.03 vs 7.53 | 0.184 | 17.39 |
| `Gen 2` (Coord Search) | 10,000 | 59.16% | +255.2 | — | 4.93 vs 7.63 | 0.188 | 19.54 |
| `Gen 5` (74-param) | 10,000 | 65.95% | +305.7 | — | 4.74 vs 7.99 | — | — |
| `Gen 6 Champion` | 20,000 | 69.08% *(68.45–69.70%)* | +330.5 | 46.79 vs 81.74 | 4.632 vs 8.093 | 0.195 | 41.87 |
| **`Gen 7 Champion`** *(default)* | **20,000** | **68.34%** *(67.70–68.97%)* | **+324.5** | **46.19 vs 81.38** | **4.494 vs 7.918** | **0.174** | 29.03 |
| **`gm-fast` v4** | 2,000 | **74.65%** *(72.87–76.43%)* | **+378.5** *(+33.4 vs v3)* | 48.49 vs 82.80 | 4.705 vs 8.034 | 0.187 | 34.69 |
| **`gm` v4** | 1,000 | **76.80%** *(74.15–79.45%)* | **+398.8** | 46.85 vs 83.01 | 4.580 vs 8.116 | 0.177 | **35.39** |
| **`gm-deep` v4** | 300 | **80.33%** *(76.04–84.63%)* | **+435.3** *(All-time record)* | **46.09 vs 83.44** | **4.469 vs 8.090** | **0.174** | 33.61 |

> *Note on `Gen 7` vs `Greedy`:* `Gen 7` was evolved specifically against strong Grandmaster-class tables (`Gen 6` + self-play), trading speculative moon-farming against naive `Greedy` for dramatically tighter Q♠ defense (`0.174` vs `0.195`), lower points/hand (`4.494` vs `4.632`), and **+28.1 to +30.9 Elo** dominance directly over `Gen 6`.

### 2. Head-to-Head Self-Play & Search Scaling (v4 vs Previous Generations)

| Challenger | Defender (×3) | Matches | Win Rate (95% CI) | Elo Delta | v3 → v4 Gain | Avg Final Score | Q♠ Rate | Moons / 1k |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gen 7 Champion`** | `Gen 1` | 20,000 | 36.72% *(36.11–37.33%)* | **+96.3** | +22.7 vs Gen 6 | 68.37 vs 77.98 | 0.227 | 10.85 vs 3.65 |
| **`Gen 7 Champion`** | `Gen 2` | 20,000 | 36.52% *(35.91–37.14%)* | **+94.8** | +10.1 vs Gen 6 | 68.20 vs 78.10 | 0.225 | 12.15 vs 4.28 |
| **`Gen 7 Champion`** | `Gen 5` | 20,000 | 29.68% *(29.13–30.22%)* | **+41.0** | +22.9 vs Gen 6 | 71.50 vs 77.01 | 0.233 | 13.23 vs 12.99 |
| **`Gen 7 Champion`** | `Gen 6 Champion` | 40,000 | **28.15%** *(27.78–28.52%)* | **+28.1** *(>16σ)* | New zero-search peak | 72.19 vs 76.65 | 0.237 | 12.62 vs 14.31 |
| **`gm-fast` v4** | `Gen 6 Champion` | 2,000 | **48.50%** *(46.25–50.75%)* | **+180.4** | **+57.5 Elo** | 66.52 vs 81.28 | 0.231 | 26.58 vs 13.97 |
| **`gm` v4** | `Gen 6 Champion` | 1,000 | **54.60%** *(51.60–57.60%)* | **+222.9** | **+41.1 Elo** | 64.37 vs 82.28 | 0.215 | 25.65 vs 15.04 |
| **`gm-deep` v4** | `Gen 6 Champion` | 300 | **57.67%** *(52.33–63.01%)* | **+244.5** | **+51.3 Elo** | **61.96 vs 81.76** | **0.213** | 25.55 vs 13.52 |
| **`gm-fast` v4** | `Gen 7 Champion` | 2,000 | **48.55%** *(46.54–50.56%)* | **+180.8** | — | 68.24 vs 81.53 | 0.239 | 27.31 vs 12.77 |
| **`gm` v4** | `Gen 7 Champion` | 1,000 | **52.50%** *(49.44–55.56%)* | **+208.2** | — | 65.11 vs 81.56 | 0.228 | 28.08 vs 13.01 |
| **`gm-deep` v4** | `Gen 7 Champion` | 300 | **53.67%** *(48.43–58.90%)* | **+216.4** | — | 65.31 vs 81.39 | 0.232 | **28.56 vs 12.69** |
| **`gm` v4** | `Gen 5` | 400 | 55.00% *(50.43–59.57%)* | **+225.7** | — | 64.91 vs 82.36 | 0.231 | 31.63 vs 11.65 |
| **`gm` v4** | `Gen 2` | 400 | 53.75% *(49.38–58.12%)* | **+217.0** | — | 63.68 vs 81.60 | 0.223 | 21.39 vs 4.28 |
| **`gm` v4** | `gm-fast` v4 | 800 | **26.63%** *(combined 213/800)* | **+14.8** | — | 83.61 vs 85.46 | 0.245 | 25.35 vs 25.64 |

### 3. Single-Hand Duplicate Breakdown: `Gen 7` vs `Gen 6` (80,000 Hands)

Every deal is played across all 4 seat rotations and all 4 pass directions:

| Pass Direction | Paired Mean Diff (`Gen 7 − Gen 6`) | Significance |
| :--- | :---: | :---: |
| **Left** | **−0.529 pts/hand** | Strong passing + void flush gain |
| **Right** | **−0.455 pts/hand** | Tighter Q♠/A♠/K♠ pass discipline |
| **Across** | **−0.466 pts/hand** | Stronger spade bleed & lead control |
| **Hold** | **−0.264 pts/hand** | Pure play-phase gain (no passing) |
| **Overall (80,000 hands)** | **−0.429 pts/hand** *(SE 0.034, 95% CI −0.496 to −0.361)* | **>12.6σ** |

### 4. Move-Regret Forensics Ladder (`ironheart diff`)

Measuring decision agreement and per-match EV regret (in match-win equity points) against a stronger teacher:

| Student → Teacher | Decisions | Overall Agreement | Total EV Regret / Match | Endgame Regret / Match | Lead-Late Agree | Slough Agree | Follow-4th Agree |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-v4 `gen7_seed` → `gm` | 13,800+ | — | 89.06 | — | — | — | — |
| **`Gen 7 Champion` → `gm` v4** | 13,987 *(120m)* | **67.20%** | **74.12** | 25.53 | 68.8% | 77.2% | 80.1% |
| **`gm-fast` v4 → `gm` v4** | 9,495 *(80m)* | **74.67%** | **46.78** | 17.30 | 83.3% | 87.0% | 81.2% |
| **`gm` v4 → `gm-deep` v4** | 2,445 *(20m)* | **78.85%** | **33.89** | **9.97** | **88.8%** | **88.0%** | **86.4%** |

### 5. Track-2 `SearchWeights::v4_champion()` Co-Evolution Highlights

Tuned across **48,000 duplicate `gm-fast` matches** vs `Gen 7 Champion` (Round-1 24k ablation + Round-2 24k playoff), winning **+6.1 Elo vs `Gen 7`** over default v4 search weights and **27.50% (+22.4 Elo)** direct H2H (400 matches, `84.37 vs 86.84`):
- **`mh_steps = 32.0`** (up from 24): Deeper Metropolis-Hastings mixing reduces correlated particle bias in midgame posterior sampling.
- **`prior_blend = 0.20`** (up from 0.12): Stronger heuristic rollout-prior regularization reduces finite-world variance in early leads.
- **`dd_uncertain_blend = 1.0`** (up from 0.50): Full strategy-fusion blend with rollout EV when DD worlds disagree prevents overcommitting to a single optimistic world.
- **Play-history clues ×1.45, pass clues ×0.80**: Stronger Bayesian inference from observed ducks, sloughs, and free-sheds; softer pass priors prevent over-penalizing deceptive opponent passes.

</details>

<details>
<summary>Repository layout</summary>

- [`src/core/`](src/core/) — 64-bit `CardSet` bitboards, exact CardGames.io rules, match runner, `PlayClues` belief state, and 4D Markov DP match-win utility ([`utility.rs`](src/core/utility.rs) + 500k-hand calibrated [`utility_table.bin`](src/core/utility_table.bin)).
- [`src/bots/`](src/bots/) — `RandomBot`, `GreedyBot`, and the 80-parameter `HeuristicBot` (embedded `Gen 1`, `Gen 2`, `Gen 5`, `Gen 6`, and `Gen 7 Champion` weights).
- [`src/search/`](src/search/) — 21-param Posterior Bitboard MH-Sampler (`SearchWeights::v4_champion()`), 3-Stage CRN Racing MC-Passer, Heterogeneous Ensemble PIMC (`GrandmasterBot v4`), and 7-trick exact Double-Dummy $\text{Max}^n$ endgame solver with canonical TT (`EndgameSolver`).
- [`src/api.rs`](src/api.rs) & [`src/wasm.rs`](src/wasm.rs) — Stateless JSON evaluator shared by the zero-dependency WebAssembly engine (`wasm32-unknown-unknown`) and optional native server (`ironheart serve`).
- [`extension/`](extension/) — Manifest V3 Chrome Extension for [cardgames.io/hearts](https://cardgames.io/hearts/) with embedded `ironheart.wasm`, Advisor card highlights, and Auto-Play controller.
- [`src/arena/`](src/arena/) — Rayon-parallel duplicate-deal arena, single-hand pass-direction benchmark, blunder diagnostics, and `diff` move-regret forensics.
- [`src/tuner/`](src/tuner/) — Mirrored sep-CMA-ES, Coordinate Pattern Polish, and `SearchWeights` co-evolution tuner.
- [`src/cli/`](src/cli/) — Interactive terminal game, live CardGames.io advisor, and optional `serve` HTTP bridge.
- [`weights/`](weights/) — JSON weight snapshots including [`weights/gen7_champion.json`](weights/gen7_champion.json) and [`weights/search_v4_champion.json`](weights/search_v4_champion.json).
- [`results/`](results/) — Complete unseen-seed JSON benchmark, diagnostic, and move-diff forensics reports (`v4_*.json`).

</details>

## License

MIT
