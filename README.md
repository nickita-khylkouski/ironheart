# IronHeart ♠️♥️

**An ultra-fast, zero-neural-network Hearts engine in Rust built for exact [CardGames.io Hearts](https://cardgames.io/hearts/) rules.**

IronHeart combines zero-allocation 64-bit bitboard simulation (~294,000 hands/sec on Apple Silicon), a 76-parameter Grandmaster heuristic evolved over 6 generations of distributed Mixed-League self-play, constrained Bayesian belief sampling (`PlayClues`), a Stratified Sequential-Halving Monte Carlo Passer, and an exact 6-trick Double-Dummy $\text{Max}^n$ endgame solver with per-thread cross-world transposition table reuse.

Against 3× `Greedy` opponents in 100-point duplicate-deal matches on unseen seeds, **`gm-deep` wins 80.00% (+431.7 Elo)** (avg final score **42.80 vs 80.78**). Against 3× **`Gen 6 Champion`** (our strongest zero-search bot, which itself beats `Greedy` at **69.08% / +330.5 Elo**), **`gm-deep` wins 50.33% (+193.2 Elo)** (avg final score **62.10 vs 81.74**).

---

## Highlights

- **Zero Neural Networks**: Pure Rust bitboards, domain-engineered Hearts features, Bayesian imperfect-information inference, and exact alpha-beta $\text{Max}^n$ endgame search.
- **Exact CardGames.io Rules**:
  - 4 players, 100-point match target; lowest score wins; ties for lowest score at $\ge 100$ continue until a unique minimum exists.
  - 3-card passing cycle: **Left → Right → Across → Hold** (repeats every 4 hands).
  - **2♣ forced lead** on Trick 0; no Hearts or Q♠ allowed on Trick 0 unless holding only penalty cards.
  - **Q♠ may be played or led on any trick > 0 and does NOT break Hearts** (only a played Heart breaks Hearts).
  - **Shoot the Moon**: taking all 26 penalty points gives the shooter `0` and all 3 opponents `+26`.
- **100-Point Match-Win Optimization**: Every heuristic decision, PIMC rollout, MC pass evaluation, and exact endgame node optimizes nonlinear **match win probability** (`hand_outcome_utility`), explicitly modeling endgame leader threats, bust-guards, and moon-shot breakouts rather than naive single-hand point minimization.
- **Interactive CLI & Live CardGames.io Advisor**: Play terminal matches with `hint`/`--explain`, or feed live CardGames.io hands into `ironheart advise` for sub-second top-5 pass/play EV rankings.

---

## Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                         IronHeart Engine (9,017 LOC)                      │
├─────────────────────────────┬─────────────────────────────────────────────┤
│  src/core/                  │  64-bit CardSet bitboards, zero-alloc       │
│  card, rules, game,         │  legal_moves & resolve_trick, exact         │
│  belief, utility            │  CardGames.io match rules, PlayClues        │
├─────────────────────────────┼─────────────────────────────────────────────┤
│  src/bots/heuristic.rs      │  Gen 6 Champion (76 params, zero search):   │
│                             │  • Guard-aware Spade Bleed (protect A♠/K♠)  │
│                             │  • Guaranteed-Duck Void Flush               │
│                             │  • Dynamic Moon Shot & Moon Defense modes   │
│                             │  • Match-score Endgame Bust-Guard           │
├─────────────────────────────┼─────────────────────────────────────────────┤
│  src/search/                │  GrandmasterBot v3 (gm-fast / gm / gm-deep) │
│  sampler, pimc, endgame     │  • Constrained Bayesian Belief Sampler      │
│                             │  • Stratified 2-Stage Seq-Halving MC-Passer │
│                             │  • Adaptive PIMC rollouts on CRN worlds     │
│                             │  • Exact 4–6 Trick Double-Dummy Max^n       │
│                             │    with per-thread reusable 64K TT          │
├─────────────────────────────┼─────────────────────────────────────────────┤
│  src/arena/ & src/tuner/    │  Duplicate-deal 4-rotation Rayon Arena,     │
│                             │  Blunder Diagnostics, Mixed-League (1+16)   │
│                             │  Block-Wise ES + Coordinate Pattern Search  │
└─────────────────────────────┴─────────────────────────────────────────────┘
```

### Search Tier Specifications

| Tier | Play Worlds | Endgame Worlds | Exact DD Depth | DD Node Limit | MC-Passer (Top-K × Worlds) | Parallel Worlds | Typical Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic` (Gen 6) | — | — | — | — | Heuristic pass | No | **~3 µs/hand** |
| `gm-fast` | 16 | 16 | 4 tricks | 90,000 | 6 × 16w | No | ~2 ms/move |
| `gm` | 48 | 40 | 5 tricks | 250,000 | 8 × 40w | No | ~12 ms/move |
| `gm-deep` | 112 | 64 | **6 tricks** | 500,000 | 12 × 64w | **Yes (Rayon)** | ~50–150 ms/move |

---

## Verified Unseen-Seed Benchmarks

All match benchmarks use **4-seat rotated duplicate deals** (each set pre-generates 24 deals deterministically and plays all 4 seat rotations at seat 0 vs 3 copies of the defender to 100 points). Elo delta is computed against the 25% 4-player random baseline: $\Delta\text{Elo} = 400 \log_{10}\!\left(\frac{3p}{1-p}\right)$.

### 1. Evolution Ladder vs 3× `Greedy` (100-pt Matches)

| Engine / Generation | Matches | Win Rate (95% CI) | Elo vs Greedy | Avg Final Score | Avg Pts/Hand | Q♠ Rate | Moons / 1k |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy` vs 3× `Random` | 10,000 | 92.87% | +636.8 (vs Random) | — | 2.27 vs 8.18 | — | — |
| `Gen 1` (Handcrafted) | 10,000 | 56.62% | +237.1 | 53.57 vs 80.00 | 5.03 vs 7.53 | 0.184 | 17.39 |
| `Gen 2` (Coord Search) | 10,000 | 59.16% | +255.2 | — | 4.93 vs 7.63 | 0.188 | 19.54 |
| `Gen 3` (Bust-Guard + ES) | 10,000 | 61.56% | +272.7 | — | 4.88 vs 7.75 | — | — |
| `Gen 4A` (Dual-Island ES) | 10,000 | 65.70% | +303.8 | — | 4.83 vs 8.02 | — | — |
| `Gen 5` (74-param Champ) | 10,000 | 65.95% | +305.7 | — | 4.74 vs 7.99 | — | — |
| **`Gen 6 Champion`** *(default)* | **20,000** | **69.08%** *(68.45–69.70%)* | **+330.5** | **46.79 vs 81.74** | **4.632 vs 8.093** | **0.195** | **41.87** |
| **`gm-fast` v3** | 2,000 | **70.85%** *(68.92–72.78%)* | **+345.1** | 48.26 vs 81.39 | 4.857 vs 8.191 | 0.211 | 45.44 |
| **`gm` v3** | 1,000 | **79.10%** *(76.42–81.78%)* | **+422.1** | 44.00 vs 82.13 | 4.457 vs 8.321 | 0.195 | **47.61** |
| **`gm-deep` v3** | 300 | **80.00%** *(75.26–84.74%)* | **+431.7** | **42.80 vs 80.78** | **4.395 vs 8.293** | **0.190** | 45.86 |

### 2. Head-to-Head Self-Play & Search Scaling

| Challenger | Defender (×3) | Matches | Win Rate (95% CI) | Elo Delta | Avg Final Score | Q♠ Rate | Moons / 1k |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`Gen 6 Champion`** | `Gen 1` | 20,000 | 33.75% *(33.15–34.34%)* | **+73.6** | 70.95 vs 75.96 | 0.255 | 15.91 vs 5.07 |
| **`Gen 6 Champion`** | `Gen 2` | 20,000 | 35.19% *(34.58–35.79%)* | **+84.7** | 70.33 vs 76.36 | 0.254 | 24.88 vs 7.41 |
| **`Gen 6 Champion`** | `Gen 5` | 20,000 | 27.00% *(26.51–27.49%)* | **+18.1** *(>8σ)* | 74.18 vs 75.33 | 0.253 | 27.08 vs 22.80 |
| **`gm-fast` v3** | `Gen 2` | 2,000 | 46.90% *(44.72–49.08%)* | **+169.3** | 68.37 vs 77.72 | 0.278 | 34.56 vs 7.13 |
| **`gm-fast` v3** | `Gen 6 Champion` | 2,000 | 40.35% *(38.27–42.43%)* | **+122.9** | 69.02 vs 77.77 | 0.260 | 42.18 vs 25.18 |
| **`gm` v3** | `gm-fast` v3 | 400 | 30.50% *(26.17–34.83%)* | **+47.8** | 72.62 vs 77.54 | 0.232 | 26.59 vs 26.50 |
| **`gm` v3** | `Gen 6 Champion` | 1,000 | 48.70% *(45.92–51.48%)* | **+181.8** | 65.33 vs 79.20 | 0.237 | 41.30 vs 25.20 |
| **`gm-deep` v3** | `Gen 6 Champion` | 300 | **50.33%** *(44.06–56.61%)* | **+193.2** | **62.10 vs 81.74** | **0.226** | **48.32 vs 24.16** |

### 3. Self-Play Mirror Diagnostics (3,000 Matches)

| Metric | Gen 5 Mirror (29,376 hands) | Gen 6 Champion Mirror (28,492 hands) | Delta |
| :--- | ---: | ---: | :---: |
| Moons Made | 670 | **733** | +9.4% |
| Failed Moon Attempts (18–25 raw pts) | 3,503 | **3,393** | −3.1% |
| Total Q♠ Taken (Seat 0) | 7,450 | **7,027** | −5.7% |
| Q♠ Taken When Holding Q♠ | 3,607 | **3,309** | −8.3% |
| Endgame Bust-Helps | 1,226 | **1,213** | −1.1% |

---

## Quick Start

### Build

```bash
cargo build --release
```

### 1. Play Interactive Hearts in the Terminal

```bash
# Play against 3x gm-fast bots with a gm advisor available via 'hint'
./target/release/ironheart play --bot gm-fast --advisor gm --seed 42

# Show top-3 move recommendations automatically on every turn
./target/release/ironheart play --bot gm --advisor gm-deep --explain
```

### 2. Live CardGames.io Advisor

Use IronHeart side-by-side while playing on [cardgames.io/hearts](https://cardgames.io/hearts/):

```bash
./target/release/ironheart advise --bot gm-deep
```

Enter current match scores (`0 0 0 0`), pass direction (`L`/`R`/`A`/`H`), and your 13-card hand (e.g. `QS KS 4S 2S AH KH 8H 3H AD KD 6D AC 2C`) to get ranked pass and play EV recommendations in real time.

### 3. Run Duplicate-Deal Benchmarks

```bash
# 4,000 matches (1,000 duplicate sets) of Gen 6 Champion vs 3x Greedy
./target/release/ironheart arena --challenger heuristic --defender greedy --sets 1000 --seed 20260601

# Compare Grandmaster v3 against Gen 6 Champion
./target/release/ironheart arena --challenger gm --defender heuristic --sets 250 --seed 20260612
```

Available bots: `random`, `greedy`, `gen1`, `gen2`, `gen5`, `heuristic` (Gen 6 Champion default), `gm-fast`, `gm`, `gm-deep`.

### 4. Deep Blunder Diagnostics & Self-Play Evolution

```bash
# Profile Q♠ rates, moon attempts, endgame bust-helps, and top-10 worst hands
./target/release/ironheart analyze --bot heuristic --opponents heuristic --matches 3000

# Evolve custom weights via Mixed-League (1+16) Block-Wise ES + Fine Coordinate Search
./target/release/ironheart tune --iters 60 --sets 250 --confirm-sets 1000 --fine --out-weights weights/custom.json

# Measure raw bitboard simulation throughput across all CPU cores
./target/release/ironheart bench --hands 200000 --bot heuristic
```

---

## Repository Layout

- [`src/core/`](src/core/) — 64-bit `CardSet` bitboards, exact CardGames.io rules, match runner, `PlayClues` belief state, nonlinear match-win utility.
- [`src/bots/`](src/bots/) — `RandomBot`, `GreedyBot`, and the 76-parameter `HeuristicBot` (embedded `Gen 1`, `Gen 2`, `Gen 5`, and `Gen 6 Champion` weights).
- [`src/search/`](src/search/) — Constrained Bayesian belief sampler, Stratified Sequential-Halving MC-Passer, adaptive PIMC (`GrandmasterBot`), and 6-trick exact Double-Dummy $\text{Max}^n$ endgame solver (`EndgameSolver`).
- [`src/arena/`](src/arena/) — Rayon-parallel duplicate-deal benchmark suite & blunder diagnostics.
- [`src/tuner/`](src/tuner/) — Mixed-League Self-Play evolutionary tuner with live checkpointing.
- [`src/cli/`](src/cli/) — Interactive terminal game & live CardGames.io advisor.
- [`weights/`](weights/) — JSON weight snapshots across Generations 3–6 (`weights/gen6_champion.json`).
- [`results/`](results/) — Complete unseen-seed JSON benchmark, diagnostic, and tuning reports.

## License

MIT
