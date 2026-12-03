# IronHeart Wave 3 rollout confirmation

**Keep frozen production GM.** Guard gained **+2.214 pp** on final (127.000 vs 115.667 first-place shares in 512 matches per arm). The paired 95% interval was **−2.669 to +7.129 pp**, below the plan’s positive lower-bound requirement. Every shard cleared the alternative production-relative latency guard. Two deep-DD shard p99s exceeded 108.5 ms. The strength decision is the same under either latency interpretation.

## Paired match outcomes

Target 75, shared first-place credit, four seat rotations per family. The A/A smoke used two separate development families (4050–4051). Each ablation used development families 4096–4159. The combined arm faced guard directly. The shooter comparison uses the same development families against production. Every focal seat faced three frozen production GM defenders.

| Candidate | Control | Matches/arm | First shares (cand / ctrl) | Δ share pp [95% CI] | Δ Elo [95% CI] |
| --- | --- | --- | --- | --- | --- |
| aa | production | 8 | 0 / 0 | +0.000 [+0.000, +0.000] | undefined |
| guard | production | 256 | 71.5 / 66.8333 | +1.823 [-4.753, +8.529] | 16.06 [-41.31, 76.73] |
| shooter | production | 256 | 55.5 / 72.8333 | -6.771 [-13.477, -0.130] | -62.92 [-126.85, -1.15] |
| guard-shooter | guard | 256 | 61.6667 / 65.5 | -1.497 [-8.464, +5.208] | -13.94 [-80.14, 48.73] |

Intervals use 10,000 paired family-bootstrap draws. The eight-match A/A had no focal wins on either side. Deadline-dependent DD support can still cause identical controllers to follow different game paths.

### Focal decision latency and hand outcomes

| Run / focal | Play p99 ms | Deep DD p99 ms | 6 / 7 trick DD p99 ms | Pass p99 ms | Ordinary Q♠ / ordinary hands | Own / conceded moons per 100 hands |
| --- | --- | --- | --- | --- | --- | --- |
| aa / candidate | 108.011750 | 108.024667 | 108.024667 / 108.009625 | 107.453167 | 15 / 54 (27.78%) | 3.12 / 12.50 |
| aa / control | 108.008125 | 108.019125 | 108.019125 / 108.007708 | 83.369417 | 17 / 53 (32.08%) | 3.08 / 15.38 |
| guard / candidate | 108.011459 | 108.025958 | 108.025833 / 108.025958 | 114.556875 | 354 / 1520 (23.29%) | 5.33 / 16.85 |
| guard / control | 108.011583 | 108.024958 | 108.024958 / 108.024083 | 115.570416 | 382 / 1648 (23.18%) | 5.50 / 15.65 |
| shooter / candidate | 108.016666 | 108.025500 | 108.025625 / 108.025041 | 133.991333 | 388 / 1537 (25.24%) | 5.35 / 16.27 |
| shooter / control | 108.016459 | 108.025000 | 108.025000 / 108.085334 | 134.827458 | 382 / 1652 (23.12%) | 5.74 / 15.85 |
| guard-shooter / candidate | 108.016083 | 108.165750 | 108.295000 / 108.042417 | 194.511041 | 384 / 1550 (24.77%) | 4.81 / 15.91 |
| guard-shooter / control | 108.017208 | 108.567708 | 108.863333 / 108.026542 | 185.858542 | 370 / 1534 (24.12%) | 5.04 / 16.90 |

The gate checks the unrounded candidate play and deep-DD p99 against the clarified 108.500000 ms ceiling. The internal production DD budget stays at 108 ms. These are wall times for focal arena decisions with eight concurrent match workers. Local compilation and testing overlapped part of development timing. The results do not measure quiet-host serial request latency. A nominal 108 ms DD budget leaves no allowance for work outside the solver.

## Final confirmation

Final families 0–127 are disjoint from Wave 3 development (4096–4159 in its own pool). The shipped belief checkpoint was selected using these same 128 final families, as recorded in commit `40a4ed5`. This is held out from rollout selection and reused from belief selection. Guard was locked after the cutoff clarification. Shooter qualifies by beating guard’s paired development improvement against production. The combined profile qualifies by beating guard directly. Each finalist faces frozen production.

| Candidate | Final families | First shares C / P | Δ pp | Play p99 C / P (ms) | Deep DD p99 C / P (ms) | Pass p99 C / P (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| guard | 0–31 | 31.167 / 32.333 | -0.911 | 108.013791 / 108.014084 | 108.162625 / 108.110667 | 136.542625 / 122.575750 |
| guard | 32–63 | 32.000 / 29.500 | +1.953 | 108.013042 / 108.012917 | 108.236584 / 108.034083 | 121.962750 / 118.173458 |
| guard | 64–95 | 34.500 / 30.000 | +3.516 | 108.024916 / 108.022708 | 109.513792 / 109.287916 | 250.946083 / 316.949709 |
| guard | 96–127 | 29.333 / 23.833 | +4.297 | 108.021292 / 108.020125 | 108.623459 / 108.419000 | 201.882167 / 168.737333 |

| Candidate | Matches / arm | First shares C / P | Δ share pp [95% CI] | Δ Elo [95% CI] | Latency |
| --- | --- | --- | --- | --- | --- |
| guard | 512 | 127.000 / 115.667 | +2.214 [-2.669, +7.129] | +21.28 [-25.85, +68.83] | Absolute ceiling exceeded on a shard |

The pooled intervals resample the 128 paired family totals together, with 10,000 draws and Python RNG seed 0x17ba7. Latencies are nearest-rank per-shard p99s. When each shard is under the ceiling, the pooled p99 is also under it. The harness emits quantiles, so an exact pooled p99 cannot be reconstructed. The absolute pooled deep-DD gate is undetermined when the shard p99s straddle 108.5 ms.

Across the reported guard shards the maximum candidate-minus-production p99 differences were +0.002208 ms for play and +0.225876 ms for deep DD. All pass the operator’s alternative baseline-plus-0.5 ms comparison shard by shard.

| Profile | Focal arm | Hands | Ordinary Q♠ takes | Own moons | Conceded moons |
| --- | --- | --- | --- | --- | --- |
| guard | candidate | 4111 | 794/3333 (23.82%) | 189 | 589 |
| guard | control | 4051 | 789/3278 (24.07%) | 189 | 584 |

The experimental focal engines used the same rollout actor for play and pass. On the deterministic one-in-four seat/world assignments, guard can reserve the highest guarded heart honor when the suspected shooter currently leads the trick. It can also take a point trick if the sole scorer has already played, an overtake guarantees a split, and its board cost clears the utility test. Shooter commits only with a favorable moon payout, at most one estimated unavoidable loser and either at least five settled points or two consecutive trick wins. The other assignments keep the original policy.

## B24 on the recovered rack

After K♥ / A♣, S2 held Q♥ 7♥ 5♥ 4♥ 2♥ plus Q♦ 4♦. The production heuristic played Q♥, the neural policy played 5♥, and the guard continuation played 7♥. S2 played 7♥ in the log. The historical 81.99 is a rounded four-world DD-mixed score and equals the old own-moon payout to two decimals. The archived worlds are unavailable.

Exact capacity-DP enumeration of all 243 unseen-heart assignments reproduces the parent belief’s 34.3040% probability of Q♥ with at least two lower hearts. The corresponding probability on the frozen HEAD belief is 40.2018%. With shared-first own-moon value 82.05057 and relaxed ordinary upper bound 52.37727, perfect exercise of this stopper gives upper bounds of **71.87145** and **70.12137**, respectively. These bounds apply to the modeled terminal payout expectation under that defense.

For a forced K♥ root, the same 128 neural-DP worlds contained 48 guarded layouts. The table crosses the Q♥ layout with the rollout profile. Leaf-off retains the existing two-trick solver. Moon counts come from a separate continuation explicitly played to settlement.

| Profile | Q♥ holder | Worlds | Raw EV, leaf on | Raw EV, leaf off | Own moons |
| --- | --- | --- | --- | --- | --- |
| production | 0–1 guards | 80 | 82.051 | 82.051 | 80/80 |
| production | 2+ guards | 48 | 75.263 | 75.048 | 43/48 |
| guard | 0–1 guards | 80 | 82.051 | 82.051 | 80/80 |
| guard | 2+ guards | 48 | 63.652 | 63.726 | 32/48 |
| shooter | 0–1 guards | 80 | 82.051 | 82.051 | 80/80 |
| shooter | 2+ guards | 48 | 75.257 | 75.048 | 43/48 |
| guard-shooter | 0–1 guards | 80 | 82.051 | 82.051 | 80/80 |
| guard-shooter | 2+ guards | 48 | 63.641 | 63.726 | 32/48 |

## Matched public-prefix replays

Native GM-ultra top cards and displayed root scores, including priors, on the recorded public prefix and hero rack. DD used the production clock. The pre-arena run supplies the primary rows. Fixed-128-world, pre-prior rollout comparisons follow below. Across the six named hands the only top-choice changes occurred in passing.

| Decision | Production | Guard | Shooter | Guard + shooter |
| --- | --- | --- | --- | --- |
| B24 T7 | K♥ 73.314 | K♥ 73.314 | K♥ 73.314 | K♥ 73.314 |
| A515 T5 | T♥ 65.569 | T♥ 64.883 | T♥ 65.755 | T♥ 65.069 |
| A515 T6 | 6♥ 68.076 | 6♥ 67.985 | 6♥ 68.422 | 6♥ 68.715 |
| A542 T6 | 6♥ 33.697 | 6♥ 33.588 | 6♥ 33.642 | 6♥ 33.533 |
| B6 T7 | 6♥ 48.541 | 6♥ 48.541 | 6♥ 48.541 | 6♥ 48.541 |
| B18 T3 | A♥ 33.669 | A♥ 33.766 | A♥ 33.669 | A♥ 33.766 |
| B18 T9 | Q♠ 36.132 | Q♠ 36.132 | Q♠ 36.132 | Q♠ 36.132 |
| B2 T2 | Q♠ 70.470 | Q♠ 70.156 | Q♠ 69.839 | Q♠ 69.525 |
| B2 T3 | K♠ 69.136 | K♠ 68.999 | K♠ 68.781 | K♠ 68.639 |
| B2 T7 | 2♦ 57.407 | 2♦ 57.407 | 2♦ 57.407 | 2♦ 56.157 |
| B2 T8 | A♦ 37.500 | A♦ 37.500 | A♦ 37.500 | A♦ 37.500 |
| B16 T3 | 5♥ 32.229 | 5♥ 32.229 | 5♥ 32.229 | 5♥ 32.229 |
| B26 T7 | Q♥ 28.587 | Q♥ 28.587 | Q♥ 28.587 | Q♥ 28.587 |
| A384 T2 | 2♠ 37.603 | 2♠ 37.913 | 2♠ 37.705 | 2♠ 38.016 |
| A409 T7 | 8♠ 32.399 | 8♠ 32.422 | 8♠ 32.399 | 8♠ 32.422 |
| A552 T3 | T♣ 1.132 | T♣ 1.132 | T♣ 1.132 | T♣ 1.132 |
| B13 T5 | K♠ 0.000 | K♠ 0.000 | K♠ 0.000 | K♠ 0.000 |
| A533 T2 | 9♥ 1.632 | 9♥ 1.621 | 9♥ 1.630 | 9♥ 1.619 |
| A548 T2 | K♥ 7.588 | K♥ 7.579 | K♥ 7.588 | K♥ 7.579 |
| A548 T3 | T♣ 7.855 | T♣ 8.003 | T♣ 7.855 | T♣ 8.003 |
| A551 T7 | K♠ 49.369 | K♠ 49.369 | K♠ 48.079 | K♠ 48.079 |
| B18 pass | Q♣ K♣ A♣ 40.705 | Q♣ K♣ A♣ 40.656 | Q♣ K♣ A♣ 40.402 | Q♣ A♣ A♥ 40.716 |
| B2 pass | 2♣ Q♣ A♣ 52.829 | 2♣ Q♣ A♣ 53.449 | Q♣ A♣ K♦ 53.345 | Q♣ A♣ K♦ 53.991 |
| A555 pass | 8♣ 3♦ 5♠ 39.908 | 8♣ 3♦ 5♠ 39.885 | 8♣ 3♦ 5♠ 40.085 | 8♣ 3♦ 5♠ 40.063 |

B16 T3 and B26 T7 are ordinary deals with a one-point monopoly at the prefix. A384 and A409 test expensive early stops. A552 tests taking Q♠ to keep the match alive, and B13 has a forced K♠. B18 T9 remained an exact-DD queen move. A515 T6 already labeled both the duck and K♥ as stop-moon-follow. On B18, S1 followed hero’s 2♣ with the gifted A♣, then led the gifted K♣ and Q♣.

### Same-world action values

Each cell gives the mean utility of the listed cards, in order, over 128 common neural-DP layouts. Every legal root card used every layout. Ordinary continuations retain the production leaf and two-trick solver. These estimates isolate the continuation from root racing, DD and heuristic priors.

| Prefix | Cards | Production | Guard | Shooter | Guard + shooter |
| --- | --- | --- | --- | --- | --- |
| B24 T7 | K♥ / 6♥ | 79.505 / 53.983 | 75.151 / 49.108 | 79.503 / 53.983 | 75.147 / 49.108 |
| A515 T5 | T♥ / K♥ | 65.959 / 47.575 | 65.525 / 47.575 | 66.750 / 47.575 | 66.315 / 47.575 |
| A515 T6 | 6♥ / K♥ | 68.302 / 58.643 | 68.109 / 58.643 | 68.481 / 58.643 | 68.288 / 58.643 |
| A542 T6 | 6♥ / T♥ | 33.537 / 28.290 | 33.404 / 28.290 | 33.522 / 28.290 | 33.389 / 28.290 |
| B6 T7 | 6♥ / Q♥ | 50.596 / 38.085 | 50.695 / 38.085 | 50.759 / 38.085 | 50.858 / 38.085 |
| B18 T3 | A♥ / 6♥ | 31.970 / 28.049 | 32.262 / 28.049 | 31.688 / 28.049 | 31.980 / 28.049 |
| B18 T9 | Q♠ / 9♦ | 36.132 / 36.528 | 36.132 / 36.528 | 36.132 / 36.528 | 36.132 / 36.528 |
| B2 T2 | Q♠ / K♠ | 71.789 / 44.702 | 71.591 / 44.630 | 71.393 / 44.521 | 71.195 / 44.448 |
| B2 T3 | K♠ / 6♠ | 68.373 / 72.464 | 68.375 / 72.060 | 68.396 / 72.961 | 68.398 / 72.557 |
| B2 T7 | 2♦ / A♦ | 60.047 / 20.975 | 60.047 / 20.975 | 60.047 / 20.975 | 60.047 / 20.975 |
| B2 T8 | A♦ / Q♦ | 32.325 / 9.320 | 32.325 / 9.320 | 32.325 / 9.320 | 32.325 / 9.320 |
| B16 T3 | 5♥ / 7♥ | 31.903 / 28.616 | 31.871 / 28.616 | 31.880 / 28.616 | 31.848 / 28.616 |
| B26 T7 | Q♥ / 7♥ | 50.545 / 48.804 | 50.631 / 48.953 | 51.006 / 48.900 | 51.092 / 49.049 |

Explicit terminal continuations give B24 K♥ own moons of 123/128, 112/128, 123/128 and 112/128 in the same profile order. On A515 T6 after 6♥, S2 moons increased from 6/128 to 10/128 with shooter. On B6 T7 after 6♥, S1 mooned 1/128 under each profile. On B18 T3 after A♥, S1 moons were 10, 10, 9 and 9 out of 128. These six selected hands diagnose individual choices. They cannot establish human-population calibration.

<details><summary>Terminal attribution on the six diagnostic plays</summary>

Each row uses 128 fully played trajectories after the indicated move. Mean utility is conditional on ordinary settlement or a moon by any seat. Decision-change counts compare the assigned profile against production at the same actor observation along that trajectory. Multiple changes can occur in one world. Queen counts include all outcomes.

| Prefix / card | Profile | Own / opp moons | Ordinary / moon mean utility | Q♠ by S0/S1/S2/S3 | Changed moves by S0/S1/S2/S3 |
| --- | --- | --- | --- | --- | --- |
| B24 T7 K♥ | production | 123 / 0 | 14.82 / 82.05 | 127 / 0 / 1 / 0 | 0 / 0 / 0 / 0 |
| B24 T7 K♥ | guard-shooter | 112 / 0 | 27.08 / 82.05 | 117 / 4 / 5 / 2 | 123 / 11 / 14 / 0 |
| A515 T6 6♥ | production | 0 / 6 | 71.60 / 43.52 | 7 / 46 / 23 / 52 | 0 / 0 / 0 / 0 |
| A515 T6 6♥ | guard-shooter | 0 / 10 | 73.07 / 43.52 | 6 / 44 / 31 / 47 | 3 / 0 / 36 / 0 |
| A542 T6 6♥ | production | 0 / 1 | 34.33 / 10.78 | 0 / 0 / 0 / 128 | 0 / 0 / 0 / 0 |
| A542 T6 6♥ | guard-shooter | 0 / 1 | 34.21 / 10.78 | 0 / 0 / 0 / 128 | 4 / 0 / 0 / 7 |
| B6 T7 6♥ | production | 0 / 1 | 53.23 / 15.30 | 7 / 22 / 88 / 11 | 0 / 0 / 0 / 0 |
| B6 T7 6♥ | guard-shooter | 0 / 1 | 53.56 / 15.30 | 6 / 21 / 89 / 12 | 1 / 6 / 0 / 0 |
| B18 T3 A♥ | production | 0 / 10 | 34.49 / 36.13 | 12 / 46 / 26 / 44 | 0 / 0 / 0 / 0 |
| B18 T3 A♥ | guard-shooter | 0 / 9 | 34.79 / 36.13 | 13 / 44 / 26 / 45 | 0 / 5 / 0 / 2 |
| B2 T2 Q♠ | production | 0 / 1 | 73.81 / 43.62 | 0 / 128 / 0 / 0 | 0 / 0 / 0 / 0 |
| B2 T2 Q♠ | guard-shooter | 0 / 1 | 73.05 / 43.62 | 0 / 128 / 0 / 0 | 2 / 5 / 0 / 0 |

</details>

### Pass anchors on fresh deals

Each proposed winner and named alternative was rescored on 192 fresh common deals. The standard error is for the paired difference with the selected winner. Support in the original race is shown for production and combined.

| Hand | Profile | Anchor | Original support | Fresh anchor EV | Winner − anchor ± SE |
| --- | --- | --- | --- | --- | --- |
| B18 | production | Q♣ K♣ A♣ | 282w | 34.885 | +0.000 ± 0.000 |
| B18 | guard-shooter | Q♣ K♣ A♣ | 282w | 35.072 | +3.876 ± 1.955 |
| B2 | production | Q♣ A♣ K♦ | 282w | 52.793 | -0.769 ± 1.958 |
| B2 | guard-shooter | Q♣ A♣ K♦ | 282w | 52.317 | +0.000 ± 0.000 |
| A555 | production | 9♣ 5♠ 6♠ | 57w | 33.552 | +0.370 ± 1.916 |
| A555 | guard-shooter | 9♣ 5♠ 6♠ | 57w | 34.351 | +0.105 ± 1.837 |

## Opponent-moon predictions on separate human hands

After freezing the profiles, I evaluated 173 additional complete 75/100-point hands with 95 opponent handles. I excluded every opponent handle from the diagnostic cases, deduplicated full deals and selected the first nonforced hero choice from T3 with a sole opposing scorer in each eligible hand. Each profile continued the recorded hero card to settlement on 96 matched neural-DP worlds. Opponents actually mooned on 18/173 hands (10.40%).

| Profile | Predicted opponent moons | Brier score (lower is better) |
| --- | --- | --- |
| production | 3.721% | 0.096182 |
| guard | 3.553% | 0.097213 |
| shooter | 3.974% | 0.095589 |
| guard-shooter | 3.811% | 0.096599 |

Shooter alone improved the Brier score slightly. Every profile substantially underpredicted human moons. The comparison isolates opponent handles from the diagnosis set. Overlap with historical model training is unknown.

## Reproduction

Base commit `40a4ed579958f71e3155e60fbe3bcee6b14faa60`. Local Apple M6, native arm64, rustc 1.100.1, Cargo release opt-level 3, fat LTO, one codegen unit. All arms had DD LUT on, DD budget 108 ms, blend 1.0 and pass K=10 in GM. Effective CRC32s were play `6732393e`, pass `d8ba5ee5`, belief `d10e550d` on candidate, comparator and defenders. Matched samples reuse a deterministic seat-relative one-in-four draw across moves and pass triples. The mixture weight and board-utility thresholds were fixed engineering choices. The change adds no model inference within an actor decision and preserves the configured world budgets.

The experimental tree passed 158 tests without compiler warnings. Eight opt-in tests were skipped by default. The three Wave 3 forensic tests passed when explicitly invoked. The library also compiled with default features disabled.

### Source state and reproduction

After the final result I restored `src/search/pimc.rs` and `src/bots/heuristic.rs` byte-for-byte to `40a4ed5` and removed the experiment-only replay module. The retained arena harness supports frozen production A/A, separate effective configurations, ordinary Q♠ counts and the three candidate checkpoint overrides. Its profile arguments now accept only `production`. Priority #2 did not advance.

On the final worktree, `cargo test` passed 156 tests with 0 failures, 5 pre-existing opt-in tests skipped and zero compiler warnings. The release build passed. A four-match-per-arm production smoke test exercised all three candidate model flags together and verified identical effective clocks, profiles and checkpoint CRCs for candidate, control and defenders.

The commands below apply to a checkout of `40a4ed5` with the archived experimental patch applied. The patch and frozen executable are temporary local research artifacts. The outcomes and source-state verification are recorded here. [Tested source patch](/tmp/ironheart-wave3.YukK6p/tested-source.patch) · [Tested executable](/tmp/ironheart-wave3.YukK6p/ironheart)

```sh
cargo build --release --bin ironheart
cargo test
cargo test --release --lib replay_wave3 -- --ignored --nocapture
cargo test --release --lib calibration_wave3 -- --ignored --nocapture
cargo test --lib b24_bound -- --ignored --nocapture
RAYON_NUM_THREADS=8 target/release/ironheart arena-wta --tier gm --target 75 \
  --models models --pool development --first-family 4096 --families 64 \
  --research-profile guard --control-profile production
```

Final uses the same command with `--pool final --families 32` and `--first-family` set to 0, 32, 64 and 96 in succession. The frozen binary SHA-256 is `18289c1948184217c712af4a91e3e1f6a175109540ab12ef133b9ac00d9476a2`. The source patch SHA-256 is `4dc9ed857511389d6df8aaa3533dc8aec3a5cc34bd2ef254fb4e6f6ff02e62cc`.
