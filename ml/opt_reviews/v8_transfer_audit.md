# IronHeart v8 transfer audit · December 3, 2026

**Start v8 from the shipped v6 play, pass and belief weights. Keep iteration 800 as a frozen GPU gate opponent.** The v7 play gate measured a real advantage for greedy play in its selected comparison. Production GM uses the network to rank, simulate and value alternatives. On 32 additional development families the Rust result reversed sign. Across 64 families, best play scored 64 vs 67 wins per 256 matches/arm (−10.7 Elo). A production loss remains unproven.

## What transferred

| Measurement | Result |
|---|---|
| Exported v7 play, GPU policy gate at iteration 800 | 93 favorable and 63 unfavorable outcomes in **512 pairs**, +5.86 percentage points, one-sided exact p=.00997. The +.03883 single-hand dU diagnostic also swaps which policy controls the three opponents. Neither evaluation exercises a GM play leaf. The per-look p-value follows repeated checkpoint selection. |
| Production GM, development families 0–31 | Best play 24–30, −49.1 Elo [−121.6, +20.3]. Latest play 27–29, −15.9 [−116.3, +87.3]. Latest pass 26–34, −60.8 [−164.5, +50.3], with Q♠ takes rising from 24.47 to 28.12 per 100 hands. The pass model never earned a GPU promotion. Exact two-sided arm swaps on **family totals** give p=.263, .876 and .339 respectively. These runs used the old unique-low settlement. The separately archived belief comparison went 32–28, also inconclusive. |
| Additional production GM, families 32–63 | Iteration 800 won **40–37**, +19.4 Elo [−44.6, +85.9]. Combined family-swap p=.772 across both batches. The 108 ms DD gate shared the host with Astra-9’s timed runs, and I lowered this process’s scheduling priority during the run. DD p95 was 128 ms for both arms, versus 108 ms in the original comparison. Treat the combined estimate as descriptive. [New raw result](v8_transfer_dev32_63.json) |
| CPU replay of both policy gates | Same exported weights, CPU seed 100842, 512 paired matches per rule set. Old overtime gave +6.05 pp (p=.00400), shared-first +5.83 pp (p=.00402). Eight focal outcomes per arm were fractional under shared-first. The 328 target-75 games also favored v7 (+5.03 pp under shared-first). Neither mixed targets nor the old tie rule explains away the policy advantage on these deals. CPU and CUDA deal streams differ. |
| Rust search ablation on fixed positions | 50 non-forced roots at plies 9 and 17 on 32 replayed deals. Switching v6 → v7 best changed 10/50 choices with the standard GM prior, rollouts and leaf active, 9/50 with the leaf disabled, and 2/50 with only the value path active. V7 greedy disagreed with its own full search on 13/50. These are action changes on early roots. The configurations interact and these counts cannot apportion Elo. |
| Rust pass ablation | On 96 non-hold racks with identical shipped play and belief, changing only the ranker changed GM’s selected triple on 55/96. The v7 ranker’s top triple disagreed with v7-ranker GM on **84/96**. The GPU gate chooses top-1. Standard GM combines up to five neural triples with heuristic archetypes in a ten-candidate shortlist, then races them over sampled worlds. |

Production inference lives in `src/bots/nnue.rs`. In `src/search/pimc.rs`, the legal root logit gap is clipped to [−3,0] and weighted by 0.75/√worlds outside pure exact DD. The rollout uses neural choices for the focal seat and a subset of opponents, with special moon defense. At trick boundaries 8–10, eligible branches blend 35% composed neural utility with 65% rollout utility. MC passing also uses the policy and value paths. The leaf uses the observer’s checkpoint rules token and the **live match objective** for the cached payout. The Rust ablations hold deals and model inputs fixed. They do not recreate unknown human plays or measure match outcomes under each disabled path.

## Parity and quantization

On CPU, a standalone Rust reader linked against the existing shared-first release library and an independent Torch replay used the real v7 best-play and latest-pass exports. The 32 deals cover all pass directions, targets 75/100/150, all four actors and every ply. Active play/pass embedding indices, hearts-broken flags, legal choices, selected triples and settled raw scores agreed. Rust supplied the cards played. Python reconstructed its own hands, history and features.

| Shared-first maximum absolute difference | Comparisons |
|---|---:|
| Policy logits **3.05×10⁻⁵** | 86,528 |
| Raw value logits **0** | 247,936 |
| Pass scores **4.77×10⁻⁷** | 27,456 |
| Exact composed U01 **3.71×10⁻⁷** | 6,656 seat values |

I also replayed with the historical Python source at `c27e89d` and the pre-shared-first Rust library. Its maximum policy/pass/raw-value/composed-U01 differences were 3.05×10⁻⁵, 4.77×10⁻⁷, 0 and 3.73×10⁻⁷.

Python exhaustively integrated conditional residual-heart counts and moon branches against the shared-first table for the exact U01 comparison. The training/search estimator samples those outcomes. With 256 draws its acting-seat absolute error against Rust averaged .00334, maximum .04874 on 128 positions. The tests include Q♠ breaking hearts, both optimal moon branches and tied settlement. The GPU stack here ran on CPU. H100 numerical behavior has not been independently measured. [Replay](v8_transfer_probe.py) · [Rust reader](v8_transfer_probe.rs)

| Float comparison with exported integer model | Policy logit MAE | Value logit MAE | Argmax flips / 1,338 |
|---|---:|---:|---:|
| Iteration 800, dequantized weights with FP32 activations | .004124 | .006550 | 2 |
| Iteration 1144, dequantized weights with FP32 activations | .004077 | .006539 | 1 |
| Iteration 1144, **original H100 master** with FP32 activations | .031160 | .046357 | 16 |
| Iteration 1144, original H100 master with training QAT enabled | 0 | 0 | 0 |

The iteration-1144 master re-exported byte-for-byte to `a22b6e6ff13f…`. On 256 fixed v6 positions its FP32-to-IHBN composed U01 absolute error averaged .00168 (max .02147). Holding the stored weights fixed gave .000248 for best and .000295 for latest. The iteration-800 champion in the training checkpoint contains IHBN bytes only. I re-exported the current, historical, regularizer and four pool states. None matched the best export. Its original float weight-rounding contribution remains unidentified. V8 records original-master export drift at each play gate. The v7 winning policy gate already used integer exports.


## Value calibration

| Fixed observations, paired by hand | v6 | v7 best | v7 latest |
|---|---:|---:|---:|
| Earlier reported 256-deal U01 MSE | .03226 | .03266 | .03283 |
| New 2,048 frozen v6 hands, target 75, shared-first | .045701 | .045083 | .044966 |
| Archived WTA play, 60 complete hands | .019454 | .019090 | .019095 |
| Archived pairwise-era play, 293 complete hands rescored as shared-first | .016426 | .016658 | .016597 |

Both v7 play exports clear the new value check on this cohort. That guard can catch a value regression independently of a policy win, but it cannot certify GM strength. The new 2,048-hand gate uses one observation per hand and 256 common seeded outcome draws. Paired standard errors for the best/latest MSE changes were .00053/.00053. At ply 8 the predicted moon probability increased from .1070 to .1358/.1344. That cohort actually mooned on 22.27% of hands. Moon overprediction depends on the opponents and score distribution. The earlier clue does not establish a universal direction of error.

The archive check used four recorded hero choices per hand on tricks 3, 7, 9 and 11, verified 52 legal plays, deduplicated complete deals and verified hero’s post-pass rack and pass knowledge. Every model saw the same trajectory. Labels use the modeled optimal moon branch and shared-first continuation utility. The two archive cohorts reflect different historical play. Their hands also cluster by match. The WTA sample does not justify a claim of superior v7 value calibration.

## Training changes

- `gpu_train.py` starts the learner and PPO anchor from v6. A rules-2 → rules-3 warm start copies the trained token into reserved slot zero for play, pass and belief. The v7 source had no such copy. V6 play was already 256→192→128. Its reserved and trained rows (14242 and 14244) have L2 distance 1.193. Feeding the wrong row changed 56/2,046 non-forced v6 greedy choices on the new fixed sample.
- Each play promotion first checks exported U01 MSE against v6 and the current incumbent on the **same fixed v6 trajectories**, seed 290045 with the default training seed. The default absolute tolerance is .0002. Half the observations come from the Rust leaf window. Candidate policy and passes cannot change the comparison labels. Passing the value check still requires all duplicate match comparisons. The gate records both losses, tolerance, seed, sample count and decision. Resume checks the gate configuration and shared-first table hash.
- `gpu_utility.py` uses Astra-9’s shared-first continuation table and awards 100/k utility units to tied leaders at threshold for ID 3. `gpu_match_arena.py` freezes settled rows, returns fractional focal credit and uses the exact one-sided paired arm-swap distribution of total share differences in twelfths. Binary outcomes recover the old McNemar tail. `gpu_env.py` removes PlayOK overtime boards from pre-hand sampling. B9 settles immediately at [.5,0,.5,0]. Classic overtime and pairwise scoring retain their respective paths.
- `modal_h100.py` mounts and checks the third table, pins the iteration-800 opponent (local export or volume copy) and uses a fresh run directory. The v8 preset retains QAT from iteration one. `test_gpu_parity.py` uses independent Rust shared-first goldens. `test_v8_training.py` covers two-, three- and four-way ties, the fractional exact test, row migration, and refusal to promote a checkpoint with injected MSE regression.

From the IronHeart repository root, the H100 v8 launch command is

```sh
uvx --from modal modal run --detach ml/modal_h100.py --v8 --run-name v8_shared_first_v6 --iters 2000 --max-wall-minutes 55
```

Both requested suites passed on CPU, including the integer export/Rust WASM loader and training-resume paths. I verified the launch arguments locally with the remote call stubbed. A GPU promotion qualifies a candidate for a held-out shared-first Rust GM match gate before shipping.
