# IronHeart v8 GPU training plan

**Updated after the production match gates.** The v8 preset now starts from v6. The transfer audit supersedes the warm-start and launch instructions below. [Transfer audit](v8_transfer_audit.md)

**Warm-start from the promoted v7 PlayNet.** In the supplied snapshot, iteration 800 won both required comparisons. The iteration-950 challenger lost to v6 and to the incumbent. Keep the shipped pass and belief components as controls. The remaining question is whether v8 can improve duplicate match wins at a fixed H100 wall budget.

The completed run summary subsequently appeared locally. It reports 1,144 iterations in 3,303.91 s and lists only the play component as promoted. The downloaded play checkpoint has SHA-256 prefix `83bd80aece3f`. The diagnosis below uses the requested 951-row capture. [Completed run summary](../../models_v7/train_summary.json)

## Evidence from the v7 run

The two captures cover iterations 1–951 inclusive, 7,790,592 rollout hands, 946 PPO-active iterations, 39 arena evaluations and **19 gates**. The score targets were 75 for 621 batches, 100 for 274 and 150 for 56. The H100 reported BF16, 8,192 concurrent hands, 32,768 transitions per minibatch and a peak allocation watermark of 3.38 GB. These are a snapshot through 951. The input SHA-256 prefixes are `bcc258feff667eea` and `a2b77739b35d4c69`. [Metrics](../../logs/h100_v7_live/metrics.jsonl) · [H100 stdout](../../logs/h100_v7_live/modal_v7_clean.log)

| Metric | First 100 iterations, mean | Last 100 iterations, mean | Interpretation |
|---|---:|---:|---|
| Play anchor KL, nats | .01901 | .03175 | Run maximum .03721. The .08 excess-KL penalty never activated on an iteration mean. Its implementation acts per minibatch. |
| Policy entropy | .87096 | .83366 | The sampled policy became more concentrated. |
| Oracle utility MSE | .03883 | .02593 | The privileged critic learned the hand utility target. |
| Auxiliary loss | 1.82059 | 1.47855 | Auxiliary targets improved despite the rising outcome NLL. |
| Value outcome NLL | 4.48598 | 4.66059 | Run mean 4.61186, range 4.34726–4.77378. |
| Moon rate | 16.215% | 12.148% | Fewer observations belonged to the comparatively simple explicit moon branch. |
| Pass loss, update iterations | 1.00674 | .71792 | 190 total updates, 170 by iteration 850. |
| Exact belief NLL, evaluation iterations | .83623 | .81419 | 256 sampled pre-update rollout positions per evaluation in the checked-in preset. |
| Q♠ ownership Brier, evaluation iterations | .42134 | .38989 | Only 76–103 free-queen examples per evaluation. |
| ExIt KL, searched iterations | .00977 | .00918 | 236 searched iterations, run mean .00939. |

**Play and search.** Among the 39 fixed-deal diagnostics, mean hand-utility advantage was +.00649 against the baseline and +.10029 against the heuristic. Against baseline it was −.00011 at promotion, +.00915 ± .00700 SE at 925 and +.00819 ± .00677 SE at 950. A 2,048-hand diagnostic and a full-match gate measure different outcomes. Near-zero aggregate policy loss is expected with learner-normalized advantages and the checked-in one-epoch PPO preset. The signed surrogate can average to zero with a nonzero gradient. Play LR decayed from .0000500 to .0000079. The log confirms search every four iterations at .035 on eligible positions. The completed run configuration confirms eta .03, one PPO epoch, two search worlds, a four-card horizon and distillation weight .15. With a critic available the search horizon ends in the privileged critic. The resulting targets train the public policy. V7 did not log the number of searched decisions. [Trainer](../gpu_train.py) · [Search](../gpu_search.py) · [Recorded configuration](../../models_v7/train_summary.json)

**Value.** The 149 outputs parameterize moon class and a constrained mixture over trick winner, queen captor and residual hearts. Training score `val` is joint outcome NLL. At the hand level, identical public inputs can have different realized allocations. Iteration-level NLL correlates −.931 with moon rate, including −.932 within target 75. That provides a concrete distribution-shift explanation for part of the increase. It cannot identify a causal share. Only advantages undergo batch normalization. The likelihood uses FP32 arithmetic, a .08 coefficient on the shared PlayNet optimizer and a decaying LR. Its rise began before QAT. V7 recorded neither fixed-deal value errors nor separate normal/moon NLL, so the data cannot distinguish miscalibration from changing outcome difficulty.

### All component gates

Each cell gives iteration and candidate-only/control-only wins against v6. The denominator for the percentage-point difference is **512 paired matches**, including concordant outcomes. Columns use different deal seeds. The per-comparison promotion criterion was a positive difference and one-sided exact p < .025 against each required control.

| Cycle | Play | Pass | Belief |
|---|---|---|---|
| 1 | 50 · 55/72 | 100 · 79/68 | 150 · 24/24 |
| 2 | 200 · 74/70 | 250 · 64/69 | 300 · 28/31 |
| 3 | 350 · 68/66 | 400 · 72/82 | 450 · 29/22 |
| 4 | 500 · 76/64 | 550 · 67/91 | 600 · 27/32 |
| 5 | 650 · 75/67 | 700 · 75/75 | 750 · 28/34 |
| 6 | **800 · 93/63** | 850 · 95/72 | 900 · 33/35 |
| 7 | 950 · 67/76 | — | — |

Iteration 800 gained **5.86 pp vs v6** (p=.00997) and **21.68 pp vs v5** (156/45, p=7.70×10⁻¹⁶). At 950 the challenger also went 46/48 against the promoted incumbent. Pass peaked at +4.49 pp (p=.0442) after −4.69 pp and 0 pp in the preceding two gates. Belief's final result was −.39 pp (p=.642). These are individual gate p-values across repeated looks. The run supplies no human match Elo estimate. [Match gate](../gpu_match_arena.py)

**Belief.** Sinkhorn learns marginal ownership over all plies. The existing exact update used 32 uniformly sampled transitions every eighth iteration, 118 updates total. The gate lets belief affect only non-forced focal choices on tricks 9 and 11 using four hidden worlds and frozen play. Most of the gate is insensitive to belief. Just 48–68 of 512 matches per belief gate had discordant wins. At 875 the exact NLL was .81086 and Q♠ Brier .32202 on 89 examples. At 950 they were .82249 and .47392 on 102. The diagnostic is a fresh slice from that iteration's rollout, so its label mix changes. There is insufficient evidence to attribute the gate result to temperature, network capacity or learning rate.

**Pass and league.** V7 already shared hidden worlds and per-ply action noise across candidates. Its preset used four worlds and a single optimizer step per fifth iteration. Better listwise fit coincided with gate reversals. V7 generated passes with the current network for every league seat, including historical and heuristic opponents. Play used 65% four-seat self-play, 20% single-learner games against a rotating historical policy and 15% against moon heuristics. The historical slot rotated frozen and recent weights. These choices omit the observed human pass distribution. In 47 matched original racks, humans sent 52/143 held hearts versus 32/143 for the WTA engine, passed A♥ on 1/11 chances and J♥/10♥/9♥ on 19/36. Four of 27 queen-gift recipients mooned versus three of 140 other recipients. Hand strength and selection of gifts confound this comparison. [PlayOK forensics](v7_live_forensics.md)

### Where H100 time went

The wall-clock average was **2,825 rollout hands/s** over 2,757.69 s. Arithmetic mean of the per-iteration rate was 4,998 hands/s. That field excludes arena evaluation and match gates. The 19 gates took 258.77 s. Across all rows, rollout, optimizer, pass and arena timers sum to 1,155.7, 763.3, 57.1 and 45.3 s respectively. Commits, initialization and other work also consume wall time.

| Median reported hands/s by iteration type | Before QAT, 875 rows | QAT, 76 rows |
|---|---:|---:|
| Ordinary | 6,404 | 6,250 |
| Pass only | 5,466 | 5,268 |
| Search only | 1,936 | 1,798 |
| Search and pass | 1,808 | 1,298 (4 observations) |

QAT switched at **876**. Dynamo reported eight variants of `PlayNetGPU.forward_gpu` and a `grad_mode` guard failure. That search iteration took **28.339 s** (22.133 rollout, 6.206 train, zero pass), or 289 hands/s. **880** was the first QAT pass iteration and spent **15.661 s in pass**, 403 hands/s overall. Ordinary iteration 877 already reached 6,085 hands/s. The log establishes a cache-limit event and two cold-path spikes. It does not attribute every second in the pass timer to a specific compiler operation.

## V8 implementation and measurement

| Area | Shipped v8 preset | What to read after the run |
|---|---|---|
| Value | Raise NLL weight .08 → .14. Add .75 times the sum of proper multiclass Brier scores for moon class and queen captor inside that objective. Both probabilities come from the constrained deployed distribution, including normal/explicit-moon mixing for Q♠. | `val` remains raw NLL. `val_nll_normal`, `val_nll_moon` and `val_event_brier` identify which outcomes changed. |
| Held-out value | On iteration 1, every 25 and the last configured iteration, run the exported integer head on one position per fixed independent baseline-arena deal at ply 5, 21 or 37, zero-based. Use 64 seeded outcome draws and compare acting-seat expected utility with settlement of that same hand. | `val_u01_brier` is MSE against settled [0,1] utility, `val_mae` is absolute error and `val_eval_n` is the hand count. For hands that actually end the match, `val_terminal_brier` uses binary winner labels, with denominator `val_terminal_n`. Other hands use the WTA continuation LUT. The primary-target cohort is 75 and trajectories can change as play changes. |
| Belief | Keep Sinkhorn and unit sampler temperature. Every fourth iteration, use a common random ply for 32 positions plus a gate ply for up to 32 non-forced learner positions. Differentiate the exact joint Gibbs log partition, normalized per position by its uncertain-card count. Common-ply rows share a lattice despite different voids and quotas. | Compare `bel_gate_dp_nll` and `bel_gate_qs_brier` with overall metrics and inspect `bel_gate_qs_n`. These are sampled before that rollout's update. Require match wins for promotion. |
| Pass | Every second iteration score 64 deals × 8 hidden worlds × 16 candidates. This preserves the former 8,192 candidate-world trajectories per update. Estimate noise from **paired**, within-world centered action utilities. Shrink low-signal relative targets before Huber and listwise KL. Keep target temperature .075 and KL weight .25. | `pass_shrink_mean`, `pass_raw_u_range`, loss and paired gates. Cadence increases pass computation per training iteration by roughly 2.5×. Monotonic match wins are not established. |
| League | 55% self-play, 15% recent snapshots, 10% frozen v7 play with frozen shipped passes, 12% human-style opponents and 8% original moon heuristics. Each non-self cohort retains a random learner seat. The human style also controls non-focal passes and plays for a subset of DMC deals, constant across candidates. | `--human-frac` adjusts the human share and consumes the residual heuristic share. The stress opponent retains A♥, preferentially sends middle-high hearts and broadens moon attempts after receiving Q♠ when it has heart and boss-card control. On 32,768 random racks (seed 31), it sent **1.120 hearts per triple**, passed A♥ on 9.9% of holdings and J/10/9♥ on 54.1%. These are synthetic behavior checks. |
| PPO and search | Keep eta .03, KL target .08, initial Play LR 5×10⁻⁵ and one PPO epoch. Search every 8 iterations with .035 eligible sampling, 4 worlds, horizon 4 and coefficient .15. The nominal world budget per eligible decision averaged across iterations matches v7. Fewer roots and more worlds trade coverage for lower target variance. | `search_rows`, `search_eligible_rows`, ExIt KL, fixed-match gates and wall time. The aggregate v7 logs do not identify an optimal horizon or distillation weight. |
| Compilation | Separate compiled learner policy inference and gradient-update code objects. The inference entry supports variable batch sizes. DMC uses the same learner inference path and an eager single PassNet gradient step. The v8 preset starts QAT on iteration 1 from exported weights, removing a scheduled mid-run precision switch. Fractional QAT remains selectable. | Cold compilation still costs time. Compare first pass/search and steady medians separately on an H100, plus completed hands per wall-clock hour. |
| Warm start and gates | Prefer the volume's `/vol/runs/v7_playok_wta_clean/play_best.ihbn`, falling back to mounted `models/play.ihbn`. Require a v3 rules-3 play payload, use the mounted pass/belief components, and pin historical v6 and v5 play bytes from Git. The v7 anchor leads the gate and anchors PPO. | Inspect the starting hash and checkpoint anchor hashes. The local shipped play at the time of verification was still v6 (`654196632d0d`, rules 2). Use a separate `v8_` output directory. |

The first hardware comparison should use the same 55-minute ceiling and retain the gate threshold. Compare terminal Brier and MAE on common eval deals, then independent duplicate match seeds against the iteration-800 champion. For attribution, vary one of the value objective, exact-DP update, pass shrinkage or human fraction at a time with the other settings fixed. A single 512-pair gate cannot establish a human Elo gain.

## Verification and launch

- The unmodified `ml/test_gpu_parity.py` passed, including rules and model parity, QAT, exact value NLL, all three component gate paths and checkpoint resume.
- The additional three-iteration CPU v8 regression exercised PPO warmup, active PPO, ExIt, pass DMC with human opponents, exact Gibbs and QAT. Held-out MSE was **.03217, .03188, .03180** and MAE was **.11615, .11188, .11002**, on 24 deals per evaluation. All monitored losses were finite. The smoke deliberately switches QAT at iteration 3. It passed on a fixture and again with the downloaded v7 champion `83bd80aece3f`. The metrics here are from the champion run.
- CPU Dynamo on PyTorch 2.15 captured two complete inference graphs and three update graphs with zero reported graph breaks or cache-limit errors. The production image uses PyTorch 2.6 on CUDA. The H100 compiler, throughput and playing-strength outcomes remain unmeasured.
- The new exact loss and gradients agreed with the existing exact-DP reference at plies 4, 33, 42 and 51. The bundled Rust/WASM loaders accepted all three produced exports. Rules ID was 3. Play, pass and belief architecture IDs were `0x10004`, `0x10003` and `0x10001`. [Regression test](../test_v8_training.py)

Reproduce the champion-backed check from the repository root with `IRONHEART_V7_PLAY=models_v7/play_best.ihbn ml/.venv/bin/python ml/test_v8_training.py`.

### H100 launch

From the IronHeart repository root after promotion

```sh
uvx --from modal modal run --detach ml/modal_h100.py --v8 --run-name v8_playok_wta --iters 2000 --max-wall-minutes 55
```

Launch arguments and pinned anchor hashes were checked locally with the remote call stubbed. No Modal invocation was made.
