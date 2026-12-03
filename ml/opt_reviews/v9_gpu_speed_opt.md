# IronHeart v9 H100 throughput review

**Keep the b7 training recipe and its 25-iteration checkpoint interval.** Overlap ordinary volume uploads with the next rollout. The supplied H100 telemetry implies **6.0–6.9 minutes of recoverable upload time per 2,000 iterations** if 79 nonfinal uploads overlap completely. At 90% overlap, the projection is **7,450–7,630 effective hands/s**, or **35.8–36.7 minutes**, versus approximately **6,500 hands/s and 42.0 minutes**. This estimate gives zero credit to model or environment speedups. All new execution measurements below come from the local Apple M6.

## Where H100 time goes

| Operation | Supplied duration | Contribution at the reported cadence |
|---|---:|---:|
| Regular self-play | 0.45 s | Every iteration |
| Training | 0.49–0.52 s | Every iteration |
| Counterfactual pass update | 0.20–0.21 s | About 0.10 s/iteration at 1 in 2 |
| ExIt increment over regular rollout | 1.74 − 0.45 = 1.29 s | About 0.032 s/iteration at 1 in 40 |
| Arena eval | 0.81 s | About 0.032 s/iteration at 1 in 25 |
| Explicit volume upload | 4.52–5.25 s | 0.181–0.210 s/iteration at 1 in 25 |

The arena timer excludes pre-update exact-DP diagnostics, full-match gates, export, checkpoint serialization and upload. Training's printed hands/s also excludes eval. The rounded component samples and the supplied overall rate cover different windows. The projection anchors to the overall rate to avoid double counting. For 16,384,000 hands, projected seconds equal 2,520.6 minus 79 × measured commit seconds × overlap fraction. If only half of upload time is hidden, expect **7,000–7,080 hands/s and 38.6–39.0 minutes**. Promotion frequency, volume bandwidth and the final drain affect the result.

## Measured local changes

Baseline source was `40a4ed579958f71e3155e60fbe3bcee6b14faa60`. Both sides ran the same eager PyTorch 2.15 harness, seeds and FP32 QAT operands. The CPU used two threads. The fixture used 32 deals, 416-transition minibatches, one epoch, real v3 networks, a four-cohort opponent mix in addition to self-play, two search worlds, and 8 × 2 × 4 pass branches. Each timed component had one warmup and three samples. CPU entries are medians of three process medians per version. MPS entries are synchronized medians from one run per version. These small batches emphasize launch and weight preparation costs.

| Component, milliseconds | CPU before | CPU after | MPS before | MPS after |
|---|---:|---:|---:|---:|
| 52-ply rollout | 351.42 | 87.13 | 489.13 | 172.73 |
| Rollout including ExIt | 838.34 | 285.58 | 1,549.09 | 686.77 |
| PPO, oracle and belief update | 133.06 | 183.78 | 96.03 | 88.05 |
| Pass DMC | 165.39 | 64.17 | 214.86 | 77.96 |
| Exact belief eval, 32 rows | 55.15 | 41.34 | 181.40 | 97.63 |
| Duplicate single-hand neural eval | 335.70 | 95.04 | 389.51 | 112.51 |
| Fixed-position Brier, 32 rows | 6.94 | 8.40 | — | 6.78 |
| Exact paired test, 512 binary pairs | 11.41 | 1.23 | — | 1.39 |

The CPU sweeps showed slower median update and fixed-Brier times. CPU update run medians ranged from 126 to 243 ms on the changed code. A separate 12-pair CPU check alternated baseline and v9 against matching inputs and optimizer states. The median within-pair v9/baseline time ratios were 0.991 for the update and 0.937 for Brier. CPU timings varied substantially on this shared host, so the H100 estimate gives neither component a speed credit. The 512-pair benchmark measures the statistical test alone. The full-match gate's stopping time depends on the deals and opponents.

At **8,192 rows**, an independent MPS v3 policy microbenchmark took **12.06 → 8.17 ms/forward**, including cache construction amortized over eight calls. At **16,384**, it took **22.89 → 17.10 ms**. Doubling rows on the optimized path slightly lowered decisions/s on MPS. An eight-forward CPU profiler trace counted **2,960 → 1,326 ATen calls**, **40 → 6 weight-max reductions**, and **72 → 38 round operations**, including setup. ATen counts include nested operations and measure host dispatch, not CUDA kernels.

## Implementation and invariants

- **Checkpointing and timing** — `gpu_train.py`, `modal_h100.py`. The training thread still serializes optimizer, model, league, champion and RNG state to an atomic checkpoint. A single worker commits the volume after ordinary saves. Before replacing checkpoint or promoted files, the trainer joins the previous upload. Baseline, promotions and shutdown have synchronous durability boundaries. Worker failures propagate. Resume still restores champions and trims log records beyond the committed iteration. While an upload is pending, a hard kill can recover only the last durable checkpoint. Iteration 1, periodic, elapsed-time and final saves remain. Eval alone no longer forces a save. Modal also performs periodic background commits. [Modal volume semantics](https://modal.com/docs/guide/volumes#volume-commits-and-reloads)
- **Self-play and observations** — `gpu_train.py`, `gpu_env.py`, `gpu_models.py`. Quantize live PlayNet weights once per inference scope, use the same integer operands and per-channel scales as the frozen inference path, and remove the temporary tensors before autograd. The first play and final four plays have a singleton legal set. Their value, ownership and oracle training records remain, and the trainer consumes the original random draws. It skips unused policy forwards and tactical expansion there. League slices reuse tensor views and advance their ply metadata. Four per-seat pass features are computed once per deal. Thirteen-card prefix counts fit in INT32. Typed trajectory buffers cast on assignment. The bounded opponent pool rotates on-device and stores CPU tensors in checkpoints. Four v3 snapshots occupy about 58 MiB.
- **Training** — `gpu_train.py`, `gpu_models.py`, `gpu_belief_dp.py`. The STE reuses scaled operands. Value NLL and event Brier share their masked logits. Sinkhorn reuses masks and constants through all eight normalization and five Newton steps and avoids computing unused training diagnostics. The training loop queues scalar metrics on-device until JSONL collection. CUDA stream events time phases without a device-wide fence between them. The existing fused CUDA AdamW, gradient clipping, FP32 masters, BF16 policy and exact QAT autocast exclusions remain in effect.
- **Pass and ExIt** — `gpu_train.py`, `gpu_search.py`. At the v8 defaults, 64 deals × 8 hidden worlds × 16 candidates yields 8,192 simultaneous **full counterfactual hands** per pass update. This accounts for much of its cost. The new pass sampler computes common Gumbel noise once per deal/world and broadcasts it across candidates. Equal-sized pass batches reuse the rollout's four compiled step graphs. Unequal sizes use the existing eager step. ExIt still samples eligible decisions at each of 47 plies, solves the exact public belief DP, branches legal candidate/world pairs and bootstraps at the configured horizon. Training writes improved targets directly into selected rows. It skips unused search diagnostics, eliminates a boolean compaction and combines two scalar reads for the exact candidate width and dead-row check. Forced leaf decisions preserve sampler draws.
- **Evaluation and promotion** — `gpu_belief_dp.py`, `gpu_match_arena.py`, `gpu_train.py`. Exact-DP marginals contract the already computed prefix and suffix lattices across all card positions. Arena summaries share one transfer for the two arms' outcome metrics. Fixed Brier uses only trunk and value head. Incumbent Brier can be reused for identical exported bytes on the same fixed positions and seed. The exact paired-tail DP divides integer weights by their greatest common divisor. Deals, tie shares, tails, thresholds, export drift checks and gate cadence are preserved.

Data-dependent work remains in ExIt subset/pair compaction, the search lattice feasibility check, exact-DP evaluation buckets, optional calibration and full-match termination. Whole-rollout CUDA graph capture would have to accommodate these data-dependent sizes and RNG. Self-play already preallocates its 52-ply trajectory. Persistent buffers or speculative padding offered no demonstrated advantage here.

## H100 launch settings

Use the existing b7 command with a fresh v8-compatible directory such as `--run-name v8_v9_speed_b7`. The following arguments identify the recommended throughput settings. Carry forward b7's remaining search, pass, optimizer, QAT and wall-budget overrides from the original launch.

```text
--v8 --batch-games 8192 --minibatch-size 32768 --ppo-epochs 1
--pass-every 2 --search-every 40 --eval-every 25 --gate-every 50
--ckpt-every 25 --ckpt-minutes 8
```

The launcher enables `background_commits`, `compile_models` and `bf16` by default. Upload overlap is the largest defensible H100 wall-time gain. BF16 was already enabled in the launcher and integer QAT arithmetic runs in FP32 with TF32-compatible integer inputs. Low allocated VRAM provides room for experimentation but supplies no measurement of SM utilization, HBM bandwidth or kernel occupancy. At the recommended settings each iteration has 425,984 transitions and 13 full PPO minibatches. Doubling environments alone doubles updates per policy collection. Doubling the minibatch too changes gradient noise. Neither change has established sample efficiency here. Increasing the existing checkpoint interval is optional and increases the potential replay window after a hard stop. The trainer also schedules learning rate against elapsed wall time when a wall budget is set. A faster run can therefore reach a given iteration at a different learning rate even with identical sampling code and flags.

## Verification

- `python3 ml/test_gpu_parity.py` passed on the local PyTorch 2.15 environment and on the Modal-pinned PyTorch 2.6.0 CPU build. Both included full-hand observation parity, QAT/model checks, shared-first settlement and checkpoint/resume.
- `IRONHEART_V7_PLAY=models_v7/play_best.ihbn python3 ml/test_v8_training.py` passed on both versions. The existing Rust/WASM loaders accepted rules-3 play (3,762,816 bytes), pass (748,088) and belief (974,720). The complete smoke test captured 2 inference / 3 update graphs on 2.6 and 3 / 3 on 2.15 across warmup and QAT transitions.
- `python3 ml/test_v9_throughput.py` on 2.6 captured 2 cold policy graphs, 1 update graph and 4 step graphs. **Zero additional graphs** across four weight updates and across 156 further rollout and 52 same-shape DMC plies. Fresh cached policy logits matched eager QAT exactly in that test. A separate CPU Inductor BF16-autocast run on 2.6 reused one graph across three changing weight sets, with maximum absolute compiled/eager difference 8.2e−8. CUDA Inductor, CUDA phase timings and H100 throughput require an H100 run.
- The commit regression test used real checkpoint files and a blocking callback. The next rollout started before an ordinary upload finished. With eval every iteration, durable callback iterations were 0, 1 and 3. The failure case propagated an injected upload exception. The test used a local callback in place of the Modal service.
- Exact belief self-tests passed on CPU and MPS. Search passed **79/79** CPU checks. In seeded baseline/v9 comparisons, action, dense and sparse observations, old log-probability, advantage, ExIt policy and eligibility hashes matched on both local backends. Every reported update loss, pass loss, exact-belief metric and arena outcome also matched per backend. The CPU fixed Brier and exact paired p-value agreed on the benchmark fixture.
- Reproduce the timing fixtures with `ml/.venv/bin/python ml/opt_reviews/bench_v9_gpu.py --profile`, `--device mps` or `--device mps --scaling`. For baseline measurements, run the same harness against the baseline modules. Added verification files are `ml/test_v9_throughput.py` and `ml/opt_reviews/bench_v9_gpu.py`.
