# Value-only pilot, December 3, 2026

Decision: hold the candidate; keep the final dataset closed and production unchanged.

## What ran and why

The Rust replay pilot from experiment-log entry 16 supplied 19,881 training and 4,485 selection rows, grouped into 698 and 165 deal families. Final contains 161 separate families and was not opened. Collection used the pre-audit engine at e70d5b9; the new endgame tie policy and heart-lead fixes were not retroactively part of those teachers. This remains a frozen historical-teacher control, not replay from the revised controller.

The fit froze the production integer embedding, trunk, policy, tactical projection, belief and passing. Only the 149-output value projection was optimized. Loss was outcome NLL + .35 event Brier + four-seat U01 MSE + .5 root-focal sibling-gap MSE. Each sibling pair reads the same root player's utility even when its child actors differ. The full training split fit in one batch, preserving every sibling pair. The local CPU completed the exact-export selection run in approximately 53.5 seconds; no H100 was used.

Command:

```sh
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 ml/.venv/bin/python ml/train_value_replay.py \
  --manifest ml/data/v9_leaf_pilot/packed/manifest.json --model models/play.ihbn \
  --out-dir ml/checkpoints/v9_leaf_pilot_s42_exact_selection \
  --epochs 400 --batch-size 32768 --lr 0.0001 --seed 42 --device cpu \
  --max-wall-minutes 8 --no-final
```

## Selection result

| Error on the sampled selection queries | Incumbent | Selected step 351 |
|---|---:|---:|
| Four-seat U01 MSE | .04309401 | .04300166 |
| Root-focal first-leaf MSE | .02931487 | .02954506 |
| Root-averaged sibling-gap MSE | .05501620 | .05441646 |

These are selection results after repeated looks, not final estimates or strength gains. Global value error and sibling-gap error improved slightly while root-focal leaf error worsened. Because the leaf is the actual value query inside production continuations, the global improvement alone is insufficient to advance this candidate. The root-focal leaf criterion was inspected as a mechanism check, not a statistically established regression. No full-match candidate test or final-data evaluation was performed for this fitted checkpoint.

The candidate hash is `5a0724150a17976a35f918fa7d9895a730b5bb04d17bbafb4e8bf965f86d0976`. Its payload remains local under the run directory. All non-value descriptor hashes and the original header stayed identical. The [full selection summary](../../docs/experiments/v9_value_only_pilot_selection.json) preserves losses, bucket/family statistics, flags, model/shard identities and load history. Initial train/reference parity max absolute error was below 1e-6.

## Implementation corrections from review

The first implementation saved the last weights under the best earlier step label. Parent integration now snapshots the head and exact exported bytes at the winning step, restores that snapshot, and returns untouched incumbent bytes if there is no selection improvement. A regression forces a best-first/worse-last schedule and checks the exact selected payload.

QAT used FP32 rounding while the generic IHBN exporter divided in FP64, which can differ by one integer at a half-bin. The targeted exporter now uses the same FP32 quantizer as training. The generic Python IHBN writer was also corrected to use Rust-compatible FP32 scale/division, covering future joint/offline exports without modifying existing checkpoint bytes. Selection scores each immutable exported payload through frozen integer inference, preserving original trunk scales. Tests include the reproduced .8079408/.2067565 half-bin case. `--no-final` now skips the final split even when it exists. Unknown tokens, missing incumbent identity, impossible target support and minibatches that would drop sibling pairs fail at the input boundary.

Paired final-loss reporting is implemented, including exact-byte candidate and incumbent evaluation on the same rows and family bootstrap of leaf-focal and root-averaged sibling changes. It has not been used on the final data. Row averages describe this branch-biased sampler, not natural production calibration. The data have no pass-origin branches.

## What this changes next

The independently reproduced [value support audit](value_support_audit.md) proves a separate representation limit. A better fit of the existing head cannot remove that support floor. Keep this fit as a control. First measure the deployed contribution with a candidate-only zero value blend under frozen policies and opponents; then test a sound exact-outcome correction or a versioned direct/residual value representation. Do not reinterpret old checkpoint components in place.
