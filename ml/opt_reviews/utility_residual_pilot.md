# Flexible value residual pilot (offline, bounded)

Decision: **hold.** No configuration in the tested preset beat the frozen
baseline on the selection split while respecting the guards, so the retained
result is the untrained baseline. The final holdout was not opened, no Rust or
export path was touched, and production remains at `models/play.ihbn`.

This is a bounded one-preset offline experiment to decide **whether a versioned
flexible value representation is worth designing**, before committing to a new
IHBN/Rust ABI. It is not a strength measurement and not a promotion gate.

## Why this exists

The held value-only fit re-weighted logits inside the existing 149-output
factored head and slightly improved global and sibling error while worsening
root-focal leaf error. Separately, `value_support_audit.md` proves the factored
head's fixed-component expectation cannot represent a forced loss: on its
reproduced witness the minimum seat-0 U01 is **0.622700**, while the exact
outcome is 0. A better fit of the same head cannot remove that support floor.

This pilot asks the narrower offline question: over legal public features and a
frozen trunk, can a small residual over the incumbent's own cached utility
reduce the runtime utility error substantially enough to justify the versioned
representation work?

## Model under test

* **Frozen trunk.** `models/play.ihbn` (SHA256 `654196632d0d3a44c1b50311ce961fbf5c2cf003cac277170c650d835f33e7b7`)
  is loaded exactly as the held control does: stored INT8 trunk operands plus
  exported scales, QAT on, no gradients. Trunk activations `z` (128-d) are
  precomputed once per split.
* **Baseline.** `reference_u` (the incumbent's cached Rust `value_rel`) is the
  residual-free prediction. Frozen-reference parity was checked before the fit:
  max |factored prediction − `reference_u`| = **5.96e-07** on selection.
* **Features (140-d).** `[z(128) | reference_u(4) | row-centered relative target
  gap(4) | root-seat relative scores(4)]`. Every term is public: a frozen
  activation, the incumbent's own cached value, per-seat match scores and the
  target score. The supervised label `target_u` is **excluded** (see the leakage
  correction below).
* **Residual head.** MLP `140 -> 32 (ReLU) -> 4`, final projection zero-init, so
  the initial residual is exactly zero (recorded `residual_max_drift_vs_baseline
  = 0.0`).
* **Prediction.** `softmax(log(clamp(reference_u, 1e-6)) + residual)`. This keeps
  the baseline epsilon floor and the probability simplex while admitting
  arbitrarily low actor utility, so it can in principle represent the forced
  loss the factored head cannot. It is not bit-identical to the baseline head;
  no such claim is made for a new head.
* **Loss.** Four-seat U01 MSE + 0.5 × root-averaged sibling-gap MSE, leaf rows
  weighted 3× (predeclared: train where runtime queries land). Sibling pairs
  reuse `build_sibling_pairs`/`_sibling_batch_loss` from `train_value_replay.py`
  unchanged. No outcome NLL: a direct utility has no outcome distribution.
* **Selection rule.** Primary: selection root-focal leaf MSE strictly improves.
  Guards: overall all-seat MSE and root-averaged sibling-gap MSE no worse than
  baseline. Fallback: baseline retained when no update qualifies.

## Command

```sh
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 ml/.venv/bin/python ml/train_utility_residual.py \
  --manifest ml/data/v9_leaf_pilot/packed/manifest.json --model models/play.ihbn \
  --out-dir ml/checkpoints/v9_utility_residual_s42 \
  --max-updates 1000 --lr 0.001 --lr-min 0.0001 --weight-decay 0.0001 --seed 42 \
  --device cpu --threads 4 --max-wall-minutes 5
```

Ran on CPU with 4 threads, 1000 updates (no early stop), **8.97 s** wall clock,
well under the 5-minute budget. Data: train 19,881 rows / 698 families; selection
4,485 rows / 165 families. Manifest `ironheart.value-replay.v1`, producer commit
`a1412f14025818fcae4b255fc43c832c6758be3b`. Final (161 families) was never
loaded.

Source hashes recorded in the summary: `train_utility_residual.py =
1a882ebb8e3593666914c67882e9227b994cf2f8429dc6696f07675d5fc593c9`,
`train_value_replay.py =
e35d0f78c79f072450fd73abfd4bcc026fc0836481566eb765da44830e32d219`.

## Result: no qualifying improvement

| Selection error | Baseline | Best update in history (all-seat) | Selected |
|---|---:|---:|---:|
| All-seat U01 MSE | 0.04309511 | 0.0430834 (step 3) | 0.04309511 |
| Root-focal leaf MSE | 0.02930931 | 0.029491 (step 3) | 0.02930931 |
| Root-averaged sibling-gap MSE | 0.05501615 | 0.0550143 (step 3) | 0.05501615 |
| Sibling pairs | 6008 | 6008 | 6008 |

No update satisfied the leaf-primary rule. The best all-seat and sibling-gap
values in history were marginally below baseline (step 3), but the leaf-focal
error — the predeclared primary criterion and the actual runtime query — was
already above baseline there, so the query never qualified. The retained head is
the baseline and `selected_flag` is `false`, `selected_update` is `-1`.

Training loss fell monotonically (0.0682 → 0.0463) while selection error rose
gradually and then worse:

| Update | Train loss | Selection all-seat | Selection leaf-focal | Selection sibling-gap |
|---:|---:|---:|---:|---:|
| 1 | 0.068167 | 0.0430892 | 0.0293616 | 0.0550151 |
| 50 | 0.066457 | 0.0438863 | 0.0302258 | 0.0549292 |
| 200 | 0.057782 | 0.0481012 | 0.0335953 | 0.0568325 |
| 500 | 0.049624 | 0.0525675 | 0.0358225 | 0.0597430 |
| 1000 | 0.046298 | 0.0544189 | 0.0362164 | 0.0611399 |

This is a clean overfit to the 698 training families with no generalization to
the 165 disjoint selection families. The residual head has 4,644 parameters and
the training set offers a fixed, branch-biased sample; it reduces train error by
fragmenting into family-specific corrections rather than learning a transferable
utility correction.

Paired family bootstrap changes (candidate − baseline, negative is better;
exploratory since selection was inspected repeatedly, not inferential):

| Quantity | Family mean Δ | 95% interval |
|---|---:|---|
| All-seat MSE | 0.000000 | [0.0, 0.0] |
| Root-focal leaf MSE | 0.000000 | [0.0, 0.0] |
| Sibling-gap MSE | 0.000000 | [0.0, 0.0] |

These are exactly zero because the selected model equals the baseline.

## Leakage correction (kept for the record)

The first construction of the feature vector included `target_u` and its
row-centered form. That is the supervised label; with it in the inputs the fit
reported a 34× reduction in all-seat selection MSE (0.0431 → 0.0012) and looked
like a large success. A targeted ablation isolated the cause: removing the label
columns, the same 1000-update preset gives selection all-seat MSE **0.0529**,
i.e. worse than baseline — the "improvement" was pure label copying. The feature
builder now excludes `target_u`, a regression test asserts the features are
invariant to the label, and the affected run directory was deleted before the
reporting run. The ablation is why this pilot reports a negative result rather
than a spurious positive one.

## Interpretation and limits

* **No promotion, no strength claim.** The experiment is offline selection-only.
  It says nothing about match strength, Elo, or live behavior.
* **Selection is not final evidence.** The selection split has been inspected in
  prior entries and was inspected repeatedly here. The bootstrap intervals are
  exploratory. No final split was read; a locked candidate would need a single
  fresh final read, which this pilot deliberately does not perform.
* **Representation claim is unchanged.** The feasibility argument stands: a
  log-space residual over clamped baseline utility *can* represent the forced
  loss (a unit test drives seat 0 to < 1e-6 on the .6227 support fixture while
  staying on the simplex). This pilot shows only that the tested tiny MLP, this
  feature set and this data volume do **not** find a transferable correction; it
  does not refute the representation argument.
* **Data provenance.** All rows are pre-audit play-origin teacher play from the
  historical controller. The distribution is branch-biased (leaf and sibling
  queries oversampled) and contains no pass-origin branches, so it cannot support
  a production-calibration or pass-origin gate claim.
* **One preset.** Hidden 32, LR 1e-3 cosine to 1e-4, weight decay 1e-4, leaf
  weight 3, seed 42. No tuning was performed, by design. A different capacity or
  regularisation schedule is a new experiment, not a re-interpretation of this
  one.

## What this implies for the versioned-representation decision

The offline pilot does not yet justify designing a new Rust/IBN ABI on the basis
of learned value accuracy from this dataset. Two things would be needed first:
more independent training families (or a stronger generalisation signal) so a
small flexible head does not simply memorize families, and an evaluation split
that is not repeatedly inspected. The representation limit itself is real and
separately proven; it remains an argument for the correction on structural
grounds, not for a particular learned head.

## Artifacts

Ignored by git, under `ml/checkpoints/v9_utility_residual_s42/`:

* `residual_head.pt` — winning (baseline) head state, `selected_update = -1`,
  `in_dim = 140`, `hidden = 32`.
* `summary.json` — full identity: model/shard hashes, source hashes, config,
  frozen-reference parity, initial-vs-baseline metrics, per-update selection
  history, iterations, load history, `final_result: null` with an explicit
  "not loaded" status.

Tests: `ml/.venv/bin/python ml/test_utility_residual.py` — 15 checks, all
passing, including initial-residual-is-zero, hero-zero support representation,
frozen-payload-no-gradient, cross-actor sibling rotations, best-snapshot restore,
baseline fallback, a loader that refuses any `final` access, feature-excludes-label,
and the no-export/no-deployment prototype claim.
