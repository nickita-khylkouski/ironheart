# Exact-sweep leaf experiment

Opt-in, candidate-only experiment for the value-support defect documented in
`value_support_audit.md`. HEAD e4eff03. It adds one new switch, off by default,
that replaces a neural value leaf with an exact point settlement only when
public information proves every remaining trick is forced for the acting
leader. No checkpoint semantics change and no controller default changes.

## Claim

At an empty table (`trick_len == 0`) where the acting seat is the leader
(`trick_leader == seat`) with a nonempty hand, define
`unseen = FULL - played - hand` (the union of the three opponents' hands). If
**every** card in `hand` strictly outranks **every** unseen card of the same
suit, then every legal own lead wins the trick: opponents must either follow
with a strictly lower card or discard, and a discard cannot win. The leader
therefore keeps the lead and takes every remaining penalty card.

Settlement is deterministic and uses only public information:

```
raw = view.hand_points
raw[seat] += 26 - sum(raw)          // all 26 penalty points are scored or unplayed
u = hand_outcome_utility_with_rules(
        view.match_scores, raw, view.target_score, view.objective, view.allow_moon_minus_26)
```

The full four-seat utility vector is returned through the same terminal path
used by rollouts, so the actual moon, objective, target and tie rules apply.
No sampled private opponent hand and no `initial_hand` are read. Known pass
cards are not needed. A single winning current card or a partial trick is not
accepted, because the proof requires the whole hand to dominate the whole
unseen suit set.

## Placement

The check is invoked only at the existing first eligible neural value leaf in
`rollout_until` (play continuations) and `eval_pass_on_worlds` (pass
continuations), inside the existing gate:

```
leaf_val.is_none() && neural_value_leaf_blend > 0.0
    && !has_active_moon_run(&st)
    && neural_value_leaf_trick <= st.trick_idx < 11
```

It fires before the neural forward pass, so it affects both play and pass
continuations. With the exact flag off and no diagnostic counters, the proof is
never computed and the existing policy/value computation is unchanged. Wall-clock completion can still vary across builds or scheduling. Ordinary DD
roots (root solve and the trick-11 two-trick cutoff) are untouched; only the
in-loop neural leaf is affected. The exact settlement is the terminal utility
for the requested root seat, so no `.35` blend or rollout is applied on a
corrected leaf (the remaining play is forced, so the blend would be blending
against noise). The existing `.35` blend and all other controller settings are
preserved where the proof does not hold.

## Flag and configuration identity

- `PimcConfig.neural_value_exact_sweep: bool`, default `false`, initialized in
  every constructor (`fast`, `standard`, `deep`, `ultra` native and WASM).
- Arena `--exact-value-sweep` sets only the candidate's flag via
  `apply_options`; control and defenders keep the production value.
- The arena effective-configuration identity, the summarizer field check, and
  the `--aa` conflict list all include the new field, so mixed or missing
  configurations are rejected rather than silently combined.

## Diagnostics

Optional, off by default, purely observational:

- `GrandmasterBot::with_leaf_diagnostics(first, proved)` /
  `set_leaf_diagnostics` attach two `Arc<AtomicU64>` counters; `leaf_diagnostics`
  returns them.
- The arena `--leaf-diagnostics` attaches one shared pair to candidate and
  control only (not defenders) and reports `first_leaf_queries` and
  `proved_leaf_queries` after execution, scoped as
  `candidate_and_control_aggregate`.
- Diagnostics compute the proof once per first leaf query for counting but do
  not override controller output. Override happens only when
  `neural_value_exact_sweep` is set.
- Counters are concurrent aggregates; they do not claim a family denominator
  and no global static is used.

Limitation: counters are shared between candidate and control, so the reported
totals are a combined aggregate, not per-arm. The parent should run a
candidate-only control if a per-arm split is needed.

## Tests

```
cargo test --lib search::pimc                 # 11 passed
cargo test --lib arena_v5::wta                # 6 passed
cargo test --lib                              # 161 passed, 0 failed, 5 ignored
cargo build --lib --bins --examples --tests   # clean
```

Coverage actually exercised (no fabricated strength):

- `exact_sweep_positive_matches_double_dummy`: the reachable 32-card witness
  (seat 0 leads trick 8 holding the four outstanding hearts plus A♠) proves
  `true`; the proof vector equals exhaustive DD (`1_000_000` nodes), including
  DD[0] = 0.
- `exact_sweep_rejects_partial_table_nonleader_and_losing_card`: partial table,
  non-leader and a single displaced top card each return `None`.
- `exact_sweep_matches_dd_across_seeded_three_trick_states`: 960 legal
  three-trick states (160 seeded deals × 3 objectives × 2 moon rules), 171
  proved positives across all four acting-leader seats, each compared against
  exhaustive DD (`5_000_000` nodes) within 1e-3. The test asserts at least one
  positive actually ran.
- `exact_sweep_flag_is_isolated_to_candidate_config`: the flag is the only
  difference; every other field is inherited; all default constructors keep it
  off.
- `leaf_diagnostics_count_first_queries_and_proof_matches`: counters attach and
  advance; diagnostics do not override; the default profile computes no proof.
- `arena_wta` tests: `--exact-value-sweep` reaches only the candidate, `--aa`
  conflicts with both new flags, and the summarizer rejects a missing or
  differing `exact_value_sweep` identity.
- Existing `value_leaf_rotates_actor_output_and_settles_with_live_rules` and the
  full lib suite still pass.

## What was not measured

No aggregate rate claim is made. No full-arena or release run was performed
and `target/release/ironheart` was not rebuilt or replaced; only debug
library/example/test and the debug binary were built. No strength, Elo, or
family denominator is claimed. The parent should run the controlled query
diagnostics (candidate-only if per-arm counts are wanted) before any
aggregate statement.

## Parent integration corrections

Candidate and control now receive separate counter pairs. The JSON reports each focal controller's first queries and proof matches independently; defenders remain excluded. Effective configuration records instrumentation so diagnostic and ordinary timing runs cannot be silently combined. Symmetric A/A diagnostics are permitted; a candidate-only exact override still conflicts with A/A. Both insertion points retain the original loaded-play-network requirement, so a model-free rollout cannot count nonexistent neural queries or repeatedly apply this leaf experiment. The positive-DD test now requires actual proved positives from all four leader seats, not merely sampled positions from them.

A single-family mechanism smoke reports no confidence interval. It measures wiring and query coverage only; it cannot establish a strength difference.

### Review and test-fixture correction

Independent review found no production correctness blocker, but the original diagnostic fixture expected a query without a loaded net. Parent integration keeps the model gate, asserts zero counters without a model, then attaches production play and requires exactly one first query and one proof match. Its observed diagnostic rollout utility must equal the uninstrumented controller. The full post-correction test results are recorded after execution; the earlier suite count describes the implementation snapshot before these integration corrections.

Instrumentation does not replace values, but its work can affect a deadline-limited search. Both focal arms use the same instrumentation in a diagnostic run, and the identity prevents pooling instrumented and ordinary runs. The fixture equality test concerns one fixed rollout, not a guarantee of identical full-match paths under a clock.

## Completed GM-ultra query smoke

One development family, 1048192, completed four full-match rotations per arm with four workers, target 75, .35 value blend and unchanged production payloads. Candidate alone enabled exact sweeps. Candidate/control each had separate instrumentation; defenders had neither. Executable CRC32 `e37a2057` identifies this experiment snapshot.

| Focal controller | First leaf queries | Public sweep proofs |
|---|---:|---:|
| Exact-sweep candidate | 155,167 | 11,458 |
| Unchanged-value control | 178,847 | 13,529 |

These are repeated simulated queries over one deal family, not independent positions or a representative production frequency estimate. The arms follow different game paths and therefore have different query denominators. The observation establishes that actual search reaches the proved class; it does not count how many predictions were outside representable support, how much root rankings improved, or a match-strength gain. The one-family outcome was one candidate first-place share against two control shares in four matches per arm. There is no identified confidence interval from one independent family. This is a mechanism smoke, not a promotion gate; keep the flag off by default.

[Raw query report](exact_sweep_query_dev1048192.json) preserves the effective configurations and all outcomes. Command:

```sh
RAYON_NUM_THREADS=4 target/release/ironheart arena-wta \
  --tier gm-ultra --target 75 --models models \
  --research-profile production --control-profile production \
  --exact-value-sweep --leaf-diagnostics --pool development \
  --first-family 1048192 --families 1
```

After parent corrections, release library tests passed 162 with five ignored. The seeded proof/DD test explicitly printed 171 proved positives in 960 states and positive coverage of all four leader seats. The fresh WASM package passed real-model loading, heart-lead legality and settlement checks. The smoke binary predates test/comment-only edits; strategy and instrumentation code match the recorded report. No final data or live deployment was used.
