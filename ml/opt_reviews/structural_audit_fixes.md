# Structural audit fixes, December 3, 2026

The audit referenced a1412f1. Implementation started from e70d5b9 in the shared checkout. Both external patch paths under /workspace/scratch were absent. These changes were reconstructed from the owning code and tested locally.

## IHDS and offline training

Rust maps playok75 to rules ID 3. The Python validator rejected that header, the scalar trainer silently substituted pairwise for unknown IDs, and the trainer allowed its export rules to differ from shard rules. Validation, scalar decoding, batch decoding and offline training now accept ID 3 and reject unknown IDs. The training CLI compares every input header against the export rules before fitting. Use `--rules-id 3` for WTA shards. Rules 2 defaults to historical replay. For newer pairwise shards whose provenance establishes modern queen rules, pass `--pairwise-qs-breaks` to the trainer or validator. The shared header cannot identify this distinction.

Modern replay breaks hearts on Q♠. A heart lead before the break reveals that the leader holds only penalty cards. Python sets the club and diamond void bits and the penalty-only flag. The belief mask consequently permits Q♠ and excludes other spades. The modern legal mask allows hearts when Q♠ is the only non-heart. Historical replay retains the three non-heart void bits. Inconsistent stored evidence fails validation. Pre-fix modern shards with obsolete stored flags may require regeneration. The changes mirror the core agent's rule update and the parent's Rust observation integration. [Published Kurnik rules](https://www.kurnik.pl/kierkiam/zasady.phtml)

The browser payload preserves the source IHBN rules tokens. Play and pass use token 2 and belief uses token 3. Copying an existing checkpoint does not relabel it for training.

## WTA arena

The old model-free control disabled its DD budget and terminal LUT. A candidate-only shortlist or blend flag could also clear both options. Both focal arms now start from production. The control and three defenders capture production models before candidate replacements load. Each explicit search option updates its own field. Production A/A uses the same settings on both arms.

Existing output supplied paired family win sums and aggregate ordinary-Q counts. New output also retains family index and seed, hand and ordinary-hand denominators, ordinary queen takes, own moons, and conceded moons for each arm. The paired rate estimate subtracts the two ratios of pooled counts. Its percentile interval resamples complete families with both arms and all four rotations together. Resamples with an empty denominator contribute conservative bounds of ±100 percentage points and are counted in the output.

`ironheart arena-wta --summarize run1.json run2.json` combines disjoint reports. It checks the pool-derived family seed, index, count layout, arm order, effective search settings, checkpoint CRCs, worker count and table rules. Historical files without family counts cannot recover these intervals. Compare reports from the same engine revision and hardware; the JSON does not attest either.

## Extension packaging

The production play payload was 3,762,816 bytes (SHA-256 prefix 654196632d0d). The old extension payload was 2,112,480 bytes (b52c3f8015ad). Belief and pass already matched. Before copying play, the shipped WASM loaded all three production payloads in a temporary staging directory and returned a legal nonforced play, a three-card pass and both moon choices. The final audit also verifies a two-way first-place tie at target 75 pays 50 each. The build now copies all three payloads from models/, checks byte equality and exercises the packaged runtime.

The existing checked-in WASM still offers only Q♠ on the unbroken hearts-plus-queen fixture. A fresh isolated package built from the shared sources offered all 12 legal cards and passed the same release audit. The parent owns integration of the updated runtime. Regenerate the extension WASM from the integrated sources before release.

## Executed checks

Commands ran from the IronHeart directory. Data and checkpoint outputs were temporary.

- `cargo test --lib arena_v5::wta` passed all five tests, including isolated options, family matching and separate arm denominators.
- `ml/.venv/bin/python ml/test_structural_shards.py` passed three tests covering real IHDS headers and CRCs, historical and modern pairwise behavior, unknown rules, export mismatch, scalar/batch agreement and retained-queen support.
- `ml/.venv/bin/python ml/test_parity.py` passed nine existing tests.
- `cargo run --quiet -- gen-data --kind play --rules playok75 --games 1 --worlds 1 --teacher heuristic --workers 1 --out "$scratch"` produced one record. `ml/.venv/bin/python ml/dataset.py "$scratch"` validated it.
- `target/debug/ironheart gen-data --kind pass --rules playok75 --games 32 --workers 2 --worlds 1 --teacher heuristic --out "$scratch/data"` produced 24 records in two shards. Both passed the directory validator. `ml/.venv/bin/python ml/train_nnue.py --kind pass --data "$scratch/data" --rules-id 3 --epochs 1 --device cpu --out "$scratch/trained"` completed. Reading the exported IHBN at byte 12 confirmed token 3.
- `node scripts/audit_release.mjs` passed on the checked-in runtime with synchronized payloads. `node scripts/test_playok_bridge.mjs` passed all 20 simulations.
- `node scripts/audit_release.mjs --check-heart-lead` reproduced the old WASM discrepancy. `bash scripts/build_wasm.sh` in a temporary package tree with the shared source and production models passed, including the new heart-lead check. The repository's checked-in WASM was outside this agent's write scope.

No full-match strength experiment or live deployment was performed. The training run exercised the data path and export only.

## Parent integration update

The parent completed Rust API, canonical-observation, belief-validator, dataset-legality and heuristic direct-call integration. The cross-path retained-QS fixture passed for both a partial heart trick and completed history. The Rust library suite passed 153 tests with five ignored. A later review also identified the pre-existing best_move exactness claim: the API now returns None for incomplete solves and all callers were migrated; targeted budget and terminal tests passed.

The integrated WASM package was rebuilt with scripts/build_wasm.sh and passed the real-runtime heart-lead fixture and all three model-hash checks. No live deployment was made. Both offline training readers now reject unsupported observation schemas, with a regression that mutates only the header and leaves the payload CRC valid. The arena gained a candidate-only --value-leaf-blend option, with its effective value and executable CRC included in report compatibility. Production defaults remain unchanged except for the documented correctness changes in this source revision; live production is still the prior binary.
