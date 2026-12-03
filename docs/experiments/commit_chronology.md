# Recorded commit chronology

Captured before replacing the training guide on December 3, 2026. These are historical commit messages, including their original benchmark claims and terminology. They are not independent verification of those claims.

```text
e3842b467f9d3da1aa4cf1d02b035a429e6cffaf
2026-12-02T10:48:26-08:00
feat: zero-allocation 64-bit bitboard Hearts engine with exact CardGames.io rules

---
5e9dcbd9aacddb6c1588922c88deb208b42b71ec
2026-12-02T10:56:08-08:00
feat: full IronHeart engine (Gen 1 heuristic, Bayesian belief sampler, exact DD endgame solver, PIMC Grandmaster, Arena, Diagnostics, SPSA tuner, Interactive/Advisor CLI)

---
a1a4f9a031b546d6376ac73e3f3eb35c0283490a
2026-12-02T11:02:54-08:00
feat: Gen 2 HeuristicBot (+18.2 Elo over Gen 1) + Stage 2 Coordinate Pattern Search self-play tuner

---
3e1b87d2b2582538c64ae9a0318f4c071e4535dd
2026-12-02T11:07:33-08:00
feat: Gen 3 tuned weights (+25.2 Elo over Gen 2, +276.4 Elo over Greedy) + Endgame Bust-Guard + Adaptive Pattern Search & Block-Wise (1+12)-ES tuner

---
cfd9530dd9d815d69bbc5310ab7904af388246d3
2026-12-02T11:17:32-08:00
feat: Gen 4 dual-island weights (+56.7 Elo over Gen 2, +312 Elo over Greedy) + Gen 5 74-param heuristic upgrades

---
9b806b1417e9b0738c9bbbcedbb469aa1d35345c
2026-12-02T11:25:50-08:00
feat: Gen 5 Champion default weights (+69.2 Elo over Gen 2, +303 Elo over Greedy) + GrandmasterBot v2 (PlayClues, Zero-Wipe Exact TT, Stratified MC-Passer)

---
705ee4d6cf5a57341995c6cf0173d8b1aaf023aa
2026-12-02T11:33:42-08:00
Gen 6 prep: Mixed-League Self-Play tuner, exact endgame upper-bound fix, tighter bust-guard

---
f85502c2284c90dc88675828a16ad85e42c6583f
2026-12-02T11:40:57-08:00
Gen 6 Grandmaster features (guard-aware spade bleed, guaranteed-duck void flush) + GM v3 map_init TT reuse

---
bc2727f204a32bf96d97f8b15203599f3116e31d
2026-12-02T11:53:37-08:00
Crown Gen 6 Champion (+326.1 Elo vs Greedy, +81.7 vs Gen 2, +19.4 vs Gen 5) as default weights

---
3ec02d83e80e34302c33c9d25612e91c026e40c9
2026-12-02T12:06:34-08:00
docs: add README.md and final Gen 6 + Grandmaster v3 unseen-seed benchmark results

---
e1a8dcc3730e3e119181ecd7b1a9f4c1ff5f5563
2026-12-02T16:07:52-08:00
IronHeart v4: Gen 7 Champion, 4D Markov DP utility, Posterior MH-PIMC, 7-trick DD & verified unseen benchmarks

---
f8b29518736feaf11af2c1693cf9e72941a6d320
2026-12-02T16:25:56-08:00
Add standalone WASM Chrome Extension for CardGames.io Hearts + optional ironheart serve bridge

---
f7a5c7ac409c98976b7625493ffeb000aa97648c
2026-12-02T16:48:49-08:00
v4.1.0: Full PlayOK Hearts WebSocket support & fix CardGames.io full auto-play

---
011bd9599eb11a30bf4b2a13797a0cff606bccad
2026-12-02T17:00:55-08:00
v4.2.0: Add gm-ultra Max-Elo tier & full PlayOK Auto-Join Elo Grind

---
010a990aea9f14d808a1b1999254638014f60ce1
2026-12-02T17:26:34-08:00
chore: ignore ml venv, datasets, and checkpoints

---
199c74e4ea16286a05ed644a3621d68b3e1b8725
2026-12-02T17:30:30-08:00
fix(sampler): unclamp MH log-likelihood, add 3-cycle ergodic multi-chain MH & clue fixes

---
9fab65202244b4fa75a518b4a5776d50f9705545
2026-12-02T17:31:36-08:00
fix(pimc,server,cli): deterministic RNG, unbiased DD pre-screen, Lead-Early racing, stratified DD-cutoff MC-Passer, persistent TT server & gm-ultra CLI

---
41ef25a898bc2b5a78e1592120fd1d6f42792321
2026-12-02T17:32:33-08:00
feat(server,ext): fast native fallback circuit-breaker and passive /log hand logger

---
80477245b4c57d74e7f28eeaddd66fdf77815923
2026-12-02T17:34:23-08:00
PlayOK objective fidelity: signed i16 scores, unscaled 75pt DP, pairwise table, optimal moon choice

- match_scores [u16;4] -> [i16;4] everywhere (core/api/wasm + call sites),
  saturating signed arithmetic; negative PlayOK scores (-26) evaluate cleanly
- Remove 100/target rescaling in utility lookup: feed raw 0..26pt distances
  (translation-invariant), r clamped at table max axis 100
- MatchObjective enum (winner_take_all/playok_pairwise) + pairwise terminal
  payoff (50/3)*pairwise wins, sum==100; calibrate_utility_table_with_objective
  and generated utility_table_pairwise.bin (107520 bytes, Gen7 400k-hand
  empirical outcomes, same seed as WTA calibrator)
- hand_outcome_utility_with_rules/moon_choice_utilities/choose_moon_option:
  evaluate both -26 self and +26 opponents branches via exact DP
- Wire objective/allow_moon_minus_26 through HandState/PlayerView/EndgameState,
  api (moon_choice mode + evaluate_moon_choice_json) and WASM
  (ironheart_eval_moon_choice)
- Extension: content.js queries WASM moon choice (exact terminal pairwise
  fallback), passes objective/allow_moon in payload + eval cache key;
  playok_bridge no longer defaults unknown pass direction to left (hold);
  background.js IRONHEART_MOON_CHOICE handler
- Minimal i16/objective compat in heuristic/sampler/endgame/pimc only
  (endgame pairwise upper bounds fall back to sound 100.0; WIN_EPSILON 99.999
  never falsely cuts pairwise values <50, sum<=100 Korf invariant kept)

---
6fdbee99306f8e9919a80144993ebcbb5d95abf6
2026-12-02T18:04:31-08:00
perf(endgame): 4-seat LB-Korf, memoized bounds, TT hash move & per-seat killers

---
63521c4fb28a38099471f2d2eac44e329fb73756
2026-12-02T18:05:15-08:00
docs: add Astra Wave 2/3 exact neural belief, factored NNUE & IS-search specification

---
471788d524b55b96ef1eed950870dcea5da1d8dc
2026-12-02T18:05:15-08:00
Merge branch 'v5/playok-objective'

---
42bd3961922ced26dd47233999703459231d5a58
2026-12-02T18:05:15-08:00
Merge branch 'v5/sampler'

---
84f2523a311230c46caf32a8838600fa2891f8fa
2026-12-02T18:06:25-08:00
Merge branch 'v5/pimc-server'

# Conflicts:
#	extension/background.js

---
7254d161f563659f734152e1bd2aa7bdec7a8f68
2026-12-02T18:06:41-08:00
feat(heuristic): Gen 8 fixes for 6 verified rollout blunders & pass archetype cap

---
e095b90a678abfffd67e45b8001f0085fc3fd274
2026-12-02T18:11:41-08:00
Merge branch 'v5/dd-solver'

# Conflicts:
#	src/search/endgame.rs

---
114ef6655f934a3fb20d6082744a128c25ebc3fa
2026-12-02T18:13:17-08:00
Merge branch 'v5/gen8-heuristic'

# Conflicts:
#	src/bots/heuristic.rs

---
9d6b6c8a0f9ffb4413dc269d65ae455f15a9025e
2026-12-02T18:15:07-08:00
IronHeart v5 Wave 1: DD 50x speedup, exact MH sampler, PlayOK pairwise+i16, Gen 8 heuristic, PIMC/WASM rebuild

---
9e6cff41607043b518b489c24488b4374ae81c51
2026-12-02T18:23:06-08:00
Extension: wire live hand & decision logging (chrome.storage.local + native /log)

---
97bed2080c0c28b3dd21947a19e0a7013bc7da90
2026-12-02T18:23:46-08:00
Wave 2B: play/value NNUE, 286-pass ranker, MPS trainer (V5 spec §2/§3)

- src/bots/nnue.rs (self-contained, merge-isolated from src/ml):
  * §1.1 canonical encoder from PlayerView/pre-pass, exact bag row order
    (planes 0,1,2,5 -> domain -> joint history -> globals), 14,270-row
    play bag (D=144) and 2,934-row pass bag (D=64).
  * §1.4 .ihbn loader: magic/version/kind/arch/schema/CRC/length checks,
    non-overlapping 16-aligned payloads, finite positive scales/biases;
    INT8 integer inference (i32 bag sums, round-ties-even activation
    quantisation, bias + dot_i32*s/127 affine, CReLU).
  * §2.1 play net bag->CReLU->128->CReLU->96->CReLU, policy(52)/value(149)
    heads, separate policy_only() hot path vs policy_value().
  * §2.2 factored outcome distribution: h from completed HEARTS (not total
    points), tabled-penalty bundling to candidate winner w (dummy w=0,
    final trick bundles all uncaptured penalties), 9 fixed p_k, M[b,q,k]
    moon-conditioning, moon eligibility before masking, deterministic
    all-penalties-awarded shortcut.
  * §2.3 UtilityExpectationCache: all C(17,4)=2,380 tuples (ascending
    total, lexicographic b0..b2), absolute seats, static index/successor
    tables, descending-sum DP over (M,G), U01 via
    hand_outcome_utility_with_rules/100, moon utilities, relative rotation
    incl. heavy/light k, exact V composition.
  * §3 PassRankerNet: context 128, single 52, interaction 16, pair
    3*1326 gathered to 78 rows only; lexicographic 286 triples; all 16
    binary interaction features; NnueBot Bot wrapper (lazy cache, no clone).
  * §6 tests: brute-force M/G/V vs direct enumeration (incl. R=0, tabled
    QS+hearts, captured QS with 13 on another seat, negative scores),
    total mass 1±2e-5, V match ≤2e-5, 286/mask/index parity, gathered
    pair head vs full matmul ≤1e-6, ignored Rust/Python parity (≤2e-4)
    and ignored release latency bench (play p95 4.3µs, pass p95 24µs,
    cold cache 0.5ms — all within §6 targets).
- ml/train_nnue.py: IHDS reader/writer, §1.1 encoder in Python,
  --kind play (paired policy/value minibatches, log_factorial multinomial
  NLL with logsumexp over (w,k) at q=q*, M-conditioning, moon class NLL)
  and --kind pass (masked-triple CE vs softmax(mean_U01/0.025), top-1
  regret + top-8 recall); AdamW 1e-3/1e-4, clip 1.0, 2% warmup + cosine
  to 1e-4, final-epoch QAT, exact .ihbn INT8 export, Python integer
  reference, --smoke-test (synthetic MPS training, export, Rust parity).

---
319fcde9a4408b2e1b1c8b9f2d94b44968e16435
2026-12-02T18:23:53-08:00
Wave 2A: canonical obs encoder, .ihbn engine, exact-DP neural belief, Python parity + MPS trainer

- src/ml/obs.rs: OBS_SCHEMA, RulesId, u01 adapter, CanonicalObs 418-field
  encoder (from_player_view/from_pass_hand/from_record_128/encode_record_128),
  sparse bag layout (PLAY_BAG_ROWS=14272, PASS_BAG_ROWS=2936)
- src/ml/ihbn.rs: pure-Rust .ihbn INT8 container parser/validator, scalar
  kernels (embedding bag i32, affine, gathered rows), belief forward
- src/search/neural_belief.rs: PreparedBelief exact-DP sampler with full
  S1.2 validation, card locking, F[N+1][c0+1][c1+1] LSE DP, backward
  ancestral sampling, forward-backward marginals, scratch reuse
- ml/obs.py, ml/ihbn.py: Python mirrors + golden exporter
- ml/train_belief.py: IHDS memmap training, capacity bucketing, hoisted
  constrained NLL, AdamW schedule, QAT, validation metrics, .ihbn export
- tests/fixtures/v5_belief_golden.{json,ihbn} + Rust parity test:
  byte-exact fields and <=2e-4 logit parity across all 4 rotations

---
0573622bc0dfbe59f1e4aba7e02219b0f3e9a3a5
2026-12-02T18:23:58-08:00
Wave 2 data generation pipeline: IHDS shards + unbiased equal-world teacher labeling

- src/dataset.rs: exact 64B header / 128B observation / label suffixes
  (strides 152/136/352/1280), IEEE CRC-32, SHA-256 teacher digest,
  SplitMix64 (run_seed, game_id, stream) worker-invariant seeding,
  Rayon per-worker .tmp shards with flush + atomic rename.
- Belief: diverse self-play (gen8/gen7/gen6/gm-fast rotated across
  seats/games). Value: frozen gen8 continuation, raw hearts + queen.
- Play: hash-preselected non-forced states, EVERY legal card on the
  same fresh posterior worlds (fresh stream, no true-hand peek, no
  PIMC racer reuse, no equivalence pruning), CRN frozen continuation
  + DD leaf cards<=24 under one 8192-node cap (TT cleared per attempt
  for worker invariance), pass-memory dropout flags on the recorded
  observation with full-view teacher targets.
- Pass: fresh pre-pass deals, opponent passes chosen once per deal,
  ALL 286 lexicographic triples on the same deals, simultaneous
  passes + CRN rollout. CLI gen-data with exact records/wall/rec-s/
  CPU-hours/shard reporting.
- ml/dataset.py: mmap reader/validator (header, CRC, public replay
  of voids/hand sizes/trick-0 flags/legal masks) + family-hash 90/5/5
  splits.

---
97d019e26e8f1753c6f18f8b43a108b48026ebdc
2026-12-02T18:24:10-08:00
Merge branch 'v5/wave2-nnue'

---
c4f986eefc964ec4f5513701aa5848ffd97fcbf8
2026-12-02T18:24:51-08:00
Merge branch 'v5/wave2-belief'

---
20feecae31bf45ce15da46de2f9aa1c87cda84be
2026-12-02T18:25:12-08:00
Merge branch 'v5/wave2-gendata'

# Conflicts:
#	src/lib.rs

---
7b676ff454de97a96b78184cf699f1970f2c7818
2026-12-02T18:34:13-08:00
Live PlayOK forensics analyzer + extension log export UI

- ml/analyze_live.py: parses Chrome extension hand logs (live_hands.jsonl),
  rating trajectory, points/QS/moon + pairwise analytics, human behavioral
  profile (QS hunting, hearts break timing, QS dump timing, received-card
  distribution), closest engine decisions (DD vs PIMC), worst score swings;
  --input/--json/--pull-macbook (atomic rsync from laptop) and
  --synthetic-test self-tests on realistic fixtures.
- extension/popup.html/js: Live Hand Logs section querying
  IRONHEART_GET_LOGS, showing logged-hand count, one-click .jsonl Blob
  download (ironheart_live_hands.jsonl), refresh, and clear-local-buffer.

---
5d55f2a1c2ed8a33f39a25a9602b6833429fb743
2026-12-02T18:35:28-08:00
Add selective next-decision information-set search and matched-clock ablations

---
14bb0361e55adb351d3cf97ea8ccd97c06a1c194
2026-12-02T18:39:31-08:00
Wave 2 ABI unification & neural engine integration

- nnue.rs: delete duplicate CanonicalObs/OBS_SCHEMA/.ihbn parser/
  encode_view/play_bag_rows/pass_bag_rows/RULES_*; use crate::ml::obs
  (PLAY_BAG_ROWS=14272, PASS_BAG_ROWS=2936, BIN_PLANE_OFFSETS fixing the
  plane*52=260 domain collision) and crate::ml::ihbn::IhbnModel.
  RulesId 1=CardGamesIo100 (/100), 2=PlayOk75Pairwise (/50) via
  u01_hand_outcome fixes the 2x PlayOK mis-scaling. PlayNet is now
  PlayPolicyValueNet (alias kept) with from_ihbn_bytes; PassRankerNet
  likewise. Utility cache keyed by RulesId.
- train_nnue.py: unify on ml/obs.py (decode_record_128, sparse_indices_*,
  RulesId), ml/ihbn.py (write_ihbn/quantize_weights/INT8 kernels) and
  ml/dataset.py (SHA-256 family 90/5/5 splits); fix plane*52 bag rows;
  add --play-data/--value-data/--pass-data (dirs/files/globs); synthetic
  smoke shards now pass strict §4.1 replay validation.
- GrandmasterBot: optional Arc belief/play/pass nets (default None, Wave 1
  untouched). Belief net drives PreparedBelief::prepare_with_model +
  sample_worlds with MH fallback on InconsistentObservation; play net is
  the my-seat rollout policy; pass net top-K seeds the MC-Passer unioned
  with heuristic archetypes (direct when pass_top_k<=1).
- CLI arena: --belief-model/--play-model/--pass-model, --objective
  wta|playok (PlayOK defaults to 75pt), --allow-moon-minus-26; nnue bot
  spec for pure-neural benchmarks. Objective plumbed through
  play_hand/play_match_with_objective and arena benchmark variants
  (pairwise termination + -26 moon delta).

Verified: cargo test (86 passed), cargo check wasm32, ml/test_parity.py
(9 tests), train_nnue --smoke-test with Rust parity <=2e-4 on play+pass.

---
bc2cfdf39317427c87c0894b77517e4103bfc411
2026-12-02T18:40:10-08:00
Accelerate IHBN INT8 kernels with NEON and WASM SIMD

---
a54b8b76cfb6167f1c59c77d55ad9084480ceecf
2026-12-02T18:41:25-08:00
Score duplicate arena matches and tune search under PlayOK rules

Use terminal pairwise payouts, split first-place ties, and choose the shooter's optimal signed moon adjustment. Preserve the WTA benchmark entry point and use fixed v4 GM opponents for PlayOK search fitness.

Release sweep, four Rayon workers, seed 761902, 48 duplicate sets per candidate: v4 25.2604, likelihood x0.72 26.1719, likelihood x1.20 27.3437, DD blend 0.75 25.3472, prior blend 0.10 24.1753. Each candidate otherwise uses v4 weights and the Gen 8 heuristic.

Held-out seed 48162603, 250 sets / 1000 matches per configuration: likelihood x1.20 vs three v4 GMs scored 25.1417 (95% CI 24.0846 to 26.1987), 25.40% split-first, +3.69 first-place Elo. The v4 control on the same deals scored 25.1583. Paired difference -0.0167 (95% CI -1.5007 to +1.4673), Elo difference -1.68. Retain v4.

---
cbee9af98b599fb2bf81600e04a192eb79268f12
2026-12-02T18:42:38-08:00
Add Boat xlarge multi-box fleet orchestrator (scripts/boat_fleet.py)

---
bc29737f01b7f1993536ee8b134635d688c58c86
2026-12-02T18:43:44-08:00
Merge branch 'v5/live-forensics-hud'

---
6414e58d005ab318d6c54e481ae7d9dc90485b74
2026-12-02T18:43:44-08:00
Merge branch 'v5/simd-fast-nn'

---
47afd9c35bcdd1d717e2aba4600abf9f7e381541
2026-12-02T18:43:44-08:00
Merge branch 'v5/wave2-unify'

---
6b74b9e688d14a45d86d1c2f967a47bfcf17d620
2026-12-02T18:44:29-08:00
Merge branch 'v5/wave3-is-search'

# Conflicts:
#	src/search/mod.rs
#	src/search/pimc.rs

---
f1da91aaa0d465b14b57c963e3dc76dca830603d
2026-12-02T18:47:37-08:00
Merge branch 'v5/playok-tuner'

# Conflicts:
#	src/arena/mod.rs
#	src/main.rs

---
be0d6fce10e03ea20f96ea1aaa5b2f64a9249650
2026-12-02T18:47:37-08:00
Fix Boat fleet receiver restart race and verify token on public endpoint

---
3670d2148e06a5ddab57b5b4d1cf9721ad88e6d8
2026-12-02T18:51:27-08:00
Use HTTP PUT for box-to-box shard uploads through Boat Caddy proxy

---
e0675e8b4496332e816636dde7f134890b50a519
2026-12-02T18:52:41-08:00
Use box ssh in start_receiver to preserve shell pipeline quotes

---
0f8bbdb514270572f5af30fd382b6a61e2a66a22
2026-12-02T18:57:18-08:00
wasm-neural-ext: hot-load .ihbn neural models in WASM, server, and extension

- api.rs: global registry + load_belief/play/pass_model() validating via
  IhbnModel/PlayPolicyValueNet/PassRankerNet::from_ihbn_bytes,
  loaded_models_json(), clear_loaded_models(); build_bot attaches loaded
  models to GrandmasterBot via with_neural_models, zero-cost when none.
- wasm.rs: raw C-ABI exports load_*_model / loaded_models_json (plus
  ironheart_* aliases) matching the extension's empty-import loader
  (no wasm-bindgen dependency); result via shared result buffer.
- cli/server.rs: run_local_server auto-loads from IRONHEART_*_MODEL env
  vars or models/{belief,play,pass}.ihbn, logs failures without aborting;
  /health preserves existing fields and adds "models" status.
- extension: background.js fetches models/*.ihbn at WASM init, hot-loads
  them, logs status, ignores 404/invalid files; manifest adds the three
  .ihbn files to web_accessible_resources and bumps to 4.3.0;
  extension/models/README.md documents drop-in names.

---
018c79ba4a0cce03ffcec0e6d0125b311821d4b2
2026-12-02T18:59:07-08:00
Fast trainers: mmap/CSR datasets + vectorized EmbeddingBag for multi-million-record CPU training

- obs.py: additive vectorized decode_batch (field-identical to
  record_to_canonical) + sparse_csr/gather_csr helpers; all existing
  APIs unchanged.
- train_belief.py: MmapBeliefDataset keeps only uint16 CSR sparse indices,
  uint8 free/owner/allowed CSR and caps/tricks bucket indices (no
  list[dict]/CanonicalObs); --data accepts dirs/globs; --num-threads,
  --max-train-records, --eval-records (default 20000), --log-every with
  rec/s + ETA (flush), --save-best/--save-every, --smoke-test; BeliefNet
  forward_bag uses F.embedding_bag(offsets[:-1], sum) + bias, QAT parity
  preserved; vectorized free-card gather + fast evaluate.
- train_nnue.py: ColumnarDataset/load_columnar (compact numpy + CSR for
  play/value/pass, packed value context, dirs/globs); Play/Pass nets use
  EmbeddingBag via bag_flat_offsets_torch, forward_bag fast paths,
  vectorized pair rows/scoring and value-NLL concentration/moon masks;
  --num-threads/--max-train-records/--log-every/--eval-records;
  train_one_fast/evaluate_fast used by CLI, legacy Example path intact.

Verified: ml/test_parity.py 9/9 OK; train_belief --smoke-test OK;
train_nnue --smoke-test OK incl. Rust python_rust_ihbn_parity <=2e-4.

---
d58f4887eaca058c7b6a144e91eaf25f758aed08
2026-12-02T19:03:13-08:00
Wire neural ExIt teachers, rules-aware pass rollouts and arena family shards

---
97e4850049e9845a36efc0bdaa6def3b451ddfc4
2026-12-02T19:03:35-08:00
Merge branch 'v5/wasm-neural-ext'

---
f9129c6898a308059b80c859bc96cdfb403db462
2026-12-02T19:07:24-08:00
Add distributed Boat xlarge multi-box arena orchestrator (scripts/boat_arena.py)

---
a5247087a3cbd211a2b580659e1d8e85dce0cf8a
2026-12-02T19:07:49-08:00
Merge branch 'v5/exit-neural-wiring'

---
ae4bb438bf83dcda27d214c760bdf47ee1cd7059
2026-12-02T19:11:13-08:00
Fix value_nll is_moon precedence & NaN autograd masking; shuffle belief batches IID across buckets

---
0b7bc4241c21f7c512acb38bfeb0c238fe93fa2f
2026-12-02T19:14:20-08:00
Forward PlayOK objective and allow_moon_minus_26 to GrandmasterBot pass simulations in api.rs

---
e9b30f6e82311b8e14ba62555daa8ea30be8e8da
2026-12-02T19:24:05-08:00
perf(belief): cache PreparedBelief across PIMC rounds (3x fewer NN+DP calls) + fix exact_marginals masking

---
15cefba701bd025927270c8dd8bc2e5947d08030
2026-12-02T19:25:52-08:00
chore(boat): add --binary and neural model flags to boat_fleet.py for ExIt Gen 1+

---
b3824d1c6b3a2ccd9958468cf39694f353c78513
2026-12-02T19:59:19-08:00
PlayNet v2 tactical head (24 features), PIMC neural leaf/prior modes, neural PlayOK75 tuner, Boat orchestrators

---
5b721e94a4ff099a9342989b89107d7d84769a0d
2026-12-02T20:07:17-08:00
Add --temperature option and policy_top1_regret metric to train_nnue.py

---
a6c860d187e3775620ccec75ce322eab75e2abbc
2026-12-02T20:41:01-08:00
v5: fix all 6 PlayOK live deadlock/telemetry bugs, promote PlayNet v2 prior+value-leaf defaults (+59 Elo), add neural opp/pass rollout ablations

---
be6710df0075dd81bea3b1dbac84c7fd59679bec
2026-12-02T20:52:00-08:00
v5: promote neural_opp_rollout + neural_pass_rollout defaults (+101.1 Elo gm-fast, +83.0 Elo gm) & forced-move fast path

---
401f1107c1a08e1ea993418707253d69147cd28f
2026-12-02T21:11:55-08:00
v5: align arena CLI flags (--no-neural-opp-rollout / --no-neural-pass-rollout) with promoted PimcConfig defaults

---
713050afc4ad806d1177add36783202b5571a9b2
2026-12-02T21:25:22-08:00
v5: ship verified ExIt Gen 2 champion neural stack (+116.6 Elo full gm, +112.1 Elo gm-fast) + updated WASM

---
dc9be18bdc02d16f8bbdfdcb2412d6a105969d28
2026-12-02T21:27:43-08:00
v5: use universally stable aarch64 NEON intrinsics in ihbn::simd::dot (fixes pre-1.89 macOS rustc)

---
2535e4022c99e5fcf755cd15f0ab1dac7c69b02e
2026-12-02T21:48:21-08:00
Fix PlayOK bridge bugs & add native multi-room/good-opponent auto-hopper

- Fix op=25/27 player rating & guest parsing using hr.js Wc column mask (U=4 rating, uc=2 guest) + op=31/30/33/24 support
- Add native PlayOK multi-room/multi-server auto-hopper (op=32 room list + op=20 /join <room>) to find active rooms like Amsterdam and escape dead/guest-only rooms without page reloads
- Upgrade table scoring to strongly prefer real rated strong opponents over unrated guests, with adaptive host rating-gate relaxation
- Fix recentLeaveAttempts leak on reused table IDs that caused spurious leave_table_stuck reloads/abandonments
- Fix pendingCreateTableAt race condition so auto-created host tables always apply standard rated 75pt rules
- Fix post-match rematch timeout ordering and clear busyUntil on fresh tag=14 prompts; harden auto-retry in content.js
- Update HUD & popup to v5.0 with live room display/telemetry and add 7-scenario simulation test suite (scripts/test_playok_bridge.mjs)

---
204d2235792b34caceab22d9a3f5ca764b2a1c14
2026-12-02T22:04:34-08:00
Fix mid-hand reconnect sampler panic, harden native server with catch_unwind, fix PlayOK numbered rooms (#100...) & reload context errors

---
5f876e93fec2129e7c56fd0f9dcf96eb49861218
2026-12-02T23:06:00-08:00
v5: fix post-pass state wipe in PlayOK bridge, StopMoon boss-stopper slough bug, and MC-Pass shortlist/rollout moon inflation

---
14d66405fab29f5f6961c8a92d07d3712f667996
2026-12-02T23:24:08-08:00
feat(gpu-v6): 100% GPU-native Hearts self-play, R-NaD, PerfectDou PID, Pass DMC, KataGo aux, ARCH_ID_PLAY_V3 & Modal H100 stack

---
9ba07fd73dd3837732b15942cddec4d43f568ba2
2026-12-03T01:08:44-08:00
IronHeart v6: H100 GPU-native RL/ExIt/Sinkhorn-Belief stack + Rust/NEON/WASM/PlayOK fixes

---
f4ba8354bc20ec03048f812aa7e58e86ddf08372
2026-12-03T01:40:04-08:00
IronHeart v6: Promote Elo-verified H100 V3 play.ihbn (+52..+58 PlayOK75 Elo) + SIMD128 WASM

---
cfdcd875d2d1a8f4e45898e3970347cd540b0d0f
2026-12-03T01:41:51-08:00
Portable inline aarch64 sdot asm for stable rustc compatibility

---
30b7cf47f44808d845ace421d3ce07ea3951ddf3
2026-12-03T08:31:03-08:00
Fix PlayOK Elo WTA objective, Q♠-breaks-hearts 0w collapse, and native moon_choice JSON schema

---
bcd1b40dca7f7d18dd48217649ffdf3f4ea27b4f
2026-12-03T09:24:07-08:00
Fix Trick-1 identical 13-card re-broadcast wiping pass_dir/passed_out/received when opponent leads 2C

---
80e5dac2fc304533337471e99abb13437b65829f
2026-12-03T09:55:02-08:00
IronHeart v7 Wave 1: Rust/WTA/Q♠ bug fixes, GPU RL drift fixes & PlayOK rules_id=3, hardened extension (148 Rust + 18 JS + GPU parity)

---
e41664ea6b462c9dba510386725023c32445493f
2026-12-03T10:46:12-08:00
IronHeart v7 Wave 2: PlayOK WTA arena-wta, 35KiB DD terminal LUT + Q♠ bounds + 108ms DD budget (553ms->108ms p95, +12.4 Elo), anchor H100 v7 to shipped play.ihbn

---
dc0a2ae15afc9381b5d26445a67324cfca341ee7
2026-12-03T10:47:24-08:00
Rebuild SIMD128 WASM for IronHeart v7 Wave 2 (160 Rust + 18 JS tests green)

---
c27e89dbe51bb315e306e11e0e60e7ed7d67df4d
2026-12-03T10:57:03-08:00
IronHeart v7: Fix all Astra-6 review P1/P2 findings (per-model header rules_id in GPU gate/anchor, *_latest.ihbn export, DD pre-screen deadline, delayed moon flush)

---
f15887b1df36d57edab11bb6d020db3f041e74be
2026-12-03T12:51:30-08:00
v8: PlayOK shared-first settlement, reconnect pass/history recovery, GPU v8 RL & transfer parity

- Rust + WASM: implement PlayOK shared-first terminal settlement (1/k win share when max(scores)>=target, calibrated src/core/utility_table_shared_first.bin; B9 settles 50/0/50/0; CardGames.io retains overtime), preserve --candidate-* model gating in arena-wta, and add deterministic engine_build/request_id telemetry joins (156/156 Rust tests).
- Extension: persist & validate active-hand pass clues and public trick history across mid-hand reconnects/reloads with stale-deal rejection and rebuilt SIMD WASM (20/20 bridge simulation tests).
- GPU RL v8: split compiled inference/update graphs with iter-1 QAT, value_coef 0.14 + moon/Qs multiclass Brier + fixed-deal U01 MSE non-regression veto, rules_id 2->3 embedding migration on v6 warm-start, 12% PlayOK human-style league opponents, 8-world paired-shrinkage PassNet, gate-ply exact-Gibbs BeliefNet, and PlayOK shared-first terminal parity in gpu_utility.py & gpu_match_arena.py (test_gpu_parity.py & test_v8_training.py passed).

---
40a4ed579958f71e3155e60fbe3bcee6b14faa60
2026-12-03T13:21:50-08:00
Promote H100 v7 QAT BeliefNet (+34.5 Elo held-out final, 148 vs 128 / 512 matches)

- Replaces v5 belief.ihbn (bca746faa2f3, rules_id=2) with H100 v7 Sinkhorn+Exact-DP QAT belief_latest.ihbn (8aaac0a2c3e9, rules_id=3 PlayOK WTA).
- Production Rust arena-wta (shared-first, full GM search) won 4/4 independent shards:
  * dev f0..31 (128m/arm): 32.00 vs 28.00 (+3.12 pp, +30.3 Elo)
  * final f0..63 (256m/arm): 80.67 vs 66.50 (+5.53 pp, +47.0 Elo)
  * final f64..95 (128m/arm): 33.83 vs 30.00 (+2.99 pp, +27.8 Elo)
  * final f96..127 (128m/arm): 33.50 vs 31.50 (+1.56 pp, +14.3 Elo)
  * Combined held-out final (512m/arm): 148.00 vs 128.00 (+3.91 pp, +34.5 Elo, 95% CI [-7.6, +77.6], 51-39 families).
- Verified with 156/156 Rust tests, 20/20 PlayOK WASM/bridge tests, test_gpu_parity.py, and test_v8_training.py.

---
1bf940d81110f0b4d4ee3d003de223f904d36b9c
2026-12-03T14:51:13-08:00
perf(ml): v9 H100 throughput optimizations & async volume commits; feat(arena): ordinary Qs & 3-model flags

---
7ca6356cfe6265fbdc9e953c882851c29ee3f41c
2026-12-03T15:08:50-08:00
docs: preserve training experiments, transfer diagnosis and v9 rationale

---
653ab9d52cd14c74dffc811753aa1b7ed028a275
2026-12-03T15:09:47-08:00
docs: add contributor guidance for training experiments

---
```
