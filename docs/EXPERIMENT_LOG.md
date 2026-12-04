# IronHeart experiment log

Recorded December 3, 2026. This is the project history: what we tried, why we tried it, how it worked, and what happened. Earlier entries are reconstructed from Git commits and the linked reports, rather than a contemporaneous account of every command. The complete commit chronology is linked at the bottom. Where the evidence does not establish a cause or outcome, that remains an open question.

## Goal

Build the strongest Hearts player we can demonstrate under the actual rules and thinking time of the target game. The project began with hard-coded CardGames.io play, a fast Rust simulator and repeated self-play. It later expanded to PlayOK and learned models inside Rust search. The current focus is improving full-match first-place performance on PlayOK, including shared-first settlement, rather than merely minimizing points in an isolated hand or improving a training loss.

We want to learn from both controlled simulations and actual games. Production currently combines v6 play, v7 belief and v5 pass; newer experiment numbers do not mean all their components are stronger.

## 1. Build a fast, exact game before tuning strategy

**What and why:** We first implemented Hearts in Rust with 64-bit bitboards and low-allocation simulation. Fast hands make self-play and candidate comparisons feasible; exact rules prevent optimizing a strategy for the wrong game.

**How:** The initial engine implemented legal moves, tricks, penalty scoring and CardGames.io passing/moon rules. The CLI exposed interactive play, advice, simulation, diagnostics and tuning. See commits `e3842b4` and `5e9dcbd`.

**What followed:** This became the simulator used for heuristic tuning and later search. The original non-neural architecture and historical benchmarks remain in the README; those numbers describe their own opponents, rules and clocks.

## 2. Improve hard-coded decisions through self-play

**What and why:** We gave the heuristic explicit Hearts features, then tuned their weights rather than trying to guess every tradeoff manually. Relevant situations included dangerous spades, suit voids, guaranteed ducks, moon attempts, moon defense and match-score pressure.

**How:** Successive generations used coordinate/pattern search, evolutionary tuning and mixed-opponent leagues. The Gen 6/7 work added guard-aware spade leads and void-flush decisions. Commits `a1a4f9a` through `e1a8dcc` preserve the evolution.

**What we learned:** A player can look stronger against a weak opponent and weaker against a strong one. The historical Gen 7 results explicitly traded some performance against Greedy for better direct results against Gen 6. Opponent choice is part of the experiment, not a detail to omit.

## 3. Add search and optimize match utility

**What and why:** A hand heuristic cannot fully account for hidden cards or match scores. We added sampled hidden worlds, simulated continuations, Monte Carlo passing and a determinized endgame solver. The utility table translated hand outcomes into estimated match-winning value.

**How:** Search sampled deals consistent with known cards and clues, compared moves using common worlds, and spent more effort on competitive candidates. Passing evaluated a diverse shortlist. Endgames used a transposition table and exact search within each assumed deal. See `e1a8dcc`, `199c74e`, `9fab652` and `6fdbee9`.

**Limit:** Exact play in an assumed deal is not exact imperfect-information strategy. Sampling quality, simulated opponent behavior and strategy fusion can still affect the chosen real move.

## 4. Connect the engine to real games and record decisions

**What and why:** Browser integration let us test whether the bot could actually play and exposed problems simulations alone would miss. We added PlayOK support, a native server, room handling and hand/decision logging.

**How:** The bridge reconstructed public state and private cards, sent decisions to Rust and recorded recommendations, executed cards, timings and scoreboards. Relevant commits include `f8b2951`, `f7a5c7a`, `011bd95`, `41ef25a` and `9e6cff4`.

**What we learned:** A recorded loss can come from a strategy weakness, wrong objective, missing state or a bridge failure. Those require different fixes. Some early logs lack per-request build/weight hashes, so timestamp windows cannot establish precisely which binary played every hand.

## 5. Add learned components to the existing search

**What and why:** We added models to improve hidden-card inference, rollout choices, outcome estimates and pass proposals while retaining Rust rules and search.

**How:** Wave 2 introduced the shared observation encoder, integer `.ihbn` exports, Python/Rust parity, exact-capacity neural belief sampling, PlayNet policy/value outputs and a ranker over all 286 pass triples. Teacher-data generation used equal-world comparisons. See `319fcde`, `97bed20`, `0573622`, `14bb036` and [the original neural specification](V5_NEURAL_SPEC.md).

**What followed:** Neural rollout and value/prior integration were evaluated in separate ablations, then selected components were promoted. The old commit descriptions contain their reported arena gains, which should not be added across experiments or interpreted as PlayOK rating gains. Commits `a6c860d`, `be6710d` and `713050a` record those choices.

## 6. Move self-play training onto an H100

**What and why:** We wanted substantially more training experience per unit time than local training could supply.

**How:** The GPU environment simulated many hands in parallel. Play used PPO, regularization toward an anchor, auxiliary targets and a privileged training critic. Search-improved targets trained the public policy. Belief used ownership objectives, and passing learned from counterfactual continuation utilities. Quantization-aware training prepared integer exports. Modal supplied the H100 execution and persistent volume. See `14d6640` and `9ba07fd`.

**What happened:** The v6 PlayNet was promoted in `f4ba835`; its commit records the contemporary arena claim. That file remains the production play payload. [The optimizer audit](../ml/opt_reviews/astra_audit.md) identified concrete training correctness and performance issues, including BF16 passing, policy-temperature consistency and actor/critic target definitions. Its patches were proposals at the reviewed commit, so current code and subsequent commits determine which are now implemented.

## 7. PlayOK exposed objective, state and moon-defense problems

**What and why:** Live forensics found that earlier games used a pairwise objective, some passing clues were wiped on a rebroadcast, and some decisions had zero usable sampled worlds. We fixed those mechanisms before treating every observed loss as a learning failure.

**How:** Commits `30b7cf4`, `bcd1b40` and `80e5dac` address the WTA objective, queen/hearts state, pass-state preservation and associated training/bridge issues. See [overnight forensics](../ml/opt_reviews/v7_live_forensics.md) for reconstruction methods and individual hands.

**Interesting observations:**

- Ordinary Q♠ captures and opponent moons were recurring realized loss classes. Summed modeled equity swings across hands are not recoverable Elo or proof that a particular move was avoidable.
- In table 226, hand 12 (archived physical line 320), an opponent already held 17 penalty points. Playing Q♥ fourth to J♥/7♥/6♥ would certainly split the points and prevent the moon. The repaired full-clue WTA replay still preferred ducking with 2♥. This left a decision/calibration problem after the state bugs were repaired.
- In 47 reconstructed across-pass racks, humans passed more hearts than the engine when evaluated on those same racks. This motivated testing opponent diversity rather than assuming self-play represented human passing.
- Some queen gifts to opponents preceded moons, but passing choices depend on the original hand. That association alone does not prove the gift caused the moon.

## 8. Fix search latency and evaluate full WTA matches

**What and why:** Strong decisions must fit the live clock, and hand-level or greedy neural scores do not measure the full bot.

**How:** Wave 2 added the Rust `arena-wta` path, faster terminal utility lookup, queen bounds and a native DD time budget. Commit `e41664e` records the latency change and contemporary strength estimate. Subsequent fixes addressed model-specific rule headers, export identity and deadline behavior (`c27e89d`).

**What we learned:** Compare candidates with the same rules, frozen opponents, rotated matched deals and equal time budgets. Even identical controllers can diverge when wall-clock deadlines change solver completion. A speed improvement is useful but does not by itself establish a strength improvement.

## 9. Run v7 and inspect where learning and time went

**What and why:** The v7 run tested the corrected GPU pipeline and a mix of self/history/heuristic opponents, anchored to the shipped play model.

**How:** The completed run used 8,192 parallel hands, 32,768-transition minibatches, one PPO epoch, play LR 5e-5, a 55-minute wall budget, and QAT configured for the final portion. The recorded league was 65% self, 20% history and 15% moon heuristics. Search ran every four iterations with two worlds; pass updates every five with four worlds. [Exact summary](experiments/v7_train_summary.json).

**What happened:** The run completed 1,144 iterations in 3,303.91 seconds. The trainer selected an intermediate play checkpoint in its GPU gate; later checkpoints did not monotonically improve. That local selection did not replace production play. [The v8 planning report](../ml/opt_reviews/v8_gpu_rl_plan.md) analyzes the recorded v7 telemetry, repeated gates and QAT/compiler costs.

**Interesting observation:** Rising value outcome NLL coincided with a changing moon frequency. A harder mixture of outcomes can worsen NLL even while other abilities improve; we needed fixed-position value checks to distinguish those effects.

## 10. Promote v7 belief separately

**What and why:** We tested the learned hidden-card model inside full Rust GM rather than relying only on its GPU reconstruction metric.

**How and outcome:** Commit `40a4ed5` replaces v5 belief with v7 belief while retaining v6 play and v5 pass. It records a combined 512-match-per-arm final comparison with a positive point estimate. The reported 95% Elo interval includes zero, so the promotion evidence is promising and uncertain, not proof of its exact effect. The final deal families used here are already used evidence for later model selection.

**Production identity:** [The checkpoint inventory](experiments/checkpoint_inventory.json) records the full SHA-256 hashes. At the service-file check, the remote model files matched the tracked production files.

## 11. Change the v8 recipe to address the observed gaps

**What and why:** We wanted stronger value calibration, more exact belief training, more informative pass targets, and some opponent behavior resembling the human deviations seen in PlayOK.

**How:** V8 started from production v6 play, v7 belief and v5 pass. The final configuration used 55% self, 15% history, 10% frozen champion, 8% other heuristics and 12% human-style opponents; value coefficient .14 and event coefficient .75; QAT throughout; pass updates every two iterations with eight worlds; and search every eight iterations with four worlds. Pass targets included shrinkage of noisy utility differences. Shared-first settlement and reconnect/history handling were updated in `f15887b`. [Exact summary](experiments/v8_train_summary.json), [plan](../ml/opt_reviews/v8_gpu_rl_plan.md), [transfer audit](../ml/opt_reviews/v8_transfer_audit.md).

**Why these choices were plausible:** More event supervision could address rare queen/moon errors; diverse opponents could reduce self-play specialization; more worlds could improve pass labels; QAT throughout could reduce late export drift. These were hypotheses. Changing them together made later causal attribution difficult.

**What happened:** The run completed 1,863 updates in 3,300.18 seconds. Some training/value diagnostics improved, but the summary records no head promoted. The final play and belief exports did not establish an improvement in the Rust development screen, so production stayed unchanged.

## 12. Diagnose v8 instead of assuming more training would fix it

**What and why:** GPU diagnostics and full-search results disagreed. We needed to locate the disagreement before spending another training budget.

**How:** Astra-14 compared frozen exported models on identical observations, reconstructed human-game positions and fresh GM prefixes, isolated rollout-policy changes, and evaluated pass shortlists with independent common-world continuations. [Full diagnosis and proposed recipe](../ml/opt_reviews/v9_transfer_diagnosis.md).

**What we learned:**

- V8 value prediction improved on fixed observations, including eligible Rust leaves. Its causal full-match strength contribution is unresolved.
- Changing only rollout policy flipped 12 of 37 tested GM root choices. Policy affects the simulated future, not just the root recommendation.
- V8 belief became more confident about Q♠, with opposite accuracy changes on different opponent populations. The extra ordinary queen captures in match shards lack the necessary denominators/traces for causal attribution.
- V8 passing lost good candidates before search could evaluate them. Sparse noisy targets, shrinkage and lack of a v5-retention term fit the observed compressed rankings, but their individual effects were not isolated.
- GPU greedy gates, Rust hybrid pass shortlists, partial pass knowledge and simulated opponent policies are different decision paths. Training success on one path does not guarantee deployment gains.

## 13. Test moon-aware rollout changes and improve training throughput

**What and why:** Separate search experiments investigated retaining/cashing moon stoppers and committing to moon attempts. Throughput work aimed to spend less H100 time waiting on uploads and redundant inference preparation.

**How and outcome:** [Wave 3 results](../ml/opt_reviews/v9_wave3_results.md) report a positive but unresolved guard estimate, a weaker shooter experiment and latency caveats. Production was kept frozen. The later extra guard confirmation command was interrupted at the provider transition; this log does not count it as a completed result. The archived `wave3_guard.patch` is experimental evidence, not an applied production change.

Commit `1bf940d` integrated upload overlap and GPU-path optimizations plus arena reporting improvements. [The speed report](../ml/opt_reviews/v9_gpu_speed_opt.md) separates local CPU/MPS measurements from projected H100 savings. The optimized pipeline passed the recorded parity/regression checks; the projected H100 gain still requires an H100 run.

## 14. Latest PlayOK observations in this conversation

These are timestamped snapshots, not continuously refreshed status. The raw log uses hero-relative scoreboards; `my_seat` is an absolute lobby seat and must not be used to index that relative scoreboard.

- The earlier [post-WTA live analysis](../ml/opt_reviews/v7_live_post_wta_analysis.md) found that ordinary queen captures remained a major loss class. Its largest individual modeled loss was just one heart at a tied match lead: point count alone misses board context.
- That analysis also found passes giving an opponent A♣/K♣/Q♣ followed by those exact club leads, and situations where discarding a heart honor removed a later stopper. These are concrete replay cases, not justification for a universal rule to keep every honor.
- The later live log reached a recorded 1342 rating, then recorded 1324 after the next completed match. At the last check in this conversation, December 3 at about 15:03 Pacific, there were 125 recorder rows and the native `ironheart serve --port 7878` process was running. A recorder row is not necessarily a complete distinct hand.
- The latest row had target 75 and hero-relative ending scores `[34, 81, 58, 61]`, with hero lowest. Its rating field still read 1324; that row alone does not establish the post-match rating update.
- The logged mode was native `gm-ultra`. Production model files matched v6 play/v7 belief/v5 pass by hash. These live rating snapshots are useful operational observations, not a controlled estimate of model Elo.

## 15. Where we are going next

**Decision and reason:** Keep production unchanged and isolate value learning first. V8 provides evidence that useful value improvement may be obscured by policy/passing changes. This is a testable direction, not a promised strength gain.

**Proposed implementation:** Freeze the v6 trunk/policy/tactical outputs, v7 belief and v5 pass. Train only the play outcome/value projection using frozen-GM positions and sibling counterfactual continuations. Match Rust leaf windows, actor views, pass-knowledge flags, score states and settlement. Fit outcome probabilities, all-seat match utility and differences between alternative actions. Check frozen exports remain identical, then test branch ranking and full Rust matches on independent deal families.

**Still outstanding:** The targeted value-only trainer, versioned replay dataset and teacher manifest have not been implemented in the recorded work. No v9 checkpoint or new v9 H100 run has been produced here. The existing runnable play-only control command in the diagnosis is not the proposed value-only trainer. Passing, policy and belief would be separate later experiments so their effects can be measured.

## What is preserved

The reports and probes in `ml/opt_reviews/`, v6 metrics, v7/v8 summaries and production payloads are committed. Large local candidate model/optimizer files are listed by hash in the inventory, but are not uploaded. Raw game logs and training datasets also remain local. Some report links point to those local files, temporary probe files or external volumes; the repository is not yet a complete portable reproduction archive.

[Complete commit chronology through the documentation correction](experiments/commit_chronology.md) records every commit subject, timestamp and body available in Git at capture, including older steps summarized above. It preserves detailed implementation history without claiming every historical benchmark remains current.

## 16. Implement the first value-only replay experiment

**Why:** We began implementing the isolated value fit from step 15, rather than rerunning the mixed v8 update. Astra 6.2 wrote the Rust collector; Azure DeepSeek Flash is implementing the trainer. Parent integration owns packing and experiment execution.

**Collection performed:** `target/release/examples/value_replay --models models --families 1024 --first-family 1000000 --seed 424242 --threads 8 --output ml/data/v9_leaf_pilot/replay.jsonl` completed in approximately 150 seconds on the local host. It produced 28,920 rows. Standard GM supplies base trajectories and passing; each root forks on play actions using one common posterior world and actor-visible frozen continuation policies. Exact Rust utilities, masks and conditional expectation matrices are serialized. Partial pass knowledge is represented. Observations retain production play token 2 while targets settle under shared-first token 3.

**Review correction:** Children of the same root can have different next actors and different feasible outcomes. Requiring equal child actors or masks discards valid sibling comparisons. The packer recovers the original player's absolute seat from the latest played card in each sibling observation, checks consistency across the root, and stores that seat for comparing both predictions and labels in the root player's frame. A support check rejects impossible final labels. Fixed-width sparse packing keeps the rules token in slot 102, even when some card contributions are absent.

**Data and evidence:** The split is by whole family using a seeded hash: training 19,881 rows / 698 families; selection 4,485 / 165; final 4,554 / 161. The [manifest snapshot](experiments/v9_leaf_pilot_manifest.json) contains source/model/shard hashes, the collection command and limitations. Its shard paths resolve in the local dataset directory, not next to this documentation copy. Raw JSONL and NPZ shards remain in ignored `ml/data/`. Rust matrix/seat-label tests and packer family/input-slot checks passed.

**Limits:** This is play-origin data, not counterfactual passing data. Determined children are filtered, so sibling ranking is conditional on both alternatives surviving. Rows oversample branches and leaf queries; row-average errors are not natural-frequency production calibration. Continuations run actor-visible policies through the final tricks rather than invoking production's possible DD cutoff. One hidden world per root makes individual outcome labels noisy. These limitations do not prevent a pilot fit, but do prevent claiming all proposed production gates are covered.

**Next action:** Complete trainer checks, fit only the value projection while preserving frozen export bytes, select on selection families, read final once, and then compare the selected payload in Rust matches. At this entry no candidate has been trained or promoted. The cached-trunk value projection is small enough to pilot locally; an H100 allocation is unnecessary for the initial fit.

## 17. Fit the value projection and keep the candidate on hold

The targeted trainer is implemented and reviewed. It uses the original stored integer trunk, changes only the value descriptor, selects the actual exported bytes, and reports root-relative sibling comparisons. A 400-step local CPU fit finished in about 53.5 seconds. It improved global selection error and sibling gaps slightly but worsened root-focal leaf error, so it did not advance. Final families were not opened, no GPU job was allocated, and production weights were not changed. The [pilot report](../ml/opt_reviews/v9_value_only_pilot.md) gives the command, exact metrics, selection history, corrections and next hypothesis.

The initial 40-step and 400-step pre-export-audit runs were selection-only development probes. Review then exposed an FP32-QAT versus FP64-export rounding mismatch. The final recorded run scores immutable exported payloads and keeps the exact winning bytes. All these probes used selection data only. Their repeated selection results are not independent evidence.

## 18. Reproduce and fix the supplied correctness audits

The supplied sandbox patches were unavailable locally, so Astra agents checked the claims against owning source and implemented independent fixes. The [structural report](../ml/opt_reviews/structural_audit_fixes.md) records rules-3 IHDS reading and export alignment, explicit historical/modern pairwise replay, production-preserving arena options, per-family arm denominators and paired aggregation, and browser/native model parity. Parent review added observation-schema rejection to both training readers. A rebuilt WASM package passes the retained-queen heart-lead fixture and real model loading; the browser play payload now matches production v6. This updates repository assets, not the running extension.

The [endgame report](../ml/opt_reviews/endgame_rule_audit.md) and executable fixture independently reproduced exact payoff vectors depending on prior cache history. The fix defines clockwise lexicographic utility ties and removes primary-only cutoffs that could skip a preferable tie. The strategy on exact primary ties is an explicit assumption. A separate review approved the exact-search mechanism, while warning that the stricter solver may take more work. The best_move helper now preserves completion status rather than claiming optimality after a budget exhaustion.

Published PlayOK rules permit an unbroken heart lead from hearts plus Q♠. Rust/GPU legality and all public-history inference paths now share that exception: club/diamond voids and a penalty-only hand retain the possible queen. Historical profiles keep their earlier behavior. This implements the published contract; the unusual case was not observed at a live table. Tests include legal replay, API, canonical records, constrained belief and tensor parity.

## 19. Independently reproduce the value representation limit

The [value support audit](../ml/opt_reviews/value_support_audit.md) constructs a legal deal, a complete prefix and prior score path. A player with only winning remaining cards must sweep the remaining hearts and lose the match, yet no weights in the current fixed-component value representation can predict its zero win share. The executable compares the exact DD result with the minimum component expectation. This proves a representation defect, not its frequency or rating cost. It is a possible first eligible leaf; an observed production query was not established.

The next controlled intervention disables only the candidate value blend, retaining root/rollout policy, belief, passing, control and defender settings. Development families 1004096–1004111 are reserved for a GM-ultra, target-75, four-worker pilot. The final holdout remains untouched. Results belong in a separate entry after completion; merely launching the command does not establish an outcome or useful strength estimate.

## 20. Measure the cost of correcting endgame ties, then recover safe pruning

The [fixed work probe](../examples/endgame_work_probe.rs) compares identical cold, hold-pass, 3–6-trick positions at a 400,000-node cap with no deadline. A separately archived e70d5b9 source tree and the tie-correct engine received the same fixtures. The old tie behavior completed 32/32 using 1,238,210 nodes; the corrected implementation completed 29/32 using 2,077,653. This identified a real completion/work cost, not a measured match-strength regression. Other arena/build activity overlapped timings, so these runs do not measure quiet-host latency.

Astra implemented a tighter ceiling without relaxing tie semantics. Bounds already enumerate feasible terminal payoffs; for each acting seat, retain the best full vector under its clockwise preference. A child attaining that entire vector cannot be improved by a sibling. This recovered 32/32 completions using 1,322,104 nodes, while preserving every per-card vector on the 29 jointly completed positions. The cache adds 256 KiB per solver. [Proof, tests and limitations](../ml/opt_reviews/endgame_tie_pruning.md). Independent review approved the terminal-set argument, cache identity and exactness propagation. The integrated WASM was rebuilt and verified before this optimization was committed.

The paired selection-only value-loss diagnostic is also archived in [this JSON](../ml/opt_reviews/v9_value_pilot_paired_selection.json). All reported family-bootstrap intervals span zero. These repeated-selection diagnostics are exploratory, not new final evidence, and do not change the decision to hold the fitted candidate.

## 21. Complete the value-off pilot

The reserved GM-ultra pilot completed 64 matches per arm on 16 paired development families. Disabling value earned 12.5 first-place shares against 13.3333 for the .35 control. The difference was −1.3021 pp with a paired 95% interval [−14.8438,+11.4583]. This is unresolved and does not justify changing production. The [pilot report](../ml/opt_reviews/value_leaf_off_pilot.md) records command, raw evidence, correct arm-specific denominators, the exact executable and timing limitations. The final holdout remained closed.

The pilot binary predates the tie-aware terminal-ceiling optimization. It retained the same corrected tie policy on both arms, and effective configurations differed only in the value blend. Do not pool it with a later binary. The next experiment targets actual proved-sweep leaves with an opt-in exact-settlement override and query counters; implementation does not imply a measured gain or a default change.

## 22. Implement and exercise an opt-in exact leaf correction

Azure DeepSeek Flash implemented a public forced-sweep proof and candidate-only arena switch. Astra independently reviewed the proof and both play/pass insertion points. Parent integration gave each focal arm separate counters, retained the loaded-net gate, allowed symmetric A/A instrumentation, made single-family confidence intervals unavailable, and corrected a stale no-network diagnostic fixture. Default strategy and checkpoint semantics remain unchanged; instrumentation itself adds work and can affect deadlines.

The [experiment report](../ml/opt_reviews/exact_sweep_leaf_experiment.md) contains the public-information proof, negative tests, cross-objective DD checks, command and limits. Release tests passed 162 with five ignored. Rebuilt WASM package checks passed.

A GM-ultra mechanism smoke completed family 1048192, four matches per arm. The proof fired 11,458 times in 155,167 candidate leaf queries and 13,529 in 178,847 control queries. These highly related simulated-query counts establish path coverage in that smoke, not general production frequency or strength. The one-family match outcome is not a strength gate. Keep the correction opt-in, keep production unchanged, and preserve final data for a locked candidate.

## 23. Investigate a live timeout report and repair reproduced extension stalls

The user reported being kicked from a PlayOK game, possibly after a missed move. The laptop's last saved hand ended normally and does not expose the reported failure. Native recommendations and a HUD request do not prove server acceptance. The [incident report](../ml/opt_reviews/playok_timeout_incident_20261203.md) records the evidence, unresolved cause and deployment boundary.

Astra reproduced a fresh legal prompt being withheld by a trick-sweep timer and duplicate submission on repeated prompts. Review then found that a delayed smaller rack could erase a fresh same-seat prompt, and hand-scoped duplicate keys could block a later confirm/moon turn. Parent fixes preserve the fresh prompt after public-card acknowledgement, retire duplicate keys on explicit turn ends and give each turn its own command identity. PlayOK autoplay requests a legal fallback after the first failed evaluation cycle. New telemetry distinguishes HUD requests, browser socket sends and matching public card observations; it retains the last unfinished turn in tab session storage.

All 24 deterministic extension scenarios pass, including the two review regressions. JavaScript syntax and whitespace checks pass. These checks establish the reproduced fixes, not the cause of the laptop kick or behavior in a suspended tab. Live extension path, idle reload and a complete match-to-ready transition still require verification; no engine or checkpoint promotion is part of this patch.
