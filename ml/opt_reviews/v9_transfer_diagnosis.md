# IronHeart v8 transfer diagnosis and v9 H100 recipe

**Keep v6 play, v7 belief and v5 pass in production. Train the play value head first.** V8 improved the exported PlayNet’s prediction of shared-first utility, including on Rust-eligible leaves. Changing its rollout policy alone flipped 12 of 37 paired GM root choices. The match data do not isolate the Elo contribution of either path. V8 belief got sharper about the hidden queen, with opposite accuracy changes across opponent populations. V8 pass lost both score separation and coverage of good triples. Pass is the clearest training failure. The other two components need search-specific gates before another promotion.

This review covers commit `1bf940d81110`, standard native GM, target 75. I used the shipped integer payloads in Rust, independent CPU Python scoring and single-threaded fixed-position probes. I did not run a match arena or launch an H100 job.

## What the results establish

| One component changed | Supplied development families 0–31 | Families 32–63 | Combined, 256 matches per arm |
|---|---:|---:|---:|
| V8 latest play vs v6 | −6.38 pp | +2.21 pp | 65.00 vs 70.33 first-place shares, −2.08 pp, −18.6 Elo |
| V8 latest belief vs v7 | −7.81 pp | +3.39 pp | 65.17 vs 70.83, −2.21 pp, −19.7 Elo |

Elo uses the arena’s ratio of the two first-place odds. The sign flipped for both heads. The brief supplies aggregate outcomes, so a paired family interval for the combined run cannot be recovered here. Belief’s ordinary queen counts increased by 24 and 20, **+44 or +11.9% in count**. Each arm can play a different number of hands per match. The rate comparison needs each arm’s `ordinary_hands` denominator.

The 55-minute run ended at **1863**, with `best_delta_u_vs_base=.01049`, QAT enabled and **no head promoted**. The favorable play look was at 1850, belief at 1800. The files compared in Rust are the final exports. The one-sided reported belief p=.064 misses the GPU promotion cutoff of .025 even before checkpoint selection. The 68–61 play result is a count of favorable/unfavorable pairs, with fractional first-place shares contributing to the reported +1.60 pp. [Run summary](../../models_v8/train_summary.json) · [GPU paired test and gates](../gpu_match_arena.py) · [Rust settlement and reporting](../../src/arena_v5/wta.rs)

### Production decision paths

| File | What standard GM consumes |
|---|---|
| **Play, root** | On eligible roots GM prunes equivalent moves, samples worlds and races candidates, or enters DD. After search, it adds `0.75 / sqrt(effective_worlds) × clamp(logit[a] − max_legal_logit, −3, 0)` to WTA EV in **0–100 utility units**, plus a separate heuristic prior at scale 0.20. At 48 worlds the largest neural adjustment is 0.325 utility points. The maximum is over all legal cards, including equivalent ones. Pure exact DD disables both priors. Forced plays, zero remaining points, a single pruned representative and certain deadline/fallback exits bypass this path. Standard budgets are 48 base play worlds, 40 DD worlds, a 24-card DD threshold with a conditional four-card extension, and a 108 ms native DD deadline. |
| **Play, rollouts and leaf** | The 52 legal-masked policy logits drive **argmax**, including tactical features. The focal player uses the net. Opponents use it when `(world_index + seat) & 1 == 0` unless the moon-defense override selects a heuristic. At the **first eligible empty-table boundary** with zero-based trick index **8, 9 or 10** (the ninth through eleventh tricks), GM reads the acting seat’s model and takes the root player’s relative-seat value. It scales U01 by 100, blends **35% leaf + 65% continuation**, and at index 11 attempts a two-trick DD solve with a 3,000-node cap. All penalties scored exits early. With at most one scorer, zero total or at least six points suppresses the leaf. Earlier roots can reach these leaves. Tricks 5–7 are useful controls. |
| **Play, value semantics** | Five logits select normal play or one of four moon shooters. The remaining 144 index four possible table-trick winners × four Q♠ captors × nine residual-heart distributions. Rust masks impossible outcomes, conditions ordinary outcomes to exclude a moon, integrates residual hearts and rotates the four expected utilities. Observations use each checkpoint’s native rules token. The cache settles under the live scores, target, objective and moon options. Auxiliary training logits and oracle values never enter this calculation. MC passing uses this same play policy, seat mix, leaf and endgame path. |
| **Belief** | The 156 outputs are additive **log-potentials** for 52 cards × left/across/right owner. Rust validates public history, locks known sent cards and the opening 2♣ when applicable, enforces voids, trick-zero penalty-only and exact residual hand sizes. It computes a DP partition and draws whole assignments by backward sampling with probability proportional to `exp(sum of assigned potentials)`. Every draw initially weighs 1. DD deduplication carries multiplicity. PIMC reuses the prepared DP across racing rounds. Exact owner marginals are a diagnostic. Sinkhorn is a training approximation. Missing or inconsistent neural preparation routes to the separate constrained heuristic sampler. Belief affects both PIMC and DD through sampled layouts. It does not choose pre-pass worlds or predict the eventual Q♠ taker directly. |
| **Pass** | Rust scores all 286 triples using learned single-card, pair and 16 interaction terms. With `pass_top_k=10`, the ranker supplies **five**. GM adds distinct defensive, void, keep-Q♠, endgame and moon archetypes, fills available slots and guarantees inclusion of the best heuristic proposal. It races the union with up to **81** fresh/common worlds in three stages, stratifying the unheld Q♠ across opponents and using heterogeneous heuristic opponent passes. Final ranking uses calibrated rollout EV with proposal score for ties. A direct neural top-1 path exists for a one-candidate/no-MC configuration. The GPU pass match gate uses top-1. |

The production constructor installs the Gen8 heuristic and v4 search weights. The latter sets uncertain-DD blend to 1.0. Neural rollouts still matter for screens, unresolved worlds and ordinary PIMC. Determinized play reconstructs only the pass information available from the root observer. Simulated opponent actors can have one or both pass triples unknown. GPU self-play ordinarily encodes both as known, and GPU belief search completes unknown transfers by sampling triples. This is a concrete input difference worth reproducing in v9. [Production constructor](../../src/api.rs) · [Search, simulated observations and passing](../../src/search/pimc.rs) · [Neural inference](../../src/bots/nnue.rs) · [Belief DP](../../src/search/neural_belief.rs) · [Fallback sampler and weights](../../src/search/sampler.rs) · [GPU determinization](../gpu_search.py)

## PlayNet — preserve the value gain and isolate the policy

I replayed 37 distinct, complete target-75 WTA hands with recorded GM decisions against humans. I reconstructed each seat’s rack from the 52 plays, checked hero’s sent/received cards, verified legality and matched logged teacher decisions to position, hand and legal set. For rollout-like leaves I exposed only the pass evidence deducible from hero’s pass. Each model saw the same position and the same eventual raw outcome. Labels use Rust shared-first end-of-hand U01. They include continuation-table estimates on nonterminal hands.

| Identical observations | Rows | Shipped v6 | V7 play best | V8 latest |
|---|---:|---:|---:|---:|
| Independent CPU fixed-value gate, 2,048 frozen v6 hands, MSE | 2,048 | .045701 | .045083 | **.043761** |
| Archived hero decisions, trick indices 0–2, exact U01 MSE | 111 | .03440 | .03550 | .03467 |
| Archived hero decisions, indices 5–7 | 111 | .02071 | .02011 | .02051 |
| Eligible boundary, focal utility, indices 8–10 | 74 | .00858 | .00820 | .00823 |
| Same, index 8 / 9 / 10 separately | 25 / 24 / 25 | .01076 / .01111 / .00396 | .01010 / .01063 / .00397 | .01010 / .01082 / .00387 |
| Eligible boundary, max starting score ≥50 | 14 | .01617 | .01506 | .01483 |
| Same, two lowest scores within 5 | 6 | .03379 | .03141 | .03085 |
| 512 new frozen v6-greedy hands, eligible boundaries | 1,031 | .01063 | .01009 | .01003 |
| 512 new mixed neural/Gen8 hands, eligible boundaries | 1,169 | .00826 | .00803 | .00793 |

The archived 74 boundaries span 28 hands. The high-score and close subsets span six and two hands. A rollout reads its first eligible leaf only. This table describes the possible query windows and weights each boundary equally. On 177 other target-75 hands recorded under pairwise play and rescored as shared-first, eligible-leaf MSE moved **.00414 → .00423**. On 121 high-score, close eligible mixed-policy boundaries it moved **.06003 → .05748**. Tail quality depends on the continuation policy, and the archived close subset is too small to resolve it.

**The two GPU Brier metrics answer different questions.** The reported .04974 → .04739 is consistent with the direction of the independent check. In code, `val_u01_brier` uses steps 5/21/37, a fixed deal seed, candidate-dependent trajectories and 64 outcome draws. The promotion guard uses steps 8/24/32/40, one observation per frozen-anchor hand, 256 draws, and unchanged trajectories across exports. I ran the latter on CPU with seeds 290045/290046. The CPU and CUDA deal streams differ. The supplied single-hand `vsBase dU` also swaps the policy controlling the other three seats between halves. The GPU duplicate play gate isolates focal **greedy** play over mixed target lengths. None measures the EV of a Rust counterfactual branch. [Trainer and fixed-value guard](../gpu_train.py) · [Duplicate match construction](../gpu_match_arena.py)

**Event calibration.** Each cell gives mean predicted probability / binary Brier for focal ordinary Q♠ capture, own moon and any opponent moon, in that order. The ordinary-queen label excludes every moon. Its model probability is normal-class mass times the ordinary focal-Q marginal. This differs from the training event that includes a queen taken by a shooter.

| Cohort | Observed frequencies | V6 predictions / Briers | V8 predictions / Briers |
|---|---|---|---|
| Archived indices 0–2, 111 observations | .189 / .054 / .108 | .223/.148, .052/.023, .051/.100 | .235/.149, .058/.022, .082/.097 |
| Archived indices 5–7, 111 | .189 / .054 / .108 | .194/.088, .044/.015, .067/.096 | .201/.087, .040/.019, .083/.096 |
| Archived eligible leaves, 74 | .243 / .000 / .041 | .240/.066, .016/.010, .012/.022 | .247/.066, .016/.010, .014/.019 |

V8 anticipates more opponent moons early. This improves an underprediction on these hands. Eligible leaves select against active moon attempts by design. The data provide little support for cutting the event coefficient to fix a general leaf regression.

| Policy measurement | V6 | V7 best | V8 |
|---|---:|---:|---:|
| 173 archived, non-forced, native PIMC-race roots, entropy in nats | .841 | .842 | .855 |
| Mean top-1 probability / top-two logit gap | .661 / 1.705 | .654 / 1.705 | .645 / 1.684 |
| Agreement with recorded GM top-1 / teacher in top-2 | 67.1% / 80.3% | 61.3% / 79.8% | 64.2% / 79.2% |
| NLL of GM choice / mean clipped prior on GM choice | 1.170 / −.542 | 1.275 / −.586 | 1.230 / −.539 |
| Same top-1 / same unordered top two as v6 | 100% / 100% | 86.1% / 83.8% | 87.3% / 86.1% |
| 161 non-forced focal decisions on 32 fresh all-GM prefixes, entropy | .862 | .849 | .855 |
| Fresh GM top-1 / teacher in top-2 | 60.9% / 85.1% | 60.2% / 81.4% | 60.9% / 81.4% |

Five equal-width confidence bins on the archived teacher choices give top-label ECE .083/.068/.078. The observed training entropy rise .793 → .829 is a moving average over stochastic learner decisions, measured at collection temperature. On fresh GM positions v8 was slightly **sharper** than v6. Agreement and clipped gaps are more informative than a global entropy target. The incumbent helped produce the GM teacher labels, so agreement favors its behavior.

**Direct search intervention.** On one archived non-forced early PIMC root per WTA hand, changing only play v6 → v8 flipped **10/37** standard GM choices. Removing the root neural prior in both arms left **12/37** flips. Removing both the prior and the leaf also left **12/37**, with only the neural rollout policy varying. Holding each model fixed, removing the prior changed 4/37 v6 and 5/37 v8 choices. With the prior off, adding the leaf changed 5/37 and 3/37 respectively. These are separate paired action comparisons on the same roots. Their effects interact. They establish a rollout-policy mechanism, without assigning it an Elo cost.

## BeliefNet — a sharper posterior can shift queen-taking decisions

These are **exact Rust DP owner marginals** on hero decisions with an unseen Q♠, at least two locally allowed owners and multiple legal moves. Known sent queens are excluded. Joint NLL is per locally ambiguous card, averaged over eligible positions with free cards. Q♠ Brier is the sum over the three owner classes. Confidence is the largest marginal.

| Target-75 cohort | Q♠ rows | Joint NLL v7 → v8 | Q♠ Brier v7 → v8 | Owner entropy | Confidence / accuracy v7 → v8 |
|---|---:|---:|---:|---:|---:|
| Archived WTA, GM vs humans | 138 | .7654 → .7614 | **.4051 → .4707** | .595 → .540 | .731/.674 → .753/.645 |
| Archived historical pairwise play | 651 | .7680 → .7566 | .4198 → .4265 | .635 → .592 | .701/.664 → .719/.659 |
| Frozen v6 greedy | 1,602 | .7179 → .7019 | **.3127 → .2931** | .552 → .513 | .748/.753 → .758/.763 |
| Frozen mixed v6/Gen8 | 1,535 | .7315 → .7224 | **.3829 → .3624** | .616 → .575 | .715/.687 → .729/.711 |
| Actual shipped-GM prefixes, first 24 plies | 69 | .9005 → .9044 | **.7465 → .6997** | .833 → .792 | .605/.391 → .628/.420 |

The archived WTA queen rows span **24 hands**. A paired hand-cluster bootstrap gives +.066 Brier with a descriptive 95% interval of +.004 to +.138. Hands can still cluster within matches. With a public void, Brier moved .325 → .399 on 81 rows. With at least one live known sent card, it moved .470 → .560 on 97 rows. These slices overlap. The hard constraints still held. The deterioration concerns relative probabilities among feasible layouts. The fresh all-GM queen sample spans only 20 hands and points the other way.

Two offline interventions used the same native constraints and DP. Dividing all v8 potentials by 1.25 changed archived WTA Q♠ Brier from .4707 to .4668. Combining .75 × v7 and .25 × v8 **log-potentials before the DP** gave .4184, while frozen-greedy Brier was .3040 (v7 .3127). Scalar temperature recovered little of the live gap. A distillation target retaining v7’s relative owner preferences is worth testing. Neither intervention was match-gated.

With play and pass fixed, swapping only belief changed **7/37** early GM choices in the paired search probe. This provides a path from the changed world distribution to different plays. The supplied **415 vs 371** concerns eventual ordinary capture by the focal player. Better prediction of who *holds* the queen can coexist with more focal captures through changed spade lengths, stoppers, timing, opponents’ continuations and the utility of accepting a queen. The data do not identify which alternatives caused the 44 extra captures. The GPU belief gate searches only non-forced focal decisions at indices 8 and 10, with four proposed actions, four belief worlds and greedy continuations to hand end. It largely misses the early spade-management decisions. The v8 minibatch surrogate uses Sinkhorn with Q weight 1.5 and Q Brier weight .15. Every fourth iteration adds a small exact joint loss, including a subset explicitly drawn from those same late gate plies. Global dpNLL .818–.825 cannot certify early Q-sensitive decision quality. [Belief objectives](../gpu_belief_dp.py) · [Training rows](../gpu_train.py) · [GPU belief gate](../gpu_match_arena.py)

## PassNet — the shortlist lost utility

**The degradation survives an independent teacher.** The first table uses 31 archived non-hold WTA racks whose native GM-ultra MC winner was recorded. I ranked all 286 triples and recreated the standard GM hybrid shortlist with the production Gen8 archetypes. The archived teacher had a wider shortlist and could favor proposals from the incumbent.

| Metric | Shipped v5 | V8 |
|---|---:|---:|
| Teacher winner in neural top-1 / top-5 / top-10 | 5 / 19 / 26 of 31 | 3 / 7 / 11 of 31 |
| Teacher winner in standard hybrid shortlist | 27/31 | 17/31 |
| Mean rank of recorded winner | 13.4 | 59.9 |
| Mean logit gap, first to tenth / first to last | .618 / 4.076 | .059 / .395 |

Only **17.4%** of v5’s top-five slots survived on the average rack. The hybrid shortlists still overlapped by 61.6% because of the heuristic slots. On 24 fresh standard-GM non-hold passes, the incumbent winner survived v8’s hybrid shortlist on 19. The corresponding v5 coverage is 24/24 by construction.

For an independent utility comparison I used the 31 archived racks and 48 new racks. For each, I evaluated the union of both neural top tens, both hybrid shortlists and five uniformly chosen triples. Each candidate received the **same 96 hidden deals**, stratified by unheld Q♠, with Gen8 passing and playing all the continuations. I selected the best candidate per slate on 48 worlds and scored it on the other 48, then reversed the halves. Coverage counts ties for best pooled candidate. This gives a lower-cost independent teacher with a different continuation policy from production.

| Cross-fitted result, 79 racks | V5 | V8 |
|---|---:|---:|
| Best pooled triple covered by neural top-5 | 47.5% | 16.5% |
| Covered by neural top-10 | 68.4% | 32.3% |
| Covered by actual hybrid shortlist | 62.0% | 44.3% |
| Held-out U01 of chosen hybrid pass | .22888 | .22322 |

Paired hybrid utility changed **−.00566 U01** (rack-bootstrap 95% interval −.00980 to −.00200). The effect was negative on both archived racks (−.00748) and new racks (−.00449). This tests the candidate pool under a feasible independent teacher. A 286-way production-MC oracle optimum and production pass Elo remain unmeasured.

V8 proposed its own top eight plus eight uniformly sampled alternatives, estimated seat-zero utility on eight redeals under a moving play/pass population, and shared action noise across triples. The ordinary play sampler used temperature .35 in this pass job. Deal-wise shrinkage multiplies all centered utility estimates by `max(0, 1 − estimated_noise / estimated_power)`. The loss fits centered candidate logits to `shrunk_delta_U / .075` with smooth L1 plus .25 KL toward that **same sampled utility target**. There is no v5 retention term. Low signal can therefore turn an uncertain ordering into a training target favoring equal logits. Only 16/286 receive direct supervision per rack. The measured tenfold gap compression and loss of top-five coverage fit this mechanism. The final summary lacks the per-step shrink factors needed to allocate the damage between shrinkage, noise and moving opponents. [DMC proposal, targets and loss](../gpu_train.py) · [Pass shortlist and racing](../../src/search/pimc.rs)

## V9 H100 blueprint

**One head per experiment.** Start production comparisons from the three shipped hashes. Use v8 play as an offline value teacher, v7 play best as a frozen comparator, and v8 belief only as an optional distillation teacher. Keep exported input schemas and integer inference. Prepare the teacher replay before the H100 clock starts, with separate deal families for fitting, selection and final testing. The existing Modal image excludes `ml/data`. Mount a versioned replay manifest and shards on the volume, verify hashes, and include the manifest and component freezes in resume identity.

1. **Train a play-value candidate first.** Start with v6 trunk/policy and a separately optimized 149-logit value layer. Freeze trunk, policy, tactical head, pass and belief. Train on frozen GM continuations with hero and opponent actor views, including the partial pass-knowledge flags generated by Rust. Start with 60% eligible first-hit leaf branches, 20% sibling counterfactuals from MC-passer, 20% ordinary early/mid controls. Within each bucket, sample half uniformly, half from max score ≥50, small leader gaps, live Q♠ or moon-sensitive cases. Use target-75 as primary, with 15% target-100 and 5% target-150 boards. Retain natural-frequency weights for calibration reporting. Store all four focal utilities, raw outcomes, root action, probe depth and common-world identifier. Use the **exact cached expectation per normal component and moon class** as a differentiable dot product against the masked probabilities. Fit `outcome_NLL + .35 × event_Brier + 1.0 × four_seat_U01_MSE + .5 × sibling_delta_U01_MSE`; compute sibling deltas across independent continuations of the same root actions. These are proposed initial coefficients. Warm the head at LR 1e−4, cosine to 1e−5, QAT throughout. Initialize from v6 and compare distillation against v8 with the same held-out branches. Copying a head trained on a different trunk changes its meaning. Export the original v6 trunk/policy bytes with the winning value layer and verify policy-logit identity.
2. **Then train policy separately.** Fix the winning value path and other two models. Start from v6 with trunk frozen and update policy/tactical projections at 3e−5. Train on pre-prior Rust action EVs with paired common-world uncertainty. Use 50% frozen GM replay, 25% frozen neural/Gen8 rollout mix matching Rust’s seat masks and moon override, 20% self/history, 5% human-style stress. Use equal total weight per root. Distill confident pairwise orderings and the clipped logit gaps that Rust actually consumes. Start with `PPO + .30 × teacher_policy_CE + .10 × clipped_gap_Huber + .03 × KL_to_v6 − .005 × entropy`. In the gap term fit `clip(z_a − z_best,−3,0)` against the equally clipped teacher log odds, using a teacher softmax temperature calibrated on independent root repeats. Use temperature 1.0 for collection and PPO likelihood together. Retain the .08 KL cap. First compare against a value-only candidate on shared roots with rollout, prior and leaf independently switchable. If updating the trunk later, recheck the exact value guard and every policy path. The supplied +.0072 dU is insufficient to select that branch.
3. **Repair pass proposals in a dedicated job.** Start from v5 and freeze all opponent nets. Propose a deduplicated 32-triple pool from v5 top ten, candidate top ten, standard archetypes, cutoff contenders and random fills. Screen all on 16 common worlds; give the best and cutoff-ambiguous candidates 48 new worlds each. Stratify unheld Q♠ in multiples of three for the confirmation worlds. Alternate frozen rollout ensembles across deals. Mix 80% GM-like pass continuations with 20% background opponents. For the initial profile use 16 deals × 16 worlds × 32 candidates = 8,192 screen branches. Select a listwise target from reliable utility gaps, plus a pairwise logistic loss on reliable crossings of ranks 5/6 and 10/11. Use `rank_loss + .25 × listwise_CE + .15 × KL(v5 || student)` over all 286 for the anchor term, LR 2e−5 → 2e−6. Weight noisy pairs by reliability or omit them. Preserve the teacher ranking when uncertainty is high. Score both marginal benefit over heuristic slots and held-out hybrid regret. A narrower gap alone does not establish worse rankings.
4. **Leave v7 belief frozen until the replay suite passes.** Start a separate residual fine-tune from v7 at LR 1e−5. Use 70% frozen-GM public trajectories, 20% mixed frozen policy/heuristic, 10% held-apart human-style or recorded trajectories from training-only matches. Draw 50% of optimization roots from early live-Q♠ decisions, 25% from later live-Q♠/void/pass inference, 25% uniformly. Preserve natural sampling weights in the held-out gate. Optimize exact joint NLL per free card plus `.35 × exact ambiguous-Q owner Brier + .10 × KL_to_v7`. The last term can use exact constrained joint KL from the teacher marginals and both log partitions. Start the residual head at zero, freeze the trunk for the first half. Test a .75 v7/.25 v8 log-potential teacher as a separate arm. Log true-owner probability, spade-stopper configurations, void/pass strata, reliability bins and effective sample sizes. Score each affected action’s ordinary-Q capture and match utility on independent common continuations. Revert to v7 if better reconstruction fails to improve root decisions.

**Attribution of the v8 knobs.** V8 applies .14 to a value loss containing .75 times the sum of the moon-class and **all-Q-captor** Briers, for an effective .105 coefficient on that sum. Its 55/15/10/8/12 percent cohorts are self, history, frozen champion, other heuristic and human-style games. Search distillation runs on about .035/8 of eligible turns averaged over training iterations, targets the learner with just .12 times the search correction, and typically bootstraps its four-ply search with the oracle. Its improved target trains the policy; the collected move still comes from the behavior policy. These incentives and the prior/leaf observation differences can change deployment behavior. No single v8 run identifies causal effects of .75, 12%, temperature 1.05, entropy .015 or KL .03. For attribution use matched seeds, identical replay/updates and one change at a time: event .75 vs .35; human 12% vs 5% replacing the same opponent cohort; temperature 1.05 vs 1.00; entropy .015 vs .005; anchor KL .03 vs .015. Run the policy tests on frozen value weights. Match checkpoint **updates** and compare common roots before running a full match gate. [Losses and collection](../gpu_train.py) · [Search target](../gpu_search.py) · [Value mixture](../gpu_models.py)

### Commands and compute allocation

**Runnable on unmodified `1bf940d`: play-only learning control.** Run from the IronHeart root. This isolates play-weight updates while exercising the faster b7-compatible pipeline. Zero belief LR retains its training overhead. Pass DMC is disabled. The existing gate rotation still visits all three heads. This control retains the existing .75 event coefficient, .015 entropy and 1.05 collection temperature. The `v8_` run-name prefix is required by the current entry point. The flags and forwarding were inspected locally.

```sh
uvx --from modal modal run --detach ml/modal_h100.py --v8 \
  --run-name v8_v9_play_control_s42 --resume never --seed 42 \
  --iters 2000 --max-wall-minutes 55 --batch-games 8192 --minibatch-size 32768 \
  --ppo-epochs 1 --qat-frac 1 --lr-play 0.00005 --lr-belief 0 --pass-every 0 \
  --human-frac 0.12 --rnad-eta 0.03 --search-every 8 --p-search 0.035 \
  --search-worlds 4 --search-horizon 4 --search-coef 0.15
```

**Recommended first 55 H100 minutes after the targeted trainer is implemented.** Add a single `--recipe` switch with named presets in `TrainConfig`, route it through both Modal functions, support fresh `v9_` names, and add `--teacher-manifest`. Implement the value-only fast path first. Pin the preset values above in the run summary. In targeted jobs use batches of 32,768 replay observations, integer QAT from step one, BF16 only on parity-tested operations, FP32 for DP/log-probability/utility reductions, asynchronous uploads and an export every 25 updates. Keep selected iteration payloads immutable. Do not bundle the policy, belief or pass experiments into the first checkpoint. Proposed launch interface:

```sh
uvx --from modal modal run --detach ml/modal_h100.py \
  --recipe v9-gm-leaf --teacher-manifest /vol/data/v9/gm_replay_v1/manifest.json \
  --run-name v9_leaf_s42 --resume never --seed 42 --iters 2000 \
  --max-wall-minutes 55 --minibatch-size 32768 --lr-play 0.0001 --qat-frac 1
```

Use the same interface for independent follow-up jobs: `v9-gm-policy` with `--lr-play 0.00003`, `v9-pass-rank` with `--lr-pass 0.00002 --pass-deals 16 --pass-candidates 32 --pass-worlds 16`, and `v9-belief-residual` with `--lr-belief 0.00001`. Give each a fresh run name and independent checkpoint selection. The replay manifest, switches and these targeted losses are prerequisites. Current Modal hard-codes league shares, value coefficients and the mixed-target preset. Adjusting a command line on the current trainer cannot implement the proposed v9. [Modal entry point](../modal_h100.py)

### Acceptance and promotion

| Candidate | Screen on held-out, match- or deal-family-grouped data before a Rust match gate |
|---|---|
| Value only | Verify unchanged exported policy on all legal cards. On ≥2,048 independent target-75 branch roots, require a paired improvement in first-hit focal U01 MSE and sibling action-gap MSE. Predeclare a .0002 absolute noninferiority margin on high-score/close and pass-origin leaf MSE. Require an upper confidence bound below that margin, or gather more data. Track ordinary-Q and both moon Briers, signed errors and counts by depth and pass-knowledge mask. |
| Policy | On ≥2,048 held-out non-forced GM roots, require lower paired search regret for its proposed action, plus no increase in root-teacher NLL or missed high-EV actions in the top two. Evaluate a neutral prior, the production clipped prior and the complete rollout policy separately. Keep the value and pass-MC guards. Entropy is diagnostic. |
| Pass | On ≥1,024 unseen non-hold racks, sample both proposals symmetrically. Rank on one CRN set and score on disjoint worlds. Require positive lower 95% bound on hybrid-slate utility difference vs v5, no loss in raw top-five recall, and report raw top-ten recall, archetype overlap, mean regret, Q♠-held/passed and direction splits. Gate as sole component. |
| Belief | Use ≥1,024 independent roots with ambiguous Q♠ across early GM play, void/pass and mixed opponents. Require non-worse exact joint NLL and Q Brier on the GM mix, a positive paired reduction in Q-sensitive move regret, and no large confident-wrong tail on independent recorded games. Predeclare ordinary-queen rate noninferiority at +1 per 100 ordinary hands. Use family clusters for the paired rate difference and report moon rates plus U01; inconclusive intervals require more families. |
| Production | Lock one payload per head before final testing. Run target 75, shared-first, frozen shipped defenders and controller, native 108 ms DD, four rotations per family. Use fresh development families for selection and disjoint, unused final families once. Size the final by observed **family** variance for a prespecified meaningful gain, e.g. +0.5 pp at 80% power. Require paired lower 95% bound on Δfirst-place share above zero, with latency and ordinary-Q guards met. Fix multiplicity or reserve fresh finals if testing several heads. Gate any combined stack independently. |

For the eventual single-head production gate, use the existing `--candidate-play`, `--candidate-pass` or `--candidate-belief` override with `--research-profile production --control-profile production`. Verify the emitted CRCs, clocks, DD LUT, K, objective and frozen defenders. Keep raw family shares, and record ordinary hands and takes **per family and arm** to estimate exposure-adjusted uncertainty. For failed queen guards, retain the first root where choices diverged and replay a 2×2 crossing of belief posterior and continuation policy with paired random numbers. That experiment can connect a layout error to the downstream capture. The two shard totals cannot.

### Reproduction notes

Shipped SHA-256 prefixes (play/belief/pass) are `654196632d0d`, `8aaac0a2c3e9`, `aaaffd727fc6`. V8 latest prefixes are `cc19855741e0`, `f140d8d5c178`, `b77defabe842`. V7 play best is `83bd80aece3f`. Historical logs came from the deduplicated `logs/live_v7/**/live_hands.jsonl` archive. Synthetic decks used Python RNG seed 140903 with scores resampled from the 37 WTA hands, cycling all four directions. The two 512-hand populations used disjoint decks, a fixed v5 top-1 passer, and either v6 greedy seats or v6 plus deterministic Gen8 opponent seats. All model comparisons within a population are paired. The 32 all-GM prefixes reused the first 32 decks with standard MC passing and standard GM play through ply 23. Only prefix decisions enter their metrics. For the 37 root interventions the selection seed was 14 and all roots preceded the DD threshold. The fresh pass probe used 31 archived plus 48 synthetic non-hold racks, splitmix world seeds 141409 + rack index, and symmetric rank/select folds. All native probes linked an existing release library and used a single thread. [Probe sources and intermediate tables from this run](/tmp/ih14.Cwg4bv)

