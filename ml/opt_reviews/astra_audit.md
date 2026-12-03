# IronHeart v6 optimizer audit

**Fix the BF16 pass path before spending H100 time.** The default launcher enables BF16. In the first pass decision, autocast produces a BF16 single-card head and a pair contraction whose FP32 bias promotes its result to FP32. Indexed assignment puts those scores into a BF16 destination. I reproduced the dtype exception in the unmodified module using CPU BF16 autocast. The three existing FP32 parity checks all passed on the same checkout. No accelerator timing or Elo result can be inferred from those checks.

**The largest learning issue is inconsistent policy and return definitions.** At the default exploration temperature, PPO can clip an unchanged learner. The anchor can also charge a learner immediately after an identical weight copy. Separately, the critic predicts terminal unregularized utility while GAE bootstraps a stream with sampled policy costs. The patch uses one policy definition and gives each critic output the same future utility and costs used by the actor for that seat.

Reviewed all five files at IronHeart commit `14d66405fab29f5f6961c8a92d07d3712f667996`. Line references below refer to the original files in `ml/` unless prefixed with `src/`. The end of this report contains one cumulative, directly applicable unified diff covering all five. The implementation, measurements and patch replay used temporary copies. Only this report was written to the repository.

## Priorities and expected impact

H100 numbers below are **planning estimates**, conditional on a working BF16 baseline with the dtype failure repaired. Multipliers identify their denominator. They overlap and should not be multiplied. Estimates for strength use the current arena’s *hand proxy* only. Near zero, its formula gives 6.95 proxy points per 0.01 paired utility, regardless of the actual relationship to full-match Elo. For scale, “small” below means a working hypothesis of 0–0.005 Δu (0–3.5 proxy points), “medium” 0–0.015 (0–10.4). These are ablation priorities. All learning changes can regress real Elo. A numerical forecast of actual four-player match Elo would require match data.

| Priority | Proposed change | Expected impact on strength at equal training data | H100 estimate or work removed |
|---|---|---|---|
| P0 | Replace PassNet pair scatter with dense head, 78-row gather and precomputed triangle slots | Restores training. Neutral mathematical scores in FP32, modulo rounding | Original can fail before hand 1. Against a cast-only repair, provisional 0.8–2× PassNet forward. Test dense versus gathered on the actual batch |
| P0 | Unify masked, tempered distributions in collection, PPO and anchor. Align reference precision at the QAT switch | Small to medium. Restores ratio-one and zero-cost invariants | Approximately 1× update. One log-domain race per sample removes probability materialization and an extra clamp |
| P1 | Fit all four privileged outputs to correctly timed regularized Monte Carlo returns. Keep GAE frozen within PPO | Medium, greatest when the anchor drifts. Could lose strength if high-variance targets dominate | Roughly 1× for the math. Batching critic inference changes 52 calls into 13 at launcher defaults |
| P1 | Sum fixed-width sparse rows with embedding bags, compile the invoked model methods and omit unused value heads | Approximately 0 direct Elo. Gains at equal time depend on learning curves | Provisional 1.1–2× play forward. Removes a **477 MiB** v2 rollout intermediate per eager forward and **1,908 MiB** per training forward |
| P1 | Restrict historical and heuristic inference to static league cohorts, fuse tactical encoding, reduce small kernels | Approximately 0 at equal data. Stratification changes RNG and the variance of mode counts | 3 full-width policy trunks → 2.2 batch-equivalents at default fractions, an ideal 1.36× on those trunks alone. Approximately 1.03–1.25× rollout from routing alone |
| P1 | Fit PassNet conditional mean utility with common random numbers across candidates | Medium for a pass change, uncertain sign. The old target has both selection noise and a free intercept | Approximately 1× DMC from the loss. Forced-plies shortcut removes 5/52 encoder/policy calls in DMC and arena |
| P1 | Use the exact board-likelihood objective on a sampled belief batch | **0 direct arena Elo** with the policy-only arena. Potentially meaningful for the deployed belief-driven search, with unknown magnitude | No guaranteed speedup. 64 rows per 32,768-row learner minibatch is a budget choice. The 52-stage differentiable DP can still make belief updates slower |
| P1 | Use stable paired seeds, paired SE and quantized snapshots when choosing exports | 0 direct training Elo. May prevent promoting a weaker checkpoint | Same arena games. Removes repeated pass choices across halves. Quantized FP32 evaluation may be slower than BF16 |
| P2 | Pack tactical flags and reconstruct rank exactly, remove duplicate legal mask, accumulate metrics on device, use CUDA fused AdamW | Approximately 0 direct. Rank reconstruction restores rollout precision | 16× smaller tactical store, 1014 → 63.375 MiB. Estimate 0.95–1.15× iteration including unpack. Optimizer step alone might improve 1–1.5× |
| P2 | Keep factored NLL in FP32, make deterministic/empty normal support explicit, cache moon factors | Approximately 0 on valid, ordinary logits. Protects edge cases and gradients | Approximately 1× iteration. Removes a per-batch power and a small contraction vulnerable to reduced matmul precision |
| P3 | Match Rust’s second accepted moon representation and score saturation, surface total iteration time and persist completed exports | 0 expected on ordinary raw simulated deals. Improves artifact selection and recovery | Approximately 1× training. Volume commits add latency on evaluation iterations |

## Learning mathematics

### 1. PPO and the KL anchor

`gpu_train.py:125–135, 268–295, 438–492, 845–868`. Let μ(a|I) = softmax(mask(z_old)/T) on legal actions, and define π_new with the same mask and T. PPO needs exp(log π_new − log μ) on learner actions. The code uses T=1.05 in μ and T=1 in the numerator. For logits [0,2,5], the unchanged ratios are **[0.7952, 0.8746, 1.0090]**. The first action crosses the 0.8 lower clip threshold. With the shipped v2 model, seed 41 and 32 complete CPU deals, legal-action ratios spanned 0.6767–1.0536. The 1,290 sampled multi-option actions ranged from 0.8005 to 1.0529. None of those sampled actions crossed the clip threshold. This distinguishes a real identity failure from a claim of pervasive clipping. [PPO paper](https://arxiv.org/abs/1707.06347)

The sampled cost −η log(μ(a|I)/ρ(a|I)) has expectation −η KL(μ‖ρ). Its sign is correct. A sampled term can be positive. It should vanish pointwise when learner and anchor represent the same distribution. The current ρ uses T=1, even on the first rollout. The diff applies T before the legal log-softmax everywhere for the learner and its anchor. The historical opponent can independently use T=1. The separate entropy bonus changes the objective again. At a fixed state, maximizing −η KL(π‖ρ) + βH(π) favors π proportional to ρ raised to η/(η+β), before including game rewards. Advantage normalization and averaging entropy only on multi-option states change the effective relative scales in this implementation. Tune entropy and η together.

The per-game learner seat is fixed. `buf_logp_old` and `buf_logp_reg` on nonlearner turns describe a counterfactual learner action even though `buf_action` records the opponent action. Today those rows are masked out of PPO and cannot enter another seat’s same-seat GAE. They would contaminate shared costs or four-output regularized targets without a mask. The patch sets their reward modification to zero. On the first or a forced move, entropy, selected log probability and reference cost are all zero. Verify the replay ratio on multi-option learner rows before any optimizer step. Identical weights can still show roundoff from BF16 kernels chosen for different batch sizes. Original tactical inputs also make an FP16 round trip during replay.

Parameter EMA is not a mixture of policies. The anchor is frozen per batch and its parameters move after training. `qat` is a plain Python flag, so a weight snapshot never copies it. Currently an actor in QAT compares against FP-style references, and even a just-refreshed historical model can disagree. The patch toggles the EMA math with the learner, and copies the historical flag when taking the snapshot.

### 2. What R-NaD and NeuRD would change

`gpu_train.py:79–86, 313–351, 478–492, 515–518, 865–868`. This implementation optimizes own-return KL-regularized PPO against a league. DeepNash’s two-player transformation charges the acting player its sampled log ratio and credits the other player the opposite amount. Its regularization schedule uses reference policies over an interval. Its policy step uses action-value estimates and a thresholded, advantage-weighted **logit** update. A softmax log-policy gradient of a clipped importance ratio does not implement NeuRD. Gradients, behavior-policy treatment and fixed-point claims all differ. The paper’s two-player zero-sum guarantee cannot be transferred to a four-player Hearts utility with a live-score tiebreak. [DeepNash paper](https://pubmed.ncbi.nlm.nih.gov/36454847/) · [Authors’ R-NaD implementation](https://github.com/google-deepmind/open_spiel/blob/db0f4a78b1fd0bee0263d46d62fb4d693897329e/open_spiel/python/algorithms/rnad/rnad.py)

I chose own-seat KL-regularized PPO for the patch. This preserves the existing clipped learner and needs no model of the deterministic heuristic’s log probabilities. A different four-player experimental objective could redistribute the acting learner’s cost as three equal opposite credits. That would conserve the sum of *modifications* at each ply. It would also change what each seat values. Those credits must accumulate at their actual chronological times, including opponents’ turns between a seat’s decisions. Merely adding an opponent term at the same trick index is insufficient. A NeuRD experiment would additionally need legal per-action advantages, appropriate trajectory or action sampling corrections, and explicit update thresholds. There is no one-line NeuRD replacement for the current PPO surrogate.

### 3. Privileged critic and GAE

`gpu_env.py:713–765`, `gpu_models.py:243–263`, `gpu_train.py:249–275, 308–391, 520–527`. For actor seat i, the critic sees a **pre-action** state, all hands and public features. The actor accepts only its own canonical observation. The no-grad rollout freezes oracle outputs before any optimizer step. Conditional on the information state and the hidden deal, the sampled actor still has the actor’s policy distribution. Consequently the expected score-function term times this action-independent baseline is zero. Using a hidden deal for this baseline introduces no direct deploy-time information leak. Training a supervised ownership head also uses hidden labels only as targets. This argument does not make an approximate bootstrapped critic unbiased. [PerfectDou](https://arxiv.org/abs/2203.16406)

One decision for each absolute seat occurs exactly once per trick, so the seat permutation is correct. With γ=1, the final δ is u_end + cost − V, and earlier δ values are cost + V_next − V. There is no double terminal payment. At λ=1 the sum telescopes to realized regularized return − V irrespective of critic accuracy. At λ=0.95 the next bootstrap matters. The old bounded sigmoid output learns raw u_end via Smooth L1. Since both output and label originally lie in [0,1], the original loss is effectively quadratic on that range. The genuine mismatch is the missing expected future KL cost and the output range. A sampled regularized return can lie outside [0,1]. `buf_ret` is computed, scattered and then dropped.

The patch scatters the sampled cost into absolute seat i at its actual ply, reverse-sums **including the current action**, adds that seat’s terminal u, then rotates to all four relative targets. Future costs of a seat that already acted in a trick start at its next turn. The oracle fits those complete, detached targets with an unbounded output and squared loss. PlayNet’s 149 outcome logits and points/queen/moon labels retain their raw meanings. A frozen λ-return target is a possible lower-variance alternative for the acting output. Broadcasting that scalar to the other three heads would mislabel them.

The privileged vector itself compresses history. The trick one-hot loses order, the vector omits pass sets, the full played order, league opponent identity and reference policy, and match scores are normalized. This limits conditional value fidelity even with four exact hands. Moving opponents, anchor updates and changing actor weights cause drift between batches. For diagnosis, compare λ=1 against λ=0.95 on identical deal sets and report raw versus shaped target explained variance by trick and league. There is no need to detach the deployable actor from a shared oracle trunk because the two models already have separate parameters.

### 4. Counterfactual pass learning

`gpu_train.py:553–661`, `gpu_models.py:299–342`. Candidate generation is without replacement within each deal. The same three opponent passes, score vector and hidden deal are reused across K candidates. Those are genuine existing variance reductions. Later card plays are sampled independently across the K copies at T=0.35. One hidden completion and one stochastic continuation per choice create noisy labels. The old loss asks for E[softmax(U/0.025)] even though ranking expected utility needs E[U]. A utility difference of 0.10 changes the two-candidate target odds by exp(4) ≈ 54.6. Averaging a nonlinear softmax of single outcomes can reward noisy winners. Both original terms are invariant to adding the same constant to every prediction for a deal. The “calibrated to u01” comment is false for the intercept. This matters for interpreting scores. Argmax alone is shift-invariant.

The patch couples all K continuations with a shared independent exponential-noise vector per deal/ply/card. Each candidate keeps exactly its categorical marginal on its own legal support. Coupling often reduces the variance of differences, with no guaranteed reduction if continuations become anticorrelated. The loss fits raw u plus within-deal residuals by squared error. The latter emphasizes paired ranking while the former identifies the level. A selectable soft-ranking weight defaults to zero. Top-K selection still biases coverage toward the current model. The random remainder supplies support. Evaluate candidate ranking regret and absolute calibration on independent choices and hidden completions. Additional repeats should average utilities **before** constructing any nonlinear target. To reduce hidden-deal variance, redeal the opponents conditional on the same seat-0 hand, pass direction and match scores. Repeating the same hidden deal only reduces playout noise. Consider the value of T=0.35 continuations for a greedy deployed policy separately.

### 5. Belief model and factored value

`gpu_train.py:238–266, 395–418, 507, 529–550`, `train_belief.py:118–188, 442–486`, `src/search/neural_belief.rs:395–476`. Per-card masked CE trains a factorized classifier. The deployed board model assigns probability proportional to exp(sum of assigned edge logits) over complete **feasible** allocations. Its NLL is log Z(caps,domain) − sum of true assigned logits. The gradient on an edge is its conditional board marginal minus its target indicator. Per-card softmax normalizes each card independently and can assign mass to impossible hand sizes. Example: two free cards, two possible seats, capacity one each, all logits zero. Joint board NLL is log 2, or 0.3466 per free card. Independent NLL is log 2 **per card**. Adding a seat-wise constant to every edge leaves the board likelihood unchanged at fixed seat capacities but changes the independent classifier. Tripling the Q♠ CE weight further changes the objective.

The diff keeps the cheap CE for the training-only actor auxiliary head. It uses a two-count log-space DP for BeliefNet, with public capacities from global slots 31–33. The third count follows from the number of processed unseen cards. The online form includes forced singleton cards as forced transitions. Their score appears equally in log Z and the truth and cancels. This is equivalent on consistent deals to removing known locks and subtracting their capacities upfront, as the offline trainer does. The original online masks check **total** positive hand sizes, whereas the offline code also removes edges into zero residual capacity after locks. Exact completion enforces that restriction. The sampled rows come from a shuffled minibatch and the DP performs FP32 normalization. All-masked predecessor states use a finite dummy reduction before restoring −∞. Monitor finite partition functions, joint NLL per free card, per-trick NLL and Q♠ Brier from **DP marginals**. The GPU arena never invokes BeliefNet. For a deployed search strength claim, use a belief-enabled native search match at the same search budget.

`gpu_models.py:464–559`, `gpu_train.py:475–504, 779–782`, `train_nnue.py:1152–1264`. The original ValueLoss already casts BF16 logits to FP32 and is called outside the model autocast block. It uses logsumexp, and the current nonzero integer R gives 1−p^R ≥ 0.30 since max p=0.70. R=0 makes M exactly 0 on concentrated outcomes. I found no ordinary BF16 overflow bug here. The finite −1e9 sentinel instead makes an empty component row appear finite, and impossible nonmoon records can yield a huge finite NLL. Subtracting logsumexp manually can lose normalization on extremely offset logits. The check for nonnegative residual counts lacks the multinomial sum constraint. The original small einsum can also be affected by ambient autocast or CUDA matmul precision settings.

The patch uses FP32 log-softmax with explicit support, a double-precomputed 14-entry set of moon-factor matrices, a pointwise FP32 log-PMF reduction, and safe logsums for empty unused branches. It restores the residual sum check. Valid deterministic moons and normal states produce zero loss up to FP32 roundoff. Unsupported selected normal targets yield infinity, making upstream bad data visible. Inputs to this loss still have a contract: a valid queen seat, integer heart counts, and legal outcome context. Casting a corrupted queen label with clamp or feeding NaN logits is not a substitute for checking the rollout generator. A debug invariant can check target hearts sum to 13, raw points sum to 26, queen captured exactly once, and every observed board satisfies the masks, once per rollout.

## H100 work and memory inventory

All sizes below use MiB = 2²⁰ bytes. Default launcher shapes are B=8192, N=52B=425,984, 32,768 transitions per learner minibatch and two PPO epochs. These are logical tensor sizes in eager execution. Compiler fusion, allocator reuse, caches and backward saved tensors determine actual HBM traffic and peak memory. The installed Linux/CUDA build and runtime trace determine the final kernel list.

| Original site | Allocation, launch, sync or redundant work | Resolution |
|---|---|---|
| `gpu_models.py:145–169, 410–435` | The padded FP32 v2 table copies 7.84 MiB per call. Three networks × 52 plays = 1.19 GiB of table copies per rollout. The temporary gather of [8192,106,144] is much bigger at 477 MiB **per call**. At M=32768 it is 1908 MiB, and v3 increases the width to 256. Belief repeats the pattern at width 64. Backward needs dense table gradients and repeated row accumulation. | Use fixed-width `F.embedding_bag(..., mode="sum", padding_idx=0)` and map PAD to row zero only on the sparse branch. Real sparse IDs are ≥208, and real row zero still contributes and gets gradients through the dense GEMM. This preserves both model and checkpoint shapes. Pass globals also admit a summed bag. Profile CUDA embedding backward and the popular global rows. [PyTorch EmbeddingBag](https://docs.pytorch.org/docs/stable/generated/torch.nn.EmbeddingBag.html) |
| `gpu_train.py:268–285, 626–633, 711–725, 823–836` | Wrapping the module compiles its normal call entry. Calling the delegated custom `forward_gpu` bypasses that entry for PlayNet and BeliefNet. Oracle uses the normal entry. Reg, hist, pass, value loss, environment and arena are eager in the original. Value logits [B,149] are discarded on policy-only forwards. The three trunks have different weights. Reusing one trunk’s result for another would change the policy. | Add callable forward aliases, invoke the module, compile selected hot modules and implement a policy-only path. Route contiguous history cohorts to their own model and slice heuristic state without copying. Current and anchor still run on the full batch for static shapes. Policy-only removes the value head, not the tactical head. |
| `gpu_train.py:202–216, 249–306` | All three policies plus heuristic and two samplers execute on every game. Expected controlled-turn shares are 73.75% learner, 15% historical, 11.25% heuristic. Game fractions are 65/20/15%. | Make IID game batches stratified by mode, preserve random learner seat. Run history on the history game slice (20%, including turns of its learner), heuristic on its 15% slice. Boolean compaction of actor rows every ply would introduce dynamic shapes. If η=0 for an ablation, the entire anchor forward and stored anchor logp can be omitted. |
| `gpu_train.py:219–241, 286–304, 370–389, 455–471` | Tactical buffer alone is 1,063,256,064 bytes = **0.990 GiB**, at these defaults. Its FP32 minibatch materialization is 156 MiB, alongside a 78 MiB FP16 indexed gather and potential further cast for BF16 einsum. The full buffer is randomly reread every epoch. The separate legal mask duplicates the dense plane. Oracle FP16 storage is 292.5 MiB. Advanced indexing copies on each `[idx]`, while most final reshapes are views. | 23 binary tactical channels fit in three bytes per card. Channel 8 is rank/12 times legality, reconstructed exactly from card ID and the dense legal plane. This saves 950.625 MiB of persistent tactics plus 21.125 MiB for legal. Fusing pack/unpack matters because eager bit expansion allocates temporaries. Reuse storage across equal-size rollouts only after outstanding uses finish. In the original outer loop the previous rollout can stay referenced while the next one is being constructed on the right-hand side of the assignment. |
| `gpu_models.py:49–59, 151–190, 287–342, 421–436` | QAT repeatedly reduces, divides, rounds, clamps and reconstructs whole weight matrices. A frozen 14,272-row matrix is requantized on every QAT rollout forward. Activation rounding under BF16 can change ties near quantization boundaries. The QAT switch creates a new compiled specialization. FP32 table gradients and optimizer states remain large. | Quantize weights once for frozen evaluation copies; retain activation rounding. For a long QAT tail also benchmark once-per-rollout inference copies of play/reg and once-per-snapshot history, refreshing after the corresponding update. Keep STE fake quant on trainable weights during backward. Native integer dot products still need deployment parity checks. |
| `gpu_models.py:315–342, 367–398` | `w_pair[pair_rows]` produces [B,78,128] FP32 = 312 MiB at B=8192, followed by mixed-dtype contraction, 13×13 allocation, two advanced-index scatters, three pair gathers and several single-card gathers. Computing 16 float interaction features for all 286 triples costs another 143 MiB, plus int64 [B,286,3] cards/suits, scatter_add buffers, count masks and conversions. Hold deals compute ignored scores. | Dense 3978-way projection plus 78 gathers uses a 62.16 MiB BF16 output and tensor-core GEMM, at ~51× the pair dot-product FLOPs. Gather triangle and single positions from small tables. This trade can lose for small P or FP32 eval. The minimal alternative is the two-line cast repair below. A fused indexed dot or deal blocks sorted by public direction can retain sparse arithmetic; compare before specializing. The 16 features can be formed and accumulated by suit/card predicates inside a compiled pass forward. |
| `gpu_env.py:172–243, 265–315, 352–424` | Deal random keys, sort/scatter and match-score tensors are per hand batch. Pass setup clones hands even when replaced, initializes out/in before replacing them, creates a literal device LUT and duplicates the non-hold mask. In the 52-step loop each turn builds `arange(B)`, reads/writes multiple advanced-index tensors, creates scalar 13 on device, recomputes actor, and replaces trick buffers. Leading updates three suits separately. | Cache constants, use card-point lookup or scalar operands, update the three void bits together. Retain sequential dependencies between cards. Do not zero a buffer that aliases `current_leader` after assigning the winner. A larger change would use four fixed-position transition kernels with explicit tensor state, first-trick/final flags, and ordinal as tensor data. CUDA graph capture requires stable addresses and allocation/RNG discipline. |
| `gpu_env.py:427–542, 545–655, 683–709` | Hand gathers and abs/relative indices repeat across encoders. Domain loop makes three [B,52] masks; ordinal IDs, pad, 54 global columns and the float dense plane are materialized every ply. Tactical code repeats cumsums, often promotes sums to int64, builds [B,52] leading/following constants, allocates 24 planes and masks them. Pass encoding writes score bytes in a Python loop and top-k sorts 13 hand cards for each seat. | Cumsum legal/unseen once each; fuse tactical math by the four trick positions. Use cached lookup tensors. Reuse hand/relative/played views between encode, outcome, oracle and heuristic when profiling warrants a shared encoder. Strided `expand` itself is cheap; a reshape following expansion, indexing or dtype conversion can materialize it. |
| `gpu_env.py:713–817, 836–914`; `gpu_train.py:249–272` | Oracle encoding independently gathers all hands, builds current-trick one-hot with up to three indexed writes, normalizes features then concatenates 360 FP32 values. Outcome encoding re-gathers hearts/relative seats, loops over remaining seats and creates a constant tensor. Owner-label encoding gathers opponent hands again before casting bool→int64 for argmax. Heuristic recalculates hand, unseen ranks and moon alert. | Batch oracle inference over its stored inputs after collection, while weights are frozen. Encode one-handed shared facts once if these dominate. Constant winner candidates use relative seat order. Building a 4×4×52 owner tensor per ply is avoidable if the initial post-pass card owners are gathered and masked by live/unseen cards. |
| `gpu_train.py:125–135, 313–368, 438–465, 529–550` | Sampling builds probabilities, performs redundant nonnegative clamp and calls multinomial. Backend validation/synchronization depends on PyTorch version. GAE builds a scatter index in 52 Python assignments and rotates labels in a second 52-step loop. `adv_all[is_lrn_all]` has data-dependent output size on CUDA. Every minibatch extracts five or six Python floats. Default 13 minibatches × two epochs give 143 scalar `.item()` calls for these losses. | Use a log-domain exponential race on finite legal logits, one indexed seat permutation, vectorized final-label gathers, static-shape weighted moments and one device-to-host stats transfer per update phase. Belief loss previously divided its epoch-zero sum by the count for all epochs. A `.item()` call is a synchronization opportunity; several calls on already-complete work need not incur several full kernel waits. |
| `gpu_train.py:515–546, 833–838, 865–868` | Three separate backward passes train independent networks, with zeroing, clip-norm reductions and AdamW dispatch per model. Parameter (\mathrm{EMA}\) loops tensor by tensor, including unused auxiliary heads on the anchor. Historical state and four frozen copies include unused heads. | Keep `set_to_none=True`, pass `fused=True` on CUDA, leave CPU/MPS defaults. Benchmark optimizer separately because large embedding gradients can dominate. Foreach EMA on matching parameter lists or maintaining inference-only copies can help after profiling. Combining independent backward passes may increase peak memory. |
| `gpu_train.py:153–170, 589–638, 694–748` | Pass selection encodes/forwards four seats separately, including Hold hands. DMC recomputes seat-0 pass scores for an opponent pass subsequently overwritten; repeat_interleave physically duplicates deal/pass/cards over K. Eval recomputes the same candidate/opponent passes in each half and both policies on all games per ply. Several terminal metrics extract Python scalars. | Hoist evaluation passes across duplicate halves. Seat 0’s DMC choice needs only its candidate head; opponents can be evaluated for seats 1–3 alone. DMC states must diverge after the pass. Initial data can use expand/views until first write. Batch all seats only with a memory budget, especially the 286×16 features. Skip neural encoding on globally forced opening and last four plies for playout-only calls. |
| `gpu_utility.py:116–182, 195–218`; `gpu_models.py:489–559` | Utility performs two four-element sorts, eight axis reads and five vertex gathers per lookup, then tie averaging and terminal payoff on the batch. Both +/- continuation branches evaluate even without a moon. Each table alone uses ~280 KiB FP32; there are two. Value loss allocates component masks [M,4,4,9], clones bundled hearts, creates one-hot/ones and multiple mixture tensors. | Low frequency for utility: keep fixed-shape lookup; host `if has_moon.any()` would synchronize. Avoid TF32-sensitive tie bmm and reuse cached factors for the per-minibatch NLL. Consider compiling the utility function only after measuring cold-start cost versus its few calls. |
| `gpu_train.py:752–769, 840–845, 877–929`; `modal_h100.py:23–46, 82–116, 120–141` | Export pulls layer tensors to CPU and the writer loops through rows/columns for quantization; best/latest can duplicate the same serialization. Warm compilation, QAT specializations, arena, exports and volume commits consume the timed session. Current hands/s is sampled before arena/export, mixes PPO/pass into rollout time, and counts no DMC/eval hands. Torch/numpy have lower bounds only. The run name is a fixed volume path and the sole explicit commit is after normal return. | Report total iteration wall time as a second metric, distinguish data collection from updates, reuse serialized bytes when writing identical snapshots, and pin the exact Linux CUDA wheel after a real smoke test. Patch exposes batch/eval knobs to the local entrypoint, excludes review docs from the build, and explicitly commits completed evaluation exports. These exports do not contain optimizer or RNG state for exact resume. Distinct experiment names avoid mixing unrelated checkpoints. |

**Smallest independent P0 repair.** In `gpu_models.py:327–328`, these assignments preserve the original gathered pair algorithm. Use this alternative alone to isolate the BF16 blocker and establish the comparison baseline for the dense-gather patch.

```python
pair_mat[:, tb.pair_i, tb.pair_j] = pair_scores.to(pair_mat.dtype)
pair_mat[:, tb.pair_j, tb.pair_i] = pair_scores.to(pair_mat.dtype)
```

**Compilation boundaries.** A Python loop over a static range in an eager caller incurs host dispatch. It is not itself a TorchDynamo graph break. Compiling the whole simulator naïvely can create guards on `step_idx`, `trick_len`, `trick_idx`, the dataclass’s reassigned fields, the device cache and the batch size, or unroll a huge graph. The original observation/step path has no explicit `.item()` inside a hand. That does not imply CUDA-Graph capture or zero synchronization for every operator. `return_aux`, `policy_only`, grad/no-grad, QAT, autocast, full/last minibatches, hist and eval batch sizes can all specialize. The patch compiles the regular model calls, loss, pack/unpack and tactical helper, and keeps phase control in Python. It does not assume Inductor has a fused implementation of embedding-bag backward. A custom counting backend on CPU recorded zero captured graphs on 52 original `opt.forward_gpu(...)` calls and one full graph for a patched policy-only call. [PyTorch compilation model](https://docs.pytorch.org/docs/stable/torch.compiler.html)

## Utility, evaluation and deployment

- **LUT parity.** `gpu_utility.py:35–60, 105–182, 184–237` follows unscaled integer score gaps, descending simplex fractions, average over sorted ties, bounded positive tiebreak, objective-specific terminal rules and the shooter’s best utility, with +26 on ties. WTA needs a unique minimum, PlayOK permits a tied minimum at terminal. The ordinary 52-card simulator emits raw totals with one 26 on a moon. The separate parity gap is that Rust’s PlayOK helper also accepts [0,26,26,26] for shooter 0, while the original GPU mask can treat all three 26s as shooters. GPU addition also omits Rust’s i16 saturation at score boundaries. The patch fixes these cases. A live LUT is a calibrated continuation estimate, even when the GPU reproduces its arithmetic exactly. The opening/mid/end sampled score mixtures omit negative PlayOK scores reachable after −26 and tied-lowest WTA overtime above target. Independent random pass directions and scores do not reproduce their joint distribution in real matches. See `gpu_env.py:172–205, 233–241`, `src/core/utility.rs:192–219, 296–308, 360–465`, `src/ml/obs.rs:79–100`. A replay-derived match-state pool would allow evaluation with natural frequencies without discarding the deliberately difficult training strata.
- **Duplicate arena.** `gpu_train.py:683–748, 889–914` reuses deals across halves and compares seat 0 under 1v3 against seat 0 with all policies swapped. It changes the other three seats too. It estimates this lineup contrast; it cannot isolate the marginal effect of replacing one seat against three fixed opponents. A consistent zero for identical policies is a strong smoke test. `elo_hand` uses 0.5+Δu as if it were a pairwise win probability and clips to [0.01,0.99]. It is neither an observed win probability nor a match rating. The patch retains the compatibility field, uses common deal seeds across checkpoints, returns the SE of the **paired per-deal differences**, and evaluates fake-quantized copies. For a final comparison, evaluate fresh held-out duplicate full matches, seat rotations, both score objectives separately, across training seeds; cluster uncertainty by base deal/match. Reusing a fixed tuning set still creates winner’s curse when choosing its maximum.
- **Which network is being measured.** The policy-only GPU arena cannot establish belief/search strength, value-composition strength or full Rust INT8 numerical parity. Whole-match states, native search budgets and quantized near-tie decisions can move the ranking. In v3 or scratch runs `base_play` is the random initial candidate when the v2 warm start is skipped. The resulting “vs base” score is not progress over the shipped v2 champion. The shipped fixtures here are PlayOK rules ID 2 and have 6/5/4 descriptors for play/pass/belief. Original warm loaders validate model kind but do not enforce requested game/rules compatibility. Allow an intentional cross-rules transfer explicitly when reporting the baseline. A five-descriptor legacy play model with matching trunk widths leaves a randomly initialized tactical head in the original loader; the patch zeroes it. References: `gpu_models.py:194–225, 344–364, 438–457`, `gpu_train.py:793–821`, `src/bots/nnue.rs:1184–1230, 1300–1339`.
- **Wall budget and artifacts.** `gpu_train.py:838–851, 911–938`, `modal_h100.py:42–46, 65–67, 103–116`. With 600 iterations, QAT originally begins at iteration 540. A timed run can stop before then while still exporting an INT8 artifact and calling it QAT. The patch consults elapsed time as well and records whether QAT actually ran. An iteration can still overrun the wall target; a single long first iteration can still exhaust the budget before QAT. The cosine LR remains step-based and can finish far above its minimum on a time-limited run. The final bare filenames contain the **last** weights, while the selected eval checkpoint has a `_best` suffix. A parse/CRC round trip verifies file structure only. Record checkpoint iteration, quantization mode, rules, score objective and artifact hash in an experiment manifest before using the result for a strength claim.

## Verification and acceptance

The cumulative diff passes `git apply --check` against the reviewed tree. Applying the extracted diff to a separate untouched snapshot reproduced all five checked Python files byte for byte.

**Executed on the Mac with the supplied venv, PyTorch 2.15.0.** Three existing CPU tests passed before and after the main changes: utility, environment/observation, and model/value/format parity. The original BF16 pass forward raised “Index put requires the source and destination dtypes match, got BFloat16 for the destination and Float for the source.” The replacement produced a [6,286] score tensor and finite gradients for every PassNet parameter under CPU BF16 autocast.

- With 12 complete CPU hands, λ=1 and independently initialized actor and anchor, recomputed learner log probabilities gave a maximum unchanged-weight ratio error of **0**. Explicitly summing future costs ply by ply for all four relative seats agreed with the patched target to **5.96e−8**. Acting value plus GAE agreed with the realized target to **2.38e−7**.
- Two heterogeneous capacity examples, one containing a forced singleton, matched `train_belief.constrained_nll` in both scalar loss and logits gradients with maximum observed difference **0**. On six hands, all 52 tactical tensors survived pack/unpack exactly. A separate tiny MPS pack/unpack and play-embedding backward probe passed.
- BF16-input stress cases with large logits included a deterministic moon, deterministic nonmoon, opening normal and opening moon. The patched loss returned [0, 0, 76.0926, 131.5] in FP32 with finite backward gradients. The two PlayOK moon score representations gave identical utilities after the patch.
- Single-thread CPU bag microbenchmark: B=512, width=144, 106 sparse IDs, five forced PAD slots, one warm-up, median of 11 forwards. Original gather-plus-sum **1.71 ms**, fixed-width embedding-bag **0.72 ms**. Max absolute sum difference on random unit-scale weights **1.53e−5**. Accumulation order changes FP rounding. This timing applies to the CPU kernel comparison.
- A temporary warm-started CPU run completed one iteration with six hands, two PPO epochs, exact belief rows, a three-candidate DMC step, both four-deal arenas, enabled QAT and round-trip exports of all three networks. Its strength metrics are meaningless at that sample size. No Modal invocation, CUDA kernel benchmark, or heavy training was run.

**How to decide whether to keep the optimizations.** Treat the two-line dtype repair as the working comparison build. Hold seed, deal counts, learning updates, and the ablation’s policy objective fixed. For future H100 measurements, use CUDA events and explicit synchronization at measurement boundaries for rollout, oracle batch, PPO, belief, pass and arena separately. Include cold compilation and evaluation/export in a second end-to-end wall figure. Reset peak memory stats per phase. A short profiler trace should record operator shapes and allocations, including embedding backward, index_select/index_put, casts, concatenation, copy, synchronization and optimizer kernels. Inspect TorchDynamo guard/recompile logs, test both QAT and FP paths, and report median and dispersion over warmed iterations. Record driver, exact CUDA/PyTorch build and precision flags. Test the dense PassNet tradeoff at P=512, B=2048 and B=8192. For model selection use paired Δu with a confidence interval on the tuning corpus and reserve independent full-match results for final Elo.

## Exact patch

The single diff below is cumulative against the reviewed commit. It preserves deployed descriptor dimensions and custom `forward_gpu` entry points. The online oracle rollout target is renamed `oracle_target` to distinguish it from raw terminal utility. The patch chooses a 64-row exact belief budget, stratified league counts and mean-utility pass regression. Each is an experimental choice for ablation. The critical BF16 two-line fix above can be tested independently.

To extract and validate the patch from the IronHeart root without changing source:

```sh
awk '/^```diff$/{emit=1;next} emit && /^```$/{exit} emit{print}' ml/opt_reviews/astra_audit.md > /tmp/ironheart-astra.patch
git apply --check /tmp/ironheart-astra.patch
```

```diff
diff --git a/ml/gpu_env.py b/ml/gpu_env.py
--- a/ml/gpu_env.py
+++ b/ml/gpu_env.py
@@ -11,7 +11,7 @@
 """
 from __future__ import annotations
 
-from dataclasses import dataclass
+from dataclasses import dataclass, fields
 
 import numpy as np
 import torch
@@ -44,6 +44,7 @@
         self.arange52 = torch.arange(52, device=device, dtype=torch.long)
         self.suit_of_card = self.arange52 // 13          # [52] 0..3
         self.rank_of_card = self.arange52 % 13           # [52] 0..12
+        self.byte_shifts = torch.arange(8, dtype=torch.uint8, device=device)
         self.rank_norm = self.rank_of_card.float() / 12.0
         self.is_heart = self.arange52 >= 39              # [52] bool
         self.is_qs = self.arange52 == QS_INDEX           # [52] bool
@@ -77,6 +78,11 @@
         pair_j = [j for i in range(13) for j in range(i + 1, 13)]
         self.pair_i = torch.tensor(pair_i, device=device, dtype=torch.long)
         self.pair_j = torch.tensor(pair_j, device=device, dtype=torch.long)
+        pair_slot = {pair: n for n, pair in enumerate(zip(pair_i, pair_j))}
+        self.triple_pairs = torch.tensor(
+            [(pair_slot[i, j], pair_slot[i, k], pair_slot[j, k]) for i, j, k in triples],
+            device=device, dtype=torch.long,
+        )
 
     @classmethod
     def get(cls, device: torch.device) -> "_EnvTables":
@@ -124,6 +130,13 @@
     cur_trick_pts: torch.Tensor   # [B] long
     cur_trick_has_qs: torch.Tensor # [B] bool
     step_idx: int                 # 0..52 (shared across batch since every hand has 52 plays!)
+
+    def batch_view(self, rows: slice) -> "GPUHeartsState":
+        # Read-only view for evaluating an opponent on a contiguous league cohort.
+        data = {f.name: getattr(self, f.name) for f in fields(self)}
+        data.update({k: v[rows] for k, v in data.items() if isinstance(v, torch.Tensor)})
+        data["batch_size"] = data["hands"].shape[0]
+        return GPUHeartsState(**data)
 
     def clone(self) -> "GPUHeartsState":
         return GPUHeartsState(
@@ -375,15 +388,14 @@
     is_heart_c = action >= 39
     is_qs_c = action == QS_INDEX
     is_pen_c = is_heart_c | is_qs_c
-    pts_c = torch.where(is_qs_c, torch.tensor(13, device=state.device), is_heart_c.long())
+    pts_c = tb.card_points[action]
 
     if pos == 0:
         # Leading a new trick
         if trick_idx >= 1:
             # Leading hearts when unbroken proves void in clubs, diamonds, spades
             forced_heart_lead = (~state.hearts_broken) & is_heart_c  # [B]
-            for s in (0, 1, 2):
-                state.voids[b_idx, actor, s] |= forced_heart_lead
+            state.voids[b_idx, actor, :3] |= forced_heart_lead[:, None]
         state.cur_trick_cards[:, 0] = action
         state.cur_trick_cards[:, 1:] = -1
         state.cur_trick_winner = actor.clone()
@@ -430,6 +442,7 @@
     legal_mask: torch.Tensor | None = None,
     out_known: bool = True,
     in_known: bool = True,
+    tactical_fn=None,
 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
     """Build exact PlayNet/BeliefNet GPU observation tensors (ZERO CPU-GPU syncs!).
 
@@ -526,7 +539,8 @@
     sparse_106 = torch.cat([card_sparse, global_sparse], dim=1)  # [B, 106]
 
     # Exact PlayNet v2 24-dim per-card tactical features [B, 52, 24]
-    tactical_24 = _play_tactical_features_gpu(
+    fn = _play_tactical_features_gpu if tactical_fn is None else tactical_fn
+    tactical_24 = fn(
         my_hand=my_hand,
         legal_mask=legal_mask,
         unseen_mask=unseen,
@@ -572,13 +586,15 @@
     # Cumulative legal/unseen checks within each suit via cumsum (zero bitmask ops!)
     leg_f = leg_4x13.int()
     uns_f = uns_4x13.int()
-    leg_below_cnt = torch.cumsum(leg_f, dim=2) - leg_f               # cards strictly below rank r
+    leg_prefix = torch.cumsum(leg_f, dim=2, dtype=torch.int32)
+    leg_below_cnt = leg_prefix - leg_f               # cards strictly below rank r
     leg_tot = leg_f.sum(dim=2, keepdim=True)
-    leg_above_cnt = leg_tot - torch.cumsum(leg_f, dim=2)             # cards strictly above rank r
-
-    uns_below_cnt = torch.cumsum(uns_f, dim=2) - uns_f
+    leg_above_cnt = leg_tot - leg_prefix             # cards strictly above rank r
+
+    uns_prefix = torch.cumsum(uns_f, dim=2, dtype=torch.int32)
+    uns_below_cnt = uns_prefix - uns_f
     uns_tot = uns_f.sum(dim=2, keepdim=True)
-    uns_above_cnt = uns_tot - torch.cumsum(uns_f, dim=2)
+    uns_above_cnt = uns_tot - uns_prefix
 
     is_leading_b = trick_len == 0
     if is_leading_b:
@@ -596,7 +612,7 @@
 
         # Between cur_win_rank and rank r (strictly) for lowest_winner:
         # card is lowest winner iff beats and (leg_below_cnt(r) - leg_leq_cnt(cur_win_rank) == 0)
-        leg_leq_4x13 = torch.cumsum(leg_f, dim=2)  # [B, 4, 13]
+        leg_leq_4x13 = leg_prefix  # [B, 4, 13]
         win_r = cur_win_rank.clamp(0, 12)
         b_idx = torch.arange(B, device=dev, dtype=torch.long)
         # Count of legal cards in each suit with rank <= cur_win_rank: [B, 4, 1]
diff --git a/ml/gpu_models.py b/ml/gpu_models.py
--- a/ml/gpu_models.py
+++ b/ml/gpu_models.py
@@ -119,6 +119,7 @@
         self.h2_dim = h2
         self.with_aux = with_aux
         self.qat = False
+        self.quantize_eval_activations = False
 
         # Core deployable `.ihbn` layers (exact 6 descriptors)
         self.bag = nn.Embedding(PLAY_BAG_ROWS, bag_d)
@@ -142,9 +143,6 @@
             self.aux_qs = None
             self.aux_moon = None
 
-        # Constant zero row buffer for padded fixed-width gather
-        self.register_buffer("_zero_row", torch.zeros(1, bag_d), persistent=False)
-
     def _w(self, lin: nn.Linear) -> torch.Tensor:
         return fake_quant_weight(lin.weight, True) if self.qat else lin.weight
 
@@ -154,18 +152,18 @@
         # 1. Binary card planes (0:hand, 1:out, 2:in, 5:legal) -> Tensor Core GEMM!
         h_bin = F.linear(dense_208.to(w_bag.dtype), w_bag[:208].t())
         # 2. Fixed-width sparse gather (52 domain/played w/ PAD=14272 + 54 globals)
-        zero_row = self._zero_row.to(dtype=w_bag.dtype, device=w_bag.device)
-        w_pad = torch.cat([w_bag, zero_row], dim=0)  # [14273, D]
-        h_sp = F.embedding(sparse_106, w_pad).sum(dim=1)
+        # Sparse IDs start at 208. Row 0 is used only by the separate dense path.
+        ids = torch.where(sparse_106 == PLAY_BAG_ROWS, 0, sparse_106)
+        h_sp = F.embedding_bag(ids, w_bag, mode="sum", padding_idx=0)
         h = crelu(h_bin + h_sp + self.bag_bias.to(w_bag.dtype))
-        if self.qat:
+        if self.qat or self.quantize_eval_activations:
             h = fake_quant_activation(h)
 
         h = crelu(F.linear(h, self._w(self.l1), self.l1.bias))
-        if self.qat:
+        if self.qat or self.quantize_eval_activations:
             h = fake_quant_activation(h)
         h = crelu(F.linear(h, self._w(self.l2), self.l2.bias))
-        if self.qat:
+        if self.qat or self.quantize_eval_activations:
             h = fake_quant_activation(h)
         return h
 
@@ -175,11 +173,14 @@
         sparse_106: torch.Tensor,
         tactical_24: torch.Tensor,
         return_aux: bool = False,
+        policy_only: bool = False,
     ):
         z = self.trunk_gpu(dense_208, sparse_106)
         pol = F.linear(z, self._w(self.policy), self.policy.bias)
         g_tac = F.linear(z, self._w(self.policy_tactical), self.policy_tactical.bias)
         pol = pol + torch.einsum("bf,bcf->bc", g_tac, tactical_24.to(g_tac.dtype))
+        if policy_only:
+            return pol
         val = F.linear(z, self._w(self.value), self.value.bias)
         if not return_aux or not self.with_aux:
             return pol, val
@@ -190,6 +191,8 @@
             "moon": self.aux_moon(z),
         }
         return pol, val, aux
+
+    forward = forward_gpu
 
     def export_ihbn(self, rules_id: int = 2) -> bytes:
         descs = [
@@ -219,6 +222,9 @@
             for mod, d in ((self.l1, ds[1]), (self.l2, ds[2]), (self.policy, ds[3]), (self.value, ds[4])):
                 mod.weight.copy_(torch.from_numpy(_dequant_desc_weight(d)))
                 mod.bias.copy_(torch.from_numpy(d["biases"].copy()))
+            if len(ds) == 5:
+                self.policy_tactical.weight.zero_()
+                self.policy_tactical.bias.zero_()
             if len(ds) >= 6:
                 self.policy_tactical.weight.copy_(torch.from_numpy(_dequant_desc_weight(ds[5])))
                 self.policy_tactical.bias.copy_(torch.from_numpy(ds[5]["biases"].copy()))
@@ -244,7 +250,7 @@
     """Asymmetric Perfect-Information Critic (PerfectDou PID / Suphx Oracle Guiding).
 
     Takes `[B, ORACLE_DIM]` (all 4 hands + exact public state + match scores) and predicts
-    `[B, 4]` expected end-of-hand PlayOK75 utility `u01` for all 4 relative seats (seat 0 = actor).
+    `[B, 4]` regularized returns for all relative seats (seat 0 = current actor).
     Used strictly during training for ultra-low-variance GAE advantage estimation.
     """
 
@@ -259,8 +265,8 @@
         h = F.silu(self.in_proj(oracle_x))
         for blk in self.blocks:
             h = blk(h)
-        # Utility u01 lies in [0, 1]
-        return torch.sigmoid(self.head(self.norm_out(h)))
+        # Unbounded sampled KL costs enter the regularized Monte Carlo targets.
+        return 0.5 + self.head(self.norm_out(h))
 
 
 # ---------------------------------------------------------------------------
@@ -273,6 +279,7 @@
         self.bag_d = bag_d
         self.ctx_d = ctx_d
         self.qat = False
+        self.quantize_eval_activations = False
         self.bag = nn.Embedding(PASS_BAG_ROWS, bag_d)
         nn.init.normal_(self.bag.weight, std=0.05)
         self.bag_bias = nn.Parameter(torch.zeros(bag_d))
@@ -287,12 +294,12 @@
     def trunk_gpu(self, hand_52: torch.Tensor, global_sparse_54: torch.Tensor) -> torch.Tensor:
         w_bag = fake_quant_weight(self.bag.weight, False) if self.qat else self.bag.weight
         h_hand = F.linear(hand_52.to(w_bag.dtype), w_bag[:52].t())
-        h_glob = F.embedding(global_sparse_54, w_bag).sum(dim=1)
+        h_glob = F.embedding_bag(global_sparse_54, w_bag, mode="sum")
         h = crelu(h_hand + h_glob + self.bag_bias.to(w_bag.dtype))
-        if self.qat:
+        if self.qat or self.quantize_eval_activations:
             h = fake_quant_activation(h)
         z = crelu(F.linear(h, self._w(self.context), self.context.bias))
-        if self.qat:
+        if self.qat or self.quantize_eval_activations:
             z = fake_quant_activation(z)
         return z
 
@@ -319,27 +326,19 @@
         pid = cj * (cj - 1) // 2 + ci
         pair_rows = dir_safe.unsqueeze(1) * 1326 + pid  # [B, 78]
 
-        w_pair = self._w(self.pair)  # [3978, 128]
-        pair_scores = torch.einsum("bd,bpd->bp", z, w_pair[pair_rows]) + self.pair.bias[pair_rows]
-
-        # Assemble [B, 13, 13] symmetric pair score matrix
-        pair_mat = torch.zeros((B, 13, 13), device=dev, dtype=a.dtype)
-        pair_mat[:, tb.pair_i, tb.pair_j] = pair_scores
-        pair_mat[:, tb.pair_j, tb.pair_i] = pair_scores
-
-        ti, tj, tk = tb.triples[:, 0], tb.triples[:, 1], tb.triples[:, 2]
-        s = (
-            a.gather(1, hand_cards_13[:, ti])
-            + a.gather(1, hand_cards_13[:, tj])
-            + a.gather(1, hand_cards_13[:, tk])
-            + pair_mat[:, ti, tj]
-            + pair_mat[:, ti, tk]
-            + pair_mat[:, tj, tk]
-        )
+        all_pairs = F.linear(z, self._w(self.pair), self.pair.bias)
+        pairs = all_pairs.gather(1, pair_rows).float()
+        singles = a.gather(1, hand_cards_13).float()
+        ti, tj, tk = tb.triples.unbind(1)
+        ij, ik, jk = tb.triple_pairs.unbind(1)
+        s = singles[:, ti] + singles[:, tj] + singles[:, tk]
+        s = s + pairs[:, ij] + pairs[:, ik] + pairs[:, jk]
 
         # 16 interaction features (§3)
         feats = _pass_interaction_features_gpu(hand_cards_13, tb)
         return s + torch.einsum("bg,btg->bt", g, feats.to(g.dtype))
+
+    forward = forward_gpu
 
     def export_ihbn(self, rules_id: int = 2) -> bytes:
         descs = [
@@ -413,7 +412,6 @@
         self.l1 = nn.Linear(bag_d, h1)
         self.l2 = nn.Linear(h1, h2)
         self.head = nn.Linear(h2, 156)  # 52 cards * 3 opponents
-        self.register_buffer("_zero_row", torch.zeros(1, bag_d), persistent=False)
 
     def _w(self, lin: nn.Linear) -> torch.Tensor:
         return fake_quant_weight(lin.weight, True) if self.qat else lin.weight
@@ -421,9 +419,9 @@
     def forward_gpu(self, dense_208: torch.Tensor, sparse_106: torch.Tensor) -> torch.Tensor:
         w_emb = fake_quant_weight(self.emb.weight, False) if self.qat else self.emb.weight
         h_bin = F.linear(dense_208.to(w_emb.dtype), w_emb[:208].t())
-        zero_row = self._zero_row.to(dtype=w_emb.dtype, device=w_emb.device)
-        w_pad = torch.cat([w_emb, zero_row], dim=0)
-        h_sp = F.embedding(sparse_106, w_pad).sum(dim=1)
+        # Sparse IDs start at 208. Row 0 is used only by the separate dense path.
+        ids = torch.where(sparse_106 == PLAY_BAG_ROWS, 0, sparse_106)
+        h_sp = F.embedding_bag(ids, w_emb, mode="sum", padding_idx=0)
         bag = crelu(h_bin + h_sp + self.emb_bias.to(w_emb.dtype))
         if self.qat:
             bag = fake_quant_activation(bag)
@@ -434,6 +432,8 @@
         if self.qat:
             h2 = fake_quant_activation(h2)
         return F.linear(h2, self._w(self.head), self.head.bias)  # [B, 156]
+
+    forward = forward_gpu
 
     def export_ihbn(self, rules_id: int = 2) -> bytes:
         descs = [
@@ -466,7 +466,10 @@
 
     def __init__(self):
         super().__init__()
-        self.register_buffer("heart_p", torch.from_numpy(HEART_P_NP))                 # [9, 4]
+        # R is integer in 0..13. Evaluate 1-p**R once in double, then store FP32.
+        rem = np.arange(14, dtype=np.float64)[:, None, None]
+        keep = -np.expm1(rem * np.log(HEART_P_NP.astype(np.float64).T))
+        self.register_buffer("keep_nonmoon", torch.from_numpy(keep.astype(np.float32)))
         self.register_buffer("heart_logp", torch.from_numpy(np.log(HEART_P_NP)))      # [9, 4]
         lf = np.zeros(14, dtype=np.float32)
         for n in range(1, 14):
@@ -500,15 +503,14 @@
         # Allowed (w, q)
         done = queen_completed >= 0
         q_done_safe = queen_completed.clamp(0, 3)
-        q_done_mask = F.one_hot(q_done_safe, num_classes=4).bool()[:, None, :].expand(B, 4, 4)
+        q_done_mask = (q_done_safe[:, None] == self.arange4)[:, None, :]
         q_allowed = torch.where(done[:, None, None], q_done_mask, torch.ones((B, 4, 4), device=vl.device, dtype=torch.bool))
         q_allowed = torch.where(queen_bundled[:, None, None], self.eye4[None].expand(B, 4, 4), q_allowed)
         allowed_wq = candidate_w[:, :, None] & q_allowed  # [B, 4, 4]
 
         # Moon-exclusion normalizer M[b, w, q, k]
         conc = (b.sum(dim=2, keepdim=True) - b) == 0  # [B, 4, 4]
-        moon_prob = self.heart_p.t()[None, None, :, :] ** R[:, :, None, None]  # [B, 4, 4, 9]
-        M = torch.where(conc[:, :, :, None], 1.0 - moon_prob, torch.ones_like(moon_prob))
+        M = torch.where(conc.unsqueeze(3), self.keep_nonmoon[R.long()], 1.0)
         comp_allowed = allowed_wq[:, :, :, None] & (M > 1e-12)
         comp_allowed_flat = comp_allowed.reshape(B, 144)
         any_comp = comp_allowed_flat.any(dim=1)
@@ -520,8 +522,7 @@
             class_allowed,
             torch.ones_like(class_allowed),
         )
-        cls_masked = class_logits.masked_fill(~class_allowed_safe, -1e9)
-        log_p_cls = cls_masked - torch.logsumexp(cls_masked, dim=1, keepdim=True)
+        log_p_cls = F.log_softmax(class_logits.masked_fill(~class_allowed_safe, -torch.inf), dim=1)
 
         # Target classification: moon iff target_hearts[q] == 13
         th = target_hearts.float()
@@ -531,8 +532,10 @@
         moon_nll = -log_p_cls.gather(1, (tq + 1).unsqueeze(1)).squeeze(1)
 
         # Normal branch: sum over allowed (w, k) consistent with residual d = target_hearts - b_w >= 0
-        comp_flat = comp.reshape(B, 144).masked_fill(~comp_allowed_flat, -1e9)
-        log_mix = (comp_flat - torch.logsumexp(comp_flat, dim=1, keepdim=True)).reshape(B, 4, 4, 9)
+        # Give the unused all-moon row a finite distribution for backward.
+        safe_comp = comp_allowed_flat | (~any_comp).unsqueeze(1)
+        comp_flat = comp.reshape(B, 144).masked_fill(~safe_comp, -torch.inf)
+        log_mix = F.log_softmax(comp_flat, dim=1).reshape(B, 4, 4, 9)
 
         # Select q = tq: log_mix_q [B, 4, 9], allowed_q [B, 4, 9], M_q [B, 4, 9]
         q_idx = tq.view(B, 1, 1, 1).expand(B, 4, 1, 9)
@@ -541,19 +544,23 @@
         M_q = M.gather(2, q_idx).squeeze(2).clamp_min(1e-12)   # [B, 4, 9]
 
         d = th[:, None, :] - b  # [B, 4, 4]
-        d_valid = (d >= -0.5).all(dim=2)  # [B, 4]
+        d_valid = (d >= 0).all(dim=2) & (d.sum(2) == R)  # [B, 4]
         d_int = d.round().clamp(0, 13).long()
         R_int = R.round().clamp(0, 13).long()
 
         # Multinomial log PMF: log(R!) - sum_s log(d_s!) + sum_s d_s * log(p_k[s])
         log_coeff = self.logfact[R_int] - self.logfact[d_int].sum(dim=2)  # [B, 4]
         # d_int [B, 4, 4] x heart_logp [9, 4] -> [B, 4, 9]
-        log_pk = torch.einsum("bws,ks->bwk", d_int.float(), self.heart_logp)
+        log_pk = (d_int.float().unsqueeze(2) * self.heart_logp).sum(-1)
         log_pmf = log_coeff[:, :, None] + log_pk - torch.log(M_q)  # [B, 4, 9]
 
         valid_wk = allowed_q & d_valid[:, :, None]
-        term = (log_mix_q + log_pmf).masked_fill(~valid_wk, -1e9)
-        log_normal = torch.logsumexp(term.reshape(B, 36), dim=1)
+        term = (log_mix_q + log_pmf).masked_fill(~valid_wk, -torch.inf)
+        supported = valid_wk.flatten(1).any(1)
+        safe_term = torch.where(supported[:, None, None], term, 0.0)
+        log_normal = torch.logsumexp(safe_term.flatten(1), dim=1)
         normal_nll = -(log_p_cls[:, 0] + log_normal)
-
+        normal_nll = normal_nll.masked_fill(~supported, torch.inf)
+        # Invalid training records surface as infinite loss; valid moon-only rows
+        # bypass the normal branch and have finite gradients.
         return torch.where(is_moon, moon_nll, normal_nll)
diff --git a/ml/gpu_train.py b/ml/gpu_train.py
--- a/ml/gpu_train.py
+++ b/ml/gpu_train.py
@@ -5,7 +5,7 @@
 or single Modal H100):
 1. PerfectDou Perfect Information Distillation (PID): Asymmetric Oracle Critic seeing all 4 hands
    produces ultra-low-variance GAE advantages for the imperfect-info deployable PlayNet actor.
-2. DeepNash Regularized Nash Dynamics (R-NaD) + League Pool: Moving EMA reference policy KL
+2. KL-regularized PPO + league pool: sampled own-action costs under a moving EMA
    reward regularization + historical/heuristic opponent league prevents cyclic moon drift.
 3. Suphx Global Reward Prediction via Exact 4D Kuhn-Simplex PlayOK75 Utility LUT on GPU.
 4. Distributional 149-dim Factored Outcome Value NLL (Rebstock & Buro 2024 + IronHeart v5).
@@ -22,6 +22,7 @@
 import argparse
 import copy
 import json
+from functools import lru_cache
 import math
 import os
 import sys
@@ -39,6 +40,7 @@
 from gpu_env import (  # noqa: E402
     QS_INDEX,
     _EnvTables,
+    _play_tactical_features_gpu,
     apply_passes_gpu,
     deal_hands_gpu,
     encode_oracle_state_gpu,
@@ -56,6 +58,7 @@
     PassNetGPU,
     PlayNetGPU,
     ValueLossGPU,
+    fake_quant_weight,
 )
 from gpu_utility import GPUUtilityTable  # noqa: E402
 
@@ -85,10 +88,12 @@
     league_self_frac: float = 0.65
     league_hist_frac: float = 0.20
     # remaining (0.15) is GPU anti-moon heuristic exploiter
+    belief_dp_rows: int = 64      # uniform subset of each shuffled first-epoch minibatch
     pass_every: int = 5
     pass_deals: int = 256
     pass_candidates: int = 16
-    pass_temp: float = 0.025
+    pass_temp: float = 0.025     # temperature for optional soft-ranking ablation
+    pass_rank_weight: float = 0.0
     eval_every: int = 25
     eval_games: int = 1024
     qat_frac: float = 0.10       # final 10% of iters enable QAT fake-quant
@@ -122,17 +127,34 @@
             tp.lerp_(sp, tau)
 
 
-def _sample_categorical_logits(logits: torch.Tensor, legal_mask: torch.Tensor, temp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
-    """Sample legal action + return `(action [B], log_prob [B])` in float32."""
+def _legal_log_probs(logits, legal_mask, temp):
     scaled = logits.float() / max(1e-4, float(temp))
-    masked = scaled.masked_fill(~legal_mask, -1e9)
-    log_probs = F.log_softmax(masked, dim=1)
-    probs = log_probs.exp()
-    # Guard numerical underflow on single-legal-move rows
-    probs = probs.clamp_min(0.0)
-    action = torch.multinomial(probs, num_samples=1).squeeze(1)
-    act_logp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
-    return action, act_logp
+    return F.log_softmax(scaled.masked_fill(~legal_mask, -1e9), dim=1)
+
+
+def _sample_categorical_logits(logits, legal_mask, temp=1.0):
+    logp = _legal_log_probs(logits, legal_mask, temp)
+    # Exponential race in log space. No GPU-to-host validation of probabilities.
+    action = (logp - torch.empty_like(logp).exponential_().log()).argmax(1)
+    return action, logp.gather(1, action[:, None]).squeeze(1)
+
+
+@lru_cache(maxsize=None)
+def _compile_static(fn):
+    return torch.compile(fn, dynamic=False)
+
+
+def _pack_tactical(tactical, tb):
+    # All channels except rank are binary. The rank channel is reconstructed.
+    bits = (tactical != 0).reshape(-1, 52, 3, 8).to(torch.uint8)
+    return (bits << tb.byte_shifts).sum(-1, dtype=torch.uint8)
+
+
+def _unpack_tactical(packed, legal, tb):
+    bits = ((packed.unsqueeze(-1) >> tb.byte_shifts) & 1).reshape(-1, 52, 24)
+    tactical = bits.float()
+    tactical[:, :, 8] = tb.rank_norm * legal
+    return tactical
 
 
 @torch.no_grad()
@@ -158,7 +180,7 @@
             pre_hands, seat, pass_dir, match_scores, target_score=target_score, rules_id=rules_id
         )
         with ctx:
-            scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir).float()  # [B, 286]
+            scores = pass_net(hand_52, glob_54, hc13, pass_dir).float()  # [B, 286]
         if explore_eps > 0.0:
             # Gumbel noise on explore_eps fraction of deals for pass diversity
             gumbel = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-6, 1.0 - 1e-6)))
@@ -185,6 +207,9 @@
 ) -> dict[str, torch.Tensor]:
     """Run `cfg.batch_games` full 52-card Hearts hands on GPU and compute R-NaD + PID GAE targets."""
     B = cfg.batch_games
+    fast_cuda = cfg.compile_models and device.type == "cuda"
+    tactical_fn = _compile_static(_play_tactical_features_gpu) if fast_cuda else None
+    pack = _compile_static(_pack_tactical) if fast_cuda else _pack_tactical
     tb = _EnvTables.get(device)
 
     pre_hands, pass_dir, match_scores = deal_hands_gpu(
@@ -203,23 +228,21 @@
     # 0 = all 4 seats learner (self-play)
     # 1 = 1 learner seat vs 3 historical EMA seats
     # 2 = 1 learner seat vs 3 GPU heuristic seats
-    u_league = torch.rand(B, device=device)
-    game_mode = torch.where(
-        u_league < cfg.league_self_frac,
-        torch.zeros(B, device=device, dtype=torch.long),
-        torch.where(
-            u_league < cfg.league_self_frac + cfg.league_hist_frac,
-            torch.ones(B, device=device, dtype=torch.long),
-            torch.full((B,), 2, device=device, dtype=torch.long),
-        ),
-    )
+    # The deals are IID. Stratify mode counts so historical rows form a static slice.
+    if (cfg.league_self_frac < 0 or cfg.league_hist_frac < 0
+            or cfg.league_self_frac + cfg.league_hist_frac > 1):
+        raise ValueError("Invalid league mixture")
+    n_self = round(B * cfg.league_self_frac)
+    hist_end = round(B * (cfg.league_self_frac + cfg.league_hist_frac))
+    all_self = torch.arange(B, device=device) < n_self
+    hist_rows = slice(n_self, hist_end)
+    heur_rows = slice(hist_end, B)
     learner_seat = torch.randint(0, 4, (B,), device=device, dtype=torch.long)
 
     # Compact GPU trajectory buffers [52, B, ...]
     buf_dense = torch.empty((52, B, 208), device=device, dtype=torch.uint8)
     buf_sparse = torch.empty((52, B, 106), device=device, dtype=torch.int16)
-    buf_tactical = torch.empty((52, B, 52, 24), device=device, dtype=torch.float16)
-    buf_legal = torch.empty((52, B, 52), device=device, dtype=torch.bool)
+    buf_tactical = torch.empty((52, B, 52, 3), device=device, dtype=torch.uint8)
     buf_oracle_x = torch.empty((52, B, 360), device=device, dtype=torch.float16)
     buf_action = torch.empty((52, B), device=device, dtype=torch.long)
     buf_actor = torch.empty((52, B), device=device, dtype=torch.long)
@@ -249,7 +272,7 @@
     for step in range(52):
         actor = state.current_actor
         legal = legal_mask_gpu(state)
-        dense_208, sparse_106, tactical_24, _ = encode_play_obs_gpu(state, legal_mask=legal)
+        dense_208, sparse_106, tactical_24, _ = encode_play_obs_gpu(state, legal_mask=legal, tactical_fn=tactical_fn)
         oracle_x = encode_oracle_state_gpu(state)
         octx = outcome_context_gpu(state)
 
@@ -266,34 +289,35 @@
         dom_val = torch.where(is_dom, ((cs - 208) % 7) + 1, torch.zeros_like(cs)).to(torch.uint8)
 
         with ac_ctx:
-            pol_cur, _ = play_net.forward_gpu(dense_208, sparse_106, tactical_24)
-            pol_reg, _ = reg_net.forward_gpu(dense_208, sparse_106, tactical_24)
-            pol_hist, _ = hist_net.forward_gpu(dense_208, sparse_106, tactical_24)
-            v_all4 = oracle_net(oracle_x).float()  # [B, 4], index 0 is acting seat
+            pol_cur = play_net(dense_208, sparse_106, tactical_24, policy_only=True)
+            pol_reg = reg_net(dense_208, sparse_106, tactical_24, policy_only=True)
+            if hist_end > n_self:
+                pol_hist = hist_net(dense_208[hist_rows], sparse_106[hist_rows],
+                                    tactical_24[hist_rows], policy_only=True)
 
         act_cur, logp_cur = _sample_categorical_logits(pol_cur, legal, temp=cfg.explore_temp)
-        act_hist, _ = _sample_categorical_logits(pol_hist, legal, temp=1.0)
-        act_heur = heuristic_play_gpu(state, legal)
-
         # Reference policy log-prob of the learner's chosen action (exact R-NaD ratio)
-        log_pi_reg_all = F.log_softmax(pol_reg.float().masked_fill(~legal, -1e9), dim=1)
+        log_pi_reg_all = _legal_log_probs(pol_reg, legal, cfg.explore_temp)
         logp_reg = log_pi_reg_all.gather(1, act_cur.unsqueeze(1)).squeeze(1)
 
-        is_learner = (game_mode == 0) | (actor == learner_seat)
-        use_hist = (~is_learner) & (game_mode == 1)
-        action = torch.where(is_learner, act_cur, torch.where(use_hist, act_hist, act_heur))
+        is_learner = all_self | (actor == learner_seat)
+        action = act_cur.clone()
+        if hist_end > n_self:
+            hist_action, _ = _sample_categorical_logits(pol_hist, legal[hist_rows])
+            action[hist_rows] = torch.where(is_learner[hist_rows], act_cur[hist_rows], hist_action)
+        if B > hist_end:
+            heur_action = heuristic_play_gpu(state.batch_view(heur_rows), legal[heur_rows])
+            action[heur_rows] = torch.where(is_learner[heur_rows], act_cur[heur_rows], heur_action)
 
         buf_dense[step] = dense_208.to(torch.uint8)
         buf_sparse[step] = sparse_106.to(torch.int16)
-        buf_tactical[step] = tactical_24.to(torch.float16)
-        buf_legal[step] = legal
+        buf_tactical[step] = pack(tactical_24, tb)
         buf_oracle_x[step] = oracle_x.to(torch.float16)
         buf_action[step] = action
         buf_actor[step] = actor
         buf_is_learner[step] = is_learner
         buf_logp_old[step] = logp_cur
         buf_logp_reg[step] = logp_reg
-        buf_v_oracle[step] = v_all4[:, 0]
 
         buf_ctx_h[step] = octx["h"].to(torch.uint8)
         buf_ctx_th[step] = octx["table_hearts"].to(torch.uint8)
@@ -305,78 +329,71 @@
 
         step_gpu(state, action)
 
+    flat_oracle = buf_oracle_x.flatten(0, 1)
+    flat_value = buf_v_oracle.view(-1)
+    with ac_ctx:
+        for start in range(0, len(flat_oracle), cfg.minibatch_size):
+            part = flat_oracle[start:start + cfg.minibatch_size]
+            flat_value[start:start + len(part)] = oracle_net(part.float())[:, 0].float()
+
     # Exact terminal PlayOK75 / CardGames100 utilities [B, 4]
     u_end = util_table.u01_hand_outcome(
         state.match_scores, state.hand_points, target_score=cfg.target_score, rules_id=cfg.rules_id
     )  # [B, 4] float32 in [0, 1]
 
-    # Exact per-seat 13-trick GAE with R-NaD reward regularization & PerfectDou Oracle Critic!
+    # Per-seat 13-trick GAE with own-action KL costs and a privileged critic.
     # Re-index [52, B] into [13, 4, B] per trick and per absolute seat (each seat acts once/trick).
     buf_adv = torch.zeros((52, B), device=device, dtype=torch.float32)
-    buf_ret = torch.zeros((52, B), device=device, dtype=torch.float32)
-    buf_u_rel = torch.empty((52, B, 4), device=device, dtype=torch.float32)
-    buf_hearts_rel = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
-    buf_pts_rel = torch.empty((52, B, 4), device=device, dtype=torch.uint8)
-    buf_queen_rel = torch.empty((52, B), device=device, dtype=torch.long)
-
     # Gather step index (0..51) for each (trick k=0..12, abs seat s=0..3)
     # Within trick k, the 4 steps are [4k, 4k+1, 4k+2, 4k+3], each with a unique actor in 0..3.
-    step_of_seat = torch.empty((13, 4, B), device=device, dtype=torch.long)
-    for k in range(13):
-        t0 = 4 * k
-        actors_k = buf_actor[t0 : t0 + 4]  # [4, B]
-        for pos in range(4):
-            s = actors_k[pos]  # [B]
-            step_of_seat[k, s, b_idx] = t0 + pos
+    step_by_pos = torch.arange(52, device=device).view(13, 4, 1).expand(13, 4, B)
+    step_of_seat = torch.empty_like(step_by_pos, memory_format=torch.contiguous_format)
+    step_of_seat.scatter_(1, buf_actor.view(13, 4, B), step_by_pos)
+    cost = torch.where(buf_is_learner, -cfg.rnad_eta * (buf_logp_old - buf_logp_reg), 0.0)
+    # Each row is relative to the current actor. Include all future learner
+    # costs for each seat, including the current action, once.
+    reward_abs = cost.new_zeros(52, B, 4)
+    reward_abs.scatter_(2, buf_actor.unsqueeze(-1), cost.unsqueeze(-1))
+    mc_abs = u_end.unsqueeze(0) + reward_abs.flip((0,)).cumsum(0).flip((0,))
+    abs_of_rel = (buf_actor[:, :, None] + tb.arange4) & 3
+    oracle_target = mc_abs.gather(2, abs_of_rel)
 
     # Run 13-step backward GAE vectorized over (4, B) simultaneously!
     gae = torch.zeros((4, B), device=device, dtype=torch.float32)
-    next_v = u_end.t().contiguous()  # [4, B] exact terminal utility!
+    next_v = u_end.T  # final transition includes terminal utility exactly once
     for k in range(12, -1, -1):
         st_k = step_of_seat[k]  # [4, B]
         # Gather scalar values from [52, B] using st_k [4, B]
         b_grid = b_idx[None, :].expand(4, B)
         v_k = buf_v_oracle[st_k, b_grid]
-        kl_k = buf_logp_old[st_k, b_grid] - buf_logp_reg[st_k, b_grid]
-        r_k = -cfg.rnad_eta * kl_k
-        if k == 12:
-            # Terminal utility is delivered on the final trick (next_v already holds u_end, v_next=0)
-            delta = (u_end.t() + r_k) - v_k
-        else:
-            delta = r_k + next_v - v_k
+        delta = cost[st_k, b_grid] + next_v - v_k
         gae = delta + cfg.gae_lambda * gae
-        ret_k = gae + v_k
         buf_adv[st_k, b_grid] = gae
-        buf_ret[st_k, b_grid] = ret_k
         next_v = v_k
 
     # Relative-seat terminal labels for ValueHead (149-dim), OracleCritic (4-seat), & KataGo aux heads
     final_hearts = state.hearts_taken  # [B, 4]
     final_pts = state.hand_points      # [B, 4]
     final_queen = state.queen_captor.clamp(0, 3)  # [B]
-    for step in range(52):
-        actor = buf_actor[step]
-        abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
-        buf_u_rel[step] = u_end.gather(1, abs_of_rel)
-        buf_hearts_rel[step] = final_hearts.gather(1, abs_of_rel).to(torch.uint8)
-        buf_pts_rel[step] = final_pts.gather(1, abs_of_rel).to(torch.uint8)
-        buf_queen_rel[step] = (final_queen - actor) & 3
-
-    # Diagnostics
-    moon_rate = (final_pts == 26).any(dim=1).float().mean().item()
-    learner_u = (u_end.mean(dim=1)).mean().item()
+    buf_hearts_rel = final_hearts.expand(52, -1, -1).gather(2, abs_of_rel).to(torch.uint8)
+    buf_pts_rel = final_pts.expand(52, -1, -1).gather(2, abs_of_rel).to(torch.uint8)
+    buf_queen_rel = (final_queen - buf_actor) & 3
+
+    # Keep diagnostics on device until the iteration logging boundary.
+    moon_rate = (final_pts == 26).any(dim=1).float().mean()
+    buf_u_raw_actor = u_end.gather(1, buf_actor.T).T
+    learner_u = (buf_u_raw_actor * buf_is_learner).sum() / buf_is_learner.sum().clamp_min(1)
 
     return {
         "dense": buf_dense.reshape(-1, 208),
         "sparse": buf_sparse.reshape(-1, 106),
-        "tactical": buf_tactical.reshape(-1, 52, 24),
-        "legal": buf_legal.reshape(-1, 52),
+        "tactical": buf_tactical.reshape(-1, 52, 3),
         "oracle_x": buf_oracle_x.reshape(-1, 360),
         "action": buf_action.reshape(-1),
         "is_learner": buf_is_learner.reshape(-1),
         "logp_old": buf_logp_old.reshape(-1),
         "adv": buf_adv.reshape(-1),
-        "u_rel": buf_u_rel.reshape(-1, 4),
+        "oracle_target": oracle_target.reshape(-1, 4),
         "ctx_h": buf_ctx_h.reshape(-1, 4),
         "ctx_th": buf_ctx_th.reshape(-1),
         "ctx_cw": buf_ctx_cw.reshape(-1, 4),
@@ -418,6 +435,33 @@
     return (nll * w_free).sum() / w_free.sum().clamp_min(1.0)
 
 
+def exact_belief_loss(logits, owner, domain, capacities):
+    """Mean conditional board NLL. Each hand has at most 13 cards per seat."""
+    x = logits.float().reshape(-1, 52, 3)
+    grid = torch.arange(14, device=x.device)
+    i, j = grid[:, None], grid[None, :]
+    caps = capacities.long()
+    unseen = owner >= 0
+    prefix = unseen.long().cumsum(1)
+    allowed = (domain.long().unsqueeze(2) & (1 << grid[:3])) != 0
+    edge = torch.stack(torch.broadcast_tensors(i > 0, j > 0, i + j >= 0), -1)
+    limit = (i <= caps[:, 0, None, None]) & (j <= caps[:, 1, None, None])
+    f = x.new_full((len(x), 14, 14), -torch.inf)
+    f[:, 0, 0] = 0
+    for c in range(52):
+        prev = torch.stack((F.pad(f, (0, 0, 1, 0))[:, :-1],
+                            F.pad(f, (1, 0, 0, 0))[:, :, :-1], f), -1)
+        z = (prev + x[:, c, None, None, :]).masked_fill(
+            ~(edge & allowed[:, c, None, None, :]), -torch.inf)
+        k = prefix[:, c, None, None] - i - j
+        live = limit & (k >= 0) & (k <= caps[:, 2, None, None]) & torch.isfinite(z).any(-1)
+        nxt = torch.logsumexp(torch.where(live.unsqueeze(-1), z, 0.0), -1)
+        f = torch.where(unseen[:, c, None, None], nxt.masked_fill(~live, -torch.inf), f)
+    log_z = f[torch.arange(len(x), device=x.device), caps[:, 0], caps[:, 1]]
+    truth = x.gather(2, owner.long().clamp_min(0).unsqueeze(2)).squeeze(2)
+    return (log_z - (truth * unseen).sum(1)).mean()
+
+
 def train_play_and_belief_step(
     play_net: PlayNetGPU,
     oracle_net: OracleCriticGPU,
@@ -431,19 +475,24 @@
     device: torch.device,
     amp_dtype=None,
 ) -> dict[str, float]:
-    """Run PPO-RNaD + Factored Value + KataGo Aux + Oracle Critic + BeliefNet updates on GPU."""
+    """Update the PPO actor, factored outcomes, regularized critic and board belief."""
+    fast_cuda = cfg.compile_models and device.type == "cuda"
+    unpack = _compile_static(_unpack_tactical) if fast_cuda else _unpack_tactical
     N = rollout["action"].shape[0]
     mb = min(cfg.minibatch_size, N)
 
     # Normalize advantages across learner transitions only
     is_lrn_all = rollout["is_learner"]
     adv_all = rollout["adv"]
-    lrn_adv = adv_all[is_lrn_all]
-    adv_mean = lrn_adv.mean()
-    adv_std = lrn_adv.std().clamp_min(1e-5)
+    weight = is_lrn_all.float()
+    count = weight.sum().clamp_min(1)
+    adv_mean = (weight * adv_all).sum() / count
+    adv_std = ((weight * (adv_all - adv_mean).square()).sum() / count).sqrt().clamp_min(1e-5)
     adv_norm = (adv_all - adv_mean) / adv_std
 
-    stats = {"pol": 0.0, "val": 0.0, "aux": 0.0, "ent": 0.0, "orc": 0.0, "bel": 0.0, "steps": 0}
+    stats = torch.zeros(6, device=device)
+    steps = 0
+    belief_steps = 0
     ac_ctx_fn = (
         (lambda: torch.amp.autocast(device_type=device.type, dtype=amp_dtype))
         if amp_dtype is not None
@@ -456,14 +505,14 @@
             idx = perm[start : start + mb]
             dense = rollout["dense"][idx].float()
             sparse = rollout["sparse"][idx].long()
-            tactical = rollout["tactical"][idx].float()
-            legal = rollout["legal"][idx]
+            legal = dense[:, 156:].bool()
+            tactical = unpack(rollout["tactical"][idx], legal, _EnvTables.get(device))
             oracle_x = rollout["oracle_x"][idx].float()
             action = rollout["action"][idx]
             is_lrn = is_lrn_all[idx].float()
             logp_old = rollout["logp_old"][idx]
             adv = adv_norm[idx]
-            u_rel = rollout["u_rel"][idx]
+            oracle_target = rollout["oracle_target"][idx]
             hearts_rel = rollout["hearts_rel"][idx].float()
             pts_rel = rollout["pts_rel"][idx].float()
             queen_rel = rollout["queen_rel"][idx]
@@ -473,10 +522,9 @@
             # ---- 1. PlayNet (PPO-RNaD + 149-dim Value NLL + KataGo Aux) ----
             opt_play.zero_grad(set_to_none=True)
             with ac_ctx_fn():
-                pol_logits, val_logits, aux = play_net.forward_gpu(dense, sparse, tactical, return_aux=True)
-
-            pol_f = pol_logits.float().masked_fill(~legal, -1e9)
-            log_probs = F.log_softmax(pol_f, dim=1)
+                pol_logits, val_logits, aux = play_net(dense, sparse, tactical, return_aux=True)
+
+            log_probs = _legal_log_probs(pol_logits, legal, cfg.explore_temp)
             probs = log_probs.exp()
             logp_new = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
 
@@ -521,33 +569,35 @@
             opt_oracle.zero_grad(set_to_none=True)
             with ac_ctx_fn():
                 v_pred = oracle_net(oracle_x)
-            orc_loss = F.smooth_l1_loss(v_pred.float(), u_rel)
+            orc_loss = F.mse_loss(v_pred.float(), oracle_target)
             orc_loss.backward()
             nn.utils.clip_grad_norm_(oracle_net.parameters(), 1.0)
             opt_oracle.step()
 
             # ---- 3. Live In-Distribution BeliefNet (train on epoch 0 only to match 1x pass) ----
-            bel_loss_val = 0.0
-            if _epoch == 0:
+            bel_loss_val = stats.new_zeros(())
+            if _epoch == 0 and cfg.belief_dp_rows > 0:
                 opt_belief.zero_grad(set_to_none=True)
                 with ac_ctx_fn():
-                    bel_logits = belief_net.forward_gpu(dense, sparse)
-                bel_loss = belief_constrained_loss_gpu(bel_logits, owner, dom_mask)
+                    rows = slice(0, min(cfg.belief_dp_rows, len(idx)))
+                    bel_logits = belief_net(dense[rows], sparse[rows])
+                # Global features 31..33 are public hand sizes of relative seats 1..3.
+                base = _EnvTables.get(device).global_base_offsets[31:34]
+                caps = sparse[rows, 52 + 31:52 + 34] - base
+                bel_loss = exact_belief_loss(bel_logits, owner[rows], dom_mask[rows], caps)
                 bel_loss.backward()
                 nn.utils.clip_grad_norm_(belief_net.parameters(), 1.0)
                 opt_belief.step()
-                bel_loss_val = bel_loss.item()
-
-            stats["pol"] += pol_loss.item()
-            stats["val"] += val_loss.item()
-            stats["aux"] += aux_loss.item()
-            stats["ent"] += entropy.item()
-            stats["orc"] += orc_loss.item()
-            stats["bel"] += bel_loss_val
-            stats["steps"] += 1
-
-    n_st = max(1, stats["steps"])
-    return {k: v / n_st for k, v in stats.items() if k != "steps"}
+                bel_loss_val = bel_loss.detach()
+                belief_steps += 1
+
+            metrics = (pol_loss, val_loss, aux_loss, entropy, orc_loss, bel_loss_val)
+            stats += torch.stack([v.detach() for v in metrics])
+            steps += 1
+
+    stats[:5] /= max(1, steps)
+    stats[5] /= max(1, belief_steps)
+    return dict(zip(("pol", "val", "aux", "ent", "orc", "bel"), stats.tolist()))
 
 
 def train_pass_dmc_step(
@@ -565,10 +615,12 @@
     1. Generate `K = cfg.pass_candidates` distinct candidate pass triples for seat 0
        (top-K/2 from current PassNet + Gumbel/random exploration triples).
     2. Roll out ALL `P * K` deals in parallel on GPU with current `PlayNet`!
-    3. Supervise `PassNet` on the exact realized PlayOK75 utilities via Softmax KL + MSE.
+    3. Fit sampled utility and within-deal utility differences by squared error.
     """
     P = cfg.pass_deals
     K = cfg.pass_candidates
+    if not 1 <= K <= 286 or P <= 0:
+        raise ValueError("Pass DMC needs positive deals and 1..286 candidates")
     tb = _EnvTables.get(device)
 
     pass_dir = torch.randint(0, 3, (P,), device=device, dtype=torch.long)  # non-Hold only
@@ -588,7 +640,7 @@
 
     with torch.no_grad():
         with ac_ctx:
-            pred_scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir).float()  # [P, 286]
+            pred_scores = pass_net(hand_52, glob_54, hc13, pass_dir).float()  # [P, 286]
 
         # Select K candidate triples per deal: top K//2 + random K - K//2 (deduplicated via score perturbation)
         k_top = K // 2
@@ -625,11 +677,17 @@
         )
         for _step in range(52):
             legal = legal_mask_gpu(state)
+            if _step == 0 or _step >= 48:
+                step_gpu(state, legal.long().argmax(1))
+                continue
             d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal)
             with ac_ctx:
-                pol, _ = play_net.forward_gpu(d208, s106, tac24)
+                pol = play_net(d208, s106, tac24, policy_only=True)
             # Low-temperature strong playouts for low-variance pass evaluation
-            act, _ = _sample_categorical_logits(pol, legal, temp=0.35)
+            lp = _legal_log_probs(pol, legal, temp=0.35).view(P, K, 52)
+            # Common random numbers across K counterfactuals, independent across deals/plies.
+            noise = torch.empty((P, 1, 52), device=device).exponential_().log()
+            act = (lp - noise).argmax(2).reshape(PK)
             step_gpu(state, act)
 
         u_end = util_table.u01_hand_outcome(
@@ -645,20 +703,34 @@
         else torch.enable_grad()
     )
     with ctx_train:
-        all_scores = pass_net.forward_gpu(hand_52, glob_54, hc13, pass_dir)  # [P, 286]
+        all_scores = pass_net(hand_52, glob_54, hc13, pass_dir)  # [P, 286]
     cand_logits = all_scores.float().gather(1, cand_tri)  # [P, K]
 
-    # Softmax KL ranking loss (temperature = cfg.pass_temp = 0.025) + utility regression
-    target_probs = F.softmax(cand_u / cfg.pass_temp, dim=1)
-    log_pred = F.log_softmax(cand_logits / cfg.pass_temp, dim=1)
-    kl_loss = -(target_probs * log_pred).sum(dim=1).mean()
-    # Center-aligned Huber regression keeps PassNet score scale calibrated to u01!
-    reg_loss = F.smooth_l1_loss(cand_logits - cand_logits.mean(dim=1, keepdim=True), cand_u - cand_u.mean(dim=1, keepdim=True))
-    loss = kl_loss + 2.0 * reg_loss
+    # Squared error identifies conditional mean utility, including its absolute level.
+    err = cand_logits - cand_u
+    within = err - err.mean(dim=1, keepdim=True)
+    loss = err.square().mean() + within.square().mean()
+    if cfg.pass_rank_weight:
+        tau = cfg.pass_temp
+        if tau <= 0:
+            raise ValueError("Pass ranking temperature must be positive")
+        target = (cand_u / tau).softmax(1)
+        loss -= cfg.pass_rank_weight * (target * (cand_logits / tau).log_softmax(1)).sum(1).mean()
     loss.backward()
     nn.utils.clip_grad_norm_(pass_net.parameters(), 1.0)
     opt_pass.step()
     return float(loss.item())
+
+
+@torch.no_grad()
+def _int8_eval_copy(net):
+    frozen = copy.deepcopy(net).eval().requires_grad_(False)
+    for layer in frozen.modules():
+        if isinstance(layer, (nn.Linear, nn.Embedding)):
+            layer.weight.copy_(fake_quant_weight(layer.weight, isinstance(layer, nn.Linear)))
+    frozen.qat = False  # weights have already been rounded
+    frozen.quantize_eval_activations = True
+    return frozen
 
 
 @torch.no_grad()
@@ -691,33 +763,36 @@
         else torch.no_grad()
     )
 
+    p_cand = choose_passes_net(
+        cand_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
+    )
+    if opp_pass is None:
+        p_opp = heuristic_pass_gpu(pre_hands, pass_dir)
+    else:
+        p_opp = choose_passes_net(
+            opp_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
+        )
+
     def run_half(cand_is_seat0: bool):
-        p_cand = choose_passes_net(
-            cand_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
-        )
-        if opp_pass is not None:
-            p_opp = choose_passes_net(
-                opp_pass, pre_hands, pass_dir, match_scores, target_score, rules_id, explore_eps=0.0, amp_dtype=amp_dtype
-            )
-        else:
-            p_opp = heuristic_pass_gpu(pre_hands, pass_dir)
-
         passes = p_opp.clone() if cand_is_seat0 else p_cand.clone()
         passes[:, 0, :] = p_cand[:, 0, :] if cand_is_seat0 else p_opp[:, 0, :]
 
         state = apply_passes_gpu(
             pre_hands, pass_dir, passes, match_scores, rules_id=rules_id, target_score=target_score
         )
-        for _ in range(52):
+        for ply in range(52):
             actor = state.current_actor
             legal = legal_mask_gpu(state)
+            if ply == 0 or ply >= 48:
+                step_gpu(state, legal.long().argmax(1))
+                continue
             d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal)
             with ac_ctx:
-                pol_c, _ = cand_play.forward_gpu(d208, s106, tac24)
+                pol_c = cand_play(d208, s106, tac24, policy_only=True)
             act_c = pol_c.float().masked_fill(~legal, -1e9).argmax(dim=1)
             if opp_play is not None:
                 with ac_ctx:
-                    pol_o, _ = opp_play.forward_gpu(d208, s106, tac24)
+                    pol_o = opp_play(d208, s106, tac24, policy_only=True)
                 act_o = pol_o.float().masked_fill(~legal, -1e9).argmax(dim=1)
             else:
                 act_o = heuristic_play_gpu(state, legal)
@@ -728,12 +803,14 @@
         qs_seat0 = (state.queen_captor == 0).float().mean().item()
         moon_shot0 = (state.hand_points[:, 0] == 26).float().mean().item()
         moon_suffer0 = (state.hand_points[:, 1:] == 26).any(dim=1).float().mean().item()
-        return u[:, 0].mean().item(), qs_seat0, moon_shot0, moon_suffer0
+        return u[:, 0], qs_seat0, moon_shot0, moon_suffer0
 
     u_c0, qs_c, mshot_c, msuf_c = run_half(True)
     u_o0, qs_o, mshot_o, msuf_o = run_half(False)
     # Duplicate net utility advantage in u01 (0.50 = equal!)
-    delta_u = u_c0 - u_o0
+    paired = u_c0 - u_o0
+    u_c0, u_o0, delta_u = torch.stack((u_c0.mean(), u_o0.mean(), paired.mean())).tolist()
+    paired_se = (paired.std() / math.sqrt(n_games)).item() if n_games > 1 else None
     # Convert PlayOK pairwise win-share advantage to Elo scale (rough calibration: 1 hand ~ 1/6 match)
     p_win = min(0.99, max(0.01, 0.5 + delta_u))
     elo_hand = 400.0 * math.log10(p_win / (1.0 - p_win))
@@ -741,7 +818,8 @@
         "u_cand": u_c0,
         "u_opp": u_o0,
         "delta_u": delta_u,
-        "elo_hand": elo_hand,
+        "elo_hand": elo_hand,  # historical proxy only
+        "paired_se": paired_se,
         "qs_rate": qs_c,
         "opp_qs_rate": qs_o,
         "moon_shot": mshot_c,
@@ -770,7 +848,7 @@
     return paths
 
 
-def run_training(cfg: TrainConfig, device_str: str = "auto") -> dict:
+def run_training(cfg: TrainConfig, device_str: str = "auto", on_checkpoint=None) -> dict:
     torch.manual_seed(cfg.seed)
     np.random.seed(cfg.seed)
     device = _select_device(device_str)
@@ -812,8 +890,8 @@
             print(f"[gpu_train] warm-started BeliefNet from {wdir / 'belief.ihbn'}", flush=True)
 
     # Frozen baseline copy for duplicate GPU arena tracking + R-NaD reference + historical opponent
-    base_play = copy.deepcopy(play_net).eval()
-    base_pass = copy.deepcopy(pass_net).eval()
+    base_play = _int8_eval_copy(play_net)
+    base_pass = _int8_eval_copy(pass_net)
     reg_net = copy.deepcopy(play_net).eval()
     hist_net = copy.deepcopy(play_net).eval()
     for m in (base_play, base_pass, reg_net, hist_net):
@@ -829,11 +907,18 @@
         play_exec = torch.compile(play_net)
         oracle_exec = torch.compile(oracle_net)
         belief_exec = torch.compile(belief_net)
-
-    opt_play = torch.optim.AdamW(play_net.parameters(), lr=cfg.lr_play, weight_decay=cfg.weight_decay)
-    opt_oracle = torch.optim.AdamW(oracle_net.parameters(), lr=cfg.lr_oracle, weight_decay=cfg.weight_decay)
-    opt_belief = torch.optim.AdamW(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=cfg.weight_decay)
-    opt_pass = torch.optim.AdamW(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=cfg.weight_decay)
+        reg_exec = torch.compile(reg_net)
+        hist_exec = torch.compile(hist_net)
+        value_loss_fn = torch.compile(value_loss_fn)
+    else:
+        hist_exec = hist_net
+        reg_exec = reg_net
+
+    adam_opts = {"fused": True} if device.type == "cuda" else {}
+    opt_play = torch.optim.AdamW(play_net.parameters(), lr=cfg.lr_play, weight_decay=cfg.weight_decay, **adam_opts)
+    opt_oracle = torch.optim.AdamW(oracle_net.parameters(), lr=cfg.lr_oracle, weight_decay=cfg.weight_decay, **adam_opts)
+    opt_belief = torch.optim.AdamW(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=cfg.weight_decay, **adam_opts)
+    opt_pass = torch.optim.AdamW(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=cfg.weight_decay, **adam_opts)
 
     sched_play = torch.optim.lr_scheduler.CosineAnnealingLR(opt_play, T_max=max(1, cfg.iters), eta_min=cfg.lr_play * 0.1)
 
@@ -844,15 +929,18 @@
 
     for it in range(1, cfg.iters + 1):
         t_it = time.time()
-        if it == qat_start and not play_net.qat:
+        time_for_qat = (cfg.max_wall_minutes > 0 and
+                        (time.time() - t_start) >= cfg.max_wall_minutes * 60 * (1 - cfg.qat_frac))
+        if cfg.qat_frac > 0 and (it >= qat_start or time_for_qat) and not play_net.qat:
             play_net.qat = True
             pass_net.qat = True
             belief_net.qat = True
+            reg_net.qat = True
             print(f"[gpu_train] iter {it}: enabling INT8 QAT fake-quantization!", flush=True)
 
         # 1. Self-play rollout on GPU
         rollout = collect_selfplay_rollout(
-            play_exec, reg_net, hist_net, oracle_exec, pass_net, util_table, cfg, device, amp_dtype=amp_dtype
+            play_exec, reg_exec, hist_exec, oracle_exec, pass_net, util_table, cfg, device, amp_dtype=amp_dtype
         )
 
         # 2. PPO-RNaD + 149-dim Value + KataGo Aux + Oracle Critic + BeliefNet updates
@@ -866,6 +954,7 @@
         _ema_update(reg_net, play_net, cfg.rnad_ema_tau)
         if it % 20 == 0:
             hist_net.load_state_dict(play_net.state_dict())
+            hist_net.qat = play_net.qat
 
         # 4. Joint GPU-Batched Pass DMC update
         pass_loss = None
@@ -880,7 +969,7 @@
             "iter": it,
             "dt": round(dt, 3),
             "hands_per_sec": round(hands_per_sec, 1),
-            "moon_rate": round(rollout["moon_rate"], 4),
+            "moon_rate": round(float(rollout["moon_rate"]), 4),
             **{k: round(v, 5) for k, v in losses.items()},
         }
         if pass_loss is not None:
@@ -888,16 +977,19 @@
 
         # 5. Periodic Duplicate GPU Arena Evaluation & Checkpointing
         if it == 1 or it % cfg.eval_every == 0 or it == cfg.iters:
+            eval_play = _int8_eval_copy(play_net)
+            eval_pass = _int8_eval_copy(pass_net)
             ev_base = evaluate_gpu_arena(
-                play_net, pass_net, base_play, base_pass, util_table,
+                eval_play, eval_pass, base_play, base_pass, util_table,
                 n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
-                device=device, amp_dtype=amp_dtype, seed=10000 + it,
+                device=device, amp_dtype=None, seed=10000,
             )
             ev_heur = evaluate_gpu_arena(
-                play_net, pass_net, None, None, util_table,
+                eval_play, eval_pass, None, None, util_table,
                 n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
-                device=device, amp_dtype=amp_dtype, seed=20000 + it,
+                device=device, amp_dtype=None, seed=20000,
             )
+            del eval_play, eval_pass
             rec["vs_base"] = ev_base
             rec["vs_heur"] = ev_heur
             print(
@@ -912,6 +1004,8 @@
                 best_delta_u = ev_base["delta_u"]
                 export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="best")
             export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="latest")
+            if on_checkpoint is not None:
+                on_checkpoint()
         elif it % 5 == 0:
             pstr = f" pass={pass_loss:.4f}" if pass_loss is not None else ""
             print(
@@ -921,7 +1015,11 @@
                 flush=True,
             )
 
+        rec["wall_iter_sec"] = round(time.time() - t_it, 3)
+        rec["end_to_end_hands_per_sec"] = round(cfg.batch_games / max(time.time() - t_it, 1e-6), 1)
+        rec["qat"] = play_net.qat
         history.append(rec)
+        del rollout
         if cfg.max_wall_minutes > 0 and (time.time() - t_start) >= cfg.max_wall_minutes * 60.0:
             print(f"[gpu_train] wall-clock budget ({cfg.max_wall_minutes:.1f}m) reached at iter {it}; stopping cleanly.", flush=True)
             break
diff --git a/ml/gpu_utility.py b/ml/gpu_utility.py
--- a/ml/gpu_utility.py
+++ b/ml/gpu_utility.py
@@ -155,7 +155,7 @@
         # eq_mat[b, i, j] = (s_sorted[b, i] == s_sorted[b, j])
         eq_mat = (s_sorted.unsqueeze(2) == s_sorted.unsqueeze(1)).float()  # [B, 4, 4]
         tie_cnt = eq_mat.sum(dim=2).clamp_min(1.0)  # [B, 4]
-        p_avg = torch.bmm(eq_mat, p.unsqueeze(2)).squeeze(2) / tie_cnt
+        p_avg = (eq_mat * p[:, None, :]).sum(2) / tie_cnt
 
         # Strictly bounded positive tiebreak matching Rust `lookup_utility_with_table`
         diff = (s_sorted - s_sorted[:, 0:1]).float()
@@ -192,22 +192,27 @@
         ms = match_scores.to(torch.int32)
         rp = raw_hand_points.to(torch.int32)
 
-        # Identify moon shooter (exact raw_hand_points == 26)
-        is_26 = rp == 26  # [B, 4]
-        has_moon = is_26.any(dim=1)  # [B]
-        shooter = is_26.long().argmax(dim=1)  # [B] (valid when has_moon)
-
-        # Classic scored points: if moon -> shooter 0, others +26; else raw_hand_points
-        moon_plus_delta = torch.where(is_26, torch.zeros_like(rp), torch.full_like(rp, 26))
-        normal_next = ms + torch.where(has_moon.unsqueeze(1), moon_plus_delta, rp)
+        is_26 = rp == 26
+        if rules_id == 2:
+            # Rust also accepts already-scored [0,26,26,26] in this branch.
+            n26 = is_26.sum(1, keepdim=True)
+            shooter_mask = (is_26 & (n26 == 1)) | ((rp == 0) & (n26 == 3))
+        else:
+            # score_hand uses the first 26 (raw points are the normal input).
+            first = is_26.long().argmax(1, keepdim=True)
+            shooter_mask = torch.zeros_like(is_26).scatter_(1, first, True) & is_26
+        has_moon = shooter_mask.any(1)
+        shooter = shooter_mask.long().argmax(1)
+        plus_delta = torch.where(shooter_mask, 0, 26)
+        normal_next = (ms + torch.where(has_moon.unsqueeze(1), plus_delta, rp)).clamp(-32768, 32767)
         plus_u = self.match_scores_utility(normal_next, target_score, rules_id)
 
         if rules_id != 2:
             return plus_u
 
         # PlayOK75 allows shooter to choose -26 from self instead of +26 to opponents
-        minus_delta = torch.where(is_26, torch.full_like(rp, -26), torch.zeros_like(rp))
-        minus_next = ms + minus_delta
+        minus_delta = torch.where(shooter_mask, -26, 0)
+        minus_next = (ms + minus_delta).clamp(-32768, 32767)
         minus_u = self.match_scores_utility(minus_next, target_score, rules_id)
 
         # Shooter picks whichever maximizes shooter's own continuation utility (ties -> +26)
diff --git a/ml/modal_h100.py b/ml/modal_h100.py
--- a/ml/modal_h100.py
+++ b/ml/modal_h100.py
@@ -26,7 +26,7 @@
         "torch>=2.5.0",
         "numpy>=1.26.0",
     )
-    .add_local_dir(str(REPO_ROOT / "ml"), remote_path="/app/ml", ignore=[".venv", "__pycache__", "data", "checkpoints"])
+    .add_local_dir(str(REPO_ROOT / "ml"), remote_path="/app/ml", ignore=[".venv", "__pycache__", "data", "checkpoints", "opt_reviews"])
     .add_local_file(
         str(REPO_ROOT / "src" / "core" / "utility_table.bin"),
         remote_path="/app/src/core/utility_table.bin",
@@ -107,7 +107,7 @@
         max_wall_minutes=max_wall_minutes,
         seed=seed,
     )
-    summary = gpu_train.run_training(cfg, device_str="cuda")
+    summary = gpu_train.run_training(cfg, device_str="cuda", on_checkpoint=vol.commit)
     vol.commit()
     return {
         "run_name": run_name,
@@ -127,9 +127,21 @@
     warm_start: bool = True,
     max_wall_minutes: float = 40.0,
     seed: int = 42,
+    ppo_epochs: int = 2,
+    pass_every: int = 5,
+    pass_deals: int = 512,
+    pass_candidates: int = 16,
+    eval_every: int = 25,
+    eval_games: int = 2048,
 ):
     res = train_h100.remote(
         run_name=run_name,
+        ppo_epochs=ppo_epochs,
+        pass_every=pass_every,
+        pass_deals=pass_deals,
+        pass_candidates=pass_candidates,
+        eval_every=eval_every,
+        eval_games=eval_games,
         arch=arch,
         iters=iters,
         batch_games=batch_games,
```
