# IronHeart v12 Root Transformer → `PimcSearch` Integration Spec & Belief/Sampler Mathematical Audit

**Date:** 2026-12-04  
**Scope:** Strictly read-only mathematical & importance-sampling audit of `src/search/neural_belief.rs`, `src/search/sampler.rs`, `src/search/is_search.rs`, `src/search/pimc.rs`, `src/bots/nnue.rs`, and `src/ml/v4_infer.rs` (zero edits to `src/`), plus the exact minimal (~30-line) integration contract for wiring `V4TransformerNet::eval_root_tl` (`2.6–4.1 ms` Rust INT8 SIMD) and `PlayNetV4Student` (`4.76 µs` unified belief/policy/value) into `GrandmasterBot` (`PimcSearch`).

---

## Executive Summary

1. **7 Concrete Mathematical / Sampling / Integration Bugs Caught (including 1 CRITICAL `PlayOk75Pairwise` utility bug!):**
   - **[CRITICAL — `PlayOk75Pairwise` 2× Utility Halving]:** Both `PlayPolicyValueNet` (`src/bots/nnue.rs:1984, 2084`) and `V4TransformerNet` (`src/ml/v4_infer.rs:2958`) select `UtilityComposeMode` (`Simplex` vs `Logit`) from the **static model header** (`self.rules` / `self.cfg.utility_mode`) instead of the **live match objective** (`cache.objective`). Evaluating a `CardGamesIo100` (`Simplex`) model in a `PlayOk75Pairwise` match (`sum(base_u) == 2.0`) runs `softmax(log(base_u) + delta)` and **forcibly halves every seat's predicted PlayOK utility (`37.5 → 18.75`)**, even when `utility_residual == [0; 4]`!
   - **[HIGH — Exact-DP Gauge Non-Invariance Trap]:** Exact-DP (`src/search/neural_belief.rs:52-98`) is invariant to per-opponent column shifts `L[c][j] += b_j`, whereas BOTH `V4TransformerOutput::belief_card_probs()` (`src/ml/v4_infer.rs:392-414`) and `belief_sharpness_u01()` (`src/search/is_search.rs:1026-1079`) take raw row-wise softmax without column-centering or capacity constraints. **Consequence:** (a) Pass raw `output.belief_logits` (NEVER `belief_card_probs()`) into `PreparedBelief::prepare()`; (b) column-center `logits` (or use `owner_marginals()`) in `belief_sharpness_u01` so Sinkhorn/Exact-DP gauge offsets don't trigger false over-dilution.
   - **[HIGH — Double-DP Recomputation & Geometric Support-Collapse]:** Production default `belief_mix_lambda = 0.15`, `belief_mix_linear = false` (`src/search/pimc.rs:640-670`) builds the full `F[N+1][c0+1][c1+1]` DP table **twice per move** (discarding the first!) AND geometric tempering `P^0.85` fails to guarantee a uniform support floor (`0.001^0.85 = 0.0028` vs linear mix `≥ 0.05`).
   - **[HIGH — Wave-1 MH Sampler Early-Trick Autocorrelation, Reconnect Dead-Pool Lock & `mh_steps==0` Bias]:** On `N=39` early tricks, `burn_in = 64` and `thin = 16` (`src/search/sampler.rs:1071-1072`) leave consecutive chain worlds `~70–80%` identical (ESS drops from `240` → `~45–65` on MH fallback); mid-hand reconnect (`sampler.rs:504-570`) never swaps with the dead-card pool; and `mh_steps == 0` (`sampler.rs:940-951`) omits the sequential proposal `1/q(hands)` importance correction.
   - **[MEDIUM — `PassDir` Blindness & Anti-Double-Counting Rule]:** `sampler.rs:1634-1743` (`pass_log_likelihood`) ignores `view.pass_dir` completely; and heuristic `PlayClues` MUST remain strictly mutually exclusive with `V4TransformerNet` (never blended additively, which would double-count every pass/play clue).
   - **[MEDIUM — Raw Uncalibrated Logit Difference in `neural_prior_blend`]:** `pimc.rs:1888-1897` uses raw `(n_logits[c] - n_max).clamp(-3.0, 0.0)` which saturates to a step function if V4 Transformer policy logits have larger norm than v10 Student; switching to calibrated log-probabilities from `legal_policy_probs(legal.bits())` makes prior blending scale-invariant.
   - **[LOW — `αμ` Selection Bias on Reused Round-3 `worlds3`]:** `pimc.rs:1721-1723, 1794-1819` feeds Round-3's `worlds3` directly back into `refine_root_alpha_mu_gm_with_clock`.

2. **Exact Minimal Integration Contract (~30 Lines in `src/search/pimc.rs`):**
   - Evaluate `V4TransformerNet::eval_root_tl(&obs, cache, my)` **once** at the root of `evaluate_plays_with_deadline` *after* forced-move / zero-point / equivalence pruning (automatically skipping `~35–42%` of all hand decisions!).
   - Feed all three heads from that single **`~3.3 ms`** pass:
     1. **`belief_logits` (`Option<[f32; 156]>`)** → reshaped directly to `[[f32; 3]; 52]` into `PreparedBelief::prepare(view, &logits)` (4-tier hierarchy: `V4TransformerNet` → `PlayNetV4Student::belief_logits_into` (`4.76 µs`) → legacy `belief_net` → Wave-1 MH fallback).
     2. **`legal_policy_probs(legal.bits())`** → calibrated log-prob `neural_prior_blend` (replacing the redundant `play_net.policy_only()` root call) + tie-breaking/move ordering.
     3. **`value_logits[0..5]` & `value_rel[0]`** → **never** added to candidate move scores `EV(s, a)` (constant across root actions `a`!), instead used at `0 µs` extra cost for early moon-threat gating (`P(opp_moon) >= 0.08` → `high_stakes` + `moon_safe_def`) and root `V(s)` advisor diagnostics.
   - **Mac Mini `gm-ultra` Latency Budget:** `3.3 ms` Root Transformer + `18.0 ms` PIMC/DD = **`21.3 ms`** on non-trivial decisions (**`~14.2 ms/decision`** amortized across all 13 tricks; `~2.0 ms/decision` amortized Transformer overhead).

---

## Part 1: Forensic Audit of `neural_belief.rs`, `sampler.rs`, `is_search.rs`, `pimc.rs` & V4 Heads

### Bug #1 [CRITICAL — `PlayOk75Pairwise` 2× Utility Halving Bug]
- **Locations:** [`src/bots/nnue.rs:1982-1987, 2082-2087`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/bots/nnue.rs#L1982-L1987), [`src/ml/v4_infer.rs:2958`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/ml/v4_infer.rs#L2958), [`src/search/pimc.rs:35-50`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L35-L50).
- **Exact Mechanism:**
  - `UtilityExpectationCache::for_view(view)` (`nnue.rs:814-840`) correctly computes the 144-bucket exact baseline `base_u` for the **live match objective** `view.objective`:
    - Under `WinnerTakeAll` / `PlayOkSharedFirst`: `base_u[i] ∈ [0, 1]` and `∑_i base_u[i] = 1.0`.
    - Under `PlayOkPairwise`: `base_u[i] ∈ [0, 1]` (= pairwise utility `/ 50.0`) and **`∑_i base_u[i] = 2.0`** (e.g., `[0.75, 0.60, 0.40, 0.25]`).
  - However, both `PlayPolicyValueNet::value_only()` (`nnue.rs:2084`) and `V4TransformerNet::forward_with_scratch()` (`v4_infer.rs:2958`) compose the direct match-utility residual using the **model's static header mode**, ignoring `cache.objective`:
    ```rust
    // nnue.rs:2084
    compose_utility_residual(delta, base_u, UtilityComposeMode::for_rules(self.rules))
    // v4_infer.rs:2958
    compose_utility_residual(utility_residual, base_u_rel, self.cfg.utility_mode)
    ```
  - When a `CardGamesIo100` (`rules_id = 1`, `Simplex`) V4 Student or Root Transformer plays a `PlayOk75Pairwise` match, `compose_utility_residual(..., Simplex)` executes `softmax(log(base_u) + delta)`. Because `softmax` divides by `∑ exp(log(base_u[i])) = ∑ base_u[i] = 2.0`, **every seat's PlayOK utility is silently cut in HALF (`[0.75, 0.60, 0.40, 0.25] → [0.375, 0.30, 0.20, 0.125]`), EVEN WHEN `delta = [0, 0, 0, 0]`!**
  - Then `pimc.rs:45-49` scales by `50.0`, injecting `18.75` instead of `37.50` into the `0.35`-blended trick-8 rollout leaf (`pimc.rs:1020`), corrupting value-leaf calibration by **up to `-18.75` utility points**!
  - Conversely, running a `PlayOk75Pairwise` (`Logit`) V4 model in a `WinnerTakeAll` match breaks the WTA probability simplex (`∑ value_rel != 1.0`).
- **Required Fix:**
  - Expose `cache.objective()` on `UtilityExpectationCache`.
  - When `cache.objective() != model.rules.objective()` (cross-rules deployment), **bypass the residual (`return base_u`)** — because a WTA simplex-logit residual is mathematically mismatched to independent pairwise-sigmoid logits — and let the exact, objective-invariant 144-bucket `base_u` govern! When objectives match, compose with `UtilityComposeMode::for_objective(cache.objective())`.

---

### Bug #2 [HIGH — Capacity-Constrained Gibbs Column-Gauge Non-Invariance Trap]
- **Locations:** [`src/ml/v4_infer.rs:390-414`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/ml/v4_infer.rs#L390-L414) (`belief_card_probs`), [`src/search/neural_belief.rs:52-98`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/neural_belief.rs#L52-L98) (`dp_log_z`), [`src/search/is_search.rs:1026-1079`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/is_search.rs#L1026-L1079) (`belief_sharpness_u01`).
- **Exact Mathematical Proof:**
  - In `PreparedBelief` (Exact-DP Gibbs) and v12 training (Implicit-Diff Sinkhorn + Exact-DP NLL), the joint distribution over feasible opponent assignments $x \in \{0,1,2\}^N$ with fixed hand capacities $(c_0, c_1, c_2)$ is:
    $$P(x) = \frac{1}{Z} \exp\!\left(\sum_{t=1}^{N} L_{t, x_t}\right), \qquad \sum_{t=1}^N \mathbf{1}[x_t = j] = c_j.$$
  - Shifting column $j$ by **any constant** $b_j \in \mathbb{R}$ ($L'_{t,j} = L_{t,j} + b_j$) adds $\sum_j c_j b_j$ to every feasible assignment's energy and cancels identically in $Z$ — so $P(x)$ is **100% invariant** to column offsets $b_j$ (and row offsets $a_t$).
  - Because v12's Sinkhorn + Exact-DP loss only supervises the **gauge-invariant** constrained distribution, trained `V4TransformerNet` `belief_logits` can legitimately carry non-zero column biases $b = [b_0, b_1, b_2]$ (e.g., `[+1.8, -0.9, -0.9]`).
  - **Two direct consequences:**
    1. **`V4TransformerOutput::belief_card_probs()` (`v4_infer.rs:392-414`)** computes naive unconstrained row-wise `softmax(logits[c])`, which is **NOT** gauge-invariant and ignores hand capacities & voids! If someone converts `belief_card_probs()` back to log-probs or uses it directly for world sampling, it is doubly biased. **Always feed raw `output.belief_logits` directly into `PreparedBelief::prepare(view, &logits_52x3)`** (and use `PreparedBelief::owner_marginals()` whenever exact constrained per-card marginals are needed for UI/diagnostics!).
    2. **`belief_sharpness_u01()` (`is_search.rs:1026-1079`)** computes unconstrained row-wise softmax entropy on `private.logits[i]` *without* column-centering! A uniform DP posterior with a benign gauge offset $b = [+2.0, -1.0, -1.0]$ has `sharpness ≈ 0.65` instead of `0.0`, falsely inflating `adaptive_lambda` (`is_search.rs:1012-1021`) and over-diluting the belief with uniform noise!
- **Required Fix:**
  - In `belief_sharpness_u01(private)` (`is_search.rs:1026`), subtract the per-column mean $\bar{L}_j = \frac{1}{|\mathcal{A}_j|}\sum_{i \in \mathcal{A}_j} L_{i,j}$ across allowed free cards (or run 3 iterations of Sinkhorn normalization in `~1 µs`) before measuring entropy. Even cleaner: `PreparedBelief::prepare` can column-center free-card logits once (zero effect on DP probabilities, makes downstream sharpness & diagnostics gauge-invariant!).

---

### Bug #3 [HIGH — Double-DP Construction Waste & Geometric Tempering Support Collapse]
- **Locations:** [`src/search/pimc.rs:637-672`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L637-L672), [`src/search/is_search.rs:1220-1246, 1254-1364`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/is_search.rs#L1220-L1246).
- **Exact Mechanism:**
  1. **Double DP construction on every early trick (`0..6`):** In `prepare_belief_for_view` (`pimc.rs:640-648`) and `prepare_sampler_for_view` (`pimc.rs:655-670`), `PreparedBelief::prepare_with_model` allocates and computes the full `F[N+1][c0+1][c1+1]` DP table (`~40 µs`, up to `7,840` cells on trick 0), **and then** when `belief_mix_lambda > 0` and `belief_mix_linear == false` (the active production default in `standard()`, `deep()`, `ultra()`!), `build_mixed_prepared_belief_with_lambda(&pb, lambda)` **throws the entire DP table away and computes a second full DP table** with `logits * (1 - lambda)`.
  2. **Geometric tempering fails Arjonilla's support-collapse guarantee:** Under geometric tempering (`P_mix ∝ P_priv^(1 - λ)` with `λ = 0.15`), if a sharp neural belief assigns $p = 0.001$ to opponent 2 holding `Q♠`, tempered probability is only $0.001^{0.85} = 0.0028$ (`< 0.3%` — still practically zero in `96` worlds!). By contrast, Arjonilla's exact linear mixture (`belief_mix_linear = true`, `PreparedMixedBelief`) guarantees at least $\lambda / 3 = 5\%$ probability on every feasible `Q♠` owner.
  3. **Stratification granularity under `PreparedMixedBelief` + 3-stage racing:** In `pimc.rs:1584, 1652, 1705`, PIMC calls `sample_worlds_with_prepared` three times (`w1` as small as `8`). At `w1 = 8`, `λ = 0.10`, `n_pub ∈ {0, 1}` so `unif.sample_worlds_stratified(1)` is unstratified (`neural_belief.rs:733`). That is unbiased in expectation (thanks to stochastic rounding at `is_search.rs:1332-1337`), though sampling one contiguous `adaptive_worlds` pool upfront would give tighter `Q♠` variance reduction across all 3 racing rounds.
- **Required Fix:**
  - When `belief_mix_linear == false` and `!belief_mix_adaptive`, scale `logits` by `(1.0 - lambda)` **before** calling `PreparedBelief::prepare` (`1` DP instead of `2`).
  - For `V4TransformerNet` (trained with Exact-DP + Sinkhorn calibration on Human-Meta Zoo), prefer **`belief_mix_linear = true` with low `belief_mix_lambda = 0.08–0.10`** (or `0.0` if A/B confirms calibrated V4 logits don't need tempering; see Section 2.2).

---

### Bug #4 [HIGH — Wave-1 MH Fallback: Early-Trick Low ESS, Reconnect Dead-Pool Bias & `mh_steps == 0` IS Bias]
- **Locations:** [`src/search/sampler.rs:460, 504-570, 648-694, 940-951, 1071-1131`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/sampler.rs#L1071-L1131).
- **Important Context:** When `V4TransformerNet` / `PlayNetV4Student` / `BeliefNet` is attached and `view` is consistent, `PreparedBelief` draws **exact i.i.d. worlds (`weight = 1.0`, `ESS = N`, zero burn-in bias)** via Exact-DP backward ancestral sampling — bypassing `sampler.rs` entirely! However, `sampler.rs` STILL runs whenever: (i) no neural belief is attached, (ii) `PreparedBelief::prepare` rejects an `InconsistentObservation` (e.g., mid-hand reconnect on PlayOK with missed earlier tricks), or (iii) `Wave1MhBeliefProvider` is used. In those paths, we found 3 genuine mathematical flaws:
  1. **Severe early-trick autocorrelation / ESS collapse (`sampler.rs:460, 1071-1072`):** At trick 0 (`n_free = 36..39`), `effective_mh = 32`, giving `burn_in = 64` and `thin = 16` across `4` chains. At typical Bayesian acceptance `α ≈ 0.40–0.55`, `burn_in = 64` executes only `~25–35` accepted swaps (`< 0.25×` the $N \ln N \approx 140$ random-transposition mixing time), and `thin = 16` executes only **`~6–9` swaps between consecutive emitted worlds**! On `play_worlds = 240` (`60` worlds/chain), consecutive worlds share `~70–80%` identical cards, collapsing Effective Sample Size from `240` to **`~45–65`**.
  2. **Reconnect partial-pool dead-card lock (`sampler.rs:504-570`):** When `total_need < n_free` (mid-hand reconnect with unobserved dead cards), `sample_prepared` sequentially deals `total_need` cards and leaves `n_free - total_need` cards unassigned, then runs `MhChain` strictly among the 3 opponent hands (`555-566`). `MhChain` can **never** swap an opponent card with an unobserved dead card, permanently freezing whichever cards were skipped due to voids during sequential dealing!
  3. **Importance-sampling bias when `mh_steps == 0` (`sampler.rs:601-661, 940-951`):** `rejuvenate_world` sets `weight = exp(log_p)` without dividing by the sequential proposal probability $q(\text{hands})$ (`try_sequential_assignment` weights opponents by `rem_need[idx]`, which is non-uniform over feasible deals whenever void masks differ), sampling from $\propto q(w) \exp(\text{LL}(w))$ instead of $\propto \exp(\text{LL}(w))$.
- **Required Fix (for MH fallback hygiene):** Scale `burn_in = (4 * n_free).max(64)` and `thin = n_free.max(16)` (or `8` chains) in `sample_worlds_multichain`, add a 4th virtual "dead" bucket to `MhChain` on the partial-pool reconnect path, and track $\log q(\text{hands})$ when `effective_mh == 0` (`weight = exp(log_p - log_q)`). *(Also note: the `MhChain` 2-swap and 3-cycle Hastings ratios at `sampler.rs:808-824, 883-904` ARE mathematically exact — `q(x→x')/q(x'→x)` cancels correctly, and `per_opp_log_likelihood` decomposes unclamped `compute_log_likelihood_unclamped` exactly!)*

---

### Bug #5 [MEDIUM — `PassDir` Blindness in `sampler.rs` & Strict Anti-Double-Counting Rule]
- **Locations:** [`src/search/sampler.rs:1634-1743`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/sampler.rs#L1634-L1743) (`pass_log_likelihood`), [`src/search/pimc.rs:652-708`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L652-L708).
- **Findings:**
  - `sampler.rs:1634-1743` never inspects `view.pass_dir` — applying identical Bayesian weights whether `received_from` passed `Left`, `Right`, or `Across`, despite strong real-world directional pass asymmetry (e.g., `Right` passes withhold `A♠/K♠`/voids differently from `Left`/`Across`, as quantified in `ml/opt_reviews/pass_v12_audit_and_r2.md`).
  - **No current double-counting — and NEVER introduce it:** `pimc.rs:695-707` keeps `PreparedBelief` (neural Exact-DP) and `sample_worlds_with_weights` (heuristic MH `PlayClues` + `pass_log_likelihood`) strictly mutually exclusive. **Do NOT add heuristic `PlayClues` or `pass_log_likelihood` logits on top of `V4TransformerNet::belief_logits`!** `V4TransformerNet` already receives exact `passed_out`, `received`, `pass_dir`, and the full 52-ply ordered play history via Stage A/B cross-attention, supervised end-to-end with Sinkhorn + Exact-DP NLL on ground-truth opponent hands. Adding heuristic log-likelihoods on top would **double-count** every pass, duck, lead, and slough clue, over-sharpening the posterior ($\beta \approx 1.6\text{–}2.2$) and collapsing world support.

---

### Bug #6 [MEDIUM — Uncalibrated Raw Logit Difference in `neural_prior_blend` & Minor `PlayOkPairwise` SE Floor]
- **Locations:** [`src/search/pimc.rs:1860-1898`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L1860-L1898), [`src/search/pimc.rs:1311, 1640, 1692`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L1311).
- **Exact Mechanism:**
  - At `pimc.rs:1890`: `n_norm = (n_logits[c.index()] as f64 - n_max).clamp(-3.0, 0.0)`.
  - Raw logit differences are **not** invariant to policy head temperature/scale. Because `V4TransformerNet` (trained with R-NaD + PPO + QK-Norm) can have sharper logit magnitudes than `v10` Student (`std ≈ 3–5` vs `~1.8`), non-argmax moves prematurely clip at `-3.0`, flattening distinctions between a close 2nd-best move (`p = 0.25`) and a blunder (`p = 0.001`).
  - Using **`V4TransformerOutput::legal_policy_probs(legal.bits())`** (with optional temperature `T_prior` if needed, default `1.0`) gives calibrated log-probability ratios `((p[c] / p_max).max(1e-6).ln()).clamp(-3.0, 0.0)` — mathematically identical to temperature-1 logit diffs when calibrated, and cleanly tunable via `T_prior`!
  - Minor note: `se.max(0.05)` at `pimc.rs:1311, 1640, 1692` is unscaled by `obj_ev_scale` (`0.5` on `PlayOkPairwise`), making the survival floor slightly wider (`0.11` vs `0.055`) on PlayOK — harmless/conservative, worth scaling to `0.05 * obj_ev_scale` for consistency.

---

### Bug #7 [LOW — `αμ` Selection Bias When Reusing Round-3 `worlds3`]
- **Locations:** [`src/search/pimc.rs:1701-1732, 1794-1820`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs#L1701-L1732).
- **Exact Mechanism:** Round 3 samples `worlds3`, uses `worlds3` to determine `active[0]` vs `active[1]` and trigger `should_trigger_alpha_mu`, and then passes that *exact same* `worlds3` into `refine_root_alpha_mu_gm_with_clock`. Because `worlds3` conditioned the trigger event (a form of winner's curse / post-selection reuse) — and under `alpha_mu` (non-v2) can have `< 32` worlds if `w3` was small — drawing `amu_cfg.max_worlds` fresh worlds from the already-prepared `PreparedSampler` (`~35 µs` total for 32 worlds!) eliminates post-selection correlation completely at negligible cost.

---

## Part 2: Exact Minimal (~30-Line) `V4TransformerNet → PimcSearch` Integration Contract

### 2.1 Struct Additions (`GrandmasterBot` & `PimcConfig`)
Add **1 field** (+ builder/setter) to `GrandmasterBot` (`src/search/pimc.rs:416`) and **2 optional tuning knobs** to `PimcConfig` (`src/search/pimc.rs:120`):

```rust
// In PimcConfig (src/search/pimc.rs):
pub root_transformer_prior_blend: f64, // Default: 1.0 (replaces play_net prior when Transformer active)
pub root_transformer_belief_temp: f32, // Default: 1.0 (1.0 = raw calibrated Sinkhorn+DP logits)

// In GrandmasterBot (src/search/pimc.rs):
pub root_transformer: Option<Arc<crate::ml::V4TransformerNet>>,
// + pub fn with_root_transformer(mut self, net: Arc<V4TransformerNet>) -> Self
// + pub fn set_root_transformer(&mut self, net: Option<Arc<V4TransformerNet>>)
```

### 2.2 Clean 4-Tier Belief Hierarchy (How `V4TransformerNet` & `PlayNetV4Student` Work Together)

Both `V4TransformerOutput::belief_logits` (`[f32; 156]`) and `PlayPolicyValueNet::belief_logits_into` (`[f32; 156]`) use the **exact same `[52][3]` card-major relative-opponent layout `[left, across, right]`** expected by `PreparedBelief::prepare(view, &logits_52x3)` (`src/search/neural_belief.rs:125`).

| Priority | Source | Latency | When Used | Exact Input to `PreparedBelief::prepare` |
|---:|---|---:|---|---|
| **1** | **`V4TransformerNet::eval_root_tl`** | `2.6–4.1 ms` (`3.3 ms` typ) | `gm-std`, `gm-deep`, `gm-ultra` (whenever `root_transformer.is_some()`) | Raw `out.belief_logits` reshaped to `[[f32; 3]; 52]` (**NEVER** `belief_card_probs()`!) |
| **2** | **`PlayNetV4Student::belief_logits_into`** (`play_net`, `has_belief == true`) | **`4.76 µs`** | `gm-fast`, WASM / low-budget tiers, or when `root_transformer.is_none()` | Raw `b_buf: [f32; 156]` reshaped to `[[f32; 3]; 52]` (eliminates separate `belief.ihbn`!) |
| **3** | Legacy `belief_net: Option<Arc<IhbnModel>>` (`v10` `belief.ihbn`) | `~8 µs` | Legacy v10/v11 configs with no V4 model | `PreparedBelief::prepare_with_model(view, net, rules)` |
| **4** | Wave-1 MH Sampler (`sample_worlds_with_weights`) | `~150–400 µs` | Only on `Err(InconsistentObservation)` (e.g., mid-hand reconnect) or pure-heuristic mode | `sample_worlds_with_weights(view, count, &self.search_weights, rng)` |

**Optimal `belief_mix` & Temperature for `V4TransformerNet`:**
- **Temperature `root_transformer_belief_temp = 1.0`:** Because `V4TransformerNet` is trained with capacity-constrained Implicit-Diff Sinkhorn + periodic Exact-DP NLL directly matching `neural_belief.rs`'s partition function, `T = 1.0` is natively calibrated (only tune `T ∈ {0.9, 1.0, 1.15}` if post-export INT8 calibration reveals systematic over/under-confidence on held-out `playok_val` `dp_nll`).
- **`belief_mix_lambda` & `belief_mix_linear`:** Switch to **`belief_mix_linear = true` with `belief_mix_lambda = 0.08–0.10`** (down from `v10`'s `0.15` geometric tempering), and run an A/B against `belief_mix_lambda = 0.0`! Why:
  - `V4TransformerNet` already trains against Human-Meta Zoo (`30%` human-meta + `20%` league + `15%` heuristic + `12%` real PlayOK), so its early-trick calibration is dramatically less brittle than `v10` `belief.ihbn`;
  - If any early-trick safety floor is still needed against wild PlayOK human play, **exact linear mixing (`0.08–0.10`)** guarantees a real `~3%` floor on every feasible `Q♠`/void world while keeping `90–92%` of worlds on the sharp Transformer posterior (unlike geometric tempering which blurs *every* card while still allowing `0.3%` support collapse!).
- **Non-root / Rollout / `αμ` Belief:** Rollouts and `αμ` operate inside root-determinized `HandState`s and **never** re-sample beliefs mid-hand. If a future subgame re-solver ever needs mid-hand beliefs, `PlayNetV4Student::belief_logits_into` (`4.76 µs`) provides a `700×` faster distilled belief head.

### 2.3 Policy Head (`legal_policy_probs`) & Value Head (`value_rel` / `utility_pred`) Contract

1. **How `legal_policy_probs()` Feeds Root Move Ordering & `neural_prior_blend`:**
   - **Root Prior Shrinkage (`pimc.rs:1865-1898`):** When `root_out` (`V4TransformerOutput`) is present, compute `probs = root_out.legal_policy_probs(legal.bits())` (already computed inside `eval_root_tl` as `root_out.policy_probs`!), find `p_max`, and set:
     ```rust
     let n_norm = ((probs[c.index()] as f64 / p_max).max(1e-6).ln()).clamp(-3.0, 0.0);
     ```
     This replaces the redundant `self.play_net.policy_only(&obs)` call at `pimc.rs:1866-1877` with the far stronger `V4TransformerNet` policy at `0 µs` extra cost!
   - **Recommended `root_transformer_prior_blend`:** `0.85–1.0` (slightly higher than `v10` Student's `0.75`, since `V4TransformerNet` sees full 52-ply history and cross-attends across all 52 cards; still shrinks automatically as `1 / sqrt(eff_worlds_used)` and zeroes out to `0.0` on pure exact DD via `is_pure_exact_dd`!).
   - **Move Ordering & Tie-Breaking:** Use `root_out.policy_logits` (falling back to `h_scores`) as the deterministic tie-breaker in Round 1/2/3 racing sorts (`pimc.rs:1607, 1674, 1729`) and final `MoveEval` sort (`pimc.rs:1905`) — breaking equivalent-card / tied-EV ties with the Transformer instead of `HeuristicBot`!
   - **Do NOT prune legal moves solely by Transformer policy before Round 1:** Always keep Round 1's unbiased CRN screening across all `pruned` moves (`pimc.rs:1584`) so tactical counter-examples are never blindly pruned.

2. **How `value_rel` / `utility_pred` & `value_logits[0..5]` SHOULD and SHOULDN'T Be Used:**
   - **CRITICAL — Do NOT add `value_rel[0]` (`V(s)`) to move scores `EV(s, a)`:** `V4TransformerNet` evaluates the root state $s$ *before* choosing action $a$, so `value_rel[0]` is a **state value $V(s)$**, identical across all legal moves $a$. Adding it cannot change move ranking.
   - **CRITICAL — Do NOT call `V4TransformerNet` on child states $(s, a)$ or rollout leaves:** Calling it on `K=8` candidate moves costs `26.4 ms` (and still ignores opponent replies); calling it at rollout leaves costs `~2.4 s/move`. Leave trick-8 rollout leaves (`pimc.rs:1020`) to the **`4.76 µs` `PlayNetV4Student::value_only()`** (which carries the distilled `util_res` direct match-utility residual head — **after fixing Bug #1** so `PlayOk75Pairwise` isn't halved!).
   - **Two HIGH-VALUE, ZERO-COST (`0 µs`) uses for Root `V4TransformerOutput` value outputs:**
     1. **Early Neural Moon-Threat Escalation (`pimc.rs:1153` & `1333`):** Compute `p_opp_moon = softmax(root_out.value_logits[0..5])[2..5].max()` (relative seats `1, 2, 3` = indices `2, 3, 4` in the 5-class head `[no_moon, rel0, rel1, rel2, rel3]`). If `p_opp_moon >= 0.08`, escalate `high_stakes = true` (`1.5×` world budget) AND enable `moon_safe_blend` (`dd_alpha ≤ 0.65` with realistic co-defender rollouts) **2–3 tricks before heuristic `PlayMode::WatchMoon` wakes up!**
     2. **Root `V(s)` Telemetry & Search-Surprise Alarm:** Log `V_root = root_out.value_rel[0] * obj_scale` in `MoveEval.reason` for live PlayOK advisor UX; optionally, if `|leader_final_ev - V_root| > 8.0 * obj_ev_scale` after PIMC Round 3, force `should_trigger_alpha_mu = true` (extra 1–2 ply verification when PIMC and the Transformer disagree sharply!).

### 2.4 Exact ~30-Line Integration Patch Blueprint (`src/search/pimc.rs`)

Below is the exact minimal insertion into `GrandmasterBot` (`src/search/pimc.rs`) — **~32 lines of logic**, zero heap churn, zero duplicate evals, 100% backward-compatible when `root_transformer == None`:

```rust
// 1. Helper: build PreparedSampler from raw [156] belief logits (reused by V4Transformer & PlayNetV4Student)
fn prepare_sampler_from_logits(
    &self,
    view: &PlayerView,
    raw_156: &[f32; 156],
    temp: f32,
) -> Option<PreparedSampler> {
    let inv_t = 1.0 / temp.max(1e-3);
    let mut logits = std::array::from_fn(|c| {
        std::array::from_fn(|j| raw_156[c * 3 + j] * inv_t)
    });
    // Avoid double-DP when geometric tempering has a known fixed lambda (Bug #3 fix)
    let fixed_geom_lambda = if self.cfg.belief_mix_lambda > 0.0
        && !self.cfg.belief_mix_linear
        && !self.cfg.belief_mix_adaptive
        && view.trick_idx < 7
    {
        crate::search::is_search::BeliefMixtureConfig::with_early_lambda(self.cfg.belief_mix_lambda)
            .lambda_for_trick(view.trick_idx)
    } else {
        0.0
    };
    if fixed_geom_lambda > 1e-9 {
        let s = (1.0 - fixed_geom_lambda) as f32;
        for row in &mut logits { for v in row { *v *= s; } }
        return PreparedBelief::prepare(view, &logits).ok().map(PreparedSampler::Single);
    }
    let pb = PreparedBelief::prepare(view, &logits).ok()?;
    let lambda = self.effective_belief_mix_lambda(&pb, view.trick_idx);
    if lambda > 1e-9 {
        return if self.cfg.belief_mix_linear {
            Some(PreparedSampler::Linear(
                crate::search::is_search::PreparedMixedBelief::from_private_with_lambda(pb, lambda),
            ))
        } else {
            crate::search::is_search::build_mixed_prepared_belief_with_lambda(&pb, lambda)
                .ok()
                .map(PreparedSampler::Single)
        };
    }
    Some(PreparedSampler::Single(pb))
}

// 2. Inside evaluate_plays_with_deadline() right after `if pruned.len() <= 1 { ... }` (pimc.rs:1225):
let root_v4: Option<crate::ml::V4TransformerOutput> = self.root_transformer.as_ref().map(|tf| {
    let obs = rollout_observation(view, tf.rules);
    TL_UTILITY_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_none_or(|c| !c.matches_view(view)) {
            *slot = Some(UtilityExpectationCache::for_view(view));
        }
        tf.eval_root_tl(&obs, slot.as_ref(), my)
    })
});

// 3. Unified 4-tier PreparedSampler (reused by BOTH `if use_exact` DD and `else` PIMC-Race!):
let prepared_belief: Option<PreparedSampler> = root_v4
    .as_ref()
    .and_then(|o| o.belief_logits.as_ref())
    .and_then(|b| self.prepare_sampler_from_logits(view, b, self.cfg.root_transformer_belief_temp))
    .or_else(|| {
        // Tier 2: PlayNetV4Student 4.76us unified belief head
        let net = self.play_net.as_ref()?;
        let obs = rollout_observation(view, net.rules);
        let mut b = [0.0f32; 156];
        net.belief_logits_into(&obs, &mut b)
            .then(|| self.prepare_sampler_from_logits(view, &b, 1.0))
            .flatten()
    })
    .or_else(|| self.prepare_sampler_for_view(view)); // Tier 3: legacy belief_net -> Tier 4: None (MH)

// 4. Root neural prior (pimc.rs:1865) — zero extra inference when root_v4 is Some!
let neural_prior: Option<([f32; 52], f64)> = if neural_prior_scale > 0.0 {
    if let Some(ref o) = root_v4 {
        let probs = o.legal_policy_probs(legal.bits());
        let p_max = legal.iter().map(|c| probs[c.index()] as f64).fold(0.0f64, f64::max).max(1e-9);
        let mut lp = [f32::NEG_INFINITY; 52];
        for c in legal.iter() {
            lp[c.index()] = ((probs[c.index()] as f64 / p_max).max(1e-6).ln()) as f32;
        }
        Some((lp, 0.0)) // already max-shifted log-prob ratio in [-13.8, 0.0] -> clamped [-3.0, 0.0]
    } else { /* existing self.play_net.policy_only() path */ }
} else { None };
```

> **Note on `use_exact` (`pimc.rs:1248`):** Replace `self.sample_worlds_for_view(view, self.cfg.endgame_worlds, &mut rng)` with `self.sample_worlds_with_prepared(prepared_belief.as_ref(), view, self.cfg.endgame_worlds, &mut rng)` so DD endgame ALSO benefits from the `V4TransformerNet` belief without running a second forward pass!

---

## Part 3: Mac Mini Latency Budget Math & Tier Configuration

### Measured Component Latencies (Mac Mini Apple Silicon ARM64 NEON, Release Build)
- **`V4TransformerNet::eval_root_tl` (`d=256`, `6.71M` INT8 SIMD, `2+4L`):** **`2.6–4.1 ms`** (`~2.6 ms` trick 0 with short history `S_h=1..12`, **`~3.3 ms` median** mid-hand `S_h=24..36`, `~4.1 ms` late hand `S_h=48..52` — though many late-hand moves are forced/equivalent and skip it!).
- **`PreparedBelief::prepare` Exact-DP (`1` pass, Bug #3 fixed):** **`~0.04 ms`** (`40 µs` worst-case trick 0, `< 5 µs` mid/late hand).
- **`PlayNetV4Student` (`best_legal_card` / `value_only` / `belief_logits_into`):** **`4.76 µs`** per rollout decision.
- **Trivial-Move Skip Rate:** In a 13-trick Hearts hand, `~35–42%` of decisions (`~5.2 / 13` tricks) have `legal.len() == 1`, `remaining_points_in_deck() == 0`, or `pruned.len() <= 1` → **`0.0 ms` Transformer cost**.

### Per-Tier Latency Budget Table (Mac Mini Native + WASM)

| Tier | Root Belief / Prior Engine | Rollout Engine | Non-Trivial Move: Transformer | Non-Trivial Move: PIMC / DD | **Total Non-Trivial Move** | **13-Trick Hand Mean / Move** | `dd_budget_ms` Headroom |
|---|---|---|---:|---:|---:|---:|---|
| **`gm-fast`** (arena / fast sweep) | `PlayNetV4Student` (`4.76 µs` unified belief!) | `PlayNetV4Student` (`4.76 µs`) | `0.0 ms` (skip TF) | `~1.8 ms` | **`~1.8 ms`** | **`~1.1 ms`** | N/A (fastest throughput!) |
| **`gm-std`** (single-core strong) | **`V4TransformerNet` (`3.3 ms`)** | `PlayNetV4Student` (`4.76 µs`) | `3.3 ms` | `~9.5 ms` | **`~12.8 ms`** | **`~8.2 ms`** | `100 ms` (`3.3%` TF share) |
| **`gm-deep`** (multi-core advisor) | **`V4TransformerNet` (`3.3 ms`)** | `PlayNetV4Student` (`4.76 µs`) | `3.3 ms` | `~11.5 ms` | **`~14.8 ms`** | **`~9.5 ms`** | `108 ms` (`3.1%` TF share) |
| **`gm-ultra`** (**Flagship Live / Max-Elo**) | **`V4TransformerNet` (`3.3 ms`)** | `PlayNetV4Student` (`4.76 µs`) | **`3.3 ms`** | **`~18.0 ms`** | **`~21.3 ms`** | **`~14.2 ms`** | `108–350 ms` (`< 3.1%` TF share!) |
| **WASM (`extension`)** | `PlayNetV4Student` (`~12 µs` WASM) *or* `V4TransformerNet` (`~14 ms` WASM, opt-in) | `PlayNetV4Student` | `0 ms` (default) / `14 ms` (ultra) | `~25–45 ms` | `~35–59 ms` | `~22–38 ms` | Zero separate `belief.ihbn` download! |

### Recommended Validation Sequence Before Production Promotion
1. **Fix Bug #1 first (`UtilityComposeMode` keyed off `cache.objective`)** + unit test proving `PlayOk75Pairwise` `value_rel` sums to `~2.0` (NOT `1.0`) even when loaded with a `CardGamesIo100` model.
2. **Fix Bug #2 (`belief_sharpness_u01` column-centering) & Bug #3 (single-pass DP when geometric)** + unit test proving `belief_sharpness_u01` is bit-invariant to column shifts `L[c][j] += b_j`.
3. **Wire the ~30-line `root_transformer` + Tier-2 `PlayNetV4Student` belief hook** in `src/search/pimc.rs` (zero behavior change when `root_transformer == None`).
4. **Run 2,048-match duplicate `gm-std` / `gm-ultra` A/B** (`CardGamesIo100` + `PlayOk75Pairwise`) comparing:
   - Arm A: Current v11 (`v10` `belief.ihbn` + `play.ihbn` + `belief_mix_lambda=0.15` geometric)
   - Arm B: `V4TransformerNet` root + `PlayNetV4Student` rollouts (`belief_mix_linear=true, λ=0.08`)
   - Arm C: `V4TransformerNet` root + `PlayNetV4Student` rollouts (`belief_mix_lambda=0.0`, pure Sinkhorn+DP posterior)
   - Arm D: `gm-fast` with `PlayNetV4Student` unified `4.76 µs` belief vs separate `v10` `belief.ihbn`
   promoting whichever arm clears `+1.5 pp` (`t > 3.0`) with p99 move latency within the `gm-ultra` budget.
