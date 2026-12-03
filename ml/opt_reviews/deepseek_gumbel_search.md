# GPU-Batched Gumbel MuZero Search + KataGo Playout Cap Randomization

**Module:** `ml/gpu_search.py` (new, ~1 750 lines incl. docstrings and the self-test)
**Author:** DeepSeek V4.1 — GPU-Batched Gumbel Search & Playout Cap Randomization Architect
**Status:** implemented, self-tested on CPython 3.12 / torch 2.15 on **MPS and CPU**; no Modal run, no
existing file touched.

---

## 0. TL;DR

`ml/gpu_search.py` turns the existing fast self-play loop into an **Expert Iteration (ExIt)** loop
without buying a tree search:

1. `gumbel_root_search_gpu(state, play_net, util_table, ...)` — for a batch of `B` Hearts states,
   samples the **Gumbel-Top-K** action set (an exact without-replacement sample of `pi`), scores
   each candidate with `worlds` **GPU-parallel on-policy rollouts**, and returns
   `pi_improved [B,52]` + the acting action `a*`. No tree, no PUCT, no per-node bookkeeping.
2. `playout_cap_subset_search_gpu(...)` — KataGo-style **playout cap randomization**: search only a
   high-leverage `p_search` subset (entropy / trick-start / penalty tilt, mean-preserving), so the
   search cost is bounded by `p_search` no matter how large the self-play batch grows.
3. `value_head_expected_u01_gpu(...)` — expected `u01` through the 149-dim factored value head, used
   to bootstrap truncated rollouts and to supply `v_prior`.
4. `sample_determinization_gpu(...)` — PIMC worlds that are **constraint-exact** (hand sizes, voids,
   penalty-only, known pass recipients) using **Hall's condition on all 7 seat subsets**.

Everything is GPU-vectorised with zero Python loops over the batch, zero `torch.nonzero` and zero
CPU↔GPU syncs inside the rollout loop. Hearts is a synchronous 52-step game with a single
`step_idx` per batch, which is exactly what makes a flat, branch-parallel rollout possible.

Measured (Apple M-series GPU, fp32, `PlayNet` v2 warm-started from `models/play.ihbn`,
`B = 1024` roots, one self-play step over 1 024 rows = **1.61 ms**):

| search config | wall time | searched roots/s | worlds | cost vs one self-play step |
|---|---|---|---|---|
| `horizon=1, m=8, w=1, S=4` (1-ply value lookahead) | **32 ms** | 32 000 | 6 729 | 20× |
| `horizon=4, m=8, w=4, S=4` | 320 ms | 3 200 | 26 916 | 199× |
| `horizon=8, m=8, w=2, S=8` | 317 ms | 3 228 | 13 458 | 197× |
| `horizon=8, m=8, w=4, S=4` | 615 ms | 1 665 | 26 916 | 383× |
| `horizon=12, m=8, w=4, S=4` | 900 ms | 1 137 | 26 916 | 560× |
| `horizon=0` (to end of hand), `m=8, w=4` | 2 844 ms | 360 | 26 916 | 1 769× |

With playout cap randomization at `p_search = 0.15` on a `B = 4096` batch (596 rows searched,
one self-play step at that batch = 4.83 ms): **31 ms** at `horizon=1 / m=8 / w=1`, **104 ms** at
`horizon=4 / m=8 / w=2`, **356 ms** at `horizon=8 / m=8 / w=4`. See §5 for the cost model.

---

## 1. Why Gumbel MuZero for Hearts

Hearts is a 52-step, 4-player, imperfect-information, non-zero-sum (PlayOK75 pairwise payoff) card
game with a 13-card hand. AlphaZero-style PUCT search is a poor fit here:

* the branching factor is up to 13 and the horizon is ~50 cards, so a PUCT tree spends most of its
  budget on re-visiting the same 2–3 moves;
* a per-node tree in Python/torch means a Python loop over simulations — fatal for a 65 536-hand
  self-play batch;
* the deployable model is a **fixed-shape `.ihbn` NNUE** (no runtime search in Rust/WASM), so search
  only ever has to produce *training targets*, never inference-time values.

Gumbel MuZero is the right fit: the root action set is a single exact sample of the policy, so the
"tree" degenerates to **`m` independent root branches**, which vectorise perfectly as
`|{(root, candidate)}| × worlds` parallel simulator worlds — the exact same `step_gpu` loop the
self-play path already uses, just with more rows.

---

## 2. The improvement operator (and what is actually guaranteed)

Notation: `pi` = prior policy at the root (`PlayNet` policy head after the `policy_tactical`
correction), `g_a ~ Gumbel(0,1)` i.i.d. per card, `q_hat(a)` = empirical root-actor `u01` after
playing `a`, `v_mix` = visit-weighted mean of the visited `q_hat`, and

```
q_completed(a) = q_hat(a)  if a was visited  else  v_mix
sigma(q)_a     = (c_visit + max_a n_a) * c_scale * q_a        (c_scale = 1/q_range = 1 for u01)
```

### 2.1 Candidate set

`{a_k} = top-k(g_a + log pi_a)` is an **exact** sample of `k` distinct actions drawn without
replacement from `pi` (Gumbel-Top-K; Kool et al. 2019). No rejection, no PUCT, no tree.

Implementation detail: `log pi` is `-1e9` on illegal cards, so the top-k are always the `K =
min(m, max legal count)` real moves and the padding is a strict suffix.

### 2.2 Two facts that are rigorously true

**(a) The acting action is a draw from the target.** With the *same* `g`,
`a* = argmax_a (g_a + log pi_a + sigma(q_completed)_a)` over the full legal set is, by the
Gumbel-max identity, an exact categorical draw from

```
pi_improved = softmax(log pi + sigma(q_completed))
```

So the action we act with during evaluation and the KL target we distill can never disagree in
distribution. (We compute the argmax over all 52 cards, *not* only over the candidates — this is
required for the identity to hold.)

**(b) Exponential tilting never lowers expected completed value.** With
`pi_c ∝ pi · exp(c q)`, `d/dc E_{pi_c}[q] = Var_{pi_c}(q) ≥ 0`, hence

```
E_{a*}[q_completed]  =  E_{pi_improved}[q_completed]  >=  E_pi[q_completed]
```

i.e. the searched policy's expected completed value is never below the prior's. This is asserted
exactly (per batch, machine precision) in the self-test.

### 2.3 What is explicitly **not** guaranteed — do not "fix" it

* `q_hat(a*) >= v_mix` is **false**. `a*` maximises `g + log pi + sigma(q)`, not `q`. When the
  Gumbel gap between the top-1 prior action and a better-Q candidate is large, the top-1 can win
  with `q_hat < v_mix`. (This was my first draft's claim; it is wrong and the self-test now asserts
  facts (a)+(b) instead.)
* `a*` is **not** necessarily one of the `m` candidates. An unvisited legal action keeps
  `q_completed = v_mix`, so `delta = 0` for it; if every candidate is worse than `v_mix` the argmax
  can legitimately land on an unvisited action with a large `g + log pi`. This is the paper-faithful
  behaviour (it is what `mctx`'s `gumbel_muzero_policy` does) and it is what makes `pi_improved`
  "the prior, sharpened where the search has evidence".

### 2.4 Operator sharpness

`c_visit = 50`, `c_scale = 1/q_range = 1` (paper: `c_scale ≈ 1/(q_max − q_min)`) → `sigma ≈ 54`, so
a candidate whose `q_hat` is 0.01 above `v_mix` gets a `+0.54` logit shift. That is
paper-faithful and intentionally sharp for acting. For a *softer* distillation target use
`improved_sharpen < 1` (it multiplies `sigma` in the target only; the acting operator stays exact).

With uniform worlds per candidate (`n_a = worlds`), `max_a n_a = worlds` and `sigma` is a single
per-row scalar — the operator reduces to "temperature-`c` tilt of the visited candidates by
`q_hat − v_mix`". Sequential halving (the paper's `m → m/2 → …` schedule) only re-allocates the
compute; it does not change the operator, so a single root-parallel round is used here.

---

## 3. The three GPU mechanisms

### 3.1 Gumbel-Top-K root search — `gumbel_root_search_gpu`

```
                        B roots (state, all at the same step_idx)
                                    │
        ┌───────────────── 1 PlayNet forward ─────────────────┐
        │  legal [B,52] · pol [B,52] · val_logits [B,149]     │
        └─────────────────────────────────────────────────────┘
                                    │
        g = Gumbel(B,52);  cand = topk(log_pi + g, K)          ← exact policy sample
                                    │
        pairs = {(root, cand_j) : legal_count(root) > 1}        ← forced rows: 0 rollouts
                                    │
        worlds: W determinisations per root  (PIMC or the real deal)
                                    │
        rows = pairs × worlds  → index_state → step_gpu(candidate card)
                                    │
        rollout `horizon − 1` cards with PlayNet (sampled)       ← one flat GPU loop
                                    │
        exact terminal u01  or  bootstrap (OracleCritic | 149-dim value head)
                                    │
        q_hat [B,K] = mean over worlds → v_mix → sigma → pi_improved, a*
```

* **Rollout policy:** the same `PlayNet` for all four seats, sampled at `rollout_temp`
  (`temp ≤ 0` → greedy, only sensible with `worlds = 1`). This is a policy rollout value estimate:
  no nested search.
* **Truncation:** `cfg.horizon` counts cards *including* the candidate move. Reaching the end of the
  hand (`horizon ≤ 0`, or a horizon past the end) returns the **exact** `GPUUtilityTable` terminal
  `u01` for the root actor — the self-test proves this path is exact by comparing it to an
  independent greedy re-rollout (`atol = 1e-6`).
* **Bootstrap:** `OracleCriticGPU` (seat-exact, perfect information, `encode_oracle_state_gpu(seat=…)`)
  when supplied, else the 149-dim value head evaluated on the **target seat's** canonical view.
  For a non-acting seat the legal plane is obtained by re-using the canonical rules function through
  a lightweight `_ActingView` shim (`legal_mask_as_acting`), which the self-test proves
  bit-identical to `legal_mask_gpu` at every trick phase — so **no rule logic is duplicated** and the
  value head sees a legitimate "what could this seat legally play" plane.
* **Zero waste:** rows with `legal_count ≤ 1` are excluded from the branch set entirely
  (`cand_valid = legal & (legal_count > 1)`), so a batch of forced 2♣ openings costs **zero**
  rollouts (asserted). Dead rows (`step_idx == 52`) cost zero rollouts and get an all-zero target
  plus the exact terminal value.

### 3.2 Binding the search to GPU tensor layout — `index_state`

`index_state(state, idx)` gathers every `GPUHeartsState` field on dim 0 into a new state. Two uses:

* **world expansion** — `B` roots → `B·W` determinised worlds (`root·W + world`, root-major);
* **candidate expansion** — `P` pairs × `W` worlds, via `root_of_pair·W + world`.

`step_idx` is a batch-wide Python int and is copied as-is: the depth-synchronous invariant of
`GPUHeartsState` is preserved, so the rollout is one loop for the whole `P·W` batch.

### 3.3 PIMC determinisation — `sample_determinization_gpu`

`determinize="true"` (default) rolls out the **real** deal: zero cost, zero variance, and — since
search only ever produces *training targets*, never inference values — the same philosophy as the
existing `OracleCriticGPU` PID critic. It is the cheapest form of "perfect-information distillation".

`determinize="belief"` re-samples the hidden hands per world. Feasibility is exact by construction:
for every card assignment it enforces **Hall's condition on all seven seat subsets**

```
for every non-empty S ⊆ {opp1, opp2, opp3}:
    |{cards still free that some seat in S could legally hold}|  >=  sum_{s in S} remaining_quota(s)
```

which (with an exact card count) is necessary **and sufficient** for the remainder to be
completable. Constraints honoured: exact hand sizes, suit voids, `penalty_only` (after trick 0 a seat
that sloughed a penalty holds only penalties), and `out_known` (an unseen card the actor passed is
held by that pass's recipient — this mirrors the `domain` override in `encode_play_obs_gpu`).
Cards are drawn seat-by-seat with a Gumbel-perturbed belief prior (`belief_logits [B,52,3]` from
`BeliefNetGPU`), so worlds are *belief-weighted* rather than uniform over feasible matchings —
intentionally, and stated as such. A contradiction counter (`info["violations"]`) is surfaced instead
of silently emitting an illegal deal; it is 0 for every state produced by `gpu_env`.

Cost: 25 ms per 1 024 roots × 1 world, 46 ms × 4 worlds (MPS); +10 % on an `m=8,w=4,h=8` search
(344 ms vs 312 ms at `B=512`).

### 3.4 Value-head expectation — `value_head_expected_u01_gpu`

The 149-dim head factorises a hand outcome as

```
class ~ softmax(val[:, :5])                 # 0 = normal, c = moon by relative seat c−1
(w,q,k) ~ softmax(val[:, 5:].view(4,4,9))   # trick winner, Q♠ captor, residual-heart mixture
d      ~ Multinomial(R, p_k)                # residual hearts over the 4 seats
```

and the utility `u01_hand_outcome(match_scores + points)` is a **non-linear** function of the four
point totals, so the expectation has no closed form. We estimate it by **stratified Monte-Carlo**
(stratified class draw — the dominant variance term — plus exact multinomial residual draws via
`resid` i.i.d. Gumbel-max seat picks), mapping every realised outcome through the exact LUT. The
estimator is unbiased and seedable (`generator=`), costs 2.7 ms per 4 096 rows at `S=2` and 7.0 ms at
`S=8` (MPS). Realised moons are *not* renormalised away: a shoot-the-moon is a legitimate outcome
with an exact LUT value.

Verification: (i) a degenerate head with one comp cell and `R = 0` reproduces the LUT exactly
(`atol 1e-4`); (ii) with `R = 4` and a uniform mixture the MC mean matches the **exactly enumerated**
35-composition expectation (`0.2651` vs `0.2640`).

### 3.5 KataGo playout cap randomization — `playout_cap_subset_search_gpu`

Hearts positions are not equally informative: a forced 2♣ opening teaches nothing, while a free lead
with hearts unbroken and Q♠ live is where the hand is decided. `leverage_score_gpu` scores

```
2.0 · normalized policy entropy  +  0.5 · [legal_count > 1]  +  1.0 · [trick_len == 0]  +  1.0 · [trick carries points]
```

min-max normalised over the batch (no sync), then

```
lift = 1 + tilt·(2·leverage − 1)        # tilt = 0.5
p_i  = clip(p_search · lift / mean_eligible(lift), 0, 1) · eligible_i
selected_i ~ Bernoulli(p_i)
```

The normalisation is **mean-preserving**, so `p_search` really is the expected searched fraction
(KataGo's playout-cap contract) — verified in the self-test inside a 4σ binomial band, and verified
to favour high-leverage rows (mean leverage 0.81 selected vs 0.72 overall). `eligible` lets the
trainer restrict the search to learner rows (league modes), so no compute is spent on rows whose
loss is masked out anyway. The root forward is shared with the search (`prior=`), so nothing is
computed twice. An empty subset is legal and handled (`search is None`).

---

## 4. API

```python
from gpu_search import (
    GumbelSearchConfig, GumbelSearchResult, PlayoutCapResult,
    gumbel_root_search_gpu, playout_cap_subset_search_gpu,
    sample_determinization_gpu, value_head_expected_u01_gpu,
    leverage_score_gpu, select_search_subset_gpu, policy_distill_kl,
    index_state, legal_mask_as_acting,
)
```

### `GumbelSearchConfig`

| field | default | meaning |
|---|---|---|
| `m` | 8 | Gumbel-Top-K candidate budget (`K = min(m, max legal)`) |
| `worlds` | 4 | on-policy rollouts (`n`) per candidate |
| `horizon` | 8 | cards played from the root *incl.* the candidate move before bootstrapping; `≤ 0` = roll the whole hand and use the exact terminal `u01` |
| `rollout_temp` | 1.0 | rollout policy temperature; `≤ 0` = greedy (use with `worlds=1`) |
| `c_visit` | 50.0 | paper constant; sets operator sharpness |
| `c_scale` | `None` | `None` → `1/q_range` (paper's `1/(q_max−q_min)`) |
| `q_range` | 1.0 | `q` spread (u01 ∈ [0,1] → 1.0) |
| `improved_sharpen` | 1.0 | extra `sigma` multiplier **for the distillation target only** |
| `determinize` | `"true"` | `"true"` (real deal) or `"belief"` (PIMC) |
| `out_known` | True | honour known pass recipients in the sampler |
| `belief_temp` | 1.0 | temperature on belief logits inside the sampler |
| `bootstrap` | `"auto"` | `"auto"`/`"oracle"`/`"value"`/`"none"` |
| `value_samples` | 8 | MC draws through the 149-dim head per bootstrap value |
| `root_value` | True | compute `v_prior` (supplies `v_mix` for never-visited rows) |
| `target_score`, `rules_id` | 75, 2 | passed to the exact utility LUT |
| `seed` | `None` | deterministic RNG for Gumbel noise, rollouts, sampling |

Any field can also be passed as a keyword to the functions (`gumbel_root_search_gpu(..., m=4, worlds=2)`).

### `gumbel_root_search_gpu(state, play_net, util_table, cfg=None, *, prior=None, oracle_net=None, belief_net=None, amp_dtype=None, generator=None, **cfg_overrides) -> GumbelSearchResult`

`prior=(legal, pol_logits, val_logits)` reuses a root forward you already paid for.
`amp_dtype=torch.bfloat16` wraps every net call in `torch.amp.autocast` (H100).

### `GumbelSearchResult`

| field | shape | meaning |
|---|---|---|
| `action` | `[B]` long | improved action `a*` (0 on dead rows) |
| `pi_improved` | `[B,52]` | legality-masked KL target (sums to 1, 0 on dead rows) |
| `log_pi` | `[B,52]` | prior log-policy (illegal = `-1e9`) |
| `gumbel` | `[B,52]` | the `g` used for **both** selection steps |
| `legal` | `[B,52]` bool | |
| `cand_cards`, `q_hat`, `q_completed`, `visited` | `[B,K]` | Gumbel-Top-K set, empirical Q, `v_mix`-completed Q, visit mask |
| `v_mix`, `v_prior` | `[B]` | visit-weighted root value, 149-dim value head at the root |
| `leverage` | `[B]` or None | PCR importance, set by `playout_cap_subset_search_gpu` |
| `stats` | dict | `candidates, worlds, pairs, rollouts, horizon, to_end, determinize, bootstrap, det_violations, forced_rows, dead_rows` |

Helpers: `q_of(action)` → `q_completed` of an arbitrary action (`v_mix` if unvisited),
`entropy()` → `H(pi_improved)`.

### `playout_cap_subset_search_gpu(state, play_net, util_table, cfg=None, *, p_search=0.15, leverage_tilt=0.5, eligible=None, oracle_net=None, belief_net=None, amp_dtype=None, generator=None, **cfg_overrides) -> PlayoutCapResult`

`PlayoutCapResult`: `selected [B] bool`, `idx [N]`, `leverage [B]`, `prob [B]`, `search`
(`GumbelSearchResult | None`), `stats`, and

```python
pi_dense, has_target = pcr.dense_targets(B)     # [B,52] float32, [B] bool — buffer-ready
```

### `policy_distill_kl(pi_target, pol_logits, legal=None, weight=None) -> [N]`

`KL(pi_target ‖ pi_theta)` in nats per row (`-(sum π_t log π_θ)` up to the constant `H(π_t)`).

### Others

* `sample_determinization_gpu(state, *, belief_logits=None, n_worlds=1, out_known=True, temp=1.0, generator=None) -> (hands [B·W,4,52] bool, info)`
* `value_head_expected_u01_gpu(val_logits, octx, match_scores, util_table, *, viewer=None, n_samples=8, temp=1.0, target_score=75, rules_id=2, generator=None, return_stats=False) -> [N]` (or `(mean, std, p_moon)`)
* `leverage_score_gpu(state, pol_logits, legal, ...) -> [B]`, `select_search_subset_gpu(state, play_net, *, p_search, leverage_tilt, eligible, ...) -> dict`
* `index_state(state, idx) -> GPUHeartsState`, `legal_mask_as_acting(state, seat) -> [N,52] bool`

---

## 5. Cost model and benchmarks

**Cost per searched root**, in "PlayNet row-forward equivalents" (1 = one self-play step on one row;
a rollout *card* also pays the `encode_play_obs_gpu` pass, measured at 1.3× a bare forward, and a
truncated search pays one encode + one value-head bootstrap per child ≈ 2.5×):

```
cost ≈ 1.3 · m · worlds · max(0, horizon − 1)      # rollout cards
     + 2.5 · m · worlds · [truncating]             # value/OracleCritic bootstrap (0 when to end)
     + 1                                           # root forward, amortised
```

This model reproduces the measured table below within ~5 % on every row (e.g.
`h=8, m=8, w=4` → `1.3·32·7 + 2.5·32 = 371` vs 383 measured; `h=1, m=8, w=1` → `20` vs 19.9;
`h=0, m=8, w=4` → `1.3·32·40 = 1 664` vs 1 769). A PCR step therefore costs, relative to one
self-play step over the same batch,

```
overhead ≈ p_search · cost_per_root        (e.g. 0.15 · 371 = 56 self-play steps)
```

A full self-play rollout is 52 step-equivalents, so **the default recipe
(`p=0.15, m=8, w=2, h=4`) adds `0.15·(1.3·16·3 + 2.5·16) = 15.3` step-equivalents ≈ 29 % of one
rollout on a search iteration, i.e. ≈ 7–15 % amortised when the search runs every 4th–2nd
iteration**.

Measured on **Apple M-series GPU** (torch 2.15, fp32) — `B = 1024` roots at `step_idx = 12`
(all rows have ≥ 8 legal moves, so `K = m = 8` and `pairs = 8192`):

| config | ms | roots/s | worlds | rollout steps | ×self-play step |
|---|---|---|---|---|---|
| self-play `PlayNet` step, B=1024 | 1.61 | — | — | 1 | 1 |
| `h=1, m=8, w=1, S=4` | 32.0 | 32 011 | 6 729 | 0 (value head only) | 19.9 |
| `h=4, m=8, w=4, S=4` | 320.2 | 3 198 | 26 916 | 3 | 199 |
| `h=8, m=8, w=2, S=8` | 317.3 | 3 228 | 13 458 | 7 | 197 |
| `h=8, m=8, w=4, S=4` | 615.1 | 1 665 | 26 916 | 7 | 383 |
| `h=12, m=8, w=4, S=4` | 900.4 | 1 137 | 26 916 | 11 | 560 |
| `h=0` (to end), `m=8, w=4` | 2 844.4 | 360 | 26 916 | 40 | 1 769 |

Playout cap randomization (`B = 4096` roots; one self-play step at that batch = **4.83 ms**):

| `p_search` | searched | ms (`h=8, m=8, w=4, S=4`) | ratio to a self-play step |
|---|---|---|---|
| 0.10 | 393 (9.6 %) | 238 | 49× |
| 0.15 | 596 (14.6 %) | 357 | 74× |
| 0.25 | 1 027 (25.1 %) | 613 | 127× |

…and at `B = 4096, p_search = 0.15` the cheaper schedules cost **31 ms** (`h=1, m=8, w=1`) and
**104 ms** (`h=4, m=8, w=2`), i.e. 6× / 21× one self-play step at that batch.

Other components (MPS / CPU):

| op | size | MPS | CPU |
|---|---|---|---|
| `sample_determinization_gpu`, W=1 | 1 024 roots | 25 ms | 51 ms |
| `sample_determinization_gpu`, W=4 | 1 024 roots | 46 ms | 182 ms |
| `value_head_expected_u01_gpu`, S=2 | 4 096 rows | 2.7 ms | 6.3 ms |
| `value_head_expected_u01_gpu`, S=8 | 4 096 rows | 7.0 ms | 17.2 ms |
| belief-mode search vs true-deal | 512 roots, m8/w4/h8 | 344 vs 312 ms | 619 vs 501 ms |

CPU is within ~1.6× of MPS wall time at these sizes (both are launch-bound for such tiny GEMMs);
`IRONHEART_TEST_DEVICE=cpu` reproduces every number in §6.

**H100 extrapolation (not measured — no Modal run was made).** One rollout step over 26 916 rows
costs 70 ms on MPS and splits into `encode_play_obs_gpu` 39 ms (memory-bound: 33 M floats of
tactical features) and the `PlayNet` forward 30 ms (27 k × 144 × 128 GEMM). On an H100 in bf16 expect
roughly **8–15×** the throughput (≈ 385 k world-steps/s on MPS → 3–6 M world-steps/s). Concretely:
`h=8, m=8, w=4` at `p_search=0.15` over a 65 536-hand batch is ≈ 6 s of MPS time
(9 830 searched roots × 0.60 ms), so ≈ **0.4–0.75 s per iteration** on an H100 — roughly one
self-play rollout's worth. Measure it on the first Modal run and plug the number into §5's formula;
do not plan capacity from this extrapolation.

---

## 6. Integration into `gpu_train.py`

Nothing in this section is applied yet (the task forbids touching `gpu_train.py`). It is an
eight-edit patch; every code path below was validated end-to-end against the real
`gpu_train.collect_selfplay_rollout` / `train_play_and_belief_step` on MPS (rollout unaffected,
PCR restricted to eligible rows, buffered targets aligned in the flat `[52·B]` buffer, KL finite and
back-propagating, two real training iterations still run and export `.ihbn`).

### Edit 1 — import

```python
from gpu_search import (  # noqa: E402
    GumbelSearchConfig,
    playout_cap_subset_search_gpu,
    policy_distill_kl,
)
```

### Edit 2 — `TrainConfig` fields (after `pass_temp`)

```python
    # --- Gumbel MuZero / KataGo playout-cap search distillation (ExIt) -----
    search_every: int = 4        # run PCR search on every N-th rollout (0 = off)
    p_search: float = 0.15       # expected fraction of eligible positions searched
    search_m: int = 8            # Gumbel-Top-K candidates
    search_worlds: int = 2       # rollouts per candidate
    search_horizon: int = 4      # cards from the root before the value bootstrap (<=0: to end)
    search_value_samples: int = 4
    search_determinize: str = "true"   # "true" | "belief"
    search_coef: float = 0.5     # weight of the ExIt KL term
```

### Edit 3 — rollout signature (`collect_selfplay_rollout`)

```python
def collect_selfplay_rollout(
    play_net, reg_net, hist_net, oracle_net, pass_net, util_table,
    cfg: TrainConfig, device: torch.device, amp_dtype=None, run_search: bool = False,
) -> dict[str, torch.Tensor]:
```

### Edit 4 — buffers (next to `buf_dom_mask`)

```python
    # Search-distilled (ExIt) policy targets, filled only on `run_search` steps.
    buf_pi_search = torch.zeros((52, B, 52), device=device, dtype=torch.float16)
    buf_has_search = torch.zeros((52, B), device=device, dtype=torch.bool)
```

### Edit 5 — run the search on the pre-step state (after `is_learner` / `action` are computed,
immediately before `buf_dense[step] = ...`)

```python
        if run_search:
            pcr = playout_cap_subset_search_gpu(
                state, play_net, util_table,
                GumbelSearchConfig(
                    m=cfg.search_m, worlds=cfg.search_worlds, horizon=cfg.search_horizon,
                    value_samples=cfg.search_value_samples, determinize=cfg.search_determinize,
                    target_score=cfg.target_score, rules_id=cfg.rules_id,
                ),
                p_search=cfg.p_search,
                eligible=is_learner,          # never search rows whose loss is masked
                oracle_net=oracle_net,        # perfect-information bootstrap (seat-exact)
                amp_dtype=amp_dtype,
            )
            pi_t, has_t = pcr.dense_targets(B)
            buf_pi_search[step] = pi_t.half()
            buf_has_search[step] = has_t
```

### Edit 6 — return the buffers (next to `"mean_u": learner_u`)

```python
        "pi_search": buf_pi_search.reshape(-1, 52),
        "has_search": buf_has_search.reshape(-1),
```

### Edit 7 — the KL term (`train_play_and_belief_step`)

Seed the stats dict (`"exit": 0.0`) and add, right after `entropy` is computed:

```python
            # Search-distilled ExIt target (only rows that were actually searched).
            has_s = rollout["has_search"][idx] & is_lrn_all[idx]
            if bool(has_s.any()):
                exit_kl = policy_distill_kl(
                    rollout["pi_search"][idx][has_s].float(), pol_logits[has_s], legal[has_s]
                ).mean()
            else:
                exit_kl = pol_logits.sum() * 0.0
```

then extend the loss and the stats:

```python
            total_play_loss = (
                pol_loss - cfg.entropy_coef * entropy + cfg.value_coef * val_loss
                + cfg.aux_coef * aux_loss + cfg.search_coef * exit_kl
            )
            ...
            stats["exit"] += float(exit_kl.detach())
```

### Edit 8 — driver (`run_training`)

```python
        rollout = collect_selfplay_rollout(
            play_exec, reg_net, hist_net, oracle_exec, pass_net, util_table, cfg, device,
            amp_dtype=amp_dtype,
            run_search=cfg.search_every > 0 and it % cfg.search_every == 0,
        )
```

and add `"exit"` to the log line next to `pol=`/`val=`/`ent=`.

### Notes on the integration

* **Pass the eager `play_net`, not `play_exec`, to the search.** The search calls
  `forward_gpu` with a *different row count every call* (`pairs × worlds` varies with how many
  candidates each root has), so a `torch.compile`d module would re-enter dynamo on nearly every
  call. Either pass `play_net` (eager) explicitly, or compile with `dynamic=True` and accept the
  generic kernels. The self-play path keeps using `play_exec`.
* **Do not act with `a*` inside the rollout buffer.** PPO's ratio uses `logp_old` from the policy
  that actually acted; substituting `a*` would make the ratio off-policy without an importance
  correction. The search is a *target generator* here. (If you want search-strength play, use
  `res.action` in `evaluate_gpu_arena` or export an `ExIt`-distilled checkpoint.)
* Cost at the recommended defaults (`every=4, p=0.15, m=8, w=2, h=4`): `0.15 · (1.3·16·3 + 2.5·16) =
  15.4` self-play-step-equivalents on a search iteration (29 % of one 52-step rollout), amortised
  over 4 iterations ⇒ **≈ 7 %** added rollout cost.
* `pi_search` as `float16` costs `52·B·52·2 B = 22 MB` at `B=4096` — fine, and only one step's worth
  is non-zero per iteration.
* Keep `search_every > 0` but `p_search` small (0.10–0.20) until `q_hat` calibration (§8) has been
  checked on a real checkpoint.

---

## 7. Recommended configurations

Overheads below are amortised against a full 52-step self-play rollout, using §5's cost model.

| goal | config | amortised overhead |
|---|---|---|
| **Routine ExIt** (default) | `every=4, p=0.15, m=8, worlds=2, horizon=4, value_samples=4` | **≈ 7 %** |
| **1-ply value lookahead** (cheapest) | `every=2, p=0.15, m=8, worlds=1, horizon=1, value_samples=4` | **≈ 3 %** |
| **Serious search distillation** | `every=4, p=0.15, m=8, worlds=4, horizon=8, value_samples=4` | **≈ 27 %** |
| **Aggressive** (accept 1.5× cost) | `every=2` with the row above | ≈ 54 % |
| **Offline/laptop deep targets** | `p=1.0, m=12, worlds=8, horizon=12`, `determinize="belief"` | one-off, ≈ 1 600 step-eq/root |
| **Honest imperfect-info targets** | any row above with `determinize="belief"`, `belief_net=belief_exec` | +10 % |
| **Eval / strongest play** | `m=16, worlds=8, horizon=8`, act with `res.action` (greedy) | eval only |

`sharpen` guidance: `improved_sharpen=1.0` (paper-exact) gives near-one-hot targets, which is what
AlphaZero/KataGo-class distillation does; use `0.2–0.5` if `H(pi_improved)` collapses below ~0.2 nats
too early in training.

---

## 8. Verification

Run:

```bash
cd outputs/ironheart/ml
./.venv/bin/python gpu_search.py                    # MPS (or CUDA) auto-detected
IRONHEART_TEST_DEVICE=cpu ./.venv/bin/python gpu_search.py
```

**80 assertions in 8 groups, all passing on MPS and CPU.** Highlights:

1. **Rules plumbing** — `legal_mask_as_acting(state, actor)` is bit-identical to `legal_mask_gpu`
   at depths `{0,1,3,26,51,52}` (i.e. every trick phase), and every seat's mask is a subset of its
   hand with at least one legal move.
2. **Determinisation** — worlds keep exact hand sizes and the actor's own hand; declare no voids and
   no `penalty_only` cards; **every unseen passed card sits with its pass recipient** (`out_known`);
   `violations == 0`; a **saturated belief prior on the true owner reproduces the true deal
   exactly** (a strong correctness witness for the Hall machinery).
3. **Value head** — finite, in `[0,1]`; a degenerate head reproduces the LUT exactly; the `R=4`
   Monte-Carlo mean matches the exactly enumerated multinomial expectation (`0.2651` vs `0.2640`).
4. **Search invariants** — no NaN; `pi_improved` normalises to 1 over legal moves; support ⊆ legal;
   dead rows are all-zero; `q_completed ∈ [0,1]`; the exact tilting inequality
   `E_{pi_improved}[q] ≥ E_pi[q]` (0.5211 vs 0.4752 on the test batch); **every visited candidate
   receives exactly its `sigma·(q_hat − v_mix)` shift, including on rows with padded duplicates**
   (guards a `scatter_`-overwrite bug that silently zeroed a candidate's improvement — see §2.3);
   `rollouts == pairs × worlds`; a fixed seed is bit-reproducible; the to-the-end `q_hat` equals an
   independent greedy re-rollout **exactly** (`atol 1e-6`, i.e. no bootstrap leakage).
5. **Forced / dead rows** — a 64-row step-0 batch (everyone must play 2♣) does **0 rollouts**, the
   action is 2♣ and the target is its one-hot; a finished hand does 0 rollouts and returns the exact
   terminal value.
6. **Q calibration** — every candidate is independently re-rolled to the end of the hand in its own
   world: `corr(q_hat, terminal u01) = 0.836` overall and **0.273 within-root** on MPS
   (0.847 / 0.077 on CPU). This is the test that would catch a branch/seat/value plumbing error.
   A paired duplicate duel (search `a*` vs raw `PlayNet` argmax, greedy common-world rollouts, 192
   roots) reports `dU01 = +0.0156 ± 0.0095` on MPS and `−0.0142 ± 0.0099` on CPU — the sign flips
   between devices, which is the honest picture: a single Hearts hand has `sigma(u01) ≈ 0.10`, so 192
   paired hands only resolve ±0.01 and a one-move search gain over a warm-started net is below that
   noise floor. The duel is therefore reported as a *diagnostic* with its standard error, while the
   exact improvement identities (tilting inequality, Gumbel-max consistency, `pi_improved(a*)`
   statistics) are what the test asserts. To measure real ExIt strength use a duplicate arena
   (`evaluate_gpu_arena`, ≥ 4 096 games) between the distilled checkpoint and the prior one — that
   is the only statistically adequate instrument.
7. **PCR** — searches a strict subset within a 4σ band of `p_search`; favours high-leverage rows;
   `dense_targets` is buffer-ready; `eligible` restricts the search to the mask; an empty subset and
   `p_search=0` are handled; `policy_distill_kl` is finite and correctly shaped.
8. **API / edge cases** — keyword config overrides, unknown-keyword `TypeError`,
   `bootstrap="oracle"` without a critic → `ValueError`, the real `OracleCriticGPU` bootstrap path,
   empty batch, `index_state` field preservation, `q_of`, the `improved_sharpen / c_scale / c_visit /
   q_range` knobs keeping `pi_improved` a valid distribution, and `bootstrap="none"` (flat 0.5)
   collapsing `pi_improved` back onto the prior with `a*` = Gumbel-Top-1.

Additionally validated outside the self-test (see §6): the integration snippet run against the real
trainer — real rollout unchanged, PCR on `is_learner` only, flat-buffer alignment exact, ExIt KL
finite with finite gradients, and two full `run_training` iterations exporting `.ihbn` artifacts.

---

## 9. Limitations & risks

1. **`determinize="true"` is perfect-information self-play distillation.** The targets are computed
   with all four hands visible. That is legitimate for a *training target* (same philosophy as the
   existing `OracleCriticGPU` PID critic) and it is the lowest-variance option, but if you want
   targets that a human could have derived from public information only, use
   `determinize="belief"` (+10 % cost).
2. **The belief sampler is order-1 and belief-weighted**, not uniform over feasible matchings. It is
   exact on constraints (Hall) and biased towards the belief prior — which is the desirable bias for
   PIMC, but it is not an unbiased PIMC sampler.
3. **Value-head bootstrap on a non-acting seat.** When `bootstrap="value"` and the truncation lands
   on a seat that is not the actor, the observation is the target seat's canonical view with *its*
   prospective legal set; the only residual shift is the trick-position scalar
   (`trick_len`, "opponents behind me"). Prefer `oracle_net` (seat-exact, perfect information) or a
   truncation horizon that lands on the actor. Full-hand rollouts (`horizon=0`) are exact.
4. **Operator sharpness.** `c_visit=50` makes `pi_improved` nearly one-hot. That is the paper, but it
   is a strong distillation signal early in training; watch `H(pi_improved)`.
5. **`q_hat` is a policy-rollout estimate**, not a fixed-point value: it inherits `PlayNet`'s
   weakness in the rollout tail. With `horizon=1` it is literally the value head at the child state.
   Cross-check with §8's calibration test when the net changes materially.
6. **Sync count.** A search call performs 2–4 `int(...)` conversions (legal-count max, dead rows,
   pair count, subset size). That is deliberate: they size the work. The rollout loop itself has
   none, and there is no `torch.nonzero` inside it.
7. **`K = min(m, legal)`**: batches at the very start of a trick (few legal moves) automatically use
   fewer candidates, so `pi_improved` is less sharp there. That is correct behaviour, but it means
   `cand_cards.shape[1]` is not always `m`.
8. **Search strength is bounded by candidate coverage** and, at the 1–2 world / short-horizon
   settings, by Q noise. With `m=8` and `worlds=2` you get a strong
   but not exhaustive improvement operator. Increasing `m` costs linearly. The returned `q_hat`
   calibration (`corr(q_hat, terminal u01)`) should be re-measured on any new checkpoint before
   trusting the ExIt term at full weight.

---

## 10. Possible next steps (not implemented)

* **Sequential halving** (paper §3.2) — two-phase `m → m/2` allocation. The operator is unchanged,
  only the compute allocation; worth ~1.5–2× fewer rollouts for the same target quality.
* **Value target from `v_mix`** — feed `v_mix` as an extra 149-dim / oracle regression target
  (`buf_v_search`), which typically helps more than the policy KL on a small net.
* **Root reuse across steps** — after acting with `a*`, the child's search is already evaluated;
  reusing it would amortise ~`1/horizon` of the cost.
* **ExIt-acting for a deployment round** — play arena games with `res.action` (search-strength) to
  measure the true strength ceiling of the distilled policy.
* **`torch.compile` the rollout body** — the rollout loop is fixed-shape per call, so a compiled
  `(encode → forward → sample → step)` block should remove most of the MPS launch overhead.

---

## 11. Files

| file | status |
|---|---|
| `ml/gpu_search.py` | **new** — ~1 750 lines, self-test included (`__main__`) |
| `ml/opt_reviews/deepseek_gumbel_search.md` | **new** — this document |
| `ml/gpu_env.py`, `ml/gpu_models.py`, `ml/gpu_utility.py`, `ml/gpu_train.py` | **untouched** |
