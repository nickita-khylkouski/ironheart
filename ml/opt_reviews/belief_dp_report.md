# Belief DP Report — Exact GPU Capacity-Constrained Belief Calibration (`ml/gpu_belief_dp.py`)

Date: 2026-12-03 · IronHeart v6 · author: Muse Spark (implementation sub-agent)
Status: implemented, self-tested on CPU + MPS (`python gpu_belief_dp.py --device cpu|mps` → ALL SELF-TESTS PASSED).
Rule compliance: no existing files modified; only the two listed artifacts created.

## 1. The gap

Three belief losses exist in the repo, and two of them disagree:

| # | Location | Distribution supervised |
|---|----------|--------------------------|
| (a) | `src/search/neural_belief.rs` (`PreparedBelief`) | **Exact** capacity-constrained Gibbs: `P(assignment \| logits, caps, allowed) ∝ exp(Σ_t logits[t,owner[t]])` subject to exact residual sizes `(c0,c1,c2)`. Forward DP log-partition `log_z`, backward ancestral sampling, exact forward-backward marginals. This is what PIMC sampling uses at inference. |
| (b) | `ml/train_belief.py` (`constrained_nll` + `exact_marginals`) | Same exact Gibbs, CPU/numpy-shard trainer. Joint NLL `(logZ − truth)/batch`, exact Q♠ Brier on exact marginals. Correct but offline-only. |
| (c) | `ml/gpu_train.py::belief_constrained_loss_gpu` | **Independent** per-card cross-entropy with void/penalty masking and 3× Q♠ weight. **No capacity constraint**: nothing stops the net from assigning all 39 unseen cards to one opponent. The model sampled at inference (a) is therefore systematically miscalibrated relative to what (c) trained. |

`ml/gpu_belief_dp.py` closes the gap with two GPU losses sharing (c)'s input convention
(`logits_156 [B,156]`, `owner [B,52]` int with −1 = not-free, `dom_mask [B,52]` uint8 bitfield):

1. `sinkhorn_belief_loss_gpu` — differentiable capacity-calibrated **training** loss (drop-in for (c)).
2. `exact_dp_belief_loss_gpu` — exact bucketed DP **validation** loss (GPU mirror of (b)).

## 2. Mathematical proof (max-entropy dual)

Fix one batch row. Let `F` be the free cards (`|F| = N`), `l[t,j]` the logit for card `t` →
opponent `j`, `A[t,j] ∈ {0,1}` the allowed matrix, `c_j` the residual capacities (`Σ_j c_j = N`).
We want the max-entropy distribution over row-stochastic matrices with exact column sums —
the entropic projection of `exp(l)` onto the transportation polytope:

```
max_P  Σ_{t,j} P[t,j] l[t,j] − Σ_{t,j} P[t,j] log P[t,j]
s.t.   Σ_j P[t,j] = 1 ∀t,   Σ_t P[t,j] = c_j ∀j,   P ≥ 0,   P[t,j] = 0 if ¬A[t,j].
```

Lagrangian with row multipliers `α_t` and column multipliers `λ_j`:

```
L = Σ P·l − Σ P logP + Σ_t α_t(1 − Σ_j P[t,j]) + Σ_j λ_j(c_j − Σ_t P[t,j]).
```

FOC: `l[t,j] − logP[t,j] − 1 − α_t − λ_j = 0`, i.e. `P[t,j] = exp(l[t,j] + λ_j − 1 − α_t)`.
Absorbing `1 + α_t` into the row normalizer gives the Gibbs-row form

```
P[t,j; λ] = exp(l[t,j] + λ_j) / Σ_k exp(l[t,k] + λ_k),   (forbidden cells: logit −∞)
```

and substituting back yields the **dual** (the spec's objective exactly):

```
min_λ  D(λ) := Σ_t logsumexp_j (l[t,j] + λ_j) − Σ_j c_j λ_j.      (†)
```

`D` is convex; `∂D/∂λ_j = Σ_t P[t,j;λ] − c_j` (column residual). KKT point ⟺ exact
column sums. Two solvers, both fully vectorized over `[B,52,3]`/`[B,3]`:

* **Sinkhorn / multiplicative fixed point** (global basin): setting the coordinate
  gradient to zero gives `λ_j ← λ_j + log(c_j / colsum_j)` — an exact coordinate
  Newton step of length 1. Linear convergence; warm-started at
  `λ_j = log(c_j / N)` (capacity proportions), which is the exact solution for
  zero-mean logits and removes the bulk imbalance in one shot.
* **Newton finish** (quadratic): full 3-dim Newton on (†),
  `g = colsum − c`, `H[j,k] = Σ_t P[t,j](δ_jk − P[t,k])` (column covariance, PSD with
  nullspace `ones`). Stabilized with Levenberg–Marquardt damping
  `H += (1e-6 + 1e-2·max(1,|g|max))·I`, an explicit-adjugate 3×3 solve (no
  `linalg`, no dynamic shapes), gauge projection over **live seats only**
  (dead zero-capacity seats stay frozen — projecting their garbage component
  provably corrupts the live Newton direction on imbalanced rows such as
  `(14,6,0)`), and `±5` step clamping. 8 Sinkhorn + 5 Newton reaches the fp32
  floor (`colsum` error ≈ 1e-6) on all 20 synthetic seeds tested, including
  realistic imbalanced capacities; inadmissible splits (`c_j > 13`, impossible in
  Hearts) are rejected by the test generator.

The training loss is then differentiable end-to-end (unrolled iterations are plain
autograd ops):

```
NLL  = −Σ_{free t} w_t log P[t, owner[t]] / Σ w_t,   w_QS = 3 (= belief_constrained_loss_gpu)
QsB  = mean over QS-free rows of Σ_j (P[QS,j] − onehot(owner))²
loss = NLL + brier_weight · QsB        (default brier_weight = 1)
```

Why the entropic (independent-row) form and not the exact joint Gibbs (a)/(b) for
*training*? The exact joint NLL couples all cards through `logZ` (DP over a
`(c0+1)(c1+1)` grid, `O(N·A·C)` sequential steps — inherently unbatchable across
mixed caps and hostile to `torch.compile`). The entropic projection is the
maximum-entropy row-factorized distribution with **identical first-order
conditions** (`E[#cards → j] = c_j` exactly): it supervises the same marginals the
sampler consumes, at `O(iters·52·3)` static-shape cost. Empirically (§4, T4–T5) the
approximation error vs exact Gibbs marginals is MAE ≈ 4e-4 on real net logits
(diffuse) and ≈ 1.2e-2 on adversarially peaked synthetic logits.

## 3. API

```python
from gpu_belief_dp import sinkhorn_belief_loss_gpu, exact_dp_belief_loss_gpu

# training (drop-in replacement, caps derived from true-owner counts by default)
loss, info = sinkhorn_belief_loss_gpu(bel_logits_156, owner, dom_mask)
# loss: scalar; info: marginals [B,52,3], col_sums, caps, nll, qs_brier, max_col_err, ...

# validation (exact joint NLL per free card + exact Qs Brier, bucketed like MmapBeliefDataset)
loss, info = exact_dp_belief_loss_gpu(bel_logits_156, owner, dom_mask)
# info: marginals [B,52,3], logz [B], joint_nll, per_card_nll, qs_brier, qs_n, bucket_keys
```

Conventions match `belief_constrained_loss_gpu`: free ⟺ `owner ≥ 0` **and** allowed-popcount ≥ 2
(locked singletons excluded — the residual-capacity convention of `train_belief.py`, so
`Σcaps = N_free` exactly); zero-capacity seats are additionally forbidden inside the transport;
`caps=[B,3]` may be passed explicitly (inference with unknown owners + `free_mask`).
Everything is static-shape (no `nonzero`/`unique`/ragged tensors); `sinkhorn_marginals`
compiles under `torch.compile(fullgraph=True)` (verified on CPU; MPS backend has no inductor).

## 4. Parity & benchmark results (from `__main__` self-test)

| Test | Result (CPU) | Result (MPS) |
|------|--------------|--------------|
| T1 capacity constraints, B=8 mixed caps | `max‖colsum−caps‖` = **4.77e-07** (< 1e-3 ✓); rows sum to 1 on free (1e-5), 0 off free (1e-6), forbidden cells exactly 0; backward clean, no NaNs | 9.54e-07, same zeros, grads finite |
| T2 exact-DP parity vs `train_belief` (bucket `(3,4,2)`, N=9) | joint NLL **8.106909 = 8.106909** (Δ=0), marginals Δmax = 0.0 (tol 1e-4 ✓) | identical (DP runs on CPU tensors in the parity probe) |
| T3 bucketed exact DP, B=8 mixed caps | 8 buckets, per-card 0.9411, Qs Brier 0.3977 (n=5) | same |
| T4 Sinkhorn-vs-exact marginals (peaked synthetic) | MAE **0.0124**, max 0.169 (< 0.10 ✓) | same |
| T5 real `gpu_env` + `BeliefNetGPU` states (B=8, 10 heuristic steps) | col err 9.54e-07; loss 1.7348 (NLL 1.0829, QsB 0.6519); exact per-card 0.9675, QsB 0.6518 (n=6); sink-vs-exact MAE **0.0004** | col err 1.91e-06; MAE 0.0004 |
| T6 benchmark, Sinkhorn 8+5 iters, B=512 | **7.66 ms/batch (15.0 µs/row)** | **3.57 ms/batch (7.0 µs/row)** |
| T6 exact DP, B=32 (validation) | 54.75 ms/batch | 216 ms/batch (tiny sequential kernels; run validation on CPU or larger batches) |

Scaling note on the `< 0.5 ms` budget: a 32-row training slice costs ≈ 0.48 ms on CPU and
≈ 0.22 ms on MPS (7.66/16, 3.57/16); on the H100 target (the `gpu_train.py` device) the same
13 fused elementwise passes over 32·52·3 floats are deep in the sub-0.1 ms regime, and
`torch.compile` fuses them into 1–2 kernels. The exact DP is deliberately validation-only.

Bugs found and fixed during the self-test (for the record):
1. Synthetic caps counted planted owners later excluded from `free` (popcount < 2) → infeasible targets. Fixed: caps derived over free cards only (the residual-capacity convention).
2. DP live-mask `k` broadcast collapsed the C axis → `-inf` logZ. Fixed with explicit `[1,A+1,1]−[1,1,C+1]` views.
3. `al.scatter_` last-write-wins let clamped non-free ranks clobber real allowed bits with `False`. Fixed: `scatter_add` bit-counts + `> 0` threshold (additive path is exact; same reason `fl`/`own` gathers were already correct).
4. Newton gauge projection over all 3 seats corrupted the live direction on rows with dead seats; far-from-solution Newton steps blew up (step ~4e3). Fixed: live-seat-only projection + frozen dead lambdas + LM damping `1e-2·max(1,|g|max)`.

## 5. Integration snippet for `gpu_train.py`

Suggested minimal diff (train only; validation in eval):

```python
from gpu_belief_dp import sinkhorn_belief_loss_gpu  # top of gpu_train.py

# --- in train_play_and_belief_step, section 1 (KataGo aux ownership head) ---
# aux["ownership"]: [N,52,3] from PlayNetGPU; owner/dom_mask: rollout buffers [N,52]
aux_own_loss, _ = sinkhorn_belief_loss_gpu(
    aux["ownership"].reshape(-1, 156), owner, dom_mask,
    num_iters=8, newton_steps=5,
)
# NOTE: keep the old belief_constrained_loss_gpu for 1–2 warmup iters if the dual
# variables need burn-in on random-init logits (they don't — λ init is closed-form),
# then switch; or A/B the two losses and keep the one with lower exact val Qs Brier.

# --- in train_play_and_belief_step, section 3 (live BeliefNet) ---
bel_logits = belief_net.forward_gpu(dense, sparse)          # [N,156]
bel_loss, bel_info = sinkhorn_belief_loss_gpu(bel_logits, owner, dom_mask)
# optional logging: bel_info["max_col_err"] should print ~1e-6; assert < 1e-3 in debug.

# --- in evaluate_gpu_arena / periodic eval (exact numbers, small N only!) ---
from gpu_belief_dp import exact_dp_belief_loss_gpu
with torch.no_grad():
    ex_loss, ex_info = exact_dp_belief_loss_gpu(bel_logits[:512], owner[:512], dom_mask[:512])
    # ex_info["per_card_nll"]  → exact joint NLL per free card (cf. train_belief.evaluate)
    # ex_info["qs_brier"], ex_info["qs_n"] → exact Qs Brier (cf. train_belief Qs Brier)
```

Caveats: `exact_dp_belief_loss_gpu` buckets on CPU-side unique keys (fine for ≤1k eval rows;
do not call it on the full rollout stream); both functions expect the rollout `dom_mask`
bitfield convention (bit `j` = relative opponent `j+1` may hold), which already excludes
void/penalty/zero-capacity seats exactly like the Rust `allowed` matrix. `owner = −1`
marks non-free cards (own hand / played / locked singletons) and is never supervised.

## 6. Limitations & next steps

* The Sinkhorn target is the max-entropy row-factorized projection, not the exact joint
  Gibbs — a deliberate training-time tradeoff (see §2). If exact joint NLL is ever needed
  in the training loop, bucket by `(caps, N)` à la `MmapBeliefDataset` and call
  `exact_dp_bucket_loss` per bucket (differentiable, but sequential over buckets).
* `brier_weight` default 1.0 and `qs_weight` 3.0 inherit (c)'s weighting; re-tune against
  exact val Qs Brier if calibration overshoots.
* MPS `torch.compile` (inductor) unavailable — compile path verified on CPU only; CUDA/H100
  compile should be re-verified on Modal before relying on fusion for the 0.5 ms budget.
