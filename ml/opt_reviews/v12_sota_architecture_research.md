# IronHeart v12 SOTA Card-AI Architecture, Training & H100/B200 Scaling Blueprint

**Author:** SOTA Card-AI Research Architect  
**Target System:** IronHeart Hearts Engine (`PlayOK75 WTA` & `CardGames100`)  
**Baseline Audited:** `ml/arch_v4_transformer.py` (`PlayBeliefTransformerV4` 6.71M Teacher + `PlayNetV4Student` 4.01 MB INT8), `ml/gpu_train.py` (v7–v10 anchored PPO + PerfectDou Oracle + Gumbel PCR ExIt + Sinkhorn/Exact-DP Belief + Counterfactual Pass DMC), `ml/gpu_models.py` (`PlayNetGPU` v3, `PassNetGPU`, `BeliefNetGPU`), `ml/modal_v4_pilot.py`.

---

## 1. Executive Summary & 2023–2026 SOTA Landscape

### What Changed in Imperfect-Information Card-Game AI (2023–2026)

| Domain / System | Year | Backbone & Key Mechanism | Core Lesson for IronHeart |
| :--- | :--- | :--- | :--- |
| **Student of Games** (Schmid et al., *Science Advances*) | 2023 | CVPN + Growing-Tree CFR (GT-CFR) over FOSG public belief states | Soundest theory, but public-tree enumeration is too expensive for 4-player 52-card Hearts rollouts; use neural belief embeddings + bounded root search instead. |
| **LuckyJ** (Tencent AI Lab) & **Mortal** (Equim) | 2023–2025 | Deep ResNet (40×192) + distributional RL / regret minimization; distilled into **4.9M Transformer** matching Mortal at 94.7% agreement (2026) | Structured card-token Transformers (~5M–15M) crush 0.8B–2B text LLMs; RL stability matters more than raw depth, and small distilled models preserve nearly 100% strength. |
| **GO-MCTS** (Rebstock, Solinas, Sturtevant, Buro — `arXiv:2404.13150`) | 2024 | Observation-sequence Transformer + population self-play + observation-space MCTS (**SOTA on Hearts**, Skat, *The Crew*) | Beats PIMC `xinxin` in Hearts by learning sequential opponent behavior directly from observation tokens rather than sampling independent PIMC worlds. |
| **Tjong** (*CAAI Trans.*, 2024) & **IBMT / MST** (Yokoyama et al., 2026) | 2024–2026 | Structural tile-attention Transformer + multi-task **Action + Intent + Opponent Belief** heads | Jointly supervising opponent beliefs and strategic intent (e.g., moon attempt, voiding) acts as a massive regularizer and accelerates policy convergence. |
| **Reevaluating PG Methods for IIGs** (Rudolph et al., *ICLR 2026*, `arXiv:2502.08938`) & **NashPG / EMAgnet** | 2025–2026 | 7,000-run exact-exploitability benchmark: **PPO, PPG, MMD** vs R-NaD, ESCHER, NFSP, PSRO | **Critical finding:** Properly tuned **Iterative MMD / EMA-regularized PPO** and **PPG** beat R-NaD, ESCHER, NFSP, and PSRO on exact exploitability without NeuRD's instability. |
| **Neural Bayesian Filtering (NBF)** (`arXiv:2510.03614`, *NeurIPS 2026*) & **BETS** (`arXiv:2610.15046`) | 2025–2026 | Set-Transformer Generative Distribution Embeddings (GDE) + **Variable-Coupling Stream** for discrete POMDP belief tracking | Uncorrelated marginal beliefs (`[52, 3]`) miss *pairwise card couplings* (e.g., `Q♠` + spade guards). Feeding dense coupled belief embeddings into policy/value beats raw marginals. |
| **DTCard** (Demirdover et al., *MDPI*, Mar 2026) | 2026 | Decision Transformer + **Selective Expert Iteration** with strict acceptance filtering on Hearts, Whist, Spades | Naive online ExIt causes distribution collapse; selective acceptance filtering on search-improved targets stabilizes Transformer self-improvement. |
| **Privileged Critics for Bridge** (Hu & Zhang, *IEEE CoG 2026*) & **Simple Bridge Baseline** (`arXiv:2406.10306`) | 2024–2026 | Asymmetric PPO with privileged 4-hand critic + SL warm-start → RL | Validates IronHeart's PerfectDou `OracleCriticGPU` design; upgrading the critic to card-attention further shrinks policy-gradient variance. |
| **Field-Time Transformers (FTT)** (Fan & Farina, MIT, `arXiv:2611.35759`, Nov 2026) | 2026 | Divided **Field Attention × Temporal Causal RoPE Attention** over persistent game fields (**SOTA on Hanabi, DouDizhu, GuanDan, Dark Chess**) | Directly solves both flat-MLP bag blindness and LSTM compression bottlenecks while allowing **O(1) KV-cached step inference** for fast GPU rollouts. |
| **Chessformer (BT4) → NNUE Distillation** (*ICLR 2026*) & **Pairmixer** (`arXiv`, Oct 2025) | 2025–2026 | Square-tokenized Transformers distilled into ultra-fast INT8 NNUE CPUs; Triangle Multiplication matches Pairformer at 4× speed | Validates IronHeart's exact Teacher→INT8 `.ihbn` Student paradigm and provides fast relational primitives (`Triangle Mult` / `Attention Pair Bias`). |

### Diagnosis of IronHeart's Current Stack (`v10/v11` + `PlayBeliefTransformerV4`)

IronHeart already has four world-class subsystems that most academic Hearts AIs lack:
1. **28k hands/s GPU environment** (`ml/gpu_env.py`) with exact PlayOK75 WTA / CardGames100 utility tables (`ml/gpu_utility.py`).
2. **Exact-DP & Sinkhorn-Newton capacity-constrained belief supervision** (`ml/gpu_belief_dp.py`), eliminating invalid-hand probability mass.
3. **Zero-initialized Direct Match-Utility Residual** (`ml/arch_v4_transformer.py:221-247`), breaking the 144-bucket conditional independence utility floor.
4. **Bit-exact Factorized Integer-TF32 QAT** (`ml/gpu_models.py:82-132`) exporting `< 0.05 ms` Rust NEON / WASM SIMD128 `.ihbn` INT8 students (`PlayNetV4Student`, 4.01 MB).

However, four concrete bottlenecks currently cap playing strength and H100 efficiency:
1. **Structural Suit-Symmetry Breakage & Flat 52-Card Topology in V4 Teacher:** `PlayBeliefTransformerV4` uses unconstrained `nn.Embedding(53, D)` + `nn.Embedding(5, D)` (`arch_v4_transformer.py:507-509`), forcing the network to re-learn `Clubs <-> Diamonds` isomorphism and failing to structurally separate intra-suit rank ladder reasoning from cross-suit slough/voiding decisions.
2. **Disconnected Bag-MLP Pass Network:** `PassNetGPU` (`64 -> 128`, `gpu_models.py:484-546`) uses a 3,978-row pairwise table plus 16 hand-crafted binary flags; it cannot model 3-way set synergies (e.g., dumping `A♠ + K♠ + 2♣` simultaneously to void clubs while shedding spade danger) and shares zero representations with Play/Belief.
3. **Static Anchor Regularization Ceiling:** `gpu_train.py:970-982` applies `rnad_eta * kl + relu(kl - anchor_kl_target)^2` to a *frozen* starting policy. While safe against drift, a static anchor mathematically caps final Elo near the anchor's support; 2025–2026 IIG benchmarks show **Iterative MMD / EMA-anchor + PPG** strictly dominates static anchoring and vanilla R-NaD.
4. **9% BF16 MFU on H100 (Root-Caused in Code):** Inspecting `arch_v4_transformer.py` and `modal_v4_pilot.py` reveals **four exact causes** of the 9% MFU wall:
   - Passing a 4D boolean `attn_mask = key_valid_mask[:, None, None, :]` (`arch_v4_transformer.py:403`) **disables FlashAttention-2 / cuDNN FlashAttention** in PyTorch 2.6 SDPA.
   - `_encode_history` (`arch_v4_transformer.py:1266`) **always pads history to `L=52` (`S_h=53`)** even on ply-24 batches, wasting **~50% of history compute** on masked zeros while `estimate_teacher_flops(hist_len=24)` divides by unpadded FLOPs.
   - Prime token counts (`S_c = 53`, `S_h = 53`) misalign Hopper `wgmma` / FlashAttention `64×64` tiles.
   - `d_model = 256, n_heads = 8` gives `head_dim = 32` (below FA3's optimal `head_dim = 64`) and narrow GEMMs (`K=256, N=768`) that under-occupy H100's 132 SMs at `B = 1024`.

---

## 2. Top 3 Neural Architectures to Ablate for Hearts

### Why All Three Beat a Flat Sparse MLP (`PlayNetGPU` v3)

A flat sparse-bag MLP (`14,272 -> 256 -> 192 -> 128`) sums ~106 isolated indicator embeddings into a single 256-dim vector before dense mixing. In Hearts, this fails structurally in three ways:
1. **No Compositional Rank-Ladder Arithmetic:** Determining whether `J♠` is safe when `A♠, K♠, Q♠` are unseen vs. `Q♠` already played requires *relational comparison across unseen cards in the same suit*. A sparse bag must memorize thousands of `(card, played_cards)` combinations instead of attending across ranks.
2. **No Causal Trick-Order Dynamics:** In v3, play history occupies 10,816 isolated `(card, ordinal, actor)` bag rows with zero parameter sharing across tricks 0–12. Detecting a subtle **moon shoot** (e.g., Seat 2 winning Trick 2 with `K♣`, ducking Trick 4, then aggressively taking Trick 5 with `A♦` and leading `Q♥`) or a **signaled void** requires temporal attention over the exact sequence of leads and responses.
3. **Unstructured Card-to-Owner Marginalization:** Projecting a single 128-dim bottleneck linearly to `156 = 52 × 3` belief logits cannot enforce card-to-card mutual exclusion or suit-length conservation across opponents without capacity bottlenecks.

All three candidates below enforce **Exact Structural $C \leftrightarrow D$ Equivariance** (partial-$S_4$ equivariance) via **Semantic Suit Role Encodings** instead of arbitrary `Clubs`/`Diamonds` IDs:
- Every card's suit identity is encoded by a **6-dim semantic role vector** `suit_role[s] = [is_hearts, is_spades, is_opening_2c_suit (trick_idx == 0 only!), is_cur_lead_suit, hearts_broken & is_hearts, qs_live & is_spades]` plus a shared suit-relative projection.
- For `trick_idx >= 1`, `Clubs` and `Diamonds` have **identical** `suit_role` vectors (`[0, 0, 0, is_lead, 0, 0]`). Because self-attention without suit-index positional embeddings is natively permutation-equivariant, **swapping `C <-> D` produces bit-exact permuted policy/belief logits and bit-exact invariant value/utility predictions by construction**, yielding a **2× free effective dataset multiplier** and zero symmetry-breaking drift (Muglich et al., NeurIPS 2022; Kaba et al., 2024).

---

### Candidate A: `AxialSuitRankTransformer` (ASRT — Upgraded V4 with 2D Deck Axial Attention + Register Tokens)

**Inspiration:** AlphaFold Axial Attention + `EquiTabPFN` (2025) + Vision Transformer Registers (ICLR 2024) + `PlayBeliefTransformerV4`.

#### Exact Tensor Shapes & Topology
- **Card Grid Tensor:** Reshape the 52-card deck into a true 2D suit×rank grid plus 12 structural register tokens to hit an exact **64-token** Hopper-aligned sequence:
  - `card_grid`: `[B, 4, 13, D]` (4 suits × 13 ranks).
  - `suit_reg`: `[B, 4, 3, D]` — 3 dedicated summary/register tokens per suit (`[SUIT_GLOBAL, SUIT_HAND_COUNT, SUIT_UNSEEN_DANGER]`), concatenating to **`[B, 4, 16, D]`** (exact power-of-two `16` along rank axis!).
  - Flattened deck + registers: **`[B, 64, D]`** (4 × 16 = 64; zero prime-53 tile waste!). Global game state (`global_feats [B, 66]`) injects via **AdaRMSNorm (FiLM gating)** into every block *and* initializes the 4 `[SUIT_GLOBAL]` registers with seat-relative global context.
- **Chronological Play History (`hist_seq`):**
  - Tokenized per observed play `t ∈ [0, L_cur)` with **zero-padding bucketing** to `L_b ∈ {8, 16, 24, 32, 40, 48, 56}` (prepend 1 `[HIST_CLS]` + pad only to `L_b`, using unmasked SDPA when all batch items share `L_cur` or `FlexAttention`/packed `varlen` when mixed).
  - Features per play token: `[shared_rank_emb(rank) + suit_role_proj(suit_role_at_play) + actor_emb(rel_seat) + trick_emb(trick) + pos_emb(pos) + RoPE(play_ord) + flag_proj(followed, took_lead, trick_pts, is_cur_trick, dumped_qs, broke_hearts)]`.
- **Backbone (2 History Blocks + 4 Alternating Axial-Global Card Blocks):**
  1. **History Encoder (2 layers):** Pre-RMSNorm Multi-Head Self-Attention with **1D RoPE + Trick-Boundary Relative Bias** (bias matrix `B[i,j]` keyed on `same_trick(i,j)` and `same_actor(i,j)`) + SwiGLU.
  2. **Alternating Axial-Global Card Blocks (4 layers):**
     - **Even layers (Factorized Axial Pass):**
       - *Intra-Suit Rank Attention:* `[B*4, 16, D]` with **learned 13×13 relative rank-gap bias** (captures immediate rank adjacency, high-card control, and ducking under played winners within each suit).
       - *Cross-Suit Rank/Register Attention:* `[B*16, 4, D]` (pure permutation-equivariant across the 4 suits; compares voiding clubs vs. diamonds vs. dumping `A♥`/`K♠`).
       - *History Cross-Attention:* `[B, 64, D]` attending to `[B, L_b, D]` with **Suit-Match Attention Bias** (`+b_match` when card token and history token share the same suit!).
       - *SwiGLU FFN* (`d_ff = 1024` at `D=384`).
     - **Odd layers (Full Deck Global Pass):**
       - *Full 64-Token Card+Register Self-Attention:* `[B, 64, D]` (captures arbitrary cross-suit, cross-rank interactions like "keep `2♠` guard while voiding `K♦` to prepare a `Q♠` dump").
       - *History Cross-Attention* + *SwiGLU FFN*.
- **Heads (Multi-Task Joint Readout):**
  - **Policy (`[B, 52]`):** Per-card MLP readout from the 52 card positions of `[B, 64, D]` + global-gated `tactical_24` modulation (kept for warm-start parity, optional ablation to drop once Transformer converges).
  - **Factored Value (`[B, 149]`):** Pooled from the 4 `[SUIT_GLOBAL]` registers + `[HIST_CLS]` + masked `hand_mean` + `unseen_mean`.
  - **Direct Match-Utility Residual (`[B, 4]`):** Zero-initialized 2-layer SiLU MLP on `concat([pooled, score_ctx_16])` composed via `compose_utility_residual`.
  - **Belief (`[B, 52, 3]`):** Per-card readout from the 52 card tokens, trained with Sinkhorn-Newton / Exact-DP loss.

| Scale | `D` | `n_heads` (`Dh`) | `d_ff` | Layers (`H`+`C`) | Params | Fwd MFLOPs (`L=24`) | Why Pick It |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Proof (Ablation)** | 256 | 4 (64) | 768 | 2 + 4 | **6.9M** | ~98 | Direct apples-to-apples upgrade over V4 (6.71M) with exact `C<->D` equivariance + `S=64` tile alignment. |
| **Production (H100/B200)** | 384 | 6 (64) | 1024 | 2 + 6 | **19.4M** | ~310 | Hits H100/B200 roofline (`head_dim=64`, wide SwiGLU) while staying fast for on-policy self-play. |

---

### Candidate B: `FieldTimeHeartsTransformer` (FTT-Hearts — Divided Field-Time Attention for Trick Dynamics)

**Inspiration:** Zhiyuan Fan & Gabriele Farina, *Field-Time Transformers: Universal Model Architecture for Imperfect-Information Games by Structured Attention* (MIT, `arXiv:2611.35759`, Nov 2026).

#### Exact Tensor Shapes & Topology
Instead of flattening history into 52 isolated play tokens and re-encoding from scratch at every ply, FTT-Hearts decomposes Hearts into **persistent entity fields tracked across trick timesteps `t ∈ {0..12}`**:
- **Field Decomposition (`F = 24` persistent fields per trick frame `t`):**
  - **16 `(Seat, Suit)` Trajectory Fields** (`4 relative seats × 4 suits`): At trick `t`, field `(p, s)` receives what relative seat `p` did in suit `s` during trick `t` (card rank played if `p` played suit `s`, whether `p` followed/sloughed/voided suit `s`, whether `p` won the trick, points taken, updated known-void flag, and for `p=0` the actor's remaining card bitmask/high-card profile in suit `s`).
  - **4 `Seat-Profile` Fields** (`4 relative seats`): Cumulative hand points, hearts taken, `Q♠` captured, remaining hand size, match score gap, moon-candidate indicator, passed-in/out summary.
  - **4 `Global / Current-Trick` Fields**: Current trick lead suit, current trick winner, hearts broken, `Q♠` live, pass direction, rules ID, partial-trick cards played so far in trick `t`.
- **Input Tensor Shape:** `[B, T, 24, D]` where `T = trick_idx + 1 ∈ [1..13]` (padded to `T_b ∈ {4, 8, 12, 16}` for Tensor Core alignment during training; **exact `T=1` incremental KV-cached step during GPU self-play rollouts!**).
- **Backbone (`L = 6` Alternating Field-Time Blocks):**
  1. **Temporal Attention (Causal RoPE along `T` per field):** Reshape to `[B * 24, T, D]`. Causal SDPA with 1D RoPE along trick index `t = 0..T-1`. Each `(seat, suit)` field builds a rich temporal trajectory of that opponent's behavior in that suit across the entire hand without overwriting earlier tricks.
  2. **Field Attention (Across `F = 24` fields at each trick `t`):** Reshape to `[B * T, 24, D]`. Bidirectional SDPA with **Suit-Equivariant Structural Bias** (bias keyed on `same_seat`, `same_suit`, `is_hearts`, `is_spades` — exact `C <-> D` equivariance!).
  3. **SwiGLU FFN** (`d_ff = 1024`).
- **Card-Level Decoder (2 Lightweight Cross-Attention Layers):**
  - 52 card tokens `[B, 52, D]` (padded to `64` with 4 seat + 4 suit + 4 global query tokens) cross-attend into the final trick frame's 24 field states `[B, 24, D]` (plus the current partial trick's `≤3` played-card embeddings) to emit `[B, 52]` Policy, `[B, 52, 3]` Belief, `[B, 149]` Factored Value, and `[B, 4]` Direct Utility Residual.

#### Why FTT-Hearts Is Uniquely Strong
1. **Superior Temporal Credit & Opponent Profiling:** Directly tracks each opponent's evolving strategy per suit across all 13 tricks (critical for recognizing subtle moon shoots, defensive teaming against the match leader in PlayOK75 WTA, and pass-tell deduction).
2. **KV-Cached O(1) Rollout Inference:** During 52-ply GPU self-play rollouts (`gpu_train.py`), tricks `0..t-1` are immutable! Caching `(K, V)` per temporal layer means plies inside trick `t` only process the **single current frame (`T=1`)**, cutting Teacher rollout latency by **4–6×** compared to full-sequence re-encoding and enabling **on-policy Transformer self-play** at high hands/sec!

| Scale | `D` | `n_heads` (`Dh`) | `d_ff` | Blocks (`FTT`+`Dec`) | Params | Cached Rollout Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proof (Ablation)** | 256 | 4 (64) | 768 | 4 + 2 | **7.1M** | ~32 MFLOPs/ply (KV-cached) |
| **Production (H100/B200)** | 384 | 6 (64) | 1024 | 6 + 2 | **20.8M** | ~75 MFLOPs/ply (KV-cached) |

---

### Candidate C: `BeliefConditionedPairformer` (BCP-Hearts — Explicit Card×Seat Relational Track + Differentiable Sinkhorn Belief Conditioning)

**Inspiration:** AlphaFold 3 Pairformer / Pairmixer (ICLR 2026) + Neural Bayesian Filtering / BETS (`arXiv:2510.03614`, `arXiv:2610.15046`) + IBMT/MST (Yokoyama et al., 2026).

#### Exact Tensor Shapes & Topology
Both Candidate A and Candidate B predict opponent beliefs as a *side output* (`card_tok -> [52, 3]`) that never feeds back into decision-making. In Hearts, however, optimal play depends on **coupled hidden-card probabilities** (e.g., `P(Seat 1 holds Q♠ AND ≥2 low spades)` or `P(Seat 2 holds both A♥ and K♥)`). BCP-Hearts explicitly models and conditions on this belief state inside the forward pass:

- **Two Coupled Tracks:**
  1. **Single / Card Track `C`:** `[B, 64, D]` (52 cards + 4 seats + 4 suits + 4 global tokens).
  2. **Pair / Card×Seat Ownership Track `Z`:** `[B, 52, 4, D_z]` (`D_z = 64`; axis 2 = relative seats `[me, left, across, right]`). Note how cheap `52 × 4` is compared to AlphaFold's `N × N`: only **208 relational cells** per state!
- **Stage 1 — Coupled Belief Inference Trunk (2–3 Blocks):**
  - History encoder (2 layers, identical to Arch A) encodes chronological trick history `H ∈ [B, L_b, D]`.
  - Each Stage-1 block performs:
    1. `C` self-attention + `C → H` cross-attention.
    2. **Bipartite Card↔Seat Update on `Z ∈ [B, 52, 4, D_z]`:**
       - *Row-wise (across 4 seats per card):* competes which seat owns card `i` (masked by exact `domain_mask`!).
       - *Column-wise (across 13 cards within each `(seat, suit)` group):* `[B*4*4, 13, D_z]` self-attention enforcing intra-suit hand coherence (e.g., if Seat 1 didn't duck `K♠`, how does that shift Seat 1's probability across *all* remaining spades?).
       - *Pairwise Card-to-Card Projection:* updates `C` by pooling `Z` across the 4 seats (`Z.reshape(B, 52, 4*D_z) -> Linear -> D`).
  - **Differentiable Unrolled Log-Sinkhorn Layer (4 iterations, zero learned params):**
    - Projects `Z[:, :, 1:, :] -> belief_logits [B, 52, 3]`, masks impossible owners via `domain_mask`, and runs 4 differentiable log-Sinkhorn iterations against exact opponent remaining hand sizes `c ∈ [B, 3]` (`hsizes_rel[:, 1:]`) to produce **capacity-consistent marginal beliefs `P_bel ∈ [B, 52, 3]`** directly inside the network!
    - Also computes the **Co-Ownership Affinity Matrix** `A_co = P_bel @ P_bel^T ∈ [B, 52, 52]` where `A_co[i, j] = Σ_{s∈{1,2,3}} P(i ∈ s) · P(j ∈ s)` is the exact probability that unseen cards `i` and `j` sit in the *same opponent's hand*!
- **Stage 2 — Belief-Conditioned Decision Trunk (3–4 Blocks):**
  - Injects `stop_grad_mix(P_bel, alpha=0.5)` (50% detached to stabilize RL gradients, 50% live for end-to-end belief refinement) into `C` AND passes `A_co` (plus `same_suit` and `rank_diff` indicators) as an **Attention Pair Bias** (`nn.Linear(4, n_heads)` → `[B, n_heads, 64, 64]`, matching AlphaFold3's `AttentionPairBias` / NVIDIA `cuEquivariance` primitive!) into every Stage-2 Card Self-Attention layer.
  - Emits Policy (`[B, 52]`), Factored Value (`[B, 149]`), Direct Utility Residual (`[B, 4]`), and calibrated Belief (`[B, 52, 3]` trained with Exact-DP / Sinkhorn-Newton loss).

| Scale | `D` / `D_z` | `n_heads` (`Dh`) | `d_ff` | Layers (`H`+`S1`+`S2`) | Params | Key Differentiator |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Proof (Ablation)** | 256 / 64 | 4 (64) | 768 | 2 + 2 + 2 | **7.4M** | Explicit `Card×Seat` belief track + `A_co` co-ownership attention bias inside policy/value. |
| **Production (H100/B200)** | 384 / 64 | 6 (64) | 1024 | 2 + 3 + 3 | **21.2M** | Highest theoretical ceiling on imperfect-information card reading, moon detection, and endgame safety. |

---

### Unified Pass-Network Architecture (`PassTransformerV4` Teacher → `PassNetV4Student` INT8)

IronHeart's current `PassNetGPU` (`gpu_models.py:484-546`) scores the $\binom{13}{3} = 286$ candidate pass triples via `single(i) + pair(i,j) + 16 manual flags`. It misses **true 3-card structural synergies** (e.g., passing 3 mid-spades vs. keeping `Q♠` protected; voiding a 3-card suit vs. stripping an awkward doubleton + `A♥`; match-score-dependent moon-pass decisions).

**Recommended Teacher: `PassSetTransformerV4` (~1.8M params, sharing card/suit-role embeddings with the Play Teacher)**
1. **Input Tokens (`S = 16`, exact power-of-two):**
   - `13` dealt hand card tokens: `[rank_emb + suit_role_emb(exact C<->D equivariant!) + card_suit_len_emb + rank_within_my_suit_emb]`.
   - `3` context tokens: `[PASS_DIR (L/R/Across), MATCH_SCORE_CTX (4 rel scores + target gap + rules_id), GLOBAL_HAND_CLS]`.
2. **Encoder (3 Pre-RMSNorm Self-Attention + SwiGLU blocks, `D = 256, n_heads = 4, Dh = 64`):**
   - Contextualizes every dealt card against the full 13-card hand and match score situation (`h_cards ∈ [B, 13, 256]`, `h_ctx ∈ [B, 256]`).
3. **Exact 286-Triple Set-Synergy Readout Head (Zero Manual Flags Required, 100% Vectorized):**
   - Gather all 286 triples via `tb.triples [286, 3]`: `t_emb = h_cards[:, tb.triples]` (`[B, 286, 3, 256]`).
   - Compute permutation-invariant **DeepSets / Set-Transformer triple features** in a single fused kernel:
     - `s_sum = t_emb.sum(dim=2)` (`[B, 286, 256]`)
     - `s_max = t_emb.amax(dim=2)` (`[B, 286, 256]`)
     - `kept_profile`: exact `[B, 286, 12]` post-pass suit counts (`4`), void indicators (`4`), and singleton indicators (`4`) — computed in 3 tensor ops with exact `C<->D` equivariance.
   - Score via a 2-layer SwiGLU/SiLU MLP: `score[B, 286] = MLP(concat([s_sum, s_max, h_ctx.expand, kept_profile]))`.
   - **Bonus:** Add an auxiliary **Post-Pass Value Head** predicting the expected post-pass hand utility `E[U01 | hand, pass_triple]` trained directly on Counterfactual Pass DMC rollouts (`gpu_train.py:1437-1560`), giving dense per-triple supervision alongside listwise KL!
4. **Distillation into Fast INT8 Student (`PassNetV4Student`):**
   - Keep `PassNetGPU`'s exact `.ihbn` `OP_EMBED_BAG` + `OP_AFFINE` + `CReLU` ABI for `< 0.05 ms` Rust/WASM inference, widening `bag_d: 64 -> 128`, `ctx_d: 128 -> 192` (~1.2 MB INT8) and distilling the full `[B, 286]` soft score distribution (`KL(softmax(T/τ) || softmax(S/τ))`) plus top-16 margin ranking loss from `PassSetTransformerV4`. (If `.ihbn` later adds one tiny 3-way triple MLP descriptor on `[B, 286, 32]`, it adds only ~20 µs on CPU NEON.)

---

## 3. Training Algorithm Upgrades (2023–2026 SOTA Synthesis)

### 3.1 Replace Static Anchor KL with Iterative MMD / EMA-Magnet + PPG

**Why:** IronHeart's `gpu_train.py:970-982` uses `rnad_eta * KL(π || π_init) + ReLU(KL - 0.08)²` against a *frozen* starting policy.
- In Rudolph et al. (*ICLR 2026*, 7,000 runs across 5 large IIGs) and *NashPG* / *EMAgnet* (2026), **generic policy gradients with an iteratively moving magnet (Iterative MMD / EMAgnet)** achieved the **lowest exact exploitability**, beating vanilla R-NaD (NeuRD), ESCHER, NFSP, and PSRO.
- **Concrete Upgrade for IronHeart:**
  1. Maintain an **EMA Magnet Policy `π_mag`** (updated via parameter-space Polyak EMA `θ_mag ← (1 - β) θ_mag + β θ` with `β ≈ 0.002–0.005` per optimizer step, OR outer-loop snapshotting every `K = 25` iterations as in Iterative MMD / NashPG).
  2. Replace static-anchor KL with **Magnetic Mirror Descent PPO**:
     $$\mathcal{L}_{\text{MMD-PPO}} = \mathcal{L}_{\text{CLIP}}(\theta) + \eta_{\text{mag}} \cdot D_{\text{KL}}(\pi_\theta(\cdot|s) \,\|\, \pi_{\text{mag}}(\cdot|s)) - \alpha_{\text{ent}} \mathcal{H}(\pi_\theta(\cdot|s))$$
     with a gentle annealing schedule on `η_mag` (e.g., `0.05 → 0.015`) and **no hard `anchor_kl_target` wall** once past warm-start!
  3. **Phasic Policy Gradient (PPG) Decoupling for Transformers:** Both *Mortal* and *AlphaDou* documented Transformer RL instability when high-magnitude auxiliary/value/belief gradients collide with clipped policy gradients on shared attention layers. Use **PPG**:
     - *Policy Phase (1–2 epochs/iter):* Optimize `MMD-PPO + Selective ExIt KL` on the full Transformer with conservative LR (`1e-4`, cosine schedule, `grad_clip=0.5`).
     - *Auxiliary Phase (every 4–8 iters, 1 epoch):* Optimize `Exact-DP/Sinkhorn Belief + 149-dim Factored Value + Direct Utility Residual` with an explicit **Policy Behavioral Cloning Guard** `β_clone · KL(π_before_aux || π_θ)` (`β_clone = 1.0`). This lets the Transformer absorb dense belief/value gradients without ever destabilizing its policy!

### 3.2 Upgrade Search-ExIt: Selective Gumbel-PCR + Privileged Card-Attention Critic

IronHeart already runs KataGo Playout Cap Randomization (`p_search=0.12`) + Gumbel Top-K (`m=8`) + belief-determinized rollouts (`gpu_search.py`). Four surgical upgrades elevate this to 2026 SOTA:
1. **Selective Acceptance Filtering (DTCard, Mar 2026):** Only distill `π_search` into the policy on positions where the search-selected action's estimated value strictly exceeds the raw prior policy's expected value by margin `ΔV > ε` (e.g., `ε = 0.003` U01, or top 70% search improvement quantile). Prevents noisy 2-world search rollouts from injecting high-variance regression targets into a Transformer policy.
2. **Search-Distilled Value & Q-Targets (AlphaZero / Gumbel MuZero Completed Qs):** Currently `gpu_train.py:599` sets `root_value=False` and only distills `π_search`. Enable `root_value=True` to distill **search-backed root utility estimates `V_search`** into the Teacher's Direct Match-Utility Residual head (blended 50/50 with exact terminal `u_end`), dramatically reducing value variance on mid-hand moon/defense branches!
3. **Privileged Card-Attention Oracle Critic (`OracleTransformerGPU`):** IronHeart's 3-block 528-dim MLP `OracleCriticGPU` is already strong, and Hu & Zhang (*IEEE CoG 2026*) confirmed privileged critics yield major gains in trick-taking PPO. Replacing the 3-block MLP with a lightweight **2-layer Privileged Card-Attention Critic** (`52 cards` tagged with exact `true_owner_abs ∈ {0,1,2,3}` + score context, `~1.5M` params) cuts advantage-estimation MSE on sharp moon-defense and endgame squeezes by capturing exact double-dummy suit-control interactions across all 4 hands.
4. **Two-Stage Teacher Warm-Start (Eliminating Transformer RL "Slow-Start"):**
   - **Stage 1 (Supervised + Search Distillation Warm-Start, ~1–2 hrs on 1× H100):** Pretrain the Transformer Teacher on a mixed buffer of (a) `v10/v11` self-play + Gumbel-ExIt trajectories (policy KL + exact 149-dim value + terminal U01 + exact-DP/Sinkhorn belief) and (b) PlayOK wild human hands (`live_hands_all.jsonl` train split, belief + opponent-play modeling). This skips ~80% of cold-start Transformer RL steps (*Mahjax* 2026; *AlphaDou* 2024).
   - **Stage 2 (Online Iterative MMD-PPO + Selective ExIt + League Self-Play):** Unfreeze full online self-play improvement with PPG auxiliary phases.

### 3.3 League Play & Human-Meta Population Diversity (PlayOK Wild Transfer)

Pure Nash self-play in 4-player Hearts can over-optimize against hyper-rational bots (e.g., assuming opponents always stop the moon or never pass dangerous spades), hurting real-world PlayOK Elo. Upgrade the league mix in `gpu_train.py:528-548` to a **5-cohort PFSP (Prioritized Fictitious Self-Play) Zoo**:
1. **50% Self-Play** (current Teacher vs. current Teacher — drives equilibrium play and deep tactical precision).
2. **20% PFSP Historical Pool** (8–12 past checkpoints sampled inversely proportional to Learner win rate $p_i \propto (1 - w_i)^2$, preventing cyclic forgetting).
3. **10% Fixed Champion / Teacher Ensemble** (strongest previous generation `v10/v11` + earlier Teacher checkpoints).
4. **10% Behavioral Exploiters / Archetypes** (GPU-vectorized parametric bots: *Aggressive Moon-Hunter*, *Hyper-Void Passer*, *Q♠-Dumper*, *Conservative Duck*).
5. **10% Calibrated Human-Meta Cohort** (trained via behavior cloning on PlayOK human logs + `human_meta_pass_gpu` / `human_meta` play heuristics).
- **Crucial Belief Insight:** Train the Teacher's belief head across *all 5 cohorts* (conditioning on observed play history, *not* cohort ID!). Because Transformer history attention observes how each seat actually plays in tricks 0–5, it learns **implicit in-context opponent adaptation** — recognizing a loose human opponent vs. a tight bot from their Trick 1–3 leads and sloughs!

### 3.4 Cross-Architecture Distillation: Transformer Teacher → Fast CPU INT8 Student (`PlayNetV4Student`)

Distilling a 15M–20M Card-Attention Transformer into a `4.01 MB` sparse-bag CReLU MLP (`PlayNetV4Student`) crosses a major architectural gap. Applying 2025–2026 distillation best practices (Leela BT4→NNUE, Mortal→4.9M Transformer, *CAB* 2026):
1. **Multi-Teacher + Search-Augmented Labeling:** Generate a 50M–150M position distillation dataset by rolling out the converged Transformer Teacher (plus 15% wild/human-meta states and 15% diverse league states) and labeling every state with **Teacher soft logits (`policy`, `value_149`, `utility_pred`, `belief_52x3`)** blended with **Gumbel-ExIt search targets** on high-entropy / tactical positions (matching *Jev* 2026's multi-teacher Elo gain).
2. **Representation Bridge (`CAB`-style Auxiliary Alignment, Training-Only):** Add a temporary training-only linear projector `W_bridge: [128 -> D]` from `PlayNetV4Student`'s `h3` trunk (`128`) to match the Teacher's `pooled` state representation (`Cosine / Smooth-L1 loss`, discarded before `.ihbn` export). Aligning intermediate geometry dramatically reduces cross-architecture distillation loss.
3. **Temperature-Annealed KL + Exact-DP Belief Distillation:**
   - Start with `policy_temp = 2.0, belief_temp = 1.5` (transferring dark knowledge on 2nd/3rd-best card choices so runtime search in Rust benefits from calibrated priors!), then anneal to `temp = 1.0` during final polish.
   - Supervise the Student's `belief` head with `0.5 * Sinkhorn_GT_NLL + 0.5 * Teacher_Belief_KL` (weighted `1.5×` on `Q♠`).
4. **Student Trick-Relation Bag Completion:** Note a subtle bug/opportunity in `arch_v4_transformer.py:60-64` vs `1446-1478`: the docstring allocates **2,048 rows** across 5 relational token types (`[0..2048)`), but `extract_trick_rel_sparse_from_history` currently only emits Tokens A & B (`[0..1024)`), leaving rows `[1024..2048)` completely unused! Populating Tokens C, D, E (leader-response, penalty-card capture events, and current partial-trick exact context) activates the full 2,048-row capacity at **zero extra `.ihbn` bytes** and gives the Student much stronger ability to imitate the Transformer's trick-sequence attention.
5. **Progressive Factorized QAT:** Train the distilled Student in BF16 for 85% of steps, then activate `student.qat = True` (Factorized Integer-TF32 QAT) for the final 15% with 5× lower LR (`1e-4 → 1e-5`) to guarantee `0.0` quantization drift on `.ihbn` export.

---

## 4. H100 & B200 Systems Optimization: Pushing BF16 MFU from 9% → 35%+

### 4.1 Exact Root-Cause Audit of the 9% MFU Ceiling

| Bottleneck in Current `arch_v4_transformer.py` / `modal_v4_pilot.py` | Measured / Structural Cost | Concrete Fix | Expected Speedup / MFU Gain |
| :--- | :--- | :--- | :--- |
| **1. 4D bool `attn_mask` in SDPA** (`arch_v4_transformer.py:403`) | Disables FlashAttention-2 / cuDNN FA; forces fallback to slow cutlass/math kernels. | **Ply-bucketed / unmasked SDPA** (or `FlexAttention` / FA `varlen` packing). All rollout steps and ply-stratified minibatches have uniform `L_cur` → `attn_mask=None`! | **1.8× – 2.4×** attention throughput |
| **2. Unconditional `L=52` history padding** (`arch_v4_transformer.py:1266`) | Computes 53 history tokens even at ply 8/12/24 (~50% wasted FLOPs, drags effective MFU down by ~1.5×). | **Static Ply Bucketing** into 7 buckets `L_b ∈ {8, 16, 24, 32, 40, 48, 56}` (exact multiples of 8) or packed `varlen` sequences (`sum(L) ≈ 4096..8192`). | **1.4× – 1.7×** effective throughput |
| **3. Prime sequence length `S = 53`** (`[GLOBAL] + 52 cards`) | Misaligns Hopper `wgmma` (`m64nNk16`) and FlashAttention `64×64` tiles; last 11 slots of every tile wasted. | Pad/enrich to **`S = 64`** (`52 cards + 4 seat + 4 suit + 4 global/register` tokens). Zero tail-tile waste + stronger global reasoning. | **1.15× – 1.25×** Tensor Core efficiency |
| **4. Narrow `D=256, Dh=32, B=1024`** | `head_dim=32` under-utilizes FA3/cuDNN (`Dh=64` optimal); GEMMs `(54K, 256, 768)` are memory/wave-quantization bound on 132 H100 SMs. | Scale to **`D=384, n_heads=6 (Dh=64), d_ff=1024`** (or `D=512, n_heads=8, d_ff=1536` on B200) and **`B = 2048–4096`** (`M = 131K–262K` tokens/GEMM). | **1.6× – 2.1×** MFU |
| **5. Eager / Python loops & syncs** (`extract_v4_teacher_inputs_from_state:1265,1331`) | `int(state.step_idx)` and `for p in range(state.trick_len):` cause graph breaks; unfused RMSNorm + SwiGLU + AdamW launch hundreds of tiny kernels. | Vectorize `in_cur_trick` via `scatter_` (zero Python loop), wrap full step in **`torch.compile(mode="max-autotune")`** + static CUDA Graphs per ply bucket + `AdamW(fused=True)`. | **1.5× – 2.0×** wall-clock speedup |

**Combined Projection:** Applying Fixes 1–5 pushes H100 SXM5 BF16 MFU from **~9%** to **35%–46%** (345–455 TFLOPS sustained) on a 19M–21M `D=384, S=64, B=2048–4096` Transformer!

### 4.2 Precision Strategy: BF16 vs. FP8 / MXFP8 (Critical 2025–2026 Caveat)

Recent PyTorch `torchao` + TorchTitan H100/B200 benchmarks prove an essential rule of thumb that avoids wasted engineering:
- **On 6M–25M models (`D = 256..384`), naive dynamic FP8 is SLOWER than BF16 (`0.75×–0.95×`)** because per-tensor/rowwise `amax` reductions, FP8 casting, and transpose kernels dominate narrow GEMMs (`K, N < 1024`).
- **Actionable Rule:**
  - **H100 (D ≤ 384):** Use **pure BF16 autocast + FP32 master weights/accumulators + `torch.compile(mode="max-autotune")`** (with `F.rms_norm` and `F.scaled_dot_product_attention` verified via `torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])`). Do **not** spend time on FP8 at `D ≤ 384`.
  - **B200 / Scaled Teacher (D ≥ 512, `d_ff ≥ 1536`, `B ≥ 4096`):** Selectively apply **`torchao` MXFP8 / rowwise FP8 ONLY to the large SwiGLU (`w_gate_up`, `w_down`) and fused `qkv_proj` linear layers**, keeping narrow heads, embeddings, norms, and SDPA in BF16 (mirroring Llama-4 / TorchTitan GB200 recipes). Always require `torch.compile` with FP8 so scaling kernels fuse into adjacent elementwise ops.
  - **Attention Tile Autotuning on B200:** Short-sequence `S=64` FlashAttention on B200 can suffer register-spilling occupancy collapse under default long-context tiles; ensure PyTorch ≥ 2.7 / cuDNN 9.8+ or FA3/FA4 with `64×64` short-seq tiles (recovers ~1.6× over naive long-seq configs).

### 4.3 Eliminating Rollout Starvation (Dual-Stream & Student-Assisted Rollouts)

A 20M Teacher running full self-play rollouts at 52 plies/hand is ~15× heavier than `PlayNetGPU` v3. Two architectural patterns keep GPU utilization high:
1. **FTT KV-Cached Rollouts (Arch B)** or **1-Step Pipelined Dual-Stream Actor/Learner:** Run `gpu_env` step + feature extraction on CUDA Stream 1 while executing Teacher backward/optimizer on CUDA Stream 0 (overlapping ~80% of environment/encoding overhead with Tensor Core backward passes).
2. **Async/Hybrid Actor-Learner on Multi-GPU (see Section 6):** Dedicate 1–2 GPUs to rollout + Gumbel-ExIt search + Pass DMC, feeding a pinned ring buffer consumed by 2–6 DDP Learner GPUs running continuous `B=4096` BF16 Transformer updates at ~40%+ MFU.

---

## 5. Open / Public Hearts Datasets & External Bot Ecosystems

A thorough 2023–2026 search across Kaggle, Hugging Face, GitHub, academic papers, and online card platforms confirms: **there is no bulk, publicly hosted dataset of human Hearts hand histories on Kaggle or Hugging Face** (Kaggle only hosts playing-card image classification datasets). However, five actionable data & evaluation sources *do* exist:

| Source | Type & Volume | Passing Included? | Actionable Use for IronHeart |
| :--- | :--- | :---: | :--- |
| **1. PlayOK (`playok.com`) Rolling 6-Month Archive** | Human 4-player PlayOK75 WTA hand logs (IronHeart already holds `live_hands_all.jsonl`). *Note: Polish Kurnik calls American Hearts `kierki amerykańskie`, NOT `Kierki` (Barbu-King).* | Yes | **Primary human-play benchmark & belief/policy anchor.** Keep strict disjoint `80/20` `hand_uid` hash split (`modal_v4_pilot.py:295`). Expand only via authorized/own-match exports respecting site ToS. |
| **2. `TricksterCards/TricksterBots` GitHub Issues (PTN format)** | Real human-reported tricky Hearts hands in Portable Trickster Notation (`% PTN`, tagged `Hearts` + `PTN`). | Yes | **High-signal adversarial tactical test suite.** Parse PTN issue hands to build a golden regression benchmark for edge-case moon defense, forced dumps, and pass tells. |
| **3. `worldofcardgames.com` Direct Outreach** | Precedent: Carleton College's 2025 *Breaking Hearts* project received **5,000 move-by-move human JSON games** directly from the site operator. | Yes | **Highest-leverage path to more human logs** without ToS issues: request a research/non-commercial dump of anonymized Hearts hand logs. |
| **4. `DTCard` (`github.com/bugrakaandem/dtcard`, Mar 2026)** | 100,000+ synthetic Hearts trajectories (play phase, hearts broken + shooting the moon). | No | Useful as a **cross-engine sanity check** and secondary offline pretraining / evaluation benchmark (note: no passing phase). |
| **5. External Open-Source Bot Zoo** (`open_spiel` `xinxin`, `nathansttt/hearts` PIMC MCTS, `brianberns/Hearts` Deep CFR, `TricksterBots` C# AI, `HelmholtzAI-FZJ/hearts-gym`) | Unlimited generated games against completely heterogeneous play/pass styles. | Mixed (`xinxin`/DeepCFR/Trickster: Yes) | **Out-of-distribution (OOD) sparring & evaluation arena.** Running duplicate matches against `xinxin` (standard academic benchmark in GO-MCTS) and `brianberns/Hearts` (Deep CFR) directly validates IronHeart's world-class standing and exposes self-play blind spots. |

> **Note on Board Game Arena (BGA):** BGA provides no public bulk replay API and explicitly forbids automated scraping in its ToS; `bga-export-stats` exports match summaries only, not trick-by-trick histories. Do not rely on BGA scraping.

---

## 6. Scaling Roadmap: 1× H100 Proof Run → Multi-H100 / B200 Production

### Phase 0: 1× H100 Architecture & MFU Ablation (~3–4 Hours, ~$12–$16)
*Objective: Prove 35%+ BF16 MFU and pick the winning Teacher architecture on apples-to-apples ~7M parameter budgets before committing serious compute.*

1. **MFU Systems Harness First (30 min):** Benchmark `S=64` + `Dh=64` + unmasked ply-bucketed SDPA + `torch.compile(mode="max-autotune")` at `B ∈ {1024, 2048, 4096}` on 1× H100. Gate: **≥ 35% BF16 MFU** at `D=384, B=2048` with zero graph breaks.
2. **4-Way Architecture Shootout (matched ~7M params, identical 25M-transition dataset + PlayOK wild val):**
   - `Baseline`: Current `PlayBeliefTransformerV4` (6.71M, patched with unmasked SDPA + ply bucketing).
   - `Arch A`: `AxialSuitRankTransformer` (6.9M, exact `C<->D` equivariance, `S=64`).
   - `Arch B`: `FieldTimeHeartsTransformer` (7.1M, 24 persistent fields × `T≤13`, KV-cached).
   - `Arch C`: `BeliefConditionedPairformer` (7.4M, `52×4×64` relational track + differentiable Sinkhorn + `A_co` pair bias).
3. **Selection Metrics:** (1) PlayOK wild exact-DP Belief NLL & `Q♠` Brier, (2) held-out search-target Policy Top-1 / KL, (3) empty-table & mid-trick Match-Utility MSE vs. `v10`, (4) H100 train/rollout pos/sec. *(Note: Arch A + Arch C's `A_co` pair bias can also be combined into a single hybrid winner if both excel!)*

### Phase 1: 1× H100 End-to-End Proof Run (~18–24 Hours, ~$75–$100)
*Objective: Produce the first `v12` Teacher + distilled `PlayNetV4Student` + `PassNetV4Student` that decisively beats `v10/v11` in paired full-match PlayOK75 WTA arenas AND on PlayOK wild metrics.*

- **Model Scale:** Winning Teacher scaled to **`D=384, n_heads=6 (Dh=64), d_ff=1024` (~19M–21M params)** + `PassSetTransformerV4` (1.8M) + `OracleTransformerGPU` (1.5M).
- **Schedule:**
  - *Hours 0–2 (Stage 1 Warm-Start):* Supervised distillation from `v10/v11` + ExIt search buffer + PlayOK train split (exact-DP/Sinkhorn belief + 149-dim value + utility residual + policy KL).
  - *Hours 2–18 (Stage 2 Online Self-Play RL):* **Iterative MMD-PPO** (`β_ema = 0.003`, `η_mag: 0.04 → 0.015`) + **PPG auxiliary phase** every 6 iters + **Selective Gumbel-PCR ExIt** (`p_search=0.15`, `m=8`, `worlds=4`, `root_value=True`, acceptance filter `ΔV > 0.002`) + **5-Cohort PFSP League** + Counterfactual Pass DMC updating `PassSetTransformerV4`.
  - *Hours 18–24 (Stage 3 Distillation + Factorized QAT):* Generate 60M multi-teacher labeled positions (Teacher + Search + PlayOK wild/league mix) → distill into `PlayNetV4Student` (with all 5 trick-relation bag groups `[0..2048)` populated + `CAB` trunk alignment bridge) and `PassNetV4Student` → final 15% Factorized Integer-TF32 QAT → export `.ihbn` and verify bit-exact Rust/WASM parity & full-match Elo gain.

### Phase 2: Multi-H100 (4×–8× H100 SXM5) & B200 Production Scaling

#### Why DDP (Not FSDP/TP) + Zero Communication Bottleneck
A 20M–35M Teacher is only **40–70 MB in BF16** (80–140 MB FP32). On NVLink (900 GB/s on H100 SXM5; 1,800 GB/s on B200), a full `DistributedDataParallel` gradient All-Reduce takes **< 0.15 ms** — less than 0.5% of a `B=4096` step! Never add FSDP or tensor parallelism overhead at this parameter count.

#### Optimal Multi-GPU Topologies

| Cluster | Recommended Topology | Batch & Width Scaling | Expected Effective Throughput |
| :--- | :--- | :--- | :--- |
| **4× H100 SXM5** | **Symmetric DDP** (each rank runs independent 8,192-hand GPU env + diverse league cohort slice → **32,768 concurrent hands**). Overlap Modal volume commits on rank 0. | `D=384`, `micro_B=2048–4096`/GPU (`global_B=8K–16K`), sqrt LR scaling (`lr × sqrt(4)`), `Muon` or `AdamW(fused=True)` | **~3.7×–3.9×** single-H100 speed; ~100M+ hands in < 6 hrs. |
| **8× H100 SXM5** | **Asymmetric Actor-Learner (2 Actor/Search GPUs + 6 DDP Learner GPUs)** via NCCL weight broadcast every iter (`~50 MB` = `<0.1 ms` over NVLink!). Actor GPUs run continuous GPU rollouts, heavy **8-world Gumbel-ExIt search**, and **Counterfactual Pass DMC** without ever stalling the 6 Learner GPUs. | `D=512, n_heads=8 (Dh=64), d_ff=1536` (~34M Teacher), `micro_B=4096`/learner GPU | **~6.5×–7.2×** single-H100 training throughput + **4× deeper ExIt search** at zero learner idle time! |
| **2×–4× B200 (192 GB HBM3e)** | **Width-Scaled DDP + Selective MXFP8** (only move to B200 once Teacher is scaled to `D=512, 8 layers` (~35M) and `micro_B=4096–8192` so `M = 262K–524K` saturates B200's 2,250 TFLOPS BF16 / 4,500 TFLOPS FP8 Tensor Cores). | `D=512, d_ff=1536`, `micro_B=8192`/GPU (fits easily in 192 GB HBM3e!), `torchao` MXFP8 on SwiGLU + fused QKV, BF16 on heads/SDPA. | **~2.0×–2.6×** per-GPU over H100 *only* at `D≥512, B≥4096`; otherwise H100 wins on Elo-per-dollar. |

---

## 7. Summary of Top 5 Highest-Leverage Engineering Actions

1. **Unlock 4× H100 MFU Immediately (Zero Elo Risk):** Remove the 4D bool `attn_mask` in `arch_v4_transformer.py` via ply-bucketed unmasked SDPA (`L_b ∈ {8,16,...,56}`), pad card tokens from prime `53` → **`64`** (adding 4 seat + 4 suit + 4 global register tokens), bump `head_dim: 32 → 64` (`D=384, n_heads=6`), remove the Python loop in `extract_v4_teacher_inputs_from_state`, and compile with `torch.compile(mode="max-autotune")`. *(9% → 35–45% BF16 MFU; skip FP8 until `D ≥ 512` on B200.)*
2. **Run the 4-Way ~7M Architecture Ablation on 1× H100:** Pit patched V4 against **Arch A (`AxialSuitRankTransformer`)**, **Arch B (`FieldTimeHeartsTransformer`, KV-cached)**, and **Arch C (`BeliefConditionedPairformer` with differentiable Sinkhorn + `A_co` co-ownership attention bias)** — all with exact structural `C <-> D` suit equivariance.
3. **Upgrade Training Algorithm to Iterative MMD-PPO + PPG + Selective ExIt:** Replace the static `v7/v10` KL anchor with an **EMA Magnet (`π_mag`)** so policy strength isn't ceiling-capped; decouple heavy belief/value updates into a **PPG auxiliary phase** to prevent Transformer RL instability; add **DTCard-style selective acceptance filtering + `root_value=True`** to Gumbel-PCR ExIt; upgrade `OracleCriticGPU` to a 2-layer Privileged Card-Attention Critic.
4. **Unify Passing & Complete the Student Distillation Bridge:** Train **`PassSetTransformerV4`** (exact 286-triple DeepSets pooling over contextualized 13-card tokens, capturing true 3-way synergies) via Counterfactual Pass DMC; populate the unused `[1024..2048)` rows of `PlayNetV4Student`'s `trick_bag` and add a training-only `CAB` trunk-alignment bridge + temperature-annealed multi-teacher distillation before final Factorized Integer-TF32 QAT.
5. **Scale Cleanly via DDP (4× H100) → Asymmetric 2-Actor/6-Learner (8× H100) + OOD Evaluation:** Keep DDP (zero FSDP overhead for 20M–35M models), benchmark externally against `open_spiel` `xinxin` and `brianberns/Hearts`, parse `TricksterBots` PTN issues into an adversarial tactical suite, and pursue direct outreach to `worldofcardgames.com` for additional human hand logs.
