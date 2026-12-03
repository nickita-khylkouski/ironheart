# IronHeart v5 · Wave 2 and Wave 3 implementation spec

Build **one canonical observation encoder, three separately loadable networks, and one search extension**. Use exact constrained joint likelihood for belief training. For value, predict who takes the queen and how the thirteen hearts split, with four explicit moon outcomes. For search, spend the second ply only where independent particles repeatedly produce the same observable next decision.

I verified that the project venv runs **PyTorch 2.15.0 with MPS available**. I also ran the belief DP below on MPS and compared its loss and gradients with exhaustive CPU enumeration. I made no file edits. The model sizes below follow from the proposed layouts. The Rust/WASM latency limits and matched-clock playing-strength gain are **acceptance tests**, not measured results.

## 0. Integration contract for all builders

| Item | Contract |
|---|---|
| Card ID | `13*suit + rank`, suits `C,D,S,H`, ranks `2..A` encoded `0..12`. `2♣=0`, `Q♠=36`. All bitboards use bits `0..51`. |
| Seat order | Network seat `r=(absolute_seat-my_seat)&3`. Relative seat zero is always the observing player. Convert back to absolute seats at the utility boundary. |
| Pass direction | Existing discriminants `Left=0, Right=1, Across=2, Hold=3`. Recipient offsets `+1,+3,+2,none`. A hold hand has no pass decision. |
| Score convention | Start-of-hand match scores are signed `i16`. Captures within the current hand are raw, unsigned heart counts and queen ownership. Use the **merged Wave 1** rules/objective adapter for converting a raw terminal outcome to utility. For PlayOK this includes the unscaled 75-point target, pairwise objective, and `−26` moon rule. |
| Utility scale | Expose `U01(scores, raw_points, target, rules) -> [f32;4]` with each component on `[0,1]`. Normalize once at this adapter using the Wave 1 objective’s documented range. All thresholds, temperatures, labels, and reported differences below use this scale. |
| Information boundary | Network entry points accept an observation owned by one player. Ground-truth other hands and future captures are label-only. An opponent policy call receives that opponent’s observation. |
| Rules identity | Shards, checkpoints, exported weights, cache keys, and arena results carry the same rules/objective ID. Reject a mismatch at load. |

The checkout I inspected still had unsigned scores and the older moon treatment in its main utility source. Bind to the Wave 1 adapter after integration. Also, `initial_hand` is pre-pass in a real `HandState` and reconstructed as post-pass in the current advisor/PIMC paths. **Exclude that field from all three encoders.** The current hand, own played cards, and known inbound/outbound triples supply the information with consistent semantics. [Card encoding](/Users/nickita/projects/t3-personal/outputs/ironheart/src/core/card.rs) · [PlayerView](/Users/nickita/projects/t3-personal/outputs/ironheart/src/core/belief.rs:15) · [Advisor reconstruction](/Users/nickita/projects/t3-personal/outputs/ironheart/src/api.rs:418) · [Utility entry point](/Users/nickita/projects/t3-personal/outputs/ironheart/src/core/utility.rs:309)

## 1. Wave 2A · Exact constrained neural belief

### 1.1 Canonical input and network

Use the same logical observation for belief and play. Store it packed on disk as specified in §4. Expand only the current minibatch. The following arrays are categorical integers, so there is no `[B,52,52,4]` one-hot history tensor.

**Card fields** are `uint8[B,52,7]`, in ascending card ID order.

| Column | Value |
|---|---|
| 0 | `1` if in my current hand |
| 1 | `1` if in my known outgoing triple, including cards subsequently played |
| 2 | `1` if in my known incoming triple, including cards subsequently played |
| 3 | Public play ordinal `1..52`, or `0` if unplayed. Includes the current incomplete trick. |
| 4 | Relative player who played it, encoded `1+r`, or `0` if unplayed |
| 5 | `1` if currently legal for me. All zero at pass time. |
| 6 | Three-bit possible-owner mask for currently unseen cards. Bit `j` corresponds to relative seat `j+1`. A known outbound card gets its singleton mask. Zero for my cards, played cards, and pre-pass observations. |

**Global fields** are `uint8[B,54]`, in the following order. This gives **418 logical fields** per observation.

| Offsets | Values |
|---|---|
| `0..7` | Four signed match scores in relative order. For each, `u=i32(score)+32768`, emit low byte then high byte. This is lossless across the entire `i16` range. |
| `8..9` | Target as two little-endian `u16` bytes |
| `10..25` | Public void bits, relative-seat-major then suit |
| `26..29` | `only_penalty_trick0` bits by relative seat |
| `30..33` | Remaining hand sizes `0..13` |
| `34..37` | Raw points in **completed** tricks by relative seat, `0..26` |
| `38..41` | My current suit counts, `C,D,S,H`, each `0..13` |
| `42..53` | `phase` (`0=pass,1=play`), `pass_dir`, relative current trick leader, `trick_idx` (`0..12`), `trick_len` (`0..3`), `hearts_broken`, `outbound_known`, `inbound_known`, `rules_id`, relative first-trick leader, current winning relative seat, current table points (`0..16`) |

For the three seat-valued globals use `4=unavailable`. Current table points are zero for an empty trick. Before the pass, leader and winner fields are unavailable, `trick_idx=trick_len=0`, hand sizes are 13, and both private-pass availability flags are zero. In particular, do not expose who held `2♣` before simultaneous passing. On hold, both pass sets are known empty. On a non-hold play observation, an omitted triple is **unknown**, distinguished from an observed triple by its availability flag. V1 uses one rules ID per checkpoint, validated as metadata and encoded as global category zero in the checkpoint.

Use one **sparse embedding accumulator** of width `D`. Four binary card planes emit a row only for each set bit. A nonzero domain mask emits `(card,mask-1)`. Each played card emits **one joint row** indexed by `((card*52 + ordinal-1)*4 + relative_actor)`. This preserves the exact actor and chronology, including which card was played before a void became public. Every global field contributes one categorical row, including its zero category. Table order is binary planes `0,1,2,5`, then domain, joint history, then globals in offset order. Within a table use the displayed index order. Each global has its own table of `max_encoded_value+1` rows.

Define `CReLU(x)=min(1,max(0,x))`. The belief net is:

```text
embedding sum + bias [64] → CReLU
Linear(64,192)            → CReLU
Linear(192,128)           → CReLU
Linear(128,156)           → reshape [52,3]
```

All linears have bias. The last layer outputs finite, unrestricted `f32` log-potentials. The joint history table alone uses `52*52*4*64 = 692,224` INT8 bytes. The complete belief model is under **1.1 MB**, including metadata and scales. In Rust, evaluate the network and build the DP **once per root observation**, then draw any number of worlds from it.

### 1.2 Feasible assignments and exact Rust sampler

Return `Result<PreparedBelief, InconsistentObservation>`. Validate disjoint hands/history, unique plays, correct public turn order, known pass cards played by their recipients, and remaining sizes. Reconstruct public void and trick-zero evidence through the engine’s rules. On a complete history, compare reconstruction with supplied public flags. Check a locked card against all hard restrictions **before** removing it from the pool. The current sampler contains a permissive path for malformed advisor input. The neural sampler must surface that error because relaxing a hard constraint changes its distribution. [Current sampler](/Users/nickita/projects/t3-personal/outputs/ironheart/src/search/sampler.rs:223) · [Rule deductions](/Users/nickita/projects/t3-personal/outputs/ironheart/src/core/game.rs:175)

1. Set `base[my]=my_hand`. Lock each still-unplayed known outbound card to its recipient. If the opening leader is publicly known and `2♣` is still unplayed, lock it to that leader as well. Coalesce identical locks. Reject conflicts, negative residual capacity, or an observed trick-zero penalty-only player locked to a non-penalty card.
2. Let `c[j]=hand_sizes[opp[j]]−popcount(base[opp[j]])`, with opponents in relative order. List remaining unseen, unlocked cards in ascending ID order as `u[0..N)`. Require `N=c[0]+c[1]+c[2]`. Forbid an edge if the seat is void in the suit, the seat has the penalty-only restriction and the card is non-penalty, or the residual capacity is zero.
3. Write `l[t,j]=net[u[t],j]` for allowed edges and `−∞` otherwise. The model assigns each feasible world probability proportional to `exp(sum_t l[t,owner[t]])`. This distribution is exact **for the learned unary-potential model**. It does not express arbitrary residual correlations between particular pairs of cards.
4. Allocate `F[N+1][c0+1][c1+1]` as contiguous `f32`, last index fastest. `F[t,a,b]` is log total weight after allocating `t` cards with counts `a,b,t−a−b`. Initialize all cells to `−∞` and `F[0,0,0]=0`. A node exists only if all three counts are within their capacities. For `t=1..N`:

\[
F[t,a,b]=\operatorname{LSE}\left(
F[t-1,a-1,b]+\ell_{t-1,0},\
F[t-1,a,b-1]+\ell_{t-1,1},\
F[t-1,a,b]+\ell_{t-1,2}
\right).
\]

   An invalid predecessor contributes `−∞`. Compute `m=max(v)`; if `m==−∞`, return `−∞`. Otherwise return `m+ln(sum(exp(v−m)))`. Set `logZ=F[N,c0,c1]`. An unreachable final cell is an input error. With `N=0`, `logZ=0` and sampling returns the base hands.

5. Start backward sampling at `(N,c0,c1)`. Recompute the three predecessor log weights exactly as in the recurrence. Subtract their maximum, exponentiate, draw a categorical over the positive terms, give `u[t−1]` to that opponent, decrement the applicable counts, and continue. Use the last positive term as the rounding endpoint. Return each independently drawn world with `weight=1`. Deduplication downstream sums multiplicities.

Preparation takes `O(N(c0+1)(c1+1))`; each additional world takes `O(N)`. The worst-case DP is `40*14*14*4 = 31,360` bytes. This has **zero deal rejection**, including near the endgame. Reuse caller-owned scratch in WASM.

### 1.3 MPS training objective and working vectorized DP

Train with **joint constrained NLL**,

\[
L=\log Z-\sum_t\ell_{t,y_t}.
\]

The gradient for each free card and owner is `P(owner=j | constraints) − 1[y=j]`. Independent three-class CE is faster per batch, but spends capacity learning restrictions Rust already enforces. Training CE on *model-derived exact marginals* through autograd adds work because the marginals themselves depend on the DP. Joint NLL gives the desired marginal-minus-label gradient in one ordinary backward pass.

Bucket examples by **residual capacity triple**, which also fixes `N`. Validate true owner, allowed mask and exact counts on the CPU at shard ingest. Shapes are `logits[B,N,3]`, `allowed[B,N,3] bool`, `owner[B,N] int64`; `caps` is a Python triple. Keep the DP in `float32`. This is the implementation I checked on MPS:

```python
import torch
import torch.nn.functional as F

def constrained_nll(logits, allowed, caps, owner):
    B, N, _ = logits.shape
    A, C, D = caps
    x = logits.float()
    if N == 0:
        return x.sum()

    i = torch.arange(A + 1, device=x.device)[None, :, None]
    j = torch.arange(C + 1, device=x.device)[None, None, :]
    f = x.new_full((B, A + 1, C + 1), -torch.inf)
    f[:, 0, 0] = 0.

    for t in range(N):
        prev = torch.stack((
            F.pad(f, (0, 0, 1, 0))[:, :-1, :],
            F.pad(f, (1, 0, 0, 0))[:, :, :-1],
            f,
        ), -1)
        # pad defaults to zero; explicitly forbid those boundary edges.
        edge = torch.stack(torch.broadcast_tensors(
            i > 0, j > 0, (i + j) >= 0
        ), -1)
        z = (prev + x[:, t, None, None, :]).masked_fill(
            ~(edge & allowed[:, t, None, None, :]), -torch.inf
        )
        k = t + 1 - i - j
        live = torch.isfinite(z).any(-1) & (k >= 0) & (k <= D)
        # logsumexp([-inf,-inf,-inf]) has undefined backward derivatives.
        safe = torch.where(live[..., None], z, 0.)
        f = torch.where(live, torch.logsumexp(safe, -1), -torch.inf)

    truth = x.gather(2, owner.long().unsqueeze(-1)).sum((1, 2))
    return (f[:, A, C] - truth).mean()
```

Across five small capacity configurations, including zero-capacity axes and the empty pool, the largest absolute loss difference from enumeration was `2.39e−7`; the largest gradient difference was `7.83e−8`. A short local MPS timing at `B=128,N=39`, all edges allowed, measured **9.37 ms/batch** for joint forward/backward and **0.21 ms/batch** for independent CE. Those timings exclude the encoder, I/O, and optimizer. Hoist `edge` and the per-step capacity masks out of the training loop for production. [PyTorch 2.15 logsumexp](
https://docs.pytorch.org/docs/2.15/generated/torch.logsumexp.html)

Start with batch 256, AdamW `lr=1e−3`, weight decay `1e−4`, gradient norm limit `1`, five epochs, linear warmup over the first 2% of steps and cosine decay to `1e−4`. Select by held-out joint NLL per free card. Also report per-trick NLL and queen-owner Brier score. Use exact marginals from a validation-only forward/backward DP for calibration.

### 1.4 `.ihbn` weight ABI

Use this container for all three networks, differentiated by `model_kind`. All integers and IEEE-754 floats are **little-endian**. Offsets are absolute file offsets. File-size budgets below use decimal MB.

| Offset | Type | Meaning |
|---:|---|---|
| 0 | `[u8;4]` | ASCII `IHBN` |
| 4 | `u16` | Format version `1` |
| 6 | `u8,u8` | Model kind `1=belief,2=play,3=pass`; quantization `1` |
| 8 | `u32` | Observation schema `0x0005_0001` |
| 12 | `u32` | Rules/objective ID |
| 16 | `u32` | Architecture ID `0x0001_0000 + model_kind` |
| 20 | `u32` | Descriptor count |
| 24 | `u32` | Exact file length |
| 28 | `u32` | IEEE CRC-32 of bytes `[32..EOF)` |

Each descriptor is **32 bytes**: `id:u16, op:u8, reserved:u8, rows:u32, cols:u32, q_offset:u32, scale_offset:u32, bias_offset:u32, q_len:u32, reserved:u32`. Reserved fields are zero. Descriptors immediately follow the header. Align each payload start to 16 bytes using zero padding.

- `op=1` embedding bag stores row-major `i8[rows,cols]`, one `f32` scale **per output column** and one `f32` accumulator bias per column. Concatenate all input tables into this descriptor.
- `op=2` affine stores row-major `i8[out,in]`, one positive `f32` scale and one `f32` bias per output row. The pass pair table also uses this form, gathering selected output rows.
- Descriptor IDs increase from zero in network execution order. Belief uses `bag,linear1,linear2,owner`. Play uses `bag,linear1,linear2,policy,value`. Pass uses `bag,context,single,interaction,pair` as defined below. Architecture ID fixes expected dimensions and category ordering.
- Export per-channel `s=max(abs(W))/127`, `q=round_ties_even(W/s)` bounded to `[-127,127]`; an all-zero channel uses `s=1`. Embedding sums use `i32` before applying column scale and bias. Quantize a CReLU activation as `round_ties_even(127*x)`; an affine result is `bias + dot_i32(qw,qx)*s/127`. An output head stays `f32`.
- Rust loads with `include_bytes!`, checked arithmetic, explicit little-endian decoding, and bounds/shape/CRC checks. Disallow overlapping payloads, nonfinite scales/biases and nonpositive scales. A scalar reference kernel and SIMD kernel consume the same bytes. No inference framework is needed.

Use fake-quantized forwards with a straight-through gradient during the final epoch. Export golden intermediate accumulators, logits, and masked decisions **in the test fixture**, so a Rust mismatch can be localized to a layer.

## 2. Wave 2B · Play policy and factored hand-outcome value

### 2.1 Network

```text
canonical sparse bag, D=144 → CReLU
Linear(144,128)             → CReLU
Linear(128,96)              → CReLU
policy Linear(96,52)        → mask illegal cards before softmax
value  Linear(96,149)       → 5 outcome-class logits + 4*4*9 normal logits
```

The joint history embedding occupies **1,557,504 bytes**. The global tables, other card tables, trunk, heads, and scales bring this into the requested **1.5–3 MB** range. Most bytes belong to a sparse lookup table. A play evaluation touches one history row per played card and runs two small dense layers. Implement separate `policy_only()` and `policy_value()` paths. Rollout opponents use `policy_only()`.

### 2.2 Outcome distribution

There are **13 one-point hearts and one 13-point queen**. Predicting four independent end scores loses the exact sum, queen correlation, and moon behavior. Use the following normalized mixture instead.

1. First softmax classes are `normal, moon_by_0, moon_by_1, moon_by_2, moon_by_3`. A moon class is the single raw outcome `26*e_s`. Apply the public feasibility mask described below.
2. For normal outcomes index the 144 logits by `((w*4+q)*9+k)`. Here `w` is the winner of the current **bundle of tabled penalties**, `q` is the final queen captor, and `k` selects a distribution for the remaining hearts. Let `h[4]` be completed-trick hearts captured. Derive `h` and captured queen identity directly from completed trick cards and winners.
3. If the table contains any penalties, assign **all tabled hearts** to `w`. Candidate `w` seats are the current winning seat and seats yet to play. If the observing player is among the remaining actors, their known legal cards can further eliminate an impossible win. V1 may use the larger public candidate set consistently in Python and Rust. If no penalty is on the table, use the single dummy index `w=0` and assign nothing. A completed queen fixes `q`; a tabled queen requires `q=w`; an unplayed queen permits all four. In the final trick all remaining penalties go to its winner, so bundle **all** uncaptured penalties together and allow every still-possible winner, including all four before the lead.
4. Write `b=h+tabled_hearts*e_w` after bundling, `R=13−sum(b)`. The nine fixed heart distributions `p_k` are: one uniform `(¼,¼,¼,¼)`; four with one seat at `.70` and the others at `.10`; four with one seat at `.04` and the others at `.32`. Index uniform first, heavy seats `0..3`, then light seats `0..3`. Draw `d ~ Multinomial(R,p_k)`. The raw outcome is `b+d+13*e_q`.
5. Within each normal component, condition out moons. Let `M[b,q,k]` be the probability of a non-moon under the multinomial. Mask a component if `M=0`. Softmax the 144 logits over remaining components. Mask `normal` if none survive. A moon for seat `s` is feasible precisely when at least one allowed `(w,q)` has `q=s`, all committed hearts in `b` belong to `s`, and the remaining hearts can all go to `s`. Compute moon eligibility **before** masking normal components. If all penalties are awarded, directly return the single known outcome.
6. The predicted probability of a labeled normal outcome with queen captor `q*` and heart counts `H*` is

\[
P(\mathrm{normal})\!
\sum_{w,k:\,q=q^*}
\alpha_{wqk}
\frac{\mathrm{MultPMF}(H^*-b;R,p_k)}{M[b,q,k]}.
\]

   Invalid negative counts or count sums contribute zero. Train `−log P` with `logsumexp` and a `log_factorial[0..13]` table. A labeled moon uses only its class NLL. Store the true queen captor in the label even when the raw totals alone would permit two interpretations.

This is a distribution over **whole four-seat outcomes**. It gives individual probabilities for all four moons, allows dispersed and concentrated normal hands, and preserves already awarded points. The multinomial mixture approximates future trick correlations. Its calibration, particularly at score thresholds, is an explicit validation metric.

### 2.3 Exact and fast composition with `utility.rs`

Precompute the expected utility of each fixed normal component **once per start-of-hand score tuple, target, rules ID, and utility-table version**. This removes terminal-outcome enumeration from the hot evaluation.

For all `b∈N⁴` with `sum(b)≤13`, queen captor `q`, and component `k`, cache one scalar `M` and one vector `G[4]`. At `sum(b)=13`:

```text
raw = b + 13*e_q
M = 0 if raw is a moon, else 1
G = M * U01(start_scores, raw, target, rules)
```

For smaller sums, fill in **descending** `sum(b)` order:

\[
(M,G)[b,q,k]=\sum_{s=0}^3 p_k[s]\,(M,G)[b+e_s,q,k].
\]

There are `C(17,4)=2,380` heart-count states. The complete cache is `2380*4*9*5*4 = 1,713,600` bytes in working memory, separate from the model file. Evaluate terminal utility just once per `(b,q)` and reuse across `k`. Enumerate tuples by increasing total, then lexicographic `(b0,b1,b2)`; generate a small static index/successor table. Store the cache in **absolute seat order** and rotate heavy/light component indices as well as seats when querying from another perspective. Cache the four explicit moon utilities alongside it.

At inference:

\[
V=P_N\sum_{wqk}\alpha_{wqk}\,G[b,q,k]/M[b,q,k]
  +\sum_s P_{\mathrm{moon},s}U01(S,26e_s,T,\mathrm{rules}).
\]

This is the exact expectation under the predicted distribution and the Wave 1 utility adapter, including terminal ties and threshold crossings. Applying utility to expected scores would give a different result. Build the cache when start-of-hand scores arrive. In the advisor, retain the current cache across calls. Report cold build time separately **and charge it to the clock if a timed request triggers the build**.

Test against brute enumeration of all residual heart allocations at randomly chosen `b,q,k`, especially `R=0`, tabled queen plus tabled hearts, a captured queen with exactly 13 raw points on another seat, and negative scores near match termination.

## 3. Wave 2B · The 286-pass ranker

Give the ranker the pre-pass observation only. Use its own width-64 bag containing the 52 hand rows and the 54 global field tables in the same order as §1.1. All thirteen decision cards appear exactly once. Encode the hand once:

```text
bag[64] → CReLU → Linear(64,128) → CReLU = z
single       Linear(128,52)        → a[card]
interaction  Linear(128,16)        → g[16]
pair         Linear(128,3*1326)    → gather only 78 rows for this hand/direction
```

For global card IDs `i<j`, `pair_id=j*(j−1)/2+i`. Pair row is `dir*1326+pair_id`. The selected pair score is its affine dot with `z`, including row bias. These weights occupy `3*1326*128 = 509,184` bytes. The complete ranker fits **0.5–1 MB**. Compute 78 pair dots, three small heads including the context projection, and 286 scalar combinations. **Do not multiply the entire pair matrix.**

Enumerate triples lexicographically by **position in the ascending 13-card hand**, with nested loops `i=0..10`, `j=i+1..11`, `k=j+1..12`. This order is the record and inference ABI. Score triple `T` with:

\[
s(T)=\sum_{c\in T}a_c+\sum_{\{c,d\}\subset T}b_{cd}+g^\top f(T).
\]

The 16 interaction features below are binary, calculated from original hand `H`, passed set `T`, and `K=H\T`. Precompute suit and rank masks.

| Indices | Exact definition |
|---|---|
| `0..3` | Per suit, `count_H>0 && count_K==0` |
| `4..7` | Per suit, `count_H>=2 && count_K==1` |
| `8` | `Q♠∈K && count_K(spades below Q)==0` |
| `9` | `Q♠∈K && count_K(spades below Q)==1` |
| `10` | `Q♠∈T && T contains K♠ or A♠` |
| `11` | `Q♠∈T && T contains a spade below Q` |
| `12` | `K♠∈T && A♠∈T` |
| `13` | `T contains at least two hearts` |
| `14` | `T contains at least two of A♥,K♥,Q♥` |
| `15` | `All three passed cards have the same suit` |

Tie-break by the lower triple index. Hold returns no pass action. Benchmark **all 286 scores and the best index**, including feature construction, with one native/WASM call per hand.

## 4. Wave 2 data and Expert Iteration

### 4.1 `ironheart gen-data` binary ABI

Use homogeneous, fixed-stride, uncompressed `.bin` shards. This permits Rust streaming writes, Python `mmap`, random minibatches and independent MacBook generation. All multibyte fields are little-endian. Suggested CLI:

```text
ironheart gen-data --kind belief|value|play|pass --generation G
  --first-game I --games N --seed S --teacher CHECKPOINT
  --rules playok75 --workers W --out DIRECTORY
```

**64-byte shard header**, in order: `magic[4]="IHDS"`, `version:u16=1`, `kind:u8` (`1,2,3,4` in CLI order), `endian:u8=1`, `schema:u32`, `rules_id:u32`, `stride:u32`, `generation:u32`, `records:u64`, `run_seed:u64`, `teacher_digest[16]` (first 16 bytes of SHA-256 over the frozen teacher manifest), `payload_crc32:u32`, `reserved:u32=0`. Exact length `64+records*stride`. Each worker owns a unique range of global game IDs and one temporary shard. Finish header and checksum, flush, then rename. Seed by `(run_seed,game_id,stream_id)` independently of worker count.

**128-byte common observation record:**

| Offset | Type | Contents |
|---:|---|---|
| `0` | `u64` | Global duplicate-match family ID, shared by all rotations |
| `8` | `u32` | Hand index within match |
| `12` | `u8[4]` | Phase, absolute POV seat, pass direction, flags (`bit0=out_known, bit1=in_known, bits2..3=rotation`) |
| `16` | `i16[4]` | Start scores in relative order |
| `24` | `u16,u8,u8` | Target, relative opening leader (`255` unavailable), public play count `L` |
| `28` | `u8[4]` | Public void bitmasks in relative order |
| `32` | `u8` | Four public penalty-only flags packed by relative seat |
| `33..39` | bytes | Zero |
| `40,48,56` | `u64` each | Own current hand, known outgoing set, known incoming set |
| `64..115` | `u8[52]` | Played card IDs in exact order, then `255` padding |
| `116..127` | bytes | Zero |

Reconstruct actors from opening leader, clockwise plays, and each resolved trick winner. At `L=0` in play phase the opening leader is the public leader. Replay derives captures, table, hand sizes and heart-breaking. Validate the record against the redundantly stored hard flags. Keep the observation decoder independent of the label decoder.

**Label suffixes** start at byte 128:

| Kind | Suffix | Stride |
|---|---|---:|
| Belief | `u64[3]` actual remaining opponent bitboards in relative order, including locked cards | `152` |
| Value | `u8[4]` final hearts captured in relative order, `u8` queen captor, three zero bytes | `136` |
| Play | `u64` legal mask, `u16` equal world count, `u16=0`, `f32[52]` mean utilities, four zero bytes. Illegal entries zero and always masked. | `352` |
| Pass | `u16` equal world count, `u16=0`, `f32[286]` mean utilities, four zero bytes | `1280` |

### 4.2 Teacher and targets

**Keep the teacher’s action-selection budget independent of the labeling budget.** The existing PIMC racer legitimately prunes challengers during play. Its survivor counts and reconstructed loser values are unsuitable as full-action training labels. [Current CRN racer](/Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs:575)

- **Belief rows:** use actual self-play deals. The observation ends immediately before the labeled decision. Split families before extracting positions. Use a mix of Wave 1 opponents and frozen previous-generation opponents to avoid fitting one discard style.
- **Play-policy rows:** preselect labeling positions by a seeded hash of family, hand, seat and play ordinal, independently of race outcome. Evaluate **every legal card** on the same 32 fresh worlds with the same frozen continuation and complete budget. Disable equivalent-card pruning for this label path. Targets are masked `softmax(mean_U01 / 0.025)`. Minimize target-to-policy cross-entropy. Skip forced moves for policy loss.
- **Pass rows:** select a smaller fraction of pre-pass states; evaluate **all 286** triples on the same 16 fresh pre-pass deals. Opponents select their passes from their own original hands before learning our candidate. Reuse those opponent triples across all 286 counterfactuals. Apply passes simultaneously, find the new `2♣` leader, and continue. Target `softmax(mean_U01 / 0.025)` across the 286. Use more states or raise the fixed world count after measuring label variance. Fixed coverage removes racer pruning bias; finite-world softmax targets still have sampling noise.
- **Value rows:** from a selected real state, finish the hand with a frozen continuation and save the actual hearts and queen captor. For the search backoff below, define that continuation as **greedy masked policy for the focal seat** and **masked policy sampled at temperature 1 for other seats**. At generation zero use a frozen Wave 1 rollout policy, then refresh value labels against the frozen neural continuation before enabling Wave 3. The labels are final captures, never transformed match scores.
- **CRN:** key randomness by family, hand, labeling root, world, absolute actor, public play ordinal and purpose. Candidate actions share the same uniforms for corresponding policy draws. Fresh label worlds have a different stream from the production racer and exclude privileged access to the actual hidden deal. When using a DD leaf, all candidate/world cells receive the same declared solver cap and timeout continuation.
- **Opponent pass-memory dropout:** on play-policy training rows of non-hold hands, choose one of the four masks `(know_out,know_in)` uniformly for half the rows and retain full visibility for the other half. Clear hidden card sets and recompute card domains whenever an outgoing triple is hidden. For these masked-input rows, supervise the actor’s action distribution by averaging full-information-*view* teacher targets over examples as ordinary distillation. This trains the partial-memory opponent model used in search. Belief validation and primary root policy validation use full legally available private evidence.

Start with **1M belief observations**, **250k value**, **100k fully labeled play**, **5k fully labeled pass**. These are launch budgets, especially for the expensive all-triple teacher. Report CPU-hours and effective labels per second before scaling. Grow belief toward 5M if held-out NLL improves. Share neither game IDs nor duplicate rotations across splits: hash family ID into `90/5/5` train/validation/test, with a different master seed for final arena matches. Use the MacBook for disjoint CPU generation ranges and the Mini for MPS training. Do not have two machines append to one shard.

Train `ml/train_nnue.py --kind play` with equally sized policy and value minibatches and `L=mean(policy_CE)+mean(outcome_NLL)`. Train `--kind pass` with pass CE alone. Start with the optimizer schedule from §1.3. Select play checkpoints using validation outcome NLL and full-action expected teacher regret; select pass checkpoints by expected teacher regret of top-1 and recall of the teacher’s best action in top-8. Refresh data once per frozen generation. Keep the held-out arena out of checkpoint selection.

## 5. Wave 3 · Selective next-decision information-set search

The second ply is **our next decision**, even if we win the current trick and immediately lead. There can be **zero to six intervening opponent plays**. Searching exactly four card plays misses both cases.

### 5.1 Observation identity and opponent simulation

Prepare root belief once. For each root candidate `a` and world `i`, clone that world, play `a`, then advance until the hand resolves or `current_player()==my`. Simulate each intervening opponent using `policy_only()` from their own hand and public history. Supply only supported private pass evidence. The existing determinized-state builder knows our outgoing and incoming edges and their counterparties. For each simulated opponent, expose whichever of its incoming/outgoing edges those facts establish; mark the other edge unknown. This defines a trained, partial-memory approximation to opponent behavior. Do not feed the synthetic `initial_hands` or treat placeholder empty triples as observed. [Determinized state builder](/Users/nickita/projects/t3-personal/outputs/ironheart/src/search/pimc.rs:172)

Within a root invocation use the following exact bucket key:

```text
(root_candidate_card, event_count, ordered[(relative_actor, card_id)])
```

Events are all opponent plays **after** `a` and **before** our next turn. Root prefix and our private evidence are fixed throughout this map. This tuple uniquely determines completed winners, new trick leader, ordered partial trick, voids, captures, our remaining hand and our next legal mask. Use structural equality after hashing. A compact representation is one byte per actor/card event, `actor*52+card`, plus candidate and length. If maps persist across roots, include the full canonical root observation in equality. For debug builds, assert equal replayed public state and own legal mask in every bucket.

### 5.2 Root screening, shared action selection, and backoff

Use independent random streams `screen`, `occupancy`, `fit`, and `evaluate`. Worlds are iid neural DP particles with unit weight. CRN is shared across root candidates inside each stream. Preserve a completed standard-PIMC answer throughout.

1. **Screen.** Evaluate every legal root action on 16 shared PIMC pilot worlds. Sort by mean utility, tie-breaking by card ID. Retain the best two. Include number three if its paired deficit from number one is `≤ max(.015,1.5*SE13)`. Use sample standard deviation of per-world paired differences divided by `sqrt(n)` for every SE below.
2. **Gate.** Apply §5.3. If the gate fails, credit the pilot work to standard PIMC where the estimator is compatible and spend the remaining clock there.
3. **Fit.** For each retained action, generate 64 fresh particles and bucket their next observations. For each bucket set `b0=argmax(masked policy)` with low-card-ID tie-break. For fewer than eight independent fit particles, record the shared action `b0`. For eight or more, retain the top three legal follow-ups by policy, including `b0`. Evaluate all retained follow-ups on **every fit particle in that bucket** using the same frozen rollout/DD continuation and paired randomness. For each challenger `b` calculate paired improvement `d_i=return_i(b)−return_i(b0)`. Choose the challenger with largest `mean(d)−SE(d)` if this exceeds `.002`; otherwise choose `b0`. Singleton legal sets bypass fitting.
4. **Freeze the map.** Each `(root action, observation)` now has exactly one follow-up. An unseen observation defaults to `b0`. No follow-up decision depends on the evaluator particle’s hidden cards. Keep fit counts with the map.
5. **Evaluate.** Generate at least 32 independent evaluation particles per candidate in shared, complete CRN blocks. For a terminal branch, use exact hand utility. For a bucket with fewer than eight fit particles, use the focal seat’s learned `V(observation)` from §2, whose continuation begins with the default greedy action. For a supported bucket, **force the frozen shared follow-up on the evaluation world** and score its continuation by ordinary rollout/DD. Average by the evaluation particles’ observed frequencies. This automatically weights common and rare observations correctly. Cached value-only predictions are keyed by the exact observation.
6. **Return.** Compare complete paired evaluation blocks. Switch from the screened leader to another retained candidate only if its evaluated advantage over the leader exceeds `max(.002,SE_paired)`. Otherwise keep the leader. At a deadline before a complete minimum evaluation block, return the saved PIMC answer. Never compare candidates with unequal partial blocks.

The independent evaluation stream matters. Selecting a follow-up and valuing its maximum on the same handful of worlds introduces optimism even when every action in a bucket is shared. Also keep the order of operations fixed: **choose once per observed bucket, then average returns over worlds**. Maximizing separately in each determinization restores the strategy-fusion error this search is intended to reduce.

### 5.3 Exact initial trigger

Enable only when **all** the following hold:

- `0 <= trick_idx <= 5`, at least two legal root actions, and standard PIMC has not already entered its exact endgame path.
- The two leading pilot actions are close: `mean(Q1−Q2) <= max(.020,1.5*SE12)`.
- On 16 separate occupancy particles per retained action, define `repeat_mass = (# particles whose exact bucket occurs at least twice)/16`. At least two candidates have `repeat_mass >= .25`. Immediate-next-lead branches naturally pass this gate when their observation is shared.
- The remaining monotonic-clock budget covers the measured p95 cost of the complete 64-fit/32-evaluation plan for the retained candidate count, plus **10% reserve**. Use a device-specific cost table by candidate count, trick band `1–3/4–6`, and native/WASM runtime. Until calibrated, keep the feature off for that runtime.
- Charge encoder, belief preparation, occupancy probe, utility-cache misses, fit and evaluation to the same decision deadline as the baseline. If any runtime estimate slips, a completed fallback remains available.

These constants specify the first implementation. Whether the gate beats matched-clock PIMC depends particularly on **exact observation recurrence**. Record the evaluation mass landing in fit buckets with `n≥8`. If that is near zero, the experiment primarily measures the value-net backoff.

## 6. Acceptance tests and promotion

| Area | Required checks |
|---|---|
| Observation parity | Rust and Python produce identical card/global fields for real engine and advisor fixtures. Cover all pass directions, unknown private pass, negative scores, partial tricks, an unbroken-heart lead, and first-trick penalty-only evidence. Rotate every fixture through all four seats. |
| Belief correctness | Exhaustively enumerate small pools and compare `logZ`, owner marginals and autograd. Include a globally infeasible case where every card has a local edge. Across 1M sampled worlds require zero hard violations. Test the unrestricted uniform case against `N!/(c0!c1!c2!)` and categorical frequencies against exact marginals. |
| Model export | Require byte-exact integer accumulators and activation bytes on golden fixtures; maximum absolute final-logit difference `≤2e−4` between Python integer-reference and Rust scalar/SIMD. Check native and WASM. Reject inverted seat order, truncated files, unsupported schemas and bad CRCs. |
| Value and pass | Enumerate normal and moon probabilities, verify total mass `1±2e−5`, compare cached utility with direct enumeration to `2e−5` on `[0,1]`. Verify 286 unique triples, all masks of size three, exact index parity, and gathered pair-head parity with a full reference matmul. |
| Information-set correctness | Construct two worlds with the identical observed next turn and conflicting DD-optimal follow-ups. Assert the deployed map chooses one action in both. Test zero and six intervening plays, same cards in different order, hash collisions, unseen buckets, and deadline fallback. |
| Runtime | Release build, single inference thread, native Apple Silicon and actual browser WASM, SIMD enabled where available. Use 10k held-out varying observations after warm-up. Gate on **p95 `<60 µs`** for full play encoding + policy + masked outcome composition with a prepared utility cache, and **p95 `<0.5 ms`** for encoding + all 286 pass scores. Report p50/p95/p99, cold cache build, model load, scalar fallback and end-to-end decision latency separately. |

**Matched-clock arena.** Freeze a development seed pool and one untouched final pool. Run these variants on identical duplicate-match families and four seat rotations:

| Variant | Isolates |
|---|---|
| A. Wave 1 PIMC | Baseline |
| B. A + neural belief | World-distribution change |
| C. B + play/value/pass networks, standard PIMC | Wave 2 baseline for deciding whether Wave 3 ships |
| D. C + occupancy probe, then standard PIMC | Clock cost of the trigger alone |
| E. C + gated next decision, always greedy follow-up | Value backoff and extra simulation |
| F. Full gated bucket search | Incremental benefit of fitting shared follow-ups |
| G. Full search with gate disabled | Cost of invoking it on unsuitable roots |
| H. Full search with per-world follow-up maxima, diagnostic only | Size and direction of strategy-fusion optimism |

For C versus F, keep models, world sampler, pass policy, opponents, utility adapter, deadline enforcement and thread count identical. Test **10, 25 and 50 ms per play**; designate **25 ms** as primary before looking at results. Use held-out frozen opponents spanning Wave 1 PIMC, neural PIMC and heuristic play. Primary outcome is realized **terminal PlayOK pairwise score** under Wave 1 rules. Aggregate paired differences by duplicate-match family and compute a 10,000-resample family-cluster bootstrap interval. Report match count, deadline misses, trigger rate, supported-bucket mass, fraction of follow-ups changed, and realized clock distributions.

Tune thresholds only on development families. For the final comparison, fix the family count in advance using development variance for 80% power to detect a `0.005` pairwise-score gain at two-sided 5%, with a minimum of 2,000 families. Promote F at the primary clock only if its paired 95% lower confidence bound against C exceeds zero and its deadline-miss rate is no higher than C by more than 0.1 percentage points. **Wave 2 can ship independently if Wave 3 misses that gate.**

**Builder handoff:** Muse Ember owns the shared observation ABI, `.ihbn`, belief DP and `train_belief.py`. Gemini Hydrogen owns `nnue.rs`, the utility-expectation cache, pass ranker and `train_nnue.py`. Gemini Neon owns the shard writer, unbiased teacher-label path, `is_search.rs` and matched-clock arena. The first integration deliverable is one shared fixture containing a partial trick, a known outbound card, a public void, signed scores and a queen capture. All three builders should decode it identically before generating the first million rows.