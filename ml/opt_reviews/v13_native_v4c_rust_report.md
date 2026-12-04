# V13 Native V4C (`SuitEquivariantAxialHybrid`) INT8 SIMD Rust Inference Report

## 1. Executive Summary

We implemented native **IHBN v4 Layout C (`ARCH_ID_PLAY_V4C_AXIAL = 0x0001_0007`)** INT8 SIMD inference directly inside Rust [`V4TransformerNet`](../../src/ml/v4_infer.rs) and the Python exporter [`ml/export_v4_ihbn.py`](../export_v4_ihbn.py), eliminating the V4C → V4A teacher distillation bottleneck and preparing IronHeart's CPU production engine for `8×B200` scaling at `D=384` (15.9M params) and `D=512` (28.2M params).

### Key Outcomes
- **Zero Distillation Tax & Zero INT8 Quantization Loss on PlayOK Wild (114 Locked-Val Hands)**:
  - Native INT8 `V4C D=384` (`.ihbn`, `15.53 MB`) matches raw FP32 `best_v12.pt` identically on Belief CE (`0.8106` vs `0.8106`), Void Acc (`85.48%` vs `85.48%`), Void Brier (`0.1074` vs `0.1074`), and Q♠ Brier (`0.3576` vs `0.3579`), while beating the shipped distilled V4A (`models/teacher_v4.ihbn`) by **-0.0198 Q♠ Brier** (`0.3576` vs `0.3774`), **+0.80% Void Acc** (`85.48%` vs `84.68%`), and **-0.0717 Q♠ Brier** on `elo ≥ 1400` (`0.3898` vs `0.4615`).
- **Near-Exact Python → Rust INT8 Parity (Both x86_64 & ARM64)**:
  - Across 19 diverse states (trick 0 through ply 48, WTA & Pairwise, C↔D twins), real trained `best_v12.pt` achieves **`mean_cos = 0.999977–0.999979`** on legal policy logits (`19/19` top-1 agreement), **`0.999955–0.999958`** on utility prediction (`19/19`), **`0.999928–0.999929`** on 149-dim value logits, and **`0.999878–0.999881`** on 156-dim beliefs.
  - Synthetic `V4C D=384` and `V4C D=512` both pass `mean_cos > 0.999` across all 5 heads on both architectures.
- **Fast Single-Core CPU Root Latency (Zero-Alloc Hot Path)**:
  - **Native `V4C D=384` (`15.53 MB`, 15.92M params)**: **`4.28 ms`** 16-state mix (`4.40 ms` @ ply 26) on x86_64 AMD EPYC AVX-512 VNNI; **`4.52 ms`** 16-state mix (`4.61 ms` @ ply 26) on Apple M5 ARM64 `FEAT_I8MM`.
  - **Native `V4C D=512` (`27.36 MB`, 28.20M params)**: **`7.13 ms`** 16-state mix (`7.29 ms` @ ply 26) on x86_64 AVX-512 VNNI; **`7.62 ms`** 16-state mix (`7.59 ms` @ ply 26) on Apple M5 `FEAT_I8MM` — easily fitting within the 50–100 ms per-move root budget.
- **100% Backward Compatibility**:
  - Shipped `models/teacher_v4.ihbn` (`ARCH_ID_PLAY_V4_TRANSFORMER = 0x0001_0006`) loads transparently through the same `V4TransformerNet::from_ihbn_bytes` / `load_root_transformer_model` API with `0.999995+` parity and seamless thread-local `eval_root_tl` switching between V4A and V4C.

---

## 2. Architecture & Binary Format (IHBN v4 Layout C)

### Binary Container Extensions ([`src/ml/ihbn.rs`](../../src/ml/ihbn.rs), [`ml/export_v4_ihbn.py`](../export_v4_ihbn.py))
- **`ARCH_ID_PLAY_V4C_AXIAL = 0x0001_0007`**: Identifies native `SuitEquivariantAxialHybrid` weights under `MODEL_KIND_PLAY_TRANSFORMER = 4`.
- **`OP_F32_TENSOR = 5`**: General little-endian row-major `f32` tensor descriptor (`rows × cols`) used for compact relative suit-match attention bias tables (`hist_rel_suit_bias [H, 3]` and `cross_rel_suit_bias [H, 2]`). Payload is stored at 16-byte-aligned `bias_offset` with `q_offset = 0`, `q_len = 0`, `scale_offset = 0`, verified finite at load time, and pre-extracted into `V4cAxialLayout` once on load so inference performs **zero heap allocations**.
- **Desc 0 (`OP_META_U32`, `1 × 20`)**:
  `[format_rev=1, d_model, n_heads, d_ff, n_stem_blocks, n_axial_layers, n_hist_layers, n_card_layers, max_history_len, qk_norm, strict_cd_equivariance, utility_hidden, utility_mode, use_tactical, has_belief_head, n_reg_tokens, 0, 0, 0, 0]`.
- **Direct Teacher Export (`--mode teacher`)**: `ml/export_v4_ihbn.py --mode teacher --teacher-ckpt <best.pt> --out-dir <dir>` auto-detects `SuitEquivariantAxialHybrid` vs `PlayBeliefTransformerV4`, skips student distillation completely, and writes Layout C `teacher_v4.ihbn` in **0.12s**.

### Native Rust SIMD Engine ([`src/ml/v4_infer.rs`](../../src/ml/v4_infer.rs))
- **Stage 0 (Input Grid + Suit-Invariant Global)**: Splits the 66-dim global vector into `46`-dim suit-invariant global features + `[4, 5]` per-suit features, constructing the `4×13×19` grid input with `suit_role_emb` (`C/D` collapsed to role `0` under `strict_cd_equivariance=true`).
- **Stage 1 (`n_stem_blocks` Suit-Equivariant 4×13 ResNet Stem)**: RMSNorm + global FiLM + `(1, 3)` rank-axis conv + paired `(C+D)+(S+H)` equivariant suit-mean & rank-mean projections + SiLU residual.
- **Stage 2 (`n_axial_layers` Axial-Attention Blocks)**: Batched 64-token intra-suit rank self-attention (with 3 learned `suit_reg_tokens` pooled back into the 13 ranks), batched 52-token cross-suit self-attention at each rank, and SwiGLU FFN.
- **Stage 3 (Suit-Equivariant History Encoder)**: Derives the 6-way tactical play roles, lead-suit roles, and `C ↔ D`-invariant relative suit-match attention bias (`hist_rel_suit_bias`), running `n_hist_layers` biased self-attention blocks.
- **Stage 4 (`n_card_layers` Global Card + Biased History Cross-Attention)**: Global card self-attention over `S_c = 53 + n_reg_tokens` (56 for `pad_seq_multiple=8`) + card→history cross-attention with `cross_rel_suit_bias` + SwiGLU FFN, feeding the shared V4 readout heads (policy + 24-dim tactical modulation, 149-dim factored value, simplex/logit utility residual, 52×3 belief).
- **`dh == 64` SIMD SDPA Specializations**: Added register-resident `dh == 64` AVX2+FMA (`x86_64`) and NEON (`aarch64`) kernels in `sdpa_qk_row` and `sdpa_pv_row` (16 accumulators covering all 64 head dims without L1 spill), plus biased self- and cross-attention SDPA paths.

| Model Config | Arch ID | Params | Descs | File Size | Zero-Alloc Scratch |
|---|---|---:|---:|---:|---:|
| Shipped `V4A D=256` (`H=4, dh=64, F=768, Lh=2, Lc=4`) | `0x0001_0006` | 6.81M | 107 | `6.62 MB` (`6,941,036 B`) | `1,169.5 KB` |
| Native `V4C D=256` (`H=4, dh=64, F=640, S=3, A=1, Lh=1, Lc=3`) | `0x0001_0007` | 7.11M | 125 | `7.03 MB` (`7,371,596 B`) | `1,569.6 KB` |
| Native `V4C D=384` (`H=6, dh=64, F=960, S=3, A=1, Lh=1, Lc=3`) | `0x0001_0007` | 15.92M | 125 | `15.53 MB` (`16,284,492 B`) | `2,337.6 KB` |
| Native `V4C D=512` (`H=8, dh=64, F=1280, S=3, A=1, Lh=1, Lc=3`) | `0x0001_0007` | 28.20M | 125 | `27.36 MB` (`28,687,212 B`) | `3,105.6 KB` |

---

## 3. Python → Rust Parity & C ↔ D Equivariance

Verified via `tests/v4_python_rust_parity.rs::native_v4c_axial_python_rust_parity_and_latency` (19 states: 16 diverse game states + ply 0/26/48 bench states) on **both** x86_64 AMD EPYC (AVX-512 VNNI) and Apple M5 (ARM64 `FEAT_I8MM`).

### Parity vs PyTorch FP32 & Dequantized `.ihbn`

| Model & Reference | Arch | Policy `mean_cos` (Top-1) | Value `mean_cos` | Util Pred `mean_cos` (Top-1) | Belief `mean_cos` | Policy `max_abs` |
|---|---|---:|---:|---:|---:|---:|
| **Real `best_v12.pt` V4C D=384** vs FP32 | x86_64 AVX-512 | **0.999977** (19/19) | 0.999928 | 0.999958 (19/19) | 0.999881 | 0.0766 |
| **Real `best_v12.pt` V4C D=384** vs FP32 | Apple M5 ARM64 | **0.999979** (19/19) | 0.999929 | 0.999955 (19/19) | 0.999878 | 0.0555 |
| **Real `best_v12.pt` V4C D=384** vs deq `.ihbn` | x86_64 AVX-512 | **0.999976** (19/19) | 0.999934 | 0.999973 (19/19) | 0.999901 | 0.0855 |
| **Real `best_v12.pt` V4C D=384** vs deq `.ihbn` | Apple M5 ARM64 | **0.999979** (19/19) | 0.999936 | 0.999976 (19/19) | 0.999899 | 0.0540 |
| Synthetic V4C D=384 vs FP32 | x86_64 / M5 | 0.999806 / 0.999811 (19/19) | 0.999809 / 0.999810 | 0.999832 / 0.999777 (19/19) | 0.999783 / 0.999783 | 0.0358 |
| Synthetic V4C D=512 vs FP32 | x86_64 / M5 | 0.999500 / 0.999086 (19/19) | 0.999814 / 0.999816 | 0.999805 / 0.999822 (18/19) | 0.999862 / 0.999862 | 0.0496 |
| Shipped `models/teacher_v4.ihbn` (V4A) vs deq | x86_64 / M5 | 0.999995 / 0.999996 (19/19) | 0.999969 / 0.999972 | 0.999989 / 0.999995 (19/19) | 0.999878 / 0.999876 | 0.0685 / 0.0475 |

### C ↔ D Suit-Swap Equivariance on Real Trained INT8 `V4C D=384` (16 Diverse States)

Stages 1–3 are bit-exact under `C ↔ D` swaps (using paired `(C+D)+(S+H)` summation in the stem); in Stage 4 56-token SDPA, IEEE-754 floating-point non-associativity (`~1e-6`) occasionally crosses a `±0.5` INT8 dynamic-quantization bin boundary on trained logits, yielding `> 0.999995` cosine similarity and `16/16` top-1 agreement across every head:

| Head | x86_64 AVX-512 VNNI (`mean_cos` / `max_abs` / Top-1) | Apple M5 ARM64 `FEAT_I8MM` (`mean_cos` / `max_abs` / Top-1) |
|---|---|---|
| `policy_logits` (52) | **0.999999** / `0.0179` / **16/16** | **0.999995** / `0.0156` / **16/16** |
| `belief_logits` (156) | **0.999997** / `0.0193` / **16/16** | **0.999996** / `0.0179` / **16/16** |
| `value_logits` (149) | **0.999998** / `0.0366` / **16/16** | **0.999997** / `0.0597` / **16/16** |
| `utility_pred` (4) | **1.000000** / `0.0011` / **16/16** | **1.000000** / `0.0006` / **16/16** |

### Live API & Production Smoke Tests
- `load_root_transformer_model` with native `v4c_real_d384.ihbn` (`bot="gm"`): `ok=true, best_card="7S"` on both x86_64 and Apple M5.
- `promoted_v12_models_production_gm_smoke` (`models/{belief,play,pass,teacher_v4}.ihbn`): Play `ok=true, best_card=JS` (`75.3 ms` x86_64 / `58.3 ms` M5), Pass `ok=true, best_pass=["8D","KD","AH"]` (`131.1 ms` x86_64 / `99.0 ms` M5).
- Unit tests (`cargo test --release --lib ml::`): **23/23 passed** (0 warnings) on both x86_64 and Apple M5.

---

## 4. Single-Core CPU Latency & Per-Stage Breakdown

Measured with `RUSTFLAGS="-C target-cpu=native"` single-threaded via `eval_root_tl` (zero heap allocations verified per call).

### Single-Core `eval_root_tl` Latency

| Architecture | Model | ply 0 (mean) | ply 26 (mean) | ply 48 (mean) | 16-state mix (mean / p95 / p99) |
|---|---|---:|---:|---:|---:|
| **x86_64 AMD EPYC** (`avx512_vnni`, `avx2`, `fma`) | Shipped V4A D=256 (`6.62 MB`) | `1.97 ms` | `2.56 ms` | `3.04 ms` | `2.46 / 2.96 / 3.03 ms` |
| **x86_64 AMD EPYC** (`avx512_vnni`, `avx2`, `fma`) | Native V4C D=256 (`7.03 MB`) | `2.21 ms` | `2.59 ms` | `2.91 ms` | — |
| **x86_64 AMD EPYC** (`avx512_vnni`, `avx2`, `fma`) | **Native V4C D=384 REAL (`15.53 MB`)** | **`3.77 ms`** | **`4.40 ms`** | **`4.89 ms`** | **`4.28 / 4.81 / 4.88 ms`** |
| **x86_64 AMD EPYC** (`avx512_vnni`, `avx2`, `fma`) | **Native V4C D=512 SYNTH (`27.36 MB`)** | **`6.44 ms`** | **`7.29 ms`** | **`8.02 ms`** | **`7.13 / 7.79 / 7.97 ms`** |
| **Apple M5 ARM64** (`FEAT_I8MM`, `FEAT_DotProd`, NEON) | Shipped V4A D=256 (`6.62 MB`) | `1.81 ms` | `2.36 ms` | `2.82 ms` | `2.27 / 2.72 / 2.90 ms` |
| **Apple M5 ARM64** (`FEAT_I8MM`, `FEAT_DotProd`, NEON) | Native V4C D=256 (`7.03 MB`) | `2.11 ms` | `2.45 ms` | `2.74 ms` | — |
| **Apple M5 ARM64** (`FEAT_I8MM`, `FEAT_DotProd`, NEON) | **Native V4C D=384 REAL (`15.53 MB`)** | **`4.23 ms`** (`4.02 p50`) | **`4.61 ms`** | **`5.15 ms`** | **`4.52 / 5.04 / 5.22 ms`** |
| **Apple M5 ARM64** (`FEAT_I8MM`, `FEAT_DotProd`, NEON) | **Native V4C D=512 SYNTH (`27.36 MB`)** | **`6.86 ms`** (`6.70 p50`) | **`7.59 ms`** | **`8.59 ms`** | **`7.62 / 8.39 / 9.63 ms`** |

### Per-Stage Profile at `ply = 26` (`v4c_axial_stage_profile`)

| Stage | x86_64 V4C-D384 (`4.37 ms`) | M5 V4C-D384 (`4.70 ms`) | x86_64 V4C-D512 (`7.20 ms`) | M5 V4C-D512 (`7.62 ms`) |
|---|---:|---:|---:|---:|
| Input grid + global encode | `190.1 us` (4.4%) | `121.0 us` (2.6%) | `264.5 us` (3.7%) | `164.8 us` (2.2%) |
| Stage 1+2 (`3×Stem + 1×Axial`) | `1386.2 us` (31.7%) | `1576.9 us` (33.6%) | `2405.0 us` (33.4%) | `2665.7 us` (35.0%) |
| Stage 3 (`History 1L` biased) | `417.3 us` (9.6%) | `398.2 us` (8.5%) | `674.1 us` (9.4%) | `647.4 us` (8.5%) |
| Stage 4 (`Card Cross 3L` biased) | `2306.2 us` (52.8%) | `2493.7 us` (53.1%) | `3688.0 us` (51.2%) | `4158.5 us` (54.6%) |
| Readout heads (Pol / Val / Bel) | `72.8 us` (1.7%) | `70.6 us` (1.5%) | `126.7 us` (1.8%) | `116.2 us` (1.5%) |

Notice how balanced the execution profile is: `~52–55%` in Stage 4 Card Cross-Attention, `~32–35%` in the 3×Stem + Axial front-end, `~9%` in History, and `< 2%` in Readout. Even a 28.2M-param `D=512` B200-scale model evaluates in **7.1–7.6 ms** single-core (less than 10% of a 100 ms move budget, leaving >90 ms for particle belief search & rollouts).

---

## 5. Unseen PlayOK Wild 114-Hand Benchmark (Zero-Leakage Locked Val)

Evaluated via `ml/eval_playok_wild_v4.py` (`sha256_12=bdff518a18e9`, `114` unseen hands, `train_val_overlap=0` checked against `534` train UIDs):

| Model | Format | Belief CE (DP) | Sk NLL/c | Q♠ Brier | Void Acc | Void Brier | Play Top-1 | Play NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `shipped_v4a` (`models/teacher_v4.ihbn`) | Layout B (distilled V4A, 107 descs) | 0.8115 | 0.9497 | 0.3774 | 84.68% | 0.1105 | 47.15%* | 1.2078* |
| **`native_v4c_ihbn`** (`v4c_real_d384.ihbn`) | **Layout C (native V4C INT8, 125 descs)** | **0.8106** | **0.9468** | **0.3576** | **85.48%** | **0.1074** | 45.88% | 1.2585 |
| `native_v4c_pt` (`best_v12.pt`) | PyTorch FP32 `SuitEquivariantAxialHybrid` | 0.8106 | 0.9467 | 0.3579 | 85.48% | 0.1074 | 45.85% | 1.2581 |

*\*Note: `shipped_v4a` was distilled with extra PlayOK human-play policy supervision, whereas `best_v12.pt` is the base self-play + human V4C teacher checkpoint; the critical apples-to-apples comparison is `native_v4c_ihbn` vs `native_v4c_pt` (zero INT8 quantization loss across all metrics) and the belief recovery vs `shipped_v4a`.*

### High-Impact Belief Slices (`native_v4c_ihbn` vs `shipped_v4a`)
- **`t4_8` (Midgame)**: Belief CE **`0.7371`** vs `0.7409`, Q♠ Brier **`0.2296`** vs `0.2522` (`-0.0226`), Void Acc **`81.79%`** vs `80.58%` (`+1.21%`).
- **`t9_12` (Endgame)**: Q♠ Brier **`0.0983`** vs `0.1633` (**`-0.0650`**), Void Acc **`86.12%`** vs `84.43%` (`+1.69%`).
- **`elo_ge_1400`**: Belief CE **`0.7938`** vs `0.8020`, Q♠ Brier **`0.3898`** vs `0.4615` (**`-0.0717`**), Void Acc **`86.75%`** vs `84.91%` (`+1.84%`).
- **`moon_threat`**: Q♠ Brier **`0.0145`** vs `0.1867` (**`-0.1722`**), Void Acc **`81.78%`** vs `80.84%` (`+0.94%`).

---

## 6. Files Changed (Branch `v13/native-v4c-rust`)
- `src/ml/ihbn.rs`: Added `ARCH_ID_PLAY_V4C_AXIAL`, `OP_F32_TENSOR`, validation, `f32_tensor`, and `IhbnWriteDesc::F32Tensor`.
- `src/ml/mod.rs`: Re-exported Layout C constants and `V4TransformerArch` / `V4cAxialConfig`.
- `src/ml/v4_infer.rs`: Native V4C inference engine, pre-loaded zero-alloc relative suit-bias tensors, `dh == 64` AVX2+FMA & ARM64 NEON SDPA, biased SDPA, unit tests, latency benchmarks, and stage profiler.
- `ml/export_v4_ihbn.py`: Layout C exporter (`export_v4c_axial_ihbn`), auto-dispatch, fast `--mode teacher` direct export, and `--self-test` verification.
- `ml/eval_playok_wild_v4.py`: Added `load_v4c_axial_from_ihbn` and auto-dispatch for Layout C `.ihbn` models.
- `ml/test_rust_v4_parity.py`: Added `--native-v4c-suite` fixture generator (`synth D=384`, `synth D=512`, `real D=384`, shipped V4A).
- `tests/v4_python_rust_parity.rs`: Added `native_v4c_axial_python_rust_parity_and_latency` integration suite.
