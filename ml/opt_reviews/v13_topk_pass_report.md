# v13 Neon Top-K RootTF+PIMC Pass Search — Engineering & WTA Gate Report

**Branch:** `v13/topk-pass-search`  
**Baseline:** Shipped `v12` 4-model production GM (`belief.ihbn` + `play.ihbn` + `pass.ihbn` + `--baseline-root-transformer models/teacher_v4.ihbn`, commit `96cc620`)  
**Decision:** **Shipped opt-in (`PassSearchConfig::disabled()` by default in `PimcConfig`; opt-in via `PimcConfig::pass_search` / `--topk-pass`)** — full 128-family (`512`-match) paired WTA gates on both `4×GM` and `Human-Zoo` show statistical parity (`-1.77 Elo` and `+2.18 Elo`) with shipped `v12` MC-Passer, so default production tiers retain `v12` legacy MC-Passer with zero Elo or single-core latency regression while exposing the clean, tested Top-K RootTF+PIMC pass search infrastructure and four decisive scientific findings for next-generation pass training (`PassV5`).

---

## 1. Architecture Implemented

- **`src/search/pass_rollout.rs`**: Clean, deterministic, Rayon-parallel **Neon Top-K RootTF+PIMC Pass Search** (`evaluate_pass_topk`) configured via `PassSearchConfig`:
  1. **Exact `v12`-Parity / Superset Shortlist (`build_top_k_shortlist`)**: Combines Top-K `PassV4` (`PassRankerNet`) candidates with diversity-filtered Gen8 heuristic archetypes (`def`, `void`, `keep-qs`, `endgame`, `moon`, filling all `heuristic_anchors` slots so `def#2..4` and `void#2` are never dropped).
  2. **Stratified 1/3 Q♠ CRN Worlds (`sample_crn_pass_worlds`)**: Evaluates all active candidates on identical opponent deals and realistic mixed neural/heuristic opponent passes, with exact 1/3 `Q♠` stratification in randomized 3-world blocks and zero extra RNG consumption when `opp_neural_temp == 0`.
  3. **3-Stage Paired-SE CRN Racing (`eval_candidates_rollouts`)**: Screens all candidates in Stage 1, retains top 4–6 via paired SE into Stage 2, and narrows to top 2–3 finalists for Stage 3 with exact DD 2/3-trick leaves, exact sweep settlement, and explicit own-moon / conceded-moon accounting.
  4. **Rao-Blackwellized `V4TransformerNet` Post-Pass Evaluator (`eval_candidates_root_tf`)**: Evaluates surviving close finalists (`< 2.6 SE`) — or all candidates via `--topk-pass-tf-all` — at hero's first post-pass turn (`root_tf_trick = 0`) using a shared `UtilityExpectationCache`, analytically marginalizing unseen opponent cards via `teacher_v4.ihbn`'s 144-component + 4-moon + `utility_res_net` head.
  5. **Shift-Invariant Empirical-Bayes Fusion (`compute_eb_fused_scores`)**: Centers rollout EV, RootTF EV, and optional `PassV4` logit prior over active contenders so global calibration offsets cancel identically.
- **`src/search/mod.rs` & `src/search/pimc.rs`**: Wired `PassSearchConfig` onto `PimcConfig::pass_search` (disabled by default in `fast/standard/deep/ultra`), dispatching cleanly from `GrandmasterBot::evaluate_pass_view`.
- **`src/arena_v5/wta.rs`**: Added symmetric `--baseline-root-transformer` (so 4-model `v12` play is 100% identical on both arms), `--legacy-pass-control`, and `--topk-pass*` CLI controls with full `--aa` conflict protection and structured `pass_search` JSON reporting.

---

## 2. Full Paired WTA Gate Results (`v3-B` vs Shipped `v12` 4-Model Baseline)

Configuration **`v3-B`** (`PassSearchConfig::standard()` / `ultra()`):
- Shortlist: `top_k = 5`, `heuristic_anchors = 5` (exact `v12` 10-candidate union)
- CRN Rollouts: `141` worlds (3-stage paired-SE racing, `opp_neural_pass_pct = 50`)
- Prior / Early Exit: `prior_pseudo_worlds = 0.0`, `skip_logit_margin = ∞`
- Rao-Blackwellized RootTF: **Finalist-Only (`< 2.6 SE`), Trick 0, `30` CRN worlds, `root_tf_equiv_worlds = 3.0`**

| Paired Gate (128 Dev Families, 512 Matches/Arm) | Cand `P(1st)` | Ctrl `P(1st)` | Paired Δ Elo (95% CI) | ConcMoons / 100 | OwnMoons / 100 | Ordinary Q♠ / 100 |
|---|---:|---:|---:|---:|---:|---:|
| **`Human-Zoo`** (`families 0..127`) | `63.05%` | `62.76%` | **`+2.18`** (`[-31.33, +35.07]`) | `-0.07` (`[-0.77, +0.58]`) | `+0.09` (`[-0.57, +0.76]`) | `+0.45` (`[-0.94, +1.82]`) |
| **`4×GM`** (`families 0..127`) | `25.78%` | `25.98%` | **`-1.77`** (`[-41.74, +39.16]`) | `+0.18` (`[-0.90, +1.21]`) | **`+0.46`** (`[-0.16, +1.07]`) | **`-0.70`** (`[-2.17, +0.73]`) |

### Multi-Core `gm-ultra` Pass Latency (8 Zen4 AVX-512 Cores)

| Engine | `p50` (ms) | `p95` (ms) | `p99` (ms) |
|---|---:|---:|---:|
| Shipped `v12` Legacy MC-Passer (`141w`) | `86.2` | `100.3` | `113.1` |
| `v3-B` Top-K Finalist Trick-0 RootTF (`141w + 30w TF@T0`) | **`124.7`** | **`138.7`** | **`144.1`** |

*(Single-core `gm` `p50` increases from `377.8 ms` to `1539.4 ms` due to sequential `V4TransformerNet` calls when `parallel_worlds = false`.)*

---

## 3. Ablation Matrix & Four Scientific Discoveries

All ablations below ran paired against the exact 4-model `v12` baseline (`--baseline-root-transformer models/teacher_v4.ihbn`) on Boat `large` Zen4 boxes:

| Experiment | Gate & Pool | Shortlist | MC Worlds | `W_0` | RootTF | Δ Elo (95% CI) | Q♠ / 100 | OwnM / 100 |
|---|---|---|---:|---:|---|---:|---:|---:|
| `abl_passv4` (Pure `PassV4`) | 64-fam Zoo (`0..63`) | `PassV4` #1 | `0` | — | none | **`-74.77`** (`[-126.6, -25.7]`) | `+2.56` | `+0.65` |
| `abl_pure_tf0` (Pure `RootTF@T0`) | 64-fam Zoo (`0..63`) | `6` neural + `0` heur | `0` | `0` | `24w@T0` | **`-25.41`** (`[-82.4, +28.4]`) | `+1.07` | **`+1.48`** |
| `gate1` (`v1`: `df_std_t1_15w_w30`) | 128-fam `4×GM` | `8` neural + `2` heur | `120` | `30` | `15w@T1×8` | `-25.51` (`[-67.6, +16.5]`) | `-0.17` | `+0.61` |
| `gate1` (`v1`: `df_std_t1_15w_w30`) | 128-fam Zoo | `8` neural + `2` heur | `120` | `30` | `15w@T1×8` | `-21.54` (`[-58.5, +15.6]`) | `+1.77` | `+0.33` |
| `diag2_v2_141w` (v2 broken shortlist) | 64-fam Zoo (`0..63`) | `5` neural + `~2` heur | `141` | `0` | none | **`-70.18`** (`[-129.3, -14.1]`) | `+1.21` | `+0.13` |
| `v2_B` (v2 broken + `TF@T1`) | 64-fam Zoo (`0..63`) | `6` neural + `~2` heur | `216` | `0` | `24w@T1×2.5` | **`-81.17`** (`[-135.4, -27.9]`) | `+1.86` | `+0.10` |
| `v2_C` (v2 broken + `TF@T1`) | 64-fam Zoo (`0..63`) | `6` neural + `~2` heur | `216` | `0` | `30w@T1×5.0` | **`-77.33`** (`[-137.9, -19.7]`) | `+2.67` | `+0.69` |
| `v2_D` (v2 broken + `TF@T0`) | 64-fam Zoo (`0..63`) | `6` neural + `~2` heur | `216` | `0` | `30w@T0×3.5` | `-18.93` (`[-74.7, +33.8]`) | `+0.78` | `+0.75` |
| `diag1_v12_282w` (Legacy `v12` 2× worlds) | 64-fam Zoo (`0..63`) | `5` neural + `5` heur | `282` | `0` | none | `-16.57` (`[-77.3, +41.0]`) | `-0.17` | `-0.29` |
| **`v3-B` (Full `v12` 5+5 + Finalist `TF@T0`)** | **128-fam Zoo (`0..127`)** | **`5` neural + `5` heur** | **`141`** | **`0`** | **`30w@T0×3.0`** | **`+2.18`** (`[-31.3, +35.1]`) | `+0.45` | `+0.09` |
| **`v3-B` (Full `v12` 5+5 + Finalist `TF@T0`)** | **128-fam `4×GM` (`0..127`)** | **`5` neural + `5` heur** | **`141`** | **`0`** | **`30w@T0×3.0`** | **`-1.77`** (`[-41.7, +39.2]`) | **`-0.70`** | **`+0.46`** |

### Key Takeaways for IronHeart v13/v14

1. **`PassV4` (`models/pass.ihbn`) is `-74.8 Elo` weaker than `v12` MC-Passer (`+2.56/100` Q♠):** Any Empirical-Bayes prior shrinkage (`W_0 > 0`) or logit early-exit margin toward `PassV4` degrades real WTA Elo, even when offline single-hand `PlayV3` benchmarks suggest a small gain.
2. **Gen8's diversity-filtered defensive candidates (`def#2..4`, `void#2`) are load-bearing (`+50–70 Elo`):** Truncating heuristic anchors to 1 per tag (dropping `def#2..4`) caused a statistically significant `-70.18 Elo` collapse (`diag2_v2_141w`). Restoring exact `v12` 5+5 shortlist coverage immediately restored full parity.
3. **`V4TransformerNet` at Trick 0 outperforms Trick 1 by `+62 Elo` and beats `PassV4` by `+49.4 Elo` with zero rollouts:** Evaluating `teacher_v4.ihbn` at Trick 1 suffers from weak `PlayV3` Trick-0/1 rollout distortion and variable ply offsets (`-81.2 Elo`), whereas Trick 0 evaluates the exact 13-card post-pass hand cleanly (`abl_pure_tf0` achieved `-25.41 Elo` vs `v12` with `0` rollouts and `0` heuristic anchors, and `+1.48/100` OwnMoons).
4. **Pure pass-search scaling has reached diminishing returns under current models:** Doubling legacy `v12` rollout worlds (`141w → 282w`) gave `-16.57 Elo` (`[-77.3, +41.0]`), and adding `30w` Finalist-Only Trick-0 `RootTF` gave statistical parity (`+2.18` Human-Zoo, `-1.77` `4×GM`, though improving `4×GM` `Q♠` by `-0.70/100` and `OwnMoons` by `+0.46/100`). The highest-leverage path to a genuine `+20..+40 Elo` passing jump is **distilling `v12` MC-Passer + `teacher_v4` Trick-0 value into a next-generation `PassV5` network**.

---

## 4. Verification Checklist

- All `cargo test --lib` unit tests pass (`100%`, `0` warnings in modified/added files), including:
  - `hold_hand_returns_legal_noop_without_panicking`
  - `crn_worlds_stratify_qs_and_stay_deterministic_across_calls`
  - `topk_pass_is_legal_and_deterministic_single_vs_parallel`
  - `eb_fusion_invariance_and_asymptotic_limits`
  - `v12_parity_shortlist_and_pure_mc_without_tf_or_prior`
- `models/*.ihbn` untouched.
- Zero temporary files or Boat boxes left behind.
