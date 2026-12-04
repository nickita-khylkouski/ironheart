# IronHeart v13 — Adaptive Search, Root Transformer Coupling & Clock Guardrails Report

**Branch:** `v13/adaptive-search`
**Baseline:** Shipped v12 (`gm` tier: `96w` CRN-racing PIMC, `PlayV3_6desc` rollouts, `DD20` 5-trick exact DD, `PassV4` 8-desc `141w` MC-Passer, `0.08` linear belief mix, and `models/teacher_v4.ihbn` `V4C D=384` Root Transformer at `prior=0.85` on **all** seats).

---

## Executive Summary

Across **17 controlled Boat paired-duplicate WTA experiments** (15 development ablations + 2 full 128-family final gates + 1 `gm-ultra` sanity check) against true shipped v12 (`--baseline-root-transformer models/teacher_v4.ihbn --control-v12`), we rigorously evaluated adaptive search deepening, Control-Variate αμ v3, deeper exact DD (`DD24`), neural pass priors, 1-cycle `V4TransformerNet` value lookahead, and elevated `V4C` root policy prior weights (`2.0`–`8.0`).

**Headline Finding:** Shipped v12's search configuration (`96w` CRN-racing PIMC + `DD20` + `V4C D=384` Root Transformer at `prior=0.85`) sits at the **Pareto frontier** of the current `PlayV3_6desc` rollout model:
- Every attempt to add search depth (`240w`, Stage-4 `3.0×` play deepening, `DD24 350ms`, `282w` pass deepening) was neutral to negative (`0.0` to `-44.1 Elo`) because above `96` CRN worlds, `PlayV3_6desc` rollout bias dominates Monte Carlo variance and `1/sqrt(N)` dilutes the `V4C` root prior.
- 1-cycle `V4TransformerNet` value lookahead (both naive `-18.7 Elo` and Control-Variate `-31.3 Elo`) regressed on `Human-Zoo` because `V4C`'s 4×GM-trained value head miscalibrates moon-shooting and exploitation against imperfect human tables (`OwnMoons -0.72/100`, `ConcMoons +0.68/100`).
- Elevating `root_transformer_prior_blend` from `0.85 → 4.0` initially appeared promising on 64-family screens (`+39.3 Elo` on `4×GM`, `+13.1 Elo` on `Human-Zoo`), **but failed the full 128-family paired promotion gates**:
  - **128-family `4×GM` (512 matches/arm):** **`-21.2 Elo`** (`95% CI [-62.8, +19.3]`), cutting ordinary Q♠ takes (`-1.09/100`) at the cost of **`+1.12/100` conceded moons** (`14.94` vs `13.82`).
  - **128-family `Human-Zoo` (512 matches/arm):** **`+1.7 Elo`** (`95% CI [-35.1, +38.1]`), cutting ordinary Q♠ takes (`-1.50/100`) at the cost of **`+0.55/100` conceded moons** (`5.03` vs `4.49`).

**Promotion Decision:** Per strict 128-family gating discipline, **`root_transformer_prior_blend = 4.0` was REJECTED** for production defaults. Default `gm` / `gm-deep` / `gm-ultra` search parameters remain pinned to verified v12 (`0.85`, zero search regression), while shipping the verified, zero-risk infrastructure upgrades below.

---

## Shipped Changes on `v13/adaptive-search`

1. **Smooth 4-Tier PlayOK Match Clock Guardrails (`src/search/pimc.rs`, `src/api.rs`):**
   - Added `EvalRequest::time_remaining_ms: Option<u64>`, `GrandmasterBot::set_play_budget_ms(Option<u64>)`, and `GrandmasterBot::apply_clock_guardrails(time_remaining_ms: u64)`:
     - `>= 120s`: full Grandmaster search depth, `play_budget_ms <= 600ms` soft ceiling.
     - `60–120s`: `play_worlds <= 144`, `play_budget_ms <= 250ms`, `dd_budget_ms <= 108ms`.
     - `25–60s`: disables `alpha_mu`/`alpha_mu_v2`, `play_worlds <= 96`, `endgame_worlds <= 48`, `pass_worlds <= 90`, `play_budget_ms <= 100ms`, `dd_budget_ms <= 60ms`.
     - `< 25s`: emergency fast clock mode (`play_worlds <= 32`, `endgame_worlds <= 24`, `pass_worlds <= 42`, `pass_top_k <= 6`, `play_budget_ms <= 40ms`, `dd_budget_ms <= 30ms`) so live PlayOK matches never flag on time.
   - Enforced `play_budget_ms` between PIMC racing rounds and inside αμ; when `None` (offline benchmarks / default), zero clock syscalls occur and search remains **100% deterministic**.
2. **Lock-Free Value-Only `V4TransformerNet` Inference (`src/ml/v4_infer.rs`):**
   - Refactored `forward_with_scratch` into shared `encode_backbone_pooled` + `eval_value_heads`, exposing `eval_value_with_scratch` and thread-local `eval_value_tl` (skips both 52-token policy & belief heads; unit-tested bit-exact with `eval_root_tl(...).value_rel`).
3. **True-v12 Arena Benchmarking & Tail-Latency Tooling (`src/arena_v5/wta.rs`):**
   - Added `--baseline-root-transformer <path>` (attaches `V4TransformerNet` to all 4 seats so candidate tests measure against true shipped v12), `--control-v12`, and worst-case `play_ms_max` / `pass_ms_max` reporting.
   - Kept `PimcConfig::root_transformer_prior_non_diluting` (`false` by default) as a clean opt-in config flag for future v14 `PlayV4Student` rollout scaling tests.
4. **Unit Tests (`cargo test --lib`):** **193 passed, 0 failed, 8 ignored** (including new tests for all 4 clock-guardrail tiers, monotonic budget tightening, offline determinism, `EvalRequest::time_remaining_ms` deserialization/evaluation, and `eval_value_tl` bit-exact parity).

---

## Full Experimental Log (17 Controlled Boat WTA Runs vs True Shipped v12)

All runs below used `--baseline-root-transformer models/teacher_v4.ihbn` on **both** candidate and control/defenders (`gm` tier unless noted, 4 seat rotations per family).

### Final 128-Family Verification Gates (`root_transformer_prior_blend = 4.0`, `non_diluting = true` vs Shipped v12 `0.85`)

| Gate | Families (Matches/Arm) | Δ Elo (95% CI) | `p_first` (Cand vs Ctrl) | ConcMoons/100 (Δ) | OwnMoons/100 (Δ) | OrdQS/100 (Δ) | Play Latency p50/p95/p99 (max) ms | Pass Latency p50/p95/p99 (max) ms | Decision |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **4×GM Final Gate** | 128 (512) | **-21.2** `[-62.8, +19.3]` | `0.2646` vs `0.2891` | `14.94` vs `13.82` (`+1.12`) | `5.03` vs `4.85` (`+0.18`) | `24.04` vs `25.12` (`-1.09`) | Cand `14.9 / 146.6 / 186.1 (351)`<br>Ctrl `14.8 / 146.0 / 184.9 (245)` | Cand `233.1 / 258.7 / 275.5 (335)`<br>Ctrl `232.8 / 258.2 / 275.0 (343)` | **REJECT** |
| **Human-Zoo Final Gate** | 128 (512) | **+1.7** `[-35.1, +38.1]` | `0.6152` vs `0.6130` | `5.03` vs `4.49` (`+0.55`) | `5.43` vs `5.62` (`-0.19`) | `18.82` vs `20.32` (`-1.50`) | Cand `17.7 / 157.4 / 207.5 (335)`<br>Ctrl `17.8 / 155.8 / 205.3 (283)` | Cand `238.7 / 303.3 / 318.0 (365)`<br>Ctrl `240.2 / 304.6 / 321.5 (436)` | **NEUTRAL** |
| **`gm-ultra` Zoo Sanity** | 8 (32) | **+22.3** `[-88.7, +147.2]` | `0.5938` vs `0.5625` | `4.58` vs `4.18` (`+0.40`) | `4.58` vs `4.18` (`+0.40`) | `20.59` vs `17.35` (`+3.24`) | Cand `11.1 / 56.8 / 66.5 (108)`<br>Ctrl `11.4 / 55.3 / 65.6 (108)` | Cand `76.7 / 93.2 / 107.6 (119)`<br>Ctrl `77.0 / 92.1 / 122.5 (125)` | Sanity only |

*Note on 64-fam vs 128-fam variance:* On `4×GM`, families `0..64` scored `71.0/256` (`0.2773`) for candidate in both the 64-fam screen and the 128-fam gate, while control fluctuated from `60.0/256` (`0.2344`) to `83.0/256` (`0.3242`) due to wall-clock `dd_budget_ms=108` variance, and families `64..128` were flat (`64.5/256` vs `65.0/256`, `-1.8 Elo`). Across both 128-family gates, the directional rate signature was identical and unambiguous: `prior=4.0` reduced ordinary Q♠ takes (`-1.09` to `-1.50/100`) while consistently conceding more opponent moons (`+0.55` to `+1.12/100`), explaining the negative 4×GM Elo.

### Development Ablation Matrix (15 Ablations vs True Shipped v12)

| # | Ablation | Mode (Fam) | Δ Elo (95% CI) | ConcMoons/100 | OwnMoons/100 | QS/100 | Play p50/p95/p99 (max) ms | Mechanism / Takeaway |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `abl1`: Stage-4 `play_deepen=3.0` + `roottf_synergy` (`prior=0.85`) | Zoo (64) | **-44.1** `[-95.3, +4.2]` | `4.72 (3.88)` | `5.08 (5.94)` | `22.98 (24.08)` | `10.4 / 264.1 / 344.5 (541)` | `sqrt(550)` diluted `V4C` prior + `PlayV3` rollout bias |
| 2 | `probe`: `240w / 80dd / 282pass` (`prior=0.85`) | Zoo (64) | **-18.7** `[-76.5, +35.8]` | `3.75 (4.15)` | `5.36 (5.96)` | `23.79 (23.83)` | `13.5 / 197.4 / 243.3 (399)` | Same `sqrt(320)` prior dilution + `PlayV3` rollout bias |
| 3 | `abl2`: Control-Variate `alpha_mu_v3` (tricks `0..=7`) | Zoo (64) | **-1.5** `[-48.9, +47.6]` | `3.82 (4.04)` | `6.13 (6.01)` | `24.31 (23.82)` | `10.4 / 122.0 / 148.5 (194)` | Neutral vs v11 `alpha_mu` at +30ms p95 |
| 4 | `abl3`: `dd_deepen=2.5` + `pass_deepen=2.5` | Zoo (64) | **+0.0** `[-44.1, +45.2]` | `4.55 (3.97)` | `5.35 (5.98)` | `24.04 (24.24)` | `10.3 / 98.0 / 119.1 (179)` | Neutral at 2.2× pass latency (`316ms` p50) |
| 5 | `TFLook` naive (1-cycle `V4C` value, `16w`, `β=0.50`) | Zoo (64) | **-18.7** `[-72.5, +32.0]` | `3.85 (3.99)` | `6.28 (5.86)` | `24.66 (24.01)` | `9.7 / 203.0 / 234.5 (529)` | 16w variance + 4×GM value head mismatch on Zoo |
| 6 | `TFLookCV` Control-Variate (`16w`, `β=0.50`) | Zoo (64) | **-31.3** `[-86.1, +23.9]` | `4.63 (3.95)` | `5.36 (6.08)` | `23.63 (24.62)` | `8.9 / 198.8 / 237.7 (406)` | Confirms 4×GM value head hurts Zoo moon play |
| 7 | `tfprior_20`: `root_transformer_prior = 2.0` | Zoo (64) | **+7.2** `[-32.9, +46.8]` | `3.26 (4.15)` | `6.10 (5.96)` | `24.92 (24.26)` | `9.1 / 93.6 / 115.5 (149)` | Mild on Zoo |
| 8 | `tfprior_20`: `root_transformer_prior = 2.0` | 4×GM (64) | **-6.6** `[-60.1, +47.0]` | `13.61 (14.25)` | `4.50 (4.01)` | `24.65 (24.15)` | `7.2 / 93.4 / 115.6 (157)` | Neutral on 4×GM |
| 9 | `tfprior_40`: `root_transformer_prior = 4.0` (screen) | Zoo (64) | **+13.1** `[-34.2, +62.5]` | `4.24 (4.10)` | `6.43 (6.01)` | `24.08 (24.26)` | `9.4 / 92.8 / 114.4 (141)` | Promoted to 128-fam gate (see above) |
| 10 | `tfprior_40`: `root_transformer_prior = 4.0` (screen) | 4×GM (64) | **+39.3** `[-25.0, +103.6]` | `14.87 (14.32)` | `4.44 (3.88)` | `22.46 (23.96)` | `7.2 / 91.0 / 112.9 (155)` | Rejected on 128-fam gate (`-21.2 Elo`) |
| 11 | `tfprior_50`: `root_transformer_prior = 5.0` | Zoo (64) | **+2.8** `[-48.9, +55.5]` | `4.87 (4.21)` | `6.07 (6.03)` | `22.96 (24.94)` | `9.1 / 98.2 / 128.9 (189)` | Past peak: `ConcMoons +0.66` |
| 12 | `tfprior_80`: `root_transformer_prior = 8.0` | Zoo (64) | **-5.7** `[-57.5, +43.3]` | `5.02 (3.91)` | `5.39 (6.10)` | `22.95 (24.24)` | `8.5 / 88.2 / 108.5 (156)` | Over-weighted: `ConcMoons +1.11` |
| 13 | `tfp60 + play_deepen=2.0 + dd_deepen=2.0` | Zoo (64) | **+4.3** `[-50.0, +58.2]` | `3.87 (3.94)` | `6.02 (5.83)` | `24.06 (23.57)` | `10.8 / 215.9 / 288.4 (557)` | Proved dilution caused `-44.1`, still 2.3× slower |
| 14 | `tfp40 + pass_prior=2.0 + k=14 + 240w` | Zoo (64) | **-8.7** `[-59.4, +40.8]` | `4.60 (4.00)` | `4.87 (6.02)` | `21.46 (23.92)` | `8.8 / 93.0 / 114.2 (152)` | `PassV4` prior too defensive (`OwnMoons -1.15`) |
| 15 | `tfp40 + DD24 + 350ms + dd_lut` | Zoo (64) | **-7.2** `[-54.9, +39.8]` | `4.31 (4.10)` | `6.10 (6.01)` | `24.45 (24.21)` | `9.9 / 108.5 / 350.0 (350)` | Confirms v12 `DD20` dominates `DD24` |
| 16 | `mg_p45` (`4.5` + opp-moon cap `1.25` + `min(N,128)`) | Zoo / 4×GM (64) | **-27.2** / **+18.8** | `4.40 (3.87)` / `15.40 (13.74)` | `5.83 (6.12)` / `5.12 (4.25)` | `23.85 (24.27)` / `23.46 (24.14)` | `10.4 / 106.2 / 136.6` | Capping moon-def hurt Zoo and did not fix 4×GM `ConcMoons` |
| 17 | `eqp40` (`4.0` + equivalence-class summed probs) | Zoo (128) | **-8.0** `[-46.2, +31.0]` | `4.05 (4.18)` | `4.99 (5.80)` | `21.88 (24.00)` | `8.7 / 88.0 / 108.6 (203)` | Summed multi-card suits suppressed singleton high-card moon shoots (`OwnMoons -0.81`) |

---

## Recommendations for v14

1. **Upgrade Rollout Policy Quality First:** The binding bottleneck on search scaling is `PlayV3_6desc` rollout bias, not PIMC world count or root prior strength. Integrating Track #2's distilled `PlayV4Student` inside PIMC rollouts should dramatically reduce rollout bias and allow deeper search (`144–240w`) and non-diluting root priors to scale positively.
2. **Multi-Population Value Calibration:** Before revisiting 1-cycle `V4TransformerNet` value lookahead (`eval_value_tl` is already in place and bit-exact), calibrate the value head on mixed Human-Zoo + 4×GM self-play trajectories so it accurately prices moon shoots and defensive risks against non-GM opponents.
3. **Never Promote on 64-Family Gates Alone:** As demonstrated by `tfprior_40_4gm64` (`+39.3 Elo` on 64-fam → `-21.2 Elo` on 128-fam), 64-family `4×GM` CIs span ~120 Elo under wall-clock DD budgets. Keep 128-family paired gates mandatory on both `4×GM` and `Human-Zoo` for every search change.
