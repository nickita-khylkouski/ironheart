# Ironheart Live PlayOK Moon-Defense & `PassDir=Right` Mechanical Root-Cause Analysis

> **Audit Scope & Reproducibility:** Read-only forensic audit of `297` complete 13-trick live PlayOK hands played by `gm-ultra` (`ml/data/live_hands.jsonl`, `4,086` decisions, `belief+play+pass` all loaded) paired with static code inspection of `src/search/pimc.rs`, `src/search/endgame.rs`, `src/search/sampler.rs`, `src/search/neural_belief.rs`, `src/bots/heuristic.rs`, `src/core/utility.rs`, `src/api.rs`, `src/ml/obs.rs`, and `extension/playok_bridge.js`.  
> **Reproduce all numbers:** `python3 ml/diagnose_moon_defense.py`

---

## Executive Summary

1. **First, separate real `+26` moon disasters from PlayOK `-26` concessions:**  
   Of `34/297` (`11.45%`) total shot-against hands, **`11/34` (`32.4%`) were `-26` self-subtract moons** (`0` raw pts to `nickitak`), several of which (`L77`, `L102`, `L106`) were **mathematically rational WTA concessions** by exact DD (letting a trailing 80–91 pt opponent take `-26` preserved `38–99%` WTA equity vs taking `Q♠` and crashing to `9%`). The true harmful **`+26` shot-against rate is `23/297` (`7.74%`, `+2.01 pts/hand` direct score tax)** — still ~2.5× higher than bot self-play.
2. **Root Cause #1 (Primary): "Co-Defender Perfection Delusion" across BOTH Endgame DD and Midgame PIMC.**  
   In **`20/23` (`87.0%`) of `+26` shot-against hands**, the two PlayOK human co-defenders committed a clear moon-stopping blunder (`34.8%` ducked a legal point-trick winner, `69.6%` sloughed a future stopper, `30.4%` dumped `Q♠` off-suit onto the shooter). Yet `gm-ultra` models co-defenders as **zero-blunder superhuman moon-stoppers**:
   - In **Endgame DD (`t06..t12`)**, `EndgameSolver` runs exact 4-player **Max^n** (`src/search/endgame.rs:4-6`) with `dd_uncertain_blend = 1.0` (`src/search/sampler.rs:75`), leaving the `blend_rollout` anti-strategy-fusion path in `src/search/pimc.rs:1292-1296` **100% dead code**.
   - In **PIMC rollouts (`t00..t05`)**, whenever any sole scorer reaches `>= 8` pts, `opp_moon_alert` (`src/search/pimc.rs:816-834, 1024-1045`) **upgrades all non-scoring rollout opponents to `self.opp_bots[1]` (`opp-sharp-def`, `src/search/pimc.rs:456-459`)** — a hyper-vigilant moon-defense specialist (`moon_stop_pts_trigger=13.0`, `moon_stop_early_hearts=3.5`, `moon_def_kill_bonus *= 1.15`).
   - Result: `gm-ultra` plays **"free-rider chicken"**, ducking stoppers (`L6` t06, `L63` t08) and shedding its own stoppers (`L351` t07, `L237` t07, `L63` t06–t07) assuming seat 1/2/3 will hold `A♥`/`9♦` and stop the moon — and then the 1100–1300 Elo human immediately ducks or dumps that exact stopper.
3. **Root Cause #2 (Severe Production Bottleneck): Trick-6 `108ms` DD Deadline Collapse.**  
   `src/api.rs:451` enforces `bot.dd_budget_ms = Some(108)` while `PimcConfig::ultra()` (`src/search/pimc.rs:308`) enters 7-trick DD at `endgame_exact_cards = 28` (trick 6). Across all `232` non-forced trick-6 decisions, **`87.9%` hit the `108ms` deadline** and **`69.8%` (`162/232`) terminate at `<= 12` worlds (median `8` worlds, often `4w`!)** instead of `240–480` PIMC worlds in `30ms`. Inside `+26` shot-against hands, **`16/19` (`84.2%`) of trick-6 decisions collapsed to `<= 12` worlds**.
4. **`PassDir=Right` (`32.5%` Q♠ capture vs `18.9%` Left+Across, `z = +2.35`): ZERO seat-rotation or pass-locking bug!**  
   **`717/717` (`100.0%`) passed cards** and **`717/717` received cards** matched exact expected seats (`left→s1`, `right→s3`, `across→s2`, `0` mismatches, `0` `pass_dir_fallback`). The leak is **real positional + passing asymmetry** (plus `n=80` variance): `gm-ultra` passes `A♠`/`K♠` **`+71%` more often on `Right` (`0.29`/hand vs `0.17` Left, `0.16` Across)** because `pass_ak_spade_left_pen` (`src/bots/heuristic.rs:1607-1614`) only guards `Left`. That strips spade guards right when human `s1` (acting *after* `s0` with full knowledge!) passes `Q♠` to `s0`, producing a **`75.0%` (`9/12`) `recvQS → ateQS` trap rate on `Right`** vs `18.8%` (`3/16`) on `Left` and `22.2%` (`2/9`) on `Across`.

---

## 1. Moon-Defense Forensics: Quantitative Breakdown (`n = 297`)

| Metric | All Shot-Against (`34`) | Harmful `+26` (`23`) | Self-Subtract `-26` (`11`) |
|---|---:|---:|---:|
| Rate of all 297 hands | `11.45%` | **`7.74%`** (`+2.01 pts/h`) | `3.70%` (`0.00` raw pts to `s0`) |
| `s0` missed direct point-trick stop | `9/34` (`26.5%`) `[5 DD]` | **`5/23` (`21.7%`)** `[3 DD]` | `4/11` (`36.4%`) `[2 DD]` |
| `s0` sloughed future stopper (any trick) | `11/34` (`32.4%`) | **`6/23` (`26.1%`)** | `5/11` (`45.5%`) |
| `s0` sloughed future stopper **after `sh_pts > 0`** | `9/34` (`26.5%`) `[7 DD]` | **`5/23` (`21.7%`)** `[5/5 DD]` | `4/11` (`36.4%`) `[2 DD]` |
| Co-defender human missed direct pt-trick stop | `11/34` (`32.4%`) | **`8/23` (`34.8%`)** | `3/11` (`27.3%`) |
| Co-defender human sloughed future stopper | `22/34` (`64.7%`) | **`16/23` (`69.6%`)** | `6/11` (`54.5%`) |
| Co-defender human dumped `Q♠` off-suit onto shooter | `9/34` (`26.5%`) | **`7/23` (`30.4%`)** | `2/11` (`18.2%`) |
| **Co-defender human ANY clear stop blunder** | **`27/34` (`79.4%`)** | **`20/23` (`87.0%`)** | `7/11` (`63.6%`) |
| `s0` passed 3 cards directly to shooter | `10/34` (`29.4%`) | `8/23` (`34.8%`) | `2/11` (`18.2%`) |
| `t06` DD hit `108ms` deadline at `<= 12` worlds | `20/29` (`69.0%`) | **`16/19` (`84.2%`)** | `4/10` (`40.0%`) |

### Smoking-Gun Trace Evidence

1. **`L63` (`+26`, `pdir=right`, `scores=[93,128,116,105]→[119,154,142,105]/150`, `s3` shoots & wins match immediately):**
   - `s0` passed `['KD', 'AS', 'QS']` to `s3`.
   - **`t06` (`DD-Mixed (2/4u, 4w)`, `111ms` — deadline collapsed to 4 worlds!)**: `s3` leads `8D` (`pts=[0,0,0,1]`), `s0` dumps `TH` (`57.45` > `9C:55.06`) while `s1` dumps `QH`.
   - **`t07` (`DD-Mixed (20/20u, 20w)`, `112ms`)**: `s3` leads `6D` (`pts=[0,0,0,3]`), `s0` dumps `8H` (`31.30` > `9C:30.54`) while `s1` dumps `JH`.
   - **`t08` (`DD-Exact (60/60u, 80w)`, `27ms`)**: `s3` leads **`6H`** (`pts=[0,0,0,5]`). `s0` holds **`7H, 5H`** — winning with `7H` instantly kills the moon and keeps `s0` in 1st place (`97` vs `128, 116, 105`)! Yet `DD-Exact` played **`5H` (`49.04`) over `7H` (`45.60`)** because `s2` held `A♥` (`AH, 4H, 3H`) and exact Max^n assumed `s2` would take `6H` with `A♥`. Instead, human `s2` ducked `4H` on the exact same trick — `s0`'s EV collapsed **`49.04 → 7.83` (`-41.2%` win prob in 1 trick)** and `s0` lost the match.
2. **`L6` (`+26`, `pdir=hold`, `scores=[7,28,1,42]→[33,28,27,68]/75`, `s1` shoots):**
   - **`t06` (`DD`)**: `s1` leads `8H` (`s2:4H, s3:7H`), `s0` acts 4th holding `QH, 6H`. `DD` chose **`6H` (`46.07`) over `QH` (`37.41`)**, assuming `s2` (holding `AH, JH, TH`) would stop `s1` later. Two tricks later, human `s2` voluntarily dumped **`QS` (`t08`)** and **`AH` (`t09`)** onto `s1`!
3. **`L351` (`+26`, `pdir=left`, `scores=[60,49,49,50]→[86,75,49,76]/100`, `s2` shoots):**
   - `s0` passed `['JD', 'TD', '9D']` to `s1`. At **`t07` (`DD-Exact (35/35u, 35w)`, `113ms`)**, `s2` already has `14` pts (`Q♠ + 1♥`) and leads `TC`. `PreparedBelief` **100% locked `9D` in `s1`'s hand**. Trusting Max^n `s1` to keep `9D` as a diamond stopper, `s0` sloughed **`QD` (`17.81` > `JH:16.25`)**. On the very next trick (`t08`), human `s1` dumped `9D` and `s3` dumped `7D` onto `s2`'s `AC`, handing `s2` a trick-12 `6D` moon!
4. **`L237` (`+26`, `pdir=left`, `scores=[0,0,0,0]/75`, `s2` shoots):**
   - At **`t07` (`DD-Mixed (28/28u, 28w)`, `115ms`)**, `s2` already has **`18` pts**; `s0` sloughs **`9D` (`29.60` vs `5H:29.54`)**, and `s2` wins `t12` with `8D`!
5. **Contrast — Rational Concessions (NOT bugs!):**
   - **`L77` (`-26`, `scores=[20,85,34,17]/100`)**: At `t09`/`t11`, `DD-Exact` ducked `5S`/`3S` (`37.67`) over `QS` (`9.09`) because letting `s1` (`85→59`) take `-26` keeps `s0` (`20`) battling `s3` (`17`), whereas eating `Q♠` (`20→34`) kills `s0`'s WTA chances.
   - **`L106` (`-26`, `scores=[53,56,81,70]/100`)**: At `t06`/`t07`, winning `KH` leaves `s0` endplayed to lead `AS` + 5 hearts into 3 heart-void seats (eating `Q♠ + 7♥` -> `9.34%` WTA), whereas dumping `AS` guarantees `s2` takes `-26` (`81→55`), keeping `s0` in 1st at `53` (`48.83%` WTA).
   - **`L309` (`+26`, `scores=[51,45,46,66]/100`)**: At `t10`, `s1` and `s2` are both void in Diamonds and hold `Q♠`; keeping `KD` to win `t11` (`5D`) directly catches `Q♠` off-suit (`+13`, `[64,45,46,78]` -> `7.30%` WTA), whereas throwing `KD` lets `s3` shoot (`[77,71,72,66]` -> `10.42%` WTA).

---

## 2. Exact Mechanical Root Causes in Rust Code

### RC-1: Co-Defender Perfection Delusion in Both DD and PIMC
- **`src/search/endgame.rs:4-6`**: `EndgameSolver` assumes strict 4-player **Max^n** — every non-shooter seat plays omniscient, zero-mistake moon defense.
- **`src/search/sampler.rs:75` + `src/search/pimc.rs:1292-1296`**: `SearchWeights::dd_uncertain_blend` is hardcoded to `1.0`, so `if blend_rollout && dd_alpha < 0.999` (`pimc.rs:1325`) is **never executed**. Even on uncertain 6–7 trick `StopMoon` / `Q♠`-out states, `gm-ultra` trusts 100% pure omniscient Max^n!
- **`src/search/pimc.rs:456-459, 816-834, 1024-1045`**: In PIMC rollouts (`rollout_until` and `eval_pass_on_worlds`), whenever a sole scorer reaches `>= 8` pts (`opp_moon_alert`), `gm-ultra` **switches BOTH non-scoring rollout opponents off `play_net` and onto `self.opp_bots[1]` (`opp-sharp-def`)**, whose moon-stop thresholds are *more aggressive* than even `gen8_champion`! And at tricks 10–11, `rollout_dd3_leaf` (`pimc.rs:995-1021`) finishes rollouts with exact Max^n.
- **Net effect:** The search systematically computes `P(human co-defender stops moon) ≈ 0.98`, when on live PlayOK it is `< 0.50` once a shooter reaches 5–13 pts.

### RC-2: Trick-6 `108ms` DD Deadline Collapse (`src/api.rs:451` × `src/search/pimc.rs:308`)
| Trick | Non-forced `n` | `DD-Exact` (full 80w) | **`DD-Mixed <=12w`** | `DD-Mixed >12w` | `0w` Deadline | Median Worlds | Median / p90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`t06`** | `232` | **`28` (`12.1%`)** | **`158` (`68.1%`)** | `42` (`18.1%`) | **`4` (`1.7%`)** | **`8w`** | `111ms / 115ms` |
| `t07` | `233` | `156` (`67.0%`) | `12` (`5.2%`) | `65` (`27.9%`) | `0` (`0.0%`) | `80w` | `98ms / 113ms` |
| `t08` | `236` | `231` (`97.9%`) | `0` (`0.0%`) | `5` (`2.1%`) | `0` (`0.0%`) | `80w` | `19ms / 55ms` |
| `t09` | `237` | `235` (`99.2%`) | `0` (`0.0%`) | `2` (`0.8%`) | `0` (`0.0%`) | `80w` | `5ms / 12ms` |

Entering 7-trick DD at `endgame_exact_cards = 28` under a hard `108ms` wall-clock cap causes a **30×–60× collapse in belief-world coverage at trick 6** (`4–12` worlds vs `240–480` PIMC rollout worlds in `30ms`), right when moon runs crystallize (`84.2%` of `+26` shot-against hands truncated `t06` to `<= 12w`).

### RC-3: Self-Play Belief Prior Under-Weights Human Moon-Run Hands (`src/search/pimc.rs:608-623`)
- `belief_v11` is trained purely on self-play bots (which rarely run risky moons and rarely dump stoppers).
- Additionally, `belief_mix_lambda = 0.15` (`pimc.rs:328, 609`) injects 15% uniform prior dilution on `trick_idx < 7`, further watering down card-concentration inference when a human opponent is clearly running winners (`L231`, `L272`, `L63`).

---

## 3. `PassDir=Right` (`32.5%` Q♠ Capture) Verdict: NO Bug — Real Asymmetry + Guard-Stripping Leak

### Seat-Rotation & Pass-Locking Verification (100% Clean)
- **`extension/playok_bridge.js:923-932`**, **`src/core/card.rs`**, **`src/ml/obs.rs:287-307, 719-723`**, **`src/search/neural_belief.rs`**, and **`src/search/pimc.rs:2017-2028`** are all mutually consistent (`Left → +1`, `Across → +2`, `Right → +3`).
- Empirical check across all `297` complete live hands:
  - `passed_out`: **`717/717` (`100.0%`)** played by exact target seat (`left→s1: 270`, `right→s3: 240`, `across→s2: 207`, **`0` mismatches**).
  - `received`: **`717/717` (`100.0%`)** played by `s0`.
  - `pass_dir_fallback`: **`0/239`** (`False` on 100% of passes).

### Why `PassDir=Right` Ate `Q♠` `32.5%` vs `18.9%` on Left+Across (`z = +2.35`)
| PassDir | `n` | `s0` ate `Q♠` | `z` vs 25% | `recvQS → ateQS` | `pass A♠/K♠` / hand | `C/D` void created | `s3` off-suit `Q♠` sloughs onto `s0` | Avg raw / delta pts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `left` | `90` | `18` (`20.0%`) | `-1.10` | `3/16` (`18.8%`) | `0.17` | `17.8%` | `4` | `4.82 / 5.11` |
| **`right`** | **`80`** | **`26` (`32.5%`)** | **`+1.55`** | **`9/12` (`75.0%`!)** | **`0.29` (`+71%`)** | **`25.0%`** | **`7`** | **`7.53 / 8.18`** |
| `across` | `69` | `12` (`17.4%`) | `-1.46` | `2/9` (`22.2%`) | `0.16` | `24.6%` | `3` | `5.00 / 6.51` |
| `hold` | `58` | `14` (`24.1%`) | `-0.15` | `—` | `0.00` | `0.0%` | `0` | `6.28 / 6.72` |

Two concrete mechanisms (amplified by `n=80` variance):
1. **Guard-stripping on `Right` (`src/bots/heuristic.rs:1607-1614`):** `pass_ak_spade_left_pen` ONLY penalizes passing `A♠`/`K♠` on `PassDirection::Left`. On `Right`, `gm-ultra` passes `A♠`/`K♠` `71%` more often (`0.29`/hand), often leaving only 1–2 low spades (e.g. `L150`: `init [KS,8S] → passed KS → recv QS`, `L160`: `init [AS,8S] → passed AS → recv QS`, `L352`: `init [KS,TS] → passed KS → recv QS`).
2. **Positional trap when receiving `Q♠` from `s1` (your Left):** On `Right`, `s1` passes to `s0` AND acts *immediately after* `s0` with full knowledge that `s0` holds `Q♠`. PlayOK humans in `s1` eagerly dump `Q♠` on `Right` and then lead low spades (`L150`, `L160`, `L172`, `L207`) or duck behind `s0` to flush guards, driving `recvQS → ateQS` to **`75.0%` (`9/12`)** vs `18.8%` on `Left` (where sender `s3` acts *before* `s0`). Meanwhile, `pass_qs_right_bonus` (`src/bots/heuristic.rs:1599-1603`) + high `C/D` voiding (`25.0%`) gave `s3` `7` off-suit `Q♠` sloughs onto `s0`.

---

## 4. Prioritized Action Plan (Rust Search Fixes + `v12` Neural Fixes)

### A. High-Impact Rust Search / Config Fixes (Test in Arena before promoting!)
1. **Fix Trick-6 DD Deadline Collapse (`src/search/pimc.rs:308` / `src/api.rs:451`):**
   - **Option 1 (Immediate, zero latency cost):** Lower `endgame_exact_cards` from `28` → `24` (enter DD at trick 7, where `DD-Exact` is `67%`, `med_w=80`, and `<=12w` is only `5.2%`), letting trick 6 run `240–480` full PIMC worlds in `~35ms`.
   - **Option 2 (For live PlayOK server only):** Raise `dd_budget_ms` from `108ms` → `350–450ms` for `gm-ultra` (PlayOK turn clocks are 15–30s; `108ms` is an arena-speed budget needlessly starving trick-6 live play!). Even better: combine `endgame_exact_cards = 24` for arena/fast AND/OR `dd_budget_ms = 350` for live `gm-ultra`.
2. **Eliminate Co-Defender Perfection Delusion on Live PlayOK (`human-aware` / `PlayOK` profile):**
   - **Activate `dd_uncertain_blend` (`src/search/pimc.rs:1292-1296`):** When an opponent has a live moon threat (`sole_pts >= 4`, moon unbroken, AND moon hurts `my` WTA equity by `> 1.5`), blend exact Max^n DD with **human-calibrated rollouts** (`dd_alpha ≈ 0.55–0.70` instead of `1.0`) — OR extend `blend_rollout` down to `cards_left >= 13` (tricks `6..=9`) whenever `StopMoon`/`WatchMoon` is active!
   - **Stop forcing `opp_bots[1]` (`opp-sharp-def`) on co-defenders in PlayOK mode (`src/search/pimc.rs:1024-1045`):** Instead of turning both co-defenders into superhuman moon-defense specialists during `opp_moon_alert`, drive rollout opponents with our newly trained **`HumanPlayNet` (`hp_v2`, `62.57%` locked-val Top-1)** — or a mixture of `50% HumanPlayNet + 50% play_net`! When rollout co-defenders realistically blunder stoppers at human rates, PIMC/blended-DD will **automatically** compute the true value of stopping `6H` with `7H` (`L63`), `8H` with `QH` (`L6`), and holding `QD` (`L351`) without any brittle hardcoded hacks!
   - **Co-defender risk-aversion in `StopMoon` tie-breaking:** On `StopMoon`/`WatchMoon` positions where `s0` holds a cheap direct stop (1–4 pts) and `moon_cost > 15` WTA pts, penalize relying on an un-acted co-defender behind `s0` when `s0`'s own EV gap between stopping vs ducking is `< 5` pts (`L63` t08 gap was only `3.44` pts to risk `-41.2` pts!).
3. **Audit `PassDir=Right` Guard Retention (`src/bots/heuristic.rs:1607-1614` + MC-Passer human opponents):**
   - Inside MC-Passer (`sample_pass_worlds`, `src/search/pimc.rs:1950-1992`), simulating opponents with `HumanPassNet` / human `Q♠`-passing rates (humans pass `Q♠` to Right far more often than `pass_v11`) will naturally teach MC-Passer not to strip bare `A♠`/`K♠` down to 1 low spade on `PassDir=Right`.

### B. `v12` Neural Training Fixes
1. **Train `v12` Play & Belief Nets on a PlayOK-Human Opponent Mixture (`hp_v2` in `rollout_opp` / `v12` self-play):**
   - `v11` play/value/belief nets saw 0% human co-defender blunders and 0% aggressive human moon runs. Adding `15–25%` games with `HumanPlayNet` (`hp_v2`) opponents into `v12` value/belief data generation will teach:
     - `belief_v12` to concentrate remaining winners on a running shooter (solving RC-3),
     - `play_v12` value head to price realistic human co-defender failure probabilities (`P(opp shoots | duck)`).
2. **Integrate `hp_v2` (`ml/checkpoints/v12_human_play/human_meta_play.ihbn`) as an optional live-PlayOK opponent rollout model in `GrandmasterBot`** (gated behind a clean `human_opp_net` flag so self-play / arena strength against strong bots is 100% preserved while live PlayOK Elo jumps massively!).
