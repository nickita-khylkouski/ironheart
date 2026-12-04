# PlayOK Live & Spectator Forensics Report (Pre-v12 Gate)

**Date**: 2026-12-03  
**Scope**: Read-only forensic audit of:
1. [`ml/data/playok_spectated_hands.jsonl`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/data/playok_spectated_hands.jsonl) — live anonymous-guest high-Elo spectator collector (`--workers 1`)
2. [`ml/data/live_hands.jsonl`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/data/live_hands.jsonl) — recent `nickitak` (`gm-ultra` / `native`) PlayOK live session (`290` clean complete 13-trick hands across `10:58–23:56`)
3. [`ml/eval_playok_wild_v4.py`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/eval_playok_wild_v4.py) — zero-leakage locked `114`-hand PlayOK validation split + unseen `>=1700` Elo spectated slice

---

## 1. Passive Spectator Collector Health, Yield & Cleanliness

| Metric | Observed Value | Assessment |
|---|---:|---|
| Raw lines / Clean unique 13-trick hands | `12` / `12` (`100.0%` valid) | Zero schema, legality, duplicate, or J♦ `-10` errors |
| Active capture span (`ts_start[0]` → `ts_end[-1]`) | `30.8 min` | Steady-state yield: **`22.2–23.4 hands/hr`** on 1 worker |
| Median hand duration | `63.6 s` | Fast rated tables (`target=75` & `100`) |
| Unique players captured | `15+` (44+ rated seats) | Zero bots, zero guest seats |
| Human Elo distribution | `min=1601`, `med=1830`, `mean=1815.7`, `max=2014` | **`79.5%` of seats `>=1700` Elo**, **`59.1% >= 1800`** |

Compare against `nickitak`'s own live lobby (`ml/data/live_hands.jsonl`): opponent `mean Elo = 1182.1`, `p90 = 1327`, `max = 1548`. The single-worker spectator collector is cleanly supplying a **+634 Elo higher-skill human distribution** with zero interference to the live `nickitak` session.

---

## 2. Live `nickitak` (`gm-ultra` / `native`) Session Summary (`290` Clean Hands)

- **Elo trajectory**: `1207 → 1297 → 1288 → 1086 → 1235` (`min=1086`, `max=1374`)
- **Non-moon defense is strong**:
  - `0`-point hands: **`92 / 290` (`31.7%`)**
  - Non-moon `Q♠` capture rate: **`53 / 290` (`18.3%`)** vs `25.0%` baseline
  - Moon shoots **FOR** `nickitak`: **`13 / 290` (`4.5%`)**
- **Yet overall mean scored points/hand = `7.59`** (vs `6.50` random baseline) because **`87 / 290` (`30.0%`) of hands blow up for `>=13` points**:

| Failure Mode (`scored >= 13`, `n = 87` hands) | Count | Share of Disasters | Avg Cost / Impact |
|---|---:|---:|---|
| **Opponent shot the moon (`shot_against`)** | **33** | **37.9%** | **+2.96 pts/hand** across entire session (`33 × 26 = 858` pts!) |
| **Caught `Q♠` via opponent void-slough (non-spade trick)** | **27** | **31.0%** | `12` on ♦, `9` on ♣, `6` on ♥; `70%` in tricks `4–8` |
| **Caught `Q♠` on a spade trick (`K♠`: 8, `A♠`: 3)** | **11** | **12.6%** | Short-spade `K♠`/`A♠` traps |
| **Received `Q♠` in pass and forced to eat it** | **8** | **9.2%** | Pass-in + late spade endplay |
| **Kept dealt `Q♠` and forced to eat it** | **7** | **8.0%** | Under-protected `Q♠` holds |
| **Hearts flood without `Q♠`** | **1** | **1.1%** | Negligible |

**Chronological check** across all 4 quartiles (`[0:75]`, `[75:150]`, `[150:225]`, `[225:290]`): `shot_against` remained persistently elevated at **`9.3% → 12.0% → 13.3% → 10.8%`** across the entire session (not a single fluke streak).

---

## 3. Top 5 Concrete Weaknesses to Target in `v12` Training & Search

### Weakness 1: Catastrophic Moon-Shoot Defense (`11.4%` Shot-Against = `+2.96 pts/hand` Tax)
- **Evidence**:
  - Opponents shot the moon in **`33 / 290` (`11.4%`)** of recent hands (`50 / 556 = 9.0%` in `/tmp/live_hands_all.jsonl`). That is `3.79%` per human seat — roughly **2.5–3×** normal strong-table defense rates.
  - **`51.5%` (`17/33`)** of shooters were in **last place** (highest match score), launching desperate PlayOK moon runs.
  - **Premature stopper sloughing (`69.7%`)**: `nickitak` held a high-heart stopper (`J/Q/K/A♥`) post-pass in **`24/33` (`72.7%`)** of shot-against hands, yet **sloughed `T/J/Q/K/A♥` off-suit in `23/33` (`69.7%`)** of them — shedding its own moon-breakers early to preserve a `0`-point hand while a trailing opponent consolidated control.
  - **Direct legal stopper ducks (`21.2%`, `7/33`)**: In 7 shot-against hands, `nickitak` held a **legal winning card on a point trick** and still ducked:
    - `line=76` (`across`, `s1` trailing `85/100`): At **trick 9** (`shPts=10`, last to play) AND **trick 11** (`shPts=11`, last to play), `nickitak` held **`Q♠`** and ducked with `5S`/`3S`, conceding 26 points instead of breaking the moon!
    - `line=105` (`left`, `s2` at `81/100`): Held **`TH, KH`** and ducked BOTH tricks 5 and 6 (`shPts=4→6→8`) with `5H`, `6H`.
    - `line=62` (`right`, `s3`): Ducked `5H` instead of winning with `7H` at trick 8 (`shPts=5`, `4` pts on table).
    - `line=5` (`hold`, `s1`): Ducked `6H` instead of winning with `QH` at trick 6 (`4` pts on table).
  - **Wild Eval v4 confirmation**: On `moon_threat` (`N=483`), shipped `v10/v11 PlayNet` collapses to **`32.71%` Top-1 / `1.6738` NLL** (its worst slice by a wide margin), whereas `hp_v2` reaches `44.72%` Top-1 / `1.3291` NLL.
- **Root Cause**: Self-play `v10/v11` assumes the other two opponents cooperate rationally to break moons, and its 144-bucket factored value head smooths tail `-26` moon-against utility cliffs.
- **v12 Action**:
  1. Train V4 Teacher/Student against **`hp_v2`** (`/vol/data/human_meta_play_v2.ihbn`) rollouts so V4 sees real PlayOK humans dumping points to desperate shooters.
  2. Oversample `moon_threat` states (`uncontested_pts >= 6`) and ensure V4's **Direct Match-Utility Residual head** accurately prices `-26` moon-against collapse (especially when a trailing opponent is near `target_score`).
  3. In search/rollouts, verify moon-defense leaf rollouts do not rely on optimistic self-play cooperation from seats 1–3.

### Weakness 2: Midgame `Q♠` Void-Slough Blindsides (`31.0%` of Disasters; `70%` in Tricks `4–8`)
- **Evidence**:
  - `27` of `53` non-moon `Q♠` captures occurred when an opponent **void-sloughed `Q♠`** onto a Diamond (`12`), Club (`9`), or Heart (`6`) trick won by `nickitak` (including `21/54` Q♠ captures on tricks `nickitak` itself led — e.g. `line=194` leading `QD` at t3 into `s2:QS`, `line=252` leading `KD` at t3 into `s1:QS`, `line=256` winning `QC` at t1 into `s1:QS`).
  - **BeliefNet audit on those exact tricks (`n=26`)**:
    - `models/belief.ihbn` had worse `Q♠` Brier on disaster hands (**`0.4862`**) vs clean hands (`0.4536`).
    - On the exact trick `nickitak` ate an opponent's void-slough `Q♠`, `BeliefNet` assigned only **`0.378` mean `P(actual holder has Q♠)`** and assigned **`P(void) < 0.25` (total blindside!) in `26.9%` (`7/26`)** of those tricks.
  - **Wild Eval v4 confirmation**: Shipped `BeliefNet` `Void Acc` drops from **`88.47%`** (`t0_3`) to **`79.53%`** (`t4_8`) — exactly where `70%` (`37/53`) of `Q♠` captures happen.
- **Root Cause**: Real PlayOK humans pass **3-same-suit to manufacture a trick-1 void `19.7%–25.4%`** of the time (vs `12.4%` for `nickitak` and `6.2%` for old synthetic `human_meta_pass_gpu`), and `BeliefNet v3` lacks chronological trick-order cross-attention to infer pass-created voids from early play tells.
- **v12 Action**:
  1. Train V4 belief head on rollouts using `/vol/data/human_play_v4_bundle.pt`'s calibrated **`EmpiricalHumanPassModel`** (`L1 = 0.00623`, reproducing real PlayOK `20.3%` 3-same-suit voiding & `9.5%` `2♣` passes).
  2. Gate every v12 checkpoint on `t4_8` **Void Acc** and `qs_active` **Q♠ Brier** in [`ml/eval_playok_wild_v4.py`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/eval_playok_wild_v4.py).

### Weakness 3: Severe `PassDir = Right` Asymmetry (`8.47 pts/hand`, `32.1%` Ate `Q♠`)
- **Evidence**:
  | Pass Direction | Hands | Mean Pts/Hand | `>=13` Pts Rate | Non-Moon Ate `Q♠` | Shot-Against |
  |---|---:|---:|---:|---:|---:|
  | `left` | 87 | `6.92` | `27.6%` | `19.5%` (`17`) | `14.9%` (`13`) |
  | **`right`** | **78** | **`8.47`** | **`35.9%`** | **`32.1%` (`25`, `21` non-moon)** | `9.0%` (`7`) |
  | `across` | 68 | `7.50` | `27.9%` | `16.2%` (`11`) | `13.2%` (`9`) |
  | `hold` | 57 | `7.51` | `28.1%` | `22.8%` (`13`) | `7.0%` (`4`) |
  - In `PassDir = right`, `nickitak` eats `Q♠` at **2× the rate of `PassDir = across`** (`32.1%` vs `16.2%`), with `10/21` captures on spade tricks and `9/21` on tricks `nickitak` itself led!
  - In `PassDir = right`, `nickitak` finishes the pass with **short unguarded `A♠/K♠` (`<=3` spades, no `Q♠`) `17.9%`** of the time (vs `10.3%` on `left`) while passing `Q♠` `16.7%` to seat 3 (who sits immediately to `nickitak`'s right and acts ahead of `nickitak` on leads from seats 1–2).
- **v12 Action**: Train `PassNet v12` (`pass_v4_transformer` / `pass_v12_compat.ihbn`) explicitly against `hp_v2` + `EmpiricalHumanPassModel` with direction-conditioned rollout evaluation, auditing `PassDir = right` EV separately in arena gates.

### Weakness 4: Short-Spade `A♠/K♠` Guard Stripping (`27.8%` `Q♠` Rate; `8× K♠` + `3× A♠` Spade Captures)
- **Evidence**:
  - Whenever `nickitak` ends the pass holding `A♠` or `K♠` with `<=3` spades (and no `Q♠`), it eats `Q♠` **`27.8%` of the time (`10/36`)**.
  - In `11` non-moon spade-trick captures, `nickitak` won the `Q♠` trick with **`K♠` (`8` times)** or **`A♠` (`3` times)** — e.g. `line=130` (`passed=['5C','5D','7S']`, stripping a low spade guard from `K♠` and eating `Q♠` on trick 4) and `line=226` (ate `Q♠` on trick 4 with `K♠`).
  - `nickitak` passes `loNonH` (`2–6` non-hearts) at **`0.50`/hand** (vs humans `0.33`/hand) and passes `A♠/K♠` only **`19.7%`** (vs humans `22.3%`, shipped `PassNet` `30.9%`), occasionally over-pursuing minor-suit voids at the cost of leaving `K♠`/`A♠` exposed to aggressive PlayOK early spade leads.
- **v12 Action**: Ensure `PassNet v12` penalizes leaving `<=3`-spade `K♠/A♠` unprotected against PlayOK human early-spade-flush policies (`hp_v2`), and verify `PlayNet V4` prioritizes dumping bare `K♠/A♠` on early off-suit voids before trick 4.

### Weakness 5: High-Elo (`>=1700`) Belief & Policy Distribution Shift
- **Evidence** (from [`ml/eval_playok_wild_v4.py`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/eval_playok_wild_v4.py) on `5` unseen `>=1700` Elo spectated hands, `0` train overlap):
  - Shipped `v10/v11 BeliefNet` degrades on `>=1700` Elo vs `<1700`:
    - **Belief CE (DP)**: `0.8824` vs `0.8358` (`+0.0466` worse)
    - **Void Acc**: `78.98%` vs `83.51%` (`-4.53%` worse)
    - **Q♠ Brier**: `0.8563` (`N=14`) vs `0.3794`
  - Shipped `v10/v11 PlayNet` also degrades on `>=1700` Elo (`43.84%` Top-1, `1.5026` NLL vs `46.36%`, `1.3274` on `<1700`), while **`hp_v2`** remains strong (**`61.64%` Top-1, `89.73%` Top-3, `1.0596` NLL** — `+17.80%` Top-1 over `v10`!).
- **v12 Action**: Keep `playok_spectator_collector.mjs --workers 1` accumulating `1600–2014` Elo hands (`~22–23/hr`) to expand both the `hp_v3` training pool and the unseen `>=1700` Elo validation slice, and mix `hp_v2` + strong self-play opponents in `v12` online training so V4 generalizes smoothly from `1100` Elo lobby chaos to `2000+` Elo masters.
